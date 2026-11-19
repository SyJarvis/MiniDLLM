"""Standalone real-CLI DDP checkpoint acceptance; no pytest dependency.

Use a NEW shared work directory (never an existing training directory):
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29632 --nproc_per_node=2 tests/sft_ddp_checkpoint_worker.py \
  --workdir /tmp/NEW_UNIQUE_SFT_CHECKPOINT_TEST

The fixture and checkpoints are intentionally retained for inspection.
Only config/model construction is substituted; production main(), cache checks,
initialization validation, optimizer, DDP, eval, atomic saves and cleanup execute.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist

import sft_v3_800m as trainer
from sft_data import check_cache, prepare


class FakeTokenizer:
    eos_token_id = 2

    def get_chat_template(self):
        return "checkpoint-fixture-role-template-v1"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict=False):
        ids = []
        for message in messages:
            ids += [3, {"system": 4, "user": 5, "assistant": 6}[message["role"]], 7]
            ids += [ord(c) + 10 for c in message["content"]]
            ids += [2, 8]
        if add_generation_prompt:
            ids += [3, 6, 7]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join("\n" if token == 8 else "x" for token in ids)


def tiny_cfg(device="cpu"):
    return SimpleNamespace(device=device, vocab_size=256, mask_token_id=255, d_model=4,
                           n_layers=1, n_heads=1, head_dim=4, ffn_hidden_dim=16,
                           max_seq_len=128, dropout=0.0, norm_eps=1e-6, rope_theta=10000.0,
                           lr=0.01, warmup_steps=1, weight_decay=0.0, grad_clip=1.0,
                           seed=17, batch_size=2)


class TinyModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = torch.nn.Embedding(cfg.vocab_size, 4)
        self.output = torch.nn.Linear(4, cfg.vocab_size)

    def forward(self, inputs, times, key_valid=None):
        logits = self.output(self.embedding(inputs))
        if getattr(self, "expected_dtype", None) is not None:
            assert logits.dtype == self.expected_dtype
        return logits


def wait_for(predicate, description):
    deadline = time.monotonic() + 90
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.1)


def make_fixture(root):
    root.mkdir(parents=True, exist_ok=False)
    raw, tokenizer = root / "raw.jsonl", root / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "fixture.json").write_text("checkpoint-tokenizer")
    rows = [{"conversations": [{"role": "user", "content": str(i)},
                                {"role": "assistant", "content": "answer" + str(i)}]}
            for i in range(12)]
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = prepare(raw, root / "cache", FakeTokenizer(), tokenizer,
                       max_seq_len=128, block_size=3, vocab_size=256, mask_id=255,
                       eval_fraction=0.5, seed=17, reasoning_policy="drop",
                       tool_policy="exclude", long_context_policy="skip_turn")
    assert manifest["stats"]["train_blocks"] and manifest["stats"]["eval_blocks"]
    cfg = tiny_cfg()
    torch.manual_seed(81)
    saved = dict(model_version="v3-blockwise-800m", format_version=1, epoch=1,
                 config=trainer.model_config(cfg),
                 manifest=dict(tokenizer_sha256=manifest["tokenizer_sha256"],
                               vocab_size=cfg.vocab_size, max_seq_len=cfg.max_seq_len),
                 model_state_dict=TinyModel(cfg).state_dict(),
                 optimizer_state_dict={"intentionally": "must not be loaded"})
    torch.save(saved, root / "init.pt")
    (root / "ready.json").write_text(json.dumps({"init_sha256": trainer.file_sha(root / "init.pt")}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    TinyModel.expected_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    root = Path(args.workdir).resolve()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    if rank == 0:
        make_fixture(root)
    wait_for(lambda: (root / "ready.json").is_file(), "rank0 fixture creation")
    original_sha = json.loads((root / "ready.json").read_text())["init_sha256"]
    calls = []
    actual_save = trainer.atomic_new_save

    def tracked_save(checkpoint, path):
        calls.append(str(path))
        actual_save(checkpoint, path)

    argv = ["--mode", "train", "--cache", str(root / "cache"),
            "--init", str(root / "init.pt"), "--out", str(root / "out.pt"),
            "--epochs", "1", "--batch_size", "2", "--global_batch_size", "5",
            "--lr", "0.01", "--warmup_steps", "1", "--weight_decay", "0",
            "--grad_clip", "1", "--precision", args.precision, "--device", args.device, "--seed", "17"]
    with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
         mock.patch.object(trainer, "load_minidllm_v2", return_value=TinyModel), \
         mock.patch.object(trainer, "atomic_new_save", side_effect=tracked_save):
        trainer.main(argv)
    assert not dist.is_initialized(), "main did not clean up process group"
    assert len(calls) == (2 if rank == 0 else 0), (rank, calls)
    assert trainer.file_sha(root / "init.pt") == original_sha
    (root / f"finished.rank{rank}.json").write_text(json.dumps({"rank": rank, "calls": calls}))
    if rank == 0:
        wait_for(lambda: all((root / f"finished.rank{r}.json").is_file() for r in range(world)),
                 "all ranks must finish main/eval/save barriers and cleanup")
        manifest = check_cache(root / "cache")
        expected_steps = math.ceil(manifest["stats"]["train_blocks"] / 5)
        initial = torch.load(root / "init.pt", map_location="cpu", weights_only=True)
        outputs = [root / "out.pt.epoch1", root / "out.pt"]
        assert set(root.glob("out.pt*")) == set(outputs)
        assert not list(root.glob("*.partial.*"))
        for path in outputs:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["sft_settings"]["precision"] == args.precision
            assert saved["epoch"] == 1 and saved["step"] == expected_steps
            assert math.isfinite(saved["eval_loss"]) and saved["eval_loss"] > 0
            assert saved["init_sha256"] == original_sha
            assert saved["cache_fingerprint"] == manifest["fingerprint"]
            assert saved["optimizer_state_dict"]["state"], "fresh optimizer never updated"
            weights = saved["model_state_dict"]
            assert all(not key.startswith("module.") for key in weights)
            assert all(torch.isfinite(value).all().item() for value in weights.values())
            assert all(value.dtype == torch.float32 for value in weights.values())
            assert all(value.dtype == torch.float32
                       for state in saved["optimizer_state_dict"]["state"].values()
                       for value in state.values() if torch.is_tensor(value))
            assert any(not torch.equal(value, initial["model_state_dict"][key])
                       for key, value in weights.items())
            TinyModel(tiny_cfg()).load_state_dict(weights, strict=True)
        print(f"[checkpoint] world={world} precision={args.precision} rank0-only epoch+base saves, eval, keys, finite, "
              f"initial unchanged, all ranks cleaned up PASS workdir={root}", flush=True)


if __name__ == "__main__":
    main()
