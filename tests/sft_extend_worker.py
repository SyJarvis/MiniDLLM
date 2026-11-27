"""Tiny stochastic full-epoch extension acceptance, usable under torchrun.

python tests/sft_extend_worker.py --workdir /tmp/NEW_EXTENSION_TEST
torchrun --nproc_per_node=8 tests/sft_extend_worker.py \
  --workdir /tmp/NEW_EXTENSION_DDP --device cuda --precision bf16
Only fixture model/config construction is substituted. The production CLI,
dataset, optimizer, extension/resume validation, evaluation and saves execute.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from minidllm import sft as trainer
from minidllm.model import MiniDLLM
from minidllm.sft_data import SFTBlocks, check_cache, prepare
from sft_ddp_checkpoint_worker import FakeTokenizer, wait_for
from sft_resume_worker import assert_same
from pretrain_resume_worker import compare_optimizer_state


def tiny_cfg(device="cpu"):
    return SimpleNamespace(device=device, vocab_size=256, mask_token_id=255,
        d_model=8, n_layers=1, n_heads=1, head_dim=8, ffn_hidden_dim=16,
        max_seq_len=1024, dropout=0.0, norm_eps=1e-6, rope_theta=10000.0,
        use_qk_norm=True, partial_rotary_factor=.5, tie_word_embeddings=False,
        lr=.01, warmup_steps=1, weight_decay=.01, grad_clip=1., seed=17,
        batch_size=2)


class StochasticBlockModel(MiniDLLM):
    def forward(self, *args, **kwargs):
        logits = super().forward(*args, **kwargs)
        if self.training:
            logits = torch.nn.functional.dropout(logits, p=.1, training=True)
            logits = logits * (.9 + .05 * random.random() + .05 * np.random.random())
        return logits


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return value


def compare_extension_checkpoints(left, right, world, backend):
    assert left.keys() == right.keys()
    report = None
    for key in left:
        if key == "optimizer_state_dict":
            # Reuse the measured repository contract, only for NCCL FP32
            # moments. Model, RNG, Adam steps/groups and source handoff stay exact.
            report = compare_optimizer_state(left[key], right[key], world, backend)
        elif key == "sft_settings":
            ignored = {"out", "resume"}  # expected invocation paths, not training state
            assert_same({k:v for k,v in left[key].items() if k not in ignored},
                        {k:v for k,v in right[key].items() if k not in ignored})
        else:
            assert_same(left[key], right[key])
    return report


def make_fixture(root, world):
    root.mkdir(parents=True, exist_ok=False)
    tokenizer = root / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "fixture.json").write_text("extension-fixture")
    wanted = {"train": 12 * world + 1, "eval": 3}
    selected = {"train": [], "eval": []}
    i = 0
    # Select enough unique dialogues for an exact tail-one fixture. prepare()
    # still performs the real split, deduplication and target construction.
    while any(len(selected[k]) < wanted[k] for k in wanted):
        messages = [{"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"a{i}"}]
        normalized = json.dumps(messages, sort_keys=True, ensure_ascii=True,
                                separators=(",", ":")).encode()
        digest = hashlib.sha256(b"17:" + hashlib.sha256(normalized).digest()).digest()
        split = "eval" if int.from_bytes(digest, "big") < 2**255 else "train"
        if len(selected[split]) < wanted[split]:
            selected[split].append({"conversations": messages})
        i += 1
    raw = root / "raw.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for rows in selected.values() for row in rows))
    manifest = prepare(raw, root / "cache", FakeTokenizer(), tokenizer,
        max_seq_len=1024, block_size=16, vocab_size=256, mask_id=255,
        eval_fraction=.5, seed=17, reasoning_policy="drop", tool_policy="exclude",
        long_context_policy="skip_turn")
    assert manifest["stats"]["train_blocks"] == wanted["train"]
    assert manifest["stats"]["eval_blocks"] == wanted["eval"]
    cfg = tiny_cfg()
    torch.manual_seed(81)
    source = dict(model_version="v3-blockwise-800m", format_version=1, epoch=1,
        config=trainer.model_config(cfg), model_state_dict=StochasticBlockModel(cfg).state_dict(),
        optimizer_state_dict={"intentionally": "must not be loaded"},
        manifest=dict(version=2, pretrain_recipe="block_causal_1024",
            tokenizer_sha256=manifest["tokenizer_sha256"], vocab_size=256,
            max_seq_len=1024, eos_id=2),
        schedule=dict(pretrain_recipe="block_causal_1024", block_size=16))
    torch.save(source, root / "init.pt")
    (root / "ready.json").write_text(json.dumps(dict(samples=wanted["train"])))


def run_acceptance(root, device="cpu", precision="fp32"):
    root = Path(root).resolve()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    if rank == 0:
        make_fixture(root, world)
    wait_for(lambda: (root / "ready.json").exists(), "extension fixture")
    manifest = check_cache(root / "cache")
    samples, batch = manifest["stats"]["train_blocks"], 2 * world
    assert samples == 6 * batch + 1 and math.ceil(samples / batch) == 7
    source_path = root / "bounded.step2"
    initial_sha = trainer.file_sha(root / "init.pt")
    actual_save, actual_epoch, actual_get = trainer.atomic_new_save, trainer.train_epoch, SFTBlocks.__getitem__
    actual_eval = trainer.evaluate
    trajectories, evaluations = {}, {}

    def run(name, *, extend=False, resume=None, interrupt=None):
        argv = ["--mode", "train", "--cache", str(root / "cache"),
            "--init", str(root / "init.pt"), "--out", str(root / name),
            "--max_seq_len", "1024", "--attention_mode", "block_causal",
            "--tail_mode", "fixed_visible", "--epochs", "1", "--batch_size", "2",
            "--global_batch_size", str(batch), "--lr", ".01", "--warmup_steps", "1",
            "--weight_decay", ".01", "--grad_clip", "1", "--precision", precision,
            "--device", device, "--seed", "17", "--save_every", "1", "--keep_last", "3"]
        argv += (["--extend_to_epoch", str(source_path), "--eval_every", "2"] if extend else ["--sft_steps", "2"])
        if resume:
            argv += ["--resume", str(resume)]
        indices, updates, eval_steps = [], [], []
        eval_rng = {}
        incoming = torch.load(resume or source_path, weights_only=True, map_location="cpu") if extend else None

        def get(dataset, index):
            if dataset.split == "train":
                indices.append((dataset.epoch, index))
            return actual_get(dataset, index)

        def epoch(model, optimizer, dataset, cfg, **kwargs):
            if extend:
                raw = model.module if hasattr(model, "module") else model
                assert_same({k:v.cpu() for k,v in raw.state_dict().items()}, incoming["model_state_dict"])
                # Compare state tensors after normal device migration, without
                # mutating the live optimizer or its parameter groups.
                assert_same(cpu_tree(optimizer.state_dict()), incoming["optimizer_state_dict"])
                assert_same(trainer.capture_rng(device), incoming["rng_states"][rank])
                assert kwargs["step"] == incoming["step"]
                assert kwargs["sample_cursor"] == incoming["sample_cursor"]
                assert kwargs["epoch"] == 0 and kwargs["total_steps"] == 7
                assert kwargs["fixed_lr"] == .01 * .1
            callback = kwargs["on_update"]

            def update(step, epoch, cursor):
                assert all(group["lr"] == .01 * .1 for group in optimizer.param_groups) if extend else True
                updates.append(dict(step=step, epoch=epoch, cursor=cursor,
                                    lr=optimizer.param_groups[0]["lr"]))
                result = callback(step, epoch, cursor)
                if extend and step % 2 == 0:
                    assert_same(trainer.capture_rng(device), eval_rng["before"])
                return result
            kwargs["on_update"] = update
            return actual_epoch(model, optimizer, dataset, cfg, **kwargs)

        def save(saved, path):
            if saved["eval_loss"] is not None:
                eval_steps.append(saved["step"])
                if extend:
                    assert_same(trainer.capture_rng(device), eval_rng["before"])
            actual_save(saved, path)
            if interrupt and str(path).endswith(interrupt):
                raise RuntimeError("injected interruption after extension save")

        original_init = dist.init_process_group
        def init_group(backend):
            original_init(backend, init_method=(root / f"group-{name}").as_uri(), rank=rank, world_size=world)

        def evaluate(*args, **kwargs):
            if extend:
                eval_rng["before"] = trainer.capture_rng(device)
                random.random()
                np.random.random()
                torch.rand(3)
                if device == "cuda":
                    torch.rand(3, device="cuda")
            return actual_eval(*args, **kwargs)

        with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer, "MiniDLLM", new=StochasticBlockModel), \
             mock.patch.object(trainer, "train_epoch", side_effect=epoch), \
             mock.patch.object(trainer, "evaluate", side_effect=evaluate), \
             mock.patch.object(trainer, "atomic_new_save", side_effect=save), \
             mock.patch.object(SFTBlocks, "__getitem__", new=get), \
             mock.patch.object(dist, "init_process_group", side_effect=init_group):
            try:
                trainer.main(argv)
            except RuntimeError as exc:
                assert interrupt and "injected interruption" in str(exc), str(exc)
            else:
                assert not interrupt
        assert not dist.is_initialized()
        trajectories[name], evaluations[name] = dict(indices=indices, updates=updates), eval_steps
        (root / f"{name}.rank{rank}.done").touch()
        wait_for(lambda: all((root / f"{name}.rank{r}.done").exists() for r in range(world)), name)

    run("bounded")
    source_sha = trainer.file_sha(source_path)
    run("extended", extend=True)
    run("interrupted", extend=True, interrupt=".step4")
    run("resumed", extend=True, resume=root / "interrupted.step4")
    assert source_sha == trainer.file_sha(source_path) and initial_sha == trainer.file_sha(root / "init.pt")
    assert trajectories["extended"]["updates"][0]["step"] == 3
    assert [x["step"] for x in trajectories["extended"]["updates"]] == list(range(3, 8))
    assert trajectories["extended"]["updates"][-1]["cursor"] == samples
    # Each rank's actual train reads follow the unchanged epoch-zero permutation.
    a, b = trainer.epoch_indices(samples, 17, 0)
    expected = []
    for start in range(2*batch, samples, batch):
        own = [(a*i+b)%samples for i in range(start+rank*2, min(start+rank*2+2, min(start+batch,samples)))]
        expected.extend((0,i) for i in (own or [0]))  # empty ranks use zero-weight filler
    assert trajectories["extended"]["indices"] == expected
    assert trajectories["interrupted"]["indices"] + trajectories["resumed"]["indices"] == expected
    # Persist trajectories before comparison so a future failure remains diagnosable.
    (root / f"trajectory.rank{rank}.json").write_text(json.dumps(trajectories,indent=2)+"\n")
    optimizer_reports = {}
    backend = "nccl" if device == "cuda" and world > 1 else "gloo"
    for label in ("step5", "step7", "final"):
        suffix = "" if label == "final" else "." + label
        left = torch.load(root / ("extended" + suffix), map_location="cpu", weights_only=True)
        right = torch.load(root / ("resumed" + suffix), map_location="cpu", weights_only=True)
        optimizer_reports[label] = compare_extension_checkpoints(left, right, world, backend)
        (root / f"optimizer-{label}.rank{rank}.json").write_text(
            json.dumps(optimizer_reports[label],indent=2)+"\n")
    assert left["step"] == 7 and left["epoch"] == 1 and left["sample_cursor"] == 0
    assert all(int(state["step"]) == 7 for state in left["optimizer_state_dict"]["state"].values())
    if rank == 0:
        assert set(evaluations["extended"]) == {4, 6, 7}
        assert {p.name for p in root.glob("extended.step*")} == {f"extended.step{k}" for k in (5, 6, 7)}
        assert (root / "extended.epoch1").exists()
        assert not list(root.glob("*.partial.*"))
    result = dict(passed=True, rank=rank, world_size=world, device=device, precision=precision,
        source_step=2, source_cursor=2*batch, target_step=7, samples=samples, final_tail=1,
        preserved_model_optimizer_rng=True, model_and_rng_resume_exact=True,
        optimizer_comparisons=optimizer_reports,
        exact_stochastic_resume=all(x["exact"] for x in optimizer_reports.values()),
        periodic_eval_does_not_stop=True, fixed_lr=.01*.1, trajectories=trajectories)
    (root / f"result.rank{rank}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"[extension] PASS rank={rank}/{world} {device}/{precision} model/Adam/RNG handoff; "
          f"model/RNG exact, optimizer_exact={result['exact_stochastic_resume']}; "
          f"fixed LR; tail-one/empty ranks; rolling retention", flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    run_acceptance(args.workdir, args.device, args.precision)
