"""Real MiniDLLM pretraining interruption/resume acceptance, with synthetic data.

Run in a NEW directory. No production corpus or checkpoint is touched.
python3 tests/pretrain_resume_worker.py --workdir /tmp/NEW_PRETRAIN_RESUME
torchrun --standalone --nproc_per_node=8 tests/pretrain_resume_worker.py \
  --backend nccl --workdir /tmp/NEW_PRETRAIN_RESUME_8GPU
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minidllm import pretrain as trainer
from minidllm.config import config_800m
from minidllm.pretrain_data import CACHE_FILES, INDEX, tokenizer_sha


TRAIN_DOCUMENTS = 35
EVAL_DOCUMENTS = 256


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_same(left, right, path="state"):
    if torch.is_tensor(left):
        assert torch.is_tensor(right) and left.shape == right.shape and left.dtype == right.dtype, path
        assert torch.isfinite(left).all() and torch.isfinite(right).all(), path
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            assert_same(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            assert_same(a, b, f"{path}[{i}]")
    else:
        assert left == right, (path, left, right)


def compare_optimizer_state(left, right, world_size=1, backend="gloo"):
    """Permit only measured FP32 NCCL reduction roundoff in AdamW moments.

    Recreating DDP restores registration-order buckets for the first update.
    Eight-rank tracing established identical local gradients before reduction,
    with roundoff introduced only by the changed bucket ordering. Use a bound
    relative to each entire moment tensor, with no additive tolerance floor.
    Model parameters, RNG, optimizer steps and parameter groups remain exact.
    """
    assert left.keys() == right.keys(), "optimizer keys"
    assert_same(left["param_groups"], right["param_groups"], "optimizer param_groups")
    assert left["state"].keys() == right["state"].keys(), "optimizer state keys"
    allow_roundoff = backend == "nccl" and world_size > 1
    moments = []
    for parameter, values in left["state"].items():
        other = right["state"][parameter]
        assert values.keys() == other.keys(), f"optimizer state {parameter} keys"
        for key, value in values.items():
            path = f"optimizer_state_dict.state.{parameter}.{key}"
            if key not in ("exp_avg", "exp_avg_sq"):
                assert_same(value, other[key], path)
                continue
            candidate = other[key]
            assert torch.is_tensor(value) and torch.is_tensor(candidate), path
            assert value.shape == candidate.shape and value.dtype == candidate.dtype, path
            assert value.is_floating_point(), path
            assert torch.isfinite(value).all() and torch.isfinite(candidate).all(), path
            exact = torch.equal(value, candidate)
            difference = (value.double() - candidate.double()).abs().max().item() if value.numel() else 0.0
            scale = max(value.abs().max().item(), candidate.abs().max().item()) if value.numel() else 0.0
            bound = 0.0
            if allow_roundoff:
                assert value.dtype == torch.float32, path
                bound = world_size * torch.finfo(torch.float32).eps * scale
            moments.append(dict(path=path, shape=list(value.shape), dtype=str(value.dtype), exact=exact,
                                max_abs_diff=difference, scale=scale, bound=bound))
            assert difference <= bound, (path, difference, bound)
    return dict(exact=all(row["exact"] for row in moments), within_bound=True,
                rule="world_size * float32_eps * tensor_max_abs; no additive floor" if allow_roundoff else "exact",
                moments=moments)


def compare_training_state(left, right, world_size, backend):
    assert left.keys() == right.keys(), "checkpoint fields"
    optimizer_report = None
    for key in left:
        if key == "optimizer_state_dict":
            optimizer_report = compare_optimizer_state(left[key], right[key], world_size, backend)
        else:
            assert_same(left[key], right[key], key)
    return optimizer_report


def tiny_cfg(device="cpu"):
    cfg = config_800m(device)
    cfg.vocab_size, cfg.mask_token_id = 64, 63
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim = 16, 2, 2, 8
    cfg.ffn_hidden_dim, cfg.max_seq_len = 32, 1024
    # Exercise stochastic model state, in addition to deterministic block sampling.
    cfg.dropout, cfg.grad_clip = 0.2, 1.0
    return cfg


def make_fixture(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    root.mkdir(parents=True, exist_ok=False)
    cache, tok_dir = root / "cache", root / "tokenizer"
    cache.mkdir()
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2,
             **{str(i): i for i in range(3, 63)}, "<mask>": 63}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
                                        pad_token="<pad>", eos_token="<eos>", mask_token="<mask>")
    tokenizer.save_pretrained(tok_dir)
    for split, count in (("train", TRAIN_DOCUMENTS), ("holdout", EVAL_DOCUMENTS)):
        offset = 0
        with (cache / f"{split}.tokens").open("wb") as tokens, (cache / f"{split}.index").open("wb") as index:
            for row in range(count):
                # Varied lengths exercise tail blocks and external batch padding.
                ids = [3 + (row * 7 + pos * 11) % 60 for pos in range(17 + row % 26)] + [2]
                index.write(INDEX.pack(offset, len(ids)))
                tokens.write(np.asarray(ids, dtype="<u2").tobytes())
                offset += len(ids)
    manifest = dict(version=2, pretrain_recipe=trainer.BLOCK_CAUSAL_RECIPE,
                    total_rows=TRAIN_DOCUMENTS + EVAL_DOCUMENTS, train_rows=TRAIN_DOCUMENTS,
                    eval_rows=EVAL_DOCUMENTS, stats=dict(train=TRAIN_DOCUMENTS, holdout=EVAL_DOCUMENTS),
                    vocab_size=64, max_seq_len=1024, eos_id=2, raw_sha256="resume-fixture",
                    tokenizer_sha256=tokenizer_sha(tok_dir), text_sha256={},
                    file_sha256={name: file_sha(cache / name) for name in CACHE_FILES})
    (cache / "manifest.json").write_text(json.dumps(manifest))
    (root / "ready.json").write_text(json.dumps(manifest))
    return manifest


def wait_for(predicate, description):
    deadline = time.monotonic() + 90
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.05)


def stage_args(root, name, manifest, backend="gloo", objective="mask_only"):
    args = ["--mode", "train", "--recipe", trainer.BLOCK_CAUSAL_RECIPE,
            "--cache", str(root / "cache"), "--out", str(root / name), "--epoch", "1",
            "--backend", backend, "--batch_size", "1", "--global_batch_size", "16",
            "--lr", "0.001", "--warmup_steps", "1", "--seed", "71", "--log_every", "1",
            "--save_every", "1", "--keep_last", "3", "--objective", objective,
            "--expected_data_sha256", manifest["raw_sha256"],
            "--expected_tokenizer_sha256", manifest["tokenizer_sha256"]]
    if objective != "mask_only":
        args += ["--tokenizer_path", str(root / "tokenizer")]
    return args


def run_acceptance(root, backend="gloo", objective="mask_only", check_io_failure=True):
    root = Path(root).resolve()
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    torch.set_num_threads(1)
    if rank == 0:
        make_fixture(root)
    wait_for(lambda: (root / "ready.json").is_file(), "fixture creation")
    manifest = json.loads((root / "ready.json").read_text())
    original_init, original_batches, original_lr = trainer.dist.init_process_group, trainer.batches, trainer.lr_at
    traces = {}

    def run(name, extra=(), fail_save=False):
        indices, learning_rates = [], []

        def init(backend):
            return original_init(backend, init_method=(root / f"rendezvous-{name}").as_uri(),
                                 rank=rank, world_size=world)

        def batches(*args, **kwargs):
            for item in original_batches(*args, **kwargs):
                indices.extend(item[2])
                yield item

        def lr(*args, **kwargs):
            value = original_lr(*args, **kwargs)
            learning_rates.append(value)
            return value

        original_save = trainer.atomic_new_save

        def save(checkpoint, path):
            if fail_save:
                raise OSError("injected rank-zero checkpoint failure")
            return original_save(checkpoint, path)

        with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer, "TRAIN_ROWS", TRAIN_DOCUMENTS), \
             mock.patch.object(trainer, "TOTAL_ROWS", TRAIN_DOCUMENTS + EVAL_DOCUMENTS), \
             mock.patch.object(trainer.dist, "init_process_group", side_effect=init), \
             mock.patch.object(trainer, "batches", side_effect=batches), \
             mock.patch.object(trainer, "lr_at", side_effect=lr), \
             mock.patch.object(trainer, "atomic_new_save", side_effect=save):
            trainer.main(stage_args(root, name, manifest, backend, objective) + list(extra))
        traces[name] = dict(indices=indices, learning_rates=learning_rates)

    run("continuous")
    run("stopped", ["--stop_after_steps", "2"])
    source = root / "stopped.step2"
    source_sha = file_sha(source)
    assert not (root / "stopped.epoch1").exists()
    run("resumed", ["--resume", str(source)])
    assert file_sha(source) == source_sha, "resume source was altered or deleted"
    assert traces["continuous"]["indices"] == traces["stopped"]["indices"] + traces["resumed"]["indices"]
    assert traces["continuous"]["learning_rates"] == (
        traces["stopped"]["learning_rates"] + traces["resumed"]["learning_rates"])

    for name in ("continuous", "resumed"):
        assert len(list(root.glob(f"{name}.step*"))) <= 3, "checkpoint retention exceeded"
        assert (root / f"{name}.epoch1").is_file(), "final checkpoint was pruned"
    # The eight-rank fixture has four updates and reaches LR=0 on update four.
    # Check the first resumed update separately while its LR is still nonzero.
    continuous_step3 = torch.load(root / "continuous.step3", map_location="cpu", weights_only=False)
    resumed_step3 = torch.load(root / "resumed.step3", map_location="cpu", weights_only=False)
    learning_rate = continuous_step3["optimizer_state_dict"]["param_groups"][0]["lr"]
    assert learning_rate > 0, "the first resumed update must change weights at nonzero LR"
    step3_report = compare_training_state(continuous_step3, resumed_step3, world, backend)
    continuous = torch.load(root / "continuous.epoch1", map_location="cpu", weights_only=False)
    resumed = torch.load(root / "resumed.epoch1", map_location="cpu", weights_only=False)
    final_report = compare_training_state(continuous, resumed, world, backend)
    # A crash between the last periodic save and final publication must only
    # repeat evaluation/publication, without another training update.
    terminal_source = root / f"continuous.step{continuous['step']}"
    terminal_sha = file_sha(terminal_source)
    run("finalized", ["--resume", str(terminal_source)])
    assert traces["finalized"] == dict(indices=[], learning_rates=[])
    assert file_sha(terminal_source) == terminal_sha
    finalized = torch.load(root / "finalized.epoch1", map_location="cpu", weights_only=False)
    assert_same(continuous, finalized, "finalized")
    assert continuous.get("format_version", 1) == 1
    assert continuous["config"]["use_qk_norm"] is True
    assert continuous["config"]["partial_rotary_factor"] == 0.5
    assert continuous["config"]["tie_word_embeddings"] is False
    if check_io_failure:
        try:
            run("io_failure", ["--stop_after_steps", "1"], fail_save=True)
        except (RuntimeError, OSError) as error:
            assert "injected rank-zero checkpoint failure" in str(error), str(error)
        else:
            raise AssertionError("checkpoint IO failure did not reach this rank")
        assert not trainer.dist.is_initialized(), "failed checkpoint left the process group alive"

    result = dict(rank=rank, world_size=world, backend=backend, objective=objective,
                  exact_model_optimizer_rng=step3_report["exact"] and final_report["exact"],
                  exact_model_rng=True, exact_sampler_and_lr=True,
                  nonzero_lr_resume_step=dict(step=3, learning_rate=learning_rate),
                  optimizer_comparisons=dict(first_resumed_step=step3_report, final=final_report),
                  terminal_cursor_only_finalizes=True,
                  source_preserved=True, rank0_io_failure_propagated=check_io_failure,
                  final_step=continuous["step"], traces=traces)
    (root / f"rank-{rank}.json").write_text(json.dumps(result))
    if rank == 0:
        wait_for(lambda: all((root / f"rank-{i}.json").is_file() for i in range(world)), "all rank results")
        all_indices = [index for i in range(world)
                       for index in json.loads((root / f"rank-{i}.json").read_text())["traces"]["continuous"]["indices"]]
        assert sorted(all_indices) == list(range(2 * TRAIN_DOCUMENTS)), "epoch sampled missing or duplicate windows"
        (root / "result.json").write_text(json.dumps(result, indent=2))
        print(f"PRETRAIN_RESUME_PASS world={world} backend={backend} objective={objective} "
              f"steps={continuous['step']} exact_model_rng=true "
              f"optimizer_exact={result['exact_model_optimizer_rng']} optimizer_within_bound=true "
              "exact_sampler_lr=true", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--objective", default="mask_only",
                        choices=("mask_only", trainer.visible_recovery.OBJECTIVE, trainer.repetition.OBJECTIVE))
    args = parser.parse_args()
    run_acceptance(args.workdir, args.backend, args.objective)
