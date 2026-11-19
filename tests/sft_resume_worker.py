"""Standalone stochastic resume acceptance (torch/transformers/numpy, no pytest).

python tests/sft_resume_worker.py --workdir /tmp/NEW_SFT_RESUME
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29643 --nproc_per_node=2 tests/sft_resume_worker.py \
  --workdir /tmp/NEW_SFT_RESUME_DDP
Uses only a tiny fixture in a NEW directory; never touches production training.
"""
import argparse
import math
import os
from pathlib import Path
import random
import sys
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_v3_800m as trainer
from sft_ddp_checkpoint_worker import TinyModel, make_fixture, tiny_cfg, wait_for
from sft_data import check_cache


class StochasticModel(TinyModel):
    def forward(self, inputs, times, key_valid=None):
        hidden = self.embedding(inputs)
        if self.training:
            hidden = torch.nn.functional.dropout(hidden, p=0.25, training=True)
            hidden = hidden * (0.9 + 0.1 * random.random() + 0.1 * np.random.random())
        return self.output(hidden)


def assert_same(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right), "tensor mismatch"
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left == right, (left, right)


def run_acceptance(root, device="cpu", precision="fp32", fake_wandb=False):
    root = Path(root).resolve()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.set_num_threads(1)
    if rank == 0:
        make_fixture(root)
    wait_for(lambda: (root / "ready.json").is_file(), "fixture creation")
    manifest = check_cache(root / "cache")
    samples = manifest["stats"]["train_blocks"]
    # A full group followed by one real sample: uneven/empty DDP ranks.
    global_batch = samples - 1
    assert samples % global_batch == 1, samples
    per_epoch = math.ceil(samples / global_batch)
    original_sha = trainer.file_sha(root / "init.pt")
    calls = []
    wandb_events = []

    def consume_rng():
        random.random()
        np.random.random()
        torch.rand(3)
        if device == "cuda":
            torch.rand(3, device="cuda")

    class FakeRun:
        def log(self, metrics, **kwargs):
            consume_rng()
            wandb_events.append(("log", metrics, kwargs))

        def finish(self):
            consume_rng()
            wandb_events.append(("finish",))

    def wandb_init(**kwargs):
        consume_rng()
        wandb_events.append(("init", kwargs))
        return FakeRun()
    original_save = trainer.atomic_new_save

    def run(name, *, resume=None, interrupt=None, fail=False, log=False):
        argv = ["--mode", "train", "--cache", str(root / "cache"),
                "--init", str(root / "init.pt"), "--out", str(root / name),
                "--epochs", "2", "--batch_size", "2", "--global_batch_size", str(global_batch),
                "--lr", "0.01", "--warmup_steps", "1", "--weight_decay", "0.01",
                "--grad_clip", "1", "--precision", precision, "--device", device, "--seed", "17",
                "--save_every", "1", "--keep_last", "3"]
        if log:
            argv += ["--wandb_mode", "offline", "--wandb_project", "test-project",
                     "--wandb_name", name, "--wandb_dir", str(root / "wandb")]
        if resume:
            argv += ["--resume", str(resume)]

        def save(checkpoint, path):
            calls.append((rank, path))
            if fail:
                raise OSError("injected disk failure")
            original_save(checkpoint, path)
            if interrupt and str(path).endswith(interrupt):
                raise RuntimeError("injected interruption after successful save")

        original_init = dist.init_process_group

        def init_group(backend):
            # Each real main() invocation represents a fresh launcher. Use a fresh
            # FileStore instead of reusing torchrun's stale rendezvous store keys.
            original_init(backend, init_method=(root / f"group-{name}").as_uri(),
                          rank=rank, world_size=world)

        with mock.patch.dict(sys.modules, {"wandb": type("SDK", (), {"init": staticmethod(wandb_init)})}), \
             mock.patch.object(trainer.dist, "init_process_group", side_effect=init_group), \
             mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer, "load_minidllm_v2", return_value=StochasticModel), \
             mock.patch.object(trainer, "atomic_new_save", side_effect=save):
            try:
                trainer.main(argv)
            except RuntimeError as exc:
                assert interrupt or fail, str(exc)
                assert "injected" in str(exc), str(exc)
            else:
                assert not interrupt and not fail, "expected broadcast exception"
        assert not dist.is_initialized()
        marker = root / f"{name}.rank{rank}.done"
        marker.touch()
        wait_for(lambda: all((root / f"{name}.rank{r}.done").exists() for r in range(world)),
                 "all ranks finish " + name)

    run("continuous")
    run("interrupted", interrupt=".step1")
    source = root / "interrupted.step1"
    source_sha = trainer.file_sha(source)
    run("resumed", resume=source)
    run("boundary", interrupt=f".step{per_epoch}")
    run("boundary_resumed", resume=root / f"boundary.step{per_epoch}")
    run("epoch_boundary", interrupt=".epoch1")
    run("epoch_resumed", resume=root / "epoch_boundary.epoch1")
    run("disk_failure", fail=True)
    if fake_wandb:
        run("logged", log=True)
        run("logged_resumed", resume=source, log=True)
        if rank == 0:
            assert len([event for event in wandb_events if event[0] == "init"]) == 2
            assert len([event for event in wandb_events if event[0] == "finish"]) == 2
            events = [event for event in wandb_events if event[0] == "log"]
            train_events = [event for event in events if "train_loss" in event[1]]
            assert [event[2]["step"] for event in train_events] == list(range(1, 2 * per_epoch + 1)) + list(range(2, 2 * per_epoch + 1))
            for _, metrics, kwargs in events:
                assert metrics["global_step"] == kwargs["step"]
            assert any("checkpoint_saved" in event[1] for event in events)
            assert any("eval_completed" in event[1] for event in events)
        else:
            assert not wandb_events, "only rank zero may call SDK"
    assert trainer.file_sha(source) == source_sha
    assert trainer.file_sha(root / "init.pt") == original_sha
    assert all(r == 0 for r, _ in calls)
    if rank == 0:
        baseline = torch.load(root / "continuous", weights_only=True)
        for name in (("resumed", "boundary_resumed", "epoch_resumed") +
                     (("logged", "logged_resumed") if fake_wandb else ())):
            resumed = torch.load(root / name, weights_only=True)
            for key in ("model_state_dict", "optimizer_state_dict", "rng_states", "step",
                        "epoch", "sample_cursor", "eval_loss", "resume_contract"):
                assert_same(baseline[key], resumed[key])
        assert {p.name for p in root.glob("continuous.step*")} == {
            f"continuous.step{step}" for step in range(2 * per_epoch - 2, 2 * per_epoch + 1)}
        assert not list(root.glob("*.partial.*"))
        assert not list(root.glob("disk_failure.step*"))
        assert (root / "continuous.epoch1").exists()
        assert (root / "continuous.epoch2").exists()
        assert baseline["step"] == 2 * per_epoch
        assert len(baseline["rng_states"]) == world
        print(f"[resume] PASS world={world} device={device} precision={precision} fake_wandb={fake_wandb} stochastic exact model/Adam/LR/per-rank RNG; "
              f"mid-epoch, pre-eval tail, post-eval epoch boundary; retention and IO error broadcast; "
              f"samples={samples} global_batch={global_batch} workdir={root}", flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--fake_wandb", action="store_true")
    args = parser.parse_args()
    run_acceptance(args.workdir, args.device, args.precision, args.fake_wandb)
