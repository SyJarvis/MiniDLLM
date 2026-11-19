"""Standalone numerical DDP check; no pytest dependency.

python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 --master_port=29631 --nproc_per_node=2 tests/sft_ddp_worker.py
Add --device cuda (and optionally eight processes) to exercise NCCL.
"""
import argparse
import copy
from contextlib import nullcontext
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from block_sample_v3 import build_block_sample
from pretrain_v3 import block_loss, collate_blocks
from pretrain_v3_800m_data import epoch_indices
from pretrain_v3_800m_ddp import lr_at
import sft_v3_800m as trainer


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 8)
        self.output = torch.nn.Linear(8, 32)

    def forward(self, inputs, times, key_valid=None):
        logits = self.output(self.embedding(inputs))
        self.last_output_dtype = logits.dtype
        return logits


class Samples(list):
    epoch = 0


def samples(n):
    return Samples(build_block_sample(torch.tensor([1, 2, 3 + i % 12, 4 + i % 9, 5]),
                                     2, 3, [0] if i % 2 else [0, 1, 2], 31)
                   for i in range(n))


def reference_epoch(model, optimizer, data, cfg, global_batch, total_steps):
    a, b = epoch_indices(len(data), cfg.seed, 0) if len(data) > 1 else (1, 0)
    for step, start in enumerate(range(0, len(data), global_batch)):
        indices = [(a * i + b) % len(data)
                   for i in range(start, min(start + global_batch, len(data)))]
        optimizer.zero_grad(set_to_none=True)
        with (torch.autocast("cuda", dtype=torch.bfloat16)
              if cfg.precision == "bf16" else nullcontext()):
            loss = block_loss(model, collate_blocks([data[i] for i in indices], 31), cfg.device)
        loss.backward()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, cfg.lr, cfg.warmup_steps, total_steps + 1)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.precision == "bf16" and args.device != "cuda":
        parser.error("bf16 requires CUDA")
    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = "cpu"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("native bf16 unavailable")
        # Strict FP32 comparisons, not a throughput measurement.
        torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        cfg = SimpleNamespace(device=device, mask_token_id=31, seed=17, lr=0.03,
                              warmup_steps=1, grad_clip=0.7, precision=args.precision)
        # Four accumulation rounds; irregular tails, fewer rows than ranks,
        # and a full globally tiny update. No merging/dropping/padding objective.
        global_batch = world * 2 * 4
        for n in (global_batch + 1, global_batch + world + 1, 1):
            torch.manual_seed(81)
            model = TinyModel().to(device)
            reference = copy.deepcopy(model)
            ddp = DDP(model, device_ids=[local_rank] if args.device == "cuda" else None,
                      broadcast_buffers=False)
            optimizer = torch.optim.SGD(ddp.parameters(), lr=cfg.lr)
            ref_optimizer = torch.optim.SGD(reference.parameters(), lr=cfg.lr)
            total_steps = math.ceil(n / global_batch)
            step = trainer.train_epoch(ddp, optimizer, samples(n), cfg, batch_size=2,
                                       global_batch_size=global_batch, epoch=0, step=0,
                                       total_steps=total_steps)
            assert step == total_steps
            reference_epoch(reference, ref_optimizer, samples(n), cfg, global_batch, total_steps)
            for actual, expected in zip(model.parameters(), reference.parameters()):
                assert actual.dtype == actual.grad.dtype == torch.float32
                assert expected.dtype == expected.grad.dtype == torch.float32
                # BF16 GEMMs round each microbatch before FP32 gradient accumulation.
                torch.testing.assert_close(actual, expected,
                                           atol=5e-5 if args.precision == "bf16" else 2e-7,
                                           rtol=5e-4 if args.precision == "bf16" else 2e-5)
            expected_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
            assert model.last_output_dtype == reference.last_output_dtype == expected_dtype
            for eval_n in (1, world + 1, world * 3 + 1):
                data = samples(eval_n)
                actual = trainer.evaluate(ddp, data, cfg, batch_size=2)
                with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16)
                        if args.precision == "bf16" else nullcontext()):
                    expected = block_loss(reference, collate_blocks(data, 31), device).item()
                assert model.last_output_dtype == reference.last_output_dtype == expected_dtype
                assert abs(actual - expected) < (2e-3 if args.precision == "bf16" else 2e-6), (actual, expected)
            assert all(not key.startswith("module.") for key in model.state_dict())
            if rank == 0:
                print(f"[equivalence] world={world} n={n} precision={args.precision} accumulation=4 train+uneven_eval PASS", flush=True)
        # All ranks must fail together, even if only one has nonfinite loss.
        bad = torch.tensor(float("nan") if rank == world - 1 else 1.0, device=device)
        try:
            trainer.require_finite(bad, "injected rank-local NaN")
        except ValueError:
            pass
        else:
            raise AssertionError("rank-local NaN was not propagated")
        dist.barrier()
        if rank == 0:
            print("[equivalence] global finite validation PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
