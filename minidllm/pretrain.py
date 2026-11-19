"""Epoch-boundary DDP training for the v3 800M cached corpus (probe first)."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .blocks import block_loss, collate_blocks
from .config import config_800m
from .model import MiniDLLM
from .pretrain_data import (BLOCK_CAUSAL_CONTEXT, BLOCK_CAUSAL_RECIPE, BLOCK_CAUSAL_SIZE,
                            CachedBlocks, TRAIN_ROWS, TOTAL_ROWS, VERSION, epoch_indices, prepare)
from .tokenizer import MiniDLLMData
from .training import atomic_new_save, build_optimizer, configure_cuda_backends, lr_at


EXPECTED_RAW_SHA256 = "31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d"


def batches(dataset, seed, epoch, rank, world, global_batch, microbatch):
    n = len(dataset)
    a, b = epoch_indices(n, seed, epoch)
    if n < world:
        raise ValueError("not enough training windows for every rank")
    # Discard no rows; merge a too-small last update into the preceding group.
    start = 0
    while start < n:
        end = min(start + global_batch, n)
        if n - end < world:
            end = n
        group = end - start
        # Every group has >= world samples; a later microstep may still be empty
        # on one rank, which must take a zero-weight forward for DDP synchronization.
        rounds = math.ceil(group / (world * microbatch))
        for step in range(rounds):
            per_rank_start = start + group * rank // world
            per_rank_end = start + group * (rank + 1) // world
            left = per_rank_start + (per_rank_end - per_rank_start) * step // rounds
            right = per_rank_start + (per_rank_end - per_rank_start) * (step + 1) // rounds
            indices = [(a * position + b) % n for position in range(left, right)]
            yield group, step == rounds - 1, indices
        start = end


def schedule_for_rows(train_rows, world, batch_size, global_batch_size, warmup_steps,
                      decay_steps=None, decay_reason=None, *, single_epoch=False):
    windows = 2 * train_rows
    if train_rows < 1 or windows < world:
        raise ValueError("not enough training windows for every rank")
    if global_batch_size < world * batch_size or global_batch_size % (world * batch_size):
        raise ValueError("global batch must be divisible by world size * microbatch")
    full, tail = divmod(windows, global_batch_size)
    updates = full + bool(tail) - (full > 0 and 0 < tail < world)
    horizon = 2 * updates
    if single_epoch:
        if decay_steps is not None or decay_reason is not None or warmup_steps >= updates:
            raise ValueError("single-epoch schedule requires warmup shorter than the epoch and no decay override")
        return dict(effective_train_rows=train_rows, updates_per_epoch=updates, decay_steps=updates,
                    decay_source="one_epoch_default", decay_reason=None)
    if ((decay_steps is None) != (decay_reason is None) or
            decay_reason is not None and not decay_reason.strip()):
        raise ValueError("--decay_steps requires --decay_reason; reason is only for overrides")
    effective = horizon if decay_steps is None else decay_steps
    if effective <= max(updates, warmup_steps):
        raise ValueError("decay horizon must exceed epoch1 updates and warmup steps")
    return dict(effective_train_rows=train_rows, updates_per_epoch=updates,
                two_epoch_updates=horizon, decay_steps=effective,
                decay_source="two_epoch_default" if decay_steps is None else "explicit_override",
                decay_reason=decay_reason)


def check_data_fraction(fraction, maximum):
    if fraction > maximum:
        raise ValueError(f"CPU batch construction share {fraction:.3f} "
                         f"> --max_data_fraction {maximum}; profile before training approval")


def seed_model_then_rank(seed, rank, factory):
    torch.manual_seed(seed)
    model = factory()
    torch.manual_seed(seed + rank)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "probe", "train"), required=True)
    parser.add_argument("--recipe", choices=("legacy", BLOCK_CAUSAL_RECIPE), default="legacy",
                        help="block_causal_1024 uses a separate raw-text cache and one epoch from scratch")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--tokenizer_path", default=None, help="required for prepare; never loaded in train/probe")
    parser.add_argument("--expected_data_sha256", default=EXPECTED_RAW_SHA256)
    parser.add_argument("--expected_tokenizer_sha256", default=None,
                        help="required for train/probe; copy tokenizer_sha256 from inspected manifest")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", default=None, help="checkpoint base path (epoch N: OUT.epochN; final: OUT)")
    parser.add_argument("--resume", default=None, help="completed epoch checkpoint; resume at next epoch")
    parser.add_argument("--epoch", type=int, default=1, help="train exactly this epoch (1 or 2)")
    parser.add_argument("--eval_rows", type=int, default=256, choices=(256, 512))
    parser.add_argument("--batch_size", type=int, default=2, help="per-rank microbatch")
    parser.add_argument("--global_batch_size", type=int, default=64)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--decay_steps", type=int, default=None, help="override two-epoch horizon; requires --decay_reason")
    parser.add_argument("--decay_reason", default=None, help="record justification for overriding the computed horizon")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--probe_warmup", type=int, default=2)
    parser.add_argument("--probe_steps", type=int, default=3)
    parser.add_argument("--max_data_fraction", type=float, default=0.30,
                        help="probe requests profiling when CPU construction exceeds this wall-time share")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    args = parser.parse_args(argv)
    block_causal = args.recipe == BLOCK_CAUSAL_RECIPE
    if block_causal and (args.block_size != BLOCK_CAUSAL_SIZE or args.epoch != 1 or args.resume
                         or args.decay_steps is not None or args.decay_reason is not None):
        parser.error("block_causal_1024 requires block size 16, epoch 1, and its one-epoch scratch schedule")
    if args.mode == "prepare":
        if not args.data_path or not args.tokenizer_path:
            parser.error("prepare requires explicit --data_path and --tokenizer_path")
        if not os.path.isfile(args.data_path) or not os.path.isdir(args.tokenizer_path):
            parser.error("prepare data file or tokenizer directory not found")
        cfg = config_800m()
        if block_causal:
            cfg.max_seq_len = BLOCK_CAUSAL_CONTEXT
        cfg.tokenizer_path = args.tokenizer_path
        data = MiniDLLMData(cfg)
        result = prepare(args.data_path, args.cache, data, eval_rows=args.eval_rows, recipe=args.recipe)
        if result["raw_sha256"] != args.expected_data_sha256:
            parser.error("prepared raw SHA-256 differs from --expected_data_sha256; do not train")
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    if args.data_path or args.tokenizer_path:
        parser.error("train/probe use the verified cache; do not pass data or tokenizer paths")
    if not args.expected_tokenizer_sha256:
        parser.error("train/probe require --expected_tokenizer_sha256 from the inspected manifest")
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world not in (1, 2, 4, 8) or "LOCAL_RANK" not in os.environ:
        parser.error("use torchrun with 1, 2, 4, or 8 processes")
    if (args.batch_size < 1 or args.global_batch_size < world * args.batch_size or
            args.global_batch_size % (world * args.batch_size) or args.block_size < 1 or
            not math.isfinite(args.lr) or args.lr <= 0 or args.warmup_steps < 0 or
            (args.decay_steps is not None and args.decay_steps < 1) or args.log_every < 1 or
            args.probe_steps < 1 or args.probe_warmup < 0 or
            not math.isfinite(args.max_data_fraction) or not 0 < args.max_data_fraction <= 1):
        parser.error("invalid batch, learning rate, scheduler, probe, or logging options")
    if args.mode == "probe" and (args.resume or args.out):
        parser.error("probe never loads or writes checkpoints")
    if args.mode == "train" and (not args.out or args.epoch not in (1, 2) or
                                   (args.epoch == 2) != bool(args.resume)):
        parser.error("train requires --out and epoch 2 requires --resume (epoch 1 forbids it)")
    with open(os.path.join(args.cache, "manifest.json"), encoding="utf-8") as file:
        manifest = json.load(file)
    if (manifest["version"] != (2 if block_causal else VERSION) or
            manifest.get("pretrain_recipe", "legacy") != args.recipe or manifest["total_rows"] != TOTAL_ROWS or
            manifest["train_rows"] != TRAIN_ROWS or manifest["eval_rows"] != args.eval_rows):
        parser.error("unexpected cache protocol/split/evaluation size")
    if block_causal and (manifest.get("max_seq_len") != BLOCK_CAUSAL_CONTEXT
                         or type(manifest.get("eos_id")) is not int
                         or not 0 <= manifest["eos_id"] < manifest["vocab_size"]
                         or set(manifest.get("file_sha256", {})) !=
                         {"train.tokens", "train.index", "holdout.tokens", "holdout.index"}):
        parser.error("invalid block-causal cache metadata")
    if manifest.get("raw_sha256") != args.expected_data_sha256:
        parser.error("cache raw SHA-256 differs from --expected_data_sha256")
    if manifest.get("tokenizer_sha256") != args.expected_tokenizer_sha256:
        parser.error("cache tokenizer SHA-256 differs from --expected_tokenizer_sha256")
    for name, sha in manifest["file_sha256"].items():
        digest = hashlib.sha256()
        with open(os.path.join(args.cache, name), "rb") as file:
            for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha:
            parser.error(f"cache corruption: {name}")
    if args.mode == "train":
        for path in (args.out, f"{args.out}.epoch{args.epoch}"):
            if os.path.lexists(path):
                parser.error(f"checkpoint already exists: {path}")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if args.backend == "nccl":
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            parser.error(f"CUDA cuda:{local_rank} unavailable")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend)
    try:
        cfg = config_800m(str(device))
        if block_causal:
            cfg.max_seq_len = BLOCK_CAUSAL_CONTEXT
            if cfg.mask_token_id == manifest["eos_id"]:
                raise ValueError("cache EOS equals diffusion mask ID")
        cfg.batch_size, cfg.lr, cfg.warmup_steps, cfg.seed = args.batch_size, args.lr, args.warmup_steps, args.seed
        torch.manual_seed(args.seed + rank)
        random.seed(args.seed + rank)
        train = CachedBlocks(args.cache, "train", args.block_size, cfg.mask_token_id, args.seed, args.recipe)
        heldout = CachedBlocks(args.cache, "holdout", args.block_size, cfg.mask_token_id, args.seed + 713, args.recipe)
        if len(train) != manifest["stats"]["train"] * 2 or len(heldout) != args.eval_rows * 2:
            raise ValueError("cache index length disagrees with manifest")
        horizon = schedule_for_rows(manifest["stats"]["train"], world, args.batch_size,
                                    args.global_batch_size, args.warmup_steps if args.mode == "train" else 0,
                                    args.decay_steps, args.decay_reason, single_epoch=block_causal)
        cfg_values = {key: getattr(cfg, key) for key in (
            "vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "head_dim",
            "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps")}
        cfg_values["rope_theta"] = 10000.0
        if (cfg.vocab_size != manifest["vocab_size"] or
                cfg.max_seq_len != manifest["max_seq_len"] or
                cfg.mask_token_id >= cfg.vocab_size):
            raise ValueError("cache tokenization incompatible with model config")
        schedule = dict(lr=args.lr, warmup_steps=args.warmup_steps, **horizon,
                        batch_size=args.batch_size, global_batch_size=args.global_batch_size,
                        block_size=args.block_size, world_size=world, seed=args.seed)
        if block_causal:
            schedule.update(pretrain_recipe=args.recipe, initialization="random",
                            attention_mode="block_causal", tail_mode="fixed_visible")
        model = seed_model_then_rank(args.seed, rank,
                                     lambda: MiniDLLM(cfg).to(device))
        if device.type == "cuda":
            configure_cuda_backends()
        ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                  broadcast_buffers=False)
        optimizer = build_optimizer(model, cfg)
        step = 0
        if args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=False)
            expected_steps = horizon["updates_per_epoch"]
            if (saved["epoch"] != args.epoch - 1 or saved["config"] != cfg_values or
                    saved["schedule"] != schedule or saved["manifest"] != manifest or
                    saved["sampler_epoch"] != args.epoch - 1 or len(saved["rng_states"]) != world or
                    saved["step"] != expected_steps):
                raise ValueError("resume config, cache, sampler epoch, or world size mismatch")
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            if device.type == "cuda":
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor):
                            state[key] = value.to(device)
            step = saved["step"]
            state = saved["rng_states"][rank]
            random.setstate(state["python"])
            torch.set_rng_state(state["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda"], device)
            del saved
        if rank == 0:
            print(f"[data] {manifest['stats']} raw_sha256={manifest['raw_sha256']} text_sha256={manifest['text_sha256']}", flush=True)
            print(f"[model] params={sum(p.numel() for p in model.parameters()):,} config={cfg_values} schedule={schedule}", flush=True)
            if args.mode == "probe":
                print("[probe] scratch initialization; no weights or optimizer loaded from a checkpoint", flush=True)
        epoch = args.epoch - 1 if args.mode == "train" else 0
        train.epoch = epoch
        ddp.train()
        optimizer.zero_grad(set_to_none=True)
        warmup = args.probe_warmup if args.mode == "probe" else 0
        measured = args.probe_steps if args.mode == "probe" else None
        if args.mode == "probe" and warmup + measured > horizon["updates_per_epoch"]:
            raise ValueError("probe needs more available updates than warmup + measured")
        updates = 0
        rows = 0
        started = time.perf_counter()
        data_seconds = 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        last_loss = None
        for group, final, indices in batches(train, args.seed, epoch, rank, world,
                                              args.global_batch_size, args.batch_size):
            data_started = time.perf_counter()
            batch = collate_blocks([train[i] for i in indices] if indices else [train[0]],
                                   cfg.mask_token_id)
            if args.mode == "probe" and updates >= warmup:
                data_seconds += time.perf_counter() - data_started
            with ddp.no_sync() if not final else nullcontext():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = block_loss(ddp, batch, device)
                last_loss = loss
                (loss * (len(indices) * world / group)).backward()
            if not final:
                continue
            lr = lr_at(step, args.lr, args.warmup_steps, horizon["decay_steps"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            updates += 1
            rows += group
            if rank == 0 and (updates % args.log_every == 0 or args.mode == "probe" and updates == warmup + measured):
                print(f"[step] epoch={epoch + 1} step={step} loss={last_loss.item():.5f} grad_norm={norm.item():.4f} rows={rows}", flush=True)
            if args.mode == "probe" and updates == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                rows = 0
                data_seconds = 0.0
            if args.mode == "probe" and updates == warmup + measured:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                report = torch.tensor([elapsed, data_seconds, data_seconds / elapsed,
                                       torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0],
                                      dtype=torch.float64, device=device)
                dist.all_reduce(report, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(f"[probe] measured_steps={measured} windows_per_second={rows / report[0].item():.2f} "
                          f"steps_per_second={measured / report[0].item():.3f} "
                          f"max_cpu_data_seconds={report[1].item():.3f} "
                          f"max_cpu_data_wall_share={report[2].item():.3f} "
                          f"max_peak_allocated_bytes={int(report[3].item())}", flush=True)
                check_data_fraction(report[2].item(), args.max_data_fraction)
                break
        if args.mode == "probe":
            return
        if rows != len(train):
            raise RuntimeError(f"epoch coverage mismatch: {rows} != {len(train)}")
        # Fixed windows: seed and epoch 0 regardless of training epoch; evaluation only on rank 0.
        dist.barrier()
        if rank == 0:
            model.eval()
            heldout.epoch = 0
            total_loss = 0.0
            with torch.inference_mode():
                for start in range(0, len(heldout), args.batch_size):
                    batch = collate_blocks([heldout[i] for i in range(start, min(start + args.batch_size, len(heldout)))], cfg.mask_token_id)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        value = block_loss(model, batch, device)
                    total_loss += value.item() * batch[0].size(0)
            evaluation = total_loss / len(heldout)
            if not math.isfinite(evaluation):
                raise ValueError("non-finite holdout evaluation")
            print(f"[eval] epoch={args.epoch} fixed_holdout_rows={args.eval_rows} loss={evaluation:.5f}", flush=True)
        else:
            evaluation = None
        dist.barrier()
        rng = {"python": random.getstate(), "cpu": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        states = [None] * world
        dist.all_gather_object(states, rng)
        if rank == 0:
            checkpoint = dict(model_version="v3-blockwise-800m", format_version=1,
                              config=cfg_values, schedule=schedule, manifest=manifest,
                              model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                              rng_states=states, epoch=args.epoch, sampler_epoch=args.epoch,
                              step=step, eval_loss=evaluation)
            atomic_new_save(checkpoint, f"{args.out}.epoch{args.epoch}")
            if args.epoch == 2:
                atomic_new_save(checkpoint, args.out)
            print(f"[save] epoch={args.epoch} step={step}", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
