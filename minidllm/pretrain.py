"""Clean-history pretraining from a V4 cache or a bounded MindLM indexed stream."""

import argparse
from contextlib import nullcontext
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import default_collate

from . import config
from .config import config_800m
from .sft import capture_rng, distributed_info, model_config, rank0_call, restore_rng
from .training import (atomic_new_save, build_optimizer, configure_cuda_backends, lr_at,
                       protect_outputs, prune_step_checkpoints, seed_model_then_rank,
                       validate_checkpoint_values)
from .packed_data import BLOCK_SIZE, MINDLM_INDEXED_FORMAT, RECIPE, SEQ_LEN, PackedDataset, validate_cache
from .train_logging import training_log
from .packed_model import PackedMiniDLLM


MODEL_VERSION = "v4-packed-800m"
COUNTS = ("rows", "documents", "blocks", "input_tokens", "supervised_tokens",
          "input_slots", "forward_slots")


def schedule_for_rows(args, rows, world):
    if (min(rows, args.batch_size, args.global_batch_size, args.save_every, args.keep_last) < 1
            or args.global_batch_size % (world * args.batch_size)
            or not 0 <= args.seed <= 2**32 - world
            or not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip))):
        raise ValueError("invalid rows, batch sizes, checkpoint options, seed, lr or grad_clip")
    steps = math.ceil(rows / args.global_batch_size)
    warmup = args.warmup_steps
    if warmup is None:
        warmup = (steps * 8 + 99) // 100 if steps > 1 else 0
    if not (int(steps > 1) <= warmup < steps):
        raise ValueError("warmup_steps must leave room for decay (zero for a single update)")
    return dict(pretrain_recipe=RECIPE, objective="mask_only", initialization="random",
                block_time_mode="clean_history", block_size=BLOCK_SIZE, seed=args.seed,
                world_size=world, batch_size=args.batch_size, global_batch_size=args.global_batch_size,
                accumulation_steps=args.global_batch_size // (world * args.batch_size),
                train_rows=rows, updates_per_epoch=steps, decay_steps=steps, warmup_steps=warmup,
                lr_schedule="linear_warmup_cosine", lr=args.lr, min_lr_ratio=0.1,
                grad_clip=args.grad_clip, weight_decay=0.1, betas=(0.9, 0.95),
                precision="bf16" if args.backend == "nccl" else "fp32")


def _lr(step, schedule):
    return lr_at(step, schedule["lr"], schedule["warmup_steps"], schedule["decay_steps"],
                 min_lr_ratio=schedule["min_lr_ratio"])


def _gather(value):
    _, world = distributed_info()
    if world == 1:
        return [value]
    values = [None] * world
    dist.all_gather_object(values, value)
    return values


def _batches(data, start, end, schedule, device):
    """Stage one update on CPU to obtain its exact denominator before backward."""
    rank, world = distributed_info()
    batch = schedule["batch_size"]
    indexed = data.manifest.get("source_format") == MINDLM_INDEXED_FORMAT
    mask, eos = data.manifest["mask_id"], data.manifest["eos_id"]
    batches = []
    error = None
    rows = documents = blocks = tokens = supervised = slots = 0
    for offset in range(start, end, world * batch):
        if indexed:
            # MindLM assigns a token stream to each rank before microbatching.
            indices = range(offset + rank, offset + world * batch, world)
        else:
            # Balance a short round before introducing any zero-weight ranks.
            size, extra = divmod(min(end - offset, world * batch), world)
            first = offset + rank * size + min(rank, extra)
            indices = range(first, first + size + (rank < extra))
        if indices:
            try:
                targets, doc_ids, pred = default_collate([data[i] for i in indices])
                # A literal EOT in an indexed document need not end the document.
                documents += (sum(data.completed_documents(i) for i in indices) if indexed
                              else int((targets == eos).sum()))
            except Exception as exc:
                if not indexed:
                    raise
                error = f"rank {rank}: {type(exc).__name__}: {exc}"
                break
            rows += len(indices)
            blocks += int((doc_ids >= 0).sum())
            tokens += int((targets != mask).sum())
            supervised += int(pred.sum())
        else:
            # Match DDP's final collective without fetching a repeated row.
            targets = torch.full((1, SEQ_LEN), mask, dtype=torch.long)
            doc_ids = torch.full((1, SEQ_LEN // BLOCK_SIZE), -1, dtype=torch.long)
            pred = torch.zeros_like(targets, dtype=torch.bool)
            targets[0, 0], doc_ids[0, 0], pred[0, 0] = eos, 0, True
        slots += 2 * targets.numel()  # clean and noisy streams, including dummy work
        batches.append(((targets, doc_ids, pred), bool(indices)))
    # Direct readers can encounter a malformed row on just one rank.
    counts = torch.tensor([rows, documents, blocks, tokens, supervised, rows * SEQ_LEN, slots, int(error is not None)],
                          dtype=torch.long, device=device)
    if world > 1:
        dist.all_reduce(counts)
    *values, failed = counts.tolist()
    if failed:
        raise ValueError("indexed input failed: " + next(e for e in _gather(error) if e))
    counts = dict(zip(COUNTS, values))
    if (counts["rows"] != end - start
            or not 0 < counts["blocks"] <= counts["supervised_tokens"] <= counts["input_tokens"]):
        raise ValueError("invalid packed update row or supervision count")
    return batches, counts


def _update(model, optimizer, batches, counts, schedule, step, device):
    _, world = distributed_info()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    # DDP averages rank gradients. All microbatches share the global denominator.
    weight = world / counts["supervised_tokens"]
    optimizer.zero_grad(set_to_none=True)
    for i, (batch, real) in enumerate(batches):
        sync = world == 1 or i + 1 == len(batches)
        with nullcontext() if sync else model.no_sync():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(*(x.to(device, non_blocking=True) for x in batch))
            loss_sum += loss.detach().double() * real
            (loss * (weight if real else 0.0)).backward()
    if world > 1:
        dist.all_reduce(loss_sum)
    counts["loss_sum"] = loss_sum.item()
    if not math.isfinite(counts["loss_sum"]):
        raise ValueError(f"non-finite training loss at step {step + 1}")
    lr = _lr(step, schedule)
    for group in optimizer.param_groups:
        group["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), schedule["grad_clip"],
                                          error_if_nonfinite=True)
    optimizer.step()
    return lr, norm.item()


def _check_progress(step, cursor, totals, schedule, stats):
    rows = schedule["train_rows"]
    indexed = schedule.get("source_format") == MINDLM_INDEXED_FORMAT
    if (type(step) is not int or not 1 <= step <= schedule["updates_per_epoch"]
            or type(cursor) is not int or cursor != min(rows, step * schedule["global_batch_size"])
            or set(totals) != {*COUNTS, "loss_sum"}
            or any(type(totals[k]) is not int or totals[k] < 0 for k in COUNTS)
            or type(totals["loss_sum"]) is not float or not math.isfinite(totals["loss_sum"])
            or totals["loss_sum"] < 0 or totals["documents"] > totals["input_tokens" if indexed else "blocks"]
            or totals["rows"] != cursor or totals["input_slots"] != cursor * SEQ_LEN
            or (indexed and totals["input_tokens"] != totals["input_slots"])
            or totals["blocks"] != min(stats["train_blocks"], cursor * SEQ_LEN // BLOCK_SIZE)
            or not totals["blocks"] <= totals["supervised_tokens"] <= totals["input_tokens"]
            or totals["input_tokens"] > totals["blocks"] * BLOCK_SIZE):
        raise ValueError("step, cursor or accumulated counts disagree with packed schedule")
    world = schedule["world_size"]
    tail = cursor % (world * schedule["batch_size"])
    dummy = max(0, world - tail) if tail else 0
    remaining = stats["train_blocks"] - totals["blocks"]
    if (totals["forward_slots"] != 2 * (cursor + dummy) * SEQ_LEN
            or not 0 <= stats["train"] - totals["documents"] <= remaining * (BLOCK_SIZE if indexed else 1)
            or not remaining <= stats["train_tokens"] - totals["input_tokens"] <= remaining * BLOCK_SIZE
            or (step == schedule["updates_per_epoch"] and remaining)):
        raise ValueError("packed document, block or token counts disagree with manifest")


def _load_resume(path, contract, model, optimizer, device):
    rank, world = distributed_info()
    error = None
    try:
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if (saved.get("checkpoint_kind") != "pretrain_step"
                or any(saved.get(k) != v for k, v in contract.items())):
            raise ValueError("expected matching V4 step checkpoint, config, schedule, cache and permutation")
        step, totals = saved["step"], saved["totals"]
        schedule = contract["schedule"]
        _check_progress(step, saved["sample_cursor"], totals, schedule, contract["manifest"]["stats"])
        if step >= schedule["updates_per_epoch"]:
            raise ValueError("cannot resume a completed pass")
        states = saved["rng_states"]
        if (not isinstance(states, list) or len(states) != world
                or set(states[rank]) != {"python", "torch", "numpy", "cuda"}
                or (states[rank]["cuda"] is None) != (device.type == "cpu")):
            raise ValueError("invalid rank RNG state")
        state = saved["optimizer_state_dict"]
        groups = optimizer.state_dict()["param_groups"]
        for group in groups:
            group["lr"] = _lr(step - 1, schedule)
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if (state["param_groups"] != groups or set(state["state"]) != set(range(len(params)))
                or any(type(key) is not int for key in state["state"])):
            raise ValueError("incompatible AdamW groups or parameter state")
        for key, param in enumerate(params):
            entry = state["state"][key]
            if (set(entry) != {"exp_avg", "exp_avg_sq", "step"}
                    or entry["step"].dtype != torch.float32 or entry["step"].ndim != 0
                    or entry["step"].item() != step
                    or any(entry[k].shape != param.shape or entry[k].dtype != param.dtype
                           for k in ("exp_avg", "exp_avg_sq"))):
                raise ValueError("invalid AdamW moments or step")
        if any(saved["model_state_dict"][k].dtype != v.dtype for k, v in model.state_dict().items()):
            raise ValueError("unexpected model tensor dtype")
        if rank == 0:
            validate_checkpoint_values(saved)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(state)
        restore_rng(states[rank], device.type)
        expected = schedule["seed"] + rank
        if torch.initial_seed() != expected or (device.type == "cuda" and torch.cuda.initial_seed() != expected):
            raise ValueError("resume RNG seed differs from rank seed")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = _gather(error)
    if any(errors):
        raise ValueError("resume validation failed: " + next(e for e in errors if e))
    return step, totals


def _train(args, device):
    rank, world = distributed_info()
    rank0_call(lambda: protect_outputs(args.out, 1, args.resume), "output check")
    indexed = args.index_dir is not None
    if indexed:
        from .fineweb import IndexedDataset

        error = None
        try:
            data = IndexedDataset(args.index_dir, args.tokenizer_path, seed=args.seed, world_size=world,
                                  global_batch_size=args.global_batch_size, max_updates=args.max_updates,
                                  eval_rows=args.eval_rows)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = _gather(error)
        if any(errors):
            raise ValueError("indexed data validation failed: " + next(e for e in errors if e))
        manifest = rank0_call(lambda: data.manifest, "index manifest")
    else:
        manifest = rank0_call(lambda: validate_cache(args.cache), "cache validation")
    if ((args.expected_data_sha256 is not None and manifest["raw_sha256"] != args.expected_data_sha256)
            or (args.expected_tokenizer_sha256 is not None
                and manifest["tokenizer_sha256"] != args.expected_tokenizer_sha256)):
        raise ValueError("unexpected raw data or tokenizer SHA-256")
    if indexed != (manifest.get("source_format") == MINDLM_INDEXED_FORMAT):
        raise ValueError("unexpected V4 data source format")
    if not indexed:
        data = PackedDataset(args.cache, seed=args.seed, epoch=0, seq_len=SEQ_LEN)
    if any(item != (True, data.permutation_sha256) for item in
           _gather((data.manifest == manifest, data.permutation_sha256))):
        raise ValueError("inconsistent V4 data or permutation across ranks")
    schedule = schedule_for_rows(args, len(data), world)
    if indexed:
        if len(data) != args.max_updates * args.global_batch_size:
            raise ValueError("indexed input must contain exactly max_updates full global batches")
        schedule.update(source_format=MINDLM_INDEXED_FORMAT, max_updates=args.max_updates)
        cfg = config.config_0_3b_qwentk(str(device))
        cfg.tokenizer_path = args.tokenizer_path
        if cfg.max_seq_len != SEQ_LEN or cfg.block_time_mode != schedule["block_time_mode"]:
            raise ValueError("Qwen3 config and V4 context or block time mode disagree")
        version, values = config.QWEN3_MODEL_VERSION, config.qwentk_model_config(cfg)
    else:
        cfg = config_800m(str(device))
        cfg.max_seq_len, cfg.block_time_mode, cfg.rope_theta = SEQ_LEN, schedule["block_time_mode"], 10000.0
        version, values = MODEL_VERSION, dict(model_config(cfg), block_time_mode=cfg.block_time_mode)
    cfg.weight_decay, cfg.lr = schedule["weight_decay"], args.lr
    if cfg.vocab_size != manifest["vocab_size"] or cfg.mask_token_id != manifest["mask_id"]:
        raise ValueError("cache vocabulary or MASK ID differs from model config")
    contract = dict(model_version=version, format_version=2, epoch=1, sampler_epoch=0,
                    config=values, schedule=schedule,
                    manifest=manifest, permutation_sha256=data.permutation_sha256)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    model = seed_model_then_rank(args.seed, rank, lambda: PackedMiniDLLM(cfg).to(device))
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
              broadcast_buffers=False) if world > 1 else model
    optimizer = build_optimizer(model, cfg)
    step, totals = 0, dict.fromkeys((*COUNTS, "loss_sum"), 0)
    if args.resume:
        step, totals = _load_resume(args.resume, contract, model, optimizer, device)
    stop = args.stop_after_steps if args.stop_after_steps is not None else schedule["updates_per_epoch"]
    if not step < stop <= schedule["updates_per_epoch"]:
        raise ValueError("stop_after_steps must be after the resume step and within this pass")
    if rank == 0:
        print("[v4] " + json.dumps(dict(**contract, params=sum(p.numel() for p in model.parameters()),
                                      resume=args.resume, step=step, totals=totals)), flush=True)

    def save():
        states = _gather(capture_rng(device.type))
        final = not indexed and step == schedule["updates_per_epoch"]

        def publish():
            path = f"{args.out}.epoch1" if final else f"{args.out}.step{step}"
            saved = dict(**contract, checkpoint_kind="pretrain_epoch" if final else "pretrain_step",
                         step=step, sample_cursor=totals["rows"], totals=totals, rng_states=states,
                         model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict())
            validate_checkpoint_values(saved)
            atomic_new_save(saved, path)
            if not final:
                prune_step_checkpoints(args.out, args.keep_last)
            print(f"[save] path={path} step={step} sample_cursor={totals['rows']}", flush=True)

        rank0_call(publish, "checkpoint")

    with training_log(args, contract, step, device.type) as record:
        while step < stop:
            started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = totals["rows"]
            end = min(start + args.global_batch_size, len(data))
            batches, counts = _batches(data, start, end, schedule, device)
            lr, norm = _update(ddp, optimizer, batches, counts, schedule, step, device)
            step += 1
            for key, value in counts.items():
                totals[key] += value
            _check_progress(step, end, totals, schedule, manifest["stats"])
            metrics = None
            if rank == 0:
                elapsed = time.perf_counter() - started
                metrics = dict(step=step, sample_cursor=end, **counts, totals=totals,
                               ce=counts["loss_sum"] / counts["supervised_tokens"],
                               cumulative_ce=totals["loss_sum"] / totals["supervised_tokens"],
                               lr=lr, grad_norm=norm, seconds=elapsed,
                               tokens_per_second=counts["input_tokens"] / elapsed,
                               supervised_per_second=counts["supervised_tokens"] / elapsed,
                               peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
            record(step, metrics)
            if step == stop or step % args.save_every == 0:
                save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", help="packed 800m V4 cache")
    source.add_argument("--index_dir", help="MindLM FineWeb100BT index directory for Qwen3")
    parser.add_argument("--model_config", choices=("800m", config.QWEN3_CONFIG_NAME), default="800m",
                        help="select minidllm_0.3b_qwentk for --index_dir")
    parser.add_argument("--tokenizer_path", help="Qwen3 tokenizer directory for --index_dir")
    parser.add_argument("--max_updates", type=int, help="full update and LR horizon for --index_dir")
    parser.add_argument("--eval_rows", type=int, help="indexed holdout size (default 1024)")
    parser.add_argument("--expected_data_sha256")
    parser.add_argument("--expected_tokenizer_sha256")
    parser.add_argument("--out", required=True, help="fresh prefix for OUT.stepN (cache epoch ends at OUT.epoch1)")
    parser.add_argument("--resume", help="V4 step checkpoint from a different prefix")
    parser.add_argument("--batch_size", type=int, default=2, help="microbatch per rank")
    parser.add_argument("--global_batch_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, help="default ceil(8%% of updates), zero for one update")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--keep_last", type=int, default=2)
    parser.add_argument("--stop_after_steps", type=int, help="stop at this step without shortening the LR horizon")
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--wandb_mode", choices=("disabled", "offline"), default="disabled")
    parser.add_argument("--wandb_entity")
    parser.add_argument("--wandb_project")
    parser.add_argument("--wandb_name")
    parser.add_argument("--wandb_dir")
    parser.add_argument("--metrics_jsonl", help="exclusive new step metrics file written by rank zero")
    args = parser.parse_args(argv)
    if (args.index_dir is not None) != (args.model_config == config.QWEN3_CONFIG_NAME):
        parser.error("--index_dir and --model_config minidllm_0.3b_qwentk must be used together")
    if args.index_dir is not None:
        if args.eval_rows is None:
            args.eval_rows = 1024
        if not args.tokenizer_path or args.max_updates is None or args.max_updates < 1 or args.eval_rows < 1:
            parser.error("--index_dir needs --tokenizer_path and positive --max_updates and --eval_rows")
    elif any(value is not None for value in (args.tokenizer_path, args.max_updates, args.eval_rows)):
        parser.error("--tokenizer_path, --max_updates and --eval_rows apply only to --index_dir")
    if args.wandb_mode == "offline" and not all(
            s and s.strip() for s in (args.wandb_entity, args.wandb_project, args.wandb_dir)):
        parser.error("offline W&B requires --wandb_entity, --wandb_project and --wandb_dir")
    device = torch.device("cpu")
    if args.backend == "nccl":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        configure_cuda_backends()
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed:
        dist.init_process_group(args.backend)
    try:
        _train(args, device)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
