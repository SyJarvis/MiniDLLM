"""DDP pretraining with update-boundary checkpoints and exact continuation."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import repetition, visible_recovery
from .blocks import block_loss, collate_blocks
from .config import config_800m
from .model import MiniDLLM
from .pretrain_data import (BLOCK_CAUSAL_CONTEXT, BLOCK_CAUSAL_RECIPE, BLOCK_CAUSAL_SIZE,
                            CACHE_FILES, PARQUET_CACHE_VERSION, CachedBlocks, TRAIN_ROWS, TOTAL_ROWS,
                            VERSION, epoch_indices, prepare, tokenizer_sha)
from .tokenizer import MiniDLLMData
from .training import atomic_new_save, build_optimizer, configure_cuda_backends, lr_at


EXPECTED_RAW_SHA256 = "31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d"


def batches(dataset, seed, epoch, rank, world, global_batch, microbatch, start_cursor=0):
    n = len(dataset)
    a, b = epoch_indices(n, seed, epoch)
    if n < world:
        raise ValueError("not enough training windows for every rank")
    # Discard no rows; merge a too-small last update into the preceding group.
    cursor_updates(start_cursor, n, world, global_batch)
    start = start_cursor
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


def cursor_updates(cursor, windows, world, global_batch):
    """Count complete updates at a cursor, including a merged undersized tail."""
    if type(cursor) is not int or not 0 <= cursor <= windows:
        raise ValueError("invalid resume sample cursor")
    full, tail = divmod(windows, global_batch)
    updates = full + bool(tail) - (full > 0 and 0 < tail < world)
    if cursor == windows:
        return updates
    if cursor % global_batch or (0 < windows - cursor < world):
        raise ValueError("resume cursor is not an update boundary")
    return cursor // global_batch


def validate_step_resume(saved, cfg_values, schedule, manifest, epoch, windows, device):
    if (saved.get("model_version") != "v3-blockwise-800m" or saved.get("format_version") != 2
            or saved.get("checkpoint_kind") != "pretrain_step"):
        raise ValueError("resume requires a format-2 pretrain step checkpoint")
    if (saved.get("config") != cfg_values or saved.get("schedule") != schedule
            or saved.get("manifest") != manifest or saved.get("epoch") != epoch
            or saved.get("sampler_epoch") != epoch - 1):
        raise ValueError("resume config, cache, schedule, sampler epoch, or world size mismatch")
    cursor = saved.get("sample_cursor")
    completed = cursor_updates(cursor, windows, schedule["world_size"], schedule["global_batch_size"])
    if (not cursor or type(saved.get("step")) is not int
            or saved["step"] != (epoch - 1) * schedule["updates_per_epoch"] + completed):
        raise ValueError("invalid resume cursor/step")
    states, counts = saved.get("rng_states"), saved.get("rank_auxiliary_counts")
    if (not isinstance(states, list) or len(states) != schedule["world_size"]
            or not isinstance(counts, list) or len(counts) != schedule["world_size"]
            or "model_state_dict" not in saved or "optimizer_state_dict" not in saved):
        raise ValueError("incomplete resume state")
    optimizer = saved["optimizer_state_dict"]
    try:
        param_ids = [key for group in optimizer["param_groups"] for key in group["params"]]
        if (not param_ids or len(set(param_ids)) != len(param_ids)
                or any(type(key) is not int for key in param_ids)
                or set(optimizer["state"]) != set(param_ids)):
            raise ValueError("missing or duplicate optimizer parameter state")
        for value in optimizer["state"].values():
            moment, variance = value["exp_avg"], value["exp_avg_sq"]
            if (not torch.is_tensor(moment) or not torch.is_tensor(variance)
                    or moment.shape != variance.shape
                    or torch.as_tensor(value["step"]).numel() != 1
                    or torch.as_tensor(value["step"]).item() != saved["step"]):
                raise ValueError("invalid optimizer moments or step")
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("incomplete or invalid AdamW resume state") from exc
    try:
        for state in states:
            random.Random().setstate(state["python"])
            torch.Generator().set_state(state["cpu"])
            if device.type == "cuda":
                torch.Generator(device=device).set_state(state["cuda"])
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid resume RNG state") from exc
    objective = schedule.get("objective", "mask_only")
    keys = (set(repetition.COUNT_KEYS) if objective == repetition.OBJECTIVE else
            {"windows", "active_ordinary_visible", "replaced_positions", "touched_windows"}
            if objective == visible_recovery.OBJECTIVE else set())
    if any(not isinstance(count, dict) or set(count) != keys or
           any(type(value) is not int or value < 0 for value in count.values()) for count in counts):
        raise ValueError("invalid resume auxiliary counts")
    if keys and sum(count["windows"] for count in counts) != cursor:
        raise ValueError("resume auxiliary counts disagree with cursor")
    return cursor


def rank0_call(action, label):
    """Publish rank-zero IO failures before another rank enters a collective."""
    result = [None, None]
    if dist.get_rank() == 0:
        try:
            result[1] = action()
        except Exception as exc:
            result[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f"rank0 {label} failed: {result[0]}")
    return result[1]


def protect_outputs(out, epoch, resume=None, allow_previous_steps=None):
    prefix = Path(out).resolve()
    if resume:
        source = str(Path(resume).resolve())
        if source == str(prefix) or source.startswith(str(prefix) + "."):
            raise ValueError("resume requires a new output prefix")
    for path in (out, f"{out}.epoch{epoch}"):
        if os.path.lexists(path):
            raise FileExistsError(f"checkpoint already exists: {path}")
    for path in prefix.parent.glob(prefix.name + ".step*"):
        suffix = path.name[len(prefix.name) + 5:]
        if allow_previous_steps is None or not suffix.isdigit() or int(suffix) > allow_previous_steps:
            raise FileExistsError("periodic checkpoints already exist for output prefix")


def prune_step_checkpoints(out, keep_last):
    prefix = Path(out)
    files = [path for path in prefix.parent.glob(prefix.name + ".step*")
             if path.name[len(prefix.name) + 5:].isdigit()]
    files.sort(key=lambda path: int(path.name[len(prefix.name) + 5:]))
    for path in files[:-keep_last]:
        path.unlink()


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


def select_recipe(args, default, parser):
    args.recipe = args.recipe or default
    if args.recipe != BLOCK_CAUSAL_RECIPE:
        return False
    if (args.block_size != BLOCK_CAUSAL_SIZE or args.epoch != 1
            or args.decay_steps is not None or args.decay_reason is not None):
        parser.error("block_causal_1024 requires block size 16, epoch 1, and its one-epoch scratch schedule")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "probe", "train"), required=True)
    parser.add_argument("--recipe", choices=("legacy", BLOCK_CAUSAL_RECIPE),
                        help="block_causal_1024 uses a separate token cache and one epoch from scratch")
    parser.add_argument("--objective", choices=("mask_only", visible_recovery.OBJECTIVE, repetition.OBJECTIVE),
                        default="mask_only", help="mask prediction with optional visible recovery or cross-block unlikelihood")
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--tokenizer_path", default=None,
                        help="required for JSONL preparation and auxiliary objectives; optional for Parquet preparation")
    parser.add_argument("--expected_data_sha256", default=EXPECTED_RAW_SHA256)
    parser.add_argument("--expected_tokenizer_sha256", default=None,
                        help="required for train/probe; copy tokenizer_sha256 from inspected manifest")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", default=None, help="checkpoint base path (epoch N: OUT.epochN; final: OUT)")
    parser.add_argument("--resume", default=None, help="step checkpoint in this epoch, or completed previous epoch")
    parser.add_argument("--save_every", type=int, default=1000, help="save full state every N updates")
    parser.add_argument("--keep_last", type=int, default=2, help="retain this many periodic checkpoints")
    parser.add_argument("--stop_after_steps", type=int, default=None,
                        help="save and stop at this cumulative step without changing the LR horizon")
    parser.add_argument("--epoch", type=int, default=1, help="train exactly this epoch (1 or 2)")
    parser.add_argument("--eval_rows", type=int, default=256, choices=(256, 512))
    parser.add_argument("--batch_size", type=int, default=2, help="per-rank microbatch")
    parser.add_argument("--global_batch_size", type=int, default=64)
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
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
    if args.mode == "prepare":
        if not args.data_path or not os.path.isfile(args.data_path):
            parser.error("prepare requires an existing --data_path")
        if args.tokenizer_path and not os.path.isdir(args.tokenizer_path):
            parser.error("tokenizer directory not found")
        parquet_input = Path(args.data_path).suffix.lower() == ".parquet"
        block_causal = select_recipe(args, BLOCK_CAUSAL_RECIPE if parquet_input else "legacy", parser)
        if parquet_input:
            from .pretrain_parquet_cache import prepare_parquet
            if not block_causal:
                parser.error("tokenized Parquet requires block_causal_1024")
            fingerprint = args.expected_tokenizer_sha256
            if args.tokenizer_path:
                local_sha = tokenizer_sha(Path(args.tokenizer_path))
                if fingerprint is not None and fingerprint != local_sha:
                    parser.error("tokenizer directory differs from --expected_tokenizer_sha256")
                fingerprint = local_sha
            result = prepare_parquet(args.data_path, args.cache, total_rows=TOTAL_ROWS, train_rows=TRAIN_ROWS,
                                     eval_rows=args.eval_rows, expected_data_sha256=args.expected_data_sha256,
                                     expected_tokenizer_sha256=fingerprint)
        else:
            if not args.tokenizer_path:
                parser.error("prepare from JSONL requires --tokenizer_path")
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
    recover_visible = args.objective == visible_recovery.OBJECTIVE
    penalize_repetition = args.objective == repetition.OBJECTIVE
    auxiliary_objective = recover_visible or penalize_repetition
    if args.data_path or (args.tokenizer_path and not auxiliary_objective):
        parser.error("train/probe use the verified cache; do not pass data or tokenizer paths")
    if auxiliary_objective and (not args.tokenizer_path or not Path(args.tokenizer_path).is_dir()):
        parser.error("auxiliary objectives require a local --tokenizer_path to identify special tokens")
    if not args.expected_tokenizer_sha256:
        parser.error("train/probe require --expected_tokenizer_sha256 from the inspected manifest")
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world not in (1, 2, 4, 8) or "LOCAL_RANK" not in os.environ:
        parser.error("use torchrun with 1, 2, 4, or 8 processes")
    if (args.batch_size < 1 or args.global_batch_size < world * args.batch_size or
            args.global_batch_size % (world * args.batch_size) or args.block_size < 1 or
            not math.isfinite(args.lr) or args.lr <= 0 or args.warmup_steps < 0 or
            not math.isfinite(args.grad_clip) or args.grad_clip <= 0 or
            (args.decay_steps is not None and args.decay_steps < 1) or args.log_every < 1 or
            args.probe_steps < 1 or args.probe_warmup < 0 or
            args.save_every < 1 or args.keep_last < 1 or
            (args.stop_after_steps is not None and args.stop_after_steps < 1) or
            not math.isfinite(args.max_data_fraction) or not 0 < args.max_data_fraction <= 1):
        parser.error("invalid batch, learning rate, scheduler, probe, or logging options")
    if args.mode == "probe" and (args.resume or args.out or args.stop_after_steps):
        parser.error("probe never loads or writes checkpoints")
    if args.mode == "train" and (not args.out or args.epoch not in (1, 2) or
                                   (args.epoch == 2 and not args.resume)):
        parser.error("train requires --out and epoch 2 requires --resume")
    with open(os.path.join(args.cache, "manifest.json"), encoding="utf-8") as file:
        manifest = json.load(file)
    block_causal = select_recipe(args, BLOCK_CAUSAL_RECIPE if manifest["version"] == PARQUET_CACHE_VERSION
                                 else "legacy", parser)
    if auxiliary_objective and not block_causal:
        parser.error("auxiliary objectives require the block_causal_1024 recipe")
    if (manifest["version"] not in ((2, PARQUET_CACHE_VERSION) if block_causal else (VERSION,)) or
            manifest.get("pretrain_recipe", "legacy") != args.recipe or manifest["total_rows"] != TOTAL_ROWS or
            manifest["train_rows"] != TRAIN_ROWS or manifest["eval_rows"] != args.eval_rows):
        parser.error("unexpected cache protocol/split/evaluation size")
    if block_causal and (manifest.get("max_seq_len") != BLOCK_CAUSAL_CONTEXT
                         or type(manifest.get("eos_id")) is not int
                         or not 0 <= manifest["eos_id"] < manifest["vocab_size"]
                         or set(manifest.get("file_sha256", {})) != set(CACHE_FILES)):
        parser.error("invalid block-causal cache metadata")
    if manifest["version"] == PARQUET_CACHE_VERSION and (
            manifest.get("token_dtype") != "<u4" or type(manifest.get("mask_id")) is not int
            or not 0 <= manifest["mask_id"] < manifest["vocab_size"] or manifest["mask_id"] == manifest["eos_id"]
            or not manifest.get("parquet_sha256")):
        parser.error("invalid Parquet cache tokenizer or storage metadata")
    if manifest.get("raw_sha256") != args.expected_data_sha256:
        parser.error("cache raw SHA-256 differs from --expected_data_sha256")
    if manifest.get("tokenizer_sha256") != args.expected_tokenizer_sha256:
        parser.error("cache tokenizer SHA-256 differs from --expected_tokenizer_sha256")
    if auxiliary_objective and tokenizer_sha(Path(args.tokenizer_path)) != manifest["tokenizer_sha256"]:
        parser.error("auxiliary objective tokenizer directory differs from cache fingerprint")
    for name, sha in manifest["file_sha256"].items():
        digest = hashlib.sha256()
        with open(os.path.join(args.cache, name), "rb") as file:
            for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha:
            parser.error(f"cache corruption: {name}")
    if args.mode == "train":
        if args.epoch == 1:
            protect_outputs(args.out, args.epoch, args.resume)
        else:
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
        if manifest["version"] == PARQUET_CACHE_VERSION:
            cfg.vocab_size, cfg.mask_token_id = manifest["vocab_size"], manifest["mask_id"]
        if block_causal:
            cfg.max_seq_len = BLOCK_CAUSAL_CONTEXT
            if cfg.mask_token_id == manifest["eos_id"]:
                raise ValueError("cache EOS equals diffusion mask ID")
        cfg.batch_size, cfg.lr, cfg.warmup_steps, cfg.seed = args.batch_size, args.lr, args.warmup_steps, args.seed
        cfg.grad_clip = args.grad_clip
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
        cfg_values.update(use_qk_norm=getattr(cfg, "use_qk_norm", True),
                          partial_rotary_factor=getattr(cfg, "partial_rotary_factor", 0.5),
                          tie_word_embeddings=getattr(cfg, "tie_word_embeddings", False))
        if (cfg.vocab_size != manifest["vocab_size"] or
                cfg.max_seq_len != manifest["max_seq_len"] or
                cfg.mask_token_id >= cfg.vocab_size):
            raise ValueError("cache tokenization incompatible with model config")
        schedule = dict(lr=args.lr, warmup_steps=args.warmup_steps, **horizon,
                        lr_schedule="linear_warmup_cosine", min_lr_ratio=0.1,
                        batch_size=args.batch_size, global_batch_size=args.global_batch_size,
                        block_size=args.block_size, world_size=world, seed=args.seed,
                        objective=args.objective, weight_decay=cfg.weight_decay, grad_clip=cfg.grad_clip)
        if block_causal:
            schedule.update(pretrain_recipe=args.recipe, initialization="random",
                            attention_mode="block_causal", tail_mode="fixed_visible")
        if auxiliary_objective:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
            special_ids = visible_recovery.protected_ids(tokenizer, cfg.mask_token_id, manifest["eos_id"])
            cfg.block_time_mode = "global"
        if recover_visible:
            schedule.update(objective=args.objective, block_time_mode=cfg.block_time_mode, visible_recovery=dict(
                mask_weight=1.0, wrong_weight=visible_recovery.WEIGHT, probability=visible_recovery.PROBABILITY,
                seed=visible_recovery.SEED, special_ids=sorted(special_ids),
                preferred_preceding_visible_ordinary_positions=visible_recovery.DONOR_LOOKBACK,
                fallback="all visible ordinary positions, same window, differing ID",
                reduction="separate mean per window for mask and wrong, then mean over all windows", empty_wrong="zero"))
            corruption_counts = Counter(dict.fromkeys(
                ("windows", "active_ordinary_visible", "replaced_positions", "touched_windows"), 0))
        if penalize_repetition:
            schedule.update(objective=args.objective, block_time_mode=cfg.block_time_mode, repetition=dict(
                mask_weight=1.0, weight=repetition.WEIGHT, ngram=3, block_size=repetition.BLOCK_SIZE,
                special_ids=sorted(special_ids), source="immediately preceding complete block",
                anchors="two visible ordinary tokens within current block, all three masked-slot offsets",
                gold_exempt=True, reduction=repetition.REDUCTION))
            repetition_counts = Counter(dict.fromkeys(repetition.COUNT_KEYS, 0))
        model = seed_model_then_rank(args.seed, rank,
                                     lambda: MiniDLLM(cfg).to(device))
        if device.type == "cuda":
            configure_cuda_backends()
        ddp = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                  broadcast_buffers=False)
        optimizer = build_optimizer(model, cfg)
        step = 0
        resume_cursor = 0
        if args.resume:
            saved, error = None, None
            try:
                saved = torch.load(args.resume, map_location="cpu", weights_only=False)
                if saved.get("format_version") == 2:
                    protect_outputs(args.out, args.epoch, args.resume)
                    resume_cursor = validate_step_resume(saved, cfg_values, schedule, manifest,
                                                         args.epoch, len(train), device)
                elif (saved.get("format_version") != 1 or
                      saved.get("model_version") != "v3-blockwise-800m" or
                      args.epoch != 2 or saved["epoch"] != args.epoch - 1 or
                      saved["config"] != cfg_values or saved["schedule"] != schedule or
                      saved["manifest"] != manifest or saved["sampler_epoch"] != args.epoch - 1 or
                      len(saved["rng_states"]) != world or saved["step"] != horizon["updates_per_epoch"]):
                    raise ValueError("resume config, cache, sampler epoch, or world size mismatch")
                else:
                    protect_outputs(args.out, args.epoch, allow_previous_steps=saved["step"])
                model.load_state_dict(saved["model_state_dict"], strict=True)
                optimizer.load_state_dict(saved["optimizer_state_dict"])
                if saved.get("format_version") == 2:
                    for group in optimizer.param_groups:
                        for parameter in group["params"]:
                            if optimizer.state[parameter]["exp_avg"].shape != parameter.shape:
                                raise ValueError("resume optimizer moment shape differs from parameter")
                if device.type == "cuda":
                    for state in optimizer.state.values():
                        for key, value in state.items():
                            if isinstance(value, torch.Tensor):
                                state[key] = value.to(device)
                state = saved["rng_states"][rank]
                random.setstate(state["python"])
                torch.set_rng_state(state["cpu"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state(state["cuda"], device)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            errors = [None] * world
            dist.all_gather_object(errors, error)
            if any(errors):
                raise ValueError("resume load/validation failed: " + next(item for item in errors if item))
            step = saved["step"]
            if resume_cursor:
                if recover_visible:
                    corruption_counts = Counter(saved["rank_auxiliary_counts"][rank])
                if penalize_repetition:
                    repetition_counts = Counter(saved["rank_auxiliary_counts"][rank])
            del saved
        if args.stop_after_steps is not None and not step < args.stop_after_steps <= args.epoch * horizon["updates_per_epoch"]:
            raise ValueError("stop_after_steps must be after the resume step and within the current epoch")
        if rank == 0:
            print(f"[data] {manifest['stats']} raw_sha256={manifest['raw_sha256']} text_sha256={manifest['text_sha256']}", flush=True)
            print(f"[model] params={sum(p.numel() for p in model.parameters()):,} config={cfg_values} schedule={schedule}", flush=True)
            if args.mode == "probe":
                print("[probe] scratch initialization; no weights or optimizer loaded from a checkpoint", flush=True)
            elif args.resume:
                print(f"[resume] source={args.resume} step={step} sample_cursor={resume_cursor}", flush=True)
        epoch = args.epoch - 1 if args.mode == "train" else 0
        train.epoch = epoch
        ddp.train()
        optimizer.zero_grad(set_to_none=True)
        warmup = args.probe_warmup if args.mode == "probe" else 0
        measured = args.probe_steps if args.mode == "probe" else None
        if args.mode == "probe" and warmup + measured > horizon["updates_per_epoch"]:
            raise ValueError("probe needs more available updates than warmup + measured")
        updates = cursor_updates(resume_cursor, len(train), world, args.global_batch_size)
        rows = resume_cursor
        started = time.perf_counter()
        data_seconds = 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def save_periodic():
            local_rng = {"python": random.getstate(), "cpu": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
            local_counts = dict(corruption_counts) if recover_visible else dict(repetition_counts) if penalize_repetition else {}
            collected = [None] * world
            dist.all_gather_object(collected, (local_rng, local_counts))

            def publish():
                checkpoint = dict(model_version="v3-blockwise-800m", format_version=2,
                                  checkpoint_kind="pretrain_step", config=cfg_values, schedule=schedule,
                                  manifest=manifest, model_state_dict=model.state_dict(),
                                  optimizer_state_dict=optimizer.state_dict(), epoch=args.epoch,
                                  sampler_epoch=epoch, step=step, sample_cursor=rows,
                                  rng_states=[item[0] for item in collected],
                                  rank_auxiliary_counts=[item[1] for item in collected])
                path = f"{args.out}.step{step}"
                atomic_new_save(checkpoint, path)
                prune_step_checkpoints(args.out, args.keep_last)
                print(f"[save_step] path={path} step={step} sample_cursor={rows}", flush=True)
            rank0_call(publish, "periodic checkpoint")

        last_loss = None
        for group, final, indices in batches(train, args.seed, epoch, rank, world,
                                              args.global_batch_size, args.batch_size, start_cursor=resume_cursor):
            data_started = time.perf_counter()
            batch = collate_blocks([train[i] for i in indices] if indices else [train[0]],
                                   cfg.mask_token_id)
            loss_options = {}
            if recover_visible:
                batch, wrong, counts = visible_recovery.corrupt_batch(batch, indices or [0], special_ids)
                loss_options["wrong_positions"] = wrong
                if indices:
                    corruption_counts.update(counts)
            if penalize_repetition:
                candidates, counts = repetition.build_candidates(batch, special_ids)
                loss_options["repetition_candidates"] = candidates
                if indices:
                    repetition_counts.update(counts)
            if args.mode == "probe" and updates >= warmup:
                data_seconds += time.perf_counter() - data_started
            with ddp.no_sync() if not final else nullcontext():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = block_loss(ddp, batch, device, **loss_options)
                last_loss = loss
                (loss * (len(indices) * world / group)).backward()
            if not final:
                continue
            lr = lr_at(step, args.lr, args.warmup_steps, horizon["decay_steps"], min_lr_ratio=0.1)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            updates += 1
            rows += group
            if rank == 0 and (updates % args.log_every == 0 or args.mode == "probe" and updates == warmup + measured):
                print(f"[step] epoch={epoch + 1} step={step} loss={last_loss.item():.5f} lr={lr:.8g} grad_norm={norm.item():.4f} rows={rows}", flush=True)
            if args.mode == "train":
                stopping = args.stop_after_steps == step and rows < len(train)
                if step % args.save_every == 0 or stopping:
                    save_periodic()
                if stopping:
                    if rank == 0:
                        print(f"[stopped] step={step} sample_cursor={rows}; epoch incomplete", flush=True)
                    return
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
        if recover_visible:
            count_keys = sorted(corruption_counts)
            totals = torch.tensor([corruption_counts[key] for key in count_keys], dtype=torch.long, device=device)
            dist.all_reduce(totals)
            global_counts = dict(zip(count_keys, totals.tolist()))
            if global_counts["windows"] != rows:
                raise RuntimeError("visible recovery window coverage differs from epoch coverage")
            if rank == 0:
                print(f"[visible_recovery] {json.dumps(global_counts, sort_keys=True)}", flush=True)
        if penalize_repetition:
            totals = torch.tensor([repetition_counts[key] for key in repetition.COUNT_KEYS],
                                  dtype=torch.long, device=device)
            dist.all_reduce(totals)
            global_repetition_counts = dict(zip(repetition.COUNT_KEYS, totals.tolist()))
            if global_repetition_counts["windows"] != rows:
                raise RuntimeError("repetition candidate window coverage differs from epoch coverage")
            if rank == 0:
                print(f"[repetition] {json.dumps(global_repetition_counts, sort_keys=True)}", flush=True)
        # Fixed windows: seed and epoch 0 regardless of training epoch; evaluation only on rank 0.
        def evaluate():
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
            return evaluation
        evaluation = rank0_call(evaluate, "holdout evaluation")
        rng = {"python": random.getstate(), "cpu": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
        states = [None] * world
        dist.all_gather_object(states, rng)
        def save_epoch():
            checkpoint = dict(model_version="v3-blockwise-800m", format_version=1,
                              config=cfg_values, schedule=schedule, manifest=manifest,
                              model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                              rng_states=states, epoch=args.epoch, sampler_epoch=args.epoch,
                              step=step, eval_loss=evaluation)
            if recover_visible:
                checkpoint["visible_recovery_counts"] = global_counts
            if penalize_repetition:
                checkpoint["repetition_counts"] = global_repetition_counts
            atomic_new_save(checkpoint, f"{args.out}.epoch{args.epoch}")
            if args.epoch == 2:
                atomic_new_save(checkpoint, args.out)
            print(f"[save] epoch={args.epoch} step={step}", flush=True)
        rank0_call(save_epoch, "epoch checkpoint")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
