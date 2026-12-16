"""First SFT baseline: explicit prepare/check/train; explicit training and full-state resume."""

import argparse
import json
import math
import os
import random
from types import SimpleNamespace

import numpy as np
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from .blocks import block_loss, collate_blocks
from .config import config_800m
from .model import MiniDLLM
from .pretrain_data import (BLOCK_CAUSAL_CONTEXT, BLOCK_CAUSAL_RECIPE, BLOCK_CAUSAL_SIZE,
                            epoch_indices, file_sha)
from .sft_data import (MASK_SAMPLING_MODES, SFTBlocks, ShortAnswerSampler, TAIL_MODES,
                       check_cache, fingerprint, prepare)
from .training import atomic_new_save, build_optimizer, configure_cuda_backends, lr_at


MAX_SFT_CONTEXT = 1024
CONFIG_KEYS = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "head_dim",
               "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta")


def model_config(cfg):
    values = {key: getattr(cfg, key) for key in CONFIG_KEYS}
    values.update(use_qk_norm=getattr(cfg, "use_qk_norm", True),
                  partial_rotary_factor=getattr(cfg, "partial_rotary_factor", 0.5),
                  tie_word_embeddings=getattr(cfg, "tie_word_embeddings", False))
    return values


def validate_initialization(saved, cfg, manifest, *, pretrain_recipe=None):
    """Accept block pretraining weights only, never SFT/resume optimizer state."""
    settings = manifest["settings"]
    provenance = saved.get("manifest", {})
    if (saved.get("model_version") != "v3-blockwise-800m" or saved.get("format_version") != 1
            or saved.get("config") != model_config(cfg)):
        raise ValueError("initial checkpoint must be pretrain with exact architecture/config")
    if (not provenance.get("tokenizer_sha256") or
            provenance["tokenizer_sha256"] != manifest["tokenizer_sha256"] or
            provenance.get("vocab_size") != cfg.vocab_size or
            provenance.get("max_seq_len") != cfg.max_seq_len or
            settings["vocab_size"] != cfg.vocab_size or
            settings["mask_id"] != cfg.mask_token_id or
            settings["max_seq_len"] > cfg.max_seq_len):
        raise ValueError("checkpoint/cache tokenizer, vocabulary or context provenance mismatch")
    if "model_state_dict" not in saved:
        raise ValueError("missing initialization weights")
    if pretrain_recipe is not None:
        schedule = saved.get("schedule", {})
        if (provenance.get("version") != 2 or provenance.get("pretrain_recipe") != pretrain_recipe
                or schedule.get("pretrain_recipe") != pretrain_recipe
                or schedule.get("block_size") != settings["block_size"]
                or provenance.get("eos_id") != settings["eos_id"]):
            raise ValueError("block pretraining recipe, block size or tokenizer EOS mismatch")


def validate_stage_parent(saved, cfg, manifest):
    """Verify weight transfer across a context extension of the same SFT recipe."""
    source = saved.get("manifest", {})
    source_cfg = saved.get("config", {})
    contract = saved.get("resume_contract", {})
    settings = source.get("settings", {})
    source_context = settings.get("max_seq_len")
    step = saved.get("step")
    if (saved.get("format_version") != 2 or saved.get("model_version") != "v3-blockwise-800m-sft"
            or type(step) is not int or step < 1 or "model_state_dict" not in saved):
        raise ValueError("stage initialization requires a trained format-2 SFT parent")
    if (type(source_context) is not int or source_context >= cfg.max_seq_len
            or source_cfg != dict(model_config(cfg), max_seq_len=source_context)
            or contract.get("config") != source_cfg):
        raise ValueError("stage parent architecture or context mismatch")
    for options in (contract, saved.get("sft_settings", {})):
        if (options.get("attention_mode") != "block_causal" or options.get("tail_mode") != "fixed_visible"
                or options.get("short_answer_every", 0) != 0):
            raise ValueError("stage parent requires natural sampling and block_causal fixed_visible training")
    source_fp = fingerprint({k: v for k, v in source.items() if k != "fingerprint"})
    if (any(value != source_fp for value in
            (source.get("fingerprint"), saved.get("cache_fingerprint"), contract.get("cache_fingerprint")))
            or any(source.get(k) != manifest[k] for k in ("version", "raw_sha256", "tokenizer_sha256", "template_sha256"))
            or dict(settings, max_seq_len=cfg.max_seq_len) != manifest["settings"]
            or settings.get("vocab_size") != cfg.vocab_size or settings.get("mask_id") != cfg.mask_token_id):
        raise ValueError("stage parent cache provenance or policy mismatch")
    parent_step = saved.get("cumulative_step", step)
    if type(parent_step) is not int or parent_step < step:
        raise ValueError("invalid cumulative step in SFT parent")
    return parent_step


def protect_outputs(init, out, epochs, cache, resume=None):
    source = Path(init).resolve()
    outputs = [Path(out), *(Path(f"{out}.epoch{epoch}") for epoch in range(1, epochs + 1))]
    if resume:
        resume_path = Path(resume).resolve()
        prefix = str(Path(out).resolve())
        if (str(resume_path) == prefix or str(resume_path).startswith(prefix + ".")
                or resume_path in Path(out).resolve().parents):
            raise ValueError("resume requires a new output prefix")
    if list(Path(out).parent.glob(Path(out).name + ".step*")):
        raise FileExistsError("periodic checkpoints already exist for output prefix")
    for path in outputs:
        resolved = path.resolve()
        if resolved == source or resolved in source.parents or source in resolved.parents:
            raise ValueError("output overlaps initialization source")
        if resolved == Path(cache).resolve() or Path(cache).resolve() in resolved.parents:
            raise ValueError("output overlaps immutable cache")
        if os.path.lexists(path):
            raise FileExistsError(f"checkpoint already exists: {path}")


def distributed_info():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def require_finite(value, message):
    finite = torch.isfinite(value.detach()).all().to(dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise ValueError(message)


def train_epoch(model, optimizer, dataset, cfg, *, batch_size, global_batch_size,
                epoch, step, total_steps, max_steps=None, sample_cursor=0, on_update=None,
                on_metrics=None, pilot_end=None, short_sampler=None, fixed_lr=None):
    """Keep the single-process update groups, permutation and sample-mean objective."""
    rank, world = distributed_info()
    dataset.epoch = epoch
    model.train()
    a, b = epoch_indices(len(dataset), cfg.seed, epoch) if len(dataset) > 1 else (1, 0)
    stop_step = max_steps if max_steps is not None else pilot_end
    for start in range(sample_cursor, len(dataset), global_batch_size):
        if stop_step is not None and step >= stop_step:
            break
        count = min(global_batch_size, len(dataset) - start)
        optimizer.zero_grad(set_to_none=True)
        weighted = torch.zeros((), dtype=torch.float64, device=cfg.device)
        rounds = math.ceil(count / (world * batch_size))
        for micro in range(rounds):
            left = start + micro * world * batch_size + rank * batch_size
            positions = range(left, min(left + batch_size, start + count))
            indices = [(a * i + b) % len(dataset) for i in positions]
            if short_sampler is not None:
                indices = [short_sampler.index_for(i, base, epoch) for i, base in zip(positions, indices)]
            # Empty ranks still participate in forward/backward, but contribute zero
            # samples and zero gradients.
            batch = collate_blocks([dataset[i] for i in indices] if indices else [dataset[0]],
                                   cfg.mask_token_id)
            sync = model.no_sync() if isinstance(model, DDP) and micro < rounds - 1 else nullcontext()
            with sync:
                with (torch.autocast("cuda", dtype=torch.bfloat16)
                      if getattr(cfg, "precision", "fp32") == "bf16" else nullcontext()):
                    loss = block_loss(model, batch, cfg.device)
                require_finite(loss, "non-finite training loss")
                # DDP averages gradients across ranks; undo that averaging.
                (loss * (len(indices) * world / count)).backward()
            weighted += loss.detach().double() * len(indices) / count
        if world > 1:
            dist.all_reduce(weighted)
        # The final update reaches the built-in 10% floor after linear warmup.
        lr = fixed_lr if fixed_lr is not None else lr_at(
            step, cfg.lr, cfg.warmup_steps, total_steps, min_lr_ratio=0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if on_metrics is not None:
            on_metrics(dict(train_loss=weighted.item(), lr=lr, grad_norm=norm.item(),
                            epoch=epoch + 1, samples=count,
                            samples_seen=epoch * len(dataset) + start + count, global_step=step), step)
        if on_update is not None and max_steps is None:
            on_update(step, epoch, start + count)
        if rank == 0:
            print(f"[step] epoch={epoch + 1} step={step} samples={count} loss={weighted.item():.6f} lr={lr:.6g} grad_norm={norm.item():.5f}", flush=True)
    return step


def evaluate(model, dataset, cfg, batch_size):
    rank, world = distributed_info()
    # DDP forwards can synchronize buffers; uneven evaluation shards must use
    # the unwrapped module so ranks with zero batches can safely reach reduction.
    model = model.module if isinstance(model, DDP) else model
    model.eval()
    dataset.epoch = 0
    totals = torch.zeros(2, dtype=torch.float64, device=cfg.device)
    with torch.inference_mode():
        shard = range(rank, len(dataset), world)
        for left in range(0, len(shard), batch_size):
            items = [dataset[i] for i in shard[left:left + batch_size]]
            with (torch.autocast("cuda", dtype=torch.bfloat16)
                  if getattr(cfg, "precision", "fp32") == "bf16" else nullcontext()):
                value = block_loss(model, collate_blocks(items, cfg.mask_token_id), cfg.device)
            totals[0] += value.double() * len(items)
            totals[1] += len(items)
    if world > 1:
        dist.all_reduce(totals)
    if not torch.isfinite(totals).all().item():
        raise ValueError("non-finite eval loss")
    return (totals[0] / totals[1]).item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "check", "train"), required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--data_path")
    parser.add_argument("--tokenizer_path")
    parser.add_argument("--max_seq_len", type=int)
    parser.add_argument("--block_size", type=int)
    parser.add_argument("--eval_fraction", type=float)
    parser.add_argument("--reasoning_policy", choices=("drop", "exclude"))
    parser.add_argument("--tool_policy", choices=("exclude",))
    parser.add_argument("--long_context_policy", choices=("skip_turn",))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--init")
    parser.add_argument("--out")
    parser.add_argument("--resume", help="explicit format-2 SFT checkpoint; requires a new --out")
    parser.add_argument("--attention_mode", choices=("full", "block_causal"), default="full",
                        help="attention visibility in SFT train and validation (default: full)")
    parser.add_argument("--tail_mode", choices=TAIL_MODES, default="native",
                        help="native keeps the cache unchanged; cropped_matched and fixed_visible "
                             "share rows with room for a full answer block in train and validation")
    parser.add_argument("--short_answer_every", type=int, default=0, metavar="N",
                        help="replace one slot per N training positions with a 1-8 token answer; 0 disables")
    parser.add_argument("--mask_sampling", choices=MASK_SAMPLING_MODES, default="full_partial_50pct",
                        help="training mask count distribution; fixed validation always uses full_partial_50pct")
    parser.add_argument("--pilot_steps", type=int, nargs="+", default=[], metavar="STEP",
                        help="validate and retain checkpoints at these global steps, then stop "
                             "after the last; learning rate follows the full --epochs horizon")
    horizons = parser.add_mutually_exclusive_group()
    horizons.add_argument("--stage_steps", type=int, metavar="N",
                        help="start a longer-context stage from --init SFT weights with a fresh N-update "
                             "schedule, and evaluate/save .stepN at completion")
    horizons.add_argument("--sft_steps", type=int, metavar="N",
                          help="start first SFT from block_causal_1024 pretrain weights, with a fresh "
                               "N-update schedule, and evaluate/save .stepN at completion")
    horizons.add_argument("--extend_to_epoch", metavar="SOURCE_SFT",
                          help="continue a completed bounded SFT checkpoint through its first eligible "
                               "epoch, retaining Adam/RNG/cursor at its terminal learning-rate floor")
    parser.add_argument("--eval_every", type=int, default=0,
                        help="full fixed evaluation interval during extend_to_epoch; 0 means epoch end only")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--keep_last", type=int, default=3)
    parser.add_argument("--wandb_project")
    parser.add_argument("--wandb_mode", choices=("offline", "online", "disabled"), default="disabled")
    parser.add_argument("--wandb_dir")
    parser.add_argument("--wandb_name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--global_batch_size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup_steps", type=int)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--grad_clip", type=float)
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--max_steps", type=int,
                        help="bounded probe: stop at this total update count; no eval or checkpoints")
    args = parser.parse_args(argv)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1 and args.mode != "train":
        parser.error("prepare/check require a single process")
    if args.max_steps is not None and (args.mode != "train" or args.max_steps < 1):
        parser.error("max_steps requires train and a positive update limit")
    bounded_steps = args.stage_steps if args.stage_steps is not None else args.sft_steps
    if args.extend_to_epoch:
        if (args.mode != "train" or args.epochs != 1 or args.max_steps is not None or args.pilot_steps
                or args.attention_mode != "block_causal" or args.tail_mode != "fixed_visible"
                or args.short_answer_every or args.max_seq_len != BLOCK_CAUSAL_CONTEXT):
            parser.error("extend_to_epoch requires natural block_causal fixed_visible training, "
                         "epochs 1 and the existing 1024 context, without pilot_steps/max_steps")
    if args.eval_every < 0 or (args.eval_every and not args.extend_to_epoch):
        parser.error("eval_every must be nonnegative and requires extend_to_epoch")
    if bounded_steps is not None:
        if (args.mode != "train" or bounded_steps < 1 or args.max_steps is not None or args.pilot_steps
                or args.attention_mode != "block_causal" or args.tail_mode != "fixed_visible"
                or args.short_answer_every or args.max_seq_len is None or not 4 <= args.max_seq_len <= MAX_SFT_CONTEXT):
            parser.error("stage_steps/sft_steps require natural block_causal fixed_visible train, "
                         "max_seq_len and positive schedule length excluding pilot_steps/max_steps")
    if args.short_answer_every < 0:
        parser.error("short_answer_every must be nonnegative")
    if args.short_answer_every and (args.mode != "train" or args.attention_mode != "block_causal"
                                    or args.tail_mode != "fixed_visible"):
        parser.error("short_answer_every requires train with block_causal attention and fixed_visible tail")
    if args.mode != "train" and (args.pilot_steps or args.attention_mode != "full" or args.tail_mode != "native"):
        parser.error("pilot_steps, attention_mode and tail_mode apply to train")
    if args.mode != "train" and args.mask_sampling != "full_partial_50pct":
        parser.error("mask_sampling applies to train")
    if args.pilot_steps and (args.max_steps is not None or args.pilot_steps[0] < 1
                             or args.pilot_steps != sorted(set(args.pilot_steps))):
        parser.error("pilot_steps requires increasing positive steps and excludes max_steps")
    if args.save_every < 1 or args.keep_last < 1:
        parser.error("save_every and keep_last must be positive")
    if args.resume is not None and args.mode != "train":
        parser.error("resume requires train")
    if args.wandb_mode != "disabled" and (args.mode != "train" or not args.wandb_project):
        parser.error("enabled wandb requires train and explicit --wandb_project")
    if args.mode == "prepare":
        required = ("data_path", "tokenizer_path", "max_seq_len", "block_size", "eval_fraction",
                    "reasoning_policy", "tool_policy", "long_context_policy", "seed")
        if any(getattr(args, name) is None for name in required):
            parser.error("prepare requires explicit " + ", ".join(required))
        cfg = config_800m("cpu")  # configuration only; no model allocated
        if args.max_seq_len > MAX_SFT_CONTEXT:
            parser.error(f"max_seq_len exceeds supported SFT context {MAX_SFT_CONTEXT}")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True,
                                                  trust_remote_code=False)
        result = prepare(args.data_path, args.cache, tokenizer, args.tokenizer_path,
                         max_seq_len=args.max_seq_len, block_size=args.block_size,
                         vocab_size=cfg.vocab_size, mask_id=cfg.mask_token_id,
                         eval_fraction=args.eval_fraction, seed=args.seed,
                         reasoning_policy=args.reasoning_policy, tool_policy=args.tool_policy,
                         long_context_policy=args.long_context_policy)
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    manifest = check_cache(args.cache)
    if args.mode == "check":
        print(json.dumps(manifest, sort_keys=True), flush=True)
        return
    required = ("init", "out", "epochs", "batch_size", "global_batch_size", "lr", "warmup_steps",
                "weight_decay", "grad_clip", "precision", "device", "seed")
    if any(getattr(args, name) is None for name in required):
        parser.error("train requires explicit " + ", ".join(required))
    if (args.epochs < 1 or args.batch_size < 1 or args.global_batch_size < args.batch_size
            or args.warmup_steps < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
        parser.error("invalid explicit training hyperparameters")
    if args.max_seq_len is not None and (args.max_seq_len != manifest["settings"]["max_seq_len"]
                                         or not 4 <= args.max_seq_len <= MAX_SFT_CONTEXT):
        parser.error("train max_seq_len must match the cache and supported SFT context")
    if (args.sft_steps is not None or args.extend_to_epoch) and (args.max_seq_len != BLOCK_CAUSAL_CONTEXT or
                                       manifest["settings"]["block_size"] != BLOCK_CAUSAL_SIZE):
        parser.error("sft_steps requires a 1024-context cache with 16-token answer blocks")
    if any(getattr(args, name) is not None for name in ("data_path", "tokenizer_path",
           "block_size", "eval_fraction", "reasoning_policy", "tool_policy", "long_context_policy")):
        parser.error("train uses immutable cache settings; do not pass prepare options")
    protect_outputs(args.init, args.out, args.epochs, args.cache, args.resume)
    if args.extend_to_epoch:
        protect_outputs(args.extend_to_epoch, args.out, args.epochs, args.cache, args.extend_to_epoch)
    train, heldout = (SFTBlocks(args.cache, split, manifest, block_causal=args.attention_mode == "block_causal",
                                tail_mode=args.tail_mode, mask_sampling=args.mask_sampling)
                       for split in ("train", "eval"))
    if not len(train) or not len(heldout):
        parser.error("training requires eligible blocks in both train and fixed evaluation splits")
    # Preserve legacy horizons; new uniform-count runs finish the eligible view.
    horizon_samples = (len(train) if args.mask_sampling == "uniform_count"
                       else manifest["stats"]["train_blocks"])
    total_steps = args.epochs * math.ceil(horizon_samples / args.global_batch_size)
    if bounded_steps is not None:
        total_steps = bounded_steps
    elif args.extend_to_epoch:
        total_steps = math.ceil(len(train) / args.global_batch_size)
    last_requested = bounded_steps or max(args.pilot_steps, default=0)
    if last_requested > args.epochs * math.ceil(len(train) / args.global_batch_size):
        parser.error("requested training steps exceed available updates on eligible training blocks")
    if args.warmup_steps > total_steps:
        parser.error("warmup exceeds total SFT steps")
    if args.precision == "bf16" and args.device != "cuda":
        parser.error("bf16 requires CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = args.device
    if world > 1:
        if any(name not in os.environ for name in ("RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")):
            parser.error("distributed train requires torchrun environment")
        local_rank = int(os.environ["LOCAL_RANK"])
        if args.device == "cuda":
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("CUDA device does not support native bf16")
    if world > 1:
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        run_training(args, manifest, total_steps, device, train, heldout)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def rank0_call(action, label="checkpoint IO"):
    """Broadcast IO failures before any rank can enter the next collective."""
    rank, world = distributed_info()
    result = [None, None]
    if rank == 0:
        try:
            result[1] = action()
        except Exception as exc:
            result[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(result, src=0)
    if result[0] is not None:
        raise RuntimeError(f"rank0 {label} failed: " + result[0])
    return result[1]


def capture_rng(device):
    numpy = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                numpy=(numpy[0], numpy[1].tolist(), numpy[2], numpy[3], numpy[4]),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu())


class WandbLogger:
    """Optional rank-zero logging; synchronous failures and RNG-neutral SDK calls."""

    def __init__(self, args, contract):
        self.device = args.device
        self.enabled = getattr(args, "wandb_mode", "disabled") != "disabled"
        self.run = None
        if self.enabled:
            def initialize():
                import wandb  # optional dependency; disabled mode never imports it
                if args.wandb_dir:
                    Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
                self.run = wandb.init(project=args.wandb_project, mode=args.wandb_mode,
                                      dir=args.wandb_dir, name=args.wandb_name,
                                      config=dict(contract, resume_source=args.resume,
                                                  output_prefix=args.out))
                if self.run is None:
                    raise RuntimeError("wandb.init returned no run")
            self.call(initialize)

    def call(self, action):
        if not self.enabled:
            return
        def isolated():
            state = capture_rng(self.device)
            try:
                action()
            finally:
                restore_rng(state, self.device)
        rank0_call(isolated, label="W&B")

    def log(self, metrics, step):
        # Multiple events at one optimizer step (train/eval/save) share one row.
        self.call(lambda: self.run.log(metrics, step=step, commit=False))

    def finish(self):
        self.call(lambda: self.run.finish())


def resume_contract(args, cfg, manifest, initial_sha, world, total_steps):
    names = ("epochs", "batch_size", "global_batch_size", "lr", "warmup_steps",
             "weight_decay", "grad_clip", "precision", "device", "seed")
    contract = dict(config=model_config(cfg), cache_fingerprint=manifest["fingerprint"],
                    init_sha256=initial_sha, world_size=world, total_steps=total_steps,
                    lr_schedule="linear_warmup_cosine", min_lr_ratio=0.1,
                    attention_mode=getattr(args, "attention_mode", "full"),
                    mask_sampling=getattr(args, "mask_sampling", "full_partial_50pct"),
                    eval_mask_sampling="full_partial_50pct",
                    **{name: getattr(args, name) for name in names})
    if getattr(args, "tail_mode", "native") != "native":
        contract["tail_mode"] = args.tail_mode
    if getattr(args, "short_answer_every", 0):
        contract["short_answer_every"] = args.short_answer_every
    if getattr(args, "stage_steps", None) is not None:
        contract["stage_steps"] = args.stage_steps
    if getattr(args, "sft_steps", None) is not None:
        contract["sft_steps"] = args.sft_steps
    return contract


def validate_resume(saved, contract, samples):
    if (saved.get("format_version") != 2 or
            saved.get("model_version") != "v3-blockwise-800m-sft"):
        raise ValueError("resume requires a format-2 SFT checkpoint")
    # An absent field retains the behavior used before that option was added.
    saved_contract = saved.get("resume_contract")
    if (not isinstance(saved_contract, dict)
            or saved_contract.get("lr_schedule") != contract["lr_schedule"]
            or saved_contract.get("min_lr_ratio") != contract["min_lr_ratio"]):
        raise ValueError("resume LR schedule missing or mismatch; use the checkpoint's frozen code "
                         "for legacy SFT schedules")
    defaults = {"attention_mode": "full", "tail_mode": "native", "short_answer_every": 0,
                "mask_sampling": "full_partial_50pct", "eval_mask_sampling": "full_partial_50pct"}
    if not isinstance(saved_contract, dict) or (defaults | saved_contract) != (defaults | contract):
        raise ValueError("resume configuration/provenance/LR horizon mismatch")
    epoch, cursor, step = (saved.get(key) for key in ("epoch", "sample_cursor", "step"))
    if any(type(value) is not int for value in (epoch, cursor, step)):
        raise ValueError("invalid resume cursor/step")
    batch = contract["global_batch_size"]
    per_epoch = math.ceil(samples / batch)
    if (not 0 <= epoch <= contract["epochs"] or not 0 <= cursor <= samples
            or (cursor != samples and cursor % batch) or (epoch == contract["epochs"] and cursor)
            or step != epoch * per_epoch + math.ceil(cursor / batch)):
        raise ValueError("invalid resume cursor/step")
    if (not isinstance(saved.get("rng_states"), list) or
            len(saved["rng_states"]) != contract["world_size"] or
            "model_state_dict" not in saved or "optimizer_state_dict" not in saved):
        raise ValueError("incomplete resume state")
    try:
        for state in saved["rng_states"]:
            random.Random().setstate(state["python"])
            torch.Generator().set_state(state["torch"])
            numpy = state["numpy"]
            np.random.RandomState().set_state(
                (numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
            if contract["device"] == "cuda" and (
                    not torch.is_tensor(state["cuda"]) or state["cuda"].dtype != torch.uint8
                    or state["cuda"].ndim != 1 or not state["cuda"].numel()):
                raise ValueError("invalid CUDA RNG")
    except (KeyError, TypeError, ValueError, RuntimeError, IndexError) as exc:
        raise ValueError("invalid resume RNG state") from exc


def extension_contract(saved, args, cfg, manifest, initial_sha, source_sha, world, samples):
    """Authorize one completed bounded SFT stage to finish its original data epoch."""
    previous = saved.get("resume_contract", {})
    if not isinstance(previous, dict):
        raise ValueError("extension source requires a resume contract")
    source_steps = previous.get("sft_steps")
    if (type(source_steps) is not int or source_steps < 1 or args.epochs != 1
            or args.attention_mode != "block_causal" or args.tail_mode != "fixed_visible"
            or args.short_answer_every or args.max_seq_len != cfg.max_seq_len
            or cfg.max_seq_len != BLOCK_CAUSAL_CONTEXT):
        raise ValueError("extension requires a completed natural 1024-context first SFT stage")
    source_args = SimpleNamespace(**vars(args))
    source_args.sft_steps, source_args.stage_steps = source_steps, None
    source_args.extend_to_epoch, source_args.eval_every = None, 0
    original = resume_contract(source_args, cfg, manifest, initial_sha, world, source_steps)
    validate_resume(saved, original, samples)
    if (saved["step"] != source_steps or saved["epoch"] != 0
            or not 0 < saved["sample_cursor"] < samples
            or source_steps <= args.warmup_steps
            or saved.get("config") != model_config(cfg) or saved.get("manifest") != manifest
            or saved.get("cache_fingerprint") != manifest["fingerprint"]
            or saved.get("init_sha256") != initial_sha
            or not isinstance(saved.get("eval_loss"), (int, float))
            or not math.isfinite(saved["eval_loss"])):
        raise ValueError("extension source is not a completed bounded stage with matching provenance and cursor")
    fixed_lr = original["lr"] * original["min_lr_ratio"]
    groups = saved["optimizer_state_dict"].get("param_groups", [])
    if (not math.isfinite(fixed_lr) or fixed_lr <= 0 or not groups
            or any(not math.isclose(group.get("lr", float("nan")), fixed_lr, rel_tol=1e-12, abs_tol=0.0)
                   for group in groups)):
        raise ValueError("extension source optimizer LR must match the completed stage floor")
    target_step = math.ceil(samples / args.global_batch_size)
    contract = resume_contract(args, cfg, manifest, initial_sha, world, target_step)
    contract.update(lr_schedule="constant_after_sft", eval_every=getattr(args, "eval_every", 0),
                    extension=dict(version=1, source_sha256=source_sha, source_contract=original,
                                   source_step=saved["step"], source_epoch=saved["epoch"],
                                   source_sample_cursor=saved["sample_cursor"], fixed_lr=fixed_lr,
                                   target_samples=samples, target_step=target_step))
    return contract


def run_training(args, manifest, total_steps, device, train, heldout):
    rank, world = distributed_info()
    short_sampler = ShortAnswerSampler(train, args.short_answer_every, args.seed) if args.short_answer_every else None
    cfg = config_800m(device)
    cfg.rope_theta = 10000.0
    for name in ("lr", "warmup_steps", "weight_decay", "grad_clip", "seed", "batch_size", "precision"):
        setattr(cfg, name, getattr(args, name))
    initial_sha = file_sha(args.init)
    # mmap avoids eagerly materializing the pretraining optimizer on every rank.
    saved = torch.load(args.init, map_location="cpu", weights_only=True, mmap=True)
    parent_step = None
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
    if args.stage_steps is not None:
        parent_step = validate_stage_parent(saved, cfg, manifest)
    else:
        validate_initialization(saved, cfg, manifest,
                                pretrain_recipe=BLOCK_CAUSAL_RECIPE if args.sft_steps is not None
                                or getattr(args, "extend_to_epoch", None) else None)
    if file_sha(args.init) != initial_sha:
        raise ValueError("initial checkpoint changed during load")
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        configure_cuda_backends()
    model = MiniDLLM(cfg)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    model.to(cfg.device)
    optimizer = build_optimizer(model, cfg)  # fresh for initialization; restored only by explicit resume
    raw_model = model
    if world > 1:
        model = DDP(model, device_ids=[torch.cuda.current_device()] if args.device == "cuda" else None,
                    broadcast_buffers=False)
    if args.max_steps is not None and rank == 0:
        print(f"[probe] max_steps={args.max_steps}; no evaluation or checkpoints", flush=True)
    contract = resume_contract(args, cfg, manifest, initial_sha, world, total_steps)
    extension_source = getattr(args, "extend_to_epoch", None)
    fixed_lr = None
    source_state = None
    if extension_source:
        error = None
        try:
            source_sha = file_sha(extension_source)
            source_state = torch.load(extension_source, map_location="cpu", weights_only=True, mmap=True)
            contract = extension_contract(source_state, args, cfg, manifest, initial_sha,
                                          source_sha, world, len(train))
            if file_sha(extension_source) != source_sha:
                raise ValueError("extension source changed during load")
            if total_steps != contract["total_steps"]:
                raise ValueError("extension horizon must cover the eligible training blocks")
            fixed_lr = contract["extension"]["fixed_lr"]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [error] * world
        if world > 1:
            dist.all_gather_object(errors, error)
        if any(errors):
            raise ValueError("extension source validation failed: " + next(e for e in errors if e))
    step, first_epoch, cursor = 0, 0, 0
    evaluation = None
    if args.resume or extension_source:
        # Never broadcast a multi-GB model/Adam payload through object collectives.
        # mmap loads locally; only small error statuses are exchanged across ranks.
        saved, error = None, None
        try:
            if args.resume:
                resume_sha = file_sha(args.resume)
                saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
                validate_resume(saved, contract, len(train))
                if file_sha(args.resume) != resume_sha:
                    raise ValueError("resume checkpoint changed during load")
            else:
                saved = source_state  # checked against its original, unchanged stage contract above
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [error] * world
        if world > 1:
            dist.all_gather_object(errors, error)
        if any(errors):
            raise ValueError("resume load/validation failed: " + str(next(e for e in errors if e)))
        raw_model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        step, first_epoch, cursor = saved["step"], saved["epoch"], saved["sample_cursor"]
        evaluation = saved["eval_loss"]
        restore_rng(saved["rng_states"][rank], args.device)
        del saved
    del source_state
    bounded_steps = args.stage_steps or args.sft_steps
    pilot_steps = {bounded_steps} if bounded_steps is not None else set(args.pilot_steps)
    pilot_end = max(pilot_steps, default=None)
    if pilot_end is not None and step >= pilot_end:
        raise ValueError("pilot end must be after the resume step")
    if rank == 0:
        print(f"[sft] attention_mode={args.attention_mode} tail_mode={args.tail_mode} full_horizon={total_steps} "
              f"train_blocks={len(train)} eval_blocks={len(heldout)} "
              f"mask_sampling={train.mask_sampling} eval_mask_sampling={heldout.mask_sampling} "
              f"short_answer_every={args.short_answer_every} short_pool={len(short_sampler.pool) if short_sampler else 0} "
              f"pilot_steps={args.pilot_steps} stage_steps={args.stage_steps} "
              f"sft_steps={args.sft_steps} parent_step={parent_step}", flush=True)
        if extension_source:
            print(f"[extend] source={extension_source} source_sha256={contract['extension']['source_sha256']} "
                  f"step={step} epoch={first_epoch} sample_cursor={cursor} target_step={total_steps} "
                  f"target_samples={len(train)} fixed_lr={fixed_lr:.8g} eval_every={args.eval_every}", flush=True)
    logger = WandbLogger(args, contract)
    periodic = []  # only paths successfully created by this invocation may be removed
    last_eval_step = None

    def evaluate_step(step, epoch):
        nonlocal last_eval_step, evaluation
        if last_eval_step != step:
            state = capture_rng(args.device) if extension_source else None
            try:
                evaluation = evaluate(model, heldout, cfg, args.batch_size)
            finally:
                if state is not None:
                    restore_rng(state, args.device)
                model.train()
            last_eval_step = step
            logger.log(dict(eval_loss=evaluation, eval_epoch=epoch + 1,
                            eval_completed=1, global_step=step), step)
            if rank == 0:
                print(f"[eval] epoch={epoch + 1} fixed_epoch=0 blocks={len(heldout)} "
                      f"loss={evaluation:.6f} step={step}", flush=True)
        return evaluation

    def save_checkpoint(path, step, epoch, sample_cursor, evaluation=None):
        weight_checks = torch.stack([p.detach().isfinite().all() for p in raw_model.parameters()])
        require_finite(torch.where(weight_checks, 0.0, float("nan")),
                       "non-finite checkpoint weights")
        rng = capture_rng(args.device)
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, rng)
        else:
            states[0] = rng

        def publish():
            checkpoint = dict(model_version="v3-blockwise-800m-sft", format_version=2,
                              config=model_config(cfg), model_state_dict=raw_model.state_dict(),
                              optimizer_state_dict=optimizer.state_dict(), epoch=epoch, step=step,
                              sample_cursor=sample_cursor, rng_states=states, resume_contract=contract,
                              eval_loss=evaluation, cache_fingerprint=manifest["fingerprint"],
                              manifest=manifest, sft_settings=dict(vars(args), eval_mask_sampling=heldout.mask_sampling),
                              init_sha256=initial_sha, initialization="weights_only_fresh_optimizer")
            if parent_step is not None:
                checkpoint.update(initialization="sft_weights_only_fresh_optimizer",
                                  parent_step=parent_step, cumulative_step=parent_step + step)
            if args.sft_steps is not None:
                checkpoint["pretrain_recipe"] = BLOCK_CAUSAL_RECIPE
            if extension_source:
                checkpoint.update(initialization="sft_full_epoch_continuation",
                                  pretrain_recipe=BLOCK_CAUSAL_RECIPE,
                                  extension_source_sha256=contract["extension"]["source_sha256"])
            atomic_new_save(checkpoint, path)
        rank0_call(publish)
        logger.log(dict(checkpoint_saved=1, checkpoint_path=str(path),
                        checkpoint_epoch=epoch, checkpoint_cursor=sample_cursor,
                        global_step=step), step)
        if rank == 0:
            print(f"[save] step={step} epoch={epoch} cursor={sample_cursor} path={path}", flush=True)

    def on_update(step, epoch, cursor):
        milestone = step in pilot_steps
        evaluate_due = milestone or (extension_source and args.eval_every and step % args.eval_every == 0)
        if evaluate_due:
            evaluate_step(step, epoch)
        if not milestone and step % args.save_every:
            return
        path = f"{args.out}.step{step}"
        save_checkpoint(path, step, epoch, cursor, evaluation if last_eval_step == step else None)
        if milestone:
            return  # pilot checkpoints are excluded from rolling retention
        periodic.append(path)

        def prune():
            while len(periodic) > args.keep_last:
                os.unlink(periodic[0])
                periodic.pop(0)
        rank0_call(prune)
        # Keep the bookkeeping identical across ranks without doing non-rank0 IO.
        if rank != 0:
            del periodic[:-args.keep_last]

    try:
        for epoch in range(first_epoch, args.epochs):
            step = train_epoch(model, optimizer, train, cfg, batch_size=args.batch_size,
                               global_batch_size=args.global_batch_size, epoch=epoch, step=step,
                               total_steps=total_steps, max_steps=args.max_steps, pilot_end=pilot_end,
                               sample_cursor=cursor, on_update=on_update, short_sampler=short_sampler,
                               on_metrics=logger.log if logger.enabled else None, fixed_lr=fixed_lr)
            cursor = 0
            if step == pilot_end:
                return  # the milestone has been evaluated and saved with its precise cursor
            if args.max_steps is not None:
                if step >= args.max_steps:
                    break
                continue
            evaluation = evaluate_step(step, epoch)
            save_checkpoint(f"{args.out}.epoch{epoch + 1}", step, epoch + 1, 0, evaluation)
        if args.max_steps is None:
            # A completed final-epoch checkpoint is also a valid resume source.
            save_checkpoint(args.out, step, args.epochs, 0, evaluation)
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
