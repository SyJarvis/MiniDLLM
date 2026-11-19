"""First SFT baseline: explicit prepare/check/train; explicit training and full-state resume."""

import argparse
import json
import math
import os
import random

import numpy as np
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

from pretrain_v2 import build_optimizer, load_minidllm_v2
from pretrain_v3 import block_loss, collate_blocks
from pretrain_v3_800m_data import epoch_indices, file_sha
from pretrain_v3_800m_ddp import atomic_new_save, config_800m, configure_cuda_backends, lr_at
from sft_data import SFTBlocks, check_cache, prepare

CONFIG_KEYS = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "head_dim",
               "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta")


def model_config(cfg):
    return {key: getattr(cfg, key) for key in CONFIG_KEYS}


def validate_initialization(saved, cfg, manifest):
    """Accept epoch1 pretraining weights only, never SFT/resume optimizer state."""
    settings = manifest["settings"]
    provenance = saved.get("manifest", {})
    if (saved.get("model_version") != "v3-blockwise-800m" or saved.get("format_version") != 1
            or saved.get("epoch") != 1 or saved.get("config") != model_config(cfg)):
        raise ValueError("initial checkpoint must be epoch1 pretrain with exact architecture/config")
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
                on_metrics=None):
    """Keep the single-process update groups, permutation and sample-mean objective."""
    rank, world = distributed_info()
    dataset.epoch = epoch
    model.train()
    a, b = epoch_indices(len(dataset), cfg.seed, epoch) if len(dataset) > 1 else (1, 0)
    for start in range(sample_cursor, len(dataset), global_batch_size):
        if max_steps is not None and step >= max_steps:
            break
        count = min(global_batch_size, len(dataset) - start)
        optimizer.zero_grad(set_to_none=True)
        weighted = torch.zeros((), dtype=torch.float64, device=cfg.device)
        rounds = math.ceil(count / (world * batch_size))
        for micro in range(rounds):
            left = start + micro * world * batch_size + rank * batch_size
            indices = [(a * i + b) % len(dataset)
                       for i in range(left, min(left + batch_size, start + count))]
            # Empty ranks still participate in forward/backward, but contribute zero
            # samples and zero gradients. No sample is duplicated in the objective.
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
        # Existing cosine uses step+1; retain the original nonzero final LR.
        lr = lr_at(step, cfg.lr, cfg.warmup_steps, total_steps + 1)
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
        if args.max_seq_len > cfg.max_seq_len:
            parser.error(f"max_seq_len exceeds model context {cfg.max_seq_len}")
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
    if any(getattr(args, name) is not None for name in ("data_path", "tokenizer_path", "max_seq_len",
           "block_size", "eval_fraction", "reasoning_policy", "tool_policy", "long_context_policy")):
        parser.error("train uses immutable cache settings; do not pass prepare options")
    protect_outputs(args.init, args.out, args.epochs, args.cache, args.resume)
    if not manifest["stats"]["train_blocks"] or not manifest["stats"]["eval_blocks"]:
        parser.error("training requires nonempty train and fixed evaluation splits")
    total_steps = args.epochs * math.ceil(manifest["stats"]["train_blocks"] / args.global_batch_size)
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
        run_training(args, manifest, total_steps, device)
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
    return dict(config=model_config(cfg), cache_fingerprint=manifest["fingerprint"],
                init_sha256=initial_sha, world_size=world, total_steps=total_steps,
                **{name: getattr(args, name) for name in names})


def validate_resume(saved, contract, samples):
    if (saved.get("format_version") != 2 or
            saved.get("model_version") != "v3-blockwise-800m-sft"):
        raise ValueError("resume requires a format-2 SFT checkpoint")
    if saved.get("resume_contract") != contract:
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


def run_training(args, manifest, total_steps, device):
    rank, world = distributed_info()
    cfg = config_800m(device)
    cfg.rope_theta = 10000.0
    for name in ("lr", "warmup_steps", "weight_decay", "grad_clip", "seed", "batch_size", "precision"):
        setattr(cfg, name, getattr(args, name))
    initial_sha = file_sha(args.init)
    # mmap avoids eagerly materializing the pretraining optimizer on every rank.
    saved = torch.load(args.init, map_location="cpu", weights_only=True, mmap=True)
    validate_initialization(saved, cfg, manifest)
    if file_sha(args.init) != initial_sha:
        raise ValueError("initial checkpoint changed during load")
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        configure_cuda_backends()
    model = load_minidllm_v2()(cfg)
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
    train, heldout = (SFTBlocks(args.cache, split, manifest) for split in ("train", "eval"))
    contract = resume_contract(args, cfg, manifest, initial_sha, world, total_steps)
    step, first_epoch, cursor = 0, 0, 0
    evaluation = None
    if args.resume:
        # Never broadcast a multi-GB model/Adam payload through object collectives.
        # mmap loads locally; only small error statuses are exchanged across ranks.
        saved, error = None, None
        try:
            resume_sha = file_sha(args.resume)
            saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
            validate_resume(saved, contract, len(train))
            if file_sha(args.resume) != resume_sha:
                raise ValueError("resume checkpoint changed during load")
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
    logger = WandbLogger(args, contract)
    periodic = []  # only paths successfully created by this invocation may be removed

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
                              manifest=manifest, sft_settings=vars(args), init_sha256=initial_sha,
                              initialization="epoch1_weights_only_fresh_optimizer")
            atomic_new_save(checkpoint, path)
        rank0_call(publish)
        logger.log(dict(checkpoint_saved=1, checkpoint_path=str(path),
                        checkpoint_epoch=epoch, checkpoint_cursor=sample_cursor,
                        global_step=step), step)
        if rank == 0:
            print(f"[save] step={step} epoch={epoch} cursor={sample_cursor} path={path}", flush=True)

    def on_update(step, epoch, cursor):
        if step % args.save_every:
            return
        path = f"{args.out}.step{step}"
        save_checkpoint(path, step, epoch, cursor)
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
                               total_steps=total_steps, max_steps=args.max_steps,
                               sample_cursor=cursor, on_update=on_update,
                               on_metrics=logger.log if logger.enabled else None)
            cursor = 0
            if args.max_steps is not None:
                if step >= args.max_steps:
                    break
                continue
            evaluation = evaluate(model, heldout, cfg, args.batch_size)
            logger.log(dict(eval_loss=evaluation, eval_epoch=epoch + 1,
                            eval_completed=1, global_step=step), step)
            if rank == 0:
                print(f"[eval] epoch={epoch + 1} fixed_epoch=0 blocks={len(heldout)} loss={evaluation:.6f}", flush=True)
            save_checkpoint(f"{args.out}.epoch{epoch + 1}", step, epoch + 1, 0, evaluation)
        if args.max_steps is None:
            # A completed final-epoch checkpoint is also a valid resume source.
            save_checkpoint(args.out, step, args.epochs, 0, evaluation)
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
