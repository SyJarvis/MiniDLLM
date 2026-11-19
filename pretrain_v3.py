"""Scratch blockwise diffusion pretraining for MiniDLLM v2 architecture.

The first --max_rows raw JSONL rows are training candidates. Holdout candidates
start at the next raw row. No pretrained weights load.
"""

import argparse
from array import array
import hashlib
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from block_sample_v3 import build_block_sample
from config import MiniDLLMConfig
from data import MiniDLLMData
from pretrain_v2 import build_optimizer, load_minidllm_v2


class BlockDataset(Dataset):
    """Two randomly placed windows per row, resampled each epoch."""

    def __init__(self, sequences, block_size, mask_id):
        self.sequences = sequences
        self.block_size = block_size
        self.mask_id = mask_id
        self.epoch = 0

    def __len__(self):
        return 2 * len(self.sequences)

    def __getitem__(self, index):
        ids = self.sequences[index // 2]
        n = len(ids)
        full = self.epoch % 2 == index % 2 or self.block_size == 1
        upper = min(16, n - 1) if index % 2 == 0 else n - 1
        if not full:
            upper = min(upper, n - 2)
        prefix = random.randint(1, upper)
        block_len = min(self.block_size, n - prefix)
        if full:
            positions = range(block_len)
        else:
            count = random.randint(1, block_len - 1)
            positions = random.sample(range(block_len), count)
        return build_block_sample(torch.tensor(ids, dtype=torch.long), prefix,
                                  self.block_size, positions, self.mask_id)


def collate_blocks(batch, mask_id):
    length = max(item[4] for item in batch)
    inputs = torch.full((len(batch), length), mask_id, dtype=torch.long)
    targets = torch.full_like(inputs, mask_id)
    pred = torch.zeros_like(inputs, dtype=torch.bool)
    valid = torch.zeros_like(pred)
    times = torch.empty(len(batch), dtype=torch.float32)
    for i, (masked, target, mask, t, n) in enumerate(batch):
        inputs[i, :n] = masked[0]
        targets[i, :n] = target[0]
        pred[i, :n] = mask[0]
        valid[i, :n] = True
        times[i] = t[0]
    return inputs, targets, pred, times, valid


def block_loss(model, batch, device):
    inputs, targets, pred, times, valid = (x.to(device) for x in batch)
    logits = model(inputs, times, key_valid=valid)
    per_token = F.cross_entropy(logits[pred], targets[pred], reduction="none")
    row = pred.nonzero(as_tuple=True)[0]
    totals = per_token.new_zeros(inputs.size(0)).index_add(0, row, per_token)
    return (totals / pred.sum(dim=1)).mean()


def load_split(path, data, max_rows, holdout_rows):
    """Hash the entire file; tokenize only selected unique, valid rows."""
    train, holdout = [], []
    seen = set()
    digest = hashlib.sha256()
    stats = {"train": 0, "holdout": 0, "duplicates": 0,
             "invalid": 0, "short": 0, "raw_rows": 0}
    with open(path, "rb") as source:
        for index, raw in enumerate(source):
            digest.update(raw)
            stats["raw_rows"] += 1
            if index >= max_rows and len(holdout) >= holdout_rows:
                continue
            try:
                text = json.loads(raw)["text"]
                if not isinstance(text, str) or not text:
                    raise ValueError("missing text")
            except (ValueError, TypeError, KeyError):
                stats["invalid"] += 1
                continue
            key = hashlib.sha256(text.encode("utf-8")).digest()
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            ids = data.encode(text, max_len=data.config.max_seq_len)
            if len(ids) < 4:
                stats["short"] += 1
                continue
            if index < max_rows:
                train.append(array("I", ids))
                stats["train"] += 1
            else:
                holdout.append(array("I", ids))
                stats["holdout"] += 1
    return train, holdout, digest.hexdigest(), stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--max_rows", type=int, default=500000)
    ap.add_argument("--holdout_rows", type=int, default=256)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16, help="microbatch size")
    ap.add_argument("--global_batch_size", type=int, default=None)
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--rope_theta", type=float, default=10000.0)
    ap.add_argument("--out", default="out/pretrain_v3.pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    global_batch = args.global_batch_size or args.batch_size
    if args.max_rows < 1 or args.holdout_rows < 0 or args.epochs < 1 or args.batch_size < 1 or args.block_size < 1:
        ap.error("invalid row count, epoch, batch size or block size")
    if global_batch < args.batch_size or global_batch % args.batch_size:
        ap.error("--global_batch_size must be a multiple of --batch_size")
    if args.max_steps is not None and args.max_steps < 1:
        ap.error("--max_steps must be positive")
    if args.lr is not None and args.lr <= 0 or args.rope_theta <= 0:
        ap.error("lr and rope_theta must be positive")
    for path in (args.out, *(f"{args.out}.epoch{n}" for n in range(1, args.epochs + 1))):
        if os.path.exists(path):
            ap.error(f"checkpoint already exists: {path}")

    cfg = MiniDLLMConfig(device=args.device, batch_size=args.batch_size)
    cfg.rope_theta = args.rope_theta
    cfg.lr = args.lr if args.lr is not None else 1e-4
    cfg.warmup_steps = 200
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    data = MiniDLLMData(cfg)
    train, heldout, sha, stats = load_split(args.data_path or cfg.data_path, data,
                                            args.max_rows, args.holdout_rows)
    print(f"[data] sha256={sha} split={stats}", flush=True)
    if not train:
        ap.error("no valid training rows")
    dataset = BlockDataset(train, args.block_size, cfg.mask_token_id)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda batch: collate_blocks(batch, cfg.mask_token_id))
    accum_steps = global_batch // args.batch_size
    total = args.epochs * math.ceil(len(loader) / accum_steps)
    if args.max_steps is not None:
        total = min(total, args.max_steps)
    print(f"[train] lr={cfg.lr:.2e} warmup_steps={cfg.warmup_steps} "
          f"grad_clip={cfg.grad_clip} batch_size={args.batch_size} "
          f"global_batch_size={global_batch}", flush=True)
    model = load_minidllm_v2()(cfg).to(cfg.device)
    optimizer = build_optimizer(model, cfg)
    optimizer.zero_grad(set_to_none=True)
    step, accumulated = 0, 0
    start = time.time()

    def save_checkpoint(path):
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if not torch.isfinite(parameter).all().item():
                    raise RuntimeError(f"non-finite parameter at epoch={epoch} step={step} "
                                       f"microbatch={batch_index} parameter={name}")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {"model_version": "v3-blockwise", "format_version": 1,
                      "config": {key: getattr(cfg, key) for key in (
                          "vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads",
                          "head_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta")}
                      | {"ffn_hidden_dim": getattr(cfg, "ffn_hidden_dim", cfg.d_model * 4)},
                      "model_state_dict": model.state_dict(), "step": step,
                       "data_sha256": sha, "split_stats": stats, "max_rows": args.max_rows}
        with open(path, "xb") as destination:
            torch.save(checkpoint, destination)
        print(f"[save] {path}", flush=True)

    for epoch in range(args.epochs):
        dataset.epoch = epoch
        model.train()
        for batch_index, batch in enumerate(loader):
            size = batch[0].size(0)
            loss = block_loss(model, batch, cfg.device)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"non-finite loss at epoch={epoch} step={step} "
                                   f"microbatch={batch_index} loss={loss.item()}")
            (loss * (size / global_batch)).backward()
            accumulated += size
            if (batch_index + 1) % accum_steps and batch_index + 1 != len(loader):
                continue
            if accumulated != global_batch:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(global_batch / accumulated)
            if step < cfg.warmup_steps:
                lr = cfg.lr * (step + 1) / min(cfg.warmup_steps, total)
            else:
                progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
                lr = cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = lr
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not torch.isfinite(grad_norm).item():
                raise RuntimeError(f"non-finite grad_norm at epoch={epoch} step={step} "
                                   f"microbatch={batch_index} loss={loss.item()} "
                                   f"grad_norm={grad_norm.item()}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            accumulated = 0
            if step % cfg.log_every == 0 or step == total:
                print(f"step {step}/{total} loss {loss.item():.4f} lr {lr:.2e} "
                      f"grad_norm {grad_norm.item():.4f} "
                      f"elapsed {time.time()-start:.1f}s", flush=True)
            if step >= total:
                break
        if batch_index + 1 == len(loader):
            save_path = f"{args.out}.epoch{epoch + 1}"
            save_checkpoint(save_path)
        if step >= total:
            break

    if heldout:
        model.eval()
        evaluation = BlockDataset(heldout, args.block_size, cfg.mask_token_id)
        eval_loader = DataLoader(evaluation, batch_size=args.batch_size,
                                 collate_fn=lambda batch: collate_blocks(batch, cfg.mask_token_id))
        with torch.no_grad():
            for epoch in (0, 1):
                evaluation.epoch = epoch
                weighted, count = 0.0, 0
                for batch in eval_loader:
                    loss = block_loss(model, batch, cfg.device)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"non-finite eval loss at epoch={epoch} loss={loss.item()}")
                    weighted += loss.item() * batch[0].size(0)
                    count += batch[0].size(0)
                print(f"[eval] epoch={epoch} mixed_full_partial_loss={weighted / count:.4f}", flush=True)

    save_checkpoint(args.out)


if __name__ == "__main__":
    main()
