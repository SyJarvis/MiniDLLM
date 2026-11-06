"""Pretrain DiffLLM with masked-diffusion objective.

Usage:
  python diffllm/pretrain.py --max_rows 20000 --max_steps 300 --batch_size 16
"""
import argparse
import math
import os
import time

import torch

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False

from config import DiffLLMConfig
from data import DiffLLMData, collate_pretrain
from model import DiffLLM


def build_optimizer(model, cfg):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_rows", type=int, default=20000)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--data_path", type=str, default=None)
    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--wandb_project", type=str, default="diffllm")
    ap.add_argument("--wandb_run", type=str, default=None)
    args = ap.parse_args()

    cfg = DiffLLMConfig(max_steps=args.max_steps, batch_size=args.batch_size,
                        device=args.device)
    if args.lr:
        cfg.lr = args.lr
    if args.out:
        cfg.pretrain_ckpt = args.out
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    data_path = args.data_path or cfg.data_path
    print(f"[data] loading up to {args.max_rows} rows from {data_path}")
    data = DiffLLMData(cfg)
    seqs = data.pretrain_sequences(data_path=data_path, max_rows=args.max_rows)
    print(f"[data] {len(seqs)} sequences")

    model = DiffLLM(cfg).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] DiffLLM params = {n_params/1e6:.2f}M on {cfg.device}")

    if args.use_wandb:
        if not _HAS_WANDB:
            print("[wandb] package not installed; continuing without wandb")
        else:
            run_name = args.wandb_run or f"diffllm-{args.max_steps}steps"
            wandb.init(project=args.wandb_project, name=run_name, mode="offline",
                       config={"d_model": cfg.d_model, "n_layers": cfg.n_layers,
                               "n_heads": cfg.n_heads, "vocab_size": cfg.vocab_size,
                               "max_seq_len": cfg.max_seq_len, "params": n_params,
                               "max_rows": args.max_rows, "max_steps": args.max_steps,
                               "batch_size": cfg.batch_size, "lr": cfg.lr,
                               "mask_schedule": cfg.mask_schedule})

    opt = build_optimizer(model, cfg)
    L = cfg.max_seq_len
    total = cfg.max_steps
    t0 = time.time()
    running = 0.0

    for step in range(total):
        # random batch
        idx = torch.randint(0, len(seqs), (cfg.batch_size,))
        batch = [seqs[i] for i in idx.tolist()]
        ids, mask = collate_pretrain(batch, cfg.mask_token_id, L)
        ids, mask = ids.to(cfg.device), mask.to(cfg.device)

        # sample t and mask a subset
        t = model.sample_t(cfg.batch_size, cfg.device)
        masked_ids, mask = model.mask_sequence(ids, t)

        # lr: linear warmup then cosine decay
        if step < cfg.warmup_steps:
            lr = cfg.lr * (step + 1) / cfg.warmup_steps
        else:
            prog = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
            lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss = model.forward_loss(masked_ids, mask, ids, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        running += loss.item()

        if (step + 1) % cfg.log_every == 0:
            avg = running / cfg.log_every
            running = 0.0
            el = time.time() - t0
            print(f"step {step+1}/{total} loss {avg:.4f} lr {lr:.2e} "
                  f"({el:.1f}s)", flush=True)
            if args.use_wandb and _HAS_WANDB:
                wandb.log({"loss": avg, "lr": lr, "step": step + 1})

        if (step + 1) % 10000 == 0:
            os.makedirs(os.path.dirname(cfg.pretrain_ckpt) or ".", exist_ok=True)
            torch.save(model.state_dict(), cfg.pretrain_ckpt)
            print(f"[save] periodic checkpoint @ step {step+1}", flush=True)

    # save
    os.makedirs(os.path.dirname(cfg.pretrain_ckpt) or ".", exist_ok=True)
    torch.save(model.state_dict(), cfg.pretrain_ckpt)
    print(f"[save] checkpoint -> {cfg.pretrain_ckpt}")

    # quick generation demo
    model.eval()
    with torch.no_grad():
        prompt = data.encode("人工智能", max_len=8)
        prompt = torch.tensor(prompt, dtype=torch.long, device=cfg.device)
        out = model.generate(prompt, gen_len=32, steps=32,
                             temperature=0.9)
    print("[demo] 人工智能 ->", data.decode(out.tolist()))


if __name__ == "__main__":
    main()
