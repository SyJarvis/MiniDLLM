"""Pretrain MiniDLLM v2 with masked-diffusion objective.

Usage:
  python pretrain_v2.py --max_rows 500000 --batch_size 32 --epochs 2
"""
import argparse
import importlib.util
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False

from config import MiniDLLMConfig
from data import MiniDLLMData, collate_pretrain


def load_minidllm_v2():
    """Load MiniDLLM v2 class from model/minidllm_v2.py."""
    try:
        from model.minidllm_v2 import MiniDLLM
        return MiniDLLM
    except (ImportError, ModuleNotFoundError):
        pass

    module_path = Path(__file__).resolve().parent / "model" / "minidllm_v2.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Cannot find MiniDLLM v2 module at {module_path}")
    spec = importlib.util.spec_from_file_location("model.minidllm_v2", str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MiniDLLM


MiniDLLM = load_minidllm_v2()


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
    ap.add_argument("--max_rows", type=int, default=500000)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--data_path", type=str, default=None)
    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--wandb_project", type=str, default="minidllm")
    ap.add_argument("--wandb_run", type=str, default=None)
    ap.add_argument("--model_version", type=str, default="v2")
    ap.add_argument("--rope_theta", type=float, default=10000.0)
    args = ap.parse_args()

    if args.max_rows <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        ap.error("--max_rows, --batch_size and --epochs must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        ap.error("--max_steps must be positive")

    cfg = MiniDLLMConfig(max_steps=args.max_steps, batch_size=args.batch_size,
                        device=args.device)
    cfg.model_version = args.model_version
    cfg.rope_theta = args.rope_theta

    if args.lr:
        cfg.lr = args.lr
    if args.out:
        cfg.pretrain_ckpt = args.out
    else:
        cfg.pretrain_ckpt = os.path.join(
            cfg.out_dir, f"pretrain_v2_{args.max_rows}rows_{args.epochs}ep.pt")
    if os.path.exists(cfg.pretrain_ckpt):
        ap.error(f"checkpoint already exists: {cfg.pretrain_ckpt}; choose a new --out")
    torch.manual_seed(cfg.seed)

    data_path = args.data_path or cfg.data_path
    print(f"[data] loading up to {args.max_rows} rows from {data_path}")
    data = MiniDLLMData(cfg)
    seqs = data.pretrain_sequences(data_path=data_path, max_rows=args.max_rows)
    print(f"[data] {len(seqs)} sequences")
    if not seqs:
        ap.error("no training sequences found")
    loader = DataLoader(seqs, batch_size=cfg.batch_size, shuffle=True,
                        collate_fn=lambda batch: collate_pretrain(
                            batch, cfg.mask_token_id, cfg.max_seq_len))
    total = args.epochs * len(loader)
    if args.max_steps is not None:
        total = min(total, args.max_steps)

    model = MiniDLLM(cfg).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] MiniDLLM v2 params = {n_params/1e6:.2f}M on {cfg.device}")

    if args.use_wandb:
        if not _HAS_WANDB:
            print("[wandb] package not installed; continuing without wandb")
        else:
            run_name = args.wandb_run or f"minidllm-v2-{total}steps"
            wandb.init(project=args.wandb_project, name=run_name, mode="offline",
                       config={"d_model": cfg.d_model, "n_layers": cfg.n_layers,
                               "n_heads": cfg.n_heads, "vocab_size": cfg.vocab_size,
                               "max_seq_len": cfg.max_seq_len, "params": n_params,
                               "max_rows": args.max_rows, "max_steps": args.max_steps,
                               "epochs": args.epochs, "total_steps": total,
                               "batch_size": cfg.batch_size, "lr": cfg.lr,
                               "mask_schedule": cfg.mask_schedule,
                               "model_version": cfg.model_version,
                               "rope_theta": cfg.rope_theta})

    opt = build_optimizer(model, cfg)
    t0 = time.time()
    running = 0.0

    step = 0
    for epoch in range(args.epochs):
        for ids, valid_mask in loader:
            ids, valid_mask = ids.to(cfg.device), valid_mask.to(cfg.device)

            # sample t and mask a subset
            t = model.sample_t(len(ids), cfg.device)
            masked_ids, prediction_mask = model.mask_sequence(ids, t, valid_mask)

            # lr: linear warmup then cosine decay
            if step < cfg.warmup_steps:
                lr = cfg.lr * (step + 1) / cfg.warmup_steps
            else:
                prog = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
                lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            loss = model.forward_loss(masked_ids, prediction_mask, ids, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running += loss.item()
            step += 1

            if step % cfg.log_every == 0:
                avg = running / cfg.log_every
                running = 0.0
                el = time.time() - t0
                print(f"step {step}/{total} loss {avg:.4f} lr {lr:.2e} "
                      f"({el:.1f}s)", flush=True)
                if args.use_wandb and _HAS_WANDB:
                    wandb.log({"loss": avg, "lr": lr, "step": step})

            if step % 10000 == 0:
                os.makedirs(os.path.dirname(cfg.pretrain_ckpt) or ".", exist_ok=True)
                torch.save(model.state_dict(), cfg.pretrain_ckpt)
                print(f"[save] periodic checkpoint @ step {step}", flush=True)

            if step >= total:
                break
        if step >= total:
            break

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
                             temperature=0.9, editing_threshold=0.3)
    print("[demo] 人工智能 ->", data.decode(out.tolist()))


if __name__ == "__main__":
    main()
