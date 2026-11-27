"""Optimizer, learning-rate schedule, CUDA setup and immutable checkpoints."""

import math
import os
import uuid

import torch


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


def lr_at(step, peak, warmup, decay_steps, min_lr_ratio=0.0):
    """LR for a zero-based optimizer update; default preserves the legacy zero floor."""
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    if min_lr_ratio > 0 and warmup == 0:
        # With no warmup, include both peak and floor in the update horizon.
        progress = min(1.0, step / max(1, decay_steps - 1))
    else:
        progress = min(1.0, (step + 1 - warmup) / max(1, decay_steps - warmup))
    if min_lr_ratio == 0.0:
        return peak * 0.5 * (1 + math.cos(math.pi * progress))
    return peak * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def configure_cuda_backends():
    torch.backends.cuda.matmul.allow_tf32 = True
    # Avoid masked SDPA backward NaNs on H100 with cuDNN 9.15.1.
    # https://github.com/pytorch/pytorch/issues/196678
    torch.backends.cuda.enable_cudnn_sdp(False)


def atomic_new_save(checkpoint, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".partial." + uuid.uuid4().hex
    try:
        with open(temporary, "xb") as file:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)  # atomic publish; never replace an existing checkpoint
        directory = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
