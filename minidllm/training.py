"""Optimizer, learning-rate schedule, CUDA setup and immutable checkpoints."""

import math
import os
from pathlib import Path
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


def validate_checkpoint_values(checkpoint):
    """Scan weights and AdamW moments only at checkpoint boundaries."""
    states = checkpoint["optimizer_state_dict"]["state"].values()
    tensors = list(checkpoint["model_state_dict"].values())
    tensors.extend(state["exp_avg"] for state in states)
    variance_start = len(tensors)
    tensors.extend(state["exp_avg_sq"] for state in states)
    # aminmax propagates NaNs. Transfer only the extrema in one device sync.
    extrema = [bound for tensor in tensors for bound in torch.aminmax(tensor.detach())]
    bounds = torch.stack(extrema).view(-1, 2).cpu()
    if not torch.isfinite(bounds).all():
        raise ValueError("non-finite model weights or AdamW moments")
    if (bounds[variance_start:, 0] < 0).any():
        raise ValueError("negative AdamW second moment")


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


def seed_model_then_rank(seed, rank, factory):
    torch.manual_seed(seed)
    model = factory()
    torch.manual_seed(seed + rank)
    return model
