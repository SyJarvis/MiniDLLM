"""Construct one blockwise masked-diffusion training example."""

import torch


def build_block_sample(ids, prefix_len, block_size, mask_positions, mask_id):
    """Return (masked_ids, targets, pred_mask, time, valid_length).

    Positions are zero-based offsets within the current block. Tensor outputs
    have batch size one; time is the masked fraction of that block.
    """
    if ids.ndim != 1 or ids.dtype != torch.long or ids.numel() < 4:
        raise ValueError("ids must be a 1D long tensor with at least 4 tokens")
    if not 1 <= prefix_len < ids.numel() or block_size < 1:
        raise ValueError("prefix_len must leave a block and block_size must be positive")
    block_len = min(block_size, ids.numel() - prefix_len)
    positions = list(mask_positions)
    if not positions or len(set(positions)) != len(positions) or any(
        not isinstance(pos, int) or not 0 <= pos < block_len for pos in positions
    ):
        raise ValueError("mask_positions must be unique offsets within the current block")

    valid_length = prefix_len + block_len
    targets = ids[:valid_length].clone().unsqueeze(0)
    masked_ids = targets.clone()
    pred_mask = torch.zeros_like(targets, dtype=torch.bool)
    pred_mask[0, [prefix_len + pos for pos in positions]] = True
    masked_ids[pred_mask] = mask_id
    time = torch.tensor([len(positions) / block_len], device=ids.device)
    return masked_ids, targets, pred_mask, time, valid_length
