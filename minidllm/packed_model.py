"""Train every packed block against clean history in one dual-stream pass."""

import torch
import torch.nn.functional as F

from .model import MiniDLLM


BLOCK_SIZE = 16


def _layout(doc_ids):
    """Return a shared SDPA mask and document-relative positions for both streams."""
    batch, count = doc_ids.shape
    same = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
    past = same.tril(-1)
    own = torch.eye(count, dtype=torch.bool, device=doc_ids.device).expand(batch, -1, -1)
    # Columns are [clean, noisy]. Even an empty block has its own safe diagonal.
    clean = torch.cat((past | own, torch.zeros_like(past)), dim=2)
    noisy = torch.cat((past, own), dim=2)
    allowed = torch.cat((clean, noisy), dim=1)
    width = 2 * count * BLOCK_SIZE
    mask = allowed[:, :, None, :, None].expand(-1, -1, BLOCK_SIZE, -1, BLOCK_SIZE)
    mask = mask.reshape(batch, 1, width, width)

    offsets = torch.arange(BLOCK_SIZE, device=doc_ids.device)
    positions = past.sum(-1, keepdim=True) * BLOCK_SIZE + offsets
    return mask, positions.flatten(1).repeat(1, 2)


class PackedMiniDLLM(MiniDLLM):
    """Training view of MiniDLLM. Load its state into MiniDLLM for ordinary decoding."""

    def __init__(self, config):
        if getattr(config, "block_time_mode", None) != "clean_history":
            raise ValueError("packed training requires block_time_mode='clean_history'")
        super().__init__(config)

    def _project(self, targets, doc_ids, pred):
        if (targets.ndim != 2 or targets.dtype != torch.long or not targets.numel()
                or targets.size(1) % BLOCK_SIZE):
            raise ValueError("targets must be int64 [B, L] with L a positive multiple of 16")
        batch, length = targets.shape
        count = length // BLOCK_SIZE
        if doc_ids.shape != (batch, count) or doc_ids.dtype != torch.long or doc_ids.device != targets.device:
            raise ValueError("doc_ids must be int64 [B, L//16] on the targets device")
        if pred.shape != targets.shape or pred.dtype != torch.bool or pred.device != targets.device:
            raise ValueError("pred must be bool [B, L] on the targets device")

        mask_id = self.config.mask_token_id
        clean = targets.reshape(batch, count, BLOCK_SIZE)
        supervised = pred.reshape_as(clean)
        real = (clean != mask_id) & (doc_ids[:, :, None] >= 0)
        if (supervised & ~real).any():
            raise ValueError("pred cannot supervise padding or empty blocks")
        clean = clean.masked_fill(~real, mask_id)
        noisy = clean.masked_fill(supervised, mask_id)
        x = self.token_emb(torch.cat((clean, noisy), dim=1))
        attention, positions = _layout(doc_ids)
        cos, sin = self._get_rope_cache(length, targets.device)
        cos, sin = cos[positions], sin[positions]

        # Fixed-width tails retain visible MASK keys, but only real tokens count in t.
        fraction = supervised.sum(-1) / real.sum(-1).clamp_min(1)
        times = torch.cat((fraction.new_zeros(1), fraction.flatten())).to(x.dtype)
        mods = self.time_mod_proj(self.time_mlp(times[:, None])).view(-1, self.n_layers, 4, self.d_model)
        for i, block in enumerate(self.blocks):
            history = mods[:1, i].expand(batch, count, -1, -1)
            active = mods[1:, i].reshape(batch, count, 4, self.d_model)
            layer = torch.cat((history, active), dim=1).unsqueeze(2)
            x = block(x, cos, sin, *layer.unbind(3), block_mask=attention)

        indices = pred.nonzero(as_tuple=True)
        hidden = x[:, count:].flatten(1, 2)[indices]
        return self.lm_head(self.norm_f(hidden)), targets[indices]

    def packed_logits(self, targets, doc_ids, pred):
        """Return raw supervised logits [N, vocab_size] in targets[pred] order."""
        return self._project(targets, doc_ids, pred)[0]

    def forward(self, targets, doc_ids, pred):
        """Sum token CE in FP32. The trainer divides by the global supervised count."""
        logits, labels = self._project(targets, doc_ids, pred)
        return F.cross_entropy(logits.float(), labels, reduction="sum")
