"""MiniDLLM — a small LLaDA-style masked-diffusion language model.

v1 design (fix marginal collapse seen in an earlier experiment):
- Time conditioning: a scalar t (mask fraction) is embedded and added to hidden
  states, so the model knows how hard the denoising task is.
- Mask fraction capped at 0.9 (avoid degenerate fully-masked examples).
- Current default capacity: d_model=768, 8 layers (v1 used d_model=384).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Attention(nn.Module):
    """Bidirectional multi-head attention (no causal mask)."""
    def __init__(self, dim, n_heads, head_dim):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.qkv = nn.Linear(dim, 3 * n_heads * head_dim, bias=False)
        self.o = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, L, -1)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, dim, n_heads, head_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, head_dim)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class MiniDLLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        # time conditioning: scalar t -> d_model
        self.time_mlp = nn.Sequential(
            nn.Linear(1, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.blocks = nn.ModuleList([
            Block(config.d_model, config.n_heads, config.head_dim,
                  config.d_model * 4, config.dropout)
            for _ in range(config.n_layers)
        ])
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # tied embeddings

    def forward(self, input_ids, t):
        """input_ids: (B, L) with masked positions = mask_token_id.
        t: (B,) mask fraction in [0, 1]. Returns logits (B,L,V)."""
        B, L = input_ids.shape
        x = self.token_emb(input_ids) + self.pos_emb(
            torch.arange(L, device=input_ids.device))
        t_emb = self.time_mlp(t.unsqueeze(-1))          # (B, D)
        x = x + t_emb.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        return self.lm_head(x)

    def forward_loss(self, masked_ids, mask, targets, t):
        """Cross-entropy on masked positions only."""
        logits = self.forward(masked_ids, t)
        return F.cross_entropy(logits[mask], targets[mask])

    # ---- Masking utilities ----
    @torch.no_grad()
    def mask_sequence(self, input_ids, t, valid_mask):
        """Mask valid positions only (capped at 0.9 of each row's valid length).
        Returns (masked_ids, prediction_mask) where True marks prediction targets.
        """
        prediction_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for b in range(input_ids.size(0)):
            valid_positions = valid_mask[b].nonzero(as_tuple=True)[0]
            length = valid_positions.numel()
            if length < 2:
                raise ValueError("pretrain requires at least two valid tokens per row")
            cap = int(0.9 * length)
            n_mask = max(1, min(int(round(t[b].item() * length)), cap))
            selected = valid_positions[
                torch.randperm(length, device=input_ids.device)[:n_mask]
            ]
            prediction_mask[b, selected] = True
        masked_ids = input_ids.clone()
        masked_ids[prediction_mask] = self.config.mask_token_id
        return masked_ids, prediction_mask

    def sample_t(self, B, device):
        t = torch.rand(B, device=device)
        if self.config.mask_schedule == "cosine":
            t = 1.0 - torch.cos(t * math.pi / 2)
        return t

    # ---- Generation (iterative refinement, LLaDA-style) ----
    @torch.no_grad()
    def generate(self, prompt_ids, gen_len, steps=32, temperature=1.0,
                 sample=False, device=None):
        """Generate gen_len tokens after prompt_ids by iterative denoising.
        Progressive unmasking with time conditioning: at each step t = the
        fraction of positions still masked, injected into the model.
        """
        device = device or prompt_ids.device
        L = len(prompt_ids) + gen_len
        seq = torch.full((L,), self.config.mask_token_id, dtype=torch.long, device=device)
        seq[:len(prompt_ids)] = prompt_ids
        known = torch.zeros(L, dtype=torch.bool, device=device)
        known[:len(prompt_ids)] = True
        n_unknown = gen_len

        for i in range(steps):
            t = torch.tensor([n_unknown / L], device=device)
            logits = self.forward(seq.unsqueeze(0), t)[0]   # (L,V)
            probs = F.softmax(logits / temperature, dim=-1)
            if sample:
                pred = torch.multinomial(probs, 1).squeeze(-1)
            else:
                pred = probs.argmax(-1)
            conf = probs.max(-1).values

            keep_masked = int(round(n_unknown * (1.0 - (i + 1) / steps)))
            unknown = ~known
            n_unknown_now = int(unknown.sum().item())
            n_unmask = n_unknown_now - keep_masked
            if n_unmask > 0:
                conf_unknown = conf.clone()
                conf_unknown[~unknown] = -float("inf")
                _, idx = conf_unknown.topk(n_unmask)
                seq[idx] = pred[idx]
                known[idx] = True
            if known.all():
                break
        return seq
