"""MiniDLLM v2 — 增强版 LLaDA 风格离散掩码扩散语言模型 (Masked Diffusion Language Model).

相比 v1 的核心架构升级 (参考 docs/思考.md 与 docs/MODEL_COMPARISON.md):
1. 部分旋转位置编码 (Partial RoPE):
   - 替代原有的固定/可学习绝对位置嵌入 (Absolute Position Embedding)。
   - 支持外推与相对位置感知，支持配置 rope_theta (例如默认 10000.0 或长文本 1e6)。
   - 默认旋转每头前 50% 维度，剩余维度原样保留。
2. 原生高效双向自注意力 (Efficient Bidirectional SDPA):
   - 采用 PyTorch 原生 `F.scaled_dot_product_attention`，自动利用 FlashAttention /
     Memory-Efficient Attention 内核，大幅降低内存占用与加速注意力计算。
   - Q/K 分头后先做 RMSNorm，再应用 RoPE；显式块掩码控制可见范围。
3. 多层自适应时间调制 (Multi-layer Adaptive Time Conditioning / adaLN 风格):
   - 替代 v1 仅在 Layer 0 输入端单一加和 t_emb 的设计。
   - 使用时间 MLP 将时间标量 t 投影后，为每个 Transformer Block 提供细粒度的尺度与偏置
     调制参数 (scale & shift modulation)，使每一层都能感知当前的加噪/去噪难度。
4. 规范继承与一致性:
   - 保持 RMSNorm、SwiGLU 门控前馈网络，Embedding 与 LM Head 默认独立。
   - 保留预训练掩码逻辑 `mask_sequence` (0.9 有效长度截断与至少 2 个 token 的边界检查)
     以及基于掩码位置的交叉熵损失 `forward_loss`。
5. 增强型迭代精炼生成算法 (Iterative Refinement with Editing / Re-masking):
   - 渐进揭掩码 (Progressive unmasking)，支持采样/贪心策略、温度调节 (temperature)。
   - 引入动态重掩码 / 编辑阈值 (editing_threshold / re-masking)：当已揭开位置的置信度低于
     指定阈值时，允许模型撤销决策重新掩盖，赋予扩散模型类似人类“下笔后修改”的纠错能力。
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 基础规范化与门控前馈网络模块 (RMSNorm & SwiGLU)
# ==============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    计算公式:
        y = (x / RMS(x)) * weight
        RMS(x) = sqrt(mean(x^2) + eps)
    张量形状变换:
        输入 x: (*, dim)
        输出 y: (*, dim)
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x.pow(2).mean(-1, keepdim=True) 计算最后一个维度的均方根
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight


class SwiGLU(nn.Module):
    """SwiGLU (Swish-Gated Linear Unit) 前馈网络.

    计算公式:
        FFN(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    张量形状变换:
        输入 x: (B, L, dim)
        中间态: (B, L, hidden_dim)
        输出: (B, L, dim)
    """
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ==============================================================================
# 2. 旋转位置编码 (Rotary Position Embedding, RoPE)
# ==============================================================================

def precompute_rope_freqs_cis(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
    partial_rotary_factor: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """预先计算 RoPE 旋转位置编码所需的 cos 与 sin 缓存表.

    数学原理:
        theta_i = theta^(-2(i-1)/D), i in [1, D/2]
        m = 0, 1, ..., max_seq_len - 1
        freqs_{m, i} = m * theta_i
    参数:
        head_dim: 每个注意力头的完整维度
        max_seq_len: 支持的最大序列长度 L
        theta: 基频底数 (默认 10000.0, 扩大可扩展长文本上下文)
        device: 计算设备
        partial_rotary_factor: 参与旋转的前缀比例，旋转维度 D 必须为正偶数
    返回:
        cos: 形状为 (max_seq_len, rotary_dim // 2)
        sin: 形状为 (max_seq_len, rotary_dim // 2)
    """
    if not math.isfinite(partial_rotary_factor) or not 0 < partial_rotary_factor <= 1:
        raise ValueError("partial_rotary_factor must be finite and in (0, 1]")
    rotary_dim = int(head_dim * partial_rotary_factor)
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError("partial_rotary_factor must produce a positive even rotary_dim")
    dim_indices = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (theta ** (dim_indices / rotary_dim))
    # 生成时间序列步长 t: (max_seq_len,)
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # 外积得到位置角度表: (max_seq_len, rotary_dim // 2)
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """对 Query 或 Key 施加二维复数平面旋转嵌入 (RoPE).

    张量形状变换:
        x: (B, num_heads, L, head_dim)
        cos, sin: (L, rotary_dim // 2) 或预先裁剪好的对应长度切片
    计算方式:
        将前 rotary_dim 维切分为相邻配对分量，剩余维度原样保留
        旋转变换矩阵为 [[cos, -sin], [sin, cos]]:
            x1_rot = x1 * cos - x2 * sin
            x2_rot = x1 * sin + x2 * cos
        随后重新交错合并为 (B, num_heads, L, head_dim)
    """
    B, H, L, D = x.shape
    rotary_dim = cos.shape[-1] * 2
    if (cos.shape != sin.shape or cos.ndim != 2 or cos.shape[0] < L
            or not 0 < rotary_dim <= D):
        raise ValueError("RoPE cache must cover the sequence and fit the head dimension")
    # 裁剪到当前输入长度，并广播到每个 batch 和注意力头。
    cos = cos[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)
    sin = sin[:L].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)

    # 交错切片: 偶数与奇数索引
    x1 = x[..., :rotary_dim:2]
    x2 = x[..., 1:rotary_dim:2]

    # 旋转计算
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    rotated = torch.stack([out1, out2], dim=-1).flatten(-2)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


# ==============================================================================
# 3. 原生高效双向自注意力机制 (SDPA Attention)
# ==============================================================================

class Attention(nn.Module):
    """基于 PyTorch 原生 scaled_dot_product_attention (SDPA) 的双向多头自注意力.

    设计特点:
    - 分头后的 Q/K RMSNorm 与 Partial RoPE。
    - 通过显式 attention mask 支持块间单向、块内双向注意力。
    - 原生 F.scaled_dot_product_attention 会在 CUDA 上自动启用 FlashAttention-2 /
      Memory-Efficient Attention，极大优化显存与吞吐量。
    """
    def __init__(self, dim: int, n_heads: int, head_dim: int, dropout: float = 0.0,
                 use_qk_norm: bool = True, norm_eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.dropout = dropout
        # 融合投影 Q, K, V
        self.qkv = nn.Linear(dim, 3 * n_heads * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=norm_eps) if use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim, eps=norm_eps) if use_qk_norm else nn.Identity()
        # 输出线性层
        self.o = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播:
        输入:
            x: (B, L, dim)
            cos, sin: (max_seq_len, rotary_dim // 2)
        输出:
            out: (B, L, dim)
        """
        B, L, _ = x.shape
        if key_valid is not None:
            if not isinstance(key_valid, torch.Tensor) or key_valid.shape != (B, L) or key_valid.dtype != torch.bool:
                raise ValueError("key_valid must be a bool tensor of shape (B, L)")
            if not key_valid.any(dim=1).all():
                raise ValueError("key_valid requires at least one true key per row")

        # 1. 投影 QKV 并拆分各注意力头
        # qkv: (B, L, 3, n_heads, head_dim)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # 各为 (B, L, n_heads, head_dim)

        # 变换为标准多头格式: (B, n_heads, L, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 2. 逐头 Q/K RMSNorm 使用 FP32 统计，再旋转前缀维度；V 保持不变。
        q = self.q_norm(q.float()).to(dtype=q.dtype)
        k = self.k_norm(k.float()).to(dtype=k.dtype)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # 3. PyTorch 原生高效 SDPA 注意力计算 (可选块级单向掩码)
        # 注意：训练阶段且 dropout > 0 时启用 dropout_p
        attn_drop = self.dropout if self.training else 0.0
        attn_mask = block_mask if block_mask is not None else (key_valid[:, None, None, :] if key_valid is not None else None)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=attn_drop,
            is_causal=False,
        )  # 形状: (B, n_heads, L, head_dim)

        # 4. 拼接多头并经由输出线性层投回原始隐藏维度
        out = out.transpose(1, 2).reshape(B, L, self.n_heads * self.head_dim)
        return self.o(out)


# ==============================================================================
# 4. 多层自适应时间调制 Transformer 块 (adaLN-style Block)
# ==============================================================================

class Block(nn.Module):
    """带自适应时间条件调制的 Transformer Block (adaLN / Scale & Shift Modulation).

    结构流程:
        1. Attention 子层:
           - 先将归一化后的隐状态通过时间调制参数进行缩放和平移:
             x_norm = norm1(x) * (1 + scale_attn) + shift_attn
           - 经过注意力计算后加回主干残差: x = x + Attention(x_norm)
        2. FFN (SwiGLU) 子层:
           - 同样通过时间调制参数进行缩放和平移:
             x_norm = norm2(x) * (1 + scale_ffn) + shift_ffn
           - 经过 SwiGLU 计算后加回主干残差: x = x + SwiGLU(x_norm)

    调制参数来源:
        由 MiniDLLM 的全局时间模块对每个 block 独立投影输出 (scale_attn, shift_attn, scale_ffn, shift_ffn)。
    """
    def __init__(self, dim: int, n_heads: int, head_dim: int, hidden_dim: int, dropout: float = 0.0,
                 use_qk_norm: bool = True, norm_eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, head_dim, dropout=dropout,
                              use_qk_norm=use_qk_norm, norm_eps=norm_eps)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale_attn: torch.Tensor,
        shift_attn: torch.Tensor,
        scale_ffn: torch.Tensor,
        shift_ffn: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
        block_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向传播:
        输入:
            x: (B, L, dim)
            cos, sin: (max_seq_len, rotary_dim // 2) RoPE 位置表
            scale_attn, shift_attn: (B, 1, dim) 时间条件缩放与偏置 (Attention 前)
            scale_ffn, shift_ffn: (B, 1, dim) 时间条件缩放与偏置 (FFN 前)
        返回:
            x: (B, L, dim)
        """
        # --- 1. Attention 模块 (带调制) ---
        normed_attn = self.norm1(x) * (1.0 + scale_attn) + shift_attn
        attn_out = self.attn(normed_attn, cos, sin, key_valid=key_valid, block_mask=block_mask)
        x = x + self.dropout(attn_out)

        # --- 2. FFN (SwiGLU) 模块 (带调制) ---
        normed_ffn = self.norm2(x) * (1.0 + scale_ffn) + shift_ffn
        ffn_out = self.ffn(normed_ffn)
        x = x + self.dropout(ffn_out)

        return x


# ==============================================================================
# 5. MiniDLLM v2 模型主体
# ==============================================================================

class MiniDLLM(nn.Module):
    """MiniDLLM v2 — 小型高效离散掩码扩散语言模型.

    关键架构特点:
    - 词嵌入 (Token Embedding) 与输出头 (LM Head) 默认使用独立权重。
    - Q/K RMSNorm 后应用 Partial RoPE，默认旋转每头前 50% 维度。
    - 双向高效注意力 (Bidirectional SDPA)，充分发挥现代 GPU 硬件算力.
    - 每层独立的自适应时间调制 (Per-block adaLN modulation)，模型深度感知去噪阶段.
    - 保持掩码上限 0.9 与健壮边界保护，集成支持重掩码与编辑阈值的迭代生成能力.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_layers = config.n_layers
        self.partial_rotary_factor = getattr(config, "partial_rotary_factor", 0.5)
        self.block_time_mode = getattr(config, "block_time_mode", "global")
        if self.block_time_mode not in ("global", "clean_history"):
            raise ValueError("block_time_mode must be 'global' or 'clean_history'")

        # 1. 词嵌入
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # 2. RoPE 旋转位置编码缓存 (注册为 buffer，不参与梯度反传，自动适配 device)
        rope_theta = getattr(config, "rope_theta", 10000.0)
        cos, sin = precompute_rope_freqs_cis(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # 3. 多层自适应时间条件生成网络 (Multi-layer Adaptive Time MLP)
        # 将标量 t in [0, 1] 映射到高维特征，并为每一层生成 4 个调制向量 (scale/shift for attn & ffn)
        # 每个 block 需要 4 * d_model 的调制参数，总计输出层维度: n_layers * 4 * d_model
        time_hidden_dim = config.d_model
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_hidden_dim),
            nn.SiLU(),
            nn.Linear(time_hidden_dim, time_hidden_dim),
        )
        self.time_mod_proj = nn.Linear(time_hidden_dim, self.n_layers * 4 * self.d_model)

        # 初始化技巧: 将最后的调制投影层权重置零 (Zero-init)，
        # 使得初始状态下 scale=0, shift=0，模型等价于标准 Transformer，保障训练初期的稳定性。
        nn.init.zeros_(self.time_mod_proj.weight)
        nn.init.zeros_(self.time_mod_proj.bias)

        # 4. Transformer Block 堆叠
        ffn_hidden_dim = getattr(config, "ffn_hidden_dim", config.d_model * 4)
        self.blocks = nn.ModuleList([
            Block(
                dim=config.d_model,
                n_heads=config.n_heads,
                head_dim=config.head_dim,
                hidden_dim=ffn_hidden_dim,
                dropout=getattr(config, "dropout", 0.0),
                use_qk_norm=getattr(config, "use_qk_norm", True),
                norm_eps=getattr(config, "norm_eps", 1e-6),
            )
            for _ in range(config.n_layers)
        ])

        # 5. 输出归一化与独立 LM Head
        norm_eps = getattr(config, "norm_eps", 1e-6)
        self.norm_f = RMSNorm(config.d_model, eps=norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.token_emb.weight

    def _get_rope_cache(self, L: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取并按需动态扩展 RoPE 缓存表 (支持超出预设 max_seq_len 时的外推扩展)."""
        if L > self.rope_cos.size(0) or self.rope_cos.device != device:
            rope_theta = getattr(self.config, "rope_theta", 10000.0)
            target_len = max(L, self.rope_cos.size(0))
            cos, sin = precompute_rope_freqs_cis(
                head_dim=self.config.head_dim,
                max_seq_len=target_len,
                theta=rope_theta,
                device=device,
                partial_rotary_factor=self.partial_rotary_factor,
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos[:L], self.rope_sin[:L]

    def forward(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """模型前向传播:
        输入:
            input_ids: (B, L) 包含被掩码的 token id
            t: (B,) 掩码比例或连续时间标量，范围在 [0, 1]
            key_valid: 可选 (B, L) bool 张量，True 表示真实 token（包括 MASK token）
            block_ids: 可选 (L,) 或 (B, L) int64 张量，块间只允许访问当前及更早块，块内双向
        返回:
            logits: (B, L, vocab_size) 预测词表分布的非归一化对数概率
        """
        B, L = input_ids.shape
        if key_valid is not None:
            if not isinstance(key_valid, torch.Tensor) or key_valid.shape != (B, L) or key_valid.dtype != torch.bool:
                raise ValueError("key_valid must be a bool tensor of shape (B, L)")
            if not key_valid.any(dim=1).all():
                raise ValueError("key_valid requires at least one true key per row")
        device = input_ids.device
        block_mask = None
        if block_ids is not None:
            if (not isinstance(block_ids, torch.Tensor) or block_ids.shape not in ((L,), (B, L))
                    or block_ids.dtype != torch.long or block_ids.device != device):
                raise ValueError("block_ids must be an int64 tensor of shape (L,) or (B, L) on input_ids.device")
            blocks = block_ids.unsqueeze(0) if block_ids.ndim == 1 else block_ids
            block_mask = (blocks[:, :, None] >= blocks[:, None, :])[:, None, :, :]
            if key_valid is not None:
                block_mask = block_mask & key_valid[:, None, None, :]

        # 1. 词嵌入输入
        x = self.token_emb(input_ids)  # (B, L, d_model)

        # 2. 获取 RoPE 旋转位置编码 cos/sin 缓存
        cos, sin = self._get_rope_cache(L, device)

        # Project each row's active time once; all finished blocks share t=0.
        times = t.reshape(B, 1).to(dtype=x.dtype)
        active_block = None
        if self.block_time_mode == "clean_history":
            if block_ids is None:
                raise ValueError("clean_history requires block_ids")
            valid_blocks = blocks if key_valid is None else blocks.masked_fill(
                ~key_valid, torch.iinfo(blocks.dtype).min)
            active_block = blocks == valid_blocks.amax(dim=1, keepdim=True)
            if key_valid is not None:
                active_block = active_block & key_valid
            times = torch.cat((times, times.new_zeros((1, 1))))
        time_mods = self.time_mod_proj(self.time_mlp(times)).view(-1, self.n_layers, 4, self.d_model)

        # 4. 逐层 Transformer Block 计算
        for l_idx, blk in enumerate(self.blocks):
            mods = time_mods[:B, l_idx].unsqueeze(1)
            if active_block is not None:
                mods = torch.where(active_block[..., None, None], mods, time_mods[-1, l_idx])
            scale_attn, shift_attn, scale_ffn, shift_ffn = mods.unbind(dim=2)

            x = blk(
                x=x,
                cos=cos,
                sin=sin,
                scale_attn=scale_attn,
                shift_attn=shift_attn,
                scale_ffn=scale_ffn,
                shift_ffn=shift_ffn,
                key_valid=key_valid,
                block_mask=block_mask,
            )

        # 5. 输出归一化与 LM 预测头
        x = self.norm_f(x)
        return self.lm_head(x)

    def forward_loss(
        self,
        masked_ids: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """在被掩码的预测目标位置计算交叉熵损失 (Cross-Entropy Loss).

        参数:
            masked_ids: (B, L) 输入包含 mask_token_id 的序列
            mask: (B, L) 布尔张量，True 表示需要计算损失的掩码位置
            targets: (B, L) 原始真实的 token_ids
            t: (B,) 时间标量 (掩码比例)
        返回:
            标量 Loss 张量
        """
        logits = self.forward(masked_ids, t)  # (B, L, V)
        # 仅截取掩码位置: logits[mask] 形状为 (N_masked, V), targets[mask] 形状为 (N_masked,)
        return F.cross_entropy(logits[mask], targets[mask])

    # ---- 掩码采样与调度工具函数 (Masking Utilities) ----
    @torch.no_grad()
    def mask_sequence(
        self,
        input_ids: torch.Tensor,
        t: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从每行的有效 token 中采样生成预测掩码 (遵循 0.9 有效长度截断与至少 2 个 token 的边界检查).

        参数:
            input_ids: (B, L) 原始 token ids
            t: (B,) 每行采样的掩码比例，范围在 [0, 1]
            valid_mask: (B, L) 布尔张量，True 表示真实 token，False 为 padding 填充位
        返回:
            masked_ids: (B, L) 替换被掩位置为 mask_token_id 后的序列
            prediction_mask: (B, L) 布尔张量，True 标记本批次需要预测的掩码目标位置
        """
        prediction_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for b in range(input_ids.size(0)):
            valid_positions = valid_mask[b].nonzero(as_tuple=True)[0]
            length = valid_positions.numel()
            if length < 2:
                raise ValueError("pretrain requires at least two valid tokens per row")
            # 掩码比例上限设为 0.9，避免整行全被掩蔽退化为纯生成
            cap = int(0.9 * length)
            # 保证每行至少掩蔽 1 个 token，且不超过 cap
            n_mask = max(1, min(int(round(t[b].item() * length)), cap))
            # 从有效位置中随机无放回采样 n_mask 个
            selected = valid_positions[
                torch.randperm(length, device=input_ids.device)[:n_mask]
            ]
            prediction_mask[b, selected] = True

        masked_ids = input_ids.clone()
        masked_ids[prediction_mask] = self.config.mask_token_id
        return masked_ids, prediction_mask

    def sample_t(self, B: int, device: torch.device) -> torch.Tensor:
        """根据配置的时间掩码调度采样时间步 t (支持 linear 与 cosine 调度)."""
        t = torch.rand(B, device=device)
        schedule = getattr(self.config, "mask_schedule", "linear")
        if schedule == "cosine":
            t = 1.0 - torch.cos(t * math.pi / 2)
        return t

    # ---- 增强型迭代精炼生成算法 (Iterative Refinement Generation) ----
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        steps: int = 32,
        temperature: float = 1.0,
        sample: bool = False,
        editing_threshold: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """通过迭代去噪 (Iterative Refinement / Progressive Unmasking) 生成指定长度的 token.

        算法流程:
        1. 序列初始化: [prompt_ids, MASK, MASK, ..., MASK]，长度为 L = len(prompt_ids) + gen_len。
        2. 在每一步扩散去噪迭代中:
           a. 统计当前未定 token 数量并计算时间比例 t = n_unknown / L 输入模型。
           b. 模型输出全序列 logits，根据温度计算预测 token 及置信度 (confidence)。
           c. 动态重掩码 / 编辑阈值 (Editing Threshold / Re-masking):
              如果设置了 editing_threshold，且某些此前已确认的生成位置置信度低于此阈值，
              将其重新置为未确认状态 (回退重新掩码)，实现自我修正与迭代反思。
           d. 确定当前步计划保留的掩码数 keep_masked = round(gen_len * (1 - (step+1)/steps))。
           e. 从所有未确定的位置中，选取模型预测置信度最高 (Top-K) 的 token 正式揭开定稿。
        3. 提前终止: 若所有未知位置均已确定，立即结束循环输出完整序列。

        参数:
            prompt_ids: (P,) 输入前缀 token id 一维张量
            gen_len: 需要续写生成的目标 token 数量
            steps: 迭代去噪总步数 (默认 32)
            temperature: 采样或 softmax 缩放温度 (默认 1.0)
            sample: 是否根据概率分布多项式采样 (True 为采样，False 为贪心 argmax)
            editing_threshold: 置信度重掩码阈值 (None 或 0.0 表示不启用重掩码；
                               若设为浮点数如 0.3，则此前已揭开但置信度低于 0.3 的位置重新被掩盖编辑)
            device: 运算设备
        返回:
            seq: (P + gen_len,) 包含完整 Prompt 与生成 Token 的一维张量
        """
        device = device or prompt_ids.device
        prompt_len = len(prompt_ids)
        L = prompt_len + gen_len

        # 初始化完整序列并填满 mask_token_id
        seq = torch.full((L,), self.config.mask_token_id, dtype=torch.long, device=device)
        seq[:prompt_len] = prompt_ids

        # known 标记已定稿位置：Prompt 区域永远为 True，不可被修改
        known = torch.zeros(L, dtype=torch.bool, device=device)
        known[:prompt_len] = True

        for i in range(steps):
            # 1. 动态重掩码 / 编辑反思检查 (Re-masking / Self-Correction)
            # 对已揭开但非 Prompt 的生成区域进行置信度再审查
            if editing_threshold is not None and editing_threshold > 0.0 and i > 0:
                # 评估当前所有非 prompt 且此前已被揭开的位置
                generated_mask = known.clone()
                generated_mask[:prompt_len] = False
                if generated_mask.any():
                    # 前向推断当前完整序列的置信度
                    curr_t = torch.tensor([(~known).sum().item() / L], device=device)
                    curr_logits = self.forward(seq.unsqueeze(0), curr_t)[0]
                    curr_probs = F.softmax(curr_logits / max(temperature, 1e-6), dim=-1)
                    curr_conf = curr_probs.max(-1).values
                    # 找出置信度过低的可疑位置，重新重置为未确认 (重新交由后续步骤修复)
                    low_conf = (curr_conf < editing_threshold) & generated_mask
                    if low_conf.any():
                        known[low_conf] = False
                        seq[low_conf] = self.config.mask_token_id

            # 2. 计算当前未确定 token 比例并送入模型前向推理
            n_unknown_now = int((~known).sum().item())
            t = torch.tensor([n_unknown_now / L], device=device)

            logits = self.forward(seq.unsqueeze(0), t)[0]  # (L, vocab_size)
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)

            # 3. 决定预测 Token 与对应的置信度
            if sample:
                pred = torch.multinomial(probs, num_samples=1).squeeze(-1)
                conf = torch.gather(probs, -1, pred.unsqueeze(-1)).squeeze(-1)
            else:
                conf, pred = probs.max(-1)

            # 4. 根据预设衰减进度表计算本轮结束时允许保留的最大未揭开数量
            # 线性衰减调度: 从 gen_len 递减至 0
            keep_masked = int(round(gen_len * (1.0 - (i + 1) / steps)))

            unknown_mask = ~known
            n_unknown_curr = int(unknown_mask.sum().item())
            n_unmask = n_unknown_curr - keep_masked

            # 5. 从未知区域中挑选置信度最高的 top-k 位置进行定稿填充
            if n_unmask > 0:
                conf_unknown = conf.clone()
                # 屏蔽已知位置，避免参与排序
                conf_unknown[~unknown_mask] = -float("inf")
                _, topk_idx = conf_unknown.topk(n_unmask)
                seq[topk_idx] = pred[topk_idx]
                known[topk_idx] = True

            # 若全部 token 已被确立揭开，则可提前完成迭代
            if known.all():
                break

        return seq

    # ---- 增强型分块半自回归掩码扩散生成算法 (Block-wise Semi-Autoregressive Diffusion) ----
    @torch.no_grad()
    def generate_blockwise(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        block_size: int = 16,
        steps_per_block: int = 16,
        temperature: float = 0.9,
        sample: bool = False,
        editing_threshold: Optional[float] = 0.3,
        repetition_penalty: float = 1.0,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """基于分块半自回归掩码扩散 (Block-wise Semi-Autoregressive Masked Diffusion, 如 LLaDA) 的文本生成.

        机制原理:
        1. 块间自回归，块内扩散 (Semi-Autoregressive):
           - 传统离散扩散模型在生成超长文本时，一次性对全序列所有 token 同时去噪，容易出现上下文依赖混乱或
             长程不一致性；而自回归模型虽擅长因果建模但只能严格从左到右单 token 串行生成。
           - 分块掩码扩散结合两者优势：将待生成序列划分成连续的局部块 (Block)。不同块之间按从左到右的自回归顺序
             依次推进；而在每一个活跃块 (Active Block) 内部，采用双向离散掩码扩散迭代去噪。
        2. 上下文冻结与块级单向注意力:
           - 对于当前块之前的所有历史 token (包括 Prompt 及此前已定稿的各个前序块)，全部冻结 (Frozen/Known)，
             既不能被重新掩蔽也不能被修改，作为稳定的强先验上下文。
            - 当前块可关注全部前序块及块内 token；前序块不能关注未来块，块内双向。
        3. 重复惩罚机制 (Repetition Penalty):
           - 当 repetition_penalty > 1.0 时，对活跃块预测位置处、且此前在先验上下文 (Prior Context) 中已出现过的
             token ID 对应的 logit 进行折扣惩罚：
             若 logit > 0 则 logit = logit / repetition_penalty；
             若 logit <= 0 则 logit = logit * repetition_penalty。
             有效抑制掩码扩散在较长序列去噪时可能产生的退化循环或局部死循环重复。
        4. 块内渐进揭掩码与动态编辑反思:
           - 在当前活跃块内，迭代执行 steps_per_block 步去噪。每步根据块内未定掩码比例设置时间步 t，计算模型预测分布。
           - 支持块级动态重掩码 (editing_threshold)：若块内此前揭开的位置置信度过低，可重新退回掩码状态进行自纠错重写。
           - 按线性进度逐轮挑选置信度最高 (Top-K) 的 token 进行揭码定稿，直到当前块所有 token 完全定稿，再前进至下一块。

        参数:
            prompt_ids: (P,) 输入前缀 token id 一维张量
            gen_len: 需要续写生成的目标 token 总数量
            block_size: 每个分块包含的最大 token 数量 (默认 16)
            steps_per_block: 每个分块执行的离散扩散迭代去噪步数 (默认 16)
            temperature: 采样或 softmax 缩放温度 (默认 0.9)
            sample: 是否根据概率分布多项式采样 (True 为采样，False 为贪心 argmax)
            editing_threshold: 置信度重掩码阈值 (默认 0.3；若设置且 > 0，当前块内已揭开但置信度低于此值的 token 将重新被掩盖重写)
            repetition_penalty: 重复惩罚系数 (默认 1.0 表示不惩罚；若 > 1.0 则降低历史 token 的采样概率)
            device: 运算设备 (若为 None 则默认跟随 prompt_ids.device)
            eos_token_id: 在当前块定稿后遇到此 token 即结束，默认生成固定长度。
        返回:
            seq: 完整 Prompt 加最多 gen_len 个生成 token，提前结束时包含首个生成的 EOS。
        """
        device = device or prompt_ids.device
        curr_seq = prompt_ids.to(device=device).clone()
        total_generated = 0
        block_ids = torch.zeros(curr_seq.size(0), dtype=torch.long, device=device)
        block_index = 0

        while total_generated < gen_len:
            curr_block_len = min(block_size, gen_len - total_generated)
            curr_block_start = curr_seq.size(0)
            curr_block_end = curr_block_start + curr_block_len

            # 为当前活跃块追加 mask_token_id 占位符
            block_masks = torch.full(
                (curr_block_len,),
                self.config.mask_token_id,
                dtype=torch.long,
                device=device,
            )
            curr_seq = torch.cat([curr_seq, block_masks], dim=0)
            block_index += 1
            block_ids = torch.cat([
                block_ids,
                torch.full((curr_block_len,), block_index, dtype=torch.long, device=device),
            ])

            # 记录历史先验上下文 token 集合，供重复惩罚使用 (仅包含当前块之前的 token)
            prior_tokens = set(curr_seq[:curr_block_start].tolist()) if repetition_penalty > 1.0 else set()

            # known 标记已定稿位置：当前块之前的所有 token 均已冻结，块内初始全为 False
            known_block = torch.zeros(curr_block_len, dtype=torch.bool, device=device)

            for step in range(steps_per_block):
                # 1. 块级动态重掩码 / 编辑反思检查 (Re-masking / Self-Correction within Active Block)
                if editing_threshold is not None and editing_threshold > 0.0 and step > 0:
                    if known_block.any():
                        n_unmask_block = int((~known_block).sum().item())
                        t_edit = torch.tensor([n_unmask_block / curr_block_len], device=device)
                        edit_logits = self.forward(curr_seq.unsqueeze(0), t_edit, block_ids=block_ids)[0]  # (curr_len, V)
                        edit_block_logits = edit_logits[curr_block_start:curr_block_end]
                        edit_probs = F.softmax(edit_block_logits / max(temperature, 1e-6), dim=-1)
                        edit_conf = edit_probs.max(-1).values

                        low_conf = (edit_conf < editing_threshold) & known_block
                        if low_conf.any():
                            known_block[low_conf] = False
                            low_conf_indices = low_conf.nonzero(as_tuple=True)[0]
                            curr_seq[curr_block_start + low_conf_indices] = self.config.mask_token_id

                # 2. 计算当前块内未定 token 比例作为时间标量 t
                n_unknown_block = int((~known_block).sum().item())
                t = torch.tensor([n_unknown_block / curr_block_len], device=device)

                # 3. 完整序列前向传播，注意力限制为块间单向、块内双向
                logits = self.forward(curr_seq.unsqueeze(0), t, block_ids=block_ids)[0]  # (curr_len, V)
                block_logits = logits[curr_block_start:curr_block_end].clone()  # (curr_block_len, V)

                # 4. 在活跃块位置施加重复惩罚 (Repetition Penalty)
                if repetition_penalty > 1.0 and prior_tokens:
                    prior_tensor = torch.tensor(list(prior_tokens), dtype=torch.long, device=device)
                    selected_logits = block_logits[:, prior_tensor]
                    penalized = torch.where(
                        selected_logits > 0,
                        selected_logits / repetition_penalty,
                        selected_logits * repetition_penalty,
                    )
                    block_logits[:, prior_tensor] = penalized

                # 5. 计算概率分布与预测 Token / 置信度
                probs = F.softmax(block_logits / max(temperature, 1e-6), dim=-1)
                if sample:
                    pred = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (curr_block_len,)
                    conf = torch.gather(probs, -1, pred.unsqueeze(-1)).squeeze(-1)
                else:
                    conf, pred = probs.max(-1)  # (curr_block_len,)

                # 6. 计算本步结束后计划保留的未揭码数量 (线性递减调度)
                keep_masked = int(round(curr_block_len * (1.0 - (step + 1) / steps_per_block)))
                n_unknown_curr = int((~known_block).sum().item())
                n_unmask = n_unknown_curr - keep_masked

                # 7. 从当前块未知位置中挑选置信度最高的 top-k 位置定稿
                if n_unmask > 0:
                    conf_unknown = conf.clone()
                    conf_unknown[known_block] = -float("inf")
                    _, topk_idx = conf_unknown.topk(n_unmask)
                    curr_seq[curr_block_start + topk_idx] = pred[topk_idx]
                    known_block[topk_idx] = True

                # 若当前块已全部揭开定稿，可提前结束该块的去噪循环
                if known_block.all():
                    break

            # 若步数耗尽仍有未揭码位置，执行兜底定稿
            if not known_block.all():
                remaining_unknown = ~known_block
                rem_indices = remaining_unknown.nonzero(as_tuple=True)[0]
                curr_seq[curr_block_start + rem_indices] = pred[rem_indices]

            if eos_token_id is not None:
                eos_offsets = (curr_seq[curr_block_start:] == eos_token_id).nonzero(as_tuple=True)[0]
                if eos_offsets.numel():
                    return curr_seq[:curr_block_start + int(eos_offsets[0]) + 1]
            total_generated += curr_block_len

        return curr_seq
