"""Qwen3-tokenized V4 uses the MindLM backbone with a separate diffusion clock."""
import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from minidllm.config import config_0_3b_qwentk, config_800m
from minidllm.model import Attention, MiniDLLM, RMSNorm, precompute_rope_freqs_cis
from minidllm.packed_model import PackedMiniDLLM


def tiny():
    cfg = config_0_3b_qwentk()
    cfg.n_heads, cfg.n_kv_heads, cfg.head_dim = 6, 2, 8
    cfg.d_model, cfg.n_layers, cfg.ffn_hidden_dim = 48, 2, 96
    cfg.max_seq_len, cfg.vocab_size, cfg.mask_token_id = 64, 65, 64
    return cfg


def test_qwentk_and_legacy_model_sizes():
    with torch.device("meta"):
        model = PackedMiniDLLM(config_0_3b_qwentk())
        old = MiniDLLM(config_800m("cpu"))
    total = sum(p.numel() for p in model.parameters())
    time = sum(p.numel() for n, p in model.named_parameters() if n.startswith("time_"))
    assert total == 464_294_560 and time == 4_056_160
    assert total - time - model.d_model == 460_237_440  # Remove the extra diffusion MASK row.
    assert model.time_mod_proj.weight.shape == (122880, 32)
    assert model.blocks[0].attn.qkv.weight.shape == (1600, 960)
    assert model.blocks[0].attn.n_kv_heads == 5 and model.blocks[0].attn.n_heads == 15
    assert model.token_emb.weight is model.lm_head.weight
    assert model.rope_cos.shape == (2048, 32)
    assert sum(p.numel() for p in old.parameters()) == 804_652_544
    assert old.time_mod_proj.weight.shape == (122880, 1280)
    assert old.blocks[0].attn.qkv.weight.shape == (3840, 1280)
    assert old.token_emb.weight is not old.lm_head.weight


def test_qwentk_initialization_and_norms():
    cfg = tiny()
    with patch.object(torch.nn.init, "normal_", wraps=torch.nn.init.normal_) as normal:
        model = MiniDLLM(cfg)
    calls = [(call.args[0], call.kwargs.get("std", 1.0)) for call in normal.call_args_list]
    assert [std for p, std in calls if p is model.token_emb.weight] == [0.02]
    assert model.lm_head.weight is model.token_emb.weight
    for block in model.blocks:
        assert isinstance(block.attn.q_norm, torch.nn.Identity)
        assert isinstance(block.attn.k_norm, torch.nn.Identity)
        for layer in (block.attn.o, block.ffn.down):
            assert [std for p, std in calls if p is layer.weight] == [0.02 / math.sqrt(2*cfg.n_layers)]
        for layer in (block.attn.qkv, block.ffn.up, block.ffn.gate):
            assert [std for p, std in calls if p is layer.weight] == [0.02]
    assert [m.eps for m in model.modules() if isinstance(m, RMSNorm)] == [1e-5] * (2*cfg.n_layers + 1)
    assert model.time_mlp[0].out_features == model.time_mlp[2].in_features == 32
    assert all(p.count_nonzero() == 0 for p in model.time_mod_proj.parameters())
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_gqa_matches_independent_head_projections_rotations_and_gradients():
    torch.manual_seed(14)
    attention = Attention(48, 6, 8, n_kv_heads=2, use_qk_norm=False)
    x = torch.randn(2, 7, 48, requires_grad=True)
    cos, sin = precompute_rope_freqs_cis(8, 7, partial_rotary_factor=1.0)
    blocks = torch.arange(7) // 3
    allowed = blocks[:, None] >= blocks[None, :]
    actual = attention(x, cos, sin, block_mask=allowed)
    assert attention.qkv.weight.shape == (80, 48)
    q, k, v = attention.qkv.weight.split((48, 16, 16))
    angles = torch.arange(7)[:, None] / (10000 ** (torch.arange(4) / 4))
    phase = torch.polar(torch.ones_like(angles), angles)

    def rotate(z):
        return torch.view_as_real(torch.view_as_complex(z.reshape(2, 7, 4, 2)) * phase).flatten(-2)

    heads = []
    for head in range(6):
        group = head // 3
        query = rotate(F.linear(x, q[8*head:8*head+8]))
        key = rotate(F.linear(x, k[8*group:8*group+8]))
        value = F.linear(x, v[8*group:8*group+8])
        scores = query @ key.transpose(-1, -2) / math.sqrt(8)
        heads.append(scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ value)
    expected = F.linear(torch.cat(heads, -1), attention.o.weight)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    probe = torch.randn_like(actual)
    params = (x, attention.qkv.weight, attention.o.weight)
    grads = torch.autograd.grad(actual, params, probe)
    reference = torch.autograd.grad(expected, params, probe)
    for a, b in zip(grads, reference):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-5)


def test_gqa_packed_forward_backward_match_clean_history():
    torch.manual_seed(61)
    cfg = tiny()
    packed, single = PackedMiniDLLM(cfg), MiniDLLM(cfg)
    torch.nn.init.normal_(packed.time_mod_proj.weight, std=0.03)
    single.load_state_dict(packed.state_dict(), strict=True)
    ids = torch.randint(0, 64, (1, 48))
    ids[0, 36:] = 64
    docs = torch.tensor([[3, 3, 7]])
    pred = torch.zeros_like(ids, dtype=torch.bool)
    pred[0, :16:3] = pred[0, 16:32] = pred[0, 32:35] = True
    expected = []
    for start, end, time in [(0, 16, 6/16), (0, 32, 1.), (32, 48, 3/4)]:
        row = ids[:, start:end].clone()
        selected = pred[:, end-16:end]
        row[:, -16:].masked_fill_(selected, 64)
        logits = single(row, torch.tensor([time]), block_ids=torch.arange(end-start)//16)
        expected.append(logits[:, -16:][selected])
    expected = torch.cat(expected)
    torch.testing.assert_close(packed.packed_logits(ids, docs, pred), expected)
    loss = packed(ids, docs, pred)
    reference_loss = F.cross_entropy(expected, ids[pred], reduction="sum")
    torch.testing.assert_close(loss, reference_loss)
    loss.backward()
    reference_loss.backward()
    for (name, param), (other, ref) in zip(packed.named_parameters(), single.named_parameters()):
        assert name == other
        torch.testing.assert_close(param.grad, ref.grad, atol=1e-5, rtol=2e-5, msg=name)


@pytest.mark.parametrize("bad", [0, -1, 4, 1.5, True])
def test_invalid_kv_groups_rejected(bad):
    with pytest.raises(ValueError, match="n_kv_heads"):
        Attention(48, 6, 8, n_kv_heads=bad)
