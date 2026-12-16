"""Check the packed training pass against decoding one clean-history block at a time."""
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from minidllm.config import MiniDLLMConfig
from minidllm.model import MiniDLLM
from minidllm.packed_model import PackedMiniDLLM, _layout


def models(tied=False):
    torch.manual_seed(23)
    cfg = MiniDLLMConfig(vocab_size=65, mask_token_id=64, d_model=16, n_layers=2, n_heads=2,
                         head_dim=8, max_seq_len=96, tie_word_embeddings=tied, device="cpu")
    cfg.block_time_mode = "clean_history"
    packed = PackedMiniDLLM(cfg)
    reference = MiniDLLM(cfg)
    # A zero time projection would hide incorrect active fractions and history times.
    torch.nn.init.normal_(reference.time_mod_proj.weight, std=0.14)
    torch.nn.init.normal_(reference.time_mod_proj.bias, std=0.09)
    packed.load_state_dict(reference.state_dict(), strict=True)
    reference.load_state_dict(packed.state_dict(), strict=True)
    return packed, reference


def example():
    docs = torch.tensor([[9, 9, 9, 7, 7, -1], [9, 8, 8, 8, 8, 8], [-1]*6])
    targets = torch.arange(3*96).reshape(3, 96) % 64
    targets[0, 35:48] = 64  # Three real tokens and 13 visible tail slots.
    targets[0, 65:] = 64    # A singleton tail and an empty block.
    targets[1, 7:16] = 64
    targets[1, 87:] = 64
    targets[2] = 64
    pred = torch.zeros_like(targets, dtype=torch.bool)
    pred[:, ::2] = True
    pred[0, 16:32] = True
    pred[1, 48:64] = True
    return targets, docs, pred & targets.ne(64)


def independent(model, targets, docs, pred):
    logits = []
    for b, row in enumerate(docs):
        start = 0
        for i, doc in enumerate(row.tolist()):
            if doc == -1:
                continue
            if i == 0 or row[i-1] != doc:
                start = i * 16
            end = (i + 1) * 16
            ids = targets[b:b+1, start:end].clone()
            active = pred[b, end-16:end]
            time = active.sum() / ids[0, -16:].ne(64).sum()
            ids[0, -16:][active] = 64
            out = model(ids, time[None], block_ids=torch.arange(end-start) // 16)
            logits.append(out[0, -16:][active])
    return torch.cat(logits)


@pytest.mark.parametrize("tied", [False, True])
def test_packed_logits_sum_and_gradients_match_independent_blocks(tied):
    model, reference = models(tied)
    targets, docs, pred = example()
    expected = independent(reference, targets, docs, pred)
    actual = model.packed_logits(targets, docs, pred)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    loss = model(targets, docs, pred)
    expected_loss = F.cross_entropy(expected, targets[pred], reduction="sum")
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()
    expected_loss.backward()
    for (name, p), (other_name, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(p.grad, q.grad, atol=3e-5, rtol=2e-5, msg=name)


@torch.no_grad()
def test_no_clean_answer_future_document_empty_block_or_past_noise_leakage():
    model, _ = models()
    targets, docs, pred = example()

    def scores(data, masks=pred):
        output = torch.zeros(*data.shape, 65)
        output[masks] = model.packed_logits(data, docs, masks)
        return output

    base = scores(targets)
    # Block 1 is fully masked. Its labels may affect block 2 but never its own predictions.
    changed = targets.clone()
    changed[0, 16:32] += 1
    other = scores(changed)
    torch.testing.assert_close(base[0, :32], other[0, :32], rtol=0, atol=0)
    assert not torch.allclose(base[0, 32:48], other[0, 32:48])
    torch.testing.assert_close(base[0, 48:], other[0, 48:], rtol=0, atol=0)
    torch.testing.assert_close(base[1:], other[1:], rtol=0, atol=0)
    future = targets.clone()
    future[0, 32:35] += 1
    torch.testing.assert_close(base[0, :32], scores(future)[0, :32], rtol=0, atol=0)
    padding = targets.clone()
    padding[0, 80:] = 11
    padding[2] = 7
    torch.testing.assert_close(base, scores(padding), rtol=0, atol=0)
    other_pred = pred.clone()
    other_pred[0, :16] = True
    torch.testing.assert_close(base[0, 16:], scores(targets, other_pred)[0, 16:], rtol=0, atol=0)


def test_layout_resets_rope_and_reuses_one_mask_with_one_time_per_block():
    model, _ = models()
    targets, docs, pred = example()
    mask, positions = _layout(docs)
    assert mask.shape == (3, 1, 192, 192) and mask.dtype == torch.bool
    assert mask.any(dim=-1).all()
    assert torch.equal(positions[:, :96], positions[:, 96:])
    assert positions[0, :96:16].tolist() == [0, 16, 32, 0, 16, 0]
    assert positions[1, :96:16].tolist() == [0, 0, 16, 32, 48, 64]
    assert mask[0, 0, 32, :48].all() and not mask[0, 0, 32, 48:].any()
    assert mask[0, 0, 128].nonzero().flatten().tolist() == list(range(32)) + list(range(128, 144))
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa, \
            patch.object(model.time_mlp, "forward", wraps=model.time_mlp.forward) as time, \
            patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as head:
        loss = model(targets, docs, pred)
    assert torch.isfinite(loss)
    assert len(sdpa.call_args_list) == 2
    assert sdpa.call_args_list[0].kwargs["attn_mask"] is sdpa.call_args_list[1].kwargs["attn_mask"]
    assert time.call_count == 1 and time.call_args.args[0].shape == (1 + docs.numel(), 1)
    assert time.call_args.args[0][:7, 0].tolist() == pytest.approx([0, 0.5, 1, 2/3, 0.5, 1, 0])
    assert head.call_count == 1 and head.call_args.args[0].shape == (int(pred.sum()), model.d_model)


@pytest.mark.parametrize("empty", [False, True])
def test_bf16_autocast_returns_finite_fp32_sum_even_for_empty_rows(empty):
    model, _ = models()
    batch = example()
    if empty:
        batch = tuple(t[-1:] for t in batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(*batch)
    assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)
    assert (loss.item() == 0) == empty
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_packed_input_contract():
    with pytest.raises(ValueError, match="clean_history"):
        PackedMiniDLLM(MiniDLLMConfig())
    model, _ = models()
    targets, docs, pred = example()
    with pytest.raises(ValueError, match="targets"):
        model(targets[:, :-1], docs, pred)
    with pytest.raises(ValueError, match="doc_ids"):
        model(targets, docs.int(), pred)
    with pytest.raises(ValueError, match="pred"):
        model(targets, docs, pred.long())
    pred[0, 35] = True
    with pytest.raises(ValueError, match="padding"):
        model(targets, docs, pred)
