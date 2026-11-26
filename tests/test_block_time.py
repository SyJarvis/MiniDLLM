from types import SimpleNamespace

import pytest
import torch

from minidllm.model import MiniDLLM


def tiny_model(mode=None):
    cfg = SimpleNamespace(vocab_size=41, mask_token_id=40, d_model=16, n_layers=2,
                          n_heads=2, head_dim=8, max_seq_len=16, dropout=0.0)
    if mode is not None:
        cfg.block_time_mode = mode
    torch.manual_seed(8)
    model = MiniDLLM(cfg).eval()
    # The pretrained weights have learned a time projection. A zero projection
    # would hide any accidental use of the wrong time.
    torch.nn.init.normal_(model.time_mod_proj.weight, std=0.15)
    return model


def dense_reference(model, ids, token_times, blocks, valid):
    x = model.token_emb(ids)
    cos, sin = model._get_rope_cache(ids.size(1), ids.device)
    mask = (blocks[:, :, None] >= blocks[:, None, :])[:, None] & valid[:, None, None, :]
    mods = model.time_mod_proj(model.time_mlp(token_times[..., None])).reshape(
        *ids.shape, model.n_layers, 4, model.d_model)
    for i, layer in enumerate(model.blocks):
        x = layer(x, cos, sin, *mods[:, :, i].unbind(2), key_valid=valid, block_mask=mask)
    return model.lm_head(model.norm_f(x))


def test_clean_history_matches_independent_token_times_and_gradients():
    model, reference = tiny_model("clean_history"), tiny_model()
    reference.load_state_dict(model.state_dict(), strict=True)
    # Includes visible tokens inside the active block, external batch padding,
    # a third document block, and a one-block sample with no history.
    ids = torch.tensor([[4, 6, 7, 9, 40, 2], [1, 2, 3, 40, 5, 40], [40, 3, 40, 1, 1, 1]])
    blocks = torch.tensor([[0, 0, 1, 1, 1, 99], [0, 0, 1, 1, 2, 2], [0, 0, 0, 9, 9, 9]])
    valid = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]],
                         dtype=torch.bool)
    t = torch.tensor([0.25, 0.75, 1.0])
    time_map = torch.tensor([[0, 0, 0.25, 0.25, 0.25, 0], [0, 0, 0, 0, 0.75, 0.75],
                             [1.0, 1.0, 1.0, 0, 0, 0]])
    actual = model(ids, t, key_valid=valid, block_ids=blocks)
    expected = dense_reference(reference, ids, time_map, blocks, valid)
    torch.testing.assert_close(actual[valid], expected[valid])
    actual[valid].mean().backward()
    expected[valid].mean().backward()
    for (name, param), (other_name, other) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(param.grad, other.grad)
    # Cached representations of the clean history must stay fixed while the active block denoises.
    other = model(ids, t * 0.5, key_valid=valid, block_ids=blocks)
    history = valid & (time_map == 0)
    torch.testing.assert_close(actual[history], other[history], rtol=0, atol=0)
    assert not torch.allclose(actual[valid & ~history], other[valid & ~history])


def test_blockwise_generation_keeps_prompt_and_finished_blocks_at_zero_time(monkeypatch):
    model = tiny_model("clean_history")
    original_forward = model.forward
    active_blocks = []

    def check_forward(ids, t, *, block_ids):
        logits = original_forward(ids, t, block_ids=block_ids)
        # The three-token SFT prompt is one block, followed by four-token answer blocks.
        start = 3 + 4 * ((ids.size(1) - 4) // 4)
        token_times = t.new_zeros(ids.shape)
        token_times[:, start:] = t[:, None]
        ref = dense_reference(model, ids, token_times, block_ids[None], torch.ones_like(ids, dtype=torch.bool))
        torch.testing.assert_close(logits, ref)
        active_blocks.append(start)
        return logits

    monkeypatch.setattr(model, "forward", check_forward)
    model.generate_blockwise(torch.tensor([3, 30, 2]), gen_len=8, block_size=4, steps_per_block=4,
                             editing_threshold=None)
    assert set(active_blocks) == {3, 7}


def test_default_global_compatibility_and_contract():
    default, global_model = tiny_model(), tiny_model("global")
    global_model.load_state_dict(default.state_dict(), strict=True)
    ids, t = torch.tensor([[4, 9, 40, 10]]), torch.tensor([0.5])
    blocks = torch.tensor([0, 0, 1, 1])
    torch.testing.assert_close(default(ids, t, block_ids=blocks), global_model(ids, t, block_ids=blocks),
                               rtol=0, atol=0)
    with pytest.raises(ValueError, match="requires block_ids"):
        tiny_model("clean_history")(ids, t)
    with pytest.raises(ValueError, match="block_time_mode"):
        tiny_model("unknown")
