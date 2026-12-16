"""Check whether masked reconstruction uses the matching context on unseen blocks."""
import torch

from minidllm.blocks import block_loss, build_block_sample, collate_blocks
from minidllm.config import config_800m
from minidllm.model import MiniDLLM


def _batch(prefixes, counts):
    # Independent prefix symbols 3..6 map to a disjoint target vocabulary 7..10.
    block_ids = torch.arange(32) // 16
    samples = []
    for prefix, count in zip(prefixes, counts):
        positions = torch.randperm(16)[:count].tolist()
        sample = build_block_sample(torch.cat((prefix, prefix + 4)), 16, 16, positions, 15)
        samples.append((*sample, block_ids))
    return collate_blocks(samples, 15)


@torch.no_grad()
def _accuracy(model, batch, perturb=False):
    inputs, targets, pred, times, valid, block_ids = batch
    if perturb:
        # Change only the clues for masked positions, keeping visible targets and labels fixed.
        inputs = inputs.clone()
        prefix = inputs[:, :16]
        prefix.copy_(torch.where(pred[:, 16:], 3 + (prefix - 3 + 1) % 4, prefix))
    logits = model(inputs, times, key_valid=valid, block_ids=block_ids)
    return logits[pred].argmax(-1).eq(targets[pred]).float().mean().item()


def test_conditional_mask_learning_and_blockwise_generation():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(713)
            _train_and_check()
    finally:
        torch.set_num_threads(threads)


def _train_and_check():
    cfg = config_800m("cpu")
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 16, 15, 32
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 64, 2, 2, 32, 128
    model = MiniDLLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    heldout = torch.randint(3, 7, (64, 16))
    fixed = [_batch(heldout, [k] * len(heldout)) for k in (1, 8, 15, 16)]
    train = torch.randint(3, 7, (96, 16, 16))
    assert set(map(tuple, train.reshape(-1, 16).tolist())).isdisjoint(map(tuple, heldout.tolist()))
    assert _accuracy(model, fixed[-1]) < 0.5
    for prefixes in train:
        batch = _batch(prefixes, [16] * 8 + torch.randint(1, 16, (8,)).tolist())
        loss = block_loss(model, batch, "cpu")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    model.eval()
    for batch in fixed:
        assert _accuracy(model, batch) > 0.9
        assert _accuracy(model, batch, perturb=True) < 0.1
    outputs = [model.generate_blockwise(prefix, 16, steps_per_block=16, temperature=1.0,
                                       sample=False, editing_threshold=None)[16:] for prefix in heldout[:8]]
    assert torch.stack(outputs).eq(heldout[:8] + 4).float().mean().item() > 0.9
