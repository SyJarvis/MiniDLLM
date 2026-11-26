"""Visible-token corruption for block-causal pretraining, deterministic per cached window."""

import random

import torch


OBJECTIVE = "visible_recovery_0p1"
SEED = 20261120
PROBABILITY = 0.25
WEIGHT = 0.1
DONOR_LOOKBACK = 16


def protected_ids(tokenizer, mask_id, eos_id):
    if tokenizer.eos_token_id != eos_id:
        raise ValueError("tokenizer EOS differs from the cache")
    return {mask_id, eos_id, *tokenizer.all_special_ids,
            *(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)}


def corrupt_batch(batch, indices, special_ids):
    """Change ordinary visible tokens in the active block, using the original visible window."""
    inputs, _, masked, times, valid, blocks = batch
    if len(indices) != len(inputs):
        raise ValueError("one dataset index is required per input row")
    observed = inputs.clone()
    wrong = torch.zeros_like(masked)
    counts = dict(windows=len(indices), active_ordinary_visible=0, replaced_positions=0, touched_windows=0)
    for row, (index, mask_fraction) in enumerate(zip(indices, times.tolist())):
        if mask_fraction == 1.0:  # The only visible active-block positions can be tail padding.
            continue
        ids = inputs[row].tolist()
        block_ids = blocks[row].tolist()
        positions = valid[row].nonzero(as_tuple=True)[0].tolist()
        active = block_ids[positions[-1]]  # CachedBlocks assigns blocks in document order.
        masked_row = masked[row].tolist()
        visible = [p for p in positions if not masked_row[p] and ids[p] not in special_ids]
        candidates = [i for i, p in enumerate(visible) if block_ids[p] == active]
        counts["active_ordinary_visible"] += len(candidates)
        rng = random.Random((SEED << 64) + int(index))
        # Draw all Bernoulli decisions before consuming any RNG draws for donor selection.
        chosen = [i for i in candidates if rng.random() < PROBABILITY]
        replaced = 0
        for i in chosen:
            pos = visible[i]
            donors = [p for p in visible[max(0, i - DONOR_LOOKBACK):i] if ids[p] != ids[pos]]
            if not donors:
                donors = [p for p in visible if ids[p] != ids[pos]]
            if donors:
                observed[row, pos] = ids[rng.choice(donors)]
                wrong[row, pos] = True
                replaced += 1
        counts["replaced_positions"] += replaced
        counts["touched_windows"] += bool(replaced)
    return (observed, *batch[1:]), wrong, counts
