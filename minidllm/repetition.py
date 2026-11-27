"""Sparse unlikelihood targets for copying a trigram from the preceding block."""

from collections import defaultdict

import torch


OBJECTIVE = "cross_block_unlikelihood_0p1"
WEIGHT = 0.1
BLOCK_SIZE = 16
COUNT_KEYS = (
    "windows", "masked_positions", "windows_with_previous_block",
    "anchored_positions", "gold_exempt_positions", "candidate_windows",
    "candidate_positions", "candidate_tokens",
)
REDUCTION = "mean over unique candidates per position, sum over positions / all masked positions per window, mean windows"


def build_candidates(batch, special_ids, block_size=BLOCK_SIZE):
    """Return CPU ``[row, position, token]`` negatives and deterministic exposure counts.

    A masked slot may occupy any of the three positions in the current trigram.
    Its other two slots must be visible ordinary tokens. Reference trigrams lie
    wholly inside the immediately preceding complete block. Only the gold token
    at the masked slot is read from targets, to exempt it from the negative set.
    """
    if len(batch) != 6 or block_size < 3:
        raise ValueError("trigram candidates require a block-labelled batch and block size >= 3")
    inputs, targets, masked, _, valid, blocks = batch
    if any(value.device.type != "cpu" for value in batch):
        raise ValueError("construct repetition candidates on the CPU batch before device transfer")
    if (masked & ~valid).any():
        raise ValueError("masked supervision outside valid tokens")
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["windows"] = len(inputs)
    counts["masked_positions"] = int(masked.sum())
    negatives = []
    for row in range(len(inputs)):
        ids, gold = inputs[row].tolist(), targets[row].tolist()
        is_masked, is_valid, block_ids = masked[row].tolist(), valid[row].tolist(), blocks[row].tolist()
        positions = masked[row].nonzero(as_tuple=True)[0].tolist()
        if not positions:
            continue
        active = block_ids[positions[0]]
        if any(block_ids[position] != active for position in positions):
            raise ValueError("masked positions must lie within one active block")
        previous = [position for position in range(len(ids))
                    if is_valid[position] and block_ids[position] == active - 1]
        if (len(previous) != block_size or
                previous != list(range(previous[0], previous[0] + block_size))):
            continue
        counts["windows_with_previous_block"] += 1
        source = defaultdict(set)
        for start in previous[:-2]:
            triple = ids[start:start + 3]
            if any(is_masked[position] or ids[position] in special_ids
                   for position in range(start, start + 3)):
                continue
            for missing in range(3):
                anchors = tuple(triple[index] for index in range(3) if index != missing)
                source[missing, anchors].add(triple[missing])
        row_candidates = 0
        for position in positions:
            if gold[position] in special_ids:
                continue
            choices = set()
            anchored = False
            for start in range(max(0, position - 2), min(position + 1, len(ids) - 2)):
                span = range(start, start + 3)
                if any(not is_valid[index] or block_ids[index] != active for index in span):
                    continue
                other = [index for index in span if index != position]
                if any(is_masked[index] or ids[index] in special_ids for index in other):
                    continue
                anchored = True
                choices.update(source[position - start, tuple(ids[index] for index in other)])
            counts["anchored_positions"] += anchored
            counts["gold_exempt_positions"] += gold[position] in choices
            choices.discard(gold[position])
            if choices:
                counts["candidate_positions"] += 1
                row_candidates += 1
                negatives.extend((row, position, token) for token in sorted(choices))
        counts["candidate_windows"] += bool(row_candidates)
    counts["candidate_tokens"] = len(negatives)
    return torch.tensor(negatives, dtype=torch.long).reshape(-1, 3), counts


def loss_by_window(logits, masked, candidates):
    """Compute -log(1-p) without probability clipping, including near-certain tokens."""
    if candidates.numel() == 0:
        return logits.new_zeros(logits.size(0), dtype=torch.float32)
    rows, positions, tokens = candidates.to(logits.device).unbind(dim=1)
    selected = logits[rows, positions].float()
    # log Z - log Z_without_negative remains finite even when softmax rounds p to 1.
    other_logits = selected.scatter(1, tokens[:, None], -torch.inf)
    penalties = torch.logsumexp(selected, dim=-1) - torch.logsumexp(other_logits, dim=-1)
    _, inverse, candidate_counts = torch.unique(rows * logits.size(1) + positions,
                                                return_inverse=True, return_counts=True)
    penalties = penalties / candidate_counts[inverse]
    totals = penalties.new_zeros(logits.size(0)).index_add(0, rows, penalties)
    return totals / masked.sum(dim=1).clamp_min(1)
