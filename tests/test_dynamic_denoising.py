"""Blockwise confidence scheduling and compatibility with fixed denoising."""
import json
from unittest.mock import patch

import pytest
import torch

from minidllm.config import MiniDLLMConfig
from minidllm.model import MiniDLLM


@pytest.fixture
def model():
    torch.manual_seed(14)
    return MiniDLLM(MiniDLLMConfig(vocab_size=16, mask_token_id=15, d_model=16, n_layers=1,
                                   n_heads=2, head_dim=8, max_seq_len=32, device="cpu")).eval()


def test_threshold_is_inclusive_and_reveals_two_then_three_then_one(model):
    groups = [{1, 4}, {0, 2, 5}, {3}]
    seen, trace = [], []

    def forward(ids, t, block_ids):
        ready = groups[len(seen)]
        seen.append((ids[0].tolist(), t.item()))
        logits = torch.full((1, 8, 16), -200.)
        for i in range(6):
            row = logits[0, 2+i]
            if ids[0, 2+i] != 15:
                row.fill_(torch.nan)  # A committed position must never be sampled again.
                continue
            row[15] = 200.
            row[[3+i, 13]] = 0.  # Exactly 1/2 after excluding MASK.
            if i not in ready:
                row[[10, 11]] = 0.
        return logits

    with patch.object(model, "forward", side_effect=forward):
        result = model.generate_blockwise(torch.tensor([1, 2]), 6, block_size=6,
                                          confidence_threshold=0.5, denoise_trace=trace)
    assert result.tolist() == list(range(1, 9))
    assert [ids for ids, _ in seen] == [[1, 2] + [15]*6, [1, 2, 15, 4, 15, 15, 7, 15],
                                         [1, 2, 3, 4, 5, 15, 7, 8]]
    assert [t for _, t in seen] == pytest.approx([1, 4/6, 1/6])
    assert json.loads(json.dumps(trace)) == [
        dict(block=0, step=i, remaining=n, committed=k, eligible=k, fallback=False, forced=0)
        for i, n, k in [(1, 6, 2), (2, 4, 3), (3, 1, 1)]]


@pytest.mark.parametrize("ready", [0, 2])
def test_fallback_and_step_cap_share_the_final_forward(model, ready):
    first = torch.zeros(1, 6, 16)
    first[0, 3, 7] = 4  # Highest probability in the block, still strictly below 1.
    final = torch.zeros_like(first)
    final[..., 8] = 1
    final[0, 1:1+ready, 8] = 200
    trace = []
    with patch.object(model, "forward", side_effect=[first, final]) as run:
        result = model.generate_blockwise(torch.tensor([1]), 5, steps_per_block=2,
                                          confidence_threshold=1., denoise_trace=trace)
    assert run.call_count == 2
    assert result.tolist() == [1, 8, 8, 7, 8, 8]
    assert trace == [
        dict(block=0, step=1, remaining=5, committed=1, eligible=0, fallback=True, forced=0),
        dict(block=0, step=2, remaining=4, committed=4, eligible=ready, fallback=not ready,
             forced=4-max(1, ready))]


@pytest.mark.parametrize("sample", [False, True])
def test_zero_threshold_finishes_each_block_and_short_tail_in_one_pass(model, sample):
    prompt = torch.tensor([2, 3])
    trace, seen = [], []
    original = model.forward

    def forward(ids, t, block_ids):
        seen.append((ids[0].clone(), t.item(), block_ids.tolist()))
        return original(ids, t, block_ids=block_ids)

    options = dict(gen_len=7, block_size=3, sample=sample, confidence_threshold=0)
    torch.manual_seed(42)
    with patch.object(model, "forward", side_effect=forward):
        result = model.generate_blockwise(prompt, denoise_trace=trace, **options)
    torch.manual_seed(42)
    assert torch.equal(result, model.generate_blockwise(prompt, **options))
    assert result[:2].tolist() == [2, 3] and 15 not in result
    assert len(seen) == len(trace) == 3
    for i, size in enumerate((3, 3, 1)):
        ids, t, blocks = seen[i]
        assert torch.equal(ids[:-size], result[:2 + 3*i])
        assert ids[-size:].tolist() == [15]*size and t == 1.
        assert blocks == [0, 0] + [1 + j//3 for j in range(3*i + size)]
        assert trace[i] == dict(block=i, step=1, remaining=size, committed=size,
                                eligible=size, fallback=False, forced=0)


def test_sample_uses_the_probability_of_the_draw_not_the_mode(model):
    logits = torch.full((1, 3, 16), -200.)
    logits[0, 1, [3, 5]] = torch.tensor([0.9, 0.1]).log()
    logits[0, 2, [4, 6]] = torch.tensor([0.7, 0.3]).log()
    draws = [torch.tensor([[5], [4]]), torch.tensor([[3]])]
    trace = []
    with patch.object(model, "forward", return_value=logits), \
            patch.object(torch, "multinomial", side_effect=draws) as sample:
        result = model.generate_blockwise(torch.tensor([1]), 2, temperature=1., sample=True,
                                          confidence_threshold=0.6, denoise_trace=trace)
    assert result.tolist() == [1, 3, 4]
    assert [args.args[0].shape[0] for args in sample.call_args_list] == [2, 1]
    assert [row["eligible"] for row in trace] == [1, 1]


def test_disabled_early_eos_waits_for_the_whole_block(model):
    first = torch.zeros(1, 5, 16)
    first[0, -1, 2] = 10
    final = torch.zeros_like(first)
    final[0, [1, 2, 3], [5, 2, 7]] = 10
    trace = []
    with patch.object(model, "forward", side_effect=[first, final]) as run:
        result = model.generate_blockwise(torch.tensor([2]), 8, block_size=4, eos_token_id=2, early_eos=False,
                                          confidence_threshold=0.9, denoise_trace=trace)
    assert result.tolist() == [2, 5, 2] and run.call_count == 2
    assert [r["committed"] for r in trace] == [1, 3]


@pytest.mark.parametrize("threshold", [None, 0.9])
@pytest.mark.parametrize("sample", [False, True])
def test_first_committed_eos_stops_in_one_pass_even_with_an_accepted_suffix(model, threshold, sample):
    logits = torch.zeros(1, 6, 16)
    logits[0, 2, 2] = logits[0, 4, 7] = 200
    trace = []
    with patch.object(model, "forward", return_value=logits) as run:
        out = model.generate_blockwise(torch.tensor([2, 1]), 12, block_size=4, steps_per_block=2, sample=sample,
                                       eos_token_id=2, confidence_threshold=threshold, denoise_trace=trace)
    assert run.call_count == 1 and out.tolist() == [2, 1, 2]
    assert trace == [dict(block=0, step=1, remaining=4, committed=2, eligible=2 if threshold else None,
                          fallback=False, forced=0, skipped_after_eos=2)]


@pytest.mark.parametrize("threshold", [None, 0.9])
def test_only_committed_eos_shrinks_the_next_input_and_an_earlier_eos_can_shrink_it_again(model, threshold):
    seen, trace = [], []

    def forward(ids, t, block_ids):
        offset, token = [(4, 2), (2, 2), (1, 7), (0, 6)][len(seen)]
        seen.append((ids[0].tolist(), t.item(), block_ids.tolist()))
        logits = torch.zeros(1, ids.size(1), 16)
        logits[0, 2, 2] = 1  # An uncommitted EOS at offset zero must not end the block.
        logits[0, 2 + offset, token] = 200
        if threshold is not None:
            logits[ids.ne(15)] = torch.nan  # The compacted pending indices exclude accepted positions.
        return logits

    with patch.object(model, "forward", side_effect=forward):
        out = model.generate_blockwise(torch.tensor([2, 1]), 14, block_size=7, steps_per_block=7,
                                       eos_token_id=2, confidence_threshold=threshold, denoise_trace=trace)
    assert out.tolist() == [2, 1, 6, 7, 2]
    assert [x for x, _, _ in seen] == [[2, 1] + [15]*7, [2, 1, 15, 15, 15, 15, 2],
                                       [2, 1, 15, 15, 2], [2, 1, 15, 7, 2]]
    assert [t for _, t, _ in seen] == pytest.approx([1, 4/5, 2/3, 1/3])
    assert [b for _, _, b in seen] == [[0, 0] + [1]*n for n in (7, 5, 3, 3)]
    assert [r["committed"] for r in trace] == [1]*4
    assert [r.get("skipped_after_eos") for r in trace] == [2, 1, None, None]
    assert [r["remaining"] for r in trace] == [7, 4, 2, 1]


def test_fallback_eos_then_force_the_shortened_prefix_at_step_cap(model):
    first = torch.zeros(1, 9, 16)
    first[0, 4, 2] = 4
    last = torch.zeros(1, 5, 16)
    last[0, [1, 2, 3], [5, 6, 7]] = 1
    trace = []
    with patch.object(model, "forward", side_effect=[first, last]) as run:
        out = model.generate_blockwise(torch.tensor([1]), 16, block_size=8, steps_per_block=2, eos_token_id=2,
                                       confidence_threshold=1., denoise_trace=trace)
    assert run.call_count == 2 and out.tolist() == [1, 5, 6, 7, 2]
    assert run.call_args.args[1].item() == 3/4
    assert trace == [
        dict(block=0, step=1, remaining=8, committed=1, eligible=0, fallback=True, forced=0, skipped_after_eos=4),
        dict(block=0, step=2, remaining=3, committed=3, eligible=0, fallback=True, forced=2)]


def test_eos_at_last_position_of_second_block_waits_for_prefix_but_never_starts_a_third(model):
    first = torch.zeros(1, 5, 16)
    first[..., 5] = 200
    second = torch.zeros(1, 9, 16)
    second[0, -1, 2] = 200
    last = torch.zeros_like(second)
    last[..., 7] = 200
    trace, seen = [], []

    def forward(ids, t, block_ids):
        seen.append(ids[0].tolist())
        return (first, second, last)[len(seen) - 1]

    with patch.object(model, "forward", side_effect=forward) as run:
        out = model.generate_blockwise(torch.tensor([2]), 11, block_size=4, eos_token_id=2,
                                       confidence_threshold=0.9, denoise_trace=trace)
    assert out.tolist() == [2] + [5]*4 + [7]*3 + [2]
    assert seen[-1] == [2] + [5]*4 + [15]*3 + [2]
    assert run.call_args.kwargs["block_ids"].tolist() == [0] + [1]*4 + [2]*4
    assert [r["block"] for r in trace] == [0, 1, 1] and [r["remaining"] for r in trace] == [4, 4, 3]
    assert all("skipped_after_eos" not in r for r in trace)


def test_fixed_sampling_short_tail_clips_the_suffix_without_touching_history(model):
    seen, trace = [], []

    def forward(ids, t, block_ids):
        seen.append((ids.size(1), t.item(), block_ids.tolist()))
        logits = torch.zeros(1, ids.size(1), 16)
        if len(seen) <= 2:
            logits[..., 5] = 200
        elif len(seen) == 3:
            logits[0, 6, 2] = 200
        else:
            logits[..., 6] = 200
        return logits

    with patch.object(model, "forward", side_effect=forward):
        out = model.generate_blockwise(torch.tensor([2]), 7, block_size=4, steps_per_block=2, sample=True,
                                       eos_token_id=2, denoise_trace=trace)
    assert out.tolist() == [2] + [5]*4 + [6, 2]
    assert [n for n, _, _ in seen] == [5, 5, 8, 7]
    assert seen[-1] == (7, 0.5, [0] + [1]*4 + [2]*2)
    assert trace[2]["skipped_after_eos"] == 1 and trace[3]["committed"] == 1


def test_editing_can_reopen_prefix_but_not_accepted_eos(model):
    first = torch.zeros(1, 7, 16)
    first[0, 1, 5] = first[0, 3, 2] = 200
    # Both the prefix token and the EOS now have low confidence.
    edit = torch.zeros(1, 4, 16)
    edit[..., 9] = 200
    final = torch.zeros_like(edit)
    final[0, [1, 2, 3], [8, 6, 9]] = 200
    seen = []

    def forward(ids, t, block_ids):
        seen.append(ids[0].tolist())
        return (first, edit, final)[len(seen) - 1]

    with patch.object(model, "forward", side_effect=forward) as run:
        out = model.generate_blockwise(torch.tensor([1]), 12, block_size=6, steps_per_block=3,
                                       editing_threshold=0.5, eos_token_id=2)
    assert out.tolist() == [1, 8, 6, 2]
    assert seen[1:] == [[1, 5, 15, 2], [1, 15, 15, 2]]
    assert [c.args[1].item() for c in run.call_args_list] == pytest.approx([1., 1/3, 2/3])


@pytest.mark.parametrize("threshold", [None, 0.75])
def test_pending_masks_are_never_mistaken_for_eos(model, threshold):
    opts = dict(gen_len=7, block_size=4, steps_per_block=6, confidence_threshold=threshold, sample=True)
    prompt = torch.tensor([3])
    torch.manual_seed(785)
    expected = model.generate_blockwise(prompt, **opts)
    torch.manual_seed(785)
    actual = model.generate_blockwise(prompt, eos_token_id=15, **opts)
    assert torch.equal(actual, expected) and len(actual) == 8 and 15 not in actual


def test_fixed_mode_retains_default_editing_and_records_zero_progress_rounds(model):
    def run(**options):
        times = []

        def forward(ids, t, block_ids):
            times.append(t.item())
            return torch.zeros(1, 3, 16)

        with patch.object(model, "forward", side_effect=forward):
            out = model.generate_blockwise(torch.tensor([1]), 2, steps_per_block=4, **options)
        return out.tolist(), times

    assert run() == run(editing_threshold=0.3) == ([1, 0, 0], [1., 1., 0.5, 1.])
    trace = []
    assert run(denoise_trace=trace) == run(editing_threshold=None) == ([1, 0, 0], [1., 1., 0.5])
    assert trace == [dict(block=0, step=i, remaining=n, committed=k, eligible=None, fallback=False, forced=0)
                     for i, n, k in [(1, 2, 0), (2, 2, 1), (3, 1, 1)]]


def test_nonfinite_logits_report_original_position_after_compaction(model):
    first = torch.zeros(1, 4, 16)
    first[0, 1, 7] = 10
    last = torch.zeros_like(first)
    last[0, 3] = torch.nan
    with patch.object(model, "forward", side_effect=[first, last]), \
            pytest.raises(ValueError, match="position 3"):
        model.generate_blockwise(torch.tensor([1]), 3, confidence_threshold=0.9)


@pytest.mark.parametrize("threshold", [-0.1, 1.01, float("inf"), float("nan"), "0.5"])
def test_invalid_threshold(model, threshold):
    with pytest.raises(ValueError, match="confidence_threshold"):
        model.generate_blockwise(torch.tensor([1]), 2, confidence_threshold=threshold)


def test_trace_type_and_editing_conflicts(model):
    for options in (dict(confidence_threshold=0), dict(denoise_trace=[])):
        with pytest.raises(ValueError, match="editing_threshold"):
            model.generate_blockwise(torch.tensor([1]), 2, editing_threshold=0.3, **options)
    with pytest.raises(ValueError, match="denoise_trace"):
        model.generate_blockwise(torch.tensor([1]), 2, denoise_trace={})
