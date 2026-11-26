import json
import math

import pytest
import torch

from minidllm import pretrain, repetition
from minidllm.blocks import block_loss, build_block_sample, collate_blocks


MASK = 63
SPECIAL = {0, 1, 2, MASK}


def sample(previous, current, masked, *, earlier=None):
    prefix = (earlier or []) + previous
    tokens = torch.tensor(prefix + current)
    item = build_block_sample(tokens, len(prefix), 16, masked, MASK, allow_empty_prefix=True)
    return (*item, torch.arange(item[4]) // 16)


@pytest.mark.parametrize("offset", [0, 1, 2])
def test_all_three_masked_slot_offsets_and_gold_exemption(offset):
    previous = [10, 11, 12] + [20] * 13
    current = [10, 11, 12] + [30] * 13
    current[offset] = 40
    batch = collate_blocks([sample(previous, current, [offset])], MASK)
    before = tuple(value.clone() for value in batch)
    candidates, counts = repetition.build_candidates(batch, SPECIAL)
    assert candidates.tolist() == [[0, 16 + offset, [10, 11, 12][offset]]]
    assert counts["candidate_positions"] == counts["candidate_tokens"] == counts["candidate_windows"] == 1
    assert all(torch.equal(a, b) for a, b in zip(batch, before))
    batch[1][0, 16 + offset] = [10, 11, 12][offset]
    candidates, counts = repetition.build_candidates(batch, SPECIAL)
    assert candidates.shape == (0, 3)
    assert counts["gold_exempt_positions"] == 1


def test_candidates_deduplicate_and_ignore_masked_anchors():
    previous = [10, 11, 12, 10, 11, 13, 10, 11, 12] + [20] * 7
    current = [10, 11, 40] + [30] * 13
    batch = collate_blocks([sample(previous, current, [2])], MASK)
    candidates, counts = repetition.build_candidates(batch, SPECIAL)
    assert candidates.tolist() == [[0, 18, 12], [0, 18, 13]]
    assert counts["candidate_positions"] == 1 and counts["candidate_tokens"] == 2
    for mask_positions in ([1, 2], range(16)):
        batch = collate_blocks([sample(previous, current, mask_positions)], MASK)
        candidates, _ = repetition.build_candidates(batch, SPECIAL)
        assert candidates.shape == (0, 3)


@pytest.mark.parametrize("special_position", [0, 1, 2])
def test_source_trigram_requires_all_ordinary_tokens(special_position):
    previous = [10, 11, 12] + [20] * 13
    current = [10, 11, 40] + [30] * 13
    previous[special_position] = 2
    if special_position < 2:
        current[special_position] = 2
    candidates, _ = repetition.build_candidates(
        collate_blocks([sample(previous, current, [2])], MASK), SPECIAL)
    assert candidates.shape == (0, 3)


def test_only_immediately_previous_block_and_no_future_or_padding():
    source = [10, 11, 12] + [20] * 13
    current = [10, 11, 40] + [30] * 13
    older_only = collate_blocks([sample([20] * 16, current, [2], earlier=source)], MASK)
    assert repetition.build_candidates(older_only, SPECIAL)[0].numel() == 0
    batch = collate_blocks([sample(source, current, [2])], MASK)
    batch[4][0, 16] = False
    assert repetition.build_candidates(batch, SPECIAL)[0].numel() == 0
    # A future block containing the source cannot supply candidates for the active block.
    no_source = collate_blocks([sample([20] * 16, current, [2])], MASK)
    expanded = tuple(torch.cat((value, torch.tensor([source], dtype=value.dtype)), dim=1)
                     if value.ndim == 2 else value for value in no_source)
    expanded[2][:, 32:] = False
    expanded[4][:, 32:] = True
    expanded[5][:, 32:] = 2
    assert repetition.build_candidates(expanded, SPECIAL)[0].numel() == 0


def test_current_trigram_cannot_cross_block_boundary():
    previous = [10, 11, 12] + [20] * 11 + [10, 11]
    current = [40] + [30] * 15
    candidates, _ = repetition.build_candidates(
        collate_blocks([sample(previous, current, [0])], MASK), SPECIAL)
    assert candidates.numel() == 0


def test_no_prefix_and_short_tail_masks():
    full = sample([], [30] * 16, range(16))
    short = sample([10, 11, 12] + [20] * 13, [10, 11, 40, MASK, MASK], [2])
    batch = collate_blocks([full, short], MASK)
    candidates, counts = repetition.build_candidates(batch, SPECIAL)
    assert candidates.tolist() == [[1, 18, 12]]
    assert counts["windows"] == 2 and counts["windows_with_previous_block"] == 1


def test_penalty_normalization_and_gradients_match_reference():
    torch.manual_seed(11)
    logits = torch.randn(2, 4, 7, requires_grad=True)
    masked = torch.tensor([[True, True, False, False], [True, False, False, False]])
    candidates = torch.tensor([[0, 0, 1], [0, 0, 2], [0, 1, 3], [1, 0, 4]])
    actual = repetition.loss_by_window(logits, masked, candidates)
    probs = logits.softmax(dim=-1)
    first = ((-torch.log1p(-probs[0, 0, 1]) - torch.log1p(-probs[0, 0, 2])) / 2
             - torch.log1p(-probs[0, 1, 3])) / 2
    expected = torch.stack((first, -torch.log1p(-probs[1, 0, 4])))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected.sum(), logits)[0])


def test_near_certain_negative_has_finite_loss_and_correct_gradient():
    logits = torch.tensor([[[1000.0, 0.0, 0.0]]], requires_grad=True)
    penalty = repetition.loss_by_window(logits, torch.ones(1, 1, dtype=torch.bool), torch.tensor([[0, 0, 0]]))
    assert penalty.item() == pytest.approx(1000 - math.log(2), abs=1e-4)
    penalty.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[[1.0, -0.5, -0.5]]]))


def test_block_loss_default_and_empty_candidate_gradients_are_identical():
    torch.manual_seed(12)
    logits = torch.randn(1, 4, 7, requires_grad=True)
    targets = torch.tensor([[2, 3, 4, 5]])
    masked = torch.tensor([[False, True, True, False]])
    batch = (targets, targets, masked, torch.ones(1), torch.ones_like(masked))
    model = lambda *args, **kwargs: logits
    clean = block_loss(model, batch, "cpu")
    empty = block_loss(model, batch, "cpu", repetition_candidates=torch.empty(0, 3, dtype=torch.long))
    assert torch.equal(clean, empty)
    assert torch.equal(torch.autograd.grad(clean, logits)[0], torch.autograd.grad(empty, logits)[0])
    candidates = torch.tensor([[0, 1, 1]])
    combined, components = block_loss(model, batch, "cpu", repetition_candidates=candidates,
                                     return_components=True)
    torch.testing.assert_close(combined, clean + 0.1 * repetition.loss_by_window(logits, masked, candidates).mean())
    assert not components["mask_loss"].requires_grad and not components["repetition_loss"].requires_grad


def test_unlikelihood_scratch_entry_and_clean_evaluation(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok_dir, cache, output = (tmp_path / name for name in ("tokenizer", "cache", "model.pt"))
    vocab = {"<unk>": 0, "<eos>": 1, **{str(i): i + 2 for i in range(300)}}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    tokenizer.save_pretrained(tok_dir)
    cfg = pretrain.config_800m()
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 303, 302, 1024
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 8, 1, 1, 8, 16
    cfg.tokenizer_path = str(tok_dir)
    train_docs, total_docs = 24, 280
    block = "0 1 2 0 1 3 0 1 2 0 1 3 4 5 6 7 "
    current = "0 1 8 0 1 9 0 1 8 0 1 9 4 5 6 7 "
    raw = tmp_path / "docs.jsonl"
    raw.write_text("".join(json.dumps({"text": block + current + block + current + str(i)}) + "\n"
                           for i in range(total_docs)))
    manifest = pretrain.prepare(raw, cache, pretrain.MiniDLLMData(cfg), total_docs, train_docs, 256,
                                recipe=pretrain.BLOCK_CAUSAL_RECIPE)
    monkeypatch.setattr(pretrain, "config_800m", lambda device: cfg)
    monkeypatch.setattr(pretrain, "TRAIN_ROWS", train_docs)
    monkeypatch.setattr(pretrain, "TOTAL_ROWS", total_docs)
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.setenv(key, str(int(key == "WORLD_SIZE")))
    init = torch.distributed.init_process_group
    monkeypatch.setattr(pretrain.dist, "init_process_group",
                        lambda backend: init(backend, init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1))
    evaluated, training_counts = [], []

    def observe(model, batch, device, **options):
        if model.training:
            training_counts.append(len(options["repetition_candidates"]))
        else:
            assert options == {}
            evaluated.append(len(batch[0]))
        return block_loss(model, batch, device, **options)

    monkeypatch.setattr(pretrain, "block_loss", observe)
    pretrain.main(["--mode", "train", "--recipe", pretrain.BLOCK_CAUSAL_RECIPE,
                   "--objective", repetition.OBJECTIVE, "--backend", "gloo", "--cache", str(cache),
                   "--tokenizer_path", str(tok_dir), "--out", str(output), "--batch_size", "24",
                   "--global_batch_size", "24", "--warmup_steps", "0",
                   "--expected_data_sha256", manifest["raw_sha256"],
                   "--expected_tokenizer_sha256", manifest["tokenizer_sha256"]])
    saved = torch.load(str(output) + ".epoch1", weights_only=False)
    assert saved["step"] == 2 and sum(evaluated) == 512
    assert saved["schedule"]["objective"] == repetition.OBJECTIVE
    assert saved["schedule"]["repetition"]["special_ids"] == [0, 1, 302]
    assert saved["repetition_counts"]["windows"] == 48
    assert sum(training_counts) == saved["repetition_counts"]["candidate_tokens"] > 0
