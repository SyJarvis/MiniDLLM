import json

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from minidllm import pretrain, visible_recovery
from minidllm.blocks import block_loss, build_block_sample, collate_blocks


def test_corruption_matches_frozen_640_step_recipe():
    # Includes recent donors, fallback to later visible tokens, no differing donor, and a fully masked block.
    rows = []
    for tokens, prefix, masked in (
        (torch.arange(32), 16, [0, 4, 7]), (torch.tensor([2, 1] + [9] * 28 + [10, 11]), 16, [0, 2]),
        (torch.arange(16), 0, range(16)), (torch.full((16,), 9), 0, [3]),
    ):
        row = build_block_sample(tokens, prefix, 16, masked, 63, allow_empty_prefix=True)
        rows.append((*row, torch.arange(row[4]) // 16))
    batch = collate_blocks(rows, 63)
    special = {0, 1, 2, 20, 24, 27, 63}
    indices = [43, 5, 633, 654]
    changed, wrong, counts = visible_recovery.corrupt_batch(batch, indices, special)
    assert [(row, pos, changed[0][row, pos].item()) for row, pos in wrong.nonzero().tolist()] == [
        (0, 21, 6), (0, 22, 4), (1, 22, 10), (1, 26, 10), (1, 29, 11)]
    assert not (wrong & batch[2]).any()
    assert torch.equal(changed[0] != batch[0], wrong)
    assert all(a is b for a, b in zip(changed[1:], batch[1:]))
    assert counts == dict(windows=4, active_ordinary_visible=40, replaced_positions=5, touched_windows=2)
    for row, idx in enumerate(indices):
        single = tuple(v[row:row + 1] for v in batch)
        subset, _, _ = visible_recovery.corrupt_batch(single, [idx], special)
        assert torch.equal(subset[0], changed[0][row:row + 1])


def test_weighted_loss_and_gradients_normalize_each_window_separately():
    torch.manual_seed(7)
    logits = torch.randn(3, 5, 6, requires_grad=True)
    targets = torch.randint(0, 6, (3, 5))
    masked = torch.tensor([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    wrong = torch.tensor([[0, 1, 0, 1, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    batch = (targets, targets, masked, torch.ones(3), torch.ones_like(masked), torch.zeros_like(targets))
    model = lambda *args, **kwargs: logits
    loss = block_loss(model, batch, "cpu", wrong_positions=wrong)
    per_row = []
    for i in range(3):
        term = F.cross_entropy(logits[i, masked[i]], targets[i, masked[i]])
        if wrong[i].any():
            term = term + 0.1 * F.cross_entropy(logits[i, wrong[i]], targets[i, wrong[i]])
        per_row.append(term)
    reference = torch.stack(per_row).mean()
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.autograd.grad(reference, logits)[0])
    clean = block_loss(model, batch, "cpu")
    empty = block_loss(model, batch, "cpu", wrong_positions=torch.zeros_like(wrong))
    assert torch.equal(empty, clean)
    assert torch.equal(torch.autograd.grad(empty, logits)[0], torch.autograd.grad(clean, logits)[0])


def test_weighted_scratch_epoch_and_clean_evaluation(tmp_path, monkeypatch):
    tok_dir, cache, output = (tmp_path / name for name in ("tokenizer", "cache", "model.pt"))
    vocab = {"<unk>": 0, "<eos>": 1, **{str(i): i + 2 for i in range(16)}}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>")
    tokenizer.save_pretrained(tok_dir)
    cfg = pretrain.config_800m()
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 19, 18, 1024
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 8, 1, 1, 8, 16
    cfg.tokenizer_path = str(tok_dir)
    train_docs, total_docs = 24, 280
    raw = tmp_path / "docs.jsonl"
    raw.write_text("".join(json.dumps({"text": "0 1 2 3 4 5 6 7 8 9 10 11 " + str(i)}) + "\n"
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
    evaluated = []
    def observe(model, batch, device, **options):
        if not model.training:
            assert options == {}
            assert torch.equal(batch[0][~batch[2]], batch[1][~batch[2]])
            evaluated.append(len(batch[0]))
        return block_loss(model, batch, device, **options)
    monkeypatch.setattr(pretrain, "block_loss", observe)
    pretrain.main(["--mode", "train", "--recipe", pretrain.BLOCK_CAUSAL_RECIPE,
                   "--objective", visible_recovery.OBJECTIVE, "--backend", "gloo", "--cache", str(cache),
                   "--tokenizer_path", str(tok_dir), "--out", str(output), "--batch_size", "24",
                   "--global_batch_size", "24", "--warmup_steps", "0",
                   "--expected_data_sha256", manifest["raw_sha256"],
                   "--expected_tokenizer_sha256", manifest["tokenizer_sha256"]])
    saved = torch.load(str(output) + ".epoch1", weights_only=False)
    assert saved["config"]["use_qk_norm"] is True
    assert saved["config"]["partial_rotary_factor"] == 0.5
    assert saved["config"]["tie_word_embeddings"] is False
    assert saved["step"] == 2 and sum(evaluated) == 512
    assert saved["schedule"]["visible_recovery"]["special_ids"] == [0, 1, 18]
    assert saved["schedule"]["objective"] == "visible_recovery_0p1"
    counts = saved["visible_recovery_counts"]
    assert counts["windows"] == 48
    assert 0 < counts["touched_windows"] <= counts["replaced_positions"] <= counts["active_ordinary_visible"]
