import math
from collections import Counter

import numpy as np
import pytest
import torch

from minidllm import sft as trainer
from minidllm.sft_data import SFTBlocks, check_cache
from sft_resume_worker import assert_same
from test_sft_data import dialogue, make_cache
from test_sft_resume import valid_resume
from test_sft_trainer import initial_checkpoint, tiny_cfg


def test_legacy_mask_positions_remain_exact(tmp_path):
    cache, manifest, *_ = make_cache(tmp_path, [dialogue("a" * 16)], block_size=16,
                                     eval_fraction=1e-30)
    default = SFTBlocks(cache, "train", manifest, tail_mode="fixed_visible", block_causal=True)
    explicit = SFTBlocks(cache, "train", manifest, tail_mode="fixed_visible", block_causal=True,
                         mask_sampling="full_partial_50pct")
    # Captured from the pre-option implementation, including its RNG call order.
    expected = [[0, 1, 3, 6, 7, 8, 10, 13, 14], list(range(16)),
                [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14],
                [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 14, 15],
                [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15]]
    prefix = int(default.index[0]["prefix"])
    for epoch, positions in enumerate(expected):
        default.epoch = explicit.epoch = epoch
        sample = default[0]
        assert sample[2][0, prefix:].nonzero().flatten().tolist() == positions
        assert sample[3].item() == len(positions) / 16
        for index in range(len(default)):
            assert_same(default[index], explicit[index])


@pytest.mark.parametrize("size", [1, 5, 16])
def test_uniform_count_covers_true_block_size_without_supervising_padding(tmp_path, size):
    # The second block has exactly `size` true tokens including its terminating EOS.
    cache, manifest, *_ = make_cache(tmp_path, [dialogue("a" * (15 + size))], block_size=16,
                                     eval_fraction=1e-30)
    data = SFTBlocks(cache, "train", manifest, tail_mode="fixed_visible", block_causal=True,
                     mask_sampling="uniform_count")
    row = len(data) - 1
    prefix = int(data.index[row]["prefix"])
    counts = np.zeros(size, dtype=int)
    exposures = np.zeros(size, dtype=int)
    for epoch in range(4096):
        data.epoch = epoch
        masked, targets, pred, time, n, blocks = data[row]
        k = int(pred.sum())
        counts[k - 1] += 1
        exposures += pred[0, prefix:prefix + size].numpy()
        assert 1 <= k <= size
        assert time.item() == pytest.approx(k / size)
        assert n == prefix + 16 and (blocks[prefix:] == blocks[prefix]).all()
        assert targets[0, prefix + size - 1] == 2
        assert not pred[0, :prefix].any() and not pred[0, prefix + size:].any()
        assert (masked[0, prefix + size:] == 255).all()
    expected = 4096 / size
    assert np.max(np.abs(counts - expected)) < 6 * math.sqrt(expected)
    expected_exposures = 4096 * (size + 1) / (2 * size)
    assert np.max(np.abs(exposures - expected_exposures)) < 6 * math.sqrt(4096)


def test_uniform_sampling_is_reproducible_and_leaves_fixed_eval_and_cache_unchanged(tmp_path):
    rows = [dialogue("a" * (i % 24 + 1), str(i)) for i in range(40)]
    cache, manifest, *_ = make_cache(tmp_path, rows, block_size=16)
    files_before = {p.name: trainer.file_sha(p) for p in cache.iterdir()}
    train = SFTBlocks(cache, "train", manifest, mask_sampling="uniform_count")
    baseline = SFTBlocks(cache, "eval", manifest)
    evaluation = SFTBlocks(cache, "eval", manifest, mask_sampling="uniform_count")
    assert evaluation.mask_sampling == "full_partial_50pct"
    train.epoch = 3
    expected = [train[i] for i in range(len(train))]
    train.epoch = 0
    assert any(not torch.equal(train[i][2], item[2]) for i, item in enumerate(expected))
    train.epoch = 3
    for i, item in enumerate(expected):
        assert_same(train[i], item)
    for epoch in (0, 1, 37):
        evaluation.epoch = epoch
        for i in range(len(baseline)):
            assert_same(evaluation[i], baseline[i])
    assert check_cache(cache) == manifest
    assert {p.name: trainer.file_sha(p) for p in cache.iterdir()} == files_before
    with pytest.raises(ValueError, match="mask sampling"):
        SFTBlocks(cache, "train", manifest, mask_sampling="unknown")


def test_resume_mask_sampling_is_strict_with_legacy_defaults():
    saved, explicit = valid_resume()
    assert explicit["mask_sampling"] == explicit["eval_mask_sampling"] == "full_partial_50pct"
    legacy = {k: v for k, v in explicit.items() if k not in ("mask_sampling", "eval_mask_sampling")}
    uniform = dict(explicit, mask_sampling="uniform_count")
    for old, new in ((legacy, explicit), (explicit, legacy), (uniform, uniform)):
        trainer.validate_resume(dict(saved, resume_contract=old), new, 11)
    for old, new in ((legacy, uniform), (uniform, legacy), (explicit, uniform),
                     (uniform, dict(uniform, eval_mask_sampling="uniform_count"))):
        with pytest.raises(ValueError, match="mismatch"):
            trainer.validate_resume(dict(saved, resume_contract=old), new, 11)


@pytest.mark.parametrize("mode", ["prepare", "check"])
def test_uniform_mask_sampling_is_a_train_only_option(mode, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("cache access before rejecting train-only option")
    monkeypatch.setattr(trainer, "check_cache", unexpected)
    with pytest.raises(SystemExit):
        trainer.main(["--mode", mode, "--cache", "unused", "--mask_sampling", "uniform_count"])


def test_two_full_uniform_epochs_use_eligible_horizon_and_resume_exactly(tmp_path, monkeypatch):
    rows = ([dialogue("abc" * (i % 5 + 1), str(i)) for i in range(20)]
            + [dialogue("a", str(i) + "z" * 1008) for i in range(20)])
    cache, manifest, *_ = make_cache(tmp_path, rows, max_seq_len=1024, block_size=16)
    train = SFTBlocks(cache, "train", manifest, tail_mode="fixed_visible")
    per_epoch = math.ceil(len(train) / 5)
    assert per_epoch < math.ceil(manifest["stats"]["train_blocks"] / 5)
    assert len(SFTBlocks(cache, "eval", manifest, tail_mode="fixed_visible")) > 0
    cfg = tiny_cfg()
    cfg.max_seq_len, cfg.dropout = 1024, 0.1
    source = initial_checkpoint(cfg, manifest)
    source["epoch"] = 2
    source["model_state_dict"] = trainer.MiniDLLM(cfg).state_dict()
    init = tmp_path / "pretrain.epoch2"
    torch.save(source, init)
    init_sha = trainer.file_sha(init)
    monkeypatch.setattr(trainer, "config_800m", lambda device: cfg)
    seen = []
    getitem = SFTBlocks.__getitem__

    def observe(dataset, index):
        seen.append((dataset.split, dataset.epoch, index, dataset.mask_sampling))
        return getitem(dataset, index)

    monkeypatch.setattr(SFTBlocks, "__getitem__", observe)
    common = ["--mode", "train", "--cache", str(cache), "--init", str(init),
              "--max_seq_len", "1024", "--epochs", "2", "--batch_size", "2", "--global_batch_size", "5",
              "--lr", ".01", "--warmup_steps", "1", "--weight_decay", "0", "--grad_clip", "1",
              "--precision", "fp32", "--device", "cpu", "--seed", "17", "--attention_mode", "block_causal",
              "--tail_mode", "fixed_visible", "--mask_sampling", "uniform_count",
              "--save_every", "1", "--keep_last", str(2 * per_epoch)]
    with pytest.raises(SystemExit):
        trainer.main(common + ["--max_seq_len", "512", "--out", str(tmp_path / "bad-context")])
    trainer.main(common + ["--out", str(tmp_path / "continuous")])
    final = torch.load(tmp_path / "continuous", weights_only=True)
    contract = final["resume_contract"]
    assert final["epoch"] == 2 and final["sample_cursor"] == 0
    assert final["step"] == contract["total_steps"] == 2 * per_epoch
    assert final["config"]["max_seq_len"] == 1024
    assert final["initialization"] == "weights_only_fresh_optimizer"
    assert final["init_sha256"] == init_sha == trainer.file_sha(init)
    assert final["manifest"] == manifest and final["cache_fingerprint"] == manifest["fingerprint"]
    assert contract["mask_sampling"] == final["sft_settings"]["mask_sampling"] == "uniform_count"
    assert contract["eval_mask_sampling"] == final["sft_settings"]["eval_mask_sampling"] == "full_partial_50pct"
    assert all(group["lr"] == pytest.approx(.001) for group in final["optimizer_state_dict"]["param_groups"])
    for epoch in range(2):
        actual = Counter(i for split, ep, i, mode in seen if split == "train" and ep == epoch)
        assert actual == Counter(range(len(train)))
    assert {mode for split, _, _, mode in seen if split == "train"} == {"uniform_count"}
    assert {mode for split, _, _, mode in seen if split == "eval"} == {"full_partial_50pct"}
    assert (tmp_path / "continuous.epoch1").exists() and (tmp_path / "continuous.epoch2").exists()
    trainer.main(common + ["--out", str(tmp_path / "resumed"),
                           "--resume", str(tmp_path / "continuous.step1")])
    resumed = torch.load(tmp_path / "resumed", weights_only=True)
    for key in ("model_state_dict", "optimizer_state_dict", "rng_states", "step", "epoch",
                "sample_cursor", "eval_loss", "resume_contract"):
        assert_same(final[key], resumed[key])
