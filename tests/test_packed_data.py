"""Physical V4 cache and deterministic global packed-row contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from minidllm import packed_data as v4
from minidllm.pretrain_data import (BLOCK_CAUSAL_RECIPE, CACHE_FILES, INDEX_DTYPE, file_sha, prepare,
                                   tokenizer_sha)


def text(ids):
    return " ".join(map(str, ids))


def source(root, train, holdout):
    tokenizer = root / "tokenizer"
    tokenizer.mkdir()
    cfg = SimpleNamespace(tokenizer_path=tokenizer, max_seq_len=1024, mask_token_id=31, vocab_size=32)
    data = SimpleNamespace(config=cfg, tokenizer=SimpleNamespace(eos_token_id=2),
                           encode=lambda value, max_len: list(map(int, value.split()))[:max_len])
    raw = root / "data.jsonl"
    raw.write_text("".join(json.dumps({"text": row}) + "\n" for row in train + holdout))
    return raw, data, dict(train_rows=len(train), total_rows=len(train) + len(holdout), eval_rows=1)


def make_cache(root, docs):
    raw, data, options = source(root, list(map(text, docs)), ["28 28 28 28"])
    cache = root / "cache"
    v4.prepare_v4(raw, cache, data, **options)
    return cache


def test_v4_retains_full_training_bodies_and_binary_v3_holdout(tmp_path):
    train = ["3 " * 2054 + "9", "4 5 6 7 2", "8 " * 1024, "4 5 6 7 2",
             "4 5 2 7", "4 5 31 7", "4 5 6", "10 11 12 13", None]
    holdout = ["10 11 12 13", "5 6 7 8", "5 6 7 8", "12 " * 1024 + "2 8", "13 " * 1023 + "2",
               "14 " * 1026, "18 19 20 21"]
    raw, data, options = source(tmp_path, train, holdout)
    options["eval_rows"] = 4
    prior, cache = tmp_path / "old", tmp_path / "new"
    v3 = prepare(raw, prior, data, recipe=BLOCK_CAUSAL_RECIPE, **options)
    actual = v4.prepare_v4(raw, cache, data, **options)
    assert actual == v4.validate_cache(cache)
    assert actual["text_sha256"] == v3["text_sha256"]
    for name in ("holdout.tokens", "holdout.index"):
        assert (cache / name).read_bytes() == (prior / name).read_bytes()
    assert set(actual["file_sha256"]) == set(CACHE_FILES)
    assert actual["stats"]["holdout"] == 5
    for key in ("train", "short", "invalid", "train_duplicates", "holdout_duplicates",
                "holdout_train_duplicates", "embedded_special"):
        assert actual["stats"][key] == v3["stats"][key]
    assert np.fromfile(cache / "train.index", dtype=INDEX_DTYPE)["length"].tolist() == [2056, 5, 1025, 5]
    assert np.fromfile(cache / "train.tokens", dtype="<u2").tolist() == (
        [3] * 2054 + [9, 2, 4, 5, 6, 7, 2] + [8] * 1024 + [2, 10, 11, 12, 13, 2])
    with pytest.raises(FileExistsError):
        v4.prepare_v4(raw, prior, data, **options)
    with pytest.raises(ValueError, match="packed_2048_v4"):
        v4.validate_cache(prior)


def test_late_delimiters_cannot_leak_into_validation(tmp_path):
    bad = ["3 " * 1024 + "2 5", "4 " * 1024 + "31"]
    raw, data, options = source(tmp_path, bad + ["6 6 6 6"], bad + ["7 7 7 7"])
    fresh = v4.prepare_v4(raw, tmp_path / "new", data, **options)
    prior = prepare(raw, tmp_path / "old", data, recipe=BLOCK_CAUSAL_RECIPE, **options)
    assert fresh["stats"]["train_late_special"] == fresh["stats"]["holdout_train_duplicates"] == 2
    assert fresh["stats"]["train"] == 1
    assert fresh["file_sha256"]["holdout.tokens"] == prior["file_sha256"]["holdout.tokens"]


def test_fast_batch_cli_and_atomic_rejections(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    raw, data, options = source(tmp_path, ["3 4 5 6", "8 " * 4096 + "9"], ["5 6 7 8"])
    tok = data.config.tokenizer_path
    backend = Tokenizer(models.WordLevel(vocab={str(i): i for i in range(6400)}, unk_token="0"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="2", unk_token="0").save_pretrained(tok)
    cache = tmp_path / "v4"
    for kwargs in ({"expected_tokenizer_sha256": "bad"}, {"expected_data_sha256": "bad"},
                   {"total_rows": 4}, {"train_rows": 1, "eval_rows": 0}):
        with pytest.raises(ValueError):
            v4.prepare_v4(raw, cache, data, **(options | kwargs))
        assert not cache.exists() and not list(tmp_path.glob(".v4.*"))
    v4.main(["--data_path", str(raw), "--cache", str(cache), "--tokenizer_path", str(tok),
             "--expected_data_sha256", file_sha(raw), "--expected_tokenizer_sha256", tokenizer_sha(tok),
             "--total_rows", "3", "--train_rows", "2", "--eval_rows", "1"])
    manifest = v4.validate_cache(cache)
    assert manifest["version"] == 4 and manifest["pretrain_recipe"] == "packed_2048_v4"
    assert manifest["stats"]["train_tokens"] == 4103
    assert np.fromfile(cache / "train.tokens", dtype="<u2").tolist() == [3, 4, 5, 6, 2] + [8] * 4096 + [9, 2]


@pytest.mark.parametrize("bad", ["hash", "index", "token", "mask", "extra_eos", "last_eos", "blocks", "holdout"])
def test_cache_validation_checks_semantics_even_with_fresh_hashes(tmp_path, bad):
    cache = make_cache(tmp_path, [[3] * 8, [4] * 32])
    m = v4.validate_cache(cache)
    if bad == "index":
        index = np.memmap(cache / "train.index", mode="r+", dtype=INDEX_DTYPE)
        index["offset"][1] += 1
        index.flush()
    elif bad == "blocks":
        m["stats"]["train_blocks"] += 1
    else:
        path = cache / ("holdout.tokens" if bad == "holdout" else "train.tokens")
        ids = np.memmap(path, mode="r+", dtype="<u2")
        ids[-1 if bad in ("last_eos", "holdout") else 0] = {"mask": 31, "token": 32, "extra_eos": 2}.get(bad, 9)
        ids.flush()
    if bad != "hash":
        m["file_sha256"] = {name: file_sha(cache / name) for name in CACHE_FILES}
    (cache / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        v4.validate_cache(cache)


def test_cache_requires_source_identity_and_consistent_counters(tmp_path):
    cache = make_cache(tmp_path, [[3] * 8, [4] * 32])
    m = v4.validate_cache(cache)
    for change in (dict(raw_sha256=""), dict(tokenizer_sha256="g" * 64), dict(text_sha256={}),
                   dict(file_sha256={}), dict(stats={}),
                   dict(stats=m["stats"] | {"invalid": -1, "short": 1})):
        (cache / "manifest.json").write_text(json.dumps(m | change))
        with pytest.raises(ValueError):
            v4.validate_cache(cache)


@pytest.mark.parametrize("seq_len", [32, 2048])
def test_global_permutation_and_exact_packing_without_tail_loss(tmp_path, seq_len):
    docs = [[i + 3] * (n - 1) + [i + 14] for i, n in enumerate((17, 16, 4128, 6, 4, 32, 19))]
    cache = make_cache(tmp_path, docs)
    ds = v4.PackedDataset(cache, seq_len=seq_len)
    # MindLM pipeline.sampling.generate_epoch_permutation(arange(7), 1337, 0), no .npy header.
    order = [2, 0, 4, 6, 1, 5, 3]
    assert ds.permutation.tolist() == order
    assert ds.permutation_sha256 == "1d51b663af68aa83d2992d57ec5251364f704b3c8091ba41ca49cf8ce224825f"
    assert v4.PackedDataset(cache, epoch=1).permutation.tolist() == [3, 2, 1, 0, 5, 6, 4]
    assert v4.PackedDataset(cache, seed=713).permutation.tolist() == [5, 4, 0, 2, 1, 6, 3]
    expected = []
    for i in order:
        ids = docs[i] + [2]
        for start in range(0, len(ids), 16):
            expected.append((i, (ids[start:start + 16] + [31] * 16)[:16]))
    assert len(expected) == ds.manifest["stats"]["train_blocks"]
    assert len(ds) == (len(expected) * 16 + seq_len - 1) // seq_len
    other = v4.PackedDataset(cache, seq_len=seq_len)
    count = 0
    for row in reversed(range(len(ds))):
        x, ids, pred = ds[row]
        for got, again in zip((x, ids, pred), other[row]):
            assert torch.equal(got, again) and got.device.type == "cpu"
        assert x.dtype == ids.dtype == torch.long and pred.dtype == torch.bool
        assert x.shape == pred.shape == (seq_len,) and ids.shape == (seq_len // 16,)
        count += int(x.ne(31).sum())
        assert not (pred & x.eq(31)).any()
        assert torch.equal(pred.view(-1, 16).any(1), ids.ne(-1))
        for b, (doc, tokens) in enumerate(zip(ids.tolist(), x.view(-1, 16).tolist())):
            pos = row * (seq_len // 16) + b
            assert (doc, tokens) == (expected[pos] if pos < len(expected) else (-1, [31] * 16))
    assert count == ds.manifest["stats"]["train_tokens"] == sum(len(d) + 1 for d in docs)
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_mask_distribution_is_row_deterministic_and_uniform_on_partial_counts(tmp_path):
    cache = make_cache(tmp_path, [[6] * (8192 * 16 - 1)])
    first, other = v4.PackedDataset(cache), v4.PackedDataset(cache, epoch=1)
    assert not torch.equal(first[0][2], other[0][2])
    pred = torch.stack([first[i][2] for i in range(len(first))]).reshape(-1, 16)
    histogram = torch.bincount(pred.sum(1), minlength=17)
    assert histogram[0] == 0 and 0.47 < histogram[16] / len(pred) < 0.53
    assert torch.all((histogram[1:16] > 200) & (histogram[1:16] < 350))
    assert torch.all((pred.float().mean(0) - 0.75).abs() < 0.03)
