"""MindLM MMIDIDX v1 fixtures with the real Qwen3 token range; no dataset downloads."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from minidllm import config, packed_data as v4_data, fineweb as v4_fineweb
from minidllm.pretrain_data import INDEX_DTYPE, file_sha, tokenizer_sha


EOT = config.QWEN3_EOT_ID
MASK = config.QWEN3_VOCAB_SIZE


def _source(root, monkeypatch, train, heldout):
    root = Path(root)
    source = root / "fineweb"
    tokenizer = root / "tokenizer"
    source.mkdir(parents=True)
    tokenizer.mkdir()
    (tokenizer / "fixture").write_bytes(b"mini")
    monkeypatch.setattr(config, "QWEN3_TOKENIZER_SHA256", tokenizer_sha(tokenizer))
    monkeypatch.setattr(config, "QWEN3_INDEXED_SHA256", v4_fineweb._indexed_tokenizer_sha(tokenizer))
    metadata = dict(format="mindlm_indexed_pretrain_v1", dtype="int32", sequence_length=4096,
                    tokens_per_sequence=4097, tokenizer_vocab_size=MASK, boundary_token="<|endoftext|>",
                    boundary_token_id=EOT, tokenizer_sha256=config.QWEN3_INDEXED_SHA256,
                    source_sha256="a" * 64, rows_read=len(train) + len(heldout), empty_text_rows=0,
                    seed=1337, heldout_ppm=5000, prefix_chars=30, splits={})
    for split, docs in [("train", train), ("heldout", heldout)]:
        n = len(docs)
        prefix = source / f"fineweb100bt_{split}"
        data = np.concatenate(docs).astype("<i4")
        lengths = np.asarray(list(map(len, docs)), dtype="<i4")
        pointers = (lengths.cumsum(dtype="<i8") - lengths) * 4
        header = b"MMIDIDX\x00\x00" + struct.pack("<QBQQ", 1, 4, n, n + 1)
        prefix.with_suffix(".idx").write_bytes(header + lengths.tobytes() + pointers.tobytes()
                                                + np.arange(n + 1, dtype="<i8").tobytes())
        data.tofile(prefix.with_suffix(".bin"))
        metadata["splits"][split] = dict(documents=n, tokens=len(data), bin_bytes=data.nbytes,
                                         bin_sha256=hashlib.sha256(data).hexdigest())
    (source / "fineweb100bt_meta.json").write_text(json.dumps(metadata))
    return dict(index_dir=source, tokenizer_path=tokenizer, eval_rows=len(heldout))


def _dataset(args, **overrides):
    kwargs = dict(args, seed=1337, world_size=1, global_batch_size=1, max_updates=1)
    return v4_fineweb.IndexedDataset(**{**kwargs, **overrides})


def test_global_drop_shard_overlap_specials_and_random_access(tmp_path, monkeypatch):
    # Natural order for seed 1337 on seven documents, dropping the last before interleaving.
    order = np.array([2, 0, 4, 6, 1, 5, 3], dtype="<u8")
    train = [[70000 + i] * size + [EOT] for i, size in enumerate((2047, 3400, 31, 9, 999, 4096, 11))]
    train[2][8], train[4][25], train[0][14] = EOT, 151667, 151668
    args = _source(tmp_path, monkeypatch, train, [[80000] * 7 + [EOT]])
    ds = _dataset(args, world_size=2, global_batch_size=2, max_updates=2)
    m = ds.manifest
    assert m["token_dtype"] == "<i4" and m["mask_id"] == MASK and m["eos_id"] == EOT
    assert m["selection"] == dict(seed=1337, epoch=0, world_size=2, global_batch_size=2, max_updates=2,
                                  permutation_sha256=hashlib.sha256(order).hexdigest())
    assert ds.permutation_sha256 == m["selection"]["permutation_sha256"]
    assert not m["source_bins_verified"] and not ds.tokens.flags.writeable
    assert len(ds) == m["stats"]["packed_rows"] == 4
    assert (m["stats"]["train_tokens"], m["stats"]["train_blocks"]) == (8192, 512)
    assert (m["stats"]["train"], m["stats"]["touched"], m["stats"]["dropped_tail"]) == (4, 6, 1)
    assert [ds.completed_documents(i) for i in range(4)] == [2, 1, 0, 1]
    for rank in range(2):
        actual = []
        for row in range(rank, len(ds), 2):
            clean, docs, pred = ds[row]
            assert clean.dtype == docs.dtype == torch.long and pred.dtype == torch.bool
            assert clean.numel() == pred.numel() == 2048 and docs.numel() == 128 and not docs.any()
            assert pred.reshape(-1, 16).any(-1).all() and not pred.all()
            actual.extend(clean.tolist())
        assert actual == sum((train[i] for i in order[rank:6:2]), [])[:4096]
    assert not torch.equal(ds[0][2], ds[1][2])
    restored = _dataset(args, world_size=2, global_batch_size=2, max_updates=2)
    for row in (3, 0, 2, 1):
        assert all(torch.equal(x, y) for x, y in zip(ds[row], restored[row]))
    for row in (-1, len(ds)):
        with pytest.raises(IndexError):
            ds[row]
        with pytest.raises(IndexError):
            ds.completed_documents(row)


def test_lookahead_required_on_each_rank_and_not_counted(tmp_path, monkeypatch):
    args = _source(tmp_path, monkeypatch, [[88888] * 2048 + [EOT], [80000] * 2047 + [EOT]],
                   [[66666] * 41 + [EOT]])
    with pytest.raises(ValueError, match="lookahead"):
        _dataset(args, world_size=2, global_batch_size=2)
    args = _source(tmp_path / "exact", monkeypatch, [[88888] * 2048 + [EOT]], [[66666] * 41 + [EOT]])
    ds = _dataset(args)
    assert ds[0][0].tolist() == [88888] * 2048
    assert ds.completed_documents(0) == ds.manifest["stats"]["train"] == 0
    assert ds.manifest["stats"]["touched"] == 1


def test_holdout_rechecks_meta_index_and_actual_prefix_without_train_files(tmp_path, monkeypatch):
    heldout = [[75100, EOT, 151667, 70000, EOT], [70010] * 1023 + [EOT], [70020] * 1120 + [EOT],
               [70030] * 12 + [EOT]]
    args = _source(tmp_path, monkeypatch, [[70000] * 3000 + [EOT]], heldout)
    m = _dataset(args, eval_rows=3).manifest
    folder = args["index_dir"]
    for suffix in ("idx", "bin"):
        (folder / f"fineweb100bt_train.{suffix}").unlink()
    index, flat = v4_fineweb.read_holdout(folder, m)
    assert index.dtype == INDEX_DTYPE and index["length"].tolist() == [5, 1024, 1024]
    assert index["offset"].tolist() == [0, 5, 1029]
    assert flat.dtype == np.dtype("<i4") and flat.tolist() == heldout[0] + heldout[1] + heldout[2][:1024]
    assert len(flat) == m["stats"]["holdout_tokens"] and hashlib.sha256(flat).hexdigest() == m["holdout_sha256"]
    for name in ("meta.json", "heldout.idx", "heldout.bin"):
        path = folder / ("fineweb100bt_" + name)
        original = path.read_bytes()
        path.write_bytes(original + b" " if name == "meta.json" else bytes([original[0] ^ 1]) + original[1:])
        with pytest.raises(ValueError):
            v4_fineweb.read_holdout(folder, m)
        path.write_bytes(original)


def test_read_only_cli_default_holdout(tmp_path, monkeypatch, capsys):
    args = _source(tmp_path, monkeypatch, [[151642] * 2050 + [EOT]], [[80000] * 5 + [EOT]] * 1025)
    before = {p: file_sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    cli = ["--index_dir", str(args["index_dir"]), "--tokenizer_path", str(args["tokenizer_path"]),
           "--max_updates", "1", "--world_size", "1", "--global_batch_size", "1"]
    v4_fineweb.main(cli)
    plan = json.loads(capsys.readouterr().out)
    args.pop("eval_rows")
    assert plan == _dataset(args).manifest and plan["eval_rows"] == 1024
    assert before == {p: file_sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        v4_fineweb.main(cli + ["--cache", str(tmp_path / "cache")])
    with pytest.raises(SystemExit):
        v4_fineweb.main(cli + ["--token_budget", "10000000000"])


@pytest.mark.parametrize("bad", ["magic", "length", "offset", "document", "trailing", "bin_size", "bin_hash",
                                 "tokenizer_hash", "tokenizer_dir", "meta_format", "rows", "heldout_token"])
def test_bad_index_or_source_rejected(tmp_path, monkeypatch, bad):
    held = [70000] * 8 + [EOT]
    if bad == "heldout_token":
        held[2] = MASK
    args = _source(tmp_path, monkeypatch, [[90000] * 2050 + [EOT], [80000] * 9 + [EOT]], [held])
    folder = args["index_dir"]
    idx = folder / "fineweb100bt_train.idx"
    binfile = idx.with_suffix(".bin")
    meta = folder / "fineweb100bt_meta.json"
    m = json.loads(meta.read_text())
    if bad in ("magic", "length", "offset", "document"):
        data = bytearray(idx.read_bytes())
        data[{"magic": 0, "length": 34, "offset": 50, "document": 58}[bad]] ^= 1
        idx.write_bytes(data)
    elif bad == "trailing":
        idx.write_bytes(idx.read_bytes() + b"!")
    elif bad == "bin_size":
        binfile.write_bytes(binfile.read_bytes()[:-1])
    elif bad == "bin_hash":
        m["splits"]["train"]["bin_sha256"] = "broken"
    elif bad == "tokenizer_hash":
        m["tokenizer_sha256"] = "b" * 64
    elif bad == "tokenizer_dir":
        (args["tokenizer_path"] / "fixture").write_bytes(b"changed")
    elif bad == "meta_format":
        m["dtype"] = "uint16"
    elif bad == "rows":
        m["rows_read"] += 1
    meta.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        _dataset(args)


@pytest.mark.parametrize(("offset", "token"), [(3, -1), (205, MASK), (-1, 10), (-2, EOT)])
def test_range_and_bad_terminal_rejected_at_access(tmp_path, monkeypatch, offset, token):
    doc = [80000] * 2048 + [EOT]
    doc[offset] = token
    args = _source(tmp_path, monkeypatch, [doc], [[80000] * 25 + [EOT]])
    ds = _dataset(args)
    with pytest.raises(ValueError, match="terminal EOT|outside Qwen3"):
        ds[0]


def test_invalid_stream_and_mixed_protocol(tmp_path, monkeypatch):
    args = _source(tmp_path, monkeypatch, [[151642] * 2500 + [EOT]], [[80000] * 5 + [EOT]])
    for kw in ({"seed": True}, {"world_size": 2}, {"global_batch_size": 0}, {"eval_rows": 2},
               {"max_updates": 0}, {"world_size": 2, "global_batch_size": 2}):
        with pytest.raises(ValueError):
            _dataset(args, **kw)
    m = _dataset(args).manifest
    for key, value in (("source_format", "other"), ("token_dtype", "<u2"), ("mask_id", 65535),
                       ("eos_id", 151645), ("selection", None), ("indexed_tokenizer_sha256", "x" * 64),
                       ("source_meta_sha256", None), ("tokenizer_sha256", "y" * 64),
                       ("source_bins_verified", True), ("selection", dict(m["selection"], epoch=False))):
        with pytest.raises(ValueError):
            v4_data.validate_protocol({**m, key: value})
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="directly"):
        v4_data.validate_cache(tmp_path)
    with pytest.raises(ValueError, match="IndexedDataset"):
        v4_data.PackedDataset(tmp_path)
