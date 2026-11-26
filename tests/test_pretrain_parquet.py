import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from minidllm.pretrain_data import BLOCK_CAUSAL_RECIPE, CachedBlocks
from minidllm.pretrain_parquet import convert
from minidllm.pretrain_parquet_cache import prepare_parquet


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("parquet_tokenizer")
    vocab = {f"w{i}": i for i in range(65536)}
    vocab.update({"high": 65536, "<eos>": 65537, "<mask>": 65538})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="w0"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", mask_token="<mask>", unk_token="w0")
    tokenizer.save_pretrained(path)
    return path


def test_conversion_and_pretraining_cache(tmp_path, tokenizer_dir):
    short_doc = "high w1 w2 w3"
    train = [
        short_doc, " ".join(["high"] * 1023), " ".join(["high"] * 1024),
        " ".join(["high"] * 1025), short_doc, "w1 <eos> w2 w3 w4", "w1 w2 w3",
        "high w4 w5 w6 <eos>", "w1 <mask> w2 w3 w4",
    ]
    holdout = [short_doc, "high w7 w8 w9", "high w7 w8 w9", "high w1   w2 w3"]
    source, target = tmp_path / "source.jsonl", tmp_path / "corpus.parquet"
    source.write_text("".join(json.dumps({"text": s}) + "\n" for s in train + holdout))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    limits = dict(train_rows=len(train), total_rows=len(train + holdout))
    convert(source, target, tokenizer_dir, batch_size=2, expected_data_sha256=digest, **limits)

    parquet = pq.ParquetFile(target)
    assert parquet.schema_arrow.field("input_ids").type == pa.list_(pa.uint32())
    rows = parquet.read().to_pylist()
    assert [(row["source_row"], row["split"]) for row in rows] == [
        (0, "train"), (1, "train"), (2, "train"), (3, "train"), (7, "train"),
        (10, "holdout"), (12, "holdout")]
    assert [len(row["input_ids"]) for row in rows] == [4, 1023, 1024, 1025, 4, 4, 4]
    assert rows[0]["input_ids"] == rows[-1]["input_ids"] == [65536, 1, 2, 3]
    assert rows[4]["input_ids"] == [65536, 4, 5, 6]

    metadata = json.loads(parquet.metadata.metadata[b"minidllm"])
    assert metadata["raw_sha256"] == digest
    for split, expected in (("train", (5, 3080, 1)), ("holdout", (2, 8, 0)), ("total", (7, 3088, 1))):
        stats = metadata["stats"][split]
        assert (stats["documents"], stats["tokens"], stats["over_1024"]) == expected

    cache = tmp_path / "cache"
    opts = dict(expected_data_sha256=digest, expected_tokenizer_sha256=metadata["tokenizer_sha256"],
                eval_rows=1, **limits)
    manifest = prepare_parquet(target, cache, **opts)
    assert manifest["token_dtype"] == "<u4"
    assert (manifest["vocab_size"], manifest["eos_id"], manifest["mask_id"]) == (65539, 65537, 65538)
    assert prepare_parquet(target, cache, **opts) == manifest
    for split, lengths in (("train", [5, 1024, 1024, 1024, 5]), ("holdout", [5])):
        blocks = CachedBlocks(cache, split, 16, 65538, recipe=BLOCK_CAUSAL_RECIPE)
        assert blocks.index["length"].tolist() == lengths
        assert blocks.tokens.dtype.str == "<u4"
        if split == "train":
            assert blocks.tokens.tolist() == [65536, 1, 2, 3, 65537] + [65536] * 1023 + [65537] + [
                65536] * 2048 + [65536, 4, 5, 6, 65537]
        inputs, targets, pred, t, length, _ = blocks[0]
        assert length == 16 and t.item() == 1.0
        assert pred.sum().item() == 5 and (inputs[pred] == 65538).all()
        assert targets[0, 0].item() == 65536 and targets[0, 4].item() == 65537

    with pytest.raises(ValueError, match="tokenizer_sha256"):
        prepare_parquet(target, cache, **{**opts, "expected_tokenizer_sha256": "0" * 64})
    with (cache / "train.tokens").open("r+b") as tokens:
        tokens.write(bytes(4))
    with pytest.raises(FileExistsError):
        prepare_parquet(target, cache, **opts)

    # A fresh conversion with the wrong source fingerprint must never publish output.
    wrong_target = tmp_path / "wrong.parquet"
    with pytest.raises(ValueError):
        convert(source, wrong_target, tokenizer_dir, batch_size=2, expected_data_sha256="0" * 64, **limits)
    assert not wrong_target.exists()
    with pytest.raises(FileExistsError):
        convert(source, target, tokenizer_dir, **limits)


def test_parquet_cli_selects_tokenizer_and_block_recipe(tmp_path, tokenizer_dir, monkeypatch, capsys):
    import torch
    from minidllm import pretrain

    texts = [f"high w1 w2 w{i}" for i in range(258)]
    source, target, cache = (tmp_path / name for name in ("raw.jsonl", "sample.parquet", "cache"))
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    metadata = convert(source, target, tokenizer_dir, train_rows=2, total_rows=len(texts))
    monkeypatch.setattr(pretrain, "TRAIN_ROWS", 2)
    monkeypatch.setattr(pretrain, "TOTAL_ROWS", len(texts))
    args = ["--cache", str(cache), "--expected_data_sha256", metadata["raw_sha256"],
            "--expected_tokenizer_sha256", metadata["tokenizer_sha256"]]
    pretrain.main(["--mode", "prepare", "--data_path", str(target), *args])

    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.setenv(key, "1" if key == "WORLD_SIZE" else "0")
    probe = ["--mode", "probe", "--backend", "gloo", "--batch_size", "1", "--global_batch_size", "1",
             "--probe_warmup", "0", "--probe_steps", "1", "--max_data_fraction", "1", *args]
    with pytest.raises(SystemExit) as mismatch:
        pretrain.main([*probe, "--recipe", "legacy"])
    assert mismatch.value.code == 2

    model_config = pretrain.config_800m()
    model_config.d_model, model_config.n_layers = 16, 1
    model_config.n_heads, model_config.head_dim, model_config.ffn_hidden_dim = 2, 8, 32
    monkeypatch.setattr(pretrain, "config_800m", lambda device: model_config)
    init = torch.distributed.init_process_group
    store = (tmp_path / "gloo").as_uri()
    monkeypatch.setattr(pretrain.dist, "init_process_group",
                        lambda backend: init(backend, init_method=store, rank=0, world_size=1))
    pretrain.main(probe)
    assert (model_config.vocab_size, model_config.mask_token_id) == (65539, 65538)
    assert "[probe] measured_steps=1" in capsys.readouterr().out
