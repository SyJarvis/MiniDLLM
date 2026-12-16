"""Qwen3 V4 shape and checkpoint checks without allocating full model weights."""

from datetime import timedelta
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from minidllm import config, pretrain as trainer, packed_data as v4_data, train_logging as v4_logging
from minidllm.fineweb import IndexedDataset
from minidllm.packed_model import PackedMiniDLLM
from resume_helpers import assert_same
from test_fineweb import _source


def test_portable_qwentk_config_and_legacy_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config.config_0_3b_qwentk()
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim) == (960, 32, 15, 5, 64)
    assert (cfg.ffn_hidden_dim, cfg.max_seq_len, cfg.dropout, cfg.norm_eps) == (2560, 2048, 0, 1e-5)
    assert cfg.partial_rotary_factor == 1 and cfg.rope_theta == 10000 and not cfg.use_qk_norm
    assert cfg.tie_word_embeddings and cfg.block_time_mode == "clean_history"
    assert cfg.init_scheme == "mindlm" and cfg.time_hidden_dim == 32
    assert cfg.tokenizer_path == "tokenizers/qwen3_tokenizer" and not cfg.data_path
    assert cfg.vocab_size == 151670 and cfg.mask_token_id == config.QWEN3_VOCAB_SIZE == 151669
    assert (config.QWEN3_EOT_ID, config.QWEN3_CHAT_EOS_ID) == (151643, 151645)
    legacy = config.config_800m()
    assert (legacy.d_model, legacy.n_layers, legacy.n_heads, legacy.head_dim) == (1280, 24, 10, 128)
    assert (legacy.vocab_size, legacy.mask_token_id) == (6401, 6400)
    assert legacy.use_qk_norm and not legacy.tie_word_embeddings and legacy.partial_rotary_factor == 0.5


def test_qwentk_meta_shapes_and_parameter_count():
    with torch.device("meta"):
        model = PackedMiniDLLM(config.config_0_3b_qwentk("meta"))
    assert all(p.is_meta for p in model.parameters())
    assert model.token_emb.weight.shape == (151670, 960)
    assert model.lm_head.weight is model.token_emb.weight
    assert model.rope_cos.shape == (2048, 32)
    assert len(model.blocks) == 32
    for block in model.blocks:
        assert (block.attn.n_heads, block.attn.n_kv_heads) == (15, 5)
        assert block.attn.qkv.weight.shape == ((15 + 2 * 5) * 64, 960)
    assert model.time_mlp[0].weight.shape == (32, 1)
    assert model.time_mlp[2].weight.shape == (32, 32)
    assert model.time_mod_proj.weight.shape == (32 * 4 * 960, 32)
    modulation = sum(p.numel() for name, p in model.named_parameters() if name.startswith("time_"))
    total = sum(p.numel() for p in model.parameters())
    assert modulation == 4_056_160 and total == 464_294_560
    assert total - modulation - 960 == 460_237_440  # MindLM excludes the extra MASK row.


class _Probe(torch.nn.Module):
    """Exercise the real CLI, data, and state IO with a single scalar in place of the network."""

    def __init__(self, cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.mask_id = cfg.mask_token_id

    def forward(self, targets, doc_ids, pred):
        assert targets.dtype == torch.long and targets[pred].max() < self.mask_id
        return self.weight.sum() * pred.sum()


def _run(out, *extra):
    trainer.main(["--backend", "gloo", "--out", str(out), *extra])


def test_legacy_default_checkpoint_and_reject_qwentk_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "PackedMiniDLLM", _Probe)
    cfg = config.config_800m()
    tok = tmp_path / "tok"
    tok.mkdir()
    cfg.tokenizer_path = str(tok)
    data = SimpleNamespace(config=cfg, tokenizer=SimpleNamespace(eos_token_id=2),
                           encode=lambda text, max_len: list(map(int, text.split())))
    raw = tmp_path / "source.jsonl"
    raw.write_text('{"text":"4 5 6 7"}\n{"text":"6 7 8 9"}\n')
    cache = tmp_path / "legacy"
    v4_data.prepare_v4(raw, cache, data, total_rows=2, train_rows=1, eval_rows=1)
    _run(tmp_path / "old", "--cache", str(cache))
    old = torch.load(tmp_path / "old.epoch1", weights_only=True)
    assert old["model_version"] == "v4-packed-800m"
    cfg.max_seq_len, cfg.rope_theta = 2048, 10000.0
    assert old["config"] == dict(trainer.model_config(cfg), block_time_mode="clean_history")
    with pytest.raises(SystemExit):
        _run(tmp_path / "bad", "--cache", str(cache), "--model_config", "minidllm_0.3b_qwentk")


def _docs():
    # One literal EOT and one document-ending EOT per 1024-token document.
    eot = config.QWEN3_EOT_ID
    return [[i, eot] + [i] * 1021 + [eot] for i in range(70000, 70020)]


@pytest.fixture
def source(tmp_path, monkeypatch):
    return _source(tmp_path, monkeypatch, _docs(), [[3, 4, 5, 6, config.QWEN3_EOT_ID]])


def _index_args(source):
    return ["--index_dir", str(source["index_dir"]), "--tokenizer_path", str(source["tokenizer_path"]),
            "--model_config", "minidllm_0.3b_qwentk", "--max_updates", "2", "--eval_rows", "1",
            "--seed", "1337", "--global_batch_size", "4", "--batch_size", "2", "--save_every", "500"]


def test_indexed_schedule_and_cli(tmp_path):
    options = ["--index_dir", "index", "--model_config", "minidllm_0.3b_qwentk",
               "--tokenizer_path", "tokenizer", "--max_updates", "4768", "--save_every", "500"]
    with patch.object(trainer, "_train") as train:
        _run(tmp_path / "probe", *options)
        args = train.call_args.args[0]
        assert args.eval_rows == 1024 and args.seed == 1337 and args.save_every == 500
        rows = args.max_updates * args.global_batch_size
        assert rows * 2048 == 9_999_220_736
        schedule = trainer.schedule_for_rows(args, rows, 8)
        assert schedule["decay_steps"] == schedule["updates_per_epoch"] == 4768
        assert schedule["warmup_steps"] == 382
        assert trainer._lr(381, schedule) == 5e-4 and trainer._lr(4767, schedule) == 5e-5
        for bad in (options[:2], options[:4], options[:6], options + ["--max_updates", "0"],
                    options + ["--cache", "cache"], ["--cache", "cache", "--max_updates", "1"]):
            with pytest.raises(SystemExit):
                _run(tmp_path / "bad", *bad)
        train.assert_called_once()


def test_indexed_checkpoint_resume_and_required_identity(tmp_path, monkeypatch, source):
    monkeypatch.setattr(trainer, "PackedMiniDLLM", _Probe)
    options = _index_args(source)
    _run(tmp_path / "paused", *options, "--stop_after_steps", "1")
    path = tmp_path / "paused.step1"
    checkpoint = torch.load(path, weights_only=True)
    cfg = config.config_0_3b_qwentk()
    assert checkpoint["model_version"] == "v4-packed-0.3b-qwentk" and checkpoint["format_version"] == 2
    assert checkpoint["config"] == dict(trainer.model_config(cfg), block_time_mode="clean_history",
                                        n_kv_heads=5, init_scheme="mindlm", time_hidden_dim=32)
    assert checkpoint["permutation_sha256"] == checkpoint["manifest"]["selection"]["permutation_sha256"]
    assert checkpoint["schedule"]["max_updates"] == checkpoint["schedule"]["decay_steps"] == 2
    assert checkpoint["manifest"]["token_dtype"] == "<i4"
    logged = v4_logging._config(checkpoint, 1)
    assert logged["model_version"] == config.QWEN3_MODEL_VERSION and logged["model"] == checkpoint["config"]
    _run(tmp_path / "resumed", *options, "--resume", str(path))
    _run(tmp_path / "full", *options, "--save_every", "1", "--keep_last", "1")
    assert not (tmp_path / "full.step1").exists() and not (tmp_path / "full.epoch1").exists()
    end = torch.load(tmp_path / "resumed.step2", weights_only=True)
    assert_same(end, torch.load(tmp_path / "full.step2", weights_only=True))
    assert end["checkpoint_kind"] == "pretrain_step"
    assert end["totals"]["input_tokens"] == end["totals"]["input_slots"] == 8 * 2048
    assert end["totals"]["documents"] == 16
    with pytest.raises(ValueError, match="cannot resume a completed pass"):
        _run(tmp_path / "bad", *options, "--resume", str(tmp_path / "full.step2"))
    with pytest.raises(ValueError, match="matching V4 step checkpoint"):
        _run(tmp_path / "bad", *options, "--seed", "17", "--resume", str(path))
    variants = [dict(checkpoint, model_version="v4-packed-800m")]
    for key in ("n_kv_heads", "time_hidden_dim", "init_scheme"):
        variants.append(dict(checkpoint, config={k: v for k, v in checkpoint["config"].items() if k != key}))
    for bad in variants:
        torch.save(bad, tmp_path / "missing")
        with pytest.raises(ValueError, match="matching V4 step checkpoint"):
            _run(tmp_path / "bad", *options, "--resume", str(tmp_path / "missing"))


@pytest.mark.parametrize(("key", "value"), [
    ("format", "invalid"), ("dtype", "uint16"), ("boundary_token_id", config.QWEN3_CHAT_EOS_ID),
    ("tokenizer_vocab_size", 151670), ("tokenizer_sha256", "0" * 64),
])
def test_invalid_indexed_metadata_fails_before_model_creation(tmp_path, monkeypatch, source, key, value):
    manifest_path = source["index_dir"] / "fineweb100bt_meta.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, key: value}))
    monkeypatch.setattr(trainer, "PackedMiniDLLM", lambda cfg: pytest.fail("invalid cache reached model"))
    with pytest.raises(ValueError, match="indexed data validation failed"):
        _run(tmp_path / "bad", *_index_args(source))


def _check_indexed_rank(rank, root, source, hashes):
    dist.init_process_group("gloo", init_method=(root / "group").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        config.QWEN3_TOKENIZER_SHA256, config.QWEN3_INDEXED_SHA256 = hashes
        dataset = IndexedDataset(**source, seed=1337, world_size=2, global_batch_size=4, max_updates=2)
        # MindLM epoch 0, PCG64 seed 1337 over 20 documents, sharded via order[rank::2].
        ids = ([6, 13, 5, 1, 2, 14, 17, 3], [19, 9, 8, 12, 4, 10, 11, 18])[rank]
        records = _docs()
        expected = torch.tensor([records[i] for i in ids]).reshape(4, 2048)
        device = torch.device("cpu")
        for micro in (1, 2):
            for step in (0, 1):
                batches, counts = trainer._batches(dataset, 4 * step, 4 * (step + 1), {"batch_size": micro}, device)
                assert counts["documents"] == 8 and counts["input_tokens"] == 4 * 2048
                inputs = torch.cat([batch[0] for batch, real in batches if real])
                assert torch.equal(inputs, expected[2 * step:2 * (step + 1)])
        original = IndexedDataset.__getitem__

        def broken(data, row):
            if row == 1:
                raise ValueError("bad token")
            return original(data, row)

        with patch.object(IndexedDataset, "__getitem__", broken):
            with pytest.raises(ValueError, match="rank 1: ValueError: bad token"):
                trainer._batches(dataset, 0, 4, {"batch_size": 2}, device)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires local Gloo")
def test_two_rank_index_streams_are_independent_of_microbatch(tmp_path, source):
    hashes = (config.QWEN3_TOKENIZER_SHA256, config.QWEN3_INDEXED_SHA256)
    torch.multiprocessing.spawn(_check_indexed_rank, args=(tmp_path, source, hashes), nprocs=2, join=True)
