"""Qwen3 evaluation reads signed FineWeb IDs and stops at document EOT."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from evaluation import eval_pretrain as evaluation
from minidllm import config, packed_data as v4_data, fineweb as v4_fineweb
from minidllm.pretrain_data import CachedBlocks, tokenizer_sha
from minidllm.packed_model import PackedMiniDLLM
from test_fineweb import _source


EOT, CHAT = config.QWEN3_EOT_ID, config.QWEN3_CHAT_EOS_ID


class Tokenizer:
    eos_token_id, mask_token_id = CHAT, None

    def __len__(self):
        return config.QWEN3_VOCAB_SIZE

    def get_vocab(self):
        return {"<|endoftext|>": EOT, "<|im_end|>": CHAT}

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [self.get_vocab()[text]]

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


@pytest.fixture
def case(tmp_path, monkeypatch):
    docs = [[65536] * 32 + [EOT], [151642] * 33 + [EOT], [70000] * 31 + [EOT],
            [123456] * 16 + [EOT], [87654] * 4 + [EOT]]
    source = _source(tmp_path, monkeypatch, [[88000] * 2048 + [EOT]], docs)
    args = dict(seed=1337, world_size=1, global_batch_size=1, max_updates=1)
    data = v4_fineweb.IndexedDataset(**source, **args)
    cfg = config.config_0_3b_qwentk("cpu")
    cfg.d_model, cfg.n_layers, cfg.ffn_hidden_dim = 8, 1, 16
    cfg.n_heads, cfg.n_kv_heads, cfg.head_dim = 2, 1, 4
    monkeypatch.setattr(config, "config_0_3b_qwentk", lambda device: copy.copy(cfg))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    schedule = dict(**args, pretrain_recipe=v4_data.RECIPE, objective="mask_only", block_size=16,
                    source_format=v4_data.MINDLM_INDEXED_FORMAT, block_time_mode="clean_history")
    saved = dict(model_version=config.QWEN3_MODEL_VERSION, format_version=2, checkpoint_kind="pretrain_step",
                 manifest=data.manifest, config=config.qwentk_model_config(cfg), schedule=schedule,
                 permutation_sha256=data.permutation_sha256, sampler_epoch=0, epoch=1, step=1)
    path, out = tmp_path / "checkpoint.pt", tmp_path / "result"
    argv = ["--checkpoint", str(path), "--tokenizer", str(source["tokenizer_path"]),
            "--index_dir", str(source["index_dir"]), "--output", str(out), "--threads", "1"]
    return SimpleNamespace(**source, path=path, out=out, cfg=cfg, saved=saved, argv=argv, docs=docs)


def read(case):
    torch.save(case.saved, case.path)
    return evaluation.load_inputs(case.path, None, case.tokenizer_path, 713, index_dir=case.index_dir)


def test_indexed_online_and_offline_use_the_same_windows_and_document_eot(case):
    # Produce EOT at every masked site with the real tied head and greedy decoder.
    model = PackedMiniDLLM(case.cfg)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.norm_f.weight.fill_(1)
        model.token_emb.weight[case.cfg.mask_token_id].fill_(1)
        model.token_emb.weight[EOT].fill_(2)
    case.saved["model_state_dict"] = model.state_dict()
    _, cfg, manifest, heldout = read(case)
    assert cfg.n_kv_heads == 1 and cfg.time_hidden_dim == 32 and cfg.init_scheme == "mindlm"
    assert heldout.tokens.dtype == np.dtype("<i4") and heldout.tokens.tolist() == sum(case.docs, [])
    assert len(heldout) == 10 and heldout[0][1][0, 0].item() == 65536
    digest = torch.get_rng_state()
    result = evaluation.main(case.argv + ["--gen-len", "32", "--steps-per-block", "1", "--context-probe"])
    assert torch.equal(torch.get_rng_state(), digest)
    assert result["status"] == "complete" and result["decode"]["eos_token_id"] == EOT
    assert result["context_probe"]["documents"] == 2  # A 31-token body plus EOT is too short.
    assert result["selection"]["eligible_documents"] == 3
    assert "index order" in result["selection"]["selection"]
    assert result["continuation"]["eos_documents"] == 3 and result["continuation"]["mean_tokens"] == 0
    rows = [json.loads(line) for line in (case.out / "continuations.jsonl").read_text().splitlines()]
    assert all(row["generated_ids"] == [EOT] and not row["continuation"] for row in rows)
    assert rows[1]["reference_ids"] == [151642] * 17 + [EOT]
    assert rows[1]["reference"] == " ".join(["151642"] * 17)
    meta = result["metadata"]
    assert meta["pretrain_eos_id"] == EOT and meta["tokenizer_eos_id"] == CHAT
    assert meta["training_selection"] == manifest["selection"] and "cache_manifest_sha256" not in meta
    assert meta["holdout_sha256"] == manifest["holdout_sha256"] and not meta["source_bins_verified"]
    scores = result["mask"]["scores"]["all"]
    assert scores["windows"] == 10 and scores["eos_hits"] > 0
    assert scores["eos_false_positives"] == scores["masked_tokens"] - scores["eos_hits"]


def test_generated_chat_token_is_visible_until_eot(case):
    _, cfg, _, heldout = read(case)

    def generate(prompt, **kwargs):
        assert kwargs["eos_token_id"] == EOT
        return torch.cat([prompt, torch.tensor([CHAT, 70000, EOT])])

    model = SimpleNamespace(config=cfg, generate_blockwise=generate)
    rows, _ = evaluation.generate_continuations(model, heldout, Tokenizer(), "cpu", 32, 1, eos_id=EOT)
    assert rows[0]["continuation"] == f"{CHAT} 70000"
    assert evaluation.summarize_continuations(rows, EOT, 32)["mean_tokens"] == 2


@pytest.mark.parametrize("field,value", [
    ("config.n_kv_heads", 2), ("config.time_hidden_dim", 8), ("config.init_scheme", "default"),
    ("config.norm_eps", 1e-6), ("manifest.eos_id", CHAT), ("manifest.token_dtype", "<u2"),
    ("manifest.holdout_sha256", "9" * 64), ("manifest.source_format", "legacy"),
    ("schedule.seed", 42), ("schedule.global_batch_size", 8), ("schedule.max_updates", 2),
    ("permutation_sha256", "0" * 64), ("model_version", "v4-packed-800m"),
])
def test_checkpoint_and_source_are_checked_together(case, field, value):
    group, dot, key = field.partition(".")
    if dot:
        case.saved[group][key] = value
    else:
        case.saved[field] = value
    with pytest.raises(ValueError):
        read(case)


def test_source_selection_and_tokenizer_identity(case):
    with pytest.raises(SystemExit):
        evaluation.main(case.argv + ["--cache", str(case.index_dir)])
    read(case)
    with pytest.raises(ValueError, match="index_dir"):
        evaluation.load_inputs(case.path, case.index_dir, case.tokenizer_path, 713)
    with pytest.raises(ValueError, match="in-memory holdout"):
        CachedBlocks(None, "train", 16, 151669, holdout=([], []))
    (case.tokenizer_path / "fixture").write_bytes(b"other")
    with pytest.raises(ValueError, match="tokenizer identity"):
        read(case)


def test_incompatible_fused_qkv_state_fails_before_evaluation(case):
    weights = PackedMiniDLLM(case.cfg).state_dict()
    weights["blocks.0.attn.qkv.weight"] = torch.zeros(3 * case.cfg.d_model, case.cfg.d_model)
    case.saved["model_state_dict"] = weights
    torch.save(case.saved, case.path)
    with pytest.raises(RuntimeError, match="qkv.weight"):
        evaluation.main(case.argv)
    assert not case.out.exists()


def test_eot_and_chat_tokens_must_both_match():
    cfg, tokenizer = config.config_0_3b_qwentk("cpu"), Tokenizer()
    assert evaluation.validate_tokenizer(tokenizer, cfg, EOT, qwen3=True)
    with pytest.raises(ValueError):
        evaluation.validate_tokenizer(tokenizer, cfg, EOT)
    tokenizer.eos_token_id = EOT
    with pytest.raises(ValueError):
        evaluation.validate_tokenizer(tokenizer, cfg, EOT, qwen3=True)
    tokenizer.eos_token_id = CHAT
    tokenizer.encode = lambda *a, **kw: [CHAT]
    with pytest.raises(ValueError):
        evaluation.validate_tokenizer(tokenizer, cfg, EOT, qwen3=True)


def test_local_qwen3_tokenizer_if_available():
    root = Path(__file__).resolve().parents[1]
    path = next((p / "tokenizers/qwen3_tokenizer" for p in (root, root.parent / "MindLM")
                 if (p / "tokenizers/qwen3_tokenizer").is_dir()), None)
    if path is None:
        pytest.skip("Qwen3 tokenizer not available locally")
    assert tokenizer_sha(path) == config.QWEN3_TOKENIZER_SHA256
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert evaluation.validate_tokenizer(tokenizer, config.config_0_3b_qwentk("cpu"), EOT, qwen3=True)
    assert tokenizer.eos_token_id == CHAT and tokenizer_sha(path) == config.QWEN3_TOKENIZER_SHA256
