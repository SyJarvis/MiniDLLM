"""Architecture loading and optional frozen-corpus regression checks."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation import pretrain_repetition as evaluation
from minidllm.model import MiniDLLM


def saved_config(new):
    values = dict(vocab_size=64, mask_token_id=63, d_model=16, n_layers=2,
                  n_heads=2, head_dim=8, ffn_hidden_dim=32, max_seq_len=64,
                  dropout=0.0, norm_eps=1e-6, rope_theta=10000.0)
    return dict(config=dict(values, **evaluation.ARCHITECTURE) if new else values)


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_architecture_controls_norm_rope_and_tying(legacy):
    cfg = evaluation.checkpoint_config(saved_config(not legacy), legacy=legacy)
    model = MiniDLLM(cfg)
    expected = evaluation.LEGACY_ARCHITECTURE if legacy else evaluation.ARCHITECTURE
    assert all(getattr(cfg, key) == value for key, value in expected.items())
    assert (model.token_emb.weight is model.lm_head.weight) == legacy
    assert any("q_norm.weight" in key for key in model.state_dict()) != legacy
    assert cfg.block_time_mode == "global"


@pytest.mark.parametrize("key", list(evaluation.ARCHITECTURE))
def test_new_checkpoint_cannot_inherit_current_architecture_defaults(key):
    saved = saved_config(True)
    del saved["config"][key]
    with pytest.raises(ValueError, match="declare all architecture fields"):
        evaluation.checkpoint_config(saved)


@pytest.mark.parametrize("key,value", [("use_qk_norm", 1), ("use_qk_norm", False),
                                       ("partial_rotary_factor", 1.0), ("tie_word_embeddings", True)])
def test_wrong_new_architecture_is_rejected(key, value):
    saved = saved_config(True)
    saved["config"][key] = value
    with pytest.raises(ValueError, match="unexpected architecture"):
        evaluation.checkpoint_config(saved)


def test_strict_load_does_not_silently_accept_legacy_weights():
    old = MiniDLLM(evaluation.checkpoint_config(saved_config(False), legacy=True))
    new = MiniDLLM(evaluation.checkpoint_config(saved_config(True)))
    with pytest.raises(RuntimeError, match="Missing key"):
        new.load_state_dict(old.state_dict(), strict=True)


@pytest.fixture(scope="module")
def archive():
    path = os.environ.get("MINIDLLM_REPETITION_ARCHIVE")
    if not path:
        pytest.skip("external frozen 256-document archive not supplied")
    return Path(path)


def test_frozen_archive_recomputes_both_original_arms(archive):
    helpers, old, _ = evaluation.load_archive(archive)
    scorer = helpers["summarize_edit"]
    original = json.loads((archive / "results/summary.json").read_text())
    samples = np.random.default_rng(scorer.SEED).integers(0, 256, size=(4000, 256))
    draws = np.array([np.bincount(row, minlength=256) for row in samples], dtype=np.int64)
    for mode in ("off", "on"):
        same = evaluation.paired_summary(scorer, old[mode], old[mode], draws)
        for kind in ("before_eos", "common_length"):
            for band in scorer.BANDS:
                row = same[kind][band]
                assert row["original"] == row["new"] == original["visible"][band][mode]
                assert row["paired"]["repeat"]["document_paired_ci95_pp"] == [0.0, 0.0]


def test_common_length_excludes_tokens_after_either_eos(archive):
    helpers, old, _ = evaluation.load_archive(archive)
    scorer = helpers["summarize_edit"]
    left, right = copy.deepcopy(old["off"]), copy.deepcopy(old["off"])
    for a, b in zip(left, right):
        a["normal"] = list(range(100, 120)) + [2] + [7] * 27
        b["normal"] = list(range(100, 120)) + [7] * 28
    draws = np.ones((1, 256), dtype=np.int64)
    result = evaluation.paired_summary(scorer, left, right, draws)
    block2 = result["common_length"]["block2"]
    assert block2["original"] == block2["new"]
    assert block2["new"]["candidates"] == 2 * 256
    assert block2["new"]["repeats"] == 0
    assert result["before_eos"]["block2"]["new"]["repeats"] > 0
    assert result["common_length"]["block3"]["new"]["candidates"] == 0
    right[0]["prompt_ids"][0] += 1
    with pytest.raises(ValueError, match="paired input mismatch"):
        evaluation.paired_summary(scorer, left, right, draws)


def test_frozen_decoder_matches_new_architecture_native_off(archive):
    helpers, _, _ = evaluation.load_archive(archive)
    torch.set_num_threads(1)
    torch.manual_seed(71)
    model = MiniDLLM(evaluation.checkpoint_config(saved_config(True))).float().eval()
    with torch.inference_mode():
        torch.nn.init.normal_(model.time_mod_proj.weight, std=0.1)
        prompt = list(range(3, 19))
        result = helpers["decoder"].decode(model, prompt, editing=False, trace=True)
        assert result["ids"] == evaluation.native_off(model, prompt)
        assert not result["edit_positions"]
        assert len(result["trace"]) == 48
