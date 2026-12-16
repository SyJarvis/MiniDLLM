"""Numerical and end-to-end checks for standalone pretraining evaluation."""
import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from evaluation import eval_pretrain as evaluation
from minidllm.blocks import block_loss, build_block_sample, collate_blocks
from minidllm.config import config_800m
from minidllm.model import MiniDLLM
from minidllm.pretrain_data import (BLOCK_CAUSAL_RECIPE, CACHE_FILES, INDEX_DTYPE,
                                   file_sha, tokenizer_sha)


@pytest.fixture
def assets(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    tokenizer_path = tmp_path / "tokenizer"
    vocab = {f"w{i}": i for i in range(64)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="w0"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="w2", mask_token="w63", unk_token="w0")
    tokenizer.save_pretrained(tokenizer_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    docs = [[3 + i % 50 for i in range(64)] + [2], list(range(3, 19)) + [2], [5, 6, 7, 8, 2]]
    for split in ("train", "holdout"):
        offset, index, tokens = 0, [], []
        for ids in docs:
            index.append((offset, len(ids)))
            offset += len(ids)
            tokens.extend(ids)
        np.asarray(index, dtype=INDEX_DTYPE).tofile(cache / f"{split}.index")
        np.asarray(tokens, dtype="<u2").tofile(cache / f"{split}.tokens")
    manifest = dict(version=2, pretrain_recipe=BLOCK_CAUSAL_RECIPE, eos_id=2,
                    vocab_size=64, max_seq_len=1024, eval_rows=len(docs),
                    stats=dict(train=3, holdout=3), tokenizer_sha256=tokenizer_sha(tokenizer_path),
                    file_sha256={name: file_sha(cache / name) for name in CACHE_FILES})
    (cache / "manifest.json").write_text(json.dumps(manifest))
    cfg = config_800m("cpu")
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 64, 63, 1024
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 16, 1, 2, 8, 32
    cfg.rope_theta = 10000.0
    model = MiniDLLM(cfg).eval()
    saved = dict(model_version="v3-blockwise-800m", format_version=1,
                 config={key: getattr(cfg, key) for key in (*evaluation.CORE_CONFIG, *evaluation.LEGACY_CONFIG)},
                 manifest=manifest, schedule=dict(block_size=16, pretrain_recipe=BLOCK_CAUSAL_RECIPE, seed=0),
                 step=10, epoch=1, model_state_dict=model.state_dict())
    checkpoint = tmp_path / "pretrain.pt"
    torch.save(saved, checkpoint)
    return SimpleNamespace(root=tmp_path, checkpoint=checkpoint, cache=cache, tokenizer_path=tokenizer_path,
                           tokenizer=tokenizer, saved=saved, model=model)


def test_mask_loss_matches_training_reduction_and_fixed_inputs(assets):
    _, _, _, heldout = evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)
    scores = evaluation.evaluate_mask_loss(assets.model, heldout, 3, "cpu")
    expected = []
    with torch.inference_mode():
        for sample in heldout:
            expected.append(block_loss(assets.model, collate_blocks([sample], 63), "cpu").item())
    assert scores["scores"]["all"]["mask_loss"] == pytest.approx(sum(expected) / len(expected), abs=1e-6)
    assert scores["scores"]["all"]["exp_mask_loss"] == pytest.approx(math.exp(sum(expected) / len(expected)), rel=1e-6)
    again = evaluation.evaluate_mask_loss(assets.model, heldout, 2, "cpu")
    assert scores["windows_sha256"] == again["windows_sha256"]
    assert scores["scores"]["all"]["mask_loss"] == pytest.approx(again["scores"]["all"]["mask_loss"], abs=1e-6)
    assert scores["scores"]["all"]["windows"] == 6
    assert "not autoregressive perplexity" in scores["exp_mask_loss_meaning"]


def test_full_partial_grouping_uses_actual_fraction_including_singleton_tail(assets):
    full = build_block_sample(torch.tensor([2] + [63] * 15), 0, 16, [0], 63, allow_empty_prefix=True)
    full[3].fill_(1.0)  # One real EOS, fifteen visible padding slots, one masked target.
    partial = build_block_sample(torch.tensor(list(range(3, 19))), 0, 16, [0], 63, allow_empty_prefix=True)
    class Windows:
        seed, epoch = 713, 99

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return (full, partial)[index]

    dataset = Windows()
    result = evaluation.evaluate_mask_loss(assets.model, dataset, 2, "cpu")
    scores = result["scores"]
    assert dataset.epoch == 0
    assert scores["full"]["windows"] == scores["partial"]["windows"] == 1
    assert scores["full"]["masked_tokens"] == scores["partial"]["masked_tokens"] == 1
    empty = result["breakdown"]["full_with_history"]
    assert empty["windows"] == empty["masked_tokens"] == 0
    assert empty["mask_loss"] is empty["top1_accuracy"] is empty["raw_mask_rate"] is None


def test_raw_top1_uses_supervised_tokens_and_actual_noise_in_one_forward():
    class Windows(list):
        seed = 713

    def window(size, masked, prefix=0):
        ids = torch.tensor([3] * (prefix + size - 1) + [2] + [63] * (16 - size))
        sample = build_block_sample(ids, prefix, 16, range(masked), 63, allow_empty_prefix=True)
        sample[3].fill_(masked / size)
        return *sample, torch.arange(len(ids)) // 16

    class Predictor:
        config = SimpleNamespace(mask_token_id=63)
        calls = 0

        def __call__(self, inputs, times, key_valid, block_ids):
            self.calls += 1
            logits = torch.zeros(*inputs.shape, 64)
            logits[:, :, 3] = 1
            logits[:, 14:16, 2] = 2  # One false EOS and one hit on the first full block.
            logits[:, 16:, 63] = 2
            return logits

    model = Predictor()
    data = Windows([window(16, 16), window(1, 1, prefix=16), window(16, 4),
                    window(4, 2), window(4, 3), window(5, 4)])
    result = evaluation.evaluate_mask_loss(model, data, len(data), "cpu", eos_id=2)
    assert model.calls == 1
    scores, buckets = result["scores"], result["breakdown"]
    assert {name: row["masked_tokens"] for name, row in buckets.items()} == {
        "full_without_history": 16, "full_with_history": 1, "partial_0_25": 4,
        "partial_25_50": 2, "partial_50_75": 3, "partial_75_100": 4,
    }
    assert scores["all"]["masked_tokens"] == 30
    assert scores["all"]["top1_correct"] == 28
    assert scores["all"]["top1_accuracy"] == pytest.approx(28 / 30)
    assert scores["all"]["raw_mask_predictions"] == 1
    assert scores["all"]["raw_mask_rate"] == pytest.approx(1 / 30)
    assert scores["partial"]["top1_accuracy"] == buckets["full_with_history"]["raw_mask_rate"] == 1
    assert scores["full"]["top1_accuracy"] == pytest.approx(15 / 17)
    assert scores["full"]["mask_loss"] == pytest.approx(
        (buckets["full_with_history"]["mask_loss"] + buckets["full_without_history"]["mask_loss"]) / 2)
    assert scores["all"]["eos_targets"] == 2
    assert scores["all"]["eos_hits"] == scores["all"]["eos_false_positives"] == 1
    assert scores["all"]["eos_recall"] == 0.5
    assert scores["all"]["eos_false_positive_rate"] == pytest.approx(1 / 28)
    assert buckets["full_with_history"]["eos_recall"] == 0
    assert buckets["full_with_history"]["eos_false_positive_rate"] is None
    assert scores["partial"]["eos_recall"] is None
    assert scores["partial"]["eos_false_positive_rate"] == 0


def test_repetition_excludes_prompt_eos_and_incomplete_trigrams():
    rows = [dict(generated_ids=[4, 5, 6, 7, 4, 5, 6, 7, 2, 4, 5, 6],
                 reference_ids=[9, 2, 9, 9, 9])]
    result = evaluation.summarize_continuations(rows, eos=2, gen_len=16)
    assert result["eos_documents"] == 1
    assert result["mean_tokens"] == 8
    assert result["budget_exhausted_documents"] == 0
    assert result["repetition"]["all"]["candidates"] == 6
    assert result["repetition"]["all"]["repeats"] == 2
    assert result["reference"]["repetition"]["all"]["repeat_rate"] is None
    per_block = evaluation.repetition_counts([4, 5, 6, 7, 4, 5, 6, 7], block_size=4)
    assert per_block == [dict(candidates=2, repeats=0, cross_block_repeats=0),
                         dict(candidates=2, repeats=2, cross_block_repeats=2)]
    assert evaluation.repetition_counts([4, 4, 4, 4])[0]["repeats"] == 1
    empty = evaluation.summarize_continuations([dict(generated_ids=[2], reference_ids=[2])], 2, 16)
    assert empty["repetition"]["all"]["repeat_rate"] is None
    assert empty["mean_tokens"] == 0
    masks = evaluation.summarize_continuations([dict(generated_ids=[63, 2, 63], reference_ids=[2])], 2, 16, 63)
    assert masks["generated_mask_tokens"] == 1


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_calibration_filters_mask_after_raw_scoring_on_the_same_forward(assets, monkeypatch, precision):
    class Windows(list):
        seed = 713

    full = build_block_sample(torch.tensor([3] * 16 + [2] + [63] * 15), 16, 16, [0], 63)
    full[3].fill_(1.0)  # The one real target is EOS. All fifteen padded MASKs are visible.
    partial = build_block_sample(torch.arange(3, 19), 0, 16, [0, 1], 63, allow_empty_prefix=True)
    data = Windows([full, partial])
    calls = []

    def forward(inputs, times, key_valid):
        calls.append(len(inputs))
        scores = torch.full((*inputs.shape, 64), -1000.0)
        scores[:, :, 63] = 10  # Always the raw top-1.
        scores[0, 16, 2] = 0   # EOS with confidence 1 after MASK exclusion.
        scores[1, 0, 3:5] = 0  # Correct at 1/2.
        scores[1, 1, 3:7] = 0  # Incorrect at 1/4.
        return scores.bfloat16() if precision == "bf16" else scores

    monkeypatch.setattr(assets.model, "forward", forward)
    result = evaluation.evaluate_mask_loss(assets.model, data, 2, "cpu", precision, eos_id=2,
                                           confidence_threshold=0.5)
    assert calls == [2]
    calibration = result.pop("calibration")
    assert result == evaluation.evaluate_mask_loss(assets.model, data, 2, "cpu", precision, eos_id=2)
    assert result["scores"]["all"]["raw_mask_predictions"] == 3
    assert result["scores"]["all"]["top1_correct"] == 0
    assert calibration["mask_precision"] == precision and calibration["softmax_precision"] == "fp32"
    groups = calibration["groups"]
    all_sites = groups["all"]
    assert all_sites["count"] == 3 and all_sites["accuracy"] == 2 / 3
    assert all_sites["mean_confidence"] == pytest.approx(1.75 / 3)
    assert all_sites["ece"] == 0.25
    assert all_sites["at_threshold"] == dict(count=2, coverage=2 / 3, accuracy=1)
    assert [b["count"] for b in all_sites["bins"]] == [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
    assert all_sites["bins"][9]["mean_confidence"] == all_sites["bins"][9]["accuracy"] == 1
    assert all_sites["bins"][0]["mean_confidence"] is all_sites["bins"][0]["accuracy"] is None
    assert groups["partial"]["ece"] == 0.375
    assert groups["full_with_history"]["ece"] == 0
    empty = groups["full_without_history"]
    assert empty["count"] == 0 and empty["ece"] is None
    assert empty["at_threshold"] == dict(count=0, coverage=None, accuracy=None)


@pytest.mark.parametrize("mutation,message", [
    ("sft", "pretraining checkpoint"), ("manifest", "manifest differ"),
    ("tokenizer", "tokenizer identity"), ("cache", "cache corruption"),
    ("config", "tokenization or context"), ("architecture", "missing architecture"),
])
def test_identity_mismatches_are_rejected(assets, mutation, message):
    saved = copy.deepcopy(assets.saved)
    if mutation == "sft":
        saved["model_version"] += "-sft"
    elif mutation == "manifest":
        saved["manifest"]["eval_rows"] += 1
    elif mutation == "tokenizer":
        (assets.tokenizer_path / "extra").write_text("changed")
    elif mutation == "cache":
        with (assets.cache / "holdout.tokens").open("ab") as stream:
            stream.write(b"\x00\x00")
    elif mutation == "config":
        saved["config"]["vocab_size"] += 1
    else:
        del saved["config"]["n_layers"]
    torch.save(saved, assets.checkpoint)
    with pytest.raises(ValueError, match=message):
        evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)


def test_cpu_cli_publishes_loss_continuations_and_provenance_once(assets):
    output = assets.root / "evaluation"
    argv = ["--checkpoint", str(assets.checkpoint), "--cache", str(assets.cache),
            "--tokenizer", str(assets.tokenizer_path), "--output", str(output),
            "--device", "cpu", "--threads", "1", "--generation-docs", "1",
            "--gen-len", "16", "--steps-per-block", "2", "--batch-size", "2"]
    result = evaluation.main(argv)
    assert result == json.loads((output / "summary.json").read_text())
    rows = [json.loads(line) for line in (output / "continuations.jsonl").read_text().splitlines()]
    assert result["status"] == "complete"
    assert "context_probe" not in result
    assert result["metadata"]["checkpoint_sha256"] == file_sha(assets.checkpoint)
    assert result["metadata"]["verified_cache_files"] == ["holdout.index", "holdout.tokens"]
    assert result["continuations_sha256"] == file_sha(output / "continuations.jsonl")
    assert result["mask"]["scores"]["all"]["windows"] == 6
    assert result["selection"]["eligible_documents"] == 1
    assert result["selection"]["evaluated_documents"] == len(rows) == 1
    assert rows[0]["prompt_ids"] == list(range(3, 19))
    assert rows[0]["reference_ids"] == list(range(19, 35))
    assert result["decode"]["editing_threshold"] is None
    assert result["decode"]["early_eos"] is True
    assert result["decode"]["suppress_mask_token"] is True
    assert not output.with_name(output.name + ".partial").exists()
    with pytest.raises(FileExistsError):
        evaluation.main(argv)
    assert result == json.loads((output / "summary.json").read_text())


def test_generation_budget_is_checked_before_output_creation(assets):
    output = assets.root / "too-long"
    with pytest.raises(ValueError, match="exceeds checkpoint context"):
        evaluation.main(["--checkpoint", str(assets.checkpoint), "--cache", str(assets.cache),
                         "--tokenizer", str(assets.tokenizer_path), "--output", str(output), "--gen-len", "1024"])
    assert not output.exists() and not output.with_name(output.name + ".partial").exists()


@pytest.mark.parametrize("format_version", [1, 2])
def test_epoch_and_in_progress_pretrain_checkpoints_are_supported(assets, format_version):
    assets.saved["format_version"] = format_version
    torch.save(assets.saved, assets.checkpoint)
    saved, _, _, _ = evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)
    assert saved["format_version"] == format_version


def test_checkpoint_time_mode_must_agree_across_sources(assets):
    assets.saved["config"]["block_time_mode"] = "clean_history"
    torch.save(assets.saved, assets.checkpoint)
    _, cfg, _, _ = evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)
    assert cfg.block_time_mode == "clean_history"
    assets.saved["schedule"]["block_time_mode"] = "global"
    torch.save(assets.saved, assets.checkpoint)
    with pytest.raises(ValueError, match="block time mode differs"):
        evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)


def refresh_tokenizer_identity(assets):
    assets.saved["manifest"]["tokenizer_sha256"] = tokenizer_sha(assets.tokenizer_path)
    (assets.cache / "manifest.json").write_text(json.dumps(assets.saved["manifest"]))
    torch.save(assets.saved, assets.checkpoint)


def small_cli_args(assets, output):
    return ["--checkpoint", str(assets.checkpoint), "--cache", str(assets.cache),
            "--tokenizer", str(assets.tokenizer_path), "--output", str(output), "--threads", "1",
            "--gen-len", "16", "--steps-per-block", "2", "--generation-docs", "1"]


def as_v4(assets, kind="pretrain_epoch"):
    from minidllm.packed_data import RECIPE

    saved = assets.saved
    saved.update(model_version="v4-packed-800m", format_version=2, checkpoint_kind=kind,
                 sampler_epoch=0, sample_cursor=3, permutation_sha256="1"*64)
    saved["manifest"].update(version=4, pretrain_recipe=RECIPE, max_seq_len=2048, eval_max_seq_len=1024,
                             token_dtype="<u2", mask_id=63, block_size=16, total_rows=6, train_rows=3)
    saved["config"].update(max_seq_len=2048, block_time_mode="clean_history")
    saved["schedule"].update(pretrain_recipe=RECIPE, block_time_mode="clean_history", objective="mask_only")
    return saved


@pytest.mark.parametrize("kind", ["pretrain_step", "pretrain_epoch"])
def test_v4_reuses_v3_holdout_windows_and_standard_decoder(assets, kind):
    from minidllm.packed_model import PackedMiniDLLM

    torch.nn.init.normal_(assets.model.time_mod_proj.weight, std=0.15)
    assets.saved["config"]["block_time_mode"] = "clean_history"
    torch.save(assets.saved, assets.checkpoint)
    baseline = evaluation.main(small_cli_args(assets, assets.root / "v3"))
    saved = as_v4(assets, kind)
    packed = PackedMiniDLLM(SimpleNamespace(**saved["config"]))
    packed.load_state_dict(assets.model.state_dict(), strict=True)
    saved["model_state_dict"] = packed.state_dict()
    refresh_tokenizer_identity(assets)
    # Standalone evaluation only needs the verified holdout, even for packed training.
    for name in ("train.index", "train.tokens"):
        (assets.cache / name).rename(assets.root / name)
    result = evaluation.main(small_cli_args(assets, assets.root / "v4"))
    assert result["metadata"]["checkpoint_kind"] == kind
    assert result["metadata"]["config"]["max_seq_len"] == 2048
    assert result["metadata"]["eval_max_seq_len"] == 1024
    for key in ("mask", "selection", "decode", "continuation", "continuations_sha256"):
        assert result[key] == baseline[key]


@pytest.mark.parametrize("section, key, value", [
    (None, "model_version", "v3-blockwise-800m"), (None, "format_version", 1),
    (None, "checkpoint_kind", "sft_step"), ("manifest", "version", 2),
    ("manifest", "eval_max_seq_len", 2048), ("manifest", "max_seq_len", 1024),
    ("manifest", "mask_id", 62), ("manifest", "token_dtype", "<u4"),
    ("schedule", "pretrain_recipe", BLOCK_CAUSAL_RECIPE), ("schedule", "block_size", 8),
    ("schedule", "objective", "visible_recovery"), ("schedule", "block_time_mode", "global"),
    ("config", "block_time_mode", "global"), ("config", "max_seq_len", 1024),
])
def test_v4_rejects_mixed_or_invalid_protocol(assets, section, key, value):
    saved = as_v4(assets)
    target = saved if section is None else saved[section]
    target[key] = value
    refresh_tokenizer_identity(assets)
    with pytest.raises(ValueError):
        evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 713)


@pytest.mark.parametrize("length, allowed", [(1023, False), (1024, True), (1025, False)])
def test_v4_heldout_body_without_eos_must_end_at_historical_limit(assets, length, allowed):
    manifest = as_v4(assets)["manifest"]
    manifest["eval_rows"] = 1
    np.asarray([(0, length)], dtype=INDEX_DTYPE).tofile(assets.cache / "holdout.index")
    np.full(length, 4, dtype="<u2").tofile(assets.cache / "holdout.tokens")
    for name in ("holdout.index", "holdout.tokens"):
        manifest["file_sha256"][name] = file_sha(assets.cache / name)
    refresh_tokenizer_identity(assets)
    args = (assets.checkpoint, assets.cache, assets.tokenizer_path, 713)
    if allowed:
        assert len(evaluation.load_inputs(*args)[-1]) == 2
    else:
        with pytest.raises(ValueError, match="heldout index|holdout length"):
            evaluation.load_inputs(*args)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.001", "1.001"])
def test_cli_rejects_bad_threshold_before_io(tmp_path, value):
    args = [arg for name in ("checkpoint", "cache", "tokenizer", "output")
            for arg in ("--" + name, str(tmp_path / name))]
    with pytest.raises(SystemExit) as error:
        evaluation.main(args + ["--confidence-threshold=" + value])
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_fixed_decode_diagnostics_are_independent_and_preserve_continuations(assets):
    base = assets.root / "base"
    original = evaluation.main(small_cli_args(assets, base))
    assert "mode" not in original["decode"] and "denoising" not in original and "calibration" not in original
    for flag in ("--denoise-stats", "--calibration"):
        out = assets.root / flag[2:]
        result = evaluation.main(small_cli_args(assets, out) + [flag])
        assert result["decode"]["mode"] == "fixed" and result["decode"]["confidence_threshold"] is None
        assert result["mask"] == original["mask"]
        assert (out / "continuations.jsonl").read_bytes() == (base / "continuations.jsonl").read_bytes()
        if flag == "--denoise-stats":
            assert "calibration" not in result and result["denoising"]["committed_per_round"] == {"8": 2}
            record = json.loads((out / "denoising.jsonl").read_text())
            assert all(s["eligible"] is None for s in record["trace"])
        else:
            assert "denoising" not in result and not (out / "denoising.jsonl").exists()
            assert result["calibration"]["groups"]["all"]["at_threshold"] is None


@pytest.mark.parametrize("threshold", [0, 1])
def test_cli_threshold_traces_and_calibration(assets, threshold):
    # End at the first token for threshold 0. For threshold 1 also exercise a short second block.
    with torch.no_grad():
        for parameter in assets.model.parameters():
            parameter.zero_()
        assets.model.token_emb.weight.fill_(1)
        assets.model.norm_f.weight.fill_(1)
        assets.model.lm_head.weight[2 + threshold].fill_(0.1)
    torch.save(assets.saved, assets.checkpoint)
    out = assets.root / "threshold"
    args = small_cli_args(assets, out)
    args[args.index("--gen-len") + 1] = "18"
    result = evaluation.main(args + ["--confidence-threshold", str(threshold)])
    assert result == json.loads((out / "summary.json").read_text())
    assert result["decode"]["mode"] == "confidence_threshold"
    assert result["decode"]["confidence_threshold"] == result["calibration"]["confidence_threshold"] == threshold
    assert result["denoising_sha256"] == file_sha(out / "denoising.jsonl")
    row = json.loads((out / "denoising.jsonl").read_text())
    assert row["doc"] == 0 and row["eos"] == (threshold == 0)
    stats = result["denoising"]
    assert stats == evaluation.summarize_denoising([row])
    assert stats["visible_tokens"] == result["continuation"]["mean_tokens"] == row["visible_tokens"]
    above = result["calibration"]["groups"]["all"]["at_threshold"]
    if threshold == 0:
        assert above["coverage"] == 1 and above["count"] == result["mask"]["scores"]["all"]["masked_tokens"]
        assert stats["rounds"] == stats["blocks"] == stats["eos_tokens"] == 1
        assert stats["mean_first_round_committed"] == stats["internal_tokens"] == 16
        assert stats["discarded_after_eos"] == 15 and stats["visible_tokens"] == 0
        assert stats["forced_tokens"] == stats["fallback_rounds"] == 0
    else:
        assert above == dict(count=0, coverage=0, accuracy=None)
        assert stats["rounds"] == stats["fallback_rounds"] == 4
        assert stats["blocks"] == stats["mean_rounds_per_block"] == 2
        assert stats["forced_tokens"] == 14 and stats["committed_per_round"] == {"1": 3, "15": 1}
        assert stats["rounds_per_block"] == {"2": 2} and stats["first_round_committed"] == {"1": 2}
        assert stats["internal_tokens"] == stats["visible_tokens"] == 18


@pytest.mark.parametrize(("options", "committed"), [([], 8), (["--confidence-threshold", "0.9"], 1)])
def test_cli_stops_at_committed_eos_and_replays_legacy_block(assets, monkeypatch, options, committed):
    forwards = []
    original = MiniDLLM.forward

    def first_token_eos(self, ids, t, **kwargs):
        if "key_valid" in kwargs:
            return original(self, ids, t, **kwargs)
        forwards.append(ids.shape[1])
        logits = torch.zeros(*ids.shape, self.config.vocab_size)
        logits[:, :, 3] = 1
        logits[:, 16, 2] = 20
        return logits

    monkeypatch.setattr(MiniDLLM, "forward", first_token_eos)
    results = []
    for early in (True, False):
        out = assets.root / str(early)
        args = small_cli_args(assets, out) + ["--denoise-stats", *options]
        result = evaluation.main(args if early else args + ["--no-early-eos"])
        assert result["decode"]["early_eos"] is early
        assert json.loads((out / "continuations.jsonl").read_text())["generated_ids"] == [2]
        record = json.loads((out / "denoising.jsonl").read_text())
        stats = result["denoising"]
        assert evaluation.summarize_denoising([record]) == stats
        assert stats["rounds"] == len(forwards) == (1 if early else 2)
        assert stats["internal_tokens"] == (committed if early else 16)
        assert stats["visible_tokens"] == 0 and stats["eos_tokens"] == 1
        assert stats["discarded_after_eos"] == stats["internal_tokens"] - 1
        assert stats["skipped_after_eos"] == (16 - committed if early else 0)
        assert ("skipped_after_eos" in record["trace"][0]) is early
        forwards.clear()
        results.append(result)
    assert results[0]["mask"] == results[1]["mask"]
    assert results[0]["continuations_sha256"] == results[1]["continuations_sha256"]


def test_trace_reconciles_skips_short_tail_and_legacy_rounds():
    def step(block, number, remaining, committed, **extra):
        return dict(block=block, step=number, remaining=remaining, committed=committed,
                    eligible=None, fallback=False, forced=0, **extra)

    trace = [step(0, 1, 16, 16), step(1, 1, 7, 0),
             step(1, 2, 7, 2, skipped_after_eos=3), step(1, 3, 2, 1, skipped_after_eos=1)]
    row = dict(trace=trace, visible_tokens=16, eos=True)
    legacy = dict(trace=[step(0, 1, 4, 4)], visible_tokens=4, eos=False)
    stats = evaluation.summarize_denoising([row, legacy])
    assert stats["rounds_per_block"] == {"1": 2, "3": 1}
    assert stats["committed_per_round"]["0"] == 1
    assert stats["internal_tokens"] == 23 and stats["visible_tokens"] == 20
    assert stats["discarded_after_eos"] == 2 and stats["skipped_after_eos"] == 4
    for bad in (trace[:-1], trace[1:], trace + [step(2, 1, 2, 2)], trace[:2] + trace[3:],
                trace[:-1] + [step(1, 3, 3, 2, skipped_after_eos=1)],
                trace[:-1] + [step(1, 3, 2, 1, skipped_after_eos=2)]):
        with pytest.raises(ValueError, match="denoising"):
            evaluation.summarize_denoising([dict(row, trace=bad)])
    with pytest.raises(ValueError, match="denoising"):
        evaluation.summarize_denoising([dict(row, eos=False)])


def test_context_probe_clues_labels_and_equal_weight_per_mask_count():
    docs = [[9] * 31 + [2]] + [[i] * 16 + [i + 10] * 16 for i in (4, 4, 5, 6)]
    data = SimpleNamespace(seed=713, index=[(i * 32, 32) for i in range(5)], tokens=np.array(docs).ravel())
    (x, y, pred, t, valid, blocks), digest = evaluation._context_batch(data, 2, 63)
    assert x.shape == (128, 32) and valid.all()
    assert torch.equal(blocks, (torch.arange(32) // 16).expand_as(x))
    for field in (x[:, 16:], y, pred, t, valid, blocks):
        assert torch.equal(field[::2], field[1::2])
    for i, donor in enumerate((3, 4, 1, 2)):
        order = torch.randperm(16, generator=torch.Generator().manual_seed(714 + i))
        for k in range(1, 17):
            pos = 2 * (i * 16 + k - 1)
            assert y[pos].tolist() == docs[i + 1]
            assert x[pos, :16].tolist() == docs[i + 1][:16]
            assert x[pos + 1, :16].tolist() == docs[donor][:16]
            assert t[pos] == k / 16 and pred[pos].nonzero().flatten().tolist() == sorted((16 + order[:k]).tolist())
    assert torch.equal(x.eq(63), pred)

    class Predictor:
        config = SimpleNamespace(mask_token_id=63)

        def __call__(self, inputs, times, key_valid, block_ids):
            # Predict MASK on the first hidden token and use the prefix everywhere else.
            assert len(inputs) <= 13
            first = inputs.eq(63).cumsum(1) == 1
            ids = torch.where(first, 63, inputs[:, :1] + 10)
            return torch.nn.functional.one_hot(ids, 64).float() * 3

    probe = evaluation.evaluate_context_probe(Predictor(), data, 2, 13, "cpu")
    assert probe["inputs_sha256"] == digest
    assert probe["documents"] == 4 and probe["windows_per_condition"] == 64
    assert probe["masked_tokens_per_condition"] == 4 * 136
    assert [row["k"] for row in probe["by_k"]] == list(range(1, 17))
    for row in probe["by_k"]:
        expected = (row["k"] - 1) / row["k"]
        assert row["top1"] == row["top1_gain"] == expected and row["mismatch_top1"] == 0
        assert row["raw_mask_rate"] == row["mismatch_raw_mask_rate"] == 1 / row["k"]
        assert row["ce_gain"] == pytest.approx(3 * expected, abs=1e-6)
    for key, value in probe["mean"].items():
        assert value == pytest.approx(sum(row[key] for row in probe["by_k"]) / 16)
    data.index = data.index[:3]
    with pytest.raises(ValueError, match="distinct prefix"):
        evaluation._context_batch(data, 2, 63)


def test_context_probe_cli_is_optional_and_independent_of_generation_cap(assets):
    out = assets.root / "probe"
    args = small_cli_args(assets, out) + ["--context-probe", "--seed", "123", "--precision", "bf16"]
    with pytest.raises(ValueError, match="two documents"):
        evaluation.main(args)
    assert not out.exists() and not (assets.root / "probe.partial").exists()
    # Split the first 64-token body into two eligible documents without changing the tokens.
    path = assets.cache / "holdout.index"
    index = np.fromfile(path, dtype=INDEX_DTYPE)
    np.concatenate((np.array([(0, 32), (32, 33)], dtype=INDEX_DTYPE), index[1:])).tofile(path)
    manifest = assets.saved["manifest"]
    manifest["eval_rows"] = manifest["stats"]["holdout"] = 4
    manifest["file_sha256"][path.name] = file_sha(path)
    (assets.cache / "manifest.json").write_text(json.dumps(manifest))
    torch.save(assets.saved, assets.checkpoint)
    result = evaluation.main(args)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["selection"]["evaluated_documents"] == 1
    probe = result["context_probe"]
    assert probe["documents"] == 2 and probe["seed"] == 123 and probe["precision"] == "fp32"
    data = evaluation.load_inputs(assets.checkpoint, assets.cache, assets.tokenizer_path, 123)[-1]
    expected = evaluation.evaluate_context_probe(assets.model, data, 2, 7, "cpu")
    assert probe["inputs_sha256"] == expected["inputs_sha256"]
    assert probe["mean"] == pytest.approx(expected["mean"], abs=1e-6)


def test_cli_accepts_only_appended_synthetic_mask_and_renders_it(assets):
    backend = Tokenizer(models.WordLevel(vocab={f"w{i}": i for i in range(63)}, unk_token="w0"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="w2", unk_token="w0")
    tokenizer.save_pretrained(assets.tokenizer_path)
    assert len(tokenizer) == 63 and tokenizer.mask_token_id is None
    # The raw argmax is always MASK, even though generation suppresses this token.
    with torch.no_grad():
        for parameter in assets.model.parameters():
            parameter.zero_()
        assets.model.token_emb.weight.fill_(1)
        assets.model.norm_f.weight.fill_(1)
        assets.model.lm_head.weight[63].fill_(1)
    assets.saved["model_state_dict"] = assets.model.state_dict()
    refresh_tokenizer_identity(assets)
    output = assets.root / "synthetic-mask"
    result = evaluation.main(small_cli_args(assets, output))
    row = json.loads((output / "continuations.jsonl").read_text().splitlines()[0])
    assert result["metadata"]["synthetic_mask_token"] is True
    assert result["mask"]["scores"]["all"]["raw_mask_rate"] == 1.0
    assert result["mask"]["scores"]["all"]["top1_accuracy"] == 0.0
    assert result["mask"]["scores"]["all"]["eos_false_positives"] == 0
    assert result["continuation"]["generated_mask_tokens"] == 0
    assert 63 not in row["generated_ids"]
    assert evaluation.render_tokens(tokenizer, [63] * 16, 63) == "[MASK:63]" * 16
    cfg = SimpleNamespace(**assets.saved["config"])
    cfg.mask_token_id = 62
    with pytest.raises(ValueError, match="MASK differs"):
        evaluation.validate_tokenizer(tokenizer, cfg, 2)
    cfg.mask_token_id, cfg.vocab_size = 63, 65
    with pytest.raises(ValueError, match="MASK differs"):
        evaluation.validate_tokenizer(tokenizer, cfg, 2)


def test_registered_mask_must_match_checkpoint(assets):
    assets.tokenizer.mask_token = "w62"
    with pytest.raises(ValueError, match="MASK differs"):
        evaluation.validate_tokenizer(assets.tokenizer, assets.model.config, 2)


def test_local_custom_tokenizer_requires_explicit_trust_and_verified_identity(assets, monkeypatch):
    from transformers import dynamic_module_utils

    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(assets.root / "modules"))
    source = assets.tokenizer_path / "tokenization_tiny.py"
    source.write_text("from transformers import PreTrainedTokenizerFast\n"
                      "class TinyLocalTokenizer(PreTrainedTokenizerFast):\n"
                      "    pass\n")
    path = assets.tokenizer_path / "tokenizer_config.json"
    settings = json.loads(path.read_text())
    settings.update(tokenizer_class="TinyLocalTokenizer",
                    auto_map={"AutoTokenizer": [None, "tokenization_tiny.TinyLocalTokenizer"]})
    path.write_text(json.dumps(settings))
    refresh_tokenizer_identity(assets)
    output = assets.root / "trusted-tokenizer"
    args = small_cli_args(assets, output)
    with pytest.raises(ValueError, match="trust_remote_code"):
        evaluation.main(args)
    assert not output.exists()
    result = evaluation.main(args + ["--trust-tokenizer-code"])
    assert result["status"] == "complete"
    assert result["metadata"]["trust_tokenizer_code"] is True
    assert result["metadata"]["synthetic_mask_token"] is False
    assert result["metadata"]["tokenizer_sha256"] == tokenizer_sha(assets.tokenizer_path)
    source.write_text(source.read_text() + "# changed after cache creation\n")
    with pytest.raises(ValueError, match="tokenizer identity differs"):
        evaluation.main(small_cli_args(assets, assets.root / "changed-code") + ["--trust-tokenizer-code"])
