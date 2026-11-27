import copy
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from minidllm import sft as trainer
from sft_extend_worker import run_acceptance, tiny_cfg
from sft_resume_worker import assert_same


@pytest.fixture(scope="module")
def completed_extension(tmp_path_factory):
    return run_acceptance(tmp_path_factory.mktemp("extension-parent") / "run")


def source_inputs(root):
    path = root / "bounded.step2"
    saved = torch.load(path, weights_only=True)
    args = SimpleNamespace(**saved["sft_settings"])
    args.sft_steps, args.stage_steps = None, None
    args.extend_to_epoch, args.eval_every = str(path), 2
    return saved, args, tiny_cfg(), saved["manifest"], saved["init_sha256"], trainer.file_sha(path), 1, 13


def test_full_epoch_extension_stochastic_handoff_and_resume(completed_extension):
    final = torch.load(completed_extension / "extended", weights_only=True)
    assert final["step"] == 7 and final["epoch"] == 1 and final["sample_cursor"] == 0
    assert final["initialization"] == "sft_full_epoch_continuation"
    assert final["resume_contract"]["lr_schedule"] == "constant_after_sft"
    assert final["resume_contract"]["extension"]["source_sample_cursor"] == 4


def test_extension_contract_is_explicit_and_does_not_rewrite_source(completed_extension):
    inputs = source_inputs(completed_extension)
    before = copy.deepcopy(inputs[0])
    contract = trainer.extension_contract(*inputs)
    assert_same(before, inputs[0])
    assert contract["total_steps"] == 7 and "sft_steps" not in contract
    assert contract["eval_every"] == 2
    assert contract["extension"] == dict(version=1, source_sha256=inputs[5],
        source_contract=before["resume_contract"], source_step=2, source_epoch=0,
        source_sample_cursor=4, fixed_lr=.001, target_samples=13, target_step=7)
    # A completed bounded source is not an ordinary resume of a new horizon.
    with pytest.raises(ValueError, match="schedule|mismatch"):
        trainer.validate_resume(inputs[0], contract, 13)


@pytest.mark.parametrize("field,value", [
    ("format_version", 1), ("step", 1), ("epoch", 1), ("sample_cursor", 3),
    ("sample_cursor", 13), ("config", {}), ("cache_fingerprint", "wrong"),
    ("init_sha256", "wrong"), ("eval_loss", None), ("eval_loss", float("nan")),
    ("rng_states", []), ("manifest", {}),
])
def test_extension_rejects_incomplete_or_mismatched_parent(completed_extension, field, value):
    inputs = list(source_inputs(completed_extension))
    inputs[0][field] = value
    with pytest.raises(ValueError):
        trainer.extension_contract(*inputs)


@pytest.mark.parametrize("field,value", [
    ("lr", .02), ("warmup_steps", 0), ("seed", 18), ("global_batch_size", 3),
    ("epochs", 2), ("attention_mode", "full"), ("tail_mode", "native"),
    ("short_answer_every", 2),
])
def test_extension_does_not_silently_change_original_recipe(completed_extension, field, value):
    inputs = source_inputs(completed_extension)
    setattr(inputs[1], field, value)
    with pytest.raises(ValueError):
        trainer.extension_contract(*inputs)


@pytest.mark.parametrize("lr", [0., .01, float("nan"), float("inf")])
def test_extension_requires_saved_optimizer_at_old_floor(completed_extension, lr):
    inputs = source_inputs(completed_extension)
    inputs[0]["optimizer_state_dict"]["param_groups"][0]["lr"] = lr
    with pytest.raises(ValueError, match="floor"):
        trainer.extension_contract(*inputs)


@pytest.mark.parametrize("change", ["eval_every", "fixed_lr", "source_sha", "target_samples"])
def test_extended_resume_rejects_contract_drift(completed_extension, change):
    saved = torch.load(completed_extension / "extended.step5", weights_only=True)
    contract = copy.deepcopy(saved["resume_contract"])
    if change == "eval_every":
        contract[change] = 3
    else:
        key = {"source_sha": "source_sha256"}.get(change, change)
        contract["extension"][key] = "different" if change == "source_sha" else 999
    with pytest.raises(ValueError, match="mismatch"):
        trainer.validate_resume(saved, contract, 13)


@pytest.mark.parametrize("options", [
    ["--max_steps", "3"], ["--pilot_steps", "3"], ["--epochs", "2"],
    ["--sft_steps", "3"], ["--stage_steps", "3"], ["--eval_every", "-1"],
])
def test_extension_cli_cannot_silently_truncate_or_change_horizon(tmp_path, options):
    argv = ["--mode", "train", "--cache", str(tmp_path), "--extend_to_epoch", "source",
            "--epochs", "1", "--max_seq_len", "1024", "--attention_mode", "block_causal",
            "--tail_mode", "fixed_visible"]
    with mock.patch.object(trainer, "check_cache") as cache:
        with pytest.raises(SystemExit):
            trainer.main(argv + options)
        cache.assert_not_called()


def test_periodic_eval_is_not_implicitly_enabled_for_legacy_training(tmp_path):
    with mock.patch.object(trainer, "check_cache") as cache:
        with pytest.raises(SystemExit):
            trainer.main(["--mode", "train", "--cache", str(tmp_path), "--eval_every", "2"])
        cache.assert_not_called()


def test_actual_epoch_geometry_includes_last_partial_global_batch():
    samples, global_batch, already_seen = 123306213, 128, 1280000
    assert math.ceil(samples / global_batch) == 963330
    assert samples % global_batch == 101
    assert math.ceil(samples / global_batch) - already_seen // global_batch == 953330
