from unittest import mock

import pytest
import torch

from minidllm import sft as trainer
from sft_resume_worker import run_acceptance
from test_sft_trainer import tiny_cfg


def valid_resume():
    cfg = tiny_cfg()
    args = type("Args", (), dict(epochs=2, batch_size=2, global_batch_size=5,
                lr=.01, warmup_steps=1, weight_decay=.01, grad_clip=1.,
                precision="fp32", device="cpu", seed=17))()
    contract = trainer.resume_contract(args, cfg, {"fingerprint": "cache"}, "init", 1, 6)
    state = dict(model_version="v3-blockwise-800m-sft", format_version=2,
                 resume_contract=contract, epoch=0, sample_cursor=5, step=1,
                 model_state_dict={}, optimizer_state_dict={}, rng_states=[trainer.capture_rng("cpu")])
    return state, contract


def test_stochastic_resume_end_to_end(tmp_path):
    run_acceptance(tmp_path / "acceptance")


@pytest.mark.parametrize("key,value", [
    ("world_size", 2), ("precision", "bf16"), ("batch_size", 1),
    ("global_batch_size", 10), ("epochs", 3), ("total_steps", 9),
    ("seed", 18), ("lr", .02), ("warmup_steps", 2), ("weight_decay", 0),
    ("grad_clip", 2), ("cache_fingerprint", "other"), ("init_sha256", "other"),
    ("device", "cuda"), ("config", {}),
])
def test_resume_strict_contract(key, value):
    saved, contract = valid_resume()
    saved["resume_contract"] = dict(contract, **{key: value})
    with pytest.raises(ValueError, match="mismatch"):
        trainer.validate_resume(saved, contract, 11)


def test_legacy_attention_uses_full_and_rejects_block_causal():
    saved, full = valid_resume()
    legacy = dict(full)
    del legacy["attention_mode"]
    saved["resume_contract"] = legacy
    trainer.validate_resume(saved, full, 11)
    block = dict(full, attention_mode="block_causal")
    with pytest.raises(ValueError, match="mismatch"):
        trainer.validate_resume(saved, block, 11)
    with pytest.raises(ValueError, match="mismatch"):
        trainer.validate_resume(dict(saved, resume_contract=block), full, 11)


def test_legacy_tail_is_native_and_matched_modes_cannot_be_interchanged():
    saved, legacy = valid_resume()
    assert "tail_mode" not in legacy
    native = dict(legacy, tail_mode="native")
    trainer.validate_resume(dict(saved, resume_contract=legacy), native, 11)
    trainer.validate_resume(dict(saved, resume_contract=native), legacy, 11)
    cropped = dict(native, tail_mode="cropped_matched")
    fixed = dict(native, tail_mode="fixed_visible")
    for old, new in [(legacy, cropped), (legacy, fixed), (cropped, fixed), (fixed, cropped)]:
        with pytest.raises(ValueError, match="mismatch"):
            trainer.validate_resume(dict(saved, resume_contract=old), new, 11)


def test_legacy_fixed_tail_preserves_sampling_across_resume():
    saved, contract = valid_resume()
    legacy = dict(contract, tail_mode="fixed_visible", attention_mode="block_causal")
    explicit_default = dict(legacy, short_answer_every=0)
    active = dict(legacy, short_answer_every=32)
    for old, new in [(legacy, explicit_default), (explicit_default, legacy), (active, active)]:
        trainer.validate_resume(dict(saved, resume_contract=old), new, 11)
    for old, new in [(legacy, active), (active, legacy), (active, dict(active, short_answer_every=16))]:
        with pytest.raises(ValueError, match="mismatch"):
            trainer.validate_resume(dict(saved, resume_contract=old), new, 11)


@pytest.mark.parametrize("changes", [
    {"format_version": 1}, {"model_version": "v3-blockwise-800m"},
    {"epoch": -1}, {"epoch": 3}, {"sample_cursor": 4}, {"sample_cursor": 12},
    {"step": 2}, {"step": True}, {"epoch": 2, "sample_cursor": 5, "step": 7},
    {"rng_states": []}, {"rng_states": [{}]},
    {"rng_states": [{"python": (), "torch": torch.zeros(2), "numpy": (), "cuda": None}]},
])
def test_resume_invalid_state(changes):
    saved, contract = valid_resume()
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        trainer.validate_resume(saved | changes, contract, 11)


def test_resume_boundary_cursors():
    saved, contract = valid_resume()
    for epoch, cursor, step in ((0, 11, 3), (1, 0, 3), (1, 11, 6), (2, 0, 6)):
        trainer.validate_resume(saved | dict(epoch=epoch, sample_cursor=cursor, step=step), contract, 11)


def test_rng_roundtrip_is_weights_only_safe(tmp_path):
    state = trainer.capture_rng("cpu")
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    expected = (torch.rand(4), trainer.random.random(), trainer.np.random.random())
    trainer.restore_rng(torch.load(path, weights_only=True), "cpu")
    actual = (torch.rand(4), trainer.random.random(), trainer.np.random.random())
    assert torch.equal(expected[0], actual[0])
    assert expected[1:] == actual[1:]


def test_output_prefix_and_source_protection(tmp_path):
    source = tmp_path / "old.pt.step1"
    source.touch()
    for out in (tmp_path / "old.pt", source, source / "nested"):
        with pytest.raises(ValueError, match="new output prefix"):
            trainer.protect_outputs(tmp_path / "init", out, 2, tmp_path / "cache", source)
    trainer.protect_outputs(tmp_path / "init", tmp_path / "new.pt", 2, tmp_path / "cache", source)
    (tmp_path / "new.pt.step99").touch()
    with pytest.raises(FileExistsError, match="periodic"):
        trainer.protect_outputs(tmp_path / "init", tmp_path / "new.pt", 2, tmp_path / "cache", source)


@pytest.mark.parametrize("option", ["--save_every", "--keep_last"])
def test_positive_checkpoint_options(tmp_path, option):
    with mock.patch.object(trainer, "check_cache") as check:
        with pytest.raises(SystemExit):
            trainer.main(["--mode", "train", "--cache", str(tmp_path), option, "0"])
        check.assert_not_called()


def test_failed_atomic_save_does_not_prune_prior_checkpoints(tmp_path):
    # The real acceptance worker injects IO failure and verifies error propagation;
    # atomic publication itself must also preserve an existing destination.
    path = tmp_path / "existing.pt"
    trainer.atomic_new_save({"step": 1}, str(path))
    with pytest.raises(FileExistsError):
        trainer.atomic_new_save({"step": 2}, str(path))
    assert torch.load(path, weights_only=True)["step"] == 1
    assert not list(tmp_path.glob("*.partial.*"))


def test_checkpoint_defaults_reach_training(tmp_path):
    from test_sft_data import dialogue, make_cache
    cache, _, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    argv = ["--mode", "train", "--cache", str(cache),
            "--init", str(tmp_path / "init"), "--out", str(tmp_path / "out"),
            "--epochs", "1", "--batch_size", "2", "--global_batch_size", "5",
            "--lr", ".01", "--warmup_steps", "1", "--weight_decay", "0",
            "--grad_clip", "1", "--precision", "fp32", "--device", "cpu", "--seed", "17"]
    with mock.patch.object(trainer, "run_training") as run:
        trainer.main(argv)
        args = run.call_args.args[0]
        assert args.save_every == 1000 and args.keep_last == 3 and args.resume is None and args.tail_mode == "native"


def test_wandb_stochastic_resume_rng_neutral(tmp_path):
    run_acceptance(tmp_path / "wandb-acceptance", fake_wandb=True)


def test_wandb_missing_sdk_and_log_failure_restore_rng():
    import sys
    from types import SimpleNamespace
    from sft_resume_worker import assert_same
    args = SimpleNamespace(device="cpu", wandb_mode="offline", wandb_dir=None,
                           wandb_project="test", wandb_name="test", resume=None, out="new")
    before = trainer.capture_rng("cpu")
    with mock.patch.dict(sys.modules, {"wandb": None}):
        with pytest.raises(RuntimeError, match="rank0 W&B failed"):
            trainer.WandbLogger(args, {})
    assert_same(before, trainer.capture_rng("cpu"))
    logger = trainer.WandbLogger(SimpleNamespace(device="cpu", wandb_mode="disabled"), {})
    logger.enabled = True
    def fail():
        trainer.random.random()
        trainer.np.random.random()
        torch.rand(3)
        raise OSError("injected SDK error")
    with pytest.raises(RuntimeError, match="injected SDK error"):
        logger.call(fail)
    assert_same(before, trainer.capture_rng("cpu"))


@pytest.mark.parametrize("argv", [
    ["--wandb_mode", "offline"],
    ["--wandb_mode", "online", "--wandb_project", "test"],
])
def test_wandb_cli_requires_train_and_project(tmp_path, argv):
    with mock.patch.object(trainer, "check_cache") as check:
        with pytest.raises(SystemExit):
            trainer.main(["--mode", "check", "--cache", str(tmp_path)] + argv)
        check.assert_not_called()
