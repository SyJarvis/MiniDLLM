import copy
import pytest
import torch

from minidllm import pretrain as trainer
from pretrain_resume_worker import (TRAIN_DOCUMENTS, assert_same, compare_optimizer_state,
                                    run_acceptance, stage_args, tiny_cfg)


@pytest.fixture(scope="module")
def accepted_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("pretrain-resume") / "fixture"
    run_acceptance(root)
    return root


def test_stochastic_model_resume_matches_uninterrupted_training(accepted_run):
    assert (accepted_run / "result.json").is_file()
    saved = torch.load(accepted_run / "stopped.step2", weights_only=False)
    assert saved["schedule"]["lr_schedule"] == "linear_warmup_cosine"
    assert saved["schedule"]["min_lr_ratio"] == 0.1
    assert saved["schedule"]["grad_clip"] == 1.0


@pytest.mark.parametrize("objective", [trainer.visible_recovery.OBJECTIVE, trainer.repetition.OBJECTIVE])
def test_auxiliary_counts_and_weights_survive_resume(tmp_path, objective):
    run_acceptance(tmp_path / "fixture", objective=objective, check_io_failure=False)


@pytest.mark.parametrize("change", [
    "format", "kind", "cursor", "step", "architecture", "world", "tokenizer", "rng", "rng_contents",
    "legacy_schedule", "lr_floor", "counts", "optimizer", "optimizer_empty", "optimizer_partial", "optimizer_moment", "optimizer_step", "weights",
])
def test_rejects_invalid_or_incompatible_step_checkpoint(accepted_run, change):
    saved = torch.load(accepted_run / "stopped.step2", map_location="cpu", weights_only=False)
    cfg, schedule, manifest = (copy.deepcopy(saved[key]) for key in ("config", "schedule", "manifest"))
    if change == "format":
        saved["format_version"] = 1
    elif change == "kind":
        saved["checkpoint_kind"] = "sft_step"
    elif change == "cursor":
        saved["sample_cursor"] += 1
    elif change == "step":
        saved["step"] += 1
    elif change == "architecture":
        cfg["partial_rotary_factor"] = 1.0
    elif change == "world":
        schedule["world_size"] = 2
    elif change == "legacy_schedule":
        saved["schedule"].pop("lr_schedule")
        saved["schedule"].pop("min_lr_ratio")
    elif change == "lr_floor":
        saved["schedule"]["min_lr_ratio"] = 0.0
    elif change == "tokenizer":
        manifest["tokenizer_sha256"] = "different"
    elif change == "rng":
        saved["rng_states"] = []
    elif change == "rng_contents":
        saved["rng_states"][0]["cpu"] = torch.tensor([1])
    elif change == "counts":
        saved["rank_auxiliary_counts"] = []
    elif change == "optimizer":
        del saved["optimizer_state_dict"]
    elif change == "optimizer_empty":
        saved["optimizer_state_dict"]["state"].clear()
    elif change == "optimizer_partial":
        saved["optimizer_state_dict"]["state"].pop(next(iter(saved["optimizer_state_dict"]["state"])))
    elif change == "optimizer_moment":
        next(iter(saved["optimizer_state_dict"]["state"].values())).pop("exp_avg")
    elif change == "optimizer_step":
        next(iter(saved["optimizer_state_dict"]["state"].values()))["step"] = torch.tensor(0.0)
    else:
        del saved["model_state_dict"]
    with pytest.raises(ValueError):
        trainer.validate_step_resume(saved, cfg, schedule, manifest, 1, TRAIN_DOCUMENTS * 2, torch.device("cpu"))


def test_resume_requires_new_output_prefix_and_preserves_source(accepted_run, monkeypatch):
    saved = torch.load(accepted_run / "stopped.step2", weights_only=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(trainer, "config_800m", tiny_cfg)
    monkeypatch.setattr(trainer, "TRAIN_ROWS", TRAIN_DOCUMENTS)
    monkeypatch.setattr(trainer, "TOTAL_ROWS", saved["manifest"]["total_rows"])
    with pytest.raises((SystemExit, ValueError, FileExistsError)):
        trainer.main(stage_args(accepted_run, "stopped", saved["manifest"]) +
                     ["--resume", str(accepted_run / "stopped.step2")])
    assert (accepted_run / "stopped.step2").is_file()


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("windows", [64, 65, 66, 70, 73, 129])
def test_seek_matches_uninterrupted_batches_including_merged_tail(world, windows):
    for rank in range(world):
        original = list(trainer.batches(range(windows), 13, 0, rank, world, 16, 1))
        cursor = 0
        for number, (group, final, indices) in enumerate(original):
            if final:
                cursor += group
                actual = list(trainer.batches(range(windows), 13, 0, rank, world, 16, 1,
                                              start_cursor=cursor))
                assert actual == original[number + 1:]


@pytest.mark.parametrize("cursor", [True, -1, 1, 64, 71])
def test_seek_rejects_partial_or_nonexistent_update_boundaries(cursor):
    with pytest.raises(ValueError):
        list(trainer.batches(range(70), 0, 0, 0, 8, 16, 1, start_cursor=cursor))


def test_completed_legacy_epoch_can_keep_its_periodic_prefix(tmp_path):
    out = tmp_path / "model.pt"
    for suffix in (".epoch1", ".step1", ".step2"):
        (tmp_path / (out.name + suffix)).write_text("existing checkpoint")
    trainer.protect_outputs(str(out), 2, allow_previous_steps=2)
    with pytest.raises(ValueError, match="new output prefix"):
        trainer.protect_outputs(str(out), 1, resume=str(out) + ".step2")
    (tmp_path / "model.pt.step3").write_text("unexpected future checkpoint")
    with pytest.raises(FileExistsError, match="periodic checkpoints"):
        trainer.protect_outputs(str(out), 2, allow_previous_steps=2)


def optimizer_fixture(moment):
    return dict(param_groups=[dict(params=[0], lr=0.01)],
                state={0: dict(step=torch.tensor(3.0), exp_avg=moment, exp_avg_sq=torch.ones_like(moment))})


def test_nccl_moment_bound_accepts_measured_scale_roundoff_only():
    value = torch.tensor([0.5, -0.25])
    candidate = torch.nextafter(value, torch.full_like(value, float("inf")))
    report = compare_optimizer_state(optimizer_fixture(value), optimizer_fixture(candidate), 8, "nccl")
    assert not report["exact"] and report["within_bound"]
    moment = report["moments"][0]
    assert 0 < moment["max_abs_diff"] <= moment["bound"]
    assert moment["bound"] == 8 * torch.finfo(torch.float32).eps * candidate.abs().max().item()


@pytest.mark.parametrize("case", ["outside_bound", "zero_reference", "nonfinite", "dtype", "shape", "step"])
def test_nccl_moment_bound_rejects_real_state_errors(case):
    value = torch.tensor([0.5, -0.25])
    left, right = optimizer_fixture(value), optimizer_fixture(value.clone())
    if case == "outside_bound":
        right["state"][0]["exp_avg"] *= 1 + 32 * torch.finfo(torch.float32).eps
    elif case == "zero_reference":
        left["state"][0]["exp_avg"].zero_()
        right["state"][0]["exp_avg"].fill_(1e-30)
    elif case == "nonfinite":
        left["state"][0]["exp_avg"][0] = right["state"][0]["exp_avg"][0] = float("inf")
    elif case == "dtype":
        right["state"][0]["exp_avg"] = right["state"][0]["exp_avg"].double()
    elif case == "shape":
        right["state"][0]["exp_avg"] = right["state"][0]["exp_avg"].reshape(1, 2)
    else:
        right["state"][0]["step"] += 1
    with pytest.raises(AssertionError):
        compare_optimizer_state(left, right, 8, "nccl")


@pytest.mark.parametrize("world,backend", [(1, "nccl"), (1, "gloo"), (8, "gloo")])
def test_single_rank_and_cpu_optimizer_remain_exact(world, backend):
    value = torch.tensor([0.5])
    candidate = torch.nextafter(value, torch.full_like(value, float("inf")))
    with pytest.raises(AssertionError):
        compare_optimizer_state(optimizer_fixture(value), optimizer_fixture(candidate), world, backend)


def test_model_weights_still_require_exact_values():
    value = torch.tensor([0.5])
    candidate = torch.nextafter(value, torch.full_like(value, float("inf")))
    with pytest.raises(AssertionError):
        assert_same({"model_state_dict": {"weight": value}}, {"model_state_dict": {"weight": candidate}})
