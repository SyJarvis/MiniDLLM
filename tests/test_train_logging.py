"""V4 logging and live evaluation contract, with no SDK or network dependency."""

from datetime import timedelta
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

from minidllm import pretrain as trainer, train_logging as v4_logging
from resume_helpers import assert_same
from test_pretrain import _read, _run, run_dir


def _offline(root, name):
    return ["--wandb_mode", "offline", "--wandb_project", "test", "--wandb_entity", "team",
            "--wandb_name", name, "--wandb_dir", str(root / "tracking"),
            "--metrics_jsonl", str(root / "metrics" / f"{name}.jsonl")]


def _rows(root, name):
    return [json.loads(line) for line in (root / "metrics" / f"{name}.jsonl").read_text().splitlines()]


def _consume_rng():
    random.random()
    np.random.random()
    torch.rand(1)


def _sdk(root, fault=None):
    sdk = SimpleNamespace(Settings=SimpleNamespace, runs=[])

    def init(**options):
        _consume_rng()
        run = SimpleNamespace(offline=fault != "online", settings=SimpleNamespace(mode=options["mode"]),
                              id=options["id"], dir=str(Path(options["dir"]) / options["id"]),
                              rows=[], exits=[], options=options)
        sdk.runs.append(run)

        def log(values, *, step, commit):
            _consume_rng()
            assert commit is True and _rows(root, options["name"])[-1]["step"] == step
            run.rows.append((step, values))
            if fault == "log":
                raise OSError("injected write error")

        def finish(*, exit_code):
            _consume_rng()
            run.exits.append(exit_code)
            if fault == "finish":
                raise OSError("injected shutdown error")

        run.log, run.finish = log, finish
        return run

    sdk.init = init
    return sdk


def test_offline_resume_metrics_and_rng(run_dir, capsys):
    with patch.dict(sys.modules, {"wandb": None}):
        _run(run_dir, "baseline", dropout=0.15)
    capsys.readouterr()
    sdk = _sdk(run_dir)
    with patch.dict(sys.modules, {"wandb": sdk}):
        _run(run_dir, "logged", *_offline(run_dir, "logged"), dropout=0.15)
        output = capsys.readouterr().out
        _run(run_dir, "stop", *_offline(run_dir, "stop"), "--stop_after_steps", "1", dropout=0.15)
        _run(run_dir, "resume", *_offline(run_dir, "resume"), "--resume", str(run_dir / "stop.step1"),
             dropout=0.15)
    baseline = _read(run_dir / "baseline.epoch1")
    assert_same(baseline, _read(run_dir / "logged.epoch1"))
    assert_same(baseline, _read(run_dir / "resume.epoch1"))
    assert_same(_read(run_dir / "baseline.step1"), _read(run_dir / "stop.step1"))
    run, stop, resumed = sdk.runs
    assert len({run.id, stop.id, resumed.id}) == 3
    assert all(r.exits == [0] for r in sdk.runs)
    assert f"[wandb] mode=offline id={run.id} dir={run.dir}" in output
    assert [s for s, _ in resumed.rows] == [2, 3]
    assert resumed.options["config"]["start_step"] == 1
    assert len(stop.rows) == 1
    assert run.options["mode"] == "offline" and run.options["save_code"] is False
    assert run.options["entity"] == "team" and run.options["project"] == "test"
    settings = run.options["settings"]
    assert settings.console == "off" and settings.disable_git and settings.disable_code
    assert settings.x_disable_meta and settings.x_disable_stats
    config = resumed.options["config"]
    assert config["schedule"] == baseline["schedule"] and config["model"] == baseline["config"]
    assert config["permutation_sha256"] == baseline["permutation_sha256"]
    assert str(run_dir) not in json.dumps(config)
    rows = _rows(run_dir, "logged")
    assert rows == [json.loads(line[7:]) for line in output.splitlines() if line.startswith("[step] ")]
    assert [s for s, _ in run.rows] == [1, 2, 3] == [row["step"] for row in rows]
    for (step, values), row in zip(run.rows, rows):
        assert values["train/loss"] == row["ce"]
        assert values["train/total_input_tokens"] == row["totals"]["input_tokens"]
        assert values["train/total_supervised_tokens"] == row["totals"]["supervised_tokens"]
        assert values["train/clipped"] == int(row["grad_norm"] > 1)
    assert run.rows[-1][1]["train/progress"] == 1


def test_exclusive_jsonl_without_sdk(run_dir):
    path = run_dir / "steps.jsonl"
    with patch.dict(sys.modules, {"wandb": None}):
        _run(run_dir, "json", "--metrics_jsonl", str(path))
    saved = path.read_bytes()
    assert len(saved.splitlines()) == 3
    with pytest.raises(RuntimeError, match="FileExistsError"):
        _run(run_dir, "occupied", "--metrics_jsonl", str(path))
    assert path.read_bytes() == saved
    with pytest.raises(RuntimeError, match="conflicts"):
        _run(run_dir, "collision", "--metrics_jsonl", str(run_dir / "collision.step1"))


@pytest.mark.parametrize("extra", [
    ["--wandb_mode", "online"], ["--wandb_mode", "offline"],
    ["--wandb_mode", "offline", "--wandb_project", "p", "--wandb_dir", "dir", "--wandb_entity", " "],
])
def test_invalid_logging_options_rejected_before_device_setup(extra):
    with pytest.raises(SystemExit):
        trainer.main(["--out", "unused", "--cache", "unused", *extra])


@pytest.mark.parametrize(("fault", "message"), [
    ("online", "fresh offline run"), ("log", "injected write error"),
    ("finish", "injected shutdown error"),
])
def test_failures_close_once(run_dir, fault, message):
    sdk = _sdk(run_dir, fault)
    with patch.dict(sys.modules, {"wandb": sdk}):
        with pytest.raises(RuntimeError, match=message):
            _run(run_dir, "failed", *_offline(run_dir, "failed"), "--stop_after_steps", "1")
    assert sdk.runs[0].exits == [0 if fault == "finish" else 1]


def test_unwind_does_not_start_a_collective(run_dir):
    args = SimpleNamespace(wandb_mode="disabled", metrics_jsonl=str(run_dir / "metrics.jsonl"),
                           out=str(run_dir / "model"))
    with patch.object(v4_logging, "rank0_call", wraps=v4_logging.rank0_call) as collect:
        with pytest.raises(RuntimeError, match="local failure"):
            with v4_logging.training_log(args, {}, 0, "cpu"):
                raise RuntimeError("local failure")
        assert collect.call_count == 1  # Initialization only.


def _ddp_logging(rank, root):
    dist.init_process_group("gloo", init_method=(root / "logging").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        for fault in (None, "log"):
            name = fault or "success"
            sdk = _sdk(root, fault)
            with patch.dict(sys.modules, {"wandb": sdk}):
                if fault:
                    with pytest.raises(RuntimeError, match="injected write error"):
                        _run(root, name, *_offline(root, name))
                else:
                    _run(root, name, *_offline(root, name))
                assert len(sdk.runs) == int(rank == 0)
                if rank == 0:
                    assert sdk.runs[0].exits == [int(bool(fault))]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a local Gloo process group")
def test_ddp_rank_zero_writes_and_propagates_errors(run_dir):
    torch.multiprocessing.spawn(_ddp_logging, args=(run_dir,), nprocs=2, join=True)
    assert [row["step"] for row in _rows(run_dir, "success")] == [1, 2, 3]
    assert not (run_dir / "log.step1").exists()
