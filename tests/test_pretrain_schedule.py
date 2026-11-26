"""Pretraining recipe endpoints and update-boundary regression coverage."""

import argparse
import math
from unittest import mock

import pytest
import torch

from minidllm import pretrain as trainer
from minidllm import sft
from minidllm.training import lr_at
from test_pretrain import TinyModel, make_controlled_cache


def test_pretrain_defaults():
    original = argparse.ArgumentParser.parse_args
    captured = []

    class Parsed(Exception):
        pass

    def parse(parser, *args, **kwargs):
        captured.append(original(parser, *args, **kwargs))
        raise Parsed

    with mock.patch.object(argparse.ArgumentParser, "parse_args", new=parse), pytest.raises(Parsed):
        trainer.main(["--mode", "train", "--cache", "unused"])
    args = captured[0]
    assert (args.lr, args.grad_clip, args.warmup_steps) == (5e-4, 1.0, 200)


@pytest.mark.parametrize("warmup", [0, 200])
def test_pretrain_cosine_endpoints_and_monotonicity(warmup):
    peak, horizon = 5e-4, 1000
    values = [lr_at(step, peak, warmup, horizon, min_lr_ratio=0.1) for step in range(horizon + 5)]
    if warmup:
        assert values[0] == peak / warmup
        assert values[warmup - 1] == peak
        assert all(left < right for left, right in zip(values[:warmup - 1], values[1:warmup]))
    else:
        assert values[0] == peak
    decay = values[max(0, warmup - 1):]
    assert all(left >= right for left, right in zip(decay, decay[1:]))
    assert values[horizon - 1:] == [5e-5] * 6
    assert all(5e-5 <= value <= peak for value in values[warmup:])


@pytest.mark.parametrize("warmup", [0, 200])
def test_legacy_four_argument_schedule_is_unchanged(warmup):
    assert sft.lr_at is lr_at
    peak, horizon = 1e-5, 1000
    for step in range(horizon + 5):
        if step < warmup:
            expected = peak * (step + 1) / max(1, warmup)
        else:
            progress = min(1.0, (step + 1 - warmup) / max(1, horizon - warmup))
            expected = peak * 0.5 * (1 + math.cos(math.pi * progress))
        assert lr_at(step, peak, warmup, horizon) == expected
    assert lr_at(horizon - 1, peak, warmup, horizon) == 0.0


@pytest.mark.parametrize("threshold", ["0", "-1", "nan", "inf"])
def test_pretrain_rejects_invalid_grad_clip(monkeypatch, threshold):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(SystemExit) as error:
        trainer.main(["--mode", "train", "--cache", "unused", "--out", "unused",
                      "--expected_tokenizer_sha256", "test", "--grad_clip", threshold])
    assert error.value.code == 2


@pytest.mark.parametrize("threshold", [None, 0.25])
def test_accumulation_clips_once_before_each_optimizer_update(tmp_path, monkeypatch, threshold):
    cache = make_controlled_cache(str(tmp_path))
    cfg = trainer.config_800m("cpu")
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 32, 31, 16
    cfg.grad_clip = 1000.0  # CLI/default must override a stale config threshold.
    events, models = [], []
    original_clip = torch.nn.utils.clip_grad_norm_
    original_init = trainer.dist.init_process_group
    expected_clip = 1.0 if threshold is None else threshold

    def model_factory(config):
        model = TinyModel(config)
        model.weight.register_hook(lambda gradient: events.append("backward"))
        models.append(model)
        return model

    class Optimizer(torch.optim.SGD):
        def step(self, *args, **kwargs):
            events.append(("step", self.param_groups[0]["lr"]))
            assert abs(models[0].weight.grad.item()) <= expected_clip
            return super().step(*args, **kwargs)

    def clip(parameters, max_norm, **kwargs):
        events.append(("clip", max_norm))
        assert kwargs == {"error_if_nonfinite": True}
        return original_clip(parameters, max_norm, **kwargs)

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(trainer, "config_800m", lambda *args: cfg)
    monkeypatch.setattr(trainer, "MiniDLLM", model_factory)
    monkeypatch.setattr(trainer, "build_optimizer", lambda model, config: Optimizer(model.parameters(), lr=config.lr))
    monkeypatch.setattr(trainer, "block_loss", lambda model, batch, device: model(batch[0], batch[3]).mean() * 10)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    monkeypatch.setattr(trainer.dist, "init_process_group", lambda backend: original_init(
        backend, init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1))
    out = str(tmp_path / "model.pt")
    trainer.main(["--mode", "train", "--cache", cache, "--out", out, "--backend", "gloo",
                  "--batch_size", "1", "--global_batch_size", "4", "--warmup_steps", "0",
                  "--log_every", "1", "--save_every", "1", "--expected_data_sha256", "test",
                  "--expected_tokenizer_sha256", "test-tokenizer"] +
                 ([] if threshold is None else ["--grad_clip", str(threshold)]))
    # Ten microbatches form two full updates and a short final update.
    expected = []
    for step, microbatches in enumerate((4, 4, 2)):
        expected += ["backward"] * microbatches
        expected += [("clip", expected_clip), ("step", lr_at(step, 5e-4, 0, 6, 0.1))]
    assert events == expected
    saved = torch.load(out + ".epoch1", weights_only=False)
    assert saved["schedule"]["grad_clip"] == expected_clip
    assert saved["schedule"]["lr"] == 5e-4
    assert saved["schedule"]["min_lr_ratio"] == 0.1
    assert saved["schedule"]["lr_schedule"] == "linear_warmup_cosine"
    assert saved["schedule"]["decay_steps"] == 6
