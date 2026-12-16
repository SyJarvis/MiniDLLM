"""Exercise the V4 trainer with real packing, masking, model and AdamW updates."""

from datetime import timedelta
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from minidllm import pretrain as trainer
from minidllm.config import MiniDLLMConfig
from minidllm.packed_data import PackedDataset, prepare_v4
from resume_helpers import assert_same


@pytest.fixture
def run_dir(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    data = SimpleNamespace(
        config=SimpleNamespace(tokenizer_path=tokenizer, vocab_size=64, mask_token_id=63),
        tokenizer=SimpleNamespace(eos_token_id=2),
        encode=lambda text, max_len: list(map(int, text.split()))[:max_len])
    raw = tmp_path / "raw.jsonl"
    # 17 blocks pack into nine short rows. The last update has one real row.
    with raw.open("w") as stream:
        for n in (5, 7, 10, 12, 16, 17, 27, 32, 33, 35, 8):
            print(json.dumps({"text": " ".join(str(i + 3) for i in range(n - 1))}), file=stream)
    prepare_v4(raw, tmp_path / "cache", data, total_rows=11, train_rows=10, eval_rows=1)
    return tmp_path


def _tiny(device, dropout=0.0):
    cfg = MiniDLLMConfig(vocab_size=64, mask_token_id=63, d_model=16, n_heads=2, n_layers=1,
                         head_dim=8, max_seq_len=32, dropout=dropout, device=device)
    cfg.ffn_hidden_dim, cfg.block_time_mode = 32, "clean_history"
    return cfg


def _run(root, name, *extra, dropout=0.0):
    with patch.object(trainer, "SEQ_LEN", 32), patch.object(
            trainer, "config_800m", side_effect=lambda device: _tiny(device, dropout)):
        trainer.main(["--cache", str(root / "cache"), "--out", str(root / name), "--backend", "gloo",
                      "--global_batch_size", "4", "--batch_size", "1", "--save_every", "1", *extra])


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_one_pass_interruption_resume_and_metrics(run_dir, capsys):
    _run(run_dir, "full", dropout=0.15)
    logs = [json.loads(line[7:]) for line in capsys.readouterr().out.splitlines() if line.startswith("[step] ")]
    assert [m["sample_cursor"] for m in logs] == [4, 8, 9]
    assert [m["rows"] for m in logs] == [4, 4, 1]
    assert [m["lr"] for m in logs] == pytest.approx([5e-4, 2.75e-4, 5e-5])
    assert all(m["grad_norm"] > 0 and m["tokens_per_second"] > 0 for m in logs)
    data = PackedDataset(run_dir / "cache", seq_len=32)
    final = _read(run_dir / "full.epoch1")
    assert final["permutation_sha256"] == data.permutation_sha256
    assert final["manifest"] == data.manifest
    assert final["step"] == 3 and final["sample_cursor"] == len(data) == 9
    assert final["model_version"] == "v4-packed-800m" and final["format_version"] == 2
    assert final["config"]["block_time_mode"] == final["schedule"]["block_time_mode"] == "clean_history"
    assert final["schedule"]["objective"] == "mask_only"
    assert final["schedule"]["pretrain_recipe"] == "packed_2048_v4"
    assert final["schedule"]["block_size"] == 16
    assert not any(k.startswith("module.") for k in final["model_state_dict"])
    totals = final["totals"]
    assert totals == logs[-1]["totals"]
    assert totals["input_tokens"] == 194 and totals["blocks"] == 17 and totals["documents"] == 10
    assert totals["input_slots"] == len(data) * 32 and totals["forward_slots"] == 2 * len(data) * 32
    assert totals["supervised_tokens"] == sum(int(data[i][2].sum()) for i in range(len(data)))
    assert logs[-1]["cumulative_ce"] == pytest.approx(
        sum(m["ce"] * m["supervised_tokens"] for m in logs) / totals["supervised_tokens"])
    _run(run_dir, "stop", "--stop_after_steps", "1", dropout=0.15)
    assert_same(_read(run_dir / "stop.step1"), _read(run_dir / "full.step1"))
    _run(run_dir, "resumed", "--resume", str(run_dir / "stop.step1"), dropout=0.15)
    assert_same(_read(run_dir / "resumed.epoch1"), final)


def _check_token_mean(root, ckpt):
    data = PackedDataset(root / "cache", seq_len=32)
    batch = default_collate([data[i] for i in range(4)])
    assert len(set(batch[2].sum(1).tolist())) > 1
    torch.manual_seed(1337)
    cfg = _tiny("cpu")
    cfg.lr, cfg.weight_decay = 5e-4, 0.1
    model = trainer.PackedMiniDLLM(cfg)
    optimizer = trainer.build_optimizer(model, cfg)
    loss = model(*batch) / batch[2].sum()
    assert ckpt["totals"]["loss_sum"] / ckpt["totals"]["supervised_tokens"] == pytest.approx(loss.item())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 100, error_if_nonfinite=True)
    optimizer.step()
    assert 0 < norm < 100
    saved = ckpt["optimizer_state_dict"]
    assert [g["weight_decay"] for g in saved["param_groups"]] == [0.1, 0.0]
    assert all(g["betas"] == (0.9, 0.95) for g in saved["param_groups"])
    torch.testing.assert_close(saved["state"], optimizer.state_dict()["state"], rtol=1e-4, atol=1e-7)


def test_global_supervised_token_mean_and_retention(run_dir):
    _run(run_dir, "mean", "--grad_clip", "100")
    _check_token_mean(run_dir, _read(run_dir / "mean.step1"))
    _run(run_dir, "short", "--keep_last", "1")
    assert not (run_dir / "short.step1").exists()
    assert (run_dir / "short.step2").is_file() and (run_dir / "short.epoch1").is_file()
    with pytest.raises(RuntimeError, match="already exists"):
        _run(run_dir, "short")
    with pytest.raises(RuntimeError, match="new output prefix"):
        _run(run_dir, "short", "--resume", str(run_dir / "short.step2"))


def test_scheduler_full_pass_and_single_step():
    args = SimpleNamespace(batch_size=2, global_batch_size=1024, save_every=50, keep_last=2, seed=1337,
                           lr=5e-4, grad_clip=1.0, warmup_steps=None, backend="nccl")
    for rows, steps, warmup in ((1, 1, 0), (1025, 2, 1), (12 * 1024, 12, 1), (12 * 1024 + 1, 13, 2),
                                (25 * 1024, 25, 2), (25 * 1024 + 1, 26, 3)):
        s = trainer.schedule_for_rows(args, rows, 8)
        assert s["accumulation_steps"] == 64 and s["updates_per_epoch"] == steps
        assert s["warmup_steps"] == warmup
        assert trainer._lr(0, s) == pytest.approx(5e-4 / max(warmup, 1))
        assert trainer._lr(steps - 1, s) == pytest.approx(5e-5 if steps > 1 else 5e-4)
    rows = 967 * 1024 - 1
    s = trainer.schedule_for_rows(args, rows, 8)
    assert s["updates_per_epoch"] == 967 and s["warmup_steps"] == 78
    # Updates are numbered from one in logs and from zero in lr_at.
    assert trainer._lr(0, s) == pytest.approx(5e-4 / 78)
    assert trainer._lr(77, s) == 5e-4
    first_decay = 5e-5 + 4.5e-4 * (1 + math.cos(math.pi / 889)) / 2
    assert trainer._lr(78, s) == pytest.approx(first_decay, abs=1e-15)
    assert trainer._lr(78, s) < trainer._lr(77, s)
    assert trainer._lr(966, s) == pytest.approx(5e-5)
    for explicit in (1, 20, 966):
        args.warmup_steps = explicit
        assert trainer.schedule_for_rows(args, rows, 8)["warmup_steps"] == explicit
    for invalid in (-1, 0, 967):
        args.warmup_steps = invalid
        with pytest.raises(ValueError, match="warmup_steps"):
            trainer.schedule_for_rows(args, rows, 8)
    args.warmup_steps = None
    args.batch_size = 3
    with pytest.raises(ValueError, match="batch"):
        trainer.schedule_for_rows(args, 51200, 8)


def test_resume_rejects_incompatible_or_corrupt_state(run_dir):
    _run(run_dir, "stop", "--stop_after_steps", "1")
    path = run_dir / "stop.step1"
    with pytest.raises(ValueError, match="schedule"):
        _run(run_dir, "bad", "--seed", "23", "--resume", str(path))
    with pytest.raises(ValueError, match="schedule"):
        _run(run_dir, "bad", "--warmup_steps", "2", "--resume", str(path))
    with pytest.raises(ValueError, match="SHA-256"):
        _run(run_dir, "bad", "--expected_tokenizer_sha256", "0" * 64)
    for mutate in (
        lambda s: s.update(model_version="v3-blockwise-800m"),
        lambda s: s.update(checkpoint_kind="pretrain_epoch"),
        lambda s: s["manifest"].update(raw_sha256="0" * 64),
        lambda s: s.update(permutation_sha256="0" * 64),
        lambda s: s.update(sample_cursor=3),
        lambda s: s["totals"].update(input_tokens=1),
        lambda s: s["totals"].update(forward_slots=123),
        lambda s: s["optimizer_state_dict"]["param_groups"][0].update(lr=1e-3),
        lambda s: s["optimizer_state_dict"]["state"][0]["step"].add_(1),
        lambda s: s["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1),
        lambda s: s["optimizer_state_dict"]["state"][0]["exp_avg"].fill_(float("nan")),
        lambda s: s["model_state_dict"]["token_emb.weight"].fill_(float("inf")),
        lambda s: s["rng_states"][0].pop("torch"),
        lambda s: s["rng_states"][0].update(torch=torch.zeros(2)),
        lambda s: s["rng_states"][0].update(torch=torch.Generator().manual_seed(8).get_state()),
    ):
        checkpoint = _read(path)
        mutate(checkpoint)
        torch.save(checkpoint, run_dir / "mutated")
        with pytest.raises(ValueError, match="resume validation failed"):
            _run(run_dir, "bad", "--resume", str(run_dir / "mutated"))
    assert not list(run_dir.glob("bad.*"))


@pytest.mark.parametrize("bad_grad", [False, True])
def test_nonfinite_prevents_optimizer_step(run_dir, bad_grad):
    original = trainer.PackedMiniDLLM.forward

    def corrupt(model, *args):
        loss = original(model, *args)
        if bad_grad:
            loss.register_hook(lambda grad: grad * float("nan"))
            return loss
        return loss + float("inf")

    with patch.object(trainer.PackedMiniDLLM, "forward", corrupt), patch.object(torch.optim.AdamW, "step") as step:
        with pytest.raises((ValueError, RuntimeError), match="non-finite"):
            _run(run_dir, "bad")
        step.assert_not_called()
    assert not list(run_dir.glob("bad.*"))


def _ddp_worker(rank, root):
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        seen = []
        original = PackedDataset.__getitem__

        def track(dataset, row):
            seen.append(row)
            return original(dataset, row)

        with patch.object(PackedDataset, "__getitem__", track):
            _run(root, "ddp", "--grad_clip", "100")
        assert seen == list(range(rank, 9, 2))
        with patch.object(trainer, "SEQ_LEN", 32):
            rows = PackedDataset(root / "cache", seq_len=32)
            for n in (1, 2, 3):
                batches, counts = trainer._batches(rows, 0, n, {"batch_size": 2}, torch.device("cpu"))
                assert len(batches) == 1 and batches[0][1] == (rank < n)
                assert counts["rows"] == n and counts["forward_slots"] == max(2, n) * 64
        _run(root, "continued", "--grad_clip", "100", "--resume", str(root / "ddp.step1"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a local Gloo process group")
def test_two_rank_mean_dummy_tail_and_resume(run_dir):
    torch.multiprocessing.spawn(_ddp_worker, args=(run_dir,), nprocs=2, join=True)
    _check_token_mean(run_dir, _read(run_dir / "ddp.step1"))
    final = _read(run_dir / "ddp.epoch1")
    assert_same(final, _read(run_dir / "continued.epoch1"))
    assert len(final["rng_states"]) == 2
    assert final["totals"]["forward_slots"] == 10 * 32 * 2
    _run(run_dir, "single", "--grad_clip", "100")
    single = _read(run_dir / "single.epoch1")
    for key in trainer.COUNTS:
        if key != "forward_slots":
            assert single["totals"][key] == final["totals"][key]
    torch.testing.assert_close(final["optimizer_state_dict"]["state"], single["optimizer_state_dict"]["state"],
                               rtol=1e-4, atol=1e-7)
