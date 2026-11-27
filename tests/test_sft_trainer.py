import copy
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from minidllm import sft as trainer
from minidllm.blocks import block_loss, build_block_sample, collate_blocks
from test_sft_data import FakeTokenizer, dialogue, make_cache


class TinyModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = torch.nn.Embedding(cfg.vocab_size, 4)
        self.output = torch.nn.Linear(4, cfg.vocab_size)

    def forward(self, inputs, times, key_valid=None):
        return self.output(self.embedding(inputs))


def tiny_cfg(device="cpu"):
    return SimpleNamespace(device=device, vocab_size=256, mask_token_id=255, d_model=4,
                           n_layers=1, n_heads=1, head_dim=4, ffn_hidden_dim=16,
                           max_seq_len=128, dropout=0.0, norm_eps=1e-6, rope_theta=10000.0,
                           lr=0.01, warmup_steps=1, weight_decay=0.0, grad_clip=1000.0,
                           seed=17, batch_size=2)


def initial_checkpoint(cfg, manifest):
    return dict(model_version="v3-blockwise-800m", format_version=1, epoch=1,
                config=trainer.model_config(cfg),
                manifest=dict(tokenizer_sha256=manifest["tokenizer_sha256"],
                              vocab_size=cfg.vocab_size, max_seq_len=cfg.max_seq_len),
                model_state_dict=TinyModel(cfg).state_dict(),
                optimizer_state_dict={"intentionally": "must not be loaded"})


def test_manual_loss_same_position_sample_mean():
    samples = [build_block_sample(torch.tensor([1, 2, 3, 4, 5]), 2, 3, [0], 7),
               build_block_sample(torch.tensor([1, 2, 3, 4, 5]), 2, 3, [0, 1, 2], 7)]
    batch = collate_blocks(samples, 7)
    logits = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(7))
    class Fixed(torch.nn.Module):
        def forward(self, inputs, times, key_valid=None):
            return logits
    expected = sum(-logits[b, batch[2][b]].log_softmax(-1).gather(
        1, batch[1][b, batch[2][b], None]).mean() for b in range(2)) / 2
    actual = block_loss(Fixed(), batch, "cpu")
    assert torch.allclose(actual, expected)
    token_mean = F.cross_entropy(logits[batch[2]], batch[1][batch[2]])
    assert not torch.allclose(actual, token_mean)
    logits[~batch[2]] = 100
    assert torch.allclose(block_loss(Fixed(), batch, "cpu"), expected)


def test_sample_weighted_accumulation_tail_matches_large_batch():
    cfg = tiny_cfg()
    torch.manual_seed(8)
    model = TinyModel(cfg)
    reference = copy.deepcopy(model)
    class Samples(list):
        epoch = 0
    samples = Samples(build_block_sample(torch.tensor([1, 2, 3, 4, 5]), 2, 3,
                                        [0] if i % 2 else [0, 1, 2], 255) for i in range(7))
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    ref_opt = torch.optim.SGD(reference.parameters(), lr=cfg.lr)
    trainer.train_epoch(model, opt, samples, cfg, batch_size=2, global_batch_size=5,
                        epoch=0, step=0, total_steps=3)
    trainer.train_epoch(reference, ref_opt, samples, cfg, batch_size=5, global_batch_size=5,
                        epoch=0, step=0, total_steps=3)
    for a, b in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("warmup", [0, 200])
@pytest.mark.parametrize("step", [0, 99, 199, 200, 5099, 9999, 10000])
def test_sft_actual_optimizer_lr_endpoints(warmup, step):
    cfg = tiny_cfg()
    cfg.lr, cfg.warmup_steps = 1e-5, warmup
    model = TinyModel(cfg)

    class Samples(list):
        epoch = 0

    samples = Samples([build_block_sample(torch.tensor([1, 2, 3, 4, 5]), 2, 3, [0], 255)])
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    observed = []
    original_step = optimizer.step

    def update():
        observed.append(optimizer.param_groups[0]["lr"])
        original_step()

    with mock.patch.object(optimizer, "step", side_effect=update):
        trainer.train_epoch(model, optimizer, samples, cfg, batch_size=1, global_batch_size=1,
                            epoch=0, step=step, total_steps=10000)
    if step < warmup:
        expected = cfg.lr * (step + 1) / warmup
    else:
        progress = (step + 1 - warmup) / (10000 - warmup) if warmup else step / 9999
        expected = cfg.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, progress))))
    assert observed == pytest.approx([expected], rel=1e-14)
    if step >= warmup:
        assert cfg.lr * 0.1 <= observed[0] <= cfg.lr
    if step >= 9999:
        assert observed == [cfg.lr * 0.1]
    if warmup == 200 and step == 0:
        assert observed == [cfg.lr / 200]
    if (warmup == 200 and step == 199) or (warmup == 0 and step == 0):
        assert observed == [cfg.lr]


def test_strict_init_provenance(tmp_path):
    _, manifest, *_ = make_cache(tmp_path)
    cfg = tiny_cfg()
    saved = initial_checkpoint(cfg, manifest)
    trainer.validate_initialization(saved, cfg, manifest)
    variants = []
    for key, value in (("epoch", 2), ("model_version", "v3-blockwise-800m-sft"),
                       ("config", saved["config"] | {"rope_theta": 5000.0}),
                       ("manifest", saved["manifest"] | {"tokenizer_sha256": "different"}),
                       ("manifest", saved["manifest"] | {"vocab_size": 6401})):
        variants.append(saved | {key: value})
    for invalid in variants:
        with pytest.raises(ValueError):
            trainer.validate_initialization(invalid, cfg, manifest)


@pytest.mark.parametrize("field,value", [("use_qk_norm", False),
                                         ("partial_rotary_factor", 1.0),
                                         ("tie_word_embeddings", True)])
def test_initialization_rejects_old_or_different_attention_architecture(tmp_path, field, value):
    _, manifest, *_ = make_cache(tmp_path)
    cfg = tiny_cfg()
    saved = initial_checkpoint(cfg, manifest)
    saved["config"][field] = value
    with pytest.raises(ValueError, match="architecture/config"):
        trainer.validate_initialization(saved, cfg, manifest)
    del saved["config"][field]
    with pytest.raises(ValueError, match="architecture/config"):
        trainer.validate_initialization(saved, cfg, manifest)


def test_modes_no_model_and_required_cli(tmp_path, capsys):
    cache, manifest, raw, tokenizer, settings = make_cache(tmp_path)
    with mock.patch.object(trainer, "MiniDLLM") as factory:
        trainer.main(["--mode", "check", "--cache", str(cache)])
        with pytest.raises(SystemExit):
            trainer.main(["--cache", str(cache)])
        with pytest.raises(SystemExit):
            trainer.main(["--mode", "train", "--cache", str(cache)])
        with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer.AutoTokenizer, "from_pretrained", return_value=FakeTokenizer()):
            trainer.main(["--mode", "prepare", "--cache", str(cache), "--data_path", str(raw),
                          "--tokenizer_path", str(tokenizer), "--max_seq_len", "128", "--block_size", "3",
                          "--eval_fraction", "0.5", "--seed", "17", "--reasoning_policy", "drop",
                          "--tool_policy", "exclude", "--long_context_policy", "skip_turn"])
        factory.assert_not_called()
    assert manifest["fingerprint"] in capsys.readouterr().out
    with mock.patch.dict("os.environ", {"WORLD_SIZE": "2"}):
        with pytest.raises(SystemExit):
            trainer.main(["--mode", "check", "--cache", str(cache)])


def test_synthetic_end_to_end_fresh_optimizer_and_no_overwrite(tmp_path):
    cache, manifest, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    cfg = tiny_cfg()
    init, out = tmp_path / "pretrain.epoch1", tmp_path / "sft.pt"
    saved = initial_checkpoint(cfg, manifest)
    torch.save(saved, init)
    before_sha = trainer.file_sha(init)
    args = ["--mode", "train", "--cache", str(cache), "--init", str(init), "--out", str(out),
            "--epochs", "1", "--batch_size", "2", "--global_batch_size", "5", "--lr", "0.01",
            "--warmup_steps", "1", "--weight_decay", "0", "--grad_clip", "1000",
            "--precision", "fp32", "--device", "cpu", "--seed", "17"]
    optimizers = []
    def fresh(model, cfg):
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        assert not optimizer.state
        optimizers.append(optimizer)
        return optimizer
    with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
         mock.patch.object(trainer, "MiniDLLM", side_effect=TinyModel) as factory, \
         mock.patch.object(trainer, "build_optimizer", side_effect=fresh):
        trainer.main(args)
        assert len(optimizers) == 1
        result = torch.load(out, weights_only=True)
        assert result["model_version"] == "v3-blockwise-800m-sft"
        assert result["cache_fingerprint"] == manifest["fingerprint"]
        assert result["initialization"] == "epoch1_weights_only_fresh_optimizer"
        assert result["step"] > 0 and result["eval_loss"] > 0
        assert all(not name.startswith("module.") for name in result["model_state_dict"])
        assert any(not torch.equal(value, result["model_state_dict"][name])
                   for name, value in saved["model_state_dict"].items())
        with pytest.raises(FileExistsError):
            trainer.main(args)
        assert factory.call_count == 1
        assert trainer.file_sha(init) == before_sha
    with pytest.raises(ValueError, match="initialization"):
        trainer.protect_outputs(str(init), str(init), 1, str(cache))
    with pytest.raises(ValueError, match="cache"):
        trainer.protect_outputs(str(init), str(cache / "new.pt"), 1, str(cache))
    assert not list(tmp_path.glob("*.partial.*"))


def test_block_causal_pilot_uses_full_schedule_and_resumes(tmp_path):
    cache, manifest, *_ = make_cache(tmp_path, [dialogue("abcdefghi", str(i)) for i in range(24)])
    observed_modes = set()

    class CheckedModel(trainer.MiniDLLM):
        def forward(self, input_ids, t, key_valid=None, block_ids=None):
            assert block_ids.shape == input_ids.shape
            assert (block_ids.max(dim=1).values >= 1).all()
            assert self.training == torch.is_grad_enabled()
            observed_modes.add(self.training)
            return super().forward(input_ids, t, key_valid=key_valid, block_ids=block_ids)

    init = tmp_path / "init.pt"
    checkpoint = initial_checkpoint(tiny_cfg(), manifest)
    checkpoint["model_state_dict"] = trainer.MiniDLLM(tiny_cfg()).state_dict()
    torch.save(checkpoint, init)
    common = ["--mode", "train", "--cache", str(cache), "--init", str(init),
              "--epochs", "1", "--batch_size", "2", "--global_batch_size", "5",
              "--lr", ".01", "--warmup_steps", "1", "--weight_decay", "0",
              "--grad_clip", "1", "--precision", "fp32", "--device", "cpu", "--seed", "17",
              "--attention_mode", "block_causal", "--keep_last", "1", "--save_every", "1"]
    pilot = tmp_path / "pilot"
    with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
         mock.patch.object(trainer, "MiniDLLM", new=CheckedModel):
        trainer.main(common + ["--out", str(pilot), "--pilot_steps", "1", "4"])
        assert not pilot.exists() and not (tmp_path / "pilot.epoch1").exists()
        assert {p.name for p in tmp_path.glob("pilot.step*")} == {"pilot.step1", "pilot.step3", "pilot.step4"}
        end = torch.load(tmp_path / "pilot.step4", weights_only=True)
        assert end["eval_loss"] > 0 and end["step"] == 4 and end["sample_cursor"] == 20
        assert end["resume_contract"]["attention_mode"] == "block_causal"
        assert end["resume_contract"]["total_steps"] > end["step"]
        assert observed_modes == {True, False}
        contract = end["resume_contract"]
        assert contract["lr_schedule"] == "linear_warmup_cosine"
        assert contract["min_lr_ratio"] == 0.1
        for field in ("lr_schedule", "min_lr_ratio"):
            legacy = dict(contract)
            del legacy[field]
            for invalid in (legacy, contract | {field: "different"}):
                with pytest.raises(ValueError, match="resume LR schedule missing or mismatch"):
                    trainer.validate_resume(end | {"resume_contract": invalid}, contract,
                                            manifest["stats"]["train_blocks"])
        with pytest.raises(ValueError, match="LR horizon mismatch"):
            trainer.validate_resume(end, contract | {"total_steps": contract["total_steps"] + 1},
                                    manifest["stats"]["train_blocks"])
        trainer.main(common + ["--out", str(tmp_path / "continued"), "--resume", str(tmp_path / "pilot.step4")])
        trainer.main(common + ["--out", str(tmp_path / "continuous")])
    continued, continuous = (torch.load(tmp_path / name, weights_only=True)
                             for name in ("continued", "continuous"))
    from sft_resume_worker import assert_same
    for key in ("eval_loss", "model_state_dict", "optimizer_state_dict", "rng_states",
                "step", "epoch", "sample_cursor", "resume_contract"):
        assert_same(continuous[key], continued[key])
    assert continuous["optimizer_state_dict"]["param_groups"][0]["lr"] == .01 * 0.1


def test_matched_tail_cli_uses_identical_rows_and_reference_schedule(tmp_path):
    rows = [dialogue("abc", str(i).zfill(width)) for i in range(20) for width in (3, 8)]
    cache, manifest, *_ = make_cache(tmp_path, rows, max_seq_len=20, block_size=3)
    init = tmp_path / "init"
    saved = initial_checkpoint(tiny_cfg(), manifest)
    saved["model_state_dict"] = trainer.MiniDLLM(tiny_cfg()).state_dict()
    torch.save(saved, init)
    common = ["--mode", "train", "--cache", str(cache), "--init", str(init),
              "--attention_mode", "block_causal", "--epochs", "1", "--batch_size", "4",
              "--global_batch_size", "8", "--lr", ".01", "--warmup_steps", "1",
              "--weight_decay", "0", "--grad_clip", "1", "--precision", "fp32", "--device", "cpu", "--seed", "17"]
    reference_steps = math.ceil(manifest["stats"]["train_blocks"] / 8)
    runs = {}
    for mode in ("cropped_matched", "fixed_visible"):
        train = trainer.SFTBlocks(cache, "train", manifest, tail_mode=mode)
        steps = math.ceil(len(train) / 8)
        assert 1 < steps < reference_steps
        seen = {True: [], False: []}

        def observe(model, batch, device):
            inputs, targets, supervised, _, valid, _ = batch
            visible_suffix = (targets == 255) & valid
            assert not (visible_suffix & supervised).any()
            seen[model.training].append((targets[supervised].clone(), visible_suffix.any().item()))
            return block_loss(model, batch, device)

        out = tmp_path / mode
        with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer, "block_loss", side_effect=observe):
            with pytest.raises(SystemExit):
                trainer.main(common + ["--tail_mode", mode, "--out", str(out), "--pilot_steps", str(steps+1)])
            trainer.main(common + ["--tail_mode", mode, "--out", str(out), "--pilot_steps", str(steps)])
        result = torch.load(f"{out}.step{steps}", weights_only=True)
        assert result["sample_cursor"] == len(train)
        assert result["resume_contract"]["total_steps"] == reference_steps
        assert result["resume_contract"]["tail_mode"] == result["sft_settings"]["tail_mode"] == mode
        runs[mode] = {}
        for training, calls in seen.items():
            assert any(had_suffix for _, had_suffix in calls) == (mode == "fixed_visible")
            runs[mode][training] = torch.cat([labels for labels, _ in calls])
    for training in (True, False):
        assert torch.equal(runs["cropped_matched"][training], runs["fixed_visible"][training])


@pytest.mark.parametrize("extra", [
    ["--pilot_steps", "0"], ["--pilot_steps", "3", "2"], ["--pilot_steps", "2", "2"],
    ["--max_steps", "1", "--pilot_steps", "1"],
])
def test_invalid_pilot_steps_rejected_before_cache_load(extra):
    with mock.patch.object(trainer, "check_cache") as check, pytest.raises(SystemExit):
        trainer.main(["--mode", "train", "--cache", "unused", *extra])
    check.assert_not_called()


@pytest.mark.parametrize("mode,attention,tail,every", [
    ("check", "block_causal", "fixed_visible", "4"),
    ("train", "full", "fixed_visible", "4"),
    ("train", "block_causal", "cropped_matched", "4"),
    ("train", "block_causal", "fixed_visible", "-1"),
])
def test_invalid_short_answer_sampling_before_cache_load(mode, attention, tail, every):
    with mock.patch.object(trainer, "check_cache") as check, pytest.raises(SystemExit):
        trainer.main(["--mode", mode, "--cache", "unused", "--attention_mode", attention,
                      "--tail_mode", tail, "--short_answer_every", every])
    check.assert_not_called()


def test_short_answer_sampling_resume_and_unmodified_eval(tmp_path):
    from sft_resume_worker import assert_same
    rows = [dialogue("abc" if i % 3 == 0 else "x" * 20, str(i)) for i in range(80)]
    cache, manifest, *_ = make_cache(tmp_path, rows, block_size=16)
    init = tmp_path / "init.pt"
    initial = initial_checkpoint(tiny_cfg(), manifest)
    initial["model_state_dict"] = trainer.MiniDLLM(tiny_cfg()).state_dict()
    torch.save(initial, init)
    train, heldout = (trainer.SFTBlocks(cache, split, manifest, tail_mode="fixed_visible", block_causal=True)
                      for split in ("train", "eval"))
    batch_size, every = 5, 4
    args = ["--mode", "train", "--cache", str(cache), "--init", str(init), "--epochs", "1",
            "--batch_size", "2", "--global_batch_size", str(batch_size), "--lr", ".01", "--warmup_steps", "1",
            "--weight_decay", "0", "--grad_clip", "1", "--precision", "fp32", "--device", "cpu", "--seed", "17",
            "--attention_mode", "block_causal", "--tail_mode", "fixed_visible", "--short_answer_every", str(every)]
    original_get = trainer.SFTBlocks.__getitem__

    def run(name, step, resume=None):
        seen = {"train": [], "eval": []}

        def record_get(dataset, index):
            seen[dataset.split].append(index)
            return original_get(dataset, index)

        out = tmp_path / name
        with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
             mock.patch.object(trainer.SFTBlocks, "__getitem__", record_get):
            trainer.main(args + ["--out", str(out), "--pilot_steps", str(step)]
                         + (["--resume", str(resume)] if resume else []))
        assert seen["eval"] == list(range(len(heldout)))
        return Path(f"{out}.step{step}"), seen["train"]

    final, complete = run("complete", 3)
    part, first = run("first", 1)
    resumed, remainder = run("resumed", 3, part)
    sampler = trainer.ShortAnswerSampler(train, every, 17)
    a, b = trainer.epoch_indices(len(train), 17, 0)
    ordinary = [(a * i + b) % len(train) for i in range(3 * batch_size)]
    expected = [sampler.index_for(i, orig, 0) for i, orig in enumerate(ordinary)]
    assert expected != ordinary
    assert complete == first + remainder == expected
    state = torch.load(final, weights_only=True)
    restored = torch.load(resumed, weights_only=True)
    assert state["sft_settings"]["short_answer_every"] == state["resume_contract"]["short_answer_every"] == every
    for key in ("model_state_dict", "optimizer_state_dict", "eval_loss", "rng_states", "sample_cursor"):
        assert_same(state[key], restored[key])


def test_prepare_context_guard_before_tokenizer_or_model(tmp_path):
    with mock.patch.object(trainer.AutoTokenizer, 'from_pretrained') as tokenizer, \
         mock.patch.object(trainer, 'MiniDLLM') as factory:
        with pytest.raises(SystemExit):
            trainer.main(['--mode', 'prepare', '--cache', str(tmp_path / 'cache'),
                          '--data_path', 'absent', '--tokenizer_path', 'absent',
                          '--max_seq_len', '1025', '--block_size', '16', '--eval_fraction', '.1',
                          '--seed', '0', '--reasoning_policy', 'drop', '--tool_policy', 'exclude',
                          '--long_context_policy', 'skip_turn'])
        tokenizer.assert_not_called()
        factory.assert_not_called()


def test_warmup_guard_before_checkpoint_load_and_model(tmp_path):
    cache, _, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    with mock.patch.object(trainer.torch, 'load') as load, \
         mock.patch.object(trainer, 'MiniDLLM') as factory:
        with pytest.raises(SystemExit):
            trainer.main(['--mode', 'train', '--cache', str(cache), '--init', str(tmp_path / 'absent'),
                          '--out', str(tmp_path / 'out'), '--epochs', '1', '--batch_size', '2',
                          '--global_batch_size', '5', '--lr', '.01', '--warmup_steps', '10000',
                          '--weight_decay', '0', '--grad_clip', '1', '--precision', 'fp32',
                          '--device', 'cpu', '--seed', '17'])
        load.assert_not_called()
        factory.assert_not_called()


def test_bounded_probe_never_evaluates_or_saves(tmp_path, capsys):
    cache, manifest, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    init, out = tmp_path / "pretrain.epoch1", tmp_path / "probe.pt"
    torch.save(initial_checkpoint(tiny_cfg(), manifest), init)
    args = ["--mode", "train", "--cache", str(cache), "--init", str(init), "--out", str(out),
            "--epochs", "1", "--batch_size", "2", "--global_batch_size", "5", "--lr", "0.01",
            "--warmup_steps", "1", "--weight_decay", "0", "--grad_clip", "1000",
            "--precision", "fp32", "--device", "cpu", "--seed", "17", "--max_steps", "1"]
    with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg), \
         mock.patch.object(trainer, "MiniDLLM", new=TinyModel), \
         mock.patch.object(trainer, "evaluate") as evaluate, \
         mock.patch.object(trainer, "atomic_new_save") as save:
        trainer.main(args)
        evaluate.assert_not_called()
        save.assert_not_called()
    log = capsys.readouterr().out
    assert "[probe] max_steps=1" in log
    assert log.count("[step]") == 1
    assert not out.exists() and not Path(str(out) + ".epoch1").exists()


@pytest.mark.parametrize("device,available,supported,world", [
    ("cpu", False, False, 1), ("cuda", False, False, 1),
    ("cuda", True, False, 1), ("cuda", True, False, 2),
])
def test_bf16_guard_before_checkpoint_or_model(tmp_path, capsys, device, available, supported, world):
    cache, _, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    argv = ["--mode", "train", "--cache", str(cache), "--init", str(tmp_path / "absent"),
            "--out", str(tmp_path / "out"), "--epochs", "1", "--batch_size", "2",
            "--global_batch_size", "5", "--lr", ".01", "--warmup_steps", "1",
            "--weight_decay", "0", "--grad_clip", "1", "--precision", "bf16",
            "--device", device, "--seed", "17"]
    events = []
    with mock.patch.dict("os.environ", {"WORLD_SIZE": str(world), "RANK": "1", "LOCAL_RANK": "1",
                                        "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29631"}), \
         mock.patch.object(torch.cuda, "is_available", return_value=available), \
         mock.patch.object(torch.cuda, "set_device", side_effect=lambda rank: events.append(rank)), \
         mock.patch.object(torch.cuda, "is_bf16_supported",
                           side_effect=lambda **kw: events.append(kw) or supported) as support, \
         mock.patch.object(trainer.dist, "init_process_group") as init_group, \
         mock.patch.object(trainer.torch, "load") as load, \
         mock.patch.object(trainer, "MiniDLLM") as factory:
        with pytest.raises(SystemExit):
            trainer.main(argv)
        load.assert_not_called()
        factory.assert_not_called()
        init_group.assert_not_called()
        if device == "cuda" and available:
            support.assert_called_once_with(including_emulation=False)
            assert events == ([1] if world > 1 else []) + [{"including_emulation": False}]
        else:
            support.assert_not_called()
    assert ("bf16 requires CUDA" if device == "cpu" else
            "CUDA unavailable" if not available else "native bf16") in capsys.readouterr().err


@pytest.mark.parametrize("precision", [None, "fp32", "bf16"])
def test_precision_context_train_eval_and_fp32_state(precision):
    from contextlib import contextmanager
    cfg = tiny_cfg()
    if precision is not None:
        cfg.precision = precision
    model = TinyModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    class Samples(list):
        epoch = 0
    data = Samples([build_block_sample(torch.tensor([1, 2, 3, 4, 5]), 2, 3, [0], 255)])
    active = False
    calls = []

    @contextmanager
    def autocast(device_type, dtype):
        nonlocal active
        assert device_type == "cuda" and dtype == torch.bfloat16
        assert not active
        active = True
        try:
            yield
        finally:
            active = False

    def loss(*args):
        calls.append((model.training, active))
        value = block_loss(*args)
        if value.requires_grad:
            value.register_hook(lambda grad: outside_autocast(grad))
        return value

    def outside_autocast(grad):
        assert not active, "backward must execute outside autocast"
        return grad

    with mock.patch.object(trainer.torch, "autocast", side_effect=autocast) as cast, \
         mock.patch.object(trainer, "block_loss", side_effect=loss):
        trainer.train_epoch(model, optimizer, data, cfg, batch_size=2, global_batch_size=5,
                            epoch=0, step=0, total_steps=1)
        assert trainer.evaluate(model, data, cfg, batch_size=2) > 0
        assert cast.call_count == (2 if precision == "bf16" else 0)
    assert calls == [(True, precision == "bf16"), (False, precision == "bf16")]
    assert all(p.dtype == torch.float32 and p.grad.dtype == torch.float32 for p in model.parameters())
    assert all(value.dtype == torch.float32 for state in optimizer.state.values()
               for value in state.values() if torch.is_tensor(value))


def test_longer_context_sft_stage_weights_schedule_and_resume(tmp_path):
    from sft_resume_worker import assert_same
    rows = [dialogue("abc" + str(i), ("q" * 140 if i % 3 else "q") + str(i)) for i in range(60)]
    old, source, raw, tok_path, options = make_cache(tmp_path, rows)
    new = tmp_path / "long-cache"
    target = trainer.prepare(raw, new, FakeTokenizer(), tok_path, **(options | {"max_seq_len": 192}))
    assert target["stats"]["train_blocks"] > source["stats"]["train_blocks"]
    cfg = tiny_cfg()
    root_init = tmp_path / "pretrain"
    torch.save(initial_checkpoint(cfg, source) | {"model_state_dict": trainer.MiniDLLM(cfg).state_dict()}, root_init)
    common = ["--mode", "train", "--epochs", "1", "--batch_size", "2", "--global_batch_size", "2",
              "--lr", ".01", "--warmup_steps", "1", "--weight_decay", "0", "--grad_clip", "1",
              "--seed", "17", "--precision", "fp32", "--device", "cpu", "--attention_mode", "block_causal",
              "--tail_mode", "fixed_visible", "--save_every", "1", "--keep_last", "2"]
    with mock.patch.object(trainer, "config_800m", side_effect=tiny_cfg):
        trainer.main(common + ["--cache", str(old), "--init", str(root_init), "--out", str(tmp_path / "parent"),
                               "--pilot_steps", "2"])
        parent = torch.load(tmp_path / "parent.step2", weights_only=True)
        parent["optimizer_state_dict"] = {"poison": True}
        parent["rng_states"] = []
        init = tmp_path / "weights"
        torch.save(parent, init)
        start_hash = trainer.file_sha(init)
        stage = common + ["--cache", str(new), "--init", str(init), "--max_seq_len", "192", "--stage_steps", "3"]
        real_optimizer = trainer.build_optimizer
        def new_optimizer(model, stage_cfg):
            assert model.rope_cos.size(0) == stage_cfg.max_seq_len == 192
            assert_same(model.state_dict(), parent["model_state_dict"])
            return real_optimizer(model, stage_cfg)
        with mock.patch.object(trainer, "build_optimizer", side_effect=new_optimizer):
            trainer.main(stage + ["--out", str(tmp_path / "main")])
        first = torch.load(tmp_path / "main.step1", weights_only=True)
        last = torch.load(tmp_path / "main.step3", weights_only=True)
        assert first["parent_step"] == 2 and first["cumulative_step"] == 3 and first["sample_cursor"] == 2
        assert first["optimizer_state_dict"]["param_groups"][0]["lr"] == .01
        assert last["step"] == 3 and last["cumulative_step"] == 5 and last["sample_cursor"] == 6
        assert last["initialization"] == "sft_weights_only_fresh_optimizer" and last["init_sha256"] == start_hash
        assert last["manifest"] == target and last["eval_loss"] > 0
        assert last["resume_contract"]["stage_steps"] == last["resume_contract"]["total_steps"] == 3
        assert last["optimizer_state_dict"]["param_groups"][0]["lr"] == trainer.lr_at(2, .01, 1, 3, min_lr_ratio=0.1)
        trainer.main(stage + ["--resume", str(tmp_path / "main.step1"), "--out", str(tmp_path / "restored")])
        restored = torch.load(tmp_path / "restored.step3", weights_only=True)
        for key in ("model_state_dict", "optimizer_state_dict", "rng_states", "sample_cursor", "eval_loss", "cumulative_step"):
            assert_same(last[key], restored[key])
        assert trainer.file_sha(init) == start_hash
    new_cfg = tiny_cfg()
    new_cfg.max_seq_len = 192
    for key, change in [("config", {"rope_theta": 8000}), ("resume_contract", {"short_answer_every": 32}),
                        ("sft_settings", {"tail_mode": "cropped_matched"}), ("manifest", {"tokenizer_sha256": "other"})]:
        wrong = dict(parent, **{key: parent[key] | change})
        with pytest.raises(ValueError):
            trainer.validate_stage_parent(wrong, new_cfg, target)
    for bad_target in [dict(target, raw_sha256="wrong"), dict(target, template_sha256="other"),
                       dict(target, settings=target["settings"] | {"eval_fraction": .25})]:
        with pytest.raises(ValueError):
            trainer.validate_stage_parent(parent, new_cfg, bad_target)
