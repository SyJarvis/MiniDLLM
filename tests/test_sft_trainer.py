import copy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

import sft_v3_800m as trainer
from block_sample_v3 import build_block_sample
from pretrain_v3 import block_loss, collate_blocks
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


def test_modes_no_model_and_required_cli(tmp_path, capsys):
    cache, manifest, raw, tokenizer, settings = make_cache(tmp_path)
    with mock.patch.object(trainer, "load_minidllm_v2") as factory:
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
         mock.patch.object(trainer, "load_minidllm_v2", return_value=TinyModel) as factory, \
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


def test_prepare_context_guard_before_tokenizer_or_model(tmp_path):
    with mock.patch.object(trainer.AutoTokenizer, 'from_pretrained') as tokenizer, \
         mock.patch.object(trainer, 'load_minidllm_v2') as factory:
        with pytest.raises(SystemExit):
            trainer.main(['--mode', 'prepare', '--cache', str(tmp_path / 'cache'),
                          '--data_path', 'absent', '--tokenizer_path', 'absent',
                          '--max_seq_len', '385', '--block_size', '16', '--eval_fraction', '.1',
                          '--seed', '0', '--reasoning_policy', 'drop', '--tool_policy', 'exclude',
                          '--long_context_policy', 'skip_turn'])
        tokenizer.assert_not_called()
        factory.assert_not_called()


def test_warmup_guard_before_checkpoint_load_and_model(tmp_path):
    cache, _, *_ = make_cache(tmp_path, [dialogue(str(i), str(i)) for i in range(12)])
    with mock.patch.object(trainer.torch, 'load') as load, \
         mock.patch.object(trainer, 'load_minidllm_v2') as factory:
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
         mock.patch.object(trainer, "load_minidllm_v2", return_value=TinyModel), \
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
         mock.patch.object(trainer, "load_minidllm_v2") as factory:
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
