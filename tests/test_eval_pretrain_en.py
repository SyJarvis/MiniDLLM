"""Checks for raw-English continuation with native MiniDLLM decoding."""
from types import SimpleNamespace

import pytest
import torch

from evaluation import eval_pretrain_en as probe


EXPECTED_PROMPTS = (
    "Artificial intelligence is",
    "The capital of France is",
    "Photosynthesis is the process by which",
    "Water boils at",
    "Python is a programming language that",
    "In the 18th century the Industrial Revolution",
)


def cli(*extra):
    return probe.parse_args(["--checkpoint", "pretrain.pt", "--tokenizer", "tokenizer",
                             "--index-dir", "index", "--threads", "1", *extra])


class Model:
    config = SimpleNamespace(max_seq_len=128, mask_token_id=128)

    def __init__(self, generated):
        self.generated = generated
        self.calls = []

    def generate_blockwise(self, prompt, **settings):
        self.calls.append((prompt.tolist(), settings))
        return torch.cat([prompt, torch.tensor(self.generated, device=prompt.device)])


class Tokenizer:
    eos_token_id = 3  # Deliberately not the pretraining document EOT below.

    def __len__(self):
        return 10

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"raw text": [4], **dict.fromkeys(EXPECTED_PROMPTS, [4, 5])}[text]

    def decode(self, ids, **_):
        return " ".join(map(str, ids))


def test_default_prompts_are_unchanged():
    assert probe.DEFAULT_PROMPTS == EXPECTED_PROMPTS
    assert probe.parse_prompts(None) == list(EXPECTED_PROMPTS)


def test_raw_prompt_excludes_pretraining_eot_and_chat_eos():
    args = cli("--max-new-tokens", "4", "--steps-per-block", "2")
    model = Model([6, 7, 3, 2])
    reply = probe.generate_continuation(model, Tokenizer(), "raw text", 2, args, 42)
    assert reply["prompt_ids"] == [4]
    assert reply["token_ids"] == [6, 7, 3]
    assert reply["returned_token_ids"] == [6, 7, 3, 2]
    assert reply["text"] == "6 7 3"
    # The terminal document EOT stops native decoding; the chat EOS is visible text.
    assert reply["new_tokens"] == 3 and reply["hit_eos"] is True
    _, settings = model.calls[0]
    assert settings["eos_token_id"] == 2
    assert settings["sample"] is True and settings["temperature"] == 0.7
    assert "early_eos" not in settings


@pytest.mark.parametrize("greedy,flag", [(False, []), (True, ["--greedy"])])
def test_native_sampling_setting(greedy, flag):
    args = cli(*flag)
    model = Model([6])
    probe.generate_continuation(model, Tokenizer(), "raw text", 2, args, 42)
    assert model.calls[0][1]["sample"] is (not greedy)


@pytest.mark.parametrize("early,flag", [(True, []), (False, ["--no-early-eos"])])
def test_native_early_eos_setting(early, flag):
    args = cli(*flag)
    model = Model([6])
    probe.generate_continuation(model, Tokenizer(), "raw text", 2, args, 42)
    _, settings = model.calls[0]
    assert ("early_eos" not in settings) if early else settings["early_eos"] is False


def test_context_and_argument_guards():
    with pytest.raises(ValueError, match="128-token context"):
        probe.generate_continuation(Model([6]), Tokenizer(), "raw text", 2,
                                    cli("--max-new-tokens", "128"), 42)
    with pytest.raises(ValueError, match="no non-empty prompts"):
        probe.parse_prompts(" , ")
    with pytest.raises(SystemExit):
        cli("--repetition-penalty", "0.5")
    with pytest.raises(SystemExit):
        cli("--confidence-threshold", "0.8", "--editing-threshold", "0.2")
