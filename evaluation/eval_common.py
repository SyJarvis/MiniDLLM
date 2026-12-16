"""Shared single-turn inference helpers for MiniDLLM 800M SFT checkpoints."""
import math

import torch
from transformers import AutoTokenizer

from evaluation.protocol import DECODE
from minidllm.config import config_800m
from minidllm.model import MiniDLLM
from minidllm.pretrain_data import tokenizer_sha


CONTEXT_LIMIT = 256


def validate_decode_settings(editing_threshold, repetition_penalty, confidence_threshold=None):
    if editing_threshold is not None and (
        not math.isfinite(editing_threshold) or not 0.0 <= editing_threshold <= 1.0
    ):
        raise ValueError("--editing-threshold must be finite and in 0..1 (0 disables editing)")
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
        raise ValueError("--repetition-penalty must be finite and >= 1 (1 disables the penalty)")
    if confidence_threshold is not None:
        if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("--confidence-threshold must be finite and in 0..1")
        if editing_threshold is not None and editing_threshold > 0.0:
            raise ValueError("--confidence-threshold cannot be combined with a positive --editing-threshold")


@torch.inference_mode()
def answer_question(model, tokenizer, question, max_new_tokens, *,
                    editing_threshold=None, repetition_penalty=1.0, confidence_threshold=None, early_eos=True):
    validate_decode_settings(editing_threshold, repetition_penalty, confidence_threshold)
    if not question.strip():
        raise ValueError("请输入问题。")
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True,
        add_generation_prompt=True, return_dict=False,
    )
    limit = min(CONTEXT_LIMIT, model.config.max_seq_len)
    remaining = limit - len(ids)
    if remaining <= 0:
        raise ValueError(f"问题连同聊天模板占 {len(ids)} 个 token，上限为 {limit}。请缩短问题，为回答留出空间。")
    settings = dict(DECODE, gen_len=min(remaining, max_new_tokens), eos_token_id=tokenizer.eos_token_id,
                    editing_threshold=editing_threshold, repetition_penalty=repetition_penalty)
    if confidence_threshold is not None:
        settings["confidence_threshold"] = confidence_threshold
    if not early_eos:
        settings["early_eos"] = False
    device = next(model.parameters()).device
    sequence = model.generate_blockwise(torch.tensor(ids, dtype=torch.long, device=device), **settings)
    answer_ids = sequence[len(ids):].tolist()
    if answer_ids and answer_ids[-1] == tokenizer.eos_token_id:
        answer_ids.pop()
    return tokenizer.decode(answer_ids, skip_special_tokens=False)


def load_sft_model(weight, tokenizer_path, device):
    """Load and identity-check an 800M SFT checkpoint. Raises ValueError on mismatch."""
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("model_version") != "v3-blockwise-800m-sft":
        raise ValueError("expected a MiniDLLM 800M SFT checkpoint")
    if tokenizer_sha(tokenizer_path) != checkpoint["manifest"]["tokenizer_sha256"]:
        raise ValueError("tokenizer does not match the checkpoint")
    # Older checkpoints predate these three architecture fields.
    legacy = dict(use_qk_norm=False, partial_rotary_factor=1.0, tie_word_embeddings=True)
    cfg = config_800m("cpu")
    for key, value in (legacy | checkpoint["config"]).items():
        setattr(cfg, key, value)
    model = MiniDLLM(cfg)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    cfg.device = device
    model.float().to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    return model, tokenizer
