"""Single-turn CPU or CUDA inference for a MiniDLLM SFT checkpoint."""
import argparse
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from evaluation.protocol import DECODE
from minidllm.config import config_800m
from minidllm.model import MiniDLLM
from minidllm.pretrain_data import tokenizer_sha


CONTEXT_LIMIT = 256


def validate_decode_settings(editing_threshold, repetition_penalty):
    if editing_threshold is not None and (
        not math.isfinite(editing_threshold) or not 0.0 <= editing_threshold <= 1.0
    ):
        raise ValueError("--editing-threshold must be finite and in 0..1 (0 disables editing)")
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
        raise ValueError("--repetition-penalty must be finite and >= 1 (1 disables the penalty)")


@torch.inference_mode()
def answer_question(model, tokenizer, question, max_new_tokens, *,
                    editing_threshold=None, repetition_penalty=1.0):
    validate_decode_settings(editing_threshold, repetition_penalty)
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
    device = next(model.parameters()).device
    sequence = model.generate_blockwise(torch.tensor(ids, dtype=torch.long, device=device), **settings)
    answer_ids = sequence[len(ids):].tolist()
    if answer_ids and answer_ids[-1] == tokenizer.eos_token_id:
        answer_ids.pop()
    return tokenizer.decode(answer_ids, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", "--checkpoint", type=Path, required=True, help="SFT checkpoint file")
    parser.add_argument("--tokenizer", type=Path, default=Path("/tokenizer"))
    parser.add_argument("--prompt", help="answer this one question and exit")
    parser.add_argument("--max-new-tokens", type=int, default=CONTEXT_LIMIT,
                        help=f"optional reply cap within the {CONTEXT_LIMIT}-token context")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="inference device (default: cpu; CUDA_VISIBLE_DEVICES selects the GPU)")
    parser.add_argument("--editing-threshold", type=float, default=None,
                        help="block editing confidence threshold in 0..1 (default: off; 0 also disables)")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="finite factor >= 1 for prior-context token penalty (default: 1, off)")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.max_new_tokens <= CONTEXT_LIMIT:
        parser.error(f"--threads must be positive and --max-new-tokens must be in 1..{CONTEXT_LIMIT}")

    try:
        validate_decode_settings(args.editing_threshold, args.repetition_penalty)
    except ValueError as exc:
        parser.error(str(exc))
    decode_options = dict(editing_threshold=args.editing_threshold,
                          repetition_penalty=args.repetition_penalty)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable; check PyTorch, the driver and CUDA_VISIBLE_DEVICES")

    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.weight, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("model_version") != "v3-blockwise-800m-sft":
        parser.error("expected a MiniDLLM 800M SFT checkpoint")
    if tokenizer_sha(args.tokenizer) != checkpoint["manifest"]["tokenizer_sha256"]:
        parser.error("tokenizer does not match the checkpoint")
    # Older checkpoints predate these three architecture fields.
    legacy = dict(use_qk_norm=False, partial_rotary_factor=1.0, tie_word_embeddings=True)
    cfg = config_800m("cpu")
    for key, value in (legacy | checkpoint["config"]).items():
        setattr(cfg, key, value)
    model = MiniDLLM(cfg)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    cfg.device = args.device
    model.float().to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    if args.prompt is not None:
        try:
            print(answer_question(model, tokenizer, args.prompt, args.max_new_tokens, **decode_options))
        except ValueError as exc:
            parser.error(str(exc))
        return

    print(f"已加载 {args.weight.name}。单轮问答，每题独立，上下文 {min(CONTEXT_LIMIT, cfg.max_seq_len)} token。输入 /exit 退出。", flush=True)
    editing = "off" if not args.editing_threshold else str(args.editing_threshold)
    print(f"块内编辑: {editing}；重复惩罚: {args.repetition_penalty:g}（1 为关闭）。", flush=True)
    while True:
        try:
            question = input("你> ").strip()
            if question == "/exit":
                return
            if question:
                answer = answer_question(model, tokenizer, question, args.max_new_tokens, **decode_options)
                print("模型>", answer if answer else "（空回复）", flush=True)
        except ValueError as exc:
            print(exc)
        except (EOFError, KeyboardInterrupt):
            print()
            return


if __name__ == "__main__":
    main()
