"""Single-turn CPU or CUDA inference for a MiniDLLM SFT checkpoint."""
import argparse
from pathlib import Path

import torch

from evaluation.eval_common import (CONTEXT_LIMIT, answer_question, load_sft_model,
                                    validate_decode_settings)
from evaluation.protocol import DECODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", "--checkpoint", type=Path,
                        default=Path("/mnt/data2/reexen_modelzoo/LargeModel/MiniDLLM/sft.pt.step180000"),
                        help="SFT checkpoint file")
    parser.add_argument("--tokenizer", type=Path, default=Path("/tokenizer"))
    parser.add_argument("--prompt", help="answer this one question and exit")
    parser.add_argument("--max-new-tokens", type=int, default=CONTEXT_LIMIT,
                        help=f"optional reply cap within the {CONTEXT_LIMIT}-token context")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="inference device (default: cpu; CUDA_VISIBLE_DEVICES selects the GPU)")
    parser.add_argument("--editing-threshold", type=float, default=None,
                        help="block editing confidence threshold in 0..1 (default: off; 0 also disables)")
    parser.add_argument("--confidence-threshold", type=float,
                        help="confirm candidates with probability at least this value in 0..1. "
                             "Use 0 for one round per block. Omit for the fixed schedule. Requires editing off.")
    parser.add_argument("--no-early-eos", dest="early_eos", action="store_false",
                        help="finish the entire block before truncating at EOS (legacy decoding)")
    parser.add_argument("--repetition-penalty", type=float, default=1.1,
                        help="finite factor >= 1 for prior-context token penalty (default: 1.1; 1 disables)")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.max_new_tokens <= CONTEXT_LIMIT:
        parser.error(f"--threads must be positive and --max-new-tokens must be in 1..{CONTEXT_LIMIT}")

    decode_options = dict(editing_threshold=args.editing_threshold,
                          repetition_penalty=args.repetition_penalty)
    if args.confidence_threshold is not None:
        decode_options["confidence_threshold"] = args.confidence_threshold
    try:
        validate_decode_settings(**decode_options)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.early_eos:
        decode_options["early_eos"] = False

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable; check PyTorch, the driver and CUDA_VISIBLE_DEVICES")

    torch.set_num_threads(args.threads)
    try:
        model, tokenizer = load_sft_model(args.weight, args.tokenizer, args.device)
    except ValueError as exc:
        parser.error(str(exc))

    if args.prompt is not None:
        try:
            print(answer_question(model, tokenizer, args.prompt, args.max_new_tokens, **decode_options))
        except ValueError as exc:
            parser.error(str(exc))
        return

    print(f"已加载 {args.weight.name}。单轮问答，每题独立，上下文 {min(CONTEXT_LIMIT, model.config.max_seq_len)} token。输入 /exit 退出。", flush=True)
    editing = "off" if not args.editing_threshold else str(args.editing_threshold)
    print(f"块内编辑: {editing}；重复惩罚: {args.repetition_penalty:g}（1 为关闭）。", flush=True)
    if args.confidence_threshold is not None:
        print(f"动态去噪阈值为 {args.confidence_threshold:g}。", flush=True)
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
