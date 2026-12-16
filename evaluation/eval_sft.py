"""Answer a fixed or supplied list of questions with a MiniDLLM 800M SFT checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.eval_common import (CONTEXT_LIMIT, answer_question, load_sft_model,  # noqa: E402
                                    validate_decode_settings)

QUESTIONS = (
    "你好",
    "解释什么是机器学习",
    "什么是大语言模型",
    "推荐一些中国的美食",
    '将"你好,世界"翻译为英文',
    "太阳系的8大行星分别是什么",
    "海水为什么是咸的？",
    "使用python编写一个斐波拉契函数"
)


def read_questions(args):
    if args.questions_file is not None:
        lines = args.questions_file.read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]
    if args.question:
        return list(args.question)
    return list(QUESTIONS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", "--checkpoint", type=Path, required=True, help="SFT checkpoint file")
    parser.add_argument("--tokenizer", type=Path, required=True, help="MindLM tokenizer directory")
    parser.add_argument("--question", action="append",
                        help="question to answer; repeat for several (default: built-in list)")
    parser.add_argument("--questions-file", type=Path, help="UTF-8 file with one question per line")
    parser.add_argument("--max-new-tokens", type=int, default=CONTEXT_LIMIT,
                        help=f"optional reply cap within the {CONTEXT_LIMIT}-token context")
    parser.add_argument("--no-early-eos", dest="early_eos", action="store_false",
                        help="finish the entire block before truncating at EOS (legacy decoding)")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--editing-threshold", type=float, default=None,
                        help="block editing confidence threshold in 0..1 (default: off)")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="finite factor >= 1 for prior-context token penalty (default: 1, off)")
    parser.add_argument("--json-out", type=Path, help="optional path for the full results as JSON")
    args = parser.parse_args(argv)
    if args.threads < 1 or not 1 <= args.max_new_tokens <= CONTEXT_LIMIT:
        parser.error(f"--threads must be positive and --max-new-tokens must be in 1..{CONTEXT_LIMIT}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    try:
        validate_decode_settings(args.editing_threshold, args.repetition_penalty)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    questions = read_questions(args)
    torch.set_num_threads(args.threads)
    try:
        model, tokenizer = load_sft_model(args.weight, args.tokenizer, args.device)
    except ValueError as exc:
        raise SystemExit(str(exc))
    results = []
    for question in questions:
        answer = answer_question(model, tokenizer, question, args.max_new_tokens,
                                 editing_threshold=args.editing_threshold,
                                 repetition_penalty=args.repetition_penalty, early_eos=args.early_eos)
        results.append({"question": question, "answer": answer})
        print(f"用户: {question}\n助手: {answer if answer else '（空回复）'}\n", flush=True)
    summary = {"weight": args.weight.name, "questions": len(results), "device": args.device,
               "max_new_tokens": args.max_new_tokens, "editing_threshold": args.editing_threshold,
               "repetition_penalty": args.repetition_penalty, "early_eos": args.early_eos}
    print(json.dumps(summary, ensure_ascii=False))
    payload = {"summary": summary, "results": results}
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()
