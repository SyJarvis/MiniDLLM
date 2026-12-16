"""Probe raw-English continuation and repetition with a MiniDLLM pretrain checkpoint.

The prompts are plain text: no chat template and no automatically appended special token.
For Qwen3 checkpoints, stopping uses the document EOT rather than the chat-turn EOS.
Token counts and distinct-token ratios cover visible continuation tokens, not that EOT/EOS.
This is a qualitative probe, not a semantic correctness benchmark.
"""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from evaluation.eval_pretrain import (load_inputs, render_tokens, require,  # noqa: E402
                                      validate_tokenizer, visible)
from minidllm.config import QWEN3_MODEL_VERSION  # noqa: E402
from minidllm.model import MiniDLLM  # noqa: E402
from minidllm.pretrain_data import file_sha  # noqa: E402

DEFAULT_PROMPTS = (
    "Artificial intelligence is",
    "The capital of France is",
    "Photosynthesis is the process by which",
    "Water boils at",
    "Python is a programming language that",
    "In the 18th century the Industrial Revolution",
)


def range_01(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be finite and in 0..1")
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--weight", dest="checkpoint", type=Path, required=True,
                        help="V3/V4 pretraining checkpoint; intermediate .stepN files are supported")
    parser.add_argument("--tokenizer", "--tokenizer_path", dest="tokenizer", type=Path, required=True,
                        help="local tokenizer whose digest must match the checkpoint")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path, help="matching cache for a legacy JSONL checkpoint")
    source.add_argument("--index-dir", "--index_dir", dest="index_dir", type=Path,
                        help="FineWeb MMIDIDX directory identified by a Qwen3 checkpoint manifest")
    parser.add_argument("--prompts", help="comma-separated prompts, or a UTF-8 file with one per line")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--steps-per-block", type=int, default=16)
    parser.add_argument("--greedy", action="store_true", help="argmax instead of multinomial sampling")
    parser.add_argument("--temperature", type=nonnegative, default=0.7)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the first prompt; following prompts increment it")
    parser.add_argument("--repetition-penalty", type=nonnegative, default=1.0)
    parser.add_argument("--editing-threshold", type=range_01, default=None)
    parser.add_argument("--confidence-threshold", type=range_01, default=None)
    parser.add_argument("--no-early-eos", dest="early_eos", action="store_false",
                        help="finish the block before truncating at EOT/EOS")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--trust-tokenizer-code", action="store_true",
                        help="allow local tokenizer Python after verifying its checkpoint-bound digest")
    parser.add_argument("--json-out", type=Path, help="new JSON result file; never overwrites")
    parser.add_argument("--show-ids", "--show_ids", dest="show_ids", action="store_true")
    args = parser.parse_args(argv)
    if min(args.max_new_tokens, args.block_size, args.steps_per_block, args.threads) < 1:
        parser.error("generation lengths and threads must be positive")
    if args.repetition_penalty < 1:
        parser.error("--repetition-penalty must be >= 1")
    if args.confidence_threshold is not None and (args.editing_threshold or 0) > 0:
        parser.error("--confidence-threshold cannot be combined with positive --editing-threshold")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("--device mps requested but MPS is unavailable")
    return args


def parse_prompts(value):
    if value is None:
        prompts = list(DEFAULT_PROMPTS)
    elif Path(value).is_file():
        lines = Path(value).read_text(encoding="utf-8").splitlines()
        prompts = [line.strip() for line in lines if line.strip()]
    else:
        prompts = [item.strip() for item in value.split(",") if item.strip()]
    require(prompts, "no non-empty prompts")
    return prompts


@torch.inference_mode()
def load_pretrain_model(args):
    """Verify pretraining data, tokenizer and architecture before doing raw continuation."""
    saved, cfg, manifest = load_inputs(args.checkpoint, args.cache, args.tokenizer, args.seed,
                                       index_dir=args.index_dir)[:3]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                              trust_remote_code=args.trust_tokenizer_code)
    validate_tokenizer(tokenizer, cfg, manifest["eos_id"],
                       qwen3=saved["model_version"] == QWEN3_MODEL_VERSION)
    with torch.random.fork_rng(devices=[]):
        model = MiniDLLM(cfg)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=file_sha(args.checkpoint),
                    model_version=saved["model_version"], checkpoint_kind=saved.get("checkpoint_kind"),
                    checkpoint_step=saved.get("step"), checkpoint_epoch=saved.get("epoch"),
                    tokenizer_sha256=manifest["tokenizer_sha256"], pretrain_eos_id=manifest["eos_id"],
                    config=saved["config"], schedule=saved["schedule"],
                    device=args.device, generation_precision="fp32")
    del saved
    model.float().to(args.device).eval()
    return model, tokenizer, manifest["eos_id"], metadata


@torch.inference_mode()
def generate_continuation(model, tokenizer, prompt, eos, args, seed):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    require(prompt_ids, "prompt is empty after tokenization")
    require(len(prompt_ids) + args.max_new_tokens <= model.config.max_seq_len,
            f"prompt ({len(prompt_ids)} tokens) plus generation exceeds the "
            f"{model.config.max_seq_len}-token context")
    require(model.config.mask_token_id not in prompt_ids, "prompt contains the diffusion MASK token")
    torch.set_num_threads(args.threads)
    torch.manual_seed(seed)
    settings = dict(gen_len=args.max_new_tokens, block_size=args.block_size,
                    steps_per_block=args.steps_per_block, temperature=args.temperature,
                    sample=not args.greedy, editing_threshold=args.editing_threshold,
                    repetition_penalty=args.repetition_penalty, eos_token_id=eos,
                    confidence_threshold=args.confidence_threshold)
    early_eos_off = False if args.early_eos else True
    if early_eos_off:
        settings["early_eos"] = False
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=args.device)
    sequence = model.generate_blockwise(prompt, **settings).tolist()
    returned = sequence[len(prompt_ids):]
    require(sequence[:len(prompt_ids)] == prompt_ids and 0 < len(returned) <= args.max_new_tokens,
            "decoder changed the prompt or returned an invalid length")
    hit_eos = returned[-1] == eos
    token_ids = visible(returned, eos)
    require(model.config.mask_token_id not in token_ids, "decoder emitted a MASK token")
    return dict(prompt_tokens=len(prompt_ids), prompt_ids=prompt_ids,
                text=render_tokens(tokenizer, token_ids, model.config.mask_token_id),
                token_ids=token_ids, returned_token_ids=returned,
                new_tokens=len(token_ids), hit_eos=hit_eos, seed=seed)


def write_json(path, payload):
    if path is not None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


def main(argv=None):
    args = parse_args(argv)
    prompts = parse_prompts(args.prompts)
    model, tokenizer, eos, metadata = load_pretrain_model(args)
    results = []
    for index, prompt in enumerate(prompts):
        reply = generate_continuation(model, tokenizer, prompt, eos, args, args.seed + index)
        distinct = len(set(reply["token_ids"]))
        result = {"prompt": prompt, **reply, "distinct_tokens": distinct,
                  "distinct_ratio": distinct / reply["new_tokens"] if reply["new_tokens"] else 0.0}
        results.append(result)
        print(f"\nPrompt: {prompt}\nContinuation: {reply['text']}\n"
              f"new_tokens={reply['new_tokens']} hit_eos={reply['hit_eos']}", flush=True)
        if args.show_ids:
            print(f"prompt_ids={reply['prompt_ids']} token_ids={reply['token_ids']} "
                  f"returned_token_ids={reply['returned_token_ids']}")
    total = sum(item["new_tokens"] for item in results)
    summary = dict(prompts=len(results), total_new_tokens=total, avg_new_tokens=total / len(results),
                   eos_hits=sum(item["hit_eos"] for item in results),
                   distinct_token_ratio=sum(item["distinct_tokens"] for item in results) / total if total else 0.0,
                   distinct_token_method="sum of per-prompt unique visible tokens / visible tokens; excludes EOT/EOS",
                   seed=args.seed, greedy=args.greedy, temperature=args.temperature,
                   max_new_tokens=args.max_new_tokens, block_size=args.block_size,
                   steps_per_block=args.steps_per_block, repetition_penalty=args.repetition_penalty,
                   editing_threshold=args.editing_threshold, confidence_threshold=args.confidence_threshold,
                   early_eos=args.early_eos, pretrain_eos_id=eos, tokenizer_eos_id=tokenizer.eos_token_id)
    payload = {"model": metadata, "summary": summary, "results": results}
    print("\n" + json.dumps(summary, ensure_ascii=False), flush=True)
    write_json(args.json_out, payload)
    return payload


if __name__ == "__main__":
    main()
