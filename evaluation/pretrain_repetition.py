"""Compare a completed new-architecture epoch with the frozen mask-only baseline.

The archived decoder and scorers are loaded unchanged after SHA-256 checks.
The baseline must reproduce every archived token before new results publish.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from minidllm import model as model_module
from minidllm.config import config_800m
from minidllm.pretrain_data import CachedBlocks, tokenizer_sha
from minidllm.training import configure_cuda_backends


BASELINE_SHA = "fc8b97a474903dfd76a47ded7aacff57255e1b2bfc467bea276e151683363cf6"
LEGACY_MODEL_SHA = "78e210600e5f7d86be73a2a49f62749d0a6e24376e2e31af5d1f8ad0a39b5215"
ARCHIVE_SHA = "65aa7960b92f76731cc2e3f27d8cc24515e1a543337c496ce71fa67f0fddc03c"
CACHE_SHA = "44cdd269dc5f8f8f3d78c334edb3242709427beab7b1550749e5fd49b6a3d785"
TOKENIZER_SHA = "cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532"
CORPUS_SHA = "1b0567a26949c2ce7f8c25d692a22f7ad3623d94eed571bb50cadd44a84a0ec2"
PRICE_SHA = "80b750ea5b0a1d60f1e774f015f7eb0de365d0c13956d38a7c18831b4ca2b17b"
FIVE_SHA = "f984753dbc7a6a043f43922e99630000acc24672bb34df4d732ffd1fd7d1d29a"
FIVE_GENERATED_SHA = "bdf31d85b1d1fba911198c9a8c47a9a66969b729e620f95c58df964f59f5176a"
HELPERS = {
    "decoder": "f6224ce6200e9d4b081d7d204b257483ce6ab5b5083f952bf0847ef921ef7b4c",
    "summarize_edit": "6ec728c3534099f59bc137209cbbf8a4b414cee8e75181c87a8a8bd70cbec969",
    "price_report": "c56d44a093a12c9fa1113b798614839c37c3bfca41dc6246a0d0280b9cb9426e",
}
ARCHITECTURE = dict(use_qk_norm=True, partial_rotary_factor=0.5, tie_word_embeddings=False)
LEGACY_ARCHITECTURE = dict(use_qk_norm=False, partial_rotary_factor=1.0, tie_word_embeddings=True)


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_module(path, expected, name):
    require(sha(path) == expected, f"source SHA differs: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def documents(rows):
    return [(r["doc"], r["prompt_ids"], r["reference_ids"]) for r in rows]


def load_archive(archive):
    require(sha(archive / "manifest.json") == ARCHIVE_SHA, "archive identity differs")
    manifest = read(archive / "manifest.json")
    require(manifest["parent_sha256"] == BASELINE_SHA, "archive baseline differs")
    for name in ("off.jsonl", "on.jsonl", "summary.json", "price_report.json", "price_trace.json"):
        require(sha(archive / "results" / name) == manifest["results_sha256"][name], f"archive differs: {name}")
    require(sha(archive / "price_input.json") == PRICE_SHA, "price input differs")
    helpers = {key: checked_module(archive / (key + ".py"), value, "frozen_" + key)
               for key, value in HELPERS.items()}
    old = {mode: helpers["summarize_edit"].read_rows(archive / "results" / (mode + ".jsonl"))
           for mode in ("off", "on")}
    corpus = documents(old["off"])
    encoded = json.dumps(corpus, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(encoded).hexdigest() == CORPUS_SHA and documents(old["on"]) == corpus,
            "archived 256 inputs differ")
    return helpers, old, manifest


def checkpoint_config(saved, legacy=False):
    values = saved["config"]
    expected = LEGACY_ARCHITECTURE if legacy else ARCHITECTURE
    require(legacy or all(key in values for key in ARCHITECTURE), "new checkpoint must declare all architecture fields")
    for key, value in expected.items():
        actual = values.get(key, value) if legacy else values[key]
        require(type(actual) is type(value) and actual == value, f"unexpected architecture: {key}")
    cfg = config_800m("cpu")
    for key, value in {**values, **expected}.items():
        setattr(cfg, key, value)
    cfg.block_time_mode = "global"
    return cfg


def check_checkpoint(saved, manifest, legacy):
    schedule = saved["schedule"]
    require(saved["model_version"] == "v3-blockwise-800m" and saved["format_version"] == 1
            and saved["epoch"] == saved["sampler_epoch"] == 1
            and saved["step"] == schedule["updates_per_epoch"] == 119093, "not the completed epoch")
    require(saved["manifest"] == manifest and schedule["pretrain_recipe"] == "block_causal_1024"
            and schedule["initialization"] == "random" and schedule.get("objective", "mask_only") == "mask_only"
            and schedule.get("block_time_mode", "global") == "global", "training recipe or cache differs")
    cfg = checkpoint_config(saved, legacy)
    require((cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len) == (6401, 6400, 1024), "tokenizer/context differs")
    return cfg


def native_off(model, prompt):
    output = model.generate_blockwise(torch.tensor(prompt, device=next(model.parameters()).device), gen_len=48,
        block_size=16, steps_per_block=16, temperature=1.0, sample=False,
        editing_threshold=None, repetition_penalty=1.0).tolist()
    require(output[:16] == prompt and len(output) == 64, "native decoder changed prompt or length")
    return output[16:]


def paired_summary(scorer, old, new, draws):
    require(documents(old) == documents(new), "paired input mismatch")
    a, b = ([scorer.visible(row["normal"]) for row in arm] for arm in (old, new))
    common = [min(len(x), len(y)) for x, y in zip(a, b)]
    truth = [scorer.visible(row["reference_ids"]) for row in old]
    result = dict(lengths=dict(original=scorer.lengths(a), new=scorer.lengths(b), reference=scorer.lengths(truth)))
    for name, left, right, refs in (("before_eos", a, b, truth),
                                   ("common_length", [s[:n] for s, n in zip(a, common)],
                                    [s[:n] for s, n in zip(b, common)], [s[:n] for s, n in zip(truth, common)])):
        bands = scorer.summarize_repeats(left, right, draws)
        result[name] = {}
        for band, row in bands.items():
            low, high = scorer.BANDS[band]
            reference = scorer.rates(np.array([scorer.count_trigrams(seq, low, high) for seq in refs], dtype=np.int64))
            paired = {key: dict(new_minus_original_pp=value["on_minus_off_pp"],
                                document_paired_ci95_pp=value["document_paired_ci95_pp"],
                                valid_replicates=value["valid_replicates"]) for key, value in row["paired"].items()}
            result[name][band] = dict(original=row["off"], new=row["on"], reference=reference, paired=paired)
    return result


def rank0_check(action):
    error = [None]
    if dist.get_rank() == 0:
        try:
            action()
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(error, src=0)
    require(error[0] is None, error[0])


def validate_inputs(args, corpus, price, five):
    require(sha(args.cache / "manifest.json") == CACHE_SHA, "cache manifest differs")
    manifest = read(args.cache / "manifest.json")
    require(tokenizer_sha(args.tokenizer) == TOKENIZER_SHA, "tokenizer differs")
    for name in ("holdout.index", "holdout.tokens"):
        require(sha(args.cache / name) == manifest["file_sha256"][name], f"cache file differs: {name}")
    ds = CachedBlocks(args.cache, "holdout", 16, 6400, seed=713, recipe="block_causal_1024")
    actual = []
    for doc, (offset, size) in enumerate(ds.index):
        ids = ds.tokens[int(offset):int(offset) + int(size)].tolist()
        body = ids[:-1] if ids[-1] == 2 else ids
        if len(body) >= 64:
            actual.append((doc, body[:16], body[16:64]))
    require(actual == corpus and len(ds) == 512, "heldout cache differs from 256 archived documents")
    train = CachedBlocks(args.cache, "train", 16, 6400, seed=0, recipe="block_causal_1024")
    for sample in five:
        offset, size = train.index[sample["train_cache_index"]]
        ids = train.tokens[int(offset):int(offset) + min(int(size), 64)].tolist()
        require(ids == sample["prompt_ids"] + sample["reference_ids"], "fixed training example differs")
    require(all(five[-1][key] == price[key] for key in ("raw_line", "prompt_ids", "reference_ids")), "price/five mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "baseline", "legacy-model", "archive", "cache", "tokenizer", "five-inputs", "five-baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--model-sha256", required=True)
    args = parser.parse_args(argv)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    require(world == 8 and rank == int(os.environ["LOCAL_RANK"]), "expected eight local GPU ranks")
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    configure_cuda_backends()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = False
    dist.init_process_group("gloo")
    try:
        helpers, archived, archive_manifest = load_archive(args.archive)
        scorer, decoder, price_tools = (helpers[key] for key in ("summarize_edit", "decoder", "price_report"))
        corpus = documents(archived["off"])
        price = read(args.archive / "price_input.json")
        require(sha(args.five_inputs) == FIVE_SHA and sha(args.five_baseline) == FIVE_GENERATED_SHA, "fixed five files differ")
        five, five_old = read(args.five_inputs)["samples"], read(args.five_baseline)["samples"]
        require(sha(model_module.__file__) == args.model_sha256, "new model source differs")
        legacy_module = checked_module(args.legacy_model, LEGACY_MODEL_SHA, "frozen_baseline_model")
        stage = args.output.with_name(args.output.name + ".partial")

        def preflight():
            require(not args.output.exists() and not stage.exists(), "output already exists")
            require(sha(args.checkpoint) == args.checkpoint_sha256 and sha(args.baseline) == BASELINE_SHA, "checkpoint SHA differs")
            validate_inputs(args, corpus, price, five)
            stage.mkdir(parents=True)
        rank0_check(preflight)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
        require(tok.eos_token_id == 2, "EOS differs")
        render = lambda ids: tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        manifest = read(args.cache / "manifest.json")
        generated, traces, examples, prices = {}, {}, {}, {}
        metadata = {}
        with torch.inference_mode():
            for arm, path, module in (("original", args.baseline, legacy_module), ("new", args.checkpoint, model_module)):
                saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                cfg = check_checkpoint(saved, manifest, arm == "original")
                metadata[arm] = dict(config=saved["config"], schedule=saved["schedule"], eval_loss=saved["eval_loss"])
                model = module.MiniDLLM(cfg)
                model.load_state_dict(saved["model_state_dict"], strict=True)
                del saved
                model.float().cuda().eval()
                shard = {mode: [] for mode in ("off", "on")}
                for n, (doc, prompt, reference) in enumerate(corpus[rank::world]):
                    for mode in shard:
                        item = decoder.decode(model, prompt, editing=mode == "on")
                        if arm == "original":
                            require(item["ids"] == archived[mode][doc]["normal"], f"baseline {mode} tokens differ at doc {doc}")
                        if mode == "off" and n == 0:
                            require(native_off(model, prompt) == item["ids"], "native greedy differs")
                        shard[mode].append(dict(doc=doc, prompt_ids=prompt, reference_ids=reference, normal=item["ids"],
                            prompt=render(prompt), reference=render(reference), answer=render(scorer.visible(item["ids"])),
                            blocks=item["blocks"], edit_positions=item["edit_positions"]))
                    if rank == 0 and (n + 1) % 8 == 0:
                        print(f"[{arm}] rank0 completed {n + 1}/32 documents, off/on", flush=True)
                write_json(stage / f"{arm}.rank{rank}.json", shard)
                if rank == 0:
                    traces[arm] = {mode: decoder.decode(model, price["prompt_ids"], editing=mode == "on", trace=True) for mode in shard}
                    require(native_off(model, price["prompt_ids"]) == traces[arm]["off"]["ids"], "native price greedy differs")
                    prices[arm] = {mode: price_tools.analyze_run(traces[arm][mode], mode == "on", render) for mode in shard}
                    examples[arm] = [decoder.decode(model, row["prompt_ids"], editing=False)["ids"] for row in five]
                    if arm == "original":
                        old_price = read(args.archive / "results/price_report.json")
                        old_trace = read(args.archive / "results/price_trace.json")
                        require(all(prices[arm][mode] == old_price[mode] and traces[arm][mode]["ids"] == old_trace[mode]["ids"] for mode in shard), "baseline price differs")
                        require(examples[arm] == [row["generated_token_ids"] for row in five_old], "baseline fixed five tokens differ")
                    require(examples[arm][-1] == traces[arm]["off"]["ids"], "repeated price decode differs")
                shards = [None] * world if rank == 0 else None
                dist.gather_object(shard, shards, dst=0)
                if rank == 0:
                    generated[arm] = {mode: sorted([row for chunk in shards for row in chunk[mode]], key=lambda row: row["doc"]) for mode in shard}
                del model
                torch.cuda.empty_cache()
                dist.barrier()
        if rank == 0:
            indices = np.random.default_rng(scorer.SEED).integers(0, 256, size=(scorer.BOOTSTRAP_DRAWS, 256))
            draws = np.array([np.bincount(row, minlength=256) for row in indices], dtype=np.int64)
            for arm, modes in generated.items():
                for mode, rows in modes.items():
                    with (stage / f"{arm}.{mode}.jsonl").open("x") as stream:
                        for row in rows:
                            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            write_json(stage / "price_trace.json", dict(input=price, **traces))
            five_rows = [dict(sample, **{arm: dict(ids=values[i], answer=render(scorer.visible(values[i]))) for arm, values in examples.items()}) for i, sample in enumerate(five)]
            write_json(stage / "five_examples.json", dict(split="fixed training examples; excluded from 256 heldout metrics", samples=five_rows))
            summary = dict(status="complete", n_docs=256, main_comparison="off", checkpoint_sha256=args.checkpoint_sha256,
                original_checkpoint_sha256=BASELINE_SHA, new_model_sha256=args.model_sha256, old_model_sha256=LEGACY_MODEL_SHA,
                evaluator_sha256=sha(__file__), helpers_sha256=HELPERS, prompt_corpus_sha256=CORPUS_SHA,
                archive_manifest_sha256=ARCHIVE_SHA, price_input_sha256=PRICE_SHA,
                five_inputs_sha256=FIVE_SHA, five_baseline_sha256=FIVE_GENERATED_SHA,
                cache_manifest_sha256=CACHE_SHA, tokenizer_sha256=TOKENIZER_SHA, settings=archive_manifest["settings"],
                baseline_reproduction=dict(documents_each_mode=256, modes=["off", "on"], all_48_tokens_exact=True,
                                           price_both_modes_exact=True, fixed_five_off_exact=True, native_off_checks_per_model=9),
                checkpoints=metadata, repetition={mode: paired_summary(scorer, generated["original"][mode], generated["new"][mode], draws) for mode in ("off", "on")},
                price=prices, method=read(args.archive / "results/summary.json")["method"],
                files_sha256={p.name: sha(p) for p in stage.iterdir()})
            write_json(stage / "summary.json", summary)
            stage.rename(args.output)
            print(f"Published {args.output / 'summary.json'}", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
