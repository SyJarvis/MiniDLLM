"""Evaluate a 10,000-step SFT checkpoint from the 1024-context scratch pretraining run."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
from transformers import AutoTokenizer

from minidllm import model as model_module
from minidllm.blocks import block_loss, collate_blocks
from minidllm.config import config_800m
from minidllm.pretrain_data import file_sha, tokenizer_sha
from minidllm.sft import model_config, validate_initialization
from minidllm.sft_data import SFTBlocks, fingerprint
from minidllm.training import configure_cuda_backends

from . import protocol
from .scoring import format_matches, score

HERE = Path(__file__).resolve().parent
SFT_FP = '09fc6b5139855242b6a77c20ac5e20945ac215f8822f3fbf2ffaf1439142a3fd'
TOKENIZER = 'cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532'
MODEL = '3ec7f649fdd7a095449169da5b7ac0c1d2289401b78adbb736b90a441daf3ddc'
ASSETS = {
    "protocol.py": "4b55a64d8a929fc0f3d2659a2be52fb48e959c224b00a1884264dcd023f50eba",
    "questions.json": "cad34260e4a017723f724d3ae5e9cf32ca22edd0eb01c6cbd7ec500c74a6e76e",
    "scoring.py": "701515176b2c847610e542cfc51d435b3035c4b83b111edc7a16f578687f1d2b",
}
INPUT_SHA = {
    'fixed': 'd61a601f8c3d473907bfe905f755617ddbb6246795cbec253afb336e596a7550',
    'long': '0d351e5a41df2446e5d39f32a0f6a5e9da0b077e3bc182839d4226fcbb182d7f',
}
SAMPLE_SHA = 'b5c12bc5a12a7391c53d6d03ecb757b484fef5882995110532d7f0efcb0a7f6a'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def write_rows(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def verify_lineage(parent, child, parent_sha, child_sha, cfg, manifest, pretrain_manifest):
    recipe = 'block_causal_1024'
    validate_initialization(parent, cfg, manifest, pretrain_recipe=recipe)
    require(parent_sha != child_sha and parent['manifest'] == pretrain_manifest
            and parent['schedule'].get('initialization') == 'random'
            and parent['step'] == parent['schedule']['updates_per_epoch'] > 0,
            'pretrain weights must be the completed random-initialized epoch on this run cache')
    contract = child['resume_contract']
    require(child.get('model_version') == 'v3-blockwise-800m-sft' and child.get('format_version') == 2
            and child['initialization'] == 'epoch1_weights_only_fresh_optimizer'
            and child['pretrain_recipe'] == recipe and 'parent_step' not in child
            and child['step'] == contract['total_steps'] == contract['sft_steps'] == 10000
            and child['sample_cursor'] == 1280000 and child['epoch'] == 0
            and math.isfinite(child['eval_loss']) and child['config'] == contract['config'] == model_config(cfg)
            and child['init_sha256'] == contract['init_sha256'] == parent_sha
            and child['cache_fingerprint'] == contract['cache_fingerprint'] == manifest['fingerprint'] == SFT_FP
            and child['manifest'] == manifest, 'SFT checkpoint does not match this run and its 10k endpoint')
    for options in (contract, child['sft_settings']):
        require(options['attention_mode'] == 'block_causal' and options['tail_mode'] == 'fixed_visible'
                and options.get('short_answer_every', 0) == 0 and options['global_batch_size'] == 128,
                'SFT sampling, attention, tail, or batch size changed')


def get_questions(tokenizer, cfg):
    require(all(file_sha(HERE / name) == expected for name, expected in ASSETS.items()),
            'frozen evaluation assets differ')
    suites = {'fixed': protocol.prepare_questions(HERE / 'questions.json', tokenizer, cfg),
              'long': protocol.long_questions(tokenizer)}
    for name, rows in suites.items():
        require(protocol.signature(rows) == INPUT_SHA[name], f'{name} prompt, IDs or references differ')
    return suites


@torch.inference_mode()
def heldout(model, cfg, dataset, n, device):
    require(len(dataset) >= n and dataset.epoch == 0, 'invalid held-out epoch or size')
    samples, groups = hashlib.sha256(), {}
    for i in range(n):
        logical = (2 * i + 1) * len(dataset) // (2 * n)
        row = dataset[logical]
        prompt_size = int((row[5] == 0).sum())
        group = 'within_384' if row[4] <= 384 else ('prompt_over_384' if prompt_size > 384 else 'long_answer_history')
        groups.setdefault(group, []).append(row)
        samples.update(dataset.cache_index(logical).to_bytes(8, 'little'))
        for tensor in (row[0], row[1], row[2], row[3], row[5]):
            samples.update(tensor.contiguous().numpy().tobytes())
    scores = {}
    for name, rows in groups.items():
        weighted_sum = 0.
        for i in range(0, len(rows), 8):
            chunk = rows[i:i + 8]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                loss = block_loss(model, collate_blocks(chunk, cfg.mask_token_id), device).item()
            require(math.isfinite(loss), 'non-finite held-out loss')
            weighted_sum += loss * len(chunk)
        scores[name] = dict(n=len(rows), mean_loss=weighted_sum / len(rows))
    scores['all'] = dict(n=n, mean_loss=sum(s['n'] * s['mean_loss'] for s in scores.values()) / n)
    return dict(sample_sha256=samples.hexdigest(), scores=scores)


def tri_state(values):
    return dict(total=len(values), passed=sum(v is True for v in values),
                failed=sum(v is False for v in values), pending=sum(v is None for v in values))


def score_predictions(results, suites, metadata):
    scores, pending = [], []
    for suite, questions in suites.items():
        predictions = [json.loads(line) for line in (results / (suite + '.jsonl')).read_text().splitlines()]
        require(len(predictions) == len(questions), 'incomplete predictions')
        for prediction, (q, ids, _) in zip(predictions, questions):
            require(prediction['id'] == q['id'] and prediction['prompt_token_ids'] == list(ids)
                    and prediction['category'] == q['category'] and prediction['metadata'] == metadata[suite], 'prediction mismatch')
            answer = prediction['answer']
            answers = [q['expected']] if suite == 'long' else q['answers']
            exact = answer in answers
            row = dict(id=q['id'], category=q['category'], eos=prediction['eos'], exact=exact,
                       answer_tokens=prediction['answer_token_count'])
            if q['category'] == 'multiblock':
                clean = prediction['generated_token_ids'][:row['answer_tokens']]
                row.update(first16=clean[:16] == prediction['reference_token_ids'][:16],
                           format=format_matches(q['form'], answer.strip()))
            else:
                if suite == 'fixed':
                    verdict = score(q, answer)
                    content = verdict['content']
                    row['format'] = verdict['format']
                    row['joint'] = content if row['format'] else False
                else:
                    content = True if exact else (False if not answer.strip() or answer == q['other'] else None)
                    row['pair'] = q['pair']
                row.update(content=content, correct_nonblank_eos=content if row['eos'] else False)
                if content is None:
                    pending.append(dict(id=q['id'], category=q['category'], prompt=q['prompt'], expected=answers, answer=answer))
            scores.append(row)
    short = [r for r in scores if r['category'] not in ('multiblock', 'long')]
    multi = [r for r in scores if r['category'] == 'multiblock']
    long = [r for r in scores if r['category'] == 'long']
    write_rows(results / 'scores.jsonl', scores)
    write_rows(results / 'pending_review.jsonl', pending)
    def counts(rows, keys):
        return {k: tri_state([r[k] for r in rows]) for k in keys}
    pairs = [[r for r in long if r['pair'] == n] for n in range(1, 17)]
    require(all(len(pair) == 2 for pair in pairs), 'incomplete long retrieval pairs')
    paired = {metric: tri_state([False if any(r[metric] is False for r in pair) else
                                 (True if all(r[metric] is True for r in pair) else None)
                                 for pair in pairs]) for metric in ('exact', 'content')}
    return dict(short60=counts(short, ('content', 'format', 'joint', 'exact', 'eos', 'correct_nonblank_eos')),
                multiblock8=counts(multi, ('exact', 'first16', 'format', 'eos')),
                long32=counts(long, ('content', 'exact', 'eos')), long_pairs16=paired, pending_review_n=len(pending))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='directory containing cache/manifest.json and out/{pretrain.pt.epoch1,sft.pt.step10000}')
    parser.add_argument('--sft-cache', type=Path, required=True, help='frozen 1024 SFT cache')
    parser.add_argument('--tokenizer', type=Path, required=True, help='local tokenizer directory')
    args = parser.parse_args(argv)
    root = args.run_dir.resolve()
    cache = args.sft_cache.resolve()
    tok_dir = args.tokenizer.resolve()
    require(torch.cuda.device_count() == 1, 'expose one CUDA GPU for this evaluation')
    results = root / 'results'
    require(not results.exists() or not any(results.iterdir()), 'results already present')
    require(tokenizer_sha(tok_dir) == TOKENIZER and file_sha(model_module.__file__) == MODEL,
            'tokenizer or inference model implementation differs from frozen comparison')
    manifest = json.loads((cache / 'manifest.json').read_text())
    require(manifest['fingerprint'] == SFT_FP == fingerprint({k: v for k, v in manifest.items() if k != 'fingerprint'})
            and manifest['tokenizer_sha256'] == TOKENIZER
            and all(file_sha(cache / f) == manifest['file_sha256'][f] for f in ('eval.index', 'eval.tokens')),
            'held-out cache or manifest differs')
    cfg = config_800m('cpu')
    cfg.max_seq_len, cfg.rope_theta = 1024, 10000.0
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, trust_remote_code=False)
    suites = get_questions(tok, cfg)
    pt_path, sft_path = root / 'out/pretrain.pt.epoch1', root / 'out/sft.pt.step10000'
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    parent_sha, sft_sha = file_sha(pt_path), file_sha(sft_path)
    parent, child = load(pt_path), load(sft_path)
    verify_lineage(parent, child, parent_sha, sft_sha, cfg, manifest, json.loads((root / 'cache/manifest.json').read_text()))
    torch.manual_seed(0)
    torch.set_num_threads(4)
    configure_cuda_backends()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model_module.MiniDLLM(cfg)
    model.load_state_dict(child['model_state_dict'], strict=True)
    del parent, child
    model.float().cuda().eval()
    base = dict(step=10000, checkpoint=str(sft_path), checkpoint_sha256=sft_sha, init_sha256=parent_sha,
                pretrain_recipe='block_causal_1024', cache_fingerprint=SFT_FP, tokenizer_sha256=TOKENIZER,
                model_sha256=MODEL, training_attention='block_causal', decoder_attention='block_causal',
                training_context=1024, inference_context=1024, generation=protocol.DECODE, device='cuda',
                dtype='float32', tf32=False, pytorch=str(torch.__version__), runner_sha256=ASSETS['protocol.py'],
                evaluator_sha256=file_sha(__file__))
    with tempfile.TemporaryDirectory(prefix='.sft-eval-', dir=root) as temp:
        stage = Path(temp) / 'results'
        stage.mkdir()
        metas = {}
        for suite, rows in suites.items():
            metas[suite] = dict(base, suite=suite, inputs_sha256=INPUT_SHA[suite],
                                questions_sha256=ASSETS['questions.json'] if suite == 'fixed' else INPUT_SHA[suite])
            if suite == 'long':
                rows = [(q | {'answers': [q['expected']]}, ids, refs) for q, ids, refs in rows]
            protocol.generate(stage / (suite + '.jsonl'), rows, tok, model, cfg, metas[suite], 'cuda')
        metrics = score_predictions(stage, suites, metas)
        configure_cuda_backends()  # Match the BF16 loss run, which enables matmul TF32.
        ds = SFTBlocks(cache, 'eval', manifest, block_causal=True, tail_mode='fixed_visible')
        loss = heldout(model, cfg, ds, 4096, 'cuda')
        require(loss['sample_sha256'] == SAMPLE_SHA, '4096 held-out sample inputs differ from baseline')
        write_json(stage / 'heldout.json', dict(loss, checkpoint_sha256=sft_sha, cache_fingerprint=SFT_FP, dtype='bfloat16'))
        files = {p.name: file_sha(p) for p in stage.iterdir()}
        write_json(stage / 'summary.json', dict(status='complete', fixed_n=68, long_n=32, heldout_n=4096,
                   checkpoint_sha256=sft_sha, pretrain_sha256=parent_sha, cache_fingerprint=SFT_FP,
                   heldout_loss=loss['scores']['all']['mean_loss'], metrics=metrics, files_sha256=files))
        os.rename(stage, results)
    print(f'Published {results}/summary.json', flush=True)


if __name__ == '__main__':
    main()
