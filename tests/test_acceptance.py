"""Acceptance checks use tiny models and in-memory tokens; the real corpus is external."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from evaluation import evaluate, protocol
from minidllm.model import MiniDLLM
from minidllm.sft import model_config
from minidllm.sft_data import SFTBlocks
from test_sft_data import dialogue, make_cache
from test_sft_from_block_pretrain import block_epoch1


def test_generation_and_pending_review(tmp_path):
    class CharacterTokenizer:
        eos_token_id = 2

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(i - 3) if i > 2 else "<EOS>" for i in ids)

    tok = CharacterTokenizer()
    cfg = SimpleNamespace(vocab_size=120000)
    questions = json.loads((evaluate.HERE / "questions.json").read_text())
    fixed = [(q, [i + 100], [ord(c) + 3 for c in q["answers"][0]] if q["category"] == "multiblock" else None)
             for i, q in enumerate(questions)]
    long = []
    for pair in range(1, 17):
        for variant, expected, other in (("a", "青梨", "白桃"), ("b", "白桃", "青梨")):
            row = dict(id=f"long_{pair:02d}_{variant}", category="long", pair=pair,
                       prompt="读取记录", expected=expected, other=other)
            long.append((row, [200 + len(long)], [ord(c) + 3 for c in expected]))
    suites = {"fixed": fixed, "long": long}
    metas = {name: {"suite": name} for name in suites}
    answer_ids = {}
    for suite, rows in suites.items():
        for i, (q, ids, _) in enumerate(rows):
            answer = (q['expected'] if suite == 'long' else q['answers'][0])
            if i == 0:
                answer = '另一种说法，请核对。'
            if i == 1:
                answer = ''
            answer_ids[tuple(ids)] = [ord(char) + 3 for char in answer]
    class Echo:
        def generate_blockwise(self, prompt, **kwargs):
            assert kwargs == protocol.DECODE and kwargs['editing_threshold'] is None
            keys = prompt.tolist()
            ans = answer_ids[tuple(keys)]
            return torch.tensor(keys + ans + [tok.eos_token_id] * (80 - len(ans)))
    for name, rows in suites.items():
        predicted = [(q | {'answers': [q['expected']]}, ids, refs) for q, ids, refs in rows] if name == 'long' else rows
        protocol.generate(tmp_path / (name + '.jsonl'), predicted, tok, Echo(), cfg, metas[name], 'cpu')
    stats = evaluate.score_predictions(tmp_path, suites, metas)
    assert stats['short60']['content'] == {'total': 60, 'passed': 58, 'failed': 1, 'pending': 1}
    assert stats['multiblock8']['exact']['passed'] == 8
    assert stats['long32']['content'] == {'total': 32, 'passed': 30, 'failed': 1, 'pending': 1}
    assert [json.loads(l)['id'] for l in (tmp_path / 'pending_review.jsonl').read_text().splitlines()] == ['fact_01','long_01_a']
    assert len((tmp_path / 'scores.jsonl').read_text().splitlines()) == 100


def test_new_lineage_and_heldout_fixture(tmp_path):
    torch.set_num_threads(1)
    rows = [dialogue('ans' + str(i), 'q' + str(i)) for i in range(80)]
    cache, manifest, *_ = make_cache(tmp_path, rows, block_size=16, max_seq_len=1024)
    cfg, parent = block_epoch1(manifest)
    parent['schedule'].update(initialization='random', updates_per_epoch=3)
    parent['step'] = 3
    ds = SFTBlocks(cache, 'eval', manifest, block_causal=True, tail_mode='fixed_visible')
    model = MiniDLLM(cfg).eval()
    model.load_state_dict(parent['model_state_dict'])
    result = evaluate.heldout(model, cfg, ds, 12, 'cpu')
    assert result['scores']['all']['n'] == 12 and math.isfinite(result['scores']['all']['mean_loss'])
    assert result == evaluate.heldout(model, cfg, ds, 12, 'cpu')
    manifest = dict(manifest, fingerprint=evaluate.SFT_FP)
    con = dict(config=model_config(cfg), attention_mode='block_causal', tail_mode='fixed_visible', global_batch_size=128,
               init_sha256='parent', cache_fingerprint=evaluate.SFT_FP, sft_steps=10000, total_steps=10000)
    child = dict(model_version='v3-blockwise-800m-sft', format_version=2, initialization='epoch1_weights_only_fresh_optimizer',
                 pretrain_recipe='block_causal_1024', sample_cursor=1280000, epoch=0, step=10000, eval_loss=4., config=model_config(cfg),
                 cache_fingerprint=evaluate.SFT_FP, init_sha256='parent', manifest=manifest, resume_contract=con, sft_settings=con)
    evaluate.verify_lineage(parent, child, 'parent', 'child', cfg, manifest, parent['manifest'])
    for bad in (dict(init_sha256='legacy-parent'), dict(step=7000), dict(parent_step=3000)):
        with pytest.raises(ValueError):
            evaluate.verify_lineage(parent, child | bad, 'parent', 'child', cfg, manifest, parent['manifest'])
