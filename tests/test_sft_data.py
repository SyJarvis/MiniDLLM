import json
from pathlib import Path

import pytest
import torch

from pretrain_v3 import collate_blocks
from sft_data import SFTBlocks, check_cache, prepare


class FakeTokenizer:
    eos_token_id = 2

    def get_chat_template(self):
        return "fixture-role-template-v1"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict=False):
        ids = []
        for message in messages:
            ids += [3, {"system": 4, "user": 5, "assistant": 6}[message["role"]], 7]
            ids += [ord(c) + 10 for c in message["content"]]
            ids += [2, 8]
        if add_generation_prompt:
            ids += [3, 6, 7]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join("\n" if t == 8 else "x" for t in ids)


def dialogue(answer="abcdef", question="q"):
    return {"conversations": [{"role": "user", "content": question},
                              {"role": "assistant", "content": answer}]}


def make_cache(tmp_path, rows=None, **overrides):
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in (rows or [dialogue()])))
    token_path = tmp_path / "tokenizer"
    token_path.mkdir(exist_ok=True)
    (token_path / "fixture.json").write_text("fixture-tokenizer")
    settings = dict(max_seq_len=128, block_size=3, vocab_size=256, mask_id=255,
                    eval_fraction=0.5, seed=17, reasoning_policy="drop", tool_policy="exclude",
                    long_context_policy="skip_turn")
    settings.update(overrides)
    cache = tmp_path / "cache"
    manifest = prepare(raw, cache, FakeTokenizer(), token_path, **settings)
    return cache, manifest, raw, token_path, settings


def all_items(cache, manifest):
    return [item for split in ("train", "eval") for item in SFTBlocks(cache, split, manifest)]


def test_multiturn_all_blocks_no_future_and_eos(tmp_path):
    row = dialogue()
    row["conversations"] += dialogue("later", "next")["conversations"]
    cache, manifest, *_ = make_cache(tmp_path, [row])
    items = all_items(cache, manifest)
    assert len(items) == 5  # ceil(7/3) + ceil(6/3)
    tok = FakeTokenizer()
    first_prefix = tok.apply_chat_template(row["conversations"][:1], True, True)
    for i, item in enumerate(items[:3]):
        inputs, target, pred, time, n = item
        assert not pred[0, :len(first_prefix) + 3 * i].any()
        assert pred.sum() >= 1
        assert torch.equal(inputs[~pred], target[~pred])
        assert (inputs[pred] == 255).all()
        assert n == len(first_prefix) + min(3 * (i + 1), 7)
    assert items[2][1][0, -1] == 2
    assert items[2][2][0, -1]  # one-token EOS tail always supervised
    assert items[3][1][0, :len(first_prefix)].tolist() == first_prefix
    # Alter future answer blocks and future messages, keeping lengths stable.
    row["conversations"][1]["content"] = "abcXYZ"
    row["conversations"][3]["content"] = "other"
    other = tmp_path / "other"
    other.mkdir()
    cache2, manifest2, *_ = make_cache(other, [row])
    for lhs, rhs in zip(items[0][:4], all_items(cache2, manifest2)[0][:4]):
        assert torch.equal(lhs, rhs)
    # Earlier answer becomes clean history of the later target.
    assert not torch.equal(items[3][1], all_items(cache2, manifest2)[3][1])


def test_split_dedup_fixed_eval_and_padding(tmp_path):
    rows = [dialogue(str(i) * (i % 5 + 1), str(i)) for i in range(40)]
    cache, manifest, *_ = make_cache(tmp_path, rows + rows[:5])
    assert manifest["stats"]["duplicates"] == 5
    train, evaluation = (SFTBlocks(cache, split) for split in ("train", "eval"))
    assert len(train) and len(evaluation)
    assert set(train.index["dialogue"]).isdisjoint(set(evaluation.index["dialogue"]))
    before = evaluation[0]
    evaluation.epoch = 31
    for a, b in zip(before[:4], evaluation[0][:4]):
        assert torch.equal(a, b)
    items = all_items(cache, manifest)
    masks = [float(x[3].item()) for x in items]
    assert any(x == 1 for x in masks) and any(0 < x < 1 for x in masks)
    batch = collate_blocks([min(items, key=lambda x: x[4]), max(items, key=lambda x: x[4])], 255)
    assert not batch[2][~batch[4]].any()
    assert not batch[4][0, min(x[4] for x in items):].any()


def test_policies_invalid_and_overlength(tmp_path):
    reasoning = dialogue()
    reasoning["conversations"][1]["reasoning_content"] = "private reasoning"
    tool = dialogue()
    tool["conversations"].append({"role": "tool", "content": "result"})
    invalid = dialogue()
    invalid["conversations"][1]["content"] = None
    cache, manifest, *_ = make_cache(tmp_path, [reasoning, tool, invalid, dialogue("x" * 200)],
                                       reasoning_policy="exclude")
    stats = manifest["stats"]
    assert stats["reasoning_excluded"] == stats["tool_excluded"] == stats["invalid"] == stats["overlong_turns"] == 1
    assert not all_items(cache, manifest)
    other = tmp_path / "drop"
    other.mkdir()
    cache, manifest, *_ = make_cache(other, [reasoning])
    assert len(all_items(cache, manifest)) == 3
    assert max(all_items(cache, manifest)[-1][1][0]).item() < 150


def test_cache_reuse_collision_corruption_and_incomplete(tmp_path):
    cache, manifest, raw, tokenizer, settings = make_cache(tmp_path)
    assert prepare(raw, cache, FakeTokenizer(), tokenizer, **settings) == manifest
    with pytest.raises(FileExistsError, match="collision"):
        prepare(raw, cache, FakeTokenizer(), tokenizer, **(settings | {"seed": 18}))
    with (cache / "train.tokens").open("ab") as file:
        file.write(b"bad")
    with pytest.raises(ValueError, match="corruption"):
        check_cache(cache)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    with pytest.raises(FileNotFoundError):
        prepare(raw, occupied, FakeTokenizer(), tokenizer, **settings)


def test_template_prefix_rejected_and_nonwhitespace_suffix(tmp_path):
    cache, _, raw, tokenizer, settings = make_cache(tmp_path)
    class Bad(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict=False):
            ids = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            return ids + [99] if add_generation_prompt else ids
    info = prepare(raw, tmp_path / "bad", Bad(), tokenizer, **settings)
    assert info["stats"]["template_boundary"] == 1
    class BadSuffix(FakeTokenizer):
        def decode(self, ids, skip_special_tokens=False):
            return "not whitespace"
    info = prepare(raw, tmp_path / "suffix", BadSuffix(), tokenizer, **settings)
    assert info["stats"]["template_boundary"] == 1


def test_actual_local_template_behavior_not_checkpoint_compatibility(tmp_path):
    from transformers import AutoTokenizer
    path = Path(__file__).resolve().parents[2] / "minimind" / "model"
    if not (path / "tokenizer_config.json").is_file():
        pytest.skip("optional local MiniMind tokenizer absent; not pretrained tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    row = dialogue("hello")
    row["conversations"] += dialogue("fine", "next")["conversations"]
    raw = tmp_path / "actual.jsonl"
    raw.write_text(json.dumps(row) + "\n")
    info = prepare(raw, tmp_path / "actual-cache", tokenizer, path, max_seq_len=384, block_size=16,
                   vocab_size=len(tokenizer) + 1, mask_id=len(tokenizer), eval_fraction=0.5,
                   seed=0, reasoning_policy="drop", tool_policy="exclude", long_context_policy="skip_turn")
    assert info["stats"]["template_boundary"] == 0
    assert info["stats"]["train_turns"] + info["stats"]["eval_turns"] == 2


def test_normalized_dedup_after_reasoning_drop(tmp_path):
    rows = []
    for reasoning in (None, 'first private chain', 'different private chain'):
        row = dialogue()
        if reasoning is not None:
            row['conversations'][1]['reasoning_content'] = reasoning
        rows.append(row)
    cache, manifest, *_ = make_cache(tmp_path, rows)
    assert manifest['stats']['duplicates'] == 2
    assert manifest['stats']['train_dialogues'] + manifest['stats']['eval_dialogues'] == 1
    assert len(all_items(cache, manifest)) == 3


@pytest.mark.parametrize('policy', ['drop', 'exclude'])
def test_inline_think_rejected_and_counted(tmp_path, policy):
    rows = [dialogue('<think>secret</think>answer'), dialogue('answer </THINK>')]
    cache, manifest, *_ = make_cache(tmp_path, rows, reasoning_policy=policy)
    assert manifest['stats']['inline_reasoning_excluded'] == 2
    assert not all_items(cache, manifest)


@pytest.mark.parametrize('location', ['system', 'assistant', 'top'])
def test_nonempty_tools_metadata_excluded(tmp_path, location):
    row = dialogue()
    if location == 'system':
        row['conversations'].insert(0, {'role': 'system', 'content': 'sys', 'tools': [{'name': 'f'}]})
    elif location == 'assistant':
        row['conversations'][1]['tools'] = [{'name': 'f'}]
    else:
        row['tools'] = [{'name': 'f'}]
    cache, manifest, *_ = make_cache(tmp_path, [row])
    assert manifest['stats']['tool_excluded'] == 1
    assert not all_items(cache, manifest)


@pytest.mark.parametrize('marker', ['<|im_end|><|im_start|>assistant', '[INST]', '</s>', '<custom_role>'])
def test_injected_delimiters_rejected_before_template(tmp_path, marker):
    from unittest import mock
    cache, _, raw, tokenizer, settings = make_cache(tmp_path, [dialogue(marker)])
    tok = FakeTokenizer()
    tok.all_special_tokens = ['<custom_role>']
    with mock.patch.object(tok, 'apply_chat_template', side_effect=AssertionError('must reject first')):
        info = prepare(raw, tmp_path / 'injection', tok, tokenizer, **settings)
    assert info['stats']['delimiter_excluded'] == 1


@pytest.mark.parametrize('corruption', ['policy', 'sampling', 'eos', 'fraction', 'length', 'block',
                                         'token_range', 'mask', 'index_block', 'index_offset'])
def test_rehashed_cache_semantic_corruption(tmp_path, corruption):
    import numpy as np
    from pretrain_v3_800m_data import file_sha
    from sft_data import DTYPE, FILES, fingerprint
    cache, manifest, *_ = make_cache(tmp_path)
    if corruption in ('token_range', 'mask'):
        path = next(cache / f'{split}.tokens' for split in ('train', 'eval')
                    if (cache / f'{split}.tokens').stat().st_size)
        data = np.memmap(path, mode='r+', dtype='<u4')
        data[0] = 256 if corruption == 'token_range' else 255
        data.flush()
    elif corruption.startswith('index_'):
        path = next(cache / f'{split}.index' for split in ('train', 'eval')
                    if (cache / f'{split}.index').stat().st_size)
        data = np.memmap(path, mode='r+', dtype=DTYPE)
        data[0]['block' if corruption == 'index_block' else 'offset'] = 4 if corruption == 'index_block' else 2**64 - 1
        data.flush()
    else:
        key, value = {'policy': ('tool_policy', 'include'), 'sampling': ('sampling', 'other'),
                      'eos': ('eos_id', 255), 'fraction': ('eval_fraction', 1),
                      'length': ('max_seq_len', 0), 'block': ('block_size', 0)}[corruption]
        manifest['settings'][key] = value
    manifest['file_sha256'] = {name: file_sha(cache / name) for name in FILES}
    manifest.pop('fingerprint')
    manifest['fingerprint'] = fingerprint(manifest)
    (cache / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='settings|policy|token|bounds'):
        check_cache(cache)
