"""Generation protocol shared by the 68 fixed items and 16 paired retrieval cases."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


DECODE = dict(gen_len=80, block_size=16, steps_per_block=16, temperature=1.0,
              sample=False, repetition_penalty=1.0, editing_threshold=None)


def prepare_questions(path, tokenizer, cfg):
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = {f"{category}_{i:02d}" for category in ("fact", "extract", "math", "format")
                    for i in range(1, 16)} | {f"multiblock_{i:02d}" for i in range(1, 9)}
    if (len(data) != 68 or {q["id"] for q in data} != expected_ids
            or len({q["prompt"] for q in data}) != len(data)):
        raise ValueError("question set must consist of the 60 frozen items and 8 distinct multi-block items")
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int) or not 0 <= eos < cfg.vocab_size or eos == cfg.mask_token_id:
        raise ValueError("invalid tokenizer EOS")
    questions = []
    for q in data:
        prompt = q["prompt"]
        pid = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=True, add_generation_prompt=True, return_dict=False)
        if (not pid or len(pid) + DECODE["gen_len"] > cfg.max_seq_len
                or any(t < 0 or t >= cfg.vocab_size or t == cfg.mask_token_id for t in pid)):
            raise ValueError(f"invalid prompt token IDs or context length: {q['id']}")
        reference_ids = None
        if q["id"].startswith("multiblock_"):
            if len(q["answers"]) != 1 or q["category"] != "multiblock":
                raise ValueError(f"expected a single canonical ordered reference: {q['id']}")
            reference_ids = tokenizer.encode(q["answers"][0], add_special_tokens=False)
            if (not 17 <= len(reference_ids) <= 64 or eos in reference_ids or cfg.mask_token_id in reference_ids
                    or tokenizer.decode(reference_ids, skip_special_tokens=False) != q["answers"][0]):
                raise ValueError(f"{q['id']} reference has {len(reference_ids)} tokens; "
                                 "expected a reversible 17–64 token answer")
        questions.append((q, pid, reference_ids))
    return questions


# Each pair preserves the entities and the possible values. Only the assignments swap.
CASES = [
    ('木架','铁架','标签','青梨','白桃'), ('石桥','木桥','编号','QF','LK'),
    ('东厅','西厅','值班人','陈岚','周禾'), ('甲柜','乙柜','密码','307','582'),
    ('蓝盒','红盒','内容物','纽扣','丝带'), ('松林站','竹林站','代号','NX','KB'),
    ('左栏','右栏','读数','43','71'), ('画组','歌组','联系人','吴桥','唐月'),
    ('北架','南架','书名','春河','冬山'), ('一号车','二号车','任务','送餐','取件'),
    ('金柜','银柜','标记','圆点','方框'), ('上层','下层','号码','246','810'),
    ('甲队','乙队','负责人','方宁','陆河'), ('前门','后门','颜色','橘色','灰色'),
    ('茶桌','餐桌','编号','GX','VT'), ('东库','西库','货物','麻绳','木板'),
]
PADDING = (
    '值班室把当天收到的纸质资料按到达先后归档，核对后在登记表上签字。',
    '交接时要检查表格的日期和页码，缺失的页面另行登记，统一在月底复核。',
    '巡查人员沿走廊逐个检查窗户，记录通风和照明情况，再回到办公室填写日报。',
    '本周例会讨论了设备维护、通行秩序以及资料借阅的流程，会议摘要已经归档。',
    '借阅人应保持纸张整洁，阅毕后交还管理员，归还时由两名工作人员清点。',
    '场地使用结束后，工作人员负责清理桌面并检查物品，再将钥匙交回办公室。',
)



def signature(questions):
    raw = json.dumps(questions, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def token_span(encoding, rendered, text):
    if rendered.count(text) != 1:
        raise ValueError("ambiguous retrieval span")
    start = rendered.index(text)
    end = start + len(text)
    positions = [i for i, (left, right) in enumerate(encoding.offset_mapping)
                 if left < end and right > start]
    return min(positions), max(positions) + 1


def long_questions(tokenizer):
    rows = []
    for i, (left, right, field, first, second) in enumerate(CASES):
        target = (left, right)[i % 2]
        question = f"请查最初的记录，{target}的{field}是什么？只写对应的值。"
        filler = ""
        for variant, (a, b) in enumerate(((first, second), (second, first))):
            opening = f"请记住以下两条档案。{left}的{field}是{a}，{right}的{field}是{b}。"
            expected, other = (a, b) if target == left else (b, a)
            while True:
                messages = [
                    dict(role="user", content=opening),
                    dict(role="assistant", content="已记下这两条档案。"),
                    dict(role="user", content="以下是另一份工作记录。" + filler),
                    dict(role="assistant", content="工作记录已收到。"),
                    dict(role="user", content=question),
                ]
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
                ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
                if list(ids) != enc.input_ids:
                    raise ValueError("template tokenization mismatch")
                evidence_span = token_span(enc, rendered, opening)
                question_span = token_span(enc, rendered, question)
                if variant == 1 or question_span[0] >= (505, 625, 745, 865)[i % 4]:
                    break
                filler += PADDING[(i + filler.count("。")) % len(PADDING)]
            if not (0 <= evidence_span[0] < evidence_span[1] <= 384 < question_span[0]
                    < question_span[1] <= len(ids) <= 944):
                raise ValueError("retrieval positions outside the frozen budget")
            refs = tokenizer.encode(expected, add_special_tokens=False)
            if tokenizer.decode(refs, skip_special_tokens=False) != expected:
                raise ValueError("retrieval reference cannot round-trip")
            row = dict(id=f"long_{i + 1:02d}_{'ab'[variant]}", category="long", prompt=rendered,
                       pair=i + 1, expected=expected, other=other, evidence_span=evidence_span,
                       question_span=question_span, messages=messages)
            rows.append((row, ids, refs))
    return rows


@torch.inference_mode()
def generate(path, questions, tokenizer, model, cfg, meta, device):
    if os.path.lexists(path):
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                      prefix=f".{path.name}.", delete=False)
    try:
        with temp:
            for q, pid, reference_ids in questions:
                inp = torch.tensor(pid, dtype=torch.long, device=device)
                seq = model.generate_blockwise(inp, **DECODE).tolist()
                ids = seq[len(pid):]
                if seq[:len(pid)] != pid or len(ids) != DECODE["gen_len"] or any(not 0 <= t < cfg.vocab_size for t in ids):
                    raise ValueError(f"invalid generation: {q['id']}")
                eos_id = tokenizer.eos_token_id
                eos = eos_id in ids
                clean = ids[:ids.index(eos_id)] if eos else ids
                answer = tokenizer.decode(clean, skip_special_tokens=False)
                row = dict(id=q["id"], category=q["category"], prompt=q["prompt"], prompt_token_ids=pid,
                           generated_token_ids=ids, eos_token_id=eos_id, eos=eos, answer_token_count=len(clean),
                           raw=tokenizer.decode(ids, skip_special_tokens=False), answer=answer,
                           metadata=meta)
                if reference_ids is not None:
                    row.update(reference=q["answers"][0], reference_token_ids=reference_ids,
                               exact_text_match=answer == q["answers"][0])
                temp.write(json.dumps(row, ensure_ascii=False) + "\n")
                temp.flush()
                print(f"[predict] {q['id']} eos={eos} answer_tokens={len(clean)}", flush=True)
            os.fsync(temp.fileno())
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
