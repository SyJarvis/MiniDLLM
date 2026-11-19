# v3 从头预训练：现状复盘、未决假设与复工方案

> 文档性质：实验状态记录与复工方案，**不是已完成模型的说明**。
> 记录日期：2026-11-12
> 结论摘要：v3 是一个**待验证的实验方案**，尚未启动训练、未完成加载/生成闭环验收。本次本地 v3 尝试已清理，v1/v2 成果未动。

---

## 1. 背景与问题陈述

| 项 | 内容 |
|---|---|
| 已完成 | v1、v2 预训练完成 |
| 观察到的现象 | 尝试**分块生成**时，输出出现复读（重复短语、列表式循环） |
| 当时的假设 H1 | 训练与推理条件不一致：v2 预训练在**整段文本中随机掩码**；分块生成时模型只看到**已知前缀 + 当前块**，且当前块从**全 MASK** 开始逐步揭码 |
| 假设状态 | **未证实**。不能把 H1 当作复读的根因，也不能据此认定 v3 方案一定有效 |
| 原计划 | 做 v3 从头预训练：沿用基本模型结构与 tokenizer；训练样本改为"已知前缀 + 当前块"；同时训练全掩码与部分揭码状态；用独立验证集比较生成表现 |
| 实际结果 | **未启动 v3 训练**。实现阶段在测试设计、checkpoint 格式、测试文件语法三个环节受阻，验收未完成 |

### 1.1 必须先厘清的认知顺序

复读在掩码扩散语言模型里有多条可能成因，H1 只是其中一条。在花费一整轮预训练成本之前，应先排除成本更低的解释：

1. **揭码/采样策略**：低置信度位置长期不被揭、反复 re-mask；双向注意力下"复制已揭区域"是局部最优。这类问题只改推理即可验证。
2. **块边界伪影**：每块结尾的 EOS 判定与置信度调度，可能造成块尾重复，与预训练目标无关。
3. **训练语料重复度**：模板化中文文本、去重不足，会直接反映为生成复读。
4. **训练/推理视野不匹配（H1）**：仅在以上三类被排除后，才值得用从头预训练去验证。

---

## 2. 事实 / 推测 / 待澄清 分离

### 2.1 已确认（来源：本次复盘说明）

- v1/v2 预训练已完成；本次本地 v3 尝试已清理，v1/v2 成果未动。
- 三个受阻环节：未来信息泄漏测试设计错误、checkpoint 保存/读取格式不一致、后续重试未进入有效测试。
- v3 未训练、未加载、未生成，闭环验证未完成。

### 2.2 已确认（来源：2026-11-12 对 108 的只读核对）

核对路径：`prod-gpu-03:/mnt/data3/runke.zhong/pretrain_v3_20260911/`

| 文件 | 读到的内容 |
|---|---|
| `plan.json` | 顶层含 `gate_updates`、`source_hashes`、`dependency_records`、`sequence_length`、`loss_chunk_tokens` 等字段；`status = awaiting_independent_data_audit_and_GPU_batch_decision` |
| `data_schedule_review.json` | `status = awaiting_independent_data_audit_and_GPU_batch_decision`；列出两组 batch 候选（bs=8 / bs=16），均为待定 |
| `probe_eval_20260911_1529.json` | `config=mindlm_0.2b_gdn`，`step=7000`，8 个 prompt，`distinct_token_ratio=0.501`，`eos_hits=6/8`；多个 prompt 输出存在明显连续重复 |
| `gen_probe_v2final_reference.log` | `config=mindlm_0.1b`，`checkpoint=out_pretrain_minimind_pb/mindlm_pretrain_mindlm_0.1b_epoch2.pt` |
| `gen_probe_v3_update0002060.log` | `config=mindlm_0.2b_gdn`，`checkpoint=runs/pretrain_v3_20260911/out/mindlm_pretrain_mindlm_0.2b_gdn_latest.pt`；含实际生成文本 |
| `checkpoints/` | 仅 `pretrain_update000200.pt`、`pretrain_update000201.pt` |
| `out/` | 空目录 |

### 2.3 待澄清（不得写入结论）

- 上述 108 目录是 **2026-09 的历史归档**，与本次"本地 v3 尝试"是否为同一件事，**未确认**。
- 日志名中的 `update0002060 / 2500 / 2600`、`probe_eval` 中的 `step 7000`、目录中的 `update000200/201` 三者数字不一致；`out/` 为空却存在指向 `out/..._latest.pt` 的生成日志。**产物与日志的对应关系未厘清**。
- 因此：**不得把 `gen_probe_v3_*` 当作"v3 已训练"或"v3 已验收"的证据**。建议为这批历史归档单独补一份归属说明，并与本文档分开存放。
- `finalize.py`、`launch.py`、`plan.pending.json`、`dependency_records.json` **未逐个核实内容**，不评价其可用性。

### 2.4 明确不成立的表述

以下说法禁止出现在后续汇报/提交/实验中：

- "v3 已完成训练"
- "H1 已被证实是复读原因"
- "训练-推理不一致导致了复读"
- "泄漏测试通过，说明没有未来信息泄漏"

---

## 3. 三个工程问题：根因与修法

以下代码示例为**建议骨架（示意）**。本次未在本地或 108 上找到对应实现文件，接口名需按实际代码调整，不可直接复制运行。

### 3.1 未来信息泄漏测试设计错误

**错误做法**：修改了"窗口之后"的 token，却在比较前**重新随机抽取训练窗口**。改动位置可能落进新窗口，导致断言失败或偶然通过。

**为什么无效**：自变量不唯一。一次比较里同时改变了"块后内容"和"窗口位置/掩码位置"，因此该测试既不能证明发生了泄漏，也不能证明没有泄漏。

**正确契约**：固定前缀长度、块边界、掩码位置，只改变块后内容；全程禁止任何重抽样。

```python
# 示意：tests/test_no_future_leakage.py
def test_no_future_leakage():
    torch.manual_seed(0)
    cfg = DataConfig(seq_len=64, prefix_len=32, block_len=16)  # 全部固定
    base = torch.arange(1, 65)                                  # 固定序列

    a = base.clone()
    b = base.clone()
    b[prefix_len + block_len:] = 999                            # 只改块后

    mask_pos = torch.tensor([34, 37, 41, 45])                  # 固定掩码位置
    xa = make_sample(a, cfg, mask_pos)
    xb = make_sample(b, cfg, mask_pos)

    assert torch.equal(xa["input_ids"], xb["input_ids"])
    assert torch.equal(xa["labels"], xb["labels"])
    assert torch.equal(xa["attention_mask"], xb["attention_mask"])
```

**三条配套断言，缺一不可**：

1. **反向断言（测试自身的测试）**：把改动放在 `[prefix, prefix+block)` 之内，输出**必须改变**。若仍"不变"，说明测试根本没覆盖到目标路径，是假通过。
2. **梯度级断言**：构造带已知数值的输入，确认块位置的输出对块后内容无梯度（`grad is None` 或全零）。比比较样本更硬。
3. **变异测试（mutation test）**：故意实现一份有泄漏的构造（例如窗口右移把块后 token 拼进 input），断言测试**必须失败**。这能证明测试真的有判别力。

**禁令**：`torch.manual_seed` + 固定张量；测试内不得出现 `DataLoader` / `RandomSampler` / 任何重新抽窗口的调用。

### 3.2 checkpoint 保存与读取格式不一致

**根因**：`dataclasses.asdict()` 只序列化**声明过的字段**。把 `model_version` 作为配置对象的运行时属性挂上去，不会被保存；生成入口若要求读取该字段，就无法加载训练产物。

**最简修法（KISS）**：把 `model_version` 声明为正式字段，不用运行时属性。

```python
# 示意
@dataclass
class ModelConfig:
    # ... 原有字段
    model_version: str = "v3"          # 声明即持久化
```

**统一 checkpoint 契约**：

```text
{
  "format_version": 1,          # 文件格式演化，与实验代号分开
  "config": asdict(cfg),        # 含 model_version
  "model_state": ...,
  "step": ...,
  "rng_state": ...
}
```

- **加载**：入口只从 `config["model_version"]` 读；用 `ModelConfig(**{k: v for k, v in d.items() if k in ModelConfig.__dataclass_fields__})` 做前向兼容；遇到未知 `format_version` **显式报错**，不要静默 fallback。
- **单一解析函数**：训练侧写 checkpoint 与生成侧读 checkpoint 必须复用同一个 `load_config`，避免两份逻辑漂移。
- **锁死契约的 round-trip 测试**：`save → 删除内存对象 → load → assert cfg.model_version == "v3"` 且 `asdict(loaded) == asdict(saved)`；再加一条 `load` 后跑一次真实前向，防止"能加载但权重错位"。

### 3.3 后续重试未进入有效测试

两次受阻：一次根目录 `model.py` 与 `model/` 包导入冲突；一次新增测试文件连续两次括号不匹配语法错误。**结果是没有任何一次重试真正跑到了断言**。这是流程问题，用机制解决。

**命名/布局**：根目录 `model.py` 与 `model/` 二选一，不共存；统一收敛到包内（如 `src/mindlm/model/`），以 `pip install -e .` 方式安装后跑测试，保证 imports 与 cwd 无关。

**不可跳过的门禁**：任何"写完代码 → 跑测试"之间插入零依赖语法检查。

```bash
python -m compileall -q <target_files> && python -m pytest tests/ -q
```

括号不匹配会在 `compileall` / `ast.parse` 阶段 0.1 秒内暴露，不会再出现"重试两轮仍未进有效测试"。

**单命令验收**：

```text
make verify
  = compileall + ruff + pytest(最小 smoke:
      test_no_future_leakage / test_ckpt_roundtrip /
      tiny_train_1step / tiny_generate_4tokens)
```

以后任何"闭环验证"以该命令的退出码为准，不以"代码写完了"为准。

**增量习惯**：新增测试文件先写最小骨架并立刻执行一次，确认输出是 `collected 1 / passed|failed` 而**不是 collection error**，再填断言。语法错误当场暴露。

---

## 4. 复工优先级（把顺序反过来）

### P0 — 零训练成本归因（决定"要不要训 v3"）

在**现有 v2 checkpoint** 上做，不动训练代码：

- 固定同一组 prompt，扫描 `steps ∈ {8, 16, 32, 64}`、`temperature`、`top-k/top-p`、re-mask 策略、是否允许已揭位置重新 mask、置信度阈值。
- 记录：n-gram 重复率、distinct-token ratio、最长连续重复片段、EOS 命中率、self-BLEU。
- 同时统计训练语料的 n-gram 重复度与模板化文本占比。
- 逐项检查块边界/EOS 调度造成的块尾重复。

**判读**：
- 复读随解码策略显著改善 → 主因在解码器，**不训 v3**，直接把结论写入本文档第 2 节并收尾。
- 复读对上述全部不敏感 → H1 才上升到值得从头预训练的假设。

P0 的另一项产出：**固定 prompt 集 + 固定指标**，它同时就是后续 v3 的 baseline 和验收回归集，不算额外开销。

### P1 — 工程门禁落地

按第 3 节实现 `test_no_future_leakage`（含反向断言 + mutation test）、`test_ckpt_roundtrip`、根目录导入收敛、`make verify`。这些与"是否训 v3"无关，本身即应完成。

### P2 — 决策分叉

```text
P0 结果 → [复读被解码策略解决] → 不训 v3，归档结论，结束
        → [复读顽固]           → 进入 P3
```

### P3 — 若确实要训 v3，必须单变量 ablation

一次改三件事（样本结构 + 全掩码 + 部分揭码）无法归因。至少拆分：

| 组 | 训练分布 | 隔离的因素 |
|---|---|---|
| A | v2 原样（整段随机掩码） | 复现基线 |
| B | 仅改样本为 prefix + block | 视野 / 边界 |
| C | B + 全掩码状态 | 全掩码起点 |
| D | C + 部分揭码（课程：全掩码 → 部分揭） | 揭码轨迹 |

- 相同 seed、相同 token 预算、同一独立 heldout、同一固定 prompt 集。
- **部分揭码的分布必须匹配推理时的揭码轨迹**：把推理器每一步的 `(已揭集合, 步数)` 记录下来，按经验分布采样训练状态，而不是均匀随机揭。否则会引入第二次 mismatch。
- **前缀契约**：prefix 必须真·已知，不含块后任何 token；loss 只算块内 masked 位置；padding / attention mask 保证块后内容不参与任何计算；position id / RoPE offset 按块边界重算；batch 内样本拼接不得越界。
- **验收指标**：n-gram 重复率、distinct-ratio、EOS 命中率、heldout 指标（扩散模型用对应 ELBO / 变分界，**不要直接套 AR 的 PPL**）、固定 prompt 集盲评。第 2.2 节 `probe_eval` 里的 `distinct_ratio` / `eos_hits` 可作为回归起点。
- `plan.json` 中已有的 `gate_updates` 门槛设计予以保留：门槛未过不推进。

---

## 5. 完成标准（DoD）

以下全部满足，才算 v3 相关工作"验收完成"；任何一条依赖"逻辑上应该没问题"即视为未完成。

1. `make verify` 退出码为 0，且 `pytest` 报告的是真实 `passed`，不是 `no tests collected` / `collection error`。
2. `test_no_future_leakage` 通过，且其**反向断言与变异测试均已实现并通过**（即测试被证明有判别力）。
3. `test_ckpt_roundtrip` 通过：save/load 后 `model_version` 可读、`asdict` 相等、加载后一次真实前向成功。
4. `tiny_train_1step` 与 `tiny_generate_4tokens` 形成最小闭环，无 `model.py` / `model/` 导入冲突。
5. P0 解码策略扫描结果已落盘（含指标表与固定 prompt 集），并给出**明确的二分结论**：训或不训 v3。
6. 若决定训 v3：A/B/C/D 各组的 seed、token 预算、指标可复现，且**不把相关性写成因果**（"D 组复读率低于 A 组" ≠ "H1 被证实"）。
7. 文档中第 2.3 节的待澄清项被独立处理或显式标注为未澄清，**不得**与本次结论混写。

---

## 6. 证据清单与置信度

| 证据 | 来源 | 置信度 | 备注 |
|---|---|---|---|
| v1/v2 已完成、v3 未训练、本次清理范围、三个工程问题 | 本次复盘说明 | 高（用户自述） | 本次未读取对应实现代码 |
| `plan.json` / `data_schedule_review.json` 待定状态 | 108 只读核对 | 高 | 2026-09 归档 |
| `probe_eval_20260911_1529.json` 指标 | 108 只读核对 | 高 | 仅作历史参考，不参与因果判断 |
| `gen_probe_v2final_reference.log` / `gen_probe_v3_*` | 108 只读核对 | 中（文件内容确定，归属不确定） | 产物与日志编号不一致，见 2.3 |
| 108 归档与本地 v3 尝试是否同一件事 | — | **未确认** | 需人工澄清 |
| `finalize.py` / `launch.py` / `plan.pending.json` 可用性 | — | **未核实** | 不作评价 |

---

## 7. 状态记录约定

- 本文档只描述**状态与方案**，不声称任何模型已训练完成。
- 若后续 P0 / P3 产生结果，以新增章节或新文件追加，**不改写第 2 节的历史事实**，以便保留决策轨迹。
- 108 上 2026-09 的历史归档（含 `plan.json`、各 `gen_probe_*.log`、`probe_eval_*.json`）建议**只读保留**、单独补归属说明，避免后来者把日志名中的 update 编号误读为"v3 已训过"。
