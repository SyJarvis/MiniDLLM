# MiniDLLM v3 800M SFT 方案

> 本文记录 v3 800M 首版 SFT 的设计与历史实验，使用当时的 384-token 配置和脚本路径。当前 1024-token 块因果 SFT 的缓存、训练和验收入口见 [当前训练指南](../../guides/training.md)。
> 旧脚本按当时的文件名引用。整理前的实现可用 `git show archive/pre-layout-20261119:pretrain_v3.py` 查看。

更新日期：2026-11-18。

## 1. 状态与范围

本文保留第一版 SFT 的设计与历史验证记录，并记录后续 DDP 实现和实际运行证据。**周期检查点与恢复接口见第 13 节，远程训练历史见第 11–12 节；历史基线描述不代表当前尚未执行远程训练，短探针通过也不等于正式训练完成或模型质量验收。**

- v3 800M 预训练 epoch1 已完成；拟从其模型权重初始化 SFT，而不是从零训练。
- 基础 checkpoint：`h100-04:/home/runke/minidllm-v3-800m-20261117/out/v3_800m.pt.epoch1`。
- 已有入口 `sft_v3_800m.py`、数据管线 `sft_data.py`、合成测试及八卡 DDP；真实 800M 八卡探针已通过，正式训练状态见第 11 节。
- 用户已确定：**直接支持多轮对话，单轮是多轮的特例**，不维护两套训练流程。
- 最初基线阶段尚未确定训练规模、超参数和排期；现有用户授权范围内的实际 SFT 配置见第 11 节。本文不是额外的训练授权，不授权预训练 epoch2。

当前进展见 [路线图](../../roadmap.md)。

## 2. 数据现状

原始数据：`gongjy/minimind_dataset/sft_t2t.jsonl`。

远端路径：`h100-04:/home/runke/MiniDLLM/data/sft_t2t.jsonl`。

2026-11-18 在该远端文件上进行了全量 JSONL 结构扫描，正常完成（扫描退出码 0）：

- 大小：14,096,018,369 字节。
- 记录数：5,109,432。
- 所有记录的顶层字段均为 `conversations`，值为消息列表。
- 本次扫描未发现 JSON 解析失败、非对象记录、缺失消息列表或非对象消息。**这不等于数据质量检查通过**；尚未全量验证内容类型、空文本、重复、事实质量等。
- 抽查的消息结构包含 `role`、`content`、`reasoning_content`；`reasoning_content` 的全量覆盖率及非空比例尚未统计。

### 2.1 assistant 消息数分布

| 结构口径 | 原始对话条数 | 占比 |
| --- | ---: | ---: |
| 仅 1 条 assistant 消息 | 4,324,852 | 84.64% |
| 至少 2 条 assistant 消息 | 784,580 | 15.36% |

**assistant 消息数不等于用户问答轮数**：例如一次工具调用可包含 `user → assistant → tool → assistant`。

部分常见角色序列：

| 角色序列 | 条数 |
| --- | ---: |
| `user → assistant` | 4,127,112 |
| `system → user → assistant` | 32,631 |
| `user → user → assistant` | 165,081 |
| `user → assistant → user → assistant` | 105,677 |
| `user → assistant` 重复三轮 | 75,383 |
| `system → user → assistant → tool → assistant` | 191,711 |

以上角色序列表只列部分结构，不构成互斥穷尽的数据分类。数据不能假定为严格交替的普通问答。

首次出现至少两条 assistant 消息的记录位于第 2,496,632 行。文件前段并非各结构随机混排，不能直接按头尾切分并假定分布相同。

结构扫描未重新计算文件 SHA-256；roadmap 中的下载校验值来源于此前下载记录。

## 3. 训练目标：多轮条件下的回答去噪

SFT 不把扩散模型改成自回归模型，而是学习：

> 给定指令和已有对话历史，恢复当前 assistant 回答中被遮住的 token。

以三轮对话为例，逻辑训练目标为：

```text
目标 1：
条件：user₁ + assistant 角色头
回答：assistant₁

目标 2：
条件：user₁ + assistant₁ + user₂ + assistant 角色头
回答：assistant₂

目标 3：
条件：user₁ + assistant₁ + user₂ + assistant₂ + user₃ + assistant 角色头
回答：assistant₃
```

若有 system 消息，将其作为历史条件处理。角色头编码由显式提供、并记录哈希的 tokenizer chat template 决定。

- 每轮符合数据规则的 assistant 回答均可成为目标。
- 历史 user、system、assistant 内容保持干净，作为当前回答的条件。
- 历史 assistant 不计算当前样本的 loss，但在自身作为目标回合时接受监督。
- 单轮对话完全采用同一流程，只是没有此前问答历史。
- 不把多轮中的每个问答对拆成丢失历史的独立单轮数据。

这里的“每次以一轮回答为目标”是样本组织方式，**不是只训练单轮对话能力**。

## 4. 保持 blockwise 训练与推理一致

当前 v3 使用 blockwise 去噪。SFT 的逻辑输入保持为：

```text
[干净的历史对话与当前 assistant 角色头]
[当前回答已经完成的干净 block 前缀]
[当前目标 block：部分或全部位置被 MASK]
```

当前回答后续 block，以及后续 user、assistant 消息，不进入本次样本。

例如：

```text
干净条件：历史对话 + 当前回答 block 1
去噪目标：当前回答 block 2
不可见：  当前回答 block 3 及后续对话
```

具体要求：

1. 仅在当前回答目标 block 内采样掩码，不遮盖历史条件。
2. 保留目标 block 内双向去噪，不改成自回归逐 token 预测。
3. 每个样本至少有一个有效 masked 目标；末尾不足完整 block 时只处理实际有效长度。
4. 每个 block 以 50% 概率全掩码，否则均匀选取 1..size-1 个位置；size=1 时必为全掩码。
5. 不让目标 block 跨入下一条消息；回答结束标记属于回答目标的一部分。
6. padding 既不作为预测目标，也不能作为有效 attention key。
7. 第一版不将多个目标回合直接拼在一个全双向可见的序列中同时监督，否则较早回合可能泄漏未来信息。

优先通过“历史前缀 + 当前 block”的输入构造排除未来信息。若后续引入 packing 或多目标并行，必须重新验证可见性，不能只靠 loss mask 防止泄漏。

## 5. Loss 定义

### 5.1 参与计算的位置

`pred_mask` 只标记**当前 assistant 目标 block 中被遮住的有效 token**。

| 位置 | 参与本次 loss |
| --- | --- |
| system、user、历史 assistant 内容 | 否 |
| 当前 assistant 角色头 | 否，作为生成条件 |
| 当前回答的已完成 block 前缀 | 否 |
| 当前 block 中未遮住的 token | 否 |
| 当前 block 中被遮住的有效 token | 是 |
| 被遮住的回答结束标记 | 是 |
| padding | 否 |

回答结束标记应有机会被遮住并接受监督，不能始终作为已知条件提供。截断样本不能因为到达长度上限，就被错误标注为自然回答结束。

### 5.2 数学定义

设 batch 中样本数为 B，样本 b 的 masked 目标位置集合为 M_b，原始正确 token 为 y_{b,i}，模型预测概率为 pθ。定义：

```text
L_b = (1 / |M_b|) × Σ[i ∈ M_b] -log pθ(y_{b,i} | 干净条件, 加噪 block, t_b)

L_batch = (1 / B) × Σ[b = 1..B] L_b
```

即：**先在每个样本内对 masked-token 交叉熵取平均，再对 batch 中样本取平均**。

- logits 和标签同位置对齐，**不做自回归标签右移**。
- 标签来自加噪前的原始 token，不能用 MASK token 作恢复标签。
- 每个样本的 `|M_b|` 必须大于 0，避免除零。
- 第一版不额外引入 `1/t` 等显式噪声权重，保持现有预训练 loss 口径；这不是对所有扩散模型训练目标的通用结论。

按当前 block 构造方式，时间条件为：

```text
t_b = 当前 block 被遮住的 token 数 / 当前 block 的有效 token 数
```

例如两个 masked 位置上正确 token 的预测概率为 0.8 和 0.5：

```text
L_b = (-ln(0.8) - ln(0.5)) / 2 ≈ 0.458
```

### 5.3 与现有代码的关系

可复用的代码基础：

- `block_sample_v3.py` 的 `build_block_sample`：构造干净前缀与当前加噪 block，返回原始标签、预测掩码、时间条件和有效长度。
- `pretrain_v3.py` 的 `collate_blocks`：构造批次及 padding 有效性标记。
- 同文件的 `block_loss`：同位置 masked-token 交叉熵，先按样本平均，再按 batch 平均。
- `pretrain_v3_800m_ddp.py`：当前 800M 配置和分布式训练基础。

现有通用 block 构造函数不了解对话角色或回答边界。SFT 数据管线必须先正确确定历史、回答与 block 范围，不能直接复用预训练的任意文本窗口采样。

### 5.4 采样与权重

Loss 的样本内归一化不决定对话级别的权重：

- 若所有回答、所有 block 全部展开后均匀采样，长对话及长回答会贡献更多样本。
- 若先按对话采样，再采样回合和 block，则目标权重不同。

第一版本地实现每个 epoch 恰好访问所有合格回答 block 一次，使用 seed 与 epoch 确定全排列顺序和掩码；长回答贡献更多样本。微批次按实际更新内样本数加权，末尾不满 global batch 仍正确归一化。验证固定 epoch=0（顺序与掩码稳定）；现已支持保持相同全局更新分组的 DDP（见第 10 节）。

## 6. 数据切分与边界规则

### 已实现的明确策略

1. **先应用字段与策略归一化，再对完整有效消息列表精确去重、稳定切分，最后展开回合与 block。**规范 JSON 只保留每条消息的 role/content，字段排序、ASCII 转义与紧凑分隔符固定。`reasoning_policy=drop` 丢弃的 reasoning 不参与 digest，因此不同 reasoning 对应同一有效对话不会跨集合。SHA-256 digest 与 seed 决定 train/eval；磁盘 SQLite 去重并核对碰撞原文。不是近重复检测，也不保证共享部分历史的不同完整对话不重叠。
2. `tool_policy=exclude` 是唯一工具策略：tool/function 角色、非空 tools（含 system.tools 和顶层 tools）、tool_calls/function_call/tool_call_id 均排除整条记录。
3. 必须显式选 `reasoning_policy=drop|exclude`：drop 只移除独立 `reasoning_content` 字段；exclude 排除带非空字段的整条对话。两者均拒绝并计数正文中的 inline `<think>` / `</think>`（含大小写变体），不声称已安全清除正文 reasoning。
4. 模板前拒绝正文中的 tokenizer special-token 字符串及常见角色分隔符（如 ChatML、[INST]、SYS、BOS/EOS）。这不是对所有自然语言提示注入的检测。模板前缀必须精确匹配 generation prompt，回答须有 EOS；只去掉 EOS 后经 decode 确认的空白后缀。EOS 作为可预测目标。
5. `long_context_policy=skip_turn` 是唯一长度策略：历史+整条当前回答超预算即跳过该目标回合；不截断历史/回答，不伪造 EOS。后续目标独立检查。连续 user 可接受；system 只能位于首条；assistant 必须跟随 user；空文本、非字符串与异常角色拒绝。
6. 原始 JSONL 逐行处理，tokens/index 磁盘缓存，读取使用 memmap；哈希读取和语义校验按块执行，不把全量语料装入 RAM。manifest 记录源文件、tokenizer 文件树、模板、策略、统计及每个缓存文件的 SHA-256。复用前核验身份及完整性；检查还验证策略、token 范围/无 MASK、索引边界和 block 上限。指纹是完整性检查，不是对恶意重写缓存的认证。
7. 基线设计时真实数据统计与匹配 tokenizer 尚待获取；后续运行使用已校验缓存并通过初始化兼容性检查，交接位置见第 11 节。本地 `minimind/model` 的可选模板测试本身不证明 checkpoint 兼容性；短训练运行也不能替代真实数据质量评估。

## 7. 初始化与产物隔离

- 仅接受 `v3-blockwise-800m`、format_version=1、epoch=1、精确配置和 tokenizer/vocab/context provenance 匹配的预训练权重；strict=True 加载参数。优化器独立新建，不读取预训练优化器；拒绝 SFT checkpoint 作为初始化；显式 `--resume` 使用第 13 节的独立恢复校验。
- 加载前核验模型结构、词表、tokenizer 和 checkpoint 兼容性。
- SFT 缓存、日志与 checkpoint 使用独立路径，不覆盖预训练权重或原始数据。
- 保存训练配置、数据指纹、切分标识、模板版本和采样规则，支持复现。
- 初始设计阶段未预设已批准的学习率、batch size、block size、训练轮数、精度及资源配置；后续已确认/执行的参数见第 11–12 节。

## 8. 实现与验证清单

下列数据与 loss 行为已有本地合成测试（历史运行结果见第 9 节）；后续真实 epoch1 初始化和语料的八卡短探针已执行（第 11 节），生成质量验收仍未完成。

### 数据与可见性测试

- 单轮与多轮使用同一构造路径，各轮历史和目标边界正确。
- 修改后续对话或后续回答 block，不改变当前样本的输入和标签。
- 修改历史内容会反映在当前样本条件中，但历史不进入 `pred_mask`。
- 当前回答首 block、后续 block、短末尾 block 和结束标记均可正确构造。
- padding 不参与 loss 和有效 key attention。
- 训练与验证对话不交叉；检查跨记录重复情况。
- 长上下文、异常角色、工具调用及 reasoning 字段符合最终确定的规则。

### Loss 测试

- 用小张量手工计算交叉熵，与实现结果一致。
- 验证标签未右移，且只选中目标 masked 位置。
- 修改非目标位置的 logits 不改变 loss。
- 不同 masked-token 数的样本遵循“样本内平均，再 batch 平均”。
- 零目标样本在进入 loss 前被拒绝或过滤，并记录数量。
- 单进程梯度累积及不满批次与大 batch 参考一致；DDP 数值测试与运行说明见第 10 节。

### 小规模训练与生成验证

在另行获准执行相应训练后：

1. 从 epoch1 权重进行小规模端到端检查，确认 loss、梯度、保存与加载正常。
2. 用少量经过检查的样本验证可学习性，并检查回答内容及自然停止行为。
3. 固定验证集去噪 loss，说明覆盖的对话、目标回合和 block 数。
4. 单独检查多轮追问、指代、角色遵循、格式与回答结束。
5. 独立检查事实正确性；不能将 loss 下降或回答更流畅等同于事实能力提升。

## 9. 本地 API、命令与验证（初始基线历史）

### API

- `normalize_dialogue(obj, reasoning_policy, tool_policy, special_tokens=())`：返回规范消息或计数拒绝原因。
- `prepare(raw_path, cache, tokenizer, tokenizer_path, *, max_seq_len, block_size, vocab_size, mask_id, eval_fraction, seed, reasoning_policy, tool_policy, long_context_policy)`：流式创建不可覆盖缓存，返回 manifest；同身份可校验复用，不完整/冲突缓存拒绝。
- `check_cache(cache)`：无需模型或 tokenizer 检查缓存并返回 manifest。
- `SFTBlocks(cache, split, manifest=None)`：磁盘支撑数据集；train 的 epoch 控制掩码，eval 恒用 epoch=0。
- `validate_initialization` / `protect_outputs`：检查预训练来源与输出隔离；`train_epoch` / `evaluate` 复用现有 block loss 和 collate。

### 非训练命令示例

以下路径均为占位符，prepare 仍需先取得匹配 tokenizer，并确认数据筛选参数；不表示已执行真实数据准备。`check` 与 `prepare` 不分配模型、不启动训练、不访问网络。

```bash
python sft_v3_800m.py --mode prepare \
  --data_path /PATH/sft_t2t.jsonl --tokenizer_path /PATH/EXACT_EPOCH1_TOKENIZER \
  --cache /PATH/NEW_SFT_CACHE --max_seq_len 384 --block_size 16 \
  --eval_fraction 0.01 --seed 42 --reasoning_policy drop \
  --tool_policy exclude --long_context_policy skip_turn
python sft_v3_800m.py --mode check --cache /PATH/NEW_SFT_CACHE
```

prepare 所有选项均须显式提供；`max_seq_len` 不能超过 800M 配置的 384，超限在 tokenizer 加载前拒绝。`eval_fraction` 必须在 (0,1)，`block_size` 为正整数。示例数字不是已批准的正式训练设置。

### 训练命令模板（初始基线时尚未获准执行）

```bash
python sft_v3_800m.py --mode train --cache /PATH/VERIFIED_SFT_CACHE \
  --init /PATH/v3_800m.pt.epoch1 --out /PATH/NEW_SFT_OUTPUT.pt \
  --epochs <EPOCHS> --batch_size <MICROBATCH> --global_batch_size <UPDATE_SAMPLES> \
  --lr <LR> --warmup_steps <WARMUP> --weight_decay <DECAY> \
  --grad_clip <CLIP> --seed <SEED> --precision fp32 --device <cpu_OR_cuda>
```

训练须逐项明确参数，不能混入 prepare 选项；global batch 不小于 microbatch，warmup 不超过总更新数，且在加载 checkpoint/分配 800M 模型之前检查。缓存的训练/验证 block 均须非空。`--cache` 和 `--mode` 始终必需；`--help` 展示全部选项。

每轮保存 `<out>.epochN`，末尾另存 `<out>`；存在的产物一律拒绝覆盖，初始化文件与缓存路径受保护。产物包含 optimizer state、来源 SHA、完整 manifest、SFT 参数、eval loss，该历史 format-1 产物不能用作恢复来源；新增 format-2 恢复入口见第 13 节。

### 限制与后续验收

初始本地基线仅支持 fp32，当时不支持 bf16/AMP；后续已增加 torchrun DDP（CUDA NCCL / CPU Gloo）及 CUDA BF16 mixed precision，当前语义与验收见第 10–12 节。当时不支持 resume；当前恢复接口见第 13 节，仍不支持 packing、工具训练、正文 reasoning 清理、上下文截断或近重复去重。初始基线时 fp32 800M 的实际显存/吞吐未测；后续八卡探针与正式运行状态见第 11–12 节。

以下是初始基线的历史记录：当时仅使用 `/Users/mac/base/bin/python`、合成消息、可选非兼容 tokenizer 的模板检查及 TinyModel 数步更新；当时没有运行 800M SFT 或远程操作。后续远程验收见第 11 节。历史实际执行（退出码均为 0）：

- `/Users/mac/base/bin/python -m pytest -q tests/test_sft_data.py tests/test_sft_trainer.py`：33 passed。覆盖 normalized 去重、工具元数据、inline think、模板前分隔符拒绝、重新计算哈希后的语义损坏缓存、早期 CLI 护栏及 TinyModel 端到端更新。
- `/Users/mac/base/bin/python -m pytest -q tests/test_block_sample_v3.py tests/test_pretrain_v3.py tests/test_pretrain_v3_800m.py tests/test_v3_padding_attention.py tests/test_probe_v3_800m.py`：39 passed、3 skipped、20 subtests passed（两项 macOS torchrun TCPStore rendezvous 不可用，一项要求 CUDA）。

历史第 2 节扫描仅是结构证据，并非这版缓存管线的全量评估。

初始基线时的后续计划是取得精确 tokenizer、确认数据策略与超参数并申请小规模验收；现已执行的部分见第 11 节，生成质量及长期稳定性仍需验收。始终不启动预训练 epoch2，不把 synthetic loss 或测试通过等同于真实可学习性或事实能力提升。

初始基线代码状态的合并复查：上述两组测试合并并附 `-rs` 运行，退出码 0，**72 passed、3 skipped、20 subtests passed**。跳过项为两项 macOS torchrun TCPStore rendezvous 与一项 CUDA SDPA backward 回归；未据此声称 SFT 支持 DDP。


## 10. 八卡 DDP 与有界探针

以下说明实现语义及通用执行模板；实际已执行任务与当前生产状态见第 11 节。第 9 节结果为单进程基线的历史记录。

- `prepare`/`check` 仍只允许一个进程。`train` 从 torchrun 的 `RANK/WORLD_SIZE/LOCAL_RANK` 初始化：CUDA 使用 NCCL 并绑定本地卡，CPU 使用 Gloo；正常结束或异常退出时销毁进程组。
- 训练保持原 seed/epoch 全排列和每次更新的全局样本集合，不使用会补样或丢样的 DistributedSampler，不合并尾更新。八卡 `global_batch_size=64`、每卡 `batch_size=2` 为四次梯度累积；非最后 microstep 使用 `no_sync()`。
- 每个真实 microbatch 的 loss 乘 `world_size × 本地真实样本数 / 当前更新全局真实样本数`，抵消 DDP 梯度平均。尾部可不整除 world size，甚至不足一张卡一个样本；空 rank 仅作零权重占位 forward/backward，不向目标加入重复样本。统计 loss 按真实样本全局加权，所有 rank 同步拒绝非有限 loss。
- 验证按 `rank::world_size` 精确分片，不补样；使用 unwrapped model 前向，允许空 shard，最终按真实样本数全局加权，因此不依赖各 rank 前向次数一致。
- 只有 rank0 原子保存，state dict 不含 `module.` 前缀；其他 rank 等待保存完成。默认仍仅从 epoch1 预训练权重初始化新优化器；显式恢复见第 13 节。CPU mmap 加载 checkpoint，避免每 rank 立即读入无用的预训练 optimizer 张量。
- `--precision fp32` 保持原行为，不进入 autocast；`--precision bf16` 仅支持原生 BF16 CUDA 设备，在绑定 `LOCAL_RANK` 后、加载 checkpoint/分配模型和初始化进程组之前检查支持。训练和固定验证均在 `torch.autocast("cuda", dtype=torch.bfloat16)` 内执行 forward 和 loss，backward 在其外执行；交叉熵遵循 PyTorch autocast 的 FP32 策略。两种模式的参数、梯度及优化器浮点状态均保持 FP32，不调用 `.bfloat16()`，不使用 GradScaler，checkpoint 权重仍为 FP32。沿用现有 CUDA backend 配置（允许 TF32，关闭存在已知问题的 cuDNN SDPA），FP32 模式不等于禁用 TF32 的严格逐位 FP32。

有界真实 800M 探针：在下面生产模板末尾增加 `--max_steps 5`，并使用独立 `--out /PATH/PROBE_UNUSED.pt`。限制是**总 optimizer update 上限**，可跨 epoch，但不超过已配置的全部 epoch；不改变正式 LR horizon。日志打印 `[probe]`，整个探针不验证、不保存任何 checkpoint（即使恰好到达 epoch 末尾），绝不把半轮标为完整 epoch；成功退出不等同于长期稳定性或保存/验证验收。

```bash
torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29631 --nproc_per_node=8 sft_v3_800m.py \
  --mode train --cache /PATH/VERIFIED_SFT_CACHE \
  --init /PATH/v3_800m.pt.epoch1 --out /PATH/NEW_SFT_8GPU.pt \
  --epochs <EPOCHS> --batch_size 2 --global_batch_size 64 \
  --lr <ORIGINAL_LR> --warmup_steps <ORIGINAL_WARMUP> \
  --weight_decay <ORIGINAL_DECAY> --grad_clip <ORIGINAL_CLIP> \
  --seed <ORIGINAL_SEED> --precision fp32 --device cuda
```

无需 pytest 的数值验收（使用已有 torch/transformers/numpy 环境，无新依赖）：

```bash
# 两进程 CPU；对比独立 single-global-batch 参考更新
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 --master_port=29631 --nproc_per_node=2 tests/sft_ddp_worker.py
# 八卡 tiny model NCCL smoke，同一参考对比
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 --master_port=29631 --nproc_per_node=8 tests/sft_ddp_worker.py --device cuda
```

worker 检查四轮累积、非整除尾、仅一个样本的尾部/完整更新、样本数不足 world size 的验证 shard、固定验证加权均值，以及单 rank NaN 全局传播。pytest 包装在 Linux 执行两进程 worker；macOS 因当前环境 TCPStore rendezvous 不可用而跳过，不把跳过算作分布式验收。

本次本地增量验证：`/Users/mac/base/bin/python -m pytest -q tests/test_sft_trainer.py tests/test_sft_data.py tests/test_sft_ddp.py -rs` 为 **34 passed、1 skipped**（macOS TCPStore，2.63s，退出码 0）；对应四个 trainer/test/worker 文件 `py_compile` 退出码 0。新增探针测试确认只执行一个更新且不调用验证/保存。单进程端到端测试检查实际 checkpoint 的无 `module.` 键；数值 worker 本身不检验 DDP 落盘。后续独立 `sft_ddp_checkpoint_worker.py` 已完成两进程生产 main() 的落盘验收，远程证据见第 11 节。

容器 `--network none` 下若 hostname 不可解析，`--standalone` 动态 rendezvous 可能卡住；上面使用静态 loopback rendezvous。端口应在同一网络命名空间内空闲，同机多任务使用不同端口。


## 11. 2026-11-18 远程验收与正式运行交接

本节运行事实来自主执行代理在 `h100-04` 的实际检查汇报，不把本地 macOS 跳过项计为远程验收成功；源码未因远程运行而修改。

### 已完成的独立验收

| 验收 | 实际结果 | 证据位置（h100-04） |
| --- | --- | --- |
| 两进程 CPU Gloo 数值等价 | PASS，退出码 0；四轮累积、极小/非整除尾部、验证空 shard/加权均值与全局有限值检查 | `/home/runke/minidllm-sft-ddp-numerical-20261118` |
| 八进程 CUDA NCCL 数值等价 | PASS，退出码 0；`n=65,73,1`，涵盖 global64 四轮累积、尾部及 uneven eval、单 rank 非有限值传播 | 同上 |
| 两进程生产 main() tiny checkpoint 端到端 | PASS，退出码 0；固定验证 loss `5.105596`；只有 rank0 保存 epoch/base 两份，权重键无 `module.`，有限且 strict reload 成功，初始化 SHA 不变，所有 rank 完成 barrier 并清理进程组 | 上述数值验收目录下的 `checkpoint-acceptance` |
| 真实 800M 八卡 10-update 探针 | 已完成，退出码 0；使用 `--max_steps 10`，没有验证或 checkpoint 输出，未伪装完整 epoch | `/home/runke/minidllm-sft-ddp-800m-probe-20261118` |

端到端验收入口 `tests/sft_ddp_checkpoint_worker.py` 无 pytest 依赖，使用真实缓存 prepare/check、初始化验证、生产 main() 训练/验证/原子保存/清理，仅替换 tiny 模型和配置，并记录各 rank 保存调用。它与真实 800M 短探针互补，但不能证明长期八卡训练或实际 800M checkpoint 保存已完成。

### 单卡停止与八卡正式启动

- 原单卡任务按用户要求停止：最后观察到 step `567`，退出码 `137`；未产生 checkpoint，不进行隐式 resume。旧源码与运行目录保留，不覆盖旧快照。
- 新任务目录：`h100-04:/home/runke/minidllm-sft-v3-800m-ddp8-train-20261118`。
- 正式 launcher 启动时间：`2026-11-18T13:51:27+08:00`。已发起八卡正式训练，物理 GPU `0..7`，每卡 microbatch `2`，全局 batch `64`，四次累积，`fp32`，LR `1e-5`，warmup `200`，seed `42`，epochs `1`；仍从预训练 epoch1 模型权重新建优化器。
- 初始化来源：`h100-04:/home/runke/minidllm-v3-800m-20261117/out/v3_800m.pt.epoch1`。
- `2026-11-18 13:52:37 UTC+8` 主执行代理确认：正式训练已到 step **79 / 225895**，loss `4.831263`，LR `3.95e-6`；近期 loss 约 `4.29..5.47`，有限。物理 GPU `0..7` 的显存分别为 `21117 / 21285 / 22495 / 21017 / 21231 / 21601 / 21083 / 22085 MiB`，利用率分别为 `85 / 91 / 84 / 89 / 89 / 91 / 76 / 88%`；未出现 `train.exit`。
- 以上证据确认该时刻八卡已实际执行更新且近期指标正常，不是仅有进程启动；**不代表整个 epoch 完成或后续持续健康保证**。
- 不可变源码快照：`h100-04:/home/runke/minidllm-sft-v3-800m-ddp-code-20261118`。
- 复用已校验缓存：`h100-04:/home/runke/minidllm-sft-v3-800m-20261118/cache`。
- 正式输出：`h100-04:/home/runke/minidllm-sft-v3-800m-ddp8-train-20261118/out/sft_v3_800m.pt.epoch1`，以及同目录 `sft_v3_800m.pt`。尚未观察到完整 epoch 保存；不要把 tiny 验收 checkpoint 当作这些生产产物。

上述目录为持久交接根路径；后续巡检应读取对应任务的日志、启动配置、不可变源码快照和缓存挂载记录，不从示例占位路径猜测实际配置。尚未完成正式 epoch 验证、正式 800M checkpoint 落盘、生成质量或事实能力验收。


独立 checkpoint 验收复现命令（工作目录必须全新；生产任务进行时不要在其端口/目录复用执行）：

```bash
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29632 --nproc_per_node=2 tests/sft_ddp_checkpoint_worker.py \
  --workdir /tmp/NEW_UNIQUE_SFT_CHECKPOINT_TEST
```

主执行代理最后一轮关联本地全量回归结果：**103 passed、2 skipped、4 deselected、20 subtests passed，8.18s，退出码 0**。该结果与上表远程 Gloo/NCCL/真实短探针/保存验收互为独立证据。

### 持续运行风险

本节旧源码快照没有 resume 入口，checkpoint 仅在完整 epoch 后保存（新实现见第 13 节，不会自动更新已运行的源码）；若正式任务在 epoch 中途退出，已经执行的更新没有可恢复的中间 checkpoint，需要从 epoch1 预训练权重重新开始 SFT。原单卡 step567 的停止并未被当作可恢复进度。持续巡检应核对日志 step 是否递增、loss/梯度是否有限、各卡占用、磁盘空间和 `train.exit`，并在 epoch 末单独验收生产 checkpoint 与固定验证结果；不因短探针成功提前宣称这些产物已存在。


## 12. CUDA BF16 混合精度与 global batch 128

新增精度选择仅为 `fp32` / `bf16`。本节记录实现语义及独立 BF16 验收；第 11 节的 FP32 启动/巡检仅为历史时点，不代表当前任务仍运行，也不替代 BF16 验收。

- 八卡每卡 `batch_size=8`、两轮梯度累积，`global_batch_size=128`；尾更新仍按真实样本数归一化。
- 使用同一不可变缓存，`train_blocks=14,457,219`；一轮更新数为 `ceil(14,457,219 / 128) = 112,948`，最后一更新 3 个真实样本。
- LR 不随 global batch 变化而自动缩放：保持 `1e-5`，warmup `200` updates，seed `42`，epochs `1`。更新数/LR horizon 随 global batch 改变，不能视为旧 global64 轨迹的数值延续。
- 仍从预训练 epoch1 的 FP32 权重和全新优化器开始；不读取旧 SFT 优化器、不做 resume。新运行必须使用新输出与源码快照，保留旧源码、日志和输出。
- 推荐命令的关键参数：`--epochs 1 --batch_size 8 --global_batch_size 128 --lr 1e-5 --warmup_steps 200 --seed 42 --precision bf16 --device cuda`，其余路径、weight decay、grad clip 沿用经核实的显式配置。正式长跑前先用独立 `--out` 和 `--max_steps 30` 运行真实八卡探针；该探针不验证或保存。

独立 BF16 CUDA 验收入口（不需要新依赖）：

```bash
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29631 --nproc_per_node=8 tests/sft_ddp_worker.py \
  --device cuda --precision bf16
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29632 --nproc_per_node=8 tests/sft_ddp_checkpoint_worker.py \
  --workdir /tmp/NEW_UNIQUE_SFT_BF16_CHECKPOINT_TEST --device cuda --precision bf16
```

数值 worker 对比同样 CUDA BF16 autocast 的独立 single-global-batch 参考，检查实际 BF16 logits、FP32 参数/梯度、四轮累积、极小/非整除尾部及不均匀验证。BF16 微批 GEMM 分别舍入后再累积，参数比较容差为 `atol=5e-5, rtol=5e-4`，验证绝对误差 `<2e-3`；原 FP32 容差不变（参数 `atol=2e-7, rtol=2e-5`，验证 `<2e-6`）。checkpoint worker 通过真实 CLI 训练/验证，检查实际输出 dtype、rank0-only 保存和 FP32 权重/优化器状态；它不是实际 800M 模型验收。

### 2026-11-18 BF16 切换与验收记录

以下远程事实来自主执行代理在 `h100-04` 的实际检查汇报。

- 原八卡 FP32/global64 正式任务已按用户要求停止，最后 step `1557`、loss `4.899857`；torchrun 收到 SIGTERM 后退出码 `1`。这是主动停止，不据此认定训练数值失败；未产生 checkpoint，不将该进度当作 resume 来源。旧目录和源码保留。
- 新不可变源码快照：`h100-04:/home/runke/minidllm-sft-v3-800m-bf16-code-20261118`，训练器 SHA256 与本地一致：`80e5c76d225e603c1a8a4cfd23e7ee016d70268cd7eec2a4bd6bca00691a5ba0`。
- BF16 验收目录：`h100-04:/home/runke/minidllm-sft-bf16-numerical-20261118`。`2026-11-18 14:05:35 UTC+8` 主执行代理确认以下两项均退出码 `0`：
  - 八 rank CUDA/NCCL 数值验收：`n=65,73,1` 的累积/尾部/不均匀验证均 PASS，单 rank 非有限值传播 PASS；实际 logits 为 BF16，参数及梯度为 FP32。
  - 八 rank 生产 `main()` tiny checkpoint 验收：固定 eval loss `5.109809`，rank0-only epoch/base 两份保存、FP32 权重/优化器状态及所有 rank 清理均 PASS。此项替换 tiny 模型/配置，不能作为真实 800M 保存验收。
- 真实 800M 八卡 30-update 探针：`h100-04:/home/runke/minidllm-sft-bf16-800m-probe-20261118`，每卡 batch8、global128、BF16，master port `29638`。`2026-11-18 14:07:46 UTC+8` 主执行代理确认退出码 `0`，最后 step `30`、loss `5.246720`、grad norm `7.67825`；无错误、无 checkpoint 输出，结束后卡已释放。探针按设计不做固定验证或保存，不代表完整 epoch 或实际 800M 保存验收。
- 正式 BF16 launcher 于 `2026-11-18 14:08:12 UTC+8` 启动，运行目录为 `h100-04:/home/runke/minidllm-sft-v3-800m-ddp8-bf16-gb128-20261118`；使用同一新源码快照、缓存与预训练 epoch1 初始化，八卡每卡 batch8、global128、两轮累积、BF16、LR `1e-5`、warmup `200`、weight decay `0.01`、grad clip `1`、seed `42`、epochs `1`，master port `29639`。截至 `2026-11-18 14:09:37 UTC+8`，主执行代理确认已实际执行至 step **81 / 112,948**，当前更新 `samples=128`、loss `4.967422`、LR `4.05e-6`、grad norm `5.03392`；前两步 loss 分别为 `4.779187` / `5.034403`。没有退出标记或错误。GPU `0..7` 显存依次为 `27727 / 27241 / 27209 / 27471 / 27739 / 27433 / 27919 / 27579 MiB`，利用率为 `88 / 91 / 87 / 93 / 93 / 92 / 88 / 92%`。这些证据确认该时点八卡实际更新且近期指标有限，不代表后续持续健康或完整 epoch 完成。
- 正式输出目标：`h100-04:/home/runke/minidllm-sft-v3-800m-ddp8-bf16-gb128-20261118/out/sft_v3_800m.pt.epoch1` 及同目录 `sft_v3_800m.pt`。尚未观察到真实 BF16 epoch 保存，不把 tiny acceptance 产物视为正式输出。
- 主执行代理对最终代码的关联本地回归：**110 passed、2 skipped、4 deselected、20 subtests passed，6.43s，退出码 0**。本地无 CUDA，CLI 护栏/mock autocast/FP32 回归与编译不替代远程 BF16 验收。

尚待完整 epoch 验证及真实 800M checkpoint 落盘。BF16 运算舍入与 global batch/LR horizon 的改变会影响优化轨迹；数值 tiny 验收和短探针不保证相对旧 FP32/global64 的长期收敛或生成质量等价，也不等同于长期稳定性验收。


## 13. 周期完整检查点与显式恢复

本节为本地新增接口；**不表示已更新、停止或重启第 12 节的远程生产任务**，也不声称已有可恢复的生产中间产物。旧 format-1 SFT checkpoint 没有足够的游标与 RNG 信息，明确拒绝恢复。

- 默认 `--save_every 1000 --keep_last 3`：每完成 1000 次 optimizer update，所有 rank 一起收集小型 RNG 状态，仅 rank0 使用现有 `atomic_new_save` 原子发布 `<out>.stepN`。完整保存 FP32 模型、Adam 状态（含各参数组当前 LR）、总 step、epoch/下一样本游标、各 rank 的 Python/NumPy/Torch CPU/当前 CUDA 设备 RNG、配置、缓存指纹、初始化 SHA 和固定 LR horizon。
- format-2 的 `epoch` 为 **0-based 下一次训练所处的 epoch**，`sample_cursor` 为该 epoch 全排列中下一样本的偏移，不是 dataset 原始行号。周期检查点恰好处于尾更新后时，保留 `cursor=len(train)`，恢复后先执行该轮固定验证，再进入下一轮；epoch-final 检查点在验证之后保存 `epoch=已完成轮数, cursor=0`，不会重复已完成轮的训练或验证。样本排列仍使用原来的 `epoch_indices(seed, epoch)`。
- 每次成功发布后只清理**本次调用实际创建**的较旧 `.stepN`，保留最近 `keep_last` 份；不会删除 resume 来源、其他输出前缀、epoch-final 或 base 文件。发布失败不清理旧文件，rank0 保存/清理错误广播给所有 rank，避免其余 rank 进入后续训练 collective。
- `--resume /PATH/SFT_FORMAT2.stepN` 必须同时保留原 `--init /PATH/PRETRAIN_EPOCH1`，并使用全新的 `--out` 前缀。原预训练仍做完整架构/来源验证；恢复严格匹配 config、cache fingerprint、init SHA、world size、精度、device 类型、micro/global batch、seed、epochs、LR/warmup/weight decay/grad clip 及总步数。不能通过恢复变更 LR horizon 或训练规模。
- 每 rank 从 CPU mmap 加载完整恢复文件并 strict load 权重/Adam，恢复状态前完成模型构造及 DDP 包装；只交换小型错误状态，**不通过 object broadcast 复制多 GB checkpoint**。文件内容仅含 weights-only 安全数据，使用 `torch.load(..., weights_only=True)`。
- `--max_steps` 的原探针语义不变：不验证、不保存，不因增加周期保存而写出任何产物。`save_every` 与 `keep_last` 必须为正整数。

恢复命令在原训练命令基础上仅增加 `--resume` 并替换输出前缀，例如：

```bash
# 其余超参数、epochs、精度和 torchrun world size 必须与原任务完全一致。
# 路径为占位符；不是生产任务的重启授权。
torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29644 --nproc_per_node=8 \
  sft_v3_800m.py --mode train --cache /PATH/VERIFIED_SFT_CACHE \
  --init /PATH/v3_800m.pt.epoch1 --resume /PATH/OLD_OUTPUT.pt.step1000 \
  --out /PATH/NEW_RESUMED_OUTPUT.pt --epochs 1 --batch_size 8 --global_batch_size 128 \
  --lr 1e-5 --warmup_steps 200 --weight_decay 0.01 --grad_clip 1 \
  --seed 42 --precision bf16 --device cuda --save_every 1000 --keep_last 3
```

### 验证入口与边界

`tests/test_sft_resume.py` 检查严格契约拒绝、非法游标/RNG/旧格式、来源和路径保护、weights-only RNG roundtrip、原子不可覆盖和端到端恢复。独立 worker 不导入 pytest，使用 tiny dropout 模型，并额外消耗 Python/NumPy 随机数；比较连续训练与中途保存后恢复的权重、Adam 状态和 LR、最终 RNG、step/游标及 eval loss **逐元素完全一致**。覆盖 epoch 中间、尾更新后但尚未验证、验证完成后的 epoch 边界，global batch 尾部仅 1 个真实样本、周期保留和模拟 IO 失败广播。

```bash
python tests/sft_resume_worker.py --workdir /tmp/NEW_SFT_RESUME_SINGLE
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29643 --nproc_per_node=2 tests/sft_resume_worker.py \
  --workdir /tmp/NEW_SFT_RESUME_DDP
```

本地实际验证：`/Users/mac/base/bin/python -m pytest -q tests/test_sft_resume.py tests/test_sft_trainer.py tests/test_sft_data.py -rs`，退出码 0，**75 passed，4.56s**。macOS 本地测试仅验证单进程 CPU，不把它等同于 Gloo/NCCL 多 rank、真实 BF16 或 800M 长跑保存验收。CUDA 内核跨设备/版本的确定性不由此保证；严格配置相同是恢复的必要条件，不是任意硬件环境逐位一致的保证。


主执行代理补充的独立远程证据：两进程 CPU Gloo worker 在 `h100-04:/home/runke/minidllm-sft-bf16-numerical-20261118/resume-acceptance-filestore` 完成，退出码 0，7.11s；随机模型的 model/Adam/LR/每 rank RNG 精确一致，三个恢复边界、周期保留及 IO 错误广播均 PASS。独立源码暂存于 `/home/runke/minidllm-sft-resume-code-20261118`，**不是当前生产训练使用的源码**。worker 每次模拟新 launcher 时使用独立 FileStore，避免同一测试进程重复初始化 Gloo 时复用旧 rendezvous key；未因此改变生产初始化逻辑。主执行代理本地关联全量回归：144 passed、2 skipped、4 deselected、20 subtests passed，6.34s，退出码 0（后续 worker-only FileStore 修改后编译也成功）。这些是 tiny CPU 测试，不代表 CUDA/NCCL/真实 800M 恢复已验收。

## 14. 可选 W&B 日志与恢复验收探针

训练默认 `--wandb_mode disabled`，不导入或要求安装 W&B。显式启用时要求 `--wandb_project`，并可设置 `--wandb_dir`、`--wandb_name`；`offline` / `online` 为可选模式。离线或无网络容器应使用 `offline`，例如在原训练命令后增加：

```bash
--wandb_mode offline --wandb_project MiniDLLM --wandb_dir /work/wandb --wandb_name NEW_RUN_NAME
```

W&B SDK 是可选运行时依赖；启用后缺失依赖、初始化失败或写日志失败均广播给所有 rank 并明确终止，不静默退化成没有日志的训练。仅 rank0 import/init/log/finish；每次调用前后保存并恢复 Python、NumPy、Torch CPU 及当前 CUDA 设备 RNG，避免 SDK 同步调用消耗训练随机状态。初始化在模型/DDP 构造及恢复状态加载之后，且同样受 RNG 保护；finally 关闭 run。SDK 自身后台线程不应调用训练进程的全局 Torch/NumPy 随机流。

每次 update 记录 `train_loss`、`lr`、`grad_norm`、1-based `epoch`、本次真实 `samples`、累积 `samples_seen`、`global_step`；W&B 的 step 使用总 optimizer update 数，恢复后从 checkpoint 的下一 step 继续。固定验证记录 `eval_loss/eval_completed`，成功保存记录 `checkpoint_saved`、路径和游标；同 step 的多个事件以 `commit=False` 合并，下一 step 或 finish 时落盘。config 仅记录严格训练/来源契约、恢复来源与输出前缀，不复制环境变量、认证信息或整个进程配置。

每次 CLI 调用创建**新的 W&B run**，不自动复用旧 run ID；恢复时可用明确的新 `--wandb_name` 标注来源，global step 保持连续。离线 `.wandb` 文件不是云端已同步的证据；应检查运行目录实际记录，联网同步需另行执行授权操作。日志记录不上传模型或 checkpoint artifact。

新增独立 tiny CUDA 随机恢复验收入口（保持逐元素精确比较，不因 BF16 放宽标准）：

```bash
python -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 \
  --master_port=29643 --nproc_per_node=8 tests/sft_resume_worker.py \
  --workdir /tmp/NEW_SFT_RESUME_CUDA --device cuda --precision bf16 --fake_wandb
```

`--fake_wandb` 验证只有 rank0 初始化、记录、关闭，step 恢复连续，且故意消耗三种 CPU RNG 和 CUDA RNG 的 SDK 不改变连续/恢复最终模型、Adam 与每 rank RNG。它不是实际 SDK 离线文件验收。

真实 800M 有界验收使用 `tests/sft_resume_800m_probe.py`：正常 torchrun 命令中将训练脚本替换为该脚本，在训练参数之前传 `--phase interrupt --stop_step 2 --`。它只包装原子保存函数，step2 成功写盘后通过原有 rank0 错误广播有计划停止；不替换模型、配置或数据。随后以相同训练参数、全新输出前缀和 `--resume OLD.step2` 运行 `--phase resume --stop_step 4 --`，恢复后执行至总 step4，按 `--max_steps` 语义不验证、不再保存。应使用独立输出目录并预留完整模型/Adam 检查点磁盘；该探针不是完整 epoch 或长期稳定性验收。

本次本地针对性回归：`/Users/mac/base/bin/python -m pytest -q tests/test_sft_resume.py tests/test_sft_trainer.py tests/test_sft_data.py tests/test_sft_ddp.py -rs`，退出码 0，**80 passed、1 skipped，3.60s**。覆盖 fake SDK 的日志/恢复/RNG 中立性、缺失 SDK、调用失败的 RNG 恢复、CLI 限制及现有 SFT 数据/训练/DDP 回归。本地无 CUDA；实际 CUDA/NCCL、真实 800M 与真实 SDK 离线记录的独立验证进展见下方，不能由本地回归代替。

### 2026-11-18 本轮独立验证补记

以下结果由主执行代理实测并提供，本节仅记录证据与适用边界：

- **本地最终回归 PASS**：`/Users/mac/base/bin/python -m pytest -q tests -k 'not gloo'`，退出码 `0`；**149 passed、2 skipped、4 deselected、20 subtests passed，7.30s**。此命令明确排除了 Gloo 测试，不作为本地多 rank/CUDA 验收。
- **八卡 CUDA BF16 tiny 随机恢复 worker PASS**：远程目录 `/home/runke/minidllm-sft-resume-bf16-numerical-20261118`，`logs/train.exit=0`。使用 `--fake_wandb`，连续与恢复训练的 model、Adam、LR 和每 rank RNG 精确一致；覆盖 mid-epoch、pre-eval tail、post-eval boundary 三种恢复边界、周期保留及 IO 错误广播。此项为 tiny 随机模型验收，不等同于真实 800M checkpoint 恢复或真实 W&B SDK 离线记录验收。
- **真实 SDK 隔离导入检查 PASS**：`/home/runke/minidllm-wandb-deps-20261118` 中 `wandb 0.23.0` 与 `torch 2.10.0+cu130`、`transformers 5.5.1` 导入成功。此结果只证明该隔离依赖组合可导入，不证明真实训练日志已成功写入或同步。
- **真实 800M 恢复与 W&B 离线探针 PASS**：目录 `/home/runke/minidllm-sft-800m-resume-wandb-probe-20261118`，整体退出码 `0`，interrupt / resume 两个 phase 均为八 rank PASS。主执行代理使用独立 CPU mmap 读取 step2 checkpoint，确认 `format=2`、`global_step=2`、`epoch=0`、`cursor=256`、8 份 rank RNG、176 份 Adam state 且每份 state 的 step 均为 `2`。对原生 W&B datastore 的只读副本扫描（解析 `nested_key`）确认：run `vch7pmzi` 的 history step 为 `[1, 2]`，loss 为 `5.096393 / 5.491036`，exit `0`；run `vesy0f1e` 的 history step 为 `[3, 4]`，loss 为 `5.146148 / 5.545095`，exit `0`。这证明真实 checkpoint 可加载恢复、离线日志分新 run 且 step 连续；**未进行真实 800M 连续训练与恢复训练的精确对比**，精确一致性由上述 tiny 随机 worker 单独验收。离线记录不是云端同步证据，也不代表完整 epoch、长期稳定性或生成质量验收。
- **新正式任务启动中，健康状态待确认**：launcher 于 `2026-11-18T14:50:35+08:00` 下发成功（launcher 退出码 `0`，仅表示下发成功，不是训练完成）；启动前八卡均空闲，`/home` 可用空间为 `523 GB`。目录 `/home/runke/minidllm-sft-v3-800m-bf16-gb128-ckpt-wandb-20261118`。配置为八卡 BF16、每卡 batch8、global batch128、LR `1e-5`、warmup `200`、epochs `1`、每 `1000` update 保存、保留最近 `3` 份周期 checkpoint、W&B `offline` / project `MiniDLLM`。此次重新从原预训练 epoch1 权重初始化，不是从旧 SFT step8684 续训（旧任务没有可用 checkpoint）。截至本次更新，仅确认启动指令已下发，尚不能声明实际训练更新健康、周期 checkpoint 已落盘或完整 epoch 已完成。
- **新正式任务后续健康实测**：主执行代理随后确认上述任务已实际更新至 step **120**，loss `4.712881`；八卡显存约 `27300–27900 MiB`、利用率 `85–93%`，尚无 `train.exit`。真实 W&B offline run `excv7dmf` 的记录文件已写入 `65536 bytes`；此项仅确认文件写入，未进行完整 history 扫描，也不代表云端同步。当前尚未到首个周期保存点 step1000，**不能声称正式 checkpoint 已落盘**。这些观测表明该检查时点训练在推进，不等同于长期稳定性或完整 epoch 完成。
