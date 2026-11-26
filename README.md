# MiniDLLM

MiniDLLM 是一个用于研究离散掩码扩散语言模型的项目：训练时还原被遮盖的 token，生成时按块从左到右推进、在块内迭代去噪，而不是逐 token 的 next-token prediction。本文以当前代码的 800M、1024 上下文、16-token 块配方为主，介绍从数据准备到本地问答的完整路径。

## 快速开始

### 模型训练

**环境与资源。** 在仓库根目录执行以下命令。训练示例面向 Linux、NVIDIA GPU 和原生 BF16；CUDA 构建版本须与驱动兼容。[Dockerfile](Dockerfile) 记录的参考环境是 CUDA 13.0.2、PyTorch `2.10.0+cu130`、Transformers `4.57.1`、PyArrow `25.0.1`。下面使用相同 Python 包版本；没有 GPU、只做 CPU 推理时，将 PyTorch 安装行换成适合本机的官方 CPU 构建。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install transformers==4.57.1 numpy pyarrow==25.0.1
```

**准备本地资源。** 自行取得预训练 JSONL、SFT JSONL 和完整的 MindLM tokenizer 目录；仓库不保证附带这些资源，也不提供可直接下载的公开 checkpoint。请先阅读下文的数据身份约束，不能将任意 JSONL 代入预训练示例。所有路径替换为本地绝对路径，`RUN_DIR` 使用新的运行目录，不要复用已有输出前缀。

```bash
export DATA_DIR=/absolute/path/to/data
export TOKENIZER_DIR=/absolute/path/to/mindlm_tokenizer
export RUN_DIR=/absolute/path/to/runs/minidllm-new
export PT_CACHE="$RUN_DIR/pretrain-cache"
export SFT_CACHE="$RUN_DIR/sft-cache"
mkdir -p "$RUN_DIR/out"
```

**1. 预处理预训练语料。** 单进程构建不可变缓存，检查源文件摘要、去重和原始行划分。`block_causal_1024` 会设置 1024 上下文；预训练入口没有通用的 `--max_seq_len` 参数。

```bash
python -m minidllm.pretrain --mode prepare --recipe block_causal_1024 \
  --data_path "$DATA_DIR/pretrain_t2t.jsonl" --tokenizer_path "$TOKENIZER_DIR" \
  --cache "$PT_CACHE" --block_size 16 --eval_rows 256

python -m json.tool "$PT_CACHE/manifest.json"
export TOKENIZER_SHA="$(python -c 'import json,os; print(json.load(open(os.path.join(os.environ["PT_CACHE"], "manifest.json")))["tokenizer_sha256"])')"
```

人工核对 manifest 的 `raw_sha256`、`tokenizer_sha256`、词表、上下文及统计，再继续。这里读取的是**实际缓存**的 tokenizer 摘要，不是通用的固定 SHA。分词器目录内容改变会改变摘要，不要在制备缓存后修改它。

**2. 短程探测，再正式预训练。** 以下八卡只是示例，不是默认或硬性要求。预训练支持 `torchrun` 的 1、2、4、8 个进程；单卡可改为 `--nproc_per_node=1`。调整卡数或 microbatch 时，global batch 必须不小于 `卡数 × microbatch`，且能被该乘积整除；改变 global batch 会改变更新次数及学习率日程。先确认显存、磁盘和 probe 结果，再手动运行正式训练。

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode probe --recipe block_causal_1024 --objective mask_only --epoch 1 \
  --cache "$PT_CACHE" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --block_size 16 --batch_size 4 --global_batch_size 128 --seed 0 \
  --lr 5e-4 --warmup_steps 200 --grad_clip 1 --probe_warmup 2 --probe_steps 3

torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode train --recipe block_causal_1024 --objective mask_only --epoch 1 \
  --cache "$PT_CACHE" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --out "$RUN_DIR/out/pretrain.pt" --block_size 16 \
  --batch_size 4 --global_batch_size 128 --seed 0 \
  --lr 5e-4 --warmup_steps 200 --grad_clip 1 --log_every 20 \
  --save_every 1000 --keep_last 2
```

probe 从随机初始化开始测量，不读写 checkpoint。正式训练每 1000 次更新保存完整周期状态，保留最新两个周期断点。整轮结束生成 `pretrain.pt.epoch1`，供 SFT 使用；这套单轮配方不会另写一个名为 `pretrain.pt` 的最终文件。

**3. 准备并检查 SFT 缓存。** 使用同一 tokenizer；超长回合整体跳过，不截断。缓存检查会读取文件核对摘要及索引，大语料需要相应时间与磁盘空间。

```bash
python -m minidllm.sft --mode prepare \
  --data_path "$DATA_DIR/sft_t2t.jsonl" --tokenizer_path "$TOKENIZER_DIR" \
  --cache "$SFT_CACHE" --max_seq_len 1024 --block_size 16 \
  --eval_fraction 0.01 --seed 42 --reasoning_policy drop \
  --tool_policy exclude --long_context_policy skip_turn

python -m minidllm.sft --mode check --cache "$SFT_CACHE"
```

**4. 从预训练 epoch1 权重开始 10,000 步 SFT。** 只转移模型权重，重新建立 AdamW 与学习率日程。此处的 `--epochs 1` 提供数据遍历边界，`--sft_steps 10000` 才是本次阶段训练的停止点，不能将其称为完整一轮 SFT。

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.sft \
  --mode train --init "$RUN_DIR/out/pretrain.pt.epoch1" \
  --out "$RUN_DIR/out/sft.pt" --cache "$SFT_CACHE" \
  --max_seq_len 1024 --sft_steps 10000 --epochs 1 \
  --attention_mode block_causal --tail_mode fixed_visible --short_answer_every 0 \
  --batch_size 8 --global_batch_size 128 --lr 1e-5 --warmup_steps 200 \
  --weight_decay 0.01 --grad_clip 1 --seed 42 --precision bf16 --device cuda \
  --save_every 1000 --keep_last 2 --wandb_mode disabled
```

终点执行固定验证并保存 **`$RUN_DIR/out/sft.pt.step10000`**，不是 `sft.pt` 或 `sft.pt.epoch1`。示例 global batch 128 对应 1,280,000 个训练回答块，并非全量 SFT 缓存。上述命令按顺序手动执行，不会自动排队或串联训练。

### 模型推理

使用本地 SFT checkpoint 和与其摘要一致的 tokenizer。推理入口按 checkpoint 配置重建模型、严格加载权重，以 **FP32** 在 GPU 或 CPU 上运行。

```bash
export WEIGHT="$RUN_DIR/out/sft.pt.step10000"

# GPU：单题后退出；CUDA_VISIBLE_DEVICES 选择物理 GPU
CUDA_VISIBLE_DEVICES=0 python eval_llm.py --device cuda \
  --weight "$WEIGHT" --tokenizer "$TOKENIZER_DIR" \
  --prompt "请用一句话介绍你自己。" --max-new-tokens 128

# CPU：交互式单轮问答，每题独立，输入 /exit 退出
python eval_llm.py --device cpu --threads 12 \
  --weight "$WEIGHT" --tokenizer "$TOKENIZER_DIR" --max-new-tokens 128
```

- 问题通过 tokenizer 的 `chat_template` 包装。当前入口将“模板化问题 + 回答”的总预算限制为 **256 token**，即使模型以 1024 上下文训练也一样；这不是模型训练长度的说明。
- `--max-new-tokens` 取值为 1–256，实际生成还受 `256 - 模板化问题长度` 限制。问题已占满预算时会报错，需缩短问题。
- 默认解码继承 [evaluation/protocol.py](evaluation/protocol.py)：块大小 16、每块最多 16 步、greedy、temperature 1、块内编辑关闭、重复惩罚 1（关闭）。可显式使用 `--editing-threshold` 和 `--repetition-penalty` 调整后两项。
- 每块经多次前向逐步定稿；**不是一次 forward 就生成 16 个 token**。当前实现没有 KV cache，每步重新计算历史与活跃块。整块定稿后才检查 EOS，并在首个生成的 EOS 处结束。

## 数据介绍

### Tokenizer

主配方使用 **MindLM BPE tokenizer**：模型词表大小 6,401，MASK ID 6,400，EOS ID 2。使用 `AutoTokenizer` 加载本地目录，SFT 与问答依赖其 `chat_template`；不能仅凭相同词表大小替换另一份 tokenizer。

请自行准备完整且可信的 tokenizer 文件，并用缓存 manifest / checkpoint 的摘要核对身份。当前 JSONL 预训练封装会启用 `trust_remote_code=True`，因此不要向它传入未经审查的目录或未知远程资源；SFT 准备显式禁用远程代码，推理从本地目录加载。

代码还支持先分词的 Parquet 预训练路径：缓存记录大词表信息，训练时自动读取 `vocab_size` 和 `mask_id`。这属于可选的另一套数据/模型配置，不是本文默认 MindLM 配方；不同词表的 checkpoint 不兼容。转换与准备方式见[训练指南](docs/guides/training.md#用-llada-分词语料做预训练)。仓库不承诺随附完整的 MindLM 或 LLaDA tokenizer。

### Pretrain 数据

输入为 UTF-8 JSONL，每行包含非空 `text` 字符串：

```json
{"text":"这是一段用于学习语言分布的正文。"}
```

本文使用项目既有的 `pretrain_t2t.jsonl` 快照，以原始文件 SHA-256 确定身份；同名文件不代表与该快照逐字节一致。请自行准备匹配文件，代码不会自动下载语料。

当前预训练 CLI **绑定固定数据契约**，并非任意语料通用入口：

| 项目 | 当前约束 |
| --- | --- |
| 原始总行数 | 8,468,827 |
| 训练候选 | 原始前 7,621,944 行 |
| 留出候选 | 其余 846,883 行 |
| 默认原始文件 SHA-256 | `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d` |
| 固定验证 | 默认取前 256 篇有效留出文档，每篇两个窗口；可选 512 篇 |

准备过程先按原始行划分候选，再过滤无效/过短文本、按原文去重并排除跨集重复。`block_causal_1024` 保留最多 1024 token，过滤正文中的 EOS/MASK；未到长度上限时保留或补入终止 EOS。manifest 记录有效数、过滤数、源文件和缓存文件摘要。

`--expected_data_sha256` 可以指定预期摘要，**但不能同时改变固定总行数和切分边界**。换语料需要相应调整并验证代码中的 split 契约；当前 CLI 没有任意设置总行数的选项，不能只换路径或 SHA 就宣称可训。

在项目指定快照与 MindLM、1024/16 处理参数下，既有缓存统计为 **7,621,911 篇有效训练文档 × 每篇两个抽样窗口 = 15,243,822 个窗口**。global batch 128、八卡示例对应 **119,093 次更新**；这些不是任意数据的固定规模，实际以 manifest 与日程计算为准。

### SFT 数据

项目记录的来源为 `gongjy/minimind_dataset/sft_t2t.jsonl`，参见 [数据集页面](https://huggingface.co/datasets/gongjy/minimind_dataset) 和 [SFT 数据方案](docs/experiments/v3-800m/sft.md)。代码读取的顶层键是 **`conversations`，不是 `messages`**：

```json
{"conversations":[{"role":"user","content":"什么是掩码语言模型？"},{"role":"assistant","content":"它通过上下文还原被遮盖的文本。"}]}
```

- 支持 `system`、`user`、`assistant`；system 只能在开头，assistant 必须紧随 user，且至少有一个 assistant 回合。
- 示例 `reasoning_policy=drop` 丢弃独立的 `reasoning_content`，不将其作为监督内容；正文内嵌 think 标签仍会排除。工具调用、特殊角色分隔符等也会排除。
- 对规范化对话去重后，按对话摘要和 seed 划分训练/验证集（示例验证比例 1%），再展开各 assistant 回答块，避免同一对话跨集。
- 使用聊天模板确定 prompt/answer 边界；只对 assistant 回答及末尾 EOS 建立目标块。超出上下文的回合整体跳过，不做截断。
- 缓存中的全部回答块与 `fixed_visible` 可训练视图是两个口径：后者会排除无法容纳完整 16-token 活跃块的边界样本。阶段训练的 10,000 步不等于遍历任一全量口径。

数据来源、下载版本和适用许可需要使用者自行核验；本仓库不对第三方数据另行授予许可。

## 模型结构

### 结构

核心实现见 [minidllm/model.py](minidllm/model.py) 与 [minidllm/blocks.py](minidllm/blocks.py)。

```text
Token Embedding
  → 24 × [RMSNorm + 时间 scale/shift → Attention → 残差
          RMSNorm + 时间 scale/shift → SwiGLU FFN → 残差]
  → RMSNorm → 独立 LM Head

t（当前块掩码比例）→ 时间 MLP → 每层 Attention / FFN 的 scale、shift
```

- Attention 使用 PyTorch SDPA；Q/K 分头后先做 RMSNorm，再对每头前 50% 维度应用 Partial RoPE。
- 块因果注意力允许当前块访问历史块与自身，禁止历史块访问未来块，块内双向。预训练从文首按 16 token 对齐；SFT/问答则将整个 prompt 视为一个双向可见块，从回答起点重新划分 16-token 块。
- 训练输入为干净历史和被加噪的当前块。`mask_only` 只还原当前块被遮盖的真实 token/EOS，预测与目标在**同一位置**，不右移标签做 next-token loss。先对每个窗口的目标位置求平均交叉熵，再对窗口求平均。
- `fixed_visible` 将末尾不足块长的部分用 MASK 补齐。这些补位可作为注意力 key 被看到，但不参与监督；时间条件按真实块 token 的掩码比例计算，不按补齐长度计算。
- 默认时间模式是 `global`：同一窗口各位置接收相同时间条件。模型另有实验性的 `clean_history` 模式，将历史时间设为 0；这不是快速开始训练命令的默认行为。

### 配置

[config_800m()](minidllm/config.py) 在基础配置上设置 800M 架构；不能把基础 `MiniDLLMConfig` 的 8 层、768 维、384 长度当作本文训练配置。

| 配置项 | 本文主配方 |
| --- | --- |
| Transformer 层数 | 24 |
| 隐藏维度 | 1280 |
| 注意力头 | 10 × 128 |
| SwiGLU 中间维度 | 5120 |
| 词表 / MASK / EOS | 6401 / 6400 / 2 |
| Q/K RMSNorm | 开启 |
| Partial RoPE | 0.5（每头前 64 维旋转），theta 10000 |
| Embedding / LM Head | 不共享权重 |
| Dropout / Norm epsilon | 0 / 1e-6 |
| 参数量 | 804,652,544（上述 MindLM 配置） |
| 训练上下文 / 块长 | recipe 设置为 1024 / 16 |

模型配置随 checkpoint 保存并严格校验。历史架构、不同 tokenizer 或不同上下文契约不能直接混用于训练恢复或 SFT 初始化；推理入口会依据 checkpoint 配置加载，而不是假定所有权重都属于当前默认结构。

## 实验

### 预训练

**目标：** 从随机初始化学习块级条件去噪能力，为后续问答微调提供底座，不把掩码验证损失直接等同于对话质量。

**流程与步骤：**

1. 校验原始数据、可信 tokenizer 与固定 split，按快速开始生成并审查缓存 manifest。
2. 以 `block_causal_1024 + mask_only` 构造窗口。每篇文档每轮抽取两个文首对齐的目标块，覆盖全掩码与部分掩码情形；当前块之前保持干净，不读取未来块。
3. 先运行 probe 测量显存、吞吐及数据构建开销，再用新输出前缀正式训练一轮。八卡示例每卡 microbatch 4、global batch 128，通过梯度累积完成更新。
4. AdamW 使用 betas `(0.9, 0.95)`、二维及以上参数 weight decay 0.01；线性 warmup 200 次更新到 `5e-4`，之后余弦衰减到峰值 10%（`5e-5`），梯度裁剪阈值 1。
5. 每 1000 步保存完整状态、保留两个周期断点；整轮结束在固定留出窗口上计算 mask loss，并保存 `.epoch1`。

中断恢复使用显式 `--resume` 和**新的 `--out` 前缀**，保留 AdamW、随机状态与样本游标，要求代码、缓存、配置、world size、batch 和完整日程契约一致。`--stop_after_steps` 只用于保存并停止，不缩短学习率日程，也不产出表示整轮完成的 `.epoch1`。恢复说明见[训练指南](docs/guides/training.md)。

### 有监督微调

**目标：** 从同架构的预训练 epoch1 权重学习聊天模板下的 assistant 回答和 EOS，而非继续无条件正文预训练。

**流程与步骤：**

1. 按对话去重和划分验证集，再展开回答块；运行 `--mode check` 验证不可变缓存。
2. 通过 `--init` 核对预训练架构、tokenizer、上下文和 recipe 来源。首次 SFT 仅加载模型权重，使用新的 AdamW，不继承预训练优化器。
3. 设置 `block_causal + fixed_visible`，自然采样回答块，仅监督当前块被掩码的真实回答/EOS；不启用辅助损失或短答案重采样。
4. 快速开始示例训练 10,000 次更新，八卡每卡 microbatch 8、global batch 128；warmup 200 次更新至 `1e-5`，随后余弦衰减至 `1e-6`，梯度裁剪 1。下限比例 0.1 内置于代码，无额外 floor CLI 参数。warmup 后按“已完成衰减更新数 / 衰减更新总数”计算进度，最后一次更新达到下限。
5. 周期保存完整状态，终点固定验证并保存 `.step10000`。问答可检查生成行为，但少量交互样例不构成模型质量指标，仍需独立、可复现的评测。

**可选：延续到完整一轮。** `--extend_to_epoch SOURCE_SFT` 与首次阶段训练不同：保留已完成阶段的 AdamW、RNG 和 cursor，以阶段终点学习率继续，不重新 warmup。基于既有 `fixed_visible` 视图的 123,306,213 个有效训练块，global batch 128 的全轮累计目标为 `ceil(123306213 / 128) = 963330` 步；示例从 step 10000 接续，固定 LR 为 `1e-6`。这些规模仅对应该缓存视图。

使用时保留原预训练 `--init`，将原 SFT 命令中的 `--sft_steps 10000` 替换为 `--extend_to_epoch "$RUN_DIR/out/sft.pt.step10000"`，并指定新的 `--out`。保留原 batch、seed、LR/warmup 等来源契约参数，它们用于校验，不会触发新的 warmup。该模式及中途 `--resume` 均严格核对数据、配置和完整状态；不要把它当作任意权重的续训开关。更多命令与恢复约束见[训练指南](docs/guides/training.md)，历史研究资料见[文档索引](docs/README.md)。

## 开源协议

本项目代码采用 [MIT License](LICENSE)，版权声明为 `Copyright (c) 2026 MiniDLLM contributors`。

MIT 许可不覆盖第三方数据、tokenizer 或依赖，它们分别适用各自许可；本文也不据此宣称第三方资源或训练权重可任意再分发。使用与发布前请分别核验来源和授权范围。
