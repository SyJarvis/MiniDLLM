# 当前 800M 训练指南

在仓库根目录运行。下面是单机八卡 BF16 配置，使用 PyTorch、Transformers 和 NumPy。Dockerfile 记录了 CUDA 13 环境和库版本。准备原始预训练 JSONL、SFT 对话 JSONL 及实验使用的分词器目录，将示例路径替换为本地绝对路径。输出目录为本次新运行专用。

2026-11-24 起，新建模型默认使用 `use_qk_norm=True`、`partial_rotary_factor=0.5`、`tie_word_embeddings=False`。Q/K 在分头后、RoPE 前进行 RMSNorm，每个 128 维注意力头的前 64 维参与旋转，后 64 维保持不变，输入嵌入与输出头独立训练。这些配置随 checkpoint 保存和校验。旧架构权重不能直接用于新默认架构的 `--resume` 或 SFT `--init`，新架构应从随机初始化开始，再将同一架构的预训练权重交给 SFT。

下列第 1、2 步在当前代码上使用新架构。当前新运行的预训练默认峰值学习率为 `5e-4`、梯度裁剪阈值为 `1.0`，保留 200 次 optimizer update 的线性 warmup（可用 `--warmup_steps 0` 关闭）。warmup 后按完整训练的 optimizer update 总数做余弦衰减，最后一次更新达到峰值的 10%（默认 `5e-5`）；关闭 warmup 时首步即为 `5e-4`。legacy 配方按两轮计算总日程，`block_causal_1024` 按一轮计算；每次 optimizer 更新前设置学习率，在梯度累积完成后、optimizer.step 前裁剪。调度类型和下限随 checkpoint 保存，旧的衰减到零日程断点不能用新代码直接恢复，应使用对应冻结代码。SFT 当前日程见下文；历史运行日程不改写。

以下是当前配方的可迁移示例，不是完整历史环境复现包。当前模型为 **804,652,544 参数**（24层、d1280、10头、FFN5120、vocab6401 / MASK6400 / EOS2）。仓库不保证附带原始数据、完整tokenizer、缓存、权重、冻结执行目录或完整历史日志；需自行取得并核对身份与许可。不能把旧架构或旧零floor实验当作当前结果。

截至2026-11-26的固定记录：[本轮PT已完成](../experiments/records/pretrain-lr5e-4-20261125.md)、[10% floor SFT已完成](../experiments/records/sft-lr-floor-20261126.md)，[完整epoch续训](../experiments/records/sft-full-epoch-20261126.md)在16:57:14快照为step10,369；这些不是实时监控。其他实验资料为未维护历史归档，不纳入当前导航。

```bash
DATA_DIR=/path/to/data
TOKENIZER_DIR=/path/to/mindlm_tokenizer
RUN_DIR=/path/to/runs/new-block1024
SFT_CACHE=/path/to/caches/sft1024
TOKENIZER_SHA=cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532
mkdir -p "$RUN_DIR/out"
```

**1. 构建 MindLM 预训练缓存，随机初始化并训练一轮。** `block_causal_1024` 选择块注意力和 1024 窗口，`mask_only` 在每个窗口被遮盖的真实 token 上计算原位置损失。本轮采用这一目标，不混用历史辅助损失配方。数据准备按原始语料行划分训练和留出集。先用相同配置做短程 probe，测量吞吐和显存，随后正式训练。训练和 probe 从缓存核对分词器摘要，无需再传 `--tokenizer_path`。`minidllm-train` 容器使用 `python3`。

```bash
python3 -m minidllm.pretrain --mode prepare --recipe block_causal_1024 \
  --data_path "$DATA_DIR/pretrain_t2t.jsonl" --tokenizer_path "$TOKENIZER_DIR" \
  --cache "$RUN_DIR/cache" --block_size 16

torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode probe --recipe block_causal_1024 --epoch 1 \
  --objective mask_only \
  --cache "$RUN_DIR/cache" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --block_size 16 --seed 0 --batch_size 4 --global_batch_size 128 \
  --lr 5e-4 --grad_clip 1.0 --warmup_steps 200 --probe_warmup 2 --probe_steps 3

torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode train --recipe block_causal_1024 --epoch 1 \
  --objective mask_only \
  --cache "$RUN_DIR/cache" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --out "$RUN_DIR/out/pretrain.pt" --block_size 16 --seed 0 \
  --batch_size 4 --global_batch_size 128 --lr 5e-4 --grad_clip 1.0 --warmup_steps 200 --log_every 20 \
  --save_every 1000 --keep_last 2
```

周期断点命名为 `pretrain.pt.step1000`，使用 `format_version=2`、`checkpoint_kind=pretrain_step`，记录模型、优化器、当前 epoch/step、已消费窗口游标、各 rank 随机状态、辅助目标计数以及精确配置和数据身份。每次原子保存成功后，只清理同一输出前缀下超过 `keep_last` 的旧周期断点。整轮完成后的 `pretrain.pt.epoch1` 保留 `format_version=1`，供 SFT 初始化使用。

同一轮恢复时，选择仍存在的最新 `.stepN`，使用冻结的同一份代码、缓存、GPU 数量、batch 和学习率日程，并指定新的输出前缀。恢复直接从下一个窗口开始，不重放已消费样本，不重置优化器或学习率。

多卡恢复存在浮点归约边界，不能把恢复保证理解为跨运行的完整浮点轨迹逐位相同。模型、RNG、数据顺序和日程均须严格核验；历史多卡工程验收只对FP32 Adam moments使用既有数值界限，不据此保证800M完整训练轨迹逐位一致。本指南不附完整诊断环境或日志。

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode train --recipe block_causal_1024 --objective mask_only --epoch 1 \
  --cache "$RUN_DIR/cache" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --resume "$RUN_DIR/out/pretrain.pt.step1000" --out "$RUN_DIR/out/pretrain-resumed.pt" \
  --block_size 16 --seed 0 --batch_size 4 --global_batch_size 128 \
  --lr 5e-4 --grad_clip 1.0 --warmup_steps 200 --log_every 20 --save_every 1000 --keep_last 2
```

工程验证可加 `--stop_after_steps N`，在累计全局 step 达到 N 时保存完整周期断点并停止；它不改变整轮学习率衰减长度。恢复时 N 必须大于已保存的 step，也可以省略该选项继续完成整轮。中途停止不会写入表示整轮完成的 `.epoch1`。SFT 的 `--init` 应指向实际完成训练的输出前缀，例如恢复运行产生的 `pretrain-resumed.pt.epoch1`。

**2. 准备 SFT 缓存，在新底座上训练 10,000 步。** 已有同一数据和设置的完整缓存可直接传给训练入口。SFT 从 `pretrain.pt.epoch1` 加载模型权重，重建优化器和学习率日程。当前 SFT 内置峰值 10% 的学习率下限，无需也不提供额外 floor 参数。保留线性 warmup；之后按衰减段进度 `current_step / total_steps` 使用 `lr * (0.1 + 0.45 * (1 + cos(pi * current_step / total_steps)))`，这里两者仅指 warmup 后的已完成更新数和衰减更新总数。示例的第 1 次更新为 `5e-8`，第 200 次达到 `1e-5`，第 10,000 次精确达到 `1e-6`；关闭 warmup 时首步为峰值、末步为 10%。pilot / probe 停止边界不缩短完整日程。完整断点严格记录并核对调度类型、内置下限及总步数；缺失或不匹配此契约的旧 SFT 断点不能用当前代码 `--resume`，应继续使用对应冻结代码，避免静默切换日程。历史运行和冻结代码不受影响。

```bash
python3 -m minidllm.sft --mode prepare --data_path "$DATA_DIR/sft_t2t.jsonl" \
  --tokenizer_path "$TOKENIZER_DIR" --cache "$SFT_CACHE" \
  --max_seq_len 1024 --block_size 16 --eval_fraction 0.01 --seed 42 \
  --reasoning_policy drop --tool_policy exclude --long_context_policy skip_turn

torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.sft \
  --mode train --init "$RUN_DIR/out/pretrain.pt.epoch1" --out "$RUN_DIR/out/sft.pt" \
  --cache "$SFT_CACHE" --max_seq_len 1024 --sft_steps 10000 --epochs 1 \
  --attention_mode block_causal --tail_mode fixed_visible --short_answer_every 0 \
  --batch_size 8 --global_batch_size 128 --lr 1e-5 --warmup_steps 200 \
  --weight_decay 0.01 --grad_clip 1 --seed 42 --precision bf16 --device cuda \
  --save_every 1000 --keep_last 2
```

在正式SFT前检查缓存（会读取文件、核对摘要及索引，大语料需要相应时间）：

```bash
python3 -m minidllm.sft --mode check --cache "$SFT_CACHE"
```

## 将已完成SFT延续到完整epoch

此模式不是从任意权重重新开始训练。必须已完成同合同的有界SFT阶段，保留原PT `--init`、SFT来源、缓存、world size、batch、seed和日程等参数；使用新输出前缀。它与`--sft_steps` / `--stage_steps`互斥，不传`--max_steps`或`--pilot_steps`。

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.sft \
  --mode train --init "$RUN_DIR/out/pretrain.pt.epoch1" \
  --extend_to_epoch "$RUN_DIR/out/sft.pt.step10000" \
  --out "$RUN_DIR/out/sft-full.pt" --cache "$SFT_CACHE" \
  --max_seq_len 1024 --epochs 1 \
  --attention_mode block_causal --tail_mode fixed_visible --short_answer_every 0 \
  --batch_size 8 --global_batch_size 128 --lr 1e-5 --warmup_steps 200 \
  --weight_decay 0.01 --grad_clip 1 --seed 42 --precision bf16 --device cuda \
  --save_every 5000 --keep_last 3 --eval_every 50000
```

保留源模型、AdamW、所有rank RNG及cursor，不重放已访问块；**不新warmup**。CLI的`lr=1e-5`、`warmup_steps=200`用于原来源合同校验；实际固定LR为源峰值×floor，即`1e-6`。目标按当前视图的eligible训练块数自动推导，不能把完整缓存块数与过滤后的eligible块数混用。本轮为123,306,213块、global128，累计963,330步；源step10,000后剩余953,330步，末batch101。一轮包含源阶段访问过的块，不代表原始JSONL每行都参与。

保存与验证按累计step独立计数：新断点从15,000起每5000步保存、保留最新3份；每50,000步全量固定验证并继续训练，保护训练RNG；epoch结束另存完整`.epoch1`及输出前缀最终状态。常规断点滚动清理仅作用于本运行，不能用它删除源断点或旧run资产。

中途恢复同样保留原`--extend_to_epoch`来源、`--init`和所有合同参数，再加`--resume "$RUN_DIR/out/sft-full.pt.step15000"`，将`--out`改为新的前缀。示例step15000须实际已保存且仍存在；原来源断点必须保留。普通有界SFT恢复则保留原`--sft_steps 10000`等合同，加`--resume`并使用新`--out`，不能静默改成延伸合同。缺失或不匹配的旧断点应配套原冻结代码，而非绕过严格检查。

## 用 LLaDA 分词语料做预训练

这是可选的另一套数据/模型配置，不是本轮MindLM主线；词表和MASK身份不同的权重不兼容。以下只提供当前入口的转换与缓存配方，不引用旧运行路径或结果。

在含 PyArrow 的训练环境运行。先用本地 LLaDA 分词器将完整原始文件转换为 Parquet，再从中构建 1024 上下文的共享缓存。给新词表单独指定缓存和权重目录。

```bash
LLADA_DIR=/path/to/LLaDA2.2-mini-tokenizer
PARQUET=/path/to/data/pretrain_t2t_llada.parquet
LLADA_RUN=/path/to/runs/llada-block1024
mkdir -p "$LLADA_RUN/out"

python3 -m minidllm.pretrain_parquet --data_path "$DATA_DIR/pretrain_t2t.jsonl" \
  --tokenizer_path "$LLADA_DIR" --output "$PARQUET" \
  --expected_data_sha256 31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d

python3 -m minidllm.pretrain --mode prepare --recipe block_causal_1024 \
  --data_path "$PARQUET" --tokenizer_path "$LLADA_DIR" --cache "$LLADA_RUN/cache"
```

Parquet 每行对应一篇通过过滤和去重的原文，保留原始行号、训练或留出划分和完整正文 token ID。文件尾记录语料与分词器的 SHA-256，以及各划分和全量的有效文档数、正文 token 总数和正文严格超过 1024 个 token 的文档数。正文 token 计数排除结尾的文档 EOS。可直接读取这些统计：

```bash
python3 - "$PARQUET" <<'PY'
import json
import sys
import pyarrow.parquet as pq

meta = json.loads(pq.read_metadata(sys.argv[1]).metadata[b"minidllm"])
for split in ("train", "holdout", "total"):
    stats = meta["stats"][split]
    print(split, stats["documents"], stats["tokens"], stats["over_1024"],
          f'{stats["over_1024"] / stats["documents"]:.2%}')
PY
```

训练缓存按 32 位无符号整数存储 token。预训练仍从文首取最多 1024 个位置，只有到达原文末尾且还有空间时才追加 EOS。每轮重新抽取 16-token 块、生成掩码。下面的 LLaDA 示例沿用只监督 mask 的目标，训练入口读取这套缓存及其分词器摘要。

```bash
LLADA_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokenizer_sha256"])' "$LLADA_RUN/cache/manifest.json")
torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode train --recipe block_causal_1024 --epoch 1 --objective mask_only \
  --cache "$LLADA_RUN/cache" --expected_tokenizer_sha256 "$LLADA_SHA" \
  --out "$LLADA_RUN/out/pretrain.pt" --block_size 16 --seed 0 \
  --batch_size 4 --global_batch_size 128 --lr 5e-4 --grad_clip 1.0 --warmup_steps 200 --log_every 20
```

## 验证与使用边界

各入口支持`--help`；安装pytest后可运行`python3 -m pytest -q tests`做代码回归。这是可执行入口说明，不表示本次文档整理已重跑测试。

训练器固定留出mask loss不等于生成质量。使用生成/评测入口前应核对checkpoint架构、tokenizer、推理可见性和协议；本指南不再提供不适用于当前权重的旧冻结验收命令，也不承诺仅凭主线摘要复算全部历史结果。新增独立生成评测或其他训练需另行确定范围。
