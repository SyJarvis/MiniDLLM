# 复现 800M 训练

在仓库根目录运行。下面是单机八卡 BF16 配置，使用 PyTorch、Transformers 和 NumPy。Dockerfile 记录了 CUDA 13 环境和库版本。准备原始预训练 JSONL、SFT 对话 JSONL 及实验使用的分词器目录，将示例路径替换为本地绝对路径。输出目录为本次新运行专用。

```bash
DATA_DIR=/path/to/data
TOKENIZER_DIR=/path/to/mindlm_tokenizer
RUN_DIR=/path/to/runs/new-block1024
SFT_CACHE=/path/to/caches/sft1024
TOKENIZER_SHA=cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532
mkdir -p "$RUN_DIR/out"
```

**1. 构建预训练缓存，随机初始化并训练一轮。** `block_causal_1024` 选择当前配方和 1024 窗口。数据准备按原始语料行划分训练和留出集，训练时核对语料、分词器和缓存文件的摘要。

```bash
python -m minidllm.pretrain --mode prepare --recipe block_causal_1024 \
  --data_path "$DATA_DIR/pretrain_t2t.jsonl" --tokenizer_path "$TOKENIZER_DIR" \
  --cache "$RUN_DIR/cache" --block_size 16

torchrun --standalone --nnodes=1 --nproc_per_node=8 --module minidllm.pretrain \
  --mode train --recipe block_causal_1024 --epoch 1 \
  --cache "$RUN_DIR/cache" --expected_tokenizer_sha256 "$TOKENIZER_SHA" \
  --out "$RUN_DIR/out/pretrain.pt" --block_size 16 --seed 0 \
  --batch_size 4 --global_batch_size 128 --lr 1e-4 --warmup_steps 200 --log_every 20
```

**2. 准备 SFT 缓存，在新底座上训练 10,000 步。** 已有同一数据和设置的完整缓存可直接传给训练入口。SFT 从 `pretrain.pt.epoch1` 加载模型权重，重建优化器和学习率日程。

```bash
python -m minidllm.sft --mode prepare --data_path "$DATA_DIR/sft_t2t.jsonl" \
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

**3. 在单卡验收。** 入口核对预训练父权重、`sft.pt.step10000`、分词器和对照实验的 SFT 缓存摘要。使用同一批 60 道短题、8 道跨块题、32 道长检索题和 4,096 个验证块。结果保存在 `$RUN_DIR/results/summary.json`，需人工判读的回答保存在 `pending_review.jsonl`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m evaluation.evaluate \
  --run-dir "$RUN_DIR" --sft-cache "$SFT_CACHE" --tokenizer "$TOKENIZER_DIR"
```

各入口支持 `--help`。在安装了 pytest 的环境下运行 `python -m pytest -q tests` 可执行回归测试。
