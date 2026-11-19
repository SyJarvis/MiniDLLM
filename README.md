# MiniDLLM

一个小型 **扩散语言模型（Diffusion LLM）** 教学/原型项目，采用 **离散掩码扩散 + 双向注意力 + 时间条件** 架构，目标是打通 **Pretrain → SFT → LoRA → RL** 全链路。

> 当前状态：**预训练已完成并验证**（v1，21.6M 参数，可生成连贯中文）。

README 主要记录历史 v1 教学基线；v3 800M/SFT 的当前状态与实验报告请看 [roadmap.md](roadmap.md)。

---

## 核心思路

与自回归模型逐 token 生成不同，扩散语言模型通过**迭代去噪**生成整个序列：

- **离散掩码扩散**：以吸收态 `[MASK]` 为噪声，训练时随机掩码部分 token，让模型预测被掩位置。
- **双向注意力**：无因果掩码，每个位置能看到全序列。
- **时间条件**：把掩码比例 `t` 嵌入模型，让模型感知去噪难度。

## 架构

| 组件 | 配置 |
|------|------|
| 词表 | 6401（6400 BPE + 1 mask token） |
| 隐藏维度 | 384 |
| 层数 | 8 |
| 注意力头 | 6 × 64 |
| 最大序列长度 | 256 |
| 参数量 | ~21.6M |
| 归一化 | RMSNorm |
| FFN | SwiGLU |
| 注意力 | 双向 MHA（fused QKV） |
| 位置编码 | 可学习绝对位置嵌入 |
| 时间条件 | scalar t → MLP → 加到隐藏状态 |

## 快速开始

### 环境

- Python 3.10+
- PyTorch ≥ 2.0（CUDA / MPS / CPU 均可）
- transformers（加载 BPE 分词器）
- wandb（可选，offline 记录）

### 数据

预训练语料：`{"text": "..."}` 格式的 jsonl（如 `pretrain_t2t.jsonl`）。
分词器：MindLM BPE（`mindlm_tokenizer/`）。

### 预训练

```bash
python pretrain.py \
    --max_rows 500000 \
    --epochs 2 \
    --batch_size 32 \
    --device cuda \
    --data_path /path/to/pretrain_t2t.jsonl \
    --out out/pretrain_500000rows_2ep.pt \
    --use_wandb --wandb_project minidllm
```

每轮随机重排并无放回遍历样本，保留不足 32 条的尾批；默认学习率为 3e-4。可选 `--max_steps` 可限制总更新步数、提前停止。输出文件若已存在（包括显式指定 `--out`），训练会拒绝覆盖，需选择新路径。

v1 权重沿用训练时的历史文件名 `out/pretrain_v2.pt`，生成测试和诊断脚本也使用该路径。
下方训练日志是历史 v1 记录，不代表上述新结构 2 epoch 实验的结果。

### 生成测试

```bash
python gen_test.py
```

### 重建诊断

```bash
python diag.py
```

## 关键技术细节

### 掩码扩散训练

1. 采样掩码比例 `t ∈ [0, 1]`（linear 或 cosine 调度）。
2. 随机掩码 `round(t·L)` 个位置（上限 0.9L），替换为 `[MASK]`。
3. 模型预测所有位置 logits，仅在被掩位置计算交叉熵。
4. 反向传播更新。

### 渐进揭掩码生成

1. 以 `[MASK]` 填充生成区域，prompt 部分保持已知。
2. 每步：用当前 `t = 剩余掩码比例` 做一次 forward。
3. 按置信度从高到低揭掩一部分位置（固定比例）。
4. 重复直到全部揭开。

### 边际坍缩修复

小模型 + 均匀掩码会导致模型退化为"预测边际分布"（忽略上下文）。
修复手段：
- **时间条件嵌入**：告诉模型当前去噪难度。
- **掩码比例上限 0.9**：避免极端全掩样本主导。
- **增大容量**：d_model 256→384，层数 6→8。

修复效果：重建 top-1 准确率从 ~0.5% 提升到 **33.8%**（30% 掩码）。

## 训练日志

| 阶段 | 步数 | Loss | 重建准确率(30%掩码) |
|------|------|------|---------------------|
| 10k | 10,000 | ~3.8 | 26.5% |
| 20k | 20,000 | ~3.5 | 33.8% |

## 后续规划

- [ ] **SFT**：用 `sft_data_single.csv`（prompt/response 对）做监督微调
- [ ] **LoRA**：低秩适配微调
- [ ] **RL**：基于奖励优化（如 DPO / RLHF）
- [ ] 生成端增强：block-wise 分块 + editing threshold
