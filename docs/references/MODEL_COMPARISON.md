# 模型结构对比：LLaDA2.1 vs Mercury-3 vs MiniDLLM

本文对比三个扩散语言模型（Diffusion LLM）的模型结构。MiniDLLM 是本文档所在项目。

> **说明**：LLaDA2.1 与 MiniDLLM 的结构来自公开论文、官方权重分析与本项目代码，信息完整可靠。**Mercury-3 的具体结构信息不完整**（截至 2025 年 8 月，公开可确认的是 Inception Labs 的 Mercury 系列早期版本；Mercury-3 的详细架构未经官方完整披露），下表对其标注为"推断/部分确认"。

---

## 1. 总览对比

| 维度 | LLaDA2.1 | Mercury-3（部分确认） | MiniDLLM |
|------|-----------|----------------------|----------|
| **开发方** | 清华大学 / 智谱（GLM） | Inception Labs | 本项目 |
| **扩散类型** | 离散掩码扩散（absorbing state） | 连续嵌入扩散 | 离散掩码扩散 |
| **生成方式** | 迭代精炼（block-wise） | 并行生成（多 token 同时解码） | 渐进揭掩码迭代 |
| **注意力** | 双向注意力 | 双向注意力 | 双向注意力 |
| **参数量** | 16B（非 embedding） | 未完全披露 | ~21.6M |
| **MoE** | 是（256 专家） | 推断有 | 否（Dense） |
| **时间条件** | 有（扩散步） | 有 | 有（掩码比例 t） |

---

## 2. LLaDA2.1 结构（来自官方分析与权重）

**核心特性**：MoE 扩散语言模型，masked diffusion，block-wise iterative refinement。

| 组件 | 配置 |
|------|------|
| 生成方式 | 扩散式迭代精炼（非 token-by-token） |
| 注意力 | 双向注意力（非因果掩码） |
| MoE | 256 专家，每 token 激活 8 个 |
| 总参数 | 16B（非 Embedding） |
| 层数 | 20 层（Layer 0 为 Dense MLP，Layer 1~19 为 MoE） |
| 隐藏维度 | 2048 |
| 注意力头 | 16 query heads / 4 KV heads（GQA） |
| head_dim | 128 |
| 位置编码 | Partial RoPE（50%，rotary_dim=64） |
| 归一化 | RMSNorm（Pre-Norm） |
| FFN | Dense MLP（Layer 0）+ MoE（Layer 1~19） |
| MoE 路由 | Group-Limited TopK（8 组 × 32 专家 → 选 4 组 → top-8） |
| 词表 | 157,184 |
| 输出头 | Final RMSNorm → LM Head |

**关键设计点**：
- **GQA**：16 Q heads / 4 KV heads，降低 KV Cache 开销（1/4）
- **Partial RoPE**：只对 head_dim 前 50% 维度施加旋转位置编码
- **MoE**：Sigmoid 路由 + Group-Limited TopK，避免负载不均
- **扩散生成**：初始化填 `[MASK]`，按 block_length=32 分块，每块迭代去噪 steps=32 次，置信度 > threshold 接受，支持 editing_threshold 回改

---

## 3. Mercury-3 结构（部分确认/推断）

> **诚实说明**：Mercury 系列（Inception Labs）是首个商用扩散 LLM。公开可确认的是初代 Mercury 与 Mercury-Coder 的设计理念：**连续嵌入扩散（continuous embedding diffusion）+ 并行 token 生成**。Mercury-3 的具体架构（层数、隐藏维度、词表等）截至知识截止（2025-08）**未经官方完整披露**，以下为其系列设计理念的推断。

| 组件 | 配置（推断/部分确认） |
|------|----------------------|
| 扩散类型 | 连续嵌入扩散（Gaussian noise over embeddings） |
| 生成方式 | 并行生成（一次 forward 生成多个 token） |
| 注意力 | 双向注意力（扩散模型通用） |
| 速度 | 自回归模型的 5~10 倍 |
| 可控性 | 支持 schema / 语义约束 |
| 变体 | Mercury（通用）、Mercury-Coder（编程） |

**与 LLaDA 的核心区别**：
- **扩散空间**：Mercury 在**连续嵌入空间**加高斯噪声；LLaDA 在**离散 token 空间**用 `[MASK]` 吸收态
- **训练目标**：Mercury 预测干净嵌入（MSE）；LLaDA 预测被掩 token（交叉熵）
- **生成**：Mercury 反向扩散连续嵌入后映射回 token；LLaDA 迭代揭掩码

---

## 4. MiniDLLM 结构（本项目）

**核心特性**：小型 LLaDA 风格掩码扩散模型，Dense，带时间条件。

| 组件 | 配置 |
|------|------|
| 词表 | 6401（6400 BPE + 1 mask token） |
| 隐藏维度 | 384 |
| 层数 | 8 |
| 注意力头 | 6 × 64（MHA，非 GQA） |
| 最大序列长度 | 256 |
| 参数量 | ~21.6M |
| 归一化 | RMSNorm（Pre-Norm） |
| FFN | SwiGLU（gate/up/down） |
| 注意力 | 双向 MHA（fused QKV） |
| 位置编码 | 可学习绝对位置嵌入 |
| 时间条件 | scalar t → MLP → 加到隐藏状态 |
| 扩散 | 离散掩码（上限 0.9） |
| 生成 | 渐进揭掩码（LLaDA 式迭代精炼） |

**关键设计点**：
- **双向注意力**：无因果掩码，每个位置可见全序列
- **时间条件嵌入**：把掩码比例 t 注入模型，感知去噪难度（修复边际坍缩）
- **掩码上限 0.9**：避免极端全掩样本主导
- **SwiGLU**：门控 FFN
- **tied embedding**：lm_head 与 token_emb 共享权重

---

## 5. 三者在扩散机制上的对比

| 维度 | LLaDA2.1 | Mercury-3 | MiniDLLM |
|------|-----------|-----------|----------|
| 扩散空间 | 离散 token（MASK） | 连续嵌入 | 离散 token（MASK） |
| 噪声类型 | 吸收态 MASK | 高斯噪声 | 吸收态 MASK |
| 训练损失 | 交叉熵（掩位置） | MSE（干净嵌入） | 交叉熵（掩位置） |
| 生成算法 | block-wise 迭代精炼 | 反向扩散 + 映射 | 渐进揭掩码迭代 |
| 时间条件 | 扩散步 | 扩散步 | 掩码比例 t |

---

## 6. 设计选择说明（MiniDLLM 为何这样选）

MiniDLLM 主要参考 **LLaDA2.1** 的掩码扩散路线，而非 Mercury 的连续嵌入扩散，原因：

1. **SFT/LoRA/RL 全链路更易打通**：掩码扩散的损失是 token 级交叉熵，生成直接出 token，天然适合监督微调与奖励优化；Mercury 式连续扩散在 RL 阶段需跑整条反向扩散链，极难稳定。
2. **实现简单**：离散掩码扩散无需维护连续嵌入的噪声调度与映射。
3. **小模型可行**：掩码扩散每步一次 forward，计算量可控。

**与 LLaDA2.1 的差异**（为适配小模型）：
- Dense FFN（无 MoE）
- MHA（无 GQA）
- 绝对位置嵌入（无 RoPE）
- 更小规模（21.6M vs 16B）

---

## 7. 参考链接

- LLaDA2.1 论文：https://arxiv.org/abs/2506.17298
- LLaDA2.1 分析文档：`docs_llada/`
- Mercury / Inception Labs：https://chat.inceptionlabs.ai/
- Mercury 相关论文：https://huggingface.co/papers/2508.02193
