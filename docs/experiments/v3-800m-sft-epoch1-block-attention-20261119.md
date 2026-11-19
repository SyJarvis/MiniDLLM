# v3 800M SFT epoch1：全双向与块级单向注意力的六问对照（2026-11-19）

## 目的与证据口径

同一个**已经完成的 SFT epoch1 checkpoint**，分别用旧版全双向注意力和新版“块间单向、块内双向”注意力进行六个单轮问答。只比较固定解码结果，不重新训练、不评估新模型权重；这不是预训练 epoch1 的生成探针（见 [预训练 epoch1 报告](v3-800m-epoch1-generation-20261118.md)），也不是准确率或性能基准。

本地逐条读取的两份 `results.json` 副本：

| 推理 | 远端原件（h100-04） | 本地副本 SHA-256 |
| --- | --- | --- |
| 旧：全双向 | `/home/runke/minidllm-sft-epoch1-singleturn-eval-20261118/results.json` | `8cf53b0e6b339c2c9d8fa7ce5724fa59de7442d2225d7e7d5db657e6e734545f` |
| 新：块级单向 | `/home/runke/minidllm-sft-epoch1-blockcausal-eval-20261119/results.json` | `65f0ab5d3a6a0b638c3b85f7c18ab81d0282cf7cd8c1780cf6e063d39aad8e84` |

本地副本分别位于 `/private/var/folders/pw/11mvrl6s5q73n96nkdm2y69w0000gn/T/opencode/sft-epoch1-bidirectional-20261118.json`、`/private/var/folders/pw/11mvrl6s5q73n96nkdm2y69w0000gn/T/opencode/sft-epoch1-blockcausal-20261119.json`；本轮只读 SSH 核对两次远端 `results.json` 的 SHA-256 与大小，并在 scp 后重新计算本地 SHA-256，均与上表一致。还核对了两次 run 的 `launch.txt`、`probe.exit`、`probe.py` SHA-256 与大小，以及下述训练日志、checkpoint、模型源码哈希、镜像 ID 和镜像内软件版本；**本轮只整理已完成评测的报告，没有重新运行推理或训练**。

## 实验条件与模型输入输出

- **权重**：`h100-04:/home/runke/minidllm-sft-v3-800m-bf16-gb128-ckpt-wandb-20261118/out/sft_v3_800m.pt.epoch1`，远端 `stat` 核对大小 9,557,768,943 B、`sha256sum` 核对 SHA-256 `7b26a2e9b727b9b8c3c78d8435094b8bd2b813278acf06047a23ca8022764f8d`。SFT 由**预训练 epoch1 权重**初始化，不等于直接测试预训练 epoch1 权重；远端核对 `logs/train.exit=0`，`train.log` 的 `[eval]` 记录 SFT cache 的 **148357 个 eval blocks** 上 eval loss **3.492984**。此 loss 属训练流程的固定评测，**不是以下六问的评分**。两份 JSON 均记载 step=112948、device=`cpu`、dtype=`fp32`；本轮没有独立逐项检查 checkpoint 内部所有参数。
- **结构**：项目 [`pretrain_v3_800m_ddp.py`](../../pretrain_v3_800m_ddp.py) 的 `config_800m` 与 [`config.py`](../../config.py)：24 层，d_model=1280，10 heads × head_dim=128，FFN=5120；vocab_size=6401（含 mask ID 6400）、max_seq_len=384、dropout=0。checkpoint 探针据运行记录使用 `torch.load(..., weights_only=True, mmap=True)`，核验 `format_version=2`、config 一致、tokenizer SHA-256 `cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532` 与 SFT cache fingerprint `008e37fafb7f245bf403a42e814da73a4ace36df22da33c150fb48e26da8394f`。
- **输入**：每例只有一条 `role=user` 的 `content`（下文逐字列出），用 tokenizer `apply_chat_template(messages, add_generation_prompt=True)` 构造模型 prompt IDs；六题顺序 `greeting`、`fact`、`math`、`instruction`、`explain`、`greeting_personal`，两份 JSON 的题目、顺序相同。
- **输出与解码**：每题生成 **80 个 token**，block_size=16，steps_per_block=16，temperature=1，`sample=False`（贪心）、`editing_threshold=None`、`repetition_penalty=1`；没有启用编辑或重复惩罚。JSON 中 `raw` 是完整生成 token 的 decode（**不含 prompt**），可能包含 EOS 及 EOS 后文本；本文逐题转录的是 `answer`（截至**首次** EOS、**不含 EOS 本身**），另列 `eos`。本地核对 12 条 `raw.split('</s>', 1)[0] == answer`；若没有 EOS，则记录达到固定 token 预算，可能截断于词中或出现解码替代字符 `�`。输出保留原有的换行、空格、Markdown 符号和 `�`，不修订病句。
- **环境**：节点 `reexen-h100-04`；镜像 `deeplearning-dev-runke-cu13:latest`，远端 `docker image inspect` 核对镜像 ID `sha256:b359efaac77f7160285845dacbe2db8e59242ac0f1984827a018af80af445964`；实际镜像内核对 Python 3.12.3、torch 2.10.0+cu130、transformers 5.5.1。本轮两次评测的实际 `docker run` 命令使用 `--network none --cpus=8 --memory=32g --read-only --tmpfs /tmp:rw,nosuid,size=1g`，`CUDA_VISIBLE_DEVICES=''`、`OMP_NUM_THREADS=8`；两次 `launch.txt` 记录起止时间等运行标识（新版还记录模型和 probe SHA），不包含容器配置；推理在 CPU FP32 上执行，未占用 GPU（当时所有 GPU 另有任务）。
- **运行**：远端核对两次 `probe.exit=0`，旧版 2026-11-18 **22:01:42–22:03:11**（+08:00），新版 2026-11-19 **08:15:11–08:16:41**（+08:00）；不是同时间或同硬件负载下的测速。两次的 `probe.py` 位于各自 run 目录中，远端核对其字节 SHA-256 与大小相同，SHA-256 均为 `806c46059bd8c75749f1a57d6218d089377bcb6d850407a9544e94fc9690e7c2`；本轮远端读取过新版 `probe.py` 原文，旧版仅核对同哈希。它沿用旧 step38k probe 思路，但与仓库的 [`probe_v3_800m.py`](../../probe_v3_800m.py)（预训练 24 样本探针）不是同一实验。

## 实验代码与流程（复现定位）

代码根目录 `/home/runke/minidllm-sft-checkpoint-wandb-code-20261118` 只读挂载到容器 `/code`；旧版使用其中 `model/minidllm_v2.py`（远端核对 SHA-256 `97a21299834cbd6314347650a961742d1f1f220572a8182788dcd6cde1d84c5d`，未逐行重读旧版源码）。新版在 `/code/model/minidllm_v2.py` 以只读 bind mount 覆盖，源文件 `/home/runke/minidllm-sft-epoch1-blockcausal-eval-20261119/minidllm_v2.py`，远端核对 SHA-256 `56bbaa4ec35beb91723428b1925a27d80146e05f7300011487735510264d5411`，与本地 [`model/minidllm_v2.py`](../../model/minidllm_v2.py) 文件哈希一致。两次相同的 `probe.py` 挂载于 `/eval`；checkpoint 只读挂载 `/eval/final.pt`；`/home/runke/MiniDLLM/mindlm_tokenizer` 只读挂载到容器供 tokenizer 使用。这里记录核对过的挂载关系与环境要素，**不是完整 `docker run` 命令的逐字转录**。

1. 按只读挂载关系启动无网络、无 GPU 容器，校验 checkpoint 格式、结构配置、tokenizer 与 cache 指纹；载入同一份 SFT epoch1 `model_state_dict`，仅将推理模型实现切换为旧/新文件。没有重新训练。
2. 按同一 `probe.py` 将六个单用户消息转换为 chat-template prompt，逐题调用 `generate_blockwise`。核心调用参数为 `gen_len=80, block_size=16, steps_per_block=16, temperature=1.0, sample=False, editing_threshold=None, repetition_penalty=1.0`；模型逐块追加 16 个 MASK 并在各块内逐步解码，只将**当前活跃块**追加到序列中，不预先追加未来未生成的块。用 `raw` 留存整个生成 token decode，用首次 EOS 前缀作为 `answer`，记录 EOS 布尔值。上述是根据远端读取的新版 `probe.py` 和哈希相同的旧版探针整理的流程摘要，不是源码逐行转录。
3. 比较两次 `results.json` 中对应六例的 `messages`、`answer`、`raw` 与 `eos`。两次文件中 generation 参数（除了文件未显式记载的 temperature，按 probe 运行记录为 1）相同；两次均为 CPU/FP32、step112948。

**真正的实现差异**：旧版模型没有块注意力 mask，SDPA `is_causal=False`，因此在已拼接的序列中所有位置双向可见；虽然生成按块依次推进，旧版历史位置的 query 仍可关注当前活跃块。新版的本地代码 `forward(..., block_ids=...)` 构造布尔 mask `block_ids[q] >= block_ids[k]`，`generate_blockwise` 给 prompt 全部分配 block 0，已生成块依次为 1、2……，SDPA 仍设 `is_causal=False`（由显式 mask 决定可见性）；即当前块能看 prompt、历史块和自身整块，历史块不能反看后续块。参见 [`model/minidllm_v2.py`](../../model/minidllm_v2.py) 的 `forward`、`generate_blockwise` 和 [`tests/test_model_v2.py`](../../tests/test_model_v2.py) 的 mask 测试。**checkpoint 训练时采用全双向注意力，直接替换推理掩码是训练/推理分布不匹配**；本次只隔离推理实现差异，不能外推为“用块掩码重新训练后的效果”。本轮远端只核对旧版源码哈希、未逐行重读旧版；新版源码哈希已与本地文件对照。

## 六问原文与回答

以下 `text` 块是 JSON 的 `messages[0].content` 和 `answer` **完整原文**，不含本报告的标点或改写；围栏内开头的空行表示原文首字符为 `\n`，紧贴结束围栏前的空行表示原文末字符为 `\n`（并非每条都有首尾空行）。每个回答的 EOS 状态单独标在标题行。

### 1. greeting：自我介绍

**Q**

```text
你好，请简单介绍一下你自己。
```

**旧回答（eos=false）**

```text
你好！我是一个AI助手，没有个人经历或情感。但我可以为你介绍一些关于自己生活的介绍：

## 生活介绍：

## 生活介绍：

## 生活介绍：

- 生活介绍：
- 生活介绍：
- 生活介绍：
- 生活介绍：
- 生活介绍
```

**新回答（eos=true）**

```text
你好！我是一个AI模型，没有个人经历或情感，但我可以分享一些关于你生活的有趣信息。如果你有任何问题或需要帮助，我很乐意为你提供一些有趣的帮助！如果你有任何需要帮助或需要帮助的话，请随时告诉我，请随时告诉我！
```

旧版出现标题和列表循环、到上限仍未 EOS；新版先完成自我定位但仍明显复述“帮助/告诉我”。

### 2. fact：中国首都

**Q**

```text
中国的首都是哪里？只回答城市名。
```

**旧回答（eos=false）**

```text

中国的首都是北京。中国的首都是北京。

**首都**：中国的首都是北京。中国的首都是北京。

**首都**：中国的首都是北京。

**首都**：中国的首都是北京。

**首都**：中国的首都是北京。

**首都**：中国的
```

**新回答（eos=true）**

```text

中国的首都是大都市，位于中国的大都市。中国的首都是大都市，位于中国的大都市。
```

旧版提到了正确城市北京，但不符合“只回答城市名”且循环、截断；新版 EOS 前把首都写成“大都市”，事实错误且违反格式。新版 `raw` 的 EOS 后虽含“北京”，**不能**回填到首次 EOS 前的回答里。

### 3. math：苹果数量

**Q**

```text
小明有3个苹果，又买了5个，送给朋友2个，现在还剩几个？
```

**旧回答（eos=false）**

```text
小明有3个苹果，送给朋友2个，又买了5个，因此还剩下的苹果数量为：  
**3 - 5 = 6个**  

**答案：现在还剩6个苹果。**  
**答案：现在还剩6个苹果。**  
**答案：
```

**新回答（eos=true）**

```text
小明有3个苹果，送给了2个，送给了2个，因此剩余的水果数量为：3 - 2 = 6个。

**答案：小明还剩下6个苹果。**  

**答案：6个**

```

两者最终都写“6个”（正确计算应为 3+5−2=6），但旧版 `3 - 5 = 6`、新版 `3 - 2 = 6` 均为错误等式；不能因答案数字正确就认为推理正确。

### 4. instruction：三种水果

**Q**

```text
请列出三种水果，每行一种，不要解释。
```

**旧回答（eos=false）**

```text

1. 苹果 - 苹果（香蕉）：苹果（香蕉）：香蕉（香�）：香蕉（香蕉）：香蕉（香�）：香蕉（香蕉）：香蕉（香蕉）：香蕉（香�）：香蕉（香蕉）：香�
```

**新回答（eos=false）**

```text

**水果**：苹果、香蕉、橙子、香蕉、苹果、香蕉、橙子、苹果、香蕉、橙子、橙子、苹果、橙子、橙子、橙子、橙子、橙子、橙子、橙子
```

均未做到“每行一种、只列三种”；新版至少出现苹果、香蕉、橙子三类，但重复多次；旧版的 `�` 为原始解码替代字符，不应手动修复。

### 5. explain：蓝天

**Q**

```text
为什么白天能看到蓝色的天空？请用简单的话解释。
```

**旧回答（eos=true）**

```text

白天能看到蓝色的天空是因为蓝光在大气层中穿透明光线，而蓝光在大气层中穿透明光线，这可能导致光线穿过蓝光的反射。此外，白天的大气层中穿透明光线，使得蓝光穿透明的光，从而形成更透明度的蓝色光线。
```

**新回答（eos=true）**

```text
蓝天在天空中呈现蓝色，因为蓝天在天空中呈现蓝色，而蓝色则呈现蓝色。蓝色则呈现蓝色，而蓝色则呈现蓝色。蓝色则呈现蓝色，而蓝色则呈现蓝色。此外，蓝色也呈现蓝色，因为蓝色在天空呈现蓝色。

```

两者都没有清楚解释太阳光在大气中蓝光更易散射这一关键机制；旧版说法语义混乱，新版是循环式同义反复。

### 6. greeting_personal：小雨和猫

**Q**

```text
我叫小雨，喜欢养猫。请和我打个招呼。
```

**旧回答（eos=true）**

```text

当然可以！如果你有任何具体的问题或需要帮助的地方，可以告诉我，我会尽力帮助你。请告诉我你遇到了什么问题或需要帮助的地方，我会尽力帮助你。

如果你有任何问题或需要帮助的地方，请告诉我，我会尽力帮助你解决！

```

**新回答（eos=true）**

```text

当然可以！请告诉我你想要什么类型的动物，我会尽力帮你解答。请告诉我你想要什么类型的动物，我会尽力帮你解答，并为你提供详细的帮助。

```

两者均未按要求向“小雨”打招呼，也未自然回应养猫这一信息；新版还把已给的“猫”变成再次询问动物类型。

## 结论与限制

六例中，旧版 **2/6**、新版 **5/6** 在 80-token 输出中出现 EOS；这只是该固定样本的终止现象，**不表示新版回答更正确**。新版首都题明显从“北京”变为错误的“大都市”，其他题即使更早 EOS，重复、格式失败、错误等式和未利用用户信息仍在。旧版也有大量复述、截断和指令不遵循。不能凭六个定点问答推断总体准确率、统计显著性、速度改善或重新训练后的潜力；两次运行时间不同，记录的逐题 seconds 不构成受控速度对照。

本轮经只读 SSH 核对两次评测的 `launch.txt`、`probe.exit=0`、`results.json`/`probe.py` 的远端 SHA-256 与大小、旧新版模型源码 SHA-256，SFT `train.exit=0` 与 `train.log` 的 `[eval]`、checkpoint 的远端大小与 SHA-256、`docker image inspect` 的镜像 ID 和镜像内软件版本；还远端读取了新版 `probe.py` 原文。scp 后本地核对两份 JSON SHA-256、六题顺序与参数、12 条 `answer` 与首次 EOS 前 `raw` 一致性，并核对新版模型本地文件 SHA-256。**未逐行重读旧版源码，未逐项独立核查 checkpoint 内部参数，本轮没有重新运行先前已完成的两次推理**；不修改远端、不启动训练。
