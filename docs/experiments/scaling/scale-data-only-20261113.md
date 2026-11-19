# v3-stable 扩数据组任务单（2026-11-13）

**状态：数据组训练已于 2026-11-13T19:03:28+08:00 完成（exit 0）；旧基线与数据组在共同后验留出集上的离线评测已完成，三组整体对照及人工生成判读未完成。本文件保留实际启动协议和未预注册限制。负责人：本 agent（只负责数据组）。** 模型组、双扩组交由其他 agent；未经授权不代占它们的 GPU 或改动远端。目标是只把原始训练行界从 500,000 改到 2,000,000，模型仍用原始约 100M 架构；从随机初始化训练 2 epoch，不加载任何旧 checkpoint。

## 固定输入与隔离

- 共同参考：v3-stable 前 500k / 2 epoch，`/home/runke/minidllm-v3-stable-20261113-500k/out/pretrain_v3_stable_500k_2ep.pt`；对应日志及 `v3_block_decode_grid_20261113.json` 要保留原路径并登记实际哈希/版本，**只读**。旧留出集从原始第 500,001 行起，落在本组训练范围内，旧 heldout loss **禁止**与本组直接比较。
- 原始 JSONL：`/home/runke/MiniDLLM/data/pretrain_t2t.jsonl`，启动前已校验 8,468,827 原始行、SHA-256 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`。tokenizer 固定 `/home/runke/MiniDLLM/mindlm_tokenizer`，记录 tokenizer 文件清单及哈希；不要用 `config.py` 中的 `/mnt/data2/...` 默认路径误读数据或 tokenizer。
- 独占 **GPU0 一卡**；不申请 GPU1–4，不碰其它两组进程/目录。先协调确认 GPU0 归本组且空闲；繁忙则等待，不抢占/kill。本组目录为 `/home/runke/minidllm-scale-data-20261113/`，其中 `code/` 为固定代码快照（实际随 `/work` 以读写方式挂载，不是 Docker 只读挂载）、`out/pretrain_v3_scale_data_2m_2ep.pt` 为新 checkpoint、`logs/train.log`、`logs/train.exit`、`eval/` 分别保存训练、退出码与评测。禁止复用/覆盖旧产物。三个 checkpoint 约 `3 × 382 MB ≈ 1.15 GB`，输出盘还需足够空间容纳日志和评测产物。

## 执行门槛与训练约定

1. 从已确认版本复制 `pretrain_v3.py`、`block_sample_v3.py`、`config.py`、`data.py`、`pretrain_v2.py`、`model/minidllm_v2.py` 及所需依赖到**固定代码快照**；锁定各文件 SHA-256、运行环境、命令、训练 seed。实际快照 `pretrain_v3.py` SHA-256 为 `9a514bce22e93d4631ca8a2df2c967388bbea6a6a18d87179d02c6c3258b381d`。`pretrain_v3.py` 已支持动态 `--max_rows` 分割和 loss/梯度/参数/评测非有限值 fail-fast；并发期间绝不能从会被别组覆盖的工作树运行。快照内显式设置正确 tokenizer 路径并记录改动/哈希；共同评测使用同一 tokenizer 版本。原始仓库和旧产物不改。
2. 使用快照里的 v2 架构（`config.py` 默认 `d_model=768, n_layers=8, n_heads=8, head_dim=96, max_seq_len=384, vocab_size=6401, mask_token_id=6400`；`model/minidllm_v2.py` 默认为 `ffn_hidden_dim=4*d_model`）；实例化后记实际 `sum(p.numel() for p in model.parameters())`，约 100M 只是目标量级，不能把近似值当实测值。保存/核对 checkpoint config 和模型哈希，与参考架构不一致就停。
3. 实际启动命令（`h100-04`，2026-11-13T11:42:01+08:00；物理 GPU0 通过 Docker `--gpus device=0` 分配，容器内为 `cuda:0`；脱离终端的启动器 PID 84149，实际脚本 `/home/runke/minidllm-scale-data-20261113/logs/run.sh`）：

   ```sh
   d=/home/runke/minidllm-scale-data-20261113
   docker run --rm --network none --gpus device=0 \
     -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/work/code \
     -v "$d":/work -v /home/runke/MiniDLLM:/home/runke/MiniDLLM:ro \
     -w /work/code --entrypoint python3 deeplearning-dev-runke-cu13:latest \
     -u pretrain_v3.py --data_path /home/runke/MiniDLLM/data/pretrain_t2t.jsonl \
        --max_rows 2000000 --holdout_rows 256 --epochs 2 --batch_size 16 \
        --global_batch_size 64 --block_size 16 --lr 1e-4 \
        --device cuda --out /work/out/pretrain_v3_scale_data_2m_2ep.pt \
     > "$d/logs/train.log" 2>&1
   ```

   启动器把启动/结束时间写入 `logs/launch.txt`，命令的 stdout/stderr 写入 `logs/train.log`，结束后把退出码写入 `logs/train.exit`。11:45 时曾处于 CPU 读取/分词阶段、GPU0 零占用且日志为空；这只是历史启动观察，最终退出状态见下方实测。`--holdout_rows 256` 从原始第 2,000,001 行起收集有效样本供训练后**内置 finite eval**；这不是三组同口径离线留出，不能拿其 loss 跨组比较。实际命令未设 `--max_steps`。
4. 保持训练目标：每条有效去重文本每 epoch 两个随机窗口，短前缀（最长 16）与较长前缀轮换，窗口全掩/部分掩轮换；目标块 16；每卡 microbatch 16、梯度累积到全局 64，lr 1e-4、warmup 200 更新、梯度裁剪 1.0、2 epoch，原 optimizer AdamW 分组不变。`pretrain_v3.py` 的更新数由实际有效训练文本数计算（每 epoch `ceil(2 * N / 64)`），不能把 2m 原始行当 2m 有效样本或写死 step 数。记录 `[data] split`、每 epoch checkpoint 和最终 step。

## 三组共同评测契约（离线评测前冻结；本组启动前未冻结）

- **原评测契约：离线评测前制作并冻结；本组已在共享清单冻结前启动，清单实际在训练后产生**：从原始第 2,000,001 行起，按原文 `text` 的 UTF-8 SHA-256 去重，排除与前 2,000,000 原始训练候选文本相同者，跳过无效/空文本和 tokenize 后少于 4 token 的文本，取前 256 个合格原文；冻结原始行号、原文或可复原的只读原文文件、hash、数据哈希、tokenizer 哈希、筛选代码哈希及可重放的筛选步骤。评测前核对冻结清单的版本与哈希，复核 256 条相互不重复、与两组 2m 及 500k 训练文本无交集；数量不足则停止并说明。此清单不是训练前预注册的外部测试集，跨组对照必须注明这一限制，也不能将其结果与历史旧 heldout loss 直接比较。`load_split(..., max_rows=500000, holdout_rows=256)` 自带 holdout 仅供该组内置 finite eval，且可能与 2m 组训练文本重合，**不能**用于跨组对照；三组各自的内置 holdout 也不能代替冻结清单。统一用冻结清单离线评测；重跑参考 checkpoint 在这份清单上的结果，旧基线 eval 仅作历史记录。
- 固定 `BlockDataset`/`collate_blocks`/`block_loss` 的评价实现和 RNG seed；两种 epoch parity（0、1）与两类前缀窗口（短/长）、全掩与部分掩分开输出样本数、加权平均 loss，并输出总体混合 loss、有限值检查。记录评测脚本版本/哈希、路径、seed、掩码/窗口抽样结果或可重放的样本清单；用**同一**清单评参考及三组，不可将各组自带随机 eval 当作同一测试集。
- 离线评测前冻结生成评测（本组启动前未预注册这些 prompt/口径）：旧四 prompt `人工智能`、`量子计算是`、`中国的首都是`、`春天的景色`（见 `test_blockwise_eval.py`）及新增固定事实 prompt `水的化学式是`；先核对旧四项和 `v3_block_decode_grid_20261113.json` 中实际 prompt/口径，有差异时记录并冻结**同一组** prompt 后再评。`model/minidllm_v2.py` 的 `generate_blockwise` 使用 `gen_len=32, block_size=16, steps_per_block=16, temperature=1.0, sample=True, repetition_penalty=1.0, editing_threshold=None`（无编辑）；随机种子 20261112、20261113、20261114，每个 seed × prompt 单独重置 RNG，保存原始 token 与解码文本。统计重复比（定义、分母、token/文本口径固定）、长短窗口指标与逐条人工事实正确性/连贯性判断；keyword 命中只作代理指标，不等同于事实正确。日志记录 checkpoint、评测版本、seed、指标定义、完整路径。AR 模型 tokenizer 不同，不能当严格同模型对照。

## 完成标准与交接

训练完成以进程 exit 0、`*.epoch1`、`*.epoch2` 及最终 checkpoint 存在、按 checkpoint 内 `config` 实例化并 `load_state_dict(..., strict=True)` 成功、训练 loss/grad_norm 与参数 finite 为条件；离线评测及逐 seed 人工判断属于进一步交接验收，不把两者混为一谈。核对 checkpoint `max_rows=2000000`、`data_sha256`、`split_stats`、实际 `step` 与运行日志；保存 GPU 占用/资源、快照与 tokenizer 哈希、输出路径、失败/中断状态。短/长、全/部分留出损失在共同结果 JSON 中评分；逐 seed 人工事实/连贯性判断仍待补齐，不宣称三组整体完成或与旧内置 heldout loss 可比。

## 实测补记（2026-11-16；不追溯为训练前预注册）

- **训练与权重**：`h100-04` 数据组独占 GPU0，2026-11-13T19:03:28+08:00 退出码 0；原始数据 8,468,827 行，训练行界 2,000,000、内置 holdout 256，2 epoch、共 125,000 更新步（每轮 62,500）。`/home/runke/minidllm-scale-data-20261113/out/pretrain_v3_scale_data_2m_2ep.pt`、`.epoch1`、`.epoch2` 三个 checkpoint 均存在；最终文件 399,694,819 bytes，SHA-256 `33e307f887188ecf0e7967f99eaa40a628e0105cebdfb4fc02587589b5519029`，按 checkpoint config strict load 通过，共 99,917,568 参数、65 个张量全部 finite，`max_rows=2000000`。训练内置 holdout loss 为 5.2732 / 5.0287（分别对应两 epoch），只用于本组运行检查，**不可与旧基线内置 loss 相比**。
- **只读旧基线与生成探针**：旧 checkpoint `/home/runke/minidllm-v3-stable-20261113-500k/out/pretrain_v3_stable_500k_2ep.pt` SHA-256 `33f82d6adb407778ac6aad53e77dd913f20ccceae4b1703bf0f5ec3fc6c23cae`，500k、step 31,250；top-level 无 `max_rows`，`split_stats.train=500000`。旧原始生成结果 `/home/runke/minidllm-v3-stable-20261113-500k/logs/v3_block_decode_grid_20261113.json`；新结果 `/home/runke/minidllm-scale-data-20261113/logs/scale_data_decode_grid_20261116.json`，新探针 exit 0。两组探针仅权重与输出路径不同：相同 8 prompt × 3 seed，32 token，block 16 / steps 16、temperature 1、sample、repetition penalty 1、无 editing；每组整套 192 records，其中固定 `b16_s16` 为 24 条。该固定档的重复 3-gram 均值旧 0.1681 → 数据组 0.2056，非零重复 19/24 → 21/24；事实关键词命中 1/15 → 3/15 **仅是代理指标**。三次水的化学式生成出现 `H2O`，但混有 `H2O2`、错式和复读；北京/巴黎/东京/月球基本没有正确直接回答。8 prompt 样本太少，不作显著性推断或以关键词代替人工事实判读。
- **共同清单与离线 loss**：训练后才产生的 manifest `/home/runke/minidllm-scale-data-20261113/eval/shared_holdout_post2m_256_20261116.jsonl` SHA-256 `da8c60e544ba6cf43c3be5830a9d7be820d5355ea8aa784c93371f3ef65cdceb`，附 `.meta.json`；256 条来自原始第 2,000,001–2,000,256 行，非训练前预注册外部测试集。评测脚本本地 `/Users/mac/research/MiniDLLM/eval_scale_v3.py`、远端 `eval/eval_scale_v3_20261116.py`，SHA-256 `2c983dfd186c31dfe97ab9eb9a2fb6a3688847d4cdaab8d82ac064fc0ce87888`；Python seed 20261116，同一批冻结样本，2 epoch × 每行 2 window × 256 行 = 每组 1,024 条（各 epoch 512）。block 16；短/长由窗口索引偶/奇指定，**不是文本长度分类**；全掩/部分掩均在同一冻结样本集内评分，未单独保存逐样本 mask 清单，须凭脚本哈希与 seed 重放。两组在 GPU0 顺序推理，均 exit 0；结果 `/home/runke/minidllm-scale-data-20261113/eval/shared_holdout_losses_20261116.json` SHA-256 `0e5be050c39375f84783e351bfd7ca16d9d304de2fbfd32bb0266ebc3d7b1232`。旧基线 overall 5.893743991851807（epoch0 5.899090342223644，epoch1 5.888397641479969），数据组 overall 5.10568748600781（epoch0 5.125653330236673，epoch1 5.085721641778946）；各组 overall 计数均 1,024、每 epoch 512，各 loss 均 finite，同口径 overall 约下降 13.4%。短/长、全/部分分层结果以该 JSON 为准；**不与历史内置 holdout loss 混比**。
- **验收边界**：数据组训练退出、三份权重与 strict load / 参数 finite、旧基线及数据组共同清单上的离线 loss 与上述生成探针已有实测；逐 seed 人工事实/连贯性判断、样本语义近重复排查、其余两组同口径对照仍不在上述结果覆盖范围内。2026-11-16 08:31 的只读扫描在约定目录下未见其他两组，不排除它们在别处运行；不得据此宣称两组未训练或三组比较已完成。
