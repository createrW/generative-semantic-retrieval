# 云端训练 Runbook（USC CARC / Colab / 租卡）

> 目标：把云端这一步变成"复制粘贴"。你只需要：本机打包一个小压缩包 -> 上传 -> 在云端跑**一条**命令 -> 把结果包拿回来。
> 所有命令都来自仓库里的脚本，三个平台共用同一个驱动 `scripts/cloud/run_pipeline.sh`，没有平台专属的训练逻辑。
>
> **关于数字**：凡是标注"估算"的时间、显存、费用都是按参数量 / token 数 / FLOPs 推出来的**估算**，不是实测。
> 第一次上云请先跑 2 分钟的 smoke test，再观察前几十步的速度和 `nvidia-smi` 显存，用实测值替换本文的估算。

---

## 0. 一页纸摘要（Colab 的完整命令流程见 §6.2）

```
本机                                 云端（任选一个平台）                          回到本机
─────────────────────────────        ───────────────────────────────────────────    ─────────────────────────
scripts/cloud/pack_bundle.sh   ->    解压 -> 装环境 -> smoke_e2e.sh (2 分钟, CPU)   tar xzf genrec_results.tar.gz
dist/genrec_cloud_bundle.tar.gz      -> scripts/cloud/run_pipeline.sh <config>      (得到 outputs/sft/<run>/summary.json
                                        训练 -> 诊断 -> 生成 val/test -> 评测          与 outputs/candidates/<run>/*.parquet)
                                     -> scripts/cloud/collect_results.sh
```

`run_pipeline.sh` 每一步都"输出已存在就跳过"，被中断后**原命令再跑一遍**即可续跑（训练按 stage 粒度续跑，见 §8）。

## 1. 资源预算（全部为估算，附算式）

训练配置（`configs/sft_warmup_full.yaml`）：Qwen2.5-1.5B，有效 batch 256（单卡 64 x 累积 4），warm-up 1 epoch（只训 770 个 SID embedding 行）+ 全参数 4 epoch。
真实数据（`data/sft/stats.json`，本机实测）：训练样本 259,983，验证/测试各 50,985；训练样本平均历史长度 5.47 个商品，
提示长度约 `40 + 5 + 4 x 5.47 ≈ 67` token，最长 `40 + 5 + 4 x 20 = 125` token。

### 1.1 显存（估算）

| 项目 | 算式 | 约 |
|---|---|---|
| fp32 权重 | 1.54 B 参数 x 4 B | 6.2 GB |
| 梯度 | 同上 | 6.2 GB |
| Adam 两个动量 | 2 x 6.2 GB | 12.3 GB |
| **小计（全参数，与 batch 无关）** | | **约 24.7 GB** |
| bf16 autocast 的权重副本 | 1.54 B x 2 B | 约 3 GB |
| 激活（不开 checkpointing） | 每 token 约 2-3 MB（粗估，28 层 x 约 0.1 MB）x batch x 该 batch 最长序列 | batch 64 约 15-22 GB；batch 16 约 4-5 GB |

结论（估算）：
- **A100-80GB**：`per_device_batch_size=64`（默认）约 43-50 GB，可跑。
- **A100-40GB（Colab 常见）**：默认 batch 64 会 OOM；用 `per_device_batch_size=16 grad_accum_steps=16`（有效 batch 仍为 256）约 33-35 GB，已很紧；仍 OOM 就 `8 x 32`，或加 `model.gradient_checkpointing=true`（激活降到约 1-2 GB，速度约慢 30%）。
- 多卡 DDP（**只适用于自己租的 8 卡机器，见 §7；CARC Discovery 没有 8 卡节点，§5 是 9 个单卡任务**）每张卡持有一份完整副本（再加梯度 bucket，约多 6 GB），所以 8 x A100-40GB 要用每卡 batch 16：`NUM_GPUS=8 PER_DEVICE_BATCH=16`（有效 batch = 8 x 16 x 2 = 256）。估算约 24.7 + 6 + 3 + 5 = 39 GB，已经贴近 40 GB 上限；OOM 就 `PER_DEVICE_BATCH=8`（累积自动变为 4）并加 `model.gradient_checkpointing=true`。
- 生成阶段（bf16 权重 3 GB + KV cache，`B x K x T x 29 KB`，B=16、K=50、T=130 约 3 GB）远小于训练，任何 24 GB 以上的卡都够。
- 不要在 T4/V100 上训练：没有可用的 bf16 加速，显存也不够。

### 1.2 时间（估算）

- 训练 token：259,983 x 67 ≈ 17.4 M token/epoch（不含 padding）。训练配置默认 `length_bucketing: true`（长度相近的样本组成一个 batch，batch 之间随机顺序），padding 约为真实 token 的 1.0 倍；早先随机 batch 的估算用的是 1.5-1.8 倍，现已作废。
- 全参数训练 FLOPs ≈ 6 x 1.31 B（非 embedding 参数；loss 只在最后 6 个位置算 logits，lm_head 几乎不占算力）x 17.4 M token ≈ 1.4 x 10^17 FLOPs / epoch。
- 单张 A100 按 60-100 TFLOPs 有效算力（约 20-32% MFU，HF eager + autocast 的常见水平）：**约 25-40 分钟 / epoch**（估算；`outputs/sft/<run>/progress.json` 与 `colabctl.py status` 会给出实测的 samples/s 和 ETA，第一次上云后请用实测值替换本节）。
- 单卡一个完整配置：warm-up 1 epoch（只算激活梯度，约 2/3 开销，约 15-25 分钟）+ 全参数 4 epoch（约 1.7-2.7 小时）+ 诊断（约 1-2 分钟）+ 生成 val/test（每个 split 约 5-15 分钟）≈ **2.2-3.5 小时**。因此 sbatch 默认给 12 小时绰绰有余。
- Colab 计算单元（估算，社区报告的消耗率约 7-9 单元/小时，Google 不公布且在上调，以 `colabctl.py usage` 读到的实时值为准）：最终配方一个 run 约 **16-32 单元**；复用 warm-up 的学习率变体每个约 14-25 单元；整个 `scripts/colab/jobs/` 矩阵（9 个作业不含彩排）粗估 100-200 单元，300 单元够用但需要留出 30 单元的底线（§6.7）。
- 租来的 8 卡机器上的 DDP（§7；CARC 没有这种节点）：训练约 6-7 倍加速（通信与 padding 损耗），**约 25-40 分钟**；生成按卡分片再合并，约 1-3 分钟 / split。
- 矩阵共 9 个配置（§8，`scripts/carc/matrix.txt`）：CARC 上是 9 个单卡任务并行，墙钟约等于最慢一个任务（§5.4 的时限依据彩排实测，不依据本节）；总量约 9 x 一个配置的 GPU 小时，其中最终配方的单个配置约 2.2-3.5 小时（上面的估算），两阶段配置在 A100-40GB 上的实测是 3.16 小时。

### 1.3 磁盘（估算）

| 内容 | 大小 |
|---|---|
| 上传包 `genrec_cloud_bundle.tar.gz` | < 100 MB（本机实测见 pack_bundle 输出） |
| Hugging Face 缓存（Qwen2.5-1.5B） | 约 3 GB |
| 每个 run 的权重：不同的 6.2 GB（fp32）权重集共 5 套 = warm-up 1 套（`stage_emb_warmup/`）+ 最后阶段每个 epoch 1 套（`epoch_<stage>_<k>/`，4 个 epoch）；`stage_full_sft/`、`last/`、`epoch_<E>/`、`selected/` 在支持硬链接的文件系统上是已有目录的硬链接，不占新空间 | 约 31 GB（估算 5 x 6.2）；没有硬链接时 `stage_full_sft/` 与 `last/` 各多一套，约 43 GB |
| 候选文件 `outputs/candidates/<run>/{val,test}.parquet` | 每个约 20 MB |
| 9 个配置的矩阵 | 上界约 280-390 GB（估算：9 x 31 GB 到 9 x 43 GB；无 warm-up 的行少一套） |

> `stage_*` 目录只用于断点续跑。删除它们之后，如果再删 `metrics.json` 重跑训练会从头开始。**只要 `last/`、`epoch_<E>/` 或 `selected/` 还硬链接着同样的文件，删 `stage_*` 不释放任何空间**；释放空间要等所有指向同一批文件的目录都删掉（见 §5.8）。

### 1.4 费用（粗略，请以当时报价为准）

租卡平台 A100 的价格波动很大，常见量级是每 GPU 小时 1-2 美元：只跑最终配方约 5-10 美元，跑完整 9 配置矩阵约 30-90 美元（按每配置 2.2-3.5 小时估算，量级而已）。CARC 按分配额度（SU）计，Colab 按计算单元计。

## 2. 本机打包

```bash
# 需要：data/processed/{sequences,users,items}.parquet + stats.json, data/sid/{sid.npy,stats.json}, data/sft/*.parquet
scripts/cloud/pack_bundle.sh
# -> dist/genrec_cloud_bundle.tar.gz  (+ .sha256)，并打印大小与 SHA-256
```

缺文件时脚本会逐个列出缺失项和生成它的命令，并拒绝打包（例如 `sid.npy` 还没产出）。
压缩包内只有一个顶层目录 `genrec_cloud/`：`src/ configs/ scripts/ tests/ docs/ notebooks/ pyproject.toml requirements.txt requirements.lock` 和最小数据 `data/{processed,sid,sft}`。
**不含**图片、特征、原始数据和模型权重（基础模型在云端从 Hugging Face 下载）。

## 3. 选平台

| | USC CARC（Discovery，SLURM） | Google Colab（A100） | 租卡（SSH 机器） |
|---|---|---|---|
| 排队 | 要排队：本账户在优先级队尾（2026-11-26 快照，5-10 分钟的短作业：p100 数秒、l40s 约 5 分钟、a40 约 11 分钟、a100 / v100 49 分钟未启动） | 无队列，但 A100 有时分配不到（`colabctl up` 自动重试） | 一般立即可用 |
| 并行度 | 最好：作业数组一个任务一张卡，9 个配置同时跑（集群没有 8 卡节点，不做多卡 DDP，§5.0） | 单卡单会话 | 看租几张卡 |
| 会话限制 | 作业时限（`gpu` 分区最长 2 天），到点被杀；周五 13:00 至周日约 17:00（PST）的维护窗口全部停机 | 会话可能被回收（见 §6.6）；`colabctl` 全程由 agent 远程驱动，不需要开浏览器标签页 | 无（自己控制），用 tmux 防断连 |
| 显存 | 本配方要 bf16 且 >= 40 GB：a40 / l40s 48 GB，a100 40 或 80 GB（p100 / v100 不行） | 通常 40 GB，要用 batch 16 x 16 | 自选（建议 80 GB） |
| 断点续跑 | 重新提交同一条 `carcctl.py submit`（§5.5） | 重启后重新执行前几个单元，再执行训练单元 | 重新执行同一命令 |
| 费用 | SU 额度：每分钟 = CPU + 0.25 × 内存 GB + 8 每张 a40 / a100 / l40s，按申请的资源计费 | 计算单元（你有充足额度） | 按小时计费 |
| 适合 | **全部配置的扫描（§8 的 9 个单卡任务）** | 只跑最终配方的单次训练 | 想要立刻开跑、且 CARC 排队太久时 |

建议顺序：先在 Colab（或任何一张卡）上跑 smoke test 确认环境；正式训练首选 CARC 作业数组（一次拿到最终配方、学习率变体、消融和基线）；只想要主结果就用 Colab（§6，由 agent 通过官方 Colab CLI 接管）/ 租卡跑 `sft_warmup_full`。

## 4. 通用：环境要求（三个平台都一样）

代码硬性要求（来自本机验证过的环境，`requirements.lock`）：

- **Python >= 3.11**（transformers 5.24.1 的要求；CARC 的默认 `python3` 可能更旧，请用 `PYTHON_BIN` 指定或 conda/uv 装 3.11）。
- **transformers == 5.24.1**：代码用到 5.x 的 `cache=` 关键字和 `dtype=` 参数，降级会直接报错。`huggingface-hub` 2.x（命令是 `hf`，不是 `huggingface-cli`）、`accelerate 1.16.0`、`peft 0.22.0`。
- **torch 单独装**：本机用的是 `torch 2.15.0+cu132`，云端机器**没有**这个构建。`requirements.lock` 故意不锁 `torch / torchvision / triton / nvidia-* / cuda-*`，其余全部精确锁定。

选择 torch 构建：

```bash
nvidia-smi          # 看右上角 "CUDA Version: X.Y"：这是驱动支持的最高 CUDA 版本
```

安装与驱动匹配的构建（wheel 自带 CUDA runtime，不需要 `module load cuda`；要求 CUDA 版本号**不高于**驱动显示的版本；torch >= 2.6）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # 例子：按 nvidia-smi 和 pytorch.org/get-started 选 cuXYZ
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

驱动太旧装不上新构建时，选更低的 cuXYZ。Colab 已预装匹配的 torch，**不要**重装。
装完后一律跑一次 smoke test：`bash scripts/smoke_e2e.sh`（CPU，约 1-2 分钟，覆盖 数据 -> SFT 表 -> 两阶段训练 -> 诊断 -> 分片生成 -> 合并 -> 评测 -> summary -> 续跑检查）。

## 5. USC CARC（Discovery，SLURM）

> 方案：本机的 `scripts/carc/carcctl.py`（只用标准库）通过**用户已经打开的 SSH 连接**操作集群：打包上传、规划并提交作业、盯进度、取回结果。agent 与人用同一套命令。
> 驱动**从不认证**：连接由用户登录（VPN + 密码 + Duo）；没有连接时它只打印登录命令并以退出码 3 结束，什么都不发送。
> **关于数字**：本节的"限制表"是 2026-11-26 的**快照**（来自用户的 CARC 指南，在集群上实测），空闲 GPU、排队长度、剩余额度和预留每天都在变，现查用 `carcctl.py check`；时间、花费凡是写"估算"的都是推算，不是实测，彩排之后用实测值替换。

### 5.0 先读这几条

- **形状**：集群里没有 8 卡节点（每节点最多 2 张 p100 / v100 / a40 / a100，l40s 最多 3 张），所以 9 个配置 = **9 个单卡任务的作业数组**，每个任务 1 张 GPU（`scripts/carc/sweep.sbatch`，一行 `scripts/carc/matrix.txt` 一个任务）。不做多卡 DDP：9 个运行互相独立，并行已经在运行之间发生了。
- **显卡**：训练配方需要 bf16 和 40 GB 以上。默认请求是 `--gpu any40`：任何 40 GB 及以上的卡（`--gres=gpu:1 --constraint=a40|l40s|a100`），比只点一种型号排得短得多；`a40` / `l40s` / `a100` 仍可单独指定。`any40` 只计入每用户 36 张 GPU 的总数，**不**计入各型号的上限（a40 12、a100 12、l40s 6）；每节点最多 2 张；任务实际拿到哪张卡写在它的日志里。p100 / v100 只用于环境作业。
- **计费**（指南 §3，实测对账 12 / 16 / 96 个 SU 每分钟）：每分钟 SU = CPU 核数 + 0.25 × 内存 GB + GPU 权重（a40 / a100 / l40s 每张 8，v100 / p100 每张 4），按**申请**的资源计费，与使用率无关。**花费上限 = 每分钟 SU × 时限分钟数**；实际花费 = 每分钟 SU × 实际运行分钟数。
- **登录节点只做轻操作**（看文件、`squeue`、`rsync`、`sbatch`）。装环境、跑 Python 都在作业里（环境作业 `env.sbatch`）。
- **远程命令一律经登录 shell**（`bash -lc`）：否则 `module` 不存在，作业带着残缺的环境提交后以 `FAILED 1:0` 结束。驱动已经这样做。
- 代码、数据、checkpoint 在 `/scratch1/<NETID>/`，环境和日志在 `/home1/<NETID>/`；`/scratch1` 无备份。

限制表（**2026-11-26 快照**，单节点请求；`carcctl.py` 内置同一张表并据此拒绝不可能的请求）：

| GPU | 显存 | 每节点卡数 | 每节点最多 CPU / 内存 | 每用户上限 | 本账户排队（5-10 分钟的短作业，同日实测） |
|---|---|---|---|---|---|
| `p100` | 16 GB | 2 | 20 / 123 GB | 只受总数限制 | 数秒 |
| `v100` | 32 GB | 2 | 32 / 184 GB | 同上 | 49 分钟未启动 |
| `a40` | 48 GB | 2 | 32 / 248 GB | 12 | 约 11 分钟 |
| `a100` | 40 或 80 GB | 2 | 64 / 248 GB | 12（两种合计） | 49 分钟未启动 |
| `l40s` | 48 GB | 3（一台为 4） | 64 / 748 GB | 6 | 约 5 分钟 |

分区 `gpu`：时限最长 2 天；每用户 36 张 GPU、400 个 CPU、36 个运行作业、100 个已提交作业（数组的每个任务都算）。分区 `debug`：时限 1 小时，只有 p100 / a40，每用户 48 CPU、5 个作业。超出每用户上限的请求不会被拒绝而是一直排队，所以 `plan` 在本地拒绝它。**维护窗口**（官方说法）一般是周五 13:00 到周日约 17:00（PST），全部节点停机，时限与之重叠的作业在维护结束前不会启动：提交长作业前看 `check` 输出里的 `reservations`。

**2026-11-27 实测的排队情况**（以下是当天上午的测量，不要推广到别的日子）：

- `gpu` 分区有 1,335 个排队作业。本账户的 fair-share 因子是 0.059（4,000 个优先级点里占 238 点）；排队时间每小时加约 42 点（7 天共 7,000 点），分区 3,000 点。单卡、要 `a40|a100|l40s` 的作业当时以约 5,650 的优先级启动，我们的是 3,360，前面有约 440 个同样要 40 GB 以上卡的请求：一个 45 分钟、要任意 40 GB 以上卡的作业 01:43 提交，06:44 才启动：等了 5 小时 01 分钟，最后在 `gpu` 分区的一张 L40S 上启动，运行 3 分 45 秒。只按优先级差距推算是"约两天"，对这种短作业偏悲观；12 小时的作业要等多久当时还没有实测。
- 少数空闲的 a100 / l40s 卡所在节点只剩 2 GB 空闲内存，装不下 64 GB 的请求（当时的默认内存；现在 `rehearsal` / `sweep` 默认 32 GB，小规模测试的 MaxRSS 是 10.5 GB）。p100 和 v100 在我们的优先级下几分钟内就启动，但跑不了这个模型：全参数训练的权重、梯度和 AdamW 状态就占 24.7 GB，micro-batch 16 时峰值 33.6 GB；推理加载 bf16 权重。
- `debug` 分区只有一个 a40 节点，被优先级更高的用户的 55 分钟作业链占着；调度器给我们那个作业的预计开始时间先后是 11:40（04:57 读）、14:30（05:42 读）、14:10（06:17 读），而它实际 06:44 就在 `gpu` 分区启动了：`squeue --start` 的预计时间只能当参考。
- `scontrol update JobId=<id> Partition=debug,gpu` 可以把已排队的作业同时提供给两个分区，但会重置它的排队时间；被挂起或有依赖的作业不累积排队时间（`PriorityFlags` 为空），所以挂在依赖后面预先提交没有任何好处。
- 2026-11-27 对已排队的作业做 `scontrol update`：改 `TimeMin` 和 `MinMemoryNode` **保留**了作业的排队时间（优先级不变），而 04:47 的分区更改把它**重置**了。`MinMemoryNode` 的单位是 MB（`MinMemoryNode=32768`），`32G` 会被拒绝。`Nice=<正整数>` 同样保留排队时间，只把优先级降低相应点数（普通用户只能设正数），可以用来安排自己任务的先后：优先级相同的数组任务按编号先后启动，所以已有结果的复跑行设 `Nice=1`，还没有结果的行就会先拿到显卡（不要用 `scontrol hold`：被挂起的作业不累积排队时间）。
- 已经开始运行的作业不能再延长时限：2026-11-30 对运行中的 15149288 做 `scontrol update ... TimeLimit=01:30:00` 被拒（Access/permission denied），同样的改动在作业排队时是允许的。所以时限要在提交或排队时定好。
- 同一个任务在不同显卡上的速度差很多（2026-11-28 至 12-03 实测，完整参数训练阶段）：L40S 和 A100 约 110 样本/秒，A40 约 60 样本/秒。按 `any40` 提交时要按最慢的 A40 估时限：完整配方 4 轮在 A40 上要约 4.8 小时，3 小时的 `--time-min` 只够训完约 2 轮；被调度器按 time-min 启动的任务会在训练中途超时，靠轮次检查点续跑（续跑以轮为单位：从最后一个完整轮次重新训练整轮）。
- 结论：上面限制表里"本账户排队"一列（秒到分钟，2026-11-26 用 5-10 分钟的短作业测得）对繁忙日的 40 GB 以上卡**不成立**。短作业按数小时规划，12 小时的长作业按一天甚至更久规划（后者未实测），门槛允许时尽早提交，当天必须出结果的工作放到别处。看队列：`sprio -u $USER -l` ；`sshare -u $USER` ；`squeue -u $USER --start` ；`squeue -p gpu -t R -h -o "%Q %S %b %l %f" --sort=-S | head -40`。

### 5.1 一次性准备（本机，约 5 分钟）

1. **配置文件** `.carc/config.env`（已在 `.gitignore`；账户、用户名、主机、路径都只放这里，仓库里一律是占位符）。`KEY=VALUE`，不经 shell 读取，**不展开** `$VAR` / `~`（只有 `CARC_SOCKET` 的开头 `~` 会展开）：

```
CARC_HOST=<LOGIN_HOST>                   # 与用户登录时输入的主机名完全一致（连接按主机名区分）
CARC_USER=<NETID>
CARC_ACCOUNT=<ACCOUNT>                   # Slurm 账户
CARC_SOCKET=<本机仓库>/.carc/ctl.sock    # SSH 控制套接字，路径要短（unix socket 上限约 100 个字符）；也可以是用户自己的 ~/.ssh/config 创建的那个，见下
CARC_PROJECT_DIR=/scratch1/<NETID>/genrec_cloud
CARC_ENV=/home1/<NETID>/carc_work/envs/genrec-py311        # 可选：conda 前缀环境（默认值同此）
CARC_HF_HOME=/scratch1/<NETID>/huggingface                 # 可选：Hugging Face 缓存
```

2. **用户登录**（只有用户能做；agent 不发起认证）。`carcctl.py` 打印命令：

```bash
.venv/bin/python scripts/carc/carcctl.py login-help
# 连上 USC VPN，然后在你自己的终端运行它打印的命令，形如：
#   ssh -M -S <本机仓库>/.carc/ctl.sock -o ControlPersist=12h -o ServerAliveInterval=60 <NETID>@<LOGIN_HOST>
# 完成密码和 Duo 后，看到集群的提示符即可；窗口可以关，连接在最后一个会话结束后还保留 12 小时（VPN 断开即失效）。
.venv/bin/python scripts/carc/carcctl.py check      # 连接、主机名、myaccount、myquota、squeue、空闲 GPU、预留（一个 JSON）
```

   套接字也可以是用户自己的 `~/.ssh/config` 创建的那个（`ControlMaster auto` + `ControlPath`）：这时 `CARC_SOCKET` 填 `ssh -G <LOGIN_HOST> | awk '$1=="controlpath"{print $2}'` 打印的路径，用户用普通的 `ssh <LOGIN_HOST>` 登录即可；`login-help` 打印的显式 `-M -S` 形式仍是备选。

3. **驱动的安全约定**（全部由 `tests/carc/` 用假的 `ssh` / `rsync` 验证）：每个远程动作先 `ssh -S <套接字> -O check`，没有活的主连接就退出 3（`pull` 在每次 rsync 之前、`submit` 在 `sbatch` 之前、`cancel` 在 `scancel` 之前都会再检查一次，连接没了同样退出 3）；每条 `submit` 记录都带 `preflight: passed|skipped`；每次 ssh 都带 `-S`、`-o BatchMode=yes`、`-o ControlMaster=no`，stdin 关闭并有超时，所以它永远不会弹出口令提示；远程命令是 `bash -lc <整条命令的单个引用参数>`，不拼本地 shell 字符串；rsync 只用 `-rlt`（不用 `-a`、`-p`、`-o`、`-g`，不用 `--delete`；上传另加 `--checksum`，原因见 `push`），取回时排除全部权重。

### 5.2 命令

所有命令：`.venv/bin/python scripts/carc/carcctl.py <命令>`（下文简写为 `carcctl`；在仓库根目录里可以先 `alias carcctl='.venv/bin/python scripts/carc/carcctl.py'`）。退出码：0 成功，1 失败或拒绝，2 用法错误，3 没有活的连接。

| 命令 | 作用 | 花 SU？ |
|---|---|---|
| `login-help` | 打印用户要运行的登录命令 | 否 |
| `check` | 连接、`myaccount`、`myquota`、`squeue --me`、空闲 GPU、预留，一个 JSON | 否 |
| `sh -- '<命令>'` | 在登录 shell 里运行一条远程命令，原样打印输出和退出码。一个参数 = 一整条 shell 命令；多个参数 = 一条命令的各个词。含 `sbatch` / `srun` / `salloc` / `scancel` 的命令被拒绝（走 `submit` / `cancel`） | 否 |
| `push [--dry-run]` | 先确认连接，再用 `scripts/cloud/pack_bundle.sh` 在本机打包、解压到 `.carc/stage/genrec_cloud/`，`rsync -rlt --checksum` 到 `CARC_PROJECT_DIR`，并建好 `slurm_logs/`。`--checksum` 是必须的：打包给每个文件固定同一个修改时间（为了归档可复现），按"大小 + 修改时间"比较会把内容变了而大小没变的文件（比如把 `16` 改成 `32`）永远跳过 | 否 |
| `plan <env、rehearsal 或 sweep> [选项]` | **只在本地计算**并打印一个 JSON：完整的提交命令、账户、分区、GPU 型号与数量、CPU、内存、时限、任务数、每分钟 SU（每任务 / 全部同时运行）、**花费上限**、每个任务将评测的 split、警告。拒绝集群跑不了的请求 | 否 |
| `submit <同 plan> --approved-by '<文字>'` | 算出同一个 plan，核对集群上的状态（sbatch 脚本和矩阵与本机逐字节相同；开着选择（`--select epochs`，默认）时流水线代码 `common.sh`、`run_pipeline.sh`、`pipeline_tools.py`、`train.py` 也要相同，否则旧版 `run_pipeline.sh` 会忽略选择、在选择之前就对最后一个 epoch 评测 test；环境标记 `genrec_env.ok` 存在；没有同名任务仍在排队或运行在同一个下标上），提交，解析 `Submitted batch job <id>`，把 plan + 作业号 + 批准文字 + 时间追加到 `.carc/submissions.jsonl`。没有 `--approved-by` 就拒绝；`sbatch` 没打印作业号就报错且**不记录** | **是** |
| `status [--json]` | `squeue --me`、已记录作业的 `sacct`（含按 `billing` × 时长估算的已花 SU）、每个 run 目录的 `progress.json`（状态 / stage / epoch / step / samples 每秒）、`logs/current_step`、已有哪几个 epoch 的验证与 `selection.json`、是否已有 test | 否 |
| `logs <作业号[_任务]> [-n N]` | 该作业日志的最后 N 行 | 否 |
| `pull [--with-candidates]` | 把结果取回 `outputs/carc/{sft,candidates,slurm_logs}/`：run 目录里除权重（`ckpt_*`、`epoch_*`、`stage_*`、`last`、`selected`、`*.safetensors`、`optimizer.pt`，以及写到一半的 `*.tmp` 目录）外的全部文件；候选目录只有指标，`--with-candidates` 才带 parquet | 否 |
| `cancel <作业号[_任务]>` | `scancel`，只对 `submit` 记录过的作业 | 否 |

`plan` / `submit` 的选项：`--gpu any40|a40|a100|l40s|…`（`rehearsal` 和 `sweep` 默认 `any40`，环境作业默认 p100）、`--time HH:MM:SS` 或 `D-HH:MM:SS`（只接受这两种；`90`、`12:00` 这类 Slurm 也认的写法被拒绝，因为 `12:00` 在 Slurm 里是 12 分钟而不是 12 小时）、`--array 0-8`（支持列表、区间、步长和 `%上限`，如 `0-8%3`、`3,5`）、`--splits-override val`（只评测 val，`EVAL_SPLITS_OVERRIDE`）、`--select epochs|none`（`SELECT_CHECKPOINT`，默认 `epochs`）、`--per-device-batch`（默认 16，累积步数由有效 batch 推出）、`--infer-batch`（默认 48）、`--cpus` / `--mem-gb`（`rehearsal` 和 `sweep` 默认 32 GB）、`--time-min HH:MM:SS` 或 `D-HH:MM:SS`（格式同 `--time`，不得大于 `--time`；以单个参数 `--time-min=<值>` 传给 sbatch：调度器可以给任务任何介于 `--time-min` 和 `--time` 之间的时限，所以能回填进更小的空档；任务可能因此以 `TIMEOUT` 结束，花费上限仍按 `--time` 算。`sweep` 默认 `03:00:00`，`--time-min none` 关闭；`env` 和 `rehearsal` 默认不加；`plan` 的 JSON 有 `time_min` 字段，用了就有警告）、`--partition gpu|debug|debug,gpu`（`debug,gpu` 把时限不超过一小时的作业同时提供给两个分区，更长的时限被拒绝；`debug` 只有一个 a40 节点、2 张卡）。

三种作业的形状（`plan` 的默认值；SU 数由公式算出）：

| 种类 | 脚本 | 分区 / GPU | CPU / 内存 | 默认时限 | 每分钟 SU | 花费上限 |
|---|---|---|---|---|---|---|
| `env` | `env.sbatch` | `debug` / 1 × p100 | 4 / 16 GB | 00:50:00 | 12 | 600 |
| `rehearsal` | `sweep.sbatch`（`MATRIX=matrix_rehearsal.txt`，`--array=0`，`INFER_MAX_SAMPLES=64`、`DIAG_SAMPLES=64`；45 分钟的时限可以加 `--partition debug,gpu`） | `gpu` / 1 × any40 | 8 / 32 GB | 00:45:00 | 24 | 1,080 |
| `sweep`（9 个任务） | `sweep.sbatch` | `gpu` / 1 × any40 | 8 / 32 GB | 12:00:00（**占位**，见 §5.4），`--time-min 03:00:00` | 24 每任务，216 全部同时运行 | 每任务 17,280，合计 155,520（按 `--time` 算；`--time-min` 不降低上限） |

### 5.3 确认协议与用户的豁免

- CARC 指南要求：**每一次**会新建作业的 `sbatch` 之前，把完整命令、账户、分区、GPU 型号 × 数量、CPU、内存、时限和花费上限给用户看，等确认；用户对 agent 在账户上的一切行为负责。`rsync` 和只读查询不新增花费，不需要确认。
- 驱动把这一步做成机器可检查的：`plan` 打印上面的全部内容；`submit` 没有 `--approved-by` 就不执行，并把"批准文字"和 plan 一起记入 `.carc/submissions.jsonl`。你自己运行时，读完 `plan` 的 JSON 再在 `--approved-by` 里写下"谁、哪天、同意什么"。
- **2026-11-27 用户的豁免**（原话："carc 你连通了直接 run，环境测试配通后直接 submit job，预算不用管，充足的很"）**只覆盖这次 sweep**：环境作业、彩排、矩阵任务（一遍，见下）以及它们的重跑。agent 仍然先 `plan`、记录上限和批准依据、并向用户汇报每一次提交；**这个豁免之外的任何提交（别的实验、别的配置、更大的规模）都要用户逐条确认。**
- **2026-11-27 用户对每一次提交定下的规则**（原话："先colab尝试通过，然后carc 小规模测试环境通过，然后全量跑，不用我批准"）：先在 Colab 上试跑通过，再在 CARC 上做小规模测试，然后全量跑；每次 `sbatch` 不再逐条等批准，修好脚本之后的重新提交也包括在内。agent 仍然先 `plan`、记录上限、并向用户汇报每一次提交。
- 需要用户本人做或确认的事：登录（VPN + Duo）；豁免范围之外的提交；在 `/project2` 下建目录或写入（本流程不用）；删除任何权重（§5.8）；修改 `~/.bashrc`、`~/.ssh/` 等（本流程不需要，也不做）。

### 5.4 完整流程（每条命令都是原样可复制的）

0. **同步代码**（`push` 只加和改文件，不删；rsync 先写临时文件再改名，所以已经在跑的 bash 脚本不受影响，而之后新启动的 Python 步骤会读到新代码。由此得出：新的流水线代码要等它自己的门槛（Colab 试跑、CARC 小规模测试）都通过之后才 `push`，或者先放进另一个项目目录）：

```bash
carcctl push --dry-run          # 先看会传什么
carcctl push
```

1. **环境作业**（`debug` 分区 1 × p100，装 Python 3.11 的 conda 前缀环境、torch 2.14.1+cu126、`requirements.lock`、项目本身，检查版本和 GPU，下载 Qwen2.5-1.5B，离线加载一遍，最后写成功标记 `genrec_env.ok`；幂等）：

```bash
carcctl plan env
carcctl submit env --approved-by '2026-11-27 用户豁免：环境作业'
carcctl status                  # 每 >= 60 秒看一次；logs <作业号> 里出现 "ENV OK" 才算成功
```

2. **彩排**（1 个任务：两阶段配方，4,096 条训练样本，warm-up 1 epoch + 全参数 2 epoch 且每个 epoch 都存，评测 64 个用户；证明环境、GPU、显存余量、整条链路和选择逻辑能跑，并**测出吞吐**；**绝不是结果**）：

```bash
carcctl plan rehearsal
carcctl submit rehearsal --approved-by '2026-11-27 用户豁免：彩排'
carcctl logs <作业号>_0 -n 80
carcctl pull                    # 然后读 outputs/carc/sft/rehearsal/{progress.json,logs/timings.tsv,train_log.jsonl}
```

   **sweep 的时限从彩排的实测吞吐定**：训练时间 ≈（warm-up epoch 数 × 训练样本数 ÷ 彩排测得的 warm-up samples/s）+（全参数 epoch 数 × 259,983 ÷ 测得的 samples/s）+ 每个 epoch 的保存时间 + 整集验证遍数 × 50,985 ÷ 测得的 users/s，再留余量（比如 25%，经验值，不是实测）。在彩排之前只有估算：A100-40GB 上一个两阶段配置训练实测 3.16 小时；按 A40 的速度比 0.45-0.60（**假设**，没有 A40 的实测）和 6 次整集生成，一个配置约 6.6-8.8 小时（**估算**），所以 `12:00:00` 只是占位，不是依据。

3. **全量：一个作业做完所有事**（`plan sweep` 的默认值：`--array 0-8`、`12:00:00`（**占位**，见上）、`--time-min 03:00:00`（调度器可以给任务 3 到 12 小时之间的任何时限；任务可能以 `TIMEOUT` 结束，见 §5.5）、`--select epochs`、8 个 CPU、32 GB、`any40`。每个任务保存最后阶段每个 epoch 的权重，训练，逐个 epoch 做整集验证，写 `selection.json`，**之后**才对 `last/` 和 `selected/` 评测 test；矩阵里 splits 列为 `val` 的行在选择之后就停，永远不碰 test；`submit` 会拒绝集群上缺少选择代码的流水线和仍在运行的同下标任务）：

```bash
carcctl plan   sweep                      # 看 rows[].evaluates_test：哪几个任务会评测 test
carcctl submit sweep --approved-by '2026-11-27 用户规则：先 Colab、再 CARC 小规模测试、然后全量，每次提交不逐条批准'
```

   **变体：两步**（只用于集群上仍是没有选择逻辑的旧流水线代码时；新代码已经在集群上就用上面的一步）。第一步 `--splits-override val`：不论哪个版本的代码都不会产生 test；第 6 行（LoRA）需要新的训练器，所以用 `--array 0-5,7-8` 把它排除。之后同样的下标再提交一次，不带 override（此时必须已经 `push` 了新代码，且第一步的任务都已结束）：

```bash
carcctl plan   sweep --splits-override val --select none --array 0-5,7-8 --time <T1>
carcctl submit sweep --splits-override val --select none --array 0-5,7-8 --time <T1> --approved-by '2026-11-27 用户规则：全量，第一步'
carcctl plan   sweep --array 0-5,7-8 --time <T2>
carcctl submit sweep --array 0-5,7-8 --time <T2> --approved-by '2026-11-27 用户规则：全量，第二步'
```

4. **（已并入第 3 步）**

5. **盯着**（轮询间隔 >= 60 秒；测试结束后确认没有遗留作业）：

```bash
carcctl status
carcctl logs <作业号>_<任务下标> -n 60
carcctl sh -- 'squeue --me'
```

6. **取回并看表**：

```bash
carcctl pull                                              # 结果，不含权重
.venv/bin/python scripts/cloud/sweep_report.py --root outputs/carc   # 每个 run 的状态、每个 epoch 的验证 HR@50、被选中的 epoch、选中与固定配方的 val / test
```

### 5.5 被打断之后（时限、节点故障、维护窗口）

- 任务是**可续跑的**：重新提交**同一条命令**（只补失败的下标用 `--array 3,5`）。前提是旧任务已经结束：同一个下标的两个任务会同时写同一个 run 目录，所以 `submit` 在 `squeue` 里看到同名任务（`genrec-sweep`，含排队中的 `<作业号>_[..]`）占着要提交的下标时拒绝；等它结束，或先 `cancel`。已完成的步骤会被跳过；训练从最近的 `ckpt_<stage>/`（每个 epoch 末保存，含优化器状态）续跑，最多损失一个 epoch；某个 epoch 的验证只要 `epochs/<k>/val.metrics.json` 在就不重算。
- `status` 的 `sacct` 部分显示 `TIMEOUT` / `NODE_FAIL` / `FAILED`；`logs` 看原因。时限不够就加大 `--time` 重新提交（先 `plan` 看新的上限）。
- **用了 `--time-min` 的 `TIMEOUT`**：调度器可能给任务比 `--time` 短的时限（最短 `--time-min`），到点任务以 `TIMEOUT` 结束，这是预期情况而不是故障。重新提交同一个下标即可从最近的 epoch checkpoint 续跑（最多损失一个 epoch）。`status` 对每个记录过的 sweep / rehearsal 提交列出最终状态为 `TIMEOUT` / `FAILED` / `OUT_OF_MEMORY` / `NODE_FAIL` / `PREEMPTED` / `CANCELLED` 的任务下标，并打印**一条**建议命令：沿用该次提交记录的全部选项、只把 `--array` 换成这些下标（旧任务已被后来的提交重跑的下标不再列出）。`status` 自己从不提交；确认后把 `--approved-by` 的占位文字换成真实的批准依据再运行。
- 维护窗口（周五 13:00 至周日约 17:00，PST）：运行中的作业会被杀，窗口前提交的长作业要等窗口结束才启动；窗口结束后重新提交同一命令。
- 排队原因（`status` 的 `reason`）：`Priority` 正常，本账户排在队尾，等；`Resources` 轮到了在等资源；`QOSMaxGRESPerUser` 超过每用户 GPU 上限，用 `%N` 限流；`AssocGrpBillingMinutes` 账户额度不足，**整个项目**的作业突然全部被拒或排队时多半是额度按财年到期（6 月 30 日），请用户去问 PI；`ReqNodeNotAvail` 节点被预留或故障。`squeue --me --start` 的预计开始时间不可信。

### 5.6 排障

| 现象 | 处理 |
|---|---|
| 退出码 3，打印了登录命令 | 连接没了（用户没登录、12 小时到期或 VPN 断开）：用户重新登录，再 `check`。作业不受连接影响，继续在集群上跑 |
| `submit` 拒绝：`... differs from this checkout` | 集群上的脚本或矩阵不是本机这份：先 `push` |
| `submit` 拒绝：`no genrec_env.ok marker` | 环境作业还没成功：先 §5.4 第 1 步 |
| `submit` 拒绝：`... still queued or running` | 同一下标的任务还没结束，再提交会让两个任务写同一个 run 目录：等它结束、`cancel`，或 `--array` 只写已结束的下标 |
| `submit` 拒绝：`squeue --me failed` / `the queue could not be read` | 集群没答出队列：`sh -- 'squeue --me'` 自己看一眼；确认没问题才加 `--skip-preflight`（它同时跳过脚本、环境和重复任务三项检查） |
| `submit` 报连接断开或超时，且"Nothing was recorded" | sbatch 可能已经执行：先 `sh -- 'squeue --me'` 看有没有新作业，再决定是否重提；有的话用 `sh -- 'sacct ...'` 取作业号，**没有记录的作业不能被 `cancel`**，要自己 `scancel` |
| 作业瞬间 `FAILED 1:0`，日志里 `module: command not found` | 提交时不是登录 shell；用 `carcctl submit`（它总是 `bash -lc`），不要手敲不带 `-l` 的 ssh |
| `CUDA out of memory`（训练） | `--per-device-batch 8`（累积步数自动翻倍，有效 batch 不变）；仍不够再改配置里的 `model.gradient_checkpointing=true` |
| `CUDA out of memory`（生成） | `--infer-batch 24` |
| 日志文件不存在 | 提交目录里没有 `slurm_logs/`（`push` 和 `submit` 都会建）；或作业还在排队 |
| 磁盘 | `sh -- 'myquota'`；权重很大，见 §5.8 |

### 5.7 花了多少

`status` 里的"已花 SU"是 `billing` × 已运行分钟数的**估算**；精确值用 `carcctl sh -- 'sacct -X -j <作业号> -o jobid,state,elapsed,alloctres%70'`。`myaccount` 里的 `Usage` 是按 7 天半衰期衰减的计数，不是累计消耗。每次提交的 plan（含花费上限）都在 `.carc/submissions.jsonl`，汇报时逐条引用。整个矩阵的粗估（**估算**，按上面的 A40 速度比假设）约 8.6-11.4 万 SU（每个任务 1,440 SU 每小时 × 6.6-8.8 小时 × 9 个任务，部分配置更短）；彩排之后用实测吞吐重算。

### 5.8 磁盘与权重

- 每个全模型目录实测约 6.19 GB（fp32）。保留每个 epoch 的权重：两阶段 run 约 43 GB（warm-up 6.2 + 4 个 epoch 24.8 + `stage_*` 6.2 + `last` 6.2，**估算**，由实测的单目录大小相加；若 `last/`、`selected/` 用硬链接则更少），9 个 run 合计上界约 280-390 GB（估算 9 x 31 到 9 x 43 GB；取决于 `last/`、`selected/` 和最后一个 epoch 是否用硬链接，见 §1.3）；`/scratch1` 的配额是 9.77 TiB（快照），但它**无备份**，文件系统超过 80% 时会被清理。
- 每个 run 跑完（`summary.json`、`selection.json`、`selected/` 都在，结果已 `pull`）之后，`epoch_*` 才可以删；`selected/` 里是被选中权重（硬链接，删 `epoch_*` 不影响）。删之前先列出**确切路径**给用户确认，只删本次自己创建的 run 目录：

```bash
carcctl sh -- 'cd /scratch1/<NETID>/genrec_cloud && du -sh outputs/sft/*/epoch_* | head -50'
```

  `stage_*` 和 `last/`、`epoch_<E>/`、`selected/` 在支持硬链接的文件系统上指向同一批文件：删掉其中一个不释放空间，要全部删掉才释放。

  权重从不 `pull`；要在本机推理 / 服务才需要 `INCLUDE_MODEL`（见 §9），那时用 `rsync -rlt` 单独取。

### 5.9 一次到位的环境变量（`scripts/carc/sweep.sbatch` 接受的，驱动通过 `--export=ALL,...` 传入）

| 变量 | 默认 | 含义 |
|---|---|---|
| `MATRIX` | `scripts/carc/matrix.txt` | 矩阵文件（彩排用 `matrix_rehearsal.txt`） |
| `EVAL_SPLITS_OVERRIDE` | 未设 | 设为 `val` 则忽略行里的 split，只评测 val |
| `SELECT_CHECKPOINT` | `epochs` | `epochs` 或 `none`（与旧流水线相同） |
| `PER_DEVICE_BATCH` | 16 | 每卡 micro-batch（Colab 的取值）；累积步数 = 有效 batch ÷ 它，必须整除 |
| `INFER_BATCH` | 48 | 束搜索每批用户数 |
| `INFER_MAX_SAMPLES`、`DIAG_SAMPLES` | 未设 | **仅彩排**：截断评测和诊断，这样的 run 永远不是结果 |
| `GENREC_ENV`、`HF_HOME` | 取自 `CARC_ENV`、`CARC_HF_HOME` | 环境前缀和 Hugging Face 缓存；计算节点离线（`HF_HUB_OFFLINE=1`），缓存由环境作业填好 |

## 6. Google Colab（官方 Colab CLI 接管；notebook 为手动备选）

> 方案：本机的 `scripts/colab/colabctl.py`（只用标准库）通过 Google 官方 `colab` 命令行申请 GPU 运行时、上传压缩包、建环境、排队跑作业、盯进度、取回结果、**释放运行时**。agent 与人用同一套命令。
> 选择官方 CLI 而不是 Colab MCP / 第三方隧道的理由与风险记录在 `.trellis/tasks/11-26-c11-colab-remote/design.md` §1。
> **关于数字**：本节的单元消耗、时间都是估算或社区报告值，Google 不公布消耗率；以 `colabctl.py usage` 读到的实时值为准。

### 6.1 一次性准备（本机 / WSL，约 10 分钟）

```bash
# 1. 官方 CLI（需要 Python >= 3.12，由 uv 单独提供；钉死 0.8.0：1.0 会更换认证方式，旧 API 预告将下线）
uv tool install --python 3.12 google-colab-cli==0.8.0 --with keyrings.alt   # 无系统 keyring 的 WSL 需要 keyrings.alt
colab version                                                              # Version: 0.8.0

# 2. 专用 ssh 密钥（Colab 只接受 ed25519 / ecdsa，RSA 会被拒绝）
ssh-keygen -t ed25519 -f ~/.ssh/colab_genrec_ed25519 -N ""

# 3. 登录：在一个交互式终端里运行（不是 agent）。打开打印出的网址，登录有 Pro 的账号，把授权码粘贴回来
colab sessions          # 看到 "No active sessions" 或会话列表即成功；令牌由 keyring 保存，不进仓库
#    注意：`colab auth` 不是登录命令（它是把 GCP 凭据注入 VM）

# 4. 本机打包并做体检（不会申请任何运行时）
scripts/cloud/pack_bundle.sh
python3 scripts/colab/colabctl.py preflight     # CLI 版本、是否登录、ssh 密钥、压缩包校验和、余额
```

`preflight` 的退出码：0 全部通过；3 需要你操作（未登录）；1 其它失败。输出是一行 JSON。

### 6.2 完整流程（每条命令都会自己结束，退出码 0 成功 / 1 失败 / 2 用法错误 / 3 需要人处理）

```bash
P="python3 scripts/colab/colabctl.py"          # 可通过 COLAB_SESSION / COLAB_SSH_KEY / COLAB_BIN 覆盖默认值

$P up --gpu A100                                # 申请 A100（40 GB）；--high-mem 为 80 GB 高内存；失败会按 60 s 线性退避重试 6 次
                                                # 账号上已有无名分配（`colab sessions` 里的 [?]）时拒绝申请（退出码 3）；确认是自己的 notebook 才加 --allow-unnamed
$P push                                         # 上传压缩包（走 Jupyter contents API，约几十 MB）并在 VM 上解压
$P setup                                        # venv（复用镜像的 CUDA torch）+ requirements.lock + 基础模型下载；写 setup.ok
$P smoke                                        # 可选：VM 上跑 scripts/smoke_e2e.sh（CPU，约几分钟）

$P enqueue scripts/colab/jobs/10_warmup_full.job          # 作业文件在本机校验后上传；可一次传多个
$P start --per-device-batch 16 --grace 5400 --unpulled-grace 3600   # 启动 kernel 监督单元；A100-40GB 用 16（有效 batch 256 -> 累积 16）；两个宽限期见 §6.2.1
                                                # 同时在本机后台启动 `autopull`（结果一出现就自动取回；--no-autopull 可关闭）
$P wait --max-seconds 3000 --poll 60 --min-sps 0 --balance-floor 30
                                                # 阻塞到"需要你关注"，输出一行 `EXIT <原因> | key=value ...`（见下文）
                                                # --min-sps 0 表示不检查吞吐；--poll 不要小于约 20 秒（快照周期，见 §6.2.1）

$P status                                       # 一屏摘要：作业、步骤、stage/epoch/step、loss、samples/s、ETA、显存、余额、消耗率
$P status --json                                # 同样内容的 JSON
$P logs -n 40                                   # queue.log 与当前步骤日志的尾部
$P pull                                         # 取回每个作业的小结果包（summary/metrics/日志/候选 parquet，不含权重）；不需要 SSH
$P down                                         # 释放运行时，并核对 `Active assignments`
```

要点：
- **作业队列在 VM 上自己运行**（`scripts/colab/vm_queue.sh`），本机断开（笔记本合盖、会话关闭）不会中断训练；`status` / `pull` 随时重新连上。
- 每个作业完成后结果必须到本机（`down` 会拒绝丢弃未取回的结果，除非 `--force`）。**不要靠操作者记得去 `pull`**：`start` 默认在本机起一个后台 `autopull`（见下文），结果出现后自动取回（估算：快照周期约 20 秒 + `autopull` 轮询间隔 30 秒 + 下载时间，通常一分钟左右；非实测）。
- 运行中追加作业：再 `enqueue` 即可，队列会接着执行（若 `autopull` 在此之前已因队列排空而结束，新作业的结果**不会**自动取回：`enqueue` 之后运行一次 `$P attach`，它在 `autopull` 没在运行时重新启动它；`status` 显示 `autopull not running`、`wait` 行里 `unpulled=N` 即是这种情况）；`stop-queue` 写入 STOP 哨兵，终止当前作业及其整个进程组（该作业未完成，下次重新开始，`run_pipeline.sh` 会按 stage 续跑）。**STOP 之后 VM 不再有人监督，也不会自动释放**，必须自己 `pull` 并 `down`；`hold` / `unhold` 暂停 / 恢复"空闲自动释放"。
- 一个作业失败后队列停止（`start --on-fail continue` 可改为继续）。查看原因 `logs`，修复后在 VM 上删除对应的 `.failed` 标记即可重试：`$P ssh -- rm /content/genrec_ctl/queue/<job>.failed`。失败时仍有待办作业的队列不算"排空"，`autopull` 会继续运行；它若已经结束（例如笔记本重启过），用 `$P attach` 重新启动它。
- 队列在运行时 `push` 会被拒绝（覆盖正在使用的脚本会破坏作业）；先 `stop-queue` 或等它结束。
- 大文件（checkpoint）：`$P pull-ckpt <RUN> [--with-optimizer]`（VM 上硬链接快照后用 rsync 经 `colab ssh --proxy-mode` 传到 `outputs/colab_ckpt/<RUN>/`，默认不含 12 GB 的 `optimizer.pt`）；`$P pull-ckpt <RUN> --selected` 只取 `<run>/selected/`（硬链接快照 + rsync），落在 `outputs/colab_ckpt/<RUN>/selected/`，该目录不存在时报明确错误；反向 `$P push-ckpt <RUN>`。
- `setup` 是幂等的（已存在的环境会复用；成功标记 `setup.ok` 在最后一步才写）：SSH 在安装途中断开就原样再运行一遍。
- 任意一条远程命令：`$P ssh -- nvidia-smi`。

#### 6.2.1 结果取回与等待：`autopull`、`pull`、`wait`（2026-11-26 首次真实运行后新增）

事故：最终配方作业 20:57 结束，操作者没有布置"作业结束"的等待，VM 内看门狗按设计在 15 分钟空闲后释放了 A100，而结果包（候选、test 指标、诊断、汇总）还在 VM 上。权重当时已取回，所以能在本地重算，但花了约 4 小时本地 GPU 时间。同一次运行还测得：每台运行时只有 1 条 SSH 连接，checkpoint 的 rsync 会占住它，而旧的 `pull` 要靠 SSH 列结果。对策：

- **`pull` 不依赖 SSH**：结果名和 sha256 来自状态快照（`status.json`，监督单元每约 20 秒写一次；SSH 可用时读实时状态），归档经 `colab download`（contents API）下载，校验 sha256 后才解压（不一致则什么都不解压、视为失败），`PULLED_<RUN>`（内容为该 sha256）经 `colab upload` 写回 VM。标记写回失败只报告（`marked_on_vm: false`），下次 `pull` / `autopull` 会补写。旧版 VM 上的状态没有校验和时才退回 SSH 的 `sha256sum` 列表。
- **`autopull [--interval 30] [--max-seconds 86400]`**：本机后台循环，只走快照与 contents API，从不碰 SSH（`start` 以 `COLABCTL_STATUS_VIA=snapshot` 启动它）；每个新结果归档出现就取回、标记。结束条件：连续两次**更新过的**快照（快照自带的 `now` 前进了）都显示队列没在运行、没有运行 / 待办作业，且全部结果都已取回并标记 -> `{"autopull":"done"}` 退出 0。失败后仍有待办作业时，队列虽被挡住但监督单元还在，删掉 `.failed` 标记重试的作业需要它，所以不算排空，循环继续（直到 VM 被释放或超时）。STOP 之后监督单元已经结束（见上文：不会自动释放），`status.json` 停在最后一份、不再更新，而"排空"要求两份更新过的快照，所以循环也不会宣布完成，而是等到 `down` 终止它或超时；STOP 之后再 `start` 会起一个新的监督单元，快照恢复更新，`autopull` 随之继续。没有校验和的归档（打包失败）、标记写回失败都算"还没取回"：循环不会宣布完成，并记一行错误。瞬时失败只记一行错误并重试；反复失败的归档按指数退避（间隔翻倍，最长 10 分钟）重试，不会每 30 秒重新下载；快照两分钟没有更新时记一行（监督单元可能已挂）。VM 丢失 -> `{"autopull":"lost"}` 退出 1（下载失败的文字因 CLI 版本而异，所以连续 3 次读不到快照后用 `colab sessions` 确认会话已不在列表）；超时 -> `{"autopull":"timeout"}` 退出 1；连续 20 次意外错误 -> `{"autopull":"error"}` 退出 1。连续 5 次轮询都是登录失败（状态下载和 `colab sessions` 都回 "To authorize colab-cli"）-> 最后一行 `{"autopull":"auth","instruction":...}` 退出 3（需要人：在交互终端运行一次 `colab sessions` 登录，再 `$P attach`），不会一直记错误到 24 小时超时。`start` 把 pid 与进程启动时刻记入 `.colab/state.json`（`autopull_pid`、`autopull_start`），日志在 `.colab/autopull_<时间戳>.log`；`status` 显示 `autopull alive / not running`（会核对命令行与启动时刻，复用的 pid 不算）；`down` 释放后会终止它（同样核对，不会误杀别的进程）；`attach` 在它没在运行时重新启动它。手动运行 `$P autopull` 亦可。
- **看门狗不会在还有未取回结果时按普通宽限期释放**：存在没有匹配 `PULLED_<RUN>`（内容等于归档 sha256）的结果归档时，空闲宽限期为 `max(--grace, --unpulled-grace)`（`--unpulled-grace` 默认 3600，经 `GENREC_UNPULLED_GRACE_S` 传给 VM），从空闲开始时刻算起。默认 `--grace 5400` 已经大于 3600，此时这条保护不改变任何东西（普通宽限期本来就更长）；只有 `--grace` 小于 3600（例如 T4 彩排的 600）时才会被延长，额外空闲代价 `max(0, 3600 - --grace)` 秒（A100 最多约 8 单元，估算）。`start` 打印的 JSON 给出生效值：`idle_grace_s`、`unpulled_grace_s` 和 `effective_grace_with_unpulled_s`（= 二者较大者，即有未取回结果时的宽限期；它等于 `idle_grace_s` 就说明这条保护没有额外作用）。输出和 `status.json`（`supervisor` 字段）都会说明适用的宽限期；`status` 里的 "unpulled results" 一行来自结果列表（SSH 实时状态也有），宽限期与倒计时只在读快照时才有（SSH 忙，或 `COLABCTL_STATUS_VIA=snapshot`）。标记一出现立即回到普通宽限期；作业运行期间仍然永不释放；只释放一次。没有校验和的归档（打包失败）：`vm_queue.sh` 会让该作业失败并删除残缺归档，所以不会留下谁也取不走的文件。
- **`wait`**：只走快照通道（加 `colab usage`），阻塞到下列任一情况并输出**一行** `EXIT <原因> | detail=... key=value ...`（key 含 `done_jobs`、`failed_jobs`、`mem_gb`、`usage_fail` 等）。按检查顺序：`job_failed`、`job_done`、`queue_not_alive`（连续两次轮询队列都没在运行；第一份快照可能早于队列启动，所以要两次；`--poll` 小于约 20 秒时两次可能读到同一份快照，所以别设得更小）、`balance_floor`（余额低于 `--balance-floor`，默认 30；若布置 `wait` 时余额已经低于底线，它会立即返回，需要先调低底线）、`assignments_changed`（账号上的分配数与第一次观察不同，说明有别的运行时出现 / 消失）、`slow`（训练中 samples/s 连续两次低于 `--min-sps`；0 表示不检查）、`changed`（流水线步骤、stage 或 epoch 与第一次观察不同）、`vm_lost`、`vm_unreachable`、`timeout`。`vm_unreachable`：连续 3 次没有可用快照（下载失败，或运行中队列的快照两分钟没有更新，说明 VM 里的监督单元可能已挂）；连续失败时用 `colab sessions` 核对，会话已不在列表则是 `vm_lost`。只有 `vm_lost` / `vm_unreachable` 退出码为 1，其余为 0。`colab usage` 连续读不到时 `usage_fail` 会递增，超时退出的行里会写明余额底线检查已失效。作业标记被删除重试（计数下降）不会被当作新的失败 / 完成。
- **规则：先布置下一个 `wait`，再做别的任何事。** 每次 `wait` 返回后，处理完它报告的事件的**第一件事**就是重新布置下一个 `wait`（后台运行即可），然后才去读日志、改配置、拉检查点。没有 `wait` 在等的时候，作业结束、失败、变慢、余额跌破底线都不会有人知道。

### 6.3 作业矩阵（`scripts/colab/jobs/*.job`，按文件名顺序执行）

| 文件 | run | 配置 / 覆盖项 | 评测 split | 说明 |
|---|---|---|---|---|
| `10_warmup_full.job` | `warmup_full` | `sft_warmup_full.yaml` | val test | 预先登记的最终配方；`SELECT_CHECKPOINT=epochs`；`KEEP=last stages selected`：保留 `last/`、`stage_*`（供后续作业复用 warm-up）和 `selected/`（要带回的验证集选中权重） |
| `20_warmup_only.job` | `warmup_only` | `sft_warmup_only.yaml` | val test | 消融：只做 warm-up（4 epoch）。它的 stage 0 与最终配方的 stage 0（1 epoch）指纹不同，所以**不会**复用，要完整训练 |
| `30_naive_keep_init.job` | `naive_keep_init` | `sft_naive_keep_init.yaml` | val test | "改进前"基线 |
| `40_ablation_no_warmup.job` | `ablation_no_warmup` | `sft_ablation_no_warmup.yaml` | val test | 消融：无 warm-up |
| `50_baseline_lora.job` | `baseline_lora` | `sft_baseline_lora.yaml` | val test | LoRA 基线 |
| `60_lr5e-5.job` / `61_lr2e-4.job` | `warmup_full_lr5e-5` / `_lr2e-4` | `stages.1.lr=...`，复用 warm-up | val | 学习率敏感性，只看验证集 |
| `62_lr3e-4_bs512.job` | `warmup_full_lr3e-4_bs512` | `stages.1.lr=3.0e-4`，有效 batch 512，复用 warm-up | val | 类似 MiniOneRec 的设置 |
| `91_rehearsal_select.job` | `rehearsal_select` | `sft_warmup_only.yaml` + 2048 条训练样本、2 个 epoch、64 个评测用户 | val | 通过队列彩排 checkpoint 选择（`SELECT_CHECKPOINT=epochs`）；需要支持 bf16 的 GPU（L4 或更大，T4 不行）；**绝不是结果** |
| `90_rehearsal.job` | `rehearsal` | `sft_warmup_only.yaml` + 512 条训练样本、64 个评测用户 | val | 在 T4 上用真实模型彩排整条链路；**绝不是结果**（`INFER_MAX_SAMPLES` 截断） |

作业文件格式（`KEY=VALUE`，`#` 注释；VM 上的读取器是白名单，不 `source`、不 `eval`，值只允许 `[A-Za-z0-9_./=+:,@ -]`）：`RUN`、`CONFIG` 必填；`OVERRIDES`、`EFFECTIVE_BATCH`（默认 256）、`EVAL_SPLITS`（默认 `val test`）、`REUSE_STAGES_FROM`、`KEEP`（`last` / `stages` / `selected`，默认成功后删除 `last/ stage_* ckpt_* epoch_* selected/`；`selected/` 与 `last/`、`epoch_*` 是硬链接，只要 `KEEP` 含 `selected`，删掉其余目录也不会丢选中的权重；`KEEP=selected` 没有 `SELECT_CHECKPOINT=epochs` 会被拒绝；失败的作业什么都不删）、`INFER_MAX_SAMPLES`、`DIAG_SAMPLES`、`NUM_BEAMS`、`SELECT_CHECKPOINT`（`none` / `epochs`）、`SELECT_METRIC`（可选，如 `HR@10`，只能与 `epochs` 同用）。由作业决定是否选择：没有这两个键的作业，流水线收到的环境里这两个变量是未设置的，队列自己的环境不会泄漏进去；`epochs` 需要 `EVAL_SPLITS` 含 `val`，否则训练前就被拒绝（`colabctl enqueue` 在本机用同样的规则检查）。选择模式写在队列日志的 `=== job` 行里，`status` 显示当前或最近一次运行已验证的 epoch、选中的 epoch、指标值和 `truncated`。开启选择后，最后阶段每多一个 epoch 就多一次整集验证（实测的唯一数字：A100 上每遍 50,985 个用户最多约 8 分钟，见 `research/first-run-measurements.md`）；结果包含 `selection.json`、每个 epoch 的验证指标和选中 checkpoint 的指标（`collect_results.sh`）。累积步数由队列按"有效 batch / 会话的每卡 batch"推出（16 -> 16，有效 512 -> 32，不能整除则作业在训练前失败）；作业里**不能**自己写 `train.per_device_batch_size`、`train.grad_accum_steps`、`output_dir`。

**测试集纪律**（评测协议）：`warmup_full`（lr 1e-4）在看到任何 Qwen 结果之前就固定为最终配方，因此它评测一次 test；学习率变体只是敏感性分析，只评测 val，不参与选择；基线与消融不参与选择，评测 val 与 test。

推荐顺序（单元估算见 §1.2）：`90_rehearsal`（T4，可选，约几个单元）-> `10_warmup_full` -> `60/61/62` 或 `20/30/40/50`，按余额取舍；不要一次把整个矩阵排进队列后离开。

### 6.4 在 T4 上彩排（可选，花费很少）

```bash
$P up --gpu T4 && $P push && $P setup
$P enqueue scripts/colab/jobs/90_rehearsal.job
$P start --per-device-batch 4 --grace 600     # 600 < 3600：有未取回结果时仍会等到 --unpulled-grace（§6.2.1）
$P status        # 看到 summary.json 生成后：
$P pull && $P down
```

选择流程的彩排用 `91_rehearsal_select.job`（`$P enqueue scripts/colab/jobs/91_rehearsal_select.job`），在 L4 或更大的 GPU 上（需要 bf16；T4 用上面的 `90_rehearsal.job`），`--per-device-batch` 按显存取，如 16。它经队列走完 训练（保留两个 epoch）-> 两个 epoch 的验证 -> 选择，`selection.json` 里 `truncated` 为 true；**绝不是结果**。

彩排用真实模型走完 建表 -> 训练 -> 诊断 -> 生成 -> 评测 -> 汇总，只证明流程能跑通（T4 不支持 bf16，作业里已设 `mixed_precision=no`）。

**实测记录（2026-11-26，Colab Pro，L4 彩排，全程 0.39 单元）**——以下是测量值，不是估算：

| 项目 | 实测 |
|---|---|
| 镜像 | Python 3.13.16，torch 2.14.1+cu130，驱动 580.82.07；L4 显存 23,034 MiB，12 核，52 GB 内存，`/content` 可用 236 GB，镜像自带 `uv` 与 `rsync` |
| 费率 | L4 为 2.33 单元/小时（`colab usage` 读数；高于社区此前报告的 1.7-1.9） |
| 推包 / 装环境 | `push` 24 秒，`setup` 42 秒（含 3 GB 基础模型下载 10 秒）。`requirements.lock` 在 Python 3.13 上全部装得上 |
| 真实模型训练（预热阶段，bf16，batch 16） | 约 58 条/秒（L4），显存峰值 16.2 GB，padding 占比 0.2%（分桶生效） |
| 下载速度（VM -> 本机，rsync 走 `colab ssh --proxy-mode`） | 约 10 MB/s；6.2 GB 的权重断点约 10.5 分钟 |
| 看门狗 | 队列空闲 240 秒后，运行时里的 `kernel_launcher.py` 自行调用 `runtime.unassign()` 释放成功，`colab sessions` 随即为空 |
| SSH 并发 | **每台运行时只允许 1 个并发 SSH 连接**（第二个 `colab ssh` 得到 HTTP 429）。`pull-ckpt` 的 rsync 会占住它约 10 分钟 |

因为 SSH 只有一条：`kernel_launcher.py` 每 20 秒把 `vm_status.py` 的输出写到 `/content/genrec_ctl/status.json`；`status` 在 SSH 不可用时自动改用 `colab download` 读取这个快照（输出里带 `via: snapshot` 与快照年龄）。后台轮询请设 `COLABCTL_STATUS_VIA=snapshot`，这样它完全不碰 SSH，不会和你手动执行的 SSH 命令或 rsync 抢连接。彩排更推荐用 L4（支持 bf16，能走正式的混合精度路径），作业文件不需要 `mixed_precision=no`。

### 6.5 运行时丢失 / 被回收后怎么恢复

`status` 返回 `{"vm":"lost"}`（退出码 1）即运行时已不存在（本地已 `pull` 的结果是唯一的副本）。恢复：

```bash
$P down --force          # 清理本地状态（会核对服务器上的分配）；已丢失时它只报告
$P up --gpu A100 && $P push && $P setup
$P push-ckpt <RUN>       # 如果之前用 pull-ckpt 备份过检查点
$P enqueue scripts/colab/jobs/<未完成的作业>.job && $P start
```

训练在每个 epoch 末保存 `ckpt_<stage>/`（见 `src/genrec/sft/train.py` 的 `checkpoint_every_epoch`），所以最多损失一个 epoch；只有在 VM 上的检查点才能续跑，因此长作业期间请定期 `pull-ckpt`（约 6 GB 不含优化器状态）。已知风险：官方 CLI 的 issue #291（2026-11-26）报告过付费 A100 运行时在约 3 小时 20 分钟后被终止。

### 6.6 已知的 CLI 风险与对策

| 风险 | 对策 |
|---|---|
| `colab new` 读超时导致孤儿运行时（issue #263，会持续耗单元） | `COLAB_CLI_REQUEST_TIMEOUT` 默认 600；`up` 在每次失败后用 `colab sessions` 检查是否出现新的 `[?]` 行，出现则立即停止并以退出码 3 报告；之后再次运行 `up` 也会因为已有 `[?]` 行而拒绝（除非 `--allow-unnamed`），所以不会在孤儿之上再创建运行时，也不会自动释放它（可能是你自己的 notebook） |
| 本地元数据丢失后 `colab stop` 失效（#290） | `colabctl down` 释放后核对服务器分配；仍在列表中则退出码 3，并打印确切命令（§6.7） |
| `colab exec` 连接闪断后丢输出但远程仍在执行（#220） | 状态全部在 VM 的文件里（标记、`progress.json`），`status` 不依赖那个 exec 进程；kernel 单元只负责保活和监督 |
| 1.0 版将更换认证并停用 0.8.0 使用的 API（#289） | 钉死 0.8.0；API 下线后用 §6.8 的 notebook 备选 |
| 余额归零时账号退回免费规则（SSH 被禁止，VM 可能被终止） | 30 单元底线（§6.7） |
| 用 SSH 后台起的进程是否能保活 VM 未验证 | 训练由正在执行的 kernel 单元（`kernel_launcher.py`）监督，保活不依赖 SSH 进程 |
| 每台运行时只有 1 条 SSH 连接（实测，Pro） | 状态查询、`pull`、`autopull`、`wait` 都不依赖 SSH（快照 + contents API，§6.2.1）；`down` 在读不到结果列表时仍然拒绝释放（`--force` 才丢弃），不会跳过检查 |
| 作业结束时没人在等，结果随 VM 释放而丢失（2026-11-26 事故） | `autopull` 自动取回；看门狗有未取回结果时宽限期不短于 `--unpulled-grace`；`wait` + "先布置下一个 wait"规则（§6.2.1） |
| 看门狗释放后本机残留会话记录 | `up` 发现记录的运行时已不在服务器列表中时自动清除记录并继续 |

### 6.7 防止浪费计算单元的检查清单

1. 任何时候结束工作都执行 `$P down`，并确认输出里的 `Active assignments`；它对账号上**其它**分配（如你自己打开的 notebook）不做任何事。
2. VM 内有"空闲自动释放"：队列空闲（全部完成、或有失败作业挡住）超过 `--grace`（默认 5400 s）且没有 `HOLD` 哨兵时，kernel 单元调用 `google.colab.runtime.unassign()`。目的：本机断线（笔记本合盖）后空闲 VM 不会一直烧单元（按 9 单元/小时估算，宽限期约损失 14 单元）。代价：尚未取回的结果随 VM 一起消失，所以由 `autopull` 在结果出现后自动取回；还有未取回的结果时，宽限期不短于 `--unpulled-grace`（默认 3600 s，即 `max(--grace, 3600)`；默认 `--grace 5400` 下没有额外延长，§6.2.1）；排查问题时用 `hold`。**作业运行期间永远不会被释放。**
3. 余额底线：保持至少 30 单元；`status` / `usage` 返回余额和消耗率（`.colab/usage_log.tsv` 记录每次读数）。预计会跨过底线时先 `pull` 再 `down`。
4. 申请运行时失败时不要手动反复重试：`up` 已有退避和孤儿检查。
5. 孤儿 / 无法释放的分配（`up` 或 `down` 以退出码 3 结束时）。先列出，再按精确的 endpoint 释放（用 CLI 自己的 Python，才有 `colab_cli` 包）：

```bash
"$(uv tool dir)/google-colab-cli/bin/python" scripts/colab/release_assignment.py list
"$(uv tool dir)/google-colab-cli/bin/python" scripts/colab/release_assignment.py release <endpoint>
```

   也可以到 https://colab.research.google.com/ 的 "Manage sessions" 页面核对。`colabctl.py` 本身只会按名字停止它自己创建的会话，绝不会释放别的分配。
6. 凭据：OAuth 令牌只存在本机 keyring（`keyrings.alt` 的文件后端，权限 0600），工具不读取、不打印、不上传；`~/.config/colab-cli/sessions.json` 含运行时代理令牌，不要拷进仓库或日志；`.colab/` 已在 `.gitignore`；`HF_TOKEN` 只有你显式 `setup --env HF_TOKEN=...` 时才会转发（Qwen2.5 不需要）。

### 6.8 备选：手动 notebook（没有 CLI / API 下线时）

1. 运行时选 **A100 GPU**。把 `genrec_cloud_bundle.tar.gz` 放到 Google Drive 的 `MyDrive/genrec/`（或在单元格里直接上传）。
2. 打开仓库里的 `notebooks/colab_sft.ipynb`，**从上到下依次运行**：检查 GPU -> 解压 -> `pip install -r requirements.lock`（不重装 torch）-> `bash scripts/smoke_e2e.sh` -> 设置单卡参数 -> `run_pipeline.sh configs/sft_warmup_full.yaml` -> 可选基线 -> 打包下载结果。
3. 输出目录通过软链接放在 Drive（`PERSIST`），**需要约 20 GB 空闲空间**。空间不够就把 `PERSIST` 设为 `None`，输出留在 VM 盘，务必在跑完后立刻执行最后一个单元把结果拷出去。
4. A100-40GB 的参数写在 notebook 的 `OVERRIDES` 里：`train.per_device_batch_size=16 train.grad_accum_steps=16`（有效 batch 256）；80GB 机器改成 `64` 和 `4`。
5. **断线/回收后**：重新执行前几个单元，再执行训练单元，已完成的 stage 与 split 会被跳过；中途被杀的 stage 从最近的 epoch 检查点续跑（见 §8）。浏览器标签页必须保持打开（Pro 没有后台执行）。

## 7. 租卡（任意 SSH GPU 机器）

```bash
# 本机
scp dist/genrec_cloud_bundle.tar.gz <user>@<host>:~/ && ssh <user>@<host>

# 远端
tar xzf genrec_cloud_bundle.tar.gz && cd genrec_cloud
nvidia-smi                                            # 记下 CUDA Version，见 §4
# 方式 A（推荐）：复用 SLURM 的环境脚本，它在任何 Linux 上都能用（需要 Python >= 3.11 或先装 uv/conda）
GENREC_ENV=$HOME/envs/genrec TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/slurm/setup_env.sh
source $HOME/envs/genrec/bin/activate
bash scripts/smoke_e2e.sh
# 单卡 80GB：
tmux new -s genrec
bash scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml
# 单卡 40GB：
bash scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml train.per_device_batch_size=16 train.grad_accum_steps=16
# 仅限自己租的 8 卡机器（CARC Discovery 没有 8 卡节点，§5 是单卡作业数组）。8 卡（80GB 每卡 batch 32 x 累积 1 = 256；40GB 用 16 x 累积 2）：
NUM_GPUS=8 LAUNCHER=accelerate bash scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml \
  train.per_device_batch_size=32 train.grad_accum_steps=1
```

租卡机器断开 SSH 不影响 tmux 里的作业；`tmux attach -t genrec` 回来看。机器被回收前务必执行 `scripts/cloud/collect_results.sh` 并下载。

## 8. 实验矩阵、测试集纪律与续跑

`scripts/carc/matrix.txt` 每行一个配置（行号 = 作业数组下标；格式 `<run> <splits> <有效 batch> <配置> [覆盖项]`）。**它是唯一的矩阵**：Colab 作业文件（§6.3）描述同样的 9 个运行（不含彩排），`tests/carc/test_scripts.py` 逐项比较（run 名、配置、覆盖项、有效 batch、split），任何不一致都会失败；通用 SLURM 备用脚本 `scripts/slurm/sft_sweep.sbatch` 也读同一个文件。每一行都保存**最后阶段每个 epoch 的权重**（`save_every_epoch`），这是 checkpoint 选择的前提。

| 下标 | run | 配置与覆盖项 | 有效 batch | 评测的 split | 含义 |
|---|---|---|---|---|---|
| 0 | `warmup_full` | `sft_warmup_full`（lr 1e-4） | 256 | val + test | **最终配方**（在任何 Qwen 结果之前登记） |
| 1 / 2 | `warmup_full_lr5e-5` / `_lr2e-4` | 第二阶段 lr 5e-5 / 2e-4 | 256 | val | 学习率敏感性 |
| 3 | `warmup_full_lr3e-4_bs512` | lr 3e-4，有效 batch 512 | 512 | val | 类似 MiniOneRec 的设置（lr 和 batch 同时变，不能只归因于 lr） |
| 4 | `ablation_no_warmup` | `sft_ablation_no_warmup` | 256 | val + test | 消融：无 warm-up，高斯初始化 |
| 5 | `naive_keep_init` | `sft_naive_keep_init` | 256 | val + test | "改进前"基线：朴素全参数 SFT，保留填充行 |
| 6 | `baseline_lora` | `sft_baseline_lora` | 256 | val + test | LoRA 基线（冻结 embedding） |
| 7 | `warmup_only` | `sft_warmup_only` | 256 | val + test | 消融：只做 warm-up（4 epoch） |
| 8 | `warmup_full_seed43` | 同 0，`seed=43` | 256 | val + test | 最终配方的种子重复（训练随机性从未测过，几个十分点的差异没有它读不了） |

（Colab 的 `warmup_full` 是一个**带标签的 pilot**，不是这张表的第 0 行：它没存 epoch 1/2 的权重，也没有 epoch 4 的 test。）

**测试集纪律**（评测协议 `.trellis/spec/ml/evaluation-protocol.md`：测试集不参与任何调参或选择）：

- 第 0 行（lr 1e-4）是预先登记的最终配方，**头条结果 = 它在验证集上选出的 epoch**，固定的 4 epoch 数字并排报告、带标签。第 1-3 行是**只看验证集的敏感性表**，从不评测 test，也不用来改选最终配方；因此没有跨学习率的多重比较进入头条。
- **同一条选择规则适用于每一行**（包括基线和消融），否则只有头条享受选择的优势：在最后阶段的各个 epoch 里取**整个验证集 HR@50 最高**的（并列取最早的 epoch），写进 `outputs/sft/<run>/selection.json`，被选中的权重在 `outputs/sft/<run>/selected/`。
- test 的顺序固定：先 validation、再选择、**最后**才 test。每个 `val,test` 行最多两次 test 评测：被选中的 checkpoint，以及（与之不同时）固定配方的最后一个 epoch；任何别的 checkpoint 都没有 test 文件。`selection.json` 一旦有 test 文件就不再改写。
- 汇总看 `scripts/cloud/sweep_report.py`（§5.4 第 6 步）：每个 run 的状态、每个 epoch 的验证 HR@50、被选 epoch、选中与固定配方各自的 val / test。它不会打印 `selection.json` 缺失的 run 的 test 数字。

**一遍提交**（`scripts/carc/` 的 sweep 任务，命令见 §5.4）：每个任务在一个作业里训练（保存每个 epoch 的权重）、验证每个 epoch、写 `selection.json`、然后才对 `last/` 和 `selected/` 评测 test，splits 为 `val` 的行在选择后停止。只有集群上仍是没有选择逻辑的旧代码时才用 §5.4 的两步变体。选择规则（最后阶段各 epoch 里整集验证 HR@50 最高，并列取最早）与流水线如何保证它的细节见 `.trellis/spec/ml/evaluation-protocol.md`。

**续跑规则**：每一步"输出已存在就跳过"。要重做某一步，删除它的输出：
`metrics.json` 与 `last/`（训练）、`<run>/diagnostics/diagnostics.json`（诊断）、`outputs/candidates/<run>/<split>.metrics.json`（最后一个 epoch 的生成与评测）、`outputs/candidates/<run>/epochs/<k>/val.metrics.json`（第 k 个 epoch 的验证）、`<run>/selection.json`（选择；已有 test 文件时不能改）。
选择流水线的步骤名（`logs/current_step`、`logs/timings.tsv`）：`generate_val` / `evaluate_val`（最后一个 epoch）、`generate_val_e<k>` / `evaluate_val_e<k>`（其余 epoch）、`select`、`diagnose_selected`、`generate_test` / `evaluate_test`、`generate_test_selected` / `evaluate_test_selected`。
训练的续跑粒度：`stage_<name>/` 完整就跳过该 stage；某个 stage 中途被杀时，若 `train.checkpoint_every_epoch=true`（云端配置默认开启）则从最近的 `ckpt_<stage>/`（每个 epoch 末保存，含 AdamW 状态时为精确续跑）继续，最多损失一个 epoch；没有该检查点则该 stage 从头重来（warm-up 约 15-25 分钟，全参数阶段约 1.7-2.7 小时，估算；A100-40GB 的实测是 warm-up 31 分钟、全参数 4 epoch 159 分钟）。
`REUSE_STAGES_FROM=<run 目录>`（环境变量，Colab 作业文件里同名键）：训练前把源 run 里与本配置"指纹"一致的前几个 stage 硬链接复用（指纹含 seed、模型、数据、`train.*` 的关键项和 `stages[0..i]` 的完整定义；`save_every_epoch` 不影响指纹），不一致就一个也不复用并打印原因。CARC 的作业数组各任务并行、不做复用；Colab 的学习率变体复用 warm-up。

## 9. 把什么带回来

```bash
scripts/cloud/collect_results.sh                              # -> dist/genrec_results.tar.gz，不含模型权重
INCLUDE_MODEL=warmup_full scripts/cloud/collect_results.sh    # 额外带上 outputs/sft/warmup_full/last/（约 6 GB，想本机推理/服务才需要）
```

结果包内容：每个 run 的 `summary.json`（关键指标与路径）、`metrics.json`、`train_log.jsonl`、`pipeline_config.yaml`、`diagnostics/`（诊断 JSON/Markdown/图）、`logs/`，以及 `outputs/candidates/<run>/{val,test}.parquet` 和对应的 `*.metrics.json`。
在本机仓库根目录 `tar xzf genrec_results.tar.gz`，路径与本机布局一致。下游独立排序模型直接复用 `outputs/candidates/<run>/test.parquet`（每个用户 50 个合法、不重复的候选）。
本机可用 `scripts/cloud/sweep_report.py` 重新查看选择结果（它的两种调用，取自文件开头的说明）：

```bash
.venv/bin/python scripts/cloud/sweep_report.py [--matrix scripts/carc/matrix.txt] [--root outputs]
.venv/bin/python scripts/cloud/sweep_report.py --root outputs/carc --json   # 从集群取回的那份
```

## 10. 排障

| 现象 | 处理 |
|---|---|
| `CUDA out of memory`（训练） | 减小 `train.per_device_batch_size`、同比例增大 `train.grad_accum_steps`（有效 batch 保持 256）；仍不够加 `model.gradient_checkpointing=true`；多卡 DDP 每卡更吃显存（§1.1） |
| `CUDA out of memory`（生成） | `INFER_BATCH=8`（环境变量，默认 16） |
| 时间限制 / 会话断开 | 重新执行同一条命令（§8）；SLURM 可 `sbatch --time=` 加长 |
| `ImportError` / `cache=` / `dtype=` 相关报错 | transformers 版本不对：`pip install transformers==5.24.1`；确认 Python >= 3.11 |
| `huggingface-cli: command not found` | 新版 hub 用 `hf download`（`setup_env.sh` 已使用） |
| 计算节点无法下载模型 | CARC：环境由环境作业（`carcctl submit env`，§5.4 第 1 步）建好并下载模型，**不要**在登录节点跑 `setup_env.sh`；作业默认 `HF_HUB_OFFLINE=1`，`HF_HOME` 必须是同一个共享目录。租卡机器自己跑 `setup_env.sh`（§7） |
| `torch.cuda.is_available()` 为 False / 驱动报错 | torch 的 CUDA 构建高于驱动支持的版本：按 §4 选更低的 cuXYZ |
| `NUM_GPUS=... but CUDA_VISIBLE_DEVICES lists only ...` | `NUM_GPUS` 不能大于可见 GPU 数；SLURM 请 `--gres` 与 `NUM_GPUS` 一致 |
| 多卡 DDP 卡住 / NCCL 报错 | 先用 `NUM_GPUS=1` 验证单卡；再 `export NCCL_DEBUG=INFO` 看日志；确认所有 GPU 在同一节点 |
| 某一步失败 | 脚本会打印 `step '<name>' FAILED - see <run>/logs/<name>.log`；修复后原命令重跑，已成功的步骤自动跳过 |
| `data/sft/... was built with max_history=...` | `data/sft` 与配置的 `data.max_history` 不一致：本机重新 `build_dataset` 后重新打包，或改回配置 |
| 磁盘满 | 删已完成 run 的 `stage_*`（只有 `last/`、`epoch_<E>/`、`selected/` 都不再硬链接同样的文件时才释放空间，§1.3、§5.8）；`HF_HOME` 与输出放到大文件系统 |
| bf16 不被支持 | 需要 Ampere 及以上（A100/L4/H100）；T4/V100 不适合本配方 |

## 11. 环境变量速查（`run_pipeline.sh`）

| 变量 | 默认 | 含义 |
|---|---|---|
| `PYTHON` | `python` | 解释器 |
| `DATA_DIR` | `data` | 含 `processed/ sid/ sft/` 的数据目录（也可用覆盖项 `data_dir=`） |
| `NUM_GPUS` | 可见 GPU 数（至少 1） | 训练进程数（`LAUNCHER=accelerate` 时）与生成分片数 |
| `LAUNCHER` | `python` | 多卡训练用 `accelerate` |
| `EVAL_SPLITS` | `val test` | 生成并评测的 split；挑选阶段用 `val`，最后对选中的 run 用 `test` |
| `NUM_BEAMS` | `50` | 每个用户的候选数 K |
| `INFER_BATCH` | `16` | 束搜索每批用户数 |
| `DIAG_SAMPLES` | `5000` | 诊断用的验证样本数 |
| `INFER_DEVICE` | `auto` | 诊断/生成的设备（`cpu` 仅用于 smoke test） |
| `INFER_CONFIG` | `configs/infer.yaml` | 生成配置 |
| `CAND_ROOT` | `outputs/candidates` | 候选目录根（每个 run 一个子目录） |
| `SELECT_CHECKPOINT` | `none` | `none` 或 `epochs`：`epochs` 保存最后阶段每个 epoch 的权重，逐个整集验证，选出 `SELECT_METRIC` 最高的 epoch（并列取最早），之后才对 `last/` 和被选中的 checkpoint 评测 test；需要 `EVAL_SPLITS` 含 `val`（CARC 的 `sweep.sbatch` 默认设为 `epochs`） |
| `SELECT_METRIC` | `HR@50` | 选择所依据的验证指标；`NUM_BEAMS < 50` 时没有 `HR@50`（彩排用如 `HR@10`） |
| `PRUNE_EPOCHS` | `0` | `1`：成功写出 summary 之后删除 `<run>/epoch_*`（`selected/` 通过硬链接保留被选权重）；需要 `SELECT_CHECKPOINT=epochs` |
| `INFER_MAX_SAMPLES` | 未设 | 仅调试 / 彩排：每个 split 只生成并评测前 N 个样本；截断的 run 永远不是结果 |
| `REUSE_STAGES_FROM` | 未设 | 早先 run 的目录：其已完成的前几个 stage 在训练配置一致时被硬链接复用（§8） |

位置参数 `key=value` 覆盖项使用 OmegaConf dotlist 语法，可以写列表下标（`stages.1.lr=5e-5`），键必须已存在于配置中（拼写错误会直接报错；新增键写 `+key=value`）。
生效的完整配置会写到 `<output_dir>/pipeline_config.yaml`，训练、诊断都用它。
