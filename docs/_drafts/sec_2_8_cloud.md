<!-- 草稿：第 2.8 节（云端训练与实验矩阵）。
     数字来源：docs/results/data_stats.json、docs/results/sft_stats.json、data/sid/stats.json、configs/sft_*.yaml、scripts/slurm/sweep_matrix.txt、requirements.lock、docs/CLOUD_RUNBOOK.md（估算）、dist/genrec_cloud_bundle.tar.gz（本机一次打包的实测）、CLAUDE.md（本机硬件）。
     引用只来自 research/papers-llm-sft-decoding.md、oss-reference-implementations.md、installed-library-apis.md。
     审阅修订：以 scripts/cloud/*、scripts/slurm/*、scripts/smoke_e2e.sh、src/genrec/sft/{train,model_init}.py、configs/sft_*.yaml 逐项核对机制与数字；
     本机用 Qwen2.5 tokenizer 实数了提示头 40、尾 5 个 token（src/genrec/sft/prompts.py 的 plain 版式）。 -->

## 2.8 云端训练与实验矩阵

**先建立直觉。** 数据处理、特征提取、融合、RQ-VAE 都能在一台笔记本上跑完，唯独"把 15 亿参数的 Qwen 全参数微调几个小时"不行。所以整条流水线被切成两半：本机做完所有小而便宜的步骤，把结果压成一个约 27 MiB 的小包；云端只负责最后一段"SFT 训练 -> 诊断 -> 生成 -> 评测"，并且设计成用同一个脚本在 USC CARC、Colab、租来的机器上都能跑（"能跑"是设计目标，三个平台本节都还没有实跑过，见下面的诚实声明）。云端那一段在整条链路中的位置见 ![图 3 训练链路](figures/fig03_training_pipeline.svg) 的 SFT 阶段。

**先认识几个词**（后文直接使用）：
- **GPU 小时**：占用 1 张卡 1 小时；8 张卡跑 30 分钟 = 4 GPU 小时。云上算钱、算额度都按它。
- **SLURM / `sbatch` / 作业数组**：大学集群（如 CARC）用 SLURM 排队分卡。`sbatch 文件` 把作业交给队列；作业数组是"同一个作业模板，一次提交 N 份，每份拿到一个下标 `SLURM_ARRAY_TASK_ID`"，本项目用下标去矩阵文件里取"这一份该跑哪个配置"。
- **DDP（数据并行）**：多张卡各放一份完整模型，每张卡处理不同的样本，梯度汇总后一起更新。它让"一个配置"变快，但每张卡都要放得下整个模型。
- **检查点（checkpoint）与 stage**：训练中途存下的模型文件；本项目的训练分两个 stage（先 SID embedding 预热，再全参数 SFT），"续跑"只认 stage 结束时存下的检查点。
- **OOM**：显存不够（out of memory）。**bf16**：一种 16 位浮点格式，A100 及以上的卡原生支持。**FLOPs / TFLOPs**：浮点运算次数 / 每秒万亿次，用来估算训练时间。

```
本机（已完成）                    云端（任选平台）                                   回到本机
预处理/特征/融合/SID  -> 打包 ->  解压 -> 装环境 -> smoke(CPU) -> run_pipeline.sh  ->  collect_results.sh -> 填文档
(6 GB 显卡, 7.7 GB 内存)  27 MiB   train -> diagnose -> 分片生成 val/test -> 评测 -> summary.json     candidates/*.parquet
```

代码入口：`scripts/cloud/{pack_bundle.sh, run_pipeline.sh, pipeline_tools.py, select_best.py, collect_results.sh}`、`scripts/slurm/{setup_env.sh, sft_run.sbatch, sft_sweep.sbatch, sft_ddp.sbatch, sweep_matrix.txt}`、`notebooks/colab_sft.ipynb`、`scripts/smoke_e2e.sh`、`requirements.lock`、操作手册 `docs/CLOUD_RUNBOOK.md`。

**本节的诚实声明（先看这里）。** 本节没有任何云端实测数字：所有时间、显存、费用都是按参数量与 token 数推出的**估算**（附算式），不是测量。简历参考目标（验证集生成式召回 HR@50 由 1.03% 到 11.45%，测试集 10.15%）只是目标，实测值"待云端训练后填入（见 `outputs/sft/<run>/summary.json`）"。以下三部分在本机**从未真正跑过**，只做了结构测试：8 卡 DDP 路径（`tests/cloud/test_scripts.py` 用假程序只检查 `--num_processes` 与 `--multi_gpu` 参数是否传对。研究笔记 `installed-library-apis.md` 记录：本机没有多卡硬件；用 `torchrun` 在 CPU 上以 gloo 跑过 2 进程的**玩具脚本**，只是对 `accelerate` 数据切分与指标汇总的逻辑检查，没有跑过本项目的训练器；而本项目 `run_pipeline.sh` 用的 `accelerate launch --cpu --num_processes 2` 形式在该环境里没有真正拉起两个进程，原因未查）、`setup_env.sh`、Colab notebook（只有"是合法 notebook、调用的是共用脚本"的结构测试）。第一次上云先跑 smoke test，再看前几十步的速度与显存，用实测替换估算。

### 2.8.1 关键设计 (a)：哪些留在本机，哪些放到云端，以及为什么

#### 做什么
把"需要大显存的一段"单独切出来上云：本机负责预处理、SigLIP2 特征、门控融合、RQ-VAE 与 SID 分配；云端只做 Qwen 的 SFT 及其后的诊断、生成、评测。上云的东西由 `pack_bundle.sh` 打成一个包：代码（`src/ configs/ scripts/ tests/ docs/ notebooks/ pyproject.toml requirements.*`）加最小数据 `data/processed/{sequences,users,items}.parquet + stats.json`、`data/sid/{sid.npy, stats.json}`、`data/sft/{train,val,test}.parquet + stats.json`。**不含**原始数据、图片、SigLIP2 特征和模型权重（基础模型在云端从 Hugging Face 下载）。

#### 输入与输出
- 输入：上述 10 个数据文件（任何一个缺失，脚本逐个列出缺失项和生成它的命令，并拒绝打包）。
- 输出：`dist/genrec_cloud_bundle.tar.gz` 加 `.sha256`；包内一个顶层目录 `genrec_cloud/` 和 `BUNDLE_MANIFEST.txt`（时间、git 提交或 `unknown`、商品数、文件清单）。本机一次实测打包：28,379,468 字节，约 27.1 MiB，远小于脚本的 100 MB 上限（`BUNDLE_MAX_MB`）；对照本机 `data/` 下特征 228M、图片 877M、原始数据 1.1G（`du -sh` 实测）。上云前请重新打包，这个文件只是一次历史产物。
- **具体例子**：解开现有的包，`BUNDLE_MANIFEST.txt` 开头是 `genrec cloud bundle` / `built: <UTC 时间>` / `git commit: <40 位哈希>` / `n_items: 25847`，后面是按字母序排好的全部文件清单；云端 `sha256sum -c genrec_cloud_bundle.tar.gz.sha256` 对得上才说明传输没损坏。注意清单里的提交号只代表打包时的 `HEAD`，工作区里没提交的改动同样会被打进包，所以**打包前先提交**，否则"这个包对应哪个提交"这句话不成立。

#### 为什么这样设计、好处是什么
- **硬件算术（估算）。** 全参数训练要放下"权重 + 梯度 + Adam 两个动量"，每个参数 `4 + 4 + 8 = 16` 字节：`1.54 B x 16 B ≈ 24.7 GB`（1.54 B 是 Qwen2.5-1.5B 的参数量，`installed-library-apis.md` 里记录的 safetensors 数为 1,543,714,304），这还没算激活。本机显卡是 6 GB（`nvidia-smi` 显示 6144 MiB，与桌面共用），内存 7.7 GB，仅"权重 + 梯度 + 优化器状态"就约为本机显存的 4 倍（24.7 / 6.4 ≈ 3.8），这一段只能上云。
- **云端那一段只需要"序列、SID、SFT 表和代码"。** SFT 表（259,983 条训练样本，验证、测试各 50,985 条，`data/sft/stats.json`）已经把"历史 + 目标"都用 SID 写好，训练、诊断、生成都不再看图片和浮点特征，所以包很小，上传几乎没有成本。
- 最贵的、最容易出问题的是 GPU 小时，所以其余步骤全部放在本机反复调试，上云时只剩"一条命令"。
- 打包是可复现的（条目排序、固定修改时间、`gzip -n`），SHA-256 随包给出，云端 `sha256sum -c` 可校验传输没出错。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 切开：本机做小步骤，云端只做 SFT（本项目） | 包只有约 27 MiB；GPU 时间只花在必须用 GPU 的地方；本机可反复调试前半段 | 本机与云端的环境要对齐（见 2.8.4）；前半段改动后要重新打包 | 前半段能在小机器上跑完、后半段需要大显存 |
| 全部上云，从原始数据开始 | 单一环境，没有"交接" | 要传 1.1 GB 原始数据加 877 MB 图片，提特征又占 GPU 时间；前半段出问题要在云端排查，每小时都花钱 | 本机完全没有 GPU 时 |
| 本机缩小模型硬跑（LoRA、量化、小模型） | 零云成本；本项目的 `configs/sft_scratch_small.yaml`（4 层、256 维、从零训练）就是本机能跑的小模型基线，该配置的注释写 RTX 3060 上约 25 分钟（注释里的说法，本节没有复测） | 6 GB 放不下 1.5B 的全参数训练；LoRA 加冻结 embedding 只是矩阵 6 号行的基线，不是最终配方；规模降下来的结果不能代表 1.5B 的结论 | 只想做功能验证或做小模型对照 |
| 容器镜像或网络盘挂载整个环境和数据 | 环境一致性最好 | 要有镜像仓库或共享盘；本项目没有构建、没有在 CARC 上核实支持情况 | 团队长期复用同一环境 |

### 2.8.2 关键设计 (b)：平台无关的流水线驱动 `run_pipeline.sh`

#### 做什么
一个脚本，顺序执行 5 步，**每一步在输出已存在时跳过**，所以被杀后原命令再跑一遍即可续跑：
1. 建 SFT 表（`data/sft/*.parquet` 缺失时才建；已存在则用 `check-sft` 核对表的 `max_history` 与配置一致）；
2. 训练 `genrec.sft.train`（`LAUNCHER=accelerate` 时用 `accelerate` 多卡启动）；跳过条件是 `metrics.json` 与 `last/genrec_meta.json` 都在；
3. 诊断 `genrec.sft.diagnose`（在验证集随机抽 `DIAG_SAMPLES`=5000 条、固定种子，看预测是否塌缩到少数码）；
4. 对 `EVAL_SPLITS`（默认 `val test`）中的每个 split：每张可见 GPU 起一个后台进程（`CUDA_VISIBLE_DEVICES=<i>`、`num_shards`、`shard_id`），全部结束后 `merge=true` 合并，再 `genrec.infer.evaluate`；
5. `pipeline_tools.py summary` 写出 `<run>/summary.json`。

#### 输入与输出
- 输入：位置参数 `<sft 配置 yaml>`，加任意个 `key=value` 覆盖项（OmegaConf dotlist，可写列表下标如 `stages.1.lr=5e-5`；键必须已存在，拼错直接报错，新增键写 `+key=value`）；环境变量 `PYTHON DATA_DIR NUM_GPUS LAUNCHER EVAL_SPLITS NUM_BEAMS(50) INFER_BATCH(16) DIAG_SAMPLES(5000) INFER_DEVICE INFER_CONFIG CAND_ROOT`。
- 输出：`outputs/sft/<run>/`（`pipeline_config.yaml` 生效配置、`stage_*/` 与 `last/` 检查点、`metrics.json`、`diagnostics/`、`logs/<步骤>.log` 与 `logs/timings.tsv`、`summary.json`），以及 `outputs/candidates/<run>/{val,test}.parquet` 和对应的 `*.metrics.json`。`summary.json` 记录配置路径、覆盖项、git 提交（取不到则为 null）、teacher forcing 指标、`val`/`test` 的 HR/NDCG、候选与诊断路径、每步墙钟秒数。

#### 为什么这样设计、好处是什么
- **三个平台共用同一个入口。** SLURM 的 `.sbatch`、Colab 单元格、租来机器上的 `tmux` 都只是"装好环境后调用这一条命令"，平台差异只留在外壳里（SLURM 的资源申请与环境变量，Colab 的 Drive 挂载），训练逻辑没有平台分支，所以 smoke test 走的脚本与云端要跑的是同一份（smoke 的差异与盲区见 2.8.5；c09 验收时要求它通过，本节写作时没有重跑）。
- **具体例子（被杀后续跑）。** 单卡跑最终配方，全参数阶段训练到一半作业被杀。重新执行同一条命令，日志依次出现 `--- build_dataset: skipped (data/sft/ already exists)`（并用 `check-sft` 核对 `max_history`）；`train` 没有跳过，因为 `metrics.json` 还没写出，训练器自己检查 `stage_emb_warmup/genrec_meta.json` 已存在，加载它并**只重跑 `full_sft` 阶段**；之后诊断、`val`、`test` 照常执行。若被杀时训练已经完整结束，则 `--- train: skipped (<run>/metrics.json already exists)`，直接进入诊断与生成。
- **"输出存在就跳过"让断线与超时变得廉价。** 12 小时作业被杀、Colab 会话被回收、SSH 断开，都是同一个处理：原命令再来一遍。每一步独立写日志，失败时打印 `step '<name>' FAILED - see <run>/logs/<name>.log`，`set -euo pipefail`，不会带着坏结果继续往后走。分片生成里任何一个 shard 失败都会在合并之前中止（有测试）。
- **生成按 GPU 分片、训练可选多卡。** 每个用户的生成只有 4 步（一次 prefill 加 3 步带 KV cache 的解码，见 2.6.2），各卡是互不通信的独立进程，只处理 `shard_id` 对应的样本（`rows[shard_id::num_shards]`），合并后顺序与 `sft/<split>.parquet` 一致（smoke 里的 `verify-run` 逐行核对用户顺序）。多卡训练则必须经 `LAUNCHER=accelerate`，默认的 `LAUNCHER=python` 即使 `NUM_GPUS=8` 也只用 1 张卡训练（生成阶段仍会分 8 片）。
- **覆盖项先物化再使用。** `pipeline_tools.py materialize` 把"配置 + 覆盖项"合成 `pipeline_config.yaml`，训练、诊断都读这份文件，所以云端实际用的参数有据可查；训练器自己的命令行只支持普通 dotlist，列表下标由物化这一步补上。
- **已知弱点（不粉饰）。** (1) 训练只在 **stage 边界**保存：一个 4 小时的全参数阶段中途被杀，会从该阶段开头重来（估算损失为 warm-up 约半小时、全参数阶段约 3 到 4 小时）。`save_every_epoch: true`（最终配方里是 `false`）会额外保存每个 epoch 的 6 GB fp32 模型到 `epoch_<阶段>_<n>/`，但读 `src/genrec/sft/train.py` 可知续跑只认 `stage_<名字>/genrec_meta.json`，这些 epoch 目录只存模型权重（没有优化器状态）、不会被续跑读取：**它们不能用来从 epoch 中间续训**。(2) "跳过"只看输出文件是否存在，不比对配置：改了超参却复用同一 `output_dir`，旧结果会被当作新结果；更糟的是 `pipeline_config.yaml` 每次启动都会按**新**参数重写，于是它会和旧检查点对不上。只有 `max_history` 有一致性检查。训练结束时写出的 `metrics.json` 里另存了一份训练当时的配置，可用来核对。要重做就换 `output_dir` 或删除该步输出。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 一个 bash 驱动加输出存在即跳过（本项目） | 无额外依赖；三平台一致；读脚本就懂 | 粒度只到步骤和 stage；不比对配置哈希；bash 对复杂分支不友好 | 步骤少、平台多、想零依赖 |
| 每个平台一套专用脚本 | 可以针对平台调优 | 逻辑三份，漂移后无人知道谁是对的 | 平台差异大到无法统一 |
| 工作流引擎（Snakemake、Nextflow、Airflow 等） | 依赖图、按内容哈希判断过期、集群调度内建 | 多一套要学、要装的东西；本项目只有 5 个线性步骤 | 步骤多、分支多、要长期维护 |
| 只用 `accelerate launch` 或 `torchrun` 跑训练，其余手动 | 最简单 | 诊断、分片生成、评测、汇总要靠人记 | 一次性实验 |
| 步骤内细粒度检查点（按 N 个 step 保存并续训） | 中途被杀损失最小 | 每次保存要写 6 GB 以上（权重加优化器状态更多）；要改训练器 | 单次训练长到十几小时、会话又不稳定 |

### 2.8.3 关键设计 (c)：实验矩阵作为 SLURM 作业数组，一张卡一个配置；测试集只碰一次

#### 做什么
`scripts/slurm/sweep_matrix.txt` 每行一个"配置 加 覆盖项"，行号就是作业数组下标；`sft_sweep.sbatch`（`--array=0-7`，每个任务 1 张 A100、8 CPU、64 GB 内存、12 小时）按下标取行，调用 `run_pipeline.sh`。8 个配置（`stages.1` 指全参数阶段；两阶段配方的图示见 ![图 11 两阶段 SFT](figures/fig11_two_stage_sft.svg)）：

| 下标 | 配置 | 含义 | 评测 split |
|---|---|---|---|
| 0 | `sft_warmup_full`（第 2 阶段 lr 1e-4） | **最终配方**：SID embedding 预热 1 epoch（lr 1e-3，只训 770 行）加全参数 4 epoch | val |
| 1 / 2 | 同上，`stages.1.lr` 为 5e-5 / 2e-4 | 学习率变体 | val |
| 3 | 同上，lr 3e-4、`grad_accum_steps=8`（有效 batch 512） | 向 MiniOneRec 的设置靠拢（见引用），并非复现：MiniOneRec 的全局 batch 是 1024、训练最多 10 epoch。本行同时改了 lr 与 batch，所以它与 1、2 号的差异不能只归因于学习率 | val |
| 4 | `sft_ablation_no_warmup` | 消融：无预热，高斯初始化（与 0 号只差"有没有预热阶段"） | val + test |
| 5 | `sft_naive_keep_init` | 朴素全参数 SFT：无预热，SID 行 `sid_init: keep`。按 `.trellis/tasks/11-26-genrec-sid-recall/design.md` 的核对，Qwen2.5 检查点的 embedding 矩阵有 151,936 行，其中 151,665 到 151,935 共 271 行是没训练过、近乎相同的填充行，所以**前 271 个 SID token** 起点几乎无法区分；其余 499 个 SID 行由 `resize_token_embeddings` 新建，其初值本节没有核对，所以不能说"770 个 SID 行全都相同" | val + test |
| 6 | `sft_baseline_lora` | LoRA（r=16、alpha=32、q/k/v/o 投影，lr 2e-4），embedding 冻结且保持 `keep`。这是**刻意偏弱的廉价基线**：SID 的 embedding 行既不更新也没重新初始化，PEFT 的 `trainable_token_indices` 本可以让 LoRA 同时训练新 token 行（见 `papers-llm-sft-decoding.md` 第 5 节）。所以 6 号与 0 号的差距混合了"LoRA vs 全参数"和"SID 行冻结"两个因素，不能单独读成"LoRA 不行" | val + test |
| 7 | `sft_warmup_only` | 只做阶段 1（4 epoch），看单靠 770 行 embedding 能走多远 | val + test |

```
sweep_matrix.txt（8 行）
   │  sbatch --array=0-7：SLURM 同时起 8 个任务，每个 1 张 A100，下标 = SLURM_ARRAY_TASK_ID
   ├─ 下标 0..3  ──► run_pipeline.sh（EVAL_SPLITS=val）  ─┐  最终配方候选：只看验证集
   └─ 下标 4..7  ──► run_pipeline.sh（EVAL_SPLITS=val test）  基线/消融：不参与选择
                                                         │
   select_best.py 只读 0..3 的 val.metrics.json ◄──────────┘
        └─► 打印：EVAL_SPLITS=test bash scripts/cloud/run_pipeline.sh <被选中的配置与覆盖项>
```

**具体例子（取下标 3）。** `sft_sweep.sbatch` 先去掉注释和空行，取第 4 行，得到 `configs/sft_warmup_full.yaml stages.1.lr=3.0e-4 train.grad_accum_steps=8 output_dir=outputs/sft/warmup_full_lr3e-4_bs512`；下标 3 小于 `N_SELECTABLE=4`，于是 `EVAL_SPLITS=val`、`NUM_GPUS=1`；最后等价于 `bash scripts/cloud/run_pipeline.sh <上面这一行>`。这个任务的 run 名是 `warmup_full_lr3e-4_bs512`，输出落在 `outputs/sft/warmup_full_lr3e-4_bs512/` 与 `outputs/candidates/warmup_full_lr3e-4_bs512/`。

选择流程：下标 0 到 3（`N_SELECTABLE=4`）只评测 **val**；扫描结束后 `python scripts/cloud/select_best.py` 只读它们的 `val.metrics.json`，选 val HR@50 最高者（并列取下标最小），并打印那一条命令：`EVAL_SPLITS=test bash scripts/cloud/run_pipeline.sh <配置> <覆盖项>`。执行它时训练、诊断、val 都被跳过，只对被选中的那个 run 生成并评测 test，所以 **test 只碰一次**。4 到 7 号不参与选择，直接评测 val 与 test。

#### 输入与输出
- 输入：矩阵文件、各 `configs/sft_*.yaml`；评测协议见 `.trellis/spec/ml/evaluation-protocol.md`（测试集不参与任何调参或选择）。
- 输出：每个下标一个 `outputs/sft/<run>/summary.json` 与 `outputs/candidates/<run>/`；`select_best.py` 输出一张"下标、run、val HR@50"表和一条 test 命令。

#### 为什么这样设计、好处是什么
- **一张卡一个配置（估算论证）。** 单个完整配置约 3 到 5 小时（见 2.8.8）。作业数组让 8 个配置同时占 8 张卡，墙钟约等于**一个配置的时长**，3 到 5 小时。对比"一个配置占 8 卡 DDP，配置依次跑"：DDP 加速约 6 到 7 倍（通信与 padding 损耗），一个配置约 30 到 50 分钟，8 个依次约 4 到 6.7 小时墙钟（外加每个作业各自排队）；每个配置占用的 GPU 小时是 `8 x (0.5 到 0.83) = 4 到 6.7`，高于单卡的 3 到 5。如果加速不是线性的，"多配置并行"就比"单配置加速"更省 GPU 小时（这里的 6 到 7 倍是**假设**，本项目没有测过多卡效率；若真实效率接近线性，两者的 GPU 小时差距会消失，只剩墙钟与排队方式的差别）；另外 8 卡 DDP 每张卡都放一份完整副本（再加梯度 bucket，估算约多 6 GB），对 40 GB 卡很吃紧。
- **DDP 还有一个容易忽略的主机内存成本。** 按 `init_model_and_tokenizer` 的代码，每个训练进程各自把 fp32 权重读进内存（`from_pretrained(dtype=float32)`，约 6.2 GB）再搬上卡，8 个进程约 50 GB（按代码推断，未实测）。`sft_ddp.sbatch` 因此申请 256G；在租来的 8 卡机器上要确认内存不低于约 64 GB。
- **每个任务独立、可单独重提。** 失败或超时只重提那个下标（`sbatch --array=0,4`），`--array=0-7%2` 可限制并发，排队时不会一个任务拖住全部。
- **测试集纪律是结构性的，不靠自觉。** 候选配方只评 val，选完才对唯一被选中者评 test，写在矩阵与 sbatch 里（`EVAL_SPLITS`），`select_best.py` 的代码里根本没有读取 test 指标的路径。基线与消融不参与选择，因此直接评 test 不违反协议。边界：这只是矩阵路径上的默认值，`sft_run.sbatch` 与直接运行 `run_pipeline.sh` 默认就是 `EVAL_SPLITS="val test"`，所以若手动多跑几个候选配置、再按 test 结果挑最好的，脚本是拦不住的，纪律最终仍靠使用者遵守。
- **为什么是这 8 行。** 0 是最终配方，1 到 3 是学习率扫描：文献里的学习率相差约 6 倍（见引用，LC-Rec 5e-5，MiniOneRec 3e-4），不能直接继承，必须在验证集上选；最终配方取 1e-4 是研究笔记里"以 3e-4 为上界向下扫"的假设，不是实测结论。4 到 7 是回答"预热有没有用、朴素做法会不会塌缩、LoRA 差多少、只训 embedding 能到哪"的对照实验。
- **诚实的局限。** 全部配置只用一个种子（`seed: 42`），没有重复，没有置信区间。作为量级参考：测试集 50,985 个用户，若 HR@50 约 0.10，仅"用户抽样"一项的标准误约 `sqrt(0.1 x 0.9 / 50985) = 0.13` 个百分点（我的算术，只是量级示意，不是结果，也不含训练随机性）。两行在同一批用户上比较属于配对比较，差值的抽样误差会比这个数小，但训练随机性（换种子会差多少）一次都没量过，所以没有多种子证据时，相差零点几个百分点的两行不要下"谁更好"的结论。简历参考目标里"1.03% 对应哪个基线"并未说明，矩阵中 5、6 号是可能的对应物，但对应关系要等结果出来再确定，不预设。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 作业数组，一卡一配置（本项目） | GPU 利用率高、墙钟短；任务互相独立，易重提 | 8 个配置同时放行取决于队列；每个 run 约 19 GB 磁盘，8 个约 150 GB（估算）；单配置不会更快 | 配置多、单次是小时级、单卡放得下。80 GB 卡直接用；**40 GB 卡不能直接用**：`sft_sweep.sbatch` 没有传入额外覆盖项的入口（只有 `sft_run.sbatch` 认 `OVERRIDES`），需要先改 `sweep_matrix.txt`，每行加 `train.per_device_batch_size=16 train.grad_accum_steps=16`，3 号行已有的 `grad_accum_steps=8` 要改成 `32`（16 x 32 = 512） |
| 一个配置占整节点 8 卡 DDP（`sft_ddp.sbatch`，`NGPU=8`，有效 batch 仍为 256） | 单配置最快（估算 30 到 50 分钟）；只排一次队 | 并行效率损失；每卡一份完整副本，显存要求高；**本机没有跑通过** | 只有一个配置要尽快出结果 |
| 单卡逐个串行 | 最简单，只占一张卡 | 8 个配置约 25 到 40 GPU 小时（估算）串起来要一两天 | 额度或卡数极少 |
| 模型并行 / ZeRO / FSDP | 能放进更小的卡 | 1.5B 在 80 GB 卡上放得下，没必要；本机未验证 | 模型大到单卡放不下 |
| 随机搜索或贝叶斯超参搜索 | 搜索空间大时更有效 | 每个点都是几小时的训练；本项目只有一个关键超参 | 超参很多且预算充足 |
| 把 test 也算进所有 run，事后挑最好的 | 省一次运行 | 测试集被用于选择，结果偏乐观，违反评测协议 | 不应使用 |

### 2.8.4 关键设计 (d)：可复现的环境与运行记录

#### 做什么
"锁定环境"的意思：把每个依赖包的版本写死，换一台机器装出来的东西和本机一样。`requirements.lock` 锁定本机验证过的环境（`uv pip freeze` 导出）里 86 个包的精确版本，**故意不锁** `torch / torchvision / triton / nvidia-* / cuda-*`（它们的 CUDA 构建要与目标机器的驱动匹配）和本项目自身；`pip install -e . --no-deps` 安装本项目。代码强依赖 `transformers == 5.24.1`（用到 5.x 的 `cache=` 关键字与 `dtype=` 参数，降级会直接报错）、`accelerate 1.16.0`、`peft 0.22.0`、Python 大于等于 3.11（`setup_env.sh` 与 Runbook 的要求；`pyproject.toml` 里写的是 `>=3.10`，以更严的 3.11 为准）。torch 先单独装：在目标机器上 `nvidia-smi` 看右上角 "CUDA Version"，选不高于它的 `cuXYZ` 构建（`--index-url https://download.pytorch.org/whl/cuXYZ`）；本机验证用的是 `torch 2.15.0+cu132`、`torchvision 0.29.2`；Colab 已预装匹配的 torch，不要重装。

#### 输入与输出
- 输入：目标节点的驱动版本（`nvidia-smi`）；`TORCH_INDEX_URL` 等环境变量（`setup_env.sh`）。
- 输出：可用环境；`setup_env.sh` 末尾的自检在 `transformers != 5.24.1` 时直接失败。每个 run 留下 `pipeline_config.yaml`（含覆盖项后的完整配置）、`summary.json`（配置路径、覆盖项、各步秒数、git 提交）、`logs/`、`BUNDLE_MANIFEST.txt` 和包的 SHA-256。

#### 为什么这样设计、好处是什么
- **torch 的 CUDA 构建绑定驱动，不同机器不同。** 如果把本机的 `+cu132` 写进锁文件，云端几乎一定装不上；让用户按 `nvidia-smi` 选构建，其余 86 个包精确锁定，把"会变的"和"必须一致的"分开。
- **版本要求写成硬检查而不是文档。** transformers 版本不对时的报错很隐蔽（`cache=`、`dtype=` 参数不存在），所以 `setup_env.sh` 在装完后会核对版本、不等于 5.24.1 就直接失败；Colab notebook 只**打印**版本（`python -c "import transformers, torch; print(...)"`），不做断言，要自己看一眼。
- **具体例子。** 在 CARC 登录节点，`nvidia-smi` 右上角显示 `CUDA Version: 12.6`，就选 `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`（版本号不高于驱动显示值）；`setup_env.sh` 依次装 torch、`requirements.lock`、本项目，最后打印 `torch <版本> | cuda build <版本> | transformers 5.24.1` 并预下载 `Qwen/Qwen2.5-1.5B`。（12.6 只是 Runbook 里的示例值，不是 CARC 的实际驱动版本。）
- **运行元数据让结果可追溯。** 配置快照回答"这次到底用了什么超参"，`timings.tsv` 与 `summary.json` 里的墙钟秒数会把本节的估算替换为实测；SLURM 脚本里没有任何硬编码的用户路径（有测试检查），账户与分区是 `<project_id>`、`gpu` 占位符。
- **边界。** `BUNDLE_MANIFEST.txt` 在本机打包时记下 `git rev-parse HEAD`（不是 git 仓库则记 `unknown`），但云端解压出来的目录没有 `.git`，所以云端 `summary.json` 里的 `git_commit` 会是 null（该字段在 `pipeline_tools.py` 里靠 `git rev-parse` 取，取不到即为 null）。追溯要靠包内的 `BUNDLE_MANIFEST.txt` 加包的 SHA-256；前面说过，清单里的提交号不含未提交的改动。本项目也没有测试过同一配置两次运行是否逐位一致（bf16、多卡通信都可能带来非确定性），只应期望指标在随机波动范围内一致。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 锁定除 torch 外的全部包（本项目） | 版本可复现且能适配不同驱动 | torch 版本漂移无人管，要靠 smoke test 兜底 | 平台驱动各异 |
| 连 torch 一起锁 | 最大程度一致 | 换一台驱动不同的机器就装不上 | 固定在同一集群、同一镜像 |
| 只写宽松的 `requirements.txt` | 不会因为精确版本装不上而失败 | transformers 5.x 的 API 变化会让代码在云端报错 | 不推荐（仓库里保留它仅作回退） |
| 带哈希的锁文件（uv lock、conda-lock 等）或容器镜像 | 防篡改、包括系统库在内的完整一致 | 流程更重；本项目没有采用，也没有核实 CARC 对容器的支持 | 长期运行的团队项目 |

### 2.8.5 关键设计 (e)：上云前的 CPU smoke test

#### 做什么
`scripts/smoke_e2e.sh` 在 CPU 上、用随机初始化的小模型（`configs/sft_smoke.yaml`：`model.tiny: true`，最多 256 条样本，两个阶段各 1 epoch）和合成数据集，把**云端用的同一批脚本与数据契约**走一遍（差别：CPU 而非 GPU、随机初始化的小模型而非 Qwen 权重、`LAUNCHER=python` 单进程训练而非 `accelerate` 多卡启动、`train.cpu: true` 与 fp32 而非 bf16）：合成数据加 SID 表，`run_pipeline.sh`（SFT 表 -> 两阶段训练 -> 诊断 -> 两个 shard 的生成 -> 合并 -> 评测 val 与 test -> `summary.json`），验证产物，再跑第二遍并要求恰好 5 步被跳过（建表、训练、诊断、val、test；summary 每次重写）。

#### 输入与输出
- 输入：无（自带合成数据）；`SMOKE_SHARDS`（默认 2）、`KEEP_SMOKE=1`。脚本把 `CUDA_VISIBLE_DEVICES` 置空，保证不会占用 GPU。
- 输出：退出码，以及失败时保留的临时目录。`verify-run` 检查：所有训练阶段的目录都在、`timings.tsv` 含 train/diagnose/summary 以及每个 split 的 generate/merge/evaluate、候选文件每行恰好 K=10 个互不相同且在范围内的商品、候选的用户顺序与 `sft/<split>.parquet` 完全一致。

#### 为什么这样设计、好处是什么
- 一张 A100 一小时的成本远高于 CPU 上几分钟，而绝大多数"上云第一天的事故"（路径写错、依赖版本、分片合并顺序、续跑不生效、缺字段）与 GPU 无关，用小模型就能提前暴露。
- **用同一批脚本而不是另写一个测试流程**，smoke 通过就说明云端要跑的脚本在这套数据契约下没有逻辑错误（只限上面"没覆盖什么"之外的部分）；两个 shard 在 CPU 上也能覆盖"分片加合并"路径。
- **平台中立的检查必须放在上云之前。** 其中 `verify-run` 检查候选文件每行 K=10 个互不相同、编号在范围内，且用户顺序与 `sft/<split>.parquet` 完全一致，这些性质与硬件无关，在 CPU 上就能证明。
- 在云端装完环境后再跑一次（Runbook 写"约 1 到 2 分钟"，这是设计时的估计，本节没有复测），顺便验证环境（版本、写权限）。
- **具体例子（第二遍必须跳过 5 步）。** 第一遍结束后，脚本再执行一次同一条 `run_pipeline.sh`，并用 `grep -c -- '--- .*: skipped'` 数日志里的跳过行：建表、训练、诊断、`val`、`test` 共 5 行，`summary` 每次都重写所以不算；数出来不是 5 就以退出码 1 失败。这一步专门防"续跑不生效"。
- **它没覆盖什么：** GPU 与 bf16、真实的显存占用、`accelerate launch` 的多进程 DDP/NCCL（smoke 用的是单进程 `python` 启动，只有生成分片是 2 片）、真实 Qwen 权重与词表、1.5B 模型上 `B x K = 800` 条束的显存。这些只能靠上云后的前几十步观察。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| CPU 小模型端到端 smoke（本项目） | 免费、几分钟出结果（Runbook 的设计估计）、与云端同一批脚本 | 不测 GPU、显存、DDP、真实权重 | 每次上云前 |
| 只跑单元测试（`pytest tests/cloud`） | 更快、粒度细 | 脚本之间的衔接、真实文件格式没有被一起验证 | 日常开发 |
| 在 GPU 上用真实模型跑 1%的数据（金丝雀） | 能测出显存、速度、DDP 的真实问题 | 要花 GPU 时间和排队 | smoke 通过后，正式开跑前几十步观察即可近似达到同样效果 |
| 带 GPU 的持续集成 | 每次改动自动验证 | 要有 GPU runner，成本高 | 团队长期维护 |

### 2.8.6 三个平台怎么选

| | USC CARC（SLURM，8 x A100） | Google Colab（单张 A100） | 租卡（SSH 机器） |
|---|---|---|---|
| 排队 | 要排队，时长取决于集群负载 | 无队列，但 A100 有时分配不到 | 一般立即可用 |
| 并行度 | 最好：作业数组 8 个配置并行，或 8 卡 DDP | 单卡单会话 | 看租几张卡 |
| 会话限制 | 作业时限，不得超过分区上限，到点被杀 | 会断线或被回收；空闲会断开；需要保持浏览器标签页打开，后台执行要用 Colab 的付费选项（具体时长与规则未检索，见 Runbook 第 6 节） | 无，用 `tmux` 防断连 |
| 显存 | 40 GB 或 80 GB 都可能（实验矩阵要 80 GB，见 2.8.3） | 通常 40 GB，要用 `16 x 16`（估算峰值约 32 到 35 GB，已很紧） | 自选，建议 80 GB |
| 数据传输 | `scp` 上传约 27 MiB 的包；结果包不含权重，较小；权重（约 6 GB）只在需要时才拿 | 放 Google Drive；输出目录约需 20 GB 空闲空间 | `scp`；机器回收前必须先 `collect_results.sh` 并下载 |
| 续跑 | 重提同一命令 | 重启后重跑前几个单元再跑训练单元 | 重跑同一命令 |
| 费用 | 额度制 | 计算单元（你说额度充足） | 按小时，常见量级每 GPU 小时 1 到 2 美元（粗略，以当时报价为准） |

**建议。** 先在任意一张卡（Colab 最方便）上跑 `smoke_e2e.sh` 确认环境。正式训练首选 **CARC 作业数组**：一次拿到最终配方、学习率变体、消融和基线，且测试集纪律完整。如果只想要主结果，用 Colab 或租卡跑 `sft_warmup_full`（固定配方不调参，直接评 val 与 test 是合规的），但这样没有"学习率选择"这一步，Colab 的 stage 级续跑也意味着断线可能损失数小时。CARC 排队太久时，租一台 80 GB 卡的机器最省事。

### 2.8.7 需要你做的事（命令均摘自 `docs/CLOUD_RUNBOOK.md`）

1. **本机打包**（先把要上云的代码改动提交，再打包；现有的包是一次历史产物，要重打）：`scripts/cloud/pack_bundle.sh`，得到 `dist/genrec_cloud_bundle.tar.gz` 与 `.sha256`（缺文件会逐项说明）。
2. **选平台**，然后按下列之一操作：
   - **CARC**：`scp dist/genrec_cloud_bundle.tar.gz <user>@<carc-login-host>:<工作目录>/`；登录后 `tar xzf genrec_cloud_bundle.tar.gz && cd genrec_cloud`；`nvidia-smi` 在 GPU 节点确认驱动；`GENREC_ENV=$HOME/envs/genrec HF_HOME=$HOME/hf_cache TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/slurm/setup_env.sh`（`cu126` 只是例子，按驱动改）；`mkdir -p slurm_logs`；把三个 `.sbatch` 顶部的 `--account=<project_id>`、`--partition=gpu`、`--gres=gpu:a100:1` 换成你的（`sinfo -o "%P %G"` 查 GPU 类型字符串）；先在 GPU 节点验证：`srun --account=<project_id> --partition=gpu --gres=gpu:a100:1 --time=00:20:00 --pty bash`，然后 `source $GENREC_ENV/bin/activate && bash scripts/smoke_e2e.sh && nvidia-smi`；提交矩阵：`sbatch scripts/slurm/sft_sweep.sbatch`（需要 80 GB 卡；若只有 40 GB 卡，先按 2.8.3 的说明改矩阵文件）；或只跑最终配方 `sbatch scripts/slurm/sft_run.sbatch`（40 GB 卡加 `OVERRIDES="train.per_device_batch_size=16 train.grad_accum_steps=16"`）；扫描结束后 `python scripts/cloud/select_best.py`，把它打印的 `EVAL_SPLITS=test bash scripts/cloud/run_pipeline.sh ...` 原样执行。被杀后用同样命令重提。
   - **Colab**：运行时选 A100；包放 Drive 的 `MyDrive/genrec/`；打开 `notebooks/colab_sft.ipynb` 从上到下运行（40 GB 的参数 `train.per_device_batch_size=16 train.grad_accum_steps=16` 已写在里面，80 GB 改为 `64` 和 `4`）；断线后重跑前几个单元再跑训练单元。
   - **租卡**：`scp dist/genrec_cloud_bundle.tar.gz <user>@<host>:~/`；`tar xzf ... && cd genrec_cloud`；`GENREC_ENV=$HOME/envs/genrec TORCH_INDEX_URL=... bash scripts/slurm/setup_env.sh`；`source $HOME/envs/genrec/bin/activate && bash scripts/smoke_e2e.sh`；`tmux new -s genrec`，单卡 80 GB：`bash scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml`；8 卡：`NUM_GPUS=8 LAUNCHER=accelerate bash scripts/cloud/run_pipeline.sh configs/sft_warmup_full.yaml train.per_device_batch_size=32 train.grad_accum_steps=1`。
3. **把结果带回**：`scripts/cloud/collect_results.sh`，下载 `dist/genrec_results.tar.gz`，在本机仓库根目录 `tar xzf genrec_results.tar.gz`。
4. **记下**前几十步的速度与 `nvidia-smi` 显存，用它们替换 2.8.8 的估算。出现 OOM：减小 `train.per_device_batch_size`、同比例增大 `train.grad_accum_steps`，仍不够加 `model.gradient_checkpointing=true`（速度约慢 30%，估算）。

### 2.8.8 资源与时间估算（全部是估算，非实测）

数据：训练样本 259,983 条，平均历史 5.47 个商品（由 `docs/results/sft_stats.json` 的训练集历史长度直方图算得 5.468），提示长度约 `40 + 5 + 4 x 5.47 ≈ 67` token，最长 `40 + 5 + 4 x 20 = 125`。其中固定的 40（提示头）与 5（提示尾）是用本机 Qwen2.5 tokenizer 对 `src/genrec/sft/prompts.py` 的 plain 版式实数的，每个 SID 占 4 个 token。每条训练样本后面还跟 5 个目标 token（4 个 SID 加 eos），Runbook 的算式没有计入这 5 个（见表后说明）。

| 项目 | 算式 | 估算 |
|---|---|---|
| 全参数显存（与 batch 无关） | 1.54 B x (4 权重 + 4 梯度 + 8 Adam) B | 约 24.7 GB，另加 bf16 权重副本约 3 GB 与激活 |
| A100-80GB，单卡 batch 64 x 累积 4 | 24.7 + 3 + 激活 15 到 22 GB | 约 43 到 50 GB，可跑 |
| A100-40GB，batch 16 x 累积 16 | 24.7 + 3 + 激活 4 到 5 GB = 31.7 到 32.7 GB，Runbook 另留约 1 到 2 GB 给 CUDA 上下文与碎片 | 约 33 到 35 GB，很紧；OOM 则 8 x 32 或开 checkpointing |
| 每 epoch token 数 | 259,983 x 67 ≈ 17.4 M；padding 后约 1.5 到 1.8 倍 | 约 26 到 31 M |
| 每 epoch 全参数 FLOPs | 6 x 1.31 B（非 embedding 参数）x 28 M token | 约 2.2 x 10^17 |
| 每 epoch 时间 | 2.2 x 10^17 / (60 到 100 TFLOPs)：算得 37 到 61 分钟 | 约 40 到 65 分钟（Runbook 取整；计入 5 个目标 token 后上限约 75 分钟） |
| 单卡一个完整配置 | 预热 0.4 到 0.75 小时 + 全参数 4 x (0.67 到 1.08) 小时 + 诊断与 val/test 生成 | 约 3 到 5 小时（所以 sbatch 默认 12 小时留足余量） |
| 8 卡 DDP 一个配置 | 训练加速 6 到 7 倍；生成按卡分片 | 约 30 到 50 分钟 |
| 8 配置扫描 | 约 22 到 36 GPU 小时训练 + 约 2 小时生成与诊断 | 约 25 到 40 GPU 小时；8 卡并行墙钟约 3 到 5 小时 |
| 磁盘 | 每个 run 的 `stage_emb_warmup/`、`stage_full_sft/` 与 `last/`（`last/` 是最后一个 stage 的整份拷贝）各约 6.2 GB，共约 19 GB；HF 缓存约 3 GB | 8 配置约 150 GB 是**上限**（一阶段的消融与基线只有 2 份；LoRA 的 stage 同样存合并后的整模型）；跑完确认 `last/` 存在后可删 `stage_*`，但之后若再删 `metrics.json` 重训就要从头开始 |
| 费用 | 25 到 40 GPU 小时 x 每小时 1 到 2 美元（单价是 Runbook 的粗略量级，没有查过报价） | 约 25 到 80 美元（Runbook 写 30 到 80）；只跑最终配方 3 到 5 GPU 小时，算得约 3 到 10 美元（Runbook 写 5 到 10）。CARC 与 Colab 不按美元计 |

这些算式假设有效算力 60 到 100 TFLOPs（按 A100 的 bf16 标称峰值约 312 TFLOPs 折算是约 20% 到 32% 的利用率，Hugging Face eager 加 autocast 的常见水平；峰值与利用率都是假设或标称值，不是本项目测得值），并使用经验公式 `训练 FLOPs ≈ 6 x 参数量 x token 数`；`1.31 B` 是 1,543,714,304 个参数减去 `151,936 x 1,536 = 233,373,696` 个（共享的）embedding 参数的结果。

**已知偏差。** 表中 token 数沿用 Runbook，没有计入每条样本末尾的 5 个目标 token：计入后每条约 72 token，每 epoch 约 18.7 M（不含 padding），按同样的 1.5 到 1.8 倍 padding 约 28 到 34 M，时间与 GPU 小时各比表中数字高最多约 20%。padding 倍数本身也是估计，所以整张表只应当作量级参考。云端第一次运行后，`logs/timings.tsv` 与 `summary.json.step_seconds` 的实测秒数应替换这一整张表。

### 2.8.9 要带回什么，以及文档里等着填的格子

| 文档里待填的内容 | 来自哪个文件 | 状态 |
|---|---|---|
| 最终配方的完整验证集（50,985 条）HR@50 / NDCG@50（简历参考目标：1.03% 提升到 11.45%，不是实测） | `outputs/candidates/<run>/val.metrics.json` 与 `outputs/sft/<run>/summary.json` | 待云端训练后填入 |
| 测试集（50,985 条样本）HR@50（简历参考目标 10.15%，不是实测） | `outputs/candidates/<run>/test.metrics.json` | 待云端训练后填入 |
| 预测是否塌缩（teacher forcing 全对率、各层预测有效码数对目标有效码数、top-1 占比、KL） | `outputs/sft/<run>/diagnostics/diagnostics.json` | 待云端训练后填入 |
| 消融与基线对照（0 到 3 号只评 val，其中被选中者另评一次 test；4 到 7 号评 val 与 test） | 各 `summary.json`，`select_best.py` 的输出 | 待云端训练后填入 |
| 训练曲线与实测耗时 | `train_log.jsonl`、`metrics.json`、`logs/timings.tsv` | 待云端训练后填入 |
| 50 个合法且不重复的候选（交给下游排序模型） | `outputs/candidates/<run>/{val,test}.parquet` | 待云端训练后填入 |

`collect_results.sh` 打出的 `genrec_results.tar.gz` 包含以上全部（不含权重）；只有想在本机做推理或服务演示时才加 `INCLUDE_MODEL=<run名>`（约 6 GB）。把 JSON 放回 `docs/results/` 后，第 0 节的结果表与各模块节里的"待填"格由这些文件填入。任何没有出现在这些文件里的数字，文档都不会写。

### 2.8.10 本节引用（均取自已核实的研究文件）
- [Kong 等 2025, MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation, arXiv 2510.24431（技术报告，无 venue）](https://arxiv.org/abs/2510.24431)：借鉴开源 Qwen 加 SID 的 SFT 流程与超参量级（lr 3e-4、AdamW、cosine；其开源代码的全局 batch 为 1024，见 `oss-reference-implementations.md`），矩阵 3 号行据此向它靠拢；该文没有说明 LoRA 与全参数的取舍或 embedding 初始化，所以不据此论证这两点。
- [Liu 等 2025, OneRec-Think: In-Text Reasoning for Generative Recommendation, arXiv 2510.11639（页面无 venue）](https://arxiv.org/abs/2510.11639)：Token Warm-up（冻结主干、只训新 token embedding，lr 5e-4）加全参数阶段（lr 3e-4，开源基准设置）是本项目两阶段配方（矩阵 0 与 7 号行）最接近的已发表先例；它的学习率 5e-4 与 3e-4 也是"文献里学习率跨度很大"的又一个例子。
- [Chen 等 2026, Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation, arXiv 2604.02324（页面无 venue）](https://arxiv.org/abs/2604.02324)：均值初始化会让新 SID token 塌缩到近乎相同的低秩子空间，冻结主干只训新行的预热阶段能改善。借鉴的是"新 token 行需要先单独训练"这一思路，矩阵 4、5 号行（去掉预热阶段）检验的就是它在本数据上是否成立；注意矩阵里没有 `sid_init: mean` 的行，所以 GTI 关于"均值初始化会塌缩"的具体论断本项目并没有直接检验。其自身设置前后不一致（研究笔记记录），所以只引用这两点。
- [Zheng 等 2024, Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation (LC-Rec), ICDE 2024](https://arxiv.org/abs/2311.09049)：在词表末尾追加索引 token 做微调，其学习率 5e-5（7B、batch 128）与 MiniOneRec 相差约 6 倍，是"学习率必须在验证集上选"的依据。
- [Bao 等 2023, TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation, RecSys 2023](https://arxiv.org/abs/2305.00447) 与 [Hu 等 2021, LoRA: Low-Rank Adaptation of Large Language Models, arXiv 2106.09685（页面无 venue）](https://arxiv.org/abs/2106.09685)：TALLRec 借鉴其"LoRA 风格指令微调作为大模型推荐基线"，LoRA 借鉴低秩适配器的定义（冻结原权重加低秩更新），对应矩阵 6 号行。
- [Biderman 等 2024, LoRA Learns Less and Forgets Less, TMLR 2024](https://arxiv.org/abs/2405.09673)：在代码与数学任务的标准低秩设置下 LoRA 不如全参数微调（该文不是推荐任务，只是间接参考）；本项目没有找到直接测量"新 token 很多时 LoRA 吃力"的论文，6 号行的结果要自己测，且 6 号行还把 SID 行冻结了（见 2.8.3 的说明）。
- [Yang 等 2024, Qwen2.5 Technical Report, arXiv 2412.15115（页面无 venue）](https://arxiv.org/abs/2412.15115)：1.5B 的配置（28 层、embedding 与输出头共享）是 2.8.8 显存与 FLOPs 算术的结构依据；具体参数量 1,543,714,304 与 embedding 形状 `151,936 x 1,536` 来自研究笔记 `installed-library-apis.md` 对本机 Qwen2.5-1.5B 配置文件的核对，而不是该论文的表。
- 没有直接文献支撑、属于本项目自己的工程设计：本机/云端切分与最小数据包、"输出存在即跳过"的驱动、作业数组加验证集选择加测试集只碰一次的流程、CPU smoke test。分布式数据并行、SLURM 作业数组与 Colab 的做法没有在研究文件里核实到文献，所以本节不加引用，只引用已安装库 `accelerate` 的源码核对与本仓库的结构测试。
