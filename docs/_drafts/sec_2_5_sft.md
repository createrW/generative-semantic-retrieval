## 2.5 LLM 微调：770 个 SID token、embedding 预热 + 全参数 SFT、诊断工具

**先建立直觉。** 到这一步，每个商品已经有了一张 4 个 token 的"身份证"（SID）。大模型 Qwen2.5-1.5B 的词表里没有这 770 种新字，所以要做三件事：（1）把用户历史写成一句"由 SID 组成的话"，并让模型续写下一个商品的 4 个 token；（2）给 770 个新字各发一个初始向量，而且要保证它们一开始"长得不一样"；（3）先只训练这 770 个向量让模型"认字"，再放开全部参数让模型"学造句"。另外还有一套诊断工具，用来回答"模型是不是只会猜几个热门码"。对应图见 ![图 10 Prompt 版式、真实 token id 与损失位置](figures/fig10_prompt_and_tokens.svg) 与 ![图 11 两阶段微调](figures/fig11_two_stage_sft.svg)。

代码入口：`genrec.sft.build_dataset`（样本表）、`genrec.sft.prompts`（唯一的 prompt 构造器）、`genrec.sid.vocab`（token 合同）、`genrec.sft.model_init`（注册、重初始化、每阶段可训练参数）、`genrec.sft.train`（`accelerate` 训练循环）、`genrec.sft.diagnose`（诊断）、`genrec.sft.loading`（保存/加载并带运行元数据）。配置见 `configs/sft_*.yaml`，云端矩阵见 `scripts/slurm/sweep_matrix.txt`。

**本节的数字状态（先说清楚）。** 样本数、token 数、id 区间都是从文件或代码读出的确定值。所有 Qwen2.5-1.5B 的训练与召回结果都要等云端训练，下表列出它们将写进哪个文件；"简历参考目标"来自项目说明，不是我们测出来的。

| 指标 | 本地实测 | 云端训练后填入 | 简历参考目标（不是实测） |
|---|---|---|---|
| 完整验证集生成式召回 HR@50：无预热基线 → 预热 + 全参数 SFT | 无 | 待云端训练后填入（见 `outputs/candidates/<run>/val.metrics.json`） | 1.03% → 11.45% |
| 测试集 HR@50（50,985 条） | 无 | 待云端训练后填入（见 `outputs/candidates/<run>/test.metrics.json`） | 10.15% |
| 训练损失与验证子集 teacher forcing 指标 | 无 | 待云端训练后填入（见 `outputs/sft/<run>/summary.json`、`metrics.json`、`train_log.jsonl`） | 无 |
| 本地小解码器基线（7 号设计） | 见 2.5.7 的占位块 | 无 | 无 |

超参数（学习率、轮数、batch）全部是**假设**：参考 MiniOneRec（全参数 Qwen2.5，lr 3e-4，batch 1024，见 [Kong 2025]）与 LC-Rec（全参数 LLaMA-7B，lr 5e-5，batch 128，见 [Zheng 2024]），两者相差约 6 倍，所以学习率必须在验证集上扫，不能照抄。

---

### 2.5.1 关键设计 (1)：训练样本——每个用户的每个位置都是一条样本

#### 做什么
把每个用户按时间排好的商品序列 `s[0..n-1]` 切成三类样本（规则在 `genrec.data.splits`，`build_dataset` 只调用它）：
- 训练：`t = 1..n-3`，历史 = `s[:t]` 的最近 20 个，目标 = `s[t]`，每个用户产生 `n-3` 条；
- 验证：历史 = `s[:n-2]` 的最近 20 个，目标 = `s[n-2]`，每人 1 条；
- 测试：历史 = `s[:n-1]` 的最近 20 个，目标 = `s[n-1]`，每人 1 条。

**真实例子**（`data/sft/*.parquet` 的 0 号用户）：他共有 11 次交互（`n = 11`）。训练表里有 8 条（历史长度 1, 2, ..., 8，目标依次是商品 4651、38、1633、3814、6181、17005、7779、6788）；验证样本的历史是前 9 个商品，目标是商品 12218；测试样本的历史是前 10 个（含验证目标 12218），目标是商品 23689。

#### 输入与输出
- 输入：`processed/sequences.parquet`（每个用户一个按时间排序的 `item_idx` 数组）。
- 输出：`sft/{train,val,test}.parquet`，列为 `user_idx:int32`、`history:list<int32>`（最旧在前，最多 20 个）、`target:int32`；以及 `sft/stats.json`。实测：训练 259,983 条，验证 50,985 条，测试 50,985 条（`data/sft/stats.json`，副本 `docs/results/sft_stats.json`）。构建器会断言 `训练条数 == 交互数 - 3 x 用户数`，即 412,938 - 3 x 50,985 = 259,983，对不上就报错。

#### 为什么这样设计、好处是什么
- **每个位置都用上。** 平均每个用户贡献约 5.1 条训练样本（259,983 / 50,985），比"只用最后一次"（50,985 条）多约 5 倍训练信号；这也是 LC-Rec 的做法（每个前缀位置 `i >= 1` 都是一条样本，见 [Zheng 2024]，细节来自 `oss-reference-implementations.md` 1.4 节对其 `data.py` 的核对）。
- **留一法，没有泄漏。** 训练样本的输入和目标都只来自 `s[:-2]`，验证目标那一次交互 `s[n-2]` 和测试目标那一次交互 `s[n-1]` 从不出现在任何训练样本里（同一个商品 id 当然可能在别的位置出现过，被排除的是"这一次交互"）；验证样本的历史不含验证目标，测试样本的历史才包含它（上线时验证目标已经是已知行为）。`tests/sft/test_build_dataset.py` 在合成数据上检查了样本数公式、历史是时间顺序的前缀、验证/测试的历史与目标。
- **历史截断到 20。** 一个商品占 4 个 token，20 个商品是 80 个 token，整条 prompt 约 125 个 token（见 2.5.2），训练和推理成本可控。历史长度分布很偏短（`data/sft/stats.json`）：训练样本里历史长度为 1、2 的各有 50,985 条，达到 20 个商品上限的只有 16,371 条；验证样本最短历史 3，测试最短 4（5-core 保证每人至少 5 次交互）。
- **诚实的局限。** 这是"每用户留一"，不是全局时间切点：别的用户在较晚时间的交互仍可能出现在训练集里。这是推荐文献里常见的协议，但与严格的线上时间切分不同。另外长序列用户贡献更多样本，模型会更偏向活跃用户。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 每个位置一条样本（本项目；LC-Rec 同） | 训练信号最多；覆盖短历史（冷启动） | 样本高度重叠（同一用户的相邻样本几乎相同）；偏向长序列用户 | 数据量不大、要最大化监督 |
| 只用每人最后一个训练目标 | 样本独立、训练快 | 只剩 50,985 条，浪费大量信号 | 做快速冒烟或算力极紧 |
| 随机截断窗口 / 数据增强 | 缓解重叠，增加历史长度多样性 | 实现复杂，收益没有在本数据上验证 | 序列很长且模型过拟合时 |
| 一条序列只前向一次，监督其中每个商品的 4 个 token（普通语言模型式） | 省算力：一次前向得到所有位置的监督 | 历史里的 SID 也要被预测，会占用容量；与本项目"只监督目标"的做法不同，也没有在本数据上比较（类似 [Shi 2024] 的"在 prompt 上也算损失"，见 2.5.4） | 算力紧、想榨取每条序列信号时 |
| 加入辅助任务（SID <-> 标题对齐、多任务） | LC-Rec / MiniOneRec 都用；帮助 token 学到语义 | 本项目没做，实验矩阵里没有，不知道在本数据上收益多大 | 作为后续工作（见 3.3） |

---

### 2.5.2 关键设计 (2)：Prompt——一个构造器，基座模型，纯文本版式

#### 做什么
`PromptBuilder` 把"历史商品 id 列表"变成模型输入的 token id 列表。基座检查点 `Qwen/Qwen2.5-1.5B` 用 plain 版式：

```
{任务说明}\n\n### History:\n{商品1的4个SID token}...{商品T的4个SID token}\n### Next item:\n{目标4个SID token}{eos}
```

任务说明是一句英文（"You are a recommender system. ... Predict the semantic ID of the next item."）。头部（任务说明 + `### History:\n`）实测 40 个 token，尾部（`\n### Next item:\n`）5 个 token，所以 prompt 长度是 `45 + 4T`，`T = 20` 时 125；再加 5 个目标 token（4 个 SID + eos）。ChatML 版式（`<|im_start|>system ... <|im_start|>assistant`）作为 `data.prompt_style: chatml` 选项保留，给 Instruct 检查点用，本项目默认不用。

**真实例子**（0 号用户的验证样本，只显示最近 3 个历史商品）：

```
You are a recommender system. ... Predict the semantic ID of the next item.

### History:
<a_68><b_224><c_218><d_0><a_210><b_220><c_39><d_0><a_197><b_165><c_237><d_0>
### Next item:
<a_228><b_36><c_144><d_0><|endoftext|>
```

这条样本完整的 9 个历史商品时：`40 + 4 x 9 + 5 = 81` 个 prompt token，加 5 个目标 token 共 86 个 token（运行 `PromptBuilder` 实测）。目标的 5 个 id 是 `[151893, 151957, 152321, 152433, 151643]`，对应 `a_228, b_36, c_144, d_0, <|endoftext|>`。

#### 输入与输出
- 输入：历史商品 `item_idx` 列表、目标商品 `item_idx`（只在训练/评估时有）、`sid_token_ids [25847, 4]`（`sid.npy` 经 `sid_to_token_ids` 换成 token id）、运行元数据 `genrec_meta.json`（`prompt_style`、`max_history`、`system_prompt`）。
- 输出：`prompt_ids`（整数列表）与 `target_ids`（4 个 SID id + eos id）。训练时 `input_ids = prompt_ids + target_ids`，`labels` 在 prompt 上是 -100。

#### 为什么这样设计、好处是什么
- **从 id 列表拼接，不对每条样本调用分词器。** 实测发现 Qwen 分词器遇到 `"hello <a_1>"` 会把空格变成单独的 token，文本里再出现 SID 时切分依赖上下文。头和尾各分词一次，SID 用查表得到 id，每个边界都是已注册的 added token，所以"分段编码 = 整串编码"（`tests/sft/test_prompts.py` 在真实 Qwen 分词器上验证）。好处：训练与推理逐位一致，速度快（26 万条样本不做分词）。
- **一个构造器供训练、诊断、推理、服务共用。** 所有组件都通过 `build_prompt_builder(tokenizer, sid_token_ids, meta)` 构造，`meta` 随检查点保存。这样推理端不可能悄悄用了和训练不同的 prompt（这类"训练推理不一致"是最难查的 bug 之一）。
- **用基座而不是 Instruct。** 依据 `installed-library-apis.md` 第 B 节的核对：（1）Instruct 的 `generation_config` 默认带采样和重复惩罚，若不显式关掉，约束 beam search 会变成采样（MiniOneRec 文档里也记录了这个坑，并建议改用基座）；（2）`<|im_start|>`、`<|im_end|>` 这两个 ChatML 标记的向量范数只有 0.41–0.43，与未训练的填充行同量级，说明它们在 1.5B 里训练得很弱（这只是对范数的观察，没有评估对下游的影响）；（3）下一商品预测不需要聊天先验。项目说明里写的也是 Qwen2.5-1.5B。
- **用 plain 而不是 ChatML。** 与（2）同理，少依赖两个弱标记；`### History:` / `### Next item:` 这两个小标题是我们自己取的；LC-Rec 与 MiniOneRec 用的也是 `###` 分节风格，但标题是 `### Instruction` / `### Response`、`### User Input` / `### Response`（见 `oss-reference-implementations.md`），所以我们只借了"用 `###` 分节"这一形式。注意：我们没有在本数据上对比过 plain 与 ChatML，这一选择是基于上述核对做出的，不是实验结论。
- **eos 用模型自己的。** 基座是 `<|endoftext|>`（151643），目标末尾带 eos 只用于训练；推理时每个 SID 固定 4 个 token、前缀树第 4 层必然终止，所以不使用 eos（见 2.6）。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| plain 版式 + 基座（本项目） | 没有弱标记；预训练里没有聊天先验的干扰；eos 简单 | 与已发表的 Instruct 配方（MiniOneRec）不完全一致；没有现成的对比实验 | 任务不是对话，要全参数微调 |
| ChatML 版式 + Instruct | 与 MiniOneRec 对齐，可直接对照；保留指令遵循 | 弱标记；`generation_config` 带采样，易踩坑；有聊天先验 | 要复现 MiniOneRec 或之后要保留对话能力 |
| 每条样本随机选一种指令模板（LC-Rec 有 17 种） | 提升指令多样性，利于多任务 | 本项目只有一个任务，多样性无用，还让 token 数变化 | 同时训练多种任务时 |
| 把整条 prompt 当字符串交给分词器 | 实现最短 | 慢；空格边界 token 依赖上下文，训练/推理可能不一致 | 原型阶段 |
| 去掉任务说明（只留 SID） | 更短 | 失去基座模型的"任务提示"；对从零训练的小模型反而是好选择（见 2.5.7） | 从零训练、不需要读英文 |

---

### 2.5.3 关键设计 (3)：770 个原子 token，以及"填充行"问题

#### 做什么
- 把 770 个字符串 `<a_0>..<a_255>`、`<b_0>..<b_255>`、`<c_0>..<c_255>`、`<d_0>`、`<d_1>` 注册进分词器（`register_sid_tokens`）。它们是**非特殊的 added token**：不会被切分，`decode` 默认保留它们。id 连续且层间不重叠：`<a_i> = 151665 + i`、`<b_i> = 151921 + i`、`<c_i> = 152177 + i`、`<d_0>, <d_1> = 152433, 152434`，即 151665..152434，共 770 个，注册函数会逐一校验。
- 把词向量矩阵补到 152,435 行，并**重新初始化这 770 行**（`model.sid_init`）：`gaussian`（默认）= 对每个维度用原词表（行 0..151664）的均值 μ 和标准差 σ，取 `μ + σ·ε`（`ε` 为标准高斯噪声）；`mean` = μ 加 0.01σ 的噪声；`keep` = 不动（朴素基线用）。

**这里有一个已核实的发现（不是推测）。** Qwen2.5-1.5B 的配置里 `vocab_size = 151936`，但分词器长度 `len(tokenizer) = 151665`，所以矩阵里本来就有 151936 - 151665 = 271 行"多余行"。直接读取检查点文件中这些行（`installed-library-apis.md` B 节）：基座检查点里行 151665..151935 的范数约 0.414（Instruct 为 0.425），正常文本行约 1.02；逐元素标准差约 0.011（正常约 0.026）；271 行里只有 19 种不同的行。也就是说它们是**没有训练过、范数只有正常行 0.4 倍左右、几乎相同的填充行**（271 行里只有 19 种不同的取值；"几乎相同"是研究文件对这 19 种之间差异的概括，我们没有逐对量化）。而 `resize_token_embeddings` 只会新建 151936 行以上的行（再补 499 行到 152,435），**不会碰这 271 行**。我们的 SID id 从 151665 开始，于是前 271 个 SID token（`a_0..a_255` 和 `b_0..b_14`）如果不重新初始化，一开始就只有 19 种取值的几乎相同的向量，模型很难靠起点区分它们，只能靠训练信号把它们拉开。

**一个具体例子。** 0 号用户的验证目标商品 12218 的 SID 是 `(228, 36, 144, 0)`，对应 token id `[151893, 151957, 152321, 152433]`（`151665 + 228`、`151921 + 36`、`152177 + 144`、`768 + 151665`）。其中第一个 token `a_228`（151893）落在 151665..151935 的填充区，不重新初始化就是那 19 种取值之一；第二个 `b_36`（151957）≥ 151936，是 `resize` 新建的行，默认按旧行的均值与协方差正态采样得到（见下一段，实际上几乎等于均值）；后两个同样是新建行。

这是一个"预测只集中在少数码"的**具体、可复现的候选机制**：在朴素做法（`keep`）下，第一层（`a`）的 256 个码起点全是填充行，其余层的起点（见下）也几乎相同，所以并不只有 `a` 层有问题。但要强调：我们核实的是"起点几乎相同"这件事，**它是否真的是简历里那个坍缩的原因，要等云端的朴素基线（`sft_naive_keep_init`）跑完才知道**，见 2.5.5。其余 499 行（行号 ≥ 151936：`b_15..b_255`、整个 `c` 层和 `d` 层）位于新建区间，由 `resize_token_embeddings` 默认的均值/协方差正态采样得到。**注意这个"默认采样"的真实含义**：已安装 transformers 5.24.1 的实现（`modeling_utils.py` 的 `_init_added_embeddings_weights_with_mean`）把协方差乘以 `1e-9` 再采样（协方差不是正定时直接复制均值），所以新行几乎就是旧行的均值，彼此几乎相同。我们在一个小模型上运行核对过这一点（见 2.5.7），对真实 Qwen 权重没有测过（研究文件里只在随机小模型上看过，不具代表性）。

#### 输入与输出
- 输入：Qwen 分词器与模型；SID 合同（`genrec.sid.vocab`：`LEVEL_SIZES = (256, 256, 256, 2)`、`LEVEL_OFFSETS = (0, 256, 512, 768)`）；`sid_init` 选项与随机种子。
- 输出：`sid_token_start = 151665`；词向量矩阵 `[152435, 1536]`（输出头与它共享权重，Qwen2.5-1.5B 的 `tie_word_embeddings = true`，见 [Yang 2024]）；检查点里保存的分词器能把 `<a_1><b_2><c_3><d_0>` 编成 `[151666, 151923, 152180, 152433]`。

#### 为什么这样设计、好处是什么
- **每个码一个原子 token。** 一个商品恰好 4 次解码，每层的 token 是连续 id 片段，所以第 t 步只需切一个片段再叠前缀树掩码（2.6）；每层有干净的"码频率"可以统计（2.5.6 的诊断依赖这一点）。LC-Rec、MiniOneRec、OneRec-Think 都把 RQ 码作为新 token 追加到词表（[Zheng 2024]、[Kong 2025]、[Liu 2025]）。
- **非特殊 token。** 若标成特殊 token，`skip_special_tokens=True` 会把它们解码成空串；非特殊则保留，且不会扰动原有的特殊 token 集合。
- **全部重新初始化。** 填充行问题之外，从 Hewitt 的分析可知，把新行设成旧词向量的均值能让 KL(旧 || 新) 约为 `log(1 + 1/n)`，不扰动预训练模型（[Hewitt 2021]；Hugging Face 的 `mean_resizing=True` 实现的是它的"按均值与协方差采样"变体，见 [HF 文档]；Hewitt 自己也指出一旦加了噪声，这个界就不再严格成立）。我们取"逐维均值 + 逐维标准差的高斯"，是在"不扰动"与"各行互不相同"之间折中：噪声让 770 行互相区分，σ 与真实行同量级，所以范数不会离谱。**需要如实说明**：这与 HF 默认的"完整协方差正态"不同（我们用对角协方差），这一具体做法没有文献直接对应，是本项目自己的选择；它也没有语义内容，两篇 2026 年工作指出随机初始化的 SID 向量会按流行度而不是语义组织（[Loveland 2026]），均值初始化会塌到近似同一子空间（[Chen 2026]）。这正是阶段 1 预热存在的理由，也是"语义/质心初始化"作为后续工作的理由。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 770 个原子 token + 逐维高斯重初始化（本项目） | 每步固定 4 次解码；干净的逐层统计；起点互不相同 | 没有语义；新向量全靠训练；高斯的尺度是我们的选择 | 数据量中等（26 万条）、不想引入额外语义数据 |
| 沿用 `resize` 默认值（`keep`；LC-Rec 的开源代码就是 `add_tokens` + `resize_token_embeddings` 且不自定义初始化，两篇论文正文都没写初始化） | 零代码 | 在 Qwen2.5 上前 271 个 token 起点是填充行（本节发现，LC-Rec 用 LLaMA，我们没有核对其嵌入矩阵是否也有多余行；MiniOneRec 用 Qwen2.5，是否受影响我们没有核对）；其余行几乎等于均值 | 只作为朴素基线，用来复现坍缩 |
| 均值初始化（`mean`，`resize` 的默认行为在实践中也接近它） | 对预训练模型"最无害"（Hewitt） | 770 个向量几乎相同，只能靠训练信号打破对称（[Chen 2026] 报告其塌缩） | 新 token 很少、且有预热 |
| 语义初始化（从标题文本、质心或 GTI 式"落地"阶段，[Chen 2026]、[Loveland 2026]） | 向量一开始就有语义，缓解流行度偏置 | 需要标题-SID 配对数据或额外阶段；本项目未实现，也没有对比 | 后续工作；新 token 多、语义重要时 |
| 把 SID 写成文本字符（数字或 BPE 片段，对应 [Tay 2022] 讨论的"结构化字符串标识符"） | 不改词表、没有冷启动向量 | 步数不固定；一个码可能被 BPE 切开；前缀树是不规则路径；没有逐层码统计 | 不允许改词表的场景 |
| 每个商品一个原子 token（25,847 个新行，对应 [Tay 2022] 的"原子标识符"） | 只需解码 1 步；不需要量化器 | 新行多约 33.6 倍（25,847 / 770）；平均每个商品只作为训练目标出现约 10 次（259,983 / 25,847 ≈ 10.06，长尾商品更少），各商品向量彼此没有共享结构，冷门商品的向量几乎学不到（这是按计数的推断，没有实验） | 商品数很少、或商品之间没有可共享的语义时 |
| 用 PEFT 的 `trainable_token_indices` 只训这 770 行（[PEFT 文档]） | 只存一个小的增量，适配 LoRA | 本项目全参数训练，用不上；LoRA 基线反而故意不用，见 2.5.5 | 想在 LoRA 里公平地训练新 token 时 |

---

### 2.5.4 关键设计 (4)：两阶段训练——先"认字"，再"造句"

#### 做什么
**阶段 1 `emb_warmup`**：骨干冻结，只更新 770 个 SID 向量。实现：把所有参数设为不可训练，只放开词向量矩阵，并给它的梯度挂一个"行掩码"钩子 `grad * mask`（`mask` 在 770 个 SID 行上为 1，其余为 0）；该参数组 weight decay = 0，所以梯度为 0 的行得到恰好为 0 的更新（AdamW 的动量也一直是 0），原词表行逐位不变。输出头与词向量共享同一个矩阵，所以同一个钩子也把输出端的梯度屏蔽掉：这 770 行同时是输入向量和输出分类器。学习率 1e-3，1 个 epoch，5% 线性预热 + 余弦衰减。

**阶段 2 `full_sft`**：全部参数可训练，从阶段 1 的模型继续，学习率 1e-4，4 个 epoch，3% 预热 + 余弦衰减，weight decay 0.01（偏置、归一化权重与词向量组为 0），梯度裁剪 1.0。

**损失只算目标的 5 个位置**（4 个 SID + eos）。批内**左填充**，所以目标永远是每行最后 5 个位置；调用模型时传 `logits_to_keep=6`，只算最后 6 个位置的 logits（第 6 个丢掉），自己对这 5 个位置求交叉熵，不传 `labels`；显式传 `position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)`。原因：`accelerate` 包装后的模型返回 fp32 logits，若算完整的 `[B, T, 152k]`，`B = 64`、`T = 130`（最长样本：125 个 prompt token + 5 个目标 token）时单这一个张量就约 5.1 GB（`64 x 130 x 152,435 x 4` 字节，算术估算），而只保留 6 个位置只有约 0.23 GB（`64 x 6 x 152,435 x 4`）。测试 `test_target_loss_equals_standard_shifted_cross_entropy` 确认它与标准移位交叉熵相等。

**一个具体例子（0 号用户的验证样本，2.5.2）。** 它共 86 个 token（81 个 prompt + 5 个目标）。把它放进一个批次并左填充后，它仍然贴着右边：最后 5 个位置是 `a_228 b_36 c_144 d_0 <|endoftext|>`。模型只返回最后 6 个位置的 logits：第 1 个位置（紧挨 `### Next item:\n` 的最后一个 token）预测 `a_228`，第 2 个预测 `b_36`，……，第 5 个预测 `<|endoftext|>`，第 6 个（`<|endoftext|>` 之后）没有标准答案，丢掉。前 5 个 logits 与 5 个目标 id 做交叉熵，再对批内所有样本取平均。注意：日志里的 `loss` 是这 5 个位置的平均，其中 `d` 层（几乎总是 `d_0`）和 `eos` 很容易预测，预期会把平均值拉低；要比较各层难度，应看 `acc_a..acc_d` 与诊断里的 `gold_nll`（2.5.6），而不是只看总损失。这是按设计做的预期，不是实测。

**accelerate 细节**：`Accelerator(mixed_precision="bf16", gradient_accumulation_steps=4)`，权重保持 fp32、前向在 bf16 autocast 下；`acc.accumulate` + `acc.backward`（它自己除以累积步数）；只在 `acc.sync_gradients` 时裁剪；学习率调度器**手动**每个优化步长走一次，不交给 `prepare`（否则 `AcceleratedScheduler` 会每步走 `num_processes` 次）；评估用 `gather_for_metrics` 去重；保存时 `unwrap_model` 且只在主进程写 Hugging Face 格式。有效 batch 256：单卡 64 x 累积 4，8 卡 DDP 则每卡 32 x 累积 1。每个阶段结束写 `stage_<name>/`，元数据文件最后写，据此做**阶段级断点续跑**（找到完整阶段就直接加载）；最后复制成 `last/`，并写 `metrics.json`、`train_log.jsonl`。验证子集（固定 2000 条）每 500 个优化步做一次 teacher forcing 评估。

**规模估算（按代码公式的算术）**：单卡时每个 epoch 有 `ceil(ceil(259,983 / 64) / 4) = 1,016` 个优化步，所以阶段 1 约 1,016 步（预热约 51 步），阶段 2 约 4,064 步（预热约 122 步）。显存：Qwen2.5-1.5B 约 1.54 B 参数（1,543,714,304），全参数训练的 fp32 权重 + 梯度 + 两个 Adam 动量约 `1.54 B x 4 字节 x 4 ≈ 24 GB`，激活不计在内，这是估算不是实测；DDP 每张卡各存一份完整副本。阶段 1 的优化器仍持有整个词向量矩阵（`152,435 x 1,536 = 234,140,160` 个值，两个动量约 2 GB），但真正被更新的只有 `770 x 1,536 = 1,182,720` 个值。

#### 输入与输出
- 输入：`sft/train.parquet`、`sid.npy`、基座检查点、`configs/sft_warmup_full.yaml`（阶段列表、学习率、batch 等）。
- 输出：`outputs/sft/<run>/stage_emb_warmup/`、`stage_full_sft/`、`last/`（Hugging Face 格式 + 分词器 + `genrec_meta.json`）、`train_log.jsonl`、`metrics.json`；阶段 1/2 的最终验证子集 teacher forcing 指标（`loss`、`acc_a..acc_d`、`acc_all4`）。真实 Qwen 的数值待云端训练后填入（见 `outputs/sft/<run>/summary.json`）。

#### 为什么这样设计、好处是什么
- **为什么先预热。** 770 行是新长出来的"随机头"，直接全参数训练时，噪声很大的新行会给骨干送去很大且误导的梯度，扭曲预训练特征。这与 LP-FT 的论证一致：先只拟合新的线性头，再整体微调，在 10 个分布漂移数据集上比直接全量微调约好 1%（分布内）和 10%（分布外）（[Kumar 2022]）；LLaVA 的第一阶段只训练投影层（[Liu 2023]）；对 SID 最直接的先例是 OneRec-Think 的 Token Warm-up：冻结骨干、只训新 token 向量（lr 5e-4），再全参数（lr 3e-4）（[Liu 2025]）；MiniOneRec 提供了 `freeze_LLM` 梯度掩码模式，但是作为**备选而不是前置阶段**（[Kong 2025]）；GTI 报告"冻结骨干先只训新行，再 SFT"的结果更好（[Chen 2026]；但它的冻结阶段用的是文本到 SID 的配对数据，我们的预热直接用下一商品预测数据，两者不是同一件事，所以这只是同类做法的旁证）。ULMFiT 的"逐层解冻"是它们的概念祖先，我们只用最粗的两档（[Howard 2018]）。
- **为什么阶段 1 学习率高（1e-3）。** 新行起点离"有意义的位置"远，而且只有 770 行在动，可以放心用大步长；这是**假设**，OneRec-Think 用 5e-4。要小心：AdamW 每步每个元素的更新量上限约等于当前学习率，最坏情况下 1,016 步累积下来可以把行的范数推到远超真实行的约 1.0（这是上界推理，不是观测），所以诊断里要看 SID 行的范数是否失控（2.5.6）。
- **为什么阶段 2 用全参数而不是 LoRA。** 任务是一门"新语言"（770 个新符号，下一商品靠协同信号查表），而不是给已有能力加个小开关。"LoRA Learns Less and Forgets Less"在代码和数学上发现常见低秩设置下 LoRA 不如全参数，全参数学到的扰动秩高 10–100 倍（[Biderman 2024]）；OneRec-Think 在开源基准上也是全参数。**但是**没有论文专门检验"LoRA 在需要学很多新 token 时表现差"，这只是假设，由我们自己的 LoRA 基线检验（2.5.5）。
- **为什么只在 5 个目标位置算损失。** LC-Rec 的损失只对回复 token 求负对数似然（[Zheng 2024]）；"Instruction Tuning With Loss Over Instructions"指出，当 prompt 很长、数据很少时，把 prompt 也算进损失有时更好（[Shi 2024]），我们的 prompt 长（约 125 个 token）、答案只有 4 个 token，这个情形部分适用，所以"在历史上也算损失"是值得做的消融，而不是默认。左填充 + 只取最后 6 个位置，是本项目为省显存做的工程选择，没有文献对应。
- **优化器与调度。** AdamW（[Loshchilov 2019]）、余弦退火（[Loshchilov 2017]，我们只用单个周期，不重启）、线性预热（[Goyal 2017]）。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 预热 770 行 → 全参数 SFT（本项目） | 骨干稳定地接上新词；先验上对应已发表的两阶段做法 | 多一个阶段；预热学习率是我们的假设；在本数据上的收益**未实测** | 新 token 多、新行起点差 |
| 直接全参数 SFT，无预热（MiniOneRec / LC-Rec 的默认） | 最简单 | 新行噪声大，可能扭曲骨干；可能出现坍缩（待基线验证） | 已有较好的新行初始化 |
| 语义/质心初始化代替预热（[Loveland 2026]） | 不需要额外阶段 | 要标题-SID 配对或额外数据；本项目未实现 | 有可用的文本-SID 对齐数据 |
| LoRA（+ 词向量冻结或 `trainable_token_indices`） | 显存小（估计本地 6 GB 显卡可跑，未实测）、检查点小、遗忘少 | 容量低；冻结的随机 SID 向量让它先天吃亏；PEFT 的 `modules_to_save` 默认会破坏权重共享 | 显存不足；要保留原有文本能力 |
| 只训练词向量（预热当全部训练） | 最便宜 | 上限最低，本项目作为 `sft_warmup_only` 消融测量 | 只想测词向量能走多远 |
| 单阶段、更长的全参数训练 | 流程最短 | 无法区分"新行没学好"和"骨干没学好" | 有强先验 |
| 全序列 logits + 标准 `labels` | 实现最直接 | 显存大（最长样本约 5.1 GB 一个 fp32 张量，算术估算） | 小词表、短序列 |
| DeepSpeed ZeRO / FSDP 分片（LC-Rec 在 7B 上用 ZeRO-3） | 可训更大模型 | 配置复杂；1.5B 在 A100 上用不着 | 7B 以上或显存吃紧时 |

---

### 2.5.5 关键设计 (5)：基线与实验矩阵——每个对照隔离一件事

#### 做什么
云端用 `scripts/slurm/sweep_matrix.txt`（每行一个作业，用 SLURM 数组分到各 GPU）跑 8 个配置。前 4 个是最终配方的候选，只评估验证集；`scripts/cloud/select_best.py` 按验证 HR@50 选出最优，再打印"只对这一个跑测试集"的命令，所以测试集只被碰一次。后 4 个是基线/消融，不参与选择，验证和测试都评估。

| # | 配置 | 与最终配方的差别 | 它隔离什么 |
|---|---|---|---|
| 0 | `sft_warmup_full`（最终配方） | 阶段 2 lr 1e-4 | 参照 |
| 1 | 同上，阶段 2 lr 5e-5 | 只改学习率 | 学习率敏感性（偏低） |
| 2 | 同上，阶段 2 lr 2e-4 | 只改学习率 | 学习率敏感性（偏高） |
| 3 | 同上，lr 3e-4，累积 8（有效 batch 512） | 学习率与 batch 同时改 | "MiniOneRec 式"高学习率（其 batch 为 1024，我们是 512，只是近似） |
| 4 | `sft_ablation_no_warmup` | 去掉阶段 1，仍用高斯初始化 | **预热本身的作用** |
| 5 | `sft_naive_keep_init` | 去掉阶段 1，且 `sid_init: keep`（填充行保留，其余新行为 `resize` 默认采样） | 朴素做法；与 4 比隔离"重初始化"的作用 |
| 6 | `sft_baseline_lora` | LoRA（r=16, α=32，q/k/v/o），词向量冻结，`keep` | 便宜的默认做法能走多远 |
| 7 | `sft_warmup_only` | 只有阶段 1，训 4 个 epoch（lr 1e-3） | 只靠 770 个向量能走多远 |

对照读法：**4 对 0** = 预热的边际作用（注意 0 比 4 多了阶段 1 的 1 个 epoch，所以总算力不同）；**5 对 4** = 我们的逐维高斯重初始化 对 默认状态（271 个填充行 + 499 个按协方差正态采样的新行）的作用（两者都没有预热；它不能单独说明"填充行"本身，因为默认状态下另外 499 行的初始化也不同）；**5 对 0** = 整套配方对朴素做法；**6 对 5** = LoRA 对全参数（两件事同时变：适配器容量与词向量可训练性，学习率也不同，所以只能说"便宜默认值 vs 朴素全参数"，不能单独归因；要拆开需要 `trainable_token_indices` 的 LoRA 变体，本矩阵没有）；**7 对 0** = 词向量单独的上限。

#### 输入与输出
- 输入：8 个配置 + 覆盖项；输出：每个运行 `outputs/sft/<run>/`（含 `diagnostics/`）、`outputs/candidates/<run>/{val,test}.metrics.json`。所有数值待云端训练后填入（见 `outputs/sft/<run>/summary.json` 与上述 metrics 文件）；简历参考目标是"无预热基线 1.03% → 最终配方 11.45%（完整验证集 HR@50）"，不是实测。

#### 为什么这样设计、好处是什么
- 简历说的是"预测集中在少数码，所以改用预热 + 全参数"。要证明这个因果，必须有"没有预热/没有重初始化"的对照，而且要控制变量。矩阵就是为此设计的：4、5、0 三者只在预热和初始化上不同。
- 前 4 个候选共用同一个验证集选择流程，测试集只用一次，避免"在测试集上调参"。
- **诚实声明。** 每个配置只跑一个种子（42），没有置信区间；MiniOneRec 与 LC-Rec 的学习率相差约 6 倍，所以我们不预设最终配方就是最优。任何很小的差距，在没有多种子之前不应当被解读为结论；也可能出现"预热没有带来提升"的结果，那同样要如实写进最终文档。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 一个配置一个作业的数组矩阵（本项目） | 简单、并行、每个运行独立可复现 | 单种子；不做交互项搜索 | 8 张 A100 各跑一个（每个运行的耗时只有估算，见 2.8；本项目没有任何云端实测，待云端训练后填入） |
| 完全网格搜索（学习率 x 预热 x 初始化 x epoch） | 能看交互项 | 组合爆炸，云端算力吃不消 | 算力充足时 |
| 多种子重复 | 有方差估计 | 成本 x 种子数 | 需要在论文里报告显著性 |
| 贝叶斯 / 自动调参 | 搜索效率高 | 引入调参框架，结果更难解释 | 配方已定、只调学习率 |

---

### 2.5.6 关键设计 (6)：诊断工具箱——回答"哪一层、为什么坍缩"

#### 做什么
`python -m genrec.sft.diagnose` 对一个保存好的运行和一个切分（默认验证集 5,000 条抽样）输出 `diagnostics.json`、`diagnostics.md`（含一句话结论）和两张图。**逐层（a、b、c、d）**报告：
1. **目标码频率**：样本目标在该层各码的出现直方图，及其集中度；
2. **商品侧码本利用率**：`sid.npy` 里每层用到的码占比与困惑度（`exp(熵)`）；
3. **预测侧码本利用率**：模型在该层预测出的不同码个数；
4. **teacher forcing 准确率**：喂入正确前缀后，每层 top-1 是否命中。有两种口径：**层内**（argmax 只在该层的 token 片段内取；与约束解码"只在 SID token 里选"同类，但没有加前缀树，所以比真实解码略宽松）与**全词表**（argmax 在整个 15 万词表上取）；另报告全词表 argmax 落在本层片段内的比例（看概率质量有没有泄漏到非 SID token）和目标的平均负对数概率；
5. **预测集中度**：不同预测码数、top-1 占比、top-10 占比、有效码数（`exp(熵)`）、`KL(预测 || 目标)`；
6. **词向量健康度**：SID 行与原词表行的范数统计，以及每层 SID 行之间的平均两两余弦相似度（接近 1 = 行仍几乎相同 = 分不清）；
7. **流行度参考**：对诊断所用的抽样样本，每个用户都推荐训练目标里最常见的 50 个商品，得到的 HR@50（只在这 5,000 条抽样上算，不是完整验证集）。

注意：所有直方图、准确率、集中度都来自 **teacher forcing**（喂入正确前缀），不是自由生成；诊断模块本身没有逐层的 beam 命中统计。

结论规则：某层的预测有效码数 < 0.5 x 目标有效码数，标记"疑似坍缩"（阈值 0.5 是我们的经验设定，不是文献标准）。

**有效码数是什么（先看直觉）。** 把某一层 256 个码各被预测了多少次排成直方图，"有效码数" `exp(熵)` 就是"这个分布相当于几个等概率的码"。单元测试里的两个极端例子：1000 次预测全落在同一个码上，有效码数 = 1.0；256 个码被均匀地预测，有效码数 = 256。商品侧 `a` 层的有效码数（码本困惑度）是 184.4（`data/sid/stats.json`），样本目标侧会因为热门商品出现得更多而更小，具体值待诊断输出。所以，若模型在 `a` 层几乎总是预测同几个码，预测有效码数会很小，比值低于 0.5，该层就被标为 `COLLAPSE SUSPECTED`。这里的数字只用来说明读法，不是我们某个模型的结果。

#### 输入与输出
- 输入：`outputs/sft/<run>/last`（模型 + 元数据）、`sid.npy`、`sft/<split>.parquet`、`sft/train.parquet`。
- 输出：`diagnostics.json`（所有直方图与指标）、`diagnostics.md`（逐层一句话 + 流行度参考 + 余弦）、`code_histograms.png`、`accuracy_and_concentration.png`。真实结果待云端训练后填入（见 `outputs/sft/<run>/diagnostics/`）。

**怎么读（定位坍缩的决策表）：**

| 现象 | 说明 | 下一步 |
|---|---|---|
| 某层预测有效码数远小于目标；该层 SID 行的平均余弦接近 1 | 起点几乎相同的行没被拉开（`keep` 初始化下**所有层**起点都几乎相同：`a` 层与 `b_0..b_14` 是填充行，其余是近均值行；高斯重初始化后不应出现） | 对比有/无重初始化与预热的运行（#5、#4、#0） |
| `a` 层正常，`b`/`c` 层集中 | 更像 SID 本身在深层稀疏（"沙漏"现象，[Kuai 2024]），不是 SFT 的问题 | 对照商品侧利用率；回到 SID 阶段 |
| 预测直方图贴近目标直方图（KL 很小），但 `acc_within_level` 很低 | 模型只学到边际频率（流行度先验），没有用到历史 | 与流行度参考 HR@50 比较 |
| `acc_full_vocab` 明显低于 `acc_within_level`，`argmax_in_level_slice` 低 | 概率质量泄漏到非 SID token；前缀树会掩盖它，但分数被整体压低 | 检查输出端是否训够（预热有没有做） |
| teacher forcing 准确率看着不错，但 beam 的 HR@50 很低 | 暴露偏差或搜索近似：训练见到正确前缀，推理走的是自己的前缀（[Bengio 2015]、[Ranzato 2015]；前缀树保证合法而不保证正确，[Wu 2025]） | 目前没有现成的逐层 beam 命中指标；保存的候选文件有 `target` 与 `cand_items`，可事后用 `sid.npy` 离线统计"目标的前 k 个码是否出现在 50 个候选里"（需要另写脚本） |
| SID 行范数远大于原词表行 | 预热学习率过大 | 降低阶段 1 学习率 |

**d 层要特别小心**：消歧 token 几乎总是 `d_0`（商品侧只有 55 个商品是 `d_1`，共 25,847 个；`d` 层商品侧困惑度约 1.015，`data/sid/stats.json`），所以只要模型学会总是输出 `d_0`，`acc_d` 就接近满分（商品侧 `d_0` 占 1 - 55/25,847 ≈ 99.8%；样本目标侧的比例取决于热门商品，待诊断输出），不能当作模型能力的证据。商品侧其他层的码都用满了（`used_fraction = 1.0`，困惑度约 184 / 248 / 249）。

#### 为什么这样设计、好处是什么
- 只看最终 HR@50 无法区分"码本本身坍缩"、"微调没学好"、"解码近似"、"暴露偏差"四种失败，所以要分层、分口径地看：诊断模块报告每层的 teacher forcing 指标、预测与目标的直方图；自由生成那一侧由 2.6 的整体 HR@K 给出（逐层的自由生成命中目前没有实现，见上面的决策表）。文献只是**动机**：沙漏现象（[Kuai 2024]）、LETTER 的码分配偏置与多样性损失（[Wang 2024]）、"随机初始化 SID 向量按流行度组织"（[Loveland 2026]）、"均值初始化的 SID 向量塌缩"（[Chen 2026]）、LLM 只在有限程度上吸收流行度（[Bao 2023]）、SFT 保留轻微流行度偏置而 DPO 使预测集中（[Gao 2025]）。**这套具体的指标组合与 0.5 倍阈值，是本项目自己的设计**，没有哪篇论文做过相同实验。
- 纯函数（直方图、集中度、KL）有单元测试：完全坍缩的直方图 top-1 占比为 1.0、有效码数 1.0，均匀直方图有效码数等于码本大小。
- teacher forcing（Williams 与 Zipser 1989 的原始参考只核实了书目记录，没有读全文）适合"便宜、逐层、能在训练中周期性做"；beam 才是真实的召回，所以两者缺一不可。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 逐层直方图 + 双口径准确率 + 集中度（本项目） | 能定位到层；便宜 | 阈值是经验值；不看向量几何 | 要诊断"是哪一层坍缩" |
| 只看最终 HR@K | 最省事 | 分不清四种失败原因 | 已确认流程没问题 |
| 词向量几何诊断（有效秩、流行度 R²，[Chen 2026]、[Loveland 2026]） | 直接看向量是否塌缩/按流行度排列 | 更重；未实现（只有范数和余弦） | 想研究初始化，作为可选扩展 |
| 自由生成逐层命中（**未实现**，可由保存的候选离线计算） | 反映真实推理 | 需要完整 beam 与额外脚本，慢 | 验证完整模型时 |
| 训练中记录各层损失曲线 | 零额外成本 | 不能看预测分布 | 做早停和监控 |

---

### 2.5.7 关键设计 (7)：本地小解码器基线——验证代码路径，顺便得到一个 TIGER 式参照

#### 做什么
`configs/sft_scratch_small.yaml`：在**同样的样本、同一个训练器、同一个解码器**上，从零训练一个 4 层、隐藏维 256 的小解码器（Qwen2 结构，8 个注意力头、4 个 KV 头，MLP 1024，随机初始化，字节级小分词器，同样注册 770 个 SID token）。无任务说明文本（`system_prompt: ""`，因为从零训练的小模型读不懂英文），12 个 epoch，lr 1e-3，batch 256，bf16，`sid_init: keep`（不额外重初始化；**这个选择的理由要如实修正**：配置注释写的是"每行本来就是随机的"，但 `resize` 默认采样把协方差缩到 1e-9 倍，770 个 SID 行实际上几乎等于旧行均值——本节审阅时在同一个小模型构造函数 `build_tiny_lm(seed=42, hidden_size=256, ...)` 上运行核对：770 行的平均两两余弦为 1.0，行内逐维标准差约 6e-7，行范数约 0.02，而旧行范数约 0.32。也就是说小基线的 SID 行起点是"几乎相同且范数很小"，只能靠梯度打破对称。它仍然可以学习，但这使小基线与"重初始化"的云端配方并不对等），在本地 6 GB 显卡上约 25 分钟（配置注释按"RTX 3060、每秒约 8 个优化步"给出的估计，不是正式计时）。

**它有两个目的：**
1. **在真实数据上端到端验证代码路径。** 数据集 → 训练器（含 `logits_to_keep` 的左填充损失、学习率调度、检查点）→ 诊断 → 约束 beam search → 指标，每一环都用真实的 25,847 个商品、259,983 条样本跑通。云端 Qwen 是同一条代码路径，只换模型；所以云端时间不会浪费在可以提前发现的 bug 上。
2. **一个 TIGER 式参照数。** TIGER 的做法是不用预训练语言模型，让一个小 Transformer 直接在 SID 序列上训练（[Rajput 2023]）。这个小基线给出"没有预训练语言知识时，同样的 SID 与同样的样本能到多少"，让云端 Qwen 的提升有一个可解释的对照。注意它不是 TIGER 的复现：TIGER 用的是编码器-解码器 T5 结构，我们用的是同一训练器下的解码器，所以只能称为"TIGER 式"。

#### 输入与输出
- 输入：`sft/*.parquet`、`sid.npy`、`configs/sft_scratch_small.yaml`。
- 输出：`outputs/sft/scratch_small/`（检查点、`train_log.jsonl`、`metrics.json`、`diagnostics/`）；候选与指标写入 `outputs/candidates/scratch_small/` 下的 `val`/`test` 文件。这是**本地实测**，不是云端结果，也不是简历参考目标。

<!-- SCRATCH_RESULTS -->
*（占位：主会话在此插入本地小解码器基线的验证集与测试集实测指标，并注明来源文件与评估样本数。在此之前这里不含任何数字。）*
<!-- /SCRATCH_RESULTS -->

#### 为什么这样设计、好处是什么
- 云端训练贵且慢；本地约 25 分钟（估计）的运行能提前暴露数据、样本、损失、解码里的 bug，这是"先本地验证再上云"的原则。
- 参照数的意义是解释而不是比赛：它没有语言先验、模型小很多，所以不应该拿它去"击败"或"输给"Qwen 的结果，而应当只回答"预训练是否带来额外收益、收益多大"。
- 和 Qwen 共用同一条代码路径，意味着小基线通过的测试对 Qwen 也成立（但 Qwen 真实权重的非 tiny 分支和多卡 NCCL 启动在首次云端运行前没有测试过，这一点在 2.5.8 再说）。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 同一训练器上的小解码器（本项目） | 零额外代码；验证整条路径；25 分钟 | 不是严格的 TIGER；字节级分词器、无任务说明，与 Qwen 的 prompt 不同 | 本地 6 GB 显卡、要验证云端路径 |
| 严格复现 TIGER（T5 编码器-解码器，[Rajput 2023]） | 与论文可比 | 需要另一套训练/解码代码，TIGER 无官方代码（研究文件已记录） | 要发表对比时 |
| 用顺序推荐的经典模型（SASRec、GRU4Rec）当基线 | 强、成熟 | 不是生成式，不能验证 SID 路径 | 要比较"生成式 vs 判别式" |
| 本地跑缩小的 Qwen（0.5B + LoRA） | 更接近真实模型 | 6 GB 显存紧；LoRA 与全参数配方不同 | 想测 LoRA 基线的本地版 |
| 不做本地基线，直接上云 | 省本地时间 | 浪费云端算力在可提前发现的 bug 上 | 路径已经被验证 |

---

### 2.5.8 本节小结：哪些来自文献，哪些是本项目自己的，哪些还没有证据

- **借鉴文献的部分**：原子 SID token（LC-Rec、MiniOneRec、OneRec-Think）；全部位置样本与 `###` 分节形式的 prompt（LC-Rec；具体小标题是本项目自己的）；只在回复上算损失（LC-Rec）；先训新行再全参数（OneRec-Think、LP-FT、LLaVA、GTI；MiniOneRec 的梯度掩码做法）；全参数而非 LoRA 的论据（Biderman 等）；AdamW + 余弦 + 线性预热。
- **本项目自己的设计（没有直接文献先例）**：对 770 行（含 271 个填充行）做"逐维均值 + 标准差高斯"重初始化及其背后的填充行发现（以及"`resize` 默认采样的协方差被缩小 1e-9 倍、新行几乎等于均值"这一对已安装源码的核对）；左填充 + `logits_to_keep` 的 5 位置损失；两阶段在共享词向量上的具体学习率（假设）；诊断指标组合与 0.5 倍阈值；用小解码器同路径验证。
- **目前没有证据的**：预热是否真的提升召回（#4 对 #0 待云端）；填充行是否是坍缩原因（#5 对 #4 待云端）；LoRA 是否真的差；plain 对 ChatML；学习率是否合适。所有 Qwen 结果都在 `outputs/` 下，待云端训练后填入。
- **已知的不对等**：本地小解码器基线用 `sid_init: keep`，770 个 SID 行起点几乎相同且范数很小（2.5.7），与云端"重初始化"配方不对等；它只能作为"同一代码路径、无预训练"的参照，不能当作"不同初始化的对照"。诊断模块只做 teacher forcing，没有逐层的自由生成命中统计。
- **首次云端运行前没有测试过**：`init_model_and_tokenizer` 在真实 Qwen 权重上的非 tiny 分支、NCCL 多卡启动（本地只在随机小模型和 CPU 上验证过）。

### 2.5.9 本节引用清单

以下条目均出自研究文件 `papers-llm-sft-decoding.md`、`oss-reference-implementations.md`、`installed-library-apis.md` 的 External References，标题、第一作者和出处按核实记录抄录；"借鉴"为一句话说明。

- [Zheng 2024] *Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation* (LC-Rec)，Bowen Zheng et al.，ICDE 2024，https://arxiv.org/abs/2311.09049 。借鉴：新 token 追加到词表、全部前缀位置样本、`###` 分节风格的 prompt、只对回复算损失；全参数 SFT 配方（lr 5e-5、batch 128、LLaMA-7B）来自其开源代码 `finetune.py` 与 README，不是论文正文（正文没有写全参数还是 LoRA）。
- [Kong 2025] *MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation*，Xiaoyu Kong et al.，arXiv 2510.24431，2025，https://arxiv.org/abs/2510.24431 。借鉴：Qwen2.5 + 全参数 SFT（lr 3e-4，出自其开源代码 `sft.py`/`sft.sh`，论文正文没有写 LoRA 还是全参数）、`freeze_LLM` 梯度掩码训练新行的做法、Industrial_and_Scientific 基准。注意其协议（约 3.7k 商品、K ≤ 10）与本项目不同，数字不可直接比较。
- [Liu 2025] *OneRec-Think: In-Text Reasoning for Generative Recommendation*，Zhanyu Liu et al.，arXiv 2510.11639，2025，https://arxiv.org/abs/2510.11639 。借鉴：Token Warm-up（冻结骨干只训新 token，lr 5e-4）再全参数（lr 3e-4）。
- [Chen 2026] *Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation*，Daiwei Chen et al.，arXiv 2604.02324，2026（无会议信息），https://arxiv.org/abs/2604.02324 。借鉴：均值初始化的 SID token 塌缩的诊断，冻结骨干只训新行的阶段（梯度掩码）。
- [Loveland 2026] *Preserving Item Semantics for Free: Rethinking Token Initialization in LLM-Based Generative Recommendation*，Donald Loveland et al.，arXiv 2608.07816，2026，https://arxiv.org/abs/2608.07816 。借鉴：随机初始化的 SID 向量按流行度组织的诊断；质心初始化作为后续方向。
- [Hewitt 2021] *Initializing New Word Embeddings for Pretrained Language Models*，John Hewitt，博客笔记，2021，https://www.cs.columbia.edu/~johnhew/vocab-expansion.html 。借鉴：均值初始化的 KL 界 `log(1 + 1/n)`。
- [HF 文档] Hugging Face Transformers 文档 `PreTrainedModel.resize_token_embeddings`（`mean_resizing=True`），https://huggingface.co/docs/transformers/main/en/main_classes/model 。借鉴：默认从旧行的均值与协方差正态采样新行（文档如此描述；"协方差先乘 1e-9，因此几乎等于均值"与"它不触碰预先存在的填充行"都不是文档的话，而是本项目对已安装版本源码与运行的核对）。
- [PEFT 文档] Hugging Face PEFT 文档 `LoraConfig`（`trainable_token_indices`、`modules_to_save`），https://huggingface.co/docs/peft/main/en/package_reference/lora 。借鉴：LoRA 下只训选定 token 行的方式。
- [Kumar 2022] *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution* (LP-FT)，Ananya Kumar et al.，ICLR 2022 (Oral)，https://arxiv.org/abs/2202.10054 。借鉴：先训新头再整体微调。
- [Liu 2023] *Visual Instruction Tuning* (LLaVA)，Haotian Liu et al.，NeurIPS 2023 (Oral)，https://arxiv.org/abs/2304.08485 。借鉴：第一阶段只训投影层、第二阶段端到端。
- [Howard 2018] *Universal Language Model Fine-tuning for Text Classification* (ULMFiT)，Jeremy Howard et al.，ACL 2018，https://arxiv.org/abs/1801.06146 。借鉴：逐层解冻的思想（我们只用两档）。
- [Biderman 2024] *LoRA Learns Less and Forgets Less*，Dan Biderman et al.，TMLR 2024，https://arxiv.org/abs/2405.09673 。借鉴：常见低秩设置下 LoRA 弱于全参数。
- [Shi 2024] *Instruction Tuning With Loss Over Instructions*，Zhengyan Shi et al.，NeurIPS 2024，https://arxiv.org/abs/2405.14394 。借鉴："在 prompt 上也算损失"作为消融。
- [Loshchilov 2019] *Decoupled Weight Decay Regularization* (AdamW)，Ilya Loshchilov and Frank Hutter，ICLR 2019，https://arxiv.org/abs/1711.05101 。[Loshchilov 2017] *SGDR: Stochastic Gradient Descent with Warm Restarts*，Ilya Loshchilov and Frank Hutter，ICLR 2017，https://arxiv.org/abs/1608.03983 。[Goyal 2017] *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*，Priya Goyal et al.，arXiv 2017，https://arxiv.org/abs/1706.02677 。借鉴：优化器、余弦退火、线性预热。
- [Rajput 2023] *Recommender Systems with Generative Retrieval* (TIGER)，Shashank Rajput et al.，NeurIPS 2023，https://arxiv.org/abs/2305.05065 。借鉴：RQ-VAE 语义 ID + 小 Transformer 自回归预测下一商品（本地小基线的参照）。
- [Yang 2024] *Qwen2.5 Technical Report*，An Yang et al.，arXiv 2412.15115，2024/2025，https://arxiv.org/abs/2412.15115 。借鉴：1.5B 配置、词表与共享词向量。
- [Tay 2022] *Transformer Memory as a Differentiable Search Index* (DSI)，Yi Tay et al.，NeurIPS 2022，https://arxiv.org/abs/2202.06991 。借鉴：生成式检索中标识符表示（原子 vs 结构化）这一设计维度。
- [Kuai 2024] *Breaking the Hourglass Phenomenon of Residual Quantization: Enhancing the Upper Bound of Generative Retrieval*，Zhirui Kuai et al.，arXiv 2407.21488，2024，https://arxiv.org/abs/2407.21488 。借鉴：RQ 中间层码过度集中的证据（诊断的动机）。
- [Wang 2024] *Learnable Item Tokenization for Generative Recommendation* (LETTER)，Wenjie Wang et al.，CIKM 2024，https://arxiv.org/abs/2405.07314 。借鉴：码分配偏置的诊断与多样性损失。
- [Bao 2023] *A Bi-Step Grounding Paradigm for Large Language Models in Recommendation Systems* (BIGRec)，Keqin Bao et al.，arXiv 2308.08434，2023，https://arxiv.org/abs/2308.08434 。借鉴：LLM 只在有限程度上吸收流行度/协同统计。
- [Gao 2025] *SPRec: Self-Play to Debias LLM-based Recommendation*，Chongming Gao et al.，WWW 2025，https://arxiv.org/abs/2412.09243 。借鉴：SFT 保留轻微流行度偏置、DPO 使预测集中（集中度诊断的动机）。
- [Bengio 2015] *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks*，Samy Bengio et al.，arXiv 2015，https://arxiv.org/abs/1506.03099 。[Ranzato 2015] *Sequence Level Training with Recurrent Neural Networks*，Marc'Aurelio Ranzato et al.，arXiv 预印本 2015，https://arxiv.org/abs/1511.06732 。借鉴：训练见正确前缀、推理用自己前缀造成的暴露偏差。Teacher forcing 的原始参考 Williams 与 Zipser，*A Learning Algorithm for Continually Running Fully Recurrent Neural Networks*，Neural Computation 1(2)，1989（只核实了书目记录，https://mlanthology.org/neco/1989/williams1989neco-learning）。
- [Wu 2025] *Constrained Auto-Regressive Decoding Constrains Generative Retrieval*，Shiguang Wu et al.，SIGIR 2025，https://arxiv.org/abs/2504.09935 。借鉴：约束 beam search 的理论局限（保证合法、不保证最优）。
