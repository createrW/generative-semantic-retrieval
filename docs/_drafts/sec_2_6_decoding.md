## 2.6 约束解码：前缀树 + Beam Search + 候选落盘

**先建立直觉。** 微调后的 Qwen 在每一步会给 15 万个 token 打分，但我们只关心 770 个 SID token，而且每一步只有"前缀树上真实存在的那几个"才算数。约束解码就是在每一步把不合法的 token 直接划掉，再从剩下的里面保留得分最高的 50 条路径。走完 4 步，每条路径恰好是一个真实商品，50 条路径互不相同，所以 50 个候选天然合法、不重复。对应的位置见 ![图 2 推理链路](figures/fig02_inference_pipeline.svg) 中的"约束 Beam Search"一格，逐步展开见 ![图 12 前缀树掩码与 Beam 展开](figures/fig12_trie_beam_search.svg)。

代码入口：`genrec.sid.trie.SIDTrie`、`genrec.infer.beam.constrained_beam_search`、`genrec.infer.generate`（批量生成）、`genrec.infer.evaluate`（校验与指标）。本节没有任何解码质量的实测数字：模型要在云端训练，测试集 HR@50 的简历参考目标 10.15% 只是目标，实测值将写入 `outputs/candidates/<run>/test.metrics.json`（待云端训练后填入）。

### 2.6.1 关键设计 (a)：前缀树 = 每一层一张 GPU 上的稠密转移表

#### 做什么
把 `sid.npy`（`[25847, 4]`，每行是一个商品的 4 个码，行唯一）变成 4 张表 `children[t]`。第 `t` 层消耗 SID 的第 `t` 个码，表的形状是 `[n_nodes_t, width_t]`，`width = (256, 256, 256, 2)`。表里第 `(node, code)` 格的值是"走这一步之后到达的下一层节点编号"（最后一层则直接是商品编号 `item_idx`），`-1` 表示这条边不存在。节点编号只在本层内有意义，第 0 层只有根节点 0。

#### 输入与输出
- 输入：`sid.npy` 的 `int` 矩阵 `[N, 4]`，构造时先用 `validate_sid_table` 检查码范围和行唯一。
- 输出：`SIDTrie`，提供 `allowed_mask(depth, node_ids)`（`[M]` 到 `bool [M, width]`）和 `step(depth, node_ids, codes)`（`[M], [M]` 到 `[M]`，下一节点或 `item_idx`，不存在或死 beam 返回 -1）。另有纯 Python 视图 `allowed_codes(prefix)`，只给测试和参考解码器用。

#### 为什么这样设计、好处是什么
- 一次 beam 步骤里要对 `B x K = 16 x 50 = 800` 条路径同时问"下一个能走哪些码"。稠密表把它变成一次张量索引 `children[t][node_ids]`，全部在 GPU 上完成，没有 Python 循环。
- 内存估算（算术，非实测）：各层行数上限为 1、256、`min(65536, N)`、`N`，其中 `N = 25,847`。元素总数上限 `1x256 + 256x256 + 25,847x256 + 25,847x2 = 6,734,318`，`int64` 每个 8 字节，约 54 MB。真实值待 `sid.npy` 生成后由 `children[t].numel() * 8` 读出；c07 设计文档里"约 26 MB"是粗估，这里取更保守的上限。对比：GENRE 论文的 600 万个维基百科标题的前缀树约 1700 万个节点、600 MB（见 2.6.6 引用 1）；本项目的树节点数上限只有约 5.2 万（`1 + 256 + 25,847 + 25,847`），按稠密表存储的字节数上限约 54 MB，大约是 GENRE 的十分之一。稠密表用空间换了"一次 gather 完成一步"，所以字节数不像节点数那样小很多。
- 最深一层把 `item_idx` 直接存进表里，所以"路径走完"和"落到商品"是同一次查表，不需要另做 SID 到商品的反查。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 稠密逐层转移表（本项目） | 全张量化，一步一次 gather；实现 100 行 | 稀疏层浪费内存（第 2 层每行 256 格多数是 -1）；目录变大时表按 `N x 256` 增长 | 目录在十万量级以内、解码在 GPU 上批量跑 |
| Python 字典 / 哈希前缀树（GENRE 的前缀树；MiniOneRec 用前缀哈希表，经 `LogitsProcessor` 逐 beam 查表；Hugging Face 的 `prefix_allowed_tokens_fn` 同属此类） | 最直观，内存与边数成正比 | 每步 `B x K` 次 Python 调用，批量时成为延迟瓶颈（MiniOneRec 的源码核对结论，见 research） | 单条请求、写参考实现、做单元测试（本项目就这么用） |
| 层级掩码（LC-Rec 的 `prefix_allowed_tokens_fn`：每一层允许的码集合，不看已生成前缀） | 实现最简单 | 不是真正的树：层内合法但整体不存在的 SID 仍能生成，所以 LC-Rec 还要事后过滤，且其代码按 LLaMA 的 BOS 偏移，对无 BOS 的 Qwen 分词器会出错 | 目录极小、能容忍事后过滤 |
| CSR / 压缩稀疏转移表 | 内存与边数成正比 | 查表要二分或 `searchsorted`，实现更复杂 | 百万级以上商品 |
| FM-index / 后缀数组 | 支持任意子串约束 | 对"固定 4 码前缀"过度设计 | 需要对自由文本做约束时 |

### 2.6.2 关键设计 (b)：批量 Beam Search（一次前缀、缓存解码、全词表归一后再掩码）

#### 做什么
对一批 `B` 个已左填充的 prompt：先整体前向一次（prefill），得到最后位置的 logits，选出第 0 层的 top-K；然后做 3 次带 KV cache 的单 token 解码，每次喂入上一层选中的码，得到下一层的 logits。共 4 次"打分 + 选择"，4 次前向（1 次 prefill + 3 次缓存步）；第 4 个 SID token 选出后不再喂回模型。每次选择的流程：

1. `logits.float()` 后对**整个词表**做 `log_softmax`（等价地 `logits - logsumexp`），再切出本层 token 的连续片段（`sid_token_start + LEVEL_OFFSETS[t]`，宽度 256/256/256/2）；
2. 用 `trie.allowed_mask` 把当前节点不允许的码置为 `-inf`；
3. 加上 beam 累计分数，摊平成 `[B, K x width]` 做 `topk(K)`（不是 `K x 15 万`）；
4. 由 `idx // width` 得父 beam，`idx % width` 得码，`trie.step` 更新节点；
5. 下一次前向之前，用 `cache.reorder_cache(b*nb + 父beam)` 让 KV cache 跟随存活的 beam（`nb` 是上一步每个样本的存活 beam 数，第 0 步为 1，之后为 K），再喂下一个 token。

#### 输入与输出
- 输入：`input_ids`、`attention_mask` 均为 `[B, T]` 左填充（最后一列必须全 1，否则报错）；`trie`；`sid_token_start`；`num_beams = K = 50`。
- 输出：`items [B, K]`（`long`，`item_idx`）与 `scores [B, K]`（`float32`，序列对数概率），按分数降序。

#### 为什么这样设计、好处是什么
- **只做一次 prompt 前向。** prompt 由固定的任务说明（实测分词 40 个 token）、`4 x 历史长度` 个 SID token 和固定的结尾提示（5 个 token）组成，历史最长 20 个商品时共 125 个 token，再加 3 个解码 token 是 128；每个样本的 prompt 只算一次，之后通过 `reorder_cache` 把 `B` 行 cache 一次性展开为 `B x K` 行（第 0 步选出 K 个父索引全是自己，`index_select` 同时完成"复制 K 份"，这是 c07 记录的偏离项：没有单独的 `_expand_cache`）。c07 设计的判断是，`generate()` 做 beam 时会按 beam 数复制输入再前向，这部分我们没有单独测过，只作为设计动机。
- **为什么先全词表归一、再掩码，不对合法码重新归一。** 这样分数就是模型对整条 SID 的真实对数概率（被划掉的 token 的概率质量直接丢弃），不同用户之间可比，也与 Hugging Face `_beam_search` 的行为一致（已读源码并运行验证：先 `log_softmax`，再 logits processor 加 `-inf`，不重新归一）。`renormalize=True` 可选：此时合法商品概率和为 1（测试 `test_renormalize_sums_to_one_over_valid_items` 验证），默认关。
- **为什么恰好 50 个合法且不重复，是构造出来的：**（1）每一步只有 trie 里存在的边分数有限，被掩码的是 `-inf`，选不上；（2）走完 4 层的路径就是 trie 的叶子，叶子与商品一一对应（SID 唯一，由 SID 阶段保证、`from_sid` 再校验）；（3）每一步的候选是"父 beam 前缀 + 一个码"，父 beam 本身互不相同，所以候选互不相同，top-K 不会选到重复路径；（4）最后若有效分数不足 K 个，代码直接 `raise ValueError`（除非显式 `allow_fewer`，缺位用 `-1 / -inf` 标出），不会悄悄补齐。这个报错只在商品数少于 K 时才会出现：每一层保留的前缀数是 `min(K, 该层真实存在的前缀数)`，而最后一层的前缀就是全部商品，真实目录有 25,847 个商品，远多于 50，所以在正常数据上不会触发（`test_more_beams_than_items` 覆盖了商品数少于 K 的情形）。
- **为什么没有 EOS、没有长度惩罚。** 每个 SID 固定 4 个 token、trie 在第 4 层必然终止，所有候选等长；长度惩罚 `sum / len^p` 对等长序列不改变排序（参考解码里设 `length_penalty=0.0`，直接得到原始求和）。EOS 只会多占一个概率位置。SFT 的目标序列里仍带 EOS（`target_ids` 是 4 个 SID + EOS），推理时不使用它。
- **位置编码与填充。** 显式传 `position_ids`：prefill 用 `(mask.cumsum(-1) - 1).clamp(min=0)`，第 `t` 个解码步用"该行最后一个 prompt 位置 + t"；解码步的注意力掩码由原掩码补 `t` 列 1 后 `repeat_interleave` 得到，所有 beam 共享同一个填充模式，所以不用逐 beam 重排掩码。`logits_to_keep=1` 让 prefill 只算最后一个位置的 logits，避免生成 `[B, T, 15 万]` 的大张量（解码步本来就只喂 1 个 token）。

**四层小例子（玩具 trie，`K = 3`）。** 6 个商品 `item0=(0,0,0,0)`、`item1=(0,0,0,1)`、`item2=(0,1,2,0)`、`item3=(1,0,1,0)`、`item4=(1,2,0,0)`、`item5=(2,0,0,0)`。下表分数是假设的全词表对数概率（演示用，不是模型输出）。

| 步 | 每个 beam 的合法后继及其对数概率 | 候选累计分数 | 保留的 top-3 | 下一次前向前的 cache 重排索引（父 beam 编号） |
|---|---|---|---|---|
| 第 1 层 | 根：a0 -0.5，a1 -1.2，a2 -2.3（a3 本有 -0.9，但 trie 里没有，被掩码） | -0.5, -1.2, -2.3 | a0, a1, a2 | `[0,0,0]`（一份 cache 复制 3 份） |
| 第 2 层 | a0：b0 -0.4，b1 -1.5；a1：b0 -1.0，b2 -0.3；a2：b0 -0.2 | a0b0 -0.9；a1b2 -1.5；a0b1 -2.0；a1b0 -2.2；a2b0 -2.5 | a0b0 -0.9，a1b2 -1.5，a0b1 -2.0 | `[0,1,0]`（beam 0 的 cache 被复制，a2 的被丢弃） |
| 第 3 层 | a0b0：c0 -0.3；a1b2：c0 -0.6；a0b1：c2 -0.2 | -1.2；-2.1；-2.2 | 三条全保留 | `[0,1,2]` |
| 第 4 层 | a0b0c0：d0 -0.7，d1 -1.1；a1b2c0：d0 -0.5；a0b1c2：d0 -0.3 | item0 -1.9；item1 -2.3；item2 -2.5；item4 -2.6 | item0 -1.9，item1 -2.3，item2 -2.5 | 结束 |

输出 `items = [0, 1, 2]`，`scores = [-1.9, -2.3, -2.5]`，都合法、互不相同。注意两点：item3 `(1,0,1,0)` 是合法商品，但它的前缀 a1b0 在第 2 层以 -2.2 落选，之后再没机会，这就是 beam 搜索的近似性；item4 在最后一层以 -2.6 差一点落选，说明排序依赖完整的 4 层累计分数。

**显存估算（算术，未在真实 1.5B 模型上实测，c07 已记为未验证项）。** Qwen2.5-1.5B 为 28 层、2 个 KV 头、`head_dim = 128`（来自 research 中核实的 config）。每个 token 的 KV cache 为 `28 层 x 2 头 x 128 维 x 2（K 和 V）x 2 字节（bf16） = 28,672 字节`，约 29 KB。最长情形 `T = 128`（125 个 prompt token + 3 个解码 token；`configs/infer.yaml` 的注释取偏保守的 130）每行约 `128 x 28,672 = 3.67 MB`；`B = 16, K = 50` 即 800 行，约 2.9 GB，取整说"约 3 GB"。另有：权重约 `1.54 B x 2 字节 = 3.1 GB`；每个解码步的 logits `[800, 约 15.2 万] float32` 约 0.49 GB，bf16 转 float 时同时存在两份，峰值约 1 GB 量级；`reorder_cache` 是逐层 `index_select`，会临时多出约一层的拷贝（推测，约 0.1 GB）。合计约 7 到 8 GB：A100 上绰绰有余，本地 6 GB 显卡跑不了 `B = 16`。cache 与 `B` 成正比（每个样本约 183 MB），**批大小是唯一需要调的旋钮**。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 自写批量 beam（本项目） | prompt 只算一次；掩码是张量查表；定长无 EOS 记账；可自己控制 cache 布局 | 要自己保证正确性（见 2.6.3）；依赖 transformers 5.x 的 cache API（`out.cache`、`cache=`、`reorder_cache`） | 固定长度、批量吞吐重要的离线与服务场景 |
| `generate(num_beams, prefix_allowed_tokens_fn)` | 现成、通用；GENRE 与 MiniOneRec 都这么用 | 每步 `B x K` 次 Python 回调；Instruct 权重的 `generation_config` 带采样，若不显式传 `do_sample=False` 约束会被静默改成采样（MiniOneRec 文档记录的坑） | 做对照参考、快速验证 |
| 无约束生成 + 事后过滤（TIGER 的做法） | 每步更便宜、实现最简 | TIGER 报告 top-10 有约 0.1% 到 1.6% 的非法 ID；要凑 50 个合法且不重复的候选，得加大 beam 再过滤，条数不可预知 | 目录很小、能接受候选数不固定。GRID 发现在小目录上约束与否精度接近，但没有保证 50 个有效候选 |
| 采样 / 多样性解码 | 覆盖率高 | 没有精确 top-K，召回 HR@50 通常更低 | 需要探索性候选时 |
| 检索式头（TokenRec）或"先生成前缀、再前缀内近邻检索" | 避开自回归 beam（TokenRec 的定位） | 另起一套检索索引，丢失"生成"的统一性；本项目未实现、未比较 | 延迟极严的场景 |

**打分口径的取舍**（同一套搜索代码里的 `renormalize` 开关，默认关）：

| 口径 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 全词表归一后再掩码，不重新归一（默认；GENRE 掩码的是对数概率，Hugging Face 同样如此） | 分数就是模型给整条 SID 的真实对数概率，可跨用户比较、可作下游排序特征；与参考解码相同 | 若模型把大量概率放在非 SID token 或非法 SID 上，有效概率质量偏小，分数绝对值被整体压低 | 要把分数交给下游排序模型时 |
| 每步在合法后继上重新归一（`renormalize=true`） | 全部合法商品的概率之和恰为 1，是商品目录上的一个分布 | 分数不再是模型的原始概率，不同前缀的"被丢弃质量"被抹平，可能改变排序；与参考解码不再相等 | 想把输出当目录上的概率分布时 |
| 对数概率除以长度（长度归一化） | 在不等长序列间公平 | 所有 SID 都是 4 个 token，排序不变，纯属多余 | 变长标识符（如标题） |

两种口径对 HR@50 的实际影响没有在本地测过（本地没有训练好的模型），云端训练后可用 `renormalize=true` 再跑一遍对比。

### 2.6.3 关键设计 (c)：为什么自写，以及如何证明它是对的

#### 做什么
自写搜索是为了速度和对 cache 的控制，但"自己写的 beam"最怕悄悄出错（cache 行错位、填充泄漏、位置编码偏移）。所以代码里同时放了三种正确性证明，写成测试（主要在 `tests/infer/test_beam.py`；`tests/infer/` 全部加上 `tests/sid/test_trie.py` 共 35 项，本地 CPU 小模型上全部通过，审阅时重跑确认）。

#### 输入与输出
- 输入：一个随机初始化的小 Qwen2（词表带 SID token）、合成的 `sid.npy` 和若干长度不同的 prompt。
- 输出：断言通过或失败。

#### 为什么这样设计、好处是什么
1. **对穷举精确。** 当 `num_beams >= n_items` 时，beam 搜索不再丢任何前缀，结果必须等于对每个商品做 teacher-forcing 的真实对数概率（`score_all_items` 暴力算出）。测试要求每个商品恰好出现一次，分数与暴力值 `allclose`。cache 重排错一行、掩码错一格，这个测试都会失败。Beam 数远小于商品数时本就是近似搜索，不应相等，所以只在 `beams >= items` 时断言精确。
2. **与 Hugging Face 参考解码相等。** 同一个模型、同一批 prompt、`K = 10`：自写结果与 `generate(...)` 的商品序列完全一致、分数 `atol=1e-4`。参考解码显式传 `do_sample=False`、`repetition_penalty=1.0`、`length_penalty=0.0`、`early_stopping=True`、`eos_token_id=None`，并过滤掉 `generate` 在合法后继不足时补出的约 `-1e9` 分数的空 beam。
3. **批不变性。** 一个 prompt 单独算与放进左填充、长度不同的批里算，候选与分数一致（`atol=1e-4`）；另有测试把填充位的 token 内容换成别的 id，结果不变，证明是掩码而不是 pad id 在起作用；右填充输入直接报错。
4. 还有：`float32` 归一化（bf16 logits 与 float64 参考比较）、请求 beam 数超过商品数时报错、小 trie 仅 3 个商品也正确。

好处：这些测试把"为什么可信"落到可运行的断言上，而不是靠阅读代码。仍然存在的局限是：这里证明的是实现与定义一致，不是 top-50 等于模型下真正最可能的 50 个合法商品；后者由 beam 近似决定，[Wu 等 2025, Constrained Auto-Regressive Decoding Constrains Generative Retrieval](https://arxiv.org/abs/2504.09935) 从理论上指出受语料约束的 beam 搜索（基于边缘分布）存在误差下界、可能次优。因此本项目只声称"实现与定义一致"和"候选合法不重复"，不声称 top-50 是最优的 50 个。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 暴力穷举（对全部 25,847 个商品算 4 token 概率） | 给出精确 top-K | 每个样本 25,847 条序列，真实规模不可行 | 只在小模型的测试里当真值 |
| 只与 `generate` 对比 | 同一算法同样的并列处理，最贴近 | 如果两边犯同一个概念错误，测不出来 | 作为第二证据（本项目与穷举并用） |
| 只做端到端指标对比 | 成本低 | HR 的小波动掩盖不了 cache 错位这类 bug | 不推荐单独使用 |

### 2.6.4 关键设计 (d)：批量生成、分片合并与候选 parquet

#### 做什么
`genrec.infer.generate` 读取训练目录（模型、`genrec_meta.json` 里的 `prompt_style`、`max_history`，保证推理与训练的 prompt 同一个构造器）、`sid.npy` 和 `sft/<split>.parquet`，对每个样本生成 50 个候选并写 parquet。流程：先按 `shard_id::num_shards` 切出本分片；把 prompt 按长度排序、按 `batch_size` 切批、逐批左填充；在 bf16 autocast（仅 CUDA）下跑 `constrained_beam_search`；结果按原顺序写回。多分片时每个分片写 `<split>.shard<i>of<n>.parquet`，`merge=true` 时把分片按原位置交错合并，并校验 `user_idx`、`target` 与输入切分一致，再统一评测。

#### 输入与输出
- 输入：`outputs/sft/<run>/last`、`data/sid/sid.npy`、`data/sft/{val,test}.parquet`（列 `user_idx, history, target`），测试集 50,985 条（`data/sft/stats.json` 的 `n_samples.test`，每个用户一条留一样本）。
- 输出：`outputs/candidates/<run>/<split>.parquet`，列为 `user_idx:int32`、`target:int32`、`cand_items:list<int32>[K]`、`cand_scores:list<float32>[K]`；行序等于输入切分的行序；候选合法、互不重复、分数不增。另有 `<split>.metrics.json`。

#### 为什么这样设计、好处是什么
- **长度排序 + 左填充。** 同一批里 prompt 长度接近，填充浪费最少；左填充让每行"最后一个位置"对齐，第一个解码步直接取 `logits[:, -1]`。生成后按原下标写回，调用方看到的仍是输入顺序（有测试证明与单批结果一致）。
- **分片。** 一张卡慢，就按 `rows[i::n]` 把样本交错切给多张卡（云端 8xA100 可并行）；交错而不是连续切，使各分片长度分布相似。合并会检查分片行数之和、每个分片的预期行数，并要求与原切分逐行吻合，分片数多于样本数也能合并。测试证明"分片再合并"与"不分片"完全相等。
- **parquet 列设计给下游排序模型用。** `cand_items` 是稠密 `item_idx`（行对齐 `processed/items.parquet`，可回查 `parent_asin`、文本、价格等特征）；`cand_scores` 是序列对数概率，可作排序特征或粗排分；`target` 保留是为了排序模型训练时有标签、评测时无需再 join；固定长度 K 的列表用 `ListArray.from_arrays` 按定长偏移直接构造，读写快、体积小。排序模型独立训练、独立重启，不必再加载 1.5B 生成模型。
- 吞吐没有实测。算术上：50,985 个样本、`B = 16` 即 3,187 个批、每批 4 次前向，共约 1.3 万次前向；真实耗时待云端填入（日志每约 10% 打印一次 samples/s）。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 按长度排序 + 左填充 + 定批（本项目） | 实现简单、填充浪费小 | 需恢复顺序；批内仍受最长序列约束 | 离线批量 |
| 连续批处理 / 分页 KV cache（vLLM 一类） | 吞吐更高 | 要把约束解码接进引擎，工程重，本项目没有验证 | 线上大流量 |
| 连续分片 | 实现更直接 | 若数据按用户序排列，各分片长度分布可能不同 | 数据已打乱 |
| 候选存 JSON / CSV | 可读 | 体积大、读慢、类型不严 | 调试小样本 |
| 候选存 KV 库（Redis 等） | 线上按用户秒取 | 需要额外服务（本项目文档中作为生产映射，未实现） | 线上服务消费候选 |

### 2.6.5 关键设计 (e)：评测（HR / NDCG，先校验再计分，离线不过滤历史）

#### 做什么
`genrec.infer.evaluate` 先逐行校验候选文件，通过后才计算指标。每个样本只有一个真实目标，记目标在候选中的 1-based 排名 `r`（不在则 0）。`HR@k = 命中率 = 平均(1[1 <= r <= k])`；`NDCG@k = 平均(1[1 <= r <= k] / log2(r + 1))`（只有一个相关项时理想 DCG 为 1，不需要再归一）。`k` 取 {1, 5, 10, 20, 50} 中不超过 K 的值；另报告候选对目录的覆盖率（全部候选中不同商品数 / N）和前 10 个候选的覆盖率。

#### 输入与输出
- 输入：候选 parquet，目录大小 `N`（读自 `sid.npy`），要求的 `K`。
- 输出：`<split>.metrics.json`，含 `HR@k`、`NDCG@k`、`n_samples`、`K`、`coverage`、`coverage@10` 和配置快照；校验失败抛 `ValueError`。

#### 为什么这样设计、好处是什么
- **先校验再计分：** 每行必须恰好 K 个、互不重复、编号在 `[0, N)`、分数有限且不增、目标在范围内；缺列、长度不齐都会报错（测试覆盖）。原因是前面"恰好 50 个合法且不重复"是构造性论证，经过分片、合并、落盘之后仍要在文件层面再确认一次；否则重复项会白占名额、非法编号会让指标失真，而且错误会静默地改变 HR。
- **离线不过滤历史项。** 与 TIGER、LC-Rec 的评测方式一致（见项目 `evaluation-protocol.md`）。可比性提醒：向量召回基线在排序前把历史商品置为 `-inf`，而生成式候选不做此过滤，两者的过滤规则不同，对比时要说明。数据里同一用户同一商品只保留一次，所以目标不可能出现在历史里；离线不过滤只会让指标略偏低，不会偏高。服务时可以选择过滤（K = 50 时历史最多 20 个，最多挤掉 20 个名额，可后过滤或多取几个）。
- 指标定义集中在 `genrec.common.metrics` 一处实现，向量召回与生成式召回共用，避免两边算法不一致。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 单目标 HR / NDCG，校验后计分（本项目） | 口径简单、与文献一致，且文件层面可审计 | 只看一个正例 | 留一法评测 |
| 离线过滤历史项 | 更贴近线上"不重复推荐" | 与 TIGER / LC-Rec 口径不一致，不便对比 | 线上效果评估 |
| 采样负例评测（对 100 个负例排名） | 便宜 | 与全库排名的指标不一致，容易被高估 | 不推荐 |
| 增加多样性、长尾分桶指标（覆盖率、head/tail 切分） | 能看出是否塌缩到热门 | 要另外设计口径 | 本项目只报了覆盖率；分桶留作后续 |

### 2.6.6 本节引用（均取自已核实的研究文件）
- [De Cao 等 2021, Autoregressive Entity Retrieval (GENRE), ICLR 2021](https://arxiv.org/abs/2010.00904)：借鉴 3.1 节的"前缀树约束 beam 搜索"，每个节点列出允许的下一个 token，输出必为合法实体；掩码作用在对数概率上、不重新归一，本项目的 trie 与"全词表归一后掩码"都来自它，稠密张量化是本项目的工程选择。
- [Tay 等 2022, Transformer Memory as a Differentiable Search Index (DSI), NeurIPS 2022](https://arxiv.org/abs/2202.06991)：让 Transformer 直接生成文档标识符的生成式检索，并研究标识符的构造（如层次 k-means 得到的有语义结构的标识符），对应"商品用什么标识符"这个设计轴；本节不依赖它的解码细节。
- [Rajput 等 2023, Recommender Systems with Generative Retrieval (TIGER), NeurIPS 2023](https://arxiv.org/abs/2305.05065)：SID 生成式推荐的模板；报告无约束时 top-10 约 0.1% 到 1.6% 的 ID 非法，缓解办法是加大 beam 再过滤。
- [Zheng 等 2024, Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation (LC-Rec), ICDE 2024](https://arxiv.org/abs/2311.09049)：在 LLM 词表里追加 `<a_i><b_j>...` 索引 token、对索引 token 做 beam 搜索；其约束是层级掩码而非前缀树（见 research 的源码核对）。
- [Kong 等 2025, MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation](https://arxiv.org/abs/2510.24431)：用前缀哈希实现精确前缀树约束、不做长度归一化，并记录了 `do_sample` 默认值把约束 beam 变成采样的坑；本项目的参考解码显式传全部生成参数。
- [Ju 等 2025, Generative Recommendation with Semantic IDs: A Practitioner's Handbook (GRID)](https://arxiv.org/abs/2507.22224)：作为证据引用其"约束与自由 beam 在小目录上精度接近、无约束更便宜"的发现（T5 小模型从零训练，不是 1.5B LLM）。
- [Wu 等 2025, Constrained Auto-Regressive Decoding Constrains Generative Retrieval, SIGIR 2025](https://arxiv.org/abs/2504.09935)：约束解码的误差下界与 beam 搜索可能次优，用来说明"top-50 不保证是最可能的 50 个"。
- [Qu 等, TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendation, IEEE TKDE](https://arxiv.org/abs/2406.10450)：作为"避开自回归 beam 的检索式替代"出现在 trade-off 表。
- Hugging Face Transformers 文档 [generate / prefix_allowed_tokens_fn (v5.24.1)](https://huggingface.co/docs/transformers/main_classes/text_generation)：参考解码使用的接口，文档自己也引用 GENRE；`DynamicCache` 的 `batch_repeat_interleave` / `reorder_cache` 等 cache 接口取自已安装库源码（`transformers/cache_utils.py`、`generation/utils.py`）的核对记录，不是网页。
- 本项目自己的设计（无文献直接支撑）：稠密逐层转移表、全词表归一后再掩码并按 `B x K` 展开 cache 的批量实现、"分片交错合并 + 文件层面校验"。
