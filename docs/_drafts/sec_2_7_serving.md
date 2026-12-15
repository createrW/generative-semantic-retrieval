## 2.7 在线服务：同步 / 异步任务 / 近线刷新 / 离线批量

**先建立直觉。** 训练好的模型只是一个"函数"：给它用户历史，它吐出 50 个候选。服务层要回答的是另一类问题：很多人同时来问怎么办？有人一次要给 10 万个用户出候选怎么办？用户刚点了一件商品，候选要不要马上变？答案是同一个引擎配四种用法。下图是总览，引擎在整条推理链路里的位置见后面的图 2。

![图 13 在线服务的四条路径](figures/fig13_serving_paths.svg)

*图 13 在线服务的四条路径：同步微批与近线刷新共用缓存；同步微批、近线刷新、异步任务共用同一个单线程引擎（异步任务不经过缓存）；离线批量不走 HTTP。注：图中缓存键写成"hash(最近 20)"是简化画法，真实键还包含完整的排除集合，见 2.7.5。*

![图 2 推理链路](figures/fig02_inference_pipeline.svg)

*图 2 推理链路：服务层的 `recall_batch` 就是这条链路（prompt -> 约束 Beam Search -> 候选）的一次批量调用。*

**先澄清一个容易混淆的词：两种"异步"。** (1) **HTTP 层面**的同步/异步，看的是调用方：同步 = 发出请求后一直等到结果；异步 = 先拿一张"取餐号"（job id）就走，之后自己来查。(2) **Python `asyncio` 层面**的 `async/await`，是服务器内部的写法：让一个线程在等待时去处理别的请求。两者无关：我们的"同步接口" `POST /v1/recall` 在内部也是 `async def`，只是调用方感觉它是"请求-等待-响应"。下文说"同步/异步"一律指第一种，说 `asyncio` 时会明说。

**术语小抄**（首次出现前先在这里定义一次）：**事件循环**是 `asyncio` 里负责调度所有请求的那一个线程，它被阻塞，所有请求一起卡住；**executor** 是一个专门跑阻塞函数的线程池，这里只有 1 个线程；**future** 是"结果的占位符"，请求先拿到占位符，批推理完成后再往里填结果；**beam**（束）是解码时同时保留的候选路径数，beam 数 = 要生成的候选条数；**KV cache** 是解码时缓存下来的注意力中间结果，占显存，条数 x 长度越大越占；**背压**指系统忙不过来时主动拒绝新请求（503），而不是无限排队；**TTL / LRU** 是缓存的两种淘汰规则（超时淘汰 / 最久未用先淘汰）；**parquet** 是列式表格文件，候选表就存成它。

**本节对应的代码**：`genrec.serve.{app, batcher, jobs, stores, engine, schemas}`、`configs/serve.yaml`、`scripts/08_serve.sh`；约束的契约在 `.trellis/spec/serving/api-guidelines.md`。**关于数字**：本节的配置值来自 `configs/serve.yaml`（`Retry-After: 1` 与各状态码来自 `app.py`，请求长度上限来自 `schemas.py`），用户序列长度统计来自 `docs/results/data_stats.json`。**延迟和吞吐一个都没有实测**：真实 1.5B 模型还没训练，服务层只写了针对 `FakeEngine`（确定性假引擎）和极小的随机初始化 Qwen（CPU）的**正确性**测试（`tests/serve/` 共 48 个测试函数，是 grep 出来的函数个数，不是"通过个数"；撰写本节时没有重跑，通过情况以主会话的 pytest 输出为准）。所以本节不给任何延迟数字，只讲机制和显存算术；压测结果待云端训练后填入（见 `outputs/serve/` 下的压测记录，目前该文件不存在）。

两个定位说明。第一，整个系统是 YouTube 论文所说两阶段结构里的第一阶段：召回产出候选，独立的排序模型再精排（[Covington 等, RecSys 2016, Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)，借鉴：候选生成与排序分两个模型的架构框架），所以候选必须能落盘、能被排序模型复用。第二，"生成式语义 ID 检索的服务延迟与吞吐"研究记录没有找到公开写法（该检索并非穷尽，所以只能说"没找到"，不能说"不存在"），所以本节的具体取值和组合是本项目自己的工程设计，借用的是通用在线推理服务的成熟模式，不是某篇论文对本问题的直接结论。

### 2.7.0 四条路径一张表

| | ① 同步 `POST /v1/recall` | ② 近线 `POST /v1/events` | ③ 异步任务 `POST /v1/recall/jobs` | ④ 离线批量（命令行，不走 HTTP） |
|---|---|---|---|---|
| 谁来调用 | 线上业务：某个用户正在刷页面 | 行为日志管道：用户刚点了一个商品 | 数据/算法同学：给一批用户预出候选，喂排序模型 | 实验：对 val/test 全集出候选并评测（`genrec.infer.generate`，见 2.6.4） |
| 调用方等什么 | 一直等到 50 个候选返回（超时上限 `request_timeout_s = 10` 秒） | 只等"收到了"（202），不等推理 | 只等"收到了"（202 + job id），之后自己轮询 | 等整个脚本结束 |
| 结果多新 | 用请求发生时的历史；缓存命中也与当前历史严格对应（见 2.7.5） | 事件后等 `refresh_delay_ms = 50` 毫秒的合并窗口才开始后台重算；算完的时间取决于排队与批耗时（未测） | 每一块开始运行时从 `HistoryStore` 读到的最新历史（不是提交时刻的快照，同一任务里先后两块可能看到不同时刻的历史）；任务跑完才有结果 | 训练数据切分时的历史，不含线上新事件 |
| 成本 | 命中缓存几乎免费；未命中占一次批推理的一份 | 一次历史追加 + 后台一次推理 | 每 32 个用户一块推理，占用同一个 GPU 线程 | 吃满 GPU，无延迟要求，可多卡分片 |
| 结果去哪 | HTTP 响应体 | 缓存（下次同步请求直接命中） | parquet 文件（候选表模式，`outputs/serve/jobs/<job_id>.parquet`） | `outputs/candidates/<run>/<split>.parquet` |
| 出问题时 | 503（队列满，带 `Retry-After`）/ 504（超时）/ 500 | 刷新被丢弃，同步路径兜底 | 任务状态变 `failed` 并带错误信息 | 脚本报错退出，可按分片重跑 |

一句话选路径：**要一个人的候选并且现在就要，走①；刚发生了行为、想让下次更快更新鲜，走②；要一大批人的候选且不着急，走③；做实验评测，走④。** ③和④写出同样的候选表模式，区别在于③读的是线上最新历史且 `target = -1`（没有真值），④读的是切分好的样本且带真值用于算 HR。

### 2.7.1 关键设计 (a)：同步路径 `POST /v1/recall`

#### 做什么
调用方给出 `user_id`（服务端查历史）或直接给 `history`（`parent_asin` 列表，旧到新），服务返回 `k` 个合法、不重复的候选。步骤：校验 -> 取历史 -> 查缓存 -> 未命中则排进微批队列等推理 -> 去掉看过的商品、截断到 `k` -> 写缓存 -> 响应。

#### 输入与输出
请求与响应（字段见 `serve/schemas.py`）：

```json
POST /v1/recall
{ "user_id": "AE...", "history": ["B0...", "B0..."], "k": 50, "exclude_history": true }
-> 200
{ "user_id": "AE...", "cache_hit": false, "latency_ms": <本次请求耗时>,
  "candidates": [ { "item_id": "B0...", "item_idx": 123, "sid": "<a_1><b_2><c_3><d_0>", "score": -3.21 } ] }
```

`user_id` 与 `history` 至少给一个，两个都给时 `history` 优先；`history` 至少 1 项、至多 1000 项；`k` 取值 1 到 `max_k = 50`；`exclude_history` 默认 true。`score` 是模型对整条 SID 的对数概率（2.6.2），`sid` 是该商品的 4 个 token 字符串，`latency_ms` 包含排队等待时间。可直接复制的命令（取自 `app.py` 文档字符串）：

```bash
python -m genrec.serve.app --config configs/serve.yaml        # 或 scripts/08_serve.sh
curl -s localhost:8000/v1/recall -H 'content-type: application/json' -d '{"user_id": "AE...", "k": 50}'
curl -s localhost:8000/v1/recall -H 'content-type: application/json' \
  -d '{"history": ["B0...", "B0..."], "k": 10, "exclude_history": true}'
```

错误矩阵（每一行都有测试，`tests/serve/test_api_sync.py`）：

| 条件 | 状态码 | 说明 |
|---|---|---|
| `user_id` 与 `history` 都没给；`k < 1`；`history` 为空列表 | 422 | pydantic 校验错误 |
| `k > max_k` | 422 | 在处理函数里检查（上限来自配置），但返回与 pydantic 同形状的 422 |
| `history` 里有未知 `parent_asin` | 422 | `unknown item_id: ...` |
| 只给 `user_id` 且服务端没有这个用户 | 404 | `unknown user_id` |
| 微批队列已满 | 503 + `Retry-After: 1` | `overloaded`，立刻失败，不排队 |
| 排队加推理超过 `request_timeout_s` | 504 | `timeout` |
| 引擎抛异常 | 500 | `inference error`，异常写日志；服务继续可用 |

**一次同步请求的时间线**（示意：时间点只为说明机制，不是测量值）：

```
t=0 ms   A 到达 (user_id, k=50, 历史有 3 个不同商品)
         校验 -> 取历史 -> 缓存未命中 -> beams = 50 + 3 = 53 -> put_nowait 入队；A 的 10 ms 窗口从此刻算起
t=3 ms   B 到达 (history 模式, k=10, exclude_history=false) -> beams = 10 -> 入队
t=7 ms   C 到达 -> 入队
t=10 ms  窗口到期；批 = [A, B, C]；本批生成 gen_k = max(53, 10, ...) 条
         -> 单线程 executor 执行 engine.recall_batch([hA, hB, hC], gen_k)   (事件循环此时照常处理别的 HTTP)
t=推理结束  引擎返回 3 行；批处理器对每行：截到各自 beams -> 去掉 exclude -> 取前 k -> 解开各自的 future
         -> A/B/C 的处理函数醒来：写缓存、映射成 Candidate（item_id、sid）、返回 200
```

#### 为什么这样设计、好处是什么
- **先校验、先查缓存，再碰 GPU。** 所有 404/422 在进队列之前就返回，测试断言"错误请求不会触达引擎"（`engine.calls == []`）。缓存命中的请求完全不占队列和 GPU。
- **请求处理函数用 `async def` 并 `await` 批处理器的 future，而不是直接调模型。** 直接在 `async def` 里调阻塞的 `engine.recall_batch` 会冻结整个事件循环，健康检查和所有其他请求一起卡住（规范里的"Bad case"）。FastAPI 文档的说法是：阻塞代码要么放 `def`（由线程池运行），要么 `await` 真正可等待的东西（[FastAPI, Concurrency and async / await](https://fastapi.tiangolo.com/async/)，借鉴：`async def` 内不得阻塞）。
- **404 与 422 的分工清楚**：缺资源（用户不存在）是 404，请求内容本身不合法（商品 ID 不认识、k 越界）是 422，调用方一眼能判断是自己改请求还是换用户。
- **`history` 优先于 `user_id`**：允许"带着现场历史"的调用（实验、冷启动、预览），同时仍可用 `user_id` 参与缓存与近线失效。
- 504 的说明：RFC 9110 把 504 定义为网关/代理没等到上游响应（[Fielding 等编, RFC 9110 HTTP Semantics, IETF 2022](https://www.rfc-editor.org/rfc/rfc9110.html)，借鉴：202 / 503 + `Retry-After` / 504 的含义）；我们在应用内部也用 504 表示"等太久"，这是务实约定而非协议要求，换成 503 或 408 也说得通。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 同步 HTTP + 服务端微批（本项目） | 调用方简单；批的收益在服务端拿 | 单个请求要多等最多一个窗口；一个慢批会拖住后面的 | 单副本、低到中等并发的在线召回 |
| 每请求单独推理（不批） | 最简单，无额外等待 | 并发一高 GPU 空转，排队延迟暴涨 | 极低并发或调试 |
| gRPC / 流式返回 | 二进制、低开销、可流式 | 需要 proto 与网关配套；召回只有 50 条结果，流式意义不大 | 内部服务间调用、对序列化开销敏感 |
| 调用方自己攒批（客户端批量接口） | 服务端不用管窗口 | 复杂度推给每个调用方；用户之间无法共批 | 调用方本来就是批量作业（此时更适合③） |

### 2.7.2 关键设计 (b)：服务端微批（MicroBatcher）

#### 做什么
把"同一时刻陆续到达的多个请求"攒成一批，一次 `recall_batch` 跑完，再把结果按行分给各自的请求。规则：队列容量 `max_queue = 256`；凑够 `max_batch_size = 16` 条就立刻发，否则**从第一条入队时刻起**最多等 `max_wait_ms = 10`；批内不同请求要的候选数不同时，按批内最大的 `beams`（没有排除历史时 `beams = k`，见 2.7.5）生成，各自再截断；推理跑在**只有 1 个线程的专用 executor** 上。

#### 输入与输出
- 输入：`submit(history, k, exclude, beams)` 的一次调用（一个历史、要几个、要排除哪些商品、生成几条）。
- 输出：该请求自己的 `[(item_idx, score), ...]`，已去掉排除项、截断到 `k`；或者一个异常：队列满 -> `QueueFullError`（对外 503）、整批失败 -> 引擎异常（对外 500）、调用方放弃（超时）-> 该请求被跳过。
- 附带统计：`n_batches`、`n_requests`、`max_batch_seen`、`queue_depth`（`GET /v1/metrics` 可见；同一接口还给出最近 1000 个请求的 `latency_ms_p50` / `latency_ms_p95`，其中缓存命中与未命中混在一起，压测时要分开看）。

#### 为什么这样设计、好处是什么
- **为什么要攒批。** 一次前向的固定开销（读权重、启动 kernel）和批里的条数关系不大，多个请求共用一次前向，单位成本才低。Clipper 称之为 delayed batching：稍微晚一点发车，换来更大的批，类比 Nagle 算法；收益取决于"每批固定开销 / 每条可变开销"之比，对某个模型可能很大，对另一个可能为零（[Crankshaw 等, NSDI 2017, Clipper: A Low-Latency Online Prediction Serving System](https://arxiv.org/abs/1612.03079)，借鉴：有界等待的自适应批处理队列与批大小上限的思路）。TF-Serving 同样指出合并请求能提升吞吐、但要小心别伤害延迟（[Olston 等, NIPS 2017 ML Systems Workshop, TensorFlow-Serving: Flexible, High-Performance ML Serving](https://arxiv.org/abs/1712.06139)，借鉴：请求间批处理的收益与延迟代价）。Triton 的 `max_queue_delay_microseconds` 与 Ray Serve 的 `batch_wait_timeout_s`（默认 0.01 秒）是同一个旋钮的产品化（[NVIDIA, Triton Batchers 文档](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)、[Ray Serve, Dynamic Request Batching 文档](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html)，借鉴：窗口加批上限的参数设计）。我们的 `max_wait_ms = 10` 与 Ray Serve 默认值同量级，是起始值，不是针对本模型调出来的；本模型到底值不值得等，要用真实引擎测（待云端训练后填入）。
- **窗口从"第一条入队时刻"算，而不是从"工人取到它的时刻"算。** 否则一个已经在队里等了整整一批推理时间的请求，还要再被多等一个窗口。测试 `test_wait_window_starts_at_enqueue_time_not_at_dequeue_time` 专门锁住这一点；已在队里的请求即使超过窗口也会被一次性装进批里（直到装满）。这一条是本项目自己的细节处理，Triton 等文档里没有直接对应的说明。
- **单线程 executor。** 推理是阻塞调用，必须离开事件循环线程，否则健康检查、缓存命中、任务轮询全部卡死（测试 `test_event_loop_stays_responsive_during_inference`、`test_engine_runs_off_the_event_loop_thread`）。限制为 1 个线程，是因为一块 GPU 同时只应有一个推理在跑：批次在设备上天然串行，不需要任何锁。Python 文档提醒 CPU 密集的纯 Python 代码应优先放进程池，线程只适合等待型的阻塞调用（[Python 文档, asyncio Event loop](https://docs.python.org/3/library/asyncio-eventloop.html)，借鉴：`run_in_executor` 与"阻塞会冻结循环"的说明）。我们仍然用线程，理由是设计判断而非文档结论：模型前向主要在 PyTorch 的 C++/CUDA 算子里，这些算子运行时不占 Python 的全局解释器锁（GIL），事件循环线程因此仍有机会运行；这一点没有在本项目里单独测量，只有 `test_event_loop_stays_responsive_during_inference`（假引擎，`time.sleep` 式阻塞）验证了"推理在线程里时循环不被卡住"。另外，FastAPI 的同步（`def`）处理函数会跑在一个默认上限 40 线程的线程池里（[AnyIO, Working with threads](https://anyio.readthedocs.io/en/stable/threads.html)，借鉴：40 线程默认上限；研究记录没有逐行核实 FastAPI 用的正是这个限额）。我们的处理函数全是 `async def`，不进那个线程池，专用 executor 与它互不挤占。
- **有界队列 + `put_nowait`。** 队满时立刻抛 `QueueFullError`，对外 503 + `Retry-After: 1`，而不是让请求在无界队列里越排越长直到超时雪崩（`asyncio.Queue` 的 `put_nowait` 满了就抛 `QueueFull`，[Python 文档, asyncio Queues](https://docs.python.org/3/library/asyncio-queue.html)，借鉴：该语义；503 + `Retry-After` 的含义借自 RFC 9110，Triton 的 `max_queue_size` 是同类做法）。**注意一个没测过的参数耦合**：队列 256 条、每批 16 条，意味着队尾要等约 16 个批；这 16 个批能否在 `request_timeout_s = 10` 秒内跑完取决于单批耗时（未测）。若单批很慢，用户会先看到 504 而不是 503，`max_queue` 和 `request_timeout_s` 必须在拿到真实批耗时后一起调。
- **失败隔离。** 引擎对一整批抛异常时，该批所有请求一起失败（500），但批处理器记录日志后继续处理下一批（测试 `test_engine_failure_fails_the_batch_only`、`test_engine_failure_is_500_and_service_survives`）。代价要说清楚：一个让引擎崩溃的"毒请求"会连累同批的其他请求；我们没有做"批失败后逐条重试"。
- **超时不拖累别人。** 调用方 `wait_for` 超时会取消自己的 future，批处理器组批时跳过已取消的请求；若它所在的批已经在跑，结果算出来后丢弃（`test_cancelled_request_is_skipped`）。因此一个超时的请求最多白占一份 GPU，不会取消整批。
- **停止时不挂死。** `stop()` 会让所有仍在队里、或正在组批的请求以 "batcher stopped" 失败，而不是永远等待。
- **为什么不用连续批处理（continuous / iteration-level batching）。** Orca 的迭代级调度让已完成的请求随时离开、新请求随时加入，所以在输出长度不一的文本生成里最有用（[Yu 等, OSDI 2022, Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)，借鉴：迭代级调度的动机；"输出长度不一时才有用"是研究记录对其摘要的解读，摘要本身写的只是做完的请求提前返回、新请求不必等待就能加入）；vLLM 用 PagedAttention 消除 KV cache 碎片，使更多请求能同批，并报告相对 FasterTransformer 与 Orca 约 2 到 4 倍吞吐（[Kwon 等, SOSP 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)，借鉴：KV cache 碎片会限制批大小、可跨序列共享；连续批处理本身是 vLLM 的核心特性，见 [vLLM 文档](https://docs.vllm.ai/en/latest/)）。**我们的解码恰好 4 步，批里所有请求在同一步一起结束**，没有"短请求等长请求"的拖尾，迭代级调度没有可省的东西，却要付出自定义调度器、分页 KV 以及与前缀树掩码 beam search 集成的成本。这是设计推理，不是引文里的结论。
- **真正会涨的是 KV 显存，它决定批大小上限。** Qwen2.5-1.5B 为 28 层、2 个 KV 头、head_dim 128（配置来自 [Qwen2.5-1.5B `config.json`](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json)，head_dim 与字节数是推导）：每个 token 每个 beam 行占 `2(K 和 V) x 28 层 x 2 个 KV 头 x 128 维 x 2 字节(bf16) = 28,672 字节`，约 29 KB（下文 GB 按 10^9 字节算）。我们的引擎对每个样本只算一次 prompt、再展开成 beam 行（2.6.2）。按 2.6.2 的口径取 T = 128：在线批 `16 x 50 = 800` 行约 `800 x 128 x 28,672` = 2.9 GB；异步任务的块是 32 个用户（`job_chunk_size = 32`，比在线批大），`32 x 50 = 1600` 行约 5.9 GB（推导，未实测）；如果一个 `exclude_history` 请求把批的生成数抬到 `max_beams = 80`，在线批会变成 `16 x 80 = 1280` 行约 4.7 GB。**批大小和 beam 数是显存的两个旋钮，都没有在真实模型上测过**，需要云端做一次显存与耗时的微基准。让 prompt 部分的 KV 在 50 个 beam 间共享（prompt 占了 T 里的大头），去掉其中的 50 倍系数，是 PagedAttention 思路的升级路径，本项目没有做。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 请求级微批 + 有界等待（本项目） | 实现小（一个 asyncio 队列 + 一个线程）；定长解码下批内同时结束 | 单请求最多多等一个窗口；beam 展开的 KV 限制批大小；一个慢批阻塞队列 | 固定步数、单卡单副本 |
| 不批 | 零额外延迟，最简单 | GPU 利用率低，高并发时排队暴涨 | 极低并发 |
| 连续批处理（Orca / vLLM） | 变长输出时吞吐最高 | 自定义调度器与分页 KV；与前缀树约束 beam 的集成成本高；引擎绑定 | 输出长度差异大的文本生成 |
| Clipper 式自适应批大小（AIMD：加性增、遇超 SLO 乘性减 10%） | 自动适应容量变化 | 需要先有真实批耗时作为反馈信号 | 做完压测之后，可在静态 `max_batch_size` 上加 |
| 把引擎换成 Triton / vLLM 服务 | 现成的批、队列、监控 | 要把"前缀树掩码 + 自定义 beam"接进去需要额外工程（本项目没有验证可行性），多一跳网络 | 引擎换成标准生成模型时 |
| 独立推理进程 / gRPC 推理服务 | 与 HTTP 层隔离，可独立扩缩 | 多一跳序列化与部署复杂度 | 多副本、模型更新频繁 |

### 2.7.3 关键设计 (c)：异步任务路径（202 + 轮询 + 候选 parquet）

#### 做什么
`POST /v1/recall/jobs` 只做三件事：校验、登记、入队，然后立刻返回 202 与 `job_id`（同时带 `Location` 头）。后台一个 worker 协程取任务，把用户每 `job_chunk_size = 32` 个切成一块，通过 `run_exclusive` 把每一块交给**与同步路径同一个**单线程 executor 执行，全部完成后把结果写成一个 parquet。调用方用 `GET /v1/recall/jobs/{job_id}` 轮询。

#### 输入与输出
- 输入：`{"user_ids": [...], "k": 50}`，`user_ids` 1 到 100,000 个，`k` 1 到 `max_k`；所有用户必须已知，否则 404 `unknown user_id: <id>`（整个任务不创建）。
- 输出：`202 {"job_id": "...", "status": "queued"}`。状态查询 `{job_id, status, total, done, result_path, error}`，状态机 `queued -> running -> succeeded | failed`，`done` 随块推进。结果文件 `outputs/serve/jobs/<job_id>.parquet`，列为 `user_idx:int32`、`target:int32`（恒为 -1，表示没有真值）、`cand_items:list<int32>`、`cand_scores:list<float32>`（每行列表长度都是 `k`），每个请求用户一行、顺序与请求一致，候选 `k` 个互不相同、分数不增（测试 `test_job_lifecycle_and_result_schema`）。任务给的是**模型原始 top-k，不剔除历史商品**，剔除交给下游排序模型。

```bash
curl -s -i localhost:8000/v1/recall/jobs -H 'content-type: application/json' \
  -d '{"user_ids": ["AE...", "AF..."], "k": 50}'          # 202 + job_id
curl -s localhost:8000/v1/recall/jobs/<job_id>             # status, result_path
```

**一次异步任务的时间线**（示意：70 个用户，`k = 50`）：

```
POST  -> 校验、登记 job (queued)、入队 -> 立刻 202 + job_id（调用方可断开）
worker 取到任务 -> running
   块1: 用户 1-32  -> run_exclusive(recall_batch(32 个历史, 50)) -> done=32
   块2: 用户 33-64 -> 同上                                        -> done=64   (块与块之间，排队中的在线批可以插进来)
   块3: 用户 65-70 -> 同上                                        -> done=70
全部完成 -> 在线程里写 parquet -> result_path 填好 -> succeeded
GET   -> {status: succeeded, total: 70, done: 70, result_path: ".../<job_id>.parquet"}  -> 排序模型读取该文件
```

#### 为什么这样设计、好处是什么
- **为什么用 202 + 状态资源，而不是让请求挂着。** 批量生成要几分钟到几小时，客户端连接、网关超时都撑不住，而且 HTTP 没有"事后把最终状态码补发给你"的机制，所以必须有一个可查询的状态资源（[RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html)，借鉴：202 的含义与该限制；[Microsoft Azure Architecture Center, Asynchronous Request-Reply Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/asynchronous-request-reply)，借鉴：202 + `Location` + 状态端点 + 先校验后受理的流程）。结果是文件而不是响应体：排序模型是独立训练、独立重启的批消费者，读一个 parquet 就够，不必再加载 1.5B 生成模型。
- **用进程内 worker，而不是 FastAPI `BackgroundTasks`。** `BackgroundTasks` 适合发邮件这类小事，重计算应交给 Celery 之类（[FastAPI, Background Tasks](https://fastapi.tiangolo.com/tutorial/background-tasks/)，借鉴：该划分）。但我们的"重活"要用本进程里的 GPU 模型对象，所以用一个常驻 worker 协程，并与 lifespan 绑定启停（[FastAPI, Lifespan Events](https://fastapi.tiangolo.com/advanced/events/)，借鉴：在 lifespan 里启动与关闭后台 worker；注意本项目的模型不是在 lifespan 里加载的，而是 `main()` 先建好引擎再启动 uvicorn，lifespan 只管批处理器与任务 worker）。
- **分块执行，与在线请求交错。** 若一个 10 万用户的任务一口气占住 GPU，在线请求会被饿死。分成 32 用户一块，每块在同一个单线程 executor 里先进先出，块与块之间在线批能插进来（测试 `test_online_requests_interleave_with_job_chunks`：任务运行中，在线请求在任务完成前就被服务）。**限度**：在线批最多要等"正在跑的那一块"结束；一块的耗时没测过，所以对在线 p99 的影响是未知项。
- **失败要有交代。** 引擎在某块抛异常，任务变 `failed` 并带错误信息（`"RuntimeError: gpu on fire"`），worker 继续接下一个任务；服务关闭时尚未完成的任务被标记为 `failed`（"server stopped before the job finished"），不会永远停在 `running`。
- **产品化模式里这条路上的做法，我们没有全做**：Azure 模式还建议完成时返回 303、对结果设保留期、支持取消、用 `Idempotency-Key` 防重复提交。本项目都没有做：重复 POST 会得到两个任务；任务没有取消；`createdAt` 之类字段不存在；结果文件不会自动清理。这些是已知缺口，不是设计选择。
- 业界旁证（只是类比）：OneRec 在 RL 训练里把样本生成解耦成外部推理服务（每个请求生成 512 个商品，权重经消息队列每 1000 步推送过去）；研究记录把它当作"批量生成服务与实时服务分离"的旁证，但它是训练侧的服务，不是线上召回服务（[Zhou 等, arXiv 2506.13695, OneRec Technical Report](https://arxiv.org/abs/2506.13695)，借鉴：批量生成与实时服务解耦的思路）。我们是单进程内的小号版本。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 202 + 轮询 + 结果文件（本项目） | 客户端断开也不影响；实现简单；轮询成本可忽略 | 任务状态在内存里，重启即丢（文件保留）；无取消、无幂等、无保留期 | 批量消费者、单副本、结果可重算 |
| 同步长请求（一直挂着） | 调用方最省事 | 超时、断连、网关限制；任务无法与在线流量分级 | 几十个用户以内的小批量 |
| 回调 / webhook | 不用轮询，完成即通知 | 需要对方可被回调、要处理重试与鉴权 | 调用方是长期运行的服务 |
| WebSocket / SSE 推送进度 | 实时进度 | 长连接管理复杂；Azure 页面本身也说这些可用时不必用轮询 | 需要进度条的交互界面 |
| 外部队列（Redis Streams 或 Celery） | 重启不丢、多 GPU worker 竞争消费、有确认与重试 | 多一个 Redis 要运维；至少一次投递，任务必须幂等；Celery 默认预取 4 条，长 GPU 任务要改成 1 | 多副本、任务必须扛重启 |
| 直接用离线脚本（④） | 吃满 GPU、可多卡分片 | 没有服务化入口，用不了线上最新历史 | 一次性全量评测 |

### 2.7.4 关键设计 (d)：近线路径 `POST /v1/events`（追加历史、失效缓存、合并刷新）

#### 做什么
用户刚交互了一个商品，调用方把事件告诉服务：先把商品**追加到该用户历史末尾**（新用户则创建），再**让该用户的缓存全部失效**，然后安排一次**后台刷新**：等一个很短的合并窗口（`refresh_delay_ms = 50`），用最新历史重算并把结果写回缓存。接口立刻返回 202，不等推理。

#### 输入与输出
- 输入：`{"user_id": "...", "item_id": "B0...", "timestamp": 1700000000000}`（`timestamp` 可省）。
- 输出：`202 {"accepted": true, "refresh_scheduled": true}`（`refresh_on_event = false` 时第二项为 false）。未知 `item_id` 返回 422 且历史不变。
- 副作用：`HistoryStore` 末尾多一项；该用户缓存条目清空；之后一次后台推理，结果以 `k = num_beams = 50`、`exclude_history = true` 写入缓存。

```bash
curl -s localhost:8000/v1/events -H 'content-type: application/json' \
  -d '{"user_id": "AE...", "item_id": "B0...", "timestamp": 1700000000000}'
```

#### 为什么这样设计、好处是什么
- **"先写存储，再让缓存失效"的顺序。** 反过来，可能在失效之后、写入之前被别的请求读到旧历史并重新缓存下旧结果（[Microsoft Azure Architecture Center, Cache-Aside Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/cache-aside)，借鉴：未命中时加载并回填、写时先更新存储再失效、TTL/LRU 的取值权衡）。
- **同一用户短时间内的多个事件合并成一次刷新**：第一个事件开一个 50 ms 的窗口，窗口内到达的事件只追加历史、不再新开刷新，窗口结束时用最新历史算一次（测试 `test_event_burst_is_coalesced_into_one_refresh`：3 个事件，1 次刷新、1 次引擎调用）。好处是连点不会产生一串重复推理；代价是窗口很短，间隔几秒的事件仍会各自触发一次完整刷新。
- **刷新走与同步路径同一条缓存 -> 微批 -> 引擎的通道**，所以它自动享受批处理，也自动受 503/504 约束；过载时刷新直接丢弃（只记一条警告日志），缓存因此留空，下次同步请求会未命中并自己重算，同步路径兜底，正确性不受影响。
- **好处：热用户的下一次请求变成缓存命中**，因为刷新用的正是同步请求的默认形状。业界公开资料里，OneRec 报告在高峰把额外生成的候选放进"缓存池"、高负载时读缓存，并明确写到先前的缓存"大幅牺牲了时效"（[OneRec Technical Report, 附录 B](https://arxiv.org/abs/2506.13695)，借鉴：预计算候选 + 实时生成的混合思路与时效/资源的权衡）。我们的刷新是用事件触发的重算去收窄这个时效差。
- **要说清的局限**：(1) 刷新只预热默认形状（`k = 50`、`exclude_history = true`），请求别的 `k` 仍会未命中；(2) 每个事件都会花一次 GPU 推理，即使用户再也不回来（"给不活跃用户做无用功"，研究记录列为预计算方案的固有代价）；(3) 刷新与在线请求排同一个队列，没有优先级；(4) `timestamp` 字段目前被接收但**没有被使用**，历史按到达顺序追加；(5) 事件只存在内存里，重启即丢，也不写回 `sequences.parquet`，且同一事件重复发送会追加两次。(6) "近线 / 在线 / 离线"的三分法常被追溯到 Netflix 2013 年的技术博客，但研究记录里该原文无法打开（HTTP 403），属于未核实来源，所以本文不引用它。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 事件 -> 追加 + 失效 + 合并刷新（本项目） | 热用户下次直接命中；突发事件不重复算 | 为不回来的用户白算；刷新与在线抢队列、没有优先级；内存态 | 单副本演示、事件量小 |
| 只靠 TTL，不做失效与刷新 | 最简单 | 若缓存键只含 `user_id`，历史变了也要等过期，用户刚点的东西迟迟不影响候选；本项目的键含历史摘要，不会读到旧结果，但下一次请求必然未命中、要自己等一次推理 | 对时效不敏感，或没有预算做后台推理 |
| 完全实时（不缓存、不刷新） | 永远最新、无失效逻辑 | GPU 成本随 QPS 线性增长，尾延迟受排队影响 | 低 QPS、单次请求价值高 |
| 完全预计算（离线全量 + 缓存） | 读最便宜，GPU 故障也能服务 | 事件之后过期；全量算很贵，大量给不活跃用户 | 用户基数大、口味稳定、延迟极严 |
| 事件流（Kafka / Redis Streams）驱动 worker | 持久、可重放、可多消费者；按 `user_id` 分区天然保序、可按键合并 | 重，要运维；对单 GPU 项目过度 | 事件需要被特征库、训练等多方消费 |

### 2.7.5 关键设计 (e)：缓存键与 `exclude_history` 的 beam 预算

#### 做什么
(1) 缓存：进程内 LRU（最久未用先淘汰）+ TTL（超时失效），容量 `cache_max_entries = 100000` 条，存活 `cache_ttl_s = 600` 秒。(2) `exclude_history = true` 时，模型自己可能把"用户已经买过的商品"排得很靠前，剔除后可能不够 `k` 个，所以先多生成再剔除。

#### 输入与输出
- 缓存键：`(user_id 或 "", blake2b 摘要, k, exclude_history)`；摘要覆盖"**历史末尾 `max_history` 项**（与 prompt 实际看到的一致；`max_history` 来自引擎从训练目录元数据 `genrec_meta.json` 读到的值，元数据里没有时加载器缺省为 20；只有引擎没有暴露该属性时才回退到 `serve.max_history = 20`）"以及"**完整的排除集合**"（`exclude_history = true` 时是历史里所有不同的商品；为 false 时排除集合为空，只有末尾那段进摘要）。值：`[(item_idx, score), ...]`。
- beam 预算：`beams = min(k + |不同历史商品数|, max(max_beams, k), n_items)`，`max_beams = 80`；批处理器生成 `beams` 条，丢掉排除项，再取前 `k`。

**例子**（`k = 50`）：历史有 3 个不同商品 -> 生成 53 条，剔除后恰好够 50（测试里用"永远把 0、1、2... 排在前面"的常量引擎验证：历史含 0 和 2，`k = 4` 时引擎被调用的 beam 数是 `4 + 2 = 6`，返回 `[1, 3, 4, 5]`）。历史有 40 个不同商品 -> 想生成 90 条，但被 `max_beams = 80` 截断，最坏情况 40 个都排在前 80 里，只剩 40 个，**少于 `k`**。

#### 为什么这样设计、好处是什么
- **键里放历史摘要，缓存就不会返回"过期历史"的结果。** 同一用户历史一变，键就变，旧条目永远命中不到。测试 `test_event_during_inflight_request_cannot_leave_a_stale_cache_entry`：一个请求在推理途中，来了该用户的新事件，之后的请求不会读到那条用旧历史算出的结果。**坦白一点**：正因为键里有摘要，事件触发的"失效"主要是回收内存，真正的价值是随后的刷新让下一次请求命中；TTL 是兜底和限制内存，因为进程内模型在运行期间不会变。Clipper 也有带 LRU/CLOCK 淘汰的预测缓存，作为"部分预物化"（[Crankshaw 等 2017](https://arxiv.org/abs/1612.03079)，借鉴：预测缓存与淘汰策略）。
- **摘要里包含完整排除集合而不是只含末尾 20 项。** 因为排除用的是全部历史，而 prompt 只看末尾 20 项；两个人末尾相同、更早的历史不同，结果应不同（任务设计里最初只哈希末尾，复核后收紧，是已记录的偏离项）。
- **进程内缓存的限度**：多副本时每个副本各一份、会不一致，需要共享缓存（Azure 的 Cache-Aside 页面明确指出本地缓存会"迅速变得不一致"，见 2.7.7）。
- **TTL 取多长是权衡**：太短会抖动，太长会陈旧；600 秒是起始值，没有针对访问模式调过。
- **`exclude_history` 的预算为什么是"历史条数 + k"并设上限。** 最坏情况所有历史商品都在最前面，所以多要 `|历史|` 条就一定够；上限 `max_beams = 80` 是为了不让显存与耗时被超长历史拖垮（见 2.7.2 的 KV 算术）。数据里用户序列长度均值约 8.1、中位数 6、第 99 百分位 31、最大 204（`docs/results/data_stats.json` 的 `seq_len_mean`、`seq_len_median`、`user_len_p99`、`seq_len_max`），不同商品数超过 30 的用户至多是长度达到 31 以上的那一小部分，约 1% 量级，是少数，但存在。
- **同批共用最大的 beam 数**：一个要 80 条的请求会把整批的生成数抬到 80，其他请求也跟着多算（批处理器按批内最大 `beams` 生成）。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 键含历史摘要 + TTL + LRU（本项目） | 不会返回旧历史的结果；实现很小 | 进程内、不共享；历史一变整条失效 | 单副本 |
| 键只含 `user_id`，靠事件失效 | 键简单；命中率高 | 失效漏一次就读到旧结果；与"事件在飞行中到达"的竞争难防 | 事件处理严格有序时 |
| 共享缓存（Redis） | 多副本一致、重启不丢 | 多一跳网络；要运维 | 多副本 |
| 排除放进解码（把已看商品在前缀树里临时屏蔽） | 恰好 `k` 个，不用多生成 | 每个请求的屏蔽集合不同，要改解码器让最后一层的掩码按行不同（本项目没有做，成本未评估） | 对"恰好 k 个"有硬要求、历史很长时 |
| 不排除，交给排序模型剔除 | 召回最简单（异步任务就是这样做） | 召回名额被浪费在已看商品上 | 排序模型本来就带历史过滤 |

### 2.7.6 关键设计 (f)：引擎抽象（`RecallEngine` 协议、`FakeEngine`、`GenerativeRecallEngine`）

#### 做什么
批处理器和任务管理器只认一个接口：`recall_batch(histories, k)`，一个阻塞函数。`GenerativeRecallEngine`（真实引擎）与 `FakeEngine`（测试用）实现它，应用工厂 `create_app(engine, cfg, ...)` 把引擎注入进去。

#### 输入与输出
- 输入：`histories: list[list[int]]`（每个是 `item_idx` 列表，旧到新）与 `k`。
- 输出：每个历史一行，`k` 个 `(item_idx, score)`，互不相同、分数从高到低。
- `GenerativeRecallEngine.from_config`：从 `model_dir` 读模型与分词器，读训练时写下的 `genrec_meta.json` 里的 `prompt_style` 与 `max_history`，读 `data/sid/sid.npy`，建前缀树放到设备上；`recall_batch` 内部直接调用离线推理用的 `generate_candidates` 和约束 beam search（2.6）。
- `FakeEngine`：用 `(种子, 历史)` 哈希出确定性分数，可注入延迟和故障，并记录每次调用的批大小，所以微批、背压、超时、任务失败都能在没有 GPU 的机器上断言。

#### 为什么这样设计、好处是什么
- **线上与训练、离线推理用同一个 prompt 构造器和同一份解码代码。** prompt 只通过训练目录里的元数据构造（缺失会打印"用默认值"的警告），不会出现"线上拼的 prompt 与训练略有不同"这类静默错误。测试 `test_engine_matches_direct_beam_search_and_uses_run_meta` 在极小模型上验证：引擎的候选与直接调用 beam search 一致，且批内与单独推理的分数在 1e-3 内一致（随机小模型接近均匀分布，批处理只带来约 1e-5 量级扰动，会打乱近似并列的排序，所以只比较分数）。
- **接口足够窄，换实现不改上层。** 想换成 Triton / vLLM / 远程推理服务，只要实现同一个方法。引擎不需要加锁，因为它永远只被那一个线程调用。
- **假引擎让"并发语义"可以确定性地测试**，不依赖 GPU 与真实模型（`tests/serve/test_engine_integration.py` 的 3 个测试里，1 个把引擎与直接调用 beam search 对拍，1 个用极小真实模型走完 HTTP 层：4 个并发请求共用批、按历史请求、任务成功，1 个检查 `--help`；其余测试都用假引擎）。
- 老实说明：这些测试证明的是**正确性与机制**（该批的批、该拒的拒、该失败的失败），不证明**性能**。真实 1.5B 模型下的批耗时、显存峰值、吞吐，都是待云端训练后填入的未测项。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 协议 + 进程内引擎（本项目） | 零额外进程；测试用假引擎；与离线代码共用 | 模型与 HTTP 服务同进程，一崩全崩；模型更新要重启 | 单副本、项目规模 |
| 引擎作为独立推理服务（gRPC / Triton / vLLM） | 隔离、可独立扩缩、热更新 | 多一跳；自定义约束 beam 难以放进标准引擎 | 多副本、模型频繁更新 |
| 直接在处理函数里写死模型调用 | 少一层抽象 | 无法确定性测试；容易写成阻塞调用 | 一次性脚本 |

### 2.7.7 关键设计 (g)：从单进程到生产的映射

#### 做什么
把本项目里每个"进程内的替身"对应到生产系统里的真实组件，说明升级时哪些接口是接缝、哪些代码要改。当前形态：一个 uvicorn 进程、一个模型副本，所有状态在内存里。

#### 输入与输出
输入是"现在的类"，输出是"生产里换成什么"：

| 进程内组件 | 生产里对应 | 要改什么 |
|---|---|---|
| `CandidateCache`（LRU + TTL，键含历史摘要） | Redis（共享缓存；原生 TTL；键不变） | 实现同样的 `get/put/invalidate_user`；按用户的失效需要用 key 前缀或集合维护 |
| `HistoryStore`（内存，事件追加） | 特征库 / Redis / 数据库；事件走 Kafka 或 Redis Streams（按 `user_id` 分区保序） | 事件持久化、去重；`timestamp` 真正用起来；与 `sequences.parquet` 的来源对齐 |
| `JobManager` + 内存状态字典 | Redis Streams 消费者组或 Celery；任务状态放 Redis / 数据库 | 重启可恢复；确认与重试（任务要幂等）；加 `Idempotency-Key`、取消、保留期；对"任务队列深度"加上限 |
| `CandidateStore`（本地 parquet） | 对象存储或键值库，排序模型按（模型版本、用户）读取 | 候选表里加模型版本 / 前缀树哈希，避免排序模型混用不同版本 |
| `MicroBatcher`（进程内队列 + 线程） | **仍留在进程内**，每个副本一份 | 不变。经过消息代理多一跳会吃掉 10 ms 级的窗口，且模型权重无法跨进程共享而不复制 |
| 单进程 uvicorn | 多副本 + 负载均衡 + 就绪探针 | 503 + `Retry-After` 由网关感知并重试；`/healthz` 要区分"进程活着"与"模型已加载" |

#### 为什么这样设计、好处是什么
- 同步微批路径必须在进程内：它和模型对象、GPU 线程在同一个事件循环里，跨进程要付网络一跳和序列化，窗口只有 10 ms 级。任务和近线刷新能容忍延迟、也受益于持久化，但在单副本、结果可重算的前提下，进程内队列加落盘的 parquet 可以让项目在笔记本和 Colab 上直接跑；`JobManager`、`CandidateCache`、`CandidateStore` 是预留的接缝。
- 各组件的事实依据（研究记录里逐项核实）：Redis Streams 提供消费者组与 `XACK` / `XAUTOCLAIM` 的确认与接管（[Redis 文档, Streams](https://redis.io/docs/latest/develop/data-types/streams/)，借鉴：消费者组与确认/恢复机制）；Celery 的 `task_acks_late`、`worker_prefetch_multiplier`（默认 4，长 GPU 任务应设为 1）、`result_expires`（默认 1 天）（[Celery 文档, Introduction](https://docs.celeryq.dev/en/stable/getting-started/introduction.html) 与 [Configuration and defaults](https://docs.celeryq.dev/en/stable/userguide/configuration.html)，借鉴：broker/worker/结果存储模型与这些默认值）；Kafka 的主题分区、同键同分区保序、持久复制、读后不删除（[Apache Kafka 文档, Introduction](https://kafka.apache.org/intro)，借鉴：这些性质，用于事件流）。TF-Serving 的做法也值得一提：多个批处理队列轮询地使用同一块设备，所以日后同时服务两个模型版本（灰度）时，可以按版本各开一个队列（[Olston 等 2017](https://arxiv.org/abs/1712.06139)，借鉴：多队列共享设备）。
- 工业界的量级参照，只用来理解模式而不是比数字：OneRec 报告的线上要求是 QPS 超过 40 万、延迟低于 500 ms，并称结合批处理与 MPS 得到 5 倍吞吐（[Zhou 等 2025, OneRec Technical Report](https://arxiv.org/abs/2506.13695)，借鉴：约束与"批处理带来吞吐"的方向）；HSTU 的 M-FALCON 用微批加跨请求 KV 复用控制排序阶段的尾延迟（[Zhai 等, ICML 2024, Actions Speak Louder than Words](https://arxiv.org/abs/2402.17152)，借鉴：微批 + KV 复用是生成式推荐保尾延迟的公开做法；它是排序阶段技术，本项目没有用）。它们的规模、硬件、模型都与本项目单副本 1.5B 差得很远，不要拿它们的数字当我们的预期。

#### 其他实现方式与 trade-off
| 方案 | 优点 | 缺点 | 何时选它 |
|---|---|---|---|
| 全进程内（本项目） | 零依赖，笔记本能跑；接口清楚 | 状态不跨副本、不扛重启 | 单副本、项目与演示 |
| Redis 作缓存 + 任务队列，批处理器仍在进程内 | 多副本共享、重启可恢复、运维成本适中 | 多一个 Redis；至少一次投递要求任务幂等 | 多副本、任务需要扛重启 |
| Kafka + 独立刷新服务 | 事件可重放、多方消费 | 集群运维重；对单 GPU 过度 | 事件需被特征库、训练、风控共享 |
| 全部交给托管推理平台 | 运维最省 | 前缀树约束 beam、候选落盘等要适配平台；成本高 | 团队没有运维力量时 |

### 2.7.8 已知限制与诚实声明（汇总）

以下来自任务的"已接受偏离项"（`.trellis/tasks/archive/2026-11/11-26-c08-serve/design.md`）或对 `src/genrec/serve/` 的代码核对：

1. **延迟与吞吐没有任何实测。** 只有 `FakeEngine` 与极小随机模型（CPU）的正确性测试；真实 1.5B 模型的批耗时、显存峰值、`max_wait_ms` / `max_batch_size` / `max_queue` / `request_timeout_s` 的合适取值，均待云端训练后填入（尚无压测脚本与结果文件）。本节的显存数字是算术推导（每 token 每 beam 行 28,672 字节），不是测量。
2. **任务状态在内存里**，重启后丢失（parquet 文件保留）；关闭时未完成的任务被标记 `failed`。任务没有取消、幂等键、保留期，也没有部分失败的逐用户记录：某一块失败则整个任务失败、不产出文件。
3. **创建任务没有队列深度上限**：单任务最多 10 万用户，但任务个数不限；很多大任务会无限排队占内存并长期占用 GPU 线程。
4. **`exclude_history` 时可能不足 `k` 条**：当不同历史商品数超过 `max_beams - k`（默认 `80 - 50 = 30`）时。异步任务不剔除历史，所以每行恰为 `k` 条。
5. **近线只预热默认形状**（`k = 50`、`exclude_history = true`）；事件的 `timestamp` 未使用；事件只在内存里、不去重、不写回数据文件。
6. **失败粒度是"整批"**：引擎对一批抛异常，批内所有请求一起 500；不做逐条重试。
7. **任务块（32 个用户）比在线批（16）大**，在线请求最多要多等一块任务的时间；块耗时未测。
8. **缓存是进程内的**：多副本会各存一份且不一致；`/healthz` 在引擎构造完才起服务，所以"能响应"即"模型已加载"，但没有区分存活与就绪。
9. **事件创建的新用户在任务结果里 `user_idx = -1`**（`HistoryStore.user_idx` 对运行期新建用户返回 -1），下游排序模型按 `user_idx` 对齐时要特殊处理。
10. **延迟分位数只是计数器**：`/v1/metrics` 的 p50 / p95 取最近 1000 个请求、缓存命中与未命中混算，目前没有任何实测值，也没有独立的压测脚本。
11. 本节的组合方式（有界窗口微批 + 单线程 executor + 与任务共享线程的分块 + 合并刷新 + 含排除集合的摘要键）是本项目自己的工程设计，通用模式有引用支撑，但没有针对语义 ID 生成式检索服务的公开论文可对照。

### 2.7.9 本节引用（均取自已核实的研究文件 `serving-sync-async-patterns.md` 的 External References）

- [Covington 等, RecSys 2016, Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)：候选生成与排序两阶段的架构框架，本系统是第一阶段。
- [Crankshaw 等, NSDI 2017 (arXiv 1612.03079), Clipper: A Low-Latency Online Prediction Serving System](https://arxiv.org/abs/1612.03079)：延迟批处理（类比 Nagle 算法）、批大小上限与 AIMD 搜索、带淘汰的预测缓存。
- [Olston 等, NIPS 2017 ML Systems Workshop (arXiv 1712.06139), TensorFlow-Serving: Flexible, High-Performance ML Serving](https://arxiv.org/abs/1712.06139)：请求间批处理的吞吐收益与延迟代价；多个批处理队列轮流使用同一块设备。
- [NVIDIA, Batchers (Triton Inference Server 文档)](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)：`max_queue_delay_microseconds`、`max_queue_size` 这类等待窗口与队列上限的参数设计。
- [Ray Serve, Dynamic Request Batching 文档](https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html)：`batch_wait_timeout_s` 默认 0.01 秒，作为 `max_wait_ms = 10` 的量级参照。
- [Yu 等, OSDI 2022, Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)：迭代级调度，用来说明为什么固定 4 步解码不需要它。
- [Kwon 等, SOSP 2023 (arXiv 2309.06180), Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)：KV cache 碎片限制批大小、可跨序列共享；作为"本项目没做的升级路径"。
- [vLLM 文档, Welcome to vLLM](https://docs.vllm.ai/en/latest/)：确认连续批处理是 vLLM 的核心特性。
- [Zhou 等, arXiv 2506.13695, OneRec Technical Report](https://arxiv.org/abs/2506.13695)：线上要求（QPS 超过 40 万、延迟低于 500 ms）、批处理加 MPS 的 5 倍吞吐、附录 B 的缓存池与时效权衡、RL 样本生成的外部推理服务；只借模式，不借数字。
- [Zhai 等, ICML 2024 (arXiv 2402.17152), Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152)：M-FALCON 的微批加跨请求 KV 复用（排序阶段技术，本项目没有用）。
- [Fielding 等编, IETF 2022, HTTP Semantics (RFC 9110)](https://www.rfc-editor.org/rfc/rfc9110.html)：202、503 + `Retry-After`、504 的含义。
- [Microsoft Azure Architecture Center, Asynchronous Request-Reply Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/asynchronous-request-reply)：202 + `Location` + 状态端点，以及 303、保留期、取消、`Idempotency-Key` 这些我们没有做的部分。
- [Microsoft Azure Architecture Center, Cache-Aside Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/cache-aside)：先写存储再失效缓存、TTL 与淘汰的取值权衡、进程内缓存多副本不一致。
- FastAPI 文档：[Concurrency and async / await](https://fastapi.tiangolo.com/async/)（`async def` 内不得阻塞）、[Lifespan Events](https://fastapi.tiangolo.com/advanced/events/)（用 lifespan 启停后台 worker）、[Background Tasks](https://fastapi.tiangolo.com/tutorial/background-tasks/)（重计算不放 `BackgroundTasks`）。
- Python 文档：[asyncio Event loop](https://docs.python.org/3/library/asyncio-eventloop.html)（`run_in_executor`）、[asyncio Queues](https://docs.python.org/3/library/asyncio-queue.html)（`put_nowait` 队满抛 `QueueFull`）。
- [AnyIO, Working with threads](https://anyio.readthedocs.io/en/stable/threads.html)：默认 40 线程上限。
- [Qwen2.5-1.5B `config.json`](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json)：28 层、2 个 KV 头、隐层 1536、12 个注意力头，用于 KV 显存算术（head_dim 128 与字节数是推导）。
- [Redis 文档, Streams](https://redis.io/docs/latest/develop/data-types/streams/)、[Celery 文档, Introduction](https://docs.celeryq.dev/en/stable/getting-started/introduction.html) 与 [Configuration and defaults](https://docs.celeryq.dev/en/stable/userguide/configuration.html)、[Apache Kafka 文档, Introduction](https://kafka.apache.org/intro)：生产映射表里各组件的事实依据（消费者组与确认、`task_acks_late` / 预取 4 / `result_expires`、按键保序的分区与持久保留）。
- 本项目自己的设计（无文献直接支撑）：有界窗口微批并让窗口从入队时刻算起、与任务共享的单线程 executor 与分块任务、事件合并刷新、含完整排除集合的摘要缓存键、`exclude_history` 的 beam 预算与上限。Netflix 2013 年的在线 / 近线 / 离线博客因研究记录无法打开原文（HTTP 403），未引用。
