"""The nine architecture / flow diagrams of docs/DESIGN.md (图 1, 2, 3, 5, 8, 10, 11, 12, 13).

Every figure is one function returning a `Canvas`; `build_all(out_dir)` writes the SVG files.
Names, shapes and token ids come from the code (`genrec.sid.vocab`, `genrec.sft.prompts`,
`genrec.fusion.model`, `genrec.infer.beam`, `genrec.serve`) and the module designs; the toy numbers
in 图 8 and 图 12 are illustrative and labelled as such inside the figures.
"""

from __future__ import annotations

from pathlib import Path

from svgkit import DIM, INK, ROLES, B, Canvas, D, S, tw

W = 1000


# ============================================================================== 图 1
def fig01_system_overview() -> Canvas:
    c = Canvas(
        W, 620, "图 1 系统总览",
        "离线把商品变成 4 个 token 的 Semantic ID 并训练 Qwen；在线把用户历史变成 50 个合法候选",
        label="系统总览：离线构建五个阶段产出 SID 表与微调模型，在线服务用约束 Beam Search 为每个用户生成 50 个候选交给排序模型",
    )
    # ---- offline
    c.frame(15, 68, 970, 250, "离线构建 (offline build)：一次性，每一步产物落盘", "model")
    stages = [
        ("① 数据", "data", ["Amazon Reviews 2023", "Industrial_and_Scientific（5-core）", S("50,985 用户"), S("25,847 商品"), S("412,938 交互")]),
        ("② SigLIP2 编码", "model", ["so400m-patch14-224，冻结", "商品文本 + 图片", "各得一个 1152-d 向量"]),
        ("③ 门控残差融合", "model", ["逐维门 g 决定用多少图像", "行为对比 + 图文对齐", "→ 256-d 商品向量"]),
        ("④ SID 构建", "model", ["中心化 + RMS 缩放", "3 层 RQ-VAE", "Sinkhorn + 消歧 token", "→ 唯一 4-token SID"]),
        ("⑤ Qwen 微调", "model", ["Qwen2.5-1.5B + 770 个新 token", "SID embedding 预热", "→ 全参数 SFT"]),
    ]
    boxes = []
    for i, (t, role, body) in enumerate(stages):
        boxes.append(c.box(25 + 200 * i, 102, 150, t, body, h=124, role=role if i else "data"))
    chips = [
        ["items / sequences", ".parquet + 图片"],
        ["text/image_emb", "[25847, 1152] × 2"],
        ["item_emb.npy", "[25847, 256]"],
        ["sid.npy  [25847, 4]", "+ 前缀树"],
    ]
    for i, lines in enumerate(chips):
        r = c.box(125 + 200 * i, 246, 150, None, [S(lines[0]), S(lines[1])], role="artifact", h=44, size=11.5)
        b = boxes[i]
        c.arrow([b.bottom(), (b.cx, r.cy), (r.l, r.cy)], role="artifact")
        n = boxes[i + 1]
        c.arrow([(r.r, r.cy), (n.cx, r.cy), n.bottom()], role="artifact")
    # ---- online
    c.frame(15, 330, 970, 250, "在线服务 (online serve)：FastAPI，一个进程一个模型副本", "online")
    req = c.box(25, 390, 110, "请求方", [S("user_id"), S("或 history")], role="data", h=70)
    api = c.box(185, 380, 200, "FastAPI 三条路径", ["同步：微批队列，等结果", "异步：202 + 轮询取结果", "近线：事件 → 失效 + 后台刷新"], role="online", h=90)
    c.arrow([req.right(), api.left()], role="online")
    c.label(160, 417, "HTTP", size=10.5)
    eng = c.frame(440, 363, 535, 105, "GenerativeRecallEngine", "model", dashed=False)
    minis = [
        ("查 SID 表", ["历史 → [T, 4] id"]),
        ("拼 prompt", ["45 + 4T 个 id", "左填充成 [B, T]"]),
        ("Prefill", ["Qwen 一次前向", "得 KV cache"]),
        ("约束 Beam ×4", ["前缀树掩码", "K = 50"]),
    ]
    prev = None
    for i, (t, body) in enumerate(minis):
        m = c.box(455 + 129 * i, 394, 113, t, body, h=62, role="model", size=11)
        if prev:
            c.arrow([prev.right(), m.left()], role="model")
        prev = m
    c.arrow([api.right(), (440, api.cy)], role="online")
    c.label(412, api.cy - 6, "history", size=10.5)
    store = c.box(185, 502, 200, "状态存储", [D("HistoryStore：用户历史"), D("CandidateCache：LRU + TTL")], role="neutral", h=62)
    c.arrow([api.bottom(), store.top()], role="neutral", both=True)
    cand = c.box(440, 502, 170, "50 个候选", [S("(item_id, sid, log p)")], role="artifact", h=56)
    c.arrow([(525, 468), cand.top()], role="model")
    out = c.box(640, 502, 195, "响应 / CandidateStore", [D("同步直接返回；异步写 parquet")], role="artifact", h=62)
    c.arrow([cand.right(), out.left()], role="artifact")
    rank = c.box(865, 502, 110, "下游排序模型", [D("独立训练")], role="data", h=62)
    c.arrow([out.right(), rank.left()], role="artifact")
    # offline -> online
    c.arrow([(760, 290), (760, 363)], role="artifact", dashed=True)
    c.label(752, 306, "SID 表 + 前缀树", size=11, anchor="end")
    c.arrow([(940, 226), (940, 363)], role="artifact", dashed=True)
    c.multi_label(932, 296, "模型目录\n+ 770 行 SID embedding", size=11, anchor="end")
    c.legend(20, 604, extra=[("dash", "离线产物被在线加载")])
    return c


# ============================================================================== 图 2
def fig02_inference_pipeline() -> Canvas:
    c = Canvas(
        W, 705, "图 2 端到端推理链路",
        "一个请求从用户历史走到 50 个合法候选，每个方框下方是真实张量形状",
        label="推理链路：用户历史经 SID 表查表拼成 prompt，Qwen 前向一次，再用前缀树约束解码 4 步得到 50 个候选和对数概率，交给排序模型",
    )
    bw, gap, x0 = 200, 50, 25
    # row 1
    y1 = 72
    r = []
    specs1 = [
        ("① 请求", "data", ["user_id 或 history", D("POST /v1/recall, k = 50")]),
        ("② 取历史", "data", ["HistoryStore.get(user)", D("只留最近 20 个 item"), S("history: [T], T ≤ 20")]),
        ("③ 查 SID 表", "artifact", ["item_idx → 4 个 token id", D("查表，无需分词"), S("sid_token_ids [25847, 4]")]),
        ("④ 拼 prompt", "model", ["head(40) + 4 × T + tail(5)", D("T = 20 时共 125 个 id"), S("长度 = 45 + 4T")]),
    ]
    for i, (t, role, body) in enumerate(specs1):
        r.append(c.box(x0 + (bw + gap) * i, y1, bw, t, body, h=100, role=role))
        if i:
            c.arrow([r[i - 1].right(), r[i].left()], role="online")
    c.label(r[2].l - 25, r[2].cy - 8, "ids", size=10.5)
    # row 2
    y2 = 222
    p5 = c.box(x0, y2, bw, "⑤ 左填充成批", ["B 个请求补到同一长度", S("input_ids      [B, T]"), S("attention_mask [B, T]")], h=100, role="model")
    p6 = c.box(x0 + bw + gap, y2, bw, "⑥ Prefill 前向", ["Qwen2.5-1.5B 只跑一遍 prompt", D("每个请求只编码一次"), S("KV cache + logits[:, -1]")], h=100, role="model")
    c.arrow([r[3].bottom(), (r[3].cx, 196), (p5.cx, 196), p5.top()], role="online")
    c.arrow([p5.right(), p6.left()], role="online")
    note = c.box(x0 + 2 * (bw + gap), y2, 2 * bw + gap, "为什么自己写 Beam Search，不用 generate()", [
        "prompt 每个样本只编码一次；掩码是张量查表，不是 Python 回调；",
        "固定 4 步，没有 EOS 与变长的记账。generate(prefix_allowed_tokens_fn) 只留作测试里的对照实现。"], h=100, role="neutral", align="left")
    # frame: 4 steps
    fy = 352
    c.frame(15, fy, 970, 196, "", "model")
    c.text(190, fy + 19, "⑦ 4 步前缀树约束解码：1 次 prefill + 3 次单 token 前向", size=13, bold=True, anchor="start", fill=ROLES["model"][2])
    sw, sg = 214, 38
    steps = [
        ("第 1 步：a 层", ["直接用 prefill 的 logits", S("logits 切片 [B, 256]"), D("1 条 beam → top-50"), S("beams [B,1] → [B,50]")]),
        ("第 2 步：b 层", ["KV cache 按 B×K 展开一次", S("logits 切片 [B·K, 256]"), D("掩码 + 累计 log p → top-50")]),
        ("第 3 步：c 层", ["cache 按存活 beam 重排", S("logits 切片 [B·K, 256]"), D("掩码 + 累计 log p → top-50")]),
        ("第 4 步：d 层", ["消歧 token，只有 2 个 id", S("logits 切片 [B·K, 2]"), D("trie 允许才保留 → 50 个叶子")]),
    ]
    sb = []
    for i, (t, body) in enumerate(steps):
        sb.append(c.box(30 + 244 * i, fy + 36, 200, t, body, h=104, role="model", size=11.2))
        if i:
            c.arrow([sb[i - 1].right(), sb[i].left()], role="model")
    c.arrow([p6.right(), (p6.r + 22, p6.cy), (p6.r + 22, 340), (sb[0].cx, 340), sb[0].top()], role="model")
    c.text(500, fy + 162, "每步：logits → 取本层 token 切片 → 前缀树掩码（不允许的置 −∞）→ 加上累计 log p → 保留 top-K 条 beam", size=11.5, fill=INK)
    c.text(500, fy + 181, "不允许的 token 概率恒为 0，所以输出一定是库里真实存在的 SID，且互不相同（不同路径 = 不同商品）", size=11, fill=DIM)
    # row 4
    y4 = 580
    o8 = c.box(x0, y4, bw, "⑧ 50 个 item + log p", [S("items  [B, 50]"), S("scores [B, 50]"), D("得分 = 序列 log 概率")], h=82, role="artifact")
    o9 = c.box(x0 + bw + gap, y4, bw, "⑨ 后处理", ["去掉已看过的商品", "item_idx → parent_asin", D("多开 beam 补位，≤ 80")], h=82, role="online")
    o10 = c.box(x0 + 2 * (bw + gap), y4, bw, "⑩ 候选列表", [S("{item_id, sid, score}"), D("写入缓存 / 响应")], h=82, role="artifact")
    o11 = c.box(x0 + 3 * (bw + gap), y4, bw, "下游排序模型", ["独立训练的 ranker", D("只读候选，不依赖 Qwen")], h=82, role="data")
    c.arrow([(sb[3].cx, fy + 140), (sb[3].cx, 562), (o8.cx, 562), o8.top()], role="model")
    c.arrow([o8.right(), o9.left()], role="online")
    c.arrow([o9.right(), o10.left()], role="online")
    c.arrow([o10.right(), o11.left()], role="online")
    c.legend(20, 695)
    return c


# ============================================================================== 图 3
def fig03_training_pipeline() -> Canvas:
    c = Canvas(
        W, 640, "图 3 模型训练链路",
        "五个阶段首尾相接，每个阶段只读上一阶段的落盘产物；脚本编号即运行顺序",
        label="训练链路：数据、特征、融合、SID、SFT 五个阶段，每阶段列出输入、训练或处理内容和落盘产物",
    )
    cw, gap = 182, 15
    heads = [
        ("1 数据", "scripts/01_data.sh", "本地", "data"),
        ("2 特征", "scripts/02_features.sh", "本地", "model"),
        ("3 融合", "scripts/03_fusion.sh", "本地", "model"),
        ("4 SID", "scripts/04_sid.sh", "本地", "model"),
        ("5 SFT", "05 / 06 / 07 .sh", "云端", "model"),
    ]
    ins = [
        ["HF: Amazon-Reviews-2023", "5-core 评分 + 商品元数据", "商品图片 URL"],
        ["processed/items.parquet", "processed/image_manifest", "data/images/*.jpg"],
        ["text_emb / image_emb", "image_mask", "processed/sequences（仅训练部分）"],
        ["fusion/item_emb.npy", S("[25847, 256]")],
        ["sid.npy + vocab", "sft/{train,val,test}.parquet", "Qwen2.5-1.5B 权重"],
    ]
    procs = [
        ["去重、按时间排序、稠密编号", "留一法：最后 1 个测试，倒数第 2 个验证", "商品文本 = 标题 + 店铺 + 类目", "下载图片并记录失败"],
        ["SigLIP2 so400m，冻结", "文本截断 64 token", "图片 224 px，缺图置 mask = 0", S("fp32 保存 1152-d")],
        ["训练行为图 → 模态可靠性 ρ", "逐维门控残差融合", "损失：行为对比 + 图文对齐", "+ 门强度向 ρ 靠拢"],
        ["中心化 + 全局 RMS", "3 层 RQ-VAE (3×256)", "Sinkhorn 冲突处理 + d ∈ {0,1}", "输出 25,847 个唯一 SID"],
        ["阶段 1：只训 770 行 SID embedding", "阶段 2：全参数 SFT", "训练样本 259,983 条", "验证/测试各 50,985 条"],
    ]
    outs = [
        [S("interactions / items"), S("sequences / users"), S("stats.json")],
        [S("text_emb [25847, 1152]"), S("image_emb [25847, 1152]"), S("meta.json")],
        [S("item_emb [25847, 256]"), S("gate_mean / reliability"), S("metrics / ablation.json")],
        [S("sid.npy [25847, 4]"), S("rqvae 权重 + norm_stats"), S("stats.json")],
        [S("outputs/sft/.../last"), S("candidates.parquet"), S("HR@50 评测")],
    ]
    top = 70
    procb = []
    for i, ((t, sc, where, role), ib, pb, ob) in enumerate(zip(heads, ins, procs, outs)):
        x = 15 + (cw + gap) * i
        c.box(x, top, cw, f"{t}", [S(sc), D(where)], h=62, role="neutral" if where == "本地" else "online", size=11)
        ibx = c.box(x, top + 78, cw, "输入", [D(s) if isinstance(s, str) else s for s in ib], h=104, role="data", size=11, title_size=12)
        pbx = c.box(x, top + 202, cw, "做什么", pb, h=158, role="model", size=11, title_size=12)
        obx = c.box(x, top + 380, cw, "落盘产物", ob, h=88, role="artifact", size=11, title_size=12)
        c.arrow([ibx.bottom(), pbx.top()], role="data")
        c.arrow([pbx.bottom(), obx.top()], role="artifact")
        procb.append(pbx)
        if i:
            c.arrow([procb[i - 1].right(), pbx.left()], role="model")
    c.frame(15, 548, 970, 52, "", "neutral", dashed=True)
    c.text(28, 570, "防泄漏：行为图、可靠性估计、流行度、SFT 样本只用训练交互；验证集用来选配置，测试集每个配置只跑一次。", size=12, anchor="start")
    c.text(28, 589, "本地跑 1–4（真实数据）+ 小模型冒烟测试；云端跑 Qwen2.5-1.5B 训练与完整验证/测试生成。", size=12, anchor="start", fill=DIM)
    c.legend(20, 622, roles=("data", "model", "artifact", "neutral", "online"), names={"neutral": "本地阶段", "online": "云端阶段"})
    return c


# ============================================================================== 图 5
def fig05_gated_fusion() -> Canvas:
    c = Canvas(
        W, 722, "图 5 可靠性门控残差融合",
        "文本做主干，图像只贡献 (h_v − h_t) 的一部分，贡献多少由逐维门 g 决定；可靠性只在训练时出现",
        label="门控融合：文本和图像 1152 维向量分别投影到 256 维，门 g 逐维决定图像残差的权重，输出归一化的融合向量；三个损失和训练期可靠性估计约束它",
    )
    # inputs
    xt = c.box(20, 90, 150, "文本向量 x_t", [S("[B, 1152]"), D("SigLIP2 text")], h=64, role="data")
    xv = c.box(20, 250, 150, "图像向量 x_v", [S("[B, 1152]"), D("SigLIP2 image")], h=64, role="data")
    mk = c.box(20, 330, 150, "图像存在标志 m", [S("m ∈ {0, 1}"), D("25,845 / 25,847 有图")], h=64, role="data")
    # projections
    pt = c.box(215, 90, 190, "文本投影 proj_t", ["normalize(Wx + MLP(Wx))", S("h_t [B, 256]")], h=64, role="model")
    pv = c.box(215, 250, 190, "图像投影 proj_v", ["normalize(Wx + MLP(Wx))", S("h_v [B, 256]")], h=64, role="model")
    c.arrow([xt.right(), pt.left()], role="data")
    c.arrow([xv.right(), pv.left()], role="data")
    # gate net
    gate = c.box(455, 150, 235, "门网络 gate_mlp", [
        "输入 u = [ h_t,  h_v,  h_t ⊙ h_v,", "|h_t − h_v|,  cos(x_t, x_v) ]", S("u: [B, 4·256 + 1 = 1025]"),
        "MLP 1025 → 256 → 256 + sigmoid", D("偏置初始化为 logit(ρ̄)，起步 g ≈ ρ̄ ≈ 0.51")], h=148, role="model")
    c.arrow([pt.right(), (430, pt.cy), (430, 200), (gate.l, 200)], role="model")
    c.arrow([pv.right(), (430, pv.cy), (430, 255), (gate.l, 255)], role="model")
    gout = c.box(455, 332, 235, "门 g", [S("g ∈ (0, 1)^256  [B, 256]"), D("每一维一个权重，不是一个标量")], h=62, role="model")
    c.arrow([gate.bottom(), gout.top()], role="model")
    # fusion
    fuse = c.box(735, 215, 245, "残差融合", [
        B("z = h_t + m · g ⊙ (h_v − h_t)"), "m = 0（缺图）→ z = h_t",
        "g → 0 → 只用文本；g → 1 → 只用图像", ], h=104, role="model")
    c.arrow([gate.right(), (712, gate.cy), (712, 255), (fuse.l, 255)], role="model")
    c.arrow([pt.top(), (pt.cx, 78), (846, 78), (846, 215)], role="model")
    c.label(630, 72, "h_t 作为主干直接送入", size=10.5)
    c.arrow([gout.right(), (712, gout.cy), (712, 292), (fuse.l, 292)], role="model")
    ef = c.box(735, 354, 245, "e = normalize(z)", [S("e [B, 256]，L2 范数 = 1"), D("→ 图 8：中心化 + RMS → RQ-VAE")], h=62, role="artifact")
    c.arrow([fuse.bottom(), ef.top()], role="model")
    c.arrow([mk.bottom(), (mk.cx, 428), (992, 428), (992, 267), (fuse.r, 267)], role="data")
    c.label(560, 421, "m：缺图时 m = 0，图像分支不起作用", size=10.5)
    # losses
    c.frame(15, 440, 970, 178, "训练期三个损失（推理时不存在）", "online")
    l1 = c.box(30, 462, 300, "① 行为对比 L_beh", [S("作用于 e、h_t、h_v"), 
        "正样本：训练序列里 3 步窗口内共现的两个商品", "对 e 做对称 InfoNCE（温度 0.07，logQ 修正）",
        "+ 0.5 × 单模态 h_t、h_v 两项的平均，防止图像分支偷懒"], h=126, role="online", align="left")
    l2 = c.box(345, 462, 300, "② 图文对齐 L_align", [S("作用于 h_t、h_v"), 
        "同一商品的 h_t 与 h_v 互为正样本", "批内其他商品当负样本（InfoNCE，权重 0.2）",
        "让两个投影落在同一语义空间，门才有意义"], h=126, role="online", align="left")
    l3 = c.box(660, 462, 310, "③ 门强度约束 L_gate", [S("作用于 g"), 
        "(mean_d g − ρ)²，权重 1.0，只对有图商品", "把平均门强度拉向该商品的图像可靠性 ρ", "ρ 高 → 多用图像；ρ 低 → 少用"], h=126, role="online", align="left")
    c.frame(15, 634, 970, 70, "", "artifact")
    c.text(28, 655, "可靠性 ρ（本项目自己的设计，只用训练交互，推理不需要行为数据）：", size=12, anchor="start", bold=True, fill=ROLES["artifact"][2])
    c.text(28, 675, "训练行为图的邻居里，图像 / 文本各自把邻居排在随机商品前面的概率 → AUC_v、AUC_t；ρ̂ = a_v / (a_v + a_t)，a = max(AUC − 0.5, 0)，", size=11.5, anchor="start")
    c.text(28, 693, "再按图像邻居数 n 向全局均值收缩 ρ = (n·ρ̂ + κ·ρ̄)/(n + κ)，κ = 10，窗口 3，每个商品最多 50 个邻居。", size=11.5, anchor="start")
    # arrow from reliability frame to L_gate
    c.arrow([(820, 634), (820, 588)], role="artifact")
    c.label(832, 616, "ρ", size=12, anchor="start", bold=True, fill=ROLES["artifact"][2])
    return c



# ============================================================================== 图 8
def fig08_rqvae_sid() -> Canvas:
    c = Canvas(
        W, 764, "图 8 从融合向量到唯一 Semantic ID",
        "归一化 → 三层残差量化 → 冲突处理（Sinkhorn 搬家 + 消歧 token）→ 4 个 token；示例数字仅为举例",
        label="SID 构建：融合向量经中心化和 RMS 缩放，编码器压到 32 维，三层 256 码的残差量化得到 (a,b,c)，同叶子冲突用 Sinkhorn 搬到空闲码或用消歧 token d=1 区分，得到唯一 4-token SID",
    )
    # panel 1
    c.frame(15, 66, 970, 126, "① 归一化 + 编码", "model")
    a1 = c.box(30, 96, 210, "融合向量 e", [S("item_emb.npy [25847, 256]"), D("图 5 的输出")], h=80, role="artifact")
    a2 = c.box(290, 96, 320, "中心化 + RMS 缩放", [B("x = (e − mean) / rms"), "mean：逐维均值 [256]，rms：一个全局标量", D("去掉公共偏移，又不拉平各维方差")], h=80, role="model")
    a3 = c.box(660, 96, 310, "RQ-VAE 编码器（MLP）", [S("256 → 512 → 256 → 128 → 32"), "压到低维再量化", S("z [B, 32]")], h=80, role="model")
    c.arrow([a1.right(), a2.left()], role="model")
    c.arrow([a2.right(), a3.left()], role="model")
    # panel 2
    c.frame(15, 206, 970, 150, "", "model")
    c.text(270, 225, "② 三层残差量化：每层 256 个码字，越往后修正越细", size=13, bold=True, anchor="start", fill=ROLES["model"][2])
    lv = []
    specs = [
        ("第 1 层 → a", ["输入 r₀ = z", S("码本 C₁ [256, 32]"), "a = argmin ‖r₀ − C₁[k]‖"]),
        ("第 2 层 → b", ["输入 r₁ = r₀ − C₁[a]", S("码本 C₂ [256, 32]"), "b = argmin ‖r₁ − C₂[k]‖"]),
        ("第 3 层 → c", ["输入 r₂ = r₁ − C₂[b]", S("码本 C₃ [256, 32]"), "c = argmin ‖r₂ − C₃[k]‖"]),
    ]
    for i, (t, body) in enumerate(specs):
        lv.append(c.box(30 + 238 * i, 238, 208, t, body, h=100, role="model"))
        if i:
            c.arrow([lv[i - 1].right(), lv[i].left()], role="model")
    codes = c.box(760, 238, 210, "码 (a, b, c)", [S("codes [25847, 3]"), D("训练：Σ码字 → 解码器重建 x，损失 = 重建 + 码本 + 0.25 · commit；k-means 初始化，死码重置")], h=100, role="artifact", size=10.8)
    c.arrow([lv[2].right(), codes.left()], role="artifact")
    # arrow from encoder to first level: route on the left edge of panel 2
    c.arrow([a3.bottom(), (a3.cx, 199), (lv[0].cx, 199), (lv[0].cx, 238)], role="model")
    # panel 3
    c.frame(15, 370, 970, 354, "③ 冲突处理：同一个 (a, b, c) 叶子里挤了多个商品怎么办", "online")
    s1 = c.box(30, 402, 290, "① 找碰撞，留一个 keeper", ["按 (a, b, c) 分组，组内 ≥ 2 个商品就是碰撞", "离叶子码字最近的商品留下（keeper），其余叫 movers"], h=96, role="online")
    s2 = c.box(355, 402, 330, "② Sinkhorn 搬家（只在同一 (a, b) 前缀内）", ["movers → 该前缀下空闲的 c 码；熵正则最优传输", D("log 域 Sinkhorn，ε = 0.003，100 次迭代"), D("只许搬到 4 个最近码字里，再贪心取整保证一对一")], h=96, role="online")
    s3 = c.box(720, 402, 250, "③ 兜底：消歧 token d = 1", ["搬不动的与 keeper 共用叶子", "靠第 4 个 token d ∈ {0, 1} 区分", D("一个叶子最多 2 个商品")], h=96, role="online")
    c.arrow([s1.right(), s2.left()], role="online")
    c.arrow([s2.right(), s3.left()], role="online")
    # example
    c.text(30, 530, "举例：叶子 (a, b, c) = (12, 40, 7) 同时落进了 3 个商品（数字为示意）", size=12, bold=True, anchor="start", fill=ROLES["online"][2])
    rows = [
        ("商品 A", "离码字最近 → keeper，留在原地", "(12, 40, 7, 0)", "<a_12><b_40><c_7><d_0>"),
        ("商品 B", "Sinkhorn 把它搬到同前缀下空闲码 c = 93", "(12, 40, 93, 0)", "<a_12><b_40><c_93><d_0>"),
        ("商品 C", "4 个最近码字里没有空闲码 → 与 A 共用叶子", "(12, 40, 7, 1)", "<a_12><b_40><c_7><d_1>"),
    ]
    for i, (it, how, sid, toks) in enumerate(rows):
        y = 546 + 40 * i
        c.box(30, y, 72, it, None, h=34, role="data", size=11.5, title_size=12)
        c.box(122, y, 360, None, [how], h=34, role="online", size=11.5)
        c.box(502, y, 120, None, [S(sid)], h=34, role="artifact")
        c.box(642, y, 205, None, [S(toks)], h=34, role="artifact")
        c.arrow([(102, y + 17), (122, y + 17)], role="online")
        c.arrow([(482, y + 17), (502, y + 17)], role="artifact")
        c.arrow([(622, y + 17), (642, y + 17)], role="artifact")
    c.text(502 + 60, 541, "SID 码 (a,b,c,d)", size=10.5, fill=DIM)
    c.text(642 + 102, 541, "4 个 token", size=10.5, fill=DIM)
    out = c.box(877, 546, 95, "sid.npy", [S("[25847,4]"), D("行唯一")], h=114, role="artifact", size=11)
    c.arrow([(847, 603), (877, 603)], role="artifact")
    c.text(30, 686, "为什么两种办法都要：只加 d 的话，d 的取值数要等于最大碰撞组大小；只搬家的话，拥挤前缀里没有空闲码或要搬很远。", size=11.5, anchor="start")
    c.text(30, 705, "合起来：能搬的在语义容忍范围内搬走，剩下的用 2 值 token 收尾 → 25,847 个商品得到唯一编码；词表只多 3 × 256 + 2 = 770 个新 token。", size=11.5, anchor="start", fill=DIM)
    c.legend(20, 748, roles=("artifact", "model", "online", "data"), names={"online": "冲突处理", "data": "商品"})
    return c


# ============================================================================== 图 10
def fig10_prompt_and_tokens() -> Canvas:
    c = Canvas(
        W, 700, "图 10 Prompt 版式、真实 token id 与损失位置",
        "同一个 PromptBuilder 供训练、推理、服务使用；只有目标的 5 个位置算损失（plain 版式，基座模型）",
        label="Prompt 由 40 个固定头部 token、每个历史商品 4 个 SID token、5 个固定尾部 token 组成，目标是 4 个 SID token 加一个 eos；只有这 5 个目标位置计算损失",
    )
    # text version
    c.frame(15, 64, 970, 118, "文本版（示意：SID 数字为举例；换行用 \\n 表示）", "neutral", dashed=False)
    c.text(30, 104, "You are a recommender system. Below is a user's interaction history in chronological order, where every item is", size=11, anchor="start", mono=True)
    c.text(30, 120, "written as a semantic ID. Predict the semantic ID of the next item.\\n\\n### History:\\n", size=11, anchor="start", mono=True)
    c.text(30, 140, "<a_12><b_40><c_7><d_0><a_3><b_9><c_70><d_0> … <a_5><b_1><c_33><d_0>", size=11, anchor="start", mono=True, fill=ROLES["data"][2])
    c.text(30, 156, "\\n### Next item:\\n", size=11, anchor="start", mono=True)
    c.text(30, 172, "<a_77><b_5><c_201><d_0><|endoftext|>", size=11, anchor="start", mono=True, fill=ROLES["artifact"][2])
    # strip
    y = 262
    ch = 46
    cell = 30
    lvl = {"a": "data", "b": "model", "c": "artifact", "d": "online"}
    x = 25
    c.text(25, 222, "token 序列（每格 1 个 token）", size=12, bold=True, anchor="start")

    def sid_cells(x, role_mark=None):
        for k, L in enumerate("abcd"):
            st, fl, dk = ROLES[lvl[L]]
            c.raw(f'<rect x="{x + k * cell:.1f}" y="{y}" width="{cell - 2}" height="{ch}" rx="4" fill="{fl}" stroke="{st}" stroke-width="1.2"/>')
            c.text(x + k * cell + (cell - 2) / 2, y + 28, L, size=13, bold=True, fill=dk, owner=f"cell{x}{k}")
        return x + 4 * cell
    # head
    head = c.box(x, y, 110, "head", [D("40 个 token")], h=ch, role="neutral", size=10.5, title_size=12)
    x = head.r + 10
    xs_items = []
    for i in range(3):
        xs_items.append(x)
        x = sid_cells(x) + 8
    c.text(x + 10, y + 28, "…", size=18, owner="dots")
    x += 28
    xs_items.append(x)
    x = sid_cells(x) + 8
    tail = c.box(x, y, 60, "tail", [D("5 个")], h=ch, role="neutral", size=10.5, title_size=12)
    x = tail.r + 14
    x_tgt = x
    x = sid_cells(x) + 4
    eos = c.box(x, y, 48, "eos", None, h=ch, role="neutral", size=11, title_size=12)
    end_x = eos.r
    # brackets above
    c.arrow([(head.l, y - 10), (tail.r, y - 10)], color="#6E7781", both=True)
    c.label((head.l + tail.r) / 2, y - 16, "prompt：45 + 4T 个 id（T ≤ 20 → 最长 125）", size=11.5, fill=INK)
    c.arrow([(x_tgt, y - 10), (end_x, y - 10)], color="#6E7781", both=True)
    c.label((x_tgt + end_x) / 2, y - 16, "target：5 个", size=11.5, fill=INK)
    for xi, lab in zip(xs_items, ["商品 1", "商品 2", "商品 3", "商品 T"]):
        c.text(xi + 2 * cell - 1, y + ch + 15, lab, size=10.5, fill=DIM)
    c.text(x_tgt + 2 * cell - 1, y + ch + 15, "下一个商品", size=10.5, fill=DIM)
    # labels row
    ly = y + ch + 30
    c.band(head.l, ly, tail.r - head.l, 26, "neutral", 0.9)
    c.text((head.l + tail.r) / 2, ly + 17, "labels = −100（不参与损失）", size=12, fill=DIM)
    st, fl, dk = ROLES["online"]
    c.raw(f'<rect x="{x_tgt}" y="{ly}" width="{end_x - x_tgt:.1f}" height="26" rx="5" fill="{fl}" stroke="{st}" stroke-width="1.3"/>')
    c.text((x_tgt + end_x) / 2, ly + 17, "5 个位置算交叉熵", size=12, bold=True, fill=dk, owner="lossband")
    c.text(end_x - 0, ly + 44, "a、b、c、d、eos 各一个预测", size=11, fill=DIM, anchor="end")
    # token id table
    ty = 400
    c.frame(15, ty, 640, 232, "SID 的 770 个 token：id 连续、层间不重叠", "artifact", dashed=False)
    rows = [
        ("<a_i>", "151665 + i", "i = 0..255", "151665 … 151920"),
        ("<b_i>", "151921 + i", "i = 0..255", "151921 … 152176"),
        ("<c_i>", "152177 + i", "i = 0..255", "152177 … 152432"),
        ("<d_0>, <d_1>", "152433, 152434", "消歧 token", "共 2 个"),
        ("<|endoftext|>", "151643", "eos，原词表", "旧 token"),
    ]
    for i, (a, b, d, e) in enumerate(rows):
        yy = ty + 42 + 26 * i
        c.text(34, yy, a, size=12, anchor="start", mono=True, bold=True, fill=ROLES["artifact"][2])
        c.text(170, yy, "=  " + b, size=12, anchor="start", mono=True)
        c.text(380, yy, d, size=11.5, anchor="start", fill=DIM)
        c.text(500, yy, e, size=11.5, anchor="start", mono=True, fill=DIM)
    c.text(34, ty + 186, "例：SID (12, 40, 7, 0) → [151677, 151961, 152184, 152433]", size=12, anchor="start", mono=True)
    c.text(34, ty + 208, "每层各占一段连续 id，所以第 t 步只需取一个切片再叠前缀树掩码（图 12）。", size=11.5, anchor="start", fill=DIM)
    # notes
    n1 = c.box(675, ty, 310, "为什么这样设计", [
        "• SID 用查表得到 id，不调用分词器，训练与推理逐位一致",
        "• 每个边界都是已注册的 added token，分段编码 = 整串编码",
        "• prompt 部分不算损失：模型只学「给定历史，下一个商品的 SID」",
        "• 批内左填充，目标永远在最后 5 个位置"], h=232, role="neutral", align="left", valign="top", size=11.2)
    c.text(25, 660, "head = 系统提示 + \"### History:\\n\"，tail = \"\\n### Next item:\\n\"；Instruct 模型可改用 chatml 版式（本项目基座用 plain）。", size=11.5, anchor="start", fill=DIM)
    c.legend(20, 686, roles=("data", "model", "artifact", "online"), names={"data": "a 层 token", "model": "b 层 token", "artifact": "c 层 token", "online": "d 层 token / 损失"})
    return c


# ============================================================================== 图 11
def fig11_two_stage_sft() -> Canvas:
    c = Canvas(
        W, 696, "图 11 两阶段微调：先预热 SID 向量，再全参数 SFT",
        "阶段 1 只动 770 行新词向量；阶段 2 全部放开。起点：填充行问题要先解决",
        label="词向量矩阵里 151665 至 151935 共 271 行是几乎相同的未训练填充行，所以 770 个 SID 行全部重新初始化；阶段 1 冻结骨干只训练这 770 行，阶段 2 全参数训练",
    )
    # embedding matrix bar
    c.frame(15, 64, 970, 214, "起点：词向量矩阵 E [152435, 1536]（输出头与它共享权重；示意，不按比例）", "model")
    by = 112
    seg1 = (30, 520)   # original vocab
    seg2 = (556, 170)  # filler
    seg3 = (736, 150)  # resized
    for (x, w), role, t in [(seg1, "neutral", "行 0 … 151664：原词表，已训练"),
                            (seg2, "bad", "151665 … 151935"),
                            (seg3, "data", "151936 … 152434")]:
        c.box(x, by, w, t, ["271 行填充" if role == "bad" else "499 行新建"] if role != "neutral" else None, h=48, role=role, size=11, title_size=11.5)
    c.box(556, by + 58, 170, None, [D("预先存在的填充行：未训练，271 行里只有 19 种不同的行，范数约 0.42（正常行约 1.02）")], h=62, role="bad", size=10.6)
    c.box(736, by + 58, 150, None, [D("resize_token_embeddings 新建的行")], h=62, role="data", size=10.6)
    # brace over 770
    c.arrow([(556, by - 10), (886, by - 10)], color="#6E7781", both=True)
    c.label(721, by - 16, "770 个 SID token 的行 = 151665 … 152434", size=11.5, fill=INK)
    c.box(30, by + 58, 500, "问题与对策", [
        "不处理的话，a_0..a_255 与 b_0..b_14 这 271 个 token 一开始几乎一模一样，模型分不清它们。",
        B("对策：770 行全部重新初始化 = 原词表逐维均值 μ + 逐维标准差 σ · 高斯噪声（sid_init: gaussian）"),
    ], h=104, role="neutral", align="left", size=11.2)
    # stages
    sx = [15, 515]
    for k, (title, role, rows, notes) in enumerate([
        ("阶段 1 · emb_warmup", "model", [("embed", "可训练：只有 770 行 SID", "model"), ("layers", "28 层 Transformer · 冻结", "neutral"), ("head", "LM head（与 embedding 共享）· 同 770 行", "model")],
         ["lr 1e-3 · 1 epoch · weight decay 0 · warmup 5%", "梯度钩子把其余行的梯度乘 0，所以原词表行不变"]),
        ("阶段 2 · full_sft", "artifact", [("embed", "可训练：全部 152435 行", "artifact"), ("layers", "28 层 Transformer · 可训练", "artifact"), ("head", "LM head（共享）· 可训练", "artifact")],
         ["lr 1e-4 · 4 epoch · weight decay 0.01 · warmup 3%", "起点 = 阶段 1 的模型（SID 行已预热）；bf16，有效 batch 256"]),
    ]):
        x = sx[k]
        c.frame(x, 294, 470, 300, title, role, dashed=False)
        yy = 326
        bs = []
        for name, txt, r in rows:
            b = c.box(x + 20, yy, 430, None, [txt], h=54, role=r, size=12)
            bs.append(b)
            yy += 74
        for a, b in zip(bs, bs[1:]):
            c.arrow([a.bottom(), b.top()], role="neutral")
        for j, t in enumerate(notes):
            c.text(x + 20, 556 + 22 * j + 6, t, size=11.5, anchor="start", fill=INK if j == 0 else DIM)
        # extra marker for stage 1 header rows
    c.arrow([(485, 440), (515, 440)], role="model")
    c.text(25, 622, "为什么分两步：骨干冻结时只有新词向量在动，先把 770 个向量放到语义上说得通的位置；再放开全部参数，让骨干学会读写 SID。", size=11.5, anchor="start")
    c.text(25, 642, "怎么判断预热有没有用：对比有无预热（sft_ablation_no_warmup）的目标频率、码本利用率和 teacher forcing 诊断；本图不含任何结果数字。", size=11.5, anchor="start", fill=DIM)
    c.legend(20, 676, roles=("neutral", "model", "artifact", "bad", "data"), names={"neutral": "冻结 / 原词表", "model": "阶段 1 可训练", "artifact": "阶段 2 可训练", "bad": "填充行（问题）", "data": "新建行"})
    return c


# ============================================================================== 图 12
def fig12_trie_beam_search() -> Canvas:
    c = Canvas(
        W, 690, "图 12 前缀树约束 Beam Search",
        "玩具前缀树、K = 3（真实系统 25,847 个商品、K = 50）；颜色实心 = 保留的 beam，虚线灰 = 被剪掉；分数为累计 log p（示意）",
        label="前缀树约束 Beam Search：每层只允许树里存在的码，候选按累计 log 概率排序保留前 K 个，最后一层得到 K 个互不相同的商品",
    )
    cols = [55, 255, 455, 655, 835]  # centres: root, a, b, c, d
    heads = [
        ("深度 0", "从根出发"),
        ("第 1 步 · a", "logits 切片 256 个 id"),
        ("第 2 步 · b", "logits 切片 256 个 id"),
        ("第 3 步 · c", "logits 切片 256 个 id"),
        ("第 4 步 · d", "logits 切片 2 个 id"),
    ]
    for cx, (t, s) in zip(cols, heads):
        c.text(cx, 82, t, size=12.5, bold=True, fill=ROLES["model"][2])
        c.text(cx, 99, s, size=10.5, fill=DIM)
    nw, nh = 112, 26

    def node(cx, cy, text, kept, w=nw, role="model"):
        if kept:
            c.box(cx - w / 2, cy - nh / 2, w, None, [text], h=nh, role=role, size=11, pad=4, radius=6, stroke_w=1.6)
        else:
            c.box(cx - w / 2, cy - nh / 2, w, None, [D(text)], h=nh, role="neutral", size=11, pad=4, radius=6, dashed=True, fill="#FFFFFF")
        return (cx - w / 2, cx + w / 2)

    def edge(p, q, kept):
        c.arrow([p, q], role="model" if kept else "neutral", dashed=not kept, width=1.5 if kept else 1.0, color=None if kept else "#B8C0C8", head=False)

    root_y = 300
    root = c.box(cols[0] - 38, root_y - 13, 76, None, ["root"], h=26, role="neutral", size=11, pad=4)
    ay = {"12": 222, "3": 303, "40": 354, "77": 392}
    A = {"12": ("a=12  −0.4", True), "3": ("a=3  −0.9", True), "40": ("a=40  −1.5", True), "77": ("a=77  −2.6", False)}
    for k, y in ay.items():
        t, kept = A[k]
        node(cols[1], y, t, kept)
        edge((root.r, root.cy), (cols[1] - nw / 2, y), kept)
    by = {"12-40": 192, "12-55": 252, "3-9": 303, "40-1": 354}
    B_ = {"12-40": ("b=40  −0.7", True, "12"), "12-55": ("b=55  −1.6", True, "12"), "3-9": ("b=9  −1.0", True, "3"), "40-1": ("b=1  −1.9", False, "40")}
    for k, y in by.items():
        t, kept, par = B_[k]
        node(cols[2], y, t, kept)
        edge((cols[1] + nw / 2, ay[par]), (cols[2] - nw / 2, y), kept)
    cy_ = {"12-40-7": 167, "12-40-93": 218, "12-55-2": 252, "3-9-70": 286, "3-9-71": 320}
    C_ = {"12-40-7": ("c=7  −0.9", True, "12-40"), "12-40-93": ("c=93  −1.5", True, "12-40"), "12-55-2": ("c=2  −1.8", False, "12-55"),
          "3-9-70": ("c=70  −1.2", True, "3-9"), "3-9-71": ("c=71  −2.3", False, "3-9")}
    for k, y in cy_.items():
        t, kept, par = C_[k]
        node(cols[3], y, t, kept)
        edge((cols[2] + nw / 2, by[par]), (cols[3] - nw / 2, y), kept)
    dy = {"12-40-7-0": 150, "12-40-7-1": 184, "12-40-93-0": 218, "3-9-70-0": 286}
    D_ = {"12-40-7-0": ("d=0 · item 4813  −1.0", True, "12-40-7"), "12-40-7-1": ("d=1 · item 977  −1.4", True, "12-40-7"),
          "12-40-93-0": ("d=0 · item 52  −1.6", False, "12-40-93"), "3-9-70-0": ("d=0 · item 20  −1.3", True, "3-9-70")}
    for k, y in dy.items():
        t, kept, par = D_[k]
        node(cols[4] + 12, y, t, kept, w=150, role="artifact")
        edge((cols[3] + nw / 2, cy_[par]), (cols[4] + 12 - 75, y), kept)
    # beams row
    c.frame(15, 422, 970, 60, "", "neutral", dashed=False)
    counts = ["1 条", "候选 4 → 留 3", "候选 4 → 留 3", "候选 5 → 留 3", "候选 4 → 留 3"]
    c.text(26, 441, "beam 数", size=11.5, bold=True, anchor="start", fill=ROLES["model"][2])
    for cx, t in zip(cols[1:], counts[1:]):
        c.text(cx + (12 if cx == cols[4] else 0), 468, t, size=11.5)
    c.text(cols[0], 468, "1 条", size=11.5)
    # mask strip
    my = 500
    c.text(25, my + 12, "一步里的掩码：第 3 步，前缀 (12, 40) 对应的 children[2] 这一行（256 个位置）", size=12.5, bold=True, anchor="start", fill=ROLES["model"][2])
    sx0, sw = 30, 940
    c.raw(f'<rect x="{sx0}" y="{my + 26}" width="{sw}" height="22" rx="3" fill="#E4E7EA" stroke="#B8C0C8"/>')
    for code in (7, 93):
        xx = sx0 + sw * code / 256
        c.raw(f'<rect x="{xx - 3:.1f}" y="{my + 24}" width="7" height="26" rx="2" fill="{ROLES["artifact"][0]}"/>')
    c.text(sx0 + sw * 7 / 256 + 4, my + 66, "7 → 允许（保留 logit）", size=11, anchor="start", fill=ROLES["artifact"][2], owner="m7")
    c.text(sx0 + sw * 93 / 256, my + 66, "93 → 允许", size=11, anchor="middle", fill=ROLES["artifact"][2], owner="m93")
    c.text(sx0 + sw * 175 / 256, my + 42, "其余 254 个位置 = −1，对应 logit 置 −∞", size=11.5, fill=DIM, owner="mgrey")
    c.text(30, my + 92, "trie.children[t]：LongTensor [n_nodes_t, width_t]，条目是下一层节点号（最后一层是 item_idx），−1 表示该延续不存在；一步 = 一次张量查表。", size=11.5, anchor="start")
    c.text(30, my + 112, "每步：logprob = logit − logsumexp（全词表归一化）→ 掩码 → 加累计分 → top-K；KV cache 按存活 beam 重排。", size=11.5, anchor="start", fill=DIM)
    c.text(30, my + 132, "最后一层的 K 条叶子是 K 条不同路径 = K 个不同商品，所以候选合法且不重复，不需要事后过滤。", size=11.5, anchor="start", fill=INK)
    c.legend(20, 676, roles=("model", "artifact", "neutral"), names={"model": "保留的 beam", "artifact": "叶子 = 商品", "neutral": "被剪掉（虚线）"})
    return c


# ============================================================================== 图 13
def fig13_serving_paths() -> Canvas:
    c = Canvas(
        W, 920, "图 13 在线服务的四条路径",
        "同一个引擎、同一个缓存，四种用法：同步微批、近线刷新、异步任务、离线批量",
        label="服务路径：同步路径经缓存和微批队列等待结果，近线路径在事件后失效并后台刷新缓存，异步路径返回 202 并轮询、结果写入候选存储，离线批量生成候选文件供排序复用",
    )
    bw, gap, x0 = 140, 22, 25
    X = [x0 + (bw + gap) * i for i in range(6)]

    def lane(y, h, title, role, tag):
        c.frame(15, y, 970, h, title, role, dashed=False)
        st, fl, dk = ROLES[role]
        tw_ = tw(tag, 11) + 16
        c.raw(f'<rect x="{985 - tw_ - 12:.1f}" y="{y + 6}" width="{tw_:.1f}" height="18" rx="9" fill="{fl}" stroke="{st}"/>')
        c.text(985 - 12 - tw_ / 2, y + 19, tag, size=11, fill=dk, owner=f"tag{y}")

    # ---- lane 1 sync
    y = 66
    lane(y, 236, "① 同步 · 微批  POST /v1/recall  （调用方等结果）", "online", "超时 10 s")
    by = y + 58
    h1 = 112
    l1 = [
        c.box(X[0], by, bw, "请求", [S("user_id | history"), S("k, exclude_history")], h=h1, role="data"),
        c.box(X[1], by, bw, "校验 + 取历史", ["history 的 asin → idx", "或 HistoryStore.get"], h=h1, role="online"),
        c.box(X[2], by, bw, "查 CandidateCache", [S("key = (user, hash(最近20), k, exclude)")], h=h1, role="neutral", size=11),
        c.box(X[3], by, bw, "MicroBatcher 队列", ["≤ 16 条，或等满 10 ms", D("单线程 executor 串行用 GPU")], h=h1, role="online"),
        c.box(X[4], by, bw, "引擎一批推理", [S("recall_batch"), "整批 prefill + 解码", D("批内 beams 取最大；exclude_history 时 k + |已看|，≤ 80")], h=h1, role="model"),
        c.box(X[5], by, bw, "后处理 + 响应", ["去已看过，截断到 k", "写缓存，返回 latency_ms"], h=h1, role="artifact"),
    ]
    for a, b in zip(l1, l1[1:]):
        c.arrow([a.right(), b.left()], role="online")
    # hit shortcut
    c.arrow([l1[2].top(), (l1[2].cx, by - 14), (l1[5].cx, by - 14), l1[5].top()], role="artifact", dashed=True)
    c.label((l1[2].cx + l1[5].cx) / 2, by - 20, "命中 → 直接返回 cache_hit: true，不碰 GPU", size=11, fill=ROLES["artifact"][2])
    # errors
    ey = by + h1 + 10
    for r, t in [(l1[1], "未知 user → 404\n未知 asin → 422"), (l1[3], "队列满 → 503\n+ Retry-After: 1"), (l1[4], "超时 → 504\n异常 → 500")]:
        c.box(r.x - 6, ey, bw + 12, None, [("n", t)], h=40, role="bad", size=10.4, pad=4, dashed=True)
        c.arrow([r.bottom(), (r.cx, ey)], role="bad", dashed=True, width=1.1)
    # ---- lane 2 near-line
    y = 318
    lane(y, 162, "② 近线 · 事件刷新  POST /v1/events  （用户刚点了商品，先写历史再失效缓存）", "model", "事件触发")
    by2 = y + 44
    h2 = 100
    l2 = [
        c.box(X[0], by2, bw, "事件", [S("user_id, item_id"), S("timestamp")], h=h2, role="data"),
        c.box(X[1], by2, bw, "HistoryStore.append", ["用户历史末尾加一项", D("新用户则创建")], h=h2, role="neutral"),
        c.box(X[2], by2, bw, "invalidate_user", ["该用户旧缓存立刻失效", D("下次请求不会读到过期候选")], h=h2, role="online"),
        c.box(X[3], by2, bw, "立即返回 202", [S("accepted, refresh_scheduled"), D("不等推理")], h=h2, role="artifact"),
        c.box(X[4], by2, bw, "后台刷新", ["同一用户 50 ms 内的事件合并成一次", D("走缓存 → 微批队列 → 引擎")], h=h2, role="model"),
        c.box(X[5], by2, bw, "写回缓存", [S("CandidateCache.put"), "后续同步请求直接命中", D("过载则放弃，同步路径兜底")], h=h2, role="neutral"),
    ]
    for a, b in zip(l2, l2[1:]):
        c.arrow([a.right(), b.left()], role="model" if a is not l2[2] else "online")
    c.arrow([l2[5].top(), (l2[5].cx, 310), (l1[2].cx, 310), l1[2].bottom()], role="neutral", dashed=True)
    c.label(l1[2].cx - 6, 270, "写回 / 失效", size=11, anchor="end")
    # ---- lane 3 async
    y = 496
    lane(y, 196, "③ 异步 · 任务  POST /v1/recall/jobs  （批量用户，先拿回执）", "data", "HTTP 202 + 轮询")
    by3 = y + 44
    h3 = 112
    l3 = [
        c.box(X[0], by3, bw, "提交任务", [S("user_ids[], k"), D("校验后入队，不做推理")], h=h3, role="data"),
        c.box(X[1], by3, bw, "202 Accepted", [S("job_id, status: queued"), D("客户端可以断开")], h=h3, role="artifact"),
        c.box(X[2], by3, bw, "JobManager worker", ["后台协程取任务", D("每 32 个用户切一块")], h=h3, role="online"),
        c.box(X[3], by3, bw, "run_exclusive", ["与同步路径共用单线程 executor", D("不抢 GPU，不并发跑两个 batch")], h=h3, role="model"),
        c.box(X[4], by3, bw, "CandidateStore", ["写 parquet", S("user, cand_items, cand_scores"), ], h=h3, role="artifact"),
        c.box(X[5], by3, bw, "排序模型读取", [S("GET /v1/recall/jobs/{id}"), "status: queued → running → succeeded", D("给出 result_path")], h=h3, role="data", size=11),
    ]
    for a, b in zip(l3, l3[1:]):
        c.arrow([a.right(), b.left()], role="online")
    c.text(500, by3 + h3 + 20, "轮询：客户端定期 GET 任务状态；进度 done / total 实时可查，失败时 status: failed + error。", size=11.5, fill=DIM)
    # ---- lane 4 offline
    y = 708
    lane(y, 172, "④ 离线批量  scripts/07_infer.sh  （不经过 HTTP，评测与排序训练用）", "artifact", "批处理")
    by4 = y + 44
    h4 = 112
    l4 = [
        c.box(X[0], by4, bw, "样本 parquet", [S("sft/{val,test}"), D("50,985 条 / 份")], h=h4, role="data"),
        c.box(X[1], by4, bw, "分片", ["按 shard 切开并行", D("merge_shards 合并")], h=h4, role="neutral"),
        c.box(X[2], by4, bw, "批量生成", [S("generate_candidates"), "同一个约束 Beam Search", S("K = 50")], h=h4, role="model", size=10.8),
        c.box(X[3], by4, bw, "candidates.parquet", ["每个样本 50 个 item + 分数", D("下游排序模型复用")], h=h4, role="artifact"),
        c.box(X[4], by4, bw, "评测", ["HR@50 / NDCG@50", D("校验：合法、不重复")], h=h4, role="online"),
    ]
    for a, b in zip(l4, l4[1:]):
        c.arrow([a.right(), b.left()], role="artifact")
    c.legend(20, 906, extra=[("dash", "快捷路径 / 异常出口")])
    return c


FIGURES = {
    "fig01_system_overview.svg": fig01_system_overview,
    "fig02_inference_pipeline.svg": fig02_inference_pipeline,
    "fig03_training_pipeline.svg": fig03_training_pipeline,
    "fig05_gated_fusion.svg": fig05_gated_fusion,
    "fig08_rqvae_sid.svg": fig08_rqvae_sid,
    "fig10_prompt_and_tokens.svg": fig10_prompt_and_tokens,
    "fig11_two_stage_sft.svg": fig11_two_stage_sft,
    "fig12_trie_beam_search.svg": fig12_trie_beam_search,
    "fig13_serving_paths.svg": fig13_serving_paths,
}


def build_all(out_dir: Path, only: list[str] | None = None) -> int:
    out_dir = Path(out_dir)
    total = 0
    for name, fn in FIGURES.items():
        if only and not any(o in name for o in only):
            continue
        total += len(fn().save(out_dir / name))
    return total
