"""Data-driven charts for the design document (matplotlib, Agg).

    .venv/bin/python scripts/docs/charts.py --only fig04 fig06 fig09     # light, no torch
    scripts/locked.sh .venv/bin/python scripts/docs/charts.py --only fig07   # imports torch (CPU)
    (no --only -> every chart; each is skipped with a warning when its inputs are missing)

Charts: fig04_dataset_stats, fig06_fusion_ablation, fig07_gate_vs_reliability,
fig09_codebook_utilization, fig16_qwen_val_curves, fig17_qwen_seed_comparison,
fig18_qwen_effective_codes (the last three read outputs/ and outputs/carc/ at build time).
Outputs go to docs/figures/ (PNG, 150 dpi, 1000+ px wide);
fig07 also writes docs/results/fusion_gate_analysis.json.
Re-running after more inputs exist is sufficient.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

log = logging.getLogger("charts")

# ---- palette (dataviz reference palette; categorical slots 1/2 + neutrals) --------------------
INK = "#191919"
INK2 = "#666666"
GRID = "#e4e4e4"
NEUTRAL = "#b3b3b3"  # baselines / non-focus marks
BLUE = "#257de0"  # trained / main series
ORANGE = "#f47230"  # the selected model / emphasis
BLUE_LIGHT = "#9cc4f0"

CJK = {"ok": False}


# ---- fonts ------------------------------------------------------------------------------------
def setup_font() -> None:
    candidates = [
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    ]
    for c in candidates:
        if Path(c).exists():
            font_manager.fontManager.addfont(c)
            bold = Path(c).with_name(Path(c).stem + "bd" + Path(c).suffix)  # msyh.ttc -> msyhbd.ttc
            if bold.exists():
                font_manager.fontManager.addfont(str(bold))
            name = font_manager.FontProperties(fname=c).get_name()
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            CJK["ok"] = True
            log.info("CJK font: %s", name)
            break
    else:
        log.warning("no CJK font found; falling back to English labels")
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": NEUTRAL,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def T(zh: str, en: str) -> str:
    """Chinese label when a CJK font is registered, else the English fallback."""
    return zh if CJK["ok"] else en


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def load_json(p: Path):
    return json.loads(p.read_text())


def missing(name: str, *paths: Path) -> bool:
    gone = [str(p) for p in paths if not p.exists()]
    if gone:
        log.warning("skip %s: missing inputs %s", name, gone)
        return True
    return False


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("wrote %s", path)


# ---- fig04: dataset statistics ----------------------------------------------------------------
def fig04(root: Path, out: Path) -> None:
    seq_p = root / "data/processed/sequences.parquet"
    st_p = root / "data/processed/stats.json"
    if missing("fig04", seq_p, st_p):
        return
    import pyarrow.parquet as pq

    st = load_json(st_p)
    items_col = pq.read_table(seq_p, columns=["items"]).column("items").to_pylist()
    lens = np.array([len(x) for x in items_col])
    n_items = int(st["n_items"])
    # train interactions = every sequence minus its last two items (val / test targets)
    train_ids = np.concatenate([np.asarray(x[:-2], dtype=np.int64) for x in items_col])
    cnt = np.bincount(train_ids, minlength=n_items)
    cold = int((cnt == 0).sum())
    log.info("fig04: users=%d train interactions=%d cold=%d (stats.json says %s)",
             len(lens), len(train_ids), cold, st.get("n_cold_items"))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]})

    # (a) sequence length
    ax = axes[0]
    xmax = 60
    vals, freq = np.unique(lens, return_counts=True)
    keep = vals <= xmax
    ax.bar(vals[keep], freq[keep], width=0.85, color=BLUE, linewidth=0)
    ax.set_yscale("log")
    style_axes(ax)
    med, p99 = float(np.median(lens)), float(np.percentile(lens, 99))
    for v, lab, dy in [(med, T(f"中位数 {med:.0f}", f"median {med:.0f}"), 0.62),
                       (p99, T(f"P99 {p99:.0f}", f"P99 {p99:.0f}"), 0.05)]:
        ax.axvline(v, color=ORANGE, lw=1, ls=(0, (3, 2)))
        ax.text(v + 1, freq.max() * dy, lab, color=INK, fontsize=8.5, va="center")
    ax.set_xlim(3, xmax)
    over = int((lens > xmax).sum())
    ax.set_xlabel(T(f"用户序列长度（均值 {lens.mean():.1f}，最长 {lens.max()}；>{xmax} 的 {over} 人未画出）",
                    f"sequence length (mean {lens.mean():.1f}, max {lens.max()}; {over} users >{xmax} not shown)"),
                  fontsize=8)
    ax.set_ylabel(T("用户数（对数轴）", "users (log)"))
    ax.set_title(T("(a) 用户序列长度", "(a) sequence length"))

    # (b) item popularity (training interactions), rank vs count
    ax = axes[1]
    srt = np.sort(cnt[cnt > 0])[::-1]
    rank = np.arange(1, len(srt) + 1)
    ax.plot(rank, srt, color=BLUE, lw=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_axes(ax, "both")
    top1 = srt[: max(1, int(0.01 * n_items))].sum() / srt.sum()
    top10 = srt[: int(0.10 * n_items)].sum() / srt.sum()
    ax.set_xlabel(T("商品按热度排名（对数轴；仅含训练期出现过的商品）", "item rank (log; items seen in train)"), fontsize=8)
    ax.set_ylabel(T("训练交互次数（对数轴）", "train interactions (log)"))
    ax.set_title(T("(b) 商品热度：长尾", "(b) item popularity"))
    ax.text(0.97, 0.97,
            T(f"前 1% 商品占 {top1:.0%} 训练交互\n前 10% 占 {top10:.0%}\n中位商品仅 {int(np.median(srt))} 次",
              f"top 1% items: {top1:.0%}\ntop 10%: {top10:.0%}\nmedian item: {int(np.median(srt))}"),
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)

    # (c) split summary
    ax = axes[2]
    # one val and one test sample per user, train samples from stats.json (n_interactions - 3U);
    # cross-checked against data/sft/stats.json when it exists
    ns = {"train": int(st["n_train_samples"]), "val": int(st["n_users"]), "test": int(st["n_users"])}
    sft_p = root / "data/sft/stats.json"
    if sft_p.exists():
        sft = load_json(sft_p)["n_samples"]
        got = {k: int(sft[k]) for k in ("train", "val", "test")}
        if got != ns:
            raise SystemExit(f"fig04: sft stats {got} disagree with processed stats {ns}")
    labels = [T("训练样本", "train"), T("验证样本", "val"), T("测试样本", "test")]
    colors = [BLUE, NEUTRAL, NEUTRAL]
    vs = [ns["train"], ns["val"], ns["test"]]
    y = np.arange(3)[::-1]
    ax.barh(y, vs, color=colors, height=0.55, linewidth=0)
    for yi, v in zip(y, vs, strict=True):
        ax.text(v + max(vs) * 0.02, yi, f"{v:,}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(vs) * 1.35)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_title(T("(c) 切分（每用户 1 条验证 / 1 条测试）", "(c) split (1 val + 1 test per user)"))
    cv, ct = int(st["n_val_targets_cold"]), int(st["n_test_targets_cold"])
    ax.text(0.0, -0.12,
            T(f"冷启动目标（训练中从未出现）：验证 {cv}（{cv / ns['val']:.2%}），\n测试 {ct}（{ct / ns['test']:.2%}）；"
              f"训练期零交互商品 {st['n_cold_items']} 个",
              f"cold targets: val {cv} ({cv / ns['val']:.2%}), test {ct} ({ct / ns['test']:.2%});\n"
              f"{st['n_cold_items']} items unseen in train"),
            transform=ax.transAxes, fontsize=8, color=INK2, va="top")

    fig.suptitle(
        T(f"数据集：Amazon Reviews 2023 · Industrial_and_Scientific（5-core）— "
          f"{st['n_users']:,} 用户 · {n_items:,} 商品 · {st['n_interactions']:,} 条交互",
          f"Amazon Reviews 2023 Industrial_and_Scientific 5-core: {st['n_users']:,} users, "
          f"{n_items:,} items, {st['n_interactions']:,} interactions"),
        x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=2.2)
    save(fig, out / "fig04_dataset_stats.png")


# ---- fig06: fusion ablation -------------------------------------------------------------------
ABL_ORDER = ["raw_text", "raw_image", "raw_mean", "text_only", "image_only", "mean", "concat",
             "scalar_gate", "gated_noreg", "gated"]
ABL_ZH = {
    "raw_text": "原始文本向量", "raw_image": "原始图像向量", "raw_mean": "原始图文直接平均",
    "text_only": "训练 · 仅文本", "image_only": "训练 · 仅图像", "mean": "训练 · 固定 0.5 平均",
    "concat": "训练 · 拼接+MLP", "scalar_gate": "训练 · 标量门控",
    "gated_noreg": "训练 · 逐维门控（无可靠性正则）", "gated": "训练 · 逐维残差门控（选用）",
}


def fig06(root: Path, out: Path) -> None:
    p = root / "data/fusion/ablation.json"
    if missing("fig06", p):
        return
    ab = load_json(p)
    res = ab["results"]
    prot = ab.get("protocol", {})
    rows = [(k, res[k]["val"]["HR@50"], res[k]["val"]["HR@10"]) for k in ABL_ORDER if k in res]
    rows += [(k, v["val"]["HR@50"], v["val"]["HR@10"]) for k, v in res.items() if k not in ABL_ORDER]
    rows.sort(key=lambda r: r[1])  # ascending -> best at top of the barh
    absent = [k for k in ABL_ORDER if k not in res]
    if absent:
        log.warning("fig06: variants not in ablation.json yet: %s", absent)
    names = [r[0] for r in rows]

    def color(k: str) -> str:
        return ORANGE if k == "gated" else (NEUTRAL if k.startswith("raw_") else BLUE)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.55 * len(rows) + 2.4), sharey=True)
    y = np.arange(len(rows))
    for ax, idx, title in [(axes[0], 1, "HR@50"), (axes[1], 2, "HR@10")]:
        vs = [r[idx] * 100 for r in rows]
        ax.barh(y, vs, color=[color(k) for k in names], height=0.62, linewidth=0)
        for yi, v, k in zip(y, vs, names, strict=True):
            ax.text(v + max(vs) * 0.015, yi, f"{v:.2f}%", va="center", fontsize=9,
                    color=INK, fontweight="bold" if k == "gated" else "normal")
        ax.set_xlim(0, max(vs) * 1.18)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(NEUTRAL)
        ax.tick_params(length=0)
        ax.set_title(T(f"验证集 {title}", f"validation {title}"))
    axes[0].set_yticks(y, [T(ABL_ZH.get(k, k), k) for k in names])
    for tl, k in zip(axes[0].get_yticklabels(), names, strict=True):
        if k == "gated":
            tl.set_fontweight("bold")
            tl.set_color(INK)
    # legend by hand (identity never color-only: labels already carry names)
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=NEUTRAL, label=T("未训练的原始 SigLIP2 向量", "raw SigLIP2 vectors")),
                 Patch(color=BLUE, label=T("训练得到的 256 维融合变体", "trained 256-d variants")),
                 Patch(color=ORANGE, label=T("选用模型", "selected model"))],
        loc="lower left", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.0, 0.0))
    sub = T(
        f"用户历史向量召回（最近 {prot['history_len']} 个商品，衰减 {prot['decay']}），"
        f"{prot['n_val']:,} 个验证用户；只用验证集选模型。",
        f"vector recall over {prot['n_val']:,} validation users")
    note = ""
    if absent:
        note = T(f"尚未完成的变体（图中暂缺）：{'、'.join(ABL_ZH[k] for k in absent)}",
                 f"  pending variants: {', '.join(absent)}")
    fig.text(0.01, 0.985, T("图文融合消融：逐维残差门控 vs 各基线", "Fusion ablation"),
             fontsize=12, fontweight="bold", ha="left", va="top")
    fig.text(0.01, 0.935, sub, fontsize=8.5, color=INK2, ha="left", va="top")
    if note:
        fig.text(0.01, 0.895, note.strip(), fontsize=8.5, color=ORANGE, ha="left", va="top")
    fig.text(0.99, 0.0, T("简历参考目标（非实测）：文本 6.50% → 融合 7.75%（HR@50）",
                          "resume reference target (not measured): 6.50% -> 7.75% HR@50"),
             fontsize=8, color=INK2, ha="right", va="bottom")
    fig.tight_layout(w_pad=1.5, rect=(0, 0.06, 1, 0.86))
    save(fig, out / "fig06_fusion_ablation.png")


# ---- fig07: gate vs reliability (needs torch, CPU) --------------------------------------------
def fusion_gate_analysis(root: Path, results: Path) -> dict | None:
    need = [root / "data/fusion/model.pt", root / "data/fusion/reliability.npy",
            root / "data/features/text_emb.npy", root / "data/features/image_emb.npy",
            root / "data/features/image_mask.npy"]
    if missing("fig07", *need):
        return None
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch

    sys.path.insert(0, str(root / "src"))
    from genrec.fusion.model import GatedFusion

    ck = torch.load(root / "data/fusion/model.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    text = np.load(need[2], mmap_mode="r")
    image = np.load(need[3], mmap_mode="r")
    mask = np.load(need[4]).astype(bool)
    n = text.shape[0]
    model = GatedFusion(text.shape[1], int(cfg["model"]["out_dim"]), int(cfg["model"]["proj_hidden"]),
                        int(cfg["model"]["gate_hidden"]), float(cfg["model"]["dropout"]),
                        cfg["variant"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    d = int(cfg["model"]["out_dim"])
    g_sum = np.zeros(d)
    share = np.zeros(n, dtype=np.float64)
    gmean_item = np.zeros(n, dtype=np.float64)
    g_dim_hi = np.zeros(d)  # per-dimension count of items with gate>0.5
    g_sq = np.zeros(d)
    n_img = int(mask.sum())
    with torch.no_grad():
        for s in range(0, n, 4096):
            t = torch.as_tensor(np.array(text[s : s + 4096]), dtype=torch.float32)
            im = torch.as_tensor(np.array(image[s : s + 4096]), dtype=torch.float32)
            mk = torch.as_tensor(mask[s : s + 4096])
            o = model(t, im, mk)
            m = mk.float().unsqueeze(-1)
            mg = m * o.gate
            img_e = (mg * o.h_v).pow(2).sum(-1)
            txt_e = ((1 - mg) * o.h_t).pow(2).sum(-1)
            share[s : s + 4096] = (img_e / (img_e + txt_e)).numpy()
            gmean_item[s : s + 4096] = o.gate.mean(-1).numpy()
            g_sum += (o.gate * m).sum(0).numpy()
            g_dim_hi += ((o.gate > 0.5).float() * m).sum(0).numpy()
            g_sq += (o.gate.double().pow(2) * m.double()).sum(0).numpy()
    g_dim = g_sum / n_img
    hi_frac = g_dim_hi / n_img
    g_dim_std = np.sqrt(np.maximum(g_sq / n_img - g_dim**2, 0.0))
    rel = np.load(root / "data/fusion/reliability.npy")
    r, sh, gi = rel[mask], share[mask], gmean_item[mask]
    pear = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None  # noqa: E731
    from scipy.stats import spearmanr

    sp = float(spearmanr(sh, r).statistic)
    stats = {
        "n_items": int(n), "n_items_with_image": n_img,
        "per_dim_mean_gate": {
            "min": float(g_dim.min()), "max": float(g_dim.max()), "mean": float(g_dim.mean()),
            "n_dims_below_0.1": int((g_dim < 0.1).sum()), "n_dims_above_0.9": int((g_dim > 0.9).sum()),
            "n_dims_mean_gate_gt_0.5": int((g_dim > 0.5).sum()),
            "n_dims_between_0.1_0.9": int(((g_dim >= 0.1) & (g_dim <= 0.9)).sum()),
            "values": [float(x) for x in g_dim],
        },
        "per_item_mean_gate": {"mean": float(gi.mean()), "std": float(gi.std()),
                               "min": float(gi.min()), "max": float(gi.max())},
        "per_dim_fraction_of_items_with_gate_gt_0.5_mean": float(hi_frac.mean()),
        "per_dim_consistency": {
            "n_dims_gate_gt_0.5_for_ge_99pct_items": int((hi_frac >= 0.99).sum()),
            "n_dims_gate_gt_0.5_for_le_1pct_items": int((hi_frac <= 0.01).sum()),
            "mean_across_item_std_of_a_dimension_gate": float(g_dim_std.mean()),
            "max_across_item_std_of_a_dimension_gate": float(g_dim_std.max()),
        },
        "reliability": {"mean": float(r.mean()), "std": float(r.std()),
                        "min": float(r.min()), "max": float(r.max())},
        "effective_image_share": {"mean": float(sh.mean()), "std": float(sh.std()),
                                  "min": float(sh.min()), "max": float(sh.max())},
        "pearson_share_vs_reliability": pear(sh, r),
        "spearman_share_vs_reliability": sp,
        "pearson_item_mean_gate_vs_reliability": pear(gi, r),
        "definition": "share_i = ||m*g*h_v||^2 / (||(1-m*g)*h_t||^2 + ||m*g*h_v||^2), "
                      "m = image present; statistics over items with an image",
        "variant": cfg["variant"],
    }
    results.mkdir(parents=True, exist_ok=True)
    (results / "fusion_gate_analysis.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    stats["_arrays"] = {"g_dim": g_dim, "r": r, "share": sh}
    return stats


def fig07(root: Path, out: Path, results: Path) -> None:
    s = fusion_gate_analysis(root, results)
    if s is None:
        return
    a = s.pop("_arrays")
    g_dim, r, sh = a["g_dim"], a["r"], a["share"]
    pd = s["per_dim_mean_gate"]
    log.info("fig07: dims>0.5=%d, <0.1=%d, >0.9=%d; pearson=%.3f", pd["n_dims_mean_gate_gt_0.5"],
             pd["n_dims_below_0.1"], pd["n_dims_above_0.9"], s["pearson_share_vs_reliability"] or float("nan"))

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9))
    pc = s["per_dim_consistency"]
    cons = pc["n_dims_gate_gt_0.5_for_ge_99pct_items"] + pc["n_dims_gate_gt_0.5_for_le_1pct_items"]
    ax = axes[0]
    ax.hist(g_dim, bins=np.linspace(0, 1, 26), color=BLUE, linewidth=0)
    style_axes(ax)
    ax.set_xlabel(T("该维度的平均门控值 g（对全部商品）", "mean gate of the dimension"))
    ax.set_ylabel(T("维度数（共 256）", "dimensions (of 256)"))
    ax.set_title(T("(a) 逐维门控：接近二值", "(a) per-dimension gate"))
    ax.text(0.5, 0.97,
            T(f"g>0.5（偏图像）：{pd['n_dims_mean_gate_gt_0.5']} 维\ng<0.5（偏文本）：{256 - pd['n_dims_mean_gate_gt_0.5']} 维\n"
              f"介于 0.1–0.9：{pd['n_dims_between_0.1_0.9']} 维\n"
              f"{cons} 维对 ≥99% 的商品方向一致",
              f"g>0.5 (image): {pd['n_dims_mean_gate_gt_0.5']}\ng<0.5 (text): {256 - pd['n_dims_mean_gate_gt_0.5']}\n"
              f"0.1-0.9: {pd['n_dims_between_0.1_0.9']}\n{cons} dims consistent for >=99% items"),
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5)

    ax = axes[1]
    ax.hist(r, bins=40, color=BLUE, linewidth=0)
    style_axes(ax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.axvline(r.mean(), color=ORANGE, lw=1.2, ls=(0, (3, 2)))
    ax.text(r.mean(), ax.get_ylim()[1] * 0.97, T(f" 均值 {r.mean():.2f}", f" mean {r.mean():.2f}"),
            color=INK, fontsize=8.5, va="top")
    ax.set_xlabel(T("商品可靠性目标 ρ（训练期行为图估计）", "per-item reliability target"))
    ax.set_ylabel(T("商品数", "items"))
    ax.set_title(T("(b) 可靠性目标的分布", "(b) reliability target"))

    ax = axes[2]
    h = ax.hist2d(r, sh, bins=40, cmap="Blues", cmin=1, norm=matplotlib.colors.LogNorm())
    style_axes(ax, "both")
    ax.set_xlabel(T("可靠性目标 ρ", "reliability target"))
    ax.set_ylabel(T("有效图像能量占比", "effective image energy share"))
    ax.set_title(T("(c) 门控是否跟着可靠性走", "(c) gate vs reliability"))
    pr, sp = s["pearson_share_vs_reliability"], s["spearman_share_vs_reliability"]
    ax.text(0.03, 0.97, T(f"Pearson r = {pr:.3f}\nSpearman ρ = {sp:.3f}\nn = {len(r):,} 件商品",
                          f"Pearson r = {pr:.3f}\nSpearman = {sp:.3f}\nn = {len(r):,}"),
            transform=ax.transAxes, va="top", fontsize=9, color=INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    cb = fig.colorbar(h[3], ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(T("商品数（对数）", "items (log)"), fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7.5)
    fig.suptitle(T("门控学到了什么：训练好的融合模型（data/fusion/model.pt）", "What the trained gate does"),
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout(w_pad=1.8)
    save(fig, out / "fig07_gate_vs_reliability.png")


# ---- fig09: codebook utilization --------------------------------------------------------------
def fig09(root: Path, out: Path) -> None:
    cr, sid, stp = root / "data/sid/codes_raw.npy", root / "data/sid/sid.npy", root / "data/sid/stats.json"
    if missing("fig09", cr, sid, stp):
        return
    codes = np.load(cr).astype(np.int64)
    sidv = np.load(sid).astype(np.int64)
    st = load_json(stp)
    ur = st.get("utilization_raw", {})
    n_levels = codes.shape[1]
    size = 256
    fig = plt.figure(figsize=(10.8, 6.6))
    gs = fig.add_gridspec(2, n_levels, height_ratios=[1.15, 1], hspace=0.62, wspace=0.32)
    for lv in range(n_levels):
        ax = fig.add_subplot(gs[0, lv])
        cnt = np.sort(np.bincount(codes[:, lv], minlength=size))[::-1]
        ax.fill_between(np.arange(size), np.maximum(cnt, 0.5), 0.5, step="mid", color=BLUE,
                        alpha=0.9, linewidth=0)
        style_axes(ax)
        ax.set_yscale("log")
        ax.set_ylim(0.7, max(cnt.max(), 10) * 12)
        ax.set_xlim(0, size - 1)
        ax.set_xlabel(T("码（按使用次数降序排列）", "codes sorted by usage"))
        if lv == 0:
            ax.set_ylabel(T("使用该码的商品数（对数轴）", "items per code (log)"))
        used = ur.get("used_fraction", [None] * n_levels)[lv]
        perp = ur.get("perplexity", [None] * n_levels)[lv]
        used = used if used is not None else float((cnt > 0).mean())
        if perp is None:
            p = cnt[cnt > 0] / cnt.sum()
            perp = float(np.exp(-(p * np.log(p)).sum()))
        ax.set_title(T(f"第 {lv + 1} 层", f"level {lv + 1}"))
        ax.text(0.97, 0.95, T(f"用到 {used:.0%} 的码\n困惑度 {perp:.0f} / {size}",
                              f"used {used:.0%}\nperplexity {perp:.0f}/{size}"),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        if lv == n_levels - 1 and sidv.shape[1] > lv:  # final level-3 code after Sinkhorn
            cf = np.sort(np.bincount(sidv[:, lv], minlength=size))[::-1]
            ax.plot(np.arange(len(cf)), np.maximum(cf, 0.5), color=ORANGE, lw=1.3, drawstyle="steps-mid")
            ax.text(0.97, 0.70, T("橙线：Sinkhorn 之后", "orange: after Sinkhorn"), color=INK,
                    transform=ax.transAxes, ha="right", fontsize=8)

    ax = fig.add_subplot(gs[1, :])
    steps = [
        (T("RQ-VAE 原始编码\n处于碰撞中的商品", "items in collisions\n(raw RQ-VAE codes)"), st.get("n_items_in_collisions_before")),
        (T("Sinkhorn 改派到\n同前缀空闲码", "moved by Sinkhorn\nto a free code"), st.get("n_moved_sinkhorn")),
        (T("强制移到最近\n空闲码", "force-moved\nto nearest free"), st.get("n_force_moved")),
        (T("消歧 token d=1\n（共用叶子）", "disambiguation\ntoken d=1"), st.get("n_disambig_1")),
        (T("处理后仍碰撞", "collisions after"), st.get("n_collisions_after")),
    ]
    steps = [(k, v) for k, v in steps if v is not None]
    xs = np.arange(len(steps))
    cols = [NEUTRAL, BLUE, BLUE, BLUE, ORANGE]
    cols = cols[: len(steps)] if len(steps) < 5 else cols
    vals = [v for _, v in steps]
    ax.bar(xs, vals, width=0.55, color=cols, linewidth=0)
    for x, v in zip(xs, vals, strict=True):
        ax.text(x, v + max(vals) * 0.02, f"{v:,}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(xs, [k for k, _ in steps], fontsize=8.5)
    style_axes(ax)
    ax.set_ylabel(T("商品数", "items"))
    ax.set_ylim(0, max(vals) * 1.15)
    n = st.get("n_items", len(sidv))
    ax.set_title(T(f"碰撞处理：{n:,} 个商品 → 零碰撞（{len(np.unique(sidv, axis=0)):,} 个互不相同的 4-token SID）",
                   f"collision handling: {n:,} items -> {len(np.unique(sidv, axis=0)):,} unique SIDs"))
    fig.suptitle(T("RQ-VAE 码本使用情况与冲突处理", "RQ-VAE codebook utilization & conflict handling"),
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.98)
    save(fig, out / "fig09_codebook_utilization.png")


# ---- Qwen2.5-1.5B results (fig16-fig18): read from outputs/ and outputs/carc/ ------------------
# (label, base directory under the repo root, run name, group)
QWEN_RUNS = [
    ("warmup_full (CARC, seed 42)", "outputs/carc", "warmup_full", "recipe"),
    ("warmup_full (Colab, seed 42)", "outputs", "warmup_full_rerun", "recipe"),
    ("warmup_full_seed43 (CARC)", "outputs/carc", "warmup_full_seed43", "recipe"),
    ("warmup_full_seed44 (Colab)", "outputs", "warmup_full_seed44", "recipe"),
    ("lr 5e-5", "outputs/carc", "warmup_full_lr5e-5", "lr"),
    ("lr 2e-4", "outputs/carc", "warmup_full_lr2e-4", "lr"),
    ("lr 3e-4 batch 512", "outputs/carc", "warmup_full_lr3e-4_bs512", "lr"),
    ("ablation_no_warmup", "outputs/carc", "ablation_no_warmup", "nowarm"),
    ("naive_keep_init (Colab, seed 42)", "outputs", "naive_keep_init", "naive"),
    ("naive_keep_init_seed43 (Colab)", "outputs", "naive_keep_init_seed43", "naive"),
    ("naive_keep_init_seed44 (Colab)", "outputs", "naive_keep_init_seed44", "naive"),
    ("naive_keep_init (CARC, seed 42)", "outputs/carc", "naive_keep_init", "naive"),
    ("warmup_only", "outputs/carc", "warmup_only", "warmonly"),
    ("baseline_lora (CARC)", "outputs/carc", "baseline_lora", "lora"),
    ("baseline_lora (Colab)", "outputs", "baseline_lora", "lora"),
]
GROUP_STYLE = {  # colour, legend text (zh, en)
    "naive": (ORANGE, ("朴素全参数（不预热，保留填充行）", "naive full SFT (keep init)")),
    "recipe": (BLUE, ("预注册配方（预热 + 全参数，lr 1e-4）", "pre-registered recipe")),
    "lr": (BLUE_LIGHT, ("配方的学习率 / batch 变体", "recipe lr / batch variants")),
    "nowarm": ("#7a5fc7", ("无预热消融（高斯初始化）", "no warm-up ablation")),
    "warmonly": (INK2, ("只训 770 个词向量", "embedding warm-up only")),
    "lora": (INK, ("LoRA，词向量冻结", "LoRA, frozen embeddings")),
}


def _qwen_run(root: Path, base: str, run: str) -> dict | None:
    """Per-epoch validation rows, selected epoch, test files and diagnostics of one run (None if absent)."""
    sel = root / base / "sft" / run / "selection.json"
    if not sel.exists():
        return None
    s = load_json(sel)
    out = {
        "epochs": [c["epoch"] for c in s["candidates"]],
        "hr50": [100 * c["HR@50"] for c in s["candidates"]],
        "selected": s["selected"]["epoch"],
        "is_fixed": bool(s["selected_is_fixed"]),
    }
    cand = root / base / "candidates" / run
    for key, rel in (("test_selected", "selected/test.metrics.json"), ("test_fixed", "test.metrics.json")):
        p = cand / rel
        out[key] = load_json(p) if p.exists() else None
    dg = root / base / "sft" / run / "diagnostics_selected" / "diagnostics.json"
    out["diag"] = load_json(dg) if dg.exists() else None
    return out


def _qwen_all(root: Path) -> dict[str, tuple[dict, str]]:
    runs = {}
    for label, base, run, grp in QWEN_RUNS:
        r = _qwen_run(root, base, run)
        if r is None:
            log.warning("qwen run %s/%s not found", base, run)
        else:
            runs[label] = (r, grp)
    return runs


def fig16(root: Path, out: Path) -> None:
    runs = _qwen_all(root)
    if not runs:
        log.warning("skip fig16: no Qwen runs under outputs/")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, zoom in zip(axes, (False, True), strict=True):
        for label, (r, grp) in runs.items():
            if zoom and grp == "lora":
                continue
            colour = GROUP_STYLE[grp][0]
            dashed = "Colab" in label  # style by platform: solid = CARC rows, dashed = Colab A100 runs
            ax.plot(r["epochs"], r["hr50"], color=colour, lw=1.5 if grp in ("naive", "recipe") else 1.1,
                    ls="--" if dashed else "-", marker="o", ms=3, alpha=0.95)
            if r["selected"] in r["epochs"]:
                i = r["epochs"].index(r["selected"])
                ax.plot([r["epochs"][i]], [r["hr50"][i]], marker="*", ms=11, color=colour, mec=INK, mew=0.6, ls="")
        style_axes(ax)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel(T("训练轮数（各行最后一个训练阶段的第几轮）", "epoch of the last stage"))
        ax.set_ylabel(T("完整验证集 HR@50（%）", "validation HR@50 (%)"))
        if zoom:
            ax.set_ylim(7, 14)
            ax.set_title(T("放大（不含 LoRA）；星号 = 验证集选中的轮", "zoom without LoRA; star = selected epoch"))
        else:
            ax.set_ylim(0, 14.5)
            ax.set_title(T("全部 9 个矩阵行与 Colab 副本", "all matrix rows and Colab copies"))
    handles = [plt.Line2D([0], [0], color=c, lw=2) for c, _ in GROUP_STYLE.values()]
    handles.append(plt.Line2D([0], [0], color=INK2, lw=1.5, ls="--"))
    names = [T(*txt) for _, txt in GROUP_STYLE.values()] + [T("实线：CARC 运行；虚线：Colab A100 运行", "solid: CARC; dashed: Colab A100")]
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(T("每轮验证集 HR@50：配方在第 2–3 轮见顶、第 4 轮掉约 4 个百分点；朴素基线到第 4 轮仍在涨",
                   "per-epoch validation HR@50"), x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.0)
    save(fig, out / "fig16_qwen_val_curves.png")


def fig17(root: Path, out: Path) -> None:
    runs = _qwen_all(root)
    arms = {  # arm -> canonical run per seed (one per seed; the CARC copies are drawn as hollow markers)
        "naive": ["naive_keep_init (Colab, seed 42)", "naive_keep_init_seed43 (Colab)", "naive_keep_init_seed44 (Colab)"],
        "recipe": ["warmup_full (Colab, seed 42)", "warmup_full_seed43 (CARC)", "warmup_full_seed44 (Colab)"],
    }
    copies = {"naive": "naive_keep_init (CARC, seed 42)", "recipe": "warmup_full (CARC, seed 42)"}
    if any(k not in runs for v in arms.values() for k in v):
        log.warning("skip fig17: canonical seed runs missing")
        return

    def hr50(label):
        r = runs[label][0]
        return 100 * r["test_selected"]["HR@50"]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    rng = np.random.default_rng(0)
    stats = {}
    for x, (arm, labels) in enumerate(arms.items()):
        colour = GROUP_STYLE[arm][0]
        vals = np.array([hr50(lb) for lb in labels])
        stats[arm] = (vals.mean(), vals.std(ddof=1))
        xs = x + rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(xs, vals, s=46, color=colour, zorder=3, label=None)
        ax.hlines(vals.mean(), x - 0.28, x + 0.28, color=INK, lw=1.6, zorder=4)
        ax.text(x + 0.31, vals.mean(), f"{vals.mean():.2f} ± {vals.std(ddof=1):.2f}", va="center", fontsize=9)
        if copies[arm] in runs:
            ax.scatter([x], [hr50(copies[arm])], s=60, facecolors="none", edgecolors=colour, lw=1.6, zorder=3)
    ax.set_xticks([0, 1], [T("朴素全参数\n（不预热）", "naive"), T("预注册配方\n（预热 + 全参数）", "recipe")])
    ax.set_xlim(-0.5, 1.9)
    style_axes(ax)
    ax.set_ylabel(T("测试集 HR@50（%）", "test HR@50 (%)"))
    ax.set_ylim(10.7, 11.8)
    diff = stats["naive"][0] - stats["recipe"][0]
    ax.set_title(T(f"三个种子：朴素基线高 {diff:.2f} 个百分点", f"three seeds: naive +{diff:.2f} pp"))
    fig.text(0.5, -0.02, T("实心点 = 每个种子一次运行（选中的检查点）；空心圈 = 种子 42 在 CARC 上的拷贝；\n黑线 = 均值，± 为样本标准差",
                           "filled = one run per seed; hollow = CARC copy of seed 42; bar = mean"),
             ha="center", va="top", fontsize=8, color=INK2)
    save(fig, out / "fig17_qwen_seed_comparison.png")


def fig18(root: Path, out: Path) -> None:
    runs = _qwen_all(root)
    runs = {k: v for k, v in runs.items() if v[0]["diag"] is not None}
    if not runs:
        log.warning("skip fig18: no diagnostics_selected")
        return
    levels = ["a", "b", "c"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.4), sharey=False)
    order = ["naive", "recipe", "lr", "nowarm", "warmonly", "lora"]
    short = {"naive": T("朴素", "naive"), "recipe": T("配方", "recipe"), "lr": T("lr 变体", "lr var."),
             "nowarm": T("无预热", "no warm-up"), "warmonly": T("仅预热", "warm-up only"), "lora": "LoRA"}
    rng = np.random.default_rng(1)
    for ax, lv in zip(axes, levels, strict=True):
        tgt = None
        for label, (r, grp) in runs.items():
            lvd = r["diag"]["levels"][lv]
            tgt = lvd["target_concentration"]["effective_codes"]
            x = order.index(grp) + rng.uniform(-0.15, 0.15)
            ax.scatter([x], [lvd["pred_concentration"]["effective_codes"]], s=34, color=GROUP_STYLE[grp][0], zorder=3)
        ax.axhline(tgt, color=INK2, lw=1.2, ls="--")
        ax.text(len(order) - 0.55, tgt, T(f"目标 {tgt:.0f}", f"target {tgt:.0f}"), ha="right", va="bottom",
                fontsize=8.5, color=INK2)
        ax.set_xticks(range(len(order)), [short[g] for g in order], rotation=30, ha="right")
        ax.set_ylim(0, max(tgt * 1.12, 10))
        style_axes(ax)
        ax.set_title(T(f"第 {'abc'.index(lv) + 1} 层（{lv}）", f"level {lv}"))
        if lv == "a":
            ax.set_ylabel(T("预测的有效码数（越接近目标越好）", "predicted effective codes"))
    fig.suptitle(T("验证集 5,000 条样本、选中检查点的预测有效码数：第 1 层只有目标的约 1/3 到 1/2，第 3 层接近目标，LoRA 塌成 1 到 2 个码",
                   "effective codes of predictions, selected checkpoints"), x=0.01, ha="left", fontsize=11.5,
                 fontweight="bold", y=1.0)
    save(fig, out / "fig18_qwen_effective_codes.png")


CHARTS = {"fig04": "fig04", "fig06": "fig06", "fig07": "fig07", "fig09": "fig09",
          "fig16": "fig16", "fig17": "fig17", "fig18": "fig18"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out-dir", default=None, help="default <root>/docs/figures")
    ap.add_argument("--results-dir", default=None, help="default <root>/docs/results")
    ap.add_argument("--only", nargs="*", choices=sorted(CHARTS), default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = Path(args.root).resolve()
    out = Path(args.out_dir) if args.out_dir else root / "docs/figures"
    results = Path(args.results_dir) if args.results_dir else root / "docs/results"
    setup_font()
    todo = args.only or sorted(CHARTS)
    for k in todo:
        if k == "fig04":
            fig04(root, out)
        elif k == "fig06":
            fig06(root, out)
        elif k == "fig07":
            fig07(root, out, results)
        elif k == "fig09":
            fig09(root, out)
        elif k == "fig16":
            fig16(root, out)
        elif k == "fig17":
            fig17(root, out)
        elif k == "fig18":
            fig18(root, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
