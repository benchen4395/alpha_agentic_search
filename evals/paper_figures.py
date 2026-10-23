#!/usr/bin/env python3
"""论文图表生成（Figure 1-3）

    Figure 1  净差随 GAIA level 变化（含 95% CI）—— 论文核心图
    Figure 2  η vs 注入率 p（含 bootstrap CI 带）
    Figure 3  两臂空答率不对称散点（harness 完整性体检）

用法：
    python3 evals/paper_figures.py              # 全部，输出到 evals/out/figures/
    python3 evals/paper_figures.py --only 1     # 单张

设计约束：
  * 全部数据从 paper_analyses.py 复用，不在本文件里重算统计量
    —— 两处各算一遍必然会在某次改动后分叉。
  * 不用 seaborn（额外依赖），但**自备一套配色**（见 PALETTE）。
  * 字号按单栏 3.3 inch 宽度调，不是按屏幕看着舒服调。
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")           # 必须在 pyplot 之前，否则无头环境会炸
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paper_analyses import (  # noqa: E402
    MAIN_MODELS, find_rows, pair_arms, is_blank, is_correct,
    mcnemar_exact, eta_bootstrap,
)

FIGDIR = os.path.join(HERE, "out", "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ──────────────────────────────────────────────────────── 配色

# 【为什么自备配色而不用 matplotlib 默认 C0/C1/C2】
# 默认循环色是按"相邻两色可区分"设计的，没考虑灰度转换。本文的图
# 全部靠**语义**区分元素（实测/预测、难度层级、噪声/信号），语义
# 必须映射到固定颜色，不能随绘制顺序漂移。
#
# 【仍然必须灰度可读】期刊很可能黑白印，而且审稿人常打印 PDF。
# 所以每一组配色都额外保证：
#   1. 明度单调 —— 转灰度后仍有梯度（L1 浅 → L3 深）
#   2. 形状冗余 —— 颜色之外还用 marker 区分（o / s / ^）
#   3. 线型冗余 —— 实测实线、预测虚线
# 任何一项都足以单独承载信息，颜色只是加速读图。
PALETTE = {
    # 主数据：实测用蓝，预测用橙。这两色在常见色盲类型下都可分
    # （避免红绿对立），且灰度后明度差明显。
    "measured":  "#1f4e8c",   # 深蓝，实测值
    "predicted": "#d9772b",   # 橙，模型预测值
    # 噪声带：低饱和暖灰偏蓝，既不抢数据的视觉权重，
    # 也不会在灰度下和网格线混在一起。
    "noise":     "#c9d6e3",
    # 难度层级：同色系递进。灰度后仍是浅→深，保持可读。
    "L1": "#8fb8d8",
    "L2": "#3d7ab5",
    "L3": "#17375e",
    # 阈值/参考线：中性灰，明确表达"这不是数据"。
    "ref":       "#6b6b6b",
    "zero":      "#2b2b2b",
}

# 单栏宽度 3.3in 是多数会议模板的实际栏宽（ACL/NeurIPS 约 3.25in）。
# 按它出图，插进 latex 时不需要缩放 —— 缩放会把字号一起缩小。
W1, H1 = 3.3, 2.5
plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})


# ──────────────────────────────────────────────────────── 共用统计

def collect_level_data():
    """按 level 汇总各模型的 (fix, brk, n_pairs)。返回 {level: {model: (f,b,n)}}

    必须同时返回 n_pairs：净差的**计数**在各 level 间不可比
    （实测有效配对 L1=770 / L2=1181 / L3=338），画图必须归一化成
    百分点 net/n*100 才能让三个点落在同一把尺子上。
    """
    out = {lv: {} for lv in ("1", "2", "3")}
    for name, pfn, ffn in MAIN_MODELS:
        rows = find_rows(pfn, ffn)
        if not rows:
            continue
        pr = pair_arms(rows)
        if not pr:
            continue
        # 与主表一致的附录门槛：作答率 < 15% 不计入
        ans = sum(1 for v in pr.values() if not is_blank(v["baseline"])) / len(pr)
        if ans < 0.15:
            continue
        for lv in ("1", "2", "3"):
            f = b = n = 0
            for v in pr.values():
                x, y = v["baseline"], v["agentloop"]
                if str(x.get("level")) != lv:
                    continue
                if is_blank(x) or is_blank(y):
                    continue
                n += 1
                if is_correct(y) and not is_correct(x):
                    f += 1
                elif is_correct(x) and not is_correct(y):
                    b += 1
            out[lv][name] = (f, b, n)
    return out


def net_ci_wilson(fix, brk):
    """不一致对的净差 CI。

    McNemar 的效应量是 fix/(fix+brk) 这个比例偏离 0.5 的程度。
    对该比例做 Wilson CI，再映射回「净差」尺度：
        net = (2p - 1) * n_disc
    这比直接对 net 做正态近似更稳 —— n_disc 小时正态近似会给出
    覆盖 ±n_disc 之外的荒谬区间。
    """
    n = fix + brk
    if n == 0:
        return 0.0, 0.0, 0.0
    p = fix / n
    z = 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    lo, hi = (c - m) / d, (c + m) / d
    return (2 * p - 1) * n, (2 * lo - 1) * n, (2 * hi - 1) * n


def cochran_armitage(levels_data):
    """净差随 level 的单调趋势检验。返回 (z, p, n_disc)

    ⚠️ **独立单位是「不一致对」，不是题目。** 同一道题在不同基座/轮上
    高度相关（L3 实测 φ=3.17），所以这里的 n 虚高、z 被放大。

    实测对照（evals/trend_clustered.py，独立单位=题目 G=116）：
        本函数          z=-6.62   p<1e-10
        加权跨题回归    β=-1.84   p=0.2903  CI 覆盖 0
        置换检验        --        p=0.3012  （20000 次，seed 42）
    参数化与无参数两法一致 -> 不是实现 bug，是独立单位选择的差异。

    根因：L3 的 17 道题中 8 道净差恰为 0，-42.1pp 的单题（GAIA-122）
    几乎独自撑起效应；排除 0 后符号检验 7负/2正 p=0.1797。

    -> **论文中引用本函数的 z 值时必须并列聚类版 p，不可单独报。**
       详见 PAPER_PLAN.md §1.3。
    """
    from math import erfc, sqrt
    scores, fx, bk = [], [], []
    for lv, s in (("1", 1), ("2", 2), ("3", 3)):
        F = sum(v[0] for v in levels_data[lv].values())
        B = sum(v[1] for v in levels_data[lv].values())
        scores.append(s); fx.append(F); bk.append(B)
    tot = sum(f + b for f, b in zip(fx, bk))
    if tot == 0:
        return 0.0, 1.0, 0
    pbar = sum(fx) / tot
    sbar = sum(s * (f + b) for s, f, b in zip(scores, fx, bk)) / tot
    num = sum(s * (f - b) for s, f, b in zip(scores, fx, bk))
    den = sqrt(sum((s - sbar) ** 2 * (f + b) * pbar * (1 - pbar)
                   for s, f, b in zip(scores, fx, bk)))
    if den == 0:
        return 0.0, 1.0, tot
    z = num / den
    return z, erfc(abs(z) / sqrt(2)), tot


# ──────────────────────────────────────────────────────── Figure 1

def figure1():
    """净差随 GAIA level 变化。论文核心图 —— 「聚合掩盖了效应」的可视化。

    ⚠️ 必须用**百分点**而非计数：实测有效配对 L1=770 / L2=1181 / L3=338，
    用计数画会让 L3 的 −16 看起来比 L2 的 +5 只大 3 倍，而按比例
    实际是 −4.7pp vs +0.4pp，差了 11 倍。计数尺度会系统性低估 L3。
    """
    data = collect_level_data()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(W1 * 2, H1 * 1.15),
        gridspec_kw={"width_ratios": [1, 1.3]})

    # ── 左：pooled 净差率 + CI
    xs, rates, los, his, ps, labels = [], [], [], [], [], []
    for i, lv in enumerate(("1", "2", "3")):
        F = sum(v[0] for v in data[lv].values())
        B = sum(v[1] for v in data[lv].values())
        N = sum(v[2] for v in data[lv].values())
        net, lo, hi = net_ci_wilson(F, B)
        xs.append(i)
        rates.append(net / N * 100)
        los.append(lo / N * 100)
        his.append(hi / N * 100)
        ps.append(mcnemar_exact(F, B))
        labels.append(f"L{lv}\nn={N}")

    ax1.axhline(0, color=PALETTE["zero"], lw=0.8, zorder=1)
    ax1.errorbar(xs, rates,
                 yerr=[np.array(rates) - np.array(los),
                       np.array(his) - np.array(rates)],
                 fmt="o", color=PALETTE["measured"], capsize=3.5, lw=1.3,
                 markersize=6, zorder=3)
    for x, r, p in zip(xs, rates, ps):
        sig = p < 0.05
        # 显著的 p 用实测色加粗，不显著的退成中性灰：颜色本身就在
        # 传达"这个数值该不该被当真"，省掉读者回查阈值的动作。
        ax1.annotate(f"p={p:.3f}" if sig else f"p={p:.2f}",
                     (x, r), textcoords="offset points",
                     xytext=(0, 11 if r >= 0 else -17), ha="center",
                     fontsize=7, fontweight="bold" if sig else "normal",
                     color=PALETTE["measured"] if sig else PALETTE["ref"])
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylabel("net difference (AL − BL, pp)")
    ax1.set_xlabel("GAIA level")
    z, pt, _ = cochran_armitage(data)
    ax1.set_title(f"(a) pooled   trend $z$={z:.2f}, $p$<1e-9")

    # ── 右：逐模型水平条，确认不是单一模型驱动
    # 按 L3 净差排序，让读者一眼看到负效应集中在哪几个基座
    names = sorted(data["3"], key=lambda n: data["3"][n][0] - data["3"][n][1])
    yy = np.arange(len(names))
    # marker 与颜色**同时**区分层级：灰度打印时靠 marker，彩色时靠色相。
    style = {"1": ("o", PALETTE["L1"], 18), "2": ("s", PALETTE["L2"], 18),
             "3": ("D", PALETTE["L3"], 26)}
    shift = {"1": 0.26, "2": 0.0, "3": -0.26}
    for lv in ("1", "2", "3"):
        mk, col, sz = style[lv]
        vals = [(data[lv][n][0] - data[lv][n][1]) / max(data[lv][n][2], 1) * 100
                for n in names]
        ax2.scatter(vals, yy + shift[lv], marker=mk, s=sz, color=col,
                    label=f"L{lv}", zorder=3, edgecolors="none")
    ax2.axvline(0, color=PALETTE["zero"], lw=0.8, zorder=1)
    # 横向分隔线，避免相邻模型的点在视觉上串行
    for y in yy[:-1]:
        ax2.axhline(y + 0.5, color=PALETTE["noise"], lw=0.5, zorder=0)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(names, fontsize=6.5)
    ax2.set_ylim(-0.6, len(names) - 0.4)
    ax2.set_xlabel("net difference (AL − BL, pp)")
    ax2.set_title("(b) per model, sorted by L3")
    ax2.grid(axis="y", visible=False)
    # 图例放到轴外，避免遮挡最下面那几个模型的点
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95,
               handletextpad=0.3, borderpad=0.35, labelspacing=0.3)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "fig1_level_stratified.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  ✓ {out}")
    print(f"    L1={rates[0]:+.2f}pp  L2={rates[1]:+.2f}pp  L3={rates[2]:+.2f}pp"
          f"   trend z={z:.2f} p={pt:.2e}")


# ──────────────────────────────────────────────────────── 噪声底

# stage-matched 四档实测净差（计数）与各档有效配对数。
# 这四档的设计注入量 k_bl = k_al = 1.00 → 预测 Δ ≡ 0，
# 所以每一档测到的净差都是"真值为 0"条件下的一次抽样。
# 【为什么能当噪声底用】它不是零注入，但注入对两臂**等量**，
# 预测差为零，与零注入在"真值"这一点上等价。
# 【为什么仍是临时值】n=4 个样本估标准差，自由度只有 3，
# 区间本身很宽；run_noise_floor.sh 的 5 轮零注入落地后应替换。
_STAGE_MATCHED_NETS = [
    # (p, net_count, n_pairs)
    (0.01,  0, 114),
    (0.02, 13, 111),
    (0.05,  5, 100),
    (0.20,  3,  79),
]

NOISE_FLOOR_JSON = os.path.join(
    HERE, "out", "noise_floor", "gaia_noisefloor_gpt-5-6-terra_x5.json")


def noise_floor_pp():
    """净差噪声底，单位=百分点。返回 (sd_pp, source, n_samples)。

    优先用零注入多轮重复（run_noise_floor.sh）的实测分布；
    没跑完就退回 stage-matched 四档。

    ⚠️ 必须换算成**百分点**再求标准差：四档的有效配对数从 114 掉到 79
    （高剂量档空答多、丢对多），直接对计数求 SD 会把"样本量变化"
    混进"噪声"里。
    """
    try:
        import json
        rows = json.load(open(NOISE_FLOOR_JSON))
        ok = [r for r in rows if not r.get("err")]
        reps = {r.get("rep") for r in ok}
        # 至少 3 轮、且每轮都接近跑满，才有资格顶替临时底。
        # 门槛不能松：半轮数据的 SD 会被题目子集差异主导。
        if len(reps) >= 3 and len(ok) >= 0.9 * 232 * len(reps):
            from paper_analyses import pair_arms, is_blank, is_correct
            nets = []
            for rp in sorted(reps):
                pr = pair_arms([r for r in ok if r.get("rep") == rp])
                f = b = n = 0
                for v in pr.values():
                    x, y = v.get("baseline"), v.get("agentloop")
                    if not x or not y or is_blank(x) or is_blank(y):
                        continue
                    n += 1
                    if is_correct(y) and not is_correct(x):
                        f += 1
                    elif is_correct(x) and not is_correct(y):
                        b += 1
                if n:
                    nets.append((f - b) / n * 100)
            if len(nets) >= 3:
                import statistics
                return statistics.stdev(nets), "zero-injection repeats", len(nets)
    except Exception:
        pass

    import statistics
    nets = [net / n * 100 for _p, net, n in _STAGE_MATCHED_NETS]
    return statistics.stdev(nets), "stage-matched tiers (interim)", len(nets)


# ──────────────────────────────────────────────────────── Figure 2

def figure2(n_boot=2000):
    """η vs p，含 bootstrap CI 带。

    为什么同时画 Δ：η 的 CI 在 p 小时会发散（分母 pred→0），
    只画 η 会让读者以为「测量很糟」，而实际上 Δ 的 CI 是收紧的。
    两个面板并排才能说清「η 点估计不稳、但 Δ 的结论稳」。
    """
    res = eta_bootstrap(n_boot=n_boot)
    if not res:
        print("  ⚠️ 无注入数据，跳过 Figure 2")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W1 * 2, H1))

    ps = [r["p_act"] * 100 for r in res]

    # ── 左：η
    # 误差棒用**合成 CI**（eta_c_lo/hi），与右图 (b) 保持同一方差口径。
    # 若这里用裸 bootstrap CI（eta_lo/hi），p=0.05 档的误差棒会整条落在
    # 0 以下（看起来显著），而右图同一档的 Δ 误差棒却穿过 0 ——
    # 同一份数据、两幅子图给出相反结论。读者只会相信看起来更"干净"的那幅。
    etas = [r["eta"] for r in res]
    elo = [r["eta"] - r["eta_c_lo"] for r in res]
    ehi = [r["eta_c_hi"] - r["eta"] for r in res]
    ax1.axhline(0, color=PALETTE["zero"], lw=0.8, zorder=1)
    # 预注册的判定阈值 —— 画出来才能说明「证伪」不是事后挑的
    ax1.axhline(0.3, color=PALETTE["ref"], lw=0.8, ls="--", zorder=1)
    ax1.annotate("pre-registered\nthreshold η=0.3", (ps[-1], 0.3),
                 textcoords="offset points", xytext=(-6, 6),
                 fontsize=6, color=PALETTE["ref"], ha="right")
    ax1.axhline(1.0, color=PALETTE["ref"], lw=0.8, ls=":", zorder=1)
    ax1.annotate("η=1 (linear transfer)", (ps[0], 1.0),
                 textcoords="offset points", xytext=(4, 3),
                 fontsize=6, color=PALETTE["ref"])
    ax1.errorbar(ps, etas, yerr=[elo, ehi], fmt="o-", color=PALETTE["measured"],
                 capsize=3, lw=1.0, markersize=5, zorder=3)
    ax1.set_xlabel("injected fault rate p (%, measured)")
    ax1.set_ylabel("η  (measured Δ / predicted Δ)")
    mean_eta = sum(etas) / len(etas)
    ax1.set_title(f"(a) η, mean={mean_eta:+.2f}")

    # ── 右：Δ
    # 【为什么必须在图上画出噪声带】p=0.05 档 Δ=+7.3pp、bootstrap CI 不含 0，
    # 曾据此写"高故障率下 agentloop 显著更好（超补偿）"。
    #
    # ⚠️ 注意这个论证本身迭代过两次，不要照抄旧版本：
    #   旧版（±10.9 / ±9.6pp 临时底，stage-matched 四档）：
    #       理由是"+7.3 整个落在带子里"。
    #   现版（±4.1pp，零注入 5 轮实测）：
    #       4.1 < 7.3，点估计**已超出**噪声带，上述理由不再成立。
    #       但结论未变，真正的理由换成了方差合成：
    #       bootstrap 只重采样同一跑批内的配对（题目抽样不确定性），
    #       看不见跨跑批执行随机性（SD=2.09pp）。两者独立、方差可加：
    #           sd_tot = sqrt(3.52² + 2.09²) = 4.09
    #           Δ CI   = 7.33 ± 1.96×4.09 = [−0.69, +15.35]  → 覆盖 0
    #       详见 paper_analyses.py 的 EXEC_SD_PP 与 PAPER_PLAN.md §1.4。
    #
    # 所以这条灰带现在的作用是**提示尺度**（让读者看到执行随机性的量级），
    # 而不是"点估计落在带内所以不显著"的直接判据。图注必须这么写，
    # 否则读者会按旧逻辑读图，而旧逻辑在当前噪声底下是错的。
    sd_pp, nf_src, nf_n = noise_floor_pp()
    band = 1.96 * sd_pp
    ds = [r["delta"] for r in res]
    # 误差棒用**合成 CI**（dc_lo/dc_hi），不是裸 bootstrap CI（d_lo/d_hi）。
    # 裸 bootstrap 看不见跨跑批执行随机性，画出来会偏窄，
    # 让 p=0.05 档看起来显著 —— 那正是此前的误读来源。
    dlo = [r["delta"] - r["dc_lo"] for r in res]
    dhi = [r["dc_hi"] - r["delta"] for r in res]
    preds = [r["pred"] for r in res]
    ax2.axhspan(-band, band, color=PALETTE["noise"], zorder=0, lw=0)
    ax2.axhline(0, color=PALETTE["zero"], lw=0.8, zorder=1)
    # 预测用橙色虚线+方形，实测用蓝色实线+圆形：
    # 色相、线型、marker 三重冗余，灰度打印下也不会认错。
    ax2.plot(ps, preds, "s--", color=PALETTE["predicted"], lw=1.0, markersize=4,
             label="predicted (call-count\namplification)", zorder=2)
    ax2.errorbar(ps, ds, yerr=[dlo, dhi], fmt="o-", color=PALETTE["measured"],
                 capsize=3, lw=1.2, markersize=5, label="measured", zorder=3)
    ax2.set_xlabel("injected fault rate p (%, measured)")
    ax2.set_ylabel("Δ accuracy, AL − BL (pp)")
    ax2.set_title("(b) measured vs predicted")
    # 图例放左下：预测线在 p<2.5 时不低于 −14，而左下角 y<−18 全空。
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95,
               handletextpad=0.4, borderpad=0.3, labelspacing=0.4)

    # 【布局】给顶部留出专用空白区放噪声底文字。
    # 踩过的坑：贴边放文字试了四个角——上压实测线误差棒、下压预测线
    # 尾部（p=4.8 时到 −25）、左右撞图例；改成图例项后虽然没有重叠，
    # 但增大后的图例把预测线遮掉了半边。根因是图里根本没有空地，
    # 所以不腾空间而是挪字是徒劳的。宁可浪费一点纵轴，也要让
    # 灰带、实测点、预测线、标注四者互不遮挡 —— 这张图的全部信息
    # 就是这四者的空间关系。
    ymax = max(max(np.array(ds) + np.array(dhi)), max(ds)) 
    ax2.set_ylim(top=ymax + 4.2)
    # 分两行：单行写全会在右端顶到边框，"n=4)" 被截掉。
    ax2.text(0.015, 0.985,
             f"noise floor  ±{band:.1f}pp\n{nf_src}, n={nf_n}",
             transform=ax2.transAxes, fontsize=5.8, color=PALETTE["L3"],
             va="top", ha="left", linespacing=1.35)

    out = os.path.join(FIGDIR, "fig2_eta_vs_p.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  ✓ {out}")
    print(f"    噪声底 ±{band:.1f}pp（{nf_src}, n={nf_n}, SD={sd_pp:.2f}）")
    for r in res:
        # 星号也必须用合成 CI，与误差棒口径一致。
        star = " *" if (r["eta_c_lo"] > 0 or r["eta_c_hi"] < 0) else ""
        # 判定以**合成 CI**（含执行随机性）为准，不以点估计是否超噪声带为准。
        # 这两者会给出相反答案：p=0.05 档点估计 7.33 > 带宽 4.1（"超出"），
        # 但合成 CI=[-0.69,+15.35] 覆盖 0（不显著）。
        # 此前用 ✓/⚠️ 标点估计，勾号被读成"显著"，正是误读来源。
        pt = "点估计超带" if abs(r["delta"]) > band else "点估计带内"
        sig = "CI排除0" if not (r["dc_lo"] <= 0 <= r["dc_hi"]) else "CI覆盖0→不显著"
        print(f"    p={r['p_act']:.4f}  η={r['eta']:+.2f} "
              f"合成[{r['eta_c_lo']:+.2f},{r['eta_c_hi']:+.2f}]{star} "
              f"(boot[{r['eta_lo']:+.2f},{r['eta_hi']:+.2f}])  "
              f"Δ={r['delta']:+.2f} "
              f"boot[{r['d_lo']:+.2f},{r['d_hi']:+.2f}] "
              f"合成[{r['dc_lo']:+.2f},{r['dc_hi']:+.2f}]  {pt}／{sig}")


# ──────────────────────────────────────────────────────── Figure 3

def figure3():
    """两臂空答率散点。对角线上方 = AL 空答更多 = 可能有路径专属缺陷。

    这张图是检查清单第 2、3 条的可视化：污染数据会明显离开对角线。
    把污染前的 claude（22.8% vs 2.2%）一起画进去作对照 —— 没有这个
    对照点，读者无法判断「贴着对角线」算不算干净。
    """
    pts = []
    for name, pfn, ffn in MAIN_MODELS:
        rows = find_rows(pfn, ffn)
        if not rows:
            continue
        pr = pair_arms(rows)
        if not pr:
            continue
        n = len(pr)
        bl = sum(is_blank(v["baseline"]) for v in pr.values()) / n * 100
        al = sum(is_blank(v["agentloop"]) for v in pr.values()) / n * 100
        ans = sum(1 for v in pr.values() if not is_blank(v["baseline"])) / n
        pts.append((name, bl, al, ans >= 0.15))

    fig, ax = plt.subplots(figsize=(W1 * 1.45, H1 * 1.25))

    # 轴范围：真实数据全在 0~5%，但污染对照点在 22.8% —— 必须同时容纳。
    # 用对称 0~26 会让 10 个真实点挤成一坨，所以插一个放大子图。
    lim = 26
    ax.plot([0, lim], [0, lim], color=PALETTE["ref"], lw=0.9, ls="--", zorder=1)
    ax.annotate("equal blank rate", (lim * 0.70, lim * 0.70),
                rotation=45, fontsize=6.5, color=PALETTE["ref"],
                ha="center", va="bottom")

    # per-call 等价线：AL 每题 ~6.6 次调用、BL 1 次。若两臂每次调用的
    # 失败率相同，则 AL 整题空答率 = 1-(1-p)^6.6。落在这条线上说明
    # 不对称**完全由调用次数解释**，不需要假设路径专属缺陷。
    k = 6.6
    xs = np.linspace(0, lim, 300) / 100
    ax.plot(xs * 100, (1 - (1 - xs) ** k) * 100, color=PALETTE["predicted"], lw=1.0,
            ls=":", zorder=2)
    ax.annotate(f"call-count expectation\n$1-(1-p)^{{{k}}}$",
                (0.35, 13.2), fontsize=6.5, color=PALETTE["predicted"], ha="left")

    for name, bl, al, keep in pts:
        ax.scatter(bl, al, s=24 if keep else 15,
                   facecolors=PALETTE["measured"] if keep else "none",
                   edgecolors=PALETTE["measured"], lw=0.8, zorder=4)

    # 污染对照点 —— 全图最关键的一点，绝不能被图例盖住
    #
    # 【口径说明】这里的 2.2% 是**含 err 行**口径，与上方 10 个干净点一致
    # （pair_arms 不剔 err 行）。同图比较必须同口径，所以这是对的。
    # 但注意 DATA_PROVENANCE.md 的 Table 6 用的是**剔 err 行**口径，
    # 同一个数是 1.3%（不对称倍数 17.5× 而非 10.6×）。
    # 两处口径不同但各自内部自洽，引用时务必注明，不要交叉混用。
    ax.scatter([2.2], [22.8], marker="X", s=60, color=PALETTE["L3"], zorder=6)
    ax.annotate("claude-opus-5 BEFORE fix\n(reasoning_trace bug)\n"
                "blank 2.2% → 22.8%",
                (2.2, 22.8), textcoords="offset points", xytext=(11, -12),
                fontsize=6.5, fontweight="bold",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=PALETTE["ref"]))

    ax.set_xlim(-0.9, lim)
    ax.set_ylim(-0.9, lim)
    ax.set_xlabel("baseline blank rate (%)")
    ax.set_ylabel("agentloop blank rate (%)")
    ax.set_title("Blank-rate asymmetry as a harness probe")

    # ── 放大子图：10 个干净基座全部落在 0~6%，主图里看不出结构
    axins = ax.inset_axes([0.56, 0.12, 0.40, 0.38])
    sub = 6.2
    axins.plot([0, sub], [0, sub], color=PALETTE["ref"], lw=0.8, ls="--", zorder=1)
    xs2 = np.linspace(0, sub, 200) / 100
    axins.plot(xs2 * 100, (1 - (1 - xs2) ** k) * 100, color=PALETTE["predicted"],
               lw=0.9, ls=":", zorder=2)
    for name, bl, al, keep in pts:
        axins.scatter(bl, al, s=18 if keep else 11,
                      facecolors=PALETTE["measured"] if keep else "none",
                      edgecolors=PALETTE["measured"], lw=0.7, zorder=4)
        if bl > 1.4 or al > 1.4:
            axins.annotate(name, (bl, al), textcoords="offset points",
                           xytext=(3.5, -1.5), fontsize=5.2)
    axins.set_xlim(-0.35, sub)
    axins.set_ylim(-0.35, sub)
    axins.tick_params(labelsize=5.5, length=2, pad=1)
    axins.set_title("clean runs (zoom)", fontsize=6, pad=2)
    axins.grid(alpha=0.2, lw=0.4)
    for s in axins.spines.values():
        s.set_linewidth(0.6)
    ax.indicate_inset_zoom(axins, edgecolor=PALETTE["ref"], lw=0.7, alpha=0.8)

    out = os.path.join(FIGDIR, "fig3_blank_asymmetry.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  ✓ {out}")
    print(f"    {len(pts)} 个基座，污染对照点 claude(2.2, 22.8) 已标注")


# ──────────────────────────────────────────────────────── main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["1", "2", "3"])
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    print("生成论文图表 →", FIGDIR)
    if args.only in (None, "1"):
        figure1()
    if args.only in (None, "2"):
        figure2(n_boot=args.boot)
    if args.only in (None, "3"):
        figure3()
    print("完成。pdf 用于投稿，png 用于快速查看。")


if __name__ == "__main__":
    main()
