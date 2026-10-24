#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""空答不对称的跨基座普遍性检验 —— 决定主线能否挂 Table 6 的前提。

为什么需要这个脚本
------------------
2026-10-24 的定位决策把论文主线从「L3 负效应」改挂到
「harness 缺陷会系统性伪造 agent 无用的结论」。但当时的证据
**只有 claude-opus-5 一个基座**（缺陷 4，空答率 1.3% vs 22.8%，17.5×）。

主线挂在单基座单缺陷上，审稿人一句「这是不是 claude 独有的 quirk」
就能动摇全文。本脚本回答：**该不对称是否跨基座普遍存在。**

关键设计：独立单位 = 题目
-------------------------
L3 与难度趋势都是在把「题目×基座×轮」当独立观测时显著，
改用题目聚类后双双塌掉（p=0.1071 / 0.2903）。所以这里**从一开始
就用题目聚类**，不留同样的隐患：
  * 每题算一个两臂空答率差 (AL - BL)
  * 跨题做 t(G-1)
  * 另附题内配对置换检验（无分布假设）与题目维度 LOO

φ（过度分散）一并报告：L3 的 φ=3.17 说明效应集中在少数题上，
而缺陷 4 的 φ=0.81 说明是弥散的。这个对比是「为什么 Table 6 更强」
的核心依据，必须可复算。

⚠️ 实测结论（2026-10-24）：**只有 1/9 基座显著**
--------------------------------------------------
本脚本的产出**推翻了「Table 6 可以挂主线」这个推荐**。
9 个修复前基座中，7 个两臂空答率均为 0.0%（剔 err 后），
只有 claude-opus-5 出现 17.5× 不对称。

为什么 7 个基座是 0.0% —— 这不是 bug，剔 err 是对的：
  * kimi-k3 整文件有 23 条空答，但**全部落在 err 行**上，
    且两臂对称（AL 11 / BL 12）-> 跑批故障，与 harness 无关
  * deepseek-v4.1-flash 的 3 条空答同样全是 err 行，且全在 baseline
  * claude-opus-5 的 56 条空答**非 err**，且**单向**（AL 53 / BL 3）
    -> 确定性 harness 缺陷
两类机制必须分开：err 行是基础设施噪声（会被重跑），
非 err 的单向空答才是 harness 缺陷的签名。

-> 结论：缺陷 4 是 **claude-opus-5 特有的模型×harness 交互**，
   不是跨基座普遍规律。主线不能表述为「harness 缺陷普遍伪造零结果」，
   只能表述为「**存在性**证明 + 该配置下的因果链」。详见 PAPER_PLAN §1.4。

用法
----
  python evals/verify_blank_asymmetry.py
"""
from __future__ import annotations

import collections
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_analyses import is_blank, load_rows  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# 修复前（含缺陷）的 11 个基座跑批。
# 注意 qwen3-5-4b 带 PREFIX-think-bug 后缀 = 缺陷 5（think 未关），
# 与其余基座的缺陷 4（XML 标签）机制不同，单列。
PRE_RUNS = [
    ("claude-opus-5",        "multimodel/gaia_claude-opus-5_x2.json"),
    ("deepseek-v4-pro",      "multimodel/gaia_deepseek-v4-pro_x2.json"),
    ("deepseek-v4.1-flash",  "multimodel/gaia_deepseek-v4-1-flash_x2.json"),
    ("glm-5.3",              "multimodel/gaia_glm-5-3_x2.json"),
    ("gpt-5.6-terra",        "multimodel/gaia_gpt-5-6-terra_x2.json"),
    ("kimi-k3",              "multimodel/gaia_kimi-k3_x2.json"),
    ("qwen3.8-flash",        "multimodel/gaia_qwen3-8-flash_x2.json"),
    ("qwen3:1.7b",           "multimodel/gaia_local-qwen3-1-7b_x2.json"),
    ("qwen3.5:4b [缺陷5]",   "multimodel/gaia_local-qwen3-5-4b_x2.PREFIX-think-bug.json"),
]

POST_RUNS = [
    ("claude-opus-5", ["multimodel_fixed/gaia_claude-opus-5_x2.json",
                       "multimodel_fixed/gaia_claude-opus-5_baseline_x2.json"]),
    ("qwen3.5:4b",    ["multimodel_fixed/gaia_local-qwen3-5-4b_x2.json"]),
    ("qwen3:4b",      ["multimodel_fixed/gaia_local-qwen3-4b_x2.json"]),
    ("qwen3:4b-inst", ["multimodel_fixed/gaia_local-qwen3-4b-instruct-2507-q8_0_x2.json"]),
]


def _t_two_sided(t, df):
    try:
        from scipy import stats as _st
        return 2 * _st.t.sf(abs(t), df), _st.t.ppf(0.975, df)
    except Exception:
        return math.erfc(abs(t) / math.sqrt(2)), 1.96


def per_question(paths):
    """按题目聚合两臂的空答序列。返回 {cid: {"bl":[0/1...], "al":[...]}}"""
    q = collections.defaultdict(lambda: {"bl": [], "al": []})
    for p in paths:
        fp = os.path.join(OUT, p)
        if not os.path.exists(fp):
            continue
        for r in load_rows(fp):
            if r.get("err"):          # 跑批异常行会被重跑，不计入模型行为
                continue
            arm = r.get("arm")
            if arm not in ("baseline", "agentloop"):
                continue
            key = "bl" if arm == "baseline" else "al"
            q[r.get("cid")][key].append(1 if is_blank(r) else 0)
    return {k: v for k, v in q.items() if v["bl"] and v["al"]}


def stats_of(q):
    """题目聚类统计。返回 None 表示样本不足。"""
    if len(q) < 2:
        return None
    ds = [(statistics.fmean(v["al"]) - statistics.fmean(v["bl"])) * 100
          for v in q.values()]
    G = len(ds)
    mean = statistics.fmean(ds)
    sd = statistics.stdev(ds)
    se = sd / math.sqrt(G)
    t = mean / se if se else float("inf")
    p, crit = _t_two_sided(t, G - 1) if se else (0.0, 1.96)
    # 观测级比值（旧口径，仅供对照）
    bl_n = sum(len(v["bl"]) for v in q.values())
    al_n = sum(len(v["al"]) for v in q.values())
    bl_k = sum(sum(v["bl"]) for v in q.values())
    al_k = sum(sum(v["al"]) for v in q.values())
    br = bl_k / bl_n * 100 if bl_n else 0.0
    ar = al_k / al_n * 100 if al_n else 0.0
    ratio = (ar / br) if br else (float("inf") if ar else float("nan"))
    # 集中度：AL 空答落在多少道题上 + 过度分散
    alq = [sum(v["al"]) for v in q.values()]
    nz = sum(1 for x in alq if x > 0)
    mn = statistics.fmean(alq)
    phi = statistics.pvariance(alq) / mn if mn else float("nan")
    return dict(G=G, mean=mean, sd=sd, se=se, t=t, p=p,
                lo=mean - crit * se, hi=mean + crit * se,
                bl_rate=br, al_rate=ar, ratio=ratio,
                al_total=sum(alq), nz=nz, phi=phi)


def perm_test(q, n_iter=20000, seed=42):
    """题内配对置换：随机交换每题的臂标签。无分布假设，最严格。"""
    items = [(statistics.fmean(v["al"]) - statistics.fmean(v["bl"]))
             for v in q.values()]
    if not items:
        return float("nan")
    obs = abs(statistics.fmean(items))
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n_iter):
        s = sum(d if rng.random() < 0.5 else -d for d in items)
        if abs(s / len(items)) >= obs:
            cnt += 1
    return cnt / n_iter


def loo_worst(q):
    """题目维度 LOO：返回最脆弱情形的 p。"""
    ds = [(statistics.fmean(v["al"]) - statistics.fmean(v["bl"])) * 100
          for v in q.values()]
    G = len(ds)
    if G < 4:
        return float("nan")
    worst = 0.0
    for i in range(G):
        r = ds[:i] + ds[i + 1:]
        m = statistics.fmean(r)
        sd = statistics.stdev(r)
        se = sd / math.sqrt(len(r))
        p, _ = _t_two_sided(m / se, len(r) - 1) if se else (0.0, 0)
        worst = max(worst, p)
    return worst


def main():
    print("=" * 94)
    print("  空答不对称的跨基座普遍性   （独立单位 = 题目，非 题目×轮）")
    print("=" * 94)
    print("\n【A】修复前（含 harness 缺陷）")
    print(f"  {'基座':20s} {'G':>4s} {'BL%':>6s} {'AL%':>6s} {'比值':>7s} "
          f"{'每题差pp':>9s} {'聚类t p':>10s} {'φ':>5s} {'集中度':>9s}")
    print("  " + "-" * 88)

    pre = []
    for name, path in PRE_RUNS:
        q = per_question([path])
        s = stats_of(q)
        if not s:
            print(f"  {name:20s}  —— 无数据")
            continue
        pre.append((name, s, q))
        rt = "∞" if s["ratio"] == float("inf") else (
            "n/a" if s["ratio"] != s["ratio"] else f"{s['ratio']:.1f}×")
        print(f"  {name:20s} {s['G']:4d} {s['bl_rate']:5.1f}% "
              f"{s['al_rate']:5.1f}% {rt:>7s} {s['mean']:+8.2f} "
              f"{s['p']:10.3g} {s['phi']:5.2f} {s['nz']:3d}/{s['G']:<3d}")

    print("\n【B】修复后")
    print(f"  {'基座':20s} {'G':>4s} {'BL%':>6s} {'AL%':>6s} {'比值':>7s} "
          f"{'每题差pp':>9s} {'聚类t p':>10s}")
    print("  " + "-" * 74)
    for name, paths in POST_RUNS:
        q = per_question(paths)
        s = stats_of(q)
        if not s:
            print(f"  {name:20s}  —— 无数据")
            continue
        rt = "∞" if s["ratio"] == float("inf") else (
            "n/a" if s["ratio"] != s["ratio"] else f"{s['ratio']:.1f}×")
        print(f"  {name:20s} {s['G']:4d} {s['bl_rate']:5.1f}% "
              f"{s['al_rate']:5.1f}% {rt:>7s} {s['mean']:+8.2f} "
              f"{s['p']:10.3g}")

    # ---- 跨基座汇总：这才是主线能否成立的判据 ----
    print("\n" + "=" * 94)
    print("  跨基座汇总 —— 主线判据")
    print("=" * 94)
    sig = [(n, s) for n, s, _ in pre if s["p"] < 0.05 and s["mean"] > 0]
    pos = [(n, s) for n, s, _ in pre if s["mean"] > 0]
    print(f"  修复前基座数: {len(pre)}")
    print(f"  每题空答率差 > 0（AL 更易空答）: {len(pos)}/{len(pre)}")
    print(f"  且题目聚类 t p<0.05: {len(sig)}/{len(pre)}")
    if sig:
        print(f"\n  {'基座':20s} {'每题差pp':>9s} {'95%CI':>20s} {'置换p':>9s} {'LOO最差p':>10s}")
        print("  " + "-" * 74)
        for n, s in sorted(sig, key=lambda x: -x[1]["mean"]):
            q = dict(next(qq for nn, _, qq in pre if nn == n))
            pp = perm_test(q)
            lw = loo_worst(q)
            print(f"  {n:20s} {s['mean']:+8.2f} "
                  f"[{s['lo']:+7.2f},{s['hi']:+7.2f}] {pp:9.5f} {lw:10.3g}")

    print("\n  判定：")
    if len(sig) >= 3:
        print(f"    ✅ {len(sig)} 个独立基座上均显著 -> 不是单模型 quirk，")
        print("       主线可挂「harness 缺陷系统性伪造零结果」。")
    elif len(sig) == 1:
        print(f"    ⚠️ 仅 {len(sig)}/{len(pre)} 个基座显著 -> 这是**单基座现象**。")
        print("       主线**不能**表述为「harness 缺陷普遍伪造零结果」。")
        print()
        print("       但注意：其余基座并非「检验未通过」，而是**根本没有该缺陷的")
        print("       触发条件** —— 剔 err 后两臂空答率均为 0.0%。")
        print("       所以这不是『效应不显著』，而是『效应不适用』。")
        print("       两者在论文中的写法完全不同：前者需降格措辞，")
        print("       后者应改为**存在性主张**（existence proof）：")
        print("         『单个 XML 标签足以在某配置上造出 17.5× 空答不对称，")
        print("          从而伪造出 agent 无用的结论』")
        print("       —— 存在性主张不需要跨基座普遍性，一个反例即成立，")
        print("          且与 2605.21404 的审计结论（8 篇 agent 基准 0 篇")
        print("          完整披露 harness）直接咬合。")
    else:
        print(f"    ⚠️ {len(sig)} 个基座显著，需进一步核查。")

    # err 行 vs 非 err 的机制区分 —— 防止把跑批故障误读成 harness 缺陷
    print("\n  ── 机制区分：err 行空答 vs 非 err 单向空答 ──")
    print(f"  {'基座':20s} {'空答总数':>8s} {'err行':>6s} {'非err':>6s} "
          f"{'非err是否单向':>14s}")
    print("  " + "-" * 62)
    for name, path in PRE_RUNS:
        fp = os.path.join(OUT, path)
        if not os.path.exists(fp):
            continue
        rs = load_rows(fp)
        bl_all = [r for r in rs if is_blank(r)]
        if not bl_all:
            continue
        ne = [r for r in bl_all if not r.get("err")]
        a = sum(1 for r in ne if r.get("arm") == "agentloop")
        b = sum(1 for r in ne if r.get("arm") == "baseline")
        verdict = "—" if not ne else (
            f"是 AL{a}/BL{b}" if (a == 0 or b == 0 or max(a, b) / max(min(a, b), 1) >= 5)
            else f"否 AL{a}/BL{b}")
        print(f"  {name:20s} {len(bl_all):8d} {len(bl_all) - len(ne):6d} "
              f"{len(ne):6d} {verdict:>14s}")
    print("  -> err 行空答 = 基础设施噪声（会被重跑，通常两臂对称）")
    print("     非 err 单向空答 = harness 缺陷签名（确定性、单臂）")
    print("     把前者当后者会严重高估 harness 缺陷的普遍性。")
    print("\n  对照：L3 负效应 G=17 p=0.1071 φ=3.17（效应集中在 2 道题）")
    print("        难度趋势 加权回归 p=0.2903，置换 p=0.3012")
    print("  φ<1 表示弥散（半数题目都受影响），φ>1.5 表示集中在少数题。")


if __name__ == "__main__":
    main()
