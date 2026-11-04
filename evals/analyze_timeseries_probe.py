#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间分辨探针分析：分辨「状态驻留 / 短程相关 / i.i.d.」三种解释。

核心量是状态保持函数

    C(τ) = P(同一格两次采样结果相同 | 采样间隔落在 τ 的区间内)

的基准是边际率给出的独立预期

    C_iid = p² + (1-p)²

其中 p 为该格的空白率。三条曲线的关系直接对应三个假设：

  H_local   C(τ) 在 τ ≲ 1 分钟处显著高于 C_iid，之后迅速回落 → 短程相关；
  H_dwell   C(τ) 在 τ ≳ 5–10 分钟仍高于 C_iid，且游程时长与之相称 → 状态驻留；
  H_iid     C(τ) 从一开始就不高于 C_iid → 独立同分布。

同时报告游程时长（同状态连续采样的真实时间跨度）的直接估计，
以及「同一时刻不同格是否共翻转」的检验（全局状态 vs 逐格状态）。

用法
════
  python evals/analyze_timeseries_probe.py evals/out/blank_diag/ts_probe_20261103.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, chi2_contingency


def load(path):
    rows = [r for r in json.load(open(path)) if not r.get("error") and "blank" in r]
    cells = defaultdict(list)
    for r in rows:
        cells[(r["cid"], r["variant"])].append(r)
    for k in cells:
        cells[k].sort(key=lambda z: z.get("ts_start", z["ts"]))
    return rows, cells


def hold_curve(times, states, bins):
    """返回每个间隔区间内 (同次数, 总数, 该区间的中位 τ)。"""
    times = np.asarray(times, dtype=float)
    states = np.asarray(states, dtype=int)
    out = []
    for lo, hi in bins:
        same = tot = 0
        taus = []
        for i in range(len(times) - 1):
            for j in range(i + 1, len(times)):
                tau = times[j] - times[i]
                if lo <= tau < hi:
                    tot += 1
                    same += int(states[i] == states[j])
                    taus.append(tau)
        out.append((lo, hi, same, tot, float(np.median(taus)) if taus else np.nan))
    return out


BINS = [(0, 60), (60, 180), (180, 600), (600, 1800), (1800, 3600), (3600, 1e9)]
BIN_NAMES = ["<1min", "1-3min", "3-10min", "10-30min", "30-60min", ">60min"]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "evals/out/blank_diag/ts_probe_20261103.json"
    rows, cells = load(path)
    print("=" * 84)
    print("时间分辨探针 —— %d 条记录，%d 个格子" % (len(rows), len(cells)))
    print("=" * 84)

    # ── 1. 各格基本统计 ────────────────────────────────────────
    print("\n【1】各格采样概况")
    print("%-9s%-16s%6s%8s%7s%10s%10s" %
          ("cid", "variant", "n", "blank", "率", "首采(min)", "跨度(min)"))
    stats = {}
    t0 = min(r.get("ts_start", r["ts"]) for r in rows)
    for k in sorted(cells):
        rs = cells[k]
        st = [int(r["blank"]) for r in rs]
        times = [r.get("ts_start", r["ts"]) for r in rs]
        span = (max(times) - min(times)) / 60.0
        p = float(np.mean(st))
        stats[k] = dict(n=len(rs), states=st, times=times, p=p, span=span)
        print("%-9s%-16s%6d%8d%7.2f%10.1f%10.1f"
              % (k[0], k[1], len(rs), sum(st), p,
                 (min(times) - t0) / 60.0, span))

    # ── 2. 状态保持曲线 ────────────────────────────────────────
    print("\n【2】状态保持函数 C(τ) = P(两次采样同状态 | 间隔 τ)")
    print("    C_iid = p^2+(1-p)^2 为独立情形下的预期值；高于它说明存在正相关。\n")
    pooled = {i: [0, 0] for i in range(len(BINS))}
    per_cell_curves = {}
    for k in sorted(stats):
        s = stats[k]
        if len(s["states"]) < 8:
            print("  %-9s%-16s 样本不足，跳过" % (k[0], k[1]))
            continue
        cid = s["p"] ** 2 + (1 - s["p"]) ** 2
        curve = hold_curve(s["times"], s["states"], BINS)
        per_cell_curves[k] = (curve, cid, s["p"])
        print("  %-9s%-16s p=%.2f  C_iid=%.2f" % (k[0], k[1], s["p"], cid))
        for i, (lo, hi, same, tot, tau) in enumerate(curve):
            pooled[i][0] += same
            pooled[i][1] += tot
            if tot:
                print("     %-9s τ~%6.0fs  C=%.2f  (%d/%d)  %s"
                      % (BIN_NAMES[i], tau, same / tot, same, tot,
                         "↑" if same / tot > cid else "↓"))
        print()

    # ── 3. 汇总曲线与显著性 ────────────────────────────────────
    print("【3】汇总：各间隔区间的合并 C(τ) 与独立预期比较")
    allp = np.mean([stats[k]["p"] for k in stats])
    cid_all = allp ** 2 + (1 - allp) ** 2
    print("    合并空白率 p=%.3f → C_iid=%.3f" % (allp, cid_all))
    print("    %-10s%8s%8s%8s%10s" % ("区间", "C(τ)", "n对", "差", "p值"))
    for i in range(len(BINS)):
        same, tot = pooled[i]
        if tot < 10:
            continue
        c = same / tot
        lo, hi = BINS[i]
        taus = []
        for k in stats:
            for a in range(len(stats[k]["times"]) - 1):
                for b in range(a + 1, len(stats[k]["times"])):
                    tau = stats[k]["times"][b] - stats[k]["times"][a]
                    if lo <= tau < hi:
                        taus.append(tau)
        tau_med = float(np.median(taus)) if taus else float("nan")
        # 该区间内「同状态」比例 vs 独立预期的 binomial 检验
        from scipy.stats import binomtest
        pv = binomtest(same, tot, cid_all, alternative="greater").pvalue
        print("    %-10s%8.2f%8d%8.2f%10.2e   τ~%.0fs"
              % (BIN_NAMES[i], c, tot, c - cid_all, pv, tau_med))

    # ── 4. 游程时长 ────────────────────────────────────────────
    print("\n【4】游程时长（同状态连续采样的真实时间跨度）")
    print("    这是驻留时间的直接估计：若 H_dwell 成立，游程应长达数分钟以上；")
    print("    若 H_local 成立，游程时长会与采样间隔同量级而显得很短。\n")
    runs = []
    for k in sorted(stats):
        s = stats[k]
        if len(s["states"]) < 5:
            continue
        st, tm = s["states"], s["times"]
        i = 0
        cell_runs = []
        while i < len(st):
            j = i
            while j + 1 < len(st) and st[j + 1] == st[i]:
                j += 1
            dur = (tm[j] - tm[i]) / 60.0
            cell_runs.append((st[i], j - i + 1, dur))
            runs.append((k, st[i], j - i + 1, dur))
            i = j + 1
        print("  %-9s%-16s 游程: %s" % (
            k[0], k[1],
            " ".join("%d%s/%.0fmin" % (n, "空" if s0 else "答", d)
                     for s0, n, d in cell_runs)))
    if runs:
        durs = [r[3] for r in runs]
        print("\n    游程时长中位数 %.1f 分钟，均值 %.1f，最大 %.1f"
              % (np.median(durs), np.mean(durs), max(durs)))
        med_lag = np.median([np.median(np.diff(stats[k]["times"])) / 60.0
                             for k in stats if len(stats[k]["times"]) > 3])
        print("    各格采样间隔中位数约 %.1f 分钟" % med_lag)

    # ── 5. 同期是否共翻转（全局 vs 逐格状态）──────────────────
    print("\n【5】不同格子的状态是否在同一时间窗内一起翻转")
    print("    若一起翻转 → 全局状态（与端点/路由相关）；若各自独立 → 逐格状态。\n")
    for q in ["GAIA-008", "GAIA-095", "GAIA-096"]:
        a = stats.get((q, "①旧标签+证据"))
        b = stats.get((q, "③仅旧标签"))
        if not a or not b or len(a["states"]) < 5 or len(b["states"]) < 5:
            continue
        # 在较密的那一格的每个采样时刻，找另一格最近的样本，比较状态
        fine, coarse = (a, b) if len(a["times"]) >= len(b["times"]) else (b, a)
        agree = tot = 0
        for t, s in zip(fine["times"], fine["states"]):
            j = int(np.argmin([abs(t - x) for x in coarse["times"]]))
            if abs(t - coarse["times"][j]) < 600:      # 10 分钟内才算同一时刻
                tot += 1
                agree += int(s == coarse["states"][j])
        if tot:
            pa, pb = fine["p"], coarse["p"]
            exp = pa * pb + (1 - pa) * (1 - pb)
            print("  %-9s (i)vs(iii) 同期一致 %d/%d=%.2f，独立预期 %.2f，差 %+.2f"
                  % (q, agree, tot, agree / tot, exp, agree / tot - exp))

    print("\n" + "=" * 84)
    print("判读：")
    print("  τ<1min 显著高于 C_iid，但 τ>10min 已回落至 C_iid  → 短程相关 (H_local)")
    print("  τ>10min 仍显著高于 C_iid                          → 状态驻留 (H_dwell)")
    print("  各区间普遍不高于 C_iid                             → i.i.d. (H_iid)")
    print("  同一题两变体在同一时刻高度一致                     → 全局状态而非逐格状态")
    print("=" * 84)


if __name__ == "__main__":
    main()
