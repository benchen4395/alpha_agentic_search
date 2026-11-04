#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剔除 E4 / E6 后的完整结论重算（论文改写用，所有数字由此产出）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

KEEP = [1, 2, 3, 5]
A = [1, 2, 3]           # 无节点变更的窗口
L = {1: "Oct 14", 2: "Oct 25", 3: "Oct 27", 4: "Oct 28", 5: "Oct 30", 6: "Oct 30"}


def ca(xs, ns):
    xs = np.asarray(xs, float)
    ns = np.asarray(ns, float)
    t = np.arange(len(xs), dtype=float)
    N = ns.sum()
    p = xs.sum() / N
    tb = (ns * t).sum() / N
    num = (ns * (t - tb) * (xs / ns - p)).sum()
    den = (p * (1 - p) * (ns * (t - tb) ** 2).sum()) ** 0.5
    z = num / den
    return float(z), float(2 * (1 - norm.cdf(abs(z))))


def sep(eps):
    tb = sum(EE.group(e, EE.NAMED)[0] for e in eps)
    tn = sum(EE.group(e, EE.NAMED)[1] for e in eps)
    cb = sum(EE.group(e, EE.CLEAN)[0] for e in eps)
    cn = sum(EE.group(e, EE.CLEAN)[1] for e in eps)
    p = fisher_exact([[tb, tn - tb], [cb, cn - cb]])[1]
    return tb, tn, cb, cn, p


print("### 1 表格（四期）")
for v in EE.ORDER:
    print("  %-16s" % v + " | ".join(
        "%.1f (%d/%d)" % (100 * EE.by_variant(e)[v][0] / EE.by_variant(e)[v][1],
                          *EE.by_variant(e)[v]) for e in KEEP))
print()
tb, tn, cb, cn, psep = sep(KEEP)
print("  触发组 %d/%d = %.2f%%" % (tb, tn, 100 * tb / tn))
print("  清洁组 %d/%d = %.2f%%" % (cb, cn, 100 * cb / cn))
print("  Fisher p = %.3g" % psep)

print()
print("### 2 趋势")
for lab, eps in (("四期 E1,E2,E3,E5", KEEP), ("仅无变更 A=E1,E2,E3", A)):
    xs = [EE.strong(e)[0] for e in eps]
    ns = [EE.strong(e)[1] for e in eps]
    z, p = ca(xs, ns)
    print("  %-22s %s  z=%.2f p=%.3g"
          % (lab, " ".join("%d/%d" % (a, b) for a, b in zip(xs, ns)), z, p))
    xs = [EE.group(e, EE.NAMED)[0] for e in eps]
    ns = [EE.group(e, EE.NAMED)[1] for e in eps]
    z, p = ca(xs, ns)
    print("  %-22s %s  z=%.2f p=%.3g  (触发组)"
          % ("", " ".join("%d/%d" % (a, b) for a, b in zip(xs, ns)), z, p))

print()
print("### 3 相邻对比（触发组）")
for a, b in ((1, 2), (2, 3), (3, 5), (1, 3), (1, 5)):
    x1, n1 = EE.group(a, EE.NAMED)
    x2, n2 = EE.group(b, EE.NAMED)
    print("  E%d→E%d: %d/%d (%.1f%%) -> %d/%d (%.1f%%)  %+.1f 点, p=%.4f"
          % (a, b, x1, n1, 100 * x1 / n1, x2, n2, 100 * x2 / n2,
             100 * x2 / n2 - 100 * x1 / n1,
             fisher_exact([[x2, n2 - x2], [x1, n1 - x1]])[1]))

print()
print("### 4 逐格方向")
cells = sorted(EE.cells(1))
for a, b in ((1, 2), (2, 3), (3, 5), (1, 3), (1, 5)):
    Aa, Bb = EE.cells(a), EE.cells(b)
    f = u = 0
    for c in cells:
        if c not in Aa or c not in Bb or not Aa[c][1] or not Bb[c][1]:
            continue
        ra = 100 * Aa[c][0] / Aa[c][1]
        rb = 100 * Bb[c][0] / Bb[c][1]
        if rb < ra - 1:
            f += 1
        elif rb > ra + 1:
            u += 1
    p = binomtest(f, f + u, 0.5, alternative="two-sided").pvalue if f + u else 1.0
    print("  E%d→E%d: %d 降 / %d 升，双侧 p=%.4f" % (a, b, f, u, p))

print()
print("### 5 无节点变更窗口内的逐格极差（不可归因于节点的移动）")
for c in cells:
    r = [(e, 100 * EE.cells(e)[c][0] / EE.cells(e)[c][1], EE.cells(e)[c][1])
         for e in A if EE.cells(e)[c][1]]
    rng = max(x[1] for x in r) - min(x[1] for x in r)
    if rng > 20:
        # 最大相邻跳变
        best = None
        for i in range(len(r) - 1):
            pv = fisher_exact([[EE.cells(r[i + 1][0])[c][0],
                                EE.cells(r[i + 1][0])[c][1] - EE.cells(r[i + 1][0])[c][0]],
                               [EE.cells(r[i][0])[c][0],
                                EE.cells(r[i][0])[c][1] - EE.cells(r[i][0])[c][0]]])[1]
            if best is None or pv < best[0]:
                best = (pv, r[i][0], r[i + 1][0])
        print("  %s %-8s 极差 %5.1f  %s | 最大跳变 E%d→E%d p=%.4f"
              % (c[0], c[1][:6], rng,
                 " ".join("E%d=%.0f(%d)" % (e, v, n) for e, v, n in r),
                 best[1], best[2], best[0]))

print()
print("### 6 四期恒定")
s = 0
for c in cells:
    r = [100 * EE.cells(e)[c][0] / EE.cells(e)[c][1] for e in KEEP if EE.cells(e)[c][1]]
    if max(r) - min(r) <= 1:
        s += 1
print("  18 格中恒定 %d 个" % s)
s2 = 0
for c in cells:
    r = [100 * EE.cells(e)[c][0] / EE.cells(e)[c][1] for e in A if EE.cells(e)[c][1]]
    if max(r) - min(r) <= 1:
        s2 += 1
print("  仅 A 内恒定 %d 个" % s2)

print()
print("### 7 强触发合并与区间")
b = sum(EE.strong(e)[0] for e in KEEP)
n = sum(EE.strong(e)[1] for e in KEEP)
lo, hi = proportion_confint(b, n, method="wilson")
print("  强触发(i) %d/%d = %.2f%% [%.4f, %.4f]" % (b, n, 100 * b / n, lo, hi))
bA = sum(EE.strong(e)[0] for e in A)
nA = sum(EE.strong(e)[1] for e in A)
lo, hi = proportion_confint(bA, nA, method="wilson")
print("  仅A       %d/%d = %.2f%% [%.4f, %.4f]" % (bA, nA, 100 * bA / nA, lo, hi))

print()
print("### 8 分离（仅 A）")
tb2, tn2, cb2, cn2, p2 = sep(A)
print("  触发 %d/%d = %.2f%% vs 清洁 %d/%d = %.2f%%, p = %.3g"
      % (tb2, tn2, 100 * tb2 / tn2, cb2, cn2, 100 * cb2 / cn2, p2))

print()
print("### 9 ⑥仅新标签 与 ⑤")
for v in ("⑤新标签+证据", "⑥仅新标签"):
    b1 = sum(EE.by_variant(e)[v][0] for e in KEEP)
    n1 = sum(EE.by_variant(e)[v][1] for e in KEEP)
    print("  %s: %d/%d = %.2f%%" % (v, b1, n1, 100 * b1 / n1))
