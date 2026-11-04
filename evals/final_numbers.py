#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""节点配置视角的最终结论（论文改写依据）。

时间线（用户方提供）
  10-14  E1   config A
  10-25  E2   config A
  10-27  E3   config A
  10-28  ——  节点变更（当日读数 E4 剔除）
  10-30 02:06  E5   config B（在变更之后、12:00 之前）
  10-30 12:00–18:00  节点变更（窗口内读数 E6 剔除）

因此"同配置内"的证据只有 E1,E2,E3。
E5 相对 E3 的差异与 10-28 那次变更无法分离。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

ALL4 = [1, 2, 3, 5]
CFG_A = [1, 2, 3]
CFG_B = [5]
DROPPED = [4, 6]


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


def sepg(eps):
    tb = sum(EE.group(e, EE.NAMED)[0] for e in eps)
    tn = sum(EE.group(e, EE.NAMED)[1] for e in eps)
    cb = sum(EE.group(e, EE.CLEAN)[0] for e in eps)
    cn = sum(EE.group(e, EE.CLEAN)[1] for e in eps)
    return tb, tn, cb, cn, fisher_exact([[tb, tn - tb], [cb, cn - cb]])[1]


print("=" * 80)
print("A. 调用总数（四期）")
print("=" * 80)
tot = 0
for e in ALL4:
    n = sum(v[1] for v in EE.by_variant(e).values())
    tot += n
    print("  E%d: %d 次" % (e, n))
print("  合计 %d 次" % tot)
print()

print("=" * 80)
print("B. 触发组序列与趋势")
print("=" * 80)
for lab, eps in (("四期 E1,E2,E3,E5", ALL4), ("同配置 A=E1,E2,E3", CFG_A)):
    xs = [EE.group(e, EE.NAMED)[0] for e in eps]
    ns = [EE.group(e, EE.NAMED)[1] for e in eps]
    z, p = ca(xs, ns)
    print("  %-20s %s  z=%.2f p=%.3g"
          % (lab, " ".join("%d/%d" % (a, b) for a, b in zip(xs, ns)), z, p))
    xs = [EE.strong(e)[0] for e in eps]
    ns = [EE.strong(e)[1] for e in eps]
    z, p = ca(xs, ns)
    print("  %-20s %s  z=%.2f p=%.3g  [强触发 i]"
          % ("", " ".join("%d/%d" % (a, b) for a, b in zip(xs, ns)), z, p))
print()

print("=" * 80)
print("C. 每一次大幅移动是否与节点变更重合")
print("=" * 80)
rows = [(1, 2, "同配置"), (2, 3, "同配置"), (3, 5, "跨变更 10-28"),
        (5, 6, "跨变更 10-30 12:00")]
for a, b, kind in rows:
    x1, n1 = EE.group(a, EE.NAMED)
    x2, n2 = EE.group(b, EE.NAMED)
    d = 100 * x2 / n2 - 100 * x1 / n1
    p = fisher_exact([[x2, n2 - x2], [x1, n1 - x1]])[1]
    mark = "  <== 显著" if p < 0.05 else ""
    print("  E%d→E%d %-18s %.1f%% → %.1f%%  %+.1f 点  p=%.4f%s"
          % (a, b, kind, 100 * x1 / n1, 100 * x2 / n2, d, p, mark))
print()

print("=" * 80)
print("D. 分离度（最稳的结论）")
print("=" * 80)
for lab, eps in (("四期", ALL4), ("仅同配置 A", CFG_A)):
    tb, tn, cb, cn, p = sepg(eps)
    lo, hi = proportion_confint(tb, tn, method="wilson")
    lo2, hi2 = proportion_confint(cb, cn, method="wilson")
    print("  %-12s 触发 %d/%d=%.2f%% [%.3f,%.3f]  清洁 %d/%d=%.2f%% [%.4f,%.4f]  p=%.3g"
          % (lab, tb, tn, 100 * tb / tn, lo, hi, cb, cn, 100 * cb / cn, lo2, hi2, p))
print()

print("=" * 80)
print("E. 强触发合并")
print("=" * 80)
for lab, eps in (("四期", ALL4), ("仅 A", CFG_A)):
    b = sum(EE.strong(e)[0] for e in eps)
    n = sum(EE.strong(e)[1] for e in eps)
    lo, hi = proportion_confint(b, n, method="wilson")
    print("  %-8s %d/%d = %.2f%%  [%.4f, %.4f]" % (lab, b, n, 100 * b / n, lo, hi))
print()

print("=" * 80)
print("F. 逐格方向（四期）")
print("=" * 80)
cells = sorted(EE.cells(1))
for a, b in ((1, 2), (2, 3), (3, 5), (1, 3), (1, 5)):
    A, B = EE.cells(a), EE.cells(b)
    f = u = 0
    for c in cells:
        ra = 100 * A[c][0] / A[c][1]
        rb = 100 * B[c][0] / B[c][1]
        if rb < ra - 1:
            f += 1
        elif rb > ra + 1:
            u += 1
    p = binomtest(f, f + u, 0.5, alternative="two-sided").pvalue if f + u else 1.0
    print("  E%d→E%d: %d 降 / %d 升  p=%.4f" % (a, b, f, u, p))
print()

print("=" * 80)
print("G. 恒定格数")
print("=" * 80)
for lab, eps in (("四期", ALL4), ("仅 A", CFG_A)):
    s = 0
    for c in cells:
        r = [100 * EE.cells(e)[c][0] / EE.cells(e)[c][1] for e in eps if EE.cells(e)[c][1]]
        if max(r) - min(r) <= 1:
            s += 1
    print("  %s: %d/18" % (lab, s))
print()

print("=" * 80)
print("H. 三题触发组（四期）")
print("=" * 80)
for cid in ("GAIA-008", "GAIA-095", "GAIA-096"):
    row = "  %s:" % cid
    for e in ALL4:
        b = sum(EE.cells(e)[(cid, v)][0] for v in EE.NAMED)
        n = sum(EE.cells(e)[(cid, v)][1] for v in EE.NAMED)
        row += "  E%d %d/%d" % (e, b, n)
    print(row)
print()

print("=" * 80)
print("I. 五/六变体合并（四期）")
print("=" * 80)
for v in EE.ORDER:
    b = sum(EE.by_variant(e)[v][0] for e in ALL4)
    n = sum(EE.by_variant(e)[v][1] for e in ALL4)
    print("  %-16s %d/%d = %.2f%%" % (v, b, n, 100 * b / n))
print()
print("  named 合并: %d/%d = %.2f%%"
      % (sum(EE.group(e, EE.NAMED)[0] for e in ALL4),
         sum(EE.group(e, EE.NAMED)[1] for e in ALL4),
         100 * sum(EE.group(e, EE.NAMED)[0] for e in ALL4)
         / sum(EE.group(e, EE.NAMED)[1] for e in ALL4)))
print("  unnamed 合并: %d/%d = %.2f%%"
      % (sum(EE.group(e, EE.CLEAN)[0] for e in ALL4),
         sum(EE.group(e, EE.CLEAN)[1] for e in ALL4),
         100 * sum(EE.group(e, EE.CLEAN)[0] for e in ALL4)
         / sum(EE.group(e, EE.CLEAN)[1] for e in ALL4)))
