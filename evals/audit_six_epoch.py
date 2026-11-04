#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""六期数值审计（权威版）。

所有统计量都经 evals/epochs.py 读取，避免误用期外文件。

输出同时写入 evals/out/blank_diag/AUDIT_SIX.md，论文引用的数字必须能在此复现。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
OUT = BD / "AUDIT_SIX.md"
TEX = (Path(__file__).resolve().parent.parent / "paper" / "main.tex").read_text()
L = ["# 六期数值审计", ""]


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


fails = []


def need(label, value):
    ok = value in TEX
    L.append("- %s `%s` %s" % ("OK" if ok else "**MISSING**", value, label))
    if not ok:
        fails.append((label, value))


L += ["## 表格单元格", ""]
for v in EE.ORDER:
    for e in EE.ALL:
        b, n = EE.by_variant(e)[v]
        need("%s E%d" % (v, e), "%.1f (%d/%d)" % (100 * b / n, b, n))
for lab, names in (("trigger", EE.NAMED), ("clean", EE.CLEAN)):
    for e in EE.ALL:
        b, n = EE.group(e, names)
        need("%s E%d" % (lab, e), "%.1f (%d/%d)" % (100 * b / n, b, n))

L += ["", "## 组间对比", ""]
b5, n5 = EE.group(5, EE.NAMED)
b6, n6 = EE.group(6, EE.NAMED)
c6, m6 = EE.group(6, EE.CLEAN)
p56 = fisher_exact([[b6, n6 - b6], [b5, n5 - b5]])[1]
p_clean6 = fisher_exact([[b6, n6 - b6], [c6, m6 - c6]])[1]
L.append("- E5→E6 trigger %d/%d → %d/%d, Fisher p = %.4g" % (b5, n5, b6, n6, p56))
L.append("- E6 trigger %d/%d vs clean %d/%d, Fisher p = %.3g" % (b6, n6, c6, m6, p_clean6))

L += ["", "## 六期合并", ""]
pb = pn = ub = un = 0
for e in EE.ALL:
    b, n = EE.group(e, EE.NAMED)
    pb += b
    pn += n
    b2, n2 = EE.group(e, EE.CLEAN)
    ub += b2
    un += n2
p_pool = fisher_exact([[pb, pn - pb], [ub, un - ub]])[1]
lo, hi = proportion_confint(pb, pn, method="wilson")
lo2, hi2 = proportion_confint(ub, un, method="wilson")
L.append("- named %d/%d = %.2f%%, Wilson [%.4f, %.4f]" % (pb, pn, 100 * pb / pn, lo, hi))
L.append("- unnamed %d/%d = %.2f%%, Wilson [%.4f, %.4f]" % (ub, un, 100 * ub / un, lo2, hi2))
L.append("- Fisher p = %.3g" % p_pool)
need("六期 named 分子分母", "%d$ of $%d" % (pb, pn))
need("六期 unnamed 分子分母", "%d$ of $%d" % (ub, un))

L += ["", "## 趋势检验（强触发 i）", ""]
for lab, eps in (("1-5", [1, 2, 3, 4, 5]), ("1-6", list(EE.ALL)),
                 ("2-6", [2, 3, 4, 5, 6]), ("3-6", [3, 4, 5, 6])):
    xs = [EE.strong(e)[0] for e in eps]
    ns = [EE.strong(e)[1] for e in eps]
    z, p = ca(xs, ns)
    L.append("- epochs %s: z = %.2f, p = %.3g" % (lab, z, p))

L += ["", "## 逐格方向（阈值 1 个百分点）", ""]
cells = sorted(EE.cells(2))
for a, b_ in ((1, 5), (1, 6), (2, 5), (2, 6), (5, 6)):
    A = EE.cells(a)
    B = EE.cells(b_)
    f = u = 0
    for c in cells:
        if c not in A or c not in B or not A[c][1] or not B[c][1]:
            continue
        ra = 100 * A[c][0] / A[c][1]
        rb = 100 * B[c][0] / B[c][1]
        if rb < ra - 1:
            f += 1
        elif rb > ra + 1:
            u += 1
    p = binomtest(f, f + u, 0.5, alternative="greater").pvalue if f + u else 1.0
    L.append("- E%d→E%d: %d fall, %d rise, sign p = %.4f" % (a, b_, f, u, p))

L += ["", "## 结论", ""]
L.append("缺失（正文中找不到）%d 项。" % len(fails))
OUT.write_text("\n".join(L) + "\n")
print("\n".join(L[-40:]))
print("\n缺失 %d 项" % len(fails))
