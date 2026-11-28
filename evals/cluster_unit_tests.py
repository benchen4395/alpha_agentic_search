#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cell-as-unit tests for the nine-reading series.

Why this script exists
----------------------
Every test in Section 6 conditions on a cell's total blank count and treats the
calls inside a reading as independent draws. Section 9 already concedes that the
conditional argument repairs the sparse-cell problem and not the clustering
problem, but the paper never showed what survives once the call is abandoned as
the unit. A reviewer asked exactly that: if the effective independent unit is the
cell (question x variant) rather than the call, how much of the significance is
left after Bonferroni?

This script answers it with two tests that never divide by a call count.

  1. Exact sign-flip permutation on one boundary. Each trigger cell contributes
     one number, the change in its blank rate between two adjacent readings. The
     null is that the sign of that change is symmetric. With six trigger cells the
     smallest attainable two-sided p is 2/2^6 = 0.031, so this test cannot clear
     a Bonferroni bound over eight boundaries no matter how large the movement
     is. That ceiling is the finding, not a defect of the data.

  2. Friedman test over the whole series. Cells are blocks, readings are
     treatments, and only the within-cell ranking of readings is used. No
     independence across calls is assumed anywhere. This is the conservative
     version of the claim "the same grid does not return the same rates twice".

The two answer different questions and that is the point: a single transition
cannot be certified at the cell level, while the nine-reading series as a whole
can.

Run:  python evals/cluster_unit_tests.py
"""
from __future__ import annotations

import itertools
import os
import sys

from scipy.stats import friedmanchisquare

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_audit_table import PERIODS, load_period  # noqa: E402

# Variants (1) and (3) are the two trigger conditions; the rest are controls.
TRIGGER_MARKS = "\u2460\u2462"


def rate(per, cell, label):
    d = per[label].get(cell)
    if not d or d["valid"] == 0:
        return None
    return d["blank"] / d["valid"]


def sign_flip(per, cells, labels, a, b):
    """Exact two-sided sign-flip permutation on the per-cell rate change."""
    diffs = []
    for c in cells:
        ra, rb = rate(per, c, a), rate(per, c, b)
        if ra is None or rb is None:
            continue
        diffs.append(rb - ra)
    n = len(diffs)
    obs = sum(diffs) / n
    hits = 0
    for signs in itertools.product((1, -1), repeat=n):
        s = sum(sg * d for sg, d in zip(signs, diffs)) / n
        if abs(s) >= abs(obs) - 1e-12:
            hits += 1
    return n, obs * 100, hits / 2 ** n, [round(d * 100, 1) for d in diffs]


def main() -> None:
    per = {lbl: load_period(files, mf) for lbl, files, mf in PERIODS}
    labels = [p[0] for p in PERIODS]
    cells = sorted({k for lbl in labels for k in per[lbl]})
    trig = [c for c in cells if c[1][0] in TRIGGER_MARKS]
    ctrl = [c for c in cells if c[1][0] not in TRIGGER_MARKS]
    print("trigger cells %d, control cells %d, readings %d"
          % (len(trig), len(ctrl), len(labels)))

    print("\n== 1. exact sign-flip over cells, per boundary ==")
    print("   floor for %d cells: 2/2^%d = %.3f"
          % (len(trig), len(trig), 2 / 2 ** len(trig)))
    worst = 1.0
    for a, b in zip(labels, labels[1:]):
        n, obs, p, ds = sign_flip(per, trig, labels, a, b)
        worst = min(worst, p)
        print("   trigger %s->%s  n=%d  mean %+6.1f pp  p=%.4f  cells %s"
              % (a, b, n, obs, p, ds))
    print("   smallest p over the eight boundaries: %.4f" % worst)
    print("   Bonferroni bound over 8 boundaries: %.5f -> cleared: %s"
          % (0.05 / 8, worst < 0.05 / 8))
    for a, b in (("R5", "R6"), ("R6", "R7")):
        n, obs, p, _ = sign_flip(per, ctrl, labels, a, b)
        print("   control %s->%s  n=%d  mean %+6.1f pp  p=%.4f" % (a, b, n, obs, p))

    print("\n== 2. Friedman over the series, cells as blocks ==")
    for name, group in (("trigger", trig), ("control", ctrl)):
        mat = [[rate(per, c, l) for c in group] for l in labels]
        stat, p = friedmanchisquare(*mat)
        print("   %-8s %d cells, %d readings: chi2=%.2f, df=%d, p=%.4g"
              % (name, len(group), len(labels), stat, len(labels) - 1, p))
    dense = labels[2:]
    for name, group in (("trigger", trig), ("control", ctrl)):
        mat = [[rate(per, c, l) for c in group] for l in dense]
        stat, p = friedmanchisquare(*mat)
        print("   %-8s readings 3-9 only: chi2=%.2f, df=%d, p=%.4g"
              % (name, stat, len(dense) - 1, p))


if __name__ == "__main__":
    main()
