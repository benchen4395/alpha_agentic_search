#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sensitivity of the series' headline numbers to the reading-exclusion rule.

The retained series excludes three collected readings: Oct 30 (02:06) and
Oct 30 (16:36), taken 4.1 and 18.6 hours after the Oct 29 20:00-22:00 node
change closed, and Nov 1, whose collection was interrupted and left two partial
measurements. The boundary between the excluded Oct 30 readings and the retained
Oct 31 reading (26.5 hours after the window) was fixed after the rates were seen.

This script recomputes the per-cell homogeneity test and the pooled group rates
under several admissible rules so that a reader can see how much of the result
the rule carries:

  A  all twelve collected readings
  B  the retained nine (the paper's rule)
  C  B plus both Oct 30 readings (no exclusion for the node change)
  D  B plus Nov 1 (the interrupted reading admitted as one reading)
  E  B minus Oct 31 (also drop the retained reading nearest the change)
  F  B minus Oct 28 (also drop the retained reading nearest before the change)

For every rule it reports, per cell, Cochran's heterogeneity Q on m-1 df with the
asymptotic p-value and an exact conditional p-value (multivariate-hypergeometric
draws with the cell's total blank count held fixed), and how many trigger and
control cells clear the 18-cell Bonferroni bound under each reference.

Usage: python evals/exclusion_sensitivity.py [--draws N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evals.numbers_series import CIDS, ORDER, TRIGGER, load  # noqa: E402

BASE = [
    ("Oct14", ["diag_report.json"], True),
    ("Oct25", ["tag_cross_model.json", "tag_gaia095_backfill.json"], False),
    ("Oct27", ["epoch_20261027_reps10.json"], False),
    ("Oct28", ["_void_node_change/epoch_20261028_reps10.json"], False),
    ("Oct31", ["epoch_20261031_reps10.json"], False),
    ("Nov2", ["epoch_20261102_reps10.json"], False),
    ("Nov3", ["epoch_20261103_reps10.json"], False),
    ("Nov4", ["epoch_20261104_reps10.json"], False),
    ("Nov8", ["epoch_20261108_reps10.json"], False),
]
OCT30A = ("Oct30a", ["_void_node_change/epoch_20261030_reps10.json"], False)
OCT30B = ("Oct30b", ["_void_node_change/epoch_20261030b_reps10.json"], False)
# Nov 1: the 180-call collection, split by a 4.3-hour gap into 120 calls
# (GAIA-008, GAIA-095, one GAIA-096 call) and 60 calls (the rest of GAIA-096).
# The 21-call stalled attempt earlier that day is not part of it.
NOV1 = ("Nov1", ["_void_superseded/epoch_20261101_reps10.split.json"], False)


def chron(rows):
    order = ["Oct14", "Oct25", "Oct27", "Oct28", "Oct30a", "Oct30b", "Oct31",
             "Nov1", "Nov2", "Nov3", "Nov4", "Nov8"]
    return sorted(rows, key=lambda r: order.index(r[0]))


RULES = {
    "A all collected": chron(BASE + [OCT30A, OCT30B, NOV1]),
    "B retained (paper)": BASE,
    "C +Oct30 x2": chron(BASE + [OCT30A, OCT30B]),
    "D +Nov1": chron(BASE + [NOV1]),
    "E -Oct31": [r for r in BASE if r[0] != "Oct31"],
    "F -Oct28": [r for r in BASE if r[0] != "Oct28"],
    "G -Oct28 -Oct31": [r for r in BASE if r[0] not in ("Oct28", "Oct31")],
}


def q_stat(k, n):
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    p = k.sum() / n.sum()
    if p in (0.0, 1.0):
        return 0.0
    return float(((k - n * p) ** 2 / (n * p * (1 - p))).sum())


def exact_p(k, n, draws, rng):
    q0 = q_stat(k, n)
    if q0 == 0.0:
        return 1.0
    total = int(sum(k))
    sims = rng.multivariate_hypergeometric(np.asarray(n, int), total, size=draws)
    nn = np.asarray(n, float)
    p = total / nn.sum()
    qs = ((sims - nn * p) ** 2 / (nn * p * (1 - p))).sum(axis=1)
    return float((qs >= q0 - 1e-9).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100000)
    args = ap.parse_args()
    bonf = 0.05 / 18
    cache = {}
    for name, rows in RULES.items():
        for lab, files, e1 in rows:
            if lab not in cache:
                cache[lab] = load(files, epoch1=e1)[0]
    print(f"Bonferroni threshold {bonf:.2e}; exact p from {args.draws} draws\n")
    for name, rows in RULES.items():
        rng = np.random.default_rng(20261109)
        labs = [r[0] for r in rows]
        tb = sum(cache[l][(c, v)][0] for l in labs for c in CIDS for v in TRIGGER)
        tn = sum(cache[l][(c, v)][1] for l in labs for c in CIDS for v in TRIGGER)
        cb = sum(cache[l][(c, v)][0] for l in labs for c in CIDS for v in ORDER if v not in TRIGGER)
        cn = sum(cache[l][(c, v)][1] for l in labs for c in CIDS for v in ORDER if v not in TRIGGER)
        t_as = t_ex = c_as = c_ex = c_nom = 0
        qmin_t = None
        worst_t = (None, 0.0)
        worst_c = (None, 1.0, 1.0)
        for c in CIDS:
            for v in ORDER:
                seq = [cache[l][(c, v)] for l in labs if cache[l][(c, v)][1] > 0]
                k = [s[0] for s in seq]
                n = [s[1] for s in seq]
                q = q_stat(k, n)
                pa = float(chi2.sf(q, len(seq) - 1)) if q > 0 else 1.0
                pe = exact_p(k, n, args.draws, rng)
                if v in TRIGGER:
                    t_as += pa < bonf
                    t_ex += pe < bonf
                    qmin_t = q if qmin_t is None else min(qmin_t, q)
                    if pe > worst_t[1]:
                        worst_t = (f"{c}{v[0]}", pe)
                else:
                    c_as += pa < bonf
                    c_ex += pe < bonf
                    c_nom += pe < 0.05
                    if pe < worst_c[2]:
                        worst_c = (f"{c}{v[0]}", pa, pe)
        print(f"{name:20s} m={len(labs):2d}  trigger {tb}/{tn}={100*tb/tn:5.1f}%  "
              f"control {cb}/{cn}={100*cb/cn:4.2f}%")
        print(f"{'':20s} trigger cells past Bonferroni: asym {t_as}/6, exact {t_ex}/6; "
              f"min trigger Q {qmin_t:.2f}; largest trigger exact p {worst_t[0]} {worst_t[1]:.3g}")
        print(f"{'':20s} control cells past Bonferroni: asym {c_as}/12, exact {c_ex}/12; "
              f"exact p<0.05: {c_nom}/12; smallest exact control p {worst_c[0]} "
              f"asym {worst_c[1]:.2g} exact {worst_c[2]:.3g}\n")

    # Leave-one-reading-out on the retained nine: which trigger cells lose
    # Bonferroni significance (exact reference) when a single reading is dropped.
    print("Leave-one-reading-out on the retained nine (exact reference):")
    labs9 = [r[0] for r in BASE]
    for drop in labs9:
        rng = np.random.default_rng(20261109)
        labs = [l for l in labs9 if l != drop]
        lost = []
        passed = 0
        for c in CIDS:
            for v in TRIGGER:
                seq = [cache[l][(c, v)] for l in labs if cache[l][(c, v)][1] > 0]
                pe = exact_p([s[0] for s in seq], [s[1] for s in seq], args.draws, rng)
                if pe < bonf:
                    passed += 1
                else:
                    lost.append(f"{c}{v[0]} p={pe:.3g}")
        print(f"  drop {drop:6s}: {passed}/6 trigger cells pass; lost: {', '.join(lost) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
