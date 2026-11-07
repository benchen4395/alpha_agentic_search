#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prospective comparison of three diagnosis strategies on the stored series.

What this answers
=================
The paper shows that a diagnosis does not survive re-measurement. A reviewer's
natural reply is: then re-measure before you act, and the problem is solved. That
reply is a claim about *prediction*, and it is testable on the record we already
have, without new calls.

Three strategies are fixed in advance and each produces, for every reading after
the first, a probability that a trigger call at that reading returns an empty
body. Only information from strictly earlier readings enters each forecast.

  freeze -- the first reading only, never updated
  last   -- the most recent completed reading
  cumul  -- all completed readings pooled

All three use the same estimator (Laplace-smoothed binomial) so the comparison is
about which data are used, not about how the probability is formed. The loss is
the Brier score averaged over the target reading's calls, which for count data is
available in closed form: (b(1-p)^2 + (n-b)p^2) / n.

Why there are seven forecast targets and not 126 independent observations
=========================================
A per-cell version of this analysis yields 18 cells x 7 boundaries = 126 paired
losses. Those are not independent: all 18 cells at one boundary forecast the same
future date, and the date is the unit that varies. The count that matters is the
number of distinct forecast targets, which is 7. The per-cell figure is reported
below only to show how far the naive count inflates.

Usage
=====
  python evals/forecast_diagnosis.py [--json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import analyze_homogeneity as H  # noqa: E402


def est(k, n):
    """Laplace-smoothed binomial rate. Identical for all three strategies."""
    return (k + 1.0) / (n + 2.0)


def brier(p, b, n):
    """Brier score averaged over the n calls of which b are empties."""
    return (b * (1.0 - p) ** 2 + (n - b) * p ** 2) / n


def pooled_series(per, periods):
    seq = []
    for p in periods:
        bl = n = 0
        for (cid, var), (b, k) in per.get(p, {}).items():
            if var in H.TRIGGER:
                bl += b
                n += k
        seq.append((bl, n))
    return seq


def forecasts(seq):
    """Return list of (target_index, p_freeze, p_last, p_cumul) for t >= 1."""
    out = []
    for t in range(1, len(seq)):
        hist = seq[:t]
        out.append((
            t,
            est(*hist[0]),
            est(*hist[-1]),
            est(sum(x for x, _ in hist), sum(y for _, y in hist)),
        ))
    return out


def sign_test(diffs):
    """Exact two-sided sign test. diffs < 0 means the first-named strategy wins."""
    from scipy.stats import binomtest
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    wins = sum(1 for d in nonzero if d < 0)
    n = len(nonzero)
    return wins, n, float(binomtest(wins, n, 0.5).pvalue) if n else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    per = H.load_periods()
    periods = [p[0] for p in H.PERIODS]
    seq = pooled_series(per, periods)
    fs = forecasts(seq)

    rows = []
    for t, pf, pl, pc in fs:
        b, n = seq[t]
        rows.append(dict(
            target=periods[t], blanks=b, calls=n, observed=b / n,
            p_freeze=pf, p_last=pl, p_cumul=pc,
            b_freeze=brier(pf, b, n), b_last=brier(pl, b, n), b_cumul=brier(pc, b, n),
        ))

    names = ("freeze", "last", "cumul")
    means = {k: statistics.mean(r["b_" + k] for r in rows) for k in names}
    tests = {}
    for a, b_ in (("last", "freeze"), ("cumul", "freeze"), ("cumul", "last")):
        d = [r["b_" + a] - r["b_" + b_] for r in rows]
        w, n, p = sign_test(d)
        tests[f"{a}_vs_{b_}"] = dict(mean_diff=statistics.mean(d), wins=w, n=n,
                                    losses=n-w, ties=len(d)-n, p=p)
    d = [r["b_last"] - r["b_freeze"] for r in rows]
    worst = max(range(len(d)), key=lambda i: d[i])

    # per-cell, to show the naive count
    cell_rows = []
    for cid, var in sorted({k for p in periods for k in per.get(p, {})}):
        s = [(per.get(p, {}).get((cid, var), [0, 0])[0],
              per.get(p, {}).get((cid, var), [0, 0])[1]) for p in periods]
        if sum(n for _, n in s) == 0:
            continue
        for t, pf, pl, pc in forecasts(s):
            b, n = s[t]
            if n == 0:
                continue
            cell_rows.append(dict(cell=(cid, var), target=periods[t],
                                  b_freeze=brier(pf, b, n),
                                  b_last=brier(pl, b, n),
                                  b_cumul=brier(pc, b, n)))

    if args.json:
        print(json.dumps(dict(rows=rows, means=means, tests=tests,
                              n_cell_forecasts=len(cell_rows)), indent=2))
        return 0

    print("pooled trigger rate, forecast one reading ahead")
    print(f"{'target':7s} {'obs':>6s} {'freeze':>8s} {'last':>7s} {'cumul':>7s} | "
          f"{'B_frz':>7s} {'B_lst':>7s} {'B_cml':>7s}")
    for r in rows:
        print(f"{r['target']:7s} {r['observed']:6.3f} {r['p_freeze']:8.3f} "
              f"{r['p_last']:7.3f} {r['p_cumul']:7.3f} | {r['b_freeze']:7.4f} "
              f"{r['b_last']:7.4f} {r['b_cumul']:7.4f}")

    print()
    for k in names:
        print(f"mean Brier {k:7s} {means[k]:.4f}")
    print()
    for k, v in tests.items():
        print(f"{k:16s} mean diff {v['mean_diff']:+.4f}  "
              f"first-named better {v['wins']}/{v['n']} non-tied; "
              f"ties={v['ties']}  sign p = {v['p']:.3f}")
    print()
    print(f"largest single loss difference is at {rows[worst]['target']}: "
          f"{d[worst]:+.4f} of a total {sum(d):+.4f}")
    print(f"mean difference excluding it: {(sum(d) - d[worst]) / (len(d) - 1):+.4f}")
    print()
    print(f"paired forecasts available: {len(rows)} (one per boundary between readings)")
    print(f"per-cell forecasts available: {len(cell_rows)} -- not independent, "
          f"all cells at a boundary forecast the same date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
