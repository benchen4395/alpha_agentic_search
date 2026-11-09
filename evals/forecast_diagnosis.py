#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prospective comparison of three diagnosis strategies on the stored series.

What this answers
=================
The paper shows that a diagnosis does not survive re-measurement. A reviewer's
natural reply is: then re-measure before you act, and the problem is solved. That
reply is a claim about *prediction*, and it is testable on the record we already
have, without new calls.

Three strategies are held fixed and each produces, for every reading after
the first, a probability that a trigger call at that reading returns an empty
body. Only information from strictly earlier readings enters each forecast.

  freeze -- the first reading only, never updated
  last   -- the most recent completed reading
  cumul  -- all completed readings pooled

All three use the same estimator (Laplace-smoothed binomial) so the comparison is
about which data are used, not about how the probability is formed. The loss is
the Brier score averaged over the target reading's calls, which for count data is
available in closed form: (b(1-p)^2 + (n-b)p^2) / n.

Two forecast objects, and they are not interchangeable
=====================================================
`pooled` forms one probability per reading from the six trigger cells and asks
whether the aggregate rate predicts the aggregate rate. `per-cell` forms a
separate probability for each trigger cell and averages the loss across the six
cells *within* a date, so a date contributes one number. The paper's claim is
about which configuration is affected, so per-cell is the object that matches it;
pooled answers a different question. Both are reported and they need not order
the strategies the same way.

Why eight forecast targets and not 48 or 144
===========================================
Six trigger cells over eight boundaries give 48 cell-boundary forecasts, and all
18 cells give 144. Neither is a count of independent observations: every cell at
one boundary forecasts the same date, and the date is the unit that varies. The
count that matters is eight, of which the first is degenerate because all three
strategies then rest on the same reading, leaving seven informative targets. The
larger figures are reported only to show how far a naive count inflates.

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


def per_cell_rows(per, periods):
    """One row per boundary. Each cell's loss is computed against its own history,
    then averaged across the cells present at that boundary, so the boundary
    contributes a single number and cells are never counted as independent."""
    trigger = sorted({k for p in periods for k in per.get(p, {}) if k[1] in H.TRIGGER})
    rows = []
    for t in range(1, len(periods)):
        acc = {"freeze": [], "last": [], "cumul": []}
        for cell in trigger:
            hist = [(per.get(p, {}).get(cell, [0, 0])[0], per.get(p, {}).get(cell, [0, 0])[1])
                    for p in periods[:t]]
            b, n = per.get(periods[t], {}).get(cell, [0, 0])
            if n == 0:
                continue
            acc["freeze"].append(brier(est(*hist[0]), b, n))
            acc["last"].append(brier(est(*hist[-1]), b, n))
            acc["cumul"].append(brier(est(sum(x for x, _ in hist), sum(y for _, y in hist)), b, n))
        if not acc["freeze"]:
            continue
        rows.append(dict(target=periods[t], cells=len(acc["freeze"]),
                         **{k: statistics.mean(v) for k, v in acc.items()}))
    return rows


def sign_power(n, p_true=0.70, alpha=0.05):
    """Exact two-sided sign-test power at n boundaries."""
    from scipy.stats import binom
    total = 0.0
    for x in range(n + 1):
        if binom.cdf(x, n, 0.5) <= alpha / 2 or binom.sf(x - 1, n, 0.5) <= alpha / 2:
            total += binom.pmf(x, n, p_true)
    return total


def boundaries_for_power(target=0.80, p_true=0.70, alpha=0.05, cap=500):
    for n in range(2, cap + 1):
        if sign_power(n, p_true, alpha) >= target:
            return n
    return None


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

    cell_rows = per_cell_rows(per, periods)
    cell_means = {k: statistics.mean(r[k] for r in cell_rows) for k in names}
    cell_tests = {}
    for a, b_ in (("last", "freeze"), ("cumul", "freeze"), ("cumul", "last")):
        cd = [r[a] - r[b_] for r in cell_rows]
        w, n, p = sign_test(cd)
        cell_tests[f"{a}_vs_{b_}"] = dict(mean_diff=statistics.mean(cd), wins=w, n=n,
                                          losses=n - w, ties=len(cd) - n, p=p)
    cd = [r["last"] - r["freeze"] for r in cell_rows]
    cell_worst = max(range(len(cd)), key=lambda i: cd[i])

    # counts a naive reading would use; reported only to show the inflation
    n_trigger_boundary = sum(r["cells"] for r in cell_rows)
    all_cell_boundary = 0
    for cid, var in sorted({k for p in periods for k in per.get(p, {})}):
        s = [(per.get(p, {}).get((cid, var), [0, 0])[0],
              per.get(p, {}).get((cid, var), [0, 0])[1]) for p in periods]
        all_cell_boundary += sum(1 for t in range(1, len(periods)) if s[t][1] > 0)

    power = {n: sign_power(n) for n in (6, 7, 37, 49)}

    if args.json:
        print(json.dumps(dict(
            pooled=dict(rows=rows, means=means, tests=tests),
            per_cell=dict(rows=cell_rows, means=cell_means, tests=cell_tests),
            power=power, boundaries_for_80=boundaries_for_power(),
            cell_boundary_counts=dict(trigger=n_trigger_boundary, all_cells=all_cell_boundary),
        ), indent=2))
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
    print("per-cell loss, one number per date (cells averaged within the date)")
    print(f"{'target':7s} {'cells':>5s} {'freeze':>8s} {'last':>8s} {'cumul':>8s}")
    for r in cell_rows:
        print(f"{r['target']:7s} {r['cells']:5d} {r['freeze']:8.4f} {r['last']:8.4f} "
              f"{r['cumul']:8.4f}")
    print()
    for k in names:
        print(f"mean Brier {k:7s} {cell_means[k]:.6f}")
    print()
    for k, v in cell_tests.items():
        print(f"{k:16s} mean diff {v['mean_diff']:+.4f}  "
              f"first-named better {v['wins']}/{v['n']} non-tied; "
              f"ties={v['ties']}  sign p = {v['p']:.3f}")
    print()
    print(f"largest single loss difference is at {cell_rows[cell_worst]['target']}: "
          f"{cd[cell_worst]:+.4f}, which is "
          f"{100 * cd[cell_worst] / sum(cd):.0f}% of the summed difference")
    print(f"mean difference excluding it: "
          f"{(sum(cd) - cd[cell_worst]) / (len(cd) - 1):+.4f}")

    print()
    print("power of the exact two-sided sign test at a 70% win rate")
    for n, pw in power.items():
        print(f"  n = {n:3d} boundaries  power = {pw:.3f}")
    print(f"boundaries needed for 80% power: {boundaries_for_power()}")
    print()
    print(f"cell-boundary forecasts: {n_trigger_boundary} on the six trigger cells, "
          f"{all_cell_boundary} on all eighteen")
    print(f"independent forecast targets: {len(rows)}, one per boundary between readings")
    print("cells at one boundary forecast the same date and are not independent evidence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
