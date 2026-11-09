#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact conditional calibration of the per-cell homogeneity test.

Why this exists
===============
`analyze_homogeneity.py` refers Cochran's Q to a chi-square distribution. That
reference is asymptotic in the per-reading denominators, and three cells in this
grid have readings with two to four calls. When a cell's total blank count is
small, the asymptotic tail is not merely imprecise, it is anticonservative: the
statistic is a variance-weighted sum, so a reading with a denominator of two
enters with the largest weight of any reading in the cell. That is how
GAIA-095 (ii) produces Q = 32.49, p = 3.3e-5, from a single blank.

What this computes
==================
A conditional exact test that fixes the total number of blanks observed in the
cell and asks how those blanks could have been distributed across readings under
the null that every call has the same blank probability. Under that null the
blanks are a simple random sample without replacement from the cell's pooled
calls, so the count in each reading is multivariate hypergeometric and the
distribution of any statistic is available by enumeration.

For each cell we report:
  Q          -- the observed Cochran statistic, unchanged
  p_asym     -- chi-square reference, as in the paper
  p_exact    -- Monte Carlo / exact conditional p for the same Q
  p_min      -- the smallest p the design can produce at this total
                (= P(all blanks land in the smallest-denominator readings))
The statistic and the raw counts are not modified; only the reference
distribution is. So no table in the paper has to be rewritten to adopt this.

Usage
=====
  python evals/exact_homogeneity.py [--draws N] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze_homogeneity as H  # noqa: E402


def cochran_from_counts(pairs):
    """Q for a list of (blank, n); returns (Q, pbar) or (nan, nan)."""
    pairs = [(b, n) for b, n in pairs if n > 0]
    if len(pairs) < 2:
        return float("nan"), float("nan")
    tot_b = sum(b for b, _ in pairs)
    tot_n = sum(n for _, n in pairs)
    pbar = tot_b / tot_n
    if pbar <= 0.0 or pbar >= 1.0:
        return 0.0, pbar
    q = 0.0
    for b, n in pairs:
        w = n / (pbar * (1.0 - pbar))
        q += w * (b / n - pbar) ** 2
    return q, pbar


def exact_p(dens, total_blank, observed_q, draws, rng):
    """Conditional p by Monte Carlo: redistribute `total_blank` blanks over the
    readings in proportion to their denominators, recompute Q, count exceedances.

    The null distribution of (b_1..b_m) given sum(b)=K and denominators n_i is
    multivariate hypergeometric. We sample it by drawing K positions without
    replacement from the pooled call list, which is exactly that distribution.
    """
    dens = [n for n in dens if n > 0]
    if total_blank == 0 or len(dens) < 2:
        return 1.0, 0.0
    pool = []
    for i, n in enumerate(dens):
        pool.extend([i] * n)
    hits = 0
    best = None
    for _ in range(draws):
        chosen = rng.sample(pool, total_blank)
        counts = [0] * len(dens)
        for i in chosen:
            counts[i] += 1
        q, _ = cochran_from_counts(list(zip(counts, dens)))
        if q >= observed_q - 1e-12:
            hits += 1
        if best is None or q > best:
            best = q
    return (hits + 1) / (draws + 1), best


def write_table(path, rows, bonf, draws=100000, n_periods=None):
    """Emit the LaTeX table. Same rows as the console output, no recomputation.

    标题里的计数（期数、触底格数、渐近参照下过线的对照格）全部从 rows 算，
    不再写死——第九期加入时写死的 "Five" / "eight" 已经失真。
    """
    circ = {"①": "\\textcircled{1}", "②": "\\textcircled{2}", "③": "\\textcircled{3}",
            "④": "\\textcircled{4}", "⑤": "\\textcircled{5}", "⑥": "\\textcircled{6}"}

    def sci(p):
        if p >= 0.99:
            return "$1$"
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"

    def ext(p, floor, mark=""):
        if p >= 0.99:
            return "$1$"
        if p <= floor * 1.001:
            body = f"<{floor_tex}"
        elif p >= 1e-3:
            body = f"{p:.3f}"
        else:
            body = sci(p)[1:-1]
        return "\\mbox{${%s}%s$}" % (body, mark)

    floor = 1.0 / (draws + 1)
    expo = len(str(draws)) - 1
    floor_tex = f"10^{{-{expo}}}"
    pct = f"$10^{{{expo}}}$"
    words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six",
             7: "Seven", 8: "eight", 9: "nine", 10: "ten"}
    n_floor = sum(1 for r in rows if r["p_exact"] <= floor * 1.001)
    # 触底格在 95% 上界处距 Bonferroni 的倍数
    ub = 3.0 / draws
    factor = bonf / ub
    asym_ctrl = [r for r in rows if not r["trigger"] and r["p_asym"] < bonf]
    exact_ctrl = [r for r in rows if not r["trigger"] and r["p_exact"] < bonf]

    def cellname(r):
        s = r["cid"] + "\\textcircled{" + str("①②③④⑤⑥".index(r["variant"][:1]) + 1) + "}"
        return s
    if len(asym_ctrl) == 0:
        ctrl_sent = "No control cell clears it under either reference."
    else:
        names = ", ".join(cellname(r) for r in asym_ctrl)
        lead = words.get(len(asym_ctrl), str(len(asym_ctrl)))
        verb = "clears" if len(asym_ctrl) == 1 else "clear"
        ctrl_sent = (f"{lead} control cell{'s' if len(asym_ctrl) > 1 else ''}, {names}, {verb} it "
                     "under the asymptotic reference and "
                     + ("none clear it under the exact one." if not exact_ctrl
                        else f"{len(exact_ctrl)} under the exact one."))
    per_txt = (words.get(n_periods, str(n_periods)) if n_periods else "retained")
    floor_word = words.get(n_floor, str(n_floor))
    floor_word = floor_word[:1].upper() + floor_word[1:]
    out = ["% GENERATED by evals/exact_homogeneity.py -- do not edit by hand.",
           "\\begin{table}[!htbp]", "\\centering", "\\scriptsize",
           "\\setlength{\\tabcolsep}{4pt}",
           "\\caption{Per-cell homogeneity under two reference distributions. The counts and $Q$ are "
           "identical in both columns; only the null distribution changes. Group is T for a trigger "
           f"cell and c for a control cell; blanks pools the cell's calls across the {per_txt} readings. "
           "$p_{\\text{asym}}$ is the $\\chi^2$ reference on $m-1$ degrees of freedom used throughout "
           "the text. $p_{\\text{exact}}$ holds the total blank count of the cell fixed and conditions "
           "on it, so the blanks are a simple random sample of the cell's pooled calls and their "
           "allocation to readings is multivariate hypergeometric; it is estimated by "
           f"{pct} draws from the conditional null using the seed recorded in the script, so its "
           f"resolution floor is ${floor_tex}$ and values at "
           f"that floor are reported as $<{floor_tex}$. {floor_word} such cells sit at the floor, so the floor is a "
           "resolution limit rather than a measurement: with zero exceedances in "
           f"$10^{{{expo}}}$ draws, the one-sided $95$ percent upper bound is about "
           "$3\\times10^{-5}$, and every cell at the floor clears the Bonferroni threshold by a "
           f"factor of about {int(round(factor, -1))} even at that bound. Cells are ordered by $p_{{\\text{{asym}}}}$. The "
           "Bonferroni threshold over the eighteen cells is $2.8\\times10^{-3}$, and $^{*}$ marks the "
           "six trigger cells that clear it under the exact reference. " + ctrl_sent + "}",
           "\\label{tab:exact}", "\\begin{tabular}{@{}l l r r r r@{}}", "\\toprule",
           "Cell & group & blanks & $Q$ & $p_{\\text{asym}}$ & $p_{\\text{exact}}$ \\\\",
           "\\midrule"]
    for r in rows:
        grp = "T" if r["trigger"] else "c"
        name = r["cid"] + " " + r["variant"][:1]
        for a, b in circ.items():
            name = name.replace(a, b)
        mark = "^{*}" if (r["trigger"] and r["p_exact"] < bonf) else ""
        out.append(f"{name} & {grp} & {r['blanks']}/{r['calls']} & {r['Q']:.2f} & "
                   f"{sci(r['p_asym'])} & {ext(r['p_exact'], floor, mark)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    Path(path).write_text("\n".join(out) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--table", default=None, help="write the LaTeX table here")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    per = H.load_periods()
    periods = [p[0] for p in H.PERIODS]
    cells = sorted({k for p in periods for k in per.get(p, {})})

    rows = []
    for cid, var in cells:
        pairs = []
        for p in periods:
            b, n = per.get(p, {}).get((cid, var), [0, 0])
            if n:
                pairs.append((b, n))
        if len(pairs) < 2:
            continue
        q, pbar = cochran_from_counts(pairs)
        df = len(pairs) - 1
        p_asym = H.chi2_sf(q, df) if q == q else float("nan")
        total_blank = sum(b for b, _ in pairs)
        dens = [n for _, n in pairs]
        p_ex, _ = exact_p(dens, total_blank, q, args.draws, rng)
        p_ex = max(p_ex, 1.0 / (args.draws + 1))
        rows.append(dict(
            cid=cid, variant=var,
            trigger=var in H.TRIGGER,
            blanks=total_blank, calls=sum(dens),
            Q=round(q, 4), df=df,
            p_asym=p_asym, p_exact=p_ex,
            min_den=min(dens),
        ))

    rows.sort(key=lambda r: r["p_asym"])
    if args.table:
        write_table(args.table, rows, 0.05 / len(rows), args.draws, n_periods=len(periods))
    bonf = 0.05 / len(rows)

    if args.json:
        print(json.dumps(dict(rows=rows, bonferroni=bonf), indent=2, ensure_ascii=False))
        return 0

    print(f"conditional exact calibration, {args.draws} draws, seed {args.seed}")
    print(f"family = {len(rows)} cells; Bonferroni threshold {bonf:.4f}")
    print(f"{'cell':22s} {'grp':3s} {'bl/n':>9s} {'minN':>4s} "
          f"{'Q':>8s} {'p_asym':>10s} {'p_exact':>8s}")
    for r in rows:
        grp = "T" if r["trigger"] else "c"
        print(f"{r['cid']+' '+r['variant'][:2]:22s} {grp:3s} "
              f"{str(r['blanks'])+'/'+str(r['calls']):>9s} {r['min_den']:4d} "
              f"{r['Q']:8.2f} {r['p_asym']:10.2e} {r['p_exact']:8.4f}")

    print()
    for label, key in (("asymptotic", "p_asym"), ("exact", "p_exact")):
        t = [r for r in rows if r["trigger"] and r[key] < bonf]
        c = [r for r in rows if (not r["trigger"]) and r[key] < bonf]
        print(f"{label:11s}: trigger passing Bonferroni {len(t)}/6, control {len(c)}/12")
    return 0


if __name__ == "__main__":
    sys.exit(main())
