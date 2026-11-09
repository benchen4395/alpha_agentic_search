#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-cell homogeneity across the eight readings, with one multiplicity family.

What this answers
=================
The paper's transition table compares adjacent readings in pairs. That is the wrong
test for the claim it supports: "the same grid does not return the same rates twice"
is a statement about each cell across *all* readings, not about any particular pair.
A cell whose rate walks up and back down can pass every adjacent test and still be
plainly inhomogeneous over the series; a cell that is flat and perfectly measured can
produce one significant adjacent pair by chance.

So this script fits one model per cell: eight binomial samples for the same eight
calls-per-reading denominator, under the null that the per-call blank probability is
constant across readings.

  Q_c = sum_t w_ct (p_ct - pbar_c)^2,   w_ct = n_ct / (pbar_c (1-pbar_c))

with pbar_c the reading-weighted mean pooling all calls in the cell. Q_c is referred
to chi-square on (number of readings with data - 1) degrees of freedom. This is the
Cochran test for a common effect across strata, applied with reading as the stratum.

Multiplicity
============
The family is the 18 cells, not the 126 adjacent pairs, because the question "which
cells move" is asked once per cell. We report raw p, Benjamini-Hochberg q = 0.05
across the 18, and the Bonferroni threshold 0.05/18.

The trigger and clean groups are reported separately as well: within a group there is
a second, coarser claim ("does this group move as a whole"), and a cell-level family
is not the right correction for it.

Usage
=====
  python evals/analyze_homogeneity.py [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BD = ROOT / "evals" / "out" / "blank_diag"

# (label, [files], filter_by_model)
PERIODS = [
    ("R1", ["diag_report.json"], False),
    ("R2", ["tag_cross_model.json", "tag_gaia095_backfill.json"], False),
    ("R3", ["epoch_20261027_reps10.json"], True),
    ("R4", ["_void_node_change/epoch_20261028_reps10.json"], True),
    ("R5", ["epoch_20261031_reps10.json"], True),
    ("R6", ["epoch_20261102_reps10.json"], True),
    ("R7", ["epoch_20261103_reps10.json"], True),
    ("R8", ["epoch_20261104_reps10.json"], True),
    ("R9", ["epoch_20261108_reps10.json"], True),
]
MODEL_OK = (None, "claude-opus-5")
TRIGGER = ("①旧标签+证据", "③仅旧标签")
VARIANT_ORDER = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
                 "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
CIDS = ["GAIA-008", "GAIA-095", "GAIA-096"]


def load_periods():
    """per[period][(cid, variant)] = [blanks, valid]"""
    per = {}
    for label, files, use_filter in PERIODS:
        acc = defaultdict(lambda: [0, 0])
        for f in files:
            p = BD / f
            if not p.exists():
                raise SystemExit("missing record file: %s" % p)
            for r in json.loads(p.read_text()):
                if r.get("error"):
                    continue
                if use_filter and r.get("model") not in MODEL_OK:
                    continue
                cell = acc[(r["cid"], r["variant"])]
                cell[1] += 1
                cell[0] += 1 if r.get("blank") else 0
        per[label] = acc
    return per


# ---------------------------------------------------------------- chi-square sf
def chi2_sf(stat: float, df: int) -> float:
    """Upper tail of chi-square. scipy is present in this environment and is the
    reference; the hand-rolled continued fraction was dropped after it disagreed
    with scipy on the small-x branch and matched on every other."""
    if df <= 0 or stat != stat:
        return float("nan")
    from scipy.stats import chi2
    return float(chi2.sf(stat, df))


# ------------------------------------------------------- Cochran homogeneity test
def cochran_q(samples):
    """samples: list of (blank, n). Returns (Q, df, p, pooled_rate)."""
    samples = [(b, n) for b, n in samples if n > 0]
    k = len(samples)
    if k < 2:
        return float("nan"), 0, float("nan"), float("nan")
    tot_b = sum(b for b, _ in samples)
    tot_n = sum(n for _, n in samples)
    pbar = tot_b / tot_n
    if pbar <= 0.0 or pbar >= 1.0:
        # degenerate: every call the same outcome. Q is 0 by construction.
        return 0.0, k - 1, 1.0, pbar
    q = 0.0
    for b, n in samples:
        w = n / (pbar * (1.0 - pbar))
        q += w * (b / n - pbar) ** 2
    return q, k - 1, chi2_sf(q, k - 1), pbar


def likelihood_ratio(samples):
    """G-test for the same null. Independent of Cochran's weighting, so it is a
    check that the Q result is not an artifact of the variance approximation."""
    import math
    samples = [(b, n) for b, n in samples if n > 0]
    k = len(samples)
    if k < 2:
        return float("nan"), 0, float("nan")
    tot_b = sum(b for b, _ in samples)
    tot_n = sum(n for _, n in samples)
    pbar = tot_b / tot_n
    if pbar <= 0.0 or pbar >= 1.0:
        return 0.0, k - 1, 1.0
    g = 0.0
    for b, n in samples:
        if b:
            g += b * math.log(b / (n * pbar))
        if n - b:
            g += (n - b) * math.log((n - b) / (n * (1.0 - pbar)))
    g *= 2.0
    return g, k - 1, chi2_sf(g, k - 1)


def bh(pvals, q=0.05):
    """Benjamini-Hochberg. Returns list of (rank threshold, passed) aligned to input."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    passed = [False] * m
    thresh = [float("nan")] * m
    kmax = -1
    for rank, i in enumerate(idx, start=1):
        t = q * rank / m
        thresh[i] = t
        if pvals[i] <= t:
            kmax = rank
    if kmax > 0:
        for rank, i in enumerate(idx, start=1):
            passed[i] = rank <= kmax
    return thresh, passed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    ap.add_argument("--min-n", type=int, default=0,
                    help="drop readings whose cell denominator is below this; "
                         "0 uses all eight readings")
    args = ap.parse_args()

    per = load_periods()
    labels = [p for p, _, _ in PERIODS]

    cells = []
    for cid in CIDS:
        for v in VARIANT_ORDER:
            samples = []
            for lab in labels:
                b, n = per[lab].get((cid, v), [0, 0])
                if n and n < args.min_n:
                    continue
                samples.append((lab, b, n))
            if sum(n for _, _, n in samples) == 0:
                continue
            cells.append({"cid": cid, "variant": v, "samples": samples})

    rows = []
    for c in cells:
        q, df, p, pbar = cochran_q([(b, n) for _, b, n in c["samples"]])
        g, gdf, gp = likelihood_ratio([(b, n) for _, b, n in c["samples"]])
        rows.append({
            "cid": c["cid"], "variant": c["variant"],
            "group": "trigger" if c["variant"] in TRIGGER else "clean",
            "pooled": pbar, "Q": q, "df": df, "p": p,
            "G": g, "p_G": gp,
            "rates": [round(b / n, 4) if n else None for _, b, n in c["samples"]],
            "counts": [[b, n] for _, b, n in c["samples"]],
        })

    pv = [r["p"] for r in rows]
    thresh, passed = bh(pv, 0.05)
    bonf = 0.05 / len(rows)
    for r, t, ok in zip(rows, thresh, passed):
        r["bh_thresh"] = t
        r["bh_pass"] = bool(ok)
        r["bonf_thresh"] = bonf
        r["bonf_pass"] = bool(r["p"] <= bonf)

    if args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return 0

    print("Cochran test of a common blank rate across readings, per cell")
    if args.min_n:
        print("readings with a cell denominator below %d are dropped from that cell"
              % args.min_n)
    print("family = %d cells; BH q=0.05; Bonferroni threshold = 0.05/%d = %.2e"
          % (len(rows), len(rows), bonf))
    print()
    hdr = ("%-9s %-14s %-7s %6s %4s %9s %9s %9s %9s  %s"
           % ("cid", "variant", "group", "pooled", "df", "Q", "p_Q", "G", "p_G", "flags"))
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: (x["group"] != "trigger", x["p"])):
        flags = ""
        if r["bonf_pass"]:
            flags += "BONF "
        elif r["bh_pass"]:
            flags += "BH "
        if (r["p_G"] < 0.05) != (r["p"] < 0.05):
            flags += "[Q/G disagree] "
        print("%-9s %-14s %-7s %6.3f %4d %9.2f %9.2e %9.2f %9.2e  %s"
              % (r["cid"], r["variant"], r["group"], r["pooled"], r["df"],
                 r["Q"], r["p"], r["G"], r["p_G"], flags))

    print()
    for grp in ("trigger", "clean"):
        sub = [r for r in rows if r["group"] == grp]
        print("%s group: %d cells, %d with p<0.05, %d pass BH, %d pass Bonferroni"
              % (grp, len(sub), sum(1 for r in sub if r["p"] < 0.05),
                 sum(1 for r in sub if r["bh_pass"]),
                 sum(1 for r in sub if r["bonf_pass"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
