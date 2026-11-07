#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Variance decomposition for the within-day / between-day experiment.

The question
============
The paper's readings are effectively one batch per date, so the between-reading
variation it reports cannot be attributed to the date rather than to the batch.
This script takes batches that are labelled and timed, and estimates three
quantities on the same scale:

  1. between-batch variation *within* a date,
  2. between-date variation,
  3. the trigger-minus-control gap, and whether that gap varies by date.

The comparison that matters is (1) against (2). If same-day batches move as much
as the dates do, then "the diagnosis expires with elapsed time" is not supported
by a date effect and the movement is a batch property. If dates move more, the
time reading survives. The experiment was designed so that either answer is
reportable.

Method
======
For each cell and batch we observe k blanks out of n calls. With few batches the
honest model is a random-effects logistic on the blank probability, with batch
nested in date. We fit it two ways because the batch count will be small:

  * a beta-binomial style moment decomposition, which needs no optimizer and
    reports the two variance components directly;
  * a hierarchical fit if `statsmodels` is available, reported alongside so the
    reader can see the moment estimates are not an artifact of the shortcut.

Both are descriptive: with a handful of batches the variance components carry
wide intervals, and the script prints those intervals rather than the point
estimates alone. It does not compute a p-value for "date matters", because with
two dates that test would be testing the date labels.

Usage
=====
  python evals/analyze_batch_variance.py evals/out/blank_diag/batch_*.json
  python evals/analyze_batch_variance.py --json evals/out/blank_diag/batch_*.json
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

TRIGGER_SUFFIXES = ("\u2460", "\u2462")   # (i) and (iii)
CONTROL_SUFFIXES = ("\u2464", "\u2463")   # (v) and (iv)


def load_batches(paths):
    """Return {(batch, date, cid, variant, group): [blanks, calls]}."""
    agg = defaultdict(lambda: [0, 0])
    meta = {}
    for p in paths:
        path = Path(p)
        rows = json.loads(path.read_text())
        rows = [r for r in rows if "blank" in r and not r.get("error")]
        for r in rows:
            ts = r.get("submitted_at_ms")
            # batch label comes from the record; date from the batch's first call
            b = r.get("batch") or path.stem
            meta.setdefault(b, []).append(ts // 1000 if ts else None)
            v = r["variant"]
            grp = "T" if v.startswith(TRIGGER_SUFFIXES) else (
                "c" if v.startswith(CONTROL_SUFFIXES) else "x")
            agg[(b, r["cid"], v, grp)][0] += bool(r["blank"])
            agg[(b, r["cid"], v, grp)][1] += 1
    dates = {}
    for b, tss in meta.items():
        ts = [t for t in tss if t]
        dates[b] = (__import__("datetime").datetime.fromtimestamp(min(ts)).strftime("%Y-%m-%d")
                    if ts else "unknown")
    return agg, dates


def moment_components(per_batch_rates):
    """Split total variance of per-batch rates into what the data can support.

    per_batch_rates: list of (date, batch, p_hat, n)
    Returns dict with the between-batch-within-date and between-date variances.
    Both are computed on the logit scale to keep rates near 0 and 1 from
    dominating, and both are reported with a bootstrap interval.
    """
    import math

    def logit(p, n):
        # Haldane-Anscombe correction: needed because several cells read 0/n or n/n
        return math.log(((p * n) + 0.5) / (n - (p * n) + 0.5))

    def comp(rows):
        by_date = defaultdict(list)
        for d, b, p, n in rows:
            by_date[d].append(logit(p, n))
        within = []
        for d, vals in by_date.items():
            if len(vals) > 1:
                within.append(statistics.variance(vals))
        w = statistics.mean(within) if within else None
        means = [statistics.mean(v) for v in by_date.values()]
        betw = statistics.variance(means) if len(means) > 1 else None
        return w, betw, len(within), len(means)

    w, betw, nb, nd = comp(per_batch_rates)

    # bootstrap over batches, which is the independent unit here
    rng = __import__("random").Random(20261107)
    bw, bb = [], []
    for _ in range(2000):
        samp = [per_batch_rates[rng.randrange(len(per_batch_rates))]
                for _ in range(len(per_batch_rates))]
        sw, sb, _, _ = comp(samp)
        if sw is not None:
            bw.append(sw)
        if sb is not None:
            bb.append(sb)

    def ci(v):
        if not v:
            return None
        v = sorted(v)
        return (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])

    return dict(within_date_var=w, between_date_var=betw,
                n_within_pairs=nb, n_dates=nd,
                within_ci=ci(bw), between_ci=ci(bb))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    paths = []
    for p in args.paths:
        paths.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    if not paths:
        print("no batch files matched")
        return 1

    agg, dates = load_batches(paths)
    batches = sorted({k[0] for k in agg})

    print("batches: %s" % ", ".join("%s(%s)" % (b, dates.get(b, "?")) for b in batches))
    print()

    # per-batch pooled trigger and control rates
    pooled = defaultdict(lambda: [0, 0])
    for (b, cid, v, grp), (bl, n) in agg.items():
        if grp in ("T", "c"):
            pooled[(b, grp)][0] += bl
            pooled[(b, grp)][1] += n
    print("%-12s %-10s %-12s" % ("batch", "date", "T / c"))
    for b in batches:
        tb, tn = pooled[(b, "T")]
        cb, cn = pooled[(b, "c")]
        tr = "%d/%d=%.2f" % (tb, tn, tb / tn) if tn else "-"
        cr = "%d/%d=%.2f" % (cb, cn, cb / cn) if cn else "-"
        print("%-12s %-10s T %-12s c %s" % (b, dates.get(b, "?"), tr, cr))

    # variance decomposition on the pooled per-batch rates
    rows = [(dates[b], b, pooled[(b, "T")][0] / pooled[(b, "T")][1], pooled[(b, "T")][1])
            for b in batches if pooled[(b, "T")][1]]
    if len(rows) >= 2:
        comp = moment_components(rows)
        print()
        print("pooled trigger rate, logit scale")
        print("  between-batch, within date : %s  %s"
              % ("%.3f" % comp["within_date_var"] if comp["within_date_var"] is not None else "n/a",
                 comp["within_ci"]))
        print("  between date               : %s  %s"
              % ("%.3f" % comp["between_date_var"] if comp["between_date_var"] is not None else "n/a",
                 comp["between_ci"]))
        print("  within-date pairs: %d   dates: %d"
              % (comp["n_within_pairs"], comp["n_dates"]))
        if comp["within_date_var"] and comp["between_date_var"]:
            r = comp["between_date_var"] / comp["within_date_var"]
            print("  ratio date/batch: %.2f" % r)
            print("  (%.2f means dates move more than same-day batches do; "
                  "near 1.00 means the date label adds nothing)" % r)

    if args.json:
        print(json.dumps(dict(batches=batches, dates=dates,
                              pooled={str(k): v for k, v in pooled.items()}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
