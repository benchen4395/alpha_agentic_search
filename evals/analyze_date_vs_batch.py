#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Date effect vs batch effect, on the repeated-batch design.

`analyze_batch_variance.py` reports a descriptive variance ratio on the pooled
trigger rate. That answers "how big is each component" but not "is the date
label doing anything", and a ratio computed from three dates has an interval too
wide to read. This script adds the two tests the design was built for and
reports them at the cell level, where the information actually is.

The two nulls, stated exactly
=============================
1. date_test  H0: the per-cell rate on a date does not depend on the date beyond
              what the batches within that date show. Tested by permuting all
              batch labels across dates and recomputing the between-date
              variance of the date means. Statistic is averaged over cells, so
              one cell going off the ceiling on one date is not enough.
2. batch_test H0: batches within a date differ only by binomial noise around that
              date's rate. Tested by parametric bootstrap from the date means.
              This is the test that says whether same-day batches move at all --
              if it is null, every between-date difference is date-level as far
              as this record can see.

Both are run at alpha 0.05 with the p-value from the permutation distribution
(the +1 correction, so a p of 0 is not printed).

What cannot be tested
=====================
A batch is an independently scheduled measurement, not an independent draw from
the endpoint's state. Three batches on one day still share whatever the endpoint
serves during those nine hours. The tests below treat batch as the unit of
repetition, which is the most the records support, and no more.

Usage
=====
  python evals/analyze_date_vs_batch.py
  python evals/analyze_date_vs_batch.py --glob 'evals/out/blank_diag/batch_2026110*.json'
  python evals/analyze_date_vs_batch.py --include-replicates   # exploratory only

Which batches enter
===================
By default the test uses the scheduled batches only: sixteen on the five stable
dates plus six on 11-13 and 11-14, for 22 in all. The two same-seed replicates on
11-13 afternoon were launched *after* the low readings were seen, so they are not
exchangeable with the fixed schedule and are excluded. `--include-replicates`
adds them back (24 batches); that variant is exploratory and is reported as a
sensitivity check, not as the main test.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

N_PERM = 20000
N_BOOT = 5000
ALPHA = 0.05

TRIGGER = ("\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e", "\u2462\u4ec5\u65e7\u6807\u7b7e")
CONTROL = ("\u2464\u65b0\u6807\u7b7e+\u8bc1\u636e", "\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)")
CELLS = ["GAIA-008", "GAIA-095", "GAIA-096"]


def load(paths):
    """Return rows as (date, batch, cid, variant, blank, n_one)."""
    rows = []
    for p in paths:
        try:
            data = json.loads(Path(p).read_text())
        except Exception as e:                     # unparseable file is reported, not skipped quietly
            print("  cannot read %s: %s" % (p, e))
            continue
        if not isinstance(data, list):
            print("  %s is not a record list, skipped" % p)
            continue
        for r in data:
            if not isinstance(r, dict) or r.get("error") or "blank" not in r:
                continue
            ts = r.get("submitted_at_ms")
            if not ts:
                continue
            d = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")
            rows.append((d, r.get("batch") or Path(p).stem, r["cid"], r["variant"],
                         bool(r["blank"]), 1))
    return rows


def cell_matrix(rows, group):
    """Per (date, batch) x cell blanks and calls, restricted to `group`.

    Returns num, den of shape (n_batches_total, n_cells) plus the date index of
    each row. A batch belongs to exactly one date, so the row is the unit the
    tests permute and resample; keeping the date as a third axis would make the
    batch index and the date index live in different spaces.
    """
    keep = TRIGGER if group == "T" else CONTROL
    blank = defaultdict(int)
    calls = defaultdict(int)
    for d, b, cid, v, bl, n in rows:
        if v not in keep:
            continue
        blank[(d, b, cid)] += bl
        calls[(d, b, cid)] += n
    dates = sorted({d for d, _, _ in blank})
    pairs = sorted({(d, b) for d, b, _ in blank})
    cells = sorted({c for _, _, c in blank})
    di = {d: i for i, d in enumerate(dates)}
    ri = {p: i for i, p in enumerate(pairs)}
    ci = {c: k for k, c in enumerate(cells)}
    num = np.zeros((len(pairs), len(cells)))
    den = np.zeros((len(pairs), len(cells)))
    for (d, b, cid), v in blank.items():
        num[ri[(d, b)], ci[cid]] = v
        den[ri[(d, b)], ci[cid]] = calls[(d, b, cid)]
    band = np.array([di[d] for d, _ in pairs])
    return dates, [b for _, b in pairs], cells, num, den, band


def stat_date(rate, band, nd):
    means = np.array([rate[band == i].mean(0) for i in range(nd)])
    return means.var(0).mean()


def perm_test_date(rate, band, nd, rng):
    obs = stat_date(rate, band, nd)
    flat = rate.reshape(len(band), -1)
    hits = 0
    for _ in range(N_PERM):
        idx = rng.permutation(len(band))
        rb = flat[idx]
        m = np.array([rb[band == i].mean(0) for i in range(nd)])
        hits += m.var(0).mean() >= obs - 1e-12
    return obs, (hits + 1) / (N_PERM + 1)


def stat_within(rate, band, nd):
    w = [rate[band == i].var(0).mean() for i in range(nd) if (band == i).sum() > 1]
    return float(np.mean(w)) if w else float("nan")


def boot_test_batch(rate, den, band, nd, rng):
    """Parametric bootstrap from each date's pooled rate, keeping call counts.

    The simulated batch keeps its own number of calls per cell, so a batch with
    fewer returned calls cannot look less variable merely because it has fewer.
    Rows are written back to their original batch positions: grouping them by
    date first and comparing against `band` in that order would compare each
    batch with the wrong date.
    """
    obs = stat_within(rate, band, nd)
    hits = 0
    idx_by_date = [np.where(band == i)[0] for i in range(nd)]
    means = np.array([np.average(rate[idx], axis=0,
                                 weights=np.maximum(den[idx].sum(1), 1))
                      for idx in idx_by_date])
    for _ in range(N_BOOT):
        sim = np.empty_like(rate)
        for i, idx in enumerate(idx_by_date):
            sim[idx] = rng.binomial(np.maximum(den[idx], 1).astype(int),
                                    np.clip(means[i], 0, 1)) / np.maximum(den[idx], 1)
        hits += stat_within(sim, band, nd) >= obs - 1e-12
    return obs, (hits + 1) / (N_BOOT + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="evals/out/blank_diag/batch_2026*.json",
                    help="batch record files; meta files are ignored")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--include-replicates", action="store_true",
                    help="also use the result-triggered 11-13 replicates "
                         "(exploratory; breaks exchangeability with the schedule)")
    args = ap.parse_args()

    paths = [p for p in sorted(glob.glob(args.glob)) if not p.endswith(".meta.json")]
    if not args.include_replicates:
        paths = [p for p in paths if "replicate" not in Path(p).name]
    if not paths:
        print("no batch files matched")
        return 1
    rows = load(paths)
    if not rows:
        print("no usable records")
        return 1

    dates_seen = sorted({r[0] for r in rows})
    print("dates: %s" % ", ".join(dates_seen))
    print()

    rng = np.random.default_rng(20261109)
    out = {}
    for group, label in (("T", "trigger"), ("c", "control")):
        dates, batches, cells, num, den, band = cell_matrix(rows, group)
        nd = len(dates)

        print("== %s group: %d dates, %d batches ==" % (label, nd, len(batches)))
        hdr = "%-11s" % "date"
        for c in cells:
            hdr += " %-8s" % c[5:]
        hdr += "  rate"
        print(hdr)
        for i, d in enumerate(dates):
            line = "%-11s" % d
            tot_b = tot_n = 0
            for j, c in enumerate(cells):
                nb = num[band == i, j].sum()
                nn = den[band == i, j].sum()
                tot_b += nb
                tot_n += nn
                line += " %-8s" % ("%d/%d" % (nb, nn) if nn else "-")
            line += "  %d/%d" % (tot_b, tot_n)
            print(line)
        print()

        rate = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        ok_cells = [j for j in range(len(cells)) if not np.isnan(rate[:, j]).any()]
        rate = rate[:, ok_cells]

        if nd >= 2:
            obs, p = perm_test_date(rate, band, nd, rng)
            print("  date test   (is any of this beyond batch noise between dates)")
            print("    between-date variance of date means = %.4f   p = %.4g" % (obs, p))
            print("    %s" % ("REJECTS date-invariance" if p < ALPHA
                              else "does not reject date-invariance"))
            out["date_%s" % group] = dict(stat=obs, p=p)
        else:
            print("  date test   not run: one date cannot separate date from batch")
            out["date_%s" % group] = None

        if len(batches) > nd:
            obs, p = boot_test_batch(rate, den[:, ok_cells], band, nd, rng)
            print("  batch test  (do batches within a date move beyond binomial noise)")
            print("    within-date variance across batches = %.4f   p = %.4g" % (obs, p))
            print("    %s" % ("REJECTS binomial-only batches" if p < ALPHA
                              else "consistent with binomial noise alone"))
            out["batch_%s" % group] = dict(stat=obs, p=p)
        else:
            print("  batch test  not run: no date has more than one batch")
            out["batch_%s" % group] = None
        print()

    if args.json:
        print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
