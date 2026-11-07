#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-day batch spread, from every period that has more than one labelled batch.

Why this exists
===============
The paper's eight readings are effectively one batch per date, so the variation
between readings cannot be attributed to elapsed time rather than to the batch.
Two periods in the repository do have several batches on one day:

  * Oct 30, `p2_batch1..4.json` -- 4 batches over 12:05-14:18, same model, same
    three questions, five calls per cell (15 per variant). These calls sit inside the node-change
    window the paper's exclusion rule removes, so they are *not* evidence about
    the mechanism. They are evidence about how much a trigger rate can move
    within one day, which is a question about variance rather than about cause.
  * Nov 7, `batch_20261107_A*.json` -- this session's own batches.

The two periods use the same rate definition, but differ in repetitions and
collection order. Neither is used to claim a date effect.

What the table can and cannot support
=====================================
Observed ranges and adjacent differences are descriptive summaries. Their ordering
cannot identify date and batch effects, especially with different denominators,
collection orders, and an excluded node-change period. Four batches on each of two
days do not identify a general variance decomposition.

Usage
=====
  python evals/same_day_spread.py
  python evals/same_day_spread.py --json
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

TRIG_PREFIX = ("\u2460", "\u2462")   # (i) and (iii)
CTRL_PREFIX = ("\u2464", "\u2463")   # (v) and (iv)


def _rate(rows, prefixes):
    sel = [r for r in rows if r.get("variant", "").startswith(prefixes)]
    n = len(sel)
    k = sum(1 for r in sel if r.get("blank"))
    return k, n


def _window(rows):
    ts = [r.get("ts") or (r.get("submitted_at_ms") or 0) // 1000 for r in rows]
    ts = [t for t in ts if t]
    if not ts:
        return None, None
    f = lambda t: datetime.datetime.fromtimestamp(t).strftime("%H:%M")
    return f(min(ts)), f(max(ts))


def load_period(pattern, label):
    out = []
    for p in sorted(glob.glob(pattern)):
        rows = [r for r in json.loads(Path(p).read_text())
                if "blank" in r and not r.get("error")]
        if not rows:
            continue
        k, n = _rate(rows, TRIG_PREFIX)
        ck, cn = _rate(rows, CTRL_PREFIX)
        t0, t1 = _window(rows)
        by_question = {}
        for cid in sorted({r['cid'] for r in rows}):
            subset = [r for r in rows if r['cid'] == cid]
            qk, qn = _rate(subset, TRIG_PREFIX)
            by_question[cid] = [qk, qn]
        out.append(dict(period=label, batch=Path(p).stem,
                        t0=t0, t1=t1, trig_k=k, trig_n=n,
                        ctrl_k=ck, ctrl_n=cn, calls=len(rows),
                        by_question=by_question))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    groups = [
        ("Oct 30 (excluded window)", load_period(
            str(ROOT / "evals/records/oct30_batches/p2_batch[1-4].json"), "Oct30")),
        ("Nov 7 (this session)", load_period(
            str(ROOT / "evals/records/batch_var/batch_20261107_A[0-9].json"), "Nov07")),
    ]

    print("Trigger rate per batch, periods with more than one batch per day")
    print()
    summary = []
    for label, rows in groups:
        if not rows:
            continue
        print(label)
        print(f"  {'batch':<26} {'window':<13} {'trigger':>10}  {'rate':>7}  {'control':>9}")
        for r in rows:
            tr = f"{r['trig_k']}/{r['trig_n']}"
            rate = 100.0 * r["trig_k"] / r["trig_n"] if r["trig_n"] else float("nan")
            cr = f"{r['ctrl_k']}/{r['ctrl_n']}"
            win = f"{r['t0']}-{r['t1']}" if r["t0"] else "?"
            print(f"  {r['batch']:<26} {win:<13} {tr:>10}  {rate:6.1f}%  {cr:>9}")
        ks = [r["trig_k"] for r in rows]
        ns = [r["trig_n"] for r in rows]
        rates = [100.0 * k / n for k, n in zip(ks, ns) if n]
        tot_k, tot_n = sum(ks), sum(ns)
        spread = max(rates) - min(rates)
        print(f"  {'pooled':<26} {'':<13} {str(tot_k)+'/'+str(tot_n):>10}  "
              f"{100.0*tot_k/tot_n:6.1f}%")
        print(f"  within-day range {min(rates):.1f}% to {max(rates):.1f}% "
              f"= {spread:.1f} points across {len(rows)} batches")
        ctrl_total = sum(r["ctrl_k"] for r in rows)
        ctrl_n = sum(r["ctrl_n"] for r in rows)
        print(f"  control pooled {ctrl_total}/{ctrl_n} in the same batches")
        for cid in sorted({c for r in rows for c in r['by_question']}):
            counts = [r['by_question'].get(cid, [0, 0]) for r in rows]
            print(f"  {cid}: " + ', '.join(f'{k}/{n}' for k, n in counts))
        if len(rates) > 1:
            adjacent = [abs(b-a) for a, b in zip(rates, rates[1:])]
            print(f"  mean adjacent absolute difference: {statistics.mean(adjacent):.1f} points")
        print()
        summary.append(dict(label=label, batches=len(rows),
                            rates=rates, spread=spread,
                            pooled=[tot_k, tot_n], ctrl=[ctrl_total, ctrl_n]))

    # the eight reading-level rates, for the comparison the table is about
    try:
        import analyze_homogeneity as H
        per = H.load_periods()
        print("Reading-level trigger rate (the series the paper reports):")
        rr = []
        for p in [x[0] for x in H.PERIODS]:
            k = n = 0
            for (cid, v), (b, nn) in per[p].items():
                if v in H.TRIGGER:
                    k += b
                    n += nn
            if n:
                rr.append(100.0 * k / n)
                print(f"  {p}: {k:3d}/{n:3d} = {100.0*k/n:5.1f}%")
        print(f"  between-reading range {min(rr):.1f}% to {max(rr):.1f}% = "
              f"{max(rr)-min(rr):.1f} points across {len(rr)} readings")
    except Exception as e:      # the series is optional for this table
        print("(reading-level rates unavailable: %s)" % e)

    print()
    print("Observed spread alone cannot separate date and batch effects.")
    print("At an observed ceiling, zero sample spread does not establish zero latent variance.")
    print("The Oct 30 batches remain excluded from the main inferential series.")

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
