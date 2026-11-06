#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analysis of the independent validation experiment.

What this experiment can and cannot settle
==========================================
The eight-reading series is serially collected: one cell is measured to completion,
then the next, and readings are hours to a day apart. That leaves two objections the
series cannot answer from its own record:

  (a) the trigger/control gap is an artifact of measurement order, because the groups
      are never sampled at the same moment;
  (b) the between-reading differences are collinear with the calendar date, so they
      cannot be separated from anything else that changed that day.

This experiment answers (a) directly and (b) not at all. Within each round the four
cells are submitted concurrently in a randomly shuffled order, so order is not a
property of the cell. What it cannot do is make two readings simultaneous; the
batches are separated in time on purpose, so (b) is untouched.

Verdicts
========
1. Within-round consistency. For every round, does the trigger pair blank together and
   the control pair answer together? A single discordant round falsifies the claim that
   the gap is an order artifact, in the strongest available form.
2. Between-batch stability. Batches are independent draws on the same day. If the
   per-cell rate is the same in every batch, the state did not move within the day;
   if it differs, the series' between-reading variation has a sub-day component.
3. Explicit non-inference. This is one day and four cells. It cannot establish that a
   diagnosis expires, only that the gap it depends on is not a sampling-order artifact.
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
TRIGGER_VARIANTS = ("①旧标签+证据", "③仅旧标签")


def load(path: Path):
    rows = json.loads(path.read_text())
    valid = [r for r in rows if r.get("blank") is not None and not r.get("error")]
    return rows, valid


def summary(valid):
    per = defaultdict(lambda: [0, 0])
    for r in valid:
        k = (r["cid"], r["variant"], r["role"])
        per[k][1] += 1
        per[k][0] += 1 if r["blank"] else 0
    return per


def rounds(valid):
    """round -> list of rows, grouped by batch."""
    g = defaultdict(list)
    for r in valid:
        g[(r["batch"], r["round"])].append(r)
    return g


def chi2_sf(stat, df):
    from scipy.stats import chi2
    return float(chi2.sf(stat, df))


def cochran_q(samples):
    samples = [(b, n) for b, n in samples if n > 0]
    k = len(samples)
    if k < 2:
        return float("nan"), 0, float("nan")
    tot_b = sum(b for b, _ in samples)
    tot_n = sum(n for _, n in samples)
    pbar = tot_b / tot_n
    if pbar <= 0.0 or pbar >= 1.0:
        return 0.0, k - 1, 1.0
    q = sum(n / (pbar * (1 - pbar)) * (b / n - pbar) ** 2 for b, n in samples)
    return q, k - 1, chi2_sf(q, k - 1)


def fisher(a, b, c, d):
    from scipy.stats import fisher_exact
    return float(fisher_exact([[a, b], [c, d]])[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src",
                    default=str(BD / "epoch_20261106_validation.json"))
    ap.add_argument("--expect", type=int, default=96)
    args = ap.parse_args()

    path = Path(args.src)
    if not path.exists():
        print("no record at %s" % path)
        return 1
    rows, valid = load(path)
    errs = [r for r in rows if r.get("error")]
    print("records %d  valid %d  errors %d  (target %d)"
          % (len(rows), len(valid), len(errs), args.expect))
    complete = len(rows) >= args.expect
    print("status: %s" % ("COMPLETE" if complete else "PARTIAL -- treat as interim"))
    print()

    # ---- record fields actually present
    served = {r.get("served_model") for r in valid}
    fps = {r.get("system_fingerprint") for r in valid}
    hashes = {r.get("prompt_sha256") for r in valid}
    print("served_model field: %s" % served)
    print("system_fingerprint: %s  (null = the gateway does not expose it)" % fps)
    print("distinct prompt hashes: %d  (one per cell, so the prompts are byte-fixed)"
          % len(hashes))
    print("finish reasons: %s"
          % {r.get("finish_reason") for r in valid})
    print()

    # ---- submitted vs usable rounds, and the randomisation actually drawn
    # These are the two quantities the paper quotes by hand; printing them here
    # keeps the prose checkable against the record rather than against memory.
    allr = defaultdict(list)
    for r in rows:
        allr[(r["batch"], r["round"])].append(r)
    vr = rounds(valid)
    print("rounds submitted: %d  (all four records present in %d)"
          % (len(allr), sum(1 for v in allr.values() if len(v) == 4)))
    print("rounds with four usable calls: %d" % sum(1 for v in vr.values() if len(v) == 4))
    key = lambda r: (r["cid"], r["variant"])
    orderings, ctrl_first = set(), 0
    for v in allr.values():
        if len(v) != 4:
            continue
        seq = tuple(key(x) for x in sorted(v, key=lambda z: z["order_in_round"]))
        orderings.add(seq)
        if sorted(v, key=lambda z: z["order_in_round"])[0]["role"] == "control":
            ctrl_first += 1
    print("distinct orderings drawn: %d of 24  |  control submitted first in %d"
          % (len(orderings), ctrl_first))
    print()

    # ---- 1. within-round consistency
    print("=" * 78)
    print("1. WITHIN-ROUND CONSISTENCY  (order was shuffled independently each round)")
    print("=" * 78)
    rg = rounds(valid)
    discordant = []
    for (b, rnd) in sorted(rg):
        rs = rg[(b, rnd)]
        if len(rs) < 4:
            continue
        trig = [r for r in rs if r["role"] == "trigger"]
        ctrl = [r for r in rs if r["role"] == "control"]
        tb = sum(1 for r in trig if r["blank"])
        cb = sum(1 for r in ctrl if r["blank"])
        ok = (tb == len(trig)) and (cb == 0)
        if not ok:
            discordant.append((b, rnd, tb, len(trig), cb, len(ctrl)))
        order = " ".join("%s:%s" % (r["variant"][:1], "B" if r["blank"] else "a")
                         for r in sorted(rs, key=lambda x: x["order_in_round"]))
        print("  b%d r%-2d  trigger %d/%d blank, control %d/%d blank   [%s]%s"
              % (b, rnd, tb, len(trig), cb, len(ctrl), order,
                 "" if ok else "   <-- DISCORDANT"))
    n_rounds = sum(1 for k in rg if len(rg[k]) >= 4)
    print()
    print("  rounds with all four cells present: %d" % n_rounds)
    print("  rounds where trigger blanked and control did not: %d"
          % (n_rounds - len(discordant)))
    if discordant:
        print("  discordant rounds: %s" % discordant)
    else:
        print("  no discordant round: the gap is not an artifact of measurement order.")
    print()

    # ---- 2. per-cell totals and between-batch stability
    print("=" * 78)
    print("2. BETWEEN-BATCH STABILITY  (batches are independent draws, spaced apart)")
    print("=" * 78)
    per = summary(valid)
    batches = sorted({r["batch"] for r in valid})
    print("  %-9s %-14s %-8s %s" % ("cid", "variant", "role", "per-batch blank/n"))
    for (cid, v, role), (b, n) in sorted(per.items(), key=lambda kv: kv[0][2]):
        cells = []
        for bt in batches:
            s = [r for r in valid if r["batch"] == bt
                 and r["cid"] == cid and r["variant"] == v]
            cells.append("%d/%d" % (sum(1 for r in s if r["blank"]), len(s)))
        print("  %-9s %-14s %-8s %s   total %d/%d"
              % (cid, v, role, "  ".join(cells), b, n))
    print()
    print("  homogeneity across batches, per cell:")
    for (cid, v, role), _ in sorted(per.items(), key=lambda kv: kv[0][2]):
        samples = []
        for bt in batches:
            s = [r for r in valid if r["batch"] == bt
                 and r["cid"] == cid and r["variant"] == v]
            samples.append((sum(1 for r in s if r["blank"]), len(s)))
        q, df, p = cochran_q(samples)
        print("    %-9s %-14s Q=%6.2f df=%d p=%.3f" % (cid, v, q, df, p))
    print()

    # ---- 3. trigger vs control at the day level
    print("=" * 78)
    print("3. TRIGGER vs CONTROL, POOLED OVER THE DAY")
    print("=" * 78)
    tb = sum(b for (c, v, ro), (b, n) in per.items() if ro == "trigger")
    tn = sum(n for (c, v, ro), (b, n) in per.items() if ro == "trigger")
    cb = sum(b for (c, v, ro), (b, n) in per.items() if ro == "control")
    cn = sum(n for (c, v, ro), (b, n) in per.items() if ro == "control")
    print("  trigger %d/%d = %.1f%%   control %d/%d = %.1f%%"
          % (tb, tn, 100.0 * tb / tn if tn else float("nan"),
             cb, cn, 100.0 * cb / cn if cn else float("nan")))
    if tn and cn:
        print("  Fisher exact: p = %.3g" % fisher(tb, tn - tb, cb, cn - cb))
    print()

    print("=" * 78)
    print("WHAT THIS DOES NOT SHOW")
    print("=" * 78)
    print("  One day, four cells. It shows the trigger/control gap survives random")
    print("  interleaving, which the eight-reading series could not show. It does not")
    print("  show that a diagnosis expires, does not measure the state's time scale,")
    print("  and says nothing about the clean group's late leak on GAIA-096.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
