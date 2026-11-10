#!/usr/bin/env python3
"""Score round 2 of the clock probe exactly as evals/PROBE_CLOCK_PREREG.md says.

The analysis order is fixed in the pre-registration, so this script does not get
to choose what to emphasise after reading the numbers. It emits, in order:

  1. the primary comparison (GAIA-096 moving vs frozen_old), both blank rules;
  2. the secondary family of six with Holm correction;
  3. the dose curve as a table with Wilson intervals, with no trend test,
     because at 20 calls per point a trend test would mostly measure noise.

Usage
-----
  evals/score_clock_round2.py evals/out/blank_diag/probe_clock_r2_20261110.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

_STRUCTURAL = re.compile(r"^[\s#*\-_=~`>|\d.\u3001\u3002\uff0c\uff1a;:,.\-]*$")


def strict_blank(r) -> bool:
    """A reply that is only a heading or punctuation carries no answer."""
    if r.get("blank"):
        return True
    t = (r.get("content_preview") or "").strip()
    if not t:
        return True
    if _STRUCTURAL.match(t):
        return True
    if t.startswith("#") and len(t) < 8 and not re.search(r"\d", t):
        return True
    return False


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rates(rows, rule):
    tab = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["cid"], r["arm"])
        if r.get("error"):
            tab[k][2] += 1
            continue
        b = strict_blank(r) if rule == "strict" else bool(r["blank"])
        tab[k][0] += int(b)
        tab[k][1] += 1
    return tab


def cell_arm(tab, cid, arm):
    b, n, _f = tab[(cid, arm)]
    return b, n


def fisher_row(tab, cid, a, b_arm):
    ka, na = cell_arm(tab, cid, a)
    kb, nb = cell_arm(tab, cid, b_arm)
    if not na or not nb:
        return float("nan")
    return fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]


def holm(pvals):
    """Holm-Bonferroni. Returns adjusted p in the input order."""
    idx = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def main() -> int:
    path = Path(sys.argv[1])
    rows = json.loads(path.read_text())
    print(f"{path.name}: {len(rows)} records")
    cids = sorted({r["cid"] for r in rows})

    for rule in ("runner", "strict"):
        tab = rates(rows, rule)
        title = ("runner rule (blank = empty content)" if rule == "runner"
                 else "strict rule (heading-only content also blank)")
        print(f"\n{'=' * 72}\n{title}")
        print("  blank / valid per cell and arm")
        for cid in cids:
            for arm in ("moving", "frozen_now", "frozen_old",
                        "frozen_2026-10-14", "frozen_2026-11-03",
                        "frozen_2026-11-07"):
                if (cid, arm) not in tab:
                    continue
                b, n, f = tab[(cid, arm)]
                lo, hi = wilson(b, n)
                print(f"    {cid:<9s} {arm:<18s} {b:3d}/{n:<3d} = {100 * b / max(n, 1):5.1f}%"
                      f"  [{100 * lo:4.1f}, {100 * hi:5.1f}]  ({f} failed)")

        print("\n  PRIMARY: GAIA-096 moving vs frozen_old")
        p = fisher_row(tab, "GAIA-096", "moving", "frozen_old")
        print(f"    Fisher exact p = {p:.4f}   (no correction; single test)")

        print("\n  SECONDARY family of six, Holm corrected")
        fam = [("GAIA-096", "moving", "frozen_now"),
               ("GAIA-096", "frozen_now", "frozen_old"),
               ("GAIA-095", "moving", "frozen_old"),
               ("GAIA-095", "moving", "frozen_now"),
               ("GAIA-008", "moving", "frozen_old"),
               ("GAIA-008", "moving", "frozen_now")]
        raw = [fisher_row(tab, c, a, b) for c, a, b in fam]
        adj = holm(raw)
        for (c, a, b), pr, pa in zip(fam, raw, adj):
            print(f"    {c} {a} vs {b}: p = {pr:.4f}   Holm = {pa:.4f}")

        print("\n  dose curve, GAIA-096, descriptive only")
        pts = [("frozen_2026-10-14", "2026-10-14"), ("frozen_old", "2026-10-27"),
               ("frozen_2026-11-03", "2026-11-03"),
               ("frozen_2026-11-07", "2026-11-07"),
               ("frozen_now", "2026-11-10")]
        for arm, label in pts:
            b, n = cell_arm(tab, "GAIA-096", arm)
            if not n:
                continue
            lo, hi = wilson(b, n)
            print(f"    {label}  {b:3d}/{n:<3d} = {100 * b / n:5.1f}%"
                  f"  [{100 * lo:4.1f}, {100 * hi:5.1f}]")

    mv = [r for r in rows if r["arm"] == "moving" and not r.get("error")]
    print(f"\nmoving arm sent {len({r['prompt_sha256'] for r in mv})} distinct "
          f"prompts over {len(mv)} calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
