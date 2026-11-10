#!/usr/bin/env python3
"""Score the clock probe, and score it again under a stricter notion of "blank".

Why two scorings
================
The runner records `blank = not content.strip()`. Some replies come back as
little more than the markdown header the prompt asks for:
`##`, or `## 推理过`. Those are not answers -- a reader would call them empty --
but under the runner's rule they count as non-blank. If five of them happened to
land in one arm, that arm would look less blank for no substantive reason.

Reporting both is the point. The strict rule (content that is only a markdown
heading / only whitespace) is decided here, once, and applied to every arm. The
choice is made after seeing the data, so the strict number is the one to trust
only if it does not reverse the direction; if the two rules disagree, that
disagreement is itself the finding and goes in the write-up.

Usage
-----
  evals/score_clock_probe.py evals/out/blank_diag/probe_clock_20261110.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact

# Content that is *only* a markdown heading, bullets, or punctuation carries no
# answer. An answer of "42" is 2 characters and is kept, so length alone is not
# the rule -- what matters is whether any non-structural token survives.
_STRUCTURAL = re.compile(r"^[\s#*\-_=~`>|\d.\u3001\u3002\uff0c\uff1a;:,.\-]*$")


def is_structurally_empty(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if _STRUCTURAL.match(t):
        return True
    # "## 推理过" is a heading plus a verb with no answer; treat a heading whose
    # body is under 6 characters and contains no digit as no answer.
    if t.startswith("#") and len(t) < 8 and not re.search(r"\d", t):
        return True
    return False


def arm_table(rows, strict: bool):
    out = defaultdict(lambda: [0, 0, 0])       # blank, valid, failed
    for r in rows:
        arm = r["arm"]
        if r.get("error"):
            out[arm][2] += 1
            continue
        blank = bool(r["blank"]) or (
            strict and is_structurally_empty(r.get("content_preview", "")))
        out[arm][0] += int(blank)
        out[arm][1] += 1
    return out


def show(title, tab, arms):
    print(f"\n== {title}")
    print("  arm            blank / valid   rate")
    for a in arms:
        b, n, f = tab[a]
        print(f"  {a:<12s} {b:3d} / {n:<3d}      {100 * b / max(n, 1):5.1f}%"
              f"   ({f} failed)")
    pairs = [("live", "fixed_old"), ("fixed_today", "fixed_old"),
             ("live", "fixed_today")]
    for x, y in pairs:
        bx, nx, _ = tab[x]
        by, ny, _ = tab[y]
        if nx and ny:
            p = fisher_exact([[bx, nx - bx], [by, ny - by]])[1]
            print(f"    {x} vs {y}: Fisher p = {p:.4f}")


def main() -> int:
    path = Path(sys.argv[1])
    rows = json.loads(path.read_text())
    arms = ("live", "fixed_today", "fixed_old")
    print(f"{path.name}: {len(rows)} records")
    show("runner rule (blank = empty content)", arm_table(rows, False), arms)
    show("strict rule (heading-only content also counts as blank)",
         arm_table(rows, True), arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
