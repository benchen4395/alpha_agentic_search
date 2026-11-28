#!/usr/bin/env python3
"""Score round 3 exactly as evals/PROBE_CLOCK_PREREG.md fixed it.

Primary: GAIA-096 under variant (i), live against frozen_stable, one test, no
correction, reported under both the runner rule and the strict rule.
Secondary: the remaining five cell-variant pairs, Holm-corrected as one family.
Pooled: all three questions under each variant, summary only, no test.

Strict rule: a reply whose body is only "##" also counts as blank. Round 1's
pre-registration records that this rule can change a verdict, so both are
printed for the primary comparison and never only one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.run_batch_variance import TRIGGER  # noqa: E402

OUT = ROOT / "evals/out/blank_diag"
V_I, V_III = TRIGGER
CELLS = ("GAIA-008", "GAIA-095", "GAIA-096")
ARMS = ("live", "frozen_stable")
PRIMARY = ("GAIA-096", V_I)


def load(name):
    return json.loads((OUT / name).read_text())


def runner_blank(r):
    return bool(r.get("blank"))


def strict_blank(r):
    body = (r.get("content_preview") or "").strip()
    return bool(r.get("blank")) or body == "##"


def count(rows, rule):
    return sum(1 for r in rows if rule(r))


def ci_diff(a1, n1, a2, n2):
    """Newcombe hybrid score interval for the difference, in points."""
    import math
    p1, p2 = a1 / n1, a2 / n2
    d = p1 - p2

    def wilson(p, n):
        z = 1.959963985
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return c - h, c + h

    l1, u1 = wilson(p1, n1)
    l2, u2 = wilson(p2, n2)
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return 100 * lo, 100 * hi


def pair(rows, cid, variant, rule):
    a = [r for r in rows if r["cid"] == cid and r["variant"] == variant
         and r["arm"] == "live" and not r.get("error")]
    b = [r for r in rows if r["cid"] == cid and r["variant"] == variant
         and r["arm"] == "frozen_stable" and not r.get("error")]
    a1, b1 = count(a, rule), count(b, rule)
    if not a or not b:
        return None
    p = fisher_exact([[a1, len(a) - a1], [b1, len(b) - b1]])[1]
    lo, hi = ci_diff(a1, len(a), b1, len(b))
    return dict(n_live=len(a), live=a1, n_frozen=len(b), frozen=b1,
                p=p, lo=lo, hi=hi)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, adj, run = len(ps), [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "probe_clock_r3_20261128.json"
    rows = [r for r in load(name) if not r.get("error")]
    dropped = len(load(name)) - len(rows)
    print("%s: %d valid records, %d transport failures excluded\n"
          % (name, len(rows), dropped))

    for label, rule in (("runner", runner_blank), ("strict", strict_blank)):
        print("== %s rule: per cell-variant ==" % label)
        for cid in CELLS:
            for v, tag in ((V_I, "i"), (V_III, "iii")):
                r = pair(rows, cid, v, rule)
                if r is None:
                    print("  %-8s %-4s no data" % (cid, tag))
                    continue
                print("  %-8s %-4s live %2d/%-2d = %5.1f%%   frozen %2d/%-2d = %5.1f%%"
                      "   diff %+6.1f [%+6.1f, %+6.1f]  p=%.3g"
                      % (cid, tag, r["live"], r["n_live"],
                         100 * r["live"] / r["n_live"], r["frozen"], r["n_frozen"],
                         100 * r["frozen"] / r["n_frozen"],
                         100 * (r["live"] / r["n_live"] - r["frozen"] / r["n_frozen"]),
                         r["lo"], r["hi"], r["p"]))
        print()

    # Primary comparison, both rules, no correction.
    print("== PRIMARY (pre-registered): GAIA-096 under (i), live vs frozen_stable ==")
    for label, rule in (("runner", runner_blank), ("strict", strict_blank)):
        r = pair(rows, PRIMARY[0], PRIMARY[1], rule)
        print("  %-6s live %d/%d = %.1f%%   frozen %d/%d = %.1f%%   Fisher p = %.3f"
              "   95%% CI on the difference %+.1f to %+.1f points"
              % (label, r["live"], r["n_live"], 100 * r["live"] / r["n_live"],
                 r["frozen"], r["n_frozen"],
                 100 * r["frozen"] / r["n_frozen"], r["p"], r["lo"], r["hi"]))

    # Secondary family: the other five, Holm over six as the prereg says.
    print("\n== SECONDARY family (6 tests, Holm) ==")
    keys = [(c, v) for c in CELLS for v in (V_I, V_III)]
    ps = [pair(rows, c, v, runner_blank)["p"] for (c, v) in keys]
    adj = holm(ps)
    for (c, v), p, a in zip(keys, ps, adj):
        tag = "i" if v == V_I else "iii"
        r = pair(rows, c, v, runner_blank)
        print("  %-8s %-4s p=%.3f  Holm p=%.3f   (%d/%d vs %d/%d)"
              % (c, tag, p, a, r["live"], r["n_live"], r["frozen"], r["n_frozen"]))

    # Pooled summary, no test.
    print("\n== POOLED (summary, not a test) ==")
    for v, tag in ((V_I, "i"), (V_III, "iii")):
        a = [r for r in rows if r["variant"] == v and r["arm"] == "live"]
        b = [r for r in rows if r["variant"] == v and r["arm"] == "frozen_stable"]
        a1, b1 = count(a, runner_blank), count(b, runner_blank)
        lo, hi = ci_diff(a1, len(a), b1, len(b))
        print("  %-4s live %3d/%-3d = %5.1f%%   frozen %3d/%-3d = %5.1f%%"
              "   diff %+6.1f [%+6.1f, %+6.1f]"
              % (tag, a1, len(a), 100 * a1 / len(a), b1, len(b),
                 100 * b1 / len(b),
                 100 * (a1 / len(a) - b1 / len(b)), lo, hi))

    # The substantive question: does freezing restore the pre-collapse rate?
    print("\n== Does the frozen date restore blanking? ==")
    a = [r for r in rows if r["arm"] == "frozen_stable"]
    b = [r for r in rows if r["arm"] == "live"]
    a1, b1 = count(a, runner_blank), count(b, runner_blank)
    p = fisher_exact([[a1, len(a) - a1], [b1, len(b) - b1]])[1]
    print("  frozen_stable %d/%d = %.1f%%   live %d/%d = %.1f%%   Fisher p = %.3g"
          % (a1, len(a), 100 * a1 / len(a), b1, len(b), 100 * b1 / len(b), p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
