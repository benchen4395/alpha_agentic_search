#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The trigger-minus-matched-control gap, window by window.

The paper's central quantity is a diagnostic contrast: an arm whose delimiter
carries the fault phenotype versus a matched arm where only the delimiter
differs.  The matched pair in the dated batches is:

  (i)  旧标签+证据   (trigger)
  (v)  新标签+证据   (matched control, same evidence block, replacement delimiter)

Arm (iii) 仅旧标签 has no matched control in the dated batches (⑥ 仅新标签
was not run there), so it is not included in this table; the existing nine-
reading per-cell tests cover it.

Statistic
=========
The risk difference d = p_T - p_C on each window's own valid calls.  The
interval is Newcombe's hybrid score interval (method 10 of Newcombe 1998),
which keeps coverage near the boundaries — relevant because the trigger rate
sits at 100 percent in stable windows.

What the number is and is not
==============================
d is a contrast between two arms measured in the same window. It is *not* an
identified causal effect: the arms differ in delimiter construction only,
the batches are not randomly assigned across windows.  What it measures is how
far apart the matched arms read, which is exactly what a user of the original
diagnosis relies on when inferring that an empty body reflects the delimiter
condition rather than the base rate.  A window whose interval contains zero is
one where that inference has no support at that denominator.

Windows
=======
Five stable dates (16 scheduled batches), then the three scheduled 11-13
batches individually (B1, B2, B3), the two result-triggered replicates shown
separately, and the three 11-14 batches pooled.

Output
======
  paper/tab_gap.tex   the LaTeX table
  stdout              the same numbers as text
"""
from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "evals/out/blank_diag"
TRIGGER = "①旧标签+证据"
CONTROL = "⑤新标签+证据"          # matched: same evidence block, replacement delimiter
FIVE_DAYS = ("20261107", "20261109", "20261110", "20261111", "20261112")
Z = norm.ppf(0.975)


def sig(r: dict) -> bool:
    return (r.get("finish_reason") == "stop"
            and not (r.get("content_preview") or "").strip()
            and (r.get("reasoning_chars") or 0) == 0)


def score_ci(k: int, n: int):
    """Wilson score interval for one proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / d
    half = Z * ((p * (1 - p) / n + Z * Z / (4 * n * n)) ** 0.5) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1: int, n1: int, k2: int, n2: int):
    """Newcombe hybrid score interval for p1 - p2 (method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = score_ci(k1, n1)
    l2, u2 = score_ci(k2, n2)
    d = p1 - p2
    lo = d - ((p1 - l1) ** 2 + (u2 - p2) ** 2) ** 0.5
    hi = d + ((u1 - p1) ** 2 + (p2 - l2) ** 2) ** 0.5
    return max(-1.0, lo), min(1.0, hi)


def load_files():
    out = {}
    for p in sorted(OUT.glob("batch_2026*.json")):
        if p.name.endswith(".meta.json"):
            continue
        out[p.name] = json.loads(p.read_text())
    return out


def tally(files, names):
    """Return (trigger blanks, trigger total, control blanks, control total)."""
    a = b = c = d = 0
    for n in names:
        for r in files.get(n, []):
            if r.get("error") or "blank" not in r:
                continue
            v = r.get("variant")
            if v == TRIGGER:
                b += 1
                a += 1 if sig(r) else 0
            elif v == CONTROL:
                d += 1
                c += 1 if sig(r) else 0
    return a, b, c, d


WINDOWS = [
    ("five stable dates", "16", "five"),
    ("11-13 B1",          "1",  "b1"),
    ("11-13 B2",          "1",  "b2"),
    ("11-13 B3",          "1",  "b3"),
    ("11-13 repeats",     "2",  "rep"),
    ("11-14",             "3",  "d14"),
]


def collect(files):
    rows = []
    for label, nb, key in WINDOWS:
        if key == "five":
            names = [n for n in files if n.split("_")[1] in FIVE_DAYS
                     and "replicate" not in n]
        elif key == "b1":
            names = ["batch_20261113_B1.json"]
        elif key == "b2":
            names = ["batch_20261113_B2.json"]
        elif key == "b3":
            names = ["batch_20261113_B3.json"]
        elif key == "rep":
            names = [n for n in files if "replicate" in n]
        else:
            names = [n for n in files if n.split("_")[1] == "20261114"]
        a, b, c, d = tally(files, sorted(names))
        if b == 0 or d == 0:
            continue
        lo, hi = newcombe(a, b, c, d)
        rows.append(dict(label=label, batches=nb, kt=a, nt=b, kc=c, nc=d,
                         gap=100 * (a / b - c / d), lo=100 * lo, hi=100 * hi,
                         trig=100 * a / b, ctrl=100 * c / d))
    return rows


def main() -> int:
    rows = collect(load_files())
    print("%-18s %-6s %-13s %-13s %7s  %s" %
          ("window", "batch", "trigger (i)", "control (v)", "gap pp", "Newcombe 95%"))
    for r in rows:
        print("%-18s %-6s %-13s %-13s %7.1f  [%.1f, %.1f]" % (
            r["label"], r["batches"],
            "%d/%d (%.1f)" % (r["kt"], r["nt"], r["trig"]),
            "%d/%d (%.1f)" % (r["kc"], r["nc"], r["ctrl"]),
            r["gap"], r["lo"], r["hi"]))

    lines = [
        "%% GENERATED by evals/make_gap_table.py -- do not edit by hand.",
        "%% d = p_T - p_C, Newcombe hybrid-score 95%% interval.",
        "%% Trigger = arm (i) 旧标签+证据; Control = arm (v) 新标签+证据 (matched:",
        "%% same evidence block, replacement delimiter only).",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Diagnostic contrast $d = p_T - p_C$ between the trigger arm~(i)",
        "and its matched control arm~(v) in each window. The two arms share the",
        "same evidence block and differ only in the delimiter; $d$ measures how",
        "far apart they read in the same window. The interval is Newcombe's",
        "hybrid-score $95$ percent interval and is \\emph{nominal} here: it assumes",
        "independent calls within a denominator, whereas repeated calls to one",
        "question, calls within a batch, and the two arms in the same batch share",
        "state, and risk is heterogeneous across dates and questions. The data have",
        "repeated structure within questions and shared structure across batches and",
        "services, leaving too few independent units to estimate cluster-robust",
        "uncertainty reliably, so no such interval is reported. The first row pools the sixteen scheduled batches",
        "of the five stable dates; the 11-13 batches are shown individually because",
        "the trigger rate moved within that date; the repeats are shown apart from",
        "the three scheduled batches for the reason in Section~\\ref{sec:dates}.",
        "An interval containing zero means the contrast is not resolvable at that",
        "denominator, not that it is absent. Arm~(iii) has no matched control in the dated batches",
        "(arm~(vi) was not run there) and is not included here; its per-cell",
        "tests appear in Table~\\ref{tab:audit}.}",
        "\\label{tab:gap}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Window & Trigger (i) & Control (v) & $d$ (pp) & $95\\%$ interval \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(rows):
        if i == 1:
            lines.append("\\midrule")
        lines.append("    %s & %d/%d & %d/%d & %+.1f & $[%+.1f,\\ %+.1f]$ \\\\"
                     % (r["label"], r["kt"], r["nt"], r["kc"], r["nc"],
                        r["gap"], r["lo"], r["hi"]))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (ROOT / "paper/tab_gap.tex").write_text("\n".join(lines))
    print("\nwrote paper/tab_gap.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
