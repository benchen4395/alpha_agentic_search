#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-batch, per-question audit of the diagnostic contrast.

Table 10 (tab_gap) reports the contrast d = p_T - p_C between arm (i)
旧标签+证据 and its matched control arm (v) 新标签+证据, window by window,
with a Newcombe hybrid-score interval computed under an independent-Bernoulli
model.  This script produces the audit underneath it: for every window and
every question, the two counts, the per-question contrast, and the number of
calls behind each cell.

What the interval in Table 10 is
================================
Newcombe's hybrid score interval assumes each denominator is a set of
independent Bernoulli draws.  That assumption is known to be wrong here in at
least four ways, each documented in the paper:
  * repeated calls to the same question are not independent draws;
  * calls inside a batch share a serving state;
  * arms measured in the same batch share that state;
  * risk heterogeneity across dates and questions is large.
The interval is therefore *nominal*, not cluster-robust.  We do not compute a
cluster-robust interval: the number of independent units is at most three
questions times six windows, which cannot support a trustworthy variance
estimate at the boundary.  What we report instead is (a) the point contrast,
(b) its magnitude relative to the movement it has to detect, (c) the nominal
interval labelled as nominal, and (d) the per-question spread, which shows
whether the pooled contrast is carried by all questions or by one.

Output
======
  paper/tab_gap_cells.tex   per-question counts for every window
  stdout                    the same, plus per-window question-level spread
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals/out/blank_diag"
TRIGGER = "①旧标签+证据"
CONTROL = "⑤新标签+证据"
FIVE_DAYS = ("20261107", "20261109", "20261110", "20261111", "20261112")

WINDOWS = [
    ("five stable dates", "five"),
    ("11-13 B1", "b1"),
    ("11-13 B2", "b2"),
    ("11-13 B3", "b3"),
    ("11-13 repeats", "rep"),
    ("11-14", "d14"),
]


def sig(r: dict) -> bool:
    return (r.get("finish_reason") == "stop"
            and not (r.get("content_preview") or "").strip()
            and (r.get("reasoning_chars") or 0) == 0)


def load_files():
    out = {}
    for p in sorted(OUT.glob("batch_2026*.json")):
        if p.name.endswith(".meta.json"):
            continue
        out[p.name] = json.loads(p.read_text())
    return out


def window_names(files, key):
    if key == "five":
        return sorted(n for n in files
                      if n.split("_")[1] in FIVE_DAYS and "replicate" not in n)
    if key == "b1":
        return ["batch_20261113_B1.json"]
    if key == "b2":
        return ["batch_20261113_B2.json"]
    if key == "b3":
        return ["batch_20261113_B3.json"]
    if key == "rep":
        return sorted(n for n in files if "replicate" in n)
    return sorted(n for n in files if n.split("_")[1] == "20261114")


def collect(files):
    """Return {(window, question): [kt, nt, kc, nc]}."""
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for label, key in WINDOWS:
        for name in window_names(files, key):
            for r in files.get(name, []):
                if r.get("error") or "blank" not in r:
                    continue
                q = r.get("cid") or "?"
                v = r.get("variant")
                slot = cells[(label, q)]
                if v == TRIGGER:
                    slot[1] += 1
                    slot[0] += 1 if sig(r) else 0
                elif v == CONTROL:
                    slot[3] += 1
                    slot[2] += 1 if sig(r) else 0
    return cells


def main() -> int:
    files = load_files()
    cells = collect(files)
    by_window = defaultdict(list)
    for (label, q), (kt, nt, kc, nc) in cells.items():
        if nt == 0 and nc == 0:
            continue
        by_window[label].append((q, kt, nt, kc, nc))

    print("%-18s %-11s %-11s %-11s %7s" %
          ("window", "question", "arm (i)", "arm (v)", "d pp"))
    rows = []
    for label, _ in WINDOWS:
        qs = sorted(by_window.get(label, []))
        if not qs:
            continue
        for q, kt, nt, kc, nc in qs:
            d = 100 * (kt / nt - kc / nc) if nt and nc else float("nan")
            print("%-18s %-11s %-11s %-11s %+7.1f" %
                  (label, q, "%d/%d" % (kt, nt), "%d/%d" % (kc, nc), d))
        tr = [100 * (kt / nt - kc / nc) for _, kt, nt, kc, nc in qs if nt and nc]
        tot_t = sum(nt for _, _, nt, _, _ in qs)
        tot_c = sum(nc for _, _, _, _, nc in qs)
        print("%-18s %-11s %-11s %-11s %+7.1f   spread %+.1f..%+.1f over %d questions" %
              (label, "pooled", "%d" % sum(kt for _, kt, _, _, _ in qs),
               "%d" % sum(kc for _, _, _, kc, _ in qs),
               100 * (sum(kt for _, kt, _, _, _ in qs) / tot_t
                      - sum(kc for _, _, _, kc, _ in qs) / tot_c) if tot_t and tot_c else float("nan"),
               min(tr), max(tr), len(tr)))
        rows.append((label, qs, tot_t, tot_c))
        print()

    # Equal-weight sensitivity: mean of per-question contrasts in each window,
    # and for the five dates also the mean of the sixteen per-batch contrasts.
    def eqw(qs):
        per = [100 * (kt / nt - kc / nc) for _, kt, nt, kc, nc in qs if nt and nc]
        return sum(per) / len(per)
    batch_d = []
    for name in window_names(files, "five"):
        a = b = c = d = 0
        for r in files[name]:
            if r.get("error") or "blank" not in r:
                continue
            if r.get("variant") == TRIGGER:
                b += 1; a += sig(r)
            elif r.get("variant") == CONTROL:
                d += 1; c += sig(r)
        batch_d.append(100 * (a / b - c / d))
    eq_batch = sum(batch_d) / len(batch_d)
    print("five dates: equal weight over %d batches %+.1f (range %+.1f..%+.1f)"
          % (len(batch_d), eq_batch, min(batch_d), max(batch_d)))
    qnames = sorted({q for _, qs, _, _ in rows for q, *_ in qs})
    lines = [
        "%% GENERATED by evals/make_gap_audit.py -- do not edit by hand.",
        "%% Per-question counts behind Table~\\ref{tab:gap}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\caption{The counts behind Table~\\ref{tab:gap} by question: blanks over",
        "valid calls, arm~(i) then arm~(v). $\\bar d_{q}$ weights the three",
        "questions equally. On 11-07 the control ran three times per question and",
        "the trigger ten, hence the smaller control denominator on the five dates;",
        "weighting the sixteen five-date batches equally instead gives $%+.1f$" % eq_batch,
        "(range $%+.1f$ to $%+.1f$), so neither the repetition schedule nor the"
        % (min(batch_d), max(batch_d)),
        "pooling carries the contrast.}" ,
        "\\label{tab:gapcells}",
        "\\begin{tabular}{@{}l" + "c" * len(qnames) + "r@{}}",
        "\\toprule",
        "Window & " + " & ".join(q.replace("GAIA-", "Q") for q in qnames)
        + " & $\\bar d_{q}$ \\\\",
        "\\midrule",
    ]
    for label, qs, _, _ in rows:
        cell = {q: "%d/%d, %d/%d" % (kt, nt, kc, nc) for q, kt, nt, kc, nc in qs}
        lines.append("    %s & %s & $%+.1f$ \\\\" % (
            label, " & ".join(cell.get(q, "--") for q in qnames), eqw(qs)))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (ROOT / "paper/tab_gap_cells.tex").write_text("\n".join(lines))
    print("wrote paper/tab_gap_cells.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
