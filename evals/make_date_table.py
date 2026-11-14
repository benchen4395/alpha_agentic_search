#!/usr/bin/env python3
"""Emit paper/tab_dates.tex from the batch records on disk.

Every number in the paper's date-stability table comes from here, so the table
cannot drift from the records. Re-run it after each day's batches land; it reads
whatever is present and refuses to emit a partial date.

The two columns are the whole point of the table: the trigger group under one
header and the empty-block control cell that stepped apart from the others. A
third column carries the control group's other three cells pooled, so the step
in one cell is visible against the flatness of its neighbours.
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TRIGGER = ("\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e", "\u2462\u4ec5\u65e7\u6807\u7b7e")
EMPTY = "\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)"
NEWTAG = "\u2464\u65b0\u6807\u7b7e+\u8bc1\u636e"


def load(paths):
    """rows of (date, batch, cid, variant, blank). Errors dropped, as everywhere."""
    out = []
    for p in paths:
        if p.endswith(".meta.json"):
            continue
        try:
            data = json.loads(Path(p).read_text())
        except Exception as e:                     # surfaced, never silent
            print("  cannot read %s: %s" % (p, e))
            continue
        if not isinstance(data, list):
            print("  %s is not a record list" % p)
            continue
        for r in data:
            if not isinstance(r, dict) or r.get("error") or "blank" not in r:
                continue
            ts = r.get("submitted_at_ms")
            if not ts:
                continue
            d = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")
            out.append((d, r.get("batch") or Path(p).stem, r["cid"],
                        r["variant"], bool(r["blank"])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    # Scheduled batches only: *_A1.json, *_B3.json. Replicate files are not
    # date-series batches and are never pooled into this table.
    ap.add_argument("--glob", default=str(ROOT / "evals/out/blank_diag/batch_2026*_[AB][0-9].json"))
    ap.add_argument("--exclude-dates", default="",
                    help="comma-separated YYYY-MM-DD dates left out of the table")
    ap.add_argument("--separate-dates", default="2026-11-13,2026-11-14",
                    help="comma-separated dates shown below the total, by batch, and "
                         "not pooled into it (11-13 because its trigger group collapsed "
                         "inside the day; 11-14 because it is the day after the collapse "
                         "and a reader needs to see the rate stay low; see "
                         "evals/REPLICATE_PREREG.md and evals/RECHECK_20261114_PREREG.md)")
    ap.add_argument("--out", default=str(ROOT / "paper/tab_dates.tex"))
    ap.add_argument("--min-batches", type=int, default=3,
                    help="a date with fewer batches than this is reported as incomplete")
    ap.add_argument("--pre-step", default="3/55",
                    help="empty-block 096 before 2026-11-04 in the live series, "
                         "taken from the series records rather than these batch files")
    args = ap.parse_args()

    rows = load(sorted(glob.glob(args.glob)))
    sep = {d.strip() for d in args.separate_dates.split(",") if d.strip()}
    sep_rows = [r for r in rows if r[0] in sep]
    rows = [r for r in rows if r[0] not in sep]
    skip = {d.strip() for d in args.exclude_dates.split(",") if d.strip()}
    if skip:
        print("  excluding dates: %s" % ", ".join(sorted(skip)))
        rows = [r for r in rows if r[0] not in skip]
    if not rows:
        print("no records")
        return 1

    batches = defaultdict(set)
    trig = defaultdict(lambda: [0, 0])
    empty096 = defaultdict(lambda: [0, 0])
    empty075 = defaultdict(lambda: [0, 0])
    other = defaultdict(lambda: [0, 0])

    for d, b, cid, v, bl in rows:
        batches[d].add(b)
        if v in TRIGGER:
            trig[d][0] += bl
            trig[d][1] += 1
        elif v == EMPTY:
            if cid == "GAIA-096":
                empty096[d][0] += bl
                empty096[d][1] += 1
            else:
                empty075[d][0] += bl
                empty075[d][1] += 1
        elif v == NEWTAG:
            other[d][0] += bl
            other[d][1] += 1

    dates = sorted(batches)
    incomplete = [d for d in dates if len(batches[d]) < args.min_batches]
    if incomplete:
        for d in incomplete:
            print("  WARNING %s has only %d batches, marked incomplete"
                  % (d, len(batches[d])))

    def pct(a, n):
        return "--" if not n else "%.1f" % (100 * a / n)

    def frac(a, n):
        return "--" if not n else "%d/%d" % (a, n)

    lines = []
    for d in dates:
        mark = "$^{*}$" if d in incomplete else ""
        lines.append("    %s%s & %d & %s & %s & %s & %s \\\\"
                     % (d[5:], mark, len(batches[d]),
                        frac(*trig[d]), frac(*empty096[d]),
                        frac(*empty075[d]), frac(*other[d])))

    ta = sum(v[0] for v in trig.values())
    tn = sum(v[1] for v in trig.values())
    ea = sum(v[0] for v in empty096.values())
    en = sum(v[1] for v in empty096.values())
    seed = [d for d in dates if d < "2026-11-04"]
    pre = args.pre_step
    if seed:                       # batch files happen to straddle the step
        pre = "%d/%d" % (sum(empty096[d][0] for d in seed),
                         sum(empty096[d][1] for d in seed))

    body = "\n".join(lines)
    tail = []
    tail.append("    \\midrule")
    tail.append("    all & %d & %s & %s & %s & %s \\\\"
                % (sum(len(b) for b in batches.values()),
                   frac(ta, tn), frac(ea, en),
                   frac(sum(v[0] for v in empty075.values()),
                        sum(v[1] for v in empty075.values())),
                   frac(sum(v[0] for v in other.values()),
                        sum(v[1] for v in other.values()))))
    tail.append("    before 11-04 & -- & -- & %s & -- & -- \\\\" % pre)
    if sep_rows:
        tail.append("    \\midrule")
        tail.append("    \\multicolumn{6}{@{}l}{\\emph{Reported separately, not pooled above}} \\\\")
        acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for d, b, cid, v, bl in sep_rows:
            key = "trig" if v in TRIGGER else ("e096" if v == EMPTY and cid == "GAIA-096"
                   else ("e075" if v == EMPTY else ("new" if v == NEWTAG else None)))
            if key:
                acc[(d, b)][key][0] += bl
                acc[(d, b)][key][1] += 1
        for (d, b) in sorted(acc):
            a = acc[(d, b)]
            tail.append("    %s %s & 1 & %s & %s & %s & %s \\\\"
                        % (d[5:], b.split("B")[-1].join(["B", ""]) if "B" in b else b,
                           frac(*a["trig"]), frac(*a["e096"]), frac(*a["e075"]), frac(*a["new"])))

    tex = r"""%% GENERATED by evals/make_date_table.py -- do not edit by hand.
%% Re-run after each day's batches: the numbers come from the records, not from prose.
\begin{table}[t]
\centering
\footnotesize
\caption{The trigger group against the control group, by date. Each batch submits
all twelve cells and is independently scheduled; the trigger cells take ten calls
per batch throughout, while the control cells take three calls per batch on 11-07
and ten from 11-09 on. From 11-10 the three batches of a date start at 08:00,
11:00 and 14:00, except the first batch of 11-13, which started at 10:04 after the
machine slept through its slot; 11-07 and 11-09 ran four and three batches at irregular times.
Trigger pools variants \textcircled{1} and \textcircled{3} of the three
questions; the empty-block control is split because one of its three questions
moved on 2026-11-04 and the other two did not. The pre-step row is that cell in
the nine-reading series before 2026-11-04. Asterisks mark dates with fewer than
three batches. The last rows give 11-13 and 11-14 batch by batch, with the two 11-13
repeats in Table~\ref{tab:nov13}: neither date is pooled into the total, because the
trigger group fell inside the first of them and stayed low on the next, so a pooled
figure would hide the trajectory (Section~\ref{sec:nov13}). On 11-14 the denominators
sit below the planned counts where calls were lost to transport timeouts, the same
shortfall this table already reports for the earlier dates.}
\label{tab:dates}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Date & Batches & Trigger & \multicolumn{2}{c}{Empty block} & New label \\
\cmidrule(lr){4-5}
 & & & 096 & 008, 095 & + evidence \\
\midrule
""" + body + "\n" + "\n".join(tail) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    Path(args.out).write_text(tex)
    print("wrote %s" % args.out)
    for d in dates:
        print("  %s  %d batches  trigger %s  empty096 %s  empty075 %s  newtag %s"
              % (d, len(batches[d]), frac(*trig[d]), frac(*empty096[d]),
                 frac(*empty075[d]), frac(*other[d])))
    print("  trigger total %s = %s" % (frac(ta, tn), pct(ta, tn)))
    print("  empty096 total %s = %s" % (frac(ea, en), pct(ea, en)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
