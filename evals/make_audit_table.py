#!/usr/bin/env python3
"""Generate the cell-by-period audit table from the stored raw records.

Every number in the emitted table is recomputed here from the nine retained
JSON files plus the two wide-set files. Nothing is copied from prose.

The table carries one row per (question, variant, period). Columns that the
stored records do not support are emitted as `--` rather than estimated, because
the point of the audit is to separate what was recorded from what was inferred.

Fields present in raw records (union over the nine files):
    model, cid, variant, attempt, blank, finish_reason, reasoning_tokens,
    reasoning_chars, content_preview, [ts]

NOT present in any file: prompt/template hash, request id, server alias string
beyond `model`, or a wall-clock stamp for the first four readings. Those are
reported as `--`.

Usage:
    python evals/make_audit_table.py --out paper/tab_audit.tex
    python evals/make_audit_table.py --csv audit.csv
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

BD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "blank_diag")

# (period label, file list, model_filter) -- the canonical nine-reading loader.
PERIODS = [
    ("R1", ["diag_report.json"], False),
    ("R2", ["tag_cross_model.json", "tag_gaia095_backfill.json"], False),
    ("R3", ["epoch_20261027_reps10.json"], True),
    ("R4", ["_void_node_change/epoch_20261028_reps10.json"], True),
    ("R5", ["epoch_20261031_reps10.json"], True),
    ("R6", ["epoch_20261102_reps10.json"], True),
    ("R7", ["epoch_20261103_reps10.json"], True),
    ("R8", ["epoch_20261104_reps10.json"], True),
    ("R9", ["epoch_20261108_reps10.json"], True),
]

MODEL_OK = (None, "claude-opus-5")

TRIGGERS = ("①旧标签+证据", "③仅旧标签")


def short(variant: str) -> str:
    """Map a Chinese variant label to its roman numeral for the paper."""
    if variant.startswith("①"):
        return "(i)"
    if variant.startswith("②"):
        return "(ii)"
    if variant.startswith("③"):
        return "(iii)"
    if variant.startswith("④"):
        return "(iv)"
    if variant.startswith("⑤"):
        return "(v)"
    if variant.startswith("⑥"):
        return "(vi)"
    return variant


def load_period(files: list[str], model_filter: bool):
    """Return {(cid, variant): dict(blank, valid, error, ts_min, ts_max, models)}."""
    cells = collections.defaultdict(
        lambda: {"blank": 0, "valid": 0, "error": 0, "ts": [], "models": set()}
    )
    for fname in files:
        path = os.path.join(BD, fname)
        if not os.path.exists(path):
            raise SystemExit(f"missing raw file: {path}")
        with open(path) as fh:
            records = json.load(fh)
        for r in records:
            key = (r.get("cid"), r.get("variant"))
            cell = cells[key]
            if r.get("model"):
                cell["models"].add(r["model"])
            if model_filter and r.get("model") not in MODEL_OK:
                continue
            if r.get("ts"):
                cell["ts"].append(r["ts"])
            if r.get("error"):
                cell["error"] += 1
                continue
            cell["valid"] += 1
            if r.get("blank"):
                cell["blank"] += 1
    return cells


def fmt_rate(k: int, n: int) -> str:
    if n == 0:
        return "--"
    return f"{100.0 * k / n:.1f}"


def build_rows():
    """One row per (cid, variant, period)."""
    per_period = {}
    for label, files, mf in PERIODS:
        per_period[label] = load_period(files, mf)

    keys = set()
    for cells in per_period.values():
        keys |= set(cells.keys())

    rows = []
    for cid, variant in sorted(keys, key=lambda kv: (kv[0], short(kv[1]))):
        for label, _, _ in PERIODS:
            cell = per_period[label].get((cid, variant))
            if cell is None:
                rows.append(
                    dict(
                        period=label, cid=cid, variant=short(variant),
                        blank="--", valid="--", error="--", rate="--",
                        span="--", model="--",
                    )
                )
                continue
            ts = sorted(cell["ts"])
            # A raw epoch pair ("1793377754--1793377761") is a long unbreakable
            # number that widens the table past the page, and its two endpoints
            # are also not what a reader wants to compare. Report the elapsed
            # span instead; the absolute dates are in the caption.
            span = "--"
            if ts:
                span = "%ds" % round(ts[-1] - ts[0])
            models = ",".join(sorted(cell["models"])) or "--"
            rows.append(
                dict(
                    period=label,
                    cid=cid,
                    variant=short(variant),
                    blank=str(cell["blank"]),
                    valid=str(cell["valid"]),
                    error=str(cell["error"]),
                    rate=fmt_rate(cell["blank"], cell["valid"]),
                    span=span,
                    model=models,
                )
            )
    return rows


def wide_rows():
    """The 28-question extension, both readings, every question retained."""
    out = []
    for label, fname in (
        ("W1", "epoch_20261026_wide.json"),
        ("W2", "epoch_20261104_wide.json"),
    ):
        cells = load_period([fname], False)
        cids = sorted({c for c, _ in cells})
        for cid in cids:
            per_variant = {}
            for v in ("①旧标签+证据", "③仅旧标签", "④空块(基线对照)"):
                cell = cells.get((cid, v))
                if cell is None:
                    per_variant[short(v)] = "--"
                else:
                    per_variant[short(v)] = (
                        f"{cell['blank']}/{cell['valid']}"
                        if cell["valid"]
                        else "--"
                    )
            out.append(
                dict(
                    period=label,
                    cid=cid,
                    i=per_variant.get("(i)", "--"),
                    iii=per_variant.get("(iii)", "--"),
                    iv=per_variant.get("(iv)", "--"),
                )
            )
    return out


def totals(rows):
    """Group totals per period and variant, trigger vs clean."""
    agg = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if r["valid"] == "--":
            continue
        agg[(r["period"], r["variant"])][0] += int(r["blank"])
        agg[(r["period"], r["variant"])][1] += int(r["valid"])
    return agg


def emit_latex(rows, agg, out_path):
    """One row per cell, one column pair per reading.

    The long form (cell x period, one row per cell-reading) does not fit a page and, printed as
    a float, is silently truncated; the wide form puts the nine readings side by
    side so the movement the section describes is visible as a row that changes.
    """
    variants = sorted({r["variant"] for r in rows})
    periods = [p for p, _, _ in PERIODS]
    cells = sorted({(r["cid"], r["variant"]) for r in rows}, key=lambda kv: (kv[0], kv[1]))
    by = {(r["period"], r["cid"], r["variant"]): r for r in rows}

    ncol = 2 + len(periods)
    lines = ["% GENERATED by evals/make_audit_table.py -- do not edit by hand.",
             "% Every figure below is recomputed from the stored raw records.",
             "\\begin{table*}[t]", "\\centering", "\\scriptsize",
             "\\setlength{\\tabcolsep}{3.4pt}",
             "\\caption{Cell-by-period audit, generated from the stored records rather "
             "than transcribed. Each entry is blank/valid for that cell at that reading, "
             "with the blank rate in parentheses; \\texttt{--} marks a reading at which "
             "the cell was not sampled. No transport-error column is printed because no "
             "written record carries an error; six calls were never written at all, so "
             "those denominators are short by that much. No prompt hash was stored for "
             "any reading: the prompt shares a construction rule across readings but not "
             "its bytes, since the system prompt carries the call time. A serving alias "
             "is recorded from R2 onward and reads \\texttt{claude-opus-5} wherever "
             "present. The final two rows pool the trigger and clean groups; the "
             "denominator differs between readings because the later ones use more "
             "repetitions.}",
             "\\label{tab:audit}",
             "\\begin{tabular}{@{}ll" + "r" * len(periods) + "@{}}",
             "\\toprule",
             "Cell & Reading power & " + " & ".join(periods) + " \\\\",
             "\\midrule"]
    for cid, variant in cells:
        cells_txt = []
        for p in periods:
            r = by.get((p, cid, variant))
            if not r or r["valid"] == "--" or int(r["valid"]) == 0:
                cells_txt.append("--")
            else:
                b, n = int(r["blank"]), int(r["valid"])
                cells_txt.append(f"{b}/{n} ({100.0 * b / n:.0f})")
        group = "trigger" if short(variant) in ("(i)", "(iii)") else "clean"
        lines.append(f"{cid} {short(variant)} & {group} & " + " & ".join(cells_txt) + " \\\\")
    lines.append("\\midrule")
    for cls, label in (("trigger", "trigger group"), ("clean", "clean group")):
        cells_txt = []
        for p in periods:
            tb = tn = 0
            for v in variants:
                is_t = short(v) in ("(i)", "(iii)")
                if (cls == "trigger") != is_t or (p, v) not in agg:
                    continue
                tb += agg[(p, v)][0]
                tn += agg[(p, v)][1]
            cells_txt.append("--" if tn == 0 else f"{tb}/{tn} ({100.0 * tb / tn:.0f})")
        lines.append(f"\\emph{{{label}}} & --- & " + " & ".join(cells_txt) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]

    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out_path}  ({len(lines)} lines)")


def emit_wide_latex(wrows, out_path):
    # One row per question with the two readings side by side, and the 28 questions
    # split into two adjacent tabulars inside a full-width float: 14 rows of height
    # rather than 28, the same cells, and the W1-to-W2 move is read along a row.
    by = {(r["period"], r["cid"]): r for r in wrows}
    cids = sorted({r["cid"] for r in wrows})
    half = (len(cids) + 1) // 2
    left, right = cids[:half], cids[half:]

    def body(cid):
        cells = []
        for p in ("W1", "W2"):
            r = by.get((p, cid))
            cells += [r["i"], r["iii"], r["iv"]] if r else ["--"] * 3
        return " & ".join(cells)

    lines = []
    lines.append("% GENERATED by evals/make_audit_table.py -- do not edit by hand.")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\renewcommand{\\arraystretch}{0.9}")
    lines.append(
        "\\caption{The twenty-eight-question extension, both readings (W1 Oct~26, "
        "W2 Nov~4), every question retained. Counts are blank/valid per cell; (iv) "
        "is the empty-block control. GAIA-029 is kept although its control blanks, "
        "since excluding it would condition the sample on the outcome. The question "
        "list continues in the right-hand block.}"
    )
    lines.append("\\label{tab:wide-audit}")
    hdr = (" & \\multicolumn{3}{c}{W1} & \\multicolumn{3}{c}{W2} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
           "Question & (i) & (iii) & (iv) & (i) & (iii) & (iv) \\\\")
    lines.append("\\begin{tabular}{@{}lrrrrrr@{\\hspace{2.2em}}lrrrrrr@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{7}{@{}l}{\\textit{(first half)}} & \\multicolumn{7}{l}{\\textit{(second half)}} \\\\")
    lines.append(" & \\multicolumn{3}{c}{W1} & \\multicolumn{3}{c}{W2} & "
                 " & \\multicolumn{3}{c}{W1} & \\multicolumn{3}{c}{W2} \\\\")
    lines.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}")
    lines.append("Question & (i) & (iii) & (iv) & (i) & (iii) & (iv) & "
                 "Question & (i) & (iii) & (iv) & (i) & (iii) & (iv) \\\\")
    lines.append("\\midrule")
    for i in range(half):
        lrow = f"{left[i]} & {body(left[i])}" if i < len(left) else " & ".join([""] * 7)
        rrow = f"{right[i]} & {body(right[i])}" if i < len(right) else " & ".join([""] * 7)
        lines.append(lrow + " & " + rrow + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out_path}")


def emit_record_fields(out_path):
    """The fields table, derived from the record files themselves rather than
    written by hand, so it cannot go stale when a reading is added."""
    def has(files, key):
        for name in files:
            p = os.path.join(BD, name)
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as fh:
                rows = json.load(fh)
            for r in rows:
                if key in r and r[key] is not None:
                    return True
        return False

    lines = [
        "% GENERATED by evals/make_audit_table.py -- do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{What the stored records contain, by reading. ``Model'' and "
        "``Timestamp'' state whether the per-call record carries the field at all, "
        "which is a different question from whether the value is constant. The prompt "
        "and template hash is absent everywhere in the series, so the prompt across readings shares a construction rule "
        "but not its bytes, since the system prompt carries the call time, and identity is not an audited "
        "field; the paper states it as the former and nowhere relies on the latter. "
        "The interleaved re-measurement of Appendix~\\ref{app:validation} stores a "
        "per-call digest, so for that run the claim is checked rather than assumed.}",
        "\\label{tab:record-fields}",
        "\\begin{tabular}{@{}lp{3.6cm}cc@{}}",
        "\\toprule",
        "Reading & Source file(s) & Model & Timestamp \\\\",
        "\\midrule",
    ]
    def tt(name):
        """A file name inside \texttt{}. Underscores are still subscripts in
        text mode, so they have to be escaped or the tokens after them turn
        into math and the table fails with "Missing $ inserted"."""
        # Inside \texttt{} TeX has no hyphenation points, so a long path in a
        # p{} column still overflows. \allowbreak after each escaped underscore
        # and slash gives the column somewhere to wrap.
        stem = name.replace(".json", "").replace("_", "\\_").replace("/", "/\\allowbreak ")
        return "\\texttt{%s}" % stem.replace("\\_", "\\_\\allowbreak ")

    for label, files, _ in PERIODS:
        model = "present" if has(files, "model") else "absent"
        stamp = "present" if has(files, "ts") else "absent"
        src = " + ".join(tt(f) for f in files)
        lines.append(f"{label} & {src} & {model} & {stamp} \\\\")
    # the interleaved validation run, which stores more than any series reading
    vp = os.path.join(BD, "epoch_20261106_validation.json")
    if os.path.exists(vp):
        vname = os.path.basename(vp)
        vmodel = "present" if has([vname], "served_model") else "absent"
        vstamp = "present" if has([vname], "t_sub") else "absent"
        lines.append(f"V1 & {tt(vname)} & {vmodel} & {vstamp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--wide-out", default=None)
    ap.add_argument("--fields-out", default=None)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = build_rows()
    agg = totals(rows)

    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")

    if args.out:
        emit_latex(rows, agg, args.out)
    else:
        hdr = f"{'per':<4}{'cell':<12}{'var':<6}{'blk':>5}{'val':>5}{'err':>5}{'rate':>7}  span"
        print(hdr)
        for r in rows:
            print(
                f"{r['period']:<4}{r['cid']:<12}{r['variant']:<6}{r['blank']:>5}"
                f"{r['valid']:>5}{r['error']:>5}{r['rate']:>7}  {r['span']}"
            )

    if args.wide_out:
        emit_wide_latex(wide_rows(), args.wide_out)
    if args.fields_out:
        emit_record_fields(args.fields_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
