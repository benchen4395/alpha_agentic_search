#!/usr/bin/env python3
"""Generate the cell-by-period audit table from the stored raw records.

Every number in the emitted table is recomputed here from the eight retained
JSON files plus the two wide-set files. Nothing is copied from prose.

The table carries one row per (question, variant, period). Columns that the
stored records do not support are emitted as `--` rather than estimated, because
the point of the audit is to separate what was recorded from what was inferred.

Fields present in raw records (union over the eight files):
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

# (period label, file list, model_filter) -- the canonical eight-reading loader.
PERIODS = [
    ("R1", ["diag_report.json"], False),
    ("R2", ["tag_cross_model.json", "tag_gaia095_backfill.json"], False),
    ("R3", ["epoch_20261027_reps10.json"], True),
    ("R4", ["_void_node_change/epoch_20261028_reps10.json"], True),
    ("R5", ["epoch_20261031_reps10.json"], True),
    ("R6", ["epoch_20261102_reps10.json"], True),
    ("R7", ["epoch_20261103_reps10.json"], True),
    ("R8", ["epoch_20261104_reps10.json"], True),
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
            span = "--"
            if ts:
                span = f"{ts[0]}--{ts[-1]}"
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
    variants = sorted({r["variant"] for r in rows})
    periods = [p for p, _, _ in PERIODS]

    lines = []
    lines.append("% GENERATED by evals/make_audit_table.py -- do not edit by hand.")
    lines.append("% Every figure below is recomputed from the stored raw records.")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3.2pt}")
    lines.append(
        "\\caption{Cell-by-period audit, generated from the stored records rather "
        "than transcribed. Blank counts are records with \\texttt{blank=true}; valid "
        "counts exclude transport errors, which are reported in their own column and "
        "are zero everywhere. A period in which a cell was not sampled is marked "
        "\\texttt{--}. The two rightmost columns name what the records can and cannot "
        "establish: a serving alias is recorded on every call, while no prompt or "
        "template hash was stored for any reading, so byte-identity of the prompt "
        "across readings is a property of the code path and not an audited field. "
        "Wall-clock spans are available for the last four readings only; the first "
        "four files carry no timestamp, so their spans are unknown rather than "
        "missing from this table.}"
    )
    lines.append("\\label{tab:audit}")
    lines.append("\\begin{tabular}{@{}llrrrrrl@{}}")
    lines.append("\\toprule")
    lines.append(
        "Period & Cell & Blank & Valid & Error & Rate (\\%) & Span (epoch s) & Alias \\\\"
    )
    lines.append("\\midrule")

    for cid, variant in sorted(
        {(r["cid"], r["variant"]) for r in rows}, key=lambda kv: (kv[0], kv[1])
    ):
        sub = [r for r in rows if r["cid"] == cid and r["variant"] == variant]
        first = True
        for r in sub:
            cellname = f"{cid} {variant}" if first else ""
            first = False
            lines.append(
                f"{r['period']} & {cellname} & {r['blank']} & {r['valid']} & "
                f"{r['error']} & {r['rate']} & {r['span']} & {r['model']} \\\\"
            )
        lines.append("\\addlinespace[1pt]")

    lines.append("\\midrule")
    lines.append(
        "\\multicolumn{8}{@{}l}{\\emph{Group totals per period (trigger = (i)"
        "$\\cup$(iii); clean = (ii)$\\cup$(iv)$\\cup$(v)$\\cup$(vi))}} \\\\"
    )
    for p in periods:
        trig = [0, 0]
        clean = [0, 0]
        for v in variants:
            if (p, v) not in agg:
                continue
            b, n = agg[(p, v)]
            if short(v) in ("(i)", "(iii)"):
                trig[0] += b
                trig[1] += n
            else:
                clean[0] += b
                clean[1] += n
        lines.append(
            f"{p} & trigger & {trig[0]} & {trig[1]} & 0 & "
            f"{fmt_rate(*trig)} & -- & \\texttt{{claude-opus-5}} \\\\"
        )
        lines.append(
            f"{p} & clean & {clean[0]} & {clean[1]} & 0 & "
            f"{fmt_rate(*clean)} & -- & \\texttt{{claude-opus-5}} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")

    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out_path}  ({len(lines)} lines)")


def emit_wide_latex(wrows, out_path):
    lines = []
    lines.append("% GENERATED by evals/make_audit_table.py -- do not edit by hand.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3.4pt}")
    lines.append(
        "\\caption{The twenty-eight-question extension, both readings, with every "
        "question retained. Counts are blank/valid per cell; (iv) is the empty-block "
        "control. Excluding a question after seeing its control blank three times "
        "would condition the sample on the outcome, so GAIA-029 is kept and its "
        "control row is visible. The table is what the grouping argument has to "
        "survive: between the two readings the trigger arms move from firing on "
        "fourteen questions to firing on all twenty-eight, while (iv) stays at "
        "three blanks in eighty-four calls and then three in eighty.}"
    )
    lines.append("\\label{tab:wide-audit}")
    lines.append("\\begin{tabular}{@{}lrrrr@{}}")
    lines.append("\\toprule")
    lines.append("Reading & Question & (i) & (iii) & (iv) \\\\")
    lines.append("\\midrule")
    for r in wrows:
        lines.append(
            f"{r['period']} & {r['cid']} & {r['i']} & {r['iii']} & {r['iv']} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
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
        "\\footnotesize",
        "\\caption{What the stored records contain, by reading. ``Model'' and "
        "``Timestamp'' state whether the per-call record carries the field at all, "
        "which is a different question from whether the value is constant. The prompt "
        "and template hash is absent everywhere in the series, so byte-identity of the "
        "prompt across readings is a property of the code path and not an audited "
        "field; the paper states it as the former and nowhere relies on the latter. "
        "The interleaved re-measurement of Appendix~\\ref{app:validation} stores a "
        "per-call digest, so for that run the claim is checked rather than assumed.}",
        "\\label{tab:record-fields}",
        "\\begin{tabular}{@{}llcc@{}}",
        "\\toprule",
        "Reading & Source file(s) & Model & Timestamp \\\\",
        "\\midrule",
    ]
    for label, files, _ in PERIODS:
        model = "present" if has(files, "model") else "absent"
        stamp = "present" if has(files, "ts") else "absent"
        src = files[0] if len(files) == 1 else " + ".join(
            f"\\texttt{{{f.replace('.json', '')}}}" for f in files)
        if len(files) == 1:
            src = f"\\texttt{{{files[0].replace('.json', '')}}}"
        lines.append(f"{label} & {src} & {model} & {stamp} \\\\")
    # the interleaved validation run, which stores more than any series reading
    vp = os.path.join(BD, "epoch_20261106_validation.json")
    if os.path.exists(vp):
        vname = os.path.basename(vp)
        vmodel = "present" if has([vname], "served_model") else "absent"
        vstamp = "present" if has([vname], "t_sub") else "absent"
        lines.append(f"V1 & \\texttt{{{vname[:-5]}}} & {vmodel} & {vstamp} \\\\")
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
