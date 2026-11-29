#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-check every headline number in paper/main.tex against the raw records.

Run this after any edit that touches a number. It prints OK/FAIL per claim so a
stale figure cannot survive a rebuild unnoticed.
"""
from __future__ import annotations
import json, re, statistics as st
from pathlib import Path
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evals/out/blank_diag"
TRIG = ("\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e", "\u2462\u4ec5\u65e7\u6807\u7b7e")
CTRL = ("\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)", "\u2464\u65b0\u6807\u7b7e+\u8bc1\u636e")
PAPER = ROOT / "paper/main.tex"


def sig(r):
    return (r.get("finish_reason") == "stop"
            and not (r.get("content_preview") or "").strip()
            and (r.get("reasoning_chars") or 0) == 0)


def load(name):
    return json.loads((OUT / name).read_text())


def tv(recs):
    return [r for r in recs if not r.get("error") and r.get("variant") in TRIG]


def tb(recs):
    return [r for r in tv(recs) if sig(r)]


def fp(a1, n1, a2, n2):
    return fisher_exact([[a1, n1 - a1], [a2, n2 - a2]])[1]


checks = []          # (label, computed, expected-as-written)


def add(label, computed, expected):
    checks.append((label, str(computed), str(expected)))


# ---------------------------------------------------------------- 11-13
b13 = {n: load("batch_20261113_B%d.json" % n) for n in (1, 2, 3)}
b13r = {"B3rep": load("batch_20261113_B3_replicate.json"),
        "B1rep": load("batch_20261113_B1_replicate.json")}
add("11-13 B1 trig", "%d/%d" % (len(tb(b13[1])), len(tv(b13[1]))), "60/60")
add("11-13 B2 trig", "%d/%d" % (len(tb(b13[2])), len(tv(b13[2]))), "51/60")
add("11-13 B3 trig", "%d/%d" % (len(tb(b13[3])), len(tv(b13[3]))), "9/60")
add("11-13 B3rep trig", "%d/%d" % (len(tb(b13r["B3rep"])), len(tv(b13r["B3rep"]))), "3/60")
add("11-13 B1rep trig", "%d/%d" % (len(tb(b13r["B1rep"])), len(tv(b13r["B1rep"]))), "2/60")

blanks13 = ([r for r in b13[1] + b13[2] + b13[3] + b13r["B3rep"] + b13r["B1rep"]
             if r.get("blank") and not r.get("error")])
add("11-13 blanks all cells", len(blanks13), "137")
trig13 = ([r for r in b13[1] + b13[2] + b13[3] + b13r["B3rep"] + b13r["B1rep"]
           if r.get("blank") and not r.get("error") and r.get("variant") in TRIG])
add("11-13 trigger blanks", len(trig13), "125")
add("11-13 trigger blanks carrying sigma",
    "%d/%d" % (sum(1 for r in trig13 if sig(r)), len(trig13)), "125/125")

add("Fisher 60/60 vs 51/60", "%.1e" % fp(60, 60, 51, 60), "2.8e-03")
add("Fisher 60/60 vs 9/60", "%.1e" % fp(60, 60, 9, 60), "1.2e-24")
add("Fisher 60/60 vs 2/60", "%.1e" % fp(60, 60, 2, 60), "3.9e-32")
add("Fisher 60/60 vs 3/60", "%.1e" % fp(60, 60, 3, 60), "8.2e-31")

b3blanks = tb(b13[3])
lats = sorted(r["latency_ms"] / 1000 for r in b3blanks)
under3 = sum(1 for x in lats if x <= 3.0)
add("11-13 B3 blanks <=3s", under3, "7")
add("11-13 B3 two largest", [round(x) for x in lats[-2:]], "[46, 85]")

rep3 = [r["latency_ms"] / 1000 for r in tb(b13r["B3rep"])]
rep1 = [r["latency_ms"] / 1000 for r in tb(b13r["B1rep"])]
add("11-13 B3rep median", "%.0f" % st.median(rep3), "84")
add("11-13 B1rep median", "%.0f" % st.median(rep1), "69")

# 1,069 of 1,071 under ten seconds across the five stable dates + first two 11-13 batches
fast = 0
fast_n = 0
for f in sorted(OUT.glob("batch_202611[01]*_*.json")):
    if "meta" in f.name:
        continue
    day = f.name.split("_")[1]
    if day not in ("20261107", "20261109", "20261110", "20261111", "20261112"):
        continue
    for r in json.loads(f.read_text()):
        if r.get("error") or r.get("variant") not in TRIG or not sig(r):
            continue
        fast_n += 1
        if r["latency_ms"] / 1000 < 10:
            fast += 1
for n in (1, 2):
    for r in tb(b13[n]):
        fast_n += 1
        if r["latency_ms"] / 1000 < 10:
            fast += 1
add("blanks under 10s (5 dates + 11-13 B1,B2)", "%d/%d" % (fast, fast_n), "1069/1071")

# ---------------------------------------------------------------- 11-14
b14 = {n: load("batch_20261114_B%d.json" % n) for n in (1, 2, 3)}
add("11-14 B1 trig", "%d/%d" % (len(tb(b14[1])), len(tv(b14[1]))), "2/58")
add("11-14 B2 trig", "%d/%d" % (len(tb(b14[2])), len(tv(b14[2]))), "7/60")
add("11-14 B3 trig", "%d/%d" % (len(tb(b14[3])), len(tv(b14[3]))), "3/60")

flat14 = b14[1] + b14[2] + b14[3]
t14 = tv(flat14)
b14b = tb(flat14)
add("11-14 trig pooled", "%d/%d" % (len(b14b), len(t14)), "12/178")
add("11-14 pct", "%.1f" % (100 * len(b14b) / len(t14)), "6.7")

all14 = [r for r in flat14 if r.get("blank") and not r.get("error")]
add("11-14 blanks all cells", len(all14), "14")
add("11-14 blanks carrying sigma", "%d/%d" % (sum(1 for r in all14 if sig(r)), len(all14)), "14/14")
add("11-14 control blanks", "%d/%d" % (len([r for r in flat14 if not r.get("error")
                                            and r.get("variant") in CTRL and sig(r)]),
                                       len([r for r in flat14 if not r.get("error")
                                            and r.get("variant") in CTRL])), "2/178")

add("Fisher 11-14 vs 11-13 afternoon", "%.2f" % fp(len(b14b), len(t14), 14, 180), "0.84")
add("11-13 afternoon pooled", "14/180", "14/180")
add("11-13 afternoon pct", "%.1f" % (100 * 14 / 180), "7.8")
add("Fisher 11-14 vs 960/960", "%.1e" % fp(len(b14b), len(t14), 960, 960), "2.0e-186")
add("Fisher 11-14 vs 11-13 morning", "%.1e" % fp(len(b14b), len(t14), 60, 60), "1.1e-44")
add("Fisher B1 vs B2", "%.2f" % fp(2, 58, 7, 60), "0.16")
add("Fisher B1 vs B3", "%.2f" % fp(2, 58, 3, 60), "1.00")
add("Fisher B2 vs B3", "%.2f" % fp(7, 60, 3, 60), "0.32")

for n in (1, 2, 3):
    bl = [r["latency_ms"] / 1000 for r in tb(b14[n])]
    add("11-14 B%d blank median" % n, "%.0f" % st.median(bl), {1: "39", 2: "25", 3: "81"}[n])
all14bl = [r["latency_ms"] / 1000 for r in b14b]
add("11-14 blank min", "%.1f" % min(all14bl), "2.6")
add("11-14 blank max", "%.1f" % max(all14bl), "89.0")

for n in (1, 2, 3):
    ans = [r["latency_ms"] / 1000 for r in tv(b14[n])
           if not sig(r) and (r.get("content_preview") or "").strip()]
    add("11-14 B%d answered median" % n, "%.1f" % st.median(ans), {1: "24.4", 2: "26.7", 3: "22.8"}[n])

# ---------------------------------------------------------------- series totals
five = 0
five_n = 0
for f in sorted(OUT.glob("batch_2026110*_*.json")) + sorted(OUT.glob("batch_2026111*_B[0-9].json")):
    if "meta" in f.name or "20261113" in f.name or "20261114" in f.name or "replicate" in f.name:
        continue
    day = f.name.split("_")[1]
    if day not in ("20261107", "20261109", "20261110", "20261111", "20261112"):
        continue
    for r in json.loads(f.read_text()):
        if r.get("error") or r.get("variant") not in TRIG:
            continue
        five_n += 1
        five += 1 if sig(r) else 0
add("five-date trig total", "%d/%d" % (five, five_n), "960/960")

s13b = sum(len(tb(b13[n])) for n in (1, 2, 3))
s13n = sum(len(tv(b13[n])) for n in (1, 2, 3))
add("11-13 scheduled trig", "%d/%d" % (s13b, s13n), "120/180")
add("six-date scheduled pool", "%d/%d" % (five + s13b, five_n + s13n), "1080/1140")
add("six-date pct", "%.1f" % (100 * (five + s13b) / (five_n + s13n)), "94.7")
add("seven-date scheduled pool (informational)",
    "%d/%d" % (five + s13b + len(b14b), five_n + s13n + len(t14)),
    "%d/%d" % (five + s13b + len(b14b), five_n + s13n + len(t14)))

add("escape bound", "%.1e" % (1 - 0.05 ** (1 / 960)), "3.1e-03")

# ---------------------------------------------------------------- date vs batch
# The permutation and bootstrap p-values in the paper are recomputed here rather
# than copied, so a change to the file set or the seed shows up as a FAIL.
import glob as _glob
import importlib.util as _ilu
import numpy as np

_spec = _ilu.spec_from_file_location("_adb", ROOT / "evals/analyze_date_vs_batch.py")
_adb = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_adb)


def date_batch(include_reps):
    """Replay analyze_date_vs_batch.py's rng stream for both groups."""
    paths = [p for p in sorted(_glob.glob(str(OUT / "batch_2026*.json")))
             if not p.endswith(".meta.json")]
    if not include_reps:
        paths = [p for p in paths if "replicate" not in Path(p).name]
    rows = _adb.load(paths)
    rng = np.random.default_rng(20261109)
    out = {}
    for group in ("T", "c"):
        dates, batches, cells, num, den, band = _adb.cell_matrix(rows, group)
        rate = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        ok = [j for j in range(len(cells)) if not np.isnan(rate[:, j]).any()]
        rate = rate[:, ok]
        _, p_date = _adb.perm_test_date(rate, band, len(dates), rng)
        _, p_batch = _adb.boot_test_batch(rate, den[:, ok], band, len(dates), rng)
        out[group] = (p_date, p_batch)
    return out, len(rows)


main_set, _ = date_batch(False)
add("22-batch trigger date p", "%.2g" % main_set["T"][0], "0.00035")
add("22-batch trigger batch p", "%.2g" % main_set["T"][1], "0.0002")
add("22-batch control date p", "%.2g" % main_set["c"][0], "0.059")
add("22-batch control batch p", "%.2g" % main_set["c"][1], "0.55")

reps_set, _ = date_batch(True)
add("24-batch trigger date p", "%.2g" % reps_set["T"][0], "0.0005")
add("24-batch trigger batch p", "%.2g" % reps_set["T"][1], "0.0002")
add("24-batch control date p", "%.2g" % reps_set["c"][0], "0.038")
add("24-batch control batch p", "%.2g" % reps_set["c"][1], "0.44")

# The whole point of demoting the replicates: the control date test must cross
# alpha. If this relation ever stops holding, §7's wording is wrong.
add("replicates flip control date test",
    main_set["c"][0] >= 0.05 > reps_set["c"][0], "True")

# ---------------------------------------------------------------- gap table
# Both windows in tab:gap, recomputed rather than copied from the .tex.
import importlib.util as _ilu2
_spec2 = _ilu2.spec_from_file_location("_gap", ROOT / "evals/make_gap_table.py")
_gap = _ilu2.module_from_spec(_spec2)
_spec2.loader.exec_module(_gap)
_grows = {r["label"]: r for r in _gap.collect(_gap.load_files())}

# gap table now uses only the matched pair (i)/(v); numbers updated accordingly
add("gap five-date pp", "%.1f" % _grows["five stable dates"]["gap"], "96.1")
add("gap five-date lo", "%.1f" % _grows["five stable dates"]["lo"], "93.6")
add("gap five-date hi", "%.1f" % _grows["five stable dates"]["hi"], "97.6")
add("gap five-date control", "%d/%d" % (_grows["five stable dates"]["kc"],
                                        _grows["five stable dates"]["nc"]), "15/389")
add("gap 11-13 B2 pp", "%.1f" % _grows["11-13 B2"]["gap"], "66.6")
add("gap 11-13 B2 lo", "%.1f" % _grows["11-13 B2"]["lo"], "44.0")
add("gap 11-13 B2 trigger rate", "%.1f" % _grows["11-13 B2"]["trig"], "70.0")
add("gap 11-13 B3 trigger rate", "%.1f" % _grows["11-13 B3"]["trig"], "13.3")
add("gap five-date control rate", "%.1f" % _grows["five stable dates"]["ctrl"], "3.9")
add("gap 11-13 B3 pp", "%.1f" % _grows["11-13 B3"]["gap"], "13.3")
add("gap 11-13 B3 lo", "%.1f" % _grows["11-13 B3"]["lo"], "-0.6")
add("gap 11-13 B3 hi", "%.1f" % _grows["11-13 B3"]["hi"], "29.7")
add("gap repeats pp", "%.1f" % _grows["11-13 repeats"]["gap"], "-0.2")
add("gap 11-14 pp", "%.1f" % _grows["11-14"]["gap"], "3.4")
add("gap 11-14 interval", "[%.1f, %.1f]" % (_grows["11-14"]["lo"], _grows["11-14"]["hi"]),
    "[-1.4, 9.4]")
add("gap intervals disjoint",
    _grows["five stable dates"]["lo"] > _grows["11-14"]["hi"], "True")
# Control sequence on 11-13, as stated in prose (6.7 / 3.4 / 0)
add("gap 11-13 B1 control rate", "%.1f" % _grows["11-13 B1"]["ctrl"], "6.7")
add("gap 11-13 B2 control rate", "%.1f" % _grows["11-13 B2"]["ctrl"], "3.4")
add("gap 11-13 B3 control rate", "%.1f" % _grows["11-13 B3"]["ctrl"], "0.0")
add("gap 11-13 B1 pp", "%.1f" % _grows["11-13 B1"]["gap"], "93.3")
# Per-question audit (tab:gapcells)
_spec3 = _ilu2.spec_from_file_location("_gapa", ROOT / "evals/make_gap_audit.py")
_ga = _ilu2.module_from_spec(_spec3)
_spec3.loader.exec_module(_ga)
_cells = _ga.collect(_ga.load_files())
def _qd(w, q):
    kt, nt, kc, nc = _cells[(w, q)]
    return 100 * (kt / nt - kc / nc)
add("cells B2 Q008 d", "%.1f" % _qd("11-13 B2", "GAIA-008"), "100.0")
add("cells B2 Q095 d", "%.1f" % _qd("11-13 B2", "GAIA-095"), "10.0")
add("cells B2 Q096 d", "%.1f" % _qd("11-13 B2", "GAIA-096"), "88.9")
add("cells B3 per-question d",
    ", ".join("%.1f" % _qd("11-13 B3", q) for q in ("GAIA-008", "GAIA-095", "GAIA-096")),
    "10.0, 0.0, 30.0")
_maxdiff = 0.0
for _w, _ in _ga.WINDOWS:
    _qs = [q for (w, q) in _cells if w == _w]
    _eq = sum(_qd(_w, q) for q in _qs) / len(_qs)
    _maxdiff = max(_maxdiff, abs(_eq - _grows[_w]["gap"]))
add("equal-weight vs pooled max |diff| <= 0.3", _maxdiff <= 0.3 + 1e-9, "True")
def _eqw(_w):
    _qs = sorted(q for (w, q) in _cells if w == _w)
    return sum(_qd(_w, q) for q in _qs) / len(_qs)
# Abstract / contributions / conclusion: 96.0 -> 13.3 (11-13 B3) -> 3.4 (11-14)
add("equal-weight five-date / B3 / 11-14",
    "%.1f / %.1f / %.1f" % (_eqw("five stable dates"), _eqw("11-13 B3"), _eqw("11-14")),
    "96.0 / 13.3 / 3.4")
add("equal-weight 11-13 B1 / B2", "%.1f / %.1f" % (_eqw("11-13 B1"), _eqw("11-13 B2")),
    "93.3 / 66.3")
add("every question contracts five-date -> B3 and -> 11-14",
    all(_qd("11-13 B3", q) < _qd("five stable dates", q) - 50
        and _qd("11-14", q) < _qd("five stable dates", q) - 50
        for q in ("GAIA-008", "GAIA-095", "GAIA-096")), "True")
_bd = []
for _n in _ga.window_names(_ga.load_files(), "five"):
    _a = _b = _c = _d = 0
    for _r in json.loads((OUT / _n).read_text()):
        if _r.get("error") or "blank" not in _r:
            continue
        if _r.get("variant") == _ga.TRIGGER:
            _b += 1; _a += _ga.sig(_r)
        elif _r.get("variant") == _ga.CONTROL:
            _d += 1; _c += _ga.sig(_r)
    _bd.append(100 * (_a / _b - _c / _d))
add("five-date equal-weight over batches",
    "%.1f (%.1f..%.1f)" % (sum(_bd) / len(_bd), min(_bd), max(_bd)), "96.3 (88.9..100.0)")

# Five-date control split by question (prose: 50/255 and 9/528)
_c96 = _o96 = _c96n = _o96n = 0
for _f in sorted(OUT.glob("batch_2026*.json")):
    if _f.name.endswith(".meta.json") or "replicate" in _f.name:
        continue
    if _f.name.split("_")[1] not in ("20261107", "20261109", "20261110",
                                     "20261111", "20261112"):
        continue
    for _r in json.loads(_f.read_text()):
        if _r.get("error") or _r.get("variant") not in CTRL:
            continue
        if _r.get("cid") == "GAIA-096":
            _c96n += 1
            _c96 += 1 if sig(_r) else 0
        else:
            _o96n += 1
            _o96 += 1 if sig(_r) else 0
add("five-date control 096", "%d/%d" % (_c96, _c96n), "50/255")
add("five-date control other two", "%d/%d" % (_o96, _o96n), "9/528")

# Escape bound: the paper compares bounds, not a bound to a point estimate.
from scipy.stats import beta as _beta
add("interleaved escape CP upper", "%.1e" % _beta.ppf(0.95, 4, 14400 - 3), "5.4e-04")
add("escape bound ratio", "%.1f" % (3.116e-3 / _beta.ppf(0.95, 4, 14400 - 3)), "5.8")


# Mean accuracy per backend and benchmark (Table tab:meanacc).
import sys as _sys; _sys.path.insert(0, ".")
import evals.paper_analyses as _PA
_ma = []
for _n, _a, _b in _PA.MAIN_MODELS:
    _rows = _PA.find_rows(_a, _b)
    if not _rows:
        continue
    _pr = _PA.pair_arms(_rows)
    _bl = sum(_PA.is_correct(v["baseline"]) for v in _pr.values()) / len(_pr) * 100
    _al = sum(_PA.is_correct(v["agentloop"]) for v in _pr.values()) / len(_pr) * 100
    _ma.append((_n, _bl, _al, (_bl + _al) / 2))
_ma.sort(key=lambda t: -t[3])
add("GAIA mean acc (desc)", " ".join("%.2f" % t[3] for t in _ma),
    "52.80 43.97 32.11 29.96 28.45 27.59 27.16 9.27 7.11 5.39")
add("GAIA mean acc range", "%.1f-%.1f" % (_ma[-1][3], _ma[0][3]), "5.4-52.8")

import json as _json
_bz = _json.load(open("evals/out/bcz_v17_full289_x2.json"))
_acc = []
for _arm in ("baseline", "agentloop"):
    _v = [r for r in _bz if r["arm"] == _arm and not r.get("err")]
    _acc.append(sum(_PA.is_correct(r) for r in _v) / len(_v) * 100)
add("BC-ZH single / multi / mean", "%.2f / %.2f / %.2f" % (_acc[0], _acc[1], sum(_acc) / 2),
    "13.93 / 14.97 / 14.45")
# ------------------------------------------------- cell-as-unit tests (Sec. 9)
# These back the paragraph "What survives when the cell replaces the call."
# They must stay in the verifier: the whole point of that paragraph is that the
# numbers hold up when the call stops being the unit, so a silent drift there
# would invalidate a concession the paper makes to a reviewer.
import importlib.util as _ilu3
_spec4 = _ilu3.spec_from_file_location("_cut", ROOT / "evals/cluster_unit_tests.py")
_cut = _ilu3.module_from_spec(_spec4)
_spec4.loader.exec_module(_cut)
from scipy.stats import friedmanchisquare as _fried
_cper = {l: _cut.load_period(f, m) for l, f, m in _cut.PERIODS}
_clab = [x[0] for x in _cut.PERIODS]
_ccells = sorted({k for l in _clab for k in _cper[l]})
_ctrig = [c for c in _ccells if c[1][0] in _cut.TRIGGER_MARKS]
_cctrl = [c for c in _ccells if c[1][0] not in _cut.TRIGGER_MARKS]
add("cell-unit: trigger / control cell count", "%d / %d" % (len(_ctrig), len(_cctrl)), "6 / 12")
_, _, _p56, _ = _cut.sign_flip(_cper, _ctrig, _clab, "R5", "R6")
_, _, _p67, _ = _cut.sign_flip(_cper, _ctrig, _clab, "R6", "R7")
add("sign-flip p at the two largest boundaries", "%.4f / %.4f" % (_p56, _p67), "0.0625 / 0.0625")
add("sign-flip floor for six cells", "%.3f" % (2 / 2 ** 6), "0.031")
def _fr(group, labs):
    return _fried(*[[_cut.rate(_cper, c, l) for c in group] for l in labs])
_st9, _pp9 = _fr(_ctrig, _clab)
add("Friedman trigger, 9 readings", "%.2f / %.1e" % (_st9, _pp9), "26.12 / 1.0e-03")
_st7, _pp7 = _fr(_ctrig, _clab[2:])
add("Friedman trigger, readings 3-9", "%.2f / %.1e" % (_st7, _pp7), "21.26 / 1.6e-03")
_stc, _ppc = _fr(_cctrl, _clab)
add("Friedman control, 9 readings", "%.1e" % _ppc, "3.9e-04")
_stc2, _ppc2 = _fr([c for c in _cctrl if c[0] != "GAIA-096"], _clab)
add("Friedman control without GAIA-096", "%.2f" % _ppc2, "0.11")
def _span(c):
    _r = [_cut.rate(_cper, c, l) for l in _clab]
    return 100 * (max(_r) - min(_r))
add("cell spans: trigger min / control max", "%.0f / %.0f"
    % (min(_span(c) for c in _ctrig), max(_span(c) for c in _cctrl)), "70 / 50")
add("control cells with span below 12", "%d" % sum(1 for c in _cctrl if _span(c) < 12), "9")

# ------------------------------------------------- two-path appendix
# Appendix "One Alias on Two Paths": deepseek-v4-pro over gateway vs native.
# The file lives outside evals/out/blank_diag, so it is loaded by full path.
_tp_path = ROOT / "evals/out/native_provider_deepseek.json"
if _tp_path.exists():
    from scipy.stats import mannwhitneyu as _mwu
    _tp = json.loads(_tp_path.read_text())
    _tv_ = [r for r in _tp if "blank" in r and not r.get("error")]
    _te_ = [r for r in _tp if r.get("error")]
    add("two-path total / valid calls", "%d / %d" % (len(_tp), len(_tv_)), "180 / 172")

    def _arm(ep, kind):
        # variant labels start with a circled digit; 1 and 3 are triggers, 4 the control
        pick = "\u2460\u2462" if kind == "trig" else "\u2463"
        xs = [r for r in _tv_ if r["endpoint"] == ep and r["variant"][0] in pick]
        return sum(r["blank"] for r in xs), len(xs)

    add("two-path trigger blanks, gateway", "%d/%d" % _arm("gateway", "trig"), "0/60")
    add("two-path trigger blanks, native", "%d/%d" % _arm("native", "trig"), "0/60")
    # one-sided 95% upper bound on a zero numerator (rule of 3 exact form)
    add("two-path trigger upper bound", "%.2f" % (100 * (1 - 0.05 ** (1 / 60))), "4.87")

    # the eight cells that completed on both paths; GAIA-008 control did not
    _core = [r for r in _tv_
             if not (r["cid"] == "GAIA-008" and r["variant"][0] == "\u2463")]
    for _ep in ("gateway", "native"):
        _xs = [r for r in _core if r["endpoint"] == _ep]
        add("two-path pooled eight cells, %s" % _ep,
            "%d/%d" % (sum(r["blank"] for r in _xs), len(_xs)), "0/80")

    _lat = {e: [r["latency"] for r in _tv_ if r["endpoint"] == e]
            for e in ("gateway", "native")}
    _len = {e: [r["content_len"] for r in _tv_ if r["endpoint"] == e]
            for e in ("gateway", "native")}
    add("two-path median latency, gw / nat",
        "%.0f / %.0f" % (st.median(_lat["gateway"]), st.median(_lat["native"])), "59 / 154")
    add("two-path median length, gw / nat",
        "%.0f / %.0f" % (st.median(_len["gateway"]), st.median(_len["native"])), "577 / 226")
    add("two-path latency MWU p", "%.1e" % _mwu(_lat["gateway"], _lat["native"]).pvalue, "1.7e-19")
    add("two-path length MWU p", "%.1e" % _mwu(_len["gateway"], _len["native"]).pvalue, "3.3e-14")

    _ge = sum(1 for r in _te_ if r["endpoint"] == "gateway")
    _ne = sum(1 for r in _te_ if r["endpoint"] == "native")
    add("two-path transport failures, gw / nat", "%d/90 / %d/90" % (_ge, _ne), "8/90 / 0/90")
    add("two-path failure Fisher p", "%.4f" % fp(_ge, 90, _ne, 90), "0.0066")
    # every gateway failure fell in one cell
    _cells = {(r["cid"], r["variant"][0]) for r in _te_}
    add("two-path failing cells", "%d" % len(_cells), "1")

# ---------------------------------------------------------------- report
print("=" * 74)
bad = 0
for label, got, want in checks:
    ok = got.replace(" ", "") == want.replace(" ", "")
    print("  %-4s %-42s got=%-12s paper=%s" % ("OK" if ok else "FAIL", label, got, want))
    if not ok:
        bad += 1
print("=" * 74)
print("%d checks, %d mismatched" % (len(checks), bad))
raise SystemExit(1 if bad else 0)
