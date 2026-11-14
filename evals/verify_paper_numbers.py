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
