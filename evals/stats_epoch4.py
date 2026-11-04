#!/usr/bin/env python
"""四期正式统计：表格行、逐问题、转移、检验。所有论文数字从这里出。"""
import json, collections, math
from pathlib import Path
from scipy.stats import fisher_exact, binomtest, beta, norm

BD = Path(__file__).resolve().parent / "out" / "blank_diag"

EPOCHS = [
    ("E1", "Oct 14", [BD / "diag_report.json"]),
    ("E2", "Oct 25", [BD / "tag_cross_model.json", BD / "tag_gaia095_backfill.json"]),
    ("E3", "Oct 27", [BD / "epoch_20261027_reps10.json"]),
    ("E4", "Oct 28", [BD / "epoch_20261028_reps10.json"]),
]
CIDS = ["GAIA-008", "GAIA-095", "GAIA-096"]
VAR = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
       "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
ROMAN = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)"]
LABEL = {"(i)": "delim+evidence", "(ii)": "evidence only", "(iii)": "delim alone",
         "(iv)": "empty control", "(v)": "repl+evidence", "(vi)": "repl alone"}


def load(paths):
    acc = collections.defaultdict(lambda: [0, 0])
    for p in paths:
        if not p.exists():
            continue
        for r in json.load(open(p)):
            if r.get("error") or "blank" not in r:
                continue
            k = (r["cid"], r["variant"])
            acc[k][1] += 1
            acc[k][0] += bool(r["blank"])
    return dict(acc)


D = {n: load(ps) for n, _, ps in EPOCHS}


def cell(e, cid, v):
    c = D[e].get((cid, v))
    return c if c else [0, 0]


def agg(e, vs, cids=CIDS):
    b = n = 0
    for cid in cids:
        for v in vs:
            c = cell(e, cid, v)
            b += c[0]; n += c[1]
    return b, n


def cp(k, n):
    """Clopper-Pearson 精确区间（beta 分位数）。"""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * lo, 100 * hi


def line(txt=""):
    print(txt)


print("=" * 92)
print("A. 机制条件行（跨三问汇总）")
print("=" * 92)
hdr = "%-5s %-16s" % ("", "")
for n, d, _ in EPOCHS:
    hdr += "  %-13s" % ("%s %s" % (n, d))
print(hdr)
for v, r in zip(VAR, ROMAN):
    row = "%-5s %-16s" % (r, LABEL[r])
    for n, _, _ in EPOCHS:
        b, t = agg(n, [v])
        row += "  %3d/%-2d %5.2f%%" % (b, t, 100 * b / t if t else 0)
    print(row)

print()
print("%-5s %-16s" % ("", ""), end="")
for n, d, _ in EPOCHS:
    print("  %-13s" % ("%s %s" % (n, d)), end="")
print()
for name, vs in [("trigger", ["①旧标签+证据", "③仅旧标签"]),
                 ("clean", ["②无trace+证据", "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"])]:
    row = "%-5s %-16s" % ("", name)
    for n, _, _ in EPOCHS:
        b, t = agg(n, vs)
        row += "  %3d/%-2d %5.2f%%" % (b, t, 100 * b / t if t else 0)
    print(row)

print()
print("=" * 92)
print("B. 逐问题 × 触发条件")
print("=" * 92)
print("%-9s %-14s" % ("cid", "variant"), end="")
for n, d, _ in EPOCHS:
    print("  %-13s" % (n + " " + d), end="")
print()
for cid in CIDS:
    for v in ["①旧标签+证据", "③仅旧标签"]:
        row = "%-9s %-14s" % (cid, v)
        for n, _, _ in EPOCHS:
            b, t = cell(n, cid, v)
            row += "  %3d/%-2d %5.2f%%" % (b, t, 100 * b / t if t else 0)
        print(row)

print()
print("=" * 92)
print("C. 关键检验")
print("=" * 92)


def fish(tag, e1, k1, n1, e2, k2, n2):
    t = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    print("  %-46s %2d/%-2d vs %2d/%-2d  Fisher p = %.4f" % (tag, k1, n1, k2, n2, t[1]))
    return t[1]


b, t = agg("E4", ["①旧标签+证据"])
lo, hi = cp(b, t)
print("  (i) delim+evidence at E4: %d/%d = %.2f%%  CP95 [%.1f, %.1f]" % (b, t, 100 * b / t, lo, hi))
b3, t3 = agg("E3", ["①旧标签+证据"])
print("  (i) at E3:                %d/%d = %.2f%%" % (b3, t3, 100 * b3 / t3))
fish("(i) E3 vs E4", "E3", b3, t3, "E4", b, t)

k1, n1 = cell("E3", "GAIA-008", "①旧标签+证据")
k2, n2 = cell("E4", "GAIA-008", "①旧标签+证据")
fish("GAIA-008 (i) E3 vs E4", "E3", k1, n1, "E4", k2, n2)
k1, n1 = cell("E3", "GAIA-008", "③仅旧标签")
k2, n2 = cell("E4", "GAIA-008", "③仅旧标签")
fish("GAIA-008 (iii) E3 vs E4", "E3", k1, n1, "E4", k2, n2)

k1, n1 = cell("E2", "GAIA-096", "③仅旧标签")
k2, n2 = cell("E3", "GAIA-096", "③仅旧标签")
fish("GAIA-096 (iii) E2 vs E3 (t3 anomaly)", "E2", k1, n1, "E3", k2, n2)
k3, n3 = cell("E4", "GAIA-096", "③仅旧标签")
fish("GAIA-096 (iii) E3 vs E4 (did it hold?)", "E3", k2, n2, "E4", k3, n3)
b96, t96 = k2 + k3, n2 + n3
fish("GAIA-096 (iii) E3+E4 vs E2", "E2", k1, n1, "E3+E4", b96, t96)

print()
print("  Cochran-Armitage trend on (i):")
tot = [[agg(n, ["①旧标签+证据"])[0], agg(n, ["①旧标签+证据"])[1]] for n, _, _ in EPOCHS]
sc = [1, 2, 3, 4]
N = sum(x[1] for x in tot); R = sum(x[0] for x in tot)
pbar = R / N
num = sum(x[0] * s for x, s in zip(tot, sc)) - pbar * sum(x[1] * s for x, s in zip(tot, sc))
var = pbar * (1 - pbar) * (sum(x[1] * s * s for x, s in zip(tot, sc))
                           - sum(x[1] * s for x, s in zip(tot, sc)) ** 2 / N)
z = num / math.sqrt(var)
from scipy.stats import norm
print("      scores 1..4, events %s, totals %s" % ([x[0] for x in tot], [x[1] for x in tot]))
print("      z = %.3f, two-sided p = %.4f" % (z, 2 * (1 - norm.cdf(abs(z)))))

print()
print("  (iii) trajectory homogeneity (E1..E4):")
for i in range(len(EPOCHS) - 1):
    a, b2 = EPOCHS[i][0], EPOCHS[i + 1][0]
    k1, n1 = agg(a, ["③仅旧标签"])
    k2, n2 = agg(b2, ["③仅旧标签"])
    fish("(iii) %s vs %s" % (a, b2), a, k1, n1, b2, k2, n2)

print()
print("=" * 92)
print("D. 转移矩阵")
print("=" * 92)


def rate(e, cid, v):
    c = cell(e, cid, v)
    return c[0] / c[1] if c[1] else None


def classify(r1, r2):
    if r1 is None or r2 is None:
        return "n/a"
    if max(r1, r2) >= 0.50 and min(r1, r2) == 0:
        return "reversal"
    if abs(r2 - r1) >= 0.25:
        return "shift"
    return "stable"


names = [n for n, _, _ in EPOCHS]
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        cnt = collections.Counter()
        det = []
        for cid in CIDS:
            for v in VAR:
                c = classify(rate(names[i], cid, v), rate(names[j], cid, v))
                cnt[c] += 1
                if c != "stable":
                    det.append("%s%s %+.0fpp" % (cid[-3:], ROMAN[VAR.index(v)],
                                                 100 * (rate(names[j], cid, v) - rate(names[i], cid, v))))
        print("  %s->%s  stable %2d  shift %2d  reversal %2d   | %s"
              % (names[i], names[j], cnt["stable"], cnt["shift"], cnt["reversal"], "; ".join(det)))

print()
print("=" * 92)
print("E. 方向分析（只统计配对间非稳定的格子）")
print("=" * 92)
down = up = 0
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        for cid in CIDS:
            for v in VAR:
                r1, r2 = rate(names[i], cid, v), rate(names[j], cid, v)
                if classify(r1, r2) != "stable":
                    delta = r2 - r1
                    if delta < 0:
                        down += 1
                    else:
                        up += 1
print("  全部非稳定移动：向下 %d，向上 %d" % (down, up))
if down + up:
    p = binomtest(min(down, up), down + up, 0.5).pvalue
    print("  sign test p = %.4f" % p)

print()
print("  E4 相对 E1（跳过中间两期）:")
for cid in CIDS:
    for v in VAR:
        c = classify(rate("E1", cid, v), rate("E4", cid, v))
        if c != "stable":
            print("    %-9s %-4s %5.0f%% -> %5.0f%%  %+.0fpp  %s"
                  % (cid, ROMAN[VAR.index(v)], 100 * rate("E1", cid, v),
                     100 * rate("E4", cid, v), 100 * (rate("E4", cid, v) - rate("E1", cid, v)), c))

print()
print("=" * 92)
print("F. sigma 一致率")
print("=" * 92)
for n, _, ps in EPOCHS:
    ag = tot_ = 0
    blanks = 0
    for p in ps:
        if not p.exists():
            continue
        for r in json.load(open(p)):
            if r.get("error") or "blank" not in r:
                continue
            pred = (r.get("finish_reason") == "stop" and not r.get("content_preview", ""))
            ag += (pred == r["blank"]); tot_ += 1
            blanks += bool(r["blank"])
    print("  %s  agreement %d/%d   blank calls %d" % (n, ag, tot_, blanks))
