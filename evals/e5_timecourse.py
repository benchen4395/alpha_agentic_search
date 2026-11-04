#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5 内部时间轨迹 + 簇校正对各项结论的影响。

三问：
  1. E5 内部是否在运行中途切换？若是，E5 的"10 次重复"就不是一个状态。
  2. 论文里唯一一条 finish_reason=length 是哪一格？
  3. 把 E5/E6 改按簇计，趋势检验与触发/清洁分离是否仍然成立？
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
F = {5: "epoch_20261030_reps10.json", 6: "epoch_20261030b_reps10.json"}


def ca(xs, ns):
    xs = np.asarray(xs, float)
    ns = np.asarray(ns, float)
    t = np.arange(len(xs), dtype=float)
    N = ns.sum()
    p = xs.sum() / N
    tb = (ns * t).sum() / N
    num = (ns * (t - tb) * (xs / ns - p)).sum()
    den = (p * (1 - p) * (ns * (t - tb) ** 2).sum()) ** 0.5
    z = num / den
    return float(z), float(2 * (1 - norm.cdf(abs(z))))


data = {}
for e, f in F.items():
    d = json.loads((BD / f).read_text())
    data[e] = [r for r in d if "blank" in r and not r.get("error") and r.get("ts")]

print("=" * 76)
print("问 1：E5 内部时间轨迹（触发格，按时间排序）")
print("=" * 76)
for e in (5, 6):
    d = sorted(data[e], key=lambda r: r["ts"])
    t0 = d[0]["ts"]
    print()
    print("Epoch %d" % e)
    for cell in sorted({(r["cid"], r["variant"]) for r in d}):
        if cell[1] not in EE.NAMED:
            continue
        rows = [r for r in d if (r["cid"], r["variant"]) == cell]
        seq = "".join("1" if r["blank"] else "0" for r in rows)
        mins = [(r["ts"] - t0) / 60 for r in rows]
        # 找序列内部是否发生切换
        switches = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        print("  %s %-8s %s   [%5.1f–%5.1f 分, %d 次切换] %d/%d"
              % (cell[0], cell[1][:6], seq, min(mins), max(mins), switches,
                 seq.count("1"), len(seq)))

print()
print("=" * 76)
print("问 2：finish_reason 非 stop 的记录")
print("=" * 76)
for e in (5, 6):
    bad = [r for r in json.loads((BD / F[e]).read_text())
           if r.get("finish_reason") not in ("stop", None)]
    for r in bad:
        print("  E%d  %s %s  finish_reason=%s  blank=%s  attempt=%d"
              % (e, r["cid"], r["variant"], r["finish_reason"], r.get("blank"), r["attempt"]))
if not any(r.get("finish_reason") not in ("stop", None)
           for e in (5, 6) for r in json.loads((BD / F[e]).read_text())):
    print("  无")

print()
print("=" * 76)
print("问 3：簇校正的影响范围")
print("=" * 76)


def cluster_counts(rows, gap=2):
    rows = sorted(rows, key=lambda r: r["ts"])
    cs, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if b["ts"] - a["ts"] <= gap:
            cur.append(b)
        else:
            cs.append(cur)
            cur = [b]
    cs.append(cur)
    nb = sum(1 for c in cs if sum(bool(r["blank"]) for r in c) * 2 > len(c))
    return nb, len(cs)


for gap in (2, 30):
    print()
    print("GAP = %ds" % gap)
    # 强触发 (i) 逐期：E3/E4 无 ts，按调用；E5/E6 按簇
    xs, ns = [], []
    for e in (3, 4):
        b, n = EE.by_variant(e)["①旧标签+证据"]
        xs.append(b)
        ns.append(n)
    for e in (5, 6):
        rows = [r for r in data[e] if r["variant"] == "①旧标签+证据"]
        b, n = cluster_counts(rows, gap)
        xs.append(b)
        ns.append(n)
    z, p = ca(xs, ns)
    print("  趋势(强触发 i, E3–E6, E5/E6 按簇): %s  z = %.2f, p = %.3g"
          % (" ".join("%d/%d" % (a, b) for a, b in zip(xs, ns)), z, p))

    # 触发 / 清洁分离（E5+E6 合并）
    tb = tn = cb = cn = 0
    for e in (5, 6):
        for cell in {(r["cid"], r["variant"]) for r in data[e]}:
            rows = [r for r in data[e] if (r["cid"], r["variant"]) == cell]
            b, n = cluster_counts(rows, gap)
            if cell[1] in EE.NAMED:
                tb += b
                tn += n
            else:
                cb += b
                cn += n
    psep = fisher_exact([[tb, tn - tb], [cb, cn - cb]])[1]
    print("  E5+E6 触发 vs 清洁（按簇）: %d/%d vs %d/%d, Fisher p = %.3g"
          % (tb, tn, cb, cn, psep))

print()
print("=" * 76)
print("问 4：E5 若只用后半段，与 E6 的对比")
print("=" * 76)
d5 = sorted(data[5], key=lambda r: r["ts"])
t0 = d5[0]["ts"]
span = (d5[-1]["ts"] - t0) / 60
for cut in (0.5, 0.75):
    a = b = na = nb2 = 0
    for cell in {(r["cid"], r["variant"]) for r in d5}:
        if cell[1] not in EE.NAMED:
            continue
        rows = [r for r in d5 if (r["cid"], r["variant"]) == cell]
        for r in rows:
            late = (r["ts"] - t0) / 60 >= span * cut
            if late:
                a += 1 if r["blank"] else 0
                na += 1
    for cell in {(r["cid"], r["variant"]) for r in data[6]}:
        if cell[1] not in EE.NAMED:
            continue
        rows = [r for r in data[6] if (r["cid"], r["variant"]) == cell]
        b += sum(1 for r in rows if r["blank"])
        nb2 += len(rows)
    p = fisher_exact([[b, nb2 - b], [a, na - a]])[1]
    print("  E5 后 %d%%（%d/%d = %.1f%%） vs E6（%d/%d = %.1f%%）：p = %.3f"
          % (int((1 - cut) * 100), a, na, 100 * a / na if na else 0,
             b, nb2, 100 * b / nb2, p))
