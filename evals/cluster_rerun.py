#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按簇重算：把"每格 10 次重复"还原为真实独立观测数。

问题
════
E5/E6 的重复调用是并发发出的，同一格 10 次里有 6 次落在同一秒内。
含 6 次同秒调用的那 10 条记录，其有效独立样本量接近簇数（2–4），不是 10。
若按 10 计，二项/Fisher 的 n 被放大 3–4 倍，p 值系统性偏小。

做法
════
以"爆发簇"为单位（同格相邻间隔 <= GAP 秒合并），
簇内取多数作为该簇的读数，再在簇层面做 Fisher。

同时给出：
  * 按调用（论文现口径）
  * 按簇（保守口径）
两者并列，看结论是否对口径敏感。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
FILES = {5: "epoch_20261030_reps10.json", 6: "epoch_20261030b_reps10.json"}
GAP = 30


def clusters(rows):
    rows = sorted(rows, key=lambda r: r["ts"])
    out, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if b["ts"] - a["ts"] <= GAP:
            cur.append(b)
        else:
            out.append(cur)
            cur = [b]
    out.append(cur)
    return out


def cluster_reading(rows):
    """返回 (簇内为 blank 的簇数, 总簇数)"""
    nb = nn = 0
    for c in clusters(rows):
        vals = [bool(r["blank"]) for r in c]
        nn += 1
        nb += 1 if sum(vals) * 2 > len(vals) else 0
    return nb, nn


print("=" * 74)
print("按爆发簇重算（GAP = %ds；簇内多数裁决）" % GAP)
print("=" * 74)

data = {}
for e, f in FILES.items():
    d = json.loads((BD / f).read_text())
    d = [r for r in d if "blank" in r and not r.get("error") and r.get("ts")]
    by = defaultdict(list)
    for r in d:
        by[(r["cid"], r["variant"])].append(r)
    data[e] = by

print()
print("单格：按调用 vs 按簇")
print("%-8s %-10s %-10s %s" % ("epoch", "cell", "按调用", "按簇"))
for e in (5, 6):
    for cell in sorted(data[e]):
        rows = data[e][cell]
        cb = sum(1 for r in rows if r["blank"])
        kb, kn = cluster_reading(rows)
        flag = "  <-- 夸大" if kn <= 3 and len(rows) >= 8 else ""
        print("%-8s %-10s %-10s %s%s"
              % ("E%d" % e, cell[0][5:] + cell[1][:3],
                 "%d/%d" % (cb, len(rows)), "%d/%d" % (kb, kn), flag))
print()

print("触发组：两种口径的对照")
print("%-10s %-16s %-16s" % ("比较", "按调用 (n)", "按簇 (n)"))
rows_out = {}
for e in (5, 6):
    cb = cn = kb = kn = 0
    for cell, rows in data[e].items():
        if cell[1] not in EE.NAMED:
            continue
        cb += sum(1 for r in rows if r["blank"])
        cn += len(rows)
        a, b = cluster_reading(rows)
        kb += a
        kn += b
    rows_out[e] = (cb, cn, kb, kn)
    print("  E%d       %-16s %-16s" % (e, "%d/%d" % (cb, cn), "%d/%d" % (kb, kn)))

p_call = fisher_exact([[rows_out[6][0], rows_out[6][1] - rows_out[6][0]],
                       [rows_out[5][0], rows_out[5][1] - rows_out[5][0]]])[1]
p_cl = fisher_exact([[rows_out[6][2], rows_out[6][3] - rows_out[6][2]],
                     [rows_out[5][2], rows_out[5][3] - rows_out[5][2]]])[1]
print()
print("E5→E6 触发组：")
print("  按调用：%.1f%% -> %.1f%%，Fisher p = %.4g"
      % (100 * rows_out[5][0] / rows_out[5][1], 100 * rows_out[6][0] / rows_out[6][1], p_call))
print("  按簇  ：%.1f%% -> %.1f%%，Fisher p = %.4g"
      % (100 * rows_out[5][2] / rows_out[5][3], 100 * rows_out[6][2] / rows_out[6][3], p_cl))
print()

# 清洁组按簇
print("清洁组：")
for e in (5, 6):
    cb = cn = kb = kn = 0
    for cell, rows in data[e].items():
        if cell[1] not in EE.CLEAN:
            continue
        cb += sum(1 for r in rows if r["blank"])
        cn += len(rows)
        a, b = cluster_reading(rows)
        kb += a
        kn += b
    print("  E%d  按调用 %d/%d   按簇 %d/%d" % (e, cb, cn, kb, kn))
print()

# 敏感度：GAP 扫描
print("GAP 敏感度（触发组 E5 -> E6，Fisher p）")
print("%-8s %-14s %-14s %s" % ("GAP", "E5 簇", "E6 簇", "p"))
for gap in (2, 5, 10, 15, 30, 60, 120):
    vals = {}
    for e in (5, 6):
        nb = nn = 0
        for cell, rows in data[e].items():
            if cell[1] not in EE.NAMED:
                continue
            rows = sorted(rows, key=lambda r: r["ts"])
            cur = [rows[0]]
            cs = []
            for a, b in zip(rows, rows[1:]):
                if b["ts"] - a["ts"] <= gap:
                    cur.append(b)
                else:
                    cs.append(cur)
                    cur = [b]
            cs.append(cur)
            for c in cs:
                v = [bool(r["blank"]) for r in c]
                nn += 1
                nb += 1 if sum(v) * 2 > len(v) else 0
        vals[e] = (nb, nn)
    p = fisher_exact([[vals[6][0], vals[6][1] - vals[6][0]],
                      [vals[5][0], vals[5][1] - vals[5][0]]])[1]
    print("%-8s %-14s %-14s %.4f"
          % ("%ds" % gap, "%d/%d" % vals[5], "%d/%d" % vals[6], p))
