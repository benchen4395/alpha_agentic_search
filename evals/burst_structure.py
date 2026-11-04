#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""爆发簇分析：检验"每格 10 次重复"是否真是 10 个独立样本。

动机
════
排查 E6 时间戳时发现同一格的 10 次调用并非均匀展开，而是集中在少数几个
瞬时窗口里（部分调用彼此相隔 <1 秒）。若这些并发调用共享同一后端状态，
则它们高度相关，"10 次重复"的有效样本量远小于 10，二项检验的区间会偏窄。

做法
════
把同一格内相邻间隔 < GAP 秒的调用合并为一个"爆发簇"（burst）。
有效独立样本量 ≈ 簇数。然后：
  1. 报告每簇的 blank 比例——若簇内完全一致，说明是簇级状态而非逐次抽样；
  2. 用簇作为单位重算触发组对比（保守口径：簇内取多数）。

GAP 取 2 秒和 30 秒两档，结论需对阈值不敏感。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
FILES = {5: "epoch_20261030_reps10.json", 6: "epoch_20261030b_reps10.json"}


def bursts(rows, gap):
    """按时间顺序把相邻间隔 <= gap 秒的调用聚成簇。"""
    rows = sorted(rows, key=lambda r: r["ts"])
    out, cur = [], [rows[0]]
    for a, b in zip(rows, rows[1:]):
        if b["ts"] - a["ts"] <= gap:
            cur.append(b)
        else:
            out.append(cur)
            cur = [b]
    out.append(cur)
    return out


for e, f in FILES.items():
    d = json.loads((BD / f).read_text())
    d = [r for r in d if "blank" in r and not r.get("error") and r.get("ts")]
    by_cell = defaultdict(list)
    for r in d:
        by_cell[(r["cid"], r["variant"])].append(r)

    print("=" * 72)
    print("Epoch %d —— 每格 %d 条记录" % (e, len(d)))
    print("=" * 72)

    for gap in (2, 30):
        nb = nn = 0
        unanimous = total_bursts = 0
        for cell, rows in sorted(by_cell.items()):
            bs = bursts(rows, gap)
            total_bursts += len(bs)
            for b in bs:
                vals = [bool(r["blank"]) for r in b]
                if len(vals) > 1 and len(set(vals)) == 1:
                    unanimous += 1
                if cell[1] in EE.NAMED:
                    nb += 1 if sum(vals) * 2 > len(vals) else 0
                    nn += 1
        print("  gap=%2ds : %d 个格子 -> %d 个爆发簇（平均 %.1f 簇/格）；"
              "簇内完全一致的占 %d/%d = %.0f%%"
              % (gap, len(by_cell), total_bursts, total_bursts / len(by_cell),
                 unanimous, total_bursts, 100 * unanimous / total_bursts))
        if gap == 30:
            print("           触发组按簇计：%d/%d = %.1f%%（按调用计 10 次/格见下）"
                  % (nb, nn, 100 * nb / nn if nn else 0))
    print()

    # 逐格：簇数与簇内一致性
    print("  逐格明细（gap=2s）")
    print("  %-12s %-10s %5s %5s  %s" % ("cid", "variant", "calls", "bursts", "簇内序列"))
    for cell, rows in sorted(by_cell.items()):
        bs = bursts(rows, 2)
        pat = " ".join("".join("1" if r["blank"] else "0" for r in b) for b in bs)
        print("  %-12s %-10s %5d %5d  %s" % (cell[0], cell[1][:8], len(rows), len(bs), pat))
    print()

print("=" * 72)
print("解读：若簇内序列几乎全是 0000 / 1111，说明空答在簇级别上确定，")
print("      10 次调用携带的独立信息 ≈ 簇数（约 2–4），而非 10。")
print("=" * 72)
