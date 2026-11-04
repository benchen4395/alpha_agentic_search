#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按论文公布的进入规则，把全部可用读数排成一条序列并计算。

规则（论文原文）：
  R1  落在后端节点变更窗口之内或紧邻之后的读数不得进入。
      实际窗口经订正为 2026-10-29 20:00–22:00（见 evals/epoch_ledger.py）。
  R2  采集过程本身被中断、分成两段的读数不得进入（协议缺陷，非被测系统）。

本文档把 R1 的「紧邻之后」量化为 24 小时，因为这是论文已保留的
Oct~31 读数（滞后 26.5h）与已排除的 Oct~30 二读（滞后 4.1h 与 18.6h）
之间唯一能自洽切分的位置，且 24h 是一个可审计的整数。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BD = ROOT / "evals/out/blank_diag"

ORDER = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
         "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
TRIGGER = {"①旧标签+证据", "③仅旧标签"}
CIDS = ["GAIA-008", "GAIA-095", "GAIA-096"]

# (key, date, files, reps, 说明)
SERIES = [
    ("R1", "2026-10-14", ["diag_report.json"], 2, "基线"),
    ("R2", "2026-10-25", ["tag_cross_model.json", "tag_gaia095_backfill.json"], 4, ""),
    ("R3", "2026-10-27", ["epoch_20261027_reps10.json"], 10, ""),
    ("R4", "2026-10-28", ["_void_node_change/epoch_20261028_reps10.json"], 10, ""),
    ("R5", "2026-10-31", ["epoch_20261031_reps10.json"], 10, ""),
    ("R6", "2026-11-02", ["epoch_20261102_reps10.json"], 10, ""),
    ("R7", "2026-11-03", ["epoch_20261103_reps10.json"], 10, ""),
    ("R8", "2026-11-04", ["epoch_20261104_reps10.json"], 10, ""),
]
EXCLUDED = [
    ("X1", "2026-10-30 02:00", "_void_node_change/epoch_20261030_reps10.json",
     "节点变更后 4.1h"),
    ("X2", "2026-10-30 16:30", "_void_node_change/epoch_20261030b_reps10.json",
     "节点变更后 18.6h"),
    ("X3", "2026-11-01", "_void_superseded/epoch_20261101_reps10.split.json",
     "采集被中断，分两段"),
]


def load(files, need_model=True):
    agg = defaultdict(lambda: [0, 0])
    rows = 0
    for f in files:
        p = BD / f
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            if r.get("error"):
                continue
            if need_model and r.get("model") not in (None, "claude-opus-5"):
                continue
            rows += 1
            c = agg[(r["cid"], r["variant"])]
            c[1] += 1
            if r.get("blank"):
                c[0] += 1
    return agg, rows


def classify(seq):
    """seq: list of (blank, n)。返回 reversal / shift / stable。"""
    rates = [b / n if n else None for b, n in seq]
    if any(r is None for r in rates):
        return None
    if max(rates) >= 0.50 and min(rates) == 0.0:
        return "reversal"
    if max(rates) - min(rates) >= 0.25:
        return "shift"
    return "stable"


def main() -> int:
    data = {}
    for key, date, files, reps, note in SERIES:
        agg, n = load(files, need_model=(reps > 2))
        data[key] = agg
        print("%s %s  reps=%-2d  rows=%d" % (key, date, reps, n))

    labels = [k for k, *_ in SERIES]
    print("\n" + "=" * 92)
    print("逐格读数（触发组）")
    print("%-10s %-16s %s" % ("题", "变体", "  ".join("%-6s" % k for k in labels)))
    print("-" * 92)
    cells = []
    for cid in CIDS:
        for v in ("①旧标签+证据", "③仅旧标签"):
            vals = []
            seq = []
            for k in labels:
                b, n = data[k].get((cid, v), [0, 0])
                vals.append("%2d/%-2d" % (b, n) if n else "  -  ")
                if n:
                    seq.append((b, n))
            cls = classify(seq)
            cells.append((cid, v, [data[k].get((cid, v), [0, 0]) for k in labels], cls))
            print("%-10s %-16s %s   %s"
                  % (cid, v[:8], "  ".join("%-6s" % x for x in vals), cls))

    print("\n" + "=" * 92)
    print("池化")
    print("%-4s %-6s %-18s %-18s %-7s" % ("", "reps",
                                          "触发组", "干净组", "占比差"))
    for k in labels:
        tb = sum(data[k][(c, v)][0] for c in CIDS for v in TRIGGER)
        tn = sum(data[k][(c, v)][1] for c in CIDS for v in TRIGGER)
        cb = sum(data[k][(c, v)][0] for c in CIDS for v in ORDER if v not in TRIGGER)
        cn = sum(data[k][(c, v)][1] for c in CIDS for v in ORDER if v not in TRIGGER)
        print("%-4s %-6d %3d/%-3d = %6.1f%%    %3d/%-3d = %5.1f%%    %+6.1f"
              % (k, dict((x[0], x[3]) for x in SERIES)[k], tb, tn,
                 100 * tb / tn if tn else 0, cb, cn,
                 100 * cb / cn if cn else 0,
                 (100 * tb / tn - 100 * cb / cn) if tn and cn else 0))

    # 分类统计
    print("\n" + "=" * 92)
    print("跨全序列的格分类（%d 期，%d 个相邻对）" % (len(labels), len(labels) - 1))
    cnt = defaultdict(int)
    for cid, v, seq, cls in cells:
        cnt[cls] += 1
        print("  %-10s %-12s %-10s %s" % (cid, v[:6], cls,
                                          " ".join("%d/%d" % (b, n) for b, n in seq)))
    print("  reversal=%d  shift=%d  stable=%d" % (cnt["reversal"], cnt["shift"], cnt["stable"]))

    # 相邻转移
    print("\n" + "=" * 92)
    print("相邻转移：移动的格数与方向")
    tot_up = tot_dn = 0
    for i in range(len(labels) - 1):
        a, b = labels[i], labels[i + 1]
        moved, up, dn, big = 0, 0, 0, 0
        for cid, v, seq, _ in cells:
            ba, na = seq[i]
            bb, nb = seq[i + 1]
            if not (na and nb):
                continue
            ra, rb = 100 * ba / na, 100 * bb / nb
            if abs(ra - rb) > 1e-9:
                moved += 1
                if rb > ra:
                    up += 1
                else:
                    dn += 1
            big = max(big, abs(ra - rb))
        tot_up += up
        tot_dn += dn
        print("  %s -> %s  移动 %d/6  （上 %d / 下 %d）  最大单步 %3.0f 点"
              % (a, b, moved, up, dn, big))
    print("  合计方向：上 %d / 下 %d" % (tot_up, tot_dn))

    # 恰好保持的格（全期不变）
    print("\n" + "=" * 92)
    print("全序列保持不变的格")
    for cid, v, seq, _ in cells:
        rs = {b / n if n else None for b, n in seq}
        if len(rs) == 1:
            b, n = seq[0]
            print("  %-10s %-8s 恒为 %d/%d = %.0f%%" % (cid, v[:6], b, n, 100 * b / n))

    out = BD / "SERIES_8.json"
    out.write_text(json.dumps({
        "labels": labels,
        "cells": [{"cid": c, "variant": v, "seq": s, "class": cl}
                  for c, v, s, cl in cells],
    }, ensure_ascii=False, indent=1))
    print("\n已写出 %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
