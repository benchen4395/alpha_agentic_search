#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""保留序列的权威数字表。所有改稿数字必须来自这里，不得凭记忆。

进入规则（与论文一致，节点窗口经订正为 2026-10-29 20:00--22:00）：
  - 窗口内或窗口后 24h 内的读数排除；
  - 采集中断、分两段的读数排除。
被排除：Oct30 02:00（+4.1h）、Oct30 16:30（+18.6h）、Nov1（中断）。
被保留：Oct14、Oct25、Oct27、Oct28、Oct31、Nov2、Nov3、Nov4。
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
TRIGGER = ["①旧标签+证据", "③仅旧标签"]
CLEAN = [v for v in ORDER if v not in TRIGGER]
CIDS = ["GAIA-008", "GAIA-095", "GAIA-096"]

# key, 日期文字, 文件, reps, 距首期天数
SERIES = [
    ("R1", "Oct~14", ["diag_report.json"], 2, 0),
    ("R2", "Oct~25", ["tag_cross_model.json", "tag_gaia095_backfill.json"], 4, 11),
    ("R3", "Oct~27", ["epoch_20261027_reps10.json"], 10, 13),
    ("R4", "Oct~28", ["_void_node_change/epoch_20261028_reps10.json"], 10, 14),
    ("R5", "Oct~31", ["epoch_20261031_reps10.json"], 10, 17),
    ("R6", "Nov~2", ["epoch_20261102_reps10.json"], 10, 19),
    ("R7", "Nov~3", ["epoch_20261103_reps10.json"], 10, 20),
    ("R8", "Nov~4", ["epoch_20261104_reps10.json"], 10, 21),
    ("R9", "Nov~8", ["epoch_20261108_reps10.json"], 10, 25),
]


def load(files, epoch1=False):
    agg = defaultdict(lambda: [0, 0])
    sig = 0
    blanks = 0
    for f in files:
        p = BD / f
        if not p.exists():
            print("  !! 缺文件 %s" % f)
            continue
        for r in json.loads(p.read_text()):
            if r.get("error"):
                continue
            if not epoch1 and r.get("model") not in (None, "claude-opus-5"):
                continue
            c = agg[(r["cid"], r["variant"])]
            c[1] += 1
            if r.get("blank"):
                c[0] += 1
                blanks += 1
                if (r.get("finish_reason") == "stop"
                        and (r.get("reasoning_chars") or 0) == 0):
                    sig += 1
    return agg, sig, blanks


def main() -> int:
    data = {}
    meta = {}
    for key, date, files, reps, off in SERIES:
        agg, sig, bl = load(files, epoch1=(key == "R1"))
        data[key] = agg
        meta[key] = (date, reps, off, sig, bl)

    labels = [k for k, *_ in SERIES]
    print("=" * 96)
    print("A. 池化率")
    print("%-4s %-7s %-4s %-22s %-22s %s"
          % ("", "日期", "reps", "触发组 (i)+(iii)", "干净组 (ii)(iv)(v)(vi)", "差"))
    print("-" * 96)
    pooled = {}
    for k in labels:
        tb = sum(data[k][(c, v)][0] for c in CIDS for v in TRIGGER)
        tn = sum(data[k][(c, v)][1] for c in CIDS for v in TRIGGER)
        cb = sum(data[k][(c, v)][0] for c in CIDS for v in CLEAN)
        cn = sum(data[k][(c, v)][1] for c in CIDS for v in CLEAN)
        pooled[k] = (tb, tn, cb, cn)
        date, reps, off, sig, bl = meta[k]
        print("%-4s %-7s %-4d %3d/%-3d = %6.1f%%      %3d/%-3d = %5.1f%%       %+6.1f   σ %d/%d"
              % (k, date, reps, tb, tn, 100 * tb / tn, cb, cn,
                 100 * cb / cn, 100 * tb / tn - 100 * cb / cn, sig, bl))

    print("\n" + "=" * 96)
    print("B. 触发组逐格（6 格 × %d 期）" % len(labels))
    print("%-10s %-8s %s" % ("题", "变体", "  ".join("%-7s" % k for k in labels)))
    print("-" * 96)
    seqs = {}
    for cid in CIDS:
        for v in TRIGGER:
            parts = []
            seq = []
            for k in labels:
                b, n = data[k][(cid, v)]
                parts.append("%2d/%-2d" % (b, n) if n else "  -  ")
                seq.append((b, n))
            seqs[(cid, v)] = seq
            rates = [100 * b / n for b, n in seq]
            print("%-10s %-8s %s   跨度 %3.0f"
                  % (cid, v[:4], "  ".join("%-7s" % x for x in parts),
                     max(rates) - min(rates)))

    print("\n" + "=" * 96)
    print("C. 相邻转移")
    print("%-12s %-8s %-8s %-8s %s" % ("区间", "移动格", "上", "下", "最大单步"))
    print("-" * 96)
    up_t = dn_t = 0
    for i in range(len(labels) - 1):
        a, b = labels[i], labels[i + 1]
        moved = up = dn = 0
        big = 0.0
        for cid in CIDS:
            for v in ORDER:
                ba, na = data[a][(cid, v)]
                bb, nb = data[b][(cid, v)]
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
        up_t += up
        dn_t += dn
        print("%-12s %-8d %-8d %-8d %3.0f 点"
              % ("%s->%s" % (a, b), moved, up, dn, big))
    print("合计：上 %d / 下 %d" % (up_t, dn_t))

    print("\n" + "=" * 96)
    print("D. 全期保持不变（18 格）")
    stable = []
    for cid in CIDS:
        for v in ORDER:
            rates = {100 * data[k][(cid, v)][0] / data[k][(cid, v)][1]
                     for k in labels if data[k][(cid, v)][1]}
            if len(rates) == 1:
                b, n = data[labels[0]][(cid, v)]
                stable.append((cid, v, 100 * b / n, b, n))
    for cid, v, r, b, n in stable:
        print("  %-10s %-16s 恒为 %d/%d = %.0f%%" % (cid, v, b, n, r))
    print("  共 %d / 18 格" % len(stable))
    print("  其中触发组不变：%d 格"
          % sum(1 for c, v, *_ in stable if v in TRIGGER))

    print("\n" + "=" * 96)
    print("E. 分类（%d 期）" % len(labels))
    cls_cnt = defaultdict(int)
    for cid in CIDS:
        for v in ORDER:
            seq = [(data[k][(cid, v)]) for k in labels]
            if any(n == 0 for b, n in seq):
                continue
            rates = [b / n for b, n in seq]
            if max(rates) >= 0.50 and min(rates) == 0.0:
                cls = "reversal"
            elif max(rates) - min(rates) >= 0.25:
                cls = "shift"
            else:
                cls = "stable"
            cls_cnt[cls] += 1
    print("  reversal=%d  shift=%d  stable=%d"
          % (cls_cnt["reversal"], cls_cnt["shift"], cls_cnt["stable"]))

    print("\n" + "=" * 96)
    print("F. 相邻读数是否有完全相同的 18 格向量")
    for i in range(len(labels) - 1):
        a, b = labels[i], labels[i + 1]
        same = sum(1 for cid in CIDS for v in ORDER
                   if tuple(data[a][(cid, v)]) == tuple(data[b][(cid, v)]))
        print("  %s->%s  完全相同 %d/18" % (a, b, same))

    out = BD / "SERIES_NUMBERS.json"
    out.write_text(json.dumps({
        "pooled": {k: pooled[k] for k in labels},
        "meta": meta,
        "trigger_seqs": {"%s|%s" % k: v for k, v in seqs.items()},
    }, ensure_ascii=False, indent=1))
    print("\n已写出 %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
