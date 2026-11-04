#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最终判别：并发重复之间是否共享隐藏状态。

核心问题
════════
E5/E6 每格 10 次调用由 ThreadPoolExecutor(workers=3) 在几秒内并发发出。
若后端为每个请求独立生成（温度采样），则 10 次是 10 个独立观测；
若后端按 (prompt, 短时窗) 复用某个内部状态，则 10 次是 1 个观测。

判别手段
════════
1. 唯一性：非空答复是否逐条不同（已做，0% 重复 -> 不是缓存）。
2. 簇内一致性：同格相邻 <2 秒的调用，blank 结论是否完全一致。
3. 跨格同期：同一秒内有多个不同变体在跑，若它们结论不同，
   则状态是"每请求"的；若整段时期一起变空，才是服务侧故障。
4. E5 内部切换点：E5 的序列含 0->1 的翻转（如 0000111111），
   说明单格内部存在真实的状态转移，且翻转发生在一个具体时刻。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
data = {}
for e, f in {5: "epoch_20261030_reps10.json", 6: "epoch_20261030b_reps10.json"}.items():
    d = json.loads((BD / f).read_text())
    data[e] = sorted([r for r in d if "blank" in r and not r.get("error") and r.get("ts")],
                     key=lambda r: r["ts"])

print("=" * 78)
print("判别 2：同格相邻 <2s 的调用，blank 是否一致")
print("=" * 78)
for e in (5, 6):
    same = diff = 0
    for cell in {(r["cid"], r["variant"]) for r in data[e]}:
        rows = [r for r in data[e] if (r["cid"], r["variant"]) == cell]
        for a, b in zip(rows, rows[1:]):
            if b["ts"] - a["ts"] <= 2:
                if bool(a["blank"]) == bool(b["blank"]):
                    same += 1
                else:
                    diff += 1
    print("  E%d：相邻 ≤2s 的配对 %d 组，结论相同 %d，不同 %d" % (e, same + diff, same, diff))
print()

print("=" * 78)
print("判别 3：同一时间点上有几个格子，它们是否给出相反结论")
print("=" * 78)
for e in (5, 6):
    t0 = data[e][0]["ts"]
    # 把时间轴切成 1 分钟桶；每个桶记录哪些格子有调用、各自 blank 率
    buckets = defaultdict(lambda: defaultdict(list))
    for r in data[e]:
        buckets[int((r["ts"] - t0) // 60)][(r["cid"], r["variant"])].append(bool(r["blank"]))
    print()
    print("  Epoch %d（每分钟：活跃格数 / 其中 blank 与 mixed 的分布）" % e)
    both = 0
    for m in sorted(buckets):
        cells = buckets[m]
        allblank = [c for c, v in cells.items() if all(v)]
        allfull = [c for c, v in cells.items() if not any(v)]
        mixed = [c for c, v in cells.items() if any(v) and not all(v)]
        if allblank and allfull:
            both += 1
        if len(cells) >= 2:
            print("   %3d 分: %2d 格 | 全空 %d, 全非空 %d, 混合 %d%s"
                  % (m, len(cells), len(allblank), len(allfull), len(mixed),
                     "   <== 同期并存相反状态" if allblank and allfull else ""))
    print("  合计 %d 分钟出现「同一分钟内既有全空格又有全非空格」" % both)
print()

print("=" * 78)
print("判别 4：E5 内部翻转的精确时刻（证明单格在运行中切换）")
print("=" * 78)
t0 = data[5][0]["ts"]
for cell in sorted({(r["cid"], r["variant"]) for r in data[5]}):
    rows = [r for r in data[5] if (r["cid"], r["variant"]) == cell]
    seq = [bool(r["blank"]) for r in rows]
    flips = [(i, seq[i - 1], seq[i]) for i in range(1, len(seq)) if seq[i] != seq[i - 1]]
    if not flips:
        continue
    print("  %s %s" % (cell[0], cell[1][:8]))
    for i, a, b in flips:
        print("      第 %2d 次 -> 第 %2d 次：%d -> %d，时刻 +%.1f 分 -> +%.1f 分（间隔 %.1f 分）"
              % (i, i + 1, a, b,
                 (rows[i - 1]["ts"] - t0) / 60, (rows[i]["ts"] - t0) / 60,
                 (rows[i]["ts"] - rows[i - 1]["ts"]) / 60))
print()

print("=" * 78)
print("判别 5：真实正文长度（在 preview 200 字符截断之上做区分）")
print("=" * 78)
for e in (5, 6):
    b = sum(1 for r in data[e] if r["blank"])
    full = sum(1 for r in data[e] if not r["blank"] and len(r.get("content_preview") or "") >= 200)
    short = [(r["cid"], r["variant"], len(r["content_preview"]))
             for r in data[e] if not r["blank"] and len(r.get("content_preview") or "") < 200]
    print("  E%d：空 %d，正文≥200 字符 %d，正文<200 %d" % (e, b, full, len(short)))
    for s in short:
        print("      %s %s 长度 %d" % (s[0], s[1][:8], s[2]))
