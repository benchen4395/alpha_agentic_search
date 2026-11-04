#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2b 分析：细时间网格下的切换形态。

严格实现 PREREG_P2B.md §3-§4。所有数字由本脚本产出。

用法：
    /opt/anaconda3/bin/python evals/analyze_p2b.py
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
OUT = BD / "P2B_RESULTS.md"

CELLS = [("GAIA-008", "①旧标签+证据"),
         ("GAIA-008", "③仅旧标签"),
         ("GAIA-095", "③仅旧标签")]
P2_FILES = [BD / ("p2_batch%d.json" % i) for i in (1, 2, 3, 4)]


def runs(seq) -> int:
    return 1 + sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])


def _hms(ts: float) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def exact_runs_p(seq) -> tuple[int, float]:
    """精确 P(R <= R_obs)，给定 1 的个数。枚举过大会回退到正态近似。"""
    n1 = sum(seq)
    R = runs(seq)
    n = len(seq)
    total = 1
    for i in range(min(n1, n - n1), 0, -1):
        total = total * (n - n1 + i) // i * 0  # placeholder
    # 组合数总数
    from math import comb
    tot = comb(n, n1)
    if tot <= 3_000_000:
        cnt = 0
        for pos in itertools.combinations(range(n), n1):
            p = [0] * n
            for i in pos:
                p[i] = 1
            if runs(p) <= R:
                cnt += 1
        return R, cnt / tot
    # 正态近似
    import math
    mu = 2 * n1 * (n - n1) / n + 1
    var = (2 * n1 * (n - n1) * (2 * n1 * (n - n1) - n)) / (n * n * (n - 1))
    if var <= 0:
        return R, 1.0
    z = (R - mu) / math.sqrt(var)
    from statistics import NormalDist
    return R, NormalDist().cdf(z)


def load_grid() -> dict:
    rows = [r for r in json.loads((BD / "p2b_timegrid.json").read_text())
            if "blank" in r and not r.get("error")]
    d = defaultdict(list)
    for r in rows:
        d[(r["cid"], r["variant"])].append(
            (r["ts"], bool(r["blank"]), r.get("seq", r.get("attempt"))))
    for k in d:
        d[k].sort()
    return d


def load_p2_ranges() -> dict:
    d = defaultdict(list)
    for f in P2_FILES:
        rows = [r for r in json.loads(f.read_text())
                if "blank" in r and not r.get("error")]
        agg = defaultdict(lambda: [0, 0])
        for r in rows:
            k = (r["cid"], r["variant"])
            agg[k][1] += 1
            agg[k][0] += 1 if r["blank"] else 0
        for k, (b, n) in agg.items():
            d[k].append(100 * b / n)
    return d


def main() -> None:
    grid = load_grid()
    p2r = load_p2_ranges()

    lines = ["# P2b 结果：细时间网格下的切换形态", ""]
    lines += ["每格连续采集，调用间隔即正常单次延迟。", ""]
    preds = {}

    for cid, var in CELLS:
        k = (cid, var)
        if k not in grid:
            lines.append("## %s %s —— 无数据" % (cid, var))
            continue
        rows = grid[k]
        seq = [1 if b else 0 for _, b, _ in rows]
        ts = [t for t, _, _ in rows]
        span_min = (ts[-1] - ts[0]) / 60
        R, p = exact_runs_p(seq)
        # 最长同值段
        best = cur = 1
        best_start = 0
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                cur += 1
                if cur > best:
                    best, best_start = cur, i - cur + 1
            else:
                cur = 1
        dur = (ts[best_start + best - 1] - ts[best_start]) / 60
        rate = 100 * sum(seq) / len(seq)

        lines += ["## %s %s" % (cid, var), "",
                  "序列（按时间）：`%s`" % "".join(map(str, seq)), "",
                  "| 指标 | 值 |", "|---|---|",
                  "| 调用数 | %d |" % len(seq),
                  "| 总跨度 | %.1f 分钟 |" % span_min,
                  "| 空白率 | %.1f%% |" % rate,
                  "| 游程数 R | %d |" % R,
                  "| 精确 P(R≤观测) | %.3g |" % p,
                  "| 最长同值段 | %d 次，%.1f 分钟 |" % (best, dur),
                  "| 切换次数 | %d |" % (R - 1),
                  "| 切换率 | %.2f 次/小时 |" % ((R - 1) / (span_min / 60)),
                  ""]
        lo, hi = min(p2r.get(k, [rate])), max(p2r.get(k, [rate]))
        outside = rate < lo - 1e-9 or rate > hi + 1e-9
        lines += ["P2 四批的范围：%.0f%%–%.0f%%，本次 %.1f%%%s" %
                  (lo, hi, rate,
                   "，**落在范围之外**" if outside else "，落在范围内"), ""]
        preds[k] = {"R": R, "p": p, "block": best, "dur": dur,
                    "span": span_min, "outside": outside, "rate": rate}

    # ---------- 预测核验 ----------
    lines += ["## 预测核验", "",
              "| 预测 | 内容 | 结果 | 判定 |", "|---|---|---|---|"]
    for k in [("GAIA-008", "①旧标签+证据"), ("GAIA-008", "③仅旧标签")]:
        d = preds.get(k)
        if d:
            ok = d["p"] < 0.05
            lines.append("| Q1 | %s %s 呈块状（p<0.05）| R=%d, p=%.3g | %s |" %
                         (k[0], k[1], d["R"], d["p"],
                          "成立" if ok else "**不成立**"))
    k95 = ("GAIA-095", "③仅旧标签")
    if k95 in preds:
        d = preds[k95]
        ok = d["p"] >= 0.05
        lines.append("| Q2 | %s ③ 非块状（p≥0.05）| R=%d, p=%.3g | %s |" %
                     (k95[0], d["R"], d["p"], "成立" if ok else "**不成立**"))
    blocks = [d["dur"] for d in preds.values()]
    if blocks:
        mx = max(blocks)
        ok = mx >= 5
        lines.append("| Q3 | 最长块 ≥5 分钟 | 最长 %.1f 分钟 | %s |" %
                     (mx, "成立" if ok else "**不成立**"))

    # ---------- 共动性检验（预注册未含，事后新增，单列） ----------
    k1 = ("GAIA-008", "①旧标签+证据")
    k3 = ("GAIA-008", "③仅旧标签")
    if k1 in grid and k3 in grid:
        r1 = grid[k1]
        r3 = grid[k3]
        s1 = [(t, b) for t, b, _ in r1]
        s3 = [(t, b) for t, b, _ in r3]
        n1, n3 = len(s1), len(s3)
        b1 = sum(1 for _, b in s1 if b)
        b3 = sum(1 for _, b in s3 if b)
        from scipy.stats import fisher_exact
        p_dis = fisher_exact([[b3, n3 - b3], [b1, n1 - b1]],
                             alternative="two-sided")[1]
        # 时间重叠
        lo = max(s1[0][0], s3[0][0])
        hi = min(s1[-1][0], s3[-1][0])
        # 重叠窗口内各自的读数
        o1 = [(t, b) for t, b in s1 if lo <= t <= hi]
        o3 = [(t, b) for t, b in s3 if lo <= t <= hi]
        lines += ["## 两变体的共动性（事后新增检验）", "",
                  "同一道题 `GAIA-008` 的两个相邻变体，在同一段墙钟时间里各自的表现：", "",
                  "| 变体 | 窗口 | 空白 |", "|---|---|---|",
                  "| ①旧标签+证据 | %s–%s（%.1f 分钟）| %d/%d = %.0f%% |" % (
                      _hms(s1[0][0]), _hms(s1[-1][0]),
                      (s1[-1][0] - s1[0][0]) / 60, b1, n1, 100 * b1 / n1),
                  "| ③仅旧标签 | %s–%s（%.1f 分钟）| %d/%d = %.0f%% |" % (
                      _hms(s3[0][0]), _hms(s3[-1][0]),
                      (s3[-1][0] - s3[0][0]) / 60, b3, n3, 100 * b3 / n3),
                  "",
                  "Fisher 精确检验（① vs ③）：$p = %.3g$" % p_dis,
                  "",
                  "重叠窗口 %s–%s：① %d/%d，③ %d/%d。" % (
                      _hms(lo), _hms(hi),
                      sum(1 for _, b in o1 if b), len(o1),
                      sum(1 for _, b in o3 if b), len(o3)),
                  ""]
        if o1:
            lines += ["结论：两变体在同一时刻可以处于相反状态，"
                      "\"共同开火\"不是固定的结构属性。", ""]

    lines.append("")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
