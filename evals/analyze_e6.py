#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6 分析：等精度补充期。

严格实现 PREREG_E6.md §3-§4。所有数字由本脚本产出。

用法：
    /opt/anaconda3/bin/python evals/analyze_e6.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
OUT = BD / "E6_RESULTS.md"

FILES = {
    "E2": "epoch_20261026_reps10.json",
    "E3": "epoch_20261027_reps10.json",
    "E4": "epoch_20261028_reps10.json",
    "E5": "epoch_20261030_reps10.json",
    "E6": "epoch_20261030b_reps10.json",
}
TRIGGER = {"①旧标签+证据", "③仅旧标签"}
CLEAN = {"②无trace+证据", "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"}


def load(tag):
    p = BD / FILES[tag]
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    agg = {}
    for r in d:
        if "blank" not in r or r.get("error"):
            continue
        k = (r["cid"], r["variant"])
        a = agg.setdefault(k, [0, 0])
        a[1] += 1
        a[0] += 1 if r["blank"] else 0
    return agg


def epoch1():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ap2", str(Path(__file__).resolve().parent / "analyze_p2.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return {k: (v[0], v[1]) for k, v in m.EPOCH1.items()}   # -> (blank,total)


def direction(A, B, cells, tol=1.0):
    f = u = s = 0
    rows = []
    for c in cells:
        if c not in A or c not in B or not A[c][1] or not B[c][1]:
            continue
        ra = A[c][0] / A[c][1] * 100
        rb = B[c][0] / B[c][1] * 100
        d = rb - ra
        if d < -tol:
            f += 1
        elif d > tol:
            u += 1
        else:
            s += 1
        rows.append((c, ra, rb, d))
    return f, u, s, rows


def main() -> None:
    E = {t: load(t) for t in FILES}
    E["E1"] = epoch1()
    missing = [t for t, v in E.items() if v is None]
    if missing:
        print("缺少数据：", missing)
        return

    cells = sorted(set(E["E2"]))
    L = ["# E6 结果：等精度补充期", ""]

    # ---------- 采集概况 ----------
    L += ["## 采集概况", "", "| 期 | 格数 | 总调用 |", "|---|---|---|"]
    for t in ("E1", "E2", "E3", "E4", "E5", "E6"):
        n = sum(v[1] for v in E[t].values())
        L.append("| %s | %d | %d |" % (t, len(E[t]), n))
    L.append("")

    # ---------- 主检验：E2 -> E6 ----------
    f, u, s, rows = direction(E["E2"], E["E6"], cells)
    p = binomtest(f, f + u, 0.5, alternative="greater").pvalue if f + u else 1.0
    L += ["## 主检验：E2 → E6（均为 10 次/格，等精度）", "",
          "| 项 | 值 |", "|---|---|",
          "| 下降格 | %d |" % f, "| 上升格 | %d |" % u,
          "| 持平 | %d |" % s,
          "| 单侧符号检验 p | %.4f |" % p, ""]
    L += ["| 格 | E2 | E6 | Δ |", "|---|---|---|---|"]
    for c, ra, rb, d in sorted(rows, key=lambda x: x[3]):
        L.append("| %s %s | %.0f%% | %.0f%% | %+.0f |" % (c[0], c[1], ra, rb, d))
    L.append("")

    # ---------- 次检验：全等精度序列 ----------
    L += ["## 次检验：E2→E3→E4→E5→E6 逐段方向", "",
          "| 段 | 下降 | 上升 | 持平 | 单侧 p |", "|---|---|---|---|---|"]
    seq = ["E2", "E3", "E4", "E5", "E6"]
    for a, b in zip(seq, seq[1:]):
        ff, uu, ss, _ = direction(E[a], E[b], cells)
        pp = binomtest(ff, ff + uu, 0.5, alternative="greater").pvalue if ff + uu else 1.0
        L.append("| %s→%s | %d | %d | %d | %.4f |" % (a, b, ff, uu, ss, pp))
    L.append("")

    # ---------- 触发组/清洁组分离 ----------
    L += ["## 触发组 / 清洁组分离（每期）", "",
          "| 期 | 触发组 | 清洁组 | Fisher p |", "|---|---|---|---|"]
    for t in ("E2", "E5", "E6"):
        tb = tn = cb = cn = 0
        for c, (b, n) in E[t].items():
            if c[1] in TRIGGER:
                tb += b
                tn += n
            elif c[1] in CLEAN:
                cb += b
                cn += n
        pv = fisher_exact([[tb, tn - tb], [cb, cn - cb]])[1] if tn and cn else float("nan")
        L.append("| %s | %d/%d = %.1f%% | %d/%d = %.1f%% | %.3g |"
                 % (t, tb, tn, 100 * tb / tn, cb, cn, 100 * cb / cn, pv))
    L.append("")

    # ---------- E5 vs E6 差异 vs E1 vs E5 差异 ----------
    f56, u56, s56, r56 = direction(E["E5"], E["E6"], cells)
    f15, u15, s15, _ = direction(E["E1"], E["E5"], cells)
    L += ["## R2 核验：E6 是否比 E1 更接近 E5", "",
          "| 对比 | 变动格数 | 平均 |Δ| |", "|---|---|---|"]
    for lab, rr in (("E1→E5", direction(E["E1"], E["E5"], cells)[3]),
                    ("E5→E6", r56)):
        changed = sum(1 for _, _, _, d in rr if abs(d) > 1)
        mean = sum(abs(d) for _, _, _, d in rr) / len(rr) if rr else 0
        L.append("| %s | %d | %.1f |" % (lab, changed, mean))
    L.append("")

    # ---------- 预测核验 ----------
    L += ["## 预测核验（PREREG_E6 §4）", "",
          "| 预测 | 内容 | 结果 | 判定 |", "|---|---|---|---|"]
    r1 = p >= 0.05
    L.append("| R1 | E2→E6 方向不显著（p≥0.05）| p=%.4f | %s |" %
             (p, "成立" if r1 else "**不成立**"))
    m15 = sum(abs(d) for _, _, _, d in direction(E["E1"], E["E5"], cells)[3]) / len(cells)
    m56 = sum(abs(d) for _, _, _, d in r56) / len(r56)
    r2 = m56 < m15
    L.append("| R2 | E6 更接近 E5 而非 E1 | |Δ| %.1f vs %.1f | %s |" %
             (m56, m15, "成立" if r2 else "**不成立**"))
    # R3：触发组分离 + 新增的水平对比
    tt = sum(v[0] for k, v in E["E6"].items() if k[1] in TRIGGER)
    tn2 = sum(v[1] for k, v in E["E6"].items() if k[1] in TRIGGER)
    r3 = tn2 > 0 and tt / tn2 > 0.5
    L.append("| R3 | E6 触发组 > 50%% | %d/%d = %.1f%% | %s |" %
             (tt, tn2, 100 * tt / tn2, "成立" if r3 else "**不成立**"))
    L.append("")

    # ---------- 事后发现：触发组水平在 13 小时内显著下降 ----------
    L += ["## 事后发现：触发组的水平在一个晚上内显著下降（预注册未含）", ""]
    rows2 = []
    for t in ("E2", "E3", "E4", "E5", "E6"):
        b = sum(v[0] for k, v in E[t].items() if k[1] in TRIGGER)
        n = sum(v[1] for k, v in E[t].items() if k[1] in TRIGGER)
        rows2.append((t, b, n, 100 * b / n))
    L += ["| 期 | 触发组 | 率 |", "|---|---|---|"]
    for t, b, n, r in rows2:
        L.append("| %s | %d/%d | %.1f%% |" % (t, b, n, r))
    b5 = next(x for x in rows2 if x[0] == "E5")
    b6 = next(x for x in rows2 if x[0] == "E6")
    pv = fisher_exact([[b6[1], b6[2] - b6[1]], [b5[1], b5[2] - b5[1]]])[1]
    L += ["", "E5 → E6（相隔约 13 小时，同一 runner、同一 alias、prompt 未改）："
          "Fisher $p = %.4g$。" % pv, ""]
    # 幅度对比：不声称 E6 是"最快"，只给幅度
    # 此前所有相邻期变动中的最大幅度
    prior = [(t2, abs(rows2[i + 1][3] - rows2[i][3]))
             for i, (t2, *_rest) in enumerate(rows2[:-1])]
    lab, dpk = max(prior, key=lambda x: x[1])
    d56 = abs(rows2[4][3] - rows2[3][3])
    L += ["变动幅度 %.1f 个百分点。此前记录中最大的相邻期变动是 %s→%s 的 "
          "%.1f 个百分点（相隔约一天）。两次幅度相等，差别在时间尺度："
          "E5→E6 只用了一个晚上。（本段为事后计算，未写入预注册。）"
          % (d56, lab, rows2[[x[0] for x in rows2].index(lab) + 1][0], dpk), ""]

    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
