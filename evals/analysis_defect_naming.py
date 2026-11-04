"""重算缺陷定位实验（名字 vs 位置），并与上一轮缺陷族合并判读。

所有数字从 raw JSON 重算。空答必须区分 finish_reason：
  stop   + 空体  → 机制路径（non-generation）
  length + 空体  → 预算截断，与本机制无关，不计入
"""
from __future__ import annotations

import collections
import json
from math import comb
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "blank_diag"


def fisher(a, b, c, d):
    n = a + b + c + d
    r1, c1 = a + b, a + c
    if n == 0 or r1 == 0 or c1 == 0:
        return 1.0

    def p(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)

    p0 = p(a)
    t = 0.0
    for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1):
        px = p(x)
        if px <= p0 + 1e-12:
            t += px
    return min(1.0, t)


def load(name):
    p = OUT / name
    if not p.exists():
        return None
    rows = json.loads(p.read_text())
    ok = [r for r in rows if not r.get("error")]
    return rows, ok


def agg_stop(rows):
    """聚合到 (variant, cid) → [n, blank_stop, blank_length]。"""
    g = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["variant"], r["cid"])
        g[k][0] += 1
        if r["blank"]:
            if r.get("finish_reason") == "stop":
                g[k][1] += 1
            else:
                g[k][2] += 1
    return g


def show(title, rows, order, cids=None):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    g = agg_stop(rows)
    cid_set = cids or sorted({r["cid"] for r in rows})
    print("%-22s %-10s %-10s %-10s" % ("变体", "stop空", "length空", "总n"))
    for v in order:
        n = sum(g[(v, c)][0] for c in cid_set if (v, c) in g)
        s = sum(g[(v, c)][1] for c in cid_set if (v, c) in g)
        l = sum(g[(v, c)][2] for c in cid_set if (v, c) in g)
        if n == 0:
            continue
        print("%-22s %2d/%-2d=%5.1f%%  %2d/%-2d=%5.1f%%  %d"
              % (v, s, n, 100 * s / n, l, n, 100 * l / n, n))
    return g, cid_set


def main():
    fam = load("defect_family.json")
    nam = load("defect_naming.json")

    if fam:
        rows, ok = fam
        print("缺陷族记录 %d（error %d）" % (len(ok), len(rows) - len(ok)))
        show("第一轮：真假空答拆分（包裹语法）", ok,
             ["W1_xml_open", "W2_xml_comment", "W3_md_fence",
              "W4_md_fence_plain", "W5_hr", "W6_empty"])

    if nam:
        rows, ok = nam
        print("\n\n缺陷定位记录 %d（error %d）" % (len(ok), len(rows) - len(ok)))
        g, cids = show(
            "第二轮：名字与位置（全部 XML 尖括号）", ok,
            ["N1_reasoning_trace", "N2_deliberation", "N3_thinking_trace",
             "N4_scratchpad", "N5_random_token", "N6_section",
             "P1_after_question", "C0_empty"])

        tot = {}
        for v in ["N1_reasoning_trace", "N2_deliberation", "N3_thinking_trace",
                  "N4_scratchpad", "N5_random_token", "N6_section",
                  "P1_after_question", "C0_empty"]:
            n = sum(g[(v, c)][0] for c in cids if (v, c) in g)
            s = sum(g[(v, c)][1] for c in cids if (v, c) in g)
            if n:
                tot[v] = (s, n)

        print("\n" + "-" * 90)
        print("Q1  名字的专属性（原名字 vs 其他名字 vs 空块）")
        print("-" * 90)
        base = tot.get("C0_empty", (0, 0))
        orig = tot.get("N1_reasoning_trace", (0, 0))
        others = {k: v for k, v in tot.items()
                  if k in ("N2_deliberation", "N3_thinking_trace",
                           "N4_scratchpad", "N5_random_token", "N6_section")}
        ob = sum(v[0] for v in others.values())
        on = sum(v[1] for v in others.values())
        print("N1 reasoning_trace  %2d/%-3d = %5.1f%%" % (orig[0], orig[1],
                                                         100 * orig[0] / max(orig[1], 1)))
        print("其他名字合计        %2d/%-3d = %5.1f%%" % (ob, on, 100 * ob / max(on, 1)))
        print("空块基线            %2d/%-3d = %5.1f%%" % (base[0], base[1],
                                                         100 * base[0] / max(base[1], 1)))
        if orig[1] and on:
            print("N1 vs 其他名字  Fisher p=%.4f"
                  % fisher(orig[0], orig[1] - orig[0], ob, on - ob))
        if ob and base[1]:
            print("其他名字 vs 空块 Fisher p=%.4f"
                  % fisher(ob, on - ob, base[0], base[1] - base[0]))

        print("\n" + "-" * 90)
        print("Q2  位置的敏感性（同名，证据前 vs 问题后）")
        print("-" * 90)
        after = tot.get("P1_after_question", (0, 0))
        print("证据前（N1）      %2d/%-3d = %5.1f%%" % (orig[0], orig[1],
                                                        100 * orig[0] / max(orig[1], 1)))
        print("问题后（P1）      %2d/%-3d = %5.1f%%" % (after[0], after[1],
                                                        100 * after[0] / max(after[1], 1)))
        if orig[1] and after[1]:
            print("N1 vs P1  Fisher p=%.4f"
                  % fisher(orig[0], orig[1] - orig[0],
                           after[0], after[1] - after[0]))

        # 逐题明细
        print("\n" + "-" * 90)
        print("逐题明细（stop 空 / n）")
        print("-" * 90)
        hdr = ["N1", "N2", "N3", "N4", "N5", "N6", "P1", "C0"]
        keys = ["N1_reasoning_trace", "N2_deliberation", "N3_thinking_trace",
                "N4_scratchpad", "N5_random_token", "N6_section",
                "P1_after_question", "C0_empty"]
        print("%-10s %s" % ("题", " ".join("%-7s" % h for h in hdr)))
        for c in cids:
            cells = []
            for k in keys:
                n, s, l = g.get((k, c), [0, 0, 0])
                cells.append("%d/%-5d" % (s, n) if n else "  --  ")
            print("%-10s %s" % (c, " ".join(cells)))


if __name__ == "__main__":
    main()
