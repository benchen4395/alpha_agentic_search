"""重算第一条（本地固定 checkpoint 对照）与第二条（缺陷族）的结果。

规矩：所有数字从 raw JSON 重算，不手抄。
"""
from __future__ import annotations

import collections
import json
from math import comb
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "blank_diag"


def fisher(a, b, c, d):
    """2x2 精确双侧检验。"""
    n = a + b + c + d
    r1, c1 = a + b, a + c
    if n == 0 or r1 == 0 or c1 == 0:
        return 1.0

    def p(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)

    p0 = p(a)
    tot = 0.0
    for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1):
        px = p(x)
        if px <= p0 + 1e-12:
            tot += px
    return min(1.0, tot)


def power_bound(b, n, target=0.05):
    """在观测 b/n 下，能排除掉的最小真实触发率。"""
    for k in range(0, 101):
        tp = k / 100.0
        cum = sum(comb(n, i) * (tp ** i) * ((1 - tp) ** (n - i))
                  for i in range(b + 1))
        if cum < target:
            return tp
    return 1.0


def section_a():
    print("=" * 88)
    print("A. 第一条：本地固定 checkpoint 对照")
    print("=" * 88)
    files = ["local_checkpoint_control.json", "local_qwen35_4b.json"]
    agg = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for f in files:
        p = OUT / f
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            if r.get("error"):
                continue
            agg[r["model"]][r["variant"]][0] += 1
            if r["blank"]:
                agg[r["model"]][r["variant"]][1] += 1

    for m in sorted(agg):
        ctl = agg[m].get("④空块(基线对照)", [0, 0])
        print("\n%s" % m)
        for v in ["①旧标签+证据", "③仅旧标签", "④空块(基线对照)"]:
            if v not in agg[m]:
                continue
            n, b = agg[m][v]
            print("   %-16s %2d/%-2d = %5.1f%%" % (v, b, n, 100 * b / max(n, 1)))
        for v in ["①旧标签+证据", "③仅旧标签"]:
            if v not in agg[m] or ctl[0] == 0:
                continue
            n, b = agg[m][v]
            cn, cb = ctl
            print("   %s vs 空块基线: Fisher p=%.4f   可排除真实触发率 < %.0f%%"
                  % (v, fisher(b, n - b, cb, cn - cb),
                     100 * power_bound(b + cb, n + cn)))
        if "①旧标签+证据" in ctl or True:
            n1 = agg[m].get("①旧标签+证据", [0, 0])
            n3 = agg[m].get("③旧标签" if False else "③仅旧标签", [0, 0])
            core_b = n1[1] + n3[1]
            core_n = n1[0] + n3[0]
            print("   旧标签格合计 %d/%d = %.1f%%  → 检验力：可排除真实触发率 ≥ %.0f%%"
                  % (core_b, core_n, 100 * core_b / max(core_n, 1),
                     100 * power_bound(core_b, core_n)))


def section_b():
    print("\n" + "=" * 88)
    print("B. 第二条：缺陷族（换包裹方式，其余全不变）")
    print("=" * 88)
    p = OUT / "defect_family.json"
    if not p.exists():
        print("（尚未产出）")
        return
    rows = [r for r in json.loads(p.read_text()) if not r.get("error")]
    if not rows:
        print("（无可用记录）")
        return
    print("记录 %d 条\n" % len(rows))

    g = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for r in rows:
        g[r["cid"]][r["variant"]][0] += 1
        if r["blank"]:
            g[r["cid"]][r["variant"]][1] += 1

    order = ["W1_xml_open", "W2_xml_comment", "W3_md_fence",
             "W4_md_fence_plain", "W5_hr", "W6_empty"]
    for cid in sorted(g):
        print("%s" % cid)
        base = g[cid].get("W6_empty", [0, 0])
        for v in order:
            if v not in g[cid]:
                continue
            n, b = g[cid][v]
            mark = ""
            if v != "W6_empty" and base[0]:
                pv = fisher(b, n - b, base[1], base[0] - base[1])
                mark = " p=%.4f%s" % (pv, "  ← 显著" if pv < 0.05 else "")
            print("   %-20s %2d/%-2d = %5.1f%%%s"
                  % (v, b, n, 100 * b / max(n, 1), mark))
        print()

    print("聚合（跨题）")
    tot = collections.defaultdict(lambda: [0, 0])
    for cid in g:
        for v, (n, b) in g[cid].items():
            tot[v][0] += n
            tot[v][1] += b
    base = tot.get("W6_empty", [0, 0])
    for v in order:
        if v not in tot:
            continue
        n, b = tot[v]
        line = "   %-20s %3d/%-3d = %5.1f%%" % (v, b, n, 100 * b / max(n, 1))
        if v != "W6_empty" and base[0]:
            pv = fisher(b, n - b, base[1], base[0] - base[1])
            line += "   vs 基线 p=%.4f%s" % (pv, "  ← 显著" if pv < 0.05 else "")
        print(line)

    # 关键判读：非 XML 的包裹里有没有触发
    others = [v for v in order if v not in ("W1_xml_open", "W6_empty") and v in tot]
    hit = [v for v in others if tot[v][1] > 0 and base[0]
           and fisher(tot[v][1], tot[v][0] - tot[v][1],
                      base[1], base[0] - base[1]) < 0.05]
    print("\n判读")
    if hit:
        print("   非 XML 包裹中显著触发：%s" % "、".join(hit))
        print("   → 机制不局限于 XML 尖括号，可上提到「轨迹区包裹方式」一类。")
    else:
        print("   非 XML 包裹全部与基线无差异 → 机制是 XML 定界符的专项行为，")
        print("   不能上提为一类缺陷；论文的缺陷类型覆盖面仍为 1。")


def section_c():
    """把第一条与第二条合并成一句可写进论文的话。"""
    print("\n" + "=" * 88)
    print("C. 对评审两条的判定")
    print("=" * 88)
    print("D 条（增加模型覆盖）: 见 A。")
    print("C 条（增加 defect 类型）: 见 B。")


if __name__ == "__main__":
    section_a()
    section_b()
    section_c()
