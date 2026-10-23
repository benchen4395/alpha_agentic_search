#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""核验 DATA_PROVENANCE.md 的 Table 6（六个已修缺陷）。

为什么需要这个脚本
------------------
Table 6 是论文方法论主张的证据基础，但它此前是**手工维护**的。
2026-10-23 核验时发现两处口径混用：

  * 缺陷 4 的空答率 2.2% 用「含 err 行」口径，而同一行的净差用
    「剔 err 行」口径 —— 同行混用两种算法。
  * 缺陷 5 的「n 掉到 90」把**总配对数**写成了口径A 的 n（实为 44）。

两处都没改变结论方向，但都失真。既然这张表要进论文，就不能再
靠手工抄数 —— 本脚本把每个数字绑定到产出文件，可一键复算。

口径约定（与 paper_analyses.py 一致）
------------------------------------
  口径A = 丢弃空答（任一臂空答即剔除该配对）
  口径B = 空答判错
  空答率统一用**剔除 err 行**口径，与净差各列保持一致。
  （err 行 = 跑批时抛异常的行，会被重跑，不应计入模型行为统计）

用法
----
  python evals/verify_table6.py
"""
from __future__ import annotations

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_analyses import is_blank, is_correct, mcnemar_exact, load_rows  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def pair(rows, drop_err=True):
    """按 (cid, rep) 配对两臂。drop_err=True 时剔除跑批异常行。"""
    by = collections.defaultdict(dict)
    for r in rows:
        if drop_err and r.get("err"):
            continue
        by[(r.get("cid"), r.get("rep"))][r.get("arm")] = r
    return by


def net(by, mode):
    """返回 (fix, brk, net, n, p)。mode='A' 丢弃空答，'B' 空答判错。"""
    f = b = n = 0
    for v in by.values():
        bl, al = v.get("baseline"), v.get("agentloop")
        if not bl or not al:
            continue
        if mode == "A":
            if is_blank(bl) or is_blank(al):
                continue
            cb, ca = is_correct(bl), is_correct(al)
        else:
            cb = is_correct(bl) and not is_blank(bl)
            ca = is_correct(al) and not is_blank(al)
        n += 1
        if ca and not cb:
            f += 1
        elif cb and not ca:
            b += 1
    return f, b, f - b, n, mcnemar_exact(f, b)


def blank_rate(rows, drop_err=True):
    """每臂空答率（%）。drop_err 控制是否剔除跑批异常行。"""
    s = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if drop_err and r.get("err"):
            continue
        s[r.get("arm")][1] += 1
        if is_blank(r):
            s[r.get("arm")][0] += 1
    return {a: (c / t * 100 if t else 0.0) for a, (c, t) in s.items()}


def report(label, paths, note=""):
    rows = []
    for p in paths:
        full = os.path.join(OUT, p)
        if not os.path.exists(full):
            print(f"  ⚠️ 缺文件 {p}")
            return
        rows += load_rows(full)
    by = pair(rows)
    print(f"── {label} ──")
    if note:
        print(f"   {note}")
    for m in "AB":
        f, b, nt, n, p = net(by, m)
        print(f"   口径{m}: fix={f:3d} brk={b:3d} net={nt:+3d} n={n:3d} p={p:.4f}")
    br_clean = blank_rate(rows, drop_err=True)
    br_all = blank_rate(rows, drop_err=False)
    bl_c, al_c = br_clean.get("baseline", 0), br_clean.get("agentloop", 0)
    bl_a, al_a = br_all.get("baseline", 0), br_all.get("agentloop", 0)
    def _ratio(al, bl):
        # 两臂皆 0 时比值无定义，不应显示 inf（会被误读为极端不对称）
        if bl == 0 and al == 0:
            return "n/a（两臂皆 0）"
        if bl == 0:
            return "∞（BL=0）"
        return f"{al / bl:.1f}×"

    print(f"   空答率(剔err，本表口径) BL {bl_c:.1f}%  AL {al_c:.1f}%  比值 {_ratio(al_c, bl_c)}")
    print(f"   空答率(含err，仅供对照) BL {bl_a:.1f}%  AL {al_a:.1f}%  比值 {_ratio(al_a, bl_a)}")
    print(f"   总配对数 = {len(pair(rows, drop_err=False))}（注意：这不是口径A 的 n）")
    print()


def main():
    print("=" * 72)
    print("  Table 6 核验（DATA_PROVENANCE.md「六个已修缺陷」）")
    print("=" * 72)
    print()

    print("【缺陷 4】<reasoning_trace> XML 标签致确定性空响应")
    report("修复前", ["multimodel/gaia_claude-opus-5_x2.json"],
           "表中应为: A +11 (p=0.0708) / B −10 (p=0.2288)，符号相反")
    report("修复后", ["multimodel_fixed/gaia_claude-opus-5_x2.json",
                    "multimodel_fixed/gaia_claude-opus-5_baseline_x2.json"],
           "表中应为: A +5 / B +4，符号收敛")

    print("【缺陷 5】缺 think=False（思维链吃光 num_predict）")
    report("修复前", ["multimodel/gaia_local-qwen3-5-4b_x2.PREFIX-think-bug.json"],
           "表中应为: A −1 (p=1.0000)，n=44；空答率 26.7% vs 27.8%（≈对称）")
    report("修复后", ["multimodel_fixed/gaia_local-qwen3-5-4b_x2.json"],
           "表中应为: A −7 (p=0.1185)，n=232；两臂空答 0.0%")

    print("=" * 72)
    print("  提示：缺陷 1/2/3 的修复前数据已作废（搜索 API 变更），")
    print("        无法事后复算，表中数值取自当时的跑批记录。")
    print("        缺陷 6 是度量失效（by_arm 恒为 unknown），非净差类，不在此核验。")
    print("=" * 72)


if __name__ == "__main__":
    main()
