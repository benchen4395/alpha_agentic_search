#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C4（机制时间漂移）的漂移表生成器。

为什么需要这个脚本
══════════════════
PAPER_FRAME.md 的漂移表最初是手写的，核对时发现两处失真：
  1. 写成「12 格中 1 格翻转」，实际是 **2 格**
     （漏掉 GAIA-096 ④空块 50%→0%）
  2. 未披露 GAIA-095 在 10-25 未重测这个数据缺口
     （该缺口已于 2026-10-25 17:42 补跑补齐，可比格子 12 → 18）

手写表格在多期数据比对场景下极易出错，而 C4 恰恰是全文最强的
一条 contribution —— 它的表格必须由数据直接生成。

做什么
══════
比对两期隔离实验，逐格输出空答率变化并判定漂移类型：
  - 方向翻转：一侧 ≥50% 另一侧 =0%（或反之）—— C4 的核心证据
  - 本底变化：差异 ≥25pp 但未翻转
  - 稳定    ：其余

口径与 `diag_tag_cross_model.summarize()` 保持一致：
**error 行不计入分母**（否则一次网络抖动会被记成「空答」）。

用法
════
  python evals/drift_table.py                  # 输出 markdown 表
  python evals/drift_table.py --json           # 输出结构化数据
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BD = ROOT / "evals/out/blank_diag"

# 两期数据源（时间戳写死，便于论文引用时核对）
#
# 新期由两个文件合并：主跑批覆盖 GAIA-008/096，补跑覆盖 GAIA-095。
# 两者用同一份 `diag_tag_xmodel_par.py`、同模型别名、同变体构造代码，
# 仅跑批时间相差 ~15h（同一日），故归为同一期。
EPOCH_OLD = ("2026-10-14", [BD / "diag_report.json"], None)
EPOCH_NEW = ("2026-10-25",
             [BD / "tag_cross_model.json",          # GAIA-008 / GAIA-096
              BD / "tag_gaia095_backfill.json"],    # GAIA-095（17:42 补跑）
             "claude-opus-5")

VARIANTS = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
            "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
CIDS = ["GAIA-008", "GAIA-095", "GAIA-096"]

FLIP_HI, FLIP_LO = 0.50, 0.0     # 方向翻转阈值
SHIFT = 0.25                      # 本底变化阈值


def agg(paths: list[Path], model: str | None):
    """按 (cid, variant) 聚合多个文件。

    error 不计入分母 —— 与 `summarize()` 同口径（否则一次网络抖动
    会被记成「空答」）。同时统计确定性签名 `stop` + `reasoning_tokens=0`，
    用于区分「不生成」与「生成过多被截断」两类空答（见 §5(d)）。
    """
    a = collections.defaultdict(
        lambda: {"n": 0, "blank": 0, "err": 0, "det": 0, "src": set()})
    for path in paths:
        if not path.exists():
            continue
        for r in json.loads(path.read_text()):
            if model and r.get("model") != model:
                continue
            c = a[(r["cid"], r["variant"])]
            c["src"].add(path.name)
            if r.get("error"):
                c["err"] += 1
                continue
            c["n"] += 1
            if r.get("blank"):
                c["blank"] += 1
                if r.get("finish_reason") == "stop" \
                        and (r.get("reasoning_tokens") or 0) == 0:
                    c["det"] += 1
    return a


def classify(o_rate: float, n_rate: float) -> str:
    if (o_rate >= FLIP_HI and n_rate == FLIP_LO) or \
       (o_rate == FLIP_LO and n_rate >= FLIP_HI):
        return "flip"
    if abs(o_rate - n_rate) >= SHIFT:
        return "shift"
    return "stable"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    d_old, p_old, m_old = EPOCH_OLD
    d_new, p_new, m_new = EPOCH_NEW
    old, new = agg(p_old, m_old), agg(p_new, m_new)

    rows, missing = [], []
    for cid in CIDS:
        for v in VARIANTS:
            o, n = old.get((cid, v)), new.get((cid, v))
            if not o or o["n"] == 0:
                continue
            o_rate = o["blank"] / o["n"]
            if not n or n["n"] == 0:
                missing.append({"cid": cid, "variant": v,
                                "old": f"{o['blank']}/{o['n']}",
                                "old_rate": o_rate})
                continue
            n_rate = n["blank"] / n["n"]
            rows.append({"cid": cid, "variant": v,
                         "old": f"{o['blank']}/{o['n']}", "old_rate": o_rate,
                         "new": f"{n['blank']}/{n['n']}", "new_rate": n_rate,
                         "new_err": n["err"], "new_det": n["det"],
                         "new_src": sorted(n["src"]),
                         "verdict": classify(o_rate, n_rate)})

    if args.json:
        print(json.dumps({"comparable": rows, "missing": missing},
                         ensure_ascii=False, indent=1))
        return 0

    LABEL = {"flip": "**⚠️ 方向翻转**", "shift": "本底变化", "stable": "稳定"}
    print(f"| 题 | 变体 | {d_old} | {d_new} | 判定 |")
    print("|---|---|---|---|---|")
    for r in rows:
        em = "**" if r["verdict"] == "flip" else ""
        print(f"| {em}{r['cid']}{em} | {em}{r['variant']}{em} "
              f"| {em}{r['old']} = {r['old_rate']*100:.0f}%{em} "
              f"| {em}{r['new']} = {r['new_rate']*100:.0f}%{em} "
              f"| {LABEL[r['verdict']]} |")

    n_flip = sum(1 for r in rows if r["verdict"] == "flip")
    n_shift = sum(1 for r in rows if r["verdict"] == "shift")
    print(f"\n可比格子 {len(rows)}，方向翻转 {n_flip}，"
          f"本底变化 {n_shift}，稳定 {len(rows)-n_flip-n_shift}")

    # 漂移的分布结构：若集中在少数题，则排除「端点整体换版本」的解释
    by_cid = collections.Counter(r["cid"] for r in rows
                                 if r["verdict"] in ("flip", "shift"))
    if by_cid:
        print("漂移格子按题分布:", dict(by_cid),
              "-> 漂移是题目特异的，非全盘变化" if len(by_cid) < len(CIDS)
              else "-> 漂移跨题弥散")
    if missing:
        print(f"\n⚠️ 数据缺口（{d_new} 未重测，不计入上表）:")
        for m in missing:
            print(f"   {m['cid']} {m['variant']:16s} "
                  f"{d_old} {m['old']} = {m['old_rate']*100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
