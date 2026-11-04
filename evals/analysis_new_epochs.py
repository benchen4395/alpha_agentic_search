#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2026-10-26 三组补充实验的汇总器。

为什么需要这个脚本
══════════════════
三组实验各自解决评审的一类质疑，口径必须一致且可复算：

  A. epoch_20261026_reps10.json —— 重复数 2→10
     原漂移表每格只有 2 次重复（第二期 4 次），`1/2 = 50% → 0/4 = 0%`
     这种「方向翻转」在二项采样下完全可能是噪声。加密重复数后
     同一格子会给出可判读的比例，而不是「4 次里恰好 0 次」。

  B. local_checkpoint_control.json —— 固定 checkpoint 对照
     远端 alias 背后可能被服务方热更新，本地 ollama 权重固定在磁盘上。
     若本地不漂而远端漂，则漂移的来源被限定在 alias 的服务栈，
     而不是采样噪声。这是原论文缺失的最干净的一条控制。

  C. epoch_20261026_wide.json —— 题量 3→28
     原证据只覆盖 3 道题，被动成为「你只挑了三个特殊问题」。
     宽网格给出机制在题目维度上的命中率。

口径
════
与 `diag_tag_cross_model.summarize()` 完全一致：
  * error 行不计入分母（一次网络抖动不能被记成「空答」）
  * 「确定性签名」要求 finish_reason='stop' 且 reasoning_tokens 严格 == 0；
    None（端点未上报）既不算 0 也不算命中，单列统计

用法
════
  python evals/analysis_new_epochs.py           # 全部三组
  python evals/analysis_new_epochs.py --json    # 结构化输出
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BD = ROOT / "evals/out/blank_diag"

VARIANTS = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
            "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
OLD_TAG = {"①旧标签+证据", "③仅旧标签"}
CLEAN = {"②无trace+证据", "⑤新标签+证据", "⑥仅新标签"}

# 原两期的格子（drift_table.py 同源），用于与加密重复后的结果对照
EPOCH1 = {("GAIA-096", "①旧标签+证据"): (2, 2), ("GAIA-096", "②无trace+证据"): (2, 0),
          ("GAIA-096", "③仅旧标签"): (2, 2), ("GAIA-096", "④空块(基线对照)"): (2, 1),
          ("GAIA-096", "⑤新标签+证据"): (1, 0), ("GAIA-096", "⑥仅新标签"): (2, 0),
          ("GAIA-008", "①旧标签+证据"): (2, 2), ("GAIA-008", "②无trace+证据"): (2, 0),
          ("GAIA-008", "③仅旧标签"): (2, 2), ("GAIA-008", "④空块(基线对照)"): (2, 0),
          ("GAIA-008", "⑤新标签+证据"): (2, 0), ("GAIA-008", "⑥仅新标签"): (2, 0),
          ("GAIA-095", "①旧标签+证据"): (2, 2), ("GAIA-095", "②无trace+证据"): (2, 1),
          ("GAIA-095", "③仅旧标签"): (2, 2), ("GAIA-095", "④空块(基线对照)"): (2, 0),
          ("GAIA-095", "⑤新标签+证据"): (2, 0), ("GAIA-095", "⑥仅新标签"): (2, 0)}
EPOCH2 = {("GAIA-096", "①旧标签+证据"): (4, 4), ("GAIA-096", "②无trace+证据"): (2, 0),
          ("GAIA-096", "③仅旧标签"): (4, 0), ("GAIA-096", "④空块(基线对照)"): (3, 0),
          ("GAIA-096", "⑤新标签+证据"): (4, 0), ("GAIA-096", "⑥仅新标签"): (4, 0),
          ("GAIA-008", "①旧标签+证据"): (4, 4), ("GAIA-008", "②无trace+证据"): (4, 0),
          ("GAIA-008", "③仅旧标签"): (4, 4), ("GAIA-008", "④空块(基线对照)"): (4, 0),
          ("GAIA-008", "⑤新标签+证据"): (4, 0), ("GAIA-008", "⑥仅新标签"): (4, 0),
          ("GAIA-095", "①旧标签+证据"): (4, 4), ("GAIA-095", "②无trace+证据"): (4, 0),
          ("GAIA-095", "③仅旧标签"): (4, 3), ("GAIA-095", "④空块(基线对照)"): (4, 0),
          ("GAIA-095", "⑤新标签+证据"): (4, 0), ("GAIA-095", "⑥仅新标签"): (4, 0)}


def load(name: str) -> list[dict]:
    p = BD / name
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text())
    except Exception:
        return []


def cells(rows: list[dict]) -> dict:
    """按 (model, cid, variant) 聚合：(n, blank, det, unreported)。"""
    a: dict = collections.defaultdict(
        lambda: {"n": 0, "blank": 0, "det": 0, "unrep": 0, "err": 0})
    for r in rows:
        k = (r.get("model"), r.get("cid"), r.get("variant"))
        c = a[k]
        if r.get("error"):
            c["err"] += 1
            continue
        c["n"] += 1
        if r.get("blank"):
            c["blank"] += 1
            if r.get("finish_reason") == "stop":
                if r.get("reasoning_tokens") == 0:
                    c["det"] += 1
                elif r.get("reasoning_tokens") is None:
                    c["unrep"] += 1
    return a


def pct(b: int, n: int) -> float:
    return 100.0 * b / n if n else 0.0


def binom_p(n: int, k: int, p0: float = 0.5) -> float:
    """双侧精确二项 p 值（k 次成功 / n 次，原假设 p=p0）。"""
    from math import comb
    if n == 0:
        return 1.0
    obs = comb(n, k) * (p0 ** k) * ((1 - p0) ** (n - k))
    tot = 0.0
    for i in range(n + 1):
        pmf = comb(n, i) * (p0 ** i) * ((1 - p0) ** (n - i))
        if pmf <= obs + 1e-12:
            tot += pmf
    return min(1.0, tot)


def sec_a(json_out: bool) -> dict:
    rows = load("epoch_20261026_reps10.json")
    a = cells(rows)
    print("=" * 88)
    print("A. 重复数加密（epoch 2026-10-26，每题每变体 10 次）")
    print("=" * 88)
    print("记录 %d 条，error %d 条"
          % (len(rows), sum(1 for r in rows if r.get("error"))))
    out = {"n_records": len(rows), "cells": []}
    print("\n%-10s %-16s %-12s %-12s %-12s %s"
          % ("题", "变体", "10-14", "10-25", "10-26", "判定变化"))
    print("-" * 88)
    for cid in ["GAIA-096", "GAIA-008", "GAIA-095"]:
        for v in VARIANTS:
            c = a[(("claude-opus-5"), cid, v)]
            if not c["n"]:
                continue
            e1 = EPOCH1.get((cid, v))
            e2 = EPOCH2.get((cid, v))
            s1 = "%d/%d=%3.0f%%" % (e1[1], e1[0], pct(e1[1], e1[0])) if e1 else "-"
            s2 = "%d/%d=%3.0f%%" % (e2[1], e2[0], pct(e2[1], e2[0])) if e2 else "-"
            s3 = "%d/%d=%3.0f%%" % (c["blank"], c["n"], pct(c["blank"], c["n"]))
            note = ""
            if e2:
                # 原判定：翻转是「一侧≥50% 另一侧=0%」
                def flip(b, n):
                    return n > 0 and (pct(b, n) >= 50.0 or pct(b, n) == 0.0)
                was = (pct(e1[1], e1[0]) >= 50.0 and pct(e2[1], e2[0]) == 0.0) or \
                      (pct(e1[1], e1[0]) == 0.0 and pct(e2[1], e2[0]) >= 50.0)
                now = (pct(e1[1], e1[0]) >= 50.0 and pct(c["blank"], c["n"]) == 0.0) or \
                      (pct(e1[1], e1[0]) == 0.0 and pct(c["blank"], c["n"]) >= 50.0)
                if was and not now:
                    note = "翻转消失"
                elif was and now:
                    note = "翻转保持"
                elif not was and now:
                    note = "新出现翻转"
            print("%-10s %-16s %-12s %-12s %-12s %s" % (cid, v, s1, s2, s3, note))
            out["cells"].append({"cid": cid, "variant": v, "e1": e1, "e2": e2,
                                 "e3": [c["n"], c["blank"]],
                                 "note": note,
                                 "p_binom_50": binom_p(c["n"], c["blank"])})
    # 汇总
    old_b = sum(a[("claude-opus-5", c, v)]["blank"] for c in
                ["GAIA-096", "GAIA-008", "GAIA-095"] for v in OLD_TAG)
    old_n = sum(a[("claude-opus-5", c, v)]["n"] for c in
                ["GAIA-096", "GAIA-008", "GAIA-095"] for v in OLD_TAG)
    cl_b = sum(a[("claude-opus-5", c, v)]["blank"] for c in
               ["GAIA-096", "GAIA-008", "GAIA-095"] for v in CLEAN)
    cl_n = sum(a[("claude-opus-5", c, v)]["n"] for c in
               ["GAIA-096", "GAIA-008", "GAIA-095"] for v in CLEAN)
    print("\n旧标签合计 %d/%d = %.1f%%，干净变体合计 %d/%d = %.1f%%"
          % (old_b, old_n, pct(old_b, old_n), cl_b, cl_n, pct(cl_b, cl_n)))
    out["old_tag"] = [old_n, old_b]
    out["clean"] = [cl_n, cl_b]
    if not json_out:
        print("\n未上报 τ 的空白记录: %d（这些记录只由 stop reason 判定）"
              % sum(a[("claude-opus-5", c, v)]["unrep"] for c in
                    ["GAIA-096", "GAIA-008", "GAIA-095"] for v in VARIANTS))
    return out


def sec_b(json_out: bool) -> dict:
    rows = load("local_checkpoint_control.json")
    a = cells(rows)
    print("\n" + "=" * 88)
    print("B. 固定 checkpoint 对照（本地 ollama，权重不可热更新）")
    print("=" * 88)
    print("记录 %d 条，error %d 条"
          % (len(rows), sum(1 for r in rows if r.get("error"))))
    out = {"n_records": len(rows), "models": {}}
    for m in sorted({k[0] for k in a if k[0]}):
        old_b = sum(a[(m, c, v)]["blank"] for c in
                    ["GAIA-096", "GAIA-008", "GAIA-095"] for v in OLD_TAG)
        old_n = sum(a[(m, c, v)]["n"] for c in
                    ["GAIA-096", "GAIA-008", "GAIA-095"] for v in OLD_TAG)
        cl_b = sum(a[(m, c, v)]["blank"] for c in
                   ["GAIA-096", "GAIA-008", "GAIA-095"] for v in CLEAN)
        cl_n = sum(a[(m, c, v)]["n"] for c in
                   ["GAIA-096", "GAIA-008", "GAIA-095"] for v in CLEAN)
        print("  %-14s 旧标签 %d/%d = %5.1f%%   干净 %d/%d = %5.1f%%"
              % (m, old_b, old_n, pct(old_b, old_n), cl_b, cl_n, pct(cl_b, cl_n)))
        out["models"][m] = {"old": [old_n, old_b], "clean": [cl_n, cl_b]}
    return out


def sec_c(json_out: bool) -> dict:
    rows = load("epoch_20261026_wide.json")
    a = cells(rows)
    print("\n" + "=" * 88)
    print("C. 宽题网格（28 题 × 3 变体）")
    print("=" * 88)
    if not rows:
        print("  尚无数据")
        return {"n_records": 0}
    print("记录 %d 条，error %d 条"
          % (len(rows), sum(1 for r in rows if r.get("error"))))
    cids = sorted({k[1] for k in a if k[1]})
    per = {}
    for cid in cids:
        c = a[("claude-opus-5", cid, "①旧标签+证据")]
        d = a[("claude-opus-5", cid, "③仅旧标签")]
        e = a[("claude-opus-5", cid, "④空块(基线对照)")]
        if not (c["n"] and d["n"]):
            continue
        per[cid] = {"trigger": [c["n"], c["blank"]], "only_tag": [d["n"], d["blank"]],
                    "baseline": [e["n"], e["blank"]] if e["n"] else None}
    hit = [c for c, v in per.items()
           if pct(v["trigger"][1], v["trigger"][0]) >= 50.0]
    base_hit = [c for c, v in per.items()
                if v["baseline"] and pct(v["baseline"][1], v["baseline"][0]) >= 50.0]
    print("\n可判读题数 %d；①核心触发 ≥50%% 的题 %d 道" % (len(per), len(hit)))
    print("④基线对照（空块）≥50%% 的题 %d 道 %s"
          % (len(base_hit), "（这些题的触发不可归因于标签）" if base_hit else ""))
    print("\n%-10s %-14s %-14s %s" % ("题", "①旧标签+证据", "③仅旧标签", "④基线"))
    print("-" * 62)
    for cid, v in sorted(per.items()):
        def s(x):
            return "%d/%d=%3.0f%%" % (x[1], x[0], pct(x[1], x[0])) if x else "-"
        print("%-10s %-14s %-14s %s" % (cid, s(v["trigger"]), s(v["only_tag"]),
                                        s(v["baseline"])))
    print("\n命中率：%d/%d 题在核心触发条件下空答 ≥50%%（%.1f%%）"
          % (len(hit), len(per), pct(len(hit), len(per))))
    if base_hit:
        print("⚠ 其中 %d 题在空基线块下也空答，需从命中里剔除" % len(base_hit))
    return {"n_records": len(rows), "readable": len(per), "hit": len(hit),
            "baseline_hit": base_hit, "per": per}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    out = {"A": sec_a(args.json), "B": sec_b(args.json), "C": sec_c(args.json)}
    if args.json:
        print("\n" + json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
