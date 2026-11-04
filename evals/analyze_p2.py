#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 分析：独立验证批次下的诊断衰减。

严格实现 PREREG_P2.md 的 §3-§7，不做任何事后判据调整。
所有数字由本脚本产出，不手抄。

三个预测源（对每个验证批 k 和阈值 θ）：
    OLD  = epoch 1（2 次/格，最早可得）
    ADJ  = 批次 k-1（相邻批重测）
    POOL = 批次 1..k-1 合并
真值 = 批次 k 自身在同一 θ 下的判定。
ORACLE = 用批次 k 自身，按定义为 0 误差，仅作实现自检。

用法：
    /opt/anaconda3/bin/python evals/analyze_p2.py
"""
from __future__ import annotations

import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
OUT = BD / "P2_RESULTS.md"

BATCHES = [BD / ("p2_batch%d.json" % i) for i in (1, 2, 3, 4)]
THETAS = [0.30, 0.40, 0.50, 0.60, 0.70]
MAIN_THETA = 0.50
LAMBDAS = [1, 3, 10]          # cost(λ) = λ·miss + 1·fix
SEED = 20261030

# epoch 1 读数（n_blank, n_total），来源 evals/analyze_epoch5.py: EPOCH1
# 该表存的是 (n_total, n_blank)，此处转换后使用。
EPOCH1_RAW = {
    ("GAIA-096", "①旧标签+证据"): (2, 2),
    ("GAIA-096", "②无trace+证据"): (2, 0),
    ("GAIA-096", "③仅旧标签"): (2, 2),
    ("GAIA-096", "④空块(基线对照)"): (2, 1),
    ("GAIA-096", "⑤新标签+证据"): (1, 0),
    ("GAIA-096", "⑥仅新标签"): (2, 0),
    ("GAIA-008", "①旧标签+证据"): (2, 2),
    ("GAIA-008", "②无trace+证据"): (2, 0),
    ("GAIA-008", "③仅旧标签"): (2, 2),
    ("GAIA-008", "④空块(基线对照)"): (2, 0),
    ("GAIA-008", "⑤新标签+证据"): (2, 0),
    ("GAIA-008", "⑥仅新标签"): (2, 0),
    ("GAIA-095", "①旧标签+证据"): (2, 2),
    ("GAIA-095", "②无trace+证据"): (2, 1),
    ("GAIA-095", "③仅旧标签"): (2, 2),
    ("GAIA-095", "④空块(基线对照)"): (2, 0),
    ("GAIA-095", "⑤新标签+证据"): (2, 0),
    ("GAIA-095", "⑥仅新标签"): (2, 0),
}
EPOCH1 = {k: (v[1], v[0]) for k, v in EPOCH1_RAW.items()}   # -> (blank, total)


def rate(blank: int, n: int) -> float:
    return blank / n if n else float("nan")


def affected(blank: int, n: int, theta: float) -> bool:
    """预注册 §3 判据：rate >= θ。"""
    return n > 0 and rate(blank, n) >= theta


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def load_batch(path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    """→ {(cid,variant): (blank, total)}，仅计有效记录。"""
    if not path.exists():
        return {}
    rows = [r for r in json.loads(path.read_text())
            if "blank" in r and not r.get("error")]
    d: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["cid"], r["variant"])
        d[k][1] += 1
        d[k][0] += 1 if r["blank"] else 0
    return {k: (v[0], v[1]) for k, v in d.items()}


def mcnemar_exact(b: int, c: int) -> float:
    """双侧精确 McNemar：b/c 为两方向的不一致对数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sign_test(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def verdict(pred, truth, keys) -> dict:
    miss = fix = 0
    pairs = []
    for k in keys:
        p = pred[k]
        t = truth[k]
        if p is None or t is None:
            continue
        if t and not p:
            miss += 1
            pairs.append((k, "miss"))
        elif p and not t:
            fix += 1
            pairs.append((k, "fix"))
    n_aff = sum(1 for k in keys if pred.get(k))
    return {"miss": miss, "fix": fix, "total": miss + fix,
            "n": len(keys), "n_pred_aff": n_aff,
            "fix_rate": (fix / n_aff) if n_aff else float("nan"),
            "pairs": pairs}


def main() -> None:
    batches = [load_batch(p) for p in BATCHES]
    if not all(batches):
        missing = [i + 1 for i, b in enumerate(batches) if not b]
        print("尚未完成的批次：%s，停止分析。" % missing)
        return

    keys = sorted(EPOCH1)
    lines: list[str] = ["# P2 结果：独立验证批次下的诊断衰减", ""]

    # ---------- §2 每批每格读数 ----------
    lines += ["## 1. 四个批次的逐格读数", "",
              "每格每批 5 次调用。括号内为空白/有效。", "",
              "| 格 | 变体 | 批 1 | 批 2 | 批 3 | 批 4 | 跨度(pp) |",
              "|---|---|---|---|---|---|---|"]
    span_max = 0.0
    span_cell = None
    for k in keys:
        cells = []
        rates = []
        for b in batches:
            bl, n = b.get(k, (0, 0))
            cells.append("%d/%d" % (bl, n) if n else "—")
            if n:
                rates.append(100 * bl / n)
        span = max(rates) - min(rates) if rates else 0.0
        if span > span_max:
            span_max, span_cell = span, k
        lines.append("| %s | %s | %s | %+.0f |" %
                     (k[0], k[1], " | ".join(cells), span))
    lines += ["", "最大跨度：%s %s，%.0f 个百分点。" %
              (span_cell[0], span_cell[1], span_max), ""]

    # ---------- §4/§5 主结果 ----------
    lines += ["## 2. 诊断衰减：旧诊断 vs 重测 vs 合并", "",
              "真值 = 该批自身在同一个 θ 下的判定。"
              "OLD = epoch 1；ADJ = 上一批；POOL = 批次 1..k-1 合并。", ""]

    all_cells: list[tuple] = []   # (theta, k, src, result)
    for theta in THETAS:
        lines += ["### θ = %.2f" % theta, "",
                  "| 验证批 | 源 | 漏检 | 过度修复 | 总错 | 过度修复率 | cost(λ=1) | cost(λ=3) | cost(λ=10) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k in (2, 3, 4):
            truth_b = batches[k - 1]
            truth = {c: affected(*truth_b[c], theta) if c in truth_b else None
                     for c in keys}
            old = {c: affected(*EPOCH1[c], theta) for c in keys}
            adj_b = batches[k - 2]
            adj = {c: affected(*adj_b[c], theta) if c in adj_b else None
                   for c in keys}
            pool_bl = {c: (sum(batches[j].get(c, (0, 0))[0] for j in range(k - 1)),
                           sum(batches[j].get(c, (0, 0))[1] for j in range(k - 1)))
                       for c in keys}
            pool = {c: affected(*pool_bl[c], theta) if pool_bl[c][1] else None
                    for c in keys}
            for name, pred in (("OLD", old), ("ADJ", adj), ("POOL", pool)):
                r = verdict(pred, truth, keys)
                all_cells.append((theta, k, name, r))
                fr = r["fix_rate"]
                lines.append("| %d | %s | %d | %d | **%d** | %s | %d | %d | %d |" % (
                    k, name, r["miss"], r["fix"], r["total"],
                    "%.1f%%" % (100 * fr) if not math.isnan(fr) else "—",
                    r["miss"] + r["fix"], 3 * r["miss"] + r["fix"],
                    10 * r["miss"] + r["fix"]))
        # 该阈值下的三批合并
        for name in ("OLD", "ADJ", "POOL"):
            ms = sum(r["miss"] for t, k, s, r in all_cells
                     if t == theta and s == name)
            fx = sum(r["fix"] for t, k, s, r in all_cells
                     if t == theta and s == name)
            nn = sum(r["n"] for t, k, s, r in all_cells
                     if t == theta and s == name)
            lines.append("| 合并 | %s | %d | %d | **%d** | — | %d | %d | %d |" % (
                name, ms, fx, ms + fx, ms + fx, 3 * ms + fx, 10 * ms + fx))
        lines.append("")

    # ---------- §5 主检验 ----------
    lines += ["## 3. 主检验（预注册 §5，θ = 0.50）", ""]
    theta = MAIN_THETA
    per_batch = {}
    for k in (2, 3, 4):
        truth_b = batches[k - 1]
        truth = {c: affected(*truth_b[c], theta) for c in keys if c in truth_b}
        adj_b = batches[k - 2]
        adj = {c: affected(*adj_b[c], theta) for c in keys if c in adj_b}
        old = {c: affected(*EPOCH1[c], theta) for c in keys}
        # 配对：某格在某源下是否判错
        b = c_ = 0
        for c in truth:
            wrong_old = (old[c] != truth[c])
            wrong_adj = (adj[c] != truth[c])
            if wrong_old and not wrong_adj:
                b += 1
            elif wrong_adj and not wrong_old:
                c_ += 1
        per_batch[k] = (b, c_)
    B = sum(v[0] for v in per_batch.values())
    C = sum(v[1] for v in per_batch.values())
    p_main = mcnemar_exact(B, C)
    lines += [
        "OLD 判错而 ADJ 判对：%d 个格-批。" % B,
        "ADJ 判错而 OLD 判对：%d 个格-批。" % C,
        "McNemar 精确检验：p = %.4g" % p_main,
        "",
        "逐批不一致计数：" + "；".join(
            "批 %d %d:%d" % (k, v[0], v[1]) for k, v in per_batch.items()),
        "",
    ]

    # ---------- 预测核验 ----------
    lines += ["## 4. 预注册预测的核验", ""]
    adj_total = sum(r["total"] for t, k, s, r in all_cells
                    if t == theta and s == "ADJ")
    old_total = sum(r["total"] for t, k, s, r in all_cells
                    if t == theta and s == "OLD")
    adj_miss = sum(r["miss"] for t, k, s, r in all_cells
                   if t == theta and s == "ADJ")
    adj_fix = sum(r["fix"] for t, k, s, r in all_cells
                  if t == theta and s == "ADJ")
    adj_n = sum(r["n"] for t, k, s, r in all_cells
                if t == theta and s == "ADJ")

    p1_ok = adj_total < old_total and p_main < 0.05
    p2_ok = adj_total > 0
    p3_ok = adj_fix >= 2 * adj_miss if adj_miss else adj_fix > 0
    p4_ok = span_max >= 40

    lines += [
        "| 预测 | 内容 | 结果 | 判定 |",
        "|---|---|---|---|",
        "| P1 | ADJ 优于 OLD（McNemar p<0.05）| ADJ %d/%d 错，OLD %d/%d 错，p=%.3g | %s |" % (
            adj_total, adj_n, old_total, adj_n, p_main,
            "成立" if p1_ok else "**不成立**"),
        "| P2 | ADJ 误差不为零 | ADJ %d/%d 错 | %s |" % (
            adj_total, adj_n, "成立" if p2_ok else "**不成立**"),
        "| P3 | ADJ 上 over-fix > miss | over-fix %d，漏检 %d | %s |" % (
            adj_fix, adj_miss, "成立" if p3_ok else "**不成立**"),
        "| P4 | 至少一格四批跨度 ≥40pp | 最大 %s %s = %.0fpp | %s |" % (
            span_cell[0], span_cell[1], span_max,
            "成立" if p4_ok else "**不成立**"),
        "",
    ]

    # P4 的具体证据：跨 40 点的格
    lines += ["跨批跨度 ≥ 20 个百分点的格（P4 的明细）：", ""]
    for k in keys:
        rates = []
        for b in batches:
            bl, n = b.get(k, (0, 0))
            if n:
                rates.append((100 * bl / n, "%d/%d" % (bl, n)))
        if rates and max(r[0] for r in rates) - min(r[0] for r in rates) >= 20:
            lines.append("- %s %s：%s（跨度 %.0f）" % (
                k[0], k[1], " → ".join(r[1] for r in rates),
                max(r[0] for r in rates) - min(r[0] for r in rates)))
    lines.append("")

    # ---------- 阈值敏感性 ----------
    lines += ["## 5. 阈值敏感性（λ=1 的总错数，三批合并）", "",
              "| θ | OLD | ADJ | POOL |", "|---|---|---|---|"]
    for theta in THETAS:
        row = []
        for name in ("OLD", "ADJ", "POOL"):
            tot = sum(r["total"] for t, k, s, r in all_cells
                      if t == theta and s == name)
            row.append(str(tot))
        lines.append("| %.2f | %s |" % (theta, " | ".join(row)))
    lines += ["", "误差总量在阈值上非单调是预期行为：θ 越靠近 0.5 越容易翻转，"
              "因为 5 次调用的可取率恰好落在 {0,.2,.4,.6,.8,1}，"
              "θ=0.5 与 θ=0.4 的分界点相同（≥3/5）。", ""]

    # ---------- 组级诊断是否跨批存活 ----------
    lines += ["## 6. 组级诊断（where 失效，what 存活）", "",
              "命名 region 变体（①③）对未命名（②④⑤⑥），逐批：", "",
              "| 批 | 命名 | 未命名 | Fisher p |", "|---|---|---|---|"]
    NAMED = {"①旧标签+证据", "③仅旧标签"}
    for i, b in enumerate(batches, 1):
        nb = sum(b[c][0] for c in b if c[1] in NAMED)
        nn = sum(b[c][1] for c in b if c[1] in NAMED)
        cb = sum(b[c][0] for c in b if c[1] not in NAMED)
        cn = sum(b[c][1] for c in b if c[1] not in NAMED)
        from scipy.stats import fisher_exact
        p = fisher_exact([[nb, nn - nb], [cb, cn - cb]], alternative="two-sided")[1]
        lines.append("| %d | %d/%d = %.1f%% | %d/%d = %.1f%% | %.3g |" % (
            i, nb, nn, 100 * nb / nn, cb, cn, 100 * cb / cn, p))

    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------- LaTeX 表格（论文直接 input，避免手抄） ----------
    tex: list[str] = []
    tex.append("% 由 evals/analyze_p2.py 自动生成，勿手改")
    tex.append("\\begin{table}[t]")
    tex.append("\\centering")
    tex.append("\\small")
    tex.append("\\caption{Four independent batches on the same afternoon, five "
               "calls per cell, against the epoch-1 diagnosis and against the "
               "previous batch. Ground truth is the batch's own reading at the "
               "same threshold. \\emph{Over-fix} counts cells called affected "
               "that are not; \\emph{miss} counts the reverse.}")
    tex.append("\\label{tab:p2}")
    tex.append("\\begin{tabular}{llrrrr}")
    tex.append("\\toprule")
    tex.append("Source & Batch & Miss & Over-fix & Total & $\\lambda{=}10$ \\\\")
    tex.append("\\midrule")
    for k in (2, 3, 4):
        for name, label in (("OLD", "epoch 1"), ("ADJ", "previous batch")):
            r = next(r for t, kk, s, r in all_cells
                     if t == MAIN_THETA and kk == k and s == name)
            tex.append("%s & %d & %d & %d & %d & %d \\\\" % (
                label, k, r["miss"], r["fix"], r["total"],
                10 * r["miss"] + r["fix"]))
            if name == "ADJ" and k in (2, 3):
                tex.append("\\midrule")
    tex.append("\\bottomrule")
    tex.append("\\end{tabular}")
    tex.append("\\end{table}")
    (BD / "p2_table.tex").write_text("\n".join(tex) + "\n")
    print("\nLaTeX 表格已写 %s" % (BD / "p2_table.tex"))


if __name__ == "__main__":
    main()
