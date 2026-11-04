#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Epoch 5 分析：旧诊断的决策代价。

严格实现 PREREG_EPOCH5.md 的 §3-§8，不做任何事后判据调整。
所有数字由本脚本产出，不手抄。

用法：
    /opt/anaconda3/bin/python evals/analyze_epoch5.py
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
E5 = BD / "epoch_20261030_reps10.json"
E4 = BD / "epoch_20261028_reps10.json"

THETA = 0.50  # 预注册 §3/§4，与论文 Eq.3 同阈值

# epoch 1 读数（n_total, n_blank），来源 evals/analysis_new_epochs.py: EPOCH1
EPOCH1 = {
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

OLD_TAG = {"①旧标签+证据", "③仅旧标签"}          # 命名 region 的两格变体
# clean 组：无 region / 未命名 / 空块基线对照。
# 论文 Table tab:epochs 的 clean 行含 ④（0/30），故此处必须包含，
# 否则 §6 复现 0/89 而非论文的 0/119，Fisher p 也随之不同（1.7e-19 vs 7.8e-23）。
CLEAN = {"②无trace+证据", "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"}


def rate(blank: int, n: int) -> float:
    return blank / n if n else float("nan")


def affected(blank: int, n: int) -> bool:
    """预注册 §3 判据。"""
    return n > 0 and rate(blank, n) >= THETA


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [r for r in json.loads(path.read_text()) if "blank" in r and not r.get("error")]


def by_cell(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    d: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        d[(r["cid"], r["variant"])].append(r)
    return d


def fisher_2x2(a: int, n1: int, b: int, n2: int) -> float:
    """双侧 Fisher 精确检验（blank vs not，两组）。"""
    def hyp(k: int, x: int, m: int, n: int) -> float:
        return math.comb(m, k) * math.comb(n, x - k) / math.comb(m + n, x)
    x, m, n = a + b, n1, n2
    p_obs = hyp(a, x, m, n)
    tot = 0.0
    for k in range(0, min(m, x) + 1):
        if 0 <= x - k <= n:
            pk = hyp(k, x, m, n)
            if pk <= p_obs * (1 + 1e-9):
                tot += pk
    return min(tot, 1.0)


def main() -> None:
    e5rows = load(E5)
    if not e5rows:
        print("尚未产生 epoch 5 数据。")
        return
    cells5 = by_cell(e5rows)
    print("=" * 74)
    print("EPOCH 5 — 旧诊断的决策代价（预注册 PREREG_EPOCH5.md）")
    print("=" * 74)
    print("有效记录 %d，覆盖 %d 格\n" % (len(e5rows), len(cells5)))

    if len(cells5) < 18:
        print("警告：尚未覆盖全部 18 格，以下结果为不完整快照。\n")

    # ---------- §5 三个主指标 ----------
    print("-" * 74)
    print("§5 格级决策代价（旧诊断来自 epoch 1, n=2）")
    print("-" * 74)
    print("%-9s %-14s %8s %10s %9s  %s" % ("格", "变体", "epoch1", "epoch5", "判定", "错误类型"))
    tp = fp = tn = fn = 0
    detail = []
    for (cid, v), (n1, b1) in sorted(EPOCH1.items()):
        rws = cells5.get((cid, v))
        if not rws:
            continue
        n5, b5 = len(rws), sum(bool(r["blank"]) for r in rws)
        old, new = affected(b1, n1), affected(b5, n5)
        if old and new:
            tp += 1; kind = "正确（真阳性）"
        elif old and not new:
            fp += 1; kind = "不必要修改"
        elif not old and new:
            fn += 1; kind = "漏检"
        else:
            tn += 1; kind = "正确（真阴性）"
        detail.append((cid, v, n1, b1, n5, b5, old, new, kind))
        print("%-9s %-14s %4d/%-2d=%5.0f%% %4d/%-2d=%5.0f%%  %-7s %s" % (
            cid, v.replace("(", "（").replace(")", "）"), b1, n1, 100 * rate(b1, n1),
            b5, n5, 100 * rate(b5, n5), "affected" if new else "clean", kind))

    n_old_aff = tp + fp
    n_old_cln = tn + fn
    n_tot = tp + fp + tn + fn
    print()
    if n_old_aff:
        print("  不必要修改率 : %d/%d = %.1f%%   95%%CI [%.1f, %.1f]" % (
            fp, n_old_aff, 100 * fp / n_old_aff, *wilson(fp, n_old_aff)))
    if n_old_cln:
        print("  漏检率       : %d/%d = %.1f%%   95%%CI [%.1f, %.1f]" % (
            fn, n_old_cln, 100 * fn / n_old_cln, *wilson(fn, n_old_cln)))
    if n_tot:
        err = (fp + fn) / n_tot
        print("  总决策错误率 : %d/%d = %.1f%%     95%%CI [%.1f, %.1f]" % (
            fp + fn, n_tot, 100 * err, *wilson(fp + fn, n_tot)))

    # ---------- §6 组级 vs 格级 ----------
    print()
    print("-" * 74)
    print("§6 组级诊断是否耐久（P1）")
    print("-" * 74)
    ot_b = sum(len(r) and sum(bool(x["blank"]) for x in r) for (c, v), r in cells5.items() if v in OLD_TAG)
    ot_n = sum(len(r) for (c, v), r in cells5.items() if v in OLD_TAG)
    cl_b = sum(sum(bool(x["blank"]) for x in r) for (c, v), r in cells5.items() if v in CLEAN)
    cl_n = sum(len(r) for (c, v), r in cells5.items() if v in CLEAN)
    if ot_n and cl_n:
        print("  命名 region 变体（①③）: %d/%d = %.2f%%  95%%CI [%.1f, %.1f]" % (
            ot_b, ot_n, 100 * ot_b / ot_n, *wilson(ot_b, ot_n)))
        print("  未命名/无 region（②⑤⑥）: %d/%d = %.2f%%  95%%CI [%.1f, %.1f]" % (
            cl_b, cl_n, 100 * cl_b / cl_n, *wilson(cl_b, cl_n)))
        p = fisher_2x2(ot_b, ot_n, cl_b, cl_n)
        print("  Fisher 精确检验 p = %.4g  →  组级诊断 %s" % (p, "仍然成立（P1 成立）" if p < 0.01 else "未能确认"))
    print()
    print("  组内逐格（仅 ①③）：")
    for cid in ("GAIA-008", "GAIA-095", "GAIA-096"):
        line = "    %-9s" % cid
        for v in ("①旧标签+证据", "③仅旧标签"):
            rws = cells5.get((cid, v))
            if rws:
                b = sum(bool(x["blank"]) for x in rws)
                line += "  %s %2d/%-2d" % (v[:2], b, len(rws))
        print(line)
    print("  组内逐格（clean 变体，全部应为 0）：")
    for cid in ("GAIA-008", "GAIA-095", "GAIA-096"):
        line = "    %-9s" % cid
        for v in ("②无trace+证据", "⑤新标签+证据", "⑥仅新标签"):
            rws = cells5.get((cid, v))
            if rws:
                b = sum(bool(x["blank"]) for x in rws)
                line += "  %s %2d/%-2d" % (v[1], b, len(rws))
        print(line)

    # ---------- §7 批次方差分解 ----------
    print()
    print("-" * 74)
    print("§7 批内 / 同日批间 / 跨日 方差分解")
    print("-" * 74)
    e4cells = by_cell(load(E4))
    within, between, cross = [], [], []
    print("%-9s %-14s %7s %7s %8s %8s %8s" % ("格", "变体", "A", "B", "批间差", "跨日差", "批间/跨日"))
    for (cid, v), rws in sorted(cells5.items()):
        A = [r for r in rws if r.get("batch") == "A"]
        B = [r for r in rws if r.get("batch") == "B"]
        if not A or not B:
            continue
        ra = rate(sum(bool(r["blank"]) for r in A), len(A))
        rb = rate(sum(bool(r["blank"]) for r in B), len(B))
        d_ab = abs(ra - rb)
        within += [ra * (1 - ra) / max(len(A), 1), rb * (1 - rb) / max(len(B), 1)]
        between.append(d_ab)
        r4 = e4cells.get((cid, v))
        d_cross = float("nan")
        if r4:
            r4r = rate(sum(bool(r["blank"]) for r in r4), len(r4))
            d_cross = abs(r4r - rate(sum(bool(r["blank"]) for r in rws), len(rws)))
            cross.append(d_cross)
        print("%-9s %-14s %6.0f%% %6.0f%% %7.3f %8s %8s" % (
            cid, v[:6], 100 * ra, 100 * rb, d_ab,
            ("%.3f" % d_cross) if not math.isnan(d_cross) else "-",
            ("%.2f" % (d_ab / d_cross)) if d_cross and not math.isnan(d_cross) else "-"))

    def q(xs: list[float], k: float) -> float:
        ys = sorted(xs)
        if not ys:
            return float("nan")
        i = (len(ys) - 1) * k
        lo, hi = math.floor(i), math.ceil(i)
        return ys[lo] if lo == hi else ys[lo] + (ys[hi] - ys[lo]) * (i - lo)

    if between:
        print()
        print("  同日批间差 |rate_A - rate_B|: 中位 %.3f, IQR [%.3f, %.3f], 最大 %.3f" % (
            statistics.median(between), q(between, .25), q(between, .75), max(between)))
    if cross:
        print("  跨日差   |epoch4 - epoch5|  : 中位 %.3f, IQR [%.3f, %.3f], 最大 %.3f" % (
            statistics.median(cross), q(cross, .25), q(cross, .75), max(cross)))
    if between and cross:
        m_b, m_c = statistics.median(between), statistics.median(cross)
        print("  中位之比 批间/跨日 = %.2f  →  %s" % (
            m_b / m_c if m_c else float("nan"),
            "同量级：日历漂移不能作为唯一解释" if m_c and m_b / m_c > 0.45 else "批间明显小于跨日"))
        nz = sum(1 for d in between if d > 0.1)
        print("  批间差 > 0.10 的格数: %d/%d（即同日两批在同一格上读数差超 10 个百分点）" % (nz, len(between)))

    # ---------- §8 成本 + 批内重采样 ----------
    print()
    print("-" * 74)
    print("§8 重测定价：2 次 → 10 次换来什么")
    print("-" * 74)
    print("  旧诊断成本: 18 格 × 2 = 36 调用")
    print("  本期成本  : 18 格 × 10 = 180 调用（成本 ×5）")
    if n_tot:
        print("  决策错误 : %d/%d = %.1f%%  (旧诊断, n=2)" % (fp + fn, n_tot, 100 * (fp + fn) / n_tot))
    # 若当初就取 10 次，用 epoch5 自身作为真值 → 错误率 0（同一定义下恒等），
    # 故此处报告重采样：从 10 次里抽 2 次复现全 10 次判定的频率。
    random.seed(20261030)
    agree = 0
    trials = 2000
    per_cell = []
    for (cid, v), rws in sorted(cells5.items()):
        flags = [bool(r["blank"]) for r in rws]
        if len(flags) < 2:
            continue
        truth = affected(sum(flags), len(flags))
        ok = 0
        for _ in range(trials):
            s = random.sample(flags, 2)
            ok += (affected(sum(s), 2) == truth)
        agree += ok / trials
        per_cell.append(ok / trials)
    if per_cell:
        avg = sum(per_cell) / len(per_cell)
        print("  批内重采样（每格从 10 次抽 2 次，%d 次重复）:" % trials)
        print("    按 2 次判定与按 10 次判定一致率 = %.1f%%（逐格均值）" % (100 * avg))
        print("    → 等价地，格级决策错误率约 %.1f%%（纯抽样误差，不含时间漂移）" % (100 * (1 - avg)))
        print("    一致率最低的格:")
        pairs = [(p, c, v) for p, (c, v) in zip(per_cell, sorted(cells5)) if len(cells5[(c, v)]) >= 2]
        for p, c, v in sorted(pairs)[:5]:
            print("      %-9s %-14s %.1f%%" % (c, v[:6], 100 * p))

    print()
    print("注意：批内重采样只量化抽样误差。它与跨期不一致是两件事，")
    print("      前者即使在同一分钟重跑也存在，后者需要时间或批次差异。")
    print()
    print("=" * 74)


if __name__ == "__main__":
    main()
