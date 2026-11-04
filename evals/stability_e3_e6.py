#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E3-E6 稳定性排查：找出对结论影响最大的那一期，并检验其是否符合"API 不稳定"。

四类证据
════════
A. 留一法（leave-one-out）：去掉某一期后，趋势检验 z 与方向计数如何变化。
   —— 回答"哪一期承载了结论"。
B. 逐期半分复现：每期内 attempt 1-5 与 6-10 视为两个半批，
   比较两半的触发率。这是数据里唯一能直接做的稳定性探针。
   —— 回答"该期内部是否可复现"。
C. 终点标签审计：error / finish_reason=length / 异常短答复。
   —— 回答"是不是服务挂了/降级了"。API 故障的典型痕迹是 error、超时、
      截断；模型状态切换的痕迹是干净的 stop + 空正文。
D. 时间聚集性：E5/E6 有 ts，检验空答在时间上是否成块（run test）。
   —— 分块 = 服务状态；随机散布 = 抽样。
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epochs as EE  # noqa: E402

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
FILES = {3: "epoch_20261027_reps10.json", 4: "epoch_20261028_reps10.json",
         5: "epoch_20261030_reps10.json", 6: "epoch_20261030b_reps10.json"}
OUT = BD / "STABILITY_E3_E6.md"
L = []


def say(s=""):
    L.append(s)
    print(s)


def ca(xs, ns):
    xs = np.asarray(xs, float)
    ns = np.asarray(ns, float)
    t = np.arange(len(xs), dtype=float)
    N = ns.sum()
    p = xs.sum() / N
    tb = (ns * t).sum() / N
    num = (ns * (t - tb) * (xs / ns - p)).sum()
    den = (p * (1 - p) * (ns * (t - tb) ** 2).sum()) ** 0.5
    z = num / den
    return float(z), float(2 * (1 - norm.cdf(abs(z))))


def runs_test(seq):
    """Wald-Wolfowitz runs test for a binary sequence."""
    seq = list(seq)
    n1 = sum(seq)
    n2 = len(seq) - n1
    if n1 == 0 or n2 == 0:
        return None
    r = 1 + sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (r - mu) / var ** 0.5
    return r, mu, z, 2 * (1 - norm.cdf(abs(z)))


raw = {e: json.loads((BD / f).read_text()) for e, f in FILES.items()}

say("# E3–E6 稳定性排查")
say()
say("生成时间 %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
say()

# ── 逐期触发组 ───────────────────────────────────────────────
say("## 0. 逐期触发组读数")
say()
say("| Epoch | trigger | clean | 窗口 | 跨度 |")
say("|---|---|---|---|---|")
for e in (3, 4, 5, 6):
    tb, tn = EE.group(e, EE.NAMED)
    cb, cn = EE.group(e, EE.CLEAN)
    ts = [r["ts"] for r in raw[e] if r.get("ts")]
    if ts:
        a = datetime.datetime.fromtimestamp(min(ts))
        b = datetime.datetime.fromtimestamp(max(ts))
        win = "%s→%s" % (a.strftime("%m-%d %H:%M"), b.strftime("%H:%M"))
        span = "%.0f min" % ((max(ts) - min(ts)) / 60)
    else:
        win, span = "无 ts 字段", "不可知"
    say("| %d | %d/%d = %.1f%% | %d/%d | %s | %s |"
        % (e, tb, tn, 100 * tb / tn, cb, cn, win, span))
say()

# ── A. 留一法 ────────────────────────────────────────────────
say("## A. 留一法：哪一期承载了结论")
say()
eps = [3, 4, 5, 6]
xs = [EE.group(e, EE.NAMED)[0] for e in eps]
ns = [EE.group(e, EE.NAMED)[1] for e in eps]
z_all, p_all = ca(xs, ns)
say("全部 E3–E6：z = %.2f, p = %.3g" % (z_all, p_all))
say()
say("| 去掉 | 剩余 z | 剩余 p | Δz | 剩余触发率 |")
say("|---|---|---|---|---|")
for i, e in enumerate(eps):
    kx = [x for j, x in enumerate(xs) if j != i]
    kn = [n for j, n in enumerate(ns) if j != i]
    z, p = ca(kx, kn)
    say("| E%d | %.2f | %.3g | %+.2f | %.1f%% |"
        % (e, z, p, z - z_all, 100 * sum(kx) / sum(kn)))
say()

# 方向计数留一
say("### 方向计数（阈值 1 个百分点）留一")
say()
cells = sorted(EE.cells(3))
for a, b in ((3, 6), (3, 5), (4, 6), (5, 6), (4, 5), (3, 4)):
    A, B = EE.cells(a), EE.cells(b)
    f = u = 0
    for c in cells:
        if c not in A or c not in B or not A[c][1] or not B[c][1]:
            continue
        ra = 100 * A[c][0] / A[c][1]
        rb = 100 * B[c][0] / B[c][1]
        if rb < ra - 1:
            f += 1
        elif rb > ra + 1:
            u += 1
    p = binomtest(f, f + u, 0.5, two_sided_or_twosided := "two-sided").pvalue if f + u else 1.0
    say("- E%d→E%d: %d 降 / %d 升，双侧 p = %.4f" % (a, b, f, u, p))
say()

# ── B. 半分复现 ──────────────────────────────────────────────
say("## B. 逐期半分复现（attempt 1–5 vs 6–10）")
say()
say("这是数据内可直接执行的稳定性探针。若某一期的两半差异远大于其他期，")
say("该期更可能是单一瞬态而非稳定状态。")
say()
say("| Epoch | 前半 trigger | 后半 trigger | 差 | Fisher p |")
say("|---|---|---|---|---|")
for e in eps:
    halves = {}
    for r in raw[e]:
        if "blank" not in r or r.get("error") or r["variant"] not in EE.NAMED:
            continue
        h = 1 if r["attempt"] <= 5 else 2
        a = halves.setdefault(h, [0, 0])
        a[0] += 1 if r["blank"] else 0
        a[1] += 1
    h1, h2 = halves[1], halves[2]
    p = fisher_exact([[h1[0], h1[1] - h1[0]], [h2[0], h2[1] - h2[0]]])[1]
    say("| %d | %d/%d = %.1f%% | %d/%d = %.1f%% | %+.1f | %.3f |"
        % (e, h1[0], h1[1], 100 * h1[0] / h1[1],
           h2[0], h2[1], 100 * h2[0] / h2[1],
           100 * h2[0] / h2[1] - 100 * h1[0] / h1[1], p))
say()

# ── C. 终点标签审计 ──────────────────────────────────────────
say("## C. 终点标签审计：是否留下 API 故障痕迹")
say()
say("| Epoch | n | error | finish=length | 空正文但 stop | 非空非 stop |")
say("|---|---|---|---|---|---|")
for e in eps:
    d = raw[e]
    err = sum(1 for r in d if r.get("error"))
    ln = sum(1 for r in d if r.get("finish_reason") == "length")
    blank_stop = sum(1 for r in d if r.get("blank") and r.get("finish_reason") == "stop")
    other = sum(1 for r in d if not r.get("blank") and r.get("finish_reason") not in ("stop",))
    say("| %d | %d | %d | %d | %d | %d |" % (e, len(d), err, ln, blank_stop, other))
say()

# reasoning_chars 分布
say("### 空答的签名一致性（reasoning_chars 与 finish_reason）")
say()
for e in eps:
    d = [r for r in raw[e] if r.get("blank")]
    rc = set(r.get("reasoning_chars") for r in d)
    fr = set(r.get("finish_reason") for r in d)
    say("- E%d：空答 %d 条，reasoning_chars ∈ %s，finish_reason ∈ %s"
        % (e, len(d), sorted(rc, key=lambda x: (x is None, x)), sorted(fr)))
say()

# 非空答复的长度：降级服务通常产出更短/更差的正文
say("### 非空答复的正文长度（降级服务的代理指标）")
say()
say("| Epoch | 非空 n | 长度中位数 | 均值 | 最短 |")
say("|---|---|---|---|---|")
for e in eps:
    lens = [len(r.get("content_preview") or "") for r in raw[e]
            if not r.get("blank") and (r.get("content_preview") or "")]
    if not lens:
        say("| %d | 0 | - | - | - |" % e)
        continue
    say("| %d | %d | %.0f | %.0f | %d |"
        % (e, len(lens), np.median(lens), np.mean(lens), min(lens)))
say()

# ── D. 时间聚集性 ────────────────────────────────────────────
say("## D. 时间聚集性：空答是否成块")
say()
say("成块 = 服务侧状态切换；随机散布 = 抽样波动。仅 E5/E6 有时间戳。")
say()
for e in (5, 6):
    d = [r for r in raw[e] if "blank" in r and not r.get("error") and r.get("ts")]
    d.sort(key=lambda r: r["ts"])
    for cid in ("GAIA-008", "GAIA-095", "GAIA-096"):
        for v in EE.NAMED:
            seq = [1 if r["blank"] else 0 for r in d if r["cid"] == cid and r["variant"] == v]
            if len(seq) < 4 or sum(seq) in (0, len(seq)):
                continue
            rt = runs_test(seq)
            if rt:
                r, mu, z, p = rt
                say("- E%d %s %s：序列 %s｜%d runs（期望 %.1f），p = %.3f"
                    % (e, cid, v[:6], "".join(map(str, seq)), r, mu, p))
say()

# GAIA-096 在 E6 的绝对时间位置
say("### E6 中 GAIA-096 触发格的调用时刻")
say()
d = sorted([r for r in raw[6] if r.get("ts")], key=lambda r: r["ts"])
for cid in ("GAIA-096", "GAIA-095"):
    for v in EE.NAMED:
        rows = [r for r in d if r["cid"] == cid and r["variant"] == v]
        if not rows:
            continue
        t0 = min(r["ts"] for r in d)
        marks = "".join("1" if r["blank"] else "0" for r in rows)
        span = [(r["ts"] - t0) / 60 for r in rows]
        say("- %s %s：%s｜首个 %.0f 分，末个 %.0f 分（相对本期起点）"
            % (cid, v[:6], marks, min(span), max(span)))
say()

OUT.write_text("\n".join(L) + "\n")
say("已写入 %s" % OUT.name)
