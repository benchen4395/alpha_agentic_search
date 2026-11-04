#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 补充分析：漂移是否随时间尺度增长，以及主检验的统计功效。

回答两个问题：
  1. 同日下午（约 30 分钟间隔）的读数离散度，是否小于跨 epoch（天级）的离散度？
     若两者相当，则「过期」不以日历时间为尺度，论文对机制的表述需改写。
  2. 主检验 P1 不成立（p=0.34），是效应不存在还是样本不足？
     给出可检测效应下限。

所有数字由本脚本产出。
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics as st
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
_spec = importlib.util.spec_from_file_location("ap2", Path(__file__).with_name("analyze_p2.py"))
ap2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap2)

SEED = 20261030
EPOCH_FILES = ("epoch_20261026_reps10.json", "epoch_20261027_reps10.json",
               "epoch_20261028_reps10.json", "epoch_20261030_reps10.json")


def pairwise_diffs(groups, keys):
    """所有格 × 所有批对的 |Δrate|（百分点）。"""
    out = []
    for c in keys:
        vals = [(100 * g[c][0] / g[c][1]) for g in groups if c in g]
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                out.append(abs(vals[i] - vals[j]))
    return out


def main() -> None:
    keys = sorted(ap2.EPOCH1)
    p2 = [ap2.load_batch(BD / ("p2_batch%d.json" % i)) for i in (1, 2, 3, 4)]
    ep = [ap2.load_batch(BD / f) for f in EPOCH_FILES]

    within = pairwise_diffs(p2, keys)
    across = pairwise_diffs(ep, keys)

    print("=== 1. 时间尺度与离散度 ===")
    print("同日下午 4 批（间隔约 30 分钟，5 次/格）：n=%d 对，均值 %.1f pp，中位 %.1f，最大 %.0f"
          % (len(within), st.mean(within), st.median(within), max(within)))
    print("跨 epoch   4 期（间隔 1–4 天，10 次/格）  ：n=%d 对，均值 %.1f pp，中位 %.1f，最大 %.0f"
          % (len(across), st.mean(across), st.median(across), max(across)))

    # 置换检验：观测差 vs 打乱标签后的分布
    pool = within + across
    obs = st.mean(within) - st.mean(across)
    rng = random.Random(SEED)
    cnt = 0
    N = 20000
    nw = len(within)
    for _ in range(N):
        rng.shuffle(pool)
        d = st.mean(pool[:nw]) - st.mean(pool[nw:])
        if abs(d) >= abs(obs):
            cnt += 1
    print("观测差（同日 − 跨日）= %+.2f pp，置换检验 p = %.4f（%d 次重排）"
          % (obs, cnt / N, N))

    # 抽样噪声参照：5 次 / 10 次在 p≈0.8 处的二项 SD
    print("纯抽样噪声参照：p=0.8, n=5 → %.1f pp；n=10 → %.1f pp"
          % (100 * math.sqrt(0.8 * 0.2 / 5), 100 * math.sqrt(0.8 * 0.2 / 10)))

    print("\n=== 2. 主检验的统计功效 ===")
    # 观测到的 54 个配对判定里，不一致对 b+c = 10（7 vs 3）
    b, c = 7, 3
    n_disc = b + c
    print("θ=0.50 时不一致格-批数 = %d（OLD 错 ADJ 对 %d，反向 %d），总配对 %d"
          % (n_disc, b, c, 54))
    # 精确 McNemar 在给定不一致数下，双侧 α=0.05 的临界值
    for nd in range(6, 31):
        p = ap2.mcnemar_exact(nd, 0) if nd else 1.0
        if p < 0.05:
            print("如果全部 %d 个不一致都偏向同一方向，p = %.4g（该方向可显著）" % (nd, p))
            break
    # 达到 α=0.05 显著所需的最小单一方向不一致数
    need = None
    for nd in range(1, 60):
        if ap2.mcnemar_exact(nd, 0) < 0.05:
            need = nd
            break
    print("全部偏向一侧时，达到 p<0.05 至少需要 %d 个不一致对" % need)
    # 2:1 方向比下的功效
    rng = random.Random(SEED)
    for nd in (10, 20, 30, 40, 54):
        hits = 0
        for _ in range(5000):
            b_s = sum(1 for _ in range(nd) if rng.random() < 2 / 3)
            if ap2.mcnemar_exact(b_s, nd - b_s) < 0.05:
                hits += 1
        print("  不一致对 = %2d、方向比 2:1 时，功效 = %.1f%%" % (nd, 100 * hits / 5000))

    print("\n=== 3. 阈值敏感性的解释 ===")
    # 5 次调用下 θ 的有效分界
    print("5 次调用时空白率取值 ∈ {0,.2,.4,.6,.8,1}：")
    for th in ap2.THETAS:
        lo = math.ceil(th * 5 - 1e-9)
        print("  θ=%.2f → 判定 affected 当且仅当 blank >= %d/5" % (th, lo))

    # 写摘要
    lines = [
        "# P2 补充分析",
        "",
        "## 时间尺度与离散度",
        "",
        "| 分组 | 批对数 | 均值 absΔ | 中位 | 最大 |",
        "|---|---|---|---|---|",
        "| 同日下午（约 30 分钟间隔，5 次/格）| %d | %.1f pp | %.1f | %.0f |"
        % (len(within), st.mean(within), st.median(within), max(within)),
        "| 跨 epoch（1–4 天，10 次/格）| %d | %.1f pp | %.1f | %.0f |"
        % (len(across), st.mean(across), st.median(across), max(across)),
        "",
        "观测差 %+.2f pp，置换检验 p = %.4f。" % (obs, cnt / N),
        "",
        "## 功效",
        "",
        "主检验只有 %d 个不一致对；全部偏向一侧时需 %d 个才能达到 p<0.05。"
        % (n_disc, need),
        "",
    ]
    (BD / "P2_SUPPLEMENT.md").write_text("\n".join(lines) + "\n")
    print("\n补充结果已写 %s" % (BD / "P2_SUPPLEMENT.md"))


if __name__ == "__main__":
    main()
