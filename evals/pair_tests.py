#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相邻读数对的逐格检验：18 格 × (N-1) 个边界。

为什么单独一个文件
════════════════
论文里 "$20$ of the $126$"、"twelve reach $p<0.05$"、"seven survive
$0.05/126$" 这三个数字此前是手算的，没有脚本可复现。九期接入后 126 变成 144，
再手算就是第二次犯同样的错，所以把口径固定在这里：

  - 一对（格, 边界）用 Fisher 精确检验比较该格在两个相邻读数的空白率；
  - 分母为零的格无法检验，记为不可用（不进入任何分母）；
  - 多重校正的分族是全部可用对数（论文用 0.05/126 时就是这个口径），
    不是 18 个格。

residual 与 residual_adj 的口径
══════════════════════════════
论文用两个阈值把一次相邻转移分类为 stable / shift / reversal：
  reversal: max(rate) >= 0.50 且 min(rate) == 0.00
  shift   : max(rate) - min(rate) >= 0.25
  stable  : 其余
非稳定（non-stable）= reversal + shift。这个分类只看两个读数内部的率差，
与 Fisher 检验无关，两者不能互相替代。

用法
════
  python evals/pair_tests.py [--periods R1 ... R9] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.numbers_series import (  # noqa: E402
    CIDS, ORDER, SERIES, TRIGGER, load,
)

try:
    from scipy.stats import fisher_exact
except ImportError:  # 退回到手写超几何，避免硬依赖
    fisher_exact = None


def _hypergeom_two_sided(a, b, c, d):
    """2x2 双侧 Fisher，无 scipy 时的回退实现。"""
    from math import comb

    def prob(a_, b_, c_, d_):
        n = a_ + b_ + c_ + d_
        return comb(a_ + b_, a_) * comb(c_ + d_, c_) / comb(n, a_ + c_)

    r1, r2 = a + b, c + d
    c1 = a + c
    obs = prob(a, b, c, d)
    total = 0.0
    for x in range(0, min(r1, c1) + 1):
        y, z = r1 - x, c1 - x
        w = r2 - z
        if y < 0 or z < 0 or w < 0:
            continue
        pr = prob(x, y, z, w)
        if pr <= obs * (1 + 1e-9):
            total += pr
    return min(1.0, total)


def fisher_two_sided(b1, n1, b2, n2):
    a, b = b1, n1 - b1
    c, d = b2, n2 - b2
    if fisher_exact is not None:
        return float(fisher_exact([[a, b], [c, d]])[1])
    return float(_hypergeom_two_sided(a, b, c, d))


def classify(seq):
    """seq: [(blank, n), ...] -> 'reversal' | 'shift' | 'stable' | None"""
    if not seq or any(n == 0 for _, n in seq):
        return None
    rates = [b / n for b, n in seq]
    if max(rates) >= 0.50 and min(rates) == 0.0:
        return "reversal"
    if max(rates) - min(rates) >= 0.25:
        return "shift"
    return "stable"


def load_series(labels=None):
    want = set(labels) if labels else None
    data = {}
    for key, date, files, reps, off in SERIES:
        if want and key not in want:
            continue
        agg, _sig, _bl = load(files, epoch1=(key == "R1"))
        data[key] = agg
    order = [k for k, *_ in SERIES if k in data]
    return data, order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="*", default=None,
                    help="默认取 numbers_series.SERIES 的全部期")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    data, labels = load_series(args.periods)
    cells = [(cid, v) for cid in CIDS for v in ORDER]

    rows = []
    for i in range(1, len(labels)):
        a, b = labels[i - 1], labels[i]
        for cid, v in cells:
            b1, n1 = data[a][(cid, v)]
            b2, n2 = data[b][(cid, v)]
            if n1 == 0 or n2 == 0:
                continue
            r1, r2 = b1 / n1, b2 / n2
            rows.append(dict(
                boundary="%s->%s" % (a, b), cell="%s %s" % (cid, v),
                trigger=v in TRIGGER, b1=b1, n1=n1, b2=b2, n2=n2,
                r1=r1, r2=r2, delta=r2 - r1,
                p=fisher_two_sided(b1, n1, b2, n2),
            ))

    n_pairs = len(rows)
    bonf = 0.05 / n_pairs if n_pairs else float("nan")
    sig05 = [r for r in rows if r["p"] < 0.05]
    sig_bonf = [r for r in rows if r["p"] < bonf]
    changed = [r for r in rows if abs(r["delta"]) > 1e-9]
    expected05 = 0.05 * n_pairs

    # 阈值分类，按格统计（与 Fisher 检验是两件事）
    cls_cnt = defaultdict(int)
    for cid, v in cells:
        seq = [tuple(data[k][(cid, v)]) for k in labels]
        c = classify(seq)
        if c:
            cls_cnt[c] += 1
    clf = [c for c in ("reversal", "shift", "stable") if cls_cnt[c]]

    # 相邻对是否整体不变（按率，而非按计数）
    def rate(k, cid, v):
        b, n = data[k][(cid, v)]
        return round(b / n, 9) if n else None

    identical_pairs = []
    for i in range(1, len(labels)):
        a, b = labels[i - 1], labels[i]
        same = [c for c in cells if rate(a, *c) == rate(b, *c)]
        tr_same = [c for c in same if c[1] in TRIGGER]
        identical_pairs.append(dict(boundary="%s->%s" % (a, b),
                                    identical=len(same), of=len(cells),
                                    trigger_identical=len(tr_same),
                                    trigger_of=len(
                                        [c for c in cells if c[1] in TRIGGER])))

    # 全期率不变
    stable_cells = [c for c in cells
                    if len({rate(k, *c) for k in labels}) == 1]
    bl_count = sum(1 for k in labels for c in cells
                   if data[k][c][1] for _ in range(data[k][c][0]))

    summary = dict(
        periods=labels, n_boundaries=len(labels) - 1,
        n_pairs=n_pairs, expected_below_05=expected05,
        n_below_05=len(sig05), n_below_bonferroni=len(sig_bonf),
        bonferroni_threshold=bonf,
        n_changed=len(changed),
        classification=dict(cls_cnt),
        classification_order=clf,
        identical_pairs=identical_pairs,
        stable_cells=[list(c) for c in stable_cells],
        n_stable_cells=len(stable_cells),
        blanks=bl_count,
        p_values=sorted(r["p"] for r in rows),
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0

    print("periods: %s" % ", ".join(labels))
    print("boundaries: %d   cell-pairs tested: %d" % (len(labels) - 1, n_pairs))
    print("expected below 0.05 under the null: %.1f" % expected05)
    print("observed below 0.05: %d" % len(sig05))
    print("Bonferroni %.3e -> %d survive" % (bonf, len(sig_bonf)))
    print("pairs that change at all (rate): %d" % len(changed))
    print("classification: %s" % dict(cls_cnt))
    print()
    print("adjacent boundaries, identical rate:")
    for r in identical_pairs:
        print("  %-12s %2d/%d cells identical   (%d/%d trigger)"
              % (r["boundary"], r["identical"], r["of"],
                 r["trigger_identical"], r["trigger_of"]))
    print()
    print("cells identical at every reading: %d" % len(stable_cells))
    for c in stable_cells:
        print("  %s %s" % c)
    print()
    print("blank records over the series: %d" % bl_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
