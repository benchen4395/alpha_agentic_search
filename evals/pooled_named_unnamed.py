#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""六期汇总：命名区 / 未命名区的合并率与 Fisher 检验。

口径（与 Table tab:epochs 一致）：
  named   = 变体 (i) 旧标签+证据、(iii) 仅旧标签   —— 其 evidence block 以
            「推理轨迹」为名的区域打头
  unnamed = (ii) 无trace+证据、(iv) 空块对照、(v) 新标签+证据、(vi) 仅新标签

E1 的两格从 analyze_p2.EPOCH1 取，E2-E6 从各自 JSON 取；error 行不计入分母。

所有数字由本脚本产出，正文引用的就是这里的输出。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

BD = Path(__file__).resolve().parent / "out" / "blank_diag"
OUT = BD / "POOLED_SIX.md"

NAMED = {"①旧标签+证据", "③仅旧标签"}
FILES = [
    (2, "epoch_20261026_reps10.json"),
    (3, "epoch_20261027_reps10.json"),
    (4, "epoch_20261028_reps10.json"),
    (5, "epoch_20261030_reps10.json"),
    (6, "epoch_20261030b_reps10.json"),
]


def epoch1_rows():
    spec = importlib.util.spec_from_file_location(
        "ap2", str(Path(__file__).resolve().parent / "analyze_p2.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return [(k[1], v[0], v[1]) for k, v in m.EPOCH1.items()]


def main() -> None:
    per_epoch = {}

    agg = {}
    for var, b, n in epoch1_rows():
        a = agg.setdefault(var, [0, 0])
        a[0] += b
        a[1] += n
    per_epoch[1] = agg

    for e, f in FILES:
        agg = {}
        for r in json.loads((BD / f).read_text()):
            if "blank" not in r or r.get("error"):
                continue
            a = agg.setdefault(r["variant"], [0, 0])
            a[1] += 1
            a[0] += 1 if r["blank"] else 0
        per_epoch[e] = agg

    L = ["# Pooled named vs unnamed, six epochs", ""]
    L += ["## Per epoch", "", "| Epoch | Named | Unnamed |", "|---|---|---|"]
    pool_n = [0, 0]
    pool_u = [0, 0]
    for e in sorted(per_epoch):
        nb = sum(v[0] for k, v in per_epoch[e].items() if k in NAMED)
        nn = sum(v[1] for k, v in per_epoch[e].items() if k in NAMED)
        ub = sum(v[0] for k, v in per_epoch[e].items() if k not in NAMED)
        un = sum(v[1] for k, v in per_epoch[e].items() if k not in NAMED)
        L.append("| %d | %d/%d = %.2f%% | %d/%d = %.2f%% |"
                 % (e, nb, nn, 100 * nb / nn, ub, un, 100 * ub / un))
        pool_n[0] += nb
        pool_n[1] += nn
        pool_u[0] += ub
        pool_u[1] += un

    L += ["", "## Pooled", "", "| Window | Named | Unnamed | Fisher p |",
          "|---|---|---|---|"]

    def window(eps):
        nb = nn = ub = un = 0
        for e in eps:
            nb += sum(v[0] for k, v in per_epoch[e].items() if k in NAMED)
            nn += sum(v[1] for k, v in per_epoch[e].items() if k in NAMED)
            ub += sum(v[0] for k, v in per_epoch[e].items() if k not in NAMED)
            un += sum(v[1] for k, v in per_epoch[e].items() if k not in NAMED)
        p = fisher_exact([[nb, nn - nb], [ub, un - ub]])[1]
        return nb, nn, ub, un, p

    for label, eps in (("epochs 1-5", [1, 2, 3, 4, 5]),
                       ("epochs 2-6", [2, 3, 4, 5, 6]),
                       ("epochs 1-6", [1, 2, 3, 4, 5, 6])):
        nb, nn, ub, un, p = window(eps)
        L.append("| %s | %d/%d = %.2f%% | %d/%d = %.2f%% | %.3g |"
                 % (label, nb, nn, 100 * nb / nn, ub, un, 100 * ub / un, p))

    nb, nn, ub, un, _ = window([1, 2, 3, 4, 5, 6])
    lo, hi = proportion_confint(nb, nn, method="wilson")
    lo2, hi2 = proportion_confint(ub, un, method="wilson")
    L += ["", "## Wilson intervals, all six epochs", "",
          "- named: %.2f%%, [%.4f, %.4f]" % (100 * nb / nn, lo, hi),
          "- unnamed: %.2f%%, [%.4f, %.4f]" % (100 * ub / un, lo2, hi2), ""]

    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
