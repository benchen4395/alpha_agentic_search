# -*- coding: utf-8 -*-
"""用**当前**判分器重算历史结果文件的 ok_strict，并重跑 McNemar。

⚠️ 为什么需要它：判分器修好之后，历史结果文件里的 `ok_strict` 是用
**旧判分器**算的，已经过时。重跑评测要 11 小时，但判分只依赖
`answer` 正文（文件里存了 2000 字），可以离线重算 —— 秒级。

这也是一条通用能力：以后每次动 `judge()` 都该跑一遍，
确认改动对结论的影响，而不是靠"我觉得影响不大"。
"""
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import judge  # noqa: E402

path = ROOT / (sys.argv[1] if len(sys.argv) > 1
               else "evals/out/bcz_v17_full289_x2.json")
rows = json.loads(path.read_text())
ok = [x for x in rows if not x.get("err")]

changed = 0
for x in ok:
    new = judge(x.get("answer") or "", x.get("gold") or "", strict=True)
    if new != bool(x.get("ok_strict")):
        changed += 1
    x["ok_strict_new"] = new

print(f"{path.name}: {len(ok)} 条有效，判分变化 {changed} 条")
print()
print(f"{'arm':<12}{'旧严格准确率':>16}{'新严格准确率':>16}{'变化':>10}")
for a in ("baseline", "agentloop"):
    s = [x for x in ok if x["arm"] == a]
    o = sum(1 for x in s if x.get("ok_strict")) / len(s) * 100
    n = sum(1 for x in s if x["ok_strict_new"]) / len(s) * 100
    print(f"{a:<12}{o:>15.1f}%{n:>15.1f}%{n-o:>+9.1f}pp")


def mcnemar(key):
    win = lose = npair = 0
    for rp in sorted({x.get("rep", 1) for x in rows}):
        idx = {(x["cid"], x["arm"]): x for x in rows if x.get("rep", 1) == rp}
        for cid in {c for c, _ in idx}:
            xa, xb = idx.get((cid, "agentloop")), idx.get((cid, "baseline"))
            if not xa or not xb or xa.get("err") or xb.get("err"):
                continue
            npair += 1
            oa, ob = bool(xa.get(key)), bool(xb.get(key))
            if oa and not ob:
                win += 1
            elif ob and not oa:
                lose += 1
    nd = win + lose
    k = min(win, lose)
    p = (min(1.0, 2 * sum(comb(nd, i) for i in range(k + 1)) / 2 ** nd)
         if nd else 1.0)
    mde = 2.80 * (nd ** 0.5) / 2 / max(npair, 1) * 100
    return win, lose, nd, p, mde


print()
print("题内配对 McNemar（agentloop − baseline）")
for label, key in (("旧判分", "ok_strict"), ("新判分", "ok_strict_new")):
    w, l, nd, p, mde = mcnemar(key)
    print(f"  {label}  赢 {w:>3} 输 {l:>3} 净 {w-l:>+3}  n={nd:>3}  "
          f"p={p:.3f}  MDE={mde:.1f}pp  "
          f"{'✅显著' if p < 0.05 else '读不出'}")
