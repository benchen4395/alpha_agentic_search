"""两轮评测结果的配对对照 —— 附噪声基线与显著性检验。

════════════════════════════════════════════════════════════════════
为什么必须有这个脚本
════════════════════════════════════════════════════════════════════
我在 v5 的结果上犯过一次典型错误：读出「agentloop 净 +9、
suggest3 净 +8，多赢 1 题却贵 3 倍」，并据此准备判定五角色过度设计。

而实测同一道题在两轮之间的**翻转率是 18%**（baseline 臂 16%，
它单跳、无 loop、无 visit，因此那是纯噪声下界）。在这个噪声水平下
「多赢 1 题」毫无意义 —— McNemar 检验 p=1.000。

结论：**±3 以内的差异不能解读。** 而噪声基线是白拿的 ——
baseline 臂本来就在跑，它的翻转率直接就是下界。

用法:
    python evals/compare_runs.py evals/out/three_arm_v5_99.json \
                                 evals/out/three_arm_v6_99.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

ARMS = ("baseline", "suggest3", "agentloop")


def ok(rec: dict) -> bool:
    """严格判对。兼容中途新增字段的旧结果（回落到 `ok`）。"""
    return bool(rec.get("ok_strict", rec.get("ok", False)))


def load(path: str) -> dict[str, dict[str, dict]]:
    rows = json.load(open(path, encoding="utf-8"))
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["cid"], {})[r["arm"]] = r
    return by


def mcnemar_p(b: int, c: int) -> float:
    """McNemar 精确检验的双尾 p 值。

    只看**不一致**的那些题（一个对、另一个错），因为两者都对或
    两者都错的题对"谁更强"不提供任何信息。这正是配对二分类
    该用的检验 —— 直接比总正确数会把配对结构丢掉，从而低估显著性
    所需的差距。
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(tail * 2, 1.0)


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    old, new = load(sys.argv[1]), load(sys.argv[2])
    cids = [c for c in old if c in new
            and len(old[c]) == len(new[c]) == len(ARMS)]
    print(f"可配对 {len(cids)} 题\n")

    print("=" * 74)
    print("一、每臂 v_old → v_new 的逐题变化（配对，比看总数可靠）")
    print("=" * 74)
    for a in ARMS:
        fix = sum(1 for c in cids if not ok(old[c][a]) and ok(new[c][a]))
        brk = sum(1 for c in cids if ok(old[c][a]) and not ok(new[c][a]))
        print(f"  {a:10} 修好 {fix:2}  弄坏 {brk:2}  "
              f"不变 {len(cids)-fix-brk:2}  净 {fix-brk:+d}")

    print()
    print("=" * 74)
    print("二、噪声基线 —— 先看这个，再看上面的净值")
    print("=" * 74)
    flips = {}
    for a in ARMS:
        f = sum(1 for c in cids if ok(old[c][a]) != ok(new[c][a]))
        flips[a] = f
        print(f"  {a:10} 翻转 {f:2}/{len(cids)} = {f/len(cids):.0%}")
    base = flips.get("baseline", 0)
    print(f"\n  ⚠️ baseline 单跳、无 loop、无 visit，其 {base/len(cids):.0%} "
          f"是**纯噪声下界**")
    print(f"     （来源：LLM 采样、搜索结果漂移、网页内容变动）")
    print(f"  ⚠️ 因此 ±{max(base//3, 3)} 以内的差异不应解读为效应。")

    print()
    print("=" * 74)
    print("三、McNemar 检验（配对二分类的正确检验）")
    print("=" * 74)
    for tag, V in (("old", old), ("new", new)):
        for x, y in (("agentloop", "suggest3"),
                     ("agentloop", "baseline"),
                     ("suggest3", "baseline")):
            b = sum(1 for c in cids if ok(V[c][x]) and not ok(V[c][y]))
            d = sum(1 for c in cids if ok(V[c][y]) and not ok(V[c][x]))
            p = mcnemar_p(b, d)
            print(f"  {tag} {x:10} vs {y:10}: {b:2} : {d:2}"
                  f"  p={p:.3f}  {'显著 ✓' if p < 0.05 else '不显著'}")
        print()

    print("=" * 74)
    print("四、成本对照（净收益必须和成本一起看）")
    print("=" * 74)
    for tag, V in (("old", old), ("new", new)):
        for a in ARMS:
            s = sum(ok(V[c][a]) for c in cids)
            llm = sum(V[c][a].get("llm", 0) for c in cids)
            msl = sorted(V[c][a]["ms"] / 1000 for c in cids)
            print(f"  {tag} {a:10} 严格 {s:2}  LLM总 {llm:4}  "
                  f"中位 {msl[len(msl)//2]:6.1f}s")
        print()


if __name__ == "__main__":
    main()
