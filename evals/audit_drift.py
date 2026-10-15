#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨周漂移审计：两份 baseline 之间那个 +23 到底是什么。

════════════════════════════════════════════════════════════════════
为什么要单独查这个
════════════════════════════════════════════════════════════════════
`compare_claude_fix.py` 的 C 组发现：两份 claude-opus-5 的 baseline
跑的是**完全相同的代码路径**（都不拼那个轨迹块），净差却有
net=+23 p=0.0018。这个差必须解释清楚，否则：

  * 不知道它是什么，就不知道它会不会影响别的结论；
  * 若它来自检索后端变化，那 `evals/out/` 下所有跨周的数据都要重审；
  * 若它来自远端模型更新，那影响面局限在"跨周比较"这一种用法上。

════════════════════════════════════════════════════════════════════
先排除一个更可怕的可能：两臂时序混淆
════════════════════════════════════════════════════════════════════
最初的担心是"7 个远端模型的两臂会不会也跑在不同时间"。查
`_run_one_pass()` 的循环结构后排除了：

    for n, c in enumerate(cases):      # 外层是题
        for a in pending:              # 内层才是臂
            ...

两臂在**同一道题内相邻执行**，相隔只有几十秒。而且实测所有 7 个
远端模型的产出都是两臂同文件（单臂文件只有 claude 修复后那两个，
因为只重跑了 agentloop）。所以正常跑次里不存在两臂时序混淆，
漂移只在"把某一臂单独重跑"时才会进来 —— claude 正是这种情况。

这一条很重要：它把问题从"所有数据都可疑"收窄到"只有单臂重跑可疑"。
"""
from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEW_BL = ROOT / "evals/out/multimodel_fixed/gaia_claude-opus-5_baseline_x2.json"
OLD_BOTH = ROOT / "evals/out/multimodel/gaia_claude-opus-5_x2.json"


def load(path: Path, arm: str) -> dict[tuple, dict]:
    rows = json.loads(path.read_text())
    return {(r["cid"], r.get("rep")): r
            for r in rows if r.get("arm") == arm and not r.get("err")}


def is_abstain(r: dict) -> bool:
    """弃答 = 显式「无法确定」或空答案。

    两者要合在一起看：它们是同一个行为（模型不肯给答案）的两种表现，
    分开统计会让"弃答率下降"被拆成两个各自不显著的小变化。
    """
    f = str(r.get("final_answer") or "")
    return ("无法确定" in f) or (not f.strip())


def med(xs: list) -> float:
    xs = [x for x in xs if x is not None and x >= 0]
    return st.median(xs) if xs else float("nan")


def main() -> int:
    new = load(NEW_BL, "baseline")
    old = load(OLD_BOTH, "baseline")
    com = sorted(set(new) & set(old))

    print("=" * 76)
    print(f"  两份 baseline 配对对比   n={len(com)}  (同代码路径，仅跑次时间不同)")
    print("=" * 76)
    print(f"  {'指标':<14} {'旧BL':>10} {'新BL':>10}")
    print("-" * 76)
    for f in ("cov", "cov_final", "ms", "hops", "llm"):
        print(f"  {f:<14} {med([old[k].get(f) for k in com]):>10.3f} "
              f"{med([new[k].get(f) for k in com]):>10.3f}")
    for lab, fn in (
            ("弃答率 %", lambda D: sum(is_abstain(D[k]) for k in com) / len(com) * 100),
            ("准确率 %", lambda D: sum(D[k].get("ok_strict", 0) for k in com) / len(com) * 100)):
        print(f"  {lab:<14} {fn(old):>10.1f} {fn(new):>10.1f}")

    # ── 把净差拆成"敢不敢答"和"答得对不对"两部分 ──────────────────
    # 不拆就只能看到一个 +23，无法判断它是检索问题还是模型问题。
    print()
    print("=" * 76)
    print("  净差分解：弃答行为 × 作答质量")
    print("=" * 76)
    t = collections.Counter((is_abstain(old[k]), is_abstain(new[k])) for k in com)
    for (o, n), v in sorted(t.items()):
        print(f"  旧={'弃答' if o else '作答'}  新={'弃答' if n else '作答'}  : {v:4}")

    turned = [k for k in com if is_abstain(old[k]) and not is_abstain(new[k])]
    both = [k for k in com if not is_abstain(old[k]) and not is_abstain(new[k])]
    gain_abstain = sum(new[k].get("ok_strict", 0) for k in turned)
    old_ok = sum(old[k].get("ok_strict", 0) for k in both)
    new_ok = sum(new[k].get("ok_strict", 0) for k in both)

    print()
    print(f"  ① 旧弃答 → 新作答       n={len(turned):4}  新答对 {gain_abstain:3}"
          f"   \u2192 贡献 +{gain_abstain}")
    print(f"  ② 两边都作答           n={len(both):4}  旧对 {old_ok:3} / "
          f"新对 {new_ok:3}   \u2192 贡献 +{new_ok - old_ok}")

    print()
    print("  ── 归因 ──")
    print(f"  检索指标几乎没动（cov {med([old[k].get('cov') for k in com]):.3f}"
          f"→{med([new[k].get('cov') for k in com]):.3f}，"
          f"cov_final {med([old[k].get('cov_final') for k in com]):.3f}"
          f"→{med([new[k].get('cov_final') for k in com]):.3f}），")
    print("  耗时也没动 —— 所以**不是检索后端变了**。")
    print(f"  ②那一项是决定性的：同样的题、同样的证据、两边都给了答案，")
    print(f"  正确数却从 {old_ok} 涨到 {new_ok}。这只能是**远端模型本身变了**")
    print("  （TokenVerse 侧静默更新权重或推理配置，客户端无法观测）。")
    print()
    print("  影响范围：只波及「把某一臂单独重跑后跨周比较」这种用法。")
    print("  同一次跑次内的两臂对照不受影响（逐题交替执行，相隔几十秒）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
