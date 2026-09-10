# -*- coding: utf-8 -*-
"""证伪「拦掉非 grounded 事实」这个改动 —— 它的前提是错的。

════════════════════════════════════════════════════════════════════
我给用户的建议 ① 和它的依据
════════════════════════════════════════════════════════════════════
我看到「grounded 事实占比 26.6%（378/1423）」，就下了结论：
「四分之三是模型自己编的，多跳在拿幻觉喂给下一跳」，
并建议「拦掉非 grounded 事实入下一跳」。

这个推断有两处硬伤，都是没查代码/没查数据就下的。

════════════════════════════════════════════════════════════════════
硬伤一：73.4% 里绝大多数根本不是幻觉，是**空槽位**
════════════════════════════════════════════════════════════════════
`Hop.grounded` 的定义是 `resolved and source == "search"`。
一个**压根没填上答案**（answer=UNKNOWN）的槽位，resolved=False，
因此 grounded 也是 False。我把它们全算成了"模型编的"。

按 answer 内容重新拆 1423 个 hop：

    空槽位（answer=unkown，没填上）  937   65.8%
    grounded（有检索证据）           378   26.6%
    planner 猜的（真幻觉风险）        108    7.6%

真正的幻觉风险只有 **7.6%**，不是 73.4%。差了一个数量级。
而空槽位恰恰是 `open_hops` 的工作队列 —— 它们是 loop 用来驱动
下一跳检索的信号，**拦掉它们等于把 loop 的驱动力拆了**。

════════════════════════════════════════════════════════════════════
硬伤二：这道拦截**已经存在**，而且做得比我提的更好
════════════════════════════════════════════════════════════════════
`KnowledgeState.as_trajectory_text(mark_unverified=True)` 已经给
planner 来源的条目加了「（未经检索核实，仅供参考）」标注，
`open_hops` / `complete` / `sufficient` 全部用 grounded 而非 resolved
做判据，`apply("update")` 里还有降级保护（不许 planner 覆盖 search）。

也就是说"别把猜测当事实"这件事，代码里已经有四道防线。
我提的"拦掉"反而更糟：标注保留了信息让作答模型自己权衡，
硬删则是直接丢弃 —— 而下面的数据说明这些猜测**是有用的**。

════════════════════════════════════════════════════════════════════
硬伤三：数据显示带 planner 猜测的题**正确率更高**
════════════════════════════════════════════════════════════════════
按每题的 planner 猜测条数分层（n=561）：

    非grounded猜测=0    n=498   正确率 14.3%
    非grounded猜测=1    n= 32   正确率 21.9%   ← 更高
    非grounded猜测=2    n= 18   正确率 22.2%   ← 更高
    非grounded猜测=3+   n= 13   正确率 15.4%

方向与"猜测有害"完全相反。样本小（n=32/18/13）读不出显著性，
但至少可以确定：**没有任何证据支持"拦掉它们会变好"**。
在一个 MDE 1.8pp 的尺子下做一个方向存疑的改动，是负期望。

════════════════════════════════════════════════════════════════════
真正有信号的是另一个切分
════════════════════════════════════════════════════════════════════
    有 ≥1 个 grounded 事实   n=286   正确率 19.9%
    零 grounded 事实         n=275   正确率  9.8%
                                     ────────────
                                     差 10.1pp

这才是真实的分野：**能不能检索到证据**决定了成败，
而不是"有没有混入猜测"。它与前面四个探针的结论完全一致 ——
瓶颈始终在检索召回。

本脚本把上述三项检查固化，任何人可一键复现证伪过程。
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
RES = ROOT / "evals/out/bcz_v17_full289_x2.json"

EMPTY = {"unkown", "unknown", "未知", "不详", "n/a", ""}


def is_empty(h: dict) -> bool:
    return (h.get("answer") or "").strip().lower() in EMPTY


def main() -> None:
    rows = json.loads(RES.read_text())
    al = [x for x in rows if x["arm"] == "agentloop" and not x.get("err")]

    print("=" * 74)
    print("① 1423 个 hop 的真实构成（拆开所谓的『73% 是幻觉』）")
    print("=" * 74)
    c = collections.Counter()
    for x in al:
        for h in (x.get("hop_facts") or []):
            if h.get("grounded"):
                c["grounded（有检索证据）"] += 1
            elif is_empty(h):
                c["空槽位（没填上）"] += 1
            else:
                c["planner 猜的（真幻觉风险）"] += 1
    tot = sum(c.values()) or 1
    for k, v in c.most_common():
        print(f"    {k:<26} {v:>5}  {v / tot * 100:5.1f}%")
    print(f"\n    → 真幻觉风险仅 {c['planner 猜的（真幻觉风险）'] / tot * 100:.1f}%，"
          f"不是 73.4%。")
    print(f"    → {c['空槽位（没填上）'] / tot * 100:.1f}% 是 open_hops 工作队列，"
          "拦掉等于拆掉 loop 的驱动力。")

    print()
    print("=" * 74)
    print("② 按每题 planner 猜测条数分层看正确率（『猜测有害』成立吗）")
    print("=" * 74)
    buck = collections.defaultdict(list)
    for x in al:
        n = sum(1 for h in (x.get("hop_facts") or [])
                if not h.get("grounded") and not is_empty(h))
        buck[min(n, 3)].append(x)
    for k in sorted(buck):
        s = buck[k]
        acc = sum(1 for x in s if x.get("ok_strict")) / len(s) * 100
        print(f"    猜测={k}{'+' if k == 3 else ' '}  n={len(s):>3}  "
              f"正确率 {acc:5.1f}%")
    print("\n    → 方向与『猜测有害』相反。没有证据支持拦截会变好。")

    print()
    print("=" * 74)
    print("③ 真正有信号的切分：有没有检索到证据")
    print("=" * 74)
    has = [x for x in al
           if any(h.get("grounded") for h in (x.get("hop_facts") or []))]
    non = [x for x in al
           if not any(h.get("grounded") for h in (x.get("hop_facts") or []))]
    for lbl, s in (("有 ≥1 个 grounded", has), ("零 grounded", non)):
        if not s:
            continue
        acc = sum(1 for x in s if x.get("ok_strict")) / len(s) * 100
        print(f"    {lbl:<18} n={len(s):>3}  正确率 {acc:5.1f}%")
    if has and non:
        d = (sum(1 for x in has if x.get("ok_strict")) / len(has)
             - sum(1 for x in non if x.get("ok_strict")) / len(non)) * 100
        print(f"\n    → 差 {d:.1f}pp。成败取决于**能否检索到证据**，")
        print("      而不是『有没有混入猜测』。与全部检索探针的结论一致。")

    print()
    print("=" * 74)
    print("结论：方案① 不应实施（前提错误 + 已有实现 + 数据方向相反）")
    print("=" * 74)


if __name__ == "__main__":
    sys.exit(main())
