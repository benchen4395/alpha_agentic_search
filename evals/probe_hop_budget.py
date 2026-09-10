# -*- coding: utf-8 -*-
"""核查方案③「max_hops 3→2」—— 前提不成立，因为它**早就是 2**。

════════════════════════════════════════════════════════════════════
我又搞错了一次：把 hops 口径当成了配置值
════════════════════════════════════════════════════════════════════
我看到结果文件里 `hops` 分布 {1:25, 2:40, 3:496}，就说"88% 撞满
max_hops=3，建议降到 2 省 42% 耗时"。查配置才发现：

    config.AGENT_LOOP_MAX_HOPS = 2      ← 默认早就是 2
    evals: MAX_HOP = AGENT_LOOP_MAX_HOPS + 1 = 3

`hops` 的口径是 **主链路首跳 + loop 内跳数**。所以 `hops=3` 意味着
loop 只跑了 2 跳，正是 MAX_HOPS=2 跑满的表现。配置文件里还写着当初
降到 2 的完整依据（第 4 跳两轮评测颗粒无收）。

也就是说方案③**已经实施过了**，我提的是一个已完成的改动。

════════════════════════════════════════════════════════════════════
真正生效的闸门是 LLM 调用数，不是跳数
════════════════════════════════════════════════════════════════════
    hops=3 的题 llm 调用均值 7.36，上限 AGENT_LOOP_MAX_LLM_CALLS=8
    撞满调用上限的: 193/496 (38.9%)

config.py 里其实已经预警过这件事（"这两个上限是双闸门，谁先触发谁
生效"）。近四成的题是被**调用数**掐停的，不是跳数。所以继续在跳数上
做文章方向就不对。

════════════════════════════════════════════════════════════════════
那再降一档（MAX_HOPS 2→1）行不行？—— 代价太大，不做
════════════════════════════════════════════════════════════════════
用 `ops` 字段（每跳实际执行的操作）估算截断代价：

    末跳 noop（截断无损）      n=305   其中答对 34
    末跳有产出（截断有风险）    n=122   其中答对 22
    → 最坏情况掉 22 题 = -3.9pp

而当前两臂差距本就是 0.0pp、MDE 1.8pp。**-3.9pp 是能被这把尺子清晰
读出来的真实退化**，为省成本付这个代价不划算。

════════════════════════════════════════════════════════════════════
真正的浪费在别处：48% 的题全程 noop
════════════════════════════════════════════════════════════════════
    全程 noop   n=270  llm 6.78  22.1s  正确率 10.0%
    有产出      n=286  llm 7.43  20.1s  正确率 19.9%

近一半的题，loop 的每一跳都对知识态零贡献 —— 花的钱和有产出的题
几乎一样（6.78 vs 7.43），耗时反而更长（22.1s vs 20.1s）。
这才是成本的真正去处。

但**不能**据此直接做"检测到 noop 就早停"：noop 与"检索不到证据"高度
相关（正确率 10.0% vs 19.9% 正是同一批题），早停很可能只是把
"注定答不对的题"提前结束 —— 省了钱，但也可能掐掉本来还有机会的题。
方向对不对必须实跑 A/B 才知道，离线数据回答不了。这一点与方案②
面临的反向因果问题是同一个。

结论：③ 无需实施（已完成）；再降一档不划算（-3.9pp）；
      真正的优化点是 noop 空转，但它需要实验而非推断。
"""
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from src.configs import config  # noqa: E402

RES = ROOT / "evals/out/bcz_v17_full289_x2.json"


def main() -> None:
    rows = json.loads(RES.read_text())
    al = [x for x in rows if x["arm"] == "agentloop" and not x.get("err")]

    print("=" * 74)
    print("① 配置现状：max_hops 早就是 2")
    print("=" * 74)
    print(f"    AGENT_LOOP_MAX_HOPS      = {config.AGENT_LOOP_MAX_HOPS}")
    print(f"    AGENT_LOOP_MAX_LLM_CALLS = {config.AGENT_LOOP_MAX_LLM_CALLS}")
    c = collections.Counter(x["hops"] for x in al)
    print(f"    结果文件 hops 分布: {dict(sorted(c.items()))}")
    print("    → hops = 主链路首跳 + loop内跳数，hops=3 即 loop 跑满 2 跳。")
    print("    → 方案③ 已经实施过了。")

    print()
    print("=" * 74)
    print("② 真正生效的闸门：LLM 调用数而非跳数")
    print("=" * 74)
    h3 = [x for x in al if x["hops"] == 3]
    if h3:
        at = sum(1 for x in h3
                 if x["llm"] >= config.AGENT_LOOP_MAX_LLM_CALLS)
        print(f"    hops=3 的题 llm 均值 "
              f"{statistics.mean([x['llm'] for x in h3]):.2f}"
              f"  上限 {config.AGENT_LOOP_MAX_LLM_CALLS}")
        print(f"    撞满调用上限: {at}/{len(h3)} ({at / len(h3) * 100:.1f}%)")

    print()
    print("=" * 74)
    print("③ 再降一档（MAX_HOPS 2→1）的代价")
    print("=" * 74)
    noop = [x for x in h3
            if len(x.get("ops") or []) >= 2 and x["ops"][-1] == "noop"]
    prod = [x for x in h3
            if len(x.get("ops") or []) >= 2 and x["ops"][-1] != "noop"]
    lost = sum(1 for x in prod if x.get("ok_strict"))
    print(f"    末跳 noop（截断无损）   n={len(noop):>3}  "
          f"答对 {sum(1 for x in noop if x.get('ok_strict'))}")
    print(f"    末跳有产出（有风险）    n={len(prod):>3}  答对 {lost}")
    print(f"    → 最坏掉 {lost} 题 = -{lost / max(len(al), 1) * 100:.1f}pp，"
          "而 MDE 只有 1.8pp")
    print("    → 这是能被尺子读出的真实退化，不划算。")

    print()
    print("=" * 74)
    print("④ 真正的浪费：全程 noop 的题")
    print("=" * 74)
    z = [x for x in al if x.get("ops") and all(o == "noop" for o in x["ops"])]
    nz = [x for x in al
          if x.get("ops") and not all(o == "noop" for o in x["ops"])]
    for lbl, s in (("全程 noop", z), ("有产出", nz)):
        if not s:
            continue
        print(f"    {lbl:<10} n={len(s):>3}  "
              f"llm {statistics.mean([x['llm'] for x in s]):.2f}  "
              f"{statistics.mean([x['ms'] for x in s]) / 1000:.1f}s  "
              f"正确率 {sum(1 for x in s if x.get('ok_strict')) / len(s) * 100:.1f}%")
    if z and al:
        print(f"\n    → {len(z) / len(al) * 100:.1f}% 的题 loop 全程零贡献，"
              "花钱一样多、耗时更长。")
        print("    ⚠️ 但不能据此直接做『noop 就早停』：noop 与『检索不到』高度")
        print("      相关，早停可能只是把注定答不对的题提前结束。需实跑 A/B。")

    print()
    print("=" * 74)
    print("结论：③ 无需实施（已完成）；再降一档 -3.9pp 不划算；")
    print("      真正的优化点是 noop 空转，但需要实验而非推断。")
    print("=" * 74)


if __name__ == "__main__":
    sys.exit(main())
