# -*- coding: utf-8 -*-
"""核查方案②「收敛判据改为证据驱动」—— 反向因果成立，原始信号是假的。

════════════════════════════════════════════════════════════════════
我当初的依据
════════════════════════════════════════════════════════════════════
    trajectory_complete（主动收敛）  n= 48   正确率 39.6%
    max_hops（撞上限）              n=496   正确率 12.7%
                                            ───────────
                                            3.1 倍

我据此说"『知道该停』和『答得对』强相关，应该把收敛判据做得更好"。
但这里有一个必须先排除的解释：**不是"会收敛所以答得对"，而是
"检索到证据了，所以既能收敛、也能答得对"** —— 证据是共同原因。

════════════════════════════════════════════════════════════════════
为什么这个混淆几乎必然存在：看 complete 的定义
════════════════════════════════════════════════════════════════════
`KnowledgeState.complete` = `bool(trajectory) and not open_hops`，
而 `open_hops` 判据是 `not h.grounded`。所以

    trajectory_complete  ⟺  **所有槽位都 grounded**

也就是说 stop_reason 根本不是一个独立于证据的变量，它**按定义**
就是"证据完备"的同义词。拿它和正确率相关，等于拿证据完备度和
正确率相关 —— 这解释不了"改进收敛判据"能带来任何东西。

════════════════════════════════════════════════════════════════════
分层检验：控制证据完备度后，收敛的独立效应消失
════════════════════════════════════════════════════════════════════
按 grounded 比例（gfrac = grounded槽位数 / 总槽位数）分层：

    gfrac = 0（零证据）      n=275   正确率  9.8%   主动收敛 0
    gfrac = 0~0.5           n= 88   正确率 12.5%   主动收敛 0
    gfrac = 0.5~1.0         n=119   正确率 16.0%   主动收敛 0
    gfrac = 1.0（全grounded） n= 79   正确率 34.2%   主动收敛 48

正确率随 gfrac **单调上升** 9.8 → 12.5 → 16.0 → 34.2%，
而"主动收敛"只出现在最后一层 —— 完全符合"证据是共同原因"的图景。

在 gfrac=1.0 这一层**内部**比较（此时证据完备度已被控制住）：

    主动收敛    19/48 = 39.6%
    未收敛      8/31  = 25.8%
    差 +13.8pp   z=1.26   p=0.207   ❌ 读不出

原始的 3.1 倍差距（39.6% vs 12.7%）在分层后缩到 +13.8pp 且不显著。
要在 80% 功效下检出这个残差需要每组 n≈186，当前只有 48/31。

════════════════════════════════════════════════════════════════════
结论
════════════════════════════════════════════════════════════════════
1. 原始信号的绝大部分是**反向因果**：证据完备 → 既收敛又答对。
2. 剩下那点残差（+13.8pp）读不出，且样本量差 4 倍以上。
3. 更根本的是：`complete` 按定义就等于"全部 grounded"，
   而 gfrac 的分布（零证据占 49%）说明**根本问题仍是检索不到证据**。
   把收敛判据做得再聪明，也改变不了 275 题一条证据都没有这件事。

所以方案② 不实施。这与前面所有探针指向同一处：瓶颈在检索召回。

⚠️ 附带说明 `sufficient`（比 complete 宽松的判据）已经存在于
   knowledge.py，且 v8 就试过放宽条件①，实测 max_hops 仍占 85%。
   也就是说"放宽收敛判据"这条路，本仓库历史上已经走过并失败过。
"""
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
RES = ROOT / "evals/out/bcz_v17_full289_x2.json"


def gfrac(x: dict):
    hf = x.get("hop_facts") or []
    if not hf:
        return None
    return sum(1 for h in hf if h.get("grounded")) / len(hf)


def two_prop(ka: int, na: int, kb: int, nb: int):
    """两比例 z 检验，返回 (pa, pb, z, p)。"""
    if not na or not nb:
        return 0.0, 0.0, 0.0, 1.0
    pa, pb = ka / na, kb / nb
    p = (ka + kb) / (na + nb)
    se = math.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    if se == 0:
        return pa, pb, 0.0, 1.0
    z = (pa - pb) / se
    return pa, pb, z, math.erfc(abs(z) / math.sqrt(2))


def main() -> None:
    rows = json.loads(RES.read_text())
    al = [x for x in rows if x["arm"] == "agentloop" and not x.get("err")]

    print("=" * 74)
    print("① 原始观察（我当初的依据）")
    print("=" * 74)
    for lbl, sr in (("trajectory_complete", "trajectory_complete"),
                    ("max_hops", "max_hops")):
        s = [x for x in al if x.get("stop_reason") == sr]
        if s:
            print(f"    {lbl:<22} n={len(s):>3}  "
                  f"正确率 {sum(1 for x in s if x.get('ok_strict')) / len(s) * 100:5.1f}%")

    print()
    print("=" * 74)
    print("② 按证据完备度 gfrac 分层（complete 按定义 ⟺ gfrac=1.0）")
    print("=" * 74)
    buck = collections.defaultdict(list)
    for x in al:
        f = gfrac(x)
        if f is None:
            continue
        k = ("1.0(全grounded)" if f >= 0.999 else
             "0.5~1.0" if f >= 0.5 else
             "0~0.5" if f > 0 else "0(零证据)")
        buck[k].append(x)
    for k in ("0(零证据)", "0~0.5", "0.5~1.0", "1.0(全grounded)"):
        s = buck.get(k, [])
        if not s:
            continue
        tc = sum(1 for x in s
                 if x.get("stop_reason") == "trajectory_complete")
        print(f"    gfrac={k:<16} n={len(s):>3}  "
              f"正确率 {sum(1 for x in s if x.get('ok_strict')) / len(s) * 100:5.1f}%"
              f"  主动收敛 {tc}")
    print("\n    → 正确率随 gfrac 单调上升，而主动收敛只出现在最后一层。")
    print("      完全符合『证据完备是共同原因』的图景。")

    print()
    print("=" * 74)
    print("③ 分层检验：gfrac=1.0 层内，收敛还有独立效应吗")
    print("=" * 74)
    s = buck.get("1.0(全grounded)", [])
    a = [x for x in s if x.get("stop_reason") == "trajectory_complete"]
    b = [x for x in s if x.get("stop_reason") != "trajectory_complete"]
    ka = sum(1 for x in a if x.get("ok_strict"))
    kb = sum(1 for x in b if x.get("ok_strict"))
    pa, pb, z, pv = two_prop(ka, len(a), kb, len(b))
    print(f"    主动收敛  {ka}/{len(a)} = {pa * 100:.1f}%")
    print(f"    未收敛    {kb}/{len(b)} = {pb * 100:.1f}%")
    print(f"    差 {(pa - pb) * 100:+.1f}pp   z={z:.2f}   p={pv:.3f}   "
          f"{'✅ 显著' if pv < 0.05 else '❌ 读不出'}")
    d = abs(pa - pb)
    if d > 0:
        p = (ka + kb) / max(len(a) + len(b), 1)
        n = 2 * ((1.96 + 0.84) ** 2) * p * (1 - p) / (d ** 2)
        print(f"    检出需每组 n≈{math.ceil(n)}，当前 {len(a)}/{len(b)}")

    print()
    print("=" * 74)
    print("结论：② 不实施。原始 3.1 倍差距主要是反向因果，")
    print("      分层后残差 +13.8pp 读不出，且 49% 的题零证据 ——")
    print("      再聪明的收敛判据也改变不了『检索不到』这件事。")
    print("=" * 74)


if __name__ == "__main__":
    sys.exit(main())
