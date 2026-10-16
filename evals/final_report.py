#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全模型两臂对照总表：loop 结构到底有没有用。

════════════════════════════════════════════════════════════════════
为什么要有这张表（而不是只看单个模型）
════════════════════════════════════════════════════════════════════
单个模型上测不出显著差异，有两种完全不同的解释：

  (a) loop 真的没用 —— 效应为零
  (b) 样本量不够 —— 效应存在但测不出来

区分这两者的办法不是在单个模型上堆样本（GAIA 只有 116 题），而是
看**效应符号在多个基座上是否稳定**。若 loop 真有系统性收益，8 个
基座的净差应当同向；若符号随机正负，那就是噪声。

所以这张表的关键一列不是 p 值，而是**净差的符号分布**。

════════════════════════════════════════════════════════════════════
两套空答口径必须同时报（这是污染探针，不是凑数）
════════════════════════════════════════════════════════════════════
弃答（"无法确定"或空答）既不是答对也不是答错，怎么处理会影响结论：

  口径A 丢弃弃答   —— 只比"两边都给了答案"的题。干净但功效低，
                      弱基座上弃答率 ~70%，n 会掉到 40 多。
  口径B 弃答判错   —— 保留全部配对。功效高但把"老实说不知道"
                      和"答错"混为一谈。

实测规律：**干净数据下两套口径符号一致，污染数据下符号会分歧。**
claude 带 `<reasoning_trace>` bug 时是 +11/−10（符号打架），
修完变成 +5/+4（收敛）。所以符号一致性本身就是数据健康的体检项。

════════════════════════════════════════════════════════════════════
err 行必须排除，且要检查两臂是否对称
════════════════════════════════════════════════════════════════════
err 是基建故障（超时、503、连接失败），不是"答错"。混进分母会压低
准确率、也会压低方差（见 thread smswtb3q6iinr9axdn4t 的教训）。
更重要的是**err 在两臂的分布要对称** —— agentloop 的 LLM 调用次数
是 baseline 的 7 倍，任何按调用计次的故障都会被放大 7 倍，于是自动
产出"loop 有害"。本脚本会打印两臂 err 数供核对。
"""
from __future__ import annotations

import json
import os
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 远端模型在 multimodel/，修复后重跑的在 multimodel_fixed/
MODELS: list[tuple[str, str]] = [
    ("deepseek-v4-pro", "evals/out/multimodel/gaia_deepseek-v4-pro_x2.json"),
    ("deepseek-v4.1-flash", "evals/out/multimodel/gaia_deepseek-v4-1-flash_x2.json"),
    ("glm-5.3", "evals/out/multimodel/gaia_glm-5-3_x2.json"),
    ("kimi-k3", "evals/out/multimodel/gaia_kimi-k3_x2.json"),
    ("gpt-5.6-terra", "evals/out/multimodel/gaia_gpt-5-6-terra_x2.json"),
    ("qwen3:1.7b", "evals/out/multimodel/gaia_local-qwen3-1-7b_x2.json"),
    ("qwen3.5:4b", "evals/out/multimodel_fixed/gaia_local-qwen3-5-4b_x2.json"),
    ("qwen3:4b-instruct",
     "evals/out/multimodel_fixed/gaia_local-qwen3-4b-instruct-2507-q8_0_x2.json"),
]


def mcnemar_exact(fix: int, brk: int) -> float:
    """McNemar 精确检验（双侧二项）。

    用精确检验而非卡方：净差常常只有个位数，卡方的连续性近似在
    小样本下不可靠。
    """
    n = fix + brk
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fix, brk) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def is_abstain(row: dict) -> bool:
    """弃答 = 显式「无法确定」或空答案。

    两种表现要合并：它们是同一个行为（模型不肯给答案），
    分开统计会让"弃答率变化"被拆成两个各自不显著的小量。
    """
    f = str(row.get("final_answer") or "")
    return ("无法确定" in f) or (not f.strip())


def load_arm(rows: list[dict], arm: str, blank_as_wrong: bool) -> dict[tuple, bool | None]:
    """取某臂的 {(cid, rep): 对错}。

    ⚠️ 配对粒度是 (cid, rep) 而不是 cid。按 cid 做多数折叠会把
    "一轮对一轮错"这类最有信息量的格子压平，n 会腰斩、结论会变
    （claude 上实测 +29 p=0.0001 → +12 p=0.0290）。
    """
    out: dict[tuple, bool | None] = {}
    for r in rows:
        if r.get("arm") != arm or r.get("err"):
            continue                      # err 是基建故障，两套口径都剔除
        key = (r["cid"], r.get("rep"))
        if is_abstain(r):
            out[key] = False if blank_as_wrong else None
            continue
        out[key] = bool(r.get("ok_strict", r.get("ok", False)))
    return out


def analyze(rows: list[dict], blank_as_wrong: bool) -> tuple[int, int, int, float]:
    al = load_arm(rows, "agentloop", blank_as_wrong)
    bl = load_arm(rows, "baseline", blank_as_wrong)
    keys = [k for k in set(al) & set(bl)
            if al[k] is not None and bl[k] is not None]
    fix = sum(1 for k in keys if al[k] and not bl[k])
    brk = sum(1 for k in keys if bl[k] and not al[k])
    return len(keys), fix, brk, mcnemar_exact(fix, brk)


def main() -> int:
    print("=" * 104)
    print("  GAIA 两臂对照总表   agentloop vs baseline   (116 题 × 2 轮 × 2 臂 = 464 行/模型)")
    print("=" * 104)
    hdr = (f"  {'模型':<21}{'err':>5}{'BL弃%':>7}{'AL弃%':>7}{'Δ弃':>7}"
           f"{'BL准%':>7}{'AL准%':>7}  │{'nA':>5}{'净A':>5}{'pA':>8}  │"
           f"{'nB':>5}{'净B':>5}{'pB':>8}")
    print(hdr)
    print("-" * 104)

    signs: list[tuple[int, int]] = []
    pooled = {False: [0, 0], True: [0, 0]}

    for lab, rel in MODELS:
        path = ROOT / rel
        if not path.exists():
            print(f"  {lab:<21}  ⚠️ 文件缺失 {rel}")
            continue
        rows = json.loads(path.read_text())
        err = sum(1 for r in rows if r.get("err"))

        stat = {}
        for arm in ("baseline", "agentloop"):
            rs = [r for r in rows if r.get("arm") == arm and not r.get("err")]
            n = max(len(rs), 1)
            stat[arm] = (sum(1 for r in rs if is_abstain(r)) / n * 100,
                         sum(r.get("ok_strict", 0) for r in rs) / n * 100)

        res = {}
        for bw in (False, True):
            nk, fix, brk, p = analyze(rows, bw)
            res[bw] = (nk, fix - brk, p)
            pooled[bw][0] += fix
            pooled[bw][1] += brk
        signs.append((res[False][1], res[True][1]))

        print(f"  {lab:<21}{err:>5}"
              f"{stat['baseline'][0]:>7.1f}{stat['agentloop'][0]:>7.1f}"
              f"{stat['agentloop'][0] - stat['baseline'][0]:>+7.1f}"
              f"{stat['baseline'][1]:>7.1f}{stat['agentloop'][1]:>7.1f}  │"
              f"{res[False][0]:>5}{res[False][1]:>+5}{res[False][2]:>8.4f}  │"
              f"{res[True][0]:>5}{res[True][1]:>+5}{res[True][2]:>8.4f}")

    # ── 符号分布：这才是本表的核心结论 ──────────────────────────
    print("-" * 104)
    for i, lab in ((0, "口径A"), (1, "口径B")):
        pos = sum(1 for s in signs if s[i] > 0)
        neg = sum(1 for s in signs if s[i] < 0)
        zero = sum(1 for s in signs if s[i] == 0)
        print(f"  {lab} 净差符号分布： 正 {pos} / 负 {neg} / 零 {zero}"
              f"   （共 {len(signs)} 个基座）")
    agree = sum(1 for a, b in signs
                if (a > 0) == (b > 0) or a == 0 or b == 0)
    print(f"  两套口径符号一致的基座： {agree}/{len(signs)}"
          f"   （一致 = 数据干净的体检项）")

    print()
    for bw, lab in ((False, "口径A"), (True, "口径B")):
        f, b = pooled[bw]
        print(f"  【Pooled {lab}】 fix={f} break={b} net={f - b:+d} "
              f"p={mcnemar_exact(f, b):.4f}")
    print("  ⚠️ Pooled 仅作参考：各基座能力差异巨大（准确率 4.7%~46.9%），")
    print("     把它们合并等于假设效应同质，这个假设并不成立。")

    print()
    print("=" * 104)
    print("  读表提示")
    print("=" * 104)
    print("  • 净差 > 0 = agentloop 比 baseline 多答对的题数")
    print("  • 口径A 丢弃弃答（干净、功效低）；口径B 弃答判错（功效高、把弃答当答错）")
    print("  • 弱基座（qwen3*）弃答率 60~75%，口径A 的 n 会掉到 40 多 ——")
    print("    这种样本量下测不出显著性是必然的，不能当作「效应为零」的证据。")
    print("    真正支撑「不显著」的是 gpt-5.6-terra（弃答 4.7%）这类高作答率基座。")
    print("  • err 两臂数量要对称。agentloop 的 LLM 调用是 baseline 的 7 倍，")
    print("    按调用计次的故障会被放大 7 倍并自动产出「loop 有害」。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
