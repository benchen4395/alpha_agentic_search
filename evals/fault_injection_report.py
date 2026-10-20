#!/usr/bin/env python3
"""故障注入实验分析：实测臂间差 vs 公式预测值。

════════════════════════════════════════════════════════════════════════
本脚本回答一个问题：**一个有缺陷的 harness 会不会自动产出
「agent 无用」的结论？**

推导：设每次 LLM 调用有概率 p 触发缺陷（返回空答→被判答错），
两臂每题调用数分别为 k_bl 与 k_al，则整题至少中招一次的概率为
    P_arm = 1 - (1 - p) ^ k_arm
中招的题几乎必然答错，所以准确率的期望损失就是 P_arm，臂间的
**准确率**差（agentloop 减 baseline）为
    Δ = P_bl - P_al = (1-p)^k_al - (1-p)^k_bl     （负值=agentloop 更差）

k_al=7.26、k_bl=1 时：p=1% → Δ=-5.9pp；p=2% → Δ=-11.4pp；
p=5% → Δ=-25.9pp。

关键性质：k_al > k_bl ⟹ (1-p)^k_al < (1-p)^k_bl ⟹ Δ 恒为负。
**偏差方向与模型能力无关、与题目难度无关、与 p 的大小无关** ——
只要调用多的那一臂多，它就恒定显得更差。这就是"受污染的 harness
自动产出 agent 无用"的机制。

⚠️⚠️ 【公式是上界，不是点估计 —— 预先声明，避免事后找补】
公式假设"一次中招 ⟹ 整题失败"。但 agentloop 有 7 次调用，若中招的
是靠前的某一跳，后续跳可能补偿回来（重新检索、换个子问题）。因此
    0  ≤  |实测偏差|  ≤  |预测偏差|
三种结果的解读**必须在看到数据前定好**，否则就是在给结论找借口：

  ① 实测 ≈ 预测（残差小）
     ⟹ 机制成立，且多跳结构对单点故障**无**冗余。

  ② 0 < 实测 < 预测（残差为正，即实测偏差小于预测）
     ⟹ 机制成立，但被多跳冗余部分抵消。此时应报告**衰减系数**
        η = 实测/预测，它本身是有价值的量：它度量了 agent 架构
        对单点故障的容错能力。注意 η < 1 **不削弱**主张 ——
        主张是"方向恒定为负且量级可观"，不是"精确等于上界"。

  ③ 实测 ≈ 0 或符号为正
     ⟹ 机制被证伪。本工作的核心主张不成立，必须如实报告。

判定阈值预先定死：|残差| < 2pp 记为 ①；η ∈ [0.3, 1] 记为 ②；
η < 0.3 记为 ③。

本脚本把设定的 p 代入公式算预测值，与实测的准确率差对比。
若两者在三个 p 档上都吻合，则机制被因果地确立 —— 而不是靠
"我们项目踩过 5 个坑"这种轶事。
════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import json
import time
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "evals/out/fault_injection"

# 多久没写过就不算"在跑"。
# GAIA 单题最慢约 2 分钟（claude 的 P90 接近 100s，最差 116s），
# 取 15 分钟 ≈ 7 倍最慢单题，足以容忍 429 退避与长尾，又不会把
# 已死的任务挂成"运行中"让人空等。
STALE_MIN = 15.0

# 不纳入报告的跑次。
# 【为什么要显式列出而不是删文件】删了就没人知道曾经跑过、为什么不用，
# 下一个人会重跑一遍。列在这里并写明理由，是可审计的"决定"而非"遗漏"。
#
# qwen3:4b-instruct —— 零注入准确率仅 8.6%，地板效应太强：注入前后
# 都几乎全错，翻转空间被压没了，η 的分母接近 0，读数没有意义。
# 已决定不进附录，跑到 130/232 时主动终止。
EXCLUDED = (
    "qwen3-4b-instruct",
)

# 未注入的基线：同模型、同题集、同代码，FAULT_P=0。
# 【为什么必须有它】注入实验测的是"注入**额外**造成多少偏差"。
# 模型自己本来就有真实效应（gpt-5.6-terra 实测 net=-5），必须扣掉，
# 否则会把模型的真实表现算进注入效应里。
BASELINE_REF = ROOT / "evals/out/multimodel/gaia_gpt-5-6-terra_x2.json"


def mcnemar_exact(fix: int, brk: int) -> float:
    n = fix + brk
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(fix, brk) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def is_abstain(row: dict) -> bool:
    """与 final_report.py 完全一致的口径。

    ⚠️ 两个脚本的口径必须逐字一致，否则注入实验与主表的数字不可比，
    而本实验的全部意义就在于"注入出来的偏差能否解释主表里的现象"。
    """
    if row.get("ok_strict", row.get("ok", False)):
        return False
    f = str(row.get("final_answer") or "")
    if "无法确定" in f:
        return True
    if f.strip():
        return False
    full = str(row.get("answer") or "")
    if not full.strip():
        return True
    tail = full[-200:]
    return any(w in tail for w in
               ("无法确定", "无法回答", "不确定", "无法得出",
                "未能确定", "无法从证据"))


def arm_stats(rows: list[dict], arm: str) -> dict:
    rs = [r for r in rows if r.get("arm") == arm and not r.get("err")]
    n = len(rs)
    if n == 0:
        return {"n": 0, "acc": 0.0, "blank": 0.0, "calls": 0.0}
    blank = sum(1 for r in rs if not str(r.get("answer") or "").strip())
    return {
        "n": n,
        "acc": sum(1 for r in rs if r.get("ok_strict")) / n * 100,
        "blank": blank / n * 100,
        "abst": sum(1 for r in rs if is_abstain(r)) / n * 100,
        "calls": sum((r.get("llm") or 0) for r in rs) / n,
    }


def paired(rows: list[dict]) -> tuple[int, int, int]:
    """配对 McNemar。弃答判错（口径B），保留全部配对以最大化功效。"""
    def ok(r: dict) -> bool:
        return False if is_abstain(r) else bool(
            r.get("ok_strict", r.get("ok", False)))

    idx: dict[tuple, dict] = {}
    for r in rows:
        if r.get("err"):
            continue
        idx.setdefault((r["cid"], r.get("rep")), {})[r["arm"]] = r
    ps = [v for v in idx.values() if "baseline" in v and "agentloop" in v]
    fix = sum(1 for v in ps if not ok(v["baseline"]) and ok(v["agentloop"]))
    brk = sum(1 for v in ps if ok(v["baseline"]) and not ok(v["agentloop"]))
    return len(ps), fix, brk


def predict(p: float, k_bl: float, k_al: float) -> float:
    """公式预测的臂间准确率差（百分点，负值=agentloop 更差）。

    返回的是 **agentloop 准确率 − baseline 准确率**，与实测侧的
    `a["acc"] - b["acc"]` 方向一致。因为注入只会让准确率下降，
    存活率 (1-p)^k 就是准确率的相对保留比例，故
        Δ = (1-p)^k_al − (1-p)^k_bl
    k_al > k_bl 时该值恒为负 —— 这正是本工作要证明的方向性。
    """
    surv_bl = (1 - p) ** k_bl
    surv_al = (1 - p) ** k_al
    return (surv_al - surv_bl) * 100


def main() -> int:
    print("=" * 100)
    print("  故障注入实验   注入概率 p 是自变量，臂间差是因变量")
    print("  模型 gpt-5.6-terra   116 题 × 2 臂 × 1 轮   mode=empty")
    print("=" * 100)

    # ── 零注入参照 ──────────────────────────────────────────────
    ref_dd = None
    if BASELINE_REF.exists():
        ref = json.loads(BASELINE_REF.read_text())
        rb, ra = arm_stats(ref, "baseline"), arm_stats(ref, "agentloop")
        n, fix, brk = paired(ref)
        ref_dd = ra["acc"] - rb["acc"]
        print(f"\n  【零注入参照】FAULT_P=0，模型的真实表现")
        print(f"    baseline  acc={rb['acc']:5.1f}%  空答={rb['blank']:4.1f}%"
              f"  k={rb['calls']:.2f} 次/题")
        print(f"    agentloop acc={ra['acc']:5.1f}%  空答={ra['blank']:4.1f}%"
              f"  k={ra['calls']:.2f} 次/题")
        print(f"    臂间差 Δ={ref_dd:+.2f}pp   配对 net={fix - brk:+d} "
              f"p={mcnemar_exact(fix, brk):.4f}")
    else:
        print(f"\n  ⚠️ 缺零注入参照 {BASELINE_REF}")

    # ── 各注入档 ────────────────────────────────────────────────
    print()
    print("-" * 100)
    print(f"  {'p设定':>7}{'p实测':>8} │{'k_bl':>6}{'k_al':>6} │"
          f"{'BL空%':>7}{'AL空%':>7} │{'BL准%':>7}{'AL准%':>7}"
          f"{'实测Δ':>8}{'预测Δ':>8}{'残差':>7}{'η':>7}")
    print("-" * 100)

    rowsout = []
    for f in sorted(OUTDIR.glob("gaia_fault_p*.json")):
        if f.name.endswith((".faultstats.json", ".noop.json")):
            continue
        if any(s in f.name for s in EXCLUDED):
            continue
        rows = json.loads(f.read_text())
        fs_path = f.with_suffix(".faultstats.json")

        # ⚠️ faultstats 只在跑完时落盘。它缺失 = 这一档还在跑。
        # 必须**显式跳过**而不是用默认值兜底：没有它就取不到 fault_p
        # 与按臂调用数，`fs.get("fault_p", 0.0)` 会得到 p=0，于是预测Δ
        # 恒为 0、残差等于实测值、η 恒为 0 —— 表格看起来正常，数字全是
        # 垃圾，还会把半成品误判为「机制被证伪」。
        if not fs_path.exists():
            # ⚠️⚠️ 【sidecar 缺失 ≠ 还在跑】
            # 踩过的坑：claude-opus-5 被 429 熔断中止，197 行里只有 48 行
            # 有效、149 行是故障行，进程早已死亡 —— 报告却显示「⏳ 运行中」，
            # 读表的人会一直等一个永远不会完成的任务。
            #
            # sidecar 只在**跑完**时落盘，所以缺失有三种成因，必须用证据
            # 区分，不能默认最乐观的那个：
            #   1. 真的在跑      → 文件在近期还被写过
            #   2. 熔断/中止     → 故障行占比高，且文件已久未更新
            #   3. 跑崩          → 文件久未更新但故障行不多
            nok = sum(1 for r in rows if not r.get("err"))
            nerr = len(rows) - nok
            age_min = (time.time() - f.stat().st_mtime) / 60
            err_rate = nerr / len(rows) if rows else 0.0

            if age_min < STALE_MIN:
                print(f"  {f.name}: ⏳ 运行中（{nok}/232 行有效，"
                      f"{age_min:.0f} 分钟前仍在写），跳过")
            elif err_rate > 0.3:
                print(f"  {f.name}: 🛑 已中止（仅 {nok}/232 行有效，"
                      f"{nerr} 行故障 = {err_rate:.0%}，"
                      f"停写 {age_min:.0f} 分钟）—— 需补跑，勿等")
            else:
                print(f"  {f.name}: ⚠️ 疑似跑崩（{nok}/232 行有效，"
                      f"停写 {age_min:.0f} 分钟，无 faultstats）—— 需确认，勿等")
            continue
        fs = json.loads(fs_path.read_text())

        b, a = arm_stats(rows, "baseline"), arm_stats(rows, "agentloop")
        if b["n"] == 0 or a["n"] == 0:
            print(f"  {f.name}: 两臂数据不全，跳过")
            continue

        p_set = fs.get("fault_p", 0.0)
        # ⚠️ 用**实测** p 代入公式，不用设定值。有限样本下两者有偏差，
        # 用设定值会把采样误差记到"公式不准"头上。
        by_arm = fs.get("by_arm", {})
        p_obs = fs.get("observed_p", p_set)

        # k 用实测的每题 LLM 调用数。不同题收敛跳数不同，用实测均值
        # 比写死 7 更贴合 —— 公式对 k 是指数敏感的。
        #
        # ⚠️⚠️ 【k 必须取自逐行 `llm`，不能取 faultstats 的 by_arm.calls】
        #
        # 曾经写成 `by_arm["agentloop"]["calls"] / a["n"]`，这在**断点
        # 续跑**下是错的，而本实验恰好全程依赖续跑（机器重启过一次）：
        #   * `by_arm.calls` 是**本进程**的计数器，只含本次跑的调用；
        #   * `a["n"]` 数的是**文件里全部**行，含 resume 恢复的旧行。
        # 两者分母口径不一致，k 被系统性低估。实测 p=0.01 档重启前已有
        # 77 行，若本进程只算了 60%，k_al 会从 7.0 掉到 ~4.2。
        # 而公式对 k 是**指数**敏感的 → 预测Δ 大幅缩小 → 残差凭空变大
        # → 很可能把成立的机制误判成「③ 机制被证伪」。
        #
        # 逐行 `llm` 没有这个问题：它随行一起落盘，resume 恢复行时
        # 把它一起恢复，口径永远与 `n` 对齐。
        #
        # 另一个担心是「`llm` 会不会漏掉被注入掉的调用」—— 不会。
        # 注入在 `chat()` **入口**就 return，调用方（agent_loop）仍照常
        # +1 计数，所以 `llm` 包含被注入的那些，正是公式要的「暴露在
        # 故障风险下的调用次数」。实测注入档 6.94 vs 零注入 7.26，
        # 这 0.3 的下降是注入后**提前收敛**造成的真实暴露减少
        # （空答没有新证据可追），不是测量误差，本就该体现在 k 里。
        k_bl, k_al = b["calls"], a["calls"]

        # faultstats 的 by_arm 仍然有用 —— 但只作为**交叉校验**，
        # 不参与计算。两者差异过大说明有未预料的计数路径，值得警觉。
        if by_arm:
            for nm, k_use, st_ in (("baseline", k_bl, b),
                                   ("agentloop", k_al, a)):
                c = by_arm.get(nm, {}).get("calls", 0)
                if c and st_["n"]:
                    k_fs = c / st_["n"]
                    # 续跑档下 k_fs < k_use 属预期（本进程只跑了一部分），
                    # 只在 k_fs **高于** k_use 时告警 —— 那才是真异常。
                    if k_fs > k_use * 1.15:
                        print(f"    ⚠️ {f.name} {nm}: faultstats 口径 "
                              f"k={k_fs:.2f} 高于逐行口径 {k_use:.2f}，"
                              f"存在未计入 llm 字段的调用路径")

        d_obs = a["acc"] - b["acc"]
        d_pred = predict(p_obs, k_bl, k_al)
        # 扣掉模型真实效应：注入只负责解释**增量**
        d_obs_adj = d_obs - (ref_dd if ref_dd is not None else 0.0)
        resid = d_obs_adj - d_pred

        print(f"  {p_set:>7.3f}{p_obs:>8.4f} │{k_bl:>6.2f}{k_al:>6.2f} │"
              f"{b['blank']:>7.1f}{a['blank']:>7.1f} │"
              f"{b['acc']:>7.1f}{a['acc']:>7.1f}"
              f"{d_obs_adj:>+8.2f}{d_pred:>+8.2f}{resid:>+7.2f}"
              f"{(d_obs_adj / d_pred if d_pred else 0):>7.2f}")
        rowsout.append((p_set, p_obs, k_bl, k_al, d_obs_adj, d_pred,
                        b, a, rows))

    if not rowsout:
        print("\n  （还没有注入产出。先跑 bash evals/run_fault_injection.sh）")
        return 0

    # ── 结论 ────────────────────────────────────────────────────
    print("-" * 100)
    print("\n  【逐档配对检验】注入是否把「不显著」推成「显著有害」")
    print(f"    {'p':>7}{'n':>6}{'fix':>6}{'brk':>6}{'net':>6}{'p值':>9}"
          f"   判定")
    for p_set, _, _, _, _, _, _, _, rows in rowsout:
        n, fix, brk = paired(rows)
        pv = mcnemar_exact(fix, brk)
        if pv < 0.05 and brk > fix:
            v = "❌ 读出「agentloop 显著更差」（纯属注入造成）"
        elif brk > fix:
            v = "⚠️ 方向已转负，尚未显著"
        else:
            v = "— 未转负"
        print(f"    {p_set:>7.3f}{n:>6}{fix:>6}{brk:>6}{fix - brk:>+6}"
              f"{pv:>9.4f}   {v}")

    print()
    print("=" * 100)
    print("  判定（阈值在看到数据前已写死，见本文件 docstring）")
    print("=" * 100)
    etas = [d_obs / d_pred for _, _, _, _, d_obs, d_pred, _, _, _ in rowsout
            if d_pred]
    resids = [abs(d_obs - d_pred)
              for _, _, _, _, d_obs, d_pred, _, _, _ in rowsout]
    if etas:
        eta = sum(etas) / len(etas)
        mres = sum(resids) / len(resids)
        print(f"  平均衰减系数 η = {eta:.2f}   平均 |残差| = {mres:.2f}pp")
        if mres < 2.0:
            print("  → ① 机制成立，且多跳结构对单点故障无冗余")
            print("     臂间差可被「调用次数 × 每次失败率」完全解释。")
        elif 0.3 <= eta <= 1.0:
            print("  → ② 机制成立，但被多跳冗余部分抵消")
            print(f"     η={eta:.2f} 本身是有价值的量：它度量了 agent 架构")
            print("     对单点故障的容错能力。主张是「方向恒定为负且量级")
            print("     可观」，不是「精确等于上界」，故 η<1 不削弱结论。")
        elif eta > 1.0:
            print("  → 实测偏差**超出**上界，说明存在公式未覆盖的放大路径")
            print("     （例如注入的空答污染了后续跳的输入）。需进一步排查。")
        else:
            print(f"  → ③ η={eta:.2f} < 0.3，机制被证伪。")
            print("     核心主张不成立，必须如实报告。")

    print()
    print("=" * 100)
    print("  读表提示")
    print("=" * 100)
    print("  • 「实测Δ」已扣除零注入参照的真实效应，只保留注入造成的增量")
    print("  • 「预测Δ」= [(1-p)^k_al − (1-p)^k_bl] × 100，用**实测** p 与 k")
    print("  • 「η」= 实测/预测 = 衰减系数。公式假设「一次中招⟹整题失败」，")
    print("    但 agentloop 有 7 次调用，靠前的跳中招后可能被后续跳补偿，")
    print("    故公式是**上界**而非点估计，η ≤ 1 属预期之内。")
    print("  • 核心推论：k_al > k_bl ⟹ 预测Δ 恒为负。偏差方向与模型能力、")
    print("    题目难度、p 的大小**都无关** —— 调用多的臂恒定显得更差。")
    print("    所以任何未做两臂空答率对称性检查的 agent 评测，其「agent")
    print("    无用」结论都无法与「harness 有缺陷」区分开。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
