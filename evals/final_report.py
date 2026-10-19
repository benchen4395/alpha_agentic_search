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
from math import comb, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 远端模型在 multimodel/，修复后重跑的在 multimodel_fixed/
#
# ⚠️ 条目第二位是**路径列表**，不是单个路径：`claude-opus-5` 的修复版
#    两臂分在两个文件里（只重跑了 agentloop 臂，随后补了同周 baseline）。
#    必须合并后再配对，否则该模型整个跑次会因"找不到对应臂"而静默消失。
MODELS: list[tuple[str, list[str]]] = [
    ("deepseek-v4-pro", ["evals/out/multimodel/gaia_deepseek-v4-pro_x2.json"]),
    ("deepseek-v4.1-flash", ["evals/out/multimodel/gaia_deepseek-v4-1-flash_x2.json"]),
    ("glm-5.3", ["evals/out/multimodel/gaia_glm-5-3_x2.json"]),
    ("kimi-k3", ["evals/out/multimodel/gaia_kimi-k3_x2.json"]),
    ("gpt-5.6-terra", ["evals/out/multimodel/gaia_gpt-5-6-terra_x2.json"]),
    # ⚠️ 必须用 multimodel_fixed/ 的两个单臂文件。
    # multimodel/gaia_claude-opus-5_x2.json 的 agentloop 臂有
    # `<reasoning_trace>` 标签 bug，22.8% 空答（commit 9214b01 已修）。
    # 用旧文件会得到 −4.3pp，用修复版是 +1.7pp —— 符号都是反的。
    ("claude-opus-5", ["evals/out/multimodel_fixed/gaia_claude-opus-5_x2.json",
                       "evals/out/multimodel_fixed/gaia_claude-opus-5_baseline_x2.json"]),
    ("qwen3:1.7b", ["evals/out/multimodel/gaia_local-qwen3-1-7b_x2.json"]),
    ("qwen3.5:4b", ["evals/out/multimodel_fixed/gaia_local-qwen3-5-4b_x2.json"]),
    ("qwen3:4b-instruct",
     ["evals/out/multimodel_fixed/gaia_local-qwen3-4b-instruct-2507-q8_0_x2.json"]),
    # 运行中的模型：未跑满时自动按实际行数统计，表里会显示偏小的 n。
    ("qwen3.8-flash", ["evals/out/multimodel/gaia_qwen3-8-flash_x2.json"]),
    ("qwen3:4b", ["evals/out/multimodel_fixed/gaia_local-qwen3-4b_x2.json"]),
]

# 附录阈值：任一臂的**作答率**低于此值则降为附录，不计入主表统计。
#
# 【为什么要有这个门槛】本工作的主结论是跨模型的**符号分布**
# （正几个负几个）。一个几乎不作答的模型在这个统计里与健康模型
# **权重相同**，但它提供的信息量几乎为零：作答率 7% 时，双臂都答
# 的题只剩十几道，那个「净差」几乎全由噪声决定。让它跟 gpt-5.6-terra
# （作答率 98%）各投一票，是用噪声稀释信号。
#
# 【为什么用阈值而不是逐个指定】判据必须是**机械且与结果无关**的。
# 若按模型名逐个标注「这个入附录」，就无法自证不是「剔除了结论不利的
# 那几个」—— 而本工作整篇都在讲测量偏差，自己先开个口子是自相矛盾的。
# 阈值对所有模型一视同仁，且表里会把附录模型**照常全量打印**，
# 只是不计入汇总—— 读者能自己验证掉进去的那几个是什么。
#
# 阈值取 15%：实测各模型「最低臂作答率」排序后存在一条很宽的空白带 ——
# qwen3:4b 是 6.9%，次低的 qwen3:4b-instruct 是 29.7%，中间 22.8pp 没有
# 任何模型。阈值落在带内，**在 10%~29% 之间任意取值入选集合完全不变**，
# 因此不存在"卡线微调就能改变结论"的风险。这个敏感性必须自查并写明，
# 否则门槛本身就成了新的研究者自由度。
APPENDIX_ANSWER_RATE = 15.0


def load_rows(rels: list[str]) -> list[dict] | None:
    """读并合并多个产出文件。全部缺失返回 None。"""
    rows: list[dict] = []
    found = False
    for rel in rels:
        p = ROOT / rel
        if p.exists():
            rows += json.loads(p.read_text())
            found = True
    return rows if found else None


def mcnemar_ci(fix: int, brk: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """配对差值的 Wald 置信区间（百分点）。

    【为何必需】McNemar 的 p 值只能回答"是否检出差异"，回答不了
    "能排除多大的差异"。而本工作的结论是零结果，零结果**必须配 CI**
    才有意义："p=0.6 不显著"配上 [−12pp, +8pp] 是什么都没说，
    配上 [−2pp, +1pp] 才是"效应小到不值得付 3.4x 成本"。

    方差用配对差值的经典形式：设 d=(fix−brk)/n，则
        Var(d) = [(fix+brk) − (fix−brk)²/n] / n²
    这比把两臂当独立样本算更紧，因为它利用了配对结构
    （同一道题的两臂强相关，当独立会把 CI 算宽好几倍）。
    """
    if n == 0:
        return (0.0, 0.0)
    d = (fix - brk) / n
    var = ((fix + brk) - (fix - brk) ** 2 / n) / n ** 2
    se = sqrt(var) if var > 0 else 0.0
    return ((d - z * se) * 100, (d + z * se) * 100)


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
    """弃答 = 显式「无法确定」或**模型什么都没输出**。

    两种表现要合并：它们是同一个行为（模型不肯给答案），
    分开统计会让"弃答率变化"被拆成两个各自不显著的小量。

    ⚠️⚠️ 这里**不能**只看 `final_answer` 是否为空 —— 这是本仓库第 6 个
    同构缺陷，而且是唯一一个长在**分析代码**里的（前 5 个都在采集侧）。

    `final_answer` 是 `extract_final_answer()` 从全文里抽 `Answer:` 行的
    结果。抽取**失败**（模型没按格式写、把答案写在 Markdown 标题里、
    或正文被 2000 字截断决掉了尾巴）时它是空串，但 `answer` 全文里
    其实有答案，`ok_strict` 也判了对。实测受影响行数：

        glm-5.3             149 行（BL 79 / AL 70）   ← 最严重
        deepseek-v4.1-flash  18 行（BL 11 / AL  7）
        kimi-k3              15 行（BL 11 / AL  4）
        claude-opus-5        12 行（BL  5 / AL  7）

    把这些行强制判错会有两重危害：
      ① 它们**本来答对了**，判错纯属冤枉；
      ② 两臂受影响数**不对称**（kimi-k3 是 11:4），于是凭空制造信号 ——
         kimi-k3 修复前读出 net=+15 p=0.0201「显著」，修复后是
         net=+8 p=0.2430「不显著」。这正是本工作反复警告的那类假信号，
         只不过这次出现在我们自己的报表脚本里。

    正确判据：`ok_strict=True` 的行**一定不是弃答**（答对了怎么会是
    弃答），所以先用它短路；剩下的才看抽取结果与全文。
    """
    # 答对了就一定不是弃答 —— 这条短路同时修掉了"抽取失败但答对"的冤案
    if row.get("ok_strict", row.get("ok", False)):
        return False
    f = str(row.get("final_answer") or "")
    if "无法确定" in f:
        return True
    if f.strip():
        return False
    # `final_answer` 空：可能是真的没输出，也可能只是抽取失败。
    # 用全文兜底 —— 全文也空才算真弃答。
    full = str(row.get("answer") or "")
    if not full.strip():
        return True
    # 全文非空但抽不出答案：看尾部有没有明确的拒答措辞。
    # 口径与 `run_multihop_eval.py:_is_abstain()` 保持一致，否则
    # 采集侧与分析侧会对同一行给出不同判定。
    tail = full[-200:]
    return any(w in tail for w in
               ("无法确定", "无法回答", "不确定", "无法得出",
                "未能确定", "无法从证据"))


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


def blank_asymmetry(rows: list[dict]) -> tuple[int, int, int, int, float]:
    """每臂空答数 + 单侧打击检验。

    【为何这是必报项】agentloop 每题约 7 次 LLM 调用，baseline 只有 1 次。
    若每次调用有概率 p 触发某缺陷，则整题中招率为
        baseline : p          agentloop: 1−(1−p)^7
    即 p=1% 时两臂分别是 1.0% vs 6.8%（放大 6.8 倍）。而缺陷导致的空答
    几乎必然被判为"答错"，所以偏差方向**恒定指向"调用多的臂更差"**。

    换言之：一个受污染的 harness 会**自动**产出"agent 无用"这个结论，
    不需要任何真实效应。所以每臂空答率必须与准确率**并列报告**，
    否则读者无法判别"loop 真的更差"和"harness 在打击 loop 臂"。

    返回 (BL空, BL总, AL空, AL总, 反推的 per-call p 比值)。
    比值接近 1 说明两臂每次调用的失败率一致（差异纯由调用次数解释）；
    显著大于 1 说明 agentloop 还有**路径专属**的额外缺陷
    （如 `<reasoning_trace>` 标签那次：只有 agentloop 拼轨迹）。
    """
    bl = [r for r in rows if r.get("arm") == "baseline" and not r.get("err")]
    al = [r for r in rows if r.get("arm") == "agentloop" and not r.get("err")]
    bb = sum(1 for r in bl if not str(r.get("answer") or "").strip())
    ab = sum(1 for r in al if not str(r.get("answer") or "").strip())

    # 反推 per-call p：baseline 直接就是 p；agentloop 解 1−(1−p)^k
    # k 用实测的 llm 调用中位数，而不是写死 7（不同模型在不同跳数上
    # 收敛，实测范围 4~9）。
    ratio = float("nan")
    if bl and al and bb and ab:
        calls = sorted((r.get("llm") or 0) for r in al)
        k = calls[len(calls) // 2] or 7
        p_bl = bb / len(bl)
        p_al_total = ab / len(al)
        if 0 < p_al_total < 1 and p_bl > 0:
            p_al = 1 - (1 - p_al_total) ** (1 / k)
            ratio = p_al / p_bl
    return bb, len(bl), ab, len(al), ratio


def main() -> int:
    print("=" * 112)
    print("  GAIA 两臂对照总表   agentloop vs baseline   (116 题 × 2 轮 × 2 臂 = 464 行/模型)")
    print("=" * 112)
    hdr = (f"  {'模型':<21}{'err':>5}{'BL弃%':>7}{'AL弃%':>7}{'Δ弃':>7}"
           f"{'BL准%':>7}{'AL准%':>7}  │{'nA':>5}{'净A':>5}{'pA':>8}"
           f"{'95%CI(pp)':>17}")
    print(hdr)
    print("-" * 112)

    signs: list[tuple[int, int]] = []
    pooled = {False: [0, 0], True: [0, 0]}
    pooled_n = {False: 0, True: 0}
    asym: list[tuple] = []
    main_lines: list[str] = []
    appendix_lines: list[str] = []

    for lab, rels in MODELS:
        rows = load_rows(rels)
        if rows is None:
            print(f"  {lab:<21}  ⚠️ 文件缺失 {rels[0]}")
            continue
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
            res[bw] = (nk, fix - brk, p, fix, brk)
        asym.append((lab,) + blank_asymmetry(rows))

        # ── 附录判定：门槛机械、与结果无关，先判再算 ──────────────
        # 用「作答率」而非「准确率」做判据：准确率低可能是题难（真实信号），
        # 但作答率低意味着**根本没进入对比**，配对格子是空的。
        ans_rate = min(100 - stat["baseline"][0], 100 - stat["agentloop"][0])
        is_appendix = ans_rate < APPENDIX_ANSWER_RATE
        if not is_appendix:
            signs.append((res[False][1], res[True][1]))
            for bw in (False, True):
                pooled[bw][0] += res[bw][3]
                pooled[bw][1] += res[bw][4]
                pooled_n[bw] += res[bw][0]

        # CI 用口径B（弃答判错）—— 它保留全部配对，功效最高。
        nk, net, p, fix, brk = res[True]
        lo, hi = mcnemar_ci(fix, brk, nk)
        mark = " ‡" if is_appendix else "  "
        line = (f"  {lab:<19}{mark}{err:>5}"
                f"{stat['baseline'][0]:>7.1f}{stat['agentloop'][0]:>7.1f}"
                f"{stat['agentloop'][0] - stat['baseline'][0]:>+7.1f}"
                f"{stat['baseline'][1]:>7.1f}{stat['agentloop'][1]:>7.1f}  │"
                f"{nk:>5}{net:>+5}{p:>8.4f}"
                f"   [{lo:>+6.1f},{hi:>+6.1f}]")
        (appendix_lines if is_appendix else main_lines).append(line)

    for ln in main_lines:
        print(ln)
    if appendix_lines:
        print()
        print(f"  ‡ 附录（作答率 < {APPENDIX_ANSWER_RATE:.0f}%，"
              f"不计入下方符号分布与 Pooled）")
        for ln in appendix_lines:
            print(ln)

    # ── 符号分布：这才是本表的核心结论 ──────────────────────────
    print("-" * 112)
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
        n = pooled_n[bw]
        lo, hi = mcnemar_ci(f, b, n)
        print(f"  【Pooled {lab}】 n={n} fix={f} break={b} net={f - b:+d} "
              f"p={mcnemar_exact(f, b):.4f}  "
              f"效应={(f - b) / max(n, 1) * 100:+.2f}pp "
              f"95%CI [{lo:+.2f},{hi:+.2f}]")
    print("  ⚠️ Pooled 仅作参考：各基座能力差异巨大（准确率 4.7%~52.2%），")
    print("     把它们合并等于假设效应同质，这个假设并不成立。")

    # ══════════════════════════════════════════════════════════════
    # 调用次数不对称体检：本仓库最大的系统性风险来源
    # ══════════════════════════════════════════════════════════════
    print()
    print("=" * 112)
    print("  每臂空答不对称体检   （空答 = answer 字段为空，纯基建故障，"
          "不含模型主动说「无法确定」）")
    print("=" * 112)
    print(f"  {'模型':<21}{'BL空/总':>14}{'AL空/总':>14}"
          f"{'BL率%':>8}{'AL率%':>8}{'per-call p 比':>15}  判定")
    print("-" * 112)
    for lab, bb, bn, ab, an, ratio in asym:
        rb = bb / max(bn, 1) * 100
        ra = ab / max(an, 1) * 100
        # 判定规则来自 DATA_PROVENANCE.md 实测：reasoning_trace bug 那次
        # 比值 2.8（单侧打击），think bug 那次两臂对称（比值≈1）。
        if bb == 0 and ab == 0:
            verdict = "✅ 两臂皆无空答"
        elif ratio != ratio:            # NaN
            verdict = "⚠️ 单侧有空答，无法反推"
        elif ratio > 2.0:
            verdict = "❌ 疑似单侧打击 agentloop"
        elif ratio > 1.5:
            verdict = "⚠️ 轻度不对称"
        else:
            verdict = "✅ 可由调用次数解释"
        rs = f"{ratio:>14.2f}" if ratio == ratio else f"{'—':>14}"
        print(f"  {lab:<21}{f'{bb}/{bn}':>14}{f'{ab}/{an}':>14}"
              f"{rb:>8.1f}{ra:>8.1f}{rs}   {verdict}")

    print()
    print("=" * 112)
    print("  读表提示")
    print("=" * 112)
    print("  • 净差 > 0 = agentloop 比 baseline 多答对的题数")
    print("  • 口径A 丢弃弃答（干净、功效低）；口径B 弃答判错（功效高、把弃答当答错）")
    print(f"  • ‡ 标记 = 任一臂作答率 < {APPENDIX_ANSWER_RATE:.0f}%，降为附录。")
    print("    判据是**作答率**不是准确率：准确率低可能是题难（真实信号），")
    print("    但作答率低意味着配对格子本身是空的，净差几乎全由噪声决定。")
    print("    门槛对所有模型一视同仁、且附录模型照常全量打印 —— 读者能")
    print("    自行验证掉进去的是哪几个，不存在「剔除结论不利项」的操作空间。")
    print("  • 95% CI 是**零结果的关键**：p 值只说「没检出差异」，CI 才能说")
    print("    「能排除多大的差异」。CI 窄到 ±2pp 才够支撑「不值得付 3.4x 成本」。")
    print("  • 弱基座（qwen3*）弃答率 60~75%，口径A 的 n 会掉到 40 多 ——")
    print("    这种样本量下测不出显著性是必然的，不能当作「效应为零」的证据。")
    print("  • 下半张表的 per-call p 比值是污染探针：")
    print("    agentloop 每题约 7 次 LLM 调用，baseline 只有 1 次。若两臂每次")
    print("    调用的失败率相同，比值应≈1（差异纯由次数放大）。比值 >2 说明")
    print("    agentloop 还有路径专属缺陷 —— 实测 `<reasoning_trace>` bug 那次")
    print("    比值正是 2.8，而对称的 think bug 那次两臂空答率 27% vs 28%。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
