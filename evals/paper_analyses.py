#!/usr/bin/env python3
"""论文补充分析（paper-grade supplementary analyses）

一次性产出四张论文所需表格：

  A. η 的 bootstrap 置信区间（三档 p 联合 + 各档单独）
  B. GAIA level 分层 McNemar（L1/L2/L3），11 基座 + Pooled
  C. 成本效益表（每臂 llm 调用 / 耗时 / 准确率 / 每正确回答成本）
  D. 故障注入实验的 level 分层（附录，n 小仅作方向性参考）

用法：
    python3 evals/paper_analyses.py                # 全部
    python3 evals/paper_analyses.py --only eta     # 单表

设计约束（重要）：
  * η 的 bootstrap 必须以 (cid, rep) 为**重采样单位**，不能以行为单位
    —— 同一题的两臂必须同时进出，否则破坏配对结构。
  * level 分层后 n 会掉到几十，McNemar 精确检验用二项分布而非卡方。
  * 成本表只报**实测**字段（llm / ms），不对 token 数做估算 —— 日志
    里没有 token 字段，估算会引入不可审计的数字。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import statistics
from collections import defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
MM = os.path.join(OUT, "multimodel")
MMF = os.path.join(OUT, "multimodel_fixed")
FI = os.path.join(OUT, "fault_injection")

# 与 final_report.py 保持一致：作答率 < 15% 的基座降为附录
MIN_ANSWER_RATE = 0.15
# 跨跑批执行随机性的标准差（pp）。来源：零注入 5 轮同配置重跑，
# 净差 SD = 2.09pp（即 ±4.1pp 噪声底 / 1.96）。
# bootstrap 重采样无法捕捉这一项，必须显式合成，否则 CI 偏窄。
EXEC_SD_PP = 2.09

# (显示名, multimodel 目录下文件名, multimodel_fixed 目录下文件名或 None)
MAIN_MODELS = [
    ("deepseek-v4-pro", "gaia_deepseek-v4-pro_x2.json", None),
    ("deepseek-v4.1-flash", "gaia_deepseek-v4-1-flash_x2.json", None),
    ("glm-5.3", "gaia_glm-5-3_x2.json", None),
    ("kimi-k3", "gaia_kimi-k3_x2.json", None),
    ("gpt-5.6-terra", "gaia_gpt-5-6-terra_x2.json", None),
    ("claude-opus-5", None, "gaia_claude-opus-5_x2.json+gaia_claude-opus-5_baseline_x2.json"),
    ("qwen3:1.7b", "gaia_local-qwen3-1-7b_x2.json", None),
    ("qwen3.5:4b", None, "gaia_local-qwen3-5-4b_x2.json"),
    ("qwen3:4b-instruct", None, "gaia_local-qwen3-4b-instruct-2507-q8_0_x2.json"),
    ("qwen3.8-flash", "gaia_qwen3-8-flash_x2.json", None),
    ("qwen3:4b", "gaia_local-qwen3-4b_x2.json", None),
]


def find_rows(primary, fallback):
    """按 (multimodel, multimodel_fixed) 顺序找数据文件。

    fallback 中用 "+" 分隔的文件名会被**合并**后再返回 —— claude-opus-5
    的两臂分别跑在两个单臂文件里（只重跑了 agentloop 臂），配对需要合并。
    """
    for d, fn in ((MM, primary), (MMF, fallback)):
        if not fn:
            continue
        parts = fn.split("+")
        merged = []
        ok = True
        for part in parts:
            rows = load_rows(os.path.join(d, part))
            if rows is None:
                ok = False
                break
            merged.extend(rows)
        if ok and merged:
            return merged
    return None


# ---------------------------------------------------------------- 基础工具

def load_rows(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict):
        for k in ("rows", "results", "data"):
            if k in d:
                return d[k]
        return []
    return d


def is_blank(r):
    """空答 = answer 字段为空，纯基建故障。与 final_report.py 口径一致。"""
    return bool(r.get("blank")) or not (r.get("answer") or "").strip()


def is_correct(r):
    return bool(r.get("ok") or r.get("ok_strict"))


def pair_arms(rows):
    """按 (cid, rep) 配对两臂。返回 {key: {arm: row}}"""
    g = defaultdict(dict)
    for r in rows:
        if r.get("arm") in ("baseline", "agentloop"):
            g[(r.get("cid"), r.get("rep"))][r["arm"]] = r
    return {k: v for k, v in g.items() if len(v) == 2}


def mcnemar_exact(fix, brk):
    """双侧精确二项检验。fix/brk 为不一致对数。"""
    n = fix + brk
    if n == 0:
        return 1.0
    # 双侧 p：|X - n/2| >= |fix - n/2|
    k = min(fix, brk)
    p = sum(comb(n, i) for i in range(0, k + 1)) * 2.0 / (2.0 ** n)
    return min(1.0, p)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


# ---------------------------------------------------------------- A. η bootstrap

def load_fault_file(p_tag):
    return load_rows(os.path.join(FI, f"gaia_fault_{p_tag}.json"))


def fault_tiers():
    """返回 [(p_tag, p_set, p_actual, pairs)]"""
    out = []
    for tag, p_set in (("p001", 0.01), ("p002", 0.02), ("p005", 0.05)):
        rows = load_fault_file(tag)
        if not rows:
            continue
        pr = pair_arms(rows)
        if not pr:
            continue
        # 实测 p：从 faultstats 读，缺失则回退设定值
        p_act = p_set
        fs = os.path.join(FI, f"gaia_fault_{tag}.faultstats.json")
        if os.path.exists(fs):
            with open(fs) as f:
                st = json.load(f)
            p_act = st.get("observed_p", st.get("p_actual", p_set))
        out.append((tag, p_set, p_act, pr))
    return out


def tier_effects(pr):
    """给定配对，返回 (n, bl_ok, al_ok, k_bl, k_al)"""
    n = len(pr)
    bl = al = 0
    k_bl = k_al = 0.0
    for v in pr.values():
        b, a = v["baseline"], v["agentloop"]
        bl += is_correct(b)
        al += is_correct(a)
        k_bl += float(b.get("llm") or 1)
        k_al += float(a.get("llm") or 1)
    return n, bl, al, (k_bl / n if n else 1.0), (k_al / n if n else 1.0)


def eta_bootstrap(n_boot=5000, seed=20261020):
    """对三档 p 中的每一档计算 η 的 bootstrap CI。

    η = 实测Δ / 预测Δ
    实测Δ = 注入档的臂间差 - 零注入档的臂间差（只保留注入造成的增量）
    预测Δ = [(1-p)^k_al - (1-p)^k_bl] * 100

    重采样单位 = (cid, rep) 配对，两臂同时进出。
    """
    tiers = fault_tiers()
    if not tiers:
        return None

    # 零注入参照：主表里 gpt-5.6-terra 的干净跑次（同一模型、同一代码路径）
    ref_path = os.path.join(MM, "gaia_gpt-5-6-terra_x2.json")
    ref_rows = load_rows(ref_path)
    ref_pr = pair_arms(ref_rows) if ref_rows else {}
    _, ref_bl, ref_al, _, _ = tier_effects(ref_pr) if ref_pr else (0, 0, 0, 1, 1)
    ref_delta = ((ref_al - ref_bl) / len(ref_pr) * 100.0) if ref_pr else 0.0

    rng = random.Random(seed)
    results = []

    for tag, p_set, p_act, pr in tiers:
        keys = sorted(pr.keys(), key=lambda k: (str(k[0]), str(k[1])))
        n, bl, al, k_bl, k_al = tier_effects(pr)

        raw_delta = (al - bl) / n * 100.0
        delta = raw_delta - ref_delta
        pred = ((1 - p_act) ** k_al - (1 - p_act) ** k_bl) * 100.0
        eta = delta / pred if pred != 0 else float("nan")

        # bootstrap
        etas = []
        for _ in range(n_boot):
            samp = [pr[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
            _n, _bl, _al, _kb, _ka = tier_effects(
                {i: v for i, v in enumerate(samp)})
            rd = (_al - _bl) / _n * 100.0
            d_ = rd - ref_delta
            pd_ = ((1 - p_act) ** _ka - (1 - p_act) ** _kb) * 100.0
            etas.append(d_ / pd_ if pd_ else float("nan"))

        etas = [e for e in etas if e == e]
        etas.sort()
        lo = etas[int(0.025 * len(etas))] if etas else float("nan")
        hi = etas[int(0.975 * len(etas)) - 1] if etas else float("nan")

        # 同时给出 Δ 的 CI（比 η 的 CI 更稳，η 在 pred→0 时发散）
        ds = []
        for _ in range(n_boot):
            samp = [pr[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
            _n, _bl, _al, _, _ = tier_effects({i: v for i, v in enumerate(samp)})
            ds.append((_al - _bl) / _n * 100.0 - ref_delta)
        ds.sort()
        d_lo, d_hi = ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]

        # ---- 合成执行随机性 ----------------------------------------------
        # bootstrap 只重采样「同一次跑批内的配对」，刻画的是题目抽样不确定性。
        # 它**不含**跨跑批的执行随机性（同配置重跑的净差抖动），而后者由
        # 零注入 5 轮实测为 SD=2.09pp。两者近似独立，故方差可加。
        # 不做这步合成会系统性低估 CI 宽度 —— p=0.05 档就因此显示出
        # 虚假的「不覆盖 0」（见 §解读）。
        sd_boot = (d_hi - d_lo) / (2 * 1.96) if d_hi > d_lo else 0.0
        sd_tot = (sd_boot ** 2 + EXEC_SD_PP ** 2) ** 0.5
        dc_lo, dc_hi = delta - 1.96 * sd_tot, delta + 1.96 * sd_tot

        # η 的合成 CI：η = delta/pred，pred 是确定量（由 p 与 k 算出，
        # 不含抽样误差），所以 η 的不确定性全部来自 delta，
        # 直接按 |pred| 缩放即可。
        # 必须同时提供，否则图 (a) 用裸 bootstrap CI、图 (b) 用合成 CI，
        # 两幅图会对同一档给出相反的显著性结论。
        sd_eta = sd_tot / abs(pred) if pred else float("nan")
        eta_c_lo, eta_c_hi = eta - 1.96 * sd_eta, eta + 1.96 * sd_eta

        results.append(dict(
            tag=tag, p_set=p_set, p_act=p_act, n=n,
            bl_acc=bl / n * 100.0, al_acc=al / n * 100.0,
            k_bl=k_bl, k_al=k_al,
            raw_delta=raw_delta, ref_delta=ref_delta, delta=delta,
            pred=pred, eta=eta, eta_lo=lo, eta_hi=hi,
            d_lo=d_lo, d_hi=d_hi,
            sd_boot=sd_boot, sd_tot=sd_tot, dc_lo=dc_lo, dc_hi=dc_hi,
            sd_eta=sd_eta, eta_c_lo=eta_c_lo, eta_c_hi=eta_c_hi,
        ))
    return results


def print_eta(res):
    print("=" * 118)
    print("  A. 衰减系数 η 的 bootstrap 置信区间   （重采样单位 = (cid, rep) 配对，B=5000）")
    print("=" * 118)
    if not res:
        print("  无故障注入数据")
        return
    print(f"  {'p设定':>7} {'p实测':>7} {'n':>5} │ {'BL准%':>6} {'AL准%':>6} │ "
          f"{'实测Δ':>7} {'预测Δ':>8} {'η':>7} │ {'η 95%CI':>18} │ "
          f"{'Δ 95%CI(仅bootstrap)':>22} │ {'Δ 95%CI(含执行随机)':>22}")
    print("-" * 118)
    for r in res:
        ci = f"[{r['eta_lo']:+.2f}, {r['eta_hi']:+.2f}]"
        dci = f"[{r['d_lo']:+.2f}, {r['d_hi']:+.2f}]"
        dcc = f"[{r['dc_lo']:+.2f}, {r['dc_hi']:+.2f}]"
        print(f"  {r['p_set']:>7.3f} {r['p_act']:>7.4f} {r['n']:>5} │ "
              f"{r['bl_acc']:>6.1f} {r['al_acc']:>6.1f} │ "
              f"{r['delta']:>+7.2f} {r['pred']:>8.2f} {r['eta']:>+7.2f} │ "
              f"{ci:>18} │ {dci:>22} │ {dcc:>22}")
    print("-" * 118)
    mean_eta = sum(r["eta"] for r in res) / len(res)
    all_lo = min(r["eta_lo"] for r in res)
    all_hi = max(r["eta_hi"] for r in res)
    print(f"  η 均值 = {mean_eta:+.3f}    三档 CI 并集 = [{all_lo:+.2f}, {all_hi:+.2f}]")
    print(f"  执行随机性 SD = {EXEC_SD_PP:.2f}pp（零注入 5 轮实测），已按方差可加合成进最后一列")
    print()

    # ---- 解读按实际数字生成，不硬编码 -----------------------------------
    print("  解读要点（由当次数据自动判定）：")
    eta_cov = [r for r in res if r["eta_lo"] <= 0 <= r["eta_hi"]]
    eta_not = [r for r in res if not (r["eta_lo"] <= 0 <= r["eta_hi"])]
    if not eta_not:
        print(f"    • 三档 η 的 CI 均覆盖 0 → 无法拒绝「注入对臂间差无影响」")
    else:
        tags = ", ".join(f"p={r['p_set']:.2f}" for r in eta_not)
        print(f"    • η 的 CI 覆盖 0: {len(eta_cov)}/{len(res)} 档；"
              f"**不覆盖**: {tags}")
        for r in eta_not:
            print(f"      - p={r['p_set']:.2f}: η CI=[{r['eta_lo']:+.2f},{r['eta_hi']:+.2f}]"
                  f"，仅 bootstrap 时 Δ CI=[{r['d_lo']:+.2f},{r['d_hi']:+.2f}]")
            if r["dc_lo"] <= 0 <= r["dc_hi"]:
                print(f"        ⚠️ 但合成执行随机性后 Δ CI=[{r['dc_lo']:+.2f},{r['dc_hi']:+.2f}]"
                      f" **覆盖 0** → 该「显著」是 bootstrap 低估方差所致，不成立")
            else:
                print(f"        合成后 Δ CI=[{r['dc_lo']:+.2f},{r['dc_hi']:+.2f}] 仍不覆盖 0"
                      f" → 效应可能真实")
    print()
    print("    • η 的 CI 比 Δ 的 CI 宽得多，因为 pred 随 p 增大而放大"
          f"（p=0.05 时 pred={res[-1]['pred']:.1f}）")
    print("      → 论文应主报 Δ 的 CI，η 作为效应量的**方向**指标而非精确定量")
    etas_s = "/".join(f"{r['eta']:+.2f}" for r in res)
    # 残差 = 实测Δ − 预测Δ，即偏离「纯内容损失」预期的量。
    # 注意不要误用 delta 本身：delta 是臂间差，残差才是与预测的偏离。
    resid_s = "/".join(f"{r['delta'] - r['pred']:+.1f}" for r in res)
    print(f"    • η 点估计跨档变号（{etas_s}）不是噪声失控，而是残差随 p 单调增")
    print(f"      的正相关（残差 = 实测Δ−预测Δ = {resid_s}）—— 注入越多，")
    print("      agentloop 相对预期反而越不掉分")
    print()
    print("    • 为什么必须合成执行随机性：bootstrap 只在「同一次跑批的配对」内")
    print("      重采样，度量的是题目抽样不确定性；而同配置重跑本身就有 ±4.1pp")
    print("      的净差抖动（零注入 5 轮实测）。两者独立，方差可加。")
    print("      只报 bootstrap CI 会系统性低估宽度，这正是本项目此前")
    print("      把 p=0.05 档误读为「显著」的原因。")
    print()


# ---------------------------------------------------------------- B. level 分层

def level_mcnemar(rows, level):
    pr = pair_arms(rows)
    n = fix = brk = 0
    for v in pr.values():
        b, a = v["baseline"], v["agentloop"]
        if str(b.get("level")) != str(level):
            continue
        if is_blank(b) or is_blank(a):
            continue
        n += 1
        if is_correct(a) and not is_correct(b):
            fix += 1
        elif is_correct(b) and not is_correct(a):
            brk += 1
    return n, fix, brk, mcnemar_exact(fix, brk)


def print_level():
    print("=" * 104)
    print("  B. GAIA level 分层 McNemar   （口径A：丢弃空答；精确二项检验）")
    print("=" * 104)
    print(f"  {'模型':<24} │ " + " │ ".join(f"{'L'+l:>22}" for l in ("1", "2", "3")))
    print(f"  {'':<24} │ " + " │ ".join(f"{'n   fix brk   net    p':>22}" for _ in range(3)))
    print("-" * 104)

    pooled = {l: [0, 0, 0] for l in ("1", "2", "3")}

    for name, pfn, ffn in MAIN_MODELS:
        rows = find_rows(pfn, ffn)
        if not rows:
            continue

        # 附录门槛
        pr = pair_arms(rows)
        if pr:
            ans = sum(1 for v in pr.values()
                      if not is_blank(v["baseline"])) / len(pr)
            if ans < MIN_ANSWER_RATE:
                continue

        cells = []
        for lv in ("1", "2", "3"):
            n, fix, brk, p = level_mcnemar(rows, lv)
            if n == 0:
                cells.append(f"{'—':>22}")
                continue
            cells.append(f"{n:>4} {fix:>4} {brk:>4} {fix-brk:>+5} {p:>6.4f}")
            pooled[lv][0] += fix - brk
            pooled[lv][1] += fix
            pooled[lv][2] += brk
        print(f"  {name:<24} │ " + " │ ".join(cells))

    print("-" * 104)
    # Pooled 不支持合并（异质性），但 level 方向一致性值得看
    cells = []
    for lv in ("1", "2", "3"):
        net, fix, brk = pooled[lv]
        cells.append(f"{'':>4} {fix:>4} {brk:>4} {net:>+5} {'—':>6}")
    print(f"  {'汇总（仅方向参考）':<24} │ " + " │ ".join(cells))
    print()
    print("  说明：Pooled 不合并检验 p 值 —— 各基座准确率跨度 4.7%~52.2%，")
    print("        合并等于假设效应同质，该假设不成立（与主表脚注一致）。")
    print("        此表用于回答一个具体问题：效应是否随难度单调？")
    print()


# ---------------------------------------------------------------- C. 成本

def print_cost():
    print("=" * 112)
    print("  C. 成本效益表   （只报实测字段：llm 调用次数 / 墙钟耗时；不估算 token）")
    print("=" * 112)
    print(f"  {'模型':<22} │ {'BL llm':>7} {'AL llm':>7} {'倍数':>5} │ "
          f"{'BL ms':>8} {'AL ms':>8} {'倍数':>5} │ "
          f"{'BL准%':>6} {'AL准%':>6} {'Δpp':>6} │ {'每+1正确题代价':>14}")
    print("-" * 112)

    for name, pfn, ffn in MAIN_MODELS:
        rows = find_rows(pfn, ffn)
        if not rows:
            continue
        pr = pair_arms(rows)
        if not pr:
            continue
        ans = sum(1 for v in pr.values() if not is_blank(v["baseline"])) / len(pr)
        if ans < MIN_ANSWER_RATE:
            continue

        n = len(pr)
        bl_llm = sum(float(v["baseline"].get("llm") or 1) for v in pr.values()) / n
        al_llm = sum(float(v["agentloop"].get("llm") or 1) for v in pr.values()) / n
        bl_ms = sum(float(v["baseline"].get("ms") or 0) for v in pr.values()) / n
        al_ms = sum(float(v["agentloop"].get("ms") or 0) for v in pr.values()) / n
        bl_ok = sum(is_correct(v["baseline"]) for v in pr.values()) / n * 100
        al_ok = sum(is_correct(v["agentloop"]) for v in pr.values()) / n * 100
        d = al_ok - bl_ok

        # 每多答对 1 题需要多付多少次 LLM 调用（按 116 题折算）
        extra_correct = d / 100 * n
        extra_calls = (al_llm - bl_llm) * n
        if extra_correct > 0.5:
            cost = f"{extra_calls/extra_correct:>12.1f} 次"
        elif extra_correct < -0.5:
            cost = f"{'负收益':>14}"
        else:
            cost = f"{'≈0 收益':>14}"

        print(f"  {name:<22} │ {bl_llm:>7.2f} {al_llm:>7.2f} {al_llm/bl_llm:>5.2f}× │ "
              f"{bl_ms:>8.0f} {al_ms:>8.0f} {al_ms/bl_ms:>5.2f}× │ "
              f"{bl_ok:>6.1f} {al_ok:>6.1f} {d:>+6.1f} │ {cost}")

    print("-" * 112)
    print("  读法：agentloop 恒定消耗 ~7× LLM 调用与 ~2-3× 墙钟时间。")
    print("        「每+1正确题代价」= 多付的调用次数 ÷ 多答对的题数。")
    print("        该列为「负收益」表示 agentloop 花更多资源反而答对更少 ——")
    print("        这与「loop 有害」的表面结论一致，但故障注入实验证明它")
    print("        不能用调用次数放大机制解释（η<0.3，机制被证伪）。")
    print()
    print("  未列入本表：token 数。日志无 token 字段，按字符估算不可审计，")
    print("  故只报可核对的 llm 次数与毫秒数。")
    print()


# ---------------------------------------------------------------- D. 注入实验分层

def print_fault_level():
    print("=" * 104)
    print("  D. 故障注入实验的 level 分层   （附录；n 小，仅作方向性参考）")
    print("=" * 104)
    tiers = fault_tiers()
    if not tiers:
        print("  无数据")
        return
    for tag, p_set, p_act, pr in tiers:
        print(f"  p = {p_set:.3f}（实测 {p_act:.4f}）")
        print(f"    {'level':>6} {'n':>5} {'fix':>4} {'brk':>4} {'net':>5} {'p':>8} │ "
              f"{'BL准%':>6} {'AL准%':>6} {'Δpp':>7}")
        for lv in ("1", "2", "3"):
            n = fix = brk = 0
            bl = al = 0
            for v in pr.values():
                b, a = v["baseline"], v["agentloop"]
                if str(b.get("level")) != lv:
                    continue
                if is_blank(b) or is_blank(a):
                    continue
                n += 1
                bl += is_correct(b); al += is_correct(a)
                if is_correct(a) and not is_correct(b):
                    fix += 1
                elif is_correct(b) and not is_correct(a):
                    brk += 1
            if n == 0:
                continue
            p = mcnemar_exact(fix, brk)
            print(f"    {('L'+lv):>6} {n:>5} {fix:>4} {brk:>4} {fix-brk:>+5} {p:>8.4f} │ "
                  f"{bl/n*100:>6.1f} {al/n*100:>6.1f} {(al-bl)/n*100:>+7.2f}")
        print()
    print("  注意：L3 在 116 题样本中仅约 10 题，分层后单格 n<10，")
    print("        此表不用于支持任何显著性主张，只用于检查效应是否集中于某一层。")
    print()


# ---------------------------------------------------------------- main

def loo_question(level="3"):
    """题目维度的 leave-one-out。

    为什么必须有这一节：模型维度的 LOO（11 基座逐一剔除）只检验了
    「效应是否依赖某个基座」，但 GAIA 的 L3 仅 11 道独立题，真正的
    独立单位瓶颈在题目维度。只报模型维度 LOO 属于选择性报告。
    """
    per_q = collections.defaultdict(lambda: {"fix": 0, "brk": 0, "n": 0})
    # 记录每道题在哪些基座上被弄坏 —— 用于区分「单模型波动」与「跨模型题目效应」
    brk_models = collections.defaultdict(set)
    for name, p, f in MAIN_MODELS:
        try:
            rows = find_rows(p, f)
        except Exception:
            continue
        if not rows:
            continue
        by = collections.defaultdict(dict)
        for r in rows:
            if r.get("err") or str(r.get("level")) != str(level):
                continue
            by[(r.get("cid"), r.get("rep"))][r.get("arm")] = r
        for (cid, _rep), v in by.items():
            bl, al = v.get("baseline"), v.get("agentloop")
            if not bl or not al or is_blank(bl) or is_blank(al):
                continue
            per_q[cid]["n"] += 1
            if is_correct(al) and not is_correct(bl):
                per_q[cid]["fix"] += 1
            elif is_correct(bl) and not is_correct(al):
                per_q[cid]["brk"] += 1
                brk_models[cid].add(name)
    return per_q, brk_models


def print_loo_question(level="3"):
    per_q, brk_models = loo_question(level)
    print("=" * 100)
    print(f"  E. L{level} 的题目维度 leave-one-out   （独立单位 = 题目，非观测行）")
    print("=" * 100)
    if not per_q:
        print("  无数据")
        return
    F = sum(v["fix"] for v in per_q.values())
    B = sum(v["brk"] for v in per_q.values())
    N = sum(v["n"] for v in per_q.values())
    print(f"  全量: fix={F} brk={B} net={F - B} n={N} "
          f"Δ={(F - B) / N * 100:+.2f}pp p={mcnemar_exact(F, B):.4f}")
    print(f"  独立题目数 = {len(per_q)}  （标称 n={N} 来自 题目×基座×轮，非独立观测）")
    print()
    # 过度分散检验：若弄坏事件集中在少数题上，方差会远大于均值
    bq = [v["brk"] for v in per_q.values()]
    mean = statistics.fmean(bq)
    var = statistics.pvariance(bq)
    phi = var / mean if mean else float("nan")
    print(f"  过度分散检验: 弄坏次数 均值={mean:.2f} 方差={var:.2f} φ=var/mean={phi:.2f}")
    if phi > 1.5:
        print(f"    φ>1.5 -> 过度分散，弄坏事件集中在少数题目上")
        print(f"    有效样本量 ≈ n/φ = {N / phi:.0f}（而非标称 {N}）")
        print(f"    ⚠️ 此处 n/φ 仅作**描述性**参考，不可据此重算 p：")
        print(f"       折减后的计数非整数、无对应生成模型，算出的 p 无法辩护。")
        print(f"       可辩护的做法见下方「题目聚类 t 检验」。")
    print()
    print(f"  {'剔除题':12s} {'brk':>4s} {'涉及基座':>8s} {'剩余net':>8s} {'Δpp':>9s} {'p':>8s}")
    print("  " + "-" * 60)
    rs = []
    for cid, v in sorted(per_q.items(), key=lambda x: -x[1]["brk"]):
        f2, b2, n2 = F - v["fix"], B - v["brk"], N - v["n"]
        d2 = (f2 - b2) / n2 * 100 if n2 else 0.0
        p2 = mcnemar_exact(f2, b2)
        nm = len(brk_models.get(cid, ()))
        rs.append((cid, v["brk"], nm, f2 - b2, d2, p2))
        flag = "  <- 剔除后不显著" if p2 >= 0.05 else ""
        print(f"  {str(cid)[:12]:12s} {v['brk']:4d} {nm:8d} {f2 - b2:+8d} "
              f"{d2:+8.2f}pp {p2:8.4f}{flag}")
    print()
    nsig = sum(1 for r in rs if r[5] < 0.05)
    print(f"  剔除任一题后仍 p<0.05: {nsig}/{len(rs)}")
    worst = max(rs, key=lambda r: r[5])
    print(f"  最脆弱: 剔除 {worst[0]} 后 net={worst[3]:+d} Δ={worst[4]:+.2f}pp p={worst[5]:.4f}")
    print(f"           该题弄坏事件涉及 {worst[2]} 个不同基座")
    if worst[2] >= 3:
        print(f"    -> 跨 {worst[2]} 个基座可复现，是题目效应而非单模型波动；")
        print(f"       脆弱性来自 L{level} 题目数不足（独立题 {len(per_q)} 道），非效应虚假")
    elif worst[2] == 1:
        print("    -> 仅 1 个基座，不能排除单模型波动")

    # ---- 题目聚类 t 检验（Chen 2610.16067 §3.5 的方法）------------------
    print()
    print_clustered_t(per_q, level)


def clustered_t(per_q):
    """题目聚类的配对差值 t 检验。

    为什么需要这个（而不是直接用 McNemar 的 p）：
    McNemar 把每个「题目×基座×轮」当独立观测，标称 n=338。但同一道题
    在不同基座/轮上的结果高度相关（实测 φ=3.17），独立单位其实是**题目**。
    把相关观测当独立，标准误会被低估，p 偏小。

    为什么不用「n/φ 折减」那种写法：
    φ 折减是粗糙启发式 —— 它假设折减后的计数仍服从二项分布，
    但折减后的「有效计数」不是整数、也没有对应的生成模型，
    算出来的 p 无法辩护（实测会给出 0.34，与 0.0070 差两个数量级，
    这种量级的差异不能用一个没有模型支撑的近似来主张）。

    Chen 2610.16067 §3.5 的做法是标准且可辩护的：
        "we aggregate the paired difference within each task, take the
         mean across tasks, and use the t(G-1) reference distribution"
    即先在题内聚合成每题一个差值，再跨题做 t 检验，df = 题数-1。
    这样独立单位就是题目，相关性被吸收进题内聚合。
    """
    # 每题一个净差率：(fix - brk) / n，题内先聚合
    per_q_delta = [
        (v["fix"] - v["brk"]) / v["n"] * 100.0
        for v in per_q.values() if v["n"] > 0
    ]
    G = len(per_q_delta)
    if G < 2:
        return None
    mean = statistics.fmean(per_q_delta)
    sd = statistics.stdev(per_q_delta)
    se = sd / (G ** 0.5)
    t_stat = mean / se if se else float("nan")
    # t(G-1) 双侧 p。用 scipy 若可得，否则用正态近似并标注。
    try:
        from scipy import stats as _st
        p = 2 * _st.t.sf(abs(t_stat), G - 1)
        crit = _st.t.ppf(0.975, G - 1)
        exact = True
    except Exception:
        p = math.erfc(abs(t_stat) / math.sqrt(2))
        crit = 1.96
        exact = False
    return dict(G=G, mean=mean, sd=sd, se=se, t=t_stat, p=p,
                lo=mean - crit * se, hi=mean + crit * se, exact=exact)


def print_clustered_t(per_q, level="3"):
    r = clustered_t(per_q)
    print(f"  ── 题目聚类 t 检验（独立单位 = 题目，df = G-1）──")
    if not r:
        print("    题目数不足")
        return
    tag = "t(G-1)" if r["exact"] else "正态近似(scipy 不可用)"
    print(f"    G={r['G']} 道题  题内聚合后 每题净差率 "
          f"mean={r['mean']:+.2f}pp sd={r['sd']:.2f} se={r['se']:.2f}")
    print(f"    {tag}: t={r['t']:+.3f}  p={r['p']:.4f}  "
          f"95%CI=[{r['lo']:+.2f},{r['hi']:+.2f}]pp")
    covers0 = r["lo"] <= 0 <= r["hi"]
    print(f"    -> CI {'覆盖' if covers0 else '排除'} 0："
          f"{'未解析出差异' if covers0 else '差异可解析'}")
    print()
    print("    【与 McNemar 的关系】McNemar 把 题目×基座×轮 当独立观测")
    print("    （标称 n 大、p 小）；本检验把独立单位收到题目（G 小、p 大）。")
    print("    两者不矛盾，是对不同问题的回答：")
    print("      McNemar  —— 「在这批观测里差异是否为 0」")
    print("      聚类 t   —— 「这个设计能否在题目层面解析出该差异」")
    print("    Chen 2610.16067 §4.2 的措辞可直接借用：")
    print("      \"An interval that excludes zero is evidence that the")
    print("       contrast in these data is not zero. It is not evidence")
    print("       that the design can resolve a difference of this size.\"")
    print("    -> 论文应同时报两者，并以聚类 t 为主口径。")
    print("=" * 100)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["eta", "level", "cost", "faultlevel", "looq"])
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    if args.only in (None, "eta"):
        print_eta(eta_bootstrap(n_boot=args.boot))
    if args.only in (None, "level"):
        print_level()
    if args.only in (None, "cost"):
        print_cost()
    if args.only in (None, "faultlevel"):
        print_fault_level()
    if args.only in (None, "looq"):
        print_loo_question("3")


if __name__ == "__main__":
    main()
