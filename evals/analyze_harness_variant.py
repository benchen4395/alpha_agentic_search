#!/usr/bin/env python
"""控制流变体分析：分层 HV/MV，与 2605.23950 的 7.80× 对标。

════════════════════════════════════════════════════════════════════
这个脚本要回答什么
════════════════════════════════════════════════════════════════════
2605.23950 报告 HV/MV = 7.80×，据此质疑所有单 harness 结论。
但它的 Table 2 是**聚合 pass@1**，difficulty 只用于抽样构造。

我们有分层数据，所以能问一个它没问的问题：
**HV 是否随难度变化？**

关键判据（跑之前就写定，避免按结果挑解释）：
  · HV 在 L1/L2 大而 L3 小 → L3 退化恰是 harness **不敏感**的部分，
    正面回答了"你的结论是不是 harness artifact"
  · L3 的 HV 也大 → 必须承认 L3 幅度不可迁移，写进 Limitations

════════════════════════════════════════════════════════════════════
⚠️ 两个量纲陷阱
════════════════════════════════════════════════════════════════════
① Zhang 的 HV/MV 单位是 **pp²**（方差，不是标准差）。
   我们一贯用 pp（±4.1pp 噪声底）。对标时必须统一到 pp²，
   否则会差一个平方 —— 这类错误不会报错，只会让结论看起来很惊人。

② 我们只有 **1 个模型**，所以 MV 无法像 Zhang 那样跨模型算。
   替代方案：用零注入 5 轮的**运行间方差**作为 MV 的代理。
   理由是 MV 想捕捉的是"非 harness 来源的变异"，而在单模型下
   这就是执行随机性。
   ⚠️ 这是一个**替代定义**，不是同一个量，报告时必须说明。
   不说明就成了用自己的定义去比别人的数字。
"""
from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from paper_analyses import is_blank, is_correct, mcnemar_exact  # noqa: E402

OUTDIR = pathlib.Path("evals/out/harness_variant")
NOISE = pathlib.Path(
    "evals/out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json")

# Zhang et al. 2605.23950 Table 2 的实测值，单位 pp²
ZHANG_HV = 18.48
ZHANG_MV = 2.37
ZHANG_RATIO = 7.80


def load(p: pathlib.Path) -> list[dict]:
    try:
        return json.load(open(p))
    except Exception as e:
        print(f"  ⚠️ 读不到 {p.name}: {type(e).__name__}")
        return []


def paired_delta(rows: list[dict]) -> tuple[int, int, int, float]:
    """同一轮内 baseline vs agentloop 配对净差。

    必须同轮配对：跨文件/跨轮拿 baseline 配对会把运行间漂移
    （远端模型实测可达 9pp）混进来，而那正是噪声底要排除的东西。
    """
    by: dict = collections.defaultdict(dict)
    for r in rows:
        if r.get("arm") in ("baseline", "agentloop"):
            by[r.get("cid")][r["arm"]] = r
    fix = brk = n = 0
    for v in by.values():
        bl, al = v.get("baseline"), v.get("agentloop")
        if not bl or not al or is_blank(bl) or is_blank(al):
            continue
        n += 1
        if is_correct(al) and not is_correct(bl):
            fix += 1
        elif is_correct(bl) and not is_correct(al):
            brk += 1
    pp = (fix - brk) / n * 100 if n else 0.0
    return fix, brk, n, pp


def acc(rows: list[dict], arm: str) -> tuple[float, int]:
    """单臂准确率（pp）。HV/MV 是对 pass@1 算方差，所以要绝对准确率。"""
    xs = [r for r in rows if r.get("arm") == arm and not r.get("err")
          and not is_blank(r)]
    if not xs:
        return 0.0, 0
    return sum(1 for r in xs if is_correct(r)) / len(xs) * 100, len(xs)


def main() -> int:
    # ── H2 = 主实验配置，取噪声底 rep1（与变体同为单轮，可比）
    noise = load(NOISE)
    if not noise:
        print("❌ 噪声底数据缺失，无法建立 H2 参照")
        return 1
    ok = [r for r in noise if not r.get("err")]
    configs: dict[str, list[dict]] = {
        "H2(max_hops=2, 主实验)": [r for r in ok if r.get("rep") == 1]}

    for name, hops in (("H1", 1), ("H3", 4)):
        f = OUTDIR / f"gaia_harness_{name}_gpt-5-6-terra.json"
        rows = [r for r in load(f) if not r.get("err")]
        if rows:
            configs[f"{name}(max_hops={hops})"] = rows

    if len(configs) < 2:
        print("❌ 至少需要 2 个配置才能算 HV。先跑 run_harness_variant.sh")
        return 1

    print("=" * 72)
    print("  控制流变体：分层 HV/MV  （对标 2605.23950 的 7.80×）")
    print("=" * 72)

    # ── 整体
    print("\n【一】聚合层面（与 Zhang 的 Table 2 同口径）\n")
    print(f"  {'配置':26s} {'BL准确率':>9s} {'AL准确率':>9s} "
          f"{'配对Δ':>8s} {'n':>5s}")
    agg_al: list[float] = []
    for name, rows in configs.items():
        bl, _ = acc(rows, "baseline")
        al, _ = acc(rows, "agentloop")
        _, _, n, pp = paired_delta(rows)
        agg_al.append(al)
        print(f"  {name:26s} {bl:8.2f}% {al:8.2f}% {pp:+7.2f}pp {n:5d}")

    if len(agg_al) >= 2:
        hv = statistics.pvariance(agg_al)
        print(f"\n  HV(聚合) = {hv:.2f} pp²   "
              f"（Zhang: {ZHANG_HV:.2f} pp²）")

    # ── MV 代理：零注入 5 轮的运行间方差
    print("\n【二】MV 代理（单模型下无法跨模型算，改用运行间方差）\n")
    reps = sorted({r.get("rep") for r in ok if r.get("rep")})
    rep_al = []
    for rp in reps:
        rows = [r for r in ok if r.get("rep") == rp]
        al, _ = acc(rows, "agentloop")
        rep_al.append(al)
        print(f"  rep{rp}: agentloop {al:.2f}%")
    mv_proxy = statistics.pvariance(rep_al) if len(rep_al) > 1 else 0.0
    print(f"\n  MV代理 = {mv_proxy:.2f} pp²   （Zhang MV: {ZHANG_MV:.2f} pp²）")
    print("  ⚠️ 这是**替代定义**：Zhang 的 MV 是跨模型方差，我们只有 1 个")
    print("     模型，用执行随机性代替。报告时必须说明，否则等于拿自己的")
    print("     定义去比别人的数字。")

    if len(agg_al) >= 2 and mv_proxy > 0:
        ratio = statistics.pvariance(agg_al) / mv_proxy
        print(f"\n  HV/MV = {ratio:.2f}×   （Zhang: {ZHANG_RATIO:.2f}×）")
        if ratio < 1:
            print("  → 本文设置下 harness 方差**小于**执行随机性，")
            print("     与 Zhang 的 regime 不同（其限定长程任务+前沿模型）")
        elif ratio < ZHANG_RATIO:
            print("  → 比值低于 7.80×，但同向。可说明本文设置下 harness")
            print("     敏感性较弱，不过仍需在 Limitations 承认其存在。")
        else:
            print("  → 比值 ≥ 7.80×：必须主动承认单 harness 结论的脆弱性。")

    # ── 分层 HV：这是本脚本的核心产出
    print("\n【三】分层 HV —— Zhang 没做这一步（其 difficulty 仅用于抽样）\n")
    print(f"  {'Level':>6s} {'配置':26s} {'AL准确率':>9s} "
          f"{'配对Δ':>8s} {'n':>5s} {'p':>8s}")
    hv_by_level: dict[str, list[float]] = {}
    for lv in ("1", "2", "3"):
        for name, rows in configs.items():
            sub = [r for r in rows if str(r.get("level")) == lv]
            if not sub:
                continue
            al, _ = acc(sub, "agentloop")
            fix, brk, n, pp = paired_delta(sub)
            if n == 0:
                continue
            hv_by_level.setdefault(lv, []).append(al)
            print(f"  {('L' + lv):>6s} {name:26s} {al:8.2f}% "
                  f"{pp:+7.2f}pp {n:5d} {mcnemar_exact(fix, brk):8.4f}")
        print()

    print("  ── 分层 HV（agentloop 准确率在各配置间的方差）──\n")
    for lv, xs in sorted(hv_by_level.items()):
        if len(xs) < 2:
            print(f"  L{lv}: 配置不足 2 个，无法算 HV")
            continue
        print(f"  L{lv}: HV = {statistics.pvariance(xs):7.2f} pp²  "
              f"(配置数 {len(xs)}, 准确率 {[f'{x:.1f}' for x in xs]})")

    # ── 判据
    print("\n【四】判据（跑前已写定，不按结果挑解释）\n")

    # ⚠️ 关键：分层 HV 必须跟「HV 的噪声底」比，不能看绝对值。
    # 冒烟测试时我用 5 轮零注入数据（**同一个配置**）冒充 3 个变体，
    # 算出 HV(L3)=53.83 pp² —— 全部来自运行间随机性，与 harness 无关。
    # L3 只有 n≈16，单题翻转就是 6.25pp，方差自然大。
    # 所以不建这个参照，分层 HV 的数字毫无意义。
    nf: dict[str, float] = {}
    for lv in ("1", "2", "3"):
        xs = []
        for rp in reps:
            sub = [r for r in ok if r.get("rep") == rp
                   and str(r.get("level")) == lv]
            if sub:
                a, _ = acc(sub, "agentloop")
                xs.append(a)
        if len(xs) >= 2:
            nf[lv] = statistics.pvariance(xs)

    print("  ── HV 噪声底（零注入 5 轮，同一配置，纯执行随机性）──")
    for lv, v in sorted(nf.items()):
        print(f"  L{lv}: HV_noise = {v:7.2f} pp²")
    print("  → 变体的 HV 必须**显著超过**这一行才算 harness 效应。\n")

    for lv in ("1", "2", "3"):
        xs = hv_by_level.get(lv, [])
        if len(xs) < 2 or lv not in nf:
            continue
        hv = statistics.pvariance(xs)
        base = nf[lv]
        verd = ("✅ 超出噪声底，是真实 harness 效应" if hv > base * 2
                else "⚠️ 未超噪声底 2 倍，读不出 harness 效应")
        print(f"  L{lv}: HV={hv:7.2f} vs 噪声底 {base:7.2f} pp²  {verd}")

    # L1/L2 与 L3 的对比必须用「各层 HV 的均值」，不能把两层的
    # 准确率混在一起算方差 —— L1(43.6%) 与 L2(30.0%) 本身就差 13pp，
    # 混算会把**层间差异**当成**配置间方差**，凭空放大 HV(L1+L2)。
    h1, h2_, h3 = (hv_by_level.get(k, []) for k in ("1", "2", "3"))
    if len(h3) >= 2 and len(h1) >= 2:
        hv3 = statistics.pvariance(h3)
        easy = [statistics.pvariance(x) for x in (h1, h2_) if len(x) >= 2]
        hv12 = statistics.fmean(easy)
        print(f"\n  HV(L3) = {hv3:.2f} pp²   HV(L1,L2 均值) = {hv12:.2f} pp²")
        # 同时要求超出各自噪声底，否则比的是两堆噪声
        if hv3 <= nf.get("3", 0) * 2:
            print("  ⚠️ L3 的 HV 未超其噪声底 —— 这个比较无意义（n≈16 太小）")
            print("     不要据此下任何结论。")
        elif hv3 < hv12:
            print("  ✅ L3 的 HV **小于** L1/L2 —— L3 退化恰是 harness")
            print("     不敏感的那一部分。这正面回答了质疑，可写进 Results。")
        else:
            print("  ⚠️ L3 的 HV **不小于** L1/L2 —— 必须在 Limitations")
            print("     主动承认 L3 的幅度不可迁移至其他控制流实现。")
    else:
        print("  数据不足，等变体跑完再判")

    print("\n  ⚠️ 无论结果如何，都不能主张「HV 小所以结论可迁移」：")
    print("     我们只测了**停止条件**这一个旋钮。Zhang 的 ETCSOVG 有")
    print("     7 层，其余 6 层未测。可主张的上限是「对停止条件不敏感」。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
