#!/usr/bin/env python3
"""难度趋势检验的题目聚类版本。

为什么需要这个
--------------
`paper_figures.py:cochran_armitage` 把「不一致对」当独立观测
（直接对 f+b 求和），与 McNemar 同一毛病：同一道题在不同基座/轮上
的结果高度相关（L3 实测 φ=3.17），标称 n 虚高，z 被放大。

L3 单层补做题目聚类 t 后，p 从 0.0070 变 0.1071（CI 覆盖 0）。
那么趋势检验 z=-6.62 是否也会塌？**不一定**，因为趋势用的是三层
全部题目（独立题数远多于 L3 的 17 道），这正是本脚本要回答的。

方法
----
独立单位 = 题目。对每道题 q：
  - 算该题的净差率 d_q = (fix_q - brk_q) / n_q * 100
  - 记该题的 level s_q ∈ {1,2,3}
然后在**题目层面**做两件事：
  (A) 跨题的 level→d_q 加权最小二乘斜率 + t(G-2) 检验
      —— 直接对应 Cochran-Armitage 的「趋势」概念，但独立单位是题目
  (B) 各 level 内先聚类 t（同 L3 的做法），再看三层 CI 是否分离
      —— 不依赖线性假设，更保守

(A) 用题内观测数 n_q 作权重：题目被测次数不同，信息量不同。
另报不加权版本做敏感性检验 —— 若两者结论不同则说明结果依赖权重选择，
必须在论文中声明。
"""
from __future__ import annotations

import collections
import math
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_analyses import (  # noqa: E402
    MAIN_MODELS, find_rows, is_blank, is_correct,
)


def collect_per_question():
    """按题目聚合，跨所有基座与轮。返回 {cid: dict(level, fix, brk, n, models)}"""
    per_q = {}
    for name, pfn, ffn in MAIN_MODELS:
        try:
            rows = find_rows(pfn, ffn)
        except Exception:
            continue
        if not rows:
            continue
        by = collections.defaultdict(dict)
        for r in rows:
            if r.get("err"):
                continue
            by[(r.get("cid"), r.get("rep"))][r.get("arm")] = r
        # 与主表一致的附录门槛：作答率 < 15% 的基座不计入
        paired = [v for v in by.values()
                  if "baseline" in v and "agentloop" in v]
        if not paired:
            continue
        ans = sum(1 for v in paired if not is_blank(v["baseline"])) / len(paired)
        if ans < 0.15:
            continue
        for v in paired:
            bl, al = v["baseline"], v["agentloop"]
            if is_blank(bl) or is_blank(al):
                continue
            lv = str(bl.get("level"))
            if lv not in ("1", "2", "3"):
                continue
            cid = bl.get("cid")
            d = per_q.setdefault(cid, dict(level=lv, fix=0, brk=0, n=0,
                                           models=set()))
            d["n"] += 1
            d["models"].add(name)
            if is_correct(al) and not is_correct(bl):
                d["fix"] += 1
            elif is_correct(bl) and not is_correct(al):
                d["brk"] += 1
    return per_q


def _t_sf(t, df):
    """t 分布双侧 p。scipy 优先，否则正态近似。"""
    try:
        from scipy import stats as _st
        return 2 * _st.t.sf(abs(t), df), _st.t.ppf(0.975, df), True
    except Exception:
        return math.erfc(abs(t) / math.sqrt(2)), 1.96, False


def weighted_slope(pts, weighted=True):
    """pts = [(s, d, w)]。加权最小二乘斜率 + t(G-2) 检验。"""
    G = len(pts)
    if G < 3:
        return None
    ws = [w if weighted else 1.0 for _, _, w in pts]
    W = sum(ws)
    sbar = sum(w * s for (s, _, _), w in zip(pts, ws)) / W
    dbar = sum(w * d for (_, d, _), w in zip(pts, ws)) / W
    sxx = sum(w * (s - sbar) ** 2 for (s, _, _), w in zip(pts, ws))
    if sxx == 0:
        return None
    sxy = sum(w * (s - sbar) * (d - dbar)
              for (s, d, _), w in zip(pts, ws))
    beta = sxy / sxx
    alpha = dbar - beta * sbar
    # 残差方差（加权）
    rss = sum(w * (d - alpha - beta * s) ** 2
              for (s, d, _), w in zip(pts, ws))
    df = G - 2
    sigma2 = rss / df
    se_beta = math.sqrt(sigma2 / sxx)
    t = beta / se_beta if se_beta else float("nan")
    p, crit, exact = _t_sf(t, df)
    return dict(G=G, beta=beta, se=se_beta, t=t, p=p, df=df,
                lo=beta - crit * se_beta, hi=beta + crit * se_beta,
                exact=exact)


def level_clustered_t(per_q, lv):
    ds = [(v["fix"] - v["brk"]) / v["n"] * 100.0
          for v in per_q.values() if v["level"] == lv and v["n"] > 0]
    G = len(ds)
    if G < 2:
        return None
    mean = statistics.fmean(ds)
    sd = statistics.stdev(ds)
    se = sd / math.sqrt(G)
    t = mean / se if se else float("nan")
    p, crit, exact = _t_sf(t, G - 1)
    return dict(G=G, mean=mean, sd=sd, se=se, t=t, p=p,
                lo=mean - crit * se, hi=mean + crit * se, exact=exact)


def main():
    per_q = collect_per_question()
    print("=" * 78)
    print("  难度趋势检验：题目聚类版（独立单位 = 题目，非不一致对）")
    print("=" * 78)
    if not per_q:
        print("  无数据")
        return

    print(f"\n  独立题目总数 G = {len(per_q)}")
    print(f"  {'level':>6} {'题数':>5} {'观测数':>7} {'fix':>5} {'brk':>5} "
          f"{'净差pp':>8}")
    print("  " + "-" * 48)
    for lv in ("1", "2", "3"):
        qs = [v for v in per_q.values() if v["level"] == lv]
        N = sum(v["n"] for v in qs)
        F = sum(v["fix"] for v in qs)
        B = sum(v["brk"] for v in qs)
        print(f"  {lv:>6} {len(qs):5d} {N:7d} {F:5d} {B:5d} "
              f"{(F - B) / N * 100 if N else 0:+7.2f}pp")

    # ---- (B) 各 level 的聚类 t ----
    print("\n  ── (B) 各 level 独立做题目聚类 t ──")
    print(f"  {'level':>6} {'G':>4} {'均值pp':>8} {'sd':>7} "
          f"{'p':>8}  {'95%CI':>20}")
    print("  " + "-" * 60)
    cis = {}
    for lv in ("1", "2", "3"):
        r = level_clustered_t(per_q, lv)
        if not r:
            continue
        cis[lv] = r
        print(f"  {lv:>6} {r['G']:4d} {r['mean']:+7.2f}pp {r['sd']:7.2f} "
              f"{r['p']:8.4f}  [{r['lo']:+7.2f},{r['hi']:+7.2f}]")
    if "1" in cis and "3" in cis:
        a, c = cis["1"], cis["3"]
        sep = c["hi"] < a["lo"] or a["hi"] < c["lo"]
        print(f"\n    L1 与 L3 的 CI {'分离' if sep else '重叠'}"
              f" -> {'两端差异可解析' if sep else '两端差异未解析'}")
        # L1-L3 差值的两样本 t（Welch）
        se_d = math.sqrt(a["se"] ** 2 + c["se"] ** 2)
        diff = c["mean"] - a["mean"]
        if se_d:
            df_w = ((a["se"] ** 2 + c["se"] ** 2) ** 2 /
                    (a["se"] ** 4 / max(a["G"] - 1, 1) +
                     c["se"] ** 4 / max(c["G"] - 1, 1)))
            t_d = diff / se_d
            p_d, crit_d, _ = _t_sf(t_d, df_w)
            print(f"    L3-L1 差值 = {diff:+.2f}pp  se={se_d:.2f}  "
                  f"Welch t={t_d:+.3f} df={df_w:.1f} p={p_d:.4f}")
            print(f"    95%CI = [{diff - crit_d * se_d:+.2f},"
                  f"{diff + crit_d * se_d:+.2f}]pp")

    # ---- (A) 跨题加权回归斜率 ----
    pts = [(float(v["level"]), (v["fix"] - v["brk"]) / v["n"] * 100.0,
            float(v["n"]))
           for v in per_q.values() if v["n"] > 0]
    print("\n  ── (A) 跨题 level→净差率 回归斜率 ──")
    for wt, lab in ((True, "加权(w=题内观测数)"), (False, "不加权")):
        r = weighted_slope(pts, weighted=wt)
        if not r:
            continue
        tag = "" if r["exact"] else " [正态近似]"
        print(f"    {lab:22s} β={r['beta']:+.3f}pp/level "
              f"se={r['se']:.3f} t({r['df']})={r['t']:+.3f} "
              f"p={r['p']:.4f}{tag}")
        print(f"    {'':22s} 95%CI=[{r['lo']:+.3f},{r['hi']:+.3f}]"
              f"  {'覆盖0' if r['lo'] <= 0 <= r['hi'] else '排除0'}")

    print("\n" + "=" * 78)
    print("  与原 Cochran-Armitage (z=-6.62) 的对比")
    print("=" * 78)
    print("  原检验：独立单位 = 不一致对，标称 n 大 -> z=-6.62, p<1e-10")
    print("  本检验：独立单位 = 题目")
    print("  若本检验仍显著 -> 趋势比 L3 单层稳健，主线应挂趋势而非 L3")
    print("  若本检验也不显著 -> 两者都只能表述为「在这批观测中」")


if __name__ == "__main__":
    main()
