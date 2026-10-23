#!/usr/bin/env python3
"""噪声底定标分析：零注入多轮重复下，净差的运行间分布与 McNemar 实测假阳性率

用法：
    python3 evals/analyze_noise_floor.py --data evals/out/noise_floor/xxx.json

════════════════════════════════════════════════════════════════════
这个脚本回答什么
════════════════════════════════════════════════════════════════════
零注入条件下两臂**本应**没有系统差异（同模型、同题集、同检索栈），
所以每一轮测到的净差都是纯噪声的一次抽样。由此可得：

  ① 净差的运行间标准差 —— 即"多大的净差才配叫信号"
  ② McNemar 在纯噪声下的**实测**假阳性率 —— 若远高于名义 5%，
     则所有单轮 p 值都必须按此校正，并在 Limitations 披露

【为什么 McNemar 会偏乐观】它假设配对吸收了所有干扰变异。但两臂都是
随机系统（温度采样、检索非确定性、远端模型漂移实测达 9pp），同一题
在两臂上的随机性是**独立**的，不会相互抵消。配对只消掉了题目难度这
一项，消不掉执行随机性。

【触发这个实验的实测证据】stage-matched 两档（同题集同模型同种子，
注入量都近零）：
    p=0.01  net= +0  p=1.0000
    p=0.02  net=+13  p=0.0072
p=0.02 档总注入仅 5 次，即便全部翻转也只能解释 ±5 的净差。
且两档 fix 集合只重叠 5/17 —— 翻转的是不同的题。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_analyses import is_blank, is_correct, mcnemar_exact  # noqa: E402

ALPHA = 0.05


def per_rep_stats(rows: list[dict]) -> dict[int, dict]:
    """逐轮计算配对净差。

    必须按 rep 切分而不是整体汇总：汇总会把轮间波动平均掉，
    那恰恰是本实验**要测的量**。
    """
    g: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        if r.get("arm") in ("baseline", "agentloop"):
            g[(r.get("cid"), r.get("rep"))][r["arm"]] = r

    by_rep: dict[int, dict] = defaultdict(
        lambda: {"n": 0, "fix": 0, "brk": 0, "accB": 0, "accA": 0,
                 "blank": 0, "fixset": set()})
    for (cid, rep), v in g.items():
        if len(v) != 2:
            continue
        x, y = v["baseline"], v["agentloop"]
        d = by_rep[rep]
        if is_blank(x) or is_blank(y):
            d["blank"] += 1
            continue
        d["n"] += 1
        d["accB"] += int(is_correct(x))
        d["accA"] += int(is_correct(y))
        if is_correct(y) and not is_correct(x):
            d["fix"] += 1
            d["fixset"].add(cid)
        elif is_correct(x) and not is_correct(y):
            d["brk"] += 1
    return dict(by_rep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()

    path = Path(args.data)
    if not path.exists():
        print(f"❌ 找不到数据：{path}")
        return 1
    rows = json.loads(path.read_text())

    # 必须先确认这确实是零注入跑次。若残留了 FAULT_P，测出来的
    # 就不是噪声底而是注入效应 —— 而产出文件在结构上毫无区别。
    fs = path.with_suffix(".faultstats.json")
    if fs.exists():
        st = json.loads(fs.read_text())
        if st.get("hits_total", 0) > 0:
            print(f"❌ 这不是零注入跑次：hits_total={st['hits_total']}, "
                  f"p={st.get('fault_p')}。噪声底必须在 FAULT_P=0 下测。")
            return 1

    by_rep = per_rep_stats(rows)
    if len(by_rep) < 3:
        print(f"⚠️ 只有 {len(by_rep)} 轮，不足以估计分布（建议 ≥5 轮）")

    print("=" * 68)
    print("  噪声底定标：零注入逐轮净差")
    print("=" * 68)
    print(f"  {path.name}")
    print()
    print("  rep    n   fix  brk    net      p        BL%     AL%   blank")
    print("  " + "-" * 62)

    nets, pvals, sig = [], [], []
    for rep in sorted(by_rep):
        d = by_rep[rep]
        if d["n"] == 0:
            continue
        net = d["fix"] - d["brk"]
        p = mcnemar_exact(d["fix"], d["brk"])
        nets.append(net)
        pvals.append(p)
        mark = " *" if p < args.alpha else "  "
        if p < args.alpha:
            sig.append((rep, net, p))
        print(f"  {rep:>3} {d['n']:>5} {d['fix']:>5} {d['brk']:>4} "
              f"{net:>+6} {p:>8.4f}{mark} {100*d['accB']/d['n']:>6.1f} "
              f"{100*d['accA']/d['n']:>7.1f} {d['blank']:>6}")

    if len(nets) < 2:
        print("\n⚠️ 有效轮次不足，无法估计分布")
        return 0

    mean = statistics.mean(nets)
    sd = statistics.stdev(nets)
    print("  " + "-" * 62)
    print(f"  净差  均值 {mean:+.2f}   标准差 {sd:.2f}   "
          f"极差 [{min(nets):+d}, {max(nets):+d}]")

    print()
    print("=" * 68)
    print("  ① 多大的净差才算信号")
    print("=" * 68)
    # 零注入下真值为 0，所以噪声底直接用 ±1.96·SD 表示。
    # 不做 t 分布校正：轮次少时 t 更保守，但这里的目的是给一条
    # **下限**警戒线，用正态近似已足够传达量级。
    print(f"  纯噪声下净差的 95% 波动范围约 ±{1.96 * sd:.1f} 个计数")
    print(f"  → 单轮净差绝对值小于 {1.96 * sd:.0f} 时，不应解读为效应")
    print()
    print("  实测对照（stage-matched，注入量近零，本应落在噪声内）：")
    for tag, net, pv in (("p=0.01", 0, 1.0000), ("p=0.02", +13, 0.0072)):
        verdict = "噪声内" if abs(net) <= 1.96 * sd else "超出噪声底"
        print(f"    {tag}  net={net:+3d}  McNemar p={pv:.4f}   → {verdict}")

    print()
    print("=" * 68)
    print("  ② McNemar 的实测假阳性率")
    print("=" * 68)
    k = len(sig)
    tot = len(pvals)
    print(f"  {tot} 轮中有 {k} 轮 p<{args.alpha}  →  实测假阳性率 "
          f"{100*k/tot:.0f}%（名义 {100*args.alpha:.0f}%）")
    for rep, net, p in sig:
        print(f"    rep{rep}: net={net:+d}  p={p:.4f}  ← 纯噪声却显著")
    if k == 0:
        print("  ✅ 未观察到假阳性。但轮次少时这不构成'无问题'的证据 ——")
        print(f"     {tot} 轮下即便真实假阳性率为 20%，看到 0 次的概率仍有 "
              f"{0.8**tot*100:.0f}%。")
    elif k / tot > args.alpha * 2:
        print(f"  ⚠️ 实测假阳性率是名义值的 {k/tot/args.alpha:.1f} 倍。")
        print("     论文中所有单轮、单模型的 p 值都必须按此校正，")
        print("     并在 Limitations 明确披露配对无法吸收执行随机性。")

    print()
    print("=" * 68)
    print("  ③ 适用边界（必须写进论文，防止被过度引用）")
    print("=" * 68)
    print("  本噪声底仅适用于：单轮 / 单模型 / n≈100 量级的两臂对比。")
    print("  **不能**用来否掉 L3 的 net=-16：那是两个不同的问题 ——")
    print("  噪声底问「单次抽样能否产生这么大的差」，")
    print("  聚类检验问「本设计能否在题目层面解析这个差」。")
    print()
    print("  ⚠️ 2026-10-23 订正：此处原写「n=338 样本基础厚得多，且有")
    print("  Cochran-Armitage 趋势检验（z=-6.62）独立佐证」。两条都已失效：")
    print("    · n=338 的独立单位是「题目×基座×轮」，不是独立观测。")
    print("      题目聚类 t（G=17）给出 p=0.1071，CI=[-10.83,+1.17] 覆盖 0。")
    print("    · z=-6.62 同样基于不一致对；题目聚类后 β=-1.84 p=0.2903，")
    print("      置换检验 p=0.3012 —— 不能作为独立佐证。")
    print("  准确表述：L3 效应**方向**跨 6 个基座可复现（真实），")
    print("  但**显著性**主张不被题目层面的检验支持。")
    print("  详见 PAPER_PLAN.md §1.3 与 evals/trend_clustered.py。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
