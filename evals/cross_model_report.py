#!/usr/bin/env python3
"""跨模型 McNemar 汇总报告。

读取多个结果文件（每个对应一个模型），对每个模型单独做
baseline vs agentloop 的 McNemar 检验，再做一个汇总混合检验。

用法:
    python evals/cross_model_report.py evals/out/multimodel/

会自动扫描目录里所有 *.json 文件，按 tag 字段分组。
"""
from __future__ import annotations

import json
import os
import sys
from math import comb
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确双侧 p 值（binomial(b+c, b) × 2）。"""
    n = b + c
    if n == 0:
        return 1.0
    p = 0.0
    smaller = min(b, c)
    for k in range(smaller + 1):
        p += comb(n, k) * (0.5 ** n)
    return min(2 * p, 1.0)


def analyze_model(rows: list[dict], model_name: str) -> dict:
    """给定一个模型的所有行，计算两臂准确率和 McNemar。"""
    ok: dict[str, dict[str, list]] = {"baseline": {}, "agentloop": {}}
    errs: dict[str, int] = {"baseline": 0, "agentloop": 0}
    blanks: dict[str, int] = {"baseline": 0, "agentloop": 0}

    for r in rows:
        arm = r.get("arm", "")
        if arm not in ok:
            continue
        cid = r["cid"]
        if r.get("err"):
            errs[arm] += 1
            continue
        if r.get("blank"):
            blanks[arm] += 1
            continue
        if cid not in ok[arm]:
            ok[arm][cid] = []
        ok[arm][cid].append(1 if r.get("ok_strict", r.get("ok", False)) else 0)

    # Pair up by cid
    common = set(ok["baseline"]) & set(ok["agentloop"])
    win_base = 0   # BL correct, AL wrong
    win_loop = 0   # AL correct, BL wrong
    both_ok = 0
    both_wrong = 0
    for cid in common:
        # average across repeats
        b = sum(ok["baseline"][cid]) / len(ok["baseline"][cid]) >= 0.5
        a = sum(ok["agentloop"][cid]) / len(ok["agentloop"][cid]) >= 0.5
        if b and a:
            both_ok += 1
        elif b and not a:
            win_base += 1
        elif not b and a:
            win_loop += 1
        else:
            both_wrong += 1

    p = mcnemar_exact(win_base, win_loop)
    n = len(common)
    bl_acc = (both_ok + win_base) / n * 100 if n else 0.0
    al_acc = (both_ok + win_loop) / n * 100 if n else 0.0
    net = win_loop - win_base

    return {
        "model": model_name,
        "n_pairs": n,
        "bl_acc": bl_acc,
        "al_acc": al_acc,
        "net": net,
        "win_loop": win_loop,
        "win_base": win_base,
        "p": p,
        "errs_bl": errs["baseline"],
        "errs_al": errs["agentloop"],
        "blanks_bl": blanks["baseline"],
        "blanks_al": blanks["agentloop"],
    }


def pooled_mcnemar(per_model: list[dict]) -> dict:
    """把多个模型的 b、c 汇总做一次 pooled McNemar。"""
    total_b = sum(m["win_base"] for m in per_model)
    total_c = sum(m["win_loop"] for m in per_model)
    p = mcnemar_exact(total_b, total_c)
    return {"win_base": total_b, "win_loop": total_c,
            "net": total_c - total_b, "p": p}


def print_report(per_model: list[dict]) -> None:
    sig = "p<0.05"
    print()
    print("=" * 100)
    print(f"  {'模型':<24} {'配对题':<8} {'BL%':>6} {'AL%':>6} {'净差':>6}  {'loop赢':>6} {'BL赢':>6}  {'p值':>10}  {'结论':>12}  {'故障/空'}")
    print("=" * 100)
    for m in per_model:
        direction = "🔴 loop显著变差" if m["net"] < 0 and m["p"] < 0.05 \
               else "🟢 loop显著变好" if m["net"] > 0 and m["p"] < 0.05 \
               else "⚪ 无显著差异"
        fault = f"err={m['errs_bl']}/{m['errs_al']} blank={m['blanks_bl']}/{m['blanks_al']}"
        print(f"  {m['model']:<24} {m['n_pairs']:<8} "
              f"{m['bl_acc']:>6.1f} {m['al_acc']:>6.1f} "
              f"{m['net']:>+6}  {m['win_loop']:>6} {m['win_base']:>6}  "
              f"{m['p']:>10.4f}  {direction:<14}  {fault}")
    print("-" * 100)
    pl = pooled_mcnemar(per_model)
    pd_sig = " ← 显著" if pl["p"] < 0.05 else ""
    print(f"  {'【Pooled 汇总】':<24} {'':8} {'':6} {'':6} "
          f"{pl['net']:>+6}  {pl['win_loop']:>6} {pl['win_base']:>6}  "
          f"{pl['p']:>10.4f}{pd_sig}")
    print("=" * 100)
    print()
    print("解读：")
    print("  net>0 = agentloop 比 baseline 多答对的题数")
    print("  p<0.05 = McNemar 精确检验拒绝「两臂等效」零假设")
    print("  故障/空 = err 和 blank 计数（baseline/agentloop），这些行被排除在配对之外")
    print()
    # 与历史基准对比
    ref_model = "deepseek-v4-pro"
    ref = next((m for m in per_model if ref_model in m["model"]), None)
    if ref:
        print(f"  历史基准（{ref_model}）:")
        print(f"    GAIA v18 116题×4轮 → net=-22 p=0.0038（loop显著变差）")
        print(f"    本轮 {ref_model}: net={ref['net']:+d} p={ref['p']:.4f}")
        if ref["p"] < 0.05 and ref["net"] < 0:
            print("    ✅ 与历史结论一致")
        elif ref["p"] >= 0.05:
            print("    ⚠️  本轮未达显著（检查题数和重复轮数是否足够）")


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python evals/cross_model_report.py <dir_or_file> [<file2> ...]")
        return 1

    # 作废数据：搜索 API 已变更，与当前跑次不可比，必须排除。
    #
    # 【为什么要在代码里硬挡】`gaia_v18_full116_x4.json` 是历史跑次，
    # 用的是**旧搜索后端**（模型相同，但检索质量与延迟差 4 倍）。它是
    # 唯一跑出显著结果（net=-22, p=0.0038）的文件 —— 恰恰因为显著，
    # 一旦被误并进报表就会直接改变论文结论，而且方向是"看起来更漂亮"
    # 的那一侧，极难被察觉。
    #
    # 它还有个隐患：`tag` 字段为空（跑在 --model 参数存在之前），
    # 按 tag 分组时会落进一个无名组，看上去像是某次正常跑次。
    # 详见 evals/DATA_PROVENANCE.md
    _STALE = {"gaia_v18_full116_x4.json"}

    # 收集所有 JSON 文件
    paths: list[Path] = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
        elif p.exists():
            paths.append(p)
        else:
            print(f"[warn] 找不到 {arg}", file=sys.stderr)

    _dropped = [p for p in paths if p.name in _STALE]
    for p in _dropped:
        print(f"[skip] 已排除作废数据 {p.name}"
              f"（搜索 API 变更，见 evals/DATA_PROVENANCE.md）",
              file=sys.stderr)
    paths = [p for p in paths if p.name not in _STALE]

    if not paths:
        print("没有找到任何 JSON 文件")
        return 1

    # 合并所有行，按 tag 分组
    all_rows: list[dict] = []
    for p in paths:
        try:
            rows = json.loads(p.read_text())
            all_rows.extend(rows)
            print(f"[load] {p.name}: {len(rows)} 行")
        except Exception as e:
            print(f"[warn] 解析失败 {p.name}: {e}", file=sys.stderr)

    if not all_rows:
        print("没有可分析的行")
        return 1

    # 按 tag 分组；无 tag 的按文件名分组
    groups: dict[str, list[dict]] = {}
    for r in all_rows:
        tag = r.get("tag") or r.get("model_tag") or "unknown"
        groups.setdefault(tag, []).append(r)

    per_model = []
    for tag, rows in sorted(groups.items()):
        bl = [r for r in rows if r.get("arm") == "baseline"]
        al = [r for r in rows if r.get("arm") == "agentloop"]
        print(f"  [{tag}] baseline={len(bl)} agentloop={len(al)}")
        if bl and al:
            per_model.append(analyze_model(rows, tag))
        else:
            print(f"    ⚠️  跳过（缺少一个臂）")

    if per_model:
        print_report(per_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
