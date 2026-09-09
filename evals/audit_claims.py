# -*- coding: utf-8 -*-
"""用校准后的 MDE 重审全部历史结论。

判据：题内配对 McNemar（唯一有分辨力的口径）+ 剔除调用失败。
对每条历史声明给出「站得住 / 读不出 / 已推翻」。
"""
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search/evals/out")
sys.path.insert(0, "/Users/chenben.cb/Downloads/alpha_agentic_search")

Z = 2.80


def mcnemar(rows, a, b):
    """题内配对：同 (rep, cid) 上 a vs b。剔除任一臂失败的对。"""
    win = lose = npair = 0
    reps = {x.get("rep", 1) for x in rows}
    for rp in reps:
        idx = {(x["cid"], x["arm"]): x for x in rows
               if x.get("rep", 1) == rp}
        for cid in {c for c, _ in idx}:
            xa, xb = idx.get((cid, a)), idx.get((cid, b))
            if not xa or not xb or xa.get("err") or xb.get("err"):
                continue
            npair += 1
            oa = bool(xa.get("ok_strict", xa.get("ok")))
            ob = bool(xb.get("ok_strict", xb.get("ok")))
            if oa and not ob:
                win += 1
            elif ob and not oa:
                lose += 1
    nd = win + lose
    k = min(win, lose)
    p = (min(1.0, 2 * sum(comb(nd, i) for i in range(k + 1)) / 2 ** nd)
         if nd else 1.0)
    mde = Z * (nd ** 0.5) / 2 / max(npair, 1) * 100
    return win, lose, nd, p, mde, npair


def abstain(x):
    if x.get("blank"):
        return True
    s = (x.get("final_answer") or "").strip() or (x.get("answer") or "")[-200:]
    return any(k in s for k in ("无法确定", "无法回答", "不确定", "无法得出",
                                "未能确定", "无法从证据"))


def mcnemar_abst(rows, a, b):
    """弃答率的题内配对：a 弃答而 b 不弃答记一次。"""
    win = lose = npair = 0
    for rp in {x.get("rep", 1) for x in rows}:
        idx = {(x["cid"], x["arm"]): x for x in rows
               if x.get("rep", 1) == rp}
        for cid in {c for c, _ in idx}:
            xa, xb = idx.get((cid, a)), idx.get((cid, b))
            if not xa or not xb or xa.get("err") or xb.get("err"):
                continue
            npair += 1
            aa, ab = abstain(xa), abstain(xb)
            if aa and not ab:
                win += 1
            elif ab and not aa:
                lose += 1
    nd = win + lose
    k = min(win, lose)
    p = (min(1.0, 2 * sum(comb(nd, i) for i in range(k + 1)) / 2 ** nd)
         if nd else 1.0)
    return win, lose, nd, p, npair


def verdict(p, nd):
    if nd == 0:
        return "无数据"
    return "✅站得住" if p < 0.05 else "❌读不出"


print("=" * 88)
print("用校准后的判据重审历史结论（题内配对 McNemar，剔除调用失败）")
print("=" * 88)

FILES = {
    "v14 (BCZ150 三臂)": "bcz_v14_full_150.json",
    "v15 (BCZ60 含notrace)": "bcz_v15_notrace_60.json",
    "v16 (BCZ60 3轮)": "bcz_v16_var3.json",
    "v17 (BCZ289 2轮)": "bcz_v17_full289_x2.json",
}
data = {}
for k, f in FILES.items():
    p = ROOT / f
    if p.exists():
        data[k] = json.loads(p.read_text())

print(f"\n{'数据集':<24}{'对比':<30}{'赢':>5}{'输':>5}{'净':>5}"
      f"{'n':>5}{'p':>8}{'MDE':>8}  判定")
print("-" * 88)

claims = []
for name, rows in data.items():
    arms = {x["arm"] for x in rows}
    for a, b in (("agentloop", "baseline"), ("suggest3", "baseline"),
                 ("agentloop", "agentloop_notrace")):
        if a not in arms or b not in arms:
            continue
        w, l, nd, p, mde, npair = mcnemar(rows, a, b)
        print(f"{name:<24}{f'{a} − {b}':<30}{w:>5}{l:>5}{w-l:>+5}"
              f"{nd:>5}{p:>8.3f}{mde:>7.1f}pp  {verdict(p, nd)}")
        claims.append((name, f"{a}−{b}", p, nd, mde))

print()
print("=" * 88)
print("★ 重点复核：我曾说「notrace 那条结论站得住」")
print("=" * 88)
v15 = data.get("v15 (BCZ60 含notrace)")
if v15:
    w, l, nd, p, mde, npair = mcnemar(v15, "agentloop", "agentloop_notrace")
    print(f"   准确率  agentloop vs notrace: 赢 {w} 输 {l} 净 {w-l:+d}  "
          f"n={nd}  p={p:.3f}  MDE={mde:.1f}pp  → {verdict(p, nd)}")
    wa, la, nda, pa, npa = mcnemar_abst(v15, "agentloop",
                                        "agentloop_notrace")
    print(f"   弃答率  agentloop 更弃答 {wa} 次 / notrace 更弃答 {la} 次  "
          f"n={nda}  p={pa:.4f}  → {verdict(pa, nda)}")
    print()
    print("   我此前的说法：「notrace 掉到 18% 是**同轮配对**比较，"
          "McNemar p=0.109，")
    print("    所以 <reasoning_trace> 确实有用、不该删」。")
    if p >= 0.05:
        print(f"   ⛔ 用准确率判：p={p:.3f} ≥ 0.05，**读不出**。"
              "「trace 提升准确率」这条不成立。")
    if pa < 0.05:
        print(f"   ✅ 用弃答率判：p={pa:.4f} < 0.05，**站得住**。"
              "trace 的真实作用是让模型**更倾向弃答**，")
        print("      而不是让它答得更对。这两件事我此前混为一谈了。")

print()
print("=" * 88)
print("★ 汇总：哪些历史声明经得起校准后的判据")
print("=" * 88)
sig = [c for c in claims if c[2] < 0.05]
print(f"   共检验 {len(claims)} 组臂间对比，"
      f"**{len(sig)} 组**达到 p<0.05。")
if not sig:
    print("   → 没有任何一组准确率对比达到显著。")
    print("   → 也就是说：**loop 至今没有任何一次在准确率上被证明优于"
          "baseline**，")
    print("      而它的成本是 6.3 倍 LLM 调用、2 倍延迟。")
mdes = [c[4] for c in claims if c[3] > 0]
if mdes:
    print(f"\n   当前样本量下的 MDE 区间：{min(mdes):.1f} ~ {max(mdes):.1f}pp")
    print(f"   要读出 2pp 的效应，需把题量放大约 "
          f"{(sum(mdes)/len(mdes)/2)**2:.1f} 倍")
