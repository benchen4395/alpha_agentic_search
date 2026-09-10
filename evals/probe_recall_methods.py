# -*- coding: utf-8 -*-
"""检索召回根因排查：为什么 90% 的题在段落里找不到 gold。

前置事实（`probe_abucket.py` 实测）：A 桶 40 题里 36 题（90%）
检索段落里**根本没有 gold**。所以瓶颈在召回，不在推理。

本脚本对同一批题并排跑 4 种检索方式，直接比"段落里有没有 gold"：

    ① 原始题干（现状）        —— 评测目前就是这么送的
    ② 规则改写 shorten_query  —— 去停用词/截断
    ③ LLM 改写 rewrite_query  —— 走本地模型重写
    ④ 强制联网 force_web      —— 绕过离线层直接打搜索引擎

⚠️ 这是**并排对照**，不是逐个试。逐个试会得到"改了以后好像好点"
这种没法归因的印象；并排跑同一批题才能算出每种方式的净增量，
并且能看出它们是不是在救同一批题（是的话叠加无意义）。

⚠️ 判据统一用 `has_gold`（宽松归一），只问"答案文本到没到过段落里"，
不掺判分器的严格规则 —— 这里要测的是召回，不是判分。
"""
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import load_bcz  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 25


def norm(s):
    return re.sub(r"[\s\-_·・,，.。'\"()（）\[\]【】]", "", (s or "").lower())


def has_gold(text, gold):
    if not text or not gold:
        return False
    t, g = norm(text), norm(gold)
    if g and g in t:
        return True
    for part in re.split(r"[/;；|]", gold):
        p = norm(part)
        if len(p) >= 2 and p in t:
            return True
    return False


def hop_text(x):
    return " ".join(f"{h.get('question','')} {h.get('answer','')}"
                    for h in (x.get("hop_facts") or []))


rows = json.loads((ROOT / "evals/out/bcz_v17_full289_x2.json").read_text())
abucket, seen = [], set()
for x in rows:
    if (x["arm"] != "agentloop" or x.get("err") or x.get("ok_strict")
            or x["cid"] in seen):
        continue
    if has_gold(x.get("answer") or "", x.get("gold") or ""):
        continue
    if has_gold(hop_text(x), x.get("gold") or ""):
        continue
    seen.add(x["cid"])
    abucket.append(x)

random.Random(42).shuffle(abucket)
sample = abucket[:N]
qmap = {c.cid: c.question for c in load_bcz()}
print(f"A 桶 {len(abucket)} 题，取前 {len(sample)} 题做 4 路对照\n")

r = LayeredRetriever(qa_cache=None, enable_l3=False)
r.warmup(verbose=False)

from src.pipeline.query_rewriter import (  # noqa: E402
    query_rewrite_route, shorten_query,
)

METHODS = ["①原始", "②规则改写", "③LLM改写", "④强制联网"]
hit = {m: 0 for m in METHODS}
cost = {m: 0.0 for m in METHODS}
detail = []

for i, x in enumerate(sample, 1):
    q, gold = qmap.get(x["cid"], ""), x.get("gold") or ""
    if not q:
        continue
    got = {}
    for m in METHODS:
        t0 = time.perf_counter()
        try:
            if m == "①原始":
                res = r.retrieve(q)
            elif m == "②规则改写":
                res = r.retrieve(shorten_query(q), route_query=q)
            elif m == "③LLM改写":
                rq = query_rewrite_route(q, rewrite_type=2) or q
                res = r.retrieve(rq, route_query=q)
            else:
                res = r.retrieve(q, force_web=True)
            txt = " ".join(getattr(p, "text", "") or "" for p in res.passages)
            h = has_gold(txt, gold)
        except Exception as e:
            print(f"    [{m}] 异常 {type(e).__name__}: {str(e)[:50]}")
            h = False
        cost[m] += time.perf_counter() - t0
        got[m] = h
        if h:
            hit[m] += 1
    detail.append((x["cid"], gold, got))
    flags = " ".join(f"{m}{'✓' if got[m] else '✗'}" for m in METHODS)
    print(f"  [{i:>2}/{len(sample)}] {x['cid']} gold={gold[:14]:<14} {flags}")

n = len(detail)
print()
print("=" * 82)
print(f"召回率对比（判据：检索段落里是否出现 gold），n={n}")
print("=" * 82)
print(f"\n{'方式':<14}{'命中':>8}{'召回率':>10}{'相对①':>10}{'平均耗时':>12}")
base_hit = hit["①原始"]
for m in METHODS:
    print(f"{m:<14}{hit[m]:>8}{hit[m]/max(n,1)*100:>9.1f}%"
          f"{(hit[m]-base_hit)/max(n,1)*100:>+9.1f}pp{cost[m]/max(n,1):>11.1f}s")

print()
print("=" * 82)
print("★ 这些方式是不是在救同一批题？（决定能不能叠加）")
print("=" * 82)
for m in METHODS[1:]:
    only = [c for c, g, d in detail if d[m] and not d["①原始"]]
    lost = [c for c, g, d in detail if d["①原始"] and not d[m]]
    print(f"  {m:<12} 救回 {len(only):>2} 题  弄坏 {len(lost):>2} 题  "
          f"净 {len(only)-len(lost):+d}")
    if only:
        print(f"               救回: {only[:6]}")

union = sum(1 for c, g, d in detail if any(d[m] for m in METHODS))
print(f"\n  四路取并集: {union}/{n} ({union/max(n,1)*100:.1f}%)")
print(f"  → 即使把所有方式都上，召回率上限也只有 {union/max(n,1)*100:.1f}%")
print(f"    剩下 {n-union} 题（{(n-union)/max(n,1)*100:.1f}%）"
      "四种方式全都找不到。")
