# -*- coding: utf-8 -*-
"""探针：A 桶（正文与蒸馏事实里都没出现 gold）到底是不是"没检索到"。

⚠️ 为什么必须单独做这个探针
v17 的结果文件**没有存检索到的段落原文**（字段里只有 answer /
hop_facts / cov_final）。所以 `stage_attribution.py` 里的 A 桶
其实混了两种完全不同的情况：

    A1 检索里根本没有 gold      → 真·检索瓶颈，该去改检索
    A2 检索里有 gold，模型没用  → 推理瓶颈，改检索毫无用处

这两者的处置方向完全相反，而光看结果文件**无法区分**。
直接拿 A 桶的 61.9% 去说"瓶颈在检索"，就是又一次拿没有依据的
数字下结论 —— 正是这轮反复踩的坑。

所以这里重新跑一次检索（只检索、不作答，便宜），
直接看 gold 在不在召回的段落里。
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import load_bcz  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40

rows = json.loads((ROOT / "evals/out/bcz_v17_full289_x2.json").read_text())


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


# 取 agentloop 的 A 桶：答错、正文无 gold、蒸馏事实无 gold
abucket = [x for x in rows
           if x["arm"] == "agentloop" and not x.get("err")
           and not x.get("ok_strict")
           and not has_gold(x.get("answer") or "", x.get("gold") or "")
           and not has_gold(hop_text(x), x.get("gold") or "")]
# 同一 cid 两轮都在 A 桶时只取一次
seen, uniq = set(), []
for x in abucket:
    if x["cid"] in seen:
        continue
    seen.add(x["cid"])
    uniq.append(x)

print(f"A 桶去重后 {len(uniq)} 题，随机抽 {N} 题做检索探针")
random.Random(42).shuffle(uniq)
sample = uniq[:N]

qmap = {c.cid: c.question for c in load_bcz()}
r = LayeredRetriever(qa_cache=None, enable_l3=False)
r.warmup(verbose=False)

hit = miss = 0
hits, misses = [], []
for i, x in enumerate(sample, 1):
    q = qmap.get(x["cid"], "")
    if not q:
        continue
    try:
        res = r.retrieve(q)
        txt = " ".join(getattr(p, "text", "") or "" for p in res.passages)
    except Exception as e:
        print(f"  [{i}] {x['cid']} 检索异常 {type(e).__name__}")
        continue
    if has_gold(txt, x.get("gold") or ""):
        hit += 1
        hits.append((x["cid"], x.get("gold")))
    else:
        miss += 1
        misses.append((x["cid"], x.get("gold")))
    if i % 10 == 0:
        print(f"  ...{i}/{len(sample)}  段落含gold {hit} / 不含 {miss}")

tot = hit + miss
print()
print("=" * 78)
print("A 桶归因结果")
print("=" * 78)
print(f"  样本 {tot} 题")
print(f"  A2 检索段落里**有** gold，模型没用上 : {hit:>3} ({hit/max(tot,1)*100:.1f}%)")
print(f"  A1 检索段落里**没有** gold（真没找到）: {miss:>3} "
      f"({miss/max(tot,1)*100:.1f}%)")
print()
if tot:
    if hit / tot >= 0.3:
        print("  → A 桶里有相当比例是**检索到了但没用上**，"
              "「瓶颈在检索」这个说法站不住。")
    else:
        print("  → A 桶绝大多数确实是**没检索到**，瓶颈确实在检索侧。")
print(f"\n  有gold样例: {hits[:6]}")
print(f"  无gold样例: {misses[:6]}")
