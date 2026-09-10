# -*- coding: utf-8 -*-
"""终极天花板：这些 gold 到底在不在我们的数据源里（用 gold 反查）。

前一个探针（probe_recall_methods）测出：76% 的题**四种检索方式全找不到**，
且改写 query 反而更差。这有两种根因，处置方向完全相反：

    根因甲：query 不好 → 答案在库里但没被召回 → 该修检索/改写
    根因乙：答案压根不在库里 → 再怎么改检索也没用 → 该换数据源

区分方法：**直接拿 gold 当 query 去检索**。如果连"拿答案去搜"都搜不到
包含答案的段落，那就是根因乙 —— 库里就没有。这是检索质量的**上界探针**：
它排除了一切 query 构造问题，只问"内容在不在"。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import load_bcz  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402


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

import random
random.Random(42).shuffle(abucket)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
sample = abucket[:N]
qmap = {c.cid: c.question for c in load_bcz()}

r = LayeredRetriever(qa_cache=None, enable_l3=False)
r.warmup(verbose=False)

print(f"用 gold 反查 {len(sample)} 题（检索质量上界探针）\n")
inlib = notin = 0
notin_list = []
for i, x in enumerate(sample, 1):
    gold = x.get("gold") or ""
    q = qmap.get(x["cid"], "")
    # 拿 gold 本身（外加题干里的核心名词兜底）去检索
    try:
        res = r.retrieve(gold, force_web=True)
        txt = " ".join(getattr(p, "text", "") or "" for p in res.passages)
    except Exception as e:
        print(f"  [{i}] {x['cid']} 异常 {type(e).__name__}")
        continue
    ok = has_gold(txt, gold)
    if ok:
        inlib += 1
    else:
        notin += 1
        notin_list.append((x["cid"], gold))
    print(f"  [{i:>2}/{len(sample)}] {x['cid']} gold={gold[:16]:<16} "
          f"{'库里有✓' if ok else '库里也没有✗'}")

n = inlib + notin
print()
print("=" * 78)
print("上界归因")
print("=" * 78)
print(f"  拿 gold 反查仍能命中（内容在库、是召回/query 问题）: "
      f"{inlib} ({inlib/max(n,1)*100:.1f}%)")
print(f"  拿 gold 反查也命中不了（内容压根不在数据源）      : "
      f"{notin} ({notin/max(n,1)*100:.1f}%)")
print()
if notin / max(n, 1) >= 0.5:
    print("  → 大头是**数据源里没有**。改 query / 改检索器**治不了**，")
    print("    唯一有效的方向是接入覆盖这些实体的数据源（联网搜索质量/新数据源）。")
else:
    print("  → 大头是**召回不到**。内容在库里，该修 query 改写 / 检索排序。")
print(f"\n  库里也没有的样例: {notin_list[:8]}")
