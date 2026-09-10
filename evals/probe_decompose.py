# -*- coding: utf-8 -*-
"""验证解决方案：BCZ 这类"混淆题干"必须**拆成子问题分别检索**。

════════════════════════════════════════════════════════════════════
两个探针已经把根因夹逼出来了
════════════════════════════════════════════════════════════════════
`probe_recall_methods.py`（n=25，A桶）
    ①原始题干  16.0%      ②规则改写 12.0%(-4.0)
    ③LLM改写    4.0%(-12) ④强制联网 16.0%(+0.0)
    四路并集仅 24% —— 76% 的题四种方式全找不到。

`probe_recall_ceiling.py`（同批题，拿 gold 当 query 反查）
    库里**有** 88%   库里没有 12%

合起来只有一个解释：**内容在库里，但整条题干作为 query 搜不到它。**
不是数据源不够，也不是搜索引擎不行。

为什么改写反而更差？因为 shorten/rewrite 都是"把一个 query 变成另一个
query"——而 BCZ 的题干是**多个约束的合取**：
    「某地名字始于唐代 ∧ 10公里外是另一处著名地理位置
     ∧ 史记记载始于战国 ∧ 两者同为世界文化遗产」
把它压缩只会丢约束，向量检索的语义中心仍然落在"综合描述"上，
而库里根本不存在一篇同时讲这四件事的文档。改写治不了合取。

正确做法是**分解 + 交集**：把合取拆成单约束子query 各自检索，
每个子query 都能命中真实文档，再由交集定位答案。
这正是 loop agent **本该**做的事 —— 而它现在没做对（见下）。

本脚本对同一批题比三种策略：
    A 原始整句            —— 现状
    B 子问题分别检索取并集  —— 本方案（LLM 拆解）
    C 当前 agentloop 的 subs —— 它实际发出的子query（从结果文件读）
C 是关键对照：若 B ≫ C，说明 loop 的分解**方向错了**，
而不是"分解这个思路没用"。
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import load_bcz  # noqa: E402
from src.core.llm_client import chat as llm_chat  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402

DECOMP_SYS = (
    "你是检索分解器。用户的问题由**多个独立约束**组合而成，"
    "整句直接搜索无法命中任何文档。\n"
    "请把它拆成 3~5 个**各自可独立检索**的短查询，每个只描述一个约束，"
    "且必须是搜索引擎上真实存在的说法（像人会去搜的词）。\n"
    "不要输出原句的压缩版，不要输出带多个条件的长句。\n"
    "严格只输出 JSON 数组：[\"查询1\", \"查询2\", ...]"
)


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
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
sample = abucket[:N]
qmap = {c.cid: c.question for c in load_bcz()}

r = LayeredRetriever(qa_cache=None, enable_l3=False)
r.warmup(verbose=False)

hitA = hitB = hitC = 0
nC = 0
print(f"分解检索验证，n={len(sample)}\n")

for i, x in enumerate(sample, 1):
    q, gold = qmap.get(x["cid"], ""), x.get("gold") or ""
    if not q:
        continue

    # A 原始整句
    try:
        txt = " ".join(getattr(p, "text", "") or ""
                       for p in r.retrieve(q).passages)
        a = has_gold(txt, gold)
    except Exception:
        a = False

    # B 子问题分别检索取并集
    b = False
    subs = []
    try:
        raw = llm_chat("summary", [
            {"role": "system", "content": DECOMP_SYS},
            {"role": "user", "content": q},
        ])
        m = re.search(r"\[.*\]", raw, re.S)
        subs = [str(s).strip() for s in json.loads(m.group(0))][:5] if m else []
    except Exception as e:
        print(f"     分解失败 {type(e).__name__}")
    for s in subs:
        if not s:
            continue
        try:
            t = " ".join(getattr(p, "text", "") or ""
                         for p in r.retrieve(s, route_query=q).passages)
        except Exception:
            continue
        if has_gold(t, gold):
            b = True
            break

    # C 当前 agentloop 实际发出的子 query
    c = None
    cur = [s for s in (x.get("subs") or []) if s]
    if cur:
        nC += 1
        c = False
        for s in cur[:5]:
            try:
                t = " ".join(getattr(p, "text", "") or ""
                             for p in r.retrieve(s, route_query=q).passages)
            except Exception:
                continue
            if has_gold(t, gold):
                c = True
                break

    hitA += a
    hitB += b
    hitC += bool(c)
    print(f"  [{i:>2}/{len(sample)}] {x['cid']} gold={gold[:14]:<14} "
          f"A{'✓' if a else '✗'} B{'✓' if b else '✗'} "
          f"C{'✓' if c else ('✗' if c is not None else '-')}")
    if subs:
        print(f"        新分解: {subs[:3]}")
    if cur:
        print(f"        loop的: {cur[:2]}")

n = len(sample)
print()
print("=" * 80)
print("召回率（检索段落里是否出现 gold）")
print("=" * 80)
print(f"  A 原始整句              {hitA:>3}/{n}  {hitA/max(n,1)*100:5.1f}%")
print(f"  B 子问题分解取并集       {hitB:>3}/{n}  {hitB/max(n,1)*100:5.1f}%"
      f"   相对A {(hitB-hitA)/max(n,1)*100:+.1f}pp")
print(f"  C 当前loop的子query     {hitC:>3}/{n}  {hitC/max(n,1)*100:5.1f}%"
      f"   相对A {(hitC-hitA)/max(n,1)*100:+.1f}pp  (有subs的{nC}题)")
print()
if hitB > hitA:
    print(f"  ✅ 分解有效：召回从 {hitA/max(n,1)*100:.1f}% 提到 "
          f"{hitB/max(n,1)*100:.1f}%")
if hitB > hitC:
    print(f"  ⚠️ 且明显优于当前 loop 的分解（{hitC/max(n,1)*100:.1f}%）")
    print("     → loop 的问题不是「不该分解」，而是「分解得不对」。")
