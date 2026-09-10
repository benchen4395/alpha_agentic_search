# -*- coding: utf-8 -*-
"""为什么"分解检索"救不了 BCZ —— 以及真正需要的机制是什么。

════════════════════════════════════════════════════════════════════
实测把我自己的方案否掉了
════════════════════════════════════════════════════════════════════
`probe_decompose.py`（n=20，A桶）：
    A 原始整句            15.0%
    B 子问题分解取并集      5.0%   (-10.0pp)
    C 当前 loop 的子query   5.0%   (-10.0pp)

我原以为"合取拆成单约束子query"能救，结果**比原句还差 10pp**。
这和 `probe_recall_methods` 的结论一致（规则改写 -4pp、LLM 改写 -12pp）：
**所有"把长 query 变短"的操作都在降低召回。**

════════════════════════════════════════════════════════════════════
看懂题目结构才明白为什么
════════════════════════════════════════════════════════════════════
    [BCZ-138] gold='泸沽湖'
    「某风景区位于两省交界区，其名字来源于某少数民族语言，
      所在地居住多个少数民族，该地区有一种独特的花。这个地方叫什么？」

拆出来的子 query 是「风景区 位于两省交界」「名字来源 少数民族语言」——
这些**不是**能定位实体的检索词，而是**属性描述**。搜索引擎拿它们只会
返回泛泛的科普页，命中率当然更低。原句至少还保留了全部约束的组合语义，
向量检索还能蹭到一点相关性。

真正的信息结构是：**answer 是唯一同时满足全部约束的实体**。
这是一个 constraint satisfaction 问题，不是 retrieval 问题。
人做这题也不是靠搜——是靠「两省交界 + 少数民族 + 湖」先想到候选
（泸沽湖 / 洱海 / …），再逐个验证约束。

所以正确的机制是 **generate-then-verify（候选生成 + 逐约束验证）**，
而不是 retrieve-more：
    ① 让 LLM 用**参数记忆**直接列出 5~10 个候选实体
       （模型知道"两省交界的少数民族风景区"有哪些，这是它的强项）
    ② 对每个候选，拿「候选名 + 约束」去检索**验证**
       （"泸沽湖 两省交界" 这种 query 搜索引擎命中率极高）
    ③ 选通过约束最多的候选

关键差异：把 query 从「描述→实体」（难，检索不擅长）
翻转成「实体+属性→验证」（易，检索最擅长）。
这也解释了为什么 loop agent 没用 —— 它每跳仍在做「描述→实体」，
只是描述换了个说法。

本脚本验证 ①+② 的召回上界：候选里是否包含 gold。
若包含率显著高于 15%，这个方向就成立。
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

CAND_SYS = (
    "你是实体候选生成器。用户描述了一个实体的多个特征，但没有直接说出它的名字。\n"
    "请根据你的知识，直接列出**最可能符合全部描述的 8 个具体实体名**。\n"
    "要求：\n"
    "1. 必须是具体的专有名词（地名/人名/作品名/公司名等），不要输出描述性短语；\n"
    "2. 按可能性从高到低排序；\n"
    "3. 即使不确定也要给满 8 个，宁可多猜；\n"
    "4. 严格只输出 JSON 数组：[\"名称1\", \"名称2\", ...]"
)


def norm(s):
    return re.sub(r"[\s\-_·・,，.。'\"()（）\[\]【】《》]", "", (s or "").lower())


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

in_cand = in_verify = 0
print(f"候选生成 + 验证检索，n={len(sample)}\n")

for i, x in enumerate(sample, 1):
    q, gold = qmap.get(x["cid"], ""), x.get("gold") or ""
    if not q:
        continue
    cands = []
    try:
        raw = llm_chat("summary", [
            {"role": "system", "content": CAND_SYS},
            {"role": "user", "content": q},
        ])
        m = re.search(r"\[.*\]", raw, re.S)
        cands = [str(s).strip() for s in json.loads(m.group(0))][:8] if m else []
    except Exception as e:
        print(f"     候选生成失败 {type(e).__name__}")

    # ① 候选里直接含 gold？（这是 generate 环节的召回）
    a = any(has_gold(c, gold) or has_gold(gold, c) for c in cands)
    in_cand += a

    # ② 拿「候选 + 原问题关键词」检索，段落里出现 gold？（verify 环节）
    b = False
    for c in cands[:4]:
        if not c:
            continue
        try:
            t = " ".join(getattr(p, "text", "") or ""
                         for p in r.retrieve(f"{c} {q[:40]}",
                                             route_query=q).passages)
        except Exception:
            continue
        if has_gold(t, gold):
            b = True
            break
    in_verify += b

    print(f"  [{i:>2}/{len(sample)}] {x['cid']} gold={gold[:14]:<14} "
          f"候选含{'✓' if a else '✗'} 验证检索{'✓' if b else '✗'}")
    print(f"        候选: {cands[:5]}")

n = len(sample)
print()
print("=" * 80)
print("generate-then-verify 召回上界")
print("=" * 80)
print(f"  ① 候选列表里直接包含 gold : {in_cand:>3}/{n}  "
      f"{in_cand/max(n,1)*100:5.1f}%")
print(f"  ② 候选+约束检索命中 gold  : {in_verify:>3}/{n}  "
      f"{in_verify/max(n,1)*100:5.1f}%")
union = in_cand or in_verify
print(f"\n  对照（前面实测）: 原句 15.0%  分解 5.0%  改写 4~12%")
print()
if in_cand / max(n, 1) > 0.15:
    print(f"  ✅ 候选生成召回 {in_cand/max(n,1)*100:.1f}% > 原句 15.0%，")
    print("     方向成立：模型的**参数记忆**比检索更能定位这类混淆实体。")
else:
    print(f"  ❌ 候选生成召回 {in_cand/max(n,1)*100:.1f}% 未超过原句 15.0%，")
    print("     这条路也不行。BCZ 这批题可能确实超出当前模型+检索的能力。")
