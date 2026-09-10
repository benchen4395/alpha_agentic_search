# -*- coding: utf-8 -*-
"""定位「证据够却答错」发生在哪个环节。

v17 测出一个反常事实：agentloop 的 cov_final（0.412）**高于** baseline
（0.383），也就是多跳**确实**把证据找得更全了，但准确率没跟着涨
（15.0% vs 13.9%，p=0.488 读不出）。

那么增量证据是在哪一步丢掉的？把作答链路拆成三段，逐段查：

    检索 → [段落里有没有 gold] → 推理 → [正文里有没有 gold] → 抽取 → 短答案

据此把每一次失败归到唯一一个环节：
  A. 检索失败    正文里没有 gold，loop 也没蒸馏出 gold  → 真的没找到
  B. 推理失败    loop 蒸馏出了 gold，但正文里没有       → 找到了却没用
  C. 抽取失败    正文里有 gold，但短答案不对            → 用了却没答出来
  D. 弃答        明确说"无法确定"

C 和 B 都是**证据够但答错**，且都不该靠"多找证据"来治。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

from evals.datasets import judge  # noqa: E402

rows = json.loads((ROOT / "evals/out/bcz_v17_full289_x2.json").read_text())
ok = [x for x in rows if not x.get("err")]


def norm(s: str) -> str:
    """判"文本里有没有出现 gold"用的宽松归一。

    ⚠️ 这里刻意比 `judge(strict=True)` 宽松：目的不是判分，而是判
    「这条信息**到没到过**这一层」。漏判会把推理/抽取失败误算成
    检索失败，正好会把结论推向"该多找证据"——那个已被证伪的方向。
    """
    return re.sub(r"[\s\-_·・,，.。'\"()（）\[\]【】]", "", (s or "").lower())


def has_gold(text: str, gold: str) -> bool:
    if not text or not gold:
        return False
    t, g = norm(text), norm(gold)
    if g and g in t:
        return True
    # gold 含多个候选（BCZ 里用 / 或 ； 分隔）时，命中任一即可
    for part in re.split(r"[/;；|]", gold):
        p = norm(part)
        if len(p) >= 2 and p in t:
            return True
    return False


def is_abstain(x) -> bool:
    if x.get("blank"):
        return True
    s = (x.get("final_answer") or "").strip() or (x.get("answer") or "")[-200:]
    return any(k in s for k in ("无法确定", "无法回答", "不确定", "无法得出",
                                "未能确定", "无法从证据"))


def hop_text(x) -> str:
    """loop 逐跳蒸馏出的事实拼成一段（baseline 恒为空）。"""
    return " ".join(f"{h.get('question','')} {h.get('answer','')}"
                    for h in (x.get("hop_facts") or []))


def stage(x) -> str:
    gold = x.get("gold") or ""
    body = x.get("answer") or ""
    if x.get("ok_strict"):
        return "答对"
    in_body = has_gold(body, gold)
    in_hops = has_gold(hop_text(x), gold)
    if in_body:
        return "C.抽取失败"          # 正文写出来了，短答案没抽对
    if in_hops:
        return "B.推理失败"          # loop 蒸馏出了，正文没用上
    if is_abstain(x):
        return "D.弃答"
    return "A.检索失败"              # 哪一层都没有 gold


print("=" * 86)
print("失败环节归因（v17，552 有效配对 × 2 臂）")
print("=" * 86)
ORDER = ["答对", "C.抽取失败", "B.推理失败", "D.弃答", "A.检索失败"]
print(f"\n{'arm':<12}" + "".join(f"{s:>13}" for s in ORDER) + f"{'合计':>7}")
tally = {}
for a in ("baseline", "agentloop"):
    s = [x for x in ok if x["arm"] == a]
    c = {k: 0 for k in ORDER}
    for x in s:
        c[stage(x)] += 1
    tally[a] = c
    print(f"{a:<12}" + "".join(f"{c[k]:>6}({c[k]/len(s)*100:4.1f}%)"
                               for k in ORDER) + f"{len(s):>7}")

print()
print("=" * 86)
print("★ 关键问题：loop 多找到的证据，卡在哪一层？")
print("=" * 86)
b, g = tally["baseline"], tally["agentloop"]
nb = sum(b.values())
ng = sum(g.values())
print(f"\n{'环节':<14}{'baseline':>12}{'agentloop':>12}{'差值':>12}")
for k in ORDER:
    d = g[k] / ng * 100 - b[k] / nb * 100
    print(f"{k:<14}{b[k]/nb*100:>11.1f}%{g[k]/ng*100:>11.1f}%{d:>+11.1f}pp")

print()
print("=" * 86)
print("★ 只看 agentloop：它蒸馏出了 gold 的那些题，最后怎么样了")
print("=" * 86)
al = [x for x in ok if x["arm"] == "agentloop"]
withg = [x for x in al if has_gold(hop_text(x), x.get("gold") or "")]
print(f"\n  loop 在中间步骤里**蒸馏出过 gold** 的题: {len(withg)} / {len(al)}"
      f" ({len(withg)/len(al)*100:.1f}%)")
if withg:
    d = {"答对": 0, "正文有gold但没抽对": 0, "弃答": 0, "正文丢了gold": 0}
    for x in withg:
        if x.get("ok_strict"):
            d["答对"] += 1
        elif has_gold(x.get("answer") or "", x.get("gold") or ""):
            d["正文有gold但没抽对"] += 1
        elif is_abstain(x):
            d["弃答"] += 1
        else:
            d["正文丢了gold"] += 1
    for k, v in d.items():
        print(f"     {k:<22}{v:>5}  ({v/len(withg)*100:5.1f}%)")
    lost = d["弃答"] + d["正文丢了gold"] + d["正文有gold但没抽对"]
    print(f"\n  → 已经找到答案却没兑现的: {lost} 题 "
          f"({lost/len(al)*100:.1f}% 的 agentloop 样本)")
    print(f"     这是**上限**：把这部分全部救回，准确率可到 "
          f"{(d['答对']+lost)/len(al)*100:.1f}%"
          f"（当前 {d['答对']/len(al)*100:.1f}%）")
