#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：`think=False` 下 `qwen3:4b` 的内联思维会不会骗过弃答判定。

════════════════════════════════════════════════════════════════════
风险在哪
════════════════════════════════════════════════════════════════════
`qwen3:4b` 与 `qwen3:4b-instruct-2507-q8_0` **不是同一个模型**：

    qwen3:4b-instruct-2507-q8_0   4.28 GB   instruct 版，完全不思考
    qwen3:4b                      2.50 GB   原始版，**会思考**

它对 `think=False` 的反应和别的模型不一样：思维链不走 `thinking`
字段，而是**内联写进 content**（带着 `<think>` 标签），实测 1801 字。
这带来两个具体风险，都会凭空制造假数据：

风险一：`answer` 字段被截断（run_multihop_eval.py:1110 截 2000 字）
    1801 字已经吃掉 90% 的额度。提示词更长或题目更绕时会超，
    而短答案在**末尾** —— 一截就把 `Answer:` 行切掉，
    严格判分退化成全文匹配。

风险二：弃答判定被内联思维骗过（`_is_abstain`，:1140-1154）
    该函数在抽不到 `Answer:` 行时回退到 `answer[-200:]`，
    匹配"无法确定/无法回答/不确定/无法得出/未能确定/无法从证据"。
    而内联思维里出现这些措辞是**非常自然**的 ——
    模型完全可能一边写"单看 doc3 无法确定，但结合 doc7……"
    一边最终给出正确答案。被判成弃答就等于凭空抬高弃答率。

本探针用多道题实测这两条，而不是靠推断。
"""
from __future__ import annotations

import json
import time
import urllib.request

HOST = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"
NUM_PREDICT = 4000
TRUNCATE_AT = 2000            # 与 run_multihop_eval.py:1110 一致

# 评测里判弃答用的关键词（与 _is_abstain 保持一致）
ABSTAIN_KEYS = ("无法确定", "无法回答", "不确定", "无法得出",
                "未能确定", "无法从证据")

_FILLER = "该条证据描述了一个与问题相关的背景事实，" * 12

# 刻意挑容易诱发"先否定后肯定"推理的题型：证据分散、需要排除干扰项
CASES: list[tuple[str, str]] = [
    ("跨文档算术",
     "doc13: 研究院 2021 年报告显示样本量为 1874，第 3 节指出 2022 年"
     "修订为 1903。\n问题：2022 年修订后的样本量减去 1874 等于多少？"),
    ("需排除干扰项",
     "doc13: A 公司 2019 年营收 42 亿。\n"
     "doc14: B 公司 2019 年营收 58 亿。\n"
     "doc15: 题目所问的「该公司」指 doc14 中的 B 公司。\n"
     "问题：该公司 2019 年营收是多少？"),
    ("证据确实不足（应当弃答）",
     "doc13: 这份报告讨论了气候模型的若干参数设定。\n"
     "问题：该报告第 7 章的作者是谁？"),
]


def build_prompt(evidence: str) -> str:
    docs = "\n".join(f"doc{i}: {_FILLER}" for i in range(1, 13))
    return (f"根据下面证据回答问题，最后一行必须严格是 `Answer: <答案>`。\n"
            f"若确实无法从证据中得出答案，写 `Answer: 无法确定`。\n\n"
            f"证据：\n{docs}\n{evidence}")


def ask(prompt: str, think: bool | None) -> dict:
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_ctx": 32768, "num_predict": NUM_PREDICT}}
    if think is not None:
        body["think"] = think
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(
        urllib.request.Request(HOST, json.dumps(body).encode(),
                               {"Content-Type": "application/json"}),
        timeout=900).read())
    return {"content": r["message"].get("content", ""),
            "thinking": r["message"].get("thinking", ""),
            "eval_count": r.get("eval_count", 0),
            "elapsed": time.time() - t0}


def last_answer(text: str) -> str | None:
    i = text.rfind("Answer:")
    if i < 0:
        return None
    rest = text[i + len("Answer:"):].strip()
    return rest.splitlines()[0].strip() if rest else ""


def main() -> int:
    print(f"模型 {MODEL}  num_predict={NUM_PREDICT}  "
          f"answer 截断阈值={TRUNCATE_AT} 字")
    print("=" * 88)
    for name, ev in CASES:
        prompt = build_prompt(ev)
        print(f"── {name}（提示词 {len(prompt)} 字）")
        for think in (True, False):
            try:
                r = ask(prompt, think)
            except Exception as e:
                print(f"   think={str(think):<5} ❌ {str(e)[:55]}")
                continue
            c = r["content"]
            truncated = c[:TRUNCATE_AT]          # 模拟入库时的截断
            la_full = last_answer(c)
            la_trunc = last_answer(truncated)

            # 复刻 _is_abstain：有末行用末行，否则回退 answer[-200:]
            probe = la_trunc if la_trunc else truncated[-200:]
            judged_abstain = any(k in probe for k in ABSTAIN_KEYS)
            # 内联思维里是否藏有弃答关键词（风险二的直接证据）
            keys_in_body = [k for k in ABSTAIN_KEYS if k in truncated[-200:]]

            flags = []
            if len(c) > TRUNCATE_AT:
                flags.append(f"⚠️ 超截断({len(c)}字)")
            if la_full is not None and la_trunc is None:
                flags.append("🔴 截断切掉了末行")
            if judged_abstain and la_trunc not in (None, "") \
                    and not any(k in (la_trunc or "") for k in ABSTAIN_KEYS):
                flags.append("🔴 误判弃答")
            print(f"   think={str(think):<5} eval={r['eval_count']:>4} "
                  f"content={len(c):>5}字 thinking={len(r['thinking']):>5}字 "
                  f"{r['elapsed']:5.1f}s  末行={la_trunc!r:<14} "
                  f"判弃答={judged_abstain}"
                  + (f"  尾部含{keys_in_body}" if keys_in_body else "")
                  + ("  " + " ".join(flags) if flags else ""))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
