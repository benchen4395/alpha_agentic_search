#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：`qwen3:4b`（原始版）在**真实预算**下该设 think 还是不设。

════════════════════════════════════════════════════════════════════
为什么这个决策不能靠极简提示词来定
════════════════════════════════════════════════════════════════════
已确认的规律（见 models_config.py 与 llm_client.py 的大段注释）：
**思维链长度跟随预算，而不是题目难度**。也就是说，用
"1+1=?" 这种短提示词测出来的 token 消耗**不代表** GAIA 上的消耗 ——
提示词一变长、任务一变难，思维链就会自己撑到预算上限。

而 `max_tokens`（→ ollama `num_predict`）是 thinking + content 的
**共同**预算。一旦思维链吃满 4000，content 就是空的，末行
`Answer:` 连带消失 → 该题被判 blank → 凭空抬高空答率、污染结论。
这正是 `qwen3.5:4b` 踩过的坑（空答率 27~31%）。

所以本探针刻意构造：长证据（≈3000 字）+ 需要跨文档推理的问题，
让思维链有机会撑起来，再看两件事：

  1. `eval_count` 有没有顶到 4000（顶到 = 预算耗尽，content 会被截）
  2. content 里能不能抽到规范的 `Answer:` 末行（抽不到 = blank）

════════════════════════════════════════════════════════════════════
两个候选设置各有什么风险
════════════════════════════════════════════════════════════════════
  think=True   思维被隔离在 `thinking` 字段，content 干净、判分无歧义。
               但思维链吃光 4000 的风险最高 —— 实测一个平凡问题就要
               2254 tokens（56% 预算）。
  think=False  不向 thinking 路由，但该模型仍会把推理**内联写在
               content 里**（带着 `` 标签一路写），只是照样占预算。
               好处是实测那次的末行仍完好可解析。
"""
from __future__ import annotations

import json
import time
import urllib.request

HOST = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"
NUM_PREDICT = 4000        # 与 run_multihop_eval.py 的 MIN_SAFE_MAX_TOKENS 一致

# 构造一份长证据 + 需要跨文档推理的问题（模拟 GAIA L2/L3）
_EVIDENCE = "\n".join(
    f"doc{i}: " + "该条证据描述了一个与问题相关的背景事实，" * 12
    for i in range(1, 13))
_EVIDENCE += ("\ndoc13: 研究院 2021 年的内部报告显示，Pearson 相关系数为 0.42，"
              "样本量为 1874。该报告第 3 节指出样本量在 2022 年被修订为 1903。")
PROMPT = (f"根据下面证据回答问题，最后一行必须严格是 `Answer: <答案>`。\n"
          f"若确实无法从证据中得出答案，写 `Answer: 无法确定`。\n\n"
          f"证据：\n{_EVIDENCE}\n\n"
          f"问题：2022 年修订后的样本量减去 1874 等于多少？")


def ask(think: bool | None) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "options": {"num_ctx": 32768, "num_predict": NUM_PREDICT},
    }
    if think is not None:
        body["think"] = think
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(
        urllib.request.Request(HOST, json.dumps(body).encode(),
                               {"Content-Type": "application/json"}),
        timeout=900).read())
    return {
        "content": r["message"].get("content", ""),
        "thinking": r["message"].get("thinking", ""),
        "eval_count": r.get("eval_count", 0),
        "done_reason": r.get("done_reason", "?"),
        "elapsed": time.time() - t0,
    }


def last_answer(text: str) -> str | None:
    """复刻评测口径：取最后一次出现的 `Answer:` 之后那一行。"""
    i = text.rfind("Answer:")
    if i < 0:
        return None
    rest = text[i + len("Answer:"):].strip()
    return rest.splitlines()[0].strip() if rest else ""


def main() -> int:
    print(f"提示词长度 {len(PROMPT)} 字 / num_predict={NUM_PREDICT}")
    print("=" * 78)
    for think in (None, True, False):
        label = {None: "不传(默认开)", True: "think=True", False: "think=False"}[think]
        try:
            r = ask(think)
        except Exception as e:
            print(f"  {label:<14} ❌ {str(e)[:60]}")
            continue
        la = last_answer(r["content"])
        used = r["eval_count"] / NUM_PREDICT * 100
        exhausted = r["eval_count"] >= NUM_PREDICT - 5
        print(f"  {label:<14} eval={r['eval_count']:>5} ({used:4.0f}% 预算)"
              f"  thinking={len(r['thinking']):>5}字  content={len(r['content']):>5}字"
              f"  {r['elapsed']:6.1f}s  done={r['done_reason']}")
        print(f"  {'':<14} 末行: "
              f"{'✅ ' + repr(la) if la is not None else '❌ 抽不到 Answer: 行'}"
              f"{'   ⚠️ 预算耗尽' if exhausted else ''}")
        if think is False:
            # 内联思维会挤占 content，确认末行仍在最后
            print(f"  {'':<14} content 尾部: {r['content'][-90:]!r}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
