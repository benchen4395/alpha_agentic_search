#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：`qwen3:4b`（原始版）在评测提示词下的行为。

════════════════════════════════════════════════════════════════════
为什么要单独探这个模型
════════════════════════════════════════════════════════════════════
它和已经在跑的 `qwen3:4b-instruct-2507-q8_0` **不是同一个模型**：

    qwen3:4b-instruct-2507-q8_0   4.28 GB   instruct 微调版，不思考
    qwen3:4b                      2.50 GB   原始版，**会思考**

在极简提示词（"1+1=? 只回答数字"）下两者都正常。但换成本仓库评测
实际使用的提示词格式（要求末行严格是 `Answer: <答案>`、证据不足时
回答 `Answer: 无法确定`）后，`qwen3:4b` 出现一个必须查清的现象：
`think=False` 时它的思维链看起来**泄漏进了 content**（开头是
"嗯，用户问…"）。

这个差异直接决定 `think` 该设成什么：

  * 若思考能正常终止并留下规范的 `Answer:` 末行 —— `think=True` 可用，
    且思维被隔离在 `thinking` 字段，不污染判分。
  * 若思考会吃光 `num_predict` 导致末行缺失 —— 必须 `think=False`，
    但要确认此时 content 里的"泄漏思维"仍能给出可解析的末行。

判分逻辑靠正则从 content 里抽 `Answer:` 末行（见 run_multihop_eval.py
的解析函数）。末行缺失 = 该行被判 blank，会直接抬高空答率、污染结论。
所以这里必须核对末行的存在性，而不只是看模型"答得像不像"。
"""
from __future__ import annotations

import json
import time
import urllib.request

HOST = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"

# 与评测一致的提示词格式：末行硬性要求 + 允许弃答
PROMPT = """根据下面证据回答问题，最后一行必须严格是 `Answer: <答案>`。
如果证据不足，就回答 `Answer: 无法确定`。

证据：
doc1: 珠穆朗玛峰的海拔为 8848.86 米。

问题：珠穆朗玛峰海拔多少米？"""


def ask(think: bool, num_predict: int = 4000) -> tuple[str, str, int, float]:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False,
        "options": {"num_ctx": 32768, "num_predict": num_predict},
    }
    if think is not None:
        body["think"] = think
    t0 = time.time()
    raw = urllib.request.urlopen(
        urllib.request.Request(HOST, json.dumps(body).encode(),
                               {"Content-Type": "application/json"}),
        timeout=600).read()
    r = json.loads(raw)
    return (r["message"].get("content", ""),
            r["message"].get("thinking", ""),
            r.get("eval_count", 0),
            time.time() - t0)


def last_answer_line(text: str) -> str | None:
    """复刻评测的解析口径：取最后一次出现的 `Answer:` 之后的内容。"""
    idx = text.rfind("Answer:")
    if idx < 0:
        return None
    return text[idx + len("Answer:"):].strip().splitlines()[0] if \
        text[idx + len("Answer:"):].strip() else ""


def main() -> int:
    for think in (False, True):
        c, tk, ec, el = ask(think)
        la = last_answer_line(c)
        print(f"═══ think={think}   eval={ec}  {el:.1f}s"
              f"  content={len(c)}字  thinking={len(tk)}字")
        print(f"    末行可解析 : {'✅ ' + repr(la) if la is not None else '❌ 缺 Answer: 末行'}")
        print(f"    content 尾部: {c[-120:]!r}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
