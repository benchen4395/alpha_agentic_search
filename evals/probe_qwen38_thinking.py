#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：TokenVerse 认不认 `thinking={"type":"disabled"}`。

════════════════════════════════════════════════════════════════════
为什么这个决策重要
════════════════════════════════════════════════════════════════════
实测 `qwen3.8-flash` 是思考模型，且思维链**极长**（8704~11258 字），
远超 `max_tokens=4000` 的预算。而 `max_tokens` 是 thinking + content 的
**共同**预算，所以几乎每次 summary 调用都会：

    finish='length' → content ''  → 触发 llm_client 的三级补救链

补救链第 2 级正是 `thinking={'type':'disabled'}`（见 llm_client.py:620），
能把答案救回来。但补救是**事后**的，代价有两个：

  1. 每次补救 = 多跑一轮推理，summary 耗时翻倍。
  2. **agentloop 的暴露面是 baseline 的 7 倍**。补救链只挂在 summary
     阶段，而 agentloop 另有 planner / search_agent / verifier /
     update_agent / summary_extract 五个调用点。若这些点也顶到预算墙，
     每调用一次的失败概率会被调用次数比（~7×）放大 —— 这正是
     DATA_PROVENANCE.md 里记录的那类错误：一个与"多跳推理好不好"
     无关的技术缺陷，会因为调用次数不对称而**单独打击 agentloop**。

所以更稳的做法是把"关思维链"从**补救**改成**预设**：在 stage 配置里
直接带上 `thinking={'type':'disabled'}`，让第一次调用就不产生思维链。
这与 `qwen3.5:4b` 用 `think=False` 是同一个思路（那边被判为「修复」而非
「篡改」），只是远端 OpenAI 兼容协议下的对应字段不同。

本探针实测三件事：
  A. 不带该字段 —— 复现"思维链吃光预算、content 为空"
  B. 带该字段   —— 确认 TokenVerse 接受、且 content 非空
  C. 耗时对比   —— 确认预设关思维链确实更快（补救要跑两轮）

⚠️ 若 B 直接 400（网关不认该字段），就必须退回"靠补救链兜底"，
   并在产出里额外记录每臂的补救次数，用数据证明两侧对称。
"""
from __future__ import annotations

import json
import os
import sys
import time

try:
    from openai import OpenAI
except ImportError:
    print("需要 openai SDK", file=sys.stderr)
    raise SystemExit(1)

BASE = os.getenv("TOKENVERSE_BASE_URL",
                 "https://INTERNAL_GATEWAY_REDACTED")
KEY = os.getenv("TOKENVERSE_API_KEY", "")
MODEL = "qwen3.8-flash"
MAX_TOKENS = 4000

# 贴近评测 summary 阶段的提示词：长证据 + 硬性末行格式
_EV = "\n".join(f"doc{i}: " + "该条证据描述了一个与问题相关的背景事实，" * 12
                for i in range(1, 13))
_EV += ("\ndoc13: 研究院 2021 年报告显示样本量为 1874，第 3 节指出 2022 年"
        "修订为 1903。")
PROMPT = (f"根据下面证据回答问题，最后一行必须严格是 `Answer: <答案>`。\n"
          f"若确实无法从证据中得出答案，写 `Answer: 无法确定`。\n\n"
          f"证据：\n{_EV}\n\n"
          f"问题：2022 年修订后的样本量减去 1874 等于多少？")


def run(disable_thinking: bool) -> None:
    cli = OpenAI(base_url=BASE, api_key=KEY, timeout=300, max_retries=0)
    kwargs: dict = {"model": MODEL, "max_tokens": MAX_TOKENS,
                    "messages": [{"role": "user", "content": PROMPT}]}
    if disable_thinking:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    t0 = time.time()
    try:
        r = cli.chat.completions.create(**kwargs)
    except Exception as e:  # noqa: BLE001
        print(f"  {'关思维链' if disable_thinking else '默认(开)'}  "
              f"❌ {type(e).__name__}: {str(e)[:110]}")
        return
    m = r.choices[0].message
    content = (m.content or "").strip()
    reason = getattr(m, "reasoning_content", None) or ""
    la = None
    i = content.rfind("Answer:")
    if i >= 0:
        rest = content[i + len("Answer:"):].strip()
        la = rest.splitlines()[0].strip() if rest else ""
    print(f"  {'关思维链' if disable_thinking else '默认(开)':<10} "
          f"{time.time() - t0:6.1f}s  "
          f"content={len(content):>4}字  reasoning={len(reason):>5}字  "
          f"finish={r.choices[0].finish_reason}  "
          f"completion={r.usage.completion_tokens if r.usage else '?'}  "
          f"末行={la!r}")


def main() -> int:
    if not KEY:
        print("❌ TOKENVERSE_API_KEY 未设置（先 source ~/.bash_profile）")
        return 1
    print(f"模型 {MODEL}  max_tokens={MAX_TOKENS}  提示词 {len(PROMPT)} 字")
    print("=" * 78)
    print("A) 默认（思维链开着）—— 预期 content 为空、finish=length")
    run(disable_thinking=False)
    print()
    print("B) 预设关思维链 —— 预期 content 非空、末行可解析")
    run(disable_thinking=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
