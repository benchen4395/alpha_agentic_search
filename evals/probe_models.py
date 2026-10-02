#!/usr/bin/env python3
"""探测 TokenVerse 上哪些 model id 真实可用。

════════════════════════════════════════════════════════════════════════
为什么必须先做这一步（本仓库踩过的坑）
════════════════════════════════════════════════════════════════════════
`docs/loop_agent_summary.md` §11.1 记录过一次教训：充值后直接开跑，
`planner`/`search_agent`/`verifier` 三个 stage 全在一个 402 的供应商上，
agentloop 会全线失败而 baseline（只用 summary）正常 ——
结论会变成「loop agent 一无是处」，**完全是假的**。

> 规则：多供应商/多模型配置下，「模型通不通」必须**逐个**测，
>       不能只测一个。部分失败比全部失败危险得多。

TokenVerse 没有 /v1/models 端点（404），所以只能用最小请求逐个探。
每个候选发一条 "hi"、max_tokens=8，看是否返回 200 + 非空 content。

用法:
    python evals/probe_models.py                  # 探全部候选
    python evals/probe_models.py --json out.json  # 结果存盘
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

try:
    from openai import OpenAI
except ImportError:
    print("需要 openai SDK: pip install openai", file=sys.stderr)
    raise SystemExit(1)

BASE_URL = os.getenv("TOKENVERSE_BASE_URL",
                     "https://INTERNAL_GATEWAY_REDACTED")
API_KEY = os.getenv("TOKENVERSE_API_KEY", "")

# ── 候选 model id ────────────────────────────────────────────────────
# 用户点名的 10 个模型，每个给多种命名变体（厂商/平台命名习惯不统一：
# 有的用点号 glm-5.3、有的用连字符 claude-opus-5、有的带日期后缀）。
# 探测是廉价的（8 token），宁可多列也不要漏掉真实可用的那个。
CANDIDATES: list[str] = [
    # 参照组：已知可用，用来验证探针本身没写错
    "deepseek-v4-pro",

    # qwen3.8 / qwen3.8 max
    "qwen3.8", "qwen-3.8", "qwen3-8", "qwen3.8-instruct",
    "qwen3.8-max", "qwen3-8-max", "qwen-3.8-max", "qwen3.8max",
    "QWEN_3_8_MAX", "qwen3.8-plus",

    # deepseek v4.1 flash
    "deepseek-v4.1-flash", "deepseek-v4-1-flash", "deepseek-v41-flash",
    "deepseek-v4.1flash", "DEEPSEEK_V4_1_FLASH", "deepseek-v4.1",

    # glm 5.3
    "glm-5.3", "glm5.3", "glm-5-3", "GLM_5_3", "glm-5.3-flash",
    "glm-4.7", "glm-5",

    # kimi k3
    "kimi-k3", "kimi_k3", "KIMI_K3", "kimi-k3-instruct", "moonshot-k3",

    # claude
    "claude-opus-5", "claude-opus-5-20260101", "CLAUDE_OPUS_5",
    "claude-sonnet-5", "CLAUDE_5", "claude-5",
    "claude-opus-4.8", "claude-opus-4-8", "CLAUDE_OPUS_4_8",

    # gpt
    "gpt-5.6-terra", "gpt-5-6-terra", "GPT_5_6_TERRA", "gpt-5.6",
    "gpt-5.5", "gpt-5-5", "GPT_5_5",
]


def probe(model: str, timeout: float = 45.0) -> dict:
    """发一条最小请求，判断 model id 是否可用。"""
    cli = OpenAI(base_url=BASE_URL, api_key=API_KEY,
                 timeout=timeout, max_retries=0)
    t0 = time.time()
    try:
        r = cli.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=8,
        )
        ms = int((time.time() - t0) * 1000)
        txt = (r.choices[0].message.content or "")
        # 推理模型可能把内容放 reasoning_content，content 为空不代表不可用
        reasoning = getattr(r.choices[0].message, "reasoning_content", None)
        ok = bool(txt.strip()) or bool(reasoning)
        return {"model": model, "ok": ok, "ms": ms,
                "sample": txt.strip()[:40],
                "has_reasoning": bool(reasoning),
                "finish": r.choices[0].finish_reason}
    except Exception as e:  # noqa: BLE001
        ms = int((time.time() - t0) * 1000)
        msg = str(e)
        # 截断：404/400 的 body 可能很长
        return {"model": model, "ok": False, "ms": ms,
                "err": msg[:160]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if not API_KEY:
        print("❌ TOKENVERSE_API_KEY 未设置", file=sys.stderr)
        return 1

    print(f"[probe] base_url={BASE_URL}")
    print(f"[probe] {len(CANDIDATES)} 个候选，并发 {args.workers}\n")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(probe, CANDIDATES))

    good = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]

    print(f"{'='*72}")
    print(f"✅ 可用 {len(good)} 个")
    print(f"{'='*72}")
    for r in sorted(good, key=lambda x: x["ms"]):
        flag = " [reasoning]" if r.get("has_reasoning") else ""
        print(f"  {r['model']:<32} {r['ms']:>6}ms  "
              f"{r['sample']!r}{flag}")

    print(f"\n{'='*72}")
    print(f"❌ 不可用 {len(bad)} 个")
    print(f"{'='*72}")
    for r in bad:
        print(f"  {r['model']:<32} {r.get('err','?')}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        print(f"\n明细已存 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
