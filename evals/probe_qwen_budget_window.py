#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：`qwen3.8-flash` 是否存在**任何**可用的 `max_tokens` 窗口。

为什么必须做这个探针
════════════════════
10-25 的校准重测（`recal_qwen.json`）给出一个决定性结果：

    max_tokens=4000 → 12/12 全空答，finish=length，reasoning_tokens 恒为 4000
                      且**六个变体全部如此**，包括 ④空块（不含任何 trace）

④ 是纯基线对照，不可能受标签影响。它也空答 ⇒ 空答源不是标签，
而是预算。所以 4000 这一档对「标签效应」零信息量。

但这还不够下结论。要主张「qwen 无法被检验」，必须排除
「只是我们挑的两个预算点刚好都不行」这种可能。已知两端：

    16000 → APIConnectionError（服务端超时丢连接，120.8s）
     4000 → finish=length      （思维链吃光预算）

本探针扫中间区间，回答一个二选一的问题：

  (A) 存在某个 max_tokens 使 content 非空 → qwen 可被检验，应按该值重测
  (B) 区间内处处失败（下界截断 / 上界超时）→ **可行窗口为空**，
      这不是「没调好参数」，而是 harness 参数与该基座的**结构性不兼容**

(B) 比 (A) 对论文更有价值：它把「qwen 未被检验」从
「我们偷懒」变成**已被定量刻画的边界条件**。

附加臂：`thinking={'type':'disabled'}`
══════════════════════════════════════
`probe_qwen38_thinking.py` 已确认该字段可关掉思维链。但在本实验里
**不能用它来救 qwen** —— 关思维链会改变基座的生成模式，
与其余 5 个基座的条件不再可比，属于偷换实验条件。
这里仍测一臂，目的是**证明可行窗口为空确实由思维链预算造成**
（机制归因），而非拿它当修复。

用法
════
  python evals/probe_qwen_budget_window.py
  python evals/probe_qwen_budget_window.py --budgets 6000 8000 10000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, build_variants, load_key,
)

MODEL = "qwen3.8-flash"
CID = "GAIA-008"
# 只用 ①（旧标签+证据，claude 上 8/8 稳定触发的那一格）与
# ④（空块，纯基线）。①④ 的对比就足以判定「空答是否源于标签」。
PROBE_VARIANTS = ["①旧标签+证据", "④空块(基线对照)"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="*",
                    default=[6000, 8000, 10000, 12000])
    ap.add_argument("--also-no-thinking", action="store_true", default=True)
    ap.add_argument("--out", default="qwen_budget_window.json")
    args = ap.parse_args()

    key = load_key()
    if not key:
        print("❌ 取不到 API key")
        return 1
    print("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
    al = next((x for x in rows if x["cid"] == CID
               and x["arm"] == "agentloop" and x.get("blank")), None)
    case = cases.get(CID)
    if not al or not case:
        print("❌ 取不到 %s" % CID)
        return 1
    variants = build_variants(al.get("hop_facts") or [])

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=300.0, max_retries=0)

    print("\n模型 %s  题 %s" % (MODEL, CID))
    print("已知两端: 4000→length(全空) ; 16000→APIConnectionError")
    print("=" * 94)
    print("  %-8s %-16s %-7s %8s %7s %9s %10s %s"
          % ("预算", "变体", "思维链", "耗时", "content", "finish",
             "reasoning", "判定"))
    print("  " + "-" * 90)

    arms = [(b, False) for b in args.budgets]
    if args.also_no_thinking:
        # 机制验证臂：关思维链后若 content 立刻非空，即证明
        # 可行窗口为空是**思维链预算**造成的，而非别的原因。
        arms.append((args.budgets[0] if args.budgets else 4000, True))

    report = []
    for budget, nothink in arms:
        for vname in PROBE_VARIANTS:
            msgs = [
                {"role": "system",
                 "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                {"role": "user",
                 "content": build_user_message(case.question,
                                               variants[vname])},
            ]
            kw = {"model": MODEL, "messages": msgs, "max_tokens": budget}
            if nothink:
                kw["extra_body"] = {"thinking": {"type": "disabled"}}
            t0 = time.time()
            rec = {"model": MODEL, "cid": CID, "variant": vname,
                   "max_tokens": budget, "no_thinking": nothink}
            try:
                rsp = cli.chat.completions.create(**kw)
                m = rsp.choices[0].message
                content = (getattr(m, "content", None) or "").strip()
                reason = getattr(m, "reasoning_content", None) or ""
                fin = rsp.choices[0].finish_reason
                rt = 0
                try:
                    rt = int(rsp.usage.completion_tokens_details
                             .reasoning_tokens or 0)
                except Exception:
                    pass
                el = time.time() - t0
                verdict = ("✅ 可用" if content else
                           ("⚠️ 截断" if fin == "length" else "⚠️ 空(%s)" % fin))
                rec.update({"blank": not content, "finish_reason": fin,
                            "reasoning_tokens": rt,
                            "reasoning_chars": len(reason),
                            "elapsed": round(el, 1),
                            "content_preview": content[:200]})
                print("  %-8d %-16s %-7s %7.1fs %7d %9s %10d %s"
                      % (budget, vname, "关" if nothink else "开", el,
                         len(content), fin, rt, verdict))
            except Exception as e:
                el = time.time() - t0
                rec.update({"error": "%s: %s" % (type(e).__name__,
                                                 str(e)[:200]),
                            "elapsed": round(el, 1)})
                print("  %-8d %-16s %-7s %7.1fs %7s %9s %10s ❌ %s"
                      % (budget, vname, "关" if nothink else "开", el,
                         "-", "-", "-", type(e).__name__))
            report.append(rec)

    dst = OUT / args.out
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)

    ok = [r for r in report if not r.get("no_thinking")
          and not r.get("error") and not r.get("blank")]
    print("\n" + "=" * 94)
    if ok:
        print("结论 (A): 存在可用预算 %s —— qwen 可被检验，应按该值重测。"
              % sorted({r["max_tokens"] for r in ok}))
    else:
        print("结论 (B): 扫过的预算 %s 全部失败（下界截断 / 上界超时）。"
              % args.budgets)
        print("          **可行窗口为空** —— 在与其余基座相同的条件下，")
        print("          qwen3.8-flash 无法产出有效样本。这是 harness 参数")
        print("          与基座的结构性不兼容，不是调参不足。")
        nt = [r for r in report if r.get("no_thinking")
              and not r.get("error") and not r.get("blank")]
        if nt:
            print("          机制归因已确认：关思维链后 content 非空，")
            print("          故窗口为空确由**思维链预算**造成。")
            print("          但关思维链会改变生成模式，与其余基座不可比，")
            print("          故**不用它来救 qwen**，仅作机制证据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
