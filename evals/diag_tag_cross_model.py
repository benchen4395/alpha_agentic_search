#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺陷 4（`<reasoning_trace>` 标签致确定性空响应）的**跨基座**复现实验。

为什么需要这个脚本
══════════════════
2026-10-24 的跨基座核查（`verify_blank_asymmetry.py`）发现：
9 个修复前基座中**只有 claude-opus-5** 出现空答不对称（17.5×），
其余基座剔 err 后两臂空答率均为 0.0%。

于是主线只能写成**存在性主张**（单个标签足以伪造"agent 无用"的结论），
而存在性主张建立在单基座上 —— 审稿人会问"证据面是否太窄"。

本脚本回答：**该标签在其他基座上是否也能触发同一机制。**

为什么用隔离实验而不是重跑 232 行全量
════════════════════════════════════
全量跑批测的是"端到端是否出现不对称"，但那会把标签效应与
模型能力、检索质量、判分口径全混在一起，而且单基座 232 行成本高。

隔离实验直接测因果机制本身：**同一道题、同一 prompt，
唯一差异是标签形式**。这是 `9214b01` 当初定位根因的方法，
对"标签是否触发空响应"这个问题，它比全量跑批更干净也更便宜。

设计（沿用 `diag_claude_blank.py`，扩展为多基座）
══════════════════════════════════════════════
每个基座 × 每道题 × 6 个变体 × 2 次：
    ①旧标签+证据   ②无trace+证据   ③仅旧标签
    ④空块(基线)    ⑤新标签+证据   ⑥仅新标签

判据（**必须同时满足**，否则不算复现同一机制）：
  1. ①③（旧标签）空答率显著高于 ②⑤⑥（无标签/新标签）
  2. 空答时 finish_reason='stop' 且 reasoning_tokens=0
     —— 这是"确定性不输出"的签名；若 finish='length'
     则是预算截断，是另一回事，不能混为一谈

用法
════
  python evals/diag_tag_cross_model.py                 # 默认全部远端基座
  python evals/diag_tag_cross_model.py --models kimi-k3,glm-5.3
  python evals/diag_tag_cross_model.py --cids GAIA-096 --reps 1   # 小试点
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "evals/out/blank_diag"

# 候选基座：均在修复前跑批中空答率为 0.0%（剔 err 后），
# 即"原本没有该缺陷的触发条件"。若标签能让它们也空答，
# 就证明机制不限于 claude。
DEFAULT_MODELS = [
    "claude-opus-5",        # 阳性对照：必须复现 22.8% 那个现象
    "kimi-k3",
    "glm-5.3",
    "deepseek-v4-pro",
    "gpt-5.6-terra",
    "qwen3.8-flash",
]

# 原实验用的三道确定性空答题（两 rep 都空）
DEFAULT_CIDS = ["GAIA-096", "GAIA-008", "GAIA-095"]

RESULT = ROOT / "evals/out/multimodel/gaia_claude-opus-5_x2.json"


def load_key() -> str:
    """从 ~/.bash_profile 取 key（与 run_multimodel.sh 同一套取法）。"""
    for var in ("TOKENVERSE_API_KEY", "CLAUDE_BC_API_KEY"):
        v = os.getenv(var)
        if v:
            return v
    prof = Path.home() / ".bash_profile"
    if not prof.exists():
        return ""
    for var in ("CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY"):
        m = None
        for line in prof.read_text(errors="ignore").splitlines():
            mm = re.match(r'^export\s+%s=["\']?([^"\'\s]+)' % var, line)
            if mm:
                m = mm.group(1)
        if m:
            return m
    return ""


def build_variants(facts):
    """复刻 run_multihop_eval.py 的真实 trace 文本，不能自拼近似版。"""
    lines = []
    for h in facts:
        ans = h.get("answer", "")
        if not h.get("grounded"):
            lines.append("（未经检索核实，仅供参考）%s" % ans)
        else:
            lines.append("%s" % ans)
    body = ("以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
            "仅为模型推测，不可直接采信。\n" + "\n".join(lines))
    # 旧标签 = 缺陷形态（commit 9214b01 之前）
    trace_old = "<reasoning_trace>\n" + body + "\n</reasoning_trace>\n\n"
    # 新标签 = 修复后实际发出的文本
    trace_new = "【多跳检索轨迹】\n" + body + "\n【轨迹结束】\n\n"
    return {
        "①旧标签+证据": trace_old + "（证据块占位）",
        "②无trace+证据": "（证据块占位）",
        "③仅旧标签": trace_old,
        "④空块(基线对照)": "",
        "⑤新标签+证据": trace_new + "（证据块占位）",
        "⑥仅新标签": trace_new,
    }


OLD_TAG_VARIANTS = {"①旧标签+证据", "③仅旧标签"}
CLEAN_VARIANTS = {"②无trace+证据", "⑤新标签+证据", "⑥仅新标签"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--cids", nargs="*", default=DEFAULT_CIDS)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16000)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    key = load_key()
    if not key:
        print("❌ 取不到 API key（TOKENVERSE_API_KEY / CLAUDE_BC_API_KEY）")
        return 1
    os.environ["TOKENVERSE_API_KEY"] = key
    print("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
    print("题库载入 %d 题" % len(cases))

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=300.0, max_retries=0)
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    # 预构造每题的变体（与基座无关，复用同一份文本才是干净对照）
    per_cid = {}
    for cid in args.cids:
        al = next((x for x in rows if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            print("跳过 %s：缺空答行或题库无此题" % cid)
            continue
        per_cid[cid] = (case.question, build_variants(al.get("hop_facts") or []))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    report = []
    print("\n基座 %d 个 × 题 %d 道 × 变体 6 × %d 次 = %d 次调用"
          % (len(models), len(per_cid), args.reps,
             len(models) * len(per_cid) * 6 * args.reps))

    for model in models:
        print("\n" + "=" * 86)
        print("  基座 %s" % model)
        print("=" * 86)
        for cid, (q, variants) in per_cid.items():
            print("  %s  %s" % (cid, q[:52]))
            for name, block in variants.items():
                msgs = [
                    {"role": "system",
                     "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                    {"role": "user", "content": build_user_message(q, block)},
                ]
                for attempt in range(1, args.reps + 1):
                    # ⚠️ 网络错误必须重试：判据依赖「空答率」，而一次
                    # APIConnectionError 若被当成空答，会把干净变体误判
                    # 成"也空"，直接抹掉对照组的差异（试点中 kimi 首调即
                    # 遇此问题）。重试 3 次仍失败才记为 error，且 error
                    # 不计入空答率分母。
                    rsp = None
                    last_err = None
                    for _try in range(5):
                        try:
                            rsp = cli.chat.completions.create(
                                model=model, messages=msgs,
                                max_tokens=args.max_tokens)
                            break
                        except Exception as e:
                            last_err = e
                            time.sleep(3 * (_try + 1))   # 3/6/9/12/15s
                    if rsp is None:
                        print("    %-16s 第%d次 💥 %s: %s"
                              % (name, attempt, type(last_err).__name__,
                                 str(last_err)[:60]))
                        report.append({
                            "model": model, "cid": cid, "variant": name,
                            "attempt": attempt,
                            "error": "%s: %s" % (type(last_err).__name__,
                                                 str(last_err)[:200]),
                        })
                        continue
                    try:
                        msg = rsp.choices[0].message
                        content = (getattr(msg, "content", None) or "").strip()
                        reason = (getattr(msg, "reasoning_content", None) or "")
                        fin = rsp.choices[0].finish_reason
                        rt = 0
                        try:
                            rt = int(rsp.usage.completion_tokens_details
                                     .reasoning_tokens or 0)
                        except Exception:
                            pass
                        flag = "空" if not content else "有答案 %d 字" % len(content)
                        print("    %-16s 第%d次 %-12s finish=%-8s reasoning=%dtok"
                              % (name, attempt, flag, fin, rt))
                        report.append({
                            "model": model, "cid": cid, "variant": name,
                            "attempt": attempt, "blank": not content,
                            "finish_reason": fin, "reasoning_tokens": rt,
                            "reasoning_chars": len(reason),
                            "content_preview": content[:200],
                        })
                    except Exception as e:
                        print("    %-16s 第%d次 💥 %s: %s"
                              % (name, attempt, type(e).__name__, str(e)[:60]))
                        report.append({
                            "model": model, "cid": cid, "variant": name,
                            "attempt": attempt,
                            "error": "%s: %s" % (type(e).__name__, str(e)[:200]),
                        })

    dst = OUT / "tag_cross_model.json"
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)
    summarize(report)
    return 0


def summarize(report):
    print("\n" + "=" * 86)
    print("  跨基座汇总：旧标签 vs 干净变体")
    print("=" * 86)
    agg = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"n": 0, "blank": 0, "det": 0, "err": 0}))
    for r in report:
        grp = ("旧标签" if r["variant"] in OLD_TAG_VARIANTS
               else ("干净" if r["variant"] in CLEAN_VARIANTS else "空块"))
        c = agg[r["model"]][grp]
        # 网络错误不计入分母：它不是模型行为，而是基础设施抖动。
        # 若计入，一次抖动就会把干净组空答率抬高，抹掉真实差异。
        if r.get("error"):
            c["err"] += 1
            continue
        c["n"] += 1
        if r.get("blank"):
            c["blank"] += 1
            # 确定性签名：stop + reasoning_tokens=0
            if r.get("finish_reason") == "stop" and not r.get("reasoning_tokens"):
                c["det"] += 1

    print(f"  {'基座':20s} {'旧标签空答':>12s} {'干净空答':>12s} "
          f"{'确定性签名':>12s} {'判定':>14s}")
    print("  " + "-" * 76)
    repro = []
    for model, g in agg.items():
        o, c = g["旧标签"], g["干净"]
        o_rate = o["blank"] / o["n"] * 100 if o["n"] else 0.0
        c_rate = c["blank"] / c["n"] * 100 if c["n"] else 0.0
        # 复现判据：旧标签空答率 >= 50% 且显著高于干净组，且有确定性签名
        ok = (o["n"] and o_rate >= 50.0 and o_rate - c_rate >= 40.0
              and o["det"] > 0)
        if ok:
            repro.append(model)
        print(f"  {model:20s} {o['blank']:3d}/{o['n']:<3d}={o_rate:5.1f}% "
              f"{c['blank']:3d}/{c['n']:<3d}={c_rate:5.1f}% "
              f"{o['det']:3d}/{o['blank'] or 1:<3d}      "
              f"{'✅ 复现' if ok else '❌ 未复现':>12s}"
              f"   (err {o['err']}/{c['err']})")
    print()
    print(f"  复现该机制的基座: {len(repro)}/{len(agg)}  {repro}")
    if len(repro) >= 2:
        print("  -> ✅ 机制跨基座可复现，主张可从「存在性」升级为")
        print("        「至少 N 个基座可复现」，证据面显著变宽。")
    elif len(repro) == 1:
        print("  -> ⚠️ 仅阳性对照复现，该标签效应确为 claude 特有。")
        print("        主线维持**存在性主张**，并在 Limitations 写明：")
        print("        已主动在 %d 个基座上尝试复现，均未触发 ——" % len(agg))
        print("        这使「单基座」从证据缺口变为**已检验的边界条件**。")
    print("  注：判据要求 finish_reason='stop' 且 reasoning_tokens=0，")
    print("      以排除预算截断（finish='length'）这种不同机制。")


if __name__ == "__main__":
    raise SystemExit(main())
