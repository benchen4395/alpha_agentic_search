#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺陷 4 跨基座复现实验的**并行版**（串行版 `diag_tag_cross_model.py` 的执行层替换）。

为什么要有这个脚本
══════════════════
串行版在 2026-10-25 的实测中跑不完，原因是执行层的超时预算算错了：

    5 次重试 × timeout=300s + 退避(3+6+9+12+15s) ≈ 单次调用最坏 25 分钟
    60 次调用 → 理论上限 > 24 小时

而实测裸探测 5 个基座全部 0.5–3.5s 返回。也就是说超时预算比真实
延迟高了两个数量级，一旦遇到抖动就会把整轮实验拖死。

本脚本**只替换执行层**，判据、变体构造、分母口径全部复用串行版，
保证两者结果可直接比较：

  - 变体文本       : 复用 build_variants()（不自拼近似版）
  - 分组           : 复用 OLD_TAG_VARIANTS / CLEAN_VARIANTS
  - 复现判据       : 复用 summarize()（旧标签≥50% 且高出干净组≥40pp 且 det>0）
  - error 不计分母 : 复用 summarize() 内的逻辑

改动点
══════
  1. timeout 300s → 150s（实测 P99 远低于此，150s 已是极宽松上界）
  2. 重试 5 次 → 3 次，退避 2/4/6s（抖动是瞬时的，久等无收益）
  3. 线程池并发（默认 6）—— 单次调用是纯 I/O 等待，并发不改变模型行为
  4. 每完成一次调用即时打印，便于监控进度

并发会不会污染结果？
════════════════════
不会。每次调用都是独立的无状态 HTTP 请求，不共享会话上下文。
并发只压缩墙钟时间，不改变任一请求的 prompt 与采样。
但并发度不宜过高 —— 10-25 的事故正是两个进程同时跑同一批调用、
挤占网关配额，导致满屏 APIConnectionError。故默认 6 并留出余量。

用法
════
  python evals/diag_tag_xmodel_par.py --cids GAIA-008 --reps 2
  python evals/diag_tag_xmodel_par.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, build_variants, load_key, summarize,
)

DEFAULT_MODELS = ["kimi-k3", "glm-5.3", "deepseek-v4-pro",
                  "gpt-5.6-terra", "qwen3.8-flash"]

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def one_call(cli, model, cid, variant, msgs, attempt, max_tokens):
    """跑一次调用并归一化成 report 行；网络错误重试 3 次。"""
    last_err = None
    # 重试 5 次而非 3 次：冒烟测试中 ①②（prompt 最长的两个变体）双双
    # 失败，而它们恰是旧标签组主力与主对照组 —— 这两格缺数据，整个判据
    # 就无从成立。长 prompt 更易触发网关限流，故给足重试。
    for _try in range(5):
        try:
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            rt = 0
            try:
                rt = int(rsp.usage.completion_tokens_details.reasoning_tokens or 0)
            except Exception:
                pass
            flag = "空" if not content else "有答案 %d 字" % len(content)
            log("    %-14s %-16s 第%d次 %-12s finish=%-8s reasoning=%dtok"
                % (model, variant, attempt, flag, fin, rt))
            return {"model": model, "cid": cid, "variant": variant,
                    "attempt": attempt, "blank": not content,
                    "finish_reason": fin, "reasoning_tokens": rt,
                    "reasoning_chars": len(reason),
                    "content_preview": content[:200]}
        except Exception as e:
            last_err = e
            time.sleep(4 * (_try + 1))      # 4/8/12/16/20s
    log("    %-14s %-16s 第%d次 💥 %s: %s"
        % (model, variant, attempt, type(last_err).__name__, str(last_err)[:50]))
    return {"model": model, "cid": cid, "variant": variant, "attempt": attempt,
            "error": "%s: %s" % (type(last_err).__name__, str(last_err)[:200])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--cids", nargs="*", default=["GAIA-008"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16000)
    # 并发 3 而非 6：冒烟测试在 6 并发下长 prompt 变体被限流。
    # 这是吞吐与成功率的权衡 —— 缺格子比跑得慢代价大得多。
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="tag_xmodel_par.json")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    key = load_key()
    if not key:
        log("❌ 取不到 API key")
        return 1
    log("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    # ⚠️ 150s 而非 300s：实测裸调用 0.5–3.5s，150s 已是极宽松上界。
    #    超时设太大的代价是抖动时整轮实验被拖死（10-25 实测 >24h）。
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=150.0, max_retries=0)
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    per_cid = {}
    for cid in args.cids:
        al = next((x for x in rows if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s" % cid)
            continue
        per_cid[cid] = (case.question, build_variants(al.get("hop_facts") or []))
    if not per_cid:
        log("❌ 没有可用题目")
        return 1

    tasks = []
    for model in models:
        for cid, (q, variants) in per_cid.items():
            for name, block in variants.items():
                msgs = [
                    {"role": "system",
                     "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                    {"role": "user", "content": build_user_message(q, block)},
                ]
                for attempt in range(1, args.reps + 1):
                    tasks.append((model, cid, name, msgs, attempt))

    log("\n共 %d 次调用，并发 %d，超时 150s" % (len(tasks), args.workers))
    log("=" * 86)

    report = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one_call, cli, m, c, v, ms, a, args.max_tokens)
                for (m, c, v, ms, a) in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            report.append(f.result())
            if i % 10 == 0:
                log("  —— 进度 %d/%d  用时 %.0fs" % (i, len(tasks), time.time() - t0))

    dst = OUT / args.out
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    log("\n明细已存 %s  总用时 %.0fs" % (dst, time.time() - t0))
    summarize(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
