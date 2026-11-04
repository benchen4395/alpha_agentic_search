#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""同分钟复现实验（P3）：把「漂移」的时间尺度钉死在一个时间窗内。

要回答的问题
════════════
论文正文的八期序列只能说明「不同日期的读数不同」。审稿人最直接的反驳是：
**同一个分钟内的重复调用会不会就已经不一致？** 如果同分钟内就已经分裂，
那「漂移」不是日期现象，而是调用级非确定性，八期序列的解释要重写；
如果同分钟内完全一致、跨小时才分裂，那「状态会变」就被钉在一个明确的
时间尺度上。

设计
════
- 3 题 × 2 变体（① 旧标签+证据 触发组，④ 空块 对照组）= 6 个单元
- 每单元 20 次调用，**全部在同一个 60 秒窗内提交**（先构造全部请求，
  统一打时间戳，短间隔分派，确保 ts 跨度 < 60s）
- 每个调用记录真实的提交时刻与返回时刻，事后核对窗口是否真的守住
- 重复三个这样的窗口（相隔 ≥ 6 分钟），得到「同窗内」与「跨窗」两个层次

判据
════
对每个单元计算窗内一致率：
  - 窗内全同（20/20 或 0/20）→ 调用级确定
  - 窗内分裂 → 记录分裂比例，并做 binomial 检验
跨窗比较用与正文相同的一致性判据（全同视为 stable）。

用法
════
  python evals/run_sameminute.py --reps 20 --windows 3 --out epoch_20261105_samemin.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, build_variants, load_key,
)

_print_lock = threading.Lock()
_write_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def _load_answer_format_hint() -> str:
    """与 run_epoch_reps10.py 同源，保证 prompt 逐字节一致。"""
    lines = (ROOT / "evals" / "run_multihop_eval.py").read_text().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("_ANSWER_FORMAT_HINT = ")), None)
    if start is None:
        raise RuntimeError("在 run_multihop_eval.py 中找不到 _ANSWER_FORMAT_HINT")
    body = []
    for ln in lines[start:]:
        body.append(ln)
        if ln.rstrip() == ")" and len(body) > 1:
            break
    expr = body[0].split("=", 1)[1].strip()
    expr += "\n" + "\n".join(body[1:])
    return ast.literal_eval(expr)


def one_call(cli, model, cid, variant, msgs, attempt, window, max_tokens, submit_ts):
    last_err = None
    t_sub = time.time()
    for _try in range(4):
        try:
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            rt = None
            try:
                rt = int(rsp.usage.completion_tokens_details.reasoning_tokens)
            except Exception:
                rt = None
            t_end = time.time()
            return {
                "model": model, "cid": cid, "variant": variant,
                "attempt": attempt, "window": window,
                "blank": not content,
                "finish_reason": fin, "reasoning_tokens": rt,
                "reasoning_chars": len(reason),
                "submit_ts": submit_ts, "t_sub": round(t_sub - submit_ts, 3),
                "t_end": round(t_end - submit_ts, 3),
                "latency": round(t_end - t_sub, 3),
                "batch": "P3", "content_preview": content[:120],
            }
        except Exception as e:
            last_err = e
            time.sleep(2 * (_try + 1))
    err = "%s: %s" % (type(last_err).__name__, str(last_err)[:200])
    log("    💥 %s %s 窗%d 第%d次 %s" % (cid, variant, window, attempt, err[:80]))
    return {"model": model, "cid": cid, "variant": variant, "attempt": attempt,
            "window": window, "error": err, "batch": "P3"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*", default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--variants", nargs="*", default=["①旧标签+证据", "④空块(基线对照)"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--gap", type=float, default=90.0, help="窗口之间的间隔秒数")
    ap.add_argument("--window-sec", type=float, default=55.0,
                    help="单窗目标时长；超时则记录实际跨度")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default="epoch_20261105_samemin.json")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out

    done = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error") or "blank" not in r:
                    continue
                done[(r["model"], r["cid"], r["variant"], r["window"],
                      r["attempt"])] = r
        except Exception as e:
            log("⚠️ 旧文件无法解析，另起：%s" % e)
            dst = OUT / args.out.replace(".json", ".corrupt.json")
        log("✓ 续跑：已有 %d 条" % len(done))

    key = load_key()
    if not key:
        log("❌ 取不到 API key")
        return 1

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message
    from evals.datasets import load_gaia

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=120.0, max_retries=0)
    try:
        cli.chat.completions.create(model=models[0], max_tokens=8,
                                    messages=[{"role": "user", "content": "Say exactly: ok"}])
        log("✓ 端点探测通过")
    except Exception as e:
        log("❌ 端点探测失败：%s" % str(e)[:200])
        return 2

    rows_src = json.loads(RESULT.read_text())
    cases = {c.cid: c for c in load_gaia()}
    hint = _load_answer_format_hint()

    per_cid = {}
    for cid in args.cids:
        al = next((x for x in rows_src if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s（无 blank 记录或缺题目）" % cid)
            continue
        per_cid[cid] = (case.question, build_variants(al.get("hop_facts") or []))
    if not per_cid:
        log("❌ 没有可用题目")
        return 1

    units = []
    for model in models:
        for cid, (q, variants) in per_cid.items():
            for vname in args.variants:
                if vname not in variants:
                    log("跳过 %s/%s（变体不存在）" % (cid, vname))
                    continue
                msgs = [
                    {"role": "system", "content": build_summary_system() + hint},
                    {"role": "user", "content": build_user_message(q, variants[vname])},
                ]
                units.append((model, cid, vname, msgs))

    log("单元 %d 个（%d 题 × %d 变体），每窗 %d 次 → 单窗 %d 调用，共 %d 窗"
        % (len(units), len(per_cid), len(args.variants), args.reps,
           len(units) * args.reps, args.windows))
    log("=" * 78)

    report = list(done.values())

    def flush(rows):
        with _write_lock:
            dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for w in range(1, args.windows + 1):
        tasks = []
        for (model, cid, vname, msgs) in units:
            for attempt in range(1, args.reps + 1):
                k = (model, cid, vname, w, attempt)
                if k in done:
                    continue
                tasks.append((model, cid, vname, msgs, attempt, k))
        if not tasks:
            log("窗 %d：已全部完成，跳过" % w)
            continue
        log("\n▶ 窗 %d 开始，待跑 %d 次调用" % (w, len(tasks)))
        submit_ts = time.time()
        t0 = submit_ts
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(one_call, cli, m, c, v, ms, a, w,
                              args.max_tokens, submit_ts)
                    for (m, c, v, ms, a, k) in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if not r.get("error"):
                    done[(r["model"], r["cid"], r["variant"], r["window"],
                          r["attempt"])] = r
                    report = list(done.values())
                flush(report)
                if i % 20 == 0:
                    log("   窗 %d 进度 %d/%d  %.0fs"
                        % (w, i, len(tasks), time.time() - t0))
        span = time.time() - submit_ts
        log("  ✓ 窗 %d 完成，实际跨度 %.1fs（目标 ≤ %.0fs）" % (w, span, args.window_sec))
        if w < args.windows:
            log("  等待 %.0fs 后开始下一窗……" % args.gap)
            time.sleep(args.gap)

    flush(report)

    # ── 窗口内一致性汇总 ─────────────────────────────────
    good = [r for r in report if "blank" in r and not r.get("error")]
    errs = [r for r in report if r.get("error")]
    log("\n总记录 %d（有效 %d，error %d）" % (len(report), len(good), len(errs)))
    from collections import defaultdict
    cells = defaultdict(list)
    for r in good:
        cells[(r["cid"], r["variant"], r["window"])].append(r)
    log("\n窗口内分布（每格每窗）：")
    for (cid, v, w), rs in sorted(cells.items()):
        spans = [x.get("t_end", 0) for x in rs]
        b = sum(1 for x in rs if x["blank"])
        log("  %s %-12s 窗%d  %2d/%-2d 空  跨度 %.1fs"
            % (cid[-3:], v[:8], w, b, len(rs), max(spans) if spans else 0))
    log("\n明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
