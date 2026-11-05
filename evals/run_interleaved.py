#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交错采样实验（P4）：判断状态是全局的、分题目的，还是分格的。

要回答的问题
════════════
八期序列里，每个格都是「跑完一个格再跑下一个」，格与格的时间区间从不重叠。
因此当某期内两个格的读数相反时，无法区分两种解释：

  (a) 状态是全局的，只是在两个格被测量的时刻之间变了；
  (b) 状态本身分格/分题目，同一时刻就允许不同格给出相反答案。

R6 提供了一个锋利的案例：008 的 ① 读 10/10 全空，同期的 096 的 ③ 读 9/10，
而其余触发格都是 0/10。但它们的测量区间互不相交，所以上述两种解释都成立。

设计
════
把格与格的时间**强制重叠**：每轮内所有格各调用 k 次，并发提交，轮与轮连续。
若同一轮内（时间跨度约数秒）不同格给出相反结论，则状态必是分格的；
若同一轮内所有格完全一致、只在轮与轮之间整体翻转，则状态是全局的。

- 6 格 = 3 题 × 2 个触发条件（①旧标签+证据，③仅旧标签）
- 每轮 6 格 × k 次（默认 k=2）= 12 次并发
- 每块 R 轮（默认 5），块内连续、无间隔
- 共 B 块（默认 3），块间间隔 gap 秒
- 总计 6 × 2 × 5 × 3 = 180 次调用

判据
════
逐块统计：
  - 块内跨格不一致轮数 / 总轮数  → 若 >0 则状态分格
  - 每格在块内的空率序列        → 看是格内翻转还是格间翻转
  - 块与块之间整体是否变化      → 状态转换的时间尺度

用法
════
  python evals/run_interleaved.py --reps 2 --rounds 5 --blocks 3 --out epoch_20261105_interleaved.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import OUT, RESULT, build_variants, load_key  # noqa: E402

_lock = threading.Lock()


def log(msg: str) -> None:
    with _lock:
        print(msg, flush=True)


def _load_answer_format_hint() -> str:
    lines = (ROOT / "evals" / "run_multihop_eval.py").read_text().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("_ANSWER_FORMAT_HINT = ")), None)
    if start is None:
        raise RuntimeError("找不到 _ANSWER_FORMAT_HINT")
    body = []
    for ln in lines[start:]:
        body.append(ln)
        if ln.rstrip() == ")" and len(body) > 1:
            break
    expr = body[0].split("=", 1)[1].strip() + "\n" + "\n".join(body[1:])
    return ast.literal_eval(expr)


def one_call(cli, model, cid, variant, msgs, block, rnd, slot, max_tokens, round_ts):
    last = None
    t_sub = time.time()
    for _t in range(4):
        try:
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            t_end = time.time()
            return {
                "model": model, "cid": cid, "variant": variant,
                "block": block, "round": rnd, "slot": slot,
                "blank": not content, "finish_reason": fin,
                "reasoning_chars": len(reason),
                "round_ts": round_ts,
                "t_sub": round(t_sub - round_ts, 3),
                "t_end": round(t_end - round_ts, 3),
                "latency": round(t_end - t_sub, 3),
                "batch": "P4", "content_preview": content[:120],
            }
        except Exception as e:
            last = e
            time.sleep(2 * (_t + 1))
    err = "%s: %s" % (type(last).__name__, str(last)[:200])
    log("    X %s %s b%d r%d %s" % (cid, variant, block, rnd, err[:70]))
    return {"model": model, "cid": cid, "variant": variant, "block": block,
            "round": rnd, "slot": slot, "error": err, "batch": "P4"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*", default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--variants", nargs="*", default=["①旧标签+证据", "③仅旧标签"])
    ap.add_argument("--reps", type=int, default=2, help="每格每轮的调用数")
    ap.add_argument("--rounds", type=int, default=5, help="每块的轮数")
    ap.add_argument("--blocks", type=int, default=3, help="块数")
    ap.add_argument("--gap", type=float, default=60.0, help="块间隔秒")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="epoch_20261105_interleaved.json")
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
                done[(r["model"], r["cid"], r["variant"], r["block"],
                      r["round"], r["slot"])] = r
        except Exception as e:
            log("旧文件无法解析，另起：%s" % e)
            dst = OUT / args.out.replace(".json", ".corrupt.json")
        log("续跑：已有 %d 条" % len(done))

    key = load_key()
    if not key:
        log("取不到 API key")
        return 1

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message
    from evals.datasets import load_gaia

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key, timeout=120.0, max_retries=0)
    try:
        cli.chat.completions.create(model=models[0], max_tokens=8,
                                    messages=[{"role": "user", "content": "Say exactly: ok"}])
        log("端点探测通过")
    except Exception as e:
        log("端点探测失败：%s" % str(e)[:200])
        return 2

    rows_src = json.loads(RESULT.read_text())
    cases = {c.cid: c for c in load_gaia()}
    hint = _load_answer_format_hint()

    units = []
    for cid in args.cids:
        al = next((x for x in rows_src if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s" % cid)
            continue
        variants = build_variants(al.get("hop_facts") or [])
        for vname in args.variants:
            if vname not in variants:
                log("跳过 %s/%s（变体不存在）" % (cid, vname))
                continue
            msgs = [
                {"role": "system", "content": build_summary_system() + hint},
                {"role": "user", "content": build_user_message(case.question, variants[vname])},
            ]
            for model in models:
                units.append((model, cid, vname, msgs))

    per_round = len(units) * args.reps
    total = per_round * args.rounds * args.blocks
    log("单元 %d 格，每轮 %d 次，每块 %d 轮，共 %d 块 -> 总计 %d 次调用"
        % (len(units), per_round, args.rounds, args.blocks, total))
    log("=" * 78)

    report = list(done.values())

    def flush(rows):
        dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for b in range(1, args.blocks + 1):
        log("\n▶ 块 %d 开始" % b)
        b0 = time.time()
        for rnd in range(1, args.rounds + 1):
            tasks = []
            for (model, cid, vname, msgs) in units:
                for slot in range(1, args.reps + 1):
                    k = (model, cid, vname, b, rnd, slot)
                    if k in done:
                        continue
                    tasks.append((model, cid, vname, msgs, slot))
            if not tasks:
                continue
            round_ts = time.time()
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(one_call, cli, m, c, v, ms, b, rnd, s,
                                  args.max_tokens, round_ts)
                        for (m, c, v, ms, s) in tasks]
                got = [f.result() for f in futs]
            for r in got:
                if not r.get("error"):
                    done[(r["model"], r["cid"], r["variant"], r["block"],
                          r["round"], r["slot"])] = r
            report = list(done.values())
            flush(report)
            ok = [r for r in got if "blank" in r]
            nb = sum(1 for r in ok if r["blank"])
            span = max((r["t_end"] for r in ok), default=0)
            log("   轮 %d: %d/%d 空  跨度 %.1fs" % (rnd, nb, len(ok), span))
        log("  块 %d 完成，总耗时 %.0fs" % (b, time.time() - b0))
        if b < args.blocks:
            log("  等待 %.0fs 后开始下一块……" % args.gap)
            time.sleep(args.gap)

    flush(report)
    good = [r for r in report if "blank" in r and not r.get("error")]
    log("\n总记录 %d（有效 %d，error %d）" % (len(report), len(good),
                                             len([r for r in report if r.get("error")])))
    log("明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
