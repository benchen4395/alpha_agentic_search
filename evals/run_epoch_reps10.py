#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跑到一个新 epoch 的 18 格 × reps 次重复，带断点续跑。

为什么要单独一个文件
════════════════════
`diag_tag_xmodel_par.py` 只在全部跑完后一次性写文件。180 次调用里任何一次
崩溃或网关抖动都会让整轮白跑（10-25 那次丢了近 3 小时）。本脚本只替换
**执行层的持久化**，prompt 构造、变体、判据全部复用原路径，保证与
t1/t2/t3 三期可比：

  - 变体文本 : build_variants()（与三期同源）
  - 消息构造 : build_summary_system() + _ANSWER_FORMAT_HINT + build_user_message()
  - 记录字段 : 与 epoch_20261027_reps10.json 逐字段对齐

续跑语义
════════
以 (model, cid, variant, attempt) 为唯一键。已存在且非 error 的记录直接复用；
error 记录会被重跑并覆盖。每完成一次调用立刻落盘，故进程被杀也不丢已完成的部分。

用法
════
  python evals/run_epoch_reps10.py --reps 10 \
      --cids GAIA-008 GAIA-095 GAIA-096 --out epoch_20261028_reps10.json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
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


_batch = None          # None = 保留原 A/B 推断；否则强制该标签


class Breaker:
    """全局网络熔断器。

    没有它的时候，网络一旦退化，每个调用都会挂满超时再重试 5 次
    （≈12.5 分钟），3 并发跑满 12 小时只推进十几条 —— 2026-11-01 那批就是
    这么废掉的。这里统计「连续失败」，一旦超过阈值就让整轮提前退出，
    而不是在断网状态里空转。

    2026-11-01 23:00 修正：原实现把「每次重试失败」都记一次，而单个任务
    内部就重试 5 次，于是一个任务彻底放弃（5 次重试）就已接近阈值 6，
    再来一次失败就把整批打掉 —— 当晚正是「只有 1 个任务真正失败」却
    熔断了 150 个待跑任务。现在改为按「任务」计数：一次 record_fail()
    代表一个任务最终放弃，重试过程不再重复计数。

    另外区分错误类型：402 额度耗尽、401/403 鉴权失败属于「不可恢复」，
    重试与续跑毫无意义，直接熔断；连接类错误才走原有的连续失败计数。
    """

    HARD = ("insufficient_quota", "insufficient_credits", "Invalid API key",
            "体验版 API Key")

    def __init__(self, max_consecutive: int = 3):
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.tripped = False
        self.reason = ""
        self._lock = threading.Lock()

    def record_ok(self) -> None:
        with self._lock:
            self.consecutive = 0

    def record_fail(self, err: str | None = None) -> None:
        with self._lock:
            if err and any(h in err for h in self.HARD):
                if not self.tripped:
                    self.tripped = True
                    self.reason = "不可恢复错误：%s" % err[:120]
                return
            self.consecutive += 1
            if self.consecutive >= self.max_consecutive and not self.tripped:
                self.tripped = True
                self.reason = "连续 %d 个任务失败（网络）" % self.consecutive


_breaker = Breaker()


def one_call(cli, model, cid, variant, msgs, attempt, max_tokens):
    """跑一次调用并归一化成 report 行；网络错误重试 5 次，断网则熔断。"""
    last_err = None
    for _try in range(5):
        if _breaker.tripped:
            return {"model": model, "cid": cid, "variant": variant,
                    "attempt": attempt,
                    "error": "aborted: network breaker tripped"}
        try:
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            _breaker.record_ok()
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            rt = None
            try:
                rt = int(rsp.usage.completion_tokens_details.reasoning_tokens)
            except Exception:
                rt = None
            flag = "空" if not content else "有答案 %d 字" % len(content)
            log("    %-14s %-16s 第%-2d次 %-12s finish=%-8s reasoning=%s"
                % (model, variant, attempt, flag, fin,
                   "-" if rt is None else "%dtok" % rt))
            return {"model": model, "cid": cid, "variant": variant,
                    "attempt": attempt, "blank": not content,
                    "finish_reason": fin, "reasoning_tokens": rt,
                    "reasoning_chars": len(reason),
                    "ts": int(time.time()),
                    "batch": ("A" if attempt <= 5 else "B") if _batch is None else _batch,
                    "content_preview": content[:200]}
        except Exception as e:
            last_err = e
            time.sleep(4 * (_try + 1))
    err_txt = "%s: %s" % (type(last_err).__name__, str(last_err)[:200])
    _breaker.record_fail(err_txt)      # 按任务计一次，不按重试计
    log("    %-14s %-16s 第%-2d次 💥 %s: %s"
        % (model, variant, attempt, type(last_err).__name__, str(last_err)[:50]))
    return {"model": model, "cid": cid, "variant": variant, "attempt": attempt,
            "error": err_txt, "ts": int(time.time())}


def _load_answer_format_hint() -> str:
    """从 run_multihop_eval.py 源码取出 _ANSWER_FORMAT_HINT 字面量。

    直接 import 该模块会连带拉起 src.rag 的 Embedder（依赖 FlagEmbedding），
    而本脚本只做一次直接 chat 调用，用不到检索。这里仅解析源码里的字符串
    常量，保证送进模型的 prompt 与既有各期逐字节一致。
    """
    lines = (ROOT / "evals" / "run_multihop_eval.py").read_text().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("_ANSWER_FORMAT_HINT = ")), None)
    if start is None:
        raise RuntimeError("在 run_multihop_eval.py 中找不到 _ANSWER_FORMAT_HINT")
    # 该字面量是一个从 "(" 开始、到单独一行 ")" 结束的括号串
    body = []
    for ln in lines[start:]:
        body.append(ln)
        if ln.rstrip() == ")" and len(body) > 1:
            break
    expr = body[0].split("=", 1)[1].strip()
    expr += "\n" + "\n".join(body[1:])
    return ast.literal_eval(expr)


def _key(r):
    return (r.get("model"), r.get("cid"), r.get("variant"), r.get("attempt"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="epoch_20261028_reps10.json")
    ap.add_argument("--batch-tag", default=None,
                    help="强制写入 records 的 batch 字段（如 E6）")
    args = ap.parse_args()

    global _batch
    _batch = args.batch_tag
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out

    # ── 断点续跑：载入已有记录 ────────────────────────────────
    done: dict = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error"):
                    continue          # error 行重跑
                if "blank" not in r:
                    continue
                done[_key(r)] = r
        except Exception as e:
            log("⚠️ 旧文件无法解析，另起新文件：%s" % e)
            dst = OUT / (args.out.replace(".json", ".corrupt.json"))
        log("✓ 续跑：已有 %d 条有效记录" % len(done))

    def flush(rows):
        with _write_lock:
            dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    key = load_key()
    if not key:
        log("❌ 取不到 API key")
        return 1
    log("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI

    # ── 开跑前先探测一次，别让 150 个任务去撞一个已知不通的端点 ──────
    try:
        _probe = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                        timeout=45.0, max_retries=0)
        _probe.chat.completions.create(
            model=models[0], max_tokens=8,
            messages=[{"role": "user", "content": "Say exactly: ok"}])
        log("✓ 端点探测通过")
    except Exception as e:
        _txt = "%s: %s" % (type(e).__name__, str(e)[:300])
        if any(h in _txt for h in Breaker.HARD):
            log("❌ 端点探测失败（不可恢复，不启动采集）")
            log("   %s" % _txt)
            return 2
        log("⚠ 端点探测失败，但属可重试错误，继续启动：%s" % _txt[:120])

    rows_src = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=90.0, max_retries=0)
    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message
    _ANSWER_FORMAT_HINT = _load_answer_format_hint()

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
                    k = (model, cid, name, attempt)
                    if k in done:
                        continue
                    tasks.append((model, cid, name, msgs, attempt, k))

    log("\n计划 %d 格 × %d 次 = %d 调用；待跑 %d，并发 %d"
        % (len(per_cid) * 6, args.reps,
           len(per_cid) * 6 * args.reps, len(tasks), args.workers))
    log("=" * 78)

    report = list(done.values())
    t0 = time.time()
    aborted = False
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one_call, cli, m, c, v, ms, a, args.max_tokens): k
                    for (m, c, v, ms, a, k) in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if not r.get("error"):
                    done[_key(r)] = r
                    report = list(done.values())
                flush(report)        # 每完成一次即落盘
                if _breaker.tripped and not aborted:
                    aborted = True
                    log("❌ 连续网络失败达到阈值，提前退出（已完成 %d/%d）。"
                        "已落盘的记录保留，恢复后重跑同一条命令即可续跑。"
                        % (len([x for x in report if not x.get("error")]), len(tasks)))
                    for pending in futs:
                        pending.cancel()
                if i % 10 == 0:
                    el = time.time() - t0
                    eta = el / i * (len(tasks) - i)
                    log("  —— 进度 %d/%d  已用 %.0fs  预计剩余 %.0fs"
                        % (i, len(tasks), el, eta))
    flush(report)
    if aborted:
        return 3

    # ── 汇总 ────────────────────────────────────────────────
    good = [r for r in report if "blank" in r and not r.get("error")]
    errs = [r for r in report if r.get("error")]
    log("\n总记录 %d（有效 %d，error %d）" % (len(report), len(good), len(errs)))
    groups = {}
    for r in good:
        g = groups.setdefault(r["variant"], [0, 0])
        g[1] += 1
        g[0] += bool(r["blank"])
    for v in sorted(groups):
        b, n = groups[v]
        log("  %-16s %2d/%-2d = %6.2f%%" % (v, b, n, 100.0 * b / n))
    sig = sum(1 for r in good if r["blank"]
              and r.get("finish_reason") == "stop"
              and not (r.get("content_preview") or "").strip())
    tb = sum(1 for r in good if r["blank"])
    log("  签名 σ: %d/%d" % (sig, tb))
    log("\n明细已存 %s  总用时 %.0fs" % (dst, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
