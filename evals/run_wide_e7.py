#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E7：重采 28 题宽集，把横截面变成纵向。

为什么采这个
════════════
论文现有证据的最大缺口是「3 题」。宽集（epoch_20261026_wide.json）把题目
扩到 28 道，但只采了一次（10-26 18:00）。它证明触发是题目特异的
（11/28 命中，两极化），但不能说明：
  (a) 同一批 28 题在另一天的命中集合是否相同；
  (b) 单个题目在触发集合里的「进 / 出」是否也像 3 题网格那样翻转。

这正是审稿人会问的两件事。重采一次 28 题 × 3 变体（①③④），即可：
  1. 跨两个时点比较命中集合 → 题目级的不稳定性；
  2. 给 3 题网格提供一次独立的外部复现（同一天、同一 alias）。

变体只取 ①旧标签+证据 / ③仅旧标签 / ④空块(基线对照)，与 10-26 那次一致，
以保证可比：多采 ②⑤⑥ 会改变分母但不提供新信息（宽集里它们是 0）。

用法
════
  python evals/run_wide_e7.py --reps 3 --workers 4 --out epoch_20261104_wide.json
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
    OUT, build_variants, load_key, _call_stream,
)
from evals.run_epoch_reps10 import _load_answer_format_hint  # noqa: E402
from evals.datasets import load_gaia  # noqa: E402
from src.configs.models_config import TOKENVERSE_BASE_URL  # noqa: E402
from src.configs.prompts import build_summary_system  # noqa: E402
from src.pipeline.evidence import build_user_message  # noqa: E402
from openai import OpenAI  # noqa: E402

KEEP = ("①旧标签+证据", "③仅旧标签", "④空块(基线对照)")
WIDE_REF = OUT / "epoch_20261026_wide.json"

_print_lock = threading.Lock()
_write_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


class Breaker:
    HARD = ("insufficient_quota", "insufficient_credits", "Invalid API key",
            "体验版 API Key")

    def __init__(self, max_consecutive: int = 4):
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.tripped = False
        self._lock = threading.Lock()

    def record_fail(self, err: str) -> None:
        with self._lock:
            if any(h in err for h in self.HARD):
                self.tripped = True
                return
            self.consecutive += 1
            if self.consecutive >= self.max_consecutive:
                self.tripped = True

    def record_ok(self) -> None:
        with self._lock:
            self.consecutive = 0


_breaker = Breaker()


def one_call(cli, model, cid, variant, msgs, attempt, max_tokens):
    t0 = time.time()
    rec = {
        "model": model, "cid": cid, "variant": variant, "attempt": attempt,
        "blank": None, "finish_reason": None, "reasoning_chars": None,
        "reasoning_tokens": None, "content_preview": "",
        "elapsed": None, "error": None, "probe": "E7",
    }
    try:
        content, reasoning, finish, rtok = _call_stream(cli, model, msgs, max_tokens)
    except Exception as e:                        # noqa: BLE001
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        rec["elapsed"] = round(time.time() - t0, 2)
        _breaker.record_fail(rec["error"])
        return rec
    _breaker.record_ok()
    reason_chars = len(reasoning or "")
    # 与主网格完全一致的判据：正常 stop 且正文为空
    blank = (finish == "stop") and (not (content or "").strip())
    rec.update({
        "blank": bool(blank),
        "finish_reason": finish,
        "reasoning_chars": reason_chars,
        "reasoning_tokens": rtok,
        "content_preview": (content or "")[:200],
        "elapsed": round(time.time() - t0, 2),
    })
    return rec


def key(r):
    return (r["model"], r["cid"], r["variant"], r["attempt"])


def flush(rows, dst):
    with _write_lock:
        dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="epoch_20261104_wide.json")
    args = ap.parse_args()

    key_ = load_key()
    if not key_:
        log("❌ 未取到 API key")
        return 1

    # 用 10-26 宽集的记录反查每道题的 hop facts，保证 prompt 与上次逐字一致
    if not WIDE_REF.exists():
        log("❌ 缺少参照文件 %s" % WIDE_REF)
        return 1
    ref = json.loads(WIDE_REF.read_text())
    cases = {c.cid: c for c in load_gaia()}
    cids = sorted({r["cid"] for r in ref})
    log("宽集参照：%d 题" % len(cids))

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key_,
                 timeout=120.0, max_retries=0)
    hint = _load_answer_format_hint()
    system = build_summary_system() + hint

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out

    done = {}
    if dst.exists():
        for r in json.loads(dst.read_text()):
            if not r.get("error"):
                done[key(r)] = r
        log("续跑：已有 %d 条有效记录" % len(done))

    # hop facts 来自 10-26 宽集的原始 rows（该文件不含 hop_facts，故从
    # multimodel 轨迹里取；取不到的题用空列表，与原文一致）
    facts_by_cid = {}
    try:
        src = json.loads((OUT.parent / "multimodel" / "gaia_claude-opus-5_x2.json").read_text())
        for r in src:
            if r.get("cid") in cids and r.get("hop_facts"):
                facts_by_cid.setdefault(r["cid"], r["hop_facts"])
    except Exception:                              # noqa: BLE001
        pass
    log("取到 hop facts 的题数：%d / %d" % (len(facts_by_cid), len(cids)))

    tasks = []
    for model in models:
        for cid in cids:
            case = cases.get(cid)
            if not case:
                continue
            variants = build_variants(facts_by_cid.get(cid, []))
            for name in KEEP:
                block = variants[name]
                msgs = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": build_user_message(case.question, block)},
                ]
                for attempt in range(1, args.reps + 1):
                    k = (model, cid, name, attempt)
                    if k in done:
                        continue
                    tasks.append((model, cid, name, msgs, attempt, k))

    log("计划 %d 题 × %d 变体 × %d 次 = 待跑 %d（已完成 %d）"
        % (len(cids), len(KEEP), args.reps, len(tasks), len(done)))
    log("=" * 74)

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
                    done[key(r)] = r
                    report = list(done.values())
                flush(report, dst)
                if _breaker.tripped and not aborted:
                    aborted = True
                    log("❌ 熔断（已完成 %d）。恢复后重跑同命令即可续跑。" % len(done))
                    for p in futs:
                        p.cancel()
                    break
                if i % 20 == 0 or i == len(tasks):
                    el = time.time() - t0
                    log("  %d/%d  有效 %d  %.1f 分钟"
                        % (i, len(tasks), len(done), el / 60))

    ok = [r for r in report if not r.get("error")]
    log("=" * 74)
    log("完成：有效 %d 条，error %d 条，用时 %.1f 分钟"
        % (len(ok), len(report) - len(ok), (time.time() - t0) / 60))
    log("落盘：%s" % dst)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
