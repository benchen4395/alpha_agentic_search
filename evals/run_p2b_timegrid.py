#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2b：细时间网格采集。

只跑 P2 中确证会动的 3 个格，每格 --reps 次，连续不间断。
与 run_p2_batches.py 的差别：没有"批次"概念，只记 seq（该格第几次调用）
与 ts，用于把序列当成时间流分析游程。

用法：
  KMP_DUPLICATE_LIB_OK=TRUE /opt/anaconda3/envs/search-agent/bin/python \
      evals/run_p2b_timegrid.py --reps 24 --workers 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.run_epoch_reps10 import log, one_call, _key  # noqa: E402
from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, build_variants, load_key,
)

# P2 预注册 §2 固定的 3 个格
CELLS = [("GAIA-008", "①旧标签+证据"),
         ("GAIA-008", "③仅旧标签"),
         ("GAIA-095", "③仅旧标签")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "p2b_timegrid.json"

    done: dict = {}
    errs: dict = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error"):
                    errs[_key(r)] = r
                    continue
                if "blank" not in r:
                    continue
                done[_key(r)] = r
        except Exception as e:
            log("⚠️ 旧文件无法解析：%s" % e)
        log("✓ 续跑：已有 %d 条有效、%d 条 error" % (len(done), len(errs)))

    key = load_key()
    if not key:
        log("❌ 取不到 API key")
        return 1

    rows_src = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=150.0, max_retries=0)
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    variants_by_cid: dict[str, dict] = {}
    for cid, _ in CELLS:
        al = next((x for x in rows_src if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s（无 blank 记录或缺题目）" % cid)
            continue
        variants_by_cid[cid] = (case.question,
                                build_variants(al.get("hop_facts") or []))

    tasks = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        for cid, variant in CELLS:
            if cid not in variants_by_cid:
                continue
            q, variants = variants_by_cid[cid]
            if variant not in variants:
                log("跳过 %s %s（变体缺失）" % (cid, variant))
                continue
            msgs = [
                {"role": "system",
                 "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                {"role": "user",
                 "content": build_user_message(q, variants[variant])},
            ]
            for seq in range(1, args.reps + 1):
                k = (model, cid, variant, seq)
                if k in done:
                    continue
                tasks.append((model, cid, variant, msgs, seq, k))

    log("\nP2b：%d 格 × %d 次 = %d 调用；待跑 %d，并发 %d"
        % (len(CELLS), args.reps, len(CELLS) * args.reps,
           len(tasks), args.workers))
    log("=" * 78)

    def flush(rows, errrows):
        dst.write_text(json.dumps(list(rows) + list(errrows),
                                  ensure_ascii=False, indent=1))

    report = list(done.values())
    t0 = time.time()
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one_call, cli, m, c, v, ms, s, args.max_tokens): k
                    for (m, c, v, ms, s, k) in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if r.get("error"):
                    errs[_key(r)] = r
                else:
                    r["batch"] = "p2b"      # 与 P2 的整数批次区分
                    done[_key(r)] = r
                report = list(done.values())
                flush(report, errs.values())
                if i % 10 == 0:
                    el = time.time() - t0
                    log("  —— %d/%d  已用 %.0fs  剩余 %.0fs"
                        % (i, len(tasks), el, el / i * (len(tasks) - i)))
    flush(report, errs.values())

    good = [r for r in report if "blank" in r and not r.get("error")]
    log("\nP2b 完成：有效 %d，error %d" % (len(good), len(errs)))
    for cid, variant in CELLS:
        sub = [r for r in good if r["cid"] == cid and r["variant"] == variant]
        n = len(sub)
        b = sum(1 for r in sub if r["blank"])
        log("  %s %s: %d/%d = %.0f%%" % (cid, variant, b, n,
                                         100 * b / n if n else 0))
    log("明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
