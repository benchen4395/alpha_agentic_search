#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2：独立验证批次采集器。

与 `run_epoch_reps10.py` 的唯一差别是**批次语义**：那里的 `batch` 字段由
`attempt <= 5` 推出（A/B 两批），这里由命令行显式给出 `--batch N`，因为
P2 需要在同一天采四个互相独立的批次，且每批内部只有 5 次重复。

prompt 构造、变体、消息、判据全部复用 `run_epoch_reps10` 的同源路径，
不重新实现，以保证与 epoch 1–5 可比。

用法
════
  KMP_DUPLICATE_LIB_OK=TRUE /opt/anaconda3/envs/search-agent/bin/python \
      evals/run_p2_batches.py --batch 1 --workers 5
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True,
                    help="批次编号 1..N；写入 p2_batch<N>.json")
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--reps", type=int, default=5,
                    help="本批每格调用次数，预注册固定为 5")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / ("p2_batch%d.json" % args.batch)

    # ── 断点续跑：同批次内以 (model,cid,variant,attempt) 为键 ──
    done: dict = {}
    errs: dict = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error"):
                    errs[_key(r)] = r      # error 行也保留，不静默丢弃
                    continue
                if "blank" not in r:
                    continue
                done[_key(r)] = r
        except Exception as e:
            log("⚠️ 旧文件无法解析，另起：%s" % e)
            dst = OUT / ("p2_batch%d.corrupt.json" % args.batch)
        log("✓ 续跑：批次 %d 已有 %d 条有效、%d 条 error"
            % (args.batch, len(done), len(errs)))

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

    log("\n批次 %d：%d 格 × %d 次 = %d 调用；待跑 %d，并发 %d"
        % (args.batch, len(per_cid) * 6, args.reps,
           len(per_cid) * 6 * args.reps, len(tasks), args.workers))
    log("=" * 78)

    def flush(rows, errrows=()):
        dst.write_text(json.dumps(list(rows) + list(errrows),
                                  ensure_ascii=False, indent=1))

    report = list(done.values())
    t0 = time.time()
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one_call, cli, m, c, v, ms, a, args.max_tokens): k
                    for (m, c, v, ms, a, k) in tasks}
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if r.get("error"):
                    errs[_key(r)] = r      # 失败也落盘，供 §8 排除计数
                else:
                    # 覆盖 run_epoch_reps10 的 A/B 推断，改为显式批次号
                    r["batch"] = args.batch
                    done[_key(r)] = r
                report = list(done.values())
                flush(report, errs.values())
                if i % 15 == 0:
                    el = time.time() - t0
                    log("  —— 批次 %d 进度 %d/%d  已用 %.0fs  剩余 %.0fs"
                        % (args.batch, i, len(tasks), el,
                           el / i * (len(tasks) - i)))
    flush(report, errs.values())

    good = [r for r in report if "blank" in r and not r.get("error")]
    errs = [r for r in report if r.get("error")]
    log("\n批次 %d 完成：总记录 %d（有效 %d，error %d）"
        % (args.batch, len(report), len(good), len(errs)))
    tot = sum(1 for r in good if r.get("blank"))
    log("空白 %d/%d = %.2f%%" % (tot, len(good),
                                100 * tot / len(good) if good else 0))
    log("明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
