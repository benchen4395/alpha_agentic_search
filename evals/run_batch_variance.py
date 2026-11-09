#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One batch of the within-day / between-day variance experiment.

Why this is a separate script
=============================
`run_epoch_reps10.py` measures a whole 18-cell grid once and is the right tool
for a reading. This experiment is the other shape: the same cells measured
several times per day, in batches separated by hours, so that the spread
*between batches on one date* can be compared with the spread *between dates*.
The paper's open question (Section 7.1, Section 8) is exactly that comparison,
and the existing series cannot answer it because a date contributes essentially
one batch.

What is held fixed
==================
The prompts are byte-identical to the existing series: `build_summary_system()`
plus `_ANSWER_FORMAT_HINT` plus `build_user_message()`, the same construction
`run_epoch_reps10.py` uses. `build_variants()` supplies the six cells. This is a
re-measurement of the same thing, not a new task.

What is added
=============
  * a batch label and the planned/submitted/returned timestamps per call, so
    batch membership is recorded rather than inferred;
  * `prompt_sha256` over the exact serialized messages, which the earlier
    readings do not carry (Appendix C records that gap);
  * failures and retries are written, not dropped -- a call that never returns
    is part of the denominator story;
  * within-batch order is randomized from a recorded seed, so a batch is not
    submitted in variant blocks.

Interpretation guard
====================
A batch is an *independently scheduled* measurement, not an independent draw
from the endpoint's state. Calls within a batch still share whatever the
endpoint serves during those minutes. The analysis script treats batch as a
random effect and does not claim more.

Usage
=====
  python evals/run_batch_variance.py --batch B1 --reps-trigger 10 \
      --out batch_20261107_B1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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
from evals.run_epoch_reps10 import Breaker, _load_answer_format_hint  # noqa: E402

_print_lock = threading.Lock()
_write_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


_breaker = Breaker(max_consecutive=3)

# Trigger cells are the two variants the paper calls trigger in Section 7.
# Keeping the classification in one place means the runner and the analysis
# cannot drift apart.
TRIGGER = ("\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e",          # (i) old label + evidence
           "\u2462\u4ec5\u65e7\u6807\u7b7e")                   # (iii) old label only
# Control cells: (v) the same evidence under the new label, and (iv) the empty
# block. (v) is the closest matched control; (iv) is the canary -- if it responds
# blank too, the batch is broken rather than the trigger firing.
CONTROL = ("\u2464\u65b0\u6807\u7b7e+\u8bc1\u636e",           # (v) new label + evidence
           "\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)")     # (iv) empty block


def _now_ms() -> int:
    return int(time.time() * 1000)


def one_call(cli, model, cid, variant, msgs, rep, max_tokens, prompt_sha):
    """One call, retried on transport failure. Failures are returned, not dropped."""
    last_err = None
    for _try in range(5):
        if _breaker.tripped:
            return {"model": model, "cid": cid, "variant": variant, "rep": rep,
                    "error": "aborted: network breaker tripped",
                    "prompt_sha256": prompt_sha, "submitted_at_ms": _now_ms()}
        try:
            t0 = _now_ms()
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            t1 = _now_ms()
            _breaker.record_ok()
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            try:
                rt = int(rsp.usage.completion_tokens_details.reasoning_tokens)
            except Exception:
                rt = None
            log("    %-14s %-16s r%-2d %-14s finish=%-8s %5dms"
                % (model, variant, rep,
                   "\u7a7a" if not content else "\u6709\u7b54\u6848 %d\u5b57" % len(content),
                   fin, t1 - t0))
            return {"model": model, "cid": cid, "variant": variant, "rep": rep,
                    "blank": not content, "finish_reason": fin,
                    "reasoning_tokens": rt, "reasoning_chars": len(reason),
                    "submitted_at_ms": t0, "returned_at_ms": t1,
                    "latency_ms": t1 - t0,
                    "prompt_sha256": prompt_sha,
                    "content_preview": content[:200]}
        except Exception as e:
            last_err = e
            time.sleep(4 * (_try + 1))
    err_txt = "%s: %s" % (type(last_err).__name__, str(last_err)[:200])
    _breaker.record_fail(err_txt)
    log("    %-14s %-16s r%-2d \U0001f4a5 %s" % (model, variant, rep, err_txt[:70]))
    return {"model": model, "cid": cid, "variant": variant, "rep": rep,
            "error": err_txt, "prompt_sha256": prompt_sha,
            "submitted_at_ms": _now_ms()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--batch", required=True, help="batch label, e.g. B1")
    ap.add_argument("--reps-trigger", type=int, default=10)
    ap.add_argument("--reps-control", type=int, default=10)
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these variant keys (for a cheap probe)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="", help="free text recorded with the batch")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out

    # -- resume ------------------------------------------------------------
    done = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error") or "blank" not in r:
                    continue
                done[(r["model"], r["cid"], r["variant"], r["rep"])] = r
        except Exception as e:
            log("old file unparseable, writing elsewhere: %s" % e)
            dst = OUT / args.out.replace(".json", ".corrupt.json")
        log("resume: %d completed records" % len(done))

    key = load_key()
    if not key:
        log("no API key")
        return 1

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message
    from evals.datasets import load_gaia

    hint = _load_answer_format_hint()
    rows_src = json.loads(RESULT.read_text())
    cases = {c.cid: c for c in load_gaia()}

    # -- build the task list ----------------------------------------------
    tasks = []
    plan = {}
    for cid in args.cids:
        al = next((x for x in rows_src
                   if x["cid"] == cid and x.get("arm") == "agentloop"
                   and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("skip %s (no blank record or no question)" % cid)
            continue
        variants = build_variants(al.get("hop_facts") or [])
        for name, block in variants.items():
            is_trig = name in TRIGGER
            is_ctrl = name in CONTROL
            if not (is_trig or is_ctrl):
                continue
            if args.only and name not in args.only:
                continue
            reps = args.reps_trigger if is_trig else args.reps_control
            msgs = [{"role": "system", "content": build_summary_system() + hint},
                    {"role": "user", "content": build_user_message(case.question, block)}]
            sha = hashlib.sha256(
                json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            plan["%s|%s" % (cid, name)] = dict(
                cid=cid, variant=name, trigger=is_trig, reps=reps,
                block_chars=len(block), prompt_sha256=sha)
            for rep in range(1, reps + 1):
                k = (models[0], cid, name, rep)
                if k in done:
                    continue
                tasks.append((cid, name, msgs, rep, sha))

    if not tasks:
        log("nothing to run")
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(tasks)          # interleave variants within the batch

    n_trig = sum(1 for p in plan.values() if p["trigger"]) * args.reps_trigger
    log("batch %s: %d cells, %d calls (%d trigger)  seed %d"
        % (args.batch, len(plan), len(tasks), n_trig, args.seed))
    if args.dry_run:
        for cid, name, _m, rep, sha in tasks[:8]:
            log("  would call %s %s r%d sha=%s" % (cid, name, rep, sha[:12]))
        log("dry run: %d calls not sent" % len(tasks))
        return 0

    from openai import OpenAI
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=90.0, max_retries=0)

    def flush(rows):
        with _write_lock:
            dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    report = list(done.values())
    started = time.time()
    batch_meta = dict(batch=args.batch, planned_calls=len(tasks), seed=args.seed,
                      note=args.note, started_at_ms=_now_ms(), plan=plan)

    aborted = False
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one_call, cli, models[0], cid, name, msgs, rep,
                          args.max_tokens, sha): (cid, name, rep)
                for (cid, name, msgs, rep, sha) in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            r["batch"] = args.batch
            if not r.get("error") and "blank" in r:
                done[(r["model"], r["cid"], r["variant"], r["rep"])] = r
                report = list(done.values())
            else:
                report = list(done.values()) + [r]   # keep the failure visible
            flush(report)
            if _breaker.tripped and not aborted:
                aborted = True
                log("breaker tripped after %d/%d; completed records are on disk"
                    % (len(done), len(tasks)))
                for p in futs:
                    p.cancel()
            if i % 10 == 0:
                el = time.time() - started
                log("  -- %d/%d  %.0fs elapsed  ~%.0fs left"
                    % (i, len(tasks), el, el / i * (len(tasks) - i)))

    flush(report)
    batch_meta["finished_at_ms"] = _now_ms()
    batch_meta["wall_seconds"] = round(time.time() - started, 1)
    (OUT / args.out.replace(".json", ".meta.json")).write_text(
        json.dumps(batch_meta, ensure_ascii=False, indent=1))

    good = [r for r in report if "blank" in r and not r.get("error")]
    errs = [r for r in report if r.get("error")]
    log("\nbatch %s done: %d valid, %d error, %.0fs"
        % (args.batch, len(good), len(errs), time.time() - started))
    grp = {}
    for r in good:
        g = grp.setdefault(r["variant"], [0, 0])
        g[1] += 1
        g[0] += bool(r["blank"])
    for v in sorted(grp):
        b, n = grp[v]
        log("  %-16s %2d/%-2d = %6.1f%%" % (v, b, n, 100.0 * b / n))
    return 0 if not aborted else 3


if __name__ == "__main__":
    raise SystemExit(main())
