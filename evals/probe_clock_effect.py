#!/usr/bin/env python3
"""Pin the environment block and re-measure GAIA-096 (iv), the empty block.

Why this probe exists
=====================
The multi-date batches showed the empty block of GAIA-096 climbing from 5.5%
before 2026-11-04 to 31.9% from that day on (Fisher p = 1.4e-4), while the
empty blocks of GAIA-008 and GAIA-095 stayed at 0/10 every single batch. A
change that hits one question and not the other three is not a common cause.

But there is a confound I found while reading the prompt code:
`build_summary_system()` injects the *live* clock and city on every call, so
the serialized prompt differs in every batch. That means the "date effect" the
multi-batch design is meant to measure and "the timestamp written into the
prompt" are the same variable -- they cannot be separated by that design. And
in principle a changed date line could itself move the blank rate.

This probe separates them with three arms on the same cell, same block, same
question, interleaved at random inside one process:

  live    the real clock, exactly what every earlier batch sent.
          Reproduces the current condition.
  fixed_today   the environment block frozen at a recent timestamp.
          Same date family as `live`, different instant.
  fixed_old     the environment block frozen at an older timestamp, from before
          the 11-04 step. If the date line drives the blanks, this arm drops
          back towards the old 5.5% level.

Reading the result
------------------
  live ~= fixed_today ~= fixed_old, all high   -> the clock is not the cause;
      the cell itself changed state on 11-04.
  fixed_old low, the other two high            -> the date line drives it; the
      multi-batch "date effect" is partly the injected timestamp, and the
      design needs the clock pinned before it can claim anything about dates.
  live >> fixed_today                          -> something about the live
      instant matters; the step is not a date-line effect at all.

Nothing here is retried into the report: a transport failure is recorded as a
failure, so a flattering subset cannot be selected after the fact.

Usage
-----
  evals/probe_clock_effect.py --reps 30 --out probe_clock_20261110.json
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

from evals.run_batch_variance import (  # noqa: E402
    CONTROL, OUT, RESULT, _breaker, _now_ms, _write_lock, log, load_key,
)
from evals.diag_tag_cross_model import build_variants  # noqa: E402
from evals.run_epoch_reps10 import _load_answer_format_hint  # noqa: E402

# (iv) empty block -- the cell whose rate moved.
VARIANT = "\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)"
CID = "GAIA-096"

# The two frozen instants. They are written out in full rather than derived from
# a date argument so the prompt text is reproducible byte for byte from this file.
FIXED_TODAY = ("[\u73af\u5883\u4fe1\u606f]\n"
               "\u5f53\u524d\u65e5\u671f\u65f6\u95f4\uff1a2026-11-10 09:00:00 CST"
               "\uff08\u661f\u671f\u4e8c\uff09\n"
               "\u7528\u6237\u6240\u5728\u57ce\u5e02\uff08IP \u63a8\u6d4b\uff09\uff1a"
               "Singapore, Singapore, SG")
FIXED_OLD = ("[\u73af\u5883\u4fe1\u606f]\n"
             "\u5f53\u524d\u65e5\u671f\u65f6\u95f4\uff1a2026-10-27 09:00:00 CST"
             "\uff08\u661f\u671f\u4e8c\uff09\n"
             "\u7528\u6237\u6240\u5728\u57ce\u5e02\uff08IP \u63a8\u6d4b\uff09\uff1a"
             "Singapore, Singapore, SG")

ARMS = ("live", "fixed_today", "fixed_old")


def one(cli, model, msgs, arm, rep, max_tokens, sha):
    last = None
    for _try in range(5):
        if _breaker.tripped:
            return dict(model=model, cid=CID, variant=VARIANT, arm=arm, rep=rep,
                        error="aborted: breaker tripped", prompt_sha256=sha,
                        submitted_at_ms=_now_ms())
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
            log("    %-11s r%-2d %-14s finish=%-8s %5dms"
                % (arm, rep, "\u7a7a" if not content
                   else "\u6709\u7b54\u6848 %d\u5b57" % len(content), fin, t1 - t0))
            return dict(model=model, cid=CID, variant=VARIANT, arm=arm, rep=rep,
                        blank=not content, finish_reason=fin,
                        reasoning_chars=len(reason),
                        submitted_at_ms=t0, returned_at_ms=t1,
                        latency_ms=t1 - t0, prompt_sha256=sha,
                        content_preview=content[:200])
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(4 * (_try + 1))
    err = "%s: %s" % (type(last).__name__, str(last)[:200])
    _breaker.record_fail(err)
    log("    %-11s r%-2d \U0001f4a5 %s" % (arm, rep, err[:70]))
    return dict(model=model, cid=CID, variant=VARIANT, arm=arm, rep=rep,
                error=err, prompt_sha256=sha, submitted_at_ms=_now_ms())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--reps", type=int, default=30, help="calls per arm")
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = load_key()
    if not key:
        log("no API key")
        return 1

    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message
    from evals.datasets import load_gaia

    hint = _load_answer_format_hint()
    rows_src = json.loads(RESULT.read_text())
    case = {c.cid: c for c in load_gaia()}[CID]
    al = next(x for x in rows_src
              if x["cid"] == CID and x.get("arm") == "agentloop" and x.get("blank"))
    block = build_variants(al.get("hop_facts") or [])[VARIANT]
    user_msg = build_user_message(case.question, block)

    # One message list per arm. The live arm is rendered once here and reused,
    # so every call in it carries the same instant -- otherwise the arm would
    # vary in two ways at once and no longer be a single condition.
    systems = {
        "live": build_summary_system() + hint,
        "fixed_today": build_summary_system(context=FIXED_TODAY) + hint,
        "fixed_old": build_summary_system(context=FIXED_OLD) + hint,
    }
    shas = {}
    tasks = []
    for arm in ARMS:
        msgs = [{"role": "system", "content": systems[arm]},
                {"role": "user", "content": user_msg}]
        sha = hashlib.sha256(
            json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        shas[arm] = sha
        for rep in range(1, args.reps + 1):
            tasks.append((arm, rep, msgs, sha))

    rng = random.Random(args.seed)
    rng.shuffle(tasks)                    # interleave the arms

    log("clock probe: %d arms x %d reps = %d calls, cell %s %s"
        % (len(ARMS), args.reps, len(tasks), CID, VARIANT))
    for arm in ARMS:
        log("  arm %-11s sha=%s" % (arm, shas[arm][:12]))
    log("  live system prompt date line: %s"
        % next((ln for ln in systems["live"].splitlines() if "\u65e5\u671f" in ln), "?"))
    if args.dry_run:
        log("dry run: nothing sent")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out
    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=90.0, max_retries=0)

    rows = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, cli, args.model, msgs, arm, rep,
                          args.max_tokens, sha): (arm, rep)
                for (arm, rep, msgs, sha) in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            with _write_lock:
                dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            if i % 10 == 0:
                el = time.time() - started
                log("  -- %d/%d  %.0fs elapsed  ~%.0fs left"
                    % (i, len(tasks), el, el / i * (len(tasks) - i)))

    meta = dict(batch="clock_probe", model=args.model, reps=args.reps,
                seed=args.seed, arms=list(ARMS), prompt_sha256=shas,
                live_system=systems["live"], fixed_today=FIXED_TODAY,
                fixed_old=FIXED_OLD, started_at_ms=int(started * 1000),
                finished_at_ms=_now_ms(), wall_seconds=round(time.time() - started, 1),
                note=("pins the injected environment block to separate the date "
                      "line from the cell's own state"))
    dst.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1))

    log("")
    log("arm            blank / valid")
    for arm in ARMS:
        v = [r for r in rows if r["arm"] == arm and not r.get("error")]
        b = sum(bool(r["blank"]) for r in v)
        log("  %-12s %3d / %-3d = %5.1f%%   (%d failed)"
            % (arm, b, len(v), 100 * b / max(len(v), 1),
               sum(1 for r in rows if r["arm"] == arm and r.get("error"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
