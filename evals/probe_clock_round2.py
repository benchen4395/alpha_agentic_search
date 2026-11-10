#!/usr/bin/env python3
"""Round 2 of the prompt-clock probe. See evals/PROBE_CLOCK_PREREG.md.

Round 1 rendered the live arm once and reused it, so it only showed that a
different timestamp *value* matters. This version re-renders the system prompt
inside every call for the `moving` arm, which is what makes the "a moving clock"
claim testable. It also runs two cells that never showed the step, and a small
dose curve over frozen instants.

Three arms x three cells x N reps, plus a dose curve on GAIA-096, all shuffled
together so no arm owns a stretch of wall-clock time.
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
    OUT, RESULT, _breaker, _now_ms, _write_lock, log, load_key,
)
from evals.diag_tag_cross_model import build_variants  # noqa: E402
from evals.run_epoch_reps10 import _load_answer_format_hint  # noqa: E402

VARIANT = "\u2463\u7a7a\u5757(\u57fa\u7ebf\u5bf9\u7167)"   # (iv) empty block
CELLS = ("GAIA-096", "GAIA-095", "GAIA-008")
ARMS = ("moving", "frozen_now", "frozen_old")

_LOC_TZ = "CST"


def frozen_block(date: str, clock: str = "09:00:00") -> str:
    """The environment block with date and clock pinned.

    Hour is held at 09:00:00 for every frozen instant so that hour of day cannot
    be read as a date effect.
    """
    return ("[\u73af\u5883\u4fe1\u606f]\n"
            f"\u5f53\u524d\u65e5\u671f\u65f6\u95f4\uff1a{date} {clock} {_LOC_TZ}"
            "\uff08\u661f\u671f\u4e8c\uff09\n"
            "\u7528\u6237\u6240\u5728\u57ce\u5e02\uff08IP \u63a8\u6d4b\uff09\uff1a"
            "Singapore, Singapore, SG")


FROZEN_NOW = frozen_block("2026-11-10")
FROZEN_OLD = frozen_block("2026-10-27")
DOSE_DATES = ("2026-10-14", "2026-11-03", "2026-11-07")


def one(cli, model, cid, msgs_fn, arm, rep, max_tokens, static_sha):
    """One call. `msgs_fn` is called here so the `moving` arm gets a fresh clock.

    For the frozen arms msgs_fn returns the same object every time; for `moving`
    it re-renders, so the timestamp advances between calls by construction. The
    sha of what was actually sent is computed per call and recorded, which is how
    the record shows the arm really did vary.
    """
    last = None
    for _try in range(5):
        if _breaker.tripped:
            return dict(model=model, cid=cid, variant=VARIANT, arm=arm, rep=rep,
                        error="aborted: breaker tripped",
                        submitted_at_ms=_now_ms())
        try:
            msgs = msgs_fn()
            sha = static_sha or hashlib.sha256(
                json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            t0 = _now_ms()
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            t1 = _now_ms()
            _breaker.record_ok()
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            log("    %-11s %-8s r%-2d %-14s %5dms"
                % (arm, cid[-3:], rep,
                   "\u7a7a" if not content else "\u6709\u7b54\u6848 %d\u5b57" % len(content),
                   t1 - t0))
            return dict(model=model, cid=cid, variant=VARIANT, arm=arm, rep=rep,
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
    log("    %-11s %-8s r%-2d \U0001f4a5 %s" % (arm, cid[-3:], rep, err[:70]))
    return dict(model=model, cid=cid, variant=VARIANT, arm=arm, rep=rep,
                error=err, submitted_at_ms=_now_ms())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--reps", type=int, default=30, help="calls per arm per cell")
    ap.add_argument("--dose-reps", type=int, default=20, help="calls per dose point")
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
    cases = {c.cid: c for c in load_gaia()}

    # Per cell: a factory for each arm. The `moving` factory re-renders on every
    # call; the frozen factories close over a fixed block.
    user_msgs, frozen_prompts = {}, {}
    for cid in CELLS:
        al = next(x for x in rows_src
                  if x["cid"] == cid and x.get("arm") == "agentloop" and x.get("blank"))
        case = cases[cid]
        block = build_variants(al.get("hop_facts") or [])[VARIANT]
        user_msgs[cid] = build_user_message(case.question, block)
        frozen_prompts[cid] = {}
        for arm, ctx in (("frozen_now", FROZEN_NOW), ("frozen_old", FROZEN_OLD)):
            frozen_prompts[cid][arm] = [{"role": "system",
                                         "content": build_summary_system(context=ctx) + hint},
                                        {"role": "user", "content": user_msgs[cid]}]

    def make_factory(cid, arm):
        if arm == "moving":
            def f():
                return [{"role": "system", "content": build_summary_system() + hint},
                        {"role": "user", "content": user_msgs[cid]}]
            return f, None
        msgs = frozen_prompts[cid][arm]
        return (lambda: msgs), hashlib.sha256(
            json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    tasks = []                                  # (cid, arm, rep, factory, sha)
    for cid in CELLS:
        for arm in ARMS:
            f, sha = make_factory(cid, arm)
            for rep in range(1, args.reps + 1):
                tasks.append((cid, arm, rep, f, sha))

    # Dose curve on the cell that stepped. Its own arm labels, so it never mixes
    # with the three-arm comparison above.
    dose = {}
    for d in DOSE_DATES:
        ctx = frozen_block(d)
        msgs = [{"role": "system", "content": build_summary_system(context=ctx) + hint},
                {"role": "user", "content": user_msgs["GAIA-096"]}]
        dose[d] = msgs
        sha = hashlib.sha256(
            json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        for rep in range(1, args.dose_reps + 1):
            tasks.append(("GAIA-096", "frozen_" + d, rep, (lambda m=msgs: m), sha))

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    log("round 2: %d cells x %d arms x %d reps + dose %d x %d = %d calls"
        % (len(CELLS), len(ARMS), args.reps, len(DOSE_DATES), args.dose_reps,
           len(tasks)))
    for cid in CELLS:
        for arm in ARMS:
            _, sha = make_factory(cid, arm)
            log("  %-8s %-11s sha=%s" % (cid, arm, (sha or "per-call")[:12]))
    log("  moving arm re-renders the system prompt inside every call")
    if args.dry_run:
        # Show the moving arm really advances.
        f, _ = make_factory("GAIA-096", "moving")
        a = [ln for ln in f()[0]["content"].splitlines() if "\u65e5\u671f" in ln][0]
        time.sleep(1.2)
        b = [ln for ln in f()[0]["content"].splitlines() if "\u65e5\u671f" in ln][0]
        log("  dry run: two renders differ -> %s | %s" % (a, b))
        log("  dry run: nothing sent")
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
        futs = {ex.submit(one, cli, args.model, cid, f, arm, rep,
                          args.max_tokens, sha): (cid, arm, rep)
                for (cid, arm, rep, f, sha) in tasks}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            with _write_lock:
                dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            if i % 20 == 0:
                el = time.time() - started
                log("  -- %d/%d  %.0fs elapsed  ~%.0fs left"
                    % (i, len(tasks), el, el / i * (len(tasks) - i)))

    meta = dict(batch="clock_probe_round2", model=args.model, reps=args.reps,
                dose_reps=args.dose_reps, seed=args.seed, cells=list(CELLS),
                arms=list(ARMS), dose_dates=list(DOSE_DATES),
                frozen_now=FROZEN_NOW, frozen_old=FROZEN_OLD,
                prereg="evals/PROBE_CLOCK_PREREG.md",
                started_at_ms=int(started * 1000), finished_at_ms=_now_ms(),
                wall_seconds=round(time.time() - started, 1))
    dst.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1))

    # Machine-check that the moving arm actually varied, so the write-up does not
    # have to assert it.
    mv = [r for r in rows if r["arm"] == "moving" and not r.get("error")]
    distinct = len({r["prompt_sha256"] for r in mv})
    log("")
    log("moving arm: %d calls, %d distinct prompts" % (len(mv), distinct))
    for cid in CELLS:
        for arm in ARMS + tuple("frozen_" + d for d in DOSE_DATES):
            v = [r for r in rows if r["arm"] == arm and r["cid"] == cid
                 and not r.get("error")]
            if not v:
                continue
            b = sum(bool(r["blank"]) for r in v)
            log("  %-8s %-22s %3d / %-3d = %5.1f%%"
                % (cid, arm, b, len(v), 100 * b / len(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
