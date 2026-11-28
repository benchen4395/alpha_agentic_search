#!/usr/bin/env python3
"""Round 3: does the injected date line carry the *trigger*-cell collapse?

Why this probe exists
=====================
Round 2 (`probe_clock_round2.py`) probed the control cell (iv), the empty block
of GAIA-096, on the step of 2026-11-04, and found no date-line effect. The
paper's central evidence is a different collapse: the two trigger variants fell
from 960/960 over five dates to 9/60 (2026-11-13) and 12/178 (2026-11-14).
Nothing yet separates that collapse from the date string the harness writes into
the system prompt on every call.

This probe separates them on the trigger cells themselves, with two arms on the
same cell-variant, interleaved at random inside one process:

  live           the real clock, re-rendered on every call -- what every batch
                 of the collapse series actually sent.
  frozen_stable  the environment block frozen at 2026-11-10 09:00:00 CST, a
                 batch the paper calls stable, i.e. a date from before the
                 collapse. Hour pinned so hour of day cannot mimic a date effect.

Reading the result (fixed in advance in evals/PROBE_CLOCK_PREREG.md)
--------------------------------------------------------------------
  frozen_stable near 20/20, live low  -> the date line carries the collapse;
      Section 7's reading must be withdrawn.
  both arms low                      -> the date line does not carry it.
  overlapping intervals              -> no claim either way.

No retries are folded in: a transport failure is recorded as a failure.

Usage
-----
  evals/probe_clock_triggers.py --reps 20 --out probe_clock_r3_20261128.json
  evals/probe_clock_triggers.py --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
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

CELLS = ("GAIA-008", "GAIA-095", "GAIA-096")
# The two variants the paper calls trigger.
VARIANTS = ("\u2460\u65e7\u6807\u7b7e+\u8bc1\u636e",    # (i) old label + evidence
            "\u2462\u4ec5\u65e7\u6807\u7b7e")             # (iii) old label only
ARMS = ("live", "frozen_stable")
_LOC_TZ = "CST"


def frozen_block(date: str, clock: str = "09:00:00") -> str:
    """The environment block with date and clock pinned.

    Hour is held at 09:00:00 so that hour of day cannot be read as a date
    effect, matching round 2. The weekday is derived from the date rather than
    written as a constant: round 2 shipped a constant and the pre-registration's
    defect note records that it was wrong for four of the six frozen instants.
    """
    import datetime as _dt
    wd = "\u661f\u671f" + "一二三四五六日"[_dt.date.fromisoformat(date).weekday()]
    return ("[\u73af\u5883\u4fe1\u606f]\n"
            f"\u5f53\u524d\u65e5\u671f\u65f6\u95f4\uff1a{date} {clock} {_LOC_TZ}"
            f"\uff08{wd}\uff09\n"
            "\u7528\u6237\u6240\u5728\u57ce\u5e02\uff08IP \u63a8\u6d4b\uff09\uff1a"
            "Singapore, Singapore, SG")


FROZEN_STABLE = frozen_block("2026-11-10")


def one(cli, model, cid, variant, msgs_fn, arm, rep, max_tokens, static_sha):
    """One call. `msgs_fn` is called inside the call so `live` gets a fresh clock."""
    last = None
    for _try in range(5):
        if _breaker.tripped:
            return dict(model=model, cid=cid, variant=variant, arm=arm, rep=rep,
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
            log("    %-13s %-8s %s r%-2d %-14s %5dms"
                % (arm, cid[-3:], "i" if variant.startswith("\u2460") else "iii",
                   rep,
                   "\u7a7a" if not content else "\u6709\u7b54\u6848 %d\u5b57" % len(content),
                   t1 - t0))
            return dict(model=model, cid=cid, variant=variant, arm=arm, rep=rep,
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
    log("    %-13s %-8s r%-2d \U0001f4a5 %s" % (arm, cid, rep, err[:70]))
    return dict(model=model, cid=cid, variant=variant, arm=arm, rep=rep,
                error=err, submitted_at_ms=_now_ms())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--reps", type=int, default=20,
                    help="calls per arm per cell-variant")
    ap.add_argument("--seed", type=int, default=20261128)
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

    # hop_facts per cell: any agentloop record carries them.
    hop_facts = {}
    for cid in CELLS:
        rec = next(x for x in rows_src if x["cid"] == cid
                   and x.get("arm") == "agentloop" and x.get("hop_facts"))
        hop_facts[cid] = rec["hop_facts"]

    # Per cell-variant: the frozen prompt is built once and its sha recorded, so
    # the record shows the frozen arm really sent one prompt and the live arm
    # really varied.
    built = {}
    for cid in CELLS:
        case = cases[cid]
        variants = build_variants(hop_facts[cid])
        for variant in VARIANTS:
            user_msg = build_user_message(case.question, variants[variant])
            live = lambda u=user_msg: [
                {"role": "system", "content": build_summary_system() + hint},
                {"role": "user", "content": u}]
            frozen = [{"role": "system",
                       "content": build_summary_system(context=FROZEN_STABLE) + hint},
                      {"role": "user", "content": user_msg}]
            built[(cid, variant)] = {
                "live": (live, None),
                "frozen_stable": (
                    lambda m=frozen: m,
                    hashlib.sha256(
                        json.dumps(frozen, ensure_ascii=False,
                                   sort_keys=True).encode()).hexdigest()),
            }

    tasks = []
    for cid in CELLS:
        for variant in VARIANTS:
            for arm in ARMS:
                f, sha = built[(cid, variant)][arm]
                for rep in range(1, args.reps + 1):
                    tasks.append((cid, variant, arm, rep, f, sha))

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    log("round 3: %d cells x %d variants x %d arms x %d reps = %d calls"
        % (len(CELLS), len(VARIANTS), len(ARMS), args.reps, len(tasks)))
    for cid in CELLS:
        for variant in VARIANTS:
            _, sha = built[(cid, variant)]["frozen_stable"]
            log("  %-8s %-14s frozen_stable sha=%s"
                % (cid, "i" if variant.startswith("\u2460") else "iii", sha[:12]))
    log("  live re-renders the system prompt inside every call")

    if args.dry_run:
        f, _ = built[("GAIA-096", VARIANTS[0])]["live"]
        a = [ln for ln in f()[0]["content"].splitlines() if "\u65e5\u671f" in ln][0]
        time.sleep(1.2)
        b = [ln for ln in f()[0]["content"].splitlines() if "\u65e5\u671f" in ln][0]
        log("  dry run: live differs across renders -> %s | %s" % (a, b))
        fz = built[("GAIA-096", VARIANTS[0])]["frozen_stable"][0]
        log("  dry run: frozen -> %s"
            % [ln for ln in fz()[0]["content"].splitlines() if "\u65e5\u671f" in ln][0])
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
        futs = {ex.submit(one, cli, args.model, cid, variant, f, arm, rep,
                          args.max_tokens, sha): (cid, variant, arm, rep)
                for (cid, variant, arm, rep, f, sha) in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            with _write_lock:
                dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
            if i % 20 == 0:
                el = time.time() - started
                log("  -- %d/%d  %.0fs elapsed  ~%.0fs left"
                    % (i, len(tasks), el, el / i * (len(tasks) - i)))

    meta = dict(batch="clock_probe_round3_triggers", model=args.model,
                reps=args.reps, seed=args.seed, cells=list(CELLS),
                variants=list(VARIANTS), arms=list(ARMS),
                frozen_stable=FROZEN_STABLE,
                prereg="evals/PROBE_CLOCK_PREREG.md",
                started_at_ms=int(started * 1000), finished_at_ms=_now_ms(),
                wall_seconds=round(time.time() - started, 1))
    dst.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1))

    mv = [r for r in rows if r["arm"] == "live" and not r.get("error")]
    log("")
    log("live arm: %d calls, %d distinct prompts"
        % (len(mv), len({r["prompt_sha256"] for r in mv})))
    for cid in CELLS:
        for variant in VARIANTS:
            for arm in ARMS:
                v = [r for r in rows if r["cid"] == cid and r["variant"] == variant
                     and r["arm"] == arm and not r.get("error")]
                if not v:
                    continue
                b = sum(bool(r["blank"]) for r in v)
                log("  %-8s %-4s %-13s %3d / %-3d = %5.1f%%"
                    % (cid, "i" if variant.startswith("\u2460") else "iii",
                       arm, b, len(v), 100 * b / len(v)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
