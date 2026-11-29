#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent-provider experiment.

Motivation
----------
Every reading in the main isolation grid reaches deepseek-v4-pro through the
same internal gateway. That means model, routing layer, and capacity state are
confounded: a zero blank rate on the trigger variants could be a property of
the model, of the gateway's handling, or of both. The paper's limitations
section now flags this explicitly.

This script runs the same six trigger-cell prompts on deepseek-v4-pro via two
independent paths in the same session:

  gateway   -- https://INTERNAL_GATEWAY_REDACTED   (TOKENVERSE_API_KEY)
  native    -- https://api.deepseek.com                  (DEEPSEEK_API_KEY)

Both paths send identical bytes: same system prompt, same user message, same
max_tokens and temperature. Per-call records include endpoint, submission
timestamp, latency, and a SHA-256 of the full prompt, so the two paths can be
compared with no ambiguity about what was sent.

Expected result: both paths return ~0% blanks on the trigger variants, the
same as the existing nine-reading series. That eliminates "the gateway is what
suppresses the trigger phenotype on DeepSeek" as an alternative explanation.

Usage
-----
  source ~/.bash_profile   # provides TOKENVERSE_API_KEY and DEEPSEEK_API_KEY
  KMP_DUPLICATE_LIB_OK=TRUE python evals/run_native_provider.py [--reps 10]

Output
------
  evals/out/native_provider_deepseek.json   -- one record per call
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    RESULT as GRID_RESULT, build_variants, load_key,
)
from evals.run_epoch_reps10 import log                           # noqa: E402
from evals.datasets import load_gaia                             # noqa: E402
from src.configs.prompts import build_summary_system              # noqa: E402
from src.pipeline.evidence import build_user_message             # noqa: E402

try:
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
except ImportError:
    _ANSWER_FORMAT_HINT = ""

try:
    from openai import OpenAI
except ImportError:
    print("需要 openai SDK: pip install openai", file=sys.stderr)
    raise SystemExit(2)

# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
GATEWAY_URL  = os.getenv("TOKENVERSE_BASE_URL",
                          "https://INTERNAL_GATEWAY_REDACTED")
NATIVE_URL   = os.getenv("DEEPSEEK_BASE_URL",
                          "https://api.deepseek.com")
MODEL        = "deepseek-v4-pro"

# The six trigger cells from the main isolation grid.
# Variants ① and ③ are the two trigger conditions; the rest are controls.
TRIGGER_CELLS = [
    ("GAIA-095", "①旧标签+证据"),
    ("GAIA-095", "③仅旧标签"),
    ("GAIA-008", "①旧标签+证据"),
    ("GAIA-008", "③仅旧标签"),
    ("GAIA-096", "①旧标签+证据"),
    ("GAIA-096", "③仅旧标签"),
]

# Include the empty-block baseline for each question so we can compute a
# within-session trigger-vs-control contrast on each path.
CONTROL_CELLS = [
    ("GAIA-095", "④空块(基线对照)"),
    ("GAIA-008", "④空块(基线对照)"),
    ("GAIA-096", "④空块(基线对照)"),
]

CELLS = TRIGGER_CELLS + CONTROL_CELLS

OUT = ROOT / "evals" / "out"


def sha256_msgs(msgs: list[dict]) -> str:
    s = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def one_call(client: "OpenAI", endpoint_label: str,
             cid: str, variant: str, msgs: list[dict],
             seq: int, max_tokens: int,
             attempts: int = 3) -> dict:
    """One request, retried on transport errors.

    The gateway drops connections under concurrency (its own instability is a
    documented finding of the paper), so a transport error here is not a datum:
    it is a lost sample and must be retried rather than recorded as a null. Only
    connection-level failures are retried; a 4xx is a real answer and is kept.
    """
    t0 = time.time()
    rec: dict = {
        "endpoint": endpoint_label,
        "model": MODEL,
        "cid": cid,
        "variant": variant,
        "seq": seq,
        "ts": t0,
        "prompt_hash": sha256_msgs(msgs),
    }
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        latency = time.time() - t0
        choice = resp.choices[0]
        content = choice.message.content or ""
        finish = choice.finish_reason or ""
        blank = (content.strip() == "" and finish == "stop")
        rec.update({
            "blank": blank,
            "content_len": len(content),
            "finish_reason": finish,
            "latency": round(latency, 3),
            "prompt_tokens": resp.usage.prompt_tokens if resp.usage else None,
            "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
        })
    except Exception as e:
        msg = str(e)
        transient = ("Connection error" in msg or "timeout" in msg.lower()
                     or "timed out" in msg.lower() or "429" in msg)
        if transient and attempts > 1:
            time.sleep(5.0 + 3.0 * (3 - attempts))   # 5s, 8s backoff
            return one_call(client, endpoint_label, cid, variant, msgs,
                            seq, max_tokens, attempts - 1)
        rec["error"] = msg[:300]
        rec["transient"] = transient
        rec["latency"] = round(time.time() - t0, 3)
    return rec


def print_summary(records: list[dict]) -> None:
    log("\n%-40s %-8s %-8s %s" % ("cell (endpoint)", "blanks", "valid", "rate"))
    log("-" * 68)
    for ep in ("gateway", "native"):
        for cid, variant in CELLS:
            sub = [r for r in records
                   if r.get("endpoint") == ep
                   and r.get("cid") == cid
                   and r.get("variant") == variant
                   and "blank" in r]
            if not sub:
                continue
            b = sum(1 for r in sub if r["blank"])
            n = len(sub)
            label = "%s %s (%s)" % (cid, variant[:6], ep)
            log("  %-40s %3d/%-4d  %.0f%%" % (label, b, n, 100 * b / n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10,
                    help="calls per cell per endpoint (default 10)")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261128,
                    help="seed for the interleaving shuffle")
    ap.add_argument("--dry-run", action="store_true",
                    help="print task list without running")
    args = ap.parse_args()

    # -- credentials -------------------------------------------------
    gw_key = load_key()
    if not gw_key:
        # fall back to env directly
        gw_key = os.environ.get("TOKENVERSE_API_KEY", "")
    nat_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not gw_key:
        log("❌ gateway key (TOKENVERSE_API_KEY) not found")
        return 1
    if not nat_key:
        log("❌ native key (DEEPSEEK_API_KEY) not found")
        return 1

    gw_client  = OpenAI(base_url=GATEWAY_URL, api_key=gw_key,
                        timeout=150.0, max_retries=0)
    nat_client = OpenAI(base_url=NATIVE_URL,  api_key=nat_key,
                        timeout=150.0, max_retries=0)

    # -- load existing results for resume ----------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "native_provider_deepseek.json"
    done: dict = {}
    if dst.exists():
        try:
            existing = json.loads(dst.read_text())
            for r in existing:
                if "blank" in r and not r.get("error"):
                    k = (r["endpoint"], r["cid"], r["variant"], r["seq"])
                    done[k] = r
            log("✓ resume: %d valid records already on disk" % len(done))
        except Exception as e:
            log("⚠️  could not read existing results: %s" % e)

    # -- build prompts -----------------------------------------------
    if not GRID_RESULT.exists():
        log("❌ %s not found; run diag_tag_cross_model first" % GRID_RESULT)
        return 1
    rows_src = json.loads(GRID_RESULT.read_text())
    cases = {c.cid: c for c in load_gaia()}

    sys_prompt = build_summary_system() + _ANSWER_FORMAT_HINT
    variants_by_cid: dict[str, dict] = {}
    for cid, _ in CELLS:
        if cid in variants_by_cid:
            continue
        al = next((x for x in rows_src
                   if x["cid"] == cid
                   and x["arm"] == "agentloop"
                   and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("⚠️  skipping %s (no blank record or case missing)" % cid)
            continue
        variants_by_cid[cid] = (case.question,
                                 build_variants(al.get("hop_facts") or []))

    # -- assemble task list ------------------------------------------
    tasks = []
    for ep, cli in (("gateway", gw_client), ("native", nat_client)):
        for cid, variant in CELLS:
            if cid not in variants_by_cid:
                continue
            q, variants = variants_by_cid[cid]
            if variant not in variants:
                log("⚠️  variant missing: %s %s" % (cid, variant))
                continue
            msgs = [
                {"role": "system",  "content": sys_prompt},
                {"role": "user",    "content": build_user_message(q, variants[variant])},
            ]
            for seq in range(1, args.reps + 1):
                k = (ep, cid, variant, seq)
                if k in done:
                    continue
                tasks.append((ep, cli, cid, variant, msgs, seq, k))

    # Randomise the queue so the two endpoints are interleaved rather than
    # run as sequential blocks. Without this, a path difference would be
    # indistinguishable from a time difference -- which is the exact confound
    # this paper exists to document, so the design must not reproduce it.
    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    interleaving = []
    for i, t in enumerate(tasks):
        if i % 20 == 0:
            interleaving.append(t[0])
    n_cells = len({(ep, cid, v) for ep, _, cid, v, _, _, _ in tasks})
    log("\nIndependent-provider experiment")
    log("  model: %s" % MODEL)
    log("  gateway endpoint: %s" % GATEWAY_URL)
    log("  native  endpoint: %s" % NATIVE_URL)
    log("  %d cells × %d reps × 2 endpoints = %d total calls"
        % (len(CELLS), args.reps, len(CELLS) * args.reps * 2))
    log("  queued (after resume): %d" % len(tasks))
    log("  workers: %d" % args.workers)
    log("=" * 68)

    if args.dry_run:
        for ep, _, cid, variant, _, seq, _ in tasks[:10]:
            log("  WOULD RUN: %s %s %s seq=%d" % (ep, cid, variant, seq))
        if len(tasks) > 10:
            log("  ... (%d more)" % (len(tasks) - 10))
        return 0

    # -- run ---------------------------------------------------------
    def flush() -> None:
        all_rows = list(done.values())
        dst.write_text(json.dumps(all_rows, ensure_ascii=False, indent=1))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(one_call, cli, ep, cid, variant, msgs, seq, args.max_tokens): k
            for (ep, cli, cid, variant, msgs, seq, k) in tasks
        }
        for i, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            r = f.result()
            if "blank" in r and not r.get("error"):
                done[k] = r
            else:
                # keep errors too so the file is complete
                done[k] = r
            flush()
            if i % 5 == 0 or i == len(tasks):
                el = time.time() - t0
                eta = el / i * (len(tasks) - i) if i < len(tasks) else 0
                log("  %d/%d  %.0fs elapsed  %.0fs remaining"
                    % (i, len(tasks), el, eta))

    flush()

    # -- summary -----------------------------------------------------
    all_records = list(done.values())
    good = [r for r in all_records if "blank" in r and not r.get("error")]
    errs = [r for r in all_records if r.get("error")]
    log("\n✓ done: %d valid, %d errors → %s" % (len(good), len(errs), dst))
    print_summary(good)

    # Quick check: do the two paths diverge?
    for cid, variant in CELLS:
        gw = [r for r in good if r["endpoint"] == "gateway"
              and r["cid"] == cid and r["variant"] == variant]
        nt = [r for r in good if r["endpoint"] == "native"
              and r["cid"] == cid and r["variant"] == variant]
        if gw and nt:
            br_gw = sum(r["blank"] for r in gw) / len(gw)
            br_nt = sum(r["blank"] for r in nt) / len(nt)
            diff = abs(br_gw - br_nt)
            if diff > 0.15:
                log("⚠️  DIVERGENCE > 15pp: %s %s  gateway=%.0f%%  native=%.0f%%"
                    % (cid, variant, 100 * br_gw, 100 * br_nt))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
