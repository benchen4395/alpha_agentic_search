#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立验证实验（P5）：在单日内、多批次、批次内随机交错地重测四个格。

为什么需要这个实验
══════════════════
八期序列是串行采集的：一个格跑完再跑下一个，格与格的时间区间从不重叠，
且期与期相隔数小时到一天。这留下两个无法用该设计排除的替代解释：

  (a) 格间的差异其实是采集顺序造成的（服务端状态在格的测量之间变化）；
  (b) 期与期之间的差异与"日期"共线，无法与当天的其他因素区分。

评审要求一个真正独立的验证：在同一天内取多个独立批次，每批内把条件随机
交错，并对每个批次单独记录服务端配置标识。

设计的四个格
════════════
  ① 旧标签+证据   GAIA-095    —— 序列中从 10/10 翻到 0/10 再翻回，要复核
  ③ 仅旧标签      GAIA-008    —— Nov 2 降到 0/10、Nov 3 回 9/10，要复核
  ④ 空块(基线)    GAIA-095    —— 稳定对照（序列中始终 0/10）
  ④ 空块(基线)    GAIA-008    —— 稳定对照（序列中始终 0/10）

四个格 × 每批 B 轮，每轮内四条请求随机顺序并发提交。
判据不是"重现某个数"，而是：在同一批次内，两个触发格与两个对照格是否
分离；以及任意两批之间，同一格是否改变。

交错方式
════════
每轮内先 `random.shuffle` 四个格的顺序，再并发提交。因此"谁先谁后"在批内
随机，采集顺序不再是格的固定属性。同时记录每条的提交时刻与返回时刻。

用法
══════
  python evals/run_independent_validation.py --rounds 8 --batches 3 \\
      --gap 600 --out epoch_20261106_validation.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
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
    body = [lines[start]]
    for ln in lines[start + 1:]:
        body.append(ln)
        if ln.rstrip() == ")" and len(body) > 1:
            break
    expr = body[0].split("=", 1)[1].strip() + "\n" + "\n".join(body[1:])
    return ast.literal_eval(expr)


# 四个格：(cid, variant, role)
CELLS = [
    ("GAIA-095", "①旧标签+证据", "trigger"),
    ("GAIA-008", "③仅旧标签", "trigger"),
    ("GAIA-095", "④空块(基线对照)", "control"),
    ("GAIA-008", "④空块(基线对照)", "control"),
]


def msg_hash(msgs: list[dict]) -> str:
    """SHA-256 of the exact message list, so byte-identity is auditable."""
    h = hashlib.sha256()
    for m in msgs:
        h.update(m["role"].encode("utf-8"))
        h.update(b"\x00")
        h.update(m["content"].encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


def one_call(cli, model, cid, variant, role, msgs, mhash, batch, rnd,
             order, max_tokens, round_ts):
    last = None
    t_sub = time.time()
    for attempt in range(4):
        try:
            rsp = cli.chat.completions.create(
                model=model, messages=msgs, max_tokens=max_tokens)
            msg = rsp.choices[0].message
            content = (getattr(msg, "content", None) or "").strip()
            reason = (getattr(msg, "reasoning_content", None) or "")
            fin = rsp.choices[0].finish_reason
            t_end = time.time()
            return {
                "model": model,
                "served_model": getattr(rsp, "model", None),
                "system_fingerprint": getattr(rsp, "system_fingerprint", None),
                "response_id": getattr(rsp, "id", None),
                "cid": cid, "variant": variant, "role": role,
                "prompt_sha256": mhash,
                "batch": batch, "round": rnd, "order_in_round": order,
                "attempt": attempt + 1,
                "blank": not content, "finish_reason": fin,
                "reasoning_chars": len(reason),
                "content_preview": content[:120],
                "round_ts": round_ts,
                "t_sub": round(t_sub - round_ts, 3),
                "t_end": round(t_end - round_ts, 3),
                "latency": round(t_end - t_sub, 3),
            }
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    err = "%s: %s" % (type(last).__name__, str(last)[:200])
    log("    X %s %s b%d r%d %s" % (cid, variant[:2], batch, rnd, err[:70]))
    return {
        "model": model, "cid": cid, "variant": variant, "role": role,
        "prompt_sha256": mhash,
        "batch": batch, "round": rnd, "order_in_round": order,
        "attempt": 4, "error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--rounds", type=int, default=8, help="每批轮数")
    ap.add_argument("--batches", type=int, default=3, help="批数")
    ap.add_argument("--gap", type=float, default=600.0, help="批间隔秒")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--out", default="epoch_20261106_validation.json")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out
    rng = random.Random(args.seed)

    done = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error") or "blank" not in r:
                    continue
                done[(r["model"], r["cid"], r["variant"],
                      r["batch"], r["round"])] = r
        except Exception as e:  # noqa: BLE001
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

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=120.0, max_retries=0)
    try:
        p = cli.chat.completions.create(
            model=models[0], max_tokens=8,
            messages=[{"role": "user", "content": "Say exactly: ok"}])
        log("端点探测通过；served_model=%s" % getattr(p, "model", None))
    except Exception as e:  # noqa: BLE001
        log("端点探测失败：%s" % str(e)[:200])
        return 2

    rows_src = json.loads(RESULT.read_text())
    cases = {c.cid: c for c in load_gaia()}
    hint = _load_answer_format_hint()

    units = []
    for cid, vname, role in CELLS:
        al = next((x for x in rows_src if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s（缺少源记录）" % cid)
            continue
        variants = build_variants(al.get("hop_facts") or [])
        if vname not in variants:
            log("跳过 %s/%s（变体不存在）" % (cid, vname))
            continue
        msgs = [
            {"role": "system", "content": build_summary_system() + hint},
            {"role": "user", "content": build_user_message(
                case.question, variants[vname])},
        ]
        for model in models:
            units.append({
                "model": model, "cid": cid, "variant": vname, "role": role,
                "msgs": msgs, "hash": msg_hash(msgs),
            })

    total = len(units) * args.rounds * args.batches
    log("单元 %d 格 × %d 轮 × %d 批 = %d 次调用"
        % (len(units), args.rounds, args.batches, total))
    log("prompt hashes: %s" % {f"{u['cid']}/{u['variant'][:2]}": u["hash"][:12]
                               for u in units})
    log("=" * 78)

    report = list(done.values())

    def flush(rows):
        dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for b in range(1, args.batches + 1):
        log("\n▶ 批 %d/%d 开始" % (b, args.batches))
        b0 = time.time()
        for rnd in range(1, args.rounds + 1):
            order = list(range(len(units)))
            rng.shuffle(order)          # 批内随机交错：顺序不是格的属性
            round_ts = time.time()
            tasks = []
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for pos, idx in enumerate(order):
                    u = units[idx]
                    tasks.append(ex.submit(
                        one_call, cli, u["model"], u["cid"], u["variant"],
                        u["role"], u["msgs"], u["hash"], b, rnd, pos,
                        args.max_tokens, round_ts))
                for t in tasks:
                    r = t.result()
                    report.append(r)
                    if r.get("blank") is not None:
                        log("  b%d r%-2d %-9s %-3s %s  %s"
                            % (b, rnd, r["cid"], r["variant"][:2],
                               "BLANK" if r["blank"] else "answer",
                               r.get("finish_reason")))
            flush(report)
        log("  批 %d 用时 %.0fs" % (b, time.time() - b0))
        if b < args.batches:
            log("  等待 %.0fs 后开始下一批" % args.gap)
            time.sleep(args.gap)

    ok = [r for r in report if r.get("blank") is not None]
    log("\n完成：%d 条有效，%d 条错误，写入 %s"
        % (len(ok), len(report) - len(ok), dst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
