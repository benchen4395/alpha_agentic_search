"""协议切换实验：把「harness」从模型里单独拆出来。

为什么要做这一条
════════════════
跨后端诊断里，除 claude-opus-5 之外全部为 0。这有两种解释：
  (a) 机制依赖该模型权重本身；
  (b) 机制依赖「该模型 × 该调用协议」这条路径，其他模型走同一协议但不
      复现，也不能排除协议才是必要条件。
再加第四个模型只能增加 (a) 的点估计，无法区分 (a)/(b)。

本实验固定模型、固定 gateway、固定 prompt 字节，只把调用协议换成
Anthropic 原生 /v1/messages，于是：
  若仍触发 → 协议不是必要条件，(a) 得到支持，跨后端为 0 才可解读为模型差异
  若不触发 → 协议/harness 是必要条件，跨后端为 0 不能解读为模型差异

变体只保留两个，避免把样本浪费在已有结论的格子上：
  N1_reasoning_trace   触发格（正对照）
  C0_empty             空块（负对照）

用法
════
  python evals/diag_protocol.py --reps 4 --concurrency 4
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.diag_defect_naming import build_variants  # noqa: E402
from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, load_key)

ANTHROPIC_BASE = "https://INTERNAL_GATEWAY_REDACTED"
VARIANTS = ["N1_reasoning_trace", "C0_empty"]


def call_messages(key, model, system, user, max_tokens, timeout=180.0):
    """Anthropic 原生 /v1/messages，流式，返回与 _call_stream 同构的四元组。"""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "stream": True,
    }
    parts, fin, rt = [], None, None
    with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=timeout,
                                           write=60.0, pool=15.0)) as cli:
        with cli.stream("POST", ANTHROPIC_BASE + "/v1/messages",
                        headers={"x-api-key": key,
                                 "Authorization": "Bearer " + key,
                                 "anthropic-version": "2023-06-01",
                                 "content-type": "application/json"},
                        json=payload) as r:
            if r.status_code != 200:
                r.read()
                raise RuntimeError("HTTP %d: %s" % (r.status_code,
                                                    r.text[:160]))
            for line in r.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    ev = json.loads(body)
                except Exception:
                    continue
                t = ev.get("type")
                if t == "message_start":
                    u = (ev.get("message") or {}).get("usage") or {}
                    if u.get("output_tokens"):
                        rt = u["output_tokens"]
                elif t == "content_block_delta":
                    d = ev.get("delta") or {}
                    if d.get("type") == "text_delta" and d.get("text"):
                        parts.append(d["text"])
                elif t == "message_delta":
                    d = ev.get("delta") or {}
                    if d.get("stop_reason"):
                        fin = d["stop_reason"]
                    u = ev.get("usage") or {}
                    if u.get("output_tokens"):
                        rt = u["output_tokens"]
    return "".join(parts), "", fin, rt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-095", "GAIA-096", "GAIA-001",
                             "GAIA-085", "GAIA-109"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default="protocol_messages.json")
    args = ap.parse_args()

    key = load_key()
    if not key:
        print("❌ 取不到 API key")
        return 1

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT

    sysmsg = build_summary_system() + _ANSWER_FORMAT_HINT
    per_cid = {}
    for cid in args.cids:
        case = cases.get(cid)
        if not case:
            continue
        cands = [x for x in rows if x["cid"] == cid
                 and x["arm"] == "agentloop" and (x.get("hop_facts") or [])]
        al = next((x for x in cands if x.get("blank")),
                  cands[0] if cands else None)
        if al:
            per_cid[cid] = (case.question,
                            build_variants(al["hop_facts"]))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    report, lock, counter = [], threading.Lock(), {"n": 0}
    dst = OUT / args.out

    def flush():
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        tmp.replace(dst)

    jobs = [(cid, name, att, q, v[name][0], v[name][1])
            for cid, (q, v) in per_cid.items()
            for name in VARIANTS
            for att in range(1, args.reps + 1)]
    print("\n协议 /v1/messages  模型 %s  题 %d × 变体 %d × %d 次 = %d 次"
          % (args.model, len(per_cid), len(VARIANTS), args.reps, len(jobs)))

    from src.pipeline.evidence import build_user_message
    msgs_cache = {}

    def run_one(job):
        cid, name, att, q, block, pos = job
        mk = (q, block, pos)
        with lock:
            if mk not in msgs_cache:
                user = (q + "\n\n" + block) if pos == "after" else \
                    build_user_message(q, block)
                msgs_cache[mk] = user
            user = msgs_cache[mk]
        rsp, err = None, None
        for _try in range(5):
            try:
                rsp = call_messages(key, args.model, sysmsg, user,
                                    args.max_tokens)
                break
            except Exception as e:
                err = e
                with lock:
                    print("    %-20s 第%d次 第%d试 %s → 退避"
                          % (name, att, _try + 1, type(e).__name__))
                    sys.stdout.flush()
                time.sleep(3 * (_try + 1))
        with lock:
            counter["n"] += 1
            n = counter["n"]
            if rsp is None:
                print("[%d/%d] %-20s 第%d次 💥" % (n, len(jobs), name, att))
                report.append({"model": args.model, "protocol": "messages",
                               "cid": cid, "variant": name, "attempt": att,
                               "error": "%s: %s"
                               % (type(err).__name__, str(err)[:200])})
            else:
                content, reason, fin, rt = rsp
                content = content.strip()
                flag = "空" if not content else "有答案 %d 字" % len(content)
                print("[%d/%d] %-20s 第%d次 %-12s finish=%-10s out=%s"
                      % (n, len(jobs), name, att, flag, fin, rt))
                report.append({"model": args.model, "protocol": "messages",
                               "cid": cid, "variant": name, "attempt": att,
                               "blank": not content, "finish_reason": fin,
                               "reasoning_tokens": rt,
                               "content_preview": content[:200]})
            sys.stdout.flush()
            flush()

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        list(ex.map(run_one, jobs))

    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
