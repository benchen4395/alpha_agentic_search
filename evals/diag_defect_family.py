"""第二种 harness defect 类型：XML 定界符 vs Markdown 围栏 vs 裸分隔线。

动机（GPT-6 评审 C 条）
══════════════════════
原论文的全部证据建立在「一个 XML 定界符 token」上。审稿人可以直接说：
这是某个 token 与某个 backend 的怪癖，不是一类缺陷。要把它上升到
「一类 harness 缺陷」，需要至少再有一种缺陷形态在**同一个触发边界上**
表现出同样的行为。

本脚本不变模型、不变 harness、不变问题，只换「轨迹区的包裹方式」：

  W1  xml_open        <reasoning_trace>…</reasoning_trace>   ← 原缺陷，正对照
  W2  comment         <!-- reasoning_trace -->…<!-- /reasoning_trace -->
  W3  md_fence        ```reasoning_trace … ```
  W4  md_fence_plain  ``` … ```                              ← 无语言标签
  W5  hr              纯分隔线 ---- … ----                   ← 无标签包裹
  W6  empty           空块                                   ← 负对照（基线）

同时带两个内容对照，用来把「触发来自标签外形」与「触发来自轨迹内容」
分开——这是原六变体网格没有做过的：

  content_none        空块（= W6）
  content_old_tag     原缺陷标签 + 原内容（= W1）

判读
════
若只有 W1 触发、W2–W5 全干净 → 机制是 XML 尖括号的专项怪癖，
   论文只能claim 一个实例，不能claim 一类缺陷。
若 W1–W5 中有多个触发且都满足「φ=stop 且空体」→ 机制可归为
   「轨迹区包裹方式」这一类，缺陷类型覆盖面成立。
若 W2–W5 触发的空白率与 W6 基线无差异 → 是随机空答，不是机制。

用法
════
  python evals/diag_defect_family.py --models claude-opus-5 \
      --cids GAIA-096 GAIA-095 GAIA-001 --reps 4 --concurrency 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 复用原脚本的调用层，保证「只改 prompt 文本」是唯一变量
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.diag_tag_cross_model import (  # noqa: E402
    DEFAULT_MODELS, OUT, RESULT, _call_stream, load_key)

# 轨迹正文的构造必须与原网格完全一致，否则内容也变了
TRACE_BODY = (
    "以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
    "仅为模型推测，不可直接采信。\n{lines}")


def trace_body(facts):
    lines = []
    for h in facts:
        ans = h.get("answer", "")
        if not h.get("grounded"):
            lines.append("（未经检索核实，仅供参考）%s" % ans)
        else:
            lines.append("%s" % ans)
    return TRACE_BODY.format(lines="\n".join(lines))


def build_wrappers(facts):
    """返回 {变体名: 轨迹区文本}。空字符串代表无轨迹区。"""
    body = trace_body(facts)
    return {
        # 正对照：原缺陷形态（与六变体网格的 ③仅旧标签 逐字节一致）
        "W1_xml_open": "<reasoning_trace>\n%s\n</reasoning_trace>\n\n" % body,
        # 同语义，改 XML 注释外形：仍是尖括号家族，但无标签语义
        "W2_xml_comment": "<!-- reasoning_trace -->\n%s\n"
                          "<!-- /reasoning_trace -->\n\n" % body,
        # Markdown 围栏，带语言标签
        "W3_md_fence": "```reasoning_trace\n%s\n```\n\n" % body,
        # Markdown 围栏，无语言标签（最朴素的代码块）
        "W4_md_fence_plain": "```\n%s\n```\n\n" % body,
        # 纯分隔线，完全无包裹语义
        "W5_hr": "----\n%s\n----\n\n" % body,
        # 负对照：无轨迹区
        "W6_empty": "",
    }


WRAPPERS = ["W1_xml_open", "W2_xml_comment", "W3_md_fence",
            "W4_md_fence_plain", "W5_hr", "W6_empty"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-096", "GAIA-095", "GAIA-001"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", default="defect_family.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    key = load_key()
    if not key:
        print("❌ 取不到 API key")
        return 1
    os.environ["TOKENVERSE_API_KEY"] = key

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
    print("题库载入 %d 题" % len(cases))

    from openai import OpenAI
    import httpx
    TIMEOUT = httpx.Timeout(connect=15.0, read=180.0, write=60.0, pool=15.0)
    if args.local:
        from src.configs.models_config import OLLAMA_HOST
        cli = OpenAI(base_url=OLLAMA_HOST.rstrip("/") + "/v1",
                     api_key="ollama", timeout=TIMEOUT, max_retries=0)
        print("✓ 本地路由（固定 checkpoint）")
    else:
        from src.configs.models_config import TOKENVERSE_BASE_URL
        cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                     timeout=TIMEOUT, max_retries=0)

    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    per_cid = {}
    for cid in args.cids:
        case = cases.get(cid)
        if not case:
            print("跳过 %s：题库无此题" % cid)
            continue
        cands = [x for x in rows if x["cid"] == cid
                 and x["arm"] == "agentloop" and (x.get("hop_facts") or [])]
        # 与原网格一致：优先空答行，保证轨迹内容与 ③仅旧标签 同源
        al = next((x for x in cands if x.get("blank")), cands[0] if cands else None)
        if not al:
            print("跳过 %s：无可用 facts" % cid)
            continue
        per_cid[cid] = (case.question, build_wrappers(al["hop_facts"]))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    report, done = [], set()
    dst = OUT / args.out
    if args.resume and dst.exists():
        try:
            prev = json.loads(dst.read_text())
        except Exception:
            prev = []
        for r in prev:
            if r.get("error"):
                continue
            report.append(r)
            done.add((r.get("model"), r.get("cid"), r.get("variant"),
                      r.get("attempt")))
        print("续跑：已有 %d 条" % len(done))

    def flush():
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        tmp.replace(dst)

    jobs = []
    for model in models:
        for cid, (q, ws) in per_cid.items():
            for name in WRAPPERS:
                for attempt in range(1, args.reps + 1):
                    if (model, cid, name, attempt) in done:
                        continue
                    jobs.append((model, cid, name, attempt, q, ws[name]))
    print("\n基座 %d × 题 %d × 包裹 %d × %d 次 = %d 次（已完成 %d，待跑 %d）"
          % (len(models), len(per_cid), len(WRAPPERS), args.reps,
             len(models) * len(per_cid) * len(WRAPPERS) * args.reps,
             len(models) * len(per_cid) * len(WRAPPERS) * args.reps - len(jobs),
             len(jobs)))

    msgs_cache, lock, counter = {}, threading.Lock(), {"n": 0}

    def run_one(job):
        model, cid, name, attempt, q, block = job
        mk = (q, block)
        with lock:
            if mk not in msgs_cache:
                msgs_cache[mk] = [
                    {"role": "system",
                     "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                    {"role": "user", "content": build_user_message(q, block)},
                ]
            msgs = msgs_cache[mk]
        rsp, last_err = None, None
        for _try in range(5):
            try:
                rsp = _call_stream(cli, model, msgs, args.max_tokens)
                break
            except Exception as e:
                last_err = e
                with lock:
                    print("    %-18s 第%d次 第%d试 %s → 退避"
                          % (name, attempt, _try + 1, type(e).__name__))
                    sys.stdout.flush()
                time.sleep(3 * (_try + 1))
        with lock:
            counter["n"] += 1
            n = counter["n"]
            if rsp is None:
                print("[%d/%d] %-18s 第%d次 💥" % (n, len(jobs), name, attempt))
                report.append({"model": model, "cid": cid, "variant": name,
                               "attempt": attempt,
                               "error": "%s: %s" % (type(last_err).__name__,
                                                    str(last_err)[:200])})
            else:
                content, reason, fin, rt = rsp
                content = content.strip()
                flag = "空" if not content else "有答案 %d 字" % len(content)
                rt_s = "未上报" if rt is None else "%dtok" % rt
                print("[%d/%d] %-18s 第%d次 %-12s finish=%-8s reasoning=%s"
                      % (n, len(jobs), name, attempt, flag, fin, rt_s))
                report.append({"model": model, "cid": cid, "variant": name,
                               "attempt": attempt, "blank": not content,
                               "finish_reason": fin, "reasoning_tokens": rt,
                               "reasoning_chars": len(reason),
                               "content_preview": content[:200]})
            sys.stdout.flush()
            flush()

    workers = max(1, min(args.concurrency, len(jobs) or 1))
    print("并发 %d 路" % workers)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(run_one, jobs))
    else:
        for j in jobs:
            run_one(j)

    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
