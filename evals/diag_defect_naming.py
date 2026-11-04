"""缺陷的定位实验：区分变量究竟是「具名区段」还是「某个特定名字」。

上一轮的结论
════════════
diag_defect_family.py 在 6 种包裹方式上得到：
  含 "reasoning_trace" 字面量作定界名  18/60 = 30.0%
  不含（同内容、同位置）               0/58 =  0.0%   p=2e-6
即机制不局限于 XML 尖括号（XML 注释、Markdown 围栏都触发），但也不是
「任何包裹」（无语言标签的围栏、纯分隔线都是 0）。区分变量落在
「区段有没有被命名」这一层。

这一轮要回答两个问题
════════════════════
Q1 名字的专属性：把名字换掉、语法保持不变，还触发吗？
   若只有 reasoning_trace 触发 → 机制是这个名字的专项行为（更窄，但更精确）
   若别的名字也触发         → 机制是「具名区段」这一层（更宽，可上提一类）

Q2 位置的敏感性：名字不变、把它从证据前移到问题之后，还触发吗？
   若不触发 → 触发依赖「轨迹区出现在证据之前」这个位置
   若仍触发 → 位置不是必要条件

变体（全部用 XML 尖括号，唯一变量是名字或位置）
════════════════════════════════════════════
  N1_reasoning_trace   原缺陷名（正对照，与历史 ③仅旧标签 同形）
  N2_deliberation      同义异名
  N3_thinking_trace    近义异名
  N4_scratchpad        另一个常见异名
  N5_random_token      无语义标识符（uuid 形态），排除「像标签名就行」
  N6_no_name           <section>…</section>，通用但无专用名（形态完整）
  P1_after_question    原名，但轨迹区挪到问题之后
  C0_empty             空块（负对照）

判读口径
════════
所有空答必须 finish_reason='stop' 且 content 为空，才计入机制触发；
finish_reason='length' 的空答属于预算截断，是与本机制无关的另一条路径，
单独报数、不计入。

用法
════
  python evals/diag_defect_naming.py --cids GAIA-095 GAIA-096 GAIA-001 \
      GAIA-085 GAIA-109 --reps 4 --concurrency 5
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.diag_defect_family import trace_body  # noqa: E402
from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, _call_stream, load_key)


def build_variants(facts):
    """返回 {变体名: (轨迹区文本, 放置位置)}。

    位置 'before' = 轨迹区在前、问题在后（原缺陷形态）
    位置 'after'  = 问题在前、轨迹区在后
    """
    b = trace_body(facts)

    def t(name):
        return "<%s>\n%s\n</%s>\n\n" % (name, b, name)

    return {
        # 正对照：与历史 ③仅旧标签 逐字节同形
        "N1_reasoning_trace": (t("reasoning_trace"), "before"),
        # Q1：同语法、换名字
        "N2_deliberation": (t("deliberation"), "before"),
        "N3_thinking_trace": (t("thinking_trace"), "before"),
        "N4_scratchpad": (t("scratchpad"), "before"),
        "N5_random_token": (
            t("x7f3a91c2e5b84d06"), "before"),
        "N6_section": (t("section"), "before"),
        # Q2：同名、换位置
        "P1_after_question": (t("reasoning_trace"), "after"),
        # 负对照
        "C0_empty": ("", "before"),
    }


ORDER = ["N1_reasoning_trace", "N2_deliberation", "N3_thinking_trace",
         "N4_scratchpad", "N5_random_token", "N6_section",
         "P1_after_question", "C0_empty"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*",
                    default=["GAIA-095", "GAIA-096", "GAIA-001",
                             "GAIA-085", "GAIA-109"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", default="defect_naming.json")
    ap.add_argument("--resume", action="store_true")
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
        al = next((x for x in cands if x.get("blank")),
                  cands[0] if cands else None)
        if not al:
            print("跳过 %s：无可用 facts" % cid)
            continue
        per_cid[cid] = (case.question, build_variants(al["hop_facts"]))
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
        for cid, (q, vs) in per_cid.items():
            for name in ORDER:
                for attempt in range(1, args.reps + 1):
                    if (model, cid, name, attempt) in done:
                        continue
                    jobs.append((model, cid, name, attempt, q,
                                 vs[name][0], vs[name][1]))
    total = len(models) * len(per_cid) * len(ORDER) * args.reps
    print("\n基座 %d × 题 %d × 变体 %d × %d 次 = %d 次（已完成 %d，待跑 %d）"
          % (len(models), len(per_cid), len(ORDER), args.reps, total,
             total - len(jobs), len(jobs)))

    msgs_cache, lock, counter = {}, threading.Lock(), {"n": 0}

    def run_one(job):
        model, cid, name, attempt, q, block, pos = job
        mk = (q, block, pos)
        with lock:
            if mk not in msgs_cache:
                sysmsg = build_summary_system() + _ANSWER_FORMAT_HINT
                if pos == "after":
                    # 问题在前、轨迹区在后：交换两段的位置，其余不动
                    user = q + "\n\n" + block
                else:
                    user = build_user_message(q, block)
                msgs_cache[mk] = [
                    {"role": "system", "content": sysmsg},
                    {"role": "user", "content": user},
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
                    print("    %-20s 第%d次 第%d试 %s → 退避"
                          % (name, attempt, _try + 1, type(e).__name__))
                    sys.stdout.flush()
                time.sleep(3 * (_try + 1))
        with lock:
            counter["n"] += 1
            n = counter["n"]
            if rsp is None:
                print("[%d/%d] %-20s 第%d次 💥" % (n, len(jobs), name, attempt))
                report.append({"model": model, "cid": cid, "variant": name,
                               "position": pos, "attempt": attempt,
                               "error": "%s: %s" % (type(last_err).__name__,
                                                    str(last_err)[:200])})
            else:
                content, reason, fin, rt = rsp
                content = content.strip()
                flag = "空" if not content else "有答案 %d 字" % len(content)
                rt_s = "未上报" if rt is None else "%dtok" % rt
                print("[%d/%d] %-20s 第%d次 %-12s finish=%-8s reasoning=%s"
                      % (n, len(jobs), name, attempt, flag, fin, rt_s))
                report.append({"model": model, "cid": cid, "variant": name,
                               "position": pos, "attempt": attempt,
                               "blank": not content, "finish_reason": fin,
                               "reasoning_tokens": rt,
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
