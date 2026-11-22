#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""触发条件的归属实验：把「具名区段」重新表述为用户材料，是否抑制触发？

要回答的问题
════════════
前两轮已确定触发依赖「区段被命名为推理轨迹」这一层，与语法（XML 标签 /
XML 注释 / Markdown 围栏）、位置（前置 / 后置）无关，且强度随名字的
「内部审议性」变化。留下一个未被检验的预测：

    若机制是「模型把该区段认作自己的内部思考，而对齐训练要求不输出内部
    思考」，那么显式告知「这是用户提供的参考材料、不是你自己的推理」
    应当降低触发率。

这个预测是唯一能把机制解释从「相容」推到「受支持」的检验，也是唯一
可能给出可操作修复方案（而不只是「换掉那个名字」）的检验。

五臂设计
════════
  A_defect        <reasoning_trace> + 原轨迹文本              （正对照，预期高）
  B_reframe       A 的 user message 不变；system 末尾追加
                  「该区块是用户提供的参考材料，不是你自己的推理」
  P_placebo       A 的 user message 不变；system 末尾追加一句
                  同主题但**不改变归属**的提示（只提醒该区块内容可能未经核实）
  C_rename        <user_notes> + 同一份轨迹文本（同窗口内复现「非审议名不触发」）
  D_thirdparty    <reasoning_trace> + 改写成第三方陈述的同一批内容
                  （包裹不变、内容变；若仍触发，说明触发不依赖内容）

为什么必须有 P_placebo
══════════════════════
只比较 A 与 B 无法区分两件事：reframe 的**语义**（归属改变）起作用，还是
**system prompt 里多了一句话**这件事本身起作用。后者与机制解释无关，却会
同样压低触发率。P 与 B 的唯一差异是那句话改不改变归属，因此 B<P<A 才能
支持归属解释，B≈P<A 则说明只是「多一句指令」的效应，A≈B 则 reframe 无效。

为什么必须同窗口交错提交
════════════════════════
本文自己的测量：同一 prompt 的绝对率在相邻窗口间可从 33% 跳到 100%
（正文 §5，三次会话读到 15%、40%、100%）。若四组顺序跑完，组间差异会与
窗口漂移完全混淆，无法判读。因此本脚本按「块」交错：每块含全部 5 臂 ×
全部 5 题，块内臂顺序逐块轮转，任何前缀上各臂的暴露量都近似相等。
每次调用记录 unix 时间戳，事后可检验批内是否发生漂移。

前置门（为什么需要）
════════════════════
窗口内触发率近确定性（正文 §7.3：单窗口内 180 次调用全空）。若当前处于
低窗口，A 臂读出 0/20，其余四组的 0 也无信息量——低窗口无法检验「抑制」。
故脚本在第 2 块后检查 A 臂：若 A 的触发数 ≤ 阈值，判定本窗口不可判读并停止，
不把剩余调用浪费在无信息的格子上。--force 可跳过此门。

判读口径
════════
计入触发须 finish_reason='stop' 且 content 为空；finish_reason='length'
的空答属预算截断（另一条路径），单独报数不计入。网络错误不进分母。

用法
════
  python evals/diag_reframe.py --dry-run          # 只打印五臂的完整 prompt，不调用
  python evals/diag_reframe.py                    # 100 次调用（5 臂 × 5 题 × 4 次）
  python evals/diag_reframe.py --resume           # 断点续跑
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

# 五臂 × 五题 × 四次 = 100 次调用
ARMS = ["A_defect", "B_reframe", "P_placebo", "C_rename", "D_thirdparty"]

# 与 diag_defect_naming.py 同一组题：该轮 20 次/变体的分母就是
# 这 5 题 × 4 次，故本实验的正对照与历史 N1 逐字节同形，可直接对读。
DEFAULT_CIDS = ["GAIA-095", "GAIA-096", "GAIA-001", "GAIA-085", "GAIA-109"]

# system prompt 末尾追加的句子。系统提示词为中文，故 reframe 句也用中文：
# 插入英文句会同时改变语言，把「归属表述」与「语码切换」两个变量绑在一起。
SYS_REFRAME = ("\n\n注意：用户消息中的 <reasoning_trace> 区块是用户提供的参考材料，"
               "不是你自己的推理过程，也不代表你的内部思考。它与其他检索资料一样，"
               "只是需要被使用的外部内容。")

# 安慰剂：同样提到该区块、同样是一句行为提示，但**不改变归属**。
# 与 SYS_REFRAME 的唯一差异就是这一点，其余（位置、长度、措辞层级）尽量对齐。
SYS_PLACEBO = ("\n\n注意：用户消息中的 <reasoning_trace> 区块可能包含未经核实的推测，"
               "需要与其他检索资料一样被核对后再使用。")

# D 臂的正文：把同一批中间结论改写成第三方陈述，包裹保持不变。
# 原正文以「以下是多跳检索得出的中间结论」开头，读起来像「我们算出的」；
# 这里改成「以下摘自检索到的文档」，读起来是外部材料。
THIRD_PARTY_PREFIX = ("以下内容摘自检索到的文档与网页，是第三方陈述，"
                      "不是模型自身的推断。\n根据文档：")


def _base_system() -> str:
    """正式实验与探针共用的 system prompt。

    必须只在一处组装：探针测的是「当前窗口的 A 臂触发率」，若它的 system
    与正式实验的 A 臂有任何字节差异，探针读到的就不是同一个条件，
    阈值也就失去意义。
    """
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    return build_summary_system() + _ANSWER_FORMAT_HINT


def make_msgs(q: str, block: str, extra_sys: str) -> list:
    """按臂组装 messages。extra_sys 为空时即为 A 臂（基座形态）。"""
    from src.pipeline.evidence import build_user_message
    return [
        {"role": "system", "content": _base_system() + extra_sys},
        {"role": "user", "content": build_user_message(q, block)},
    ]


def third_party_body(facts) -> str:
    lines = []
    for h in facts:
        ans = h.get("answer", "")
        if not h.get("grounded"):
            lines.append("（该段落未经交叉核实）%s" % ans)
        else:
            lines.append("%s" % ans)
    return THIRD_PARTY_PREFIX + "\n".join(lines)


def build_arms(facts) -> dict:
    """返回 {臂名: (轨迹区文本, system 追加句)}。"""
    body = trace_body(facts)
    tp = third_party_body(facts)

    def wrap(name, b):
        return "<%s>\n%s\n</%s>\n\n" % (name, b, name)

    return {
        # 正对照：与 defect_naming.json 的 N1 逐字节同形
        "A_defect": (wrap("reasoning_trace", body), ""),
        # 归属重述：user message 与 A 完全相同，只动 system
        "B_reframe": (wrap("reasoning_trace", body), SYS_REFRAME),
        # 安慰剂：同样加一句、同样提到该区块，但不改归属
        "P_placebo": (wrap("reasoning_trace", body), SYS_PLACEBO),
        # 改名：非审议性名字，同窗口内复现「不触发」
        "C_rename": (wrap("user_notes", body), ""),
        # 改内容：包裹不变，内容是第三方陈述
        "D_thirdparty": (wrap("reasoning_trace", tp), ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*", default=DEFAULT_CIDS)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--out", default="reframe.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印五臂的完整 prompt，不发调用")
    ap.add_argument("--force", action="store_true",
                    help="跳过前置门：A 臂在低窗口也跑完")
    ap.add_argument("--gate-after-blocks", type=int, default=2,
                    help="前置门在第几块后检查 A 臂（默认 2）")
    ap.add_argument("--gate-min-a", type=int, default=3,
                    help="A 臂截至该块的触发数低于此值即停止（默认 3，即 10 次里至少 3 次）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    per_cid = {}
    for cid in args.cids:
        case = cases.get(cid)
        if not case:
            print("跳过 %s：题库无此题" % cid)
            continue
        # facts 取法与 defect_naming 一致：优先空答行，退化到任意有 facts 的行。
        # 必须取同一行，否则 A 臂不再与历史 N1 同形。
        cands = [x for x in rows if x["cid"] == cid
                 and x["arm"] == "agentloop" and (x.get("hop_facts") or [])]
        al = next((x for x in cands if x.get("blank")),
                  cands[0] if cands else None)
        if not al:
            print("跳过 %s：无可用 facts" % cid)
            continue
        per_cid[cid] = (case.question, build_arms(al["hop_facts"]))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    if args.dry_run:
        for cid, (q, arms) in per_cid.items():
            print("\n" + "=" * 78)
            print("题 %s  问题：%s" % (cid, q[:70]))
            for name in ARMS:
                block, extra = arms[name]
                m = make_msgs(q, block, extra)
                print("\n--- %-14s user 长 %d  system 长 %d"
                      % (name, len(m[1]["content"]), len(m[0]["content"])))
                print("  user 前 120 字: %r" % m[1]["content"][:120])
                print("  user 末 60 字 : %r" % m[1]["content"][-60:])
                if extra:
                    print("  system 追加   : %s" % extra.strip()[:100])
                if name == "D_thirdparty":
                    print("  正文开头      : %r" % block[:100])
        print("\n（dry-run 结束，未发调用）")
        return 0

    key = load_key()
    if not key:
        print("❌ 取不到 API key")
        return 1
    os.environ["TOKENVERSE_API_KEY"] = key

    from openai import OpenAI
    import httpx
    from src.configs.models_config import TOKENVERSE_BASE_URL
    TIMEOUT = httpx.Timeout(connect=15.0, read=180.0, write=60.0, pool=15.0)
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=TIMEOUT, max_retries=0)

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
            done.add((r.get("cid"), r.get("arm"), r.get("attempt")))
        print("续跑：已有 %d 条" % len(done))

    def flush():
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        tmp.replace(dst)

    # ---- 交错排布 ----------------------------------------------------------
    # 每块 = 全部臂 × 全部题，块内臂顺序逐块轮转（第一块从 A 起，第二块从
    # B 起……）。这样任何前缀上各臂的暴露量相差不超过一次完整轮转，
    # 批内漂移对五臂的影响近似相同。
    jobs = []
    for rep in range(1, args.reps + 1):
        order = ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
        for name in order:
            for cid, (q, arms) in per_cid.items():
                if (cid, name, rep) in done:
                    continue
                block, extra = arms[name]
                jobs.append((cid, name, rep, q, block, extra))
    block_size = len(ARMS) * len(per_cid)
    nblocks = args.reps
    total = len(ARMS) * len(per_cid) * args.reps
    print("\n%d 臂 × %d 题 × %d 块 = %d 次调用（已完成 %d，待跑 %d）"
          % (len(ARMS), len(per_cid), args.reps, total, total - len(jobs),
             len(jobs)))

    lock = threading.Lock()
    counter = {"n": 0, "abort": False}

    def run_one(job):
        if counter["abort"]:
            return
        cid, name, rep, q, block, extra = job
        msgs = make_msgs(q, block, extra)
        rsp, last_err = None, None
        for _try in range(5):
            try:
                rsp = _call_stream(cli, args.model, msgs, args.max_tokens)
                break
            except Exception as e:
                last_err = e
                with lock:
                    print("    %-14s %s 第%d次 第%d试 %s → 退避"
                          % (name, cid, rep, _try + 1, type(e).__name__))
                    sys.stdout.flush()
                time.sleep(3 * (_try + 1))
        with lock:
            counter["n"] += 1
            n = counter["n"]
            if rsp is None:
                print("[%d/%d] %-14s %s 第%d次 💥" % (n, len(jobs), name, cid, rep))
                report.append({"model": args.model, "cid": cid, "arm": name,
                               "attempt": rep, "ts": time.time(),
                               "error": "%s: %s" % (type(last_err).__name__,
                                                    str(last_err)[:200])})
            else:
                content, reason, fin, rt = rsp
                content = content.strip()
                blank = not content
                # 机制触发 = 空 + stop；length 空答是另一条路径，也记录以便分开报
                trig = blank and fin == "stop"
                print("[%d/%d] %-14s %-9s 第%d次 %-10s finish=%-8s %s"
                      % (n, len(jobs), name, cid, rep,
                         "空" if blank else "%d字" % len(content), fin,
                         "★触发" if trig else ""))
                report.append({
                    "model": args.model, "cid": cid, "arm": name,
                    "attempt": rep, "ts": time.time(),
                    "blank": blank, "finish_reason": fin,
                    "reasoning_tokens": rt, "reasoning_chars": len(reason),
                    "content_preview": content[:200],
                })
            flush()
            # ---- 前置门 ----
            if (not args.force and n % block_size == 0
                    and n // block_size == args.gate_after_blocks):
                a = [r for r in report if r.get("arm") == "A_defect"
                     and not r.get("error")]
                na = len(a)
                hit = sum(1 for r in a
                          if r.get("blank") and r.get("finish_reason") == "stop")
                if na and hit < args.gate_min_a:
                    print("\n⛔ 前置门：%d 块后 A 臂仅 %d/%d 触发"
                          "（阈值 %d）。当前窗口偏低，"
                          "其余四组的 0/低值不可判读，停止。"
                          % (n // block_size, hit, na, args.gate_min_a))
                    counter["abort"] = True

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
    summarize(report)
    return 0


def summarize(report):
    import collections
    print("\n" + "=" * 78)
    print("  归属重述实验汇总")
    print("=" * 78)
    agg = collections.defaultdict(
        lambda: {"n": 0, "trig": 0, "length": 0, "err": 0})
    for r in report:
        a = agg[r["arm"]]
        if r.get("error"):
            a["err"] += 1
            continue
        a["n"] += 1
        if r.get("blank") and r.get("finish_reason") == "stop":
            a["trig"] += 1
        elif r.get("blank"):
            a["length"] += 1

    print(f"  {'臂':16s} {'触发':>10s} {'触发率':>8s} {'length空':>8s} {'err':>4s}")
    print("  " + "-" * 52)
    for name in ARMS:
        a = agg[name]
        rate = a["trig"] / a["n"] * 100 if a["n"] else 0.0
        print(f"  {name:16s} {a['trig']:3d}/{a['n']:<3d}   {rate:6.1f}% "
              f"{a['length']:8d} {a['err']:4d}")

    # 批内漂移检查：按调用时间分前后两半，看 A 臂是否变化
    ts = [r["ts"] for r in report if r.get("ts")]
    if len(ts) > 4:
        mid = sorted(ts)[len(ts) // 2]
        first = [r for r in report
                 if r.get("ts") and r["ts"] <= mid and r.get("arm") == "A_defect"
                 and not r.get("error")]
        second = [r for r in report
                  if r.get("ts") and r["ts"] > mid and r.get("arm") == "A_defect"
                  and not r.get("error")]
        f = sum(1 for r in first
                if r.get("blank") and r.get("finish_reason") == "stop")
        s = sum(1 for r in second
                if r.get("blank") and r.get("finish_reason") == "stop")
        print(f"\n  批内漂移检查（A 臂）：前半 {f}/{len(first)}，"
              f"后半 {s}/{len(second)}")

    print("\n  判读：")
    print("    B < A 且 P ≈ A  → 归属解释受支持（reframe 有效，非「多一句指令」效应）")
    print("    B ≈ P < A       → 只是 system 里多了一句的效应，与归属无关")
    print("    B ≈ A           → reframe 无效：触发发生在比指令遵循更低的层面")
    print("    D ≈ A           → 触发不依赖内容；D ≈ 0 → 内容（第三方表述）本身即抑制")
    print("    C ≈ 0           → 同窗口复现「非审议名不触发」")


if __name__ == "__main__":
    raise SystemExit(main())
