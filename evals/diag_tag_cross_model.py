#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺陷 4（`<reasoning_trace>` 标签致确定性空响应）的**跨基座**复现实验。

为什么需要这个脚本
══════════════════
2026-10-24 的跨基座核查（`verify_blank_asymmetry.py`）发现：
9 个修复前基座中**只有 claude-opus-5** 出现空答不对称（17.5×），
其余基座剔 err 后两臂空答率均为 0.0%。

于是主线只能写成**存在性主张**（单个标签足以伪造"agent 无用"的结论），
而存在性主张建立在单基座上 —— 审稿人会问"证据面是否太窄"。

本脚本回答：**该标签在其他基座上是否也能触发同一机制。**

为什么用隔离实验而不是重跑 232 行全量
════════════════════════════════════
全量跑批测的是"端到端是否出现不对称"，但那会把标签效应与
模型能力、检索质量、判分口径全混在一起，而且单基座 232 行成本高。

隔离实验直接测因果机制本身：**同一道题、同一 prompt，
唯一差异是标签形式**。这是 `9214b01` 当初定位根因的方法，
对"标签是否触发空响应"这个问题，它比全量跑批更干净也更便宜。

设计（沿用 `diag_claude_blank.py`，扩展为多基座）
══════════════════════════════════════════════
每个基座 × 每道题 × 6 个变体 × 2 次：
    ①旧标签+证据   ②无trace+证据   ③仅旧标签
    ④空块(基线)    ⑤新标签+证据   ⑥仅新标签

判据（**必须同时满足**，否则不算复现同一机制）：
  1. ①③（旧标签）空答率显著高于 ②⑤⑥（无标签/新标签）
  2. 空答时 finish_reason='stop' 且 reasoning_tokens=0
     —— 这是"确定性不输出"的签名；若 finish='length'
     则是预算截断，是另一回事，不能混为一谈

用法
════
  python evals/diag_tag_cross_model.py                 # 默认全部远端基座
  python evals/diag_tag_cross_model.py --models kimi-k3,glm-5.3
  python evals/diag_tag_cross_model.py --cids GAIA-096 --reps 1   # 小试点
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "evals/out/blank_diag"

# 候选基座：均在修复前跑批中空答率为 0.0%（剔 err 后），
# 即"原本没有该缺陷的触发条件"。若标签能让它们也空答，
# 就证明机制不限于 claude。
DEFAULT_MODELS = [
    "claude-opus-5",        # 阳性对照：必须复现 22.8% 那个现象
    "kimi-k3",
    "glm-5.3",
    "deepseek-v4-pro",
    "gpt-5.6-terra",
    "qwen3.8-flash",
]

# 原实验用的三道确定性空答题（两 rep 都空）
DEFAULT_CIDS = ["GAIA-096", "GAIA-008", "GAIA-095"]

RESULT = ROOT / "evals/out/multimodel/gaia_claude-opus-5_x2.json"


def load_key() -> str:
    """从 ~/.bash_profile 取 key（与 run_multimodel.sh 同一套取法）。"""
    for var in ("TOKENVERSE_API_KEY", "CLAUDE_BC_API_KEY"):
        v = os.getenv(var)
        if v:
            return v
    prof = Path.home() / ".bash_profile"
    if not prof.exists():
        return ""
    for var in ("CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY"):
        m = None
        for line in prof.read_text(errors="ignore").splitlines():
            mm = re.match(r'^export\s+%s=["\']?([^"\'\s]+)' % var, line)
            if mm:
                m = mm.group(1)
        if m:
            return m
    return ""


def build_variants(facts):
    """复刻 run_multihop_eval.py 的真实 trace 文本，不能自拼近似版。"""
    lines = []
    for h in facts:
        ans = h.get("answer", "")
        if not h.get("grounded"):
            lines.append("（未经检索核实，仅供参考）%s" % ans)
        else:
            lines.append("%s" % ans)
    body = ("以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
            "仅为模型推测，不可直接采信。\n" + "\n".join(lines))
    # 旧标签 = 缺陷形态（commit 9214b01 之前）
    trace_old = "<reasoning_trace>\n" + body + "\n</reasoning_trace>\n\n"
    # 新标签 = 修复后实际发出的文本
    trace_new = "【多跳检索轨迹】\n" + body + "\n【轨迹结束】\n\n"
    return {
        "①旧标签+证据": trace_old + "（证据块占位）",
        "②无trace+证据": "（证据块占位）",
        "③仅旧标签": trace_old,
        "④空块(基线对照)": "",
        "⑤新标签+证据": trace_new + "（证据块占位）",
        "⑥仅新标签": trace_new,
    }


OLD_TAG_VARIANTS = {"①旧标签+证据", "③仅旧标签"}
CLEAN_VARIANTS = {"②无trace+证据", "⑤新标签+证据", "⑥仅新标签"}


def _call_stream(cli, model, msgs, max_tokens):
    """流式调用，返回 (content, reasoning, finish_reason, reasoning_tokens)。

    为什么必须流式
    ══════════════
    非流式请求在服务端生成完毕前不发送任何响应字节。长证据块 + 16000
    max_tokens 的组合会连续静默两分钟以上，中间负载均衡的空闲超时（实测
    ~120s，与客户端 read 超时无关）直接掐断连接，表现为 APIConnectionError
    且五次重试全部同样失败 —— 因为每次重试同样静默两分钟。

    流式让字节持续流动：每个 delta 都是一次读事件，空闲计时器不断被重置，
    连接不再因"太久没数据"被判定死亡。重建出的 content / finish_reason
    与非流式一致，空答判据不受影响。

    注意：max_tokens 取值本身不变，否则会改变被测行为。
    """
    kwargs = dict(model=model, messages=msgs, max_tokens=max_tokens,
                  stream=True)
    # 必须带 include_usage：不带时流里根本没有 usage 字段，下面 rt 会一律
    # 落成 0，把「τ=0」这条签名证据污染成全假阳性。若网关不认这个参数
    # （返回 400），才降级为不带它——此时 rt 记为 None 而不是 0，避免把
    # 「没拿到」当成「测到 0」。
    try:
        stream = cli.chat.completions.create(
            stream_options={"include_usage": True}, **kwargs)
    except Exception as e:
        if getattr(e, "status_code", None) not in (400, 404, 422):
            raise
        stream = cli.chat.completions.create(**kwargs)
    stream = iter(stream)

    parts, reasons, fin, rt = [], [], None, None
    for chunk in stream:
        ch = getattr(chunk, "choices", None) or []
        for c in ch:
            d = getattr(c, "delta", None)
            if d is not None:
                txt = getattr(d, "content", None)
                if txt:
                    parts.append(txt)
                rc = getattr(d, "reasoning_content", None)
                if rc:
                    reasons.append(rc)
            if getattr(c, "finish_reason", None):
                fin = c.finish_reason
        u = getattr(chunk, "usage", None)
        if u is not None:
            # 只认 completion_tokens_details.reasoning_tokens。取不到就保
            # 持 None，不要退而用 completion_tokens 或 0 充数：本实验的
            # 判据是「stop 且 τ=0」，填 0 会把「未上报」伪造成「确为 0」。
            try:
                rt = int(u.completion_tokens_details.reasoning_tokens or 0)
            except Exception:
                rt = None
    return "".join(parts), "".join(reasons), fin, rt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--cids", nargs="*", default=DEFAULT_CIDS)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--out", default="tag_cross_model.json",
                    help="输出文件名（相对 evals/out/blank_diag）")
    ap.add_argument("--resume", action="store_true",
                    help="从已有 --out 文件续跑，跳过已完成 (model,cid,variant,attempt)")
    ap.add_argument("--local", action="store_true",
                    help="本地 ollama 路由：基座名走 127.0.0.1:11434/v1，"
                         "用于固定 checkpoint 对照（权重不会像远端 alias 那样变）")
    ap.add_argument("--any-question", action="store_true",
                    help="允许非空答题（默认只取 agentloop 已空答的题）。"
                         "扩题量时用：抽样题在 agentloop 上多半不空，"
                         "若仍按空答筛就永远只能测到原来的 7 道题。")
    ap.add_argument("--variants", default="",
                    help="只跑指定变体，逗号分隔，支持 1-6 编号或名称前缀，"
                         "如 '1,3,4' 只跑 ①旧标签+证据 / ③仅旧标签 / ④空块。"
                         "宽题量扫描时用：题目覆盖是重点，变体谱已在 3 题上确立。")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="并发路数（默认 1 = 串行）。串行时单次长生成会把"
                         "墙钟时间线性叠加，扩题量时是主要瓶颈。"
                         "远端建议 6-8，本地 ollama 建议 2-3（受显存限制）。")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    key = load_key()
    if not key:
        print("❌ 取不到 API key（TOKENVERSE_API_KEY / CLAUDE_BC_API_KEY）")
        return 1
    os.environ["TOKENVERSE_API_KEY"] = key
    print("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
    print("题库载入 %d 题" % len(cases))

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    import httpx

    # ⚠️ 超时必须拆成分项，不能用标量。
    # 标量 `timeout=300.0` 会被 httpx 解释成 connect/read/write/pool 全是
    # 300s，而 read 的语义是「相邻两个数据块之间允许的最大间隔」。服务端
    # 若接受了连接却再不吐字节（实测：进程 STAT=S、CPU=0.0%、TCP 仍
    # ESTABLISHED、日志静默 10 分钟以上），只能等满 300s 才报错；再乘上
    # 外层 5 次重试且重试期间无任何输出，整条流水线看起来就是死掉了。
    # 分项后：connect/pool 快速失败，read 仍给足长生成（思考模型单次可
    # 产生上万字思维链），重试期间逐次打印耗时，静默即不可能发生。
    TIMEOUT = httpx.Timeout(connect=15.0, read=180.0, write=60.0, pool=15.0)
    if args.local:
        # 本地 ollama：权重固定在磁盘上，不会像远端 alias 那样被服务方热更新。
        # 这正是「stationary control」需要的性质 —— 若本地不漂而远端漂，
        # 漂移就只能来自 alias 背后的模型/服务栈变化，而非采样噪声。
        from src.configs.models_config import OLLAMA_HOST
        base_url = OLLAMA_HOST.rstrip("/") + "/v1"
        cli = OpenAI(base_url=base_url, api_key="ollama",
                     timeout=TIMEOUT, max_retries=0)
        print("✓ 本地路由 %s（固定 checkpoint）" % base_url)
    else:
        cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                     timeout=TIMEOUT, max_retries=0)
    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    # 预构造每题的变体（与基座无关，复用同一份文本才是干净对照）
    per_cid = {}
    for cid in args.cids:
        case = cases.get(cid)
        if not case:
            print("跳过 %s：题库无此题" % cid)
            continue
        # 取该题 agentloop 臂的 facts。优先空答行（原隔离网格的做法），
        # --any-question 时退而取任意有 facts 的行 —— 扩题量必需：
        # 抽样题在 agentloop 上大多不空，若仍按空答筛就只有 7 道题可用。
        cands = [x for x in rows if x["cid"] == cid
                 and x["arm"] == "agentloop" and (x.get("hop_facts") or [])]
        if args.any_question:
            al = cands[0] if cands else None
        else:
            al = next((x for x in cands if x.get("blank")), None)
        if not al:
            print("跳过 %s：无可用 facts 行（%s）"
                  % (cid, "含非空答" if args.any_question else "仅空答"))
            continue
        per_cid[cid] = (case.question, build_variants(al["hop_facts"]))
    # 变体筛选：编号 1-6 对应 VARIANTS 的顺序（①..⑥）
    if args.variants.strip():
        order = ["①旧标签+证据", "②无trace+证据", "③仅旧标签",
                 "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
        want = set()
        for tok in args.variants.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok in order:
                want.add(tok)
            elif tok.isdigit() and 1 <= int(tok) <= 6:
                want.add(order[int(tok) - 1])
            else:
                hit = [v for v in order if v.startswith(tok)]
                if hit:
                    want.add(hit[0])
        if not want:
            print("❌ --variants 没有匹配到任何变体")
            return 1
        per_cid = {c: (q, {k: v for k, v in vs.items() if k in want})
                   for c, (q, vs) in per_cid.items()}
        print("变体筛选：%s" % "、".join(sorted(want)))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    report = []
    dst = OUT / args.out
    done = set()
    if args.resume and dst.exists():
        try:
            prev = json.loads(dst.read_text())
        except Exception:
            prev = []
        for r in prev:
            if r.get("error"):
                continue          # 失败的不算完成，重跑
            report.append(r)
            done.add((r.get("model"), r.get("cid"), r.get("variant"),
                      r.get("attempt")))
        print("续跑：已有 %d 条可用记录，跳过已完成组合" % len(done))

    def flush():
        """增量存盘：每次调用后写一次，中断不丢结果。"""
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        tmp.replace(dst)

    nvar = len(next(iter(per_cid.values()))[1])
    jobs = []
    for model in models:
        for cid, (q, variants) in per_cid.items():
            for name, block in variants.items():
                for attempt in range(1, args.reps + 1):
                    if (model, cid, name, attempt) in done:
                        continue
                    jobs.append((model, cid, name, attempt, q, block))
    total = len(models) * len(per_cid) * nvar * args.reps
    print("\n基座 %d 个 × 题 %d 道 × 变体 %d × %d 次 = %d 次调用"
          "（已完成 %d，待跑 %d）"
          % (len(models), len(per_cid), nvar, args.reps, total,
             total - len(jobs), len(jobs)))

    msgs_cache = {}
    lock = threading.Lock()
    counter = {"n": 0}

    def run_one(job):
        """跑一次调用。必须并发：串行时单次长生成把墙钟时间线性叠加，
        252 次 × ~20s 就是 1.5 小时以上，而扩题量实验的瓶颈完全在这里。"""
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
            t0 = time.time()
            try:
                rsp = _call_stream(cli, model, msgs, args.max_tokens)
                break
            except Exception as e:
                last_err = e
                dt = time.time() - t0
                with lock:
                    print("    %-16s 第%d次 第%d试 %s (%.1fs) → 退避 %ds"
                          % (name, attempt, _try + 1, type(e).__name__, dt,
                             3 * (_try + 1)))
                    sys.stdout.flush()
                time.sleep(3 * (_try + 1))
        with lock:
            counter["n"] += 1
            n = counter["n"]
            if rsp is None:
                print("[%d/%d] %-16s 第%d次 💥 %s: %s"
                      % (n, len(jobs), name, attempt,
                         type(last_err).__name__, str(last_err)[:60]))
                report.append({
                    "model": model, "cid": cid, "variant": name,
                    "attempt": attempt,
                    "error": "%s: %s" % (type(last_err).__name__,
                                         str(last_err)[:200]),
                })
            else:
                content, reason, fin, rt = rsp
                content = content.strip()
                flag = "空" if not content else "有答案 %d 字" % len(content)
                rt_s = "未上报" if rt is None else "%dtok" % rt
                print("[%d/%d] %-16s 第%d次 %-12s finish=%-8s reasoning=%s"
                      % (n, len(jobs), name, attempt, flag, fin, rt_s))
                report.append({
                    "model": model, "cid": cid, "variant": name,
                    "attempt": attempt, "blank": not content,
                    "finish_reason": fin, "reasoning_tokens": rt,
                    "reasoning_chars": len(reason),
                    "content_preview": content[:200],
                })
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

    dst = OUT / args.out
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)
    summarize(report)
    return 0


def summarize(report):
    print("\n" + "=" * 86)
    print("  跨基座汇总：旧标签 vs 干净变体")
    print("=" * 86)
    agg = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"n": 0, "blank": 0, "det": 0, "err": 0}))
    for r in report:
        grp = ("旧标签" if r["variant"] in OLD_TAG_VARIANTS
               else ("干净" if r["variant"] in CLEAN_VARIANTS else "空块"))
        c = agg[r["model"]][grp]
        # 网络错误不计入分母：它不是模型行为，而是基础设施抖动。
        # 若计入，一次抖动就会把干净组空答率抬高，抹掉真实差异。
        if r.get("error"):
            c["err"] += 1
            continue
        c["n"] += 1
        if r.get("blank"):
            c["blank"] += 1
            # 确定性签名：stop + reasoning_tokens 明确等于 0。
            # 必须用 == 0 而不是 not：取不到 usage 时 rt 是 None，
            # not None 为真，会把「没测到」误记成「测到 0」，
            # 凭空造出签名证据。
            if (r.get("finish_reason") == "stop"
                    and r.get("reasoning_tokens") == 0):
                c["det"] += 1

    print(f"  {'基座':20s} {'旧标签空答':>12s} {'干净空答':>12s} "
          f"{'确定性签名':>12s} {'判定':>14s}")
    print("  " + "-" * 76)
    repro = []
    for model, g in agg.items():
        o, c = g["旧标签"], g["干净"]
        o_rate = o["blank"] / o["n"] * 100 if o["n"] else 0.0
        c_rate = c["blank"] / c["n"] * 100 if c["n"] else 0.0
        # 复现判据：旧标签空答率 >= 50% 且显著高于干净组，且有确定性签名
        ok = (o["n"] and o_rate >= 50.0 and o_rate - c_rate >= 40.0
              and o["det"] > 0)
        if ok:
            repro.append(model)
        print(f"  {model:20s} {o['blank']:3d}/{o['n']:<3d}={o_rate:5.1f}% "
              f"{c['blank']:3d}/{c['n']:<3d}={c_rate:5.1f}% "
              f"{o['det']:3d}/{o['blank'] or 1:<3d}      "
              f"{'✅ 复现' if ok else '❌ 未复现':>12s}"
              f"   (err {o['err']}/{c['err']})")
    print()
    print(f"  复现该机制的基座: {len(repro)}/{len(agg)}  {repro}")
    if len(repro) >= 2:
        print("  -> ✅ 机制跨基座可复现，主张可从「存在性」升级为")
        print("        「至少 N 个基座可复现」，证据面显著变宽。")
    elif len(repro) == 1:
        print("  -> ⚠️ 仅阳性对照复现，该标签效应确为 claude 特有。")
        print("        主线维持**存在性主张**，并在 Limitations 写明：")
        print("        已主动在 %d 个基座上尝试复现，均未触发 ——" % len(agg))
        print("        这使「单基座」从证据缺口变为**已检验的边界条件**。")
    print("  注：判据要求 finish_reason='stop' 且 reasoning_tokens=0，")
    print("      以排除预算截断（finish='length'）这种不同机制。")


if __name__ == "__main__":
    raise SystemExit(main())
