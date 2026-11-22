#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""窗口监视器：周期性探针 A 臂，窗口打开就自动启动完整的归属重述实验。

为什么需要它
════════════
归属重述实验（`diag_reframe.py`）只在**高窗口**里可判读：它要问的是
「reframe 能否把触发率压低」，而在低窗口里基准触发率本身就是 0，
没有可被压低的量。2026-11-22 的首轮就是这个情形——A 臂（与历史正对照
逐字节同形的形态）读到 0/20，五臂合并 1/99，全部无信息。

窗口的打开与关闭在几小时内发生，且不在别名层面留任何信号（正文 §7.1、
§7.4）。因此不能靠「过几天再试」，只能持续探针——但每 30 分钟跑满
五臂 100 次会浪费绝大部分调用。

探针只跑 A 臂
════════════
A 臂就是那个已知会触发的形态，它的触发率就是窗口状态本身的读数。
探针 6 次调用覆盖全部 5 道题（第 6 次回到第一题），命中数达到阈值
即判定窗口已开，随即启动完整实验并退出。

阈值为什么是 4/6
════════════════
本文的历史读数是 100、90、73、33 这类水平，很少落在中间。若真实率
为 100%，4/6 阈值必然命中；为 73% 时命中概率 0.85；为 60% 时 0.54；
为 40% 时 0.18。也就是说这个阈值要求的是「明确的高窗口」，
而不是勉强可见的窗口——在 40% 附近做抑制实验本来就读不出差异。

调用预算
════════
默认 30 分钟一次 × 6 次 = 12 次/小时。--max-hours 24 时上限 288 次探针
调用，外加一次完整的 100 次实验。探针记录全部落盘，可事后当时间序列看。

用法
════
  python evals/watch_reframe.py                       # 前台跑，Ctrl-C 停
  nohup python evals/watch_reframe.py > /tmp/watch.log 2>&1 &
  python evals/watch_reframe.py --interval 900        # 15 分钟一次
  python evals/watch_reframe.py --max-hours 0.1       # 只试一两轮（调试）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.diag_reframe import (  # noqa: E402
    ARMS, DEFAULT_CIDS, OUT, RESULT, _call_stream, build_arms, load_key,
    make_msgs)

PROBE_FILE = OUT / "reframe_probe.json"


def now() -> str:
    return datetime.now().strftime("%m-%d %H:%M:%S")


def load_probe_rows() -> list:
    if PROBE_FILE.exists():
        try:
            return json.loads(PROBE_FILE.read_text())
        except Exception:
            return []
    return []


def one_probe_round(cli, args, per_cid) -> tuple[int, int]:
    """跑一轮探针，返回 (命中数, 有效数)。结果追加落盘。"""
    rows = load_probe_rows()
    qs = list(per_cid.keys())
    hit = valid = 0
    for i in range(args.probe_n):
        cid = qs[i % len(qs)]
        q, arms = per_cid[cid]
        block, extra = arms["A_defect"]
        msgs = make_msgs(q, block, extra)
        rsp, last_err = None, None
        for _try in range(4):
            try:
                rsp = _call_stream(cli, args.model, msgs, args.max_tokens)
                break
            except Exception as e:
                last_err = e
                time.sleep(3 * (_try + 1))
        rec = {"ts": time.time(), "cid": cid, "arm": "A_defect"}
        if rsp is None:
            rec["error"] = "%s: %s" % (type(last_err).__name__,
                                       str(last_err)[:160])
            print("  %s %-9s 💥 %s" % (now(), cid, type(last_err).__name__))
        else:
            content, reason, fin, rt = rsp
            content = content.strip()
            trig = (not content) and fin == "stop"
            rec.update({"blank": not content, "finish_reason": fin,
                        "reasoning_tokens": rt})
            valid += 1
            hit += int(trig)
            print("  %s %-9s %s" % (now(), cid,
                                    "★触发" if trig else
                                    ("空/%s" % fin if not content
                                     else "%d字" % len(content))))
        rows.append(rec)
        tmp = PROBE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        tmp.replace(PROBE_FILE)
    return hit, valid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=1800,
                    help="探针间隔秒数（默认 1800 = 30 分钟）")
    ap.add_argument("--probe-n", type=int, default=6)
    ap.add_argument("--probe-min", type=int, default=4,
                    help="命中数达到此值即启动完整实验（默认 4/6）")
    ap.add_argument("--max-hours", type=float, default=24.0,
                    help="监视时长上限，0 表示不限")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--cids", nargs="*", default=DEFAULT_CIDS)
    ap.add_argument("--launch-args", default="--resume --force --concurrency 5",
                    help="命中后传给 diag_reframe.py 的参数")
    args = ap.parse_args()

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

    # 与正式实验同一套 facts、同一套变体文本
    rows = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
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
            per_cid[cid] = (case.question, build_arms(al["hop_facts"]))
    if not per_cid:
        print("❌ 没有可用题目")
        return 1

    # A 臂必须是那个已知形态：逐字节自检，防止有人改了 build_arms 而探针
    # 悄悄变成测别的条件。
    any_block = next(iter(per_cid.values()))[1]["A_defect"][0]
    if not any_block.startswith("<reasoning_trace>"):
        print("❌ A 臂不再是 <reasoning_trace> 形态，探针阈值失效，停止")
        return 1

    t0 = time.time()
    deadline = t0 + args.max_hours * 3600 if args.max_hours > 0 else None
    print("窗口监视启动 %s" % now())
    print("  间隔 %d 秒，探针 %d 次/轮，阈值 %d/%d，题 %d 道"
          % (args.interval, args.probe_n, args.probe_min, args.probe_n,
             len(per_cid)))
    if deadline:
        print("  上限 %.1f 小时" % args.max_hours)

    rnd = 0
    while True:
        rnd += 1
        print("\n── 第 %d 轮 %s ──" % (rnd, now()))
        hit, valid = one_probe_round(cli, args, per_cid)
        print("  %s 结果：%d/%d 触发" % (now(), hit, valid))

        if valid >= 4 and hit >= args.probe_min:
            print("\n✅ 第 %d 轮判定窗口已开（%d/%d）。启动完整实验。"
                  % (rnd, hit, valid))
            cmd = [sys.executable, str(ROOT / "evals/diag_reframe.py")] + \
                args.launch_args.split()
            print("  " + " ".join(cmd))
            sys.stdout.flush()
            rc = subprocess.call(cmd, cwd=str(ROOT))
            print("\n完整实验退出码 %d，%s" % (rc, now()))
            return rc

        if valid < 4:
            print("  ⚠️ 本轮有效调用不足 4 次（网络问题），不作判定")
        if deadline and time.time() > deadline:
            print("\n⏹ 已达监视时长上限，未遇到高窗口。探针记录见 %s"
                  % PROBE_FILE)
            return 0
        nxt = time.time() + args.interval
        print("  下一轮 %s" % datetime.fromtimestamp(nxt).strftime("%H:%M:%S"))
        sys.stdout.flush()
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
