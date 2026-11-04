#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间分辨探针 v2：随机间隔调度，测「驻留时长」与「自相关随 lag 的衰减」

要解决的具体混杂
════════════════
既有 epoch 的布局是「每格连跑 reps 次」。以 11-02 为例，GAIA-008 (i) 的
10 次调用发生在 20 秒之内（20:30:25–20:30:45）。于是期内观察到的阶梯形
0/1 序列（如 0000011111、1111111110）有三种互斥解释，而这批数据无法区分：

  H_dwell  状态驻留：组件在一段时间内保持一个状态，偶尔切换
  H_local  短程相关：相隔数秒的两次调用彼此相关（同一连接 / 同一路由）
  H_iid    纯 i.i.d.：只是恰好抽到这种排列

在固定 cadence 下，lag-1 与「同一分钟」完全重合，三者不可分。本脚本对
每个格子按 **对数均匀随机间隔** 采样，使得同一格子的相邻样本间隔覆盖
15 秒到 20 分钟。据此可直接估计

  P(两次采样同状态 | 间隔 = τ)

随 τ 的衰减曲线：
  - 若曲线在 τ≈1 分钟处即落到边际率水平  → H_local
  - 若曲线在 τ≈10 分钟仍显著高于边际率  → H_dwell
  - 若一开始就在边际率水平               → H_iid

同时，游程长度的分布给出驻留时间的直接估计。

调度
════
事件驱动：每个格子维护一个 next_due；工作线程取出最早到期的格子执行，
完成后从 LogUniform[15s, 1200s] 重抽下一次到期时间。多个线程并行但用锁
保证同一格不会被同时调度两次。随机种子固定，调度计划可复现。

用法
════
  python evals/run_timeseries_probe.py --hours 3 --out ts_probe_20261103.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    OUT, RESULT, build_variants, load_key,
)

_print_lock = threading.Lock()
_write_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


NAMED_VARIANTS = ["①旧标签+证据", "③仅旧标签"]

# 间隔分布（秒）：对数均匀，覆盖短程相关到跨小时的驻留
LAG_MIN, LAG_MAX = 15.0, 1200.0


def _load_answer_format_hint() -> str:
    """从 run_multihop_eval.py 源码取出 _ANSWER_FORMAT_HINT 字面量。

    直接 import 该模块会连带拉起 src.rag 的 Embedder（依赖 FlagEmbedding），
    而本脚本只做直接 chat 调用，用不到检索。仅解析源码里的字符串常量，
    保证送进模型的 prompt 与既有各期逐字节一致。
    """
    import ast
    lines = (ROOT / "evals" / "run_multihop_eval.py").read_text().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("_ANSWER_FORMAT_HINT = ")), None)
    if start is None:
        raise RuntimeError("在 run_multihop_eval.py 中找不到 _ANSWER_FORMAT_HINT")
    body = []
    for ln in lines[start:]:
        body.append(ln)
        if ln.rstrip() == ")" and len(body) > 1:
            break
    expr = body[0].split("=", 1)[1].strip()
    expr += "\n" + "\n".join(body[1:])
    return ast.literal_eval(expr)


def one_call(cli, model, cid, variant, msgs, seq, max_tokens):
    """执行一次调用。不重试，以保持时序语义干净；失败即记 error 由调度器跳过该次。"""
    t0 = time.time()
    try:
        rsp = cli.chat.completions.create(
            model=model, messages=msgs, max_tokens=max_tokens)
        lat = int((time.time() - t0) * 1000)
        msg = rsp.choices[0].message
        content = (getattr(msg, "content", None) or "").strip()
        reason = (getattr(msg, "reasoning_content", None) or "")
        try:
            rt = int(rsp.usage.completion_tokens_details.reasoning_tokens)
        except Exception:
            rt = None
        return {
            "model": model, "cid": cid, "variant": variant, "seq": seq,
            "blank": not content,
            "finish_reason": rsp.choices[0].finish_reason,
            "reasoning_tokens": rt, "reasoning_chars": len(reason),
            "ts": int(time.time()), "ts_start": int(t0), "latency_ms": lat,
            "content_preview": content[:200],
        }
    except Exception as e:
        lat = int((time.time() - t0) * 1000)
        return {
            "model": model, "cid": cid, "variant": variant, "seq": seq,
            "error": "%s: %s" % (type(e).__name__, str(e)[:200]),
            "ts": int(time.time()), "ts_start": int(t0), "latency_ms": lat,
        }


class Scheduler:
    """按 next_due 取最早到期的格子；线程安全，保证同格不被并发调度。"""

    def __init__(self, cells, rng):
        self.cells = list(cells)
        self.rng = rng
        self.next_due = {c: time.time() for c in self.cells}   # 首轮全部立即到期
        self.seq = {c: 0 for c in self.cells}
        self.lock = threading.Lock()
        self.deadline = None

    def next_lag(self) -> float:
        # 对数均匀 [LAG_MIN, LAG_MAX]
        u = self.rng.random()
        return math.exp(math.log(LAG_MIN) + u * (math.log(LAG_MAX) - math.log(LAG_MIN)))

    def acquire(self, now):
        """返回 (cell, seq) 或 None（本次没有到期任务）。"""
        with self.lock:
            if self.deadline is not None and now >= self.deadline:
                return None
            due = [(t, c) for c, t in self.next_due.items() if t <= now]
            if not due:
                return None
            due.sort()
            _, cell = due[0]
            # 立即推后，避免其他线程重复取到同一格
            self.next_due[cell] = now + self.next_lag()
            self.seq[cell] += 1
            return cell, self.seq[cell] - 1

    def wait_hint(self, now):
        with self.lock:
            if self.deadline is not None and now >= self.deadline:
                return 0.0
            return max(0.0, min(self.next_due.values()) - now)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--cids", nargs="+",
                    default=["GAIA-008", "GAIA-095", "GAIA-096"])
    ap.add_argument("--variants", nargs="+", default=NAMED_VARIANTS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--out", default="ts_probe_20261103.json")
    ap.add_argument("--max-tokens", type=int, default=16000)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / args.out

    done = {}
    if dst.exists():
        try:
            for r in json.loads(dst.read_text()):
                if r.get("error") or "blank" not in r:
                    continue
                done[(r["cid"], r["variant"], r["seq"])] = r
            log("✓ 续跑：已有 %d 条有效记录" % len(done))
        except Exception as e:
            log("⚠️ 旧文件无法解析，另起新文件：%s" % e)
            dst = OUT / args.out.replace(".json", ".corrupt.json")

    key = load_key()
    if not key:
        log("❌ 取不到 API key")
        return 1
    log("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI

    model = "claude-opus-5"

    try:
        _probe = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                        timeout=45.0, max_retries=0)
        _probe.chat.completions.create(
            model=model, max_tokens=8,
            messages=[{"role": "user", "content": "Say exactly: ok"}])
        log("✓ 端点探测通过")
    except Exception as e:
        log("❌ 端点探测失败，不启动：%s: %s" % (type(e).__name__, str(e)[:200]))
        return 2

    rows_src = json.loads(RESULT.read_text())
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}

    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=120.0, max_retries=0)

    from src.configs.prompts import build_summary_system
    from src.pipeline.evidence import build_user_message

    hint = _load_answer_format_hint()

    cell_msgs = {}
    for cid in args.cids:
        al = next((x for x in rows_src if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        case = cases.get(cid)
        if not al or not case:
            log("跳过 %s（无 blank 记录或缺题目）" % cid)
            continue
        variants = build_variants(al.get("hop_facts") or [])
        for name in args.variants:
            block = variants.get(name)
            if block is None:
                log("跳过 %s / %s（无此变体）" % (cid, name))
                continue
            cell_msgs[(cid, name)] = [
                {"role": "system", "content": build_summary_system() + hint},
                {"role": "user", "content": build_user_message(case.question, block)},
            ]

    cells = list(cell_msgs.keys())
    if not cells:
        log("❌ 没有可用格子")
        return 1

    log("\n探针格子 %d 个：" % len(cells))
    for cid, name in cells:
        log("  %-9s %-16s" % (cid, name))
    log("采样间隔：对数均匀 [%.0fs, %.0fs]；时长 %.1f 小时；并发 %d"
        % (LAG_MIN, LAG_MAX, args.hours, args.workers))
    log("=" * 78)

    rows = list(done.values())
    rng = random.Random(args.seed)
    sch = Scheduler(cells, rng)
    # 续跑时把已经采过的进度补回 next_due，避免首轮全部立刻到期
    for (cid, name, seq) in done:
        c = (cid, name)
        if c in sch.seq:
            sch.seq[c] = max(sch.seq[c], seq + 1)

    t_start = time.time()
    sch.deadline = t_start + args.hours * 3600
    n_ok = [0]
    n_err = [0]
    stop = threading.Event()

    def flush():
        with _write_lock:
            dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    def worker(wid):
        while not stop.is_set():
            now = time.time()
            got = sch.acquire(now)
            if got is None:
                if now >= sch.deadline:
                    return
                time.sleep(min(2.0, max(0.2, sch.wait_hint(now))))
                continue
            cell, seq = got
            cid, name = cell
            k = (cid, name, seq)
            if k in done:
                continue
            r = one_call(cli, model, cid, name, cell_msgs[cell], seq, args.max_tokens)
            if r.get("error"):
                n_err[0] += 1
                log("  %-9s %-16s seq%-3d 💥 %s" % (cid, name, seq, r["error"][:60]))
            else:
                n_ok[0] += 1
                rows.append(r)
                log("  %-9s %-16s seq%-3d %-4s %5.1fs"
                    % (cid, name, seq, "空" if r["blank"] else "有答案",
                       r["latency_ms"] / 1000.0))
            flush()

    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stop.set()
    flush()
    el = (time.time() - t_start) / 60.0
    log("=" * 78)
    log("✓ 完成：%d ok / %d err，总耗时 %.1f 分钟，%d 条记录"
        % (n_ok[0], n_err[0], el, len(rows)))
    log("输出：%s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
