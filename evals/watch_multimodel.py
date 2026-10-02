#!/usr/bin/env python3
"""跨模型实验进度监控。

读取 evals/out/multimodel/logs/*.log，统计每个模型跑到第几题、
当前两臂的准确率、以及故障计数。

用法:
    python evals/watch_multimodel.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "evals/out/multimodel/logs"
OUT_DIR = ROOT / "evals/out/multimodel"

# [12/116] GAIA-093 (L1) ...
RE_PROG = re.compile(r"^\[(\d+)/(\d+)\]")
# 第 1/2 轮
RE_REP = re.compile(r"第 (\d+)/(\d+) 轮")
#   baseline  ✅    29098ms
RE_ARM = re.compile(r"^\s{2}(baseline|agentloop)\s+(✅|❌|🟡[^\s]*|🔵[^\s]*|⬛[^\s]*|⏱[^\s]*|💥)")


def scan(log: Path) -> dict:
    cur = total = 0
    rep = reps = 1
    hits: dict[str, dict[str, int]] = {
        "baseline": {"ok": 0, "bad": 0, "fault": 0},
        "agentloop": {"ok": 0, "bad": 0, "fault": 0},
    }
    try:
        text = log.read_text(errors="replace")
    except Exception:
        return {}
    for line in text.splitlines():
        m = RE_PROG.match(line)
        if m:
            cur, total = int(m.group(1)), int(m.group(2))
            continue
        m = RE_REP.search(line)
        if m:
            rep, reps = int(m.group(1)), int(m.group(2))
            continue
        m = RE_ARM.match(line)
        if m:
            arm, mark = m.group(1), m.group(2)
            if mark == "✅" or mark.startswith("🔵"):
                hits[arm]["ok"] += 1
            elif mark == "❌" or mark.startswith("🟡"):
                hits[arm]["bad"] += 1
            else:   # ⬛空 / ⏱超时 / 💥
                hits[arm]["fault"] += 1
    return {"cur": cur, "total": total, "rep": rep, "reps": reps,
            "hits": hits, "mtime": log.stat().st_mtime}


def main() -> int:
    if not LOG_DIR.exists():
        print(f"还没有日志目录 {LOG_DIR}")
        return 1

    logs = sorted(LOG_DIR.glob("*.log"))
    done = sorted(OUT_DIR.glob("*.json"))

    print(f"\n{'='*94}")
    print(f"  跨模型实验进度   {time.strftime('%F %T')}")
    print(f"{'='*94}")
    print(f"  {'模型':<26} {'轮次':<7} {'进度':<12} "
          f"{'BL 对/错/故障':<18} {'AL 对/错/故障':<18} {'状态'}")
    print(f"{'-'*94}")

    for log in logs:
        name = log.stem
        s = scan(log)
        if not s:
            continue
        b, a = s["hits"]["baseline"], s["hits"]["agentloop"]
        pct = f"{s['cur']}/{s['total']}" if s["total"] else "启动中"
        idle = time.time() - s["mtime"]
        # 结果文件已生成 = 该模型跑完
        finished = any(name.startswith(d.stem) or d.stem == name
                       for d in done)
        if finished:
            status = "✅ 完成"
        elif idle > 600:
            status = f"⚠️ 静默{int(idle/60)}分钟"
        else:
            status = "🏃 运行中"
        print(f"  {name:<26} {s['rep']}/{s['reps']:<5} {pct:<12} "
              f"{b['ok']:>4}/{b['bad']:<4}/{b['fault']:<6}   "
              f"{a['ok']:>4}/{a['bad']:<4}/{a['fault']:<6}   {status}")

    print(f"{'='*94}")
    if done:
        print(f"  已完成的结果文件: {', '.join(d.name for d in done)}")
        print(f"  汇总报告: python evals/cross_model_report.py "
              f"evals/out/multimodel/")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
