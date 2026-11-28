#!/usr/bin/env python3
"""打印可被 shell eval 的环境变量导出语句（只导出名字，值不落日志）。

为什么用 Python 而不是 shell：`~/.bash_profile` 里的值**带引号**，用 awk/sed
抓取时引号嵌套很容易写错（踩过一次：`gsub` 里的引号把整个脚本变成语法错误）。
这里统一用 Python 解析，并对 `CLAUDE_BC_API_KEY` / `TOKENVERSE_API_KEY`
做运行时探活：只有 probe_key 判定可用的那把才作为 TOKENVERSE_API_KEY 导出。
"""
from __future__ import annotations
import os
import re
import subprocess
import sys
from pathlib import Path

VARS = ["CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY", "TAVILY_API_KEY",
        "SERPER_API_KEY", "IQS_API_KEY"]
LINE = re.compile(r"^export\s+([A-Z0-9_]+)=(.*)$")


def read_profile() -> dict[str, str]:
    out: dict[str, str] = {}
    p = Path.home() / ".bash_profile"
    if not p.exists():
        return out
    for raw in p.read_text(errors="ignore").splitlines():
        m = LINE.match(raw.strip())
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


def main() -> int:
    vals = {k: os.environ[k] for k in VARS if os.environ.get(k)}
    for k, v in read_profile().items():
        if k in VARS and k not in vals:
            vals[k] = v
    for k in ("CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY"):
        if k in vals:
            os.environ[k] = vals[k]
    alive = subprocess.run(
        [sys.executable, "evals/probe_key.py"],
        capture_output=True, text=True, env=os.environ).stdout.strip().splitlines()
    pick = alive[-1].strip() if alive else ""
    if pick in vals:
        vals["TOKENVERSE_API_KEY"] = vals[pick]
        print(f"echo '[key] 使用 {pick}'", file=sys.stderr)
    else:
        print("[env_export] 没有可用 key", file=sys.stderr)
        return 1
    for k, v in vals.items():
        print(f"export {k}='{v}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
