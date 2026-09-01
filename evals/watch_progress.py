"""中途巡检脚本：从评测日志里抽出可行动的信号。

为什么不直接读 --out 的 json：那个文件只在**全部跑完**时才落盘，
中途是空的。所以只能解析 stdout 日志。
"""
from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter, defaultdict

LOG = sys.argv[1] if len(sys.argv) > 1 else "evals/out/ev5.log"
PID = sys.argv[2] if len(sys.argv) > 2 else "74059"

# "  agentloop ✅    84201ms  cov=0.22 hops=3 llm=6 subs=[...]"
ROW = re.compile(
    r"^\s{2}(baseline|suggest3|agentloop)\s+(\S+?)\s+(\d+)ms\s+cov=([\d.]+)"
    r"(?:\s+hops=(\d+))?(?:\s+llm=(\d+))?"
)
QID = re.compile(r"^\[(\d+)/(\d+)\]\s+(\S+)\s+\((L\d)\)")


def main() -> None:
    with open(LOG, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    cur_q = cur_lv = None
    idx = total = 0
    # arm -> 统计
    ms = defaultdict(list)
    verdict = defaultdict(Counter)
    hops = defaultdict(Counter)
    llms = defaultdict(list)
    lvl_hit = defaultdict(Counter)   # (arm, level) -> 严格对/总
    slow: list[tuple[float, str, str, str]] = []
    warn = Counter()

    for ln in lines:
        m = QID.match(ln)
        if m:
            idx, total, cur_q, cur_lv = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            continue
        # 抓值得注意的告警
        if "超预算" in ln:
            warn["L4 web 超预算放弃联网"] += 1
        if "空内容" in ln:
            warn["LLM 空内容"] += 1
        if "思维链回收成功" in ln:
            warn["└ 思维链回收成功"] += 1
        if "抑制推理" in ln or "无法确定" in ln:
            warn["└ 抑制重试"] += 1
        if "调用超过" in ln:
            warn["⚠ loop LLM 墙钟超时"] += 1
        if "Error" in ln or "Traceback" in ln:
            warn["⚠ 异常"] += 1

        m = ROW.match(ln)
        if not m:
            continue
        arm, vd, t, _cov, hp, lm = m.groups()
        t_s = int(t) / 1000
        ms[arm].append(t_s)
        strict = vd.startswith("✅")
        verdict[arm]["✅严格" if strict else ("🟡宽松" if "宽松" in vd else "❌错")] += 1
        if cur_lv:
            lvl_hit[(arm, cur_lv)]["hit" if strict else "miss"] += 1
        if hp:
            hops[arm][int(hp)] += 1
        if lm:
            llms[arm].append(int(lm))
        if t_s > 200:
            slow.append((t_s, arm, cur_q or "?", cur_lv or "?"))

    et = subprocess.run(["ps", "-o", "etime=", "-p", PID],
                        capture_output=True, text=True).stdout.strip()
    alive = bool(et)
    sec = 0
    if alive:
        p = [int(x) for x in et.split(":")]
        sec = p[-1] + p[-2] * 60 + (p[-3] * 3600 if len(p) > 2 else 0)

    done = min(len(v) for v in ms.values()) if ms else 0
    print("=" * 74)
    print(f"进度 [{idx}/{total}]  完整完成 {done} 题  已运行 {sec/60:.0f} 分钟"
          f"  进程{'存活' if alive else '已退出'}")
    if done and sec:
        rate = sec / done
        print(f"速率 {rate:.0f}s/题(三臂)  剩余≈{(total-done)*rate/3600:.1f}h"
              f"  预计总计≈{total*rate/3600:.1f}h")
    print("=" * 74)

    for arm in ("baseline", "suggest3", "agentloop"):
        if arm not in ms:
            continue
        v, n = verdict[arm], len(ms[arm])
        s, lo = v["✅严格"], v["✅严格"] + v["🟡宽松"]
        arr = sorted(ms[arm])
        med = arr[len(arr) // 2]
        avg = sum(arr) / len(arr)
        print(f"{arm:<10} n={n:<3} 严格{s:>2}({s/n:.0%}) 宽松{lo:>2}({lo/n:.0%})"
              f"  中位{med:>5.0f}s 均值{avg:>5.0f}s 最差{arr[-1]:>5.0f}s"
              f"  LLM/题 {sum(llms[arm])/max(len(llms[arm]),1):.1f}")
        if hops[arm]:
            print(f"{'':<12}跳数 {dict(sorted(hops[arm].items()))}")

    print("-" * 74)
    print("分层（严格）:")
    for lv in ("L1", "L2"):
        row = []
        for arm in ("baseline", "suggest3", "agentloop"):
            c = lvl_hit[(arm, lv)]
            tot = c["hit"] + c["miss"]
            if tot:
                row.append(f"{arm} {c['hit']}/{tot}({c['hit']/tot:.0%})")
        if row:
            print(f"  {lv}: " + "  ".join(row))

    if warn:
        print("-" * 74)
        print("告警计数:")
        for k, c in warn.most_common():
            print(f"  {c:>4}  {k}")

    if slow:
        print("-" * 74)
        print(f"慢题(>200s) 共 {len(slow)} 例，最慢 5:")
        for t, arm, q, lv in sorted(slow, reverse=True)[:5]:
            print(f"  {t:>6.1f}s  {arm:<10} {q} ({lv})")


if __name__ == "__main__":
    main()
