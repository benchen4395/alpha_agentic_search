#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════
# 等本地 ollama 跑次结束，再自动启动远端跨模型实验
# ════════════════════════════════════════════════════════════════════════
# 【为什么需要这个脚本】本地推理与远端评测**不能并行**：实测三路并发时
# 可用内存掉到 0.5 GB、swap 涨到 31 GB、四个进程 CPU 全是 0.0%，
# 3 分钟内一行进度都没推进 —— 本地模型权重与"每进程 4GB 的评测开销"
# 是叠加的，18 GB 机器扛不住。
#
# 但纯手工串行意味着本地跑完（预计十几小时、很可能在深夜）之后要靠人
# 盯着才能接上下一棒。这个脚本就是那个"接棒人"：轮询本地跑次的进程，
# 一旦退出就立刻拉起远端实验。
#
# ⚠️ 判据用的是「进程是否还在」而不是「产出行数是否达标」：
# 本地跑次可能因为熔断/异常提前退出，那时产出行数不达标，但内存已经
# 释放了，远端实验就该接着跑 —— 用行数判断会在这种情况下永远等下去。
set -euo pipefail
cd "$(dirname "$0")/.."

LOCAL_PAT="model ollama:"
echo "[chain] 等待本地 ollama 跑次结束…（每 5 分钟检查一次）"

waited=0
while pgrep -f "$LOCAL_PAT" >/dev/null 2>&1; do
  sleep 300
  waited=$(( waited + 5 ))
  if [ $(( waited % 60 )) -eq 0 ]; then
    rows=$(grep -cE '^  (baseline|agentloop)' \
           evals/out/multimodel/logs/local-qwen3-4b_x2.log 2>/dev/null || echo 0)
    echo "[chain] 本地跑次仍在进行（已等 $(( waited / 60 ))h，产出 ${rows} 行）"
  fi
done

echo "[chain] 本地跑次已结束（等待 ${waited} 分钟），启动远端跨模型实验"
exec caffeinate -i -s bash evals/run_multimodel.sh
