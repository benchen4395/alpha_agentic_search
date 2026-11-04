#!/bin/zsh
# P2 采集驱动：批次 2/3/4 顺序执行，批间留间隔以形成独立批次。
# 批次 1 已完成（90/90）。预注册 §2 要求同日下午连续采集、批间隔 20-40 分钟。
set -x
cd /Users/chenben.cb/Downloads/alpha_agentic_search || exit 1
export KMP_DUPLICATE_LIB_OK=TRUE
PY=/opt/anaconda3/envs/search-agent/bin/python

for b in 2 3 4; do
  echo "===== BATCH $b START $(date +%H:%M:%S) ====="
  # 若该批已满 90 条则跳过（续跑语义）
  $PY evals/run_p2_batches.py --batch $b --workers 5
  echo "===== BATCH $b DONE rc=$? $(date +%H:%M:%S) ====="
  sleep 1200
done
echo "ALL BATCHES COMPLETE $(date +%H:%M:%S)"
