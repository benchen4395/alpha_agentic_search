#!/bin/zsh
# BrowseComp-ZH 全量重跑：289 题 × 2 轮 × 2 臂（baseline, agentloop）。
#
# 【为什么三模型并行】
# 论文没有要求"同期测量"：`tab:fix` 的说明明确写了
# "runs at different times, not interleaved"，多模型段只约束
# "All run the same harness and templates"，BCZ 段落也没有时间限定。
# 而串行实测是 1156 行 × 平均 64s ≈ 20.5h/模型，三个模型串行约 60h，
# 不现实。所以改成三进程并行。
#
# 【为什么每个进程 RPM 15】
# 网关是按 **account** 限流的，三个进程共用一把 key，所以限额必须按
# 进程数拆：15 × 3 = 45，与单进程串行时的总量完全一致 —— 并行只改变
# 墙钟，不改变对网关的压力总量，避免把一个"慢但稳"的跑法换成一个
# "快但会撞 429"的跑法（429 会被记成答错，系统性偏向某一只臂）。
#
# 【为什么每个模型自己串行两轮】
# `--repeat 2` 的两轮在同一进程内顺序执行，保证同一模型的运行间方差
# 是在同一时段测的；跨模型才并行。
#
# 断点续跑：run_multihop_eval.py 会从既有 --out 恢复成功行、丢弃故障行，
# 中断后直接重跑本脚本即可，不会重复烧配额。
set -u
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/envs/search-agent/bin/python
OUT=evals/out/bcz_rerun
mkdir -p "$OUT"

eval "$($PY evals/env_export.py)" || { echo "❌ 没有可用 key，退出"; exit 1; }

export LLM_RPM_LIMIT=${LLM_RPM_LIMIT:-15}
export LLM_RATE_RETRIES=${LLM_RATE_RETRIES:-10}
export LLM_RATE_BACKOFF_BASE=${LLM_RATE_BACKOFF_BASE:-5}
echo "[throttle] 每进程 LLM_RPM_LIMIT=$LLM_RPM_LIMIT × 3 进程 = $((LLM_RPM_LIMIT*3)) RPM 总量"

pids=()
for m in deepseek-v4.1-flash glm-5.3 qwen3.8-flash; do
  tag=$(echo "$m" | tr '.' '-')
  log="$OUT/bcz_${tag}.log"
  echo "═══ $(date '+%F %T') 启动 $m（pid 随后记录）"
  $PY evals/run_multihop_eval.py \
      --dataset bcz --limit 289 --arms baseline,agentloop --repeat 2 \
      --model "$m" --tag "bcz_${tag}_x2" \
      --out "$OUT/bcz_${tag}_x2.json" >> "$log" 2>&1 &
  pids+=($!)
  echo "    pid=$!  log=$log"
done

echo "[wait] 三个进程并行，等全部结束：${pids[@]}"
fail=0
for p in $pids; do
  if wait $p; then echo "✅ pid $p 正常结束"; else echo "❌ pid $p 退出码 $?"; fail=1; fi
done
echo "[done] $(date '+%F %T') fail=$fail"
exit $fail
