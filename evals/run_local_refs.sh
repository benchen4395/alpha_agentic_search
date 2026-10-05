#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════
# 本地小模型参照组：qwen3:1.7b / qwen3.5:4b
# ════════════════════════════════════════════════════════════════════════
# 用途：给"loop 效应随基座能力变化"这个主张补上**更弱**和**同代更新**
# 两个参照点。主力数据点是 qwen3:4b-instruct-2507-q8_0（net=-5）。
#
# ⚠️ 必须串行，且必须等远端实验结束。实测本地推理与远端评测并行时：
#     可用内存 0.5GB、swap 31GB、四个进程 CPU 全 0.0%
#     3 分钟内进度一行都没推进（在等换页，不是在算）
# 本地模型权重与"每进程 4GB 评测开销"叠加，18GB 机器只能跑一路。
set -euo pipefail
cd "$(dirname "$0")/.."

PY="/opt/anaconda3/envs/search-agent/bin/python"
OUT_DIR="evals/out/multimodel"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LIMIT="${LIMIT:-116}"
REPEAT="${REPEAT:-2}"
LEVELS="${LEVELS:-1,2,3}"
ARMS="${ARMS:-baseline,agentloop}"

# 与远端跑次保持一致的韧性配置（见 run_multimodel.sh 里的踩坑记录）
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1

# 等远端实验收工。判据用"进程是否存在"而非"产出达标"：远端若因异常
# 提前退出，产出不达标但内存已释放，用达标判断会永远等下去。
echo "[local] 等待远端实验结束…"
waited=0
while pgrep -f "run_multimodel.sh" >/dev/null 2>&1 \
   || pgrep -f "model deepseek-v4-pro" >/dev/null 2>&1 \
   || pgrep -f "model qwen3.8-max" >/dev/null 2>&1 \
   || pgrep -f "model glm-5.3" >/dev/null 2>&1 \
   || pgrep -f "model kimi-k3" >/dev/null 2>&1 \
   || pgrep -f "model claude" >/dev/null 2>&1 \
   || pgrep -f "model gpt-5" >/dev/null 2>&1 \
   || pgrep -f "model deepseek-v4.1-flash" >/dev/null 2>&1; do
  sleep 300
  waited=$(( waited + 5 ))
  [ $(( waited % 120 )) -eq 0 ] && \
    echo "[local] 远端仍在跑（已等 $(( waited / 60 ))h）"
done
echo "[local] 远端已结束（等待 ${waited} 分钟），开始本地参照组"

# 参照组：一个更弱（1.7b）、一个同代更新（qwen3.5:4b）。
# 主力 qwen3:4b-instruct-2507-q8_0 已跑完，不重复。
MODELS=(
  "qwen3:1.7b"
  "qwen3.5:4b"
)

for m in "${MODELS[@]}"; do
  safe="local-$(echo "$m" | tr ':.' '--')"
  out="$OUT_DIR/gaia_${safe}_x${REPEAT}.json"
  log="$LOG_DIR/${safe}_x${REPEAT}.log"
  want=$(( LIMIT * 2 * REPEAT ))

  if [ -s "$out" ]; then
    rows=$("$PY" -c "
import json,sys
try: d=json.load(open('$out'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
    if [ "${rows:-0}" -ge "$want" ]; then
      echo "[skip] $m 已完成（${rows} 行）"; continue
    fi
    echo "[redo] $m 只有 ${rows}/${want} 行，断点续跑"
  fi

  attempt=0
  while : ; do
    attempt=$(( attempt + 1 ))
    echo "[run ] $m 第 ${attempt} 次尝试 ($(date '+%F %T'))"
    set +e
    "$PY" evals/run_multihop_eval.py \
          --dataset gaia --limit "$LIMIT" --levels "$LEVELS" \
          --arms "$ARMS" --repeat "$REPEAT" \
          --model "ollama:$m" --tag "$safe" --out "$out" \
          >> "$log" 2>&1
    rc=$?
    set -e

    if [ "$rc" -eq 0 ]; then
      echo "[done] $m -> $out ($(date '+%F %T'))"; break
    fi
    if [ "$rc" -ge 128 ]; then
      echo "[kill] $m 被信号 $(( rc - 128 )) 杀掉 —— 137 几乎总是内存不足"
      break
    fi
    # 本地推理没有网络依赖，熔断只可能是 ollama 服务挂了。
    # 不像远端那样无限等：探活 ollama，连不上就直接放弃这个模型。
    if [ "$rc" -eq 2 ]; then
      if curl -s -m 10 http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "[hold] $m 熔断但 ollama 存活，30s 后重试"
        sleep 30
        continue
      fi
      echo "[warn] $m 熔断且 ollama 无响应，放弃"
      break
    fi
    echo "[warn] $m 退出码 $rc ，放弃"
    break
  done
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " 本地参照组完成 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════"
"$PY" evals/cross_model_report.py "$OUT_DIR" || true
