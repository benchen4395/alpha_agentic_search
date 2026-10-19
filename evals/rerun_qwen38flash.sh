#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════
# qwen3.8-flash 带守护的断点续跑
# ════════════════════════════════════════════════════════════════════════
# 【为什么需要这个脚本，而不是直接调 run_multihop_eval.py】
# 实测两次中断都不是模型问题，而是 TokenVerse 的**长窗口网络中断**：
#
#   第 1 次（83 行处）：13x Connection error + 3x 超 300s
#   第 2 次（136 行处）：39x Connection error + 2x 超 300s
#       错误分布 = 前 89 行几乎全成功，第 96 行起连续 40 行全失败
#
# 第 2 次已经把 EVAL_FAIL_FAST_N 提到 40 了，仍然被打穿 —— 说明
# 「提高熔断阈值」这条路走不通：阈值提得再高，也架不住持续 40+ 次的
# 中断窗口；而且阈值高了反而有害 —— 真·永久故障（余额耗尽、鉴权失效）
# 会白烧几十次调用才停。
#
# 正确的分工是：
#   熔断阈值  只负责「快速识别故障」    → 保持默认 12，不要调高
#   外层守护  负责「等网络恢复后续跑」  → 本脚本
#
# 熔断退出码是 2（见 run_multihop_eval.py:1059）。本脚本收到 2 就
# 等待 EXIT2_WAIT 秒再续跑，靠 [resume] 机制接上断点（只恢复成功行，
# 故障行一律丢弃重跑，避免网络故障被当成"模型答错"污染准确率）。
# ════════════════════════════════════════════════════════════════════════
# ⚠️ 刻意**不**用 `set -u`：下面要从 ~/.bash_profile 取 API key，而那个
# 文件含 conda 初始化等第三方逻辑，在 `set -u`（未定义变量即报错）下会
# 直接把脚本炸掉 —— 实测表现为「脚本启动后立刻静默退出、输出为空」，
# 极难归因（看上去像 nohup 或权限问题）。
set -o pipefail
cd "$(dirname "$0")/.."

# 挂 caffeinate 挡睡眠。实测教训：本脚本曾因机器重启被打死（281/464 行处）。
# 本脚本是守护循环，它自己就要活好几小时，所以必须用 exec 整体包起来——
# 只在内层 $PY 前加 caffeinate 的话，重试间隙的 sleep 窗口仍会被睡眠穿过。
if [[ -z "$CAFF_WRAPPED" ]]; then
    export CAFF_WRAPPED=1
    echo "[caffeinate] 挂防睡眠守护并重入脚本"
    exec caffeinate -ims "$0" "$@"
fi

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
MODEL="qwen3.8-flash"
TAG="qwen3-8-flash"
OUT="evals/out/multimodel/gaia_${TAG}_x2.json"
LOG="evals/out/multimodel/logs/${TAG}_x2.log"
LIMIT=116
REPEAT=2
WANT=$(( LIMIT * 2 * REPEAT ))     # 116 题 × 2 臂 × 2 轮 = 464

# 只摘 API key，不整体 source —— 见上面 set -u 那段的理由。
# key 不在环境里时才去 rc 文件捞，避免覆盖调用方显式传入的值。
if [ -z "${TOKENVERSE_API_KEY:-}" ] && [ -f ~/.bash_profile ]; then
  TOKENVERSE_API_KEY=$(
    grep -E '^[[:space:]]*export[[:space:]]+TOKENVERSE_API_KEY=' ~/.bash_profile \
    | tail -1 | sed -E 's/^[^=]*=//; s/^"//; s/"$//; s/^'"'"'//; s/'"'"'$//'
  )
  export TOKENVERSE_API_KEY
fi
if [ -z "${TOKENVERSE_API_KEY:-}" ]; then
  echo "[fail] TOKENVERSE_API_KEY 未设置，且 ~/.bash_profile 里也没捞到"
  exit 1
fi

export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
# ⚠️ 刻意**不**调高熔断阈值，理由见文件头。
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-12}"
export PYTHONUNBUFFERED=1

MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"
EXIT2_WAIT="${EXIT2_WAIT:-300}"    # 熔断后等 5 分钟让网络恢复

# 网络探活：连通才值得起评测进程（起一次要加载 596k FAISS + 1038 万实体
# KG，约 2~3 分钟，网络没好就起纯属浪费）。
probe_net() {
  "$PY" - <<'EOF' 2>/dev/null
import json, os, sys, urllib.request
req = urllib.request.Request(
    "https://INTERNAL_GATEWAY_REDACTED/chat/completions",
    data=json.dumps({"model": "qwen3.8-flash",
                     "messages": [{"role": "user", "content": "hi"}],
                     "max_tokens": 8}).encode(),
    headers={"Authorization": "Bearer " + os.getenv("TOKENVERSE_API_KEY", ""),
             "Content-Type": "application/json"})
try:
    urllib.request.urlopen(req, timeout=30)
except Exception:
    sys.exit(1)
EOF
}

# 当前已有多少**成功**行（err 行不算，因为它们会被 resume 丢弃重跑）
rows_ok() {
  "$PY" -c "
import json, sys
try:
    d = json.load(open('$OUT'))
except Exception:
    print(0); sys.exit()
print(sum(1 for x in d if isinstance(x, dict) and not x.get('err'))
      if isinstance(d, list) else 0)" 2>/dev/null || echo 0
}

echo "════════════════════════════════════════════════════════════════"
echo " qwen3.8-flash 守护续跑  $(date '+%F %T')"
echo " 目标 $WANT 行 | 当前成功 $(rows_ok) 行 | 熔断阈值 $EVAL_FAIL_FAST_N"
echo "════════════════════════════════════════════════════════════════"

attempt=0
while [ "$attempt" -lt "$MAX_ATTEMPTS" ]; do
  attempt=$(( attempt + 1 ))

  have=$(rows_ok)
  if [ "${have:-0}" -ge "$WANT" ]; then
    echo "[done] 已有 ${have}/${WANT} 成功行，收工 ($(date '+%F %T'))"
    exit 0
  fi

  # 探活失败就等，不白起进程
  if ! probe_net; then
    echo "[wait] 第 ${attempt} 次：网络不通，${EXIT2_WAIT}s 后重探 ($(date '+%F %T'))"
    sleep "$EXIT2_WAIT"
    continue
  fi

  echo "[run ] 第 ${attempt} 次尝试，已有 ${have}/${WANT} 行 ($(date '+%F %T'))"
  # `< /dev/null` 不能省：nohup 下 fd 0 可能是失效句柄，会让 Python 在
  # 解释器初始化阶段就 fatal（init_sys_streams: Bad file descriptor），
  # 评测代码一行都执行不到，退出码 1 会被误读成"模型异常"。
  "$PY" evals/run_multihop_eval.py \
        --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
        --arms baseline,agentloop --repeat "$REPEAT" \
        --model "$MODEL" --tag "$TAG" --out "$OUT" \
        < /dev/null >> "$LOG" 2>&1
  rc=$?

  now=$(rows_ok)
  echo "[exit] 退出码 $rc，成功行 ${have} → ${now}"

  case "$rc" in
    0)
      if [ "${now:-0}" -ge "$WANT" ]; then
        echo "[done] 跑满 ${now}/${WANT} 行 ($(date '+%F %T'))"; exit 0
      fi
      # 退出码 0 但没跑满：正常结束却不足量，再起一轮补
      echo "[hold] 退出码 0 但只有 ${now}/${WANT} 行，10s 后补跑"
      sleep 10
      ;;
    2)
      echo "[hold] 熔断（网络故障），${EXIT2_WAIT}s 后续跑"
      sleep "$EXIT2_WAIT"
      ;;
    *)
      if [ "$rc" -ge 128 ]; then
        echo "[kill] 被信号 $(( rc - 128 )) 杀掉，放弃"; exit "$rc"
      fi
      # 零进展 + 非熔断退出码 = 进程没起来（依赖/路径/语法问题），
      # 重试无意义，必须显式报出，否则会被当成"这模型不行"。
      if [ "${now:-0}" -le "${have:-0}" ]; then
        echo "[fail] 退出码 $rc 且零进展 —— 不是网络问题，请看日志尾部："
        tail -15 "$LOG" | sed 's/^/       | /'
        exit "$rc"
      fi
      echo "[hold] 退出码 $rc 但有进展，60s 后续跑"
      sleep 60
      ;;
  esac
done

echo "[stop] 已尝试 ${MAX_ATTEMPTS} 次，成功行 $(rows_ok)/${WANT}，不再重试"
exit 1
