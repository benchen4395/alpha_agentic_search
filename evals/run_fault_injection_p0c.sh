#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════
#  P0c —— claude-opus-5 补跑（p=0.05 全局注入）
# ════════════════════════════════════════════════════════════════════
#
# 【为什么又开一个文件】
# 规则不变：绝不修改正在运行的脚本。p0b 虽然已经退出，但它的日志
# 是既有产物的一部分；把修复写进新文件，能让"p0b 为什么失败、p0c
# 怎么修的"在 git 历史里一目了然。
#
# 【修掉 p0b 的两个缺陷】
#
# 缺陷 1：探活失败 = 整档放弃
#   p0b 等了 320 分钟才拿到执行权，却因为一次**瞬时**探活失败
#   （CLAUDE_BC_API_KEY 显示"额度耗尽"）直接 `return 0` 跳过，
#   还把跳过当成"完成"。而几分钟后手动探活两个 key 都是通的。
#   额度/限流是会恢复的，不该与"模型不存在"同等处理。
#   → 改为：探活失败进入退避重试，连续多轮都失败才放弃，且 return 1。
#
# 缺陷 2：rows_of 数总行数，含 err 行
#   claude 文件 197 行里 149 行是故障行，有效只有 48 行。
#   按总行数判断会得出"197/232，快好了"，实际连一半都不到。
#   评测层 resume 会丢弃 err 行，所以**有效行数**才是真实进度。
#   → 改为：只数 err 为空的行，与 resume 的口径对齐。
#
# 【为什么 claude 要补】
# 它是能力谱的上端（零注入 52.2%）。P0-2 要回答"超补偿是否跨模型
# 普遍"，缺了最强模型就只剩中档一个点，支撑不住任何跨模型结论。

set -euo pipefail
cd "$(dirname "$0")/.."

PY=/opt/anaconda3/envs/search-agent/bin/python
OUTDIR=evals/out/fault_injection
LIMIT=116
FAULT_SEED=20261019
MODEL="claude-opus-5"
TAG="fault_p005_claude-opus-5"
OUT="$OUTDIR/gaia_${TAG}.json"
WANT=$((LIMIT * 2))

mkdir -p "$OUTDIR"

# ── 防睡眠：Mac 合盖/息屏会挂起整条链，之前就这样丢过一整夜
if [ -z "${CAFF_WRAPPED:-}" ]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

# ── API key：从 ~/.bash_profile 精确抓，不整体 source
#    （source 会引入 conda init 块，在 set -u 下静默致命退出）
for v in CLAUDE_BC_API_KEY TOKENVERSE_API_KEY TAVILY_API_KEY SERPER_API_KEY IQS_API_KEY; do
    if [ -z "${!v:-}" ]; then
        val=$(awk -v k="$v" '
            $0 ~ "^export[ \t]+" k "=" {
                sub("^export[ \t]+" k "=", "", $0)
                gsub(/^["\x27]|["\x27]$/, "", $0)
                print $0
            }' ~/.bash_profile 2>/dev/null | tail -1)
        [ -n "$val" ] && export "$v=$val"
    fi
done
if [ -z "${TOKENVERSE_API_KEY:-}" ] && [ -z "${CLAUDE_BC_API_KEY:-}" ]; then
    echo "❌ 没有可用 API key，终止（否则跑出一堆 err 行）"; exit 1
fi

export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1
export FAULT_MODE=empty

# ── 有效行数：只数 err 为空的行
# 【为什么不能数总行数】评测层 resume 丢弃 err 行后重跑，所以总行数
# 里的故障行既不代表进度、也不会被当作已完成。claude 的 197 行里
# 149 行是熔断留下的故障行，按总行数判断会严重高估进度。
rows_ok() {
    "$PY" -c "
import json,sys
try: d=json.load(open('$1'))
except Exception: print(0); sys.exit()
if not isinstance(d,list): print(0); sys.exit()
print(sum(1 for x in d if not x.get('err')))" 2>/dev/null || echo 0
}

# ── 等待前序评测结束：撞 RPM 对 agentloop（每题 ~7 次调用）的打击是
#    baseline 的 7 倍，会制造出一个与待检验结论同方向的假信号。
wait_for_free() {
    local waited=0
    while pgrep -f "run_multihop_eval.py" >/dev/null 2>&1; do
        if [ $((waited % 60)) -eq 0 ]; then
            echo "⏳ 已有评测在跑，等它结束（每 5min 查一次）  $(date '+%H:%M')"
            pgrep -fl "run_multihop_eval.py" \
                | sed -E 's/.*--tag ([^ ]+).*/     在跑: \1/' || true
        fi
        sleep 300
        waited=$((waited + 5))
    done
    [ "$waited" -gt 0 ] && echo "✅ 前序评测已结束（等了 ${waited}min），开始"
    return 0
}

# ── 探活带退避：额度/限流会恢复，不等同于"模型不存在"
probe_with_backoff() {
    local model="$1" tries=0 max=5 wait=60
    while [ "$tries" -lt "$max" ]; do
        tries=$((tries + 1))
        local kn
        if kn="$("$PY" evals/probe_key.py --model "$model" 2>/dev/null)" \
           && [ -n "$kn" ]; then
            echo "$kn"; return 0
        fi
        echo "   探活失败（第 ${tries}/${max} 次），${wait}s 后重试" >&2
        sleep "$wait"
        wait=$((wait * 2))
    done
    return 1
}

echo "════════════════════════════════════════════════════════════════════"
echo "  P0c  claude-opus-5 补跑   $(date '+%Y-%m-%d %H:%M:%S')"
echo "════════════════════════════════════════════════════════════════════"
echo "  起始有效行 $(rows_ok "$OUT") / $WANT"
echo "  （原 197 行里 149 行是熔断故障行，有效仅 48）"
echo ""

attempt=0; max_attempt=6
while [ "$attempt" -lt "$max_attempt" ]; do
    attempt=$((attempt + 1))
    have=$(rows_ok "$OUT")
    if [ "${have:-0}" -ge "$WANT" ]; then
        echo "✅ 已完成（${have}/${WANT} 有效行）"; break
    fi

    wait_for_free

    if ! keyname="$(probe_with_backoff "$MODEL")"; then
        echo "❌ $MODEL 连续 5 次探活失败，放弃本轮。"
        echo "   这与 p0b 的区别：p0b 一次失败就当「完成」退出，"
        echo "   这里明确失败退出码，不会把跳过伪装成成功。"
        exit 1
    fi
    export TOKENVERSE_API_KEY="${!keyname}"

    echo "────────────────────────────────────────────────────────────"
    echo "▶ 第 ${attempt}/${max_attempt} 轮   key=$keyname   有效 ${have}/${WANT}"
    echo "────────────────────────────────────────────────────────────"

    # `< /dev/null` 不能省：nohup 下 fd 0 继承的失效句柄会让 Python 在
    # 解释器初始化阶段 fatal，评测代码一行都执行不到。
    set +e
    FAULT_P=0.05 FAULT_SEED="$FAULT_SEED" \
    "$PY" evals/run_multihop_eval.py \
        --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
        --arms baseline,agentloop --repeat 1 \
        --model "$MODEL" --tag "$TAG" --out "$OUT" \
        < /dev/null 2>&1 | tee -a "$OUTDIR/log_${TAG}.txt"
    rc=${PIPESTATUS[0]}
    set -e

    now=$(rows_ok "$OUT")
    echo "  本轮结束 rc=$rc   有效行 ${have} → ${now} / $WANT"

    if [ "${now:-0}" -ge "$WANT" ]; then echo "✅ 完成"; break; fi
    if [ "${now:-0}" -le "${have:-0}" ]; then
        echo "❌ 本轮零进展（${have} → ${now}），停止重试。"
        echo "   不是偶发限流，查 $OUTDIR/log_${TAG}.txt"
        exit 1
    fi
    echo "⚠️ 未跑满，等 300s 后续跑（resume 按 (cid,arm,rep) 去重）"
    sleep 300
done

final=$(rows_ok "$OUT")
echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  P0c 结束 $(date '+%Y-%m-%d %H:%M:%S')   有效 ${final}/${WANT} 行"
echo "════════════════════════════════════════════════════════════════════"
if [ "${final:-0}" -lt "$WANT" ]; then
    echo "⚠️ 未跑满，论文里须按实际完成数披露，不可当作满量。"
fi
echo "下一步：$PY evals/fault_injection_report.py"
