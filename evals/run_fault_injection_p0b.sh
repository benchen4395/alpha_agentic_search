#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# P0b 补跑：claude 补齐 + stage-matched p=0.2 档
# ════════════════════════════════════════════════════════════════════
# 用法：
#   bash evals/run_fault_injection_p0b.sh          # 两项都做
#   bash evals/run_fault_injection_p0b.sh claude   # 只补 claude
#   bash evals/run_fault_injection_p0b.sh p020     # 只跑 p=0.2
#
# ════════════════════════════════════════════════════════════════════
# ⚠️ 为什么是独立脚本而不是改 run_fault_injection_p0.sh
# ════════════════════════════════════════════════════════════════════
# bash **不是**把脚本整体读进内存再执行的，它按**字节偏移**边读边执行。
# 当 p0.sh 正在被进程执行时，往它中间插几行会让那些进程跑完当前块后
# 按**旧偏移**继续读 —— 落点已经是别的内容，可能执行出语法碎片或整段
# 跳过。表现是"脚本莫名退出"，极难排查，还容易被误判成基建故障。
#
# 2026-10-20 实测：往 p0.sh 的 stage 块插 18 行时，54650(stage) 和
# 55798(models) 两个进程正在执行该文件，已回滚。
#
# 规则：**绝不修改正在运行的脚本。** 补跑一律新开文件。
# ════════════════════════════════════════════════════════════════════
set -euo pipefail

if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

cd "$(dirname "$0")/.." || exit 1

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
[ -x "$PY" ] || { echo "❌ 找不到 python: $PY"; exit 1; }

MODE="${1:-all}"
LIMIT="${LIMIT:-116}"
OUTDIR="evals/out/fault_injection"
# 种子必须与 P0 一致：同题集、同注入序列才能跨档位对比
FAULT_SEED="${FAULT_SEED:-20261019}"
mkdir -p "$OUTDIR"

# ── 等待前序 P0 结束
# 不是礼貌问题，是公正性问题：共用一个网关会撞 RPM，而 429 对
# agentloop（7 次调用/题）的打击是 baseline 的 7 倍 —— 会制造一个
# 与待检验结论**同方向**的假信号。实测 P0-2 的 claude 档就是被 8 次
# 429 推到熔断、丢了 18 题。
wait_for_free() {
    local waited=0
    while pgrep -f "run_multihop_eval.py" >/dev/null 2>&1; do
        if [ "$waited" -eq 0 ]; then
            echo "⏳ 已有评测在跑，等它结束（每 5min 查一次）..."
            pgrep -fl "run_multihop_eval.py" | sed -E 's/.*--tag ([^ ]+).*/     在跑: \1/'
        fi
        sleep 300
        waited=$((waited + 5))
        if [ $((waited % 60)) -eq 0 ]; then
            echo "   ... 已等 ${waited}min  $(date '+%H:%M')"
        fi
    done
    [ "$waited" -gt 0 ] && echo "✅ 前序评测已结束（等了 ${waited}min），开始"
    return 0
}

# ── API key：从 ~/.bash_profile 精确抓，不整体 source
# （source 会引入 conda init 块，在 set -u 下静默致命退出）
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

rows_of() {
    "$PY" -c "
import json,sys
try: d=json.load(open('$1'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0
}

# 熔断重试：claude 档就是被 429 推到熔断的，补跑时同样可能再撞。
# 评测层 resume 的去重键是 (cid, arm, rep) 而非仅 cid，所以反复重跑
# 能稳步推进，不会把单臂题当成"已完成"而留下无法配对的脏数据。
run_until_done() {
    local tag="$1" out="$2" stages="$3" p="$4" model="$5"
    local want=$((LIMIT * 2))
    local attempt=0 max_attempt=4

    while [ "$attempt" -lt "$max_attempt" ]; do
        attempt=$((attempt + 1))
        local have; have=$(rows_of "$out")
        if [ "${have:-0}" -ge "$want" ]; then
            echo "✅ $tag 已完成（${have}/${want} 行）"
            return 0
        fi

        wait_for_free
        local keyname
        if ! keyname="$("$PY" evals/probe_key.py --model "$model" 2>/dev/null)" \
           || [ -z "$keyname" ]; then
            echo "⏭  $tag: $model 没有 key 能打通，跳过（不写废数据）"
            return 0
        fi
        export TOKENVERSE_API_KEY="${!keyname}"

        echo "────────────────────────────────────────────────────────────"
        echo "▶ $tag  第 ${attempt}/${max_attempt} 轮   p=$p  stage=${stages:-ALL}"
        echo "  model=$model  key=$keyname   当前 ${have:-0}/${want} 行"
        echo "────────────────────────────────────────────────────────────"

        # `< /dev/null` 不能省：nohup 下 fd 0 继承的失效句柄会让 Python 在
        # **解释器初始化**阶段 fatal（init_sys_streams: Bad file descriptor），
        # 评测代码一行都执行不到，而退出码会被误读成"模型异常"。
        set +e
        FAULT_P="$p" FAULT_STAGES="$stages" FAULT_SEED="$FAULT_SEED" \
        "$PY" evals/run_multihop_eval.py \
            --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
            --arms baseline,agentloop --repeat 1 \
            --model "$model" --tag "$tag" --out "$out" \
            < /dev/null 2>&1 | tee -a "$OUTDIR/log_${tag}.txt"
        local rc=${PIPESTATUS[0]}
        set -e

        local now; now=$(rows_of "$out")
        echo "  本轮结束 rc=$rc   行数 ${have:-0} → ${now:-0} / $want"

        if [ "${now:-0}" -ge "$want" ]; then
            echo "✅ $tag 完成"
            return 0
        fi
        # 没有进展就不要再空转：说明不是偶发限流，而是稳定性故障。
        if [ "${now:-0}" -le "${have:-0}" ]; then
            echo "❌ $tag 本轮零进展（${have} → ${now}），停止重试。"
            echo "   不是偶发限流，查 $OUTDIR/log_${tag}.txt"
            return 1
        fi
        echo "⚠️ $tag 未跑满，等 300s 后续跑（resume 按 (cid,arm,rep) 去重）"
        sleep 300
    done
    echo "⚠️ $tag 用满 ${max_attempt} 轮仍未跑满，当前 $(rows_of "$out")/$want"
    echo "   论文里须按实际完成数披露，不可当作满量。"
    return 1
}

echo "════════════════════════════════════════════════════════════════════"
echo "  P0b 补跑   mode=$MODE   seed=$FAULT_SEED"
echo "  开始 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
echo ""

# ════════════════════════════════════════════════════════════════════
# A. claude-opus-5 补齐
# ════════════════════════════════════════════════════════════════════
# 原跑在 98/116 题熔断（8 次 429 全部集中在这个模型），留下 197 行。
# 那 197 行是干净的：err=0，空答 BL 5 / AL 6 基本对称，没有指向性偏差。
# 其中 99 个 cid 里有 1 个只有单臂 —— resume 的去重键是 (cid,arm,rep)，
# 会把缺的那半边补上，不会当成"已完成"。
if [[ "$MODE" == "claude" || "$MODE" == "all" ]]; then
    echo "═══ A. claude-opus-5 补齐（原 197/232 行）═══"
    run_until_done "fault_p005_claude-opus-5" \
        "$OUTDIR/gaia_fault_p005_claude-opus-5.json" \
        "" "0.05" "claude-opus-5" || true
    echo ""
fi

# ════════════════════════════════════════════════════════════════════
# B. stage-matched p=0.2 档
# ════════════════════════════════════════════════════════════════════
# ⚠️ 这不是"更极端的一档"，它是 P0-1 这组实验**唯一有统计功效**的一档。
#
# stage-matched 把注入点从 841 次调用收窄到 116 次，事件数降了 7 倍。
# 实测 p=0.01 档的后果：
#     baseline  calls=116 hits=0
#     agentloop calls=116 hits=1    ← 整档实验总共只注入了 1 次
# net=+0 / p=1.0000 这个结果同时符合两种解释 ——「剂量对齐后偏差消失」
# 和「根本没注入什么东西」—— 用这档数据**区分不开**。
# 三档合计期望命中仅 1+2+6 ≈ 9 次，结论会非常脆。
#
# p=0.2 档期望命中 ~23 次/臂，是前三档总和的 2.5 倍。
#
# 【为什么 stage-matched 不怕高 p】全局注入必须压在 5% 以下，是因为
# 1-(1-p)^k 在高 p 下饱和，放大效应进入非线性区、η 失去意义。
# 但这里两臂 k 都等于 1，预测Δ恒为 0，不存在饱和问题 ——
# 那个约束在本设计下根本不适用。
#
# 【读法】p=0.2 下若仍 net≈0 → 剂量对齐确实消除了偏差，这是强证据
#         （因为此时已有足够事件数能测出偏差）。
#         若 net 显著偏向某一臂 → 存在与调用次数无关的第二种机制，
#         当前"调用次数放大"的解释不完整。
if [[ "$MODE" == "p020" || "$MODE" == "all" ]]; then
    echo "═══ B. stage-matched p=0.2（本组唯一有功效的一档）═══"
    echo "    预测Δ = 0（两臂 k 均为 1）；期望命中 ~23 次/臂"
    echo ""
    run_until_done "faultstage_summary_p020" \
        "$OUTDIR/gaia_faultstage_summary_p020.json" \
        "summary" "0.2" "gpt-5.6-terra" || true
    echo ""
fi

echo "════════════════════════════════════════════════════════════════════"
echo "  P0b 结束 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
for f in "$OUTDIR/gaia_fault_p005_claude-opus-5.json" \
         "$OUTDIR/gaia_faultstage_summary_p020.json"; do
    [ -f "$f" ] && echo "  $(rows_of "$f") / $((LIMIT * 2)) 行   $(basename "$f")"
done
echo ""
echo "下一步：$PY evals/paper_analyses.py --only eta"
