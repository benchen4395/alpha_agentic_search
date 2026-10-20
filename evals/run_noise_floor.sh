#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# P2a 噪声底定标：零注入多轮重复
# ════════════════════════════════════════════════════════════════════
# 用法：
#   bash evals/run_noise_floor.sh          # 5 轮
#   REPEAT=8 bash evals/run_noise_floor.sh
#
# ════════════════════════════════════════════════════════════════════
# 为什么这个实验必须做，而且优先级高于其余 P1/P2
# ════════════════════════════════════════════════════════════════════
# 2026-10-20 实测，stage-matched 两档（同一批 116 题、同模型、同种子、
# 注入量都接近零）给出了完全不同的结果：
#
#   p=0.01   n=113  fix= 6  brk=6  net= +0   p=1.0000   BL=32.7% AL=32.7%
#   p=0.02   n=111  fix=17  brk=4  net=+13   p=0.0072   BL=27.0% AL=38.7%
#
# p=0.02 档总注入 = 3(BL)+2(AL) = 5 次。即便 5 次全部造成翻转，
# 最大可能净差也只有 ±5 —— 而实测 +13。至少 8 的净差与注入无关。
# 且两档的 fix 集合只重叠 5/17：翻转的是**不同的题**。
#
# 结论：这 +13 是运行间随机性，不是效应。而 McNemar 给了 p=0.0072。
#
# ── 这为什么是个方法论问题而不只是一次意外 ──
# McNemar 假设配对已吸收所有干扰变异。但两臂都是**随机系统**：
# 温度采样、检索非确定性、远端模型漂移（实测可达 9pp）。配对控制
# 不了这部分 —— 同一题在两臂上的随机性是独立的，不会相互抵消。
# 所以在这个设置下 McNemar 的 p 值**系统性偏乐观**。
#
# ── 本实验要产出什么 ──
# 零注入跑 N 轮，得到净差的**实测零分布**，进而回答：
#   ① 净差的运行间标准差是多少？（即"多大的净差才算真信号"）
#   ② McNemar 在纯噪声下的**实测假阳性率**是多少？
#      若远高于名义 5%，则论文中所有单轮 p 值都必须按此校正，
#      且必须在 Limitations 里披露。
#
# 这不是给已有结论找支持，是给自己所有结论定一把可信的尺子。
# 没有这把尺子，论文里每个 p 值都可以被审稿人用同样的方式质疑一次。
#
# ⚠️ 本实验**不能**用来否掉 L3 的 net=-16 (p=0.0070)：那个结果
#    n=338、跨多模型多轮汇总，样本基础厚得多。噪声底只说明
#    "单轮、单模型、n≈100 量级的两臂对比，p<0.01 可以从纯噪声长出来"。
# ════════════════════════════════════════════════════════════════════
set -euo pipefail

if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

cd "$(dirname "$0")/.." || exit 1

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
[ -x "$PY" ] || { echo "❌ 找不到 python: $PY"; exit 1; }

MODEL="${MODEL:-gpt-5.6-terra}"   # 与 stage-matched 同基座，噪声底才可比
LIMIT="${LIMIT:-116}"
REPEAT="${REPEAT:-5}"
OUTDIR="evals/out/noise_floor"
mkdir -p "$OUTDIR"
OUT="$OUTDIR/gaia_noisefloor_${MODEL//[.:]/-}_x${REPEAT}.json"

# ⚠️ 必须显式置零，不能依赖默认值。
# 若环境里残留 FAULT_P，这个实验会变成一个注入实验而**看不出区别** ——
# 产出文件名一样、行数一样，只有 faultstats 里能看出来。
export FAULT_P=0
unset FAULT_STAGES 2>/dev/null || true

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

export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1

# ── 等前序评测结束：撞 RPM 会污染噪声底本身
# 这里尤其不能将就 —— 本实验测的就是"无干预下的波动"，
# 若混入限流导致的失败，测出来的是限流噪声而非系统噪声。
while pgrep -f "run_multihop_eval.py" >/dev/null 2>&1; do
    echo "⏳ 已有评测在跑，等它结束（每 5min 查一次）  $(date '+%H:%M')"
    pgrep -fl "run_multihop_eval.py" | sed -E 's/.*--tag ([^ ]+).*/     在跑: \1/'
    sleep 300
done

keyname="$("$PY" evals/probe_key.py --model "$MODEL" 2>/dev/null)" || {
    echo "❌ $MODEL 没有 key 能打通"; exit 1; }
export TOKENVERSE_API_KEY="${!keyname}"

echo "════════════════════════════════════════════════════════════════════"
echo "  P2a 噪声底定标   model=$MODEL  repeat=$REPEAT  limit=$LIMIT"
echo "  FAULT_P=0（零注入）   key=$keyname"
echo "  开始 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
echo ""
echo "  目标：测净差的运行间分布 + McNemar 的实测假阳性率"
echo ""

# --repeat $REPEAT：这里**需要**多轮，与注入实验相反。
# 注入实验用 repeat=1 是因为注入序列已由种子固定，多轮只是重放；
# 而本实验要测的恰恰是轮次之间的随机差异，多轮是实验主体。
"$PY" evals/run_multihop_eval.py \
    --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
    --arms baseline,agentloop --repeat "$REPEAT" \
    --model "$MODEL" --tag "noisefloor_x${REPEAT}" --out "$OUT" \
    < /dev/null 2>&1 | tee "$OUTDIR/log_noisefloor.txt"

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  跑完 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
"$PY" evals/analyze_noise_floor.py --data "$OUT" || true
