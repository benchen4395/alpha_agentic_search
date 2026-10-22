#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# 控制流变体：实测分层 HV/MV，与 2605.23950 的 7.80× 对标
# ════════════════════════════════════════════════════════════════════
# 用法：
#   bash evals/run_harness_variant.sh            # 跑 H1 + H3 两个变体
#   VARIANTS=H1 bash evals/run_harness_variant.sh # 只跑 H1
#
# ════════════════════════════════════════════════════════════════════
# 为什么要跑这个实验（起因是一次**结论反转**，记录下来以免反复）
# ════════════════════════════════════════════════════════════════════
# 2026-10-22 上午的判断是「不跑跨 harness 复刻，改为主动收窄主张」。
# 当天下午查完 2605.23950 原文后**推翻**了这个判断。
#
# 原设想：若该文用不同 harness 得到同向结论，就能引用代替自跑。
# 实际：该文的**全部贡献就是证明换 harness 会导致结论反转** ——
#   HV=18.48pp² vs MV=2.37pp²，比值 7.80×
#   9 个模型对/harness 对比较中 6 个排序反转
#   其引用的 HAL：同一模型跨 scaffold 差 34pp，o4-mini 近 48pp
#
# 而我们已在 Introduction 用它的 HV/MV 当动机。这是自指困境：
# 审稿人只需把 7.80× 和 34pp 摆出来，问「你凭什么认为 L3 的 −4.7pp
# 不是 harness artifact」。**纯文字收窄主张挡不住带数字的反驳。**
#
# ── 但不是去反驳它，而是接入它的框架 ──
# 按 Zhang 的定义，我们的 agentloop 臂本身就是一个 harness 配置，
# baseline 更接近其 H1（无重试、无验证、无压缩）。所以我们测的 Δ
# 在其术语里**就是 HV 的一个分量**。
#
# → 本实验目标不是"证明结论可迁移"，而是**实测本文设置下的分层
#   HV/MV 并与 7.80× 对标**。这把劣势转成三条正面贡献：
#     ① 他们的 HV 来自聚合 pass@1；我们给出**按难度分层的 HV**
#     ② 他们附录 C 的扰动压测至今未执行；我们已执行（故障注入）
#     ③ 他们 difficulty 只用于抽样构造，Table 2 仍报聚合数字 ——
#        正是本文主张"聚合掩盖分层效应"所指的那类做法
#
# 【关键判据，两种结果都可写】
#   若 HV 在 L1/L2 大而在 L3 小 → L3 的退化恰是 harness **不敏感**
#     的那一部分，这是正面回答质疑。
#   若 L3 的 HV 也大 → 必须主动承认 L3 的幅度不可迁移，
#     在 Limitations 写明。
# 预先声明这一点，是为了避免跑完后按结果挑解释。
#
# ════════════════════════════════════════════════════════════════════
# 为什么旋钮选"停止条件"而不是"重试逻辑"
# ════════════════════════════════════════════════════════════════════
# 噪声底 580 行 agentloop 的实测跳数分布（注意口径见下）：
#
#   日志 hops=1 →  17 行 ( 2.9%)   循环内 0 跳
#   日志 hops=2 →  37 行 ( 6.4%)   循环内 1 跳
#   日志 hops=3 → 526 行 (90.7%)   循环内 2 跳 = **撞上限**
#
# 90.7% 的题撞到停止上限，说明它是**紧约束**，改它必然改变行为。
# 相比之下改重试逻辑在多数题上根本不触发。
# 另外 Zhang 的 Scheduling 层定义正是"agent loop + stopping rule"，
# 对标最直接。
#
# ⚠️ 口径陷阱：`run_multihop_eval.py:573` 记的是 `stats.hops + 1`
#   （+1 是为了对齐 baseline 的首跳口径）。所以日志里的 hops=3
#   对应循环内 2 跳，即 `AGENT_LOOP_MAX_HOPS=2` 跑满。
#   **不要把日志 hops=3 误读成"配置是 3"** —— 我第一次看到
#   "配置=2 但 526 行跑了 3 跳"时以为是配置没生效。
#
# ════════════════════════════════════════════════════════════════════
# 三个配置（H2 已有数据，只需补 H1 和 H3）
# ════════════════════════════════════════════════════════════════════
#   H1 (Minimal)  max_hops=1  llm_calls=4   停得早，接近单跳
#   H2 (Current)  max_hops=2  llm_calls=8   ← 本文主实验，**数据已有**
#   H3 (Extended) max_hops=4  llm_calls=16  停得晚，给足预算
#
# 命名刻意对齐 Zhang 的 H1/H2/H3，方便读者横向对照。
#
# ── 省下的成本：baseline 臂不用重跑 ──
# 实测 `baseline` 的 hops **恒为 1**（579/579），它根本不经过
# AgentLoop，所以对 `AGENT_LOOP_MAX_HOPS` 完全不敏感。
# 故 baseline 可直接复用噪声底 rep1 的数据作为**共享参照**，
# 本脚本只跑 agentloop 臂。
#
# ⚠️ 但 baseline 仍要**跑**，不能只跑 agentloop —— 原因是配对：
#   McNemar 需要同一轮内的两臂配对。跨文件拿 baseline 配对会把
#   运行间漂移（实测远端模型可达 9pp）混进来，而这正是 ±4.1pp
#   噪声底想排除的东西。省调用省不到这个份上。
#
# 成本：2 变体 × 232 行 × ~4.1 调用/行 ≈ 1900 次调用，约 3–4h。
#   （比原估的 950 翻倍，因为必须带上 baseline 臂做配对）
#
# ════════════════════════════════════════════════════════════════════
# ⚠️ 预注册的功效声明：L3 的 HV 注定读不出来
# ════════════════════════════════════════════════════════════════════
# 这一条必须写在跑之前，否则跑完再说就像是在找借口。
#
# GAIA 全量只有 **17 道 L3**（39/60/17），没有扩样空间。实测：
#
#   层   n    单题翻转   HV噪声底(零注入5轮)   SD
#   L1   39   2.56pp     1.58 pp²             1.26pp
#   L2   60   1.67pp     7.78 pp²             2.79pp
#   L3   16   6.25pp    35.99 pp²             6.00pp   ← 噪声底是 L1 的 23 倍
#
# L3 要让 HV 超过噪声底 2 倍，三个配置的准确率需相差 ≥12.7pp，
# 约等于 **2 道题** —— 而噪声本身就有 1 道题的量级。信噪比太低。
#
# → 所以本实验的**主力证据在 L1/L2**，L3 只做方向性报告。
# → 这不削弱实验价值：质疑是"整个结论是不是 harness artifact"，
#   若 L1/L2 的 HV 都读不出来，就说明本文的控制流不是敏感的那种，
#   这个推断不依赖 L3。
# → 但**不能**反过来说"L3 的 HV 小所以 L3 结论稳健" ——
#   L3 读不出来是功效问题，不是证据。分析脚本里已硬编码这条拦截。
# ════════════════════════════════════════════════════════════════════
set -euo pipefail

if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

cd "$(dirname "$0")/.." || exit 1

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
[ -x "$PY" ] || { echo "❌ 找不到 python: $PY"; exit 1; }

# 必须与噪声底/P1 同基座，否则 H2 的已有数据不可比
MODEL="${MODEL:-gpt-5.6-terra}"
LIMIT="${LIMIT:-116}"
VARIANTS="${VARIANTS:-H1,H3}"
OUTDIR="evals/out/harness_variant"
mkdir -p "$OUTDIR"

# ⚠️ 显式置零：本实验测的是控制流差异，不能让残留的 FAULT_P
# 把它变成一个注入实验。文件名和行数都看不出区别，只有
# faultstats 里能看出来 —— 这个坑噪声底脚本里已经记过一次。
export FAULT_P=0
unset FAULT_STAGES 2>/dev/null || true

# key 在 ~/.bash_profile 里，非交互 shell 读不到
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

# ── 等前序评测结束：撞 RPM 会让"控制流差异"里混进限流伪影
while pgrep -f "run_multihop_eval.py" >/dev/null 2>&1; do
    echo "⏳ 已有评测在跑，等它结束（每 5min 查一次）  $(date '+%H:%M')"
    pgrep -fl "run_multihop_eval.py" | sed -E 's/.*--tag ([^ ]+).*/     在跑: \1/'
    sleep 300
done

keyname="$("$PY" evals/probe_key.py --model "$MODEL" 2>/dev/null)" || {
    echo "❌ $MODEL 没有 key 能打通"; exit 1; }
export TOKENVERSE_API_KEY="${!keyname}"

run_variant() {
    local name="$1" hops="$2" calls="$3"
    local out="$OUTDIR/gaia_harness_${name}_${MODEL//[.:]/-}.json"

    echo ""
    echo "════════════════════════════════════════════════════════════════════"
    echo "  控制流变体 $name   max_hops=$hops  max_llm_calls=$calls"
    echo "  model=$MODEL  limit=$LIMIT  key=$keyname"
    echo "  开始 $(date '+%F %T')"
    echo "════════════════════════════════════════════════════════════════════"

    # 这两个 export 就是全部的"代码改动" —— config.py:236/249 本身
    # 支持 env 覆盖，且评测与生产同源（run_multihop_eval.py:500-508
    # 刻意不设评测专属参数），所以零代码改动即可实现变体。
    AGENT_LOOP_MAX_HOPS="$hops" \
    AGENT_LOOP_MAX_LLM_CALLS="$calls" \
    "$PY" evals/run_multihop_eval.py \
        --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
        --arms baseline,agentloop --repeat 1 \
        --model "$MODEL" --tag "harness_${name}" --out "$out" \
        < /dev/null 2>&1 | tee "$OUTDIR/log_harness_${name}.txt"

    # 跑完立刻验配置是否真生效 —— 不验证等于白跑
    "$PY" - "$out" "$hops" <<'PYEOF' || true
import json, sys, collections
d = json.load(open(sys.argv[1]))
want = int(sys.argv[2])
al = [r for r in d if r.get('arm') == 'agentloop' and not r.get('err')]
if not al:
    print("  ⚠️ 没有有效的 agentloop 行，无法验配置"); raise SystemExit
c = collections.Counter(r.get('hops') for r in al)
# 日志 hops = 循环内跳数 + 1，所以上限对应 want+1
cap = want + 1
over = sum(n for h, n in c.items() if h and h > cap)
print(f"  跳数分布(日志口径): {dict(sorted((k, v) for k, v in c.items() if k is not None))}")
print(f"  上限应为 {cap}（=max_hops {want} +1 对齐 baseline 首跳）")
if over:
    print(f"  ❌ 有 {over} 行超过上限 —— 配置没生效！")
else:
    print(f"  ✅ 无超限行，配置已生效")
    at_cap = c.get(cap, 0)
    print(f"  撞上限 {at_cap}/{len(al)} = {at_cap/len(al)*100:.1f}%（饱和度）")
PYEOF
}

for v in ${VARIANTS//,/ }; do
    case "$v" in
        H1) run_variant H1 1 4  ;;
        H3) run_variant H3 4 16 ;;
        H2) echo "⚠️ H2 就是主实验配置(max_hops=2)，数据已在 noise_floor/，跳过" ;;
        *)  echo "❌ 未知变体: $v（可选 H1/H3）"; exit 1 ;;
    esac
done

echo ""
echo "════════════════════════════════════════════════════════════════════"
echo "  全部跑完 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
echo "  下一步：$PY evals/analyze_harness_variant.py"
echo "  它会算分层 HV/MV 并与 2605.23950 的 7.80× 对标"
