#!/bin/bash
# ════════════════════════════════════════════════════════════════════════
# P0 补实验：stage-matched 剂量对照 + 注入多模型化
# ════════════════════════════════════════════════════════════════════════
#
# 【要解决的两个审稿人必问问题】
#
# 问题一：剂量不可比（stage-matched 实验）
#   现有三档注入挂在 llm_client.chat() 全局入口，两臂所有 stage 都按同一
#   个 p 命中。实测剂量（逐行 llm 字段）：
#       p=0.0065  BL k=1.00 AL k=6.96  剂量比 6.82x
#       p=0.0157  BL k=1.00 AL k=7.25  剂量比 6.90x
#       p=0.0480  BL k=1.00 AL k=7.09  剂量比 6.13x
#   即 agentloop 承受 6-7 倍"治疗剂量"。这不是对等对照。
#
#   解法：用 FAULT_STAGES=summary 只对 summary stage 注入。
#   为什么这个 stage 恰好剂量匹配？查 faultstats 的 calls_by_stage：
#       summary=232 = 116(BL 的 _answer) + 116(AL 的 _answer)
#       planner=116, search_agent=225, update_agent=53, summary_extract=331
#   全是 AL 专有。AL 总调用 841 = 116 + 725，算术严丝合缝。
#   因为 run_multihop_eval.py 的 _llm() 把 stage 硬编码为 "summary"，
#   两臂的最终作答都只经由它调用一次 → k_bl = k_al = 1
#   → 预测Δ = [(1-p)^1 - (1-p)^1] × 100 = 0
#
#   这意味着：任何观测到的 Δ 都**不能用调用次数放大解释**。这是干净
#   的单因子对照，直接回答"放大机制是否唯一来源"。
#
#   三种可能结果与含义：
#     Δ ≈ 0（同零注入）  → 放大机制完全解释此前现象，η 假说确认
#     Δ 显著为负         → 放大不是唯一来源，需新解释
#     Δ 显著为正         → 支持超补偿（与全局注入的 p=0.05 档一致）
#
# 问题二：注入实验只有单模型（多模型化）
#   现有 η=-0.26 只来自 gpt-5.6-terra，却要被用来论证关于 agentloop
#   架构的普遍结论。补 3 个模型覆盖能力谱：
#     claude-opus-5      最强（52.2% 准确率），验证是否强模型才超补偿
#     deepseek-v4-pro    中强（29.3%）
#     qwen3:4b-instruct  弱  （8.6%），验证弱基座是否有同样机制
#
# 【用法】
#   bash evals/run_fault_injection_p0.sh stage      # 只跑 stage-matched
#   bash evals/run_fault_injection_p0.sh models     # 只跑多模型
#   bash evals/run_fault_injection_p0.sh all        # 全部（约 40h）
#
# 【成本估算】
#   stage-matched: 3 档 p × 116 题 × 2 臂 ≈ 10h（单模型）
#   多模型: 3 模型 × 1 档 p=0.05 × 116 × 2 ≈ 30h
#   合计约 40h，可并行到 ~20h（两批同时跑，注意机器负载）
#
# ⚠️ 本脚本产出仍**不可**用作模型能力结论，只用于方法论分析。
# ════════════════════════════════════════════════════════════════════════
set -o pipefail
cd "$(dirname "$0")/.." || exit 1

# ════════════════════════════════════════════════════════════════════
# caffeinate 重入守卫
# ════════════════════════════════════════════════════════════════════
# 教训（commit 886ff60）：三个长跑脚本漏挂 caffeinate，机器重启后
# 三个任务全军覆没。caffeinate 必须挂在最外层，且用 bash $0 而不是
# 直接 exec $0 —— write_to_file 新建的脚本默认 0644 没有执行位，
# `exec caffeinate "$0"` 会 Permission denied（commit fdd207f）。
if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
if [ ! -x "$PY" ]; then
  echo "❌ 找不到 python: $PY"; exit 1
fi

# ════════════════════════════════════════════════════════════════════
# API key：从 ~/.bash_profile 精确取，不整体 source
# ════════════════════════════════════════════════════════════════════
# 为什么不 `source ~/.bash_profile`：它内含 conda init 块，在 `set -u`
# 下会因引用未定义变量让整个脚本静默退出（实测：跑到 source 那行就
# 结束，日志为空、没有任何报错）。只取需要的变量。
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
  echo "❌ TOKENVERSE_API_KEY / CLAUDE_BC_API_KEY 都未设置，终止"
  echo "   （否则会跑出 116 题全 err，40 小时白烧）"
  exit 1
fi

# 逐模型探活选 key。不能靠「上次哪把好用」—— 402/403 不会让脚本崩，
# 只会把每道题写成一行 err 废数据跑完（实测 kimi-k3 这样全废 40 行）。
pick_key_for() {
  local m="$1" name
  name=$("$PY" evals/probe_key.py --model "$m" 2>/dev/null) || return 1
  [ -n "$name" ] || return 1
  echo "$name"
}

# ════════════════════════════════════════════════════════════════════
# 网络韧性与节流（与 run_multimodel.sh 保持一致）
# ════════════════════════════════════════════════════════════════════
# ⚠️ LLM_RPM_LIMIT 是**实验公正性**设置，不是性能设置：
# agentloop 每题 7~9 次调用，撞 429 的概率是 baseline 的 7~9 倍。
# 不节流就会系统性地让 loop 看起来更差 —— 恰好与待检验结论同方向，
# 等于预先写好了结论。
export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1
export FAULT_MODE=empty
OUTDIR="evals/out/fault_injection"
mkdir -p "$OUTDIR"

FAULT_SEED="${FAULT_SEED:-20261019}"
# LIMIT 默认 116（GAIA text-only 全集）。做 2~3 题的冒烟验证时
# 用 LIMIT=2 覆盖，避免为了验证而跑满 40 小时。
LIMIT="${LIMIT:-116}"
MODE="${1:-all}"

echo "════════════════════════════════════════════════════════════════════"
echo "  P0 补实验   mode=$MODE   seed=$FAULT_SEED"
echo "  开始 $(date '+%Y-%m-%d %H:%M:%S')"
echo "════════════════════════════════════════════════════════════════════"

# ════════════════════════════════════════════════════════════════════
# 并行守卫：用 pgrep 认 --tag，不用 PID 锁文件
# ════════════════════════════════════════════════════════════════════
# 教训（commit 9f79fc9）：PID 锁文件有竞态 —— B 进程能在 A 写入 PID
# 之前的空文件窗口里"抢到"锁。pgrep 直接查进程 0 开销，进程死了就
# 查不到，无需清理任何状态。--tag 对每个实验唯一。
guard() {
    local tag="$1"
    if pgrep -f "tag $tag" >/dev/null 2>&1; then
        echo "⏭  $tag 已在运行，跳过"
        return 1
    fi
    return 0
}

run_one() {
    local tag="$1"; shift
    local out="$1"; shift
    local stages="$1"; shift
    local p="$1"; shift
    local model="$1"; shift

    guard "$tag" || return 0

    # 模型分两类：远端（TokenVerse，需探活选 key）与本地（ollama）。
    # 本地模型不探活 —— probe_key 对 ollama 名会 404，那是正常的，
    # 不是故障。评测侧用 `--model ollama:<name>` 走本地分支。
    local model_arg="$model" keyname="-"
    if [[ "$model" == ollama:* ]]; then
        local bare="${model#ollama:}"
        if ! ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$bare"; then
            echo "⏭  $tag: 本地模型 $bare 未在 ollama 中，跳过"
            return 0
        fi
    else
        # 探活：模型名写错或 key 打不通时立即退出，而不是跑出 116 行 err。
        # 实测教训：kimi-k3 曾这样全废 40 行；claude-5（少了 opus）直接 404。
        if ! keyname="$(pick_key_for "$model")"; then
            echo "⏭  $tag: $model 没有任何 key 能打通，跳过（不写废数据）"
            return 0
        fi
        export TOKENVERSE_API_KEY="${!keyname}"
    fi

    echo "────────────────────────────────────────────────────────────"
    echo "▶ $tag   p=$p  stage=${stages:-ALL}  model=$model_arg  key=$keyname"
    echo "  → $out"
    echo "────────────────────────────────────────────────────────────"

    # repeat=1：注入随机性已由固定种子控制，多轮只是重放同一序列，
    # 不增加信息却多花一倍预算（与原注入脚本同一决策）。
    #
    # FAULT_STAGES：空串表示全 stage 注入（保持与原实验可比）；
    # 非空表示只注入指定 stage（stage-matched 对照）。
    FAULT_P="$p" \
    FAULT_STAGES="$stages" \
    FAULT_SEED="$FAULT_SEED" \
    $PY evals/run_multihop_eval.py \
        --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
        --arms baseline,agentloop --repeat 1 \
        --model "$model_arg" \
        --tag "$tag" \
        --out "$out" 2>&1 | tee "$OUTDIR/log_${tag}.txt"
    local rc=${PIPESTATUS[0]}
    echo ""
    if [[ $rc -eq 2 ]]; then
        echo "⚠️ $tag 熔断退出（基建故障）。等 300s。重跑本脚本可续上。"
        sleep 300
    elif [[ $rc -ne 0 ]]; then
        echo "⚠️ $tag 异常退出 rc=$rc"
    else
        echo "✓ $tag 完成"
    fi
    echo ""
}

# ════════════════════════════════════════════════════════════════════
# A. stage-matched 剂量对照（P0-1）
# ════════════════════════════════════════════════════════════════════
# 只对 summary 注入 → k_bl = k_al = 1 → 预测Δ = 0
# 用 gpt-5.6-terra 与原全局注入实验同模型、同种子、同题集，可直接对比。
if [[ "$MODE" == "stage" || "$MODE" == "all" ]]; then
    echo "═══ A. stage-matched 剂量对照（FAULT_STAGES=summary）═══"
    echo "    预测Δ = 0（两臂 k 相等）"
    echo ""
    for pair in "001:0.01" "002:0.02" "005:0.05"; do
        tagp="${pair%%:*}"
        p="${pair##*:}"
        run_one "faultstage_summary_p${tagp}" \
                "$OUTDIR/gaia_faultstage_summary_p${tagp}.json" \
                "summary" "$p" "gpt-5.6-terra"
    done
fi

# ════════════════════════════════════════════════════════════════════
# B. 注入多模型化（P0-2）
# ════════════════════════════════════════════════════════════════════
# 只跑 p=0.05 单档 —— 该档 η 的 CI 已排除 0（[-0.57,-0.02]），信号最强。
# 若预算允许可放开三档，但单档已足以回答"超补偿是否跨模型普遍"。
if [[ "$MODE" == "models" || "$MODE" == "all" ]]; then
    echo "═══ B. 注入多模型化（p=0.05 单档）═══"
    echo "    覆盖能力谱：强 / 中 / 弱"
    echo ""
    for m in "claude-opus-5" "deepseek-v4-pro" "ollama:qwen3:4b-instruct-2507-q8_0"; do
        slug=$(echo "$m" | sed 's/^ollama://' | tr ':.' '--')
        run_one "fault_p005_${slug}" \
                "$OUTDIR/gaia_fault_p005_${slug}.json" \
                "" "0.05" "$m"
    done
fi

echo "════════════════════════════════════════════════════════════════════"
echo "  全部完成 $(date '+%Y-%m-%d %H:%M:%S')"
echo "════════════════════════════════════════════════════════════════════"
echo ""
echo "下一步：python3 evals/paper_analyses.py --only eta"
echo "        然后对比 stage-matched 与全局注入的 η"
