#!/bin/bash
# ════════════════════════════════════════════════════════════════════════
# 故障注入实验：把「调用次数不对称 → 方向性偏差」从轶事变成因果证据
# ════════════════════════════════════════════════════════════════════════
#
# 【要证明什么】
# agentloop 每题约 6~7 次 LLM 调用，baseline 只有 1 次。若每次调用有
# 概率 p 触发某个缺陷（返回空答→被判答错），则整题中招率为
#       baseline : P = p            agentloop: P = 1-(1-p)^k
# p=2%、k=6 时是 2.0% vs 11.4%。于是**在没有任何真实效应的前提下**，
# harness 会读出约 -9.4pp 的「agentloop 更差」。
#
# 这个推导此前只有轶事支撑（本项目踩过 5 个同构的坑，见
# DATA_PROVENANCE.md）。审稿人完全可以说「那是你们代码烂」。本实验
# 把 p 变成**实验者控制的自变量**，检验实测臂间差是否落在预测值上 ——
# 这就从相关性变成了因果性。
#
# 【为什么要扫 3 个 p 而不是 1 个】
# 单点吻合可能是巧合。而 1-(1-p)^k 是**非线性**的：p 翻倍时偏差并非
# 翻倍（p=1%→6.8%，p=2%→11.4%，只涨 1.7 倍而非 2 倍）。扫 3 个点才
# 能验证这条特定曲线，而不是任何一条单调递增的曲线。
#
# 【为什么选 gpt-5.6-terra】
# 1. 它是基线数据里弃答率最低的远端模型（修复后 1.7%）—— 本底噪声
#    越低，注入效应越干净，不会被模型自己的弃答淹没
# 2. 中位延迟约 12s，116 题 x 2 臂单轮约 40 分钟，三档可在半天内跑完
# 3. 它的真实效应已测（net=-5, p=0.4583, CI [-6.7,+2.4]）—— 注入前后
#    对比有明确的参照点
#
# 【用法】
#   bash evals/run_fault_injection.sh            # 跑全部三档
#   bash evals/run_fault_injection.sh 0.02       # 只跑 p=0.02
#
# ⚠️ 本脚本的产出**不可**用作模型能力结论，只能用于方法论分析。
#    产出目录与文件名都带 fault 标记，日志里也有横幅。
# ════════════════════════════════════════════════════════════════════════
set -o pipefail

cd "$(dirname "$0")/.." || exit 1

# ════════════════════════════════════════════════════════════════════
# 挂 caffeinate 挡睡眠 —— 否则长跑任务会被系统打死
# ════════════════════════════════════════════════════════════════════
# 实测教训：本脚本首次运行时没挂 caffeinate，跑到 p=0.01 的 77/232 行
# 时机器重启（3 个并行任务全挂）。本实验单档约 3 小时、三档约 9 小时，
# 这个长度下"机器不会睡/不会重启"不是个合理假设。
#
# 选项说明：
#   -i 挡系统空闲睡眠（最关键）
#   -m 挡磁盘睡眠（FAISS 索引 596k 向量在盘上，磁盘睡了会超时）
#   -s 挡系统睡眠（仅接电源时生效）
# 不加 -d：屏幕该睡就让它睡，没必要烧背光。
#
# 用 exec 重入而非在每个 $PY 前加 caffeinate：后者只能保护单次调用，
# 档与档之间的 sleep 300 窗口仍会被睡眠穿过。$CAFF_WRAPPED 防死循环。
if [[ -z "$CAFF_WRAPPED" ]]; then
    export CAFF_WRAPPED=1
    echo "[caffeinate] 挂防睡眠守护并重入脚本"
    # ⚠️ 用 `bash "$0"` 而非 `"$0"`：后者要求 $0 有可执行位，而通过
    # write_to_file 新建的脚本默认是 0644 —— 实测就碎在这里，报
    # "Permission denied" 且整个实验根本没跑起来（外层日志只有两行）。
    # 显式走 bash 与执行位无关，比 chmod 更不容易在下次新建脚本时复发。
    exec caffeinate -ims bash "$0" "$@"
fi

PY=/opt/anaconda3/envs/search-agent/bin/python
MODEL="gpt-5.6-terra"
OUTDIR="evals/out/fault_injection"
mkdir -p "$OUTDIR"

# ⚠️ 不要 `source ~/.bash_profile`：conda 的 init 段会引用未定义变量，
# 在严格模式下会让脚本静默退出（本仓库已踩过，见 rerun_qwen38flash.sh）。
# 只精确取出需要的那一个 key。
TOKENVERSE_API_KEY=$(grep -E '^[[:space:]]*export[[:space:]]+TOKENVERSE_API_KEY=' \
    ~/.bash_profile 2>/dev/null | tail -1 | sed -E 's/^[^=]*=//; s/^"//; s/"$//')
export TOKENVERSE_API_KEY
if [[ -z "$TOKENVERSE_API_KEY" ]]; then
    echo "❌ 未取到 TOKENVERSE_API_KEY，终止（否则会跑出 116 题全 err）"
    exit 1
fi

export LLM_TIMEOUT_SEC=300 EVAL_LLM_TIMEOUT=300 PYTHONUNBUFFERED=1
# 固定种子：注入序列必须可复现，否则「换个种子结论就变」无法反驳。
export FAULT_SEED=20261019
export FAULT_MODE=empty

# 要扫的 p 值。覆盖「真实缺陷的典型量级」：本项目 5 个真实缺陷里，
# 最轻的 claude reasoning_trace 是每次调用约 3.6%，最重的 think bug
# 接近 30%。取 1%/2%/5% 覆盖轻中度区间 —— 这是最危险的区间，
# 因为它小到不会触发任何告警，却足以翻转结论。
PS=("${@:-0.01 0.02 0.05}")
read -r -a PS <<< "${PS[*]}"

echo "════════════════════════════════════════════════════════════"
echo "  故障注入实验   model=$MODEL   seed=$FAULT_SEED"
echo "  要扫的 p: ${PS[*]}"
echo "════════════════════════════════════════════════════════════"

for p in "${PS[@]}"; do
    tagp="${p//./}"                      # 0.02 -> 002
    out="$OUTDIR/gaia_fault_p${tagp}.json"

    # ════════════════════════════════════════════════════════════════
    # 并发守卫：允许多个本脚本实例并行跑**不同**的 p 档
    # ════════════════════════════════════════════════════════════════
    # 【为什么要并行】三档串行约 9 小时，但三档之间**没有任何依赖**：
    # 各自独立的 out 文件、独立的注入序列。串行只是实现方式造成的，
    # 不是实验要求。并行后墙钟压到约单档耗时。
    #
    # 【并行引入的风险】先启动的实例跑完 p=0.01 后会继续循环到 p=0.02，
    # 而那时另一个实例可能正在跑 p=0.02。两个进程同时写同一个 out、
    # 且都带 resume，会互相覆盖对方的行（`_flush()` 是整文件
    # write_text 而非追加）。后果是行数反复抖动、最终缺行，**且不报错**。
    #
    # 【为什么用 pgrep 认 --tag，而不是 PID 锁文件】
    # 锁文件要处理"持有者已死"的陈旧锁，否则一次崩溃就需要人工介入，
    # 与无人值守的目标冲突；而清理陈旧锁又会引入"锁已建、PID 未写"的
    # 竞态窗口（实测确实会让两个实例同时持锁）。
    # 直接问操作系统"有没有正在跑这一档的进程"则天然自愈：进程死了
    # 就查不到，无需清理任何状态。`--tag fault_pXXX` 对每档唯一。
    if pgrep -f "tag fault_p${tagp}" >/dev/null 2>&1; then
        echo ""
        echo "⇄ p=$p 已有进程在跑，跳过（并行实例各跑一档）"
        continue
    fi

    # 已完成就跳过：本脚本可能被反复调用（断网重试）。
    # 判据用**成功行数**而非文件是否存在 —— err 行在 resume 时会被
    # 丢弃重跑，按文件行数判断会把半成品误判为已完成。
    if [[ -f "$out" ]]; then
        nok=$($PY - "$out" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(sum(1 for r in d if not r.get("err")))
except Exception:
    print(0)
EOF
)
        if [[ "$nok" -ge 232 ]]; then
            echo ""
            echo "✓ p=$p 已完成（$nok 成功行），跳过"
            continue
        fi
        echo ""
        echo "↻ p=$p 续跑（已有 $nok/232 成功行）"
    fi

    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "▶ p=$p  →  $out"
    echo "────────────────────────────────────────────────────────────"

    # repeat=1：注入实验不需要多轮。多轮是用来估**运行间随机性**的，
    # 而本实验的随机性来源（注入）已由固定种子控制，再跑一轮只是
    # 把同一条注入序列重放，不增加任何信息，却要多花一倍预算。
    FAULT_P="$p" $PY evals/run_multihop_eval.py \
        --dataset gaia --limit 116 --levels 1,2,3 \
        --arms baseline,agentloop --repeat 1 \
        --model "$MODEL" \
        --tag "fault_p${tagp}" \
        --out "$out" 2>&1 | tee "$OUTDIR/log_p${tagp}.txt"

    rc=${PIPESTATUS[0]}
    echo ""
    if [[ $rc -eq 2 ]]; then
        echo "⚠️ p=$p 熔断退出（基建故障）。等 300s 后继续下一档。"
        echo "   本档可稍后重跑本脚本续上。"
        sleep 300
    elif [[ $rc -ne 0 ]]; then
        echo "⚠️ p=$p 异常退出 rc=$rc"
    else
        echo "✓ p=$p 完成"
    fi
done

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  全部完成。用下面的命令出分析表："
echo "    $PY evals/fault_injection_report.py"
echo "════════════════════════════════════════════════════════════"
