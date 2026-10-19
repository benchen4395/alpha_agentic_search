#!/bin/bash
# ════════════════════════════════════════════════════════════════════════
# 无人值守收尾：等所有实验跑完 → 自动出全部报表 → 落盘到一个文件
# ════════════════════════════════════════════════════════════════════════
#
# 【为什么需要这个脚本】
# 实验要跑到凌晨之后，而结论必须在早上就能直接看。如果等人回来再手动
# 跑报表，那么"实验跑完"和"看到结果"之间会空掉几个小时。本脚本把
# 「轮询等待 → 出表 → 落盘」串成一条无人值守的链。
#
# 【判完成的依据：成功行数，不是文件存在也不是进程存活】
#   * 文件存在 ≠ 完成：产出是**增量写**的，第 1 题写完就有文件了。
#   * 进程消失 ≠ 完成：可能是崩溃退出。崩溃后应继续等（守护脚本会重
#     试），而不是拿半份数据出表。
# 所以统一按「成功行数 ≥ 目标」判定，与各跑测脚本的 resume 口径一致。
#
# 【为什么要有超时上限】
# 没有上限的 `while true` 在实验卡死时会永远挂着，而且不留下任何线索。
# 到点就强制出表并**显著标注数据不完整** —— 一份标清口径的部分结果，
# 比一个永远不返回的脚本有用。
# ════════════════════════════════════════════════════════════════════════
set -o pipefail

cd "$(dirname "$0")/.." || exit 1

# 同样要挡睡眠：本脚本的存活时间覆盖整个实验窗口。
if [[ -z "$CAFF_WRAPPED" ]]; then
    export CAFF_WRAPPED=1
    echo "[caffeinate] 挂防睡眠守护并重入脚本"
    exec caffeinate -ims bash "$0" "$@"
fi

PY=/opt/anaconda3/envs/search-agent/bin/python
REPORT="evals/out/FINAL_RESULTS.txt"

# 到点强制出表（秒）。默认 7 小时：覆盖预估的约 5 小时，留两小时余量。
DEADLINE=${DEADLINE_SEC:-25200}
START=$(date +%s)

# 待等任务： 标签|产出文件|目标成功行数
TASKS=(
    "注入 p=0.01|evals/out/fault_injection/gaia_fault_p001.json|232"
    "注入 p=0.02|evals/out/fault_injection/gaia_fault_p002.json|232"
    "注入 p=0.05|evals/out/fault_injection/gaia_fault_p005.json|232"
    "qwen3.8-flash|evals/out/multimodel/gaia_qwen3-8-flash_x2.json|464"
)

nok_of() {
    $PY - "$1" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print(sum(1 for r in d if not r.get("err")))
except Exception:
    print(0)
EOF
}

echo "════════════════════════════════════════════════════════════"
echo "  无人值守收尾守护   启动 $(date '+%m-%d %H:%M:%S')"
echo "  强制出表上限 $((DEADLINE / 3600)) 小时"
echo "════════════════════════════════════════════════════════════"

while true; do
    alldone=1
    line=""
    for t in "${TASKS[@]}"; do
        IFS='|' read -r lab f tgt <<< "$t"
        n=$([[ -f "$f" ]] && nok_of "$f" || echo 0)
        [[ "$n" -ge "$tgt" ]] || alldone=0
        line+="$lab $n/$tgt  "
    done

    el=$(( $(date +%s) - START ))
    echo "[$(date '+%H:%M:%S')] (+$((el / 60))min) $line"

    [[ "$alldone" -eq 1 ]] && { echo ""; echo "✅ 全部任务达标"; break; }

    if [[ "$el" -ge "$DEADLINE" ]]; then
        echo ""
        echo "⏰ 到达 $((DEADLINE / 3600))h 上限，强制出表（数据可能不完整）"
        break
    fi
    sleep 300
done

# ── 出表 ────────────────────────────────────────────────────────────
{
    echo "════════════════════════════════════════════════════════════════"
    echo "  全部实验结果汇总      生成时间 $(date '+%Y-%m-%d %H:%M:%S')"
    echo "════════════════════════════════════════════════════════════════"
    echo ""
    echo "【各任务完成度】完成判据 = 成功行数（err 行会被 resume 丢弃重跑）"
    for t in "${TASKS[@]}"; do
        IFS='|' read -r lab f tgt <<< "$t"
        n=$([[ -f "$f" ]] && nok_of "$f" || echo 0)
        if [[ "$n" -ge "$tgt" ]]; then
            printf '  %-16s %4d/%-4d ✅ 完整\n' "$lab" "$n" "$tgt"
        else
            printf '  %-16s %4d/%-4d ⚠️ 不完整，下方数字按此口径解读\n' \
                "$lab" "$n" "$tgt"
        fi
    done
    echo ""
    echo ""
    echo "################################################################"
    echo "#  一、主表：11 个基座模型上 agentloop vs baseline"
    echo "################################################################"
    echo ""
    $PY evals/final_report.py 2>&1
    echo ""
    echo ""
    echo "################################################################"
    echo "#  二、故障注入实验：调用次数不对称 → 方向性偏差"
    echo "################################################################"
    echo ""
    $PY evals/fault_injection_report.py 2>&1
} > "$REPORT" 2>&1

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  报表已落盘：$REPORT"
echo "════════════════════════════════════════════════════════════"
tail -40 "$REPORT"
