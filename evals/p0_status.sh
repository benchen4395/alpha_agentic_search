#!/bin/bash
# P0 实验进度监控
# 用法：bash evals/p0_status.sh
cd "$(dirname "$0")/.." || exit 1

stage_log="evals/out/fault_injection/p0_stage_run.log"
models_log="evals/out/fault_injection/p0_models_run.log"

show() {
    local name="$1" log="$2"
    echo "════════════════════════════════════════════════════════════"
    echo "  $name"
    echo "════════════════════════════════════════════════════════════"
    if [ ! -f "$log" ]; then
        echo "  （日志不存在，可能未启动）"
        return
    fi
    if ! pgrep -f "run_multihop_eval.py" > /dev/null 2>&1; then
        echo "  ⚠️ 没有运行中的评测进程"
    fi
    # 各档进度
    echo "  已完成题数（每档）："
    grep -E "^\[[0-9]+/[0-9]+\]" "$log" | sed -E 's/^\[([0-9]+)\/([0-9]+)\].*/  \1\/\2/' | tail -1
    echo ""
    echo "  当前档位与最近进度："
    grep -E "^▶|^✓|^⚠️|^⏭" "$log" | tail -6 | sed 's/^/    /'
    echo ""
    # grep -c 在 0 匹配时退出码为 1，直接 `|| echo 0` 会多打一个 0。
    local n429 nconn ntb
    n429=$(grep -c '429' "$log" 2>/dev/null); n429=${n429:-0}
    nconn=$(grep -c 'APIConnectionError' "$log" 2>/dev/null); nconn=${nconn:-0}
    ntb=$(grep -c 'Traceback' "$log" 2>/dev/null); ntb=${ntb:-0}
    if [ "$n429" -gt 0 ] || [ "$nconn" -gt 0 ] || [ "$ntb" -gt 0 ]; then
        printf "    ⚠️ 429=%s  连接=%s  Traceback=%s\n" "$n429" "$nconn" "$ntb"
    else
        echo "    ✅ 0 / 0 / 0（干净）"
    fi
    echo ""
}

show "P0-1  stage-matched 剂量对照（FAULT_STAGES=summary）" "$stage_log"
show "P0-2  注入多模型化（p=0.05）" "$models_log"

echo "════════════════════════════════════════════════════════════"
echo "  已产出文件"
echo "════════════════════════════════════════════════════════════"
ls -lh evals/out/fault_injection/*faultstage* evals/out/fault_injection/*_p005_* 2>/dev/null | \
    awk '{printf "  %s  %s\n", $5, $9}'
echo ""
echo "  运行中进程："
pgrep -fl "run_multihop_eval.py" | sed 's/^/    /' || echo "    （无）"
