#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# P1 truncated 跑批监控（只读，不干预运行中的进程）
# ════════════════════════════════════════════════════════════════════
# 与 watch_noise_floor.sh 的差别：
#   1. 目标 232 行（单档 116 题 × 2 臂 × 1 轮），不是 1160
#   2. 没有 rep 概念，所以不跟踪轮次切换
#   3. 额外盯「退化率」—— truncated 独有的失效模式：若截断后内容
#      仍够作答，故障等于没注入，实验会悄悄退化成零注入。这个风险
#      比额度耗尽更隐蔽，因为它不报错、照常产出数据。
#
# 沿用的教训（来自 2026-10-21 噪声底那次）：
#   * 402 额度耗尽必须即时告警 —— 它不自愈，等多久都没用，
#     上次因为只打「零产出」而空转了近 3 小时。
#   * 402 判定必须用「相对启动基线的增量」，不能看绝对值，
#     否则 resume 时残留的旧 402 会让监控一启动就自杀。
#   * 速率只能用相邻两次采样算，不能用全程平均 —— 开头的故障
#     空转期会把分母撑大，上次因此把 9 小时估成了 38 小时。
#
# 用法：bash evals/watch_p1.sh &
# 日志：evals/out/fault_injection/watch_p1.log
# 停止：pkill -f watch_p1
# ════════════════════════════════════════════════════════════════════
set -u

PY=/opt/anaconda3/envs/search-agent/bin/python
JSON=evals/out/fault_injection/gaia_faulttrunc_p5.json
LOG=evals/out/fault_injection/watch_p1.log
TARGET=232
INTERVAL=600

mkdir -p "$(dirname "$LOG")"
echo "════════ P1 监控启动 $(date '+%F %T') ════════" >> "$LOG"
echo "目标 $TARGET 行（p=0.05 单档），采样间隔 ${INTERVAL}s" >> "$LOG"

prev_ok=""; prev_t=""; base402=""

while true; do
    if ! pgrep -f "run_multihop_eval.py" > /dev/null 2>&1; then
        echo "[$(date '+%F %T')] run_multihop_eval.py 已退出，监控结束" >> "$LOG"
        [ -f "$JSON" ] && "$PY" - <<'PYEOF' >> "$LOG" 2>&1
import json, glob, os
p = 'evals/out/fault_injection/gaia_faulttrunc_p5.json'
d = json.load(open(p))
ok = [r for r in d if not r.get('err')]
er = [r for r in d if r.get('err')]
print(f"  最终: 总行{len(d)} 有效{len(ok)} 故障{len(er)}")
# 退化率：truncated 独有的体检项，脚本跑完会写 faultstats
st = p.replace('.json', '.faultstats.json')
if os.path.exists(st):
    s = json.load(open(st))
    print(f"  故障统计: {s}")
else:
    print("  ⚠️ 未找到 faultstats，无法核对退化率")
PYEOF
        break
    fi

    if [ ! -f "$JSON" ]; then
        echo "[$(date '+%F %T')] 结果文件还没出现" >> "$LOG"
        sleep "$INTERVAL"; continue
    fi

    read -r ok er <<< "$("$PY" - <<'PYEOF' 2>/dev/null
import json
try:
    d = json.load(open('evals/out/fault_injection/gaia_faulttrunc_p5.json'))
except Exception:
    print("ERR ERR"); raise SystemExit
print(sum(1 for r in d if not r.get('err')), sum(1 for r in d if r.get('err')))
PYEOF
)"
    [ "$ok" = "ERR" ] && { sleep "$INTERVAL"; continue; }

    now=$(date +%s)
    line="[$(date '+%F %T')] 有效${ok} 故障${er} 进度$(awk "BEGIN{printf \"%.1f\", $ok/$TARGET*100}")%"

    if [ -n "$prev_ok" ] && [ "$now" -gt "$prev_t" ]; then
        dmin=$(awk "BEGIN{printf \"%.2f\", ($now-$prev_t)/60}")
        dok=$((ok - prev_ok))
        line="$line +${dok}行 $(awk "BEGIN{printf \"%.2f\", $dok/$dmin}")行/分"
        if [ "$dok" -gt 0 ]; then
            line="$line ETA$(awk "BEGIN{printf \"%.1f\", ($TARGET-$ok)/($dok/$dmin)/60}")h"
        else
            line="$line ⚠️本窗零产出"
        fi
    fi
    echo "$line" >> "$LOG"

    # 402 即时告警（增量判定，理由见文件头）
    cur402="$("$PY" - <<'PYEOF' 2>/dev/null
import json
try:
    d = json.load(open('evals/out/fault_injection/gaia_faulttrunc_p5.json'))
except Exception:
    print(-1); raise SystemExit
print(sum(1 for r in d if r.get('err') and '402' in str(r.get('err'))))
PYEOF
)"
    if [ "${cur402:--1}" -ge 0 ]; then
        if [ -z "$base402" ]; then
            base402="$cur402"
            echo "    （402 基线=${base402}，仅新增 ≥5 才告警）" >> "$LOG"
        elif [ "$((cur402 - base402))" -ge 5 ]; then
            echo "[$(date '+%F %T')] 🛑 新增 $((cur402 - base402)) 个 402（额度耗尽），不自愈，退出" >> "$LOG"
            break
        fi
    fi

    prev_ok="$ok"; prev_t="$now"
    sleep "$INTERVAL"
done
