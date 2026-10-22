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
# 日志：evals/out/harness_variant/watch_harness.log
# 停止：pkill -f watch_p1
# ════════════════════════════════════════════════════════════════════
set -u

PY=/opt/anaconda3/envs/search-agent/bin/python
JSON=evals/out/harness_variant/gaia_harness_H1_gpt-5-6-terra.json
LOG=evals/out/harness_variant/watch_harness.log
TARGET=232
INTERVAL=600

mkdir -p "$(dirname "$LOG")"
echo "════════ 控制流变体监控启动 $(date '+%F %T') ════════" >> "$LOG"
echo "目标 $TARGET 行（H1: max_hops=1，零注入），采样间隔 ${INTERVAL}s" >> "$LOG"

prev_ok=""; prev_t=""; prev_er=""; base402=""

while true; do
    if ! pgrep -f "run_multihop_eval.py" > /dev/null 2>&1; then
        echo "[$(date '+%F %T')] run_multihop_eval.py 已退出，监控结束" >> "$LOG"
        [ -f "$JSON" ] && "$PY" - <<'PYEOF' >> "$LOG" 2>&1
import json, glob, os
p = 'evals/out/harness_variant/gaia_harness_H1_gpt-5-6-terra.json'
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
    d = json.load(open('evals/out/harness_variant/gaia_harness_H1_gpt-5-6-terra.json'))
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
        der=$((er - ${prev_er:-$er}))
        line="$line +${dok}行"

        # ════════════════════════════════════════════════════════════
        # 速率只在「干净窗口」里算 —— 这是第二次踩同一个坑了
        # ════════════════════════════════════════════════════════════
        # 第一次（噪声底）：用全程平均估时，38h vs 实际 9h，差 4 倍。
        #   当时的结论是"改用相邻两次采样"。
        # 第二次（P1, 2026-10-22 00:22）：相邻采样报 ETA48.3h，实际 1.5h。
        #   相邻采样**也会**被污染 —— 如果这个窗口本身横跨了故障期。
        #   那次窗口实际跨了 132 分钟（设定 10 分钟），其中大半时间
        #   进程在重试连接错误、空转不产出，于是 9行/132分 = 0.07 行/分。
        #
        # 所以真正的判据不是"用哪种平均"，而是：
        #   **这个窗口里有没有发生故障 / 间隔是不是明显超时**。
        # 两者任一成立，这个窗口的速率就不代表正常吞吐，不该拿去推 ETA。
        dirty=0
        [ "$der" -gt 0 ] && dirty=1          # 窗口内有新故障 → 含空转
        # 采样间隔显著超过设定值，说明上一轮循环自身被拖住了
        # （读 JSON 时文件正被高频重写，或 python 启动被系统拖慢）
        if awk "BEGIN{exit !($dmin > $INTERVAL/60*1.5)}"; then dirty=1; fi

        if [ "$dirty" -eq 1 ]; then
            line="$line ⚠️故障窗(间隔${dmin}分"
            [ "$der" -gt 0 ] && line="$line 新增故障${der}"
            line="$line) 速率不可信，跳过ETA"
        elif [ "$dok" -gt 0 ]; then
            line="$line $(awk "BEGIN{printf \"%.2f\", $dok/$dmin}")行/分"
            line="$line ETA$(awk "BEGIN{printf \"%.1f\", ($TARGET-$ok)/($dok/$dmin)/60}")h"
        else
            # 干净窗口却零产出：这才是真的卡住了，值得警惕
            line="$line 0.00行/分 ⚠️本窗零产出（无故障，疑似卡死）"
        fi
    fi
    echo "$line" >> "$LOG"

    # 402 即时告警（增量判定，理由见文件头）
    cur402="$("$PY" - <<'PYEOF' 2>/dev/null
import json
try:
    d = json.load(open('evals/out/harness_variant/gaia_harness_H1_gpt-5-6-terra.json'))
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

    prev_ok="$ok"; prev_t="$now"; prev_er="$er"
    sleep "$INTERVAL"
done
