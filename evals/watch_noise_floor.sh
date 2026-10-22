#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# 噪声底跑批监控（只读，不干预任何运行中的进程）
# ════════════════════════════════════════════════════════════════════
# 为什么需要它：
#   1. 之前用「全程平均」估时得出 38 小时，实际瞬时速率是 2.0 行/分
#      （约 9 小时）。差 4 倍的原因是开头 18 个连接错误期间进程在
#      重试空转，那段时间被算进了分母。→ 只能用相邻两次采样算速率。
#   2. 噪声底是同一批 116 题跑 5 轮。rep=1 是冷启动（全部真实联网），
#      rep 2-5 应大量命中缓存。需要实测这个加速比，才能给出可信 ETA。
#   3. 连接错误若再次成片出现，要能在日志里看到时间窗，而不是事后
#      只看到一个累计数字。
#
# 用法：bash evals/watch_noise_floor.sh &
# 日志：evals/out/noise_floor/watch.log
# 停止：pkill -f watch_noise_floor
# ════════════════════════════════════════════════════════════════════
set -u

PY=/opt/anaconda3/envs/search-agent/bin/python
JSON=evals/out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json
LOG=evals/out/noise_floor/watch.log
TARGET=1160
INTERVAL=600   # 10 分钟。再短会被单题耗时（约 30s-2min）的抖动主导。

mkdir -p "$(dirname "$LOG")"

echo "════════ 监控启动 $(date '+%F %T') ════════" >> "$LOG"
echo "目标 $TARGET 行，采样间隔 ${INTERVAL}s" >> "$LOG"

prev_ok=""
prev_t=""
prev_rep=""

while true; do
    # 进程没了就收尾退出。不用 pgrep 匹配 run_noise_floor.sh（它只是
    # 外层 wrapper），要匹配真正干活的 run_multihop_eval.py。
    if ! pgrep -f "run_multihop_eval.py" > /dev/null 2>&1; then
        echo "[$(date '+%F %T')] run_multihop_eval.py 已退出，监控结束" >> "$LOG"
        if [ -f "$JSON" ]; then
            "$PY" - <<'PYEOF' >> "$LOG" 2>&1
import json
d = json.load(open('evals/out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json'))
ok = [r for r in d if not r.get('err')]
er = [r for r in d if r.get('err')]
reps = {}
for r in ok:
    reps[r.get('rep')] = reps.get(r.get('rep'), 0) + 1
print(f"  最终: 总行{len(d)} 有效{len(ok)} 故障{len(er)}")
print(f"  各轮: {dict(sorted(reps.items(), key=lambda kv: (kv[0] is None, kv[0])))}")
full = [k for k, v in reps.items() if v >= 232 * 0.9]
print(f"  跑满9成的轮次: {sorted(full, key=lambda x: (x is None, x))}（≥3 轮才够顶替临时噪声底）")
PYEOF
        fi
        break
    fi

    if [ ! -f "$JSON" ]; then
        echo "[$(date '+%F %T')] 结果文件还没出现" >> "$LOG"
        sleep "$INTERVAL"
        continue
    fi

    # 单次读取拿齐所有字段，避免多次 json.load 之间文件被重写导致读数错位。
    read -r ok er maxrep repcnt <<< "$("$PY" - <<'PYEOF' 2>/dev/null
import json
try:
    d = json.load(open('evals/out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json'))
except Exception:
    # 增量写入时可能读到半截 JSON，这次采样跳过即可。
    print("ERR ERR ERR ERR"); raise SystemExit
ok = [r for r in d if not r.get('err')]
er = [r for r in d if r.get('err')]
reps = [r.get('rep') for r in ok if r.get('rep') is not None]
mx = max(reps) if reps else 0
cnt = sum(1 for r in reps if r == mx)
print(len(ok), len(er), mx, cnt)
PYEOF
)"

    if [ "$ok" = "ERR" ]; then
        echo "[$(date '+%F %T')] JSON 读取失败（可能正在写入），跳过本次" >> "$LOG"
        sleep "$INTERVAL"
        continue
    fi

    now=$(date +%s)
    line="[$(date '+%F %T')] 有效${ok} 故障${er} 进度$(awk "BEGIN{printf \"%.1f\", $ok/$TARGET*100}")% rep${maxrep}(本轮${repcnt}/232)"

    if [ -n "$prev_ok" ] && [ "$now" -gt "$prev_t" ]; then
        dmin=$(awk "BEGIN{printf \"%.2f\", ($now-$prev_t)/60}")
        dok=$((ok - prev_ok))
        der=$((er - ${prev_er:-$er}))
        line="$line +${dok}行"

        # ════════════════════════════════════════════════════════════
        # 速率只在「干净窗口」里算（2026-10-22 补）
        # ════════════════════════════════════════════════════════════
        # 本文件开头记的教训是"不能用全程平均，要用相邻采样"。
        # 但 P1 跑批证明相邻采样**也会**被污染：那次窗口横跨了连接
        # 错误期，实际间隔 132 分钟（设定 10 分钟），进程大半时间在
        # 重试空转，于是 9行/132分 = 0.07 行/分，报出 ETA48.3h，
        # 实际只剩 1.5h。
        #
        # 真正的判据不是"用哪种平均"，而是这个窗口干不干净：
        # 窗口内有新故障、或间隔明显超时，速率就不代表正常吞吐。
        dirty=0
        [ "$der" -gt 0 ] && dirty=1
        if awk "BEGIN{exit !($dmin > $INTERVAL/60*1.5)}"; then dirty=1; fi

        if [ "$dirty" -eq 1 ]; then
            line="$line ⚠️故障窗(间隔${dmin}分"
            [ "$der" -gt 0 ] && line="$line 新增故障${der}"
            line="$line) 速率不可信，跳过ETA"
        elif [ "$dok" -gt 0 ]; then
            rate=$(awk "BEGIN{printf \"%.2f\", $dok/$dmin}")
            eta=$(awk "BEGIN{printf \"%.1f\", ($TARGET-$ok)/($dok/$dmin)/60}")
            line="$line ${rate}行/分 ETA${eta}h"
        else
            # 干净窗口却零产出：单题最慢约 2 分钟，这才是真卡住了。
            line="$line 0.00行/分 ⚠️本窗零产出（无故障，疑似卡死）"
        fi
    fi

    # rep 切换是关键时刻：之后的速率才代表「缓存命中后」的真实水平。
    if [ -n "$prev_rep" ] && [ "$maxrep" != "$prev_rep" ]; then
        line="$line  ★rep ${prev_rep}→${maxrep} 切换（此后速率含缓存加速）"
    fi

    # 故障数增长要立刻可见，否则只能事后看到累计值。
    if [ -n "${prev_er:-}" ] && [ "$er" -gt "$prev_er" ]; then
        line="$line  ⚠️故障+$((er - prev_er))"
    fi

    echo "$line" >> "$LOG"

    # ════════════════════════════════════════════════════════════
    # 402 额度耗尽要立刻喊停，不能当成普通故障等熔断。
    # ════════════════════════════════════════════════════════════
    # 2026-10-21 的教训：rep3 一开跑就连续 40 次 402（积分超上限），
    # 熔断器确实正确放弃了剩余 2 轮，但监控只会打「本窗零产出」，
    # 于是 03:45 到 06:35 空转了近 3 小时才被我看到。
    # 根因：当时把所有故障一视同仁。但两类错误的性质完全相反 ——
    #   Connection error → 瞬时抖动，会自愈，该等
    #   402 额度耗尽     → 硬性上限，绝不自愈，等多久都没用
    # 所以 402 必须单独识别并立即结束监控，省下来的时间才是有用的。
    #
    # ⚠️ 必须用「相对基线的增量」判断，不能看绝对值：
    #    续跑时上一次的 40 个旧 402 仍躺在文件里（resume 会丢弃重跑，
    #    但重写发生在跑到那一题的时候）。按绝对值判断会让监控一启动
    #    就自杀 —— 实测尾部 50 行里正好有 40 个旧 402。
    cur402="$("$PY" - <<'PYEOF' 2>/dev/null
import json
try:
    d = json.load(open('evals/out/noise_floor/gaia_noisefloor_gpt-5-6-terra_x5.json'))
except Exception:
    print(-1); raise SystemExit
print(sum(1 for r in d if r.get('err') and '402' in str(r.get('err'))))
PYEOF
)"
    if [ "${cur402:--1}" -ge 0 ]; then
        if [ -z "${base402:-}" ]; then
            # 首次采样把已有的 402 记为基线，之后只关心它涨不涨。
            base402="$cur402"
            echo "    （402 基线=${base402}，仅新增 ≥5 才告警）" >> "$LOG"
        elif [ "$((cur402 - base402))" -ge 5 ]; then
            echo "[$(date '+%F %T')] 🛑 新增 $((cur402 - base402)) 个 402（额度耗尽），不会自愈，监控退出" >> "$LOG"
            echo "    → 换 key 或等额度重置后，重新执行 bash evals/run_noise_floor.sh（会 resume）" >> "$LOG"
            break
        fi
    fi

    prev_ok="$ok"; prev_t="$now"; prev_rep="$maxrep"; prev_er="$er"
    sleep "$INTERVAL"
done
