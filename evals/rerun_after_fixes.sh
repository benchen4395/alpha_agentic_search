#!/bin/bash
# 修复 ⑨⑩⑪⑫⑬ 之后的 99 题三臂重跑。
#
# ⚠️ 为什么必须重跑，而不是复用 v5 的结果
# ═══════════════════════════════════════════════════════════════
# v5 那轮（PID 74059，启动于 00:49）跑的是**深读坏掉**的代码：
#   ⑫ focus_windows 按词频打分 → 决定性稀有词被泛词挤出 top_k
#   ⑬ L4 取"开头 2500 字"而非"相关的 2500 字"
# 而 visit 占了 56% 的跳数。也就是说 v5 是在"多跳的核心动作
# 被结构性禁用"的条件下测出来的，它无法反映 loop 的真实价值。
#
# v5 另有三个已知污点，重跑同时一并消除：
#   ① 代码早于全部 5 项修复
#   ② Q43/44 遭遇网络故障（35 条网络异常里 29 条在 Q44 一题）
#   ③ cov_final / visits 两个观测字段是中途才加的，前半段没有
#
# 关键要求：**必须等 74059 退出再启动**。两个进程同时跑会争抢
# 同一份 diskcache 与同一个 LLM 端点，把延迟指标彻底污染 ——
# 而延迟正是本轮要对比的核心指标之一。
#
# ⚠️ 这个脚本**故意不用 `set -u`**。
# 试过两次，都被第三方初始化脚本打回：
#   `source ~/.bash_profile` → chruby.sh 引用未定义的 $PREFIX
#   `conda activate`         → 引用未定义的 $PROMPT_COMMAND
# 两次都是**静默 exit 1**，连第一行 echo 都不打印，极难察觉。
# `set -u` 保护的是我自己写的变量，而这里的变量全在上面几行显式赋值,
# 收益近乎为零；代价却是与整个 shell 生态的初始化脚本对赌。不值得。
set -o pipefail

OLD_PID=74059
OUT=evals/out/three_arm_v6_99.json
LOG=evals/out/ev6.log

source ~/.bash_profile 2>/dev/null || true
# shellcheck disable=SC1091
conda activate search-agent 2>/dev/null || true

# 等旧进程退出（不设上限：它剩余约 4h，宁可等也不要并跑）
while ps -p "$OLD_PID" > /dev/null 2>&1; do
    echo "[$(date +%H:%M:%S)] 等待 PID $OLD_PID 退出..."
    sleep 120
done
echo "[$(date +%H:%M:%S)] 旧进程已退出，开始重跑"

# caffeinate 挡住系统睡眠：整轮约 18h，睡眠会让网络请求批量超时，
# 那些超时会被误读成"检索能力下降"。
caffeinate -i python -u evals/run_multihop_eval.py \
    --dataset gaia \
    --arms baseline,suggest3,agentloop \
    --limit 99 --levels 1,2 \
    --out "$OUT" > "$LOG" 2>&1

echo "[$(date +%H:%M:%S)] 重跑结束 → $OUT"
