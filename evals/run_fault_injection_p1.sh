#!/bin/bash
# ════════════════════════════════════════════════════════════════════
# P1 实验：truncated 故障模式
# ════════════════════════════════════════════════════════════════════
# 用法：
#   bash evals/run_fault_injection_p1.sh          # 三档 p
#   bash evals/run_fault_injection_p1.sh 0.05     # 只跑一档
#
# ⚠️ 不要与 P0 并行跑：三个实验一起打同一个网关会撞 RPM 上限，
#    而 429 对 agentloop（每题 7 次调用）的打击是 baseline 的 7 倍 ——
#    那会制造出一个与待检验结论同方向的假信号。
#    开跑前用 `pgrep -f run_multihop_eval.py` 确认 P0 已结束。
#
# ════════════════════════════════════════════════════════════════════
# 这个实验要回答什么
# ════════════════════════════════════════════════════════════════════
# 已有结论：empty 模式下 p=0.05 档 agentloop 实测优于 baseline
# （Δ=+7.33pp，bootstrap CI 不含 0，但**下界贴着 0**：
#  重复 bootstrap 给出的下界在 +0.4 ~ +1.3 之间浮动，说明它对重采样敏感）。
#
# ⚠️ 【已降级】这个优势**在噪声底之内**。同模型、同题集、仅注入种子不同的
# 四档之间，净差实测波动是 ±9.6pp（SD=4.88pp）。所以 +7.33pp 不能写成
# "显著更好"，只能写成"高于预测值、待多轮确认"。
# bootstrap CI 只度量抽样误差，度量不到跑次间的执行随机性（两臂都是
# 随机系统，同题随机性独立、不相消）。详见 docs/figures/FIGURES.md。
#
# 当前假设（待验证）是「超补偿」——
# 故障触发了重检索，把 agent 推离原本的错误路径。
#
# 但这个解释有个未验证的前提：**故障必须可察觉**。
#   empty     返回空串       → loop 判定证据不足 → 触发重检索 ✅
#   garbage   返回"材料不足" → 同上                            ✅
#   truncated 返回前 50%     → 内容"看起来完整" → 不触发重试   ❓
#
# 预注册的预期（写在跑之前，不是看完数据再编）：
#   truncated 下 η 应当**显著高于** empty 下的 η，更接近线性传导 η≈1。
#   理由：不可察觉的故障无法被重试机制吸收，损害应当按调用次数线性累加。
#
# ⚠️ 【参考值已降级】上面用来对比的 empty 侧 η=−0.30 CI [−0.55,−0.05]
# 虽不含 0，但对应的 Δ 落在噪声带内。因此本实验的真正价值不是"复现
# 一个已成立的优势"，而是：**当两臂差异都小于噪声底时，模式间是否
# 还能分辨出系统性差异**。若能，说明噪声带估计偏保守；若不能，则
# 本实验给出的是上限而非点估计。
#
# 若实测 η 在两种模式下相同 → 超补偿与可察觉性无关 → 当前解释需要修正。
# 这是一个**能证伪自己**的设计，而不是再找一组支持已有结论的数据。
#
# ⚠️ truncated 模式**不省 token**：它必须先真的调一次 LLM 才能截断。
#    所以本实验的成本与零注入跑次相同，比 empty 模式贵（empty 在
#    命中时直接返回，省掉了那次调用）。按 p=0.05 估，agentloop 臂
#    约有 29% 的题至少中招一次，这部分在 empty 下是省掉的。
# ════════════════════════════════════════════════════════════════════
set -euo pipefail

# ── 防睡眠。必须在最外层，且走 `bash "$0"` 而非直接 exec 脚本本身：
# write_to_file 新建的脚本默认 0644，`exec caffeinate "$0"` 会报
# Permission denied 且整个实验根本没跑起来（本仓库实测踩过）。
# 用 `${CAFF_WRAPPED:-}` 的 `:-` 写法：`set -u` 下引用未定义变量会
# 致命退出，而且是静默的 —— 日志里只有两行、没有任何报错。
if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    exec caffeinate -ims bash "$0" "$@"
fi

cd "$(dirname "$0")/.." || exit 1

PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
if [ ! -x "$PY" ]; then
    echo "❌ 找不到 python: $PY"; exit 1
fi

# ── 并行守卫：撞 RPM 会制造与待检验结论同方向的假信号
if pgrep -f "run_multihop_eval.py" > /dev/null 2>&1; then
    echo "❌ 已有评测在跑，拒绝启动 —— 两个实验共用一个网关会撞 RPM，"
    echo "   而 429 对 agentloop（7 次调用/题）的打击是 baseline 的 7 倍，"
    echo "   会制造出一个与待检验结论同方向的假信号。"
    echo ""
    pgrep -fl "run_multihop_eval.py" | sed 's/^/   /'
    exit 1
fi

# ── API key：从 ~/.bash_profile 精确取，不整体 source
# （source 会引入 conda init 块，在 set -u 下静默退出）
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
    echo "❌ 没有可用 API key，终止（否则跑出 116 题全 err）"; exit 1
fi

pick_key_for() {
    local m="$1" name
    name=$("$PY" evals/probe_key.py --model "$m" 2>/dev/null) || return 1
    [ -n "$name" ] || return 1
    echo "$name"
}

# ── 网络韧性与节流（与 run_multimodel.sh 一致）
# LLM_RPM_LIMIT 是实验公正性设置，不是性能设置：见上面的并行守卫注释。
export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1

# ── 注入配置
export FAULT_MODE=truncated
# 保留比例。0.5 = 留前一半。
# 为什么不更狠（如 0.1）：截太狠会让残缺内容短到看起来就是异常，
# agent 反而能察觉 —— 那就退化成 empty 模式，失去了"不可察觉"
# 这个待检验特性。实测锚点：缺陷 5 的污染样本里 content 从 ~50 字
# 掉到 12 字（约 24%），而那批的空答率 27% —— 说明 24% 已接近
# "可察觉"的边界。取 0.5 留安全余量。
export FAULT_TRUNC_KEEP="${FAULT_TRUNC_KEEP:-0.5}"
# 种子与 P0 保持一致，让"同一批题、同一注入位置"在模式间可比。
# ⚠️ 注意：同种子**不保证**命中同一批调用 —— truncated 比 empty 多走
# 了真实 LLM 调用，后续的调用次数会漂移。所以模式间比较只能在
# **聚合层面**（η）做，不能逐题配对。
export FAULT_SEED="${FAULT_SEED:-20261019}"

MODEL="${MODEL:-gpt-5.6-terra}"       # 与 empty 模式主实验同基座，才可比
LIMIT="${LIMIT:-116}"
OUTDIR="evals/out/fault_injection"
mkdir -p "$OUTDIR"

if [ "$#" -gt 0 ]; then
    PS=("$@")
else
    PS=(0.01 0.02 0.05)
fi

echo "════════════════════════════════════════════════════════════════════"
echo "  P1  truncated 故障模式   model=$MODEL  keep=$FAULT_TRUNC_KEEP"
echo "  档位: ${PS[*]}     seed=$FAULT_SEED"
echo "  开始 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
echo ""
echo "⚠️ 本模式不省 token（必须先真调 LLM 才能截断），成本约等于零注入跑次。"
echo ""

for p in "${PS[@]}"; do
    tag="faulttrunc_p$(echo "$p" | tr -d '0.')"
    out="$OUTDIR/gaia_${tag}.json"

    # 断点续跑：已跑满就跳过。
    # ⚠️ 必须按**行数**判断而不是按文件存在判断 —— 冒烟测试留下的
    # 2 行半成品会被当成"已完成"，最终只有 2 行却以为跑完了
    # （本仓库 2026-10-20 实测踩过）。
    want=$((LIMIT * 2))
    if [ -f "$out" ]; then
        rows=$("$PY" -c "
import json,sys
try: d=json.load(open('$out'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
        if [ "${rows:-0}" -ge "$want" ]; then
            echo "⏭  $tag 已完成（${rows} 行），跳过"
            continue
        fi
        echo "↻  $tag 只有 ${rows}/${want} 行，断点续跑"
    fi

    keyname="-"
    if ! keyname="$(pick_key_for "$MODEL")"; then
        echo "⏭  $tag: $MODEL 没有 key 能打通，跳过（不写废数据）"
        continue
    fi
    export TOKENVERSE_API_KEY="${!keyname}"

    echo "────────────────────────────────────────────────────────────"
    echo "▶ $tag   p=$p  mode=truncated  keep=$FAULT_TRUNC_KEEP  key=$keyname"
    echo "  → $out"
    echo "────────────────────────────────────────────────────────────"

    # `< /dev/null` 不能省：nohup 启动时 fd 0 继承自可能已关闭的终端，
    # 失效句柄会让 Python 在**解释器初始化**阶段就 fatal
    # （Fatal Python error: init_sys_streams: [Errno 9] Bad file descriptor），
    # 评测代码一行都执行不到，而退出码 1 会被误判成"模型自身异常"。
    FAULT_P="$p" \
    "$PY" evals/run_multihop_eval.py \
        --dataset gaia --limit "$LIMIT" --levels 1,2,3 \
        --arms baseline,agentloop --repeat 1 \
        --model "$MODEL" --tag "$tag" --out "$out" \
        < /dev/null 2>&1 | tee "$OUTDIR/log_${tag}.txt"

    # 立刻核对退化率。这是 truncated 模式**独有**的体检项：
    # 若 effective_rate 明显低于 1.0，说明相当比例的"命中"因回答太短
    # 而原样放行 —— 实验在悄悄退化成 empty 模式，两种模式的对比失效。
    stats="${out%.json}.faultstats.json"
    if [ -f "$stats" ]; then
        "$PY" -c "
import json
d = json.load(open('$stats'))
t = d.get('truncation')
if not t:
    print('  ⚠️ faultstats 缺 truncation 段 —— 模式没生效？')
else:
    eff = t['effective_rate']
    flag = '✅' if eff >= 0.9 else ('⚠️' if eff >= 0.7 else '❌')
    print('  %s 有效截断率 %.1f%%  (applied=%d skipped=%s)'
          % (flag, eff*100, t['applied'], t['skipped']))
    print('     截断前后平均字符 %.0f -> %.0f'
          % (t['mean_src_chars'], t['mean_kept_chars']))
    if eff < 0.9:
        print('     ⚠️ 退化警告：部分命中因回答过短未截断，正在向 empty 模式退化。')
        print('        报告时必须披露这个比例，否则会高估容错能力。')
"
    fi
    echo ""
done

echo "════════════════════════════════════════════════════════════════════"
echo "  全部完成 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════════"
echo "下一步：python3 evals/paper_analyses.py --only eta"
echo "       对比 truncated 与 empty 两种模式的 η："
echo "         η(trunc) 显著 > η(empty)  → 超补偿依赖故障可察觉性（支持现解释）"
echo "         η 两者相同               → 超补偿与可察觉性无关（现解释需修正）"
