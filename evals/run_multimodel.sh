#!/bin/bash
# ════════════════════════════════════════════════════════════════════════
# 跨模型验证实验：loop agent 的有害性是否依赖于 base model？
# ════════════════════════════════════════════════════════════════════════
#
# 【动机】此前所有结论（含唯一那条显著的 GAIA net=-22 p=0.0038）
# 都只在 deepseek-v4-pro 一个模型上测过。这是最大的外部效度缺口。
#
# 【设计】每个模型跑同一批 GAIA 题 × baseline/agentloop 两臂，
# 其余所有变量（题目、seed、max_tokens、检索配置）完全相同，
# 唯一的自变量就是 model。
#
# 【为什么串行而不是并行跑模型】
# TokenVerse 是 **account 级** 30 RPM 限流，不是按模型限流。
# 并行跑 5 个模型只会让所有模型一起撞限流、一起退避，
# 总吞吐不变反而让每个模型的耗时分布失真（变成在测限流而非测模型）。
#
# 【断点续跑】每个模型的输出文件独立。已存在且非空的文件会跳过，
# 所以中断后重跑这个脚本会自动从断点继续。

set -u
cd "$(dirname "$0")/.." || exit 1

# ⚠️ 必须用 conda 环境里的 python（`search-agent`），不能用系统 python。
# 为什么不 `source ~/.bash_profile`：它内含 conda init 块，在 `set -u`
# 下会因引用未定义变量而让整个脚本静默退出（实测：脚本跑到
# `source` 那一行就结束，日志为空、没有任何报错）。
# 直接指定解释器路径既绕开这个坑，又让"用哪个 python"变成显式的。
PY="${PY:-/opt/anaconda3/envs/search-agent/bin/python}"
if [ ! -x "$PY" ]; then
  echo "❌ 找不到 python: $PY"; exit 1
fi

# API key 等密钥仍需从 bash_profile 取，但只取需要的几个变量，
# 不整体 source（避免上面那个 conda init 的坑）。
# 用 awk 按 `=` 切分，比 sed 正则更不容易被引号/特殊字符绊倒。
for v in TOKENVERSE_API_KEY TAVILY_API_KEY SERPER_API_KEY IQS_API_KEY; do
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
if [ -z "${TOKENVERSE_API_KEY:-}" ]; then
  echo "❌ TOKENVERSE_API_KEY 未设置"; exit 1
fi

# 全局 RPM 节流：压在 30 的网关上限之下留出余量。
# ⚠️ 不设这个值，agentloop（每题 7~9 次调用）撞 429 的概率是
# baseline（每题 1 次）的 7~9 倍 —— 会系统性地让 loop 看起来更差，
# 恰好与待检验的结论同方向，等于预先写好了结论。
export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export PYTHONUNBUFFERED=1          # 强制行缓冲，否则进度看不见

# ⚠️ 超时必须放宽：推理模型在难题上会写一万多字思维链，90s 不够。
#
# 【踩坑记录 —— 这里曾经诊断错过一次】首轮跑出两条 `⬛空`，耗时
# 卡在 89.6s / 89.8s，正好顶在 `LLM_TIMEOUT_SEC` 默认的 90s 上，
# 于是（错误地）判断成"节流排队吃掉了生成时间"。把超时抬到 300s
# 后重测，空答案**照旧出现**，只是耗时变成 103s —— 说明超时根本
# 不是病因，只是把症状推后了。真正的原因见 `llm_client._call_openai`
# 里的注释（思维链与正文共享 max_tokens 预算），已在那里修复。
#
# 教训：「失败耗时 ≈ 超时阈值」是个很有误导性的巧合，它既可能说明
# "被超时砍断"，也可能说明"这类难题恰好就要跑这么久"。要区分开只能
# 看 `finish_reason`：`length` 是预算吃光，超时则是客户端抛异常。
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"

OUT_DIR="evals/out/multimodel"
LOG_DIR="evals/out/multimodel/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LIMIT="${LIMIT:-116}"       # GAIA text-only 全集
REPEAT="${REPEAT:-2}"       # 轮数（算轮间方差 / MDE）
LEVELS="${LEVELS:-1,2,3}"
ARMS="baseline,agentloop"

# ════════════════════════════════════════════════════════════════════════
# 模型清单：**实测探测过**的可用名，不是文档里抄来的
# ════════════════════════════════════════════════════════════════════════
# 用户最初指定了 10 个模型，实际探测（`evals/probe_models.py`）后
# 只有 5 个能用。两类失败，处理方式不同：
#
# 【403 闭源模型】claude-opus-5 / claude-opus-4.8 / claude-sonnet-5 /
#   gpt-5.5 / gpt-5.6-terra
#   → 报错原文：「体验版 API Key 不支持调用闭源模型」。
#     这是**权限**问题而非名字问题，换 key 才能解锁，代码改不动。
#
# 【404 名字不对】qwen3.8 本身不存在（只有 qwen3.8-max）。
#   → ⚠️ 命名毫无规律可循，必须逐个试：
#       qwen3.8-max        ✅   而 qwen-3.8-max / qwen3.8max  ❌
#       glm-5.3            ✅   而 glm5.3                      ❌
#       deepseek-v4.1-flash ✅  而 deepseek-v4-1-flash（点换成横线）❌
#     点号/横线/有无前缀全都不能想当然改写。这一条让本脚本的
#     第一版把 flash 写成 `deepseek-v4-1-flash` 而静默 404 了一次。
MODELS=(
  "deepseek-v4-pro"       # 历史基准，必须复现 net=-22 p=0.0038
  "kimi-k3"
  "qwen3.8-max"
  "glm-5.3"
  "deepseek-v4.1-flash"
)

echo "════════════════════════════════════════════════════════════════"
echo " 跨模型验证实验"
echo "   模型数  : ${#MODELS[@]}"
echo "   题数    : $LIMIT (GAIA levels=$LEVELS)"
echo "   臂      : $ARMS"
echo "   重复轮  : $REPEAT"
echo "   RPM节流 : $LLM_RPM_LIMIT"
echo "   开始    : $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════"

for m in "${MODELS[@]}"; do
  safe="${m//\//_}"
  out="$OUT_DIR/gaia_${safe}_x${REPEAT}.json"
  log="$LOG_DIR/${safe}_x${REPEAT}.log"

  if [ -s "$out" ]; then
    echo "[skip] $m -> $out 已存在"
    continue
  fi

  echo ""
  echo "──────────────────────────────────────────────────────────────"
  echo "[run ] $m  ($(date '+%F %T'))"
  echo "──────────────────────────────────────────────────────────────"

  "$PY" evals/run_multihop_eval.py \
      --dataset gaia \
      --limit "$LIMIT" \
      --levels "$LEVELS" \
      --arms "$ARMS" \
      --repeat "$REPEAT" \
      --model "$m" \
      --tag "$m" \
      --out "$out" \
      > "$log" 2>&1

  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[warn] $m 退出码 $rc（熔断或异常），日志: $log"
    echo "       继续下一个模型 —— 单个模型失败不该中断整轮对比。"
  else
    echo "[done] $m -> $out  ($(date '+%F %T'))"
  fi
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " 全部完成 $(date '+%F %T')，生成汇总报告"
echo "════════════════════════════════════════════════════════════════"
"$PY" evals/cross_model_report.py "$OUT_DIR"
