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

# ════════════════════════════════════════════════════════════════════════
# API key 选择：**必须用 CLAUDE_BC_API_KEY**
# ════════════════════════════════════════════════════════════════════════
# 旧的 `TOKENVERSE_API_KEY` 是「体验版」，对闭源模型一律 403
# （claude-opus-5 / claude-sonnet-5 / claude-opus-4.8 / gpt-5.6-terra /
# gpt-5.5）。实测用户新申请的 `CLAUDE_BC_API_KEY` 把这 10 个模型**全覆盖**
# 了，包括原本就能用的开源模型 —— 所以整轮统一用它，不需要按模型换 key。
#
# ⚠️ 不要「闭源用新 key、开源用旧 key」地混用：TokenVerse 按 **account**
# 计 RPM，两个 key 属于两个 account 就意味着两个独立的配额桶。混用会让
# 不同模型实际处在不同的限流状态下，而限流强度会直接影响失败率 ——
# 那等于在"跨模型对比"里混进了一个与模型无关的混淆变量。
if [ -n "${CLAUDE_BC_API_KEY:-}" ]; then
  export TOKENVERSE_API_KEY="$CLAUDE_BC_API_KEY"
fi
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
# 用户指定的 10 个模型现已全部可用 —— 关键是换用 `CLAUDE_BC_API_KEY`
# （见上面的 key 选择一节）。旧的体验版 key 会让 5 个闭源模型全部 403。
#
# ⚠️ 命名毫无规律，必须逐个试，不能想当然改写：
#     qwen3.8-max         ✅   qwen-3.8-max / qwen3.8max  ❌
#     glm-5.3             ✅   glm5.3                      ❌
#     deepseek-v4.1-flash ✅   deepseek-v4-1-flash（点→横线）❌
#     claude-opus-5       ✅   claude-5（少了 opus）        ❌ 404
#   点号/横线/有无中缀全都不同。第一版脚本就是把这些名字拍脑袋写出来的，
#   结果静默 404 了一批模型。
MODELS=(
  "deepseek-v4-pro"       # 历史基准：必须复现 net=-22 / p=0.0038
  "qwen3.8-max"
  "deepseek-v4.1-flash"
  "glm-5.3"
  "kimi-k3"
  "claude-opus-5"
  "gpt-5.6-terra"
  "claude-sonnet-5"
  "gpt-5.5"
  "claude-opus-4.8"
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
    # ⚠️ 「文件非空」不等于「跑完了」。曾经因为只看这一条，把一份
    # 只有 25/464 行的中断产物当成了完成品直接 skip —— 那 25 行里还有
    # 12 行是网络错误，如果没发现，汇总表会拿它当该模型的正式成绩。
    # 判据改成"行数是否达到 题目数 × 臂数 × 轮数"。
    rows=$("$PY" -c "
import json,sys
try: d=json.load(open('$out'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
    want=$(( LIMIT * 2 * REPEAT ))
    if [ "${rows:-0}" -ge "$want" ]; then
      echo "[skip] $m -> $out 已完成（${rows} 行）"
      continue
    fi
    echo "[redo] $m -> $out 只有 ${rows}/${want} 行（上次中断），重跑"
  fi

  # ════════════════════════════════════════════════════════════════════
  # 单模型执行：**区分「模型问题」和「网络问题」**
  # ════════════════════════════════════════════════════════════════════
  # 【踩坑记录 —— 一次断网烧掉 8 个模型】
  # 上一版把所有非零退出码都当成"这个模型不行，换下一个"。结果夜里断网，
  # 每个模型从第 1 题就 APIConnectionError，连续 12 次触发熔断退出，
  # 编排器就"继续下一个" —— 10 个模型里 8 个在 30 分钟内被依次烧光，
  # 每个只留下 6 题 × 全故障的垃圾产出。
  #
  # 要命的是这种失败**长得像真结果**：产出文件非空、报表照常生成、
  # 准确率 0/6，看上去像"这些模型都很差"。
  #
  # 修法的关键是 `run_multihop_eval.py` 的退出码本来就分了层：
  #     2  = 基建故障（熔断：连续 12 次调用失败）→ 网络/鉴权问题，会自愈
  #     其他非零 = 真异常 → 这个模型确实有问题
  # 所以退出码 2 必须**原地等网络恢复后重试同一个模型**，而不是往下走。
  attempt=0
  while : ; do
    attempt=$(( attempt + 1 ))
    echo ""
    echo "──────────────────────────────────────────────────────────────"
    echo "[run ] $m  第 ${attempt} 次尝试  ($(date '+%F %T'))"
    echo "──────────────────────────────────────────────────────────────"

    # ⚠️ 必须 `if ! cmd; then` 而不是 `cmd; rc=$?; if [ $rc -ne 0 ]`。
    # 上一版写成 `echo "退出码 $rc（熔断）"`，在 `set -u` 下直接炸：
    #     line 148: rc（: unbound variable
    # 原因不是 `$rc` 没赋值，而是后面紧跟全角括号「（」—— bash 解析变量名
    # 时会把这段多字节 UTF-8 并进名字里，于是去找一个叫 `rc（` 的变量。
    # 中文标点和 `$var` 相邻时全都会中招。这里用 `set +e` 显式取码，
    # 并保证 `$rc` 后面永远跟 ASCII 空格。
    set +e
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
    set -e

    if [ "$rc" -eq 0 ]; then
      echo "[done] $m -> $out  ($(date '+%F %T'))"
      break
    fi

    if [ "$rc" -ne 2 ]; then
      echo "[warn] $m 退出码 $rc —— 非基建故障，判定为该模型自身异常"
      echo "       日志: $log"
      echo "       继续下一个模型 —— 单个模型失败不该中断整轮对比。"
      break
    fi

    # rc=2：基建故障。等网络恢复，**重试同一个模型**。
    # 不设重试上限：断网可能持续数小时，而这轮实验本身要跑几天 ——
    # 宁可无限等，也不要在"网络恰好不通"的那几分钟里把模型判死。
    # 真·鉴权/余额问题会在探活里一直失败，届时日志会持续打印，人工可见。
    echo "[hold] $m 触发熔断（基建故障），等待网络恢复后重试同一模型"
    echo "       日志: $log"
    waited=0
    while : ; do
      if "$PY" - <<'PROBE' >/dev/null 2>&1
import os, sys
from openai import OpenAI
cli = OpenAI(base_url=os.environ.get("TOKENVERSE_BASE_URL",
                                     "https://INTERNAL_GATEWAY_REDACTED"),
             api_key=os.environ["TOKENVERSE_API_KEY"],
             timeout=30, max_retries=0)
cli.chat.completions.create(model="deepseek-v4-pro",
                            messages=[{"role": "user", "content": "ok"}],
                            max_tokens=4)
PROBE
      then
        echo "       网络已恢复（等待 ${waited} 分钟），重跑 $m"
        break
      fi
      sleep 300
      waited=$(( waited + 5 ))
      [ $(( waited % 30 )) -eq 0 ] && \
        echo "       仍未恢复，已等待 ${waited} 分钟 ($(date '+%F %T'))"
    done
  done
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " 全部完成 $(date '+%F %T')，生成汇总报告"
echo "════════════════════════════════════════════════════════════════"
"$PY" evals/cross_model_report.py "$OUT_DIR"
