#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════
# think=False 修复后的本地模型重跑
# ════════════════════════════════════════════════════════════════════════
# 为什么要重跑（见 run_multihop_eval.py 本地 ollama 分支的注释）：
#   `qwen3.5:4b` 是思考模型，旧跑次没传 `think=False`，思维链把
#   num_predict=4000 吃光，content 只剩十几个字：
#       x1  rows=232 err=25 blank 65/207 (31.4%)
#       x2  rows=180 err=11 blank 46/169 (27.2%)
#   两份都已归档为 *.PREFIX-think-bug.json，不要再当数据读。
#
# 本脚本跑两个模型：
#   ① qwen3.5:4b                  —— 验证修复，拿可用数据
#   ② qwen3:4b-instruct-2507-q8_0 —— 非思考模型。它是主力数据点
#      （历史 net=-5），此前跑在 `--model` 参数存在之前、产出里连 tag
#      都没有。用同一套流程重跑一遍，"loop 有害与否取决于基座能力"
#      才有可复现的证据。
#      上机实测确认 think=False 对它是空操作（不是读注释推断的）：
#          think=False content=35 thinking=0 eval=28
#          think=不传  content=35 thinking=0 eval=28   ← 逐字相同
#
# ⚠️ 必须串行、且必须等远端评测结束。实测本地推理与远端并行时会三路
# 一起换页空转（free 0.5GB / swap 31GB / CPU 全 0%，3 分钟零推进），
# 看上去像"在跑但很慢"，极难归因。18GB 机器只能跑一路。
#
# ⚠️ 两个 4B 模型也不能同时驻留。踩到过：`qwen3.5:4b` 带
# keep_alive=-1 永久驻留（expires_at 显示 2319 年）占着 4.26GB，
# 再加载另一个 4B 就卡死，最小请求 60s 超时、探测 6 分钟零输出。
# 所以每个模型跑完显式 unload，下一个再上。
set -euo pipefail
cd "$(dirname "$0")/.."

# 挂 caffeinate 挡睡眠。实测教训：本脚本曾因机器重启被打死（189/464 行处）。
# 本脚本是守护循环，它自己就要活好几小时，所以必须用 exec 整体包起来——
# 只在内层 $PY 前加 caffeinate 的话，重试间隙的 sleep 窗口仍会被睡眠穿过。
#
# ⚠️ 本脚本开了 `set -u`，所以引用未定义变量必须带默认值（${X:-}）。
# 写成 `[[ -z "$CAFF_WRAPPED" ]]` 会直接报 unbound variable 并退出 ——
# 这与本仓库之前那个「set -u + source ~/.bash_profile 导致静默退出」的
# 坑是同一类：严格模式下任何未定义引用都是致命的。
if [[ -z "${CAFF_WRAPPED:-}" ]]; then
    export CAFF_WRAPPED=1
    echo "[caffeinate] 挂防睡眠守护并重入脚本"
    exec caffeinate -ims "$0" "$@"
fi
PY="/opt/anaconda3/envs/search-agent/bin/python"
OUT_DIR="evals/out/multimodel_fixed"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LIMIT="${LIMIT:-116}"
REPEAT="${REPEAT:-2}"
LEVELS="${LEVELS:-1,2,3}"
ARMS="${ARMS:-baseline,agentloop}"

# 与既有跑次保持一致的韧性配置（见 run_multimodel.sh 的踩坑记录）
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"
export LLM_TIMEOUT_SEC="${LLM_TIMEOUT_SEC:-300}"
export LLM_STREAM_TIMEOUT_SEC="${LLM_STREAM_TIMEOUT_SEC:-300}"
export EVAL_LLM_TIMEOUT="${EVAL_LLM_TIMEOUT:-300}"
export PYTHONUNBUFFERED=1

MODELS=(
  "qwen3.5:4b"
  "qwen3:4b-instruct-2507-q8_0"
  # ⚠️ `qwen3:4b`（原始版，2.50GB）与上面的 instruct 版（4.28GB）**不是
  # 同一个模型**：它是思考模型，且对 `think=False` 的反应与 `qwen3.5:4b`
  # **恰好相反** —— 思维链不走 `thinking` 字段，而是内联写进 content。
  # 实测（evals/probe_qwen3_4b_inline.py）三题里有一题 content 达 2041 字，
  # 越过 run_multihop_eval.py:1110 的 2000 字入库截断线，末行被切成
  #     '<答案>`”，所以输出应该以这个开始。'
  # 而短答案在末尾 —— 截断恰好把 `Answer:` 行切掉，严格判分退化成全文
  # 匹配。另一题更极端：think=False 跑了 792s，是 think=True 的 15 倍，
  # 在 LLM_TIMEOUT_SEC=300 下必判超时（= 该行记 err 废数据）。
  # 所以这个模型必须走 `--local-think`，见下面的 THINK_MODELS。
  "qwen3:4b"
)

# 需要 `--local-think`（think=True）的模型。
# ⚠️ 判据是**探针结果**，不是"看名字猜是不是思考模型" —— 后者在换模型时
# 会静默失效，正是本仓库反复踩到的那类错误（见 run_multihop_eval.py 里
# ollama 分支的注释）。这里显式列名单，加新模型时必须先跑探针。
THINK_MODELS=(
  "qwen3:4b"
)

# 把指定模型从显存里卸掉。keep_alive=0 是 ollama 的立即卸载语义。
unload() {
  curl -s -m 30 http://localhost:11434/api/chat \
       -d "{\"model\":\"$1\",\"messages\":[],\"keep_alive\":0}" >/dev/null 2>&1 || true
  sleep 3
}

echo "════════════════════════════════════════════════════════════════"
echo " 本地模型重跑（think=False 修复后） $(date '+%F %T')"
echo " LIMIT=$LIMIT REPEAT=$REPEAT ARMS=$ARMS"
echo "════════════════════════════════════════════════════════════════"

for m in "${MODELS[@]}"; do
  safe="local-$(echo "$m" | tr ':.' '--')"
  out="$OUT_DIR/gaia_${safe}_x${REPEAT}.json"
  log="$LOG_DIR/${safe}_x${REPEAT}.log"
  want=$(( LIMIT * 2 * REPEAT ))

  if [ -s "$out" ]; then
    rows=$("$PY" -c "
import json,sys
try: d=json.load(open('$out'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
    if [ "${rows:-0}" -ge "$want" ]; then
      echo "[skip] $m 已完成（${rows} 行）"; continue
    fi
    echo "[redo] $m 只有 ${rows}/${want} 行，断点续跑"
  fi

  # 上一个模型的权重必须先让出来（见文件头 keep_alive=-1 那段）
  for other in "${MODELS[@]}"; do
    [ "$other" != "$m" ] && unload "$other"
  done

  attempt=0
  # 是否给这个模型传 think=True（见 THINK_MODELS 的说明）
  think_arg=""
  for tm in "${THINK_MODELS[@]}"; do
    [ "$tm" = "$m" ] && think_arg="--local-think"
  done
  [ -n "$think_arg" ] && echo "[think] $m 使用 think=True（探针判定，非按名猜）"
  while : ; do
    attempt=$(( attempt + 1 ))
    echo "[run ] $m 第 ${attempt} 次尝试 ($(date '+%F %T'))"
    set +e
    # ⚠️ `< /dev/null` 不能省。nohup 启动时 fd 0 继承自可能已关闭的终端，
    # 失效句柄会让 Python 在**解释器初始化**阶段就 fatal：
    #     Fatal Python error: init_sys_streams: ... [Errno 9] Bad file descriptor
    # 评测代码一行都执行不到，退出码 1 会被误判成"模型自身异常"。
    "$PY" evals/run_multihop_eval.py \
          --dataset gaia --limit "$LIMIT" --levels "$LEVELS" \
          --arms "$ARMS" --repeat "$REPEAT" $think_arg \
          --model "ollama:$m" --tag "$safe" --out "$out" \
          < /dev/null >> "$log" 2>&1
    rc=$?
    set -e

    # 退出码非 0 且零产出 ≠ 模型问题：真的模型问题会先跑出若干行再失败。
    # 零产出说明进程根本没起来，这类故障必须显式报出，否则会被一行
    # "[warn] 放弃"带过，看上去像"这模型不行"。
    if [ "$rc" -ne 0 ] && [ ! -s "$out" ]; then
      echo "[fail] $m 退出码 $rc 且零产出 —— 进程没启动起来，不是模型问题"
      head -10 "$log" 2>/dev/null | sed 's/^/       | /'
      break
    fi
    if [ "$rc" -eq 0 ]; then
      echo "[done] $m -> $out ($(date '+%F %T'))"; break
    fi
    if [ "$rc" -ge 128 ]; then
      echo "[kill] $m 被信号 $(( rc - 128 )) 杀掉 —— 137 几乎总是内存不足"
      break
    fi
    if [ "$rc" -eq 2 ]; then
      if curl -s -m 10 http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "[hold] $m 熔断但 ollama 存活，30s 后重试"; sleep 30; continue
      fi
      echo "[warn] $m 熔断且 ollama 无响应，放弃"; break
    fi
    echo "[warn] $m 退出码 $rc，放弃"; break
  done

  # 跑完立刻卸载，给下一个模型腾显存
  unload "$m"

  # 每个模型跑完就报一次 blank 率 —— 这是本次重跑要验证的核心指标，
  # 等全部跑完再看会浪费几小时（若修复没生效应当立刻发现）。
  if [ -s "$out" ]; then
    "$PY" -c "
import json
d = json.load(open('$out'))
for arm in ('baseline', 'agentloop'):
    rs = [x for x in d if x.get('arm') == arm and not x.get('err')]
    bl = sum(1 for x in rs if not (x.get('answer') or '').strip())
    if rs:
        print(f'  [{arm:10}] n={len(rs):4} blank={bl:3} ({bl/len(rs)*100:.1f}%)')
print(f'  err={sum(1 for x in d if x.get(\"err\"))}/{len(d)}')
" || true
  fi
done

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " 本地重跑完成 $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════"
"$PY" evals/cross_model_report.py "$OUT_DIR" || true
