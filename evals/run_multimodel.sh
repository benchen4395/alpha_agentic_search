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
# API key 选择：**运行时逐模型探活**，不能靠"上次哪把更好用"
# ════════════════════════════════════════════════════════════════════════
# 【踩坑记录 —— 一行无条件覆盖，攒出 94 行伪造成绩的废数据】
# 这里原本是：
#     if [ -n "${CLAUDE_BC_API_KEY:-}" ]; then
#       export TOKENVERSE_API_KEY="$CLAUDE_BC_API_KEY"
#     fi
# 写的时候是对的：`CLAUDE_BC_API_KEY` 当时是唯一能打闭源模型的 key。
# 但额度是**按月**计的，耗尽后（本次 100003/100000，2026-11-01 才重置）
# 这个覆盖会把**还能用的** TOKENVERSE_API_KEY 换成**已经死的**那把。
#
# 更要命的是它的失败形态：402 是**逐请求**返回的，脚本不崩、退出码是 0，
# 于是每道题都被写成一行 `err=402` 的废数据继续跑完。实测后果：
#     claude-opus-5   54 行废数据（有效 206/260）
#     kimi-k3         40 行废数据（有效 0/40  ——  整个模型全废）
# 这些行长得像真结果：文件非空、报表照常生成、准确率凭空掉一截。
#
# 【为什么不能再"整轮统一一把 key"】实测两把 key 的覆盖面是**交叉**的，
# 不存在哪把更好：
#     CLAUDE_BC_API_KEY   闭源 ✅ 开源 ✅   但额度已耗尽 → 全部打不通
#     TOKENVERSE_API_KEY  闭源 ❌ 开源 ✅   体验版，闭源一律 403
# 所以只能**按模型**选 key。原注释担心的"两个 account 两个配额桶会把
# 限流强度混进跨模型对比"确实成立，但那是在两把 key 都活着时的权衡；
# 现在只有一把能用，这个担心没有对象了。真要混用时须在报告里标注。
#
# 规则：key 的可用性必须**运行时实测**，而且"这把 key 能用吗"这个问题
#       本身不完整 —— 必须问"这把 key 能打**这个模型**吗"。
if [ -z "${TOKENVERSE_API_KEY:-}" ] && [ -z "${CLAUDE_BC_API_KEY:-}" ]; then
  echo "❌ TOKENVERSE_API_KEY / CLAUDE_BC_API_KEY 都未设置"; exit 1
fi

# 逐模型探活，挑一把能打通它的 key。探不通就**跳过该模型**（返回 1），
# 由调用方决定是跳过还是放弃 —— 关键是绝不能带着死 key 进去写废行。
pick_key_for() {
  local m="$1" name
  name=$("$PY" evals/probe_key.py --model "$m" 2>/dev/null) || return 1
  [ -n "$name" ] || return 1
  echo "$name"
}

# 全局 RPM 节流：压在 30 的网关上限之下留出余量。
# ⚠️ 不设这个值，agentloop（每题 7~9 次调用）撞 429 的概率是
# baseline（每题 1 次）的 7~9 倍 —— 会系统性地让 loop 看起来更差，
# 恰好与待检验的结论同方向，等于预先写好了结论。
export LLM_RPM_LIMIT="${LLM_RPM_LIMIT:-25}"
export PYTHONUNBUFFERED=1          # 强制行缓冲，否则进度看不见

# ════════════════════════════════════════════════════════════════════════
# 网络抖动的韧性：重试次数 + 熔断阈值
# ════════════════════════════════════════════════════════════════════════
# 【踩坑记录 —— 8 次熔断，20 小时只推进 5 道题】
# 这台机器的网络是**间歇性抖动**，不是干净地断掉：探活 12 次全通
# （1.4~11.3s），但评测跑着就会零星冒 APIConnectionError。
#
# 默认 `LLM_MAX_RETRIES=1` 在这种网络下是灾难：
#   一次瞬时抖动 → 这道题直接判故障 → 连续 12 道都踩中就触发熔断
#   → 编排器进入探活等待，而探活此刻往往是**通的**，于是等 5 分钟
#   就重跑，跑几题又踩中，再熔断…… 实测 8 次熔断、45 次连接错误，
#   累计空等 2 小时以上，而真正的"断网"一次都没发生。
#
# 两处一起调才有用：
#   1) 重试 1 → 4：把瞬时抖动吸收在**单次调用**层面，不让它升级成
#      "这道题故障"。SDK 退避是指数的，4 次重试最坏约 2×timeout。
#   2) 熔断 12 → 40：熔断的本意是识别"余额耗尽/鉴权失效"这类**不会
#      自愈**的故障。阈值取 12 在抖动网络下会被零星失败反复误触 ——
#      而误触的代价（空等 30~40 分钟）远大于晚一点熔断。
#      真·不可自愈的故障会连续失败成百上千次，40 一样拦得住。
export LLM_MAX_RETRIES="${LLM_MAX_RETRIES:-4}"
export EVAL_FAIL_FAST_N="${EVAL_FAIL_FAST_N:-40}"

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
# ════════════════════════════════════════════════════════════════════════
# 模型清单：按「强 / 中 / 弱」三档取代表，而非穷举
# ════════════════════════════════════════════════════════════════════════
# 【为什么砍掉一半】原清单 10 个模型，实测吞吐后发现跑不完：
#     deepseek-v4-pro   每配对 165s → 跑满 464 行约 11h
#     qwen3.8-max       每配对 450s → 跑满 464 行约 29h
# 按 JOBS=2 估算，10 个模型要 ~19 天。而本实验要回答的问题是
# 「loop 效应是否随基座能力变化」，这需要的是**能力分档的覆盖**，
# 不是同档位里再多几个样本 —— 同档位加模型只会摊薄每个模型的配对数，
# 反而让每个点的置信区间更宽。
#
# ⚠️ qwen3.8-max 已移除：它每配对 450s，是 deepseek-v4-pro 的 2.7 倍，
# 单它一个就要占掉 29h。而它的能力档位与 glm-5.3 / kimi-k3 重叠，
# 砍掉不损失结论的分档覆盖。已跑出的 52 行保留在产出里作参考。
#
# ⚠️ 命名毫无规律，必须逐个试，不能想当然改写：
#     glm-5.3             ✅   glm5.3                      ❌
#     deepseek-v4.1-flash ✅   deepseek-v4-1-flash（点→横线）❌
#     claude-opus-5       ✅   claude-5（少了 opus）        ❌ 404
MODELS=(
  # ── 强档 ──
  "deepseek-v4-pro"       # 主力基准，已跑 94/464
  "claude-opus-5"
  "gpt-5.6-terra"
  # ── 中档 ──
  "deepseek-v4.1-flash"
  "glm-5.3"
  "kimi-k3"
  # ── flash 思考档 ──
  # ⚠️ `qwen3.8-flash` 是思考模型（有 reasoning_content），且思维链**极长**
  # （实测 8704~11258 字），远超 max_tokens=4000 预算。
  # 但 llm_client 的三级补救链会在 finish='length' 时自动触发
  # `thinking={'type':'disabled'}` 救回 content（TokenVerse 认该字段，
  # 实测 1.2s 即可获得干净答案）。
  # baseline  超时发生在 qwen3.8-flash 的第一次调用时（默认 LLM_TIMEOUT=150s），
  # 但 run_multimodel.sh 已把 LLM_TIMEOUT_SEC=300 导出，
  # 所以正式跑的补救链会在预算内完成。
  # 命名探针确认：qwen3.8-flash ✅  qwen-3.8-flash ❌（404）
  "qwen3.8-flash"
  # ── 弱档 ──
  # 不在这里跑：本地小模型（qwen3:4b / 1.7b / 3.5:4b）走 ollama，
  # 由 run_local_refs.sh 串行接管。本地推理的模型权重与评测自身的
  # ~4GB 开销叠加，18GB 机器放不下「远端并发 2 路 + 本地 1 路」，
  # 实测硬塞会全线换页空转（free 掉到 0.5GB、swap 31GB、CPU 全 0%）。
)

# ════════════════════════════════════════════════════════════════════════
# 并发度：**同时跑几个模型**
# ════════════════════════════════════════════════════════════════════════
# 串行跑实测 16h/模型 × 10 模型 = 6.7 天。网关侧确实有余量：
#     实际用量 1.9 RPM / 上限 25 RPM  →  13 倍
# 但**真正的约束是内存，不是 RPM**。
#
# 【踩坑记录 —— 并发度拍到 5，五个进程全被 OOM 杀掉】
# 当时量了一下 `ps` 里的 RSS 得到 0.12 GB，就据此判断"内存不是约束"。
# 这个读数是错的：量的那一刻进程才刚启动，**FAISS 索引还没加载完**。
# 每个评测进程要独占一份
#     wiki_zh_emb_hnsw.faiss   2.4 GB
#   + bge-m3 embedder（fp16/mps）约 1.5 GB
# 合计 ~4 GB。5 × 4 = 20 GB > 本机 18 GB，于是五个进程齐刷刷死在
# `[wiki] loading chunk meta ...` 这一行，日志里连异常都没有。
#
# 教训：测资源占用必须等进程进入**稳定态**再量。启动瞬间的 RSS 对
# "能并发几个"这个问题毫无参考价值，而且它偏小的方向恰好会诱导你
# 把并发度定得过高。
#
# 内存是硬约束（实测单进程 ~4GB：2.4GB FAISS 索引 + 约 1.5GB embedder）。
#
# ⚠️ 本地 ollama 跑次**不能与本脚本并行**。实测三路并行（两个远端
# 模型 + 一个本地 qwen3:4b）时：
#     可用内存 0.5 GB、swap 31 GB、swapins 3400 万次
#     四个 python 进程 CPU 全是 0.0% —— 不是在算，是在等换页
#     3 分钟内三路进度**一行都没推进**
# 杀掉两个远端跑次后内存立刻回到 4.2 GB，本地跑次恢复推进。
#
# 教训：本地推理把模型权重也压在同一块内存里，它与"每进程 4GB 的
# 评测自身开销"是叠加的。远端模型跑次之间可以并发（JOBS=2），
# 但本地跑次必须**独占**。
JOBS="${JOBS:-2}"

# ════════════════════════════════════════════════════════════════════════
# 单例锁：同一时刻只允许一个编排器实例
# ════════════════════════════════════════════════════════════════════════
# 【踩坑记录 —— 三个编排器嵌套死锁】实测进程树里出现过：
#     68835 bash run_multimodel.sh            （父）
#     36007 caffeinate -i -s bash run_multimodel.sh  （子）
#     36202 bash run_multimodel.sh            （子）
# 三个实例各自 `wait` 自己那批已经死透的子进程，互相谁也不退出，
# 整个实验静默停摆 23 小时 —— 日志时间戳还在动，看起来一切正常。
#
# 成因是重复拉起：看到"没进展"就手工再跑一次，而旧实例并没有真的死。
# 用 PID 文件 + `kill -0` 存活校验兜住：陈旧锁（进程已不在）自动接管，
# 活锁则直接拒绝启动并打印正在运行的 PID，避免又叠一层。
LOCK_FILE="$OUT_DIR/.orchestrator.pid"
if [ -f "$LOCK_FILE" ]; then
  old_pid=$(cat "$LOCK_FILE" 2>/dev/null || echo "")
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    echo "[lock] 已有编排器在运行（PID=${old_pid}），本次启动中止。"
    echo "       如确认它已失效：kill $old_pid && rm $LOCK_FILE"
    exit 1
  fi
  echo "[lock] 发现陈旧锁（PID=${old_pid} 已不存在），接管。"
fi
echo $$ > "$LOCK_FILE"
# 退出时清理锁，无论正常结束还是被 Ctrl-C / kill 打断。
trap 'rm -f "$LOCK_FILE"' EXIT INT TERM

# ════════════════════════════════════════════════════════════════════════
# 文件名规范化：必须与手工启动时保持一致
# ════════════════════════════════════════════════════════════════════════
# 【踩坑记录 —— 同一模型的数据被劈成两个文件】编排器原本只替换斜杠
# （`${m//\//_}`），于是 `deepseek-v4.1-flash` 原样保留点和横线；而手工
# 补跑时用了 `tr '.-' '_'`，写成了 `deepseek_v4_1_flash`。两边各写一个
# 文件，各自都"行数不足"，于是各自都在断点续跑，谁也到不了 464 行：
#     gaia_deepseek-v4.1-flash_x2.json   254 行
#     gaia_deepseek_v4_1_flash_x2.json   173 行
# 合并去重后其实只有 254 个独立 (cid,arm,rep) —— 173 行几乎全是白跑。
#
# 统一成一个函数，`--tag` 也用它，保证 文件名 / tag / 报表分组 三者同源。
safe_name() {
  echo "$1" | tr '/.:' '---'
}

echo "════════════════════════════════════════════════════════════════"
echo " 跨模型验证实验"
echo "   模型数  : ${#MODELS[@]}"
echo "   并发度  : $JOBS"
echo "   题数    : $LIMIT (GAIA levels=$LEVELS)"
echo "   臂      : $ARMS"
echo "   重复轮  : $REPEAT"
echo "   RPM节流 : $LLM_RPM_LIMIT"
echo "   锁文件  : $LOCK_FILE (PID=$$)"
echo "   开始    : $(date '+%F %T')"
echo "════════════════════════════════════════════════════════════════"

# 单模型的完整执行流程（含熔断等待重试），放进函数以便后台并发调用。
run_model() {
  local m="$1"
  local safe
  safe="$(safe_name "$m")"
  local out="$OUT_DIR/gaia_${safe}_x${REPEAT}.json"
  local log="$LOG_DIR/${safe}_x${REPEAT}.log"
  local want=$(( LIMIT * 2 * REPEAT ))

  # ⚠️ 完成度检查必须排在 key 探活**之前**。反过来的话，一个已经跑完的
  # 模型会因为"现在没 key 能打通"而被报成「跳过」—— 把**已完成**误报成
  # **未完成**，下次看日志会以为还有活要干。
  if [ -s "$out" ]; then
    # ⚠️ 「文件非空」不等于「跑完了」。曾经因为只看这一条，把一份
    # 只有 25/464 行的中断产物当成了完成品直接 skip —— 那 25 行里还有
    # 12 行是网络错误，如果没发现，汇总表会拿它当该模型的正式成绩。
    local rows
    rows=$("$PY" -c "
import json,sys
try: d=json.load(open('$out'))
except Exception: print(0); sys.exit()
print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
    if [ "${rows:-0}" -ge "$want" ]; then
      echo "[skip] $m 已完成（${rows} 行）"
      return 0
    fi
    echo "[redo] $m 只有 ${rows}/${want} 行，断点续跑"
  fi

  # ⚠️ 必须在开跑**之前**探活。402/403 不会让脚本崩，只会把每道题写成
  # 一行 `err` 废数据跑完（实测 kimi-k3 就这样全废 40 行）。预检是唯一
  # 能把"打不通"和"真跑完了"区分开的时机。
  local keyname
  if ! keyname="$(pick_key_for "$m")"; then
    echo "[skey] $m 没有任何 key 能打通，跳过（不写废数据）"
    return 0
  fi
  # 只在**本模型的子 shell** 里覆盖，不污染其他并发模型的环境。
  export TOKENVERSE_API_KEY="${!keyname}"
  echo "[akey] $m 使用 $keyname"

  local attempt=0
  # 尝试次数上限。熔断/停滞都走 `continue` 回到循环开头，没有上限的话
  # 一个持续故障的模型会把整条流水线钉死在这儿（JOBS=2，占住一个槽位
  # 就等于砍掉一半产能）。断点续跑保证每次重试都从上次的进度接着走，
  # 所以给 20 次足够走完全程；真的 20 次还不行，就该人工介入了。
  local max_attempts="${MAX_ATTEMPTS:-20}"
  while [ "$attempt" -lt "$max_attempts" ]; do
    attempt=$(( attempt + 1 ))
    echo "[run ] $m 第 ${attempt}/${max_attempts} 次尝试 ($(date '+%F %T'))"

    # ⚠️ `$rc` 后面必须跟 ASCII 空格。上一版写成 `退出码 $rc（熔断）`，
    # bash 会把全角括号的多字节并进变量名，在 `set -u` 下炸成
    # `rc（: unbound variable`，脚本静默死在第 1 个模型之后。
    set +e
    "$PY" evals/run_multihop_eval.py \
          --dataset gaia --limit "$LIMIT" --levels "$LEVELS" \
          --arms "$ARMS" --repeat "$REPEAT" \
          --model "$m" --tag "$safe" --out "$out" \
          >> "$log" 2>&1 &
    local pid=$!

    # ────────────────────────────────────────────────────────────────
    # 停滞看门狗：进程还活着但日志不再增长，照样算死
    # ────────────────────────────────────────────────────────────────
    # 【踩坑记录 —— 三个模型"活着"空耗 23 小时】deepseek-v4.1-flash /
    # glm-5.3 / kimi-k3 启动后都停在
    #     [wiki] loading chunk meta ...
    # 这一行，不抛异常、不退出、`kill -0` 还报活着。编排器在 `wait` 上
    # 无限期挂着，日志时间戳也不再变 —— 从外面看就是"正在运行"。
    #
    # 所以不能只看进程存活，必须看**有没有产出**。这里用日志行数做心跳：
    # 超过 STALL_MIN 分钟没有新行就判定停滞、杀掉、按熔断走重试。
    #
    # 阈值取 30 分钟：单题最慢实测约 5 分钟（agentloop + 300s 超时 +
    # 4 次重试），留 6 倍余量，不会误杀真在算的慢题。
    local stall_min="${STALL_MIN:-30}"
    local last_lines=0
    local idle=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep 60
      local now_lines
      now_lines=$(wc -l < "$log" 2>/dev/null || echo 0)
      if [ "$now_lines" -gt "$last_lines" ]; then
        last_lines="$now_lines"
        idle=0
      else
        idle=$(( idle + 1 ))
        if [ "$idle" -ge "$stall_min" ]; then
          echo "[stall] $m 日志 ${stall_min} 分钟无新增（PID=${pid}），判定停滞并终止"
          kill -9 "$pid" 2>/dev/null
          sleep 2
          break
        fi
      fi
    done
    wait "$pid" 2>/dev/null
    local rc=$?
    set -e

    # 被看门狗杀掉时 rc=137，会落到下面的 `rc >= 128` 分支。那个分支原本
    # 直接放弃该模型（因为 OOM 重试也是白搭），但停滞是**可重试**的，
    # 所以这里把两者区分开：idle 达阈值说明是看门狗动的手。
    if [ "$idle" -ge "$stall_min" ]; then
      echo "[stall] $m 停滞后重试（第 ${attempt} 次已终止）"
      continue
    fi

    if [ "$rc" -eq 0 ]; then
      echo "[done] $m -> $out ($(date '+%F %T'))"
      return 0
    fi

    # 被信号杀掉（OOM 最常见）：bash 报 128+signo，137=SIGKILL。
    # 这类死法在模型日志里**不留任何异常**，只是停在加载索引那一行，
    # 极易被误读成"卡住了"。必须显式点出来，否则排查会跑偏。
    if [ "$rc" -ge 128 ]; then
      echo "[kill] $m 被信号 $(( rc - 128 )) 杀掉（rc=${rc}）"
      echo "       137=SIGKILL，几乎总是内存不足：每进程要独占 2.4GB"
      echo "       FAISS 索引 + 约 1.5GB embedder。把 JOBS 调小再试。"
      return 0
    fi

    # 退出码分层：2 = 基建故障（熔断），其他 = 该模型自身异常。
    # 【踩坑记录】上一版把两者混为一谈，一律"换下一个模型"。结果一次
    # 夜间断网在 30 分钟内依次烧光 8 个模型，每个只留 6 题×全故障的
    # 产出 —— 而这种产出长得像真结果：文件非空、报表照常生成、
    # 准确率 0/6，极易被读成"这些模型都很差"。
    if [ "$rc" -ne 2 ]; then
      echo "[warn] $m 退出码 $rc —— 非基建故障，判定为模型自身异常，放弃"
      return 0
    fi

    echo "[hold] $m 触发熔断（基建故障），等网络恢复后重跑同一模型"
    local waited=0
    while : ; do
      # ⚠️ 探活必须用**本模型**，不能用硬编码的 deepseek-v4-pro。
      # 【踩坑记录】上一版探 deepseek-v4-pro + 固定 TOKENVERSE_API_KEY，
      # 于是 claude-opus-5 的 key 额度耗尽时，探活打的是另一个模型、
      # 报告"网络已恢复"，编排器立刻重跑 claude，再立刻全线 402 ——
      # 循环往复，攒出 54 行废数据。探活的对象必须与实际要跑的一致。
      #
      # 探活自带重试（3 次）。上一版 `max_retries=0` 单发探测，在间歇
      # 抖动的网络下一次失败就要再睡 5 分钟 —— 实测出现过"探活报告等了
      # 40 分钟"而人工连测 12 次全通：不是网络没恢复，是探活自己被抖动
      # 打中了。3 次机会 + 轮询间隔 60s，把误判代价压到分钟级。
      if "$PY" evals/probe_key.py --check "$keyname" --model "$m" \
             >/dev/null 2>&1; then
        echo "[hold] $m 已恢复（等待 ${waited} 分钟），重跑"
        break
      fi
      # 额度耗尽**不会自愈**（按月重置）。再怎么等也没用，而每轮等待都
      # 占着一个并发槽位。等满 30 分钟还不通就认栽，把槽位让给别的模型。
      if [ "$waited" -ge 30 ]; then
        echo "[hold] $m 等待 ${waited} 分钟仍打不通（额度耗尽不会自愈），放弃该模型"
        return 0
      fi
      sleep 60
      waited=$(( waited + 1 ))
    done
  done

  # 走到这里说明用尽了 max_attempts 次机会仍未跑完。
  echo "[give] $m 已尝试 ${attempt} 次仍未完成，放弃（避免占死并发槽位）"
  return 0
}

# 并发调度：维持最多 $JOBS 个模型同时在跑。
for m in "${MODELS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
    sleep 20
  done
  run_model "$m" &
  sleep 3      # 错开启动，避免同时 warmup 抢资源
done
wait

echo ""
echo "════════════════════════════════════════════════════════════════"
echo " 全部完成 $(date '+%F %T')，生成汇总报告"
echo "════════════════════════════════════════════════════════════════"
"$PY" evals/cross_model_report.py "$OUT_DIR"
