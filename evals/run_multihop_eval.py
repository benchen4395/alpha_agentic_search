# -*- coding: utf-8 -*-
"""三臂对照评测：现状 / 建议1(并列并发) / 建议3(loop agent)。

在 GAIA + BrowseComp-ZH 真实数据上测准确率与耗时。

⚠️ 三个 arm 全部实现在本文件内，**不修改任何生产代码**。
目的是先拿数据决策，避免为了一个还没验证的方案去动主链路。

arm 定义
────────────────────────────────────────────────────────────────────
baseline : 现状。retrieve(query) 一次，直接作答。
suggest1 : 并列实体并发子检索。复用已有的
           `entities.extract_parallel_entities`（误报率 0、0.024ms），
           抽出 ≥2 个并列实体时对每个实体拼子 query **并发**检索，
           合并去重后一起作答。关键：并发（耗时是 max 而非 sum）、
           且**不需要 LLM**。
suggest3 : loop agent。planner 判断证据够不够并给出下一跳 query，
           最多 MAX_HOP 跳。每多一跳要一次 LLM 调用（实测 ~1.9s）。

用法
────────────────────────────────────────────────────────────────────
    python evals/run_multihop_eval.py --dataset gaia --limit 20
    python evals/run_multihop_eval.py --dataset bcz  --limit 20
    python evals/run_multihop_eval.py --dataset both --limit 15 \
        --arms baseline,suggest1,suggest3
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys
import time
# ── stdout 行缓冲：评测必须能被实时观测 ──────────────────────────────
# 踩过的坑：nohup 重定向到文件时 print 是**块缓冲**（4KB 不满不刷），
# 于是 15 分钟里日志只有 1181 字节、一行题目都看不到。
# 我据此三次误判成「死锁」，甚至去抓了 sample 栈 —— 实际一直在正常算题。
# 一轮评测要跑十几个小时，看不见进度就等于无法判断死活，必须行缓冲。
# （命令行加 -u 也可以，但不能指望每次都记得。）
import sys as _sys
try:
    _sys.stdout.reconfigure(line_buffering=True)
    _sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.datasets import (  # noqa: E402
    Case, extract_final_answer, judge, load_bcz, load_gaia,
)
from src.configs import config  # noqa: E402
from src.configs.models_config import override_stage  # noqa: E402
from src.configs.prompts import build_summary_system  # noqa: E402
from src.core.llm_client import chat as llm_chat  # noqa: E402
from src.pipeline.evidence import build_evidence_block, build_user_message  # noqa: E402
from src.rag import answerability as rag_ans  # noqa: E402
from src.rag import entities as rag_entities  # noqa: E402
from src.rag.retriever import LayeredRetriever  # noqa: E402

# suggest3 臂的跳数上限（语义是"含第一跳"）。
#
# ⚠️ 跟随 `config.AGENT_LOOP_MAX_HOPS` 而非写死常量 —— 否则调整生产
# 配置后，suggest3 与 agentloop 会在**不同跳数预算**下对比，
# 差异就无法归因到"编排方式"这唯一变量上。
# +1 是因为 AgentLoop 的 max_hops 只数 loop 内部跳数，不含主链路首跳。
MAX_HOP = config.AGENT_LOOP_MAX_HOPS + 1

_PLANNER_SYS = (
    "你是检索规划器。给定用户问题和已检索到的证据，判断证据是否足以完整回答问题。\n"
    "若不足，给出**下一步应该检索的具体 query**——必须是可独立检索的完整问句，"
    "要把已经从证据中确认的中间实体名代入进去，不要输出无主语的词组。\n"
    "严格只输出一行 JSON：{\"enough\": true/false, \"next_query\": \"...\"}"
)


# 单次 LLM 调用的墙钟上限（秒）。可用 --llm-timeout 覆盖。
#
# ⚠️ **这个值曾是 240s，已按实测下调。** 原因是它当初的依据已经不成立：
#
# 旧依据：llm_client 检测到思维链吃光预算时会**放大 3 倍重试**，
#         单次调用真实上限是 `基础耗时 × 3 × 1.5`，所以要留 240s。
# 现状：  放大重试已被实测推翻并移除（给多少预算就想多少，8000 仍为空
#         且比抑制推理慢 3~8 倍），第二级补救改为**沿用原预算 + 抑制
#         推理指令**，耗时反而更短（117.9s → 13.7s）。
#
# 于是 240s 从"必要的余量"变成了"纯粹的尾部延迟来源"：
# 实测 10 题里 4 题 hops=1、llm=2、零进展，却各烧掉 265~457s
# —— 时间全耗在撞这个上限上。
#
# 新取值 150s 的依据（实测基础耗时）：
#     裸调用 max_tokens=2500 → 30.3s
#     完整补救链（原始空→回收成功）→ 30.2s / 403.5s（服务端方差极大）
# 90s(单次) × 2(LLM_MAX_RETRIES=1 即最多 2 次) = 180s 是 SDK 层的上限，
# 取 150s 略低于它：宁可让个别慢调用被评测层砍掉（记为超时，可统计），
# 也不要让它把整题拖到 400s+。
LLM_TIMEOUT = float(os.getenv("EVAL_LLM_TIMEOUT", "150"))

# loop 的**整题**墙钟上限（秒）。
#
# ⚠️ 必须与 LLM_TIMEOUT 分开。此前这里直接写 `max_seconds=LLM_TIMEOUT`，
# 把"单次调用上限"当成"整题上限"用，是个量纲错误：
#   * 墙钟只能在两次调用**之间**检查，无法中断正在进行的调用；
#   * 所以单题真实耗时 ≈ 整题预算 + 最后那次调用的耗时；
#   * 两者取同一个值时，一次慢调用就能让单题冲到 2 倍以上。
# 实测最慢题 456.8s ≫ 当时的 240s 设定，就是这么来的。
#
# 取 240s 是让"预算 + 一次最坏调用"落在可接受量级：240 + 150 = 390s，
# 与其把上限写小却被突破，不如写准确、让报表里的数字可信。
LOOP_MAX_SECONDS = float(os.getenv("EVAL_LOOP_MAX_SECONDS", "240"))
_LLM_POOL = ThreadPoolExecutor(max_workers=4)

# 当前生效的 summary max_tokens（由 main() 记录，供报表回显）。
_CUR_MAX_TOKENS = 2500

# ⚠️ 空答案的补救**不在这里** —— 已下沉到
# `llm_client._call_openai`（检测 finish_reason='length' 后自动
# 放大 max_tokens 重试，并同步放宽该次调用的 timeout）。
# 放在生产侧而非评测侧，是因为这本来就是生产 bug：
# `content or ""` 把预算截断静默伪装成"模型没话说"。


def _llm(messages: list[dict], *, timeout: float | None = None) -> str:
    """带墙钟超时的 LLM 调用。

    生产的 `llm_client.chat()` **已经有单次超时**
    （`models_config.LLM_TIMEOUT_SEC` 默认 90s，流式 180s），
    所以这里的超时不是在补一个缺失的能力，而是为评测另设一档更短的
    预算：评测要在有限时间内跑完几十题，不能容忍单题吃满 90s×重试。

    ⚠️ 真正的缺口是**整体预算**而非单次超时：单次 90s × 多跳 loop
    仍可能累积到数百秒。生产侧的对应解法见 `pipeline/budget.py`
    （wall-clock + LLM 调用数双重上限），本文件保持独立以免评测
    与生产互相干扰。

    ⚠️⚠️ 这里的预算**必须容纳 llm_client 的空答案重试**。
    `llm_client` 在检测到思维链吃光 max_tokens 时会放大 3 倍重试，
    单次调用的真实上限因此是 `基础耗时 × 放大倍数 × 1.5`。
    实测教训：曾把这里设成 75s，结果 9/9 次重试全部超时 ——
    而 ThreadPoolExecutor **无法中断已启动的任务**，超时线程仍在
    后台跑完 7500 token，泄漏线程越积越多，一轮评测三臂真正算题
    只用 44 分钟、墙钟却过了 5h41m。

    所以 `--llm-timeout` 的默认值取得足够宽（见 main()），
    宁可让个别难题慢，也不要制造僵尸线程拖垮整轮。
    """
    tmo = LLM_TIMEOUT if timeout is None else timeout
    fut = _LLM_POOL.submit(llm_chat, "summary", messages)
    try:
        return fut.result(timeout=tmo)
    except FuturesTimeout:
        raise TimeoutError(f"LLM 调用超过 {tmo:.0f}s") from None


# 评测专用的追加指令：要求模型在末尾单独给出短答案。
#
# 【为什么必须加这一条】
# 判分只能看文本。不要求短答案时，只能对全文做"包含"匹配，而
# GAIA L1/L2 里 25% 的 gold 是 1~2 位数字 —— 一段 400 字的回答里
# 出现一个孤立的 "6" 就判对。实测两个真实假阳性：
#   GAIA-062 gold='6'：回答开头写着"**无法回答**"，却因句尾引用
#                      标注 `[6]` 和正文 "doc 6" 判对。
#   GAIA-114 gold='21'：同样靠引用号命中。
# 这类假阳性**不是随机噪声，而是系统性偏向"答得长"的一方** ——
# 证据越多、行文越长，蹦出孤立数字的概率越高，会凭空抬高多跳 arm。
#
# 【为什么不改生产 prompt】
# 生产要的是带溯源的自然语言回答，不该为了好判分而改变输出形态。
# 这是**评测的观测需求**，就该留在评测侧。
#
# 【为什么不破坏对照】
# 三臂用的是同一份追加指令、同一个 `_answer_with_block`，
# 差异仍然只来自证据收集方式这一个变量。
_ANSWER_FORMAT_HINT = (
    "\n\n【输出格式要求】在正文结束、且在 ###FOLLOWUP### 区块**之前**，"
    "必须另起一行用以下格式给出最简短的答案本身：\n"
    "Answer: <答案>\n"
    "该行只允许出现答案本身（一个数字、一个名称或一个短语），"
    "**不要**带单位说明、括号补充、解释或引用标注。\n"
    "若确实无法从证据中得出答案，写 `Answer: 无法确定`。"
)


def _answer_with_block(block: str, question: str) -> str:
    """用**已经组装好**的证据块作答。

    独立出来是因为 agentloop arm 需要在 block 前面拼一段
    `<reasoning_trace>`，没法直接复用 `_answer(passages, q)`。

    ⚠️ 空答案的补救已下沉到 `llm_client._call_openai`（检测
    `finish_reason='length'` 后自动放大 max_tokens 重试），
    所以这里**不再重复重试** —— 重复会让同一次失败烧两倍调用。
    这里只负责把仍然为空的情况标记出来交给上层统计。
    """
    return _llm([
        {"role": "system",
         "content": build_summary_system() + _ANSWER_FORMAT_HINT},
        {"role": "user", "content": build_user_message(question, block)},
    ])


def _answer(passages, question: str) -> str:
    """用给定证据调 summary 模型作答（与生产同一套 prompt）。"""
    block, _ = build_evidence_block(passages)
    return _answer_with_block(block, question)


def _final_coverage(question: str, passages) -> float:
    """作答时**真正用到的**那批证据的实词覆盖率。

    ⚠️ 为什么必须和 `cov` 分开报（一个把我自己骗过去的观测口径问题）

    各臂的 `cov` 全都取 `r.retrieve(q).term_coverage` —— 也就是**第一跳**
    的覆盖率。第一跳三臂完全相同（同一个 query、同一个 retriever），
    所以 `cov` **在构造上就不可能随臂变化**。实测 29 题验证：

        三臂 cov 完全相同的题: 29
        三臂 cov 有差异的题:   0

    它是一个「题目难度」的协变量，不是「这一臂干得好不好」的指标。
    可它却和 hops/llm 并排打印在每一臂自己那行里，看起来像是该臂的产出
    —— 我按对错分组统计时就被误导过：

        答对 n=12 cov 中位 0.12
        答错 n=13 cov 中位 0.13     ← 零区分度

    当时差点得出"覆盖率对答对答错没有预测力"这种结论，实际上它压根
    没在测那件事。**一个指标放错了位置，比没有这个指标更危险。**

    所以这里补 `cov_final`：拿同一个判据去量**最终喂给作答模型的**
    passages。这才是随臂变化的量，能直接回答"多跳到底有没有把证据
    找得更全"—— 而这正是 loop 唯一该负责的事。
    """
    try:
        return rag_ans.term_coverage(question, passages)
    except Exception:
        # 观测指标绝不能让评测本身失败
        return -1.0


def _dedup(passages):
    seen, uniq = set(), []
    for p in passages:
        k = (getattr(p, "text", "") or "")[:120]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(p)
    return uniq


# ════════════════════════════════════════════════════════════════════
#                               arm 实现
# ════════════════════════════════════════════════════════════════════
def arm_baseline(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    res = r.retrieve(q)
    return _answer(res.passages, q), {
        "hops": 1, "llm_calls": 1, "cov": res.term_coverage, "subs": [],
        "cov_final": _final_coverage(q, res.passages),
    }


def arm_suggest1(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    """建议1：并列实体 → 并发子检索。

    子 query 用「实体 + 原问题」而不是裸实体：裸实体（"日本"）会召回
    该实体的泛泛介绍，而我们要的是它在**这个问题维度**上的事实，
    把原问题拼进去检索的语义中心才对。
    """
    res = r.retrieve(q)
    ents = rag_entities.extract_parallel_entities(q)
    passages, subs = list(res.passages), []

    if len(ents) >= 2:
        subs = [f"{e} {q}" for e in ents]
        # 并发：耗时是 max 而非 sum，这是本方案相对 loop 的核心优势
        with ThreadPoolExecutor(max_workers=min(len(subs), 5)) as ex:
            for sr in ex.map(lambda s: r.retrieve(s), subs):
                passages.extend(sr.passages)
        passages = _dedup(passages)

    return _answer(passages, q), {
        "hops": 1, "llm_calls": 1, "cov": res.term_coverage, "subs": subs,
        "cov_final": _final_coverage(q, passages),
    }


def arm_suggest3(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    """建议3：loop agent（gate 触发 + planner 分解 + MAX_HOP 上限）。"""
    res = r.retrieve(q)
    passages = list(res.passages)
    subs: list[str] = []
    llm_calls, hops = 1, 1          # llm_calls 含最后那次 summary

    for _ in range(MAX_HOP - 1):
        insuf, _cov, _missing = rag_ans.is_evidence_insufficient(q, passages)
        if not insuf:
            break                   # gate 未触发 → 简单题零额外成本
        block, _ = build_evidence_block(passages)
        llm_calls += 1
        try:
            raw = _llm([
                {"role": "system", "content": _PLANNER_SYS},
                {"role": "user", "content": f"{block}\n\n问题：{q}"},
            ])
            m = re.search(r"\{.*\}", raw, re.S)
            plan = json.loads(m.group(0)) if m else {}
        except Exception as e:
            print(f"      [planner] 失败，停止迭代: {type(e).__name__}")
            break
        if plan.get("enough") or not plan.get("next_query"):
            break
        nq = str(plan["next_query"]).strip()
        if nq in subs:              # planner 原地打转，别白烧一跳
            break
        subs.append(nq)
        hops += 1
        passages = _dedup(passages + list(r.retrieve(nq).passages))

    return _answer(passages, q), {
        "hops": hops, "llm_calls": llm_calls, "cov": res.term_coverage,
        "subs": subs,
        "cov_final": _final_coverage(q, passages),
    }


def arm_agentloop(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    """生产实装的五角色 Agent Loop（`src/pipeline/agent_loop.py`）。

    与 `suggest3` 的关键差异——也正是 suggest3 准确率零增益的根因：

      ① **证据蒸馏**。suggest3 每跳把 passages 原样 `_dedup` 累加，
         context 是 O(跳数 × 8000 字)，撑爆 `build_evidence_block`
         的预算后触发淘汰。本臂每跳只留一句蒸馏后的事实
         （`KnowledgeState`），context 降到 O(跳数 × 一句话)。
      ② **结构化状态**。suggest3 的 planner 每跳重新读全部证据来判断
         "够不够"；本臂维护 q/a 槽位，缺什么一目了然。
      ③ **grounded 判定**。planner 凭参数记忆填的答案不算数，
         必须有检索来源才置信（否则 loop 会在幻觉上提前终止）。

    ⚠️ 作答环节刻意复用 `_answer()`，与其余三臂**完全一致**：
    同一个 summary prompt、同一个 `build_evidence_block`、同一个
    `max_tokens`。这样三臂之差就被隔离在**证据收集**这一个变量上，
    否则准确率差异无法归因（可能只是 prompt 更长导致的）。
    """
    from src.pipeline.agent_loop import AgentLoop
    from src.pipeline.budget import Budget

    def _retrieve(sub_q: str, top_k: int = 5):
        # route_query 传原始子问题：路由要看的是"这一跳在问什么"
        return list(r.retrieve(sub_q, route_query=sub_q).passages)[:top_k]

    res = r.retrieve(q)

    # ════════════════════════════════════════════════════════════════════
    # 逐跳 marginal gain 埋点
    # ════════════════════════════════════════════════════════════════════
    # 记录**每一跳结束时的知识状态**，评测末尾据此算出
    # "第 k 跳把这题从错变对了吗"。这是决定 `AGENT_LOOP_MAX_HOPS`
    # 该取几的唯一依据 —— 当前的 3 是拍的，没有数据支撑。
    #
    # 为什么必须在**跑的过程中**采集、而不能事后补：
    # 判定"第 k 跳有没有贡献"需要拿到第 k 跳时的中间状态，
    # 跑完只剩最终答案，中间态已经丢了。补做等于重跑一遍
    # （单轮 4 小时），所以这个埋点必须先于评测落地。
    hop_snaps: list[dict] = []
    # 深读（visit）的可观测。
    #
    # ⚠️ 为什么必须显式收：`stats.actions` 只记动作**种类**，
    # 而"深读了哪个页面、成功没成功"只在 `_emit` 里。此前 `_on_event`
    # 只认 `loop_hop`，其余事件被静默丢弃 —— 于是日志里 visit 相关的行
    # 一次都不出现，我 grep 出 0 时差点以为 visit 从没被选中过
    # （实际 25 跳里有 14 跳是 visit）。**"查不到"和"没发生"是两件事**，
    # 而只有前者会让人做出错误判断。
    visit_log: list[str] = []

    def _on_event(kind: str, title: str, detail: str = "") -> None:
        if kind == "loop_hop":
            hop_snaps.append({"n": len(hop_snaps) + 1, "query": detail})
        elif kind.startswith("loop_visit"):
            # 去掉 "loop_visit" 前缀：ok / failed / empty / ""（发起）
            visit_log.append(f"{kind[10:].lstrip('_') or 'start'}:{detail[:60]}")

    loop = AgentLoop(
        _retrieve,
        # ⚠️ 预算必须与生产**同源**，不能在这里另设一套。
        #
        # 这里原先写死 `max_llm_calls=12` 且用独立的 `MAX_HOP`，
        # 结果是：改了 `config.AGENT_LOOP_MAX_HOPS` 评测却照旧跑老配置，
        # 测出来的数字和线上行为对不上，而且**改动看起来没效果**。
        # 评测的唯一价值是预测生产表现，任何"评测专属参数"都在削弱它。
        #
        # 唯一保留的差异是墙钟（评测不需要保交互延迟），
        # 且这个差异只会让评测更宽松、不会掩盖跳数/调用数的影响。
        budget=Budget(max_llm_calls=config.AGENT_LOOP_MAX_LLM_CALLS,
                      max_seconds=LOOP_MAX_SECONDS),
        max_hops=config.AGENT_LOOP_MAX_HOPS,
        on_event=_on_event,
    )
    try:
        state, stats = loop.run(q, seed_passages=list(res.passages))
    except Exception as e:
        print(f"      [agentloop] 失败，降级为 baseline: {type(e).__name__}: "
              f"{str(e)[:60]}")
        return _answer(res.passages, q), {
            "hops": 1, "llm_calls": 1, "cov": res.term_coverage, "subs": [],
            "hop_facts": [],
            "cov_final": _final_coverage(q, res.passages),
        }

    # 证据 = 蒸馏出的推理链 + loop 保留的原始段落。
    # 两者都要：推理链是压缩后的结论（省 token、跨跳可读），
    # 原始段落供作答模型标注引用编号。
    passages = state.kept_passages or list(res.passages)
    block, _ = build_evidence_block(passages)
    if state.trajectory:
        block = ("<reasoning_trace>\n"
                 "以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
                 "仅为模型推测，不可直接采信。\n"
                 f"{state.as_trajectory_text()}\n</reasoning_trace>\n\n") + block
    text = _answer_with_block(block, q)

    # 每跳蒸馏出的事实（按跳序）。判分时用它算 marginal gain：
    # 若 gold 首次出现在第 k 跳的事实里，就说明第 k 跳是**决定性**的。
    # 这比"最终答对没"信息量大得多 —— 它能直接告出 max_hops 该取几。
    hop_facts = [
        {"n": i, "question": h.question, "answer": h.answer,
         "grounded": h.grounded, "source": h.source}
        for i, h in enumerate(state.trajectory, 1)
    ]
    return text, {
        "hops": stats.hops + 1,               # +1 对齐 baseline 的首跳口径
        "llm_calls": stats.llm_calls + 1,     # +1 = 最后那次 summary
        "cov": res.term_coverage,
        # 作答时真正用到的证据的覆盖率 —— 唯一随臂变化的覆盖率口径，
        # 见 `_final_coverage` 的说明。
        "cov_final": _final_coverage(q, passages),
        "subs": stats.sub_queries,
        "hop_facts": hop_facts,
        "stop_reason": stats.stop_reason,
        "ops": stats.ops,
        # 每跳的动作种类。没有它就无法回答"visit 有没有被选中、
        # 选中后有没有带来正确答案"—— 动作空间扩容的效果会变成黑盒。
        "actions": stats.actions,
        # 深读明细（发起 / 成功 / 失败 / 空）。见 `_on_event` 的说明。
        "visits": visit_log,
    }


def arm_agentloop_notrace(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    """与 `agentloop` **完全相同**，只去掉 `<reasoning_trace>` 前置块。

    ════════════════════════════════════════════════════════════════════
    这个 arm 存在的唯一目的：定位 47% 弃答率的归因
    ════════════════════════════════════════════════════════════════════
    v14（BCZ 150 三臂）测出一个反直觉的结果：agentloop 拿到了**更好**的
    证据（cov_final 0.414 vs baseline 0.378），**却更不敢作答**：

        弃答率   baseline 25%  →  agentloop 47%
        其中     空答案 9 + 显式「无法确定」62（baseline 是 12 + 25）

    也就是说多跳的增益全被弃答吃掉了 —— 这才是 loop 不涨分的真正瓶颈，
    而此前四次「让 loop 多产出事实」的尝试全都修错了地方。

    排查过程排除了另外两个候选（都是实测证伪，不是推测）：

      ① **不是证据被换坏了**。按「loop 是否替换了证据」分层后，
         两层的弃答差几乎一样：
             证据被替换 (n=37)  AL 46% vs BL 22%
             证据=种子兜底(n=111) AL 47% vs BL 25%
         证据相同的那 111 题上差距依然是 +22pp —— 与证据无关。
         7 个「baseline 答对、agentloop 弃答」的纯损失样本
         (BCZ-001/133/237/269/185/107/275) **全部**是证据完全相同。

      ② **不是 trajectory 里的 UNKNOWN 行**。隔离实验（证据固定，
         只切换是否渲染 `<a2>unkown</a2>`）n=6：有 2/6、去掉 2/6，
         零差异。此前我以为「模型看到未解出的槽位就认怂」，实测不成立。

    排除后只剩下一个变量：`<reasoning_trace>` 块本身。它是 agentloop 与
    其余三臂在**作答环节**唯一的差异（见 `arm_agentloop` 与
    docstring 里那句"作答环节刻意复用 `_answer()`，与其余三臂完全一致"
    —— 这句话其实已经被那个前置块破坏了）。单题 n=10 的隔离实验测到
    4/10 vs 3/10，方向一致但样本太小，无法据此下结论。

    所以需要这个 arm：与 agentloop **同一套** loop、同一份证据、
    同一个 summary prompt，只差那个前置块。它和 agentloop 的差值就是
    该块的因果效应，不掺任何其他变量。

    ⚠️ 注意它**不是**一个候选方案。即使证实前置块有害，也不能简单删掉
    —— 那个块承担着"标注哪些结论未经核实"的防幻觉职责
    （见 `KnowledgeState.as_trajectory_text`）。证实之后要改的是块的
    **措辞**，而不是把它整个拿掉。
    """
    from src.pipeline.agent_loop import AgentLoop
    from src.pipeline.budget import Budget

    def _retrieve(sub_q: str, top_k: int = 5):
        return list(r.retrieve(sub_q, route_query=sub_q).passages)[:top_k]

    res = r.retrieve(q)
    loop = AgentLoop(
        _retrieve,
        budget=Budget(max_llm_calls=config.AGENT_LOOP_MAX_LLM_CALLS,
                      max_seconds=LOOP_MAX_SECONDS),
        max_hops=config.AGENT_LOOP_MAX_HOPS,
    )
    try:
        state, stats = loop.run(q, seed_passages=list(res.passages))
    except Exception as e:
        print(f"      [notrace] 失败，降级为 baseline: {type(e).__name__}: "
              f"{str(e)[:60]}")
        return _answer(res.passages, q), {
            "hops": 1, "llm_calls": 1, "cov": res.term_coverage, "subs": [],
            "hop_facts": [], "cov_final": _final_coverage(q, res.passages),
        }

    # ⚠️ 与 arm_agentloop 的唯一差异就在这里：不拼 <reasoning_trace>。
    passages = state.kept_passages or list(res.passages)
    block, _ = build_evidence_block(passages)
    text = _answer_with_block(block, q)

    return text, {
        "hops": stats.hops + 1,
        "llm_calls": stats.llm_calls + 1,
        "cov": res.term_coverage,
        "cov_final": _final_coverage(q, passages),
        "subs": stats.sub_queries,
        "hop_facts": [
            {"n": i, "question": h.question, "answer": h.answer,
             "grounded": h.grounded, "source": h.source}
            for i, h in enumerate(state.trajectory, 1)
        ],
        "stop_reason": stats.stop_reason,
        "ops": stats.ops,
        "actions": stats.actions,
        "visits": [],
    }


ARMS = {"baseline": arm_baseline, "suggest1": arm_suggest1,
        "suggest3": arm_suggest3, "agentloop": arm_agentloop,
        "agentloop_notrace": arm_agentloop_notrace}


def main() -> int:
    global LLM_TIMEOUT, _CUR_MAX_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="both", choices=["gaia", "bcz", "both"])
    ap.add_argument("--arms", default="baseline,suggest1,suggest3")
    ap.add_argument("--limit", type=int, default=15, help="每个数据集取几题")
    ap.add_argument("--levels", default="1,2,3", help="GAIA level 过滤")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="evals/out/eval_result.json")
    ap.add_argument("--llm-timeout", type=float, default=LLM_TIMEOUT,
                    help="单次 LLM 调用墙钟上限（秒）")
    ap.add_argument("--max-tokens", type=int, default=4000,
                    help="summary 输出上限（仅评测用，控制单题耗时）。"
                         "⚠️ 不要低于 4000，见 main() 内的说明")
    args = ap.parse_args()

    LLM_TIMEOUT = args.llm_timeout

    # ════════════════════════════════════════════════════════════════════
    # 限制 summary 的输出长度（评测吞吐需要，不是在调优生产参数）
    # ════════════════════════════════════════════════════════════════════
    # 动机：实测 LLM 延迟由**输出**长度主导（输入 200 / 2000 / 6000 字时
    # 分别 3.8s / 1.9s / 1.7s，几乎无关），而生产 prompt 会让模型写出带
    # 引用标注 + 追问推荐的长段落，BrowseComp-ZH 的长题干下实测单次可以
    # 卡到 444s，一题就把整晚预算烧光。判分只看标准答案是否出现，
    # 短答案完全够用。各 arm 用同一套限制，不影响相对比较。
    #
    # ⚠️⚠️ 但这个值**不能设太小**，否则会静默污染评测结果：
    #
    #   `summary` 挂的 deepseek-v4-flash 是**推理模型**，思维链走
    #   `reasoning_content`，而 `max_tokens` 是 reasoning + content 的
    #   **共同**预算。难题上思维链会先把预算吃光：
    #
    #       max_tokens=600  → reasoning_tokens=600, content=''
    #                         finish_reason='length'   ← 空答案！
    #       max_tokens=1200 → content 424 字  ✅
    #       max_tokens=4000 → content 339 字  ✅
    #
    #   空答案会被 `judge()` 判为**答错**，而不是"没算出来"。后果是
    #   **越难的题越容易被静默判负**，且难题恰好是多跳 arm 的主战场
    #   —— 这会系统性地低估 loop 的收益，且低估幅度随题目难度递增。
    #   任何用 max_tokens<1200 跑出的历史数字都不可信。
    #
    # 【为什么默认值从 6000 下调回 4000】
    #
    # ⚠️ 6000 当初的依据是"放大重试很贵，一次给够比事后补救便宜"：
    #     18 次采样里 17 次顶到 2500 上限，会触发 17 次放大重试。
    # 但**放大重试已被实测推翻并移除**（见 llm_client"抑制推理重试"），
    # 这个依据随之失效。而给大预算的代价是实打实的：
    #
    #     summary max_tokens=6000 → 70.3s, 输出 25 字
    #     summary max_tokens=2500 → 39.1s, 输出 27 字   ← 快 1.8 倍
    #
    # 两者**质量完全相同**（都靠回收思维链产出、字数相当），
    # 差别只是"思维链写得更长"。这与已反复确认的规律一致：
    # **思维链长度跟随预算，而非题目难度** —— 预算给多少就写多少。
    #
    # 证据含答案时两者正确率也相同（各 3/3，耗时 14.4s vs 11.6s）。
    # 所以大预算只买到更长的思维链，买不到更好的答案。
    #
    # 仍保留 4000 的下限硬校验：`max_tokens < 1200` 会让思维链吃光预算
    # 而返回空答案，被 `judge()` 判为答错 —— 那是真正会污染结论的错误。
    # 4000 是"够用且不浪费"的取值：既高于 2500 的实测吃光线，
    # 又不至于像 6000 那样把耗时翻倍。
    MIN_SAFE_MAX_TOKENS = 4000
    if args.max_tokens < MIN_SAFE_MAX_TOKENS:
        print(f"[eval] ⚠️ max_tokens={args.max_tokens} 过低（推理模型的思维链"
              f"会吃光预算导致空答案，进而被判错）。已自动抬到 "
              f"{MIN_SAFE_MAX_TOKENS}。")
        args.max_tokens = MIN_SAFE_MAX_TOKENS
    override_stage("summary", extra={"max_tokens": args.max_tokens})
    _CUR_MAX_TOKENS = args.max_tokens
    print(f"[eval] summary max_tokens={args.max_tokens}（仅评测用，"
          f"生产配置不变）")

    rnd = random.Random(args.seed)
    cases: list[Case] = []
    if args.dataset in ("gaia", "both"):
        g = load_gaia(levels=tuple(args.levels.split(",")))
        rnd.shuffle(g)
        cases += g[:args.limit]
    if args.dataset in ("bcz", "both"):
        b = load_bcz()
        rnd.shuffle(b)
        cases += b[:args.limit]

    # 关掉 L1/L3 读取：否则前一个 arm 的答案会经缓存/历史喂给后一个 arm，
    # 三臂就不再是独立对照（实测 L1 命中会直接 0ms 白拿上一 arm 的答案）。
    r = LayeredRetriever(qa_cache=None, enable_l3=False)
    print(f"[eval] {len(cases)} 题 | arms={args.arms} | MAX_HOP={MAX_HOP}")
    print("[eval] 已禁用 L1/L3（避免 arm 之间通过缓存互相污染）")
    r.warmup(verbose=False)

    arm_names = [a for a in args.arms.split(",") if a in ARMS]
    rows: list[dict] = []

    # ════════════════════════════════════════════════════════════════════
    # 连续失败熔断
    # ════════════════════════════════════════════════════════════════════
    # ⚠️ 这是被一次真实事故逼出来的：LLM 账户余额耗尽（402），
    # 从第 4 题起 441/450 次调用全部失败，可评测**照跑了 2 小时**、
    # 写出 138KB 结果文件、报表打印「三臂各 1%」—— 没有任何一处
    # 提示 98% 的调用失败了。差一点就把这个数字当成
    # 「BrowseComp-zh 上 loop 无效」的结论。
    #
    # 【为什么必须熔断而不是只在末尾告警】
    # 末尾告警救不回已经烧掉的 2 小时墙钟；而 402/401/配额类错误
    # 是**不会自愈**的（与网络抖动不同），继续跑纯属浪费。
    #
    # 【为什么阈值取"连续"而非"累计"】
    # 网络抖动是零散的，基建故障是连续的。用连续计数才能把两者分开：
    # 一次成功就清零，因此只有真正持续性的故障才会触发。
    consec_fail = 0
    FAIL_FAST_N = int(os.getenv("EVAL_FAIL_FAST_N", "12"))

    for n, c in enumerate(cases, 1):
        print(f"\n{'='*88}\n[{n}/{len(cases)}] {c.cid} (L{c.level}) "
              f"{c.question[:70]}…\n  gold: {c.answer}")
        for a in arm_names:
            t0 = time.perf_counter()
            try:
                text, meta = ARMS[a](r, c.question)
            except Exception as e:
                # 超时单独标记：它不是"答错"，而是"没算出来"。
                # 把两者混在一起会让准确率失真。
                kind = "⏱ 超时" if isinstance(e, TimeoutError) else "💥"
                print(f"  {a:<9} {kind} {type(e).__name__}: {str(e)[:60]}")
                rows.append({"cid": c.cid, "src": c.source, "level": c.level,
                             "arm": a, "ok": False, "ms": 0.0,
                             "timeout": isinstance(e, TimeoutError),
                             "err": str(e)[:200]})
                consec_fail += 1
                if consec_fail >= FAIL_FAST_N:
                    print(f"\n{'='*88}")
                    print(f"🛑 连续 {consec_fail} 次调用失败，判定为基建故障，"
                          f"提前终止。")
                    print(f"   最后一条错误：{str(e)[:180]}")
                    print("   继续跑只会烧墙钟且产出不可信的数字"
                          "（余额/鉴权类错误不会自愈）。")
                    print(f"   已完成 {n-1}/{len(cases)} 题，"
                          f"明细仍会写入以便排查。")
                    print(f"{'='*88}")
                    outp = Path(args.out)
                    outp.parent.mkdir(parents=True, exist_ok=True)
                    outp.write_text(json.dumps(rows, ensure_ascii=False,
                                               indent=1))
                    _report(rows, arm_names)
                    return 2
                continue
            consec_fail = 0     # 一次成功就清零：只熔断**持续性**故障
            dt = (time.perf_counter() - t0) * 1000
            # 空答案单独标记：它是**基建故障**（如 max_tokens 被推理链吃光、
            # 上游截断），不是模型答错。混进准确率会让难题被静默判负，
            # 而难题恰好是多跳 arm 的主战场 —— 必须能一眼看见。
            blank = not (text or "").strip()
            # 同时记录两套判分口径。
            #
            # 【为什么两套都要存】
            # 宽松口径（历史）对短数字 gold 假阳性极高，且偏差**系统性
            # 偏向答得长的一方**；严格口径先剥引用标注、优先用抽取出的
            # 短答案、并排除明确拒答。两个数字放在一起才能看出结论是否
            # 稳健 —— 若两套口径给出相反结论，那说明之前所有基于宽松
            # 判分的数字都得作废，而不是二选一拍脑袋。
            ok_loose = False if blank else judge(text, c.answer)
            ok_strict = False if blank else judge(text, c.answer, strict=True)
            ok = ok_strict          # 主口径用严格
            short = extract_final_answer(text or "")
            rows.append({"cid": c.cid, "src": c.source, "level": c.level,
                         "arm": a, "ok": ok,
                         "ok_loose": ok_loose, "ok_strict": ok_strict,
                         "final_answer": short,
                         "ms": dt, "blank": blank,
                         "hops": meta["hops"], "llm": meta["llm_calls"],
                         "cov": meta["cov"], "subs": meta["subs"],
                         "cov_final": meta.get("cov_final", -1.0),
                         "visits": meta.get("visits", []),
                         "hop_facts": meta.get("hop_facts", []),
                         "actions": meta.get("actions", []),
                         "stop_reason": meta.get("stop_reason", ""),
                         "ops": meta.get("ops", []),
                         "gold": c.answer,
                         # ⚠️ 不能再截到 400 字：短答案在**末尾**，
                         # 截断会把 `Answer:` 行连带切掉，
                         # 让严格判分退化成全文匹配。
                         "answer": text[:2000]})
            extra = f" subs={meta['subs'][:2]}" if meta["subs"] else ""
            # 两套口径不一致时标出来 —— 这是最需要人工看一眼的样本
            if blank:
                mark = "⬛空"
            elif ok_strict and ok_loose:
                mark = "✅"
            elif ok_loose and not ok_strict:
                mark = "🟡宽松才对"   # 疑似假阳性
            elif ok_strict and not ok_loose:
                mark = "🔵严格才对"   # 罕见：抽取救回了
            else:
                mark = "❌"
            print(f"  {a:<9} {mark}  {dt:7.0f}ms  "
                  f"cov={meta['cov']:.2f}"
                  # cov_final 才是随臂变化的量（cov 三臂恒等），
                  # 两个并排才能看出“多跳把证据找得更全了没”。
                  f"→{meta.get('cov_final', -1):.2f} "
                  f"hops={meta['hops']} "
                  f"llm={meta['llm_calls']}{extra}")
            if meta.get("visits"):
                print(f"      深读 {len(meta['visits'])} 次: "
                      f"{'; '.join(meta['visits'][:3])}")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    _report(rows, arm_names)
    print(f"\n明细已存 {outp}")
    return 0


def _report(rows: list[dict], arm_names: list[str]) -> None:
    def agg(sel: list[dict]) -> str:
        if not sel:
            return f"{'—':>16}"
        ok = sum(1 for x in sel if x["ok"])
        return f"{ok}/{len(sel)} ({ok/len(sel)*100:.0f}%)".rjust(16)

    # ════════════════════════════════════════════════════════════════════
    # 调用失败体检 —— 必须放在准确率**之前**打印
    # ════════════════════════════════════════════════════════════════════
    # 顺序不是排版问题：失败的调用会被记成 ok=False，和「答错」
    # 混在同一个分母里。一旦失败率不低，下面那张准确率表就是**假的**，
    # 必须先看见这一条再看数字。
    #
    # 真实事故：LLM 余额耗尽后 441/450 次调用失败，报表却平静地
    # 打印「三臂各 1%」，看起来像一个可以解读的结论。
    errs = [x for x in rows if x.get("err")]
    if errs:
        rate = len(errs) / max(len(rows), 1)
        print(f"\n\n{'='*88}")
        print(f"⛔ 检出 {len(errs)}/{len(rows)} 次**调用失败**"
              f"（占 {rate:.0%}）—— 这不是答错，是没跑成。")
        kinds = collections.Counter(
            (x["err"] or "").split(":")[0][:60] for x in errs)
        for k, v in kinds.most_common(4):
            print(f"     {v:5}  {k}")
        by_arm = collections.Counter(x["arm"] for x in errs)
        print(f"   分布：{dict(by_arm)}")
        if rate > 0.05:
            print("   ⚠️⚠️ 失败率 >5%，**下面的准确率不可信**："
                  "失败被记成 ok=False，\n"
                  "        与「答错」混在同一个分母里。修掉再看数。")
        print(f"{'='*88}")

    print(f"\n\n{'='*88}\n准确率（严格口径为主，宽松口径对照）\n{'='*88}")
    print(f"{'arm':<10}{'严格':>14}{'宽松':>14}{'疑似假阳性':>12}"
          f"{'GAIA':>14}{'空答案':>10}")
    for a in arm_names:
        sel = [x for x in rows if x["arm"] == a]
        # 空答案率与准确率**并列**展示：它是数据可信度的开关。
        # 历史教训：ev_final.json 两臂都是 32.50%，看起来干净可比，
        # 实际 22% 的分母是基建故障（推理链吃光 max_tokens 返回空串）。
        # 这种污染在聚合准确率里完全隐形，潜伏了 20 天。
        nb = sum(1 for x in sel if x.get("blank"))
        blank_s = f"{nb}({nb/len(sel)*100:.0f}%)" if sel else "—"
        ns = sum(1 for x in sel if x.get("ok_strict"))
        nl = sum(1 for x in sel if x.get("ok_loose"))
        # 宽松判对但严格判错 = 靠正文里蹦出的孤立数字/引用号蒙中
        fp = sum(1 for x in sel
                 if x.get("ok_loose") and not x.get("ok_strict"))
        n = len(sel) or 1
        print(f"{a:<10}"
              f"{f'{ns}/{n} ({ns/n*100:.0f}%)':>14}"
              f"{f'{nl}/{n} ({nl/n*100:.0f}%)':>14}"
              f"{fp:>12}"
              f"{agg([x for x in sel if x['src']=='gaia'])[:14].rjust(14)}"
              f"{blank_s:>10}")

    # 两套口径的分歧体检。
    #
    # 【为什么这一栏比准确率本身更重要】
    # 宽松口径的假阳性**不是随机噪声**，而是系统性偏向"答得长"的一方 ——
    # 证据越多、行文越长，正文里蹦出一个孤立数字的概率越高。
    # 多跳 arm 恰好答得最长，于是会凭空拿到更高的分。
    # 实测真实案例：GAIA-062 gold='6'，回答开头写着"**无法回答**"，
    # 却因句尾引用标注 `[6]` 判对。
    div = [x for x in rows if x.get("ok_loose") and not x.get("ok_strict")]
    if div:
        print(f"\n🟡 {len(div)}/{len(rows)} 次**宽松判对但严格判错**"
              f"（疑似靠孤立数字/引用号蒙中）")
        byarm = collections.Counter(x["arm"] for x in div)
        print(f"   分布：{dict(byarm)}")
        print(f"   样例：{[(x['cid'], x['gold']) for x in div[:6]]}")
        print("   ⚠️ 若各臂分布不均，说明宽松口径在**系统性偏袒**某一臂，"
              "该臂的历史数字都偏高。")
    rev = [x for x in rows if x.get("ok_strict") and not x.get("ok_loose")]
    if rev:
        print(f"\n🔵 {len(rev)} 次严格判对但宽松判错（抽取短答案救回）："
              f"{[x['cid'] for x in rev[:6]]}")
    nshort = sum(1 for x in rows if x.get("final_answer"))
    print(f"\n📋 能抽到 `Answer:` 短答案的回答：{nshort}/{len(rows)} "
          f"({nshort/max(len(rows),1)*100:.0f}%)")
    if nshort < len(rows) * 0.7:
        print("   ⚠️ 占比偏低 → 严格判分大量退回全文口径，"
              "两套口径的差异会被低估。检查 _ANSWER_FORMAT_HINT 是否生效。")

    # 空答案体检：空答案是基建故障而非模型答错，一旦占比不低，
    # 上面那张准确率表就**不可信**（难题被系统性判负），必须先修再看数。
    blanks = [x for x in rows if x.get("blank")]
    if blanks:
        print(f"\n⚠️⚠️ 检出 {len(blanks)}/{len(rows)} 次**空答案**"
              f"（占 {len(blanks)/len(rows)*100:.0f}%）——"
              f"这是基建故障，不是模型答错。")
        by_arm: dict[str, int] = {}
        for x in blanks:
            by_arm[x["arm"]] = by_arm.get(x["arm"], 0) + 1
        print(f"   分布：{by_arm}")
        print("   最常见原因：max_tokens 被推理模型的思维链吃光"
              "（reasoning + content 共享同一预算）。")
        print("   ⚠️ 空答案会被判为答错，且**越难的题越容易中招**，"
              "会系统性低估多跳 arm 的收益。修掉后再看上面的准确率。")

    # ════════════════════════════════════════════════════════════════════
    # 逐跳边际收益（marginal gain）
    # ════════════════════════════════════════════════════════════════════
    # 回答的是"第 k 跳值不值得跑"，而准确率表只能回答"整体好没好"。
    # 判据：gold 首次出现在第 k 跳蒸馏出的事实里 → 第 k 跳是决定性的。
    #
    # 这张表是 `AGENT_LOOP_MAX_HOPS` 的唯一定量依据。若第 3 跳的
    # 决定性次数为 0，就该把上限降到 2 —— 省下 1/3 的调用和延迟，
    # 准确率不掉。反之若第 3 跳仍在贡献，就该考虑放宽。
    loop_rows = [x for x in rows if x.get("hop_facts")]
    if loop_rows:
        from evals.datasets import judge as _judge
        decisive: dict[int, int] = {}
        contributed: dict[int, int] = {}
        for x in loop_rows:
            gold = x.get("gold", "")
            found_at = None
            for hf in x["hop_facts"]:
                n = hf["n"]
                contributed[n] = contributed.get(n, 0) + (
                    1 if hf.get("grounded") else 0)
                if found_at is None and gold and _judge(hf.get("answer", ""),
                                                        gold):
                    found_at = n
            if found_at:
                decisive[found_at] = decisive.get(found_at, 0) + 1

        print(f"\n{'='*88}\n逐跳边际收益（决定 AGENT_LOOP_MAX_HOPS 该取几）\n{'='*88}")
        print(f"{'跳':>4}{'该跳拿到 gold 的题数':>24}{'该跳产出 grounded 事实':>26}")
        maxn = max([hf["n"] for x in loop_rows for hf in x["hop_facts"]],
                   default=0)
        for n in range(1, maxn + 1):
            print(f"{n:>4}{decisive.get(n, 0):>24}{contributed.get(n, 0):>26}")
        tail = [n for n in range(2, maxn + 1) if decisive.get(n, 0) == 0]
        if tail:
            print(f"\n💡 第 {tail} 跳**一次都没有**首次拿到 gold —— "
                  f"考虑把 AGENT_LOOP_MAX_HOPS 降到 {min(tail) - 1}，"
                  f"可省下这些跳的调用与延迟且准确率不掉。")

        stops: dict[str, int] = {}
        for x in loop_rows:
            k = x.get("stop_reason") or "?"
            stops[k] = stops.get(k, 0) + 1
        print(f"\n停止原因分布：{stops}")
        print("   （max_hops 占比高 = 预算耗尽而非自然收敛，"
              "说明 loop 常常没能自己判断'够了'）")

    # ════════════════════════════════════════════════════════════════════
    # 覆盖率增益：多跳到底有没有把证据找得更全
    # ════════════════════════════════════════════════════════════════════
    # 这张表存在的理由，见 `_final_coverage` 的 docstring：`cov` 是**第一跳**
    # 的覆盖率，三臂在构造上恒等（实测 29/29 题完全相同），拿它做臂间比较
    # 是无效的。`cov_final` 量的是**最终喂给作答模型**的证据，才随臂变化。
    #
    # 这是唯一能把"loop 有没有干成它该干的事"和"最终答对没"分开看的指标：
    #   * cov_final 上去了、准确率没上去 → 证据找到了但没用好（作答/抽取问题）
    #   * cov_final 也没上去             → loop 压根没找到更多东西（检索问题）
    # 两种情况的下一步动作完全不同，混在一起看只会瞎猜。
    cf = [x for x in rows if x.get("cov_final", -1) >= 0]
    if cf:
        print(f"\n{'='*88}\n证据覆盖率：首跳 vs 最终（多跳有没有把证据找得更全）\n{'='*88}")
        print(f"{'arm':<10}{'首跳 cov':>12}{'最终 cov':>12}{'增益':>10}"
              f"{'变好':>8}{'变差':>8}")
        for a in arm_names:
            sel = [x for x in cf if x["arm"] == a]
            if not sel:
                continue
            c0 = statistics.mean([x["cov"] for x in sel])
            c1 = statistics.mean([x["cov_final"] for x in sel])
            up = sum(1 for x in sel if x["cov_final"] > x["cov"] + 1e-9)
            dn = sum(1 for x in sel if x["cov_final"] < x["cov"] - 1e-9)
            print(f"{a:<10}{c0:>12.3f}{c1:>12.3f}{c1-c0:>+10.3f}"
                  f"{up:>8}{dn:>8}")
        print("   ⚠️ 「变差」不一定是坏事：loop 会用蒸馏后的 kept_passages 替换"
              "原始段落，\n      段落更少但更准时覆盖率反而可能降。"
              "要和准确率一起看，单看这一列会误判。")

    # 深读（visit）效果归因。
    # 没有这张表，"动作空间扩到 visit" 的收益就是黑盒 —— 只能看到总分变了，
    # 不知道是不是 visit 带来的。
    vr = [x for x in rows if x.get("visits")]
    if vr:
        nv = sum(len(x["visits"]) for x in vr)
        okv = sum(1 for x in vr if x["ok"])
        nov = [x for x in rows if x["arm"] == "agentloop" and not x.get("visits")]
        okn = sum(1 for x in nov if x["ok"])
        print(f"\n{'='*88}\n深读（visit）效果\n{'='*88}")
        print(f"共 {nv} 次深读，分布在 {len(vr)} 题")
        print(f"  有深读的题: {okv}/{len(vr)} "
              f"({okv/len(vr)*100:.0f}%) 答对")
        if nov:
            print(f"  无深读的题: {okn}/{len(nov)} "
                  f"({okn/len(nov)*100:.0f}%) 答对")
        kinds = collections.Counter(
            v.split(":")[0] for x in vr for v in x["visits"])
        print(f"  深读结果分布: {dict(kinds)}")
        print("   ⚠️ 这两行**不能直接相减当作 visit 的因果效应**："
              "loop 只在证据不足时才选 visit，\n      "
              "所以「有深读的题」本身就更难，存在选择偏倚。")

    print(f"\n{'='*88}\nGAIA 按 Level\n{'='*88}")
    print(f"{'arm':<10}" + "".join(f"{'L'+l:>16}" for l in ("1", "2", "3")))
    for a in arm_names:
        sel = [x for x in rows if x["arm"] == a and x["src"] == "gaia"]
        print(f"{a:<10}" + "".join(
            agg([x for x in sel if x["level"] == l]) for l in ("1", "2", "3")))

    print(f"\n{'='*88}\n耗时 / 成本（仅统计正常完成的题）\n{'='*88}")
    print(f"{'arm':<10}{'中位':>11}{'均值':>11}{'P90':>11}"
          f"{'最差':>11}{'LLM/题':>10}{'跳/题':>9}{'超时':>7}")
    for a in arm_names:
        allrows = [x for x in rows if x["arm"] == a]
        sel = [x for x in allrows if x.get("ms")]
        n_to = sum(1 for x in allrows if x.get("timeout"))
        if not sel:
            continue
        ts = sorted(x["ms"] for x in sel)
        p90 = ts[min(int(len(ts) * 0.9), len(ts) - 1)]
        print(f"{a:<10}{statistics.median(ts):>9.0f}ms"
              f"{statistics.mean(ts):>9.0f}ms{p90:>9.0f}ms{max(ts):>9.0f}ms"
              f"{statistics.mean([x.get('llm',1) for x in sel]):>10.2f}"
              f"{statistics.mean([x.get('hops',1) for x in sel]):>9.2f}"
              f"{n_to:>7}")

    base = [x for x in rows if x["arm"] == "baseline"]
    if base and len(arm_names) > 1:
        print(f"\n{'='*88}\n相对 baseline 的逐题变化（谁修好了、谁弄坏了）\n{'='*88}")
        bmap = {x["cid"]: x["ok"] for x in base}
        for a in arm_names:
            if a == "baseline":
                continue
            sel = [x for x in rows if x["arm"] == a]
            fixed = [x["cid"] for x in sel if x["ok"] and not bmap.get(x["cid"])]
            broke = [x["cid"] for x in sel if not x["ok"] and bmap.get(x["cid"])]
            print(f"{a:<10} 修好 {len(fixed)} {fixed[:6]}  "
                  f"弄坏 {len(broke)} {broke[:6]}")


if __name__ == "__main__":
    raise SystemExit(main())
