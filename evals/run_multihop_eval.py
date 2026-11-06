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

⚠️⚠️⚠️ 读任何历史数字之前必须先看这一段 ⚠️⚠️⚠️
────────────────────────────────────────────────────────────────────
【v17 判定性实验：全量 BCZ 289 题 × 2 臂 × 2 轮 = 552 有效配对】

这是第一次在**足够样本量**上做的对照（MDE 1.8pp，达到设计目标；
此前 60 题量级的 MDE 是 4~9pp，根本读不出我们追的 2~4pp）。
失败率 2.4%（28/1156），且在题序上均匀散布、不随时间恶化 —— 数据可用。

结论一：**loop 不提升准确率。**

    严格准确率   第1轮   第2轮    均值
    baseline    14.6%  13.3%   13.9%
    agentloop   16.5%  13.5%   15.0%
    题内配对 McNemar: 赢 29 输 23 净 +6  n=52  p=0.488  MDE 1.8pp  读不出

    净差 +6 题（+1.1pp）落在 MDE 1.8pp 以内。这次**不能**再用
    "样本量不够"解释了：MDE 已经压到 1.8pp，若真有 ≥2pp 的效应，
    本实验有 80% 概率能看到它。所以真实效应量 **< 2pp**。

    ⚠️ 后续修掉判分 bug（`datasets.py` 的 `_GOLD_UNIT_TAIL` 与
    `_PUNCT` 漏中点）后用 `evals/rejudge.py` 离线重算，结论更强：
        baseline 14.8%   agentloop 14.6%
        McNemar 赢 26 输 26 净 **+0**  p=1.000
    也就是说 loop 原本那点微弱优势里有一部分是判分器给的，
    修完之后两臂**完全打平**。

结论二：**loop 唯一显著的效应是提高弃答率，且这个弃答是"聪明"的。**

    题内配对: agentloop 更弃答 102 / baseline 更弃答 41
              净 +61  n=143  p=3.5e-07  ✅ 高度显著（弃答率 +11.1pp）

    而这 102 次"loop 弃答但 baseline 作答"里，baseline 只答对 11 次
    —— **挡掉的 91/102（89%）本来也是错的**。
    也就是说 loop 是一个**高精度的"我不知道"检测器**：
    它牺牲 11 次正确回答，换掉了 91 次错误回答。

结论三：成本是 7 倍 LLM 调用、1.6 倍延迟。

    arm         llm均值  hops均值  耗时均值   P90    cov_final
    baseline     1.00    1.00    13.1s  29.2s   0.383
    agentloop    7.09    2.84    21.1s  44.3s   0.412

    注意 cov_final 0.412 > 0.383：loop **确实把证据找得更全了**，
    但这份增量证据没有转化成准确率。这是整个项目最关键的一个事实
    —— 瓶颈不在"证据够不够"，而在"拿到证据后能不能用对"。

【对"loop 有没有价值"的正确表述】
不能说"loop 无效"，也不能说"loop 提升了准确率"。准确的说法是：
在 BCZ 上，loop 把 7 倍算力换成了**校准能力**（知道自己不知道），
而非**能力上限**（答对更多题）。这在需要高可信度的场景（宁可不答
也不能答错）是真实价值；在追求准确率数字的场景则不划算。

⚠️⚠️ 结论三那句"瓶颈不在证据够不够"是**错的**，已被实测推翻
────────────────────────────────────────────────────────────────────
我曾据 cov_final 0.412>0.383 推断"瓶颈在拿到证据后能不能用对"，
并据此建议去查"证据够但答错"的样本。这个推断**没有依据**：
`cov_final` 量的是**实词覆盖率**（问题里的词有没有出现在段落里），
不是"段落里有没有答案"。两者可以毫无关系 —— BCZ 的题干本来就长，
多检索几段自然把题干里的词覆盖得更全，但**答案仍然不在里面**。

`evals/stage_attribution.py` 把失败拆到具体环节：

    arm          答对    C.抽取失败  B.推理失败   D.弃答   A.都没有gold
    baseline    13.9%    3.7%      0.0%     20.5%   61.9%
    agentloop   15.0%    3.6%      0.2%     30.1%   51.2%

`evals/probe_abucket.py` 重跑检索直接查 A 桶（40 题抽样）：

    A2 检索段落里**有** gold、模型没用上 :  4 (10%)
    A1 检索段落里**没有** gold（真没找到）: 36 (90%)

也就是说 **90% 的失败是真的没检索到答案**。
loop 已经把 A 桶从 61.9% 压到 51.2%（-10.7pp，这是它唯一的实质贡献），
但压下来的部分几乎全变成了**弃答**（+9.7pp）而非答对（+1.0pp）。

推理/抽取环节合计只占 3.8%，即使全部救回也不到 4pp。
所以正确的排序是：**检索召回（90%）≫ 弃答策略（30%）≫ 推理抽取（4%）**。

这条教训与前面那些是同一类：`cov_final` 是个**代理指标**，
我拿它当结论用了，而没去测它到底代不代表"证据里有答案"。
────────────────────────────────────────────────────────────────────

【历史结论重审：5 组对比 0 组显著】
    v14(150题)  agentloop − baseline    净 -2  n=18  p=0.815  读不出
    v14(150题)  suggest3  − baseline    净 +0  n=18  p=1.000  读不出
    v15(60题)   agentloop − baseline    净 +4  n=14  p=0.424  读不出
    v15(60题)   agentloop − notrace     净 +6  n=10  p=0.109  读不出
    v16(60题×3) agentloop − baseline    净 +1  n=21  p=1.000  读不出
    v17(289题×2)agentloop − baseline    净 +6  n=52  p=0.488  读不出

所有"提升了 X%"的历史结论都产生于把单轮点估计当成事实的年代。
新结论请一律走 `--repeat` + `evals/variance_report.py`，
并用 `evals/audit_claims.py` 对全部历史声明复核。
────────────────────────────────────────────────────────────────────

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

import contextvars
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.datasets import (  # noqa: E402
    Case, extract_final_answer, judge, load_bcz, load_gaia,
)
from src.configs import config  # noqa: E402
from src.configs.models_config import (  # noqa: E402
    OLLAMA_HOST, TOKENVERSE_API_KEY_ENV, TOKENVERSE_BASE_URL,
    get_stage_config, override_stage,
)
from src.configs.prompts import build_summary_system  # noqa: E402
from src.core import fault_injection as _fault_inject  # noqa: E402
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
    # 【必须显式传上下文】`submit()` 不会拷贝 contextvars —— 只有
    # `asyncio.to_thread` / `copy_context().run` 才会。若直接 submit，
    # 工作线程里 `fault_injection._ctx.get()` 会退回 default="unknown"，
    # 于是 by_arm 计数全丢（这是 2026-10-20 实测到的第 6 个缺陷的表现）。
    # 用 copy_context() 把主线程当前的臂绑定带进工作线程。
    _ctx_copy = contextvars.copy_context()
    fut = _LLM_POOL.submit(_ctx_copy.run, llm_chat, "summary", messages)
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
    「多跳检索轨迹」块，没法直接复用 `_answer(passages, q)`。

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
    # 决策空返后的「回退」可观测。
    #
    # 这是与 visit 完全同构的一次漏洞，值得记下：`_emit` 在 agent_loop
    # 里早就把 `loop_decide_empty*` 发出来了，但 `_on_event` 只认
    # `loop_hop` / `loop_visit`，其余事件**静默丢弃**。后果是日志与
    # 记录里 `grep` 出 0 次，而 0 次既可能是"没发生"，也可能是
    # "发生了但没记"——我此前正是据此断定这条回退路径从未被观测到。
    #
    # 【为什么要分开记 recover 与 dead_end】
    # 论文里"空返只是损失一回合、不是损失整题"的说法，其成立条件是
    # `_decide` 找得到**尚未检索过的**未解决子问题。找不到时循环照旧
    # 结束，此时空返是致命的。两种结局必须分开计数，否则"有退路"
    # 与"没退路"会被混成一个数字，而那正是需要区分的差别。
    recover_log: list[str] = []
    dead_end_n = 0

    def _on_event(kind: str, title: str, detail: str = "") -> None:
        nonlocal dead_end_n
        if kind == "loop_hop":
            hop_snaps.append({"n": len(hop_snaps) + 1, "query": detail})
        elif kind.startswith("loop_visit"):
            # 去掉 "loop_visit" 前缀：ok / failed / empty / ""（发起）
            visit_log.append(f"{kind[10:].lstrip('_') or 'start'}:{detail[:60]}")
        elif kind == "loop_decide_empty_recover":
            # 只记回退**目标**（就是接下来要检索的子问题），不记标题文案：
            # 文案是给人读的，不是接口，统计不该依赖它。
            recover_log.append(detail[:80])
        elif kind == "loop_decide_empty_dead_end":
            # 空返且无路可退 —— 这一跳是真的丢了。
            dead_end_n += 1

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
        # ⚠️⚠️ 这里的标签**不能用 XML 尖括号**（曾是 `<reasoning_trace>`）
        #
        # 【一个标签翻转了整条结论】
        # claude-opus-5 上实测：prompt 里出现 `<reasoning_trace>` 会
        # **确定性**返回空 content，且 `finish_reason='stop'`、
        # `reasoning_tokens=0` —— 既不是预算截断，也不是模型在思考后
        # 拒答，而是一看到这个标签就直接不输出。
        #
        # 隔离实验（3 题 × 6 变体 × 2 次，见 `evals/diag_claude_blank.py`）：
        #     ①旧标签+证据   12/12 空
        #     ③仅旧标签      12/12 空   ← 与证据内容无关，是标签本身
        #     ②无trace+证据  11/12 作答
        #     ⑤新标签+证据   11/12 作答（另 1 次是网络错误，重试即成功）
        #     ⑥仅新标签      12/12 作答
        #
        # 后果：agentloop 臂 blank 率 22.8%，而 baseline 臂 1.3%
        # （baseline 走 `_answer()`，根本不拼这个块，所以不受影响）。
        # 空答案被 `judge()` 判为答错，于是**只有 loop 臂被系统性扣分**，
        # McNemar 从 net=+29 (p=0.0001) 翻转成 net=-10 (p=0.2288)
        # —— 方向与待检验的"loop 有害"假设恰好一致，等于预先写好答案。
        #
        # 这与 ollama `num_ctx=4096` 那次是**同一类**错误：一个只作用于
        # loop 臂的技术缺陷，制造出"多跳推理有害"的假信号。
        #
        # 改用中文书名号后 blank 率降到 1.3%，与 baseline 齐平。
        # 语义内容一字未改，只换了定界符。其余 5 个远端模型的 blank 率
        # 本来就是 0.0%，不受此标签影响。
        block = ("【多跳检索轨迹】\n"
                 "以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
                 "仅为模型推测，不可直接采信。\n"
                 f"{state.as_trajectory_text()}\n【轨迹结束】\n\n") + block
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
        # 决策空返后的回退目标（每次一回）。空列表 = 没有发生过回退，
        # 与“发生过但没记”已不可混。
        "recoveries": recover_log,
        # 空返且确实无路可退的次数。它与 len(recoveries) 相加 =
        # 决策步空返的总次数，这是该路径唯一的完全口径。
        "dead_end": dead_end_n,
    }


def arm_agentloop_notrace(r: LayeredRetriever, q: str) -> tuple[str, dict]:
    """与 `agentloop` **完全相同**，只去掉「多跳检索轨迹」前置块。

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

    排除后只剩下一个变量：「多跳检索轨迹」块本身。它是 agentloop 与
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

    ════════════════════════════════════════════════════════════════════
    【v15 实测结果 + 用校准后 MDE 的重审】——我此前的解读有一半是错的
    ════════════════════════════════════════════════════════════════════
    v15（BCZ 60 题，同轮配对）剔除调用失败后：

        arm                 n    弃答率          严格准确率
        baseline           59   18.6%          22.0%
        agentloop          60   36.7%          30.0%
        agentloop_notrace  58   19.0%          19.0%

    我当时的结论是「trace 块让准确率从 19% 涨到 30%，所以它有用」。
    用题内配对 McNemar 重算后，这条**不成立**：

        准确率  agentloop vs notrace  赢 8 输 2 净 +6  n=10  p=0.109  ❌读不出
        弃答率  agentloop 更弃答 14 / notrace 更弃答 4  n=18  p=0.031  ✅站得住

    也就是说 trace 块**唯一被证实的效应是抬高弃答率**（+17.7pp），
    准确率那 11pp 在 n=10 的不一致样本上读不出（MDE 7.6pp）。
    我把"弃答率显著"和"准确率显著"混为一谈了 —— 前者有 18 个不一致样本，
    后者只有 10 个，两者的分辨力差一截。

    进一步查证 trace 弃答的代价没有想象中大：14 道「trace 弃答但
    notrace 作答」的题里，notrace 只答对 2 道。所以 trace 挡掉的
    12/14 本来也是错的 —— 它更像一个**偏保守但基本没杀错**的闸门。

    结论修正为：trace 块是一个**弃答闸门**，不是准确率增益来源。
    要不要保留取决于产品选择（宁可不答 vs 宁可答错），
    而**不能**再拿"它能提准确率"当理由。
    """
    from src.pipeline.agent_loop import AgentLoop
    from src.pipeline.budget import Budget

    def _retrieve(sub_q: str, top_k: int = 5):
        return list(r.retrieve(sub_q, route_query=sub_q).passages)[:top_k]

    res = r.retrieve(q)
    # 与 agentloop 臂保持同一口径的观测：若这里不接 `_on_event`，
    # notrace 臂的 `recoveries` / `dead_end` 会恒为 0。而"恒为 0"
    # 在表里与"该臂从不回退"无法区分 —— 正是本次要消灭的那类歧义。
    recover_log: list[str] = []
    dead_end_box = [0]

    def _on_event(kind: str, title: str, detail: str = "") -> None:
        if kind == "loop_decide_empty_recover":
            recover_log.append(detail[:80])
        elif kind == "loop_decide_empty_dead_end":
            dead_end_box[0] += 1

    loop = AgentLoop(
        _retrieve,
        budget=Budget(max_llm_calls=config.AGENT_LOOP_MAX_LLM_CALLS,
                      max_seconds=LOOP_MAX_SECONDS),
        max_hops=config.AGENT_LOOP_MAX_HOPS,
        on_event=_on_event,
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

    # ⚠️ 与 arm_agentloop 的唯一差异就在这里：不拼「多跳检索轨迹」块。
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
        # 同 agentloop 臂：无条件写出，缺失与为零不可混。
        "recoveries": recover_log,
        "dead_end": dead_end_box[0],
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
    # ⚠️ `--seed` 只控**抽题**（random.Random(seed).shuffle），
    # 管不了 LLM 的采样随机性。同 seed 重跑会拿到同一批题、
    # 但**不是**同一批答案。v14/v15 就是这样：60/60 题完全重叠，
    # agentloop 却从 22% 跑到 30%。要量化那部分抖动请用 --repeat。
    ap.add_argument("--repeat", type=int, default=1,
                    help="同一批题、同一份代码重复跑几轮（默认 1）。"
                         "≥3 时可用 evals/variance_report.py 算标准差与 MDE。"
                         "这是判断「某个改动到底有没有效果」的前提："
                         "不知道噪声有多大，就无法判断差值是不是信号。")
    ap.add_argument("--out", default="evals/out/eval_result.json")
    ap.add_argument("--llm-timeout", type=float, default=LLM_TIMEOUT,
                    help="单次 LLM 调用墙钟上限（秒）")
    ap.add_argument("--max-tokens", type=int, default=4000,
                    help="summary 输出上限（仅评测用，控制单题耗时）。"
                         "⚠️ 不要低于 4000，见 main() 内的说明")
    # ════════════════════════════════════════════════════════════════════
    # --model：把**全部** LLM stage 一次性切到同一个模型
    # ════════════════════════════════════════════════════════════════════
    # 【为什么需要它】此前所有结论（含唯一那条显著的 GAIA -22 题
    # p=0.0038）都只在 `deepseek-v4-pro` 一个模型上测过。
    # 这是最大的外部效度缺口：审稿人必然问「loop 有害，是 loop 的
    # 问题还是这个 model 不够强？」
    #
    # 【为什么必须一次切全部 7 个 stage，而不是只切 summary】
    # `docs/loop_agent_summary.md` §11.1 记过一次真实事故：
    # `planner`/`search_agent`/`verifier` 挂在一个 402 的供应商上，
    # 而 `baseline` 只用 `summary` 所以照常跑 —— 结论会变成
    # 「loop agent 一无是处」，**完全是假的**。
    # 只切 summary 会制造同构的偏差：loop 臂的 6 个决策 stage 仍停在
    # 旧模型上，两臂就不再是"只差一个变量"。
    ap.add_argument("--model", default="",
                    help="把全部 7 个 LLM stage 切到该模型。默认走 "
                         "TokenVerse；加 `ollama:` 前缀则走本地 ollama"
                         "（例：ollama:qwen3:4b-instruct-2507-q8_0）。"
                         "留空则用 models_config.py 的默认配置。")
    # ════════════════════════════════════════════════════════════════════
    # --local-think：把本地 ollama 的 `think` 从 False 翻成 True
    # ════════════════════════════════════════════════════════════════════
    # 【为什么必须做成显式开关，而不是按模型名判断】
    # 下面 ollama 分支的注释已经写明：按名字猜"这个模型思不思考"
    # 会在换模型时静默失效，而那正是要防的错误。但**不能**因此就把
    # `think=False` 焊死 —— 实测 `qwen3:4b`（原始版，非 instruct）
    # 与 `qwen3.5:4b` 的行为**恰好相反**：
    #
    #                     think=False              think=True
    #   预算占用          33%                      30%       （都安全）
    #   耗时             29~**792s**               22~50s    （差 15 倍）
    #   content          1702~**2041 字**（内联）   10~12 字
    #   末行             偶发损坏（见下）            全部正确
    #
    # `qwen3:4b` 对 `think=False` 的反应与别的思考模型不同：思维链
    # 不走 `thinking` 字段，而是**内联写进 content**（带 `<think>` 标签）。
    # 实测三题里有一题 content 达 2041 字，越过 run_multihop_eval.py:1110
    # 的 2000 字入库截断线，末行被切成
    #     '<答案>`”，所以输出应该以这个开始。'
    # —— 而短答案在**末尾**，截断恰好把 `Answer:` 行切掉，严格判分
    # 退化成全文匹配。另一题更极端：think=False 跑了 **792 秒**，
    # 是 think=True 的 15 倍，在 LLM_TIMEOUT_SEC=300 下必判超时。
    #
    # 所以正确的修法是给操作者一个显式开关，由**人**依据探针结果
    # 决定，而不是让代码猜模型族。用法：
    #     --model ollama:qwen3:4b --local-think          # → think=True
    #     --model ollama:qwen3.5:4b                      # → think=False（默认）
    ap.add_argument("--local-think", action="store_true",
                    help="本地 ollama 阶段传 think=True 而非默认的 False。"
                         "仅用于「关思考反而让思维链内联进 content」的模型"
                         "（实测 qwen3:4b 原始版属此类：content 会涨到 "
                         "2000+ 字并可能截断末行，且慢 15 倍）。"
                         "对不思考的模型该字段被忽略，故传错无害。")

    ap.add_argument("--tag", default="",
                    help="写入每一行结果的标签（一般填模型名），"
                         "供跨模型报表分组")
    args = ap.parse_args()

    LLM_TIMEOUT = args.llm_timeout

    # 切模型必须在 **任何** LLM 调用之前完成（含 warmup）。
    if args.model:
        _LLM_STAGES = ("summary", "rewriter", "planner", "search_agent",
                       "summary_extract", "update_agent", "verifier")
        # `ollama:` 前缀切到本地推理。
        #
        # 【为什么需要】论文里"loop agent 有害"的那个关键数据点
        # （net=-22, p=0.0038）跑在本地小模型上，但那次跑在 `--model`
        # 参数存在**之前**，产出里连 tag 都没有。也就是说整篇论文最强的
        # 那个结论当时**无法用同一套流程复现** —— 审稿人一问就塌。
        # 加上这个前缀后，强模型（TokenVerse）和弱模型（本地）就能走
        # 完全相同的代码路径，"loop 有害与否取决于基座能力"这个主张
        # 才算有对称的证据。
        if args.model.startswith("ollama:"):
            local_model = args.model[len("ollama:"):]
            # ⚠️ 必须显式设 `num_ctx`。
            #
            # 【踩坑记录 —— 一个会凭空制造出"loop 有害"的默认值】
            # ollama 的 `num_ctx` 默认 **4096**，与模型自身的能力无关
            # （qwen3:4b-instruct 实际支持 262144）。而本评测里：
            #     baseline  提示词约 1~2k tokens  → 不超
            #     agentloop 提示词约 4.6k tokens  → 400 超长，整题判故障
            # 故障被记为"答错"，于是**只有 loop 臂被系统性扣分** ——
            # 这个偏差的方向恰好与待检验的结论一致，等于预先写好答案。
            #
            # 这正是历史那次 net=-22 的最大嫌疑：那次跑在本地模型上，
            # 若当时也是 4096 默认值，"loop 有害"就可能主要是上下文
            # 截断的产物，而不是多跳推理本身的问题。本次重跑的全部
            # 意义就在于把这个变量摁住，所以这里绝不能依赖默认值。
            ctx = int(os.getenv("EVAL_OLLAMA_NUM_CTX", "32768"))
            # ⚠️ 必须显式 `think=False`（与 num_ctx 并列的第二个必设项）。
            #
            # 【踩坑记录 —— 第二个会凭空制造出假信号的默认值】
            # `qwen3.5:4b` 是**思考模型**，默认开思考。而 `max_tokens`
            # （→ ollama `num_predict`）是 thinking + content 的**共同**
            # 预算，于是思维链会把预算吃光、content 留不下东西：
            #     think=默认(开) num_predict=4000 → thinking 16326 字,
            #                                       content **12 字**,
            #                                       eval_count 3737, 212s
            #     think=False    num_predict=4000 → thinking 0 字,
            #                                       content 50 字,  22.8s
            # 实测产出 `gaia_local-qwen3-5-4b_x2.json`：
            #     baseline  blank 24/90 (26.7%)
            #     agentloop blank 22/79 (27.8%)
            #     22/22 个 blank 的 stop_reason 是 `budget`
            #     中位延迟 264.1s（非 blank 134.3s），11 行 300s 超时
            # 对照同一条本地链路的 `qwen3:1.7b`：n=464、blank **0.6%**、
            # 中位 46.7s —— 差异不在链路，在"开不开思考"。
            #
            # ⚠️ **不能靠抬 num_predict 解决**。已反复实测的规律是
            # **思维链长度跟随预算、而非题目难度**（见下方 max_tokens
            # 那段：6000 只换到更长的思维链，答案质量一模一样）。
            # 给再多预算，思考仍会吃光它。唯一的解法是关掉思考。
            #
            # 与 num_ctx=4096 / `<reasoning_trace>` 那两次是**同一类**
            # 错误：一个与"多跳推理好不好"无关的技术缺陷把整臂数据判负。
            # 区别在于这次污染是**双侧对称**的（两臂 blank 率 26.7% 对
            # 27.8%），所以它抬高的是误差底噪、而非翻转净差的方向。
            # 但 27% 的 blank 率已经让这份数据无法支撑任何结论。
            #
            # 对非思考模型（`qwen3:4b-instruct-2507-q8_0` 一类）显式传
            # `think=False` 是安全的：ollama 对不支持思考的模型忽略该
            # 字段。统一传而不做模型名判断 —— 按名字猜"这个模型思不思考"
            # 会在换模型时静默失效，而这正是我们要防的那类错误。
            #
            # ⚠️ 但**存在反例**，所以留了 `--local-think` 逃生口：
            # `qwen3:4b` 原始版对 `think=False` 的反应是把思维链内联写进
            # content（不是走 thinking 字段），实测 content 涨到 2041 字、
            # 越过 2000 字入库截断线后末行被切坏，且单题耗时可达 792s。
            # 详见 --local-think 的 argparse 注释。判据是**探针结果**，
            # 不是模型名。
            think_flag = bool(args.local_think)
            for st in _LLM_STAGES:
                override_stage(st, provider="ollama", model=local_model,
                               base_url=OLLAMA_HOST, api_key_env="",
                               extra={"options": {"num_ctx": ctx},
                                      "think": think_flag})
            print(f"[eval] 已把 {len(_LLM_STAGES)} 个 stage 全部切到 "
                  f"本地 ollama model={local_model} "
                  f"(num_ctx={ctx}, think={think_flag})")
        else:
            for st in _LLM_STAGES:
                override_stage(st, provider="openai", model=args.model,
                               base_url=TOKENVERSE_BASE_URL,
                               api_key_env=TOKENVERSE_API_KEY_ENV)
            print(f"[eval] 已把 {len(_LLM_STAGES)} 个 stage 全部切到 "
                  f"model={args.model}")
        print(f"[eval]   {', '.join(_LLM_STAGES)}")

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
    # ⚠️ 必须**合并**而不是覆盖已有的 extra。
    # `override_stage()` 内部是浅 update，直接传 `extra={...}` 会把该
    # stage 原有的整个 extra 字典替换掉。踩到过：上面给本地 ollama 设的
    # `extra={"options": {"num_ctx": 32768}}` 在这里被静默丢掉，于是
    # num_ctx 退回 ollama 默认的 4096，agentloop 的 4.7k 提示词全部
    # 400 超长 —— 而日志里明明打印着 num_ctx=32768，极难看出问题。
    _summary_extra = dict(get_stage_config("summary").get("extra") or {})
    _summary_extra["max_tokens"] = args.max_tokens
    override_stage("summary", extra=_summary_extra)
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

    # 注入会改变结论，必须在日志里**显眼**留痕：几个月后翻日志时，
    # 要能一眼判断某份产出是否被注入过（文件名未必带标记）。
    if _fault_inject.enabled():
        print(f"\n{'!' * 88}")
        print(_fault_inject.banner())
        print(f"{'!' * 88}\n")
    print("[eval] 已禁用 L1/L3（避免 arm 之间通过缓存互相污染）")
    r.warmup(verbose=False)

    arm_names = [a for a in args.arms.split(",") if a in ARMS]

    # ════════════════════════════════════════════════════════════════════
    # 断点续跑：从已有产出里恢复，只补没跑过的 (cid, arm, rep)
    # ════════════════════════════════════════════════════════════════════
    # 【为什么必须有】这轮跨模型实验要跑 10 模型 × 116 题 × 2 臂 × 2 轮，
    # 单模型就要数小时。实测 24 小时内遇到**两次**断网，而此前每次重试
    # 都从第 1 题重新开始 —— 只要断网间隔短于单模型耗时，进度就永远
    # 推不到头，无限重跑。
    #
    # ⚠️ 只恢复**成功**的行，带 `err` 的一律丢弃重跑：
    # 故障行是基建问题的产物而非模型表现，留着会污染准确率和方差统计
    # （断网那次就留下过 8 个模型 × 12 行全故障的产出，报表照常生成、
    # 准确率 0/6，看上去像"这些模型都很差"）。
    rows: list[dict] = []
    outp_pre = Path(args.out)
    if outp_pre.exists():
        try:
            prev = json.loads(outp_pre.read_text())
            if isinstance(prev, list):
                rows = [x for x in prev
                        if isinstance(x, dict) and not x.get("err")]
                if rows:
                    print(f"[resume] 从 {outp_pre} 恢复 {len(rows)} 行有效结果"
                          f"（丢弃 {len(prev) - len(rows)} 行故障行）")
        except (json.JSONDecodeError, OSError) as e:
            print(f"[resume] 读取旧产出失败，从头开始：{type(e).__name__}")
            rows = []

    # ════════════════════════════════════════════════════════════════════
    # 重复轮次（--repeat）：把「运行间方差」变成可测量的量
    # ════════════════════════════════════════════════════════════════════
    # 为什么需要它：v14 与 v15 的 60 道题**完全重叠**（同 --seed 抽同一批），
    # 且 agentloop 的代码一行没改，可严格准确率从 22% 跑到了 30%：
    #     baseline   错→对 4  对→错 4   净 0
    #     agentloop  错→对 7  对→错 2   净 +5   ← 全在同一方向
    # 抽样核对确认是 LLM 采样随机性，而非检索差异
    # （cov_final 完全相同，答案却从「无法确定」变成了具体答案）。
    #
    # 后果很严重：我们一直在追逐 2~4 个百分点的臂间差异，而单轮
    # n=60 的运行间抖动就有这个量级。**噪声一直在替我们下结论。**
    # 这也解释了这轮反复出现的「假设成立但结论相反」——不是每次都
    # 想错了，是信噪比不够。
    #
    # ⚠️ 为什么不能靠「固定 temperature/seed」解决（已实测排除）：
    #     真实评测形态的 prompt（证据充分、答案唯一）：
    #         temp=0.7 → 6 次全同    temp=0.0 → 6 次全同
    #     答案欠定的 prompt（列举题，顺序自由）：
    #         temp=0.7 → 3 种        temp=0.0 → 2 种
    #         temp=0.0 + seed=42 → 仍 2 种
    # 也就是说抖动**不由 temperature 主导**，而取决于「答案是否被证据
    # 唯一确定」。远端服务不返回 system_fingerprint，batching / 浮点
    # 归约顺序不可控，客户端无法消除。而 BCZ 恰恰大量是欠定的难题
    # —— 抖动最大的地方正是我们最想测的地方。
    #
    # 所以策略不是「消除方差」（做不到），而是**测量方差**：
    # 同配置重复 N 轮，用轮间标准差算最小可检测差异(MDE)，
    # 低于 MDE 的差值一律不解读。
    for rep in range(1, args.repeat + 1):
        if args.repeat > 1:
            print(f"\n\n{'#'*88}")
            print(f"# 第 {rep}/{args.repeat} 轮（同一批题、同一份代码，"
                  f"差异全部来自运行间随机性）")
            print(f"{'#'*88}")
        # 熔断必须能中断**整个**重复循环：余额/鉴权类故障不会自愈，
        # 让剩余轮次继续跑只是烧墙钟，还会产出一批 ok=False 的假数据
        # 污染方差统计（方差会被故障撑大，看起来像"噪声很大"）。
        if _run_one_pass(cases, arm_names, r, rows, rep, args) == 2:
            print(f"\n🛑 第 {rep} 轮熔断，放弃剩余 {args.repeat - rep} 轮。")
            return 2

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    # ════════════════════════════════════════════════════════════════
    # 故障注入统计：与结果**同时**落盘，否则事后无法核对
    # ════════════════════════════════════════════════════════════════
    # 【为什么必须单独落盘而不只打日志】
    # 这份统计是注入实验的"仪器读数"：要用**实测**注入率去对预测公式
    # `1-(1-p)^k`，而不是用设定的 `FAULT_P`（有限样本下两者有偏差，
    # 把采样误差算到机制头上会得出错误结论）。日志会被续跑追加覆盖、
    # 也不便程序化读取，所以必须落成 JSON。
    #
    # 另外 `calls_by_stage` 能验证一个前提：注入是否真的均匀落在各
    # stage 上。若某 stage 被系统性多注入，臂间差值就不再只由调用次数
    # 比决定，整个推导失效。
    if _fault_inject.enabled():
        fstat = _fault_inject.stats()
        fp = outp.with_suffix(".faultstats.json")

        # ════════════════════════════════════════════════════════════
        # 【无操作续跑不得覆盖既有读数】
        # ════════════════════════════════════════════════════════════
        # 踩过的坑：全部 232 行已完成时 `--out` 指向同一个文件，本脚本
        # 会 resume 后一个题都不跑、直接落盘统计 —— 于是把上一次真实
        # 跑次的 `by_arm` / `hits_by_stage` 覆盖成 `0/0 次调用`。
        # 而 sidecar 是注入实验唯一的仪器读数（逐行 `llm` 只有总调用
        # 数，没有"落在哪个 stage、中没中招"），一旦覆盖就永久丢失，
        # 事后无法用实测注入率去校准 `1-(1-p)^k`。
        #
        # 判据：本轮调用数相对题数少到不可能真正跑过（<0.5 次/题）。
        # 此时若旧 sidecar 记录了更多调用，说明旧的是真跑次，保留它，
        # 把本轮零散调用另存为 `.noop.json` 以免彻底丢弃。
        n_rows = len(rows)
        if fp.exists() and n_rows and fstat["calls_total"] < 0.5 * n_rows:
            try:
                old = json.loads(fp.read_text())
            except Exception:
                old = None
            if old and old.get("calls_total", 0) > fstat["calls_total"]:
                noop = fp.with_suffix(".noop.json")
                noop.write_text(json.dumps(fstat, ensure_ascii=False, indent=1))
                print(f"\n[fault] ⚠️ 本轮近乎零调用（{fstat['calls_total']} 次 / "
                      f"{n_rows} 行）= 无操作续跑。")
                print(f"[fault] 保留既有读数（{old['calls_total']} 次调用，"
                      f"p={old.get('fault_p')}），本轮另存 {noop.name}")
                fstat = old
                fp = None
        if fp is not None:
            fp.write_text(json.dumps(fstat, ensure_ascii=False, indent=1))
            print(f"\n[fault] 注入统计已存 {fp}")
        print(f"[fault] 设定 p={fstat['fault_p']}  实测 p="
              f"{fstat['observed_p']:.4f}  "
              f"({fstat['hits_total']}/{fstat['calls_total']} 次调用)")
        # 按臂打印：公式里的 k 是每臂各自的每题调用数，
        # 混合平均值对任何一臂都不成立。
        for arm, d in sorted(fstat["by_arm"].items()):
            nrow = sum(1 for x in rows if x.get("arm") == arm
                       and not x.get("err"))
            k = d["calls"] / nrow if nrow else 0.0
            print(f"[fault]   {arm:<10} {d['calls']:>5} 次调用 "
                  f"({k:.2f} 次/题)  实测 p={d['observed_p']:.4f}")

    if args.repeat > 1:
        _variance_report(rows, arm_names, args.repeat)
    _report(rows, arm_names)
    print(f"\n明细已存 {outp}")
    return 0


def _run_one_pass(cases, arm_names, r, rows: list[dict], rep: int,
                  args) -> int:
    """跑完一轮全部题目×全部臂，结果 append 进 `rows`（带 `rep` 标记）。

    从 main() 里抽出来只为支持 `--repeat`；逻辑与原先逐题循环完全一致。
    每行多带一个 `rep` 字段，方差统计据此分组。

    ⚠️ 落盘与报表**不在这里做**，统一由 main() 在所有轮次跑完后做一次。
    早先这里也写一遍 `args.out` + `_report()`，多轮时会让第 1 轮结束就
    打印一张"最终报表"——那张表只含部分轮次，却长得跟真报表一模一样，
    极易被当成结论读走。唯一例外是熔断路径：那时后面不会再有人落盘，
    必须自己写一次以便排查。

    Returns:
        0 正常跑完；2 触发熔断（调用方应立即停止后续轮次）。
    """
    # 连续失败熔断的计数器是**每轮独立**的：跨轮累计会让第 2 轮继承
    # 第 1 轮末尾的零星失败，可能在健康的轮次里误触熔断。
    consec_fail = 0
    FAIL_FAST_N = int(os.getenv("EVAL_FAIL_FAST_N", "12"))

    # 断点续跑：已有成功结果的 (cid, arm, rep) 直接跳过。
    done = {(x.get("cid"), x.get("arm"), x.get("rep"))
            for x in rows if not x.get("err")}

    # 增量落盘：每题跑完就写一次。
    # ⚠️ 这与 main() 里"统一在最后落盘"的设计有冲突，取舍是刻意的 ——
    # 原设计是为了避免中途产出被误读成最终报表，但代价是进程一旦被
    # 断网/熔断打断，**整轮结果全丢**。改成增量写之后，中途文件确实
    # 是不完整的，但它只是 JSON 明细（不含报表），而编排器会按行数
    # 判断完整性，不会把半份数据当成绩。丢几小时算力比这个风险大得多。
    outp_inc = Path(args.out)
    outp_inc.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        outp_inc.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for n, c in enumerate(cases, 1):
        pending = [a for a in arm_names if (c.cid, a, rep) not in done]
        if not pending:
            print(f"[{n}/{len(cases)}] {c.cid} ✓ 已完成，跳过")
            continue
        print(f"\n{'='*88}\n[{n}/{len(cases)}] {c.cid} (L{c.level}) "
              f"{c.question[:70]}…\n  gold: {c.answer}")
        for a in pending:
            t0 = time.perf_counter()
            # 告知注入模块当前所处的臂，使计数能按臂拆分。
            # 必须在 try 之前设置：ARMS[a]() 一进去就会发 LLM 调用。
            _fault_inject.set_arm(a)
            try:
                text, meta = ARMS[a](r, c.question)
            except Exception as e:
                # 超时单独标记：它不是"答错"，而是"没算出来"。
                # 把两者混在一起会让准确率失真。
                kind = "⏱ 超时" if isinstance(e, TimeoutError) else "💥"
                print(f"  {a:<9} {kind} {type(e).__name__}: {str(e)[:60]}")
                rows.append({"cid": c.cid, "src": c.source, "level": c.level,
                             "arm": a, "rep": rep, "tag": args.tag,
                             "ok": False, "ms": 0.0,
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
                    _flush()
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
                         "arm": a, "rep": rep, "tag": args.tag, "ok": ok,
                         "ok_loose": ok_loose, "ok_strict": ok_strict,
                         "final_answer": short,
                         "ms": dt, "blank": blank,
                         "hops": meta["hops"], "llm": meta["llm_calls"],
                         "cov": meta["cov"], "subs": meta["subs"],
                         "cov_final": meta.get("cov_final", -1.0),
                         "visits": meta.get("visits", []),
                         # 决策空返后的回退目标与死路计数。默认值必须是
                         # `[]` / `0` 而不是 None：读表侧要能直接用
                         # `len(...)` 与算术，而"字段缺失"与"计数为零"
                         # 在下游必须可区分，所以两个键都无条件写出。
                         "recoveries": meta.get("recoveries", []),
                         "dead_end": meta.get("dead_end", 0),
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

        # 每题跑完落一次盘：断网/熔断时已完成的题不会丢。
        _flush()

    return 0


def _is_abstain(x: dict) -> bool:
    """这一行算不算"弃答"（没给出答案，而非给错答案）。

    ⚠️ 弃答必须与"答错"分开统计。v14/v15 上 agentloop 弃答率 40~47%，
    把它并入答错会得到"loop 更差"，并入答对会得到"loop 更好"，
    两个结论都不成立 —— 它是第三种结果。
    """
    if x.get("blank") or x.get("err"):
        return True
    s = (x.get("final_answer") or "").strip()
    if not s:
        # 抽不到 `Answer:` 行时退回全文，只认明确的拒答措辞
        s = (x.get("answer") or "")[-200:]
    return any(k in s for k in ("无法确定", "无法回答", "不确定", "无法得出",
                                "未能确定", "无法从证据"))


def _variance_report(rows: list[dict], arm_names: list[str],
                     repeat: int) -> None:
    """轮间方差 + 最小可检测差异(MDE)。

    ════════════════════════════════════════════════════════════════════
    这张表存在的理由：在它出现之前，我们一直在用一把没刻度的尺子
    ════════════════════════════════════════════════════════════════════
    v14 与 v15 抽到的 60 道题**完全重叠**（同 --seed），agentloop 的代码
    一行没改，严格准确率却从 22% 跑到 30%。逐题核对确认是 LLM 采样随机性
    （cov_final 完全相同，答案却从「无法确定」变成了具体答案）。

    而我们这些天追逐的臂间差异只有 2~4 个百分点 —— **比噪声还小**。
    这解释了这轮反复出现的「假设成立但结论相反」：不是每次都想错了，
    是信噪比不够，噪声在替我们下结论。

    ⚠️ 两个 MDE 口径必须分开看，混用会得出相反的建议：

      ① **非配对**（跨运行比点估计）。历史上大多数"提升了 X%"都属这类：
         v14 的数字 vs v15 的数字。此时题目难度、服务端状态全都不同，
         方差最大，MDE 也最大。
      ② **配对**（同一轮内 A 臂 vs B 臂）。同题、同时刻、同服务端状态，
         共同的难度成分被抵消，MDE 显著更小。
         `notrace` 那个结论之所以还站得住，正因为它是配对的。

    结论：**跨运行的点估计对比基本没有分辨力，臂间比较必须放在同一轮内做。**
    """
    print(f"\n\n{'='*88}")
    print(f"轮间方差与最小可检测差异（{repeat} 轮，同题同码）")
    print(f"{'='*88}")

    reps = sorted({x.get("rep", 1) for x in rows})

    # ⚠️⚠️ 调用失败（err）必须**从分母里剔除**，否则算出来的不是
    # 「采样噪声」而是「基建故障的方差」，而这两者的处置方式完全相反：
    # 前者要靠加大样本量，后者要去修网络/配额。
    #
    # 这是被 v16 实测抓到的真实事故。28/360 次失败**严重偏斜**在轮次间
    # （rep1=0、rep2=4、rep3=24，502/连接错误随时间恶化），
    # 失败被记成 ok=False 后：
    #     含失败：BL 20.0/20.0/18.3  σ=1.0pp   ← 看起来噪声极小
    #     剔失败：BL 22.5/22.5/25.0  σ=1.4pp
    #             AL 17.5/27.5/27.5  σ=5.8pp   ← 真实噪声大 6 倍
    # 也就是说故障**压低**了 σ：它给两臂同时叠了一层单调下滑的负偏移，
    # 反而把真实抖动抹平了，于是 MDE 被算成 3.8pp（虚低），
    # 会让我们把噪声当成信号 —— 正是这套工具存在的目的的反面。
    #
    # 弃答率上同样被骗：含失败 σ=8.6/9.2pp 且"逐轮单调上升"，
    # 看起来像某种系统性漂移；剔失败后 σ=3.9/4.0pp 且不再单调
    # （13.3/21.1/16.0），那个"趋势"整个是故障画出来的。
    def _ok_rows(a: str, rep: int) -> list[dict]:
        return [x for x in rows
                if x["arm"] == a and x.get("rep", 1) == rep
                and not x.get("err")]

    def _acc(a: str, rep: int) -> float | None:
        sel = _ok_rows(a, rep)
        if not sel:
            return None
        ok = sum(1 for x in sel
                 if x.get("ok_strict", x.get("ok", False)))
        return ok / len(sel) * 100

    def _abst(a: str, rep: int) -> float | None:
        sel = _ok_rows(a, rep)
        if not sel:
            return None
        return sum(1 for x in sel if _is_abstain(x)) / len(sel) * 100

    # ── ⓿ 失败偏斜体检：必须在任何数字之前 ───────────────────────────
    # 失败若在轮次间分布不均，各轮的**分母就不同**，逐轮准确率不再可比。
    # 这一条不是提示信息，而是「下面的 σ 能不能用」的开关。
    nerr = {(rp, a): sum(1 for x in rows if x["arm"] == a
                         and x.get("rep", 1) == rp and x.get("err"))
            for rp in reps for a in arm_names}
    if any(nerr.values()):
        tot = sum(nerr.values())
        print(f"\n⛔ 检出 {tot} 次调用失败，已**从下面所有统计的分母里剔除**"
              f"（失败不是答错）。")
        for a in arm_names:
            per = [nerr[(rp, a)] for rp in reps]
            print(f"     {a:<20} 逐轮失败 {per}")
        skew = max(nerr.values()) - min(nerr.values())
        if skew >= 5:
            print(f"   ⚠️⚠️ 失败在轮次间**严重偏斜**（极差 {skew} 次）："
                  "各轮分母不同，逐轮 σ 只能当下界读。")
            print("      失败集中的那一轮实际样本更小，抖动会被低估。"
                  "要拿准数请修掉故障后重跑。")

    # ── ① 每臂逐轮准确率 ─────────────────────────────────────────────
    hdr = "".join(f"{f'第{rp}轮':>9}" for rp in reps)
    print(f"\n【严格准确率】\n{'arm':<20}{hdr}{'均值':>9}{'标准差':>9}"
          f"{'极差':>9}")
    sd_by_arm: dict[str, float] = {}
    for a in arm_names:
        vals = [v for rp in reps if (v := _acc(a, rp)) is not None]
        if not vals:
            continue
        cells = "".join(f"{v:>8.1f}%" for v in vals)
        mu = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
        sd_by_arm[a] = sd
        print(f"{a:<20}{cells}{mu:>8.1f}%{sd:>8.1f}%"
              f"{max(vals)-min(vals):>8.1f}%")

    print(f"\n【弃答率】\n{'arm':<20}{hdr}{'均值':>9}{'标准差':>9}")
    for a in arm_names:
        vals = [v for rp in reps if (v := _abst(a, rp)) is not None]
        if not vals:
            continue
        cells = "".join(f"{v:>8.1f}%" for v in vals)
        sd = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
        print(f"{a:<20}{cells}{statistics.mean(vals):>8.1f}%{sd:>8.1f}%")

    if repeat < 2:
        return

    # ── ② 非配对 MDE ────────────────────────────────────────────────
    # (z_{α/2}=1.96) + (z_{power=0.8}=0.84) = 2.80，两独立样本各 n 轮：
    #     MDE = 2.80 · sd · √(2/n)
    # n=1 即"各跑一轮直接比点估计"，这是历史上绝大多数对比的实际做法。
    Z = 2.80
    valid_sd = [s for s in sd_by_arm.values() if s == s]     # 剔除 nan
    if not valid_sd:
        return
    sd_pool = statistics.mean(valid_sd)
    print(f"\n{'-'*88}")
    print(f"① 非配对（跨运行比点估计）：合并轮间标准差 σ = {sd_pool:.1f}pp")
    print(f"{'每臂轮数 n':>12}{'MDE (80% power, α=.05)':>28}")
    for n in (1, 2, 3, 5, 10):
        print(f"{n:>12}{Z * sd_pool * (2 / n) ** 0.5:>26.1f}pp")
    print(f"   → 各跑一轮时，只有 ≥{Z*sd_pool*2**0.5:.1f}pp 的差距才有分辨力。")
    print("   ⚠️ 我们追的是 2~4pp。也就是说**单轮跨运行对比基本读不出信号**，"
          "\n      包括我此前给出的所有「提升了 X%」。")

    # ── ③ 配对 MDE（同一轮内臂间差）──────────────────────────────────
    # 同题、同时刻，题目难度这个最大的方差来源被抵消。
    #
    # ⚠️ 这里**不预设**"配对一定更灵敏"。初版我把这句话写死在 print 里，
    # 结果拿 v14/v15 实测时打出配对 19.8pp > 非配对 14.0pp —— 断言当场
    # 被自己的数据推翻。配对只在两臂**跨轮同向波动**（正相关）时才降方差；
    # 若某一臂单独跳变（v14→v15 恰是 agentloop 独自 +8.3pp），
    # 差值的方差反而被放大。所以哪个更小必须**算出来再说**。
    if len(arm_names) >= 2:
        print(f"\n{'-'*88}")
        print("② 配对（同一轮内 A vs B，用轮间差值的标准差）")
        print(f"{'对比':<34}{'逐轮差值':>26}{'均值':>9}{'标准差':>9}"
              f"{'MDE(n=1)':>11}")
        base = "baseline" if "baseline" in arm_names else arm_names[0]
        paired_mdes: list[float] = []
        for a in arm_names:
            if a == base:
                continue
            ds = [va - vb for rp in reps
                  if (va := _acc(a, rp)) is not None
                  and (vb := _acc(base, rp)) is not None]
            if len(ds) < 2:
                continue
            sd_d = statistics.stdev(ds)
            paired_mdes.append(Z * sd_d)
            cells = " ".join(f"{d:+.1f}" for d in ds)
            print(f"{f'{a} − {base}':<34}{cells:>26}"
                  f"{statistics.mean(ds):>+8.1f}%{sd_d:>8.1f}%"
                  f"{Z*sd_d:>10.1f}pp")
        if paired_mdes:
            pm, um = statistics.mean(paired_mdes), Z * sd_pool * 2 ** 0.5
            if pm < um:
                print(f"   → 配对 MDE ({pm:.1f}pp) < 非配对 ({um:.1f}pp)："
                      "两臂跨轮同向波动，配对抵消了共同噪声。")
            else:
                print(f"   ⚠️ 配对 MDE ({pm:.1f}pp) **反而大于**非配对 "
                      f"({um:.1f}pp)。")
                print("      说明两臂的轮间波动不同向（某一臂单独跳变），"
                      "配对没能抵消噪声。")
                print("      此时轮间差值这条路走不通，"
                      "请看下面 ③ 的题内配对（McNemar）。")

    # ── ④ 题内配对（McNemar）——真正该用的口径 ────────────────────────
    # 上面两条都是拿"整轮准确率"当一个观测点，n 就等于轮数，
    # repeat=3 时自由度只有 2，MDE 必然大到没有实用价值。
    #
    # 真正有分辨力的是**逐题配对**：同一轮内同一道题，A 对 B 错记一次
    # "赢"，A 错 B 对记一次"输"，只有不一致的题才携带信息。
    # 样本量从"轮数"变成"不一致的题数"，power 高出一两个数量级。
    # 这也是为什么 `notrace` 那个结论还站得住 —— 它是题内配对的。
    if len(arm_names) >= 2:
        base = "baseline" if "baseline" in arm_names else arm_names[0]
        print(f"\n{'-'*88}")
        print("③ 题内配对 McNemar（同轮同题逐题翻转）—— 分辨力最高的口径")
        print(f"{'对比':<30}{'赢':>6}{'输':>6}{'净':>6}{'不一致n':>9}"
              f"{'双尾 p':>10}{'MDE':>9}")
        for a in arm_names:
            if a == base:
                continue
            win = lose = 0
            for rp in reps:
                idx = {(x["cid"], x["arm"]): x for x in rows
                       if x.get("rep", 1) == rp}
                for cid, arm in list(idx):
                    if arm != a:
                        continue
                    xb = idx.get((cid, base))
                    if xb is None:
                        continue
                    # ⚠️ 任一臂失败就整对丢弃。留下来会把「没跑成」当成
                    # 「答错」，凭空送给另一臂一个"赢"。v16 里 rep3 有
                    # 24 次失败，不丢的话 McNemar 会被这些假胜负带偏。
                    if idx[(cid, a)].get("err") or xb.get("err"):
                        continue
                    oa = idx[(cid, a)].get("ok_strict",
                                           idx[(cid, a)].get("ok", False))
                    ob = xb.get("ok_strict", xb.get("ok", False))
                    if oa and not ob:
                        win += 1
                    elif ob and not oa:
                        lose += 1
            nd = win + lose
            if nd == 0:
                print(f"{f'{a} − {base}':<30}{'—— 两臂逐题完全一致 ——':>46}")
                continue
            # 精确二项检验（p=0.5），双尾。样本小时正态近似不可靠。
            from math import comb
            k = min(win, lose)
            p = min(1.0, 2 * sum(comb(nd, i) for i in range(k + 1))
                    / 2 ** nd)
            # 配对 MDE：需要多少净差才显著。σ_净 ≈ √nd（p=0.5 下的
            # 二项标准差 √(nd·.25)·2），换算成百分点要除以总题数。
            #
            # ⚠️ 分母只数**没失败过**的配对数，与 win/lose 的口径一致。
            npair = sum(
                1 for rp in reps
                for cid in {x["cid"] for x in rows if x.get("rep", 1) == rp}
                if not any(x.get("err") for x in rows
                           if x.get("rep", 1) == rp and x["cid"] == cid
                           and x["arm"] in (a, base)))
            ntot = npair or 1
            mde = Z * (nd ** 0.5) / 2 / ntot * 100
            flag = "✅" if p < 0.05 else "读不出"
            print(f"{f'{a} − {base}':<30}{win:>6}{lose:>6}{win-lose:>+6}"
                  f"{nd:>9}{p:>10.3f}{mde:>8.1f}pp  {flag}")
        print("   → 这是唯一能在几十题量级上读出 2~4pp 的口径。"
              "臂间比较**只应**用这一行下结论。")
        # ⚠️ 「读不出」≠「两者等价」。它只说明在当前样本量下无法区分，
        # 而不是证明没有差异。要把「无差异」当成结论，必须报出 MDE 并
        # 说明"若真有 X pp 的效应，本实验有 80% 概率能看到它"。
        print("   ⚠️ 「读不出」只意味着当前样本量不足以区分，"
              "**不等于两臂等价**。")

    # ── ⑤ σ 本身的不确定性 ──────────────────────────────────────────
    # ⚠️ 这一条不能省。repeat=3 时 σ 的自由度只有 2，它自己的 95% 区间
    # 大约是 [0.52σ, 6.3σ] —— 也就是说"噪声有多大"这件事本身也很不确定。
    # 不写出来的话，很容易把 3 轮估出的 σ 当成一个精确常数去卡阈值。
    ci = {2: (0.45, 31.9), 3: (0.52, 6.29), 5: (0.60, 2.87),
          10: (0.69, 1.83)}.get(repeat)
    if ci:
        print(f"\n{'-'*88}")
        print(f"④ σ 自身的 95% 区间（{repeat} 轮，df={repeat-1}）："
              f"[{sd_pool*ci[0]:.1f}, {sd_pool*ci[1]:.1f}]pp")
        if repeat < 5:
            print("   ⚠️ 区间极宽 → 这个 σ 只能用来判"
                  "「差值是否远小于噪声」，不能用来精细卡阈值。")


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

    # 决策空返后的回退归因。
    #
    # 【这张表要回答什么】
    # "空返只损失一回合、不是损失整题"这个说法有一个**可检验的前提**：
    # `_decide` 拿回空串后，还能找到一个**尚未检索过的**未解决子问题
    # 顶上。找不到时循环照旧结束 —— 同样的空返在那种情形下就是致命的。
    # 所以 recover 与 dead_end 必须分开报，混成一个数字就把差别抹掉了。
    #
    # 【这条退路是可数且有上界的，已在代码上验证】
    # `_run` 每发起一次检索就 `state.note_search()`（agent_loop.py:327），
    # 而候选必须满足 `cand and not already_searched(cand)`。于是同一个
    # 子问题**最多只能接续一次**，回退次数的上界是
    # min(未解决槽位数, 剩余跳预算)。两个离线用例实测：
    #   1 个槽位 → recover 1 次，随后 dead_end 1（第二跳无路可退）
    #   3 个槽位 → recover 2 次（'Q one?'、'Q two?'），随后 max_hops 收工
    # 这点对解读很关键：命中 p=5% 时决策阶段约占 16/45 的注入量，
    # 而退路上界这么低，所以"超补偿"不可能主要来自这条退路 ——
    # 它至多把损失削掉有限的一截。
    #
    # 【为什么现在才有这张表】
    # 事件在 agent_loop 里一直有 emit，但 `_on_event` 只认 hop/visit，
    # 其余静默丢弃。于是记录里这两个量恒为 0 —— 而 0 既可能是
    # "从未发生"，也可能是"发生了但没记"。两种含义必须分开。
    rr = [x for x in rows if x.get("recoveries") or x.get("dead_end")]
    rr_arms = arm_names
    # 【为什么要按"键是否存在"分两批报】
    # 老批次的记录里根本没有 `recoveries` 这个键，读出来是缺失而不是 0。
    # 若把两者都当 0 处理，就会得出"从未回退"的结论 —— 而那正是
    # 本次要消灭的歧义：**"查不到"不等于"没发生"**。
    # 【为什么逐条数“缺字段”而不是按 arm 判断】
    # 同一个 arm 里可能新旧记录混放（埋点前后各跑一半）。按 arm 判会把
    # 整臂归为“有新字段”，那些旧记录就会被当成 0 读进去。
    lacking = [x for x in rows if "recoveries" not in x]
    instrumented = [a for a in rr_arms
                    if any("recoveries" in x for x in rows if x["arm"] == a)]
    if instrumented:
        print(f"\n{'='*88}\n决策空返后的回退（recover = 接上了，dead_end = 无路可退）\n{'='*88}")
        print(f"{'arm':<10}{'事件数':>8}{'recover':>10}{'dead_end':>10}"
              f"{'涉及题数':>10}{'该批答对':>10}")
        for a in instrumented:
            sel = [x for x in rows if x["arm"] == a]
            nr = sum(len(x.get("recoveries") or []) for x in sel)
            nd = sum(int(x.get("dead_end") or 0) for x in sel)
            hit = [x for x in sel if x.get("recoveries") or x.get("dead_end")]
            okr = sum(1 for x in hit if x.get("ok"))
            print(f"{a:<10}{nr+nd:>8}{nr:>10}{nd:>10}"
                  f"{len(hit):>10}{f'{okr}/{len(hit)}' if hit else '-':>10}")
        if rr:
            print(f"   {len(rr)} 题出现过空返事件。")
        else:
            print("   0 题出现空返事件 —— 这一批里决策从未返回空串。")
        print("   ⚠️ recover 是**尝试**数，不是成功数：接上之后这一跳有没有"
              "真拿到证据，\n      要看该题最终是否答对，而答对还受作答/抽取影响，"
              "不能一对一归因。")
        print("   ⚠️ dead_end > 0 说明存在「空返即终止」的题 —— 在那类题上"
              "空返的影响\n      不是损失一回合，所以 recover 的比例只对 "
              "dead_end = 0 的题成立。")
        print("   ⚠️ 同一子问题最多接续一次（检索后即登记进 search_history），"
              "\n      故 recover 的上界 = min(未解决槽位, 剩余跳预算)，"
              "不是「空返次数」。")
    if lacking:
        print(f"\n⚠️ {len(lacking)} 条记录没有回退字段（跑在事件埋点之前），"
              f"未计入上面的数：\n   缺失不等于为零 —— 那部分事件没有记录，"
              f"不能读成“从未发生”。")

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
        # ⚠️ key 必须带 rep，不能只用 cid。
        # `--repeat>1` 时同一 cid 会出现多轮，只用 cid 做 key 会让后一轮
        # **静默覆盖**前一轮的 baseline 结果，于是第 1 轮的 agentloop
        # 被拿去和第 2 轮的 baseline 比 —— 跨轮比较，正是这套工具要防的事。
        # 实测症状：3 题 2 轮时打出「弄坏 2 ['BCZ-280','BCZ-280']」，
        # 同一题重复出现却看不出是两轮，很容易被读成两道题都坏了。
        bmap = {(x.get("rep", 1), x["cid"]): x["ok"] for x in base}
        nrep = len({x.get("rep", 1) for x in rows})
        for a in arm_names:
            if a == "baseline":
                continue
            sel = [x for x in rows if x["arm"] == a]
            fixed = [x["cid"] for x in sel
                     if x["ok"] and not bmap.get((x.get("rep", 1), x["cid"]))]
            broke = [x["cid"] for x in sel
                     if not x["ok"] and bmap.get((x.get("rep", 1), x["cid"]))]
            print(f"{a:<10} 修好 {len(fixed)} {fixed[:6]}  "
                  f"弄坏 {len(broke)} {broke[:6]}")
        if nrep > 1:
            print(f"   ⚠️ 共 {nrep} 轮，同一 cid 可能重复出现（每轮各算一次）。"
                  "\n      这里是**逐轮配对**后再汇总的计数，不是去重后的题数。"
                  "\n      判断某个改动是否真有效，请看上面方差表里的 McNemar 那行。")


if __name__ == "__main__":
    raise SystemExit(main())
