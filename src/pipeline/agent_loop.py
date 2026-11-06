# pipeline/agent_loop.py
"""多智能体 Agent Loop：把单向流水线改造成 think → act → observe 的闭环。

════════════════════════════════════════════════════════════════════════
它解决什么
════════════════════════════════════════════════════════════════════════
改造前 `agent.chat()` 是一条**单向 DAG**：router → rewriter → retrieve →
summary，每步只跑一次，LLM 是流水线里的函数而非决策主体。后果：

* 证据不足时没有第二次机会（`is_evidence_insufficient` 判完就结束，
  最多补一次 L4）；
* 串联多跳（「X 的 CEO 的出生地人口」）结构性无解 ——
  必须先解出中间实体才能构造下一跳 query，单轮检索做不到；
* `entities.extract_parallel_entities` 只能处理**并列**，处理不了**串联**。

════════════════════════════════════════════════════════════════════════
五个角色（共享权重，只换 system prompt）
════════════════════════════════════════════════════════════════════════
    Planner   冷启动分解 → KnowledgeState(trajectory=[(子问题, unkown)…])
    Search    读 trajectory，决定 <search>下一跳</search> 或 <end>
    Summary   把召回的 passages 蒸馏成**一句事实**   ← 全套改造的关键
    Update    把事实写回 trajectory（ADD / UPDATE 原地纠错）
    Verifier  蕴含校验 + 冲突消解（在 agent.py 侧调用）

════════════════════════════════════════════════════════════════════════
为什么 Summary/Update 比 loop 本身更重要
════════════════════════════════════════════════════════════════════════
本仓库 `evals/out/*.json` 的三臂数据：loop（suggest3）相对 baseline
**准确率一题没变**（32.50% → 32.50%），只多烧了 0.8 跳。
根因是那个 arm 只累加 passages 不蒸馏，撑爆 evidence 的 8000 字预算后
触发**倒序淘汰** —— 而后面几跳才是解题关键。

所以本模块的 loop **必须**搭配 KnowledgeState 使用，
`_distill()` 不是可选优化项，是 loop 能否产生正收益的前提。

════════════════════════════════════════════════════════════════════════
可靠性约定
════════════════════════════════════════════════════════════════════════
* **任何角色失败都不致命**。解析不出来就退化（Search → 停止迭代，
  Update → NOOP），因为第 1 跳的证据本来就够回答大部分问题。
  把"答得不够好"升级成"完全答不出"是严格的劣化。
* **预算先行**。每次调 LLM 前先 `budget.can_afford()`，
  不够就带着现有证据收尾（见 `pipeline/budget.py`）。
* **不做流式**。loop 里的角色输出都是结构化短文本，流式没有意义，
  且会让解析变复杂。只有最终 summary 走流式（在 agent.py 侧）。
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

from src.configs.prompts import render as render_prompt
from src.core.llm_client import complete as llm_complete
from src.pipeline.budget import Budget
from src.pipeline.evidence import build_evidence_block
from src.pipeline.knowledge import UNKNOWN, KnowledgeState

# ---------------- 默认参数 ----------------
# 【定值依据】GAIA Level 2/3 平均需要 5~10 次工具调用，但那是给完整
# deep research agent 的预算。本系统每跳约 20s（检索 + 蒸馏 + 更新），
# 3 跳已经接近用户等待的心理上限。且实测跳数分布长尾很短：
# 现有评测里 loop 的平均跳数只有 1.25~1.82，说明多数题 2 跳内就收敛。
DEFAULT_MAX_HOPS: int = 3

# 每跳检索的 top_k。比主链路略小：蒸馏器只需要够抽出一句事实，
# 给太多反而稀释注意力、拖慢单跳。
DEFAULT_HOP_TOP_K: int = 5

# 蒸馏器判定"没有有效信息"时的输出字面量（与 prompt 中一致）
NO_INFO = "无有效信息"

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
_VISIT_RE = re.compile(r"<visit>(.*?)</visit>", re.DOTALL | re.IGNORECASE)
_END_RE = re.compile(r"<end\s*/?>", re.IGNORECASE)
_EVIDENCE_RE = re.compile(r"<evidence>(.*?)</evidence>", re.DOTALL | re.IGNORECASE)
_QA_RE = re.compile(r"<q(\d+)>(.*?)</q\1>\s*<a\1>(.*?)</a\1>", re.DOTALL | re.IGNORECASE)
_PRED_RE = re.compile(
    r"<predicted_answer>(.*?)</predicted_answer>", re.DOTALL | re.IGNORECASE
)
# 引用编号：从蒸馏结果里回收 [n]，让蒸馏出的事实也能追溯到 doc
_CITE_RE = re.compile(r"\[(\d{1,2})\]")

# 深读时抓取的正文上限。
# 【为什么要远大于 L4 的 2500】L4 取正文**开头** 2500 字，而实测页面
# 本身有 8k~195k 字，答案常在中后段（'Cantora' 在第 8,216 字）。
# 深读的全部价值就在于"能读到正确的位置"，所以必须先把全文取回来，
# 再由 focus_windows 按关键词选段。这里只是防御性上限，
# 挡住个别超大页面把内存和抽取耗时拖爆。
VISIT_FETCH_MAX_CHARS: int = 300_000


@dataclass
class _VisitPassage:
    """深读结果的 Passage 适配器。

    与 `rag.layers.Passage` **鸭子类型**兼容（text/url/title/score），
    但不 import 它 —— agent_loop 刻意不依赖检索层的具体实现
    （`retrieve_fn` 是注入的），这样本模块才能被完整单测。
    """

    text: str
    url: str = ""
    title: str = ""
    # 给一个偏高的分数：能被 Decider 选中深读，说明它已被判定为
    # 最可能含答案的页面，不该在下游排序里被 snippet 压下去。
    score: float = 0.95


def _content_tokens_for_focus(focus: str) -> list[str]:
    """把 focus 描述切成用于窗口打分的关键词。

    复用 `knowledge._content_tokens`（已过滤停用词）：那里解决的
    正是同一个问题 —— 功能词会稀释相似度/密度信号。
    """
    from src.pipeline.knowledge import _content_tokens
    return sorted(_content_tokens(focus or ""))


# loop 内单次 LLM 调用的墙钟上限（秒）。
#
# 【为什么 SDK 自带的 timeout 不够，必须在这里再兜一层】
# `llm_client` 已经给 OpenAI client 传了 timeout（默认 90s）并配
# `max_retries=1`，理论上限 180s。但实测单题出现过 515s / 727s，
# 且日志显示这些题 `hops=1, llm=2` —— 时间全在这两次调用里：
#
#     cid        耗时     hops llm  stop
#     GAIA-028  727.4s      1   2   budget
#     GAIA-063  515.0s      1   2   budget
#
# 原因是 SDK 的 timeout 管的是**单次 HTTP 往返**，而服务端偶发长尾
# （同一个 prompt 实测 30.3s ~ 403.5s）叠加重试后会突破名义上限。
#
# 更关键的是 `Budget.max_seconds` 也救不了：墙钟只能在两次调用
# **之间**检查，无法中断正在进行的调用。所以必须在**发起调用的地方**
# 套一个真正的墙钟，否则任何整题预算都会被单次慢调用架空。
LOOP_LLM_TIMEOUT_SEC: float = float(
    os.getenv("LOOP_LLM_TIMEOUT_SEC", "120"))

# 专用线程池：ThreadPoolExecutor **无法中断已启动的任务**，
# 超时后线程仍在后台跑完。这是已知代价，但仍远优于不设上限：
#   * 不设上限 → 主流程被卡住，整题 727s
#   * 设上限   → 主流程立刻继续，僵尸线程只占一个 worker
# worker 数给得比 max_hops 宽裕，避免僵尸线程把池占满后阻塞新调用。
_LOOP_LLM_POOL = ThreadPoolExecutor(max_workers=8,
                                    thread_name_prefix="loop-llm")


def _llm_with_deadline(stage: str, prompt: str, *,
                       timeout: float | None = None) -> str:
    """带墙钟上限的 `llm_complete`。超时抛 TimeoutError。

    各调用点**已经**有 try/except 兜底（决策失败→停止、蒸馏失败→跳过），
    所以这里只需如实抛错，让既有的降级路径接管即可。

    ⚠️ `timeout=None` 时在**调用时**读模块常量，而不是写成默认参数值。
    默认参数在函数定义（导入）时求值一次，之后改 `LOOP_LLM_TIMEOUT_SEC`
    就不再生效 —— 那会让配置项形同虚设，也会让单测拿到假通过
    （实测：测试里改了常量，调用却仍按原值阻塞满 30s）。
    """
    tmo = LOOP_LLM_TIMEOUT_SEC if timeout is None else timeout
    fut = _LOOP_LLM_POOL.submit(llm_complete, stage, prompt)
    try:
        return fut.result(timeout=tmo)
    except FuturesTimeout:
        raise TimeoutError(
            f"{stage} 调用超过 {tmo:.0f}s") from None


@dataclass
class Action:
    """Decider 产出的一个动作。

    【为什么要引入这个类型 —— 只有一个动作时 loop 必然退化】
    此前 `_decide` 返回 `Optional[str]`，语义被锁死为"下一个 query"，
    loop 内唯一的对外动作是 `retrieve_fn`。后果是：当检索拿不到答案时，
    loop 能做的"努力"只剩换个措辞再搜一次。99 题实测印证了这一点 ——
    58 对同题子查询里大量是纯同义改写（严格子集占 5%），
    第 3 跳只产出 2 个 grounded 事实，第 4 跳三轮评测颗粒无收。

    把动作显式化之后，"再搜一次"与"深读已有页面"成为两个可选项，
    Decider 才有可能选出真正不同的下一步。

    Fields:
        kind:    search=发起新检索 / visit=深读已抓到的页面
        payload: search 时是 query；visit 时是目标 url
        focus:   仅 visit 用 —— 想在这个页面里找什么，
                 用于在长正文里定位相关段落（见 browser.focus_windows）
    """

    kind: Literal["search", "visit"]
    payload: str
    focus: str = ""


@dataclass
class LoopStats:
    """一轮 loop 的可观测快照。

    这解决了缺陷 7（可观测性只有步骤级、没有决策级）：
    有了它才能回答"loop 到底有没有用、哪一跳坏在哪"——
    而这正是现有评测只能拿到"准确率完全没变"这个黑盒结论的原因。
    """

    hops: int = 0                       # 实际执行的检索跳数（不含冷启动）
    llm_calls: int = 0                  # 本 loop 消耗的 LLM 调用数
    planner_ok: bool = False
    sub_queries: list[str] = field(default_factory=list)
    ops: list[str] = field(default_factory=list)   # 每跳的 update 操作
    stop_reason: str = ""               # 为什么停：end / max_hops / budget / …
    distilled: int = 0                  # 成功蒸馏出事实的次数
    no_info: int = 0                    # 蒸馏判定"无有效信息"的次数
    # 每跳用的动作种类。用来回答"visit 到底有没有被选中、选中后有没有用"——
    # 没有这个字段，动作空间扩容的效果就只能靠翻日志猜。
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "hops": self.hops,
            "llm_calls": self.llm_calls,
            "planner_ok": self.planner_ok,
            "sub_queries": list(self.sub_queries),
            "ops": list(self.ops),
            "stop_reason": self.stop_reason,
            "distilled": self.distilled,
            "no_info": self.no_info,
            "actions": list(self.actions),
        }


class AgentLoop:
    """多跳检索编排器。

    Args:
        retrieve_fn: `(query, top_k) -> list[Passage]`。
            **故意不直接依赖 LayeredRetriever**：注入一个函数让本模块
            可以被完整单测（不需要 GB 级索引、不需要联网），
            也让上层能自由决定这一跳走全量分层还是只走某几层。
        budget:  预算控制器。None → 用默认预算新建一个。
        on_event: 可选事件回调，与 agent.chat 的 `on_event` 同构，
            这样 loop 内部的每一跳都能在 CLI/Web 上被看到，
            而不是变成一段长时间的"黑盒卡顿"。
    """

    def __init__(
        self,
        retrieve_fn: Callable[..., list],
        *,
        budget: Optional[Budget] = None,
        max_hops: int = DEFAULT_MAX_HOPS,
        hop_top_k: int = DEFAULT_HOP_TOP_K,
        on_event: Optional[Callable[[str, str, str], None]] = None,
    ):
        self.retrieve_fn = retrieve_fn
        self.budget = budget if budget is not None else Budget()
        self.max_hops = max_hops
        self.hop_top_k = hop_top_k
        self._on_event = on_event

    # ---------------- 主入口 ---------------- #
    def run(
        self,
        question: str,
        *,
        seed_passages: Optional[list] = None,
    ) -> tuple[KnowledgeState, LoopStats]:
        """执行完整的多跳流程。

        Args:
            seed_passages: 主链路**已经检索到**的证据。传进来可以省掉
                第一跳的重复检索 —— 这是把 loop 挂在现有链路之后
                （而非替换它）的关键：离线三层只要 ~0.5s，
                已经跑过的结果没有理由丢掉重来。

        Returns:
            (最终知识态, 统计快照)。即使中途全部失败，也**保证**返回一个
            可用的 KnowledgeState（至少含原问题与 seed_passages），
            调用方永远不需要判空。
        """
        state = KnowledgeState(question=question)
        stats = LoopStats()

        if seed_passages:
            state.keep_passages(seed_passages)

        # ---- 0) 冷启动分解 ----
        self._plan(question, state, stats)

        # ---- 0.5) 用 seed 证据先填一轮空槽位 ----
        # 为什么要有这一步：主链路已经召回的证据里，很可能已经包含了
        # planner 标成 unkown（或凭记忆猜错）的那个事实。不先试一次就
        # 直接发起新检索，等于浪费了手头已有的资料，还多烧一跳。
        if seed_passages and state.open_hops:
            self._resolve_open_hop_with(seed_passages, state, stats,
                                        query=question)

        # ---- 1) 迭代 ----
        for _ in range(self.max_hops):
            # 廉价终止（零 LLM 成本）。用 `sufficient` 而非 `complete`：
            # 后者要求**每个**槽位都 grounded，BCZ 150 题实测只有 6%
            # 能达成，91% 的题都是撞 max_hops —— loop 退化成了固定
            # 跑 3 轮的循环。而自然收敛的题正确率是撞上限的 2.8 倍，
            # 说明"能自己判断够了"本身就是个正向信号。
            # 详见 `KnowledgeState.sufficient` 的论证。
            if state.sufficient:
                stats.stop_reason = ("trajectory_complete" if state.complete
                                     else "evidence_sufficient")
                break

            action = self._decide(state, stats)
            if not action:
                # _decide 内部已写好 stop_reason
                break

            stats.hops += 1
            stats.actions.append(action.kind)

            if action.kind == "visit":
                passages = self._do_visit(action, state, stats)
            else:
                stats.sub_queries.append(action.payload)
                state.note_search(action.payload)
                self._emit("loop_hop", f"第 {stats.hops} 跳检索",
                           action.payload)
                try:
                    passages = self.retrieve_fn(action.payload,
                                                top_k=self.hop_top_k)
                except Exception as e:
                    # 检索失败不该终止整个 loop：可能只是这一跳的 query
                    # 太怪，下一跳换个问法也许就通了。
                    self._emit("loop_hop_failed", "本跳检索失败",
                               f"{type(e).__name__}: {e}")
                    continue

            if not passages:
                continue

            state.keep_passages(passages)
            self._absorb(action.payload, passages, state, stats)
        else:
            # for 正常跑满（没 break）→ 是撞了跳数上限
            stats.stop_reason = stats.stop_reason or "max_hops"

        stats.llm_calls = self.budget.llm_calls
        return state, stats

    # ---------------- 角色：Planner ---------------- #
    def _plan(self, question: str, state: KnowledgeState,
              stats: LoopStats) -> None:
        """冷启动：用参数化记忆把问题拆成若干槽位。

        失败时的降级很重要：**放一个以原问题为内容的空槽位**，
        而不是留空 trajectory。因为 Search Agent 是靠"有没有 open_hop"
        来决定要不要继续的，空 trajectory 会让它直接判定"没事可做"，
        loop 退化成 baseline。
        """
        if not self.budget.can_afford("planner", min_seconds=3.0):
            self._fallback_plan(question, state)
            return

        self.budget.reserve("planner")
        try:
            raw = _llm_with_deadline("planner", render_prompt("planner",
                                                        question=question))
        except Exception as e:
            self._emit("loop_plan_failed", "冷启动分解失败",
                       f"{type(e).__name__}: {e}")
            self._fallback_plan(question, state)
            return

        pairs = _QA_RE.findall(raw or "")
        if not pairs:
            self._fallback_plan(question, state)
            return

        for _idx, q, a in pairs:
            q, a = q.strip(), a.strip()
            if not q:
                continue
            state.apply("add", question=q, answer=a or UNKNOWN,
                        source="planner")

        if not state.trajectory:
            self._fallback_plan(question, state)
            return

        m = _PRED_RE.search(raw or "")
        if m:
            pred = m.group(1).strip()
            # planner 的猜测只是**兜底**，不能当成结论。存下来是为了在
            # 所有检索都失败时还有个说法，但它 source=planner，
            # Verifier 会重点核查。
            if pred.lower() not in {UNKNOWN, "unknown"}:
                state.predicted_answer = pred

        stats.planner_ok = True
        self._emit(
            "loop_plan", "查询分解",
            f"{len(state.trajectory)} 个子问题，"
            f"{len(state.open_hops)} 个待检索核实",
        )

    @staticmethod
    def _fallback_plan(question: str, state: KnowledgeState) -> None:
        """planner 不可用时的兜底：把原问题本身当作唯一槽位。

        这样 loop 至少还能跑成"检索 → 蒸馏 → 判断够不够"的单跳增强版，
        不会因为分解失败就整个失效。
        """
        if not state.trajectory:
            state.apply("add", question=question, answer=UNKNOWN,
                        source="planner")

    # ---------------- 角色：Search ---------------- #
    def _decide(self, state: KnowledgeState,
                stats: LoopStats) -> Optional[Action]:
        """决定下一步做什么，或返回 None 表示该停了。

        返回 `Action` 而非裸 query：动作空间从"只能再搜一次"扩展到
        "再搜一次 / 深读已有页面"。理由见 `Action` 的文档。

        停止的来源都会写进 `stats.stop_reason`：
          budget  预算不够（不是"不想搜"，是"搜不起"）
          end     Search Agent 判定信息已足够
          repeat  它原地打转，且没有别的角度可换
        """
        if not self.budget.can_afford("search_agent", min_seconds=3.0):
            stats.stop_reason = "budget"
            return None

        candidates = state.visit_candidates()
        self.budget.reserve("search_agent")
        try:
            raw = _llm_with_deadline("search_agent", render_prompt(
                "search_agent",
                question=state.question,
                trajectory=state.as_trajectory_text(),
                history=state.as_search_history_text(),
                pages=state.as_visit_candidates_text(candidates),
            )) or ""
        except Exception as e:
            self._emit("loop_decide_failed", "检索决策失败",
                       f"{type(e).__name__}: {e}")
            stats.stop_reason = "decide_failed"
            return None

        # 先看 visit —— 它是"深读已有页面"，比再搜一次更可能拿到新信息
        vm = _VISIT_RE.search(raw)
        if vm:
            act = self._parse_visit(vm.group(1), candidates, state)
            if act:
                return act
            # visit 解析失败（编号越界/页面已读过）不该直接停：
            # 后面可能还有合法的 <search>，继续往下走。

        m = _SEARCH_RE.search(raw)
        if not m:
            # ⚠️ 这里必须区分三种情况，它们的**处置完全不同**：
            #
            #   raw 非空 + 有 <end>  → 模型判定信息够了，正常收敛
            #   raw 非空 + 无 <end>  → 输出跑偏，保守停止（比瞎猜 query 省）
            #   raw 为空             → **基建故障**，不是模型的判断
            #
            # 第三种最危险：`llm_complete` 返回空字符串的原因是推理模型
            # 的思维链吃光了 max_tokens（见 llm_client 的补救逻辑），
            # 或是超时后被兜底成 ""。把它归入 "unparsable" 会造成
            # **静默降级** —— loop 明明还有预算、还没收敛，却因为一次
            # 失败的调用就停在第 1 跳。
            #
            # 实测证据：一轮评测里 18 次空返回，agentloop 有 3 题
            # hops=1（根本没进 loop）且**全部答错**（0/3），而自然
            # 收敛到 2~3 跳的题胜率 75%。两个数字放在一起，指向的正是
            # 这条静默路径：它把"没问出来"伪装成"不用再问了"。
            if not raw.strip():
                stats.stop_reason = "decide_empty"
                # 【为什么不能就这么停】
                # 决策调用失败时，如果 trajectory 里还有**没被证据支撑**
                # 的槽位，那个槽位的子问题本身就是一个现成的、可独立检索
                # 的 query（Planner 生成时就保证了这一点）。用它兜底，
                # 比因为一次基建抖动就放弃整个 loop 划算得多。
                # 这也让 loop 对"决策模型偶发失灵"具备韧性 ——
                # 决策只是加速器，不该成为单点故障。
                for h in state.open_hops:
                    cand = (h.question or "").strip()
                    if cand and not state.already_searched(cand):
                        # 【为什么分成两个 kind 而不是同一个 kind 两种文案】
                        # 下游要数的是「回退**尝试了几次**」与「真的**接上了几次**」，
                        # 这是两个不同的事件。此前两者共用一个 kind，只靠中文
                        # detail 区分 —— 而 detail 是给人看的文本，不是接口：
                        # 改一个字就会让统计静默归零，而且归零看起来和
                        # “从未发生”一模一样。
                        self._emit("loop_decide_empty_recover",
                                   "检索决策返回空，回退到未解决的子问题",
                                   cand)
                        stats.stop_reason = ""   # 没停，别留下误导的原因
                        return Action("search", cand)
                self._emit("loop_decide_empty_dead_end",
                           "检索决策返回空，且无可回退的子问题",
                           "疑似 max_tokens 不足或超时；本次决策未能接续")
            elif _END_RE.search(raw):
                stats.stop_reason = "end"
            else:
                stats.stop_reason = "unparsable"
            return None

        nq = m.group(1).strip()
        if not nq:
            stats.stop_reason = "empty_query"
            return None

        if state.already_searched(nq):
            # 原地打转：这个 query 的检索意图已被此前某次检索覆盖，
            # 再搜一次结果必然一样。
            #
            # ⚠️ **但不能就这么停**。把"检测到重复"直接等同于"该收尾"
            # 是个方向性错误：99 题实测 loop 有 60% 的题是被 max_hops
            # 掐停、只有 10/99 自然收敛（trajectory_complete），说明
            # 它**远没到信息够了的程度**，只是想不出新角度。此时停 loop
            # 等于把"规划能力不足"当成"信息已充分"。
            #
            # 更何况去重判据加强后（覆盖度判据把命中率从 0/58 提到 6/58），
            # 如果命中就停，加强判据反而会让 loop 更早退出、收益倒退。
            #
            # 换角度按"信息增量"从大到小排：
            #   1) 深读还没读过的候选页面 —— 换的是**动作**，
            #      信息源完全不同，最有可能带来新事实
            #   2) 换一个未解决的子问题 —— 换的是目标，仍是搜索
            for url, title in candidates:
                if not state.already_visited(url):
                    self._emit("loop_repeat_redirect",
                               "检索意图重复，改为深读候选页面", title or url)
                    return Action("visit", url, focus=nq)
            for h in state.open_hops:
                cand = (h.question or "").strip()
                if cand and not state.already_searched(cand):
                    self._emit("loop_repeat_redirect",
                               "检索意图重复，改去检索未解决的子问题", cand)
                    return Action("search", cand)
            # 确实没有别的角度可试了，这才是真该停。
            stats.stop_reason = "repeat"
            return None

        return Action("search", nq)

    def _parse_visit(self, body: str, candidates: list[tuple[str, str]],
                     state: KnowledgeState) -> Optional[Action]:
        """解析 `<visit>编号 | 想找什么</visit>`。

        用**编号**而非让模型直接写 URL：模型手写长 URL 极易出错
        （少一段路径、拼错 slug），而且会给它凭空编造 URL 的机会 ——
        那样 visit 就变成了不受控的任意抓取。用编号则天然限定在
        "此前真实检索到的页面"这个集合内。

        返回 None 表示这次 visit 不可用（编号越界 / 页面已读过），
        调用方应继续尝试其它动作，而不是直接停 loop。
        """
        raw = (body or "").strip()
        if not raw:
            return None
        num, _, focus = raw.partition("|")
        m = re.search(r"\d+", num)
        if not m:
            return None
        idx = int(m.group()) - 1              # 提示词里的编号从 1 开始
        if not (0 <= idx < len(candidates)):
            return None
        url, title = candidates[idx]
        if state.already_visited(url):
            return None                        # 读过了，再读没有增量
        self._emit("loop_visit", "深读候选页面", f"{title or url}")
        return Action("visit", url, focus=focus.strip() or state.question)

    def _do_visit(self, action: Action, state: KnowledgeState,
                  stats: LoopStats) -> list:
        """执行深读：抓全文 → 按 focus 选窗口 → 包成 Passage。

        【为什么要包成 Passage 而不是直接塞文本】
        下游 `_absorb`（蒸馏）与 evidence 归因都按 Passage 的
        `text/url/title` 取值。返回同构对象，深读结果才能自动获得
        引用编号与来源面板，不需要在下游到处加分支。

        任何失败都返回空列表：深读是**增强**而非必需，
        失败只该让这一跳空转，不该终止 loop（与 L4 抓取同一策略）。
        """
        state.note_visit(action.payload)
        try:
            from src.tools.browser import (
                FOCUS_WINDOW_CHARS, FOCUS_WINDOW_COUNT,
                fetch_page, focus_windows,
            )
        except Exception as e:                                  # noqa: BLE001
            self._emit("loop_visit_failed", "深读模块不可用",
                       f"{type(e).__name__}: {e}")
            return []

        try:
            # 抓全文（给一个远大于窗口的上限），再由 focus_windows 选段。
            # 不能在这里就截断到 2500 —— 那正是 L4 现有做法丢答案的原因。
            full = fetch_page(action.payload,
                              max_chars=VISIT_FETCH_MAX_CHARS) or ""
        except Exception as e:                                  # noqa: BLE001
            self._emit("loop_visit_failed", "深读抓取失败",
                       f"{type(e).__name__}: {e}")
            return []

        if not full.strip():
            self._emit("loop_visit_empty", "深读未取到正文", action.payload)
            return []

        text = focus_windows(full, _content_tokens_for_focus(action.focus))
        if not text.strip():
            return []

        self._emit("loop_visit_ok", "深读完成",
                   f"全文 {len(full)} 字 → 取 {len(text)} 字")
        title = ""
        for url, t in state.visit_candidates():
            if url == action.payload:
                title = t
                break
        return [_VisitPassage(text=text, url=action.payload, title=title)]

    # ---------------- 角色：Summary + Update ---------------- #
    def _absorb(self, query: str, passages: list, state: KnowledgeState,
                stats: LoopStats) -> None:
        """蒸馏 → 写回。这是 loop 产生正收益的关键环节。"""
        fact, cites = self._distill(query, passages)
        if not fact:
            stats.no_info += 1
            stats.ops.append("noop")
            return

        stats.distilled += 1
        op = self._update(query, fact, cites, state)
        stats.ops.append(op)

    def _distill(self, query: str,
                 passages: list) -> tuple[str, list[int]]:
        """把一批 passage 压成一句事实（外加它的引用编号）。

        注意这里**复用** `build_evidence_block`：蒸馏器读到的同样是
        不可信的网页内容，injection 防护不能只做在最终 summary 一处。
        用较小的预算（3000 字）是因为蒸馏只需要够抽出一句话，
        给太多反而稀释注意力、拖慢单跳。
        """
        if not self.budget.can_afford("summary_extract", min_seconds=3.0):
            return "", []

        block, _ = build_evidence_block(passages, max_total_len=3000,
                                        max_doc_len=800)
        if not block:
            return "", []

        self.budget.reserve("summary_extract")
        try:
            raw = _llm_with_deadline("summary_extract", render_prompt(
                "summary_extract", query=query, documents=block,
            )) or ""
        except Exception as e:
            self._emit("loop_distill_failed", "证据蒸馏失败",
                       f"{type(e).__name__}: {e}")
            return "", []

        m = _EVIDENCE_RE.search(raw)
        # 没有标签时退化为整段文本：模型偶尔会漏标签，
        # 但内容本身通常是对的，直接丢掉太浪费一次调用。
        fact = (m.group(1) if m else raw).strip()

        if not fact or NO_INFO in fact:
            return "", []

        cites = [int(n) for n in _CITE_RE.findall(fact)]
        return fact, cites

    def _update(self, query: str, fact: str, cites: list[int],
                state: KnowledgeState) -> str:
        """把蒸馏出的事实写回 trajectory。

        降级路径很关键：Update Agent 不可用时**不能直接丢弃**这条事实
        （那样蒸馏就白做了）。退化为"填第一个空槽位，没有空槽位就追加"，
        这是一个足够好的启发式 —— 毕竟我们本来就是为了填某个槽位
        才发起这次检索的。
        """
        if not self.budget.can_afford("update_agent", min_seconds=2.0):
            return self._fallback_update(query, fact, cites, state)

        self.budget.reserve("update_agent")
        try:
            raw = _llm_with_deadline("update_agent", render_prompt(
                "update_agent",
                question=state.question,
                trajectory=state.as_trajectory_text(),
                query=query,
                evidence=fact,
            )) or ""
        except Exception:
            return self._fallback_update(query, fact, cites, state)

        m = _JSON_RE.search(raw)
        if not m:
            return self._fallback_update(query, fact, cites, state)

        try:
            plan = json.loads(m.group(0))
        except Exception:
            return self._fallback_update(query, fact, cites, state)

        op = str(plan.get("op", "")).strip().lower()
        answer = str(plan.get("answer", "") or fact).strip()

        if op == "update":
            idx = plan.get("index")
            # LLM 给的是 1-based 编号（prompt 里 trajectory 就是从 1 编的），
            # KnowledgeState 用 0-based。不减 1 会系统性地改错条目 ——
            # 这类 off-by-one 极其隐蔽，因为它不报错，只是默默改错一行。
            try:
                idx0 = int(idx) - 1
            except (TypeError, ValueError):
                idx0 = None
            r = state.apply("update", index=idx0, answer=answer,
                            citations=cites, source="search")
            if r != "noop":
                return r
            # update 被拒（例如目标已有证据）→ 试试字面印证补救

        if op == "add":
            q = str(plan.get("question", "") or query).strip()
            return state.apply("add", question=q, answer=answer,
                               citations=cites, source="search")

        if op == "confirm":
            try:
                idx0 = int(plan.get("index")) - 1
            except (TypeError, ValueError):
                idx0 = None
            r = state.apply("confirm", index=idx0, citations=cites)
            if r != "noop":
                return r
            # 指错了编号 → 落到下面的字面匹配补救

        # ==========================================================
        # NOOP / confirm 失败后的**零成本补救**
        # ==========================================================
        # 实测踩到的浪费：planner 猜「CEO = 蒂姆·库克」（对但无证据），
        # loop 去搜并成功拿到了印证材料，Update Agent 却按
        # "只是重复轨迹里已有的内容"判成 NOOP —— 那一跳的钱白付了，
        # 槽位仍是未核实，losp 只能一路跑到 max_hops。
        #
        # 既然蒸馏结果已经在手上，用纯字符串匹配（微秒级、零 LLM）
        # 再看一眼它是否印证了某个待核实槽位，比白费那一跳划算得多。
        confirmed = state.confirm_matching(fact, citations=cites)
        if confirmed != "noop":
            return confirmed

        # ==========================================================
        # 最后一道：别把已经蒸馏出来的事实扁白扔掉
        # ==========================================================
        # 【为什么需要这一步】BCZ 150 题实测：ops 里 noop 占 209/284
        # = 74%，而全部 371 个 hop 里只有 75 个（20%）是 grounded 的。
        # 这两个数字合起来说明：**检索和蒸馏的钱付了，事实却没能写回
        # 知识态**。槽位永远升不到 grounded，loop 就只能撞 max_hops，
        # 而最终作答时 trajectory 里还是一片 unkown。
        #
        # Update Agent 判 NOOP 的典型原因是"这条事实没有直接回答某个
        # 子问题"—— 但那不等于它没价值，多跳链路上的中间事实本来就很少
        # 能直接对应到某一行。
        #
        # 【为什么必须配相关性守卫】无条件写回比丢弃更糟：一条跑题的
        # 事实会被标成 source="search"（可信度最高）并污染知识态，
        # 还会让 sufficient 提前成立、loop 提前退出。所以只写入
        # **意图确实相关**的那个槽位（见 `relevant_to`），
        # 且只填**还没有证据支撑**的槽位，不覆盖已有结论。
        for h in state.open_hops:
            if state.relevant_to(h, fact):
                idx = state.trajectory.index(h)
                r = state.apply("update", index=idx, answer=fact,
                                citations=cites, source="search")
                if r != "noop":
                    return r

        return "noop"

    @staticmethod
    def _fallback_update(query: str, fact: str, cites: list[int],
                         state: KnowledgeState) -> str:
        """Update Agent 不可用时的启发式写回。"""
        open_hops = state.open_hops
        if open_hops:
            idx = state.trajectory.index(open_hops[0])
            return state.apply("update", index=idx, answer=fact,
                               citations=cites, source="search")
        return state.apply("add", question=query, answer=fact,
                           citations=cites, source="search")

    # ---------------- 用 seed 证据填槽位 ---------------- #
    def _resolve_open_hop_with(self, passages: list, state: KnowledgeState,
                               stats: LoopStats, *, query: str) -> None:
        """用**已有**证据尝试填第一个待核实的槽位（不发起新检索）。

        注意"待核实"包含两类：完全空的（unkown），以及 planner 凭记忆
        猜过但没有证据支撑的。后者同样要核实 —— 否则那个"莫比尔 vs
        罗伯茨代尔"式的幻觉就会一路混到最终答案里。
        """
        open_hops = state.open_hops
        if not open_hops:
            return
        target = open_hops[0]
        fact, cites = self._distill(target.question, passages)
        if not fact:
            stats.no_info += 1
            return
        stats.distilled += 1
        idx = state.trajectory.index(target)
        op = state.apply("update", index=idx, answer=fact,
                         citations=cites, source="search")
        stats.ops.append(f"seed:{op}")

    # ---------------- 事件 ---------------- #
    def _emit(self, stage: str, title: str, detail: str = "") -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(stage, title, detail)
        except Exception:
            # 事件回调是观测通道，永远不该影响主流程
            pass
