# pipeline/knowledge.py
"""KnowledgeState：多跳检索的结构化知识态（证据蒸馏的载体）。

════════════════════════════════════════════════════════════════════════
为什么这个模块必须先于 loop 落地
════════════════════════════════════════════════════════════════════════
本仓库 `evals/run_multihop_eval.py` 的三臂对照给出了一个非常干净的
反例：`suggest3`（loop agent）相对 `baseline` 的准确率变化是

    GAIA+BCZ (n=40) : 32.50%  →  32.50%     平均跳数 1.00 → 1.82
    GAIA     (n=24) : 20.83%  →  20.83%     平均跳数 1.00 → 1.38
    BCZ      (n=24) : 12.50%  →  12.50%     平均跳数 1.00 → 1.25

**准确率一题没变，白烧了 0.8 跳的 LLM。** 原因就在那个 arm 的一行代码：

    passages = _dedup(passages + list(r.retrieve(nq).passages))

它**只累加、不蒸馏**。后果有两个，都是致命的：

1. **预算倒序淘汰**（隐蔽且严重）
   `evidence.build_evidence_block()` 的总预算是 8000 字，超了就 `break`。
   多跳每跳追加 5 段 × 上千字，第 2 跳之后就撑满了。而 `break` 是
   **按顺序**丢弃后面的 —— 恰恰后面几跳才是解题关键（前面几跳只是
   在找中间实体）。等于"越重要的越先被砍"。

2. **噪声累积**
   多跳的中间结果里，绝大部分文本是为了定位下一个实体，一旦实体拿到
   就没有价值了。把它们全部留在 context 里，只会稀释模型注意力。

`dedup.py` 的近重去重 + MMR 解决不了这个问题：它是**词面/向量层面**的
去噪，无法把"三段讲 Tim Cook 的网页"压缩成"Tim Cook 出生于阿拉巴马州
罗伯茨代尔"这一句事实。**去重 ≠ 蒸馏。**

════════════════════════════════════════════════════════════════════════
解法：把 context 从 O(跳数 × 8000字) 降到 O(跳数 × 一句话)
════════════════════════════════════════════════════════════════════════
维护一个结构化状态：

    {
      "question": 原始问题,
      "trajectory": [(子问题, 子答案), ...],   ← 每跳只写一句蒸馏后的事实
      "predicted_answer": 当前最佳答案,
    }

并支持两种更新操作（这一点很关键，只有 append 是不够的）：

    ADD    —— 引入了确实必要的新逻辑跳时追加
    UPDATE —— **原地改正**之前那一跳的幻觉/模糊信息

为什么必须有 UPDATE：Planner 冷启动时用参数化记忆猜的子答案经常是错的
（或者是 `unkown`）。如果只能 ADD，错误答案会永远留在 trajectory 里，
后续所有跳都在一个错误前提上推理。UPDATE 让状态可以自我修正。

本模块只负责**数据结构与纯函数**，不含任何 LLM 调用 ——
调用侧在 `pipeline/agent_loop.py`。这样这里可以被完整单测覆盖。

════════════════════════════════════════════════════════════════════════
⚠️ 重要负面结论：提高 grounded 比例**不是**有效的优化方向
════════════════════════════════════════════════════════════════════════
本模块的大量设计（open_hops 用 grounded 判据、confirm 操作、NOOP 兜底
写回…）都指向同一个目标："让更多槽位拿到证据支撑"。这个方向看起来有
强证据支持 —— BCZ v17（n=578）聚合数据：

    grounded=0   正确 9.2%
    grounded=1   正确 15.3%
    grounded=2+  正确 31.3%      ← 3.4 倍

**但这是混淆。** 按「同题在 baseline 臂是否答对」分层（baseline 不跑
loop，它的对错纯粹反映题目难度）后，效应消失：

    难题(baseline 错, n=499)  grounded1+ 6.6%  vs  grounded0 5.9%
                              Fisher p=0.85   ← 毫无效应
    易题(baseline 对, n= 79)  grounded1+73.7%  vs  grounded0 50.0%
                              Fisher p=0.062  ← 也不显著
    GAIA v18 四个格子同样全部不显著（p=0.055 / 0.059）

即：聚合层面的相关性主要由「简单题既容易 grounded 也容易答对」驱动。
在真正需要帮助的难题上，grounded 与答对**无关**。

（这与 commit 78dc143 证伪「收敛正确率高 3 倍」是同构的错误 ——
同一个项目、同一类陷阱。任何"X 与正确率强相关"的观察，在这个代码库里
都必须先按题目难度分层再下结论。）

════════════════════════════════════════════════════════════════════════
真正的瓶颈：检索回来的文本里**没有答案**
════════════════════════════════════════════════════════════════════════
BCZ v17 难题子集（n=485）：

    蒸馏事实里包含 gold 的        9 题 =  1.9%
      └─ 其中最终答对            6/9  = 66.7%      ← 生成端没问题
    没包含 gold 的              476 题
      └─ 最终答对              25/476 =  5.3%

而 loop 确实在"提升覆盖度"：cov 中位 0.256 → cov_final 0.389，
403/499 题都有增量，cov≥0.5 的比例从 1.8% 涨到 22.4%。
**但 cov_final≥0.5 的 112 道难题正确率也是 6.2%，与整体完全相同。**

结论：cov 涨的是"话题相关的文本量"，不是"答案的命中率"。
拿到答案时生成端表现良好（66.7%），所以优化蒸馏/写回/跳数都动不了
大盘 —— 它们服务的是"把已看到的信息利用好"，而 98% 的难题压根没看到。
这也解释了 loop 在 GAIA 上为何**显著变差**（-22 题 p=0.0038，
见 99ffb05）：多跳拿回更多无答案的相关文本，只是稀释了注意力。

──────────────────────────────────────────────────────────────────────
决定性对照实验（/tmp 探针，20 道 baseline+loop 都答错的难题）
──────────────────────────────────────────────────────────────────────
把 gold 人为写进证据，其余链路不变，跑真实 summary：

    证据里注入 gold   19/20 = 95.0%
    仅有干扰文本       2/20 = 10.0%

同一批题、同一个模型、同一套 prompt，差别只在"证据里有没有答案"。
95% vs 10% —— 生成端**完全不是**瓶颈。

（少数注入后仍失败的案例也有诊断价值：gold 是「掷筊」而题面问的是
另一件事时，模型会忽略这条证据去答自己认为对的答案。说明注入的证据
若与题面语义不匹配，模型有正确的怀疑能力，不是盲目复读。）

⇒ 任何不改变"检索能否命中答案"的改动，在难题上的期望收益都接近 0。
  这包括：加跳数、改写回策略、换更强的 summary 模型、调 prompt。
  要动大盘，只能从召回侧入手（搜索源、query 改写、rerank）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Literal, Optional

# 蒸馏结果里残留的引用编号。必须在渲染给模型前剥掉 ——
# 每跳的 evidence block 都各自从 1 开始编号，跨块不可比。
# 详见 `KnowledgeState.as_trajectory_text` 的 strip_citations 说明。
_CITE_MARK_RE = re.compile(r"\s*\[\d{1,2}(?:\s*,\s*\d{1,2})*\]")

# 子答案为"未知"的标记。与 Planner prompt 里要求模型输出的字面量一致。
# 故意用这个拼写（而非 unknown）：与 M-ASK 论文的协议对齐，
# 且降低与正文里出现的普通英文单词 "unknown" 混淆的概率。
UNKNOWN = "unkown"

UpdateOp = Literal["add", "update", "confirm", "noop"]


@dataclass
class Hop:
    """trajectory 里的一步：一个子问题 + 它的（蒸馏后的）子答案。

    Fields:
        question: 子问题。必须是可独立检索的完整问句。
        answer:   子答案。`UNKNOWN` 表示这一跳还没解出来，
                  是 Search Agent 下一步该去填的槽位。
        source:   这条事实是怎么来的 —— "planner"（参数化记忆猜的，
                  可信度低）/ "search"（检索证据蒸馏来的，可信）。
                  区分它很重要：Verifier 只需要重点核查 planner 来源的条目。
        citations: 支撑这条事实的证据 id（对应 evidence block 的 doc id）。
    """

    question: str
    answer: str = UNKNOWN
    source: str = "planner"
    citations: list[int] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        """这一跳是否已经拿到有效答案。"""
        a = (self.answer or "").strip()
        if not a:
            return False
        # 大小写不敏感，且同时挡住 unknown 的正确拼写 —— 模型经常"纠正"
        # 我们的拼写，若只比对 UNKNOWN 会漏掉一半。
        return a.lower() not in {UNKNOWN, "unknown", "未知", "不详", "n/a"}

    @property
    def grounded(self) -> bool:
        """这一跳的答案是否**有证据支撑**（而非模型凭记忆猜的）。

        ════════════════════════════════════════════════════════════════
        为什么必须把 grounded 与 resolved 分开
        ════════════════════════════════════════════════════════════════
        实测踩到的坑：问「苹果公司现任CEO的出生地」，Planner 一次调用就
        把两个槽位都"填满"了：

            <q1>苹果现任CEO是谁</q1><a1>蒂姆·库克</a1>          ← 对
            <q2>库克的出生地</q2><a2>阿拉巴马州莫比尔</a2>       ← 错

        正确答案是**罗伯茨代尔**（莫比尔是他成长的地方）。而因为两个槽位
        都"有答案"，`complete` 立即为真，loop **一次检索都没发起**就退出了
        —— 4.5s、1 次 LLM 调用，然后交出一个幻觉。

        这恰恰是最危险的失败模式：**看起来极其高效，实际完全没干活**。
        Planner 的 prompt 已经要求"不确定就写 unkown"，但模型对自己的
        参数化记忆天然过度自信，这个指令靠不住。

        所以：`source == "planner"` 的答案只是**待核查的假设**，
        不能算作已完成。只有检索证据蒸馏出来的（source == "search"）才算。
        """
        return self.resolved and self.source == "search"

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "source": self.source,
            "citations": list(self.citations),
        }


@dataclass
class KnowledgeState:
    """一轮多跳检索的全部"已知信息"，替代无边界累积的 passages 列表。

    这是各角色之间**唯一**的通信媒介（对应 M-ASK 的 shared knowledge
    state）：Planner 初始化它，Search 读它决定下一跳，Summary 往里
    写蒸馏后的事实，Answer 读它合成最终答案。

    为什么不直接传 passages：见模块顶部说明。一句话是——
    passages 是"原料"，KnowledgeState 是"半成品"，
    loop 里传递半成品才不会撑爆预算。
    """

    question: str
    trajectory: list[Hop] = field(default_factory=list)
    predicted_answer: str = ""

    # 已经搜过的 query。用于抑制 Search Agent 原地打转 ——
    # 实测 planner 很容易反复给出语义等价的 next_query，
    # 不挡住就会把预算烧在同一跳上。
    search_history: list[str] = field(default_factory=list)

    # 保留少量**原始** passage 供最终作答时引用归因用。
    # 注意：这里存的是"被 Summary 判定为有用"的那些，不是全量。
    kept_passages: list = field(default_factory=list)

    # 已经深读（visit）过的页面 url。与 search_history 同理：
    # 不挡住就会反复深读同一个页面，而深读比检索更贵（要抓全文）。
    visited_urls: list[str] = field(default_factory=list)

    # ---------------- 查询 ---------------- #
    @property
    def open_hops(self) -> list[Hop]:
        """尚未**有证据支撑**的跳 —— Search Agent 的工作队列。

        ⚠️ 判据是 `grounded` 而非 `resolved`：Planner 凭参数化记忆填的
        答案只是待核查的假设（见 `Hop.grounded` 里那个"莫比尔 vs
        罗伯茨代尔"的实测案例），必须去检索核实。若用 `resolved`，
        loop 会在 planner 一次调用后就自认为完事，**一次检索都不发起**。
        """
        return [h for h in self.trajectory if not h.grounded]

    @property
    def resolved_hops(self) -> list[Hop]:
        """有答案的跳（含 planner 猜的）。"""
        return [h for h in self.trajectory if h.resolved]

    @property
    def grounded_hops(self) -> list[Hop]:
        """有证据支撑的跳。"""
        return [h for h in self.trajectory if h.grounded]

    @property
    def complete(self) -> bool:
        """所有子问题都已由**检索证据**解出。

        注意这**不等于**"可以作答了"：trajectory 本身可能分解得不对。
        它只是 loop 的一个廉价终止信号（零 LLM 成本），
        真正的充分性判断交给 Search Agent。
        """
        return bool(self.trajectory) and not self.open_hops

    @property
    def sufficient(self) -> bool:
        """证据是否**足以作答**（比 `complete` 宽松的收敛判据）。

        ════════════════════════════════════════════════════════════════
        为什么需要一个比 complete 更宽松的判据
        ════════════════════════════════════════════════════════════════
        `complete` 是 all-or-nothing：**每一个**槽位都必须 grounded。
        BrowseComp-zh 150 题实测，这个判据几乎从不成立：

            stop_reason:  max_hops 136 (91%) / trajectory_complete 9 (6%)
            总 hop 371，其中 grounded 仅 75 (20%)

        也就是说 loop 实际上退化成了**固定跑 3 轮**的循环，
        而不是一个会自己判断"够了"的 agent。代价是双重的：
          * 效率：91% 的题都要烧满 3 跳（agentloop 均 20.5s / P90 33.5s）
          * 质量：自然收敛的题正确率 33.3%，撞上限的只有 11.8%（2.8 倍）

        根因是 trajectory 的分解粒度不可控 —— Planner 经常拆出 4 个槽位，
        其中 2 个是"背景性"的（拆出来只是为了铺垫，本身没有独立答案，
        检索也填不上）。要求它们全部 grounded 等于要求 loop 永远不停。

        ════════════════════════════════════════════════════════════════
        判据：主干已被证据支撑，且剩下的槽位已经试过但填不上
        ════════════════════════════════════════════════════════════════
        两个条件同时满足才算充分：
          ① 至少有 1 个槽位已 grounded —— 保证不是空手收敛；
          ② 剩下的 open_hop 都已经被检索过 —— 保证不是"还没试就放弃"。

        条件②是关键的防退化设计：没有它，loop 会在第 1 跳刚填上一个槽位
        时就自认为够了，退化回 baseline。有了它，"充分"的含义变成
        **"该搜的都搜过了，剩下的搜不出来"**，这才是一个 agent 应有的
        停止条件 —— 停在"无进展"而不是停在"次数用完"。

        ⚠️ 条件①曾经写成"至少一半槽位 grounded"，v8 实测**不可用**：
        grounded 比例本身只有 22%，"过半"几乎从不成立，新判据形同虚设
        （max_hops 仍占 85%）。而条件②已经承担了防退化的职责 ——
        它要求所有剩余槽位都真的搜过了，此时再要求"过半"只是让 loop
        白烧剩下的跳数，因为那些槽位已经被证明搜不出来。
        """
        if not self.trajectory:
            return False
        if self.complete:
            return True
        if not self.grounded_hops:
            return False
        # 剩余未解决的槽位是否都已经尝试检索过
        return all(self.already_searched(h.question) for h in self.open_hops)

    def relevant_to(self, hop: "Hop", fact: str,
                    *, threshold: float = 0.15) -> bool:
        """这条蒸馏出的事实，与某个槽位的子问题是否相关。

        用途：`agent_loop._update` 判 NOOP 后，要把事实兜底写进某个空
        槽位。没有这道守卫的话，一条跑题的事实会被硬塞进槽位并标成
        `source="search"`（可信度最高），比留空更糟 —— 那是**用噪声
        污染知识态**。

        ════════════════════════════════════════════════════════════════
        判据方向：必须是「事实覆盖了问题多少」，且阈值必须低
        ════════════════════════════════════════════════════════════════
        ⚠️ 第一版把阈值定在 0.34，实测**完全不可用** —— 真实数据上
        覆盖度只有 0.00~0.05，等于这道门谁也过不去：

            子问题「蒂姆库克的出生地是哪里」+ 事实「罗伯茨代尔」→ 0.00
            子问题（71字的化学品描述）      + 事实「…甲氨蝶呤」  → 0.05

        原因是**答案天然不含问题里的词**：检索要找的就是问题里没有的
        那个新实体，它当然不会重复问题的措辞。用高阈值等于要求
        「答案必须复述问题」，与检索的目的正好相反。

        v8 实测后果：grounded 比例仅从 17% 升到 22%，noop 仍占 23/33，
        max_hops 仍占 85% —— 兜底写回形同虚设。

        修正：阈值降到 0.15，且取**双向**覆盖度的较大值。
          * `_intent_coverage(fact, hop.question)` —— 事实覆盖了问题的
            主题词（问「库克出生地」，事实里出现「库克」即可）
          * `_intent_coverage(hop.question, fact)` —— 反向，用于事实很短
            （只有一个实体名）时，此时分母小、更容易反映真实相关性
        取 max 而非 min：这道守卫的目的是**挡住明显跑题的**，不是精确
        排序。跑题事实在两个方向上都接近 0，一个 0.15 的下限足以分开；
        而任何一个方向达标都说明二者确实谈论同一件事。
        """
        if not fact or not hop.question:
            return False
        a = _intent_coverage(fact, hop.question)
        b = _intent_coverage(hop.question, fact)
        return max(a, b) >= threshold

    @property
    def unverified_hops(self) -> list[Hop]:
        """有答案但**只来自 planner 记忆**、尚未被证据核实的跳。

        这批条目是幻觉的高危区。渲染给最终 summary 时会被显式标注
        （见 `as_trajectory_text`），让作答模型知道哪些结论可以直接采信、
        哪些只是待核实的猜测。
        """
        return [h for h in self.trajectory if h.resolved and not h.grounded]

    def already_searched(
        self,
        query: str,
        *,
        threshold: float = 0.85,
        coverage_threshold: float = 0.9,
    ) -> bool:
        """这个 query 是不是已经搜过了（或只是换措辞重搜同一件事）。

        两道判据，命中任一即视为重复：

        1. **词面相似度**（bigram Jaccard ≥ threshold）——挡近乎逐字相同的。
        2. **意图覆盖度**（实词包含度 ≥ coverage_threshold）——挡换措辞的。

        【为什么必须加第 2 道 —— 第 1 道实测完全失效】
        99 题评测里 58 对同题子查询，按 Jaccard 0.85 判定**挡住 0 对**。
        而 loop 有 60% 的题是被 max_hops 强行掐停、而非自然收敛，
        第 3 跳只产出 2 个 grounded 事实 —— 跳数烧在了换措辞上。
        典型现场（都是严格子集，纯信息损失）：
            A: OpenReview NeurIPS 2022 accepted papers author Yuri recommendation
            B: OpenReview NeurIPS 2022 accepted papers author Yuri
            A: Tropicos ID Helotiales   /   B: Tropicos Helotiales
        Jaccard 分别只有 0.71 / 0.80，全部漏过；包含度都是 1.00。

        【为什么不是把 Jaccard 阈值调低就完事】
        调到 0.7 会误杀真正不同的查询（见 `_intent_coverage` 的论证：
        "Life Science" vs "Health Sciences" 是两个学科，Jaccard 恰好 0.70）。
        两道判据测的是不同东西，缺一不可。

        用字符/集合运算而非向量相似度：零依赖、微秒级，而 loop 的每一跳
        都要判一次；要挡的"原地打转"本来就是词面与集合层面的问题。
        """
        q = _normalize(query)
        if not q:
            return True                     # 空 query 视为"搜过"，直接挡掉
        for prev in self.search_history:
            p = _normalize(prev)
            if p == q:
                return True
            if _jaccard(p, q) >= threshold:
                return True
            if _intent_coverage(prev, query) >= coverage_threshold:
                return True
        return False

    # ---------------- 变更 ---------------- #
    def note_search(self, query: str) -> None:
        """登记一次已发起的检索。"""
        if query and query not in self.search_history:
            self.search_history.append(query)

    def confirm_matching(self, fact: str, *,
                         citations: Optional[list[int]] = None) -> str:
        """若某条未核实的答案在这段证据里出现了，就把它升级为已核实。

        这是 `confirm` 的**零 LLM 成本**版本，用于 Update Agent 判成
        NOOP 之后的补救：既然已经花钱检索并蒸馏出了一句事实，
        就顺手用纯字符串匹配看看它是否印证了某个待核实的槽位 ——
        比再调一次 LLM 便宜得多，也比让那一跳白费好得多。

        匹配用归一化后的子串包含：蒸馏出的事实通常是
        "蒂姆·库克是苹果公司现任CEO"，而槽位答案是"蒂姆·库克"，
        属于包含关系而非相等。要求答案至少 2 字以避免"是"这种
        单字答案造成的偶然命中。
        """
        key = _normalize(fact)
        if not key:
            return "noop"
        for h in self.unverified_hops:
            ak = _normalize(h.answer)
            if len(ak) >= 2 and ak in key:
                idx = self.trajectory.index(h)
                return self.apply("confirm", index=idx, citations=citations)
        return "noop"

    def apply(
        self,
        op: UpdateOp,
        *,
        question: str = "",
        answer: str = "",
        index: Optional[int] = None,
        source: str = "search",
        citations: Optional[list[int]] = None,
    ) -> UpdateOp:
        """对 trajectory 施加一次更新，返回**实际执行**的操作。

        返回值可能与入参不同（例如请求 add 但发现是重复子问题 →
        退化为 update）。调用方应以返回值为准做日志/计数，
        否则会得到"明明 add 了 5 次，trajectory 只长了 2 条"的困惑。

        Args:
            op:       "add" 追加新跳 / "update" 原地修正 /
                      "confirm" 证据印证了已有答案（只升级可信度，不改文字）/
                      "noop" 什么都不做。
            index:    op="update"/"confirm" 时指定改哪一条；None 则按
                      question 匹配，再匹配不到就退化成 add（因为
                      "要改的东西不存在"通常意味着这其实是一条新事实）。
        """
        cites = list(citations or [])

        if op == "noop":
            return "noop"

        if op == "confirm":
            # ════════════════════════════════════════════════════════
            # 为什么需要一个独立的 confirm 操作
            # ════════════════════════════════════════════════════════
            # 实测踩到的问题：planner 猜「苹果CEO = 蒂姆·库克」（对的，
            # 但没有证据），loop 于是去搜「苹果公司 CEO 蒂姆·库克」并
            # 成功召回了印证材料 —— 然而 Update Agent 按"只是重复轨迹里
            # 已有的内容"判成 NOOP，那一跳的成本白付，槽位仍是未核实，
            # loop 只能一路跑到 max_hops 才停。
            #
            # 根因是操作集不完备：ADD 是"新增"、UPDATE 是"改正"，
            # 但"证据印证了已有说法"既不新增也不改正 —— 缺一个把
            # **可信度**从 planner 升到 search 的操作。
            target = self._locate(index, question)
            if target is None or not target.resolved:
                return "noop"
            if target.grounded:
                return "noop"          # 本来就有证据，无需再升级
            target.source = "search"
            target.citations = cites or target.citations
            return "confirm"

        if op == "update":
            target = self._locate(index, question)
            if target is not None:
                # 只有拿到**有效**答案才覆盖。否则一次失败的检索会把
                # 之前好不容易解出来的事实擦成 UNKNOWN —— 这是纯粹的倒退。
                probe = Hop(question=target.question, answer=answer)
                if probe.resolved:
                    # ⚠️ 降级保护：**不允许** planner 的猜测覆盖已经
                    # 有证据支撑的结论。source 的可信度是有序的
                    # （search > planner），反向覆盖等于用记忆推翻证据。
                    if target.grounded and source != "search":
                        return "noop"
                    target.answer = answer
                    target.source = source
                    target.citations = cites or target.citations
                    if question:
                        target.question = question
                    return "update"
                return "noop"
            # 找不到目标 → 当成新事实追加（见 docstring）
            op = "add"

        if op == "add":
            if not question:
                return "noop"
            # 同一个子问题不重复追加：Search Agent 换个措辞问同一件事
            # 是很常见的，不挡住 trajectory 会迅速膨胀成噪声。
            dup = self._locate(None, question)
            if dup is not None:
                probe = Hop(question=dup.question, answer=answer)
                if probe.resolved and not dup.grounded:
                    # 已有槽位但尚无证据支撑（空槽位，或 planner 猜的）
                    # → 用这次的检索结果把它**升级**为有据可依。
                    # 判据用 grounded 而非 resolved：否则 planner 猜过的
                    # 条目会被当成"已填好"，检索到的真实证据反被丢弃。
                    if source == "search" or not dup.resolved:
                        dup.answer = answer
                        dup.source = source
                        dup.citations = cites or dup.citations
                        return "update"
                return "noop"
            self.trajectory.append(Hop(
                question=question, answer=answer or UNKNOWN,
                source=source, citations=cites,
            ))
            return "add"

        return "noop"

    def _locate(self, index: Optional[int],
                question: str) -> Optional[Hop]:
        """定位 trajectory 里的目标条目。**0-based** index。

        ⚠️ 调用方必须先把 LLM 给的 1-based 编号减 1
        （见 agent_loop._update）。这里不做转换，是为了让"用哪种基"
        只有一个说法 —— 两处都做转换是这类 off-by-one 的经典成因。

        两级定位：
          1. index 精确命中（优先，因为 Update Agent 就是按编号指的）；
          2. 退回按 question 归一化匹配 —— 模型经常给错编号但
             把子问题重述得八九不离十，此时按内容找回来比放弃更好。
        """
        if index is not None and 0 <= index < len(self.trajectory):
            return self.trajectory[index]

        if question:
            key = _normalize(question)
            if key:
                for h in self.trajectory:
                    hk = _normalize(h.question)
                    # 完全相同，或高度相似（措辞微调不该被当成新问题）
                    if hk == key or _jaccard(hk, key) >= 0.85:
                        return h
        return None

    def keep_passages(self, passages: Iterable, *, limit: int = 12) -> None:
        """保留一批原始 passage 供最终引用归因。

        为什么还要留原文：`trajectory` 里是蒸馏后的一句话，
        它**没有 url**，无法支撑 `[n]` 引用与来源面板。
        所以证据流其实是双轨的：
            trajectory  → 喂给模型做推理（省 token）
            kept_passages → 喂给 evidence block 做归因（保 url）

        `limit` 防止这条"逃生通道"变成第二个无边界累积点。
        用 url+前缀去重，保序保留先到的。
        """
        seen = {
            (getattr(p, "url", ""), (getattr(p, "text", "") or "")[:80])
            for p in self.kept_passages
        }
        for p in passages:
            if len(self.kept_passages) >= limit:
                break
            key = (getattr(p, "url", ""), (getattr(p, "text", "") or "")[:80])
            if key in seen:
                continue
            seen.add(key)
            self.kept_passages.append(p)

    # ---------------- visit 支持 ---------------- #
    def visit_candidates(self, *, limit: int = 6) -> list[tuple[str, str]]:
        """可供深读的候选页面 `[(url, title), ...]`。

        【为什么候选来自 kept_passages，而不是让模型自己想 URL】
        实测 GAIA L1+L2 共 99 题，**题面自带 URL 的是 0 题** ——
        （我原先以为"大量题目形如打开某个页面"，实测推翻了这个判断。）
        所以 URL 只能来自此前检索到的结果。让模型凭记忆写 URL 会
        既容易拼错、又给了它编造不存在页面的空间。

        【为什么深读有价值 —— L4 已经抓过页面了，但只抓了开头】
        `layers.py` 的 L4 用 `max_chars=2500` 取正文**开头**，而实测
        真实页面长度：

            Mercedes_Sosa 17,747 字   Dragon    80,519 字
            Doctor_Who   158,851 字   Vietnam  195,447 字

        2500 字往往只覆盖导语和目录，而"第 N 张专辑""某年发生什么"
        这类事实都在中后段（实测 'Cantora' 在第 8,216 字）。
        所以 visit 的增量不是"能抓页面"，而是**能读到页面的正确位置**
        （见 `browser.focus_windows`）。

        按 kept_passages 顺序（即检索排名）返回，去重。

        ════════════════════════════════════════════════════════════════
        为什么要过滤掉一部分域名
        ════════════════════════════════════════════════════════════════
        BCZ n=20 实测：24 次深读里 11 次（46%）取不到正文
        （`_do_visit` 返回空 → `run()` 里 `if not passages: continue`），
        抓取时间照付、却不产生任何事实。失败的 URL 高度集中在几类
        **结构上就抓不到正文**的站点：

            m.douyin.com/share/...      短视频分享页，正文在 JS 里
            wk.baidu.com / docin.com    文库类，登录墙 + 分页加载
            www.alltrip.cn/...list?p=   聚合列表页，本身没有正文

        这类失败不是网络抖动，**重试多少次都一样**。所以正确的处置
        不是提高抓取成功率，而是根本不把它们放进候选 —— 否则
        Decider 会反复选中它们，每次都白烧一次抓取。

        ⚠️ 只挡"结构性抓不到"的，不挡"内容质量差"的。后者该由
        Decider 自己判断，在这里越权过滤会削弱它的决策空间。
        """
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for p in self.kept_passages:
            url = (getattr(p, "url", "") or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            if not _visitable(url):
                continue
            title = (getattr(p, "title", "") or "").strip()
            out.append((url, title))
            if len(out) >= limit:
                break
        return out

    def as_visit_candidates_text(
            self, candidates: list[tuple[str, str]]) -> str:
        """渲染候选页面列表。编号从 1 开始，与提示词约定一致。

        已深读过的页面标出来，避免模型反复选同一个 —— 这与
        `already_searched` 防的是同一类"原地打转"。
        """
        if not candidates:
            return "（暂无候选页面）"
        lines = []
        for i, (url, title) in enumerate(candidates, 1):
            mark = "（已深读）" if self.already_visited(url) else ""
            lines.append(f"{i}. {title or '(无标题)'}{mark}\n   {url}")
        return "\n".join(lines)

    def already_visited(self, url: str) -> bool:
        """这个页面深读过了没有。"""
        return (url or "").strip() in self.visited_urls

    def note_visit(self, url: str) -> None:
        """记下一次深读。与 `note_search` 对称。"""
        u = (url or "").strip()
        if u:
            self.visited_urls.append(u)

    # ---------------- 渲染 ---------------- #
    def as_trajectory_text(self, *, max_answer_len: int = 300,
                           mark_unverified: bool = True,
                           strip_citations: bool = True) -> str:
        """把 trajectory 渲染成喂给 LLM 的紧凑文本。

        这就是"省 token"的兑现处：每跳一行，未解出的显式标 UNKNOWN
        让模型一眼看到还缺什么。

        `mark_unverified`：给"只来自 planner 记忆、尚未被证据核实"的
        条目打上标记。**这一条至关重要** —— 不标的话，最终作答模型
        会把 planner 的猜测和检索到的事实当成同等可信，
        幻觉就被静默地洗白成了"已确认的中间结论"
        （见 `Hop.grounded` 里的实测案例）。

        `strip_citations`：剥掉蒸馏结果里残留的 `[n]` 编号。
            ⚠️ 这是必须的，不是洁癖。原因：**编号跨块不可比**。
            每一跳蒸馏时都新建一个 evidence block，doc id 各自从 1 开始；
            而最终作答用的是另一个（融合去重后的）block。
            把 `[8,11]` 原样带进去，作答模型会照抄，产出指向不存在
            条目的引用 —— 实测就出现过 Verifier 报
            「引用的 [8,11] 不在资料中」。
            蒸馏事实的出处保存在 `Hop.citations` 里供程序侧使用，
            但**不能**混进给模型看的文本。

        `max_answer_len` 是最后一道保险：Summary Agent 偶尔会不听话地
        吐回一整段而不是一句话，截断它，避免蒸馏机制被单点绕过。
        """
        if not self.trajectory:
            return "(暂无)"
        lines: list[str] = []
        for i, h in enumerate(self.trajectory, 1):
            ans = (h.answer or UNKNOWN).strip()
            if strip_citations:
                ans = _CITE_MARK_RE.sub("", ans).strip()
            if len(ans) > max_answer_len:
                ans = ans[:max_answer_len] + "…"
            if mark_unverified and h.resolved and not h.grounded:
                ans += "（未经检索核实，仅供参考）"
            lines.append(f"<q{i}>{h.question}</q{i}>")
            lines.append(f"<a{i}>{ans}</a{i}>")
        return "\n".join(lines)

    def as_search_history_text(self) -> str:
        if not self.search_history:
            return "(暂无)"
        return "\n".join(f"- {q}" for q in self.search_history)

    def to_dict(self) -> dict:
        """导出快照（供 trace / 调试 / 前端展示）。"""
        return {
            "question": self.question,
            "trajectory": [h.to_dict() for h in self.trajectory],
            "predicted_answer": self.predicted_answer,
            "search_history": list(self.search_history),
            "open_hops": len(self.open_hops),
            "resolved_hops": len(self.resolved_hops),
            "grounded_hops": len(self.grounded_hops),
            "unverified_hops": len(self.unverified_hops),
            "kept_passages": len(self.kept_passages),
        }


# ============================================================
#                        内部工具
# ============================================================
# 深读注定失败的站点。判据是**结构上取不到正文**，不是"质量差"：
#   * 正文由 JS 渲染 / 藏在播放器里（短视频、在线影视）
#   * 登录墙或分页加载（文库类）
#   * 页面本身就没有正文（聚合列表、搜索结果页）
# BCZ 实测这几类占了深读失败的绝大多数，且**重试无效**。
#
# ⚠️ 宁少勿多：误挡一个能抓的站点，就等于永久剥夺了 Decider 深读它的
# 机会，而深读本来就是 loop 唯一能"换动作"的手段。所以这里只收
# 实测反复失败、且失败原因明确是结构性的域名。
_UNVISITABLE_HOSTS: frozenset[str] = frozenset({
    "m.douyin.com", "douyin.com", "v.douyin.com",
    "wk.baidu.com", "wenku.baidu.com",
    "docin.com", "www.docin.com",
    "m.qionggedy.cc",
})

# 路径特征：聚合/搜索/列表页，没有单一正文可抽。
_UNVISITABLE_PATH_HINTS: tuple[str, ...] = (
    "/docsearch", "/search?", "/list?",
)


def _visitable(url: str) -> bool:
    """这个 URL 深读是否有希望取到正文。

    只做**廉价的字符串判断**（微秒级）：候选列表每跳都要构造一次，
    这里不能引入网络请求或重量级解析。
    """
    u = (url or "").strip().lower()
    if not u:
        return False
    try:
        from urllib.parse import urlparse
        host = (urlparse(u).netloc or "").split(":")[0]
    except Exception:
        return True          # 解析不了就放行，不因过滤逻辑本身误伤
    if host in _UNVISITABLE_HOSTS:
        return False
    return all(h not in u for h in _UNVISITABLE_PATH_HINTS)


def _content_tokens(s: str) -> set[str]:
    """切出**实词集合**，用于判断两个 query 的检索意图是否真的不同。

    与 `_normalize` 的分工：
      * `_normalize` 拼成无空格字符串，服务于 bigram Jaccard（词面相似度）
      * 这里保留词边界，服务于**集合包含关系**（意图差异）

    英文按空格/非字母数字切，中文按单字切（避免引入 jieba 依赖）。
    停用词必须去掉：`the/of/in` 这类词在检索 query 里占比高但不携带
    检索意图，留着会稀释包含度、让近重复漏过。
    """
    if not s:
        return set()
    raw = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s.lower())
    return {t for t in raw if t not in _STOPWORDS}


# 检索 query 里的高频无意图词。只收**确定不携带检索意图**的功能词，
# 宁少勿多 —— 误删实词会让两个真正不同的 query 被判成重复。
_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "from", "as",
    "that", "this", "it", "its", "what", "which", "who", "whom", "how",
    "when", "where", "why", "list", "number", "name",
    "的", "了", "是", "在", "有", "和", "与", "或", "个", "多少", "什么",
})


def _intent_coverage(prev: str, cur: str) -> float:
    """`cur` 的检索意图有多少已被 `prev` 覆盖（0~1）。

    ⚠️ **有方向**：分母是 `cur` 自己的实词数，不是两者的较小值。
    调用场景永远是"新 query 是否多余"，所以只关心 `cur` 有没有
    引入 `prev` 没有的意图。用 `min(...)` 做分母会引入方向错误：
        prev = LibreTexts Introductory Chemistry 1.E Matter and Change
        cur  = "1.E Matter and Change" "equine veterinarian"
        → 按 min 分母算 1.00（误判重复），按 cur 分母算 0.71（正确放行）
    后者才对：`cur` 引入了 equine/veterinarian 两个新实词，
    是**真的新意图**，必须放行。

    【为什么不用 bigram Jaccard 判这件事 —— 实测它测不出来】
    99 题里 58 对同题子查询，按现有 `already_searched(threshold=0.85)`
    判定，**挡住 0 对（0%）**，等于完全失效。而这些对里躺着典型的
    严格子集：
        A: OpenReview NeurIPS 2022 accepted papers author Yuri recommendation
        B: OpenReview NeurIPS 2022 accepted papers author Yuri
        → Jaccard 仅 0.71（挡不住），覆盖度 1.00（挡得住）
    Jaccard 测的是**词面重合**，会被长度差稀释；这里要测的是
    **意图是否已被覆盖**，本质是集合包含关系。

    【为什么不能简单把 Jaccard 阈值调低】
    调到 0.7 会连带挡掉真正不同的查询，例如：
        A: ScienceDirect Life Science Reference Works 数量
        B: ScienceDirect Health Sciences Reference Works 数量
        → Jaccard 恰好 0.70，但这是**两个不同学科**，必须放行。
    覆盖度对这对只有 0.71，能正确区分。
    """
    tp, tc = _content_tokens(prev), _content_tokens(cur)
    if not tp or not tc:
        return 0.0
    return len(tp & tc) / len(tc)


def _normalize(s: str) -> str:
    """归一化：去空白、去标点、转小写。

    中英混排下按字符处理比按词处理稳：中文没有空格，
    分词又会引入 jieba 依赖和不确定性。
    """
    if not s:
        return ""
    out = []
    for ch in s.strip().lower():
        if ch.isalnum():
            out.append(ch)
    return "".join(out)


def _jaccard(a: str, b: str) -> float:
    """字符 bigram 的 Jaccard 相似度。

    用 bigram 而非单字符：单字符集合在中文上区分度太低
    （"北京天气"和"天气北京"会被判成完全相同，虽然这个例子里
    恰好确实等价，但"张三的老师"和"老师的张三"就不是了）。
    """
    if not a or not b:
        return 0.0
    if len(a) < 2 or len(b) < 2:
        return 1.0 if a == b else 0.0
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    inter = len(ga & gb)
    union = len(ga | gb)
    return inter / union if union else 0.0
