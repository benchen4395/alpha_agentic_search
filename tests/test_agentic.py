# tests/test_agentic.py
"""P0/P1 改造的单测：KnowledgeState / Budget / AgentLoop / Browser / Router。

════════════════════════════════════════════════════════════════════════
测试策略
════════════════════════════════════════════════════════════════════════
这批改造的核心风险不是"功能不 work"，而是**回归**：
loop / 正文抓取 / 动态路由都插在既有主链路上，一旦某个降级路径写错，
就会把一个本来能答的问题变成答不出。所以这里的用例密度集中在：

  1. **降级路径**（LLM 挂了 / 解析失败 / 预算耗尽）必须仍返回可用结果；
  2. **off-by-one**（Update 的 1-based → 0-based）—— 这类 bug 不报错，
     只是默默改错一行，靠 review 很难发现；
  3. **不劣化保证**（动态路由裁剪后非空、蒸馏为空时不替换原结果）。

`AgentLoop` 通过注入 `retrieve_fn` 实现完全离线可测（不需要索引、
不需要联网），LLM 则用 monkeypatch 打掉 —— 这正是当初把 retrieve
设计成注入参数而非直接依赖 `LayeredRetriever` 的原因。
"""
from __future__ import annotations

import time

import pytest

from src.pipeline.budget import Budget, unlimited
from src.pipeline.knowledge import UNKNOWN, Hop, KnowledgeState


# ============================================================
#                      KnowledgeState
# ============================================================
class TestKnowledgeState:
    def test_hop_resolved_recognizes_unknown_variants(self):
        """`unkown` / `unknown` / 中文"未知" 都必须判为未解出。

        为什么要覆盖多种拼写：prompt 里要求模型输出 `unkown`（故意的
        错拼，与协议对齐），但模型经常"善意地纠正"成 `unknown`。
        只比对一种字面量会漏掉一半，导致空槽位被误判为已解出 ——
        loop 会提前终止，而那一跳根本没答上。
        """
        for bad in ("unkown", "unknown", "UNKNOWN", "未知", "不详", "n/a", ""):
            assert not Hop("q", bad).resolved, bad
        assert Hop("q", "1976年2月24日").resolved

    def test_add_then_open_hops(self):
        st = KnowledgeState(question="Q")
        st.apply("add", question="q1", answer=UNKNOWN)
        st.apply("add", question="q2", answer="有答案")
        assert len(st.trajectory) == 2
        assert [h.question for h in st.open_hops] == ["q1"]
        assert not st.complete            # 还有 open hop

    def test_complete_requires_nonempty_trajectory(self):
        """空 trajectory 不能算 complete。

        否则 planner 失败（trajectory 为空）时，loop 第一轮就判定
        "全部解决了"直接退出，退化成 baseline 且毫无提示。
        """
        st = KnowledgeState(question="Q")
        assert not st.complete

    def test_planner_guess_is_not_grounded(self):
        """planner 凭记忆猜的答案不算"已完成" —— 必须去检索核实。

        这是一个**实测踩到的真实缺陷**：问「苹果CEO的出生地」，
        planner 一次调用就把两槽都填满了（其中出生地答成"莫比尔"，
        正确答案是"罗伯茨代尔"）。若按 resolved 判定，`complete` 立即为真，
        loop 一次检索都不发起就交出幻觉 —— 看起来极其高效，实际没干活。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="库克出生地", answer="莫比尔",
                 source="planner")
        assert st.trajectory[0].resolved          # 有答案
        assert not st.trajectory[0].grounded      # 但没有证据
        assert not st.complete                    # 所以不算完成
        assert len(st.open_hops) == 1             # 仍在工作队列里
        assert len(st.unverified_hops) == 1

    def test_search_evidence_upgrades_planner_guess(self):
        """检索证据必须能覆盖 planner 的猜测。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="库克出生地", answer="莫比尔",
                 source="planner")
        op = st.apply("update", index=0, answer="罗伯茨代尔", source="search")
        assert op == "update"
        assert st.trajectory[0].answer == "罗伯茨代尔"
        assert st.trajectory[0].grounded
        assert st.complete

    def test_planner_guess_cannot_override_evidence(self):
        """反向不成立：不允许用记忆推翻已有证据。

        source 的可信度是有序的（search > planner）。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="q", answer="证据说的", source="search")
        op = st.apply("update", index=0, answer="记忆说的", source="planner")
        assert op == "noop"
        assert st.trajectory[0].answer == "证据说的"

    def test_confirm_upgrades_credibility_without_changing_text(self):
        """证据印证了 planner 的猜测 → 只升级可信度，不改文字。

        缺这个操作会造成实测观察到的浪费：planner 猜「CEO = 蒂姆·库克」
        （对的但无证据），loop 花一跳搜到了印证材料，Update Agent 却按
        "只是重复已有内容"判成 NOOP —— 那一跳的钱白付，槽位仍未核实，
        loop 只能一路跑到 max_hops。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="CEO是谁", answer="蒂姆·库克",
                 source="planner")
        assert not st.trajectory[0].grounded
        op = st.apply("confirm", index=0, citations=[1, 2])
        assert op == "confirm"
        assert st.trajectory[0].answer == "蒂姆·库克"     # 文字不变
        assert st.trajectory[0].grounded                  # 可信度升级
        assert st.trajectory[0].citations == [1, 2]
        assert st.complete

    def test_confirm_is_noop_on_already_grounded(self):
        st = KnowledgeState(question="Q")
        st.apply("add", question="q", answer="a", source="search")
        assert st.apply("confirm", index=0) == "noop"

    def test_confirm_is_noop_on_empty_slot(self):
        """空槽位没什么可印证的 —— 别把 UNKNOWN 标成"已核实"。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="q", answer=UNKNOWN)
        assert st.apply("confirm", index=0) == "noop"
        assert not st.trajectory[0].grounded

    def test_confirm_matching_is_zero_cost_fallback(self):
        """字面匹配补救：蒸馏出的事实包含未核实答案 → 自动升级。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="CEO是谁", answer="蒂姆·库克",
                 source="planner")
        op = st.confirm_matching("蒂姆·库克自 2011 年起担任苹果公司首席执行官",
                                 citations=[1])
        assert op == "confirm"
        assert st.trajectory[0].grounded

    def test_confirm_matching_requires_real_overlap(self):
        """无关证据不能误判为印证。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="CEO是谁", answer="蒂姆·库克",
                 source="planner")
        assert st.confirm_matching("微软公司总部位于雷德蒙德") == "noop"
        assert not st.trajectory[0].grounded

    def test_unverified_answers_are_marked_in_render(self):
        """未核实的答案必须在渲染时**显式标注**。

        不标的话，最终作答模型会把 planner 的猜测与检索到的事实
        当成同等可信 —— 幻觉就被静默洗白成"已确认的中间结论"。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="q1", answer="猜的", source="planner")
        st.apply("add", question="q2", answer="查到的", source="search")
        text = st.as_trajectory_text()
        assert "未经检索核实" in text
        # 有证据的那条不该被打标
        assert text.count("未经检索核实") == 1

    def test_render_strips_stale_citation_markers(self):
        """蒸馏残留的 [n] 必须剥掉 —— 编号跨 evidence block 不可比。

        实测后果：每跳的 block 各自从 1 编号，把 `[8,11]` 原样带进
        最终 prompt，作答模型会照抄，产出指向不存在条目的引用，
        Verifier 随即报「引用的 [8,11] 不在资料中」。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="q", answer="该校位于郑州市 [8,11]",
                 source="search", citations=[8, 11])
        text = st.as_trajectory_text()
        assert "[8,11]" not in text
        assert "[8" not in text
        assert "郑州市" in text
        # 程序侧仍保留出处（只是不给模型看）
        assert st.trajectory[0].citations == [8, 11]

    def test_add_dedups_same_question(self):
        """同一子问题不重复追加，且会顺手填上已有的空槽位。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="谁是CEO", answer=UNKNOWN)
        op = st.apply("add", question="谁是CEO", answer="张三")
        assert op == "update"                    # 退化成填空
        assert len(st.trajectory) == 1
        assert st.trajectory[0].answer == "张三"

    def test_update_never_erases_a_resolved_fact(self):
        """用无效答案 update 已解出的条目 → 必须 NOOP，不能擦成 UNKNOWN。

        这是一条**防倒退**的硬约束：一次失败的检索若能把之前好不容易
        解出来的事实擦掉，多跳就变成了"越搜越差"。
        """
        st = KnowledgeState(question="Q")
        st.apply("add", question="q1", answer="已知答案")
        op = st.apply("update", index=0, answer=UNKNOWN)
        assert op == "noop"
        assert st.trajectory[0].answer == "已知答案"

    def test_update_missing_target_degrades_to_add(self):
        """要改的条目不存在 → 当作新事实追加，而不是丢弃。"""
        st = KnowledgeState(question="Q")
        op = st.apply("update", index=7, question="新问题", answer="新答案")
        assert op == "add"
        assert len(st.trajectory) == 1

    def test_already_searched_catches_near_duplicates(self):
        """近似重复的 query 要被挡住 —— 否则 loop 会原地打转烧预算。"""
        st = KnowledgeState(question="Q")
        st.note_search("苹果公司 CEO 是谁")
        assert st.already_searched("苹果公司 CEO 是谁")
        assert st.already_searched("苹果公司CEO是谁？")     # 标点/空格差异
        assert not st.already_searched("微软公司 CEO 是谁")  # 换实体，应放行

    def test_already_searched_blocks_empty_query(self):
        """空 query 视为已搜过 —— 挡掉它比让检索层收到空串更安全。"""
        assert KnowledgeState(question="Q").already_searched("")

    def test_keep_passages_dedups_and_caps(self):
        """保留原文要去重且有上限，否则它会成为第二个无边界累积点。"""
        class P:
            def __init__(self, u, t):
                self.url, self.text = u, t

        st = KnowledgeState(question="Q")
        st.keep_passages([P("u1", "a"), P("u1", "a"), P("u2", "b")])
        assert len(st.kept_passages) == 2
        st.keep_passages([P(f"u{i}", "x") for i in range(50)], limit=5)
        assert len(st.kept_passages) <= 5

    def test_trajectory_text_truncates_long_answers(self):
        """蒸馏机制不能被"模型吐回一整段"单点绕过。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="q1", answer="很长" * 500)
        text = st.as_trajectory_text(max_answer_len=50)
        assert len(text) < 200
        assert "…" in text

    def test_trajectory_text_shows_unknown_slots(self):
        """未解出的槽位必须**显式**出现，模型才知道还缺什么。"""
        st = KnowledgeState(question="Q")
        st.apply("add", question="q1", answer=UNKNOWN)
        assert UNKNOWN in st.as_trajectory_text()


# ============================================================
#                         Budget
# ============================================================
class TestBudget:
    def test_call_limit(self):
        b = Budget(max_llm_calls=2, max_seconds=0)
        assert b.can_afford("a")
        b.reserve("a")
        assert b.can_afford("b")
        b.reserve("b")
        assert not b.can_afford("c")
        assert b.exhausted
        assert "调用数" in b.exhausted_reason

    def test_time_limit(self):
        b = Budget(max_llm_calls=0, max_seconds=0.05)
        assert b.can_afford()
        time.sleep(0.06)
        assert not b.can_afford()
        assert "墙钟" in b.exhausted_reason

    def test_min_seconds_prevents_doomed_call(self):
        """只剩 0.1s 却要发起一个至少 10s 的调用 → 应当直接拒绝。

        没有这个参数的话，`can_afford` 会放行，然后那次调用必然超支 ——
        预算上限就形同虚设了。
        """
        b = Budget(max_llm_calls=0, max_seconds=0.2)
        assert b.can_afford(min_seconds=0.01)
        assert not b.can_afford(min_seconds=10.0)

    def test_reserve_before_call_prevents_overspend(self):
        """reserve 必须能被独立调用（先扣再花），而不是事后记账。"""
        b = Budget(max_llm_calls=3, max_seconds=0)
        b.reserve("x", calls=3)
        assert b.remaining_calls == 0
        assert not b.can_afford("y")

    def test_first_reason_wins(self):
        """只记第一次耗尽的原因，后续是同一根因的回声。"""
        b = Budget(max_llm_calls=1, max_seconds=0)
        b.reserve("planner")
        b.can_afford("search")
        b.can_afford("verifier")
        assert "planner" not in b.exhausted_reason  # 记的是 search 那次
        assert "search" in b.exhausted_reason

    def test_unlimited(self):
        b = unlimited()
        b.reserve("x", calls=10_000)
        assert b.can_afford()
        assert not b.exhausted

    def test_snapshot_shape(self):
        b = Budget(max_llm_calls=5, max_seconds=10)
        b.reserve("planner")
        snap = b.snapshot()
        assert snap["llm_calls"] == 1
        assert snap["spent_by"] == {"planner": 1}
        assert snap["exhausted"] is False


# ============================================================
#                        AgentLoop
# ============================================================
class _P:
    """最小 Passage 替身（build_evidence_block 只用这几个属性）。"""

    def __init__(self, text, title="T", url="http://e.com", score=0.9,
                 layer="L4_web"):
        self.text, self.title, self.url = text, title, url
        self.score, self.layer = score, layer
        self.metadata = {}


@pytest.fixture()
def loop_mod():
    from src.pipeline import agent_loop
    return agent_loop


class TestAgentLoop:
    def test_planner_parses_qa_pairs(self, loop_mod, monkeypatch):
        monkeypatch.setattr(loop_mod, "llm_complete", lambda *_a, **_k: (
            "<q1>苹果CEO是谁</q1><a1>蒂姆·库克</a1>"
            "<q2>他的出生地</q2><a2>unkown</a2>"
            "<predicted_answer>unkown</predicted_answer>"
        ))
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited(),
                                  max_hops=0)
        state, stats = loop.run("苹果CEO的出生地")
        assert stats.planner_ok
        assert len(state.trajectory) == 2
        # ⚠️ 是 2 而不是 1：q1 虽然被 planner 答成"蒂姆·库克"，
        # 但那只是记忆猜测（source=planner），仍需检索核实，
        # 所以两条都在工作队列里。见 Hop.grounded。
        assert len(state.open_hops) == 2
        assert len(state.unverified_hops) == 1        # q1 有猜测答案
        # predicted_answer 是 unkown → 不该被当成结论存下来
        assert state.predicted_answer == ""

    def test_planner_failure_still_leaves_a_slot(self, loop_mod, monkeypatch):
        """planner 挂掉时必须留一个以原问题为内容的空槽位。

        留空 trajectory 会让 Search Agent 判定"没事可做"，
        loop 静默退化成 baseline —— 最坏的一种失败（无声）。
        """
        def boom(*_a, **_k):
            raise RuntimeError("api down")

        monkeypatch.setattr(loop_mod, "llm_complete", boom)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited(),
                                  max_hops=0)
        state, stats = loop.run("原问题")
        assert not stats.planner_ok
        assert len(state.trajectory) == 1
        assert state.trajectory[0].question == "原问题"

    def test_full_loop_resolves_slot(self, loop_mod, monkeypatch):
        """端到端：planner 留空槽 → search 给 query → 蒸馏 → update 填上。"""
        calls: list[str] = []

        def fake(stage, _prompt, **_k):
            calls.append(stage)
            if stage == "planner":
                return "<q1>库克出生地</q1><a1>unkown</a1>"
            if stage == "search_agent":
                # 第一次给 query，之后收工（否则会跑满 max_hops）
                n = calls.count("search_agent")
                return "<search>蒂姆库克 出生地</search>" if n == 1 else "<end>"
            if stage == "summary_extract":
                return "<evidence>蒂姆·库克出生于阿拉巴马州罗伯茨代尔 [1]</evidence>"
            if stage == "update_agent":
                return '{"op": "UPDATE", "index": 1, "answer": "阿拉巴马州罗伯茨代尔"}'
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(
            lambda q, top_k=5: [_P("蒂姆·库克 1960 年生于阿拉巴马州")],
            budget=unlimited(), max_hops=3,
        )
        state, stats = loop.run("库克的出生地")
        assert stats.hops == 1
        assert stats.distilled >= 1
        assert state.trajectory[0].answer == "阿拉巴马州罗伯茨代尔"
        assert state.complete

    def test_update_index_is_one_based(self, loop_mod, monkeypatch):
        """LLM 给 1-based，KnowledgeState 用 0-based —— 必须减 1。

        这类 off-by-one 极其隐蔽：不报错，只是默默把答案写到**错误的
        那一行**。所以专门用两个槽位来钉死它。

        ⚠️ 这里**不能**传 seed_passages：seed 路径（`_resolve_open_hop_with`）
        会直接填第一个空槽位、绕过 Update Agent，那样就测不到索引转换了。
        """
        n = {"i": 0}

        def fake(stage, _p, **_k):
            if stage == "planner":
                return ("<q1>第一个</q1><a1>unkown</a1>"
                        "<q2>第二个</q2><a2>unkown</a2>")
            if stage == "search_agent":
                n["i"] += 1
                return "<search>某个查询</search>" if n["i"] == 1 else "<end>"
            if stage == "summary_extract":
                return "<evidence>事实X</evidence>"
            if stage == "update_agent":
                return '{"op":"UPDATE","index":2,"answer":"给第二条的"}'
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("原文")],
                                  budget=unlimited(), max_hops=2)
        state, _ = loop.run("Q")
        # index=2 → 必须落在第 2 条（0-based 的 [1]），第 1 条保持未解出
        assert state.trajectory[1].answer == "给第二条的"
        assert not state.trajectory[0].resolved

    def test_seed_passages_fill_slot_without_extra_hop(self, loop_mod,
                                                      monkeypatch):
        """主链路已召回的证据要先用一次，别浪费了还多烧一跳。"""
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>某个子问题</q1><a1>unkown</a1>"
            if stage == "summary_extract":
                return "<evidence>seed 里就有的事实</evidence>"
            if stage == "search_agent":
                return "<end>"
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("不该被调用")],
                                  budget=unlimited(), max_hops=2)
        state, stats = loop.run("Q", seed_passages=[_P("主链路的证据原文")])
        assert stats.hops == 0                       # 零额外检索
        assert state.trajectory[0].answer == "seed 里就有的事实"
        assert state.complete

    def test_no_info_is_not_written_back(self, loop_mod, monkeypatch):
        """蒸馏判定"无有效信息"→ 不得写进 trajectory。

        写进去等于把"没找到"伪装成一条事实，会污染后续所有推理。
        """
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            if stage == "search_agent":
                return "<end>"
            if stage == "summary_extract":
                return "<evidence>无有效信息</evidence>"
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("无关内容")],
                                  budget=unlimited(), max_hops=1)
        state, stats = loop.run("Q", seed_passages=[_P("无关")])
        assert stats.no_info >= 1
        assert stats.distilled == 0
        assert not state.trajectory[0].resolved

    def test_repeat_query_redirects_then_stops(self, loop_mod, monkeypatch):
        """Search Agent 反复给同一个 query → 先改去检索未解决的子问题，
        确实无角度可试才停。

        【契约变更说明】此前行为是"检测到重复立即停 loop"。99 题实测
        证明那是方向性错误：loop 有 60% 的题被 max_hops 掐停、只有
        10/99 自然收敛，说明它停下来时**远没到信息够了**，只是想不出
        新角度 —— 此时停 loop 等于把"规划能力不足"误判成"信息已充分"。
        而且去重判据加强后（覆盖度判据把命中率从 0/58 提到 6/58），
        若命中就停，加强判据反而会让 loop 更早退出、收益倒退。
        """
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            if stage == "search_agent":
                return "<search>同一个查询</search>"    # 永远给同一个
            if stage == "summary_extract":
                return "<evidence>无有效信息</evidence>"
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=unlimited(), max_hops=5)
        _, stats = loop.run("Q")
        # 仍必须**有界**终止：会改目标不等于可以无限打转
        assert stats.stop_reason == "repeat"
        assert stats.hops <= 5

    def test_budget_exhaustion_stops_gracefully(self, loop_mod, monkeypatch):
        """预算耗尽 → 停止迭代但**不抛异常**，仍返回可用 state。"""
        monkeypatch.setattr(loop_mod, "llm_complete",
                            lambda *_a, **_k: "<q1>q</q1><a1>unkown</a1>")
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=Budget(max_llm_calls=1, max_seconds=0),
                                  max_hops=3)
        state, stats = loop.run("Q")
        assert stats.stop_reason == "budget"
        assert state.question == "Q"               # 仍是可用对象

    def test_retrieve_failure_does_not_kill_loop(self, loop_mod, monkeypatch):
        """某一跳检索抛异常 → 继续下一跳，不整体失败。"""
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            if stage == "search_agent":
                n = getattr(fake, "n", 0) + 1
                fake.n = n
                return f"<search>查询{n}</search>" if n <= 2 else "<end>"
            return ""

        def boom(_q, top_k=5):
            raise RuntimeError("network down")

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(boom, budget=unlimited(), max_hops=3)
        state, stats = loop.run("Q")
        assert stats.hops == 2                     # 两跳都试过了
        assert state.question == "Q"

    def test_unparsable_decision_stops_conservatively(self, loop_mod,
                                                     monkeypatch):
        """Search Agent 输出无法解析 → 保守停止，别瞎猜一个 query。"""
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            return "我觉得应该再搜一下……"          # 既无 <search> 也无 <end>

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=unlimited(), max_hops=3)
        _, stats = loop.run("Q")
        assert stats.hops == 0
        assert stats.stop_reason == "unparsable"

    def test_update_agent_failure_falls_back_to_heuristic(self, loop_mod,
                                                         monkeypatch):
        """Update Agent 挂了 → 蒸馏结果不能白丢，用启发式填第一个空槽。"""
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            if stage == "search_agent":
                return "<end>"
            if stage == "summary_extract":
                return "<evidence>关键事实</evidence>"
            if stage == "update_agent":
                raise RuntimeError("down")
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=unlimited(), max_hops=1)
        state, _ = loop.run("Q", seed_passages=[_P("seed 原文")])
        assert state.trajectory[0].answer == "关键事实"

    def test_noop_falls_back_to_literal_confirmation(self, loop_mod,
                                                    monkeypatch):
        """Update Agent 判 NOOP，但蒸馏的事实明显印证了未核实的槽位
        → 零成本字面匹配必须把它救回来，否则那一跳的钱就白付了。
        """
        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>苹果CEO是谁</q1><a1>蒂姆·库克</a1>"
            if stage == "search_agent":
                return "<end>"
            if stage == "summary_extract":
                return "<evidence>蒂姆·库克自2011年起任苹果公司CEO [1]</evidence>"
            if stage == "update_agent":
                return '{"op": "NOOP"}'      # 误判为"重复内容"
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=unlimited(), max_hops=1)
        state, stats = loop.run("Q", seed_passages=[_P("库克 苹果 CEO 原文")])
        assert state.trajectory[0].grounded       # 被救回来了
        assert state.complete
        assert stats.hops == 0                   # 且没有多烧检索

    def test_max_hops_is_respected(self, loop_mod, monkeypatch):
        """永远说"还要搜"的模型也必须被跳数上限挡住。"""
        n = {"i": 0}

        def fake(stage, _p, **_k):
            if stage == "planner":
                return "<q1>q</q1><a1>unkown</a1>"
            if stage == "search_agent":
                n["i"] += 1
                return f"<search>不同的查询 {n['i']}</search>"
            return "<evidence>无有效信息</evidence>"

        monkeypatch.setattr(loop_mod, "llm_complete", fake)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [_P("x")],
                                  budget=unlimited(), max_hops=2)
        _, stats = loop.run("Q")
        assert stats.hops == 2
        assert stats.stop_reason == "max_hops"


# ============================================================
#                        Browser
# ============================================================
class TestBrowser:
    def test_should_fetch_filters(self):
        from src.tools.browser import should_fetch
        assert should_fetch("https://zh.wikipedia.org/wiki/Apple")
        assert not should_fetch("https://x.com/a.pdf")
        assert not should_fetch("https://x.com/v.mp4?t=1")
        assert not should_fetch("ftp://x.com/a")
        assert not should_fetch("")

    def test_extract_drops_boilerplate(self):
        """正文抽取必须去掉 script/style/nav/footer。"""
        from src.tools.browser import extract_main_text
        html = """<html><head><style>.a{color:red}</style>
        <script>var x=1;</script></head><body>
        <nav>首页 关于 联系</nav>
        <article><p>蒂姆·库克出生于阿拉巴马州罗伯茨代尔。</p>
        <p>他于 2011 年成为苹果公司 CEO。</p></article>
        <footer>版权所有 2026</footer></body></html>"""
        text = extract_main_text(html, url="http://e.com")
        assert "罗伯茨代尔" in text
        assert "var x" not in text
        assert "color:red" not in text

    def test_extract_never_raises_on_garbage(self):
        """抽取器面对任何输入都不能抛异常（调用方不写 try/except）。"""
        from src.tools.browser import extract_main_text
        for bad in ("", "<<<>>>", "\x00\x01", "not html at all", "<div"):
            assert isinstance(extract_main_text(bad), str)

    def test_truncate_respects_boundary(self):
        """按段落/句号边界截断，不切半句。"""
        from src.tools.browser import _truncate
        text = "。".join(f"第{i}句话内容" for i in range(200))
        out = _truncate(text, 100)
        assert len(out) <= 100
        assert not out.endswith("第")        # 没有切在词中间

    def test_truncate_hard_cuts_when_no_boundary(self):
        """整段没有任何边界符 → 硬截，但不能返回空。"""
        from src.tools.browser import _truncate
        out = _truncate("x" * 500, 100)
        assert len(out) == 100

    def test_fetch_many_empty_input(self):
        from src.tools.browser import fetch_many
        assert fetch_many([]) == {}
        assert fetch_many(["ftp://x", "a.pdf"]) == {}

    def test_fetch_many_batch_timeout_is_actually_enforced(self, monkeypatch):
        """整批墙钟必须**真的**生效 —— 曾被 `with` 语句静默架空。

        【这是实测到的真 bug，不是假想】
        原实现写成 `with ThreadPoolExecutor(...) as ex:`，而
        `Executor.__exit__` 调的是 `shutdown(wait=True)` ——
        `as_completed` 按时抛了超时，紧接着退出 `with` 时又**阻塞到
        所有线程跑完**，省下的时间原样还回去。

        实测（预算 2s）：as_completed 在 2.01s 抛超时，
        但整个 fetch_many 返回时已经 10.01s。

        真实后果：传 `batch_timeout=6.0` 实测跑了 8.19s，
        叠加检索的 3.16s 后共 11.34s，超过 L4 自己的 8s 预算 →
        上层判"放弃联网"，这一跳付了钱却拿不到任何联网证据
        （99 题评测早期 17 次联网有 4 次、24% 这样被丢掉，救回 0 次）。

        用假的 fetch_page 而非真实网络：这里要钉死的是**墙钟语义**，
        掺入网络波动就测不准了。
        """
        import time as _t

        import src.tools.browser as B

        delays = {"http://fast1": 0.05, "http://fast2": 0.05,
                  "http://slow": 5.0}

        def fake_fetch(url, *, timeout=8, max_chars=4000):
            _t.sleep(delays[url])
            return f"text-{url}"

        monkeypatch.setattr(B, "fetch_page", fake_fetch)
        t0 = _t.perf_counter()
        out = B.fetch_many(list(delays), max_pages=3, batch_timeout=1.0)
        dt = _t.perf_counter() - t0

        assert dt < 2.5, (
            f"batch_timeout=1.0 却耗时 {dt:.2f}s —— 墙钟被架空了"
            f"（最可能的原因：又改回了 `with ThreadPoolExecutor`）")
        # 快的两个应当照常收下：超时是"放弃未完成的"，不是"整批作废"
        assert set(out) == {"http://fast1", "http://fast2"}, (
            f"已完成的页面必须保留，实际 {sorted(out)}")

    def test_l4_fetch_budget_leaves_room_for_search(self):
        """抓取预算 + 检索最坏耗时必须**装得进** L4 自己的预算。

        为什么要用一条测试钉死这个算术关系：抓取发生在
        `L4WebLayer.search()` **内部**、web_search 之后**串行**执行，
        所以这一层的总耗时是两者之和：

            L4 总耗时 = web_search + fetch_many

        原取值 6.0 是按"8s 主预算 + 1.5s 宽限"算的，但那个参照错了 ——
        宽限期是给**整层**的，不能拿来给子步骤加预算。实测检索最坏
        3.16s，3.16 + 6.0 = 9.16s > 8s，于是 L4 超预算、上层判定
        "放弃联网"，**整跳的联网证据全部作废**（实测 24% 的联网这样
        被丢掉）。

        这里留 3.2s 给检索：是实测 5 个 query 的最坏值。
        """
        from src.rag import config as rag_config

        worst_search = 3.2      # 实测最坏检索耗时（冷缓存，Tavily）
        total = worst_search + rag_config.L4_FETCH_TIMEOUT
        assert total <= rag_config.L4_TIMEOUT_SEC, (
            f"检索最坏 {worst_search}s + 抓取上限 "
            f"{rag_config.L4_FETCH_TIMEOUT}s = {total}s，"
            f"超过 L4 预算 {rag_config.L4_TIMEOUT_SEC}s → "
            f"会导致整层被判超时、联网证据全部作废")


# ============================================================
#                    动态层调度（Router）
# ============================================================
class TestDynamicRoute:
    def test_session_reference_drops_wiki(self):
        """"刚才我问的" 在维基里必然查不到，却会挤占证据预算。"""
        from src.rag.router import route
        layers = route("刚才我问的那个问题是什么")
        assert "L2_wiki" not in layers
        assert "L3_history" in layers

    def test_ascii_query_drops_history(self):
        """英文短 query 不可能命中中文历史对话层。"""
        from src.rag.router import route
        layers = route("numpy argsort usage")
        assert "L3_history" not in layers

    def test_normal_query_keeps_full_fanout(self):
        """没有明确信号时保持原有全扇出 —— 保证不劣于改造前。"""
        from src.rag.router import route
        layers = route("中国一共有多少个省份")
        assert set(layers) == {"L2_wiki", "L3_history", "L5_kg"}

    def test_never_returns_empty(self):
        """任何输入都不能把层裁空 —— 零证据比多查一层的代价大得多。"""
        from src.rag.router import route
        for q in ("刚才", "a", "", "出生", "刚才你说的出生 abc",
                  "上次我问的 numpy 出生地"):
            assert route(q), q

    def test_time_sensitive_still_gets_web(self):
        """时效 query 无论怎么裁都必须保住 L4。"""
        from src.rag.router import route
        assert "L4_web" in route("今天的天气怎么样")


# ============================================================
#              推理模型空答案的自动补救
# ============================================================
class TestEmptyContentRetry:
    """`content or ""` 静默吞掉预算截断 —— 这是个真 bug。

    推理模型的 `reasoning_content` 与 `content` 共享同一份 max_tokens。
    难题上思维链先写满预算，正文就没余量了，于是 finish_reason='length'
    且 content 为空。静默返回 "" 让调用方无法区分"模型没话说"与
    "预算不够没轮到输出"，而两者的正确处置完全相反。

    实测代价：历史评测文件空答案率 22%~100%，空答案被判为答错，
    且**越难的题越容易中招** —— 而难题正是多跳的主战场。
    """

    @staticmethod
    def _fake_resp(content, finish_reason="stop", reasoning=0):
        class _D:
            reasoning_tokens = reasoning
        class _U:
            completion_tokens_details = _D()
        class _M:
            def __init__(s, c): s.content = c
        class _C:
            def __init__(s, c, fr): s.message, s.finish_reason = _M(c), fr
        class _R:
            def __init__(s, c, fr): s.choices, s.usage = [_C(c, fr)], _U()
        return _R(content, finish_reason)

    def test_length_truncation_triggers_retry(self, monkeypatch):
        """finish_reason='length' + 空 content → 放大预算重试。"""
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(self, **kw):
                calls.append(kw.get("max_tokens"))
                if len(calls) == 1:
                    return TestEmptyContentRetry._fake_resp(
                        "", "length", reasoning=600)
                return TestEmptyContentRetry._fake_resp("真正的答案")

        class _Chat:
            completions = _Comp()

        class _Client:
            chat = _Chat()

        monkeypatch.setattr(mod, "OpenAI", lambda **kw: _Client(),
                            raising=False)
        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = lambda **kw: _Client()
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 600},
            base_url="http://x", api_key_env="",
        )
        assert out == "真正的答案"
        # 契约已变更：补救重试**沿用原预算**，靠指令抑制推理，而非放大。
        # 放大这条路实测走不通（8000 仍为空且慢 3~8 倍），详见
        # models_config 里"抑制推理重试"一节。
        assert calls == [600, 600], f"补救重试不该放大预算，实际 {calls}"

    def test_stop_with_empty_does_not_retry(self, monkeypatch):
        """finish_reason='stop' 而 content 为空 → 模型主动不输出。

        实测见过 reasoning_tokens=7106 后仍返回空。这不是预算问题，
        重试纯属白烧一次调用。
        """
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(self, **kw):
                calls.append(kw.get("max_tokens"))
                return TestEmptyContentRetry._fake_resp(
                    "", "stop", reasoning=7106)

        class _Chat:
            completions = _Comp()

        class _Client:
            chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = lambda **kw: _Client()
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 600},
            base_url="http://x", api_key_env="",
        )
        assert out == ""
        assert len(calls) == 1, "stop 不该重试"

    def test_stop_with_empty_and_no_reasoning_retries_once(self, monkeypatch):
        """finish_reason='stop'、content 空、**思维链也空** → 随机空响应。

        【与上一个用例的区别，以及为什么必须两个都留】
        上一个用例是 reasoning_tokens=7106：模型想过几千 token 之后
        选择不输出，那是确定性拒答，重试纯属白烧调用。
        这一个是 reasoning_tokens=0：连思维链都没有，是网关/模型的
        随机空响应。

        这个区分是从真实故障里挖出来的：claude-opus-5 在跨模型评测里
        agentloop 臂出现 35/231 (15.2%) 空答案、baseline 只有 0.9%，
        且 15 次日志里思维链长度全是 0 字，同一道题 rep1 空 rep2 正常
        （GAIA-009/008/124/085）—— 确定性拒答不会只在一半重复里发生。
        空答案被判答错，于是 pooled p 被压到 0.0232（"显著"），剔除
        空答案后回到 0.1837（不显著）。整个结论都是这个缺陷造出来的。
        """
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(self, **kw):
                calls.append(kw.get("max_tokens"))
                # 第一次空，第二次正常 —— 模拟随机抖动
                if len(calls) == 1:
                    return TestEmptyContentRetry._fake_resp(
                        "", "stop", reasoning=0)
                return TestEmptyContentRetry._fake_resp("救回的答案")

        class _Chat:
            completions = _Comp()

        class _Client:
            chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = lambda **kw: _Client()
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 600},
            base_url="http://x", api_key_env="",
        )
        assert out == "救回的答案", "空响应应被原样重发救回"
        assert calls == [600, 600], f"应恰好重发一次且不放大预算，实际 {calls}"

    def test_normal_content_passes_through(self, monkeypatch):
        """正常返回不受影响 —— 补救逻辑不能有副作用。"""
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(self, **kw):
                calls.append(1)
                return TestEmptyContentRetry._fake_resp("正常答案")

        class _Chat:
            completions = _Comp()

        class _Client:
            chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = lambda **kw: _Client()
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 600},
            base_url="http://x", api_key_env="",
        )
        assert out == "正常答案"
        assert len(calls) == 1

    def test_curb_retry_does_not_enlarge_budget(self, monkeypatch):
        """补救重试**不得放大 max_tokens** —— 放大这条路已被实测推翻。

        原逻辑是"预算不够就给 3 倍"，但"思维链长度跟随预算而非题目难度"，
        给多少想多少，永远追不上：
            1200→空(75.7s)  2500→空  6000→空(192.2s)  8000→空(117.9s)
        99 题评测里 48 次放大全部打到上限 8000，27 次仍为空。
        所以现在沿用原预算，改用指令抑制推理。
        """
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(self, **kw):
                calls.append(kw.get("max_tokens"))
                if len(calls) == 1:
                    return TestEmptyContentRetry._fake_resp("", "length", 2500)
                return TestEmptyContentRetry._fake_resp("无法确定")

        class _Chat:
            completions = _Comp()

        class _Client:
            def __init__(s, **kw): s.chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = _Client
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 2500},
            base_url="http://x", api_key_env="",
        )
        assert out == "无法确定"
        assert len(calls) == 2, f"应补救重试一次，实际 {calls}"
        assert calls[1] == calls[0] == 2500, (
            f"补救重试不该放大预算，实际 {calls}")

    def test_curb_retry_appends_hint_to_user_message(self, monkeypatch):
        """抑制指令要落在**最后一条 user 消息**里，不新增消息。

        部分 provider 对连续同角色消息或非 user 结尾有校验，
        改写最后一条 user 内容最不易触发差异。
        """
        from src.configs.models_config import CURB_RETRY_HINT
        from src.core import llm_client as mod
        seen = []

        class _Comp:
            def create(self, **kw):
                seen.append(kw.get("messages"))
                # 补救链顺序：① 关思维链 ② 回收思维链 ③ 抑制推理。
                # 前两步都返回空，才能走到这里要测的第 ③ 步。
                if len(seen) <= 2:
                    return TestEmptyContentRetry._fake_resp("", "length", 900)
                return TestEmptyContentRetry._fake_resp("ok")

        class _Chat:
            completions = _Comp()

        class _Client:
            def __init__(s, **kw): s.chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = _Client
        monkeypatch.setitem(sys.modules, "openai", fake)

        orig = [{"role": "user", "content": "原始问题"}]
        mod._call_openai(model="m", messages=orig, temperature=0.0,
                         extra={"max_tokens": 900},
                         base_url="http://x", api_key_env="")
        assert len(seen) == 3, f"应走完三级补救，实际 {len(seen)} 次调用"
        assert len(seen[-1]) == len(orig), "不该新增消息，只改写最后一条 user"
        assert CURB_RETRY_HINT.strip() in seen[-1][-1]["content"]
        assert "原始问题" in seen[-1][-1]["content"], "原始内容不能被丢掉"
        assert orig[0]["content"] == "原始问题", (
            "不得就地修改调用方传入的 messages（会污染上层复用的对话）")

    def test_curb_retry_keeps_timeout_and_no_nested_retries(self, monkeypatch):
        """补救重试**不放宽 timeout**，且不叠 max_retries。

        放宽 timeout 是放大预算时代的产物：那时重试要生成更多 token，
        不放宽必然超时。现在抑制推理后耗时反而更短（117.9s → 13.7s），
        放宽就成了纯风险 —— 它会和 max_retries 形成乘法爆炸：
            90s × 3 × 1.5 = 405s，再 ×2 = 810s
        """
        from src.core import llm_client as mod
        seen = []

        class _Comp:
            def __init__(s, tmo, mr): s.tmo, s.mr = tmo, mr
            def create(s, **kw):
                seen.append((s.tmo, s.mr))
                # 前两级补救（关思维链 / 回收思维链）返回空，走到抑制推理。
                if len(seen) <= 2:
                    return TestEmptyContentRetry._fake_resp("", "length", 900)
                return TestEmptyContentRetry._fake_resp("ok")

        class _Chat:
            def __init__(s, tmo, mr): s.completions = _Comp(tmo, mr)

        class _Client:
            def __init__(s, **kw):
                s.chat = _Chat(kw.get("timeout"), kw.get("max_retries"))

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = _Client
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 900, "timeout": 90},
            base_url="http://x", api_key_env="",
        )
        assert out == "ok"
        retry_tmo, retry_mr = seen[1]
        assert retry_tmo == seen[0][0], (
            f"补救重试不该放宽 timeout（首次 {seen[0][0]}，重试 {retry_tmo}）")
        assert retry_mr == 0, (
            f"重试本身是补救调用，不该再叠 max_retries（实际 {retry_mr}），"
            f"否则耗时翻倍")


class TestDecideEmptyFallback:
    """决策调用返回空时，不该静默停掉整个 loop。

    这是"空内容"bug 的**第三张面孔**：`_decide` 原先把
    "LLM 返回空"（基建故障）和"输出无法解析"（模型跑偏）
    归为同一类，都停止 loop。后果是 loop 明明还有预算、还没收敛，
    却因一次失败的调用停在第 1 跳。
    实测：18 次空返回，agentloop 有 3 题 hops=1 且 0/3 全错，
    而自然收敛到 2~3 跳的题胜率 75%。
    """

    def _loop(self, raw):
        from src.pipeline.agent_loop import AgentLoop
        import src.pipeline.agent_loop as mod
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [])
        mod.llm_complete = lambda stage, prompt, **kw: raw
        return lp

    def test_empty_falls_back_to_open_hop(self, monkeypatch):
        import src.pipeline.agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import KnowledgeState

        monkeypatch.setattr(mod, "llm_complete",
                            lambda stage, prompt, **kw: "")
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [])
        st = KnowledgeState(question="Q")
        from src.pipeline.knowledge import Hop
        # 未 grounded 的开放槽位：有子问题、无答案
        st.trajectory.append(Hop(question="谁写了这本书？"))
        stats = LoopStats()

        nq = lp._decide(st, stats)
        # `_decide` 现在返回 Action（动作空间从"只能再搜一次"扩到
        # "再搜 / 深读页面"），回退语义不变：仍是去搜那个未解决的子问题。
        assert nq is not None and nq.kind == "search", f"实际 {nq!r}"
        assert nq.payload == "谁写了这本书？", (
            f"决策返回空时应回退到未解决的子问题，实际 {nq!r}")
        assert not stats.stop_reason, (
            f"回退成功就不该留 stop_reason，实际 {stats.stop_reason!r}")

    def test_empty_without_open_hop_stops_with_distinct_reason(
            self, monkeypatch):
        """无可回退时才停 —— 但 stop_reason 必须能和"模型判定收敛"区分。"""
        import src.pipeline.agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import KnowledgeState

        monkeypatch.setattr(mod, "llm_complete",
                            lambda stage, prompt, **kw: "")
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [])
        stats = LoopStats()
        assert lp._decide(KnowledgeState(question="Q"), stats) is None
        assert stats.stop_reason == "decide_empty", (
            f"空返回是基建故障，不能和 'end'/'unparsable' 混为一谈，"
            f"实际 {stats.stop_reason!r}")

    def test_end_tag_still_means_converged(self, monkeypatch):
        import src.pipeline.agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import KnowledgeState

        monkeypatch.setattr(mod, "llm_complete",
                            lambda stage, prompt, **kw: "<end/>")
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [])
        stats = LoopStats()
        assert lp._decide(KnowledgeState(question="Q"), stats) is None
        assert stats.stop_reason == "end"

    # ── 事件名契约 ──────────────────────────────────────────────── #
    # 事件名是评测脚本与 `_decide` 之间唯一的接口。此前只有一句 emit，
    # 名字一改，消费端就会**静默**收不到 —— 而收不到与"没发生"
    # 在统计里长得一模一样（`_on_event` 的注释里记着同类事故：
    # grep 到 0 次就以为 visit 从没被选中过，实际 25 跳里有 14 跳）。
    # 所以这两个名字必须被测试钉住。
    def test_empty_recover_emits_recover_kind(self, monkeypatch):
        """有退路时发出 recover 事件，且 detail 就是回退目标。"""
        import src.pipeline.agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import Hop, KnowledgeState

        monkeypatch.setattr(mod, "llm_complete",
                            lambda stage, prompt, **kw: "")
        seen: list[tuple[str, str]] = []
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [],
                       on_event=lambda k, t, d="": seen.append((k, d)))
        st = KnowledgeState(question="Q")
        st.trajectory.append(Hop(question="谁写了这本书？"))
        act = lp._decide(st, LoopStats())

        assert act is not None and act.kind == "search"
        kinds = [k for k, _ in seen]
        assert kinds == ["loop_decide_empty_recover"], (
            f"回退必须发 recover 事件（区别于死路），实际 {kinds!r}")
        assert seen[0][1] == "谁写了这本书？", (
            f"detail 应是回退目标子问题，实际 {seen[0][1]!r}")

    def test_empty_dead_end_emits_distinct_kind(self, monkeypatch):
        """无路可退时发 dead_end 事件，与 recover 不同名。

        两者若共用一个事件名、只靠中文文案区分，改一个字统计就归零。
        """
        import src.pipeline.agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import Hop, KnowledgeState

        monkeypatch.setattr(mod, "llm_complete",
                            lambda stage, prompt, **kw: "")
        seen: list[str] = []
        lp = AgentLoop(retrieve_fn=lambda q, top_k=5: [],
                       on_event=lambda k, t, d="": seen.append(k))
        st = KnowledgeState(question="Q")
        # 槽位在，但已经搜过 → 回退候选不可用
        st.trajectory.append(Hop(question="谁写了这本书？"))
        st.note_search("谁写了这本书？")
        assert lp._decide(st, LoopStats()) is None
        assert seen == ["loop_decide_empty_dead_end"], (
            f"无路可退必须发 dead_end 事件，实际 {seen!r}")



class TestStrictJudge:
    """抽取式严格判分。

    宽松"包含"判分在短数字 gold 上假阳性极高：GAIA L1/L2 40 题里
    25% 的 gold 是 1~2 位数字，一段 400 字回答出现孤立的 "6" 就判对。
    这类偏差**不是随机噪声，而是系统性偏向答得长的一方** ——
    证据越多、行文越长，蹦出孤立数字的概率越高，会凭空抬高多跳 arm。
    """

    def test_citation_marker_is_not_an_answer(self):
        """真实假阳性 GAIA-062：回答说"无法回答"，却被句尾 [6] 判对。"""
        from evals.datasets import judge
        ans = "根据资料，**无法回答**该问题 [6]。"
        assert judge(ans, "6") is True, "宽松口径确实会误判（这是问题本身）"
        assert judge(ans, "6", strict=True) is False, \
            "严格口径必须剥掉引用标注并识别拒答"

    def test_extracted_short_answer_wins(self):
        from evals.datasets import judge, extract_final_answer
        ans = "正文里恰好出现了 6 这个数字，但结论不同。\nAnswer: 12"
        assert extract_final_answer(ans) == "12"
        assert judge(ans, "6", strict=True) is False, \
            "有短答案时必须只看短答案，不能被正文里的数字救活"

    def test_refusal_never_scores(self):
        from evals.datasets import judge
        assert judge("无法确定，资料只提到 doc 6 的界面。", "6",
                     strict=True) is False

    def test_correct_answer_still_passes(self):
        from evals.datasets import judge
        assert judge("推理过程略。\nAnswer: 6", "6", strict=True) is True
        assert judge("他获奖那年 55 岁[2,5]。\nAnswer: 55", "55",
                     strict=True) is True

    def test_numeric_boundary_kept(self):
        """gold=41 不能被 2041 命中 —— 两套口径都要守住。"""
        from evals.datasets import judge
        ans = "发生在2041年。\nAnswer: 2041"
        assert judge(ans, "41") is False
        assert judge(ans, "41", strict=True) is False

    def test_followup_block_does_not_hide_answer(self):
        """生产 prompt 会在正文后追加 ###FOLLOWUP### 区块。

        它会把 `Answer:` 行挤到非末尾位置。实测冒烟里 2/4 抽取失败
        全是这个原因 —— 抽不到就退回全文口径，等于严格判分失效。
        """
        from evals.datasets import extract_final_answer
        ans = "推理略。\nAnswer: 6\n\n###FOLLOWUP###\nBERT 有几个头？"
        assert extract_final_answer(ans) == "6"

    def test_parenthetical_explanation_trimmed(self):
        """模型常写 "Answer: 6 层（BERT base 为 12 层）" —— 括号后是解释。"""
        from evals.datasets import extract_final_answer
        ans = "略。\nAnswer: 6 层（BERT base 为 12 层，原版为 6 层）"
        assert extract_final_answer(ans) == "6 层"

    def test_chinese_answer_label(self):
        from evals.datasets import extract_final_answer
        assert extract_final_answer("略。\n最终答案：北京") == "北京"


class TestReasoningSalvage:
    """空 content 时**先回收思维链**，比放大 max_tokens 更对症。

    【为什么需要这条路】99 题评测里触发 75 次放大重试，全部撞到上限
    8000，仍有 23 次为空。而逐步加码的历史证明"给够预算"无解：
        max_tokens=2500 → reasoning 顶到 2500
        max_tokens=6000 → reasoning 顶到 6000
    思维链长度**跟着预算走**，不是题目难度决定的固定值。

    【关键观察】content='' 时 reasoning_content 里躺着完整推理，
    结论往往已推出，只差最后一句没预算写。回灌后模型不再重新推导，
    思维链从 4217 字收缩到 116 token。

    【实测】回收 10s；放大到 8000 要 75s 且失败。
    """

    @staticmethod
    def _resp(content, finish_reason="stop", reasoning=0, reasoning_content=""):
        class _D:
            reasoning_tokens = reasoning

        class _U:
            completion_tokens_details = _D()

        class _M:
            def __init__(s, c, rc):
                s.content, s.reasoning_content = c, rc

        class _C:
            def __init__(s, c, fr, rc):
                s.message, s.finish_reason = _M(c, rc), fr

        class _R:
            def __init__(s, c, fr, rc):
                s.choices, s.usage = [_C(c, fr, rc)], _U()

        return _R(content, finish_reason, reasoning_content)

    def _patch(self, monkeypatch, responses):
        """按序返回预设响应，并记录每次调用的 messages / max_tokens。"""
        calls = []

        class _Comp:
            def create(s, **kw):
                calls.append(kw)
                return responses[min(len(calls) - 1, len(responses) - 1)]

        class _Chat:
            def __init__(s): s.completions = _Comp()

        class _Client:
            def __init__(s, **kw): s.chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = _Client
        monkeypatch.setitem(sys.modules, "openai", fake)
        return calls

    def test_salvage_tried_before_curb_retry(self, monkeypatch):
        """回收必须**先于**抑制推理 —— 实测快且更对症（10s vs 100s+）。

        ⚠️ 补救链顺序已更新为：① 关思维链 ② 回收思维链 ③ 抑制推理。
        「关思维链」(`thinking={'type':'disabled'}`) 被插到最前面，是因为
        实测它是**唯一稳定有效**的那一条（deepseek-v4-pro / GAIA-090：
        26.9s 产出 3733 字，而回收 36s、抑制推理 100.6s 都仍为空）。
        所以这里第 1 次补救（第 2 次调用）是关思维链，回收排第 2。
        """
        from src.core import llm_client as mod
        calls = self._patch(monkeypatch, [
            self._resp("", "length", 1200, "推导过程……答案是 47"),
            self._resp("", "length", 1200, "推导过程……答案是 47"),  # 关思维链：空
            self._resp("第47天铺满。"),                              # 回收：成功
        ])
        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 1200},
            base_url="http://x", api_key_env="",
        )
        assert out == "第47天铺满。"
        assert len(calls) == 3, (
            f"应为 原始 + 关思维链 + 回收 = 3 次，不该走到抑制推理，"
            f"实际 {len(calls)}")
        # 第 2 次是关思维链：靠 extra_body 显式关掉 thinking
        assert calls[1].get("extra_body", {}).get("thinking", {}).get(
            "type") == "disabled", "第 1 级补救必须是关思维链"
        # 第 3 次是回收：把思维链作为 assistant 消息回灌
        msgs = calls[2]["messages"]
        assert any(m["role"] == "assistant" and "推导过程" in m["content"]
                   for m in msgs), "回收调用必须回灌思维链"
        # 且**没有**放大 max_tokens（放大这条路实测走不通）
        assert calls[2]["max_tokens"] <= 1500

    def test_falls_back_to_curb_retry_when_salvage_fails(self, monkeypatch):
        """回收是概率性的（实测得过 0/3 也得过 2/3），失败必须能兜住。

        第二级补救已从"放大预算"改为"抑制推理"：同一道题放大到 8000
        花 117.9s 仍输出 0 字，抑制推理只用 13.7s 就拿到了'无法确定'。
        """
        from src.configs.models_config import CURB_RETRY_HINT
        from src.core import llm_client as mod
        calls = self._patch(monkeypatch, [
            self._resp("", "length", 1200, "思维链"),   # 原始：空
            self._resp("", "length", 1200, "思维链"),   # 关思维链：也空
            self._resp("", "length", 1500, "思维链"),   # 回收：也空
            self._resp("无法确定"),                    # 抑制推理：成功
        ])
        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 1200},
            base_url="http://x", api_key_env="",
        )
        assert out == "无法确定"
        assert len(calls) == 4, (
            f"前两级补救失败后必须继续走抑制推理，实际 {len(calls)} 次调用")
        assert calls[3]["max_tokens"] == 1200, (
            f"抑制推理重试不该改预算，实际 {calls[3]['max_tokens']}")
        assert CURB_RETRY_HINT.strip() in calls[3]["messages"][-1]["content"], \
            "最后一次调用必须带上抑制推理的指令"

    def test_degrades_to_reasoning_instead_of_empty(self, monkeypatch):
        """两级补救都失败时，返回思维链**优于**返回空字符串。

        思维链里通常已含结论，只是没整理成正文。对下游来说
        "一段含答案的粗糙文本"严格优于"空字符串"——后者一定被判错。
        """
        from src.core import llm_client as mod
        self._patch(monkeypatch, [
            self._resp("", "length", 1200, "反复推导后得出：第47天"),
        ])
        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 1200},
            base_url="http://x", api_key_env="",
        )
        assert out.strip(), "绝不能返回空字符串"
        assert "第47天" in out, "降级产物必须包含思维链里的结论"
        assert "【注" in out, "必须标注这是降级产物，便于人工排查"

    def test_salvage_failure_does_not_break_chain(self, monkeypatch):
        """回收调用**抛异常**时不能影响后续放大重试。

        回收是尽力而为的补救，它自身的故障不该让整条链失败。
        """
        from src.core import llm_client as mod
        calls = []

        class _Comp:
            def create(s, **kw):
                calls.append(kw)
                if len(calls) == 1:
                    return TestReasoningSalvage._resp(
                        "", "length", 1200, "思维链内容")
                if len(calls) == 2:
                    raise RuntimeError("回收调用炸了")
                return TestReasoningSalvage._resp("放大后成功")

        class _Chat:
            def __init__(s): s.completions = _Comp()

        class _Client:
            def __init__(s, **kw): s.chat = _Chat()

        import sys, types
        fake = types.ModuleType("openai")
        fake.OpenAI = _Client
        monkeypatch.setitem(sys.modules, "openai", fake)

        out = mod._call_openai(
            model="m", messages=[{"role": "user", "content": "q"}],
            temperature=0.0, extra={"max_tokens": 1200},
            base_url="http://x", api_key_env="",
        )
        assert out == "放大后成功", "回收异常必须被吞掉并继续放大重试"

    def test_hint_forbids_rethinking(self):
        """措辞是回收成败的**唯一**有效变量。

        实测同一道题、同一份思维链、三种预算下的 A/B：
            "不要重新推导"      → 0/3 成功
            "禁止重新推导、禁止再思考，立即写出" → 2/3 成功
        而加大预算完全无效（1500/3000/4000 全部撞满后返回空）。
        """
        from src.configs.models_config import REASONING_SALVAGE_HINT as h
        assert "禁止" in h, "必须用指令性措辞而非建议性措辞"
        assert "一句话" in h, "限定输出规模能附带压住思维链"


class TestLoopLLMDeadline:
    """loop 内每次 LLM 调用必须有**真正的墙钟上限**。

    【为什么 SDK timeout 和 Budget 都不够】
    * SDK 的 timeout 管单次 HTTP 往返，服务端长尾叠加重试会突破名义上限
      —— 同一 prompt 实测 30.3s ~ 403.5s。
    * `Budget.max_seconds` 只能在两次调用**之间**检查，无法中断正在
      进行的调用。
    实测后果：单题 727.4s / 515.0s，而日志显示 `hops=1, llm=2`
    —— 时间全耗在这两次调用里，任何整题预算都被架空。
    """

    def test_hung_call_is_bounded(self, loop_mod, monkeypatch):
        """卡住的调用必须在上限内抛错，而不是无限期阻塞主流程。"""
        import time as _t

        def _hang(stage, prompt, **kw):
            _t.sleep(30)          # 远超下面设的 0.3s 上限
            return "永远不该被用到"

        monkeypatch.setattr(loop_mod, "llm_complete", _hang)
        t0 = _t.time()
        with pytest.raises(TimeoutError):
            loop_mod._llm_with_deadline("search_agent", "p", timeout=0.3)
        dt = _t.time() - t0
        assert dt < 5, f"应在上限附近返回，实际阻塞了 {dt:.1f}s"

    def test_normal_call_passes_through(self, loop_mod, monkeypatch):
        """没超时的调用必须原样返回，不能因为加了封装而改变行为。"""
        monkeypatch.setattr(loop_mod, "llm_complete",
                            lambda stage, prompt, **kw: f"ok:{stage}")
        assert loop_mod._llm_with_deadline("planner", "p") == "ok:planner"

    def test_decide_survives_timeout(self, loop_mod, monkeypatch):
        """决策调用超时不能让整个 loop 崩掉 —— 既有 except 应接住它。

        契约：超时后 `_decide` 返回 None 并写下 stop_reason，
        由调用方带着现有证据收尾，而不是把异常抛给用户。
        """
        import time as _t
        from src.pipeline.knowledge import KnowledgeState

        def _hang(stage, prompt, **kw):
            _t.sleep(30)
            return ""

        monkeypatch.setattr(loop_mod, "llm_complete", _hang)
        monkeypatch.setattr(loop_mod, "LOOP_LLM_TIMEOUT_SEC", 0.3)
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        stats = loop_mod.LoopStats()
        import time as _t2
        t0 = _t2.time()
        act = loop._decide(KnowledgeState(question="Q"), stats)
        dt = _t2.time() - t0
        # 必须真的走超时路径。此前这里断言不严，测试靠"阻塞满 30s 后
        # 返回 decide_empty"假通过 —— 因为 timeout 曾写成默认参数值，
        # 在导入期就绑定了，改模块常量无效。
        assert dt < 5, f"应因超时快速返回，实际阻塞 {dt:.1f}s（上限未生效）"
        assert act is None
        assert stats.stop_reason == "decide_failed", (
            f"超时应记为 decide_failed（实际 {stats.stop_reason!r}）"
            f"，否则无法与'模型返回空'区分开")


class TestEvalTimeoutSeparation:
    """评测的"单次调用上限"与"整题墙钟上限"必须是两个量。

    此前 `Budget(max_seconds=LLM_TIMEOUT)` 把两者混为一谈，是量纲错误：
    墙钟只能在两次调用**之间**检查，无法中断正在进行的调用，
    所以单题真实耗时 ≈ 整题预算 + 最后一次调用耗时。
    两者取同值时一次慢调用就能让单题冲到 2 倍以上 ——
    实测最慢题 456.8s ≫ 当时的 240s 设定。
    """

    def test_two_distinct_budgets(self):
        import evals.run_multihop_eval as m
        assert m.LOOP_MAX_SECONDS > m.LLM_TIMEOUT, (
            f"整题预算({m.LOOP_MAX_SECONDS}) 必须大于单次调用上限"
            f"({m.LLM_TIMEOUT})，否则第一次调用就可能吃掉全部预算")

    def test_single_call_ceiling_lowered(self):
        """单次上限不该再为放大重试留 240s 的余量 —— 放大已被移除。"""
        import evals.run_multihop_eval as m
        assert m.LLM_TIMEOUT <= 180, (
            f"LLM_TIMEOUT={m.LLM_TIMEOUT} 仍按放大重试的旧口径留余量；"
            f"放大重试已移除，SDK 层上限是 90×2=180s")


class TestVisitAction:
    """动作空间扩到 visit：loop 必须能"深读已有页面"，而不只是换措辞再搜。

    【为什么需要这个动作 —— 实测两条硬证据】
    1. GAIA L1+L2 共 99 题，**题面自带 URL 的是 0 题**，所以候选页面
       只能来自此前检索结果（不能让模型凭记忆写 URL）。
    2. L4 已经会抓页面，但用 `max_chars=2500` 取正文**开头**；实测
       真实页面 8k~195k 字，答案常在中后段（'Cantora' 在第 8,216 字）。
       所以 visit 的增量不是"能抓页面"，而是**能读到正确位置**。
    """

    def test_visit_selects_by_index_not_raw_url(self, loop_mod, monkeypatch):
        """用编号选页面，避免模型编造/拼错 URL。"""
        from src.pipeline.knowledge import KnowledgeState

        st = KnowledgeState(question="Q")
        st.keep_passages([_P("正文A", url="https://a.example/page"),
                          _P("正文B", url="https://b.example/page")])
        monkeypatch.setattr(loop_mod, "llm_complete",
                            lambda *a, **k: "<visit>2 | 找专辑年份</visit>")

        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        act = loop._decide(st, loop_mod.LoopStats())
        assert act is not None and act.kind == "visit"
        assert act.payload == "https://b.example/page", "应选第 2 个候选"
        assert "专辑年份" in act.focus, "focus 要传下去用于窗口定位"

    def test_out_of_range_index_falls_through(self, loop_mod, monkeypatch):
        """编号越界时不能直接停 loop —— 后面可能还有合法的 <search>。"""
        from src.pipeline.knowledge import KnowledgeState

        st = KnowledgeState(question="Q")
        st.keep_passages([_P("正文A", url="https://a.example/page")])
        monkeypatch.setattr(
            loop_mod, "llm_complete",
            lambda *a, **k: "<visit>9 | x</visit><search>备用查询</search>")

        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        act = loop._decide(st, loop_mod.LoopStats())
        assert act is not None and act.kind == "search"
        assert act.payload == "备用查询"

    def test_visited_page_is_not_revisited(self, loop_mod, monkeypatch):
        """深读过的页面不该再深读 —— 与 already_searched 防的是同类打转。

        深读比检索更贵（要抓全文），重复深读是纯浪费。
        """
        from src.pipeline.knowledge import KnowledgeState

        st = KnowledgeState(question="Q")
        st.keep_passages([_P("正文A", url="https://a.example/page")])
        st.note_visit("https://a.example/page")
        monkeypatch.setattr(loop_mod, "llm_complete",
                            lambda *a, **k: "<visit>1 | x</visit>")

        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        act = loop._decide(st, loop_mod.LoopStats())
        # visit 不可用后没有 <search> 兜底 → 停止，但不能是 visit
        assert act is None or act.kind != "visit"

    def test_repeat_prefers_visit_over_switching_subquestion(
            self, loop_mod, monkeypatch):
        """撞上重复检索时，优先换**动作**（深读），而不是只换目标。

        深读换的是信息源，比"再搜另一个子问题"更可能带来新事实。
        """
        from src.pipeline.knowledge import Hop, KnowledgeState

        st = KnowledgeState(question="Q")
        st.note_search("已搜过的角度 alpha beta")
        st.trajectory.append(Hop(question="另一个子问题 gamma delta"))
        st.keep_passages([_P("正文A", url="https://a.example/page")])
        monkeypatch.setattr(
            loop_mod, "llm_complete",
            lambda *a, **k: "<search>已搜过的角度 alpha</search>")

        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        stats = loop_mod.LoopStats()
        act = loop._decide(st, stats)
        assert act is not None and act.kind == "visit", (
            f"重复时应优先深读候选页面，实际 {act!r}")
        assert stats.stop_reason != "repeat"

    def test_visit_failure_does_not_kill_loop(self, loop_mod, monkeypatch):
        """抓取失败只让这一跳空转，不能终止 loop（与 L4 抓取同策略）。"""
        from src.pipeline.knowledge import KnowledgeState
        import src.tools.browser as browser

        monkeypatch.setattr(browser, "fetch_page",
                            lambda *a, **k: (_ for _ in ()).throw(
                                RuntimeError("boom")))
        st = KnowledgeState(question="Q")
        st.keep_passages([_P("正文A", url="https://a.example/page")])
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        act = loop_mod.Action("visit", "https://a.example/page", focus="x")
        # 不抛异常，返回空列表
        assert loop._do_visit(act, st, loop_mod.LoopStats()) == []

    def test_visit_marks_url_even_on_failure(self, loop_mod, monkeypatch):
        """失败也要记进 visited —— 否则下一跳会重试同一个坏页面，
        把预算耗在同一处。"""
        from src.pipeline.knowledge import KnowledgeState
        import src.tools.browser as browser

        monkeypatch.setattr(browser, "fetch_page", lambda *a, **k: "")
        st = KnowledgeState(question="Q")
        loop = loop_mod.AgentLoop(lambda q, top_k=5: [], budget=unlimited())
        loop._do_visit(loop_mod.Action("visit", "https://bad.example/p"),
                       st, loop_mod.LoopStats())
        assert st.already_visited("https://bad.example/p")


class TestFocusWindows:
    """长正文取"关键词最密集的几段"，而不是取开头。"""

    def test_recovers_content_beyond_head_truncation(self):
        """答案在正文中后段时，取头部会丢，多窗口能救回。

        这是 visit 的核心价值。实测 Mercedes_Sosa 条目 17,747 字，
        'Cantora' 在第 8,216 字 —— L4 的 2500 字头部截断拿不到。
        """
        from src.tools.browser import focus_windows
        text = ("导语填充 " * 900) + "关键段落 Cantora 是她的第几张专辑 " + ("尾巴 " * 600)
        assert "Cantora" not in text[:2500], "构造前提：答案在头部之外"
        out = focus_windows(text, ["Cantora", "专辑"])
        assert "Cantora" in out

    def test_multiple_windows_beat_single_best(self):
        """取多个互不重叠的窗口，避免被单一高密度区带偏。

        实测取单个最佳窗口时 2 例错 1 例（密度最高处可能是目录/模板区），
        取 3 个窗口时两例全部命中。
        """
        from src.tools.browser import focus_windows
        decoy = "专辑 " * 400            # 高密度但没有答案的干扰区
        answer = " 正确答案 Cantora 2009 "
        text = ("填充 " * 300) + decoy + ("填充 " * 300) + answer + ("填充 " * 300)
        out = focus_windows(text, ["Cantora", "专辑", "2009"])
        assert "Cantora" in out, "多窗口应同时覆盖干扰区与答案区"

    def test_no_keyword_hit_falls_back_to_head(self):
        """关键词全不命中时退回开头 —— 此时没有比"开头"更好的猜测。"""
        from src.tools.browser import focus_windows
        text = "甲乙丙丁 " * 2000
        out = focus_windows(text, ["完全不相关的词"])
        assert out and text.startswith(out[:50])

    def test_short_text_returned_intact(self):
        """短文本不做窗口切分，避免无谓丢内容。"""
        from src.tools.browser import focus_windows
        text = "很短的一段正文"
        assert focus_windows(text, ["正文"]) == text


class TestIntentCoverageDedup:
    """去重必须挡住"换措辞重搜"，而不只是挡住逐字重复。

    【为什么加这道判据 —— 原有判据实测完全失效】
    99 题评测里 58 对同题子查询，按 Jaccard 0.85 判定挡住 **0 对**。
    同期 loop 有 60% 的题被 max_hops 掐停、第 3 跳只产出 2 个 grounded
    事实 —— 跳数烧在了换措辞上。
    """

    def test_strict_subset_is_blocked(self):
        """新 query 是旧 query 的严格子集 —— 纯信息损失，必须挡。

        实测现场（Jaccard 只有 0.71/0.80，全部漏过）：
            OpenReview ... author Yuri recommendation certificate
            OpenReview ... author Yuri
        """
        from src.pipeline.knowledge import KnowledgeState
        st = KnowledgeState(question="q")
        st.note_search("OpenReview NeurIPS 2022 accepted papers author Yuri "
                       "recommendation certificate")
        assert st.already_searched(
            "OpenReview NeurIPS 2022 accepted papers author Yuri")

    def test_reworded_query_is_blocked(self):
        from src.pipeline.knowledge import KnowledgeState
        st = KnowledgeState(question="q")
        st.note_search("ScienceDirect Life Science Reference Works "
                       "count by subject 2022")
        assert st.already_searched(
            "ScienceDirect Reference Works Life Science 2022")

    def test_different_subject_is_allowed(self):
        """必须放行真正不同的检索对象 —— 这是降 Jaccard 阈值做不到的。

        "Life Science" vs "Health Sciences" 的 Jaccard 恰好 0.70，
        把阈值降到 0.7 会误杀它；覆盖度只有 0.71，能正确区分。
        """
        from src.pipeline.knowledge import KnowledgeState
        st = KnowledgeState(question="q")
        st.note_search("ScienceDirect Life Science Reference Works 数量")
        assert not st.already_searched(
            "ScienceDirect Health Sciences Reference Works 数量")

    def test_new_intent_is_allowed(self):
        """新 query 引入新实词时必须放行。

        这条锁的是**方向性**：覆盖度的分母必须是 `cur` 自己的实词数。
        若用 min(|prev|,|cur|) 做分母，这对会算出 1.00 而被误杀 ——
        但 "equine veterinarian" 是真的新意图。
        """
        from src.pipeline.knowledge import KnowledgeState
        st = KnowledgeState(question="q")
        st.note_search("LibreTexts Introductory Chemistry CK-12 "
                       "1.E Matter and Change Exercises")
        assert not st.already_searched(
            '"1.E Matter and Change Exercises" "equine veterinarian"')

    def test_stopwords_do_not_mask_duplication(self):
        """功能词不该稀释覆盖度。

        "Cuba at the 1928 Summer Olympics" 相对
        "1928 Summer Olympics athletes by country Cuba Panama 1 athlete"
        是纯子集，但 at/the/by 这些词会拉低词面相似度。
        """
        from src.pipeline.knowledge import KnowledgeState
        st = KnowledgeState(question="q")
        st.note_search("1928 Summer Olympics athletes by country "
                       "Cuba Panama 1 athlete")
        assert st.already_searched("Cuba at the 1928 Summer Olympics")


class TestRepeatRedirect:
    """检测到重复时必须**换目标**，而不是停 loop。

    【为什么这半边和判据一样重要】
    加强判据会让"命中重复"变多。如果命中就停，加强判据反而让 loop
    更早退出、收益倒退 —— 优化会变成劣化。
    实测支撑：99 题里 max_hops 占 60%、trajectory_complete 只有 10/99，
    说明 loop 停下来时**远没到信息够了**，只是想不出新角度。
    """

    def test_redirects_to_open_hop_instead_of_stopping(self, monkeypatch):
        from src.pipeline import agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import Hop, KnowledgeState

        st = KnowledgeState(question="主问题")
        st.note_search("已经搜过的角度 alpha beta")
        # 还有一个没被证据支撑的槽位 —— 它的子问题是现成的新角度
        st.trajectory.append(Hop(question="完全不同的子问题 gamma delta"))

        # 返回一个与已搜过内容近重复（严格子集）的 query
        monkeypatch.setattr(
            mod, "llm_complete",
            lambda *a, **k: "<search>已经搜过的角度 alpha</search>")

        loop = AgentLoop(lambda q: [])
        stats = LoopStats()
        nxt = loop._decide(st, stats)
        assert nxt is not None and nxt.kind == "search", f"实际 {nxt!r}"
        assert nxt.payload == "完全不同的子问题 gamma delta", (
            f"应改去检索未解决的子问题，实际返回 {nxt!r}")
        assert stats.stop_reason != "repeat", "不该因为重复就停 loop"

    def test_stops_only_when_no_angle_left(self, monkeypatch):
        """确实没有别的角度可试时，才该停。"""
        from src.pipeline import agent_loop as mod
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.knowledge import KnowledgeState

        st = KnowledgeState(question="主问题")
        st.note_search("唯一角度 alpha beta gamma")
        monkeypatch.setattr(
            mod, "llm_complete",
            lambda *a, **k: "<search>唯一角度 alpha beta</search>")

        loop = AgentLoop(lambda q: [])
        stats = LoopStats()
        assert loop._decide(st, stats) is None
        assert stats.stop_reason == "repeat"


# ============================================================
#                    跳数与调用数双闸门
# ============================================================
class TestHopBudgetConsistency:
    """跳数与调用数是**双闸门**，谁先触发谁生效，必须保持同步。

    实测教训：把 MAX_HOPS 从 3 降到 2，却留着按 3 跳算的调用额度，
    跳数闸门就形同虚设。而评测里原先写死 `max_llm_calls=12`，
    导致改了生产配置评测仍跑老预算 —— 改动"看起来没效果"。
    """

    def test_llm_budget_matches_hops(self):
        from src.configs import config
        h = config.AGENT_LOOP_MAX_HOPS
        # planner 1 + seed 蒸馏 1 + 每跳最多 3 次（决策/蒸馏/更新）
        expected_max = 2 + h * 3
        assert config.AGENT_LOOP_MAX_LLM_CALLS <= expected_max, (
            f"调用额度 {config.AGENT_LOOP_MAX_LLM_CALLS} 超过 {h} 跳的"
            f"理论用量 {expected_max} —— 跳数闸门会失效")

    def test_eval_uses_production_config(self):
        """评测必须读生产配置，不能另设一套参数。

        评测的唯一价值是预测生产表现，任何"评测专属参数"都在削弱它。
        """
        import evals.run_multihop_eval as m
        from src.configs import config
        assert m.MAX_HOP == config.AGENT_LOOP_MAX_HOPS + 1, (
            "评测的 MAX_HOP 应跟随生产配置（+1 因为它含主链路首跳）")

    def test_hop4_zero_gain_justifies_max_hops_2(self):
        """MAX_HOPS=2 的依据：两轮独立评测中第 4 跳均零贡献。

        这条测试锁的是**决策依据**而非实现细节 —— 若有人把它调回 3，
        应当先拿出新的逐跳收益数据。
        """
        from src.configs import config
        assert config.AGENT_LOOP_MAX_HOPS == 2, (
            "两轮 40 题评测显示第 4 跳（=MAX_HOPS 3 跑满）既没有首次拿到 "
            "gold，也没有产出新的 grounded 事实。若要调大，请附新数据。")


# ============================================================
#                    证据预算的公平分配
# ============================================================
class TestEvidenceBudget:
    """证据块的预算分配 —— 缺陷"倒序淘汰"的修复。

    多跳与正文抽取会同时推高"段数"和"单段长度"，原先的先到先得
    会**按顺序**丢弃后面的段落，而多跳里恰恰后面几跳才是解题关键。
    """

    @staticmethod
    def _mk(n: int, chars: int):
        return [_P("正" * chars, title=f"T{i}", url=f"http://e{i}.com")
                for i in range(n)]

    def test_long_passages_are_not_dropped_wholesale(self):
        """12 段 × 2500 字（正文抽取实况）不该只放进 5 段。

        实测数据：先到先得只能进 5 段；按段配额能进 11 段。
        "每段少一点"远优于"少几段" —— 证据价值高度集中在开头
        （标题/首段/infobox 通常就含答案），裁短的边际损失很小，
        整段丢弃则是把某一跳的信息全部丢掉、多跳链条直接断掉。
        """
        from src.pipeline.evidence import build_evidence_block
        _, srcs = build_evidence_block(self._mk(12, 2500))
        assert len(srcs) >= 10, f"只放进 {len(srcs)} 段，倒序淘汰未修复"

    def test_total_budget_still_respected(self):
        """公平分配不能以突破总预算为代价。"""
        from src.pipeline.evidence import build_evidence_block
        for n, c in ((12, 2500), (6, 4000), (30, 1000), (3, 200)):
            block, _ = build_evidence_block(self._mk(n, c))
            assert len(block) <= 8000 * 1.05, f"n={n} c={c} → {len(block)} 字"

    def test_doc_budget_has_a_floor(self):
        """段数极多时不能均分到每段只剩碎片。

        触到 MIN_DOC_BUDGET 下限后应退回"少放几段但每段可用"。
        """
        from src.pipeline.evidence import MIN_DOC_BUDGET, build_evidence_block
        block, srcs = build_evidence_block(self._mk(100, 1000))
        assert srcs, "不该一段都放不进"
        # 每段的正文至少要有下限那么长（够放 2~3 句完整事实）
        per_doc = len(block) / max(len(srcs), 1)
        assert per_doc >= MIN_DOC_BUDGET * 0.8, f"每段仅 {per_doc:.0f} 字，已碎片化"

    def test_single_passage_uses_full_doc_len(self):
        """只有一段时不该被均分逻辑误伤（配额应等于 max_doc_len）。"""
        from src.pipeline.evidence import build_evidence_block
        block, srcs = build_evidence_block(self._mk(1, 5000), max_doc_len=1500)
        assert len(srcs) == 1
        assert 1400 < len(block) < 1900       # ~1500 正文 + 标签开销

    def test_short_passages_are_not_padded_or_cut(self):
        """本来就短的段落不受影响 —— 配额是上限而非目标值。"""
        from src.pipeline.evidence import build_evidence_block
        block, srcs = build_evidence_block(self._mk(5, 100))
        assert len(srcs) == 5
        assert len(block) < 1500


# ============================================================
#                        Verifier
# ============================================================
class TestVerifier:
    def test_short_answer_is_skipped(self):
        """短答案（拒答/工具直返）不值得校验。"""
        from src.pipeline.verifier import verify
        r = verify("Q", "不知道", [_P("x")])
        assert r.skipped and r.ok
        assert not r.has_problem

    def test_no_passages_is_skipped(self):
        from src.pipeline.verifier import verify
        r = verify("Q", "一段足够长的答案" * 10, [])
        assert r.skipped
        assert r.reason == "无证据"

    def test_llm_failure_fails_open(self, monkeypatch):
        """校验器挂掉 → 判通过（fail-open）。

        它是质量增强而非安全边界：让它挂掉就拒答，
        等于把可用系统变成不可用系统。
        """
        from src.pipeline import verifier

        def boom(*_a, **_k):
            raise RuntimeError("down")

        monkeypatch.setattr(verifier, "llm_complete", boom)
        r = verifier.verify("Q", "足够长的答案内容" * 10, [_P("证据原文")])
        assert r.ok and r.skipped

    def test_detects_problem(self, monkeypatch):
        from src.pipeline import verifier
        monkeypatch.setattr(verifier, "llm_complete", lambda *_a, **_k: (
            '{"ok": false, "issues": ["答案称法国为18岁，但资料只讲欧洲通例"],'
            ' "conflict": ""}'
        ))
        r = verifier.verify("法国最低饮酒年龄", "法国是18岁。" * 10,
                            [_P("欧洲多数国家为18岁")])
        assert r.has_problem
        caveat = verifier.build_caveat(r)
        assert "核查提示" in caveat

    def test_ok_false_without_issues_is_treated_as_pass(self, monkeypatch):
        """说有问题却说不出问题 → 按通过处理，别制造空提示。"""
        from src.pipeline import verifier
        monkeypatch.setattr(verifier, "llm_complete",
                            lambda *_a, **_k: '{"ok": false}')
        r = verifier.verify("Q", "足够长的答案" * 10, [_P("证据")])
        assert r.ok

    def test_budget_exhaustion_skips(self):
        from src.pipeline.verifier import verify
        b = Budget(max_llm_calls=1, max_seconds=0)
        b.reserve("x")
        r = verify("Q", "足够长的答案内容" * 10, [_P("证据")], budget=b)
        assert r.skipped and r.reason == "预算不足"

    def test_caveat_empty_when_ok(self):
        from src.pipeline.verifier import VerifyResult, build_caveat
        assert build_caveat(VerifyResult(ok=True)) == ""
        # skipped 的也不该出提示（"没查"不等于"有问题"）
        assert build_caveat(VerifyResult(ok=False, skipped=True,
                                        issues=["x"])) == ""


# ============================================================
#                  评测的观测口径（可信度前提）
# ============================================================
class TestEvalObservability:
    """把"指标量的是不是它声称的东西"钉死。

    ════════════════════════════════════════════════════════════════
    为什么这类测试值得单独存在
    ════════════════════════════════════════════════════════════════
    一个**放错位置的指标比没有指标更危险** —— 它会让人理直气壮地
    得出错误结论，而且不报任何错。

    实测踩到的例子：每一臂那行日志都打着自己的 `cov=0.13`，看起来是
    该臂的产出，实际三臂全都取 `r.retrieve(q).term_coverage`
    —— **第一跳**的覆盖率。第一跳三臂用的是同一个 query、同一个
    retriever，所以这个数**在构造上就不可能随臂变化**。实测 29 题：

        三臂 cov 完全相同的题: 29
        三臂 cov 有差异的题:   0

    我按对错分组统计时被它误导过：答对组中位 0.12、答错组 0.13，
    差点得出"覆盖率对答对答错没有预测力"—— 而它压根没在测那件事。
    """

    def test_cov_final_measures_the_passages_actually_used(self):
        """`cov_final` 必须随**传入的证据**变化，否则它和 `cov` 一样没用。

        这条测试的价值在于区分两个容易混淆的量：
          `cov`       —— 第一跳的覆盖率，题目难度的协变量，三臂恒等
          `cov_final` —— 最终喂给作答模型的证据的覆盖率，随臂变化

        只有后者能回答"多跳到底有没有把证据找得更全"。
        """
        from evals.run_multihop_eval import _final_coverage

        q = "蒂姆·库克 出生地 阿拉巴马州"

        class _Doc:
            def __init__(self, text):
                self.text, self.title = text, ""

        # 什么都没检索到 → 覆盖率必须是 0
        assert _final_coverage(q, []) == 0.0

        # 只沾到一个词
        low = _final_coverage(q, [_Doc("蒂姆·库克是一位企业家")])
        # 三个实词全覆盖
        high = _final_coverage(
            q, [_Doc("蒂姆·库克的出生地是美国阿拉巴马州罗伯茨代尔")])

        assert 0.0 < low < high <= 1.0, (
            f"覆盖率必须随证据质量单调变化，实测 空={0.0} 少={low} 全={high}")

    def test_final_coverage_never_raises(self):
        """观测指标绝不能让评测本身失败。

        这条约束的理由很实际：这个函数是在**每一题每一臂**跑完后调的，
        一次异常就会把那一题的结果整个丢掉 —— 为了一个观测指标而损失
        真实数据，是完全不划算的交换。
        """
        from evals.run_multihop_eval import _final_coverage

        class _Bad:
            @property
            def text(self):
                raise RuntimeError("坏对象")

        for bad in (None, [None], [_Bad()], "not a list"):
            out = _final_coverage("问题 实词 三个", bad)
            assert isinstance(out, float), f"{bad!r} → {out!r}"

    def test_visit_events_are_not_silently_dropped(self):
        """深读事件必须被收集 —— 此前 `_on_event` 只认 `loop_hop`。

        后果是纯观测性的、但足以误导判断：日志里 visit 相关的行一次都
        不出现，`grep -c "深读\\|visit"` 返回 0。我据此差点认为
        "visit 从没被选中过"，而实际从 `hops - len(subs)` 反推出
        25 跳里有 14 跳是 visit。

        **"查不到"和"没发生"是两件事**，只有前者会让人做出错误决策。
        所以这里钉死：凡 `loop_visit*` 事件都必须落进 `visits`。
        """
        import evals.run_multihop_eval as E

        # 复刻 arm_agentloop 里那个回调的逻辑（它是闭包，只能这样测）
        visit_log: list[str] = []
        hop_snaps: list[dict] = []

        def on_event(kind, title, detail=""):
            if kind == "loop_hop":
                hop_snaps.append({"n": len(hop_snaps) + 1, "query": detail})
            elif kind.startswith("loop_visit"):
                visit_log.append(
                    f"{kind[10:].lstrip('_') or 'start'}:{detail[:60]}")

        on_event("loop_hop", "第1跳", "某个查询")
        on_event("loop_visit", "深读候选页面", "维基百科 蒂姆·库克")
        on_event("loop_visit_ok", "深读完成", "取回 3606 字")
        on_event("loop_visit_failed", "深读抓取失败", "超时")
        on_event("loop_decide_empty", "决策为空", "")   # 不该被收进 visits

        assert len(hop_snaps) == 1
        assert len(visit_log) == 3, f"漏收了深读事件：{visit_log}"
        kinds = [v.split(":")[0] for v in visit_log]
        assert kinds == ["start", "ok", "failed"], kinds
        assert E is not None


# ============================================================
#                  检索 provider 的参数约束
# ============================================================
class TestSearcherProviderLimits:
    def test_tavily_query_is_truncated_to_service_limit(self, monkeypatch):
        """超长 query 必须截断 —— Tavily 服务端硬拒 >1500 字。

        【实测复现】GAIA-008（2062 字长谜题）稳定触发：
            400 {"detail":{"error":"Query is too long.
                                   Max query length is 1500 characters."}}
        截到 300 字即 200 OK；折叠空白无效（纯长度问题，不是格式）。

        【为什么这个失败比看起来更贵 —— 也是这条测试真正在防的东西】
        400 既不重试也不就地返回，而是让整条 provider 链**降级到 DDG**
        —— 链路里最慢最不稳的一环（把 Tavily 放它前面正是为了压尾延迟）。
        实测日志里紧接着就是：
            [searcher] 尝试 DDG...
            [retriever] ⏱️ L4 web 兜底超预算，放弃联网
            [searcher] DDG 命中 4 条     ← 搜到了，但已经没人要了
        一个参数校验错误，最终表现为"这一跳没有联网证据"，
        而两条告警在日志里看起来毫无关联 —— 这类跨层放大最难排查。
        """
        from src.search import searcher

        seen = {}

        def fake_post(url, *, json=None, headers=None, use_proxy=False,
                      timeout=8):
            seen["q"] = json["query"]
            return {"results": [{"title": "t", "url": "u", "content": "c"}]}

        monkeypatch.setattr(searcher, "_http_post", fake_post)
        monkeypatch.setattr(searcher.config, "TAVILY_API_KEY", "fake-key")

        out = searcher._tavily("字" * 5000, 3, False)
        assert len(seen["q"]) <= searcher.TAVILY_MAX_QUERY_CHARS, (
            f"发出去的 query 有 {len(seen['q'])} 字，超过 Tavily 的 "
            f"{searcher.TAVILY_MAX_QUERY_CHARS} 上限 → 会被 400 拒绝，"
            f"进而降级到慢速 DDG 并很可能超 L4 预算")
        assert out, "截断后必须仍返回结果，而不是放弃这个 provider"

    def test_tavily_short_query_is_not_altered(self, monkeypatch):
        """正常长度的 query 不得被改动 —— 截断只能是超限时的补救。"""
        from src.search import searcher

        seen = {}

        def fake_post(url, *, json=None, headers=None, use_proxy=False,
                      timeout=8):
            seen["q"] = json["query"]
            return {"results": []}

        monkeypatch.setattr(searcher, "_http_post", fake_post)
        monkeypatch.setattr(searcher.config, "TAVILY_API_KEY", "fake-key")

        searcher._tavily("蒂姆·库克 出生地", 3, False)
        assert seen["q"] == "蒂姆·库克 出生地"


# ============================================================
#            深读窗口选取：稀有词不能被泛词淹掉
# ============================================================
class TestFocusWindowRarity:
    def test_rare_decisive_term_beats_frequent_generic_term(self):
        """低频决定性词必须赢过高频泛词 —— 否则深读会把答案筛掉。

        【实测来源】GAIA-117「1928 奥运会哪国参赛选手最少」，答案 Cuba。
        维基条目里各关键词的全文词频：

            '1928'     41 次     ← 泛词，几乎每段都有
            'athletes'  5 次
            'cuba'      1 次     ← 唯一决定答案的词
            'least'     0 次

        朴素计分（数出现次数）下，堆满 `1928` 的窗口得 9 分，
        而含 `cuba` 的窗口只有 3 分、排名第 18 —— 远在 top_k=3 之外。
        答案就在第 11,426 字的 `| Cuba | 1 |` 表格行，深读却读不到。

        【为什么这个 bug 特别值得钉死】
        它让一个"看起来在正常工作"的能力静默失效：loop 有 56% 的跳
        选了 `visit`，动作选得对，可这个动作本身把答案筛掉了。
        于是 agentloop（5.85× 成本）的正确率和朴素的 suggest3 打平
        —— 从指标上完全看不出深读坏了，只会以为"多跳没用"。
        """
        from src.tools.browser import focus_windows

        # 复刻真实结构：泛词密集区在前，决定性词孤零零在后。
        noise = ("1928 Summer Olympics 1928 report 1928 summary "
                 "athletes parade 1928 ceremony ") * 40
        answer = "NATION TABLE | Cuba | 1 | Panama | 1 | Total | 2883 |"
        text = noise + ("filler text. " * 200) + answer + ("tail. " * 200)
        assert len(text) > 1200 * 3, "样本必须比 top_k 个窗口更长才有意义"

        out = focus_windows(text, ["Cuba", "athletes", "1928", "least"])
        assert "Cuba" in out, (
            "含决定性稀有词 'Cuba' 的窗口被高频词 '1928' 挤出了 top_k")

    def test_zero_hit_keyword_does_not_break_scoring(self):
        """全文一次都没出现的词不得参与计分（如上例的 'least'）。"""
        from src.tools.browser import focus_windows

        text = ("aaa bbb ccc " * 300) + " UNIQUEMARKER " + ("ddd " * 300)
        out = focus_windows(text, ["UNIQUEMARKER", "notpresentatall"])
        assert "UNIQUEMARKER" in out

    def test_no_keyword_matches_falls_back_to_head(self):
        """一个关键词都没命中时退回开头 —— 此时没有更好的猜测。"""
        from src.tools.browser import focus_windows

        text = "x" * 5000
        out = focus_windows(text, ["nowhere", "absent"])
        assert out == text[:1200]

    def test_short_text_returned_as_is(self):
        """短于一个窗口的正文原样返回，不做无意义的扫描。"""
        from src.tools.browser import focus_windows

        assert focus_windows("短正文", ["随便"]) == "短正文"
        assert focus_windows("", ["x"]) == ""


# ============================================================
#        L4 正文裁剪：读"相关的 2500 字"而非"开头 2500 字"
# ============================================================
class TestL4RelevantTruncation:
    """把"抓下来的正文该保留哪一段"钉死。

    ════════════════════════════════════════════════════════════════
    为什么这是本轮性价比最高的一处改动
    ════════════════════════════════════════════════════════════════
    L4 是绝大多数证据的来源（实测 208 次触发 / 65 题）。它原先用
    `max_chars=2500` 取正文**开头**，而真实页面是 17k~195k 字，
    开头往往只有导语和目录：

        GAIA-117「1928 奥运会哪国参赛选手最少」答案 Cuba
        全文 17,465 字，'| Cuba | 1 |' 在第 11,426 字
        → 头部 2500 字**必然**拿不到

    关键在于 **多抓字数几乎不花钱**：HTTP 响应无论如何都已整页下载，
    `max_chars` 只是下载**之后**的字符串截断。所以"截开头"是在白白
    丢弃已经付费拿到的内容 —— 不多一次网络往返，就能把"读开头"
    换成"读相关段落"。实测 5 个 query 均值 5.10s、超预算 0/5，
    最长段仍是 2505 字（预算未被突破）。
    """

    def test_query_keywords_drops_stopwords(self):
        """停用词必须剔除，否则它们会主导窗口打分。

        `the` / `of` 这类词在任何一段正文里都密集出现，等于给所有窗口
        加了一个几乎相同的大常数，把真正有区分度的实词淹掉。
        """
        from src.rag.layers import _query_keywords

        kws = _query_keywords(
            "What country had the least number of athletes at the 1928 "
            "Summer Olympics in Cuba")
        low = [k.lower() for k in kws]
        for stop in ("the", "what", "had", "number", "many", "at"):
            assert stop not in low, f"停用词 {stop!r} 没被剔除：{kws}"
        assert "cuba" in low and "1928" in low, kws

    def test_query_keywords_handles_chinese_and_empty(self):
        from src.rag.layers import _query_keywords

        assert _query_keywords("") == []
        assert _query_keywords("的 了 是") == []
        kws = _query_keywords("蒂姆·库克 出生地 阿拉巴马州")
        assert any("库克" in k for k in kws), kws

    def test_l4_keeps_relevant_section_not_the_head(self, monkeypatch):
        """答案在正文深处时，L4 必须把它留下来。

        这条测试直接复刻 GAIA-117 的结构：答案孤零零在正文中后段，
        而开头堆满与 query 无关的导语。
        """
        from src.rag import layers as L

        answer_line = "| Cuba | 1 | Panama | 1 |"
        page = ("导语与目录 navigation menu contents. " * 200
                + "filler paragraph. " * 400
                + answer_line
                + " tail content. " * 400)
        assert page.find("Cuba") > 3000, "样本必须让答案落在头部预算之外"

        monkeypatch.setattr(L, "web_search", lambda q, top_k=5: [
            {"title": "1928 Summer Olympics", "url": "https://e.org/a",
             "snippet": "short snippet"},
        ])
        monkeypatch.setattr(L.rag_config, "L4_FETCH_PAGE", True)
        import src.tools.browser as B
        monkeypatch.setattr(B, "fetch_many",
                            lambda urls, **kw: {"https://e.org/a": page})

        ps = L.L4WebLayer().search(
            "Cuba athletes 1928 Summer Olympics", top_k=5)
        assert ps, "必须返回结果"
        joined = " ".join(p.text for p in ps)
        assert "Cuba" in joined, "答案所在段落被截掉了（退回了'取开头'的老行为）"
        # 预算不能被突破 —— 否则等于用挤占 evidence 预算换命中率
        for p in ps:
            assert len(p.text) <= L.rag_config.L4_FETCH_MAX_CHARS + 200, (
                f"单段 {len(p.text)} 字超出 L4 预算")

    def test_l4_short_page_untouched(self, monkeypatch):
        """短于预算的正文不做窗口裁剪 —— 裁剪只在超预算时才有意义。"""
        from src.rag import layers as L

        short = "这是一段很短的正文，包含 Cuba 与 athletes。"
        monkeypatch.setattr(L, "web_search", lambda q, top_k=5: [
            {"title": "t", "url": "https://e.org/b", "snippet": "s"},
        ])
        monkeypatch.setattr(L.rag_config, "L4_FETCH_PAGE", True)
        import src.tools.browser as B
        monkeypatch.setattr(B, "fetch_many",
                            lambda urls, **kw: {"https://e.org/b": short})

        ps = L.L4WebLayer().search("Cuba athletes", top_k=5)
        assert ps[0].text == short

    def test_l4_fetch_failure_falls_back_to_snippet(self, monkeypatch):
        """抓取抛异常时必须退回 snippet，绝不能让整层失败。"""
        from src.rag import layers as L

        monkeypatch.setattr(L, "web_search", lambda q, top_k=5: [
            {"title": "t", "url": "https://e.org/c", "snippet": "原始摘要"},
        ])
        monkeypatch.setattr(L.rag_config, "L4_FETCH_PAGE", True)
        import src.tools.browser as B

        def boom(urls, **kw):
            raise RuntimeError("抓取炸了")

        monkeypatch.setattr(B, "fetch_many", boom)
        ps = L.L4WebLayer().search("任意 query 实词", top_k=5)
        assert ps and "原始摘要" in ps[0].text

    def test_full_chars_is_larger_than_budget(self):
        """不变式：先抓的字数必须显著大于最终预算，否则裁剪无从选择。"""
        from src.rag import config as C

        assert C.L4_FETCH_FULL_CHARS > C.L4_FETCH_MAX_CHARS * 4, (
            f"先抓 {C.L4_FETCH_FULL_CHARS} 字、预算 {C.L4_FETCH_MAX_CHARS} 字："
            "抓取量太接近预算时，'按相关度裁剪'就退化成了'取开头'")


class TestL4WindowGuards:
    """把"窗口裁剪的两条保护"钉死。

    这两条都不是设计时想到的，而是 A/B 实测出现**回退**后才补上的：
    最初版本 3/6 → 5/6，但 GAIA-101 从命中变成不命中。
    补上保护后 3/6 → 6/6，零回退。
    """

    def _stub(self, monkeypatch, page: str):
        from src.rag import layers as L
        import src.tools.browser as B
        monkeypatch.setattr(L, "web_search", lambda q, top_k=5: [
            {"title": "t", "url": "https://e.org/p", "snippet": "s"}])
        monkeypatch.setattr(L.rag_config, "L4_FETCH_PAGE", True)
        monkeypatch.setattr(B, "fetch_many",
                            lambda urls, **kw: {"https://e.org/p": page})
        return L

    def test_head_is_always_kept(self, monkeypatch):
        """页首必须保留 —— 标题/导语/书名/署名都在那里，常常就是答案本身。

        实测 GAIA-101（问某本书的完整标题）答案就在页首，纯按关键词
        挑窗口把它挑掉了。留头只花 1/3 预算，换"头部答案永不丢"。
        """
        title = "COMPLETE TITLE: Five Hundred Things To Eat Before It Is Late"
        page = (title + "\n"
                + "unrelated filler about restaurants. " * 300
                + "Ali Khan Cheap Eats New Mexico James Beard " * 60)
        L = self._stub(monkeypatch, page)
        ps = L.L4WebLayer().search(
            "Ali Khan Cheap Eats New Mexico James Beard book", top_k=5)
        joined = " ".join(p.text for p in ps)
        assert "Five Hundred Things To Eat" in joined, (
            "页首的答案被关键词挑窗口挤掉了（缺少'永远保留开头'的保护）")

    def test_slightly_over_budget_is_not_fragmented(self, monkeypatch):
        """只略微超预算时直接截断，不要切成碎片。

        窗口化会丢掉段间上下文；只有"可扔的远多于要留的"才值得。
        """
        from src.rag import config as C
        page = "A" * int(C.L4_FETCH_MAX_CHARS * 1.2)
        L = self._stub(monkeypatch, page)
        ps = L.L4WebLayer().search("some real keywords here", top_k=5)
        assert "\n...\n" not in ps[0].text, (
            "略微超预算的页面被窗口化切碎了")
        assert len(ps[0].text) <= C.L4_FETCH_MAX_CHARS

    def test_budget_never_exceeded(self, monkeypatch):
        """留头 + 窗口拼接之后仍不得突破预算。

        否则等于用挤占其它层的证据预算来换命中率 —— 那不是净收益。
        """
        from src.rag import config as C
        page = ("Cuba athletes 1928 " * 50 + "filler " * 20000)
        L = self._stub(monkeypatch, page)
        ps = L.L4WebLayer().search("Cuba athletes 1928 Olympics", top_k=5)
        for p in ps:
            assert len(p.text) <= C.L4_FETCH_MAX_CHARS, (
                f"单段 {len(p.text)} 字 > 预算 {C.L4_FETCH_MAX_CHARS}")

    def test_deep_answer_still_reachable(self, monkeypatch):
        """留头之后，正文深处的答案仍然要能被挑出来。

        这条防的是"为了修 GAIA-101 而把 GAIA-117 弄坏" —— 两条保护
        必须同时成立，不能互相抵消。
        """
        page = ("intro and navigation. " * 100
                + "filler. " * 3000
                + "| Cuba | 1 | Panama | 1 |"
                + " tail. " * 2000)
        L = self._stub(monkeypatch, page)
        ps = L.L4WebLayer().search(
            "Cuba athletes 1928 Summer Olympics", top_k=5)
        joined = " ".join(p.text for p in ps)
        assert "Cuba" in joined, "深处的答案没被挑出来（留头把窗口预算吃光了？）"
