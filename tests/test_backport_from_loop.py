# -*- coding: utf-8 -*-
"""从 loop_agent 分支回植到 main 的两项修复的回归测试。

════════════════════════════════════════════════════════════════════════
这个文件为什么单独存在，而不是并入 tests/test_p0.py / test_p2.py
════════════════════════════════════════════════════════════════════════
它对应的是一次**定向回植**：loop_agent 分支上做了 30 个 commit，其中
绝大多数是为多跳 loop 服务的（agent_loop / knowledge / verifier），
对 main 这套单轮框架毫无意义。只有少数几个修的是**两套框架共有的**
检索链路缺陷 —— 那些 bug 在 main 上同样每天在发生，只是没人发现。

回植的判据是三条（缺一不可）：
  ① 缺陷位于**共享**的检索链路（searcher / rag），而非 loop 编排；
  ② 在**不带 loop 的单轮**臂上实测有改善；
  ③ 推理延迟不显著上升。

按这三条筛完，只有本文件覆盖的两项合格：

    1. Tavily query 超长截断      （src/search/searcher.py）
    2. 动态层调度 _prune_layers   （src/rag/router.py + config.py）

⚠️ 另外三项**故意没有回植**，理由记在这里以免以后有人重复评估：
   `browser.py 的 batch_timeout 修复` 与 `L4 正文取相关段/窗口保护`
   都依赖 `src/tools/browser.py`（504 行，main 上不存在），而它们修的是
   **深读（visit）拿到的正文**质量 —— main 的单轮框架根本没有深读这个
   动作，L4 只取搜索引擎返回的 snippet。也就是说那两项修的是一个
   main 上并不存在的能力，按判据①就不该算作"非 loop 框架自身的问题"。
   强行回植等于把 500 多行新代码和一整套抓取依赖引进来，风险远大于收益。

测试正文与 loop_agent 分支的 `tests/test_agentic.py` 保持一致
（分别摘自其 TestDynamicRoute 与 TestSearcherProviderLimits），
这样两个分支上同一份断言不会各自漂移。
"""
from __future__ import annotations


# ============================================================
#              动态层调度：按 query 形态做保守减法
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


# ============================================================
#         provider 参数上限：Tavily query 超长必须截断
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


