# agent.py
"""主控 Agent：统一通过 llm_client + models_config + prompts 调用各阶段 LLM。

链路：
    Step 0  Q&A 缓存命中 → 直接返回
    Step 1  工具路由 (天气 / GitHub / arXiv …)      ← stage="router"
    Step 2  Query 改写 + 分层 RAG 检索               ← stage="rewriter"
    Step 3  生成最终回答                             ← stage="summary"

任何阶段想换模型 / 换 provider / 改 prompt，都不需要动这个文件，分别去：
    - models_config.STAGES["<stage>"]
    - prompts.PROMPTS["<key>"]

════════════════════════════════════════════════════════════════════════
本文件承担的可靠性职责
════════════════════════════════════════════════════════════════════════
编排之外，`chat()` 还负责几件"不做就会静默出错"的事：

* **L1 写入准入**（`cache_policy.decide_cacheability`）
  `_archive_if_enabled()` 不会无条件写 L1。L1 命中发生在 Step 0，
  毫秒级直接短路返回、既不检索也不调 LLM —— 一条错误条目会被**静默**
  返回给用户。因此时效类 / 拒答类 / 过短一律拒收，其余按
  web兜底 / 易变槽位 / 常识 给 6h / 24h / 30d 分级 TTL。
  其中"部分拒答"（结尾才承认核心信息缺失）连 **L3 也不写** ——
  否则会形成「拒答 → 入库 → 下次召回到自己的拒答 → 置信度虚高
  → 不触发 L4 → 再次拒答」的自我强化失败循环。

* **工具失败降级**
  工具返回 `ok=False` 时**降级到检索通路**，而不是把 error 文本当资料
  塞给模型 —— 后者会让模型基于"工具报错"这段文字编造答案。

* **证据结构化定界**
  所有外部资料（工具结果 / web / RAG）都经 `evidence.build_evidence_block()`
  清洗 + `<doc>` 定界，抵御 prompt injection。检索到的网页是不可信输入。

* **多租户隔离**
  `chat(..., session_id=..., user_id=...)`：memory 按 session_id 分桶，
  L1/L3 按 namespace 隔离（user_id 优先，其次 session_id）。
  两者都不传时等价于单例 memory + 全局 namespace。

* **追问区剥离**（`followup.py`）
  summary 输出末尾带一段 `###FOLLOWUP###` 分隔的追问文本，必须剥离：
    - 非流式：`parse_followups()` 拿到 (正文, 追问)
    - 流式  ：`StreamFilter` 边过滤边收集（分隔符会被 LLM 的 chunk
              边界切碎，必须滞后输出才能可靠拦截）
  ⚠️ **剥离必须在写 memory / 归档之前** —— 否则追问区会被存进 L1/L3，
  下次缓存命中时直接返回给用户，问题被永久固化。

* **结构化返回**
  `chat(..., return_result=True)` 返回 `AnswerResult`（sources /
  citations / confidence / trace）。默认仍返回 `str`，既有调用方零改动。
"""
from src.configs import config

from src.core.llm_client import chat as llm_chat, stream_chat as llm_stream_chat
# LLM 预热：把本地 ollama 的模型加载成本移到启动期（见 warmup() 的说明）
from src.core.llm_client import warmup_all as llm_warmup_all
from src.core.memory import ConversationMemory
from src.configs.prompts import PROMPTS, build_summary_system
from src.cache.qa_cache import QACache
from src.pipeline.query_rewriter import query_rewrite_route
# 显式联网指令识别：给启发式 L4 判据一个用户可控的逃生舱
# （为何需要、为何用规则而非 LLM，见 pipeline/web_intent.py 顶部）
from src.pipeline.web_intent import wants_web_search, strip_web_directive
from src.search.searcher import web_search, format_results
from src.pipeline.tool_router import route_and_call, format_tool_result

# ---- L1 缓存准入策略（时效判定 / 分级 TTL / 低质答案识别）----
# hit_admissible：**读取侧**复核，让判据升级能回溯作用于存量条目
# （只挂写入侧时，收紧判据对已在 L1 里的脏条目零作用 —— 见其 docstring）
from src.cache.cache_policy import decide_cacheability, hit_admissible

# ---- 证据清洗与 <doc> 结构化定界（Prompt Injection 防护）----
from src.pipeline.evidence import build_evidence_block, build_user_message

# ---- 结构化答案契约（sources / citations / confidence）----
from src.core.answer_types import (
    AnswerResult, Source, StreamingAnswer, parse_citations,
)

# ---- 追问推荐（解析 + 流式分隔符抑制）----
# 为什么 import 这三个而不是整个模块：`parse_followups` 用于非流式，
# `StreamFilter` 用于流式（必须挡住被切碎的分隔符，否则内部实现细节
# 会直接暴露在 UI 上），`FOLLOWUP_MODE` 用于判断是否需要走这套逻辑。
from src.pipeline.followup import FOLLOWUP_MODE, StreamFilter, parse_followups
# 答案蕴含校验 + 证据冲突消解（默认关闭，见 config.ENABLE_VERIFIER）
from src.pipeline.verifier import build_caveat, verify as verify_answer

# ---- 分层记忆 RAG（rag/）----
# 走 LayeredRetriever：L1 QACache → L2 Wiki → L3 History → L5 KG (并行)
# → 离线不达标才补 L4 Web。相比原来的裸 web_search，可命中常识/历史，越用越强。
from src.rag import LayeredRetriever
# 阈值复用：`_should_loop` 判定"证据够不够"时直接用 web 兜底的同一条
# 阈值，避免又造一个新判据、两处阈值各自漂移。
from src.rag import config as rag_config

from typing import Iterator, Union, Callable, Optional


# 默认 session：不传 session_id 时所有请求共用这一个桶，
# 等价于"全局只有一份对话记忆"，正是 CLI 单用户场景想要的语义。
_DEFAULT_SESSION = "__default__"


def _stream_text(text: str, chunk_size: int = 2, delay: float = 0.018) -> Iterator[str]:
    """把一段已就绪的完整文本切成小片，模拟流式逐字吐出。

    用于 L1 缓存命中 / 确定性工具命中这类"答案已经拿到、无需再调 LLM"的短路
    路径：这些路径本没有 token 流，若直接 ``iter([text])`` 一次性返回整段，CLI/Web
    在流式模式下就会瞬间刷出全部内容，看起来"不是流式"。这里按 ``chunk_size``
    个字符切片逐个 yield，视觉上与真实 LLM 流式一致（打字机效果）。

    Args:
        text:       完整答案。
        chunk_size: 每次吐出的字符数（默认 2；中文按字符切，1~3 都自然）。
        delay:      每chunk之间的 sleep 秒数（默认 0.018s ≈ 55 字/秒的打字机节奏）。
                    ⚠️ 必须 > 0，否则所有切片会瞬间 yield 完、终端一次性刷出，
                    视觉上仍是"立即输出"。设 0 可用于单测（只验证切片数、不拖慢）。
    """
    if not text:
        return
    if delay > 0:
        import time as _t
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]
            _t.sleep(delay)
    else:
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]


class AgenticSearchAgent:
    def __init__(
        self,
        max_memory_turns: int = 8,            # 最多保留8轮记忆内容
        top_k: int = 5,                       # rag-search，每次最多保留5个检索结果
        enable_tools: bool = True,            # 默认开启工具筛选
        rewrite_type: int | None = None,      # 0: 规则，1：LLM，2：混合（LLM->规则）
        # ---- Q&A 缓存配置（None = 走 config.py 默认值） ----
        qa_cache: QACache | None = None,
        qa_cache_backend: str | None = None,   # memory | diskcache | redis
        qa_cache_dir: str | None = None,
        qa_redis_url: str | None = None,
        qa_cache_ttl: int | None = None,
        # ---- 分层 RAG 配置 ----
        enable_rag: bool = True,           # True: 走 LayeredRetriever; False: 退回裸 web_search
        rag_strategy: str | None = None,   # hybrid / offline_only / web_only
        # ---- L1 缓存准入策略 ----
        enable_cache_policy: bool = True,  # False 则退回"无条件写 L1"的旧行为（仅用于 A/B）
        # ---- 证据结构化封装 ----
        enable_evidence_guard: bool = True,  # False 则退回裸文本拼接（仅用于 A/B）
    ):
        # ⚠️ 模型选择由 models_config.STAGES["summary"] 决定
        # 调用方需要换模型/provider 直接改 models_config.py 即可
        self.top_k = top_k
        self.enable_tools = enable_tools
        self.rewrite_type = (
            rewrite_type if rewrite_type is not None else config.QUERY_REWRITE_TYPE
        )
        self.max_memory_turns = max_memory_turns
        self.enable_cache_policy = enable_cache_policy
        self.enable_evidence_guard = enable_evidence_guard

        # ══════════════════════════════════════════════════════════════════
        # 按 session 隔离的会话记忆
        # ══════════════════════════════════════════════════════════════════
        # 为什么不能用单个实例级 `self.memory`
        #   `main_web.py` 全进程只创建一个 agent 供所有浏览器会话共享：
        #       if agent is None: agent = AgenticSearchAgent()
        #   若记忆是实例级的单份，A 用户的对话历史就会进入 B 用户的
        #   rewriter 上下文和 summary messages —— 多用户直接串味，
        #   且属于隐私泄漏。
        #
        # 做法
        #   `_memories: dict[session_id, ConversationMemory]` 按需创建。
        #   不传 session_id → 落到 `_DEFAULT_SESSION` 桶，等价于全局单份记忆，
        #   CLI 单用户场景无感。
        #
        #   ⚠️ 内存增长：长期运行的 Web 服务会累积 session。
        #   当前用 `max_sessions` 做 FIFO 淘汰（够用且零依赖）；
        #   生产环境建议换成带 TTL 的 LRU 或外部存储（Redis）。
        self._memories: dict[str, ConversationMemory] = {}
        self.max_sessions: int = 512

        # 兼容属性：保留 `agent.memory` 让既有代码（如 reset()、测试）继续可用，
        # 它指向默认 session 的 memory。
        self.memory = self._get_memory(_DEFAULT_SESSION)

        # Q&A 缓存：支持外部注入或按参数自建
        # fuzzy_threshold 不再硬编码 0.8——传 None 让 QACache 采用
        # cache_policy.FUZZY_THRESHOLD（0.90），并默认开启槽位门禁。
        #
        # ⚠️ 必须用 `is not None` 而**不能**用 `qa_cache or QACache(...)`：
        # QACache 定义了 `__len__`，于是一个**空**缓存的布尔值是 False，
        # `or` 会把它悄悄丢掉、转而新建一个读磁盘的实例。
        # 后果非常隐蔽：注入空 cache 的调用方（单测 / 隔离环境）以为自己
        # 拿到了干净的内存缓存，实际 agent 用的是 data/qa_cache 里那 72 条
        # 存量条目 —— 测试会莫名命中生产数据，且不报任何错。
        self.qa_cache: QACache = qa_cache if qa_cache is not None else QACache(
            backend=qa_cache_backend,   # 如果启用多级缓存，可使用: layers=["diskcache", "redis"]
            cache_dir=qa_cache_dir,
            redis_url=qa_redis_url,
            ttl=qa_cache_ttl,
            enable_fuzzy=True,          # 先精准匹配，再模糊匹配
            fuzzy_threshold=None,       # None → 采用 cache_policy.FUZZY_THRESHOLD (0.90)
            enable_slot_gate=True,      # 槽位一致性门禁（核心防线）
        )

        # 分层 RAG：把 qa_cache 作为 L1 复用（enable_rag=False 可退回裸 web_search）
        self.retriever = None
        if enable_rag:
            self.retriever = LayeredRetriever(
                qa_cache=self.qa_cache,
                strategy=rag_strategy,
            )

        # ══════════════════════════════════════════════════════════════════
        # 地理位置预取：把 IP 定位的网络等待塞进"用户还没提问"的窗口
        # ══════════════════════════════════════════════════════════════════
        # `context_provider.get_location_context()` 走 ipinfo.io，实测冷调
        # 690~1580ms。它被 rewriter 与 summary 两个阶段消费（补全本地语境、
        # 注入环境信息），若留到首条查询才触发，用户就要实打实等这一秒多。
        #
        # ⚠️ 为什么放在 `__init__` 而不只放在 `warmup()`：
        #     实测 `scripts/search.py`（一次性 CLI 入口）**根本不调 warmup()**，
        #     只放 warmup 的话这条路径完全享受不到预取。而 `__init__` 是
        #     所有入口的**唯一必经之地**，放这里才真正全覆盖。
        #     实测 __init__ 自身还要 1.0s（建 QACache / LayeredRetriever），
        #     import agent 更是 19.7s —— 预取有充足的并发窗口。
        #
        # 为什么用后台线程而非"按 query 判断是否需要地理信息"再懒加载：
        #     判定不可靠。实测关键词法在 24 条用例上只有 71% 准确率，且
        #     漏判是**静默**的 —— 「推荐一家火锅店」「房价现在多少」
        #     「今天适合晒被子吗」都不含任何地理线索词，却都强依赖用户城市。
        #     预取则完全不需要这个判定，没有漏判风险。
        #
        # daemon=True：主进程退出时不因它挂住。
        # 失败也无妨：get_location_context 内部已 try/except 降级为"未知"，
        # 且**不缓存失败结果**，下次使用时会自然重试。
        self._prefetch_location()

    @staticmethod
    def _prefetch_location() -> None:
        """后台预取地理位置（幂等、非阻塞、失败静默）。

        单独抽成方法便于：
          ① `warmup()` 复用（虽然 `__init__` 已经跑过，重复调用只会命中缓存）；
          ② 测试可以直接 monkeypatch 掉。
        """
        try:
            import threading as _th
            from src.pipeline.context_provider import get_location_context as _geo
            _th.Thread(target=_geo, daemon=True, name="geo-prefetch").start()
        except Exception as e:
            # 预取纯属优化，任何失败都不该影响 Agent 构造
            print(f"[agent] 地理位置预取启动失败（将在首次使用时同步获取）: {e}")

    # --------------------------------------------------------------------- #
    # session / namespace 管理
    # --------------------------------------------------------------------- #
    def _get_memory(self, session_id: str) -> ConversationMemory:
        """取（或创建）某个 session 的会话记忆。

        FIFO 淘汰：超过 `max_sessions` 时丢弃最早创建的 session。
        Python 3.7+ 的 dict 保序，所以 `next(iter(...))` 就是最老的 key。
        选 FIFO 而非 LRU 是因为实现零依赖且对聊天场景足够
        （真正活跃的 session 通常远少于 512）。
        """
        mem = self._memories.get(session_id)
        if mem is None:
            if len(self._memories) >= self.max_sessions:
                oldest = next(iter(self._memories))
                self._memories.pop(oldest, None)
            mem = ConversationMemory(max_turns=self.max_memory_turns)
            self._memories[session_id] = mem
        return mem

    @staticmethod
    def _resolve_namespace(
        user_id: Optional[str], session_id: Optional[str],
    ) -> Optional[str]:
        """决定 L1/L3 的隔离命名空间。

        优先级与语义：
          1. `user_id` 存在 → `"u:<user_id>"`
             用户级隔离：跨 session 复用同一份缓存/历史（登录用户的最佳选择，
             既隔离他人，又保留"越用越强"的个人积累）。
          2. 否则 `session_id` 存在且非默认 → `"s:<session_id>"`
             会话级隔离：匿名访客场景，会话结束即自然失效。
          3. 都没有 → `None`
             全局共享的公共池（CLI 单用户 / 单测场景）。

        为什么加 `u:` / `s:` 前缀：避免 user_id="42" 与 session_id="42"
        撞到同一个 namespace。
        """
        if user_id:
            return f"u:{user_id}"
        if session_id and session_id != _DEFAULT_SESSION:
            return f"s:{session_id}"
        return None

    def _l1_get(self, query: str, namespace: Optional[str]) -> Optional[str]:
        """读取 L1，命中不到租户条目时**回退查一次全局公共池**。

        ════════════════════════════════════════════════════════════════
        为什么需要这个回退（一个真实发生过的、隐蔽的可用性 bug）
        ════════════════════════════════════════════════════════════════
        写入侧按 namespace 隔离是对的（L1 存的是用户私有问答，A 用户的
        答案不能被 B 用户命中）。但**读取侧只查租户**会导致一个严重后果：

        Web 端为每个浏览器会话生成随机 UUID 并兼作 user_id，于是
        namespace 恒为 `u:<随机值>`，每次刷新页面都换一个。实测
        `data/qa_cache` 里 62 条中有 37 条是仓库自带的**全局预热问答**
        （无 namespace），它们在 Web 端**永远命不中**；剩下 25 条散落在
        几个早已失效的历史 session 下，属于永不再被访问的死条目。

        后果：① "开箱即有 L1 命中" 的预热数据完全失效；
              ② 每个新会话都从零积累，"越用越强" 退化成 "每次重来"；
              ③ diskcache 里持续堆积死条目。

        ════════════════════════════════════════════════════════════════
        修法：两级查找（私有优先、公共兜底）
        ════════════════════════════════════════════════════════════════
            ① 先查租户 namespace —— 命中即返回（保证私有答案优先）
            ② 未命中再查全局池（namespace=None）—— 那里只放
               「与用户身份无关」的公共知识（仓库预热问答、常识问答）

        为什么这样不破坏隐私：写入路径**始终**只写租户 namespace
        （见 `_archive_if_enabled`），全局池只会被仓库预置数据或显式
        不传 user_id 的调用方（CLI / 单测）填充。也就是说，**用户产生的
        答案永远不会进入全局池**，因此第 ② 步读到的一定不是他人隐私。

        namespace 为 None 时（CLI / 单测）第 ① 步就是全局查询，
        直接返回、不做重复查找。
        """
        hit = self.qa_cache.get(query, namespace=namespace)
        if hit is None and namespace is not None:
            # 回退：全局公共池（只含与身份无关的公共知识）
            hit = self.qa_cache.get(query, namespace=None)
        if hit is None:
            return None
        # ⚠️ 命中后还要复核一次准入（见 `_l1_admissible`）
        if not self._l1_admissible(query, hit):
            return None
        return hit

    def _l1_admissible(self, query: str, answer: str) -> bool:
        """对**已命中**的 L1 条目再跑一次准入判据（读取侧复核）。

        ════════════════════════════════════════════════════════════════
        为什么写入侧的门禁不够 —— 「判据升级不回溯」
        ════════════════════════════════════════════════════════════════
        `decide_cacheability()` 一直只挂在**写入**路径上
        （`_archive_if_enabled`）。这意味着它的语义是
        「今后不准再写这种条目」，而**不是**「这种条目不准被返回」。
        两者的差距就是**已经躺在 L1 里的存量脏数据**。

        实测（枚举 `QACache._mem` 共 72 条）：按**当前**判据本应被拒、
        却仍能被毫秒命中的有 7 条，其中包括用户真实遇到的那条：

            [reject_partial_refusal] 美国可饮酒的年龄是多少法国和日本呢
            [reject_partial_refusal] 法国最低饮酒年龄
            [reject_partial_refusal] 韩国的首都是哪第二大城市是哪一个
            [reject_too_short]       你好
            …

        用户的困惑正来自这里：他刚刚才让系统联网查到「法国 18 岁」这个
        正确事实并沉淀进 L3，下一轮再问「美国…法国和日本呢」时却仍旧
        毫秒返回旧的推断式拒答 —— 因为 **L1 短路发生在任何检索之前**，
        新入库的 L3 知识根本没有机会参与。判据虽已收紧，对存量条目零作用。

        ════════════════════════════════════════════════════════════════
        修法：把同一套判据也挂到读取侧
        ════════════════════════════════════════════════════════════════
        命中后用 `decide_cacheability()` 复核；判为不可缓存则**当作 miss**
        继续走完整链路。于是判据的每一次收紧都会**立即**对存量条目生效，
        不需要手工清库、也不需要等 TTL 自然过期（stable 档是 30 天）。

        为什么不在这里顺手删掉该条目：命中可能来自 **fuzzy**（key 是另一
        个近似问句），按 `query` 去删会删错对象或空删。抑制已经足以让它
        不再影响答案；真正的物理清理交给 `scripts/purge_l1_stale.py`。

        代价：每次 L1 命中多一次纯字符串扫描。实测判据全程无 I/O、无模型
        调用，量级在微秒 —— 相对它挡住的「毫秒级返回一个错答案」可以忽略。

        `enable_cache_policy=False`（A/B 对照组）时直接放行，保持旧行为。

        ⚠️ 判据本体在 `cache_policy.hit_admissible()`，这里只做"是否启用 +
        日志"。原因见那个函数的注释：L1 有多个读取入口（agent 短路 /
        retriever 第一层 / RRF 融合的一路），判据必须是**同一份**实现，
        否则前门拦住、后门放进来。
        """
        if not self.enable_cache_policy:
            return True
        try:
            rejected = hit_admissible(query, answer)
        except Exception as e:
            # 判据本身出错不该让缓存整体失效（那会让每次查询都退化成全链路）
            print(f"[agent] L1 读取侧复核异常，放行本次命中: {e}")
            return True
        if rejected is None:
            return True
        print(
            f"[agent] L1 命中被读取侧复核拒绝 (tier={rejected.tier}): "
            f"{rejected.reason} → 当作未命中，继续走完整检索"
        )
        return False

    # --------------------------------------------------------------------- #
    # 公开方法
    # --------------------------------------------------------------------- #
    def chat(
        self,
        user_input: str,
        verbose: bool = True,
        is_stream: bool = False,
        save_on_interrupt: bool = True,
        on_event: Optional[Callable[[dict], None]] = None,
        # ---- 多租户隔离 ----
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        # ---- 结构化返回 ----
        return_result: bool = False,
    ) -> Union[str, Iterator[str], AnswerResult, "StreamingAnswer"]:
        """完整一轮：Q&A 缓存 → 工具路由 → (改写 → 检索) → 回答 → 记忆。

        参数：
            is_stream = False        → 返回完整字符串（默认）
            is_stream = True         → 返回生成器
            save_on_interrupt = True → 流式中途被打断时，已收到的部分仍入记忆（默认）
            save_on_interrupt = False→ 仅在流式完整结束时写记忆；中途打断/报错不入库

            session_id : 会话标识。不同 session 的对话记忆互相隔离。
                               不传 → 落到默认桶（全局共享一份记忆）。
            user_id :    用户标识。用于 L1/L3 的 namespace 隔离，
                               优先级高于 session_id（跨 session 复用个人积累）。

            return_result :
                False（默认）→ 返回 str / Iterator[str]，即最简单的调用形式
                True         → 非流式时返回 `AnswerResult`（含 sources /
                               citations / confidence / trace）；
                               流式时返回 `StreamingAnswer` —— 它在迭代上
                               等价于生成器（`for piece in it`），但**迭代结束后**
                               `.result` 会被填成完整的 AnswerResult，
                               供前端渲染来源面板。
                               （不能直接给生成器挂属性：CPython 的 generator
                                没有 __dict__，详见 answer_types.StreamingAnswer）

        说明：
            "打断" 的判定：成功走完 for-loop 后会设 completed=True；
            若 finally 运行时 completed 仍为 False，表示 generator 被提前关闭
            （调用方 break / gen.close() / 被 GC 回收 / LLM 内部报错）。
            非流式路径调用 LLM 报错会直接 raise，不会写记忆，
            save_on_interrupt 仅对流式路径生效。

            on_event: 可选回调，每个流水线步骤会发射一个事件 dict：
                {"type": "step", "stage": "cache|router|tool|rewrite|retrieve|answer|sources",
                 "title": str, "detail": str, "elapsed_ms": int}
                不传则不发射任何事件（CLI 无感）。Web 端可据此渲染可折叠步骤块。
                elapsed_ms 为「该步骤自身的耗时」（毫秒）。
                除正常步骤外，还有 stage="tool_failed" 与 stage="sources"。

                ⚠️ 耗时归属必须按「步骤自身」而非「距上一个事件」计算：
                若用「距上一个事件」的差值，而 `_emit("answer")` 又在
                **调用 LLM 之前**发射，就会造成系统性错位：
                    answer  事件 → 只统计到"拼 messages"的时间（~0ms）
                    sources 事件 → 把**整个 LLM 生成时间**算成了"来源归因"
                表现为「🔖 来源归因 6.1s / 💬 生成回答 0ms」—— 而来源归因
                本身只是一次正则解析，实测 1000 次仅 324ms（**单次 0.32ms**），
                根本不可能要 6 秒。
                因此 answer 事件在 LLM 返回后发射并携带真实生成耗时，
                sources 事件只计自己的解析耗时。
        """
        import time as _time
        _t_start = _time.perf_counter()
        _t_prev = [_t_start]               # 用 list 包裹以便闭包内可变更
        trace: list[dict] = []             # 把事件也收集到 AnswerResult.trace

        def _emit(stage: str, title: str, detail: str = "",
                  elapsed_ms: Optional[int] = None) -> None:
            """发射一个流水线步骤事件。

            elapsed_ms 语义：**该步骤自身的耗时**。
            默认取「距上一个事件」的墙钟差值，这在"事件紧跟在对应工作之后
            发射"时是准确的。个别步骤（如流式回答，见下方 TTFT 说明）需要
            显式传入自己测出来的值，此时仍会同步推进 `_t_prev` 基线，
            保证后续步骤的差值不会被重复计算。
            """
            now = _time.perf_counter()
            auto_ms = int((now - _t_prev[0]) * 1000)
            _t_prev[0] = now
            ev = {"type": "step", "stage": stage, "title": title,
                  "detail": detail,
                  "elapsed_ms": auto_ms if elapsed_ms is None else int(elapsed_ms)}
            trace.append(ev)               # 无条件收集，便于结构化返回
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:
                    pass

        def _total_ms() -> int:
            return int((_time.perf_counter() - _t_start) * 1000)

        # ---- 解析 session / namespace ----
        sid = session_id or _DEFAULT_SESSION
        memory = self._get_memory(sid)
        namespace = self._resolve_namespace(user_id, session_id)

        # ══════════════════════════════════════════════════════════════════
        # 显式联网指令识别（必须在 L1 短路**之前**）
        # ══════════════════════════════════════════════════════════════════
        # 用户说"请联网搜一下"时，其诉求是"拿到新的、来自网络的资料"。
        # 若这时还先查 L1，就可能直接把**上一次拒答的缓存结果**毫秒返回
        # —— 用户明确要求重新搜，却拿到一字不改的旧答案，是比不联网
        # 更难理解的行为。所以这里将 L1 一并旁路。
        #
        # ⚠️ 用**原始输入**判定，不能用改写后的 query：改写器会重写措辞、
        # 把"请触发网页搜索"这类指令性表达丢掉（实测用户 case 里改写
        # 结果就只剩"法国 最低饮酒年龄 法定年龄"，指令词已经消失）。
        # 让手段反过来改变意图判定就是抽象泄漏，同理于 route_query。
        force_web = wants_web_search(user_input)
        # 检索用的 query：剥掉"请你触发网页搜索…的资料搜索"这些指令性废词，
        # 否则它们会参与向量编码、把语义中心从"法国饮酒年龄"稀释掉。
        search_input = strip_web_directive(user_input) if force_web else user_input
        if force_web and verbose:
            print(f"[0/3] 检测到显式联网指令 → 强制激活 L4；"
                  f"检索用 query = {search_input!r}")
        if force_web:
            _emit("web_intent", "显式联网指令",
                  f"已强制激活 L4 web 并旁路 L1 缓存；检索内容：{search_input}")

        # ══════════════════════════════════════════════════════════════════
        # 0) L1 QACache 短路
        # ══════════════════════════════════════════════════════════════════
        # 说明：L1 精准/模糊命中很轻量，先单独走 qa_cache.get 短路，
        # 避免工具路由能命中时白算一次向量。真正的 L2/L3/L5 检索留到 Step 2。
        #
        # 加固：
        #   - 传入 namespace → 精确命中与 fuzzy 命中都严格按租户过滤；
        #   - QACache 内部对 fuzzy 候选额外做「0.90 阈值 + 槽位一致性门禁」，
        #     所以这里能命中的都是真正等价的问题（不会再出现
        #     "问 CFO 返回 CEO 答案" 这类毫秒级错误答案）。
        cached = None if force_web else self._l1_get(user_input, namespace)
        if cached is not None:
            if verbose:
                print("[0/3] Q&A 缓存命中 ✓ → 直接返回预设答案")
            _emit("cache", "L1 Q&A 缓存命中", "直接返回预设答案（毫秒级）")
            memory.add_user(user_input)
            memory.add_assistant(cached)
            if is_stream:
                # 缓存答案已就绪，切片逐字吐出，保持与真实流式一致的打字机观感
                gen = _stream_text(cached)
                if return_result:
                    # 短路路径的答案立即可得，直接给出完整 AnswerResult
                    return StreamingAnswer(gen, AnswerResult(
                        text=cached, cache_hit=True, confidence=1.0,
                        layer_hits={"L1_qa": 1}, trace=trace,
                        elapsed_ms=_total_ms(),
                    ))
                return gen
            if return_result:
                return AnswerResult(
                    text=cached, cache_hit=True, confidence=1.0,
                    layer_hits={"L1_qa": 1}, trace=trace, elapsed_ms=_total_ms(),
                )
            return cached

        # 本轮上下文累积变量
        evidence_block = ""                # <doc> 结构化证据块
        sources: list[Source] = []         # 来源列表
        rag_result = None                  # 记录本轮 RAG 结果，供成功后 archive
        confidence = 0.0                   # 整体证据置信度
        low_evidence = False               # abstention 信号
        rewritten = ""
        used_tool_name: Optional[str] = None
        tool_failed = False                # 工具失败并降级

        # ══════════════════════════════════════════════════════════════════
        # 1) 工具路由（stage="router"）
        # ══════════════════════════════════════════════════════════════════
        tool_decision = None
        if self.enable_tools:
            tool_decision = route_and_call(user_input)
            if verbose:
                print(f"[1/3] 工具路由 → {tool_decision['tool']}, args: {tool_decision['args']}")
            _emit("router", "工具路由",
                  f"tool={tool_decision['tool']}, args={tool_decision['args']}")

        # ══════════════════════════════════════════════════════════════════
        # 工具成功/失败的判定与降级
        # ══════════════════════════════════════════════════════════════════
        # 为什么不能用 `result is not None` 判成功
        #     `call_tool()` 失败时返回 `{"error": "..."}`，它**不是 None**。
        #   若据此判定 used_tool=True → **跳过全部检索** → 把错误信息当
        #   "外部资料"喂给 LLM。天气 API 挂了，用户看到的会是"抱歉信息不足"，
        #   而不是自动降级去搜索。
        #
        # 做法
        #   `route_and_call()` 返回显式的 `ok` 字段（见 tool_router.py）。
        #   只信 `ok`：
        #     ok=True  → 用工具结果，跳过检索（快路径）
        #     ok=False → 降级到通用检索通路，并发 tool_failed 事件供观测
        used_tool = bool(
            tool_decision is not None
            and tool_decision.get("tool") not in (None, "NO_TOOL")
            and tool_decision.get("ok")
        )

        # 工具被路由到了但执行失败 → 记录并降级
        if (
            tool_decision is not None
            and tool_decision.get("tool") not in (None, "NO_TOOL")
            and not tool_decision.get("ok")
        ):
            tool_failed = True
            err = tool_decision.get("error") or "unknown error"
            kind = tool_decision.get("error_kind") or "unknown"
            if verbose:
                print(f"[1/3] 工具 {tool_decision['tool']} 失败({kind}) → 降级到通用检索")
            _emit("tool_failed", "工具调用失败 → 降级检索",
                  f"{tool_decision['tool']} ({kind}): {err}")

        if used_tool and tool_decision is not None:
            used_tool_name = tool_decision["tool"]

            # 确定性工具直接短路返回（时间类问题答案唯一，无需再过 LLM）
            if (
                tool_decision["tool"] == "get_current_time"
                and isinstance(tool_decision.get("result"), dict)
                and tool_decision["result"].get("answer")
            ):
                answer = tool_decision["result"]["answer"]
                if verbose:
                    print("[2/3] 当前时间工具命中 ✓ → 直接返回工具答案")
                _emit("tool", "命中确定性工具", "get_current_time → 直接返回工具答案")
                memory.add_user(user_input)
                memory.add_assistant(answer)
                if is_stream:
                    gen = _stream_text(answer)
                    if return_result:
                        return StreamingAnswer(gen, AnswerResult(
                            text=answer, used_tool=used_tool_name,
                            confidence=1.0, trace=trace,
                            elapsed_ms=_total_ms(),
                        ))
                    return gen
                if return_result:
                    return AnswerResult(
                        text=answer, used_tool=used_tool_name, confidence=1.0,
                        trace=trace, elapsed_ms=_total_ms(),
                    )
                return answer

            # 其余工具：结果作为资料交给 LLM 组织语言
            tool_text = format_tool_result(tool_decision)
            if tool_text:
                # 工具结果同样走 <doc> 封装。
                # 虽然工具返回来自可信 API（不像网页那样可被投毒），
                # 但统一封装有三个好处：
                #   ① prompt 结构一致，模型不需要适应两种资料格式；
                #   ② 工具结果也能被 [n] 引用，来源面板会显示"工具调用"；
                #   ③ 万一某个工具代理了第三方内容（如 arXiv 摘要、
                #      GitHub README），清洗逻辑依然覆盖到它。
                evidence_block, src_dicts = self._wrap_tool_evidence(
                    tool_decision["tool"], tool_text
                )
                sources = [Source.from_dict(d) for d in src_dicts]
                confidence = 0.95   # 工具是确定性数据源，给高置信度
            if verbose:
                print("[2/3] 已使用专用工具，跳过通用检索")
            _emit("tool", "使用专用工具",
                  f"{tool_decision['tool']} → 已获取结果，跳过通用检索")
        else:
            # ══════════════════════════════════════════════════════════════
            # 2) 通用检索通路：rewriter → RAG 分层检索（含 L4 web 兜底）
            # ══════════════════════════════════════════════════════════════
            history_snippet = memory.summarize_recent(n=3)
            # 用 search_input（已剥掉联网指令）而非原句去改写：
            # 否则"请你触发网页搜索"会被改写器当成提问内容的一部分。
            rewritten = query_rewrite_route(
                search_input,
                history=history_snippet,
                rewrite_type=self.rewrite_type,
            )
            if verbose:
                print(f"[2/3] query 改写 (mode={self.rewrite_type}) → {rewritten}")
            _emit("rewrite", "Query 改写",
                  f"mode={self.rewrite_type} → {rewritten}")

            if rewritten and rewritten.upper() != config.NO_SEARCH_SENTINEL:
                if self.retriever is not None:
                    # ---- 走分层 RAG：L2 wiki + L3 history + L5 KG，必要时补 L4 web ----
                    # namespace 透传 → L1 精确/模糊命中与 L3 检索都按租户隔离
                    #
                    # ⚡ 性能：`route_query=user_input` 传**原始** query 做层激活决策。
                    # 原因（实测定位到的首要瓶颈）：rewriter 会给
                    #   "美国一共多少位副总统 历史上"
                    # 改写成
                    #   "美国历史上共有多少位副总统 2026年"   ← 凭空多了年份
                    # 而 `is_time_sensitive()` 把「当前年份」当强时效信号，
                    # 于是 L4_web 被**强制激活** → DDG 未命中缓存时要 16~38s
                    # → 整个检索被拖到 21s。而离线三层实测只要 ~0.5s、
                    # 聚合置信度 0.99（完全够用，本不需要联网）。
                    #
                    # 时效性是"用户意图"的属性，不该由改写结果决定 ——
                    # 详见 `LayeredRetriever.retrieve()` 里 route_query 的完整说明。
                    rag_result = self.retriever.retrieve(
                        rewritten, namespace=namespace,
                        route_query=search_input,
                        force_web=force_web,
                    )
                    confidence = rag_result.confidence
                    # ════════════════════════════════════════════════════
                    # 这行曾经被误注释掉，導致 abstention 信号完全失效
                    # ════════════════════════════════════════════════════
                    # 原先写成：
                    #   confidence = rag_result.confidence   # low_evidence = rag_result.low_evidence
                    # —— 赋值被并到行尾注释里了，于是 `low_evidence` 永远保持
                    # 初始值 False。后果是一条**完整断掉**的信号链：
                    #   ① `build_user_message(low_evidence=False)` 不再附
                    #      <retrieval_note> → summary 拿不到"资料可能不足"的提示；
                    #   ② `AnswerResult.low_evidence` 永远是 False → 前端与下游
                    #      无法区分"证据充分"与"证据不足"；
                    #   ③ `_emit("retrieve")` 的 detail 里那句 "⚠️ 证据不足"
                    #      永远不会出现 → 连可观测性也一并丢了。
                    #
                    # 为何难以发现：这是一个**静默降级** —— 没有报错、没有
                    # 日志，只是拒答引导失效；而它又恰好发生在"置信度很高但
                    # 资料其实不含答案"的场景，表现为置信度 0.98 却回答
                    # "资料不全"（模型自己看出来的）—— 看起来像是置信度算错，
                    # 实际是拒答信号根本没传下去。
                    low_evidence = rag_result.low_evidence

                    # ════════════════════════════════════════════════════
                    # 多跳 Agent Loop（P0：把单向流水线改成闭环）
                    # ════════════════════════════════════════════════════
                    # 触发条件很关键：**只在证据确实不足时才进 loop**。
                    # 无条件跑 loop 会给所有 query（包括离线三层
                    # 0.5s / conf=0.99 就答完的）都加上数秒延迟和
                    # 5~6 次 LLM 调用，是纯粹的劣化。
                    #
                    # 这里复用已有的 `low_evidence`（实词覆盖率不达标）
                    # 与 `should_abstain`（校准置信度过低）两个信号，
                    # 而不是新造判据 —— 它们本来就是"这轮检索不够用"的
                    # 最佳可得估计，只是改造前发现不够用之后**无事可做**，
                    # 只能拒答。现在有了 loop，它们终于有了下一步动作。
                    loop_state = None
                    if self._should_loop(rag_result):
                        loop_state, loop_stats = self._run_loop(
                            search_input, rag_result, namespace, _emit,
                            verbose=verbose,
                        )
                        if loop_state is not None:
                            # loop 的产出是**双轨**的（见 knowledge.py）：
                            #   trajectory    → 蒸馏后的事实，省 token
                            #   kept_passages → 原文，保 url 供 [n] 引用
                            # 两者都要，缺 trajectory 会退化成"只是多搜了
                            # 几次"（本仓库评测里准确率零提升的那个 arm），
                            # 缺 kept_passages 则引用与来源面板会空掉。
                            rag_result.passages = loop_state.kept_passages
                            # 重新评估证据充分性：loop 填上了槽位就不该
                            # 再给模型发"资料不足"的信号，否则会触发
                            # 部分拒答（明明已经找到了）。
                            #
                            # ⚠️ 判据用 `sufficient` 而非 `complete`：后者
                            # 要求**每个**槽位都 grounded，BCZ 150 题实测
                            # 只有 6% 能达成 —— 也就是说这条解除逻辑几乎
                            # 从不生效，agentloop 有 ~94% 的题仍带着
                            # <retrieval_note> 去作答，弃答率被推到 75.3%
                            # （三臂最高），而它实际作答时的准确率是 56.8%
                            # （三臂最高）。收敛判据的过严直接放大了弃答问题，
                            # 两者是同一个根因的两个出口。
                            if loop_state.sufficient:
                                low_evidence = False

                    # ---- 证据封装 + 来源抽取 ----
                    if self.enable_evidence_guard:
                        evidence_block, src_dicts = build_evidence_block(
                            rag_result.passages
                        )
                        sources = [Source.from_dict(d) for d in src_dicts]
                    else:
                        # A/B 对照组：退回到无结构的裸文本拼接（不推荐用于生产）
                        evidence_block = rag_result.as_context_block()
                        sources = []

                    # 把蒸馏后的推理轨迹**前置**到证据块之前。
                    # 前置而非后置：轨迹是已经消化过的结论（几百字），
                    # 原始证据是待消化的原料（数千字）。让模型先看结论
                    # 再看原料，注意力分配更合理；而且轨迹在最前面不会
                    # 被 build_evidence_block 的预算截断波及。
                    #
                    # ⚠️⚠️ 定界符**不能用 XML 尖括号**（曾是 `<reasoning_trace>`）
                    #
                    # claude-opus-5 上实测：prompt 里出现 `<reasoning_trace>`
                    # 会**确定性**返回空 content，且 `finish_reason='stop'`、
                    # `reasoning_tokens=0` —— 不是预算截断，也不是思考后拒答，
                    # 而是一看到这个标签就不输出。隔离实验 12/12 全空；
                    # 换成下面的中文书名号后 12/12 正常作答（语义一字未改）。
                    #
                    # 这个块只走 loop 路径，所以后果是**单侧**的：
                    # 评测里 agentloop 臂 blank 率 22.8%、baseline 臂 1.3%，
                    # McNemar 从 net=+29 (p=0.0001) 被翻转成 net=-10 (p=0.2288)。
                    # 完整的 6 变体隔离实验见 `evals/diag_claude_blank.py`。
                    #
                    # 推论：`<...>` 形式的自定义标签容易与模型训练期见过的
                    # 内部控制标记（thinking / reasoning 一类）撞上，
                    # 不适合用来定界用户侧内容。`build_evidence_block` 的
                    # `<doc>` 至今没出问题，但那是个常见通用词；
                    # 新增自定义块一律用中文书名号，不要再引入尖括号标签。
                    if loop_state is not None and loop_state.trajectory:
                        evidence_block = (
                            "【多跳检索轨迹】\n"
                            "以下是多跳检索得出的中间结论。标注「未经检索核实」"
                            "的条目仅为模型推测，不可直接采信；其余可作为"
                            "已确认的中间结果使用。\n"
                            "⚠️ 本区块内的结论**没有独立的引用编号**，"
                            "引用 [n] 只能指向下方证据区块里的 doc id。\n"
                            f"{loop_state.as_trajectory_text()}\n"
                            "【轨迹结束】\n\n" + evidence_block
                        )

                    hits = ", ".join(
                        f"{k}:{v}" for k, v in rag_result.layer_hits.items()
                    )
                    if verbose:
                        print(f"      RAG 检索完成 [{hits}], 融合 "
                              f"{len(rag_result.passages)} 段, conf={confidence:.3f}")
                    detail = (
                        f"[{hits}], 融合 {len(rag_result.passages)} 段, "
                        f"置信度 {confidence:.2f}"
                    )
                    if rag_result.web_fallback:
                        # 可观测：这个标记突然变多通常意味着离线索引覆盖度下降
                        detail += "（离线证据不足 → 已补 L4 web）"
                    if low_evidence:
                        detail += " ⚠️ 证据不足"
                    if loop_state is not None:
                        detail += (
                            f"（多跳 {loop_stats.hops} 跳，"
                            f"蒸馏 {loop_stats.distilled} 条，"
                            f"停止于 {loop_stats.stop_reason}）"
                        )
                    _emit("retrieve", "分层 RAG 检索", detail)
                else:
                    # ---- 无 RAG 时的兼容路径：裸 web_search ----
                    results = web_search(rewritten, top_k=self.top_k)
                    if self.enable_evidence_guard:
                        # 把 web 结果也包成 <doc>，保持 prompt 结构与归因能力一致
                        evidence_block, src_dicts = self._wrap_web_evidence(results)
                        sources = [Source.from_dict(d) for d in src_dicts]
                    else:
                        evidence_block = format_results(results)
                    # 裸 web 路径没有校准分，用一个保守的经验值：
                    # 有结果 → 0.6（约等于 web top-2 的校准概率）；无结果 → 0
                    confidence = 0.6 if results else 0.0
                    low_evidence = not results
                    if verbose:
                        print(f"      web_search 完成，共 {len(results)} 条结果")
                    _emit("retrieve", "Web 检索", f"共 {len(results)} 条结果")
            else:
                if verbose:
                    print("      无需检索（NO_SEARCH）")
                _emit("rewrite", "无需检索", "NO_SEARCH（闲聊/追问）")

        # ══════════════════════════════════════════════════════════════════
        # 3) 拼装 messages 发给 summary 阶段模型
        # ══════════════════════════════════════════════════════════════════
        # ⚠️ 必须用 build_summary_system() **现场渲染**，不能用静态的
        # PROMPTS["summary_system"] —— 后者不含任何时间信息，会导致模型
        # 把资料里的日期当成"今天"。实测故障：问「今日黄金价格」（8月5日），
        # 答「今日黄金价格（2026年4月16日）…以上为盘中实时数据」。
        # 详见 configs/prompts.py::build_summary_system 的说明。
        messages = [{"role": "system", "content": build_summary_system()}]
        messages.extend(memory.get_messages())
        if evidence_block:
            # 用 build_user_message 而不是裸 f-string 拼接。
            # 它会把证据包在 <evidence>、把提问包在 <question>，
            # 双向结构化 —— 即使证据里伪造了定界符（已被 sanitize 转义），
            # 模型看到的仍然是清晰的"数据区 / 指令区"边界。
            # low_evidence=True 时还会附一条 <retrieval_note>，
            # 引导模型明确说"资料不足"而不是硬编（抑制幻觉）。
            user_msg = build_user_message(
                user_input, evidence_block, low_evidence=low_evidence,
                # 告知模型"联网这个动作已经做完了"。不加这句时实测模型会
                # 先声明"我无法主动触发网页搜索"再作答 —— 它把用户的指令
                # 理解成"要求我自己去联网"，而它确实看不到检索是怎么发生的。
                web_forced=force_web,
            )
        else:
            user_msg = user_input
        messages.append({"role": "user", "content": user_msg})

        if verbose:
            print(f"[3/3] 调用 summary 模型生成回答 (is_stream={is_stream}) ...")

        # ══════════════════════════════════════════════════════════════════
        # 耗时归属修正：answer 事件必须在 LLM **返回之后**发射
        # ══════════════════════════════════════════════════════════════════
        # 为什么不能先发 answer 事件再调 LLM
        #   若先 `_emit("answer", ...)` 然后才去调 llm_chat()，
        #   而 elapsed_ms 又是「距上一个事件的差值」，就会得到：
        #     answer  事件 → 只量到"拼 messages"这几微秒        → 显示 0ms
        #     sources 事件 → 把 LLM 的整个生成时间算进去了        → 显示 6.1s
        #   终端于是出现自相矛盾的一幕：
        #       💬 生成回答 → 调用 summary 模型     ⏱️ 0ms
        #       🔖 来源归因 → 6 条来源…             ⏱️ 6.1s
        #   而"来源归因"实际只是一次正则解析：实测 parse_citations
        #   跑 1000 次共 324ms（**单次 0.32ms**），比显示值小了 4 个数量级。
        #   人会据此怀疑"归因慢"，但真正慢的是远端模型的生成 ——
        #   **观测口径的 bug 会把优化引向完全错误的方向**，这比慢本身更危险。
        #
        # 做法
        #   记录 LLM 调用前的时间戳，调用返回后用显式 elapsed_ms 发射 answer，
        #   sources 则只计它自己那 0.3ms。这样每个步骤的数字都对应自己的工作。
        #
        # 【流式的特殊处理】
        #   流式下"生成耗时"没有单一定义，业界（Perplexity / vLLM / TGI）
        #   统一用两个指标：
        #     TTFT (Time To First Token) —— 用户感知的响应速度
        #     TPOT (Time Per Output Token) —— 后续吐字速度
        #   所以流式路径在**首个 token 到达时**发射 answer 事件并标注 TTFT，
        #   这才是"用户等了多久才看到东西"的正确度量。
        _t_llm_start = _time.perf_counter()

        def _emit_answer_done(detail: str) -> None:
            """在 LLM 真正产出内容后发射 answer 事件，携带真实耗时。"""
            _emit("answer", "生成回答", detail,
                  elapsed_ms=int((_time.perf_counter() - _t_llm_start) * 1000))

        # ---- 构造本轮的结果骨架（文本稍后填充）----
        def _finalize(
            answer_text: str, followups: Optional[list[str]] = None,
        ) -> AnswerResult:
            """把答案 + 来源 + 引用 + 追问组装成 AnswerResult。

            这里做的关键一步是 `parse_citations()`：
            解析答案里所有 [n]，**校验编号是否真实存在**，
            并回写 `Source.cited` 标志。于是：
              - 前端能只展示"真正被引用"的来源（更干净）；
              - 系统能检测"引用幻觉"（编造不存在的编号）；
              - 能算出引用覆盖率，作为检索精度的在线指标。

            Args:
                answer_text: **已剥掉追问区**的答案正文。
                followups:   已解析出的追问列表。

                ⚠️ 为什么由调用方传入而不是在这里解析：
                流式路径的追问是 `StreamFilter` 在**边过滤边收集**的过程中
                拿到的（它持有完整原始文本，而 yield 给用户的是过滤后的），
                所以这里拿不到原始文本。让调用方传入可以让两条路径
                （流式 / 非流式）共用同一个组装函数，避免逻辑分叉。
            """
            # 显式计时：sources 事件只应包含**归因本身**的耗时。
            # 不能再依赖"距上一个事件"的隐式差值 —— 那样任何插在中间的
            # 工作（LLM 生成、L1 归档写盘…）都会被错算成"来源归因"，
            # 这正是用户看到 6.1s 的根源。
            _t_attr = _time.perf_counter()

            # ══════════════════════════════════════════════════════════
            # Verifier：蕴含校验 + 冲突消解（默认关闭，见 config）
            # ══════════════════════════════════════════════════════════
            # 补的是 `parse_citations` 管不到的部分：它只校验 `[n]` 的
            # 编号有效性，挡不住"编号有效但那段证据其实没说这句话"，
            # 也发现不了"L2 维基说 A、L4 网页说 B"的互斥。
            #
            # ⚠️ 流式路径的局限：答案已经逐 token 发给用户了，
            # 追加提示只能进 AnswerResult.text 与 trace，**不会**出现在
            # 用户已看到的流里。这是流式的固有代价（要么先校验完再开始
            # 输出——牺牲 TTFT，要么接受提示滞后）。这里选择保住 TTFT，
            # 因为 TTFT 是本项目专门做过埋点优化的核心指标。
            if config.ENABLE_VERIFIER and rag_result is not None:
                _t_vf = _time.perf_counter()
                vres = verify_answer(
                    user_input, answer_text, rag_result.passages,
                )
                _emit("verify", "答案核查", vres.summary(),
                      elapsed_ms=int((_time.perf_counter() - _t_vf) * 1000))
                caveat = build_caveat(vres)
                if caveat:
                    answer_text = answer_text + caveat

            cits, srcs = parse_citations(answer_text, sources)
            res = AnswerResult(
                text=answer_text,
                sources=srcs,
                citations=cits,
                confidence=round(float(confidence), 4),
                low_evidence=low_evidence,
                cache_hit=False,
                used_tool=used_tool_name,
                tool_failed=tool_failed,
                layer_hits=(
                    dict(rag_result.layer_hits) if rag_result is not None else {}
                ),
                rewritten=rewritten,
                trace=trace,
                elapsed_ms=_total_ms(),
                followups=list(followups or []),
            )
            # 发一个 sources 事件，让前端（Web/CLI）能渲染来源面板。
            # 放在 answer 之后，语义上是"回答完成后给出出处"。
            if srcs:
                cited_ids = [s.id for s in res.cited_sources]
                detail = (
                    f"{len(srcs)} 条来源，其中被引用 {len(cited_ids)} 条 "
                    f"{cited_ids}"
                )
                if res.invalid_citation_count:
                    detail += f"；⚠️ {res.invalid_citation_count} 处无效引用编号"
                if res.has_risky_source:
                    detail += "；⚠️ 含可疑指令来源（已中和）"
                _emit("sources", "来源归因", detail,
                      elapsed_ms=int((_time.perf_counter() - _t_attr) * 1000))
            # 追问推荐是"零额外调用"的副产品（写在 summary prompt 里），
            # 所以它没有独立耗时可言。发事件只为让前端知道有几条可展示。
            if res.followups:
                _emit("followup", "追问推荐",
                      f"生成 {len(res.followups)} 条相关问题", elapsed_ms=0)
            return res

        def _archive_traced(answer_text: str) -> None:
            """归档到 L1/L3，并把耗时单独记成一个事件。

            ⚠️ 为什么必须单独计时：`_archive_if_enabled()` 里的
            `qa_cache.add()` 会**同步**做一次 BGE-M3 编码（用于 fuzzy 命中
            的向量），实测冷启动时含模型加载可达 4 秒、常态约 60ms。
            若它夹在 LLM 调用与 sources 事件之间而不单独计时，这段时间就会
            被算进"来源归因"（测试曾报 sources=4133ms，而归因本身只要 0.3ms）。

            给它自己的 stage 后观测上一目了然：如果哪天 L1 写入变慢，
            能直接看到是归档慢，而不是去怀疑归因或检索。
            """
            _t_ar = _time.perf_counter()
            self._archive_if_enabled(
                user_input, answer_text, rag_result, namespace=namespace,
                # 显式联网的结果不得写 L1。原因见 _archive_if_enabled
                # 里 skip_l1 的说明：不阻止的话，“请联网搜一下 X”这句话
                # 本身就成了缓存 key，下次同样的指令会被毫秒命中旧结果。
                skip_l1=force_web,
            )
            _emit("archive", "归档到 L1/L3", "写入缓存与历史层（越用越强）",
                  elapsed_ms=int((_time.perf_counter() - _t_ar) * 1000))

        # --------- 流式 与 非流式 分路——写什么记忆是一样的 ---------
        if not is_stream:
            raw_answer = llm_chat("summary", messages)
            # LLM 已返回 → 此刻发射 answer 事件，elapsed_ms 就是真实生成耗时
            _emit_answer_done(f"summary 模型返回 {len(raw_answer)} 字")

            # ══════════════════════════════════════════════════════════════
            # 剥离追问区
            # ══════════════════════════════════════════════════════════════
            # 追问推荐是写在 summary system prompt 里的（零额外 LLM 调用），
            # 所以模型的原始输出末尾会带一段 `###FOLLOWUP###` + 问题列表。
            # 必须在这里剥掉，否则：
            #   ① 用户会在答案末尾看到分隔符和裸问题列表（实现细节泄漏）；
            #   ② 这段文本会被写进 memory，污染后续轮次的对话历史；
            #   ③ 它还会被 `_archive_traced` 存进 L1/L3 —— 缓存里的答案
            #      带着追问区，下次命中时直接返回给用户，问题被永久固化。
            # ③ 是最隐蔽也最严重的，所以剥离必须在写 memory **之前**。
            #
            # `parse_followups` 有严格的降级保证：分隔符没出现（模型没遵守 /
            # FOLLOWUP_MODE != "prompt"）就原样返回全文，绝不会吃掉正文。
            fr = parse_followups(raw_answer, user_input)
            answer = fr.body

            memory.add_user(user_input)
            memory.add_assistant(answer)
            # 先组装结果（含来源归因），再归档：
            # 归档是"为了下一次更快"的副作用，不该挡在本次结果之前。
            result = _finalize(answer, fr.followups)
            _archive_traced(answer)
            return result if return_result else answer

        # 流式：返回一个生成器。记忆在 generator 内部完成。
        # `_holder` 是生成器与外层 StreamingAnswer 之间的桥。
        # 生成器内部无法直接引用还没创建出来的 StreamingAnswer 实例，
        # 所以用一个 dict 做后期绑定（late binding）。
        _holder: dict = {}

        def _gen() -> Iterator[str]:
            buf: list[str] = []
            completed = False     # 标记是否"正常走完"
            first = True          # 用于在首个 token 到达时发 TTFT
            # ══════════════════════════════════════════════════════════════
            # 流式必须用 StreamFilter 把追问区挡在用户视野之外
            # ══════════════════════════════════════════════════════════════
            # 非流式可以拿到完整答案再剥离，但流式是边生成边 yield 的。
            # 若原样透传，用户会亲眼看到 `###FOLLOWUP###` 和裸问题列表。
            #
            # 更麻烦的是：LLM 的 chunk 边界是任意的，分隔符很可能被切成
            # `##` / `#FOLLO` / `WUP##` / `#` 几段，逐 chunk 做 `in` 判断
            # 必然漏检、碎片会漏给用户。`StreamFilter` 用"滞后输出
            # (hold-back) len(marker)-1 个字符"解决，代价是视觉上落后
            # 14 个字符（打字机效果下约 0.25s，完全无感）。
            #
            # `sf` 为 None 时（FOLLOWUP_MODE != "prompt"）走原样透传路径，
            # 逐 chunk 直出、零额外开销。
            sf = StreamFilter() if FOLLOWUP_MODE == "prompt" else None
            try:
                for piece in llm_stream_chat("summary", messages):
                    if first:
                        # TTFT：用户从"提交问题"到"看到第一个字"的等待时间。
                        # 这是流式场景下唯一有意义的"生成延迟"指标 ——
                        # 总生成时长受答案长度影响，不能反映响应速度。
                        first = False
                        _emit_answer_done("首个 token 已到达（TTFT）")
                    if sf is None:
                        buf.append(piece)
                        yield piece
                    else:
                        # 过滤器内部已收集完整原始文本，这里只 yield 可见部分。
                        # 返回空串是正常的（被滞后 / 已进入追问区），必须跳过 ——
                        # yield "" 在某些前端会被当作"流结束"的信号。
                        visible = sf.feed(piece)
                        if visible:
                            yield visible
                if sf is not None:
                    # 流正常结束：吐出滞后缓冲区里的残留。
                    # 若已遇到分隔符，flush() 返回 "" —— 残留属于追问区，不该展示。
                    tail = sf.flush()
                    if tail:
                        yield tail
                completed = True   # 正常迭代结束（未被报错 / close / GeneratorExit 打断）
            finally:
                # ⚠️ 这里必须区分"用户可见正文"与"模型原始输出"：
                #   * 写 memory / 归档 / AnswerResult.text → 用**正文**
                #   * 解析追问                            → 用**原始输出**
                # 混用会导致追问区被写进缓存与对话历史（见非流式路径的注释③）。
                if sf is None:
                    full_answer = "".join(buf)
                    followups: list[str] = []
                else:
                    # 被 Ctrl-C 打断时 raw() 里可能只有半截文本，
                    # parse_followups 对"没有分隔符"的输入原样返回，
                    # 所以这里天然安全：正文完整、追问为空。
                    fr = sf.result(user_input)
                    full_answer = fr.body
                    followups = fr.followups
                # 决策是否写记忆：
                #   - 正常走完       → 写
                #   - 未走完（被打断） → 看 save_on_interrupt
                should_save = bool(full_answer) and (completed or save_on_interrupt)
                if should_save:
                    memory.add_user(user_input)
                    memory.add_assistant(full_answer)
                elif verbose and full_answer and not completed:
                    print(
                        f"\n[stream] 中途打断（save_on_interrupt=False），"
                        f"本轮 {len(full_answer)} 字不入记忆"
                    )
                # 迭代结束（含被打断）后回填 AnswerResult，
                # 前端消费完 token 即可读 `stream.result` 渲染来源面板。
                # 注意放在 finally 里：即使被 Ctrl-C 打断，
                # 也能拿到"已生成部分"的引用解析结果，不会是空对象。
                #
                # ⚡ 顺序：先 _finalize（用户要的来源面板）再归档。
                # 归档要同步跑一次 BGE-M3 编码（常态 ~60ms，冷启动可达数秒），
                # 让它挡在来源面板前面纯属没必要。
                wrapper = _holder.get("wrapper")
                if wrapper is not None:
                    try:
                        wrapper.result = _finalize(full_answer, followups)
                    except Exception as e:
                        print(f"[agent] 组装 AnswerResult 失败: {e}")
                # 只有真正完整回答才归档到 L3/L1，避免入库半截答案污染
                if should_save and completed:
                    _archive_traced(full_answer)

        gen = _gen()
        if not return_result:
            return gen

        # 占位结果：sources / confidence 在生成前就已确定，先填上；
        # text / citations 等生成结束后由 _gen 的 finally 回填。
        placeholder = AnswerResult(
            text="", sources=sources, confidence=round(float(confidence), 4),
            low_evidence=low_evidence, used_tool=used_tool_name,
            tool_failed=tool_failed, rewritten=rewritten, trace=trace,
            layer_hits=(dict(rag_result.layer_hits) if rag_result is not None else {}),
        )
        wrapper = StreamingAnswer(gen, placeholder)
        _holder["wrapper"] = wrapper
        return wrapper

    # --------------------------------------------------------------------- #
    # 内部辅助
    # --------------------------------------------------------------------- #

    def _should_loop(self, rag_result) -> bool:
        """判断这一轮是否值得进多跳 loop。

        ⚠️ 这是整个改造里**最需要克制**的一个判断。

        无条件跑 loop 会给所有 query 都加上 5~6 次 LLM 调用和数秒延迟，
        包括那些离线三层 0.5s、置信度 0.99 就答完的 —— 对它们来说
        loop 是纯粹的劣化（延迟涨 10 倍，准确率不变）。

        所以只在**已有信号明确表示这轮检索不够用**时才进：
          ① `low_evidence`：实词覆盖率不达标 → 关键实体压根没搜到；
          ② 校准聚合置信度低于 web 兜底阈值 → 离线证据本来就弱；
          ③ **实词覆盖率偏低但置信度很高** —— 这一条最关键，见下。

        ════════════════════════════════════════════════════════════════
        为什么必须单独看 term_coverage（实测案例）
        ════════════════════════════════════════════════════════════════
        问「《三体》作者的母校所在城市的常住人口」时观测到：

            实词覆盖率 = 0.40（缺失 ['三体', '母校', '所在城市']）
            补了 L4 之后 conf = 0.971，low_evidence = False
            → loop 不触发 → 答案是"现有资料中没有…无法直接给出答案"

        置信度 0.971 说的是"召回的段落确实与 query 相关"，
        而覆盖率 0.40 说的是"query 里的关键实体在证据里找不到"。
        **这两件事是独立的**：搜到一堆讲刘慈欣的高相关网页，
        但没有一篇提到他的母校，两个指标就会同时成立。

        这正是本仓库注释里记录过的「法国最低饮酒年龄」同型问题
        （置信度 0.98、覆盖率达标，但条目只讲欧洲通例没点名法国）。
        当时无解只能拒答，现在有 loop 了 —— 覆盖率低就是"该去补搜
        缺失实体"的最直接信号，不该被高置信度掩盖。
        """
        if not config.ENABLE_AGENT_LOOP:
            return False
        if rag_result is None:
            return False
        if rag_result.cache_hit:
            # L1 精确/模糊命中已经给出过答案，没有再挖的必要
            return False
        if rag_result.low_evidence:
            return True
        if rag_result.confidence < rag_config.WEB_FALLBACK_CONFIDENCE:
            return True

        # 覆盖率信号：即使置信度很高，只要 query 的关键实体在证据里
        # 找不到，就说明"相关但答不上" —— 正是多跳该补的那一刀。
        # 阈值直接取 answerability.MIN_TERM_COVERAGE 而非另设一个：
        # 与 `is_evidence_insufficient` 保持同一口径，避免两处阈值漂移。
        from src.rag.answerability import MIN_TERM_COVERAGE
        return (
            rag_result.term_coverage < MIN_TERM_COVERAGE
            and bool(rag_result.missing_terms)
        )

    def _run_loop(self, question: str, rag_result, namespace, emit,
                  *, verbose: bool = False):
        """跑一轮多跳 loop，返回 `(KnowledgeState | None, LoopStats)`。

        失败一律返回 `(None, stats)` —— 调用方据此保持原有单轮结果。
        loop 是**增强**而非必需，任何异常都不该让一个本来能答的问题答不出。
        """
        from src.pipeline.agent_loop import AgentLoop, LoopStats
        from src.pipeline.budget import Budget

        stats = LoopStats()

        def _retrieve(q: str, top_k: int = 5) -> list:
            # 每跳都走完整分层检索（含 L1 短路与 L4 兜底）。
            # `route_query=q` 而非原始 question：这一跳的层激活决策
            # 应该基于**这一跳要找什么**，而不是原问题的形态。
            # 例如原问题不时效、但某一跳在查"最新股价"，那一跳就该联网。
            res = self.retriever.retrieve(q, namespace=namespace, route_query=q)
            return list(res.passages)[:top_k]

        def _loop_emit(stage: str, title: str, detail: str = "") -> None:
            if verbose:
                print(f"      ↳ {title}: {detail}")
            emit(stage, title, detail)

        try:
            loop = AgentLoop(
                _retrieve,
                budget=Budget(
                    max_llm_calls=config.AGENT_LOOP_MAX_LLM_CALLS,
                    max_seconds=config.AGENT_LOOP_MAX_SECONDS,
                ),
                max_hops=config.AGENT_LOOP_MAX_HOPS,
                on_event=_loop_emit,
            )
            state, stats = loop.run(question,
                                    seed_passages=list(rag_result.passages))
        except Exception as e:
            emit("loop_failed", "多跳检索失败",
                 f"{type(e).__name__}: {e} → 退回单轮结果")
            return None, stats

        # loop 一条事实都没蒸馏出来 → 它没有带来任何新信息，
        # 此时 kept_passages 只是 seed 的子集，替换回去没有意义
        # （还可能因为 keep_passages 的 limit 而**少了**几段）。
        # 保持原结果更安全。
        #
        # ⚠️ 判据用 `grounded_hops` 而非 `resolved_hops`：planner 凭记忆
        # 猜出来的答案也算 resolved，用它做判据会让"planner 猜完就退出、
        # 一次检索都没跑"的情况被误判为成功（见 knowledge.Hop.grounded）。
        if not state.grounded_hops and stats.distilled == 0:
            return None, stats

        return state, stats

    @staticmethod
    def _wrap_tool_evidence(tool_name: str, tool_text: str) -> tuple[str, list[dict]]:
        """把工具调用结果包成 <doc> 证据块。

        复用 `evidence.build_evidence_block()`，需要构造一个最小的
        Passage-like 对象。用轻量匿名类而不 import rag.types.Passage，
        是为了让 `enable_rag=False` 时本函数依然可用（不依赖 rag 包）。
        """
        class _ToolPassage:
            text = tool_text
            title = f"工具调用: {tool_name}"
            url = ""
            layer = "tool"
            score = 0.95
            metadata = {"calibrated": 0.95}

        block, srcs = build_evidence_block([_ToolPassage()])
        for s in srcs:
            s["layer_label"] = "工具调用"
        return block, srcs

    @staticmethod
    def _wrap_web_evidence(results: list[dict]) -> tuple[str, list[dict]]:
        """把裸 web_search 结果包成 <doc> 证据块（enable_rag=False 路径）。

        为什么这条兼容路径也要封装：它同样是**不可信的网页内容**，
        风险与走 L4 完全一样。如果只给 RAG 路径加防护，攻击者只要
        让系统落到 enable_rag=False 分支就能绕过（虽然不容易，
        但"防护有缺口"本身就是问题）。
        """
        class _WebPassage:
            def __init__(self, r: dict, rank: int):
                self.text = r.get("snippet", "") or ""
                self.title = r.get("title", "") or ""
                self.url = r.get("url", "") or ""
                self.layer = "L4_web"
                self.score = 1.0 - rank * 0.05
                # 复用 L4 的校准参数，与走 RAG 路径的置信度口径保持一致
                try:
                    from src.rag.calibration import calibrate
                    cal = calibrate("L4_web", self.score)
                except Exception:
                    cal = self.score
                self.metadata = {"rank": rank, "calibrated": round(cal, 4)}

        passages = [_WebPassage(r, i) for i, r in enumerate(results or [])]
        return build_evidence_block(passages)

    def _archive_if_enabled(
        self,
        query: str,
        answer: str,
        rag_result,
        namespace: Optional[str] = None,
        skip_l1: bool = False,
    ) -> None:
        """成功回答后归档，让系统"越用越强"、热点问题二次命中即毫秒返回。

        写两个地方，各司其职：
          1. **L1 QACache**（同步、精确+模糊命中）：把 (原始 query, answer) 写进 L1。
             下次问**同样/近似**的问题时，chat() 的 Step0 `qa_cache.get()`
             会精确/模糊命中直接短路，跳过工具路由 / Query 改写 / 分层检索 / LLM，
             把 18s 压到毫秒级。
          2. **L3 History**（异步、向量库）：把 query+answer+sources 存进历史层，
             作为**融合检索的一路**丰富后续**不同**问题的召回，但它不会短路整条链路。

        注意：L1 用原始 user_input 作 key（Step0 也用原始 query 查），二者对齐才能命中；
        若用改写后的 query 作 key 会与查询侧不一致，导致命中不了。

        ══════════════════════════════════════════════════════════════════
        这里是「越用越强」变成「越用越错」的关键分岔点
        ══════════════════════════════════════════════════════════════════
        若本方法**无条件** `self.qa_cache.add(query, answer)`，配合
        全局 30 天 TTL + 0.8 的 fuzzy 阈值，会产生三类静默错误：

          ① 时效污染：「今天上海天气」被冻结 30 天。
             注意 `rag/router.py` 里虽有 `is_time_sensitive()`，但它只决定
             "要不要召 L4"，**完全不影响是否写 L1**；而 Step0 的 L1 短路
             发生在 router 之前，时效判断根本没机会跑。
          ② 语义碰撞：见 cache_policy.py 顶部的实测数据
             （CEO/CFO 余弦 0.878、2024/2025 GDP 0.853）。
          ③ 幻觉固化：一次拒答/幻觉同时写进 L1 和 L3，
             后续同类问题被这条脏数据不断加固。

        因此先过 `decide_cacheability()` 拿到 (cacheable, ttl)，
        拒收的直接跳过 L1（但**仍然写 L3**——见下方注释说明为什么）。
        """
        if self.retriever is None or not answer:
            return

        layer_hits = (
            dict(rag_result.layer_hits) if rag_result is not None else {}
        )

        # 准入决策只算一次，L1 与 L3 共用（分开算两遍既浪费又可能不一致）
        decision = (
            decide_cacheability(query, answer, layer_hits)
            if self.enable_cache_policy else None
        )

        # ---- 1) 写 L1 QACache（受准入策略控制）----
        # ══════════════════════════════════════════════════════════════════
        # skip_l1：显式联网指令的答案**不得进 L1**
        # ══════════════════════════════════════════════════════════════════
        # chat() 里 force_web 只旁路了 L1 的**读**，没有禁止**写**。
        # 实测后果（在 data/qa_cache 里真实捞到这两条）：
        #     key = '请你触发网页搜索进行法国最低饮酒年龄的资料搜索'
        #       → '我无法主动触发网页搜索……'
        #     key = '请你出触发网页搜索进行法国最低饮酒年龄的资料搜索'
        #       → '根据本次联网检索到的实时网页资料，法国最低饮酒年龄为 18 岁[6]…'
        # 这两条 key 本身 `wants_web_search()` 恒为 True —— 也就是说
        # **每次**遇到这句指令都会判为"用户要求重新联网"，但它自己的答案
        # 却躺在 L1 里。虽然 chat() 的读侧被旁路了，retriever 内部的 L1
        # 仍会把它当证据召回；而且这类条目在语义上本就是错的 ——
        # "请帮我重新搜一次"这句话不该有缓存答案。
        #
        # 另一层理由：联网结果天然带时效性。把它按 stable(30 天) 冻结，
        # 等于把"实时"退化成"上个月的实时"，与用户下指令的本意正相反。
        #
        # 注意只跳过 L1，**L3 仍然写**（下面第 2 步）：L3 只是召回的一路、
        # 要重新过 LLM，把这次联网拿到的新事实沉淀进去正是"越用越强"。
        if skip_l1:
            print("[agent] 跳过 L1 缓存 (显式联网指令：结果具时效性，"
                  "且指令句本身不应成为缓存 key)")
        elif decision is not None:
            if decision.cacheable:
                try:
                    self.qa_cache.add(
                        query, answer, ttl=decision.ttl, namespace=namespace,
                    )
                except Exception as e:
                    print(f"[agent] 写入 L1 QACache 失败: {e}")
            else:
                # 不写 L1，但记录原因。这行日志很有价值：
                # 上线后统计各 tier 的分布，能看出流量里时效类问题的占比。
                print(
                    f"[agent] 跳过 L1 缓存 (tier={decision.tier}): "
                    f"{decision.reason}"
                )
        else:
            # A/B 对照组：无准入门禁的无条件写入（不推荐用于生产）
            try:
                self.qa_cache.add(query, answer, namespace=namespace)
            except Exception as e:
                print(f"[agent] 写入 L1 QACache 失败: {e}")

        # ---- 2) 归档到 L3 History（异步）----
        # 为什么被 L1 拒收的**大多仍要**写 L3：两者作用完全不同。
        #   L1 是「短路」：命中即直接返回，答案陈旧 = 直接给错。
        #   L3 是「召回的一路」：只作为参考资料参与 RRF 融合，
        #      最终答案仍由 LLM 结合其它层（尤其 L4 实时）重新生成。
        # 所以时效类问答进 L3 是有价值的（记录用户关注点、可复用推理），
        # 风险远低于进 L1。
        #
        # ⚠️ 例外：拒答类 / 过短答案连 L3 也不该进——它们没有信息量，
        # 只会污染召回并稀释真正有用的历史条目。
        #
        # ══════════════════════════════════════════════════════════════
        # 为什么 `reject_partial_refusal` 必须也在这个名单里
        # ══════════════════════════════════════════════════════════════
        # 「部分拒答」（开头正常、结尾承认核心信息缺失）很容易被误判为
        # `tier=stable`，从而**同时写进 L1 和 L3**。写进 L3 的后果最严重，
        # 因为它会形成一个自我强化的失败循环（实测已观测到）：
        #
        #     拒答 → 存进 L3 → 下次召回到自己的拒答（实测 calib=0.578）
        #          → 置信度虚高 → 不触发 L4 → 再次拒答 → 循环加固
        #
        # 实测证据：查「茅盾文学奖 历届 获奖名单」时 L3 返回的 top-1 就是
        # 系统**自己上一轮的拒答**。这比单纯答不出来更糟 —— 它会持续污染
        # 历史层，而且越用越严重，与"越用越强"的设计目标完全相反。
        #
        # 所以这类答案的处理必须和纯拒答一致：L1 不写、**L3 也不写**。
        if decision is not None and decision.tier in (
            "reject_low_quality", "reject_too_short", "reject_partial_refusal",
        ):
            return

        sources = None
        if rag_result is not None and getattr(rag_result, "passages", None):
            sources = [p.to_dict() for p in rag_result.passages]
        try:
            self.retriever.archive(
                query, answer, sources=sources, namespace=namespace,
            )
        except Exception as e:
            print(f"[agent] archive 到 L3 失败: {e}")

    def reset(self, session_id: Optional[str] = None) -> None:
        """清空会话记忆。

        Args:
            session_id: 指定则只清该 session；不传则清**全部** session。
        """
        if session_id:
            mem = self._memories.get(session_id)
            if mem is not None:
                mem.clear()
            return
        for mem in self._memories.values():
            mem.clear()

    def stats(self) -> dict:
        """运维快照：L1 命中统计 + 活跃 session 数。

        重点关注 `slot_gate_rejects`：它近似等于
        "如果没有槽位门禁，本进程会返回多少次错误答案"。
        """
        out: dict = {"active_sessions": len(self._memories)}
        try:
            out["qa_cache"] = self.qa_cache.stats()
        except Exception:
            pass
        return out

    def warmup(self, probe_query: str = "预热", verbose: bool = True) -> None:
        """预热整条链路：LLM 模型驻留 + L2/L5 索引 + BGE-M3 权重 + reranker。

        目的：消除**首条查询**的冷启动延迟毛刺，让首查询延迟与稳态一致。
        建议在 CLI/服务进入交互循环前调用一次。

        ════════════════════════════════════════════════════════════════
        为什么 LLM 预热不能省
        ════════════════════════════════════════════════════════════════
        只预热 RAG 侧（embedding / FAISS / KG / reranker）而不预热 LLM，
        会漏掉本机上**最贵的那块**冷启动成本：

            tool_router.route 连续 3 次（同一 query）：
                第 1 次 5129 ms → 第 2 次 607 ms → 第 3 次 558 ms
            且 `curl /api/ps` 返回 {"models":[]} —— 无模型驻留

        实测到的「首次工具路由 23s，第二次 3.8s」就是这个：
        ollama 要把 qwen3:4b-q8_0 的 4.3GB 权重 mmap 进来、分配 KV cache、
        跑首次 kernel 预热。这个成本与 prompt 无关，纯粹是模型加载。

        配合 `models_config.OLLAMA_KEEP_ALIVE=-1`（模型常驻），
        这块成本被彻底移到启动期，**且不会因空闲 5 分钟而重新付一次**
        （ollama 默认 keep_alive=5m，交互式使用几乎必然反复冷加载）。

        ════════════════════════════════════════════════════════════════
        ⚠️ 预热顺序：必须 **RAG 先、LLM 后**（这一点与直觉相反）
        ════════════════════════════════════════════════════════════════
        第一版实现按"用户先等到 router"的直觉把 LLM 放在最前面，
        结果实测发现**首条 router 反而更慢了**：

            LLM 先、RAG 后：  router 首调 12220 ms  ← 反而退化！
            RAG 先、LLM 后：  router 首调  1647 ms  ← 快 7 倍

        且两种顺序下 `/api/ps` 都显示模型仍然驻留（expires_at 是 2318 年），
        **说明慢的原因不是模型被卸载**，而是资源竞争：

          * BGE-M3（fp16，约 2.3GB）加载到 MPS 时会大量申请统一内存，
            同时读 2.6GB FAISS 索引 + 10GB SQLite 造成密集页缓存压力；
          * 这会把已经驻留的 ollama 模型权重页**挤出物理内存**
            （macOS 统一内存架构下 CPU/GPU 共享同一池子，
             ollama 与 PyTorch 互相看不见对方的占用）；
          * 于是下一次推理要重新从磁盘缺页换入 —— 表现为"模型明明驻留
            却依然很慢"，这是最容易误判的一类性能问题。

        把 LLM 放最后，它的权重页就是"最后被 touch 的"，在 LRU 回收
        顺序里最安全。这是内存受限环境下的通用原则：
        **让延迟最敏感的组件最后预热**。
        """
        # ---- 0) 地理位置预取（兜底）----
        # `__init__` 已经发起过一次，这里再调是为了覆盖两种情况：
        #   ① 构造后长时间才 warmup，缓存已过 TTL（30 分钟）；
        #   ② 首次预取因网络抖动失败（失败不缓存，所以会真正重试）。
        # 命中缓存时它只是启一个立刻返回的线程，成本可忽略。
        self._prefetch_location()

        # ---- 1) RAG：L2/L5 索引 + BGE-M3 + reranker ----
        # 必须放在 LLM 之前：它的内存/页缓存压力会把 ollama 的权重页挤出去
        # （见上方实测数据）。enable_rag=False 时 retriever 为 None，跳过。
        if self.retriever is not None:
            try:
                self.retriever.warmup(probe_query=probe_query, verbose=verbose)
            except Exception as e:
                print(f"[agent] RAG warmup 异常（不影响后续查询）: {e}")

        # ---- 2) LLM：最后把本地 ollama 模型拉起来并常驻 ----
        # 放最后 = 它的权重页最"新"，最不容易被后续内存压力回收。
        try:
            llm_warmup_all(verbose=verbose)
        except Exception as e:
            print(f"[agent] LLM warmup 异常（不影响后续查询）: {e}")

    def close(self) -> None:
        """优雅关闭：把 L3 增量 worker 队列 flush 后再退出。"""
        if self.retriever is not None:
            try:
                self.retriever.close()
            except Exception as e:
                print(f"[agent] retriever.close 异常: {e}")
