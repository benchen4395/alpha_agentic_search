# rag/router.py
"""Router：根据 query 决定激活哪些层。

策略：
    - offline_only : 只走 L1 + L2 + L3 + L5（不联网）
    - web_only     : 只走 L1 + L4
    - hybrid       : L1 → 若命中直接短路；否则并行 (L2, L3, L5)，
                     若整体证据置信度不够高再补 L4（推荐，默认）

未来可以在此接入 LLM Router（或轻量判别式分类器）；当前用规则即可。

改造要点
-------------
1. **时效判定去重 + 年份动态化**
   若把时效词典硬编码在本文件、并写死 "2024"/"2025"/"2026"——
   到 2027 年这套判断就完全失效（且会把已成历史的年份继续误判为时效敏感）。
   现在统一复用 `cache_policy.is_time_sensitive()`：那里的年份按
   「当前年份 ±1」**动态生成**，且区分强/弱时效信号。
   好处：写入侧（L1 准入）与检索侧（L4 激活）用**同一套判定**，
   不会出现"L1 认为不时效所以缓存了，Router 却认为时效要联网"的自相矛盾。

2. **兜底判定改用校准后的聚合置信度**
   `should_fallback_to_web()` 的入参语义从「离线层最高原始分」
   变为「校准后的聚合置信度 conf」。原因见 rag/calibration.py 顶部说明：
   拿四个不同量纲的原始分与单一标量阈值比较，在统计上没有意义。
"""
from __future__ import annotations

from typing import Iterable

# 复用 cache_policy 的时效判定（年份动态生成、强/弱信号区分），
# 避免本文件与 cache_policy 各维护一份词典导致行为不一致。
from src.cache.cache_policy import is_time_sensitive as _policy_is_time_sensitive

from . import config as rag_config
from .types import LayerName


def is_time_sensitive(query: str) -> bool:
    """判断 query 是否时效敏感（→ 直接叠加 L4 实时联网）。

    实现委托给 `cache_policy.is_time_sensitive()`，那里：
      - 年份按「当前年份 ±1」动态生成，不会随时间失效；
      - 区分强时效信号（今天/最新/股价/天气 → 必须联网）与
        弱易变信号（具体年份/版本号 → 交由 L1 短 TTL 处理，不强制联网）。

    保留本函数作为薄封装，是为了不破坏既有 import 路径
    （`from rag.router import is_time_sensitive`）。
    """
    return _policy_is_time_sensitive(query)


def route(query: str, strategy: str = "") -> list[LayerName]:
    """返回本次要激活的层名列表（不含 L1，L1 由 Retriever 单独短路）。

    改造：**动态层调度**
    ----------------------
    原实现对所有非时效 query 一律扇出 `[L2, L3, L5]` —— 固定扇出。
    问题不在于"多查了"（三层并行，墙钟只取 max），而在于两个真实代价：

    1. **噪声注入**。三层召回都会挤进 `FUSION_TOP_K=6` 的证据预算。
       一个纯实体属性问题（"马斯克的出生日期"）本该由 L5 知识图谱
       精确回答，L4 网页却塞进来 5 条营销页 —— 挤掉了正确答案的位置。
    2. **资源浪费**。L2 每次查询要过 BGE 编码 + 向量检索，
       对明显不需要维基的 query（"我上次问的那个问题"）纯属白烧。

    现在按 query 形态做**减法**（只在有明确信号时才裁剪，
    没有信号就保持原有全扇出行为 —— 这样最坏情况不劣于改造前）。
    """
    strategy = strategy or rag_config.ROUTER_STRATEGY

    if strategy == "offline_only":
        return ["L2_wiki", "L3_history", "L5_kg"]
    if strategy == "web_only":
        return ["L4_web"]

    # hybrid（默认）：时间敏感 query 直接叠加 L4
    layers: list[LayerName] = ["L2_wiki", "L3_history", "L5_kg"]
    if is_time_sensitive(query):
        layers.append("L4_web")

    if rag_config.ENABLE_DYNAMIC_ROUTE:
        layers = _prune_layers(query, layers)

    return layers


# ---------- 动态裁剪 ----------
# 会话指代词。命中说明用户在问"我们刚才聊的东西"，
# 这时 L3 历史对话层是主力，L2 维基几乎不可能有用。
_SESSION_HINTS = (
    "刚才", "刚刚", "上次", "之前", "前面", "上面", "你说的", "我说的",
    "我问的", "再说一遍", "重复", "上一个", "这个问题",
)

# 纯属性型问句的模式。这类问题 L5 知识图谱能给出精确的三元组答案，
# 而网页搜索只会返回一堆营销页。
_ATTR_HINTS = (
    "出生", "生于", "成立于", "首都", "国籍", "身高", "面积", "人口",
    "创始人", "导演", "作者", "母公司", "总部", "别名", "学名",
)


def _prune_layers(query: str, layers: list[LayerName]) -> list[LayerName]:
    """按 query 形态裁掉明显帮不上忙的层。

    只做**保守裁剪**：三条规则都要求有明确的词面信号，
    且每条都保证结果非空。没有信号时原样返回 ——
    这保证了动态调度最坏情况不劣于固定扇出。

    为什么不用 LLM 做路由：这是**每次检索都要跑**的热路径，
    加一次 LLM 调用会给所有 query（包括本来 0.5s 就能答完的）
    都加上几秒延迟。而这里能拿到的收益（省掉一两层）
    远不足以抵偿。规则够用就别上模型。
    """
    q = (query or "").strip()
    if not q:
        return layers

    out = list(layers)
    lower = q.lower()

    # ---- 规则 1：会话指代 → 去掉 L2 ----
    # "我刚才问的那个" 在维基百科里必然查不到任何相关内容，
    # 但会照常召回 5 条并挤占证据预算。
    if any(h in q for h in _SESSION_HINTS):
        if "L3_history" in out:      # 前提是 L3 还在，否则会裁空
            out = [x for x in out if x != "L2_wiki"]

    # ---- 规则 2：短属性问句 → 优先 L5，去掉 L4 ----
    # 限定"短"是必要的：长问句往往含多个约束条件，
    # 知识图谱的单跳三元组答不了，仍需要网页。
    # 阈值 20 字：覆盖"马斯克的出生日期是"这类，排除复合问句。
    if len(q) <= 20 and any(h in q for h in _ATTR_HINTS):
        if "L5_kg" in out and not is_time_sensitive(q):
            out = [x for x in out if x != "L4_web"]

    # ---- 规则 3：纯英文短查询 → 去掉 L3 ----
    # L3 存的是本系统的中文历史对话，英文短 query（多为专有名词/
    # 代码符号）命中概率极低。
    if len(q) <= 40 and _is_ascii_only(lower):
        if len(out) > 1:
            out = [x for x in out if x != "L3_history"]

    # 兜底：任何情况都不返回空列表。裁空会让 retriever 直接拿到零证据，
    # 那比多查一层的代价大得多 —— 宁可退回原方案。
    return out or layers


def _is_ascii_only(s: str) -> bool:
    """是否全是 ASCII（即不含中文/日文等）。"""
    if not s:
        return False
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def should_fallback_to_web(confidence: float) -> bool:
    """当离线层的**校准聚合置信度**低于阈值时，追加 L4。

    Args:
        confidence: `rag.calibration.aggregate_confidence()` 的输出，
                    语义为"至少有一条真正相关的离线证据"的概率 ∈ [0,1]。
                    ⚠️ 这**不再是**原来的"最高原始分"——原始分跨层不可比，
                    详见 rag/calibration.py 顶部的两个 bug 说明。

    Returns:
        True 表示应该补 L4 web 检索。
    """
    return confidence < rag_config.WEB_FALLBACK_CONFIDENCE


def should_abstain(confidence: float) -> bool:
    """判断是否应当"承认资料不足"而不是硬编答案（→ 用）。

    即使补了 L4，整体置信度仍然极低（默认 < 0.30）时，说明本轮检索
    确实没找到相关资料。这时正确做法是让 summary 阶段明确说明信息不足，
    而不是基于无关资料生成看似合理的内容——后者是幻觉的主要来源之一。

    返回值会通过 `RetrievalResult.low_evidence` 传给 agent，
    再由 agent 注入到 prompt（并在 的 AnswerResult.confidence 里体现）。
    """
    return confidence < rag_config.ABSTAIN_CONFIDENCE
