# configs/config.py
"""项目集中配置。

所有可调字段集中在此文件，便于修改/版本管理。
环境变量优先级高于此处默认值（保留向后兼容）。
"""
from __future__ import annotations

import os


# ============== 统一数据目录（data/） ==============
# 本项目所有本地落盘数据（缓存 / RAG 知识库 / 历史归档）统一收纳到
# 项目根的 data/ 目录下，结构一目了然：
#
#   data/
#   ├── rag_data/      ── RAG 知识库：L2 Wiki 索引、L5 KG 图谱、L3 历史归档（详见 rag/config.py）
#   ├── qa_cache/      ── L1 Q&A 缓存（diskcache）：高频问答精确/模糊命中，毫秒级返回
#   └── search_cache/  ── 联网搜索结果缓存（diskcache）：避免重复请求搜索引擎
#
# 设计要点：
#   - 以项目根为锚点（本文件位于 configs/，上一级即项目根），保证无论从哪个 CWD
#     启动（main / main_web / scripts）都能定位到同一份 data/。
#   - 支持环境变量 DATA_DIR 整体覆盖（例如挂载到外置 SSD / 数据盘）。
#   - 各子项也各自保留独立环境变量（QA_CACHE_DIR / SEARCH_CACHE_DIR / RAG_DATA_DIR），
#     优先级高于 DATA_DIR，便于单独重定向某一块。
_CONFIGS_DIR = os.path.dirname(os.path.abspath(__file__))
# src/configs/ → src/ → 项目根：搬进 src/ 后是**两级**，少一级会把
# data/ 解析成 src/data/，导致缓存与索引全部找不到。
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(_CONFIGS_DIR))
DATA_DIR: str = os.getenv("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))


# ============== 搜索引擎 API Keys ==============
# Tavily: https://tavily.com  （免费 1000 次/月）
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

# Serper.dev: https://serper.dev （免费 2500 次）
SERPER_API_KEY: str = os.getenv("SERPER_API_KEY", "")

# 阿里云 IQS（UnifiedSearch）: https://help.aliyun.com/zh/document_detail/2883041.html
# 开通后在控制台取 API Key，`export IQS_API_KEY=...`
IQS_API_KEY: str = os.getenv("IQS_API_KEY", "")
IQS_ENDPOINT: str = os.getenv(
    "IQS_ENDPOINT", "https://cloud-iqs.aliyuncs.com/search/unified")

# 引擎类型。四挡：Generic（标准，10 条）/ GenericAdvanced（增强，约 50 条，收费）
# / LiteAdvanced（极速语义版，1~50 条）/ Deep（深度，支持复杂 query，时延高）。
#
# 取 LiteAdvanced 的理由：本项目 L4 有硬预算（rag_config.L4_TIMEOUT_SEC），
# 选型的第一约束是**时延可控**。Deep 官方明确标注"时延较高"，会顶破 L4 预算，
# 反而回到之前"超预算放弃联网"的老问题上；Generic 只有 10 条且不做语义检索。
IQS_ENGINE_TYPE: str = os.getenv("IQS_ENGINE_TYPE", "LiteAdvanced")

# 是否让 IQS 直接返回网页正文（mainText，最长 3000 字符，官方称召回率 >98%）。
#
# ⚠️ 这是接入 IQS 最有价值的一点，别关掉。
# 本项目原有链路是**两段串行**：先 web_search 拿 snippet，再由
# `rag/fetcher.py` 逐个 URL 抓正文抽取（L4_FETCH_TIMEOUT）。而 BCZ 评测已
# 证明「每跳只拿到 snippet」是准确率上不去的直接原因（见 rag/config.py 里
# L4_FETCH_PAGE 那段注释）。IQS 在**同一次请求**里就把正文带回来了，
# 等于把"搜索 + 抓取"两跳合并成一跳 —— 既省掉整个抓取阶段的延迟，
# 又不受目标站点反爬/超时的影响。
IQS_RETURN_MAIN_TEXT: bool = os.getenv(
    "IQS_MAIN_TEXT", "true").lower() not in ("0", "false", "no")

# 单次请求超时（秒）。官方示例 searchTime 约 0.5~1s，给 12s 已很宽松；
# 这个值必须显著小于 rag_config.L4_TIMEOUT_SEC（20s），否则 IQS 一慢
# 就会把整个 L4 预算吃光，让后面的 provider 连试的机会都没有。
IQS_TIMEOUT: float = float(os.getenv("IQS_TIMEOUT", "12"))

# query 长度上限。官方限制 1~500 字符（超出直接报错），且文档明确建议
# "尽可能限制在 30 字符以内"。这里只做**硬上限**截断保证请求合法，
# 不强行截到 30 —— 截太狠会丢掉 BCZ 长题干里的关键约束条件。
IQS_MAX_QUERY_CHARS: int = int(os.getenv("IQS_MAX_QUERY_CHARS", "500"))


# ============== 代理 ==============
# 当 web_search(use_proxy=True) 时使用此代理
# 例如："" 或 ""
SEARCH_PROXY: str = os.getenv("SEARCH_PROXY", "")

# web_search 默认是否启用代理（也可在调用时通过 use_proxy 参数覆盖）
DEFAULT_USE_PROXY: bool = False


# ============== 缓存：联网搜索结果（searcher.py） ==============
# 作用：缓存 web_search 的原始返回结果（DDG/Tavily/Serper 等），避免短时间内
#       重复请求同一 query 浪费配额与延迟。后端为 diskcache。
# 位置：data/search_cache/（继承自旧的 .search_cache）
SEARCH_CACHE_DIR: str = os.getenv("SEARCH_CACHE_DIR", os.path.join(DATA_DIR, "search_cache"))
SEARCH_CACHE_TTL: int = int(os.getenv("SEARCH_CACHE_TTL", str(10 * 24 * 3600)))  # 10 天
SEARCH_CACHE_ENABLED: bool = True   # 是否开启缓存

# 单条 value 超过此字节数时，diskcache 不再内联进 cache.db，而是**外溢成独立文件**，
# 路径形如 data/search_cache/58/6b/bb62f9....val（32 位随机 hex 切成 2/2/28 三段，
# 目的是避免单目录堆积过多文件；目录名与 query 无关，纯随机）。
#
# 【为什么要把默认 32KB 抬到 1MB】
# 这套外溢机制对本项目是纯负担，有三个具体问题：
#   ① 一致性风险：cache.db 是被 Git 追踪的（见 .gitignore 说明，为了让 clone
#      即带一批预热缓存），但随机生成的外溢目录不在追踪列表里。只提交 cache.db
#      时，库里那行 filename 指针指向的 .val 在别人机器上并不存在 —— 命中该 key
#      不是缓存 miss，而是读文件直接抛异常。
#   ② 目录污染：每条超阈值的 value 都会随机出现一个新的两级目录，持续制造
#      untracked 噪声，且无法用固定路径写进 .gitignore。
#   ③ 收益为零：搜索结果实测 avg ≈ 11KB、max ≈ 26KB，仅个别长表格页面
#      （实测 54800 字节）会越过 32KB。为这种个例引入上述两个问题不值得。
#
# 抬到 1MB 后，所有搜索结果都内联进单个 cache.db，目录结构恒定干净。
# SQLite 存储 1MB 以内的 BLOB 性能良好，不构成瓶颈。
SEARCH_CACHE_MIN_FILE_SIZE: int = int(os.getenv("SEARCH_CACHE_MIN_FILE_SIZE", str(1 << 20)))  # 1MB


# ============== DuckDuckGo ==============
DDG_BACKENDS: list[str] = ["api", "html", "lite"]
# wt-wt = Worldwide（无地域偏好）
DDG_REGIONS: list[str] = ["wt-wt", "us-en", "cn-zh"]
# ⚡ 重试与超时的收敛（本次性能优化）
#
# 【实测数据】同一 query 绕过缓存实测两次：37957ms / 16412ms。
# 而离线三层（L2+L3+L5）合计只要约 0.5s、聚合置信度已达 0.99 ——
# 也就是说这十几到几十秒的联网等待，对答案质量的贡献是 0。
#
# 【最坏情况推算（未收敛超时与重试时）】
#   DDG_MAX_RETRIES=3 × DDG_TIMEOUT=15s + 2 次 sleep(1.0~2.5s)
#   ≈ 45 + 5 = 50s，**仅 DDG 一路**；之后还要继续尝试
#   Tavily → Serper → Bing。整个 web_search 理论最坏值超过一分钟。
#
# 【调整依据】搜索引擎的响应时间分布是重尾的：正常响应在 1~3s 内，
#   超过 8s 的基本是被限流或网络异常 —— 这种情况**继续等下去的期望
#   收益极低**，换个 backend 重试的成功率反而更高。
#   所以：单次超时 15s → 8s（快速失败），重试 3 → 2 次（换 backend 更划算），
#   重试间隔也相应收敛。
#   最坏 DDG 耗时降到 ≈ 8×2 + 1 = 17s，再叠加 rag/config.L4_TIMEOUT_SEC
#   的硬预算（8s），前台延迟被彻底封顶。
DDG_MAX_RETRIES: int = int(os.getenv("DDG_MAX_RETRIES", "2"))
DDG_TIMEOUT: int = int(os.getenv("DDG_TIMEOUT", "8"))
# 重试之间的退避区间（秒）。原来固定 1.0 + random()*1.5（最多 2.5s），
# 在只重试 2 次的新配置下收敛到最多 1.0s，避免退避本身成为延迟大头。
DDG_RETRY_BACKOFF_MIN: float = float(os.getenv("DDG_RETRY_BACKOFF_MIN", "0.3"))
DDG_RETRY_BACKOFF_MAX: float = float(os.getenv("DDG_RETRY_BACKOFF_MAX", "1.0"))


# ============== 通用搜索 ==============
SEARCH_DEFAULT_TOP_K: int = 5   # 选取top-k的检索结果
SEARCH_LONG_QUERY_THRESHOLD: int = 8  # 超过此词数将触发短词降级


# ============== LLM 相关说明 ==============
# 各阶段（router / rewriter / summary）用什么 provider / model / 采样参数，
# 统一由 models_config.STAGES 管理，这里不再重复配置模型名，避免"两处配置"打架。
# 当模型判定无需联网时返回的哨兵值
NO_SEARCH_SENTINEL: str = "NO_SEARCH"

# ============== Query 改写策略 ==============
# 0 = 仅规则 (shorten_query)
# 1 = 仅 LLM  (rewrite_query)
# 2 = 混合：LLM 优先，失败回退到规则 (query_rewrite_route) —— 生产推荐
QUERY_REWRITE_TYPE: int = 2

# ============== Tools ==============
# GitHub Token（可选）：匿名 60 次/小时，带 token 5000 次/小时
# 仅需 public_repo 权限
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")


# ============== Q&A 预设缓存 (qa_cache.py) ==============
# Q&A 缓存用于"通用 / 自我介绍 / 高频问题"的精准回答；命中后绕过
# 工具路由 / Query 改写 / 联网检索 / LLM 调用，毫秒级返回。
#
# 支持三种后端：
#   "memory"    : 进程内 dict（最快，不持久化，重启丢失）
#   "diskcache" : 本地磁盘（持久化、跨进程共享，无需服务）—— 推荐单机部署
#   "redis"     : Redis 服务（多实例共享 + 支持 TTL）        —— 推荐生产部署

# AgenticSearchAgent 默认使用的缓存后端
QA_CACHE_BACKEND: str = os.getenv("QA_CACHE_BACKEND", "diskcache")

# DiskCache 数据目录（仅当 backend="diskcache" 时生效）
# 作用：L1 Q&A 缓存落盘位置（精确 + BGE-M3 模糊命中）。
# 位置：data/qa_cache/（继承自旧的 .qa_cache）
QA_CACHE_DIR: str = os.getenv("QA_CACHE_DIR", os.path.join(DATA_DIR, "qa_cache"))

# Redis 连接 URL（仅当 backend="redis" 时生效）
# 格式：redis://[username:password@]host:port/db
QA_REDIS_URL: str = os.getenv("QA_REDIS_URL", "redis://localhost:6379/0")

# Q&A 条目过期时间（秒）；None = 永不过期。memory 后端会忽略此项
# 默认 30 天，可按业务需求调整（如新闻类用 1 天，常识类设 None）
QA_CACHE_TTL: int | None = (
    int(os.getenv("QA_CACHE_TTL", str(30 * 24 * 3600)))
    if os.getenv("QA_CACHE_TTL", "30").lower() not in ("none", "0", "")
    else None
)



# ============================================================
# 多跳 Agent Loop（P0 改造）
# ============================================================
# 把单向流水线（router → rewriter → retrieve → summary，每步只跑一次）
# 改造成 think → act → observe 的闭环。详见 pipeline/agent_loop.py。
#
# ⚠️ 默认**开启但严格设限**：loop 只在证据确实不足时触发
# （见 agent._should_loop），不会给正常 query 增加任何开销。
#
# 关掉：export ENABLE_AGENT_LOOP=false
ENABLE_AGENT_LOOP: bool = os.getenv(
    "ENABLE_AGENT_LOOP", "true"
).lower() not in ("false", "0", "no", "off")

# 最大跳数。
#
# 【取值依据：两轮 40 题 GAIA L1+L2 三臂对照的逐跳边际收益】
# 统计"第 k 跳**首次**拿到 gold 的题数"与"该跳产出 grounded 事实数"：
#
#     跳    首次拿到 gold    产出 grounded 事实
#      1          7                 16
#      2          4                  7
#      3          2                  2
#      4          0                  0     ← 两轮评测都是颗粒无收
#
# 注意这里的"第 4 跳"= 主链路首跳 + loop 内 3 跳（即 MAX_HOPS=3 跑满）。
# 两轮独立评测里它**一次都没有**首次拿到 gold，也**一次都没有**产出新的
# grounded 事实 —— 纯粹在烧调用和延迟。
#
# 因此取 2：省掉约 1/4 的 LLM 调用与延迟，而准确率不掉。
#
# 【为什么不是"再多给几跳总没坏处"】
# 同批数据显示停止原因里 max_hops 占 21/40（53%），即多数题是被跳数
# 上限强行掐停、而非自然收敛。这看似支持"加跳数"，但逐跳收益表否掉了
# 这个方向：loop 跑满上限不是因为差一跳就能成，而是因为它在**换措辞
# 重搜同一件事**（实测相邻子查询平均相似度 0.54，63% 的相邻对 >0.5）。
# 病根是每跳信息增益低，加跳数只会让它多换几次措辞。
#
# ⚠️ 该结论有一个当时未被识别的**混淆变量**：LLM 调用预算。
# 上面这批数据是在 AGENT_LOOP_MAX_LLM_CALLS=8 下测的，而 8 只够 2 跳。
# 也就是说"第 3、4 跳颗粒无收"未必是跳数本身没价值，而是那几跳的
# 蒸馏/更新根本没钱执行（详见下方 MAX_LLM_CALLS 的证据链）——
# 搜了、也决策了，就是没把结果读进知识态，自然产不出 grounded 事实。
# 预算放开到 11 之后，这张逐跳收益表需要重测才能作数。
AGENT_LOOP_MAX_HOPS: int = int(os.getenv("AGENT_LOOP_MAX_HOPS", "3"))

# loop 内部的 LLM 调用数上限。
#
# 【必须与 MAX_HOPS 同步 —— 公式】
#     1 (planner) + 1 (seed 蒸馏) + 3 × MAX_HOPS (决策/蒸馏/更新)
#   MAX_HOPS=2 → 8      MAX_HOPS=3 → 11
#
# ⚠️ 这两个上限是**双闸门**，谁先触发谁生效。此前 MAX_HOPS 被调到 3
# （评测实跑 3 跳）却留着按 2 跳算的 8 次额度，于是调用数闸门在跳数
# 用完之前就先关上了 —— 而它关闭的方式是**静默的**：
# `_distill` 的 `can_afford` 返回 False 就直接返回空事实，
# `_absorb` 把空事实记成 noop，看起来像"模型判断无有效信息"。
#
# 【BCZ n=20 实测证据链】
#   llm 调用数 中位 7 / 最大 9，7/20 题打满 8   ← 预算是紧咬的硬约束
#   每题 hops=3 但 ops 只有 2 条                ← 第 3 跳的蒸馏/更新从未执行
#   总 hops=55  vs  总 ops=34                  ← 21 跳(38%)凭空蒸发
#   ops 里 noop 占 23/34 (68%)                 ← 其中绝大多数是预算耗尽
#
# 后果是一条完整的因果链：预算耗尽 → 蒸馏被跳过 → 事实写不回知识态
# → grounded 只有 20~22% → sufficient/complete 判据不成立 → 撞 max_hops。
# 表现为"loop 不会自己收敛"，实际是**它没钱把搜到的东西读进去**。
#
# 尤其要注意消耗顺序：`_decide` 每跳必调且排在最前，所以预算总是先被
# "决定下一步搜什么"吃掉，最后没钱做"把搜到的读进来"—— 花了钱做规划，
# 却省掉了唯一能产生 grounded 事实的那一步，是最差的分配方式。
#
# 取 11 以匹配 MAX_HOPS=3 的真实需求。墙钟闸门
# （AGENT_LOOP_MAX_SECONDS=60）仍然兜底，不会因此失控。
AGENT_LOOP_MAX_LLM_CALLS: int = int(os.getenv("AGENT_LOOP_MAX_LLM_CALLS", "11"))

# loop 的墙钟上限（秒）。**这是防止延迟事故的关键闸门**：
# 单次 LLM 超时（LLM_TIMEOUT_SEC=90）只能防"卡死"，防不住
# "合法地慢" —— 90s × 多跳会累积到数百秒，全程没有任何超时被触发。
# 【取值依据】主链路检索约 0.5~8s，留 60s 给 loop，
# 总时长仍在"用户愿意等的深度检索"区间内。
AGENT_LOOP_MAX_SECONDS: float = float(os.getenv("AGENT_LOOP_MAX_SECONDS", "60"))

# ============================================================
# Verifier：答案蕴含校验 + 证据冲突消解（P1 改造）
# ============================================================
# 改造前只校验引用编号有效性，挡不住"编号有效但内容对不上"的幻觉，
# 也发现不了"L2 维基说 A、L4 网页说 B"的冲突。详见 pipeline/verifier.py。
#
# 【为什么默认关闭】校验器本身也会误判。一上来就用它改写/拦截答案，
# 风险是把对的答案标成有问题。先让它在 trace 里跑一段、积累准确率
# 数据，再决定是否开启 —— 与 followup.should_clarify() 的做法一致。
#
# 打开：export ENABLE_VERIFIER=true
ENABLE_VERIFIER: bool = os.getenv(
    "ENABLE_VERIFIER", "false"
).lower() in ("true", "1", "yes", "on")
