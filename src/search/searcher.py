# searcher.py
"""联网检索：缓存 → IQS → Tavily → Serper → DuckDuckGo → Bing 兜底。

每个 provider 返回原始 list[dict]，统一在 web_search() 末尾标准化为：
  {"title": str, "url": str, "snippet": str}

引擎的**启用与优先级**只由 `web_search()` 里的 `pipeline` 列表决定；
所有 provider 共同遵守「没配 key 就返回 []」，所以未配置的引擎零开销跳过。
"""
from __future__ import annotations

import time
import random
import hashlib
import urllib.parse

from ddgs import DDGS  # 新版包名，旧版可改为 from duckduckgo_search import DDGS
from src.configs import config
from src.pipeline.query_rewriter import shorten_query   # 规则方式的 query 改写（含否定意图处理）

try:
    import requests
    from bs4 import BeautifulSoup
except Exception:  # 缺依赖时仅 Bing/HTTP API 不可用
    requests = None
    BeautifulSoup = None

try:
    import diskcache
    # disk_min_file_size：单条 value 超过该字节数时，diskcache 会把它外溢成
    # 独立的 .val 文件（默认 32KB），只在 cache.db 里留一个 filename 指针。
    # 这里显式抬高到 1MB，让所有搜索结果都内联进 cache.db —— 原因见
    # config.SEARCH_CACHE_MIN_FILE_SIZE 的注释（核心是 cache.db 被 Git 追踪，
    # 而随机生成的外溢目录不被追踪，二者会不一致）。
    _cache = (
        diskcache.Cache(
            config.SEARCH_CACHE_DIR,
            disk_min_file_size=config.SEARCH_CACHE_MIN_FILE_SIZE,
        )
        if config.SEARCH_CACHE_ENABLED
        else None
    )
except Exception:
    _cache = None


_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# Tavily 的 query 长度硬上限（服务端校验，超出直接 400）。
# 实测边界：1000 字 → 200 OK；2062 字 → 400，报文明确写着
# "Max query length is 1500 characters."。取 1500 即服务端上限本身。
TAVILY_MAX_QUERY_CHARS = 1500


# ---------------- 工具 ----------------
def _log(msg: str) -> None:
    print(f"[searcher] {msg}")


def _proxy(use_proxy: bool) -> str | None:
    return config.SEARCH_PROXY or None if use_proxy else None


def _proxies(use_proxy: bool) -> dict | None:
    p = _proxy(use_proxy)
    return {"http": p, "https": p} if p else None


def _cache_key(query: str, top_k: int) -> str:
    # 这里增加top_k, 也是为了让模型的检索数量也做到cache；比如新的搜索要求query检索10个，那么就会触发新的检索
    h = hashlib.md5(f"{query}|{top_k}".encode()).hexdigest()
    return f"web_search:{h}"


# ---------------- Providers ----------------
def _ddg(query: str, top_k: int, use_proxy: bool) -> list[dict]:
    """DDG：多 backend/region 轮换重试。

    ⚡ 延迟收敛（本次性能优化）：重试次数与退避间隔改为可配置
    （见 configs/config.py 里 DDG_* 的实测数据与推算）。要点：
      * 最后一次尝试**不 sleep** —— 若在循环末尾无条件退避，
        即使已经没有下一次重试了，白等 1~2.5s；
      * 退避区间收敛到 0.3~1.0s，避免退避本身成为延迟大头。
    """
    proxy = _proxy(use_proxy)
    backends, regions = config.DDG_BACKENDS, config.DDG_REGIONS
    last_err = None
    retries = max(int(config.DDG_MAX_RETRIES), 1)
    for i in range(retries):
        backend = backends[i % len(backends)]
        region = random.choice(regions)
        kwargs = {"timeout": config.DDG_TIMEOUT, **({"proxy": proxy} if proxy else {})}
        try:
            with DDGS(**kwargs) as ddgs:
                raw = list(ddgs.text(
                    query, max_results=top_k,
                    safesearch="moderate", region=region, backend=backend,
                ))
            if raw:
                return raw
            _log(f"DDG 空结果 backend={backend} region={region}，重试...")
        except Exception as e:
            last_err = e
            _log(f"DDG 失败 backend={backend}: {e}")
        # 只有"还会再试一次"时才退避；最后一轮直接返回，别白等。
        if i < retries - 1:
            time.sleep(
                config.DDG_RETRY_BACKOFF_MIN
                + random.random()
                * max(config.DDG_RETRY_BACKOFF_MAX - config.DDG_RETRY_BACKOFF_MIN, 0.0)
            )
    if last_err:
        _log(f"DDG 最终失败: {last_err}")
    return []


def _http_post(url: str, *, json=None, headers=None, use_proxy=False, timeout=8):
    """统一的 POST 调用，失败返回 None。"""
    if requests is None:
        return None
    try:
        r = requests.post(
            url, json=json, headers=headers,
            timeout=timeout, proxies=_proxies(use_proxy),
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        _log(f"POST {url} 失败: {e}")
        return None


def _tavily(query: str, top_k: int, use_proxy: bool) -> list[dict]:
    if not config.TAVILY_API_KEY:
        return []
    data = _http_post(
        "https://api.tavily.com/search",
        json={
            "api_key": config.TAVILY_API_KEY,
            # ⚠️ 必须截断：Tavily 硬性拒绝超过 1500 字的 query。
            #
            # 【实测复现】GAIA-008（2062 字的长谜题）稳定触发：
            #     400 {"detail":{"error":"Query is too long.
            #                            Max query length is 1500 characters."}}
            #   截到 300 字 → 200 OK。折叠空白无效（不是格式问题，纯长度）。
            #
            # 【为什么这个失败比它看起来更贵】
            # 400 不会就地返回空、也不会重试 —— 它让整条 provider 链
            # **降级到 DDG**，而 DDG 是链路里最慢最不稳的一环
            # （正是把 Tavily 放在它前面的原因，见 web_search 的说明）。
            # 同一份日志里紧接着就是：
            #     [searcher] 尝试 DDG...
            #     [retriever] ⏱️ L4 web 兜底超预算 8.0s+1.5s 宽限，放弃联网
            #     [searcher] DDG 命中 4 条      ← 结果回来了，但已经没人要了
            # DDG 确实搜到了 4 条，可它返回时 L4 早已判超时把证据丢了。
            # 也就是说：**一个参数校验错误，最终表现为"这一跳没有联网证据"**，
            # 而日志里两条告警看起来毫无关联。
            #
            # 【为什么截断而不是跳过 Tavily】
            # 前 1500 字通常已包含问题主干（长题干的尾部多是补充说明），
            # 截断后仍是一次有效检索；跳过则直接放弃最快的 provider。
            # 检索引擎本身也只会用 query 的前若干词做匹配。
            #
            # 【为什么不在 web_search 入口统一截】
            # 1500 是 **Tavily 独有**的限制，DDG/Serper/Bing 各不相同。
            # 在入口截会让其它 provider 也损失信息，属于把一家的约束
            # 强加给所有人。
            "query": query[:TAVILY_MAX_QUERY_CHARS],
            "max_results": top_k, "search_depth": "basic",
        },
        use_proxy=use_proxy,
    )
    if not data:
        return []
    return [
        {"title": it.get("title", ""), "href": it.get("url", ""), "body": it.get("content", "")}
        for it in (data.get("results") or [])[:top_k]
    ]


def _iqs(query: str, top_k: int, use_proxy: bool) -> list[dict]:
    """阿里云 IQS UnifiedSearch（搜文）。

    文档：https://help.aliyun.com/zh/document_detail/2883041.html

    ══════════════════════════════════════════════════════════════════
    为什么专门接这一家：它能在**一次请求里同时返回正文**
    ══════════════════════════════════════════════════════════════════
    本项目 L4 原本是两段串行：
        ① web_search 拿 snippet（约 150 字）
        ② rag/fetcher.py 再逐个 URL 抓取正文并抽取（L4_FETCH_TIMEOUT）
    第 ② 段是纯粹的额外延迟，还要承担目标站点反爬、超时、编码错乱的风险。
    而 BCZ 150 题评测已经证明「每跳只拿到 snippet」正是准确率上不去的
    直接原因（见 rag/config.py 里 L4_FETCH_PAGE 那段注释）。

    IQS 开启 `contents.mainText` 后直接返回最长 3000 字符的正文
    （官方称召回率 >98%），等于把两跳合并成一跳。这里把它填进
    `body` 字段，下游 `web_search` 的标准化逻辑会原样带进 snippet ——
    也就是说**无需改动 retriever/fetcher 任何一行**，正文就已经进了证据。

    ⚠️ 关于 numResults 的类型：官方参数表把 advancedParams 标注为
    map<string, string>，示例里写的是 "numResults": "5"（字符串）。
    这里显式 str() 转换，不要图省事直接传 int —— 服务端按字符串解析，
    传 int 可能被判非法参数而整个请求 400，那属于"看起来能跑但线上偶发"
    的坑。

    错误处理：403 Retrieval.Arrears（欠费）/ 429 Throttling（限流）
    都会被 `_http_post` 记成一行日志并返回 None，进而降级到下一个
    provider。这里刻意不做重试 —— IQS 的限流是按账号配额算的，
    立刻重试只会继续撞墙，把预算浪费在必然失败的请求上，
    不如让链路快速降级到 Tavily/DDG。
    """
    if not config.IQS_API_KEY:
        return []
    payload: dict = {
        # 官方限制 1~500 字符，超出直接报错，必须截断。
        # 不截到官方"建议"的 30 字符：那会丢掉 BCZ 长题干里的关键约束。
        "query": query[:config.IQS_MAX_QUERY_CHARS],
        "engineType": config.IQS_ENGINE_TYPE,
        "contents": {
            "mainText": config.IQS_RETURN_MAIN_TEXT,
            "markdownText": False,
            # summary 是**收费选项**，且我们下游本来就有蒸馏/重排，
            # 不需要它再花钱做一次摘要。
            "summary": False,
            # rerankScore 默认就是 true，显式写出来是为了表明
            # "我们依赖它的排序"：下面直接按返回顺序取前 top_k。
            "rerankScore": True,
        },
        "advancedParams": {"numResults": str(top_k)},
    }
    data = _http_post(
        config.IQS_ENDPOINT,
        json=payload,
        headers={
            "Authorization": f"Bearer {config.IQS_API_KEY}",
            "Content-Type": "application/json",
        },
        use_proxy=use_proxy,
        timeout=config.IQS_TIMEOUT,
    )
    if not data:
        return []
    out: list[dict] = []
    for it in (data.get("pageItems") or [])[:top_k]:
        # 正文优先、snippet 兜底。
        # mainText 可空（未开启该选项、或该页解析失败时为 null），
        # 所以这里必须保留 snippet 兜底 —— 只取 mainText 会让解析失败的
        # 页面变成一条空证据，白占一个融合席位。
        body = (it.get("mainText") or "").strip() or (it.get("snippet") or "")
        out.append({
            "title": it.get("title", ""),
            "href": it.get("link", ""),
            "body": body,
        })
    return out


def _serper(query: str, top_k: int, use_proxy: bool) -> list[dict]:
    if not config.SERPER_API_KEY:
        return []
    data = _http_post(
        "https://google.serper.dev/search",
        json={"q": query, "num": top_k},
        headers={"X-API-KEY": config.SERPER_API_KEY, "Content-Type": "application/json"},
        use_proxy=use_proxy,
    )
    if not data:
        return []
    return [
        {"title": it.get("title", ""), "href": it.get("link", ""), "body": it.get("snippet", "")}
        for it in (data.get("organic") or [])[:top_k]
    ]


def _bing(query: str, top_k: int, use_proxy: bool) -> list[dict]:
    """Bing HTML 兜底（无 API key，解析公开搜索页）。"""
    if requests is None or BeautifulSoup is None:
        return []
    try:
        r = requests.get(
            "https://www.bing.com/search?q=" + urllib.parse.quote(query),
            headers={"User-Agent": _UA},
            timeout=15, proxies=_proxies(use_proxy),
        )
        soup = BeautifulSoup(r.text, "html.parser")
        items = []
        for li in soup.select("li.b_algo")[:top_k]:
            a = li.select_one("h2 a")
            p = li.select_one("p")
            if a:
                items.append({
                    "title": a.get_text(strip=True),
                    "href": a.get("href", ""),
                    "body": p.get_text(strip=True) if p else "",
                })
        return items
    except Exception as e:
        _log(f"Bing 兜底失败: {e}")
        return []


# ---------------- 对外入口 ----------------
def web_search(
    query: str,
    top_k: int | None = None,
    use_cache: bool = True,
    use_proxy: bool | None = False,
) -> list[dict]:
    """执行联网搜索，返回 [{title, url, snippet}, ...]。

    检索链路（前一步无结果才走下一步）：
      0) 缓存命中 → 直接返回
      1) IQS 阿里云 UnifiedSearch（有 key）
      2) Tavily（有 key）
3) Serper（有 key）
   4) DDG
      5) DDG（关键词截断）
  6) Bing HTML 兜底

    顺序定义在下面的 `pipeline` 列表里，改那一处即可调整引擎与优先级。

    为什么 IQS 排在最前面（不只是因为它是新接的）：
        ① 它是唯一能在**同一次请求里返回正文**（mainText，3000 字符）的
           provider。其余几家只给约 150 字 snippet，拿到后还要走
 `rag/fetcher.py` 再抓一轮正文 —— 而 BCZ 150 题评测已经证明
     「每跳只拿到 snippet」是准确率上不去的直接原因。少一段串行
  抓取，等于同时省下延迟与失败率。
        ② 官方 searchTime 在 0.5~1s 量级，比 DDG 快一到两个数量级，
           放首位能压低尾延迟（与当初把 Tavily 提到 DDG 前面同理）。
   ③ 它对中文 query 的召回明显强于 DDG，而 BrowseComp-zh 全是中文题。

    为什么 Tavily 排在 DDG 前面：
        DDG 是免 key 的，直觉上应该先试。但它也是链路里**最不稳定**
        的一环：无官方 API、限流频繁，失败时要跑完多轮 backend/region
        重试才能确认——即使已把超时收敛到 8s×2 次，最坏也要先白等
        十几秒才轮到下一个 provider。Tavily 有稳定 API，常态秒级返回，
        放在第一位能把**尾延迟**压下来。
        没配 Tavily key 时它会立即返回空、零开销地跳到 DDG，
        因此对“什么 key 都没配”的开箱场景无任何影响。
    """
    query = (query or "").strip()
    if not query:
        return []
    top_k = top_k or config.SEARCH_DEFAULT_TOP_K
    if use_proxy is None:
        use_proxy = config.DEFAULT_USE_PROXY

    # 0) 缓存
    ck = _cache_key(query, top_k)
    if use_cache and _cache is not None:
        cached = _cache.get(ck)
        if cached:
            _log(f"缓存命中: {query!r}")
            return cached

    # 1~6) 按顺序尝试 provider；每项是 (label, fn, query)
  #
    # ⚠️ 这个列表就是**引擎选择与优先级的唯一入口**：
    #  调整顺序 = 调整优先级；注释掉一行 = 停用该引擎；
    #新增一家 = 写个 `_xxx(query, top_k, use_proxy) -> list[dict]` 再插进来。
    # 所有 provider 共同遵守「没配 key 就立刻返回 []」这条约定，
    # 因此未配置的引擎是**零开销跳过**，这里不需要加任何 if 判断。
    short = shorten_query(query)
    pipeline = [
        ("IQS",        _iqs,    query),
        ("Tavily",     _tavily, query),
        ("Serper",     _serper, query),
        ("DDG",        _ddg,    query),
        ("DDG-short",  _ddg,    short) if short != query else None,
        ("Bing",       _bing,   query),
    ]
    raw: list[dict] = []
    for step in pipeline:
        if step is None:
            continue
        label, fn, q = step
        _log(f"尝试 {label}...")
        raw = fn(q, top_k, use_proxy)
        if raw:
            _log(f"{label} 命中 {len(raw)} 条")
            break

    results = [
        {
            "title":   r.get("title", ""),
            "url":     r.get("href") or r.get("url", ""),
            "snippet": r.get("body") or r.get("snippet", ""),
        }
        for r in raw
    ]

    if use_cache and _cache is not None and results:
        _cache.set(ck, results, expire=config.SEARCH_CACHE_TTL)
    return results


def format_results(results: list[dict]) -> str:
    """把检索结果格式化成可读文本，喂给主控 LLM。"""
    if not results:
        return "(无搜索结果)"
    return "\n\n".join(
        f"[{i}] {r['title']}\nURL: {r['url']}\n摘要: {r['snippet']}"
        for i, r in enumerate(results, 1)
    )


def clear_cache() -> int:
    """清空检索缓存，返回删除条数。"""
    if _cache is None:
        return 0
    n = len(_cache)
    _cache.clear()
    return n
