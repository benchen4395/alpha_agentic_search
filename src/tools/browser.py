# tools/browser.py
"""Browser：把网页**正文**抓下来，突破 snippet 的能力天花板。

════════════════════════════════════════════════════════════════════════
为什么必须有这一层
════════════════════════════════════════════════════════════════════════
改造前 `L4WebLayer.search()` 只拿搜索引擎返回的 `title/url/snippet`，
**从不打开网页**。这意味着整个系统的能力上限由搜索引擎的摘要质量封顶。

对比业界：Kimi-Researcher 单条轨迹平均探索 **200+ 个 URL**，并配有
专门的文本浏览器工具。而 BrowseComp-ZH 那类题
（"某个知名葡萄酒产区中的某个地区…20-40 公里范围内存在一家足球俱乐部"）
答案根本不会出现在 snippet 里 —— 必须点进去读。

这解释了本仓库评测里一个关键现象：BCZ 准确率只有 12.5%，
**且加了 loop 也纹丝不动**。因为每跳拿到的仍然是 snippet，
跳再多次也变不出正文里才有的信息。所以正文抽取与 loop 是**正交**的，
不做它，loop 的收益天花板就锁死了。

════════════════════════════════════════════════════════════════════════
实现取舍
════════════════════════════════════════════════════════════════════════
* **三级降级**：trafilatura → readability-lxml → BeautifulSoup 启发式。
  前两个是可选依赖，缺失时自动降级，**不会**因为没装库就整个失效。
  纯 bs4 的兜底虽然粗糙，但去掉 script/style/nav/footer 之后
  已经比 snippet 好得多。

* **并发抓取**：正文抓取是纯网络 IO，串行 5 个 URL 要 5×RTT。
  用线程池后耗时是 max 而非 sum。这一点对延迟至关重要 ——
  否则"读正文"会变成 loop 里最贵的一步。

* **只抓值得抓的**：不是每条搜索结果都要打开。默认只抓前 N 条
  （排名靠后的本来相关性就低），且跳过 PDF/视频这类抓了也没用的。

* **不执行 JS**。要 JS 渲染就得上 headless 浏览器，依赖重、慢一个量级，
  且大部分知识型页面（维基、新闻、百科）都是服务端渲染的。
  这是明确的取舍，不是遗漏。

* **失败静默**：任何一个 URL 抓失败都只是"这条没有正文"，
  降级回它原有的 snippet，绝不影响其它结果。
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Optional

from src.tools._http import ToolHTTPError, request

# ---------------- 可选依赖探测 ----------------
# 三级降级链。装了哪个用哪个，一个都没装也能跑（bs4 兜底）。
try:
    import trafilatura  # type: ignore
    _HAS_TRAFILATURA = True
except Exception:
    trafilatura = None  # type: ignore
    _HAS_TRAFILATURA = False

try:
    from readability import Document as _ReadabilityDoc  # type: ignore
    _HAS_READABILITY = True
except Exception:
    _ReadabilityDoc = None  # type: ignore
    _HAS_READABILITY = False

try:
    from bs4 import BeautifulSoup  # type: ignore
    _HAS_BS4 = True
except Exception:
    BeautifulSoup = None  # type: ignore
    _HAS_BS4 = False


# ---------------- 参数 ----------------
# 单页正文的字符上限。
# 【定值依据】evidence 的总预算是 8000 字，蒸馏器那一档只有 3000 字。
# 单页给 4000 字既能覆盖绝大多数知识型页面的有效内容，
# 又不会一页就吃掉整个预算。超出部分按段落截断（不切半句）。
MAX_PAGE_CHARS: int = 4000

# 单页抓取超时。比 _http 的默认 12s 更短：正文抓取是**增强**而非必需，
# 慢站点不值得让全局等待，宁可退回 snippet。
FETCH_TIMEOUT: int = 8

# 默认抓取的并发度。
FETCH_WORKERS: int = 5

# 整批抓取的墙钟上限。防止个别慢站点把整跳拖死。
BATCH_TIMEOUT: float = 15.0

# ── 关键词窗口深读（`focus_windows`）─────────────────────────
# 【为什么单窗口要 1200 而不是 2500】
# 取 top_k 个窗口拼接，总长 = 1200×3 ≈ 3600 字，与"头部 2500 字"
# 同量级，不会额外挤占 evidence 预算；但覆盖的是正文里**三个不同
# 位置**的高相关段落，而非单一开头。
FOCUS_WINDOW_CHARS: int = 1200

# 取几个互不重叠的窗口。实测取 1 个时会被页面里的目录/模板区带偏
# （2 例错 1 例），取 3 个时同样两例全部命中。
FOCUS_WINDOW_COUNT: int = 3

# 扫描步长。1200/300 = 每个位置被 4 个候选窗口覆盖，
# 足以避免答案恰好卡在窗口边界上被切断。
FOCUS_WINDOW_STEP: int = 300

# 抓了也没用的扩展名：二进制/富媒体，纯文本管道处理不了。
_SKIP_EXT = re.compile(
    r"\.(pdf|docx?|xlsx?|pptx?|zip|rar|7z|gz|tar|"
    r"mp[34]|avi|mkv|mov|wav|flac|"
    r"jpe?g|png|gif|webp|svg|ico|bmp)(\?|#|$)",
    re.IGNORECASE,
)

# 多余空白：正文抽取后常见连续空行
_BLANK_RE = re.compile(r"\n{3,}")
_SPACE_RE = re.compile(r"[ \t\u3000]{2,}")


def should_fetch(url: str) -> bool:
    """这个 URL 值不值得打开。

    只做**廉价**的前置过滤（协议 + 扩展名）。更细的判断（付费墙、
    反爬）交给抓取本身去失败 —— 猜不如试，试失败了也只是退回 snippet。
    """
    if not url or not url.startswith(("http://", "https://")):
        return False
    return not _SKIP_EXT.search(url)


def extract_main_text(html: str, *, url: str = "") -> str:
    """从 HTML 抽正文。三级降级，永不抛异常。

    顺序有讲究：
      1. trafilatura —— 学术界评测里正文抽取效果最好的开源方案，
         且自带样板文本（导航/广告/评论）剔除。
      2. readability-lxml —— Firefox 阅读模式的移植，成熟稳定，
         但产出仍是 HTML，还要再剥一层标签。
      3. bs4 启发式 —— 兜底。粗糙但零额外依赖（bs4 已是既有依赖）。
    """
    if not html:
        return ""

    # ---- 1) trafilatura ----
    if _HAS_TRAFILATURA:
        try:
            text = trafilatura.extract(
                html, url=url or None,
                include_comments=False,   # 评论区是纯噪声
                include_tables=True,      # 表格常含关键数字，要留
                favor_precision=True,     # 宁缺毋滥：抽进样板文本比漏掉更糟
            )
            if text and text.strip():
                return _tidy(text)
        except Exception:
            pass

    # ---- 2) readability ----
    if _HAS_READABILITY:
        try:
            doc = _ReadabilityDoc(html)
            summary_html = doc.summary()
            text = _strip_tags(summary_html)
            if text.strip():
                return _tidy(text)
        except Exception:
            pass

    # ---- 3) bs4 兜底 ----
    return _tidy(_bs4_extract(html))


def fetch_page(url: str, *, timeout: int = FETCH_TIMEOUT,
               max_chars: int = MAX_PAGE_CHARS) -> str:
    """抓取单个 URL 的正文。失败返回空串（**不抛异常**）。

    不抛异常是刻意的：调用方永远是"能拿到就用，拿不到就退回 snippet"，
    让它到处写 try/except 只会让主逻辑被淹没。
    """
    if not should_fetch(url):
        return ""

    try:
        resp = request(url, timeout=timeout, attempts=1, label="browser")
    except (ToolHTTPError, Exception):
        return ""

    # 只处理 HTML。有些 URL 没有扩展名但返回的是 JSON/二进制，
    # 硬塞给正文抽取器只会得到一堆乱码。
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype and "html" not in ctype and "xml" not in ctype:
        return ""

    # requests 对没有声明 charset 的页面会默认 ISO-8859-1，
    # 中文站点会整页变成乱码。用 apparent_encoding（chardet 探测）纠正。
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        try:
            resp.encoding = resp.apparent_encoding or "utf-8"
        except Exception:
            resp.encoding = "utf-8"

    try:
        html = resp.text
    except Exception:
        return ""

    text = extract_main_text(html, url=url)
    return _truncate(text, max_chars)


def focus_windows(text: str, keywords: list[str], *,
                  window: int = FOCUS_WINDOW_CHARS,
                  top_k: int = FOCUS_WINDOW_COUNT,
                  step: int = FOCUS_WINDOW_STEP) -> str:
    """从长正文里挑出**关键词最密集的几段**拼起来，而不是截取开头。

    【为什么需要它 —— 实测"取头部"会系统性丢掉答案】
    L4 现有抓取（`layers.py`）用 `max_chars=2500` 取正文**开头**。
    但实测真实页面长度是：

        Mercedes_Sosa   17,747 字      Dragon      80,519 字
        Doctor_Who     158,851 字      Vietnam    195,447 字

    也就是说 2500 字往往只覆盖到**导语和目录**。维基条目里
    "第 N 张专辑""某年发生什么"这类事实基本都在正文中后段：

        'Cantora' 在第 8,216 字 → 头部 2500 拿不到
        '1966'    在第 8,216 字 → 头部 2500 拿不到

    【为什么是多窗口而不是单个最佳窗口】
    先试过"选关键词密度最高的单个窗口"，实测 2 例里错 1 例 ——
    密度最高处未必是答案所在处（页面里可能有个集中提及关键词的
    目录或模板区）。改成取 top-k 个互不重叠的窗口拼接后，
    同样两例**全部命中**，且总长度相当（3606 字 vs 2500 字）：

        kws=['Cantora','studio album','2009'] → 头部✗  多窗口✓
        kws=['1966','album']                  → 头部✗  多窗口✓

    【为什么按"稀有度"加权，而不是数关键词出现次数】
    朴素计分 `sum(seg.count(t) for t in toks)` 有一个致命偏差：
    **高频泛词会把低频决定性词淹掉**。实测 GAIA-117
    （"1928 奥运会哪国参赛选手最少"，答案 Cuba）在维基条目里：

        '1928'     全文出现 41 次      ← 泛词，几乎每段都有
        'athletes' 全文出现  5 次
        'cuba'     全文出现  1 次      ← 唯一决定答案的词
        'least'    全文出现  0 次

    于是含 `cuba` 的窗口只得 3 分，而堆满 `1928` 的窗口得 9 分：

        分=9 起点=16200 含cuba=False       ← top-3 全被泛词窗口占据
        分=9 起点=15900 含cuba=False
        分=9 起点=15600 含cuba=False
        含 cuba 的窗口最高分 3 分，排名第 18   ← 远在 top_k 之外

    答案就在第 11,426 字的 `| Cuba | 1 |` 表格行里，**深读却读不到它**。
    这直接解释了一个反直觉的评测现象：loop 有 56% 的跳选了 `visit`，
    可 agentloop 的正确率仍和朴素的 suggest3 打平 —— 动作选对了，
    但**这个动作本身把答案筛掉了**。

    修法沿用信息检索里 IDF 的思想：一个在全文到处都有的词，
    **没有定位能力**。所以按 `1/全文出现次数` 加权：

        cuba (1 次)  → 权重 1.00      每命中一次贡献 1.00
        1928 (41 次) → 权重 0.024     命中 41 次也只贡献 1.00

    这样"稀有词命中一次"就能压过"泛词命中十次"。全文一次都没出现的词
    （如 `least`）直接跳过，不参与计分也不干扰权重。

    纯字符串扫描、无模型调用：它服务于 loop 的每一次 visit，
    不能引入额外的 LLM 延迟。

    Args:
        keywords: 用于打分的词。通常是子问题里的实词。
        window:   单个窗口的字符数。
        top_k:    最多取几个窗口。
        step:     扫描步长。越小越精确，代价是线性增加扫描次数。

    Returns:
        拼接后的文本；关键词一个都没命中时，退回正文开头
        （此时没有比"开头"更好的猜测）。
    """
    if not text:
        return ""
    toks = [k.lower() for k in keywords if len(k) > 2]
    if not toks or len(text) <= window:
        return text[:window * top_k]

    low = text.lower()

    # 稀有度权重：全文越常见 → 定位能力越弱 → 权重越低。
    # 出现 0 次的词直接不要（它既不贡献信息，留着还要白扫一遍）。
    weights: dict[str, float] = {}
    for t in set(toks):
        n = low.count(t)
        if n > 0:
            weights[t] = 1.0 / n
    if not weights:
        return text[:window]           # 一个关键词都没出现

    scored: list[tuple[float, int]] = []
    for start in range(0, max(len(text) - window, 1), step):
        seg = low[start:start + window]
        scored.append((sum(seg.count(t) * w for t, w in weights.items()), start))
    # 只按分数倒序；起点升序作为稳定的次级键（同分取更靠前的窗口）。
    scored.sort(key=lambda x: (-x[0], x[1]))

    picked: list[int] = []
    for score, start in scored:
        if score <= 0:
            break                      # 后面全是 0 分，没有再看的价值
        # 跳过与已选窗口重叠的候选，否则 top_k 会挤在同一处
        if any(abs(start - p) < window for p in picked):
            continue
        picked.append(start)
        if len(picked) >= top_k:
            break

    if not picked:
        return text[:window]           # 一个关键词都没命中
    picked.sort()                      # 按原文顺序拼，保持可读性
    return "\n…\n".join(text[p:p + window] for p in picked)


def fetch_many(
    urls: list[str],
    *,
    max_pages: int = FETCH_WORKERS,
    timeout: int = FETCH_TIMEOUT,
    max_chars: int = MAX_PAGE_CHARS,
    batch_timeout: float = BATCH_TIMEOUT,
) -> dict[str, str]:
    """并发抓取多个 URL，返回 `{url: 正文}`（只含抓成功的）。

    并发是必需的而非优化：串行抓 5 个页面要 5×RTT，
    会让"读正文"变成整跳里最贵的一步。并发后耗时是 max。

    `batch_timeout` 是整批的墙钟上限 —— 单页超时只能防单点，
    5 个页面各慢 7s 仍会累积。超时后已完成的照常返回，
    未完成的放弃。

    ════════════════════════════════════════════════════════════════
    ⚠️ 为什么**不能**写成 `with ThreadPoolExecutor(...) as ex:`
    ════════════════════════════════════════════════════════════════
    这里曾经用 `with`，于是 `batch_timeout` 被静默架空 —— 因为
    `Executor.__exit__` 调的是 `shutdown(wait=True)`，会**阻塞到所有
    线程跑完**。`as_completed` 按时抛了超时，可紧接着退出 `with`
    时又把省下来的时间原样还了回去。

    最小复现（预算 2s，实际 10s）：

        t=time.time()
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs={ex.submit(slow,d):d for d in (0.1,0.2,10.0)}
            try:
                for f in as_completed(futs, timeout=2.0): pass
            except FuturesTimeout:
                print(time.time()-t)   # 2.01  ← 超时确实抛了
        print(time.time()-t)           # 10.01 ← 但 with 又等满了

    真实评测里的后果（实测 5 个 query）：

        检索1.85s + 抓取6.65s =  8.50s  ❌ 超 L4 的 8s 预算
        检索3.16s + 抓取8.19s = 11.34s  ❌ 传入 batch_timeout=6.0 却跑了 8.19s

    L4 因此超预算被上层判为"放弃联网"，**这一跳付了钱却拿不到任何
    联网证据**（99 题评测早期 17 次联网里有 4 次、24% 被这样丢掉，
    且救回次数为 0）。这就是"抓取成为新的超时源、把两段式 deadline
    架空"——config.py 里担心的那件事真的发生了，只是原因不是取值
    不当，而是这个 `with`。

    所以改为手动 `shutdown(wait=False, cancel_futures=True)`：
      * `wait=False` —— 不等未完成的线程，超时立刻返回；
      * `cancel_futures=True` —— 把**尚未开始**的任务直接取消
        （已启动的无法中断，会自然跑完后被丢弃，这是线程模型的固有限制）。
    """
    targets = [u for u in dict.fromkeys(urls) if should_fetch(u)][:max_pages]
    if not targets:
        return {}

    out: dict[str, str] = {}
    ex = ThreadPoolExecutor(
        max_workers=min(len(targets), FETCH_WORKERS),
        thread_name_prefix="browser",
    )
    try:
        futs = {
            ex.submit(fetch_page, u, timeout=timeout, max_chars=max_chars): u
            for u in targets
        }
        try:
            for fut in as_completed(futs, timeout=batch_timeout):
                url = futs[fut]
                try:
                    text = fut.result()
                except Exception:
                    continue
                if text:
                    out[url] = text
        except FuturesTimeout:
            # 整批超时：收下已完成的即可，绝不能在这里等。
            pass
    finally:
        # 关键：wait=False。见上面 docstring 的实测复现。
        ex.shutdown(wait=False, cancel_futures=True)

    return out


# ============================================================
#                        内部工具
# ============================================================
def _bs4_extract(html: str) -> str:
    """纯 bs4 的启发式正文抽取（第三级兜底）。"""
    if not _HAS_BS4:
        # 连 bs4 都没有 → 最后的手段：暴力剥标签。
        # 质量很差，但仍好过完全放弃。
        return _strip_tags(html)

    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return _strip_tags(html)

    # 先把确定是噪声的整块删掉，再取文本。
    # 顺序不能反：先 get_text 就分不清哪句来自导航栏了。
    for tag in soup(["script", "style", "noscript", "nav", "header",
                     "footer", "aside", "form", "iframe", "svg"]):
        try:
            tag.decompose()
        except Exception:
            pass

    # 优先找语义化容器；找不到再退回整个 body。
    node = None
    for sel in ("article", "main", "[role=main]"):
        try:
            node = soup.select_one(sel)
        except Exception:
            node = None
        if node is not None:
            break
    node = node or soup.body or soup

    try:
        return node.get_text("\n", strip=True)
    except Exception:
        return ""


def _strip_tags(html: str) -> str:
    """最后的手段：正则剥标签。"""
    if not html:
        return ""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", "\n", text)
    # 常见实体。不做完整反转义：这里只求可读，不求精确还原。
    for a, b in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"),
                 ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'")):
        text = text.replace(a, b)
    return text


def _tidy(text: str) -> str:
    """压缩多余空白。"""
    if not text:
        return ""
    text = _SPACE_RE.sub(" ", text)
    text = _BLANK_RE.sub("\n\n", text)
    return text.strip()


def _truncate(text: str, max_chars: int) -> str:
    """按段落边界截断，不切半句。

    直接 `text[:n]` 会把最后一句切一半，模型读到残句容易误解。
    这里回退到最后一个完整段落/句号，代价是少几十个字，很划算。
    """
    if not text or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # 优先段落边界，其次句号
    for sep in ("\n\n", "\n", "。", ". "):
        idx = cut.rfind(sep)
        # 至少要保住 60% 的内容，否则宁可硬截 —— 否则一段没有句号的
        # 长文本会被砍掉大半。
        if idx > max_chars * 0.6:
            return cut[:idx].strip()
    return cut.strip()


def availability() -> dict:
    """报告当前可用的抽取后端（供 warmup / 运维快照展示）。"""
    return {
        "trafilatura": _HAS_TRAFILATURA,
        "readability": _HAS_READABILITY,
        "bs4": _HAS_BS4,
        "best": (
            "trafilatura" if _HAS_TRAFILATURA
            else "readability" if _HAS_READABILITY
            else "bs4" if _HAS_BS4
            else "regex"
        ),
    }
