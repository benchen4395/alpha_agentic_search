# llm_client.py
"""统一的 LLM 调用封装（支持非流式 / 流式）。

对外四个函数：
    chat(stage, messages, **ov)         → str              # 非流式多轮
    complete(stage, prompt, **ov)       → str              # 非流式单轮
    stream_chat(stage, messages, **ov)  → Iterator[str]    # 流式多轮，逐 token yield
    stream_complete(stage, prompt, **ov)→ Iterator[str]    # 流式单轮

另外提供预热入口（消除本地模型冷加载毛刺）：
    warmup_stage(stage)                 → float | None    # 单个 stage
    warmup_all()                        → dict            # 所有本地 stage

════════════════════════════════════════════════════════════════════════
ollama keep_alive 透传 + 启动预热
════════════════════════════════════════════════════════════════════════
【问题】用户实测「首次工具路由 23s，第二次 3.8s」。本机复测同一 query
连续 3 次：5129ms → 607ms → 558ms，且 `/api/ps` 显示无模型驻留。
结论：这**不是** prompt 或网络问题，纯粹是 ollama 的模型冷加载
（4.3GB 权重 mmap + KV cache 分配 + kernel 预热）。

【解法】两件事同时做，缺一不可：
  1. `keep_alive=-1`（models_config.OLLAMA_KEEP_ALIVE）→ 模型常驻，
     不再因空闲 5 分钟被卸载；
  2. `warmup_all()` 在进程 ready 前打一次 dummy 请求，把加载成本
     提前到"用户还没开始提问"的时刻。

这与 RAG 侧已有的 `LayeredRetriever.warmup()` 是完全对称的设计 ——
之前只预热了 embedding/FAISS/KG，**唯独漏了 LLM**，而 LLM 恰恰是
本机上最大的那块冷启动成本。
"""
from __future__ import annotations

import os
import random
import threading
import time
from typing import Any, Iterator

from src.configs.models_config import (
    LLM_MAX_RETRIES, LLM_STREAM_TIMEOUT_SEC, LLM_TIMEOUT_SEC,
    CURB_RETRY, CURB_RETRY_HINT,
    OLLAMA_KEEP_ALIVE, REASONING_SALVAGE_CHARS, REASONING_SALVAGE_HINT,
    REASONING_SALVAGE_MAX_TOKENS, RECOVER_FROM_REASONING,
    get_stage_config, local_stages,
)
from src.core import fault_injection as _fault_inject

# ════════════════════════════════════════════════════════════════════════
# 速率限制治理（RPM 节流 + 429 重试）
# ════════════════════════════════════════════════════════════════════════
# 【为什么必须有】共享网关（如 TokenVerse）按 **account 级 RPM** 限流，
# 不是按模型。实测：10 并发打 40 条最小请求 → **30 成功 / 10 个 429**，
# 错误体明确写着「当前 30 次/分钟，限制 30 次/分钟」。
#
# 【不处理会怎样 —— 这是本仓库最贵的一课】
# `evals/run_multihop_eval.py` 的异常分支会把失败写成 `err` 行、
# `ok=False`。而 429 **不是"答错"，是"没算出来"**。把它混进分母会：
#   ① 直接压低准确率，且压低幅度与并发/时段相关 → 跨模型不可比；
#   ② **把轮间 σ 压低而不是抬高** → MDE 虚低 → 读出假显著。
# v16 报表就是这么废掉的：28/360 次 502 让 agentloop 的 σ 从 5.8pp
# 看起来只有 1.0pp，MDE 虚低到 3.8pp。
#
# 更危险的是它**不是随机噪声**：`agentloop` 每题要 7 次 LLM 调用，
# `baseline` 只要 1 次。同一个 RPM 天花板下，loop 臂撞 429 的概率
# 是 baseline 的 7 倍 —— 这会**系统性地**让 loop 看起来更差，
# 恰好与我们要检验的结论同方向。不修就等于预先写好了结论。
#
# 【解法】两层：
#   1. 进程内全局令牌节流（_RateLimiter）—— 主动把请求压在上限之下；
#   2. 遇到 429 仍指数退避重试（_is_rate_limit_error）—— 兜住节流
#      算不准的情况（比如同账号其他进程也在跑）。
# 两层都做满之后，429 应当**不出现在结果文件里**，而不是被记成答错。
LLM_RPM_LIMIT: int = int(os.getenv("LLM_RPM_LIMIT", "0"))   # 0 = 不节流
LLM_RATE_RETRIES: int = int(os.getenv("LLM_RATE_RETRIES", "8"))
LLM_RATE_BACKOFF_BASE: float = float(os.getenv("LLM_RATE_BACKOFF_BASE", "4.0"))
LLM_RATE_BACKOFF_MAX: float = float(os.getenv("LLM_RATE_BACKOFF_MAX", "90.0"))


class _RateLimiter:
    """进程内全局 RPM 节流器（滑动窗口）。

    所有 stage 共用一个实例 —— 因为网关是按 **account** 限流的，
    按 stage 各自限流起不到作用（5 个 stage 各限 30 就是 150）。

    `limit<=0` 时完全退化成无操作，不影响默认行为。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stamps: list[float] = []

    def acquire(self, limit: int) -> None:
        if limit <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                # 只保留 60s 窗口内的时间戳
                self._stamps = [t for t in self._stamps if now - t < 60.0]
                if len(self._stamps) < limit:
                    self._stamps.append(now)
                    return
                # 窗口满了：等最老那条滑出去
                wait = 60.0 - (now - self._stamps[0]) + 0.05
            time.sleep(max(wait, 0.05))


_RATE_LIMITER = _RateLimiter()


def _is_rate_limit_error(e: Exception) -> bool:
    """判断异常是否为速率限制（429）。

    不依赖 openai SDK 的具体异常类型：不同版本的类名/层级不一致，
    而网关也可能把 429 包在 APIStatusError 里。用 status_code 优先、
    字符串兜底，是最稳的判法。
    """
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    if code in (429, "429"):
        return True
    s = str(e)
    return "429" in s or "频率过高" in s or "rate limit" in s.lower()


def _call_with_rate_retry(fn, *, what: str = "llm"):
    """执行 `fn()`，遇 429 时指数退避重试。

    ⚠️ 只对**速率限制**重试。其它错误（404 模型不存在、403 无权限、
    余额不足）立即抛出 —— 它们不会自愈，重试只是浪费墙钟，而且会
    推迟熔断，让评测在故障状态下继续产出假数据。
    """
    delay = LLM_RATE_BACKOFF_BASE
    for attempt in range(LLM_RATE_RETRIES + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not _is_rate_limit_error(e) or attempt >= LLM_RATE_RETRIES:
                raise
            # 抖动：多个线程同时撞限流时，固定退避会让它们继续同步重试
            sleep_s = min(delay, LLM_RATE_BACKOFF_MAX) * (1 + random.random() * 0.3)
            print(f"[llm] ⏳ 429 限流，{sleep_s:.1f}s 后重试 "
                  f"({attempt + 1}/{LLM_RATE_RETRIES}) [{what}]", flush=True)
            time.sleep(sleep_s)
            delay *= 2
    raise RuntimeError("unreachable")


def _coerce_keep_alive(v: Any) -> Any:
    """把 keep_alive 规范成 ollama 能接受的类型。

    ⚠️ 这是实测踩到的坑（端到端验证时才暴露）：
        ollama._types.ResponseError: time: missing unit in duration "-1"

    ollama 的 `keep_alive` 接受两种形式：
      * **整数** → 秒数；`-1` 表示永不卸载（这就是我们要的）
      * **带单位的字符串** → "5m" / "30s" / "1h"
    而配置来自环境变量，天然是**字符串**。直接把 `"-1"` 发过去，
    服务端会当"缺单位的 duration"解析 → HTTP 400，整个 router 阶段全挂。

    所以这里做一次显式转换：纯数字（含负号）的字符串 → int，
    带单位的字符串原样保留。
    """
    if isinstance(v, str):
        s = v.strip()
        # 允许 "-1" / "0" / "300" 这类纯秒数写法
        if s.lstrip("-").isdigit():
            return int(s)
        return s
    return v


def _with_keep_alive(extra: dict[str, Any]) -> dict[str, Any]:
    """给 ollama 请求补上 `keep_alive`，让模型常驻内存。

    为什么放在这里而不是写进 STAGES["extra"]：
      * `keep_alive` 是**部署策略**（跟机器内存有关），不是模型能力参数，
        不该和 temperature / think 混在同一份模型配置里；
      * 集中在一处注入，新增 stage 时不会漏配；
      * 调用方仍可通过 `extra={"keep_alive": "10m"}` 显式覆盖 ——
        这里用 setdefault，尊重显式传入的值。
    """
    out = dict(extra or {})
    out.setdefault("keep_alive", OLLAMA_KEEP_ALIVE)
    # 无论值来自配置还是调用方，都统一走一次类型规范化
    out["keep_alive"] = _coerce_keep_alive(out["keep_alive"])
    return out


def _ollama_kwargs(
    model: str,
    messages: list[dict],
    temperature: float,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """组装 ollama `client.chat()` 的关键字参数。

    ⚠️ 这里必须**深合并 `options`**，不能用 `kwargs.update(extra)` 直接覆盖。
    踩过的坑：`options` 里既有本函数注入的 `temperature`，也可能有调用方
    通过 `extra={"options": {"num_predict": 1}}` 传进来的采样参数
    （预热就是这么用的）。浅 update 会让**整个 options 字典被替换掉**，
    temperature 静默丢失 —— 路由 stage 的 temperature=0.0（要确定性）
    会被打回模型默认值 0.8，路由结果开始随机抖动，而且没有任何报错。
    """
    ex = _with_keep_alive(extra)
    # 先取出调用方的 options（如果有），与我们的 temperature 合并
    caller_options = dict(ex.pop("options", None) or {})
    options: dict[str, Any] = {"temperature": temperature}
    options.update(caller_options)      # 调用方显式传的优先

    # OpenAI 平铺字段 → ollama 的 options 容器。
    #
    # ⚠️ 这是 `_openai_safe_extra()` 的**镜像**：那边把 ollama 专属字段
    # （think/keep_alive/options）从发往 OpenAI 的请求里剔掉，这边把
    # OpenAI 专属字段翻译成 ollama 认得的形式。缺了这一半，
    # 「同一份评测配置切 provider」就只能单向工作。
    #
    # 实测踩到：评测脚本统一设 `extra={"max_tokens": 4000}`，切到本地
    # ollama 后第一次调用就
    #     TypeError: Client.chat() got an unexpected keyword argument 'max_tokens'
    # 而这**恰好发生在复现论文关键数据点的那次跑批上**。
    #
    # 不做静默丢弃而是翻译：丢掉 max_tokens 会让本地模型按默认长度
    # 生成，与远端模型的 4000 预算不可比 —— 跨模型对比里混进一个
    # 与模型无关的变量，正是这轮反复栽跟头的地方。
    _OPENAI_TO_OLLAMA = {
        "max_tokens": "num_predict",
        "top_p": "top_p",
        "stop": "stop",
        "seed": "seed",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
    }
    for src_key, dst_key in _OPENAI_TO_OLLAMA.items():
        if src_key in ex:
            val = ex.pop(src_key)
            options.setdefault(dst_key, val)   # 已显式给过 options 的不覆盖

    return {
        "model": model,
        "messages": messages,
        "options": options,
        **ex,
    }


def _openai_safe_extra(extra: dict[str, Any]) -> dict[str, Any]:
    """剔除 ollama 私有参数，只保留 OpenAI 兼容端点认得的字段。

    ⚠️ 这是实测踩到的坑（把某个 stage 从 ollama 切到远端时暴露）：
        TypeError: Completions.create() got an unexpected keyword argument 'think'

    成因是配置与 provider 的**耦合**：`extra={"think": False}` 是给
    ollama/qwen3 关思考模式用的，只要把该 stage 的 provider 改成
    openai，这个字段就会被 `**extra` 原样展开进 `create()`，直接 TypeError。

    为什么必须在这里做「白名单过滤」，而不是让使用者改配置：
      * 切 provider 时**只应该改 provider/model/base_url**，不该被迫
        记住"顺手把 extra 里的 ollama 专属字段删掉"——这种隐式约定
        一定会被忘掉，而报错信息（unexpected keyword argument）离
        真正的原因（配置里有个 ollama 专属字段）非常远，很难排查；
      * 反向已经处理过了：`_call_openai` 特意不注入 keep_alive（见下），
        这里只是把同一个原则补齐到"配置里带过来的字段"。

    采用**黑名单**而不是白名单：OpenAI 生态字段很多且在演进
    （max_tokens / top_p / response_format / tools / reasoning_effort …），
    白名单会把合法字段误杀。而 ollama 私有字段是可枚举的小集合。
    """
    dropped = {k: v for k, v in (extra or {}).items() if k in _OLLAMA_ONLY_KEYS}
    if dropped:
        print(f"[llm_client] ℹ️ openai provider 已忽略 ollama 专属参数 "
              f"{sorted(dropped)}（若需生效请改用 ollama provider）")
    return {k: v for k, v in (extra or {}).items() if k not in _OLLAMA_ONLY_KEYS}


# ollama 私有的顶层/专属字段：出现在 OpenAI 兼容请求里会 TypeError 或 400。
#   think      → qwen3 思考模式开关（ollama 扩展）
#   keep_alive → 模型驻留时长（ollama 部署参数）
#   options    → ollama 的采样参数容器（OpenAI 用平铺字段）
_OLLAMA_ONLY_KEYS: frozenset[str] = frozenset({"think", "keep_alive", "options"})


# ════════════════════════════════════════════════════════════════════════
# 不接受自定义 temperature 的模型
# ════════════════════════════════════════════════════════════════════════
# 【踩坑记录 —— 同一个 400 连吃两次，共 831 行垃圾产出】
#
# 第一次：claude-opus-5，31 行全故障
#     400 `temperature` is deprecated for this model.
# 第二次：gpt-5.6-terra，800 行全故障（重试 20 次后放弃）
#     400 Unsupported parameter: 'temperature' is not supported ...
#
# ⚠️ 这是本轮第五个「故障长得像真结果」的缺陷：文件非空、报表照常
# 生成、准确率 0/800，很容易被读成"这个模型不行"。而且它只在部分
# 模型上触发，跨模型对比里就成了与模型能力无关的混淆变量。
#
# ⚠️⚠️ 第一次我用了**硬编码名单**，立刻就吃了第二次亏 —— 名单本质上
# 是在猜"哪些模型不吃这个参数"，而服务方随时会加新模型、改措辞
# （deprecated / not supported / unsupported parameter…），猜不完。
# 所以这里改成**自愈**：不猜名单，而是捕获该错误、去掉参数、重试一次。
# 名单保留只为省掉一次多余往返，正确性不依赖它。
_NO_TEMPERATURE_MODELS: tuple[str, ...] = (
    "claude-opus-5",
    "gpt-5.6-terra",
)

# 服务端拒绝 temperature 时的措辞（实测两种，大小写不一）
_TEMPERATURE_REJECT_MARKS: tuple[str, ...] = (
    "temperature` is deprecated",
    "temperature' is deprecated",
    "temperature` is not supported",
    "temperature' is not supported",
    "unsupported parameter: 'temperature'",
)


def _is_temperature_rejection(err: Exception) -> bool:
    """判断 400 是否因为服务端不接受 temperature。"""
    msg = str(err).lower()
    if "temperature" not in msg:
        return False
    return any(mark in msg for mark in _TEMPERATURE_REJECT_MARKS)


def _temperature_kwargs(model: str, temperature: float) -> dict[str, Any]:
    """返回 `{"temperature": x}` 或 `{}`（该模型不接受自定义温度时）。

    名单只用来**省掉一次必然失败的往返**；真正兜底的是 `_do()` 里的
    自愈重试（见 `_is_temperature_rejection`）。所以名单不全也不会
    造成故障。
    """
    if any(m in model for m in _NO_TEMPERATURE_MODELS):
        return {}
    return {"temperature": temperature}


# 空答案时是否「关掉思维链」重试。见 `_call_openai` 里的长注释。
# 留一个开关是为了让评测能跑"不补救"的对照组（量化补救本身的影响）。
_THINK_OFF_RETRY: bool = os.getenv(
    "LLM_THINK_OFF_RETRY", "true").lower() not in ("0", "false", "no")


def _append_curb_hint(messages: list[dict]) -> list[dict]:
    """把"别展开长推理"的指令追加到最后一条 user 消息上。

    为什么是**改写最后一条 user** 而不是新增一条消息：新增会改变对话
    轮次结构，部分模型对"连续两条 user"的处理不一致；改写则保持原有
    形状，只有内容变长。
    """
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            m["content"] = (m.get("content") or "") + CURB_RETRY_HINT
            return out
    out.append({"role": "user", "content": CURB_RETRY_HINT.strip()})
    return out


def _reasoning_tokens(resp: Any) -> int:
    """取 `usage.completion_tokens_details.reasoning_tokens`（没有则 0）。

    ⚠️ 判断"模型有没有思考过"必须**同时**看两处：
      - `message.reasoning_content`：思维链正文（部分网关返回）
      - `usage...reasoning_tokens` ：思维链 token 数（标准字段）
    只看前者会漏判：有网关只报 token 数、不回传正文，此时
    `reasoning_content` 为空但模型其实想了几千 token。漏判的后果是
    把"想过才拒答"误当成"随机空响应"去重发，白烧调用。
    """
    try:
        return int(resp.usage.completion_tokens_details.reasoning_tokens or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


def _extract(resp: Any) -> tuple[str, str]:
    """从 OpenAI 兼容响应里取出 (content, reasoning_content)。

    推理模型会把思维链放在非标准字段 `reasoning_content` 里。取它
    不是为了用，而是为了**在日志里说清"空答案到底是怎么来的"** ——
    区分"思维链吃光预算"（有 reasoning、无 content）和"模型真的没话说"
    （两者都空）。这两种情况的处理方式完全不同。
    """
    try:
        msg = resp.choices[0].message
    except (AttributeError, IndexError):
        return "", ""
    content = (getattr(msg, "content", None) or "").strip()
    reason = (getattr(msg, "reasoning_content", None) or "")
    return content, reason


# ============================================================
# 非流式 Provider 适配层
# ============================================================
def _resolve_timeout(extra: dict[str, Any], default: float) -> tuple[float, dict[str, Any]]:
    """从 extra 里取出 `timeout`（若有），返回 (超时秒数, 剔除后的 extra)。

    为什么要先弹出再单独传：`timeout` 对两个 provider 的**传法不同**
    （openai 是 client 级参数、ollama 靠 httpx 底层），不能像其他字段
    那样直接 `**extra` 展开。同时保留调用方显式覆盖的能力
    （`chat(..., extra={"timeout": 5})`），供单测与特殊场景使用。
    """
    ex = dict(extra or {})
    t = ex.pop("timeout", None)
    try:
        return (float(t) if t is not None else default), ex
    except (TypeError, ValueError):
        print(f"[llm_client] ⚠️ 无法解析 timeout={t!r}，回退到默认 {default}s")
        return default, ex


def _call_ollama(
    model: str,
    messages: list[dict],
    temperature: float,
    extra: dict[str, Any],
    base_url: str | None = None,
) -> str:
    try:
        import ollama
    except ImportError as e:
        raise RuntimeError("使用 ollama provider 需要先 `pip install ollama`") from e

    timeout, extra = _resolve_timeout(extra, LLM_TIMEOUT_SEC)
    # ollama 的 Client 把 timeout 透传给底层 httpx。
    # ⚠️ 必须显式建 Client 才能带上 timeout —— 模块级的 `ollama.chat()`
    # 用的是内置默认 client，无处挂超时。所以这里不再走 base_url
    # 为空就用模块的分支，统一走 Client（host=None 时 ollama 会自己
    # 回落到默认 host，行为不变）。
    client = ollama.Client(host=base_url, timeout=timeout)
    # keep_alive 是 ollama /api/chat 的顶层参数（与 model/messages 同级），
    # 不能放进 options —— 放错位置会被静默忽略，模型照旧 5 分钟后卸载。
    kwargs = _ollama_kwargs(model, messages, temperature, extra)
    resp = client.chat(**kwargs)
    return (resp.get("message", {}) or {}).get("content", "") or ""


def _call_openai(
    model: str,
    messages: list[dict],
    temperature: float,
    extra: dict[str, Any],
    base_url: str,
    api_key_env: str,
) -> str:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("使用 openai provider 需要先 `pip install openai`") from e

    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    if api_key_env and not api_key:
        raise RuntimeError(
            f"未找到 API key：环境变量 {api_key_env} 未设置。"
            f"请 export {api_key_env}=sk-xxx 后重试。"
        )

    timeout, extra = _resolve_timeout(extra, LLM_TIMEOUT_SEC)
    client = OpenAI(api_key=api_key or "dummy", base_url=base_url,
                    timeout=timeout, max_retries=LLM_MAX_RETRIES)
    safe_extra = _openai_safe_extra(extra)

    # 补救调用专用 client：`max_retries=0`。
    # 补救本身就是"重试"，再叠一层 SDK 网络重试会让耗时成倍放大 ——
    # 三级补救 × 2 次网络重试 = 最坏 6 次请求，在 25 RPM 的闸门下
    # 足以把单题拖到几分钟。
    def _retry_client():
        return OpenAI(api_key=api_key or "dummy", base_url=base_url,
                      timeout=timeout, max_retries=0)

    def _do(**overrides: Any):
        # 节流放在**真正发请求之前**，且每次重试都重新取令牌 ——
        # 否则重试本身会再次撞限流。
        _RATE_LIMITER.acquire(LLM_RPM_LIMIT)
        kw = {**safe_extra, **overrides}
        cli = _retry_client() if overrides else client
        # ⚠️ 注意这里**不注入 keep_alive**：它是 ollama 私有参数，
        # OpenAI 兼容端点收到未知字段会直接 400。远端服务的模型常驻
        # 由服务方保证，客户端无需也无权干预。
        # 同理，配置里可能残留的 think/options 也必须先剔除，
        # 否则切 provider 时会报 unexpected keyword argument。
        temp_kw = _temperature_kwargs(model, temperature)
        try:
            return cli.chat.completions.create(
                model=model,
                messages=messages,
                **temp_kw,
                **kw,
            )
        except Exception as e:
            # 自愈：服务端说它不吃 temperature，那就去掉重发一次。
            #
            # 【踩坑记录 —— 硬编码名单连吃两次亏】第一次给 claude-opus-5
            # 加了名单，第二次 gpt-5.6-terra 又以另一句措辞
            # （Unsupported parameter / not supported）撞上来，800 行全废。
            # 名单是在猜服务方的行为，而服务方会加模型、改措辞，猜不完。
            # 所以正确性不靠名单，靠这里：捕获 → 去参 → 重试。
            if not temp_kw or not _is_temperature_rejection(e):
                raise
            print(f"[llm_client] ℹ️ {model} 不接受 temperature，"
                  f"自动去掉该参数重发（原错误：{str(e)[:80]}）")
            return cli.chat.completions.create(
                model=model,
                messages=messages,
                **kw,
            )

    resp = _call_with_rate_retry(_do, what=model)
    content, reason = _extract(resp)
    if content:
        return content

    finish = ""
    try:
        finish = getattr(resp.choices[0], "finish_reason", "") or ""
    except (AttributeError, IndexError):
        pass

    # ════════════════════════════════════════════════════════════════════
    # finish_reason='stop' 且 content 与思维链**都空** → 原样重发一次
    # ════════════════════════════════════════════════════════════════════
    # 【踩坑记录 —— 35 个空答案凭空造出"loop 有害"的显著结论】
    # claude-opus-5 跨模型评测里 agentloop 臂出现 35/231 (15.2%) 空答案，
    # baseline 只有 2/231 (0.9%)。空答案在评测里被判**答错**，于是
    # net 被压到 -11；剔除后 net=0，而 pooled p 从 0.0232（显著）回到
    # 0.1837（不显著）—— 整个"显著"结论都是这个缺陷造出来的。
    #
    # 【为什么原来漏了】这 37 次空答案的 finish_reason **全是 'stop'**，
    # 旧逻辑在这里直接 return ""，理由是"stop+空是模型主动不输出"。
    #
    # 【区分依据：思维链长度】那条理由只对"想过但拒答"成立：
    #     reasoning=7106, content=0  → 真的权衡过后选择不输出，重试无用
    #     reasoning=0,    content=0  → 连思维链都没有，是**空响应**
    # 实测 claude-opus-5 的 15 次空答案里思维链长度全是 **0 字**，且
    #     同一道题 rep1 空、rep2 正常（GAIA-009 / 008 / 124 / 085）
    # —— 确定性拒答不会只在一半的重复里发生，这是随机抖动。
    #
    # 所以把闸门从 `finish != 'length'` 细化成「还要看思维链空不空」，
    # 既救回了抖动，也保留了"想过才拒答时不白烧调用"的原意。
    #
    # 【为什么用原样重发而不是关思维链】关思维链是给"思维链吃光预算"
    # 用的（finish='length'），用在这里属于下错药：它会改变模型的推理
    # 行为，让该题与其他题不可比。随机抖动最便宜的解法就是再发一次。
    if finish == "stop" and not reason and _reasoning_tokens(resp) == 0:
        print(f"[llm_client] ⚠️ {model} 返回空内容（finish_reason='stop'，"
              f"思维链也为空）—— 疑似随机空响应，原样重发一次")
        try:
            resp_r = _call_with_rate_retry(_do, what=f"{model}(retry-blank)")
            content_r, _ = _extract(resp_r)
            if content_r:
                print(f"[llm_client] ✓ {model} 空答案已由「原样重发」救回")
                return content_r
        except Exception as e:      # noqa: BLE001
            print(f"[llm_client] ⚠️ {model} 原样重发失败："
                  f"{type(e).__name__}: {str(e)[:80]}")
        # 重发仍空 → 说明不是随机抖动，而是该输入**确定性**触发空响应。
        # 把 payload 落盘，否则只能靠猜。只写一次，避免刷爆磁盘。
        dump = os.environ.get("BLANK_DUMP", "")
        if dump and not os.path.exists(dump):
            try:
                import json as _json
                with open(dump, "w", encoding="utf-8") as fh:
                    _json.dump({"model": model, "messages": messages,
                                "extra": safe_extra}, fh, ensure_ascii=False)
                print(f"[llm_client] 📦 空答案 payload 已落盘：{dump}")
            except Exception:       # noqa: BLE001
                pass
        print(f"[llm_client] ⚠️ {model} 重发后仍为空，放弃")
        return ""

    # 只在**确认是预算截断**时走下面的三级补救。
    # `stop` + 有思维链 = 模型想过之后主动不输出（实测 reasoning_tokens
    # =7106），补救只会白烧调用 —— 每次多余调用都占 RPM 配额，在 25 RPM
    # 的闸门下会直接拖慢整轮评测。
    if finish != "length":
        print(f"[llm_client] ⚠️ {model} 返回空内容"
              f"（finish_reason={finish!r}，思维链 {len(reason)} 字）"
              f"—— 非预算截断，不补救")
        return ""

    # ════════════════════════════════════════════════════════════════════
    # 空答案补救：关闭思维链后重试
    # ════════════════════════════════════════════════════════════════════
    # 【现象】推理模型的 `reasoning_content` 与 `content` **共享**
    # 同一份 max_tokens 预算。难题上思维链会把预算吃光，于是
    # `finish_reason='length'` 且 content 为空。
    #
    # 【为什么必须在这里修】空答案在评测里被判为**答错**
    # （`run_multihop_eval.py`: `ok_strict = False if blank else ...`），
    # 而不是"没算出来"。又因为 `agentloop` 每题要 7~9 次 LLM 调用、
    # `baseline` 只要 1 次，中招概率天然不对等 —— 这会**系统性地**
    # 偏向某一臂，恰好与待检验的结论同方向。
    #
    # 【为什么是"关思维链"而不是"给更多预算"】实测 deepseek-v4-pro
    # 同一道题（GAIA-090）：
    #
    #     max_tokens= 512 → reasoning  2227 字, content 0  ❌
    #     max_tokens=1024 → reasoning  4078 字, content 0  ❌
    #     max_tokens=2000 → reasoning  8372 字, content 0  ❌
    #     max_tokens=4000 → reasoning 15943 字, content 0  ❌  99.6s
    #
    # 思维链长度**跟着预算走**，不是题目难度决定的固定值 —— 加预算
    # 永远追不上。同题实测另外三条路也都失败：
    #
    #     思维链回收(salvage)      36.0s → content 0  ❌（又开了一轮长推理）
    #     抑制推理指令(curb)      100.6s → content 0  ❌（指令压不住）
    #     reasoning_effort=low    105.2s → content 0  ❌
    #     reasoning_effort=none   103.8s → content 0  ❌
    #
    # 唯一有效的是**从协议层关掉思考**：
    #
    #     thinking={'type':'disabled'} → 26.9s, content 3733 字  ✅
    #
    # 既修对了又快 4 倍（99.6s → 26.9s）。注意 `reasoning_effort`
    # 这类"调低强度"的参数在该网关上是**静默无效**的，只有显式
    # disable 才真正生效 —— 所以不能用前者代替。
    content2 = reason2 = ""
    if _THINK_OFF_RETRY:
        try:
            resp2 = _call_with_rate_retry(
                lambda: _do(extra_body={"thinking": {"type": "disabled"}}),
                what=f"{model}(think-off)",
            )
            content2, reason2 = _extract(resp2)
        except Exception as e:      # noqa: BLE001
            # 不是所有网关都认 `thinking` 字段（可能直接 400）。
            # ⚠️ 这里**必须继续往下走**而不是 return ""：补救链的意义
            # 就在于每一级的失败模式不同，前一级炸了恰恰是后一级存在的
            # 理由。早退会让"某网关不支持这个字段"连带废掉另外两级补救。
            print(f"[llm_client] ⚠️ {model} 关思维链重试失败："
                  f"{type(e).__name__}: {str(e)[:80]}，继续后续补救")
        if content2:
            print(f"[llm_client] ✓ {model} 空答案已由「关思维链」救回"
                  f"（原思维链 {len(reason)} 字吃光预算）")
            return content2
        print(f"[llm_client] ⚠️ {model} 关思维链后仍为空答案，尝试后续补救")

    # ── 补救第 2 步：回收思维链 ────────────────────────────────────────
    #
    # 关思考失败后才走到这里（例如网关不认 `thinking` 字段、或认了但
    # 仍不出正文）。思路：content 为空不等于模型没想出来 —— 思维链里
    # 往往已躺着完整推理，只差最后一句没预算写。把它回灌成 assistant
    # 消息再要一句结论，模型不会重新推导，思维链会急剧收缩。
    #
    # ⚠️ 实测它在 deepseek-v4-pro 上**会失败**（36s 仍为空，因为又开了
    # 一轮长推理）—— 但它是**概率性**的补救，在别的模型/别的题上救回过。
    # 留着它的代价只是一次调用，收益是多一条独立的失败路径。
    if RECOVER_FROM_REASONING and reason.strip():
        try:
            salvage_extra = dict(safe_extra)
            salvage_extra["max_tokens"] = REASONING_SALVAGE_MAX_TOKENS
            _RATE_LIMITER.acquire(LLM_RPM_LIMIT)
            resp3 = _retry_client().chat.completions.create(
                model=model,
                messages=list(messages) + [
                    {"role": "assistant",
                     "content": "（我已完成的分析）\n"
                                + reason[-REASONING_SALVAGE_CHARS:]},
                    {"role": "user", "content": REASONING_SALVAGE_HINT},
                ],
                **_temperature_kwargs(model, temperature),
                **salvage_extra,
            )
            content3, _ = _extract(resp3)
            if content3:
                print(f"[llm_client] ✓ {model} 空答案已由「回收思维链」"
                      f"救回（{len(content3)} 字）")
                return content3
        except Exception as e:      # noqa: BLE001
            # 补救是尽力而为，失败不能影响后面的降级。
            print(f"[llm_client] ⚠️ 回收思维链异常："
                  f"{type(e).__name__}: {str(e)[:80]}")

    # ── 补救第 3 步：抑制推理指令 ──────────────────────────────────────
    #
    # 前两步都失败时，用 prompt 层的指令要求模型别展开长推理、允许它
    # 直接说"无法确定"。
    #
    # 为什么"无法确定"是可接受的产出：它严格优于空字符串。空串在评测里
    # 必被判错；"无法确定"能让上层 loop 知道该换角度继续找。
    #
    # ⚠️ 实测在 deepseek-v4-pro 上这条也失败（100.6s 仍为空，指令压不住
    # 它的思维链）。排在最后正是因为它最贵又最不可靠。
    if CURB_RETRY:
        try:
            curb_msgs = _append_curb_hint(messages)
            _RATE_LIMITER.acquire(LLM_RPM_LIMIT)
            # max_retries=0：这是补救调用，再叠网络重试只会翻倍耗时。
            resp4 = _retry_client().chat.completions.create(
                model=model, messages=curb_msgs,
                **_temperature_kwargs(model, temperature), **safe_extra,
            )
            content4, reason4 = _extract(resp4)
            if content4:
                print(f"[llm_client] ✓ {model} 空答案已由「抑制推理」"
                      f"救回（{len(content4)} 字）")
                return content4
            reason2 = reason2 or reason4
        except Exception as e:      # noqa: BLE001
            print(f"[llm_client] ⚠️ 抑制推理重试异常："
                  f"{type(e).__name__}: {str(e)[:80]}")

    # ── 最后兜底：把思维链尾部当答案返回 ──────────────────────────────
    #
    # 所有补救都失败时，与其返回空字符串，不如返回思维链尾部。
    # 理由：思维链里**通常已包含结论**，只是没被整理成正文。对下游来说
    # "一段含答案的粗糙文本"严格优于"空字符串"—— 后者在评测里一定被判错，
    # 前者至少有机会被 judge / 答案抽取器命中。
    #
    # 取**尾部**而非头部：结论在末尾。加显式标记，便于人工排查时
    # 区分"降级产物"和"正常输出"。
    fallback = (reason2 or reason).strip()
    if fallback:
        print(f"[llm_client] ⚠️ {model} 各级补救均未产出正文，"
              f"降级返回思维链尾部（{len(fallback)} 字）")
        return ("【注：以下为模型推理过程，正文因预算截断未生成】\n"
                + fallback[-REASONING_SALVAGE_CHARS:])
    print(f"[llm_client] ⚠️ {model} 补救后仍为空答案，且无思维链可降级")
    return ""


# ============================================================
# 流式 Provider 适配层
# ============================================================
def _stream_ollama(
    model: str,
    messages: list[dict],
    temperature: float,
    extra: dict[str, Any],
    base_url: str | None = None,
) -> Iterator[str]:
    """ollama 流式：逐 chunk yield 增量 token。"""
    try:
        import ollama
    except ImportError as e:
        raise RuntimeError("使用 ollama provider 需要先 `pip install ollama`") from e

    timeout, extra = _resolve_timeout(extra, LLM_STREAM_TIMEOUT_SEC)
    client = ollama.Client(host=base_url, timeout=timeout)
    kwargs = _ollama_kwargs(model, messages, temperature, extra)
    kwargs["stream"] = True
    for chunk in client.chat(**kwargs):
        piece = (chunk.get("message", {}) or {}).get("content", "")
        if piece:
            yield piece


def _stream_openai(
    model: str,
    messages: list[dict],
    temperature: float,
    extra: dict[str, Any],
    base_url: str,
    api_key_env: str,
) -> Iterator[str]:
    """openai 兼容流式：使用 SSE chunk.delta.content。"""
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("使用 openai provider 需要先 `pip install openai`") from e

    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    if api_key_env and not api_key:
        raise RuntimeError(
            f"未找到 API key：环境变量 {api_key_env} 未设置。"
            f"请 export {api_key_env}=sk-xxx 后重试。"
        )

    timeout, extra = _resolve_timeout(extra, LLM_STREAM_TIMEOUT_SEC)
    client = OpenAI(api_key=api_key or "dummy", base_url=base_url,
                    timeout=timeout, max_retries=LLM_MAX_RETRIES)
    # 与 _call_openai 一致：自愈、不猜名单（见 _is_temperature_rejection）
    _temp_kw = _temperature_kwargs(model, temperature)
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            **_temp_kw,
            stream=True,
            # 同 _call_openai：剔除 ollama 专属参数（think/keep_alive/options）
            **_openai_safe_extra(extra),
        )
    except Exception as e:
        if not _temp_kw or not _is_temperature_rejection(e):
            raise
        print(f"[llm_client] ℹ️ {model} 不接受 temperature，自动去掉该参数重发（流式）")
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            **_openai_safe_extra(extra),
        )
    for chunk in stream:
        # chunk.choices 偶尔为空（首/末帧）；安全访问
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        piece = getattr(delta, "content", None) or ""
        if piece:
            yield piece


# ============================================================
# 内部统一调度
# ============================================================
def _resolve_cfg(stage: str, overrides: dict[str, Any]) -> dict[str, Any]:
    cfg = get_stage_config(stage)
    cfg.update(overrides)
    return cfg


# ============================================================
# 对外入口：非流式
# ============================================================
def chat(stage: str, messages: list[dict], **overrides: Any) -> str:
    # ════════════════════════════════════════════════════════════════
    # 受控故障注入（默认关闭，见 src/core/fault_injection.py）
    # ════════════════════════════════════════════════════════════════
    # 【为什么挂在这里】`chat()` 是两臂**共用的唯一**非流式入口。
    # 挂在更下游（_call_ollama / _call_openai）会漏掉 provider 分支之外
    # 的路径；挂在更上游（各 stage 的调用点）则要在每处保证权重一致，
    # 那本身就成了新的不对称来源 —— 而本实验要测的恰恰是不对称。
    #
    # 【为什么在补救链之前】注入必须模仿"真实缺陷"的完整后果。真实的
    # 空答会先经过 llm_client 的三级补救链、补救失败才落到评测层。
    # 但补救链是**反应式**的：它自己要再花一次完整推理。若注入点放在
    # 补救之后，就等于假设"缺陷永远救不回来"，会高估偏差。放在这里
    # 则直接返回，等价于"连补救都没触发的那类缺陷"（如 reasoning_trace
    # 标签那次：内容非空但语义全废，补救链根本不认为需要救）。
    #
    # ⚠️ 必须用 `is not None`：注入成功时返回的就是空字符串 `""`，
    #    真值判断会把"注入成功"误读为"未注入"。
    #
    # 【truncated 模式是两阶段的】它需要先拿到真实回答才能截断，所以
    # `maybe_inject()` 返回哨兵 `TRUNCATE_LATER` 而不是成品字符串。
    # 此时**必须正常走完 LLM 调用**，再把结果交给 `truncate()`。
    # 代价是这个模式不省 token —— 但这是正确性的必要代价：若用一段
    # 固定的半截文本伪造截断，就退化成 garbage 模式，测不到"模型本来
    # 答对了、被截断后答错"这条真正要测的因果链。
    _fault = _fault_inject.maybe_inject(stage)
    _truncate_after = _fault is _fault_inject.TRUNCATE_LATER
    if _fault is not None and not _truncate_after:
        return _fault

    cfg = _resolve_cfg(stage, overrides)
    provider = cfg["provider"]
    common = dict(
        model=cfg["model"],
        messages=messages,
        temperature=float(cfg.get("temperature", 0.7)),
        extra=dict(cfg.get("extra") or {}),
    )
    if provider == "ollama":
        _out = _call_ollama(**common, base_url=cfg.get("base_url") or None)
    elif provider == "openai":
        _out = _call_openai(
            **common,
            base_url=cfg.get("base_url") or "https://api.openai.com/v1",
            api_key_env=cfg.get("api_key_env") or "",
        )
    else:
        raise ValueError(f"未知 provider: {provider}（当前仅支持 ollama / openai）")

    # 截断必须在补救链**之后**（即此处），而 empty/garbage 注入在补救链
    # 之前。这不是不一致，而是两类缺陷的真实差异：
    #   empty    连补救都不触发（内容非空但语义全废），或补救也救不回
    #   truncate 补救链压根不认为需要救 —— 内容"看起来完整"
    if _truncate_after:
        return _fault_inject.truncate(_out)
    return _out


def complete(stage: str, prompt: str, **overrides: Any) -> str:
    return chat(stage, [{"role": "user", "content": prompt}], **overrides)


# ============================================================
# 对外入口：流式
# ============================================================
def stream_chat(stage: str, messages: list[dict], **overrides: Any) -> Iterator[str]:
    """返回逐 token 的生成器。调用方 ``for piece in stream_chat(...): ...``。"""
    cfg = _resolve_cfg(stage, overrides)
    provider = cfg["provider"]
    common = dict(
        model=cfg["model"],
        messages=messages,
        temperature=float(cfg.get("temperature", 0.7)),
        extra=dict(cfg.get("extra") or {}),
    )
    if provider == "ollama":
        return _stream_ollama(**common, base_url=cfg.get("base_url") or None)
    if provider == "openai":
        return _stream_openai(
            **common,
            base_url=cfg.get("base_url") or "https://api.openai.com/v1",
            api_key_env=cfg.get("api_key_env") or "",
        )
    raise ValueError(f"未知 provider: {provider}（当前仅支持 ollama / openai）")


def stream_complete(stage: str, prompt: str, **overrides: Any) -> Iterator[str]:
    return stream_chat(stage, [{"role": "user", "content": prompt}], **overrides)


# ============================================================
# 对外入口：预热（warmup）
# ============================================================
# 预热探针：只需让请求量级接近真实 prompt（约 300 token）。
#
# 关于“为什么预热之后首调还是慢”，实测推翻过三个错误假设，记在
# 这里以免后人（包括未来的自己）重蹈：
#   ✗ prompt 太短？  → 改成 900 字符同量级，毛刺照旧（1672ms）
#   ✗ num_predict=1？→ 改成完整解码，毛刺照旧（2526ms）
#   ✗ 差 `/no_think`？→ 补上后缀，毛刺照旧（1591ms）
#   ✓ 真实原因：**warmup_all 逐个预热时，后一个 stage 会顶掉前面
#      stage 的预热成果** —— 详见 `warmup_all` 的说明。
#
# 定位方法（而不是继续猜）：受控对比“只预热 router” vs
# “warmup_all”，两者唯一差异就是多预热了一个 rewriter：
#     仅预热 router : route  799 → 769 → 769 → 760 ms（毛刺 39ms）
#     warmup_all     : route 2353 → 770 → 761 → 776 ms（毛刺 1591ms）
_WARMUP_PROMPT_CHARS = 900


def _warmup_prompt(stage: str) -> str:
    """构造预热 prompt：优先复用真实模板，使量级与线上一致。

    渲染失败时退化成等长填充串 —— 预热不应因模板变动而崩掉。
    """
    try:
        if stage == "router":
            from src.configs.prompts import render as _render
            from src.tools import list_tools_brief as _brief
            body = _render("router", tool_list=_brief(), query="预热")
            if body:
                return body
    except Exception:
        pass
    return "预热" * (_WARMUP_PROMPT_CHARS // 2)


def warmup_stage(stage: str, verbose: bool = True) -> float | None:
    """预热单个 stage 的模型，返回耗时（秒）；失败返回 None。

    做法：发一条与真实请求同量级的请求，触发权重加载 + kernel 编译：
      * prompt 复用真实模板（约 300 token）；
      * `num_predict=1` → 只解码 1 个 token 就停，不浪费解码算力
        （实测：改成完整解码对消除毛刺没有任何帮助）。

    ⚠️ **单独调用本函数只能保证该 stage 本身的首调变快**。多个
    stage 共用同一模型但采样参数不同时，后预热的会顶掉先预热的，
    所以多 stage 场景请用 `warmup_all()`（它做了回扫补偿）。

    Args:
        stage:   models_config.STAGES 里的 stage 名。
        verbose: 是否打印每个 stage 的预热耗时。
    Returns:
        耗时（秒）；该 stage 不存在 / 模型拉不起来时返回 None
        （**不抛异常** —— 预热失败不应阻止服务启动，用户仍可正常提问，
         只是首条会慢一点）。
    """
    t0 = time.perf_counter()
    try:
        cfg = get_stage_config(stage)
        # 远端 openai 兼容服务无"客户端可控的模型加载"，预热没有意义，
        # 且 `options` 是 ollama 私有字段，传过去会 400。直接跳过。
        if cfg.get("provider") != "ollama":
            if verbose:
                print(f"[llm warmup]   {stage:<10s}: 跳过（远端 provider="
                      f"{cfg.get('provider')}，模型常驻由服务方保证）")
            return None
        # num_predict=1：把解码成本压到最低（实测不影响预热效果）
        chat(
            stage,
            [{"role": "user", "content": _warmup_prompt(stage)}],
            extra={"options": {"num_predict": 1}},
        )
    except Exception as e:
        if verbose:
            print(f"[llm warmup]   {stage:<10s}: 跳过（{type(e).__name__}: {e}）")
        return None
    dt = time.perf_counter() - t0
    if verbose:
        print(f"[llm warmup]   {stage:<10s}: {dt:.2f} s")
    return dt


def warmup_all(verbose: bool = True) -> dict[str, float | None]:
    """预热所有跑在本地 ollama 上的 stage。

    只预热本地 stage（见 `models_config.local_stages()`）：
      * 远端 openai 兼容服务（DeepSeek 等）没有"客户端可控的模型加载"，
        预热只会白花一次 token 和 API 配额；
      * 而本地 ollama 的加载成本是实打实的 5~23s，必须提前付掉。

    ══════════════════════════════════════════════════════════
    ⚠️ 为什么末尾要「回扫」重新预热第一个 stage
    ══════════════════════════════════════════════════════════
    这是实测出来的一个反直觉行为：多个 stage 共用同一模型但采样参数
    不同时（本项目 router temperature=0.0、rewriter=0.2，同为
    qwen3:4b-instruct），**后预热的 stage 会顶掉先预热的**：

        仅预热 router               : route  799 → 769 → 769 → 760 ms
                                          ↑ 首调即稳态（毛刺 39ms）
        预热 router 再预热 rewriter : route 2353 → 770 → 761 → 776 ms
                                          ↑ router 的预热被顶掉了（1591ms）

    而 router 是每条 query 的**第一个**环节，所以这个毛刺 100%
    落在用户感知最强的位置。回扫一次把它拉回稳态。

    ⚠️ 这个互顶**无法靠预热策略消除**，是 ollama 的固有约束：
    实测「交替预热 router/rewriter 各 3 轮」不但没让两者都热，反而
    让 router 稳态从 ~770ms 退化到 ~2200ms（反复切换采样参数导致
    运行态持续重建）。所以问题不是"能否都热"，而是"毛刺留给谁"。

    用真实链路的**首条合计延迟**裁决（router → rewriter 两环节，
    各取 3 次中位数），而不是凭直觉：

        不回扫: router 2179 + rewriter 1610 = 3789 ms
        回扫  : router  616 + rewriter 1678 = 2294 ms   ← 净省约 1.5s

    注意这不是"把毛刺从 router 转移给 rewriter"的零和交换 ——
    rewriter 无论如何都要付一次参数切换成本（1610 → 1678ms 几乎
    没变），回扫是让 router 额外**免费**拿回了热态。

    之前漏掉这个问题的原因：单测 `warmup_stage("router")` 看起来完全
    正常，只有走完整的 `warmup_all()` 才会复现 —— 而两个入口
    （main.py / main_web.py）用的都是后者。

    它不做 stage 去重：日志里每个 stage 的真实首调耗时有诊断价值
    （能看出是否真的复用上了已驻留的模型）。

    Returns:
        {stage: 耗时秒 | None}，便于记录到启动日志 / 监控。
        回扫那一次不计入返回值（它不代表新 stage）。
    """
    timing: dict[str, float | None] = {}
    stages = local_stages()
    if not stages:
        return timing
    if verbose:
        print(f"[llm warmup] start (本地 stage: {stages}, "
              f"keep_alive={OLLAMA_KEEP_ALIVE}) ...")
    t_all = time.perf_counter()
    for s in stages:
        timing[s] = warmup_stage(s, verbose=verbose)

    # 回扫：把被后续 stage 顶掉的第一个 stage 重新拉回稳态。
    # 只在真的有多个成功预热的 stage 时才需要（单 stage 不存在互顶）。
    warmed = [s for s in stages if timing.get(s) is not None]
    if len(warmed) > 1:
        first = warmed[0]
        t_re = warmup_stage(first, verbose=False)
        if verbose:
            extra = f"{t_re:.2f} s" if t_re is not None else "失败"
            print(f"[llm warmup]   回扫 {first:<5s}: {extra}"
                  f"（被后续 stage 顶掉，重新拉回稳态）")

    if verbose:
        print(f"[llm warmup] done in {time.perf_counter() - t_all:.2f} s")
    return timing
