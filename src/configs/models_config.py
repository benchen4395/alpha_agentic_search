# configs/models_config.py
"""每个"阶段"用什么模型 / 什么参数，全部集中在这里。

设计目标（参考 opencode 的多 provider 思路）：
- 每个阶段（router / rewriter / summary / ...）独立配置
- 同一阶段内可切换 provider（ollama 本地 / deepseek 远端 / openai 兼容服务）
- 仅改这一个文件，就能完成"换模型 / 换 provider / 改采样参数"

字段说明（每个 stage 是一个 dict）：
  provider     : "ollama" | "openai"      —— "openai" 泛指所有 OpenAI 兼容 API
  model        : 模型名（例：qwen3:4b / deepseek-chat / gpt-4o-mini）
  base_url     : OpenAI 兼容 endpoint；ollama 用本地 host 即可
  api_key_env  : 从哪个环境变量读 API key（ollama 留空）
  temperature  : 采样温度
  extra        : 透传到 provider 的额外参数，例如 {"think": False}

只需要修改本文件里 STAGES 字段，就能切换：
  - router 用 ollama 还是 deepseek
  - rewriter 用 qwen3 还是 gpt
  - summary 用 deepseek-v4-flash 还是 deepseek-v4-pro

════════════════════════════════════════════════════════════════════════
性能优化（本次）：ollama 的模型驻留（keep_alive）
════════════════════════════════════════════════════════════════════════
【实测现象】用户反馈「第一次工具路由 23s，第二次 3.8s」。
本机复测（`tool_router.route` 连续 3 次，同一 query）：

    第 1 次: 5129 ms      ← 冷启动
    第 2 次:  607 ms
    第 3 次:  558 ms

差了约 8~9 倍，且 `curl http://127.0.0.1:11434/api/ps` 返回
`{"models":[]}` —— **ollama 里一个模型都没驻留**。

【根因】ollama 的模型生命周期是「按需加载 + 空闲卸载」：
  1. 收到请求时若模型不在显存/内存 → 从磁盘 mmap 权重、建 KV cache、
     跑一遍 prefill 预热 kernel。qwen3:4b-q8_0 约 4.3GB，在 Mac 上
     这一步就是 5~20s（用户机器上是 23s，取决于磁盘与内存压力）。
  2. 默认 `keep_alive="5m"`：**空闲 5 分钟后自动卸载**。
     所以哪怕已经预热过，只要用户思考/离开超过 5 分钟，
     下一条问题又会重新付一次冷加载。

这解释了用户观测的全部现象：首次慢是①，第二次快是模型已驻留。

【解法（业界通用两件套）】
  * **常驻**：显式把 `keep_alive` 设为 `-1`（永不卸载，直到 ollama 退出）。
    这是 ollama 官方推荐的「服务化部署」配置，等价于 vLLM/TGI 的
    常驻 worker 模型 —— 推理服务的模型加载本就该是**启动期一次性成本**，
    而不是分摊到每个请求头上。
  * **预热**：进程启动时对每个 stage 打一次极短的 dummy 请求
    （见 `llm_client.warmup_stage`），把①提前到用户输入之前。

  两者必须**同时**做，缺一不可：
    - 只预热不常驻 → 5 分钟后打回原形；
    - 只常驻不预热 → 首条问题仍要等冷加载。

可用 `LLM_KEEP_ALIVE` 覆盖（如内存紧张的机器可设 "30m"）：
    export LLM_KEEP_ALIVE=30m
"""
from __future__ import annotations

import os
from typing import Any


# ---------- 共用 endpoint / key 配置 ----------
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# ---------- ollama 模型驻留时长 ----------
# "-1"  → 永不卸载（推荐：把模型加载变成启动期一次性成本）
# "30m" → 空闲 30 分钟后卸载（内存紧张时的折中）
# "5m"  → ollama 默认值（不推荐：交互式使用几乎必然反复冷加载）
#
# ⚠️ 只对 provider="ollama" 生效；openai 兼容的远端服务由服务方管理驻留，
#    传这个参数会被拒（见 llm_client._call_openai 的注释）。
OLLAMA_KEEP_ALIVE: str = os.getenv("LLM_KEEP_ALIVE", "-1")

# ---------- 单次 LLM 请求的超时上限（秒） ----------
# ⚠️ 这个值不是"调优参数"，是**故障隔离**参数。
#
# 【实测故障】跑 BrowseComp-ZH 评测时，summary 阶段单次调用卡了
# **444 秒**才返回（长题干 + 6 段网页证据 → 模型写超长带引用回答）。
# 在此之前 openai / ollama 两个 provider 都**没有传 timeout**，
# 而 openai SDK 的默认值是 600s、ollama 更是不限 —— 等价于"永不超时"。
# 用户侧的体验就是整个问答卡死，且没有任何日志能解释原因。
#
# 【为什么 600s 默认值等于没有】交互式问答的可接受上限是十几秒量级，
# 一个 10 分钟才失败的请求，在用户放弃之前根本不会触发。超时的意义
# 是"尽早把控制权交回调用方"，而不是"兜住理论最坏情况"。
#
# 【定值依据】实测 LLM 延迟由**输出**长度主导，与输入长度几乎无关：
#     prompt≈200 字 → 3.8s ｜ ≈2000 字 → 1.9s ｜ ≈6000 字 → 1.7s
# 正常回答（含引用 + 追问推荐）在 3~30s，联网证据多时可到 60s。
# 取 90s 给出约 3 倍余量：既能兜住正常的长回答，又能在真出问题时
# 及时失败，而不是让用户干等 7 分钟。
#
# 流式（stream_chat）另设更宽的上限：流式是逐 token 返回，用户第一个
# 字出来得很快，总时长长一些不影响体感，卡死风险也低得多。
LLM_TIMEOUT_SEC: float = float(os.getenv("LLM_TIMEOUT_SEC", "90"))
LLM_STREAM_TIMEOUT_SEC: float = float(os.getenv("LLM_STREAM_TIMEOUT_SEC", "180"))

# ---------- 单次请求的重试次数（仅 openai 兼容 provider） ----------
# openai SDK 默认 max_retries=2，会对连接错误/5xx/429 自动重试。
# ⚠️ 重试与超时是**乘法关系**：默认值下最坏耗时是 3×timeout，
# 90s 的超时会变成 270s，等于把刚加的超时又废掉一半。
# 取 1 是折中：既保留一次机会兜住偶发网络抖动（本项目实测遇到过
# APIConnectionError: nodename nor servname provided），
# 又把最坏耗时限制在 2×timeout。
# 环境变量 `LLM_MAX_RETRIES` 可覆盖；长时间批量评测建议抬到 3~4
# （见 `evals/run_multimodel.sh` 里的说明：那里的瓶颈是**可用性**
# 而不是单题延迟，取 1 会让偶发抖动直接判死整道题）。
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "1"))

# ════════════════════════════════════════════════════════════════════════
# 推理模型空答案的自动补救
# ════════════════════════════════════════════════════════════════════════
# deepseek-v4-flash 等推理模型的 `reasoning_content` 与 `content`
# **共享同一份 max_tokens 预算**。难题上思维链会先把预算写满，
# 轮到正文时已无余量，于是 `finish_reason='length'` 且 content 为空。
#
# 实测：max_tokens=600 → reasoning_tokens=600, content=''
#       max_tokens=1200 → content 424 字 ✅
#
# 这不是"模型没话说"而是**基建故障**，且沉默传播的代价极高：
# 评测里空答案被判为答错，且越难的题越容易中招（历史评测文件
# 实测空答案率 22%~100%）。所以在 llm_client 层自动放大预算重试。
#
# ⚠️ 只在 `finish_reason='length'` 时重试。`stop` 而 content 为空
# 是模型主动选择不输出（实测见过 reasoning_tokens=7106 后仍返回空），
# 那不是预算问题，重试纯属浪费。
RETRY_ON_EMPTY: bool = os.getenv("LLM_RETRY_ON_EMPTY", "true").lower() not in (
    "0", "false", "no",
)
# 放大倍数。3 倍是实测经验值：600→1800、2500→7500 都能跨过阈值，
# 又不会一次跳到上限而让延迟失控。
EMPTY_RETRY_FACTOR: int = int(os.getenv("LLM_EMPTY_RETRY_FACTOR", "3"))
# 放大上限。再大只是徒增延迟 —— 若 8000 token 仍写不出正文，
# 基本可以断定不是预算问题。
EMPTY_RETRY_CEILING: int = int(os.getenv("LLM_EMPTY_RETRY_CEILING", "8000"))

# ════════════════════════════════════════════════════════════════════
# 抑制推理重试（curb retry）：放大预算的替代品
# ════════════════════════════════════════════════════════════════════
#
# ⚠️ **放大 max_tokens 这条路在推理模型上是走不通的**，实测证据：
#
# 已经反复确认的事实是"思维链长度跟随预算、而非题目难度"。
# 那么放大预算就必然失败 —— 给多少它就想多少，永远追不上：
#
#     max_tokens=1200 → reasoning_tokens=1200, content=''  ❌ 75.7s
#     max_tokens=2500 → reasoning_tokens=2500, content=''  ❌
#     max_tokens=6000 → reasoning_tokens=6000, content=''  ❌ 192.2s
#     max_tokens=8000 → reasoning_tokens=8000, content=''  ❌ 117.9s
#
# 99 题评测里 48 次放大**全部**打到上限 8000，27 次仍为空。
# 这不是"上限还不够大"，是方向错了：预算不是瓶颈，**发散的推理**才是。
#
# 正确的解法是**反向操作** —— 不给更多预算，而是明确要求它别长推理。
# 同一道让 8000 预算失败 117.9s 的题：
#
#     A 放大预算 max_tokens=8000        → 117.9s, 输出   0 字  ❌
#     B 抑制推理 max_tokens=2500 + 指令 →  13.7s, 输出   4 字 '无法确定' ✅
#
# 三种资料情形下复测（无关资料/含答案资料/部分相关资料）：
#     37.3s '无法确定。'   1.0s '100370'   1.3s '无法确定'
# 全部产出正文，且含答案时答案正确 —— 说明抑制推理并没有削弱作答能力。
#
# 关键认知：**"无法确定"是有价值的输出**，远好于空字符串。
# 空字符串一定被判错；"无法确定"能让上层 loop 知道该换角度继续找。
CURB_RETRY: bool = os.getenv("LLM_CURB_RETRY", "true").lower() not in (
    "0", "false", "no",
)
# 追加给模型的抑制指令。
# 措辞要点：①明确允许"无法确定"（否则它会硬凑答案或继续死推）
#          ②给出长度上限（把发散推理关掉）
CURB_RETRY_HINT: str = (
    "\n\n【重要】不要展开长推理。若资料不足以确定答案，"
    "直接输出\"无法确定\"；若能确定，直接给出答案。最多两句话。"
)

# 补救重试的 timeout 绝对上限（秒）。
#
# 放大 max_tokens 必须同步放宽 timeout（否则重试注定超时），但等比放宽
# 会和 `LLM_MAX_RETRIES` 形成**乘法爆炸**：
#     90s × 3(倍数) × 1.5(余量) = 405s，再 ×2(retries) = 810s
# 实测 agentloop 出现过单题 359s / 496s，日志里只有 2 次 LLM、零进展，
# 时间全耗在一次调用上 —— 原设计的 90×2=180s 上限被架空。
#
# 200s 的取法：比常规 90s 宽出一倍多，够 8000 token 生成完；
# 又不至于让单题失控到用户/评测无法接受的量级。
EMPTY_RETRY_TIMEOUT_CEILING: float = float(
    os.getenv("LLM_EMPTY_RETRY_TIMEOUT_CEILING", "200"))

# ════════════════════════════════════════════════════════════════════
# 思维链回收（reasoning salvage）：比放大预算更对症的补救
# ════════════════════════════════════════════════════════════════════
# 【为什么需要它 —— 放大预算这条路已被实测走到尽头】
# 99 题评测里触发了 75 次放大重试，**全部**放大到上限 8000，
# 仍有 23 次最终为空。逐步加码的历史更说明问题：
#     max_tokens=2500 → reasoning 顶到 2500
#     max_tokens=6000 → reasoning 顶到 6000~6106
# 也就是说思维链长度**不是题目难度决定的固定值，而是跟着预算走**。
# "给够预算"在共享预算的推理模型上不存在稳定解 —— 加到 12000
# 同样会被吃光，只是更慢更贵。
#
# 【关键观察：思维链没白写，只是没写完】
# 实测 content='' 时 `reasoning_content` 里躺着 3000~4900 字的
# 完整推理，结论往往已经推出来了，只差最后那句话没预算写。
#
# 【回收的做法】把思维链当作 assistant 消息回灌，再要一句结论。
# 因为分析已在上下文里，模型不再重新推导，思维链急剧收缩：
#     首次:  reasoning 4217 字 → content 0
#     回收:  reasoning  116 token → content 正确 ✅
#
# 【实测对比（8 次难题采样）】
#     放大到 8000 : 75s，仍然失败
#     思维链回收  : 10s，成功率 5/8 (62.5%)
# 快 7 倍且真能救回，所以**回收优先、放大兜底**。
#
# 【为什么不完全取代放大】
# 回收是**概率性**的 —— 同一配置下重复实测得过 0/3 也得过 2/3，
# 因为模型可能在复述分析时又开启一轮长思维链。两者失败模式不同，
# 串起来比单用任何一个都稳。
RECOVER_FROM_REASONING: bool = os.getenv(
    "LLM_RECOVER_FROM_REASONING", "true").lower() not in ("0", "false", "no")

# 回灌思维链的截取长度（字符）。取尾部而非头部：结论在末尾。
# 2500 是实测够用的值 —— 再长会让回收调用自身的输入过大而变慢。
REASONING_SALVAGE_CHARS: int = int(
    os.getenv("LLM_REASONING_SALVAGE_CHARS", "2500"))

# 回收调用的 max_tokens。
#
# ⚠️ **加大这个值没有用** —— 实测同一道题在 1500 / 3000 / 4000
# 三个预算下，reasoning 都恰好吃满全部预算（1500/3000/4000）后返回空。
# 这又一次验证了同一个规律：**思维链长度跟着预算走**，不是题目难度
# 决定的定值。所以回收能不能成功取决于**模型会不会重新思考**（由
# 措辞控制），而不是给它多少预算。保持 1500 只是为了控制失败时的浪费。
REASONING_SALVAGE_MAX_TOKENS: int = int(
    os.getenv("LLM_REASONING_SALVAGE_MAX_TOKENS", "1500"))

# 要结论时的措辞。
#
# 【措辞是回收成败的**唯一**有效变量】同一道题、同一份思维链、
# 三种预算下的 A/B：
#     "不要重新推导，用一句话给出结论"        → 0/3 成功
#     "**禁止重新推导、禁止再思考**，立即写出"   → 2/3 成功
#                                     （reasoning 1500 → 407）
# "不要"是建议，"禁止…立即"是指令；后者能真把思维链压住。
# 同时约束"一句话"也有效（实测 reasoning 716 → 491），因为它附带
# 限定了输出规模。
REASONING_SALVAGE_HINT: str = (
    "基于你上面已完成的分析，**禁止重新推导、禁止再思考**，"
    "立即用一句话写出最终结论。"
)

DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_API_KEY_ENV: str = "DEEPSEEK_API_KEY"

OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_API_KEY_ENV: str = "OPENAI_API_KEY"

# 内部网关地址不写入仓库：未设置环境变量时该 provider 不可用，
# 需要使用时显式 export TOKENVERSE_BASE_URL。
TOKENVERSE_BASE_URL: str = os.getenv("TOKENVERSE_BASE_URL", "")
TOKENVERSE_API_KEY_ENV: str = "TOKENVERSE_API_KEY"


# ---------- 各阶段配置 ----------
# key = stage 名称；约定的 stage：
#   "router"          : 工具路由（tool_router.py）
#   "rewriter"        : Query 改写（query_rewriter.py）
#   "summary"         : 最终回答（agent.py）
#   "fallback_rewriter": 当 rewriter 模型不可用时的兜底（可选）
#
# 想新增阶段直接加 key，业务里用 get_stage_config("xxx") 读取。
STAGES: dict[str, dict[str, Any]] = {
    "router": {
        "provider": "ollama",         # 决策框架
        "model": "qwen3:4b-instruct-2507-q8_0",
        "base_url": OLLAMA_HOST,
        "api_key_env": "",
        "temperature": 0.0,           # 路由要确定性
        "extra": {"think": False},
    },
    # "rewriter": {
    #     "provider": "ollama",
    #     "model": "qwen3:4b-instruct-2507-q8_0",
    #     "base_url": OLLAMA_HOST,
    #     "api_key_env": "",
    #     "temperature": 0.2,
    #     "extra": {"think": False},
    # },
    "rewriter": {                   # 可切换成tokenverse方式
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.2,
        # 这里**故意留空**：`think` 是 ollama/qwen3 专属参数。
        # 虽然 llm_client._openai_safe_extra() 已经会兜底剔除它，
        # 但配置层就不该带上与当前 provider 无关的字段。
        "extra": {},
    },
    "summary": {                   # 可切换成tokenverse方式
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.7,
        "extra": {},
    },
    # "summary": {
    #     "provider": "openai",         # DeepSeek 走 openai 兼容协议
    #     "model": "deepseek-v4-flash",
    #     "base_url": DEEPSEEK_BASE_URL,
    #     "api_key_env": DEEPSEEK_API_KEY_ENV,
    #     "temperature": 0.7,
    #     "extra": {},
    # },
    # ════════════════════════════════════════════════════════════════
    # 多智能体角色（pipeline/agent_loop.py）
    # ════════════════════════════════════════════════════════════════
    # 五个角色共享同一份 provider/model 配置（parameter sharing），
    # 只靠 prompts.py 里的 system prompt 区分职责。单独列成 stage 的
    # 收益是**可以按角色独立调参/换模型**而不用改任何业务代码：
    #   - planner / search_agent / update_agent 是**决策类**，要低温度，
    #     输出短（一行 JSON 或一个标签），适合换成更便宜的小模型；
    #   - summary_extract 是**抽取类**，温度必须接近 0，
    #     因为它的产出会成为后续所有跳的推理前提，一旦幻觉就全链路污染；
    #   - verifier 是**判别类**，同样要确定性。
    #
    # ⚠️ 温度全部显著低于 summary(0.7)：那是"组织语言"，
    # 这些是"做判断"。判断类任务的随机性只会带来解析失败和摇摆。
    "planner": {
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.3,
        "extra": {},
    },
    "search_agent": {
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.0,
        "extra": {},
    },
    "summary_extract": {
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.0,
        "extra": {},
    },
    "update_agent": {
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.0,
        "extra": {},
    },
    "verifier": {
        "provider": "openai",
        "model": "deepseek-v4-pro",
        "base_url": TOKENVERSE_BASE_URL,
        "api_key_env": TOKENVERSE_API_KEY_ENV,
        "temperature": 0.0,
        "extra": {},
    },
    # 示例：想给 summary 阶段挂一个备份 OpenAI 模型，可以这样写：
    # "summary_backup": {
    #     "provider": "openai",
    #     "model": "gpt-4o-mini",
    #     "base_url": OPENAI_BASE_URL,
    #     "api_key_env": OPENAI_API_KEY_ENV,
    #     "temperature": 0.7,
    #     "extra": {},
    # },
}


# ---------- 工具函数 ----------
def get_stage_config(stage: str) -> dict[str, Any]:
    """读取某个 stage 的配置；缺失则报错。"""
    if stage not in STAGES:
        raise KeyError(
            f"未配置的 stage: {stage}。可选: {list(STAGES.keys())}。"
            f"请在 configs.models_config.STAGES 中新增。"
        )
    # 返回浅拷贝，避免外部误改全局配置
    return dict(STAGES[stage])


def override_stage(stage: str, **kwargs: Any) -> None:
    """运行期临时覆盖某个 stage 的字段（一般用于调试/单测）。"""
    if stage not in STAGES:
        STAGES[stage] = {}
    STAGES[stage].update(kwargs)


def list_stages() -> list[str]:
    return list(STAGES.keys())


def local_stages() -> list[str]:
    """列出所有跑在**本地 ollama** 上的 stage（即需要预热的那些）。

    远端 openai 兼容服务（DeepSeek / OpenAI）的模型常驻由服务方保证，
    客户端预热只会白花一次 token，所以这里只筛 provider == "ollama"。
    """
    return [s for s, cfg in STAGES.items() if cfg.get("provider") == "ollama"]
