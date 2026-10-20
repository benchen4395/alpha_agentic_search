"""受控故障注入 —— 用于验证「调用次数不对称 → 方向性测量偏差」

════════════════════════════════════════════════════════════════════════
为什么需要这个模块
════════════════════════════════════════════════════════════════════════
本仓库在跨模型对照实验中踩过 5 个缺陷（见 `evals/DATA_PROVENANCE.md`
「五个已修缺陷的共同特征」），其中 3 个**只打击 agentloop 臂**，且偏差
方向全部与「loop 有害」这个待检验假设一致。

这构成一个尖锐的方法论问题：agentloop 每题约 7 次 LLM 调用，baseline
只有 1 次。若每次调用有概率 `p` 触发某种缺陷（空答/超时/格式坏/预算
耗尽），则整题中招率为

    baseline :  P = p
    agentloop:  P = 1 - (1 - p)^k      （k ≈ 7）

而缺陷导致的失败**几乎必然被判为"答错"**，答错只会压低准确率 —— 所以
偏差方向恒定指向「调用多的臂更差」。换句话说：

    一个受污染的 harness 会自动产出"agent 无用"这个结论，
    不需要任何真实效应。零结果是这类实验设计的默认输出。

但上述论证在论文里只是**轶事 + 解析推导**：我们在自己的项目里踩了
5 个坑，并推出一个公式。审稿人会问：怎么证明这不是你们代码特别烂？
怎么证明公式真的刻画了现实？

本模块把它变成**可控因果实验**：人为按已知概率 `p` 注入故障，看实测
的臂间差值是否落在 `1-(1-p)^k` 的预测区间内。预测吻合 → 主张从轶事
升级为经过验证的因果机制。

════════════════════════════════════════════════════════════════════════
设计约束（每一条都是为了不让注入本身成为新的偏差源）
════════════════════════════════════════════════════════════════════════
① **默认完全关闭，且零开销**
   `FAULT_P <= 0` 时 `maybe_inject()` 在第一个 if 就返回，不碰 random、
   不取锁。注入代码必须对正常跑次**不可观测** —— 否则"修了一个偏差源、
   引入另一个"。

② **注入点必须是两臂共用的唯一入口**
   挂在 `llm_client.chat()` 上。若分别挂在 planner / summary 等 stage
   上，就得保证每处权重一致，这本身又成了新的不对称来源。

③ **故障形态要模仿真实缺陷，而不是抛异常**
   真实的 5 个缺陷**没有一个是抛异常**的 —— 它们都返回"看起来正常
   但内容为空/残缺"的结果，于是被静默记为答错。若注入时抛异常，
   `run_multihop_eval.py` 会把它写成 `err` 行并排除出统计，
   那就**完全测不到我们想测的偏差**（err 行会被 resume 丢弃重跑）。
   所以默认注入形态是 `empty`：返回空字符串，走和真实缺陷相同的路径。

④ **按调用计数，不按题计数**
   这正是被检验的机制本身：偏差来源于"每次调用都有独立的中招概率"。

⑤ **必须可复现**
   用独立的 `random.Random(seed)` 实例，不碰全局 random 状态
   （全局状态被检索层的采样共用，污染它会动摇检索结果）。
   种子默认由 `FAULT_SEED` 固定，同一配置重跑得到同一注入序列。

⑥ **计数器按 stage 分桶**
   事后要能核对"注入是否真的均匀落在各 stage 上"。若某 stage 被
   系统性多注入，臂间差值就不再只由调用次数比决定。
"""
from __future__ import annotations

import contextvars
import os
import random
import threading
from collections import Counter

# ════════════════════════════════════════════════════════════════════════
# 配置（全部来自环境变量，默认关闭）
# ════════════════════════════════════════════════════════════════════════
# ⚠️ 不要给 FAULT_P 一个非零默认值。这个模块会被正常跑次 import，
#    默认值写错一次就能悄悄污染一整批实验数据 —— 而这类污染恰恰是
#    本模块要研究的对象，制造它会非常讽刺。
def _env_float(name: str, default: float) -> float:
    """读浮点环境变量；非法值回落到 default 而不是炸掉。

    注入是**实验仪器**，不是业务逻辑：手滑写成 `FAULT_P=0.5%` 这种
    带单位的值时，宁可静默回落到"不注入"（并打印警告），也不要让
    一个已经跑了几小时的评测在中途崩掉。
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"[fault] ⚠️ {name}={raw!r} 不是合法浮点数，按 {default} 处理",
              flush=True)
        return default


FAULT_P: float = _env_float("FAULT_P", 0.0)
FAULT_SEED: int = int(_env_float("FAULT_SEED", 20261019))

# 故障形态：
#   empty     返回空字符串 —— 模仿真实缺陷（被静默判错，不写 err 行）
#   garbage   返回一段与问题无关的文本 —— 模仿"思维链内联进 content"
#             这类污染（qwen3:4b 实测会让答案末行被 2000 字截断决掉头）
#   truncated 返回原回答的前 50% —— 模仿预算耗尽/流式中断
#
# 【为什么要 truncated：它是前两种模式问不出来的那个问题】
# empty 和 garbage 都是 agent **可察觉**的故障：空串和"材料不足"都会
# 让 loop 判定证据不够、触发再检索。这正是 p=0.05 档测到"超补偿"
# （Δ=+7.33pp，CI 不含 0）的机制 —— 故障把 agent 推离了原本的错误路径。
#
# 但这留下一个它无法回答的问题：**超补偿是否依赖于故障可察觉？**
# 若把故障换成"看起来完整、实则缺了后半段"，agent 会把残缺内容当作
# 有效证据继续用下去，重试机制根本不会触发。
#
# 这两种故障对应现实中两类缺陷：
#   可恢复（empty/garbage）  → 调用失败、返回空、格式明显损坏
#   不可恢复（truncated）    → 预算耗尽截断、流式断连、上下文窗口溢出
# 而本项目踩过的 5 个真实缺陷里，缺陷 5（思维链吃光 num_predict）恰好
# 属于后者 —— 它返回的是"内容只剩 12 个字但格式完好"。
#
# 所以预注册的预期是：**truncated 下 η 应当显著高于 empty 下的 η**
# （更接近线性传导 η≈1）。若实测 η 在两种模式下相同，说明超补偿与
# 故障可察觉性无关，当前解释需要修正 —— 这是一个能证伪自己的设计。
FAULT_MODE: str = (os.getenv("FAULT_MODE") or "empty").strip().lower()

_VALID_MODES = {"empty", "garbage", "truncated"}
if FAULT_MODE not in _VALID_MODES:
    # 不静默回落：模式名拼错（比如 "truncate" 少个 d）会让整批数据
    # 实际按 garbage 跑，而日志里的 banner 照常打印你写的那个名字 ——
    # 这正是缺陷 6 那一类"代码写了但没生效"的错误。宁可立刻炸掉。
    raise ValueError(
        f"FAULT_MODE={FAULT_MODE!r} 不是合法模式，可选："
        f"{sorted(_VALID_MODES)}。拼错模式名会让整批实验静默跑错形态。"
    )

# truncated 模式保留的比例。0.5 = 保留前一半。
# 为什么是 0.5 而不是更激进的 0.1：截断得太狠，残缺内容会短到
# 看起来就是异常（答案只剩几个字），agent 反而能察觉 —— 那就退化成
# empty 模式，失去了"不可察觉"这个待检验的特性。
# 实测锚点：缺陷 5 的污染样本里 content 从 ~50 字掉到 12 字（约 24%），
# 而那一批的空答率是 27% —— 说明 24% 已经接近"可察觉"的边界。取 0.5
# 留出安全余量。
FAULT_TRUNC_KEEP: float = _env_float("FAULT_TRUNC_KEEP", 0.5)

# 只对指定 stage 注入（逗号分隔，空=全部）。
# 留这个口子是为了做"单侧打击"对照：真实缺陷 1/2/4 都只打击
# agentloop 独有的 stage，而非均匀打击所有调用。
_only = (os.getenv("FAULT_STAGES") or "").strip()
FAULT_STAGES: set[str] = {s.strip() for s in _only.split(",") if s.strip()}

_GARBAGE = ("根据检索到的证据，我需要进一步分析各项信息之间的关联性，"
            "但目前掌握的材料尚不足以支撑一个确定的结论。")

# ════════════════════════════════════════════════════════════════════════
# 状态（线程安全）
# ════════════════════════════════════════════════════════════════════════
# `run_multihop_eval.py` 的 JOBS=2 会并发跑题，检索层内部也有线程池，
# 所以计数器和 RNG 都必须上锁 —— 否则计数会丢、注入序列不可复现。
_lock = threading.Lock()
_rng = random.Random(FAULT_SEED)
_calls: Counter[str] = Counter()     # stage -> 总调用次数
_hits: Counter[str] = Counter()      # stage -> 被注入次数
_calls_arm: Counter[str] = Counter()  # arm -> 总调用次数
_hits_arm: Counter[str] = Counter()   # arm -> 被注入次数

# truncated 模式的专用计数。
# 【为什么必须单独统计】短回答截一半可能变成空串或近空串，那就退化成
# empty 模式 —— 而 truncated 实验的全部意义在于"故障不可察觉"。若有
# 相当比例的注入实际退化成了 empty，两种模式的对比就失去了意义。
# 所以这部分占比必须在报告里披露，不能埋掉。
_trunc_applied: Counter[str] = Counter()  # n / src_chars / kept_chars
_trunc_skipped: Counter[str] = Counter()  # empty_src / too_short

# 短于这个长度的回答不截断（原样放行并计数）。
# 取 40：GAIA 的正确答案多为短答案（人名/数字/日期），实测
# `Answer:` 抽取出的短答案中位数约 10~20 字符。若对这类回答截半，
# 剩下的几个字符既不像答案也不像残缺内容，agent 反而能察觉 ——
# 那就不再是"不可察觉的故障"了。
_MIN_TRUNC_LEN = 40

# 当前所处的臂。必须是 thread-local：`run_multihop_eval.py` 用
# ThreadPoolExecutor 并发跑题，若用普通全局变量，A 线程设的臂会被
# B 线程读到，计数全错。
# 【第 6 个缺陷（2026-10-20 发现）】这里原来用 threading.local()，导致
# by_arm 永远是 {"unknown": ...}。原因不是 set_arm 没被调用，而是
# `run_multihop_eval.py` 的 LLM 调用跑在 ThreadPoolExecutor（_LLM_POOL,
# max_workers=4）里：set_arm() 在**主线程**设置，而 maybe_inject() 在
# **工作线程**读取。threading.local 按线程隔离，工作线程看不到主线程的值。
#
# 后果：per-arm 读数（本实验的核心观测量）从未生效，三档 faultstats 的
# by_arm 全部是 unknown。所幸论文主结论不依赖它（k 逐行取自 row["llm"]），
# 但「两臂剂量是否可比」这个 P0 问题必须靠它回答，所以必须修。
#
# 修法：contextvars 会随线程池任务自动拷贝上下文，是正确的工具。
_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("fault_arm", default="unknown")


def set_arm(arm: str | None) -> None:
    """声明当前线程正在跑哪个臂。

    【为什么必须按臂拆分计数】本实验要验证的公式是
        baseline : P = p          agentloop: P = 1-(1-p)^k
    而 k 是**每臂各自**的调用数。若只记总数，就只能算出一个混合的
    平均调用数，无法分别对两臂验证公式 —— 整个实验的核心读数就没了。

    冒烟测试实测：3 题共 21 次调用（baseline 3 次 + agentloop 18 次），
    混在一起是 3.5 次/行，这个数字对任何一臂都不成立。
    """
    _ctx.set(arm or "unknown")


def enabled() -> bool:
    return FAULT_P > 0.0


class _TruncateLater:
    """哨兵：表示"这次调用中招了，但要先拿到真实回答再截断"。

    【为什么 truncated 必须两阶段】empty/garbage 都能在**调用前**直接
    造出来，但截断需要被截断的对象 —— 必须先真的调一次 LLM。

    代价是 truncated 模式**不省钱**（照常付全额 token），这与 empty
    模式不同。但这是正确性的必要代价：若用"返回一段固定的半截文本"
    来伪造截断，就变成了 garbage 模式的变体，测不到"模型本来答对了、
    被截断后答错"这个真正要测的因果链。
    """
    __slots__ = ()


TRUNCATE_LATER = _TruncateLater()


def maybe_inject(stage: str) -> str | _TruncateLater | None:
    """按概率决定是否注入故障。

    三种返回值，调用方必须分别处理：
      * `None`              放行，继续走真实 LLM 调用
      * `TRUNCATE_LATER`    中招且模式为 truncated —— 调用方应**正常调用
                            LLM**，拿到结果后交给 `truncate()` 处理
      * 其他字符串          中招，调用方直接返回它，不要再调 LLM

    ⚠️ 必须用 `is not None` 判断，不能用真值判断 —— `empty` 模式返回
    的就是空字符串 `""`，真值判断会把"注入成功"误读为"未注入"。

    ⚠️ 判 `TRUNCATE_LATER` 必须用 `is`，不能用 `==` —— 它是哨兵对象，
    用 `==` 会在与字符串比较时走到 `str.__eq__` 而静默返回 False。
    """
    # 快速路径：未启用时不碰锁、不碰 RNG，保证正常跑次零开销且
    # 不扰动任何随机序列。
    if FAULT_P <= 0.0:
        return None
    if FAULT_STAGES and stage not in FAULT_STAGES:
        return None

    with _lock:
        arm = _ctx.get() or "unknown"
        _calls[stage] += 1
        _calls_arm[arm] += 1
        hit = _rng.random() < FAULT_P
        if hit:
            _hits[stage] += 1
            _hits_arm[arm] += 1

    if not hit:
        return None
    if FAULT_MODE == "empty":
        return ""
    if FAULT_MODE == "truncated":
        return TRUNCATE_LATER
    return _GARBAGE


def truncate(text: str) -> str:
    """把真实回答截成前 `FAULT_TRUNC_KEEP` 比例。

    【按字符切，不按 token 切】按 token 切需要引入 tokenizer，而不同
    基座的 tokenizer 不同 —— 那会让"截断强度"在模型间不可比，又引入
    一个新的不对称来源。按字符切虽然与真实的预算截断不完全等价，但
    它在所有模型上是同一把尺子。

    【不在边界做任何修补】真实的预算截断就是从中间硬断的：不补标点、
    不回退到句子边界。刻意修补会让残缺内容"看起来更完整"，反而偏离
    被模仿的真实缺陷。

    【为什么要兜住短文本】若回答本就只有几个字，截一半后可能变成空串，
    那就退化成 empty 模式了 —— 两种模式的区别（可察觉 vs 不可察觉）
    会被悄悄抹掉。所以短于 `_MIN_TRUNC_LEN` 的回答原样放行，并单独
    计数，报告里必须披露这部分占比。
    """
    if not text:
        with _lock:
            _trunc_skipped["empty_src"] += 1
        return text
    if len(text) < _MIN_TRUNC_LEN:
        with _lock:
            _trunc_skipped["too_short"] += 1
        return text
    keep = max(1, int(len(text) * FAULT_TRUNC_KEEP))
    with _lock:
        _trunc_applied["n"] += 1
        _trunc_applied["src_chars"] += len(text)
        _trunc_applied["kept_chars"] += keep
    return text[:keep]


def stats() -> dict:
    """导出计数，供评测脚本落盘核对。

    `observed_p` 是**实际**注入率。它与设定的 `FAULT_P` 可能有偏差
    （有限样本），报告时必须用实测值而非设定值去对预测公式 ——
    否则会把采样误差算到模型头上。
    """
    with _lock:
        calls = dict(_calls)
        hits = dict(_hits)
        calls_arm = dict(_calls_arm)
        hits_arm = dict(_hits_arm)
        tr_ap = dict(_trunc_applied)
        tr_sk = dict(_trunc_skipped)
    tc = sum(calls.values())
    th = sum(hits.values())

    # 按臂反推每题调用数 k 与整题中招率，这是验证公式的核心读数。
    # 注意 `calls_per_row` 要用该臂自己的行数做分母，不能用总行数。
    per_arm = {}
    for arm, c in calls_arm.items():
        h = hits_arm.get(arm, 0)
        per_arm[arm] = {
            "calls": c,
            "hits": h,
            "observed_p": (h / c) if c else 0.0,
        }

    out = {
        "fault_p": FAULT_P,
        "fault_mode": FAULT_MODE,
        "fault_seed": FAULT_SEED,
        "fault_stages": sorted(FAULT_STAGES) or None,
        "calls_total": tc,
        "hits_total": th,
        "observed_p": (th / tc) if tc else 0.0,
        "calls_by_stage": calls,
        "hits_by_stage": hits,
        # ⚠️ 下面这两项是本实验的核心读数：公式里的 k 是**每臂各自**
        # 的每题调用数，混合统计出来的平均值对任何一臂都不成立。
        "by_arm": per_arm,
    }

    # truncated 模式的退化披露。
    # 【为什么必须披露】短回答不截断（原样放行），这意味着实际注入率
    # 低于名义命中率。若不披露，读者会按 observed_p 去对预测公式，
    # 而分母里包含了一批"命中但未生效"的调用 —— 会系统性高估容错能力。
    if FAULT_MODE == "truncated":
        ap = tr_ap.get("n", 0)
        sk = sum(tr_sk.values())
        src = tr_ap.get("src_chars", 0)
        kept = tr_ap.get("kept_chars", 0)
        out["truncation"] = {
            "keep_ratio_config": FAULT_TRUNC_KEEP,
            "min_len_threshold": _MIN_TRUNC_LEN,
            "applied": ap,
            "skipped": tr_sk,
            # 有效注入率：真正被截断的 / 所有命中的。低于 0.9 就要警觉 ——
            # 说明很多回答短到不足以截断，实验在退化成 empty 模式。
            "effective_rate": (ap / (ap + sk)) if (ap + sk) else 0.0,
            "mean_src_chars": (src / ap) if ap else 0.0,
            "mean_kept_chars": (kept / ap) if ap else 0.0,
        }
    return out


def banner() -> str:
    """启动横幅。注入是会改变结论的操作，必须在日志里**显眼**地留痕，
    否则几个月后翻日志无法判断某份产出是否被注入过。
    """
    if not enabled():
        return ""
    tgt = ",".join(sorted(FAULT_STAGES)) if FAULT_STAGES else "ALL"
    extra = ""
    if FAULT_MODE == "truncated":
        extra = f" keep={FAULT_TRUNC_KEEP:.0%}"
    return (f"⚠️⚠️⚠️ 故障注入已启用：p={FAULT_P} mode={FAULT_MODE}{extra} "
            f"stages={tgt} seed={FAULT_SEED} —— 本次产出**仅供方法论实验**，"
            f"不可用作模型能力结论")
