# pipeline/budget.py
"""预算控制器：给多跳 loop 套上 wall-clock + LLM 调用数的双重上限。

════════════════════════════════════════════════════════════════════════
为什么"单次超时"不够，必须另做整体预算
════════════════════════════════════════════════════════════════════════
`models_config` 里已经有单次调用超时（LLM_TIMEOUT_SEC=90s，流式 180s），
但它约束的是**一次**调用。引入 loop 之后，一轮 chat() 的 LLM 调用数变成

    O(跳数 × 角色数)

最坏情况 90s × 5 跳 = 450s —— 单次超时全程没被触发过，用户却等了 7 分半。
换言之：**单次超时防的是"卡死"，整体预算防的是"合法地慢"**，
两者是正交的，缺一不可。

设计取舍
--------
* **只读不抢**：Budget 不负责中断正在跑的调用（Python 线程无法安全中断，
  `ThreadPoolExecutor` 也做不到）。它提供的是**准入判定**——
  在发起下一步之前问一句 `can_afford()`，不够就停止迭代、用现有证据作答。
  这样最坏超支 = 一次调用的时长，而不是无上限。

* **降级而非报错**：预算耗尽时**不抛异常**。多跳 loop 的每一跳都是
  "锦上添花"，第 1 跳的证据本来就够回答大部分问题。耗尽预算就带着
  手头证据去 summary，是正确的降级路径；抛异常会把一个"答得不够好"
  变成"完全答不出"，是严格的劣化。

* **区分 reserve 与 spend**：`reserve()` 在发起调用**前**扣减，
  而不是等调用返回后再记账。否则并发场景下多个协程会同时通过
  `can_afford()` 检查，实际超支到 N 倍。

* **wall-clock 而非 CPU 时间**：这里的瓶颈全是网络 IO（LLM API、
  搜索引擎），CPU 时间接近 0，量它没有意义。

用法
----
    budget = Budget(max_llm_calls=8, max_seconds=60)
    while budget.can_afford("planner"):
        budget.reserve("planner")
        ...
    print(budget.snapshot())   # 可观测：花了多少、卡在哪一档
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


# ---------------- 默认预算 ----------------
# 【定值依据】
#   一轮不带 loop 的 chat 固定 3 次 LLM 调用（router / rewriter / summary）。
#   多跳 loop 每跳最多 3 次（search 决策 / summary 蒸馏 / update 状态）。
#   MAX_HOPS=3 → 3 + 3×2（第一跳复用主链路检索）≈ 9。
#   取 10 留一点余量给 verifier。
DEFAULT_MAX_LLM_CALLS: int = 10

# 【定值依据】
#   实测单次 summary 正常 3~30s、联网证据多时可到 60s。
#   多跳把总时长推高是必然的，但用户等待有心理上限。
#   取 90s：够跑完 2~3 跳（每跳 ~20s）+ 最终 summary，
#   超过就说明这题不适合继续挖，带着现有证据作答更划算。
DEFAULT_MAX_SECONDS: float = 90.0


@dataclass
class Budget:
    """一轮请求的资源预算。

    Attributes:
        max_llm_calls: LLM 调用次数上限。<=0 表示不限制。
        max_seconds:   墙钟秒数上限。<=0 表示不限制。
        llm_calls:     已消耗的调用数（由 `reserve()` 累加）。
        spent_by:      按用途分类的消耗明细，用于可观测
                       （"到底是 planner 在烧还是 verifier 在烧"）。
        exhausted_reason: 首次判定为耗尽时的原因，供 trace 展示。
    """

    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS
    max_seconds: float = DEFAULT_MAX_SECONDS

    llm_calls: int = 0
    spent_by: dict[str, int] = field(default_factory=dict)
    exhausted_reason: Optional[str] = None

    # 起始时刻。用 perf_counter 而非 time()：后者会被系统时钟调整影响。
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    # ---------------- 查询 ---------------- #
    @property
    def elapsed(self) -> float:
        """已流逝的墙钟秒数。"""
        return time.perf_counter() - self._t0

    @property
    def remaining_seconds(self) -> float:
        """剩余秒数；不限时则返回 `float('inf')`。"""
        if self.max_seconds <= 0:
            return float("inf")
        return max(0.0, self.max_seconds - self.elapsed)

    @property
    def remaining_calls(self) -> int:
        """剩余调用数；不限次则返回一个足够大的数。"""
        if self.max_llm_calls <= 0:
            return 1 << 30
        return max(0, self.max_llm_calls - self.llm_calls)

    def can_afford(self, purpose: str = "", *, calls: int = 1,
                   min_seconds: float = 0.0) -> bool:
        """判断是否还负担得起接下来这一步。

        Args:
            purpose:     用途标签，仅用于在耗尽时记录原因。
            calls:       这一步预计要花几次 LLM 调用。
            min_seconds: 这一步预计至少要花几秒。传了它就能避免
                         "只剩 2s 却发起一个平均要 20s 的调用"——
                         那样必然超支，不如直接不发起。

        Returns:
            True 表示可以继续；False 表示应当停止迭代并用现有结果收尾。
        """
        if self.max_llm_calls > 0 and self.llm_calls + calls > self.max_llm_calls:
            self._mark_exhausted(
                f"LLM 调用数耗尽（{self.llm_calls}/{self.max_llm_calls}）"
                + (f" @ {purpose}" if purpose else "")
            )
            return False

        if self.max_seconds > 0:
            need = self.elapsed + max(0.0, min_seconds)
            if need >= self.max_seconds:
                self._mark_exhausted(
                    f"墙钟耗尽（{self.elapsed:.1f}s/{self.max_seconds:.0f}s）"
                    + (f" @ {purpose}" if purpose else "")
                )
                return False

        return True

    # ---------------- 记账 ---------------- #
    def reserve(self, purpose: str = "", *, calls: int = 1) -> None:
        """在**发起调用之前**扣减额度。

        必须先扣再调，不能等调用返回后再记账 —— 否则并发时多个调用会
        同时通过 `can_afford()`，实际消耗翻倍。
        """
        self.llm_calls += calls
        if purpose:
            self.spent_by[purpose] = self.spent_by.get(purpose, 0) + calls

    def _mark_exhausted(self, reason: str) -> None:
        """只记录**第一次**耗尽的原因。

        后续的 can_afford 也会失败，但那是同一个根因的回声；
        记第一次才能准确回答"是谁把预算烧完的"。
        """
        if self.exhausted_reason is None:
            self.exhausted_reason = reason

    # ---------------- 可观测 ---------------- #
    @property
    def exhausted(self) -> bool:
        return self.exhausted_reason is not None

    def snapshot(self) -> dict:
        """导出一份可直接塞进 trace / 日志的快照。"""
        return {
            "llm_calls": self.llm_calls,
            "max_llm_calls": self.max_llm_calls,
            "elapsed_ms": int(self.elapsed * 1000),
            "max_seconds": self.max_seconds,
            "spent_by": dict(self.spent_by),
            "exhausted": self.exhausted,
            "exhausted_reason": self.exhausted_reason,
        }

    def __str__(self) -> str:
        return (
            f"Budget(calls={self.llm_calls}/{self.max_llm_calls}, "
            f"{self.elapsed:.1f}s/{self.max_seconds:.0f}s"
            + (f", 耗尽: {self.exhausted_reason}" if self.exhausted else "")
            + ")"
        )


def unlimited() -> Budget:
    """构造一个不设限的预算。

    用于单测、离线评测这类"跑多久都行"的场景 —— 比在业务代码里
    到处写 `if budget is not None` 干净。
    """
    return Budget(max_llm_calls=0, max_seconds=0.0)
