# pipeline/verifier.py
"""Verifier：答案的蕴含校验 + 证据冲突消解。

════════════════════════════════════════════════════════════════════════
它补的是什么缺口
════════════════════════════════════════════════════════════════════════
改造前系统只做**引用编号有效性**校验（`answer_types.parse_citations`
检查 `[n]` 的 n 是否存在），这只能挡住"引用了不存在的第 7 条"，
挡不住两类真实的错误：

1. **不蕴含**：答案说 A，被引用的那段证据其实没说 A。
   编号是有效的，内容却对不上 —— 这是最常见的幻觉形态，
   因为模型倾向于给每句话都随手挂一个编号。

2. **证据冲突**：L2 维基说 A、L4 网页说 B。改造前这些证据被 RRF
   融合后**一起塞给 summary**，模型只能盲选或含糊其辞 ——
   系统里没有任何机制能发现"这两条证据互斥"。
   对比 Kimi-Researcher，冲突消解恰恰是它的涌现能力之一
   （聊斋那个案例：白话译文数出 6 句、文言原文数出 4 句，
   它自己发现译文把叙述句转成了引语）。

还有一类本仓库注释里已经诊断出、但当时没有手段解决的：

3. **过度引申**：`rag/retriever.py` 记录的实测 case「法国最低饮酒年龄」——
   离线聚合置信度 0.98、实词覆盖率也达标，但那篇维基条目
   **只讲欧洲通例、没点名法国**。当时的结论是"判断这段文字里有没有
   法国的那个数字本质上需要阅读理解，与其无止境调阈值，
   不如把裁量权交还用户"。
   诊断完全正确，但结论下反了：**既然需要阅读理解，就该让 LLM 去读**。
   这正是本模块存在的理由。

════════════════════════════════════════════════════════════════════════
设计取舍
════════════════════════════════════════════════════════════════════════
* **默认只观测不拦截**（`enforce=False`）。校验器本身也会误判，
  一上来就用它改写/拦截答案，风险是把对的答案判错。
  先让它在 trace 里跑一段时间、积累准确率数据，再决定是否 enforce。
  这与本仓库 `followup.should_clarify()` "已实现但默认关闭，
  待日志观测精度后开启" 的做法一致。

* **判定尺度刻意宽松**。只要**核心事实**有支撑就判 ok，
  不苛求每个修饰词都有出处。严格的蕴含判定在自然语言上假阳性极高，
  会把大量正确答案标成有问题，反而淹没真正的信号。

* **失败即通过**（fail-open）。LLM 不可用 / 解析失败时返回 ok=True。
  校验器是**质量增强**而非安全边界 —— 让它挂掉就拒答，
  等于把一个可用系统变成不可用系统。
  （注意这与 injection 防护的取向相反：那是安全边界，必须 fail-closed。）
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from src.configs.prompts import render as render_prompt
from src.core.llm_client import complete as llm_complete
from src.pipeline.budget import Budget
from src.pipeline.evidence import build_evidence_block

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# 送给校验器的证据预算。比主链路(8000)小：校验只需要核对关键事实，
# 且这是一次**额外**的 LLM 调用，输入越短越便宜。
VERIFY_EVIDENCE_CHARS: int = 4000


@dataclass
class VerifyResult:
    """校验结论。

    Fields:
        ok:       核心事实是否都有证据支撑。
        issues:   具体问题列表（哪句话没有支撑）。
        conflict: 证据间的冲突描述，无冲突则为空串。
        skipped:  是否因为预算/异常而**没有真正校验**。
                  这个字段很重要：`ok=True, skipped=True` 与
                  `ok=True, skipped=False` 的含义完全不同 ——
                  前者是"没查"，后者是"查过没问题"。
                  不区分的话，可观测数据会被系统性地高估。
        reason:   skipped 的原因。
    """

    ok: bool = True
    issues: list[str] = field(default_factory=list)
    conflict: str = ""
    skipped: bool = False
    reason: str = ""

    @property
    def has_problem(self) -> bool:
        """是否**确实**发现了问题（跳过不算）。"""
        return (not self.ok) and (not self.skipped)

    def summary(self) -> str:
        """一行人类可读摘要，供 trace / CLI 展示。"""
        if self.skipped:
            return f"已跳过（{self.reason}）"
        if self.ok:
            return "通过"
        parts = []
        if self.issues:
            parts.append(f"{len(self.issues)} 处存疑")
        if self.conflict:
            parts.append("证据冲突")
        return "、".join(parts) or "未通过"

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "issues": list(self.issues),
            "conflict": self.conflict,
            "skipped": self.skipped,
            "reason": self.reason,
        }


def verify(
    question: str,
    answer: str,
    passages,
    *,
    budget: Optional[Budget] = None,
    min_answer_len: int = 40,
) -> VerifyResult:
    """核查答案是否被证据支撑。

    Args:
        min_answer_len: 短于此长度的答案直接跳过校验。
            很短的回答通常是"资料不足，无法回答"这类拒答，
            或者是确定性工具的直接返回（"现在是 14:32"）——
            对它们做蕴含校验既没有意义，又白烧一次 LLM 调用。

    Returns:
        `VerifyResult`。**任何异常路径都返回 ok=True 且 skipped=True**
        （fail-open，见模块顶部说明）。
    """
    if not answer or len(answer.strip()) < min_answer_len:
        return VerifyResult(skipped=True, reason="答案过短")

    if not passages:
        # 没有证据就无从校验。注意这里**不能**判 ok=False：
        # 无证据作答确实可疑，但那是 `low_evidence` 该管的事，
        # 由两个机制重复报警只会制造噪声。
        return VerifyResult(skipped=True, reason="无证据")

    if budget is not None and not budget.can_afford("verifier", min_seconds=3.0):
        return VerifyResult(skipped=True, reason="预算不足")

    block, _ = build_evidence_block(passages, max_total_len=VERIFY_EVIDENCE_CHARS)
    if not block:
        return VerifyResult(skipped=True, reason="证据为空")

    if budget is not None:
        budget.reserve("verifier")

    try:
        raw = llm_complete("verifier", render_prompt(
            "verifier", question=question, answer=answer, documents=block,
        )) or ""
    except Exception as e:
        return VerifyResult(skipped=True, reason=f"{type(e).__name__}")

    m = _JSON_RE.search(raw)
    if not m:
        return VerifyResult(skipped=True, reason="解析失败")

    try:
        data = json.loads(m.group(0))
    except Exception:
        return VerifyResult(skipped=True, reason="JSON 非法")

    ok = bool(data.get("ok", True))
    issues = data.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    issues = [str(x).strip() for x in issues if str(x).strip()]

    conflict = str(data.get("conflict") or "").strip()

    # 一致性兜底：模型偶尔会给出 ok=false 但 issues 全空的输出。
    # 这种"说有问题却说不出问题"的结论没有可操作性，按通过处理 ——
    # 否则前端会显示一个空荡荡的"存疑"提示，纯属制造焦虑。
    if not ok and not issues and not conflict:
        ok = True

    return VerifyResult(ok=ok, issues=issues, conflict=conflict)


def build_caveat(result: VerifyResult, *, max_issues: int = 2) -> str:
    """把校验问题渲染成一段追加到答案末尾的提示。

    为什么是"追加提示"而不是"重写答案"：
      重写需要再调一次 LLM（贵），且重写后的答案未经校验，
      可能引入新问题 —— 校验-重写-再校验会变成一个没有终点的循环。
      追加一句坦诚的提示，把不确定性交给用户判断，
      信息量更大且成本恒定。

    `max_issues` 限制条数：列一长串存疑点等于告诉用户"整个答案都别信"，
    反而失去了指示价值。
    """
    if not result.has_problem:
        return ""

    parts: list[str] = []
    if result.conflict:
        parts.append(f"资料存在分歧：{result.conflict}")
    for issue in result.issues[:max_issues]:
        parts.append(issue)

    if not parts:
        return ""

    body = "；".join(parts)
    return f"\n\n> ⚠️ 核查提示：{body}。建议以原始来源为准。"
