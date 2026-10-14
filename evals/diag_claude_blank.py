# -*- coding: utf-8 -*-
"""定位 claude-opus-5 在 agentloop 臂确定性返回空答案的根因。

════════════════════════════════════════════════════════════════════
已经确认的事实
════════════════════════════════════════════════════════════════════
  · agentloop 空答案 53/232 (22.8%)，baseline 只有 3/230 (1.3%)
  · 日志显示 llm_client 的「原样重发」触发 63 次，只救回 6 次，
    57 次重发后仍空 —— 不是随机抖动，是**确定性**空响应
  · 两臂作答复用同一个 `_answer_with_block()`、同一个 summary prompt、
    同一个 max_tokens，唯一差异是 agentloop 在证据块前面多拼了一段
    `<reasoning_trace>`（见 run_multihop_eval.py:293）

════════════════════════════════════════════════════════════════════
本脚本要分辨的三种可能
════════════════════════════════════════════════════════════════════
  A. `<reasoning_trace>` 这个 XML 式标签本身触发 claude 的异常行为
  B. 输入**长度**超过某个阈值后 claude 返回空
  C. 证据内容里有特定文本触发安全过滤

做法：拿两 rep 都空的题，复原其 loop 轨迹，构造 4 组输入做对照：
  ① 完整 agentloop 输入（trace + 证据块）   → 预期空
  ② 去掉 trace，只留证据块                  → 若非空 ⇒ 支持 A
  ③ 只留 trace，去掉证据块                  → 定位是哪一半有问题
  ④ baseline 同题输入                        → 对照，预期非空

每组发 2 次（确认确定性），落盘完整 payload 供复查。
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/chenben.cb/Downloads/alpha_agentic_search")
sys.path.insert(0, str(ROOT))

RESULT = ROOT / "evals/out/multimodel/gaia_claude-opus-5_x2.json"
OUT = ROOT / "evals/out/blank_diag"
MODEL = "claude-opus-5"
# 两 rep 都空、即确定性空响应的题
TARGET_CIDS = ["GAIA-096", "GAIA-008", "GAIA-095"]


def load_key() -> str:
    """从 ~/.bash_profile 取 key（与 run_multimodel.sh 同一套取法）。"""
    for var in ("TOKENVERSE_API_KEY", "CLAUDE_BC_API_KEY"):
        v = os.getenv(var)
        if v:
            return v
    prof = Path.home() / ".bash_profile"
    if not prof.exists():
        return ""
    for var in ("CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY"):
        m = None
        for line in prof.read_text(errors="ignore").splitlines():
            mm = re.match(r'^export\s+%s=["\']?([^"\'\s]+)' % var, line)
            if mm:
                m = mm.group(1)
        if m:
            return m
    return ""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    key = load_key()
    if not key:
        print("❌ 取不到 API key（TOKENVERSE_API_KEY / CLAUDE_BC_API_KEY）")
        return 1
    os.environ["TOKENVERSE_API_KEY"] = key
    print("✓ key 已载入（%s…%s）" % (key[:6], key[-4:]))

    rows = json.loads(RESULT.read_text())
    # ⚠️ 结果 JSON **不存题目原文**，只有 cid；必须回题库按 cid 取。
    from evals.datasets import load_gaia
    cases = {c.cid: c for c in load_gaia()}
    print("题库载入 %d 题" % len(cases))

    from src.configs.models_config import TOKENVERSE_BASE_URL
    from openai import OpenAI
    cli = OpenAI(base_url=TOKENVERSE_BASE_URL, api_key=key,
                 timeout=300.0, max_retries=0)

    from src.configs.prompts import build_summary_system
    from evals.run_multihop_eval import _ANSWER_FORMAT_HINT
    from src.pipeline.evidence import build_user_message

    report = []
    for cid in TARGET_CIDS:
        al = next((x for x in rows if x["cid"] == cid
                   and x["arm"] == "agentloop" and x.get("blank")), None)
        bl = next((x for x in rows if x["cid"] == cid
                   and x["arm"] == "baseline"), None)
        if not al:
            print("跳过 %s：找不到空答案行" % cid)
            continue

        case = cases.get(cid)
        if not case:
            print("跳过 %s：题库里找不到" % cid)
            continue
        q = case.question
        # loop 的轨迹：hop_facts 就是 state.trajectory 的落盘形式
        facts = al.get("hop_facts") or []
        # 复刻 run_multihop_eval.py:522-526 的真实 trace 头部，
        # 不能自己拼一个近似的 —— 要测的正是这段文本的效应。
        lines = []
        for h in facts:
            ans = h.get("answer", "")
            if not h.get("grounded"):
                lines.append("（未经检索核实，仅供参考）%s" % ans)
            else:
                lines.append("%s" % ans)
        body = ("以下是多跳检索得出的中间结论。标注「未经检索核实」的条目"
                "仅为模型推测，不可直接采信。\n"
                + "\n".join(lines))
        # 旧标签（疑似触发空响应的那个）
        trace = "<reasoning_trace>\n" + body + "\n</reasoning_trace>\n\n"
        # 新标签（修复后 run_multihop_eval.py:523 实际发出的文本）
        trace_new = "【多跳检索轨迹】\n" + body + "\n【轨迹结束】\n\n"

        print("\n" + "=" * 78)
        print("%s  question=%s" % (cid, q[:60]))
        print("  hop_facts=%d 条, trace=%d 字" % (len(facts), len(trace)))

        # 关键对照：trace 有/无 × 证据块 有/无
        variants = {
            "①旧标签+证据": trace + "（证据块占位）",
            "②无trace+证据": "（证据块占位）",
            "③仅旧标签": trace,
            "④空块(基线对照)": "",
            "⑤新标签+证据": trace_new + "（证据块占位）",
            "⑥仅新标签": trace_new,
        }
        for name, block in variants.items():
            msgs = [
                {"role": "system",
                 "content": build_summary_system() + _ANSWER_FORMAT_HINT},
                {"role": "user", "content": build_user_message(q, block)},
            ]
            for attempt in (1, 2):
                try:
                    # claude-opus-5 拒收 temperature（400 deprecated）；
                    # 项目自己的 llm_client 有自愈，这里直接省掉该参数。
                    # max_tokens 给足：4000 时多个变体以 finish=length
                    # 返回空，那是预算截断，与「标签触发空响应」是两回事，
                    # 不能混在一个 "空" 里统计。
                    rsp = cli.chat.completions.create(
                        model=MODEL, messages=msgs, max_tokens=16000)
                    msg = rsp.choices[0].message
                    content = (getattr(msg, "content", None) or "").strip()
                    reason = (getattr(msg, "reasoning_content", None) or "")
                    fin = rsp.choices[0].finish_reason
                    rt = 0
                    try:
                        rt = int(rsp.usage.completion_tokens_details
                                 .reasoning_tokens or 0)
                    except Exception:
                        pass
                    flag = "空" if not content else "有答案 %d 字" % len(content)
                    print("  %-16s 第%d次 %-12s finish=%-8s reasoning=%d字/%dtok"
                          % (name, attempt, flag, fin, len(reason), rt))
                    report.append({
                        "cid": cid, "variant": name, "attempt": attempt,
                        "blank": not content, "finish_reason": fin,
                        "reasoning_chars": len(reason), "reasoning_tokens": rt,
                        "content_preview": content[:200],
                        "user_msg_chars": len(msgs[1]["content"]),
                    })
                except Exception as e:
                    print("  %-16s 第%d次 💥 %s: %s"
                          % (name, attempt, type(e).__name__, str(e)[:70]))
                    report.append({"cid": cid, "variant": name,
                                   "attempt": attempt,
                                   "error": "%s: %s" % (type(e).__name__,
                                                        str(e)[:200])})

    dst = OUT / "diag_report.json"
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n明细已存 %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
