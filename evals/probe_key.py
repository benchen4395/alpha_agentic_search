#!/usr/bin/env python3
"""探测某个 TokenVerse key 是否**活着**（未耗尽额度）。

════════════════════════════════════════════════════════════════════════
为什么需要这个脚本（踩坑记录）
════════════════════════════════════════════════════════════════════════
`run_multimodel.sh` 原本无条件执行：

    export TOKENVERSE_API_KEY="$CLAUDE_BC_API_KEY"

当时 `CLAUDE_BC_API_KEY` 是唯一能覆盖闭源模型的 key，这么写是对的。
但额度是**按月**计的（本次耗尽后 2026-11-01 才重置），耗尽后这个
override 会把**能用的** TOKENVERSE_API_KEY 覆盖成**死的**那个 ——
整轮评测立刻全线 402。

更糟的失败形态：402 是**逐请求**返回的，脚本不会崩，会把每一行都写成
`err=402` 的垃圾数据继续跑完。实测 claude-opus-5 攒了 54 行这种废行，
而且它**不会报错**，只会让这个模型的准确率凭空掉一截。

> 规则：key 的选择必须基于**运行时探活**，不能基于"上次它更好用"。

用法:
    python evals/probe_key.py            # 打印可用 key 的**变量名**
    python evals/probe_key.py --check TOKENVERSE_API_KEY
                                         # 只探指定的，退出码 0=可用
    python evals/probe_key.py --model glm-5.3
                                         # 用**当前** key 探这个模型通不通
                                         # （两把 key 的覆盖范围不同，见下）
"""
from __future__ import annotations

import argparse
import os
import sys
import time

try:
    from openai import OpenAI
except ImportError:
    print("需要 openai SDK: pip install openai", file=sys.stderr)
    raise SystemExit(2)

BASE_URL = os.getenv("TOKENVERSE_BASE_URL",
                     "https://INTERNAL_GATEWAY_REDACTED")

# 用一个**真实存在且需要付费 key** 的模型探活。
# 不要用开源模型探：体验版 key 对开源模型是通的，探出来"可用"但一到
# 闭源模型就 403 —— 那就失去了探活的意义。
#
# ⚠️ 推论：「这把 key 可用吗」这个问题本身是**不完整**的，必须带上模型。
# 实测两把 key 的覆盖面是**交叉**的，不存在哪把更好：
#     CLAUDE_BC_API_KEY   闭源 ✅ 开源 ✅  但额度已耗尽（2026-11-01 重置）
#     TOKENVERSE_API_KEY  闭源 ❌ 开源 ✅  体验版，不支持闭源模型
# 所以 `--model` 必须能指定，否则会出现"探通了 glm 就拿去跑 claude"。
PROBE_MODEL = os.getenv("PROBE_KEY_MODEL", "claude-opus-5")

# 探活本身的代价：一条 "hi"，8 token，约 20 prompt token。
# 相比"跑完 464 题才发现 key 死了"，这个开销可以忽略。
TIMEOUT = 45.0


# 只对 429（RPM 限流）值得重试。402 是**按月**计的、403 是权限、
# 404 是名字写错，这三个重试多少次都是同一结果，纯属白等。
#
# 【踩坑记录 —— 探活自己没有重试，把秒级故障报成了永久故障】
# 编排器的注释写着"探活自带重试（3 次）"，但这里实际是 `max_retries=0`，
# 单发探一次就下结论。于是 claude-opus-5 触发熔断后，编排队列每 60s 探
# 一次、每次都撞上 429、连撞 30 次，最后写下「额度耗尽不会自愈，放弃该
# 模型」—— 而真实报错是 `429 Request was denied due to rpm limit`，
# 实测 30 秒后就恢复了。整轮 claude 补跑因此被白白丢掉。
#
# 教训：**注释描述的是意图，不是行为**。注释说"有 3 次重试"不能替代
# 代码里真的有 3 次重试。查证时以代码为准。
def check(env_name: str, model: str = PROBE_MODEL) -> tuple[bool, str]:
    """返回 (是否可用, 说明)。对 429 内置退避重试，其余失败立刻返回。"""
    key = os.getenv(env_name, "")
    if not key:
        return False, "未设置"
    cli = OpenAI(base_url=BASE_URL, api_key=key,
                 timeout=TIMEOUT, max_retries=0)
    # 退避序列 1s → 3s → 8s，合计 ~12s。RPM 是滚动窗口，十几秒足够
    # 让新窗口打开。不再拉长：探活要回答的是"现在能不能用"。
    delays = (0.0, 1.0, 3.0, 8.0)
    msg = ""
    for i, delay in enumerate(delays):
        if delay:
            time.sleep(delay)
        try:
            r = cli.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=8,
            )
            txt = (r.choices[0].message.content or "").strip()
            return True, f"OK（返回 {txt[:20]!r}）"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if i == len(delays) - 1 or not _retryable(msg):
                break
    return False, classify(msg)


def _retryable(msg: str) -> bool:
    """只有 429 值得重试。"""
    return "429" in msg or "rpm limit" in msg.lower()


def classify(msg: str) -> str:
    """把失败原因**分类**，不能只打原文。四种失败的处置完全不同：
       429 RPM 限流      → **秒级自愈**，退避重试即可，绝不能当故障放弃
       402 额度耗尽      → 按月重置，**不会自愈**，等下去毫无意义
       403 体验版打闭源  → 这把 key 永远打不通这个模型，换 key 或弃该模型
       404 模型名不存在  → 是**我写错了名字**，不是 key 的问题
    上一版只打 msg[:120]，于是 403 被读成"充值没到账"，白问了一轮人。

    ⚠️ 429 与 402 的处置是**相反**的：402 该放弃，429 该继续等。归到
    一类就会做出完全错误的决策。
    """
    if "429" in msg or "rpm limit" in msg.lower():
        return "RPM 限流（429）—— 秒级自愈，退避重试即可"
    if "402" in msg:
        return "额度耗尽"
    if "闭源" in msg:
        return "key 等级不足（体验版不支持闭源模型）"
    if "403" in msg:
        return "无权限（403）"
    if "404" in msg:
        return "模型名不存在（404）—— 检查拼写，不是 key 的问题"
    return msg[:90]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="",
                    help="只探这个变量名；可用则退出码 0")
    ap.add_argument("--model", default="",
                    help=f"用哪个模型探活（默认 {PROBE_MODEL}）")
    args = ap.parse_args()

    model = args.model or PROBE_MODEL

    # 顺序即优先级：先试 CLAUDE_BC_API_KEY（覆盖面最全：闭源+开源都能打），
    # 再退回 TOKENVERSE_API_KEY（体验版，只能打开源）。
    # 注意这里只是**候选顺序**，真正的裁决是下面的实测 —— 顺序写死没问题，
    # 探不通就会自动往下走。
    names = ([args.check] if args.check
             else ["CLAUDE_BC_API_KEY", "TOKENVERSE_API_KEY"])

    for n in names:
        ok, why = check(n, model)
        print(f"[probe_key] {n} @ {model}: {'✅' if ok else '❌'} {why}",
              file=sys.stderr)
        if ok:
            if args.check:
                return 0
            print(n)          # 供 shell 捕获
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
