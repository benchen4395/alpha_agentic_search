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


def check(env_name: str, model: str = PROBE_MODEL) -> tuple[bool, str]:
    """返回 (是否可用, 说明)。"""
    key = os.getenv(env_name, "")
    if not key:
        return False, "未设置"
    cli = OpenAI(base_url=BASE_URL, api_key=key,
                 timeout=TIMEOUT, max_retries=0)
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
        # 必须把失败原因**分类**，不能只打原文。三种失败的处置完全不同：
        #   402 额度耗尽      → 等重置，或换 key
        #   403 体验版打闭源  → 这把 key 永远打不通这个模型，换 key 或弃该模型
        #   404 模型名不存在  → 是**我写错了名字**，不是 key 的问题
        # 上一版只打 msg[:120]，于是 403 被读成"充值没到账"，白问了一轮人。
        if "402" in msg:
            why = "额度耗尽"
        elif "闭源" in msg:
            why = "key 等级不足（体验版不支持闭源模型）"
        elif "403" in msg:
            why = "无权限（403）"
        elif "404" in msg:
            why = "模型名不存在（404）—— 检查拼写，不是 key 的问题"
        else:
            why = msg[:90]
        return False, why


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
