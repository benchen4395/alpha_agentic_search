#!/usr/bin/env python3
"""概念图生成（gpt-image-2）

    Figure 0  调用次数放大机制示意（论文 Introduction 的 teaser）

用法：
    python3 evals/paper_concept_figures.py            # 生成全部
    python3 evals/paper_concept_figures.py --only 0
    python3 evals/paper_concept_figures.py --only 0 --n 3   # 出 3 版挑一版

════════════════════════════════════════════════════════════════════
⚠️ 这个脚本**只画概念图/机制示意图**，绝不画数据图
════════════════════════════════════════════════════════════════════
数据图（Fig 1-3）在 `paper_figures.py`，用 matplotlib 从实测数据生成。
理由不是风格偏好，是正确性：

  1. 生成模型会**编造数值和刻度**。审稿人复核时拿不出对应的数据，
     这在学术上等同于伪造图表。
  2. 生成模型的文字渲染不可靠（尤其公式、下标、中文），会出现
     拼写错误和乱码 —— 而数据图的轴标签必须精确。
  3. 数据图必须可重跑：数据更新后图要自动跟着变。P0/P1 实验还在
     跑，Fig 1-3 之后都要重新生成。

概念图不涉及数值，只表达逻辑结构，适合用生成模型做初稿。但即便如此：

  ⚠️ 产出**必须人工检查文字**。gpt-image-2 对长文本和公式的渲染
     经常出错（字母缺失、公式符号错位）。本脚本刻意把提示词里的
     文字压到最少，并在每张图生成后打印检查清单。

  ⚠️ 若图中文字出错且反复重试无改善，正确做法是改用 matplotlib /
     TikZ 手绘，而不是凑合用一张有错别字的图投稿。
════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import argparse
import base64
import os
import sys

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "out", "figures")
os.makedirs(OUTDIR, exist_ok=True)

BASE_URL = "https://INTERNAL_GATEWAY_REDACTED"
MODEL = "gpt-image-2"


def _load_key() -> str:
    """取 TOKENVERSE_API_KEY。

    优先环境变量；没有就从 ~/.bash_profile 精确抓一行。
    不整体 source profile —— 它内含 conda init 块，在严格模式下
    会因引用未定义变量而静默退出（本仓库已踩过多次）。
    """
    k = os.environ.get("TOKENVERSE_API_KEY")
    if k:
        return k
    path = os.path.expanduser("~/.bash_profile")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("export TOKENVERSE_API_KEY="):
                    v = s.split("=", 1)[1].strip()
                    return v.strip("\"'")
    except OSError:
        pass
    raise SystemExit("❌ 未找到 TOKENVERSE_API_KEY（环境变量或 ~/.bash_profile）")


def gen(prompt: str, name: str, n: int = 1, size: str = "1536x1024") -> list[str]:
    """生成图像并落盘，返回文件路径列表。

    size 默认用 1536x1024 横版：论文里的机制示意图通常跨双栏，
    方形图插进去会在上下留大片空白。
    """
    import openai

    client = openai.OpenAI(api_key=_load_key(), base_url=BASE_URL)

    # ⚠️ 网关不支持批量：传 n>1 会被拒
    #     400 invalid_request: "n must be 1 (Nexara reverse-image MVP
    #     does not batch)"
    # 所以多版本必须靠**多次调用**拿，不能靠一次请求要 n 张。
    # 这也意味着多版之间没有共享随机种子，差异会比同批次更大 ——
    # 对"出几版挑一版"这个用途来说反而是好事。
    paths = []
    for i in range(n):
        print(f"  调用 {MODEL}  ({i + 1}/{n}) size={size} …", flush=True)
        resp = client.images.generate(
            model=MODEL, prompt=prompt, n=1, size=size)
        suffix = "" if n == 1 else f"_v{i + 1}"
        p = os.path.join(OUTDIR, f"{name}{suffix}.png")
        with open(p, "wb") as f:
            f.write(base64.b64decode(resp.data[0].b64_json))
        paths.append(p)
        print(f"  ✓ {p}")
    return paths


# ════════════════════════════════════════════════════════════════════
# Figure 0：调用次数放大机制
# ════════════════════════════════════════════════════════════════════
# 这是论文最该有一张图却最难用数据图表达的内容：它是一个**机制**，
# 不是一组数字。要表达的三件事：
#   ① 两臂的调用次数差 6.6 倍（1 次 vs ~7 次）
#   ② 每次调用都有独立的中招概率 p
#   ③ 于是整题中招率从 p 变成 1-(1-p)^k，差距被放大
# 并点出结论：偏差方向恒定指向"调用多的臂更差"。
#
# 提示词写法上的三个刻意选择：
#   * 明确要求 flat vector / black and white —— 期刊多为灰度印刷，
#     彩色图在印刷版会变成难以分辨的灰块。
#   * 文字压到最少且全用短英文词。gpt-image-2 渲染长句和公式容易出错，
#     公式留给 LaTeX 在图注里写。
#   * 明确说 "no numbers on any axis" —— 防止模型自己编数据。
FIG0_PROMPT = """
A clean, minimal, flat vector-style technical diagram for an academic paper.
Black line art on pure white background. No color, no gradients, no shadows,
no 3D effects. Thin uniform stroke weight. Lots of white space.

Layout: two horizontal lanes stacked vertically, clearly separated.

TOP LANE, labeled "baseline": a single rounded rectangle box labeled "LLM".
One arrow enters from the left, one arrow exits to the right.

BOTTOM LANE, labeled "agent loop": a horizontal chain of seven identical
small rounded rectangle boxes, each labeled "LLM", connected left to right
by short arrows. One arrow enters the chain from the left, one exits right.
Above the chain, a thin curly brace spanning all seven boxes.

On a few of the seven boxes in the bottom lane, and on no box in the top
lane, draw a small X mark in the corner to indicate a failed call.

Style reference: figures from a machine learning conference paper.
Technical, sparse, precise. No decorative elements, no icons, no people,
no computer illustrations, no cartoon style.

Keep text to an absolute minimum: only the words "baseline", "agent loop",
and "LLM". Do not draw any axes. Do not draw any numbers or percentages.
Do not draw any mathematical formulas or equations.
""".strip()


def figure0(n: int = 1):
    print("Figure 0  调用次数放大机制示意")
    paths = gen(FIG0_PROMPT, "fig0_amplification_concept", n=n)
    print()
    print("  ⚠️ 必须人工检查以下几点（gpt-image-2 常在这些地方出错）：")
    print("     □ 下方链条是否正好 7 个盒子（不能多也不能少）")
    print("     □ 文字是否拼写正确：baseline / agent loop / LLM")
    print("     □ 是否混入了编造的数字、百分比或坐标轴")
    print("     □ 是否仍是纯黑白（彩色图在灰度印刷会糊成一团）")
    print("     □ 上方 lane 不应有 X 标记")
    print()
    print("  若文字出错且重试无改善 → 改用 matplotlib/TikZ 手绘，")
    print("  不要凑合用一张有错别字的图投稿。")
    return paths


FIGURES = {"0": figure0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(FIGURES))
    ap.add_argument("--n", type=int, default=1,
                    help="每张图出几版（挑一版用）。概念图建议 2~3 版。")
    args = ap.parse_args()

    print(f"概念图输出目录 → {OUTDIR}\n")
    targets = [args.only] if args.only else sorted(FIGURES)
    for t in targets:
        FIGURES[t](n=args.n)


if __name__ == "__main__":
    main()
