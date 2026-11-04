#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 PDF 抽回正文数字，与四期口径的权威值逐条比对。

注意：本机没有 pdftotext，PDF 抽取统一走 pymupdf。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "paper" / "main.pdf"

doc = pymupdf.open(PDF)
txt = "\n".join(p.get_text() for p in doc)
# 抽取会把 "120 of 156" 断行成 "120 of\n156"，也可能在数字间插入换行，
# 因此比对前先压平空白，并额外准备一个"去掉所有空白"的版本。
flat = re.sub(r"\s+", " ", txt)
tight = re.sub(r"\s+", "", txt)

# 四期口径下必须出现的关键值
MUST = [
    # 触发 / 清洁合并
    ("120 of 156", "四期触发组合并"),
    ("3 of 307", "四期清洁组合并"),
    ("76.92", "触发组百分比"),
    ("0.98", "清洁组百分比"),
    ("463", "四期总调用数"),
    # 逐期
    ("12/12", "E1 触发组"),
    ("19/24", "E2 触发组"),
    ("52/60", "E3 触发组"),
    ("37/60", "E4 触发组"),
    # 强触发
    ("64 of 78", "强触发合并"),
    ("82.05", "强触发百分比"),
    ("0.721", "Wilson 下界"),
    ("0.890", "Wilson 上界"),
    ("36.7", "强触发跨度"),
    # 仅配置 A（E1–E3，无节点变更窗口）
    ("83/96", "E1-E3 触发组"),
    ("86.46", "E1-E3 触发组百分比"),
    ("3/188", "E1-E3 清洁组"),
    ("1.60", "E1-E3 清洁组百分比"),
    # 趋势与检验
    ("0.0016", "四期趋势 p"),
    ("0.0014", "强触发趋势 p"),
    ("0.0074", "合并转移符号检验"),
    ("0.016", "Wilcoxon p"),
    ("0.017", "符号检验 p"),
    ("0.031", "18/18 vs 46/60"),
    ("0.014", "16/16 vs 6/10"),
    ("0.005", "0/4 vs 9/10"),
    ("0.0031", "E3→E4 相邻步"),
    ("0.55", "同一后端内强触发"),
    ("0.22", "等精度受限符号检验"),
]

# 旧六期口径的数值，必须彻底消失
BAD = [
    "181 of", "276", "547", "643",
    "69.57", "73.33", "33.33", "68.33",
    "86 of 108", "96 of 138",
    "41/60", "20/60",
    "45/48", "93.75", "0.0088",
    "5.53", "5.31", "3.41", "0.00066",
    "six epochs", "five epochs", "Epoch 5", "Epoch 6",
]


def present(pat: str) -> bool:
    """数字既可能被断行切开，也可能被 PDF 抽取插入空格，两种都算命中。"""
    return pat in flat or pat.replace(" ", "") in tight


def main() -> int:
    print("### 旧六期数值残留")
    bad_hit = 0
    for b in BAD:
        if b.isdigit():
            # 避免把 2410.21276 这类 arXiv 编号误判为旧值
            n = len(re.findall(r"(?<![\d.])" + b + r"(?![\d.])", flat))
        else:
            n = flat.count(b)
        if n:
            bad_hit += 1
            print("  [残留] %-16s x%d" % (b, n))
    if not bad_hit:
        print("  无残留")

    print()
    print("### 四期关键值")
    missing = []
    for val, desc in MUST:
        ok = present(val)
        print("  %-10s %-8s %s" % (val, "OK" if ok else "MISSING", desc))
        if not ok:
            missing.append(val)

    print()
    print("### 图内刻度（应为纯文本 epoch 1..4）")
    fig = ROOT / "paper" / "fig_signature4.pdf"
    if fig.exists():
        fd = pymupdf.open(fig)
        spans = [s for b in fd[0].get_text("dict")["blocks"]
                 for l in b.get("lines", []) for s in l["spans"]]
        labels = [s["text"].strip() for s in spans
                  if s["text"].strip().startswith("epoch")]
        math_t = [s["font"] for s in spans
                  if s["font"].startswith("Cmmi") and s["text"].strip() == "t"]
        print("  刻度标签:", labels)
        print("  math 字体 't' 字形:", "无" if not math_t else math_t)
    else:
        print("  缺图:", fig.name)

    print()
    print("### 汇总")
    print("  残留项 %d，缺失项 %d" % (bad_hit, len(missing)))
    return 0 if (bad_hit == 0 and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())
