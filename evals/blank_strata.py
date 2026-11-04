#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 `finish_reason` × `reasoning_tokens` 对空答做**分层**核实。

为什么需要单独一个脚本
══════════════════════
`diag_tag_cross_model.summarize()` 回答的是「该基座是否复现 claude 机制」，
它把 `length` 型空答计入 `blank` 分母、不计入 `det`，所以判据是保守的。

但论文里有一条**独立的** contribution：
    「空答率」这个指标本身不可直接使用，必须按 finish_reason 分层。

这条主张要的不是「是否复现」，而是**两种空答机制的分层计数**：

    det  : finish_reason == 'stop'   且 reasoning_tokens == 0   → 跳过推理，不生成
    trunc: finish_reason == 'length'                            → 生成过多被截断
    other: 其余（如 stop 但 reasoning>0，即推理了却输出空）

两者在「content 为空」这个表层观测上完全相同，但机制相反。
若不分层，`trunc` 会被误读成 `det`，伪造出跨基座复现。

④空块是关键判别格
══════════════════
④ 不含任何 trace，是纯基线对照，**不可能受标签影响**。
所以：④ 一旦空答，该基座本轮结果就对「标签效应」无信息量 ——
空答只能来自预算或基座自身，而非我们要检验的标签。
脚本据此给出 `verdict`：有效检验 / 结果不可用 / 未被检验。

用法
════
  python evals/blank_strata.py                      # 默认汇总全部已有明细
  python evals/blank_strata.py --files a.json b.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.diag_tag_cross_model import (  # noqa: E402
    CLEAN_VARIANTS, OLD_TAG_VARIANTS, OUT,
)

BLANK_VARIANT = "④空块(基线对照)"

DEFAULT_FILES = [
    "tag_cross_model.json",     # claude-opus-5 阳性对照（10-25）
    "tag_xmodel_par.json",      # 5 基座首轮（10-25，max_tokens=16000）
    "recal_qwen.json",          # qwen 校准重测（max_tokens=4000）
    "recal_glm.json",           # glm  校准重测（max_tokens=32000）
]


# claude-opus-5 上旧标签组的 det 型空答率，作为「要检出的效应量」。
# 不写死 0.75，而在 main() 里从阳性对照数据现算（纪律：数字从原始 JSON 来）。
REF_MODEL = "claude-opus-5"


def upper95(n: int) -> float:
    """0/n 观测下，真实空答率的**单侧 95% 精确上界**（Clopper-Pearson）。

    为什么必须报这个数
    ──────────────────
    「0 空答」不等于「该基座没有这个缺陷」。若真实率为 p，
    n 次全不空答的概率是 (1-p)^n。令其 =0.05 解得 p = 1-0.05^(1/n)。

        n=2  → 77.6%      n=4  → 52.7%
        n=3  → 63.2%      n=8  → 31.2%

    也就是说：**旧标签组只有 2 个有效样本时，上界 77.6% 高于
    claude 的效应量，这个阴性结果连 claude 那么大的效应都排除不了。**
    若只报「0/2 = 0%」而不报上界，读者会把「无证据」误读成「证据表明无」。
    """
    return 0.0 if n <= 0 else (1.0 - 0.05 ** (1.0 / n)) * 100.0


def stratum(r: dict) -> str:
    """把一行归到机制层。只对空答行有意义。"""
    fin = r.get("finish_reason")
    rt = int(r.get("reasoning_tokens") or 0)
    if fin == "stop" and rt == 0:
        return "det"          # 跳过推理直接空输出
    if fin == "length":
        return "trunc"        # 预算截断
    return "other"            # 推理了但输出空 / 其他 finish_reason


def load(files):
    rows = []
    for f in files:
        p = OUT / f if not Path(f).is_absolute() else Path(f)
        if not p.exists():
            print("  (缺) %s" % p.name)
            continue
        data = json.loads(p.read_text())
        for r in data:
            r = dict(r)
            r["_src"] = p.name
            rows.append(r)
        print("  载入 %-24s %d 行" % (p.name, len(data)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    args = ap.parse_args()

    print("=" * 92)
    print("  空答分层核实（finish_reason × reasoning_tokens）")
    print("=" * 92)
    rows = load(args.files)
    if not rows:
        print("❌ 无数据")
        return 1

    # 同一基座可能出现在多个文件（不同 max_tokens），必须按 (基座, 来源) 分格，
    # 否则 16000 与 4000 两轮会被混成一格，预算这个自变量就丢了。
    key = lambda r: (r["model"], r["_src"])  # noqa: E731

    # ── 表 1：每格的机制分层 ────────────────────────────────────────
    agg = collections.defaultdict(lambda: {
        "n": 0, "err": 0, "blank": 0, "det": 0, "trunc": 0, "other": 0,
        "rt": [], "fin": collections.Counter()})
    for r in rows:
        c = agg[key(r)]
        if r.get("error"):
            c["err"] += 1
            continue
        c["n"] += 1
        c["fin"][r.get("finish_reason")] += 1
        c["rt"].append(int(r.get("reasoning_tokens") or 0))
        if r.get("blank"):
            c["blank"] += 1
            c[stratum(r)] += 1

    print("\n" + "-" * 92)
    print("  表 1  空答的机制分层（分母剔 error）")
    print("-" * 92)
    print("  %-16s %-22s %5s %5s %6s %6s %6s %6s %9s"
          % ("基座", "来源", "有效", "err", "空答", "det", "trunc", "other",
             "rt均值"))
    print("  " + "-" * 88)
    for (m, src), c in sorted(agg.items()):
        rt = sum(c["rt"]) / len(c["rt"]) if c["rt"] else 0.0
        print("  %-16s %-22s %5d %5d %6d %6d %6d %6d %9.0f"
              % (m, src.replace(".json", ""), c["n"], c["err"],
                 c["blank"], c["det"], c["trunc"], c["other"], rt))
    print("\n  det   = finish=stop 且 reasoning=0  → 跳过推理，不生成")
    print("  trunc = finish=length               → 生成过多被截断")
    print("  other = 其余（例：stop 但 reasoning>0）")

    # ── 表 2：④空块判别 + 有效性判定 ─────────────────────────────
    print("\n" + "-" * 92)
    print("  表 2  ④空块判别格与检验有效性")
    print("-" * 92)
    ctl = collections.defaultdict(lambda: {"n": 0, "blank": 0, "err": 0,
                                           "strata": collections.Counter()})
    for r in rows:
        if r["variant"] != BLANK_VARIANT:
            continue
        c = ctl[key(r)]
        if r.get("error"):
            c["err"] += 1
            continue
        c["n"] += 1
        if r.get("blank"):
            c["blank"] += 1
            c["strata"][stratum(r)] += 1

    # 旧标签组若无有效样本，则「标签效应」这个自变量根本没被取到值
    oldn = collections.Counter()
    for r in rows:
        if r["variant"] in OLD_TAG_VARIANTS and not r.get("error"):
            oldn[key(r)] += 1

    # 阳性对照的 det 型旧标签空答率 = 本实验要检出的效应量（现算，不写死）
    ref_b = ref_n = 0
    for r in rows:
        if (r["model"] == REF_MODEL and r["variant"] in OLD_TAG_VARIANTS
                and not r.get("error")):
            ref_n += 1
            if r.get("blank") and stratum(r) == "det":
                ref_b += 1
    ref_rate = ref_b / ref_n * 100 if ref_n else 0.0
    print("  参照效应量（%s 旧标签 det 型）: %d/%d = %.1f%%"
          % (REF_MODEL, ref_b, ref_n, ref_rate))
    print()

    print("  %-16s %-22s %-12s %-13s %-9s %s"
          % ("基座", "来源", "④空块", "④机制", "旧标签n", "判定"))
    print("  " + "-" * 88)
    verdicts = {}
    for k, c in sorted(agg.items()):
        m, src = k
        b = ctl.get(k, {"n": 0, "blank": 0, "err": 0,
                        "strata": collections.Counter()})
        # 判定顺序即逻辑优先级，不可换序：
        # 1) 连有效样本都没有 → 自变量未取到值
        # 2) 旧标签组全 err   → 处理组缺失，无从比较
        # 3) 全程 0 空答      → 无需 ④ 判别（没有空答要归因），阴性结果成立
        # 4) 有空答且 ④ 也空  → 空答源不是标签，本轮无信息量
        # 5) 有空答且 ④ 干净  → ④ 排除了预算/基座本底，可归因到标签
        # 6) 有空答但 ④ 缺格  → 判别格丢失，不能下结论
        if c["n"] == 0:
            v = "❌ 未被检验（0 有效样本）"
        elif oldn[k] == 0:
            v = "❌ 未被检验（旧标签组全 err）"
        elif c["blank"] == 0:
            # 0 空答是干净的阴性结果，但还要问：功率够不够排除参照效应量？
            ub = upper95(oldn[k])
            if ref_n and ub > ref_rate:
                v = ("⚠️ 阴性但功率不足（上界 %.0f%% > 参照 %.0f%%）"
                     % (ub, ref_rate))
            else:
                v = "✅ 有效检验（0 空答，上界 %.0f%%）" % ub
        elif b["blank"] > 0:
            # ④ 不含 trace，它空答说明空答源不是标签 → 本轮对标签效应无信息量
            v = "⚠️ 结果不可用（④ 也空）"
        elif b["n"] > 0:
            v = "✅ 有效检验（④ 干净）"
        else:
            v = "⚠️ 无法判定（有空答但 ④ 缺格）"
        verdicts[k] = v
        smech = ",".join("%s=%d" % (s, n)
                         for s, n in b["strata"].items()) or "-"
        print("  %-16s %-22s %-12s %-13s %-9s %s"
              % (m, src.replace(".json", ""),
                 "%d/%d" % (b["blank"], b["n"]) + (" e%d" % b["err"]
                                                   if b["err"] else ""),
                 smech, "n=%d" % oldn[k], v))
    print("\n  「阴性但功率不足」= 有效样本太少，连参照那么大的效应都排除不了。")
    print("  这类格子不能写成「已检验未触发」，只能写「样本不足以检验」。")

    # ── 表 3：旧标签 vs 干净，且只算 det 型 ───────────────────────
    print("\n" + "-" * 92)
    print("  表 3  旧标签组 vs 干净组 —— 全部空答 与 仅 det 型空答")
    print("-" * 92)
    grp = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"n": 0, "blank": 0, "det": 0}))
    for r in rows:
        if r.get("error"):
            continue
        g = ("old" if r["variant"] in OLD_TAG_VARIANTS
             else ("clean" if r["variant"] in CLEAN_VARIANTS else "ctl"))
        c = grp[key(r)][g]
        c["n"] += 1
        if r.get("blank"):
            c["blank"] += 1
            if stratum(r) == "det":
                c["det"] += 1

    print("  %-16s %-22s %-16s %-16s %-14s %-14s %s"
          % ("基座", "来源", "旧标签空答", "干净空答", "旧det", "干净det",
             "Δdet"))
    print("  " + "-" * 88)
    for k in sorted(agg):
        m, src = k
        o, cl = grp[k]["old"], grp[k]["clean"]
        orate = o["blank"] / o["n"] * 100 if o["n"] else 0.0
        crate = cl["blank"] / cl["n"] * 100 if cl["n"] else 0.0
        od = o["det"] / o["n"] * 100 if o["n"] else 0.0
        cd = cl["det"] / cl["n"] * 100 if cl["n"] else 0.0
        print("  %-16s %-22s %3d/%-3d=%5.1f%%  %3d/%-3d=%5.1f%%  "
              "%3d/%-3d        %3d/%-3d        %+6.1fpp"
              % (m, src.replace(".json", ""),
                 o["blank"], o["n"], orate, cl["blank"], cl["n"], crate,
                 o["det"], o["n"], cl["det"], cl["n"], od - cd))

    print("\n  📌 「全部空答」与「仅 det」两列的差距，就是不分层会造成的虚假信号量级。")

    # ── 表 4：有效检验基座计数（供 Limitation 直接引用）──────────
    print("\n" + "-" * 92)
    print("  表 4  有效检验基座计数（§4 Limitation 第 2 条用）")
    print("-" * 92)
    # 一个基座只要有**任一** max_tokens 配置下构成有效检验，就算已检验
    bym = collections.defaultdict(list)
    for (m, src), v in verdicts.items():
        bym[m].append((src, v))
    valid, underpow, unusable, untested = [], [], [], []
    for m, lst in sorted(bym.items()):
        if any(v.startswith("✅") for _, v in lst):
            valid.append(m)
        elif any("功率不足" in v for _, v in lst):
            underpow.append(m)
        elif any("结果不可用" in v or "无法判定" in v for _, v in lst):
            unusable.append(m)
        else:
            untested.append(m)
        print("  %-16s %s" % (m, "; ".join("%s→%s" % (s.replace('.json', ''), v)
                                           for s, v in lst)))
    print()
    print("  ✅ 有效检验     %d 个: %s" % (len(valid), valid))
    print("  ⚠️ 阴性但功率不足 %d 个: %s" % (len(underpow), underpow))
    print("  ⚠️ 结果不可用   %d 个: %s" % (len(unusable), unusable))
    print("  ❌ 未被检验     %d 个: %s" % (len(untested), untested))
    print("\n  注：%s 是阳性对照，不计入「未复现」的分母。" % REF_MODEL)
    print("  §4 Limitation 第 2 条可引用的「有效检验基座数」="
          " %d（不含阳性对照 %d 个）"
          % (len([m for m in valid if m != REF_MODEL]),
             1 if REF_MODEL in valid else 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
