#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四期的权威读取层 —— 单一事实来源。

用途：论文里出现的每个期际数字都必须经过这里，避免像之前那样把
`epoch_20261026_reps10.json`（10-26 的 10 次补充实验，不在期序列里）
误当作 Epoch 2（10-25，每格 4 次）。

元组约定：本模块统一返回 (blank, total)。
    EPOCH1/EPOCH2 在 analysis_new_epochs.py 里存的是 (total, blank)，
    这里在入口处翻转，之后一律 (blank, total)。

来源：
    E1 = analysis_new_epochs.EPOCH1   (Oct 14, 2 reps/cell)
    E2 = analysis_new_epochs.EPOCH2   (Oct 25, 4 reps/cell)
    E3 = epoch_20261027_reps10.json   (Oct 27, 10 reps/cell)

当前启用三期。Oct 28 / Oct 30 两期因后端节点变更作废；Oct 31 新采的一期
数据完整但归属待定（见下方 REPS10 注释），尚未进入任何论文数字。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"

ORDER = ["①旧标签+证据", "③仅旧标签", "②无trace+证据",
         "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
NAMED = {"①旧标签+证据", "③仅旧标签"}
CLEAN = {"②无trace+证据", "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"}

# 10-28 与 10-30 两期落在后端节点变更窗口内，已移入 _void_node_change/ 作废。
#
# 2026-10-31 新采的 epoch_20261031_reps10.json 暂不启用：其 158/180 条记录
# 落在 10-31 00:29–00:57，距 10-30 18:00 那次变更结束仅 6.5 小时，节点是否
# 已完全稳定尚未确认。等 11-01 的节点核查结论出来后再决定是否纳入。
REPS10 = {
    3: "epoch_20261027_reps10.json",
}

# 待定：epoch_20261031_reps10.json（180 次调用，σ 53/53，尚未获准使用）

_probe = importlib.util.spec_from_file_location(
    "_ane", str(Path(__file__).resolve().parent / "analysis_new_epochs.py"))
_ane = importlib.util.module_from_spec(_probe)
_probe.loader.exec_module(_ane)


def _from_hardcoded(table):
    """(total, blank) -> {(cid, variant): (blank, total)}"""
    return {k: (b, n) for k, (n, b) in table.items()}


def _from_json(fname):
    agg = {}
    for r in json.loads((BD / fname).read_text()):
        if "blank" not in r or r.get("error"):
            continue
        a = agg.setdefault((r["cid"], r["variant"]), [0, 0])
        a[0] += 1 if r["blank"] else 0
        a[1] += 1
    return {k: (v[0], v[1]) for k, v in agg.items()}


def cells(epoch):
    """{(cid, variant): (blank, total)}"""
    if epoch == 1:
        return _from_hardcoded(_ane.EPOCH1)
    if epoch == 2:
        return _from_hardcoded(_ane.EPOCH2)
    return _from_json(REPS10[epoch])


def by_variant(epoch):
    """{variant: (blank, total)}，跨三题合并。"""
    agg = {}
    for (cid, v), (b, n) in cells(epoch).items():
        a = agg.setdefault(v, [0, 0])
        a[0] += b
        a[1] += n
    return {k: (v[0], v[1]) for k, v in agg.items()}


def group(epoch, names):
    bv = by_variant(epoch)
    b = sum(v[0] for k, v in bv.items() if k in names)
    n = sum(v[1] for k, v in bv.items() if k in names)
    return b, n


def strong(epoch):
    """强触发变体 (i) 的 (blank, total)，供趋势检验使用。"""
    return by_variant(epoch)["①旧标签+证据"]


ALL = (1, 2, 3)
