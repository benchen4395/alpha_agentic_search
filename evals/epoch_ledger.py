#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全期台账 —— 把 E1–E6 与后续每一批采集放在同一张表里对比。

为什么需要这个脚本
══════════════════
`epochs.py` 只登记「已获准并入论文」的期；`analyze_e6.py` / `stability_e3_e6.py`
各自硬编码自己的文件映射，彼此口径不一致。评审问「后续到底跑过几批、哪些和
前三期结论一致」时，没有一个地方能一次性回答。

本脚本不修改任何数据、不写入论文，只做只读汇总：

  1. 每一批的逐变体比例、触发组/对照组、σ 签名
  2. 与 E1–E3 的「结论同构」判定
  3. 每批的接口/节点风险标注（时间连续性、跨越变更窗口、批内漂移）

内部编号 ≠ 论文编号
══════════════════
仓库历史上有两套编号，本脚本统一用「内部编号」，并同时打印论文编号：

  内部 E1  = 2026-10-14  diag_report.json            (2 次/格)   论文 Epoch 1
  内部 E2  = 2026-10-25  tag_cross_model + backfill  (4 次/格)   论文 Epoch 2
  内部 E3  = 2026-10-27  epoch_20261027_reps10.json  (10 次/格)  论文 Epoch 3
  内部 E4  = 2026-10-28  epoch_20261028_reps10.json  (10 次/格)  论文中不含（节点变更）
  内部 E5  = 2026-10-30  epoch_20261030_reps10.json  (10 次/格)  论文中不含（节点变更）
  内部 E6  = 2026-10-30  epoch_20261030b_reps10.json (10 次/格)  论文中不含（节点变更）
  N31      = 2026-10-31  epoch_20261031_reps10.json  (10 次/格)  论文 Epoch 4
  N1101    = 2026-11-01  epoch_20261101_reps10.json  (10 次/格)  论文中不含（采集被中断拆段）
  N1102    = 2026-11-02  epoch_20261102_reps10.json  (10 次/格)  待定（单段连续、零错误）

论文口径（2026-11 修订）：正文只用 E1/E2/E3/N31 四期，其余三期因后端节点
变更或采集中断而排除，排除理由写在 main.tex 的 sec:c4。

用法
════
    python evals/epoch_ledger.py            # 全表
    python evals/epoch_ledger.py --json     # 结构化
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

BD = Path(__file__).resolve().parent / "out" / "blank_diag"

ORDER = ["①旧标签+证据", "③仅旧标签", "②无trace+证据",
         "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]
SHORT = {"①旧标签+证据": "(i)", "③仅旧标签": "(iii)", "②无trace+证据": "(ii)",
         "④空块(基线对照)": "(iv)", "⑤新标签+证据": "(v)", "⑥仅新标签": "(vi)"}
NAMED = {"①旧标签+证据", "③仅旧标签"}
CLEAN = set(ORDER) - NAMED

# 已知的后端节点变更窗口
# 2026-11-04 订正：真实变更为 10-29 20:00–22:00 单次。原「10-28 全天」与
# 「10-30 12:00–18:00」两条均属误记，已删除（前者误将 E4 划入窗口，后者
# 凭空圈入 E6）。
CHANGES = [
    (datetime.datetime(2026, 10, 29, 20, 0), datetime.datetime(2026, 10, 29, 22, 0),
     "10-29 20:00–22:00 变更"),
]

# key -> (标签, 文件列表, 论文编号, 采集批次说明)
EPOCHS = [
    ("E1",    "2026-10-14", ["diag_report.json"],                              "Epoch 1", 2),
    ("E2",    "2026-10-25", ["tag_cross_model.json", "tag_gaia095_backfill.json"], "Epoch 2", 4),
    ("E3",    "2026-10-27", ["epoch_20261027_reps10.json"],                     "Epoch 3", 10),
    ("E4",    "2026-10-28", ["_void_node_change/epoch_20261028_reps10.json"],  "（未用）", 10),
    ("E5",    "2026-10-30", ["_void_node_change/epoch_20261030_reps10.json"],  "（未用）", 10),
    ("E6",    "2026-10-30", ["_void_node_change/epoch_20261030b_reps10.json"], "（未用）", 10),
    ("N31",   "2026-10-31", ["epoch_20261031_reps10.json"],                     "Epoch 4", 10),
    ("N1101", "2026-11-01", ["_void_superseded/epoch_20261101_reps10.split.json"],    "（未用）", 10),
    ("N1102", "2026-11-02", ["epoch_20261102_reps10.json"],                            "（未定）", 10),
    ("N1103", "2026-11-03", ["epoch_20261103_reps10.json"],                            "（未定）", 10),
]

BASELINE = ("E1", "E2", "E3")


def load(files):
    rows = []
    for f in files:
        p = BD / f
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            if "blank" in r and not r.get("error"):
                rows.append(r)
    return rows


def cell_table(rows):
    agg = {}
    for r in rows:
        a = agg.setdefault((r["cid"], r["variant"]), [0, 0])
        a[0] += 1 if r["blank"] else 0
        a[1] += 1
    return {k: tuple(v) for k, v in agg.items()}


def summarise(rows):
    cells = cell_table(rows)
    byv = {}
    for (cid, v), (b, n) in cells.items():
        a = byv.setdefault(v, [0, 0])
        a[0] += b
        a[1] += n
    byv = {k: tuple(v) for k, v in byv.items()}

    tb = sum(byv[v][0] for v in NAMED if v in byv)
    tn = sum(byv[v][1] for v in NAMED if v in byv)
    cb = sum(byv[v][0] for v in CLEAN if v in byv)
    cn = sum(byv[v][1] for v in CLEAN if v in byv)
    p = fisher_exact([[tb, tn - tb], [cb, cn - cb]])[1] if tn and cn else float("nan")

    blanks = [r for r in rows if r["blank"]]
    sig = [r for r in blanks
           if r.get("finish_reason") == "stop" and (r.get("reasoning_chars") or 0) == 0]

    ts = sorted(r["ts"] for r in rows if "ts" in r)
    return dict(cells=cells, byv=byv, tb=tb, tn=tn, cb=cb, cn=cn, p=p,
                sig=(len(sig), len(blanks)), ts=ts, n=len(rows))


def structure_ok(s, base):
    """「结论同构」判定 —— 分层命题，只判形态不判绝对高度。

    论文前三期共同支撑的命题有两条，强度不同：

      P1（主命题）  命名触发组显著高于对照组。
                    这是全文核心，要求 Fisher p < 0.05。
      P2（辅命题）  对照组不被激活。要求对照组空白率 ≤ 5%。

    它们不依赖触发率的绝对水平。E1 对照组是 2/23 = 8.7%，但那是每格仅
    2 次重复下的 1 条记录（1/6 + 1/6 + 0/11），Fisher p = 0.093 与其余各期
    无差异。若用「≤5%」一刀切会把 E1 自己判为不同构，所以 P2 实际取
    「与基线对照率无显著差异」。

    另一组是逐格层面的：
      P3  (i)、(iii) 两个触发变体各自 ≥ 50%（命名即触发的性质未反转）
      P4  三道题各自的触发组合并 ≥ 50%（效应不在某题上塌掉）

    P3/P4 是 P1 的强化版：P1 可以通过「一题很高、一题归零」来满足，
    P3/P4 则要求效应在变体维度和题目维度上都成立。
    """
    hits = []
    hits.append(("P1 触发≫对照", bool(s["p"] < 0.05)))
    clean_rate = 100 * s["cb"] / s["cn"] if s["cn"] else float("nan")
    bb, bn = base["clean"]
    pclean = fisher_exact([[s["cb"], s["cn"] - s["cb"]], [bb, bn - bb]])[1] if s["cn"] else 1.0
    hits.append(("P2 对照同基线", bool(pclean >= 0.05)))
    lows = []
    for v in NAMED:
        b, n = s["byv"].get(v, (0, 0))
        if n:
            lows.append(100 * b / n)
    hits.append(("P3 两触发变体不塌", bool(lows and min(lows) >= 50.0)))
    per = []
    for q in ("GAIA-008", "GAIA-095", "GAIA-096"):
        b = sum(s["cells"].get((q, v), (0, 0))[0] for v in NAMED)
        n = sum(s["cells"].get((q, v), (0, 0))[1] for v in NAMED)
        per.append(100 * b / n if n else 0.0)
    hits.append(("P4 三题都不塌", bool(per and min(per) >= 50.0)))
    return all(ok for _, ok in hits), hits


def timing(ts):
    if not ts:
        return dict(span=None, segs=0, biggest_share=None, crossed=[], gap_h=None)
    t0 = datetime.datetime.fromtimestamp(ts[0])
    t1 = datetime.datetime.fromtimestamp(ts[-1])
    segs, cur = [], [ts[0]]
    for t in ts[1:]:
        if t - cur[-1] > 1800:
            segs.append(cur)
            cur = [t]
        else:
            cur.append(t)
    segs.append(cur)
    biggest = max(len(x) for x in segs) / len(ts)
    crossed = []
    for a, b, lbl in CHANGES:
        if not (t1 < a or t0 > b):
            crossed.append(lbl)
    gap_after = None
    for a, b, lbl in CHANGES:
        if t0 > b:
            h = (t0 - b).total_seconds() / 3600
            gap_after = h if gap_after is None else min(gap_after, h)
    return dict(span=(t0, t1), segs=len(segs), biggest_share=biggest,
                crossed=crossed, gap_h=gap_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    data = {}
    print("=" * 100)
    print("全期台账 —— 内部编号与论文编号并列")
    print("=" * 100)

    for key, day, files, paper_no, reps in EPOCHS:
        rows = load(files)
        if not rows:
            print(f"\n{key} {day}: 文件缺失")
            continue
        s = summarise(rows)
        s["timing"] = timing(s["ts"])
        s["day"] = day
        s["paper_no"] = paper_no
        s["reps"] = reps
        data[key] = s

    # 基线合并
    base_hit, base_total = 0, 0
    base_clean_hit, base_clean_total = 0, 0
    for k in BASELINE:
        if k in data:
            base_hit += data[k]["tb"]
            base_total += data[k]["tn"]
            base_clean_hit += data[k]["cb"]
            base_clean_total += data[k]["cn"]

    print(f"\n【逐变体空白率】  基线合并 E1+E2+E3: "
          f"触发组 {base_hit}/{base_total} = {100*base_hit/base_total:.1f}%   "
          f"对照组 {base_clean_hit}/{base_clean_total} = {100*base_clean_hit/base_clean_total:.2f}%\n")

    hdr = f"{'期':<6}{'日期':<12}{'论文编号':<10}" + "".join(f"{SHORT[v]:>12}" for v in ORDER)
    hdr += f"{'触发组':>16}{'对照组':>16}{'Fisher p':>11}{'  σ':>9}"
    print(hdr)
    print("-" * len(hdr))
    for key, s in data.items():
        line = f"{key:<6}{s['day']:<12}{s['paper_no']:<10}"
        for v in ORDER:
            b, n = s["byv"].get(v, (0, 0))
            if not n:
                line += "%12s" % "—"
            else:
                line += "%12s" % ("%5.1f (%d/%d)" % (100 * b / n, b, n))
        trig = "%5.1f%% (%d/%d)" % (100 * s["tb"] / s["tn"], s["tb"], s["tn"])
        cln = "%5.2f%% (%d/%d)" % (100 * s["cb"] / s["cn"], s["cb"], s["cn"])
        sg = "%d/%d" % (s["sig"][0], s["sig"][1])
        line += "%16s%16s%11.2g%9s" % (trig, cln, s["p"], sg)
        print(line)

    print("\n" + "=" * 100)
    print("结论同构判定（对照基线 = E1+E2+E3，分层命题）")
    print("  P1 触发组≫对照组(p<0.05)  P2 对照率同基线(不显著偏高)")
    print("  P3 (i)(iii) 各自≥50%        P4 三题各自≥50%")
    print("=" * 100)
    base = {"clean": (base_clean_hit, base_clean_total)}
    verdict = {}
    for key, s in data.items():
        ok, hits = structure_ok(s, base)
        verdict[key] = ok
        tag = "同构" if ok else "不同构"
        det = "  ".join("%s=%s" % (name, "✓" if v else "✗") for name, v in hits)
        print("  %-6s [%s]  %s" % (key, tag, det))

    print("\n" + "=" * 100)
    print("逐题触发组与基线对比（基线 = E1+E2+E3 同题合并）")
    print("=" * 100)
    qs = ("GAIA-008", "GAIA-095", "GAIA-096")
    base_q = {}
    for q in qs:
        b = sum(data[k]["cells"].get((q, v), (0, 0))[0]
                for k in BASELINE if k in data for v in NAMED)
        n = sum(data[k]["cells"].get((q, v), (0, 0))[1]
                for k in BASELINE if k in data for v in NAMED)
        base_q[q] = (b, n)
    print("%-7s%s" % ("期", "".join("%24s" % q for q in qs)))
    for key, s in data.items():
        line = "%-7s" % key
        for q in qs:
            b = sum(s["cells"].get((q, v), (0, 0))[0] for v in NAMED)
            n = sum(s["cells"].get((q, v), (0, 0))[1] for v in NAMED)
            bb, bn = base_q[q]
            if not n or not bn:
                line += "%24s" % "—"
                continue
            p = fisher_exact([[b, n - b], [bb, bn - bb]])[1]
            mark = "" if p >= 0.05 else " *"
            line += "%24s" % ("%d/%d  p=%.3f%s" % (b, n, p, mark))
        print(line)
    print("  * = 与该题基线显著偏离 (p<0.05)")

    print("\n" + "=" * 100)
    print("采集时序 / 节点风险")
    print("=" * 100)
    for key, s in data.items():
        t = s["timing"]
        if not t["span"]:
            print("  %-6s 无 ts 字段，时序不可查（采集侧未记录时间）" % key)
            continue
        a, b = t["span"]
        gap = ("距上次变更 %.1fh" % t["gap_h"]) if t["gap_h"] is not None else "变更前"
        flag = ""
        if t["crossed"]:
            flag = "  ⚠ 跨越变更窗口: " + ", ".join(t["crossed"])
        elif t["gap_h"] is not None and t["gap_h"] < 24:
            flag = "  ⚠ 距变更 < 24h"
        print("  %-6s %s–%s  时段数=%d  最大段占比=%.0f%%  %s%s"
              % (key, a.strftime("%m-%d %H:%M"), b.strftime("%m-%d %H:%M"),
                 t["segs"], 100 * t["biggest_share"], gap, flag))

    if args.json:
        out = {}
        for key, s in data.items():
            ok, hits = structure_ok(s, base)
            out[key] = dict(day=s["day"], paper_no=s["paper_no"], n=s["n"],
                            by_variant={v: s["byv"].get(v) for v in ORDER},
                            trigger=[s["tb"], s["tn"]], clean=[s["cb"], s["cn"]],
                            fisher_p=s["p"], sigma=s["sig"],
                            structure_match=ok,
                            structure_detail={k: v for k, v in hits})
        print("\n" + json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
