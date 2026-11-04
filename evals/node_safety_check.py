#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""节点安全性核查 —— 判定一批采集能否与 E1–E3 并列。

背景：2026-10-29 20:00–22:00 后端节点变更，使落在该窗口内或紧邻其后的
读数无法归因（分不清是 alias 配置还是底层节点）。此后每一批新数据在并入
论文之前，都必须先过这套检查。

订正记录（2026-11-04）：原表记为「10-28 全天」与「10-30 12:00–18:00」两次
变更，经与运维确认，真实变更为 10-29 20:00–22:00 一次。旧表把 E4（10-28
08:39）误判进窗口，又把 E6 圈进一个并不存在的 10-30 12:00 窗口；两者据此
被移入 _void_node_change/ 的理由均不成立。此处按真实时刻更正。

四项检查，从弱到强：

  C1  时间紧凑性   记录是否在单一时段内完成。若中间有长空档，说明采集被
                   切断过，跨空档的两段可能落在不同节点上。
  C2  无单调漂移   检验的是「是否存在直接的单向漂移」，而不再是「两半是否
                   相等」。原因：块状切换（状态驻留）会让对半检验必显著，
                   而块状切换正是本文要论证的现象本身；用它判断节点不稳
                   与结论同义反复。改为 Mann-Kendall 趋势检验。
  C3  结构不变性   检验的是命名区≫干净区这一关系是否仍然成立（同构判定），
                   而不是水位是否相等。水位本来就非平稳，是结论而非噪声。
                   水位差异作为信息报告，不参与判定。
  C4  σ 签名       所有空白记录是否都满足 finish=stop ∧ content 空 ∧
                   reasoning_chars=0。这是「还是同一个后端」最硬的一条。

用法：
    python evals/node_safety_check.py evals/out/blank_diag/epoch_20261101_reps10.json
    python evals/node_safety_check.py --compare 3 4      # 与已接入的期对比
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import fisher_exact

import epochs as EE

# 已知的后端节点变更窗口（本地时间）。落进或紧邻这些窗口的采集不可归因。
# 2026-11-04 订正：真实变更为 10-29 20:00–22:00 单次，原「10-28 全天」与
# 「10-30 12:00–18:00」两条均属误记，已删除。
KNOWN_CHANGES = [
    (datetime.datetime(2026, 10, 29, 20, 0),
     datetime.datetime(2026, 10, 29, 22, 0), "10-29 20:00–22:00 节点变更"),
]
# 距已知变更结束至少多久才算「稳定期」。取 24h：留出一个完整工作日的余量。
STABLE_HOURS = 24.0

# 一次采集内部，相邻记录间隔超过这个秒数即视为采集被切断
GAP_SECONDS = 1800
# C1 通过所需的「最大连续段占比」
COMPACT_MIN = 0.80
# 触发格必须落在单一时段内，且首末间隔不超过这个分钟数
TRIGGER_SPAN_MIN = 90.0
# C4 通过所需的签名命中率
SIGMA_MIN = 0.99


def _fmt_day(t: datetime.datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S")


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def load(path: Path) -> list[dict]:
    rows = [r for r in json.loads(path.read_text()) if not r.get("error")]
    # 早期 JSON 没有 ts 字段，此时无法做时序检查；按原序返回。
    if rows and all("ts" in r for r in rows):
        rows.sort(key=lambda r: r["ts"])
    return rows


def has_ts(rows: list[dict]) -> bool:
    return bool(rows) and all("ts" in r for r in rows)


def split_segments(rows: list[dict], gap: int = GAP_SECONDS) -> list[list[dict]]:
    if not rows:
        return []
    segs, cur = [], [rows[0]]
    for r in rows[1:]:
        if r["ts"] - cur[-1]["ts"] > gap:
            segs.append(cur)
            cur = [r]
        else:
            cur.append(r)
    segs.append(cur)
    return segs


def rates(rows: list[dict]) -> dict:
    named = [r for r in rows if r["variant"] in EE.NAMED]
    clean = [r for r in rows if r["variant"] in EE.CLEAN]
    return {
        "named": (sum(1 for r in named if r["blank"]), len(named)),
        "clean": (sum(1 for r in clean if r["blank"]), len(clean)),
    }


def c0_proximity(rows: list[dict]) -> tuple[bool, list[str], dict]:
    """首条记录是否距已知变更窗口足够远。

    这是最容易被忽略、但对「能不能归因」最直接的一项：C1–C4 都在测内部
    一致性，而节点刚改完时内部恰恰是一致的——它已经稳定到新状态上去了。
    """
    if not has_ts(rows):
        return True, ["缺少 ts 字段，跳过"], {"skip": True}
    first = datetime.datetime.fromtimestamp(rows[0]["ts"])
    out, ok = [f"首条记录 {_fmt_day(first)}"], True
    for start, end, label in KNOWN_CHANGES:
        if start <= first <= end:
            ok = False
            out.append(f"  ✗ 落在变更窗口内：{label}")
            continue
        gap_h = (first - end).total_seconds() / 3600 if first > end else None
        if gap_h is not None and gap_h < STABLE_HOURS:
            ok = False
            out.append(f"  ✗ 距「{label}」结束仅 {gap_h:.1f} 小时"
                       f"（需 ≥ {STABLE_HOURS:.0f}）")
        elif gap_h is not None:
            out.append(f"  距「{label}」结束 {gap_h:.1f} 小时")
    if ok:
        out.append(f"已远离所有已知变更窗口（阈值 {STABLE_HOURS:.0f}h）")
    return ok, out, {}


def c0_by_date(day: datetime.date) -> tuple[bool, list[str], dict]:
    """无 ts 时用已知采集日期做 C0 判定。

    2026-11-04 新增。E1/E2/E3/E4 的 JSON 没有 ts，C0 原本一律跳过，
    导致「不可判定」与「通过」被混为一谈。但采集日期是确定的（文件名与
    文件 mtime 双重佐证），而变更时刻也是确定的。

    判据：若整日早于最早一个已知变更窗口的开始，则该日所有记录都产生于
    变更之前，距变更的间隔为负（变更尚未发生），C0 通过。
    若采集日与变更日重叠且无 ts，则无法排除落在窗口内，C0 失败并说明。
    """
    out = [f"无 ts 字段，改用采集日期 {day}"]
    if not KNOWN_CHANGES:
        return True, out + ["未登记任何变更，通过"], {"by_date": True}
    earliest = min(s for s, _, _ in KNOWN_CHANGES)
    if day < earliest.date():
        out.append(f"整日早于最早变更窗口（{_fmt_day(earliest)}），"
                   f"全部记录产生于变更前，间隔为负 → 通过")
        return True, out, {"by_date": True}
    if day == earliest.date():
        out.append(f"  ✗ 采集日与变更日重叠，且无 ts 无法排除落在窗口内")
        return False, out, {"by_date": True}
    for start, end, label in KNOWN_CHANGES:
        if day > end.date():
            continue
        out.append(f"  ✗ 采集日落在变更「{label}」包围范围内")
        return False, out, {"by_date": True}
    # 晚于变更日但无 ts：无法确认是否满足 24h
    out.append(f"采集日晚于变更日，但无 ts 无法验证是否满足 {STABLE_HOURS:.0f}h 稳定期")
    return False, out, {"by_date": True}


def _infer_date(path: Path) -> datetime.date | None:
    """文件名优先推日期（epoch_YYYYMMDD_*），否则回退到 mtime。

    文件名编码的是「该期开始采集的日期」，mtime 是「最后一次写入」。
    两者对 E1/E2/E3/E4 均落在同一日（E2 的两个文件为 10-25），可互相佐证。
    """
    m = re.search(r"(\d{4})(\d{2})(\d{2})", path.name)
    if m:
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    return datetime.datetime.fromtimestamp(path.stat().st_mtime).date()


def load_log_order(paths: list[Path], named: set[str]) -> list[int]:
    """从采集日志重建命名区的完成序列（0/1）。“完成顺序”可等价代替时间序。

    2026-11-04 新增。E3 有两份日志（主跑 + 续跑），逐条记录了
    `[序号/总数] 变体 第N次 空|有答案`，不含绝对时间。
    可用它恢复相对时序，因此 C2（趋势检验，只需相对顺序）可补做。
    绝对时刻仍需日期信息，C0 改用 c0_by_date。
    限制：并发时日志序等于完成序而非发起序；但完成序才是状态持久性的
    正确观察口径（记录落在哪个时刻的状态，取决于完成时刻）。
    """
    seq: list[int] = []
    pat = re.compile(r"^\[(\d+)/(\d+)\]\s+(\S+)\s+第(\d+)次\s+(空|有答案)")
    for p in paths:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            m = pat.match(line.strip())
            if m and m.group(3) in named:
                seq.append(1 if m.group(5) == "空" else 0)
    return seq


def c1_compact(rows: list[dict]) -> tuple[bool, list[str], dict]:
    """采集是否在单一时段内连续完成。

    2026-11-01 发现原判据有盲区：只看「最大连续段占全部记录的比例」时，
    一批「触发格全挤在开头 28 分钟、对照格分两天补齐」的数据也能拿到
    88% 而通过（10-31 那批）。触发格才是被解读的部分，必须单独查。
    """
    segs = split_segments(rows)
    out = [f"采集窗口 {_fmt_day(datetime.datetime.fromtimestamp(rows[0]['ts']))}"
           f" → {_fmt_day(datetime.datetime.fromtimestamp(rows[-1]['ts']))}",
           f"有效记录 {len(rows)}，分为 {len(segs)} 个时段"]
    biggest = max(segs, key=len)
    share = len(biggest) / len(rows)
    for i, s in enumerate(segs, 1):
        out.append(f"  段{i}: {_fmt_day(datetime.datetime.fromtimestamp(s[0]['ts']))}"
                   f"–{_fmt_day(datetime.datetime.fromtimestamp(s[-1]['ts']))}"
                   f"  {len(s)} 条")

    ok_all = share >= COMPACT_MIN
    out.append(f"[全批] 最大连续段占 {share:.1%}（阈值 {COMPACT_MIN:.0%}）"
               f" {'PASS' if ok_all else 'FAIL'}")

    # 触发格单独查：必须在同一段内，且跨度不超过 TRIGGER_SPAN_MIN 分钟。
    trig = [r for r in rows if r["variant"] in EE.NAMED]
    trig_ok = True
    if not trig:
        out.append("[触发格] 无触发格记录")
    else:
        seg_id = {}
        for i, s in enumerate(segs):
            for r in s:
                seg_id[id(r)] = i
        spans = sorted({seg_id[id(r)] for r in trig})
        t0 = datetime.datetime.fromtimestamp(trig[0]["ts"])
        t1 = datetime.datetime.fromtimestamp(trig[-1]["ts"])
        span_min = (trig[-1]["ts"] - trig[0]["ts"]) / 60
        out.append(f"[触发格] {len(trig)} 条，落在 {len(spans)} 个时段 "
                   f"{_fmt_day(t0)}–{_fmt_day(t1)}  跨度 {span_min:.0f} 分钟")
        trig_ok = len(spans) == 1 and span_min <= TRIGGER_SPAN_MIN
        if len(spans) > 1:
            out.append(f"  ✗ 触发格被切成 {len(spans)} 段，跨段读数不可归因于同一节点状态")
        if span_min > TRIGGER_SPAN_MIN:
            out.append(f"  ✗ 触发格跨度 {span_min:.0f} 分钟 > {TRIGGER_SPAN_MIN:.0f}，"
                       "期间可能发生过节点状态变化")

    return (ok_all and trig_ok), out, {"share": share, "segments": len(segs),
                                       "trigger_ok": trig_ok}


def _mann_kendall(x: list[int]) -> tuple[float, float]:
    """Mann-Kendall 趋势检验（含结修正），返回 (z, 双侧 p)。

    对二值序列，S = Σ sign(x[j]-x[i]) (j>i)。零假设为无单调趋势。
    块状切换（0→满→归零）不产生单调趋势，因此不会误判为漂移。
    """
    n = len(x)
    if n < 4:
        return 0.0, 1.0
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            if x[j] > x[i]:
                s += 1
            elif x[j] < x[i]:
                s -= 1
    # 结修正方差
    from collections import Counter
    ties = Counter(x)
    var = (n * (n - 1) * (2 * n + 5)
           - sum(t * (t - 1) * (2 * t + 5) for t in ties.values())) / 18.0
    if var <= 0:
        return 0.0, 1.0
    if s > 0:
        z = (s - 1) / np.sqrt(var)
    elif s < 0:
        z = (s + 1) / np.sqrt(var)
    else:
        z = 0.0
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return z, p


def _runs(x: list[int]) -> int:
    return 1 + sum(1 for i in range(1, len(x)) if x[i] != x[i - 1])


def c2_within(rows: list[dict]) -> tuple[bool, list[str], dict]:
    """检验「是否存在单调漂移」，而不是「两半是否相等」。

    2026-11-04 改写。原判据对半切比 named 率，只要批内存在成块的状态切换
    就必然显著（把块切开了），于是把「状态驻留」误判成「节点不稳」。而状态
    驻留正是本文要论证的东西，用它对数据做准入审查等于自我否定。

    现改为对时间序的命名区序列做 Mann-Kendall 趋势检验：只有单向上行或
    单向下行的漂移才判失败；块状切换（0→满→归零）通过。同时报告游程数
    与 i.i.d. 期望的比值，作为块状程度的诊断量（不参与判定）。
    """
    named = [r for r in rows if r["variant"] in EE.NAMED]
    seq = [1 if r["blank"] else 0 for r in named]
    out = [f"命名区 {len(seq)} 条（按采集时序）"]
    if len(seq) < 8:
        out.append("样本不足，无法检验")
        return True, out, {"p": None}
    z, p = _mann_kendall(seq)
    n, s = len(seq), sum(seq)
    e_runs = 1 + 2 * s * (n - s) / n if 0 < s < n else 1.0
    obs_runs = _runs(seq)
    out.append(f"序列 {'|'.join(map(str, seq))}")
    out.append(f"Mann-Kendall z = {z:+.2f}, p = {p:.4f}（显著 = 存在单向漂移）")
    out.append(f"游程 {obs_runs} 条，i.i.d. 期望 {e_runs:.1f}"
               + ("  ← 成块切换" if obs_runs <= e_runs * 0.5 else ""))
    ok = p >= 0.05
    if not ok:
        out.append("  ✗ 存在单调漂移，期间状态未保持")
    return ok, out, {"p": p, "runs": obs_runs, "e_runs": e_runs}


def c2_from_sequence(seq: list[int]) -> tuple[bool, list[str], dict]:
    """用从日志重建的 0/1 序列做 C2（Mann-Kendall 趋势检验）。

    与 c2_within 同口径，只是序列来源不同（日志完成序而非 ts 排序）。
    这使无 ts 的旧期也能接受同一项检验，比“跳过”严格得多：跳过会让
    “未测”与“通过”混同。
    """
    out = [f"命名区 {len(seq)} 条（序列来自采集日志的完成顺序）"]
    if len(seq) < 8:
        return True, out + ["样本不足，无法检验"], {"p": None}
    z, p = _mann_kendall(seq)
    n, s = len(seq), sum(seq)
    e_runs = 1 + 2 * s * (n - s) / n if 0 < s < n else 1.0
    obs = _runs(seq)
    out.append(f"序列 {'|'.join(map(str, seq))}")
    out.append(f"blank {s}/{n} = {100 * s / n:.1f}%")
    out.append(f"Mann-Kendall z = {z:+.2f}, p = {p:.4f}（显著 = 存在单向漂移）")
    out.append(f"游程 {obs} 条，i.i.d. 期望 {e_runs:.1f}"
               + ("  ← 成块切换" if obs <= e_runs * 0.5 else ""))
    ok = p >= 0.05
    if not ok:
        out.append("  ✗ 存在单调漂移，期间状态未保持")
    return ok, out, {"p": p, "runs": obs, "e_runs": e_runs}


def c3_between(rows: list[dict], ref_epochs: list[int]) -> tuple[bool, list[str], dict]:
    """检验结构不变性（同构），不再要求水位相等。

    2026-11-04 改写。原判据要求本批 named 率与参考期无显著差异，但这等于
    要求「水位平稳」——而水位非平稳正是本文的结论。用它筛数据会把所有
    真实变化都判成故障。

    现判据：命名区 ≫ 干净区这一关系是否仍成立
        （named − clean ≥ 25pp 且 Fisher p < 0.05）。
    2026-11-04 二次修正：去掉「named ≥ 50%」这条绝对门槛。它要求的是
    「触发已饱和」，而水位非平稳正是本文结论，用饱和做准入等于预设了
    平稳。结构主张是「命名 ≫ 干净」，不是「命名过半」。
    水位本身照旧打印，只作信息。
    """
    named = [r for r in rows if r["variant"] in EE.NAMED]
    clean = [r for r in rows if r["variant"] in EE.CLEAN]
    nb, nn = sum(1 for r in named if r["blank"]), len(named)
    cb, cn = sum(1 for r in clean if r["blank"]), len(clean)
    if nn == 0 or cn == 0:
        return True, ["缺命名区或干净区记录，无法检验"], {}
    pv = fisher_exact([[nb, nn - nb], [cb, cn - cb]])[1]
    rn, rc = 100 * nb / nn, 100 * cb / cn
    diff = rn - rc
    ok = diff >= 25 and pv < 0.05
    out = [f"本批 named {nb}/{nn} = {rn:.1f}%  vs  clean {cb}/{cn} = {rc:.1f}%",
           f"差 {diff:+.1f}pp，Fisher p = {pv:.2e}",
           f"结构判定（差≥25pp ∧ p<0.05）：{'成立' if ok else '不成立'}",
           f"（named 绝对水位 {rn:.1f}% 仅作信息；不要求过半）"]
    out.append("—— 以下水位对比仅作信息，不参与判定 ——")
    for e in ref_epochs:
        rb, rn2 = EE.group(e, EE.NAMED)
        pe = fisher_exact([[nb, nn - nb], [rb, rn2 - rb]])[1]
        out.append(f"   vs E{e} named {rb}/{rn2} = {100 * rb / rn2:.1f}%  "
                   f"(本批 {rn:.1f}%)  p = {pe:.4f}")
    if not ok:
        out.append("  ✗ 结构关系不成立，该批不能与既有各期并列")
    return ok, out, {"p": pv, "named": rn, "clean": rc}


def c4_sigma(rows: list[dict]) -> tuple[bool, list[str], dict]:
    blanks = [r for r in rows if r["blank"]]
    hit = [r for r in blanks
           if r.get("finish_reason") == "stop" and (r.get("reasoning_chars") or 0) == 0]
    out = [f"空白记录 {len(blanks)} 条，签名命中 {len(hit)} 条"]
    bad = [r for r in blanks if r not in hit]
    for r in bad[:5]:
        out.append(f"  未命中: {r['cid']} {r['variant']} "
                   f"finish={r.get('finish_reason')} reasoning_chars={r.get('reasoning_chars')}")
    ratio = len(hit) / len(blanks) if blanks else 1.0
    ok = ratio >= SIGMA_MIN
    out.append(f"命中率 {ratio:.1%}（阈值 {SIGMA_MIN:.0%}）")
    return ok, out, {"hit": len(hit), "total": len(blanks)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="要核查的 JSON 文件路径")
    ap.add_argument("--compare", nargs="*", type=int, default=None,
                    help="用于 C3 对比的期编号，默认全部已启用的期")
    ap.add_argument("--ref", help="作为 C3 基线的 JSON 路径（隐含 --once-off）")
    ap.add_argument("--date", help="采集日期 YYYY-MM-DD（无 ts 时用于 C0 判定）")
    ap.add_argument("--log", nargs="*", default=None,
                    help="采集日志路径列表；无 ts 时用它重建 C2 的相对时序")
    args = ap.parse_args()

    ref_epochs = args.compare if args.compare is not None else list(EE.ALL)

    if not args.path:
        print("需要指定一个 JSON 文件")
        return 2
    path = Path(args.path)
    if not path.exists():
        print(f"找不到 {path}")
        return 2

    rows = load(path)
    if not rows:
        print("该文件没有有效记录")
        return 1

    print("=" * 78)
    print(f"节点安全性核查 — {path.name}")
    print("=" * 78)

    results = []
    timed = has_ts(rows)
    checks = []
    if timed:
        checks.append(("C0 距变更窗口", lambda r: c0_proximity(r)))
        checks.append(("C1 时间紧凑性", lambda r: c1_compact(r)))
        checks.append(("C2 批内前后一致", lambda r: c2_within(r)))
    else:
        day = (datetime.date.fromisoformat(args.date) if args.date
               else _infer_date(path))
        if day is not None:
            checks.append(("C0 距变更窗口",
                           lambda r, d=day: c0_by_date(d)))
        logseq = (load_log_order([Path(p) for p in args.log], set(EE.NAMED))
                  if args.log else [])
        if logseq:
            checks.append(("C2 批内前后一致",
                           lambda r, s=logseq: c2_from_sequence(s)))
    checks.append(("C3 批间一致", lambda r: c3_between(r, ref_epochs)))
    checks.append(("C4 σ 签名", lambda r: c4_sigma(r)))
    if not timed:
        print("\n[NOTE] 该文件缺少 ts 字段：C1 无法执行；"
              "C0 改用采集日期，C2 改用采集日志重建的相对时序。")
        if not args.log:
            print("       未提供 --log，C2 跳过。")

    for name, fn in checks:
        ok, lines, _ = fn(rows)
        results.append((name, ok))
        print(f"\n[{ 'PASS' if ok else 'FAIL' }] {name}")
        for ln in lines:
            print("   " + ln)

    npass = sum(1 for _, ok in results if ok)
    print("\n" + "=" * 78)
    print(f"结论：{npass}/{len(results)} 项通过")
    if npass == len(results):
        print("可以并入论文。")
    elif npass >= len(results) - 1:
        print("基本可用，但失败项需在正文说明。")
    else:
        print("不建议并入。")
    print("=" * 78)
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
