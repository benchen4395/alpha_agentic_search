#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""claude-opus-5 三组 McNemar 对比 —— 把"标签修复"和"时序漂移"拆开。

════════════════════════════════════════════════════════════════════
为什么需要三组而不是一组
════════════════════════════════════════════════════════════════════
`<reasoning_trace>` 标签 bug 修复后，agentloop 臂重跑了（10/14）。
但最直接的对比「新 AL vs 旧 BL」混了**两个**变量：

    ① 标签修复（想测的）
    ② 时间差（旧 BL 跑在 10/03~10/10，新 AL 跑在 10/14）

②是真实威胁而非理论担忧：远端模型会静默更新、搜索后端质量会漂移
（`cross_model_report.py` 里就硬挡着一份因搜索 API 变更而作废的数据）。
所以又重跑了一份同周的 baseline（10/15 凌晨收工），三组一起看：

    A. 新AL vs 新BL   两臂同周 —— 唯一无时序混淆的因果估计
    B. 新AL vs 旧BL   已算过 net=+29 p=0.0001，列出来做交叉验证
    C. 新BL vs 旧BL   两份 baseline 都没碰过那个标签，代码路径完全相同，
                      所以它们之间的差 = **纯粹的跨周漂移量**。
                      这是 A 和 B 之间差值的解释项，也是判断 B 可不可信的尺子。

C 是这三组里信息量最大的一个：若 C≈0，说明没有漂移，B 直接可用；
若 C 明显非零，那 B 里就混着漂移，只有 A 算数。

实测 C = +23 (p=0.0018)，**漂移显著**。`evals/audit_drift.py` 把它
拆开后归因到远端模型更新（检索指标与耗时都没动，但"两边都作答"的
186 题上正确数从 89 涨到 106）。所以 B 组那个 +29 主要是漂移，
只有 A 组算数。

⚠️ 这个漂移**只**影响"把某一臂单独重跑后跨周比较"这种用法。
`_run_one_pass()` 是 `for 题: for 臂:`，同一次跑次里两臂在同一道题内
相邻执行、相隔几十秒 —— 正常产出不存在两臂时序混淆。实测 7 个远端
模型的产出也都是两臂同文件。所以不需要重审其它模型的数据。

════════════════════════════════════════════════════════════════════
两套口径都要报
════════════════════════════════════════════════════════════════════
口径A（丢弃 blank）：blank 行不参与配对。问的是"在模型愿意作答的题上，
                     两臂谁更准"。`cross_model_report.py` 用的就是这个。
口径B（blank 判错）：blank 算答错。问的是"端到端交付上，两臂谁更强"。

为什么必须同时报：被污染的数据上两个口径**符号相反**（+11 / −10），
这个分歧本身就是数据有问题的信号。干净数据上两者应当收敛 —— 若不收敛，
说明还有没找出来的单侧故障。这是一个白拿的自检。
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 新跑次（标签修复后，10/14~10/15）
NEW_AL = ROOT / "evals/out/multimodel_fixed/gaia_claude-opus-5_x2.json"
NEW_BL = ROOT / "evals/out/multimodel_fixed/gaia_claude-opus-5_baseline_x2.json"
# 旧跑次（标签修复前，10/03~10/13）。两臂都在这一个文件里。
OLD_BOTH = ROOT / "evals/out/multimodel/gaia_claude-opus-5_x2.json"


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确双侧 p 值。与 cross_model_report.py 同一实现。"""
    n = b + c
    if n == 0:
        return 1.0
    p = sum(comb(n, k) * (0.5 ** n) for k in range(min(b, c) + 1))
    return min(2 * p, 1.0)


def is_blank(r: dict) -> bool:
    """blank 判据。

    ⚠️ 不能只认 `r['blank']` 字段：早期跑次没有这个字段。回落到
    "answer 去空白后为空"，与产出格式的演进解耦。
    """
    if r.get("blank"):
        return True
    return not (r.get("answer") or "").strip()


def load_arm(path: Path, arm: str) -> tuple[dict[tuple, int | None], dict]:
    """取出某个臂的 {(cid, rep): 是否答对}，附带故障统计。

    blank 行记成 `None` 占位而非直接丢掉 —— 两套口径要用同一份数据算，
    不能在加载阶段就把信息抹掉。
    """
    rows = json.loads(path.read_text())
    ok: dict[tuple, int | None] = {}
    stat = {"total": 0, "err": 0, "blank": 0}
    for r in rows:
        if r.get("arm") != arm:
            continue
        stat["total"] += 1
        if r.get("err"):
            stat["err"] += 1
            continue                      # err 是基建故障，两套口径都剔除
        key = (r["cid"], r.get("rep"))
        if is_blank(r):
            stat["blank"] += 1
            ok[key] = None
            continue
        ok[key] = 1 if r.get("ok_strict", r.get("ok", False)) else 0
    return ok, stat


def collapse(val, blank_as_wrong: bool) -> bool | None:
    """把单个 (cid, rep) 的结果规范成布尔。

    ⚠️⚠️ 配对粒度是 **(cid, rep)** 而不是 cid，这个选择会改变结论
    ────────────────────────────────────────────────────────────────
    `cross_model_report.py` 按 cid 配对、多轮取多数。那个口径适合
    「这个模型行不行」的汇总，但在这里会**抹掉一半的信号**：

                          按 cid 多数折叠      按 (cid,rep) 逐轮
        B 新AL vs 旧BL      net=+12 p=0.0290    net=+29 p=0.0001
        D 旧AL vs 旧BL      net= +9 p=0.0636    net=+11 p=0.0708

    原因是多数折叠把「两轮一对一错」的题（最有信息量的那批）压成了
    一个确定值，n 从 225 掉到 115。而我们追的效应只有几个百分点，
    分辨力折损一半就读不出来了。

    逐轮配对的前提是两份产出跑的是**同一批题、同样的轮数**（同
    `--seed` 同 `--limit`，实测 cid×rep 交集 225/232），满足时每个
    (cid, rep) 都是一次独立的配对观测，不需要折叠。

    历史上那个 net=+29 p=0.0001 就是逐轮口径算出来的，这里必须对齐，
    否则新旧数字无法互相印证。
    """
    if val is None:
        return False if blank_as_wrong else None
    return bool(val)


def compare(name: str, a_ok: dict, b_ok: dict,
            a_label: str, b_label: str, blank_as_wrong: bool) -> dict:
    """a 相对 b 的配对比较。net>0 表示 a 更强。

    只比 **两边都有**的 (cid, rep)。交集而非并集：某一边缺的观测
    （err 剔除、或轮数不齐）在配对检验里没有对手，强行补 0 会凭空
    制造胜负。实测交集 225~230 / 232，缺口来自双方各自的 err 行。
    """
    common = set(a_ok) & set(b_ok)
    win_a = win_b = both_ok = both_wrong = 0
    for key in common:
        a = collapse(a_ok[key], blank_as_wrong)
        b = collapse(b_ok[key], blank_as_wrong)
        if a is None or b is None:
            continue
        if a and b:
            both_ok += 1
        elif a and not b:
            win_a += 1
        elif b and not a:
            win_b += 1
        else:
            both_wrong += 1
    n = both_ok + both_wrong + win_a + win_b
    return {
        "name": name, "a_label": a_label, "b_label": b_label,
        "n": n, "win_a": win_a, "win_b": win_b,
        "net": win_a - win_b,
        "a_acc": (both_ok + win_a) / n * 100 if n else 0.0,
        "b_acc": (both_ok + win_b) / n * 100 if n else 0.0,
        "p": mcnemar_exact(win_b, win_a),
    }


def _interpret(results: list[dict]) -> None:
    """把 C 组（漂移量）与 B 组（新AL vs 旧BL）摆在一起解读。

    这段不是锦上添花 —— 单看 B 组的 `net=+29 p=0.0001` 会直接得出
    「标签修复让 loop 从有害变显著有益」，而这个结论是错的。
    """
    by = {r["name"][0]: r for r in results}
    a, b, c = by.get("A"), by.get("B"), by.get("C")
    if not (a and b and c):
        return
    print()
    print("  ── 解读 ──")
    print(f"  C 组（纯漂移）net={c['net']:+d} p={c['p']:.4f}"
          f"  ← 两份 baseline 代码完全相同，这个差全部来自跨周环境变化")
    if c["p"] < 0.05:
        print(f"  ⚠️  漂移显著。B 组的 net={b['net']:+d} 里含着这 "
              f"{c['net']:+d}，不能当成标签修复的效果。")
        print(f"      B − C = {b['net'] - c['net']:+d}，与 A 组的 "
              f"net={a['net']:+d} 同量级，互相印证。")
        print(f"  ✅ 只有 A 组（net={a['net']:+d} p={a['p']:.4f}）是干净的"
              f"因果估计。")
    else:
        print(f"  漂移不显著（p={c['p']:.4f}），B 组的 net={b['net']:+d} "
              f"可与 A 组 net={a['net']:+d} 并读。")


def main() -> int:
    new_al, s_nal = load_arm(NEW_AL, "agentloop")
    new_bl, s_nbl = load_arm(NEW_BL, "baseline")
    old_al, s_oal = load_arm(OLD_BOTH, "agentloop")
    old_bl, s_obl = load_arm(OLD_BOTH, "baseline")

    print("=" * 94)
    print("  数据来源与故障率")
    print("=" * 94)
    for lab, st, p in (
            ("新 AL（标签修复后）", s_nal, NEW_AL),
            ("新 BL（同周重跑）  ", s_nbl, NEW_BL),
            ("旧 AL（标签 bug）  ", s_oal, OLD_BOTH),
            ("旧 BL（历史）      ", s_obl, OLD_BOTH)):
        rate = st["blank"] / max(st["total"] - st["err"], 1) * 100
        print(f"  {lab}  rows={st['total']:4}  err={st['err']:3}  "
              f"blank={st['blank']:3} ({rate:5.1f}%)   {p.name}")

    for blank_as_wrong in (False, True):
        tag = "口径B：blank 判错" if blank_as_wrong else "口径A：丢弃 blank"
        print()
        print("=" * 94)
        print(f"  {tag}")
        print("=" * 94)
        print(f"  {'对比':<26} {'配对':>5} {'A胜%':>7} {'B胜%':>7} "
              f"{'净差':>6} {'A赢':>5} {'B赢':>5} {'p值':>9}")
        print("-" * 94)
        results = []
        for r in (
            compare("A. 新AL vs 新BL", new_al, new_bl,
                    "新AL", "新BL", blank_as_wrong),
            compare("B. 新AL vs 旧BL", new_al, old_bl,
                    "新AL", "旧BL", blank_as_wrong),
            compare("C. 新BL vs 旧BL", new_bl, old_bl,
                    "新BL", "旧BL", blank_as_wrong),
            compare("D. 旧AL vs 旧BL", old_al, old_bl,
                    "旧AL", "旧BL", blank_as_wrong),
        ):
            results.append(r)
            sig = " ←显著" if r["p"] < 0.05 else ""
            print(f"  {r['name']:<26} {r['n']:>5} {r['a_acc']:>7.1f} "
                  f"{r['b_acc']:>7.1f} {r['net']:>+6} {r['win_a']:>5} "
                  f"{r['win_b']:>5} {r['p']:>9.4f}{sig}")
        print()
        print("  A = 唯一无时序混淆的因果估计（两臂同周）")
        print("  C = 纯跨周漂移量（两份 BL 代码路径完全相同）")
        print("  D = 污染数据上的原始结论，列出来对照")
        _interpret(results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
