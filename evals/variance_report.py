# -*- coding: utf-8 -*-
"""离线方差报表：对已有的评测结果 JSON 算标准差与最小可检测差异(MDE)。

════════════════════════════════════════════════════════════════════
为什么需要一个**离线**工具，而不是只在评测末尾打印
════════════════════════════════════════════════════════════════════
① 历史数据要能被重新审计。这个项目已经积累了十几份 `evals/out/*.json`，
   当初都是单轮跑的、没有 `rep` 字段。它们背后的每一条「提升了 X%」
   都需要拿新尺子重新量一遍 —— 而不是重跑（一轮 BCZ 150 三臂要几小时）。
② 跨文件比较要能显式声明"这是跨运行的"。把两份单轮结果当两轮喂进来，
   报表会明确告出跨运行 MDE，而不是让人误以为在做配对比较。

用法
────────────────────────────────────────────────────────────────────
    # 单文件、内含 --repeat 多轮
    python evals/variance_report.py evals/out/bcz_v16_rep3.json

    # 多文件，每个文件算一轮（⚠️ 这是**跨运行**比较，方差最大）
    python evals/variance_report.py \
        evals/out/bcz_v14_full_150.json \
        evals/out/bcz_v15_notrace_60.json --intersect

⚠️ `--intersect` 在多文件模式下强烈建议开启：只保留所有文件**共有**的
题目与臂。否则 v14 的 150 题会和 v15 的 60 题直接比点估计，差异里混进
了「题目集不同」这个变量 —— 而这正是当初把 22% 读成 30% 的同一个坑。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.run_multihop_eval import _variance_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description="对评测结果算轮间标准差与 MDE")
    ap.add_argument("files", nargs="+",
                    help="一个或多个 evals/out/*.json。"
                         "单文件时按其内部 rep 字段分轮；"
                         "多文件时每个文件算一轮（跨运行）。")
    ap.add_argument("--arms", default="",
                    help="逗号分隔，限定要比的臂。留空=自动取所有文件的交集")
    ap.add_argument("--intersect", action="store_true",
                    help="只保留所有轮次共有的 cid（多文件模式强烈建议开启）")
    args = ap.parse_args()

    rows: list[dict] = []
    if len(args.files) == 1:
        rows = json.loads(Path(args.files[0]).read_text())
        reps = sorted({x.get("rep", 1) for x in rows})
        if len(reps) < 2:
            print(f"⚠️ {args.files[0]} 只有 1 轮（rep={reps}），无法算方差。")
            print("   请用 `--repeat 3` 重跑，或再给一份结果文件做跨运行对比。")
            return 1
        print(f"单文件 {len(reps)} 轮：rep={reps}")
    else:
        # 多文件：每个文件算一轮。这**必然是跨运行**比较，要说清楚。
        print(f"⚠️ 多文件模式：{len(args.files)} 个文件各算一轮，"
              "这是**跨运行**比较（方差最大的口径）。")
        for i, f in enumerate(args.files, 1):
            part = json.loads(Path(f).read_text())
            print(f"   第{i}轮 {Path(f).name}: {len(part)} 行")
            for x in part:
                rows.append({**x, "rep": i})

    reps = sorted({x.get("rep", 1) for x in rows})

    # 臂：默认取所有轮次的交集，否则某一轮缺某臂会让该臂的 stdev 变成 nan
    if args.arms:
        arms = [a for a in args.arms.split(",") if a]
    else:
        per = [{x["arm"] for x in rows if x.get("rep", 1) == rp} for rp in reps]
        arms = sorted(set.intersection(*per)) if per else []
    if not arms:
        print("⛔ 没有所有轮次共有的臂，无法比较。")
        return 1
    print(f"共有臂: {arms}")

    if args.intersect:
        # ⚠️ 只留所有 (轮 × 臂) 都出现过的 cid。
        # 不做这一步的后果就是 v14(150题) vs v15(60题) 那种比较：
        # 差异里混进了「题目集不同」，而难度差异远大于我们要测的效应。
        sets = [{x["cid"] for x in rows
                 if x.get("rep", 1) == rp and x["arm"] == a}
                for rp in reps for a in arms]
        common = set.intersection(*sets) if sets else set()
        before = len(rows)
        rows = [x for x in rows if x["cid"] in common and x["arm"] in arms]
        print(f"取交集后：{len(common)} 题共有，行数 {before} → {len(rows)}")
    else:
        rows = [x for x in rows if x["arm"] in arms]
        if len(args.files) > 1:
            per_n = {rp: len({x["cid"] for x in rows
                              if x.get("rep", 1) == rp}) for rp in reps}
            if len(set(per_n.values())) > 1:
                print(f"⚠️⚠️ 各轮题数不同 {per_n} 而未开 --intersect："
                      "\n      差异里混进了「题目集不同」这个变量，"
                      "下面的数字不能用来判断改动是否有效。")

    _variance_report(rows, arms, len(reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
