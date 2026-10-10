#!/usr/bin/env python3
"""把评测产出里的**故障行**剔除，只保留真实跑出来的结果。

════════════════════════════════════════════════════════════════════════
为什么需要这一步（踩坑记录）
════════════════════════════════════════════════════════════════════════
API 故障（402 额度耗尽 / 403 无权限 / 连接错误）**不会让评测崩掉**，
而是每道题写一行带 `err` 的记录继续跑完。于是产出文件长得像真结果：
文件非空、行数在涨、报表照常生成，只有准确率凭空掉一截。

实测后果：
    claude-opus-5   54/260 行是 402
    kimi-k3         40/40  行是 402  ——  整个模型零有效数据

⚠️ 不要直接删整个文件：claude 那份里还有 206 行是**额度耗尽之前**跑出
来的真数据，删掉就白跑了。但也不能留着故障行，因为：
  - 留着 → 被当成"答错"混进分母，系统性压低准确率
  - 而且 agentloop 每题调用数是 baseline 的 ~7 倍，故障概率也被放大
    ~7 倍，于是故障行会**不对称地**集中在 agentloop 臂上，凭空造出
    "loop 有害"的结论（本仓库已经被这个机制坑过多次）

【断点续跑的前提】剔除后行数变少，编排器的 `rows < want` 判断会自动
触发续跑，把缺的题补上。所以剔除不是"丢数据"，是"把废行退回待跑状态"。

用法:
    python evals/clean_err_rows.py evals/out/multimodel/gaia_kimi-k3_x2.json
    python evals/clean_err_rows.py evals/out/multimodel/*.json --dry-run
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys


def clean(path: str, dry: bool) -> tuple[int, int]:
    """返回 (原行数, 剔除行数)。"""
    try:
        with open(path, encoding="utf-8") as fh:
            rows = json.load(fh)
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 读不动，跳过：{type(e).__name__}: {e}")
        return 0, 0
    if not isinstance(rows, list):
        print("  ⚠️ 不是数组，跳过")
        return 0, 0

    keep = [r for r in rows if not r.get("err")]
    bad = [r for r in rows if r.get("err")]
    if not bad:
        print(f"  ✅ 无故障行（{len(rows)} 行）")
        return len(rows), 0

    # 按错误类型归类打印：不同错误的处理方式完全不同，混在一起看不出
    # 该等额度重置、还是该换 key、还是该查网络。
    kinds = collections.Counter()
    for r in bad:
        e = str(r.get("err", ""))
        if "402" in e:
            kinds["402 额度耗尽"] += 1
        elif "闭源" in e:
            kinds["403 key 等级不足"] += 1
        elif "403" in e:
            kinds["403 无权限"] += 1
        elif "404" in e:
            kinds["404 模型名错"] += 1
        else:
            kinds[e[:40] or "未知"] += 1
    # 故障行在两臂间的分布：**必须看**。完美配对（两臂各半）说明它们会
    # 在 McNemar 的两个格子里一起掉出去，不污染结论；偏向一臂则说明结论
    # 已被污染，必须剔除后重算。
    arms = collections.Counter(r.get("arm", "?") for r in bad)

    print(f"  故障 {len(bad)}/{len(rows)} 行")
    for k, v in kinds.most_common():
        print(f"    {v:4d}  {k}")
    print(f"    臂分布: {dict(arms)}")

    if dry:
        print("  （--dry-run，未写回）")
        return len(rows), len(bad)

    # 备份原文件。剔除是不可逆的，而"剔错了"比"没剔"更难发现。
    bak = path + ".with_err.bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  已备份 → {os.path.basename(bak)}")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(keep, fh, ensure_ascii=False, indent=1)
    print(f"  ✂️  写回 {len(keep)} 行（剔除 {len(bad)}）")
    return len(rows), len(bad)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tot_bad = 0
    for p in args.paths:
        print(f"\n{os.path.basename(p)}")
        _, bad = clean(p, args.dry_run)
        tot_bad += bad
    print(f"\n合计剔除 {tot_bad} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
