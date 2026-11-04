#!/usr/bin/env python
"""四期对比：判断 10.28 这一期是回到 t1/t2 的主线，还是延续 t3 的抖动。

用法：
    python evals/analyze_epoch4.py            # 若 E4 未就绪则只用前三期

口径与论文一致：
    E1 = diag_report.json                      (2 次/格, 2026-10-14)
    E2 = tag_cross_model.json
       + tag_gaia095_backfill.json             (4 次/格, 2026-10-25)
    E3 = epoch_20261027_reps10.json            (10 次/格, 2026-10-27)
    E4 = epoch_20261028_reps10.json            (10 次/格, 2026-10-28)

    err 行不计入分母；blank = 1[finish_reason=stop 且 content 为空]。
    分类 eq:classify:
        reversal 若 max>=0.50 且 min==0
        shift    若 |Δ|>=0.25
        否则 stable
"""
import json
import collections
from pathlib import Path

BD = Path(__file__).resolve().parent / "out" / "blank_diag"

EPOCHS = [
    ("E1 2026-10-14", [BD / "diag_report.json"]),
    ("E2 2026-10-25", [BD / "tag_cross_model.json", BD / "tag_gaia095_backfill.json"]),
    ("E3 2026-10-27", [BD / "epoch_20261027_reps10.json"]),
    ("E4 2026-10-28", [BD / "epoch_20261028_reps10.json"]),
]

# 分组定义（与论文 Table 5 / Fig 5 一致）
TRIGGER = ["①旧标签+证据", "③仅旧标签"]
CLEAN = ["②无trace+证据", "④空块(基线对照)", "⑤新标签+证据", "⑥仅新标签"]


def load(paths):
    """返回 {(cid, variant): [blank, n]}，丢 err 行。"""
    acc = collections.defaultdict(lambda: [0, 0])
    for p in paths:
        if not p.exists():
            continue
        for r in json.load(open(p)):
            if r.get("error") or "blank" not in r:
                continue
            k = (r["cid"], r["variant"])
            acc[k][1] += 1
            acc[k][0] += bool(r["blank"])
    return dict(acc)


def rate(c):
    return c[0] / c[1] if c and c[1] else None


def classify(r1, r2):
    if r1 is None or r2 is None:
        return "n/a"
    if max(r1, r2) >= 0.50 and min(r1, r2) == 0:
        return "reversal"
    if abs(r2 - r1) >= 0.25:
        return "shift"
    return "stable"


def main():
    data, avail = {}, []
    for name, paths in EPOCHS:
        d = load(paths)
        if d:
            data[name] = d
            avail.append(name)

    print("=" * 78)
    print("可用期：", ", ".join(avail))
    for name in avail:
        n_call = sum(v[1] for v in data[name].values())
        print("  %-16s 格数 %2d  调用 %3d" % (name, len(data[name]), n_call))
    print()

    # ---------- 每格逐期频率 ----------
    keys = sorted({k for name in avail for k in data[name]})
    print("=" * 78)
    print("逐格频率（blank / n = 比例）")
    hdr = "  %-9s %-14s" % ("cid", "variant")
    for name in avail:
        hdr += " %-14s" % name.split()[0]
    hdr += "   E4 归类"
    print(hdr)
    for k in keys:
        line = "  %-9s %-14s" % k
        vals = []
        for name in avail:
            c = data[name].get(k)
            r = rate(c)
            vals.append(r)
            line += " %-14s" % ("%d/%d%s" % (c[0], c[1], "" if r is None else " %.0f%%" % (r * 100))
                                if c else "-")
        if len(vals) >= 4 and vals[3] is not None:
            # E4 相对 E1 与相对 E3 的归类
            c_e1 = classify(vals[0], vals[3])
            c_e3 = classify(vals[2], vals[3])
            line += "   vs E1 %s / vs E3 %s" % (c_e1, c_e3)
        print(line)
    print()

    # ---------- 跨期转移计数 ----------
    print("=" * 78)
    print("跨期转移（stable / shift / reversal）")
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            a, b = avail[i], avail[j]
            cnt = collections.Counter()
            for k in keys:
                if k in data[a] and k in data[b]:
                    cnt[classify(rate(data[a][k]), rate(data[b][k]))] += 1
            tot = sum(v for kk, v in cnt.items() if kk != "n/a")
            print("  %-8s -> %-8s  stable %2d  shift %2d  reversal %2d   共 %2d"
                  % (a.split()[0], b.split()[0], cnt["stable"], cnt["shift"],
                     cnt["reversal"], tot))
    print()

    # ---------- 分组汇总 ----------
    print("=" * 78)
    print("分组 blank 率（分母只含 err-free 调用）")
    for name in avail:
        tr = [data[name].get((cid, v)) for cid in ("GAIA-008", "GAIA-095", "GAIA-096")
              for v in TRIGGER]
        cl = [data[name].get((cid, v)) for cid in ("GAIA-008", "GAIA-095", "GAIA-096")
              for v in CLEAN]
        tb = sum(c[0] for c in tr if c)
        tn = sum(c[1] for c in tr if c)
        cb = sum(c[0] for c in cl if c)
        cn = sum(c[1] for c in cl if c)
        print("  %-16s trigger %3d/%3d = %6.2f%%   clean %3d/%3d = %5.2f%%"
              % (name, tb, tn, 100 * tb / tn if tn else 0, cb, cn, 100 * cb / cn if cn else 0))
    print()

    # ---------- 机制签名 ----------
    print("=" * 78)
    print("机制签名 sigma = 1[stop 且 content 为空]：一致率")
    for name, paths in EPOCHS:
        if name not in data:
            continue
        agree = tot = 0
        for p in paths:
            if not p.exists():
                continue
            for r in json.load(open(p)):
                if r.get("error") or "blank" not in r:
                    continue
                pred = (r.get("finish_reason") == "stop" and not r.get("content_preview", ""))
                agree += (pred == r["blank"])
                tot += 1
        print("  %-16s %d/%d" % (name, agree, tot))

    # ---------- 结论判定 ----------
    if "E4 2026-10-28" in data:
        print()
        print("=" * 78)
        print("判定：E4 更接近哪一期（按逐格 L1 距离）")
        ref = data["E4 2026-10-28"]
        for name in avail[:-1]:
            d = data[name]
            diffs = []
            for k in keys:
                if k in d and k in ref:
                    r1, r2 = rate(d[k]), rate(ref[k])
                    if r1 is not None and r2 is not None:
                        diffs.append(abs(r1 - r2))
            if diffs:
                print("  E4 vs %-8s  mean|Δ| = %.3f   max|Δ| = %.3f   (n=%d 格)"
                      % (name.split()[0], sum(diffs) / len(diffs), max(diffs), len(diffs)))


if __name__ == "__main__":
    main()
