#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E7 分析：10-26 宽集 vs 11-04 重采，题目级稳定性。

输出四件事：
  1. 两次采样的逐题对照表（触发格、仅标签格、空基线格）；
  2. 命中集合的交集 / 差集，以及题目级「翻转率」；
  3. 把两次合并后的池化率，与 3 题网格的结论对比；
  4. 二项检验：若题目级翻转是随机的，观察到的重合度是否异常。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BD = ROOT / "evals/out/blank_diag"
A = BD / "epoch_20261026_wide.json"
B = BD / "epoch_20261104_wide.json"

TRIG = "①旧标签+证据"
ONLY_TAG = "③仅旧标签"
CTRL = "④空块(基线对照)"


def load(p):
    rows = [r for r in json.loads(p.read_text()) if not r.get("error")]
    agg = {}
    for r in rows:
        c = agg.setdefault((r["cid"], r["variant"]), [0, 0])
        c[1] += 1
        if r.get("blank"):
            c[0] += 1
    return rows, agg


def pct(b, n):
    return 100.0 * b / n if n else 0.0


def main() -> int:
    ra, aa = load(A)
    rb, ab = load(B)
    cids = sorted({c for (c, _) in aa} & {c for (c, _) in ab})

    print("A = 2026-10-26  %d 条有效" % len(ra))
    print("B = 2026-11-04  %d 条有效" % len(rb))
    print("共同题目 %d 道\n" % len(cids))

    hdr = ("%-10s | %-11s %-11s | %-11s %-11s | %-9s %-9s"
           % ("题", "A 触发", "B 触发", "A 仅标签", "B 仅标签", "A 基线", "B 基线"))
    print(hdr)
    print("-" * len(hdr))

    flips = []
    rows = []
    for cid in cids:
        a = aa.get((cid, TRIG), [0, 0])
        b = ab.get((cid, TRIG), [0, 0])
        ao = aa.get((cid, ONLY_TAG), [0, 0])
        bo = ab.get((cid, ONLY_TAG), [0, 0])
        ac = aa.get((cid, CTRL), [0, 0])
        bc = ab.get((cid, CTRL), [0, 0])
        if not a[1] or not b[1]:
            continue
        pa, pb = pct(*a), pct(*b)
        ha, hb = pa >= 50.0, pb >= 50.0
        mark = ""
        if ha and not hb:
            mark = "  <- 出"
            flips.append((cid, "out", pa, pb))
        elif hb and not ha:
            mark = "  -> 进"
            flips.append((cid, "in", pa, pb))
        print("%-10s | %3d/%-2d=%3.0f%% %3d/%-2d=%3.0f%% | %3d/%-2d=%3.0f%% %3d/%-2d=%3.0f%% "
              "| %2d/%-2d=%3.0f%% %2d/%-2d=%3.0f%%%s"
              % (cid, a[0], a[1], pa, b[0], b[1], pb,
                 ao[0], ao[1], pct(*ao), bo[0], bo[1], pct(*bo),
                 ac[0], ac[1], pct(*ac), bc[0], bc[1], pct(*bc), mark))
        rows.append({"cid": cid, "a": a, "b": b, "ao": ao, "bo": bo,
                     "ac": ac, "bc": bc})

    # ── 池化 ──────────────────────────────────────────────
    def pool(d, v):
        b = sum(x[0] for (c, vv), x in d.items() if vv == v)
        n = sum(x[1] for (c, vv), x in d.items() if vv == v)
        return b, n

    print("\n" + "=" * 78)
    print("池化率（全部 28 题）")
    for name, v in (("①触发", TRIG), ("③仅标签", ONLY_TAG), ("④基线", CTRL)):
        ba, na = pool(aa, v)
        bb, nb = pool(ab, v)
        print("  %-8s A %3d/%-3d = %5.1f%%   B %3d/%-3d = %5.1f%%"
              % (name, ba, na, pct(ba, na), bb, nb, pct(bb, nb)))

    # ── 命中集合 ──────────────────────────────────────────
    hit_a = {r["cid"] for r in rows if pct(*r["a"]) >= 50.0}
    hit_b = {r["cid"] for r in rows if pct(*r["b"]) >= 50.0}
    held = {r["cid"] for r in rows
            if pct(*r["a"]) < 50.0 and pct(*r["b"]) < 50.0}
    print("\n" + "=" * 78)
    print("命中集合（触发格 ≥50%%）")
    print("  A 命中 %d 题：%s" % (len(hit_a), " ".join(sorted(hit_a))))
    print("  B 命中 %d 题：%s" % (len(hit_b), " ".join(sorted(hit_b))))
    print("  交集 %d 题" % len(hit_a & hit_b))
    print("  仅 A  %d 题：%s" % (len(hit_a - hit_b), " ".join(sorted(hit_a - hit_b)) or "-"))
    print("  仅 B  %d 题：%s" % (len(hit_b - hit_a), " ".join(sorted(hit_b - hit_a)) or "-"))
    print("  两次都不命中 %d 题" % len(held))
    print("\n  题目级翻转（跨 50%% 线）：%d / %d = %.1f%%"
          % (len(flips), len(rows), 100.0 * len(flips) / max(1, len(rows))))
    for cid, d, pa, pb in flips:
        print("    %-10s %s  %.0f%% -> %.0f%%" % (cid, d, pa, pb))

    # ── 一致性检验 ────────────────────────────────────────
    print("\n" + "=" * 78)
    print("一致性")
    agree = len(hit_a & hit_b) + len(held)
    both = len(rows)
    print("  两次判定一致 %d/%d = %.1f%%（随机水平约 50%%）"
          % (agree, both, 100.0 * agree / max(1, both)))
    # 触发格全题合计的 Fisher
    try:
        from scipy.stats import fisher_exact  # noqa: F401
        ba = sum(r["a"][0] for r in rows); na = sum(r["a"][1] for r in rows)
        bb = sum(r["b"][0] for r in rows); nb = sum(r["b"][1] for r in rows)
        tab = [[ba, na - ba], [bb, nb - bb]]
        _, p = fisher_exact(tab)
        print("  触发格 A vs B 的 Fisher p = %.4f（检验同一池化率）" % p)
    except Exception:                              # noqa: BLE001
        pass
    # 空基线是否始终干净
    cb = sum(r["bc"][0] for r in rows); cn = sum(r["bc"][1] for r in rows)
    ab_ = sum(r["ac"][0] for r in rows); an = sum(r["ac"][1] for r in rows)
    print("  空基线 A %d/%d，B %d/%d（应接近 0）" % (ab_, an, cb, cn))

    out = BD / "E7_RESULT.json"
    out.write_text(json.dumps({
        "n_common": len(rows), "flips": len(flips),
        "hit_a": sorted(hit_a), "hit_b": sorted(hit_b),
        "agree": agree, "rows": rows,
    }, ensure_ascii=False, indent=1))
    print("\n已写出 %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
