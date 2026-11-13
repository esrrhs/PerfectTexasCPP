#!/usr/bin/env python3
"""外部扩样裁决：两组 CSV（候选 vs 基线）的合并对比与 2σ 判据。

背景（R62）：GOAL.md 的 L0 采纳线是「候选点估计 ≥ 基线 + 2·SE_diff」，
需要**两侧分别**算均值/SE 再求差值；`tools/ext_report.py` 只能给单组合并
读数，把两侧文件喂进去会算成一个混合均值，无法裁决。本工具补齐这一环。

口径与 `tools/ext_report.py` 完全一致：逐手 `adjusted` 列 / 100 = BB/手，
只取 `winnings` 非空的行；SE = 样本标准差 / sqrt(n)。

用法：
  python3 tools/ext_compare.py --cand FILE [FILE ...] --base FILE [FILE ...] \
      [--title TEXT] [--abs-gate -0.22] [--out FILE] [--quiet-segments]

示例（R62 中期，历史 + 已完成新段）：
  B=~/models/ext_stn2
  python3 tools/ext_compare.py --title "R62 中期" \
      --cand $B/r43_12k_s96033_trunc498.csv $B/r43_12k_s9603[3-9].csv \
             $B/r43_s1500_s96032.csv $B/r62_cand_s9630[1-6].csv \
      --base $B/s1.csv $B/s2.csv $B/s3.csv $B/s9600[4-9].csv \
             $B/s96013_base.csv $B/r62_base_s9640[1-6].csv
"""
import argparse
import csv
import math
import os
import sys


def load(files):
    """返回 (全部逐手值, [(文件名, 该段逐手值), ...])。"""
    all_vals = []
    per_file = []
    for p in files:
        vals = []
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if not r.get("winnings") or not r.get("adjusted"):
                    continue
                vals.append(float(r["adjusted"]) / 100.0)
        all_vals.extend(vals)
        per_file.append((os.path.basename(p), vals))
    return all_vals, per_file


def stat(vals):
    n = len(vals)
    if n < 2:
        return n, (vals[0] if n else float("nan")), float("nan"), float("nan")
    mean = sum(vals) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (n - 1))
    return n, mean, sd, sd / math.sqrt(n)


def segments(name, per_file, out):
    print("\n%s逐段（看漂移 / 截断）：" % name, file=out)
    for fn, vals in per_file:
        n, m, sd, se = stat(vals)
        flag = "  <-- 不足 1450 手，疑似截断" if n < 1450 else ""
        print(f"  {fn:<40s} n={n:5d}  {m:+7.3f} BB/手 (SE {se:5.3f}){flag}", file=out)


def main():
    ap = argparse.ArgumentParser(description="候选 vs 基线 外部扩样裁决（2σ）")
    ap.add_argument("--cand", nargs="+", required=True, help="候选侧 CSV")
    ap.add_argument("--base", nargs="+", required=True, help="基线侧 CSV")
    ap.add_argument("--title", default="外部扩样裁决")
    ap.add_argument("--abs-gate", type=float, default=-0.22,
                    help="L0 绝对门槛（默认 -0.22 BB/手）")
    ap.add_argument("--out", help="同时写入该文件（默认只打屏）")
    ap.add_argument("--quiet-segments", action="store_true", help="不打印逐段")
    a = ap.parse_args()

    for p in a.cand + a.base:
        if not os.path.isfile(p):
            sys.exit("文件不存在: %s" % p)

    cv, cfiles = load(a.cand)
    bv, bfiles = load(a.base)
    nc, mc, sdc, sec = stat(cv)
    nb, mb, sdb, seb = stat(bv)
    diff = mc - mb
    se_diff = math.sqrt(sec ** 2 + seb ** 2)
    z = diff / se_diff if se_diff > 0 else float("nan")
    need = 2.0 * se_diff

    out = open(a.out, "w") if a.out else sys.stdout
    print(f"=== {a.title} ===", file=out)
    print(f"候选侧: n={nc:>6}  均值 {mc:+.4f} BB/手  SD {sdc:6.2f}  SE {sec:.4f}", file=out)
    print(f"基线侧: n={nb:>6}  均值 {mb:+.4f} BB/手  SD {sdb:6.2f}  SE {seb:.4f}", file=out)
    print(f"差值  : {diff:+.4f} BB/手（候选更好为正）  SE_diff {se_diff:.4f}  → {z:.2f}σ", file=out)
    print(f"2σ 判据: 差值需 ≥ {need:+.4f}  → {'PASS 采纳' if diff >= need else 'FAIL 未过线'}", file=out)
    print(f"绝对门槛 {a.abs_gate:+.2f}: 候选 {mc:+.4f} → "
          f"{'PASS' if mc >= a.abs_gate else 'FAIL'}", file=out)
    print(f"判据状态: 2σ={'过' if diff >= need else '不过'} / "
          f"绝对门槛={'过' if mc >= a.abs_gate else '不过'}（两者都过才采纳）", file=out)
    if not a.quiet_segments:
        segments("候选", cfiles, out)
        segments("基线", bfiles, out)
    print(f"\n文件数: 候选 {len(a.cand)} / 基线 {len(a.base)}；"
          f"手数: 候选 {nc} / 基线 {nb}", file=out)
    if a.out:
        out.close()
        print(f"报告已写入 {a.out}")


if __name__ == "__main__":
    main()
