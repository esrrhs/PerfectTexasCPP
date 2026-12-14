#!/usr/bin/env python3
"""PerfectTexasCPP 训练曲线绘图。

只依赖 matplotlib；数据来自两处：
  1. <out>/metric_log.csv —— 每次 [eval] 一行：update,h2h,rule,random,solid,best_h2h,is_best
  2. 训练日志的 update 行 —— pgLoss / vLoss / entropy / kl / upd/s

用法:
  # 出图一次
  python3 tools/plot_train.py ~/models/r70_align/metric_log.csv \
      --log ~/models/r70_align_train.log \
      -o ~/models/r70_align/curve.png

  # 训练中实时刷新（每 60 秒重画并覆盖同一文件，看图软件会自动刷新）
  python3 tools/plot_train.py ~/models/r70_align/metric_log.csv \
      --log ~/models/r70_align_train.log \
      -o ~/models/r70_align/curve.png --watch 60

注意：锚点单位是「筹码/手」（1 BB = 100 筹码，盲注 50/100）。
"""
import argparse
import csv
import math
import os
import re
import time

import matplotlib

matplotlib.use("Agg")  # 无图形界面也能出图
import matplotlib.pyplot as plt

# update 行示例：
#   1  3000  44.5  28.7  13.9  17.4  -0.0009  0.0199  1.752  2.3e-03  0.01 | ret ...
UPDATE_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)"
    r"\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)"
    r"\s+([-+0-9.eE]+)\s*\|"
)
HS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+h/s\b")


def read_metric(path):
    """读 metric_log.csv，容忍半行/坏行。"""
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, newline="", errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({k: float(v) for k, v in r.items() if k is not None})
            except (TypeError, ValueError):
                continue  # 正在写的最后一行可能不完整
    return rows


def read_log(path):
    """从训练日志解析 update 行。"""
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, errors="ignore") as f:
        for line in f:
            m = UPDATE_RE.match(line)
            if not m:
                continue
            g = m.groups()
            row = {
                "update": float(g[0]),
                "games": float(g[1]),
                "pgLoss": float(g[6]),
                "vLoss": float(g[7]),
                "entropy": float(g[8]),
                "kl": float(g[9]),
                "upd_s": float(g[10]),
            }
            mh = HS_RE.search(line)
            if mh:
                row["hands_s"] = float(mh.group(1))
            rows.append(row)
    return rows


def read_ext_metric(path):
    """读外部评测汇总 CSV（ext_metric_log.csv），容忍半行/坏行。"""
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, newline="", errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                upd = float(r["update"])
                ev_bb = float(r["ev_bb"])
                se_bb = float(r["se_bb"])
                hands = int(float(r.get("hands", 0)))
                if not (math.isfinite(upd) and math.isfinite(ev_bb) and math.isfinite(se_bb)):
                    continue
                rows.append({
                    "update": upd,
                    "hands": hands,
                    "ev_bb": ev_bb,
                    "se_bb": se_bb,
                })
            except (KeyError, TypeError, ValueError):
                continue
    rows.sort(key=lambda x: x["update"])
    return rows


def _series(rows, key):
    return [r["update"] for r in rows if key in r], [r[key] for r in rows if key in r]


def _moving_avg(xs, ys, window=5):
    if len(ys) < 2:
        return [], []
    w = max(2, min(window, len(ys)))
    mxs, mys = [], []
    for i in range(len(ys)):
        s = max(0, i - w + 1)
        mxs.append(xs[i])
        mys.append(sum(ys[s : i + 1]) / (i - s + 1))
    return mxs, mys


def render(csv_path, log_path, out_path, ext_csv_path=""):
    met = read_metric(csv_path)
    log = read_log(log_path)
    if not ext_csv_path and csv_path:
        cand = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "ext_metric_log.csv")
        if os.path.exists(cand):
            ext_csv_path = cand
    ext = read_ext_metric(ext_csv_path)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.0))
    fig.suptitle("PerfectTexasCPP — training monitor", fontsize=13)

    # 1) 内部锚点（筹码/手）
    ax = axes[0][0]
    has_h2h = any(abs(r.get("h2h", 0.0)) > 1e-9 for r in met)
    anchor_specs = [
        ("rule", "rule", "tab:green"),
        ("random", "random", "tab:gray"),
        ("solid", "solid", "tab:orange"),
    ]
    if has_h2h:
        anchor_specs.insert(0, ("h2h", "h2h vs best", "tab:blue"))
    for key, label, color in anchor_specs:
        xs, ys = _series(met, key)
        if xs:
            ax.plot(xs, ys, marker="o", ms=3, lw=1.4, label=label, color=color)
    if not met:
        ax.text(0.5, 0.5, "metric_log.csv 还没有数据\n（每个 --eval-every 才写一行）",
                ha="center", va="center", transform=ax.transAxes, fontsize=10, color="0.4")
    ax.axhline(0.0, color="0.75", lw=0.8, ls="--")
    ax.set_title("Internal anchors (chips/hand)")
    ax.set_xlabel("update")
    ax.set_ylabel("chips / hand")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    # 2) vs solid 单独放大 + 5 点滑动平均
    ax = axes[0][1]
    sx, sy = _series(met, "solid")
    if sx:
        ax.plot(sx, sy, marker="o", ms=3, lw=1.0, alpha=0.55, color="tab:orange", label="solid (raw)")
        mxs, mys = _moving_avg(sx, sy, window=5)
        if mxs:
            ax.plot(mxs, mys, lw=2.0, color="tab:red", label="5-eval moving avg")
        ax.axhline(0.0, color="0.5", lw=1.0, ls="--")
        ax.legend(fontsize=8, loc="best")
    else:
        ax.text(0.5, 0.5, "no solid data yet", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color="0.4")
    ax.set_title("vs solid (chips/hand, 100 = 1 BB)")
    ax.set_xlabel("update")
    ax.set_ylabel("chips / hand")
    ax.grid(alpha=0.25)

    # 3) 外部强模型：vs Slumbot（BB/hand ± SE）
    ax = axes[0][2]
    if ext:
        ex = [r["update"] for r in ext]
        ey = [r["ev_bb"] for r in ext]
        ese = [r["se_bb"] for r in ext]
        ax.errorbar(
            ex, ey, yerr=ese, fmt="-o", ms=4, lw=1.6, capsize=3,
            color="tab:blue", ecolor="tab:blue", alpha=0.9,
            label=f"Slumbot (adjusted EV ± 1 SE, last={ext[-1]['hands']}h)",
        )
        ax.axhline(0.0, color="0.5", lw=1.0, ls="--")
        ax.legend(fontsize=8, loc="best")
    else:
        ax.text(0.5, 0.5, "No external Slumbot data yet\n(ext_metric_log.csv)",
                ha="center", va="center", transform=ax.transAxes, fontsize=10, color="0.4")
    ax.set_title("External: vs Slumbot (BB/hand ± SE)")
    ax.set_xlabel("update")
    ax.set_ylabel("BB / hand")
    ax.grid(alpha=0.25)

    # 4) PPO 损失
    ax = axes[1][0]
    for key, label, color in [
        ("pgLoss", "policy loss", "tab:red"),
        ("vLoss", "value loss", "tab:purple"),
    ]:
        xs, ys = _series(log, key)
        if xs:
            ax.plot(xs, ys, lw=1.4, label=label, color=color)
    if not log:
        ax.text(0.5, 0.5, "训练日志还没有 update 行\n（stdout 块缓冲，首个 update 结束才刷出）",
                ha="center", va="center", transform=ax.transAxes, fontsize=10, color="0.4")
    ax.axhline(0.0, color="0.75", lw=0.8, ls="--")
    ax.set_title("PPO loss")
    ax.set_xlabel("update")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    # 5) 熵 / KL（KL 常很小，用右轴）
    ax = axes[1][1]
    xs, ys = _series(log, "entropy")
    if xs:
        ax.plot(xs, ys, lw=1.4, color="tab:cyan", label="entropy")
        ax.set_ylabel("entropy", color="tab:cyan")
        ax.tick_params(axis="y", labelcolor="tab:cyan")
    ax2 = ax.twinx()
    xs2, ys2 = _series(log, "kl")
    if xs2:
        ax2.plot(xs2, ys2, lw=1.4, color="tab:brown", label="approx KL")
        ax2.set_ylabel("KL", color="tab:brown")
        ax2.tick_params(axis="y", labelcolor="tab:brown")
    ax.set_title("Entropy (left) / approx KL (right)")
    ax.set_xlabel("update")
    ax.grid(alpha=0.25)

    # 6) 吞吐（优先画 hands/s，旧日志回落 upd/s）
    ax = axes[1][2]
    xh, yh = _series(log, "hands_s")
    if xh:
        ax.plot(xh, yh, marker="o", ms=3, lw=1.4, color="tab:blue")
        if len(yh) >= 2:
            avg = sum(yh) / len(yh)
            eta_days = 2.7e9 / avg / 86400.0 if avg > 0 else 0.0
            ax.axhline(avg, color="tab:orange", lw=0.9, ls="--",
                       label=f"mean {avg:.0f} h/s (2.7B ETA ≈ {eta_days:.1f}d)")
            ax.legend(fontsize=8)
        ax.set_ylabel("hands / s")
    else:
        xs, ys = _series(log, "upd_s")
        if xs:
            ax.plot(xs, ys, marker="o", ms=3, lw=1.4, color="tab:blue")
            if len(ys) >= 3:
                avg = sum(ys) / len(ys)
                ax.axhline(avg, color="tab:orange", lw=0.9, ls="--",
                           label=f"mean {avg:.3f} upd/s (≈{60/avg:.1f} min/update)")
                ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "no throughput yet", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="0.4")
        ax.set_ylabel("updates / s")
    ax.set_title("Throughput")
    ax.set_xlabel("update")
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"wrote {out_path}  (metric rows={len(met)}, log rows={len(log)}, ext rows={len(ext)})")


def main():
    ap = argparse.ArgumentParser(description="PerfectTexasCPP training curve plotter")
    ap.add_argument("csv", help="<out>/metric_log.csv")
    ap.add_argument("--log", default="", help="training stdout log (parsed for loss/entropy/kl)")
    ap.add_argument("--ext-csv", default="", help="external eval summary csv (default: <csv_dir>/ext_metric_log.csv)")
    ap.add_argument("-o", "--out", default="curve.png", help="output png path")
    ap.add_argument("--watch", type=float, default=0,
                    help="redraw every N seconds (0 = once)")
    args = ap.parse_args()

    if args.watch and args.watch > 0:
        while True:
            try:
                render(args.csv, args.log, args.out, args.ext_csv)
            except Exception as exc:  # 训练中文件可能正被写
                print("render skipped:", exc)
            time.sleep(args.watch)
    else:
        render(args.csv, args.log, args.out, args.ext_csv)


if __name__ == "__main__":
    main()
