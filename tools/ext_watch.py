#!/usr/bin/env python3
"""旁路外部强模型（Slumbot）小样本定时评测守护脚本。

设计目标：
- 完全独立于训练主进程，通过复制 actor0.pt / actor1.pt / meta.txt 到临时目录评测，零侵入。
- 单会话串行、礼貌限流（默认 --delay-ms 150）。
- 小样本默认每次 100 手（约 8~9 分钟），默认每 100 个 update 评测一次（约 100 分钟），
  保证评测耗时远小于评测间隔（< 10%）。
- 汇总结果写入 <model_dir>/ext_metric_log.csv，原始逐手 CSV 存入 <model_dir>/ext_slumbot/。
- 每次评测完成后可选触发一次 plot_train.py 立即刷新 curve.png。
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time


EXT_HEADER = ["update", "hands", "ev_chips", "se_chips", "ev_bb", "se_bb", "elapsed_s", "csv_path"]


def read_update(meta_path):
    if not os.path.exists(meta_path):
        return 0
    try:
        with open(meta_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("update="):
                    return int(line.split("=", 1)[1].strip())
    except (OSError, ValueError):
        return 0
    return 0


def read_last_eval_update(ext_csv):
    if not os.path.exists(ext_csv):
        return None
    last = None
    try:
        with open(ext_csv, newline="", encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                try:
                    u = int(float(r["update"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if last is None or u > last:
                    last = u
    except OSError:
        return None
    return last


def summarize_slumbot_csv(path):
    vals_chips = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            if not r.get("winnings") or not r.get("adjusted"):
                continue
            try:
                vals_chips.append(float(r["adjusted"]))
            except ValueError:
                continue
    n = len(vals_chips)
    if n == 0:
        return None
    mean_c = sum(vals_chips) / n
    if n > 1:
        var_c = sum((v - mean_c) ** 2 for v in vals_chips) / (n - 1)
        se_c = math.sqrt(var_c / n)
    else:
        se_c = 0.0
    return {
        "hands": n,
        "ev_chips": mean_c,
        "se_chips": se_c,
        "ev_bb": mean_c / 100.0,
        "se_bb": se_c / 100.0,
    }


def append_ext_row(ext_csv, row):
    exists = os.path.exists(ext_csv) and os.path.getsize(ext_csv) > 0
    with open(ext_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXT_HEADER)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_eval(args, upd):
    raw_dir = os.path.join(args.model_dir, "ext_slumbot")
    os.makedirs(raw_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_csv = os.path.join(raw_dir, f"u{upd}_{args.hands}h_{ts}.csv")
    ext_csv = os.path.join(args.model_dir, "ext_metric_log.csv")

    snap_dir = tempfile.mkdtemp(prefix=f"ptx_ext_u{upd}_")
    try:
        for name in ("actor0.pt", "actor1.pt", "meta.txt"):
            src = os.path.join(args.model_dir, name)
            if not os.path.exists(src):
                print(f"[{time.strftime('%F %T')}] skip u{upd}: missing {src}", flush=True)
                return False
            shutil.copy2(src, os.path.join(snap_dir, name))

        cmd = [
            args.bin,
            "slumbot",
            "--ah-net",
            "--hidden", str(args.hidden),
            "--conv-w1", str(args.conv_w1),
            "--conv-w2", str(args.conv_w2),
            "--conv-w3", str(args.conv_w3),
            "--resume", snap_dir,
            "--hands", str(args.hands),
            "--temp", str(args.temp),
            "--delay-ms", str(args.delay_ms),
            "--seed", str(args.seed_base + upd),
            "--log", raw_csv,
        ]
        if args.shared_actor:
            cmd.append("--shared-actor")

        env = os.environ.copy()
        libtorch_lib = os.path.expanduser("~/libtorch/lib")
        if os.path.isdir(libtorch_lib):
            prev = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{libtorch_lib}:{prev}" if prev else libtorch_lib
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")

        print(f"[{time.strftime('%F %T')}] start slumbot eval u{upd} ({args.hands}h, delay={args.delay_ms}ms)", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            print(f"[{time.strftime('%F %T')}] eval failed u{upd} rc={proc.returncode} ({elapsed:.1f}s)\n{proc.stdout}\n{proc.stderr}", flush=True)
            return False

        stat = summarize_slumbot_csv(raw_csv)
        if not stat:
            print(f"[{time.strftime('%F %T')}] eval u{upd} produced empty csv: {raw_csv}", flush=True)
            return False

        row = {
            "update": upd,
            "hands": stat["hands"],
            "ev_chips": f"{stat['ev_chips']:.2f}",
            "se_chips": f"{stat['se_chips']:.2f}",
            "ev_bb": f"{stat['ev_bb']:.4f}",
            "se_bb": f"{stat['se_bb']:.4f}",
            "elapsed_s": f"{elapsed:.1f}",
            "csv_path": raw_csv,
        }
        append_ext_row(ext_csv, row)
        print(
            f"[{time.strftime('%F %T')}] done u{upd}: {stat['hands']}h | "
            f"{stat['ev_bb']:+.4f} ± {stat['se_bb']:.4f} BB/h "
            f"({stat['ev_chips']:+.1f} ± {stat['se_chips']:.1f} chips/h) | {elapsed:.1f}s",
            flush=True,
        )

        if stat["hands"] < args.hands:
            min_hands = max(1, int(args.hands * args.min_hands_ratio))
            level = "ALERT" if stat["hands"] < min_hands else "WARN"
            print(
                f"[{time.strftime('%F %T')}] [{level}] partial eval u{upd}: "
                f"got {stat['hands']}/{args.hands} hands (< {min_hands} threshold), "
                f"check network/Slumbot API errors: {raw_csv}",
                flush=True,
            )

        # 离线导出「面对下注」逐决策 CSV（零外部调用），便于后续计算继续率 vs MDF。
        if not args.no_dump_facing:
            facing_csv = os.path.splitext(raw_csv)[0] + ".facing.csv"
            acmd = [args.bin, "slumbot-analyze", "--csv", raw_csv, "--dump-facing", facing_csv]
            ap = subprocess.run(acmd, env=env, capture_output=True, text=True)
            if ap.returncode == 0 and os.path.exists(facing_csv):
                print(f"[{time.strftime('%F %T')}] facing u{upd}: wrote {facing_csv}", flush=True)
            else:
                print(
                    f"[{time.strftime('%F %T')}] [WARN] slumbot-analyze failed u{upd} rc={ap.returncode}: "
                    f"{(ap.stderr or ap.stdout).strip()[:300]}",
                    flush=True,
                )

        # 顺手跑一次快速只读 policy-stats（零外部调用），监控风格是否出现被动坍缩。
        scmd = [
            args.bin,
            "policy-stats",
            "--ah-net",
            "--hidden", str(args.hidden),
            "--conv-w1", str(args.conv_w1),
            "--conv-w2", str(args.conv_w2),
            "--conv-w3", str(args.conv_w3),
            "--resume", snap_dir,
            "--hands", "300",
            "--temp", "1.0",
        ]
        if args.shared_actor:
            scmd.append("--shared-actor")
        sp = subprocess.run(scmd, env=env, capture_output=True, text=True)
        if sp.returncode == 0:
            for line in sp.stdout.splitlines():
                if any(k in line for k in ("SB 翻前开牌", "BB 翻牌先动", "9 槽动作分布")):
                    print(f"[{time.strftime('%F %T')}] style u{upd}: {line.strip()}", flush=True)

        if args.plot_script and os.path.exists(args.plot_script):
            metric_csv = os.path.join(args.model_dir, "metric_log.csv")
            curve_png = os.path.join(args.model_dir, "curve.png")
            pcmd = [sys.executable, args.plot_script, metric_csv, "--ext-csv", ext_csv, "-o", curve_png]
            if args.train_log and os.path.exists(args.train_log):
                pcmd.extend(["--log", args.train_log])
            p = subprocess.run(pcmd, capture_output=True, text=True)
            if p.returncode == 0:
                print(f"[{time.strftime('%F %T')}] refreshed {curve_png}", flush=True)
            else:
                print(f"[{time.strftime('%F %T')}] plot refresh failed: {p.stderr}", flush=True)
        return True
    finally:
        shutil.rmtree(snap_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="Periodic small-sample Slumbot evaluator")
    ap.add_argument("--model-dir", required=True, help="training output dir (e.g. ~/models/r71_paper_strict)")
    ap.add_argument("--bin", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "perfecttexas"))
    ap.add_argument("--plot-script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_train.py"))
    ap.add_argument("--train-log", default="", help="training main.log path for refreshing curve.png")
    ap.add_argument("--hands", type=int, default=100, help="hands per eval")
    ap.add_argument("--every-updates", type=int, default=100, help="min update gap between evals")
    ap.add_argument("--poll-seconds", type=int, default=60, help="meta.txt polling interval")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--delay-ms", type=int, default=150)
    ap.add_argument("--seed-base", type=int, default=98000)
    ap.add_argument("--hidden", type=int, default=1019)
    ap.add_argument("--conv-w1", type=int, default=96)
    ap.add_argument("--conv-w2", type=int, default=192)
    ap.add_argument("--conv-w3", type=int, default=384)
    ap.add_argument("--shared-actor", action="store_true")
    ap.add_argument("--min-hands-ratio", type=float, default=0.9, help="alert if completed hands < hands * ratio")
    ap.add_argument("--no-dump-facing", action="store_true", help="skip offline slumbot-analyze --dump-facing")
    ap.add_argument("--once", action="store_true", help="run a single eval immediately and exit")
    args = ap.parse_args()

    args.model_dir = os.path.expanduser(args.model_dir)
    args.train_log = os.path.expanduser(args.train_log) if args.train_log else ""
    meta_path = os.path.join(args.model_dir, "meta.txt")
    ext_csv = os.path.join(args.model_dir, "ext_metric_log.csv")

    if args.once:
        upd = read_update(meta_path)
        if upd <= 0:
            print("meta.txt has no valid update", flush=True)
            sys.exit(1)
        ok = run_eval(args, upd)
        sys.exit(0 if ok else 1)

    print(
        f"[{time.strftime('%F %T')}] ext_watch started: model={args.model_dir} "
        f"hands={args.hands} every={args.every_updates}u delay={args.delay_ms}ms",
        flush=True,
    )
    while True:
        upd = read_update(meta_path)
        last = read_last_eval_update(ext_csv)
        if upd > 0 and (last is None or upd - last >= args.every_updates):
            run_eval(args, upd)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
