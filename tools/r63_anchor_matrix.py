#!/usr/bin/env python3
"""R63 P1 独立锚点矩阵：每臂 best vs stn2，同种子配对，算 Δ vs stn2。

口径固定（与 tools/r63_p1_accept.sh 的锚点部分一致）：
  solid/rule/random 各 4000 手（= 8000 座位手），两组训练内从未用过的独立种子
  818181 / 818182。stn2 作为同种子配对参考 → Δ = 臂读数 − stn2 读数。
为什么要 Δ：锚点的绝对值是「对这个脚本对手的战绩」，量纲随对手强度漂移；
Δ vs stn2 才是「比基线强多少」，可比、可跨臂排名。
"""
import re
import subprocess
import sys
from statistics import mean

BIN = "/Users/mingming/project/PerfectTexasCPP/build/perfecttexas"
CK = {
    "main": ("/Users/mingming/models/r63_pilot/best", True),
    "C": ("/Users/mingming/models/r63_armC/best", True),
    "E": ("/Users/mingming/models/r63_armE/best", True),
    "stn2": ("/Users/mingming/models/stn2", False),
}
ANCHORS = ["solid", "rule", "random"]
SEEDS = [818181, 818182]
HANDS = 4000


def run(dirpath, anchor, seed, ahnet):
    cmd = [BIN, "eval", "--resume", dirpath, "--vs", anchor,
           "--hands", str(HANDS), "--seed", str(seed)]
    if ahnet:
        cmd.append("--ah-net")
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"([+-][\d.]+) ± ([\d.]+)", out)
    if not m:
        raise RuntimeError(f"parse fail: {out[:200]}")
    return float(m.group(1)), float(m.group(2))


res = {}
for name, (d, ah) in CK.items():
    for a in ANCHORS:
        for s in SEEDS:
            v, se = run(d, a, s, ah)
            res[(name, a, s)] = (v, se)
            print(f"  {name:5s} {a:7s} seed {s}: {v:+9.1f} ± {se:.1f}", flush=True)

print("\n=== 两组独立种子均值 / Δ vs stn2 ===")
print(f"{'臂':6s}{'锚点':8s}{'均值':>10s}{'极差':>9s}{'stn2均值':>11s}{'Δ vs stn2':>12s}")
summary = {}
for name in CK:
    for a in ANCHORS:
        vals = [res[(name, a, s)][0] for s in SEEDS]
        base = [res[("stn2", a, s)][0] for s in SEEDS]
        m, b = mean(vals), mean(base)
        summary[(name, a)] = (m, m - b, max(vals) - min(vals))
        print(f"{name:6s}{a:8s}{m:+10.1f}{max(vals)-min(vals):9.1f}{b:+11.1f}{m-b:+12.1f}")
