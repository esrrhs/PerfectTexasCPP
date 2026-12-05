#!/bin/zsh
# R63 P2 外部终审链条 — 2026-11-30 预置（不自动启动）
#
# 用途：P1-L 三臂跑完后，把「锚点全正 + h2h 最高」的 best 检查点送外部 12k 手终审。
# 用法：r63_p2_ext_chain.sh <CKPT_DIR> <TAG> [SEED_BASE]
#   例：r63_p2_ext_chain.sh ~/models/r63_armC/best r63C
#       r63_p2_ext_chain.sh ~/models/r63_pilot/best r63P 96711
# SEED_BASE 可选（默认 96701）：**不同候选必须用不同 seed 段**，否则 CSV 互相污染、
# 跳段逻辑会拿旧候选的段当新候选的段（既污染又误判）。
#
# 与旧 12k 脚本（r61/r62/m6）的差异（两处已修）：
#   1. 二进制/工作目录改用 PerfectTexasCPP/build/perfecttexas（旧脚本硬编码不存在的
#      PerfectTexasCPP/build_rl）。
#   2. 首段停闸的 EV 提取不再用 `grep -oP`（本机 BSD grep 不支持 -P，会让停闸
#      静默失效），改用 python3 正则。
# 本脚本只负责外部通道，不训练、不占 GPU；seed 段 96701–96708 为 R63 P2 预留。
set -u

CKPT=${1:?用法: r63_p2_ext_chain.sh <CKPT_DIR> <TAG> [SEED_BASE]}
TAG=${2:?用法: r63_p2_ext_chain.sh <CKPT_DIR> <TAG> [SEED_BASE]}
SEED_BASE=${3:-96701}

ROOT=/Users/mingming/project/PerfectTexasCPP
BIN="$ROOT/build/perfecttexas"
BASE="$HOME/models/ext_stn2"
LOG="$HOME/models/${TAG}_12k_chain.log"
REPORT="$HOME/models/${TAG}_12k_report.txt"
START_SEED=$SEED_BASE
SEGS=8

[ -d "$CKPT" ] || { echo "检查点不存在: $CKPT" >&2; exit 1; }
[ -x "$BIN" ]  || { echo "二进制不存在: $BIN" >&2; exit 1; }

echo "=== P2 ${TAG} start $(date) | ckpt=$CKPT ===" >> "$LOG"
: > "$REPORT"

first=""
for i in $(seq 0 $((SEGS-1))); do
  s=$((START_SEED + i))
  csv="$BASE/${TAG}_12k_s${s}.csv"
  if [ -s "$csv" ] && [ "$(wc -l < "$csv")" -ge 1501 ]; then
    echo "=== seed $s 已存在，跳过（不覆盖）===" >> "$LOG"
  else
    echo "=== seed $s start $(date) ===" >> "$LOG"
    "$BIN" slumbot --resume "$CKPT" --hands 1500 --temp 0.5 --delay-ms 150 \
      --ah-net --seed "$s" --log "$csv" >> "$LOG" 2>&1
    rc=$?
    echo "=== seed $s end (rc=$rc) $(date) ===" >> "$LOG"
    if [ $rc -ne 0 ] || [ ! -s "$csv" ]; then
      echo "SEED $s FAILED/EMPTY，停止链条（语音保留已跑段）" >> "$LOG"
      break
    fi
  fi
  [ -z "$first" ] && first="$csv"
  python3 "$ROOT/tools/ext_report.py" "$csv" >> "$LOG" 2>&1

  if [ "$s" = "$START_SEED" ]; then
    EV=$(python3 - "$csv" <<'PY'
import sys, subprocess, re, os
root = "/Users/mingming/project/PerfectTexasCPP"
out = subprocess.run(["python3", f"{root}/tools/ext_report.py", sys.argv[1]],
                     capture_output=True, text=True).stdout
m = re.search(r"点估计\s+(-?[0-9.]+)", out)
print(m.group(1) if m else "")
PY
)
    echo "首段停闸检查：EV=$EV（≤−0.45 杀链）" >> "$LOG"
    if [ -n "$EV" ] && python3 -c "import sys;sys.exit(0 if float('$EV')<=-0.45 else 1)"; then
      echo "STOP-GATE KILLED EV=$EV $(date)" >> "$LOG"
      echo "STOP-GATE KILLED EV=$EV $(date)" > "$REPORT"
      exit 1
    fi
  fi
done

segs=()
for i in $(seq 0 $((SEGS-1))); do
  s=$((START_SEED + i))
  [ -s "$BASE/${TAG}_12k_s${s}.csv" ] && segs+=("$BASE/${TAG}_12k_s${s}.csv")
done
python3 "$ROOT/tools/ext_report.py" "${segs[@]}" > "$REPORT" 2>&1
echo "ALL DONE $(date) segs=${#segs[@]}/$SEGS" >> "$REPORT"
echo "=== P2 ${TAG} done $(date) segs=${#segs[@]}/$SEGS ===" >> "$LOG"
