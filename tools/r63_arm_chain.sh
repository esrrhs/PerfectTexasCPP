#!/bin/zsh
# R63 P1 多臂链条（空闲核利用）— 2026-11-28
#
# 主臂（r63_pilot，com.perfecttexas.r63pilot）之外，用空闲核并行跑变体臂：
#   B: entropy 0.02（探索加大）      → ~/models/r63_armB
#   C: lr 1e-4（更稳的学习率）       → ~/models/r63_armC
#   E: conv 宽 32/64/128（容量 2×）  → ~/models/r63_armE（单手成本 ~2×，跑得慢些）
# 每臂独立 200M 手目标（与主臂同）、独立随跑闸门（h2h 近 30 读数均值 < −20 自停）、
# 独立 metric（H2H vs stn2 + 三锚点）。终选规则（预登记）：P2 外部只送
# 「锚点全正的臂里 h2h 最高」的那一个 best。
# 用法: r63_arm_chain.sh <B|C|E>
set -u

ARM=${1:?用法: r63_arm_chain.sh <B|C|E>}
ROOT=/Users/mingming/project/PerfectTexasCPP
BIN="$ROOT/build/perfecttexas"
BASELINE=/Users/mingming/models/stn2
TARGET_UPDATES=390625   # = 200M 手

case $ARM in
  B) OUT="$HOME/models/r63_armB"; SEED=63002; EXTRA=(--entropy 0.02) ;;
  C) OUT="$HOME/models/r63_armC"; SEED=63003; EXTRA=(--lr 1e-4) ;;
  E) OUT="$HOME/models/r63_armE"; SEED=63004; EXTRA=(--conv-w1 32 --conv-w2 64 --conv-w3 128) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

LOG="$HOME/models/r63_arm$ARM.chain.log"
PIDFILE="$HOME/models/.r63_arm$ARM.pid"
DONE_FLAG="$HOME/models/.r63_arm$ARM.done"
STOP_FLAG="$HOME/models/.r63_arm$ARM.STOP"
FAILS_FILE="$HOME/models/.r63_arm$ARM.fails"
GATE_LOG="$HOME/models/r63_arm$ARM.gate_report.txt"

[ -f "$STOP_FLAG" ] && exit 0
[ -f "$DONE_FLAG" ] && exit 0

if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$old" ] && [ "$old" != "$$" ] && kill -0 "$old" 2>/dev/null &&
     ps -p "$old" -o command= | grep -q "r63_arm_chain.sh $ARM"; then
    exit 0
  fi
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

# ---- 随跑闸门 ----
if [ -f "$OUT/metric_log.csv" ]; then
  h=$(tail -30 "$OUT/metric_log.csv" | awk -F, '$1 ~ /^[0-9]+$/ {s+=$2; n++} END {if (n>0) printf "%.1f", s/n}')
  if [ -n "$h" ] && [ "$(echo "$h < -20" | bc 2>/dev/null)" = "1" ]; then
    touch "$STOP_FLAG"
    echo "!! 臂 $ARM 随跑闸门：h2h 近 30 读数均值 $h < −20 → 停 $(date)" >> "$LOG"
    exit 0
  fi
fi

# ---- 全局进度（--update-offset 口径）----
INITIAL_OFFSET=0
u=$(tail -1 "$OUT/metric_log.csv" 2>/dev/null | awk -F, '$1 ~ /^[0-9]+$/ {print $1}')
if [ -z "$u" ]; then u=$INITIAL_OFFSET; fi
remaining=$((TARGET_UPDATES - u))
echo "=== 臂 $ARM 重入 $(date) PID=$$ | 全局 $u/$TARGET_UPDATES ===" >> "$LOG"

if [ "$remaining" -le 0 ]; then
  {
    echo "=== R63 臂 $ARM 终局报告 $(date) ==="
    CAND="$OUT/best"
    [ -d "$CAND" ] || CAND="$OUT"
    echo "被评检查点：$CAND"
    tail -8 "$OUT/metric_log.csv" 2>/dev/null
    awk -F, '$7==1' "$OUT/metric_log.csv" 2>/dev/null | tail -5
    "$BIN" match --a "$CAND" --b "$BASELINE" --hands 8000 --seed 88488 --ah-net
    "$BIN" eval --resume "$CAND" --vs solid --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs rule --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs random --hands 4000 --seed 31337 --ah-net
  } > "$GATE_LOG" 2>&1
  echo "臂 $ARM gate report written $(date)" >> "$LOG"
  touch "$DONE_FLAG"
  exit 0
fi

seg="$OUT/seg_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUT"
echo "臂 $ARM 续跑：剩余 $remaining → $seg" >> "$LOG"

/usr/bin/caffeinate -is "$BIN" train \
  --out "$OUT" --resume "$OUT" --seed "$SEED" \
  --updates "$remaining" --games 512 --workers 4 --threads 1 \
  --ah-net --trinal-clip 3.0 --value-clip --oracle-coef 0.0 \
  --minibatch 128 --league 0.30 --rule-prob 0.05 --random-prob 0.05 \
  --league-auto --league-rr-hands 500 --league-window 8 --champion-prob 0.10 \
  --metric-baseline "$BASELINE" --metric-h2h-hands 8000 --metric-anchor-hands 4000 \
  --update-offset "$u" \
  --eval-every 200 --eval-games 512 \
  ${EXTRA[@]} > "$seg" 2>&1
rc=$?

if [ "$rc" -eq 0 ] && grep -qE "^ +[0-9]+ +512 " "$seg"; then
  echo > "$FAILS_FILE"
  echo "臂 $ARM 段完成 rc=0 $(date)" >> "$LOG"
else
  n=$(($(cat "$FAILS_FILE" 2>/dev/null || echo 0) + 1))
  echo "$n" > "$FAILS_FILE"
  echo "!! 臂 $ARM 段失败 rc=$rc 连败 $n $(date)，段尾：" >> "$LOG"
  tail -5 "$seg" >> "$LOG"
  if [ "$n" -ge 5 ]; then
    touch "$STOP_FLAG"
    echo "!! 臂 $ARM 连败 5 次，停（写 STOP）" >> "$LOG"
  fi
fi
exit 0
