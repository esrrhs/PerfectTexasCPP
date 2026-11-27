#!/bin/zsh
# R63 P0 pilot 链条 — 2026-11-28
#
# 路线 A（AlphaHoldem 式纯 RL）P0：5M 手 pilot（9766 updates × 512 局）。
# 配方 = 论文口径：双 ConvNet 表征（--ah-net）+ Trinal-Clip PPO（δ1=3）
#        + 价值目标截断（δ2/δ3 动态）+ 纯游戏奖励（oracle 0）
#        + 联赛自动化（PFSP 快照权重 + champion）+ 模型选择 metric（H2H vs stn2）。
# 预登记判据见 docs/ITERATION_LEDGER.md「R63 P0 启动」：
#   闸门 = pilot 的 16k H2H vs stn2 ≥ −20 筹码/手 且三锚点不降。
#
# 防事故设计（继承 m6/r62 链条教训）：
#   (1) launchd 托管（KeepAlive）；本脚本单次运行跑完剩余 updates 即退出，
#       由 launchd 重入；幂等：--resume 续跑 + 剩余 updates 从训练日志推导；
#   (2) 连续失败 ≥5 次自动停（写 STOP 旗标），防 KeepAlive 崩溃循环；
#   (3) 完成后自动出闸门报告（best/终局检查点 vs stn2 配对 H2H + 三锚点）。
set -u

ROOT=/Users/mingming/project/TexasMCCFR
BIN="$ROOT/build/perfecttexas"
OUT="$HOME/models/r63_pilot"
LOG="$HOME/models/r63_pilot_chain.log"
PIDFILE="$HOME/models/.r63_pilot.pid"
DONE_FLAG="$HOME/models/.r63_pilot.done"
STOP_FLAG="$HOME/models/.r63_pilot.STOP"
FAILS_FILE="$HOME/models/.r63_pilot.fails"
GATE_LOG="$HOME/models/r63_pilot_gate_report.txt"
BASELINE=/Users/mingming/models/stn2
TARGET_UPDATES=9766   # = 5,000,192 手

[ -f "$STOP_FLAG" ] && exit 0
[ -f "$DONE_FLAG" ] && exit 0

# ---- 单实例锁 ----
if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null)
  if [ -n "$old" ] && [ "$old" != "$$" ] && kill -0 "$old" 2>/dev/null &&
     ps -p "$old" -o command= | grep -q "r63_pilot_chain.sh"; then
    exit 0
  fi
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

echo "=== R63 pilot 链条重入 $(date) PID=$$ ===" >> "$LOG"

# ---- 进度：从已完成段的训练日志抓最后的 update 号 ----
u=$(grep -hE "^ +[0-9]+ +512 " "$OUT"/seg_*.log 2>/dev/null | tail -1 | awk '{print $1}')
u=${u:-0}
remaining=$((TARGET_UPDATES - u))

if [ "$remaining" -le 0 ]; then
  # ---- 完成出闸门报告（预登记判据）----
  {
    echo "=== R63 P0 闸门报告 $(date) ==="
    echo "训练量：$u updates × 512 = $((u * 512)) 手（目标 $((TARGET_UPDATES * 512))）"
    CAND="$OUT/best"
    [ -d "$CAND" ] || CAND="$OUT"
    echo "被评检查点：$CAND"
    echo "--- metric_log 末 5 行（每行 = 一次间隔评估；h2h 列即 vs stn2 配对 16k 手）---"
    tail -5 "$OUT/metric_log.csv" 2>/dev/null
    echo "--- 训练内 best 行 ---"
    sort -t, -k2 -g "$OUT/metric_log.csv" 2>/dev/null | tail -3
    echo "--- 终局确认（新 seed 88488，独立于训练内 metric 口径）---"
    "$BIN" match --a "$CAND" --b "$BASELINE" --hands 8000 --seed 88488 --ah-net
    "$BIN" eval --resume "$CAND" --vs solid --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs rule --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs random --hands 4000 --seed 31337 --ah-net
    echo "--- 判据（预登记）：16k H2H ≥ -20 筹码/手 且 rule/random/solid 全正 → 过闸 ---"
  } > "$GATE_LOG" 2>&1
  echo "gate report written $(date)" >> "$LOG"
  touch "$DONE_FLAG"
  exit 0
fi

# ---- 剩余 updates 续跑（--resume 幂等）----
rm -f "$FAILS_FILE.bak"
seg="$OUT/seg_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUT"
echo "续跑：已完成 $u updates，剩余 $remaining → $seg" >> "$LOG"

/usr/bin/caffeinate -is "$BIN" train \
  --out "$OUT" --resume "$OUT" --seed 63001 \
  --updates "$remaining" --games 512 --workers 5 --threads 1 \
  --ah-net --trinal-clip 3.0 --value-clip --oracle-coef 0.0 \
  --lr 3e-4 --minibatch 128 --entropy 0.01 \
  --league 0.30 --rule-prob 0.05 --random-prob 0.05 \
  --league-auto --league-rr-hands 500 --league-window 8 --champion-prob 0.10 \
  --metric-baseline "$BASELINE" --metric-h2h-hands 8000 --metric-anchor-hands 4000 \
  --eval-every 100 --eval-games 512 > "$seg" 2>&1
rc=$?

# 段尾自检：日志里必须有 update 行且无致命错误
if [ "$rc" -eq 0 ] && grep -qE "^ +[0-9]+ +512 " "$seg"; then
  echo > "$FAILS_FILE"   # 清零连败计数
  echo "段完成 rc=0 $(date)" >> "$LOG"
else
  n=$(($(cat "$FAILS_FILE" 2>/dev/null || echo 0) + 1))
  echo "$n" > "$FAILS_FILE"
  echo "!! 段失败 rc=$rc 连败 $n $(date)，段尾：" >> "$LOG"
  tail -5 "$seg" >> "$LOG"
  if [ "$n" -ge 5 ]; then
    touch "$STOP_FLAG"
    echo "!! 连败 5 次，停链条（写 STOP）" >> "$LOG"
  fi
fi
exit 0
