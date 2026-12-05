#!/bin/zsh
# R63 P1-L 链条（原 P0 pilot 链条扩展）— 2026-11-28
#
# P1-L：从 P0 pilot 检查点续训到 200M 手（390625 updates × 512，用户 11-28 扩容）。
# 配方不变：双 ConvNet（--ah-net）+ Trinal-Clip PPO（δ1=3）+ 价值截断 + 纯游戏奖励
#        + 联赛自动化（PFSP + champion）+ metric（H2H vs stn2 + 三锚点）。
# 用户裁决（11-28，对预登记 fallback 的授权延续）：pilot 闸门 solid FAIL 但曲线存活
#        → 升 P1-L（用户 11-28 扩容至 200M 手，~6.4 天 @ 实测 2.76 ms/手）。
#
# 随跑闸门（预登记）：metric_log 最近 30 个 h2h 读数均值 < −20 筹码/手 → 自动停链条。
# 其余判读在完成/中检时人工做（solid 斜率、rule/random）。
#
# 防事故（继承 m6/r62/p0 教训）：launchd KeepAlive + 幂等续跑 + 连败 5 次自停 + 完成出报告。
set -u

ROOT=/Users/mingming/project/PerfectTexasCPP
BIN="$ROOT/build/perfecttexas"
OUT="$HOME/models/r63_pilot"
LOG="$HOME/models/r63_pilot_chain.log"
PIDFILE="$HOME/models/.r63_pilot.pid"
DONE_FLAG="$HOME/models/.r63_pilot.done"
STOP_FLAG="$HOME/models/.r63_pilot.STOP"
FAILS_FILE="$HOME/models/.r63_pilot.fails"
GATE_LOG="$HOME/models/r63_pilot_gate_report.txt"
BASELINE=/Users/mingming/models/stn2
TARGET_UPDATES=390625   # = 200,000,000 手（用户 11-28 扩容：100M → 200M）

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

# ---- 随跑闸门：h2h 近 30 读数均值 < −20 → 自动停 ----
if [ -f "$OUT/metric_log.csv" ]; then
  h=$(tail -30 "$OUT/metric_log.csv" | awk -F, 'NR>0 {s+=$2; n++} END {if (n>0) printf "%.1f", s/n}')
  if [ -n "$h" ] && [ "$(echo "$h < -20" | bc 2>/dev/null)" = "1" ]; then
    touch "$STOP_FLAG"
    echo "!! 随跑闸门触发：h2h 近 30 读数均值 $h < −20 → 停链条 $(date)" >> "$LOG"
    exit 0
  fi
fi

# ---- 进度：全局 update = metric_log 末行（train 以 --update-offset 写全局编号）----
# 历史教训：重启后 train 本地计数器从 1 重数，多段运行在 metric_log/seg 里互相
# 冲突，进度解析失真（11-28 实测错报 3% vs 真实 7.5%）。现以全局编号为准。
INITIAL_OFFSET=28966   # 本次切换时磁盘检查点的全局编号（22,566 + 6,400）
u=$(tail -1 "$OUT/metric_log.csv" 2>/dev/null | awk -F, '$1 ~ /^[0-9]+$/ {print $1}')
if [ -z "$u" ]; then u=$INITIAL_OFFSET; fi
remaining=$((TARGET_UPDATES - u))
echo "=== R63 P1-L 链条重入 $(date) PID=$$ | 全局 $u/$TARGET_UPDATES ===" >> "$LOG"

if [ "$remaining" -le 0 ]; then
  {
    echo "=== R63 P1-L 终局报告 $(date) ==="
    echo "训练量：$u updates × 512 = $((u * 512)) 手（目标 $((TARGET_UPDATES * 512))）"
    CAND="$OUT/best"
    [ -d "$CAND" ] || CAND="$OUT"
    echo "被评检查点：$CAND"
    echo "--- metric_log 末 8 行 ---"
    tail -8 "$OUT/metric_log.csv" 2>/dev/null
    echo "--- 训练内 best（锚点全正 + h2h 创新高）---"
    awk -F, '$7==1' "$OUT/metric_log.csv" 2>/dev/null | tail -5
    echo "--- 终局确认（seed 88488）---"
    "$BIN" match --a "$CAND" --b "$BASELINE" --hands 8000 --seed 88488 --ah-net
    "$BIN" eval --resume "$CAND" --vs solid --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs rule --hands 4000 --seed 31337 --ah-net
    "$BIN" eval --resume "$CAND" --vs random --hands 4000 --seed 31337 --ah-net
    echo "--- P2 建议：best 检查点进外部 12k 终审（≥ −0.218 采纳，泥泞区升两侧各 29k）---"
  } > "$GATE_LOG" 2>&1
  echo "P1-L gate report written $(date)" >> "$LOG"
  touch "$DONE_FLAG"
  exit 0
fi

# ---- 续跑 ----
seg="$OUT/seg_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$OUT"
echo "续跑：剩余 $remaining updates → $seg" >> "$LOG"

/usr/bin/caffeinate -is "$BIN" train \
  --out "$OUT" --resume "$OUT" --seed 63001 \
  --updates "$remaining" --games 512 --workers 5 --threads 1 \
  --ah-net --trinal-clip 3.0 --value-clip --oracle-coef 0.0 \
  --lr 3e-4 --minibatch 128 --entropy 0.01 \
  --league 0.30 --rule-prob 0.05 --random-prob 0.05 \
  --league-auto --league-rr-hands 500 --league-window 8 --champion-prob 0.10 \
  --metric-baseline "$BASELINE" --metric-h2h-hands 8000 --metric-anchor-hands 4000 \
  --update-offset "$u" \
  --eval-every 200 --eval-games 512 > "$seg" 2>&1
rc=$?

if [ "$rc" -eq 0 ] && grep -qE "^ +[0-9]+ +512 " "$seg"; then  # 段内有 update 行
  echo > "$FAILS_FILE"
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
