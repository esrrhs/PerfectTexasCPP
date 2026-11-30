#!/bin/zsh
# R63 P2 外部终审链监督器 — 2026-12-01
#
# 用途：包住 r63_p2_ext_chain.sh，让 12k 外部链能无人值守跑完：
#   1. 链条因瞬时网络故障中断 → 等 60s 重试（链条自带「已完成段跳过」，不重复吃手数）；
#   2. 链条被首段停闸杀掉（≤ −0.45）→ 识别标记后**不再重试**（停闸是预登记的「不续跑」）；
#   3. 链条正常跑满 8 段 → 退出 0。
# 上限 5 次尝试，避免无限重试烧外部机时。
set -u

CKPT=${1:?用法: r63_p2_supervisor.sh <CKPT_DIR> <TAG> [SEED_BASE]}
TAG=${2:?用法: r63_p2_supervisor.sh <CKPT_DIR> <TAG> [SEED_BASE]}
SEED_BASE=${3:-96701}

CHAIN="$HOME/models/r63_p2_ext_chain.sh"
LOG="$HOME/models/${TAG}_12k_chain.log"
REPORT="$HOME/models/${TAG}_12k_report.txt"
SUP_LOG="$HOME/models/${TAG}_12k_supervisor.log"

[ -x "$CHAIN" ] || { echo "链条脚本不可执行: $CHAIN" >&2; exit 1; }

for attempt in 1 2 3 4 5; do
  echo "=== supervisor 第 $attempt 次尝试 $(date) | ckpt=$CKPT seed_base=$SEED_BASE ===" >> "$SUP_LOG"
  "$CHAIN" "$CKPT" "$TAG" "$SEED_BASE" >> "$SUP_LOG" 2>&1
  rc=$?
  echo "=== 链条退出 rc=$rc $(date) ===" >> "$SUP_LOG"

  # 停闸：链条写了 STOP-GATE 标记 → 这是预登记的「杀掉」，不重试
  if [ -f "$REPORT" ] && grep -q "STOP-GATE KILLED" "$REPORT" 2>/dev/null; then
    echo "停闸命中（首段 ≤ −0.45），按预登记不续跑 $(date)" >> "$SUP_LOG"
    exit 0
  fi

  # 完成：报告里出现 ALL DONE
  if [ -f "$REPORT" ] && grep -q "ALL DONE" "$REPORT" 2>/dev/null; then
    echo "12k 全部跑完 $(date)" >> "$SUP_LOG"
    exit 0
  fi

  # 段级失败（网络/外部异常）：等 60s 重试
  if [ "$rc" -ne 0 ] || ! grep -q "ALL DONE" "$REPORT" 2>/dev/null; then
    echo "未完成，等 60s 重试（第 $((attempt+1)) 次）" >> "$SUP_LOG"
    sleep 60
  fi
done

echo "重试 5 次仍未完成，交人工 $(date)" >> "$SUP_LOG"
exit 1
