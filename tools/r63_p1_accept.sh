#!/bin/zsh
# R63 P1-L 验收：16k H2H vs stn2 + 三锚点（rule/random/solid）
#
# 用法: r63_p1_accept.sh <CKPT_DIR> <TAG> [BASE] [H2H_SEED] [ANCHOR_SEED] [--same-seed]
#   例: r63_p1_accept.sh ~/models/r63_armC/best r63C
#       r63_p1_accept.sh ~/models/r63_armC/best r63C /Users/mingming/models/stn2 717172 818181
#       r63_p1_accept.sh ~/models/r63_armC/best r63Cpipe ... 424242 31337 --same-seed
#
# ★ 种子纪律（2026-11-30 23:57 修订，重要）：
#   训练内 metric 调的是 texas::evalMatch(actor, metricBase, metricH2hHands, 424242)
#   和 texas::evalVsSolid(actor, metricAnchorHands, 31337)（src/main.cpp:1378-1380）。
#   ⇒ **424242 / 31337 是训练内 metric 的种子**，用它们跑验收 = 同一手牌、同一读数，
#     根本不是独立验证（实测：C 的 best 训练内 244.6037，验收 244.604，逐位相同）。
#   所以默认改用 **训练内从未用过的种子**（H2H 717171 / 锚点 818181），
#   验收才是「另一个样本上的同一量」的独立复现 —— 这是 R58/R59 之后唯一的内部有效筛子
#   必须满足的条件。`--same-seed` 保留给「管线一致性自检」（应逐位复现训练内读数）。
#
# 与 tools/fastloop.sh / ~/models/r59_h2h.sh 的差异（两处会让 R63 验收失效）：
#   1. 旧脚本 cd 到当时已不存在的 /Users/mingming/project/PerfectTexasCPP（那次改名后路径失效；12-05 已改回此名）；
#   2. 旧脚本不传 --ah-net，R63 各臂是 AlphaHoldem ConvNet 表征，不传会加载失败/空跑。
#   H2H 的 B 侧是旧 LSTM stn2，按 main.cpp:1639 的守卫**不能**传 --b-ah-net（--ah-net 不得外溢）。
set -u

CKPT=${1:?用法: r63_p1_accept.sh <CKPT_DIR> <TAG> [BASE] [H2H_SEED] [ANCHOR_SEED] [--same-seed]}
TAG=${2:?用法: r63_p1_accept.sh <CKPT_DIR> <TAG> [BASE] [H2H_SEED] [ANCHOR_SEED] [--same-seed]}
BASE=${3:-$HOME/models/stn2}
H2H_SEED=${4:-717171}
ANCHOR_SEED=${5:-818181}

ROOT=/Users/mingming/project/PerfectTexasCPP
BIN="$ROOT/build/perfecttexas"
LOG="$HOME/models/${TAG}_accept.log"
TMP="$HOME/models/${TAG}_h2h16k.csv"
MODE="独立种子"

for a in "$@"; do
  case "$a" in
    --same-seed)
      H2H_SEED=424242; ANCHOR_SEED=31337; MODE="同种子(管线自检, 非独立验证)"
      ;;
  esac
done

[ -d "$CKPT" ] || { echo "检查点不存在: $CKPT" >&2; exit 1; }
[ -d "$BASE" ] || { echo "对照检查点不存在: $BASE" >&2; exit 1; }
[ -x "$BIN" ]  || { echo "二进制不存在: $BIN" >&2; exit 1; }

{
  echo "=== ${TAG} accept start $(date) | ckpt=$CKPT base=$BASE | 模式=$MODE h2h_seed=$H2H_SEED anchor_seed=$ANCHOR_SEED ==="
  echo "[1/4] 16k H2H vs stn2（--hands 8000 ×2 座位，seed $H2H_SEED）"
  "$BIN" match --a "$CKPT" --b "$BASE" --hands 8000 --seed "$H2H_SEED" --ah-net --log "$TMP" | head -2
  awk -F, 'NR>1 {n++; s+=$3; if ($2>=4000) {bn++; bs+=$3}}
    END {if (n>0) printf "  >4000 池：%d 手 %+0.1f 筹码/手；其余 %d 手 %+0.1f 筹码/手\n",
    bn, (bn?bs/bn:0), n-bn, ((n-bn)?(s-bs)/(n-bn):0)}' "$TMP"

  echo "[2/4] 锚点 solid（4000 手，seed $ANCHOR_SEED）"
  "$BIN" eval --resume "$CKPT" --vs solid  --hands 4000 --seed "$ANCHOR_SEED" --ah-net | head -1
  echo "[3/4] 锚点 rule（2000 手，seed $ANCHOR_SEED）"
  "$BIN" eval --resume "$CKPT" --vs rule   --hands 2000 --seed "$ANCHOR_SEED" --ah-net | head -1
  echo "[4/4] 锚点 random（2000 手，seed $ANCHOR_SEED）"
  "$BIN" eval --resume "$CKPT" --vs random --hands 2000 --seed "$ANCHOR_SEED" --ah-net | head -1
  echo "=== ${TAG} accept done $(date) ==="
} 2>&1 | tee -a "$LOG"
