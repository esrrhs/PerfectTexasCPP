# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** is an end-to-end self-play reinforcement learning engine for **Heads-Up No-Limit Hold'em (200BB)** implemented natively in **pure C++20 + LibTorch** — zero Python in the training or inference loop. It implements **AlphaHoldem (AAAI-22)** (*High-Performance Artificial Intelligence for Heads-Up No-Limit Poker via End-to-End Reinforcement Learning*): end-to-end tensor state representation, an 8.6M-parameter pseudo-siamese network, Trinal-Clip PPO, and K-Best Self-Play, with full GPU acceleration (Apple MPS / CUDA), automatic checkpoint resumption, periodic anchor evaluation, and live training-curve plotting.

---

## Current Status (2026-12-20 16:57)

Training is running at `~/models/r72_paper_strict` in paper-strict mode (`--ah-net`): **u1,795 / 50,000 (3.6%)**, about **115 million hands**. Each update plays 64,000 hands and currently collects about **5.06 samples/hand** (~324k samples/update).

| Item | Status |
|---|---|
| Recipe | `--shared-actor`, `mb=8192`, `epochs=2`, `lr 3e-4→1e-4`, `entropy 0.01→0.002` (annealed over 10,000 updates), 100% historical opponents, `recent=8` / `archive=32`, K-Best=8 |
| League | `--league-auto --league-vs-main-only`, Elo saturation ±10 BB/hand, 400 hands per pair; current Elo **1723** |
| Internal anchors (u1,790, 512 hands) | rule **−1,280** / random **+1,299** / solid **−684** chips/hand |
| External watch | Complete 100-hand segments total **1,700 hands, −0.733 ± 0.727 BB/hand** (all-in EV adjusted). Pots >40BB: **87 hands at −37.8 BB/hand**. At u1,701, SB preflop opens are **99.3% limp / 0.7% raise** |
| Reported baseline | `stn2` + `--preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0`, **28,993 hands, −0.3983 ± 0.0862 BB/hand**. The current training weights have not replaced this baseline |
| Throughput | Last 100 updates: about **248 hands/s**, **280 s/update** (rollout 20% / value 5% / PPO update 75%). At this rate the remaining run is about **156 days** |
| Bottleneck | **MPS GPU**. Device Utilization is about **86–94%** during training; the trainer uses about **0.1–0.2 CPU cores** and about **11 GB** footprint |

---

## Architecture & Pipeline

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. ACPC HUNL Engine & Sparse Tensor Encoding (CPU)                           │
│    HUState (POD) ──► Card Tensor [6×4×13] + Action Tensor [24×4×9]           │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. Streaming Batched Self-Play Rollout (MPS/CUDA FP16 or FP32)               │
│    Active game pool (M=4096) refilled on hand end; K-Best Elo snapshot cache │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. Deferred Batched Critic Eval & Returns (MPS/CUDA)                         │
│    Learner-seat samples only; terminal game reward ──► GAE (γ=0.999, λ=0.95) │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. Trinal-Clip PPO Update (MPS/CUDA FP32)                                    │
│    Ltcp (δ1=3 if Â<0) + Ltcv (chip-clipped targets); entropy 0.01 → 0.002     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. K-Best League, Checkpointing & Monitoring                                 │
│    Main-vs-pool Elo (K=8, ±10 BB) ──► weights/Adam/pool/meta.txt             │
│    Periodic eval ──► metric_log.csv ──► tools/plot_train.py (curve.png)      │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1. Game Rules & 9-Slot Action Space

- **Rules**: Heads-up NLHE, 50/100 blinds, 20,000 starting stack (200BB), reset every hand (Doyle's Game), no per-street raise cap (ACPC rules; see [docs/RULES.md](docs/RULES.md)).
- **Action space (`nb = 9`)**:

| Slot | Action | Rule |
|---|---|---|
| `0` | Fold | Legal when `need > 0` |
| `1` | Check | Legal when `need == 0` |
| `2` | Call | Legal when `need > 0` |
| `3–7` | Five fixed pot-fraction raises | `raiseTo = callTo + round(f × (pot + need))`, `f ∈ {0.5, 0.75, 1.0, 1.5, 2.0}` |
| `8` | All-in | `maxRaiseTo` |

Raise slots `3–7` are strictly fixed to their respective fractions (skipped lower fractions never shift higher slots) and map 1-to-1 to columns `0–8` of the action tensor (`kActOptions == kNumActions == 9`).

### 2. State Representation & 8.6M Pseudo-Siamese Network

- **Card tensor (`6 × 4 × 13`)**: hole cards, flop, turn, river, all public cards, all hole + public cards.
- **Action tensor (`24 × 4 × 9`)**: 4 streets × last 6 actions per street; 4 rows per channel = `[SB action, BB action, sum, legal action mask]`, including the full historical legal mask at each past decision point.
- **Strictly end-to-end (`--ah-net`)**: zero handcrafted features (`node`, `actFeat`, `rangeEq`, and `extra` are all excluded).

| Component | Structure | Parameters |
|---|---|---:|
| Card ConvNet | `Conv2d`: `6 → 96 → 192 → 384` (k=3, stride 1/2/2) | 835,296 |
| Action ConvNet | `Conv2d`: `24 → 96 → 192 → 384` (k=3, stride 1/2/2) | 850,848 |
| FC Fusion & Policy Head | `2688 → 1019 → 1019 → 1019 → 2038 → 9` | 6,915,962 |
| **Actor Total** | Direct 9-logit masked policy | **8,602,106** |
| **Shared Critic** | Isolated ConvNets + `2688 → 1019×4 → 1` | **7,545,395** |

### 3. Trinal-Clip PPO & K-Best Self-Play

- **Reward**: terminal game payoff only (`oracle = 0`), converted to γ-returns with GAE (`γ = 0.999`, `λ = 0.95`).
- **Policy loss (`L_tcp`)**: standard PPO `min(r·Â, clip(r, 1−ε, 1+ε)·Â)` for `Â ≥ 0`; for `Â < 0`, upper ratio bound is relaxed to `δ1 = 3` (`max(surr, clip(r, 1−ε, δ1)·Â)`), matching Eq. (3) of AlphaHoldem.
- **Value loss (`L_tcv`)**: return targets clipped to `[−contribMe, +contribOpp]` (committed chips of each player at decision time).
- **Single-agent K-Best Self-Play**: only the learner seat's transitions enter PPO; opponents are drawn from the top **K = 8** historical snapshots by Elo. The current league matches the main policy against the full pool, with Elo saturation at ±10 BB/hand.
- **Current annealing**: learning rate `3e-4 → 1e-4` and entropy `0.01 → 0.002`, linear over the first 10,000 updates.

### 4. GPU Acceleration & Measured Throughput

Current training on **Apple M1 Pro (10-core CPU, 32 GiB unified memory, 16-core GPU)** runs the 8.6M network at `64,000` hands/update, with a live K=8 historical pool, `mb=8192`, `epochs=2`, and MPS FP16 rollout:

| Metric | Status |
|---|---|
| Throughput | Last 100 updates: about **248 hands/s**, about **1,241 samples/s** |
| Time per update | About **280 s** (rollout ~55 s / value ~15 s / PPO update ~210 s) |
| CPU | Trainer uses about **0.1–0.2 cores** |
| GPU | Device Utilization about **86–94%** |
| Memory | Footprint about **11 GB** |

The speed limit is the GPU PPO update, not CPU.

### 5. Checkpointing, Resumption, Evaluation & Plotting

- **Resumption (`--resume DIR`)**: saves `actor0/1.pt`, `critic0/1.pt`, `actor_opt.pt`, `critic_opt.pt`, `meta.txt` (`action_space=9`, `update`, `elo`), and `<out>/pool/` (all snapshots + `pool.csv`). Resuming automatically restores update count, Elo, optimizer state, and the K-Best opponent pool.
- **Periodic evaluation (`--eval-every N`)**: evaluates against internal anchors (`rule`, `random`, `solid`, `self`), runs main-vs-pool league Elo, and appends rows to `<out>/metric_log.csv`.
- **Live plotting**: `tools/plot_train.py` reads `<out>/metric_log.csv`, the training log, and `ext_metric_log.csv` to render a 2×3 dashboard (internal anchors, solid, external Slumbot, PPO loss, entropy/KL, and `hands/s` throughput with ETA).

---

## Build & Test

Requirements: C++20 compiler, CMake ≥ 3.16, LibTorch 2.5.1, libcurl.

```bash
# Install LibTorch (macOS arm64 example; use the matching official package on Linux/CUDA)
curl -L -o /tmp/libtorch.zip \
  https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q /tmp/libtorch.zip -d ~

cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build -j5
ctest --test-dir build --output-on-failure
```

Unit tests (`build/perfecttexas_tests`, 50,055 assertions) verify ACPC rules, fixed 9-slot raise generation, action-tensor/slot alignment, historical legal masks, end-to-end 8.6M network forward/backward, Trinal-Clip PPO, streaming rollout, deferred critic evaluation, and checkpoint validation.

---

## Usage

### Train (AlphaHoldem Paper-Strict Mode + GPU Acceleration)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./build/perfecttexas train \
  --ah-net --shared-actor --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --lr 3e-4 --lr-final 1e-4 --clip 0.2 --trinal-clip 3 --value-clip \
  --entropy 0.01 --entropy-final 0.002 --anneal-updates 10000 \
  --gamma 0.999 --gae-lambda 0.95 \
  --device mps --mps-rollout --mps-rollout-fp16 \
  --workers 1 --threads 1 --rollout-batch 4096 \
  --games 64000 --minibatch 8192 --epochs 2 --updates 50000 \
  --historical-prob 1.0 --recent 8 --archive 32 \
  --k-best 8 --league-auto --league-vs-main-only \
  --league-elo-scale-bb 10 --league-rr-hands 400 \
  --eval-every 10 --eval-games 512 --save-every 1 --milestone-every 100 \
  --out ~/models/r72_paper_strict
```

- **Resume**: add `--resume ~/models/r72_paper_strict` (update offset, Elo, optimizer state, and K-Best pool are restored automatically).

### Live Training Curve Plotting

```bash
# One-shot plot
python3 tools/plot_train.py ~/models/r72_paper_strict/metric_log.csv \
  --log ~/models/r72_paper_strict_watch/main.log -o ~/models/r72_paper_strict/curve.png

# Watch mode (redraws every 120s)
python3 tools/plot_train.py ~/models/r72_paper_strict/metric_log.csv \
  --log ~/models/r72_paper_strict_watch/main.log -o ~/models/r72_paper_strict/curve.png --watch 120
```

### Evaluation & Diagnostics

```bash
# Internal anchors & head-to-head match
./build/perfecttexas eval --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r72_paper_strict --vs solid --hands 4000 --seed 90001
./build/perfecttexas match --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --a ~/models/r72_paper_strict --b ~/models/stn2 --hands 4000 --seed 90001

# External evaluation against Slumbot (serial session, 150 ms delay)
./build/perfecttexas slumbot --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r72_paper_strict --hands 1500 --temp 0.5 --delay-ms 150 --seed 97001 \
  --log /tmp/ext_s1.csv
python3 tools/ext_report.py /tmp/ext_s1.csv

# Device throughput benchmark
./build/perfecttexas bench-device --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --iters 6 --batch 256 --batch 1024 --batch 2048
```

---

## Key CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--ah-net` | on (default) | AlphaHoldem paper-strict mode (8.6M pseudo-siamese, zero handcrafted features; always enabled, kept as no-op flag) |
| `--mixed-opponents` | off | Experimental deviation: mix latest/history/script opponents; leave disabled for paper alignment |
| `--shared-actor` | off | Share Actor and Critic across both seats |
| `--hidden N` / `--conv-w1/2/3 N` | 256 / 16,32,64 | Network widths (paper scale: `1019` and `96, 192, 384`) |
| `--device auto\|cpu\|cuda\|mps` | auto | Training device |
| `--mps-rollout` / `--mps-rollout-fp16` | off | Run batched rollout inference on GPU (FP32 / FP16) |
| `--rollout-batch N` | 2048 (with `--mps-rollout`) | Streaming active game pool size per worker |
| `--mps-min-batch N` | 64 | Minimum batch size dispatched to GPU (smaller tails run on CPU) |
| `--games N` / `--updates N` | 512 / 200 | Hands per update / total updates |
| `--workers N` / `--threads N` | 1 / 0 | Rollout worker threads / LibTorch CPU threads |
| `--minibatch N` / `--epochs N` | 128 or 1024 / 4 | PPO mini-batch size / epochs per update |
| `--lr F` / `--lr-final F` / `--clip F` | 1e-3 / same as `--lr` / 0.2 | Adam LR and anneal endpoint, PPO clip ε (current run: `3e-4 → 1e-4` / `0.2`) |
| `--entropy F` / `--entropy-final F` / `--anneal-updates N` | 0 / same as `--entropy` / 0 | Entropy and anneal endpoint; paper-strict keeps 0 unless set explicitly. Current run: `0.01 → 0.002` over 10,000 updates |
| `--trinal-clip F` / `--value-clip` | 0 / off | Trinal-Clip δ1 (`3`) and committed-chip value target clipping |
| `--gamma F` / `--gae-lambda F` | 0.999 / 0.95 | Discount factor and GAE λ |
| `--historical-prob F` / `--rule-prob F` / `--k-best K` | 0.30 / 0.15 / 8 | Historical/rule opponent probabilities (strict mode normally forces history to 100%) and Elo top-K |
| `--league-auto` / `--league-vs-main-only` / `--league-rr-hands N` / `--league-elo-scale-bb F` | off / off / 200 / 10 | League Elo updates; current run matches main vs the full pool, 400 hands per pair, saturation ±10 BB/hand |
| `--recent N` / `--archive N` / `--milestone-every N` | 8 / 16 / 0 | Historical recent window, archive capacity, milestone snapshot interval (current run: `8` / `32` / `100`) |
| `--eval-every N` / `--eval-games N` | 10 / 512 | Periodic internal evaluation interval and hands |
| `--save-every N` | 1 | Checkpoint save interval (`0` disables saving for benchmarks) |
| `--out DIR` / `--resume DIR` | `ckpt` / — | Checkpoint output directory / resume directory |

---

## Directory Structure

```
include/texas/     Public headers (hu, features, nn, ppo, rollout, learner, eval, slumbot)
src/hu.cpp         ACPC HUNL rules, fixed 9-slot legal moves, history + legal mask tracking
src/features.cpp   AlphaHoldem 6×4×13 card tensor & 24×4×9 action tensor encoding
src/nn.cpp         8.6M pseudo-siamese Actor (9-output) & Critic, forwardAh, in-memory clone
src/rollout.cpp    Streaming batched rollout, multi-snapshot GPU inference cache (FP32/FP16)
src/learner.cpp    Trinal-Clip PPO, compact ahOnly batches, deferred batched Critic eval
src/eval.cpp       Internal anchor evaluation & duplicate head-to-head matches
src/slumbot.cpp    Slumbot HTTP client, per-hand CSV logger, all-in EV adjustment
src/main.cpp       CLI entry point, training loop, checkpoint/pool persistence
tools/             plot_train.py (live monitor), ext_report.py, ext_compare.py, ext_power.py
tests/             Unit test suite (50,055 assertions)
docs/              Rules and technical references
```

**License**: [MIT](LICENSE) © 2026 esrrhs
