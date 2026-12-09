# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** is an end-to-end self-play reinforcement learning engine for **Heads-Up No-Limit Hold'em (200BB)** implemented natively in **pure C++17 + LibTorch** — zero Python in the training or inference loop. It implements **AlphaHoldem (AAAI-22)** (*High-Performance Artificial Intelligence for Heads-Up No-Limit Poker via End-to-End Reinforcement Learning*): end-to-end tensor state representation, an 8.6M-parameter pseudo-siamese network, Trinal-Clip PPO, and K-Best Self-Play, with full GPU acceleration (Apple MPS / CUDA), automatic checkpoint resumption, periodic anchor evaluation, and live training-curve plotting.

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
│    Ltcp (δ1=3 for Â<0) + Ltcv (value clipped by committed chips); entropy=0  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. K-Best League, Checkpointing & Monitoring                                 │
│    Full-pool round-robin Elo (K=8) ──► weights/Adam/pool/meta.txt            │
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
- **Single-agent K-Best Self-Play**: only the learner seat's transitions enter PPO; opponents are drawn uniformly from the top **K = 8** historical snapshots ranked by full-pool round-robin Elo (`K = 16`, `scale = 400`).

### 4. GPU Acceleration & Measured Throughput

On **Apple M1 Pro (10-core CPU, 32 GiB RAM, 16-core GPU)** under a half-system resource cap (**≤ 5 CPU cores, ≤ 16 GiB RAM**), running the full 8.6M network with `54,000` hands/update:

| Configuration | Throughput (hands/s) | Samples/s | CPU Cores | Peak Memory |
|---|---:|---:|---:|---:|
| Empty pool, `mb=16384`, `epochs=1`, MPS FP16 rollout | **1,464 h/s** | 3,020 samp/s | 0.11 | 8.55 GiB |
| Empty pool, `mb=16384`, `epochs=4`, MPS FP16 rollout | **515 h/s** | 1,074 samp/s | 0.06 | 9.87 GiB |
| Populated K=8 pool + per-update checkpoint (`epochs=1`) | **945 h/s** | 1,938 samp/s | 0.43 | 15.20 GiB |
| Populated K=8 pool + per-update checkpoint (`epochs=4`) | **405 h/s** | 826 samp/s | 0.25 | 16.00 GiB |

### 5. Checkpointing, Resumption, Evaluation & Plotting

- **Resumption (`--resume DIR`)**: saves `actor0/1.pt`, `critic0/1.pt`, `actor_opt.pt`, `critic_opt.pt`, `meta.txt` (`action_space=9`, `update`, `elo`), and `<out>/pool/` (all snapshots + `pool.csv`). Resuming automatically restores update count, Elo, optimizer state, and the K-Best opponent pool.
- **Periodic evaluation (`--eval-every N`)**: evaluates against internal anchors (`rule`, `random`, `solid`, `self`), runs full-pool round-robin Elo, and appends rows to `<out>/metric_log.csv`.
- **Live plotting**: `tools/plot_train.py` reads `<out>/metric_log.csv` and the training log to render a 4-panel dashboard (internal anchors, PPO loss, entropy/KL, and `hands/s` throughput with ETA).

---

## Build & Test

Requirements: C++17 compiler, CMake ≥ 3.16, LibTorch 2.5.1, libcurl.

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

### Train (AlphaHoldem Core + Mixed Opponent League + GPU Acceleration)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./build/perfecttexas train \
  --ah-net --shared-actor --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --lr 3e-4 --clip 0.2 --trinal-clip 3 --value-clip --entropy 0.01 \
  --gamma 0.999 --gae-lambda 0.95 \
  --device mps --mps-rollout --mps-rollout-fp16 \
  --workers 1 --threads 1 --rollout-batch 4096 \
  --games 54000 --minibatch 16384 --epochs 1 --updates 50000 \
  --mixed-opponents --historical-prob 0.20 --rule-prob 0.10 \
  --random-prob 0.05 --solid-prob 0.15 --k-best 8 --league-auto \
  --eval-every 10 --eval-games 512 --league-rr-hands 50 --save-every 1 \
  --out ~/models/r70_paper
```

- **Resume**: add `--resume ~/models/r70_paper` (update offset, Elo, optimizer state, and K-Best pool are restored automatically).
- **4-epoch mode**: change `--minibatch 8192 --epochs 4` (keeps peak memory well under 16 GiB with a full K=8 pool).

### Live Training Curve Plotting

```bash
# One-shot plot
python3 tools/plot_train.py ~/models/r70_paper/metric_log.csv \
  --log ~/models/r70_paper_train.log -o ~/models/r70_paper/curve.png

# Watch mode (redraws every 120s)
python3 tools/plot_train.py ~/models/r70_paper/metric_log.csv \
  --log ~/models/r70_paper_train.log -o ~/models/r70_paper/curve.png --watch 120
```

### Evaluation & Diagnostics

```bash
# Internal anchors & head-to-head match
./build/perfecttexas eval --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r70_paper --vs solid --hands 4000 --seed 90001
./build/perfecttexas match --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --a ~/models/r70_paper --b ~/models/other --hands 4000 --seed 90001

# External evaluation against Slumbot (serial session, 150 ms delay)
./build/perfecttexas slumbot --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r70_paper --hands 1500 --temp 0.5 --delay-ms 150 --seed 97001 \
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
| `--mixed-opponents` | off | Mix latest self, historical, Rule, Random, and Solid opponents while preserving terminal reward and one-learner-seat PPO |
| `--shared-actor` | off | Share Actor and Critic across both seats |
| `--hidden N` / `--conv-w1/2/3 N` | 256 / 16,32,64 | Network widths (paper scale: `1019` and `96, 192, 384`) |
| `--device auto\|cpu\|cuda\|mps` | auto | Training device |
| `--mps-rollout` / `--mps-rollout-fp16` | off | Run batched rollout inference on GPU (FP32 / FP16) |
| `--rollout-batch N` | 2048 (with `--mps-rollout`) | Streaming active game pool size per worker |
| `--mps-min-batch N` | 64 | Minimum batch size dispatched to GPU (smaller tails run on CPU) |
| `--games N` / `--updates N` | 512 / 200 | Hands per update / total updates |
| `--workers N` / `--threads N` | 1 / 0 | Rollout worker threads / LibTorch CPU threads |
| `--minibatch N` / `--epochs N` | 128 or 1024 / 4 | PPO mini-batch size / epochs per update |
| `--lr F` / `--clip F` / `--entropy F` | 1e-3 / 0.2 / 0.01 | Adam LR, PPO clip ε, entropy coef (paper: `3e-4`, `0.2`, `0`) |
| `--trinal-clip F` / `--value-clip` | 0 / off | Trinal-Clip δ1 (`3`) and committed-chip value target clipping |
| `--gamma F` / `--gae-lambda F` | 0.999 / 0.95 | Discount factor and GAE λ |
| `--historical-prob F` / `--rule-prob F` / `--k-best K` | 0.30 / 0.15 / 8 | Historical/rule opponent probabilities (strict mode normally forces history to 100%) and Elo top-K |
| `--league-auto` / `--league-rr-hands N` | off / 200 | Full-pool round-robin Elo updates and hands per pair |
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
