# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** is an end-to-end self-play reinforcement learning engine for
**Heads-Up No-Limit Hold'em (200BB)**. Rules, features, networks, rollout collection,
PPO updates and external evaluation are implemented natively in **pure C++17 + LibTorch** —
zero Python in the core loop. The algorithm reproduces **AlphaHoldem (AAAI-22)**:
Trinal-Clip PPO, pseudo-siamese networks and K-Best Self-Play, with the public
**Slumbot** API as the external benchmark.

---

### Lineage & Academic Heritage

- **[AlphaHoldem](https://ojs.aaai.org/index.php/AAAI/article/view/20382)** (AAAI-22,
  *Mastering Complex Card Game with a Human-like Approach*): the direct blueprint of this project.
  Trinal-Clip PPO (`Ltcp` + `Ltcv`, δ1=3), two parameter-isolated ConvNets fused by FC layers,
  K-Best Self-Play with Elo, and collecting samples from the main agent's seat only — all come
  from this paper. The **paper-strict mode** triggered by `--ah-net` enforces these constraints
  in code and cannot be overridden from the command line.
- **ACPC rule set**: 50/100 blinds, 20,000 chips (200BB), no per-street raise cap, arbitrary
  integer bet sizes, consistent with the Annual Computer Poker Competition.
  See [docs/RULES.md](docs/RULES.md).
- **Slumbot**: a mature public benchmark with exactly the same rules, used as the sole
  external evaluation channel.

---

## Architecture & Training Pipeline

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. Game Engine & Features                                                      │
│    HUState (POD, copyable / replayable) ──► card & history tensors ──► actions  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. Multi-threaded Self-Play Rollout (CPU)                                     │
│    learner seat + opponent seat; opponent drawn from the K-Best Elo league    │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. Terminal Settlement & Returns                                              │
│    game reward: terminal net chips ──► γ-return (γ=0.999, λ=0.95)              │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. Trinal-Clip PPO                                                            │
│    Ltcp + Ltcv; δ1 relaxes the upper ratio bound for negative advantages;     │
│    value targets clipped by both players' committed chips                     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. League & Checkpointing                                                     │
│    Elo-tagged snapshots, full-pool round-robin; atomic weights + Adam + meta  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 6. Evaluation                                                                 │
│    internal anchors (solid/rule/mix…); external Slumbot per-hand CSV           │
│    ──► all-in EV adjustment                                                   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1. Game Engine

- Heads-up NLHE, blinds 50/100, 20,000 starting chips (200BB), reset every hand (Doyle's Game).
- Fixed seats: 0 = small blind (button; acts first preflop, last postflop), 1 = big blind.
- No raise cap on any street; legal bet sizes are arbitrary integers, only bounded by the
  minimum raise and all-in.
- The state is a plain POD (`HUState`): a whole hand can be copied, replayed and audited
  decision by decision.

### 2. Action Space (9 slots)

| Slot | Meaning |
|---|---|
| 0 | Fold |
| 1 | Check (legal only when need == 0) |
| 2 | Call (need > 0) |
| 3–7 | Five bet-size tiers |
| 8 | All-in |

Raise amounts come from **five fixed formulas**, not from interval bands:

```
raiseTo = callTo + round(f × (pot + need))      f ∈ {0.5, 0.75, 1, 1.5, 2}
callTo  = contrib[p] + need
```

Tiers below `minRaiseTo` are skipped; amounts at or above `maxRaiseTo` are handed to the all-in
slot. Action-tensor columns and slot indices share the same source: `actOptionOf` maps back via
`ratio = (delta − needBefore) / (potBefore + needBefore)`, with
`kActOptions == kNumActions == 9` enforced by `static_assert`. History entries carry
`needBefore` so encoding and action generation always use the same denominator.

### 3. Network (8.6M pseudo-siamese)

| Part | Parameters | Description |
|---|---|---|
| ConvNet ×2 | 1,686,144 | Two parallel conv stacks (w1=96 / w2=192 / w3=384) with isolated parameters, consuming card and action-history tensors |
| FC fusion | 6,915,954 | Concatenated Conv outputs → 1019 hidden → policy head |
| **Actor** | **8,602,098** | In strict mode every parameter participates in forward and gradient; no auxiliary heads, no residual branches |
| Critic | 7,655,447 | Consumes an extra 108-dim perfect-information vector during training; unused at deployment |

In strict mode the actor **does not concatenate the 388-dim handcrafted `node` features** — it reads
only the two ConvNet outputs plus action features. The ten auxiliary Linear layers
(aux / opp / rng) are not registered and never participate in forward. The legacy LSTM path
(`!ahNet`) is retained for historical checkpoints and ablations.

### 4. Self-Play Rollout & League

Each hand randomly assigns the learner seat; the other seat is drawn from the opponent pool.
Historical snapshots carry Elo ratings updated by full-pool round-robin (K=16, scale=400),
and the **top K=8** are sampled uniformly each hand. Paper-strict mode forces
`historicalProb=1.0`, so the training pool contains only the current policy and historical
snapshots (scripted/rule/random bots exist solely as evaluation anchors). Only transitions from
the learner seat enter the experience buffer; opponent-seat samples are discarded to avoid
off-policy contamination.

### 5. Trinal-Clip PPO

- **Reward**: only terminal net chips converted to a γ-return — no oracle, no shaping
  (paper line 75: *"the only force to drive the model to learn is the game reward"*;
  strict mode sets `oracle=0`).
- **Loss**: only `Ltcp + Ltcv`. δ1=3 relaxes the upper ratio bound from 1+ε to δ1 for
  negative-advantage samples; value targets are clipped by both players' committed chips,
  `clamp(R, −cme, +copp)`.
- **Hyperparameters**: Adam 3e-4, clip 0.2, entropy 0, minibatch 512, epochs 4,
  γ=0.999, λ=0.95.

### 6. Checkpointing & Resumption

`meta.txt` records the `action_space` version; loading validates it and explicitly rejects
legacy 19-slot checkpoints (the error contains "action space incompatible"). Weights, Adam
first/second moments, update counters and league snapshots are persisted atomically.
`--resume DIR` requires the same network arguments as the original run.

### 7. Evaluation

- **Internal anchors**: `rule / random / pro / search / solid / mix`, used only to detect
  mechanical collapse.
- **External**: the public Slumbot API. Per-hand CSVs are processed by `tools/ext_report.py`
  for **all-in EV adjustment**, yielding mean ± SE; two-sided comparisons use
  `tools/ext_compare.py` and sample-size planning uses `tools/ext_power.py`.
- **Throughput**: 3.1 s/hand on a single serial session (`--delay-ms 150`);
  1,500 hands ≈ 78 min.

---

## Build & Test

Requirements: a C++17 compiler, CMake ≥3.16, LibTorch 2.5.1 (CPU build is sufficient), CURL.

```bash
# LibTorch (macOS arm64 shown; use the matching official package for other platforms)
curl -L -o /tmp/libtorch.zip \
  https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q /tmp/libtorch.zip -d ~

cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The test suite covers rule legality, the 9-slot action space and the five raise formulas,
action-tensor/slot alignment, network forward & backward passes, GAE / Trinal-Clip numerics,
`paperStrict` single-seat sampling, checkpoint serialization and legacy action-space rejection.
CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs a full build plus the same
test suite on both Ubuntu and macOS.

---

## Training Guide

```bash
# Paper-strict mode (--ah-net enables paperStrict: game reward only,
# Ltcp+Ltcv only, one learner seat per hand)
./build/perfecttexas train --ah-net --shared-actor --hidden 1019 \
  --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --games 54000 --updates 50000 --workers 6 \
  --lr 3e-4 --clip 0.2 --trinal-clip 3 --value-clip --entropy 0 --minibatch 512 \
  --k-best 8 --historical-prob 1.0 --league-auto --out ckpt

# Resume: keep the network arguments identical to the original run
./build/perfecttexas train ... --resume ckpt

# Fast smoke test (legacy LSTM path)
./build/perfecttexas train --games 50 --updates 1 --workers 2 --out ckpt_smoke
```

Every update prints loss / entropy / KL / return. `policy-stats` reports the self-play action
distribution (preflop open, BB response, flop betting frequency) to detect policy collapse
into a single action.

### External Evaluation

```bash
# One serial session only — concurrency throttles the API to ~12 s/hand
./build/perfecttexas slumbot --resume ~/models/stn2 \
  --hands 1500 --temp 0.5 --delay-ms 150 --seed 96001 --log /tmp/ext_s1.csv \
  --preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0

# Merge segments → all-in EV adjusted mean ± SE
python3 tools/ext_report.py /tmp/ext_s1.csv /tmp/ext_s2.csv ...

# Per-decision review: posterior equity, all-in audit, sunk-cost audit, showdown breakdown
./build/perfecttexas slumbot-analyze --csv /tmp/ext_s1.csv
./build/perfecttexas allin-audit --csv /tmp/ext_s1.csv
./build/perfecttexas commit-audit --csv /tmp/ext_s1.csv
```

### Internal Diagnostics

```bash
./build/perfecttexas eval  --resume ~/models/stn2 --vs solid --hands 4000 --seed 90001 --temp 0.5
./build/perfecttexas match --a ~/models/stn2 --b ~/models/stn3 --hands 4000 --seed 90001
./build/perfecttexas bench-device --iters 12 --batch 512 --batch 1024 --batch 2048
```

`--device` affects **PPO updates only**: rollout and evaluation always run on CPU. Small batches
are often slower on MPS than on CPU — measure with `bench-device` before switching devices.

---

## Pretrained Weights (Legacy Archive)

One historical checkpoint is committed directly to the repository under `checkpoints/` —
weights are tracked by git itself (no LFS, no Release), matching the `checkpoints/` layout
used by the sibling projects.

| Path | Contents |
|---|---|
| `checkpoints/stn2/` | `actor0.pt`, `actor1.pt`, `actor_opt.pt`, `critic0.pt`, `critic1.pt`, `critic_opt.pt`, `README.md` (SHA-256 sums, legacy CLI invocation, compatibility notes) |

**Compatibility:** this is a legacy LSTM checkpoint with auxiliary heads and the old action
space. It has no `meta.txt`, its tensor shapes differ from the current 9-slot `--ah-net`
network, and `checkActionSpaceMeta()` refuses to load it. Do not add a `meta.txt` to force
loading — the shapes still will not match. Use the corresponding pre-R70 source revision to run
these weights; they are archived for reproducibility only, not for the current training or
evaluation binary.

---

## Command Line Arguments Reference

| Parameter | Default | Description |
|---|---|---|
| `--updates N` | 200 | Number of training updates |
| `--games N` | 512 | Hands sampled per update |
| `--workers N` | 1 | Rollout threads |
| `--out DIR` | `ckpt` | Directory for weights, optimizer state and logs |
| `--resume DIR` | — | Resume from a checkpoint |
| `--seed N` | 20240518 | Global PRNG seed |
| `--device auto\|cpu\|cuda\|mps` | auto | Affects PPO updates only |
| `--hidden N` | 256 | FC hidden width (1019 in strict mode) |
| `--conv-w1/2/3 N` | 16 / 32 / 64 | Conv widths (96 / 192 / 384 in strict mode) |
| `--ah-net` | off | Enable paper-strict mode (pseudo-siamese + enforced constraints) |
| `--shared-actor` | off | Share one actor across both seats |
| `--lr F` | 1e-3 | Adam learning rate (paper: 3e-4) |
| `--clip F` | 0.2 | PPO ratio clipping ε |
| `--trinal-clip F` | 0 (off) | Trinal-Clip δ1; >0 enables, paper uses 3 |
| `--value-clip` | off | Clip value targets by committed chips |
| `--entropy F` | 0.01 | Entropy coefficient (paper: 0) |
| `--minibatch N` | CPU 128 / device 1024 | PPO mini-batch (paper config: 512) |
| `--epochs N` | 4 | PPO epochs per update |
| `--gamma F` | 0.999 | Discount factor |
| `--historical-prob F` | 0.30 | Probability of a historical-snapshot opponent |
| `--k-best K` | 8 | Sample uniformly from Elo top-K |
| `--league-auto` | off | Full-pool round-robin Elo updates (K=16, scale=400) |
| `--eval-every N` | 10 | Run internal evaluation every N updates |
| `--hands N` / `--delay-ms N` | 2000–4000 / 0 | Evaluation hands and per-hand delay (150 ms recommended externally) |

---

## Directory Structure

```
src/hu.cpp             Rules, 9-slot legal moves, five raise formulas, history encoding
src/features.cpp       Card/action tensors; action columns aligned with slot indices
src/nn.cpp             Pseudo-siamese Actor / omniscient Critic, strict-mode forward path
src/rollout.cpp        Self-play sampling, K-Best/Elo opponent selection, sample ownership
src/learner.cpp        Trinal-Clip PPO, value clipping, auxiliary-loss guards
src/eval.cpp           Internal anchor matches and statistics
src/slumbot.cpp        Slumbot protocol client, per-hand logs, all-in EV adjustment
src/main.cpp           CLI, strict-mode enforcement, checkpoint probe, logging
src/rivercfr.cpp       River subgame solver (deployment operator, off by default)
src/turncfr.cpp        Turn subgame solver (deployment operator, off by default)
src/blueprint*.cpp     Offline CFR blueprint training / distillation / evaluation (off by default)
include/texas/         Public headers (hu / features / nn / ppo / rollout …)
tools/                 External eval: ext_report.py / ext_compare.py / ext_power.py; chain scripts
tests/                 Unit tests (rules, actions, networks, PPO, strict mode, checkpoints)
docs/                  Rules, ledger, paper-alignment table and execution plan
```

Documentation: [RULES.md](docs/RULES.md), [GOAL.md](docs/GOAL.md),
[ITERATION_LEDGER.md](docs/ITERATION_LEDGER.md),
[R70_PAPER_ALIGN_CHANGES.md](docs/R70_PAPER_ALIGN_CHANGES.md),
[R70_EXECUTION_PLAN.md](docs/R70_EXECUTION_PLAN.md).

---

**License**: [MIT](LICENSE) © 2026 esrrhs
