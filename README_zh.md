# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** 是单挑无限注德州扑克（Heads-Up No-Limit Hold'em，200BB）的端到端自对局强化学习引擎：规则、张量编码、神经网络、流式自对局采样、PPO 更新与外部评测全部采用**纯 C++17 + LibTorch** 实现，核心训练与推理循环零 Python 依赖。项目完整复现 **AlphaHoldem（AAAI-22）**（*High-Performance Artificial Intelligence for Heads-Up No-Limit Poker via End-to-End Reinforcement Learning*）：无手工特征的多维张量表征、8.6M 伪孪生网络、Trinal-Clip PPO 与 K-Best Self-Play，并支持全链路 GPU 加速（Apple MPS / CUDA）、断点续跑、定期锚点评估与实时训练曲线绘图。

---

## 系统架构与训练流水线

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. ACPC 规则引擎与稀疏张量编码（CPU）                                        │
│    HUState（POD）──► 牌面张量 [6×4×13] + 动作历史张量 [24×4×9]               │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. 流式大 Batch 自对局采样（MPS/CUDA FP16 或 FP32）                          │
│    常驻活跃牌局池（M=4096）打完即补；多快照 K-Best Elo 设备侧推理缓存        │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. 延迟批量价值评估与回报计算（MPS/CUDA）                                    │
│    仅保留主智能体座位样本；纯终局游戏奖励 ──► GAE（γ=0.999, λ=0.95）         │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. Trinal-Clip PPO 更新（MPS/CUDA FP32）                                     │
│    Ltcp（负优势 δ1=3）+ Ltcv（按双方已投入筹码截断价值目标）；熵系数 0       │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. K-Best 联赛、检查点与监控                                                 │
│    全池循环赛 Elo（K=8）──► 权重 / Adam 状态 / 历史池 / meta.txt             │
│    定期评估 ──► metric_log.csv ──► tools/plot_train.py（curve.png）          │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1. 规则引擎与 9 槽动作空间

- **规则**：单挑 NLHE，盲注 50/100，起始筹码 20,000（200BB），每手重置（Doyle's Game），每街无加注次数上限（对齐 ACPC，详见 [docs/RULES.md](docs/RULES.md)）。
- **动作空间（`nb = 9`）**：

| 槽位 | 动作 | 合法条件 |
|---|---|---|
| `0` | 弃牌（Fold） | `need > 0` |
| `1` | 过牌（Check） | `need == 0` |
| `2` | 跟注（Call） | `need > 0` |
| `3–7` | 5 档固定底池比例加注 | `raiseTo = callTo + round(f × (pot + need))`，`f ∈ {0.5, 0.75, 1.0, 1.5, 2.0}` |
| `8` | 全下（All-in） | `maxRaiseTo` |

加注槽 `3–7` 与 5 个比例档严格一一固定绑定（低档低于 `minRaiseTo` 被跳过时绝不左移高档），与动作张量 9 列严格同源（`kActOptions == kNumActions == 9`）。

### 2. 状态表征与 8.6M 伪孪生网络

- **牌面张量（`6 × 4 × 13`）**：手牌、翻牌、转牌、河牌、全部公牌、手牌+公牌。
- **动作张量（`24 × 4 × 9`）**：4 条街 × 每街最近 6 步；每通道 4 行为 `[小盲动作, 大盲动作, 两家之和, 合法动作掩码]`，历史通道保留当时节点的完整合法掩码（对齐论文 Figure 3）。
- **纯端到端（`--ah-net`）**：不输入任何手工特征（`node`、`actFeat`、`rangeEq`、`extra` 全部移除）。

| 模块 | 结构 | 参数量 |
|---|---|---:|
| Card ConvNet | `Conv2d`：`6 → 96 → 192 → 384`（k=3，步长 1/2/2） | 835,296 |
| Action ConvNet | `Conv2d`：`24 → 96 → 192 → 384`（k=3，步长 1/2/2） | 850,848 |
| 全连接融合与策略头 | `2688 → 1019 → 1019 → 1019 → 2038 → 9` | 6,915,962 |
| **Actor 合计** | 直接 9 输出掩码策略头（全活无注水） | **8,602,106** |
| **共享 Critic** | 独立双 ConvNet + `2688 → 1019×4 → 1` | **7,545,395** |

### 3. Trinal-Clip PPO 与 K-Best Self-Play

- **奖励**：仅使用终局净筹码游戏奖励（`oracle = 0`），经 GAE（`γ = 0.999`、`λ = 0.95`）计算优势与回报。
- **策略损失（`L_tcp`）**：正优势走标准 PPO `min(r·Â, clip(r, 1−ε, 1+ε)·Â)`；负优势按论文式 (3) 将比值上界放宽至 `δ1 = 3`（`max(surr, clip(r, 1−ε, δ1)·Â)`）。
- **价值损失（`L_tcv`）**：按决策时双方已投入筹码截断目标回报 `clamp(R, −contribMe, +contribOpp)`。
- **单智能体 K-Best Self-Play**：每局只收集学习者座位的样本；对手从全池两两循环赛 Elo（`K = 16`、`scale = 400`）排名前 **K = 8** 的历史快照中均匀抽取。

### 4. GPU 加速与实测吞吐

在 **Apple M1 Pro（10 核 CPU、32 GiB 统一内存、16 核 GPU）** 的半系统资源约束（**≤ 5 核 CPU、≤ 16 GiB 内存**）下，8.6M 论文全规模网络（`54,000` 手/轮）实测：

| 运行配置 | 吞吐（手/秒） | 样本/秒 | CPU 占用 | 峰值内存 |
|---|---:|---:|---:|---:|
| 空池，`mb=16384`，`epochs=1`，MPS FP16 采样 | **1,464 h/s** | 3,020 samp/s | 0.11 核 | 8.55 GiB |
| 空池，`mb=16384`，`epochs=4`，MPS FP16 采样 | **515 h/s** | 1,074 samp/s | 0.06 核 | 9.87 GiB |
| 真实 K=8 历史池 + 每轮落盘（`epochs=1`） | **945 h/s** | 1,938 samp/s | 0.43 核 | 15.20 GiB |
| 真实 K=8 历史池 + 每轮落盘（`epochs=4`） | **405 h/s** | 826 samp/s | 0.25 核 | 16.00 GiB |

### 5. 断点续跑、定期评估与实时绘图

- **断点续跑（`--resume DIR`）**：每轮落盘 `actor0/1.pt`、`critic0/1.pt`、`actor_opt.pt`、`critic_opt.pt`、`meta.txt`（含 `action_space=9`、`update`、`elo`）以及 `<out>/pool/`（所有快照权重与 `pool.csv`）。续跑自动接续轮次计数、Elo、优化器动量与 K-Best 历史池。
- **定期评估（`--eval-every N`）**：按间隔运行内部锚点对局（`rule`、`random`、`solid`、`self`）与全池循环赛 Elo，并自动追加 `<out>/metric_log.csv`。
- **实时绘图**：`tools/plot_train.py` 读取 `metric_log.csv` 与训练日志，输出 4 联监控图（内部锚点、PPO 损失、策略熵/KL、`hands/s` 吞吐与 ETA）。

---

## 构建与测试

依赖：C++17 编译器、CMake ≥ 3.16、LibTorch 2.5.1、libcurl。

```bash
# 下载 LibTorch（以 macOS arm64 为例；Linux/CUDA 请替换为对应官方包）
curl -L -o /tmp/libtorch.zip \
  https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q /tmp/libtorch.zip -d ~

cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build -j5
ctest --test-dir build --output-on-failure
```

全量单测（`build/perfecttexas_tests`，50,055 条断言）覆盖 ACPC 规则、固定 9 槽加注、张量/槽同源、历史合法掩码、8.6M 网络前后向、Trinal-Clip PPO、流式采样、延迟价值评估与检查点校验。

---

## 使用指南

### 启动训练（AlphaHoldem 核心 + 混合对手联赛 + GPU 全链路加速）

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

- **断点续跑**：追加 `--resume ~/models/r70_paper` 即可自动恢复轮次、Elo、Adam 状态与 K-Best 历史池。
- **4-epoch 口径**：将 `--minibatch 16384 --epochs 1` 改为 `--minibatch 8192 --epochs 4`（满池时内存余量充足，低于 16 GiB）。

### 实时绘制训练曲线

```bash
# 单次出图
python3 tools/plot_train.py ~/models/r70_paper/metric_log.csv \
  --log ~/models/r70_paper_train.log -o ~/models/r70_paper/curve.png

# 训练中每 120 秒自动刷新
python3 tools/plot_train.py ~/models/r70_paper/metric_log.csv \
  --log ~/models/r70_paper_train.log -o ~/models/r70_paper/curve.png --watch 120
```

### 评测与诊断

```bash
# 内部锚点与模型对打
./build/perfecttexas eval --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r70_paper --vs solid --hands 4000 --seed 90001
./build/perfecttexas match --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --a ~/models/r70_paper --b ~/models/other --hands 4000 --seed 90001

# 外部 Slumbot 评测（单会话串行，间隔 150ms）
./build/perfecttexas slumbot --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r70_paper --hands 1500 --temp 0.5 --delay-ms 150 --seed 97001 \
  --log /tmp/ext_s1.csv
python3 tools/ext_report.py /tmp/ext_s1.csv

# 设备吞吐基准
./build/perfecttexas bench-device --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --iters 6 --batch 256 --batch 1024 --batch 2048
```

---

## 核心命令行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--ah-net` | 默认开启 | AlphaHoldem 论文严格模式（8.6M 伪孪生，零手工特征；现已默认唯一启用，保留为空操作兼容参数） |
| `--mixed-opponents` | 关 | 混合当前自己、历史快照、Rule、Random、Solid；保留终局奖励和单学习座位 PPO |
| `--shared-actor` | 关 | 两座位共享 Actor 与 Critic |
| `--hidden N` / `--conv-w1/2/3 N` | 256 / 16,32,64 | 网络宽度（论文规模：`1019` 与 `96, 192, 384`） |
| `--device auto\|cpu\|cuda\|mps` | auto | 训练计算设备 |
| `--mps-rollout` / `--mps-rollout-fp16` | 关 | 在 GPU 上运行批量采样推理（FP32 / FP16） |
| `--rollout-batch N` | 2048（开 `--mps-rollout` 时） | 流式活跃牌局池大小 |
| `--mps-min-batch N` | 64 | 送 GPU 的最小 batch 阈值（尾段小 batch 回落 CPU） |
| `--games N` / `--updates N` | 512 / 200 | 每轮采样手数 / 总更新轮数 |
| `--workers N` / `--threads N` | 1 / 0 | 采样线程数 / LibTorch CPU 线程数 |
| `--minibatch N` / `--epochs N` | 128 或 1024 / 4 | PPO 小批量大小 / 每轮更新迭代次数 |
| `--lr F` / `--clip F` / `--entropy F` | 1e-3 / 0.2 / 0.01 | Adam 学习率、PPO 裁剪 ε、熵系数（论文：`3e-4` / `0.2` / `0`） |
| `--trinal-clip F` / `--value-clip` | 0 / 关 | Trinal-Clip δ1（`3`）与双方投入筹码价值截断 |
| `--gamma F` / `--gae-lambda F` | 0.999 / 0.95 | 折扣因子与 GAE λ |
| `--historical-prob F` / `--rule-prob F` / `--k-best K` | 0.30 / 0.15 / 8 | 历史/规则对手比例（默认严格模式把历史强制为 `1.0`）与 Elo 前 K |
| `--league-auto` / `--league-rr-hands N` | 关 / 200 | 全池循环赛 Elo 更新及每对手数 |
| `--eval-every N` / `--eval-games N` | 10 / 512 | 定期内部评估间隔与手数 |
| `--save-every N` | 1 | 检查点保存间隔（`0` 为不落盘，用于基准测试） |
| `--out DIR` / `--resume DIR` | `ckpt` / — | 检查点输出目录 / 续跑目录 |

---

## 目录结构

```
include/texas/     核心头文件（hu, features, nn, ppo, rollout, learner, eval, slumbot）
src/hu.cpp         ACPC 规则引擎、固定 9 槽合法动作、历史与合法掩码记录
src/features.cpp   AlphaHoldem 6×4×13 牌张量与 24×4×9 动作张量编码
src/nn.cpp         8.6M 伪孪生 Actor（9 输出头）与 Critic、forwardAh、纯内存克隆
src/rollout.cpp    流式大 batch 采样、多快照 GPU 推理缓存（FP32/FP16）
src/learner.cpp    Trinal-Clip PPO、紧凑 ahOnly 批次、延迟批量 Critic 评估
src/eval.cpp       内部锚点评估与配对发牌对打
src/slumbot.cpp    Slumbot 协议客户端、逐手 CSV 日志、全下 EV 调整
src/main.cpp       CLI 入口、训练主循环、检查点与历史池持久化
tools/             plot_train.py（实时绘图）、ext_report.py、ext_compare.py、ext_power.py
tests/             全量单元测试（50,055 条断言）
docs/              规则与技术文档
```

**许可证**：[MIT](LICENSE) © 2026 esrrhs
