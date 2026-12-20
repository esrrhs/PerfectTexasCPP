# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** 是单挑无限注德州扑克（Heads-Up No-Limit Hold'em，200BB）的端到端自对局强化学习引擎：规则、张量编码、神经网络、流式自对局采样、PPO 更新与外部评测全部采用**纯 C++20 + LibTorch** 实现，核心训练与推理循环零 Python 依赖。项目完整复现 **AlphaHoldem（AAAI-22）**（*High-Performance Artificial Intelligence for Heads-Up No-Limit Poker via End-to-End Reinforcement Learning*）：无手工特征的多维张量表征、8.6M 伪孪生网络、Trinal-Clip PPO 与 K-Best Self-Play，并支持全链路 GPU 加速（Apple MPS / CUDA）、断点续跑、定期锚点评估与实时训练曲线绘图。

---

## 当前状态（2026-12-20 16:57）

正在训练 `~/models/r72_paper_strict`：论文严格模式（`--ah-net`），全局 **u1,795 / 50,000（3.6%）**，约 **1.15 亿手**。每轮 64,000 手，当前约 **5.06 samples/hand**（约 32.4 万样本/轮）。

| 项 | 现状 |
|---|---|
| 训练配方 | `--shared-actor`，`mb=8192`，`epochs=2`，`lr 3e-4→1e-4`，`entropy 0.01→0.002`（10,000 轮退火），历史对手 100%，`recent=8` / `archive=32`，K-Best=8 |
| 联赛 | `--league-auto --league-vs-main-only`，Elo 饱和点 ±10 BB/手，每对 400 手；当前 Elo **1723** |
| 内部锚点（u1,790，512 手） | rule **−1,280** / random **+1,299** / solid **−684** 筹码/手 |
| 外部随跑 | 完整 100 手段合计 **1,700 手，−0.733 ± 0.727 BB/手**（全下 EV 调整）。超大池 >40BB：**87 手 −37.8 BB/手**。u1,701 的 SB 翻前开牌：**平跟 99.3%，加注 0.7%** |
| 对外基线 | `stn2` + `--preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0`，**28,993 手 −0.3983 ± 0.0862 BB/手**。当前训练权重尚未替换该基线 |
| 吞吐 | 最近 100 轮约 **248 手/秒**、**280 秒/轮**（采样 20% / 估值 5% / PPO 更新 75%）。按此速度剩余约 **156 天** |
| 瓶颈 | **MPS GPU**。训练时 Device Utilization 约 **86–94%**，训练进程约 **0.1–0.2 核 CPU**，footprint 约 **11 GB** |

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
│    Ltcp（负优势 δ1=3）+ Ltcv（按双方已投入筹码截断价值目标）；熵 0.01→0.002 │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. K-Best 联赛、检查点与监控                                                 │
│    主策略对全池 Elo（K=8，±10 BB）──► 权重 / Adam / 历史池 / meta.txt       │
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
- **单智能体 K-Best Self-Play**：每局只收集学习者座位的样本；对手从 Elo 排名前 **K = 8** 的历史快照中抽取。当前联赛只让主策略与全池交手，Elo 饱和点为 ±10 BB/手。
- **当前退火**：学习率 `3e-4 → 1e-4`，熵系数 `0.01 → 0.002`，在前 10,000 轮线性退火。

### 4. GPU 加速与实测吞吐

当前训练在 **Apple M1 Pro（10 核 CPU、32 GiB 统一内存、16 核 GPU）** 上跑 8.6M 网络、`64,000` 手/轮、真实 K=8 历史池、`mb=8192`、`epochs=2`、MPS FP16 采样：

| 指标 | 现状 |
|---|---|
| 吞吐 | 最近 100 轮约 **248 手/秒**、约 **1,241 样本/秒** |
| 单轮耗时 | 约 **280 秒**（采样 ~55 s / 估值 ~15 s / PPO 更新 ~210 s） |
| CPU | 训练进程约 **0.1–0.2 核** |
| GPU | Device Utilization 约 **86–94%** |
| 内存 | footprint 约 **11 GB** |

速度卡在 GPU 的 PPO 更新，不在 CPU。

### 5. 断点续跑、定期评估与实时绘图

- **断点续跑（`--resume DIR`）**：每轮落盘 `actor0/1.pt`、`critic0/1.pt`、`actor_opt.pt`、`critic_opt.pt`、`meta.txt`（含 `action_space=9`、`update`、`elo`）以及 `<out>/pool/`（所有快照权重与 `pool.csv`）。续跑自动接续轮次计数、Elo、优化器动量与 K-Best 历史池。
- **定期评估（`--eval-every N`）**：按间隔运行内部锚点对局（`rule`、`random`、`solid`、`self`）与主策略对全池的联赛 Elo，并自动追加 `<out>/metric_log.csv`。
- **实时绘图**：`tools/plot_train.py` 读取 `metric_log.csv`、训练日志和 `ext_metric_log.csv`，输出 2×3 监控图（内部锚点、solid、外部 Slumbot、PPO 损失、策略熵/KL、`hands/s` 吞吐与 ETA）。

---

## 构建与测试

依赖：C++20 编译器、CMake ≥ 3.16、LibTorch 2.5.1、libcurl。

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

### 启动训练（AlphaHoldem 论文严格模式 + GPU 全链路加速）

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

- **断点续跑**：追加 `--resume ~/models/r72_paper_strict` 即可自动恢复轮次、Elo、Adam 状态与 K-Best 历史池。

### 实时绘制训练曲线

```bash
# 单次出图
python3 tools/plot_train.py ~/models/r72_paper_strict/metric_log.csv \
  --log ~/models/r72_paper_strict_watch/main.log -o ~/models/r72_paper_strict/curve.png

# 训练中每 120 秒自动刷新
python3 tools/plot_train.py ~/models/r72_paper_strict/metric_log.csv \
  --log ~/models/r72_paper_strict_watch/main.log -o ~/models/r72_paper_strict/curve.png --watch 120
```

### 评测与诊断

```bash
# 内部锚点与模型对打
./build/perfecttexas eval --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r72_paper_strict --vs solid --hands 4000 --seed 90001
./build/perfecttexas match --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --a ~/models/r72_paper_strict --b ~/models/stn2 --hands 4000 --seed 90001

# 外部 Slumbot 评测（单会话串行，间隔 150ms）
./build/perfecttexas slumbot --ah-net --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --resume ~/models/r72_paper_strict --hands 1500 --temp 0.5 --delay-ms 150 --seed 97001 \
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
| `--mixed-opponents` | 关 | 实验性偏离：混合当前/历史/脚本对手；论文对齐时保持关闭 |
| `--shared-actor` | 关 | 两座位共享 Actor 与 Critic |
| `--hidden N` / `--conv-w1/2/3 N` | 256 / 16,32,64 | 网络宽度（论文规模：`1019` 与 `96, 192, 384`） |
| `--device auto\|cpu\|cuda\|mps` | auto | 训练计算设备 |
| `--mps-rollout` / `--mps-rollout-fp16` | 关 | 在 GPU 上运行批量采样推理（FP32 / FP16） |
| `--rollout-batch N` | 2048（开 `--mps-rollout` 时） | 流式活跃牌局池大小 |
| `--mps-min-batch N` | 64 | 送 GPU 的最小 batch 阈值（尾段小 batch 回落 CPU） |
| `--games N` / `--updates N` | 512 / 200 | 每轮采样手数 / 总更新轮数 |
| `--workers N` / `--threads N` | 1 / 0 | 采样线程数 / LibTorch CPU 线程数 |
| `--minibatch N` / `--epochs N` | 128 或 1024 / 4 | PPO 小批量大小 / 每轮更新迭代次数 |
| `--lr F` / `--lr-final F` / `--clip F` | 1e-3 / 同 `--lr` / 0.2 | Adam 学习率及退火终点、PPO 裁剪 ε（当前训练：`3e-4 → 1e-4` / `0.2`） |
| `--entropy F` / `--entropy-final F` / `--anneal-updates N` | 0 / 同 `--entropy` / 0 | 熵系数及退火终点；未显式指定时论文严格模式保持 0。当前训练：`0.01 → 0.002`，10,000 轮 |
| `--trinal-clip F` / `--value-clip` | 0 / 关 | Trinal-Clip δ1（`3`）与双方投入筹码价值截断 |
| `--gamma F` / `--gae-lambda F` | 0.999 / 0.95 | 折扣因子与 GAE λ |
| `--historical-prob F` / `--rule-prob F` / `--k-best K` | 0.30 / 0.15 / 8 | 历史/规则对手比例（默认严格模式把历史强制为 `1.0`）与 Elo 前 K |
| `--league-auto` / `--league-vs-main-only` / `--league-rr-hands N` / `--league-elo-scale-bb F` | 关 / 关 / 200 / 10 | 联赛 Elo 更新；当前训练只让主策略对全池，每对 400 手，饱和点 ±10 BB/手 |
| `--recent N` / `--archive N` / `--milestone-every N` | 8 / 16 / 0 | 历史池滚动窗口、归档容量、里程碑快照间隔（当前训练：`8` / `32` / `100`） |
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
