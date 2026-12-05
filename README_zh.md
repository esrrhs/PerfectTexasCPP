# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

[**English**](README.md) | [**中文说明**](README_zh.md)

**PerfectTexasCPP** 是单挑无限注德州扑克（Heads-Up No-Limit Hold'em，200BB）的端到端自对局强化学习
引擎：规则、特征、网络、采样、PPO 更新、外部评测全部用**纯 C++17 + LibTorch** 实现，核心循环不依赖 Python。
算法复现 **AlphaHoldem（AAAI-22）** 的 Trinal-Clip PPO + 伪孪生网络 + K-Best Self-Play，
以 **Slumbot 公开接口** 作为外部基准。

---

### 算法渊源与致敬

- **[AlphaHoldem](https://ojs.aaai.org/index.php/AAAI/article/view/20382)**（AAAI-22，*Mastering Complex Card Game
  with a Human-like Approach*，即《以类人方法掌握复杂牌类游戏》）：本项目的直接骨架。Trinal-Clip PPO
  （`Ltcp` + `Ltcv`、δ1=3）、两条参数隔离的 ConvNet + 全连接融合、K-Best Self-Play 与 Elo 联赛、
  每局只收主智能体座位样本，全部来自该论文；由 `--ah-net` 触发的**论文严格模式**在代码层强制这些约束，
  命令行不可覆盖。
- **ACPC 规则口径**：50/100 盲注、20,000 筹码（200BB）、每街无加注上限、任意整数下注额，
  与年度计算机扑克竞赛（ACPC）一致，详见 [docs/RULES.md](docs/RULES.md)。
- **Slumbot**：公开接口的成熟基准，规则与本项目完全一致，用作唯一外部评测口径。

---

## 训练架构与流水线

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. 规则引擎与特征                                                            │
│    HUState（POD 结构，可拷贝/重放）──► 底牌·公共牌·行为序列张量 ──► 动作特征 │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. 多线程自对局采样（CPU）                                                   │
│    学习者座位 + 对手座位；对手来自 K-Best Elo 联赛池                         │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. 终局结算与回报                                                            │
│    游戏奖励：终局净筹码 → γ 回报（γ=0.999, λ=0.95）                          │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. Trinal-Clip PPO                                                           │
│    Ltcp + Ltcv；δ1 放宽负优势比值上界；价值目标按双方投入截断                │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. 联赛与检查点                                                              │
│    快照带 Elo 分，全池两两循环更新；原子落盘权重 + Adam 状态 + 元数据        │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 6. 评测                                                                      │
│    内部锚点（solid/rule/mix…）防崩坏；外部 Slumbot 逐手 CSV → 全下 EV 调整   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1. 规则引擎

- 单挑 NLHE，盲注 50/100，起始 20,000（200BB），每手重置（Doyle's Game）。
- 座位固定：0 = 小盲（按钮，翻前先动、翻后后动），1 = 大盲。
- 每街加注无上限；合法下注额为任意整数，只需 ≥ 最小加注、≤ 全下。
- 状态是纯 POD（`HUState`），一手牌可完整拷贝、重放、逐决策审计。

### 2. 动作空间（9 槽）

| 槽 | 含义 |
|---|---|
| 0 | 弃牌 |
| 1 | 过牌（仅 `need == 0` 时合法） |
| 2 | 跟注（`need > 0`） |
| 3–7 | 五个加注尺寸档 |
| 8 | 全下 |

加注金额由固定 5 档公式给出，不是尺寸区间带：

```
raiseTo = callTo + round(f × (pot + need))      f ∈ {0.5, 0.75, 1, 1.5, 2}
callTo  = contrib[p] + need
```

低于 `minRaiseTo` 的档跳过，达到 `maxRaiseTo` 的档交给全下槽。动作张量列号与槽号同源：
`actOptionOf` 用 `ratio = (delta − needBefore) / (potBefore + needBefore)` 反查，`kActOptions ==
kNumActions == 9` 由 `static_assert` 绑定。历史条目记录 `needBefore`，保证编码与生成动作时口径一致。

### 3. 网络（8.6M 伪孪生）

| 部分 | 参数量 | 说明 |
|---|---|---|
| ConvNet ×2 | 1,686,144 | 两条并行卷积（w1=96 / w2=192 / w3=384），参数隔离，分别吃牌面与行为序列 |
| 全连接融合 | 6,915,954 | 两条 Conv 输出拼接 → 1019 隐层 → 策略头 |
| **Actor** | **8,602,098** | 严格模式全部参数参与前向与梯度，无辅助头、无残差支路 |
| Critic | 7,655,447 | 训练期额外吃 108 维完美信息，部署期不使用 |

严格模式下 actor **不拼接 388 维手工 `node` 特征**，只读取两条 ConvNet 的输出与动作特征；
aux / opp / rng 共十个辅助全连接层不注册、不参与前向。旧 LSTM 路径（`!ahNet`）保留，
用于历史检查点与对照实验。

### 4. 自对局采样与联赛

每局随机指定学习者座位，另一座位由对手池决定。历史快照带 Elo 分，全池两两循环更新
（K=16、scale=400），每局从 Elo 前 **K=8** 中均匀采样；论文严格模式强制 `historicalProb=1.0`，
训练池内只有当前策略与历史快照（规则/随机/脚本机器人只作评估锚点）。每局只把学习者座位的
决策样本写进经验，丢弃对手座位样本，避免离线策略（off-policy）污染。

### 5. Trinal-Clip PPO

- **奖励**：只有终局净筹码折算的 γ 回报，没有 oracle 奖励、没有奖励成形（论文第 75 行明确指出，
  驱动模型学习的唯一力量就是游戏奖励；严格模式 `oracle=0`）。
- **损失**：只有 `Ltcp + Ltcv`。δ1=3 把负优势样本的比值上界从 1+ε 放宽到 δ1；
  价值目标按双方已投入筹码 `clamp(R, −cme, +copp)` 截断。
- **超参**：Adam 学习率 3e-4、PPO 裁剪 0.2、熵系数 0、小批量 512、每轮 4 个 epoch、
  γ=0.999、λ=0.95。

### 6. 检查点与续训

`meta.txt` 记录 `action_space` 版本；加载时会校验，19 槽旧检查点会被显式拒绝（错误信息含
「动作空间不兼容」）。权重、Adam 一阶/二阶矩、更新计数与联赛快照原子落盘，
用 `--resume DIR` 续训时需保持与首轮相同的网络参数。

### 7. 评测

- **内部锚点**：`rule / random / pro / search / solid / mix`，只用于发现机制性崩坏。
- **外部**：Slumbot 公开接口，逐手 CSV 由 `tools/ext_report.py` 做**全下 EV 调整**后算均值 ± SE；
  两侧比较用 `tools/ext_compare.py`，样本量规划用 `tools/ext_power.py`。
- **吞吐**：单会话串行 3.1 秒/手（`--delay-ms 150`），1,500 手 ≈78 分钟。

---

## 构建与测试

依赖：C++17 编译器、CMake ≥3.16、LibTorch 2.5.1（CPU 版即可）、CURL。

```bash
# LibTorch（macOS arm64 示例，其它平台替换为对应官方包）
curl -L -o /tmp/libtorch.zip \
  https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q /tmp/libtorch.zip -d ~

cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

测试覆盖规则合法性、9 槽动作与 5 档金额、动作张量与槽同源、网络前后向、GAE / Trinal-Clip 数值、
`paperStrict` 单座位采样、检查点序列化与旧动作空间拒绝。持续集成
（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）在 Ubuntu 与 macOS 上各跑一遍全量编译与单测。

---

## 训练指南

```bash
# 论文严格模式（--ah-net 自动置 paperStrict：只有游戏奖励、只有 Ltcp+Ltcv、单座位样本）
./build/perfecttexas train --ah-net --shared-actor --hidden 1019 \
  --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --games 54000 --updates 50000 --workers 6 \
  --lr 3e-4 --clip 0.2 --trinal-clip 3 --value-clip --entropy 0 --minibatch 512 \
  --k-best 8 --historical-prob 1.0 --league-auto --out ckpt

# 续训：网络参数必须与首轮一致，其余照旧
./build/perfecttexas train ... --resume ckpt

# 小规模冒烟（默认 LSTM 路径）
./build/perfecttexas train --games 50 --updates 1 --workers 2 --out ckpt_smoke
```

每轮更新打印损失 / 熵 / KL / 回报；`policy-stats` 给出自对局动作分布（翻前开牌、
大盲应对、翻牌下注频率），用于检查策略是否塌缩成单一动作。

### 外部评测

```bash
# 单会话串行，禁止并发（会被限流到 ~12 秒/手）
./build/perfecttexas slumbot --resume ~/models/stn2 \
  --hands 1500 --temp 0.5 --delay-ms 150 --seed 96001 --log /tmp/ext_s1.csv \
  --preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0

# 多段合并 → 全下 EV 调整后的均值 ± SE
python3 tools/ext_report.py /tmp/ext_s1.csv /tmp/ext_s2.csv ...

# 逐决策复盘：事后胜率、全下审计、弃牌前投入、摊牌分布
./build/perfecttexas slumbot-analyze --csv /tmp/ext_s1.csv
./build/perfecttexas allin-audit --csv /tmp/ext_s1.csv
./build/perfecttexas commit-audit --csv /tmp/ext_s1.csv
```

### 内部诊断

```bash
./build/perfecttexas eval  --resume ~/models/stn2 --vs solid --hands 4000 --seed 90001 --temp 0.5
./build/perfecttexas match --a ~/models/stn2 --b ~/models/stn3 --hands 4000 --seed 90001
./build/perfecttexas bench-device --iters 12 --batch 512 --batch 1024 --batch 2048
```

`--device` 只影响 PPO 更新：**自对局采样（rollout）与评估恒在 CPU**。小批量在 MPS 上常比 CPU 更慢，
切换设备前先用 `bench-device` 实测。

---

## 预训练权重（历史存档）

历史检查点直接提交在仓库的 `checkpoints/` 目录下——权重由 git 直接跟踪（不使用 LFS，
也不放到 Release 发布页），与兄弟项目的 `checkpoints/` 布局一致。

| 路径 | 内容 |
|---|---|
| `checkpoints/stn2/` | `actor0.pt`、`actor1.pt`、`actor_opt.pt`、`critic0.pt`、`critic1.pt`、`critic_opt.pt`、`README.md`（SHA-256 校验和、旧版命令行、兼容性说明） |

**兼容性说明**：这是旧 LSTM 架构检查点，带全部辅助头、使用旧动作空间，没有 `meta.txt`，
张量形状与当前 9 槽 `--ah-net` 网络不一致，`checkActionSpaceMeta()` 会直接拒绝加载。
不要补写 `meta.txt` 强行加载——形状仍然对不上。要运行这套权重需切回对应的 R70 之前源码版本；
此处仅作可复现性存档，不适用于当前训练 / 评测程序。

---

## 命令行参数参考

| 参数 | 默认 | 说明 |
|---|---|---|
| `--updates N` | 200 | 训练更新轮数 |
| `--games N` | 512 | 每轮更新采样的手数 |
| `--workers N` | 1 | 采样线程数 |
| `--out DIR` | `ckpt` | 权重、优化器状态与日志目录 |
| `--resume DIR` | — | 从检查点续训 |
| `--seed N` | 20240518 | 全局随机种子 |
| `--device auto\|cpu\|cuda\|mps` | auto | 只作用于 PPO 更新 |
| `--hidden N` | 256 | 全连接隐层宽度（严格模式 1019） |
| `--conv-w1/2/3 N` | 16 / 32 / 64 | 三条卷积宽度（严格模式 96 / 192 / 384） |
| `--ah-net` | 关 | 启用论文严格模式（伪孪生网络 + paperStrict 强制项） |
| `--shared-actor` | 关 | 两座位共享一套 actor 网络 |
| `--lr F` | 1e-3 | Adam 学习率（论文 3e-4） |
| `--clip F` | 0.2 | PPO 比值截断 ε |
| `--trinal-clip F` | 0（关） | Trinal-Clip δ1；>0 启用，论文取 3 |
| `--value-clip` | 关 | 价值目标按双方投入截断 |
| `--entropy F` | 0.01 | 熵系数（论文 0） |
| `--minibatch N` | CPU 128 / 设备 1024 | PPO 小批量（论文配置 512） |
| `--epochs N` | 4 | 每轮更新的 PPO 迭代次数 |
| `--gamma F` | 0.999 | 折扣因子 |
| `--historical-prob F` | 0.30 | 对手为历史快照的概率 |
| `--k-best K` | 8 | 按 Elo 取前 K 均匀采样 |
| `--league-auto` | 关 | 全池两两循环更新 Elo（K=16、scale=400） |
| `--eval-every N` | 10 | 每 N 轮更新跑一次内部评测 |
| `--hands N` / `--delay-ms N` | 2000–4000 / 0 | 评测手数与每手间隔（外部建议 150 ms） |

---

## 目录结构

```
src/hu.cpp             规则引擎、9 槽合法动作、5 档加注公式、历史编码
src/features.cpp       牌面/动作张量，动作列号与槽号同源
src/nn.cpp             伪孪生 Actor / 开天眼 Critic，严格模式前向路径
src/rollout.cpp        自对局采样、K-Best/Elo 抽样、样本归属
src/learner.cpp        Trinal-Clip PPO、价值截断、辅助损失守卫
src/eval.cpp           内部锚点对局与统计
src/slumbot.cpp        Slumbot 协议客户端、逐手日志、全下 EV 调整
src/main.cpp           命令行入口、严格模式强制块、检查点探针、日志
src/rivercfr.cpp       河牌子博弈求解（部署算子，默认关闭）
src/turncfr.cpp        转牌子博弈求解（部署算子，默认关闭）
src/blueprint*.cpp     离线 CFR 蓝图表训练/蒸馏/评测（默认关闭）
include/texas/         公共头文件（hu / features / nn / ppo / rollout …）
tools/                 外部评测 ext_report.py / ext_compare.py / ext_power.py，历史链条脚本
tests/                 单测（规则、动作、网络、PPO、严格模式、检查点）
docs/                  规则、账本、论文对齐表与执行计划
```

文档入口：[RULES.md](docs/RULES.md)、[GOAL.md](docs/GOAL.md)、
[ITERATION_LEDGER.md](docs/ITERATION_LEDGER.md)、
[R70_PAPER_ALIGN_CHANGES.md](docs/R70_PAPER_ALIGN_CHANGES.md)、
[R70_EXECUTION_PLAN.md](docs/R70_EXECUTION_PLAN.md)。

---

**许可证**：[MIT](LICENSE) © 2026 esrrhs
