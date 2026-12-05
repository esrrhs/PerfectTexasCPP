# PerfectTexasCPP

[![CI](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/PerfectTexasCPP/actions/workflows/ci.yml)
[![Language](https://img.shields.io/badge/language-C%2B%2B17-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey.svg)](https://github.com/esrrhs/PerfectTexasCPP)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/esrrhs/PerfectTexasCPP)](https://github.com/esrrhs/PerfectTexasCPP/commits/main)

单挑无限注德州（Heads-Up No-Limit Hold'em）的**自对局强化学习**引擎：规则、特征、网络、采样、
PPO 更新、外部评测全部用**纯 C++17 + LibTorch** 实现，核心循环零 Python。按
**AlphaHoldem（AAAI-22）** 复现 Trinal-Clip PPO + 伪孪生网络 + K-Best Self-Play，
以 **Slumbot 公开 API** 的全下 EV 调整读数作为唯一验收口径。

> **项目名**：`PerfectTexasCPP`（2026-12-05 由 `TexasMCCFR` 改回，与同级 `PerfectDouCPP` /
> `PerfectMahjongCPP` / `PerfectPaoCPP` 命名一致）。**当前路线 = PPO 自对局 RL + 部署开关**；
> CFR 三条线（表格 MCCFR / potential-aware 抽象 / blend）已全部判死，代码保留但不再投入。

---

## 当前状态（2026-12-05）

| 项 | 值 |
|---|---|
| **最终部署配置** | `stn2` + `--preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0` |
| **对外读数** | **−0.3983 ± 0.0862 BB/手**（28,993 手，R62 扩样终稿，全下 EV 调整） |
| 对照基线 | `stn2` 裸配 −0.6329 ± 0.1056（30,088 手）⇒ 差值 **+0.2347 = 1.72σ** |
| 预登记采纳线 | 2σ 需 ≥+0.2726（差 0.038）、绝对门 −0.22（差 2.07σ）⇒ **两条都未过**，按用户裁决采用 |
| 训练状态 | **已停表**：R70 按论文规模单 update 实测 4456 s ⇒ ETA **7.06 年**（5 年门），P2/P3/P4 未启动 |
| 最强可用检查点 | `/Users/mingming/models/stn2`（R43 与最终配置共用同一份权重，只加部署开关） |

**尚未追平 Slumbot**。历史最好读数仍是每手输 0.40 BB；`stn1@16` 的 −0.42 ± 0.13 因权重丢失仅存档，不作候选。

---

## 学术来源

- **[AlphaHoldem](https://ojs.aaai.org/index.php/AAAI/article/view/20382)**（AAAI-22, *Mastering Complex Card Game with a Human-like Approach*）：
  端到端自对局 RL 的直接骨架。本项目的 Trinal-Clip PPO、伪孪生双 ConvNet、
  K-Best Self-Play + Elo 全部来自该论文，并由 `--ah-net` 触发的**论文严格模式**强制约束。
- **ACPC 规则口径**：50/100 盲注、20,000 筹码（200BB）、每街无加注上限、任意整数下注额，
  与 Annual Computer Poker Competition 一致，详见 [docs/RULES.md](docs/RULES.md)。
- **Slumbot**：公开 API 的成熟基准，规则与本项目完全一致，是唯一被承认的外部真值。

---

## 流水线

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ 1. 规则引擎 & 特征                                                            │
│    HUState（POD，可拷贝可重放）──► 底牌/公共牌张量 ──► 动作特征（9 槽）        │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. 多线程自对局采样（CPU）                                                     │
│    每局随机指定一个学习者座位（--ah-net 下只收该座位样本）                      │
│    对手 = 当前策略 / K-Best Elo 历史快照（论文严格模式：historicalProb=1.0）     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 3. 终局结算 & 回报                                                            │
│    只有游戏奖励：终局净筹码 → γ-return（γ=0.999, λ=0.95），无 oracle/成形项     │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 4. Trinal-Clip PPO 更新                                                       │
│    Ltcp + Ltcv；δ1=3 放宽负优势上界；value clip 按双方投入截断                 │
│    lr 3e-4 / clip 0.2 / entropy 0 / minibatch 512 / epochs 4                  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 5. 联赛 & 检查点                                                              │
│    Snapshot 带 Elo，全池 round-robin 更新（K=16, scale=400）；前 8 均匀采样     │
│    原子落盘 actor/critic/Adam 状态 + meta（action_space=9 版本探针）           │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ 6. 评测                                                                       │
│    内部锚点（rule/random/solid/mix…）只防崩坏；外部 Slumbot 逐手 CSV          │
│    tools/ext_report.py 全下 EV 调整重算 ± SE；12k 臂 ≈10.4h 串行               │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 一、规则引擎

- 单挑 NLHE，盲注 50/100，起始 20,000（200BB），每手重置（Doyle's Game）。
- 座位固定：0 = 小盲（按钮，翻前先动、翻后后动），1 = 大盲。
- 每街加注无上限；合法下注额为任意整数，只要求 ≥ 最小加注、≤ 全下。
- 状态是纯 POD（`HUState`），一手牌可完整拷贝、重放、逐决策审计。

## 二、动作空间（9 槽）

| 槽 | 含义 |
|---|---|
| 0 | Fold |
| 1 | Check（仅 need == 0 时合法） |
| 2 | Call（need > 0 时） |
| 3–7 | 五个尺寸档 |
| 8 | All-in |

加注金额由**固定 5 档公式**给出，不是 16 个区间带：

```
raiseTo = callTo + round(f × (pot + need))     f ∈ {0.5, 0.75, 1, 1.5, 2}
callTo  = contrib[p] + need
```

低于最小加注的档跳过，达到或超过全下的档交给 all-in 槽。动作张量的列号与槽号**同源**
（`actOptionOf` 用 `ratio = (delta − needBefore) / (potBefore + needBefore)` 反查），
`kActOptions == kNumActions == 9` 静态断言绑定。

## 三、网络（8.6M 伪孪生）

论文严格模式（`--ah-net`）下的结构：

| 部分 | 参数量 | 说明 |
|---|---|---|
| ConvNet ×2 | 1,686,144 | 两条并行卷积（w1=96 / w2=192 / w3=384），参数隔离，处理牌面与行为序列 |
| FC 融合 | 6,915,954 | 两条 Conv 输出拼接 → 1019 隐层 → 策略头；critic 另接 108 维完美信息 |
| **Actor 合计** | **8,602,098** | 全部参数参与前向与梯度，无辅助头、无残差支路 |
| Critic | 7,655,447 | 训练期可看对手底牌（开天眼），部署期不使用 |

严格模式**不再拼接 388 维手工 `node` 特征**，actor 只读两条 ConvNet 输出 + 动作特征；
aux / opp / rng 十个辅助 Linear 不注册、不参与前向。旧 LSTM 路径（`!ahNet`）完整保留，
用于历史检查点与对照。

## 四、训练

**奖励**：只有终局净筹码折算的 γ-return（γ=0.999、λ=0.95）。论文第 75 行「the only force
to drive the model to learn is the game reward」，因此严格模式下 `oracle=0`、教师/规则/
foldAux/专家/anchor/熵系数全为 0。

**损失**：只有 `Ltcp + Ltcv`。Trinal-Clip 的 δ1=3 把负优势样本的比值上界从 1+ε 放宽到 δ1；
value 侧按双方已投入筹码 `clamp(R, −cme, +copp)` 截断。

**超参**：Adam 3e-4、clip 0.2、entropy 0、minibatch 512、epochs 4。

**对手池（K-Best Self-Play）**：历史快照带 Elo，全池 round-robin 更新（K=16、scale=400），
每局按 Elo 前 K=8 均匀采样；论文严格模式强制 `historicalProb=1.0`，训练池内无规则/随机/
脚本对手（它们只作 eval 锚点）。每局只把**主智能体座位**的 transition 写进经验，
避免历史快照座位的 off-policy 污染。

**论文规模**：`--games 54000 --updates 50000` ≈ 2.7B 手；单 iter 实测 111,301 samples
（2.06/手，论文 131,072 的 84.9%）。

## 五、评测口径

- **内部锚点**（`rule / random / pro / search / solid / mix`）只用于防「机制性崩坏」，
  **不作采纳线**：内部与外部排序长期脱钩，一个在 solid 上 +585 的模型外部仍可能 −0.5 BB/手。
- **离线代理**已判死：事后损失与内部强度相关系数 **ρ=+0.382（方向反）**。
- **外部唯一口径**：Slumbot 公开 API，逐手 CSV → `tools/ext_report.py` 做全下 EV 调整
  （剔除 runout 运气）后算均值 ± SE；两侧比较用 `tools/ext_compare.py`。
- **吞吐**：单会话串行 3.1 秒/手（`--delay-ms 150`），1,500 手 ≈78 min，12k 臂 ≈10.4h；
  并发会被全局令牌桶限流，总吞吐零增益。
- **分辨率**：12k 臂 SE_diff ≈0.19 ⇒ 只能分辨 ±0.38 BB/手；要 80% 功效解析 +0.41 需两侧
  各 ~21,600 手（≈37h）。这是「更聪明的臂」在数学上无解的根因。

## 六、结果与已判死路线

**唯一活下来的改进**是 R43 的翻前弃 3-bet 纪律（面对 3-bet 弃牌阈值 0.70）。三条独立口径
同向：外部 +0.386（1.99σ）、扩样 +0.2347（1.72σ）、R54 逐决策反事实 **+0.247 ± 0.114（2.2σ）**。
河牌诈唬压尺寸分量经 R52 复算后 ≈−0.02，基本无效。

| 路线 | 结论 |
|---|---|
| 表格 MCCFR blueprint | 关闭：M0 最优 ε=**22.7** vs 门 ≤2 |
| potential-aware 抽象（M3/M4） | 判死：修正栈溢出重训后转牌街 ε **+9.69%**，不降反升 |
| CFR blend（M6 成品臂） | 判有害：12,000 手 **−0.7700 ± 0.1669**，vs R43 −0.372 = **−1.98σ** |
| SB 开牌压尺寸（R45） | 机制证伪：8,595 手 −0.527；偷盲 47.6%→14.2% |
| BB 加宽 3-bet（R55） | 机制证伪：12,000 手 −0.3931；被 3-bet 手 +83% |
| 大池叠仓阈值（R68） | 杀链：1,113 手 −1.100（门 ≥−0.45） |
| 部署期子博弈求解（turn/river CFR） | 关闭：转牌 −219.9 ± 69.0、河牌 12% 接管 −0.69 ± 0.29 |

逐轮事实、归因、裁决见 [docs/ITERATION_LEDGER.md](docs/ITERATION_LEDGER.md)。

## 七、构建与测试

依赖：C++17 编译器、CMake ≥3.16、LibTorch（CPU 版即可）、CURL。

```bash
# LibTorch（macOS arm64 示例，其它平台换成对应官方包）
curl -L -o /tmp/libtorch.zip \
  https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q /tmp/libtorch.zip -d ~

cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/libtorch -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/perfecttexas_tests        # 或 ctest --test-dir build --output-on-failure
```

R70 严格模式的单测基线：**49,876 条断言、0 失败**（含 9 槽动作空间、5 档金额
`{200,250,300,400,500}`、动作张量与槽同源、`paperStrict` 只收单座位样本、旧 19 槽检查点拒绝）。

**CI**（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）：每次 push / PR 在
Ubuntu（GCC）与 macOS（AppleClang）上各跑一遍——用 pip 的 CPU 版 torch 提供 LibTorch，
`cmake --build` 全量编译后由 `ctest` 执行同一套单测。

## 八、命令速查

```bash
# 训练（论文严格模式：--ah-net 自动置 paperStrict，命令行不可覆盖）
./build/perfecttexas train --ah-net --shared-actor --hidden 1019 \
  --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --games 54000 --updates 50000 --workers 6 \
  --lr 3e-4 --clip 0.2 --trinal-clip 3 --value-clip --entropy 0 --minibatch 512 \
  --k-best 8 --historical-prob 1.0 --league-auto --out ~/models/r70

# 最终配置的外部评测（单会话串行，禁止并发）
./build/perfecttexas slumbot --resume /Users/mingming/models/stn2 \
  --hands 1500 --temp 0.5 --delay-ms 150 --seed 96001 --log /tmp/ext_s1.csv \
  --preflop-fold-vs-3bet-pct 0.70 --river-bluff-pct 0.50 --river-bluff-max-ratio 0

# 合并多段日志 → 全下 EV 调整后的均值 ± SE
python3 tools/ext_report.py /tmp/ext_s1.csv ...

# 内部强度 / 双模型对打 / 动作分布 / 设备基准
./build/perfecttexas eval  --resume ~/models/stn2 --vs solid --hands 4000 --seed 90001 --temp 0.5
./build/perfecttexas match --a ~/models/stn2 --b ~/models/stn3 --hands 4000 --seed 90001
./build/perfecttexas policy-stats --resume ~/models/stn2 --hands 4000
./build/perfecttexas bench-device --iters 12 --batch 512 --batch 1024 --batch 2048
```

## 九、目录与文档

| 路径 | 内容 |
|---|---|
| `src/hu.cpp` · `include/texas/hu.hpp` | 规则引擎、9 槽合法动作、5 档加注公式、历史编码 |
| `src/features.cpp` | 牌面/动作张量，动作列号与槽号同源 |
| `src/nn.cpp` | 伪孪生 Actor / 开天眼 Critic，严格模式前向路径 |
| `src/rollout.cpp` | 自对局采样、K-Best/Elo 抽样、样本归属 |
| `src/learner.cpp` | Trinal-Clip PPO、value clip、辅助损失守卫 |
| `src/main.cpp` | CLI、严格模式强制块、检查点探针、日志 |
| `tools/` | `ext_report.py` / `ext_compare.py` / `ext_power.py` 外部评测与功效；旧链条脚本 |
| `docs/` | 见下表 |

| 文档 | 用途 |
|---|---|
| [docs/RULES.md](docs/RULES.md) | ACPC 规则与对账口径 |
| [docs/GOAL.md](docs/GOAL.md) | 状态机：目标、停止条件、§6「当前在跑什么」 |
| [docs/ITERATION_LEDGER.md](docs/ITERATION_LEDGER.md) | 逐轮账本（事实 / 归因 / 裁决） |
| [docs/R70_PAPER_ALIGN_CHANGES.md](docs/R70_PAPER_ALIGN_CHANGES.md) | 与论文的逐项对齐表 + 偏离登记 |
| [docs/R70_EXECUTION_PLAN.md](docs/R70_EXECUTION_PLAN.md) | P0–P4 阶段、门禁、停止条件 |
| [docs/DEEP_CFR_FEASIBILITY.md](docs/DEEP_CFR_FEASIBILITY.md) | 追赶 Slumbot 的路线与云成本（存档） |
| `docs/CFR_*` · `docs/R63/R64/R65*` | 已判死路线的设计与执行记录（存档） |

## 十、硬件与已知限制

| 项 | 事实 |
|---|---|
| 本机 | Apple M1 Pro，10 核 CPU / 16 核 GPU / 32 GB 统一内存，LibTorch 2.5.1 |
| 后端 | `cuda=0`、`mps=1`；**rollout/评估恒在 CPU**，只有 PPO 更新可上设备 |
| MPS | 小 batch（512）下比 CPU 更慢，`--device auto` 端到端默认 CPU；要重测跑 `bench-device` |
| 训练吞吐 | 8.6M 网络 + 两座位前向 ⇒ **12.12 hands/s**；论文 8×Titan V ≈10,400 hands/s（慢 860×） |
| 结论 | 按论文规模跑完需 **7.06 年** ⇒ 本机不具备完成条件，训练已停表 |

**本机不追论文规模**是明确结论，不是调参问题：采样侧两座位前向次数不随「只收单座位样本」减少，
换 CUDA 多卡才是唯一量级解法。

---

**License**：[MIT](LICENSE) © 2026 esrrhs
