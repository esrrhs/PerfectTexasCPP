# R65 补丁方案（AlphaHoldem 重设计 v2）—— 待用户批准后执行

> 依据：账本「R63 P2 终审」（2026-12-01）。三件确证事实决定本方案：
> ① P2 成品外部 **−1.0149 BB/手**，损失 125% 集中在超大池；② 大池「面对下注跟注」35 手 **−61.6 BB/手**
> （总亏损 141%）；③ 我方翻前加注 **10% ≥30BB、5% >100BB**（基线 2–3%），74 手超大 3-bet 均值 **−2.56**。
> 内部 +1.77 BB/手 与外部 −1.01 差 **3.9σ** ⇒ 选择口径（H2H vs stn2）被证伪。

## 1. 改动 A（代码，~50 行）：翻前尺寸带封顶 `--preflop-band-cap-mul` + `policy-stats` 量具

**为什么动它**：`src/hu.cpp:43` 的翻前锚点最高 **60 倍上次加注额**（`kMul` 里 35.0 / 60.0），
200BB 深垛下合法 3-bet 可达 ~150BB。训练侧没有任何尺度正则 ⇒ 自对弈学出「100BB+ 的 3-bet」抢盲，
对 stn2 印钞（+1.77）、对 Slumbot 送栈（h1403 109.7BB、h931 118.7BB、h276 189.7BB）。

### A1 `include/texas/hu.hpp`（在 `setDefaultMaxRaises` 声明旁边加两行）

```cpp
// R65：翻前尺寸带锚点封顶（0 = 关闭）。仅在「已有人加注」（numRaises >= 1）时生效，
// 即封住 3-bet 及以后的再加注尺寸；开牌（numRaises == 0）不受影响。
void setPreflopBandCapMul(int n);
int  preflopBandCapMul();
```

### A2 `src/hu.cpp`

在 `int g_defaultMaxRaises = kNoRaiseCap;`（第 16 行）后加全局：

```cpp
int g_preflopBandCapMul = 0;   // 0 = 不封顶
```

在 `setDefaultMaxRaises()/defaultMaxRaises()`（第 179–182 行）旁边加访问器：

```cpp
void setPreflopBandCapMul(int n) { g_preflopBandCapMul = (n > 0 ? n : 0); }
int  preflopBandCapMul() { return g_preflopBandCapMul; }
```

`bandEdges()` 的翻前分支（第 41–48 行）改为：

```cpp
    if (s.street == ST_PREFLOP) {
        // 相对"上次加注额"的倍数。开局 lastRaiseTo = 大盲。
        static const double kMul[] = {2.2, 2.5, 3.0, 4.0, 5.5, 8.0, 12.0, 20.0, 35.0, 60.0};
        const double base = double(s.lastRaiseTo);
        const int capMul = preflopBandCapMul();
        for (double k : kMul) {
            // R65：已有人加注时把再加注尺寸封顶（P2 实测 10% 的加注 >=30BB）。
            if (capMul > 0 && s.numRaises >= 1 && k > double(capMul)) break;
            if (m >= kMaxSizes) break;
            push(static_cast<int>(std::llround(base * k)));
        }
    }
```

- `capMul = 4` ⇒ 3-bet 上限 = 4× 开牌额（2.5BB 开 → 10BB 封顶），4-bet 上限 = 40BB。
- **全下槽（`kSlotAllIn`）保留**：不是「禁止全下」，只是「不让 60× 的中间尺寸带存在」。
  若 pilot 显示全下槽变成新的 100BB 出口（gate ① 的 >100BB 占比不降），再加
  `legalMoves()`（第 264 行）的第二种守卫：`capMul>0 && s.street==ST_PREFLOP && s.numRaises>=1`
  时不生成 all-in 槽。**第一次 pilot 不加这一步**（单变量原则）。

### A3 `src/main.cpp`（五处解析 + 帮助文本）

在 `train`、`match`、`eval`、`slumbot`、`policy-stats` 五个子命令各自解析 `--max-raises`/`--ah-net`
的位置附近，统一加一行（参数默认 0 = 行为完全不变）：

```cpp
    texas::setPreflopBandCapMul(argInt(argc, argv, "--preflop-band-cap-mul", 0));
```

帮助文本（`src/main.cpp:220` 一带）加：

```
  --preflop-band-cap-mul N  翻前有加注时再加注尺寸带封顶在 N×上次加注额（0=关，建议 4）
```

### A4 `policy-stats` 补两件事（gate ① 的唯一低成本量具）

现状（`src/main.cpp:2239-2247`）：`cmdPolicyStats` 只建 LSTM 的 `ModelConfig`（**没有 `mc.ahNet`**），
所以它现在**装不上 ah-net 检查点**，也无法给出门 used 的「我方翻前加注额分档」。

1. `mc.ahNet = hasFlag(argc, argv, "--ah-net");`（否则 ahNet 检查点会被 `nn.cpp:192` 的守卫拒掉）。
2. 在既有 `Cnt` 之外加一个翻前加注额直方图，按 **≤3 / 3–10 / 10–30 / 30–100 / >100 BB** 五档计数
   （金额 / 100 筹码 = BB），并在 `show("SB 翻前开牌"...)` 旁边打印。~15 行。

这是 pilot 闸门 ①（「翻前加注 ≥30BB 占比」）的唯一零外部机时量具；不补它就只能靠外部 1,500 手测，
既慢又占通道。

### A5 三个必须遵守的执行约束

1. **必须从零重训（不能 `--resume` R63 检查点）**：封顶后尺寸带数量变少，
   `slotOfSize(i)` 的语义随之前移，旧权重的高槽含义会错位。
2. **五个入口同口径**：`train` / `match` / `eval` / `slumbot` / `policy-stats` 都要带同一个
   `--preflop-band-cap-mul 4`，否则门与被评策略打的不是同一棵动作树（R32 的教训：口径不同则读数无效）。
3. **不要覆盖 `build/perfecttexas`**：三臂链条每段都会重新 exec 它。新二进制造到
   `build_r65/perfecttexas`，链条/门脚本显式指过去。

## 2. 改动 B（无代码）：让对手池不再只会弃牌

P2 归因的核心不是尺寸，而是「学成对宽范围摊牌」（大池跟注 = 总亏损 141%）。纯自对弈 + stn2 基线
教不出「对紧范围弃牌」，所以给对手池加两个非弃牌型对手：

```zsh
--solid-prob 0.30 \
--big-pot-opponent /Users/mingming/models/slumbot_bc --big-pot-threshold 2000
```

- `--solid-prob` 是 R47 用过的成熟开关；`--big-pot-opponent` 是 R36 的 Slumbot 克隆（留出 acc 0.729）。
- **未验证项**：两者与 `--ah-net` 同时使用是否被守卫拦住（`src/main.cpp:571–583` 只显式拒了
  teacher/rangeEq/search 系路径）⇒ pilot 前先跑 50 手冒烟（见 runbook 步骤 2）。
  若被拒：退一步只加 `--solid-prob 0.30`（单元变量优先），把克隆对手留到 R66。

## 3. 改动 C（口径）：换掉 P0-3 的选择门

- **主门**：`solid` 与 `rule` 的 **Δ vs stn2**（同种子配对，≥3 组未用过的种子：717171/717172/818181）。
- **第二门**：与**训练中从未出现过的对手**的 H2H —— `slumbot_bc` 克隆（不是 stn2）。
- **禁止**：再用 `H2H vs stn2` 当主门或采纳依据（本方案的立论就是它被外部证伪）。

## 4. 执行命令（脚本已预置，尚未运行）

```zsh
# 1) 打补丁 → 独立构建目录（不碰 build/）
cd /Users/mingming/project/PerfectTexasCPP
cmake -B build_r65 -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$HOME/libtorch
cmake --build build_r65 -j4

# 2) 冒烟（50 手，确认 --ah-net + 新开关同时可用、动作槽数正确）
./build_r65/perfecttexas train --out /tmp/r65_smoke --updates 2 --games 8 \
  --ah-net --preflop-band-cap-mul 4 --solid-prob 0.30 \
  --big-pot-opponent $HOME/models/slumbot_bc --big-pot-threshold 2000 --eval-every 1

# 3) pilot（从零，25M 手 ≈ 390625×64；按实测速换算 wall，目标 3–5h）
./build_r65/perfecttexas train --out $HOME/models/r65_pilot --seed 65001 \
  --updates 61035 --games 512 --workers 6 --threads 1 \
  --ah-net --trinal-clip 3.0 --value-clip --oracle-coef 0.0 \
  --lr 3e-4 --minibatch 128 --entropy 0.01 \
  --preflop-band-cap-mul 4 \
  --solid-prob 0.30 --rule-prob 0.10 --random-prob 0.05 \
  --big-pot-opponent $HOME/models/slumbot_bc --big-pot-threshold 2000 \
  --eval-every 200 --eval-games 512

# 4) 闸门（cpuless，不看 H2H vs stn2）
./build_r65/perfecttexas policy-stats --resume $HOME/models/r65_pilot/best --hands 4000 --ah-net --preflop-band-cap-mul 4
./build_r65/perfecttexas eval --resume $HOME/models/r65_pilot/best --vs solid --hands 4000 --seed 818181 --ah-net --preflop-band-cap-mul 4
./build_r65/perfecttexas eval --resume $HOME/models/r65_pilot/best --vs rule  --hands 4000 --seed 818181 --ah-net --preflop-band-cap-mul 4
./build_r65/perfecttexas match --a $HOME/models/r65_pilot/best --b $HOME/models/slumbot_bc --hands 4000 --seed 717171 --ah-net --preflop-band-cap-mul 4
```

## 5. pilot 闸门（预登记，跑前写死，三项同过才全量）

| # | 判据 | 当前值（C/best） | 门槛 |
|---|---|---|---|
| ① | 我方翻前加注 ≥30BB 的占比（`policy-stats` 或同口径抽样） | 10%（5% >100BB） | **<2%** |
| ② | `solid` 锚点 Δ vs stn2（同种子 818181） | **−552.1** | **≥ −100** |
| ③ | 大池（pot ≥40BB）「面对下注跟注」每手实现值 | **−61.6 BB** | **≥ −30 BB** |

- 三项同过 → 全量（~3 天，390,625 updates）；任一项不过 → 按失败项归因：
  ① 不过 ⇒ 全下槽成了新出口（加 A2 的 all-in 守卫）；
  ② 不过 ⇒ 对手池仍不足（提高 `--solid-prob` 或加权克隆对手）；
  ③ 不过 ⇒ 跟注范围是策略层问题，不是尺度问题（转特征/奖励层，R65 判负）。
- **不看 H2H vs stn2**（口径已废）；pilot 阶段**不占外部通道**。

## 6. 风险与止损

- 从零重训 = 放弃 R63 已训 ~180k updates 的权重复用；但那些权重已被外部判负，复用无意义。
- 若 pilot 三项全不过，路线 A 在本地第二次判负 ⇒ 只剩「云端 4090 全量 + 论文级对手池」或改回路线 C 的工程化，须重新请示。
- 全部改动默认 0（不改行为），现有三臂链条不受影响；`build/` 不动。