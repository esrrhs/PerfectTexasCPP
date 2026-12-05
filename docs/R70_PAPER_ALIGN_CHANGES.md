# R70 改动文档：nb=9 动作空间与 AlphaHoldem 论文严格对齐

> 状态：**P0 已落地并独立复验；12-05 追加「代码级完全对齐」（`--ah-net` = 论文严格模式），
> 见 §4 / §11.3**。训练仍停表（P1 ETA 下界 5.68 年 > 5 年门，等裁决）。
> 实验已全部停止（R66-61k 于 12-05 14:5x 经 `launchctl bootout` + 进程核对，无训练/评测残留）。
> 依据：AlphaHoldem（AAAI-22）原文 `/tmp/alphaholdem.txt` 第 141–211 行；用户 12-05 裁决
> 「先停实验、严格对齐论文」；两项已锁定口径（见 §0.2）。
> 读取顺序：本文 = **改什么/怎么改**；`docs/R70_EXECUTION_PLAN.md` = **按什么顺序跑、什么门禁**。

## 0. 结论先行

### 0.1 为什么必须改

当前代码的动作空间是 19 槽（`fold / check-call / 16 个尺寸带 / all-in`），而
`src/features.cpp:37-53` 的动作张量**早就是论文的 9 列**（`fold/check/call/0.5/0.75/1/1.5/2/allin`）。
两者不是同一套语义：

* 策略头输出 19 维，历史张量却按 9 列编码 ⇒ 网络看到的「合法动作掩码」和实际可采样的
  动作槽不是一一对应；
* 尺寸带内部可落任意金额（`amountInBand`），与论文固定 5 档不一致；
* 旧检查点（R63/R65/R66/R68）全部建立在 19 槽上 ⇒ **动作空间重构后一律作废，从零训练**。

R70 的目标只有一句话：**让动作、张量、网络、PPO、自对弈、训练规模六项与论文逐条对齐，
并把无法对齐的算力项写进偏离登记表，而不是用调参掩盖。**

### 0.2 已锁定的两项裁决

1. **动作空间 nb=9**：`fold / check / call / all-in` 四槽分开 + 5 档加注
   **0.5 / 0.75 / 1 / 1.5 / 2 倍底池**；删除 16 尺寸带与 R65 的 25BB 封顶。
2. **规模**：本机硬跑论文规模（8.6M 参数、50k iterations、≈2.7B 手），接受 1–3 年；
   不期待阶段性能结果，但每轮必须有可核对的健康读数与账本。

## 1. 动作空间：`include/texas/hu.hpp` + `src/hu.cpp`

### 1.1 常量与槽位（hu.hpp 第 37–71 行）

改为：

```cpp
// 论文 nb=9：fold / check / call / 5 档加注 / all-in。
constexpr int kMaxSizes = 5;
constexpr int kNumActions = 9;

constexpr int kSlotFold   = 0;
constexpr int kSlotCheck  = 1;
constexpr int kSlotCall   = 2;
constexpr int kSlotSize0  = 3;   // 3..7 = 0.5/0.75/1/1.5/2 倍底池
constexpr int kSlotAllIn  = 8;

inline int slotOfSize(int i) { return kSlotSize0 + i; }
inline bool isCheckCallSlot(int slot) { return slot == kSlotCheck || slot == kSlotCall; }
// 0 = fold, 1 = check/call, 2 = raise/all-in；替换全项目 9 处三元表达式。
inline int slotKind3(int slot) {
    return slot == kSlotFold ? 0 : (isCheckCallSlot(slot) ? 1 : 2);
}
```

约束：`kSlotAllIn == kNumActions - 1`，且槽位号与 `features.cpp` 的 9 列动作张量
**列号完全一致**（fold=0, check=1, call=2, sizes=3..7, allin=8）。

### 1.2 删除尺寸带切分（hu.cpp 第 20–80 行）

删除 `bandEdges()` 及 `g_preflopBandCapMul` / `g_preflopBandMaxBB` 两个全局量；
同时删除 hu.hpp 第 125/130 行的四个声明、main.cpp 第 221/223 行帮助文本与
第 8051–8052 行解析。**R65 的 `--preflop-band-cap-mul` / `--preflop-band-max-bb` 不再存在**
（固定 5 档下它们无意义；静默保留会让旧脚本「看起来生效」）。

替换为固定档生成函数：

```cpp
// 论文 5 档：raiseTo = callTo + round(f * (pot + need))，f ∈ {0.5,0.75,1,1.5,2}。
// 采用标准 NLHE 的 "pot-sized raise" 口径：跟注额 + f×(底池+跟注额)，
// 与 Figure 3 的 "bet pot" 语义一致（翻前开牌 pot = 3BB）。
// 低于 minRaiseTo 的档非法（跳过）；>= maxRaiseTo 的档交给 all-in 槽。
int paperRaiseTos(const HUState& s, int p, int* out) {
    const int need = toCall(s, p);
    const int callTo = int(s.contrib[p]) + need;
    const int lo = minRaiseTo(s, p);
    const int hi = maxRaiseTo(s, p);
    static constexpr double kF[5] = {0.5, 0.75, 1.0, 1.5, 2.0};
    const double unit = double(s.pot()) + double(need);
    int m = 0;
    for (double f : kF) {
        const int to = callTo + static_cast<int>(std::llround(f * unit));
        if (to < lo) continue;
        if (to >= hi) continue;
        out[m++] = to;
    }
    return m;
}
```

### 1.3 `legalMoves()`（hu.cpp 第 240–294 行）

改成：

```
need > 0 : 发 kSlotFold + kSlotCall(kind=MK_CALL, to=callTo)
need == 0: 只发 kSlotCheck(kind=MK_CHECK, to=contrib[p])   // 不再发 kSlotFold
可加注时 : 发 m 个 kSlotSizeN，每个 toHi = mv.to（单点，不再有带）
          再发 kSlotAllIn(kind=MK_ALLIN, to=toHi=maxTo)
```

`LegalMove.toHi` 字段保留，但对尺寸槽恒等于 `to`。这样全项目 30 余处
`amountInBand(mv.to, lm[i].toHi, u)` 因为 `hi <= lo` 自动退化为恒等，
**不需要改动调用点**；后续可单独清理。

`kMaxHist=64`、`amountInBand()`、`makeRaise()`、`canRaiseTo()` 均不改。

## 2. 41 处 `kSlotCheckCall` 引用：全链路语义修复

统计（`grep -c`，9 文件 41 处）：

| 文件 | 处数 | 处理方式 |
|---|---:|---|
| `src/main.cpp` | 11 | 匹配改 `isCheckCallSlot`；kind 映射改 `slotKind3`；标签按 `MK_CHECK/MK_CALL` 分流 |
| `src/rollout.cpp` | 18 | 全部 `checkCall` lambda / `slotOfMove` / kind 映射 |
| `tests/test_main.cpp` | 6 | 改 `isCheckCallSlot`，并按 §6 重写尺寸断言 |
| `src/blueprint.cpp` | 1 | `AB_CHECK_CALL` 依局面发 check 或 call |
| `src/slumbot.cpp` | 1 | 找 check/call 的循环 |
| `src/turncfr.cpp` | 1 | 同上 |
| `src/rivercfr.cpp` | 1 | 同上 |
| `src/hu.cpp` | 1 | `legalMoves` 发槽 |
| `include/texas/hu.hpp` | 1 | 槽位定义本身 |

三类典型替换：

```cpp
// A. 找 check/call 动作（rollout 的 checkCall lambda、slumbot/turncfr/rivercfr/tests）
if (isCheckCallSlot(lm[i].slot)) { ... }

// B. 动作类型三元式（rollout.cpp:663/871/940、main.cpp:7637）
const int kind = slotKind3(last.slot);

// C. 行为克隆标签（main.cpp:4880）
label = (m.kind == MK_CHECK) ? kSlotCheck : kSlotCall;
```

`main.cpp` 另需注意：

* 1933/1947 打印：`isCheckCallSlot` 时按 `mv.kind` 打印 `check` 或 `call`；
* 3795/4037/4091/4108：统计「过牌/跟注」概率时两槽都算；
* 5008–5011 标签分布：`check` 与 `call` 分列或合并为 `check+call`（打印文案同步）；
* 5090 `grp()`：`if (isCheckCallSlot(a)) return 1;`
* 7547 `last.slot >= kSlotSize0` 语义不变（3..7 为尺寸；allin 仍算 bet）。

`blueprint.cpp:220` 的抽象动作表没有局面参数时无法区分 check/call，
`abstractToSlots()` 已有 `s`，应改为 `slot = (toCall(s, s.toAct) > 0) ? kSlotCall : kSlotCheck`。

## 3. 动作张量与动作槽同源：`src/features.cpp`

现状：`actOptionOf()` 用 `delta / potBefore` 最近邻映射 5 档；而 §1.2 的新动作是
`delta = need + f×(pot+need)`。两者在「面对下注加注」时不一致（例如翻前 pot=150、
need=50、f=1：新动作 delta=200，旧编码 200/150=1.33 → 落到 1.5 档）。

修复（保证历史编码 = 策略槽）：

1. `HistEntry` 增加 `int16_t needBefore = 0;`（仅内存，不序列化）；
2. `applyMove()` 在改 `contrib` 之前取 `needBefore = toCall(s, p)`，传给 `pushHist()`；
3. `actOptionOf(MoveKind, delta, potBefore, allin)` 增加 `needBefore` 参数：
   加注档位用 `ratio = (delta - needBefore) / (potBefore + needBefore)`，
   再对 `{0.5,0.75,1,1.5,2}` 取最近邻。全下仍固定 8。
4. `features.cpp:127-145` 的当前合法掩码已经按 `MK_CHECK→1 / MK_CALL→2` 写，
   保持不动；重构后它与槽位号逐位一致。

这样 `slot i`、动作张量第 `i` 列、`legalMoves` 的第 `i` 槽三者同义，不再靠两套映射。

## 4. 网络规模 8.6M

论文：8.6M = **1.8M Conv + 6.8M FC**。当前默认 16/32/64 + hidden 256 ≈ **0.55M**。

R70（12-05 代码级完全对齐后）：`--ah-net` 即**论文严格模式**——actor 只吃两条
ConvNet 的展平输出 + 动作特征，不再拼 388 维手工 node；aux / opp / rng 共 10 个
Linear 与 3 条残差支路**不注册、不参与前向、不计入参数量**。critic 同样只读
ConvNet 输出，108 维开天眼 extra 由 rollout 置零。旧 LSTM 路径完整保留。

选定配置（解析式校准，误差 **+0.02%**）：

```
--ah-net --conv-w1 96 --conv-w2 192 --conv-w3 384 --hidden 1019
```

| 部分 | 计算 | 参数量 |
|---|---|---:|
| Card Conv1/2/3 | 6→96→192→384 | 835,296 |
| Act Conv1/2/3 | 24→96→192→384 | 850,848 |
| Conv 小计 | | **1,686,144**（论文 1.8M） |
| FC 主干 l1..l4+head | 2704→1019→1019→1019→2038→1 | 6,915,954 |
| FC 小计 | | **6,915,954**（论文 6.8M） |
| **Actor 合计** | | **8,602,098 ≈ 8.60M** |

> jointDim = Conv 展平 (384×1×4 + 384×1×3 = 2688) + 动作特征 16 = **2704**。
> 12-05 前是 3092（含 388 维 node），FC 里另有 790,405 个不参与有效训练的辅助头
> 参数，合计 8,629,814。删掉论文外结构后把容量挪回主干（hidden 912→1019），
> **8,602,098 个参数全部参与前向与梯度，无注水参数**。

落地方式：

* **不改 `ModelConfig` 全局默认**（否则旧 LSTM 命令全部变形）；
* 训练/评测脚本显式传上面 5 个参数；
* `eval` / `match` / `slumbot` 的 `--conv-w1/2/3` 解析已在 P0 补齐；
* 训练启动日志打印 `actor params: 8602098`，作为「确实是论文规模」的硬证据；
* `tests/test_main.cpp::testPaperStrict()` 断言参数量 == 8,602,098、无 aux/opp/rng
  参数、且前向对 `node` / `rangeEq` 完全不敏感。

> 偏离：critic 与 actor 参数独立，训练期总参数 ≈2×；论文未说明 critic 是否共享主干，
> 此项登记为偏离，不擅自改结构。

## 5. PPO 超参（`include/texas/ppo.hpp` + 训练命令）

| 项 | 论文 | 当前 | R70 动作 |
|---|---|---|---|
| 折扣 γ | **0.999** | `1.0` | 改默认值为 `0.999f`（ppo.hpp:33） |
| GAE λ | 0.95 | 0.95 | 不变 |
| clip ε | 0.2 | 0.2 | 不变 |
| Trinal δ1 | **3** | 默认 0（关） | 训练命令加 `--trinal-clip 3` |
| 价值截断 δ2/δ3 | 双方已投入筹码 0..20,000 | `--value-clip`，实现为 `clamp(R, −我方, +对方)` | 训练命令加 `--value-clip`（实现已核对，无需改） |
| Adam lr | **3e-4** | 默认 1e-3 | 命令加 `--lr 3e-4` |
| 熵奖励 | 论文未提 | 默认 0.01 | 命令加 `--entropy 0`（不在论文损失里） |
| minibatch | 2048/GPU，总 16,384 | CPU 128 | 单机取 `--minibatch 512`，登记为算力偏离 |

## 6. K-Best Self-Play（论文 Algorithm 2）

现状：历史池 = `recent(8) + archive(16)`；PFSP 权重；主门依赖 `champion`（best metric）
与脚本对手（solid/rule/random）。论文：**历史版本池按 ELO 选 K 个最优，主智能体只与
这 K 个采样；池中不含脚本机器人**。

改动：

1. `Snapshot` 增加 `double elo = 1500.0;`，历史池增加 `std::vector<double> elo` 与
   `std::vector<int> bestIdx`（按 ELO 降序的前 K 个）。
2. `--league-auto` 的循环赛改为**全池 round-robin**（主策略 + 所有快照）：
   每对 `--league-rr-hands` 手（默认 200，配对发牌），按标准 Elo（K=16，scale=400）
   更新双方分数。池 24 个成员 ≈ 276 对 × 200 手 ≈ 5.5 万手/次，按当前吞吐约 4 分钟。
3. 对手抽样改为：`--k-best K`（默认 8）内按 Elo **均匀**抽（论文未给权重；PFSP 关闭）。
   纯自对局占比 `--historical-prob` 之外的部分由当前策略补齐。
4. 训练期**不再采样脚本对手**：`--rule-prob 0 --random-prob 0 --solid-prob 0
   --champion-prob 0 --extra-opponent-prob 0`。solid/rule/random 仅保留在
   `match`/验收脚本里做机制锚点，**不参与训练、不做模型选择**。
5. `--champion-prob` 通路保留但 R70 关闭（论文无 champion 概念）。

## 7. 训练规模与吞吐

论文：50,000 iterations；每 iteration 8×128×128 = 131,072 样本；总 6.5B 样本 ≈ 2.7B 手；
8×Titan V 3 天。

R70 命令（示例，脚本封装）：

```
perfecttexas train --ah-net --shared-actor \
  --hidden 1019 --conv-w1 96 --conv-w2 192 --conv-w3 384 \
  --lr 3e-4 --clip 0.2 --trinal-clip 3 --value-clip --entropy 0 \
  --minibatch 512 --games 54000 \
  --updates 50000 --workers 6 \
  --league-auto --k-best 8 --league-rr-hands 200 \
  --historical-prob 1.0 --rule-prob 0 --random-prob 0 --solid-prob 0 \
  --out ~/models/r70_paper
```

* `--ah-net` 自动启用**论文严格模式**（代码级强制，命令行不可覆盖）：只有 γ-return
  的游戏奖励、损失只有 `Ltcp + Ltcv`、critic 不吃开天眼 extra、训练池只有 K-Best
  历史版本、每局只保留主智能体座位样本。详见 §11.3。
* `--games 54000` × 50,000 ≈ **2.7B 手**；50 手冒烟实测 **2.08 samples/hand**
  ⇒ 约 **112,320 samples/iter**，论文 131,072（−14.3%）。手数严格对齐，样本量
  差来自策略本身每手决策数，登记在 §11，不通过增减手数掩盖。
* 本机 ~250 手/秒（小网络实测）→ 2.7B ≈ **125 天**；8.6M 网络在 CPU 上采样更慢，
  实际可能在 **1–3 年**。这是已知且经用户接受的代价，**不通过缩小网络/减少手数绕过**。
* P1 阶段必须先实测 100 updates 的 `hands/s` 与 `upd/s`，把 ETA 写进账本再开长跑。

## 8. 测试改动（`tests/test_main.cpp`）

必须重写/新增：

1. 第 1354–1379 行「带首尾相接」→ 改为：每个尺寸槽 `to == toHi`；严格单调；
   全部 `>= minRaiseTo` 且 `< maxRaiseTo`；尺寸槽数 `<= kMaxSizes`；all-in 槽
   `to == toHi == maxRaiseTo`。
2. 第 1381–1399 行「可达金额连续」→ 删除连续性断言；改为「可达金额恰为固定档位集合」，
   并验证翻前首个决策 = `{200,250,300,400,500}`（pot=150, need=50, callTo=100）。
3. 第 1401–1420 行 `amountInBand`：保留单调性测试，新增 `lo==hi` 恒等断言。
4. 新增：
   * `need>0` 时 `fold/call` 同时出现，`need==0` 时只有 `check`、无 `fold/check-call` 双发；
   * 9 个槽位号与 `features.cpp` 的 option 编号逐位相等（构造 `LegalMove` 断言）；
   * 历史动作张量编码：翻前「pot raise」写入第 5 列（3+2），而不是 1.5 档；
   * 41 处引用的编译级回归（`isCheckCallSlot` 覆盖 check 与 call）。
5. 第 150/165/205/345 行的 `kSlotCheckCall` 查找改为 `isCheckCallSlot`。

## 9. 产物与兼容性

* **旧检查点全部作废**：动作空间 19→9、槽位 1→1/2 拆分，权重形状与语义都不兼容。
  `build/`、`build_r65/`、`build_r66/`、`build_r68/` 保留仅作审计，不参与 R70。
* 新建 `build_r70/` 独立构建；不改动旧 build 目录。
* `--resume` 旧 ahNet 检查点必须在启动时**显式拒绝并说明动作空间不兼容**，
  而不是加载后输出垃圾策略（在 `mc.ahNet && resume` 守卫里加 `kNumActions` 版本探针，
  例如检查 `head` 的输入维/输出维是否为 9）。

## 10. 验收清单（P0，全过才允许开训）

- [ ] `cmake --build build_r70 -j` 零错误；
- [ ] `build_r70/perfecttexas_tests` 全绿（含 §8 新断言）；
- [ ] `--help` 中已无 `--preflop-band-*`；
- [ ] 50 手冒烟（论文网络）启动日志打印 `actor params: 8629814`；
- [ ] 冒烟日志中 `gamma=0.999`、`trinalDelta1=3`、`valueClip=1`、`entropy=0`、`lr=3e-4`；
- [ ] `policy-stats` 输出的 9 槽直方图包含 check 与 call 两列；
- [ ] 单测覆盖翻前 5 档金额 `{200,250,300,400,500}`；
- [ ] 所有旧脚本中的 16 带/`--preflop-band-*` 参数已删除或报错。

## 11. 偏离登记表（必须随代码一起提交）

| 项 | 论文 | R70 本机 | 理由 / 处置 |
|---|---|---|---|
| 硬件 | 8×Titan V + 64 核 | 单机 CPU（10 核） | 用户裁决本机硬跑；P1 ETA 5.68 年已停表待裁决 |
| 网络 | 8.6M（1.8M Conv + 6.8M FC） | **8,602,098 = 1,686,144 Conv + 6,915,954 FC，全部有效参与** | 12-05 删辅助头 / 手工 node 后重新校准，误差 +0.02% |
| critic | 未说明 | actor 独立 critic，总参 ≈2× | 不改结构，登记 |
| minibatch | 2048/GPU，总 16384 | 512 | CPU 内存/吞吐；只影响更新节奏 |
| 熵奖励 | 未提 | 0 | 严格按论文损失；不为稳定偷偷加 |
| 五档公式 | 正文未给 | `callTo + f×(pot+need)` | 标准 pot-sized raise 口径；张量编码同步 |
| K-Best 抽样 | Elo 前 K | Elo 前 K，均匀采样 | 论文未给抽样权重；PFSP 关闭 |
| 对手池 | 仅历史版本 | `historicalProb=1.0`；首轮池空时退化为当前策略自对局 | 严格模式代码级强制；脚本对手全 0 |
| 总样本 | 6.5B samples / 2.7B 手 | 手数同；≈112,320 samples/iter（−14.3%） | 手数锁定不改；每局只收主座位，样本量由 1.8× 降到 0.86× |
| 训练奖励 | 只有 game reward | 严格模式强制 `oracleReward=false`；损失只有 Ltcp+Ltcv | 12-05 代码级修复（§11.3） |
| actor 输入 | card/act 张量，无 handcrafted features | 只吃两 ConvNet 输出 + 动作特征；388 维 node 被忽略 | 12-05 代码级修复（§11.3） |
| critic 输入 | 论文未说明 | 只读 ConvNet 输出；108 维开天眼 extra 置零 | 12-05 代码级修复（§11.3） |
| 辅助头 / 残差支路 | 无 | 严格模式不注册 10 个 Linear，logits 只有主干 | 12-05 代码级修复（§11.3） |
| PPO epochs | 未给 | 4 | 论文未说明，登记 |
| Trinal-Clip policy 公式 | 式 (3)：`clip(r, clip(r, 1−ε, 1+ε), δ1)·Â`，**对所有样本**做嵌套 clip | 仅 `Â<0` 样本用 `max(min(r·Â, clip(r,1−ε,1+ε)·Â), clip(r,1−ε,δ1)·Â)`；`Â≥0` 仍是标准 PPO min（上界 1+ε），`trinalDelta1=0` 时整段不启用 | **12-06 试过式 (3) 字面实现后回滚**：对全部样本放宽到 δ1 时，54,000 手的第一个 update 的 kl 从 2e-03 爆到 **1.6e+01**，第 2 个 update 起策略坍缩成「永远全下」（sd%→100%、jam%→50%、fold%→0、entropy→0、pgLoss→0，完全冻结）⇒ 回滚到负优势分支，`testTrinalClipFormula` 锁定（r=5、Â=+1 ⇒ 1.2；r=5、Â=−1 ⇒ −3.0）。**此差异重新登记为偏离** |
| 评测 | vs Slumbot 200k 手 +111.56 mbb/h | 外部通道 ~1,160 手/小时 | 200k 手 ≈7.2 天，P4 按通道能力执行 |

### 11.1 R70 P0 实施中登记的实现差异（**不改变论文超参**）

P0 已按 §1–§6、§8、§9 落地，以下 5 处**实现方式**与本文字面描述不同，登记备查；
**没有一处偏离论文的配方**（lr/clip/γ/λ/δ/网络尺寸/熵/样本规模一律按论文）。

| 项 | 本文档的描述 | P0 实际实现 | 理由 |
|---|---|---|---|
| 动作空间版本探针（§9） | 「在 `mc.ahNet && resume` 守卫里加 `kNumActions` 版本探针，例如检查 `head` 的输入维/输出维是否为 9」 | 19→9 只改 `kNumActions`（logits 的**列数**），**任何参数张量形状都没变**（`head` 是 `Linear(hidden·2→1)`）⇒ 靠权重形状根本探不出来。改为：存盘写 `meta.txt`（`action_space=9`），加载前核对，不过就**显式拒绝**（错误信息含「动作空间不兼容」） | 权重形状对 9/19 槽完全相同，旧检查点会被「严格加载成功」并静默产出垃圾策略 |
| 旧检查点拒绝范围（§9） | 只要求 `train --resume` 拒绝 | 探针放在 `loadModels`/`loadActors` **统一守卫** ⇒ `eval`/`match`/`slumbot`/`policy-stats` 也一并拒绝旧检查点 | 旧检查点在新代码里能加载成功，不拦就是静默垃圾策略 |
| 论文命令里的 `--historical-prob`（§7） | 命令写 `--historical-prob 0.9`，代码里该量历史上叫 `--league` | 新增 `--historical-prob` 为**正式名**，`--league` 保留为别名（两者同一个量） | 让 §7 的命令可逐字执行，不改历史脚本语义 |
| `policy-stats` 的 9 槽直方图（§10） | 「`policy-stats` 输出的 9 槽直方图包含 check 与 call 两列」 | 原 `policy-stats` 只有 fold/call/raise 聚合，**没有槽级直方图** ⇒ 新增一行 9 槽分布（`slotOfMove` 逐决策计槽） | 门禁要的就是这条读数，没有它无法核对「check 与 call 分列」 |
| 5 档在 min-raise 裁剪下的可用档数（§8） | 「加注金额只出现 5 个固定档（日志抽样 1,000 手，允许被 min-raise 裁掉的档缺失）」 | 实现照此：低于 `minRaiseTo` 的档直接跳过，**实际发出的档数 ≤ 5** | 与 §8 的测试口径一致，非偏离 |

### 11.2 12-05 17:3x 复核补登记（**未改任何配方**）

现场逐条核对论文原文 `/tmp/alphaholdem.txt`（第 149 / 153–165 / 189–195 行）与 `src/` 实现，
发现下列 3 项偏离此前未进 §11，按「偏离必须登记」补录；**本轮未改代码、未改训练命令、未启动训练**。

| 项 | 论文 | R70 当前 | 证据 | 待裁决 |
|---|---|---|---|---|
| 训练奖励（reward shaping） | 只有 γ-return 的 `r(s,a)`，损失 = `Ltcp + Ltcv`（第 155–163 行） | 每决策额外加 `0.05 × (φ − φ_prev)`，**φ 用对手底牌的开天眼 equity** 做 potential-based shaping；§7 命令未带 `--no-oracle`，默认开 | `src/rollout.cpp:3213-3217`、`src/main.cpp:998-1000`；冒烟回显 `oracle=0.05` | 是否加 `--no-oracle` 严格回到论文奖励（改训练信号，需用户裁决）；与 §5「熵奖励清零」的处理口径不一致 |
| 辅助头参数 | 8.6M 为实际参与训练的参数 | `auxEquityCoef=0` / `oppModelCoef=0`（默认），辅助头 **790,405 参数无梯度、不更新**，却计入 8.63M ⇒ 有效训练参数 ≈ 7,839,409（比论文少 8.8%） | `src/learner.cpp:366/381/662/677`、`src/main.cpp:783-784`；§4 参数表「辅助头 790,405」 | 是否把 8.63M 改注为「含未启用辅助头」，或启用辅助损失（改配方，需裁决） |
| 单 iteration 样本量 | 8 MPI × 128 env × 128 step = **131,072 samples/iter**（第 195 行） | `--games 54000` × 实测 4.34 决策/手 ≈ **234,000 决策/iter ≈ 1.8×**；手数 2.7B 对齐，但决策样本约 11.7B ≠ 论文 6.5B | §7 自述「差异按实测决策/手记录」，P1 停表未及记录；`policy-stats` 400 手 n=1736 | §11「总样本 = 同」表述不精确，应为「手数同、决策样本 1.8×」 |

> 另：PPO `epochs=4`（`src/main.cpp:768`）论文未给，属「论文未说明」类实现细节，一并记录。
> **状态性事实**：P1 因 ETA 5.68 年 > 5 年门停表、**0 个完整 update 跑过** ⇒ 上述对齐目前只有
> 编译 / 单测 / 启动日志 / 50 手冒烟层面的证据，P2 的 7 项训练期结构检查一项未做，**不能称「完全匹配」**。

> **12-05 后续**：§11.2 的 3 项偏离已由 §11.3 的代码级改动全部修复；本段保留为
> 发现时的原始记录，不删改。

### 11.3 12-05 代码级完全对齐（`--ah-net` = 论文严格模式）

用户裁决「修改代码，完全对齐」后，逐条核对论文原文（第 75 / 149 / 153–165 /
189–195 行）与 `src/` 实现，锁定 6 项论文硬判据偏离并**全部在代码里修掉**。
严格模式由 `train --ah-net` 自动启用，**代码级强制，命令行不可覆盖**；旧 LSTM
路径（R65/R66/R68 未提交改动、旧检查点）逐位不受影响。

| # | 论文硬判据 | 修复前 | 修复后（代码位置） |
|---|---|---|---|
| 1 | 第 75 行「the only force ... is the game reward」；损失只有 `Ltcp + Ltcv` | `oracle=0.05` 开天眼 potential shaping；teacher / rule / foldAux / expert / anchor 可被命令行打开 | `src/main.cpp` 严格模式块统一强制 `oracleReward=false`、所有监督系数 0、熵/教师退火端点归零；`src/rollout.cpp` 跳过开局与逐决策的开天眼 equity 计算 |
| 2 | Figure 2：两 ConvNet 参数隔离 + FC 融合，**不编码 handcrafted features** | actor 拼 388 维 node（handStrength / outs / preflopClass…）；3 条残差支路把 eqHat / oppHat / rangeEq 直接加进 logits | `src/nn.cpp` 严格模式 `x = hLast`（只含 Conv 输出），aux 段整体 `if (!ahNet)`；`src/learner.cpp` 严格模式走纯 `forward()` |
| 3 | end-to-end，输入只有牌/动作张量 | rangeEq 是采样对手底牌的组合级后验手工特征，参与打分 | 严格模式不注册 `rngAct1/2`，`rangeEq` 参数被忽略；单测断言改 rangeEq 前后 logits 逐位相同 |
| 4 | 不使用开天眼信息 | critic 默认吃 108 维 extra（对手底牌 + 完美信息胜率） | `criticOracleExtra=false` ⇒ `t.extra` 全零；`CriticImpl` 严格模式只读 Conv 输出 |
| 5 | 8.6M 全部是有效训练参数 | 790,405 个辅助头参数计入 8.63M 却不参与有效训练 | 10 个 Linear 不注册；hidden 912→1019 把容量挪回主干 ⇒ **8,602,098 全活** |
| 6 | K-Best Self-Play「trains only one agent」，131,072 samples/iter | `runBatch` 把**历史快照对手座位**的决策也写进 PPO batch（off-policy 污染 + 样本量 1.8×） | `RolloutConfig::paperStrict` + `GameCtx::learnerSeat`：每局只保留主智能体座位样本；50 手冒烟实测 **2.08 samples/hand** |

**验收读数（12-05，`build_r70/`，0 训练算力）**

| 门禁 | 实测 |
|---|---|
| 编译 | rc=0；仅 3 个既有无关警告（`slumbot.cpp:682`、`main.cpp:7786/8157`） |
| 全量单测 | **49,876 通过 / 0 失败**（新增 `testPaperStrict()` 35 条断言） |
| 50 手冒烟 | rc=0、无 NaN；`actor params: 8602098 \| critic 7655447 \| kNumActions=9` |
| 严格模式回显 | `paper-strict: ON \| reward=game-only gamma-return \| loss=Ltcp+Ltcv \| aux/teacher/rule/anchor/entropy=0 \| scripts=0 \| historical=1.0 \| critic-extra=zeroed \| one learner seat/hand` |
| PPO 回显 | `lr=0.0003 clip=0.2 gamma=0.999 lambda=0.95 trinalDelta1=3 valueClip=1 entropy=0 minibatch=512 epochs=4` |
| 样本量 | `seat0=53 seat1=51 total=104 \| hands=50 \| samples/hand=2.08 \| paper 131072` |
| policy-stats | 9 槽直方图 n=918，check 3.8% / call 15.8% 分列 |
| 旧检查点 | `~/models/r66_shared` → 「动作空间不兼容」显式拒绝 |
| 新检查点 | `/tmp/r70_paper_smoke` → `resumed from …`，`meta.txt=action_space=9` |

**仍未对齐（论文未给参数 / 硬件，登记不粉饰）**：critic 与 actor 参数独立、单 iter 样本量 −14.3%、
单机 CPU 而非 8×Titan V、P1 ETA 下界 5.68 年。**P2 的 7 项训练期结构检查一项未做，
0 个完整 update 跑过；代码层面对齐不等于训练结果对齐。**

> **12-06 更新 ①（已回滚）**：曾按式 (3) 字面对**全部样本**实现
> `clip(r, clip(r,1−ε,1+ε), δ1)·Â`。54,000 手实测立刻崩：第一个 update 的 kl 从
> 2e-03 爆到 **1.6e+01**，第 2 个 update 起策略坍缩成「永远全下」
> （sd%→100%、jam%→50%、fold%→0、entropy→0、pgLoss→0）⇒ **已回滚到仅负优势放宽**。
> 结论：式 (3) 字面形式在 8.6M 网络 + minibatch 2048 下不可直接使用，论文必然另有
> 未写出的稳定机制（KL 约束 / warmup / 更小有效步长）。该项**重新登记为偏离**。
>
> **12-06 更新 ②（用户裁决）**：**训练侧超参不再要求严格对齐论文**——原话「训练可以不严格
> 和论文一样，参数一样模型一样就行」。⇒ **模型结构与参数量严格不变**（actor 8,602,098、
> 9 槽、hidden 1,019、conv 96/192/384、Trinal-Clip δ1=3、γ=0.999、lr 3e-4、clip 0.2），
> 但 `--minibatch`、`--epochs`、`--device`、`--workers` 等训练细节可按实测吞吐调整。
> 依据：本机单机 CPU 与论文 8×Titan V 的吞吐差约 860×，硬守 minibatch 512 / epochs 4
> 只能换来 7 年 ETA；**模型不变的前提下，训练细节属工程选择，不是算法偏离**。

> **根本限制**：论文没有给出网络 FC 的层数/宽度、5 档加注的具体公式、K 的取值、
> critic 结构、PPO epochs 与评测实现的全部细节 ⇒ 这些项**无法被证明「完全一致」**，
> 只能按「论文写明的部分逐条对齐 + 其余登记为诠释/偏离」处理。

## 12. 不做的事

* 不折不扣重写推理引擎（`applyMove/payoff/权益` 已与 ACPC 规则一致）；
* 不保留 16 带兼容层、不写「旧槽位映射到新槽位」的桥（会掩盖语义错误）；
* 不因为训练不稳就改 lr/clip/熵/网络尺寸——只允许修 bug 恢复论文规格；
* 不在 R70 期间并行跑任何旧配方臂（10 核全部给 R70 采样）。
