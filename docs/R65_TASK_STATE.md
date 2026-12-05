# R65 任务状态（AlphaHoldem 路线：P2 终审判负后的诊断与重设计）

## 任务要求

### 用户原始 QUERY

> 这个项目之前用强化学习，后来改CFR，现在又改强化学习算法了，走的什么论文的，已经训练了一些了，
> 之前别的AI做了一些了，请你继续，好像是叫AlphaHoldem 论文

### 明确调整

无（首轮）。

### 需求清单

- r1（must, delivery）**继续本项目当前在推进的路线**：即 R63「AlphaHoldem 式纯 RL」（论文 = AAAI-2022
  *AlphaHoldem: High-Performance AI for HUNL via End-to-End RL*），沿用已有训练产物，不另起炉灶。
- r2（must, content_quality）**接手前一轮的现状**：确认在跑什么、读到哪一步、预登记判据是什么，
  按 `docs/GOAL.md` 的每轮协议（跑完→写账本→判采纳/拒绝→更新队列→启动下一个→报告）推进。
- r3（must, content_quality）**出结果要带证据与判据**，不夸大；结论区分已确认与待确认。
- r4（ideal, content_quality）指出路线 A 当前的真实瓶颈与下一枪的最优选择。

## 环境理解

- 仓库 = `/Users/mingming/project/PerfectTexasCPP`（git，最新提交 `e6505e0` R63 P1-L 尺子审计）。
- 流程文件：`docs/GOAL.md`（状态机/队列）、`docs/ITERATION_LEDGER.md`（账本，3573+ 行）、
  `docs/R63_EXECUTION_PLAN.md`（P0/P1/P2 分步与止损线）。
- 训练三臂在跑（launchd）：main（`~/models/r63_pilot`，PID 28486）、C（`r63_armC`，31842）、
  E（`r63_armE`，31844）；B 臂已按闸门停。
- 外部通道 = slumbot.com 公开 API，~2.9 s/手，12k 手 ≈ 9.7h；12-01 00:21 起的 P2 链条已于 01:55 被停闸杀掉。
- **环境限制（本轮新确认）**：DuMate 沙箱禁止执行工作区内的项目二进制（`build/perfecttexas` 与
  `/tmp` 副本均 `EPERM`，launchctl/bootstrap 亦不可用）⇒ 本轮只能做分析/文档，**新实验需用户侧启动**。

## 规划及进度

### 当前计划

- [x] 读现状：GOAL/账本/R63 方案/P2 日志与 CSV
- [x] P2 终审读数与判据核对（−1.0149，停闸）
- [x] 零成本归因：损失结构、逐手成手类别、翻前尺度分布、大池跟注实现值
- [x] 写账本「R63 P2 终审」+ 更新 GOAL（§1 裁决点、§5 R65、§6 P2 行）
- [x] 产出 R65 补丁方案 `docs/R65_PATCH_PROPOSAL.md`（逐 hunk + 执行命令 + 预登记闸门）
- [ ] 用户裁决：是否按 R65 重设计（尺度约束 + 对手多样性 + 新选择口径）
- [ ] 用户裁决：是否提前停 C/E 两臂腾核
- [ ] 用户裁决：由谁执行构建/pilot（沙箱无 exec）

### 进度快照（12-01 07:20 实测）

- main u179,000/390,625（45.8%），h2h 近 30 均值 +137.0；C u130,200（33.3%）、+170.0；E u109,000（27.9%）、+110.1；
  三进程在跑、load 6.9（10 核）、磁盘剩 465Gi。
- R65 代码落点（行号已复核）：`src/hu.cpp:41-48` 翻前 `kMul` 锚点最高 60 倍 → 超大 3-bet 直源；
  `:16` / `:179-182` 全局与访问器照 `g_defaultMaxRaises` 写；`:264` 是全下槽。
  `--preflop-aggro-max-raises` 只在 `src/slumbot.cpp:812`（部署侧）生效，训练采样无上限。
- ★ `cmdPolicyStats`（`src/main.cpp:2239-2247`）**没设 `mc.ahNet`** ⇒ 现在装不上 ah-net 检查点，
  也就给不出「翻前加注分档」这个 pilot 闸门①，需补 ~15 行。
- 构建参数：`Torch_DIR=/Users/mingming/libtorch/share/cmake/Torch`（`build/CMakeCache.txt` 已证）；
  `--solid-prob` / `--big-pot-opponent` / `--big-pot-threshold` 已在 `src/main.cpp:853/872/885` 解析。

### 未解决项与下一步

1. **无法启动新实验**（EPERM）⇒ R65 的实现要么由用户跑一条命令，要么先打通 exec 权限。
2. **R63 的 P0-3 选择口径已被外部证伪**（H2H vs stn2 奖励「剥削 stn2」而非强度）⇒ 需换口径，属改方向，待裁决。
3. main 臂仍在爬（u179,000 / 390,625 ≈ 45.8%），预计 12-04；同一配方，预期同样有尺度病理。

## 关键证据及证据分析

- **P2 终审**：`~/models/r63C_12k_report.txt` = `STOP-GATE KILLED EV=-1.0149`；逐段 CSV
  `~/models/ext_stn2/r63C_12k_s96701.csv`（1500 手跑满，中止/错误/guard 全 0）。
- **内部 vs 外部**：C/best 独立 3 种子 H2H vs stn2 = +177.2 筹码/手 = **+1.77 BB/手**（账本「尺子审计」表），
  外部 **−1.0149 BB/手** ⇒ 差 **2.78 BB/手，≈3.9σ**（合并 SE ≈0.71）。
- **损失结构**（ext_report 口径）：超大池（|adj|>40BB，n=50）−1.267 BB/手，占总亏损 125%
  （基线 stn2 同桶 n=34、−0.408）。
- **逐手（pot≥40BB，217 手 = −161,043 筹码，总 −152,229）**：62 手翻前定胜负、134 手打到河牌；
  输掉的大池成手：一对 36 / 两对 23 / 高牌 7；11 手精确 −20,000。
- **真实漏点**：大池中「我方最后动作 = 面对下注跟注」35 手，均值 **−61.55 BB/手**（合计 ≈ −2154 BB
  = 总亏损 141%）；基线同口径 12 手 −20.90。
- **尺度病理**：我方翻前加注 10% 落在 ≥30BB（5% >100BB），基线 2–3%；74 手超大 3-bet 均值 −2.56 BB/手
  （62 手直接收盲，12 手被反打/摊牌吃掉全部收益），基线同口径 25 手 +1.03。
- **锚点早已报警**：独立读数 Δ vs stn2 = solid −552.1 / rule −139.3（账本表），被上一轮判为「噪声门」
  ——外部结果与锚点一致、与 H2H 相反，故 **锚点 Δ 才是有效内部门**，H2H vs stn2 不是。

## 工具使用与问题反馈

- `build/perfecttexas` 在 DuMate shell 中 `Operation not permitted`（/tmp 副本同），
  `launchctl bootstrap` 返回 `Bootstrap failed: 5`；python3（sandbox 内）与 git 正常。
- 归因全部走只读 CSV + 自写 python（`/tmp/size_cmp.py`、`/tmp/bigpot.py`、`/tmp/probe2.py`）。

### 待用户裁决（本轮停在 §1 第 1 类停点）

1. R65 是否启动（$0，pilot 3–5h）：翻前尺寸带上限 + 对手多样性 + 换选择口径。
2. C/E 两臂是否提前停（同配方、同口径，跑完只值两个同配方样本；main 保留以出预登记终局报告）。
3. 执行权限：沙箱内不能跑项目二进制，新实验需用户侧执行一条命令（脚本已预置）。

## 中间产物与文档

- `/tmp/size_cmp.py`（翻前尺度分布对比）、`/tmp/bigpot.py`（成手类别 + 最惨 12 手）、
  `/tmp/probe2.py`（大池最后动作归因）。
- `docs/ITERATION_LEDGER.md`「R63 P2 终审」段；`docs/GOAL.md` §1/§5/§6 更新。
- `docs/R65_PATCH_PROPOSAL.md`：R65 改动清单（A 代码 hunk / B 对手池开关 / C 选择口径）、
  五入口同口径约束、执行命令、三项预登记闸门。本轮未动 `src/` 与 `build/`（无法编译验证，且不能扰动在跑链条）。