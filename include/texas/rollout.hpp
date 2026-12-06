#pragma once

// 自对局采样：一批牌局按座位锁步推进，同一座位所有待决策的牌局做一次批量
// 前向。每个座位一条独立的 transition 流，交给 PPO 的 GAE 用。

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "texas/features.hpp"
#include "texas/hu.hpp"
#include "texas/nn.hpp"

namespace texas {

struct ActionOption {
    int slot = 0;
    Move mv;   // 尺寸带时，mv.to 是带的下端点（抽象动作的锚）
    int hi = 0;  // 尺寸带的上端点；带内任何整数金额合法
    std::array<float, kActionInput> feat{};
};

struct Transition {
    std::array<float, kNodeInput> node{};
    std::array<float, kSeqInput> seq{};
    std::array<float, kExtraInput> extra{};
    // R63 P0-1/P0-2：AlphaHoldem 表征张量（--ah-net 时进双 ConvNet）与价值
    // 截断用的双方整手已投入（起始筹码单位）。旧路径不读，零初始化不影响。
    std::array<float, kCardTensor> cardT{};
    std::array<float, kActTensor> actT{};
    uint16_t legalMask = 0;   // R70：9 位合法动作掩码（ahNet 快速路径免构 actions 向量）
    float contribMe = 0.0f;   // 行动者整手已投入 / kStartingStack
    float contribOpp = 0.0f;  // 对手整手已投入 / kStartingStack
    std::vector<ActionOption> actions;  // 本节点的全部合法动作
    int action = -1;                    // 采样到的 slot
    int gameId = -1;
    bool terminal = false;
    float logp = 0.0f;
    float value = 0.0f;
    float reward = 0.0f;
    float adv = 0.0f;
    float ret = 0.0f;
    // 策略梯度权重（R4）：按决策时底池给优势加权，只影响 PG，不影响 critic。
    // 1.0 = 关闭。大池决策只占样本的百分之几，却贡献几乎全部 EV 方差。
    float potWeight = 1.0f;
    // 脚本教师的反事实动作价值（同牌分支续演，单位 = 起始筹码）。
    // 只有 hasTeacher 为真的样本参与蒸馏损失；索引是 slot，非法 slot 填 0。
    std::array<float, kNumActions> teacherQ{};
    bool hasTeacher = false;
    // 规则教师目标槽位（-1 = 无）。目前用于"河牌大池无人下注 -> 1.5x"，
    // 把外部范围诊断得到的剥削规则蒸馏进策略，而不是长期靠部署 override。
    int ruleSlot = -1;
    // 对手建模头的回归标签：对手当前牌力百分位（handStrength，含听牌折算）。
    // 只在采样时填；评估/部署路径不需要它。
    float oppPct = 0.5f;
    // 动作条件化的 vs-range 胜率：rollout 采样对手底牌、按对手最近一次动作的
    // 策略似然重加权，再算我方在当前牌面的摊牌胜率。组合级计算，网络自己做
    // 不到；作为输入特征喂给范围残差支路。0.5 = 中性（无对手动作 / 关闭）。
    float rangeEq = 0.5f;
};

struct Snapshot {
    nn::Actor actor[2];
    int update = 0;
    // R70：论文 K-Best Self-Play 的 ELO 分（标准 Elo，K=16，scale=400）。
    // 联赛的全池循环赛按配对结果更新它；--k-best K 按它挑前 K 个当对手。
    double elo = 1500.0;
};

// 两级历史池，对应 PerfectDouCPP 的 HistoricalPool：
//
//   recent  —— 最近 N 个快照，滚动淘汰。管"战术演化的最近几步"，
//              让对手还记得自己上一分钟长什么样。
//   archive —— 几何间隔保留的旧快照，永不整体丢弃。管"灾难性遗忘"：
//              只有 recent 时，池子永远只覆盖最近 N 轮，策略一旦跑偏就再也
//              遇不到早期的自己，很容易在同一个坑里反复振荡。
//
// archive 满了不是从头丢，而是**隔一个丢一个**——保留的间隔翻倍，
// 于是越老的快照越稀疏、但永不消失（1,2,4,8,… 的几何间隔）。
struct HistoricalPool {
    std::vector<std::shared_ptr<Snapshot>> recent;
    std::vector<std::shared_ptr<Snapshot>> archive;
    // R63 P0-4（联赛自动化）：与 recent/archive 一一对应的抽样权重（PFSP：
    // 越输给谁越多打谁）。空向量 = 均匀抽样（默认，历史行为逐位不变）。
    // push 会同步维护这两个向量（淘汰/瘦身时权重跟着走，新快照权重 1.0）。
    std::vector<double> recentW;
    std::vector<double> archiveW;
    // R70：全池扁平视图（recent 在前、archive 在后）里的 ELO 分，以及按 ELO
    // 降序的前 K 个成员下标（论文 Algorithm 2 的 K-Best 名单）。
    // elo 是 recent/archive 顺序拼起来的**派生缓存**，由 rebuildElo() 刷新；
    // bestIdx 由 rebuildBest(K) 生成（K<=0 表示不限制）。
    std::vector<double> elo;
    std::vector<int> bestIdx;
    // K-Best 的 K（--k-best）。0 = 不启用名单（此时 bestIdx 为空，抽样退回全池均匀）。
    int bestK = 0;

    bool empty() const { return recent.empty() && archive.empty(); }
    size_t size() const { return recent.size() + archive.size(); }

    // tier: 0 = recent, 1 = archive
    const Snapshot* at(int tier, int index) const;

    // 推入一个新快照并维护两个队列的容量。
    void push(const std::shared_ptr<Snapshot>& snap, int recentCap, int archiveCap);

    // ---- R70：K-Best 全池视图 ----
    // 全池成员数（recent + archive，**不去重**）。
    int total() const { return static_cast<int>(recent.size() + archive.size()); }
    // 扁平下标 -> 成员（0..recent.size()-1 是 recent，之后是 archive）。
    const Snapshot* memberAt(int i) const;
    double eloAt(int i) const;
    // 全池**去重后**的快照列表：recent 与 archive 持有同一批 shared_ptr，
    // 一个快照只能算一个联赛成员（否则它的 ELO 会被写两次、互相覆盖）。
    std::vector<Snapshot*> uniqueMembers() const;
    // 按各成员的 ELO 重建 elo 缓存 + 前 K 名单（K<=0 → 只清空 bestIdx）。
    void rebuildElo();
    void rebuildBest(int K);
};

struct ModelSet {
    nn::Actor actor[2];
    nn::Critic critic[2];
};

// 动作级集成最多叠加的额外模型数（不含主模型）。
constexpr int kMaxEnsemble = 4;

struct RolloutConfig {
    int games = 256;
    uint64_t seed = 20240518ULL;
    // 联赛配比。三个概率都是"**这一局**有一个座位是这类对手"的概率，
    // 另一个座位一定是当前策略（见 collectRollout 的按局分配）。
    float historicalProb = 0.30f;  // 历史快照
    // R63 P0-4（联赛自动化）：抽历史快照时按池内权重（recentW/archiveW）
    // 轮盘抽样（PFSP），而不是均匀。false = 均匀（历史行为不变）。
    bool snapshotWeighted = false;
    float ruleProb = 0.15f;        // 规则机器人
    float randomProb = 0.05f;      // 均匀随机
    float proProb = 0.0f;          // 胜率机器人（风格与规则机器人不同）
    float searchProb = 0.0f;       // 搜索机器人（教师 argmax，风格又不同）
    // 跟注型"稳健"机器人：宽跟注、少诈唬、只用强牌加注。存在的理由是
    // 外部日志显示 Slumbot 的 BB 有 70% 决策是 check/call，而其余脚本对手
    // 都会对加注弃牌——缺了这层压力，策略会学成"3-bet/弃牌 + 翻牌全下注"。
    float solidProb = 0.0f;
    // 「紧全下」机器人：只用顶范围推/接全下，其余过牌/弃牌。外部明细显示
    // 我们的赤字全部来自全下决策（翻前用 K3s/A7o 接 200BB 全下、河牌用
    // 一对跟大注）；联赛里的脚本对手都爱全下诈唬，策略因此学会了宽接。
    // 这个机器人提供反向压力：全下几乎总是强牌，教策略"全下=紧范围"。
    float tightProb = 0.0f;
    // 「陷阱」机器人：强牌在前几条街只跟注/过牌，河牌才发力，且从不弃顶范围。
    // 外部路径分析显示我们的 4-bet/5-bet 常用 pct 0.43~0.66 的牌把底池建到
    // 200BB；这个对手专门"接住"这些牌，逼策略学会控池。
    float trapperProb = 0.0f;
    // 「价值型强对手」机器人：翻前紧凶（只用强牌 3-bet/4-bet，从不 5-bet 诈唬），
    // 翻后只用两对及以上的成牌建大池/加注，弱牌面对大注直接弃。外部 14.3k 手
    // 复盘显示赤字全在 0.4% 的 200BB 全下手，且都是我们自己用中等牌建池；
    // 现有脚本对手（solid 宽跟、trapper 只河牌、spammer 被加注就弃）都不惩罚
    // 建池。这个对手逼策略学会控池。
    float sharkProb = 0.0f;
    // 「小注骚扰」机器人：翻后频繁下注 1/3 池（不看牌力），逼策略学会
    // 防守小注。外部分析：BB 在 300-600 小池面对下注弃了 151 次，
    // 弃牌时中位胜率 0.414 vs 赔率 0.250——系统性地过度弃牌。
    float spammerProb = 0.0f;
    // 「过度下注」机器人：翻后高频 1.5~3 倍池超大尺寸开火（含诈唬），面对
    // 下注也大加注、合理价格宽跟。外部复盘显示策略把"大加注"当坚果（把
    // 葫芦弃给 4 倍加注）又会用 4.5% 胜率的牌超池诈唬，两个方向都要纠正。
    float maniacProb = 0.0f;
    // R13：把 maniac 的「过度下注」限制在翻后，翻前完全用 solid 的动作。
    // R11 失败的主因是 maniac 的宽开/高频反加把翻前节奏带跑（BB 3-bet 从
    // 14.5% 漂到 44.6%）；这里只保留「翻后 1.5~3 倍池混空气」这一条教学信号。
    bool maniacPostflopOnly = false;
    // 「读范围」机器人：跟注/弃牌用**条件胜率**（假设我们的范围 = 当前牌面
    // 上最强 keep 比例的组件），而不是其余脚本的 equityVsRandom。README #107
    // 指出其余脚本全是范围盲的，策略因此把"原始胜率 > 赔率就跟"学成了默认
    // 规则，面对 Slumbot 的价值范围就变成 22% 高牌摊牌。这个对手提供缺失的
    // 范围压力：我们的薄价值下注/宽跟注会被它按范围收紧惩罚。
    float rangerProb = 0.0f;
    // ranger 假设范围里的空气占比（0 = 只含强牌，会过度弃牌、教出乱诈唬；
    // 0.28 ≈ 均衡附近的大注极化比例）。README #108/#109。
    float rangerAir = 0.28f;
    // 「按尺寸弃牌」机器人（模仿 Slumbot 面对下注的尺寸-弃牌曲线）。
    float folderProb = 0.0f;
    // 规则蒸馏：河牌、底池 >= ruleMinPot、无人下注时，给最接近
    // ruleTargetRatio 倍池的加注槽位打标签。
    float ruleMinPot = 0.0f;
    float ruleTargetRatio = 1.5f;
    // 大池专用对手：底池 >= bigPotThreshold 时，对手座位改用 bigPotOpponent
    // （不是换一整局，而是逐决策切换）。用途：把我们赤字最大的"≥20BB 大池"
    // 交给真实成熟 AI 的克隆模型去施压。0 = 关。
    const nn::Actor* bigPotOpponent[2] = {nullptr, nullptr};
    float bigPotThreshold = 0.0f;
    float bigPotTemp = 1.0f;
    // 尖自对局：这一局的对手座位用**当前权重**按 selfSharpTemp 提取动作
    // （部署用 T=0.1）。和"自对局"一样消耗 wSelf 的配额，但对手不留噪声动作。
    float selfSharpProb = 0.0f;
    float selfSharpTemp = 0.1f;
    // 同牌对调：相邻两局用**同一副牌**、两个座位各打一次（只交换底牌，
    // 位置/筹码不变）。牌运成分在成对样本里抵消，降低优势估计的方差。
    bool duplicateDeals = false;
    float archiveProb = 0.30f;     // 抽历史对手时，抽 archive 而不是 recent 的比例
    // R70：论文 K-Best Self-Play（Algorithm 2）。>0 时对手从**ELO 前 K 名**里
    // 均匀抽样（PFSP 权重关闭）。0 = 关（沿用旧的 recent/archive 抽样）。
    int kBest = 0;
    // R70 论文严格模式（由 train --ah-net 自动置位，代码级强制）：
    // 论文「trains only one agent」——每局只有主智能体座位（learnerSeat）
    // 的决策进入经验；对手座位（K-Best 历史快照 / 首轮自对局副本）的
    // transition 一律丢弃。旧配方把两座位都收集，既让历史快照的 off-policy
    // 决策污染 PPO，也让单 iter 样本量约为论文 131,072 的 1.8 倍。
    // 评估 / 旧 LSTM 路径保持 false（两座位都收集，行为逐位不变）。
    bool paperStrict = false;
    // R70 性能优化：
    //   deferCritic=true 时 rollout 跳过逐步骤 critic 前向，改在采样后按大 batch 在设备上
    //   一次性算完所有 learner transition 的 t.value（动作采样从不依赖 t.value）。
    //   rolloutBatch>0 时启用流式活跃牌局池（保持 M 局常驻、打完一局立刻补新局，
    //   避免传统整批同步采样尾段退化到 batch=1）。
    //   mpsMinBatch：小于该批大小的尾段直接走 CPU，避免 MPS kernel 启动与同步固定开销。
    bool deferCritic = false;
    int rolloutBatch = 0;
    int mpsMinBatch = 64;
    bool oracleReward = true;      // 开天眼稠密奖励
    float oracleCoef = 0.05f;
    // R12：对「明显坏弃」加软惩罚（只在训练期、双方底牌已知时算）。
    // 每个弃牌决策扣 coef * max(0, eq - 赔率 - 0.15) * 底池/起始筹码。
    float foldRegretCoef = 0.0f;
    // R17：坏弃的直接监督。eq - 赔率 >= foldAuxMinRegret 的弃牌决策，把
    // 「过牌/跟注」写进 ruleSlot，由 learner 的 CE 项把概率质量压过去。
    // 与 R12 的区别：R12 走优势/回报，R17 直接改策略分布。
    float foldAuxCoef = 0.0f;
    float foldAuxMinRegret = 0.15f;
    // R17c：引导探索。遇到「明显坏弃」时按这个概率把动作在执行层改成过牌/跟注，
    // 让这条动作真正进入轨迹并由真实回报给出优势（不经 CE，不会被优势标准化吸收）。
    float badFoldFixProb = 0.0f;
    // R18：双向监督。R17 的 CE 只把「坏弃」标成跟注，没有反向标签；打开后
    // 把 eq - 赔率 <= -foldAuxMinRegret 的跟注决策标成弃牌，两个方向共用同一个
    // CE（main 把 foldAuxCoef 加进 ruleCoef）。默认 0 = 保持 R17 单向行为。
    float foldAuxTwoWay = 0.0f;
    int equityIters = 32;          // 开天眼胜率的抽样次数
    // 精确势函数胜率（A/B 用）：翻牌也精确枚举 C(45,2)=990 种，翻前用
    // equityIters（--oracle-exact 时默认 512）。转牌/河牌本来就精确。
    bool oracleExact = false;
    // 范围胜率特征（rangeEq）：每个决策点采样的对手底牌组合数。0 = 关闭。
    // >0 时按对手最近一次动作的策略似然做贝叶斯重加权，再算我方 vs 对手
    // 范围的摊牌胜率——这是组合级计算，网络自己无法从标量特征完成。
    int rangeEqSamples = 0;
    // rangeEq 里摊牌胜率的蒙特卡洛次数（转牌/河牌精确枚举，用不到这个）。
    int rangeEqIters = 48;
    // 价值网是否吃"开天眼"特征（对手底牌 + 完美胜率）。默认 true。
    // 关掉之后 critic 只能看到 actor 也看得到的信息，它拟合的是信息集上的
    // 条件期望 E[return | 自己的信息]，函数更平滑、样本效率更高，但方差更大。
    // 两种 baseline 都是合法的（不依赖动作），这是方差 / 泛化的取舍。
    bool criticOracleExtra = true;
    // 脚本教师：对每个决策点枚举合法动作，用同一副牌做分支续演，得到
    // 低方差的动作价值 Q。Q 只用于蒸馏 actor（不进 PPO 优势），见 README。
    bool teacher = false;
    float teacherProb = 1.0f;
    // 只给"决策时底池 >= teacherMinPot"的样本做教师标注（0 = 不限制）。
    // 把蒸馏预算对准大池漏点：教师开天眼，在大池的"是否被 beat"上比
    // 不完全信息的 actor 可靠；小池样本则完全不标，省算力也避免带偏风格。
    float teacherMinPot = 0.0f;       // 每个决策点算教师的概率（控制开销）
    int teacherSamples = 1;         // >1：对隐藏牌（对手底牌 + 未发公共牌）取平均
    int teacherStyles = 3;          // 2~4：紧/标准/松规则，4 再加翻前胜率机器人

    // 大池优势加权指数（R4）。0 = 关闭；>0 时权重 = clamp(底池/1500, 1, 3)^该指数，
    // 只乘在 PPO 的策略梯度上（critic 仍用未加权回报）。
    float potAdvWeight = 0.0f;
    // 风险调整回报（R7）：以起始筹码为单位的回报取 sign(x)*|x|^p，1.0 = 原始筹码（关闭）。
    // <1 会压低大输赢的边际效用，主要用于抑制大池里的高方差跟注/全下。
    float rewardPower = 1.0f;
    float rewardScale = 1.0f / float(kStartingStack);  // 筹码 -> 起始筹码的倍数
    int forceRuleSeat = -1;        // 评估用：强制某个座位打规则机器人
    int forceRandomSeat = -1;      // 评估用：强制某个座位均匀随机
    int forceProSeat = -1;         // 评估用：强制某个座位打"胜率机器人"
    int forceSearchSeat = -1;      // 评估用：强制某个座位打"搜索机器人"（教师 argmax）
    int forceSolidSeat = -1;       // 评估用：强制某个座位打"跟注型稳健机器人"
    int forceRangerSeat = -1;      // 评估用：强制某个座位打"读范围机器人"
    int forceBlufferSeat = -1;     // 评估用：强制某个座位打"翻后大注诈唬者"
    int forceCfrSeat = -1;         // 评估用：强制某个座位打"河牌 CFR 对手"
    int searchSamples = 16;        // 搜索机器人对隐藏牌平均的样本数
    int searchStyles = 3;          // 搜索机器人用的教师续演风格数
    // 评估用：强制某个座位使用任意一个外部 actor（两个检查点对打）。
    const nn::Actor* forceActor = nullptr;
    int forceActorSeat = -1;
    // 动作级集成（评估 / 对打用）：ROLE_LATEST 座位上除 latest.actor[seat] 之外，
    // 再把 ensembleExtra 里的冻结模型各前向一遍，把各自 masked softmax 的**概率**
    // 平均后采样。平均的是概率而不是 logits / 参数：参数平均（soup）要求权重在
    // 同一盆地，概率平均没有这个前提，跨 seed、跨课程训练的模型也能直接合。
    // 只在评估路径生效——训练仍走单模型，PPO 的 logp 与梯度口径不变。
    const nn::Actor* ensembleExtra[2][kMaxEnsemble] = {};
    int ensembleExtraCount[2] = {0, 0};
    // 评估用：动作选择温度与贪心。temp<1 让策略更尖（接近 best response），
    // greedy=true 直接取 argmax。训练永远用 temp=1 + 采样（重要性比值要求
    // 行为策略就是待优化的随机策略）。
    float policyTemp = 1.0f;
    bool policyGreedy = false;
    // 评估用：尺寸带内的金额是否固定取对数中点（不再带内随机）。
    // 策略选的是槽，金额默认在带内对数均匀；固定中点能去掉这部分随机性。
    bool amountMid = false;
    // 部署专用：翻前加注额乘以这个系数（>=1），用来剥削"对大尺寸弃牌率高"
    // 的对手（Slumbot 对 >1.8x 池的加注弃 68~74%）。训练默认 1.0。
    float preflopRaiseMult = 1.0f;
    float forceActorPreflopRaiseMult = 1.0f;
    // 部署专用：后翻牌下注/加注额乘以这个系数（>=1）。外部日志显示
    // Slumbot 对 >1.3x 池的下注弃 67~78%，而纯诈唬只需 56.5% 弃牌率。
    float postflopBetMult = 1.0f;
    float forceActorPostflopBetMult = 1.0f;
    // 对打时对手（forceActor）侧的动作选择温度/贪心。默认与训练一致。
    float forceActorTemp = 1.0f;
    bool forceActorGreedy = false;
    // 评估用：把 ROLE_LATEST 座位换成策略内搜索（见 policySearchMove）。
    // 0 = 关；>0 = 每次决策的隐藏牌样本数。搜索用的策略由 policySearchActors 给出。
    int policySearchSamples = 0;
    int policySearchEquityIters = 8;
    const nn::Actor* policySearchActors[2] = {nullptr, nullptr};
    // 范围条件化搜索：只在河牌生效（别的街没有未发公共牌要重抽，加权会引入
    // 发牌偏差）。>0 = 每次河牌决策的对手底牌样本数，样本按对手最近动作的
    // 似然加权，其余街仍走原策略（runBatch）。
    int rangeSearchSamples = 0;
    // 消融开关：河牌搜索只做一步前瞻、不给对手底牌做后验加权（等价于
    // "只在河牌搜索的均匀样本版"）。用来分离"搜索"与"范围条件化"的贡献。
    bool rangeSearchUniform = false;
    // 鲁棒范围搜索：同一个根动作的 EV 同时按三种对手模型（自身 actor /
    // 跟注型 solid / 价值型 shark）续演，取**最坏情况**作为该动作的分数。
    // 只对自身模型最优的搜索会放大可被利用性（README #100/#102），最坏情况
    // 聚合把根动作限制在"不被任一模型惩罚"的选择上。
    // 聚合方式：默认取三个模型的最小 EV（risk-averse）；robustMean=true 改成
    // 等权平均（更接近普通搜索的剥削量，但对最差模型不设下限）。
    bool robustSearch = false;
    bool robustMean = false;
    // 河牌搜索只在底池 >= 该值（筹码）的决策上生效，其余走原策略。0 = 全部。
    // 外部赤字集中在 200BB 大池，小池用搜索只会放大模型错配的代价。
    int rangeSearchMinPot = 0;
    // 只在"要跟注"（toCall>0）的河牌决策上用搜索：面对下注的防守决策才是
    // 外部赤字所在；我们自己下注时，用错误的对手模型只会变成对跟注型过度诈唬。
    bool rangeSearchDefenseOnly = false;
    // 河牌 CFR+ 子博弈求解器（README #105）：>0 = 在自己的河牌决策上，用
    // 固定公共牌 + 对手范围（按对手最近动作似然全枚举 1081 个组合）解出的
    // 均衡策略替换网络动作。它是 minimax 口径，与"一步前瞻 + 策略续演"的
    // 剥削口径互补；求解成本随 iters 线性增长，评估路径上按需开。
    int riverCfrIters = 0;
    // R64 M5-c：蓝图先验 + 访问数混合 + argmax 抽取（robopoker 式）。
    // cfrBlend = 1 时，部署策略不再「求解成功就替换网络动作」，而是
    //     最终策略 = (1−w)·蓝图策略(actor 槽分布) + w·重解策略
    //   再取 argmax。w 由「解的访问数」决定：解得越少越信蓝图。
    // cfrBlendK 是 w 的半衰期常数：w = iters/(iters+K)。
    int cfrBlend = 0;
    double cfrBlendK = 100.0;
    // 只在底池 >= 该值（筹码）的河牌决策上用求解器。0 = 全部。
    int riverCfrMinPot = 0;
    // 抽象树形状：首次下注后允许的加注次数；是否保留全下。
    int riverCfrMaxRaises = 1;
    bool riverCfrAllin = true;
    // 转牌 CFR+ 子博弈求解器：>0 = 在自己的转牌决策上用固定 4 张公共牌 +
    // 对手范围（按对手最近动作似然全枚举 1128 个组合）解出的均衡策略替换
    // 网络动作。叶子 = 发河牌后 check-down 摊牌（≥1 人全下时精确；双方都
    // 有筹码时忽略河牌下注街，是已知近似）。0 = 关。
    int turnCfrIters = 0;
    int turnCfrMinPot = 0;
    int turnCfrMaxRaises = 1;
    bool turnCfrAllin = true;
    // 河牌 CFR 当**对手**（README #109(d)）：按此概率把对手座位换成"河牌按
    // 范围均衡回应、其它街按 solid 打"的智能体。它不用手写阈值，而是从我们的
    // 动作似然估我们的范围、在整棵下注树上 regret matching，所以薄价值下注和
    // 宽跟注是被**均衡定价**惩罚的。0 = 关。
    float oppCfrProb = 0.0f;
    int oppCfrIters = 120;
    // 只在底池 >= 该值（筹码）的河牌决策上求解；小池的模型错配成本不划算。
    int oppCfrMinPot = 1500;
    // 训练用"范围搜索剥削者"：按此概率把对手座位换成用最新策略做河牌范围
    // 搜索的智能体（它把学习座位当成模型、用其似然做后验加权）。这是相对
    // 当前策略的近似 BR，用来压缩自身可被利用的空间。0 = 关。
    float searchOppProb = 0.0f;
    int searchOppSamples = 4;
    // 专家迭代（expert iteration）：在**自对局**的河牌决策上，用范围条件化
    // 搜索的 Q 当教师标签（同样的 softmax(Q/T) 蒸馏损失），把"搜索改进后的
    // 策略"蒸馏回网络。搜索只把当前策略当对手模型，所以只在对手确实是
    // ROLE_LATEST 的局里标注——对手是脚本/快照时模型错配，标签会带偏。
    float expertProb = 0.0f;
    int expertSamples = 8;
    // 训练用：每局随机挑一个座位放这个冻结对手，另一座位一定是当前策略。
    // 两个指针通常来自同一个检查点的 SB/BB 网络；用来训练 best response。
    const nn::Actor* fixedOpponent[2] = {nullptr, nullptr};
    // 冻结对手的动作选择（温度/贪心）。测"尖策略是否更容易被 BR 打穿"时，
    // 让对手用和部署相同的提取方式。
    float fixedOpponentTemp = 1.0f;
    bool fixedOpponentGreedy = false;
    // mixedFrozen=true 时，fixedOpponent 不再独占所有对局（BR 模式），
    // 而是作为联赛里的一类对手，占比 extraOpponentProb。用来"在正常联赛里
    // 加入当前冠军"，而不是退化成纯 BR。
    bool mixedFrozen = false;
    float extraOpponentProb = 0.0f;
    // 真双 oracle：同时把多个 BR 利用者放进联赛，每局等概率抽一个。
    // 单个 BR 依次补洞会放大可利用性（README 第 80 条），必须同时防住所有。
    static constexpr int kMaxExtraOpponents = 8;
    const nn::Actor* extraOpponents[kMaxExtraOpponents][2] = {};
    int extraOpponentCount = 0;
    // 联赛局里"学习座位坐大盲"的概率（默认 0.5）。BB 的决策更难、也是
    // 历史上最容易塌缩的座位，偏置到 BB 可以给它更多样本。
    float learnerBBProb = 0.5f;
    int watchedSeat = -1;          // 评估用：记录哪个座位的净收益；-1 = 自动推断
    // 评估用：记录"学习座位"（ROLE_LATEST）的净收益。混合基准每局的座位随机。
    bool watchLearningSeat = false;
    std::vector<int>* handScores = nullptr;  // 评估用：逐手记录"被测座位"的净收益
    // 评估用：按**局号**记录被测座位的净收益。牌局是乱序结束的，
    // handScores 的 push 顺序不可靠；配对评估必须按局号对齐。
    std::vector<int>* handScoresByGame = nullptr;
    // 评估用：逐手记录终局底池与被测座位，用于按底池分桶诊断（和外部日志同口径）。
    std::vector<int>* handPotsByGame = nullptr;
    std::vector<int>* handSeatsByGame = nullptr;
    // 评估用：摊牌诊断（README #107）。外部 12000 手显示赤字全部来自摊牌，
    // 我们摊牌时 22% 是高牌、胜率只有 20%。这三个向量把同一测量搬到内部：
    // 每局结束时记"是否摊牌"（1/0），摊牌时记被测座位与对手的**牌力得分**
    // （`evaluateBest` 的原始分，`handCategoryOf` 即牌型类别），非摊牌填 -1。
    std::vector<int>* handShowdownByGame = nullptr;
    std::vector<int>* handScoreByGame = nullptr;
    std::vector<int>* handOppScoreByGame = nullptr;
    // 评估用：固定发牌（同牌对调）。为空时正常随机发牌。
    const std::vector<HUState>* fixedDeals = nullptr;
    // 测试用：按局号记录每局的初始发牌（验证同牌对调等）。为空时不记录。
    std::vector<HUState>* initialDeals = nullptr;
};

struct RolloutStats {
    int games = 0;
    int sbWins = 0;   // 小盲收池（含摊牌）
    int bbWins = 0;   // 大盲收池
    int splits = 0;
    long long sbScore = 0;
    long long bbScore = 0;
    long long decisions = 0;
    long long showdowns = 0;
    long long allinDecisions = 0;
    long long folds = 0;
    long long badFoldTargets = 0;  // R17：被标成「应当跟注」的坏弃决策数
    long long badFoldFixes = 0;    // R17c：被引导成跟注的坏弃决策数
    long long badCallTargets = 0;  // R18：被标成「应当弃牌」的坏跟决策数
    // 本批里各类对手实际出现的手数（按局计，不含被强制的评估局）
    int vsLatest = 0;
    int vsRecent = 0;
    int vsArchive = 0;
    int vsRule = 0;
    int vsRandom = 0;
    int vsPro = 0;
    int vsSearch = 0;
    int vsSolid = 0;      // 跟注型稳健机器人
    int vsTight = 0;      // 紧全下机器人
    int vsTrapper = 0;    // 陷阱机器人
    int vsShark = 0;      // 价值型强对手机器人
    int vsSpammer = 0;    // 小注骚扰机器人
    int vsManiac = 0;     // 过度下注机器人
    int vsRanger = 0;     // 读范围机器人
    int vsFolder = 0;     // 按尺寸弃牌机器人
    int vsCfr = 0;        // 河牌 CFR 对手
    int vsSelfSharp = 0;  // 尖自对局（对手按部署温度提取）
    int vsExtra = 0;      // 联赛里的额外冻结对手（mixedFrozen 模式）
};

// appendOut=true 时**不清空** out，把本批样本追加进去，stats 也原地累加
// （stats 内部全是 ++/+=）。这样 work-stealing 的多个 chunk 可以共享一个
// 线程本地批次，不需要逐字段手工合并 20+ 个统计量。
void collectRollout(const ModelSet& latest, const HistoricalPool* pool, const RolloutConfig& cfg,
                    std::array<std::vector<Transition>, 2>& out, RolloutStats& stats,
                    bool appendOut = false);

// 从 logits 里按合法动作采样，返回 (slot, log 概率)。
std::pair<int, float> sampleAction(const float* logits, const std::vector<ActionOption>& acts,
                                   Rng& rng);

// 规则机器人：牌力百分位 + 底池赔率的启发式。作为评估锚点与联赛对手。
Move ruleAgentMove(const HUState& s, Rng& rng);

// 胜率机器人：用"对随机手牌的蒙特卡洛胜率"替代百分位，翻前用 169 类表。
// 它比规则机器人强（会正确 semi-bluff / 跟听牌），作为更高一档的评估锚点。
Move proAgentMove(const HUState& s, Rng& rng);

// 搜索机器人：对隐藏牌平均后的教师 Q 取 argmax。它不偷看对手底牌，
// 但每一步都做一次"同牌分支续演"的搜索，是比胜率机器人更强的评估锚点。
Move searchAgentMove(const HUState& s, Rng& rng, int samples = 16, int styles = 3);

// 跟注型"稳健"机器人：宽跟注、少诈唬、只用强牌加注。用来提供"被跟注"的
// 对抗压力（其余脚本对手都会对加注弃牌）。
Move solidAgentMove(const HUState& s, Rng& rng);
// 紧全下机器人：只用顶范围推/接全下（其余过牌/弃牌），与 solid 的
// "宽跟注"互补，教策略不要用弱牌接大额全下。
Move tightAgentMove(const HUState& s, Rng& rng);
// 陷阱机器人：强牌只跟注/过牌（河牌才下注），不弃顶范围。
Move trapperAgentMove(const HUState& s, Rng& rng);
// 价值型强对手：翻前紧凶、翻后只用两对+ 建池，弱牌面对大注直接弃。
Move sharkAgentMove(const HUState& s, Rng& rng);
// 小注骚扰机器人：翻后高频下注 1/3 池（不看牌力），教策略防守小注。
Move spammerAgentMove(const HUState& s, Rng& rng);
// 过度下注机器人：翻后 1.5~3 倍池超大尺寸开火（含诈唬）、面对下注大加注、
// 合理价格宽跟。纠正"把大加注当坚果"与"用弱牌超池诈唬打宽跟对手"。
Move maniacAgentMove(const HUState& s, Rng& rng);
// 读范围机器人：跟注/弃牌按"对手范围 = 当前牌面最强 keep% 组件"的条件胜率，
// 下注用强牌 + 固定频率诈唬。与其余脚本的范围盲形成对照（README #107）。
Move rangerAgentMove(const HUState& s, Rng& rng, float airShare = 0.28f);
Move folderAgentMove(const HUState& s, Rng& rng);

// 对手"最近一次决策"的动作前状态 + 实际动作槽。range 类计算（rangeEq 特征、
// 范围条件化搜索）靠它从**对手视角**重建观测：换入采样底牌后前向，取它实际
// 打出那个动作的概率做贝叶斯权重。
struct RangeObs {
    HUState pre;
    int slot = -1;
    bool valid = false;
};

// 策略内搜索（部署用）：对每个合法动作，用同一批隐藏牌抽样（对手底牌 +
// 未发公共牌）各做一次完整续演，续演双方都用这套 actor 自己的策略。
// 取平均回报最大的动作。
//
// 这是"策略改进"算子：续演策略与根策略相同，所以期望上不会比直接按策略
// 行动更差；样本数越多，估计越接近一步前瞻的 Q。代价是每个决策点要做
// samples × 合法动作数 条 rollout（批量前向，一次决策约几十毫秒）。
//
// oppLast / oppActor 非空且到了河牌时，样本按"对手最近动作的策略似然"
// 做贝叶斯重加权（后验范围），这就是范围条件化搜索：对手只用会这么打的
// 那部分范围续演，根动作的 Q 是 vs 范围的 EV，而不是 vs 均匀随机底牌。
// qOut 非空时把每个合法动作的期望回报写进去（净筹码 / 起始筹码，非法 slot
// 填 0），供专家迭代当教师标签；不传则只返回最优动作，行为不变。
// givenHidden / givenW 非空时复用调用方预先采样的隐藏牌与后验权重（多个对手
// 模型必须看到**同一批**样本，动作间的差才不含发牌方差）；oppScript 非空时
// 对手座位在续演中改打该脚本策略、且不再按 actor 采样。
Move policySearchMove(const nn::Actor* sb, const nn::Actor* bb, const HUState& s, int seat,
                      int samples, Rng& rng, int equityIters = 8,
                      const RangeObs* oppLast = nullptr, const nn::Actor* oppActor = nullptr,
                      std::array<float, kNumActions>* qOut = nullptr,
                      const std::vector<HUState>* givenHidden = nullptr,
                      const std::vector<double>* givenW = nullptr,
                      Move (*oppScript)(const HUState&, Rng&) = nullptr);

// 鲁棒河牌搜索（README #103 方向）：对同一批对手底牌样本，分别用多个对手模型
// 续演——自身 actor（带后验范围）、跟注型 solid、价值型 shark（脚本模型的
// 动作似然恒定，所以用均匀权重）——再对每个根动作取三种 EV 的**最小值**。
// 返回最小值最大的动作。目的是让搜索不再依赖"对手=自己"这一条模型假设。
Move policySearchRobustMove(const nn::Actor* sb, const nn::Actor* bb, const HUState& s, int seat,
                            int samples, Rng& rng, int equityIters = 8,
                            const RangeObs* oppLast = nullptr,
                            const nn::Actor* oppActor = nullptr, bool useMean = false);

// 部署用：给任意 HUState 选一个动作（编码 + 前向 + 温度采样 + 带内金额）。
// 外部接口（Slumbot 等）与本地评估共用这一条路径。
//
// rangeEq 是训练时喂给范围残差支路的那一维（见 rangeEquityAt）。默认 0.5 =
// 中性；要跟训练分布一致必须传真实值，否则策略在部署时看到的输入和训练不同。
// R64 M5-c：actor 的**槽分布**（不采样）。混合策略需要它：
// 最终策略 = (1−w)·蓝图策略 + w·重解策略，取 argmax。
// slotProbs 长度 kNumActions（未归一化到全 1：只对合法槽有值）。
void policyProbs(const nn::Actor* sb, const nn::Actor* bb, const HUState& s, float temp,
                 float rangeEq, float* slotProbs);

Move policyMove(const nn::Actor* sb, const nn::Actor* bb, const HUState& s, Rng& rng,
                float temp = 0.1f, float rangeEq = 0.5f);

// 把实际打出的 Move 映射回抽象动作槽（尺寸带内按区间包含匹配）。
// 重建"对手最近一次决策"时用：rangeEq 的似然要在动作槽上算。
int slotOfMove(const HUState& s, const Move& mv);

// 与训练 rollout 完全相同口径的 rangeEq：给定我方当前状态、对手最近一次决策
// （动作前状态 + 槽位）与对手模型，返回按动作似然重加权后的摊牌胜率。
// 部署期：把 rangeEq 的对手似然换成"Slumbot 经验范围模型"（见 rollout.cpp）。
void setEmpiricalRangeModel(bool on);

// R64 M5-b：导出逐 combo 的似然权重（观测线 → 对手范围后验的核）。
// 与 rangeEquityFor 同一套计算（BC 模型路径下是**一次批量前向**），
// 区别只在于额外把权重与对应的候选手牌吐出来，供 CFR 求解器的 oppRange 用。
// 权重已归一化；combosOut 与 weightsOut 一一对应。
//
// ⚠️ 注意：BC 模型路径的条件是「对手的**最后一个**动作」（RangeObs.pre + slot），
// 不是整条观测线 —— 这是 robopoker「world(adapt_safe)」的近似版。
bool rangeWeightsFor(const HUState& now, int heroSeat, const RangeObs& last,
                     const nn::Actor* oppActor, int samples, Rng& rng,
                     std::vector<std::pair<Card, Card>>* combosOut,
                     std::vector<double>* weightsOut);

float rangeEquityAt(const HUState& now, int heroSeat, const RangeObs& last,
                    const nn::Actor* oppActor, int samples, int iters, Rng& rng);

// 转牌范围：与 riverRangeFor 同一口径（目标座位在它最近一次决策处的策略
// 似然当权重），组合空间 = 当前 4 张公共牌之外的全部两两组合（1128 个）。
// 返回向量与 turnCombos(now) 一一对应；未归一化（求解器自己归一）。
std::vector<float> turnRangeFor(const HUState& now, int targetSeat, const RangeObs& last,
                                const nn::Actor* actor);

// 河牌范围的部署入口（riverRangeFor 的内部实现不发散到 header）：
// 枚举公共牌之外的 1081 个组合，用该座位最近一次决策的策略似然当权重。
std::vector<float> riverRangeAt(const HUState& now, int targetSeat, const RangeObs& last,
                                const nn::Actor* actor);

// 脚本教师：枚举 s 的每个合法动作，用同一副牌（同一对手底牌、同一公共牌）
// 分支续演到终局，返回每个 slot 的动作价值（净筹码 / 起始筹码）。
// 分支之间只差我们的动作，续演策略固定，所以差的方差远小于终局回报本身。
// 三条续演风格（0.2 / 0.5 / 0.8 jitter）平均，避免只针对某一种机器人节奏。
//
// samples > 1 时，对"信息集里看不见的牌"（对手底牌 + 未发公共牌）重复采样
// 并取平均。这一步是必须的：actor 看不到对手底牌，若只对某一手具体对手牌
// 蒸馏，隐藏牌一换最优动作就会翻转，网络学到的会是"一半全下、一半弃牌"的
// 混合，而不是在期望值上占优的那个动作。
void teacherActionValues(const HUState& s, int seat, std::array<float, kNumActions>& q,
                         int samples = 1, int styles = 3);

// 12-06 perf：rollout 设备侧推理缓存（按 CPU ActorImpl* 索引，支持主策略与 K-Best 历史快照，
// 修复旧版 2 槽全局指针忽略快照的 bug；可选 FP16 推理加速 Apple Silicon GPU）。
// 传 dev=kCPU 或 nullptr 关闭并清空缓存。
void setRolloutDeviceInfer(const nn::Actor* a0, const nn::Actor* a1,
                           const nn::Critic* c0, const nn::Critic* c1,
                           const torch::Device& dev);
void configureRolloutDeviceInfer(const nn::Actor* latest0, const nn::Actor* latest1,
                                 const torch::Device& dev, bool fp16 = false);
void clearRolloutDeviceCache();

}  // namespace texas
