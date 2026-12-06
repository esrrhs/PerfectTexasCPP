#pragma once

// PPO 学习器：策略裁剪损失 + 价值回归 + 熵正则 + KL 早停。
// 两个优化器（actor / critic）独立，梯度裁剪阈值也分开——critic 的梯度在
// 筹码量级上，用策略的 0.5 会把价值网彻底压死。

#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "texas/nn.hpp"
#include "texas/ppo.hpp"
#include "texas/rollout.hpp"

namespace texas {

struct BatchTensors {
    torch::Tensor node;        // [B, kNodeInput]
    torch::Tensor seq;         // [B, kHistSteps, kHistDim]
    torch::Tensor extra;       // [B, kExtraInput]
    torch::Tensor actFeat;     // [L, kActionInput]
    torch::Tensor actSample;   // [L]
    torch::Tensor actId;       // [L]
    torch::Tensor actions;     // [B]
    torch::Tensor oldLogp;     // [B]
    torch::Tensor adv;         // [B]
    torch::Tensor ret;         // [B]
    torch::Tensor oldValue;    // [B]
    torch::Tensor teacherQ;    // [B, kNumActions] 脚本教师动作价值
    torch::Tensor teacherValid;  // [B] 1 = 该样本有教师标注
    torch::Tensor auxLabel;    // [B] 开天眼真实胜率（范围胜率信念头的回归标签）
    torch::Tensor oppLabel;    // [B] 对手当前牌力百分位（对手建模头标签）
    torch::Tensor rangeEq;     // [B] 动作条件化的 vs-range 胜率（rollout 组合级计算）
    torch::Tensor ruleSlot;    // [B] 规则教师目标槽位，-1 = 无
    // R63 P0-1/P0-2：AlphaHoldem 表征张量（[B, kCardTensor]/[B, kActTensor]，前向时
    // reshape 成 [B,6,4,13]/[B,24,4,9]）与价值截断界限（论文 δ2/δ3：双方整手已投入，
    // 起始筹码单位）。
    torch::Tensor cardT;
    torch::Tensor actT;
    torch::Tensor legalMask;   // [B, kNumActions] 1=合法 0=非法（ahNet 直接 9 槽掩码）
    torch::Tensor contribMe;   // [B] 行动者整手已投入 / kStartingStack（= −δ2）
    torch::Tensor contribOpp;  // [B] 对手整手已投入 / kStartingStack（= +δ3）
};

// 把若干条 transition 流拼成一批张量。isTerminal 的样本照常参与训练。
// ahOnly=true 时只分配 ahNet 需要的张量（cardT/actT/legalMask/actions/oldLogp/adv/ret/
// oldValue/contribMe/contribOpp），省掉 ~60% RAM 与 H2D 带宽。
void buildBatch(const std::vector<Transition>& tr, BatchTensors& batch, float advNormEps = 1e-6f,
                bool ahOnly = false);

// 延迟批量价值评估：rollout 跳过逐步骤 critic 前向后，用大 batch 在训练设备（MPS/CPU）
// 上一次性算出所有 learner transition 的 t.value（供 GAE 使用）。
void evalCriticBatched(const nn::Critic& critic, const torch::Device& device,
                       std::vector<Transition>& tr, int64_t batchSize = 2048,
                       bool fp16 = false);

// 教师回放用的紧凑样本：只保留 actor 输入、合法动作和教师 Q。
// 动作特征也存下来，蒸馏时不需要重新构造状态。
struct TeacherSample {
    std::array<float, kNodeInput> node{};
    std::array<float, kSeqInput> seq{};
    std::array<float, kNumActions> q{};
    float rangeEq = 0.5f;  // 采集时算好的范围胜率特征（与 PPO 前向口径一致）
    std::vector<ActionOption> actions;
};

// 价值回放的紧凑样本：价值网输入 + 当时的回报目标。
// 回报是那条轨迹的 GAE 回报，作为回归目标仍然有效；跨轮回放让 critic 在
// 更宽的状态分布上多跑几轮，压住"只拟合当前这一批"的过拟合。实测价值网
// 与回报的相关系数长期只有 0.2~0.4，优势估计因此很吵（见 README）。
struct CriticSample {
    std::array<float, kNodeInput> node{};
    std::array<float, kSeqInput> seq{};
    std::array<float, kExtraInput> extra{};
    float ret = 0.0f;
};

class Learner {
public:
    Learner(nn::Actor actor, nn::Critic critic, const ppo::Config& cfg, torch::Device device);

    ppo::Stats update(BatchTensors& batch);

    // 共享 actor 训练用：把策略更新与价值更新拆开。共享 actor 时两个座位
    // 共用一个 Adam，所以 actor 部分只能由一个 Learner 调；critic 仍分座位。
    ppo::Stats updateActorOnly(BatchTensors& batch);
    double updateCriticOnly(BatchTensors& batch, int epochs);

    // 教师回放：在最近 N 轮的带标注样本上多跑几步纯蒸馏。
    // 返回平均交叉熵（未乘系数），用于日志。只更新 actor。
    // qIsTarget=true 时 TeacherSample::q 已是目标概率分布（非法槽为 0），
    // 直接最小化 CE(target, actor) = KL(target||actor) + H(target)；
    // 默认 false 保持原有「Q 值标准化成 softmax 教师」语义。
    double distill(const std::deque<TeacherSample>& samples, int steps, float coef, float temp,
                   int minibatch, bool qIsTarget = false);

    // 价值回放：在最近 N 轮的价值样本上只更新 critic。返回平均价值损失。
    // 每轮在 update() 之后调用，相当于给 critic 一个跨轮的小型经验池。
    double updateCriticReplay(const std::deque<CriticSample>& samples, int epochs, int minibatch);

    void setLr(float lr);
    void saveOptimizers(const std::string& dir, const std::string& suffix = "") const;
    void loadOptimizers(const std::string& dir, const std::string& suffix = "");

    nn::Actor actor;
    nn::Critic critic;
    // 可选的冻结基座（评估模式、不加梯度）。只用于状态条件信任域的 KL。
    const nn::Actor* anchor = nullptr;
    ppo::Config config;
    torch::Device device;
    std::unique_ptr<torch::optim::Adam> actorOpt;
    std::unique_ptr<torch::optim::Adam> criticOpt;
};

}  // namespace texas
