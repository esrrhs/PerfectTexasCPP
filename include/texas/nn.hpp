#pragma once

// 网络结构，与 PerfectDouCPP 同构：
//
// Actor（不完全信息策略网）
//   LSTM(kSeqInput -> lstmHidden) 吃 12 步行为序列
//   node = concat(节点特征, LSTM 末态)            [B, 388 + lstmHidden]
//   joint = concat(node[动作所属样本], 动作特征)   [L, 388 + lstmHidden + 16]
//   MLP: 4 层 ReLU（最后一层 2 倍宽）-> 每个合法动作一个分数
//   scatter 到 [B, kNumActions] 的 logits，非法动作为 -1e9
//
// R70 论文严格模式（cfg.ahNet == true，AlphaHoldem AAAI-22）：
//   actor 只吃两条 ConvNet 的展平输出 + 动作特征，不再拼 388 维手工 node；
//   aux / opp / rng 辅助头与三条残差支路一律不注册、不参与前向；
//   critic 的开天眼 extra 由 rollout 置零。论文第 75 行「the only force to
//   drive the model to learn is the game reward」在训练配置侧同步强制。
//   旧 LSTM 路径（cfg.ahNet == false）完整保留，不受本模式影响。
//
// Critic（开天眼价值网）
//   同一条 LSTM + 节点特征，再拼上对手底牌与完美信息胜率（108 维）
//   4 层 MLP -> 标量价值

#include <torch/torch.h>

#include <string>
#include <utility>

#include "texas/features.hpp"

namespace texas {
namespace nn {

struct ModelConfig {
    int64_t hidden = 256;
    int64_t lstmHidden = 128;
    // R63 P0-1 / R70：AlphaHoldem 表征 + 论文严格模式。true 时：
    //   1) 牌张量 6×4×13 与动作张量 24×4×9 各过一条独立 ConvNet（两支不共享
    //      权重——这才是论文 pseudo-Siamese 的含义：结构孪生、参数隔离）；
    //   2) 两支输出展平拼接后**直接**进 FC 主干（不再拼 388 维手工特征）；
    //   3) 辅助头/残差支路不注册、不参与前向；
    //   4) 前向必须传入 cardT/actT，缺了直接抛错。
    // 旧检查点与本开关互斥（ahNet 模型从零训练，不支持 resume 旧 LSTM 权重）。
    bool ahNet = false;
    // P0-2 / 网络规模：conv 通道数（默认按论文结构等比缩小，保 CPU 吞吐）。
    int64_t convWidth1 = 16;
    int64_t convWidth2 = 32;
    int64_t convWidth3 = 64;
};

class ActorImpl : public torch::nn::Module {
public:
    explicit ActorImpl(const ModelConfig& cfg = ModelConfig{});

    // R70 论文严格模式快速前向：直接吃 (cardT [B,312], actT [B,864])，FC 每状态只跑一次
    // 输出 [B, kNumActions] 9 维 logits，再用 legalMask [B, kNumActions] 屏蔽非法动作。
    // 完全不读 handcrafted node / actFeat / rangeEq；支持 FP16 推理（屏蔽前转 FP32）。
    torch::Tensor forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT,
                            const torch::Tensor& legalMask = torch::Tensor()) const;

    // node: [B, kNodeInput]  seq: [B, kHistSteps, kHistDim]
    // actFeat: [L, kActionInput]  actSample: [L]  actId: [L]
    // rangeEq: [B] 动作条件化的"我方 vs 对手范围"胜率（rollout 组合级计算）。
    //          **仅旧 LSTM 辅助路径使用**；R70 论文严格模式（ahNet）忽略此参数。
    // 返回 logits: [B, kNumActions]
    // cardT/actT：AlphaHoldem 稀疏张量（[B, kCardTensor] / [B, kActTensor]），
    // 仅 cfg.ahNet 时使用；未提供且 ahNet 开启时抛错（避免静默喂垃圾）。
    torch::Tensor forward(const torch::Tensor& node, const torch::Tensor& seq,
                          const torch::Tensor& actFeat, const torch::Tensor& actSample,
                          const torch::Tensor& actId,
                          const torch::Tensor& rangeEq = torch::Tensor(),
                          const torch::Tensor& cardT = torch::Tensor(),
                          const torch::Tensor& actT = torch::Tensor()) const;

    // 训练用（**仅旧 LSTM 路径**）：同时返回策略 logits 与 eqHat [B]。
    // R70 论文严格模式下 eqHat 为 undefined 张量，调用方必须按 config.ahNet
    // 分流，不要把它接进损失。
    std::pair<torch::Tensor, torch::Tensor> forwardWithAux(
        const torch::Tensor& node, const torch::Tensor& seq, const torch::Tensor& actFeat,
        const torch::Tensor& actSample, const torch::Tensor& actId,
        const torch::Tensor& rangeEq = torch::Tensor(),
        const torch::Tensor& cardT = torch::Tensor(),
        const torch::Tensor& actT = torch::Tensor()) const;

    // 对手建模头的三个输出（**仅旧 LSTM 路径有效**）：logits、eqHat、oppHat。
    // R70 论文严格模式下 eqHat/oppHat 均为 undefined。
    struct AuxOutputs {
        torch::Tensor logits;
        torch::Tensor eqHat;
        torch::Tensor oppHat;
    };
    AuxOutputs forwardAll(const torch::Tensor& node, const torch::Tensor& seq,
                          const torch::Tensor& actFeat, const torch::Tensor& actSample,
                          const torch::Tensor& actId,
                          const torch::Tensor& rangeEq = torch::Tensor(),
                          const torch::Tensor& cardT = torch::Tensor(),
                          const torch::Tensor& actT = torch::Tensor()) const;

    void saveTo(const std::string& path) const;
    // 旧检查点没有 aux_* 参数：严格加载失败后按参数名逐个读取，缺的跳过。
    bool loadFrom(const std::string& path);

    ModelConfig config;
    mutable torch::nn::LSTM lstm{nullptr};
    // R63 P0-1：AlphaHoldem 双 ConvNet（两支参数独立 = pseudo-Siamese 的本义）。
    // 牌张量空间 4×13，两次 stride-2 卷积后 1×4；动作张量 4×9 → 2×5 → 1×3。
    mutable torch::nn::Conv2d cardConv1{nullptr}, cardConv2{nullptr}, cardConv3{nullptr};
    mutable torch::nn::Conv2d actConv1{nullptr}, actConv2{nullptr}, actConv3{nullptr};
    mutable torch::nn::Linear l1{nullptr}, l2{nullptr}, l3{nullptr}, l4{nullptr}, head{nullptr};
    // 以下 10 个 Linear **只在 !ahNet（旧 LSTM 路径）注册**。R70 论文严格模式
    // 不注册它们，因此不计入 actor 参数量、不参与前向、也不会拿到梯度。
    // 范围胜率信念头 + 信念残差评分支路（旧检查点加载时保持初始值）。
    mutable torch::nn::Linear aux1{nullptr}, aux2{nullptr};
    mutable torch::nn::Linear auxAct1{nullptr}, auxAct2{nullptr};
    // 对手建模头：预测"对手当前牌力百分位"。残差支路把 oppHat 与动作特征
    // 拼接后加到动作分数上（末层零初始化，旧检查点行为不变）。
    mutable torch::nn::Linear opp1{nullptr}, opp2{nullptr};
    mutable torch::nn::Linear oppAct1{nullptr}, oppAct2{nullptr};
    // 范围胜率残差支路：输入的 rangeEq 由 rollout 在组合级算出（按对手最近
    // 动作做贝叶斯更新 + 我方的摊牌胜率），不是网络自己回归出来的标量。
    // 与动作特征拼接后修正动作分数；末层零初始化，旧检查点行为不变。
    mutable torch::nn::Linear rngAct1{nullptr}, rngAct2{nullptr};
};
TORCH_MODULE(Actor);

class CriticImpl : public torch::nn::Module {
public:
    explicit CriticImpl(const ModelConfig& cfg = ModelConfig{});

    // R70 论文严格模式快速前向：只读双 ConvNet 输出（无 108 维死权重 extra）。
    torch::Tensor forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT) const;

    // node: [B, kNodeInput]  seq: [B, kHistSteps, kHistDim]  extra: [B, kExtraInput]
    // cardT/actT 仅 cfg.ahNet 时使用（同 Actor）。
    torch::Tensor forward(const torch::Tensor& node, const torch::Tensor& seq,
                          const torch::Tensor& extra,
                          const torch::Tensor& cardT = torch::Tensor(),
                          const torch::Tensor& actT = torch::Tensor()) const;

    void saveTo(const std::string& path) const;
    bool loadFrom(const std::string& path);

    ModelConfig config;
    mutable torch::nn::LSTM lstm{nullptr};
    // R63 P0-1：ahNet 时与 Actor 同构的双 ConvNet（critic 独立参数）。
    mutable torch::nn::Conv2d cardConv1{nullptr}, cardConv2{nullptr}, cardConv3{nullptr};
    mutable torch::nn::Conv2d actConv1{nullptr}, actConv2{nullptr}, actConv3{nullptr};
    mutable torch::nn::Linear c1{nullptr}, c2{nullptr}, c3{nullptr}, c4{nullptr}, out{nullptr};
};
TORCH_MODULE(Critic);

// 深拷贝一份同结构的网络（多线程自对局每个线程一份，避免共享可变状态）。
Actor cloneActor(const Actor& src);
Critic cloneCritic(const Critic& src);

}  // namespace nn
}  // namespace texas
