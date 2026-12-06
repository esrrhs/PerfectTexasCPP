#pragma once

// AlphaHoldem（AAAI-22）伪孪生双 ConvNet 网络结构：
//
// Actor（不完全信息策略网）
//   Card ConvNet:  [B, 6, 4, 13]  -> Conv2d(6->w1->w2->w3, s=1/2/2) -> [B, w3*1*4]
//   Action ConvNet:[B, 24, 4, 9]  -> Conv2d(24->w1->w2->w3, s=1/2/2) -> [B, w3*1*3]
//   concat -> [B, w3*7] -> 4 层 FC (hidden x3, hidden*2) -> 9 维动作 logits
//   再用 legalMask [B, 9] 屏蔽非法动作（填 -1e9）
//
// Critic（独立双 ConvNet 价值网，无开天眼输入）
//   同构双 ConvNet（参数独立）-> 4 层 FC (hidden x4) -> 标量价值

#include <torch/torch.h>

#include <string>

#include "texas/features.hpp"

namespace texas {
namespace nn {

struct ModelConfig {
    int64_t hidden = 256;
    // conv 通道数（论文 8.6M 网络使用 96/192/384，hidden=1019）
    int64_t convWidth1 = 16;
    int64_t convWidth2 = 32;
    int64_t convWidth3 = 64;
};

class ActorImpl : public torch::nn::Module {
public:
    explicit ActorImpl(const ModelConfig& cfg = ModelConfig{});

    // 直接吃 (cardT [B,312], actT [B,864])，FC 每状态只跑一次，
    // 输出 [B, kNumActions] 9 维 logits，再用 legalMask [B, kNumActions] 屏蔽非法动作。
    // 支持 FP16 推理（屏蔽前转 FP32）。
    torch::Tensor forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT,
                            const torch::Tensor& legalMask = torch::Tensor()) const;

    void saveTo(const std::string& path) const;
    bool loadFrom(const std::string& path);

    ModelConfig config;
    // AlphaHoldem 双 ConvNet（两支参数独立 = pseudo-Siamese）。
    // 牌张量空间 4×13，两次 stride-2 卷积后 1×4；动作张量 4×9 → 2×5 → 1×3。
    mutable torch::nn::Conv2d cardConv1{nullptr}, cardConv2{nullptr}, cardConv3{nullptr};
    mutable torch::nn::Conv2d actConv1{nullptr}, actConv2{nullptr}, actConv3{nullptr};
    mutable torch::nn::Linear l1{nullptr}, l2{nullptr}, l3{nullptr}, l4{nullptr}, head{nullptr};
};
TORCH_MODULE(Actor);

class CriticImpl : public torch::nn::Module {
public:
    explicit CriticImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT) const;

    void saveTo(const std::string& path) const;
    bool loadFrom(const std::string& path);

    ModelConfig config;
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
