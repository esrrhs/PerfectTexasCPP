#include "texas/nn.hpp"

#include <stdexcept>

namespace texas {
namespace nn {

ActorImpl::ActorImpl(const ModelConfig& cfg) : config(cfg) {
    using CO = torch::nn::Conv2dOptions;
    cardConv1 = register_module("card_conv1", torch::nn::Conv2d(CO(6, cfg.convWidth1, 3).padding(1)));
    cardConv2 = register_module(
        "card_conv2", torch::nn::Conv2d(CO(cfg.convWidth1, cfg.convWidth2, 3).stride(2).padding(1)));
    cardConv3 = register_module(
        "card_conv3", torch::nn::Conv2d(CO(cfg.convWidth2, cfg.convWidth3, 3).stride(2).padding(1)));
    actConv1 = register_module("act_conv1", torch::nn::Conv2d(CO(24, cfg.convWidth1, 3).padding(1)));
    actConv2 = register_module(
        "act_conv2", torch::nn::Conv2d(CO(cfg.convWidth1, cfg.convWidth2, 3).stride(2).padding(1)));
    actConv3 = register_module(
        "act_conv3", torch::nn::Conv2d(CO(cfg.convWidth2, cfg.convWidth3, 3).stride(2).padding(1)));

    const int64_t jointDim = cfg.convWidth3 * 1 * 4 + cfg.convWidth3 * 1 * 3;
    l1 = register_module("l1", torch::nn::Linear(jointDim, cfg.hidden));
    l2 = register_module("l2", torch::nn::Linear(cfg.hidden, cfg.hidden));
    l3 = register_module("l3", torch::nn::Linear(cfg.hidden, cfg.hidden));
    l4 = register_module("l4", torch::nn::Linear(cfg.hidden, cfg.hidden * 2));
    head = register_module("head", torch::nn::Linear(cfg.hidden * 2, kNumActions));

    // 最后一层零初始化：开局所有动作分数相同，策略从均匀分布出发
    torch::nn::init::zeros_(head->weight);
    torch::nn::init::zeros_(head->bias);
}

torch::Tensor ActorImpl::forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT,
                                   const torch::Tensor& legalMask) const {
    if (!cardT.defined() || !actT.defined()) {
        throw std::runtime_error("ActorImpl::forwardAh 需要 cardT/actT 张量");
    }
    const int64_t B = cardT.size(0);
    torch::Tensor c = cardT.view({B, 6, 4, 13});
    c = torch::relu(cardConv1->forward(c));
    c = torch::relu(cardConv2->forward(c));
    c = torch::relu(cardConv3->forward(c));
    torch::Tensor a = actT.view({B, 24, 4, 9});
    a = torch::relu(actConv1->forward(a));
    a = torch::relu(actConv2->forward(a));
    a = torch::relu(actConv3->forward(a));
    torch::Tensor x = torch::cat({c.reshape({B, -1}), a.reshape({B, -1})}, /*dim=*/1);

    torch::Tensor f1 = torch::relu(l1->forward(x));
    torch::Tensor f2 = torch::relu(l2->forward(f1));
    torch::Tensor f3 = torch::relu(l3->forward(f2));
    torch::Tensor f4 = torch::relu(l4->forward(f3));
    torch::Tensor logits = head->forward(f4);
    // FP16 推理时必须先转 FP32 再填 -1e9（FP16 最大值 65504，直接填会变 -inf）。
    if (logits.scalar_type() != torch::kFloat32) {
        logits = logits.to(torch::kFloat32);
    }
    if (legalMask.defined()) {
        torch::Tensor mask = legalMask.device() == logits.device()
                                 ? legalMask
                                 : legalMask.to(logits.device());
        logits = logits.masked_fill(mask < 0.5f, -1e9f);
    }
    return logits;
}

void ActorImpl::saveTo(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    Module::save(archive);
    archive.save_to(path);
}

bool ActorImpl::loadFrom(const std::string& path) {
    try {
        torch::serialize::InputArchive archive;
        archive.load_from(path);
        Module::load(archive);
        return true;
    } catch (const std::exception& e) {
        std::printf("  actor: 检查点加载失败（%s: %s）\n", path.c_str(), e.what());
        return false;
    }
}

CriticImpl::CriticImpl(const ModelConfig& cfg) : config(cfg) {
    using CO = torch::nn::Conv2dOptions;
    cardConv1 = register_module("card_conv1", torch::nn::Conv2d(CO(6, cfg.convWidth1, 3).padding(1)));
    cardConv2 = register_module(
        "card_conv2", torch::nn::Conv2d(CO(cfg.convWidth1, cfg.convWidth2, 3).stride(2).padding(1)));
    cardConv3 = register_module(
        "card_conv3", torch::nn::Conv2d(CO(cfg.convWidth2, cfg.convWidth3, 3).stride(2).padding(1)));
    actConv1 = register_module("act_conv1", torch::nn::Conv2d(CO(24, cfg.convWidth1, 3).padding(1)));
    actConv2 = register_module(
        "act_conv2", torch::nn::Conv2d(CO(cfg.convWidth1, cfg.convWidth2, 3).stride(2).padding(1)));
    actConv3 = register_module(
        "act_conv3", torch::nn::Conv2d(CO(cfg.convWidth2, cfg.convWidth3, 3).stride(2).padding(1)));

    const int64_t allDim = cfg.convWidth3 * 1 * 4 + cfg.convWidth3 * 1 * 3;
    c1 = register_module("c1", torch::nn::Linear(allDim, cfg.hidden));
    c2 = register_module("c2", torch::nn::Linear(cfg.hidden, cfg.hidden));
    c3 = register_module("c3", torch::nn::Linear(cfg.hidden, cfg.hidden));
    c4 = register_module("c4", torch::nn::Linear(cfg.hidden, cfg.hidden));
    out = register_module("out", torch::nn::Linear(cfg.hidden, 1));

    torch::nn::init::zeros_(out->weight);
    torch::nn::init::zeros_(out->bias);
}

torch::Tensor CriticImpl::forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT) const {
    if (!cardT.defined() || !actT.defined()) {
        throw std::runtime_error("CriticImpl::forwardAh 需要 cardT/actT 张量");
    }
    const int64_t B = cardT.size(0);
    torch::Tensor c = cardT.view({B, 6, 4, 13});
    c = torch::relu(cardConv1->forward(c));
    c = torch::relu(cardConv2->forward(c));
    c = torch::relu(cardConv3->forward(c));
    torch::Tensor a = actT.view({B, 24, 4, 9});
    a = torch::relu(actConv1->forward(a));
    a = torch::relu(actConv2->forward(a));
    a = torch::relu(actConv3->forward(a));
    torch::Tensor x = torch::cat({c.reshape({B, -1}), a.reshape({B, -1})}, /*dim=*/1);

    torch::Tensor q1 = torch::relu(c1->forward(x));
    torch::Tensor q2 = torch::relu(c2->forward(q1));
    torch::Tensor q3 = torch::relu(c3->forward(q2));
    torch::Tensor q4 = torch::relu(c4->forward(q3));
    torch::Tensor v = out->forward(q4);
    if (v.scalar_type() != torch::kFloat32) v = v.to(torch::kFloat32);
    return v;
}

void CriticImpl::saveTo(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    Module::save(archive);
    archive.save_to(path);
}

bool CriticImpl::loadFrom(const std::string& path) {
    try {
        torch::serialize::InputArchive archive;
        archive.load_from(path);
        Module::load(archive);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

Actor cloneActor(const Actor& src) {
    Actor dst(std::make_shared<ActorImpl>(src->config));
    auto sp = src->parameters();
    auto dp = dst->parameters();
    if (!sp.empty()) {
        dst->to(sp[0].device(), sp[0].scalar_type());
        torch::NoGradGuard ng;
        for (size_t i = 0; i < dp.size() && i < sp.size(); ++i) {
            dp[i].data().copy_(sp[i].data());
        }
    }
    dst->eval();
    return dst;
}

Critic cloneCritic(const Critic& src) {
    Critic dst(std::make_shared<CriticImpl>(src->config));
    auto sp = src->parameters();
    auto dp = dst->parameters();
    if (!sp.empty()) {
        dst->to(sp[0].device(), sp[0].scalar_type());
        torch::NoGradGuard ng;
        for (size_t i = 0; i < dp.size() && i < sp.size(); ++i) {
            dp[i].data().copy_(sp[i].data());
        }
    }
    dst->eval();
    return dst;
}

}  // namespace nn
}  // namespace texas
