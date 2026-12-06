#include "texas/nn.hpp"

#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <stdexcept>

namespace texas {
namespace nn {

ActorImpl::ActorImpl(const ModelConfig& cfg) : config(cfg) {
    if (cfg.ahNet) {
        // R63 P0-1：双 ConvNet 取代 LSTM。牌张 4×13 → s1 → s2 → s2 落到 1×4；
        // 动作张 4×9 → s2 → s2 落到 1×3。两支参数完全不共享（论文本义）。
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
    } else {
        torch::nn::LSTMOptions opts(kHistDim, cfg.lstmHidden);
        opts.batch_first(true);
        lstm = register_module("lstm", torch::nn::LSTM(opts));
    }

    // R70 论文严格模式：ahNet 严格端到端（无 388 维手工 node、无 16 维手工 actFeat），
    // FC 主干只吃两条 ConvNet 的展平输出（card: w3×1×4，act: w3×1×3 = 2688），
    // 每状态只过一次 FC 直接输出 kNumActions=9 维 logits（旧 LSTM 路径逐动作打分）。
    const int64_t histDimOut = cfg.ahNet ? (cfg.convWidth3 * 1 * 4 + cfg.convWidth3 * 1 * 3)
                                         : cfg.lstmHidden;
    const int64_t jointDim = cfg.ahNet ? histDimOut : (kNodeInput + histDimOut + kActionInput);

    l1 = register_module("l1", torch::nn::Linear(jointDim, cfg.hidden));
    l2 = register_module("l2", torch::nn::Linear(cfg.hidden, cfg.hidden));
    l3 = register_module("l3", torch::nn::Linear(cfg.hidden, cfg.hidden));
    l4 = register_module("l4", torch::nn::Linear(cfg.hidden, cfg.hidden * 2));
    head = register_module("head", torch::nn::Linear(cfg.hidden * 2, cfg.ahNet ? kNumActions : 1));

    // R70：以下 10 个 Linear 是论文外的辅助头 / 残差支路（会把开天眼或
    // 组合级手工特征接进 logits）。**只在旧 LSTM 路径注册**，论文严格模式
    // 下一个都不注册：不计入 8.6M、不参与前向、不拿梯度、也不出现在 state_dict。
    if (!cfg.ahNet) {
        const int64_t auxNodeDim = kNodeInput + histDimOut;
        // 范围胜率信念头：把"对手底牌"从输入里拿掉，只靠公开信息回归开天眼胜率。
        aux1 = register_module("aux1", torch::nn::Linear(auxNodeDim, 128));
        aux2 = register_module("aux2", torch::nn::Linear(128, 1));
        torch::nn::init::normal_(aux2->weight, 0.0, 0.01);
        torch::nn::init::zeros_(aux2->bias);

        // 信念残差支路：把 eqHat 与动作特征一起过一个小 MLP，给动作加分数修正。
        auxAct1 = register_module("aux_act1", torch::nn::Linear(kActionInput + 1, 64));
        auxAct2 = register_module("aux_act2", torch::nn::Linear(64, 1));
        torch::nn::init::zeros_(auxAct2->weight);
        torch::nn::init::zeros_(auxAct2->bias);

        // 对手建模头 + 独立残差支路（末层零初始化，旧检查点行为不变）。
        opp1 = register_module("opp1", torch::nn::Linear(auxNodeDim, 128));
        opp2 = register_module("opp2", torch::nn::Linear(128, 1));
        torch::nn::init::normal_(opp2->weight, 0.0, 0.01);
        torch::nn::init::zeros_(opp2->bias);
        oppAct1 = register_module("opp_act1", torch::nn::Linear(kActionInput + 1, 32));
        oppAct2 = register_module("opp_act2", torch::nn::Linear(32, 1));
        torch::nn::init::zeros_(oppAct2->weight);
        torch::nn::init::zeros_(oppAct2->bias);

        // 范围胜率残差支路（rangeEq 是组合级手工特征，论文严格模式禁用）。
        rngAct1 = register_module("rng_act1", torch::nn::Linear(kActionInput + 1, 32));
        rngAct2 = register_module("rng_act2", torch::nn::Linear(32, 1));
        torch::nn::init::zeros_(rngAct2->weight);
        torch::nn::init::zeros_(rngAct2->bias);
    }

    // 最后一层零初始化：开局所有动作分数相同，策略从均匀分布出发
    torch::nn::init::zeros_(head->weight);
    torch::nn::init::zeros_(head->bias);
}

std::pair<torch::Tensor, torch::Tensor> ActorImpl::forwardWithAux(
    const torch::Tensor& node, const torch::Tensor& seq, const torch::Tensor& actFeat,
    const torch::Tensor& actSample, const torch::Tensor& actId,
    const torch::Tensor& rangeEq, const torch::Tensor& cardT, const torch::Tensor& actT) const {
    AuxOutputs out = forwardAll(node, seq, actFeat, actSample, actId, rangeEq, cardT, actT);
    return {out.logits, out.eqHat};
}

torch::Tensor ActorImpl::forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT,
                                   const torch::Tensor& legalMask) const {
    if (!config.ahNet) {
        throw std::runtime_error("ActorImpl::forwardAh 仅用于 ahNet 模型");
    }
    if (!cardT.defined() || !actT.defined()) {
        throw std::runtime_error("ahNet forward 需要 cardT/actT 张量（ahNet 表征与 "
                                 "range/search/teacher 等旧路径不兼容）");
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

ActorImpl::AuxOutputs ActorImpl::forwardAll(
    const torch::Tensor& node, const torch::Tensor& seq, const torch::Tensor& actFeat,
    const torch::Tensor& actSample, const torch::Tensor& actId,
    const torch::Tensor& rangeEq, const torch::Tensor& cardT, const torch::Tensor& actT) const {
    if (config.ahNet) {
        if (!cardT.defined() || !actT.defined()) {
            throw std::runtime_error("ahNet forward 需要 cardT/actT 张量（ahNet 表征与 "
                                     "range/search/teacher 等旧路径不兼容）");
        }
        const int64_t B = cardT.size(0);
        torch::Tensor legalMask;
        if (actSample.defined() && actId.defined() && actSample.numel() > 0) {
            auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(cardT.device());
            legalMask = torch::zeros({B, kNumActions}, fopts);
            torch::Tensor sIdx = actSample.to(cardT.device(), torch::kLong);
            torch::Tensor aIdx = actId.to(cardT.device(), torch::kLong);
            legalMask.index_put_({sIdx, aIdx}, torch::ones({sIdx.size(0)}, fopts));
        }
        return AuxOutputs{forwardAh(cardT, actT, legalMask), torch::Tensor(), torch::Tensor()};
    }
    auto lstmOut = lstm->forward(seq);
    torch::Tensor hLast = std::get<0>(std::get<1>(lstmOut)).squeeze(0);
    torch::Tensor x = torch::cat({node, hLast}, /*dim=*/1);

    // joint 的前段是主干编码（宽度随 ahNet/LSTM 变），后 16 列是动作特征；
    // 从实际张量宽度推导，避免两处维度口径漂移。
    const int64_t trunkDim = x.size(1);
    torch::Tensor wNode = l1->weight.slice(1, 0, trunkDim);
    torch::Tensor wAct = l1->weight.slice(1, trunkDim);

    // 分解成两次矩阵乘：主干部分只算一次，再按动作所属样本 gather
    torch::Tensor nodeProj = torch::addmm(l1->bias, x, wNode.t());
    torch::Tensor actProj = torch::mm(actFeat, wAct.t());
    torch::Tensor sampleIdx = actSample.to(torch::kLong);

    torch::Tensor f1 = torch::relu(nodeProj.index_select(0, sampleIdx) + actProj);
    torch::Tensor f2 = torch::relu(l2->forward(f1));
    torch::Tensor f3 = torch::relu(l3->forward(f2));
    torch::Tensor f4 = torch::relu(l4->forward(f3));
    torch::Tensor scores = head->forward(f4).squeeze(-1);

    // ---- 以下全部是论文外的辅助头 / 残差支路，仅旧 LSTM 路径保留 ----
    // R70 严格模式下一个都不执行：eqHat / oppHat 保持 undefined，logits 只由
    // 双 ConvNet + FC 融合产生（论文 Figure 2），且不含任何开天眼 / 组合级
    // 手工特征。
    torch::Tensor eqHat, oppHat;
    if (!config.ahNet) {
        eqHat = torch::sigmoid(aux2->forward(torch::relu(aux1->forward(x)))).squeeze(-1);
        torch::Tensor eqPerAction = eqHat.detach().index_select(0, sampleIdx).unsqueeze(1);
        torch::Tensor aj = torch::cat({actFeat, eqPerAction}, /*dim=*/1);
        scores = scores + auxAct2->forward(torch::relu(auxAct1->forward(aj))).squeeze(-1);

        oppHat = torch::sigmoid(opp2->forward(torch::relu(opp1->forward(x)))).squeeze(-1);
        torch::Tensor oppPerAction = oppHat.detach().index_select(0, sampleIdx).unsqueeze(1);
        torch::Tensor oj = torch::cat({actFeat, oppPerAction}, /*dim=*/1);
        scores = scores + oppAct2->forward(torch::relu(oppAct1->forward(oj))).squeeze(-1);

        torch::Tensor rngPerAction;
        if (rangeEq.defined() && rangeEq.numel() == node.size(0)) {
            rngPerAction = rangeEq.to(node.device()).index_select(0, sampleIdx).unsqueeze(1);
        } else {
            rngPerAction = torch::full({actFeat.size(0), 1}, 0.5f,
                torch::TensorOptions().dtype(torch::kFloat32).device(node.device()));
        }
        torch::Tensor rj = torch::cat({actFeat, rngPerAction}, /*dim=*/1);
        scores = scores + rngAct2->forward(torch::relu(rngAct1->forward(rj))).squeeze(-1);
    }

    const int64_t B = node.size(0);
    torch::Tensor logits = torch::full({B, kNumActions}, -1e9f,
        torch::TensorOptions().dtype(torch::kFloat32).device(node.device()));
    logits.index_put_({sampleIdx, actId.to(torch::kLong)}, scores);
    return AuxOutputs{logits, eqHat, oppHat};
}

torch::Tensor ActorImpl::forward(const torch::Tensor& node, const torch::Tensor& seq,
                                 const torch::Tensor& actFeat, const torch::Tensor& actSample,
                                 const torch::Tensor& actId, const torch::Tensor& rangeEq,
                                 const torch::Tensor& cardT, const torch::Tensor& actT) const {
    // 直接取 forwardAll 的 logits：严格模式下该路径不会触碰任何辅助模块。
    return forwardAll(node, seq, actFeat, actSample, actId, rangeEq, cardT, actT).logits;
}

void ActorImpl::saveTo(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    Module::save(archive);
    archive.save_to(path);
}

bool ActorImpl::loadFrom(const std::string& path) {
    // ahNet 与旧 LSTM 检查点互斥：ahNet 实例读不到 card_conv1 就拒绝（防静默
    // 垃圾卷积特征）；LSTM 实例同理拒绝 ahNet 文件（严格加载必然形状不符，
    // 宽松路径会留随机 lstm，同样要拦）。
    if (config.ahNet) {
        torch::serialize::InputArchive probe;
        try {
            probe.load_from(path);
            torch::serialize::InputArchive sub;
            probe.read("card_conv1", sub);
        } catch (const std::exception&) {
            std::printf("  actor: 拒绝加载（--ah-net 模型不能 resume 旧 LSTM 检查点）\n");
            return false;
        }
    } else {
        // 镜像守卫：LSTM 实例读 ahNet 文件（有 card_conv1 键）也拒绝。
        torch::serialize::InputArchive probe;
        bool hasConvKey = false;
        try {
            probe.load_from(path);
            torch::serialize::InputArchive sub;
            probe.read("card_conv1", sub);
            hasConvKey = true;
        } catch (const std::exception&) {
            // 读不到 card_conv1 = 不是 ahNet 文件，放行走原有路径。
        }
        if (hasConvKey) {
            std::printf("  actor: 拒绝加载（ahNet 检查点需要 --ah-net 实例）\n");
            return false;
        }
    }
    // 新检查点：参数齐全，走严格加载（递归子模块）。
    // 旧检查点：没有 aux_* 子模块，严格加载会抛异常；此时按旧架构的固定
    // 子模块名逐个读取，缺的 aux_* 保留初始化值（残差支路末层为零 =>
    // 旧模型行为与改动前完全一致）。
    {
        torch::serialize::InputArchive archive;
        try {
            archive.load_from(path);
            Module::load(archive);
            return true;
        } catch (const std::exception& e) {
            // ahNet 检查点必须严格匹配（禁止退回旧 LSTM 的逐模块宽松加载，
            // 否则旧版逐动作打分 head(1) 或 l1(2704) 会被半载或静默失败）。
            if (config.ahNet) {
                std::printf("  actor: ahNet 检查点形状不兼容（拒绝加载 %s: %s）\n", path.c_str(),
                            e.what());
                return false;
            }
            // fall through for legacy LSTM checkpoints
        }
    }
    try {
        torch::NoGradGuard ng;
        torch::serialize::InputArchive old;
        old.load_from(path);
        int loaded = 0;
        auto loadMod = [&](const std::string& name, const torch::nn::Module& m) {
            try {
                torch::serialize::InputArchive sub;
                old.read(name, sub);
                for (const auto& p : m.named_parameters()) {
                    torch::Tensor t = p.value().clone();
                    sub.read(p.key(), t);
                    p.value().copy_(t);
                    ++loaded;
                }
            } catch (const std::exception&) {
                // 该子模块在旧检查点里不存在：保留初始化值（新增支路末层为零）。
            }
        };
        // R70 严格模式没有 lstm / aux_* 子模块，不能解引用 nullptr。
        if (!config.ahNet) loadMod("lstm", *lstm);
        if (config.ahNet) {
            loadMod("card_conv1", *cardConv1);
            loadMod("card_conv2", *cardConv2);
            loadMod("card_conv3", *cardConv3);
            loadMod("act_conv1", *actConv1);
            loadMod("act_conv2", *actConv2);
            loadMod("act_conv3", *actConv3);
        }
        loadMod("l1", *l1);
        loadMod("l2", *l2);
        loadMod("l3", *l3);
        loadMod("l4", *l4);
        loadMod("head", *head);
        if (!config.ahNet) {
            loadMod("aux1", *aux1);
            loadMod("aux2", *aux2);
            loadMod("aux_act1", *auxAct1);
            loadMod("aux_act2", *auxAct2);
            loadMod("opp1", *opp1);
            loadMod("opp2", *opp2);
            loadMod("opp_act1", *oppAct1);
            loadMod("opp_act2", *oppAct2);
            loadMod("rng_act1", *rngAct1);
            loadMod("rng_act2", *rngAct2);
        }
        std::printf("  actor: 旧检查点兼容加载 %d 个参数（缺失的新支路保持初始值）\n", loaded);
        return loaded > 0;
    } catch (const std::exception& e) {
        std::printf("  actor loadFrom 失败: %s\n", e.what());
        return false;
    }
}

CriticImpl::CriticImpl(const ModelConfig& cfg) : config(cfg) {
    if (cfg.ahNet) {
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
    } else {
        torch::nn::LSTMOptions opts(kHistDim, cfg.lstmHidden);
        opts.batch_first(true);
        lstm = register_module("lstm", torch::nn::LSTM(opts));
    }

    const int64_t histDimOut = cfg.ahNet ? (cfg.convWidth3 * 1 * 4 + cfg.convWidth3 * 1 * 3)
                                         : cfg.lstmHidden;
    // R70 严格模式：critic 只读两条 ConvNet 的展平输出（2688 维），不拼 388 维手工 node，
    // 也不拼 108 维开天眼 extra（不再分配 108×hidden 个全零死权重）。
    const int64_t allDim = cfg.ahNet ? histDimOut : (kNodeInput + histDimOut + kExtraInput);
    c1 = register_module("c1", torch::nn::Linear(allDim, cfg.hidden));
    c2 = register_module("c2", torch::nn::Linear(cfg.hidden, cfg.hidden));
    c3 = register_module("c3", torch::nn::Linear(cfg.hidden, cfg.hidden));
    c4 = register_module("c4", torch::nn::Linear(cfg.hidden, cfg.hidden));
    out = register_module("out", torch::nn::Linear(cfg.hidden, 1));

    torch::nn::init::zeros_(out->weight);
    torch::nn::init::zeros_(out->bias);
}

torch::Tensor CriticImpl::forwardAh(const torch::Tensor& cardT, const torch::Tensor& actT) const {
    if (!config.ahNet) {
        throw std::runtime_error("CriticImpl::forwardAh 仅用于 ahNet 模型");
    }
    if (!cardT.defined() || !actT.defined()) {
        throw std::runtime_error("ahNet critic forward 需要 cardT/actT 张量");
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

torch::Tensor CriticImpl::forward(const torch::Tensor& node, const torch::Tensor& seq,
                                  const torch::Tensor& extra, const torch::Tensor& cardT,
                                  const torch::Tensor& actT) const {
    if (config.ahNet) {
        return forwardAh(cardT, actT);
    }
    auto lstmOut = lstm->forward(seq);
    torch::Tensor hLast = std::get<0>(std::get<1>(lstmOut)).squeeze(0);
    torch::Tensor x = torch::cat({node, hLast, extra}, /*dim=*/1);

    torch::Tensor q1 = torch::relu(c1->forward(x));
    torch::Tensor q2 = torch::relu(c2->forward(q1));
    torch::Tensor q3 = torch::relu(c3->forward(q2));
    torch::Tensor q4 = torch::relu(c4->forward(q3));
    return out->forward(q4);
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
    } catch (const std::exception& e) {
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
