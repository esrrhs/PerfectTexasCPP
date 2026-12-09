#include "texas/learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <tuple>

namespace texas {

void buildBatch(const std::vector<Transition>& tr, BatchTensors& batch, float advNormEps,
                bool ahOnly) {
    const int64_t N = static_cast<int64_t>(tr.size());
    batch = BatchTensors{};
    if (N == 0) return;

    batch.cardT = torch::empty({N, kCardTensor}, torch::kFloat32);
    batch.actT = torch::empty({N, kActTensor}, torch::kFloat32);
    batch.legalMask = torch::zeros({N, kNumActions}, torch::kFloat32);
    batch.actions = torch::zeros({N}, torch::kLong);
    batch.oldLogp = torch::zeros({N}, torch::kFloat32);
    batch.adv = torch::zeros({N}, torch::kFloat32);
    batch.ret = torch::zeros({N}, torch::kFloat32);
    batch.oldValue = torch::zeros({N}, torch::kFloat32);
    batch.contribMe = torch::zeros({N}, torch::kFloat32);
    batch.contribOpp = torch::zeros({N}, torch::kFloat32);

    float* pCard = batch.cardT.data_ptr<float>();
    float* pActT = batch.actT.data_ptr<float>();
    float* pMask = batch.legalMask.data_ptr<float>();
    int64_t* pAct = batch.actions.data_ptr<int64_t>();
    float* pLogp = batch.oldLogp.data_ptr<float>();
    float* pAdv = batch.adv.data_ptr<float>();
    float* pRet = batch.ret.data_ptr<float>();
    float* pVal = batch.oldValue.data_ptr<float>();
    float* pCme = batch.contribMe.data_ptr<float>();
    float* pCopp = batch.contribOpp.data_ptr<float>();

    if (ahOnly) {
        double sum = 0.0;
        double sq = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            const Transition& t = tr[static_cast<size_t>(i)];
            std::copy(t.cardT.begin(), t.cardT.end(), pCard + i * kCardTensor);
            std::copy(t.actT.begin(), t.actT.end(), pActT + i * kActTensor);
            float* mrow = pMask + i * kNumActions;
            if (t.legalMask != 0) {
                for (int a = 0; a < kNumActions; ++a) {
                    if (t.legalMask & static_cast<uint16_t>(1u << a)) mrow[a] = 1.0f;
                }
            } else {
                for (const ActionOption& a : t.actions) {
                    if (a.slot >= 0 && a.slot < kNumActions) mrow[a.slot] = 1.0f;
                }
            }
            pCme[i] = t.contribMe;
            pCopp[i] = t.contribOpp;
            pAct[i] = t.action;
            pLogp[i] = t.logp;
            pAdv[i] = t.adv;
            pRet[i] = t.ret;
            pVal[i] = t.value;
            sum += t.adv;
            sq += double(t.adv) * double(t.adv);
        }
        const double mean = sum / double(N);
        const double var = std::max(sq / double(N) - mean * mean, 0.0);
        const float inv = 1.0f / float(std::sqrt(var + advNormEps));
        for (int64_t i = 0; i < N; ++i) {
            pAdv[i] = (pAdv[i] - float(mean)) * inv * tr[static_cast<size_t>(i)].potWeight;
        }
        return;
    }

    size_t L = 0;
    for (const auto& t : tr) L += t.actions.size();

    batch.node = torch::empty({N, kNodeInput}, torch::kFloat32);
    batch.seq = torch::empty({N, kHistSteps, kHistDim}, torch::kFloat32);
    batch.extra = torch::empty({N, kExtraInput}, torch::kFloat32);
    batch.actFeat = torch::empty({static_cast<int64_t>(L), kActionInput}, torch::kFloat32);
    batch.actSample = torch::empty({static_cast<int64_t>(L)}, torch::kLong);
    batch.actId = torch::empty({static_cast<int64_t>(L)}, torch::kLong);
    batch.teacherQ = torch::zeros({N, kNumActions}, torch::kFloat32);
    batch.teacherValid = torch::zeros({N}, torch::kFloat32);
    batch.auxLabel = torch::zeros({N}, torch::kFloat32);
    batch.oppLabel = torch::zeros({N}, torch::kFloat32);
    batch.rangeEq = torch::zeros({N}, torch::kFloat32);
    batch.ruleSlot = torch::full({N}, -1, torch::kLong);

    float* pNode = batch.node.data_ptr<float>();
    float* pSeq = batch.seq.data_ptr<float>();
    float* pExtra = batch.extra.data_ptr<float>();
    float* pFeat = batch.actFeat.data_ptr<float>();
    int64_t* pSample = batch.actSample.data_ptr<int64_t>();
    int64_t* pId = batch.actId.data_ptr<int64_t>();
    float* pTq = batch.teacherQ.data_ptr<float>();
    float* pTv = batch.teacherValid.data_ptr<float>();
    float* pAux = batch.auxLabel.data_ptr<float>();
    float* pOpp = batch.oppLabel.data_ptr<float>();
    float* pRq = batch.rangeEq.data_ptr<float>();
    int64_t* pRule = batch.ruleSlot.data_ptr<int64_t>();

    int64_t off = 0;
    double sum = 0.0;
    double sq = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const Transition& t = tr[static_cast<size_t>(i)];
        std::copy(t.node.begin(), t.node.end(), pNode + i * kNodeInput);
        std::copy(t.seq.begin(), t.seq.end(), pSeq + i * kSeqInput);
        std::copy(t.extra.begin(), t.extra.end(), pExtra + i * kExtraInput);
        std::copy(t.cardT.begin(), t.cardT.end(), pCard + i * kCardTensor);
        std::copy(t.actT.begin(), t.actT.end(), pActT + i * kActTensor);
        pCme[i] = t.contribMe;
        pCopp[i] = t.contribOpp;
        if (t.hasTeacher) {
            std::copy(t.teacherQ.begin(), t.teacherQ.end(), pTq + i * kNumActions);
            pTv[i] = 1.0f;
        }
        float* mrow = pMask + i * kNumActions;
        if (t.legalMask != 0) {
            for (int a = 0; a < kNumActions; ++a) {
                if (t.legalMask & static_cast<uint16_t>(1u << a)) mrow[a] = 1.0f;
            }
        }
        for (const ActionOption& a : t.actions) {
            std::copy(a.feat.begin(), a.feat.end(), pFeat + off * kActionInput);
            pSample[off] = i;
            pId[off] = a.slot;
            if (a.slot >= 0 && a.slot < kNumActions) mrow[a.slot] = 1.0f;
            ++off;
        }
        pAct[i] = t.action;
        pLogp[i] = t.logp;
        pAdv[i] = t.adv;
        pRet[i] = t.ret;
        pVal[i] = t.value;
        pAux[i] = t.extra[kHoleDim];  // 开天眼胜率（对手底牌之后第 0 个标量）
        pOpp[i] = t.oppPct;
        pRq[i] = t.rangeEq;
        pRule[i] = t.ruleSlot;
        sum += t.adv;
        sq += double(t.adv) * double(t.adv);
    }

    // 批内优势标准化
    const double mean = sum / double(N);
    const double var = std::max(sq / double(N) - mean * mean, 0.0);
    const float inv = 1.0f / float(std::sqrt(var + advNormEps));
    for (int64_t i = 0; i < N; ++i) {
        pAdv[i] = (pAdv[i] - float(mean)) * inv * tr[static_cast<size_t>(i)].potWeight;
    }
}

void evalCriticBatched(const nn::Critic& critic, const torch::Device& device,
                       std::vector<Transition>& tr, int64_t batchSize, bool fp16) {
    const int64_t N = static_cast<int64_t>(tr.size());
    if (N == 0) return;
    torch::NoGradGuard ng;
    nn::Critic evalNet = critic;
    const bool useHalf = fp16 && device.type() != torch::kCPU;
    struct HalfCriticCache {
        std::mutex mutex;
        const nn::CriticImpl* source = nullptr;
        nn::Critic critic;
    };
    static HalfCriticCache halfCache;
    std::unique_lock<std::mutex> halfLock;
    if (useHalf) {
        halfLock = std::unique_lock<std::mutex>(halfCache.mutex);
        if (halfCache.source != critic.get() || !halfCache.critic) {
            halfCache.critic = nn::cloneCritic(critic);
            halfCache.critic->to(device, torch::kFloat16);
            halfCache.source = critic.get();
        } else {
            const auto src = critic->parameters();
            auto dst = halfCache.critic->parameters();
            for (size_t i = 0; i < dst.size() && i < src.size(); ++i) {
                dst[i].data().copy_(src[i].data());
            }
        }
        halfCache.critic->eval();
        evalNet = halfCache.critic;
    } else {
        evalNet->eval();
    }
    const int64_t bs = std::max<int64_t>(1, std::min<int64_t>(batchSize, N));
    torch::Tensor cardBuf = torch::empty({bs, kCardTensor}, torch::kFloat32);
    torch::Tensor actBuf = torch::empty({bs, kActTensor}, torch::kFloat32);
    float* pCard = cardBuf.data_ptr<float>();
    float* pAct = actBuf.data_ptr<float>();

    for (int64_t start = 0; start < N; start += bs) {
        const int64_t cur = std::min<int64_t>(bs, N - start);
        for (int64_t i = 0; i < cur; ++i) {
            const Transition& t = tr[static_cast<size_t>(start + i)];
            std::copy(t.cardT.begin(), t.cardT.end(), pCard + i * kCardTensor);
            std::copy(t.actT.begin(), t.actT.end(), pAct + i * kActTensor);
        }
        const int64_t inferB = device.type() == torch::kCPU ? cur : bs;
        torch::Tensor c = cardBuf.narrow(0, 0, inferB);
        torch::Tensor a = actBuf.narrow(0, 0, inferB);
        if (device.type() != torch::kCPU) {
            c = c.to(device, useHalf ? torch::kFloat16 : torch::kFloat32);
            a = a.to(device, useHalf ? torch::kFloat16 : torch::kFloat32);
        }
        torch::Tensor v =
            evalNet->forwardAh(c, a).squeeze(-1).narrow(0, 0, cur).to(torch::kCPU,
                                                                         torch::kFloat32);
        const float* pv = v.data_ptr<float>();
        for (int64_t i = 0; i < cur; ++i) {
            const float val = pv[i];
            tr[static_cast<size_t>(start + i)].value = std::isfinite(val) ? val : 0.0f;
        }
    }
}

Learner::Learner(nn::Actor actor_, nn::Critic critic_, const ppo::Config& cfg, torch::Device device_)
    : actor(actor_), critic(critic_), config(cfg), device(device_) {
    actor->to(device);
    critic->to(device);
    actor->train();
    critic->train();

    torch::optim::AdamOptions aOpts(config.lr);
    aOpts.betas(std::make_tuple(0.9, 0.999)).eps(1e-5);
    actorOpt = std::make_unique<torch::optim::Adam>(actor->parameters(), aOpts);

    torch::optim::AdamOptions cOpts(config.lr);
    cOpts.betas(std::make_tuple(0.9, 0.999)).eps(1e-5);
    cOpts.weight_decay(config.criticWeightDecay);
    criticOpt = std::make_unique<torch::optim::Adam>(critic->parameters(), cOpts);
}


namespace {

// 把一批 CPU 张量整体搬到训练设备：只做一次，避免每个 minibatch 重复搬运。
// node/seq 是最大头（每批 ~几 MB），一次上传远小于一轮 rollout 的成本。
BatchTensors moveBatchTo(const BatchTensors& b, const torch::Device& dev) {
    BatchTensors d = b;
    auto mv = [&](torch::Tensor& t) {
        if (t.defined()) t = t.to(dev);
    };
    mv(d.node);
    mv(d.seq);
    mv(d.extra);
    mv(d.actFeat);
    mv(d.actSample);
    mv(d.actId);
    mv(d.actions);
    mv(d.oldLogp);
    mv(d.adv);
    mv(d.ret);
    mv(d.oldValue);
    mv(d.teacherQ);
    mv(d.teacherValid);
    mv(d.auxLabel);
    mv(d.oppLabel);
    mv(d.rangeEq);
    mv(d.ruleSlot);
    mv(d.cardT);
    mv(d.actT);
    mv(d.legalMask);
    mv(d.contribMe);
    mv(d.contribOpp);
    return d;
}

}  // namespace


namespace {

// 设备安全的梯度裁剪。torch::nn::utils::clip_grad_norm_ 在部分参数没有梯度时
// 会混进 CPU 零标量，在 MPS/CUDA 上直接 "Expected all tensors on the same
// device" 崩掉（头部分支没进 loss 时很常见）。这里只累加有梯度的参数。
void clipGradNormOn(const std::vector<torch::Tensor>& params, float maxNorm) {
    torch::Tensor acc;
    for (const auto& p : params) {
        if (!p.grad().defined()) continue;
        torch::Tensor s = p.grad().pow(2).sum();
        acc = acc.defined() ? acc + s : s;
    }
    if (!acc.defined()) return;
    const double sq = acc.item<double>();
    const double lim = double(maxNorm) * double(maxNorm);
    if (sq <= lim) return;
    const double scale = double(maxNorm) / std::sqrt(sq);
    for (const auto& p : params) {
        if (p.grad().defined()) p.grad().mul_(scale);
    }
}

}  // namespace


namespace {

// 标量统计的延迟同步累加器：在设备上累加，最后只 .item() 一次。
// MPS/CUDA 上每次 .item() 都会同步整条命令队列，逐 minibatch 取标量会把
// 训练流水串行化（Apple M1 实测端到端慢 5×）。
struct Acc {
    torch::Tensor t;
    void add(const torch::Tensor& v, double w) {
        torch::Tensor s = v.detach() * w;
        t = t.defined() ? t + s : s;
    }
    double get() const { return t.defined() ? t.item<double>() : 0.0; }
};

}  // namespace
void Learner::setLr(float lr) {
    config.lr = lr;
    for (auto& g : actorOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
    }
    for (auto& g : criticOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
    }
}

ppo::Stats Learner::update(BatchTensors& batch) {
    // 训练设备：整批只搬一次（batch 由 rollout 在 CPU 上构造）。
    BatchTensors devBatch;
    const BatchTensors* batchPtr = &batch;
    if (device.type() != torch::kCPU) {
        devBatch = moveBatchTo(batch, device);
        batchPtr = &devBatch;
    }
    const BatchTensors& B = *batchPtr;

    const int64_t N = (B.cardT.defined() && B.actT.defined() && B.legalMask.defined())
                          ? B.cardT.size(0)
                          : 0;
    ppo::Stats stats;
    if (N == 0) return stats;

    actor->train();
    critic->train();

    // 回报分布（同一批数据在两个 epoch 之间不变，取一次即可）
    {
        const auto ret = B.ret;
        stats.retMean = ret.mean().item<double>();
        stats.retStd = ret.std().item<double>();
        stats.advStd = B.adv.std().item<double>();
        if (B.oldValue.numel() > 0) {
            stats.valueMean = B.oldValue.mean().item<double>();
            stats.valueStd = B.oldValue.std().item<double>();
        }
        if (B.oldValue.numel() > 1 && B.ret.numel() > 1) {
            torch::Tensor rc = B.ret - B.ret.mean();
            torch::Tensor vc = B.oldValue - B.oldValue.mean();
            torch::Tensor denom = rc.std() * vc.std();
            stats.valueCorr = ((rc * vc).mean() / denom.clamp_min(1e-8)).item<double>();
        }
    }

    const int64_t mbSize = std::min<int64_t>(config.minibatch, N);
    const int64_t nBatches = (N + mbSize - 1) / mbSize;
    const bool fixedDeviceShape =
        device.type() != torch::kCPU && config.ruleCoef <= 0.0f &&
        config.teacherCoef <= 0.0f && (anchor == nullptr || config.anchorCoef <= 0.0f);

    Acc pgAcc, vAcc, entAcc, klAcc, clipAcc, teaAcc, teaMaxAcc, teaEntAcc;
    Acc auxAcc, auxMaeAcc, auxPredAcc, auxLabAcc;
    Acc oppAcc, oppMaeAcc, oppPredAcc, oppLabAcc;
    int teaTotal = 0;
    int total = 0;
    int vTotal = 0;

    for (int epoch = 0; epoch < config.epochs; ++epoch) {
        torch::Tensor indices = torch::randperm(
            N, torch::TensorOptions().dtype(torch::kLong).device(
                   fixedDeviceShape ? torch::kCPU : device));
        Acc epochKLAcc;
        int epochSamples = 0;

        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, N);
            const int64_t curB = end - start;
            torch::Tensor mbIdx = indices.slice(0, start, end);
            torch::Tensor sampleWeight;
            if (fixedDeviceShape && curB < mbSize) {
                const torch::Tensor pad =
                    mbIdx.slice(0, curB - 1, curB).expand({mbSize - curB});
                mbIdx = torch::cat({mbIdx, pad}, 0);
                sampleWeight =
                    torch::cat({torch::ones({curB}, torch::kFloat32),
                                torch::zeros({mbSize - curB}, torch::kFloat32)},
                               0)
                        .to(device) /
                    static_cast<float>(curB);
            }
            if (fixedDeviceShape) mbIdx = mbIdx.to(device);
            auto weightedMean = [&](const torch::Tensor& value) {
                return sampleWeight.defined() ? (value * sampleWeight).sum() : value.mean();
            };

            torch::Tensor actMb = B.actions.index_select(0, mbIdx);
            torch::Tensor oldLogpMb = B.oldLogp.index_select(0, mbIdx);
            torch::Tensor advMb = B.adv.index_select(0, mbIdx);
            torch::Tensor retMb = B.ret.index_select(0, mbIdx);
            torch::Tensor cardMb = B.cardT.index_select(0, mbIdx);
            torch::Tensor actTMb = B.actT.index_select(0, mbIdx);
            torch::Tensor maskMb = B.legalMask.index_select(0, mbIdx);

            // ---- actor ----
            torch::Tensor logits = actor->forwardAh(cardMb, actTMb, maskMb);
            torch::Tensor logProbs = torch::log_softmax(logits, 1);
            torch::Tensor probs = torch::softmax(logits, 1);
            torch::Tensor curLogp = logProbs.gather(1, actMb.unsqueeze(1)).squeeze(1);

            torch::Tensor logRatio = curLogp - oldLogpMb;
            torch::Tensor ratio = torch::exp(logRatio);
            torch::Tensor approxKL = torch::nan_to_num((ratio - 1.0f) - logRatio, 0.0);
            epochKLAcc.add(weightedMean(approxKL), double(curB));
            epochSamples += static_cast<int>(curB);

            torch::Tensor surr1 = ratio * advMb;
            torch::Tensor surr2 = torch::clamp(ratio, 1.0f - config.clip, 1.0f + config.clip) * advMb;
            torch::Tensor surr = torch::min(surr1, surr2);
            if (config.trinalDelta1 > 0.0f) {
                // AlphaHoldem AAAI-22 Trinal-Clip（δ1=3）：只对**负优势**样本把比值上界
                // 从 1+ε 放宽到 δ1，保留有界负梯度；正优势仍用标准 PPO 的 min（上界 1+ε）。
                //
                // 12-06 实测教训：若按式 (3) 字面对**全部样本**放宽到 δ1
                // （surrogate = clamp(r, clamp(r,1−ε,1+ε), δ1)·Â），第一个 update 的
                // kl 就从 2e-03 爆到 1.6e+01，第 2 个 update 起策略坍缩成「永远全下」
                // （sd%→100%、jam%→50%、fold%→0、entropy→0、pgLoss→0，完全冻结）
                // ⇒ 已回滚到「仅负优势分支放宽」的实现，并由 testTrinalClipFormula 锁定。
                torch::Tensor neg = advMb < 0;
                torch::Tensor dual =
                    torch::clamp(ratio, 1.0f - config.clip, config.trinalDelta1) * advMb;
                surr = torch::where(neg, torch::max(surr, dual), surr);
            }
            torch::Tensor pgLoss = -weightedMean(surr);
            torch::Tensor entropy =
                -weightedMean((probs * torch::nan_to_num(logProbs, 0.0)).sum(1));
            torch::Tensor actorLoss = pgLoss - config.entCoef * entropy;

            // ---- 状态条件信任域 ----
            // 非目标状态（pot < anchorMaxPot）上把策略钉在冻结基座上：
            // KL(π_new || π_anchor)。这样大池教师/辅助信号只能改大池，
            // 不会把中池已经验证过的打法一起带走。
            if (anchor != nullptr && config.anchorCoef > 0.0f) {
                torch::Tensor aLogits;
                {
                    torch::NoGradGuard ng;
                    aLogits = (*anchor)->forwardAh(cardMb, actTMb, maskMb);
                }
                torch::Tensor aLogp = torch::log_softmax(aLogits, 1);
                torch::Tensor kl = (probs.detach() * (logProbs - aLogp)).sum(1);
                torch::Tensor klLoss = kl.mean();
                if (B.node.defined()) {
                    torch::Tensor pot =
                        B.node.index_select(0, mbIdx).select(1, kHoleDim + kBoardDim) *
                        float(kStartingStack);
                    torch::Tensor mask = (pot < config.anchorMaxPot).to(torch::kFloat32);
                    klLoss = (kl * mask).sum() / mask.sum().clamp_min(1.0f);
                }
                actorLoss = actorLoss + config.anchorCoef * klLoss;
            }

            // ---- 规则教师蒸馏（河牌大池 -> 1.5x 等外部范围规则） ----
            if (config.ruleCoef > 0.0f && B.ruleSlot.numel() > 0) {
                torch::Tensor rs = B.ruleSlot.index_select(0, mbIdx).to(device);
                torch::Tensor valid = (rs >= 0).to(torch::kFloat32);
                const float nValid = valid.sum().item<float>();
                if (nValid > 0.5f) {
                    torch::Tensor ce =
                        -logProbs.gather(1, rs.clamp_min(0).unsqueeze(1)).squeeze(1);
                    torch::Tensor rloss = (ce * valid).sum() / valid.sum().clamp_min(1.0f);
                    actorLoss = actorLoss + config.ruleCoef * rloss;
                }
            }

            if (config.teacherCoef > 0.0f && B.teacherValid.numel() > 0) {
                torch::Tensor valid = B.teacherValid.index_select(0, mbIdx).to(device);
                const float nValid = valid.sum().item<float>();
                if (nValid > 0.5f) {
                    torch::Tensor legalMask = logits.detach() > -1e8f;
                    torch::Tensor legalF = legalMask.to(torch::kFloat32);
                    torch::Tensor cnt = legalF.sum(1, /*keepdim=*/true).clamp_min(1.0f);
                    torch::Tensor raw = B.teacherQ.index_select(0, mbIdx).to(device);
                    torch::Tensor mean = (raw * legalF).sum(1, /*keepdim=*/true) / cnt;
                    torch::Tensor centered = (raw - mean) * legalF;
                    torch::Tensor scale =
                        (centered.pow(2).sum(1, /*keepdim=*/true) / cnt).sqrt().clamp_min(1e-3f);
                    torch::Tensor tq = centered / scale / config.teacherTemp;
                    tq = tq.masked_fill(~legalMask, -1e9f);
                    torch::Tensor tlog = torch::log_softmax(tq, 1);
                    torch::Tensor tprob = torch::exp(tlog);
                    torch::Tensor ce = -(tprob * logProbs).sum(1);
                    torch::Tensor teaLoss = (ce * valid).sum() / valid.sum().clamp_min(1.0f);
                    actorLoss = actorLoss + config.teacherCoef * teaLoss;
                    teaAcc.add(teaLoss, double(nValid));
                    teaMaxAcc.add((std::get<0>(tprob.max(1)) * valid).sum(), 1.0);
                    teaEntAcc.add((-(tprob * tlog).sum(1) * valid).sum(), 1.0);
                    teaTotal += static_cast<int>(nValid);
                }
            }

            actorOpt->zero_grad();
            actorLoss.backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
            } else {
                clipGradNormOn(actor->parameters(), config.maxGradNorm);
            }
            actorOpt->step();

            // ---- critic ----
            torch::Tensor values = critic->forwardAh(cardMb, actTMb).squeeze(-1);
            // R63 P0-2：价值目标截断（论文 L^tcv，δ2/δ3 = 双方已投入）。
            torch::Tensor vTarget = retMb;
            if (config.valueClip) {
                torch::Tensor cme = B.contribMe.index_select(0, mbIdx);
                torch::Tensor copp = B.contribOpp.index_select(0, mbIdx);
                vTarget = torch::clamp(retMb, -cme, copp);
            }
            torch::Tensor vLoss =
                config.vfCoef * 0.5f * weightedMean((values - vTarget).pow(2));

            criticOpt->zero_grad();
            vLoss.backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
            } else {
                clipGradNormOn(critic->parameters(), config.criticMaxGradNorm);
            }
            criticOpt->step();

            pgAcc.add(pgLoss, double(curB));
            vAcc.add(vLoss, double(curB));
            vTotal += static_cast<int>(curB);
            entAcc.add(entropy, double(curB));
            klAcc.add(weightedMean(approxKL), double(curB));
            torch::Tensor clipped =
                ((ratio > 1.0f + config.clip) | (ratio < 1.0f - config.clip)).to(torch::kFloat32);
            clipAcc.add(sampleWeight.defined()
                            ? (clipped * sampleWeight).sum() * static_cast<float>(curB)
                            : clipped.sum(),
                        1.0);
            total += static_cast<int>(curB);
        }

        stats.epochsCompleted = epoch + 1;
        if (epochSamples > 0 && (epochKLAcc.get() / epochSamples) > config.targetKL * 1.5) break;
    }

    // 额外的价值网轮数：只更新 critic，不动 actor
    if (config.criticExtraEpochs > 0 && N > 0) {
        for (int epoch = 0; epoch < config.criticExtraEpochs; ++epoch) {
            torch::Tensor perm = torch::randperm(
                N, torch::TensorOptions().dtype(torch::kLong).device(device));
            for (int64_t b = 0; b < nBatches; ++b) {
                const int64_t start = b * mbSize;
                const int64_t end = std::min(start + mbSize, N);
                torch::Tensor mbIdx = perm.slice(0, start, end);
                torch::Tensor retMb = B.ret.index_select(0, mbIdx);
                torch::Tensor values = critic->forwardAh(B.cardT.index_select(0, mbIdx),
                                                         B.actT.index_select(0, mbIdx))
                                           .squeeze(-1);
                torch::Tensor vTarget = retMb;
                if (config.valueClip) {
                    vTarget = torch::clamp(retMb, -B.contribMe.index_select(0, mbIdx),
                                           B.contribOpp.index_select(0, mbIdx));
                }
                torch::Tensor vLoss = config.vfCoef * 0.5f * (values - vTarget).pow(2).mean();
                criticOpt->zero_grad();
                vLoss.backward();
                if (device.type() == torch::kCPU) {
                    torch::nn::utils::clip_grad_norm_(critic->parameters(),
                                                      config.criticMaxGradNorm);
                } else {
                    clipGradNormOn(critic->parameters(), config.criticMaxGradNorm);
                }
                criticOpt->step();
                vAcc.add(vLoss, double(end - start));
                vTotal += static_cast<int>(end - start);
            }
        }
    }

    if (total > 0) {
        stats.pgLoss = pgAcc.get() / total;
        stats.vLoss = vTotal > 0 ? vAcc.get() / vTotal : 0.0;
        stats.entropy = entAcc.get() / total;
        stats.kl = klAcc.get() / total;
        stats.clipFraction = clipAcc.get() / total;
        stats.teacherLoss = teaTotal > 0 ? teaAcc.get() / double(teaTotal) : 0.0;
        stats.teacherEntropy = teaTotal > 0 ? teaEntAcc.get() / double(teaTotal) : 0.0;
        stats.teacherMax = teaTotal > 0 ? teaMaxAcc.get() / double(teaTotal) : 0.0;
        stats.auxLoss = auxAcc.get() / double(total);
        stats.auxMae = auxMaeAcc.get() / double(total);
        stats.auxPred = auxPredAcc.get() / double(total);
        stats.auxLabel = auxLabAcc.get() / double(total);
        stats.oppLoss = oppAcc.get() / double(total);
        stats.oppMae = oppAcc.get() / double(total);
        stats.oppPred = oppPredAcc.get() / double(total);
        stats.oppLabel = oppLabAcc.get() / double(total);
    }
    return stats;
}

ppo::Stats Learner::updateActorOnly(BatchTensors& batch) {
    // 训练设备：整批只搬一次（batch 由 rollout 在 CPU 上构造）。
    BatchTensors devBatch;
    const BatchTensors* batchPtr = &batch;
    if (device.type() != torch::kCPU) {
        devBatch = moveBatchTo(batch, device);
        batchPtr = &devBatch;
    }
    const BatchTensors& B = *batchPtr;

    const int64_t N = (B.cardT.defined() && B.actT.defined() && B.legalMask.defined())
                          ? B.cardT.size(0)
                          : 0;
    ppo::Stats stats;
    if (N == 0) return stats;
    actor->train();

    {
        const auto ret = B.ret;
        stats.retMean = ret.mean().item<double>();
        stats.retStd = ret.std().item<double>();
        stats.advStd = B.adv.std().item<double>();
        if (B.oldValue.numel() > 0) {
            stats.valueMean = B.oldValue.mean().item<double>();
            stats.valueStd = B.oldValue.std().item<double>();
        }
        if (B.oldValue.numel() > 1 && B.ret.numel() > 1) {
            torch::Tensor rc = B.ret - B.ret.mean();
            torch::Tensor vc = B.oldValue - B.oldValue.mean();
            torch::Tensor denom = rc.std() * vc.std();
            stats.valueCorr = ((rc * vc).mean() / denom.clamp_min(1e-8)).item<double>();
        }
    }

    const int64_t mbSize = std::min<int64_t>(config.minibatch, N);
    const int64_t nBatches = (N + mbSize - 1) / mbSize;
    Acc pgAcc, entAcc, klAcc, clipAcc, teaAcc, teaMaxAcc, teaEntAcc;
    Acc auxAcc, auxMaeAcc, auxPredAcc, auxLabAcc;
    Acc oppAcc, oppMaeAcc, oppPredAcc, oppLabAcc;
    int teaTotal = 0, total = 0;

    for (int epoch = 0; epoch < config.epochs; ++epoch) {
        torch::Tensor indices = torch::randperm(
            N, torch::TensorOptions().dtype(torch::kLong).device(device));
        Acc epochKLAcc;
        int epochSamples = 0;

        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, N);
            const int64_t curB = end - start;
            torch::Tensor mbIdx = indices.slice(0, start, end);

            torch::Tensor actMb = B.actions.index_select(0, mbIdx);
            torch::Tensor oldLogpMb = B.oldLogp.index_select(0, mbIdx);
            torch::Tensor advMb = B.adv.index_select(0, mbIdx);
            torch::Tensor cardMb = B.cardT.index_select(0, mbIdx);
            torch::Tensor actTMb = B.actT.index_select(0, mbIdx);
            torch::Tensor maskMb = B.legalMask.index_select(0, mbIdx);

            torch::Tensor logits = actor->forwardAh(cardMb, actTMb, maskMb);
            torch::Tensor logProbs = torch::log_softmax(logits, 1);
            torch::Tensor probs = torch::softmax(logits, 1);
            torch::Tensor curLogp = logProbs.gather(1, actMb.unsqueeze(1)).squeeze(1);

            torch::Tensor logRatio = curLogp - oldLogpMb;
            torch::Tensor ratio = torch::exp(logRatio);
            torch::Tensor approxKL = torch::nan_to_num((ratio - 1.0f) - logRatio, 0.0);
            epochKLAcc.add(approxKL.mean(), double(curB));
            epochSamples += static_cast<int>(curB);

            torch::Tensor surr1 = ratio * advMb;
            torch::Tensor surr2 = torch::clamp(ratio, 1.0f - config.clip, 1.0f + config.clip) * advMb;
            torch::Tensor surr = torch::min(surr1, surr2);
            if (config.trinalDelta1 > 0.0f) {
                // AlphaHoldem AAAI-22 Trinal-Clip（δ1=3）：只对**负优势**样本把比值上界
                // 从 1+ε 放宽到 δ1，保留有界负梯度；正优势仍用标准 PPO 的 min（上界 1+ε）。
                //
                // 12-06 实测教训：若按式 (3) 字面对**全部样本**放宽到 δ1
                // （surrogate = clamp(r, clamp(r,1−ε,1+ε), δ1)·Â），第一个 update 的
                // kl 就从 2e-03 爆到 1.6e+01，第 2 个 update 起策略坍缩成「永远全下」
                // （sd%→100%、jam%→50%、fold%→0、entropy→0、pgLoss→0，完全冻结）
                // ⇒ 已回滚到「仅负优势分支放宽」的实现，并由 testTrinalClipFormula 锁定。
                torch::Tensor neg = advMb < 0;
                torch::Tensor dual =
                    torch::clamp(ratio, 1.0f - config.clip, config.trinalDelta1) * advMb;
                surr = torch::where(neg, torch::max(surr, dual), surr);
            }
            torch::Tensor pgLoss = -surr.mean();
            torch::Tensor entropy = -(probs * torch::nan_to_num(logProbs, 0.0)).sum(1).mean();
            torch::Tensor actorLoss = pgLoss - config.entCoef * entropy;

            // ---- 状态条件信任域 ----
            // 非目标状态（pot < anchorMaxPot）上把策略钉在冻结基座上：
            // KL(π_new || π_anchor)。这样大池教师/辅助信号只能改大池，
            // 不会把中池已经验证过的打法一起带走。
            if (anchor != nullptr && config.anchorCoef > 0.0f) {
                torch::Tensor aLogits;
                {
                    torch::NoGradGuard ng;
                    aLogits = (*anchor)->forwardAh(cardMb, actTMb, maskMb);
                }
                torch::Tensor aLogp = torch::log_softmax(aLogits, 1);
                torch::Tensor kl = (probs.detach() * (logProbs - aLogp)).sum(1);
                torch::Tensor klLoss = kl.mean();
                if (B.node.defined()) {
                    torch::Tensor pot =
                        B.node.index_select(0, mbIdx).select(1, kHoleDim + kBoardDim) *
                        float(kStartingStack);
                    torch::Tensor mask = (pot < config.anchorMaxPot).to(torch::kFloat32);
                    klLoss = (kl * mask).sum() / mask.sum().clamp_min(1.0f);
                }
                actorLoss = actorLoss + config.anchorCoef * klLoss;
            }

            if (config.teacherCoef > 0.0f && B.teacherValid.numel() > 0) {
                torch::Tensor valid = B.teacherValid.index_select(0, mbIdx).to(device);
                const float nValid = valid.sum().item<float>();
                if (nValid > 0.5f) {
                    torch::Tensor legalMask = logits.detach() > -1e8f;
                    torch::Tensor legalF = legalMask.to(torch::kFloat32);
                    torch::Tensor cnt = legalF.sum(1, /*keepdim=*/true).clamp_min(1.0f);
                    torch::Tensor raw = B.teacherQ.index_select(0, mbIdx).to(device);
                    torch::Tensor mean = (raw * legalF).sum(1, /*keepdim=*/true) / cnt;
                    torch::Tensor centered = (raw - mean) * legalF;
                    torch::Tensor scale =
                        (centered.pow(2).sum(1, /*keepdim=*/true) / cnt).sqrt().clamp_min(1e-3f);
                    torch::Tensor tq = centered / scale / config.teacherTemp;
                    tq = tq.masked_fill(~legalMask, -1e9f);
                    torch::Tensor tlog = torch::log_softmax(tq, 1);
                    torch::Tensor tprob = torch::exp(tlog);
                    torch::Tensor ce = -(tprob * logProbs).sum(1);
                    torch::Tensor teaLoss = (ce * valid).sum() / valid.sum().clamp_min(1.0f);
                    actorLoss = actorLoss + config.teacherCoef * teaLoss;
                    teaAcc.add(teaLoss, double(nValid));
                    teaMaxAcc.add((std::get<0>(tprob.max(1)) * valid).sum(), 1.0);
                    teaEntAcc.add((-(tprob * tlog).sum(1) * valid).sum(), 1.0);
                    teaTotal += static_cast<int>(nValid);
                }
            }

            actorOpt->zero_grad();
            actorLoss.backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
            } else {
                clipGradNormOn(actor->parameters(), config.maxGradNorm);
            }
            actorOpt->step();

            pgAcc.add(pgLoss, double(curB));
            entAcc.add(entropy, double(curB));
            klAcc.add(approxKL.mean(), double(curB));
            torch::Tensor clipped =
                ((ratio > 1.0f + config.clip) | (ratio < 1.0f - config.clip)).to(torch::kFloat32);
            clipAcc.add(clipped.sum(), 1.0);
            total += static_cast<int>(curB);
        }

        stats.epochsCompleted = epoch + 1;
        if (epochSamples > 0 && (epochKLAcc.get() / epochSamples) > config.targetKL * 1.5) break;
    }

    if (total > 0) {
        stats.pgLoss = pgAcc.get() / total;
        stats.entropy = entAcc.get() / total;
        stats.kl = klAcc.get() / total;
        stats.clipFraction = clipAcc.get() / total;
        stats.teacherLoss = teaTotal > 0 ? teaAcc.get() / double(teaTotal) : 0.0;
        stats.teacherEntropy = teaTotal > 0 ? teaEntAcc.get() / double(teaTotal) : 0.0;
        stats.teacherMax = teaTotal > 0 ? teaMaxAcc.get() / double(teaTotal) : 0.0;
        stats.auxLoss = auxAcc.get() / double(total);
        stats.auxMae = auxMaeAcc.get() / double(total);
        stats.auxPred = auxPredAcc.get() / double(total);
        stats.auxLabel = auxLabAcc.get() / double(total);
        stats.oppLoss = oppAcc.get() / double(total);
        stats.oppMae = oppAcc.get() / double(total);
        stats.oppPred = oppPredAcc.get() / double(total);
        stats.oppLabel = oppLabAcc.get() / double(total);
    }
    return stats;
}

double Learner::updateCriticOnly(BatchTensors& batch, int epochs) {
    // 训练设备：整批只搬一次（batch 由 rollout 在 CPU 上构造）。
    BatchTensors devBatch;
    const BatchTensors* batchPtr = &batch;
    if (device.type() != torch::kCPU) {
        devBatch = moveBatchTo(batch, device);
        batchPtr = &devBatch;
    }
    const BatchTensors& B = *batchPtr;

    const int64_t N = (B.cardT.defined() && B.actT.defined()) ? B.cardT.size(0) : 0;
    if (N == 0 || epochs <= 0) return 0.0;
    critic->train();
    const int64_t mbSize = std::min<int64_t>(config.minibatch, N);
    const int64_t nBatches = (N + mbSize - 1) / mbSize;
    Acc vAcc;
    int vTotal = 0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        torch::Tensor perm =
            torch::randperm(N, torch::TensorOptions().dtype(torch::kLong).device(device));
        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, N);
            torch::Tensor mbIdx = perm.slice(0, start, end);
            torch::Tensor cardMb = B.cardT.index_select(0, mbIdx);
            torch::Tensor actTMb = B.actT.index_select(0, mbIdx);
            torch::Tensor values = critic->forwardAh(cardMb, actTMb).squeeze(-1);
            torch::Tensor retMb = B.ret.index_select(0, mbIdx);
            torch::Tensor vTarget = retMb;
            if (config.valueClip) {
                vTarget = torch::clamp(retMb, -B.contribMe.index_select(0, mbIdx),
                                       B.contribOpp.index_select(0, mbIdx));
            }
            torch::Tensor vLoss = config.vfCoef * 0.5f * (values - vTarget).pow(2).mean();
            criticOpt->zero_grad();
            vLoss.backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
            } else {
                clipGradNormOn(critic->parameters(), config.criticMaxGradNorm);
            }
            criticOpt->step();
            vAcc.add(vLoss, double(end - start));
            vTotal += static_cast<int>(end - start);
        }
    }
    return vTotal > 0 ? vAcc.get() / double(vTotal) : 0.0;
}

double Learner::distill(const std::deque<TeacherSample>& samples, int steps, float coef,
                        float temp, int minibatch, bool qIsTarget) {
    const int64_t B = static_cast<int64_t>(samples.size());
    if (B < 8 || steps <= 0 || coef <= 0.0f) return 0.0;

    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor cardT = torch::empty({B, kCardTensor}, f32);
    torch::Tensor actT = torch::empty({B, kActTensor}, f32);
    torch::Tensor qT = torch::zeros({B, kNumActions}, f32);
    torch::Tensor legalT = torch::zeros({B, kNumActions}, f32);

    float* pCard = cardT.data_ptr<float>();
    float* pAct = actT.data_ptr<float>();
    float* pQ = qT.data_ptr<float>();
    float* pLegal = legalT.data_ptr<float>();

    int64_t i = 0;
    for (const TeacherSample& s : samples) {
        std::copy(s.cardT.begin(), s.cardT.end(), pCard + i * kCardTensor);
        std::copy(s.actT.begin(), s.actT.end(), pAct + i * kActTensor);
        std::copy(s.q.begin(), s.q.end(), pQ + i * kNumActions);
        std::copy(s.legalMask.begin(), s.legalMask.end(), pLegal + i * kNumActions);
        ++i;
    }

    actor->train();
    const int64_t mbSize = std::max<int64_t>(1, std::min<int64_t>(minibatch, B));
    const int64_t nBatches = (B + mbSize - 1) / mbSize;
    const float t = std::max(temp, 1e-3f);

    Acc ceAcc;
    int64_t total = 0;
    for (int step = 0; step < steps; ++step) {
        torch::Tensor perm = torch::randperm(B, torch::TensorOptions().dtype(torch::kLong));
        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, B);
            const int64_t curB = end - start;
            torch::Tensor mbIdx = perm.slice(0, start, end);

            torch::Tensor cardMb = cardT.index_select(0, mbIdx).to(device);
            torch::Tensor actTMb = actT.index_select(0, mbIdx).to(device);
            torch::Tensor legalF = legalT.index_select(0, mbIdx).to(device);
            torch::Tensor logits = actor->forwardAh(cardMb, actTMb, legalF);
            torch::Tensor logProbs = torch::log_softmax(logits, 1);

            torch::Tensor raw = qT.index_select(0, mbIdx).to(device);
            torch::Tensor ce;
            if (qIsTarget) {
                // q 已是目标概率：CE = KL(target||actor) + H(target)，H 与参数无关，
                // 所以最小化它就是精确最小化 KL(target||actor)。非法槽先置 0 再归一，
                // 避免 mask 掉的 logits(-1e9) 参与乘法。
                torch::Tensor target = (raw * legalF).clamp_min(0.0f);
                target = target / target.sum(1, /*keepdim=*/true).clamp_min(1e-6f);
                torch::Tensor lp = logProbs.masked_fill(legalF < 0.5f, 0.0f);
                ce = -(target * lp).sum(1).mean();
            } else {
                torch::Tensor cnt = legalF.sum(1, /*keepdim=*/true).clamp_min(1.0f);
                torch::Tensor mean = (raw * legalF).sum(1, /*keepdim=*/true) / cnt;
                torch::Tensor centered = (raw - mean) * legalF;
                torch::Tensor scale =
                    (centered.pow(2).sum(1, /*keepdim=*/true) / cnt).sqrt().clamp_min(1e-3f);
                torch::Tensor tq = centered / scale / t;
                tq = tq.masked_fill(legalF < 0.5f, -1e9f);
                torch::Tensor tlog = torch::log_softmax(tq, 1);
                ce = -(torch::exp(tlog) * logProbs).sum(1).mean();
            }

            actorOpt->zero_grad();
            (coef * ce).backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
            } else {
                clipGradNormOn(actor->parameters(), config.maxGradNorm);
            }
            actorOpt->step();

            ceAcc.add(ce, double(curB));
            total += curB;
        }
    }
    return total > 0 ? ceAcc.get() / double(total) : 0.0;
}

double Learner::updateCriticReplay(const std::deque<CriticSample>& samples, int epochs,
                                   int minibatch) {
    const int64_t B = static_cast<int64_t>(samples.size());
    if (B < 8 || epochs <= 0) return 0.0;

    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor cardT = torch::empty({B, kCardTensor}, f32);
    torch::Tensor actT = torch::empty({B, kActTensor}, f32);
    torch::Tensor retT = torch::empty({B}, f32);

    float* pCard = cardT.data_ptr<float>();
    float* pAct = actT.data_ptr<float>();
    float* pRet = retT.data_ptr<float>();
    int64_t i = 0;
    for (const CriticSample& s : samples) {
        std::copy(s.cardT.begin(), s.cardT.end(), pCard + i * kCardTensor);
        std::copy(s.actT.begin(), s.actT.end(), pAct + i * kActTensor);
        pRet[i] = s.ret;
        ++i;
    }

    critic->train();
    const int64_t mbSize = std::max<int64_t>(1, std::min<int64_t>(minibatch, B));
    const int64_t nBatches = (B + mbSize - 1) / mbSize;
    Acc acc;
    int64_t total = 0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        torch::Tensor perm = torch::randperm(B, torch::TensorOptions().dtype(torch::kLong));
        for (int64_t b = 0; b < nBatches; ++b) {
            const int64_t start = b * mbSize;
            const int64_t end = std::min(start + mbSize, B);
            torch::Tensor mbIdx = perm.slice(0, start, end);
            torch::Tensor cardMb = cardT.index_select(0, mbIdx).to(device);
            torch::Tensor actTMb = actT.index_select(0, mbIdx).to(device);
            torch::Tensor values = critic->forwardAh(cardMb, actTMb).squeeze(-1);
            torch::Tensor retMb = retT.index_select(0, mbIdx).to(device);
            torch::Tensor vLoss = config.vfCoef * 0.5f * (values - retMb).pow(2).mean();
            criticOpt->zero_grad();
            vLoss.backward();
            if (device.type() == torch::kCPU) {
                torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
            } else {
                clipGradNormOn(critic->parameters(), config.criticMaxGradNorm);
            }
            criticOpt->step();
            acc.add(vLoss, double(end - start));
            total += end - start;
        }
    }
    return total > 0 ? acc.get() / double(total) : 0.0;
}

void Learner::saveOptimizers(const std::string& dir, const std::string& suffix) const {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    {
        torch::serialize::OutputArchive a;
        actorOpt->save(a);
        a.save_to(dir + "/actor_opt" + suffix + ".pt");
    }
    {
        torch::serialize::OutputArchive c;
        criticOpt->save(c);
        c.save_to(dir + "/critic_opt" + suffix + ".pt");
    }
}

void Learner::loadOptimizers(const std::string& dir, const std::string& suffix) {
    // 旧检查点的 Adam 状态没有 aux_* 参数；状态张量数量/形状对不上时直接
    // 放弃恢复（相当于热启动但动量从零开始），不影响模型权重本身。
    const std::string aPath = dir + "/actor_opt" + suffix + ".pt";
    const std::string cPath = dir + "/critic_opt" + suffix + ".pt";
    if (std::filesystem::exists(aPath)) {
        try {
            torch::serialize::InputArchive a;
            a.load_from(aPath);
            actorOpt->load(a);
        } catch (const std::exception&) {
            std::printf("  !! actor optimizer state 与当前参数不匹配，动量从零开始\n");
        }
    }
    if (std::filesystem::exists(cPath)) {
        try {
            torch::serialize::InputArchive c;
            c.load_from(cPath);
            criticOpt->load(c);
        } catch (const std::exception&) {
            std::printf("  !! critic optimizer state 与当前参数不匹配，动量从零开始\n");
        }
    }
    // 优化器状态是从 CPU 文件读进来的；在 MPS/CUDA 上必须把 Adam 的动量张量
    // 搬到设备，否则第一次 step 就会 "Expected all tensors on the same device"。
    if (device.type() != torch::kCPU) {
        auto moveState = [&](torch::optim::Optimizer& opt) {
            for (auto& kv : opt.state()) {
                auto* adam = dynamic_cast<torch::optim::AdamParamState*>(kv.second.get());
                if (adam == nullptr) continue;
                if (adam->exp_avg().defined()) adam->exp_avg(adam->exp_avg().to(device));
                if (adam->exp_avg_sq().defined())
                    adam->exp_avg_sq(adam->exp_avg_sq().to(device));
                if (adam->max_exp_avg_sq().defined())
                    adam->max_exp_avg_sq(adam->max_exp_avg_sq().to(device));
            }
        };
        moveState(*actorOpt);
        moveState(*criticOpt);
    }
}

}  // namespace texas
