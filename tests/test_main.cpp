// 自测：牌力评估、规则引擎、特征编码、PPO 数学、网络存盘往返。
//
// 硬断言优先用"不依赖训练"的性质：
//   - 任意随机对局必须零和、筹码守恒、必然终局
//   - 合法动作里必须恰好有一个跟注、加注额严格递增、最小加注不被违反
//   - 河牌的完美信息胜率必须与直接比牌一致
//   - 掩码 softmax 的概率和为 1，非法动作概率为 0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "texas/card.hpp"
#include "texas/eval.hpp"
#include "texas/learner.hpp"
#include "texas/features.hpp"
#include "texas/hu.hpp"
#include "texas/nn.hpp"
#include "texas/ppo.hpp"
#include "texas/rollout.hpp"
#include "texas/rivercfr.hpp"
#include "texas/slumbot.hpp"
#include "texas/strength.hpp"
#include "texas/turncfr.hpp"
#include "texas/blueprint.hpp"
#include "texas/blueprint_br.hpp"
#include "texas/bp_abstract.hpp"
#include "texas/bp_flop.hpp"

namespace {

int g_failed = 0;
int g_passed = 0;

void section(const char* name) { std::printf("\n[%s]\n", name); }

// torch 的头文件里也有一个 CHECK 宏，先撤掉再定义自己的
#undef CHECK

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failed;                                                   \
        } else {                                                          \
            ++g_passed;                                                   \
        }                                                                 \
    } while (0)

#define CHECK_NEAR(actual, expect, eps)                                     \
    do {                                                                    \
        const double a_ = (actual);                                         \
        const double e_ = (expect);                                         \
        if (!(std::fabs(a_ - e_) <= (eps))) {                               \
            std::printf("  FAIL %s:%d  %s = %.6f, 期望 %.6f (容差 %.4f)\n",  \
                        __FILE__, __LINE__, #actual, a_, e_, (double)(eps));  \
            ++g_failed;                                                     \
        } else {                                                            \
            ++g_passed;                                                     \
        }                                                                   \
    } while (0)

texas::Card C(const char* s) { return texas::parseCard(s); }

// ---------------------------------------------------------------- 牌

void testCards() {
    section("牌与牌力评估");
    CHECK(C("2c") == 0);
    CHECK(C("Ah") == 12 * 4 + 2);
    CHECK(C("As") == 51);
    CHECK(C("Xx") < 0);

    // 快路径 vs 暴力枚举：n 张牌里取 C(n,5) 组合的最大值
    auto brute = [](const texas::Card* c, int n) {
        int best = -1;
        for (int a = 0; a < n; ++a)
            for (int b = a + 1; b < n; ++b)
                for (int c2 = b + 1; c2 < n; ++c2)
                    for (int d = c2 + 1; d < n; ++d)
                        for (int e = d + 1; e < n; ++e) {
                            const texas::Card h[5] = {c[a], c[b], c[c2], c[d], c[e]};
                            best = std::max(best, texas::evaluate5(h));
                        }
        return best;
    };

    std::mt19937_64 rng(12345);
    int mismatch = 0;
    for (int t = 0; t < 50000; ++t) {
        texas::Card deck[52];
        for (int i = 0; i < 52; ++i) deck[i] = i;
        for (int i = 51; i > 0; --i) std::swap(deck[i], deck[rng() % (i + 1)]);
        for (int n = 5; n <= 7; ++n) {
            if (texas::evaluateBest(deck, n) != brute(deck, n)) ++mismatch;
        }
        if (texas::evaluate7(deck) != texas::evaluate7Brute(deck)) ++mismatch;
    }
    CHECK(mismatch == 0);

    const auto& sm = texas::StrengthModel::instance();
    const double aa = sm.preflopEquity(C("Ah"), C("Ad"));
    const double kk = sm.preflopEquity(C("Kh"), C("Kd"));
    const double s72 = sm.preflopEquity(C("7h"), C("2d"));
    CHECK_NEAR(aa, 0.852, 0.015);
    CHECK_NEAR(kk, 0.824, 0.015);
    CHECK_NEAR(s72, 0.346, 0.020);
    CHECK(aa > kk && kk > s72);
}

// ---------------------------------------------------------------- 规则

texas::HUState rigged(const char* h0a, const char* h0b, const char* h1a, const char* h1b,
                      const char* b0 = nullptr, const char* b1 = nullptr,
                      const char* b2 = nullptr, const char* b3 = nullptr,
                      const char* b4 = nullptr, int boardN = 0) {
    texas::Card h0[2] = {C(h0a), C(h0b)};
    texas::Card h1[2] = {C(h1a), C(h1b)};
    texas::Card board[5] = {0, 0, 0, 0, 0};
    const char* bs[5] = {b0, b1, b2, b3, b4};
    for (int i = 0; i < 5; ++i) {
        if (bs[i]) board[i] = C(bs[i]);
    }
    return texas::makeState(h0, h1, board, boardN);
}

void testRules() {
    section("规则引擎");

    texas::Rng rng(7);
    texas::HUState s = rigged("Ah", "Ad", "Kh", "Kd");
    CHECK(s.pot() == texas::kSmallBlind + texas::kBigBlind);
    CHECK(s.toAct == 0);
    CHECK(s.contrib[0] == texas::kSmallBlind && s.contrib[1] == texas::kBigBlind);

    texas::LegalMove lm[texas::kNumActions];
    int n = texas::legalMoves(s, lm);
    CHECK(n >= 4);
    CHECK(lm[0].slot == texas::kSlotFold);
    int callCount = 0;
    int lastTo = -1;
    bool increasing = true;
    for (int i = 0; i < n; ++i) {
        if (texas::isCheckCallSlot(lm[i].slot)) ++callCount;
        if (lm[i].mv.kind == texas::MK_RAISE) {
            if (lm[i].mv.to <= lastTo) increasing = false;
            lastTo = lm[i].mv.to;
            CHECK(lm[i].mv.to >= 2 * texas::kBigBlind);  // 最小加注 = 大盲 + 大盲
            CHECK(lm[i].mv.to > s.contrib[0]);
        }
    }
    CHECK(callCount == 1);
    CHECK(increasing);
    CHECK(lm[n - 1].slot == texas::kSlotAllIn);

    // 跟注 → 大盲获得行动权
    texas::Move call{};
    for (int i = 0; i < n; ++i) {
        if (texas::isCheckCallSlot(lm[i].slot)) call = lm[i].mv;
    }
    texas::HUState s2 = s;
    texas::applyMove(s2, call, rng);
    CHECK(!s2.terminal());
    CHECK(s2.toAct == 1);
    CHECK(s2.pot() == 2 * texas::kBigBlind);

    // 大盲过牌 → 翻牌，公共牌 3 张，大盲先行动
    texas::legalMoves(s2, lm);
    texas::applyMove(s2, lm[0].mv, rng);
    CHECK(!s2.terminal());
    CHECK(s2.street == texas::ST_FLOP);
    CHECK(s2.boardN == 3);
    CHECK(s2.toAct == 1);
    CHECK(s2.contrib[0] == 0 && s2.contrib[1] == 0);

    // 小盲弃牌：大盲净赚 1
    {
        texas::HUState f = rigged("Ah", "Ad", "Kh", "Kd");
        texas::legalMoves(f, lm);
        texas::applyMove(f, lm[0].mv, rng);
        CHECK(f.terminal());
        CHECK(texas::payoff(f, 0) == -texas::kSmallBlind);
        CHECK(texas::payoff(f, 1) == texas::kSmallBlind);
        CHECK(texas::payoff(f, 0) + texas::payoff(f, 1) == 0);
    }

    // 翻牌前全下 → 大盲跟注后一次发完 5 张
    {
        texas::HUState allin = rigged("Ah", "Ad", "Kh", "Kd");
        n = texas::legalMoves(allin, lm);
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot == texas::kSlotAllIn) texas::applyMove(allin, lm[i].mv, rng);
        }
        CHECK(!allin.terminal());
        CHECK(allin.toAct == 1);
        n = texas::legalMoves(allin, lm);
        texas::Move callAllIn{};
        for (int i = 0; i < n; ++i) {
            if (texas::isCheckCallSlot(lm[i].slot)) callAllIn = lm[i].mv;
        }
        texas::applyMove(allin, callAllIn, rng);
        CHECK(allin.terminal());
        CHECK(allin.boardN == 5);
        CHECK(texas::payoff(allin, 0) + texas::payoff(allin, 1) == 0);
    }

    // 摊牌：AA 胜 KK；公共牌成同花顺则平分
    {
        texas::HUState sd = rigged("Ah", "Ad", "Kh", "Kd", "2c", "7d", "9s", "Jh", "4c", 5);
        CHECK(sd.boardN == 5);
        CHECK(texas::showdownWinner(sd) == 0);
    }
    {
        texas::HUState sd = rigged("2h", "3h", "4d", "5c", "Ah", "Kh", "Qh", "Jh", "Th", 5);
        CHECK(texas::showdownWinner(sd) == 2);
    }

    // 河牌的开天眼胜率 = 直接比牌；转牌在 (0.5, 1)
    {
        texas::HUState sd = rigged("Ah", "Ad", "Kh", "Kd", "2c", "7d", "9s", "Jh", "4c", 5);
        CHECK_NEAR(texas::perfectEquity(sd, 0), 1.0, 1e-9);
        CHECK_NEAR(texas::perfectEquity(sd, 1), 0.0, 1e-9);
    }
    {
        texas::HUState sd = rigged("Ah", "Ad", "Kh", "Kd", "2c", "7d", "9s", "Jh", nullptr, 4);
        const double eq = texas::perfectEquity(sd, 0);
        CHECK(eq > 0.6 && eq < 1.0);
        CHECK_NEAR(eq + texas::perfectEquity(sd, 1), 1.0, 1e-12);
    }

    // ---- 对齐 ACPC 的三条不变式 ----
    // 1) 筹码深度必须是 200BB（ACPC：stack 20000 / big blind 100）
    section("对齐 ACPC");
    CHECK(texas::kStartingStack / texas::kBigBlind == 200);
    CHECK(texas::kBigBlind == 2 * texas::kSmallBlind);
    // 2) 默认无加注次数上限
    CHECK(texas::defaultMaxRaises() == 0);
    {
        texas::HUState r = rigged("Ah", "Ad", "Kh", "Kd");
        CHECK(r.maxRaisesPerStreet == 0);
        int raises = 0;
        texas::LegalMove rl[texas::kNumActions];
        for (int it = 0; it < 40 && !r.terminal(); ++it) {
            const int n2 = texas::legalMoves(r, rl);
            if (n2 <= 0) break;
            // 每次都取最小的一档加注，逼出最长的加注序列
            int pick = -1;
            for (int i = 0; i < n2; ++i) {
                if (rl[i].mv.kind == texas::MK_RAISE) {
                    pick = i;
                    break;
                }
            }
            if (pick < 0) break;
            texas::applyMove(r, rl[pick].mv, rng);
            ++raises;
        }
        CHECK(raises > 3);  // 旧版 kMaxRaises=3 时这里永远到不了 4
    }
    // 3) 单位换算：永远弃牌 = 750 mbb/g（ACPC 文献的标尺）
    {
        const double chips = 0.5 * double(texas::kSmallBlind + texas::kBigBlind);
        const double mbbPerGame = chips / double(texas::kBigBlind) * 1000.0;
        CHECK(std::fabs(mbbPerGame - 750.0) < 1e-9);
    }
    texas::setDefaultMaxRaises(0);

    // 随机对局：必然终局、零和、筹码守恒
    int zeroSumFail = 0;
    int notTerminal = 0;
    int c0 = 0;
    int c1 = 0;
    long long decisions = 0;
    for (int t = 0; t < 20000; ++t) {
        texas::HUState g = texas::dealNewHand(rng);
        int guard = 0;
        while (!g.terminal() && guard < 1000) {
            texas::LegalMove mv[texas::kNumActions];
            const int k = texas::legalMoves(g, mv);
            if (k <= 0) break;
            texas::applyMove(g, mv[rng() % static_cast<size_t>(k)].mv, rng);
            ++guard;
            ++decisions;
        }
        if (!g.terminal()) ++notTerminal;
        if (texas::payoff(g, 0) + texas::payoff(g, 1) != 0) ++zeroSumFail;
        c0 += texas::payoff(g, 0);
        c1 += texas::payoff(g, 1);
    }
    CHECK(notTerminal == 0);
    CHECK(zeroSumFail == 0);
    CHECK(c0 + c1 == 0);
    std::printf("  随机对局 2 万手：零和违例 %d，平均决策数 %.2f，小盲总收益 %d\n", zeroSumFail,
                double(decisions) / 20000.0, c0);
}

// ---------------------------------------------------------------- 特征

void testFeatures() {
    section("特征编码");

    texas::Rng rng(99);
    texas::HUState s = texas::dealNewHand(rng);
    texas::Obs obs;
    texas::encodeObservation(s, obs, 128);

    int holeBits = 0;
    for (int i = 0; i < texas::kHoleDim; ++i) holeBits += obs.node[static_cast<size_t>(i)] > 0.5f;
    CHECK(holeBits == 2);
    int boardBits = 0;
    for (int i = 0; i < texas::kBoardDim; ++i)
        boardBits += obs.node[static_cast<size_t>(texas::kHoleDim + i)] > 0.5f;
    CHECK(boardBits == 0);

    CHECK(obs.equityPerfect >= 0.0f && obs.equityPerfect <= 1.0f);
    int extraBits = 0;
    for (int i = 0; i < texas::kHoleDim; ++i) extraBits += obs.extra[static_cast<size_t>(i)] > 0.5f;
    CHECK(extraBits == 2);

    float seqSum = 0;
    for (float v : obs.seq) seqSum += v;
    CHECK_NEAR(seqSum, 0.0, 1e-6);

    texas::LegalMove lm[texas::kNumActions];
    const int n = texas::legalMoves(s, lm);
    CHECK(n > 0);
    std::array<float, texas::kActionInput> af;
    for (int i = 0; i < n; ++i) {
        texas::encodeActionFeature(s, lm[i], af);
        int ones = 0;
        for (int k = 0; k < 4; ++k) ones += af[static_cast<size_t>(k)] > 0.5f;
        CHECK(ones == 1);
    }

    // 走到翻牌：历史非空、公共牌 3 张
    texas::Move mv[2];
    texas::legalMoves(s, lm);
    for (int i = 0; i < n; ++i) {
        if (texas::isCheckCallSlot(lm[i].slot)) mv[0] = lm[i].mv;
    }
    texas::applyMove(s, mv[0], rng);
    texas::legalMoves(s, lm);
    texas::applyMove(s, lm[0].mv, rng);
    texas::Obs obs2;
    texas::encodeObservation(s, obs2, 32);
    float seqSum2 = 0;
    for (float v : obs2.seq) seqSum2 += v;
    CHECK(seqSum2 > 0.0f);
    int boardBits2 = 0;
    for (int i = 0; i < texas::kBoardDim; ++i)
        boardBits2 += obs2.node[static_cast<size_t>(texas::kHoleDim + i)] > 0.5f;
    CHECK(boardBits2 == 3);

    // 牌力抽象要能看见听牌：花听的实际百分位应该高于"当前最佳五张"的排名。
    {
        const texas::Card hole[2] = {C("Ah"), C("Kh")};
        const texas::Card flop[3] = {C("Qh"), C("7h"), C("2c")};
        const double raw = texas::StrengthModel::instance().postflopPercentile(hole, flop, 3);
        const float eff = texas::handStrength(hole, flop, 3);
        CHECK(eff > raw);
        CHECK(eff > 0.5f);

        // 河牌没有听牌，有效牌力必须退回原始百分位。
        const texas::Card river[5] = {C("Qh"), C("7h"), C("2c"), C("3s"), C("4d")};
        const double rawRiver = texas::StrengthModel::instance().postflopPercentile(hole, river, 5);
        const float effRiver = texas::handStrength(hole, river, 5);
        CHECK_NEAR(effRiver, rawRiver, 1e-6);
    }
}

// ---------------------------------------------------------------- PPO

void testPpo() {
    section("PPO 数学");

    float logits[8] = {0.5f, -1e9f, 1.5f, -1e9f, -1e9f, -1e9f, -1e9f, -1e9f};
    float probs[8];
    texas::ppo::maskedSoftmax(logits, 8, probs);
    double sum = 0;
    for (float p : probs) sum += p;
    CHECK_NEAR(sum, 1.0, 1e-6);
    CHECK_NEAR(probs[1], 0.0, 1e-12);
    CHECK(probs[2] > probs[0]);

    float bad[8];
    for (int i = 0; i < 8; ++i) bad[i] = -1e9f;
    texas::ppo::maskedSoftmax(bad, 8, probs);
    sum = 0;
    for (float p : probs) sum += p;
    CHECK_NEAR(sum, 1.0, 1e-6);

    std::vector<texas::Transition> tr(3);
    tr[0].gameId = 0;
    tr[0].reward = 1.0f;
    tr[0].value = 0.5f;
    tr[1].gameId = 0;
    tr[1].reward = 2.0f;
    tr[1].value = 0.25f;
    tr[2].gameId = 0;
    tr[2].reward = -3.0f;
    tr[2].value = 0.0f;
    tr[2].terminal = true;
    texas::ppo::assignEpisodeReturns(tr, 1.0f, 1.0f);
    CHECK_NEAR(tr[0].ret, 0.0, 1e-5);
    CHECK_NEAR(tr[0].adv, -0.5, 1e-5);
    CHECK_NEAR(tr[1].ret, -1.0, 1e-5);
    CHECK_NEAR(tr[2].ret, -3.0, 1e-5);

    std::vector<texas::Transition> tr2(2);
    tr2[0].gameId = 1;
    tr2[0].reward = 5.0f;
    tr2[1].gameId = 2;
    tr2[1].reward = -5.0f;
    tr2[1].terminal = true;
    texas::ppo::assignEpisodeReturns(tr2, 1.0f, 0.95f);
    CHECK_NEAR(tr2[0].ret, 5.0, 1e-5);
    CHECK_NEAR(tr2[1].ret, -5.0, 1e-5);
}

// ---------------------------------------------------------------- 网络

void testNetwork() {
    section("网络前向与存盘");

    texas::nn::ModelConfig mc;
    mc.hidden = 64;
    mc.lstmHidden = 32;
    texas::nn::Actor actor(std::make_shared<texas::nn::ActorImpl>(mc));
    texas::nn::Critic critic(std::make_shared<texas::nn::CriticImpl>(mc));
    actor->eval();
    critic->eval();

    const int64_t B = 3;
    const int64_t L = 7;
    torch::Tensor node = torch::rand({B, texas::kNodeInput});
    torch::Tensor seq = torch::rand({B, texas::kHistSteps, texas::kHistDim});
    torch::Tensor extra = torch::rand({B, texas::kExtraInput});
    torch::Tensor actFeat = torch::rand({L, texas::kActionInput});
    torch::Tensor actSample = torch::tensor({0, 0, 0, 1, 1, 2, 2});
    torch::Tensor actId = torch::tensor({0, 1, 3, 1, 5, 2, 7});

    torch::NoGradGuard ng;
    torch::Tensor logits = actor->forward(node, seq, actFeat, actSample, actId);
    CHECK(logits.size(0) == B);
    CHECK(logits.size(1) == texas::kNumActions);
    torch::Tensor values = critic->forward(node, seq, extra);
    CHECK(values.size(0) == B);

    const float* lp = logits.data_ptr<float>();
    CHECK(lp[0 * texas::kNumActions + 2] < -1e8f);
    CHECK(lp[0 * texas::kNumActions + 0] > -1e8f);

    const std::string path = "/tmp/perfecttexas_test_actor.pt";
    actor->saveTo(path);
    texas::nn::Actor actor2(std::make_shared<texas::nn::ActorImpl>(mc));
    CHECK(actor2->loadFrom(path));
    torch::Tensor logits2 = actor2->forward(node, seq, actFeat, actSample, actId);
    const float* lp2 = logits2.data_ptr<float>();
    double maxDiff = 0;
    for (int64_t i = 0; i < B * texas::kNumActions; ++i) {
        if (lp[i] < -1e8f && lp2[i] < -1e8f) continue;
        maxDiff = std::max(maxDiff, std::fabs(double(lp[i] - lp2[i])));
    }
    CHECK(maxDiff < 1e-6);
}

// ---------------------------------------------------------------- R63 AlphaHoldem

// R63 P0-1/P0-2：AlphaHoldem 稀疏张量编码（牌张 6×4×13 + 动作张 24×4×9）、
// 双 ConvNet 前向/存取、Trinal-Clip + 价值截断的训练步。
void testAhNet() {
    section("AlphaHoldem 表征与 Trinal-Clip");

    // ---- 1) 牌张量编码：底牌落 ch0/ch5 的 (花色, 点数) 格；翻牌随历史累积 ----
    texas::Rng rng(63001);
    texas::HUState s = rigged("Ah", "Ks", "Qd", "Jc");
    texas::Obs obs;
    texas::encodeObservation(s, obs, 0.5f);
    // card = rank*4 + suit → 格 = suit*13 + rank
    auto cardCell = [](texas::Card c) { return int(c % 4) * 13 + int(c / 4); };
    CHECK(obs.cardT[0 * 52 + cardCell(texas::parseCard("Ah"))] == 1.0f);
    CHECK(obs.cardT[0 * 52 + cardCell(texas::parseCard("As"))] == 0.0f);  // 未持有的牌
    CHECK(obs.cardT[5 * 52 + cardCell(texas::parseCard("Qd"))] == 0.0f);  // 对手底牌不进张量
    CHECK(obs.cardT[1 * 52 + cardCell(texas::parseCard("2c"))] == 0.0f);  // 翻牌还没发

    // 翻牌发三张：ch1 应有三张，ch2/ch3 仍空
    texas::HUState f = rigged("Ah", "Ks", "Qd", "Jc", "2c", "7s", "Jh", nullptr, nullptr, 3);
    texas::encodeObservation(f, obs, 0.5f);
    CHECK(obs.cardT[1 * 52 + cardCell(texas::parseCard("2c"))] == 1.0f);
    CHECK(obs.cardT[1 * 52 + cardCell(texas::parseCard("7s"))] == 1.0f);
    CHECK(obs.cardT[2 * 52 + cardCell(texas::parseCard("2c"))] == 0.0f);
    CHECK(obs.cardT[4 * 52 + cardCell(texas::parseCard("Jh"))] == 1.0f);

    // ---- 2) 动作张量：翻前加注到 300（delta=250, needBefore=50, potBefore=150）
    //    ratio = (250-50)/(150+50) = 1.0 → 第 5 列（3+2，f=1.0 档）。
    //    旧口径 delta/pot = 1.67 会错记成 1.5 档（第 6 列）。----
    texas::HUState s2 = rigged("Ah", "Ks", "Qd", "Jc");
    texas::Move open = texas::makeRaise(s2, 300, 0);
    CHECK(open.kind == texas::MK_RAISE);
    texas::applyMove(s2, open, rng);
    texas::encodeObservation(s2, obs, 0.5f);
    const int ch0 = 0 * 36;  // 街 0 槽 0
    CHECK(obs.actT[ch0 + 0 * 9 + 5] == 1.0f);  // p1 行，1.0x 档（列 5）
    CHECK(obs.actT[ch0 + 0 * 9 + 6] == 0.0f);  // 不是 1.5x 档（列 6）
    CHECK(obs.actT[ch0 + 0 * 9 + 2] == 0.0f);  // 不是 call
    CHECK(obs.actT[ch0 + 2 * 9 + 5] == 1.0f);  // 和行
    CHECK(obs.actT[ch0 + 3 * 9 + 5] == 1.0f);  // 当时合法
    // 当前合法掩码在末槽行 3（本街已用 1 槽 → 槽 1）：fold/call/all-in 合法，check 不合法
    const int legalRowBase = 1 * 36 + 3 * 9;
    CHECK(obs.actT[legalRowBase + 0] == 1.0f);
    CHECK(obs.actT[legalRowBase + 2] == 1.0f);
    CHECK(obs.actT[legalRowBase + 8] == 1.0f);
    CHECK(obs.actT[legalRowBase + 1] == 0.0f);
    // R70：5 档全部合法（列 3..7），槽位号直接就是张量列号。
    for (int c = 3; c <= 7; ++c) CHECK(obs.actT[legalRowBase + c] == 1.0f);

    // ---- 3) 双 ConvNet 前向/反向 + 存取 + 旧检查点拒绝 ----
    texas::nn::ModelConfig amc;
    amc.ahNet = true;
    amc.hidden = 64;
    texas::nn::Actor ahActor(std::make_shared<texas::nn::ActorImpl>(amc));
    texas::nn::Critic ahCritic(std::make_shared<texas::nn::CriticImpl>(amc));
    ahActor->eval();
    ahCritic->eval();

    texas::ModelSet ms;
    for (int seat = 0; seat < 2; ++seat) {
        ms.actor[seat] = ahActor;
        ms.critic[seat] = ahCritic;
    }
    // ahNet 前向缺张量必须抛错（防静默垃圾）
    bool threw = false;
    try {
        torch::Tensor node0 = torch::rand({1, texas::kNodeInput});
        torch::Tensor seq0 = torch::zeros({1, texas::kHistSteps, texas::kHistDim});
        torch::Tensor feat0 = torch::rand({1, texas::kActionInput});
        torch::Tensor samp0 = torch::tensor({0});
        torch::Tensor id0 = torch::tensor({1});
        ahActor->forward(node0, seq0, feat0, samp0, id0);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 自对局采样 → buildBatch → 带 Trinal-Clip + 价值截断的 Learner 更新
    texas::HistoricalPool pool;
    texas::RolloutConfig rc;
    rc.games = 8;
    rc.seed = 63636;
    rc.historicalProb = 0.0f;
    rc.ruleProb = 0.0f;
    rc.randomProb = 0.0f;
    rc.oracleReward = false;
    std::array<std::vector<texas::Transition>, 2> tr;
    texas::RolloutStats rs;
    texas::collectRollout(ms, &pool, rc, tr, rs);
    CHECK(!tr[0].empty());
    CHECK(!tr[1].empty());
    // 采样路径已把张量填进 transition（至少两张底牌进牌张）
    int cardSum = 0;
    for (float v : tr[0][0].cardT) cardSum += int(v);
    CHECK(cardSum >= 2);

    texas::ppo::assignEpisodeReturns(tr[0], 1.0f, 0.95f);
    texas::BatchTensors batch;
    texas::buildBatch(tr[0], batch);
    texas::ppo::Config pc;
    pc.lr = 1e-3f;
    pc.trinalDelta1 = 3.0f;
    pc.valueClip = true;
    texas::Learner ahLearner(ahActor, ahCritic, pc, torch::Device(torch::kCPU));
    texas::ppo::Stats st = ahLearner.update(batch);
    CHECK(std::isfinite(st.pgLoss));
    CHECK(std::isfinite(st.vLoss));
    CHECK(std::isfinite(st.entropy));

    // 存取回环：ahNet 检查点保存后必须逐位复现
    const std::string ahPath = "/tmp/perfecttexas_test_ahnet.pt";
    ahActor->saveTo(ahPath);
    texas::nn::Actor ahActor2(std::make_shared<texas::nn::ActorImpl>(amc));
    CHECK(ahActor2->loadFrom(ahPath));

    // LSTM 检查点 ↔ ahNet 实例互相拒绝
    const std::string lstmPath = "/tmp/perfecttexas_test_lstm.pt";
    texas::nn::Actor lstmActor(std::make_shared<texas::nn::ActorImpl>(texas::nn::ModelConfig{}));
    lstmActor->saveTo(lstmPath);
    texas::nn::Actor ahRefuser(std::make_shared<texas::nn::ActorImpl>(amc));
    CHECK(!ahRefuser->loadFrom(lstmPath));
    texas::nn::Actor lstmRefuser(std::make_shared<texas::nn::ActorImpl>(texas::nn::ModelConfig{}));
    CHECK(!lstmRefuser->loadFrom(ahPath));

    // policyMove 部署路径：ahNet 网络给出合法动作（新网 head 零初始化 → 分布均匀）
    texas::HUState sm = rigged("Ah", "Ks", "Qd", "Jc");
    texas::Rng mrng(777);
    texas::Move mv = texas::policyMove(&ms.actor[0], &ms.actor[1], sm, mrng, 1.0f);
    CHECK(mv.kind == texas::MK_FOLD || mv.kind == texas::MK_CHECK ||
          mv.kind == texas::MK_CALL || mv.kind == texas::MK_RAISE ||
          mv.kind == texas::MK_ALLIN);
}

// R70 论文严格模式：网络结构 / 输入表征 / 样本归属的代码级门禁。
// 依据 AlphaHoldem AAAI-22 第 75 行（只有 game reward 驱动）、Figure 2
// （两 ConvNet 参数隔离 + FC 融合，不编码 handcrafted features）、
// K-Best Self-Play（只训练一个主智能体）。
void testPaperStrict() {
    section("R70 论文严格模式");

    // ---- 1) 8.6M 精确校准，且严格模式下没有任何辅助头参数 ----
    texas::nn::ModelConfig pmc;
    pmc.ahNet = true;
    pmc.hidden = 1019;
    pmc.convWidth1 = 96;
    pmc.convWidth2 = 192;
    pmc.convWidth3 = 384;
    texas::nn::Actor pa(std::make_shared<texas::nn::ActorImpl>(pmc));
    long long params = 0;
    int auxParams = 0;
    auto isAuxKey = [](const std::string& n) {
        return n.rfind("aux", 0) == 0 || n.rfind("opp", 0) == 0 ||
               n.rfind("rng_", 0) == 0;
    };
    for (const auto& kv : pa->named_parameters()) {
        params += kv.value().numel();
        if (isAuxKey(kv.key())) ++auxParams;
    }
    // 1,686,144 Conv + 6,915,962 FC = 8,602,106 ≈ 论文 8.6M（+0.02%，直接 9 输出头）
    CHECK(params == 8602106);
    CHECK(auxParams == 0);

    // 旧 LSTM 路径必须仍注册辅助头（严格模式不得改动旧配方）
    texas::nn::Actor la(std::make_shared<texas::nn::ActorImpl>(texas::nn::ModelConfig{}));
    int lstmAux = 0;
    for (const auto& kv : la->named_parameters()) {
        if (isAuxKey(kv.key())) ++lstmAux;
    }
    CHECK(lstmAux > 0);

    // ---- 2) 前向不读 388 维手工 node、16 维手工 actFeat，也不读 rangeEq ----
    // 扰动 head 让分数非零，否则「全零 logits」会让这个断言形同虚设。
    {
        torch::NoGradGuard ng;
        pa->head->weight.normal_(0.0, 0.1);
        pa->head->bias.normal_(0.0, 0.01);
    }
    const int64_t B = 2, L = 3;
    torch::Tensor node = torch::rand({B, texas::kNodeInput});
    torch::Tensor node2 = torch::rand({B, texas::kNodeInput}) * 7.0f;
    torch::Tensor seq = torch::zeros({B, texas::kHistSteps, texas::kHistDim});
    torch::Tensor cardT = torch::rand({B, texas::kCardTensor});
    torch::Tensor actT = torch::rand({B, texas::kActTensor});
    torch::Tensor feat = torch::rand({L, texas::kActionInput});
    torch::Tensor feat2 = torch::rand({L, texas::kActionInput}) * 13.0f - 5.0f;
    torch::Tensor samp = torch::tensor({0, 0, 1});
    torch::Tensor id = torch::tensor({1, 2, 3});
    torch::Tensor rq0 = torch::zeros({B});
    torch::Tensor rq1 = torch::ones({B});
    pa->eval();
    torch::Tensor l0 = pa->forward(node, seq, feat, samp, id, rq0, cardT, actT);
    torch::Tensor l1 = pa->forward(node2, seq, feat2, samp, id, rq1, cardT, actT);
    CHECK(torch::allclose(l0, l1, 1e-6, 1e-6));
    // forwardAh 与 legacy forward 逐位一致
    torch::Tensor lmask = torch::zeros({B, texas::kNumActions});
    lmask[0][1] = 1.0f;
    lmask[0][2] = 1.0f;
    lmask[1][3] = 1.0f;
    torch::Tensor lAh = pa->forwardAh(cardT, actT, lmask);
    CHECK(torch::allclose(l0, lAh, 1e-6, 1e-6));
    // 前向必须真的依赖两条 ConvNet 的输入
    torch::Tensor cardT2 = torch::rand({B, texas::kCardTensor});
    torch::Tensor l2 = pa->forward(node, seq, feat, samp, id, rq0, cardT2, actT);
    CHECK(!torch::allclose(l0, l2, 1e-6, 1e-6));

    // ---- 2b) 历史动作张量第 4 行记录完整合法掩码 + 固定槽位不左移 ----
    {
        texas::HUState st = rigged("As", "Ac", "Kh", "Qd");
        texas::Rng rng(9911);
        texas::LegalMove lm0[texas::kNumActions];
        const int n0 = texas::legalMoves(st, lm0);
        // 翻前 SB 面对大盲：fold(0), call(2), 5 档加注(3..7), allin(8) 均合法，check(1) 非法
        uint16_t expectedMask0 = 0;
        for (int i = 0; i < n0; ++i) expectedMask0 |= static_cast<uint16_t>(1u << lm0[i].slot);
        // SB 执行 1x pot raise (slot 5)
        texas::Move potRaise{};
        for (int i = 0; i < n0; ++i) {
            if (lm0[i].slot == texas::slotOfSize(2)) potRaise = lm0[i].mv;
        }
        texas::applyMove(st, potRaise, rng);
        CHECK(st.histLen == 1);
        CHECK(st.hist[0].legalMask == expectedMask0);
        float cBuf[texas::kCardTensor];
        float aBuf[texas::kActTensor];
        float mBuf[texas::kActOptions];
        texas::encodeAhTensors(st, cBuf, aBuf, mBuf);
        // 历史通道 0 的第 4 行（row=3）必须包含当时全部合法槽位（不只 1 个）
        int histLegalCnt = 0;
        for (int col = 0; col < texas::kActOptions; ++col) {
            const float v = aBuf[0 * 36 + 3 * 9 + col];
            const bool exp = (expectedMask0 & static_cast<uint16_t>(1u << col)) != 0;
            CHECK((v > 0.5f) == exp);
            if (v > 0.5f) ++histLegalCnt;
        }
        CHECK(histLegalCnt == n0);
        // 构造一个 0.5x 低于 minRaiseTo 的极端局面：pot=150, lastRaiseTo=500, lastRaiseSize=400
        // 面对 500 需补 400 -> callTo=500, lo=900, 若手工设置 pot 偏小使 0.5*unit < 400
        texas::HUState stShift = rigged("As", "Ac", "Kh", "Qd");
        stShift.street = texas::ST_FLOP;
        stShift.boardN = 3;
        stShift.toAct = 0;
        stShift.contrib[0] = 0;
        stShift.contrib[1] = 100;
        stShift.total[0] = 50;
        stShift.total[1] = 150;
        stShift.stack[0] = 19950;
        stShift.stack[1] = 19850;
        stShift.lastRaiseTo = 100;
        stShift.lastRaiseSize = 300;  // lo = 400, callTo=100, unit=300 => 0.5x=250<lo, 0.75x=325<lo, 1.0x=400>=lo
        texas::LegalMove lmS[texas::kNumActions];
        const int nS = texas::legalMoves(stShift, lmS);
        bool sawSlot3 = false, sawSlot4 = false, sawSlot5 = false;
        for (int i = 0; i < nS; ++i) {
            if (lmS[i].slot == texas::slotOfSize(0)) sawSlot3 = true;
            if (lmS[i].slot == texas::slotOfSize(1)) sawSlot4 = true;
            if (lmS[i].slot == texas::slotOfSize(2)) {
                sawSlot5 = true;
                CHECK(lmS[i].mv.to == 400);  // 1.0x 仍在 slot 5，绝不左移到 slot 3
            }
        }
        CHECK(!sawSlot3);
        CHECK(!sawSlot4);
        CHECK(sawSlot5);
    }

    // ---- 3) 每局只有一个主智能体座位进经验；critic 不吃开天眼 extra ----
    texas::nn::ModelConfig rmc;
    rmc.ahNet = true;
    rmc.hidden = 32;
    rmc.convWidth1 = 8;
    rmc.convWidth2 = 8;
    rmc.convWidth3 = 8;
    texas::ModelSet ms;
    for (int s = 0; s < 2; ++s) {
        ms.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(rmc));
        ms.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(rmc));
    }
    texas::HistoricalPool pool;
    texas::RolloutConfig rc;
    rc.games = 40;
    rc.seed = 81818;
    rc.paperStrict = true;
    rc.oracleReward = false;
    rc.criticOracleExtra = false;
    rc.historicalProb = 0.0f;  // 池空 ⇒ 纯自对局，learnerSeat 逐局随机
    rc.ruleProb = 0.0f;
    rc.randomProb = 0.0f;
    std::array<std::vector<texas::Transition>, 2> tr;
    texas::RolloutStats rs;
    texas::collectRollout(ms, &pool, rc, tr, rs);
    std::set<int> g0, g1;
    for (const auto& t : tr[0]) g0.insert(t.gameId);
    for (const auto& t : tr[1]) g1.insert(t.gameId);
    CHECK(!g0.empty() || !g1.empty());
    // 一局不能两个座位都进经验；有些局 learnerSeat 全程没轮到行动
    // （例如 SB 直接弃牌而 learnerSeat=BB），所以覆盖局数 ≤ 40。
    const int covered = int(g0.size() + g1.size());
    CHECK(covered <= 40);
    CHECK(covered >= 20);
    for (int g : g0) CHECK(g1.count(g) == 0);
    // 训练样本必须约为「总决策数」的一半：两座位都收就会翻倍。
    const size_t oneSeatSamples = tr[0].size() + tr[1].size();
    CHECK(oneSeatSamples * 2 <= size_t(rs.decisions) + 8);
    CHECK(rs.games == 40);
    bool extraZero = true;
    for (const auto& v : tr[0]) for (float f : v.extra) if (f != 0.0f) extraZero = false;
    for (const auto& v : tr[1]) for (float f : v.extra) if (f != 0.0f) extraZero = false;
    CHECK(extraZero);

    // ---- 4) 流式 ahNet 采样 + 延迟批量 critic + ahOnly buildBatch + Learner::update ----
    {
        texas::ModelSet sms;
        sms.actor[0] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(rmc));
        sms.actor[1] = sms.actor[0];
        sms.critic[0] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(rmc));
        sms.critic[1] = sms.critic[0];
        {
            torch::NoGradGuard ng;
            sms.critic[0]->out->weight.normal_(0.0, 0.1);
            sms.critic[0]->out->bias.fill_(0.05);
        }
        texas::RolloutConfig src;
        src.games = 64;
        src.seed = 92929;
        src.paperStrict = true;
        src.deferCritic = true;
        src.rolloutBatch = 16;
        src.oracleReward = false;
        src.criticOracleExtra = false;
        src.historicalProb = 0.0f;
        src.ruleProb = 0.0f;
        src.randomProb = 0.0f;
        std::array<std::vector<texas::Transition>, 2> str;
        texas::RolloutStats srs;
        texas::collectRollout(sms, &pool, src, str, srs);
        CHECK(srs.games == 64);
        CHECK(!str[0].empty() && !str[1].empty());
        // deferCritic=true 时 rollout 内不填 value（全 0）
        for (const auto& t : str[0]) CHECK(t.value == 0.0f);
        // 批量延迟评估后 value 非全零且全部有限
        texas::evalCriticBatched(sms.critic[0], torch::Device(torch::kCPU), str[0], 32);
        texas::evalCriticBatched(sms.critic[0], torch::Device(torch::kCPU), str[1], 32);
        bool anyNonZeroVal = false;
        for (const auto& t : str[0]) {
            CHECK(std::isfinite(t.value));
            if (std::abs(t.value) > 1e-6f) anyNonZeroVal = true;
        }
        CHECK(anyNonZeroVal);
        texas::ppo::assignEpisodeReturns(str[0], 0.999f, 0.95f);
        texas::ppo::assignEpisodeReturns(str[1], 0.999f, 0.95f);
        std::vector<texas::Transition> merged = str[0];
        merged.insert(merged.end(), str[1].begin(), str[1].end());
        texas::BatchTensors mb;
        texas::buildBatch(merged, mb, 1e-6f, /*ahOnly=*/true);
        CHECK(!mb.node.defined());
        CHECK(mb.cardT.defined() && mb.actT.defined() && mb.legalMask.defined());
        texas::ppo::Config pc;
        pc.lr = 3e-4f;
        pc.trinalDelta1 = 3.0f;
        pc.valueClip = true;
        pc.entCoef = 0.0f;
        pc.minibatch = 32;
        pc.epochs = 2;
        texas::Learner sl(sms.actor[0], sms.critic[0], pc, torch::Device(torch::kCPU));
        texas::ppo::Stats sst = sl.update(mb);
        CHECK(std::isfinite(sst.pgLoss));
        CHECK(std::isfinite(sst.vLoss));
        CHECK(std::isfinite(sst.kl));
    }
}

// AlphaHoldem Trinal-Clip：正优势走标准 PPO 的 min（ratio 上界 1+ε）；
// 只有负优势把上界放宽到 δ1（让坏动作保留有界负梯度，而不是被 min 截成零梯度）。
// 12-06 教训：对**全部样本**放宽到 δ1 会让第一个 update 的 kl 爆到 1.6e+01、
// 第 2 个 update 起策略坍缩成「永远全下」，已回滚。
void testTrinalClipFormula() {
    section("Trinal-Clip 负优势放宽");
    const float eps = 0.2f;
    const float d1 = 3.0f;
    auto surrogate = [&](float r, float adv) -> float {
        auto ratio = torch::tensor({r});
        auto a = torch::tensor({adv});
        auto s1 = ratio * a;
        auto s2 = torch::clamp(ratio, 1.0f - eps, 1.0f + eps) * a;
        auto s = torch::min(s1, s2);
        auto dual = torch::clamp(ratio, 1.0f - eps, d1) * a;
        s = torch::where(a < 0, torch::max(s, dual), s);
        return s.item<float>();
    };
    // 正优势：标准 PPO —— r=5 / 2.5 都被截在 1+ε=1.2（不放宽到 δ1）
    CHECK(std::abs(surrogate(5.0f, 1.0f) - 1.2f) < 1e-5f);
    CHECK(std::abs(surrogate(2.5f, 1.0f) - 1.2f) < 1e-5f);
    CHECK(std::abs(surrogate(1.15f, 1.0f) - 1.15f) < 1e-5f);
    CHECK(std::abs(surrogate(0.5f, 1.0f) - 0.5f) < 1e-5f);
    // 负优势：r=5 放宽到 δ1=3（标准 PPO 只会给 −1.2）
    CHECK(std::abs(surrogate(5.0f, -1.0f) + 3.0f) < 1e-5f);
    // 负优势但 ratio 未触及 δ1：原样
    CHECK(std::abs(surrogate(2.5f, -1.0f) + 2.5f) < 1e-5f);
    // 负优势且 r < 1−ε：下界 1−ε
    CHECK(std::abs(surrogate(0.5f, -1.0f) + 0.8f) < 1e-5f);
}

// 脚本教师：分支续演的价值必须确定、有限、看牌。
void testTeacher() {
    section("脚本教师");

    const texas::Card opp[2] = {C("Kc"), C("Qc")};
    // 公共牌在开局一次发定；makeState 必须带上完整的五张，否则全下后的
    // 摊牌会拿到五张 0 号牌。
    const texas::Card board[5] = {C("3s"), C("4d"), C("8c"), C("9h"), C("Jh")};

    auto evalAt = [&](const char* a, const char* b) {
        const texas::Card hole[2] = {C(a), C(b)};
        const texas::HUState s = texas::makeState(hole, opp, board, 0);
        std::array<float, texas::kNumActions> q;
        texas::teacherActionValues(s, 0, q);
        return std::make_pair(s, q);
    };

    auto [sAA, qAA] = evalAt("Ah", "Ad");
    auto [s72, q72] = evalAt("7h", "2d");

    // 弃牌的价值是确定值：-已经投入的筹码 / 起始筹码。
    CHECK_NEAR(qAA[texas::kSlotFold], -double(texas::kSmallBlind) / double(texas::kStartingStack),
               1e-6);

    // 每个合法 slot 都有有限值；非法 slot 留 0。
    texas::LegalMove lm[texas::kNumActions];
    const int n = texas::legalMoves(sAA, lm);
    std::array<bool, texas::kNumActions> legal{};
    for (int i = 0; i < n; ++i) legal[lm[i].slot] = true;
    for (int slot = 0; slot < texas::kNumActions; ++slot) {
        if (!legal[slot]) {
            CHECK(qAA[slot] == 0.0f);
            continue;
        }
        CHECK(std::isfinite(qAA[slot]));
        CHECK(qAA[slot] >= -1.01f && qAA[slot] <= 1.01f);
    }

    // 同样的局面重复算，结果逐位一致（教师是确定性的，没有发牌/随机性方差）。
    std::array<float, texas::kNumActions> qAgain;
    texas::teacherActionValues(sAA, 0, qAgain);
    for (int slot = 0; slot < texas::kNumActions; ++slot) {
        CHECK(qAgain[slot] == qAA[slot]);
    }

    // 教师必须看牌：同样的对手底牌和公共牌，AA 的全下价值高于 72o。
    CHECK(qAA[texas::kSlotAllIn] > q72[texas::kSlotAllIn]);
    std::printf("  AA jam=%.4f fold=%.4f | 72o jam=%.4f fold=%.4f\n",
                qAA[texas::kSlotAllIn], qAA[texas::kSlotFold], q72[texas::kSlotAllIn],
                q72[texas::kSlotFold]);
}

void testLeague() {
    section("两级历史池");
    using texas::HistoricalPool;
    using texas::Snapshot;

    auto mk = [](int u) {
        auto s = std::make_shared<Snapshot>();
        s->update = u;
        return s;
    };

    // 1) recent 严格只留最后 recentCap 个，且保持时间顺序
    HistoricalPool pool;
    const int recentCap = 8;
    const int archiveCap = 16;
    for (int u = 1; u <= 40; ++u) pool.push(mk(u), recentCap, archiveCap);
    CHECK(int(pool.recent.size()) == recentCap);
    CHECK(int(pool.archive.size()) <= archiveCap);
    CHECK(!pool.archive.empty());
    CHECK(pool.size() == pool.recent.size() + pool.archive.size());
    bool recentOrdered = true;
    for (size_t i = 1; i < pool.recent.size(); ++i) {
        if (pool.recent[i]->update <= pool.recent[i - 1]->update) recentOrdered = false;
    }
    CHECK(recentOrdered);
    CHECK(pool.recent.back()->update == 40);
    CHECK(pool.recent.front()->update == 40 - recentCap + 1);

    // 2) archive 永不整体丢弃最老的快照，且时刻递增
    CHECK(pool.archive.front()->update == 1);
    CHECK(pool.archive.back()->update == 40);
    bool archiveOrdered = true;
    for (size_t i = 1; i < pool.archive.size(); ++i) {
        if (pool.archive[i]->update <= pool.archive[i - 1]->update) archiveOrdered = false;
    }
    CHECK(archiveOrdered);

    // 3) 隔一个丢一个 = 保留间隔翻倍：archive 从老到新是"越老越稀、越新越密"，
    //    所以相邻时间差序列应当非递增（8,8,4,4,2,2,1,1,…），而不是均匀间隔。
    bool gapsNonIncreasing = true;
    for (size_t i = 2; i < pool.archive.size(); ++i) {
        const int g1 = pool.archive[i - 1]->update - pool.archive[i - 2]->update;
        const int g2 = pool.archive[i]->update - pool.archive[i - 1]->update;
        if (g2 > g1) gapsNonIncreasing = false;
    }
    CHECK(gapsNonIncreasing);

    // 4) at() 的边界必须是 nullptr，不能越界读
    CHECK(pool.at(0, 0) == pool.recent[0].get());
    CHECK(pool.at(1, 0) == pool.archive[0].get());
    CHECK(pool.at(0, -1) == nullptr);
    CHECK(pool.at(0, recentCap) == nullptr);
    CHECK(pool.at(1, int(pool.archive.size())) == nullptr);
    CHECK(pool.at(7, 0) == nullptr);

    // 5) recentCap = 0 时只有 archive
    HistoricalPool onlyArchive;
    for (int u = 1; u <= 5; ++u) onlyArchive.push(mk(u), 0, archiveCap);
    CHECK(onlyArchive.recent.empty());
    CHECK(onlyArchive.archive.size() == 5);
    CHECK(!onlyArchive.empty());

    // 6) 空池
    HistoricalPool emptyPool;
    CHECK(emptyPool.empty());
    CHECK(emptyPool.size() == 0);
    CHECK(emptyPool.at(0, 0) == nullptr);

    // 7) R63 P0-4：权重向量与快照队列同步维护。push/淘汰/瘦身之后
    //    recentW/archiveW 的长度必须与队列一致，新快照权重 1.0（中性）。
    HistoricalPool wpool;
    for (int u = 1; u <= 40; ++u) wpool.push(mk(u), 4, 8);
    CHECK(wpool.recentW.size() == wpool.recent.size());
    CHECK(wpool.archiveW.size() == wpool.archive.size());
    bool weightsNeutral = true;
    for (double w : wpool.recentW) {
        if (w != 1.0) weightsNeutral = false;
    }
    for (double w : wpool.archiveW) {
        if (w != 1.0) weightsNeutral = false;
    }
    CHECK(weightsNeutral);
    // 赋非中性权重后再 push：recent 淘汰最老的同时淘汰对应权重，新权重 1.0。
    for (size_t i = 0; i < wpool.recentW.size(); ++i) wpool.recentW[i] = double(i + 2);
    wpool.push(mk(41), 4, 8);
    CHECK(wpool.recentW.size() == wpool.recent.size());
    CHECK(wpool.recentW.back() == 1.0);
    CHECK(wpool.recentW.front() == 3.0);  // 旧 [2,3,4,5] 淘汰 2 → [3,4,5,1]
    // archive 瘦身保留偶数位：权重必须与保留的快照一一对应。
    HistoricalPool apool;
    for (int u = 1; u <= 4; ++u) apool.push(mk(u), 0, 4);
    for (size_t i = 0; i < apool.archiveW.size(); ++i) apool.archiveW[i] = double(i + 1);
    apool.push(mk(5), 0, 4);  // size 5 > 4 → 隔一丢一：保留 0,2,4 位（update 1,3,5）
    CHECK(int(apool.archive.size()) == 3);
    CHECK(apool.archiveW.size() == 3);
    CHECK(apool.archive[0]->update == 1 && apool.archiveW[0] == 1.0);
    CHECK(apool.archive[1]->update == 3 && apool.archiveW[1] == 3.0);
    CHECK(apool.archive[2]->update == 5 && apool.archiveW[2] == 1.0);
}

// ---------------------------------------------------------------- 动作级集成

// 集成把成员模型的 masked softmax 概率平均后再采样。把同一个模型（同权重
// 的克隆）当额外成员时，平均不改变分布，走集成路径的逐手结果必须和单模型
// **逐位相同**——这一条同时钉住"多跑几遍前向不会改变采样流"。
void testEnsemble() {
    section("动作级集成");

    texas::nn::ModelConfig mc;
    texas::nn::Actor actors[2];
    texas::nn::Actor dup[2];
    texas::nn::Critic critics[2];
    for (int s = 0; s < 2; ++s) {
        actors[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        critics[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc));
        dup[s] = texas::nn::cloneActor(actors[s]);
    }

    const texas::EvalResult single = texas::evalVsRule(actors, 60, 9911, 8);

    // 1) 空团队 = 原来的单模型路径
    const texas::EvalResult solo = texas::evalTeamVsRule(texas::EvalTeam::of(actors), 60, 9911, 8);
    CHECK_NEAR(solo.chipsPerHand, single.chipsPerHand, 1e-12);
    CHECK_NEAR(solo.stderr, single.stderr, 1e-12);

    // 2) 同权重克隆当额外成员：概率平均是恒等变换，结果必须逐位一致
    texas::EvalTeam team = texas::EvalTeam::of(actors);
    for (int s = 0; s < 2; ++s) {
        team.extra[s][0] = &dup[s];
        team.extraCount[s] = 1;
    }
    const texas::EvalResult ens = texas::evalTeamVsRule(team, 60, 9911, 8);
    CHECK(ens.hands == single.hands);
    CHECK_NEAR(ens.chipsPerHand, single.chipsPerHand, 1e-12);
    CHECK_NEAR(ens.stderr, single.stderr, 1e-12);
    CHECK_NEAR(ens.bbPer100, single.bbPer100, 1e-12);

    // 3) 团队成员的 critic 不参与：集成只影响采样，不影响记录口径
    CHECK(ens.hands == 60 * 2);
}

// ---------------------------------------------------------------- 尖自对局

// selfSharpProb=1 时每局都必须有一个座位按部署温度当对手，另一个座位照常
// 学习；两边的转移都要记下来（和快照对手同一口径），不能让牌局空转。
void testSharpSelfPlay() {
    section("尖自对局");

    texas::nn::ModelConfig mc;
    texas::ModelSet models;
    for (int s = 0; s < 2; ++s) {
        models.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        models.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc));
    }

    texas::RolloutConfig cfg;
    cfg.games = 12;
    cfg.seed = 777;
    cfg.historicalProb = 0.0f;
    cfg.ruleProb = 0.0f;
    cfg.randomProb = 0.0f;
    cfg.proProb = 0.0f;
    cfg.searchProb = 0.0f;
    cfg.selfSharpProb = 1.0f;
    cfg.selfSharpTemp = 0.1f;
    cfg.oracleReward = false;
    cfg.teacher = false;

    std::array<std::vector<texas::Transition>, 2> tr;
    texas::RolloutStats stats;
    texas::collectRollout(models, nullptr, cfg, tr, stats);

    CHECK(stats.games == 12);
    CHECK(stats.vsSelfSharp == 12);  // 每局都有一个尖对手座位
    CHECK(stats.vsLatest == 0);
    CHECK(!tr[0].empty());
    CHECK(!tr[1].empty());
    // 动作槽必须在合法范围内，logp 有限：尖对手的转移也走了正常提取路径。
    for (int s = 0; s < 2; ++s) {
        for (const texas::Transition& t : tr[static_cast<size_t>(s)]) {
            CHECK(t.action >= 0 && t.action < texas::kNumActions);
            CHECK(std::isfinite(t.logp));
        }
    }
}

// ---------------------------------------------------------------- 联赛里的冻结对手

// mixedFrozen + extraOpponentProb=1：每局都应该是"固定对手 vs 当前策略"，
// 但走联赛路径（不是纯 BR），统计里 vsExtra 必须等于局数。
void testMixedFrozen() {
    section("联赛冻结对手");

    texas::nn::ModelConfig mc;
    texas::ModelSet models;
    texas::nn::Actor extra[2];
    for (int s = 0; s < 2; ++s) {
        models.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        models.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc));
        extra[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
    }

    texas::RolloutConfig cfg;
    cfg.games = 10;
    cfg.seed = 4321;
    cfg.historicalProb = 0.0f;
    cfg.ruleProb = 0.0f;
    cfg.randomProb = 0.0f;
    cfg.proProb = 0.0f;
    cfg.searchProb = 0.0f;
    cfg.mixedFrozen = true;
    cfg.extraOpponentProb = 1.0f;
    cfg.fixedOpponent[0] = &extra[0];
    cfg.fixedOpponent[1] = &extra[1];
    cfg.fixedOpponentTemp = 0.1f;
    cfg.oracleReward = false;
    cfg.teacher = false;

    std::array<std::vector<texas::Transition>, 2> tr;
    texas::RolloutStats stats;
    texas::collectRollout(models, nullptr, cfg, tr, stats);

    CHECK(stats.games == 10);
    CHECK(stats.vsExtra == 10);
    CHECK(stats.vsLatest == 0);
    CHECK(!tr[0].empty());
    CHECK(!tr[1].empty());
}

// ---------------------------------------------------------------- 学习座位偏置

// learnerBBProb=1：联赛局（这里全是规则机器人）里学习座位永远坐 BB，
// 规则机器人的 SB 座位不记录样本，所以 out[0] 必须为空、out[1] 非空。
void testLearnerSeatBias() {
    section("学习座位偏置");

    texas::nn::ModelConfig mc;
    texas::ModelSet models;
    for (int s = 0; s < 2; ++s) {
        models.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        models.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc));
    }

    auto run = [&](float bbProb) {
        texas::RolloutConfig cfg;
        cfg.games = 8;
        cfg.seed = 2468;
        cfg.historicalProb = 0.0f;
        cfg.ruleProb = 1.0f;
        cfg.randomProb = 0.0f;
        cfg.proProb = 0.0f;
        cfg.searchProb = 0.0f;
        cfg.learnerBBProb = bbProb;
        cfg.oracleReward = false;
        cfg.teacher = false;
        std::array<std::vector<texas::Transition>, 2> tr;
        texas::RolloutStats stats;
        texas::collectRollout(models, nullptr, cfg, tr, stats);
        return std::make_pair(tr, stats);
    };

    const auto allBb = run(1.0f);
    CHECK(allBb.second.vsRule == 8);
    CHECK(allBb.first[0].empty());
    CHECK(!allBb.first[1].empty());

    const auto allSb = run(0.0f);
    CHECK(allSb.second.vsRule == 8);
    CHECK(!allSb.first[0].empty());
    CHECK(allSb.first[1].empty());
}

// ---------------------------------------------------------------- 同牌对调

// duplicateDeals：每两局成一对，底牌互换、其他（公共牌/筹码/行动权）相同。
void testDuplicateDeals() {
    section("同牌对调");

    texas::nn::ModelConfig mc;
    texas::ModelSet models;
    for (int s = 0; s < 2; ++s) {
        models.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        models.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc));
    }

    texas::RolloutConfig cfg;
    cfg.games = 8;
    cfg.seed = 12345;
    cfg.historicalProb = 0.0f;
    cfg.ruleProb = 0.0f;
    cfg.randomProb = 0.0f;
    cfg.proProb = 0.0f;
    cfg.searchProb = 0.0f;
    cfg.oracleReward = false;
    cfg.teacher = false;
    cfg.duplicateDeals = true;

    std::vector<texas::HUState> deals;
    cfg.initialDeals = &deals;
    std::array<std::vector<texas::Transition>, 2> tr;
    texas::RolloutStats stats;
    texas::collectRollout(models, nullptr, cfg, tr, stats);

    CHECK(deals.size() == 8);
    for (size_t i = 0; i + 1 < deals.size(); i += 2) {
        const texas::HUState& a = deals[i];
        const texas::HUState& b = deals[i + 1];
        CHECK(a.hole[0][0] == b.hole[1][0]);
        CHECK(a.hole[0][1] == b.hole[1][1]);
        CHECK(a.hole[1][0] == b.hole[0][0]);
        CHECK(a.hole[1][1] == b.hole[0][1]);
        for (int k = 0; k < 5; ++k) CHECK(a.board[k] == b.board[k]);
        for (int s = 0; s < 2; ++s) {
            CHECK(a.stack[s] == b.stack[s]);
            CHECK(a.total[s] == b.total[s]);
        }
        CHECK(a.toAct == b.toAct);
        CHECK(a.street == b.street);
    }
}

// ---------------------------------------------------------------- 策略内搜索

// 搜索返回的必须是合法动作：同类型槽位、金额落在该槽位的合法区间里。
// 这条不变式保证"部署时搜索"不会把非法动作打到真实牌局上。
void testPolicySearch() {
    section("策略内搜索");

    texas::nn::ModelConfig mc;
    texas::nn::Actor actors[2];
    for (int s = 0; s < 2; ++s) {
        actors[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
    }

    texas::Rng rng(4242);
    int illegal = 0;
    int checked = 0;
    for (int t = 0; t < 40; ++t) {
        texas::HUState g = texas::dealNewHand(rng);
        const int steps = int(rng() % 6);
        for (int i = 0; i < steps && !g.terminal(); ++i) {
            texas::LegalMove lm[texas::kNumActions];
            const int n = texas::legalMoves(g, lm);
            if (n <= 0) break;
            texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
        }
        if (g.terminal()) continue;
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(g, lm);
        if (n <= 0) continue;
        const texas::Move mv = texas::policySearchMove(actors, actors + 1, g, g.toAct, 2, rng, 4);
        ++checked;
        bool ok = false;
        for (int i = 0; i < n; ++i) {
            if (lm[i].mv.kind != mv.kind) continue;
            if (mv.kind == texas::MK_RAISE || mv.kind == texas::MK_ALLIN) {
                ok = (mv.to >= int(lm[i].mv.to) && mv.to <= lm[i].toHi);
            } else {
                ok = true;
            }
            if (ok) break;
        }
        if (!ok) ++illegal;
    }
    CHECK(illegal == 0);
    CHECK(checked > 10);
}

// 河牌范围条件化搜索：给"对手最近动作"的后验权重后，返回的仍必须是合法
// 动作，并且同一随机种子下可逐位复现（部署与外部对局都要可复现）。
void testRangeSearch() {
    section("河牌范围条件化搜索");

    texas::nn::ModelConfig mc;
    texas::nn::Actor actors[2];
    for (int s = 0; s < 2; ++s) {
        actors[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
    }

    texas::Rng rng(9091);
    texas::HUState st;
    // 翻前 b200c、三条街各 kbXc，河牌对手下注 1400，轮到我们（BB）决策。
    // R70：对手的下注必须落在固定 5 档上（pot=2800、need=0 ⇒ 档位
    // {1400, 2100, 2800, 4200, 5600}），1600 这种金额已不再可表达。
    CHECK(texas::buildSlumbotState("b200c/kb400c/kb800c/kb1400", "Qs", "8h",
                                   {"Kd", "7c", "2s", "9d", "3h"}, /*clientPos=*/0, rng, st));
    CHECK(st.boardN == 5);
    CHECK(st.toAct == 1);

    // 对手"下注 1600"之前的那个状态（河牌、轮到对手），以及它对应的动作槽。
    texas::RangeObs last;
    CHECK(texas::buildSlumbotState("b200c/kb400c/kb800c/k", "Qs", "8h",
                                   {"Kd", "7c", "2s", "9d", "3h"}, /*clientPos=*/0, rng,
                                   last.pre));
    CHECK(last.pre.boardN == 5);
    CHECK(last.pre.toAct == 0);
    texas::LegalMove olm[texas::kNumActions];
    const int on = texas::legalMoves(last.pre, olm);
    for (int i = 0; i < on; ++i) {
        if (olm[i].slot < texas::kSlotSize0) continue;
        if (1400 == int(olm[i].mv.to)) last.slot = olm[i].slot;  // 固定档：精确匹配
    }
    last.valid = (last.slot >= 0);
    CHECK(last.valid);

    // 合法性 + 可复现（同一随机流两次调用给同一个动作）。
    auto legal = [&](const texas::Move& mv) {
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(st, lm);
        for (int i = 0; i < n; ++i) {
            if (lm[i].mv.kind != mv.kind) continue;
            if (mv.kind == texas::MK_RAISE || mv.kind == texas::MK_ALLIN) {
                if (mv.to >= int(lm[i].mv.to) && mv.to <= lm[i].toHi) return true;
            } else {
                return true;
            }
        }
        return false;
    };
    texas::Rng r1(777), r2(777);
    const texas::Move a1 = texas::policySearchMove(actors, actors + 1, st, st.toAct, 4, r1, 4,
                                                   &last, &actors[0]);
    const texas::Move a2 = texas::policySearchMove(actors, actors + 1, st, st.toAct, 4, r2, 4,
                                                   &last, &actors[0]);
    CHECK(legal(a1));
    CHECK(a1.kind == a2.kind && a1.to == a2.to);

    // qOut 是给专家迭代当教师标签用的：必须和返回动作一致（返回的就是
    // 加权 Q 最大的槽），非法槽保持 0。
    texas::Rng r4(777);
    std::array<float, texas::kNumActions> q{};
    const texas::Move a4 = texas::policySearchMove(actors, actors + 1, st, st.toAct, 4, r4, 4,
                                                   &last, &actors[0], &q);
    CHECK(a4.kind == a1.kind && a4.to == a1.to);
    texas::LegalMove lm2[texas::kNumActions];
    const int n2 = texas::legalMoves(st, lm2);
    bool anyZeroIllegal = false;
    for (int a = 0; a < texas::kNumActions; ++a) {
        bool isLegal = false;
        for (int i = 0; i < n2; ++i) {
            if (lm2[i].slot == a) isLegal = true;
        }
        if (!isLegal && q[static_cast<size_t>(a)] != 0.0f) anyZeroIllegal = true;
    }
    CHECK(!anyZeroIllegal);
    int qBest = -1;
    float qBestV = -1e30f;
    for (int i = 0; i < n2; ++i) {
        const float v = q[static_cast<size_t>(lm2[i].slot)];
        if (v > qBestV) {
            qBestV = v;
            qBest = i;
        }
    }
    CHECK(qBest >= 0);
    const texas::Move& qmv = lm2[qBest].mv;
    CHECK(qmv.kind == a4.kind);
    if (a4.kind == texas::MK_RAISE || a4.kind == texas::MK_ALLIN) {
        CHECK(a4.to >= int(qmv.to) && a4.to <= lm2[qBest].toHi);
    }

    // 无 RangeObs 时仍是均匀搜索，同样必须合法。
    texas::Rng r3(777);
    const texas::Move a3 = texas::policySearchMove(actors, actors + 1, st, st.toAct, 4, r3, 4);
    CHECK(legal(a3));

    // 鲁棒搜索：同一批对手底牌分别按自身 actor / solid / shark 三种模型续演，
    // 每个根动作取最坏情况 EV。必须合法、且同一随机种子逐位可复现。
    texas::Rng r5(777), r6(777);
    const texas::Move b1 = texas::policySearchRobustMove(actors, actors + 1, st, st.toAct, 4, r5, 4,
                                                        &last, &actors[0]);
    const texas::Move b2 = texas::policySearchRobustMove(actors, actors + 1, st, st.toAct, 4, r6, 4,
                                                        &last, &actors[0]);
    CHECK(legal(b1));
    CHECK(b1.kind == b2.kind && b1.to == b2.to);
}

// ---------------------------------------------------------------- Slumbot 状态重建

// Slumbot 的动作串（b200c/kb400）必须能无歧义地还原成本地 HUState：
// 本街投入、底池、行动权、公共牌张数都要对上。
void testSlumbotState() {
    section("Slumbot 状态重建");

    texas::Rng rng(2026);
    texas::HUState st;

    // 翻前：SB 加注到 200，BB 跟注；翻牌 BB 过牌，SB 下注 400，轮到 BB。
    CHECK(texas::buildSlumbotState("b200c/kb400",
                                   "Qs", "8h", {"Kd", "7c", "2s"}, /*clientPos=*/0, rng, st));
    CHECK(st.street == texas::ST_FLOP);
    CHECK(st.boardN == 3);
    CHECK(st.hole[1][0] == texas::parseCard("Qs"));
    CHECK(st.hole[1][1] == texas::parseCard("8h"));
    CHECK(st.toAct == 1);                    // BB = 我们
    CHECK(int(st.contrib[0]) == 400);        // SB 本街下注 400
    CHECK(int(st.contrib[1]) == 0);
    CHECK(st.pot() == 800);                  // 400（翻前）+ 400（翻牌）
    CHECK(int(st.total[0]) == 600);
    CHECK(int(st.total[1]) == 200);

    // 翻前直接全下跟注：b20000c///（ACPC 里空街用 / 表示）
    CHECK(texas::buildSlumbotState("b20000c///", "Ah", "Ad", {}, /*clientPos=*/0, rng, st));
    CHECK(st.finished == 1);
    CHECK(int(st.total[0]) == texas::kStartingStack);
    CHECK(int(st.total[1]) == texas::kStartingStack);
    CHECK(st.pot() == 2 * texas::kStartingStack);

    // 非法输入必须拒绝，而不是构造出一个坏状态
    texas::HUState bad;
    CHECK(!texas::buildSlumbotState("b200c/kb400", "Qs", "Qs", {"Kd"}, 0, rng, bad));
    CHECK(!texas::buildSlumbotState("b200c/kb400", "Qs", "8h", {"Qs"}, 0, rng, bad));
    CHECK(!texas::buildSlumbotState("zzz", "Qs", "8h", {}, 0, rng, bad));

    // 重建后的状态可以直接喂给 policyMove，返回的必须是合法动作
    if (texas::buildSlumbotState("b200c/kb400", "Qs", "8h", {"Kd", "7c", "2s"}, 0, rng, st)) {
        texas::nn::ModelConfig mc;
        texas::nn::Actor a[2];
        for (int s = 0; s < 2; ++s) {
            a[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc));
        }
        const texas::Move mv = texas::policyMove(&a[0], &a[1], st, rng, 0.1f);
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(st, lm);
        bool ok = false;
        for (int i = 0; i < n; ++i) {
            if (lm[i].mv.kind != mv.kind) continue;
            if (mv.kind == texas::MK_RAISE || mv.kind == texas::MK_ALLIN) {
                ok = (mv.to >= int(lm[i].mv.to) && mv.to <= lm[i].toHi);
            } else {
                ok = true;
            }
            if (ok) break;
        }
        CHECK(ok);
    }
}

// 部署时要算 rangeEq，需要从动作串里认出"对手最近一次决策"：动作前状态 +
// 对手实际打出的动作槽。选错动作（例如把我们的过牌当成对手的）会让似然
// 条件化到错误的范围上，所以这里逐例钉死。
void testSlumbotLastOpp() {
    section("Slumbot 对手最近决策重建");

    texas::Rng rng(2026);
    texas::RangeObs last;

    // 翻前 SB（对手）加注到 200，我们跟注，翻牌 BB（我们）过牌，SB 下注 400。
    // 最后一次对手决策 = 翻牌的 b400。
    texas::HUState st;
    CHECK(texas::buildSlumbotState("b200c/kb400", "Qs", "8h", {"Kd", "7c", "2s"},
                                   /*clientPos=*/0, rng, st));
    CHECK(st.toAct == 1);
    CHECK(texas::slumbotLastOppDecision("b200c/kb400", "Qs", "8h", {"Kd", "7c", "2s"},
                                        /*clientPos=*/0, rng, last));
    CHECK(last.valid);
    CHECK(last.pre.street == texas::ST_FLOP);
    CHECK(int(last.pre.toAct) == 0);                 // 对手 = SB
    CHECK(int(last.pre.contrib[0]) == 0);            // 下注前本街还没投钱
    CHECK(last.slot >= texas::kSlotSize0);           // 是一个加注尺寸槽
    CHECK(texas::slotOfMove(last.pre, texas::makeRaise(last.pre, 400, 0)) == last.slot);

    // 行动串末尾是我们自己的动作（翻牌我们过牌）：最近一次对手决策仍是翻前的开牌。
    CHECK(texas::slumbotLastOppDecision("b200c/k", "Qs", "8h", {"Kd", "7c", "2s"},
                                        /*clientPos=*/0, rng, last));
    CHECK(last.valid);
    CHECK(last.pre.street == texas::ST_PREFLOP);
    CHECK(int(last.pre.toAct) == 0);
    CHECK(last.slot >= texas::kSlotSize0);

    // 我们还没行动（对手刚开牌）：最近一次对手决策就是这次开牌。
    CHECK(texas::slumbotLastOppDecision("b200", "Qs", "8h", {}, /*clientPos=*/0, rng, last));
    CHECK(last.valid);
    CHECK(last.pre.street == texas::ST_PREFLOP);
    CHECK(last.slot >= texas::kSlotSize0);

    // clientPos=1（我们是 SB，翻前先行动）：空动作串没有对手决策。
    CHECK(!texas::slumbotLastOppDecision("", "Qs", "8h", {}, /*clientPos=*/1, rng, last));
    // 对手全下（SB 推 b20000）对应全下槽，不能被当成 check-call。
    CHECK(texas::slumbotLastOppDecision("b20000c", "Qs", "8h", {}, /*clientPos=*/0, rng, last));
    CHECK(last.valid);
    CHECK(last.slot == texas::kSlotAllIn);

    // 双方最近一次决策（转牌求解器要双方范围）。
    texas::RangeObs lastOpp, lastSelf;
    CHECK(texas::slumbotLastDecisions("b200c/kb400", "Qs", "8h", {"Kd", "7c", "2s"},
                                      /*clientPos=*/0, rng, lastOpp, lastSelf));
    CHECK(lastOpp.valid);
    CHECK(lastSelf.valid);
    CHECK(lastOpp.pre.street == texas::ST_FLOP);      // 对手最近决策 = 翻牌 b400
    CHECK(int(lastOpp.pre.toAct) == 0);
    CHECK(lastSelf.pre.street == texas::ST_FLOP);     // 我们最近决策 = 翻牌过牌
    CHECK(int(lastSelf.pre.toAct) == 1);
    CHECK(texas::isCheckCallSlot(lastSelf.slot));
    // 我们还没行动过：只有对手决策。
    CHECK(texas::slumbotLastDecisions("b200", "Qs", "8h", {}, /*clientPos=*/0, rng, lastOpp,
                                      lastSelf));
    CHECK(lastOpp.valid);
    CHECK(!lastSelf.valid);
}

// ---------------------------------------------------------------- 全下 EV 调整
// 河牌前全下用全下时的胜率折算底池：AA 打 KK 翻前全下，调整值应接近
// 0.82 × 40000 − 20000；河牌全下或弃牌则不调整。
void testAllinAdjusted() {
    section("全下 EV 调整");

    texas::Card aa[2] = {texas::parseCard("As"), texas::parseCard("Ah")};
    texas::Card kk[2] = {texas::parseCard("Ks"), texas::parseCard("Kh")};
    texas::Card board[5] = {texas::parseCard("2c"), texas::parseCard("7d"),
                            texas::parseCard("9s"), texas::parseCard("Jc"),
                            texas::parseCard("3d")};

    // 翻前全下：b20000c（小盲全下，大盲跟）。clientPos=1 = 我们是小盲。
    double adj = -123.0;
    CHECK(texas::allinAdjustedWinnings("b20000c", aa, kk, board, /*clientPos=*/1,
                                       texas::kStartingStack, adj));
    CHECK(adj > 10000.0 && adj < 15000.0);  // 0.817×40000−20000 ≈ 12700

    // 弃牌结束：没有全下，不调整，adj 保持原值。
    double keep = -456.0;
    CHECK(!texas::allinAdjustedWinnings("f", aa, kk, board, 1, -50, keep));
    CHECK_NEAR(keep, -456.0, 1e-12);

    // 转牌全下且我们拿着皇家同花顺：胜率 1，调整值 = 底池 − 投入。
    texas::Card royal[2] = {texas::parseCard("Th"), texas::parseCard("2c")};
    texas::Card nines[2] = {texas::parseCard("9s"), texas::parseCard("9d")};
    texas::Card royalBoard[5] = {texas::parseCard("Ah"), texas::parseCard("Kh"),
                                 texas::parseCard("Qh"), texas::parseCard("Jh"),
                                 texas::parseCard("3d")};
    // 三条街投满 20000，底池 40000；胜率 1 → 调整值 = 40000−20000。
    double lock = 0.0;
    CHECK(texas::allinAdjustedWinnings("b200c/kb1000c/kb20000c", royal, nines, royalBoard,
                                       /*clientPos=*/1, 2 * texas::kStartingStack, lock));
    CHECK_NEAR(lock, double(texas::kStartingStack), 1e-9);
}

// ---------------------------------------------------------------- 任意金额

// R70：动作空间改成论文的 nb=9（fold / check / call / 5 档固定加注 / all-in）。
// 这一节钉住的是**新**语义：
//   1) 5 档是固定金额（callTo + f×(pot+need)，f ∈ {0.5,0.75,1,1.5,2}），
//      单点、严格单调、落在 [minRaiseTo, maxRaiseTo)；
//   2) 全下单独占一槽（to == toHi == maxRaiseTo）；
//   3) need>0 出 fold+call，need==0 只出 check（没有 fold）；
//   4) 槽位号 == 动作张量列号（逐位一致）。
// 底层规则引擎仍然接受任意合法整数金额（ACPC 口径），只是**策略**只能选这 5 档。
void testAnyAmount() {
    section("任意下注金额");

    texas::Rng rng(2026);
    texas::HUState s = rigged("Ah", "Ad", "Kh", "Kd");  // 翻前，小盲先动

    // 1) 合法区间：最小加注 = 2 个大盲，上限 = 全下
    CHECK(texas::minRaiseTo(s) == 2 * texas::kBigBlind);
    CHECK(texas::maxRaiseTo(s) == texas::kStartingStack);

    // 2) 任意整数金额都合法
    CHECK(texas::canRaiseTo(s, 2 * texas::kBigBlind));
    CHECK(texas::canRaiseTo(s, 1234));
    CHECK(texas::canRaiseTo(s, 7777));
    CHECK(texas::canRaiseTo(s, texas::kStartingStack));
    CHECK(!texas::canRaiseTo(s, 2 * texas::kBigBlind - 1));
    CHECK(!texas::canRaiseTo(s, texas::kStartingStack + 1));
    CHECK(!texas::canRaiseTo(s, 0));
    CHECK(!texas::canRaiseTo(s, -5));

    // 3) 真能执行：加注到 1234，之后的最小加注跟着 1234 重算
    {
        texas::HUState g = s;
        const texas::Move m = texas::makeRaise(g, 1234);
        CHECK(m.kind == texas::MK_RAISE);
        CHECK(int(m.to) == 1234);
        texas::applyMove(g, m, rng);
        CHECK(g.contrib[0] == 1234);
        CHECK(g.lastRaiseTo == 1234);
        CHECK(g.lastRaiseSize == 1234 - texas::kBigBlind);
        CHECK(g.toAct == 1);
        const int nextMin = 1234 + (1234 - texas::kBigBlind);
        CHECK(texas::minRaiseTo(g) == nextMin);
        CHECK(texas::canRaiseTo(g, nextMin));
        CHECK(!texas::canRaiseTo(g, nextMin - 1));
    }

    // 3b) ACPC 的"短全下"：加注额不够最小加注时，把全部筹码推进去仍然合法
    {
        texas::HUState g = s;
        texas::applyMove(g, texas::makeRaise(g, 15000), rng);  // 小盲加到 15000
        CHECK(g.toAct == 1);
        const int hi = texas::maxRaiseTo(g);
        const int lo = texas::minRaiseTo(g);
        CHECK(lo == hi);              // 凑不出完整最小加注 -> 最小加注被钳到全部筹码
        CHECK(texas::isRaisePossible(g));
        CHECK(texas::canRaiseTo(g, hi));   // 全下这一档仍然合法（ACPC 的短全下）
        CHECK(!texas::canRaiseTo(g, hi - 1));
        CHECK(texas::makeRaise(g, hi).kind == texas::MK_ALLIN);
        CHECK(texas::makeRaise(g, hi).to == hi);
    }

    // 4) makeRaise 的钳位与全下退化
    CHECK(texas::makeRaise(s, 1).to == 2 * texas::kBigBlind);
    CHECK(texas::makeRaise(s, texas::kStartingStack).kind == texas::MK_ALLIN);
    CHECK(texas::makeRaise(s, texas::kStartingStack + 500).kind == texas::MK_ALLIN);

    // 5) R70 固定 5 档：单点金额、严格单调、落在 [最小加注, 全下)，
    //    全下单独占一槽。
    {
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(s, lm);
        CHECK(n <= texas::kNumActions);

        bool slotUsed[texas::kNumActions] = {false};
        int sizes = 0;
        int prevTo = -1;
        const int lo = texas::minRaiseTo(s);
        const int hi = texas::maxRaiseTo(s);
        int allInTo = -1;
        for (int i = 0; i < n; ++i) {
            CHECK(!slotUsed[lm[i].slot]);
            slotUsed[lm[i].slot] = true;
            if (lm[i].slot == texas::kSlotAllIn) {
                allInTo = int(lm[i].mv.to);
                CHECK(lm[i].mv.kind == texas::MK_ALLIN);
                CHECK(int(lm[i].mv.to) == lm[i].toHi);  // all-in：to == toHi
                CHECK(allInTo == hi);                   // 全下额 == maxRaiseTo
                continue;
            }
            if (lm[i].slot < texas::kSlotSize0) continue;
            CHECK(lm[i].mv.kind == texas::MK_RAISE);
            CHECK(int(lm[i].mv.to) == lm[i].toHi);  // 固定单点：to == toHi
            CHECK(int(lm[i].mv.to) >= lo);          // >= 最小加注
            CHECK(int(lm[i].mv.to) < hi);           // < 全下额（全下归 all-in 槽）
            CHECK(int(lm[i].mv.to) > prevTo);       // 严格单调递增
            prevTo = int(lm[i].mv.to);
            ++sizes;
        }
        CHECK(sizes > 0);
        CHECK(sizes <= texas::kMaxSizes);
        CHECK(allInTo == hi);
    }

    // 6) 可达金额 = 固定档位集合（不再是连续区间）。
    //    翻前首个决策必须是 {200,250,300,400,500}：
    //    pot=150, need=50, callTo=100, unit=pot+need=200
    //    => 100 + {0.5,0.75,1,1.5,2}×200 = {200,250,300,400,500}
    {
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(s, lm);
        std::set<int> sizesTo;
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot < texas::kSlotSize0 || lm[i].slot >= texas::kSlotAllIn) continue;
            sizesTo.insert(int(lm[i].mv.to));
            // 落点唯一：同一档 toHi == to，amountInBand 退化为恒等。
            CHECK(texas::amountInBand(int(lm[i].mv.to), lm[i].toHi, 0.37) ==
                  int(lm[i].mv.to));
        }
        const int expect[5] = {200, 250, 300, 400, 500};
        CHECK(sizesTo.size() == 5);
        for (int i = 0; i < 5; ++i) CHECK(sizesTo.count(expect[i]) == 1);
        CHECK(sizesTo.count(1234) == 0);  // 不再有"任意金额"这一说
    }

    // 7) amountInBand：单调性保留；lo==hi 时退化为恒等（固定 5 档的落点）。
    {
        const int lo = 500;
        const int hi = 5000;
        CHECK(texas::amountInBand(lo, hi, 0.0) == lo);
        CHECK(texas::amountInBand(lo, hi, 1.0) == hi);

        std::set<int> vals;
        int prev = 0;
        bool mono = true;
        for (int i = 0; i <= 10000; ++i) {
            const int a = texas::amountInBand(lo, hi, double(i) / 10000.0);
            if (a < prev) mono = false;
            if (a < lo || a > hi) mono = false;
            prev = a;
            vals.insert(a);
        }
        CHECK(mono);
        CHECK(vals.size() > 3000);  // 上限 4501 个整数，覆盖了大部分
        CHECK(vals.count(lo) == 1);
        CHECK(vals.count(hi) == 1);
        // R70：尺寸槽 toHi == to，amountInBand 必须是恒等映射。
        CHECK(texas::amountInBand(300, 300, 0.0) == 300);
        CHECK(texas::amountInBand(300, 300, 0.5) == 300);
        CHECK(texas::amountInBand(300, 300, 1.0) == 300);
    }

    // 8) need>0 时 fold + call 同时出现；need==0 时**只有 check**（不出 fold）。
    {
        texas::HUState g = s;
        texas::LegalMove lm[texas::kNumActions];
        int n = texas::legalMoves(g, lm);
        int nFold = 0, nCheck = 0, nCall = 0, nAllIn = 0;
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot == texas::kSlotFold) ++nFold;
            else if (lm[i].slot == texas::kSlotCheck) ++nCheck;
            else if (lm[i].slot == texas::kSlotCall) ++nCall;
            else if (lm[i].slot == texas::kSlotAllIn) ++nAllIn;
        }
        CHECK(texas::toCall(g, g.toAct) > 0);
        CHECK(nFold == 1);
        CHECK(nCall == 1);
        CHECK(nCheck == 0);   // 有注可跟时不出 check
        CHECK(nAllIn == 1);

        // 小盲跟注后：大盲无注可跟 => 只有 check，没有 fold、没有 call。
        texas::Move call{};
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot == texas::kSlotCall) call = lm[i].mv;
        }
        CHECK(call.kind == texas::MK_CALL);
        texas::applyMove(g, call, rng);
        n = texas::legalMoves(g, lm);
        int f2 = 0, c2 = 0, k2 = 0;
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot == texas::kSlotFold) ++f2;
            else if (lm[i].slot == texas::kSlotCheck) ++k2;
            else if (lm[i].slot == texas::kSlotCall) ++c2;
        }
        CHECK(texas::toCall(g, g.toAct) == 0);
        CHECK(k2 == 1);
        CHECK(f2 == 0);  // 无注可跟时不发弃牌
        CHECK(c2 == 0);
    }

    // 9) 槽位号 == 动作张量列号（逐位一致）。
    {
        CHECK(texas::kNumActions == 9);
        CHECK(texas::kSlotFold == 0);
        CHECK(texas::kSlotCheck == 1);
        CHECK(texas::kSlotCall == 2);
        CHECK(texas::kSlotSize0 == 3);
        CHECK(texas::kSlotAllIn == 8);
        CHECK(texas::kSlotSize0 + texas::kMaxSizes == texas::kSlotAllIn);
        // isCheckCallSlot 同时覆盖 check 与 call（旧的合并槽已拆开）。
        CHECK(texas::isCheckCallSlot(texas::kSlotCheck));
        CHECK(texas::isCheckCallSlot(texas::kSlotCall));
        CHECK(!texas::isCheckCallSlot(texas::kSlotFold));
        CHECK(!texas::isCheckCallSlot(texas::kSlotSize0));
        CHECK(!texas::isCheckCallSlot(texas::kSlotAllIn));
        CHECK(texas::slotKind3(texas::kSlotFold) == 0);
        CHECK(texas::slotKind3(texas::kSlotCheck) == 1);
        CHECK(texas::slotKind3(texas::kSlotCall) == 1);
        CHECK(texas::slotKind3(texas::kSlotSize0) == 2);
        CHECK(texas::slotKind3(texas::kSlotAllIn) == 2);

        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(s, lm);
        std::set<int> slots;
        for (int i = 0; i < n; ++i) {
            CHECK(lm[i].slot >= 0 && lm[i].slot < texas::kNumActions);
            slots.insert(lm[i].slot);
        }
        CHECK(slots.size() == 8);  // need>0：fold + call + 5 档 + all-in
        CHECK(slots.count(texas::kSlotFold) == 1);
        CHECK(slots.count(texas::kSlotCall) == 1);
        CHECK(slots.count(texas::kSlotCheck) == 0);
        CHECK(slots.count(texas::kSlotAllIn) == 1);
        for (int i = 0; i < texas::kMaxSizes; ++i) {
            CHECK(slots.count(texas::slotOfSize(i)) == 1);
        }

        // 动作张量的合法掩码行（行 3）与 legalMoves 的槽位**逐位一致**。
        // 开局无历史时掩码写在街 0 的通道 0。
        texas::Obs obs0;
        texas::encodeObservation(s, obs0, 16);
        std::set<int> maskCols;
        for (int c = 0; c < 9; ++c) {
            if (obs0.actT[0 * 36 + 3 * 9 + static_cast<size_t>(c)] > 0.5f) maskCols.insert(c);
        }
        CHECK(maskCols == slots);
    }

    // 10) 历史动作张量：翻前的"1 倍底池加注"必须写到第 5 列（3+2），
    //     而不是旧口径（delta/pot）下的 1.5 档（第 6 列）。
    {
        texas::HUState g = s;
        texas::LegalMove lm[texas::kNumActions];
        const int n = texas::legalMoves(g, lm);
        texas::Move pot3{};
        for (int i = 0; i < n; ++i) {
            if (lm[i].slot == texas::slotOfSize(2)) pot3 = lm[i].mv;  // f = 1.0 档
        }
        CHECK(pot3.kind == texas::MK_RAISE);
        CHECK(int(pot3.to) == 300);
        texas::applyMove(g, pot3, rng);
        texas::Obs obs;
        texas::encodeObservation(g, obs, 16);
        // 街 0、通道 0、座位 0 行 -> 下标 = 0*36 + 0*9 + 列
        CHECK(obs.actT[0 * 36 + 0 * 9 + 5] > 0.5f);  // 第 5 列（3+2，f=1.0）
        CHECK(obs.actT[0 * 36 + 0 * 9 + 6] < 0.5f);  // 不是第 6 列（旧口径的 1.5 档）
        CHECK(obs.actT[0 * 36 + 0 * 9 + 3] < 0.5f);
    }

    // 8) 胜率机器人的动作也始终合法（它会打任意金额，且比规则机器人更爱加注）
    {
        int illegal = 0;
        for (int t = 0; t < 400; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 6);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::proAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);
    }

    // 9) 规则机器人的金额始终合法，且随底池连续变化（不是固定档位）
    {
        std::set<int> amts;
        int illegal = 0;
        for (int t = 0; t < 3000; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 6);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::ruleAgentMove(g, rng);
            if (m.kind == texas::MK_RAISE || m.kind == texas::MK_ALLIN) {
                if (!texas::canRaiseTo(g, m.to)) ++illegal;
                amts.insert(int(m.to));
            }
        }
        CHECK(illegal == 0);
        CHECK(amts.size() > 10);
    }

    // 10) 跟注型稳健机器人：动作合法，且 call / fold 两个分支都被走到
    {
        int illegal = 0, calls = 0, folds = 0;
        for (int t = 0; t < 2000; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 6);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::solidAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
            if (m.kind == texas::MK_CALL) ++calls;
            if (m.kind == texas::MK_FOLD) ++folds;
        }
        CHECK(illegal == 0);
        // 「宽跟注」是统计性质：solidAgentMove 的 eq 阈值落在 0.44 附近，call / fold 本就
        // 接近 50/50，再加 std:: 分布在 libstdc++ 与 libc++ 实现不同 ⇒ 同一 seed 在不同平台
        // 采样到不同牌局。因此不断言两者大小关系，只要求两个分支都被覆盖且动作全合法。
        CHECK(calls > 0);
        CHECK(folds > 0);
    }

    // 11) 按尺寸弃牌机器人：动作合法；翻牌后面对过牌永远过牌
    //     （把"要不要用大尺寸诈唬"完全留给被测策略）。
    {
        int illegal = 0, checkedTo = 0, passive = 0;
        for (int t = 0; t < 800; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::folderAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
            if (g.street > 0 && need == 0) {
                ++checkedTo;
                if (m.kind == texas::MK_CHECK) ++passive;
            }
        }
        CHECK(illegal == 0);
        CHECK(checkedTo > 20);
        CHECK(passive == checkedTo);
    }

    // 12) 紧全下机器人：动作始终合法；只用顶范围推/接全下。
    {
        int illegal = 0;
        for (int t = 0; t < 300; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::tightAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);
    }

    // 12b) AA 翻前面对开牌要加注；72o 面对 3-bet 要弃牌。
    {
        const texas::Card aa[2] = {C("Ah"), C("Ad")};
        const texas::Card junk[2] = {C("7c"), C("2d")};
        const texas::Card other[2] = {C("Ks"), C("Qh")};
        texas::Move open{};
        open.kind = texas::MK_RAISE;
        open.to = 300;

        texas::HUState g = texas::makeState(other, aa);  // SB=其他, BB=AA
        texas::applyMove(g, open, rng);
        const texas::Move m = texas::tightAgentMove(g, rng);
        CHECK(m.kind == texas::MK_RAISE || m.kind == texas::MK_ALLIN);

        texas::HUState h = texas::makeState(junk, other);  // SB=72o
        texas::applyMove(h, open, rng);
        texas::Move threeBet{};
        threeBet.kind = texas::MK_RAISE;
        threeBet.to = 900;
        texas::applyMove(h, threeBet, rng);
        const texas::Move f = texas::tightAgentMove(h, rng);
        CHECK(f.kind == texas::MK_FOLD);
    }

    // 12c) 河牌坚果无人下注要下注；河牌一对面对全下要弃牌。
    {
        const texas::Card nuts[2] = {C("6h"), C("7h")};
        const texas::Card weak[2] = {C("Kd"), C("Qd")};
        const texas::Card other[2] = {C("As"), C("Ac")};
        texas::Card board[5] = {C("2c"), C("3d"), C("4h"), C("5s"), C("9c")};

        texas::HUState g = texas::makeState(nuts, other, board, 5);
        texas::Move call{};
        call.kind = texas::MK_CALL;
        call.to = 100;
        texas::applyMove(g, call, rng);
        for (int st = 0; st < 3; ++st) {
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
        }
        CHECK(g.street == texas::ST_RIVER);
        CHECK(texas::toCall(g, g.toAct) == 0);
        const texas::Move bet = texas::tightAgentMove(g, rng);
        CHECK(bet.kind == texas::MK_RAISE || bet.kind == texas::MK_ALLIN);

        texas::HUState h = texas::makeState(other, weak, board, 5);
        texas::Move call2 = call;
        texas::applyMove(h, call2, rng);
        for (int st = 0; st < 3; ++st) {
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = h.contrib[h.toAct];
            texas::applyMove(h, chk, rng);
            chk.to = h.contrib[h.toAct];
            texas::applyMove(h, chk, rng);
        }
        // 河牌 BB（弱牌）先行动：SB 先全下，BB 面对全下只能弃。
        const texas::Move jam = texas::makeRaise(h, int(h.contrib[h.toAct]) + int(h.stack[h.toAct]));
        texas::applyMove(h, jam, rng);
        CHECK(h.toAct == 1);
        CHECK(texas::toCall(h, 1) > 0);
        const texas::Move f = texas::tightAgentMove(h, rng);
        CHECK(f.kind == texas::MK_FOLD);
    }

    // 13b) 陷阱机器人：动作合法；翻前从不加注（强牌也只跟）。
    {
        int illegal = 0, preflopRaises = 0, preflopDecisions = 0;
        for (int t = 0; t < 300; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const bool pre = (g.street == texas::ST_PREFLOP);
            const texas::Move m = texas::trapperAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
            if (pre) {
                ++preflopDecisions;
                if (m.kind == texas::MK_RAISE || m.kind == texas::MK_ALLIN) ++preflopRaises;
            }
        }
        CHECK(illegal == 0);
        CHECK(preflopDecisions > 50);
        CHECK(preflopRaises == 0);
    }

    // 13c) 价值型强对手（shark）：动作合法；翻前不 5-bet 诈唬；翻后两对不弃、
    // 空气弃大注、无人下注时空气过牌。
    {
        int illegal = 0;
        for (int t = 0; t < 300; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::sharkAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);

        // 翻前 5-bet 后用中等牌（QJ offsuit）：只跟或弃，绝不 6-bet。
        {
            const texas::Card mine[2] = {C("Qd"), C("Jc")};
            const texas::Card other[2] = {C("Ah"), C("Kd")};
            texas::HUState g = texas::makeState(mine, other);
            const int seq[4] = {200, 600, 1600, 4000};  // SB 开、BB 3-bet、SB 4-bet、BB 5-bet
            for (int k = 0; k < 4; ++k) {
                const texas::Move r = texas::makeRaise(g, seq[k]);
                CHECK(r.kind == texas::MK_RAISE || r.kind == texas::MK_ALLIN);
                texas::applyMove(g, r, rng);
            }
            CHECK(g.toAct == 0);
            CHECK(g.numRaises >= 3);
            const texas::Move m = texas::sharkAgentMove(g, rng);
            CHECK(m.kind != texas::MK_RAISE);
            CHECK(m.kind != texas::MK_ALLIN);
        }

        // 翻后两对面对 3/4 池下注：不弃（跟或加）。
        {
            const texas::Card strong[2] = {C("Ah"), C("9d")};
            const texas::Card weak[2] = {C("7c"), C("2d")};
            texas::Card board[5] = {C("Ad"), C("9s"), C("5s"), C("2h"), C("6h")};
            texas::HUState g = texas::makeState(strong, weak, board, 5);
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, rng);
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[1];
            texas::applyMove(g, chk, rng);
            CHECK(g.street == texas::ST_FLOP);
            // 底池 200，下注 100（半池）：两对必须继续（赔率 <= 0.30 即调用）。
            const texas::Move bet = texas::makeRaise(g, int(g.contrib[1]) + 100);
            texas::applyMove(g, bet, rng);
            CHECK(g.toAct == 0);
            const texas::Move m = texas::sharkAgentMove(g, rng);
            CHECK(m.kind == texas::MK_CALL || m.kind == texas::MK_RAISE ||
                  m.kind == texas::MK_ALLIN);
        }

        // 翻后空气面对 3/4 池下注：必须弃。
        {
            const texas::Card air[2] = {C("7c"), C("2d")};
            const texas::Card other[2] = {C("Ah"), C("Kd")};
            texas::Card board[5] = {C("Kc"), C("Qs"), C("8h"), C("3d"), C("5c")};
            texas::HUState g = texas::makeState(air, other, board, 5);
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, rng);
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[1];
            texas::applyMove(g, chk, rng);
            CHECK(g.street == texas::ST_FLOP);
            // 底池 200，下注 150（3/4 池）。
            const texas::Move bet = texas::makeRaise(g, int(g.contrib[1]) + 150);
            texas::applyMove(g, bet, rng);
            CHECK(g.toAct == 0);
            const texas::Move m = texas::sharkAgentMove(g, rng);
            CHECK(m.kind == texas::MK_FOLD);
        }

        // 翻后无人下注 + 空气：过牌（不空气开火）。
        {
            const texas::Card air[2] = {C("7c"), C("2d")};
            const texas::Card other[2] = {C("Ah"), C("Kd")};
            texas::Card board[5] = {C("Kc"), C("Qs"), C("8h"), C("3d"), C("5c")};
            texas::HUState g = texas::makeState(air, other, board, 5);
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, rng);
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[1];
            texas::applyMove(g, chk, rng);
            texas::Move chk2{};
            chk2.kind = texas::MK_CHECK;
            chk2.to = g.contrib[1];
            texas::applyMove(g, chk2, rng);
            CHECK(g.toAct == 0);
            CHECK(texas::toCall(g, 0) == 0);
            const texas::Move m = texas::sharkAgentMove(g, rng);
            CHECK(m.kind == texas::MK_CHECK);
        }
    }

    // 13a) 小注骚扰机器人：动作合法；翻后无人下注时高频打小注。
    {
        int illegal = 0;
        for (int t = 0; t < 300; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::spammerAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);

        // 河牌无人下注：200 次里应有约 65% 的下注（与牌力无关）。
        const texas::Card ha[2] = {C("Ah"), C("Kd")};
        const texas::Card hb[2] = {C("Qs"), C("Jh")};
        texas::Card board[5] = {C("2c"), C("7d"), C("9h"), C("Ts"), C("3c")};
        texas::HUState g = texas::makeState(ha, hb, board, 5);
        texas::Move call{};
        call.kind = texas::MK_CALL;
        call.to = 100;
        texas::applyMove(g, call, rng);
        for (int st = 0; st < 3; ++st) {
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
        }
        CHECK(g.street == texas::ST_RIVER);
        CHECK(texas::toCall(g, g.toAct) == 0);
        int bets = 0;
        for (int t = 0; t < 200; ++t) {
            const texas::Move m = texas::spammerAgentMove(g, rng);
            if (m.kind == texas::MK_RAISE || m.kind == texas::MK_ALLIN) ++bets;
        }
        CHECK(bets > 100);
    }

    // 12b) 过度下注机器人：动作合法、河牌空池高频超大尺寸开火、面对大注极少弃牌。
    {
        texas::Rng rng(4242);
        int illegal = 0;
        for (int t = 0; t < 300; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::maniacAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);

        // 河牌无人下注 + 超对（极化范围里的强牌一端）：应高频超大尺寸开火。
        const texas::Card ha[2] = {C("Kc"), C("Kd")};
        const texas::Card hb[2] = {C("Qs"), C("Jh")};
        texas::Card board[5] = {C("2c"), C("7d"), C("9h"), C("Ts"), C("3c")};
        texas::HUState g = texas::makeState(ha, hb, board, 5);
        texas::Move call{};
        call.kind = texas::MK_CALL;
        call.to = 100;
        texas::applyMove(g, call, rng);
        for (int st = 0; st < 3; ++st) {
            texas::Move chk{};
            chk.kind = texas::MK_CHECK;
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
            chk.to = g.contrib[g.toAct];
            texas::applyMove(g, chk, rng);
        }
        CHECK(g.street == texas::ST_RIVER);
        CHECK(texas::toCall(g, g.toAct) == 0);
        int bets = 0;
        for (int t = 0; t < 200; ++t) {
            const texas::Move m = texas::maniacAgentMove(g, rng);
            if (m.kind == texas::MK_RAISE || m.kind == texas::MK_ALLIN) ++bets;
        }
        CHECK(bets > 110);
    }

    // 12c) 读范围机器人：动作合法；面对 1.5 倍池注，中等一对按范围该弃，
    //      而 solid（范围盲、宽跟）基本不弃。这正是 README #107(d) 缺的压力。
    {
        texas::Rng rng(4243);
        int illegal = 0;
        for (int t = 0; t < 200; ++t) {
            texas::HUState g = texas::dealNewHand(rng);
            const int steps = int(rng() % 8);
            for (int i = 0; i < steps && !g.terminal(); ++i) {
                texas::LegalMove lm[texas::kNumActions];
                const int n = texas::legalMoves(g, lm);
                if (n <= 0) break;
                texas::applyMove(g, lm[rng() % static_cast<size_t>(n)].mv, rng);
            }
            if (g.terminal()) continue;
            const texas::Move m = texas::rangerAgentMove(g, rng);
            const int need = texas::toCall(g, g.toAct);
            if (m.kind == texas::MK_RAISE && !texas::canRaiseTo(g, m.to)) ++illegal;
            if (m.kind == texas::MK_ALLIN && m.to != texas::maxRaiseTo(g)) ++illegal;
            if (m.kind == texas::MK_CHECK && need > 0) ++illegal;
        }
        CHECK(illegal == 0);

        // 河牌：BB 拿 K 一对（Kc Qd），SB 下 1.5 倍池（板 Kc7d9hTs3c）。
        auto riverMediumFacingBet = [&](texas::Rng& r) {
            const texas::Card sbHole[2] = {C("As"), C("2d")};
            const texas::Card bbHole[2] = {C("Kc"), C("Qd")};
            texas::Card board[5] = {C("Kc"), C("7d"), C("9h"), C("Ts"), C("3c")};
            texas::HUState g = texas::makeState(sbHole, bbHole, board, 5);
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, r);
            // 一路过牌到河牌。
            while (!g.terminal() && g.street != texas::ST_RIVER &&
                   texas::toCall(g, g.toAct) == 0) {
                texas::Move chk{};
                chk.kind = texas::MK_CHECK;
                chk.to = g.contrib[g.toAct];
                texas::applyMove(g, chk, r);
            }
            // 河牌：先动的一方（BB）过牌，SB 下 1.5 倍池。
            if (!g.terminal() && texas::toCall(g, g.toAct) == 0) {
                texas::Move chk{};
                chk.kind = texas::MK_CHECK;
                chk.to = g.contrib[g.toAct];
                texas::applyMove(g, chk, r);
            }
            if (!g.terminal() && texas::toCall(g, g.toAct) == 0) {
                const int pot = g.pot();
                texas::Move bet = texas::makeRaise(g, int(g.contrib[g.toAct]) + int(1.5 * pot));
                texas::applyMove(g, bet, r);
            }
            return g;
        };
        int rangerFolds = 0, solidFolds = 0;
        texas::Rng r1(777), r2(777);
        for (int t = 0; t < 100; ++t) {
            texas::HUState g = riverMediumFacingBet(r1);
            CHECK(g.street == texas::ST_RIVER);
            CHECK(texas::toCall(g, g.toAct) > 0);
            if (!g.terminal() && texas::rangerAgentMove(g, r1).kind == texas::MK_FOLD) {
                ++rangerFolds;
            }
            texas::HUState h = riverMediumFacingBet(r2);
            if (!h.terminal() && texas::solidAgentMove(h, r2).kind == texas::MK_FOLD) {
                ++solidFolds;
            }
        }
        CHECK(rangerFolds > solidFolds + 20);
        CHECK(solidFolds < 40);
    }

    // 13) 全下纪律 guard：弱牌面对大额全下要弃，强牌不弃。
    {
        const texas::Card weak[2] = {C("Kd"), C("Qd")};
        const texas::Card strong[2] = {C("Ah"), C("Ad")};
        const texas::Card other[2] = {C("Qh"), C("Jh")};
        auto preflopJam = [&](const texas::Card* mine) {
            texas::HUState g = texas::makeState(mine, other);  // 我们是 SB
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, rng);
            const texas::Move jam =
                texas::makeRaise(g, int(g.contrib[g.toAct]) + int(g.stack[g.toAct]));
            texas::applyMove(g, jam, rng);
            return g;
        };
        texas::HUState w = preflopJam(weak);
        CHECK(w.toAct == 0);
        CHECK(texas::allinGuardFold(w, 0.75f, 3, 0.5f));
        texas::HUState sp = preflopJam(strong);
        CHECK(!texas::allinGuardFold(sp, 0.75f, 3, 0.5f));

        // 翻后：河牌弱牌面对 SB 全下要弃，坚果不弃。
        const texas::Card nuts[2] = {C("6h"), C("7h")};
        texas::Card board[5] = {C("2c"), C("3d"), C("4h"), C("5s"), C("9c")};
        auto riverJam = [&](const texas::Card* bbHole) {
            texas::HUState g = texas::makeState(other, bbHole, board, 5);  // BB = 被测手牌
            texas::Move call{};
            call.kind = texas::MK_CALL;
            call.to = 100;
            texas::applyMove(g, call, rng);
            for (int st = 0; st < 3; ++st) {
                texas::Move chk{};
                chk.kind = texas::MK_CHECK;
                chk.to = g.contrib[g.toAct];
                texas::applyMove(g, chk, rng);
                chk.to = g.contrib[g.toAct];
                texas::applyMove(g, chk, rng);
            }
            const texas::Move jam =
                texas::makeRaise(g, int(g.contrib[g.toAct]) + int(g.stack[g.toAct]));
            texas::applyMove(g, jam, rng);
            return g;
        };
        texas::HUState wr = riverJam(weak);
        CHECK(wr.toAct == 1);
        CHECK(texas::allinGuardFold(wr, 0.75f, 3, 0.5f));
        texas::HUState nr = riverJam(nuts);
        CHECK(!texas::allinGuardFold(nr, 0.75f, 3, 0.5f));
    }
}

// 对手建模头：三个输出形状正确、概率有界；残差支路确实接进了动作分数。
void testOppModel() {
    section("对手牌力建模头");

    texas::nn::ModelConfig mc;
    mc.hidden = 32;
    mc.lstmHidden = 16;
    texas::nn::Actor actor(std::make_shared<texas::nn::ActorImpl>(mc));
    actor->eval();

    const int64_t B = 4;
    const int64_t L = 8;
    torch::Tensor node = torch::rand({B, texas::kNodeInput});
    torch::Tensor seq = torch::rand({B, texas::kHistSteps, texas::kHistDim});
    torch::Tensor actFeat = torch::rand({L, texas::kActionInput});
    torch::Tensor actSample = torch::tensor({0, 0, 1, 1, 2, 2, 3, 3});
    torch::Tensor actId = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7});

    torch::NoGradGuard ng;
    auto out = actor->forwardAll(node, seq, actFeat, actSample, actId);
    CHECK(out.logits.size(0) == B && out.logits.size(1) == texas::kNumActions);
    CHECK(out.eqHat.size(0) == B);
    CHECK(out.oppHat.size(0) == B);

    torch::Tensor eqMin = out.eqHat.min(), eqMax = out.eqHat.max();
    torch::Tensor opMin = out.oppHat.min(), opMax = out.oppHat.max();
    CHECK(eqMin.item<double>() >= 0.0 && eqMax.item<double>() <= 1.0);
    CHECK(opMin.item<double>() >= 0.0 && opMax.item<double>() <= 1.0);

    // 末层零初始化：两支残差都不改变策略（与"只走主干"的旧模型等价）。
    torch::Tensor logits0 = out.logits.clone();
    const float* l0 = logits0.data_ptr<float>();
    for (int64_t i = 0; i < B; ++i) {
        for (int a = 0; a < texas::kNumActions; ++a) {
            const float v = l0[i * texas::kNumActions + a];
            if (v > -1e8f) CHECK(std::isfinite(v));
        }
    }

    // 把 opp 残差末层改成非零后，动作分数必须变化（证明支路接通了）。
    {
        torch::NoGradGuard ng2;
        actor->oppAct2->weight.fill_(0.5);
        actor->oppAct2->bias.fill_(0.25);
    }
    auto out2 = actor->forwardAll(node, seq, actFeat, actSample, actId);
    const float* l1 = out2.logits.data_ptr<float>();
    double diff = 0.0;
    for (int64_t i = 0; i < B * texas::kNumActions; ++i) {
        if (l0[i] < -1e8f) continue;
        diff = std::max(diff, std::fabs(double(l0[i] - l1[i])));
    }
    CHECK(diff > 1e-4);
}

// ---------------------------------------------------------------- 范围胜率特征

// rangeEq 是 rollout 里"组合级"算出来的输入特征：采样对手底牌、按对手最近
// 动作的策略似然做贝叶斯重加权、再算我方摊牌胜率。测试钉住：
//   1) 新支路末层零初始化 => 与旧检查点行为逐位相同；
//   2) 接通后不同 rangeEq 会改变动作分数，且按行（样本）区分；
//   3) rollout 填出的值在 [0,1]，且打开 rangeEq 不改变发牌/动作随机流；
//   4) 同一 seed 的结果可复现。
void testRangeEq() {
    section("范围胜率特征");

    texas::nn::ModelConfig mc;
    mc.hidden = 32;
    mc.lstmHidden = 16;
    texas::nn::Actor actor(std::make_shared<texas::nn::ActorImpl>(mc));
    actor->eval();

    const int64_t B = 4;
    const int64_t L = 8;
    torch::Tensor node = torch::rand({B, texas::kNodeInput});
    torch::Tensor seq = torch::rand({B, texas::kHistSteps, texas::kHistDim});
    torch::Tensor actFeat = torch::rand({L, texas::kActionInput});
    torch::Tensor actSample = torch::tensor({0, 0, 1, 1, 2, 2, 3, 3});
    torch::Tensor actId = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7});
    torch::Tensor rqLo = torch::zeros({B});
    torch::Tensor rqHi = torch::ones({B});

    torch::NoGradGuard ng;
    auto zero = actor->forwardAll(node, seq, actFeat, actSample, actId);
    auto zero2 = actor->forwardAll(node, seq, actFeat, actSample, actId);
    CHECK(torch::equal(zero.logits, zero2.logits));
    auto lo = actor->forwardAll(node, seq, actFeat, actSample, actId, rqLo);
    auto hi = actor->forwardAll(node, seq, actFeat, actSample, actId, rqHi);
    // 零初始化：显式喂 0/1 与不喂（中性 0.5）结果必须逐位相同。
    CHECK(torch::allclose(zero.logits, lo.logits));
    CHECK(torch::allclose(zero.logits, hi.logits));

    {
        torch::NoGradGuard ng2;
        actor->rngAct2->weight.fill_(0.7);
        actor->rngAct2->bias.fill_(0.1);
    }
    auto lo2 = actor->forwardAll(node, seq, actFeat, actSample, actId, rqLo);
    auto hi2 = actor->forwardAll(node, seq, actFeat, actSample, actId, rqHi);
    const float* a = lo2.logits.data_ptr<float>();
    const float* b = hi2.logits.data_ptr<float>();
    double diff = 0.0;
    for (int64_t i = 0; i < B * texas::kNumActions; ++i) {
        if (a[i] < -1e8f) continue;
        diff = std::max(diff, std::fabs(double(a[i] - b[i])));
    }
    CHECK(diff > 1e-4);

    // 同一 seed 的两次 rollout：rangeEq 可复现，且全部落在 [0,1]。
    texas::nn::ModelConfig mc2;
    mc2.hidden = 32;
    mc2.lstmHidden = 16;
    texas::ModelSet models;
    for (int s = 0; s < 2; ++s) {
        models.actor[s] = texas::nn::Actor(std::make_shared<texas::nn::ActorImpl>(mc2));
        models.critic[s] = texas::nn::Critic(std::make_shared<texas::nn::CriticImpl>(mc2));
    }
    auto run = [&](int samples) {
        texas::RolloutConfig cfg;
        cfg.games = 12;
        cfg.seed = 777;
        cfg.historicalProb = 0.0f;
        cfg.ruleProb = 1.0f;  // 规则机器人不用全局随机流，牌局可复现
        cfg.randomProb = 0.0f;
        cfg.solidProb = 0.0f;
        cfg.oracleReward = false;
        cfg.teacher = false;
        cfg.rangeEqSamples = samples;
        cfg.rangeEqIters = 8;
        std::array<std::vector<texas::Transition>, 2> tr;
        texas::RolloutStats stats;
        texas::collectRollout(models, nullptr, cfg, tr, stats);
        return tr;
    };

    const auto off = run(0);
    const auto off2 = run(0);
    const auto on1 = run(8);
    const auto on2 = run(8);

    auto sameTrajectory = [](const std::array<std::vector<texas::Transition>, 2>& a,
                             const std::array<std::vector<texas::Transition>, 2>& b) {
        if (a[0].size() != b[0].size() || a[1].size() != b[1].size()) return false;
        for (int s = 0; s < 2; ++s) {
            for (size_t i = 0; i < a[s].size(); ++i) {
                if (a[s][i].action != b[s][i].action) return false;
                if (a[s][i].node != b[s][i].node) return false;
                if (a[s][i].actions.size() != b[s][i].actions.size()) return false;
            }
        }
        return true;
    };

    // 关闭时两次运行逐位一致（规则机器人 + 固定 seed）；打开 rangeEq 后，
    // 零初始化支路不改变 logits，牌局本身也必须逐位相同。
    CHECK(sameTrajectory(off, off2));
    CHECK(sameTrajectory(off, on1));

    bool allInRange = true;
    bool allNeutralOff = true;
    double minV = 1.0, maxV = 0.0;
    size_t n = 0;
    for (int s = 0; s < 2; ++s) {
        for (const auto& t : off[s]) {
            if (t.rangeEq != 0.5f) allNeutralOff = false;
        }
        CHECK(on1[s].size() == on2[s].size());
        for (size_t i = 0; i < on1[s].size(); ++i) {
            const float v = on1[s][i].rangeEq;
            CHECK(v == on2[s][i].rangeEq);  // 同一 seed 可复现
            if (!(v >= 0.0f && v <= 1.0f)) allInRange = false;
            minV = std::min(minV, double(v));
            maxV = std::max(maxV, double(v));
            ++n;
        }
    }
    CHECK(allInRange);
    CHECK(allNeutralOff);
    CHECK(n > 0);
    // 真的是按牌面算出来的，而不是常数：至少要有明显的变化范围。
    CHECK(maxV - minV > 0.05);
}

// 河牌 CFR+ 求解器：组合空间、根策略合法性、EV 界、收敛（BR 差随迭代下降）。
void testRiverCfr() {
    section("河牌 CFR+ 求解");

    texas::Card board[5] = {texas::parseCard("Ah"), texas::parseCard("Kd"),
                            texas::parseCard("7c"), texas::parseCard("3s"),
                            texas::parseCard("2h")};
    texas::Card mine[2] = {texas::parseCard("Qd"), texas::parseCard("Qc")};
    texas::Card theirs[2] = {texas::parseCard("9s"), texas::parseCard("8s")};
    texas::HUState st = texas::makeState(mine, theirs, board, 5);

    const std::vector<texas::RiverCombo> combos = texas::riverCombos(st);
    CHECK(static_cast<int>(combos.size()) == texas::kRiverComboCount);

    bool noBoard = true;
    bool distinct = true;
    bool rankOk = true;
    std::set<std::pair<int, int>> seen;
    for (const texas::RiverCombo& c : combos) {
        for (int i = 0; i < 5; ++i) {
            if (c.c0 == board[i] || c.c1 == board[i]) noBoard = false;
        }
        if (c.c0 == c.c1) distinct = false;
        if (!seen.insert({c.c0, c.c1}).second) distinct = false;
        texas::Card h[7] = {c.c0, c.c1, board[0], board[1], board[2], board[3], board[4]};
        if (c.rank != texas::evaluate7(h)) rankOk = false;
        // 排名必须能区分强弱：至少要有多种取值
    }
    CHECK(noBoard);
    CHECK(distinct);
    CHECK(rankOk);

    // 造一个河牌决策点：双方各投 500，底池 1000，无下注。
    texas::HUState river = st;
    river.street = texas::ST_RIVER;
    river.boardN = 5;
    river.toAct = 0;
    river.contrib[0] = river.contrib[1] = 500;
    river.total[0] = river.total[1] = 500;
    river.stack[0] = river.stack[1] = texas::kStartingStack - 500;
    river.lastRaiseTo = 0;
    river.lastRaiseSize = texas::kBigBlind;

    texas::RiverCfrConfig cfg;
    cfg.iters = 20;
    const texas::RiverCfrResult r20 = texas::riverCfrSolve(river, 0, {}, {}, cfg);
    cfg.iters = 300;
    const texas::RiverCfrResult r300 = texas::riverCfrSolve(river, 0, {}, {}, cfg);

    CHECK(r20.valid);
    CHECK(r300.valid);
    CHECK(r300.nodes > 10);
    CHECK(r300.root.size() >= 3);

    double probSum = 0.0;
    bool finite = true;
    for (const texas::RiverRootAction& a : r300.root) {
        probSum += a.prob;
        if (!(std::isfinite(a.ev) && std::isfinite(a.prob))) finite = false;
        if (!(a.prob >= -1e-6 && a.prob <= 1.0 + 1e-6)) finite = false;
        if (!(a.ev > -3.0 * texas::kStartingStack && a.ev < 3.0 * texas::kStartingStack)) {
            finite = false;
        }
    }
    CHECK(finite);
    CHECK(std::fabs(probSum - 1.0) < 1e-4);
    // 根 EV 必须等于"平均策略"下各动作 EV 的加权和
    double mix = 0.0;
    for (const texas::RiverRootAction& a : r300.root) mix += a.prob * a.ev;
    CHECK(std::fabs(mix - r300.rootValue) < 1e-6);

    // 收敛：迭代越多，可利用度上界越小（CFR+ 单调下降，允许少量振荡）
    CHECK(r300.brGap < r20.brGap);
    // 常和博弈的数学不变式：BR0 + BR1 ≥ 常和，所以 BR 差不可能为负（只允许浮点误差）。
    CHECK(r300.brGap >= -0.5);
    CHECK(r20.brGap >= -0.5);
    // 收敛后可利用度必须远小于底池（这里底池 1000；否则策略还没有可用性）
    CHECK(r300.brGap < 150.0);

    // 同一输入可复现
    texas::RiverCfrConfig cfg2;
    cfg2.iters = 300;
    const texas::RiverCfrResult again = texas::riverCfrSolve(river, 0, {}, {}, cfg2);
    CHECK(again.root.size() == r300.root.size());
    if (again.root.size() == r300.root.size()) {
        for (size_t i = 0; i < again.root.size(); ++i) {
            CHECK(again.root[i].mv.kind == r300.root[i].mv.kind);
            CHECK(again.root[i].mv.to == r300.root[i].mv.to);
            CHECK(std::fabs(again.root[i].ev - r300.root[i].ev) < 1e-6);
        }
    }

    // 面对下注：弃牌的 EV 必须恰好是 0（相对当前节点的定义）
    texas::HUState facing = river;
    facing.contrib[1] = 1500;  // 对手 1x 池下注
    facing.total[1] = 1500;
    facing.stack[1] = texas::kStartingStack - 1500;
    facing.lastRaiseTo = 1500;
    facing.lastRaiseSize = 1000;
    texas::RiverCfrConfig cfg3;
    cfg3.iters = 200;
    const texas::RiverCfrResult rf = texas::riverCfrSolve(facing, 0, {}, {}, cfg3);
    CHECK(rf.valid);
    bool sawFold = false;
    for (const texas::RiverRootAction& a : rf.root) {
        if (a.mv.kind == texas::MK_FOLD) {
            sawFold = true;
            CHECK(std::fabs(a.ev) < 1e-6);
        }
    }
    CHECK(sawFold);

    // 退化局面（双方范围各只有一个组合）下答案可以手算：我们 QQ 对对手 9s8s
    // （河牌没中），底池 1000 -> 我们的平均策略值必 ≈ 1000，对手的 BR 必 ≈ 0。
    // 这同时验证了"反事实值按条件质量还原"这一步：范围加权不会把尺度做歪。
    {
        std::vector<float> own(combos.size(), 0.0f), opp(combos.size(), 0.0f);
        int qi = -1, ji = -1;
        for (int i = 0; i < static_cast<int>(combos.size()); ++i) {
            const texas::Card a = combos[i].c0, b = combos[i].c1;
            if ((a == C("Qd") && b == C("Qc")) || (b == C("Qd") && a == C("Qc"))) qi = i;
            if ((a == C("9s") && b == C("8s")) || (b == C("9s") && a == C("8s"))) ji = i;
        }
        CHECK(qi >= 0);
        CHECK(ji >= 0);
        if (qi >= 0 && ji >= 0) {
            own[qi] = 1.0f;
            opp[ji] = 1.0f;
            texas::RiverCfrConfig c;
            c.iters = 200;
            const texas::RiverCfrResult pm = texas::riverCfrSolve(river, 0, opp, own, c);
            CHECK(pm.valid);
            CHECK_NEAR(pm.rootValue, 1000.0, 5.0);
            CHECK_NEAR(pm.br1, 0.0, 5.0);
            CHECK(pm.brGap >= -0.5);
            CHECK(pm.brGap < 10.0);
        }
    }

    // 自己的范围必须真的影响均衡：均匀范围（默认）与"只有一手牌"的范围，
    // 根 EV 与根策略不应该相同。这一条是 #106 的接线测试——求解器的均衡
    // 取决于**双方**范围，漏掉 ownRange 就会退化成"以为自己是均匀范围"。
    {
        std::vector<float> polar(combos.size(), 0.0f);
        int qi = -1;
        for (int i = 0; i < static_cast<int>(combos.size()); ++i) {
            const texas::Card a = combos[i].c0, b = combos[i].c1;
            if ((a == C("Qd") && b == C("Qc")) || (b == C("Qd") && a == C("Qc"))) qi = i;
        }
        CHECK(qi >= 0);
        if (qi >= 0) {
            polar[static_cast<size_t>(qi)] = 1.0f;
            texas::RiverCfrConfig c;
            c.iters = 200;
            const texas::RiverCfrResult rp = texas::riverCfrSolve(river, 0, {}, polar, c);
            CHECK(rp.valid);
            // 先是"我们只会拿 QQ"的贝叶斯后果：对手 BR 会更强（我们不再有
            // 诈唬分支撑着），所以根 EV 不应高于均匀范围太多；关键是它确实变了。
            CHECK(std::fabs(rp.rootValue - r300.rootValue) > 1.0);
            CHECK(rp.root.size() == r300.root.size());
        }
    }

    // riverCfrMove 必须给出合法动作
    texas::RiverCfrConfig cfg4;
    cfg4.iters = 100;
    texas::Move mv{};
    CHECK(texas::riverCfrMove(river, cfg4, mv, {}, {}, nullptr));
    texas::LegalMove lm[texas::kNumActions];
    const int nlm = texas::legalMoves(river, lm);
    bool legal = false;
    for (int i = 0; i < nlm; ++i) {
        if (mv.kind == texas::MK_RAISE || mv.kind == texas::MK_ALLIN) {
            if (texas::canRaiseTo(river, int(mv.to))) legal = true;
        } else if (lm[i].mv.kind == mv.kind) {
            legal = true;
        }
    }
    CHECK(legal);
    // 非河牌/未 finish 之外的早期街道应拒绝求解
    CHECK(!texas::riverCfrMove(st, cfg4, mv, {}, {}, nullptr));
}

// 转牌 CFR+ 求解器：组合空间、check-down 叶子 vs 暴力枚举、收敛、sanitiy、合法性。
void testTurnCfr() {
    section("转牌 CFR+ 求解");

    texas::Card board[5] = {texas::parseCard("Ah"), texas::parseCard("Kd"),
                            texas::parseCard("7c"), texas::parseCard("3s"), 0};
    texas::Card mine[2] = {texas::parseCard("Qd"), texas::parseCard("Qc")};
    texas::Card theirs[2] = {texas::parseCard("9s"), texas::parseCard("8s")};
    texas::HUState st = texas::makeState(mine, theirs, board, 4);

    const std::vector<texas::TurnCombo> combos = texas::turnCombos(st);
    CHECK(static_cast<int>(combos.size()) == texas::kTurnComboCount);
    bool noBoard = true;
    bool distinct = true;
    std::set<std::pair<int, int>> seen;
    for (const texas::TurnCombo& c : combos) {
        for (int i = 0; i < 4; ++i) {
            if (c.c0 == board[i] || c.c1 == board[i]) noBoard = false;
        }
        if (c.c0 == c.c1) distinct = false;
        if (!seen.insert({int(c.c0), int(c.c1)}).second) distinct = false;
    }
    CHECK(noBoard);
    CHECK(distinct);

    // 转牌决策点：双方各投 500，底池 1000，无下注。
    texas::HUState turn = st;
    turn.street = texas::ST_TURN;
    turn.boardN = 4;
    turn.toAct = 0;
    turn.contrib[0] = turn.contrib[1] = 500;
    turn.total[0] = turn.total[1] = 500;
    turn.stack[0] = turn.stack[1] = texas::kStartingStack - 500;
    turn.lastRaiseTo = 0;
    turn.lastRaiseSize = texas::kBigBlind;

    // 暴力参考：给定我方底牌、叶子底池与"我们相对根节点多投的额"，双方无
    // 河牌下注直接摊牌时的平均收益 = mean_{对手组合 j, 河牌 r} u(i, j, r)。
    auto bruteLeaf = [&](texas::Card h0, texas::Card h1, int potF, int eHero) {
        bool used[texas::kNumCards] = {};
        for (int i = 0; i < 4; ++i) used[static_cast<size_t>(board[i])] = true;
        used[static_cast<size_t>(h0)] = true;
        used[static_cast<size_t>(h1)] = true;
        double sum = 0.0;
        long cnt = 0;
        for (int a = 0; a < texas::kNumCards; ++a) {
            if (used[static_cast<size_t>(a)]) continue;
            for (int b = a + 1; b < texas::kNumCards; ++b) {
                if (used[static_cast<size_t>(b)]) continue;
                for (int r = 0; r < texas::kNumCards; ++r) {
                    if (r == a || r == b) continue;
                    if (used[static_cast<size_t>(r)]) continue;
                    texas::Card hh[7] = {h0, h1, board[0], board[1], board[2], board[3],
                                         static_cast<texas::Card>(r)};
                    texas::Card oh[7] = {static_cast<texas::Card>(a), static_cast<texas::Card>(b),
                                         board[0], board[1], board[2], board[3],
                                         static_cast<texas::Card>(r)};
                    const int hs = texas::evaluate7(hh);
                    const int os = texas::evaluate7(oh);
                    double u;
                    if (hs > os) u = double(potF - eHero);
                    else if (hs < os) u = double(-eHero);
                    else u = 0.5 * double(potF) - double(eHero);
                    sum += u;
                    ++cnt;
                }
            }
        }
        CHECK(cnt == 1035L * 44L);
        return sum / double(cnt);
    };

    // 全下跟注：对手推 20000，我们跟注 = 全下 -> 跟注 EV 必须等于暴力摊牌均值。
    {
        texas::HUState fac = turn;
        fac.contrib[1] = 20000;
        fac.total[1] = 20000;
        fac.stack[1] = 0;
        fac.lastRaiseTo = 20000;
        fac.lastRaiseSize = 19500;
        texas::TurnCfrConfig c;
        c.iters = 5;  // 树只有 fold/call：跟注 EV 与迭代无关，本来就精确
        const texas::TurnCfrResult r = texas::turnCfrSolve(fac, 0, {}, {}, c);
        CHECK(r.valid);
        CHECK(r.root.size() == 2);
        double callEv = 0.0;
        bool sawFold = false;
        for (const texas::TurnRootAction& a : r.root) {
            if (a.mv.kind == texas::MK_FOLD) {
                sawFold = true;
                CHECK_NEAR(a.ev, 0.0, 1e-6);
            } else {
                callEv = a.ev;
            }
        }
        CHECK(sawFold);
        const double brute = bruteLeaf(mine[0], mine[1], 40000, 19500);
        CHECK_NEAR(callEv, brute, 2.0);
        // 空气牌面对全下必须弃牌、坚果必须跟
        texas::Move mv{};
        CHECK(texas::turnCfrMove(fac, c, mv, {}, {}, nullptr));
        CHECK(mv.kind == texas::MK_CALL);  // QQ 对均匀范围是强牌
        texas::HUState air = fac;
        air.hole[0][0] = static_cast<uint8_t>(texas::parseCard("9h"));
        air.hole[0][1] = static_cast<uint8_t>(texas::parseCard("2c"));
        CHECK(texas::turnCfrMove(air, c, mv, {}, {}, nullptr));
        CHECK(mv.kind == texas::MK_FOLD);
    }

    // 半池跟注（双方都还有筹码）：叶子是 check-down 近似，但数学必须与暴力
    // 摊牌均值逐位一致。
    {
        texas::HUState fac = turn;
        fac.contrib[1] = 1000;
        fac.total[1] = 1000;
        fac.stack[1] = texas::kStartingStack - 1000;
        fac.lastRaiseTo = 1000;
        fac.lastRaiseSize = 500;
        texas::TurnCfrConfig c;
        c.iters = 5;
        const texas::TurnCfrResult r = texas::turnCfrSolve(fac, 0, {}, {}, c);
        CHECK(r.valid);
        CHECK(r.root.size() >= 4);  // fold / call / 0.5x / 1x / 2x / allin
        double callEv = 0.0;
        for (const texas::TurnRootAction& a : r.root) {
            if (a.mv.kind == texas::MK_CALL) callEv = a.ev;
        }
        const double brute = bruteLeaf(mine[0], mine[1], 2000, 500);
        CHECK_NEAR(callEv, brute, 2.0);
    }

    // 过牌-过牌叶子（对手全下、只能"过牌"）：同样精确。
    {
        texas::HUState ck = turn;
        ck.stack[1] = 0;
        ck.allin[1] = 1;
        texas::TurnCfrConfig c;
        c.iters = 5;
        const texas::TurnCfrResult r = texas::turnCfrSolve(ck, 0, {}, {}, c);
        CHECK(r.valid);
        double checkEv = 0.0;
        for (const texas::TurnRootAction& a : r.root) {
            if (a.mv.kind == texas::MK_CHECK) checkEv = a.ev;
        }
        const double brute = bruteLeaf(mine[0], mine[1], 1000, 0);
        CHECK_NEAR(checkEv, brute, 2.0);
    }

    // 收敛：迭代越多可利用度越小；常和不变式 brGap ≥ 0。
    {
        texas::TurnCfrConfig c20;
        c20.iters = 20;
        const texas::TurnCfrResult r20 = texas::turnCfrSolve(turn, 0, {}, {}, c20);
        texas::TurnCfrConfig c80;
        c80.iters = 80;
        const texas::TurnCfrResult r80 = texas::turnCfrSolve(turn, 0, {}, {}, c80);
        CHECK(r20.valid);
        CHECK(r80.valid);
        CHECK(r80.nodes > 5);
        CHECK(r80.root.size() >= 3);
        double probSum = 0.0;
        bool finite = true;
        for (const texas::TurnRootAction& a : r80.root) {
            probSum += a.prob;
            if (!(std::isfinite(a.ev) && std::isfinite(a.prob))) finite = false;
            if (!(a.ev > -3.0 * texas::kStartingStack && a.ev < 3.0 * texas::kStartingStack)) {
                finite = false;
            }
        }
        CHECK(finite);
        CHECK(std::fabs(probSum - 1.0) < 1e-4);
        double mix = 0.0;
        for (const texas::TurnRootAction& a : r80.root) mix += a.prob * a.ev;
        CHECK(std::fabs(mix - r80.rootValue) < 1e-6);
        CHECK(r80.brGap < r20.brGap);
        CHECK(r80.brGap >= -0.5);
        CHECK(r20.brGap >= -0.5);
        CHECK(r80.brGap < 500.0);
        // 可复现
        const texas::TurnCfrResult again = texas::turnCfrSolve(turn, 0, {}, {}, c80);
        CHECK(again.root.size() == r80.root.size());
        if (again.root.size() == r80.root.size()) {
            for (size_t i = 0; i < again.root.size(); ++i) {
                CHECK(again.root[i].mv.kind == r80.root[i].mv.kind);
                CHECK(std::fabs(again.root[i].ev - r80.root[i].ev) < 1e-6);
            }
        }
    }

    // turnCfrMove 合法性 + 拒绝非转牌局面
    {
        texas::TurnCfrConfig c;
        c.iters = 15;
        texas::Move mv{};
        CHECK(texas::turnCfrMove(turn, c, mv, {}, {}, nullptr));
        texas::LegalMove lm[texas::kNumActions];
        const int nlm = texas::legalMoves(turn, lm);
        bool legal = false;
        for (int i = 0; i < nlm; ++i) {
            if (mv.kind == texas::MK_RAISE || mv.kind == texas::MK_ALLIN) {
                if (texas::canRaiseTo(turn, int(mv.to))) legal = true;
            } else if (lm[i].mv.kind == mv.kind) {
                legal = true;
            }
        }
        CHECK(legal);
        // 河牌局面应拒绝（那是 riverCfr 的活）
        texas::HUState rv = turn;
        rv.street = texas::ST_RIVER;
        rv.boardN = 5;
        rv.board[4] = static_cast<uint8_t>(texas::parseCard("2h"));
        CHECK(!texas::turnCfrMove(rv, c, mv, {}, {}, nullptr));
        // 翻牌局面应拒绝
        texas::HUState fl = turn;
        fl.street = texas::ST_FLOP;
        fl.boardN = 3;
        CHECK(!texas::turnCfrMove(fl, c, mv, {}, {}, nullptr));
    }
}

}  // namespace

// ---------------------------------------------------------------- blueprint / MCCFR

// Kuhn poker（J/Q/K 三张牌）适配器，用来验证 MCCFR 核心收敛到已知纳什。
struct KuhnGame {
    int card[2] = {0, 0};
    int node = 0;  // 0..3 决策；4..7 终局
    texas::Rng* rng = nullptr;
    KuhnGame() = default;
    explicit KuhnGame(texas::Rng* r) : rng(r) {}
    void deal(texas::Rng& r) { card[0] = r() % 3; card[1] = (card[0] + 1 + r() % 2) % 3; node = 0; }
    bool terminal() const { return node >= 4; }
    int currentPlayer() const { return (node == 0 || node == 2) ? 0 : 1; }
    int actionStride() const { return 2; }
    void legalMask(bool* m) const { m[0] = true; m[1] = true; }
    uint64_t infosetKey() const { return static_cast<uint64_t>(card[currentPlayer()]) * 4 + node; }
    double payoff(int p) const {
        const int winner = card[0] > card[1] ? 0 : 1;
        int p0 = 0;
        switch (node) {
            case 4: p0 = winner == 0 ? 1 : -1; break;  // check-check 摊牌 ±1
            case 5: p0 = -1; break;                    // check-bet-fold，P0 弃
            case 6: p0 = winner == 0 ? 2 : -2; break;  // 摊牌 ±2
            case 7: p0 = 1; break;                     // bet-fold，P1 弃
        }
        return p == 0 ? p0 : -p0;
    }
    void apply(int a) {
        switch (node) {
            case 0: node = a == 0 ? 1 : 3; break;
            case 1: node = a == 0 ? 4 : 2; break;
            case 2: node = a == 0 ? 5 : 6; break;
            case 3: node = a == 0 ? 7 : 6; break;
        }
    }
    KuhnGame clone() const { return *this; }
};

// Kuhn 的最优应对（best response）。对手底牌不是已知量，而是 reach 向量：
// BR 节点必须在**所有**对手牌上共享同一个动作，对手节点才按各自底牌的策略概率
// 分流。若像旧版那样对每对具体底牌单独取 max，等于让 BR 偷看对手底牌，
// 可利用度会被虚高一个数量级（实测 0.33 vs 真值 0.004）。
int gKuhnBrSeat = 0;
const texas::RegretTable* gKuhnBrTable = nullptr;

int kuhnNext(int node, int a) {
    switch (node) {
        case 0: return a == 0 ? 1 : 3;
        case 1: return a == 0 ? 4 : 2;
        case 2: return a == 0 ? 5 : 6;
        default: return a == 0 ? 7 : 6;
    }
}

double kuhnBRRec(int node, int cardBr, const double* reach) {
    if (node >= 4) {
        double v = 0.0;
        for (int c = 0; c < 3; ++c) {
            if (reach[c] <= 0.0) continue;
            KuhnGame g;
            g.card[0] = gKuhnBrSeat == 0 ? cardBr : c;
            g.card[1] = gKuhnBrSeat == 0 ? c : cardBr;
            g.node = node;
            v += reach[c] * g.payoff(gKuhnBrSeat);
        }
        return v;
    }
    const int p = (node == 0 || node == 2) ? 0 : 1;
    if (p == gKuhnBrSeat) {
        double best = -1e9;
        for (int a = 0; a < 2; ++a) best = std::max(best, kuhnBRRec(kuhnNext(node, a), cardBr, reach));
        return best;
    }
    double v = 0.0;
    for (int a = 0; a < 2; ++a) {
        double nr[3] = {0, 0, 0};
        bool any = false;
        for (int c = 0; c < 3; ++c) {
            if (reach[c] <= 0.0) continue;
            bool legal[2] = {true, true};
            float sig[8] = {};
            const int64_t idx = gKuhnBrTable->find(static_cast<uint64_t>(c) * 4 + node);
            if (idx >= 0) gKuhnBrTable->averageStrategy(static_cast<uint32_t>(idx), legal, sig);
            else { sig[0] = sig[1] = 0.5f; }
            nr[c] = reach[c] * static_cast<double>(sig[a]);
            if (nr[c] > 0.0) any = true;
        }
        if (any) v += kuhnBRRec(kuhnNext(node, a), cardBr, nr);
    }
    return v;
}

double kuhnBRValue(int br, int cardBr, const texas::RegretTable& tab) {
    gKuhnBrSeat = br;
    gKuhnBrTable = &tab;
    double reach[3] = {0, 0, 0};
    int cnt = 0;
    for (int c = 0; c < 3; ++c) if (c != cardBr) { reach[c] = 1.0; ++cnt; }
    for (int c = 0; c < 3; ++c) reach[c] /= cnt;
    return kuhnBRRec(0, cardBr, reach);
}

void testBlueprint() {
    section("CFR blueprint / MCCFR");
    using namespace texas;

    // Kuhn 收敛：可利用度 -> 0，P0 博弈值 -> -1/18。
    {
        Rng rng(12345);
        RegretTable tab(2);
        KuhnGame root(&rng);
        mcfrTrain(root, tab, 500000, rng);
        double br0 = 0.0, br1 = 0.0;
        for (int c = 0; c < 3; ++c) {
            br0 += kuhnBRValue(0, c, tab) / 3.0;
            br1 += kuhnBRValue(1, c, tab) / 3.0;
        }
        const double exploit = br0 + br1;
        CHECK(exploit < 0.02);
        CHECK(exploit >= -0.001);
        CHECK_NEAR(br0, -1.0 / 18.0, 0.02);
    }

    // 底池桶单调 + 信息集 key 唯一性。
    {
        CHECK(potBucketOf(150) == 0);
        CHECK(potBucketOf(300) == 4);
        CHECK(potBucketOf(600) == 8);
        CHECK(potBucketOf(100000) <= 31);
        uint8_t s1[2] = {AB_RAISE_05, AB_ALLIN};
        uint8_t s2[2] = {AB_RAISE_10, AB_ALLIN};
        CHECK(packInfoset(ST_FLOP, 300, 3, s1, 2) != packInfoset(ST_FLOP, 300, 3, s2, 2));
        CHECK(packInfoset(ST_FLOP, 300, 3, s1, 2) != packInfoset(ST_TURN, 300, 3, s1, 2));
        CHECK(packInfoset(ST_FLOP, 300, 3, s1, 2) != packInfoset(ST_FLOP, 300, 4, s1, 2));
    }

    // 抽象动作合法性 + seqFromState 与训练侧携带序列一致。
    {
        Rng rng(999);
        StrengthModel& sm = StrengthModel::instance();
        int checked = 0;
        for (int g = 0; g < 1500; ++g) {
            HUNLGame game(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm, 1);
            game.deal(rng);
            int steps = 0;
            while (!game.terminal() && steps++ < 40) {
                AbstractMove am[kAbstractStride];
                const int n = legalAbstract(game.state, kDefaultRaiseCap, am);
                CHECK(n >= 1 && n <= kAbstractStride);
                const int gap = toCall(game.state, game.state.toAct);
                bool hasCC = false;
                for (int i = 0; i < n; ++i) {
                    if (am[i].id == AB_CHECK_CALL) hasCC = true;
                    if (am[i].id == AB_FOLD) CHECK(gap > 0);
                    if (am[i].id == AB_RAISE_05 || am[i].id == AB_RAISE_10)
                        CHECK(canRaiseTo(game.state, am[i].mv.to));
                    if (am[i].id == AB_ALLIN) CHECK(am[i].mv.to == maxRaiseTo(game.state));
                }
                CHECK(hasCC);
                uint8_t seq[kMaxStreetSeq] = {};
                uint8_t hist = 0;
                const int sl = seqFromState(game.state, kDefaultRaiseCap, seq, &hist);
                CHECK(sl == game.seqLen);
                CHECK(hist == game.histBits);
                bool same = true;
                for (int i = 0; i < sl; ++i) if (seq[i] != game.seq[i]) same = false;
                CHECK(same);
                // 查表 key 与训练侧 key 必须完全一致（含召回位）。
                const uint64_t qk = packInfoset(game.state.street, game.state.pot(),
                                                cardBucketOf(game.state, kDefaultBuckets), seq, sl,
                                                game.state.toAct, hist);
                CHECK(qk == game.infosetKey());
                game.apply(am[rng() % n].id);
                ++checked;
            }
        }
        CHECK(checked > 1000);
    }

    // HUNL 短训 + regret 表存盘往返。
    {
        Rng rng(777);
        StrengthModel& sm = StrengthModel::instance();
        RegretTable tab(kAbstractStride);
        HUNLGame root(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm);
        mcfrTrain(root, tab, 20000, rng);
        CHECK(tab.size() > 100);

        HUNLGame g(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm);
        g.deal(rng);
        const uint64_t key = g.infosetKey();
        const uint32_t idx = tab.intern(key);
        bool legal[kAbstractStride];
        g.legalMask(legal);
        float before[8] = {};
        tab.averageStrategy(idx, legal, before);

        const std::string path = "bp_test_roundtrip.bin";
        CHECK(tab.save(path));
        RegretTable tab2(kAbstractStride);
        CHECK(tab2.load(path));
        CHECK(tab2.size() == tab.size());
        const int64_t idx2 = tab2.find(key);
        CHECK(idx2 >= 0);
        float after[8] = {};
        tab2.averageStrategy(static_cast<uint32_t>(idx2), legal, after);
        bool same = true;
        for (int a = 0; a < kAbstractStride; ++a) if (std::fabs(before[a] - after[a]) > 1e-6) same = false;
        CHECK(same);
        std::remove(path.c_str());

        // 平均策略归一。
        bool all[kAbstractStride] = {true, true, true, true, true};
        float avg[8] = {};
        tab.averageStrategy(idx, all, avg);
        float sum = 0.0f;
        for (int a = 0; a < kAbstractStride; ++a) sum += avg[a];
        CHECK_NEAR(sum, 1.0, 1e-5);
    }

    // 座位必须进 infoset key：SB / BB 同街同序列也不能共用一行 regret。
    {
        uint8_t seq[2] = {AB_RAISE_05, AB_CHECK_CALL};
        CHECK(packInfoset(ST_FLOP, 300, 3, seq, 2, 0) !=
              packInfoset(ST_FLOP, 300, 3, seq, 2, 1));
        CHECK(packInfoset(ST_RIVER, 4800, 7, seq, 2, 1) ==
              packInfoset(ST_RIVER, 4800, 7, seq, 2, 1));
    }

    // 压缩历史（每街 2 bit）必须独立进 key，且不覆盖旧口径。
    {
        uint8_t seq[2] = {AB_RAISE_05, AB_CHECK_CALL};
        CHECK(packInfoset(ST_TURN, 600, 3, seq, 2, 0, 0) ==
              packInfoset(ST_TURN, 600, 3, seq, 2, 0));
        CHECK(packInfoset(ST_TURN, 600, 3, seq, 2, 0, 1) !=
              packInfoset(ST_TURN, 600, 3, seq, 2, 0, 0));
        CHECK(packInfoset(ST_TURN, 600, 3, seq, 2, 0, 2) !=
              packInfoset(ST_TURN, 600, 3, seq, 2, 0, 1));
        CHECK(packInfoset(ST_TURN, 600, 3, seq, 2, 1, 2) !=
              packInfoset(ST_TURN, 600, 3, seq, 2, 0, 2));
    }

    // 蒸馏槽映射（abstract -> 19 槽）：归一、只落在合法槽、部署翻译可执行。
    {
        Rng rng(31337);
        StrengthModel& sm = StrengthModel::instance();
        RegretTable tab(kAbstractStride);
        HUNLGame root(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm);
        mcfrTrain(root, tab, 3000, rng);
        int checked = 0;
        for (int g = 0; g < 120; ++g) {
            HUState s = dealNewHand(rng);
            int steps = 0;
            while (!s.finished && steps++ < 30) {
                float target[kNumActions] = {};
                abstractToSlots(s, tab, kDefaultBuckets, kDefaultRaiseCap, target);
                LegalMove lm[kNumActions];
                const int m = legalMoves(s, lm);
                bool isLegal[kNumActions] = {};
                for (int j = 0; j < m; ++j) isLegal[lm[j].slot] = true;
                double sum = 0.0;
                for (int a = 0; a < kNumActions; ++a) {
                    CHECK(target[a] >= 0.0f);
                    if (!isLegal[a]) CHECK(target[a] == 0.0f);
                    sum += target[a];
                }
                CHECK_NEAR(sum, 1.0, 1e-4);
                float abs[kAbstractStride] = {};
                queryBlueprint(s, tab, kDefaultBuckets, kDefaultRaiseCap, abs);
                AbstractMove am[kAbstractStride];
                const int n = legalAbstract(s, kDefaultRaiseCap, am);
                for (int i = 0; i < n; ++i) {
                    if (am[i].id == AB_CHECK_CALL)
                        // R70：check 与 call 分槽，抽象的 AB_CHECK_CALL 按局面落到其中一个。
                        CHECK(target[kSlotCheck] + target[kSlotCall] >=
                              abs[AB_CHECK_CALL] - 1e-4f);
                }
                const Move mv = sampleBlueprintMove(s, tab, kDefaultBuckets, kDefaultRaiseCap,
                                                    rng, 1.0f);
                if (mv.kind == MK_RAISE) CHECK(canRaiseTo(s, mv.to));
                applyMove(s, mv, rng);
                ++checked;
            }
        }
        CHECK(checked > 300);
    }

    // BR 工具自洽：空表（均匀策略）与训练表都能跑出有限值；双方都按蓝图走时
    // 零和值有限（精确自洽由 blueprint-br --self-play-check 的大样本检查）。
    {
        Rng rng(555);
        StrengthModel& sm = StrengthModel::instance();
        RegretTable emptyTab(kAbstractStride);
        RegretTable trainedTab(kAbstractStride);
        HUNLGame root(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm);
        mcfrTrain(root, trainedTab, 20000, rng);
        BrConfig cfg;
        cfg.samples = 2;
        cfg.seed = 8080;
        cfg.bothSeats = true;
        const BrResult ru = runBlueprintBR(emptyTab, cfg);
        const BrResult rt = runBlueprintBR(trainedTab, cfg);
        CHECK(ru.valid && rt.valid);
        CHECK(ru.nodes > 0 && rt.nodes > 0);
        CHECK(std::isfinite(ru.exploitBb) && std::isfinite(rt.exploitBb));
        cfg.selfPlayCheck = true;
        const BrResult rz = runBlueprintBR(trainedTab, cfg);
        CHECK(rz.valid && std::isfinite(rz.exploitBb));

        // 按终局街分解：四个分量必须有限（样本少，不做精确加总校验）。
        cfg.selfPlayCheck = false;
        cfg.byStreet = true;
        const BrResult rb = runBlueprintBR(trainedTab, cfg);
        CHECK(rb.valid);
        for (int st = 0; st < 4; ++st) CHECK(std::isfinite(rb.exploitByStreetBb[st]));
    }

    // 召回口径贯通：recall=1 训练的表可用 recall=1 查到，key 与训练侧一致。
    {
        Rng rng(2468);
        StrengthModel& sm = StrengthModel::instance();
        RegretTable tab(kAbstractStride);
        HUNLGame root(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm, 1);
        mcfrTrain(root, tab, 20000, rng);
        CHECK(tab.size() > 500);
        HUNLGame g(&rng, kDefaultBuckets, kDefaultRaiseCap, &sm, 1);
        g.deal(rng);
        int steps = 0;
        int hits = 0;
        while (!g.terminal() && steps++ < 20) {
            float abs[kAbstractStride] = {};
            const bool found = queryBlueprint(g.state, tab, kDefaultBuckets, kDefaultRaiseCap,
                                              abs, 1);
            if (found) ++hits;
            // 旧口径（recall=0）不应命中同一行。
            const int64_t idx1 = tab.find(g.infosetKey());
            CHECK(idx1 >= 0);
            AbstractMove am[kAbstractStride];
            const int n = legalAbstract(g.state, kDefaultRaiseCap, am);
            g.apply(am[rng() % n].id);
        }
        CHECK(hits > 0);
    }
}

// R64 M3 回归：翻牌层势能桶表的查表一致性。
//
// 背景（2026-11-15 03:41 实测定位的 bug）：
//   buildFlopPotTable 把**全局桶号**（强度组 × 组内子簇）写进 buckets_，
//   而 FlopPotTable::lookup() 又在返回前**再乘一次强度组**（g*b2 + sub），
//   于是运行时桶号 = g*32 + sub ≥ 256，被上层静默截断到 255
//   ⇒ 强度组 ≥8（强度分位 ≥0.5）的全部翻牌手塌进同一个桶，翻牌街 ε 4.346 → 14.826。
//
// 本测试钉住不变量：**lookup() 必须原样返回表里存的那个桶号**，且必须落在 [0,256)。
// 旧实现会在这两条上同时失败。
void testFlopPotTable() {
    section("FlopPotTable 查表一致性（R64 M3 回归）");
    using namespace texas;

    constexpr int kGroups = 4;    // 4 个强度组
    constexpr int kSub = 4;       // 每组 4 个势能子簇（⇒ 全局桶号 = g*4 + sub）
    constexpr int kMaxBucket = 256;

    // 构造一批翻牌手（板面固定 3 张，洞牌从剩下��牌里取）
    struct Hand {
        Card hole[2];
        Card board[3];
        uint64_t key;
        int bucket;
    };
    std::vector<Hand> hands;
    std::vector<uint64_t> seen;
    Card board[3] = {static_cast<Card>(0), static_cast<Card>(4), static_cast<Card>(8)};
    for (int a = 0; a < 52; ++a) {
        if (a == 0 || a == 4 || a == 8) continue;
        for (int b = a + 1; b < 52; ++b) {
            if (b == 0 || b == 4 || b == 8) continue;
            Hand h;
            h.hole[0] = static_cast<Card>(a);
            h.hole[1] = static_cast<Card>(b);
            for (int i = 0; i < 3; ++i) h.board[i] = board[i];
            h.key = canonicalJointKey(h.hole, h.board, 3);
            if (std::find(seen.begin(), seen.end(), h.key) != seen.end()) continue;
            seen.push_back(h.key);
            hands.push_back(h);
        }
    }
    CHECK(hands.size() > 100);

    // 造表：全局桶号 = 强度组 × 子簇数 + 组内子簇（与 buildFlopPotTable 的存储约定一致）
    FlopPotTable t;
    t.setScheme(1, kGroups);
    t.centroids().assign(kGroups * kSub, std::vector<int>(1, 0));
    for (size_t i = 0; i < hands.size(); ++i) {
        const int g = t.strengthGroup(hands[i].hole, hands[i].board, 3);
        const int sub = static_cast<int>(i % kSub);
        hands[i].bucket = g * kSub + sub;
        t.keys().push_back(hands[i].key);
        t.buckets().push_back(static_cast<uint16_t>(hands[i].bucket));
    }
    // keys 必须升序（load 之后用 lower_bound 查）
    std::vector<size_t> order(hands.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t x, size_t y) { return hands[x].key < hands[y].key; });
    FlopPotTable t2;
    t2.setScheme(1, kGroups);
    t2.centroids().assign(kGroups * kSub, std::vector<int>(1, 0));
    t2.keys().clear();
    t2.buckets().clear();
    for (size_t idx : order) {
        t2.keys().push_back(hands[idx].key);
        t2.buckets().push_back(static_cast<uint16_t>(hands[idx].bucket));
    }

    const std::string tmp = "/tmp/perfecttexas_flop_table_selftest.bin";
    CHECK(t2.save(tmp));
    FlopPotTable loaded;
    CHECK(loaded.load(tmp));
    CHECK(loaded.size() == hands.size());
    CHECK(loaded.strengthGroups() == kGroups);

    // ★ 核心不变量：lookup() 原样返回存储的桶号，且不越界
    int mismatches = 0;
    int outOfRange = 0;
    for (const auto& h : hands) {
        const int got = loaded.lookup(h.hole, h.board, 3);
        if (got != h.bucket) ++mismatches;
        if (got < 0 || got >= kMaxBucket) ++outOfRange;
    }
    CHECK_NEAR(static_cast<double>(mismatches), 0.0, 0.5);
    CHECK_NEAR(static_cast<double>(outOfRange), 0.0, 0.5);

    // 查不到的类返回 -1（调用方据此回落到现状抽象）。
    // 用一个**牌面点数与表里不同**的板面（表里是 2,3,4，这里是 2,2,3），
    // 保证它不在表内（同花色置换会把同点数的板面规范化到同一个类）。
    {
        Card weirdHole[2] = {static_cast<Card>(3), static_cast<Card>(5)};
        Card weirdBoard[3] = {static_cast<Card>(0), static_cast<Card>(1), static_cast<Card>(2)};
        CHECK(loaded.lookup(weirdHole, weirdBoard, 3) == -1);
    }
    std::remove(tmp.c_str());
}

int main() {
    testCards();
    testRules();
    testFeatures();
    testAnyAmount();
    testPpo();
    testNetwork();
    testOppModel();
    testRangeEq();
    testTeacher();
    testLeague();
    testEnsemble();
    testSharpSelfPlay();
    testMixedFrozen();
    testLearnerSeatBias();
    testDuplicateDeals();
    testAhNet();
    testPaperStrict();
    testTrinalClipFormula();
    testPolicySearch();
    testRangeSearch();
    testRiverCfr();
    testTurnCfr();
    testBlueprint();
    testFlopPotTable();
    testSlumbotState();
    testSlumbotLastOpp();
    testAllinAdjusted();
    std::printf("\n%d 通过, %d 失败\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
