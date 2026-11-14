#include "texas/range_posterior.hpp"

#include <algorithm>
#include <cmath>

#include "texas/features.hpp"
#include "texas/rivercfr.hpp"
#include "texas/slumbot_range_joint.hpp"
#include "texas/slumbot_range_table.hpp"
#include "texas/turncfr.hpp"

namespace texas {

namespace {

// 动作类型 → 密度表的 kind（0 = fold，1 = check/call，2 = bet/raise）
int densityKind(MoveKind k) {
    if (k == MK_FOLD) return 0;
    if (k == MK_CHECK || k == MK_CALL) return 1;
    return 2;  // MK_RAISE / MK_ALLIN
}

// 对手在当前街的动作类型序列（按发生顺序）。
std::vector<int> opponentActionsOnStreet(const HUState& s, int heroSeat, int street) {
    const int oppSeat = 1 - heroSeat;
    std::vector<int> kinds;
    for (int i = 0; i < s.histLen && i < kMaxHist; ++i) {
        const HistEntry& h = s.hist[i];
        if (static_cast<int>(h.seat) != oppSeat) continue;
        if (static_cast<int>(h.street) != street) continue;
        kinds.push_back(densityKind(static_cast<MoveKind>(h.kind)));
    }
    return kinds;
}

}  // namespace

std::vector<float> rangeFromHistory(const HUState& s, int heroSeat,
                                    const std::vector<std::pair<Card, Card>>& combos,
                                    int boardN, int observedKind) {
    std::vector<float> w(combos.size(), 0.0f);
    if (combos.empty() || boardN < 0 || boardN > 5) return w;

    const int st = static_cast<int>(s.street);
    if (st < 0 || st > 3) return w;
    std::vector<int> kinds = opponentActionsOnStreet(s, heroSeat, st);
    // 对手在这条街还没动作 ⇒ 观测线没有信息 ⇒ 均匀（求解器内部会归一化）
    if (kinds.empty()) {
        if (observedKind >= 0) kinds.push_back(observedKind);
        else {
            std::fill(w.begin(), w.end(), 1.0f);
            return w;
        }
    }

    // 公共牌（只用 boardN 张）
    Card board[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < boardN; ++i) board[i] = static_cast<Card>(s.board[i]);

    // 我方的底牌不可能在对手手里
    const Card hero0 = static_cast<Card>(s.hole[heroSeat][0]);
    const Card hero1 = static_cast<Card>(s.hole[heroSeat][1]);

    // 联合计数 → 精确后验：
    //     P(bin | k1..kn) ∝ P(bin) · Π_i P(k_i | bin)
    //   其中 P(bin) = Σ_kind J[kind][bin] / Σ，  P(k|bin) = J[kind][bin] / Σ_kind J[kind][bin]
    // ⇒ 权重 ∝ (Π_i J[k_i][bin]) / marg[bin]^(n-1)
    // 注意方向：旧的 kOppDensity 存的是 P(bin|kind)（按 kind 归一化），
    // **推不出**后验需要的 P(kind|bin)（边缘 P(kind) 被归一化抹掉了）。
    long long marg[10] = {};
    for (int b = 0; b < 10; ++b) {
        for (int k = 0; k < 3; ++k) marg[b] += kOppJoint[st][k][b];
    }
    double wBin[10];
    for (int b = 0; b < 10; ++b) {
        double p = 1.0;
        for (int k : kinds) p *= static_cast<double>(kOppJoint[st][k][b]);
        const double m = static_cast<double>(marg[b]);
        if (m > 0.0) p /= std::pow(m, static_cast<double>(kinds.size()) - 1.0);
        wBin[b] = p;
    }
    for (size_t i = 0; i < combos.size(); ++i) {
        const Card c0 = combos[i].first;
        const Card c1 = combos[i].second;
        if (c0 == hero0 || c0 == hero1 || c1 == hero0 || c1 == hero1) continue;
        const Card hh[2] = {c0, c1};
        const float pct = handStrength(hh, board, boardN);
        const int bin = std::min(9, std::max(0, static_cast<int>(pct * 10.0f)));
        const double p = wBin[bin];
        if (p > 0.0) w[i] = static_cast<float>(p);
    }
    return w;
}

std::vector<float> rangeWeightsFromJoint(const HUState& s, int targetSeat, int actionKind,
                                         const std::vector<std::pair<Card, Card>>& combos,
                                         int boardN) {
    std::vector<float> w(combos.size(), 0.0f);
    if (combos.empty() || boardN < 0 || boardN > 5) return w;
    const int st = static_cast<int>(s.street);
    if (st < 0 || st > 3 || actionKind < 0 || actionKind > 2) {
        std::fill(w.begin(), w.end(), 1.0f);
        return w;
    }
    // **被推断的那一方**（targetSeat）自己在当前街的动作类型
    // （若有多条则取似然之积 —— 近似条件独立）。
    // ⚠️ 这里是 targetSeat 本身，不是 1-targetSeat：我们要从「他打了什么」反推「他拿着什么」。
    std::vector<int> kinds;
    for (int i = 0; i < s.histLen && i < kMaxHist; ++i) {
        const HistEntry& h = s.hist[i];
        if (static_cast<int>(h.seat) != targetSeat) continue;
        if (static_cast<int>(h.street) != st) continue;
        int kind;
        if (h.kind == MK_FOLD) kind = 0;
        else if (h.kind == MK_CHECK || h.kind == MK_CALL) kind = 1;
        else kind = 2;
        kinds.push_back(kind);
    }
    if (kinds.empty()) kinds.push_back(actionKind);  // 观测动作由调用方给
    if (kinds.empty()) {
        std::fill(w.begin(), w.end(), 1.0f);
        return w;
    }

    // 权重 ∝ Π_i J[street][kind_i][bin]
    double wBin[10];
    for (int b = 0; b < 10; ++b) {
        double p = 1.0;
        for (int k : kinds) p *= static_cast<double>(kOppJoint[st][k][b]);
        wBin[b] = p;
    }
    Card board[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < boardN; ++i) board[i] = static_cast<Card>(s.board[i]);
    const Card h0 = static_cast<Card>(s.hole[targetSeat][0]);
    const Card h1 = static_cast<Card>(s.hole[targetSeat][1]);
    for (size_t i = 0; i < combos.size(); ++i) {
        const Card c0 = combos[i].first;
        const Card c1 = combos[i].second;
        if (c0 == h0 || c0 == h1 || c1 == h0 || c1 == h1) continue;
        const Card hh[2] = {c0, c1};
        const float pct = handStrength(hh, board, boardN);
        const int bin = std::min(9, std::max(0, static_cast<int>(pct * 10.0f)));
        const double p = wBin[bin];
        if (p > 0.0) w[i] = static_cast<float>(p);
    }
    return w;
}

std::vector<float> riverRangeFromHistory(const HUState& s, int heroSeat) {
    const std::vector<RiverCombo> combos = riverCombos(s);
    std::vector<std::pair<Card, Card>> pairs;
    pairs.reserve(combos.size());
    for (const auto& c : combos) pairs.emplace_back(c.c0, c.c1);
    return rangeFromHistory(s, heroSeat, pairs, 5);
}

std::vector<float> turnRangeFromHistory(const HUState& s, int heroSeat) {
    const std::vector<TurnCombo> combos = turnCombos(s);
    std::vector<std::pair<Card, Card>> pairs;
    pairs.reserve(combos.size());
    for (const auto& c : combos) pairs.emplace_back(c.c0, c.c1);
    return rangeFromHistory(s, heroSeat, pairs, 4);
}

RangeStats rangeStats(const std::vector<float>& w, const HUState& s, int heroSeat,
                      const std::vector<std::pair<Card, Card>>& combos, int boardN) {
    RangeStats st0;
    if (combos.empty() || boardN < 0 || boardN > 5) return st0;
    Card board[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < boardN; ++i) board[i] = static_cast<Card>(s.board[i]);
    const Card hero0 = static_cast<Card>(s.hole[heroSeat][0]);
    const Card hero1 = static_cast<Card>(s.hole[heroSeat][1]);

    double sum = 0.0, sum2 = 0.0, tot = 0.0;
    for (size_t i = 0; i < combos.size() && i < w.size(); ++i) {
        if (w[i] <= 0.0f) continue;
        const Card c0 = combos[i].first;
        const Card c1 = combos[i].second;
        if (c0 == hero0 || c0 == hero1 || c1 == hero0 || c1 == hero1) continue;
        const Card hh[2] = {c0, c1};
        const float pct = handStrength(hh, board, boardN);
        sum += pct * w[i];
        sum2 += static_cast<double>(pct) * pct * w[i];
        tot += w[i];
        ++st0.effectiveCombos;
    }
    st0.totalWeight = tot;
    if (tot > 0.0) {
        st0.meanStrength = sum / tot;
        const double var = sum2 / tot - st0.meanStrength * st0.meanStrength;
        st0.stdStrength = var > 0.0 ? std::sqrt(var) : 0.0;
    }
    return st0;
}

}  // namespace texas
