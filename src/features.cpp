#include "texas/features.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "texas/strength.hpp"

namespace texas {

namespace {

constexpr float kStackF = float(kStartingStack);
constexpr float kPotF = 2.0f * kStartingStack;
// 加注次数没有上限（ACPC 口径），归一化到 6 并对更大的值饱和。
// 6 次加注在 200BB 下已经接近"再加就没意义"的深度。
constexpr float kRaiseNorm = 6.0f;

float raiseNorm(int n) { return std::min(float(n), kRaiseNorm) / kRaiseNorm; }

void putCard(float* plane, Card c) {
    if (c >= 0 && c < kNumCards) plane[c] = 1.0f;
}

}  // namespace

// ---- R63 P0-1：AlphaHoldem 稀疏二值张量编码 ----
// 牌张量：6 通道（底牌/翻牌/转/河/公共/全部）× 4(花色) × 13(点数)。
// 动作张量：24 通道（街 × 该街最近 6 个动作）× 4 行（p1/p2/和/合法）× 9 档。
// 全部历史都在里面（论文口径："all the historical information is encoded"）。
namespace {

constexpr int kActChPerStreet = 6;

// 动作在 9 档列上的落点：fold/check/call 固定；加注按
//   ratio = (delta - needBefore) / (potBefore + needBefore)
// 最近邻映射进 {0.5,0.75,1,1.5,2}；全下单列。
//
// R70：这条公式与 hu.cpp::paperRaiseTos 的生成公式严格互逆——
//   delta = need + f*(pot+need)  ⇒  ratio = f
// 所以「槽位号 = 动作张量列号 = 历史编码档位」三者同源。
// 旧口径（delta/potBefore）在面对下注时会把 1 倍底池的加注错记成 1.5 档。
int actOptionOf(MoveKind kind, int delta, int potBefore, bool allin, int needBefore) {
    if (kind == MK_FOLD) return 0;
    if (kind == MK_CHECK) return 1;
    if (kind == MK_CALL) return 2;
    if (allin) return 8;
    const double unit = double(potBefore) + double(needBefore);
    const double ratio = (unit > 0.0) ? (double(delta) - double(needBefore)) / unit : 0.0;
    static constexpr double kCols[5] = {0.5, 0.75, 1.0, 1.5, 2.0};
    int best = 3;
    double bestd = 1e30;
    for (int i = 0; i < 5; ++i) {
        const double d = std::abs(ratio - kCols[i]);
        if (d < bestd) {
            bestd = d;
            best = 3 + i;
        }
    }
    return best;
}

std::array<int, 4> buildCanonicalSuitMap(const HUState& s) {
    std::array<uint64_t, 4> sig{};
    auto mark = [&](Card c, int stage) {
        if (c < 0 || c >= kNumCards) return;
        const int suit = c % 4;
        const int rank = c / 4;
        sig[static_cast<size_t>(suit)] |=
            uint64_t{1} << static_cast<unsigned>(rank + (3 - stage) * 13);
    };

    for (int i = 0; i < 2; ++i) mark(static_cast<Card>(s.hole[s.toAct][i]), 0);
    for (int i = 0; i < s.boardN && i < 5; ++i) {
        const int stage = (i < 3) ? 1 : ((i == 3) ? 2 : 3);
        mark(static_cast<Card>(s.board[i]), stage);
    }

    std::array<int, 4> order = {0, 1, 2, 3};
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return sig[static_cast<size_t>(a)] > sig[static_cast<size_t>(b)];
    });
    std::array<int, 4> out{};
    for (int canonical = 0; canonical < 4; ++canonical) {
        out[static_cast<size_t>(order[static_cast<size_t>(canonical)])] = canonical;
    }
    return out;
}

void putCardT(float* plane, Card c, const std::array<int, 4>& suitMap) {
    if (c >= 0 && c < kNumCards) {
        plane[suitMap[static_cast<size_t>(c % 4)] * 13 + (c / 4)] = 1.0f;
    }
}

}  // namespace

void encodeAhTensors(const HUState& s, float* cardOut, float* actOut, float* legalMaskOut) {
    std::memset(cardOut, 0, sizeof(float) * kCardTensor);
    std::memset(actOut, 0, sizeof(float) * kActTensor);
    if (legalMaskOut != nullptr) {
        std::memset(legalMaskOut, 0, sizeof(float) * kActOptions);
    }
    const int me = s.toAct;
    const std::array<int, 4> suitMap = buildCanonicalSuitMap(s);

    auto planeOf = [&](int ch) { return cardOut + ch * 52; };
    for (int i = 0; i < 2; ++i)
        putCardT(planeOf(0), static_cast<Card>(s.hole[me][i]), suitMap);
    // 翻/转/河通道随历史累积（翻牌三张永远在 ch1，转牌在 ch2，河牌在 ch3），
    // ch4 汇总全部公共牌。
    for (int i = 0; i < s.boardN && i < 5; ++i) {
        const Card c = static_cast<Card>(s.board[i]);
        if (i < 3) {
            putCardT(planeOf(1), c, suitMap);
        } else if (i == 3) {
            putCardT(planeOf(2), c, suitMap);
        } else {
            putCardT(planeOf(3), c, suitMap);
        }
        putCardT(planeOf(4), c, suitMap);
    }
    // ch5 = 底牌 + 公共牌
    for (int i = 0; i < 2; ++i)
        putCardT(planeOf(5), static_cast<Card>(s.hole[me][i]), suitMap);
    for (int i = 0; i < s.boardN && i < 5; ++i)
        putCardT(planeOf(5), static_cast<Card>(s.board[i]), suitMap);

    // 动作张量：按街分组，每街只留最近 6 个动作。delta（本次投入增量）由
    // potAfter 差分恢复；prevPot 从翻前盲注后的 150 起累计，跨街自然衔接。
    struct ActCell {
        int option = 0;
        int seat = 0;
        int street = 0;
        uint16_t legalMask = 0;
    };
    ActCell cells[kMaxHist];
    int nCells = 0;
    int prevPot = 150;  // 翻前盲注已入池
    for (int i = 0; i < s.histLen && i < kMaxHist; ++i) {
        const HistEntry& e = s.hist[i];
        const int delta = int(e.potAfter) - prevPot;
        cells[nCells].option = actOptionOf(static_cast<MoveKind>(e.kind), delta, prevPot,
                                           e.kind == MK_ALLIN, int(e.needBefore));
        cells[nCells].seat = e.seat;
        cells[nCells].street = e.street;
        cells[nCells].legalMask = e.legalMask;
        ++nCells;
        prevPot = int(e.potAfter);
    }
    // 每街（时间连续）取最后 6 条写入通道，slot 0 = 保留段里最老的。
    int lo = 0;
    for (int st = 0; st < 4; ++st) {
        int hi = lo;
        while (hi < nCells && cells[hi].street == st) ++hi;
        const int from = lo + std::max(0, (hi - lo) - kActChPerStreet);
        int slot = 0;
        for (int i = from; i < hi; ++i, ++slot) {
            float* base = actOut + (st * kActChPerStreet + slot) * 36;
            base[cells[i].seat * 9 + cells[i].option] = 1.0f;  // p1/p2 行
            base[2 * 9 + cells[i].option] = 1.0f;              // 两家动作之和
            // 论文 Figure 3：第 4 行为该历史决策点的完整合法动作掩码。
            if (cells[i].legalMask != 0) {
                for (int col = 0; col < kActOptions; ++col) {
                    if (cells[i].legalMask & static_cast<uint16_t>(1u << col)) {
                        base[3 * 9 + col] = 1.0f;
                    }
                }
            } else {
                base[3 * 9 + cells[i].option] = 1.0f;
            }
        }
        // 本街已用到的通道数（后面写当前合法掩码要找末槽）。
        if (st == s.street) {
            LegalMove lms[32];
            const int nLm = legalMoves(s, lms);
            const int usedSlots = std::min(hi - from, kActChPerStreet);
            const int legalSlot = std::min(usedSlots, kActChPerStreet - 1);
            float* legalRow = actOut + (st * kActChPerStreet + legalSlot) * 36 + 3 * 9;
            std::memset(legalRow, 0, sizeof(float) * kActOptions);
            for (int i = 0; i < nLm; ++i) {
                const LegalMove& lm = lms[i];
                // R70：合法掩码**直接用槽位号**。槽位号与动作张量列号是同一套
                // 编号（fold=0/check=1/call=2/sizes=3..7/allin=8），所以这里
                // 不再二次映射——否则「策略头的槽」与「张量的列」会各说各话。
                const int opt = lm.slot;
                if (opt >= 0 && opt < kActOptions) {
                    legalRow[opt] = 1.0f;
                    if (legalMaskOut != nullptr) legalMaskOut[opt] = 1.0f;
                }
            }
        }
        lo = hi;
    }
}

namespace {

void encodeAhTensors(const HUState& s, Obs& o) {
    encodeAhTensors(s, o.cardT.data(), o.actT.data(), nullptr);
}

}  // namespace

float handStrength(const Card* hole, const Card* board, int boardN) {
    const StrengthModel& model = StrengthModel::instance();
    if (boardN <= 0) return float(model.preflopEquity(hole[0], hole[1]));

    const double pct = model.postflopPercentile(hole, board, boardN);
    const DrawOuts outs = StrengthModel::computeOuts(hole, board, boardN);
    if (outs.total <= 0 || boardN >= 5) return float(pct);

    // 把听牌出路折成"命中后的期望百分位"：当前最佳五张的排名对花听/顺听
    // 严重低估（花听现在只是高牌），只看百分位的机器人会直接弃掉它们。
    // 命中概率用超几何分布精确算：翻牌还有两张，转牌还有一张。
    const int unseen = kNumCards - 2 - boardN;
    double pHit = 0.0;
    if (boardN == 3) {
        const int miss = unseen - outs.total;
        if (miss < 2) {
            pHit = 1.0;
        } else {
            pHit = 1.0 - double(miss * (miss - 1)) / double(unseen * (unseen - 1));
        }
    } else if (boardN == 4) {
        pHit = double(outs.total) / double(unseen);
    }
    const double hitPct = (outs.flush > 0) ? 0.94 : 0.89;
    return float((1.0 - pHit) * pct + pHit * hitPct);
}

float oracleEquity(const HUState& s, int seat, int iters) {
    return float(perfectEquity(s, seat, iters));
}

void encodeObservation(const HUState& s, Obs& o, int equityIters) {
    encodeObservation(s, o, float(perfectEquity(s, s.toAct, equityIters)));
}

void encodeObservation(const HUState& s, Obs& o, float eqActing) {
    o.node.fill(0.0f);
    o.extra.fill(0.0f);
    o.seq.fill(0.0f);

    const int me = s.toAct;
    const int opp = 1 - me;
    const int pot = s.pot();
    const int need = toCall(s, me);

    // ---- 底牌 / 公共牌 ----
    for (int i = 0; i < 2; ++i) {
        putCard(o.node.data() + i * kNumCards, static_cast<Card>(s.hole[me][i]));
    }
    for (int i = 0; i < s.boardN && i < 5; ++i) {
        putCard(o.node.data() + kHoleDim + i * kNumCards, static_cast<Card>(s.board[i]));
    }

    // ---- 标量 ----
    Card hole[2] = {static_cast<Card>(s.hole[me][0]), static_cast<Card>(s.hole[me][1])};
    Card board[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < s.boardN && i < 5; ++i) board[i] = static_cast<Card>(s.board[i]);
    const float strength = handStrength(hole, board, s.boardN);
    const DrawOuts outs = StrengthModel::computeOuts(hole, board, s.boardN);

    float* x = o.node.data() + kHoleDim + kBoardDim;
    x[0] = float(pot) / kStackF;
    x[1] = float(need) / kStackF;
    x[2] = float(s.stack[me]) / kStackF;
    x[3] = float(s.stack[opp]) / kStackF;
    x[4] = (need > 0) ? float(need) / float(pot + need) : 0.0f;
    x[5] = float(s.street) / 3.0f;
    for (int i = 0; i < 4; ++i) x[6 + i] = (s.street == i) ? 1.0f : 0.0f;
    x[10] = (me == 0) ? 1.0f : 0.0f;                       // 小盲 / 按钮
    x[11] = (s.street > 0 && me == 0) ? 1.0f : 0.0f;       // 翻牌后有位置
    x[12] = (pot > 0) ? float(s.lastRaiseTo) / float(pot) : 0.0f;
    const int effStack = std::min<int>(s.stack[0], s.stack[1]);
    x[13] = (pot > 0) ? float(effStack) / float(pot) : 0.0f;
    x[14] = strength;
    x[15] = float(outs.total) / 15.0f;
    x[16] = raiseNorm(s.numRaises);
    x[17] = s.allin[me] ? 1.0f : 0.0f;
    x[18] = s.allin[opp] ? 1.0f : 0.0f;
    x[19] = (pot > 0) ? float(s.contrib[me]) / float(pot) : 0.0f;
    x[20] = (pot > 0) ? float(s.contrib[opp]) / float(pot) : 0.0f;
    x[21] = (s.street == ST_PREFLOP) ? float(StrengthModel::preflopClass(hole[0], hole[1])) / 168.0f : 0.0f;
    x[22] = float(s.boardN) / 5.0f;
    x[23] = 1.0f;

    // ---- 历史序列（最近 kHistSteps 步，前面补零）----
    const int total = std::min<int>(s.histLen, kHistSteps);
    for (int i = 0; i < total; ++i) {
        const HistEntry& e = s.hist[s.histLen - total + i];
        float* t = o.seq.data() + i * kHistDim;
        t[0] = (e.seat == 0) ? 1.0f : 0.0f;
        t[1] = float(e.street) / 3.0f;
        t[2] = float(e.to) / kStackF;
        t[3] = float(e.potAfter) / kPotF;
        t[4] = (e.kind == MK_FOLD) ? 1.0f : 0.0f;
        t[5] = (e.kind == MK_CHECK) ? 1.0f : 0.0f;
        t[6] = (e.kind == MK_CALL) ? 1.0f : 0.0f;
        t[7] = (e.kind == MK_RAISE) ? 1.0f : 0.0f;
        t[8] = (e.kind == MK_ALLIN) ? 1.0f : 0.0f;
        t[9] = 1.0f;
        t[10] = (e.potAfter > 0) ? float(e.to) / float(e.potAfter) : 0.0f;
        t[11] = float(e.street + 1) / 4.0f;
    }

    // ---- 开天眼：对手底牌 + 完美信息胜率 ----
    for (int i = 0; i < 2; ++i) {
        putCard(o.extra.data() + i * kNumCards, static_cast<Card>(s.hole[opp][i]));
    }
    const float eq = eqActing;
    o.equityPerfect = eq;
    float* ex = o.extra.data() + kHoleDim;
    ex[0] = eq;
    ex[1] = (need > 0) ? float(need) / float(pot + need) : 0.0f;  // 底池赔率
    ex[2] = eq - ex[1];                                          // 跟注的边际
    ex[3] = 1.0f;

    // R63 P0-1：AlphaHoldem 稀疏张量（只多花几次 O(hist) 遍历，旧路径不读）。
    encodeAhTensors(s, o);
}

void encodeActionFeature(const HUState& s, const LegalMove& lm,
                         std::array<float, kActionInput>& out) {
    out.fill(0.0f);
    const int me = s.toAct;
    const int opp = 1 - me;
    const int pot = s.pot();
    const int potF = std::max(pot, 1);
    const int to = lm.mv.to;
    const int delta = to - int(s.contrib[me]);
    const bool isRaise = (lm.mv.kind == MK_RAISE || lm.mv.kind == MK_ALLIN);
    const int potAfter = pot + delta;

    switch (lm.mv.kind) {
        case MK_FOLD: out[0] = 1.0f; break;
        case MK_CHECK:
        case MK_CALL: out[1] = 1.0f; break;
        case MK_RAISE: out[2] = 1.0f; break;
        case MK_ALLIN: out[3] = 1.0f; break;
        default: break;
    }

    out[4] = float(to) / float(potF);
    out[5] = float(to) / kStackF;
    out[6] = float(delta) / float(potF);
    out[7] = float(potAfter) / kPotF;
    out[8] = float(s.stack[me] - delta) / kStackF;
    out[9] = (lm.mv.kind == MK_ALLIN) ? 1.0f : 0.0f;
    out[10] = isRaise ? 1.0f : 0.0f;
    out[11] = (potAfter > 0) ? float(std::max(0, to - int(s.contrib[opp]))) / float(potAfter) : 0.0f;
    out[12] = raiseNorm(s.numRaises + (isRaise ? 1 : 0));
    out[13] = 1.0f;
    out[14] = (potF > 0) ? float(delta) / float(potF) : 0.0f;
    out[15] = (s.street == ST_PREFLOP) ? 1.0f : 0.0f;
}

}  // namespace texas
