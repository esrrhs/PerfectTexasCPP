#include "texas/hu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace texas {

namespace {

int g_defaultMaxRaises = kNoRaiseCap;

// 论文 5 档加注比例：raiseTo = callTo + round(f * (pot + need))。
// 采用标准 NLHE 的 "pot-sized raise" 口径：跟注额 + f×(底池+跟注额)，
// 与 Figure 3 的 "bet pot" 语义一致（翻前开牌 pot = 3BB）。
// 低于 minRaiseTo 的档非法（跳过）；>= maxRaiseTo 的档交给 all-in 槽。
constexpr double kPaperFrac[5] = {0.5, 0.75, 1.0, 1.5, 2.0};

// 无加注上限时一手牌的动作条数可能超过 kMaxHist。满了之后**左移**而不是
// 直接丢弃：网络只看最近 12 步，丢掉最新的会让 LSTM 看到过期的历史。
void pushHist(HUState& s, int seat, int kind, int to, int needBefore, uint16_t legalMask) {
    if (s.histLen >= kMaxHist) {
        std::memmove(&s.hist[0], &s.hist[1], sizeof(HistEntry) * (kMaxHist - 1));
        --s.histLen;
    }
    HistEntry& e = s.hist[s.histLen++];
    e.seat = static_cast<uint8_t>(seat);
    e.kind = static_cast<uint8_t>(kind);
    e.street = s.street;
    e.to = static_cast<int16_t>(to);
    e.potAfter = static_cast<int32_t>(s.pot());
    e.needBefore = static_cast<int16_t>(needBefore);
    e.legalMask = legalMask;
}

uint16_t computeLegalMask(const HUState& s) {
    LegalMove lm[kNumActions];
    const int n = legalMoves(s, lm);
    uint16_t mask = 0;
    for (int i = 0; i < n; ++i) {
        if (lm[i].slot >= 0 && lm[i].slot < kNumActions) {
            mask |= static_cast<uint16_t>(1u << lm[i].slot);
        }
    }
    return mask;
}

// 本街结束：发下一条街，或者直接跑到摊牌。
void closeStreet(HUState& s) {
    if (s.street == ST_RIVER) {
        s.finished = 1;
        return;
    }
    if (s.allin[0] || s.allin[1]) {
        s.boardN = 5;
        s.finished = 1;
        return;
    }
    ++s.street;
    s.boardN = (s.street == ST_FLOP) ? 3 : static_cast<uint8_t>(s.street + 2);
    s.contrib[0] = s.contrib[1] = 0;
    s.acted[0] = s.acted[1] = 0;
    s.lastRaiseTo = 0;
    s.lastRaiseSize = 0;
    s.numRaises = 0;
    s.lastAggressor = 255;
    s.toAct = 1;  // 翻牌后大盲先行动，小盲（按钮）在后
}

double equityFromScores(int s0, int s1) {
    return (s0 > s1) ? 1.0 : ((s0 < s1) ? 0.0 : 0.5);
}

}  // namespace

int minRaiseTo(const HUState& s, int seat) {
    const int p = (seat < 0) ? int(s.toAct) : seat;
    if (s.finished || p < 0 || p > 1) return 1;
    const int maxTo = int(s.contrib[p]) + int(s.stack[p]);
    if (p != int(s.toAct)) return maxTo;  // 非行动者的"区间"没有意义，返回上限
    if (s.allin[1 - p]) return maxTo + 1;  // 对手已全下，不能再加注
    if (int(s.stack[p]) <= toCall(s, p)) return maxTo + 1;  // 筹码不够跟，只能跟/弃
    int minTo = int(s.lastRaiseTo) + std::max<int>(s.lastRaiseSize, kBigBlind);
    if (minTo <= int(s.contrib[p])) minTo = int(s.contrib[p]) + kBigBlind;
    if (minTo > maxTo) minTo = maxTo;  // 筹码不够一个完整的最小加注 -> 只能全下
    return minTo;
}

int maxRaiseTo(const HUState& s, int seat) {
    const int p = (seat < 0) ? int(s.toAct) : seat;
    if (p < 0 || p > 1) return 0;
    return int(s.contrib[p]) + int(s.stack[p]);
}

bool isRaisePossible(const HUState& s, int seat) {
    const int p = (seat < 0) ? int(s.toAct) : seat;
    if (s.finished) return false;
    if (s.maxRaisesPerStreet != 0 && s.numRaises >= s.maxRaisesPerStreet) return false;
    return minRaiseTo(s, p) <= maxRaiseTo(s, p) && !s.allin[1 - p];
}

bool canRaiseTo(const HUState& s, int to, int seat) {
    if (!isRaisePossible(s, seat)) return false;
    const int hi = maxRaiseTo(s, seat);
    if (to < 1 || to > hi) return false;
    // ACPC：把对手打全下的加注只要"加注额 >= 1"就合法，不要求够到最小加注。
    // 所以顶到全部筹码那一档永远合法（单挑里这会让本街不再重新开火，因为对手已 all-in）。
    if (to == hi) return true;
    return to >= minRaiseTo(s, seat);
}

int amountInBand(int lo, int hi, double u) {
    if (hi <= lo) return lo;
    if (!(u > 0.0)) return lo;
    if (u >= 1.0) return hi;
    const double r = double(hi) / double(lo);
    int a = static_cast<int>(std::llround(double(lo) * std::pow(r, u)));
    if (a < lo) a = lo;
    if (a > hi) a = hi;
    return a;
}

Move makeRaise(const HUState& s, int to, int seat) {
    Move m;
    const int p = (seat < 0) ? int(s.toAct) : seat;
    const int lo = minRaiseTo(s, p);
    const int hi = maxRaiseTo(s, p);
    if (!isRaisePossible(s, p)) {
        m.kind = (toCall(s, p) > 0) ? MK_FOLD : MK_CHECK;
        m.to = s.contrib[p];
        return m;
    }
    if (to < lo) to = lo;
    if (to >= hi) {
        m.kind = MK_ALLIN;
        m.to = static_cast<int16_t>(hi);
        return m;
    }
    m.kind = MK_RAISE;
    m.to = static_cast<int16_t>(to);
    return m;
}

void setDefaultMaxRaises(int n) {
    if (n < 0) n = 0;
    if (n > 255) n = 255;
    g_defaultMaxRaises = n;
}

int defaultMaxRaises() { return g_defaultMaxRaises; }

int paperRaiseTos(const HUState& s, int p, int* out) {
    const int need = toCall(s, p);
    const int callTo = int(s.contrib[p]) + need;
    const int lo = minRaiseTo(s, p);
    const int hi = maxRaiseTo(s, p);
    if (lo >= hi) return 0;
    const double unit = double(s.pot()) + double(need);
    int m = 0;
    for (double f : kPaperFrac) {
        if (m >= kMaxSizes) break;
        const int to = callTo + static_cast<int>(std::llround(f * unit));
        if (to < lo) continue;   // 低于最小加注额：这一档不合法
        if (to >= hi) continue;  // >= 全下额：交给 all-in 槽
        out[m++] = to;
    }
    return m;
}

HUState makeState(const Card* hole0, const Card* hole1, const Card* board, int boardN) {
    HUState s;
    s.hole[0][0] = static_cast<uint8_t>(hole0[0]);
    s.hole[0][1] = static_cast<uint8_t>(hole0[1]);
    s.hole[1][0] = static_cast<uint8_t>(hole1[0]);
    s.hole[1][1] = static_cast<uint8_t>(hole1[1]);
    for (int i = 0; i < 5; ++i) s.board[i] = board ? static_cast<uint8_t>(board[i]) : 0;
    s.boardN = static_cast<uint8_t>(boardN);
    s.stack[0] = kStartingStack - kSmallBlind;
    s.stack[1] = kStartingStack - kBigBlind;
    s.contrib[0] = kSmallBlind;
    s.contrib[1] = kBigBlind;
    s.total[0] = kSmallBlind;
    s.total[1] = kBigBlind;
    s.street = ST_PREFLOP;
    s.toAct = 0;
    s.lastRaiseTo = kBigBlind;
    s.lastRaiseSize = kBigBlind;
    s.numRaises = 0;
    s.maxRaisesPerStreet = static_cast<uint8_t>(g_defaultMaxRaises);
    s.lastAggressor = 255;
    s.folded = 255;
    s.allin[0] = s.allin[1] = 0;
    s.acted[0] = s.acted[1] = 0;
    s.finished = 0;
    s.histLen = 0;
    return s;
}

HUState dealNewHand(Rng& rng) {
    Card deck[kNumCards];
    for (int i = 0; i < kNumCards; ++i) deck[i] = i;
    for (int i = kNumCards - 1; i > 0; --i) {
        std::uniform_int_distribution<int> d(0, i);
        std::swap(deck[i], deck[d(rng)]);
    }
    Card h0[2] = {deck[0], deck[1]};
    Card h1[2] = {deck[2], deck[3]};
    Card board[5] = {deck[4], deck[5], deck[6], deck[7], deck[8]};
    return makeState(h0, h1, board, 0);
}

int legalMoves(const HUState& s, LegalMove* out) {
    if (s.finished) return 0;
    const int p = s.toAct;
    const int o = 1 - p;
    const int need = toCall(s, p);
    const int myStack = s.stack[p];
    int n = 0;

    // need > 0：弃牌 + 跟注是两个**不同**的槽（R70 论文 nb=9）。
    // need == 0：只发 check，**不发 fold**（没有可弃的牌）。
    if (need > 0) {
        out[n].slot = kSlotFold;
        out[n].mv.kind = MK_FOLD;
        out[n].mv.to = s.contrib[p];
        ++n;

        const int callTo = s.contrib[p] + std::min(need, myStack);
        out[n].slot = kSlotCall;
        out[n].mv.kind = MK_CALL;
        out[n].mv.to = static_cast<int16_t>(callTo);
        ++n;
    } else {
        out[n].slot = kSlotCheck;
        out[n].mv.kind = MK_CHECK;
        out[n].mv.to = s.contrib[p];
        ++n;
    }

    const int callTo = s.contrib[p] + std::min(need, myStack);
    const int maxTo = s.contrib[p] + myStack;
    // 加注次数上限默认是 0 = 无上限（ACPC 口径）。设了上限时按上限截断。
    const bool raiseAllowed =
        (s.maxRaisesPerStreet == 0 || s.numRaises < s.maxRaisesPerStreet);
    const bool canRaise = raiseAllowed && !s.allin[o] && myStack > need;
    if (canRaise) {
        // 5 个固定加注档（论文口径）。每档是**单点金额**（toHi == to），
        // 且槽位号严格固定为 slotOfSize(i)（3..7 恒对应 0.5/0.75/1/1.5/2 倍底池），
        // 低档因低于 minRaiseTo 被跳过时绝不左移高档槽位，保证与动作张量列号恒一致。
        const int lo = minRaiseTo(s, p);
        const int hi = maxRaiseTo(s, p);
        if (lo < hi) {
            const double unit = double(s.pot()) + double(need);
            int prevTo = -1;
            for (int i = 0; i < kMaxSizes; ++i) {
                const int to = callTo + static_cast<int>(std::llround(kPaperFrac[i] * unit));
                if (to < lo) continue;
                if (to >= hi) continue;
                if (to == prevTo) continue;
                out[n].slot = slotOfSize(i);
                out[n].mv.kind = MK_RAISE;
                out[n].mv.to = static_cast<int16_t>(to);
                out[n].toHi = to;
                prevTo = to;
                ++n;
            }
        }
        // 全下单独占一槽（to == toHi == maxRaiseTo）。
        if (maxTo > callTo) {
            out[n].slot = kSlotAllIn;
            out[n].mv.kind = MK_ALLIN;
            out[n].mv.to = static_cast<int16_t>(maxTo);
            out[n].toHi = maxTo;
            ++n;
        }
    }
    if (n > kNumActions) n = kNumActions;  // 防御：调用方的缓冲区就是 kNumActions
    return n;
}

void applyMove(HUState& s, const Move& m, Rng& rng) {
    (void)rng;  // 公共牌在开局时一次发定，机会节点只推进 boardN，不需要再抽
    if (s.finished) return;
    const int p = s.toAct;
    const int o = 1 - p;
    // R70：在改 contrib **之前**取跟注缺口与合法动作掩码。动作张量按
    // (delta - need)/(pot + need) 把加注映射回 5 个固定档，并用 legalMask 填充历史通道第 4 行。
    const int needBefore = toCall(s, p);
    const uint16_t legalMaskBefore = computeLegalMask(s);

    if (m.kind == MK_FOLD) {
        s.folded = static_cast<uint8_t>(p);
        s.finished = 1;
        pushHist(s, p, MK_FOLD, s.contrib[p], needBefore, legalMaskBefore);
        return;
    }

    int to = m.to;
    if (to < s.contrib[p]) to = s.contrib[p];
    const int myMax = int(s.contrib[p]) + int(s.stack[p]);
    if (to > myMax) to = myMax;
    const int delta = to - int(s.contrib[p]);
    s.contrib[p] = static_cast<int16_t>(to);
    s.stack[p] = static_cast<int16_t>(s.stack[p] - delta);
    s.total[p] = static_cast<int16_t>(s.total[p] + delta);
    s.acted[p] = 1;

    if (m.kind == MK_RAISE || m.kind == MK_ALLIN) {
        s.lastRaiseSize = static_cast<int16_t>(to - int(s.lastRaiseTo));
        s.lastRaiseTo = static_cast<int16_t>(to);
        ++s.numRaises;
        s.lastAggressor = static_cast<uint8_t>(p);
        s.acted[o] = 0;
    }
    if (s.stack[p] == 0) s.allin[p] = 1;

    pushHist(s, p, m.kind, to, needBefore, legalMaskBefore);

    if (s.acted[0] && s.acted[1] && s.contrib[0] == s.contrib[1]) {
        closeStreet(s);
    } else if (s.allin[0] && s.allin[1]) {
        s.boardN = 5;
        s.finished = 1;
    } else {
        s.toAct = static_cast<uint8_t>(o);
    }
}

int showdownWinner(const HUState& s) {
    Card a[7];
    Card b[7];
    for (int i = 0; i < 2; ++i) {
        a[i] = s.hole[0][i];
        b[i] = s.hole[1][i];
    }
    for (int i = 0; i < 5; ++i) {
        a[2 + i] = s.board[i];
        b[2 + i] = s.board[i];
    }
    const int s0 = evaluate7(a);
    const int s1 = evaluate7(b);
    if (s0 > s1) return 0;
    if (s1 > s0) return 1;
    return 2;
}

int payoff(const HUState& s, int p) {
    if (!s.finished) return 0;
    const int pot = s.pot();
    if (s.folded != 255) {
        return (s.folded == p) ? -int(s.total[p]) : pot - int(s.total[p]);
    }
    const int w = showdownWinner(s);
    if (w == 2) {
        // 平分时奇数筹码给 0 号位，两人净收益之和仍为 0
        const int p0 = pot - pot / 2;
        return (p == 0) ? p0 - int(s.total[0]) : pot / 2 - int(s.total[1]);
    }
    return (w == p) ? pot - int(s.total[p]) : -int(s.total[p]);
}

double perfectEquity(const HUState& s, int p, int iters, bool exactFlop) {
    const int boardN = s.boardN;
    const Card h0[2] = {static_cast<Card>(s.hole[0][0]), static_cast<Card>(s.hole[0][1])};
    const Card h1[2] = {static_cast<Card>(s.hole[1][0]), static_cast<Card>(s.hole[1][1])};

    bool used[kNumCards] = {};
    used[h0[0]] = used[h0[1]] = used[h1[0]] = used[h1[1]] = true;
    Card rest[kNumCards];
    int nRest = 0;
    for (int c = 0; c < kNumCards; ++c) {
        bool onBoard = false;
        for (int i = 0; i < boardN; ++i) {
            if (int(s.board[i]) == c) onBoard = true;
        }
        if (used[c] || onBoard) continue;
        rest[nRest++] = c;
    }

    Card board[5];
    for (int i = 0; i < boardN; ++i) board[i] = static_cast<Card>(s.board[i]);

    // 转牌/河牌能精确枚举（44 / 1 种）；翻牌默认抽样，exactFlop 时精确枚举
    // C(45,2)=990 种（约 90us）。翻牌前一律抽样：精确枚举 C(48,5)=1.7M 次
    // 评估约 0.3s/手，不能放进训练循环。
    if (boardN >= 4 || (exactFlop && boardN == 3)) {
        if (boardN == 5) {
            Card a[7] = {h0[0], h0[1], board[0], board[1], board[2], board[3], board[4]};
            Card b[7] = {h1[0], h1[1], board[0], board[1], board[2], board[3], board[4]};
            const double eq0 = equityFromScores(evaluate7(a), evaluate7(b));
            return (p == 0) ? eq0 : 1.0 - eq0;
        }
        double acc = 0.0;
        int cnt = 0;
        auto addBoard = [&]() {
            Card a[7] = {h0[0], h0[1], board[0], board[1], board[2], board[3], board[4]};
            Card b[7] = {h1[0], h1[1], board[0], board[1], board[2], board[3], board[4]};
            acc += equityFromScores(evaluate7(a), evaluate7(b));
            ++cnt;
        };
        if (5 - boardN == 1) {
            for (int i = 0; i < nRest; ++i) {
                board[4] = rest[i];
                addBoard();
            }
        } else {
            // 翻牌：两张未来公牌，无序枚举 C(nRest,2)
            for (int i = 0; i < nRest; ++i) {
                board[3] = rest[i];
                for (int j = i + 1; j < nRest; ++j) {
                    board[4] = rest[j];
                    addBoard();
                }
            }
        }
        const double eq0 = acc / cnt;
        return (p == 0) ? eq0 : 1.0 - eq0;
    }

    static thread_local Rng rng(0x9e3779b97f4a7c15ULL + 17);
    const int need = 5 - boardN;
    double acc = 0.0;
    Card pool[kNumCards];
    for (int it = 0; it < iters; ++it) {
        std::copy(rest, rest + nRest, pool);
        for (int i = 0; i < need; ++i) {
            std::uniform_int_distribution<int> d(i, nRest - 1);
            std::swap(pool[i], pool[d(rng)]);
            board[boardN + i] = pool[i];
        }
        Card a[7] = {h0[0], h0[1], board[0], board[1], board[2], board[3], board[4]};
        Card b[7] = {h1[0], h1[1], board[0], board[1], board[2], board[3], board[4]};
        acc += equityFromScores(evaluate7(a), evaluate7(b));
    }
    const double eq0 = acc / iters;
    return (p == 0) ? eq0 : 1.0 - eq0;
}

std::string moveToString(const HUState& s, const Move& m) {
    char buf[48];
    switch (m.kind) {
        case MK_FOLD:
            return "fold";
        case MK_CHECK:
            return "check";
        case MK_CALL:
            std::snprintf(buf, sizeof buf, "call %d", int(m.to) - int(s.contrib[s.toAct]));
            return buf;
        case MK_RAISE:
            std::snprintf(buf, sizeof buf, "raise %d", int(m.to));
            return buf;
        case MK_ALLIN:
            std::snprintf(buf, sizeof buf, "allin %d", int(m.to));
            return buf;
        default:
            return "?";
    }
}

std::string boardToString(const HUState& s) {
    std::string out;
    for (int i = 0; i < s.boardN; ++i) {
        if (!out.empty()) out += ' ';
        out += cardToString(s.board[i]);
    }
    return out.empty() ? "-" : out;
}

}  // namespace texas
