#include "texas/bp_abstract.hpp"

#include <cmath>

namespace texas {

std::array<int, kRiverAxisBins> turnPotentialHist(const StrengthModel& sm, const Card* hole,
                                                   const Card* board4) {
    std::array<int, kRiverAxisBins> h{};
    h.fill(0);
    bool used[kNumCards] = {false};
    for (int i = 0; i < 2; ++i) used[hole[i]] = true;
    for (int i = 0; i < 4; ++i) used[board4[i]] = true;

    Card five[5];
    five[0] = hole[0];
    five[1] = hole[1];
    for (int i = 0; i < 4; ++i) five[2 + i] = board4[i];

    for (int c = 0; c < kNumCards; ++c) {
        if (used[c]) continue;
        five[4] = c;
        ++h[riverAxisBin(sm, hole, five, 5)];
    }
    return h;
}

void histMoments(const std::array<int, kRiverAxisBins>& h, double* mean, double* stddev) {
    long long total = 0;
    long long s1 = 0;
    long long s2 = 0;
    for (int i = 0; i < kRiverAxisBins; ++i) {
        const long long n = h[i];
        if (n == 0) continue;
        total += n;
        s1 += static_cast<long long>(i) * n;
        s2 += static_cast<long long>(i) * i * n;
    }
    if (total == 0) {
        *mean = 0.0;
        *stddev = 0.0;
        return;
    }
    const double m = static_cast<double>(s1) / static_cast<double>(total);
    const double v = static_cast<double>(s2) / static_cast<double>(total) - m * m;
    *mean = m;
    *stddev = v > 0.0 ? std::sqrt(v) : 0.0;
}

double wasserstein1(const std::array<int, kRiverAxisBins>& a,
                     const std::array<int, kRiverAxisBins>& b) {
    // 1D EMD（有序轴）：|∫ F_a(x) - F_b(x) dx|，用累积计数差求和。
    // 两边总和可能不同（此处总是相同：都等于未见牌数），先各自归一到概率再算。
    long long ta = 0, tb = 0;
    for (int i = 0; i < kRiverAxisBins; ++i) {
        ta += a[i];
        tb += b[i];
    }
    if (ta == 0 || tb == 0) return 0.0;
    const double invA = 1.0 / static_cast<double>(ta);
    const double invB = 1.0 / static_cast<double>(tb);
    double ca = 0.0, cb = 0.0, acc = 0.0;
    for (int i = 0; i < kRiverAxisBins; ++i) {
        ca += a[i] * invA;
        cb += b[i] * invB;
        acc += std::fabs(ca - cb);
    }
    return acc;
}

}  // namespace texas
