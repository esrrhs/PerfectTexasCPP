#pragma once
//
// R64 路线 C —— potential-aware 抽象（robopoker 式特征空间）
//
// 动机（见 docs/ROBOPOKER_CFR_NOTES.md §2.1）：
//   我们现在的牌力桶是「**当前强度分位 + 听牌修正**」再等质量切桶；
//   robopoker 的牌力桶是「**下一街抽象桶上的分布**」再用 EMD 聚类。
//   两者是不同的特征空间：robopoker 的桶在「后续街可玩性」上有分辨率，
//   我们的桶在「当前摊牌价值」上有分辨率。R2 实测证明「瘦 key + 提访问密度」不够，
//   真正缺的是这个特征空间 + 翻后重解。
//
// 本文件（v1）只做两件事：
//   1. **河牌轴**：把 7 张牌的最优五张 strength 分位切成 101 档（有序轴）。
//   2. **转牌势能直方图**：对一副转牌手，把 46 张未见牌逐张当河牌，算它在河牌轴上的
//      档位，统计成 101 维直方图 —— 这就是「下一街抽象桶上的分布」。
//   3. **1D 有序轴上的 Wasserstein-1**（= EMD 的 1D 特例，O(d) 而非 O(d²·iters)），
//      用来度量「两副手的后续街分布有多像」。
//
// 河牌轴是有序的（胜率分位），所以转牌→河牌这一层的 EMD 可以用 W1 精确算；
// 翻牌→转牌那一层转牌桶本身无序，但可以用「转牌桶按其质心河牌势能排序」把它变成
// 有序轴，于是整条链都能用 W1（见 docs/R64_POTENTIAL_AWARE_CFR.md §2.3 的设计决策）。
//
#include <array>
#include <cstdint>
#include <vector>

#include "texas/card.hpp"
#include "texas/strength.hpp"

namespace texas {

// 河牌轴档数（robopoker 同款：101 档胜率分位）。
constexpr int kRiverAxisBins = 101;

// 把一张手牌投影到河牌轴：hole2 + board(boardCount) + river1 的 strength 分位 → [0,100]。
// boardCount=5 时是完整河牌（7 张），boardCount=4 时是「再加一张河牌」的 6 张。
inline int riverAxisBin(const StrengthModel& sm, const Card* hole, const Card* board, int boardCount) {
    const double p = sm.postflopPercentile(hole, board, boardCount);
    int b = static_cast<int>(p * kRiverAxisBins);
    if (b < 0) b = 0;
    if (b >= kRiverAxisBins) b = kRiverAxisBins - 1;
    return b;
}

// 转牌手的「河牌势能直方图」。
// hole2 + board4 = 6 张已知牌 → 46 张未见牌逐张当河牌。
// 返回 101 维计数直方图（总和 = 46）。
std::array<int, kRiverAxisBins> turnPotentialHist(const StrengthModel& sm, const Card* hole,
                                                   const Card* board4);

// 两个直方图之间的 1D Wasserstein-1 距离（等价于有序轴上的 EMD）。
// 归一化到「每张未见牌的平均档位差」，量纲是「河牌轴档」。
double wasserstein1(const std::array<int, kRiverAxisBins>& a,
                     const std::array<int, kRiverAxisBins>& b);

// 直方图的一阶矩（均值档位）与二阶矩（标准差档位）。
void histMoments(const std::array<int, kRiverAxisBins>& h, double* mean, double* stddev);

}  // namespace texas
