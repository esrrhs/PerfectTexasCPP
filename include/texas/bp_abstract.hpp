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
// 本文件（v1）：
//   1. **河牌轴**：把 7 张牌的最优五张 strength 分位切成 101 档（有序轴）。
//   2. **转牌势能直方图**：对一副转牌手，把 46 张未见牌逐张当河牌，算它在河牌轴上的
//      档位，统计成 101 维直方图 —— 这就是「下一街抽象桶上的分布」。
//   3. **1D 有序轴上的 Wasserstein-1**（= EMD 的 1D 特例，O(d) 而非 O(d²·iters)）。
//   4. **同构类规范化** + **势能桶表**（运行时 O(log n) 查表）。
//
// 河牌轴是有序的（胜率分位），所以转牌→河牌这一层的 EMD 可以用 W1 精确算；
// 翻牌→转牌那一层转牌桶本身无序，但可以用「转牌桶按其质心河牌势能排序」把它变成
// 有序轴，于是整条链都能用 W1（见 docs/R64_POTENTIAL_AWARE_CFR.md §2.3 的设计决策）。
//
// ── 花色不变性（本文件所有同构压缩的前提） ──────────────────────────────
// `postflopPercentile` = bestHandScore(7 张) 在全局秩表里的分位，而 bestHandScore
// 只看牌型与点数、不看花色 ⇒ **河牌轴精确花色不变**。因此「花色置换下的等价类」
// 可以直接用 key 表示，不需要逐类重算势能。
// （注意：`postflopStrength` 里的听牌修正是花色敏感的，不能用于同构压缩。
//  本文件全程只用 `postflopPercentile`。）
//
#include <array>
#include <cstdint>
#include <string>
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

// ---------------------------------------------------------------------------
// 稀疏势能直方图：46 张未见牌逐张当河牌，统计在 101 档河牌轴上的落点。
// 稀疏是因为 46 个样本最多只占 46 个非零档，稠密 101 维会浪费 3 倍带宽。
// ---------------------------------------------------------------------------
struct SparseHist {
    std::vector<int> bin;  // 升序、互异
    std::vector<int> cnt;  // 与 bin 一一对应
    int total = 0;

    void add(int b) {
        int i = 0;
        while (i < static_cast<int>(bin.size()) && bin[static_cast<size_t>(i)] < b) ++i;
        if (i < static_cast<int>(bin.size()) && bin[static_cast<size_t>(i)] == b) {
            ++cnt[static_cast<size_t>(i)];
        } else {
            bin.insert(bin.begin() + i, b);
            cnt.insert(cnt.begin() + i, 1);
        }
        ++total;
    }
};

// 转牌手的「河牌势能直方图」。hole2 + board4 = 6 张已知牌 → 46 张未见牌。
SparseHist turnPotentialHist(const StrengthModel& sm, const Card* hole, const Card* board4);

// 两个直方图之间的 1D Wasserstein-1 距离（等价于有序轴上的 EMD）。
double wasserstein1(const SparseHist& a, const SparseHist& b);

// 直方图的一阶矩（均值档位）与二阶矩（标准差档位）。
void histMoments(const SparseHist& h, double* mean, double* stddev);

// 稀疏直方图 vs 稠密质心的 Wasserstein-1。
double wasserstein1ToDense(const SparseHist& a, const std::array<int, kRiverAxisBins>& b);

// 质心的河牌势能均值（由稠密直方图算出）。
std::vector<double> centroidMeans(const std::vector<std::array<int, kRiverAxisBins>>& centroids);

// 质心集合：内部维护按「河牌势能均值」排序的索引，供带剪枝的最近邻查询使用。
//
// 最近质心查询用**均值剪枝**：W1 距离满足 **W1(a,b) ≥ |mean(a) − mean(b)|**
// （一维 Wasserstein 支配一阶矩之差），因此「均值离查询点超过当前最优距离」的质心
// 不可能更优 → 可以安全剪掉。没有这个剪枝，1,850 万类 × 256 簇的全量指派
// 会跑到天荒地老（O(n·k·d) → O(n·d·小窗口)）。
class CentroidSet {
public:
    void build(std::vector<std::array<int, kRiverAxisBins>> cent);
    int nearest(const SparseHist& h) const;
    const std::vector<std::array<int, kRiverAxisBins>>& centroids() const { return cent_; }
    const std::vector<double>& means() const { return means_; }
    int size() const { return static_cast<int>(cent_.size()); }

private:
    std::vector<std::array<int, kRiverAxisBins>> cent_;
    std::vector<double> means_;      // 与 cent_ 同序
    std::vector<int> order_;         // 按 means_ 升序的 cent_ 下标
    std::vector<double> sortedMeans_; // order_ 对应的均值（升序）
};

// 在 W1 空间对一组稀疏直方图做 k-means：k-means++ 初始化 + Lloyd。
// 质心取成员直方图的逐元素均值（v1 近似：不是真 Fréchet 中心）。
// 结果写进 centroids（稠密，k × kRiverAxisBins）。
void w1KMeans(const std::vector<SparseHist>& points, int k, int iters, uint64_t seed,
              std::vector<std::array<int, kRiverAxisBins>>& centroids);

// 一维 W1 下的 Fréchet 中心。
//
// Lloyd 迭代的正确质心更新。v1 用「成员直方图逐元素均值」是**错的**：
// 那是 W2 的重心；W1 下的 Fréchet 中心满足 F_c(x) = median_i F_i(x)
// （逐点取 CDF 中位数；各 F_i 单调 ⇒ 中位数也单调，无需额外单调化）。
std::array<int, kRiverAxisBins> frechetCenter(const std::vector<SparseHist>& members);

// 把点指派到最近质心，返回每个簇的成员数。
std::vector<int> assignToCentroids(const std::vector<SparseHist>& points,
                                    const std::vector<std::array<int, kRiverAxisBins>>& centroids);

// ---------------------------------------------------------------------------
// 同构类 key：把 (hole2 + boardN) 在**花色置换**下规范化。
//
// 做法：枚举 24 种花色置换 π，每种置换后按 (rank, suit) 排序（牌不会重复，
//   (rank,suit) 唯一，故 isHole 标记跟着牌走即可，比较时带在元组里），
//   取字典序最小的那一种作为规范形。
// 打包：每张 7 bit（4 bit rank + 2 bit suit + 1 bit isHole），6 张 = 42 bit。
// ---------------------------------------------------------------------------
uint64_t canonicalJointKey(const Card* hole, const Card* board, int boardCount);

// 不带 hole 标记的**牌面集合**规范形（枚举 n 张板面的花色不等价代表时用）。
uint64_t canonicalSetKey(const Card* cards, int n);

// 全部花色不等价的 4 张板面代表（用于两阶段枚举，避免枚举 3.05 亿具体手牌）。
std::vector<std::array<Card, 4>> canonicalBoardForms();

// 强度组：由 strength 分位直接算出（floor(pct × groups)）。
// 是手牌的**确定性函数**，不依赖任何样本统计，因此运行时和离线建表能算出同一个组。
int strengthGroupOf(const StrengthModel& sm, const Card* hole, const Card* board,
                     int boardCount, int groups);
// 带边界的版本（等质量分位边界；边界随表存盘，运行时复用，保证离线/在线一致）
int strengthGroupOf(const StrengthModel& sm, const Card* hole, const Card* board,
                     int boardCount, int groups, const std::vector<double>* bounds);

// ---------------------------------------------------------------------------
// 势能桶表：同构类 key → 桶号。
// 运行时查表 O(log n)（key 已排序，二分）。
// ---------------------------------------------------------------------------
class PotAwareTable {
public:
    bool load(const std::string& path);
    bool save(const std::string& path) const;

    // 查桶；不在表内返回 -1。
    // scheme = layered 时：桶号 = 强度组 g × 子桶数 + 组内势能簇（g 由手牌本身算出）。
    //
    // ⚠️ 已知问题（2026-11-14 22:xx）：这条「class → 桶」的映射**存在同构类不变性问题**
    // —— 同 key 的类代表手牌与类成员手牌的最优五张分数相同、强度组也相同，
    // 但势能直方图不同（实测 W1 0.87~2.52），说明规范化把**不等价的手牌并进了同一类**
    // （根因未完全定位）。受影响比例约 1/3。
    // ⇒ **权威路径是 `bucketOf()`（运行时现算）**，它与离线评估完全同口径。
    int lookup(const Card* hole, const Card* board, int boardCount) const;

    // 运行时现算桶号：直方图 + 组内最近质心。与离线评估完全同口径，无映射表依赖。
    // 代价：每决策 46 次河牌投影（约 10 μs）+ 一次最近邻查询。
    int bucketOf(const Card* hole, const Card* board, int boardCount) const;

    // 强度组（由 strength 分位直接算出，确定性函数）：floor(pct × B1)。
    int strengthGroup(const Card* hole, const Card* board, int boardCount) const;

    size_t size() const { return keys_.size(); }
    int clusters() const { return static_cast<int>(centroids_.size()); }
    int riverBins() const { return kRiverAxisBins; }
    int scheme() const { return scheme_; }
    int strengthGroups() const { return strengthGroups_; }

    // 每个簇的「河牌势能均值」与「簇内成员数」，用于检查单调性。
    const std::vector<double>& clusterRiverMean() const { return centroidMean_; }
    const std::vector<int>& clusterSize() const { return centroidCount_; }

    const std::vector<uint64_t>& keys() const { return keys_; }
    const std::vector<uint16_t>& buckets() const { return buckets_; }
    const std::vector<std::array<int, kRiverAxisBins>>& centroids() const { return centroids_; }

    // 构建用（仅在 build 过程中使用）
    std::vector<uint64_t>& keys() { return keys_; }
    std::vector<uint16_t>& buckets() { return buckets_; }
    std::vector<std::array<int, kRiverAxisBins>>& centroids() { return centroids_; }
    std::vector<double>& centroidMean() { return centroidMean_; }
    std::vector<int>& centroidCount() { return centroidCount_; }
    void setScheme(int s, int groups) {
        scheme_ = s;
        strengthGroups_ = groups;
    }
    // 强度组边界（等质量分位，来自训练样本）；运行时按 upper_bound 归组。
    // 用「等质量」而不是 floor(pct×B1)：postflopPercentile 是阶梯函数，
    // floor 分组得到的组宽不可控；等质量才保证每组覆盖同样的强度宽度。
    std::vector<double>& strengthBounds() { return strengthBounds_; }
    const std::vector<double>& strengthBounds() const { return strengthBounds_; }
    // layered 方案：每组一套质心（B1 × B2 × kRiverAxisBins）
    std::vector<std::array<int, kRiverAxisBins>>& groupCentroids() { return groupCentroids_; }

private:
    std::vector<uint64_t> keys_;                             // 升序
    std::vector<uint16_t> buckets_;                          // 与 keys_ 一一对应
    std::vector<std::array<int, kRiverAxisBins>> centroids_; // k-means 质心（纯势能方案）
    std::vector<double> centroidMean_;
    std::vector<int> centroidCount_;
    std::vector<std::array<int, kRiverAxisBins>> groupCentroids_; // layered：按强度组
    std::vector<double> strengthBounds_;                        // layered：强度组边界
    int scheme_ = 0;          // 0 = 纯势能，1 = 分层（强度 × 势能）
    int strengthGroups_ = 1;
};

}  // namespace texas
