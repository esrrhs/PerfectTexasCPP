#include "texas/bp_abstract.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

namespace texas {

// ---------------------------------------------------------------------------
// 花色置换（24 个）
// ---------------------------------------------------------------------------
namespace {

const std::vector<std::array<uint8_t, 4>>& suitPerms() {
    static const std::vector<std::array<uint8_t, 4>> p = [] {
        std::vector<std::array<uint8_t, 4>> v;
        std::array<uint8_t, 4> a = {0, 1, 2, 3};
        do {
            v.push_back(a);
        } while (std::next_permutation(a.begin(), a.end()));
        return v;
    }();
    return p;
}

// n 张牌按 (rank, suit) 排序后打包成 6 bit/张（不带 isHole），用于「牌面集合」的规范形。
uint64_t packSortedSet(const Card* cards, int n, const std::array<uint8_t, 4>& perm) {
    uint8_t tmp[8][2];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        tmp[m][0] = static_cast<uint8_t>(cardRank(cards[i]));
        tmp[m][1] = perm[static_cast<size_t>(cardSuit(cards[i]))];
        ++m;
    }
    for (int i = 1; i < m; ++i) {
        const uint8_t r = tmp[i][0], s = tmp[i][1];
        int j = i - 1;
        while (j >= 0 && (tmp[j][0] > r || (tmp[j][0] == r && tmp[j][1] > s))) {
            tmp[j + 1][0] = tmp[j][0];
            tmp[j + 1][1] = tmp[j][1];
            --j;
        }
        tmp[j + 1][0] = r;
        tmp[j + 1][1] = s;
    }
    uint64_t k = 0;
    for (int i = 0; i < m; ++i) {
        k = (k << 6) | (static_cast<uint64_t>(tmp[i][0]) << 2) | static_cast<uint64_t>(tmp[i][1]);
    }
    return k;
}

// 7 bit/张：4 bit rank + 2 bit suit + 1 bit isHole。isHole 必须带上 ——
// 同样的 6 张牌，hole/board 的划分不同就是不同的博弈状态。
uint64_t packSortedLabeled(const Card* hole, const Card* board, int boardCount,
                            const std::array<uint8_t, 4>& perm) {
    uint8_t tmp[8][3];
    int m = 0;
    for (int i = 0; i < 2; ++i) {
        tmp[m][0] = static_cast<uint8_t>(cardRank(hole[i]));
        tmp[m][1] = perm[static_cast<size_t>(cardSuit(hole[i]))];
        tmp[m][2] = 1;
        ++m;
    }
    for (int i = 0; i < boardCount; ++i) {
        tmp[m][0] = static_cast<uint8_t>(cardRank(board[i]));
        tmp[m][1] = perm[static_cast<size_t>(cardSuit(board[i]))];
        tmp[m][2] = 0;
        ++m;
    }
    for (int i = 1; i < m; ++i) {
        const uint8_t r = tmp[i][0], s = tmp[i][1], f = tmp[i][2];
        int j = i - 1;
        while (j >= 0 && (tmp[j][0] > r || (tmp[j][0] == r && tmp[j][1] > s))) {
            tmp[j + 1][0] = tmp[j][0];
            tmp[j + 1][1] = tmp[j][1];
            tmp[j + 1][2] = tmp[j][2];
            --j;
        }
        tmp[j + 1][0] = r;
        tmp[j + 1][1] = s;
        tmp[j + 1][2] = f;
    }
    uint64_t k = 0;
    for (int i = 0; i < m; ++i) {
        k = (k << 7) | (static_cast<uint64_t>(tmp[i][0] & 0xF) << 3) |
            (static_cast<uint64_t>(tmp[i][1] & 0x3) << 1) | static_cast<uint64_t>(tmp[i][2] & 1);
    }
    return k;
}

}  // namespace

uint64_t canonicalJointKey(const Card* hole, const Card* board, int boardCount) {
    uint64_t best = UINT64_MAX;
    for (const auto& perm : suitPerms()) {
        const uint64_t k = packSortedLabeled(hole, board, boardCount, perm);
        if (k < best) best = k;
    }
    return best;
}

std::vector<std::array<Card, 4>> canonicalBoardForms() {
    std::vector<std::array<Card, 4>> forms;
    std::vector<uint64_t> keys;
    forms.reserve(270725);
    keys.reserve(270725);
    Card b[4];
    const auto& perms = suitPerms();
    for (int a = 0; a < 52; ++a)
        for (int c = a + 1; c < 52; ++c)
            for (int d = c + 1; d < 52; ++d)
                for (int e = d + 1; e < 52; ++e) {
                    b[0] = a; b[1] = c; b[2] = d; b[3] = e;
                    uint64_t best = UINT64_MAX;
                    for (const auto& perm : perms) {
                        const uint64_t kk = packSortedSet(b, 4, perm);
                        if (kk < best) best = kk;
                    }
                    keys.push_back(best);
                    forms.push_back({b[0], b[1], b[2], b[3]});
                }
    // 按 key 排序去重，保留第一个代表
    std::vector<int> order(forms.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::sort(order.begin(), order.end(),
              [&](int x, int y) { return keys[static_cast<size_t>(x)] < keys[static_cast<size_t>(y)]; });
    std::vector<std::array<Card, 4>> out;
    uint64_t prev = UINT64_MAX;
    for (int idx : order) {
        if (keys[static_cast<size_t>(idx)] == prev) continue;
        prev = keys[static_cast<size_t>(idx)];
        out.push_back(forms[static_cast<size_t>(idx)]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 势能直方图
// ---------------------------------------------------------------------------
SparseHist turnPotentialHist(const StrengthModel& sm, const Card* hole, const Card* board4) {
    SparseHist h;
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
        h.add(riverAxisBin(sm, hole, five, 5));
    }
    return h;
}

double wasserstein1(const SparseHist& a, const SparseHist& b) {
    if (a.total == 0 || b.total == 0) return 0.0;
    const double invA = 1.0 / static_cast<double>(a.total);
    const double invB = 1.0 / static_cast<double>(b.total);
    double ca = 0.0, cb = 0.0, acc = 0.0;
    size_t ia = 0, ib = 0;
    // 合并遍历两个稀疏轴：只在有落点的档位上累积分布差
    while (ia < a.bin.size() || ib < b.bin.size()) {
        const int ba = (ia < a.bin.size()) ? a.bin[ia] : kRiverAxisBins;
        const int bb = (ib < b.bin.size()) ? b.bin[ib] : kRiverAxisBins;
        if (ba == bb) {
            ca += a.cnt[ia] * invA;
            cb += b.cnt[ib] * invB;
            ++ia;
            ++ib;
        } else if (ba < bb) {
            ca += a.cnt[ia] * invA;
            ++ia;
        } else {
            cb += b.cnt[ib] * invB;
            ++ib;
        }
        acc += std::fabs(ca - cb);
    }
    return acc;
}

void histMoments(const SparseHist& h, double* mean, double* stddev) {    if (h.total == 0) {
        *mean = 0.0;
        *stddev = 0.0;
        return;
    }
    double s1 = 0.0, s2 = 0.0;
    for (size_t i = 0; i < h.bin.size(); ++i) {
        const double b = static_cast<double>(h.bin[i]);
        const double c = static_cast<double>(h.cnt[i]);
        s1 += b * c;
        s2 += b * b * c;
    }
    const double m = s1 / static_cast<double>(h.total);
    const double v = s2 / static_cast<double>(h.total) - m * m;
    *mean = m;
    *stddev = v > 0.0 ? std::sqrt(v) : 0.0;
}

// ---------------------------------------------------------------------------
// W1 空间 k-means
// ---------------------------------------------------------------------------
double wasserstein1ToDense(const SparseHist& a, const std::array<int, kRiverAxisBins>& b) {
    if (a.total == 0) return 0.0;
    long long tb = 0;
    for (int i = 0; i < kRiverAxisBins; ++i) tb += b[static_cast<size_t>(i)];
    if (tb == 0) return 0.0;
    const double invA = 1.0 / static_cast<double>(a.total);
    const double invB = 1.0 / static_cast<double>(tb);
    double ca = 0.0, cb = 0.0, acc = 0.0;
    size_t ia = 0;
    for (int i = 0; i < kRiverAxisBins; ++i) {
        if (ia < a.bin.size() && a.bin[ia] == i) {
            ca += a.cnt[ia] * invA;
            ++ia;
        }
        cb += b[static_cast<size_t>(i)] * invB;
        acc += std::fabs(ca - cb);
    }
    return acc;
}

std::vector<int> assignToCentroids(const std::vector<SparseHist>& points,
                                    const std::vector<std::array<int, kRiverAxisBins>>& centroids) {
    CentroidSet cs;
    cs.build(centroids);
    std::vector<int> assign(points.size(), 0);
    for (size_t i = 0; i < points.size(); ++i) {
        assign[i] = cs.nearest(points[i]);
    }
    return assign;
}

std::vector<double> centroidMeans(const std::vector<std::array<int, kRiverAxisBins>>& centroids) {
    std::vector<double> means(centroids.size(), 0.0);
    for (size_t c = 0; c < centroids.size(); ++c) {
        double s1 = 0.0;
        long long tot = 0;
        for (int b = 0; b < kRiverAxisBins; ++b) {
            const double v = static_cast<double>(centroids[c][static_cast<size_t>(b)]);
            s1 += v * b;
            tot += static_cast<long long>(centroids[c][static_cast<size_t>(b)]);
        }
        means[c] = (tot > 0) ? s1 / static_cast<double>(tot) : 0.0;
    }
    return means;
}

void CentroidSet::build(std::vector<std::array<int, kRiverAxisBins>> cent) {
    cent_ = std::move(cent);
    means_ = centroidMeans(cent_);
    order_.resize(cent_.size());
    for (size_t i = 0; i < order_.size(); ++i) order_[i] = static_cast<int>(i);
    std::sort(order_.begin(), order_.end(),
              [&](int a, int b) { return means_[static_cast<size_t>(a)] < means_[static_cast<size_t>(b)]; });
    sortedMeans_.resize(order_.size());
    for (size_t i = 0; i < order_.size(); ++i) {
        sortedMeans_[i] = means_[static_cast<size_t>(order_[i])];
    }
}

int CentroidSet::nearest(const SparseHist& h) const {
    if (cent_.empty()) return -1;
    double meanH = 0.0;
    if (h.total > 0) {
        double s1 = 0.0;
        for (size_t i = 0; i < h.bin.size(); ++i) {
            s1 += static_cast<double>(h.bin[i]) * h.cnt[i];
        }
        meanH = s1 / static_cast<double>(h.total);
    }
    // 均值最近的两个质心给一个初值上界
    size_t lo = 0, hi = order_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (sortedMeans_[mid] < meanH) lo = mid + 1;
        else hi = mid;
    }
    double best = 1e18;
    int bi = -1;
    const auto tryOne = [&](int c) {
        const double d = wasserstein1ToDense(h, cent_[static_cast<size_t>(c)]);
        if (d < best) {
            best = d;
            bi = c;
        }
    };
    if (lo < order_.size()) tryOne(order_[lo]);
    if (lo > 0) tryOne(order_[lo - 1]);
    if (bi < 0) return 0;

    // 只有均值落在 [meanH − best, meanH + best] 的质心才可能更优
    const double loV = meanH - best;
    const double hiV = meanH + best;
    size_t a = 0, b = order_.size();
    while (a < b) {
        const size_t mid = (a + b) / 2;
        if (sortedMeans_[mid] < loV) a = mid + 1;
        else b = mid;
    }
    for (size_t i = a; i < order_.size() && sortedMeans_[i] <= hiV; ++i) {
        const int c = order_[i];
        if (c == bi) continue;
        tryOne(c);
    }
    return bi;
}

// 一维 W1 的 Fréchet 中心：PAVA（池化邻域 violators）。
// 把每个档位看成「位置 = 档号、权重 = 计数」的观测，Fréchet 中心是分块常数、
// 每块取带权中位数，且块中位数序列单调递增。
std::array<int, kRiverAxisBins> frechetCenter(const std::vector<SparseHist>& members) {
    std::array<int, kRiverAxisBins> out{};
    out.fill(0);
    if (members.empty()) return out;

    const int total = members[0].total;
    if (total <= 0) return out;

    // F_c(x) = median_i F_i(x)：对各 CDF 做 L1 回归的无约束解是逐点中位数；
    // 各 F_i 单调 ⇒ 逐点中位数也单调 ⇒ 已满足 CFR 的单调性约束。
    std::vector<double> col(members.size());
    double prev = 0.0;
    for (int b = 0; b < kRiverAxisBins; ++b) {
        for (size_t i = 0; i < members.size(); ++i) {
            const SparseHist& h = members[i];
            int cum = 0;
            for (size_t j = 0; j < h.bin.size(); ++j) {
                if (h.bin[j] <= b) cum += h.cnt[j];
            }
            col[i] = static_cast<double>(cum) / static_cast<double>(std::max(h.total, 1));
        }
        const size_t mid = members.size() / 2;
        std::nth_element(col.begin(), col.begin() + static_cast<long>(mid), col.end());
        double m;
        if (members.size() % 2 == 1) {
            m = col[mid];
        } else {
            const double lo = *std::max_element(col.begin(), col.begin() + static_cast<long>(mid));
            m = 0.5 * (col[mid] + lo);
        }
        const double cdf = std::min(1.0, std::max(prev, m));
        out[static_cast<size_t>(b)] = static_cast<int>((cdf - prev) * total + 0.5);
        prev = cdf;
    }
    return out;
}

void w1KMeans(const std::vector<SparseHist>& points, int k, int iters, uint64_t seed,
              std::vector<std::array<int, kRiverAxisBins>>& centroids) {
    if (points.empty() || k <= 0) {
        centroids.clear();
        return;
    }
    std::mt19937_64 rng(seed);
    centroids.assign(static_cast<size_t>(k), std::array<int, kRiverAxisBins>{});

    // k-means++ 初始化：W1 距离下的最远点采样。
    // 增量维护「到已选质心的最小距离」，否则是 O(k²n) 次 W1 计算，40k 点 × 256 簇会跑很久。
    std::vector<int> pick;
    std::vector<double> minDist(points.size(), 1e18);
    const int first = static_cast<int>(rng() % points.size());
    pick.push_back(first);
    for (size_t i = 0; i < points.size(); ++i) {
        minDist[i] = wasserstein1(points[i], points[static_cast<size_t>(first)]);
    }
    while (static_cast<int>(pick.size()) < k) {
        int bestI = 0;
        double best = -1.0;
        for (size_t i = 0; i < points.size(); ++i) {
            if (minDist[i] > best) {
                best = minDist[i];
                bestI = static_cast<int>(i);
            }
        }
        pick.push_back(bestI);
        for (size_t i = 0; i < points.size(); ++i) {
            const double d = wasserstein1(points[i], points[static_cast<size_t>(bestI)]);
            if (d < minDist[i]) minDist[i] = d;
        }
    }
    for (int c = 0; c < k; ++c) {
        const SparseHist& h = points[static_cast<size_t>(pick[static_cast<size_t>(c)])];
        for (size_t i = 0; i < h.bin.size(); ++i) {
            centroids[static_cast<size_t>(c)][static_cast<size_t>(h.bin[i])] = h.cnt[i];
        }
    }

    CentroidSet cs;
    for (int it = 0; it < iters; ++it) {
        cs.build(centroids);
        std::vector<int> assign(points.size(), 0);
        for (size_t i = 0; i < points.size(); ++i) assign[i] = cs.nearest(points[i]);
        // 收集每簇成员，用 Fréchet 中心更新（W1 下的正确质心，不是算术平均）
        std::vector<std::vector<const SparseHist*>> members(static_cast<size_t>(k));
        for (size_t i = 0; i < points.size(); ++i) {
            members[static_cast<size_t>(assign[i])].push_back(&points[i]);
        }
        for (int c = 0; c < k; ++c) {
            if (members[static_cast<size_t>(c)].empty()) continue;
            std::vector<SparseHist> copy;
            copy.reserve(members[static_cast<size_t>(c)].size());
            for (const SparseHist* h : members[static_cast<size_t>(c)]) copy.push_back(*h);
            centroids[static_cast<size_t>(c)] = frechetCenter(copy);
        }
    }
}

int strengthGroupOf(const StrengthModel& sm, const Card* hole, const Card* board,
                     int boardCount, int groups) {
    return strengthGroupOf(sm, hole, board, boardCount, groups, nullptr);
}

int strengthGroupOf(const StrengthModel& sm, const Card* hole, const Card* board,
                     int boardCount, int groups, const std::vector<double>* bounds) {
    if (groups <= 1) return 0;
    const double pct = sm.postflopPercentile(hole, board, boardCount);
    if (bounds && !bounds->empty()) {
        const auto it = std::upper_bound(bounds->begin(), bounds->end(), pct);
        int g = static_cast<int>(it - bounds->begin());
        if (g < 0) g = 0;
        if (g >= groups) g = groups - 1;
        return g;
    }
    int g = static_cast<int>(pct * groups);
    if (g < 0) g = 0;
    if (g >= groups) g = groups - 1;
    return g;
}

// ---------------------------------------------------------------------------
// 桶表持久化
// ---------------------------------------------------------------------------
namespace {
constexpr char kMagic[8] = {'B', 'P', 'A', 'B', 'S', '1', '\0', '\0'};
}

bool PotAwareTable::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(kMagic, 8);
    const uint32_t ver = 2;
    const uint32_t bins = static_cast<uint32_t>(kRiverAxisBins);
    const uint32_t nCl = static_cast<uint32_t>(centroids_.size());
    const uint32_t nK = static_cast<uint32_t>(keys_.size());
    f.write(reinterpret_cast<const char*>(&ver), 4);
    f.write(reinterpret_cast<const char*>(&bins), 4);
    f.write(reinterpret_cast<const char*>(&nCl), 4);
    f.write(reinterpret_cast<const char*>(&nK), 4);
    const uint32_t scheme = static_cast<uint32_t>(scheme_);
    const uint32_t nGroups = static_cast<uint32_t>(groupCentroids_.size());
    const uint32_t sGroups = static_cast<uint32_t>(strengthGroups_);
    f.write(reinterpret_cast<const char*>(&scheme), 4);
    f.write(reinterpret_cast<const char*>(&nGroups), 4);
    f.write(reinterpret_cast<const char*>(&sGroups), 4);
    const uint32_t nBounds = static_cast<uint32_t>(strengthBounds_.size());
    f.write(reinterpret_cast<const char*>(&nBounds), 4);
    for (const auto& c : centroids_) {
        f.write(reinterpret_cast<const char*>(c.data()),
                static_cast<std::streamsize>(c.size() * sizeof(int)));
    }
    f.write(reinterpret_cast<const char*>(keys_.data()),
            static_cast<std::streamsize>(keys_.size() * sizeof(uint64_t)));
    f.write(reinterpret_cast<const char*>(buckets_.data()),
            static_cast<std::streamsize>(buckets_.size() * sizeof(uint16_t)));
    f.write(reinterpret_cast<const char*>(centroidMean_.data()),
            static_cast<std::streamsize>(centroidMean_.size() * sizeof(double)));
    f.write(reinterpret_cast<const char*>(centroidCount_.data()),
            static_cast<std::streamsize>(centroidCount_.size() * sizeof(int)));
    for (const auto& c : groupCentroids_) {
        f.write(reinterpret_cast<const char*>(c.data()),
                static_cast<std::streamsize>(c.size() * sizeof(int)));
    }
    if (nBounds) {
        f.write(reinterpret_cast<const char*>(strengthBounds_.data()),
                static_cast<std::streamsize>(nBounds * sizeof(double)));
    }
    return static_cast<bool>(f);
}

bool PotAwareTable::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, kMagic, 8) != 0) return false;
    uint32_t ver = 0, bins = 0, nCl = 0, nK = 0;
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&bins), 4);
    f.read(reinterpret_cast<char*>(&nCl), 4);
    f.read(reinterpret_cast<char*>(&nK), 4);
    uint32_t scheme = 0, nGroups = 0, sGroups = 1, nBounds = 0;
    f.read(reinterpret_cast<char*>(&scheme), 4);
    f.read(reinterpret_cast<char*>(&nGroups), 4);
    f.read(reinterpret_cast<char*>(&sGroups), 4);
    f.read(reinterpret_cast<char*>(&nBounds), 4);
    if (ver != 2 || bins != static_cast<uint32_t>(kRiverAxisBins)) return false;
    scheme_ = static_cast<int>(scheme);
    strengthGroups_ = static_cast<int>(sGroups);
    centroids_.assign(nCl, std::array<int, kRiverAxisBins>{});
    for (uint32_t i = 0; i < nCl; ++i) {
        f.read(reinterpret_cast<char*>(centroids_[i].data()),
               static_cast<std::streamsize>(kRiverAxisBins * sizeof(int)));
    }
    keys_.resize(nK);
    buckets_.resize(nK);
    centroidMean_.resize(nCl);
    centroidCount_.resize(nCl);
    f.read(reinterpret_cast<char*>(keys_.data()),
           static_cast<std::streamsize>(nK * sizeof(uint64_t)));
    f.read(reinterpret_cast<char*>(buckets_.data()),
           static_cast<std::streamsize>(nK * sizeof(uint16_t)));
    f.read(reinterpret_cast<char*>(centroidMean_.data()),
           static_cast<std::streamsize>(nCl * sizeof(double)));
    f.read(reinterpret_cast<char*>(centroidCount_.data()),
           static_cast<std::streamsize>(nCl * sizeof(int)));
    groupCentroids_.assign(nGroups, std::array<int, kRiverAxisBins>{});
    for (uint32_t i = 0; i < nGroups; ++i) {
        f.read(reinterpret_cast<char*>(groupCentroids_[i].data()),
               static_cast<std::streamsize>(kRiverAxisBins * sizeof(int)));
    }
    strengthBounds_.resize(nBounds);
    if (nBounds) {
        f.read(reinterpret_cast<char*>(strengthBounds_.data()),
               static_cast<std::streamsize>(nBounds * sizeof(double)));
    }
    return static_cast<bool>(f);
}

int PotAwareTable::strengthGroup(const Card* hole, const Card* board, int boardCount) const {
    if (strengthGroups_ <= 1) return 0;
    // 强度组由 strength 分位直接算出（确定性函数，不依赖任何样本）
    const double pct = StrengthModel::instance().postflopPercentile(hole, board, boardCount);
    if (!strengthBounds_.empty()) {
        const auto it = std::upper_bound(strengthBounds_.begin(), strengthBounds_.end(), pct);
        int g = static_cast<int>(it - strengthBounds_.begin());
        if (g < 0) g = 0;
        if (g >= strengthGroups_) g = strengthGroups_ - 1;
        return g;
    }
    int g = static_cast<int>(pct * strengthGroups_);
    if (g < 0) g = 0;
    if (g >= strengthGroups_) g = strengthGroups_ - 1;
    return g;
}

int PotAwareTable::lookup(const Card* hole, const Card* board, int boardCount) const {
    if (keys_.empty()) return -1;
    const uint64_t k = canonicalJointKey(hole, board, boardCount);
    const auto it = std::lower_bound(keys_.begin(), keys_.end(), k);
    if (it == keys_.end() || *it != k) return -1;
    const size_t idx = static_cast<size_t>(it - keys_.begin());
    const int sub = static_cast<int>(buckets_[idx]);
    if (scheme_ != 1) return sub;
    // layered：桶号 = 强度组 × 子桶数 + 组内势能簇
    const int g = strengthGroup(hole, board, boardCount);
    const int b2 = (strengthGroups_ > 0)
                       ? static_cast<int>(groupCentroids_.size()) / strengthGroups_
                       : 1;
    return g * b2 + sub;
}

}  // namespace texas
