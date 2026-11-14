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

// 花色等变的规范形（**不含任何花色标签**）。
//
// v1 的写法「取 24 种花色置换下 sorted(π·H) 的字典序最小者」是**错的**：
// 「按 (rank, suit) 排序」本身就依赖花色标签 —— 同 rank 的牌之间的先后会随置换改变，
// 所以那个 min 不是花色轨道的不变量：**两个 key 相同的手牌可能并不花色等价**
// （实测：同 key 的代表手牌与成员手牌 strength 完全相同、组也相同，
//   但势能直方图 W1 = 2.52 ≠ 0 ⇒ 类里混进了不等价的手牌）。
//
// 正确的做法：把「同花色的牌」当作一组（这个划分本身是花色等变的），
//   组内按 (rank, isHole) 排序，组间按成员序列字典序排序 ——
//   全程不出现花色标签 ⇒ 规范形在花色置换下严格不变，且真正刻画轨道。
//
// 打包：6 张牌各 5 bit（rank 4 + isHole 1）= 30 bit，
//       外加 6 bit 的「组起始掩码」+ 1 bit 的张数标记 ⇒ 37 bit。
uint64_t canonicalForm(const int* ranks, const int* suits, const int* flags, int n) {
    // 收集用到的花色（≤4），顺序无关紧要（后面会重排）
    int used[4];
    int nUsed = 0;
    for (int i = 0; i < n; ++i) {
        bool found = false;
        for (int u = 0; u < nUsed; ++u) {
            if (used[u] == suits[i]) { found = true; break; }
        }
        if (!found && nUsed < 4) used[nUsed++] = suits[i];
    }
    // 按花色分组（固定容量，避免动态分配）
    int grp[4][8];
    int grpSize[4] = {0, 0, 0, 0};
    for (int i = 0; i < n; ++i) {
        for (int u = 0; u < nUsed; ++u) {
            if (used[u] == suits[i]) {
                grp[u][grpSize[u]++] = i;
                break;
            }
        }
    }
    // 组内按 (rank, flag) 排序
    for (int u = 0; u < nUsed; ++u) {
        for (int a = 1; a < grpSize[u]; ++a) {
            const int idx = grp[u][a];
            const int r = ranks[idx], f = flags[idx];
            int b = a - 1;
            while (b >= 0) {
                const int o = grp[u][b];
                if (ranks[o] < r || (ranks[o] == r && flags[o] <= f)) break;
                grp[u][b + 1] = o;
                --b;
            }
            grp[u][b + 1] = idx;
        }
    }
    // 组间按成员序列字典序排序（≤4 组，用插入排序 + 干净的比较函数）
    auto groupLess = [&](int ga, int gb) {
        const int m = std::min(grpSize[ga], grpSize[gb]);
        for (int c = 0; c < m; ++c) {
            const int ia = grp[ga][c], ib = grp[gb][c];
            if (ranks[ia] != ranks[ib]) return ranks[ia] < ranks[ib];
            if (flags[ia] != flags[ib]) return flags[ia] < flags[ib];
        }
        return grpSize[ga] < grpSize[gb];
    };
    int order[4] = {0, 1, 2, 3};
    for (int a = 1; a < nUsed; ++a) {
        const int g = order[a];
        int b = a - 1;
        while (b >= 0 && groupLess(g, order[b])) {
            order[b + 1] = order[b];
            --b;
        }
        order[b + 1] = g;
    }
    // 打包：成员序列 + 组起始掩码
    uint64_t key = 0;
    uint64_t mask = 0;
    int pos = 0;
    for (int gi = 0; gi < nUsed; ++gi) {
        const int g = order[gi];
        mask |= (1ULL << pos);
        for (int k = 0; k < grpSize[g]; ++k) {
            const int idx = grp[g][k];
            key = (key << 5) |
                  ((static_cast<uint64_t>(ranks[idx]) & 0xFULL) << 1) |
                  (static_cast<uint64_t>(flags[idx]) & 1ULL);
            ++pos;
        }
    }
    key = (key << (n + 1)) | mask | (1ULL << n);
    return key;
}

}  // namespace

uint64_t canonicalSetKey(const Card* cards, int n) {
    int ranks[8], suits[8], flags[8];
    for (int i = 0; i < n; ++i) {
        ranks[i] = cardRank(cards[i]);
        suits[i] = cardSuit(cards[i]);
        flags[i] = 0;
    }
    return canonicalForm(ranks, suits, flags, n);
}

uint64_t canonicalJointKey(const Card* hole, const Card* board, int boardCount) {
    int ranks[8], suits[8], flags[8];
    const int n = 2 + boardCount;
    for (int i = 0; i < 2; ++i) {
        ranks[i] = cardRank(hole[i]);
        suits[i] = cardSuit(hole[i]);
        flags[i] = 1;
    }
    for (int i = 0; i < boardCount; ++i) {
        ranks[2 + i] = cardRank(board[i]);
        suits[2 + i] = cardSuit(board[i]);
        flags[2 + i] = 0;
    }
    return canonicalForm(ranks, suits, flags, n);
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
                    int ranks[4] = {cardRank(b[0]), cardRank(b[1]), cardRank(b[2]), cardRank(b[3])};
                    int suits[4] = {cardSuit(b[0]), cardSuit(b[1]), cardSuit(b[2]), cardSuit(b[3])};
                    int flags[4] = {0, 0, 0, 0};
                    keys.push_back(canonicalForm(ranks, suits, flags, 4));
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

    // ⚠️ v1 的写法有**栈缓冲区溢出**：`Card five[5]` 只有 5 个元素，
    // 而 `for (i < 4) five[2 + i] = board4[i];` 写到 five[5]。
    // 更糟的是语义也错：five[0..1] 被写成 hole，于是
    // `postflopPercentile(hole, five, 5)` 实际算的是
    // 「洞牌出现两次、board4[2..3] 缺失」的 7 张怪牌；
    // 再叠加越界写坏相邻栈内存 ⇒ 直方图**连花色不变性都不成立**。
    // ⇒ 修正：five = board4(4) + 河牌(1)，洞牌单独传。
    Card five[5];
    for (int i = 0; i < 4; ++i) five[i] = board4[i];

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

int PotAwareTable::bucketOf(const Card* hole, const Card* board, int boardCount) const {
    if (centroids_.empty() && groupCentroids_.empty()) return -1;
    const StrengthModel& sm = StrengthModel::instance();
    const int B1 = std::max(1, strengthGroups_);
    const int B2 = (B1 > 0 && !groupCentroids_.empty())
                       ? static_cast<int>(groupCentroids_.size()) / B1
                       : static_cast<int>(centroids_.size());

    const int g = strengthGroupOf(sm, hole, board, boardCount, B1,
                                  strengthBounds_.empty() ? nullptr : &strengthBounds_);
    const SparseHist h = turnPotentialHist(sm, hole, board);

    if (scheme_ == 1 && !groupCentroids_.empty()) {
        // 组内最近质心
        const size_t base = static_cast<size_t>(g) * B2;
        double best = 1e18;
        int bi = 0;
        for (int j = 0; j < B2; ++j) {
            const size_t idx = base + static_cast<size_t>(j);
            if (idx >= groupCentroids_.size()) break;
            const double d = wasserstein1ToDense(h, groupCentroids_[idx]);
            if (d < best) {
                best = d;
                bi = j;
            }
        }
        return g * B2 + bi;
    }
    // 纯势能方案：全局最近质心
    double best = 1e18;
    int bi = 0;
    for (size_t c = 0; c < centroids_.size(); ++c) {
        const double d = wasserstein1ToDense(h, centroids_[c]);
        if (d < best) {
            best = d;
            bi = static_cast<int>(c);
        }
    }
    return bi;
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
