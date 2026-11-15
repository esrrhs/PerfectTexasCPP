#include "texas/bp_flop.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdio>
#include <random>

namespace texas {

namespace {

// 转牌轴上的 W1（稠密质心 vs 稀疏直方图）。
double w1ToDense(const SparseHist& a, const std::vector<int>& dense) {
    if (a.total == 0) return 0.0;
    long long tot = 0;
    for (int v : dense) tot += v;
    if (tot == 0) return 0.0;
    const double invA = 1.0 / static_cast<double>(a.total);
    const double invB = 1.0 / static_cast<double>(tot);
    double ca = 0.0, cb = 0.0, acc = 0.0;
    size_t ia = 0;
    for (size_t b = 0; b < dense.size(); ++b) {
        if (ia < a.bin.size() && a.bin[ia] == static_cast<int>(b)) {
            ca += a.cnt[ia] * invA;
            ++ia;
        }
        cb += dense[b] * invB;
        acc += std::fabs(ca - cb);
    }
    return acc;
}

// 稠密轴上的 Fréchet 中心（逐点 CDF 中位数，1D W1 的正确质心）。
std::vector<int> frechetCenterDense(const std::vector<std::vector<int>>& members) {
    std::vector<int> out;
    if (members.empty()) return out;
    const size_t dim = members[0].size();
    out.assign(dim, 0);
    std::vector<double> col(members.size());
    std::vector<double> cdf(dim, 0.0);
    double prev = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        for (size_t i = 0; i < members.size(); ++i) {
            col[i] = static_cast<double>(members[i][d]);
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
        const double c = std::min(1.0, std::max(prev, m));
        cdf[d] = c;
        prev = c;
    }
    // 反解出计数：各档的增量 × 总权重（46 张未见牌的分布）
    long long tot = 0;
    for (size_t i = 0; i < members.size(); ++i) {
        long long s = 0;
        for (int v : members[i]) s += v;
        if (s > tot) tot = s;
    }
    for (size_t d = 0; d < dim; ++d) {
        const double delta = (d + 1 < dim ? cdf[d + 1] : 1.0) - cdf[d];
        out[d] = static_cast<int>(delta * static_cast<double>(tot) + 0.5);
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// 翻牌层表
// ---------------------------------------------------------------------------
namespace {
constexpr char kFlopMagic[8] = {'B', 'P', 'F', 'L', 'P', '1', '\0', '\0'};
// key 里的牌桶字段只有 8 bit ⇒ 桶号必须落在 [0, 255]
constexpr int kMaxCardBucket = 256;
}

bool FlopPotTable::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(kFlopMagic, 8);
    const uint32_t ver = 1;
    const uint32_t scheme = static_cast<uint32_t>(scheme_);
    const uint32_t groups = static_cast<uint32_t>(strengthGroups_);
    const uint32_t nCent = static_cast<uint32_t>(centroids_.size());
    const uint32_t dim = centroids_.empty() ? 0u : static_cast<uint32_t>(centroids_[0].size());
    const uint32_t nKeys = static_cast<uint32_t>(keys_.size());
    const uint32_t nBounds = static_cast<uint32_t>(strengthBounds_.size());
    f.write(reinterpret_cast<const char*>(&ver), 4);
    f.write(reinterpret_cast<const char*>(&scheme), 4);
    f.write(reinterpret_cast<const char*>(&groups), 4);
    f.write(reinterpret_cast<const char*>(&nCent), 4);
    f.write(reinterpret_cast<const char*>(&dim), 4);
    f.write(reinterpret_cast<const char*>(&nKeys), 4);
    f.write(reinterpret_cast<const char*>(&nBounds), 4);
    for (const auto& c : centroids_) {
        f.write(reinterpret_cast<const char*>(c.data()),
                static_cast<std::streamsize>(c.size() * sizeof(int)));
    }
    f.write(reinterpret_cast<const char*>(keys_.data()),
            static_cast<std::streamsize>(keys_.size() * sizeof(uint64_t)));
    f.write(reinterpret_cast<const char*>(buckets_.data()),
            static_cast<std::streamsize>(buckets_.size() * sizeof(uint16_t)));
    f.write(reinterpret_cast<const char*>(strengthBounds_.data()),
            static_cast<std::streamsize>(strengthBounds_.size() * sizeof(double)));
    return static_cast<bool>(f);
}

bool FlopPotTable::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (std::memcmp(magic, kFlopMagic, 8) != 0) return false;
    uint32_t ver = 0, scheme = 0, groups = 0, nCent = 0, dim = 0, nKeys = 0, nBounds = 0;
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&scheme), 4);
    f.read(reinterpret_cast<char*>(&groups), 4);
    f.read(reinterpret_cast<char*>(&nCent), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&nKeys), 4);
    f.read(reinterpret_cast<char*>(&nBounds), 4);
    if (ver != 1) return false;
    scheme_ = static_cast<int>(scheme);
    strengthGroups_ = static_cast<int>(groups);
    centroids_.assign(nCent, std::vector<int>(dim, 0));
    for (uint32_t i = 0; i < nCent; ++i) {
        f.read(reinterpret_cast<char*>(centroids_[i].data()),
               static_cast<std::streamsize>(dim * sizeof(int)));
    }
    keys_.resize(nKeys);
    buckets_.resize(nKeys);
    strengthBounds_.resize(nBounds);
    f.read(reinterpret_cast<char*>(keys_.data()),
           static_cast<std::streamsize>(nKeys * sizeof(uint64_t)));
    f.read(reinterpret_cast<char*>(buckets_.data()),
           static_cast<std::streamsize>(nKeys * sizeof(uint16_t)));
    if (nBounds) {
        f.read(reinterpret_cast<char*>(strengthBounds_.data()),
               static_cast<std::streamsize>(nBounds * sizeof(double)));
    }
    return static_cast<bool>(f);
}

int FlopPotTable::strengthGroup(const Card* hole, const Card* board, int boardCount) const {
    if (strengthGroups_ <= 1) return 0;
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

int FlopPotTable::lookup(const Card* hole, const Card* board, int boardCount) const {
    if (keys_.empty()) return -1;
    const uint64_t k = canonicalJointKey(hole, board, boardCount);
    const auto it = std::lower_bound(keys_.begin(), keys_.end(), k);
    if (it == keys_.end() || *it != k) return -1;
    const size_t idx = static_cast<size_t>(it - keys_.begin());
    // ⚠️ **存储约定（必须与 buildFlopPotTable 对齐）**：
    //    本表的 buckets_ 里存的是**全局桶号** = 强度组 × 组内子簇
    //    （见 build 的 `out->buckets().push_back(base + best)`，base = g * subClusters），
    //    所以这里**直接返回存储值**即可。
    //
    //    历史 bug（2026-11-15 03:41 定位）：此处曾在返回前**再乘一次强度组**
    //    （`g * b2 + sub`），于是运行时桶号 = g*32 + sub ≥ 256，被上层
    //    `if (b >= kMaxGroups) b = kMaxGroups - 1;` 截断到 255
    //    ⇒ 强度组 ≥8（强度分位 ≥0.5）的**全部**翻牌手塌进同一个桶 255，
    //    翻牌街 ε 从 4.346 涨到 14.826、总 ε 从 25.702 涨到 38.583。
    //    ⇒ 那一版 M3 臂测的不是「势能分层抽象」，是这个接线 bug。
    const int b = static_cast<int>(buckets_[idx]);
    if (b < 0 || b >= kMaxCardBucket) {
        // 防御性：桶号字段在 key 里只有 8 bit。越界必须**显式报警**，
        // 否则会像上面那个 bug 一样被上层静默截断、把一半的手牌合并成一个桶。
        std::fprintf(stderr, "[flop] !! 桶号越界 b=%d（key=%llu）\n", b,
                     static_cast<unsigned long long>(k));
        return b < 0 ? -1 : (kMaxCardBucket - 1);
    }
    return b;
}

// ---------------------------------------------------------------------------
// 构建
// ---------------------------------------------------------------------------
bool buildFlopPotTable(const PotAwareTable& turnTable, const std::vector<int>& turnAxisOrder,
                       int flopClusters, int strengthGroups, int trainSamples, int kmeansIters,
                       uint64_t seed, FlopPotTable* out, std::string* err) {
    if (turnTable.keys().empty()) {
        *err = "转牌表为空";
        return false;
    }
    const int nTurn = static_cast<int>(turnAxisOrder.size());
    if (nTurn <= 0) {
        *err = "转牌轴为空";
        return false;
    }
    const int subClusters = std::max(1, flopClusters / std::max(1, strengthGroups));

    fprintf(stderr, "[flop] 板面枚举…\n");
    // ---- 1) 翻牌板面代表（花色不等价的 3 张板面） ----
    std::vector<std::array<Card, 3>> boardForms;
    {
        std::vector<uint64_t> keys;
        Card b[3];
        for (int a = 0; a < 52; ++a)
            for (int c = a + 1; c < 52; ++c)
                for (int d = c + 1; d < 52; ++d) {
                    b[0] = a; b[1] = c; b[2] = d;
                    const uint64_t k = canonicalSetKey(b, 3);
                    if (std::find(keys.begin(), keys.end(), k) == keys.end()) {
                        keys.push_back(k);
                        boardForms.push_back({b[0], b[1], b[2]});
                    }
                }
    }

    fprintf(stderr, "[flop] 板面代表 %zu 个\n", boardForms.size());
    // ---- 2) 枚举翻牌同构类 ----
    struct Entry { uint64_t key; uint32_t board; uint16_t hole; };
    std::vector<Entry> entries;
    entries.reserve(boardForms.size() * 1200);
    for (size_t bi = 0; bi < boardForms.size(); ++bi) {
        const auto& b = boardForms[bi];
        for (int h0 = 0; h0 < 52; ++h0) {
            if (h0 == b[0] || h0 == b[1] || h0 == b[2]) continue;
            for (int h1 = h0 + 1; h1 < 52; ++h1) {
                if (h1 == b[0] || h1 == b[1] || h1 == b[2]) continue;
                const Card hole[2] = {static_cast<Card>(h0), static_cast<Card>(h1)};
                entries.push_back({canonicalJointKey(hole, b.data(), 3), static_cast<uint32_t>(bi),
                                   static_cast<uint16_t>(h0 * 52 + h1)});
            }
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });
    entries.erase(std::unique(entries.begin(), entries.end(),
                              [](const Entry& a, const Entry& b) { return a.key == b.key; }),
                  entries.end());

    fprintf(stderr, "[flop] 同构类 %zu 个\n", entries.size());
    // ---- 3) 每个类的转牌轴直方图（48 次快速查表） ----
    const std::vector<uint64_t>& tKeys = turnTable.keys();
    const std::vector<uint16_t>& tBuckets = turnTable.buckets();
    auto turnBucketOf = [&](const Card* hole, const Card* board4) -> int {
        // ★ 必须用 lookup()：它返回**全局桶号**（强度组 × 组内子簇）；
        //   buckets_ 里存的是组内子桶，直接读会丢掉强度组信息 ⇒ 轴位置全错。
        return turnTable.lookup(hole, board4, 4);
    };

    // 转牌桶 → 轴位置 的逆映射
    std::vector<int> axisPos(static_cast<size_t>(nTurn), -1);
    for (int q = 0; q < nTurn; ++q) {
        axisPos[static_cast<size_t>(turnAxisOrder[static_cast<size_t>(q)])] = q;
    }
    std::vector<SparseHist> hists;
    hists.reserve(entries.size());
    std::vector<int> groups;
    groups.reserve(entries.size());
    StrengthModel& sm = StrengthModel::instance();
    int miss = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& b = boardForms[entries[i].board];
        const int hi = entries[i].hole;
        const Card hole[2] = {static_cast<Card>(hi / 52), static_cast<Card>(hi % 52)};
        SparseHist h;
        Card board4[4] = {b[0], b[1], b[2], 0};
        for (int c = 0; c < 52; ++c) {
            if (c == b[0] || c == b[1] || c == b[2] || c == hole[0] || c == hole[1]) continue;
            board4[3] = static_cast<Card>(c);
            const int tb = turnBucketOf(hole, board4);
            if (tb < 0) { ++miss; continue; }
            // 转牌桶号 → 转牌轴上的位置（逆映射，O(1)）
            const int pos = axisPos[tb];
            if (pos < 0) { ++miss; continue; }
            h.add(pos);
        }
        hists.push_back(std::move(h));
        groups.push_back(strengthGroupOf(sm, hole, b.data(), 3, strengthGroups));
    }
    if (miss > 0) {
        *err = "转牌轴查表有 " + std::to_string(miss) + " 次未命中（转牌表与翻牌表口径不一致？）";
        return false;
    }

    fprintf(stderr, "[flop] 直方图完成（未命中 %d）\n", miss);
    // ---- 4) 组内 k-means（转牌轴上的 W1） ----
    auto toDense = [&](const SparseHist& h) {
        std::vector<int> d(nTurn, 0);
        for (size_t z = 0; z < h.bin.size(); ++z) {
            const int b = h.bin[z];
            if (b >= 0 && b < nTurn) d[static_cast<size_t>(b)] = h.cnt[z];
        }
        return d;
    };
    out->strengthBounds().clear();
    for (int g = 1; g < strengthGroups; ++g) {
        out->strengthBounds().push_back(static_cast<double>(g) / strengthGroups);
    }
    std::vector<std::vector<int>> groupMembers(static_cast<size_t>(strengthGroups));
    int gmin = 999, gmax = -999;
    for (size_t i = 0; i < hists.size(); ++i) {
        const int gi = groups[i];
        if (gi < gmin) gmin = gi;
        if (gi > gmax) gmax = gi;
        if (gi < 0 || gi >= strengthGroups) {
            *err = "strengthGroup 越界: " + std::to_string(gi) + "（groups=" +
                   std::to_string(strengthGroups) + "）";
            return false;
        }
        groupMembers[static_cast<size_t>(gi)].push_back(static_cast<int>(i));
    }
    fprintf(stderr, "[flop] 强度组范围 [%d, %d]\n", gmin, gmax);
    std::vector<std::vector<int>> allCentroids;
    for (int g = 0; g < strengthGroups; ++g) {
        const auto& idxs = groupMembers[static_cast<size_t>(g)];
        if (idxs.empty()) {
            for (int j = 0; j < subClusters; ++j) allCentroids.push_back(std::vector<int>(nTurn, 0));
            continue;
        }
        fprintf(stderr, "[flop] 组 %d：成员 %zu，子簇 %d\n", g, idxs.size(), subClusters);
        // k-means++ 初始化（增量维护 minDist ⇒ O(k·n) 次 W1）
        std::mt19937_64 rng(seed + static_cast<uint64_t>(g) * 7919ULL);
        std::vector<int> pick;
        pick.push_back(idxs[static_cast<size_t>(rng() % idxs.size())]);
        std::vector<double> minDist(idxs.size(), 1e18);
        {
            // pick[] 存的就是**类下标**（不是 idxs 的下标）—— 直接用它索引 hists。
            const std::vector<int> d0 = toDense(hists[static_cast<size_t>(pick[0])]);
            for (size_t i = 0; i < idxs.size(); ++i) {
                minDist[i] = w1ToDense(hists[idxs[i]], d0);
            }
        }
        while (static_cast<int>(pick.size()) < subClusters) {
            size_t best = 0;
            double bv = -1.0;
            for (size_t i = 0; i < idxs.size(); ++i) {
                if (minDist[i] > bv) { bv = minDist[i]; best = i; }
            }
            pick.push_back(idxs[best]);
            const std::vector<int> db = toDense(hists[static_cast<size_t>(idxs[best])]);
            for (size_t i = 0; i < idxs.size(); ++i) {
                const double dist = w1ToDense(hists[idxs[i]], db);
                if (dist < minDist[i]) minDist[i] = dist;
            }
        }
        std::vector<std::vector<int>> cs;
        for (int p : pick) cs.push_back(toDense(hists[static_cast<size_t>(p)]));
        // Lloyd
        for (int it = 0; it < kmeansIters; ++it) {
            if (it == 0) fprintf(stderr, "[flop]   组 %d Lloyd 开始\n", g);
            std::vector<std::vector<std::vector<int>>> mem(static_cast<size_t>(subClusters));
            for (size_t i = 0; i < idxs.size(); ++i) {
                int best = 0;
                double bv = 1e18;
                for (int c = 0; c < subClusters; ++c) {
                    const double d = w1ToDense(hists[idxs[i]], cs[static_cast<size_t>(c)]);
                    if (d < bv) { bv = d; best = c; }
                }
                mem[static_cast<size_t>(best)].push_back(toDense(hists[idxs[i]]));
            }
            for (int c = 0; c < subClusters; ++c) {
                if (mem[static_cast<size_t>(c)].empty()) continue;
                cs[static_cast<size_t>(c)] = frechetCenterDense(mem[static_cast<size_t>(c)]);
            }
        }
        for (auto& c : cs) allCentroids.push_back(std::move(c));
    }

    fprintf(stderr, "[flop] 聚类完成\n");
    // ---- 5) 指派 + 存表 ----
    out->keys().reserve(entries.size());
    out->buckets().reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const int g = groups[i];
        const int base = g * subClusters;
        int best = 0;
        double bv = 1e18;
        for (int c = 0; c < subClusters; ++c) {
            const size_t ci = static_cast<size_t>(base + c);
            if (ci >= allCentroids.size()) break;
            const double d = w1ToDense(hists[i], allCentroids[ci]);
            if (d < bv) { bv = d; best = c; }
        }
        out->keys().push_back(entries[i].key);
        out->buckets().push_back(static_cast<uint16_t>(base + best));
    }
    out->centroids() = std::move(allCentroids);
    out->setScheme(1, strengthGroups);
    return true;
}

}  // namespace texas
