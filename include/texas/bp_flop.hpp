#pragma once
//
// R64 M3 —— 翻牌层的 potentially-aware 分层桶表
//
// 翻牌街的「下一街」是转牌 ⇒ 翻牌手牌在**转牌轴**上的分布 =
//     对 48 张可能的转牌，算 (洞牌 + 翻牌3 + 转牌) 这 6 张牌的**转牌桶**，
//     统计成 256 维（转牌桶）直方图。
// 转牌轴是**有序**的：转牌桶按各自质心的「河牌势能均值」排序 ⇒ 可以用 1D W1。
//
// 翻牌桶 = 强度组（翻牌手的 strength 分位）× 组内对该 256 维直方图做 W1 k-means。
// 与转牌层同构（见 §2.2 的机制解释：桶必须同时编码当前强度与未来潜力）。
//
// ⚠️ 关键依赖：转牌层必须有**有效**的「同构类 → 桶」映射（class map）。
//    2026-11-15 之前 turnPotentialHist 有一个栈缓冲区溢出
//    （`Card five[5]` 却被写到 five[5]，且 five[0..1] 误写成洞牌），
//    导致直方图连花色不变性都不成立 ⇒ class map 把不等价的手牌并进同一类。
//    修好后 canon-fuzz 的「组内直方图不一致」从 56.7% 降到 **0%**，
//    本模块才得以用**快速查表**（48 次二分查表 ≈ 10 μs/类）而不是重算势能。
//
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "texas/bp_abstract.hpp"
#include "texas/card.hpp"
#include "texas/strength.hpp"

namespace texas {

// 翻牌层表：同构类 key → 桶号。
// 运行时查表 O(log n)（key 升序 + 二分）。
class FlopPotTable {
public:
    bool load(const std::string& path);
    bool save(const std::string& path) const;

    // 查桶；不在表内返回 -1。
    // layered 方案下桶号 = 强度组 × 子桶数 + 组内势能簇。
    int lookup(const Card* hole, const Card* board, int boardCount) const;

    // 强度组：floor(pct × groups)，或按固定边界（layered）。
    int strengthGroup(const Card* hole, const Card* board, int boardCount) const;

    size_t size() const { return keys_.size(); }
    int clusters() const { return static_cast<int>(centroids_.size()); }
    int strengthGroups() const { return strengthGroups_; }
    int scheme() const { return scheme_; }

    // 构建用
    std::vector<uint64_t>& keys() { return keys_; }
    std::vector<uint16_t>& buckets() { return buckets_; }
    std::vector<std::vector<int>>& centroids() { return centroids_; }
    std::vector<double>& strengthBounds() { return strengthBounds_; }
    void setScheme(int s, int groups) {
        scheme_ = s;
        strengthGroups_ = groups;
    }

private:
    std::vector<uint64_t> keys_;
    std::vector<uint16_t> buckets_;
    std::vector<std::vector<int>> centroids_;  // 组内子簇的质心（在转牌轴上，稠密）
    std::vector<double> strengthBounds_;        // 强度组边界（等质量分位）
    int scheme_ = 0;
    int strengthGroups_ = 1;
};

// 用转牌表构建翻牌表。
//
// turnTable 必须已加载且其 class map 有效（用 canon-fuzz 自检）。
// turnAxisOrder：转牌桶按「河牌势能均值」排序后的下标映射
//                （turnAxisOrder[b] = 排序后第 b 位的转牌桶号）。
// 返回写出的表；失败返回 false。
bool buildFlopPotTable(const PotAwareTable& turnTable, const std::vector<int>& turnAxisOrder,
                       int flopClusters, int strengthGroups, int trainSamples, int kmeansIters,
                       uint64_t seed, FlopPotTable* out, std::string* err);

}  // namespace texas
