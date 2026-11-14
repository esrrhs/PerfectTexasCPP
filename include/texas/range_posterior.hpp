#pragma once
//
// R64 M5 前提件 —— 对手范围后验（观测线 → 逐 combo 权重）
//
// 为什么需要它（这是 robopoker 与我们部署期子博弈求解的**核心差别**）：
//   robopoker 的「翻后重解」用 **world(adapt_safe)** 模式：按**观测线**（对手实际下了什么）
//   算对手范围的后验，再拿**训练好的蓝图**当先验 ⇒ 重解决的是「真实对手范围」下的子博弈。
//   我们的 `--river-cfr` / `--turn-cfr` 只能用**自指先验**（假定对手像我们自己），
//   账本已实测这种解「外部为负」（河牌接管 12% → −0.69±0.29）。
//   ⇒ 要重开子博弈求解，必须先有**基于观测线的范围后验**（R8 结论点名的前置条件）。
//
// 机制：`kOppDensity[street][kind][bin]` 是用 **Slumbot 真实日志**拟合的
//   「动作类型 → 手牌强度分位」密度（由 `slumbot-fit` 生成，编译进二进制）。
//   对每个候选 combo：权重 = Π(对手在当前街的每个动作) P(该动作类型 | 该 combo 的强度桶)。
//   这是对「给定对手手牌，它会不会这么打」的似然；乘起来就是观测线下的后验。
//
// 权重顺序必须与求解器的 combo 枚举一致（riverCombos / turnCombos），
// 否则求解器会把权重套到错误的手牌上。
//
#include <utility>
#include <vector>

#include "texas/hu.hpp"

namespace texas {

// 通用实现：combos 是求解器的候选手牌列表（顺序必须一致），boardN 是公共牌张数。
// observedKind：-1 = 只用历史里的动作；>=0 = 历史为空时用这个观测动作类型
// （0=fold, 1=check/call, 2=bet/raise）。
std::vector<float> rangeFromHistory(const HUState& s, int heroSeat,
                                    const std::vector<std::pair<Card, Card>>& combos,
                                    int boardN, int observedKind = -1);

// 观测线 → 对手范围后验（**联合表路径**，实测判别力 80.1%，随机是 50%）。
// actionKind：0 = fold，1 = check/call，2 = bet/raise（与密度表的 kind 同义）。
// 权重 ∝ J[street][kind][bin]（单个观测动作时，等价于 P(bin)·P(kind|bin)）。
//
// ★ 为什么不用 BC 模型路径：实测真值打分里，BC 模型把真牌排在 47.9%（= 随机），
//   而联合表排在 80.1%。**聚合行为统计比个体行为模型更适合做范围推断**
//   （NN 的 softmax 被状态特征主导，对底牌的区分被稀释）。
std::vector<float> rangeWeightsFromJoint(const HUState& s, int targetSeat, int actionKind,
                                         const std::vector<std::pair<Card, Card>>& combos,
                                         int boardN);

// 河牌（1081 combo）与转牌（1128 combo）的便捷封装。
std::vector<float> riverRangeFromHistory(const HUState& s, int heroSeat);
std::vector<float> turnRangeFromHistory(const HUState& s, int heroSeat);

// 诊断：范围后验的强度分布（返回 [0,1] 的强度分位均值 / 标准差 / 有效 combo 数）。
struct RangeStats {
    double meanStrength = 0.0;
    double stdStrength = 0.0;
    int effectiveCombos = 0;  // 权重 > 0 的 combo 数
    double totalWeight = 0.0;
};
RangeStats rangeStats(const std::vector<float>& w, const HUState& s, int heroSeat,
                      const std::vector<std::pair<Card, Card>>& combos, int boardN);

}  // namespace texas
