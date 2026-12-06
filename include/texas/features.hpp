#pragma once

// 特征工程：把"行为 + 底牌"编码成网络输入。
//
// 这是和 CFR 时代最大的区别。CFR 靠一个信息集键（街 + 牌力桶 + 下注历史哈希）
// 查表；这里全部塌成定长向量，交给网络自己学：
//
//   节点特征（行为者可见，388 维）
//     自己的两张底牌      2 x 52 = 104
//     公共牌              5 x 52 = 260
//     标量                24 个（底池、筹码、跟注额、位置、牌力百分位…）
//   历史序列（12 步 x 12 维，喂 LSTM）
//     每一步是一次动作：谁、哪条街、动作类型、金额、动作后的底池
//   开天眼特征（仅 critic，108 维）
//     对手两张底牌 104 + 完美信息胜率 / 底池赔率 / 边际 4
//   动作特征（16 维）
//     动作类型 one-hot + 金额相对底池 / 盲注 + 动作后的底池与筹码

#include <array>
#include <cstdint>

#include "texas/hu.hpp"

namespace texas {

constexpr int kHoleDim = 2 * kNumCards;    // 104
constexpr int kBoardDim = 5 * kNumCards;   // 260
constexpr int kNodeScalars = 24;
constexpr int kNodeInput = kHoleDim + kBoardDim + kNodeScalars;  // 388
constexpr int kExtraScalars = 4;
constexpr int kExtraInput = kHoleDim + kExtraScalars;            // 108
constexpr int kHistSteps = 12;
constexpr int kHistDim = 12;
constexpr int kSeqInput = kHistSteps * kHistDim;                 // 144
constexpr int kActionInput = 16;

// ---- R63 P0-1：AlphaHoldem（AAAI-22）状态表征 ----
// 论文（AAAI-22 pp.4689-4697，注意不是 arXiv:2205.04381）的有效状态是两个
// 稀疏二值张量，全部历史信息都编码在内（无 LSTM / 无自编码器）：
//
//   牌张量  6 通道 × 4 × 13（行=花色，列=点数）
//     ch0 行动者的两张底牌（叠在同一通道）
//     ch1 三张翻牌  ch2 转牌  ch3 河牌
//     ch4 全部公共牌  ch5 底牌+公共牌
//   动作张量 24 通道 × 4 × 9
//     通道 = 街(4) × 该街最近 6 个动作槽（超出 6 个只留最近 6 个）
//     行 = p1 动作 one-hot / p2 动作 one-hot / 两家动作之和 / 合法动作掩码
//     列 = 论文的 9 档下注选项：fold, check, call, 0.5×, 0.75×, 1×, 1.5×,
//          2× 池, all-in
//   R70：列号 == hu.hpp 的槽位号（fold=0 … allin=8）。历史加注按
//     ratio = (delta - needBefore) / (potBefore + needBefore)
//     最近邻映射进 3..7 列，与 paperRaiseTos 的生成公式严格互逆。
constexpr int kCardTensor = 6 * 4 * 13;   // 312
constexpr int kActTensor = 24 * 4 * 9;    // 864
constexpr int kActOptions = 9;            // 论文的下注选项档数
static_assert(kActOptions == kNumActions, "动作张量列数必须与动作槽数一致");

struct Obs {
    std::array<float, kNodeInput> node{};
    std::array<float, kExtraInput> extra{};
    std::array<float, kSeqInput> seq{};
    // AlphaHoldem 表征（--ah-net 时喂给双 ConvNet；旧路径不读，填 0 也不影响）。
    // 布局：cardT = [ch*52 + suit*13 + rank]；actT = [ch*36 + row*9 + option]。
    std::array<float, kCardTensor> cardT{};
    std::array<float, kActTensor> actT{};
    float equityPerfect = 0.0f;  // 开天眼胜率，稠密奖励与统计复用
};

// 仅编码 AlphaHoldem 稀疏张量（6×4×13 牌张量 + 24×4×9 动作张量，以及可选的 9 维合法掩码）。
// 论文严格模式（--ah-net）专用快速路径：跳过 handStrength / computeOuts / 388 维手工特征。
void encodeAhTensors(const HUState& s, float* cardOut, float* actOut,
                     float* legalMaskOut = nullptr);

// 编码当前行动者的观测（node / extra / seq）。eqActing 是"开天眼"胜率，
// 由调用方传入以便复用（底池不变时胜率不变，一条街只算一次）。
void encodeObservation(const HUState& s, Obs& o, float eqActing);
void encodeObservation(const HUState& s, Obs& o, int equityIters = 64);

// 只编码开天眼胜率（不算整套特征时用，如稠密奖励）。
float oracleEquity(const HUState& s, int seat, int iters = 64);

// 编码一个合法动作的特征。
void encodeActionFeature(const HUState& s, const LegalMove& lm,
                         std::array<float, kActionInput>& out);

// 对手（非行动者）的牌力百分位，0~1。翻牌前用 169 类胜率表。
float handStrength(const Card* hole, const Card* board, int boardN);

}  // namespace texas
