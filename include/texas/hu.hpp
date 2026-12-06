#pragma once

// 单挑无限注德州（Heads-Up No-Limit Hold'em）规则引擎。
//
// 规则口径对齐 ACPC（Annual Computer Poker Competition）的 HUNL：
//
//   stack = 20000 20000      → 200 个大盲
//   blind = 100 50           → 大盲 100 / 小盲 50（1:2，与 ACPC 一致）
//   firstPlayer = 2 1 1 1    → 小盲翻前先行动，大盲翻后先行动
//   maxRaises                → 无上限（ACPC 只要求"不小于上次下注或大盲"）
//
// 和 ACPC 的唯一差异是"按钮归谁"：ACPC 的 2 人桌用反向盲注，按钮位下大盲；
// 这里沿用常见的按钮=小盲。两者只是记账口径不同，游戏树（谁先动、谁下多少）
// 完全一样，筹码每手重置（Doyle's Game）也一致。
//
// State 是纯 POD，一局牌的全部信息都在里面，不需要指针或堆分配。
// 单挑的结算只有"赢家通吃 / 平分"两种，没有边池。
//
// 座位约定（单挑固定）：
//   0 = 小盲 SB（按钮位，翻牌前先行动，翻牌后后行动）
//   1 = 大盲 BB（翻牌前最后行动，翻牌后先行动）

#include <array>
#include <cstdint>
#include <random>
#include <string>

#include "texas/card.hpp"

namespace texas {

constexpr int kStartingStack = 20000;  // 200BB，对齐 ACPC
constexpr int kSmallBlind = 50;
constexpr int kBigBlind = 100;         // ACPC：大盲 100、小盲 50
// R70：论文 nb=9 动作空间。fold / check / call / 5 档加注 / all-in。
// 5 档是**固定金额**（不再是"带内任意金额"）：
//   raiseTo = callTo + round(f * (pot + need))，f ∈ {0.5, 0.75, 1, 1.5, 2}
// 槽位号与 features.cpp 的 9 列动作张量**列号完全一致**：
//   fold=0, check=1, call=2, sizes=3..7, allin=8
constexpr int kMaxSizes = 5;
constexpr int kNumActions = 9;
constexpr int kMaxHist = 64;           // 一手牌的动作条数上限（无加注上限后要放宽）

// 每街加注次数上限。0 = 无上限，与 ACPC 一致。
constexpr int kNoRaiseCap = 0;

// 投入额 / 身后筹码这些字段是 int16_t（省内存，hist 数组才塞得下 64 条）。
// 200BB 下单人最多投入 20000，离 int16 上限 32767 尚有余量；再加深盲就得换 int32。
static_assert(kStartingStack <= 32767, "起始筹码超出 int16 表示范围");
static_assert(2 * kStartingStack <= 2147483647, "单手投入总额超出 int 表示范围");


enum Street : uint8_t { ST_PREFLOP = 0, ST_FLOP = 1, ST_TURN = 2, ST_RIVER = 3 };
enum MoveKind : uint8_t {
    MK_FOLD = 0,
    MK_CHECK = 1,
    MK_CALL = 2,
    MK_RAISE = 3,
    MK_ALLIN = 4,
};

// 动作槽位映射（全局固定，与具体局面无关）：
//   0              fold
//   1              check（need == 0 时唯一的非加注动作）
//   2              call（need > 0 时的跟注动作）
//   3 .. 3+K-1     第 i 个加注档：固定金额 to = callTo + round(f_i*(pot+need))
//   kNumActions-1  all-in
constexpr int kSlotFold = 0;
constexpr int kSlotCheck = 1;
constexpr int kSlotCall = 2;
constexpr int kSlotSize0 = 3;   // 3..7 = 0.5/0.75/1/1.5/2 倍底池
constexpr int kSlotAllIn = 8;

static_assert(kSlotAllIn == kNumActions - 1, "all-in 槽必须是最后一个");
static_assert(kSlotSize0 + kMaxSizes == kSlotAllIn, "5 档加注必须正好填满 3..7");
static_assert(kSlotFold == 0 && kSlotCheck == 1 && kSlotCall == 2,
              "槽位号必须与 features.cpp 的动作张量列号一致");

inline int slotOfSize(int i) { return kSlotSize0 + i; }

// check 与 call 现在是**两个不同的槽**（R70 论文 nb=9）：任何给定局面里
// 它们最多出现一个（need==0 出 check，need>0 出 call），所以按"是 check
// 还是 call"搜索合法动作时用这个助手即可。
inline bool isCheckCallSlot(int slot) { return slot == kSlotCheck || slot == kSlotCall; }

// 0 = fold, 1 = check/call, 2 = raise/all-in；替换全项目 9 处三元表达式。
inline int slotKind3(int slot) {
    return slot == kSlotFold ? 0 : (isCheckCallSlot(slot) ? 1 : 2);
}

struct Move {
    uint8_t kind = MK_CHECK;
    int16_t to = 0;  // 执行后本街的投入额（任意合法整数，不再限定几个预设值）
};

struct HistEntry {
    uint8_t seat = 0;
    uint8_t kind = MK_CHECK;
    uint8_t street = 0;
    int16_t to = 0;      // 本街投入额
    int32_t potAfter = 0;  // 动作后的底池。200BB 下单手底池可达 40000，int16 会溢出
    // R70：动作**之前**行动者的跟注缺口（need）。动作张量按
    // ratio = (delta - need) / (pot + need) 把加注映射回 5 个固定档，
    // 缺了这一维就会出现"面对下注时档位错位"（见 features.cpp::actOptionOf）。
    int16_t needBefore = 0;
    // R70 论文 Figure 3：动作之前该节点的 9 位合法动作掩码（bit i = slot i 合法），
    // 用于填充动作张量历史通道的第 4 行（legal actions）。
    uint16_t legalMask = 0;
};

struct LegalMove {
    int slot = 0;
    Move mv;      // 尺寸带：to 是带的**下端点**，只作为代表值/评估用
    int toHi = 0;  // 尺寸带的上端点（闭区间）。带内任何整数金额都合法
};

struct HUState {
    int16_t stack[2] = {kStartingStack, kStartingStack};  // 身后的筹码
    int16_t contrib[2] = {0, 0};                          // 本街已投入
    int16_t total[2] = {0, 0};                            // 整手牌已投入
    uint8_t hole[2][2] = {{0, 0}, {0, 0}};
    uint8_t board[5] = {0, 0, 0, 0, 0};
    uint8_t boardN = 0;
    uint8_t street = ST_PREFLOP;
    uint8_t toAct = 0;
    uint8_t lastAggressor = 255;
    uint8_t folded = 255;
    uint8_t allin[2] = {0, 0};
    uint8_t acted[2] = {0, 0};
    int16_t lastRaiseTo = 0;    // 跟注所需的投入额
    int16_t lastRaiseSize = 0;  // 上一次加注的增量，用于算最小加注
    uint8_t numRaises = 0;
    uint8_t maxRaisesPerStreet = kNoRaiseCap;  // 0 = 无上限（ACPC 口径）
    uint8_t finished = 0;
    uint8_t histLen = 0;
    HistEntry hist[kMaxHist];

    int pot() const { return int(total[0]) + int(total[1]); }
    int stackOf(int p) const { return stack[p]; }
    bool terminal() const { return finished != 0; }
};

// 每街加注次数上限的全局默认值（0 = 无上限）。供 CLI / 测试设定，
// makeState 会把它写进 state，所以规则本身仍然是自描述、可拷贝的。
void setDefaultMaxRaises(int n);
int defaultMaxRaises();

// R65 的翻前尺寸带锚点封顶（--preflop-band-cap-mul / --preflop-band-max-bb）
// 已随 R70 的固定 5 档动作空间一并删除：固定档下这两个开关没有意义，
// 静默保留会让旧脚本"看起来生效"。


using Rng = std::mt19937_64;

// 用指定底牌/公共牌构造状态（测试与配对评估用）。boardN = 0/3/4/5。
HUState makeState(const Card* hole0, const Card* hole1, const Card* board = nullptr,
                  int boardN = 0);

// 随机发牌开局。
HUState dealNewHand(Rng& rng);

// 当前行动者的跟注缺口。
inline int toCall(const HUState& s, int p) {
    int need = int(s.contrib[1 - p]) - int(s.contrib[p]);
    return need > 0 ? need : 0;
}

// 枚举当前局面的合法动作（含 slot）。返回条数。
//
// R70（论文 nb=9）：
//   need > 0  → fold(kSlotFold) + call(kSlotCall)
//   need == 0 → check(kSlotCheck)（**不发 fold**）
//   可加注时  → 若干个尺寸槽 kSlotSize0+i，每个是**固定金额**（toHi == to），
//                再加一个 all-in 槽（to == toHi == maxRaiseTo）。
// LegalMove.toHi 字段保留，但尺寸槽上恒等于 to，这样全项目 30 余处
// amountInBand(mv.to, toHi, u) 自动退化为恒等，不需要改调用点。
int legalMoves(const HUState& s, LegalMove* out);

// 论文 5 档的固定加注金额：raiseTo = callTo + round(f * (pot + need))，
// f ∈ {0.5, 0.75, 1, 1.5, 2}。低于 minRaiseTo 的档跳过，>= maxRaiseTo 的档
// 交给 all-in 槽。返回写入 out 的档数（<= kMaxSizes）。
int paperRaiseTos(const HUState& s, int p, int* out);

// 合法加注区间（本街投入额的绝对值，闭区间）。不能加注时 lo > hi。
int minRaiseTo(const HUState& s, int seat = -1);
int maxRaiseTo(const HUState& s, int seat = -1);

// 带内取一个具体金额：u ∈ [0, 1)，按对数均匀落点。
// 因为带是连续整数区间，任意合法金额都可能被取到。
int amountInBand(int lo, int hi, double u);

// 构造"加注到 to"的合法动作：越界钳进 [minRaiseTo, maxRaiseTo]，
// 顶到上限就退化成全下。不能加注时返回 MK_CHECK（调用方应先检查 isRaisePossible）。
bool isRaisePossible(const HUState& s, int seat = -1);
Move makeRaise(const HUState& s, int to, int seat = -1);

// 任意金额的合法性判定（ACPC 口径：整数、>= 最小加注、<= 全下）。
bool canRaiseTo(const HUState& s, int to, int seat = -1);

// 执行一个动作（内部会让机会节点发牌：本街结束就发下一条街）。
void applyMove(HUState& s, const Move& m, Rng& rng);

// 结算：玩家 p 的净收益（筹码）。终局前调用返回 0。
int payoff(const HUState& s, int p);

// 摊牌比牌，返回 0 / 1 / 2（2 表示平分）。非摊牌局面不合法。
int showdownWinner(const HUState& s);

// "开天眼"：双方底牌与公共牌全可见时的精确胜率（平局半胜）。
// 转牌/河牌精确枚举，翻牌前与翻牌用 iters 次抽样。
// exactFlop=true 时翻牌也精确枚举（C(45,2)=990 种，约 90us/次），用于消掉
// 势函数胜率在翻牌街的抽样噪声（--oracle-exact）。
double perfectEquity(const HUState& s, int p, int iters = 64, bool exactFlop = false);

// 把动作转成可读文本，如 "fold" / "call 6" / "raise 18" / "allin 200"。
std::string moveToString(const HUState& s, const Move& m);

// 牌面字符串（测试 / 日志）。
std::string boardToString(const HUState& s);

}  // namespace texas
