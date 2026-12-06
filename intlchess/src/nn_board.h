#ifndef INTL_NN_BOARD_H
#define INTL_NN_BOARD_H

/*
 * ============================================================================
 *  nn_board.h - 网络侧的动作空间 (4096 路双射) 与 0x88 <-> 扁平坐标
 * ============================================================================
 *
 *  棋盘用 0x88 (index = rank*16 + file); 网络用**扁平坐标** 0..63 (a1=0..h8=63)。
 *  这两个编号必须只在一处换算 —— 否则"训出来的走法下到棋盘上"会错位, 而这种
 *  错误不会崩, 只会安静地走出别的棋。
 *
 *  动作空间(与仓库里中国象棋那套的 128 槽哈希形成对照):
 *    idx = from * 64 + to       (64 x 64 = 4096, 双射)
 *    * 同一局面内任意两个不同的 from-to 一定落不同 idx;
 *    * 升变**共用** idx (同一对 from-to 下的 后/车/象/马), 由升变头区分;
 *      没开升变头时默认升后。
 *  于是策略头 4096 维的每一位都只对应"一个起点-终点对", 不存在别名
 *  (那边 C1 实测 128 槽下同局面平均挤掉 4.92 个走法)。
 */

#include <cstdint>
#include <vector>

#include "intl_board.h"

namespace intl {
namespace nn {

constexpr int kBoardSquares = 64;
constexpr int kActionDim = kBoardSquares * kBoardSquares;   /* 4096 (国际象棋的 from-to 双射) */

/* 0x88 <-> 扁平 (flat: a1=0 .. h8=63) */
inline int toFlat(Square sq) { return (sq >> 4) * 8 + (sq & 7); }
inline Square fromFlat(int flat) { return makeSquare(flat & 7, flat >> 3); }

/* 走法 -> 双射下标 (升变共用下标) */
inline int moveToIndex(const Move &m)
{
    return toFlat(m.from) * kBoardSquares + toFlat(m.to);
}

/* 下标 -> "起点-终点对" (未定升变; 只有需要区分升变时才用 moveFor) */
inline Move indexToMove(int idx)
{
    Move m;
    if (idx < 0 || idx >= kActionDim) {
        return m;
    }
    m.from = fromFlat(idx / kBoardSquares);
    m.to = fromFlat(idx % kBoardSquares);
    return m;
}

/* 升变种类: 0=后, 1=车, 2=象, 3=马 */
inline int promotionSlot(int promote)
{
    switch (promote) {
    case QUEEN: return 0;
    case ROOK: return 1;
    case BISHOP: return 2;
    case KNIGHT: return 3;
    default: return -1;
    }
}
inline int slotToPromotion(int slot)
{
    static const int kSlots[4] = { QUEEN, ROOK, BISHOP, KNIGHT };
    return (slot >= 0 && slot < 4) ? kSlots[slot] : NO_PIECE_TYPE;
}

/* ---------------------------------------------------------------------------
 *  LegalSet - 一个局面的合法走法表 (4096 维 mask + idx -> 走法)
 * ---------------------------------------------------------------------------
 *  同一局面的合法集在搜索/训练里会被反复用到; 每次现扫棋盘太贵, 所以存一份。
 *  idx 下"默认走法"固定按 后/车/象/马 的升变顺序取第一个, 保证确定性。
 */
class LegalSet
{
public:
    static LegalSet fromBoard(const Board &b);

    bool empty() const { return m_indices.empty(); }
    size_t size() const { return m_indices.size(); }
    const std::vector<int> &indices() const { return m_indices; }
    const std::vector<float> &mask() const { return m_mask; }

    /* idx -> 该 idx 的默认升变槽 (非升变 = -1) */
    int promotionSlotFor(int idx) const;
    /* idx -> 走法 (升变按 slot 选; slot=-1 用默认, 越界退化为后) */
    Move moveFor(int idx, int promoteSlot = -1) const;

private:
    std::vector<int> m_indices;           /* 唯一 idx, 升序 */
    std::vector<Move> m_representative;   /* 与 m_indices 同长: 默认走法 */
    std::vector<int> m_slots;             /* 与 m_indices 同长: 默认升变槽 */
    std::vector<float> m_mask;            /* 4096 */
    std::vector<int8_t> m_lookup;         /* idx -> m_indices 下标, -1 = 非法 */
};

std::vector<int> legalActionIndices(const Board &b);

} // namespace nn
} // namespace intl

#endif // INTL_NN_BOARD_H
