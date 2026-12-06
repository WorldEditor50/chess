/*
 * nn_board.cpp - 4096 路动作空间
 */
#include "nn_board.h"

#include <algorithm>

namespace intl {
namespace nn {

LegalSet LegalSet::fromBoard(const Board &b)
{
    LegalSet s;
    std::vector<Move> legal;
    b.generateLegal(legal);

    s.m_mask.assign(kActionDim, 0.0f);
    s.m_lookup.assign(kActionDim, -1);

    /* 显式排序, 不依赖 generateLegal 的生成顺序:
     * 先按 idx, 同 idx 内非升变在前、升变按 后/车/象/马 升序。
     * 这样"同一 idx 第一个代表"永远是确定的 —— 训练/评估跨运行可复现。 */
    std::stable_sort(legal.begin(), legal.end(), [](const Move &a, const Move &c) {
        const int ia = moveToIndex(a);
        const int ic = moveToIndex(c);
        if (ia != ic) {
            return ia < ic;
        }
        const int sa = (a.flags & MF_PROMOTION) ? promotionSlot(a.promote) : -1;
        const int sc = (c.flags & MF_PROMOTION) ? promotionSlot(c.promote) : -1;
        return sa < sc;
    });

    for (const Move &m : legal) {
        const int idx = moveToIndex(m);
        if (idx < 0 || idx >= kActionDim) {
            continue;   /* 不应发生: from/to 都来自棋盘 */
        }
        if (s.m_lookup[(size_t)idx] >= 0) {
            continue;   /* 同 idx 的其它升变种类: 共用 idx, 不重复登记 */
        }
        s.m_lookup[(size_t)idx] = (int8_t)s.m_indices.size();
        s.m_indices.push_back(idx);
        s.m_representative.push_back(m);
        s.m_slots.push_back((m.flags & MF_PROMOTION) ? promotionSlot(m.promote) : -1);
        s.m_mask[(size_t)idx] = 1.0f;
    }
    return s;
}

int LegalSet::promotionSlotFor(int idx) const
{
    if (idx < 0 || idx >= kActionDim) {
        return -1;
    }
    const int i = m_lookup[(size_t)idx];
    return i < 0 ? -1 : m_slots[(size_t)i];
}

Move LegalSet::moveFor(int idx, int promoteSlotValue) const
{
    if (idx < 0 || idx >= kActionDim) {
        return Move();
    }
    const int i = m_lookup[(size_t)idx];
    if (i < 0) {
        return Move();
    }
    Move m = m_representative[(size_t)i];
    if (m.flags & MF_PROMOTION) {
        int slot = promoteSlotValue;
        if (slot < 0) {
            slot = m_slots[(size_t)i];
        }
        int pt = slotToPromotion(slot);
        if (pt == NO_PIECE_TYPE) {
            pt = QUEEN;
        }
        m.promote = pt;
    }
    return m;
}

std::vector<int> legalActionIndices(const Board &b)
{
    return LegalSet::fromBoard(b).indices();
}

} // namespace nn
} // namespace intl
