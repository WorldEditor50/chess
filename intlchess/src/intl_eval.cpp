/*
 * intl_eval.cpp - 局面评估
 *
 * 单位: 1 = 一个兵 (整数分, 便于确定性比较与回归)。
 * 素材: 材质 + 位置表 (Piece-Square Table) + 象对奖励 + 终局里"把对方王逼到
 * 边角"的驱动项。刻意**不做**搜索相关的项 (那属于搜索层)。
 */
#include "intl_board.h"

namespace intl {

/* ---------------------------------------------------------------------------
 *  位置表 (PST)
 * ---------------------------------------------------------------------------
 *  数组下标: a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63。
 *  **白方**直接按这个下标查; **黑方**把格子做"上下翻转"后查同一张表 ——
 *  于是每张表只写一份, 黑白对称, 不会出现"黑兵表抄错了"这类静默错误。
 *  数值是"从白方视角、加上去为正"。
 */
static const int kPawnTable[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10, -20, -20,  10,  10,   5,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,   5,  10,  25,  25,  10,   5,   5,
     10,  10,  20,  30,  30,  20,  10,  10,
     50,  50,  50,  50,  50,  50,  50,  50,
      0,   0,   0,   0,   0,   0,   0,   0
};

static const int kKnightTable[64] = {
   -50, -40, -30, -30, -30, -30, -40, -50,
   -40, -20,   0,   5,   5,   0, -20, -40,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -30,   0,  15,  20,  20,  15,   0, -30,
   -30,   5,  15,  20,  20,  15,   5, -30,
   -30,   0,  10,  15,  15,  10,   0, -30,
   -40, -20,   0,   0,   0,   0, -20, -40,
   -50, -40, -30, -30, -30, -30, -40, -50
};

static const int kBishopTable[64] = {
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -20, -10, -10, -10, -10, -10, -10, -20
};

static const int kRookTable[64] = {
      0,   0,   5,  10,  10,   5,   0,   0,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      5,  10,  10,  10,  10,  10,  10,   5,
      0,   0,   0,   5,   5,   0,   0,   0
};

static const int kQueenTable[64] = {
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -10,   5,   5,   5,   5,   5,   0, -10,
     0,   0,   5,   5,   5,   5,   0,  -5,
    -5,   0,   5,   5,   5,   5,   0,  -5,
   -10,   0,   5,   5,   5,   5,   0, -10,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20
};

/* 中局王表: 鼓励躲在 f1/g1/c1/b1 一带、兵链后面 */
static const int kKingMidTable[64] = {
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20
};

/* 残局王表: 鼓励走到中心 */
static const int kKingEndTable[64] = {
   -50, -40, -30, -20, -20, -30, -40, -50,
   -30, -20, -10,   0,   0, -10, -20, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  30,  40,  40,  30, -10, -30,
   -30, -10,  20,  30,  30,  20, -10, -30,
   -30, -30,   0,   0,   0,   0, -30, -30,
   -50, -30, -30, -30, -30, -30, -30, -50
};

#include <cstdlib>

static const int kMaterial[7] = { 0, 100, 320, 330, 500, 900, 0 /*王不计, 用无穷远*/ };

/* 棋盘的扁平下标 (a1=0 .. h8=63) 与"上下翻转"下标 */
static inline int flat(int sq) { return (sq >> 4) * 8 + (sq & 7); }static inline int flipRank(int flatSq) { return (7 - flatSq / 8) * 8 + (flatSq % 8); }

static inline int lookup(const int table[64], int sq, Color c)
{
    const int f = flat(sq);
    return table[c == WHITE ? f : flipRank(f)];
}

int Board::evaluate() const
{
    /* --- 先数非兵子力, 用来判断中局/残局 --- */
    int nonPawnMaterial = 0;     /* 双方 马+象+车+后 的总和 */
    int whiteBishops = 0, blackBishops = 0;
    for (int sq = 0; sq < 120; sq++) {
        const int p = m_squares[(size_t)sq];
        if (p == NO_PIECE) {
            continue;
        }
        const int t = typeOf(p);
        if (t >= KNIGHT && t <= QUEEN) {
            nonPawnMaterial += kMaterial[t];
            if (t == BISHOP) {
                if (colorOf(p) == WHITE) whiteBishops++;
                else blackBishops++;
            }
        }
    }
    const bool endgame = (nonPawnMaterial <= 1300);

    int score = 0;
    for (int sq = 0; sq < 120; sq++) {
        const int p = m_squares[(size_t)sq];
        if (p == NO_PIECE) {
            continue;
        }
        const Color c = colorOf(p);
        const int t = typeOf(p);
        const int sign = (c == WHITE) ? 1 : -1;
        int s = kMaterial[t];
        switch (t) {
        case PAWN:   s += lookup(kPawnTable, sq, c); break;
        case KNIGHT: s += lookup(kKnightTable, sq, c); break;
        case BISHOP: s += lookup(kBishopTable, sq, c); break;
        case ROOK:   s += lookup(kRookTable, sq, c); break;
        case QUEEN:  s += lookup(kQueenTable, sq, c); break;
        case KING:
            s += lookup(endgame ? kKingEndTable : kKingMidTable, sq, c);
            break;
        default: break;
        }
        score += sign * s;
    }

    /* --- 象对: 双象协同比"两枚 330"更值钱 --- */
    if (whiteBishops >= 2) score += 30;
    if (blackBishops >= 2) score -= 30;

    /* --- 残局驱动: 把对方王逼到边角、己方王靠近 (只在此项优势时生效) --- */
    if (endgame) {
        const int wk = findKing(WHITE);
        const int bk = findKing(BLACK);
        if (wk != kNoSquare && bk != kNoSquare) {
            const int wEdge = centerDistance(wk);
            const int bEdge = centerDistance(bk);
            const int near = 14 - (std::abs(fileOf(wk) - fileOf(bk)) +
                                   std::abs(rankOf(wk) - rankOf(bk)));
            if (score > 200) {
                score += bEdge * 8 + near * 4;
            } else if (score < -200) {
                score -= wEdge * 8 + near * 4;
            }
        }
    }
    return score;
}

int Board::centerDistance(int sq)
{
    static const int kCenterDist[64] = {
        3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3,
        3,3,2,2,2,2,3,3,
        3,2,1,0,0,1,2,3,
        3,2,1,0,0,1,2,3,
        3,3,2,2,2,2,3,3,
        3,3,3,3,3,3,3,3,
        3,3,3,3,3,3,3,3
    };
    return kCenterDist[flat(sq)];
}

int Board::evaluateForSideToMove() const
{
    const int s = evaluate();
    return (m_side == WHITE) ? s : -s;
}

} // namespace intl
