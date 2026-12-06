/*
 * nn_encode.cpp - 局面编码实现
 */
#include "nn_encode.h"

#include <cmath>
#include <cstring>

#include "nn_board.h"   /* toFlat */

namespace intl {
namespace nn {

static inline int planeOf(int piece, int *typeOut)
{
    /* 返回该棋子所属的平面基址 (0..5 白 / 6..11 黑), typeOut 给 1..6 */
    const int t = typeOf(piece);
    *typeOut = t;
    return (colorOf(piece) == WHITE) ? 0 : 6;
}

void encodePosition(const Board &b, const std::vector<uint64_t> &history,
                    float *feat, float *aux)
{
    /* --- 清零 --- */
    std::memset(feat, 0, sizeof(float) * (size_t)kStateDim);

    const int stride = kCells;

    /* --- 12 个棋子平面 --- */
    for (int flat = 0; flat < kCells; flat++) {
        const int sq = fromFlat(flat);
        const int p = b.pieceAt(sq);
        if (p == NO_PIECE) {
            continue;
        }
        int t = 0;
        const int base = planeOf(p, &t);
        feat[(size_t)(base + t - 1) * stride + (size_t)flat] = 1.0f;
    }

    /* --- 12: 轮到白方走 --- */
    const bool whiteToMove = (b.sideToMove() == WHITE);
    if (whiteToMove) {
        float *plane = feat + 12 * stride;
        for (int i = 0; i < stride; i++) {
            plane[i] = 1.0f;
        }
    }

    /* --- 13/14: 易位权 (白 K|Q / 黑 K|Q) --- */
    if (b.castlingRights() & (Board::CASTLE_WK | Board::CASTLE_WQ)) {
        float *plane = feat + 13 * stride;
        for (int i = 0; i < stride; i++) {
            plane[i] = 1.0f;
        }
    }
    if (b.castlingRights() & (Board::CASTLE_BK | Board::CASTLE_BQ)) {
        float *plane = feat + 14 * stride;
        for (int i = 0; i < stride; i++) {
            plane[i] = 1.0f;
        }
    }

    /* --- 15: 过路兵格存在 (把 ep 格本身画出来; 空格平面, 但位置信息有用) --- */
    if (b.epSquare() != kNoSquare) {
        const int flat = toFlat(b.epSquare());
        feat[(size_t)15 * stride + (size_t)flat] = 1.0f;
    }

    /* --- 16/17: 双方是否被将 --- */
    if (b.inCheck(WHITE)) {
        float *plane = feat + 16 * stride;
        for (int i = 0; i < stride; i++) {
            plane[i] = 1.0f;
        }
    }
    if (b.inCheck(BLACK)) {
        float *plane = feat + 17 * stride;
        for (int i = 0; i < stride; i++) {
            plane[i] = 1.0f;
        }
    }

    /* --- 18/19: 半回合时钟 / 重复计数 (全局标量, 铺满) --- */
    const int reps = history.empty() ? 1 : b.repetitionCount(history);
    const float hm = std::tanh((float)b.halfmoveClock() / 40.0f);
    const float rc = std::tanh((float)reps / 3.0f);
    {
        float *p18 = feat + 18 * stride;
        float *p19 = feat + 19 * stride;
        for (int i = 0; i < stride; i++) {
            p18[i] = hm;
            p19[i] = rc;
        }
    }

    /* --- aux --- */
    const int nonPawnMaterial = [&b]() {
        int acc = 0;
        static const int kVal[7] = { 0, 0, 3, 3, 5, 9, 0 };   /* 兵计 0: 用"非兵子力"判残局 */
        for (int sq = 0; sq < 120; sq++) {
            const int p = b.pieceAt(sq);
            if (p == NO_PIECE) {
                continue;
            }
            acc += kVal[typeOf(p)];
        }
        return acc;
    }();
    aux[0] = hm;
    aux[1] = rc;
    aux[2] = whiteToMove ? 0.0f : 1.0f;
    aux[3] = (nonPawnMaterial <= 12) ? 1.0f : 0.0f;
}

void encodePosition(const Board &b, const std::vector<uint64_t> &history,
                    std::vector<float> &feat, std::vector<float> &aux)
{
    feat.resize((size_t)kInputDim);
    aux.resize((size_t)kAuxDim);
    encodePosition(b, history, feat.data(), aux.data());
}

rlcommon::nn::NetOut forwardPosition(rlcommon::nn::INet &net, const Board &board,
                                        const std::vector<uint64_t> &history)
{
    static thread_local std::vector<float> feat;
    static thread_local std::vector<float> aux;
    feat.resize((size_t)kInputDim);
    aux.resize((size_t)kAuxDim);
    encodePosition(board, history, feat.data(), aux.data());
    return net.forward(feat.data(), aux.data());
}

bool allFinite(const float *v, int n)
{
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

} // namespace nn
} // namespace intl
