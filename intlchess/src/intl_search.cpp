/*
 * intl_search.cpp - 迭代加深 Alpha-Beta 搜索
 *
 * 分值的口径: 全部是**根节点走子方视角**, 单位 1 = 一个兵。
 * 将杀用 kMateScore 附近表示: 越快的将杀分值越大 (分值里含 ply)。
 */
#include "intl_search.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace intl {

namespace {

using Clock = std::chrono::steady_clock;

/* 置换表里的将杀分值要扣掉 ply 再存: 否则同一个将杀在不同深度/不同路径上
 * 读出来是不同的数, 换置换表命中就成了"不同局面"。 */
inline int tbScoreToSearch(int score, int ply)
{
    if (score > kMateScore - 200) {
        return score + ply;
    }
    if (score < -kMateScore + 200) {
        return score - ply;
    }
    return score;
}

inline int searchScoreToTb(int score, int ply)
{
    if (score > kMateScore - 200) {
        return score - ply;
    }
    if (score < -kMateScore + 200) {
        return score + ply;
    }
    return score;
}

struct SearchState {
    Board *board = nullptr;
    const std::vector<uint64_t> *history = nullptr;
    std::vector<uint64_t> lineHashes;   /* 根 -> 当前 的局面哈希 */

    SearchOptions opt;
    Engine *engine = nullptr;

    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    Clock::time_point deadline;
    bool timeUp = false;

    Move killers[64][2];
    int  historyTable[2][7][64] = {};

    Move pvTable[64][64];
    int  pvLen[64] = {};

    bool outOfTime()
    {
        if (timeUp) {
            return true;
        }
        if (opt.maxTimeMs > 0 && (nodes & 1023) == 0 && Clock::now() >= deadline) {
            timeUp = true;
        }
        return timeUp;
    }
};

int evaluateForSearch(SearchState &S)
{
    int eval = 0;
    if (S.opt.leafEval != nullptr) {
        /* EVAB: 叶子评估换成调用方给的函数（网络 ⊕ 手工）。它已按"轮走方视角、兵=100"返回。 */
        eval = S.opt.leafEval(*S.board, S.opt.leafEvalCtx);
    } else {
        eval = S.board->evaluateForSideToMove();
    }
    return eval + 8;   /* 很小的先手补偿: 同分局面里轮走方略优 */
}

/* 选择排序 (走法数 ~40, 插入排序的开销不值得单独开数组) */
void orderMoves(SearchState &S, std::vector<Move> &moves, int ttValid,
                const Move &ttMove, int ply)
{
    const Board &b = *S.board;
    std::vector<int> score(moves.size(), 0);
    static const int kVal[7] = { 0, 100, 320, 330, 500, 900, 20000 };
    for (size_t i = 0; i < moves.size(); i++) {
        const Move &m = moves[i];
        if (ttValid && m == ttMove) {
            score[i] = 1000000;
        } else if (m.flags & MF_PROMOTION) {
            score[i] = 90000 + m.promote;
        } else if (b.pieceAt(m.to) != NO_PIECE) {
            score[i] = 10000 + kVal[typeOf(b.pieceAt(m.to))] * 10 -
                       kVal[typeOf(b.pieceAt(m.from))];
        } else if (m == S.killers[ply][0]) {
            score[i] = 8000;
        } else if (m == S.killers[ply][1]) {
            score[i] = 7000;
        } else {
            score[i] = S.historyTable[(int)b.sideToMove()]
                                     [typeOf(b.pieceAt(m.from))][m.to & 127];
        }
    }
    for (size_t i = 0; i < moves.size(); i++) {
        size_t best = i;
        for (size_t j = i + 1; j < moves.size(); j++) {
            if (score[j] > score[best]) {
                best = j;
            }
        }
        if (best != i) {
            std::swap(moves[i], moves[best]);
            std::swap(score[i], score[best]);
        }
    }
}

int qsearch(SearchState &S, int alpha, int beta, int ply);

int alphaBeta(SearchState &S, int depth, int alpha, int beta, int ply);

int qsearch(SearchState &S, int alpha, int beta, int ply)
{
    S.qnodes++;
    if (S.opt.maxTimeMs > 0 && (S.qnodes & 1023) == 0 && Clock::now() >= S.deadline) {
        S.timeUp = true;
    }
    if (S.timeUp) {
        return 0;
    }
    Board &b = *S.board;
    int stand = evaluateForSearch(S);
    if (stand >= beta) {
        return stand;
    }
    if (stand > alpha) {
        alpha = stand;
    }
    int best = stand;
    if (ply >= 60) {
        return best;
    }

    std::vector<Move> moves;
    moves.reserve(32);
    b.generateLegal(moves);
    orderMoves(S, moves, 0, Move(), ply);

    static const int kVal[7] = { 0, 100, 320, 330, 500, 900, 20000 };
    for (const Move &m : moves) {
        const bool capture = b.pieceAt(m.to) != NO_PIECE || (m.flags & MF_EN_PASSANT);
        if (!capture && !(m.flags & MF_PROMOTION)) {
            continue;
        }
        /* delta 剪枝: 加上吃回来的子力都够不到 alpha, 这条线不用看 */
        if (capture && !(m.flags & MF_PROMOTION)) {
            const int victimType = b.pieceAt(m.to) != NO_PIECE ? typeOf(b.pieceAt(m.to))
                                                              : PAWN;
            if (stand + kVal[victimType] + 200 < alpha) {
                continue;
            }
        }
        Move mm = m;
        b.makeMove(mm);
        if (b.inCheck(opposite(b.sideToMove()))) {
            b.unmakeMove(mm);
            continue;
        }
        S.lineHashes.push_back(b.hash());
        const int score = -qsearch(S, -beta, -alpha, ply + 1);
        S.lineHashes.pop_back();
        b.unmakeMove(mm);
        if (S.timeUp) {
            return 0;
        }
        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    break;
                }
            }
        }
    }
    return best;
}

int alphaBeta(SearchState &S, int depth, int alpha, int beta, int ply)
{
    S.nodes++;
    S.pvLen[ply] = 0;
    if (S.outOfTime()) {
        return 0;
    }

    Board &b = *S.board;
    const bool inCheck = b.inCheck(b.sideToMove());
    if (inCheck && depth < 10) {
        depth++;   /* 被将时延长一层: 否则"看起来能走"的将杀会被漏掉 */
    }
    if (depth <= 0) {
        return S.opt.useQuiescence ? qsearch(S, alpha, beta, ply)
                                   : evaluateForSearch(S);
    }

    /* --- 和棋与子力不足 (搜索里直接算和, 不然搜索会把和棋当优势继续算) --- */
    if (b.insufficientMaterial() || b.halfmoveClock() >= 100) {
        return 0;
    }
    {
        int reps = 0;
        const int maxBack = std::min<int>(b.halfmoveClock(),
                                          (int)S.lineHashes.size() - 1);
        for (int i = 0; i <= maxBack; i++) {
            if (S.lineHashes[S.lineHashes.size() - 1 - (size_t)i] == b.hash()) {
                reps++;
            }
        }
        if (reps >= 2) {
            return 0;   /* 路径内已经重复两次 + 当前 = 三次 */
        }
    }

    const uint64_t key = b.hash();
    int ttScore = 0;
    Move ttMove;
    const int alphaOrig = alpha;
    if (S.engine->probe(key, depth, alpha, beta, ply, ttScore, ttMove)) {
        return ttScore;
    }
    const int ttValid = ttMove.valid() ? 1 : 0;

    std::vector<Move> moves;
    moves.reserve(48);
    b.generatePseudo(moves);
    orderMoves(S, moves, ttValid, ttMove, ply);

    Move bestMove;
    int best = -kMateScore * 2;
    int legalCount = 0;

    for (const Move &mv : moves) {
        Move m = mv;
        b.makeMove(m);
        const bool legal = !b.inCheck(opposite(b.sideToMove()));
        if (!legal) {
            b.unmakeMove(m);
            continue;
        }
        legalCount++;

        S.lineHashes.push_back(b.hash());
        const bool quiet = (b.pieceAt(m.to) == NO_PIECE) &&
                           !(m.flags & (MF_PROMOTION | MF_EN_PASSANT));
        int score;
        if (legalCount == 1) {
            score = -alphaBeta(S, depth - 1, -beta, -alpha, ply + 1);
        } else {
            /* late move reduction: 排序靠后的安静走法先降 1 层, 超过 alpha 再重搜。
             * ⚠ 走法少 (<=5) 的局面里**不降** —— 那种局面往往每一手都是战术关键
             * (将军/将杀), 减一层就会把"唯一的一步杀"漏掉 (测试里 Qd8# 就这么丢过)。 */
            int reduction = 0;
            if (S.opt.useLmr && depth >= 3 && legalCount > 5 && quiet) {
                reduction = 1;
            }
            score = -alphaBeta(S, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
            if (score > alpha && reduction > 0) {
                score = -alphaBeta(S, depth - 1, -alpha - 1, -alpha, ply + 1);
            }
            if (score > alpha && score < beta) {
                score = -alphaBeta(S, depth - 1, -beta, -alpha, ply + 1);
            }
        }
        S.lineHashes.pop_back();
        b.unmakeMove(m);

        if (S.timeUp) {
            return 0;
        }

        if (score > best) {
            best = score;
            bestMove = m;
            if (score > alpha) {
                alpha = score;
                S.pvTable[ply][0] = m;
                for (int k = 0; k < S.pvLen[ply + 1] && k + 1 < 64; k++) {
                    S.pvTable[ply][k + 1] = S.pvTable[ply + 1][k];
                }
                S.pvLen[ply] = std::min(S.pvLen[ply + 1] + 1, 64);
                if (alpha >= beta) {
                    if (quiet) {
                        if (S.killers[ply][0] != m) {
                            S.killers[ply][1] = S.killers[ply][0];
                            S.killers[ply][0] = m;
                        }
                        int &h = S.historyTable[(int)b.sideToMove()]
                                               [typeOf(b.pieceAt(m.from))][m.to & 127];
                        h += depth * depth;
                        if (h > 100000) {
                            h = 100000;
                        }
                    }
                    break;
                }
            }
        }
    }

    if (legalCount == 0) {
        return inCheck ? (-kMateScore + ply) : 0;   /* 将杀 / 困毙 */
    }

    int storeFlag = 1;
    if (best <= alphaOrig) {
        storeFlag = 3;   /* 上界 */
    } else if (best >= beta) {
        storeFlag = 2;   /* 下界 */
    }
    S.engine->store(key, depth, searchScoreToTb(best, ply), storeFlag, bestMove);
    return best;
}

} // namespace

/* =========================================================================
 * 置换表
 * ========================================================================= */

void Engine::resizeTable(int megabytes)
{
    if (megabytes < 1) {
        megabytes = 1;
    }
    size_t bytes = (size_t)megabytes * 1024u * 1024u;
    size_t entries = bytes / sizeof(TTEntry);
    size_t pow2 = 1;
    while (pow2 * 2 <= entries) {
        pow2 *= 2;
    }
    m_table.assign(pow2, TTEntry());
    m_tableMask = pow2 - 1;
}

void Engine::clearTable()
{
    std::fill(m_table.begin(), m_table.end(), TTEntry());
    m_ttHits = 0;
    m_ttProbes = 0;
}

void Engine::store(uint64_t key, int depth, int score, int flag, const Move &m)
{
    if (m_table.empty()) {
        return;
    }
    TTEntry &e = m_table[(size_t)key & m_tableMask];
    if (e.flag != 0 && e.key == key && e.depth > depth) {
        return;   /* 已有更深的同位置信息 */
    }
    e.key = key;
    e.score = score;
    e.depth = (int16_t)depth;
    e.flag = (uint8_t)flag;
    if (m.valid()) {
        e.from = (uint8_t)m.from;
        e.to = (uint8_t)m.to;
        e.promote = (uint8_t)m.promote;
    } else {
        e.from = e.to = 255;
        e.promote = 0;
    }
}

bool Engine::probe(uint64_t key, int depth, int alpha, int beta, int ply,
                   int &outScore, Move &outMove)
{
    m_ttProbes++;
    if (m_table.empty()) {
        return false;
    }
    const TTEntry &e = m_table[(size_t)key & m_tableMask];
    if (e.flag == 0 || e.key != key || e.depth < depth) {
        return false;
    }
    m_ttHits++;
    outScore = tbScoreToSearch(e.score, ply);
    if (e.from != 255) {
        outMove.from = e.from;
        outMove.to = e.to;
        outMove.promote = e.promote;
    }
    if (e.flag == 1) {
        return true;
    }
    if (e.flag == 2 && outScore >= beta) {
        return true;
    }
    if (e.flag == 3 && outScore <= alpha) {
        return true;
    }
    return false;
}

/* =========================================================================
 * 对外入口
 * ========================================================================= */

SearchResult Engine::search(const Board &board,
                            const std::vector<uint64_t> &history,
                            const SearchOptions &opt)
{
    SearchResult result;
    Board b = board;
    SearchState S;
    S.board = &b;
    S.opt = opt;
    S.engine = this;
    S.lineHashes.reserve(256);
    for (auto &row : S.pvTable) {
        for (auto &m : row) {
            m = Move();
        }
    }
    for (auto &k : S.killers) {
        k[0] = Move();
        k[1] = Move();
    }
    if (m_table.empty() || m_table.size() < 1024) {
        resizeTable(opt.ttMegaBytes);
    }

    const bool infinite = (opt.maxTimeMs <= 0);
    const Clock::time_point start = Clock::now();
    S.deadline = infinite ? Clock::time_point::max()
                          : start + std::chrono::milliseconds(opt.maxTimeMs);

    std::vector<Move> rootMoves;
    b.generateLegal(rootMoves);
    if (rootMoves.empty()) {
        result.note = "没有合法走法";
        return result;
    }
    result.move = rootMoves[0];

    std::vector<uint64_t> rootHistory = history;
    if (!rootHistory.empty() && rootHistory.back() != board.hash()) {
        rootHistory.push_back(board.hash());
    }
    S.history = &rootHistory;

    Move pvFirst;
    int completed = 0;
    const int maxDepth = std::max(1, opt.depth);

    for (int d = 1; d <= maxDepth; d++) {
        S.pvLen[0] = 0;
        int alpha = -kMateScore * 2;
        int bestScore = -kMateScore * 2;
        Move bestMove;

        for (size_t i = 0; i < rootMoves.size(); i++) {
            if (pvFirst.valid() && rootMoves[i] == pvFirst) {
                std::swap(rootMoves[0], rootMoves[i]);
                break;
            }
        }

        for (const Move &mv : rootMoves) {
            Move m = mv;
            b.makeMove(m);
            S.lineHashes.clear();
            S.lineHashes.push_back(b.hash());
            const int score = -alphaBeta(S, d - 1, -kMateScore * 2, -alpha, 1);
            S.lineHashes.clear();
            b.unmakeMove(m);
            if (S.timeUp) {
                break;
            }
            if (score > bestScore) {
                bestScore = score;
                bestMove = m;
                if (score > alpha) {
                    alpha = score;
                }
            }
        }

        if (S.timeUp) {
            result.stopped = true;
            break;
        }
        if (bestMove.valid()) {
            result.move = bestMove;
            result.score = bestScore;
            result.depth = d;
            pvFirst = bestMove;
            completed = d;
        }
        if (bestScore > kMateScore - 200 || bestScore < -kMateScore + 200) {
            if (d >= 3) {
                break;   /* 找到将杀, 不用把时间打满 */
            }
        }
    }

    result.nodes = S.nodes;
    result.qnodes = S.qnodes;
    result.timeMs = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                        Clock::now() - start).count();
    if (completed == 0) {
        result.stopped = true;
        result.note = "未完成任何深度 (时间过短), 返回首合法走法";
    } else {
        result.note = "depth=" + std::to_string(completed) +
                      (S.timeUp ? " (time cap)" : "") +
                      ", nodes=" + std::to_string(S.nodes) +
                      ", qnodes=" + std::to_string(S.qnodes) +
                      ", " + std::to_string(result.timeMs) + " ms";
    }
    return result;
}

SearchResult findBestMove(Board &board, const std::vector<uint64_t> &history,
                          const SearchOptions &opt)
{
    Engine engine;
    return engine.search(board, history, opt);
}

} // namespace intl
