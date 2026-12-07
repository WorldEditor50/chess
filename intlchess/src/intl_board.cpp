/*
 * intl_board.cpp - 国际象棋规则内核实现
 * 依赖: 仅 C++17 标准库
 */
#include "intl_board.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace intl {

/* =========================================================================
 *  Zobrist 键
 * =========================================================================
 *  固定种子 (splitmix64) -> 同一份程序两次运行键完全一致。这很重要:
 *  置换表/重复局面的键在"跨运行可复现"这件事上必须是确定的, 否则
 *  bench 读数不可比。
 *  键的布局: [棋子6种][颜色2][格子64] + 易位16 + 过路兵文件8 + 走子方1。
 */
static std::array<std::array<std::array<uint64_t, 64>, 2>, 6> g_psq;
static std::array<uint64_t, 16> g_castleKey;
static std::array<uint64_t, 8>  g_epKey;
static uint64_t g_sideKey = 0;
static bool g_zobristReady = false;

static uint64_t splitmix64(uint64_t &x)
{
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void initZobrist()
{
    if (g_zobristReady) {
        return;
    }
    uint64_t seed = 0x5EED1234FACE6789ull;   /* 固定种子, 不要改成随机 */
    for (int t = 0; t < 6; t++) {
        for (int c = 0; c < 2; c++) {
            for (int sq = 0; sq < 64; sq++) {
                g_psq[(size_t)t][(size_t)c][(size_t)sq] = splitmix64(seed);
            }
        }
    }
    for (int i = 0; i < 16; i++) {
        g_castleKey[(size_t)i] = splitmix64(seed);
    }
    for (int i = 0; i < 8; i++) {
        g_epKey[(size_t)i] = splitmix64(seed);
    }
    g_sideKey = splitmix64(seed);
    g_zobristReady = true;
}

/* 0x88 格子 -> 64 格扁平下标 (0 = a1) */
static inline int flatIndex(int sq) { return (sq >> 4) * 8 + (sq & 7); }

const int kPromotionTypes[4] = { QUEEN, ROOK, BISHOP, KNIGHT };

/* =========================================================================
 *  坐标/棋子字符
 * ========================================================================= */

Square parseSquareImpl(const std::string &s)
{
    if (s.size() < 2) {
        return kNoSquare;
    }
    const char f = (char)std::tolower((unsigned char)s[0]);
    const char r = s[1];
    if (f < 'a' || f > 'h' || r < '1' || r > '8') {
        return kNoSquare;
    }
    return makeSquare(f - 'a', r - '1');
}

Square parseSquare(const std::string &s)
{
    return parseSquareImpl(s);
}

std::string squareName(Square sq)
{
    if (!onBoard(sq)) {
        return "??";
    }
    std::string s;
    s += (char)('a' + fileOf(sq));
    s += (char)('1' + rankOf(sq));
    return s;
}

char pieceToChar(int piece)
{
    static const char kUpper[] = " PNBRQK";
    static const char kLower[] = " pnbrqk";
    const int t = typeOf(piece);
    if (t <= 0 || t > 6) {
        return '?';
    }
    return (colorOf(piece) == WHITE) ? kUpper[t] : kLower[t];
}

Piece charToPiece(char c)
{
    switch (c) {
    case 'P': return W_PAWN;   case 'p': return B_PAWN;
    case 'N': return W_KNIGHT; case 'n': return B_KNIGHT;
    case 'B': return W_BISHOP; case 'b': return B_BISHOP;
    case 'R': return W_ROOK;   case 'r': return B_ROOK;
    case 'Q': return W_QUEEN;  case 'q': return B_QUEEN;
    case 'K': return W_KING;   case 'k': return B_KING;
    default:  return NO_PIECE;
    }
}

std::string Move::toUci() const
{
    if (!valid()) {
        return "0000";
    }
    std::string s = squareName(from) + squareName(to);
    if (promote != NO_PIECE_TYPE) {
        static const char kPromo[] = " pnbrqk";
        int t = promote;
        if (t < 1 || t > 6) {
            t = QUEEN;
        }
        s += (char)std::tolower((unsigned char)kPromo[t]);
    }
    return s;
}

/* =========================================================================
 *  Board: 装载/导出
 * ========================================================================= */

Board::Board()
{
    initZobrist();
    reset();
}

void Board::clearBoard()
{
    m_squares.fill(NO_PIECE);
    m_side = WHITE;
    m_castling = 0;
    m_epSquare = kNoSquare;
    m_halfmove = 0;
    m_fullmove = 1;
    m_hash = 0;
    m_states.clear();
}

void Board::putPiece(Square sq, int piece)
{
    m_squares[(size_t)sq] = piece;
    if (piece != NO_PIECE) {
        m_hash ^= g_psq[(size_t)(typeOf(piece) - 1)][(size_t)(int)colorOf(piece)][(size_t)flatIndex(sq)];
    }
}

void Board::removePiece(Square sq)
{
    const int piece = m_squares[(size_t)sq];
    if (piece != NO_PIECE) {
        m_hash ^= g_psq[(size_t)(typeOf(piece) - 1)][(size_t)(int)colorOf(piece)][(size_t)flatIndex(sq)];
        m_squares[(size_t)sq] = NO_PIECE;
    }
}

void Board::addPiece(Square sq, int piece)
{
    m_squares[(size_t)sq] = piece;
    m_hash ^= g_psq[(size_t)(typeOf(piece) - 1)][(size_t)(int)colorOf(piece)][(size_t)flatIndex(sq)];
}

void Board::computeHash()
{
    uint64_t h = 0;
    for (int sq = 0; sq < 120; sq++) {
        const int p = m_squares[(size_t)sq];
        if (p != NO_PIECE) {
            h ^= g_psq[(size_t)(typeOf(p) - 1)][(size_t)(int)colorOf(p)][(size_t)flatIndex(sq)];
        }
    }
    h ^= g_castleKey[(size_t)(m_castling & 15)];
    if (m_epSquare != kNoSquare) {
        h ^= g_epKey[(size_t)(fileOf(m_epSquare) & 7)];
    }
    if (m_side == BLACK) {
        h ^= g_sideKey;
    }
    m_hash = h;
}

const std::string &Board::startFen()
{
    static const std::string kStart =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    return kStart;
}

void Board::reset()
{
    setFen(startFen());
}

bool Board::setFen(const std::string &fen)
{
    std::istringstream iss(fen);
    std::string placement, sideStr, castleStr, epStr;
    if (!(iss >> placement >> sideStr >> castleStr >> epStr)) {
        return false;
    }
    int halfmove = 0;
    int fullmove = 1;
    /* 后两项可选 (简化写法), 缺了就用默认值 */
    if (!(iss >> halfmove)) {
        halfmove = 0;
    }
    if (!(iss >> fullmove)) {
        fullmove = 1;
    }
    if (halfmove < 0) {
        halfmove = 0;
    }
    if (fullmove < 1) {
        fullmove = 1;
    }

    /* --- 行/列 --- */
    int rank = 7;
    int file = 0;
    std::array<int, 128> squares;
    squares.fill(NO_PIECE);
    bool ok = true;
    for (char c : placement) {
        if (c == '/') {
            if (file != 8 || rank == 0) {
                ok = false;
                break;
            }
            rank--;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += c - '0';
            if (file > 8) {
                ok = false;
                break;
            }
        } else {
            const Piece p = charToPiece(c);
            if (p == NO_PIECE || file >= 8) {
                ok = false;
                break;
            }
            squares[(size_t)makeSquare(file, rank)] = p;
            file++;
        }
    }
    if (!ok || rank != 0 || file != 8) {
        return false;
    }

    /* --- 走子方 --- */
    Color side;
    if (sideStr == "w") {
        side = WHITE;
    } else if (sideStr == "b") {
        side = BLACK;
    } else {
        return false;
    }

    /* --- 易位权 --- */
    int castle = 0;
    if (castleStr != "-") {
        for (char c : castleStr) {
            switch (c) {
            case 'K': castle |= CASTLE_WK; break;
            case 'Q': castle |= CASTLE_WQ; break;
            case 'k': castle |= CASTLE_BK; break;
            case 'q': castle |= CASTLE_BQ; break;
            default: return false;
            }
        }
    }

    /* --- 过路兵格 --- */
    int ep = kNoSquare;
    if (epStr != "-") {
        ep = parseSquareImpl(epStr);
        if (ep == kNoSquare || squares[(size_t)ep] != NO_PIECE) {
            return false;
        }
    }

    /* --- 王必须各一枚 (缺了就按非法 FEN 拒绝) --- */
    int whiteKings = 0, blackKings = 0;
    for (int sq = 0; sq < 128; sq++) {
        if (!onBoard(sq)) {
            continue;
        }
        if (squares[(size_t)sq] == W_KING) {
            whiteKings++;
        } else if (squares[(size_t)sq] == B_KING) {
            blackKings++;
        }
    }
    if (whiteKings != 1 || blackKings != 1) {
        return false;
    }

    m_squares = squares;
    m_side = side;
    m_castling = castle;
    m_epSquare = ep;
    m_halfmove = halfmove;
    m_fullmove = fullmove;
    m_states.clear();
    computeHash();
    return true;
}

std::string Board::fen() const
{
    std::string out;
    for (int rank = 7; rank >= 0; rank--) {
        int empty = 0;
        for (int file = 0; file < 8; file++) {
            const int p = m_squares[(size_t)makeSquare(file, rank)];
            if (p == NO_PIECE) {
                empty++;
            } else {
                if (empty > 0) {
                    out += (char)('0' + empty);
                    empty = 0;
                }
                out += pieceToChar(p);
            }
        }
        if (empty > 0) {
            out += (char)('0' + empty);
        }
        if (rank > 0) {
            out += '/';
        }
    }
    out += (m_side == WHITE) ? " w " : " b ";
    if (m_castling == 0) {
        out += "-";
    } else {
        if (m_castling & CASTLE_WK) out += 'K';
        if (m_castling & CASTLE_WQ) out += 'Q';
        if (m_castling & CASTLE_BK) out += 'k';
        if (m_castling & CASTLE_BQ) out += 'q';
    }
    out += ' ';
    out += (m_epSquare == kNoSquare) ? std::string("-") : squareName(m_epSquare);
    out += ' ';
    out += std::to_string(m_halfmove);
    out += ' ';
    out += std::to_string(m_fullmove);
    return out;
}

/* =========================================================================
 *  攻击判定
 * ========================================================================= */

static const int kKnightOffsets[8] = { 33, 31, 18, 14, -33, -31, -18, -14 };
static const int kKingOffsets[8]   = { 17, 16, 15, 1, -1, -15, -16, -17 };
static const int kBishopDirs[4]    = { 17, 15, -17, -15 };
static const int kRookDirs[4]      = { 16, 1, -16, -1 };

int Board::findKing(Color c) const
{
    const int king = makePiece(c, KING);
    for (int sq = 0; sq < 120; sq++) {
        if (m_squares[(size_t)sq] == king) {
            return sq;
        }
    }
    return kNoSquare;
}

Square Board::kingSquare(Color c) const
{
    return findKing(c);
}

bool Board::attacked(Square sq, Color by) const
{
    if (!onBoard(sq)) {
        return false;
    }
    const int pawn = makePiece(by, PAWN);
    const int knight = makePiece(by, KNIGHT);
    const int bishop = makePiece(by, BISHOP);
    const int rook = makePiece(by, ROOK);
    const int queen = makePiece(by, QUEEN);
    const int king = makePiece(by, KING);

    /* 兵: 白兵在 sq 的"下一行"朝上吃, 所以攻 sq 的白兵在 sq-17 / sq-15;
     * 黑兵朝下吃, 在 sq+17 / sq+15。(与 generatePseudo 里的 capL/capR 对称。) */
    if (by == WHITE) {
        if (onBoard(sq - 17) && m_squares[(size_t)(sq - 17)] == pawn) return true;
        if (onBoard(sq - 15) && m_squares[(size_t)(sq - 15)] == pawn) return true;
    } else {
        if (onBoard(sq + 17) && m_squares[(size_t)(sq + 17)] == pawn) return true;
        if (onBoard(sq + 15) && m_squares[(size_t)(sq + 15)] == pawn) return true;
    }
    for (int k = 0; k < 8; k++) {
        const int t = sq + kKnightOffsets[k];
        if (onBoard(t) && m_squares[(size_t)t] == knight) return true;
    }
    for (int k = 0; k < 8; k++) {
        const int t = sq + kKingOffsets[k];
        if (onBoard(t) && m_squares[(size_t)t] == king) return true;
    }
    for (int d = 0; d < 4; d++) {
        int t = sq + kBishopDirs[d];
        while (onBoard(t)) {
            const int p = m_squares[(size_t)t];
            if (p != NO_PIECE) {
                if (p == bishop || p == queen) return true;
                break;
            }
            t += kBishopDirs[d];
        }
    }
    for (int d = 0; d < 4; d++) {
        int t = sq + kRookDirs[d];
        while (onBoard(t)) {
            const int p = m_squares[(size_t)t];
            if (p != NO_PIECE) {
                if (p == rook || p == queen) return true;
                break;
            }
            t += kRookDirs[d];
        }
    }
    return false;
}

bool Board::inCheck(Color c) const
{
    const int k = findKing(c);
    if (k == kNoSquare) {
        return false;   /* 没有王 (测试局面) 按"不被将"处理 */
    }
    return attacked(k, opposite(c));
}

/* =========================================================================
 *  走法生成
 * ========================================================================= */

void Board::generatePseudo(std::vector<Move> &out) const
{
    const Color us = m_side;
    const Color them = opposite(us);

    const int pawnDir = (us == WHITE) ? 16 : -16;
    const int pawnStartRank = (us == WHITE) ? 1 : 6;
    /* 白兵朝 rank 7 推进 (底线 "8" 线), 黑兵朝 rank 0 推进 (底线 "1" 线) */
    const int pawnPromoRank = (us == WHITE) ? 7 : 0;
    /* 兵的斜吃方向: 白 +15/+17, 黑 -15/-17 (与 attacked 里的对称) */
    const int capL = (us == WHITE) ? 17 : -17;
    const int capR = (us == WHITE) ? 15 : -15;

    for (int sq = 0; sq < 120; sq++) {
        const int p = m_squares[(size_t)sq];
        if (p == NO_PIECE || colorOf(p) != us) {
            continue;
        }
        const int t = typeOf(p);

        if (t == PAWN) {
            const int one = sq + pawnDir;
            if (onBoard(one) && m_squares[(size_t)one] == NO_PIECE) {
                if (rankOf(one) == pawnPromoRank) {   /* 走到对方底线: 升变 */
                    for (int k = 0; k < 4; k++) {
                        Move m;
                        m.from = sq;
                        m.to = one;
                        m.promote = kPromotionTypes[k];
                        m.flags = MF_PROMOTION;
                        out.push_back(m);
                    }
                } else {
                    Move m;
                    m.from = sq;
                    m.to = one;
                    out.push_back(m);
                    if (rankOf(sq) == pawnStartRank) {
                        const int two = sq + 2 * pawnDir;
                        if (onBoard(two) && m_squares[(size_t)two] == NO_PIECE) {
                            Move m2;
                            m2.from = sq;
                            m2.to = two;
                            m2.flags = MF_DOUBLE_PAWN;
                            out.push_back(m2);
                        }
                    }
                }
            }
            for (int d = 0; d < 2; d++) {
                const int dir = (d == 0) ? capL : capR;
                const int cap = sq + dir;
                if (!onBoard(cap)) {
                    continue;
                }
                const int target = m_squares[(size_t)cap];
                if (target != NO_PIECE && colorOf(target) == them) {
                    if (rankOf(cap) == pawnPromoRank) {
                        for (int k = 0; k < 4; k++) {
                            Move m;
                            m.from = sq;
                            m.to = cap;
                            m.promote = kPromotionTypes[k];
                            m.flags = MF_PROMOTION;
                            out.push_back(m);
                        }
                    } else {
                        Move m;
                        m.from = sq;
                        m.to = cap;
                        out.push_back(m);
                    }
                } else if (target == NO_PIECE && cap == m_epSquare) {
                    Move m;
                    m.from = sq;
                    m.to = cap;
                    m.flags = MF_EN_PASSANT;
                    out.push_back(m);
                }
            }
        } else if (t == KNIGHT) {
            for (int k = 0; k < 8; k++) {
                const int to = sq + kKnightOffsets[k];
                if (!onBoard(to)) {
                    continue;
                }
                const int target = m_squares[(size_t)to];
                if (target == NO_PIECE || colorOf(target) == them) {
                    Move m;
                    m.from = sq;
                    m.to = to;
                    out.push_back(m);
                }
            }
        } else if (t == KING) {
            for (int k = 0; k < 8; k++) {
                const int to = sq + kKingOffsets[k];
                if (!onBoard(to)) {
                    continue;
                }
                const int target = m_squares[(size_t)to];
                if (target == NO_PIECE || colorOf(target) == them) {
                    Move m;
                    m.from = sq;
                    m.to = to;
                    out.push_back(m);
                }
            }
        } else {
            /* 滑行子: 象/车/后 */
            const int *dirs = nullptr;
            int ndirs = 0;
            if (t == BISHOP) {
                dirs = kBishopDirs;
                ndirs = 4;
            } else if (t == ROOK) {
                dirs = kRookDirs;
                ndirs = 4;
            } else { /* QUEEN */
                dirs = kKingOffsets;
                ndirs = 8;
            }
            for (int d = 0; d < ndirs; d++) {
                int to = sq;
                for (;;) {
                    to += dirs[d];
                    if (!onBoard(to)) {
                        break;
                    }
                    const int target = m_squares[(size_t)to];
                    if (target == NO_PIECE) {
                        Move m;
                        m.from = sq;
                        m.to = to;
                        out.push_back(m);
                    } else {
                        if (colorOf(target) == them) {
                            Move m;
                            m.from = sq;
                            m.to = to;
                            out.push_back(m);
                        }
                        break;
                    }
                }
            }
        }
    }

    /* --- 王车易位 (规则: 王不正在被将, 经过格与目标格不能被攻击, 中间必须空) --- */
    if (us == WHITE) {
        if ((m_castling & CASTLE_WK) &&
            m_squares[(size_t)kSqE1] == W_KING &&
            m_squares[(size_t)kSqG1] == NO_PIECE &&
            m_squares[(size_t)kSqF1] == NO_PIECE &&
            m_squares[(size_t)kSqH1] == W_ROOK &&
            !attacked(kSqE1, them) && !attacked(kSqF1, them) && !attacked(kSqG1, them)) {
            Move m;
            m.from = kSqE1;
            m.to = kSqG1;
            m.flags = MF_CASTLE_K;
            out.push_back(m);
        }
        if ((m_castling & CASTLE_WQ) &&
            m_squares[(size_t)kSqE1] == W_KING &&
            m_squares[(size_t)kSqD1] == NO_PIECE &&
            m_squares[(size_t)kSqC1] == NO_PIECE &&
            m_squares[(size_t)kSqB1] == NO_PIECE &&
            m_squares[(size_t)kSqA1] == W_ROOK &&
            !attacked(kSqE1, them) && !attacked(kSqD1, them) && !attacked(kSqC1, them)) {
            Move m;
            m.from = kSqE1;
            m.to = kSqC1;
            m.flags = MF_CASTLE_Q;
            out.push_back(m);
        }
    } else {
        if ((m_castling & CASTLE_BK) &&
            m_squares[(size_t)kSqE8] == B_KING &&
            m_squares[(size_t)kSqG8] == NO_PIECE &&
            m_squares[(size_t)kSqF8] == NO_PIECE &&
            m_squares[(size_t)kSqH8] == B_ROOK &&
            !attacked(kSqE8, them) && !attacked(kSqF8, them) && !attacked(kSqG8, them)) {
            Move m;
            m.from = kSqE8;
            m.to = kSqG8;
            m.flags = MF_CASTLE_K;
            out.push_back(m);
        }
        if ((m_castling & CASTLE_BQ) &&
            m_squares[(size_t)kSqE8] == B_KING &&
            m_squares[(size_t)kSqD8] == NO_PIECE &&
            m_squares[(size_t)kSqC8] == NO_PIECE &&
            m_squares[(size_t)kSqB8] == NO_PIECE &&
            m_squares[(size_t)kSqA8] == B_ROOK &&
            !attacked(kSqE8, them) && !attacked(kSqD8, them) && !attacked(kSqC8, them)) {
            Move m;
            m.from = kSqE8;
            m.to = kSqC8;
            m.flags = MF_CASTLE_Q;
            out.push_back(m);
        }
    }
}

void Board::generateLegal(std::vector<Move> &out) const
{
    out.clear();
    std::vector<Move> pseudo;
    pseudo.reserve(64);
    generatePseudo(pseudo);
    /* 注意: 必须用 copy (它带 captured) 去 unmake —— 原始 m 的 captured 还是
     * NO_PIECE, 用它撤销会把被吃的子吞掉。 */
    for (const Move &m : pseudo) {
        Board &self = const_cast<Board &>(*this);
        Move copy = m;
        self.makeMove(copy);
        const bool ok = !self.inCheck(opposite(self.m_side));
        self.unmakeMove(copy);
        if (ok) {
            out.push_back(m);
        }
    }
}

bool Board::isLegal(const Move &m) const
{
    if (!m.valid() || !onBoard(m.from) || !onBoard(m.to)) {
        return false;
    }
    Board &self = const_cast<Board &>(*this);
    Move copy = m;
    self.makeMove(copy);
    const bool ok = !self.inCheck(opposite(self.m_side));
    self.unmakeMove(copy);
    return ok;
}

/* =========================================================================
 *  落子/撤销
 * ========================================================================= */

/* 把易位权里"从 sq 走掉的子"与"被吃子所在格"涉及的位清掉 */
static void clearCastlingRightsFor(int &castle, Square sq)
{
    switch (sq) {
    case kSqA1: castle &= ~Board::CASTLE_WQ; break;
    case kSqH1: castle &= ~Board::CASTLE_WK; break;
    case kSqE1: castle &= ~(Board::CASTLE_WK | Board::CASTLE_WQ); break;
    case kSqA8: castle &= ~Board::CASTLE_BQ; break;
    case kSqH8: castle &= ~Board::CASTLE_BK; break;
    case kSqE8: castle &= ~(Board::CASTLE_BK | Board::CASTLE_BQ); break;
    default: break;
    }
}

void Board::makeMove(Move &m)
{
    StateInfo st;
    st.castling = m_castling;
    st.epSquare = m_epSquare;
    st.halfmove = m_halfmove;
    st.captured = NO_PIECE;
    st.capturedSq = kNoSquare;

    /* 旧状态从哈希里摘掉 */
    m_hash ^= g_castleKey[(size_t)(m_castling & 15)];
    if (m_epSquare != kNoSquare) {
        m_hash ^= g_epKey[(size_t)(fileOf(m_epSquare) & 7)];
    }
    m_epSquare = kNoSquare;

    const int moving = m_squares[(size_t)m.from];
    const bool isPawn = (typeOf(moving) == PAWN);

    if ((m.flags & MF_CASTLE_K) || (m.flags & MF_CASTLE_Q)) {
        const bool whiteSide = (m.from == kSqE1);
        const int king = moving;
        const int rookPiece = whiteSide ? W_ROOK : B_ROOK;
        if (m.flags & MF_CASTLE_K) {
            removePiece(m.from);
            removePiece(whiteSide ? kSqH1 : kSqH8);
            addPiece(m.to, king);
            addPiece(whiteSide ? kSqF1 : kSqF8, rookPiece);
        } else {
            removePiece(m.from);
            removePiece(whiteSide ? kSqA1 : kSqA8);
            addPiece(m.to, king);
            addPiece(whiteSide ? kSqD1 : kSqD8, rookPiece);
        }
        clearCastlingRightsFor(m_castling, m.from);
        m_halfmove++;
    } else if (m.flags & MF_EN_PASSANT) {
        /* 目标格是空的, 被吃的兵在 to 的"出发侧" */
        const int capSq = (m_side == WHITE) ? m.to - 16 : m.to + 16;
        st.captured = m_squares[(size_t)capSq];
        st.capturedSq = capSq;
        m.captured = st.captured;
        removePiece(capSq);
        removePiece(m.from);
        addPiece(m.to, moving);
        clearCastlingRightsFor(m_castling, m.from);
        m_halfmove = 0;
    } else {
        const int target = m_squares[(size_t)m.to];
        if (target != NO_PIECE) {
            st.captured = target;
            st.capturedSq = m.to;
            m.captured = target;
            removePiece(m.to);
        }
        removePiece(m.from);
        if (m.flags & MF_PROMOTION) {
            addPiece(m.to, makePiece(colorOf(moving), m.promote));
        } else {
            addPiece(m.to, moving);
        }
        clearCastlingRightsFor(m_castling, m.from);
        clearCastlingRightsFor(m_castling, m.to);
        m_halfmove = (isPawn || st.captured != NO_PIECE) ? 0 : (m_halfmove + 1);
    }

    /* --- 兵走两格 (黑兵从 rank 7 "6" 一线朝 rank 0 "1" 一线推进) --- */
    if (isPawn && std::abs(m.to - m.from) == 32) {
        m.flags |= MF_DOUBLE_PAWN;
        m_epSquare = (m.from + m.to) / 2;
    }

    if (m_side == BLACK) {
        m_fullmove++;
    }
    m_side = opposite(m_side);

    /* 新状态并进哈希 */
    m_hash ^= g_castleKey[(size_t)(m_castling & 15)];
    if (m_epSquare != kNoSquare) {
        m_hash ^= g_epKey[(size_t)(fileOf(m_epSquare) & 7)];
    }
    /* 走子方每手必翻号 => 侧键每手必翻转一次 (等价于无条件 XOR)。
     * 这里曾经写成"只在**新**方为黑时 XOR", 于是黑方走完后(黑→白)旧的黑方键
     * 没有摘掉: 增量哈希与 computeHash() 从第 2 个 ply 起就不一致 (实测
     * ply2 增量=61d67c78dc125515 / 重算=4ec6332334faa8fa, 差正好是 g_sideKey)。
     * 之前没被发现, 是因为 unmakeMove 里做了一次完整重算把它盖住了 ——
     * 但重复局面判定读的是 push 进历史的那个值, 于是三次重复永远判定不出来。 */
    m_hash ^= g_sideKey;
    m_states.push_back(st);
}

void Board::unmakeMove(const Move &m)
{
    if (m_states.empty()) {
        return;
    }
    const StateInfo st = m_states.back();
    m_states.pop_back();

    /* 轮到走子方复位 */
    m_side = opposite(m_side);

    if ((m.flags & MF_CASTLE_K) || (m.flags & MF_CASTLE_Q)) {
        const bool whiteSide = (m.from == kSqE1);
        const int king = m_squares[(size_t)m.to];
        const int rookPiece = whiteSide ? W_ROOK : B_ROOK;
        if (m.flags & MF_CASTLE_K) {
            removePiece(m.to);
            removePiece(whiteSide ? kSqF1 : kSqF8);
            addPiece(m.from, king);
            addPiece(whiteSide ? kSqH1 : kSqH8, rookPiece);
        } else {
            removePiece(m.to);
            removePiece(whiteSide ? kSqD1 : kSqD8);
            addPiece(m.from, king);
            addPiece(whiteSide ? kSqA1 : kSqA8, rookPiece);
        }
    } else {
        const int moving = m_squares[(size_t)m.to];
        removePiece(m.to);
        if (m.flags & MF_PROMOTION) {
            addPiece(m.from, makePiece(m_side, PAWN));   /* m_side 已复位 = 走子方 */
        } else {
            addPiece(m.from, moving);
        }
        if (st.captured != NO_PIECE) {
            addPiece(st.capturedSq, st.captured);
        }
    }

    m_castling = st.castling;
    m_epSquare = st.epSquare;
    m_halfmove = st.halfmove;
    if (m_side == BLACK) {
        m_fullmove--;
    }
    if (m_fullmove < 1) {
        m_fullmove = 1;
    }
    /*
     * 哈希还原用**整盘重算**而不是 XOR 自逆。
     *
     * 这件事踩过一次, 教训值得留在这里: 原先的写法是"按 st.castling / st.epSquare
     * 再 XOR 一遍"。它只在 makeMove 与 unmakeMove 对同一组键**完全对称**时才成立,
     * 而清理易位权那一句 (`clearCastlingRightsFor(m.to)`) 在"目标格不是王/车起
     * 点"时是空操作 —— 于是 make 侧的哈希与 unmake 侧 XOR 的键不一致, 撤销之后
     * 哈希就被永久带偏。症状极阴险: **棋盘的 FEN 一字不差, 只有哈希错了**,
     * 而且只在特定的格子组合上出现 (实测 e1-e2 / e1-f1 错、e1-d1 / e1-d2 对)。
     * 搜索/置换表/重复局面全都依赖这个哈希, 所以这里宁可多花 64 次读:
     * 正确性优先, 而且它和 makeMove 共用同一个 computeHash(), 不可能再漂移。
     */
    computeHash();
}

/* =========================================================================
 *  终局判定
 * ========================================================================= */

bool Board::hasLegalMoves() const
{
    std::vector<Move> pseudo;
    pseudo.reserve(64);
    generatePseudo(pseudo);
    for (const Move &m : pseudo) {
        Board &self = const_cast<Board &>(*this);
        Move copy = m;
        self.makeMove(copy);
        const bool ok = !self.inCheck(opposite(self.m_side));
        self.unmakeMove(copy);
        if (ok) {
            return true;
        }
    }
    return false;
}

bool Board::isCheckmate() const
{
    return inCheck(m_side) && !hasLegalMoves();
}

bool Board::isStalemate() const
{
    return !inCheck(m_side) && !hasLegalMoves();
}

bool Board::insufficientMaterial() const
{
    int whiteMinors = 0, blackMinors = 0;
    int whiteBishops = 0, blackBishops = 0;
    int whiteBishopColor = -1, blackBishopColor = -1;  /* 象所在格颜色 (0/1) */

    for (int sq = 0; sq < 120; sq++) {
        const int p = m_squares[(size_t)sq];
        if (p == NO_PIECE) {
            continue;
        }
        const int t = typeOf(p);
        const bool isWhite = colorOf(p) == WHITE;
        if (t == PAWN || t == ROOK || t == QUEEN) {
            return false;   /* 有兵/车/后 -> 默认还有杀法 */
        }
        if (t == BISHOP) {
            const int color = (fileOf(sq) + rankOf(sq)) & 1;
            if (isWhite) {
                whiteBishops++;
                whiteBishopColor = color;
            } else {
                blackBishops++;
                blackBishopColor = color;
            }
        } else if (t == KNIGHT) {
            if (isWhite) whiteMinors++;
            else blackMinors++;
        }
    }

    const int whiteMinorTotal = whiteMinors + whiteBishops;
    const int blackMinorTotal = blackMinors + blackBishops;

    /* K vs K */
    if (whiteMinorTotal == 0 && blackMinorTotal == 0) {
        return true;
    }
    /* K+minor vs K */
    if (whiteMinorTotal <= 1 && blackMinorTotal == 0) {
        return true;
    }
    if (blackMinorTotal <= 1 && whiteMinorTotal == 0) {
        return true;
    }
    /* K+B vs K+B, 双方象同色格 */
    if (whiteMinors == 0 && blackMinors == 0 &&
        whiteBishops == 1 && blackBishops == 1 &&
        whiteBishopColor == blackBishopColor) {
        return true;
    }
    return false;
}

Board::DrawReason Board::drawReason() const
{
    if (insufficientMaterial()) {
        return DRAW_INSUFFICIENT;
    }
    if (m_halfmove >= 100) {
        return DRAW_FIFTY_MOVE;
    }
    return NOT_DRAW;
}

Board::Result Board::result(DrawReason *why) const
{
    if (why) {
        *why = NOT_DRAW;
    }
    if (!hasLegalMoves()) {
        if (inCheck(m_side)) {
            return (m_side == WHITE) ? BLACK_WIN : WHITE_WIN;
        }
        if (why) {
            *why = DRAW_STALEMATE;
        }
        return DRAW;
    }
    const DrawReason dr = drawReason();
    if (dr != NOT_DRAW) {
        if (why) {
            *why = dr;
        }
        return DRAW;
    }
    return ONGOING;
}

int Board::repetitionCount(const std::vector<uint64_t> &recent) const
{
    /* recent 是"按时间 push 的哈希历史", 尾部是最新 (含当前局面)。
     * 只看最近 halfmoveClock 个半回合内的局面 —— 更早的重复不可能形成
     * 三次重复 (其间有吃子/兵动, 局面已被打断)。 */
    if (recent.empty()) {
        return 1;
    }
    const int maxBack = std::min<int>(m_halfmove, (int)recent.size() - 1);
    int count = 0;
    for (int i = 0; i <= maxBack; i++) {
        if (recent[recent.size() - 1 - (size_t)i] == m_hash) {
            count++;
        }
    }
    return count == 0 ? 1 : count;
}

/* =========================================================================
 *  调试/测试
 * ========================================================================= */

uint64_t Board::perft(int depth)
{
    if (depth <= 0) {
        return 1;
    }
    std::vector<Move> pseudo;
    pseudo.reserve(64);
    generatePseudo(pseudo);
    uint64_t nodes = 0;
    for (Move &m : pseudo) {
        makeMove(m);
        const bool legal = !inCheck(opposite(m_side));
        if (legal) {
            nodes += perft(depth - 1);
        }
        unmakeMove(m);
    }
    return nodes;
}

bool Board::moveGivesCheck(Move m)
{
    Board &self = *this;
    Move copy = m;
    const Color mover = self.m_side;
    self.makeMove(copy);
    const bool check = self.inCheck(opposite(mover));
    self.unmakeMove(copy);
    return check;
}

/* =========================================================================
 *  走法排序分值 (搜索用; 只影响效率, 不影响正确性)
 * ========================================================================= */

int moveScoreForOrdering(const Board &b, const Move &m)
{
    if (m.flags & MF_PROMOTION) {
        return 90000 + m.promote;
    }
    const int victim = b.pieceAt(m.to);
    if (victim != NO_PIECE) {
        const int attacker = b.pieceAt(m.from);
        static const int kVal[7] = { 0, 100, 320, 330, 500, 900, 20000 };
        return 10000 + kVal[typeOf(victim)] * 10 - kVal[typeOf(attacker)];
    }
    return 0;
}

} // namespace intl
