/*
 * intl_notation.cpp - 走法记谱与解析
 */
#include "intl_notation.h"

#include <cctype>
#include <sstream>

namespace intl {

static std::string lowerCopy(const std::string &s)
{
    std::string out = s;
    for (char &c : out) {
        c = (char)std::tolower((unsigned char)c);
    }
    return out;
}

static std::string trim(const std::string &s)
{
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) {
        b++;
    }
    while (e > b && std::isspace((unsigned char)s[e - 1])) {
        e--;
    }
    return s.substr(b, e - b);
}

/* "e8=Q" 里的升变字母 -> 棋子类型 */
static int promotionTypeFromChar(char c)
{
    switch (std::tolower((unsigned char)c)) {
    case 'q': return QUEEN;
    case 'r': return ROOK;
    case 'b': return BISHOP;
    case 'n': return KNIGHT;
    default:  return NO_PIECE_TYPE;
    }
}

std::string moveToSan(Board &board, const Move &m)
{
    if (!m.valid()) {
        return "0000";
    }
    std::vector<Move> legal;
    board.generateLegal(legal);

    std::string san;
    const int piece = board.pieceAt(m.from);

    if (m.flags & MF_CASTLE_K) {
        san = "O-O";
    } else if (m.flags & MF_CASTLE_Q) {
        san = "O-O-O";
    } else if (typeOf(piece) == PAWN) {
        const bool capture = m.flags & MF_EN_PASSANT ? true : board.pieceAt(m.to) != NO_PIECE;
        if (capture) {
            san += (char)('a' + fileOf(m.from));
            san += 'x';
        }
        san += squareName(m.to);
        if (m.promote != NO_PIECE_TYPE) {
            san += '=';
            san += pieceToChar(makePiece(WHITE, m.promote));
        }
    } else {
        static const char kLetters[] = " PNBRQK";
        san += kLetters[typeOf(piece)];

        /* 消歧: 有多少个同类型棋子也能走到 m.to (且不等于这一手本身) */
        bool sameFile = false, sameRank = false, ambiguous = false;
        for (const Move &o : legal) {
            if (o.to != m.to) {
                continue;
            }
            if (o.from == m.from) {
                continue;
            }
            if (typeOf(board.pieceAt(o.from)) != typeOf(piece)) {
                continue;
            }
            ambiguous = true;
            if (fileOf(o.from) == fileOf(m.from)) {
                sameFile = true;
            }
            if (rankOf(o.from) == rankOf(m.from)) {
                sameRank = true;
            }
        }
        if (ambiguous) {
            if (!sameFile) {
                san += (char)('a' + fileOf(m.from));
            } else if (!sameRank) {
                san += (char)('1' + rankOf(m.from));
            } else {
                san += squareName(m.from);
            }
        }
        if (board.pieceAt(m.to) != NO_PIECE) {
            san += 'x';
        }
        san += squareName(m.to);
    }

    /* 将军/将杀后缀: 在副本上走完判断, 不改原局面 */
    {
        Board copy = board;
        Move c = m;
        copy.makeMove(c);
        Board::DrawReason why = Board::NOT_DRAW;
        if (copy.inCheck(copy.sideToMove())) {
            if (copy.result(&why) == Board::ONGOING || copy.isCheckmate()) {
                san += copy.hasLegalMoves() ? '+' : '#';
            } else {
                san += '+';
            }
        }
    }
    return san;
}

std::string legalMovesToSan(Board &board)
{
    std::vector<Move> legal;
    board.generateLegal(legal);
    std::string out;
    for (size_t i = 0; i < legal.size(); i++) {
        out += moveToSan(board, legal[i]);
        out += " (";
        out += legal[i].toUci();
        out += ')';
        if (i + 1 < legal.size()) {
            out += '\n';
        }
    }
    return out;
}

std::string movesToCoordList(const std::vector<Move> &moves)
{
    std::string out;
    int moveNo = 1;
    for (size_t i = 0; i < moves.size(); i++) {
        if ((i & 1) == 0) {
            if (i > 0) {
                out += ' ';
            }
            out += std::to_string(moveNo);
            out += ". ";
        } else {
            out += ' ';
        }
        out += moves[i].toUci();
        if ((i & 1) == 1) {
            moveNo++;
        }
    }
    return out;
}

Move parseMove(const std::string &raw, Board &board)
{
    const std::string text = trim(raw);
    if (text.empty()) {
        return Move();
    }
    std::vector<Move> legal;
    board.generateLegal(legal);
    if (legal.empty()) {
        return Move();
    }

    /* --- 直接比较 SAN (忽略大小写与尾部的 +/#/!) --- */
    std::string sanKey = text;
    while (!sanKey.empty()) {
        const char last = sanKey.back();
        if (last == '+' || last == '#' || last == '!') {
            sanKey.pop_back();
        } else {
            break;
        }
    }
    for (const Move &m : legal) {
        std::string s = moveToSan(board, m);
        while (!s.empty() && (s.back() == '+' || s.back() == '#')) {
            s.pop_back();
        }
        if (sanEquals(s, sanKey)) {
            return m;
        }
    }

    /* --- 坐标式: e2e4 / e2-e4 / e7e8q / e1g1 --- */
    std::string compact;
    for (char c : text) {
        if (!std::isspace((unsigned char)c) && c != '-') {
            compact += c;
        }
    }
    if (compact.size() == 4 || compact.size() == 5) {
        const Square from = parseSquareImpl(compact.substr(0, 2));
        const Square to = parseSquareImpl(compact.substr(2, 2));
        if (from != kNoSquare && to != kNoSquare) {
            int promo = NO_PIECE_TYPE;
            if (compact.size() == 5) {
                promo = promotionTypeFromChar(compact[4]);
            }
            for (const Move &m : legal) {
                if (m.from != from || m.to != to) {
                    continue;
                }
                if (promo != NO_PIECE_TYPE && m.promote != promo) {
                    continue;
                }
                return m;
            }
        }
    }

    /* --- 宽松 SAN: 允许 "Nf3" 在大小写/空格上有点出入 (tokens 拼接) --- */
    return Move();
}

bool sanEquals(const std::string &a, const std::string &b)
{
    return lowerCopy(trim(a)) == lowerCopy(trim(b));
}

} // namespace intl
