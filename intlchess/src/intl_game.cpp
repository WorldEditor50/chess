/*
 * intl_game.cpp - 对局控制层实现
 */
#include "intl_game.h"

namespace intl {

IntlGame::IntlGame()
{
    initZobrist();
    m_history.push_back(m_board.hash());
}

void IntlGame::setPlayers(PlayerBase *white, PlayerBase *black)
{
    m_white = white;
    m_black = black;
}

PlayerBase *IntlGame::playerToMove() const
{
    return m_board.sideToMove() == WHITE ? m_white : m_black;
}

bool IntlGame::play(Move m)
{
    if (!m.valid()) {
        return false;
    }
    if (!m_board.isLegal(m)) {
        return false;
    }
    m_history.push_back(m_board.hash());
    m_board.makeMove(m);
    m_moves.push_back(m);
    return true;
}

bool IntlGame::undo(int plies)
{
    int done = 0;
    for (int i = 0; i < plies && !m_moves.empty(); i++) {
        const Move m = m_moves.back();
        m_moves.pop_back();
        m_board.unmakeMove(m);
        if (!m_history.empty()) {
            m_history.pop_back();
        }
        done++;
        (void)done;
    }
    return done > 0;
}

bool IntlGame::undoForSide(Color c)
{
    if (m_moves.empty()) {
        return false;
    }
    /* 当前轮到 c: 上一步就是 c 自己的, 退一步即可; 否则连退两步 (对手的应手 + 自己) */
    const bool currentIsC = (m_board.sideToMove() == c);
    return undo(currentIsC ? 1 : 2);
}

Board::Result IntlGame::result(Board::DrawReason *why) const
{
    /* 先按规则判 (将杀/困毙/子力不足/50 回合), 再补三次重复 */
    Board::DrawReason dr = Board::NOT_DRAW;
    const Board::Result r = m_board.result(&dr);
    if (r != Board::ONGOING) {
        if (why) {
            *why = dr;
        }
        return r;
    }
    if (m_board.repetitionCount(historyWithCurrent()) >= 3) {
        if (why) {
            *why = Board::DRAW_THREEFOLD;
        }
        return Board::DRAW;
    }
    if (why) {
        *why = Board::NOT_DRAW;
    }
    return Board::ONGOING;
}

std::string IntlGame::moveListSan() const
{
    std::string out;
    Board scratch;
    scratch.setFen(Board::startFen());
    int moveNo = 1;
    for (size_t i = 0; i < m_moves.size(); i++) {
        /* 用逐步重放的棋盘算 SAN (SAN 依赖当时的合法走法集合) */
        if ((i & 1) == 0) {
            if (i > 0) {
                out += ' ';
            }
            out += std::to_string(moveNo);
            out += ". ";
        } else {
            out += ' ';
        }
        out += moveToSan(scratch, m_moves[i]);
        Move copy = m_moves[i];
        scratch.makeMove(copy);
        if ((i & 1) == 1) {
            moveNo++;
        }
    }
    return out;
}

std::string IntlGame::moveListCoord() const
{
    return movesToCoordList(m_moves);
}

const std::vector<uint64_t> &IntlGame::historyWithCurrent() const
{
    m_scratch = m_history;
    if (m_scratch.empty() || m_scratch.back() != m_board.hash()) {
        m_scratch.push_back(m_board.hash());
    }
    return m_scratch;
}

bool IntlGame::setFen(const std::string &fen)
{
    if (!m_board.setFen(fen)) {
        return false;
    }
    m_moves.clear();
    m_history.clear();
    m_history.push_back(m_board.hash());
    return true;
}

void IntlGame::reset()
{
    m_board.reset();
    m_moves.clear();
    m_history.clear();
    m_history.push_back(m_board.hash());
}

std::string drawReasonText(Board::DrawReason why)
{
    switch (why) {
    case Board::DRAW_STALEMATE:    return "困毙 (无合法走法且未被将军)";
    case Board::DRAW_FIFTY_MOVE:   return "50 回合规则 (100 半回合无吃子无兵动)";
    case Board::DRAW_THREEFOLD:    return "三次重复局面";
    case Board::DRAW_INSUFFICIENT: return "子力不足 (无法将杀)";
    default:                       return "非和棋";
    }
}

std::string resultText(Board::Result r, Board::DrawReason why)
{
    switch (r) {
    case Board::WHITE_WIN: return "白方胜";
    case Board::BLACK_WIN: return "黑方胜";
    case Board::DRAW:      return "和棋 — " + drawReasonText(why);
    default:               return "对局进行中";
    }
}

} // namespace intl
