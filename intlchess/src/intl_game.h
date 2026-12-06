#ifndef INTL_GAME_H
#define INTL_GAME_H

/*
 * ============================================================================
 *  intl_game.h - 对局控制层 (棋盘 + 历史 + 双方 + 终局)
 * ============================================================================
 *
 *  "一局棋"这件事只在这里实现一次: 推进/悔棋/重复局面哈希/终局判定/回合号。
 *  控制台界面 (intl_console_main.cpp) 与 GUI (intl_gui.cpp) 都只是它的前端 ——
 *  这样两个界面不会各长出一套"悔棋怎么回退""和棋怎么算"的规则。
 *
 *  历史维护的契约 (很重要, 错一步三次重复就不准):
 *    * m_history 每个元素 = "某一手开始时" 的局面哈希;
 *    * 每走一手, 先把**走之前**的哈希 push 进去, 再 makeMove;
 *    * 悔棋时 unmakeMove 之后再 pop。
 *  于是 m_history.back() 恒为"当前局面为什么还没进去"的那一步的起点,
 *  而 repetitionCount() 需要"含当前局面在内"的历史, 由 historyWithCurrent() 拼。
 */

#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_notation.h"
#include "intl_players.h"

namespace intl {

class IntlGame
{
public:
    IntlGame();

    /* 两侧玩家 (不拥有所有权) */
    void setPlayers(PlayerBase *white, PlayerBase *black);
    PlayerBase *whitePlayer() const { return m_white; }
    PlayerBase *blackPlayer() const { return m_black; }

    const Board &board() const { return m_board; }
    Board &board() { return m_board; }

    /* 走这一手 (必须在 m_board.sideToMove() 的回合调用), 返回 false 表示非法 */
    bool play(Move m);

    /* 悔棋: 回退到"上一个人走棋之前"。人机对弈里退两步, 机机退一步。 */
    bool undo(int plies = 1);

    /* 悔棋到"轮到某一方"的状态: 若当前不是该方走, 先退一步自己那一手 */
    bool undoForSide(Color c);

    /* 当前局面下该谁走 */
    PlayerBase *playerToMove() const;

    /* 终局判定: ONGOING 表示还要下; 同时写回和棋原因 */
    Board::Result result(Board::DrawReason *why = nullptr) const;

    /* 记谱 */
    std::string moveListSan() const;      /* 1. e4 e5 2. Nf3 ... */
    std::string moveListCoord() const;    /* 1. e2e4 e7e5 ... */
    const std::vector<Move> &moves() const { return m_moves; }

    /* 含当前局面在内的哈希历史 (三次重复判定用) */
    const std::vector<uint64_t> &historyWithCurrent() const;

    int plyCount() const { return (int)m_moves.size(); }

    /* 从 FEN 重摆 (清空历史) */
    bool setFen(const std::string &fen);

    /* 重开一局 */
    void reset();

private:
    Board m_board;
    PlayerBase *m_white = nullptr;
    PlayerBase *m_black = nullptr;
    std::vector<Move> m_moves;
    std::vector<uint64_t> m_history;   /* 每一手之前的局面哈希 */
    mutable std::vector<uint64_t> m_scratch;  /* historyWithCurrent 的缓存 */
};

/* 用于界面: 把 Board::Result / DrawReason 翻译成中文 */
std::string resultText(Board::Result r, Board::DrawReason why);
std::string drawReasonText(Board::DrawReason why);

} // namespace intl

#endif // INTL_GAME_H
