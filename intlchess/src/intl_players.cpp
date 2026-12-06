/*
 * intl_players.cpp - 对弈参与者实现
 */
#include "intl_players.h"

#include <iostream>
#include <sstream>

#include "intl_notation.h"

namespace intl {

Move HumanPlayer::chooseMove(const Board &board,
                             const std::vector<Move> &legal,
                             const std::vector<uint64_t> &history)
{
    (void)history;
    Board copy = board;
    if (!m_scripted.empty()) {
        const Move m = parseMove(m_scripted, copy);
        m_scripted.clear();
        if (m.valid()) {
            return m;
        }
        m_out << "[输入] 认不出 '" << m_scripted << "' 这一手，忽略。\n";
    }
    for (;;) {
        m_out << "\n[人] 请走 (例: e4 / Nf3 / e2e4 / 0-0; ? = 列合法走法): ";
        m_out.flush();
        std::string line;
        if (!std::getline(m_in, line)) {
            /* 输入流结束 = 放弃: 返回第一手合法走法, 让上层按"超时"处理 */
            if (!legal.empty()) {
                return legal[0];
            }
            return Move();
        }
        std::string t = line;
        while (!t.empty() && (t.back() == '\r' || t.back() == '\n' ||
                              t.back() == ' ' || t.back() == '\t')) {
            t.pop_back();
        }
        size_t b = 0;
        while (b < t.size() && (t[b] == ' ' || t[b] == '\t')) {
            b++;
        }
        t = t.substr(b);
        if (t.empty()) {
            continue;
        }
        if (t == "?" || t == "moves" || t == "legal") {
            m_out << legalMovesToSan(copy) << "\n";
            continue;
        }
        const Move m = parseMove(t, copy);
        if (m.valid()) {
            return m;
        }
        m_out << "[输入] '" << t << "' 不是合法走法。输入 ? 看当前可走的全部走法。\n";
    }
}

Move EnginePlayer::chooseMove(const Board &board,
                              const std::vector<Move> &legal,
                              const std::vector<uint64_t> &history)
{
    if (legal.empty()) {
        return Move();
    }
    m_last = m_engine.search(board, history, m_opt);
    if (!m_last.move.valid()) {
        return legal[0];
    }
    Board copy = board;
    m_out << "[引擎 " << m_label << "] " << moveToSan(copy, m_last.move)
          << " (" << m_last.move.toUci() << "), 分值 " << m_last.score
          << ", " << m_last.note << "\n";
    return m_last.move;
}

} // namespace intl
