#ifndef INTL_PLAYERS_H
#define INTL_PLAYERS_H

/*
 * ============================================================================
 *  intl_players.h - 对弈参与者 (人 / 引擎)
 * ============================================================================
 *
 *  这一层刻意很薄: 它只回答"这一手走什么", 棋盘怎么推进、谁赢了、悔棋由
 *  引擎侧 (`IntlGame`) 负责。这样人机、机机、机人对练共用同一套循环,
 *  不会出现"人机模式能悔棋、机机模式不能"这种两套流程。
 *
 *  设计上和中国象棋那边 `src/aiagent.h` 的 AgentBase 对齐:
 *  同样有 `getName()` / `chooseMove()`, 但**决策接口带上了"合法走法"参数**,
 *  并把"决策的预算"作为构造参数而不是成员里的写死常量 —— 那边
 *  `getBestMove()` 里预算写死 (PPO 400 次 vs 界面 1600 次) 就是接口没带
 *  预算的后果 (见 chinesechess/docs/rl_eval_2026_12_A_abstract_layer.md 的 A3)。
 */

#include <iosfwd>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_search.h"

namespace intl {

class PlayerBase
{
public:
    virtual ~PlayerBase() = default;

    /* 给这一手选一个走法。legal 非空。返回的走法必须在 legal 里。 */
    virtual Move chooseMove(const Board &board,
                            const std::vector<Move> &legal,
                            const std::vector<uint64_t> &history) = 0;

    virtual std::string name() const = 0;
    virtual bool isHuman() const { return false; }
};

/* 交互式: 从 in 读一行, 用 parseMove() 解析; "?" 打印可走着法 (SAN)。 */
class HumanPlayer : public PlayerBase
{
public:
    HumanPlayer(std::istream &in, std::ostream &out)
        : m_in(in), m_out(out) {}

    Move chooseMove(const Board &board,
                    const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;
    std::string name() const override { return "人"; }
    bool isHuman() const override { return true; }

    /* 供界面/测试注入: 直接给一手 (空串 = 让用户输入) */
    void setScriptedMove(const std::string &uci) { m_scripted = uci; }

private:
    std::istream &m_in;
    std::ostream &m_out;
    std::string m_scripted;
};

/* 经典 alpha-beta 引擎 */
class EnginePlayer : public PlayerBase
{
public:
    EnginePlayer(const std::string &label, const SearchOptions &opt, std::ostream &out)
        : m_label(label), m_opt(opt), m_out(out) {}

    Move chooseMove(const Board &board,
                    const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;

    std::string name() const override { return m_label; }

    const SearchResult &lastResult() const { return m_last; }
    void setOptions(const SearchOptions &opt) { m_opt = opt; }

private:
    std::string m_label;
    SearchOptions m_opt;
    std::ostream &m_out;
    SearchResult m_last;
    Engine m_engine;
};

} // namespace intl

#endif // INTL_PLAYERS_H
