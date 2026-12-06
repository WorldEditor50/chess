#ifndef INTL_PLAYER_AGENTS_H
#define INTL_PLAYER_AGENTS_H

/*
 * intl_player_agents.h - "从 spec 字符串造一个 PlayerBase" 的工厂
 *
 * 三个 agent 全部实现 PlayerBase, 于是对弈循环(命令行/GUI/评估)只认这一层:
 *   ab:<depth>        经典 alpha-beta (已有引擎; 棋力锚点)
 *   random            均匀随机 (对照)
 *   rl:<path>:<骨干>:sims=<N>[:pure|mcts]  训练出来的网络 (MCTS 或纯策略)
 *
 * 这一层放在独立文件里, 是因为它把"搜索/网络/对局"三个模块缝在一起 —— 谁要
 * 用整套 agent 就 include 这一个头, 不需要知道内部怎么组装。
 */

#include <memory>
#include <string>

#include "intl_board.h"
#include "intl_players.h"

namespace intl {

/* 经典 alpha-beta: 用 intl::Engine (迭代加深, 带时间/深度上限) */
class AlphaBetaPlayer : public PlayerBase
{
public:
    AlphaBetaPlayer(int depth, int maxTimeMs);
    Move chooseMove(const Board &board, const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;
    std::string name() const override;

private:
    int m_depth;
    int m_maxTimeMs;
    std::shared_ptr<class Engine> m_engine;
};

/* 随机 */
class RandomPlayer : public PlayerBase
{
public:
    explicit RandomPlayer(uint64_t seed = 0x1234);
    Move chooseMove(const Board &board, const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;
    std::string name() const override { return "random"; }

private:
    uint64_t m_state;
};

/*
 * 从 spec 造 agent:
 *   "ab:2" / "random" / "rl:model.dat:mlp:sims=64" / "rl:model.dat:moe:pure"
 * 失败返回 nullptr, error 里给原因。
 */
std::unique_ptr<PlayerBase> makeAgentFromSpec(const std::string &spec,
                                              std::string *error);

} // namespace intl

#endif // INTL_PLAYER_AGENTS_H
