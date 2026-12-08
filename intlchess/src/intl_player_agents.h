#ifndef INTL_PLAYER_AGENTS_H
#define INTL_PLAYER_AGENTS_H

/*
 * intl_player_agents.h - "从 spec 字符串造一个 PlayerBase" 的工厂
 *
 * 四个 agent 全部实现 PlayerBase, 于是对弈循环(命令行/GUI/评估)只认这一层:
 *   ab:<depth>        经典 alpha-beta (已有引擎; 棋力锚点)
 *   random            均匀随机 (对照)
 *   mcts:<sims>[:c_puct=V][:rollout=N][:temp=T]
 *                     无网络的 MCTS (同一棵 PUCT 树 + 随机 rollout 叶子)
 *   rl:<path>:<骨干>:sims=<N>[:pure|mcts]  训练出来的网络 (MCTS 或纯策略)
 *
 * 这一层放在独立文件里, 是因为它把"搜索/网络/对局"三个模块缝在一起 —— 谁要
 * 用整套 agent 就 include 这一个头, 不需要知道内部怎么组装。
 */

#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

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

/* ---------------------------------------------------------------------------
 *  无网络 MCTS (随机 rollout 叶子)
 * -------------------------------------------------------------------------
 *  和 RlPlayer 的 MctsAZ 模式走**同一棵树、同一个动作空间**(rlcommon::searchPuct +
 *  环境给的 4096 from*to 双射), 唯一差别是叶子用 RolloutEvaluator 而不是网络。
 *  于是"这个 agent 与 AZ 的棋力差"就是**网络的净贡献** —— 比拿 alpha-beta 当锚点
 *  干净(AB 是另一套引擎: 迭代加深/剪枝/置换表全不同, 差值里混着两边的实现差异)。
 *
 *  它也是"树没坏"的活体探针: 不需要任何权重文件, CI 与 GUI 上随时可跑。
 *  代价按 sims × rollout 手数计 (每手 = 一次随机对局), 比网络叶子贵得多。
 * ------------------------------------------------------------------------- */
class MctsPlayer : public PlayerBase
{
public:
    MctsPlayer(int sims, float c_puct, int rolloutPlies, float temperature,
               uint64_t seed, std::ostream &out);

    Move chooseMove(const Board &board, const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;
    std::string name() const override;

    /* 最近一次决策: 叶评估次数与均摊耗时 (微秒/次模拟) */
    int lastLeafEvals() const { return m_lastLeafEvals; }

private:
    int m_sims;
    float m_cPuct;
    int m_rolloutPlies;
    float m_temperature;
    uint64_t m_state;      /* splitmix64 种子流, 每手前进 (可复现) */
    std::ostream &m_out;
    int m_lastLeafEvals = 0;
};

/*
 * 从 spec 造 agent:
 *   "ab:2" / "random" / "mcts:64" / "rl:model.dat:mlp:sims=64" / "rl:model.dat:moe:pure"
 * 失败返回 nullptr, error 里给原因。
 */
std::unique_ptr<PlayerBase> makeAgentFromSpec(const std::string &spec,
                                              std::string *error);

/* ---------------------------------------------------------------------------
 *  配对赛 (棋力锚定用的那一层): 两个 agent 交替执白各跑一半,
 *  返回 A 视角的胜负与截断数。评估 CLI 与测试共用这一份, 免得"评估口径"
 *  在两边各写一遍 (仓库里被这类重复坑过)。
 * ------------------------------------------------------------------------- */
struct MatchResult
{
    int aWins = 0;
    int draws = 0;
    int bWins = 0;
    int truncated = 0;       /* 被 maxPlies 截断, 记为和棋 */
    int illegal = 0;         /* 走了非法着法, 判该方负 */
    int games = 0;
    /* [2026-12 P1-4] 和棋按原因分桶: 三种规则和棋 + 截断分开记。
     * 为什么要分: "全是和棋"里 60 回合、三次重复、截断的成因完全不同 —— 前两个是
     * 双方都赢不了, 截断往往是"棋力弱到 120 手内分不出胜负"。混在一起会把
     * "棋力问题"读成"规则判和"。bench_draw_stat 在主工程侧早就有这个口径。 */
    int drawsStalemate = 0;      /* 困毙 */
    int drawsFiftyMove = 0;      /* 50 回合无吃子/无兵动 */
    int drawsThreefold = 0;      /* 三次重复 */
    int drawsInsufficient = 0;   /* 子力不足 */
    int drawsTerminalOther = 0;  /* 其他终局和棋 (棋盘自己判的) */
};

/* games 必须是偶数才会严格配对 (奇数时最后一局 A 执白) */
MatchResult playMatch(PlayerBase &a, PlayerBase &b, int games, int maxPlies, bool verbose);

} // namespace intl

#endif // INTL_PLAYER_AGENTS_H
