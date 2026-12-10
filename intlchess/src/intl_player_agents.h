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
#include "intl_search.h"
#include "nn/nn_net.h"

namespace intl {

/*
 * EVAB（"学出来的 Alpha-Beta"，2026-12 补齐的保留集成员之一）
 * -------------------------------------------------------------------------
 *  结构（见 `chinesechess/docs/agent_evab_design.md` 的设计口径）:
 *     搜索      : 继承 `intl::Engine` 的迭代加深 Alpha-Beta（规则正确性由它保证）
 *     叶子评估  : v = blend·net_cp(s) + (1−blend)·hand(s)
 *                 · hard(s) = `Board::evaluateForSideToMove()`（兵 = 100）
 *                 · net_cp  = 网络 value 头 × kValueToCp（value ∈ (−1,1)，取 600 cp = 1.0）
 *     训练      : TD-leaf（自对弈目标 = 自身搜索的根评分）。**本文件只做推理侧**；
 *                 训练侧见 `docs/agent_design.md` 的后续条目（尚未实现，勿假称已有）。
 *
 *  为什么值得有这一类：纯策略网络"一步看不清"，纯 Alpha-Beta 的评估是线性求和、学不到
 *  子力配合。把学习放在**评估**上、把正确性交给**搜索**，是棋类引擎（Giraffe 等）
 *  公认最划算的形态。
 *
 *  ⚠ 代价：每个叶子一次完整网络前向（含 policy 头）。这与"值头单独推理"相比更贵，
 *  但当前 `INet` 只有一个 `forward`；等 `iPolicyValueNet` 拆出 value-only 入口再优化。
 */
class EvabPlayer : public PlayerBase
{
public:
    /* blend ∈ [0,1]: 0 = 纯手工评估（与 AlphaBetaPlayer 等价）, 1 = 纯网络评估 */
    EvabPlayer(std::shared_ptr<rlcore::nn::INet> net, float blend, int depth, int maxTimeMs,
               std::string label, std::ostream &out);

    Move chooseMove(const Board &board, const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;
    std::string name() const override { return m_label; }

    /* 最近一次决策的读数（诊断/测试断言用） */
    int lastLeafEvals() const { return m_leafEvals; }
    int lastScore() const { return m_lastScore; }
    int lastDepth() const { return m_lastDepth; }
    uint64_t lastNodes() const { return m_lastNodes; }
    float blend() const { return m_blend; }

    /* 叶子评估入口（SearchOptions::leafEval 的回调；ctx 是本对象） */
    static int evalLeaf(const Board &board, void *ctx);

private:
    std::shared_ptr<rlcore::nn::INet> m_net;
    float m_blend = 0.0f;
    int m_depth = 6;
    int m_maxTimeMs = 2000;
    std::string m_label;
    std::ostream &m_out;
    std::shared_ptr<Engine> m_engine;
    /* 叶子编码要"重复局面"平面；搜索深处拿不到完整历史，这里用**根局面的历史**近似
       （已在类注释里写明；对重复局面的判别精度影响小于搜索深度本身） */
    const std::vector<uint64_t> *m_hist = nullptr;
    int m_leafEvals = 0;
    int m_lastScore = 0;
    int m_lastDepth = 0;
    uint64_t m_lastNodes = 0;
};

/* value ∈ (−1,1) 换算成兵 = 100 的分值的比例（EXAB 的口径常数, 测试会断言它被用到） */
constexpr float kEvabValueToCp = 600.0f;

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
 *  和 RlPlayer 的 MctsAZ 模式走**同一棵树、同一个动作空间**(rlcore::searchPuct +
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
