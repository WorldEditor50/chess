/*
 * bench_dqnmcts_vs_ab_main.cpp - DQN+MCTS 的棋力锚定 (配对 + Wilson 区间 + Elo)
 * ============================================================================
 *
 * 为什么单独一个程序, 而不是往 `bench_agent_arena` 里塞第五种 agent: arena 的
 * agent 包装是按 PPO/SAC 的接口写的 (需要 NetConfig/骨干/权重前缀), 而 DQN+MCTS
 * 是"SAC/PPO 之前的老栈", 接口完全不同。这里只要一个**受控对局**协议, 于是照 arena
 * 的四条公平性要求重写一份小的:
 *   1. 交换先后手 (偶数局 A 执红);
 *   2. 同一组随机开局 (每局先用同一颗种子随机走 `opening` 步, 双方都不参与);
 *   3. 同一手数上限 + 逐手合法性校验 (任一方返回非法走法 => 记 BROKEN 并让退出码非 0);
 *   4. 一律报 **得分率 + Wilson 95% 区间 + Elo 差与区间 + LOS**, 区间跨 0 就说"不显著"。
 *
 * 另一件只有这个程序能做的事 (2026-12 修了 DQN+MCTS 的三处符号/掩码之后):
 *   `CHESS_DQNMCTS_LEGACY_LEAF=1` 会把 evaluateLeaf 切回**修改前**的口径
 *   (返回绝对口径的 maxQ)。两条路编在**同一个二进制**里, 于是"叶值 frame 修得对不对"
 *   可以在一次运行里用配对 Elo 判 —— 跨二进制比会被本机负载漂移污染 (规则 3)。
 *
 * 用法:
 *   bench_dqnmcts_vs_ab.exe --a=dqnmcts --b=ab:1 --games=40 --sims=200 --plies=200
 *   bench_dqnmcts_vs_ab.exe --a=dqnmcts --b=ab:2 --games=20 --sims=400 --plies=240
 *   set CHESS_DQNMCTS_LEGACY_LEAF=1 && bench_dqnmcts_vs_ab.exe ... (对照组)
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abagent.h"
#include "chess.h"
#include "dqnmcts_agent.h"
#include "intl_stats.h"      /* 复用国际象棋侧的 Wilson / Elo / LOS 口径 */
#include "pos.h"

namespace {

/* ---- 对局内的一个"选手": 只回答"轮到 color 该走什么" ----
 * 两个 agent 都在构造时绑定一个 `Chess&`, 搜索也在那个对象上做 (ABAgent::chess 是
 * private, 拿不到)。所以每个选手自己**拥有**一份棋盘, 决策前把公共局面拷进去 ——
 * 与 bench_agent_arena 的做法一致 (它也是每个 agent 一份 Chess)。 */
struct Fighter
{
    virtual ~Fighter() = default;
    virtual Step move(int color) = 0;
    virtual void sync(const Chess &b) = 0;
    virtual std::string name() const = 0;
};

class AbFighter : public Fighter
{
public:
    explicit AbFighter(int depth) : m_a(m_board, depth), m_depth(depth) {}
    void sync(const Chess &b) override { m_board = b; }
    Step move(int color) override { return m_a.getBestMove(color); }
    std::string name() const override { return "AB(depth=" + std::to_string(m_depth) + ")"; }
private:
    Chess m_board;
    ABAgent m_a;
    int m_depth;
};

class DqnMctsFighter : public Fighter
{
public:
    explicit DqnMctsFighter(int sims)
        : m_ag(m_board, 64, 0.99f, 0.001f, 0.0f), m_sims(sims) {}
    void sync(const Chess &b) override { m_board = b; }
    Step move(int color) override
    {
        /* 本 agent 的 selectMove 用参数里的 color 决定走子方 */
        return m_ag.selectMove(color, m_sims, false);
    }
    std::string name() const override
    {
        return std::string("DQN+MCTS(sims=") + std::to_string(m_sims) + ", leaf=" +
               (std::getenv("CHESS_DQNMCTS_LEGACY_LEAF") ? "legacy(绝对口径)" : "mover-frame") +
               ")";
    }
private:
    Chess m_board;
    DQNMCTSAgent m_ag;
    int m_sims;
};

struct MatchOut
{
    int aWins = 0, draws = 0, bWins = 0, truncated = 0, broken = 0;
    std::vector<int> perGame;   /* 1 = A 胜, 0 = 和, -1 = B 胜 */
    double aMs = 0.0, bMs = 0.0;
    int aMoves = 0, bMoves = 0;
};

/* 随机开局: 同一颗种子 -> 同一串着法 (双方都不参与决策) */
void randomOpening(Chess &c, int plies, unsigned seed)
{
    std::srand(seed);
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> steps;
        c.sample(c.sideToMove, steps);
        if (steps.empty()) {
            Steps::instance().put(steps);
            return;
        }
        const int pick = std::rand() % (int)steps.size();
        Step s = *steps[(size_t)pick];
        Steps::instance().put(steps);
        double dummy = 0.0;
        c.moveForward(&s, dummy);
    }
}

} // namespace

int main(int argc, char **argv)
{
    std::string aSpec = "dqnmcts", bSpec = "ab:1";
    int games = 20, sims = 200, plies = 200, opening = 4;
    unsigned seed = 20261201u;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const char *eq = std::strchr(argv[i], '=');
        if (a == "--help" || a == "-h") {
            std::printf(
                "用法: bench_dqnmcts_vs_ab [--a=dqnmcts] [--b=ab:N] [--games=N] [--sims=N]\n"
                "                            [--plies=N] [--opening=N] [--seed=N]\n"
                "  CHESS_DQNMCTS_LEGACY_LEAF=1 让 evaluateLeaf 用修改前的口径 (对照组)\n");
            return 0;
        }
        if (eq == nullptr) {
            std::printf("参数要写成 key=value: %s\n", a.c_str());
            return 2;
        }
        const std::string k = a.substr(0, (size_t)(eq - argv[i]));
        const std::string v = std::string(eq + 1);
        if (k == "--a") { aSpec = v; }
        else if (k == "--b") { bSpec = v; }
        else if (k == "--games") { games = std::atoi(v.c_str()); }
        else if (k == "--sims") { sims = std::atoi(v.c_str()); }
        else if (k == "--plies") { plies = std::atoi(v.c_str()); }
        else if (k == "--opening") { opening = std::atoi(v.c_str()); }
        else if (k == "--seed") { seed = (unsigned)std::strtoul(v.c_str(), nullptr, 10); }
        else { std::printf("未知参数: %s\n", k.c_str()); return 2; }
    }
    if (games < 1 || (games % 2) != 0) {
        std::printf("--games 必须是正偶数 (交换先后手才成立): %d\n", games);
        return 2;
    }

    /* A 侧: dqnmcts; B 侧: ab:<depth> */
    if (aSpec != "dqnmcts") {
        std::printf("本程序只支持 --a=dqnmcts (对照组请用 CHESS_DQNMCTS_LEGACY_LEAF=1)\n");
        return 2;
    }
    int abDepth = 0;
    if (bSpec.rfind("ab:", 0) == 0) {
        abDepth = std::atoi(bSpec.c_str() + 3);
    }
    if (abDepth <= 0) {
        std::printf("--b 只支持 ab:<depth>\n");
        return 2;
    }

    /* 两个选手各自持有一份棋盘 (构造时绑定), 决策前把公共局面同步进去 */
    DqnMctsFighter fa(sims);
    AbFighter fb(abDepth);
    std::printf("A = %s\nB = %s\ngames=%d sims=%d plies=%d opening=%d seed=%u\n",
                fa.name().c_str(), fb.name().c_str(), games, sims, plies, opening, seed);

    MatchOut m;
    for (int g = 0; g < games; g++) {
        const bool aIsRed = ((g % 2) == 0);
        Chess board;
        board.reset();
        randomOpening(board, opening, seed + (unsigned)g * 7919u);

        int result = 0;   /* 1 = A 胜 / 0 = 和 / -1 = B 胜 */
        bool done = false;
        for (int ply = 0; ply < plies; ply++) {
            const int r = board.getResult(board.sideToMove);
            if (r != Chess::RESULT_ONGOING) {
                done = true;
                const int winner = winnerOfResult(r);
                if (winner == Stone::COLOR_NONE) {
                    result = 0;
                } else {
                    result = ((winner == Stone::COLOR_RED) == aIsRed) ? 1 : -1;
                }
                break;
            }
            const bool aToMove = ((board.sideToMove == Stone::COLOR_RED) == aIsRed);
            Fighter &f = aToMove ? static_cast<Fighter &>(fa) : static_cast<Fighter &>(fb);
            /* 两个选手各自持有一份棋盘副本: 决策期间它们会自己 make/unmake */
            f.sync(board);
            const Step s = f.move(board.sideToMove);
            if (!s.valid) {
                std::printf("  [game %d] %s 返回无效走法 -> 记 BROKEN\n", g + 1,
                            f.name().c_str());
                m.broken++;
                result = aToMove ? -1 : 1;
                done = true;
                break;
            }
            /* 合法性: 用棋盘自己验一次 (选手内部已经走过, 这里验的是它给的那一手) */
            std::vector<Step *> legal;
            board.sample(board.sideToMove, legal);
            bool ok = false;
            for (Step *ls : legal) {
                if (ls->id == s.id && ls->nextPos.x == s.nextPos.x &&
                    ls->nextPos.y == s.nextPos.y) {
                    ok = true;
                    break;
                }
            }
            Steps::instance().put(legal);
            if (!ok) {
                std::printf("  [game %d] %s 返回非法走法 -> 记 BROKEN\n", g + 1,
                            f.name().c_str());
                m.broken++;
                result = aToMove ? -1 : 1;
                done = true;
                break;
            }
            double dummy = 0.0;
            board.moveForward(&s, dummy);
        }
        if (!done) {
            m.truncated++;   /* 手数上限截断: 按和棋记 (与 bench_anchor 同口径) */
        }
        m.perGame.push_back(result);
        if (result > 0) { m.aWins++; } else if (result < 0) { m.bWins++; } else { m.draws++; }
        std::printf("  [game %2d] A%s: %s%s\n", g + 1, aIsRed ? "红" : "黑",
                    result > 0 ? "A 胜" : (result < 0 ? "B 胜" : "和"),
                    (!done ? " (截断)" : ""));
        std::fflush(stdout);
    }

    const double score = (double)m.aWins + 0.5 * (double)m.draws;
    const double rate = score / (double)games;
    double lo = 0.0, hi = 0.0;
    intl::stats::wilson(rate, games, &lo, &hi);
    auto tidy = [](double v) { return std::fabs(v) < 0.5 ? 0.0 : v; };
    const double elo = tidy(intl::stats::eloFromRate(rate, games));
    const double eloLo = tidy(intl::stats::eloFromRate(lo, games));
    const double eloHi = tidy(intl::stats::eloFromRate(hi, games));
    const double los = intl::stats::losOfSuperiority(rate, games);
    std::printf("\n==== 结果 ====\n");
    std::printf("A 胜 %d / 和 %d / B 胜 %d  (截断 %d, BROKEN %d, 共 %d 局)\n", m.aWins, m.draws,
                m.bWins, m.truncated, m.broken, games);
    std::printf("A 得分率 = %.3f  95%% CI [%.3f, %.3f]\n", rate, lo, hi);
    std::printf("Elo 差 (A-B) = %+.0f  95%% CI [%+.0f, %+.0f]\n", elo, eloLo, eloHi);
    std::printf("LOS (A 强于 B 的概率) = %.3f\n", los);
    std::printf("结论: %s%s\n",
                (eloLo > 0.0) ? "A 明显更强" : (eloHi < 0.0 ? "B 明显更强" : "不显著"),
                m.truncated > 0 ? "   (注意: 有截断局已被记为和棋)" : "");
    return m.broken > 0 ? 3 : 0;   /* 机制错 (非法/无效走法) 才非 0 退出 */
}
