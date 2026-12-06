/*
 * intl_eval_main.cpp - 配对评估 (谁更强)
 *
 * 用法:
 *   intlchess_eval --a ab:2 --b rl:model.dat:sims=64:mlp --games 20 --maxplies 120
 *
 * A/B 各执黑白各半 (同一开局, 换先手), 报胜/平/负与 A 的得分率 +
 * 95% 置信区间 (Wilson 区间, 与仓库 bench_anchor 的口径一致)。
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_player_agents.h"
#include "nn_mcts.h"
#include "nn/nn_net.h"
#include "intl_rl_player.h"

using namespace intl;

static void usage()
{
    std::printf(
        "intlchess_eval --a <spec> --b <spec> [--games N] [--maxplies N] [--seed N]\n"
        "spec: ab:<depth> | random | rl:<path>:<mlp|transformer|moe>:sims=N[:pure]\n");
}

/* Wilson 95% 区间 */
static void wilson(double p, int n, double *lo, double *hi)
{
    if (n <= 0) {
        *lo = *hi = 0.0;
        return;
    }
    const double z = 1.96;
    const double denom = 1.0 + z * z / n;
    const double center = (p + z * z / (2.0 * n)) / denom;
    const double half = z * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom;
    *lo = std::max(0.0, center - half);
    *hi = std::min(1.0, center + half);
}

int main(int argc, char **argv)
{
    std::string specA, specB;
    int games = 20;
    int maxPlies = 120;
    uint64_t seed = 20261201;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](std::string &out) -> bool {
            if (i + 1 >= argc) {
                return false;
            }
            out = argv[++i];
            return true;
        };
        std::string v;
        if (a == "--a") {
            if (!next(specA)) return 2;
        } else if (a == "--b") {
            if (!next(specB)) return 2;
        } else if (a == "--games") {
            if (!next(v)) return 2;
            games = std::atoi(v.c_str());
        } else if (a == "--maxplies") {
            if (!next(v)) return 2;
            maxPlies = std::atoi(v.c_str());
        } else if (a == "--seed") {
            if (!next(v)) return 2;
            seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::printf("未知参数: %s\n", a.c_str());
            return 2;
        }
    }
    if (specA.empty() || specB.empty()) {
        usage();
        return 2;
    }

    std::string errA, errB;
    std::unique_ptr<PlayerBase> pa = makeAgentFromSpec(specA, &errA);
    std::unique_ptr<PlayerBase> pb = makeAgentFromSpec(specB, &errB);
    if (!pa) {
        std::printf("A 构造失败: %s\n", errA.c_str());
        return 2;
    }
    if (!pb) {
        std::printf("B 构造失败: %s\n", errB.c_str());
        return 2;
    }

    std::printf("A = %s\nB = %s\ngames=%d maxPlies=%d seed=%llu\n", pa->name().c_str(),
                pb->name().c_str(), games, maxPlies, (unsigned long long)seed);
    std::fflush(stdout);

    int aWins = 0, draws = 0, bWins = 0;
    int trunc = 0;
    for (int g = 0; g < games; g++) {
        const bool aIsWhite = (g % 2) == 0;
        PlayerBase *white = aIsWhite ? pa.get() : pb.get();
        PlayerBase *black = aIsWhite ? pb.get() : pa.get();

        Board board;
        board.reset();
        std::vector<uint64_t> history;
        history.push_back(board.hash());
        Board::Result r = Board::ONGOING;
        for (int ply = 0; ply < maxPlies; ply++) {
            Board::DrawReason why = Board::NOT_DRAW;
            r = board.result(&why);
            if (r != Board::ONGOING) {
                break;
            }
            if (board.repetitionCount(history) >= 3) {
                r = Board::DRAW;
                break;
            }
            std::vector<Move> legal;
            board.generateLegal(legal);
            if (legal.empty()) {
                break;
            }
            PlayerBase *p = (board.sideToMove() == WHITE) ? white : black;
            const Move m = p->chooseMove(board, legal, history);
            Move c = m;
            if (!m.valid() || !board.isLegal(m)) {
                std::printf("  [game %d] 非法走法, 判该方负\n", g + 1);
                r = (board.sideToMove() == WHITE) ? Board::BLACK_WIN : Board::WHITE_WIN;
                break;
            }
            board.makeMove(c);
            history.push_back(board.hash());
        }
        if (r == Board::ONGOING) {
            trunc++;
        }
        /* 记战绩 */
        if (r == Board::DRAW || r == Board::ONGOING) {
            draws++;
        } else {
            const bool whiteWon = (r == Board::WHITE_WIN);
            const bool aWon = (whiteWon == aIsWhite);
            if (aWon) {
                aWins++;
            } else {
                bWins++;
            }
        }
    }

    const double score = (double)aWins + 0.5 * (double)draws;
    const double rate = games > 0 ? score / (double)games : 0.0;
    double lo = 0.0, hi = 0.0;
    wilson(rate, games, &lo, &hi);
    std::printf("\n==== 结果 ====\n");
    std::printf("A = %s\nB = %s\n", pa->name().c_str(), pb->name().c_str());
    std::printf("A 胜 %d / 和 %d / B 胜 %d   (截断 %d)\n", aWins, draws, bWins, trunc);
    std::printf("A 得分率 = %.3f  95%% CI [%.3f, %.3f]\n", rate, lo, hi);
    std::printf("结论: %s\n", (lo > 0.5 ? "A 明显更强" : (hi < 0.5 ? "B 明显更强" : "不显著")));
    return 0;
}
