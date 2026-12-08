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
#include "intl_stats.h"
#include "nn/nn_net.h"
#include "intl_rl_player.h"

using namespace intl;
using intl::stats::wilson;      /* 兼容旧名字, 下面直接从 stats:: 调用 */

static void usage()
{
    std::printf(
        "intlchess_eval --a <spec> --b <spec> [--games N | --pairs N] [--maxplies N] [--seed N]\n"
        "               [--temp T]\n"
        "spec: ab:<depth> | random | mcts:<sims>[:c_puct=V][:rollout=N][:temp=T]\n"
        "      | rl:<path>:<mlp|transformer|moe>:sims=N[:pure][:priortemp=V][:temp=T]\n"
        "  配对: 默认按 \"A 白 / A 黑\" 轮流 (g%%2); --pairs N 表示跑 N 对 (2N 局),\n"
        "        每对里同一对手各执一色, 这是 bench_anchor 的口径 (消掉先手优势)。\n"
        "  --temp T: 给两侧的 mcts:/rl: 都加选点采样温度 (0 = argmax, 默认)。\n"
        "        为什么需要: temperature=0 时两个弱 agent 会对出大量重复局面, 结果\n"
        "        全落在\"三重重复判和\", A/B 分辨率被和棋吃掉 (实测 120 局里 105 局)。\n"
        "        ab:/random 没有采样, 给了也只在日志里提示 (不静默忽略)。\n");
}

/* 给 spec 追加 ":temp=T"; 已经有 temp= 的不动 (命令行不该覆盖 spec 里的显式设置) */
static std::string withTemp(const std::string &spec, double temp, bool *applied)
{
    *applied = false;
    const bool isMcts = spec.rfind("mcts:", 0) == 0;
    const bool isRl = spec.rfind("rl:", 0) == 0;
    if (!isMcts && !isRl) {
        return spec;
    }
    if (spec.find("temp=") != std::string::npos) {
        return spec;
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), ":temp=%g", temp);
    *applied = true;
    return spec + buf;
}

int main(int argc, char **argv)
{
    std::string specA, specB;
    int games = 20;
    int pairs = 0;              /* >0 时 games = 2*pairs */
    int maxPlies = 120;
    uint64_t seed = 20261201;
    double temp = 0.0;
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
        } else if (a == "--pairs") {
            if (!next(v)) return 2;
            pairs = std::atoi(v.c_str());
        } else if (a == "--maxplies") {
            if (!next(v)) return 2;
            maxPlies = std::atoi(v.c_str());
        } else if (a == "--seed") {
            if (!next(v)) return 2;
            seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
        } else if (a == "--temp") {
            if (!next(v)) return 2;
            temp = std::atof(v.c_str());
            if (temp < 0.0) {
                std::printf("--temp 必须 >= 0 (0 = argmax)\n");
                return 2;
            }
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::printf("未知参数: %s\n", a.c_str());
            return 2;
        }
    }
    if (pairs > 0) {
        games = pairs * 2;
    }
    if (games < 1) {
        std::printf("局数必须 >= 1\n");
        return 2;
    }
    if (specA.empty() || specB.empty()) {
        usage();
        return 2;
    }

    /* --temp 只对"有采样"的 agent 生效 (mcts:/rl:); 对 ab:/random 必须说出来,
     * 否则用户会以为"加了温度怎么结果没变"。 */
    if (temp > 0.0) {
        bool appliedA = false, appliedB = false;
        const std::string origA = specA, origB = specB;
        specA = withTemp(specA, temp, &appliedA);
        specB = withTemp(specB, temp, &appliedB);
        if (!appliedA && origA.find("temp=") == std::string::npos) {
            std::printf("提示: A 的 spec 不支持选点温度 (只有 mcts:/rl: 有): %s\n",
                        origA.c_str());
        }
        if (!appliedB && origB.find("temp=") == std::string::npos) {
            std::printf("提示: B 的 spec 不支持选点温度 (只有 mcts:/rl: 有): %s\n",
                        origB.c_str());
        }
        std::printf("选点采样温度 --temp %g 已应用到: A=%s B=%s\n", temp,
                    appliedA ? "是" : "没有", appliedB ? "是" : "没有");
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

    const MatchResult m = playMatch(*pa, *pb, games, maxPlies, true);

    const double score = (double)m.aWins + 0.5 * (double)m.draws;
    const double rate = m.games > 0 ? score / (double)m.games : 0.0;
    double lo = 0.0, hi = 0.0;
    stats::wilson(rate, m.games, &lo, &hi);
    auto tidy = [](double v) { return std::fabs(v) < 0.5 ? 0.0 : v; };
    const double elo = tidy(stats::eloFromRate(rate, m.games));
    const double eloLo = tidy(stats::eloFromRate(lo, m.games));
    const double eloHi = tidy(stats::eloFromRate(hi, m.games));
    const double los = stats::losOfSuperiority(rate, m.games);
    std::printf("\n==== 结果 ====\n");
    std::printf("A = %s\nB = %s\n", pa->name().c_str(), pb->name().c_str());
    std::printf("A 胜 %d / 和 %d / B 胜 %d   (截断 %d, 非法 %d, 共 %d 局)\n", m.aWins, m.draws,
                m.bWins, m.truncated, m.illegal, m.games);
    /* [2026-12 P1-4] 和棋分桶: 混在一起会把"棋力弱、分不出胜负"读成"规则判和" */
    std::printf("和棋分桶: 三次重复 %d / 50 回合 %d / 困毙 %d / 子力不足 %d / 其他终局 %d"
                " / 截断 %d\n",
                m.drawsThreefold, m.drawsFiftyMove, m.drawsStalemate, m.drawsInsufficient,
                m.drawsTerminalOther, m.truncated);
    std::printf("A 得分率 = %.3f  95%% CI [%.3f, %.3f]\n", rate, lo, hi);
    std::printf("Elo 差 (A-B) = %+.0f  95%% CI [%+.0f, %+.0f]\n", elo, eloLo, eloHi);
    std::printf("LOS (A 强于 B 的概率) = %.3f\n", los);
    /* 结论用区间而不是点估计: 区间跨过 0 就不许说"更强"。截断局按和棋记,
     * 会把强弱差距稀释 (对"该赢没赢"的一方不利), 所以单独提示。 */
    const char *verdict = (eloLo > 0.0) ? "A 明显更强"
                          : (eloHi < 0.0) ? "B 明显更强"
                                          : "不显著";
    std::printf("结论: %s", verdict);
    if (m.truncated > 0) {
        std::printf("   (注意: %d/%d 局被 maxply 截断并记为和棋)", m.truncated, m.games);
    }
    if (m.illegal > 0) {
        std::printf("   (注意: %d 局出现非法走法, 已判该方负)", m.illegal);
    }
    std::printf("\n");
    return 0;
}
