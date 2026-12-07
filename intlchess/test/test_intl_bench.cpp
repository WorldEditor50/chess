/*
 * test_intl_bench.cpp - 棋力锚定: 统计口径 + 配对赛
 *
 * 两件事分开验, 因为它们的失败方式完全不同:
 *   1. 统计公式 (intl_stats.h): 小样本下的 Wilson 区间 / Elo 换算 / LOS。
 *      这些公式错了不会崩, 只会让"谁更强"的结论悄悄偏 —— 所以给闭式解断言;
 *   2. 配对赛 (playMatch): 同一对里 A 各执一色、截断与非法着法的记账。
 *      用 ab:1 vs random 这种"结果可预期"的组合, 断言记账自洽
 *      (胜负和 = 局数, 得分率 = (胜 + 半和)/局数)。
 */
#include <cmath>
#include <cstdio>
#include <memory>

#include "intl_board.h"
#include "intl_player_agents.h"
#include "intl_stats.h"

using namespace intl;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                            \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  " fmt "\n", __FILE__, __LINE__,      \
                        ##__VA_ARGS__);                                      \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        const double va = (a), vb = (b);                                     \
        if (std::fabs(va - vb) <= (eps)) {                                   \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %g vs %g (eps %g)\n", __FILE__,     \
                        __LINE__, va, vb, (double)(eps));                    \
        }                                                                    \
    } while (0)

/* ---- 1) Wilson 区间 ---- */
static void testWilson()
{
    std::printf("[bench] Wilson 95%% 区间\n");
    double lo = 0.0, hi = 0.0;
    /* 8 局全和 (得分率 0.5) 的区间: 与 intlchess_eval 的实测输出 [0.215, 0.785] 一致 */
    stats::wilson(0.5, 8, &lo, &hi);
    CHECK_NEAR(lo, 0.215, 0.01);
    CHECK_NEAR(hi, 0.785, 0.01);

    /* p=0 / p=1 不许退化成 [0,0] / [1,1] (小样本下这正是"零胜所以必然更弱"的错误来源) */
    stats::wilson(0.0, 10, &lo, &hi);
    CHECK(lo == 0.0);
    CHECK(hi > 0.2);
    stats::wilson(1.0, 10, &lo, &hi);
    CHECK(hi == 1.0);
    CHECK(lo < 0.8);

    /* 局数越多区间越窄 */
    double lo2 = 0.0, hi2 = 0.0;
    stats::wilson(0.5, 400, &lo2, &hi2);
    CHECK((hi2 - lo2) < (0.785 - 0.215));

    /* n<=0 不崩 */
    stats::wilson(0.5, 0, &lo, &hi);
    CHECK(lo == 0.0 && hi == 0.0);
}

/* ---- 2) Elo 换算 ---- */
static void testElo()
{
    std::printf("[bench] 得分率 -> Elo 差\n");
    /* 闭式解: 75%% 得分率 = +190.8 Elo, 25%% = -190.8, 50%% = 0 */
    CHECK_NEAR(stats::eloFromRate(0.75, 1000), 190.8, 0.5);
    CHECK_NEAR(stats::eloFromRate(0.25, 1000), -190.8, 0.5);
    CHECK_NEAR(stats::eloFromRate(0.5, 1000), 0.0, 1e-6);
    /* 单调: 得分率越高 Elo 越高 */
    double prev = -1e9;
    bool mono = true;
    for (double r = 0.05; r < 1.0; r += 0.05) {
        const double e = stats::eloFromRate(r, 100);
        if (e < prev) {
            mono = false;
        }
        prev = e;
    }
    CHECK(mono);
    /* 0 / 1 必须被钳成有限值 (无穷大会让 CI 打印成 inf) */
    CHECK(std::isfinite(stats::eloFromRate(0.0, 10)));
    CHECK(std::isfinite(stats::eloFromRate(1.0, 10)));
    CHECK(stats::eloFromRate(1.0, 10) > 0.0);
    CHECK(stats::eloFromRate(0.0, 10) < 0.0);
}

/* ---- 3) LOS ---- */
static void testLos()
{
    std::printf("[bench] LOS (likelihood of superiority)\n");
    CHECK_NEAR(stats::losOfSuperiority(0.5, 100), 0.5, 1e-6);
    CHECK(stats::losOfSuperiority(0.75, 100) > 0.99);
    CHECK(stats::losOfSuperiority(0.25, 100) < 0.01);
    CHECK(stats::losOfSuperiority(0.6, 10) < stats::losOfSuperiority(0.6, 1000));
    CHECK(stats::losOfSuperiority(0.5, 0) == 0.5);
}

/* ---- 4) 配对赛记账 ---- */
static void testPlayMatch()
{
    std::printf("[bench] 配对赛 (ab:1 vs random, 4 局)\n");
    std::string errA, errB;
    std::unique_ptr<PlayerBase> a = makeAgentFromSpec("ab:1", &errA);
    std::unique_ptr<PlayerBase> b = makeAgentFromSpec("random", &errB);
    CHECK(a != nullptr && b != nullptr);
    if (!a || !b) {
        return;
    }
    const MatchResult m = playMatch(*a, *b, 4, 60, false);
    std::printf("    A 胜 %d / 和 %d / B 胜 %d (截断 %d, 非法 %d, 共 %d)\n", m.aWins, m.draws,
                m.bWins, m.truncated, m.illegal, m.games);
    CHECK(m.games == 4);
    CHECK(m.aWins + m.draws + m.bWins == m.games);
    CHECK(m.illegal == 0);
    CHECK(m.truncated <= m.games);
    /* depth=1 的 AB 对随机应当不落下风 (这条是"锚点行为"的冒烟, 不是棋力结论) */
    const double rate = ((double)m.aWins + 0.5 * (double)m.draws) / (double)m.games;
    CHECK(rate >= 0.5);
    /* 局数 0 / 负数不崩 */
    const MatchResult z = playMatch(*a, *b, 0, 10, false);
    CHECK(z.games == 0);
    const MatchResult zn = playMatch(*a, *b, -3, 10, false);
    CHECK(zn.games == 0);
}

/* ---- 5) 和棋分桶 (P1-4): 每种和棋必须能归因, 且总数自洽 ---- */
static void testDrawBuckets()
{
    std::printf("[bench] 和棋分桶 (三次重复/50回合/困毙/子力不足/截断)\n");
    /* 用 ab:1 vs ab:1 (同门对手, 极易走成重复/自然限着) 跑 6 局, 同时把上限压到
     * 40 手: 里面必然同时出现"截断"和至少一种规则和棋, 用来验分桶。 */
    std::string e1, e2;
    std::unique_ptr<PlayerBase> a = makeAgentFromSpec("ab:1", &e1);
    std::unique_ptr<PlayerBase> b = makeAgentFromSpec("ab:1", &e2);
    CHECK(a != nullptr && b != nullptr);
    if (!a || !b) {
        return;
    }
    const MatchResult m = playMatch(*a, *b, 6, 40, false);
    const int ruleDraws = m.drawsThreefold + m.drawsFiftyMove + m.drawsStalemate +
                          m.drawsInsufficient + m.drawsTerminalOther;
    std::printf("    和 %d = 三次重复 %d + 50回合 %d + 困毙 %d + 子力不足 %d + 其他 %d; 截断 %d\n",
                m.draws, m.drawsThreefold, m.drawsFiftyMove, m.drawsStalemate,
                m.drawsInsufficient, m.drawsTerminalOther, m.truncated);
    /* 自洽: 规则和棋 + 截断 == 全部和棋 (截断按和棋记, 但不进规则桶) */
    CHECK_MSG(ruleDraws + m.truncated == m.draws,
              "分桶不平: 规则和棋 %d + 截断 %d != 和棋 %d", ruleDraws, m.truncated, m.draws);
    CHECK(m.draws + m.aWins + m.bWins == m.games);
    /* 40 手上限下必然有截断 (ab:1 几乎不可能 40 手内分出胜负) */
    CHECK_MSG(m.truncated > 0, "40 手上限下竟然没有截断局, 分桶口径可能错了");
}

int main()
{
    testWilson();
    testElo();
    testLos();
    testPlayMatch();
    testDrawBuckets();
    std::printf("==== test_intl_bench: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
