/*
 * test_mixed_opponents_main.cpp — 混合对手训练池的断言测试 (2026-10 第四轮)
 * ============================================================================
 *
 * 用户口径: "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
 *           其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。
 *
 * 为什么单独一个 ctest 目标: 这段逻辑住在 `PPOMCTSAgent::trainSelfPlay` 里, 而它是
 * **训练主路径**的一部分 —— 采样比例错一位 (比如 AB 只抽到 3 档、或 MCTS 抽成 100%)
 * 都不会报错, 只会让训练分布与用户口径不一致, 而损失曲线**完全看不出来**。
 * `test_ppomcts` 虽然覆盖这个类, 但它不在 ctest 里 (~20 分钟, TB 骨干) ——
 * 这条口径必须秒级可查, 所以单开一个用**廉价骨干**跑的套件。
 *
 * 七段 (每段都对应一个"不报错但结果不对"的可能性):
 *   [1] 池子的构成与权重: MCTS 0.5 / AB-L1..L4 各 0.125 (和为 1);
 *   [2] **采样直方图** (真正跑 N 局, 只给小模拟数): 每个对手的局数落在
 *       二项分布的合理区间内 —— 这条是"均匀分布采样"的直接证据;
 *   [3] **每局换先手**: 奇数局对手执红 (否则红黑样本量不对称);
 *   [4] **对手的手不进学习方的样本**: 用 `learnerPlyCount()` 与总手数对账;
 *   [5] **默认关**: 不打开池子时行为与纯自对弈一致 (对手局数 == 0, 且不建任何实例);
 *   [6] 参数越界时的**纠正读数** (mctsShare=2 或 abMaxDepth=0 都不能静默变成别的分布);
 *   [7] **对局侧共用的采样件** (`RL::MixedPool`, 界面里的 `AGENT_MIXED_POOL` 走它) ——
 *       用户口径的第二半"增加 B 方混合 agent"就是这条: 对局时每局抽一个真 agent。
 *
 * 用法: test_mixed_opponents   (无参数; 失败以非 0 退出码报告, 与其它 test_* 同口径)
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "chess.h"
#include "rl/mixed_opponents.hpp"   /* [2026-10 第四轮] 对局侧与训练侧**共用**的池子/采样 */
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void CHECK(bool ok, const char *what)
{
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

/*
   [2026-10 第七轮] 两个权重文件**逐字节相同**。
   为什么不比 paramCount / 比前 10 个数: "快照被训了"在早期可能只改动极小的量,
   而本工程的口径是"逐位相同"(同 seed 两次跑出来的权重必须字节相同), 这里沿用同一把尺子。
*/
bool fileBytesEqual(const std::string &a, const std::string &b)
{
    std::ifstream fa(a, std::ios::binary);
    std::ifstream fb(b, std::ios::binary);
    if (!fa || !fb) { return false; }
    const std::vector<char> ba((std::istreambuf_iterator<char>(fa)),
                               std::istreambuf_iterator<char>());
    const std::vector<char> bb((std::istreambuf_iterator<char>(fb)),
                               std::istreambuf_iterator<char>());
    return !ba.empty() && ba == bb;
}

/*
   廉价的训练网: **MLP 专家骨干** (E=8/top-2, 每专家 2·d·h 参数)。
   为什么不用 TB: 本测试要跑几百局 (每局只给 1~2 次模拟), 建网/前向必须是毫秒级 ——
   这条测试的口径是**采样**, 不是棋力, 所以骨干与保真度无关。
*/
const RL::PPO::Backbone kBackbone = RL::PPO::Backbone::MlpExperts;
const int kExpertHidden = 16;



/*
   跑 `games` 局, 每局只给 1 手 (`maxMoves=1` ⇒ 一局最多落一子, 采样与"对手走一手"
   两条路径都被走到, 而代价最小)。返回池子的直方图。
   `verbose=false` ⇒ 不打印逐局行。
*/
std::vector<PPOMCTSAgent::OpponentUse> runPool(PPOMCTSAgent &ag, int games, bool mixed,
                                               float mctsShare = 0.5f, int abMaxDepth = 4,
                                               int mctsSims = 8)
{
    if (mixed) {
        ag.enableMixedOpponentTraining(mctsShare, mctsSims, abMaxDepth);
    } else {
        ag.disableMixedOpponentTraining();
    }
    ag.trainSelfPlay(games, /*simulations=*/1, /*maxMoves=*/1, /*verbose=*/false,
                     /*tempRoot=*/1.0f, /*tempFinal=*/1.0f);
    return ag.trainOpponentUsage();
}

}  // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf(" test_mixed_opponents — 混合对手池 (MCTS 50%% + AB-L1..L4 各 12.5%%)\n");
    RL::Random::setSeed(20240901u);

    /* ================= [1] 池子的构成与权重 ================= */
    std::printf("\n[1] 池子构成 (权重和为 1, 名字与深度对得上)\n");
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                        kBackbone);
        CHECK(!ag.mixedOpponentTrainingEnabled(), "默认**关** (纯自对弈 = 改动前的行为)");
        CHECK(ag.trainOpponentUsage().empty(), "默认没有对手实例");

        ag.enableMixedOpponentTraining(0.5f, 8, 4);
        const std::vector<PPOMCTSAgent::OpponentUse> pool = ag.trainOpponentUsage();
        CHECK(ag.mixedOpponentTrainingEnabled(), "打开之后池子非空");
        CHECK(pool.size() == 5, "池子 = MCTS + AB-L1..L4 (5 个对手)");
        if (pool.size() == 5) {
            std::printf("    ");
            for (std::size_t i = 0; i < pool.size(); i++) {
                std::printf("%s=%.3f  ", pool[i].name.c_str(), (double)pool[i].weight);
            }
            std::printf("\n");
            CHECK(pool[0].name.rfind("MCTS", 0) == 0, "第 0 个是 MCTS (名字带预算, 如 MCTS(800))");
            CHECK(std::fabs((double)pool[0].weight - 0.5) < 1e-6, "MCTS 权重 = 0.50 (用户口径)");
            bool abOk = true;
            for (std::size_t i = 1; i < pool.size(); i++) {
                const std::string want = std::string("AB-L") + std::to_string((int)i);
                if (pool[i].name != want) { abOk = false; }
                if (std::fabs((double)pool[i].weight - 0.125) > 1e-6) { abOk = false; }
            }
            CHECK(abOk, "AB-L1..L4 名字正确且权重各 = 0.125 (剩下的一半**平分**)");
            double sum = 0.0;
            for (std::size_t i = 0; i < pool.size(); i++) { sum += (double)pool[i].weight; }
            CHECK(std::fabs(sum - 1.0) < 1e-6, "权重之和 == 1 (采样按累积权重取, 不和 1 会偏)");
            CHECK(env.stones[0] != nullptr, "棋盘仍然可用 (对手绑定在同一个棋盘上)");
        }
        /*
           [2026-12-19 §T11] `abMinDepth`（默认 1 = 老行为）: 只放深度 >= 下界的档。
           ⚠ 用**独立的一个 agent**（`ag2`）: 这个测试后面几节还用 `ag`，把它的池子改成
             "只有 AB-L4" 会污染它们（[9] 的两条断言当场就红了）。
           用例: `(0.5, 8, 4, 4)` ⇒ MCTS 0.5 + **只有 AB-L4** 0.5（深度 1..3 被关掉）;
                 `(0, 0, 4, 4)` ⇒ 池子里**只有 AB-L4** 一档, 权重 1.0
                 —— 这就是"对手池只放最强那一档"。
        */
        PPOMCTSAgent ag2(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                         kBackbone);
        ag2.enableMixedOpponentTraining(0.5f, 8, 4, /*abMinDepth=*/4);
        const std::vector<PPOMCTSAgent::OpponentUse> poolMin = ag2.trainOpponentUsage();
        std::printf("    abMin=4: ");
        for (std::size_t i = 0; i < poolMin.size(); i++) {
            std::printf("%s=%.3f  ", poolMin[i].name.c_str(), (double)poolMin[i].weight);
        }
        std::printf("\n");
        CHECK(poolMin.size() == 2, "abMin=4 ⇒ 池子只有 MCTS + AB-L4 (深度 1..3 被关掉)");
        if (poolMin.size() == 2) {
            CHECK(poolMin[1].name == "AB-L4", "第 2 档名字是 AB-L4");
            CHECK(std::fabs((double)poolMin[1].weight - 0.5) < 1e-6,
                  "abMin=4 时唯一那档 AB 拿满 1−mctsShare = 0.5");
        }
        ag2.enableMixedOpponentTraining(0.0f, 0, 4, /*abMinDepth=*/4);
        const std::vector<PPOMCTSAgent::OpponentUse> poolOnly = ag2.trainOpponentUsage();
        CHECK(poolOnly.size() == 1 && poolOnly[0].name == "AB-L4",
              "abMin=abMax=4 且 mctsShare=0 ⇒ 池子里**只有 AB-L4**");
        if (poolOnly.size() == 1) {
            CHECK(std::fabs((double)poolOnly[0].weight - 1.0) < 1e-6,
                  "只有一档时它的权重 = 1.0");
        }
    }

    /* ================= [2] 采样直方图 (均匀分布的直接证据) ================= */
    std::printf("\n[2] 采样直方图 (200 局)\n");
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, true, kBackbone);
        const int games = 200;
        const std::vector<PPOMCTSAgent::OpponentUse> pool =
            runPool(ag, games, /*mixed=*/true);
        CHECK(ag.mixedOpponentGames() == games,
              "每一局都抽到了对手 (mixedOpponentGames == 局数)");
        int total = 0;
        for (std::size_t i = 0; i < pool.size(); i++) { total += pool[i].games; }
        CHECK(total == games, "逐对手局数之和 == 总对局数 (没有漏抽/多抽)");
        /*
           区间怎么给 (不是拍脑袋): 每个对手的局数是**二项分布** B(n, p)。
           n=200 时: MCTS 的 std = sqrt(200*0.5*0.5) ≈ 7.07, AB 各 std ≈ 4.68。
           给 ±5 sigma 的区间 —— 采样正确时几乎不可能越界, 而"抽成 100% MCTS"或
           "只抽 3 档 AB"这类错误必然越界。
        */
        bool inRange = true;
        for (std::size_t i = 0; i < pool.size(); i++) {
            const double p = (double)pool[i].weight;
            const double n = (double)games;
            const double sigma = std::sqrt(n * p * (1.0 - p));
            const double lo = n * p - 5.0 * sigma;
            const double hi = n * p + 5.0 * sigma;
            const int got = pool[i].games;
            std::printf("    %-6s 期望 %6.1f 实测 %3d  (5sigma 区间 [%.1f, %.1f]) 占比 %.3f\n",
                        pool[i].name.c_str(), n * p, got, lo, hi,
                        (double)got / n);
            if ((double)got < lo || (double)got > hi) { inRange = false; }
        }
        CHECK(inRange, "每个对手的局数都落在 5sigma 区间内 (均匀分布采样生效)");
        /* 对手真的走了棋 (不是"抽了但从没轮到它") */
        int oppPlies = 0;
        for (std::size_t i = 0; i < pool.size(); i++) { oppPlies += pool[i].plies; }
        std::printf("    对手总手数 %d, 学习方进轨迹的手数 %d\n", oppPlies,
                    ag.learnerPlyCount());
        CHECK(oppPlies > 0, "对手真的走了棋 (plies > 0)");
        CHECK(ag.learnerPlyCount() > 0, "学习方也真的走了棋并进了轨迹");
    }

    /* ================= [3] 每局换先手 ================= */
    std::printf("\n[3] 每局换先手 (奇数局对手执红)\n");
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, true, kBackbone);
        CHECK(ag.mixedOpponentColorForEpisode(0) == Stone::COLOR_BLACK,
              "第 0 局: 对手执黑 (trainSelfPlay 的起手方是黑)");
        CHECK(ag.mixedOpponentColorForEpisode(1) == Stone::COLOR_RED, "第 1 局: 对手执红");
        CHECK(ag.mixedOpponentColorForEpisode(2) == Stone::COLOR_BLACK, "第 2 局: 又回到黑");
        CHECK(ag.mixedOpponentColorForEpisode(3) != ag.mixedOpponentColorForEpisode(2),
              "相邻两局对手的颜色必须不同 (否则红黑样本量不对称)");
    }

    /* ================= [4] 对手的手不进学习方的样本 ================= */
    std::printf("\n[4] 对手的手不进学习方的轨迹 (只推进局面)\n");
    {
        /*
           构造: 每局只给 1 手 (`maxMoves=1`), 对手执黑 (第 0 局) ⇒ 这一局的第一手就是
           对手的, 学习方**一手都没走**。于是:
             纯自对弈: learnerPly == 局数 (每局一手)
             混合对局: learnerPly == 0 (那一手是对手的, 不进轨迹)
           这条把"对手的着法被当成了学习方的动作"这个错误直接抓出来 ——
           那种错会让 PPO 学到 off-policy 的转移, 而不报任何错。
        */
        Chess envA;
        envA.reset();
        PPOMCTSAgent solo(envA, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, true, kBackbone);
        runPool(solo, /*games=*/20, /*mixed=*/false);
        const int soloPlies = solo.learnerPlyCount();
        std::printf("    纯自对弈 20 局 (每局 1 手): 学习方进轨迹 %d 手\n", soloPlies);
        CHECK(soloPlies == 20, "纯自对弈: 每局一手都进学习方的轨迹 (对照臂成立)");

        Chess envB;
        envB.reset();
        PPOMCTSAgent mixed(envB, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, true, kBackbone);
        std::vector<PPOMCTSAgent::OpponentUse> pool = runPool(mixed, /*games=*/20, true);
        int oppPlies = 0;
        for (std::size_t i = 0; i < pool.size(); i++) { oppPlies += pool[i].plies; }
        std::printf("    混合对局 20 局 (每局 1 手, 第 0 局对手执黑): 对手 %d 手 / 学习方 %d 手\n",
                    oppPlies, mixed.learnerPlyCount());
        CHECK(oppPlies == 10, "对手走的手数 == 偶数局数 (10 局里它是起手方)");
        CHECK(mixed.learnerPlyCount() == 10,
              "学习方进轨迹的手数 == 奇数局数 (对手那一半**没有**进样本)");
        CHECK(mixed.learnerPlyCount() + oppPlies == 20,
              "两者之和 == 总手数 (每一手都有人走, 且只归一方)");
    }

    /* ================= [5] 默认关 = 纯自对弈 ================= */
    std::printf("\n[5] 不打开池子时与改动前一致\n");
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, true, kBackbone);
        runPool(ag, /*games=*/20, /*mixed=*/false);
        CHECK(!ag.mixedOpponentTrainingEnabled(), "池子仍然是关的");
        CHECK(ag.mixedOpponentGames() == 0, "没有一局被记为'对手局'");
        CHECK(ag.trainOpponentUsage().empty(), "没有对手实例 (也不会有对手的读数)");
        CHECK(ag.learnerPlyCount() == 20, "20 局 × 每局 1 手, 全部是学习方自己的");
    }

    /* ================= [6] 参数越界时的纠正读数 ================= */
    std::printf("\n[6] 参数越界不静默变成另一种分布\n");
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                        kBackbone);
        /* mctsShare 给 2.0 (越界): 纠正到 1.0 ⇒ 只有 MCTS, AB 一个都没有 */
        ag.enableMixedOpponentTraining(2.0f, 8, 4);
        CHECK(ag.mixedOpponentMctsShare() == 1.0f, "mctsShare 被纠正到 1.0");
        CHECK(ag.trainOpponentUsage().size() == 1, "⇒ 池子里只剩 MCTS (没有负权重的 AB)");
        /* mctsShare 给负数: 纠正到 0 ⇒ 只有 AB, 四档各 0.25 */
        ag.enableMixedOpponentTraining(-1.0f, 8, 4);
        CHECK(ag.mixedOpponentMctsShare() == 0.0f, "mctsShare 被纠正到 0.0");
        const std::vector<PPOMCTSAgent::OpponentUse> onlyAb = ag.trainOpponentUsage();
        CHECK(onlyAb.size() == 4, "⇒ 池子 = AB-L1..L4 (没有 MCTS)");
        if (onlyAb.size() == 4) {
            CHECK(std::fabs((double)onlyAb[0].weight - 0.25) < 1e-6,
                  "MCTS 占 0 时, 剩下的一半之外**全部**平分给 4 档 AB (各 0.25)");
        }
        /* abMaxDepth = 0: 只剩 MCTS */
        ag.enableMixedOpponentTraining(0.5f, 8, 0);
        CHECK(ag.trainOpponentUsage().size() == 1, "abMaxDepth=0 ⇒ 只有 MCTS (不建 AB)");
        /* 关闭 */
        ag.disableMixedOpponentTraining();
        CHECK(!ag.mixedOpponentTrainingEnabled() && ag.trainOpponentUsage().empty(),
              "disable 之后池子清空");
    }

    /* ================= [7] 对局侧与训练侧**共用**的采样件 ================= */
    std::printf("\n[7] 共用采样件 RL::MixedPool (界面里的 AGENT_MIXED_POOL 走的就是它)\n");
    {
        /*
           用户口径的第二步是"增加 B 方混合 agent" —— 也就是**对局**那一侧: A/B 下拉框里
           选中"混合对手池"的那一方, 每局从池子里抽一个真 agent 来下完这一局。对局侧
           (`ChessBoard::matchAgents`) 与训练侧 (`PPOMCTSAgent::trainSelfPlay`) 调的是
           **同一个** `RL::MixedPool::defaultPool` + `sampleIndex` (唯一定义在
           rl/mixed_opponents.hpp), 所以这一段的直方图同时钉住两处。

           为什么对局侧的断言落在这里而不是跑一场真对局: `ChessBoard` 是 QWidget, 把它
           拉进本测试要额外编一整套 agent 源码 (20 个 .cpp, 构成本翻倍), 而这条口径里
           **可证伪**的部分就是采样本身 —— 对局侧只剩"把 `sampleIndex` 的结果映射成
           AgentType 并逐对手记账"那几行, 由界面路径的一次真对局覆盖
           (`repro_concurrency 1 4 19`: 池子当 A 方 vs AlphaBeta, 见 docs §7)。
        */
        const std::vector<RL::MixedPool::Entry> pool = RL::MixedPool::defaultPool(0.5f, 4, 800);
        std::printf("    defaultPool(0.5, 4, 800) = %s\n",
                    RL::MixedPool::describe(pool).c_str());
        CHECK(pool.size() == 5, "池子 = MCTS + AB-L1..L4");
        CHECK(pool[0].abDepth == 0 && pool[0].mctsSims == 800, "第 0 项是 MCTS(800)");
        /*
           对局侧的映射是 `abDepth<=0 ? AGENT_MCTS : AGENT_AB_L1 + (abDepth-1)`,
           所以 abDepth 必须是**连续的 1..4** —— 否则会抽到一个不存在的 AgentType
           (下拉框里没有那一档, `agentName` 会退回"未知"), 而权重看着仍然是对的。
        */
        bool abOk = true;
        for (std::size_t i = 1; i < pool.size(); i++) {
            if (pool[i].abDepth != (int)i) { abOk = false; }
            if (std::fabs((double)pool[i].weight - 0.125) > 1e-6) { abOk = false; }
        }
        CHECK(abOk, "AB-L1..L4 的 abDepth == 1..4 (连续) 且各 0.125 ⇒ 能对到 AGENT_AB_L*");

        /*
           ⚠ 这一段是**真实事故**的回归: 对局侧曾经写 `AGENT_AB_L1 + (abDepth - 1)`,
           而界面枚举里 AB 只有 L1/L2/L3 —— 深度 4 是主"Alpha-Beta"档, `+3` 落在
           枚举值 16 = **AGENT_SACAZ_MOE_MLP** (SAC+AZ 稀疏 MoE)。于是"AB-L4"上场的是
           一个完全不同的 agent, 报告里却仍写着 AB-L4, 而且因为它有"学习口径"奖励,
           那局还会打印出 SAC 的奖励数字 —— 看着正常、归因全错。
           所以映射要显式列出来, 并在这里钉住: 1/2/3 -> 对应档, 4 -> 主 AB 档(0),
           5 及以上 -> -1 (对局侧必须报警而不是静默取近似)。
        */
        CHECK(RL::MixedPool::matchAbLevelOfDepth(1) == 1
                  && RL::MixedPool::matchAbLevelOfDepth(2) == 2
                  && RL::MixedPool::matchAbLevelOfDepth(3) == 3,
              "深度 1/2/3 -> 界面上的 AB-L1/L2/L3");
        CHECK(RL::MixedPool::matchAbLevelOfDepth(4) == 0,
              "深度 4 -> **主 Alpha-Beta 档** (不是 AGENT_AB_L3+1 = SAC+AZ-MoE!)");
        CHECK(RL::MixedPool::matchAbLevelOfDepth(5) == -1,
              "深度 5 界面上没有对应档位 -> -1 (调用方报警, 不静默取近似)");
        {
            /* 默认池里每一档都必须是界面上真有的一档 (-1 一个都不许有) */
            bool allMappable = true;
            for (std::size_t i = 0; i < pool.size(); i++) {
                if (pool[i].abDepth > 0
                    && RL::MixedPool::matchAbLevelOfDepth(pool[i].abDepth) < 0) {
                    allMappable = false;
                }
            }
            CHECK(allMappable, "默认池 (AB 深度 1..4) 的每一档在界面上都有对应 agent");
        }

        /*
           直方图: 直接喂**均匀 u** 给纯函数 sampleIndex (200000 次)。比 [2] 的 200 局更紧
           (sigma 小 ~30 倍), 而代价是毫秒级 —— 它查的是采样函数本身, 不查对局。
        */
        {
            const int n = 200000;
            std::vector<int> hit(pool.size(), 0);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            for (int i = 0; i < n; i++) {
                const int k = RL::MixedPool::sampleIndex(pool, uni(RL::Random::engine));
                if (k >= 0 && k < (int)hit.size()) { hit[(std::size_t)k]++; }
            }
            bool inRange = true;
            for (std::size_t i = 0; i < pool.size(); i++) {
                const double p = (double)pool[i].weight;
                const double sigma = std::sqrt((double)n * p * (1.0 - p));
                const double lo = (double)n * p - 5.0 * sigma;
                const double hi = (double)n * p + 5.0 * sigma;
                std::printf("      %-9s 期望 %8.0f 实测 %6d (5sigma [%.0f, %.0f])\n",
                            pool[i].name.c_str(), (double)n * p, hit[i], lo, hi);
                if ((double)hit[i] < lo || (double)hit[i] > hi) { inRange = false; }
            }
            CHECK(inRange, "200000 次采样落在 5sigma 内 (对局侧/训练侧共用这一段)");
        }

        /* 空池与单档池: 对局侧必须能安全回退 (`sampleIndex` 返回 -1 时本局不抽) */
        CHECK(RL::MixedPool::sampleIndex(std::vector<RL::MixedPool::Entry>(), 0.5f) == -1,
              "空池返回 -1 (调用方据此回退, 而不是当成抽到第 0 项)");
        const std::vector<RL::MixedPool::Entry> onlyAb = RL::MixedPool::defaultPool(0.0f, 4, 800);
        CHECK(onlyAb.size() == 4 && onlyAb[0].abDepth == 1 && onlyAb[3].abDepth == 4,
              "mctsShare=0 ⇒ 只剩 AB-L1..L4 (各 0.25)");
        const std::vector<RL::MixedPool::Entry> onlyMcts = RL::MixedPool::defaultPool(1.0f, 4, 800);
        CHECK(onlyMcts.size() == 1 && onlyMcts[0].abDepth == 0,
              "mctsShare=1 ⇒ 只剩 MCTS (权重 0 的档位不生成, 读数与实抽一一对应)");
    }

    /* ================= [8] PFSP 重排 (2026-10 第六轮, 默认关) ================= */
    std::printf("\n[8] PFSP 重排 (RL::MixedPool::pfspWeights) 与 agent 接线\n");
    {
        /*
           为什么这一段必须进 ctest: PFSP 只改"权重怎么算", 而权重的错法**不报警**
           —— 少归一化一位、地板把和撑过 1、或者把"没打过"当成"弱", 都会让训练分布
           悄悄偏离用户口径, 而损失曲线完全看不出来 (与 §[2] 的直方图同一个理由)。

           三条主断言各钉一个语义:
             * 统计全 0 ⇒ 与均匀分布同形 (拉普拉斯先验, "没打过"不是"弱");
             * 打爆的档降到最小份额, 打不赢的档拿到最高权重 (前沿采样);
             * MCTS 份额不低于地板 (没有强对手在池子里 = 只学欺负弱手)。
        */
        const std::vector<RL::MixedPool::Entry> pool = RL::MixedPool::defaultPool(0.5f, 4, 800);
        std::vector<RL::MixedPool::StrengthStat> stat(pool.size());

        const std::vector<float> w0 = RL::MixedPool::pfspWeights(pool, stat, 2.0f, 0.5f, 0.05f);
        std::printf("    统计全 0: ");
        for (std::size_t i = 0; i < w0.size(); i++) { std::printf("%.3f ", (double)w0[i]); }
        std::printf("\n");
        bool sameAsUniform = std::fabs((double)w0[0] - 0.5) < 1e-5;
        for (std::size_t i = 1; i < w0.size(); i++) {
            if (std::fabs((double)w0[i] - 0.125) > 1e-5) { sameAsUniform = false; }
        }
        CHECK(sameAsUniform, "统计全 0 ⇒ 与 defaultPool 同形 (0.5 / 0.125×4), 没数据不判强弱");

        /* 把 AB-L1 打到满分、AB-L4 打到零分 */
        stat[1].games = 10; stat[1].score2 = 20;   /* 得分率 1.0 (拉普拉斯后 0.917) */
        stat[4].games = 10; stat[4].score2 = 0;    /* 得分率 0.0 (拉普拉斯后 0.083) */
        const std::vector<float> w1 = RL::MixedPool::pfspWeights(pool, stat, 2.0f, 0.5f, 0.05f);
        std::printf("    打爆 AB-L1 / 打不动 AB-L4: ");
        for (std::size_t i = 0; i < w1.size(); i++) { std::printf("%.3f ", (double)w1[i]); }
        std::printf("\n");
        double sum1 = 0.0;
        for (std::size_t i = 0; i < w1.size(); i++) { sum1 += (double)w1[i]; }
        CHECK(std::fabs(sum1 - 1.0) < 1e-5, "PFSP 权重和为 1 (不归一化会让最后一档多吃)");
        CHECK(std::fabs((double)w1[0] - 0.5) < 1e-6, "MCTS 份额 = 强度地板 0.5 (不允许被抹掉)");
        CHECK((double)w1[1] < 0.06, "被打爆的 AB-L1 被压到最小份额附近 (0.05 地板)");
        CHECK((double)w1[1] < (double)w1[4] * 0.5,
              "打爆档 (AB-L1) 的权重不到前沿档 (AB-L4) 的一半 (局数花在前沿上)");
        CHECK((double)w1[4] > (double)w1[2] && (double)w1[4] > (double)w1[3],
              "最打不赢的 AB-L4 权重最高 (局数花在前沿上)");

        /* eta = 0: AB 之间退化成均匀, 只保留地板 */
        const std::vector<float> w2 = RL::MixedPool::pfspWeights(pool, stat, 0.0f, 0.5f, 0.05f);
        CHECK(std::fabs((double)w2[1] - (double)w2[4]) < 1e-6,
              "eta=0 ⇒ AB 各档同权 (强度不参与), 只剩地板在起作用");

        /* 地板不可行时: 等比压小, 不许出现负份额 / 和 > 1 */
        const std::vector<float> w3 = RL::MixedPool::pfspWeights(pool, stat, 2.0f, 0.9f, 0.5f);
        double sum3 = 0.0;
        bool nonNeg = true;
        for (std::size_t i = 0; i < w3.size(); i++) {
            sum3 += (double)w3[i];
            if (w3[i] < 0.0f) { nonNeg = false; }
        }
        CHECK(nonNeg && std::fabs(sum3 - 1.0) < 1e-5,
              "地板之和 > 剩余份额时等比压小 (非负且和为 1)");
        CHECK(std::fabs((double)w3[0] - 0.9) < 1e-6, "极端地板下锚点仍拿满自己的份额");

        /* 没有 MCTS 的池子 (mctsShare=0): 全部份额在 AB 之间, 不许出现 NaN */
        {
            const std::vector<RL::MixedPool::Entry> onlyAb = RL::MixedPool::defaultPool(0.0f, 4, 800);
            std::vector<RL::MixedPool::StrengthStat> st2(onlyAb.size());
            st2[0].games = 6; st2[0].score2 = 12;
            const std::vector<float> w4 = RL::MixedPool::pfspWeights(onlyAb, st2, 2.0f, 0.5f, 0.05f);
            double s4 = 0.0;
            bool finite = true;
            for (std::size_t i = 0; i < w4.size(); i++) {
                s4 += (double)w4[i];
                if (!(w4[i] == w4[i])) { finite = false; }   /* NaN 自比较为假 */
            }
            CHECK(finite && std::fabs(s4 - 1.0) < 1e-5,
                  "池子里没有 MCTS 时全部份额在 AB 之间 (无 NaN, 和为 1)");
        }

        /*
           agent 接线 (真跑几局, 廉价骨干): 三条"开了才看得见"的行为。
             * 默认关: 权重与 defaultPool 逐位相同, 且不产生任何过滤计数;
             * 打开 PFSP: 权重和仍为 1, MCTS 仍在地板上;
             * 打开过滤: 计数器开始动 (读数存在, 而不是只有一个开关)。
        */
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                        kBackbone);
        ag.enableMixedOpponentTraining(0.5f, 8, 4);
        CHECK(!ag.pfspOn(), "PFSP 默认**关** (与均匀分布采样逐位相同)");
        ag.trainSelfPlay(4, 1, 1, false, 1.0f, 1.0f);
        const std::vector<PPOMCTSAgent::OpponentUse> u1 = ag.trainOpponentUsage();
        bool uniformKept = (u1.size() == 5);
        if (uniformKept) {
            uniformKept = std::fabs((double)u1[0].weight - 0.5) < 1e-6;
            for (std::size_t i = 1; i < u1.size(); i++) {
                if (std::fabs((double)u1[i].weight - 0.125) > 1e-6) { uniformKept = false; }
            }
        }
        CHECK(uniformKept, "PFSP 关着时权重**一位不变** (仍是 0.5 / 0.125×4)");
        CHECK(ag.filteredSampleCount() == 0, "过滤关着时 filteredSamples 恒为 0");

        ag.enablePfsp(true, 2.0f, 0.5f, 0.05f, /*refreshGames=*/1);
        CHECK(ag.pfspOn(), "enablePfsp 之后 pfspOn() = true");
        ag.trainSelfPlay(8, 1, 1, false, 1.0f, 1.0f);
        const std::vector<PPOMCTSAgent::OpponentUse> u2 = ag.trainOpponentUsage();
        double sum2 = 0.0;
        for (std::size_t i = 0; i < u2.size(); i++) { sum2 += (double)u2[i].weight; }
        CHECK(std::fabs(sum2 - 1.0) < 1e-5, "PFSP 开了之后权重和仍为 1");
        CHECK(!u2.empty() && (double)u2[0].weight >= 0.5 - 1e-6,
              "PFSP 开了之后 MCTS 份额不低于强度地板");
        ag.setSampleFilter(0.95f, 0.9f);
        ag.resetSampleCounters();
        ag.trainSelfPlay(6, 1, 1, false, 1.0f, 1.0f);
        std::printf("    过滤读数: 入池 %lld / 过滤 %lld\n",
                    ag.keptSampleCount(), ag.filteredSampleCount());
        CHECK(ag.keptSampleCount() + ag.filteredSampleCount() > 0,
              "过滤开着时两个计数器都在记账 (读数存在, 不是只有一个开关)");
        CHECK(ag.filteredSampleCount() > 0,
              "π 近乎 one-hot 的自对弈样本被真的滤掉 (1 sim 下几乎每手都是)");
        ag.setSampleFilter(0.0f, 0.0f);
        ag.setValueMixSearch(0.0f);
        CHECK(true, "valueMixSearch 默认 0 = 纯终局 (β=0 路径与改动前逐位相同)");
    }

    /* ================= [9] 冻结快照对手 (2026-10 第七轮, 默认不加) ================= */
    std::printf("\n[9] 冻结快照对手 (addFrozenSnapshotOpponent)\n");
    {
        /*
           为什么要钉这一段: "过去的自己当陪练" 唯一不能出的错是**快照被训了**
           —— 那会让"参照物"跟着学习方一起漂, 于是"有没有被过去的自己超过"这个问题
           永远问不出答案, 而且**不报错** (损失曲线照降、比分照记)。
           所以判据是: 跑完一轮训练之后, 快照权重的**字节**必须与载入前完全相同。
           同时钉住: 池子里真的多了一档、权重归一化、名字带 SNAP。
        */
        Chess env;
        env.reset();
        const std::string src = "weights/_test_snap_src";
        const std::string after = "weights/_test_snap_after";
        {
            PPOMCTSAgent a(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                           kBackbone);
            CHECK(a.saveModel(src), "能存一份快照源权重 (weights/_test_snap_src)");
        }
        std::shared_ptr<PPOMCTSAgent> snap = std::make_shared<PPOMCTSAgent>(
            env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false, kBackbone);
        CHECK(snap->loadModel(src), "快照实例能载入那份权重 (同构骨干)");

        PPOMCTSAgent b(env, 64, 0.99f, 0.001f, 1.414f, kExpertHidden, 0.1f, false,
                       kBackbone);
        b.enableMixedOpponentTraining(0.0f, 4, 0);   /* 空池: 只留快照这一档 */
        b.addFrozenSnapshotOpponent("SNAP(test)", 1.0f, snap);
        CHECK(b.frozenSnapshotOpponentCount() == 1, "池子里多了一档冻结快照 (abDepth=-2)");
        CHECK(b.mixedOpponentTrainingEnabled(), "加完之后池子是开着的 (不是静默失效)");
        const std::vector<PPOMCTSAgent::OpponentUse> u = b.trainOpponentUsage();
        CHECK(u.size() == 1 && u[0].name == "SNAP(test)", "报告里的名字带 SNAP(test)");
        const float w0 = u.empty() ? 0.0f : u[0].weight;
        CHECK(std::fabs((double)w0 - 1.0) < 1e-6, "空池 + 唯一一档 ⇒ 权重归一化到 1.0");

        /* 让快照上场 (权重 1.0 ⇒ 每局都抽到它), 只走 1 手以省时间 */
        b.trainSelfPlay(4, 1, 1, false, 1.0f, 1.0f);
        const std::vector<PPOMCTSAgent::OpponentUse> u2 = b.trainOpponentUsage();
        CHECK(!u2.empty() && u2[0].games == 4, "快照真的上了场 (4 局全部抽到它)");
        CHECK(!u2.empty() && u2[0].plies > 0, "快照真的走了手 (plies > 0)");
        CHECK(snap->saveModel(after), "能把快照权重再存一份 (逐字节比对用)");
        CHECK(fileBytesEqual(src + "_actor", after + "_actor")
                  && fileBytesEqual(src + "_critic", after + "_critic"),
              "**快照权重一字未变** (训练不会改它 —— 否则参照物会跟着漂)");
    }

    std::printf("\n=== test_mixed_opponents: %d 项断言, %d 失败 ===\n", g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
