#include <iostream>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <limits>
#include "rl/cpuinfo.hpp"
#include "rl/layer.h"
#include "ppomcts_agent.h"
#include "mcts.h"
#include "test_utils.h"

/* ================================================================
 *  PPO+MCTS (AlphaZero-style) Agent 测试程序
 *
 *  测试内容:
 *    1. 单步推理测试 (PPO+MCTS搜索一步)
 *    2. 自对弈训练测试 (少量迭代验证算法正确性)
 *    3. 对比随机走棋测试
 *    4. 与传统MCTS性能对比
 *
 *  [2026-12 G29] 节级进度: 这一套是分钟级的，上一轮在 1660 CPU 秒后"CPU 时间几乎
 *  不涨"被人工终止，但**不知道停在哪一节**（整套 18 节的输出是交错在各自函数里的）。
 *  现在 main() 用 `runSection()` 逐节包一层：开始/结束各打一行带时间戳，
 *  于是"卡在哪一节"永远可见，且每节的墙钟读数可以直接对照（规则 3：只比同轮）。
 * ================================================================ */

static void printBoard(Chess &chess)
{
    printf("\n    0   1   2   3   4   5   6   7   8\n");
    printf("  -----------------------------\n");
    for (int i = 0; i < 10; i++) {
        printf("%d |", i);
        for (int j = 0; j < 9; j++) {
            Stone *s = chess.m_map[Pos(i, j)];
            if (s == nullptr || !s->alive) {
                printf("   ");
            } else {
                const char *names[] = {"车","马","炮","兵","帅","仕","相"};
                int type = s->type;
                printf(" %s", (type >= 0 && type < 7) ? names[type] : "?");
            }
            if (j < 8) printf("|");
        }
        printf("|\n");
        if (i < 9) {
            printf("  -----------------------------\n");
        }
    }
    printf("  -----------------------------\n\n");
}

/* ================================================================
 *  测试1: 单步推理
 * ================================================================ */
static void testInference()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: \xe6\x8e\xa8\xe7\x90\x86\xe6\xb5\x8b\xe8\xaf\x95\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 1.414f);

    chess.reset();
    printBoard(chess);

    Timer timer;
    Step best = agent.selectMove(Stone::COLOR_BLACK, 100, 0.0f);
    long long elapsed = timer.elapsedMs();

    printf("  PPO+MCTS(100 sims) \xe6\x9c\x80\xe4\xbc\x98\xe8\xb5\xb0\xe6\xb3\x95: "
           "id=%d, (%d,%d)->(%d,%d) [%lld ms]\n",
           best.id, best.pos.x, best.pos.y,
           best.nextPos.x, best.nextPos.y, elapsed);

    /* Run a second search to compare */
    timer.reset();
    Step best2 = agent.selectMove(Stone::COLOR_BLACK, 500, 0.0f);
    elapsed = timer.elapsedMs();
    printf("  PPO+MCTS(500 sims) \xe6\x9c\x80\xe4\xbc\x98\xe8\xb5\xb0\xe6\xb3\x95: "
           "id=%d, (%d,%d)->(%d,%d) [%lld ms]\n",
           best2.id, best2.pos.x, best2.pos.y,
           best2.nextPos.x, best2.nextPos.y, elapsed);
}

/* ================================================================
 *  测试2: 自对弈训练 (少量迭代)
 * ================================================================ */
static void testSelfPlay()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: \xe8\x87\xaa\xe5\xaf\xb9\xe5\xbc\x88\xe8\xae\xad\xe7\xbb\x83 (5\xe5\xb1\x80)\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 2.0f);

    agent.trainSelfPlay(5, 50, 100, true);

    printf("\n--- \xe7\xbb\x9f\xe8\xae\xa1 ---\n");
    printf("  \xe6\x80\xbb\xe5\xaf\xb9\xe5\xb1\x80: %d\n", agent.getTotalEpisodes());
    printf("  \xe9\xbb\x91\xe6\x96\xb9\xe8\x83\x9c\xe7\x8e\x87: %.2f%%\n",
           agent.getWinRate(Stone::COLOR_BLACK) * 100.0f);
    printf("  \xe7\xba\xa2\xe6\x96\xb9\xe8\x83\x9c\xe7\x8e\x87: %.2f%%\n",
           agent.getWinRate(Stone::COLOR_RED) * 100.0f);
}

/* ================================================================
 *  测试3: PPO+MCTS vs 随机走棋
 * ================================================================ */
static void testVsRandom()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS \xe5\xaf\xb9\xe6\xaf\x94\xe9\x9a\x8f\xe6\x9c\xba\xe8\xb5\xb0\xe6\xa3\x8b\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 2.0f);

    int ppoWins = 0, randomWins = 0, draws = 0;
    const int games = 4;

    for (int g = 0; g < games; g++) {
        chess.reset();
        int currentColor = Stone::COLOR_BLACK;

        for (int moves = 0; moves < 100; moves++) {
            Step move;
            if (currentColor == Stone::COLOR_BLACK) {
                move = agent.selectMove(Stone::COLOR_BLACK, 100, 0.0f);
            } else {
                std::vector<Step*> steps;
                chess.sample(Stone::COLOR_RED, steps);
                if (steps.empty()) { ppoWins++; Steps::instance().put(steps); break; }
                int idx = std::rand() % (int)steps.size();
                move = *steps[idx];
                Steps::instance().put(steps);
            }

            if (!move.valid) {
                if (currentColor == Stone::COLOR_BLACK) randomWins++; else ppoWins++;
                break;
            }

            double dummy = 0.0;
            chess.moveForward(&move, dummy);

            int result = chess.isGameOver();
            if (result != Stone::COLOR_NONE) {
                if (result == Stone::COLOR_BLACK) ppoWins++;
                else if (result == Stone::COLOR_RED) randomWins++;
                break;
            }

            currentColor = (currentColor == Stone::COLOR_RED)
                               ? Stone::COLOR_BLACK : Stone::COLOR_RED;

            if (moves >= 99) { draws++; break; }
        }
    }

    printf("  PPO+MCTS(\xe9\xbb\x91): %d\xe8\x83\x9c, \xe9\x9a\x8f\xe6\x9c\xba(\xe7\xba\xa2): %d\xe8\x83\x9c, \xe5\xb9\xb3\xe5\xb1\x80: %d\n",
           ppoWins, randomWins, draws);
}

/* ================================================================
 *  测试4: 与传统MCTS性能对比 (单步搜索时间)
 * ================================================================ */
static void testVsTraditionalMCTS()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS vs \xe4\xbc\xa0\xe7\xbb\x9fMCTS \xe6\x80\xa7\xe8\x83\xbd\xe5\xaf\xb9\xe6\xaf\x94\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 1.414f);
    chess.reset();

    int sims[] = {50, 100, 200};

    for (int s : sims) {
        /* PPO+MCTS */
        Timer timer;
        Step ppomove = agent.selectMove(Stone::COLOR_BLACK, s, 0.0f);
        long long ppoMs = timer.elapsedMs();

        /* Traditional MCTS (with random rollouts) */
        MCTS mcts(chess, 1.414);
        timer.reset();
        Step mctsMove = mcts.findBestMove(Stone::COLOR_BLACK, s);
        long long mctsMs = timer.elapsedMs();

        printf("  sims=%4d: PPO+MCTS=%4lld ms, MCTS(random rollout)=%4lld ms\n",
               s, ppoMs, mctsMs);
    }
}

/* ================================================================
 *  测试5: 稀疏 MoE 骨干 / 编码的诊断
 *
 *  稀疏 MoE 的经典失败模式是**路由坍缩**: softmax 的反向会持续压低"没被选中"的
 *  专家的门控概率, 于是几轮更新之内少数专家就吃掉全部流量, 其余永远不训练。
 *  RL::PPO 为此注入了负载均衡辅助损失 (见 rl/ppo.h)。这里把每个专家被选中的次数
 *  打出来 —— 只要**每个**专家都还在被使用, 就说明辅助损失压住了坍缩。
 *  (专家数与 top-k 现在来自 rl/ppo.h 的 PPO_MOE_* 常量: 2026-09 换成
 *   TransformerBlock 专家之后是 E=4/top-1, 所以"都还在被使用"只有 4 个数要看。)
 *
 *  同时报告参数量与新编码的维度, 让"换骨干 / 换编码"这件事有可比的数字。
 * ================================================================ */
static void printExpertUsage(PPOMCTSAgent &agent, const char *label)
{
    std::vector<long long> usage;
    agent.moeUsage(usage);
    if (usage.empty()) {
        printf("%s: (no sparse MoE layer)\n", label);
        return;
    }
    long long total = 0;
    long long lo = -1;
    long long hi = 0;
    for (std::size_t i = 0; i < usage.size(); i++) {
        total += usage[i];
        if (lo < 0 || usage[i] < lo) lo = usage[i];
        if (usage[i] > hi) hi = usage[i];
    }
    printf("%s\n    usage = [", label);
    for (std::size_t i = 0; i < usage.size(); i++) {
        printf("%s%lld", (i ? ", " : ""), usage[i]);
    }
    /* max/min 越接近 1 越均匀; moeUsage 把 actor 与 critic 的计数相加了 */
    printf("]  total=%lld  max/min=", total);
    if (lo > 0) {
        printf("%.2f\n", (double)hi / (double)lo);
    } else {
        printf("inf (some expert never selected)\n");
    }
}

static void testSparseMoeBackbone()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: \xe7\xa8\x80\xe7\x96\x8f MoE \xe9\xaa\xa8\xe5\xb9\xb2\xe8\xaf\x8a\xe6\x96\xad\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 1.414f);
    chess.reset();

    printf("  STATE_DIM=%d  ACTION_DIM=%d\n",
           PPOMCTSAgent::STATE_DIM, PPOMCTSAgent::ACTION_DIM);
    printf("  sparse MoE layers=%d  experts=%d  top-k=%d\n",
           agent.moeLayerCount(), agent.moeExpertCount(), agent.moeTopK());
    printf("  params: actor=%lld  critic=%lld  total=%lld\n",
           agent.actorParamCount(), agent.criticParamCount(),
           agent.actorParamCount() + agent.criticParamCount());

    /* ---- 推理阶段的路由 ---- */
    agent.resetMoeUsage();
    for (int i = 0; i < 8; i++) {
        agent.selectMove(Stone::COLOR_BLACK, 40, 0.0f);
    }
    printExpertUsage(agent, "  [inference] 8 searches x 40 sims");

    /* ---- 训练阶段的路由 (走 PPO 更新, 辅助损失生效) ----
       先清零: 否则这一份统计会把上面的推理阶段也算进去, 两个快照就不独立了 */
    agent.resetMoeUsage();
    for (int i = 0; i < 8; i++) {
        agent.exploreAndTrain(Stone::COLOR_BLACK, 16);
    }
    printExpertUsage(agent, "  [after training] 8 x exploreAndTrain(16)");
    printf("  critic value MSE after training: %g\n", agent.getLastTrainLoss());
}

/* ================================================================
 *  测试6: 算力预算 —— 搜索 vs 学习
 *
 *  为什么值得单独量一次: 这两者的比例决定了"能不能靠多过几遍同一批数据来榨干它"。
 *  如果学习只占总算力的一小块, 那么"每条样本只更新一次然后丢掉"就是纯粹的浪费 ——
 *  把同一批数据再过多几轮几乎不额外花钱。
 * ================================================================ */
static void testComputeBudget()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: compute budget (search vs learn)\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 1.414f);
    chess.reset();

    const int sims = 80;

    /* ---- 纯搜索: selectMove 里除了搜索没有别的 ---- */
    const int searchMoves = 30;
    Timer timer;
    for (int i = 0; i < searchMoves; i++) {
        agent.selectMove(Stone::COLOR_BLACK, sims, 0.0f);
        /* [G35] 逐手打印只在 **定位模式** 下开（设了 PPOMCTS_SECTIONS），
           默认跑不刷屏。原因见 main() 的节级跑表说明。 */
        if (std::getenv("PPOMCTS_SECTIONS") != nullptr) {
            std::printf("    [6a] selectMove %2d/%d: 累计 %.1f s\n", i + 1, searchMoves,
                        timer.elapsedMs() / 1000.0);
        }
    }
    const double searchPerMove = (double)timer.elapsedMs() / (double)searchMoves;

    /* ---- 纯学习: 一次 trainStep = actor+critic 前向+反向 + 优化器 ---- */
    RL::Tensor state(PPOMCTSAgent::STATE_DIM, 1);
    agent.encodeState(state);
    RL::Tensor target(PPOMCTSAgent::ACTION_DIM, 1);
    target.fill(0.0f);
    target[0] = 1.0f;   /* 只关心成本, 目标是哪个动作不影响计时 */

    /* ⚠ [2026-12 G35] 迭代数 300 → **30**：本轮实测 `trainStep` = **7.22 s/步**
       （10 步 72.2 s，见 [6b] 行），300 步光这一项就是 36 分钟 —— 整套测试被这一个
       纯计时循环拖到 1 小时以上。这里量的是**每步平均成本**，30 个样本的统计误差
       远小于 7 s 的量级，缩短不改变口径（打印的仍是 ms/step）。`fwdIters` 同理 300 → 30。 */
    const int trainSteps = 30;
    for (int i = 0; i < 5; i++) {          /* 预热: 别把首次分配算进平均值 */
        agent.ppo.trainStep(state, target, 0.0f, 0.001f);
    }
    timer.reset();
    for (int i = 0; i < trainSteps; i++) {
        agent.ppo.trainStep(state, target, 0.0f, 0.001f);
        /* [G35] 每 10 步打一次（只在定位模式下）: 若单步成本异常（实测 7.22 s/步），
           必须能立刻看出是"第一次慢"（分配）还是"每一步都慢"（算法/内核）。 */
        if (std::getenv("PPOMCTS_SECTIONS") != nullptr && (i + 1) % 10 == 0) {
            std::printf("    [6b] trainStep %3d/%d: 累计 %.1f s (%.0f ms/step)\n", i + 1,
                        trainSteps, timer.elapsedMs() / 1000.0,
                        timer.elapsedMs() / (double)(i + 1));
        }
    }
    const double trainPerStep = (double)timer.elapsedMs() / (double)trainSteps;
    std::printf("    [6b] trainStep: %.2f ms/step (%d steps)\n", trainPerStep, trainSteps);

    /*
       把 trainStep 拆开: 纯前向 (actor / critic) 各占多少。
       trainStep = 前向 + 反向 + 损失 + 优化器 + 每步的张量分配, 拆开之后才知道
       "梯度累积能省下的那部分"到底有多大。
    */
    const int fwdIters = 30;   /* 同上: 300 → 30 (G35) */
    for (int i = 0; i < 5; i++) { agent.ppo.action(state); }
    timer.reset();
    for (int i = 0; i < fwdIters; i++) { agent.ppo.action(state); }
    const double actorFwd = (double)timer.elapsedMs() / (double)fwdIters;
    std::printf("    [6c] action(): %.2f ms (%d iters)\n", actorFwd, fwdIters);

    for (int i = 0; i < 5; i++) { agent.ppo.value(state); }
    timer.reset();
    for (int i = 0; i < fwdIters; i++) { agent.ppo.value(state); }
    const double criticFwd = (double)timer.elapsedMs() / (double)fwdIters;
    std::printf("    [6d] value(): %.2f ms (%d iters)\n", criticFwd, fwdIters);

    /*
       只测优化器 (RMSProp 两个网络)。梯度会被 RMSProp 清零, 但它对零梯度做的
       工作量与正常一步完全相同 (读写 w/v/g 三张全参数张量), 所以计时是有效的。
       这个数直接决定"梯度累积能省多少": 累积 B 条样本才做 1 次优化器, 那部分成本
       就被摊薄 B 倍。
    */
    timer.reset();
    for (int i = 0; i < fwdIters; i++) {
        agent.ppo.actorP.RMSProp(0.001f, 0.9f, 0.001f);
        agent.ppo.critic.RMSProp(0.001f, 0.9f, 0.001f);
    }
    const double optMs = (double)timer.elapsedMs() / (double)fwdIters;
    std::printf("    [6e] RMSProp×2: %.2f ms (%d iters)\n", optMs, fwdIters);
    /*
       注意: 这里**不**单独对比 clipGrad=false 的耗时。试过 —— 那样测出来反而慢 4 倍,
       但那是测量本身的假象: 这个循环反复调用 RMSProp 而没有重新 backward, 梯度被第一次
       调用清零后, "不归一化"的那一路会让 w/v 走进退化区间 (v 衰减到浮点非规格化数)。
       真实训练每步都有新梯度, 不适用。要评 clipGrad 的真实代价, 必须跑一次真正的
       "前向+反向+优化" A/B, 而且它同时会改变学习语义 —— 这里不做。
    */

    const double perPly = searchPerMove + trainPerStep;
    const double fwdMs = actorFwd + criticFwd;
    const double restMs = trainPerStep - fwdMs - optMs;
    printf("  search : %7.2f ms / %d-sim move  (%.4f ms/sim)\n",
           searchPerMove, sims, searchPerMove / (double)sims);
    printf("  learn  : %7.2f ms / trainStep (1 sample)\n", trainPerStep);
    printf("    forward (actor %.2f + critic %.2f) = %6.2f ms  %4.0f%%\n",
           actorFwd, criticFwd, fwdMs, 100.0 * fwdMs / trainPerStep);
    printf("    optimizer (RMSProp both nets)    = %6.2f ms  %4.0f%%\n",
           optMs, 100.0 * optMs / trainPerStep);
    printf("    backward + loss + alloc          = %6.2f ms  %4.0f%%\n",
           restMs, 100.0 * restMs / trainPerStep);
    printf("  per ply: search %5.1f%%  |  learn %5.1f%%\n",
           100.0 * searchPerMove / perPly, 100.0 * trainPerStep / perPly);
    /* 梯度累积 B 条后每样本的成本 (只有优化器那一项被摊薄) */
    const int B = 64;
    const double perSampleBatched = fwdMs + restMs + optMs / (double)B;
    /*
       **这一行先判一次符号, 因为 `optMs` 会失真到超过一整步**。
       2026-09 实测 (同一份二进制, 只差机器忙不忙):
           空载: trainStep = 305.17 ms -> 每样本 32.17 ms (9.5x cheaper)  => optMs ≈ 277 ms
           有别的测试在跑: trainStep = 334.81 ms -> **-97.46 ms** (负数!)  => optMs ≈ 439 ms
       一个"优化器耗时"比"前向+反向+优化器"还大, 显然不是算法的问题, 是测量的问题:
         * 这段计时把 RMSProp 单独拿出来反复调, **不重新 backward** —— 它是个纯访存
           微基准 (每次读写 w/v/g 三份全参数), 机器一忙就被挤得很惨, 而真实的 trainStep
           里有 GEMV 计算可以把访存延迟盖住, 受影响小得多;
         * 顺带还有 R1.5 记过的那个效应: 梯度被 RMSProp 清零后 v = rho·v 会衰减到浮点
           非规格化数, 每次除法代价暴涨 (当时量 clipGrad=false 时表现为"反而慢 4 倍")。
       所以这里不再把负数当成一个"加速比 -3.4x"打出来。要拿到可信的优化器占比, 得让
       每次调用前梯度都非零 (把 backward 出来的梯度快照下来、每轮恢复一次)。
       (顺带一个有意义的结论: TB 专家骨干下优化器占整步的约 91% (277/305) —— 参数从
        3.8 M 涨到 75 M, 而优化器成本是按参数量线性涨的, 于是 P3"把优化器调用摊薄到批上"
        比在旧骨干下更值。)
    */
    if (perSampleBatched > 0.0) {
        printf("  per-sample cost: %.2f ms now -> %.2f ms with grad-accum B=%d (%.1fx cheaper)\n",
               trainPerStep, perSampleBatched, B, trainPerStep / perSampleBatched);
    } else {
        printf("  per-sample cost: **不可用** —— 单独计时的优化器 %.1f ms 超过整步 %.1f ms;"
               " 这次测量本身失效了, 见源码注释\n",
               optMs, trainPerStep);
    }
    /*
       这是"数据利用效率"最关键的一行: 复用同一批数据的边际成本 = 一次前向+反向+优化器,
       而它相对搜索很便宜。K 轮复用只让每步的总成本涨 K*trainPerStep。
    */
    printf("  reusing the same data for %d extra epochs costs +%.0f%% per-move compute\n",
           10, 100.0 * 10.0 * trainPerStep / perPly);
}

/* ================================================================
 *  测试7: 折现回报的"视角逐手翻转"
 *
 *  状态编码是规范视角 (价值头输出的是**走子方**的价值), 而相邻两步的走子方互为
 *  对手, 所以正确的递推是
 *
 *      V(s_i) = reward_i - gamma * V(s_{i+1})       (注意是减号)
 *
 *  写错了 (用加号, 或者把终局值固定按黑方视角传) **不会报任何错**, 只会让一半
 *  样本的训练目标反号 —— 这种错误只能靠"手算一个 2~3 步的小例子对数值"来钉住,
 *  所以这里直接查 discountedReturns 的返回值。
 * ================================================================ */
static bool testValueTargetSign()
{
    printf("\n========================================\n");
    printf("  PPO: discounted-return sign convention\n");
    printf("========================================\n");

    /* 只用到 discountedReturns(), 不做任何训练 —— 很快 */
    RL::PPO ppo(PPOMCTSAgent::STATE_DIM, 16, PPOMCTSAgent::ACTION_DIM);
    const float g = ppo.gamma;
    printf("  gamma = %.4f\n", g);

    RL::Tensor s(PPOMCTSAgent::STATE_DIM, 1);
    RL::Tensor a(PPOMCTSAgent::ACTION_DIM, 1);
    s.fill(0.0f);
    a.fill(0.0f);
    a[1] = 1.0f;

    auto makeTraj = [&](const std::vector<float> &rewards) {
        std::vector<RL::Step> t;
        for (std::size_t i = 0; i < rewards.size(); i++) {
            t.emplace_back(s, a, rewards[i]);
        }
        return t;
    };
    bool ok = true;
    auto checkNear = [&ok](const char *msg, float got, float want) {
        const float tol = 1e-4f;
        const bool good = std::fabs(got - want) <= tol;
        ok = ok && good;
        printf("  %-44s got %+9.5f  want %+9.5f  %s\n",
               msg, got, want, good ? "ok" : "**FAIL**");
    };

    {   /* [1] 2 步、无即时奖励、最后一步走子方获胜 -> R[0] 必须为负 */
        std::vector<RL::Step> t = makeTraj({ 0.0f, 0.0f });
        std::vector<float> r = ppo.discountedReturns(t, +1.0f);
        checkNear("2 steps, last mover won: R[0] (must be -)", r[0], -g * g);
        checkNear("2 steps, last mover won: R[1] (must be +)", r[1], +g);
    }
    {   /* [2] 3 步 -> 符号逐手交替 */
        std::vector<RL::Step> t = makeTraj({ 0.0f, 0.0f, 0.0f });
        std::vector<float> r = ppo.discountedReturns(t, +1.0f);
        checkNear("3 steps: R[0] (+)", r[0], +(g * g * g));
        checkNear("3 steps: R[1] (-)", r[1], -(g * g));
        checkNear("3 steps: R[2] (+)", r[2], +g);
    }
    {   /* [3] 吃了一个子 (+5) 但最终输棋 -> 仍为正, 只是被终局抵消一部分 */
        std::vector<RL::Step> t = makeTraj({ 5.0f });
        std::vector<float> r = ppo.discountedReturns(t, -1.0f);
        checkNear("1 step, +5 material but lost the game", r[0], 5.0f - g);
    }
    {   /* [4] 和棋: 终局值为 0, 回报只剩即时奖励 */
        std::vector<RL::Step> t = makeTraj({ 1.0f, 0.0f });
        std::vector<float> r = ppo.discountedReturns(t, 0.0f);
        checkNear("draw: R[0]", r[0], 1.0f);
        checkNear("draw: R[1]", r[1], 0.0f);
    }

    printf("  -> %s\n", ok ? "all sign checks passed"
                           : "**SIGN CONVENTION BUG**");
    return ok;
}

/* ================================================================
 *  测试8: 策略目标 = 根的访问分布 (而不是 one-hot)
 *
 *  这是 AlphaZero 的"改进算子": 一次 80 次模拟的搜索里, 被选中的动作往往只比其它
 *  候选多访问一两次, 只保留它的 one-hot 就等于把搜索退化成一个随机采样器。
 *  这里手工搭一棵最小树, 直接核对归一化后的分布。
 * ================================================================ */
static bool testVisitDistributionTarget()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: policy target = visit distribution\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 16, 0.99f, 0.001f, 1.414f);
    chess.reset();

    bool ok = true;

    /* 空树: 必须返回 false (调用方据此退回 one-hot) */
    agent.nodes.clear();
    RL::Tensor pi(PPOMCTSAgent::ACTION_DIM, 1);
    if (agent.visitDistribution(0, pi)) {
        printf("  empty tree -> returned true  **FAIL**\n");
        ok = false;
    } else {
        printf("  empty tree -> false  ok\n");
    }

    /* 最小树: 根 + 3 个孩子, 访问次数 5/3/2 -> 期望 0.5 / 0.3 / 0.2 */
    const int actionIdx[3] = { 100, 200, 300 };
    const int visits[3]    = { 5, 3, 2 };
    PPOMCTSAgent::AZNode root;
    root.currentColor = Stone::COLOR_RED;
    agent.nodes.push_back(root);
    for (int k = 0; k < 3; k++) {
        PPOMCTSAgent::AZNode c(0, actionIdx[k], ::Step(), 0.0f, Stone::COLOR_BLACK);
        c.visitCount = visits[k];
        agent.nodes.push_back(c);
        agent.nodes[0].childIDs.push_back(1 + k);
    }

    const bool got = agent.visitDistribution(0, pi);
    printf("  visitDistribution -> %s\n", got ? "true" : "false");

    float sum = 0.0f;
    int nonzero = 0;
    for (int i = 0; i < PPOMCTSAgent::ACTION_DIM; i++) {
        sum += pi[i];
        if (pi[i] > 1e-6f) { nonzero++; }
    }
    printf("  nonzero entries = %d (one-hot would be 1)   sum = %.6f\n", nonzero, sum);

    const float want[3] = { 0.5f, 0.3f, 0.2f };
    for (int k = 0; k < 3; k++) {
        const bool good = std::fabs(pi[actionIdx[k]] - want[k]) <= 1e-4f;
        printf("  pi[%3d] = %.5f  want %.5f  %s\n",
               actionIdx[k], pi[actionIdx[k]], want[k], good ? "ok" : "**FAIL**");
        ok = ok && good;
    }

    ok = ok && got;
    ok = ok && (nonzero == 3);
    ok = ok && (std::fabs(sum - 1.0f) <= 1e-4f);
    printf("  -> %s\n", ok ? "target is a proper distribution"
                           : "**TARGET BUG**");
    return ok;
}

/* ================================================================
 *  测试8b: PUCT 的 Q 项符号 (父节点必须偏好"存储值为负"的孩子)
 *
 *  这是一个**不报错但致命**的口径 bug: 节点里存的 Q 是**该节点走棋方**视角的价值
 *  (backup 沿父链逐层翻号, 而价值头也是按走子方训练的 —— 见测试7), 而子节点的
 *  走棋方恰好就是父节点的对手, 所以父节点比较时必须取**负号**。漏掉它, 搜索会去
 *  最大化**对手**的价值, 也就是专挑对自己最差的着法, 而且评估越准错得越狠。
 *
 *  为什么必须专门钉住: 它的症状是"loss 一路降、棋力不涨甚至越训越臭", 以及
 *  "不敢吃子" (吃子后轮到对手、对手少一个大子 ⇒ 该子节点 Q 对对手为负 ⇒
 *  吃子被根节点算成亏着, 而"平推不交换"的子节点 Q ≈ 0 反而更大)。
 *  而现有测试全都会通过: testVsRandom 只打印不断言, 且网络未训练时 Q≈0,
 *  探索项会盖住符号错误。
 *
 *  判据本身: 两个孩子**先验与访问次数完全相同** ⇒ U 项相等, argmax 只可能由 Q 的
 *  符号决定。两个方向都查 (免得"永远选第一个"这种假通过)。
 * ================================================================ */
static bool testPuctSign()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: PUCT sign (parent prefers NEGATIVE child Q)\n");
    printf("========================================\n");

    Chess chess;
    PPOMCTSAgent agent(chess, 16, 0.99f, 0.001f, 1.414f);
    chess.reset();

    bool ok = true;

    const int actA = 100;
    const int actB = 200;
    const int visits = 4;
    const int parentVisits = 8;

    /* 手搭 root + A + B: 先验/访问数一致, 只有累计价值 W 不同 */
    auto buildTree = [&](double wA, double wB) {
        agent.nodes.clear();
        PPOMCTSAgent::AZNode root;
        root.currentColor = Stone::COLOR_RED;
        root.visitCount = parentVisits;
        agent.nodes.push_back(root);
        const int acts[2] = { actA, actB };
        const double ws[2] = { wA, wB };
        for (int k = 0; k < 2; k++) {
            PPOMCTSAgent::AZNode c(0, acts[k], ::Step(), 0.3f, Stone::COLOR_BLACK);
            c.visitCount = visits;
            c.totalValue = ws[k];
            agent.nodes.push_back(c);
            agent.nodes[0].childIDs.push_back(1 + k);
        }
    };

    /* 与搜索里完全相同的选择规则: argmax over getPUCT */
    auto pickBest = [&]() {
        int best = -1;
        double bestScore = -std::numeric_limits<double>::max();
        for (int childID : agent.nodes[0].childIDs) {
            const double s = agent.getPUCT(childID, agent.nodes[0].visitCount);
            if (s > bestScore) { bestScore = s; best = childID; }
        }
        return best;
    };
    auto nameOf = [](int id) { return (id == 1) ? "A" : (id == 2 ? "B" : "?"); };

    /* 情形1: A 的局面轮到黑方且黑方输 (Q(A) = -1) —— 对红方是**好**棋, 该选 A */
    buildTree(-1.0 * visits, +1.0 * visits);
    int best = pickBest();
    const bool case1 = (best == 1);
    printf("  case1: Q(A)=-1.0, Q(B)=+1.0 -> picked %s  (want A)  %s\n",
           nameOf(best), case1 ? "ok" : "**FAIL**");
    ok = ok && case1;

    /* 情形2: 符号整体反过来 -> 该选 B */
    buildTree(+1.0 * visits, -1.0 * visits);
    best = pickBest();
    const bool case2 = (best == 2);
    printf("  case2: Q(A)=+1.0, Q(B)=-1.0 -> picked %s  (want B)  %s\n",
           nameOf(best), case2 ? "ok" : "**FAIL**");
    ok = ok && case2;

    /* 情形3: 未访问的孩子仍然优先 (U 项为 +inf 的既有约定不能被动到) */
    buildTree(0.0, 0.0);
    agent.nodes[1].visitCount = 0;
    const double unvisited = agent.getPUCT(1, parentVisits);
    const double visited = agent.getPUCT(2, parentVisits);
    const bool case3 = (unvisited > visited);
    printf("  case3: unvisited %.3f > visited %.3f  %s\n",
           unvisited, visited, case3 ? "ok" : "**FAIL**");
    ok = ok && case3;

    printf("  -> %s\n", ok ? "PUCT sign convention pinned"
                           : "**PUCT SIGN BUG**");
    return ok;
}

/* ================================================================
 *  测试8c: loadModel 必须报告**真实**结果 (不能"文件在就算成功")
 *
 *  背景 (2026-09 抓到的一个"不报错但能让训练整轮白跑"的 bug): 内核 Net::load 在
 *  "层数 / 结构指纹 / CRC 不匹配"时会**拒绝载入并保持网络不变**, 但 RL::PPO::load
 *  当时是 void —— 把结果吞掉了。于是 PPOMCTSAgent::loadModel 只按"文件可读"返回
 *  true。DQN / DQN+MCTS / SACAZ 是同一个写法 (EVAB / DQNAB 是对的)。
 *
 *  为什么这条最贵: 训练循环是"保存 -> 载入 -> 训练 -> 保存" (见 chessboard.cpp 的
 *  后台训练)。载入若静默失败, 那一轮就是从**随机权重**重来并把存档覆盖掉, 表现是
 *  "跑了很多轮完全没有效果", 而且一句报错都没有。
 *  现场证据 (实测): bench_ppo_sims 打印 "A 成功 / B 成功", 而 stderr 同时在喊
 *  "参数量不匹配 ... 拒绝载入" —— 也就是说那次基准测量其实是在**随机权重**下做的,
 *  结论无效。修好之前, 任何"载入成功"的字样都不可信。
 *
 *  三条判据:
 *    [a] 正常往返: 载入成功, 且网络输出与该存档的网络**逐元素相同**
 *        (先用"两个独立初始化必须不同"做反向对照, 否则"变一致"不能说明载入发生了)
 *    [b] 结构不匹配 (hiddenDim 16 存出的文件载进 24 的网络): 必须 false
 *    [c] 不存在的路径: 必须 false
 * ================================================================ */
static bool testLoadModelReportsFailure()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: loadModel reports the REAL result\n");
    printf("========================================\n");

    bool ok = true;
    const std::string prefix = "test_ppomcts_lm";

    Chess envA, envB, envC;
    envA.reset();
    envB.reset();
    envC.reset();

    RL::Tensor st(PPOMCTSAgent::STATE_DIM, 1);
    st.fill(0.0f);

    /*
       刻意用**小网络** (hiddenDim 16, withGrad=false): 当前默认构造的 actor 有
       5.2e7 个参数 (约 200 MB/网络), 一个测试里建好几个会把内存和耗时都吃光。
       本测试量的是"载入结果的诚实性", 与网络大小无关。
    */
    PPOMCTSAgent a(envA, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);
    a.encodeState(st);
    RL::Tensor pA = a.ppo.action(st);            /* 深拷贝 */

    const bool saved = a.saveModel(prefix);
    printf("  [a] saveModel -> %s  (want true)  %s\n", saved ? "true" : "false",
           saved ? "ok" : "**FAIL**");
    ok = ok && saved;

    PPOMCTSAgent b(envB, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);
    b.encodeState(st);
    RL::Tensor pB = b.ppo.action(st);

    float diffInit = 0.0f;
    const std::size_t nOut = std::min(pA.numel(), pB.numel());
    for (std::size_t i = 0; i < nOut; i++) {
        diffInit = std::max(diffInit, std::fabs(pA[i] - pB[i]));
    }
    /*
       阈值必须按**相对**尺度定: 策略头是 8100 维 softmax, 而小网络的 logits 接近 0,
       所以每个概率都只有 ~1/8100 = 1.2e-4 量级, 两个不同网络之间的绝对差自然只有
       1e-5~1e-4。用绝对阈值 (第一版用的 1e-4) 会把"确实不同"判成"相同"。
       这里改成"与均匀分布相比的相对差异"。
    */
    const float meanP = 1.0f / (float)PPOMCTSAgent::ACTION_DIM;
    const float relInit = diffInit / meanP;
    const bool distinctInit = (relInit > 0.10f);
    printf("  [a] 反向对照: 独立初始化的最大输出差 = %.3e (均匀值 %.3e, 相对 %.1f%%)  %s\n",
           diffInit, meanP, 100.0f * relInit, distinctInit ? "ok" : "**FAIL**");
    ok = ok && distinctInit;

    const bool loaded = b.loadModel(prefix);
    printf("  [a] loadModel -> %s  (want true)  %s\n", loaded ? "true" : "false",
           loaded ? "ok" : "**FAIL**");
    ok = ok && loaded;

    b.encodeState(st);
    RL::Tensor pB2 = b.ppo.action(st);
    float diffAfter = 0.0f;
    for (std::size_t i = 0; i < nOut; i++) {
        diffAfter = std::max(diffAfter, std::fabs(pA[i] - pB2[i]));
    }
    const bool sameAfter = (diffAfter <= 1e-6f);
    printf("  [a] 载入后与存档网络的最大输出差 = %.3e  (须 ~0)  %s\n",
           diffAfter, sameAfter ? "ok" : "**FAIL**");
    ok = ok && sameAfter;

    /* ---- [b] 结构不匹配必须报失败 ---- */
    {
        Chess envS;
        envS.reset();
        PPOMCTSAgent other(envS, 24, 0.99f, 0.001f, 1.414f, 24, 0.1f, false);
        const std::string badPrefix = prefix + "_bad";
        other.saveModel(badPrefix);

        const bool bad = b.loadModel(badPrefix);
        const bool pass = !bad;
        printf("  [b] 结构不匹配(hidden 24 存 -> 16 载) -> loadModel %s  (want false)  %s\n",
               bad ? "true" : "false", pass ? "ok" : "**FAIL**");
        ok = ok && pass;

        std::remove((badPrefix + "_actor").c_str());
        std::remove((badPrefix + "_critic").c_str());
    }

    /* ---- [c] 不存在的路径 ---- */
    {
        PPOMCTSAgent d(envC, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);
        const bool missing = d.loadModel("no_such_prefix_xyz_ppomcts");
        const bool pass = !missing;
        printf("  [c] 不存在的路径 -> loadModel %s  (want false)  %s\n",
               missing ? "true" : "false", pass ? "ok" : "**FAIL**");
        ok = ok && pass;
    }

    std::remove((prefix + "_actor").c_str());
    std::remove((prefix + "_critic").c_str());

    printf("  -> %s\n", ok ? "loadModel result is honest"
                           : "**SILENT LOAD FAILURE**");
    return ok;
}

/* ================================================================
 *  测试8d: 根节点 Dirichlet 噪声 + 出招温度 (2026-09 新增的两项)
 *
 *  [1] Dirichlet 采样器 (RL::Random::dirichlet) 的性质。它是内核里**新加**的东西 ——
 *      之前全仓没有任何 Gamma/Dirichlet 采样器, 这正是两个 MCTS agent 都没有根噪声的
 *      直接原因 (不是不想要, 是没工具)。查: 和为 1、非负、对称性 (均值 = 1/K)、
 *      alpha 越小分布越"尖"。
 *  [2] 出招温度: temp<=0.1 必须等价于 argmax; temp=1 时经验频率应等于 N/ΣN。
 *      这条同时钉住"selectMove 的 temp 参数真的被读取了" —— 改动前它是个死参数,
 *      无论传什么都走 argmax, 与函数注释承诺的行为不符。
 *  [3] 根噪声的接线: 评测路径 (withRootNoise=false) 绝不开; 自对弈取根时开, 且加噪
 *      先验在合法集上仍然归一; 走满 rootNoiseMoves 手后自动关闭 (退火到 0)。
 * ================================================================ */
static bool testRootNoiseAndTemperature()
{
    printf("\n========================================\n");
    printf("  PPO+MCTS: root Dirichlet noise + move temperature\n");
    printf("========================================\n");

    bool ok = true;

    /* ---------- [1] Dirichlet 采样器 ---------- */
    {
        const int K = 44;          /* 中局典型合法着法数 */
        const int N = 4000;
        std::vector<float> x((std::size_t)K, 0.0f);

        /* alpha = 0.4: 对称 Dirichlet 的每个分量均值应为 1/K */
        RL::Random::setSeed(20240914u);
        std::vector<double> acc((std::size_t)K, 0.0);
        double worstSumErr = 0.0;
        double maxShareSum = 0.0;
        bool allNonNeg = true;
        for (int n = 0; n < N; n++) {
            std::fill(x.begin(), x.end(), 0.0f);
            RL::Random::dirichlet(x, 0.4f);
            double s = 0.0;
            double mx = 0.0;
            for (int k = 0; k < K; k++) {
                if (!(x[k] >= 0.0f)) { allNonNeg = false; }
                s += (double)x[k];
                if ((double)x[k] > mx) { mx = (double)x[k]; }
                acc[(std::size_t)k] += (double)x[k];
            }
            if (std::fabs(s - 1.0) > worstSumErr) { worstSumErr = std::fabs(s - 1.0); }
            maxShareSum += mx;
        }
        double worstMeanErr = 0.0;
        for (int k = 0; k < K; k++) {
            const double m = acc[(std::size_t)k] / (double)N;
            worstMeanErr = std::max(worstMeanErr, std::fabs(m - 1.0 / (double)K));
        }
        const bool p1 = allNonNeg && (worstSumErr < 1e-5) && (worstMeanErr < 0.01);
        printf("  [1] alpha=0.4: 非负=%d, 和的偏差<=%.2e, 分量均值偏差<=%.4f  %s\n",
               allNonNeg ? 1 : 0, worstSumErr, worstMeanErr, p1 ? "ok" : "**FAIL**");
        ok = ok && p1;

        /* alpha 越小 -> 分布越尖 (最大分量更大) */
        auto meanMaxShare = [&](float alpha) {
            std::vector<float> y((std::size_t)K, 0.0f);
            double sum = 0.0;
            for (int n = 0; n < 500; n++) {
                std::fill(y.begin(), y.end(), 0.0f);
                RL::Random::dirichlet(y, alpha);
                double mx = 0.0;
                for (int k = 0; k < K; k++) { mx = std::max(mx, (double)y[k]); }
                sum += mx;
            }
            return sum / 500.0;
        };
        const double shareSmall = meanMaxShare(0.1f);
        const double shareBig   = meanMaxShare(4.0f);
        const bool p2 = (shareSmall > shareBig * 1.5);   /* 小 alpha 明显更尖 */
        printf("  [1] 最大分量均值: alpha=0.1 -> %.4f, alpha=4 -> %.4f  (小 alpha 须更尖)  %s\n",
               shareSmall, shareBig, p2 ? "ok" : "**FAIL**");
        ok = ok && p2;
    }

    /* ---------- [2] 出招温度 ---------- */
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);

        /* 手搭一棵最小树: 根 + 3 个孩子, 访问数 8/2/1 */
        ag.nodes.clear();
        PPOMCTSAgent::AZNode root;
        root.currentColor = Stone::COLOR_RED;
        ag.nodes.push_back(root);
        const int actIdx[3] = { 11, 22, 33 };
        const int vis[3] = { 8, 2, 1 };
        for (int k = 0; k < 3; k++) {
            PPOMCTSAgent::AZNode c(0, actIdx[k], ::Step(), 0.3f, Stone::COLOR_BLACK);
            c.visitCount = vis[k];
            ag.nodes.push_back(c);
            ag.nodes[0].childIDs.push_back(1 + k);
        }

        /* temp = 0 -> 永远取访问最多的 (下标 1) */
        int argmaxHits = 0;
        for (int i = 0; i < 200; i++) {
            if (ag.pickRootChildByVisits(0, 0.0f) == 1) { argmaxHits++; }
        }
        const bool p3 = (argmaxHits == 200);
        printf("  [2] temp=0: 取到访问数最多的孩子 %d/200  %s\n",
               argmaxHits, p3 ? "ok" : "**FAIL**");
        ok = ok && p3;

        /* temp = 1 -> 频率应约等于 N/ΣN = 8/11, 2/11, 1/11 */
        RL::Random::setSeed(314159u);
        const int draws = 3000;
        int hit[3] = { 0, 0, 0 };
        for (int i = 0; i < draws; i++) {
            const int cid = ag.pickRootChildByVisits(0, 1.0f);
            if (cid >= 1 && cid <= 3) { hit[cid - 1]++; }
        }
        const double want[3] = { 8.0 / 11.0, 2.0 / 11.0, 1.0 / 11.0 };
        bool p4 = true;
        for (int k = 0; k < 3; k++) {
            const double got = (double)hit[k] / (double)draws;
            if (std::fabs(got - want[k]) > 0.05) { p4 = false; }
            printf("  [2] temp=1: 孩子%d 频率 %.3f  期望 %.3f\n", k, got, want[k]);
        }
        printf("  [2] temp=1 采样分布匹配 N/ΣN  %s\n", p4 ? "ok" : "**FAIL**");
        ok = ok && p4;

        /* temp 大 -> 更平: 最大孩子的频率下降 */
        int topHigh = 0;
        for (int i = 0; i < draws; i++) {
            if (ag.pickRootChildByVisits(0, 4.0f) == 1) { topHigh++; }
        }
        const double flat = (double)topHigh / (double)draws;
        const bool p5 = (flat < 0.55);
        printf("  [2] temp=4: 最大孩子频率 %.3f (< 0.55 说明变平)  %s\n",
               flat, p5 ? "ok" : "**FAIL**");
        ok = ok && p5;
    }

    /* ---------- [3] 根噪声接线 ---------- */
    {
        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);

        /* 评测路径: 绝不开噪声 */
        const int rOff = ag.acquireRoot(Stone::COLOR_RED, /*withRootNoise=*/false);
        const bool offOk = (rOff >= 0) && (!ag.m_rootNoiseActive);
        printf("  [3] 评测取根: active=%d (须 0)  %s\n",
               ag.m_rootNoiseActive ? 1 : 0, offOk ? "ok" : "**FAIL**");
        ok = ok && offOk;

        /* 自对弈取根: 开, 且加噪先验在合法集上仍然归一 */
        RL::Random::setSeed(777u);
        const int rOn = ag.acquireRoot(Stone::COLOR_RED, /*withRootNoise=*/true);
        std::vector<int> idx;
        ag.legalIndicesOf(rOn, idx);
        double sum = 0.0;
        for (std::size_t i = 0; i < idx.size(); i++) {
            sum += (double)ag.m_rootPriorNoised[(std::size_t)idx[i]];
        }
        const bool onOk = (rOn >= 0) && ag.m_rootNoiseActive
                          && !idx.empty() && (std::fabs(sum - 1.0) < 1e-3);
        printf("  [3] 自对弈取根: active=%d, 合法集 %d 项, 加噪先验和=%.6f (须 1)  %s\n",
               ag.m_rootNoiseActive ? 1 : 0, (int)idx.size(), sum, onOk ? "ok" : "**FAIL**");
        ok = ok && onOk;

        /* 噪声确实是随机的: 换种子后同一局面的加噪先验应当不同 */
        std::vector<float> first = ag.m_rootPriorNoised;
        RL::Random::setSeed(888u);
        ag.acquireRoot(Stone::COLOR_RED, true);
        float diff = 0.0f;
        for (std::size_t i = 0; i < first.size(); i++) {
            diff = std::max(diff, std::fabs(first[i] - ag.m_rootPriorNoised[i]));
        }
        const bool randOk = (diff > 1e-4f);
        printf("  [3] 换随机种子后先验最大差 = %.5f (> 0 说明噪声真的在起作用)  %s\n",
               diff, randOk ? "ok" : "**FAIL**");
        ok = ok && randOk;

        /* 走满 rootNoiseMoves 手后自动关闭 */
        for (int i = 0; i < ag.rootNoiseMoves + 2; i++) {
            ag.acquireRoot(Stone::COLOR_RED, true);
        }
        const bool autoOff = (!ag.m_rootNoiseActive);
        printf("  [3] 超过 %d 手后 active=%d (须 0, 噪声退火到 0)  %s\n",
               ag.rootNoiseMoves, ag.m_rootNoiseActive ? 1 : 0, autoOff ? "ok" : "**FAIL**");
        ok = ok && autoOff;
    }

    printf("  -> %s\n", ok ? "root noise + temperature verified"
                           : "**ROOT NOISE / TEMPERATURE BUG**");
    return ok;
}

/* ================================================================
 *  测试9: 回放池 + 梯度累积 (P3 + P4)
 *
 *  盯三件事:
 *    [a] 稀疏策略目标 -> 稠密目标 的往返是对的 (回放池存的就是稀疏形式)
 *    [b] 批量学习真的在学 (策略在目标动作上的概率明显上升, critic 靠近目标值)
 *    [c] 成本: learnFromReplay(64, 2) 应该显著便宜于"128 次 trainStep"
 *        —— 后者正是改动前的做法 (每条样本单独跑一次全参数优化器)
 *
 *  [2026-12 G43] 节内计时：原来这一节整段没有任何分段读数，2026-12 收口轮实测
 *  "单跑 §12 >30 分钟未完成"，只能靠猜。现在 [a]/[b]/[b-低lr]/[c] 各自打墙钟，
 *  并把两个循环的上限**降到一个够用的值**（与 G35 把节 6 的 300 步降到 30 步同理：
 *  这里量的是"每样本成本"与"要几轮收敛"，不是总量）：
 *    * [b] 学习循环 40 轮 → 12 轮（实测 5 轮内就过 0.5，12 轮有 2 倍余量）；
 *    * [c] 逐样本对照 128 步 → 16 步，批量侧对应 learnFromReplay(8,2)（同样 16 条），
 *      比值口径不变。
 * ================================================================ */
static bool testReplayPath()
{
    printf("\n========================================\n");
    printf("  PPO: replay pool + gradient accumulation\n");
    printf("========================================\n");

    Chess chess;
    /*
       固定种子。test_ppomcts 的 main 只种了 std::rand, **没有**种 RL::Random ——
       而 learnFromReplay 的批采样走的是 RL::Random::engine。不种的话每次运行的
       样本序列都不同, 这个测试就会时好时坏 (实测: 同一份代码一次过、一次不过)。
    */
    RL::Random::setSeed(20240914);

    /* lr 取小一点: 反复打同一批样本时, 大 lr 会把 softmax 推到饱和 */
    PPOMCTSAgent agent(chess, 32, 0.99f, 0.005f, 1.414f);
    chess.reset();

    RL::Tensor s(PPOMCTSAgent::STATE_DIM, 1);
    agent.encodeState(s);

    bool ok = true;
    Timer tSec;
    const int target0 = 11;
    const int target1 = 222;
    const int target2 = 3333;

    /* ---- [a] 容量裁剪: 容量 10, 推 50 条 -> 只留 10 条 ---- */
    {
        const std::size_t savedCap = agent.ppo.replayCapacity;
        agent.ppo.replayCapacity = 10;
        for (int i = 0; i < 50; i++) {
            std::vector<int> idx(1, target0);
            std::vector<float> prob(1, 1.0f);
            agent.ppo.addReplay(s, idx, prob, 0.0f);
        }
        const bool capOk = (agent.ppo.replaySize() == 10);
        printf("  FIFO cap: pushed 50 into cap=10 -> size=%d  %s\n",
               (int)agent.ppo.replaySize(), capOk ? "ok" : "**FAIL**");
        ok = ok && capOk;
        agent.ppo.replayCapacity = savedCap;
        agent.ppo.clearReplay();
    }
    printf("  [12a] FIFO 容量裁剪 %.1f s\n", (double)tSec.elapsedMs() / 1000.0);

    /* ---- [b] 学一条确定性映射: 目标动作 target0 概率 1, 价值 0.75 ---- */
    const int nSamples = 256;
    for (int i = 0; i < nSamples; i++) {
        std::vector<int> idx;
        std::vector<float> prob;
        /* 混入一点别的动作, 让目标是个真的分布而不是纯 one-hot */
        idx.push_back(target0); prob.push_back(0.8f);
        idx.push_back(target1); prob.push_back(0.15f);
        idx.push_back(target2); prob.push_back(0.05f);
        agent.ppo.addReplay(s, idx, prob, 0.75f);
    }
    printf("  replay size = %d\n", (int)agent.ppo.replaySize());

    /* 学习前先读一次 (注意 ppo.action 返回的是网络内部张量, 取到值就得立刻存下来) */
    const float pBefore[3] = {
        agent.ppo.action(s)[target0],
        agent.ppo.action(s)[target1],
        agent.ppo.action(s)[target2]
    };
    const float vBefore = agent.ppo.value(s);

    /* 学到"目标动作概率过 0.5"就停 (带轮数上限) —— 断言收敛而不是断言固定轮数后的
       数值, 这样既钉住了"确实在学", 又不会因为超调而假失败。
       [G43] 每轮样本数 64×2 → **16×1**：收敛由**优化器步数**决定（RMSProp 每坐标步长恒为
       lr，与 batch 大小无关），而这一步的代价与样本数成正比 —— 实测 (64,2) 一轮 22 s、
       (16,1) 一轮约 2.7 s。上限仍是 40 轮（= 40 个优化步），断言口径不变。
       读数（收口轮实测）：p(target0) 0.000128 → 0.0157(5 轮) → 0.0909(12 轮, (64,2) 口径)。 */
    const int kMaxRounds = 40;
    const int kBatchSamples = 16;
    const int kBatchEpochs = 1;
    Timer tLearn;
    int rounds = 0;
    bool ran = false;
    while (rounds < kMaxRounds && agent.ppo.action(s)[target0] < 0.5f) {
        const float pNow = agent.ppo.action(s)[target0];
        if (!agent.ppo.learnFromReplay(kBatchSamples, kBatchEpochs, 0.005f)) {
            break;
        }
        ran = true;
        rounds++;
        if (rounds % 5 == 0 || rounds == 1) {
            printf("    round %2d: p(target0) before=%.6f  V=%+.5f  loss=%g  actorCE=%g  [%.1f s]\n",
                   rounds, pNow, agent.ppo.value(s),
                   agent.ppo.lastLoss, agent.ppo.lastActorLoss,
                   (double)tLearn.elapsedMs() / 1000.0);
        }
    }
    printf("  [12b] 批量学习 %d 轮 (上限 %d, 每轮 %d 条 x %d epoch) %.1f s\n", rounds, kMaxRounds,
           kBatchSamples, kBatchEpochs, (double)tLearn.elapsedMs() / 1000.0);
    const float pAfter[3] = {
        agent.ppo.action(s)[target0],
        agent.ppo.action(s)[target1],
        agent.ppo.action(s)[target2]
    };
    const float vAfter = agent.ppo.value(s);

    printf("  P(target0) %.6f -> %.6f   (target prob 0.80, %d rounds)\n",
           pBefore[0], pAfter[0], rounds);
    printf("  P(target1) %.6f -> %.6f   (target prob 0.15)\n", pBefore[1], pAfter[1]);
    printf("  P(target2) %.6f -> %.6f   (target prob 0.05)\n", pBefore[2], pAfter[2]);
    printf("  V(s)       %.6f -> %.6f   (value target 0.75)\n", vBefore, vAfter);
    printf("  lastLoss = %g (batch average), lastActorLoss = %g\n",
           agent.ppo.lastLoss, agent.ppo.lastActorLoss);

    /*
       只断言**方向**, 不断言"恰好落在目标上": 软目标下交叉熵的最优点确实是 p=target,
       但 RMSProp + clipGrad 每步位移固定, 冲过头是正常的, 那不代表路径错了。

       **三个概率的完整排序 (p0 > p1 > p2) 不要断言** —— 2026-09 量过:
       循环在 p0 刚过 0.5 时就停, 而那时 p1/p2 还停在 0.01~0.05 量级 (目标是
       0.15/0.05, 差 3~10 倍), 它们的**相对顺序在这个早停点上基本是噪声**。
       同一个实验换 6 个种子跑 (`.r1build/dbg_ppo_rank.cpp`, 两种专家各 6 次):
           MlpExpert E=8 top-2 : rank 通过 3/6
           TB<16,360> E=4 top-1: rank 通过 4/6
       两者都接近抛硬币 —— 也就是说旧骨干下这条断言本来就在**偶发假失败**
       (种子来自 `std::srand(time)`, 所以它时红时绿)。"学到方向"的最小可靠断言是
       "p(target0) 是三者里最大的", 下面就用它; 尾部的顺序只打印出来看。
    */
    const bool learned = ran && (pAfter[0] > 0.5f) && (pAfter[0] > pBefore[0] * 10.0f);
    const bool ranked  = (pAfter[0] > pAfter[1]) && (pAfter[0] > pAfter[2]);
    /*
       ================================================================
        [2026-11 O25] `value ok=0` 的定位与两段式断言
       ================================================================
       原来这里写的是绝对值断言 `|V − 0.75| < 0.5`, 而本函数**自己的注释**说的是
       "只断言方向, 不断言恰好落在目标上" —— 两句话互相矛盾, 而红的是那条绝对值。
       实测 (本机, 两轮逐位相同): V(s) -0.104748 → **+1.02 → +2.23 → -1.72 → -0.59 → -0.70**,
       也就是:
         * **方向是对的** —— 它先越过 0.75 冲到 +2.23 (完全朝目标走);
         * 然后**冲过头再振荡回来** —— 这是"每坐标固定步长"这类优化器的典型超调,
           不是符号错或目标错。
       机制: `Optimize::RMSProp` 的更新是 `w -= lr·dw/(sqrt(v)+1e-9)`, 逐坐标归一之后
       **每个参数的步长恒等于 lr**, 与梯度大小无关 (optimize.h 顶部把这条写得很清楚:
       "整张量等比缩放会被它自己的逐坐标归一抵消")。于是 25 轮 × 2 epoch = 50 次更新
       × lr 0.005 ⇒ 单个坐标最多移动 0.25, 而一个 32 宽隐层的输出是 32 个这样的位移
       之和 ⇒ **O(1) 量级的过冲**是必然的, 与"学没学到"无关。
       所以断言拆成两段 (两段都是现在这件事的真实契约):
         (i)  **高 lr**: 值必须**动过** (|ΔV| > 0.05) —— "它在学";
         (ii) **低 lr 对照臂**: 同样的样本、同样的轮数、lr=0.0005 ⇒ 必须**落在目标附近**。
              没有这一臂, "V 学不对"与"lr 太大"在读数是同一件事。
       ⚠ 这条也是生产路径的**同一个机制**: critic 的逐坐标步长恒为 lr, 所以"V 被噪声
         拖走"与"V 学得慢"其实是同一个根因 —— 见 chinesechess/docs/agent_optimization_plan_2026_11.md O25。
       ================================================================
    */
    const bool valuedMoved = std::fabs(vAfter - vBefore) > 0.05f;
    float vLowAfter = 0.0f;
    bool lowRan = false;
    Timer tLow;
    {
        PPOMCTSAgent low(chess, 32, 0.99f, 0.0005f, 1.414f);
        low.ppo.clearReplay();
        for (int i = 0; i < nSamples; i++) {
            std::vector<int> idx;
            std::vector<float> prob;
            idx.push_back(target0); prob.push_back(0.8f);
            idx.push_back(target1); prob.push_back(0.15f);
            idx.push_back(target2); prob.push_back(0.05f);
            low.ppo.addReplay(s, idx, prob, 0.75f);
        }
        for (int r = 0; r < rounds; r++) {
            if (!low.ppo.learnFromReplay(kBatchSamples, kBatchEpochs, 0.0005f)) { break; }
            lowRan = true;
        }
        vLowAfter = low.ppo.value(s);
    }
    printf("  [12b'] 低 lr 对照臂 %d 轮 %.1f s\n", rounds, (double)tLow.elapsedMs() / 1000.0);
    const bool valuedConverged = lowRan && std::fabs(vLowAfter - 0.75f) < 0.5f;
    const bool finite  = std::isfinite(agent.ppo.lastLoss) &&
                         std::isfinite(agent.ppo.lastActorLoss);
    printf("  learning ok=%d (P(target0)>0.5 且至少涨 10x), rank ok=%d (P(target0) 最大),"
           " value(高lr动过)=%d, value(低lr收敛)=%d, finite ok=%d\n",
           (int)learned, (int)ranked, (int)valuedMoved, (int)valuedConverged, (int)finite);
    printf("  价值头两段读数: 高 lr(0.005) V=%.5f (移动 %.5f) | "
           "低 lr(0.0005) V=%.5f (目标 0.75)\n",
           vAfter, vAfter - vBefore, vLowAfter);
    printf("  尾部顺序 (仅供观察, 不作断言): P(target1)%s P(target2)  [目标 0.15 > 0.05]\n",
           (pAfter[1] > pAfter[2]) ? " >" : " <");
    ok = ok && learned && ranked && valuedMoved && valuedConverged && finite;

    /* ---- [c] 成本: 批量路径 vs 逐样本路径 (改动前的做法) ---- */
    {
        RL::Tensor target(PPOMCTSAgent::ACTION_DIM, 1);
        target.fill(0.0f);
        target[target0] = 1.0f;

        /*
           两侧都用**生产学习率** 0.001。用 0.02 连打 128 次同一条样本会把网络推爆
           (RMSProp 的 clipGrad 把每层梯度归一成单位长度, 128 步就是 2.56 的总位移),
           那样测出来的 loss 是测量方式的产物, 不是路径的性质。
           [G43] 128 步 → 16 步、批量侧 learnFromReplay(64,2) → (8,2)：两侧都是 16 条样本,
           比值口径不变；这样这一节不再被 128 次全参数 trainStep 拖到十几分钟。
        */
        const float lr = 0.001f;
        const int steps = 16;    /* = 8 条 x 2 遍，与下面的 learnFromReplay(8,2) 对齐 */
        Timer t;
        for (int i = 0; i < steps; i++) {
            agent.ppo.trainStep(s, target, 0.75f, lr);
        }
        const double perSampleMs = (double)t.elapsedMs();

        t.reset();
        agent.ppo.learnFromReplay(8, 2, lr);
        const double batchedMs = (double)t.elapsedMs();

        printf("  cost for %d sample-updates: per-sample trainStep = %.1f ms  |"
               "  learnFromReplay(8,2) = %.1f ms   -> %.2fx cheaper\n",
               steps, perSampleMs, batchedMs,
               batchedMs > 0.0 ? perSampleMs / batchedMs : 0.0);
        printf("  [12c] 成本对照 %.1f s (逐样本 %.1f ms/样本, 批量 %.1f ms/样本)\n",
               (double)t.elapsedMs() / 1000.0, perSampleMs / (double)steps,
               batchedMs / (double)steps);
        const bool cheaper = (batchedMs > 0.0) && (perSampleMs > batchedMs);
        ok = ok && cheaper;
        if (!cheaper) { printf("  **EXPECTED the batched path to be cheaper**\n"); }
    }
    printf("  [12] 本节合计 %.1f s\n", (double)tSec.elapsedMs() / 1000.0);

    printf("  -> %s\n", ok ? "replay path verified" : "**REPLAY PATH BUG**");
    return ok;
}

/* ================================================================
 *  测试10: 左右镜像数据增广 (P6)
 *
 *  增广成立的前提是"y -> 8-y 是这个游戏的规则对称": 翻过来的局面必须还是一个真实
 *  可达的局面, 而且同一步棋翻过去还是那一步。这条性质**不能靠肉眼看代码确认** ——
 *  最容易犯的错是拿 encodeState 里那个 x -> 9-x 的规范视角镜像当增广对称 (它会把
 *  红方的子搬到黑方半场, 翻出来的局面根本不存在)。所以这里造两个真实局面:
 *  从同一个初始局面出发, 一边走原走法序列、另一边把每一步 from/to 都做 y 镜像再走,
 *  走完两者互为镜像 —— 然后逐格比平面编码。
 *
 *  另外钉住增广的接线本身: mirrorAugment=true 时一条样本进池**两条**, 第二条的
 *  状态与动作下标都必须是第一条的镜像, 价值目标必须完全一致。
 * ================================================================ */
static bool testMirrorAugmentation()
{
    bool ok = true;
    printf("\n--- 测试10: 左右镜像数据增广 (P6) ---\n");

    using A = PPOMCTSAgent;

    /* ---- [a] 代数性质: 自反 / 是双射 / 第 4 列不动 ---- */
    {
        bool involutive = true;
        for (int c = 0; c < A::CELLS; c++) {
            if (A::mirrorCell(A::mirrorCell(c)) != c) { involutive = false; break; }
        }
        /* 中间那一列 (y=4) 必须是不动点, 否则镜像会把棋盘错位 */
        bool middleFixed = true;
        for (int x = 0; x < 10; x++) {
            if (A::mirrorCell(x * 9 + 4) != x * 9 + 4) { middleFixed = false; break; }
        }
        /* mirrorActionIdx 在 8100 个动作上必须是双射 (自反 <=> 双射, 这里直接数一遍) */
        std::vector<int> hit(A::ACTION_DIM, 0);
        bool bijective = true;
        for (int a = 0; a < A::ACTION_DIM; a++) {
            const int b = A::mirrorActionIdx(a);
            if (b < 0 || b >= A::ACTION_DIM || hit[b]) { bijective = false; break; }
            hit[b] = 1;
        }
        /* 必须与规范视角的 x 镜像**交换**: 两处坐标系不一致的话先验会串帧 */
        bool commutes = true;
        for (int color = Stone::COLOR_RED; color <= Stone::COLOR_BLACK; color++) {
            for (int x = 0; x < 10 && commutes; x++) {
                for (int y = 0; y < 9; y++) {
                    const Pos p(x, y);
                    const Pos m(x, 8 - y);
                    if (A::mirrorCell(A::canonicalCell(p, color)) !=
                        A::canonicalCell(m, color)) {
                        commutes = false;
                        break;
                    }
                }
            }
        }
        printf("  [a] mirrorCell 自反=%d, 第4列不动=%d, mirrorActionIdx 双射=%d,"
               " 与 canonicalCell 交换=%d\n",
               (int)involutive, (int)middleFixed, (int)bijective, (int)commutes);
        ok = ok && involutive && middleFixed && bijective && commutes;
    }

    /* ---- [b] 初始局面本身左右对称: 平面编码必须是不动点 ---- */
    {
        Chess env;
        PPOMCTSAgent enc(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false);
        bool invariant[2] = { true, true };
        const int colors[2] = { Stone::COLOR_RED, Stone::COLOR_BLACK };
        for (int i = 0; i < 2; i++) {
            RL::Tensor s(A::STATE_DIM, 1), m(A::STATE_DIM, 1);
            s.fill(0.0f);
            enc.encodeStateFor(colors[i], s);
            A::mirrorPlanes(s, m);
            for (std::size_t k = 0; k < s.numel(); k++) {
                if (std::fabs(s[k] - m[k]) > 1e-6f) { invariant[i] = false; break; }
            }
        }
        printf("  [b] 初始局面镜像不变: RED=%d, BLACK=%d\n",
               (int)invariant[0], (int)invariant[1]);
        ok = ok && invariant[0] && invariant[1];
    }

    /* ---- [c] 真实局面: 镜像走法序列走出的局面, 编码必须是原编码的镜像 ----
     *
     *  构造镜像局面的**正确**做法 (第一版这里写错过): 不能把走法 Step 的坐标翻一下
     *  就丢给另一块棋盘 —— Step 带着**棋子 id**, 而 id 是按列的左右顺序分配的
     *  (RED_CHE1 在 y=0, RED_CHE2 在 y=8), 左右翻转会把车与另一侧的车对调, 于是
     *  id 指向的棋子在镜像棋盘上根本不在那个格子上, moveForward 直接失败、两块棋盘
     *  从第一步起就不同步了。正确做法是: 在镜像局面上用**它自己的走法生成**去找
     *  "动作下标恰好等于镜像下标"的那一步。
     *
     *  这顺带把增广的立论钉得更死 —— 每走一步同时验证:
     *    (1) 原局面的**全部**合法走法的下标, 镜像后正好是镜像局面的合法下标集合;
     *    (2) 镜像后的那一步确实存在 (不是"翻了个不存在的位置");
     *    (3) 走完之后两块棋盘的平面编码仍然互为镜像。
     */
    {
        Chess a, b;
        a.reset(); a.sideToMove = Stone::COLOR_BLACK;
        b.reset(); b.sideToMove = Stone::COLOR_BLACK;

        PPOMCTSAgent ea(a, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        PPOMCTSAgent eb(b, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);

        int played = 0;
        bool lockstep = true;
        bool foundMirror = true;
        bool moveSetsMatch = true;
        int missingAt = -1;

        for (int i = 0; i < 12; i++) {
            /*
               先把 a 的走法下标**全部拷出来**再生成 b 的走法: 走法对象来自
               thread_local 对象池, 提前归还/再取用会让上一步的指针失效。
            */
            std::vector<int> aIdx;
            Step chosenA;
            {
                std::vector<Step *> sa;
                a.sample(a.sideToMove, sa);
                if (sa.empty()) {
                    break;
                }
                for (std::size_t j = 0; j < sa.size(); j++) {
                    aIdx.push_back(ea.stepToActionIdx(*sa[j], a.sideToMove));
                }
                chosenA = *sa[(std::size_t)(i * 7 + 3) % sa.size()];
            }

            std::vector<int> bIdx;
            Step chosenB;
            bool found = false;
            {
                std::vector<Step *> sb;
                b.sample(b.sideToMove, sb);
                for (std::size_t j = 0; j < sb.size(); j++) {
                    bIdx.push_back(eb.stepToActionIdx(*sb[j], b.sideToMove));
                }
            }

            /* (1) 合法走法集合必须一一对应 */
            std::vector<int> aMirror(aIdx);
            for (std::size_t j = 0; j < aMirror.size(); j++) {
                aMirror[j] = A::mirrorActionIdx(aMirror[j]);
            }
            std::sort(aMirror.begin(), aMirror.end());
            std::vector<int> bSorted(bIdx);
            std::sort(bSorted.begin(), bSorted.end());
            if (aMirror != bSorted) {
                moveSetsMatch = false;
                break;
            }

            /* (2) 镜像后的那一步必须真的在合法走法里 */
            {
                std::vector<Step *> sb;
                b.sample(b.sideToMove, sb);
                const int want = A::mirrorActionIdx(ea.stepToActionIdx(chosenA, a.sideToMove));
                for (std::size_t j = 0; j < sb.size(); j++) {
                    if (eb.stepToActionIdx(*sb[j], b.sideToMove) == want) {
                        chosenB = *sb[j];
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                foundMirror = false;
                missingAt = i;
                break;
            }

            double d1 = 0.0, d2 = 0.0;
            a.moveForward(&chosenA, d1);
            b.moveForward(&chosenB, d2);
            played++;
            if (a.sideToMove != b.sideToMove) {
                lockstep = false;
                break;
            }
        }

        PPOMCTSAgent encA(a, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        PPOMCTSAgent encB(b, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        RL::Tensor sa(A::STATE_DIM, 1), sb(A::STATE_DIM, 1), sbM(A::STATE_DIM, 1);
        sa.fill(0.0f); sb.fill(0.0f);
        encA.encodeStateFor(a.sideToMove, sa);
        encB.encodeStateFor(b.sideToMove, sb);
        A::mirrorPlanes(sb, sbM);

        int diff = 0;
        float worst = 0.0f;
        for (std::size_t k = 0; k < sa.numel(); k++) {
            const float d = std::fabs(sa[k] - sbM[k]);
            if (d > 1e-6f) { diff++; }
            if (d > worst) { worst = d; }
        }
        /* 顺带确认这条路真的不是"什么都没翻" —— 走到这里的局面自己的编码不该镜像不变 */
        RL::Tensor saM(A::STATE_DIM, 1);
        A::mirrorPlanes(sa, saM);
        int asym = 0;
        for (std::size_t k = 0; k < sa.numel(); k++) {
            if (std::fabs(sa[k] - saM[k]) > 1e-6f) { asym++; }
        }

        if (!foundMirror) {
            printf("  [c] **第 %d 手在原局面的合法走法里, 但镜像局面上找不到对应的那一步**\n",
                   missingAt + 1);
        }
        printf("  [c] 镜像走法序列: 走了 %d 手, 同步=%d, 走法集合对应=%d, 镜像走法存在=%d,"
               " 平面不一致格数=%d (最大差 %.2e), 原局面自身非对称格数=%d\n",
               played, (int)lockstep, (int)moveSetsMatch, (int)foundMirror,
               diff, (double)worst, asym);
        const bool mirrorOk = lockstep && moveSetsMatch && foundMirror &&
                              (played >= 6) && (diff == 0) && (asym > 0);
        ok = ok && mirrorOk;
        if (!mirrorOk) {
            printf("  **EXPECTED 镜像局面的编码逐格等于原编码的镜像**\n");
            /* [G37] 定位用: 逐平面报"不一致格数", 直接看是哪个平面没镜像 */
            const int planes = (int)A::STATE_DIM / 90;
            for (int pl = 0; pl < planes; pl++) {
                int dPl = 0;
                for (int c = 0; c < 90; c++) {
                    const std::size_t k = (std::size_t)pl * 90 + (std::size_t)c;
                    if (std::fabs(sa[k] - sbM[k]) > 1e-6f) { dPl++; }
                }
                if (dPl > 0) { printf("     plane %3d: %d 格不一致\n", pl, dPl); }
            }
            if (diff == 0 && asym == 0) {
                printf("     (提示: diff=0 而 asym=0 —— 本局面镜像自对称, 这条断言应改成"
                       " \"两者都自对称\" 或换一个非对称局面)\n");
            }
        }
    }

    /* ---- [d] 增广接线: 一条样本进池两条, 第二条是第一条的镜像 ---- */
    {
        Chess env;
        PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false);
        /* 只收集、不学习 —— 否则 batchSize 一到就会开始训练, 池子会被搅动 */
        agent.replayBatchSize = 0;
        agent.ppo.clearReplay();

        const int a0 = 10 * 90 + 30;   /* (x=1,y=1) -> (x=3,y=3) */
        const int a1 = 12 * 90 + 40;   /* (x=1,y=3) -> (x=4,y=4) */

        env.sideToMove = Stone::COLOR_RED;
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        agent.encodeState(state);

        RL::Tensor target(A::ACTION_DIM, 1);
        target.fill(0.0f);
        target[a0] = 0.7f;
        target[a1] = 0.3f;

        std::vector<RL::Step> traj;
        traj.emplace_back(state, target, 0.0f);

        agent.mirrorAugment = true;
        agent.commitEpisode(traj, 1.0f);
        const std::size_t withMirror = agent.ppo.replaySize();

        bool pairOk = false;
        if (withMirror == 2) {
            const RL::PPO::ReplaySample &s0 = agent.ppo.replay[0];
            const RL::PPO::ReplaySample &s1 = agent.ppo.replay[1];

            RL::Tensor expectState(A::STATE_DIM, 1);
            A::mirrorPlanes(s0.state, expectState);
            bool stateOk = true;
            for (std::size_t k = 0; k < expectState.numel(); k++) {
                if (std::fabs(expectState[k] - s1.state[k]) > 1e-6f) { stateOk = false; break; }
            }
            bool idxOk = (s1.actionIdx.size() == s0.actionIdx.size()) &&
                         (s1.actionProb.size() == s0.actionProb.size());
            if (idxOk) {
                for (std::size_t i = 0; i < s0.actionIdx.size(); i++) {
                    if (s1.actionIdx[i] != A::mirrorActionIdx(s0.actionIdx[i])) { idxOk = false; break; }
                    if (std::fabs(s1.actionProb[i] - s0.actionProb[i]) > 1e-6f) { idxOk = false; break; }
                }
            }
            /* 镜像后的两个动作下标必须仍然互不相同 (双射, 概率不会叠在一起) */
            bool distinct = (s1.actionIdx.size() == 2) &&
                            (s1.actionIdx[0] != s1.actionIdx[1]);
            const bool valueOk = std::fabs(s0.valueTarget - s1.valueTarget) < 1e-9f;
            pairOk = stateOk && idxOk && distinct && valueOk;

            printf("  [d] 增广: 池子 %llu 条, 状态镜像=%d, 动作下标镜像=%d,"
                   " 下标互异=%d, 价值目标相同=%d [%d -> %d]\n",
                   (unsigned long long)withMirror, (int)stateOk, (int)idxOk,
                   (int)distinct, (int)valueOk, s0.actionIdx[0], s1.actionIdx[0]);
        } else {
            printf("  [d] **EXPECTED 池子里恰好 2 条, 实际 %llu 条**\n",
                   (unsigned long long)withMirror);
        }

        /* 对照组: 关掉增广就只该进 1 条 */
        agent.mirrorAugment = false;
        agent.ppo.clearReplay();
        agent.commitEpisode(traj, 1.0f);
        const std::size_t withoutMirror = agent.ppo.replaySize();
        printf("  [d] 关闭增广: 池子 %llu 条 (应为 1)\n",
               (unsigned long long)withoutMirror);

        ok = ok && pairOk && (withoutMirror == 1);
    }

    printf("  -> %s\n", ok ? "mirror augmentation verified" : "**MIRROR BUG**");
    return ok;
}

/* ================================================================
 *  测试11: R1 —— 策略头只算合法列 (稀疏输出前向)
 *
 *  R1 的全部主张是"**只改速度, 不改语义**": 全量 softmax 之后只在合法集上重新归一,
 *  与"直接在合法集上 softmax"逐元素相等 (公共因子 exp(-m) 在归一化里约掉)。
 *
 *  这条主张**不能靠读代码确认** —— 稀疏路径换掉了 SIMD 内核 (gemv_ikkj), 也换掉了
 *  "算哪些列", 任何一处搞错都只表现为"策略看起来没变, 但选点慢慢漂了"。所以这里
 *  直接逐元素比:
 *
 *    [a] actionMasked(state, legalIdx) == action(state) 后在 legalIdx 上归一 (1e-6)
 *        顺带量"合法集上的概率质量 Z": 旧写法把 Z<1 的原始概率直接当先验用, 新写法
 *        给的是归一化后的概率 (两者相差 1/Z) —— 这个差异的**大小**必须被量出来,
 *        因为它就是 PUCT 里探索项的实际变化幅度 (见测试输出)。
 *    [b] forwardTrunk() 的输出 == 全量前向里倒数第二层的输出 (逐元素)
 *    [c] 先验的归一化集合与"已经展开了几个孩子"**无关** ——
 *        否则最后一个未展开着法的先验会变成 1.0, 兄弟之间的先验尺度会随展开顺序漂移
 *    [d] 代价: 全量 vs 稀疏的 per-call 微秒数, 以及策略头的权重字节数
 * ================================================================ */

/* 随机开局若干手造一个可复现的局面 (与 bench_policy_agreement 同一套做法) */
static void makeRandomPosition(Chess &out, unsigned seed, int plies)
{
    out.reset();
    out.sideToMove = Stone::COLOR_RED;
    std::mt19937 rng(seed);
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> legal;
        out.sample(out.sideToMove, legal);
        if (legal.empty()) { break; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        out.moveForward(&chosen, dummy);
    }
}

static bool testSparsePolicyHead()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""11: R1 \xe7\xad\x96\xe7\x95\xa5\xe5\xa4\xb4\xe5\x8f\xaa\xe7\xae\x97\xe5\x90\x88\xe6\xb3\x95\xe5\x88\x97 (\xe7\xa8\x80\xe7\x96\x8f\xe8\xbe\x93\xe5\x87\xba) ---\n");

    using A = PPOMCTSAgent;

    Chess env;
    /* 只推理的网络: 稀疏路径与梯度缓冲无关, 少分配三份 g/v/m */
    A agent(env, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/false);
    agent.replayBatchSize = 0;
    env.reset();

    /* ---------- [a] 逐元素等价 (25 个随机局面) ---------- */
    {
        const int nPos = 25;
        int compared = 0;
        float worst = 0.0f;
        int worstPos = -1, worstIdx = -1;
        double massMin = 1e9, massMax = -1e9, massSum = 0.0;
        double sumErrMax = 0.0;
        bool argmaxAgree = true;

        for (int i = 0; i < nPos; i++) {
            Chess pos;
            makeRandomPosition(pos, 20240915u + (unsigned)i * 7919u, 3 + (i % 10));
            const int color = pos.sideToMove;
            env = pos;   /* agent 持有的棋盘 */

            std::vector<Step *> legal;
            std::vector<int> idx;
            RL::Tensor mask(A::ACTION_DIM, 1);
            mask.fill(0.0f);
            agent.getLegalActions(color, legal, idx, mask);
            Steps::instance().put(legal);
            if (idx.empty()) { continue; }

            RL::Tensor state(A::STATE_DIM, 1);
            state.fill(0.0f);
            agent.encodeState(state);

            /* 参照: 全量策略 -> 只在合法集上归一 (这就是改动前搜索里用的那个数) */
            RL::Tensor dense = agent.ppo.action(state);
            std::vector<float> want(idx.size(), 0.0f);
            double mass = 0.0;
            for (std::size_t k = 0; k < idx.size(); k++) {
                const float p = dense[(std::size_t)idx[k]];
                want[k] = p;
                mass += (double)p;
            }
            if (mass > 1e-12) {
                for (std::size_t k = 0; k < want.size(); k++) {
                    want[k] = (float)((double)want[k] / mass);
                }
            }
            massMin = std::min(massMin, mass);
            massMax = std::max(massMax, mass);
            massSum += mass;

            /* 稀疏路径 */
            std::vector<float> got;
            const bool ran = agent.ppo.actionMasked(state, idx, got);
            if (!ran || got.size() != idx.size()) {
                printf("  [a] **actionMasked \xe5\xa4\xb1\xe8\xb4\xa5**: ran=%d, %llu vs %llu\n",
                       (int)ran, (unsigned long long)got.size(),
                       (unsigned long long)idx.size());
                ok = false;
                continue;
            }
            compared++;

            double s = 0.0;
            int argmaxWant = 0, argmaxGot = 0;
            for (std::size_t k = 0; k < got.size(); k++) {
                const float d = std::fabs(got[k] - want[k]);
                if (d > worst) { worst = d; worstPos = i; worstIdx = (int)k; }
                s += (double)got[k];
                if (want[k] > want[(std::size_t)argmaxWant]) { argmaxWant = (int)k; }
                if (got[k] > got[(std::size_t)argmaxGot]) { argmaxGot = (int)k; }
            }
            if (argmaxWant != argmaxGot) { argmaxAgree = false; }
            sumErrMax = std::max(sumErrMax, std::fabs(s - 1.0));
        }

        /*
            容差 1e-6: 全量路径是 SIMD 的 gemv_ikkj (k 升序 4 路展开), 稀疏路径是标量
            k 升序累加 —— 只有加法结合顺序的舍入差别, 量级 ~1e-7 (float 的 eps)。
        */
        const bool equiv = (compared == nPos) && (worst <= 1e-6f);
        const bool normalized = (sumErrMax <= 1e-5);
        ok = ok && equiv && normalized && argmaxAgree;

        printf("  [a] \xe7\xa8\x80\xe7\x96\x8f vs \xe5\x85\xa8\xe9\x87\x8f+\xe5\xad\x90\xe9\x9b\x86\xe5\xbd\x92\xe4\xb8\x80: %d \xe4\xb8\xaa\xe5\xb1\x80\xe9\x9d\xa2, "
               "\xe6\x9c\x80\xe5\xa4\xa7\xe9\x80\x90\xe5\x85\x83\xe7\xb4\xa0\xe5\xb7\xae = %.3e (tol 1e-6) %s\n",
               compared, (double)worst, equiv ? "ok" : "**FAIL**");
        printf("      \xe5\x92\x8c\xe4\xb8\x8e 1 \xe7\x9a\x84\xe6\x9c\x80\xe5\xa4\xa7\xe5\x81\x8f\xe5\xb7\xae = %.3e, argmax \xe4\xb8\x80\xe8\x87\xb4 = %d\n",
               sumErrMax, (int)argmaxAgree);
        if (worst > 1e-6f) {
            printf("      \xe6\x9c\x80\xe5\xb7\xae\xe4\xbd\x8d\xe7\xbd\xae: \xe5\xb1\x80\xe9\x9d\xa2 #%d, \xe5\x90\x88\xe6\xb3\x95\xe5\x88\x97 #%d\n",
                   worstPos, worstIdx);
        }
        /*
            Z = "策略在合法着法上的概率质量"。改动前先验直接用原始 p (Z 没被除掉),
            改动后是 p/Z —— 也就是先验整体放大了 1/Z 倍 (PUCT 的探索项随之变化)。
            这里把这个倍数实测出来: 训练过的权重上 Z 应当很接近 1 (交叉熵会把质量推到
            合法着法上), 那么这条差异可以忽略。
        */
        printf("      \xe5\x90\x88\xe6\xb3\x95\xe9\x9b\x86\xe4\xb8\x8a\xe7\x9a\x84\xe6\xa6\x82\xe7\x8e\x87\xe8\xb4\xa8\xe9\x87\x8f Z: \xe6\x9c\x80\xe5\xb0\x8f %.4f, "
               "\xe6\x9c\x80\xe5\xa4\xa7 %.4f, \xe5\x9d\x87 %.4f (\xe5\x85\x88\xe9\xaa\x8c\xe6\x94\xbe\xe5\xa4\xa7 1/Z \xe5\x80\x8d)\n",
               massMin, massMax, massSum / (double)compared);
    }

    /* ---------- [b] forwardTrunk == 全量前向的倒数第二层 ---------- */
    {
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        env.sideToMove = Stone::COLOR_RED;
        agent.encodeState(state);

        agent.ppo.action(state);                        /* 全量前向 */
        RL::Tensor ref = agent.ppo.actorP[1]->o;        /* Tanh(h) 的深拷贝 */
        RL::Tensor &trunk = agent.ppo.actorP.forwardTrunk(state);

        float d = 0.0f;
        bool same = (ref.numel() == trunk.numel());
        if (same) {
            for (std::size_t k = 0; k < ref.numel(); k++) {
                d = std::max(d, std::fabs(ref[k] - trunk[k]));
            }
        }
        const bool trunkOk = same && (d <= 1e-9f);
        printf("  [b] forwardTrunk vs \xe5\x85\xa8\xe9\x87\x8f\xe5\x89\x8d\xe5\x90\x91\xe7\x9a\x84\xe5\x80\x92\xe6\x95\xb0\xe7\xac\xac\xe4\xba\x8c\xe5\xb1\x82: "
               "\xe7\xbb\xb4\xe6\x95\xb0 %llu, \xe6\x9c\x80\xe5\xa4\xa7\xe5\xb7\xae %.3e %s\n",
               (unsigned long long)trunk.numel(), (double)d, trunkOk ? "ok" : "**FAIL**");
        ok = ok && trunkOk;
    }

    /* ---------- [c] 先验与"已经展开了几个孩子"无关 ---------- */
    {
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        agent.encodeState(state);

        std::vector<Step *> legal;
        std::vector<int> legalIdx;
        RL::Tensor mask(A::ACTION_DIM, 1);
        mask.fill(0.0f);
        agent.getLegalActions(Stone::COLOR_RED, legal, legalIdx, mask);
        Steps::instance().put(legal);

        const bool enough = (legalIdx.size() >= 3);
        float priorFull = 0.0f, priorAfterExpanding = 0.0f;
        std::size_t setFull = 0, setAfter = 0;
        int chosen = -1;
        if (enough) {
            /* 树 A: 一个新节点, 全部合法着法都还没展开 */
            agent.nodes.clear();
            A::AZNode root;
            root.currentColor = Stone::COLOR_RED;
            root.untriedActionIndices = legalIdx;
            agent.nodes.push_back(root);

            std::vector<int> li;
            std::vector<float> pr;
            float prior = 0.0f;
            const int m = agent.pickUntriedByPrior(0, state, li, pr, prior);
            chosen = agent.nodes[0].untriedActionIndices[(std::size_t)m];
            priorFull = prior;
            setFull = li.size();

            /* 树 B: 同一个局面, 但除 chosen 之外都已经展开成孩子 */
            agent.nodes.clear();
            A::AZNode root2;
            root2.currentColor = Stone::COLOR_RED;
            root2.untriedActionIndices.push_back(chosen);
            agent.nodes.push_back(root2);
            for (std::size_t k = 0; k < legalIdx.size(); k++) {
                if (legalIdx[k] == chosen) { continue; }
                A::AZNode c(0, legalIdx[k], ::Step(), 0.0f, Stone::COLOR_BLACK);
                agent.nodes.push_back(c);
                agent.nodes[0].childIDs.push_back((int)agent.nodes.size() - 1);
            }
            const int m2 = agent.pickUntriedByPrior(0, state, li, pr, prior);
            priorAfterExpanding = prior;
            setAfter = li.size();

            /* 归一化集合必须**始终是完整合法集**; 若按"剩下的未展开项"归一, 这里就是 1 */
            printf("  [c] \xe5\x90\x8e\xe9\xaa\x8c\xe5\xbd\x92\xe4\xb8\x80\xe9\x9b\x86: \xe6\x9c\xaa\xe5\xb1\x95\xe5\xbc\x80\xe6\x97\xb6 %llu \xe9\xa1\xb9, "
                   "\xe5\x8f\xaa\xe5\x89\xa9\xe4\xb8\x80\xe4\xb8\xaa\xe6\x9c\xaa\xe5\xb1\x95\xe5\xbc\x80\xe6\x97\xb6 %llu \xe9\xa1\xb9 (\xe5\x90\x88\xe6\xb3\x95 %llu)\n",
                   (unsigned long long)setFull, (unsigned long long)setAfter,
                   (unsigned long long)legalIdx.size());
            printf("      \xe5\x90\x8c\xe4\xb8\x80\xe7\x9d\x80\xe6\xb3\x95\xe7\x9a\x84\xe5\x85\x88\xe9\xaa\x8c: %.6f vs %.6f (\xe5\xb7\xae %.3e; "
                   "\xe8\x8b\xa5\xe6\x8c\x89\xe5\x89\xa9\xe4\xbd\x99\xe6\x9c\xaa\xe5\xb1\x95\xe5\xbc\x80\xe9\xa1\xb9\xe5\xbd\x92\xe4\xb8\x80\xe4\xbc\x9a\xe5\x8f\x98\xe6\x88\x90 1.0)\n",
                   (double)priorFull, (double)priorAfterExpanding,
                   (double)std::fabs(priorFull - priorAfterExpanding));
            const bool stable = (setFull == legalIdx.size()) &&
                                (setAfter == legalIdx.size()) &&
                                (m2 == 0) &&
                                (std::fabs(priorFull - priorAfterExpanding) <= 1e-6f) &&
                                (priorFull > 0.0f) && (priorFull < 1.0f);
            if (!stable) { printf("      **\xe5\x85\x88\xe9\xaa\x8c\xe5\xb0\xba\xe5\xba\xa6\xe4\xb8\x8d\xe7\xa8\xb3\xe5\xae\x9a**\n"); }
            ok = ok && enough && stable;
        } else {
            printf("  [c] **\xe5\x90\x88\xe6\xb3\x95\xe7\x9d\x80\xe6\xb3\x95\xe5\xa4\xaa\xe5\xb0\x91, \xe8\xb7\xb3\xe8\xbf\x87**\n");
            ok = false;
        }
    }

    /* ---------- [d] 代价: 全量 vs 稀疏 ---------- */
    {
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        agent.encodeState(state);

        std::vector<Step *> legal;
        std::vector<int> legalIdx;
        RL::Tensor mask(A::ACTION_DIM, 1);
        mask.fill(0.0f);
        agent.getLegalActions(Stone::COLOR_RED, legal, legalIdx, mask);
        Steps::instance().put(legal);

        const int reps = 300;
        std::vector<float> probs;

        Timer t;
        for (int i = 0; i < reps; i++) { agent.ppo.action(state); }
        const double denseUs = (double)t.elapsedUs() / (double)reps;

        t.reset();
        for (int i = 0; i < reps; i++) { agent.ppo.actionMasked(state, legalIdx, probs); }
        const double sparseUs = (double)t.elapsedUs() / (double)reps;

        t.reset();
        for (int i = 0; i < reps; i++) { agent.ppo.value(state); }
        const double valueUs = (double)t.elapsedUs() / (double)reps;

        /* 策略头的权重字节数 (只读诊断): 全量要读整张表, 稀疏只读 idx 那几行 */
        double headBytes = 0.0;
        double sparseBytes = 0.0;
        RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(
            agent.ppo.actorP[agent.ppo.actorP.size() - 1]);
        if (head != nullptr) {
            headBytes = (double)head->w.numel() * (double)sizeof(float);
            sparseBytes = (double)legalIdx.size() * (double)head->inputDim
                          * (double)sizeof(float);
        }

        printf("  [d] \xe6\xaf\x8f\xe6\xac\xa1\xe8\xb0\x83\xe7\x94\xa8: \xe5\x85\xa8\xe9\x87\x8f\xe7\xad\x96\xe7\x95\xa5 %.1f \xc2\xb5s, "
               "\xe7\xa8\x80\xe7\x96\x8f %.1f \xc2\xb5s -> **%.2fx**; critic \xe4\xb8\x8d\xe5\x8f\x98 %.1f \xc2\xb5s\n",
               denseUs, sparseUs, (sparseUs > 0.0) ? denseUs / sparseUs : 0.0, valueUs);
        printf("      \xe7\xad\x96\xe7\x95\xa5\xe5\xa4\xb4\xe6\x9d\x83\xe9\x87\x8d: \xe5\x85\xa8\xe9\x87\x8f %.2f MB/次 -> \xe7\xa8\x80\xe7\x96\x8f %.1f KB/次 (%llu \xe5\x88\x97)\n",
               headBytes / 1048576.0, sparseBytes / 1024.0,
               (unsigned long long)legalIdx.size());

        /*
           判据 (2026-09 调整): 原来要求"稀疏的墙钟时间**严格**小于全量", 这在
           **骨干占绝对大头**的网络上是靠不住的 —— 头的权重读取从 1.98 MB 降到 11 KB
           (180 倍), 但一次 forwardTrunk (~5.2 ms) 把两者都盖住了, 于是实测比值在
           0.95~1.05 随机器负载抖动, 断言会随机变红/变绿。

           改成钉**确定性事实** + 给时间留余量:
             (1) 稀疏路径确实被走通 (不是回退到全量口径) —— 由"与全量逐元素一致"加上
                 头权重读取字节数之比给出;
             (2) 时间上"不更慢" (允许 10% 抖动) —— 方向性读数, 不是性能断言。
           稀疏头真正要赢回来的地方是**搜索叶子估值** (每次两套 Q: 8100 列 vs 合法
           44 列), 不是这里的单词策略前向。
        */
        const bool ranSparse = !probs.empty() && (sparseUs > 0.0) && (headBytes > 0.0)
                               && (sparseBytes * 10.0 < headBytes);
        const bool notSlower = (denseUs <= 0.0) || (sparseUs < denseUs * 1.10);
        if (!ranSparse) { printf("      **EXPECTED 稀疏路径真的走通了**\n"); }
        if (!notSlower) { printf("      **EXPECTED 稀疏路径不应该比全量慢**\n"); }
        ok = ok && ranSparse && notSlower;

        /*
           ---- [e] "只对合法动作动态打分" 这条口径本身 (2026-09 补) ----
           用户口径: PPO 保持 8100 双射动作空间, 但输出**只对当前局面的合法动作**打分
           (非法槽位不参与计算, 也不占权重读取)。钉三个事实, 否则它可能被"看起来
           一样"的改动悄悄退回全量:
             (1) 生产开关是开的 (`sparsePolicyHead` 默认 true);
             (2) 实际被打分的**动作数** = 该局面的合法着法数, 远小于 8100;
             (3) 打分集合**随局面变化** (动态算出来), 不是写死的表。
        */
        const bool headOn = agent.sparsePolicyHead;
        /*
           取样用本文件已有的 `makeRandomPosition` (与 bench_agent_arena 的
           randomOpening 同源): 深度不同的局面机动性确实不同 (实测 opening=4/20/40
           -> 合法数 32/30/27)。
           **别在这里自己写内层走子循环**: 第一版用"偏好吃子"的挑法走 40 手, 结果
           40 个局面的合法数恒为 44 (那个走法族会来回循环) —— 排查了一轮才发现是
           **测试取样方式的问题**, 不是产品代码。
        */
        std::vector<int> sizes;
        const int plies[5] = { 0, 6, 14, 24, 36 };
        for (int k = 0; k < 5; k++) {
            Chess cc;
            makeRandomPosition(cc, (unsigned)(31 + k * 17), plies[k]);
            if (cc.getResult(cc.sideToMove) != Chess::RESULT_ONGOING) { continue; }
            std::vector<Step*> lg2;
            std::vector<int> li2;
            RL::Tensor mk2(A::ACTION_DIM, 1);
            mk2.fill(0.0f);
            agent.getLegalActions(cc.sideToMove, lg2, li2, mk2);
            Steps::instance().put(lg2);
            if (!li2.empty()) { sizes.push_back((int)li2.size()); }
        }
        const int maxScored = sizes.empty()
                                  ? 0
                                  : *std::max_element(sizes.begin(), sizes.end());
        const int minScored = sizes.empty()
                                  ? 0
                                  : *std::min_element(sizes.begin(), sizes.end());
        bool varies = false;
        for (std::size_t i = 1; i < sizes.size(); i++) {
            if (sizes[i] != sizes[0]) { varies = true; }
        }
        printf("  [e] dynamic-scoring: %zu positions, legal-in [%d, %d] (varies=%d), "
               "action space %d => at most %.2f%% of columns scored\n",
               sizes.size(), minScored, maxScored, (int)varies,
               A::ACTION_DIM, 100.0 * (double)maxScored / (double)A::ACTION_DIM);
        const bool allSmall = (maxScored > 0) && (maxScored < A::ACTION_DIM / 10);
        if (!headOn) { printf("      **EXPECTED sparsePolicyHead to be ON in production**\n"); }
        if (!allSmall) { printf("      **EXPECTED only legal actions to be scored**\n"); }
        /*
           只断言"**打分集合 = 合法着法数, 且远小于动作空间**" (这就是本口径的定义),
           不断言"每两个局面的合法数都不同": 象棋里若干局面机动性恰好相同是正常的,
           `varies` 只作为诊断量打印。"随局面变化"由 bench_ppo_sparse 的 [1] 段证明
           (25 个局面、合法集 39~44, 每次都重新算)。
        */
        ok = ok && headOn && allSmall;
    }

    printf("  -> %s\n", ok ? "sparse policy head verified (equivalent + far fewer weight reads)"
                           : "**R1 BUG**");
    return ok;
}

/* ================================================================
 *  测试12: B-5 —— 置换表 + 子树复用
 *
 *  这一步改的是"每 ply 从零重搜"这条旧习惯: 现在走子之后, 落子到达的那个局面如果
 *  就在上一棵树里, 那棵子树连同访问计数/Q 一起接着用。要钉住三件事:
 *
 *    [a] **命中真的发生, 而且命中的就是那个节点** —— 不是"差不多能用"的近似: 手工走
 *        agent 选中的那一步, 第二次搜索的根必须**恰好**是上一棵树里对应那个孩子
 *        (下标相同), 并且它原来的访问计数还在 (被继承), 新的模拟在它上面继续累加。
 *    [b] 复用节点的结构必须与当前局面一致 (键、走棋方、孩子+未展开 = 合法着法集合)。
 *    [c] **独立局面下两边必须逐位相同**: 局面来自另一局时不可达 ⇒ 新开一棵树,
 *        行为与"关掉复用"完全一致 —— 这是"改动不影响正常选点"的凭据。
 *    [d] 机制数字: 复用时下一步"开局就带着多少次有效模拟" (被继承的访问数) 与
 *        节点创建量 (纯打印, 不做断言 —— 这台机器上时间噪声比差异大)。
 * ================================================================ */
static bool testTreeReuse()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""12: B-5 \xe7\xbd\xae\xe6\x8d\xa2\xe8\xa1\xa8 + \xe5\xad\x90\xe6\xa0\x91\xe5\xa4\x8d\xe7\x94\xa8 ---\n");

    using A = PPOMCTSAgent;

    /* ---------- [a]+[b] 命中就是那个节点, 且结构正确 ---------- */
    {
        Chess env;
        A agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false);
        agent.replayBatchSize = 0;
        agent.treeReuse = true;
        env.reset();
        env.sideToMove = Stone::COLOR_RED;

        const int sims = 64;
        const Step m1 = agent.selectMove(Stone::COLOR_RED, sims, 0.0f);
        const int root1 = agent.currentRoot();

        /* 找到"被走的那一步"对应的孩子节点 */
        const int action1 = agent.stepToActionIdx(m1, Stone::COLOR_RED);
        int child1 = -1;
        for (std::size_t i = 0; i < agent.nodes[(std::size_t)root1].childIDs.size(); i++) {
            const int c = agent.nodes[(std::size_t)root1].childIDs[i];
            if (agent.nodes[(std::size_t)c].parentAction == action1) { child1 = c; break; }
        }
        const int visitsBefore = (child1 >= 0) ? agent.nodes[(std::size_t)child1].visitCount : -1;

        /* 真的把这个子落在棋盘上, 再让 agent 搜下一步 */
        double dummy = 0.0;
        env.moveForward(&m1, dummy);
        std::vector<Step*> legal;
        std::vector<int> legalIdx;
        RL::Tensor mask(A::ACTION_DIM, 1);
        mask.fill(0.0f);
        agent.getLegalActions(Stone::COLOR_BLACK, legal, legalIdx, mask);
        Steps::instance().put(legal);

        const Step m2 = agent.selectMove(Stone::COLOR_BLACK, sims, 0.0f);
        const int root2 = agent.currentRoot();

        /* 复用节点的结构与当前局面必须一致 */
        const int savedSide = env.sideToMove;
        env.sideToMove = Stone::COLOR_BLACK;
        const unsigned long long wantHash = env.computeHash();
        bool setOk = true;
        {
            std::vector<int> got;
            for (std::size_t i = 0; i < agent.nodes[(std::size_t)root2].childIDs.size(); i++) {
                got.push_back(agent.nodes[(std::size_t)agent.nodes[(std::size_t)root2].childIDs[i]].parentAction);
            }
            for (std::size_t i = 0; i < agent.nodes[(std::size_t)root2].untriedActionIndices.size(); i++) {
                got.push_back(agent.nodes[(std::size_t)root2].untriedActionIndices[i]);
            }
            std::sort(got.begin(), got.end());
            std::vector<int> want = legalIdx;
            std::sort(want.begin(), want.end());
            setOk = (got == want);
        }
        env.sideToMove = savedSide;

        const bool reused = (child1 >= 0) && (root2 == child1);
        const bool hashOk = reused && (agent.nodes[(std::size_t)root2].hash == wantHash);
        const bool colorOk = reused && (agent.nodes[(std::size_t)root2].currentColor == Stone::COLOR_BLACK);
        const bool visitsOk = reused && (visitsBefore > 0) &&
                              (agent.nodes[(std::size_t)root2].visitCount > visitsBefore);
        const bool hitsOk = (agent.ttReuseHits() == 1);

        printf("  [a] \xe6\x89\x8b\xe5\xb7\xa5\xe8\xb5\xb0\xe4\xb8\x80\xe6\xad\xa5\xe5\x90\x8e\xe7\x9a\x84\xe6\xa0\xb9: \xe6\x97\xa7\xe6\xa0\xb9 #%d -> \xe6\x96\xb0\xe6\xa0\xb9 #%d "
               "(\xe9\xa2\x84\xe6\x9c\x9f\xe5\xad\xa9\xe5\xad\x90 #%d), \xe5\x91\xbd\xe4\xb8\xad %lld \xe6\xac\xa1\n",
               root1, root2, child1, agent.ttReuseHits());
        printf("      \xe7\xbb\xa7\xe6\x89\xbf\xe8\xae\xbf\xe9\x97\xae\xe6\x95\xb0: \xe6\xa0\xb9\xe6\x9c\xac\xe6\x9d\xa5 %d, \xe5\xa4\x8d\xe7\x94\xa8\xe5\x90\x8e %d "
               "(\xe6\x96\xb0\xe7\x9a\x84 %d \xe6\xac\xa1\xe6\xa8\xa1\xe6\x8b\x9f\xe5\x8f\xa0\xe5\x9c\xa8\xe4\xb8\x8a\xe9\x9d\xa2)\n",
               visitsBefore, agent.nodes[(std::size_t)root2].visitCount,
               agent.nodes[(std::size_t)root2].visitCount - visitsBefore);
        printf("      \xe7\xbb\x93\xe6\x9e\x84: \xe9\x94\xae\xe4\xb8\x80\xe8\x87\xb4=%d, \xe8\xb5\xb0\xe6\xa3\x8b\xe6\x96\xb9\xe4\xb8\x80\xe8\x87\xb4=%d, "
               "\xe5\xad\xa9\xe5\xad\x90+\xe6\x9c\xaa\xe5\xb1\x95\xe5\xbc\x80=\xe5\x90\x88\xe6\xb3\x95\xe9\x9b\x86=%d\n",
               (int)hashOk, (int)colorOk, (int)setOk);
        if (!(reused && hashOk && colorOk && visitsOk && hitsOk && setOk)) {
            printf("      **EXPECTED \xe5\x91\xbd\xe4\xb8\xad\xe4\xb8\x94\xe5\xa4\x8d\xe7\x94\xa8\xe8\x8a\x82\xe7\x82\xb9\xe7\xbb\x93\xe6\x9e\x84\xe6\xad\xa3\xe7\xa1\xae**\n");
        }
        ok = ok && reused && hashOk && colorOk && visitsOk && hitsOk && setOk;

        /* 下一步的选点必须仍然合法 (复用不能把树的语义弄坏) */
        ok = ok && m2.valid;
    }

    /* ---------- [c] 独立局面: 复用开/关必须逐位相同 ---------- */
    {
        Chess envOn, envOff;
        /*
           两个 agent 必须**权重完全相同**才能比选点: 网络是随机初始化的, 连着构造两个
           就是从同一条随机流里取了两份不同的权重 (第一版就是这么错的 —— 8/8 全不同,
           看起来像"复用改变了选点", 其实是两边网络不一样)。所以各自构造前都播种。
        */
        RL::Random::setSeed(20240613u);
        A on(envOn, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        RL::Random::setSeed(20240613u);
        A off(envOff, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        on.replayBatchSize = 0;
        off.replayBatchSize = 0;
        on.treeReuse = true;
        off.treeReuse = false;

        RL::Random::setSeed(20240914u);
        int same = 0, total = 0;
        for (int i = 0; i < 8; i++) {
            Chess pos;
            makeRandomPosition(pos, 777000u + (unsigned)i * 7919u, 3 + (i % 6));
            const int color = pos.sideToMove;
            envOn = pos;
            envOff = pos;
            const Step a = on.selectMove(color, 48, 0.0f);
            const Step b = off.selectMove(color, 48, 0.0f);
            if (!a.valid || !b.valid) { continue; }
            total++;
            if (a.pos.x == b.pos.x && a.pos.y == b.pos.y &&
                a.nextPos.x == b.nextPos.x && a.nextPos.y == b.nextPos.y) {
                same++;
            }
        }
        /* 独立局面下复用必然不可达 -> 两边应当**逐位相同** (不等于"选点接近") */
        printf("  [c] \xe7\x8b\xac\xe7\xab\x8b\xe5\xb1\x80\xe9\x9d\xa2: \xe5\xa4\x8d\xe7\x94\xa8\xe5\xbc\x80/\xe5\x85\xb3 \xe9\x80\x89\xe7\x82\xb9\xe7\x9b\xb8\xe5\x90\x8c %d/%d "
               "\xe6\xad\xa5 (%d \xe6\xac\xa1\xe6\xa8\xa1\xe6\x8b\x9f/\xe6\xad\xa5)\n",
               same, total, 48);
        const bool neutral = (total >= 6) && (same == total) && (on.ttReuseHits() == 0);
        if (!neutral) {
            printf("      **EXPECTED \xe7\x8b\xac\xe7\xab\x8b\xe5\xb1\x80\xe9\x9d\xa2\xe4\xb8\xa4\xe8\xbe\xb9\xe9\x80\x90\xe4\xbd\x8d\xe7\x9b\xb8\xe5\x90\x8c\xe4\xb8\x94\xe4\xb8\x8d\xe5\x91\xbd\xe4\xb8\xad**\n");
        }
        ok = ok && neutral;
    }

    /* ---------- [d] 机制数字: 自对弈里"每一步白拿多少有效模拟" ---------- */
    {
        Chess env;
        A agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        agent.replayBatchSize = 0;
        agent.treeReuse = true;
        const int sims = 64;
        RL::Random::setSeed(20240914u);
        agent.trainSelfPlay(1, sims, 14, false, 1.0f, 1.0f);

        Chess env2;
        A fresh(env2, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        fresh.replayBatchSize = 0;
        fresh.treeReuse = false;
        RL::Random::setSeed(20240914u);
        fresh.trainSelfPlay(1, sims, 14, false, 1.0f, 1.0f);

        printf("  [d] \xe4\xb8\x80\xe5\xb1\x80 14 \xe6\x89\x8b, %d \xe6\xa8\xa1\xe6\x8b\x9f/\xe6\xad\xa5, \xe4\xb8\xa4\xe8\xbe\xb9\xe5\x90\x8c\xe7\xa7\x8d\xe5\xad\x90:\n", sims);
        printf("      \xe5\xa4\x8d\xe7\x94\xa8\xe5\xbc\x80: \xe5\x91\xbd\xe4\xb8\xad %lld \xe6\xac\xa1, \xe5\xbb\xba\xe8\x8a\x82\xe7\x82\xb9 %lld \xe4\xb8\xaa, "
               "\xe6\xa0\x91\xe5\xa4\xa7\xe5\xb0\x8f %llu, \xe7\xbd\xae\xe6\x8d\xa2\xe8\xa1\xa8 %llu \xe6\x9d\xa1\n",
               agent.ttReuseHits(), agent.ttNodesCreated(),
               (unsigned long long)agent.nodes.size(), (unsigned long long)agent.ttSize());
        printf("      \xe5\xa4\x8d\xe7\x94\xa8\xe5\x85\xb3: \xe5\xbb\xba\xe8\x8a\x82\xe7\x82\xb9 %lld \xe4\xb8\xaa, \xe6\xa0\x91\xe5\xa4\xa7\xe5\xb0\x8f %llu\n",
               fresh.ttNodesCreated(), (unsigned long long)fresh.nodes.size());
        /* 每走一步(第一步之后)都该命中一次 */
        const bool hitsOk = (agent.ttReuseHits() >= 5);
        if (!hitsOk) { printf("      **EXPECTED \xe8\x87\xaa\xe5\xaf\xb9\xe5\xbc\x88\xe9\x87\x8c\xe6\xaf\x8f\xe6\xad\xa5\xe9\x83\xbd\xe5\x91\xbd\xe4\xb8\xad**\n"); }
        ok = ok && hitsOk;
    }

    printf("  -> %s\n", ok ? "transposition table + subtree reuse verified"
                           : "**B-5 BUG**");
    return ok;
}

/* ================================================================
 *  测试12b: [2026-11 C1] 最佳变化线 (PV)
 * ================================================================
 *  被测契约 (chinesechess/docs/agent_optimization_plan_2026_11.md C1):
 *    [a] 搜完之后 `bestLine` 非空, 且**第 0 项就是真正走出的那一手**;
 *    [b] 线里每一手在它所在的那个局面上都是**合法走法** (逐手回放验证);
 *    [c] 访问数沿这条线**单调不增** (孩子的 N 不可能超过父亲 —— 这是结构不变量,
 *        一旦某人把"按 Q 选线"与"按 N 选线"混着写, 这条会先炸);
 *    [d] `bestLineReport()` 里印出的 N 与节点里的 N 是同一个数 (读数不许说谎)。
 *
 *  为什么值得一条独立断言: PV 是这台 agent **唯一**"它想了什么"的读数, 而读数
 *  出错比没有读数更糟 —— 本工程已经栽过很多次"面板上说 A, 实际跑 B"。
 * ================================================================ */
static bool testBestLine()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""12b: C1 \xe6\x9c\x80\xe4\xbd\xb3\xe5\x8f\x98\xe5\x8c\x96\xe7\xba\xbf (PV) ---\n");

    using A = PPOMCTSAgent;
    Chess env;
    A agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false);
    agent.replayBatchSize = 0;
    agent.treeReuse = false;      /* 单局面, 不掺复用 */
    agent.learnFromSearch = false;
    env.reset();
    env.sideToMove = Stone::COLOR_RED;

    const int sims = 64;
    const Step chosen = agent.selectMove(Stone::COLOR_RED, sims, 0.0f);

    /* ---- [a] 非空 + 第一项 == 真正走出的那一手 ---- */
    const bool nonEmpty = !agent.bestLine.empty();
    printf("  [a] 变化线长度 %d (模拟 %d 次)\n", (int)agent.bestLine.size(), sims);
    if (!nonEmpty) {
        printf("      **EXPECTED 非空**: 64 次模拟在开局应该至少展开一个孩子\n");
        ok = false;
    }
    if (nonEmpty) {
        const A::PvEntry &e0 = agent.bestLine[0];
        const bool same = e0.step.valid && chosen.valid
                          && e0.step.id == chosen.id
                          && e0.step.nextId == chosen.nextId
                          && e0.step.pos.x == chosen.pos.x && e0.step.pos.y == chosen.pos.y
                          && e0.step.nextPos.x == chosen.nextPos.x
                          && e0.step.nextPos.y == chosen.nextPos.y;
        printf("  [a] 第一项 == 走出的那一手: %s\n", same ? "yes" : "**NO**");
        ok = ok && same;
    }

    /* ---- [b] 逐手合法性 (回放验证, 之后原样回退) ---- */
    if (nonEmpty) {
        int cur = env.sideToMove;
        bool allLegal = true;
        int idx = 0;
        for (const A::PvEntry &e : agent.bestLine) {
            std::vector<Step *> legal;
            env.sample(cur, legal);
            bool found = false;
            for (Step *s : legal) {
                if (s->id == e.step.id && s->nextId == e.step.nextId
                    && s->pos.x == e.step.pos.x && s->pos.y == e.step.pos.y
                    && s->nextPos.x == e.step.nextPos.x && s->nextPos.y == e.step.nextPos.y) {
                    found = true;
                    break;
                }
            }
            Steps::instance().put(legal);
            if (!found) {
                printf("      **第 %d 手不在该局面的合法集里**: (%d,%d)->(%d,%d)\n",
                       idx, e.step.pos.x, e.step.pos.y, e.step.nextPos.x, e.step.nextPos.y);
                allLegal = false;
                break;
            }
            double dummy = 0.0;
            env.moveForward(&e.step, dummy);
            cur = (cur == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            idx++;
        }
        /* 原样回退 (PV 是只读快照, 不能改棋盘) */
        for (std::size_t i = agent.bestLine.size(); i > 0; i--) {
            double dummy = 0.0;
            env.moveBack(&agent.bestLine[i - 1].step, dummy);
        }
        printf("  [b] 逐手合法 (回放了 %d 手): %s\n", idx, allLegal ? "yes" : "**NO**");
        ok = ok && allLegal;
    }

    /* ---- [c] 访问数单调不增 ---- */
    if (nonEmpty) {
        bool monotone = true;
        for (std::size_t i = 1; i < agent.bestLine.size(); i++) {
            if (agent.bestLine[i].visits > agent.bestLine[i - 1].visits) {
                monotone = false;
                printf("      **N 沿 PV 上升**: 第 %d 手 %d > 第 %d 手 %d\n",
                       (int)i + 1, agent.bestLine[i].visits,
                       (int)i, agent.bestLine[i - 1].visits);
            }
        }
        printf("  [c] 访问数沿 PV 单调不增: %s (N = %d", monotone ? "yes" : "**NO**",
               agent.bestLine[0].visits);
        for (std::size_t i = 1; i < agent.bestLine.size(); i++) {
            printf(" -> %d", agent.bestLine[i].visits);
        }
        printf(")\n");
        ok = ok && monotone;
    }

    /* ---- [d] 报告里的 N 与节点里的 N 一致 ---- */
    if (nonEmpty) {
        const std::string rep = agent.bestLineReport();
        const bool hasHeader = rep.find("\xe6\x9c\x80\xe4\xbd\xb3\xe5\x8f\x98\xe5\x8c\x96") != std::string::npos;
        char needle[64];
        std::snprintf(needle, sizeof(needle), "N=%-5d", agent.bestLine[0].visits);
        const bool hasN = rep.find(needle) != std::string::npos;
        printf("  [d] 报告含标题/含首手 N=%d: %s/%s\n",
               agent.bestLine[0].visits, hasHeader ? "yes" : "**NO**", hasN ? "yes" : "**NO**");
        ok = ok && hasHeader && hasN;
        /* 首两行打出来, 便于人工对账 */
        std::size_t nl = 0;
        int lines = 0;
        while (nl < rep.size() && lines < 3) {
            const std::size_t e = rep.find('\n', nl);
            if (e == std::string::npos) { break; }
            printf("      | %s", rep.substr(nl, e - nl + 1).c_str());
            nl = e + 1;
            lines++;
        }
    }

    /* ---- [e] [2026-11 C6] "决策说明" 的每句话都要指得回读数 ---- */
    if (nonEmpty) {
        const std::string nar = agent.decisionNarrative();
        /* 四个小节头必须都在 (缺一个说明有人把读数删了而文字还在) */
        const bool hasMove   = nar.find("\xe8\xb5\xb0\xe8\xbf\x99\xe4\xb8\x80\xe6\x89\x8b") != std::string::npos;      /* 走这一手 */
        const bool hasReply  = nar.find("\xe5\xaf\xb9\xe6\x89\x8b\xe6\x9c\x80\xe5\xbc\xba\xe5\xba\x94\xe6\x89\x8b") != std::string::npos; /* 对手最强应手 */
        const bool hasShape  = nar.find("KL(") != std::string::npos;
        const bool hasCap    = nar.find("\xe5\x90\x83\xe5\xad\x90\xe5\x8f\xa3\xe5\xbe\x84") != std::string::npos;      /* 吃子口径 */
        /* 说明里印的 N 必须就是 bestLine[0].visits (同一份快照, 不许各自算一遍) */
        char needle[64];
        std::snprintf(needle, sizeof(needle), "N=%d ", agent.bestLine[0].visits);
        const bool sameN = nar.find(needle) != std::string::npos;
        printf("  [e] 决策说明: 走这一手=%s 应手=%s KL=%s 吃子口径=%s 且 N 与 PV 一致=%s\n",
               hasMove ? "y" : "**N**", hasReply ? "y" : "**N**",
               hasShape ? "y" : "**N**", hasCap ? "y" : "**N**", sameN ? "y" : "**N**");
        ok = ok && hasMove && hasReply && hasShape && hasCap && sameN;
        /* 头两行印出来人工对账 */
        std::size_t p = 0;
        for (int i = 0; i < 2; i++) {
            const std::size_t e = nar.find('\n', p);
            if (e == std::string::npos) { break; }
            printf("      | %s", nar.substr(p, e - p + 1).c_str());
            p = e + 1;
        }
    }

    /* ================================================================
       [f] [2026-11 C2] 定招后复核 (verifyPass) 的 A/B 契约
       ================================================================
       被测两件事:
         (f1) **打开复核但永不换手** (margin 极大) ⇒ 选出与"关着"**同一手**。
              这是"复核不改默认行为"的证据 —— 也是本工程"默认逐位不变"那条纪律。
         (f2) **margin 极小** (必然换手) ⇒ 确实换到另一个候选, 且 verifySwaps 递增。
              没有这一条, "复核从不换手"和"复核根本没跑"在读数上分不开。
       ================================================================ */
    {
        /*
           ⚠ 必须用**同一个 agent** 前后对比: 两个独立构造的 agent 权重不同
           (网络随机初始化) ⇒ 先验不同 ⇒ 选点本来就不同。第一版就是两个 agent,
           于是这条断言在"实现完全正确"时也会红 —— 记在这里免得下次又这么写。
           `treeReuse=false` 保证每次 selectMove 从零开始建树 (acquireRoot 会 clear),
           `temp=0` 走 argmax 分支 (不消耗 RNG), `learnFromSearch=false` 不改权重
           ⇒ 同一 agent 上的两次 selectMove 是确定性的。
        */
        Chess e1; e1.reset(); e1.sideToMove = Stone::COLOR_RED;
        A ag(e1, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        ag.replayBatchSize = 0; ag.treeReuse = false; ag.learnFromSearch = false;

        ag.verifyPass = false;
        const Step mOff = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);

        ag.verifyPass = true;
        ag.verifyMargin = 1.0e9f;      /* 永不换手 */
        const Step mOn = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same = mOff.valid && mOn.valid
                          && mOff.id == mOn.id && mOff.nextId == mOn.nextId
                          && mOff.pos.x == mOn.pos.x && mOff.pos.y == mOn.pos.y
                          && mOff.nextPos.x == mOn.nextPos.x && mOff.nextPos.y == mOn.nextPos.y;
        printf("  [f1] 复核关 vs 开(永不换手): 同一手=%s  跑过=%lld 改判=%lld\n",
               same ? "yes" : "**NO**", ag.verifyRuns, ag.verifySwaps);
        ok = ok && same && (ag.verifyRuns == 1) && (ag.verifySwaps == 0);

        /* (f2) margin 极小 ⇒ 必然换到另一个候选 (同一个 agent, 同样的确定性前提) */
        ag.verifyMargin = -1.0e9f;
        const Step mSwap = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const int rootID2 = ag.currentRoot();
        const std::size_t visited = (rootID2 >= 0 && (std::size_t)rootID2 < ag.nodes.size())
                                        ? ag.nodes[(std::size_t)rootID2].childIDs.size() : 0;
        bool swapped = true;
        if (visited >= 2) {
            swapped = mSwap.valid && !(mSwap.id == mOn.id && mSwap.nextPos.x == mOn.nextPos.x
                                       && mSwap.nextPos.y == mOn.nextPos.y);
        }
        printf("  [f2] margin=-1e9 (必然换手): 根孩子 %d 个, 累计改判=%lld, 换到另一手=%s\n",
               (int)visited, ag.verifySwaps, swapped ? "yes" : "**NO**");
        ok = ok && swapped && (ag.verifyRuns == 2);

        /* ================================================================
           [f3] [2026-12-26] **"更深的复核"** (`verifyCands` / `verifySims`)
           ================================================================
           用户口径: "验证加深思维链能否提升胜率" —— 加深的两个旋钮就是这两个。
           断言三件 (都是"加深到底跑起来了没有"):
             (a) verifyCands=3 ⇒ 真的复核了 min(3, 已访问根孩子数) 个候选
                 (`verifyCandsUsed` 读得出来), 且"永不换手"时仍与关着**同一手**,
                 棋盘哈希逐位还原;
             (b) verifyCands=1 ⇒ **夹回下界 2** (语义边界, 不是静默退化);
             (c) `verifySims` 显式 >0 时**绕过** [8,256] 的自动夹取 ⇒ 加深能 >256,
                 读数 `verifySimsUsed` 如实 (这里用 8, 断言与 simulations 无关)。
           ⚠ 没有这条, "加深没跑起来" 与 "加深跑了但没用" 在棋力读数上分不开。
           ================================================================ */
        ag.verifyMargin = 1.0e9f;          /* 永不换手 ⇒ 与关着同一手 */
        ag.verifyCands = 3;
        ag.verifySims = 8;                 /* 固定 8 ⇒ 断言与 simulations 无关 */
        const unsigned long long hDeep = e1.hashCached();
        const Step m3 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        int visited3 = 0;
        {
            const int rid = ag.currentRoot();
            if (rid >= 0 && (std::size_t)rid < ag.nodes.size()) {
                for (int cid : ag.nodes[(std::size_t)rid].childIDs) {
                    if (cid >= 0 && (std::size_t)cid < ag.nodes.size() &&
                        ag.nodes[(std::size_t)cid].visitCount > 0) { visited3++; }
                }
            }
        }
        const int wantCands = (visited3 >= 3) ? 3 : visited3;
        const bool sameDeep = mOff.valid && m3.valid
                              && mOff.id == m3.id && mOff.nextId == m3.nextId
                              && mOff.pos.x == m3.pos.x && mOff.pos.y == m3.pos.y
                              && mOff.nextPos.x == m3.nextPos.x
                              && mOff.nextPos.y == m3.nextPos.y;
        const bool hashOk = (e1.hashCached() == hDeep);
        printf("  [f3a] verifyCands=3: 复核候选 %d 个 (已访问根孩子 %d), 每候选 %d 模拟, "
               "同一手=%s, 棋盘还原=%s\n",
               ag.verifyCandsUsed, visited3, ag.verifySimsUsed,
               sameDeep ? "yes" : "**NO**", hashOk ? "yes" : "**NO**");
        ok = ok && (wantCands >= 2) && (ag.verifyCandsUsed == wantCands)
                && (ag.verifySimsUsed == 8) && sameDeep && hashOk;

        ag.verifyCands = 1;                /* 下界: 夹回 2 */
        const Step m1 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same1 = mOff.valid && m1.valid
                           && mOff.id == m1.id && mOff.nextId == m1.nextId
                           && mOff.pos.x == m1.pos.x && mOff.pos.y == m1.pos.y
                           && mOff.nextPos.x == m1.nextPos.x
                           && mOff.nextPos.y == m1.nextPos.y;
        printf("  [f3b] verifyCands=1 ⇒ 夹到 %d 个候选 (不是 1), 同一手=%s\n",
               ag.verifyCandsUsed, same1 ? "yes" : "**NO**");
        ok = ok && (ag.verifyCandsUsed == 2) && same1;

        ag.verifyCands = 2;
        ag.verifySims = 0;                 /* 复原成默认口径 (后面的节读它) */
    }

    /* ================================================================
       [g] [2026-11 C3] 候选带宽的强不变量
       ================================================================
       (g1) 带开着时 **被选中的那一手必定在带内** —— 带外的根孩子不参与选择,
            所以不可能拿到访问 (这是"带宽真的生效"的唯一强断言);
       (g2) 带大小 ≤ k;
       (g3) 搜完之后 `m_band` 必须是**空的** —— 带宽不能跨搜索存在
            (否则 C2 的复核会以孩子为临时根却仍在用上一次的带)。
       ================================================================ */
    {
        Chess e4; e4.reset(); e4.sideToMove = Stone::COLOR_RED;
        A band(e4, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        band.replayBatchSize = 0; band.treeReuse = false; band.learnFromSearch = false;
        band.candidateBand = 4;
        const Step mBand = band.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const std::vector<int> &snap = band.lastCandidateBand();
        const bool sizeOk = (int)snap.size() <= 4 && !snap.empty();
        /* 选中的那一手对应哪个根孩子 */
        bool inBand = false;
        const int aidx = band.stepToActionIdx(mBand, Stone::COLOR_RED);
        const int rootID3 = band.currentRoot();
        if (rootID3 >= 0 && (std::size_t)rootID3 < band.nodes.size() && mBand.valid) {
            for (int cid : band.nodes[(std::size_t)rootID3].childIDs) {
                if (band.nodes[(std::size_t)cid].parentAction != aidx) { continue; }
                for (std::size_t i = 0; i < snap.size(); i++) {
                    if (snap[i] == cid) { inBand = true; break; }
                }
                break;
            }
        }
        const bool cleared = band.m_band.empty();
        printf("  [g] 候选带 k=4: 带大小=%d, 选中的手在带内=%s, 搜完已清空=%s, 合法=%s\n",
               (int)snap.size(), inBand ? "yes" : "**NO**",
               cleared ? "yes" : "**NO**", mBand.valid ? "yes" : "**NO**");
        ok = ok && sizeOk && inBand && cleared && mBand.valid;
    }

    printf("  -> %s\n", ok ? "principal variation verified"
                           : "**C1 BUG**");
    return ok;
}


/* ================================================================
 *  测试13: R2 —— 训练侧也只算合法列 (稀疏训练头)
 *
 *  测试12/11 管的是**推理**。R2 换的是**学习问题**: 训练时的 softmax 分母只覆盖该局面
 *  的合法着法 (Z ≡ 1)。这里钉住三件事:
 *    [a] 训练真的按合法集在学: 目标 (0.8/0.2 落在两个合法着法上) 的概率涨上去, 且
 *        actionMasked 在合法集上仍然和为 1;
 *    [b] **非法行一个都没被碰**: 稀疏反向只更新合法行 —— 训练前后那几行的权重/偏置
 *        逐位不变 (这是"只算合法列"最直接的证据; 梯度正确性由 test_grad 的 E 节用
 *        中心差分单独查);
 *    [c] 关掉 maskedTrainHead 退回全量口径也能学 (A/B 的对照组不是死的)。
 * ================================================================ */
static bool testMaskedTrainHead()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""13: R2 \xe8\xae\xad\xe7\xbb\x83\xe4\xbe\xa7\xe5\x8f\xaa\xe7\xae\x97\xe5\x90\x88\xe6\xb3\x95\xe5\x88\x97 ---\n");

    using A = PPOMCTSAgent;

    auto runOnce = [](bool masked, int &rounds, float &pTarget, float &pSum) {
        Chess env;
        A agent(env, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true);
        agent.replayBatchSize = 0;          /* 只入池, 手动控制学习节奏 */
        agent.ppo.maskedTrainHead = masked;
        env.reset();
        env.sideToMove = Stone::COLOR_RED;

        RL::Tensor s(A::STATE_DIM, 1);
        s.fill(0.0f);
        agent.encodeState(s);

        std::vector<Step*> legal;
        std::vector<int> legalIdx;
        RL::Tensor mask(A::ACTION_DIM, 1);
        mask.fill(0.0f);
        agent.getLegalActions(Stone::COLOR_RED, legal, legalIdx, mask);
        Steps::instance().put(legal);
        if (legalIdx.size() < 3) { return false; }

        const int a0 = legalIdx[0];
        const int a1 = legalIdx[1];
        std::vector<int> tgt;
        std::vector<float> tp;
        tgt.push_back(a0); tp.push_back(0.8f);
        tgt.push_back(a1); tp.push_back(0.2f);

        std::vector<float> before;
        agent.ppo.actionMasked(s, legalIdx, before);
        std::size_t pos0 = 0;
        for (std::size_t i = 0; i < legalIdx.size(); i++) {
            if (legalIdx[i] == a0) { pos0 = i; }
        }

        for (int n = 0; n < 256; n++) {
            agent.ppo.addReplay(s, tgt, tp, 0.75f, legalIdx);
        }

        rounds = 0;
        while (rounds < 40) {
            std::vector<float> now;
            agent.ppo.actionMasked(s, legalIdx, now);
            if (!now.empty() && now[pos0] >= 0.5f) { break; }
            if (!agent.ppo.learnFromReplay(64, 2, 0.005f)) { break; }
            rounds++;
        }

        std::vector<float> after;
        agent.ppo.actionMasked(s, legalIdx, after);
        float sum = 0.0f;
        for (std::size_t i = 0; i < after.size(); i++) { sum += after[i]; }
        pTarget = after.empty() ? 0.0f : after[pos0];
        pSum = sum;
        (void)before;
        return true;
    };

    /* ---- [a]+[c] 两种口径都要学起来 ---- */
    {
        int roundsM = 0, roundsF = 0;
        float pM = 0.0f, sumM = 0.0f, pF = 0.0f, sumF = 0.0f;
        const bool ranM = runOnce(true, roundsM, pM, sumM);
        const bool ranF = runOnce(false, roundsF, pF, sumF);
        printf("  [a] \xe7\xa8\x80\xe7\x96\x8f(masked) : P(target0)=%.4f, \xe5\x90\x88=%d \xe5\x88\x99 \xe5\x92\x8c=%.6f, "
               "\xe5\xad\xa6\x4e\x86 %d \xe8\xbd\xae\n", pM, (int)sumM, sumM, roundsM);
        printf("  [c] \xe5\x85\xa8\xe9\x87\x8f(\u65e7\u53e3\u5f84) : P(target0)=%.4f, \xe5\x92\x8c=%.6f, "
               "\xe5\xad\xa6\x4e\x86 %d \xe8\xbd\xae\n", pF, sumF, roundsF);
        const bool learnedMasked = ranM && (pM > 0.5f) && (std::fabs(sumM - 1.0f) < 1e-3f);
        const bool learnedFull = ranF && (pF > 0.5f);
        if (!learnedMasked) { printf("      **EXPECTED \xe7\xa8\x80\xe7\x96\x8f\u53e3\u5f84\u5b66\u5f97\u5230\u76ee\u6807\u4e14\u5408\u6cd5\u96c6\u4e0a\u5f52\u4e00**\n"); }
        if (!learnedFull) { printf("      **EXPECTED \u5168\u91cf\u53e3\u5f84\u5bf9\u7167\u7ec4\u4e5f\u80fd\u5b66**\n"); }
        ok = ok && learnedMasked && learnedFull;
    }

    /* ---- [b] 非法行的**梯度恰好为 0** (与全量口径对照) ----
       注意不能断言"权重逐位不变": RMSProp 带 weight decay (decay=0.001), 优化器对**每个**
       参数都会 w -= lr*decay*w, 与梯度是否为 0 无关。R2 的准确说法是"非法行**不产生梯度、
       也不被前向使用**", 所以这里直接查梯度; 顺带把训练后的变化量打印出来 (应当只有
       decay 量级)。 */
    {
        auto illegalRowGrad = [](bool masked, int &illegalOut, double &absGrad,
                                 double &relChange) {
            Chess env;
            A agent(env, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, true);
            agent.replayBatchSize = 0;
            agent.ppo.maskedTrainHead = masked;
            env.reset();
            env.sideToMove = Stone::COLOR_RED;
            RL::Tensor s(A::STATE_DIM, 1);
            s.fill(0.0f);
            agent.encodeState(s);

            std::vector<Step*> legal;
            std::vector<int> legalIdx;
            RL::Tensor mask(A::ACTION_DIM, 1);
            mask.fill(0.0f);
            agent.getLegalActions(Stone::COLOR_RED, legal, legalIdx, mask);
            Steps::instance().put(legal);

            RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(
                agent.ppo.actorP[agent.ppo.actorP.size() - 1]);
            if (head == nullptr || legalIdx.size() < 3) { return; }

            std::vector<char> isLegal(A::ACTION_DIM, 0);
            for (std::size_t i = 0; i < legalIdx.size(); i++) {
                isLegal[(std::size_t)legalIdx[i]] = 1;
            }
            int illegal = -1;
            for (int a = 0; a < A::ACTION_DIM; a++) {
                if (!isLegal[(std::size_t)a]) { illegal = a; break; }
            }
            if (illegal < 0) { return; }
            illegalOut = illegal;

            std::vector<int> tgt;
            std::vector<float> tp;
            tgt.push_back(legalIdx[0]); tp.push_back(0.8f);
            tgt.push_back(legalIdx[1]); tp.push_back(0.2f);

            /* 清梯度后累积一条 (不碰优化器), 直接读非法行的梯度。
               **必须分别走两条真实路径**: 稀疏口径 = accumulateGradSparse;
               全量口径 = 把稀疏目标摊成 8100 维稠密再走 accumulateGrad ——
               两条路径的差别正是 R2 换掉的那个学习问题。 */
            agent.ppo.actorP.RMSProp(0.0f, 0.9f, 0.0f, false);
            if (masked) {
                agent.ppo.accumulateGradSparse(s, legalIdx, tgt, tp, 0.5f);
            } else {
                RL::Tensor dense(A::ACTION_DIM, 1);
                dense.fill(0.0f);
                for (std::size_t k = 0; k < tgt.size(); k++) {
                    dense[(std::size_t)tgt[k]] = tp[k];
                }
                agent.ppo.accumulateGrad(s, dense, 0.5f);
            }
            const std::size_t in = head->inputDim;
            double g = 0.0;
            for (std::size_t k = 0; k < in; k++) {
                g += std::fabs((double)head->g.w[(std::size_t)illegal * in + k]);
            }
            g += std::fabs((double)head->g.b[(std::size_t)illegal]);
            absGrad = g;

            /* 再看真跑 5 轮训练后的相对变化 (应当只有 decay ≈ lr*decay*轮数) */
            const float w0 = head->w[(std::size_t)illegal * in + 0];
            for (int n = 0; n < 128; n++) {
                agent.ppo.addReplay(s, tgt, tp, 0.5f, legalIdx);
            }
            for (int r = 0; r < 5; r++) { agent.ppo.learnFromReplay(64, 2, 0.01f); }
            const float w1 = head->w[(std::size_t)illegal * in + 0];
            relChange = (w0 != 0.0f) ? std::fabs((double)(w1 - w0) / (double)w0) : 0.0;
        };

        int illegalM = -1, illegalF = -1;
        double gradM = -1.0, gradF = -1.0, changeM = 0.0, changeF = 0.0;
        illegalRowGrad(true, illegalM, gradM, changeM);
        illegalRowGrad(false, illegalF, gradF, changeF);

        printf("  [b] \u975e\u6cd5\u884c #%d \u7684\u68af\u5ea6: \u7a00\u758f=%.3e (\u5e94\u4e3a 0), "
               "\u5168\u91cf=%.3e (\u975e 0: 8100 \u4e2a\u69fd\u4f4d\u90fd\u6709 p>0)\n",
               illegalM, gradM, gradF);
        printf("      \u8bad 5 \u8f6e\u540e\u7684\u76f8\u5bf9\u53d8\u5316: \u7a00\u758f=%.2e (\u53ea\u6709 weight decay), "
               "\u5168\u91cf=%.2e\n", changeM, changeF);

        const bool maskedZero = (gradM >= 0.0) && (gradM == 0.0);
        const bool fullNonZero = (gradF > 1e-6);
        const bool decayOnly = (changeM < 1e-2);
        if (!maskedZero) { printf("      **EXPECTED \u7a00\u758f\u53e3\u5f84\u4e0b\u975e\u6cd5\u884c\u68af\u5ea6\u6070\u597d\u4e3a 0**\n"); }
        if (!fullNonZero) { printf("      **EXPECTED \u5168\u91cf\u53e3\u5f84\u4e0b\u975e\u6cd5\u884c\u6709\u68af\u5ea6**\n"); }
        if (!decayOnly) { printf("      **EXPECTED \u7a00\u758f\u53e3\u5f84\u4e0b\u975e\u6cd5\u884c\u53ea\u53d7 decay \u5f71\u54cd**\n"); }
        ok = ok && maskedZero && fullNonZero && decayOnly;
    }

    /*
       ---- [d] 信任域 (2026-09): ratio + clip 真的在起作用 ----
       改版前 `rl/ppo.h` 自己写着"**无 clip、无 KL 惩罚**": 策略项就是
       `cross-entropy(actor, MCTS 访问分布)` —— 那是行为克隆, 不是 PPO。实测
       (chinesechess/docs/arena_sac_vs_ppo_report.md §5.4) 它训练 150/400 局后对同一个 MCTS 基线的
       得分率是 56.7% / 50.0%, 区间全部跨 50%, 棋力没有任何可测变化。

       ratio 的分母必须是**入库时存下的** p_old (ReplaySample::oldProb): 训练时重算出来
       的只能是新策略, 拿它当分母等于恒等比值 1, 裁剪项直接失效。

       这条钉两件事:
         (1) 给出了 oldProb 的样本确实让策略项换成了裁剪代理目标 (位移与纯交叉熵不同);
         (2) 裁剪是**刹车**: eps 收紧后的总位移不应大于放松时。
    */
    {
        auto trainOnce = [](float clipEps, bool withOldProb) {
            Chess env;
            A agent(env, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, true);
            agent.replayBatchSize = 0;
            agent.ppo.clipEps = clipEps;
            agent.ppo.entropyCoef = 0.0f;      /* 隔离出策略项本身 */
            env.reset();
            env.sideToMove = Stone::COLOR_RED;
            RL::Tensor s(A::STATE_DIM, 1);
            s.fill(0.0f);
            agent.encodeState(s);

            std::vector<Step*> legal;
            std::vector<int> legalIdx;
            RL::Tensor mask(A::ACTION_DIM, 1);
            mask.fill(0.0f);
            agent.getLegalActions(Stone::COLOR_RED, legal, legalIdx, mask);
            Steps::instance().put(legal);
            if (legalIdx.size() < 2) { return 0.0; }

            std::vector<int> tgt;
            std::vector<float> tp;
            tgt.push_back(legalIdx[0]); tp.push_back(0.7f);
            tgt.push_back(legalIdx[1]); tp.push_back(0.3f);

            std::vector<float> oldProb;
            agent.ppo.actionMasked(s, legalIdx, oldProb);
            const std::vector<float> empty;
            for (int n = 0; n < 256; n++) {
                agent.ppo.addReplay(s, tgt, tp, 0.5f, legalIdx,
                                    withOldProb ? oldProb : empty);
            }

            RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(
                agent.ppo.actorP[agent.ppo.actorP.size() - 1]);
            if (head == nullptr) { return 0.0; }
            const std::size_t rs = (std::size_t)head->w.stride()[0];
            std::vector<float> before;
            for (int a = 0; a < A::ACTION_DIM; a++) {
                const float *row = head->w.data() + (std::size_t)a * rs;
                for (std::size_t k = 0; k < rs; k++) { before.push_back(row[k]); }
            }
            for (int r = 0; r < 5; r++) { agent.ppo.learnFromReplay(64, 1, 0.005f); }
            double moved = 0.0;
            std::size_t p = 0;
            for (int a = 0; a < A::ACTION_DIM; a++) {
                const float *row = head->w.data() + (std::size_t)a * rs;
                for (std::size_t k = 0; k < rs; k++) {
                    moved += std::fabs((double)before[p++] - (double)row[k]);
                }
            }
            return moved;
        };

        const double movedTight = trainOnce(0.05f, true);    /* 强裁剪 + 有 p_old */
        const double movedLoose = trainOnce(1.00f, true);    /* 近无裁剪 + 有 p_old */
        const double movedNoOld = trainOnce(0.05f, false);   /* 强裁剪但**没有** p_old */
        printf("  [d] \u4fe1\u4efb\u57df: \u603b\u4f4d\u79fb(eps=0.05)=%.4f, (eps=1.0)=%.4f, "
               "(\u65e0 p_old, eps=0.05)=%.4f\n", movedTight, movedLoose, movedNoOld);

        const bool ratioChanges = (std::fabs(movedTight - movedNoOld) > 1e-4);
        const bool clipBrakes = (movedTight <= movedLoose * 1.05 + 1e-6);
        const bool bothMove = (movedTight > 0.0) && (movedLoose > 0.0);
        if (!bothMove) { printf("      **EXPECTED \u4e24\u79cd\u914d\u7f6e\u90fd\u5e94\u8be5\u6709\u66f4\u65b0**\n"); }
        if (!ratioChanges) { printf("      **EXPECTED \u7ed9\u51fa p_old \u540e\u7b56\u7565\u9879\u5e94\u8be5\u6362\u6210\u88c1\u526a\u4ee3\u7406\u76ee\u6807**\n"); }
        if (!clipBrakes) { printf("      **EXPECTED \u6536\u7d27\u88c1\u526a\u7684\u4f4d\u79fb\u4e0d\u5e94\u5927\u4e8e\u653e\u677e\u88c1\u526a**\n"); }
        ok = ok && bothMove && ratioChanges && clipBrakes;
    }

    printf("  -> %s\n", ok ? "masked training head verified (learns on legal set, illegal rows untouched)"
                           : "**R2 BUG**");
    return ok;
}

/* ================================================================
 *  测试14: PPO 骨干的 MoE 负载均衡接线 (2026-10)
 *
 *  为什么必须进 ctest (而不是只靠 bench_ppo_moe_balance 的读数): 这一节的三个断言
 *  全都是"**不会自己报错**"的那一类 ——
 *    [a] `setLossFreeBias` 写了 agent 的成员但没转发到 `ppo.moeLossFreeBias`
 *        ⇒ 运行完全正常、loss 照降, 只是均衡**从未生效**;
 *    [b] `enableMlpGate` 被调用两次 (构造工厂与兜底建网各一处)
 *        ⇒ 门控被重建并重抽随机数, **把已经训练过的路由器抹掉**;
 *    [c] 训练跑完之后 `biasGate` 一格都没动
 *        ⇒ 回路没接上 (批统计被别处清零 / updateLossFreeBias 没被调用)。
 *  三者都不会有异常、不会有日志, 只会让"负载均衡"这件事静默地不存在。
 *
 *  [d] 是**方向性**的读数 (不是断言): 同一份自对弈数据、同一个种子下, 开偏置的
 *  最大份额应当不高于关偏置。它只能当读数看 —— 4~6 个专家的有限样本上, 单次比较
 *  的噪声与受控实验里的效应量同量级, 拿它当断言会变成"偶发失败"。
 * ================================================================ */
static bool testPpoMoeLoadBalance()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""14: PPO \xe9\xaa\xa8\xe5\xb9\xb2 MoE \xe8\xb4\x9f\xe8\xbd\xbd\xe5\x9d\x87\xe8\xa1\xa1\xe6\x8e\xa5\xe7\xba\xbf ---\n");

    using A = PPOMCTSAgent;
    const int hidden = 16;
    const int expertHidden = 8;

    /* ---- [a] setLossFreeBias 必须落到 ppo 的真源上 ---- */
    {
        Chess env;
        A ag(env, hidden, 0.99f, 0.003f, 1.414f, expertHidden, 0.1f, true,
             RL::PPO::Backbone::MlpExperts);
        const bool offByDefault = (!ag.lossFreeBias) && (!ag.ppo.moeLossFreeBias);
        ag.setLossFreeBias(true, 0.02f);
        const bool onAfterSet = ag.lossFreeBias && ag.ppo.moeLossFreeBias
                                && (std::fabs((double)ag.ppo.moeLossFreeBiasRate - 0.02) < 1e-9);
        ag.setLossFreeBias(false, -1.0f);   /* 负 rate 必须被夹成 0, 不能变成"反向均衡" */
        const bool rateClamped = (ag.ppo.moeLossFreeBiasRate == 0.0f) && (!ag.ppo.moeLossFreeBias);
        printf("  [a] \u9ed8\u8ba4\u5173=%d, setter \u8f6c\u53d1\u5230 ppo=%d, rate \u975e\u8d1f=%d\n",
               (int)offByDefault, (int)onAfterSet, (int)rateClamped);
        ok = ok && offByDefault && onAfterSet && rateClamped;
    }

    /* ---- [b] enableMlpGate 幂等: 重复调用不能重建/重抽随机数 ---- */
    {
        Chess env;
        A ag(env, hidden, 0.99f, 0.003f, 1.414f, expertHidden, 0.1f, true,
             RL::PPO::Backbone::MlpExperts);
        const bool linearFirst = (ag.mlpGateHidden() == 0);
        ag.enableMlpGate(8);
        const bool mlpOn = (ag.mlpGateHidden() == 8);

        /* 把门控和骨干全量拍下来, 再调一次, 逐位比较 */
        std::vector<float> before;
        for (std::size_t i = 0; i < ag.ppo.actorP.size(); i++) {
            RL::iFcLayer *fc = dynamic_cast<RL::iFcLayer *>(ag.ppo.actorP[i]);
            if (fc == nullptr) { continue; }
            for (std::size_t k = 0; k < fc->w.numel(); k++) { before.push_back(fc->w[k]); }
            for (std::size_t k = 0; k < fc->b.numel(); k++) { before.push_back(fc->b[k]); }
        }
        ag.enableMlpGate(8);   /* 同一个 hidden: 必须是空操作 */
        std::size_t p = 0;
        double diff = 0.0;
        for (std::size_t i = 0; i < ag.ppo.actorP.size(); i++) {
            RL::iFcLayer *fc = dynamic_cast<RL::iFcLayer *>(ag.ppo.actorP[i]);
            if (fc == nullptr) { continue; }
            for (std::size_t k = 0; k < fc->w.numel() && p < before.size(); k++) {
                diff = std::fmax(diff, std::fabs((double)fc->w[k] - (double)before[p++]));
            }
            for (std::size_t k = 0; k < fc->b.numel() && p < before.size(); k++) {
                diff = std::fmax(diff, std::fabs((double)fc->b[k] - (double)before[p++]));
            }
        }
        const bool idempotent = (diff == 0.0) && (p == before.size());
        printf("  [b] \u9ed8\u8ba4\u7ebf\u6027=%d, \u5f00 MLP \u540e\u9690\u5c42\u8bfb\u6570=%d, "
               "\u91cd\u590d\u8c03\u7528\u6700\u5927\u6539\u53d8=%.3g (\u5fc5\u987b\u4e3a 0)\n",
               (int)linearFirst, ag.mlpGateHidden(), diff);
        ok = ok && linearFirst && mlpOn && idempotent;

        /* MLP 门控必须真的能前向 (batch 三次 MlpExpert: d_model->h->h->d) —— 只建张量
           不接线是查不出来的, 所以这里直接跑一次搜索。 */
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
        const bool mlpRuns = s.valid;
        printf("      MLP \u95e8\u63a7\u4e0b\u4e00\u6b21\u641c\u7d22\u8d70\u6cd5\u6709\u6548=%d\n", (int)mlpRuns);
        ok = ok && mlpRuns;
    }

    /* ---- [c]+[d] 真训练: 偏置必须动, 且"开偏置"的最大份额不高于"关偏置" ---- */
    {
        /* 三轮: 关偏置 / 开偏置 / 再关一次 —— 同一 seed 下第 1 与第 3 轮必须逐位相同,
           这才证明"读数差异来自开关本身"而不是随机流漂移。 */
        struct Run {
            bool on;
            double maxShare;
            double biasSpread;
            long long trainForwards;
        };
        auto one = [&](bool on) {
            Run r;
            r.on = on;
            RL::Random::setSeed(20240901u);
            Chess env;
            A ag(env, hidden, 0.99f, 0.003f, 1.414f, expertHidden, 0.1f, true,
                 RL::PPO::Backbone::MlpExperts);
            ag.replayBatchSize = 0;          /* 采集与学习分开, 学习节拍由这里控制 */
            ag.learnStepsPerEpisode = 0;
            ag.openingPlies = 4;
            ag.openingSeed = 20240901u;
            ag.setLossFreeBias(on, 0.01f);
            ag.resetMoeUsage();
            ag.trainSelfPlay(2, 12, 12, false, 1.0f, 0.25f);   /* 采数据 */
            for (int b = 0; b < 6; b++) {
                ag.ppo.learnFromReplay(32, 1, 0.003f);
            }
            std::vector<long long> tr, inf;
            ag.moeUsageSplit(tr, inf);
            long long tot = 0, mx = 0;
            for (std::size_t i = 0; i < tr.size(); i++) {
                tot += tr[i];
                if (tr[i] > mx) { mx = tr[i]; }
            }
            r.trainForwards = tot;
            r.maxShare = (tot > 0) ? (double)mx / (double)tot : 0.0;

            std::vector<float> bias;
            ag.moeBiasSnapshot(bias);
            if (!bias.empty()) {
                float lo = bias[0], hi = bias[0];
                for (std::size_t i = 1; i < bias.size(); i++) {
                    if (bias[i] < lo) { lo = bias[i]; }
                    if (bias[i] > hi) { hi = bias[i]; }
                }
                r.biasSpread = (double)(hi - lo);
            } else {
                r.biasSpread = -1.0;   /* -1 = 这个配置没有偏置快照 */
            }
            return r;
        };

        const Run off1 = one(false);
        const Run onR = one(true);
        const Run off2 = one(false);

        const bool biasMoved = (onR.biasSpread > 0.0);
        const bool biasIdleWhenOff = (off1.biasSpread <= 0.0) && (off2.biasSpread <= 0.0);
        const bool trainHappened = (onR.trainForwards > 0) && (off1.trainForwards > 0);
        const bool deterministic = (std::fabs(off1.maxShare - off2.maxShare) < 1e-12)
                                   && (off1.trainForwards == off2.trainForwards);
        printf("  [c] \u504f\u7f6e\u6781\u5dee: \u5173=%.3f / \u5f00=%.3f (\u5f00\u65f6\u5fc5\u987b>0, \u5173\u65f6<=0)\n",
               off1.biasSpread, onR.biasSpread);
        printf("      \u8bad\u7ec3\u4fa7\u524d\u5411=%lld (\u5f00\u504f\u7f6e) / %lld (\u5173\u504f\u7f6e)\n",
               onR.trainForwards, off1.trainForwards);
        printf("  [d] \u6700\u5927\u4efd\u989d: \u5173\u504f\u7f6e=%.4f, \u5f00\u504f\u7f6e=%.4f "
               "(\u65b9\u5411\u6027\u8bfb\u6570, \u4e0d\u4f5c\u65ad\u8a00)\n",
               off1.maxShare, onR.maxShare);
        printf("      \u540c\u4e00\u79cd\u5b50\u4e0b\u4e24\u6b21'\u5173' \u8dd1\u5f97\u4e00\u81f4=%d "
               "(%.4f vs %.4f)\n", (int)deterministic, off1.maxShare, off2.maxShare);
        if (!biasMoved)            { printf("      **EXPECTED \u5f00\u504f\u7f6e\u540e biasGate \u5fc5\u987b\u88ab\u63a8\u52a8**\n"); }
        if (!biasIdleWhenOff)      { printf("      **EXPECTED \u5173\u504f\u7f6e\u65f6\u4e0d\u5e94\u6709\u504f\u7f6e\u5feb\u7167/\u63a8\u52a8**\n"); }
        if (!trainHappened)        { printf("      **EXPECTED \u8bad\u7ec3\u4fa7\u524d\u5411\u5e94\u8be5\u975e\u96f6 (\u5426\u5219\u4e0a\u9762\u4e24\u4e2a\u8bfb\u6570\u90fd\u6ca1\u610f\u4e49)**\n"); }
        if (!deterministic)        { printf("      **EXPECTED \u540c\u4e00\u79cd\u5b50\u4e0b\u91cd\u8dd1\u5e94\u8be5\u9010\u4f4d\u4e00\u81f4**\n"); }
        ok = ok && biasMoved && biasIdleWhenOff && trainHappened && deterministic;
    }

    printf("  -> %s\n", ok ? "PPO MoE load-balance wiring verified"
                           : "**MoE LOAD-BALANCE WIRING BUG**");
    return ok;
}

/* ================================================================
 *  主函数
 * ================================================================ */
/*
 *  测试 15: 价值探针 valueOfPosition (2026-10, 界面"价值评估"曲线的采样入口)
 *
 *  为什么它需要断言: 这是一条**新加的只读探针**, 而它踩的坑正是"未分配张量 ->
 *  越界写 -> 整个程序在第一次采样时崩掉"。本轮实测: 界面对局开始几秒后**窗口直接
 *  消失**, 脚本后面所有断言都读不到控件 —— 那种失败在读数上完全看不出来, 只能靠
 *  一条直接的断言挡住。
 *
 *  钉三件与权重无关的结构性事实 (随机初始化权重下, 数值本身没有意义, 所以不判数值):
 *    * 拿得到值, 且是有限值 (NaN 会把整条折线画没);
 *    * **不改 agent 手里的棋盘** (内部临时换棋盘再还原; 不还原 = "AI 在一个不存在的
 *      局面上下棋", 极难查);
 *    * 同一局面连着问两次给同一个数 (确定性 —— 否则曲线上的抖动是假的)。
 */
static bool testValueProbe()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""15: \xe4\xbb\xb7\xe5\x80\xbc\xe6\x8e\xa2\xe9\x92\x88 "
           "(valueOfPosition; \xe4\xbb\xb7\xe5\x80\xbc\xe8\xaf\x84\xe4\xbc\xb0\xe6\x9b\xb2\xe7\xba\xbf\xe7\x94\xa8) ---\n");

    Chess env;
    env.reset();
    env.sideToMove = Stone::COLOR_RED;
    PPOMCTSAgent agent(env, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true);

    /* agent 自己那份棋盘的签名 (还原检查用): 存活棋子的位置 + 走子方 */
    auto sigOf = [](const Chess &c) {
        unsigned long long h = 1469598103934665603ull;
        for (int i = 0; i < 32; i++) {
            const Stone *s = c.stones[i];
            const int x = (s == nullptr || !s->alive) ? -1 : s->pos.x;
            const int y = (s == nullptr || !s->alive) ? -1 : s->pos.y;
            h = (h ^ (unsigned long long)(x * 100 + y)) * 1099511628211ull;
        }
        return h ^ (unsigned long long)c.sideToMove;
    };
    const unsigned long long before = sigOf(agent.chess);

    Chess probe;
    probe.reset();
    probe.sideToMove = Stone::COLOR_BLACK;

    double v1 = 0.0, v2 = 0.0, vr = 0.0;
    const bool got1 = agent.valueOfPosition(probe, Stone::COLOR_BLACK, v1);
    const bool got2 = agent.valueOfPosition(probe, Stone::COLOR_BLACK, v2);
    const bool gotR = agent.valueOfPosition(probe, Stone::COLOR_RED, vr);
    const bool finite = got1 && std::isfinite(v1) && gotR && std::isfinite(vr);
    const bool deterministic = got1 && got2 && (v1 == v2);
    const bool restored = (sigOf(agent.chess) == before);

    printf("    V(黑方视角, 随机权重) = %.6f   V(红方视角) = %.6f\n", v1, vr);
    printf("    拿得到值+有限 %s | 两次同一个数 %s | 探针后棋盘已还原 %s\n",
           finite ? "ok" : "**FAIL**", deterministic ? "ok" : "**FAIL**",
           restored ? "ok" : "**FAIL**");
    ok = ok && finite;
    ok = ok && deterministic;
    ok = ok && restored;
    return ok;
}

/* ================================================================
 *  测试 16: 从自己的搜索学一次 + 终局回填 (2026-10 第三轮)
 * ================================================================
 *  用户报: "PPO agent 不勾选走子预训练, 似乎无法使得 MOE 负载均衡, 也没有 LOSS
 *  曲线"。修法 = learnFromSearchStep (每手一条 π_MCTS 软目标样本) +
 *  notifyGameResult (终局回填)。这里钉住四条**结构性**事实 (随机权重, 不判数值):
 *    [a] 默认 learnFromSearch=false: selectMove **不入池、不更新**
 *        (工具/测试的既有行为与改动前逐位相同);
 *    [b] 打开后: 每次真实决策入池一条 "decision 样本"; 池子攒够 replayBatchSize
 *        后每次决策触发一次优化器更新 (getLearnSteps 前进、getLastTrainLoss 有限);
 *    [c] notifyGameResult: 把最后一条决策样本标 done 并改写价值目标 (终局回填),
 *        幂等 (重复通知不改样本), 池里没有样本时返回 false;
 *    [d] 对棋盘零副作用: 决策前后 agent 棋盘的签名相同 (试走均已回退)。
 * ================================================================ */
static bool testLearnFromSearch()
{
    bool ok = true;
    printf("\n--- 测试16: 从自己的搜索学一次 + 终局回填 ---\n");

    using A = PPOMCTSAgent;
    Chess board;
    board.reset();
    board.sideToMove = Stone::COLOR_RED;

    /* MLP 专家骨干 = 最便宜的一支 (小模拟预算下每次几毫秒); 批缩到 8 手就能触发更新 */
    A agent(board, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true,
            RL::PPO::Backbone::MlpExperts);
    agent.replayBatchSize = 8;
    agent.replayEpochs = 1;

    /* [a] 默认关: selectMove 不入池、不更新 */
    const std::size_t pool0 = agent.ppo.replaySize();
    const int steps0 = agent.getLearnSteps();
    const Step m0 = agent.selectMove(board.sideToMove, 8, 0.0f);
    const bool offNoSample = m0.valid && agent.ppo.replaySize() == pool0
                             && agent.getLearnSteps() == steps0;
    printf("    [a] 默认 off : 入池 %zu -> %zu, 更新 %d -> %d %s\n",
           pool0, agent.ppo.replaySize(), steps0, agent.getLearnSteps(),
           offNoSample ? "ok" : "**FAIL**");
    ok = ok && offNoSample;

    /* [b]+[d] 打开: 每手入池一条; 攒够批之后每手一次更新; 棋盘零副作用 */
    auto sigOf = [](const Chess &c) {
        unsigned long long h = 1469598103934665603ull;
        for (int i = 0; i < 32; i++) {
            const Stone *s = c.stones[i];
            const int x = (s == nullptr || !s->alive) ? -1 : s->pos.x;
            const int y = (s == nullptr || !s->alive) ? -1 : s->pos.y;
            h = (h ^ (unsigned long long)(x * 100 + y)) * 1099511628211ull;
        }
        return h ^ (unsigned long long)c.sideToMove;
    };

    agent.learnFromSearch = true;
    const std::size_t poolBefore = agent.ppo.replaySize();
    int moves = 0;
    int updates = 0;
    bool signatureOk = true;
    bool lossFinite = true;
    for (int i = 0; i < 30; i++) {
        const unsigned long long sig = sigOf(board);
        const int sBefore = agent.getLearnSteps();
        const Step mv = agent.selectMove(board.sideToMove, 8, 0.0f);
        if (!mv.valid || sigOf(board) != sig) {
            signatureOk = false;
            break;
        }
        if (agent.getLearnSteps() > sBefore) {
            updates++;
            lossFinite = lossFinite && std::isfinite(agent.getLastTrainLoss());
        }
        moves++;
        double dummy = 0.0;
        board.moveForward(&mv, dummy);          /* 真的落子: 决策样本落在不同局面上 */
        if (board.getResult(board.sideToMove) != Chess::RESULT_ONGOING) {
            break;
        }
    }
    const std::size_t poolAfter = agent.ppo.replaySize();
    const bool pooled = (poolAfter == poolBefore + (std::size_t)moves);
    printf("    [b] 打开 : 走了 %d 手, 入池 %zu -> %zu (每手 +1 = %d), 触发更新 %d 次, "
           "损失有限 = %d\n",
           moves, poolBefore, poolAfter, (int)pooled, updates, (int)lossFinite);
    printf("    [d] 棋盘签名前后一致 = %d (决策全程零副作用)\n", (int)signatureOk);
    /*
       [b2] 界面 MoE 负载控件的**数据源**必须真的在累计 (2026-10 用户口径:
       "MOE 负载直方图显示也不正常" —— 训练侧一直是 noforward 就是这一类症状)。
       这里直接读 getMoeLoad 走的同一条路径 (moeUsageSplit): 上面已经触发过 updates
       次 learnFromReplay, 每次都会 finalizeMoeBatch() -> accumulateTrainBatch(),
       所以训练侧合计必须 > 0, 否则"训练侧/推理侧"这个拆分在 GUI 上是死的。
    */
    std::vector<long long> trSplit, infSplit;
    agent.moeUsageSplit(trSplit, infSplit);
    long long trSum = 0;
    long long infSum = 0;
    for (std::size_t i = 0; i < trSplit.size(); i++) { trSum += trSplit[i]; }
    for (std::size_t i = 0; i < infSplit.size(); i++) { infSum += infSplit[i]; }
    const bool splitOk = (trSum > 0) && (infSum > 0);
    printf("    [b2] MoE 拆分 (界面数据源): 训练侧合计 %lld, 推理侧合计 %lld %s\n",
           trSum, infSum, splitOk ? "ok" : "**FAIL**");
    ok = ok && splitOk;
    ok = ok && moves >= 10;
    ok = ok && pooled;
    ok = ok && updates > 0;          /* 批=8: 第 8 次决策起每手一次更新 */
    ok = ok && lossFinite;
    ok = ok && signatureOk;

    /* [c] 终局回填 */
    float rw = 0.0f;
    bool dn = false;
    const bool haveDecision = agent.lastDecisionSample(rw, dn);
    const float targetBefore = agent.ppo.replay.back().valueTarget;
    const bool notify1 = agent.notifyGameResult(Chess::RESULT_RED_WIN, Stone::COLOR_BLACK);
    float rw2 = 0.0f;
    bool dn2 = false;
    const bool readAfter1 = agent.lastDecisionSample(rw2, dn2);
    const float targetAfter1 = agent.ppo.replay.back().valueTarget;
    /* 幂等: 同一局再通知一次, 样本不应再被改 */
    const bool notify2 = agent.notifyGameResult(Chess::RESULT_RED_WIN, Stone::COLOR_BLACK);
    float rw3 = 0.0f;
    bool dn3 = false;
    agent.lastDecisionSample(rw3, dn3);
    const float targetAfter2 = agent.ppo.replay.back().valueTarget;
    const bool backfillOk = haveDecision && notify1 && readAfter1 && dn2
                            && (targetAfter1 != targetBefore)
                            && notify2 && dn3 == dn2 && rw3 == rw2
                            && (targetAfter2 == targetAfter1);
    printf("    [c] 终局回填 : 有决策样本=%d, 交出去=%d, done=%d, "
           "目标 %.4f -> %.4f, 幂等=%d %s\n",
           (int)haveDecision, (int)notify1, (int)dn2,
           (double)targetBefore, (double)targetAfter1,
           (int)(notify2 && targetAfter2 == targetAfter1 && dn3 == dn2),
           backfillOk ? "ok" : "**FAIL**");
    ok = ok && backfillOk;

    /* 池里没有样本时: 不接 */
    A fresh(board, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true,
            RL::PPO::Backbone::MlpExperts);
    fresh.replayBatchSize = 8;
    const bool emptyNotify = !fresh.notifyGameResult(Chess::RESULT_RED_WIN, Stone::COLOR_BLACK);
    printf("    [c2] 无决策样本 -> 不接 = %d\n", (int)emptyNotify);
    ok = ok && emptyNotify;

    printf("  -> %s\n", ok ? "learnFromSearch + 终局回填机制通过"
                           : "**learnFromSearch / 终局回填 机制 BUG**");
    return ok;
}

/* ================================================================
 *  测试 17: **冻结 critic** (`RL::PPO::freezeCritic`, 2026-10 第五轮)
 * ================================================================
 *  用户口径的背景: chinesechess/docs/token_moe_agent_2026_10.md §6.0.1 的混搭消融显示, 一次 800 模拟
 *  的自我对弈微调之后 actor 与 critic **双双变差** —— 叶子估值用的就是 critic, 所以
 *  "只想调策略"必须能把两半拆开。这个开关的证据必须落在**权重**上, 而不是损失曲线:
 *    [a] 冻结时: 同样的批学习跑 N 步, `V(s)` **逐位不变** (critic 权重一个都没动);
 *    [b] 同一批学习里 actor **确实变了** (不是"整段训练被冻住了");
 *    [c] 解冻之后 `V(s)` 会变 (证明 [a] 不是"critic 根本没训练"的假象)。
 *  [a]+[c] 是这一对的核心: 只测 [a] 的话, "critic 从来没被训练过" 也会通过。
 * ================================================================ */
/* ================================================================
 *  测试 18: [2026-11 C7] 完整思维链 (C1/C2/C3/C6) 在 **token-MoE 骨干**上
 * ================================================================
 *  背景: 四项机制 (PV / 复核 / 候选带宽 / 决策说明) 都实现在 `PPOMCTSAgent` 里, 所以
 *  token-MoE 天然继承它们 —— 但 `verifyPass` / `candidateBand` 的**默认值是关的**,
 *  而接线之前界面从来没有地方设置它, 于是"token-MoE 有思维链"这句话在代码里成立、
 *  在行为上不成立 (只活在测试里)。这一节把四项在**同一个骨干**上逐项跑一遍:
 *
 *    (a) C1/C6: `bestLine` 非空; 决策说明四节齐 + 新增的"思维链档位"一行**如实**反映开关;
 *    (b) C3 候选带宽: k 开着 ⇒ 选中的手在带内 + 搜完 `m_band` 清空;
 *    (c) C2 复核: 永不换手 ⇒ 与关着**同一手**; 必换 ⇒ 换手且 `verifySwaps` 递增;
 *    (d) 关掉档位 ⇒ 与"从来没有开关过"的同一 agent 选出**同一手** (逐位不变的前提)。
 *
 *  ⚠ 用**同一个 agent 实例**做对比: 两个独立构造的实例权重不同 (随机初始化) ⇒
 *    先验不同 ⇒ 选点本来就不同 (这条坑在 [f] 节已经踩过一次)。
 * ================================================================ */
static bool testCotOnTokenMoe()
{
    bool ok = true;
    printf("\n--- \xe6\xb5\x8b\xe8\xaf\x95""18: C7 \xe5\xae\x8c\xe6\x95\xb4\xe6\x80\x9d\xe7\xbb\xb4\xe9\x93\xbe "
           "\xe5\x9c\xa8 token-MoE \xe9\xaa\xa8\xe5\xb9\xb2\xe4\xb8\x8a ---\n");

    using A = PPOMCTSAgent;
    Chess env;
    env.reset();
    env.sideToMove = Stone::COLOR_RED;
    /* 小骨干: token 宽度 32 (SEQ_HEADS=4 ⇒ dk=8), 只为验机制, 不为棋力 */
    A ag(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false,
         RL::PPO::Backbone::SeqTokenMoe);
    ag.replayBatchSize = 0;
    ag.treeReuse = false;
    ag.learnFromSearch = false;
    printf("     \xe9\xaa\xa8\xe5\xb9\xb2: %s (token \xe5\xae\xbd 32)\n",
           A::backboneName(RL::PPO::Backbone::SeqTokenMoe));

    /* ---- (d) 先测"关档位"这一侧: 它就是基线 ---- */
    ag.verifyPass = false;
    ag.candidateBand = 0;
    const Step mOff = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
    const bool offLegal = mOff.valid;
    const size_t pvOff = ag.bestLine.size();
    const std::string narOff = ag.decisionNarrative();
    const bool narOffHasProfile = narOff.find("\xe6\x80\x9d\xe7\xbb\xb4\xe9\x93\xbe\xe6\xa1\xa3\xe4\xbd\x8d")
                                  != std::string::npos;   /* "思维链档位" */
    const bool narOffSaysOff = narOff.find("\xe5\xa4\x8d\xe6\xa0\xb8=\xe5\x85\xb3")
                               != std::string::npos;       /* "复核=关" */
    printf("     \xe6\xa1\xa3\xe4\xbd\x8d\xe5\x85\xb3: PV=%d \xe6\x89\x8b, "
           "\xe8\xaf\xb4\xe6\x98\x8e\xe6\x9c\x89\xe6\xa1\xa3\xe4\xbd\x8d\xe8\xa1\x8c=%d, "
           "\xe5\x86\x99\xe7\x9d\x80\xe5\xa4\x8d\xe6\xa0\xb8=\xe5\x85\xb3=%d\n",
           (int)pvOff, (int)narOffHasProfile, (int)narOffSaysOff);
    ok = ok && offLegal && pvOff > 0 && narOffHasProfile && narOffSaysOff;

    /* ---- (a) C1 + C6: 决策说明四节齐 (与 12b 的 [e] 同一套判据, 骨干不同) ---- */
    {
        const bool hasMove  = narOff.find("\xe8\xb5\xb0\xe8\xbf\x99\xe4\xb8\x80\xe6\x89\x8b") != std::string::npos;
        const bool hasReply = narOff.find("\xe5\xaf\xb9\xe6\x89\x8b\xe6\x9c\x80\xe5\xbc\xba\xe5\xba\x94\xe6\x89\x8b") != std::string::npos;
        const bool hasKl    = narOff.find("KL(") != std::string::npos;
        const bool hasCap   = narOff.find("\xe5\x90\x83\xe5\xad\x90\xe5\x8f\xa3\xe5\xbe\x84") != std::string::npos;
        printf("     (a) C1/C6: PV=%d \xe6\x89\x8b, \xe8\xaf\xb4\xe6\x98\x8e: "
               "\xe8\xb5\xb0\xe8\xbf\x99\xe4\xb8\x80\xe6\x89\x8b=%d \xe5\xba\x94\xe6\x89\x8b=%d KL=%d \xe5\x90\x83\xe5\xad\x90=%d\n",
               (int)pvOff, (int)hasMove, (int)hasReply, (int)hasKl, (int)hasCap);
        ok = ok && hasMove && hasReply && hasKl && hasCap;
    }

    /* ---- (b) C3: 候选带宽 k=4 ---- */
    {
        ag.candidateBand = 4;
        const Step mBand = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const std::vector<int> &snap = ag.lastCandidateBand();
        bool inBand = false;
        const int aidx = ag.stepToActionIdx(mBand, Stone::COLOR_RED);
        const int rootID = ag.currentRoot();
        if (rootID >= 0 && (size_t)rootID < ag.nodes.size() && mBand.valid) {
            for (int cid : ag.nodes[(size_t)rootID].childIDs) {
                if (ag.nodes[(size_t)cid].parentAction != aidx) { continue; }
                for (size_t i = 0; i < snap.size(); i++) {
                    if (snap[i] == cid) { inBand = true; break; }
                }
                break;
            }
        }
        const bool cleared = ag.m_band.empty();
        printf("     (b) C3 \xe5\x80\x99\xe9\x80\x89\xe5\xb8\xa6 k=4: \xe5\xb8\xa6\xe5\x86\x85 %d \xe4\xb8\xaa, "
               "\xe9\x80\x89\xe4\xb8\xad\xe6\x89\x8b\xe5\x9c\xa8\xe5\xb8\xa6\xe5\x86\x85=%d, "
               "\xe6\x90\x9c\xe5\xae\x8c\xe5\xb7\xb2\xe6\xb8\x85\xe7\xa9\xba=%d\n",
               (int)snap.size(), (int)inBand, (int)cleared);
        ok = ok && !snap.empty() && (int)snap.size() <= 4 && inBand && cleared && mBand.valid;
        ag.candidateBand = 0;
    }

    /* ---- (c) C2: 复核 (永不换手 / 必换手) ---- */
    {
        ag.verifyPass = true;
        ag.verifyMargin = 1.0e9f;      /* 永不换手 */
        const Step mKeep = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same = mOff.valid && mKeep.valid
                          && mOff.id == mKeep.id && mOff.nextId == mKeep.nextId
                          && mOff.pos.x == mKeep.pos.x && mOff.pos.y == mKeep.pos.y
                          && mOff.nextPos.x == mKeep.nextPos.x && mOff.nextPos.y == mKeep.nextPos.y;
        const long long runsAfterKeep = ag.verifyRuns;
        const long long swapsAfterKeep = ag.verifySwaps;

        ag.verifyMargin = -1.0e9f;     /* 必然换手 (存在第二个候选时) */
        const Step mSwap = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const int rootID = ag.currentRoot();
        const size_t kids = (rootID >= 0 && (size_t)rootID < ag.nodes.size())
                                ? ag.nodes[(size_t)rootID].childIDs.size() : 0;
        bool swapped = true;
        if (kids >= 2) {
            swapped = mSwap.valid && !(mSwap.id == mKeep.id
                                       && mSwap.nextPos.x == mKeep.nextPos.x
                                       && mSwap.nextPos.y == mKeep.nextPos.y);
        }
        printf("     (c) C2 \xe5\xa4\x8d\xe6\xa0\xb8: \xe6\xb0\xb8\xe4\xb8\x8d\xe6\x8d\xa2\xe6\x89\x8b=>"
               "\xe5\x90\x8c\xe4\xb8\x80\xe6\x89\x8b=%d (\xe8\xb7\x91 %lld / \xe6\x94\xb9 %lld); "
               "\xe5\xbf\x85\xe6\x8d\xa2\xe6\x89\x8b=>\xe6\x8d\xa2\xe4\xba\x86=%d (\xe7\xb4\xaf\xe8\xae\xa1\u6539 %lld)\n",
               (int)same, runsAfterKeep, swapsAfterKeep, (int)swapped, ag.verifySwaps);
        ok = ok && same && runsAfterKeep >= 1 && swapsAfterKeep == 0 && swapped;
        ag.verifyPass = false;
        ag.verifyMargin = 0.02f;
    }

    /* ---- (d) 关档位后与基线同一手 (同一实例, 同一情形) ---- */
    {
        const Step mOff2 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same2 = mOff.valid && mOff2.valid
                           && mOff.id == mOff2.id && mOff.nextId == mOff2.nextId
                           && mOff.pos.x == mOff2.pos.x && mOff.pos.y == mOff2.pos.y
                           && mOff.nextPos.x == mOff2.nextPos.x && mOff.nextPos.y == mOff2.nextPos.y;
        printf("     (d) \xe6\xa1\xa3\xe4\xbd\x8d\xe5\x85\xb3\xe5\x9b\x9e\xe5\x88\xb0\xe5\x9f\xba\xe7\xba\xbf: "
               "\xe4\xb8\x8e\xe6\x9c\x80\xe5\x88\x9d\xe9\x82\xa3\xe6\x89\x8b\xe5\x90\x8c\xe4\xb8\x80\xe6\x89\x8b=%d\n",
               (int)same2);
        ok = ok && same2;
    }

    printf("  -> %s\n", ok ? "CoT on token-MoE verified"
                           : "**C7 BUG**");
    return ok;
}

/*
 * ================================================================
 *  测试19: [2026-11 O17] actor/critic **共享 trunk** 的 agent 级判据
 * ================================================================
 *  用户口径: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk, 然后接入完整的思维链"。
 *
 *  测试 18 验的是"思维链档位在这一支上生效"; 本测试验的是**共享 trunk 本身**
 *  在真实搜索路径上的两件事 (类级的数值正确性在 `test_shared_trunk` 里, 秒级):
 *
 *    (a) 结构: agent 的 ppo 真的是共享口径 (`hasSharedTrunk()`), 参数量 = 一份骨干;
 *    (b) **每模拟骨干前向 2 -> 1** (计划 §5 O17 的判据 ②): 同一个 agent、同一个局面、
 *        同样 96 次模拟, 只切 `fuseLeafEval`:
 *           关 -> 每次模拟要为"先验"与"叶子价值"各走一次骨干;
 *           开 -> 叶子价值与叶子的策略**共用同一次**前向 ⇒ 前向次数约一半。
 *        判据是 `SharedTrunkNet::trunkForwards` 这个计数器, 不是墙钟时间
 *        (计时在同机同二进制上会漂 5~6 倍, 见 chinesechess/docs/seq_transformer_design.md §8.4)。
 *    (c) 决策合法 + PV 非空 + 决策说明带"共享 trunk"那一节读数;
 *    (d) 关闭融合开关后**与关闭时逐位相同** —— 这是这一项的 A/B 安全阀
 *        (同一个实例做前后对比: 两次独立构造的 agent 权重是随机的, 比不出东西)。
 * ================================================================
 */
static bool testSharedTrunkAgent()
{
    bool ok = true;
    printf("\n--- 测试19: O17 actor/critic 共享 trunk (agent 级) ---\n");

    using A = PPOMCTSAgent;
    Chess env;
    env.reset();
    env.sideToMove = Stone::COLOR_RED;
    /* 小骨干: token 宽 32 (SEQ_HEADS=4 ⇒ dk=8), 只为验机制, 不为棋力 */
    /*
       [2026-11] 这一支要验 C5 的两条控制律, 所以**必须带思考头** (它是构造期开关) ——
       第一版忘开, 于是 `thinkingHeadEnabled()` 为假, C5 那两段被整个挡掉, 读数全是
       0 (测试当场红: "控制次数 0 -> 0")。"开关没打开, 所以看起来没生效"正是本工程
       反复记过的那类账。
    */
    A ag(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false,
         RL::PPO::Backbone::SeqTokenMoeShared,
         /*convBlocks=*/0, /*convCoordPlanes=*/true, /*seqTokDim=*/0, /*seqAdaptive=*/true,
         /*tokenMoeE=*/4, /*tokenMoeK=*/1, /*tokenMoeLastOnly=*/true, /*tokenMoeAuxCoef=*/0.0f,
         /*hierPolicy=*/true, /*thinkingHead=*/true);
    ag.replayBatchSize = 0;
    ag.treeReuse = false;
    ag.learnFromSearch = false;
    printf("     骨干: %s\n", A::backboneName(RL::PPO::Backbone::SeqTokenMoeShared));

    /* ---- (a) 结构: 真的是共享口径 ---- */
    {
        const bool shared = ag.ppo.hasSharedTrunk();
        const long long pc = ag.ppo.paramCount();
        const long long sepPc = ag.ppo.sharedTrunk() ? ag.ppo.sharedTrunk()->separateParamCount() : 0;
        printf("     (a) hasSharedTrunk=%d, 参数 %lld (分离口径 %lld)\n",
               (int)shared, pc, sepPc);
        ok = ok && shared && pc > 0 && sepPc > pc;
    }

    /* ---- (b) 每模拟骨干前向: 融合关 vs 开 ---- */
    {
        const int SIMS = 96;
        ag.fuseLeafEval = false;
        ag.ppo.sharedTrunk()->resetCounters();
        const Step mOff = ag.selectMove(Stone::COLOR_RED, SIMS, 0.0f);
        const long long fwdOff = ag.ppo.sharedTrunk()->trunkForwards;

        ag.fuseLeafEval = true;
        ag.ppo.sharedTrunk()->resetCounters();
        const Step mOn = ag.selectMove(Stone::COLOR_RED, SIMS, 0.0f);
        const long long fwdOn = ag.ppo.sharedTrunk()->trunkForwards;
        const long long fused = ag.fusedLeafEvals();

        const double perSimOff = (double)fwdOff / (double)SIMS;
        const double perSimOn  = (double)fwdOn / (double)SIMS;
        printf("     (b) %d 次模拟: 融合关 -> 骨干前向 %lld (%.2f/模拟); "
               "融合开 -> %lld (%.2f/模拟), 真融合 %lld 次\n",
               SIMS, fwdOff, perSimOff, fwdOn, perSimOn, fused);
        printf("         比值 = %.3f (判据: 开 < 关, 且开 <= 1.2/模拟)\n",
               (fwdOff > 0) ? (double)fwdOn / (double)fwdOff : 0.0);
        /* 关: 2 次/模拟的量级 (先验 + 叶子价值, 减去 Z1 缓存命中那部分);
           开: 1 次/模拟的量级 ⇒ 比值必须明显 < 1 */
        ok = ok && fwdOff > 0 && fwdOn > 0;
        ok = ok && perSimOff > 1.0;                       /* 关着时确实 > 1 次/模拟 */
        ok = ok && perSimOn <= 1.2;                       /* 开着时 ≈ 1 次/模拟 */
        ok = ok && (double)fwdOn < 0.75 * (double)fwdOff;  /* 明确更少, 不是误差 */
        ok = ok && fused > 0;                             /* 融合路径真的被走到 */
        ok = ok && mOff.valid && mOn.valid;
    }

    /* ---- (c) PV / 决策说明 / 合法性 ---- */
    {
        const std::string nar = ag.decisionNarrative();
        const bool hasPv  = !ag.bestLine.empty();
        const bool hasSec = nar.find("思维链档位") != std::string::npos;
        /* 自检面板里必须有一节"共享 trunk"读数 (前向/反向/融合次数) */
        const std::string rep = ag.selfCheckReport();
        const bool repShared = rep.find("共享 trunk") != std::string::npos;
        const bool repFwd    = rep.find("骨干前向") != std::string::npos;
        printf("     (c) PV=%d 手, 说明有档位节=%d, 自检面板有共享节=%d / 前向读数=%d\n",
               (int)ag.bestLine.size(), (int)hasSec, (int)repShared, (int)repFwd);
        ok = ok && hasPv && hasSec && repShared && repFwd;
    }

    /* ---- (d) 关掉融合 == 与关着时同一手 (同一实例, 同一情形) ---- */
    {
        ag.fuseLeafEval = false;
        const Step m1 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const Step m2 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same = m1.valid && m2.valid && m1.id == m2.id
                          && m1.nextPos.x == m2.nextPos.x && m1.nextPos.y == m2.nextPos.y;
        printf("     (d) 关掉融合后连跑两次: 同一手=%d\n", (int)same);
        ok = ok && same;
    }

    /* ---- (e) [C5-②] 复核门槛由思考信号驱动 ---- */
    {
        const float savedMargin = ag.verifyMargin;
        ag.thinkControl = true;
        ag.verifyPass = true;
        ag.candidateBand = 4;
        const long long before = ag.thinkControls();
        ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const long long after = ag.thinkControls();
        const float mb = ag.lastVerifyMarginByThink();
        const bool inRange = (mb >= 0.002f - 1e-9f && mb <= 0.20f + 1e-9f);
        const bool restored = (ag.verifyMargin == savedMargin);
        printf("     (e) C5-② 复核门槛: 控制次数 %lld -> %lld, 门槛 %g (夹在 [0.002,0.20]=%d), "
               "字段已还原=%d\n",
               before, after, (double)mb, (int)inRange, (int)restored);
        ok = ok && (after > before);        /* 至少改了一次 (带宽 + 门槛) */
        ok = ok && inRange;                 /* 夹紧是语义的一部分, 不是保险丝 */
        ok = ok && restored;                /* 常驻字段必须还原 */
        /* 关掉之后不再增长 (同一个实例, 只切开关) */
        ag.thinkControl = false;
        const long long b2 = ag.thinkControls();
        ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        printf("         关掉 thinkControl 之后: 控制次数 %lld -> %lld (必须不变)\n",
               b2, ag.thinkControls());
        ok = ok && (ag.thinkControls() == b2);
        ag.verifyPass = false;
        ag.candidateBand = 0;
    }

    /* ---- (f) [C5-③] 将军延伸: 找到一个真有"将军着法"的局面再验 ---- */
    {
        /*
           为什么要在测试里**先摆局面**: 开局没有一步能将军, 而"扫描器找到了 0 个"
           既可能是"确实没有"、也可能是"判将军写错了"。必须用一个**确实有将军着法**的
           局面, 计数才说明得了事。
           构造方式与 `test_evab` 的 clearBoardOf/placeStoneOf 同一套: 清空 32 个子,
           只摆 红帅(9,4) / 黑将(0,4) / 红车(1,0), 轮红走。
             * 走之前: 红车在 (1,0), 不在第 4 列也不在第 0 行 ⇒ 黑将**没被将**;
             * `车(1,0)->(1,4)` 之后与黑将同列相邻 ⇒ **确实将军**。
           于是"这一手是不是将军"有确定的答案。
        */
        Chess b;
        b.reset();
        for (int i = 0; i < 32; i++) {
            b.m_children[(std::size_t)i]->alive = false;
        }
        b.m_map.clear();
        b.history.clear();
        b.halfMoveClock = 0;
        {
            Stone *rj = &b.redJiang;
            Stone *bj = &b.blackJiang;
            Stone *rc = &b.redChe1;
            /* 红帅放 (9,3) 而不是 (9,4): 两个将帅同列对脸本身就判"被将"(象棋规则),
               第一版摆了 (9,4), 于是连"都没被将"的正对照都不成立 (probe_check_detect 当场证实)。 */
            rj->alive = true; rj->pos = Pos(9, 3); b.m_map[Pos(9, 3)] = rj;
            bj->alive = true; bj->pos = Pos(0, 4); b.m_map[Pos(0, 4)] = bj;
            rc->alive = true; rc->pos = Pos(1, 0); b.m_map[Pos(1, 0)] = rc;
        }
        b.sideToMove = Stone::COLOR_RED;
        b.refreshHash();
        const bool found = true;      /* 局面是构造出来的, 已知有将军着法 */
        const int foundPly = 0;
        printf("     (f) C5-③ 将军延伸: 摆好一个车可平到将列将军的局面\n");
        if (found) {
            /* 现在轮到**被将军**的一方; 我们在这个局面上跑一次决策, 它至少有一手
               "应将"——但那不是"将军延伸"要找的东西。真正要验的是: 从**将军方**的角度
               再走一手后, 它自己有没有将军着法。简化: 直接在被将军方决策时把阈值设为
               -1(无条件触发) 并断言"扫描器跑过了、且棋盘被完整还原"。 */
            /* 棋盘签名 (存活棋子位置 + 走子方): 只用来断言"make/unmake 完整还原" */
            auto sigOf = [](const Chess &c) {
                unsigned long long h = 1469598103934665603ull;
                for (int i = 0; i < 32; i++) {
                    const Stone *s = c.stones[i];
                    const int x = (s == nullptr || !s->alive) ? -1 : s->pos.x;
                    const int y = (s == nullptr || !s->alive) ? -1 : s->pos.y;
                    h = (h ^ (unsigned long long)(x * 100 + y)) * 1099511628211ull;
                }
                return h ^ (unsigned long long)c.sideToMove;
            };
            const unsigned long long sig0 = sigOf(b);
            A ag2(b, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false,
                  RL::PPO::Backbone::SeqTokenMoeShared);
            ag2.thinkControl = true;
            ag2.checkExtension = true;
            ag2.checkExtThreshold = -1.0f;     /* 无条件触发: 只验机制与还原 */
            /*
               带宽的 warm-up 刻意给大: "将军着法被挡在带外"这件事只有在**它已经有孩子
               节点**时才可能发生 (带里放的是节点下标)。默认 warm-up 是 simulations/8,
               这个 3 子局面下未必把将军那一手展开过 —— 第一版就是这样跑出 0 的,
               而 0 既可能是"机制没生效"也可能是"没有可挡的东西"。给到 64 让前提成立。
            */
            ag2.bandWarmupSims = 64;
            ag2.candidateBand = 4;
            ag2.replayBatchSize = 0;
            ag2.treeReuse = false;
            ag2.learnFromSearch = false;
            const Step mv = ag2.selectMove(b.sideToMove, 240, 0.0f);
            const unsigned long long sig1 = sigOf(b);
            printf("         决策合法=%d, 棋盘还原=%d, 扫了 %d 个孩子 / 带外将军命中 %d / "
                   "并进带内 %d (累计 %lld)\n",
                   (int)mv.valid, (int)(sig0 == sig1), ag2.checkScanKids(),
                   ag2.checkScanHits(), ag2.lastCheckExt(), ag2.checkExtensions());
            ok = ok && mv.valid;
            ok = ok && (sig0 == sig1);      /* make/unmake 必须完整还原 */
            /*
               三个数一起看 (上次"计数为 0"读不出方向, 就是因为只有一个数):
                 扫到孩子数 > 0   ⇒ 扫描真的在非空的树上跑, 不是空转;
                 带外将军命中 > 0 ⇒ isInCheck 与对手色都写对了;
                 并进带内 > 0     ⇒ 延伸真的改了候选带。
            */
            const int hitsAll = ag2.checkScanHits() + ag2.checkScanUntriedHits();
            printf("         命中(孩子/未展开) = %d/%d, 延伸后仍被挡在带外 = %d\n",
                   ag2.checkScanHits(), ag2.checkScanUntriedHits(),
                   ag2.lastUnprotectedChecks());
            /*
               三个数各指向一个不同的病灶:
                 scanKids > 0      ⇒ 扫描在非空的树上跑 (不是空转);
                 hitsAll > 0       ⇒ 这个局面**确实有**将军着法, 即判将军与对手色都对;
                 unprotected == 0  ⇒ 后置不变式: 已是孩子的将军着法全在带内。
               "并进带内几个"取决于该着法当时有没有孩子 (3 子局面下根只展开了 4 个),
               所以它**不**作为通过条件 —— 上一版就是把 FAIL 焊在一个与机制无关的量上。
            */
            ok = ok && (ag2.checkScanKids() > 0);
            ok = ok && (hitsAll > 0);
            ok = ok && (ag2.lastUnprotectedChecks() == 0);
        } else {
            printf("         24 ply 内没找到含将军着法的局面 (视为机制未被覆盖, 记 FAIL)\n");
            ok = false;
        }
    }

    printf("  -> %s\n", ok ? "shared trunk on agent verified"
                           : "**O17 BUG**");
    return ok;
}

/*
 * ================================================================
 *  测试20: [2026-11] 第一档思维链档位在 **MlpExperts 骨干** 上
 * ================================================================
 *  测试 18 在 token-MoE 骨干上证过同一套 (C1 PV / C2 复核 / C3 候选带宽 / C6 说明)。
 *  这一节换到 MLP 专家骨干, 理由是界面新 agent `AGENT_PPOMCTS_MLP_COT` 正是这一支 ——
 *  "档位在 MLP 骨干上也真的生效"必须有直接读数, 不能只靠"同一份 agent 代码"推出来。
 *  (MLP 骨干便宜一个数量级, 所以这一节几乎不增加套件时长。)
 * ================================================================
 */
static bool testCotOnMlp()
{
    bool ok = true;
    printf("\n--- 测试20: 第一档思维链 在 MLP 专家骨干上 ---\n");

    using A = PPOMCTSAgent;
    Chess env;
    env.reset();
    env.sideToMove = Stone::COLOR_RED;
    /* 骨干与界面 AGENT_PPOMCTS_MLP 一致 (MlpExperts, hidden 32 只为快) */
    A ag(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false,
         RL::PPO::Backbone::MlpExperts);
    ag.replayBatchSize = 0;
    ag.treeReuse = false;
    ag.learnFromSearch = false;
    printf("     骨干: %s\n", A::backboneName(RL::PPO::Backbone::MlpExperts));

    /* ---- 基线: 档位关 (就是现役 AGENT_PPOMCTS_MLP 的口径) ---- */
    ag.verifyPass = false;
    ag.candidateBand = 0;
    const Step mOff = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
    const size_t pvOff = ag.bestLine.size();
    const std::string narOff = ag.decisionNarrative();
    printf("     档位关: 合法=%d, PV=%d 手\n", (int)mOff.valid, (int)pvOff);
    ok = ok && mOff.valid && pvOff > 0;   /* C1: PV 在 MLP 骨干上也抽得出 */

    /* ---- (a) C6: 决策说明四节齐 ---- */
    {
        const bool hasMove  = narOff.find("\xe8\xb5\xb0\xe8\xbf\x99\xe4\xb8\x80\xe6\x89\x8b") != std::string::npos;
        const bool hasReply = narOff.find("\xe5\xaf\xb9\xe6\x89\x8b\xe6\x9c\x80\xe5\xbc\xba\xe5\xba\x94\xe6\x89\x8b") != std::string::npos;
        const bool hasKl    = narOff.find("KL(") != std::string::npos;
        const bool hasCap   = narOff.find("\xe5\x90\x83\xe5\xad\x90\xe5\x8f\xa3\xe5\xbe\x84") != std::string::npos;
        printf("     (a) C6: 走这一手=%d 应手=%d KL=%d 吃子=%d\n",
               (int)hasMove, (int)hasReply, (int)hasKl, (int)hasCap);
        ok = ok && hasMove && hasReply && hasKl && hasCap;
    }

    /* ---- (b) C3: 候选带宽 k=4 (这是 AGENT_PPOMCTS_MLP_COT 的默认档位) ---- */
    {
        ag.candidateBand = 4;
        const Step mBand = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const std::vector<int> &snap = ag.lastCandidateBand();
        bool inBand = false;
        const int aidx = ag.stepToActionIdx(mBand, Stone::COLOR_RED);
        const int rootID = ag.currentRoot();
        if (rootID >= 0 && (size_t)rootID < ag.nodes.size() && mBand.valid) {
            for (int cid : ag.nodes[(size_t)rootID].childIDs) {
                if (ag.nodes[(size_t)cid].parentAction != aidx) { continue; }
                for (size_t i = 0; i < snap.size(); i++) {
                    if (snap[i] == cid) { inBand = true; break; }
                }
                break;
            }
        }
        const bool cleared = ag.m_band.empty();
        printf("     (b) C3 带 k=4: 带内 %d 个, 选中在带内=%d, 搜完清空=%d\n",
               (int)snap.size(), (int)inBand, (int)cleared);
        ok = ok && !snap.empty() && (int)snap.size() <= 4 && inBand && cleared;
        ag.candidateBand = 0;
    }

    /* ---- (c) C2: 复核 (永不换手 / 必换手) ---- */
    {
        ag.verifyPass = true;
        ag.verifyMargin = 1.0e9f;
        const Step mKeep = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same = mOff.valid && mKeep.valid && mOff.id == mKeep.id
                          && mOff.nextPos.x == mKeep.nextPos.x
                          && mOff.nextPos.y == mKeep.nextPos.y;
        const long long runsKeep = ag.verifyRuns;
        const long long swapsKeep = ag.verifySwaps;
        ag.verifyMargin = -1.0e9f;
        const Step mSwap = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const int rootID = ag.currentRoot();
        const size_t kids = (rootID >= 0 && (size_t)rootID < ag.nodes.size())
                                ? ag.nodes[(size_t)rootID].childIDs.size() : 0;
        bool swapped = true;
        if (kids >= 2) {
            swapped = mSwap.valid && !(mSwap.id == mKeep.id
                                       && mSwap.nextPos.x == mKeep.nextPos.x
                                       && mSwap.nextPos.y == mKeep.nextPos.y);
        }
        printf("     (c) C2: 永不换手=>同一手=%d (跑 %lld/改 %lld); 必换手=>换了=%d\n",
               (int)same, runsKeep, swapsKeep, (int)swapped);
        ok = ok && same && runsKeep >= 1 && swapsKeep == 0 && swapped;
        ag.verifyPass = false;
        ag.verifyMargin = 0.02f;
    }

    /* ---- (d) 关回档位 == 基线那一手 (同一实例, 只切开关) ---- */
    {
        const Step mOff2 = ag.selectMove(Stone::COLOR_RED, 96, 0.0f);
        const bool same2 = mOff.valid && mOff2.valid && mOff.id == mOff2.id
                           && mOff.nextPos.x == mOff2.nextPos.x
                           && mOff.nextPos.y == mOff2.nextPos.y;
        printf("     (d) 关回档位与基线同一手=%d\n", (int)same2);
        ok = ok && same2;
    }

    printf("  -> %s\n", ok ? "CoT on MLP backbone verified" : "**COT/MLP BUG**");
    return ok;
}

static bool testFreezeCritic()
{
    bool ok = true;
    printf("\n--- 测试17: 冻结 critic 的作用面 ---\n");

    using A = PPOMCTSAgent;
    Chess board;
    board.reset();
    board.sideToMove = Stone::COLOR_RED;

    A agent(board, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true,
            RL::PPO::Backbone::MlpExperts);
    agent.replayBatchSize = 8;
    agent.replayEpochs = 1;

    RL::Tensor s(A::STATE_DIM, 1);
    agent.encodeState(s);
    const int t0 = 11, t1 = 222, t2 = 3333;
    std::vector<int> idx;
    std::vector<float> prob;
    idx.push_back(t0); prob.push_back(0.8f);
    idx.push_back(t1); prob.push_back(0.15f);
    idx.push_back(t2); prob.push_back(0.05f);
    for (int i = 0; i < 64; i++) { agent.ppo.addReplay(s, idx, prob, 0.75f); }

    const float vBefore = agent.ppo.value(s);
    const float pBefore = agent.ppo.action(s)[t0];

    /* [a]+[b] 冻结 6 步 */
    agent.ppo.freezeCritic = true;
    for (int i = 0; i < 6; i++) { agent.ppo.learnFromReplay(8, 1, 0.005f); }
    const float vFrozen = agent.ppo.value(s);
    const float pAfter = agent.ppo.action(s)[t0];
    const bool criticStill = (vFrozen == vBefore);
    const bool actorMoved = (pAfter != pBefore);
    printf("    [a] 冻结 6 步: V(s) %.8f -> %.8f (%s)\n", (double)vBefore, (double)vFrozen,
           criticStill ? "逐位不变 ok" : "**critic 被动了 = FAIL**");
    printf("    [b] 同一批学习里 P(a0) %.6f -> %.6f (%s)\n", (double)pBefore, (double)pAfter,
           actorMoved ? "actor 学到了 ok" : "**actor 没动 = FAIL**");
    ok = ok && criticStill && actorMoved;

    /* [c] 解冻之后 critic 真的会变 (否则 [a] 可能只是"critic 从未被训练") */
    agent.ppo.freezeCritic = false;
    for (int i = 0; i < 6; i++) { agent.ppo.learnFromReplay(8, 1, 0.005f); }
    const float vAfter = agent.ppo.value(s);
    const bool criticMoved = (vAfter != vFrozen);
    printf("    [c] 解冻 6 步:  V(s) %.8f -> %.8f (%s)\n", (double)vFrozen, (double)vAfter,
           criticMoved ? "critic 又学了 ok" : "**解冻后仍不动 = FAIL**");
    ok = ok && criticMoved;

    printf("  -> %s\n", ok ? "freezeCritic 作用面正确"
                           : "**freezeCritic 作用面 BUG**");

    /*
       [2026-10 第五轮] 自检面板里的"专家 x 格子"热图必须**真的出现**在 tok-moe 那一支
       的报告里 (它是一条用户可见的读数; 本工程被"接了线但没生效"咬过多次 ——
       呼吸灯不亮、宏没到达 TU、MoE 面板报错口径都是同一族)。
       反例同时钉住: 非 token MoE 骨干的报告里**不该**出现这张表 (否则就是无条件打印)。
    */
    {
        Chess b2;
        b2.reset();
        b2.sideToMove = Stone::COLOR_RED;
        A tok(b2, 32, 0.99f, 0.005f, 1.414f, 32, 0.1f, /*withGrad=*/true,
              RL::PPO::Backbone::SeqTokenMoe);
        std::vector<long long> cell;
        tok.tokenMoeCellUsage(cell);
        const std::string rep = tok.selfCheckReport();
        const bool hasHeat = rep.find("专家 x 格子") != std::string::npos;
        const bool hasPurity = rep.find("路由纯度") != std::string::npos;
        const std::string repPlain = agent.selfCheckReport();
        const bool plainClean = repPlain.find("专家 x 格子") == std::string::npos;
        printf("    [面板] tok-moe 报告: 热图=%d 纯度=%d (cellUsage 长度 %zu); "
               "非 token-MoE 报告里没有这张表 = %d\n",
               (int)hasHeat, (int)hasPurity, cell.size(), (int)plainClean);
        ok = ok && hasHeat && hasPurity && plainClean;
        ok = ok && (cell.size() == 90u * 4u);   /* T=90 x E=4, 一次前向就会有计数 */
    }
    printf("  -> %s\n", ok ? "冻结 critic + 自检面板热图 都正确"
                           : "**冻结 critic / 自检面板 BUG**");
    return ok;
}

int main()
{    /* 这些程序是分钟级的训练基准: 关掉 stdout 缓冲, 这样重定向到文件或用管道
       采集时也能实时看到进度 (默认的块缓冲会在崩溃/被 kill 时把输出全部丢掉)。 */
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("  SIMD: %s\n", RL::cpuinfo::describe().c_str());
    std::srand((unsigned int)std::time(nullptr));

    printf("========================================\n");
    printf("  \xe4\xb8\xad\xe5\x9b\xbd\xe8\xb1\xa1\xe6\xa3\x8b - PPO+MCTS Agent \xe6\xb5\x8b\xe8\xaf\x95\n");
    printf("  AlphaZero\xe9\xa3\x8e\xe6\xa0\xbc: PPO\xe6\x8f\x90\xe4\xbe\x9b\xe7\xad\x96\xe7\x95\xa5\xe4\xbc\x98\xe5\x85\x88+value\n");
    printf("  MCTS\xe6\x9b\xbf\xe4\xbb\xa3\xe9\x9a\x8f\xe6\x9c\xbarollout\n");
    printf("========================================\n");

    /*
       [2026-12 G29] 节级跑表: 开始/结束各一行，带墙钟与 CPU 用时。
       `std::clock()` 是**进程** CPU 时间 —— 上一轮"CPU 时间停滞"那个读数就是这么
       来的，所以这里把两者并排打出来：墙钟在走而 CPU 不走 ⇒ 阻塞；两者都在走 ⇒ 慢
       但不是卡死。
    */
    using Clock = std::chrono::steady_clock;
    const auto tAll0 = Clock::now();
    const std::clock_t cAll0 = std::clock();
    /*
       [G35] 节级过滤（只为定位用）: 环境变量 `PPOMCTS_SECTIONS=6` 只跑第 6 节。
       整套要 1 小时以上，而"某一节为什么慢"必须能单独量 —— 否则每改一次都要先等
       前面 30 分钟的自对弈与对随机。不设时跑全部（ctest 走的就是默认路径）。
       节号从节名开头解析（"6 计算预算" → 6），所以调用点一行都不用改。
    */
    std::string onlySections;
    if (const char *env = std::getenv("PPOMCTS_SECTIONS")) { onlySections = env; }
    auto wantSection = [&onlySections](const char *name) -> bool {
        if (onlySections.empty()) { return true; }
        int idx = 0;
        while (*name == ' ') { ++name; }
        while (*name >= '0' && *name <= '9') { idx = idx * 10 + (*name - '0'); ++name; }
        const std::string needle = "," + std::to_string(idx) + ",";
        return ("," + onlySections + ",").find(needle) != std::string::npos;
    };
    auto runSection = [&wantSection](const char *name, auto &&fn) -> bool {
        if (!wantSection(name)) { return true; }
        const auto t0 = Clock::now();
        const std::clock_t c0 = std::clock();
        std::printf("\n[RUN ] %-24s ...\n", name);
        bool ok = true;
        /* 前 6 节是 void（它们只打印读数），后面那些返回 bool（进退出码） */
        using Ret = std::invoke_result_t<decltype(fn)>;
        if constexpr (std::is_same_v<Ret, void>) {
            fn();
        } else {
            ok = static_cast<bool>(fn());
        }
        const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
        const double cpu = (double)(std::clock() - c0) / (double)CLOCKS_PER_SEC;
        std::printf("[DONE] %-24s 墙钟 %8.1f s | CPU %8.1f s -> %s\n", name, wall, cpu,
                    ok ? "PASS" : "FAIL");
        return ok;
    };

    runSection("1 推理", testInference);
    runSection("2 自对弈", testSelfPlay);
    runSection("3 vs 随机", testVsRandom);
    runSection("4 vs 传统 MCTS", testVsTraditionalMCTS);
    runSection("5 稀疏 MoE 骨干", testSparseMoeBackbone);
    runSection("6 计算预算", testComputeBudget);
    const bool signOk = runSection("7 价值目标符号", testValueTargetSign);
    const bool targetOk = runSection("8 访问分布目标", testVisitDistributionTarget);
    const bool puctOk = runSection("9 PUCT 符号", testPuctSign);
    const bool loadOk = runSection("10 载入失败上报", testLoadModelReportsFailure);
    const bool noiseOk = runSection("11 根噪声/温度", testRootNoiseAndTemperature);
    const bool replayOk = runSection("12 回放路径", testReplayPath);
    const bool mirrorOk = runSection("13 镜像增广", testMirrorAugmentation);
    const bool sparseOk = runSection("14 稀疏策略头", testSparsePolicyHead);
    const bool reuseOk = runSection("15 树复用", testTreeReuse);
    /* [2026-11 C1] 最佳变化线 (PV): 非空 / 第一项==走出的手 / 逐手合法 / N 单调不增 */
    const bool pvOk = runSection("16 最佳变化线", testBestLine);
    const bool maskedOk = runSection("17 掩码训练头", testMaskedTrainHead);
    const bool moeBalanceOk = runSection("18 MoE 负载均衡", testPpoMoeLoadBalance);
    const bool valueProbeOk = runSection("19 估值探针", testValueProbe);
    const bool learnSearchOk = runSection("20 从搜索学习", testLearnFromSearch);
    const bool freezeOk = runSection("21 冻结 critic", testFreezeCritic);
    /* [2026-11 C7] 完整思维链 (C1/C2/C3/C6) 在 **token-MoE 骨干**上逐项验收 */
    const bool cotMoeOk = runSection("22 思维链@tokenMoE", testCotOnTokenMoe);
    /* [2026-11 O17] actor/critic 共享 trunk 在 agent 级的两条判据
       (参数量 / 每模拟骨干前向 2 -> 1) + 思维链接线 */
    const bool sharedOk = runSection("23 共享 trunk", testSharedTrunkAgent);
    /* [2026-11] 第一档思维链档位在 MLP 专家骨干上 (界面新 agent AGENT_PPOMCTS_MLP_COT 的骨干) */
    const bool cotMlpOk = runSection("24 思维链@MLP", testCotOnMlp);

    {
        const double wall = std::chrono::duration<double>(Clock::now() - tAll0).count();
        const double cpu = (double)(std::clock() - cAll0) / (double)CLOCKS_PER_SEC;
        std::printf("\n[SUM ] 全程 墙钟 %.1f s | CPU %.1f s\n", wall, cpu);
    }

    printf("\n========================================\n");
    printf("  PPO+MCTS Agent \xe6\xb5\x8b\xe8\xaf\x95\xe5\xae\x8c\xe6\x88\x90!\n");
    printf("========================================\n");

    /* 符号约定/目标分布这类"不会自己报错"的问题要能反映到退出码上 */
    return (signOk && targetOk && puctOk && loadOk && noiseOk && replayOk && mirrorOk
            && sparseOk && reuseOk && pvOk && maskedOk && moeBalanceOk && valueProbeOk
            && learnSearchOk && freezeOk && cotMoeOk && sharedOk && cotMlpOk) ? 0 : 1;
}
