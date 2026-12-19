/*
 * test_reward_diag_main.cpp - 训练诊断探针 (Phase 0, 不进 ctest)
 * ============================================================================
 *
 * 为什么先写这个: 前面几轮关于"训练损失曲线像脉冲""将受威胁时下得对但整体被将死"
 * 的判断, 全部建立在**一条曲线 + 一个比分**上。要决定奖励系数、终局量级、是否需要
 * 每步代价, 必须先把下面几个数从"推断"变成"实测":
 *
 *   [1] 跨 agent 一致性: 同一个吃子走法, 6 个 agent 的 computeReward 必须一致。
 *       (各 agent 各写一份 computeReward, 很容既漂移; 这条是后续所有奖励改动的护栏。)
 *   [2] 奖励尺度表 + **关键不变量**: |终局奖励| 是否严格大于"一方全部材质之和"。
 *       如果终局不压倒材质, 最优策略就是"吃子"而不是"赢" —— 这是本轮的主假设。
 *   [3] 一局随机棋的奖励构成: Σ|材质奖励| 与 |终局奖励| 的比值。
 *   [4] PPO 的**价值目标分布** (走真实 trainSelfPlay -> 回放池, 读 valueTarget):
 *       |target| > 0.1 的样本占比、最大绝对值、均值。占比很低 = 大多数样本没有信号。
 *   [5] 损失口径: "最后一条样本的损失"(现在的上报口径) 与"整条轨迹的批平均"差多少。
 *
 * 用法:
 *   test_reward_diag.exe [--games=2] [--sims=16] [--moves=60] [--no-sparse]
 *   ⚠ `--moves` 小于 40 时, [4] 节那条"有信号样本占比 > 30%"**不适用**
 *      (整局都在开局段, Φ≈0), 此时只打印不判负 —— 见 g_moves 处的实测对照。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "dqnagent.h"
#include "dqnmcts_agent.h"
#include "evagent.h"
#include "pgagent.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"
#include "sacazagent.h"

static int g_checks = 0;
static int g_failed = 0;

static void check(bool cond, const char *msg)
{
    g_checks++;
    if (cond) {
        std::printf("  ok    %s\n", msg);
    } else {
        g_failed++;
        std::printf("  FAIL  %s\n", msg);
    }
}

namespace {

/*
   [2026-11 修正] 默认规模从 `1 局 / 8 模拟 / **20 手**` 改成 `2 局 / 16 模拟 / **60 手**`。
   为什么必须改 (这不是"把阈值放宽", 是**原来那个设置测不了它自己声称的东西**):
     第 [4] 节断言"超过 30% 的样本价值目标有信号 (|target|>0.1)", 但势能 Φ 在**开局段
     ≈0** (实测开局 6 手的 |Φ| ≤ 0.055), 而 20 手上限**整局都停在开局** ⇒ 这个口径下
     该指标**结构性地**只能是 0%, 无论代码对错。
     实测 (同一份代码, 同一台机器):
         --games=1 --moves=20 --sims=8   : |target|>0.1 占 **0.0%**   -> 断言红 (假红)
         --games=3 --moves=60 --sims=16  : 均值 0.1309 / 占 **61.1%** -> 断言绿
     所以那条长期"红"是**默认参数**造成的, 不是实现缺陷。
   ⚠ 但也不能无脑靠改默认值"修绿": 断言下面加了**适用条件** —— 手数上限 < 40 时这条
     断言**不成立也不判负**, 只打一行"不适用"。这样既保留了小规模快跑 (`--moves=20`),
     又不会再把"跑太快"读成"信号没了"。
*/
int g_games = 2;
int g_sims = 16;
int g_moves = 60;
/*
   R1 A/B: `--no-sparse` 让本文件里用的 agent 退回"全量策略 + 原始 p_full 先验"的改动前
   口径 (见 ppomcts_agent.h 的 sparsePolicyHead)。

   为什么这个诊断需要它: 第 [4] 节那条"有信号样本占比 > 30%"是**自对弈跑出来的**统计量,
   而自对弈的着法序列对先验的浮点排序极敏感 —— 未训练权重下 logit 几乎并列, 稀疏路径的
   标量点积与全量路径的 SIMD 内积之间的舍入差就足以让 argmax 换一个孩子, 之后整局分叉。
   所以"这条检查过不过"必须能在**同一份代码、只换先验口径**下对照, 否则功过说不清。
*/
bool g_sparse = true;

/*
 * [2]/[3] 用的即时奖励 —— Phase 1 起**与 agent 共用同一处实现** (stone.h 的
 * stepReward)。之所以原来是"另写一份副本", 是为了让改动前后的数字可对比;
 * 现在统一之后, 这里的数字直接反映生产实现。
 */
float probeReward(const Chess &chess, const Step &s, int moverColor)
{
    (void)moverColor;   /* 走子方视角, 与颜色无关 */
    if (s.nextId == Stone::ID_NONE) {
        return stepReward(false, false, 0.0);
    }
    Stone *victim = chess.stones[s.nextId];
    if (victim == nullptr) {
        return stepReward(false, false, 0.0);
    }
    return stepReward(true, victim->type == Stone::TYPE_JIANG, victim->value);
}

/* 一方全部非将子力的材质价值之和 (用 Stone::value_*, 与棋盘无关的常数) */
double sideMaterialTotal()
{
    return 2 * Stone::value_che + 2 * Stone::value_ma + 2 * Stone::value_pao
         + 5 * Stone::value_bing + 2 * Stone::value_shi + 2 * Stone::value_xiang;
}

/* ================================================================
 *  [1] 跨 agent 一致性 + [2] 奖励尺度表 / 不变量
 * ================================================================ */
void section1And2(Chess &env)
{
    std::printf("\n[1] 跨 agent 的 computeReward 一致性\n");

    /* 找一个真实的吃子走法 (初始局面红方) */
    Step cap;
    cap.valid = false;
    std::vector<Step *> legal;
    env.reset();
    env.sample(Stone::COLOR_RED, legal);
    for (std::size_t i = 0; i < legal.size(); i++) {
        if (legal[i]->nextId != Stone::ID_NONE) {
            cap = *legal[i];
            break;
        }
    }
    Steps::instance().put(legal);

    std::printf("  红方在初始局面找到吃子走法: %s\n", cap.valid ? "是" : "否");
    if (cap.valid) {
        Stone *victim = env.stones[cap.nextId];
        std::printf("  被吃: %s (type=%d, value=%.2f)\n",
                    victim->name.c_str(), victim->type, victim->value);

        PGEagent pg(env, 64, 0.99f, 0.001f, 0.1f);
        DQNAgent dqn(env, 64, 0.99f, 0.001f, 1.0f);
        DQNMCTSAgent dqm(env, 64, 0.99f, 0.001f, 0.1f, 1.414f);
        const float rpg = pg.computeReward(cap, Stone::COLOR_RED);
        const float rdq = dqn.computeReward(cap, Stone::COLOR_RED);
        const float rdm = dqm.computeReward(cap, Stone::COLOR_RED);
        std::printf("  PG=%.4f  DQN=%.4f  DQN+MCTS=%.4f  (探针公式=%.4f)\n",
                    (double)rpg, (double)rdq, (double)rdm,
                    (double)probeReward(env, cap, Stone::COLOR_RED));
        check(rpg > 0.0f && rdq > 0.0f && rdm > 0.0f, "三个老 agent 的吃子奖励都是正的");
        check(std::fabs(rpg - rdq) < 1e-6f && std::fabs(rdq - rdm) < 1e-6f,
              "三个老 agent 的吃子奖励数值一致");
    } else {
        std::printf("  (初始局面没有吃子走法, 跳过一致性检查)\n");
    }

    std::printf("\n[2] 奖励尺度表 / 不变量\n");
    const double mat = sideMaterialTotal();
    const double matScaled = mat * (double)REWARD_MATERIAL_COEF;
    const double perStepMax = Stone::value_che * (double)REWARD_MATERIAL_COEF;
    const double terminal = (double)REWARD_TERMINAL;
    std::printf("  一方全部非将子力 (value 单位)  = %.3f\n", mat);
    std::printf("  材质系数                       = %.3f\n", (double)REWARD_MATERIAL_COEF);
    std::printf("  换算成奖励 (一方全材质)        = %.4f\n", matScaled);
    std::printf("  单步最大材质奖励 (吃車)        = %.4f\n", perStepMax);
    std::printf("  每步代价                       = %.4f\n", (double)REWARD_STEP_COST);
    std::printf("  |终局奖励|                     = %.3f\n", terminal);
    std::printf("  >>> 终局 / 一方全材质          = %.2f   (应 > 1)\n", terminal / matScaled);
    std::printf("  >>> 终局 / 单步最大材质        = %.2f\n", terminal / perStepMax);
    const bool dominant = terminal > matScaled;
    std::printf("  [不变量] |终局奖励| > 一方全部材质之和: %s\n", dominant ? "成立" : "**不成立**");
    check(dominant, "不变量: |终局奖励| 严格大于一方全部材质之和");

    /* 钉住新的材质系数 (改动前是 value*10, 吃馬 = 3.0; 现在是 0.025) */
    check(std::fabs(probeReward(env, cap, Stone::COLOR_RED)
                    - (REWARD_MATERIAL_COEF * (float)env.stones[cap.nextId]->value
                       + REWARD_STEP_COST)) < 1e-6f,
          "材质奖励 = 系数 x value + 每步代价");
}

/* ================================================================
 *  [3] 一局随机棋的奖励构成
 * ================================================================ */
void section3(Chess &env)
{
    std::printf("\n[3] 一局随机棋的奖励构成 (材质 vs 终局)\n");

    RL::Random::setSeed(20240914u);
    env.reset();
    double matSum = 0.0;      /* 材质部分 */
    double stepSum = 0.0;     /* 每步代价部分 (绝对值) */
    int captures = 0, plies = 0;
    double maxOne = 0.0;

    for (int i = 0; i < 200; i++) {
        std::vector<Step *> legal;
        env.sample(env.sideToMove, legal);
        if (legal.empty()) {
            break;
        }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        Step chosen(*legal[pick(RL::Random::generator)]);
        Steps::instance().put(legal);

        /*
           注意不能拿 "reward != 0" 当"吃子"的判据 —— Phase 1 之后每个安静着法也有
           每步代价 (-0.001), 那样会把 200 手全算成吃子 (第一版就踩了这个坑)。
           判据用 Step 本身: nextId != ID_NONE。
        */
        if (chosen.nextId != Stone::ID_NONE) {
            Stone *victim = env.stones[chosen.nextId];
            if (victim != nullptr && victim->type != Stone::TYPE_JIANG) {
                captures++;
                const double m = (double)REWARD_MATERIAL_COEF * victim->value;
                matSum += m;
                maxOne = std::max(maxOne, m);
            }
        }
        stepSum += std::fabs((double)REWARD_STEP_COST);

        double dummy = 0.0;
        env.moveForward(&chosen, dummy);
        plies++;
        if (env.getResult(env.sideToMove) != Chess::RESULT_ONGOING) {
            break;
        }
    }

    std::printf("  随机走了 %d 手, 其中吃子 %d 次 (每手都有 %.4f 的每步代价)\n",
                plies, captures, (double)REWARD_STEP_COST);
    std::printf("  Σ|材质奖励| (双方)                 = %.4f (单次最大 %.4f)\n", matSum, maxOne);
    std::printf("  Σ|每步代价|                       = %.4f\n", stepSum);
    std::printf("  |终局奖励|                         = %.3f\n", (double)REWARD_TERMINAL);
    std::printf("  >>> 材质合计 / |终局|              = %.3f  (应 < 1: 双方合计也不该压倒终局)\n",
                matSum / (double)REWARD_TERMINAL);
    std::printf("  >>> 步长累计(最长一局 %d 手) / |终局| = %.3f  (应明显 < 1)\n",
                REWARD_MAX_PLIES,
                (double)REWARD_MAX_PLIES * std::fabs((double)REWARD_STEP_COST)
                    / (double)REWARD_TERMINAL);
    check(matSum < (double)REWARD_TERMINAL,
          "一局里双方能拿到的材质奖励合计也不压倒终局");
    check((double)REWARD_MAX_PLIES * std::fabs((double)REWARD_STEP_COST)
              < 0.2 * (double)REWARD_TERMINAL,
          "每步代价在最长一局里的累计远小于终局 (不会把慢赢算成输)");
}

/* ================================================================
 *  [4] PPO 的价值目标分布 + [5] 损失口径
 * ================================================================ */
void section4And5(Chess &env)
{
    std::printf("\n[4] PPO 的价值目标分布 (真实 trainSelfPlay -> 回放池)\n");

    PPOMCTSAgent agent(env, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, true);
    agent.sparsePolicyHead = g_sparse;   /* R1 A/B, 见 g_sparse 的说明 */
    /* 只收集、不学习, 免得学习把 lastLoss 覆盖成别的东西 */
    agent.replayBatchSize = 0;
    RL::Random::setSeed(20240914u);
    const double t0 = (double)clock() / CLOCKS_PER_SEC;
    agent.trainSelfPlay(g_games, g_sims, g_moves, false, 1.0f, 0.1f);
    const double dt = (double)clock() / CLOCKS_PER_SEC - t0;

    const std::size_t n = agent.ppo.replaySize();
    std::printf("  自对弈 %d 局 (%d 模拟/步, 上限 %d 手), %.1f s, 产出 %llu 条样本\n",
                g_games, g_sims, g_moves, dt, (unsigned long long)n);

    if (n == 0) {
        std::printf("  (没有样本, 跳过)\n");
        return;
    }

    double sumAbs = 0.0, maxAbs = 0.0;
    int many = 0, nonZero = 0;
    std::vector<double> absT;
    for (std::size_t i = 0; i < n; i++) {
        const double t = std::fabs((double)agent.ppo.replay[i].valueTarget);
        absT.push_back(t);
        sumAbs += t;
        maxAbs = std::max(maxAbs, t);
        if (t > 0.1) { many++; }
        if (t > 1e-6) { nonZero++; }
    }
    std::sort(absT.begin(), absT.end());
    std::printf("  |value target| 均值=%.4f  中位=%.4f  最大=%.4f\n",
                sumAbs / (double)n, absT[absT.size() / 2], maxAbs);
    std::printf("  |target| > 1e-6 的占比 = %.1f%%\n", 100.0 * (double)nonZero / (double)n);
    std::printf("  |target| > 0.1  的占比 = %.1f%%   <-- 「有信号」的样本比例\n",
                100.0 * (double)many / (double)n);
    /*
       两条诊断, 分属两个 phase:
         * 尺度: 奖励量纲摆正之后, 折现回报必然落在 ~[-1,1] 量级 (终局 ±1 加少量材质
           与每步代价)。|target| 再出现 ±100 量级就是尺度回归 → 这条现在就断言。
         * 信号占比: 截断的 rollout 一律传 finalOutcome=0, 于是材质奖励缩小 20 倍之后
           大多数样本的目标只有 0.005~0.01 量级 —— 这才是"安静局面没有信号"的真身。
           把它从"推断"变成"数字", 并在 Phase 2 (自举) 之后回来对比 → 现在只打印。
    */
    check(maxAbs < 2.0, "价值目标落在奖励量纲内 (|target| < 2), 不是 ±100 量级");
    /*
       Phase 2 (自举 + 势能塑形) 之后这一条才成为硬断言: 势能 Φ 把"棋盘局面价值"
       (含空间/机动性/将安全) 提前搬进目标, 于是安静局面第一次有了非零目标。
       期望超过一半的样本 |target| > 0.1。
    */
    /*
       [2026-11] **适用条件**: 这条断言只在"整局能走出开局段"时才有意义。
       势能 Φ 在开局段 ≈0 (实测开局 6 手 |Φ| ≤ 0.055), 所以 `--moves` 太小的时候
       整局都在开局 ⇒ 这个比例**结构性**是 0%, 与实现无关。
       以前默认 `--moves=20` 正好踩在这个坑上, 于是这条断言长期假红
       (详见本文件 `g_moves` 处的实测对照)。现在小规模快跑**不判负**, 只说不适用。
    */
    if (g_moves < 40) {
        std::printf("  (跳过) 手数上限 %d < 40: 整局都在开局段 (Φ≈0), 这条断言不适用\n",
                    g_moves);
    } else {
        check((double)many / (double)n > 0.3,
              "超过 30% 的样本价值目标有信号 (|target| > 0.1) —— 自举+势能塑形生效");
    }
    std::printf("  [Phase 2 的靶子] 有信号样本占比目前是 %.1f%%, 自举后应显著上升\n",
                100.0 * (double)many / (double)n);

    std::printf("\n[5] 损失口径: 最后一条样本 vs 整条轨迹批平均\n");
    {
        /*
           复现两条口径的差: 现在 learnSelfPlay 是"逐步 trainStep", 每步 batch=1,
           于是 lastLoss 只反映**最后一条**样本; 若改成"整条累积一次 applyGradients",
           上报的是批平均。这里用一份临时 PPO 各算一次, 打印两者之比。
        */
        RL::PPO single(PPOMCTSAgent::STATE_DIM, 64, PPOMCTSAgent::ACTION_DIM, 64, 0.1f, true);
        RL::PPO batch(PPOMCTSAgent::STATE_DIM, 64, PPOMCTSAgent::ACTION_DIM, 64, 0.1f, true);

        const std::size_t take = std::min<std::size_t>(n, 16);
        RL::Tensor dense(PPOMCTSAgent::ACTION_DIM, 1);
        double lastSingle = 0.0;
        batch.resetMoeBatchStats();
        for (std::size_t i = 0; i < take; i++) {
            const RL::PPO::ReplaySample &s = agent.ppo.replay[i];
            dense.fill(0.0f);
            for (std::size_t j = 0; j < s.actionIdx.size(); j++) {
                dense[(std::size_t)s.actionIdx[j]] = s.actionProb[j];
            }
            single.trainStep(s.state, dense, s.valueTarget, 0.001f);
            lastSingle = single.lastLoss;
            batch.accumulateGrad(s.state, dense, s.valueTarget);
        }
        batch.applyGradients(0.001f);
        std::printf("  取前 %llu 条样本:\n", (unsigned long long)take);
        std::printf("    逐步 trainStep 之后 lastLoss (只反映最后一条) = %.6f\n", lastSingle);
        std::printf("    整条累积一次 applyGradients (批平均)          = %.6f\n",
                    batch.lastLoss);
        std::printf("    比值 (最后一条 / 批平均) = %.2f\n",
                    batch.lastLoss != 0.0 ? lastSingle / batch.lastLoss : 0.0);
        std::printf("    actor CE (批平均) = %.6f\n", batch.lastActorLoss);
    }

    /* ---- learnSelfPlay 现在报的是批平均: 用真实在线路径复核一次 ---- */
    {
        Chess env2;
        PPOMCTSAgent online(env2, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, true);
        online.sparsePolicyHead = g_sparse;   /* R1 A/B, 见 g_sparse 的说明 */
        online.replayBatchSize = 0;
        RL::Random::setSeed(20240914u);
        const bool trained = online.exploreAndTrain(Stone::COLOR_RED, 16);
        const float loss = online.getLastTrainLoss();
        const float actor = online.getLastActorLoss();
        std::printf("\n[5b] 在线路径 (exploreAndTrain) 的上报口径\n");
        std::printf("  trained=%d  critic MSE=%.6f  actor CE=%.6f\n",
                    (int)trained, (double)loss, (double)actor);
        check(trained, "exploreAndTrain 真的训练了");
        check(std::isfinite(loss) && std::isfinite(actor),
              "在线路径上报的损失是有限值 (不是 NaN)");
        check(actor > 0.0f, "actor 交叉熵为正 (策略尚未与目标重合)");
    }
}

/* ================================================================
 *  [6] 势能塑形 (Phase 2) 与"空间价值"的验证
 *
 *  盯三件事:
 *   (a) **不吃子的着法也必须改变局面价值** —— 象棋里绝大多数着法是调子/占位/争空间,
 *       它们的价值在"未来的选择权"里 (能到达的格子越多, 未来的威胁/防守机会越多)。
 *       所以走几步安静着法, 势能 Φ 必须真的动。
 *   (b) 空间/机动性项与将安全项真的在参与评估 —— 关掉开关再算一遍, 看差多少。
 *   (c) PBRS 的**平移性** (塑形等价于把价值目标整体平移 Φ(s_0)):
 *         shaped_return_0 == unshaped_return_0 + Φ(s_0)
 *       这条成立, 才说明 critic 学到的是"真值 + 局面价值", 而不是被塑形扭曲的目标。
 * ================================================================ */
void section6(Chess &env)
{
    std::printf("\n[6] 势能塑形 (Phase 2) 与空间价值\n");

    /* ---- (a) 安静着法也改变局面价值 ---- */
    {
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        /* 势能 Φ 走的是 evaluatePositional() (含空间/将安全), 所以这里也用它 —— 
           用便宜的 evaluate() 量会漏掉"空间"那一部分的贡献。 */
        double phiPrev = potentialReward(
            (float)((env.sideToMove == Stone::COLOR_BLACK) ? env.evaluatePositional()
                                                           : -env.evaluatePositional()));
        int quietMoves = 0, quietChanged = 0;
        double maxQuietDelta = 0.0;

        std::printf("  走若干**不吃子**的着法, 看势能是否变化:\n");
        for (int i = 0; i < 6; i++) {
            std::vector<Step *> legal;
            env.sample(env.sideToMove, legal);
            if (legal.empty()) break;
            /* 优先挑一个不吃子的着法 */
            Step chosen;
            bool found = false;
            for (std::size_t k = 0; k < legal.size(); k++) {
                if (legal[k]->nextId == Stone::ID_NONE) { chosen = *legal[k]; found = true; break; }
            }
            if (!found) { Steps::instance().put(legal); break; }
            Steps::instance().put(legal);

            const double evalBefore = env.evaluatePositional();
            double dummy = 0.0;
            env.moveForward(&chosen, dummy);
            const double evalAfter = env.evaluatePositional();
            const double phiNow = potentialReward(
                (float)((env.sideToMove == Stone::COLOR_BLACK) ? evalAfter : -evalAfter));

            const double dPhi = std::fabs(phiNow - phiPrev);
            quietMoves++;
            if (dPhi > 1e-9) quietChanged++;
            maxQuietDelta = std::max(maxQuietDelta, dPhi);
            std::printf("    第 %d 手 (不吃子): evaluate %.4f -> %.4f,  Φ %.4f -> %.4f"
                        "  (ΔΦ=%.4f)\n",
                        i + 1, evalBefore, evalAfter, phiPrev, phiNow, dPhi);
            phiPrev = phiNow;
        }
        std::printf("  >>> %d 手安静着法里有 %d 手改变了势能, 最大 ΔΦ = %.4f\n",
                    quietMoves, quietChanged, maxQuietDelta);
        /* 允许个别着法恰好"评估中性" (例如车在同价值格之间挪动), 所以不要求全部 */
        check(quietMoves >= 4 && quietChanged >= quietMoves - 1,
              "不吃子的着法也改变局面价值 (空间/机动性/将安全被计入)");
    }

    /* ---- (a2) [2026-12-19 §T35] 手工评估的特征向量与权重覆盖 ----
       为什么有这一段: `evalFeatureVector()` 的几何是**照抄** positionalScore()/activityScore()
       的（重构会改浮点求和顺序、破坏默认路径逐位不变）⇒ 两处必须保持同步。
       这条断言就是同步闸门: 只改一处就会红。顺带把"权重覆盖"这条路验通
       （拟合出来的权重就是靠它进 A/B 的）。 */
    {
        static const double kDefaultW[Chess::kEvalFeatureCount] = {
            Stone::value_che, Stone::value_ma, Stone::value_pao, Stone::value_bing,
            Stone::value_shi, Stone::value_xiang,
            1.0, 0.50, 0.09, 0.25, 0.04, 0.004, 0.002, 0.006
        };
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        double worst = 0.0;
        int positions = 0;
        for (int p = 0; p < 6; p++) {
            std::vector<Step *> legal;
            env.sample(env.sideToMove, legal);
            if (legal.empty()) { break; }
            const Step chosen(*legal[(std::size_t)(p * 5 + 1) % legal.size()]);
            Steps::instance().put(legal);
            double dummy = 0.0;
            env.moveForward(&chosen, dummy);
            double f[Chess::kEvalFeatureCount];
            env.evalFeatureVector(f);
            double s = 0.0;
            for (int i = 0; i < Chess::kEvalFeatureCount; i++) { s += kDefaultW[i] * f[i]; }
            const double direct = env.evaluatePositional();
            const double d = std::fabs(s - direct);
            if (d > worst) { worst = d; }
            positions++;
        }
        std::printf("  特征向量 vs evaluatePositional(): %d 个局面, 最坏 |Δ| = %.3e\n",
                    positions, worst);
        check(positions >= 3, "特征向量比对了至少 3 个局面");
        check(worst < 1e-9, "默认权重下 Σ w·f 与 evaluatePositional() 等价 (两处几何同步)");
        /* 权重覆盖: 全 0 ⇒ 必须恰好 0; 清掉 ⇒ 必须回到原值 */
        const double base = env.evaluatePositional();
        double zeros[Chess::kEvalFeatureCount] = { 0 };
        check(Chess::setEvalWeightOverride(zeros, Chess::kEvalFeatureCount), "权重覆盖可设置");
        const double zeroed = env.evaluatePositional();
        Chess::clearEvalWeightOverride();
        const double restored = env.evaluatePositional();
        std::printf("  权重覆盖: 默认 %.6f -> 全 0 权重 %.6f -> 清除后 %.6f\n",
                    base, zeroed, restored);
        check(zeroed == 0.0, "全 0 权重 ⇒ evaluatePositional() 恰好 0 (覆盖真的生效)");
        check(restored == base, "清除覆盖 ⇒ 回到默认口径 (逐位相同)");
    }

    /* ---- (b) 局面价值项(含空间/机动性)的贡献 ----
       注意必须用**非对称**局面: 开局局面左右/上下都对称, 局面项之和恰好为 0, 拿它做
       A/B 会得出"局面项没起作用"的错误结论 (第一版就是这么错的)。 */
    {
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        /* 走几手把局面走成非对称 */
        for (int i = 0; i < 4; i++) {
            std::vector<Step *> legal;
            env.sample(env.sideToMove, legal);
            if (legal.empty()) break;
            Step chosen(*legal[(std::size_t)(i * 3 + 1) % legal.size()]);
            Steps::instance().put(legal);
            double dummy = 0.0;
            env.moveForward(&chosen, dummy);
        }

        Chess::setPositionalEvalEnabled(true);
        const double on = env.evaluatePositional();
        Chess::setPositionalEvalEnabled(false);
        const double off = env.evaluatePositional();
        const double plain = env.evaluate();
        Chess::setPositionalEvalEnabled(true);
        std::printf("  非对称局面: evaluatePositional(含局面项) = %+.4f,"
                    " evaluatePositional(关局面项) = %+.4f, evaluate()(只有材质+PST) = %+.4f,"
                    " 局面项贡献 = %+.4f\n", on, off, plain, on - off);
        check(std::fabs(on - off) > 1e-6, "局面价值项 (将安全/空间/机动性) 确实参与了评估");
        check(std::fabs(off - plain) < 1e-9, "关掉开关后 evaluatePositional() == evaluate()"
                                             " (AB 的叶子评估不受影响)");

        /* 代价: 局面项走的是"每手两次"的势能, 不进 AB 的叶子热路径 —— 两边都量 */
        {
            const int N = 20000;
            volatile double sink = 0.0;
            clock_t t0 = clock();
            for (int i = 0; i < N; i++) sink = sink + env.evaluate();
            const double plainMs = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;
            t0 = clock();
            for (int i = 0; i < N; i++) sink = sink + env.evaluatePositional();
            const double posMs = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;
            std::printf("  evaluate() x %d = %.3f us/次 (AB 叶子, 未变);"
                        " evaluatePositional() = %.3f us/次 (势能 Φ, 每手 2 次) -> %.2fx\n",
                        N, 1000.0 * plainMs / N, 1000.0 * posMs / N,
                        plainMs > 0.0 ? posMs / plainMs : 0.0);
        }
    }

    /* ---- (c) PBRS 平移性: shaped_return_0 == unshaped_return_0 + Φ(s_0) ---- */
    {
        env.reset();
        env.sideToMove = Stone::COLOR_RED;
        const float gamma = 0.99f;
        const float phiInit = potentialReward(
            (float)((env.sideToMove == Stone::COLOR_BLACK) ? env.evaluate() : -env.evaluate()));

        std::vector<RL::Step> traj;
        for (int i = 0; i < 5; i++) {
            std::vector<Step *> legal;
            env.sample(env.sideToMove, legal);
            if (legal.empty()) break;
            Step chosen(*legal[(std::size_t)i % legal.size()]);
            Steps::instance().put(legal);

            const float base = probeReward(env, chosen, env.sideToMove);
            double dummy = 0.0;
            env.moveForward(&chosen, dummy);
            const float phiAfter = potentialReward(
                (float)((env.sideToMove == Stone::COLOR_BLACK) ? env.evaluate() : -env.evaluate()));

            RL::Tensor oneHot(PPOMCTSAgent::ACTION_DIM, 1);
            oneHot.fill(0.0f);
            oneHot[0] = 1.0f;   /* 这里只关心数值, 策略目标不影响回报 */
            traj.emplace_back(RL::Tensor(PPOMCTSAgent::STATE_DIM, 1), oneHot, base);
            traj.back().potential = phiAfter;
        }

        if (traj.size() >= 2) {
            /* 未塑形 */
            std::vector<float> raw(traj.size(), 0.0f);
            for (std::size_t i = 0; i < traj.size(); i++) raw[i] = traj[i].reward;
            RL::PPO ppo(PPOMCTSAgent::STATE_DIM, 8, PPOMCTSAgent::ACTION_DIM, 8, 0.1f, false);
            const std::vector<float> unshaped = ppo.discountedReturnsFromRewards(raw, 0.0f);

            /* 塑形 (与 applyPotentialShaping 同一公式) */
            std::vector<float> shaped = raw;
            float phiBefore = phiInit;
            for (std::size_t i = 0; i < traj.size(); i++) {
                shaped[i] = shapedStepReward(shaped[i], phiBefore, traj[i].potential, gamma);
                phiBefore = traj[i].potential;
            }
            const std::vector<float> sh = ppo.discountedReturnsFromRewards(shaped, 0.0f);

            /*
               边界项: PBRS 要求终局常量也平移 —— finalOutcome' = -Φ(落子后局面)。
               不带上它, "塑形 - 不塑形" 就不等于 Φ(s_0) (第一版就是这样差了一个
               -Φ(s_n))。这里按生产代码 (commitEpisode / exploreAndTrain) 的写法
               把边界也平移过去, 于是差值应当**精确等于 Φ(s_0)**。
            */
            const float phiFinal = traj.back().potential;
            const std::vector<float> shShifted =
                ppo.discountedReturnsFromRewards(shaped, -phiFinal);

            const double diff = (double)shShifted[0] - (double)unshaped[0];
            std::printf("  PBRS 平移性: 未塑形 return[0]=%.5f, 塑形(含边界平移) return[0]=%.5f,"
                        " 差=%.5f, Φ(s_0)=%.5f\n",
                        unshaped[0], shShifted[0], diff, phiInit);
            std::printf("  (未做边界平移时差是 %.5f, 即少了 -Φ(s_n)=%+.5f)\n",
                        (double)sh[0] - (double)unshaped[0], -(double)phiFinal);
            check(std::fabs(diff - (double)phiInit) < 1e-4,
                  "塑形 = 把价值目标整体平移 Φ(s_0) (PBRS 的定义, 含边界项)");
        }
    }
}

/* ================================================================
 *  [8] Phase 6: 终局口径统一 / α 退火钩子 / 材质去重账 / 威胁项
 * ================================================================ */
void section8(Chess &env)
{
    std::printf("\n[8] Phase 6: 终局统一 / α / 材质口径 / 威胁项\n");

    /* ---- (a) 终局判定: getResult() 覆盖 isGameOver() 覆盖不到的情形 ---- */
    {
        std::printf("  outcomeForMover 映射: 红胜给红方=%+.1f 给黑方=%+.1f; 和棋=%+.1f;"
                    " 未终局=%+.1f\n",
                    outcomeForMover(Chess::RESULT_RED_WIN, Stone::COLOR_RED),
                    outcomeForMover(Chess::RESULT_RED_WIN, Stone::COLOR_BLACK),
                    outcomeForMover(Chess::RESULT_DRAW, Stone::COLOR_RED),
                    outcomeForMover(Chess::RESULT_ONGOING, Stone::COLOR_RED));
        check(outcomeForMover(Chess::RESULT_RED_WIN, Stone::COLOR_RED) > 0.0f
                  && outcomeForMover(Chess::RESULT_RED_WIN, Stone::COLOR_BLACK) < 0.0f,
              "outcomeForMover: 胜者拿正、负者拿负");
        check(outcomeForMover(Chess::RESULT_DRAW, Stone::COLOR_RED) == 0.0f,
              "outcomeForMover: 和棋为 0");

        /*
           判和这一类最能说明问题: 60 回合无吃子时 getResult() 报和棋 (DRAW), 而
           isGameOver() 依然报"没结束" (NONE) —— rollout 里用后者就等于"这局还没完",
           于是一路走到截断、目标给 0。这就是 Phase 6 要统一的差别。
        */
        env.reset();
        env.halfMoveClock = 120;
        const int gr = env.getResult(env.sideToMove);
        const int go = env.isGameOver();
        std::printf("  60 回合无吃子: getResult=%d (DRAW=%d), isGameOver=%d (NONE=%d)\n",
                    gr, (int)Chess::RESULT_DRAW, go, (int)Stone::COLOR_NONE);
        check(gr == Chess::RESULT_DRAW && go == Stone::COLOR_NONE,
              "getResult() 认出判和, 而 isGameOver() 认不出 —— 这就是终局口径统一的必要性");
        env.halfMoveClock = 0;
    }

    /* ---- (b) α 系数: α=0 等价于不塑形 ---- */
    {
        Chess e2;
        e2.reset();
        e2.sideToMove = Stone::COLOR_RED;
        PPOMCTSAgent ag(e2, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        ag.potentialShaping = true;
        ag.shapingAlpha = 0.0f;

        std::vector<RL::Step> traj;
        for (int i = 0; i < 3; i++) {
            RL::Tensor st(PPOMCTSAgent::STATE_DIM, 1);
            st.fill(0.0f);
            RL::Tensor act(PPOMCTSAgent::ACTION_DIM, 1);
            act.fill(0.0f);
            act[0] = 1.0f;
            traj.emplace_back(st, act, 0.25f);
            traj.back().potential = 0.5f;   /* 故意给一个非零势能 */
        }
        ag.applyPotentialShaping(traj);
        bool unchanged = true;
        for (std::size_t i = 0; i < traj.size(); i++) {
            if (std::fabs(traj[i].reward - 0.25f) > 1e-9f) unchanged = false;
        }
        check(unchanged, "α=0 时塑形是恒等变换 (退火到 0 == 无塑形)");
    }

    /* ---- (c) 材质去重账: 关掉显式材质奖励后只剩每步代价 ---- */
    {
        Chess e3;
        e3.reset();
        e3.sideToMove = Stone::COLOR_RED;
        PPOMCTSAgent ag(e3, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, false);
        std::vector<Step *> legal;
        e3.sample(Stone::COLOR_RED, legal);
        Step cap;
        cap.valid = false;
        for (std::size_t i = 0; i < legal.size(); i++) {
            if (legal[i]->nextId != Stone::ID_NONE) { cap = *legal[i]; break; }
        }
        Steps::instance().put(legal);
        if (cap.valid) {
            ag.materialRewardEnabled = true;
            const float withMat = ag.computeReward(cap, Stone::COLOR_RED);
            ag.materialRewardEnabled = false;
            const float withoutMat = ag.computeReward(cap, Stone::COLOR_RED);
            std::printf("  吃子奖励: 显式材质开=%.4f, 关=%.4f (每步代价=%.4f)\n",
                        (double)withMat, (double)withoutMat, (double)REWARD_STEP_COST);
            check(withMat > withoutMat, "显式材质奖励可开关 (A/B 用)");
            check(std::fabs(withoutMat - REWARD_STEP_COST) < 1e-9f,
                  "关掉后只剩每步代价 —— 材质完全交给势能 Φ");
        }
    }

    /* ---- (d) 威胁项: 悬子与多重攻击进了 evaluatePositional, 但没进 evaluate() ---- */
    {
        Chess e4;
        e4.reset();
        e4.sideToMove = Stone::COLOR_RED;
        /* 走几步造出非对称局面 */
        for (int i = 0; i < 6; i++) {
            std::vector<Step *> legal;
            e4.sample(e4.sideToMove, legal);
            if (legal.empty()) break;
            Step s(*legal[(std::size_t)(i * 2 + 1) % legal.size()]);
            Steps::instance().put(legal);
            double d = 0.0;
            e4.moveForward(&s, d);
        }
        Chess::setPositionalEvalEnabled(true);
        const double pos = e4.evaluatePositional();
        const double plain = e4.evaluate();
        const double abCost = 0.0; (void)abCost;
        std::printf("  局面价值: evaluatePositional=%.4f, evaluate(AB 叶子)=%.4f,"
                    " 局面项(含悬子/多重攻击)=%+.4f\n", pos, plain, pos - plain);
        check(std::fabs(pos - plain) > 1e-6,
              "威胁项 (悬子/多重攻击) 已计入 evaluatePositional()");
    }
}

/* ================================================================
 *  [9] §T3 终局值稠密化 (fan backward / 和棋稠密化) 的解析闸门
 * ================================================================
 *  [2026-12-18] 两个新系数 (`drawDenseScale` / `fanBackwardScale`, 默认 0) 都乘
 *  `finalScoreLastMover = −Φ(s_end+1)`, 落在 `commitEpisode` 里。这里用**一条手工造的
 *  1 步轨迹**把整条公式算到底 —— 不只断言"变了", 而是断言"变成了解析值":
 *
 *     reward_0        = 0 + 0 + γ·p                       (势能塑形, Φ_init=0)
 *     和棋 + drawDenseScale=d : finalOutcome = −d·p,  回报 = −γ·d·p
 *     胜/负 + fanBackwardScale=f: finalOutcome = ±1 − f·p, 回报 = γ·(±1 − f·p)
 *
 *  为什么值得这么细: "视角差一个负号"在这条链路上**不会报错**, 只会把
 *  "我优势但和棋"学成"该庆幸"。解析闸门是唯一能立刻看出符号反了的东西。
 * ================================================================ */
void section9(Chess &env)
{
    using A = PPOMCTSAgent;
    std::printf("\n[9] 终局值稠密化 (fan backward / 和棋稠密化) 的解析闸门\n");
    env.reset();
    const int a0 = 10 * 90 + 30;
    const int a1 = 12 * 90 + 40;

    /* 一条 1 步轨迹, 落子后势能 p = −0.6 (对手视角 ⇒ 最后走子方领先 0.6) */
    const float p = -0.6f;

    /* 返回 commitEpisode 后最后一个样本的 valueTarget (= returns[0]) */
    auto oneStepReturn = [&](bool isDraw, float drawScale, float fanScale) {
        A agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                RL::PPO::Backbone::MlpExperts);
        agent.replayBatchSize = 0;      /* 只入池, 不学习 */
        agent.ppo.clearReplay();
        agent.drawDenseScale = drawScale;
        agent.fanBackwardScale = fanScale;
        agent.mirrorAugment = false;
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        agent.encodeState(state);
        RL::Tensor target(A::ACTION_DIM, 1);
        target.fill(0.0f);
        target[a0] = 0.7f;
        target[a1] = 0.3f;
        std::vector<RL::Step> traj;
        traj.emplace_back(state, target, 0.0f);
        traj.back().potential = p;
        agent.commitEpisode(traj, isDraw ? 0.0f : 1.0f, nullptr, 0.0f, false,
                            /*outcomeAlreadyShaped*/ false, /*terminalIsDraw*/ isDraw);
        if (agent.ppo.replaySize() == 0) { return 1.0e30f; }
        return agent.ppo.replay.back().valueTarget;
    };

    const float gamma = 0.99f;
    const float baseDraw = oneStepReturn(true, 0.0f, 0.0f);
    const float baseWin  = oneStepReturn(false, 0.0f, 0.0f);
    std::printf("  基线 (两个系数 0): 和棋回报 %+.6f, 胜局回报 %+.6f\n",
                (double)baseDraw, (double)baseWin);
    check(std::fabs((double)baseDraw) < 1e-6,
          "默认 (全 0): 和棋的折现回报**恰好**为 0 (势能塑形自己相消)");
    check(std::fabs((double)baseWin - (double)gamma) < 1e-5,
          "默认 (全 0): 胜局回报 == γ·(+1) (与改动前同一个数)");

    const float d = 0.5f;
    const float drawDense = oneStepReturn(true, d, 0.0f);
    const float wantDrawDense = -gamma * d * p;      /* = +0.297 */
    std::printf("  和棋稠密化 d=%.2f: 回报 %+.6f (解析值 %+.6f)\n",
                (double)d, (double)drawDense, (double)wantDrawDense);
    check(std::fabs((double)drawDense - (double)wantDrawDense) < 1e-5,
          "和棋稠密化: 回报 == −γ·d·Φ(s_end+1) (优势守和 ⇒ 正回报, 符号与推导一致)");

    const float f = 0.4f;
    const float fanWin = oneStepReturn(false, 0.0f, f);
    const float wantFanWin = gamma * (1.0f - f * p);  /* = 0.99*(1+0.24) */
    std::printf("  fan backward f=%.2f: 胜局回报 %+.6f (解析值 %+.6f)\n",
                (double)f, (double)fanWin, (double)wantFanWin);
    check(std::fabs((double)fanWin - (double)wantFanWin) < 1e-5,
          "fan backward: 胜局回报 == γ·(1 − f·Φ(s_end+1)) (赢得越彻底 ⇒ 目标越大)");

    /* 两个系数同时开: 和棋那一支只吃 drawDense, 胜局那一支只吃 fanBack */
    const float both = oneStepReturn(true, d, f);
    check(std::fabs((double)both - (double)wantDrawDense) < 1e-5,
          "fan backward 不影响和棋分支 (和棋只吃 drawDenseScale)");

    /* 截断局自举 (outcomeAlreadyShaped=true) 不吃 fan backward: 否则价值会算两遍 */
    {
        A agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                RL::PPO::Backbone::MlpExperts);
        agent.replayBatchSize = 0;
        agent.ppo.clearReplay();
        agent.fanBackwardScale = 0.4f;
        agent.mirrorAugment = false;
        RL::Tensor state(A::STATE_DIM, 1);
        state.fill(0.0f);
        agent.encodeState(state);
        RL::Tensor target(A::ACTION_DIM, 1);
        target.fill(0.0f);
        target[a0] = 1.0f;
        std::vector<RL::Step> traj;
        traj.emplace_back(state, target, 0.0f);
        traj.back().potential = p;
        /* outcomeAlreadyShaped=true = 截断局自举 (±V): 不许再加"终局看起来多好" */
        agent.commitEpisode(traj, 0.5f, nullptr, 0.0f, false, true, false);
        const float boot = (agent.ppo.replaySize() > 0)
                               ? agent.ppo.replay.back().valueTarget : 1.0e30f;
        const float wantBoot = gamma * (p + 0.5f);   /* 势能项 γ·p + γ·自举值 (不减边界项) */
        std::printf("  截断局自举 + fan f=0.40: 回报 %+.6f (解析值 %+.6f)\n",
                    (double)boot, (double)wantBoot);
        check(std::fabs((double)boot - (double)wantBoot) < 1e-5,
              "截断局自举**不吃** fan backward (自举局上再加终局分 = 把价值算两遍)");
    }

    /* ================================================================
     *  [2026-12-19 §T4] **Φ 残余分解** 的解析闸门
     * ================================================================
     *  `residualValueTarget=true` 时 `commitEpisode` **跳过势能塑形与边界项**
     *  ⇒ 价值目标 = 未塑形的折现回报。1 步轨迹、raw reward=0、potential=p 的解析值:
     *     reward_0 = 0           (没有塑形项)
     *     returns[0] = γ·finalOutcome   (没有 Φ 边界)
     *  对照（默认开塑形）是 `returns[0] = γ·(finalOutcome − p)`（见上面 baseWin 的推导）。
     * ================================================================ */
    {
        auto oneStepReturnResidual = [&](bool isDraw, float outcome) {
            A agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                    RL::PPO::Backbone::MlpExperts);
            agent.replayBatchSize = 0;
            agent.ppo.clearReplay();
            agent.mirrorAugment = false;
            agent.residualValueTarget = true;    /* [§T4] */
            RL::Tensor state(A::STATE_DIM, 1);
            state.fill(0.0f);
            agent.encodeState(state);
            RL::Tensor target(A::ACTION_DIM, 1);
            target.fill(0.0f);
            target[a0] = 0.7f;
            target[a1] = 0.3f;
            std::vector<RL::Step> traj;
            traj.emplace_back(state, target, 0.0f);
            traj.back().potential = p;
            agent.commitEpisode(traj, outcome, nullptr, 0.0f, false,
                                /*outcomeAlreadyShaped*/ false,
                                /*terminalIsDraw*/ isDraw);
            if (agent.ppo.replaySize() == 0) { return 1.0e30f; }
            return agent.ppo.replay.back().valueTarget;
        };
        const float winRes = oneStepReturnResidual(false, 1.0f);
        const float drawRes = oneStepReturnResidual(true, 0.0f);
        std::printf("  残余分解 (§T4): 胜局回报 %+.6f (解析 γ·1 = %+.6f), 和棋 %+.6f (解析 0)\n",
                    (double)winRes, (double)gamma, (double)drawRes);
        check(std::fabs((double)winRes - (double)gamma) < 1e-5,
              "[§T4] 残余分解: 胜局回报 == γ·finalOutcome (没有 Φ 边界项)");
        check(std::fabs((double)drawRes) < 1e-6,
              "[§T4] 残余分解: 和棋回报 == 0 (没有塑形项)");
        /*
           与默认口径必须**不同** —— 但注意：PBRS 在一条轨迹上是**望远镜求和**
           （`G′ = G + αΦ(s_0)`），所以差别只在 **Φ(s_0) ≠ 0** 时才看得见。
           这里就把 `m_phiInit` 设成 0.5（真实对局里它 = `potentialOf(走子方)`，一般非零），
           于是两条路之差**解析地**等于 Φ(s_0)：这正是残余分解的定义 `V′ = V + αΦ`。
        */
        {
            auto twoStep = [&](bool residual) {
                A agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                        RL::PPO::Backbone::MlpExperts);
                agent.replayBatchSize = 0;
                agent.ppo.clearReplay();
                agent.mirrorAugment = false;
                agent.residualValueTarget = residual;
                agent.m_phiInit = 0.50f;      /* Φ(s_0) ≠ 0 ⇒ 两条路才分得开 */
                RL::Tensor state(A::STATE_DIM, 1);
                state.fill(0.0f);
                agent.encodeState(state);
                RL::Tensor target(A::ACTION_DIM, 1);
                target.fill(0.0f);
                target[a0] = 1.0f;
                std::vector<RL::Step> traj;
                traj.emplace_back(state, target, 0.0f);
                traj.back().potential = 0.30f;
                traj.emplace_back(state, target, 0.0f);
                traj.back().potential = -0.60f;
                agent.commitEpisode(traj, 1.0f, nullptr, 0.0f, false,
                                    /*outcomeAlreadyShaped*/ false,
                                    /*terminalIsDraw*/ false);
                if (agent.ppo.replaySize() == 0) { return 1.0e30f; }
                return agent.ppo.replay.front().valueTarget;   /* returns[0] */
            };
            const float d0 = twoStep(false);
            const float d1 = twoStep(true);
            const double diff = (double)d0 - (double)d1;
            std::printf("  2 步轨迹 returns[0]: 默认(塑形开) %+.6f vs 残余分解 %+.6f "
                        "| 差 %+.6f (解析 Φ(s_0) = +0.5)\n",
                        (double)d0, (double)d1, diff);
            check(std::fabs(diff - 0.5) < 1e-4,
                  "[§T4] 残余分解与默认口径之差 == Φ(s_0) (即 V′ = V + αΦ 这条恒等式)");
        }

        /* 推理合成: leafHandAdd>0 ⇒ blendHandEval 走**加性** V + add·tanh(v/K) */
        {
            /*
               需要一个**评估非零**的局面 (初始局面 evaluatePositional ≈ 0 ⇒ hand = 0,
               验不出加性里的那一项): 把对方一个兵标成"不在场" —— 直接改 alive 是
               `Stone` 的既定用法 (评估按 alive 遍历), 不会动棋盘规则。
            */
            Chess pos;
            pos.reset();
            for (int i = 0; i < 32; i++) {
                Stone *s = pos.stones[i];
                if (s != nullptr && s->alive && s->color == Stone::COLOR_BLACK &&
                    s->type != Stone::TYPE_JIANG) {
                    s->alive = false;
                    break;
                }
            }
            A agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                    RL::PPO::Backbone::MlpExperts);
            agent.chess = pos;
            agent.leafHandBlend = 1.0f;
            agent.leafHandK = 2.0f;
            agent.leafHandPositional = true;
            const double vNet = 0.25;
            const double vSide = (pos.sideToMove == Stone::COLOR_BLACK ? 1.0 : -1.0) *
                                 pos.evaluatePositional();
            const double hand = std::tanh(vSide / 2.0);
            std::printf("  位置评估 vSide=%+.4f ⇒ hand=%.6f (必须非零才能验加性项)\n",
                        vSide, hand);
            check(std::fabs(hand) > 1e-6, "构造出来的局面评估非零 (否则下面的加性检查是空测)");
            agent.leafHandAdd = 0.0f;
            const double blend = agent.blendHandEval(vNet);   /* 凸组合 b=1 ⇒ 只剩 hand */
            agent.leafHandAdd = 1.0f;
            const double add1 = agent.blendHandEval(vNet);
            const double want1 = vNet + 1.0 * hand;
            std::printf("  blendHandEval: 凸组合(b=1) %+.6f | 加性(add=1) %+.6f "
                        "(解析 %+.6f)\n", blend, add1, want1);
            check(std::fabs(blend - hand) < 1e-9,
                  "leafHandAdd=0 时仍是原来的凸组合 (b=1 ⇒ 只剩手工评估)");
            check(std::fabs(add1 - want1) < 1e-9,
                  "[§T4] leafHandAdd=1 ⇒ V_nn + tanh(v_hand/K) (加性合成)");
            check(!agent.leafHandOnly(),
                  "[§T4] 加性模式下 leafHandOnly() 为假 (需要 critic 的 V)");
        }
    }

    /* ================= [10] 叶子静态搜索 (quiescence, Q1) ================= */
    std::printf("\n[10] 叶子静态搜索 (Q1: 叶子只搜吃子, 默认关)\n");
    {
        Chess pos;
        pos.reset();
        /* withGrad=false: 本节的断言不需要梯度 (与别的节同一省法) */
        PPOMCTSAgent agent(pos, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);
        agent.leafHandBlend = 1.0f;
        agent.leafHandPositional = true;
        agent.leafQuiesce = 0;
        /* --- ① 默认关: 与改动前逐位相同 (tanh(v/K)) --- */
        {
            const double vSide = (pos.sideToMove == Stone::COLOR_BLACK ? 1.0 : -1.0) *
                                 pos.evaluatePositional();
            const double want = std::tanh(vSide / 2.0);
            const double got = agent.blendHandEval(0.0);
            std::printf("  默认 (quiesce=0): %+.9f (解析 %+.9f)\n", got, want);
            check(std::fabs(got - want) < 1e-12,
                  "[Q1] leafQuiesce=0 时叶子值仍是 tanh(v_hand/K) (默认路径逐位不变)");
        }
        /*
           在随机中局里找两类局面（确定性 RNG ⇒ 每次跑同一批）:
             * `free`  : 走子方有一个**吃子不被回吃**的着法 (净赚 ≥ 0.3) ⇒ quiesce 必须比静态更大;
             * 全部样本: quiesce **不能比静态更小** (stand-pat 的性质: q = max(stand, 吃子))。
        */
        int nPos = 0, nFree = 0, nQuiesceBigger = 0, nQuiesceSmaller = 0;
        double worstDrop = 0.0, bestRiseOnFree = 0.0;
        RL::Random::setSeed(20261220u);
        auto pieceVal = [](int type) -> double {
            switch (type) {
            case Stone::TYPE_JIANG: return 0.0;
            case Stone::TYPE_CHE:   return 0.5;
            case Stone::TYPE_MA:    return 0.3;
            case Stone::TYPE_PAO:   return 0.3;
            case Stone::TYPE_SHI:   return 0.2;
            case Stone::TYPE_XIANG: return 0.2;
            case Stone::TYPE_BING:  return 0.1;
            default:                return 0.1;
            }
        };
        for (int walk = 0; walk < 400 && nPos < 400; walk++) {
            pos.reset();
            const int plies = 8 + (walk % 17);
            double rw = 0.0;
            bool okWalk = true;
            for (int k = 0; k < plies; k++) {
                std::vector<Step *> legal;
                pos.sample(pos.sideToMove, legal);
                if (legal.empty()) { okWalk = false; break; }
                Step *pick = legal[(std::size_t)(RL::Random::generator() % legal.size())];
                pos.moveForward(pick, rw);
            }
            if (!okWalk || pos.getResult(pos.sideToMove) != Chess::RESULT_ONGOING) { continue; }
            nPos++;

            agent.leafQuiesce = 0;
            const double q0 = agent.blendHandEval(0.0);
            agent.leafQuiesce = 1;
            const double q1 = agent.blendHandEval(0.0);

            /* 这个局面有没有"白吃的吃子"？(走子方视角的净赚, 只看一层) */
            double bestFree = 0.0;
            {
                const int me = pos.sideToMove;
                const int opp = (me == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
                std::vector<Step *> legal;
                pos.sample(me, legal);
                std::vector<Step *> caps;
                for (Step *s : legal) { if (s->nextId != Stone::ID_NONE) { caps.push_back(s); } }
                for (Step *s : caps) {
                    const double gain = pieceVal(pos.stones[s->nextId]->type);
                    double rw2 = 0.0;
                    pos.moveForward(s, rw2);
                    double oppBest = 0.0;
                    std::vector<Step *> reply;
                    pos.sample(opp, reply);
                    for (Step *r : reply) {
                        if (r->nextId != Stone::ID_NONE) {
                            oppBest = std::max(oppBest, pieceVal(pos.stones[r->nextId]->type));
                        }
                    }
                    pos.moveBack(s, rw2);
                    bestFree = std::max(bestFree, gain - oppBest);
                }
            }
            if (bestFree >= 0.3) {
                nFree++;
                bestRiseOnFree = std::max(bestRiseOnFree, q1 - q0);
                check(q1 > q0 + 1e-6, "[Q1] 有'吃子不被回吃'的局面: quiesce 严格大于静态叶子");
            }
            if (q1 > q0 + 1e-9) { nQuiesceBigger++; }
            if (q1 < q0 - 1e-9) { nQuiesceSmaller++; worstDrop = std::min(worstDrop, q1 - q0); }
        }
        std::printf("  随机中局 %d 个 (其中'白吃吃子' %d 个): quiesce>静态 %d | quiesce<静态 %d "
                    "(最差 %+.3e) | 白吃局最大抬升 %+.6f\n",
                    nPos, nFree, nQuiesceBigger, nQuiesceSmaller, worstDrop, bestRiseOnFree);
        check(nPos >= 100, "[Q1] 样本足够 (>= 100 个随机中局)");
        check(nFree >= 5, "[Q1] 样本里确实有'白吃吃子'的局面 (否则上面那条是空测)");
        check(nQuiesceSmaller == 0,
              "[Q1] stand-pat 性质: quiesce 在任何局面都不低于静态叶子 (q = max(stand, 吃子))");
        agent.leafQuiesce = 0;
    }
    /*
       ================= [10b] Q1-b: 解耦 + 夹紧 (2026-12-21) =================
       两条都要证"**真的起作用**"（空测是最容易发生的事）+ "**边界在哪里**"：
         * 夹紧 cap=0.5 ⇒ 叶子值不超过 tanh((stand + 0.5) / K)（解析上界），且仍 ≥ 静态叶子；
         * 解耦 ⇒ 至少在某些局面换掉值（吃子搜索内部改用材质+PST）。
    */
    std::printf("\n[10b] Q1-b 静态搜索的两个修正 (解耦 / 夹紧)\n");
    {
        Chess pos2;
        pos2.reset();
        PPOMCTSAgent agent(pos2, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, false);
        agent.leafHandBlend = 1.0f;
        agent.leafHandPositional = true;
        agent.leafQuiesce = 1;
        int n2 = 0, nCappedLower = 0, nDecoupDiff = 0, nBelowStand = 0;
        double worstOverCap = 0.0;
        RL::Random::setSeed(20261221u);
        for (int walk = 0; walk < 200 && n2 < 120; walk++) {
            pos2.reset();
            const int plies = 8 + (walk % 13);
            double rw = 0.0;
            bool okWalk = true;
            for (int k = 0; k < plies; k++) {
                std::vector<Step *> legal;
                pos2.sample(pos2.sideToMove, legal);
                if (legal.empty()) { okWalk = false; break; }
                Step *pick = legal[(std::size_t)(RL::Random::generator() % legal.size())];
                pos2.moveForward(pick, rw);
            }
            if (!okWalk || pos2.getResult(pos2.sideToMove) != Chess::RESULT_ONGOING) { continue; }
            n2++;

            agent.leafQuiesce = 0;
            agent.leafQuiesceDecoupled = false;
            agent.leafQuiesceCap = 0.0f;
            const double q0 = agent.blendHandEval(0.0);
            agent.leafQuiesce = 1;
            const double q1 = agent.blendHandEval(0.0);          /* Q1 原样 */
            agent.leafQuiesceCap = 0.5f;
            const double qc = agent.blendHandEval(0.0);          /* 夹紧 */
            agent.leafQuiesceCap = 0.0f;
            agent.leafQuiesceDecoupled = true;
            const double qd = agent.blendHandEval(0.0);          /* 解耦 */

            const double stand = agent.quiesceStandScore(pos2.sideToMove, true);
            const double k = (double)agent.leafHandK;
            const double capBound = std::tanh((stand + 0.5) / k);
            worstOverCap = std::max(worstOverCap, qc - capBound);
            if (qc < q1 - 1e-12) { nCappedLower++; }
            if (std::fabs(qd - q1) > 1e-9) { nDecoupDiff++; }
            if (qc < q0 - 1e-12) { nBelowStand++; }
        }
        std::printf("  %d 个局面 | 夹紧超出解析上界的最大值 = %+.3e | 夹紧真压低了 %d 个 | "
                    "解耦真换了值 %d 个 | 夹紧后掉到静态之下的 %d 个\n",
                    n2, worstOverCap, nCappedLower, nDecoupDiff, nBelowStand);
        check(n2 >= 60, "[Q1-b] 样本足够 (>= 60 个局面)");
        check(worstOverCap <= 1e-12,
              "[Q1-b] 夹紧 cap=0.5 ⇒ 叶子值不超过 tanh((stand+0.5)/K)（解析上界）");
        check(nCappedLower >= 1, "[Q1-b] 夹紧至少在一个局面真的起作用 (否则是空测)");
        check(nDecoupDiff >= 1, "[Q1-b] 解耦至少在一个局面真的换了值 (否则是空测)");
        check(nBelowStand == 0, "[Q1-b] 夹紧后叶子值仍不低于静态叶子 (stand-pat 不变)");
        agent.leafQuiesce = 0;
        agent.leafQuiesceDecoupled = false;
        agent.leafQuiesceCap = 0.0f;
    }
}

} // namespace

int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
        const std::string v = (eq == std::string::npos) ? std::string() : a.substr(eq + 1);
        if (k == "--games")      { g_games = std::atoi(v.c_str()); }
        else if (k == "--sims")  { g_sims = std::atoi(v.c_str()); }
        else if (k == "--moves") { g_moves = std::atoi(v.c_str()); }
        else if (k == "--no-sparse") { g_sparse = false; }
        else { std::fprintf(stderr, "未知参数: %s\n", a.c_str()); return 2; }
    }

    std::printf("========================================================\n");
    std::printf("  奖励 / 学习目标 诊断 (Phase 0)\n");
    std::printf("========================================================\n");

    Chess env;
    section1And2(env);
    section3(env);
    section4And5(env);
    section6(env);
    section8(env);
    section9(env);

    std::printf("\n========================================================\n");
    std::printf("  %d 项检查, %d 项失败\n", g_checks, g_failed);
    std::printf("========================================================\n");
    return g_failed == 0 ? 0 : 1;
}
