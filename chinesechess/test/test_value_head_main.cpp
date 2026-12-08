/*
 * test_value_head_main.cpp — 价值头监督 (`PPO::valueGrad` / `valueApplyGradients`)
 * ============================================================================
 * 用户口径：「给价值头灌入训练目标」。
 *
 * 为什么需要一个**独立**测试 (而不是在 test_bc 里加两行):
 *   这一对入口的**全部价值**就是两条承诺, 而承诺只能用"一个字节都没动"来证明:
 *       ① 只动 critic   —— actor 的权重文件逐字节不变 (与 BC"只动 actor"互为镜像);
 *       ② 真的动了      —— critic 的权重**必须**变了 (训了却没生效比没训更糟)。
 *   再加上"它到底学没学到"的判断 (留出集 MSE / 同号率) 与三条边界:
 *       ③ 空批不调优化器 (否则 RMSProp 会在上一批的梯度上再走一步 = 静默重复更新);
 *       ④ 非有限目标被**丢弃并计数**, 不许污染权重 (NaN 目标会把整片权重写成 NaN);
 *       ⑤ 共享 trunk 口径下**不反到骨干** (反进去就等于偷偷改策略)。
 *
 * 读数口径 (与 train_dagger 的 [V1] 段同一套): 权重摘要一律走内核自己的 v2 序列化,
 * 再对文件字节做 FNV-1a —— 比"把权重加起来"敏感得多 (后者对正负相消不敏感)。
 *
 * 断言编号与条数会打印在末尾; 退出码 = 失败项数。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "abagent.h"
#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/ppo.h"
#include "rl/util.hpp"
#include "stone.h"

static int g_checks = 0;
static int g_failed = 0;
#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

/* ------------------------------------------------------------------
 *  权重摘要: 存一次盘 -> 文件字节 FNV-1a
 * ------------------------------------------------------------------ */
static unsigned long long fileDigest(const std::string &path)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) { return 0; }
    const std::streamoff size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::string data((std::size_t)size, '\0');
    f.read(&data[0], size);
    unsigned long long h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < data.size(); i++) {
        h ^= (unsigned char)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static unsigned long long netDigest(RL::Net &net, const std::string &path)
{
    if (net.save(path) != 0) {
        std::printf("  [WARN] netDigest: save 失败 (%s)\n", path.c_str());
        return 0;
    }
    return fileDigest(path);
}

/* 随机开局造局面 (与 test_bc 的 makePosition 同一做法, 便于对照) */
static void makePosition(int index, unsigned seed, Chess &out, int opening = 6)
{
    out.reset();
    out.sideToMove = Stone::COLOR_RED;
    std::mt19937 rng(seed + (unsigned)index * 7919u);
    for (int i = 0; i < opening; i++) {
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

/* 一个样本: 局面 + 价值目标 (走子方视角, [−1,1]) */
struct VSample {
    RL::Tensor state;
    float target = 0.0f;
};

/* 局面 -> 状态编码 (走**生产路径**: agent 自己那份棋盘 + 规范视角, 与 BC 的采样同一份) */
static void encodePosition(PPOMCTSAgent &agent, const Chess &pos, RL::Tensor &out)
{
    agent.chess = pos;
    out = RL::Tensor((std::size_t)PPOMCTSAgent::STATE_DIM, 1);
    agent.encodeState(out);          /* 视角 = pos.sideToMove (与 stepToActionIdx 同一口径) */
}

/* 用真实老师 (AB, 深度可调) 造一批带价值目标的样本 —— 与 train_dagger 的口径逐条一致:
   黑方视角 -> 走子方视角, 再除以 scale 夹到 ±1。 */
static std::vector<VSample> labelWithAB(PPOMCTSAgent &agent, int positions, int depth,
                                        unsigned seed, float scale, int &dropped)
{
    std::vector<VSample> out;
    dropped = 0;
    Chess envAb;
    envAb.reset();
    ABAgent ab(envAb, depth);
    for (int i = 0; i < positions; i++) {
        Chess pos;
        makePosition(i, seed, pos, 6);
        const int color = pos.sideToMove;
        envAb = pos;
        const Step mv = ab.getBestMove(color, depth);
        if (!mv.valid || !ab.getScoreValid()) { dropped++; continue; }
        const double persp = (color == Stone::COLOR_BLACK) ? ab.getLastScore() : -ab.getLastScore();
        const double raw = persp / (double)scale;
        VSample s;
        encodePosition(agent, pos, s.state);
        s.target = (float)std::max(-1.0, std::min(1.0, raw));
        out.push_back(std::move(s));
    }
    return out;
}

static double meanMSE(PPOMCTSAgent &agent, const std::vector<VSample> &s, std::size_t from,
                      std::size_t to, double *signPct = nullptr)
{
    double se = 0.0;
    long long n = 0;
    long long signN = 0;
    long long signHit = 0;
    for (std::size_t i = from; i < to && i < s.size(); i++) {
        const double v = (double)agent.ppo.value(s[i].state);
        const double e = v - (double)s[i].target;
        se += e * e;
        n++;
        if (std::fabs((double)s[i].target) >= 0.1) {
            signN++;
            if ((v > 0.0) == ((double)s[i].target > 0.0)) { signHit++; }
        }
    }
    if (signPct != nullptr) {
        *signPct = (signN > 0) ? 100.0 * (double)signHit / (double)signN : 0.0;
    }
    return (n > 0) ? se / (double)n : 0.0;
}
/* 跑一遍 valueEpochs x batch, 与 train_dagger 的批边界纪律一致 */
static void trainValue(PPOMCTSAgent &agent, const std::vector<VSample> &s, std::size_t to,
                       int epochs, int batch, float lr)
{
    for (int ep = 0; ep < epochs; ep++) {
        agent.ppo.resetMoeBatchStats();
        int inBatch = 0;
        for (std::size_t i = 0; i < to; i++) {
            agent.ppo.valueGrad(s[i].state, s[i].target);
            if (++inBatch >= batch) {
                agent.ppo.valueApplyGradients(lr);
                agent.ppo.resetMoeBatchStats();
                inBatch = 0;
            }
        }
        if (inBatch > 0) { agent.ppo.valueApplyGradients(lr); }
    }
}

/* ============================================================
 *  [1] 分离口径: 只动 critic, actor 逐字节不动
 * ============================================================ */
static void testSeparate()
{
    std::printf("\n[1] 分离口径 (MlpExperts): 只动 critic\n");

    Chess env;
    env.reset();
    /*
       ⚠ 种子必须在**建网之前**播: 权重初始化会消耗 `RL::Random` 流, 播在构造之后
         ⇒ 每次运行的初始权重都不一样, 学习类断言就会随机红 (本工程记过这条账)。
    */
    RL::Random::setSeed(20260101u);
    PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f,
                       /*withGrad=*/true, RL::PPO::Backbone::MlpExperts);

    int dropped = 0;
    std::vector<VSample> s = labelWithAB(agent, 24, /*depth=*/2, 424242u, 1.0f, dropped);
    CHECK(s.size() >= 12, "老师给出了足够多的价值样本 (≥12 条)");
    CHECK(dropped == 0, "AB d2 在随机开局上都给出了有效根分值 (dropped == 0)");
    std::printf("  样本 %zu 条 (老师丢弃 %d 条), 目标范围 |t| 最大 %.3f\n",
                s.size(), dropped, [&] {
                    double m = 0.0;
                    for (std::size_t i = 0; i < s.size(); i++) {
                        m = std::max(m, std::fabs((double)s[i].target));
                    }
                    return m;
                }());

    const std::size_t nHold = 6;
    const std::size_t nTrain = s.size() - nHold;

    /*
       ⚠ 读数的分工 (这条分界很重要, 它决定了断言写在哪一边):
         * **训练集**上的 MSE / 同号率 = "这条学习通路**通不通**" —— 断言写在这里;
         * **留出集**上的同一对数 = "泛化" —— 本测试**只报不断言**。
       为什么留出集不能断言: 这批样本只有 24 条 (留出 6 条), 而价值头的容量远大于此,
       18 条样本不足以谈泛化 (实测留出 MSE 会**上升**, 那是过拟合, 不是失败)。
       真泛化要靠 `train_dagger --value=1` 的 40 局 x 200 模拟规模去量。
    */
    double signTrainB = 0.0;
    double signHoldB = 0.0;
    const double mseTrainBefore = meanMSE(agent, s, 0, nTrain, &signTrainB);
    const double mseHoldBefore = meanMSE(agent, s, nTrain, s.size(), &signHoldB);
    const unsigned long long actorBefore = netDigest(agent.ppo.actorP, "_vh_tmp_actor_a");
    const unsigned long long criticBefore = netDigest(agent.ppo.critic, "_vh_tmp_critic_a");
    CHECK(actorBefore != 0, "actor 权重摘要取得 (存盘成功)");
    CHECK(criticBefore != 0, "critic 权重摘要取得 (存盘成功)");
    /* 未训练的 critic 上 lastLoss 必须是 NaN —— 这是"从没学过 critic"的既有口径 */
    CHECK(std::isnan(agent.ppo.lastLoss), "训之前 lastLoss 是 NaN (critic 从没被训练过)");

    /* ---- 训练 ---- */
    trainValue(agent, s, nTrain, /*epochs=*/16, /*batch=*/6, 0.004f);

    double signTrainA = 0.0;
    double signHoldA = 0.0;
    const double mseTrainAfter = meanMSE(agent, s, 0, nTrain, &signTrainA);
    const double mseHoldAfter = meanMSE(agent, s, nTrain, s.size(), &signHoldA);
    const unsigned long long actorAfter = netDigest(agent.ppo.actorP, "_vh_tmp_actor_b");
    const unsigned long long criticAfter = netDigest(agent.ppo.critic, "_vh_tmp_critic_b");

    std::printf("  训练集 (n=%zu): MSE %.6f -> %.6f | 同号率 %.1f%% -> %.1f%%\n",
                nTrain, mseTrainBefore, mseTrainAfter, signTrainB, signTrainA);
    std::printf("  留出集 (n=%zu): MSE %.6f -> %.6f | 同号率 %.1f%% -> %.1f%% "
                "(24 条样本上谈不上泛化, 只当读数看)\n",
                nHold, mseHoldBefore, mseHoldAfter, signHoldB, signHoldA);
    std::printf("  actor  摘要 %016llX -> %016llX\n", actorBefore, actorAfter);
    std::printf("  critic 摘要 %016llX -> %016llX\n", criticBefore, criticAfter);
    std::printf("  累计: valueSamples %lld, valueSteps %lld, lastLoss %.6f\n",
                agent.ppo.valueSamples, agent.ppo.valueSteps, agent.ppo.lastLoss);

    /* ---- 两条承诺 ---- */
    CHECK(actorBefore == actorAfter,
          "① valueGrad/valueApplyGradients **不碰 actor** (权重文件逐字节相同)");
    CHECK(criticBefore != criticAfter,
          "② critic **确实变了** (训了却没生效比没训更糟)");
    CHECK(agent.ppo.valueSteps > 0, "优化器确实被调用过 (valueSteps > 0)");
    CHECK(agent.ppo.valueSamples > 0, "确实有样本参与更新 (valueSamples > 0)");
    CHECK(agent.ppo.valueTargetSkips == 0, "没有非有限目标被丢弃 (valueTargetSkips == 0)");
    /* ---- 学没学到 (训练集 = 通路通不通) ---- */
    CHECK(mseTrainAfter < mseTrainBefore * 0.5,
          "训练集 MSE **减半以上** (学习通路是通的: 不是「权重动了但目标没进损失」)");
    CHECK(signTrainA >= 90.0,
          "训练集上 V 与目标的**同号率 ≥ 90%** (方向信息学到了 —— C2 复核读的就是方向)");
    CHECK(std::isfinite(agent.ppo.lastLoss) && agent.ppo.lastLoss >= 0.0,
          "lastLoss 变成有限非负数 (界面那条 critic 曲线终于有真数据了)");
    /*
       lastLoss 的口径核对: 它 = 该批样本更新**前**的 MSE 平均值。
       这里用"训练前后各算一次"的方式做一个上界检查 —— lastLoss 不可能小于训后 MSE
       太多 (最后一批更新后 MSE 只会更低)。真正的精确核对在 [2] 里 (单批单步)。
    */
    CHECK(agent.ppo.lastLoss >= 0.0 && agent.ppo.lastLoss < 10.0,
          "lastLoss 落在 [0,10) (不是 NaN/爆炸)");
}

/* ============================================================
 *  [2] lastLoss 的精确口径 + 空批不调优化器 + 非有限目标被丢弃
 * ============================================================ */
static void testBatchingEdges()
{
    std::printf("\n[2] 批边界/异常目标: lastLoss 口径, 空批, NaN 目标\n");

    Chess env;
    env.reset();
    RL::Random::setSeed(20260102u);   /* 建网之前 (见 [1] 的说明) */
    PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f,
                       /*withGrad=*/true, RL::PPO::Backbone::MlpExperts);

    /* 4 条样本, 目标常数 ⇒ 批 MSE 可以手算 */
    std::vector<VSample> s;
    for (int i = 0; i < 4; i++) {
        Chess pos;
        makePosition(i, 9090u, pos, 6);
        VSample v;
        encodePosition(agent, pos, v.state);
        v.target = 0.5f;
        s.push_back(std::move(v));
    }
    /* 更新前逐条算 MSE (在 valueGrad 之前, 网络状态与批内完全一致) */
    double se = 0.0;
    for (std::size_t i = 0; i < s.size(); i++) {
        const double e = (double)agent.ppo.value(s[i].state) - 0.5;
        se += e * e;
    }
    const double mseExpect = se / (double)s.size();

    /* ---- 空批: 什么都不做 ---- */
    const unsigned long long c0 = netDigest(agent.ppo.critic, "_vh_tmp_c2_a");
    const unsigned long long a0 = netDigest(agent.ppo.actorP, "_vh_tmp_a2_a");
    const long long steps0 = agent.ppo.valueSteps;
    agent.ppo.valueApplyGradients(0.004f);        /* 没有样本 */
    const unsigned long long c1 = netDigest(agent.ppo.critic, "_vh_tmp_c2_b");
    const unsigned long long a1 = netDigest(agent.ppo.actorP, "_vh_tmp_a2_b");
    CHECK(c0 == c1 && a0 == a1,
          "③ 空批调 valueApplyGradients **不让任何权重动** (critic/actor 摘要都不变)");
    CHECK(agent.ppo.valueSteps == steps0,
          "③ 空批不增加优化器步数 (不会在上一条样本的梯度上再走一步)");

    /* ---- 4 条 -> 一次更新: lastLoss 必须等于更新前的批平均 MSE ---- */
    agent.ppo.resetMoeBatchStats();
    for (std::size_t i = 0; i < s.size(); i++) {
        agent.ppo.valueGrad(s[i].state, s[i].target);
    }
    agent.ppo.valueApplyGradients(0.004f);
    std::printf("  lastLoss = %.8f, 更新前批平均 MSE = %.8f (差 %.2e)\n",
                agent.ppo.lastLoss, mseExpect, std::fabs(agent.ppo.lastLoss - mseExpect));
    CHECK(std::fabs(agent.ppo.lastLoss - mseExpect) < 1e-5,
          "lastLoss == 更新前的批平均 MSE (口径可手算复核)");

    /* ---- 非有限目标: 丢弃并计数, 权重不动, 不出现 NaN ---- */
    const unsigned long long c2 = netDigest(agent.ppo.critic, "_vh_tmp_c2_c");
    const long long skips0 = agent.ppo.valueTargetSkips;
    const long long samples0 = agent.ppo.valueSamples;
    agent.ppo.resetMoeBatchStats();
    agent.ppo.valueGrad(s[0].state, std::numeric_limits<float>::quiet_NaN());
    agent.ppo.valueGrad(s[1].state, std::numeric_limits<float>::infinity());
    agent.ppo.valueApplyGradients(0.004f);
    const unsigned long long c3 = netDigest(agent.ppo.critic, "_vh_tmp_c2_d");
    CHECK(agent.ppo.valueTargetSkips - skips0 == 2,
          "④ 两个非有限目标被**丢弃并计数** (valueTargetSkips += 2)");
    CHECK(agent.ppo.valueSamples == samples0,
          "④ 被丢弃的目标不计入 valueSamples (没参与更新)");
    CHECK(c2 == c3,
          "④ 全是被丢弃的样本时权重一个字节都没动 (NaN 没有污染价值头)");
}

/* ============================================================
 *  [3] 共享 trunk 口径: 只反到价值头, **不反到骨干**
 * ============================================================ */
static void testSharedTrunk()
{
    std::printf("\n[3] 共享 trunk 口径: 只动价值头 (骨干 = actor 的一半, 不许碰)\n");

    Chess env;
    env.reset();
    /*
       与 bench_agent_arena 的构造逐参数对齐 (E=2 / K=1 / 只换最后一层):
       小配置是为了让这个测试保持在秒级。
    */
    RL::Random::setSeed(20260103u);   /* 建网之前 (见 [1] 的说明) */
    PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f,
                       /*withGrad=*/true, RL::PPO::Backbone::SeqTokenMoeShared,
                       /*convBlocks=*/0, /*convCoordPlanes=*/true,
                       /*seqTokDim=*/0, /*seqAdaptive=*/true,
                       /*tokE=*/2, /*tokK=*/1, /*tokLastOnly=*/true, /*tokAuxCoef=*/0.0f,
                       /*hierPolicy=*/false, /*thinkingHead=*/false);
    CHECK(agent.ppo.hasSharedTrunk(), "共享口径已建立 (hasSharedTrunk)");

    std::vector<VSample> s;
    for (int i = 0; i < 6; i++) {
        Chess pos;
        makePosition(i, 5150u, pos, 6);
        VSample v;
        encodePosition(agent, pos, v.state);
        v.target = 0.25f;
        s.push_back(std::move(v));
    }

    /* actor 视图 = trunk + policyHead (+from/think): 它一个字节都不许动 */
    RL::Net actorViewBefore = agent.ppo.sharedTrunk()->actorView();
    const unsigned long long actorBefore = netDigest(actorViewBefore, "_vh_tmp_sa_a");
    CHECK(agent.ppo.sharedTrunk()->saveValue("_vh_tmp_sv_a") == 0, "价值头权重存盘成功");
    const unsigned long long valueBefore = fileDigest("_vh_tmp_sv_a");
    CHECK(actorBefore != 0 && valueBefore != 0, "共享口径的两份摘要都取得");

    const double mseBefore = meanMSE(agent, s, 0, s.size());
    trainValue(agent, s, s.size(), /*epochs=*/8, /*batch=*/3, 0.004f);
    const double mseAfter = meanMSE(agent, s, 0, s.size());

    RL::Net actorViewAfter = agent.ppo.sharedTrunk()->actorView();
    const unsigned long long actorAfter = netDigest(actorViewAfter, "_vh_tmp_sa_b");
    CHECK(agent.ppo.sharedTrunk()->saveValue("_vh_tmp_sv_b") == 0, "价值头权重再次存盘成功");
    const unsigned long long valueAfter = fileDigest("_vh_tmp_sv_b");

    std::printf("  训练集 MSE %.6f -> %.6f | actor 视图 %016llX -> %016llX | "
                "价值头 %016llX -> %016llX\n",
                mseBefore, mseAfter, actorBefore, actorAfter, valueBefore, valueAfter);
    CHECK(actorBefore == actorAfter,
          "⑤ 共享口径下 valueGrad **不反到骨干** (actor 视图逐字节不变 = 策略没被偷改)");
    CHECK(valueBefore != valueAfter, "⑤ 价值头**确实变了**");
    CHECK(mseAfter < mseBefore, "⑤ 共享口径下价值头也真的学到了 (MSE 下降)");
}

/* ============================================================
 *  [4] 真实老师 (AB d2): 从"没训练"到"能当第二意见"
 * ============================================================ */
static void testRealTeacher()
{
    std::printf("\n[4] 真实老师 (AB d2) 的目标: 同号率能到多少\n");

    Chess env;
    env.reset();
    RL::Random::setSeed(20260104u);   /* 建网之前 (见 [1] 的说明) */
    PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f,
                       /*withGrad=*/true, RL::PPO::Backbone::MlpExperts);

    int dropped = 0;
    std::vector<VSample> s = labelWithAB(agent, 40, /*depth=*/2, 777u, 1.0f, dropped);
    CHECK(s.size() >= 20, "AB d2 给出 ≥20 条带根分值的样本");
    const std::size_t nHold = s.size() / 5;
    const std::size_t nTrain = s.size() - nHold;

    /* 与 [1] 同一套分工: 训练集 = 断言 (通路), 留出集 = 读数 (泛化) */
    double signTrainB = 0.0;
    double signHoldB = 0.0;
    const double mseTrainBefore = meanMSE(agent, s, 0, nTrain, &signTrainB);
    const double mseHoldBefore = meanMSE(agent, s, nTrain, s.size(), &signHoldB);
    trainValue(agent, s, nTrain, /*epochs=*/24, /*batch=*/8, 0.004f);
    double signTrainA = 0.0;
    double signHoldA = 0.0;
    const double mseTrainAfter = meanMSE(agent, s, 0, nTrain, &signTrainA);
    const double mseHoldAfter = meanMSE(agent, s, nTrain, s.size(), &signHoldA);

    std::printf("  训练集 (n=%zu): MSE %.6f -> %.6f | 同号率 %.1f%% -> %.1f%%\n",
                nTrain, mseTrainBefore, mseTrainAfter, signTrainB, signTrainA);
    std::printf("  留出集 (n=%zu): MSE %.6f -> %.6f | 同号率 %.1f%% -> %.1f%% (读数)\n",
                nHold, mseHoldBefore, mseHoldAfter, signHoldB, signHoldA);
    std::printf("  (同号率只在 |t| ≥ 0.1 的子集上算 —— 目标≈0 的局面没有方向可言)\n");
    /*
       [4] 的断言只看**训练集 MSE 的下降幅度**, 不看符号率:
       AB-d2 在随机开局的 6 手局面上给出的根分值多数是**很小的负数/正数**, 而随机初始化
       的价值头输出本来就贴着 0 ⇒ 训练前的同号率就已经很高 (94.7%), 那个数在这里没有
       分辨力。它的意义在 `train_dagger --value=1` 的真规模读数里。
    */
    CHECK(mseTrainAfter < mseTrainBefore * 0.8,
          "真实老师的目标上训练集 MSE 下降 ≥ 20% (AB 的根分值是可学的信号)");
}

/* ============================================================
 *  [5] [V2] 叶子价值缩放 (agent 层): 默认逐位不变 / 只缩网络值 / 缩到 0 恰好是 0
 * ============================================================ */
static void testLeafValueScale()
{
    std::printf("\n[5] 叶子价值缩放 leafValueScale (默认 1.0 = 逐位不变)\n");

    Chess env;
    env.reset();
    RL::Random::setSeed(20260105u);   /* 建网之前 (见 [1] 的说明) */
    PPOMCTSAgent agent(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f,
                       /*withGrad=*/true, RL::PPO::Backbone::MlpExperts);
    CHECK(agent.leafValueScale == 1.0f, "默认 leafValueScale == 1.0 (既有行为一个字节都不变)");

    Chess pos;
    makePosition(3, 24680u, pos, 6);
    agent.chess = pos;

    /* 网络的原话 (先取, 免得被 evaluateLeaf 内部的 encodeState 遮住视线) */
    RL::Tensor st((std::size_t)PPOMCTSAgent::STATE_DIM, 1);
    agent.encodeState(st);
    const double raw = (double)agent.ppo.value(st);
    CHECK(std::fabs(raw) > 1e-6, "这个局面上网络给出的 V 不是 0 (否则下面三条断言没有分辨力)");

    RL::Tensor scratch((std::size_t)PPOMCTSAgent::STATE_DIM, 1);
    const double vFull = agent.evaluateLeaf(scratch);
    /*
       scale = 1 时必须是**逐位相同** (不是"差不多"): `(double)v * 1.0` 在 IEEE 下就是 v,
       所以这里用 == 而不是 fabs(...) < eps —— 这条断言钉的是"默认不动", 容差会放过它。
    */
    CHECK(vFull == raw, "scale=1.0: 叶子值 == ppo.value() **逐位相同**");

    agent.leafValueScale = 0.5f;
    const double vHalf = agent.evaluateLeaf(scratch);
    const double vZero = [&] {
        agent.leafValueScale = 0.0f;
        return agent.evaluateLeaf(scratch);
    }();
    std::printf("  V(网络)=%.6f | scale=1: %.6f | scale=0.5: %.6f | scale=0: %.6f\n",
                raw, vFull, vHalf, vZero);
    CHECK(vHalf == raw * 0.5, "scale=0.5: 叶子值 == 0.5 × V (逐位)");
    CHECK(vZero == 0.0, "scale=0: 非终局叶子值恰好 0 (Q 恒 0 ⇒ PUCT 退化成按先验走)");

    /*
       ⚠ 终局 ±1 **不被缩** 这一点在这里没有单独断言 —— 它是**结构**保证的:
         乘法只挂在 `evaluateLeaf` / `evaluateLeafAtNode` 里那两条 `ppo.value(...)` 的
         返回路径上, 而终局分支在那两条之前就 `return ±1.0` 了。
         把"结构保证"写成断言需要一个被将死的局面, 而那要先构造杀棋 —— 留到
         `test_ppomcts` 的搜索节去钉更合适 (那里已经有现成的杀棋局面)。
    */
}

int main()
{
    std::printf("=== test_value_head: 价值头监督 (只动 critic, 不碰 actor) ===\n");
    testSeparate();
    testBatchingEdges();
    testSharedTrunk();
    testRealTeacher();
    testLeafValueScale();

    std::printf("\n=== %d 项断言, %d 项失败 ===\n", g_checks, g_failed);
    return g_failed;
}
