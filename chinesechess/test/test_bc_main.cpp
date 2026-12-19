/*
 * test_bc_main.cpp - 行为克隆 (BC) 的回归测试
 * ============================================================================
 *
 * 盯的是 **BC 的口径与承诺**, 不是棋力 (棋力只有 bench_anchor 能回答):
 *
 *   [1] 掩码交叉熵的解析梯度 == π − t —— 用**两条独立路径**对照:
 *       (a) 本工程的 `maskedCeLogitGrad` (直接给 logit 梯度);
 *       (b) SAC 那条雅可比 `maskedSoftmaxBackward(π, g)` 取 g = (π − t)/π。
 *       两者数学上恒等, 但代码路径完全不同, 所以"两边都对"比"自己证明自己"强。
 *       外加一条**中心差分**: 扰动 logits 后 CE 的变化应当 ≈ ⟨dz, δz⟩。
 *   [2] 非法列的梯度**恰好**为 0 (不是"很小" —— 掩码一旦换了位置就会暴露)。
 *   [3] 单局面过拟合: 反复更新之后 P(老师着法) -> ~1、CE -> ~0。
 *       梯度符号/方向错的话这条**只会变大** —— 它是"学没学对"的最短判据。
 *   [4] BC **不碰 critic**: PPO 的 actor 变了而 critic 逐字节不变; SAC 独立口径
 *       同理 (q1/q2 不变); SAC **共享口径**下必须"骨干变了、三个头里 Q 头不变"
 *       —— 这是两种口径语义差别最容易被读错的地方, 分开钉住。
 *   [5] 权重往返: BC 之后 save -> 新 agent load -> 读数逐位相同 (格式/结构指纹没被
 *       BC 破坏, 存下来的权重**能**被界面载入)。
 *   [6] 负对照: 老师着法不在合法集里时 `sampleFrom` 报 TeacherIllegal, 而内核
 *       `bcGradSparse` 报 TargetMissed 并**丢弃**它 (不是静默产出一条零信息样本)。
 *   [7] 口径对照: masked=1 (合法列) 与 masked=0 (全量 8100) 都能降 CE, 但两者是
 *       **不同的学习问题** —— 合法列口径下合法集的概率和恒为 1 (Z ≡ 1), 而全量口径
 *       只剩 Z < 1 (被非法槽位分走)。这条差别是"R2 之后 BC 该用哪个口径"的全部依据。
 *   [8] SAC-MoE-MLP 冒烟: 同一套胶水在稀疏 MoE 骨干上也跑得通且 CE 下降。
 *
 * 规模刻意很小: hidden=16 / expert=16 / AB 深度 1~2 / 几十个局面 —— 秒级, 可进 ctest。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "abagent.h"
#include "bcagent.hpp"
#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/bc.h"
#include "rl/util.hpp"
#include "sacazagent.h"
#include "sacazmoemlpagent.h"

static int g_checks = 0;
static int g_failed = 0;
#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

/* ============================================================
 *  工具
 * ============================================================ */

/*
 * 网络参数的**逐字节**摘要: 走内核自己的 v2 序列化 (逐比特无损 + 每张量 CRC32),
 * 再把文件字节做 FNV-1a。
 *
 * 为什么不用"把权重加起来比数值": 那种摘要对符号相反、量级相近的改动不敏感, 而这里
 * 要断言的恰恰是"一个字节都没动"。文件字节是最强的那种判据, 而且顺带证明了"这份
 * 权重真的能存下来"。
 */
static unsigned long long netDigest(RL::Net &net, const std::string &path)
{
    const int rc = net.save(path);
    if (rc != 0) {
        std::printf("  [WARN] netDigest: save 失败 (rc=%d)\n", rc);
        return 0;
    }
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

/* 随机开局造局面 */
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

/* ============================================================
 *  [0] 数据: 用 AB 深度 D 打标签造一批样本
 * ============================================================ */
template <class AgentT>
static std::vector<RL::BCSample> label(AgentT &agent, int positions, int depth,
                                       int opening, unsigned seed, int &teacherIllegal)
{
    Chess envAb;
    envAb.reset();
    ABAgent ab(envAb, depth);

    std::vector<RL::BCSample> out;
    teacherIllegal = 0;
    for (int i = 0; i < positions; i++) {
        Chess pos;
        makePosition(i, seed, pos, opening);
        const int color = pos.sideToMove;
        envAb = pos;
        const Step mv = ab.getBestMove(color, depth);
        if (!ab.getScoreValid() || !mv.valid) { continue; }
        RL::BCSample s;
        BC::SampleFail why = BC::SampleFail::None;
        if (!BC::sampleFrom(agent, pos, color, mv, s, &why)) {
            if (why == BC::SampleFail::TeacherIllegal) { teacherIllegal++; }
            continue;
        }
        out.push_back(s);
    }
    return out;
}

/* ============================================================
 *  [1][2] 掩码交叉熵的解析梯度
 * ============================================================ */
static void testMaskedGradient()
{
    std::printf("\n[1] 掩码交叉熵的解析梯度 (两条独立路径 + 中心差分)\n");

    const int A = 6;                 /* 小动作空间, 便于手算 */
    RL::Tensor z(A, 1), mask(A, 1), target(A, 1), pi(A, 1), dz(A, 1), dzJac(A, 1), g(A, 1);
    z[0] = 0.4f;  z[1] = -0.7f; z[2] = 1.2f;
    z[3] = 0.1f;  z[4] = -1.5f; z[5] = 0.9f;
    /* 合法集 = {1, 2, 4}; 老师着法 = 2 */
    mask.fill(0.0f);       mask[1] = 1.0f; mask[2] = 1.0f; mask[4] = 1.0f;
    target.fill(0.0f);     target[2] = 1.0f;

    /* 掩码 softmax (与 agent 的 maskedSoftmax 同一公式, 这里自己写一遍以免依赖 agent) */
    const int legal[3] = { 1, 2, 4 };
    float m = z[legal[0]];
    for (int i = 1; i < 3; i++) { m = std::max(m, z[legal[i]]); }
    float sum = 0.0f;
    for (int i = 0; i < 3; i++) {
        pi[legal[i]] = std::exp(z[legal[i]] - m);
        sum += pi[legal[i]];
    }
    for (int i = 0; i < 3; i++) { pi[legal[i]] /= sum; }
    pi[0] = 0.0f; pi[3] = 0.0f; pi[5] = 0.0f;

    /* (a) 直接给 logit 梯度 */
    RL::maskedCeLogitGrad(pi, mask, target, dz);

    /* (b) 走雅可比: g = dL/dπ = (π − t)/π, 再 dz = Jᵀg */
    for (int a = 0; a < A; a++) {
        if (mask[a] <= 0.5f || pi[a] <= 1e-12f) { g[a] = 0.0f; continue; }
        g[a] = (pi[a] - target[a]) / pi[a];
    }
    float dot = 0.0f;
    for (int a = 0; a < A; a++) { dot += g[a] * pi[a]; }
    for (int a = 0; a < A; a++) { dzJac[a] = (pi[a] > 0.0f) ? pi[a] * (g[a] - dot) : 0.0f; }

    double maxDiff = 0.0;
    for (int a = 0; a < A; a++) { maxDiff = std::max(maxDiff, std::fabs((double)dz[a] - (double)dzJac[a])); }
    std::printf("    两条路径的最大差 = %.3e\n", maxDiff);
    CHECK(maxDiff < 1e-6, "解析梯度与雅可比路径一致 (π − t == Jᵀ((π−t)/π))");

    /* (c) 中心差分: dCE/dz_i ≈ (CE(z+εe_i) − CE(z−εe_i)) / 2ε */
    auto ceAt = [&](const std::vector<double> &zz) {
        double mm = zz[1];
        for (int i = 0; i < 3; i++) { mm = std::max(mm, zz[legal[i]]); }
        double s = 0.0;
        std::vector<double> p(A, 0.0);
        for (int i = 0; i < 3; i++) { p[legal[i]] = std::exp(zz[legal[i]] - mm); s += p[legal[i]]; }
        for (int i = 0; i < 3; i++) { p[legal[i]] /= s; }
        return -std::log(p[2] + 1e-12);      /* 老师着法 = 2 */
    };
    std::vector<double> base(A);
    for (int a = 0; a < A; a++) { base[a] = (double)z[a]; }
    const double eps = 1e-4;
    double worst = 0.0;
    for (int i = 0; i < 3; i++) {
        const int a = legal[i];
        std::vector<double> zp = base, zm = base;
        zp[a] += eps; zm[a] -= eps;
        const double fd = (ceAt(zp) - ceAt(zm)) / (2.0 * eps);
        const double an = (double)dz[a];
        worst = std::max(worst, std::fabs(fd - an));
        std::printf("      a=%d: 解析 %+.6f, 差分 %+.6f\n", a, an, fd);
    }
    CHECK(worst < 1e-4, "解析梯度与中心差分一致 (dCE/dz == p − t)");

    /* [2] 非法列恰好为 0 */
    bool allZero = true;
    for (int a = 0; a < A; a++) {
        if (mask[a] <= 0.5f && dz[a] != 0.0f) { allZero = false; }
    }
    CHECK(allZero, "非法列的梯度**恰好**为 0 (不是「很小」)");

    /* CE 数值与手算一致: −log π(2), π(2) = e^{z2}/Σ e^{z_legal} */
    const double ceHand = -std::log((double)(pi[2]));
    CHECK(std::fabs(RL::maskedCrossEntropy(pi, target) - ceHand) < 1e-6,
          "掩码 CE 的数值 == −log π(老师着法)");

    /* 合法列的 argmax */
    int best = -1;
    CHECK(RL::argmaxOnLegal(pi, mask, best) && best == 2, "合法列上的 argmax 选中老师着法");
}

/* ============================================================
 *  [3][4][5] PPO: 学得动 / 不碰 critic / 权重往返
 * ============================================================ */
static void testPPO()
{
    std::printf("\n[3] PPO+MCTS: BC 学得动 (prior top-1 上升, CE 下降)\n");
    RL::Random::setSeed(20240901u);

    Chess env;
    env.reset();
    PPOMCTSAgent agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);

    int illegal = 0;
    std::vector<RL::BCSample> set = label(agent, 60, 2, 6, 777u, illegal);
    CHECK(!set.empty(), "用 AB 深度 2 打出了标签");
    CHECK(illegal == 0, "老师的着法全都在合法集里 (视角一致)");
    std::printf("    样本 %llu 条 (老师着法不在合法集: %d)\n",
                (unsigned long long)set.size(), illegal);

    BC::Metrics before;
    BC::evaluate(agent, set, before);
    std::printf("    克隆前: top-1 %.2f%%, P(老师) %.5f, CE %.4f, 熵 %.4f\n",
                before.top1Pct, before.pTeacher, before.ce, before.entropy);

    /* [4] BC 之前的 critic 指纹 */
    const unsigned long long criticDigestBefore = netDigest(agent.ppo.critic, "bc_tmp_critic_a.dat");
    const double lastLossBefore = agent.ppo.lastLoss;

    /* 训练: 8 个 epoch, 每批 16 条 */
    long long used = 0, missed = 0;
    for (int ep = 0; ep < 8; ep++) {
        std::mt19937 rng(1000u + (unsigned)ep);
        std::vector<RL::BCSample> shuffled = set;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        for (std::size_t i = 0; i < shuffled.size(); i += 16) {
            const std::size_t hi = std::min(shuffled.size(), i + 16);
            std::vector<RL::BCSample> chunk(shuffled.begin() + (long)i, shuffled.begin() + (long)hi);
            const BC::UpdateStat st = BC::update(agent, chunk, 0.004f);
            used += st.used;
            missed += st.targetMiss;
        }
    }
    BC::Metrics after;
    BC::evaluate(agent, set, after);
    std::printf("    克隆后: top-1 %.2f%%, P(老师) %.5f, CE %.4f, 熵 %.4f\n",
                after.top1Pct, after.pTeacher, after.ce, after.entropy);
    std::printf("    参与更新 %lld 条, 目标落空 %lld 条\n", used, missed);

    CHECK(missed == 0, "没有样本因为目标落空被丢弃");
    CHECK(agent.ppo.bcSparseSteps == agent.ppo.bcSamples,
          "全部样本走了合法列 (R2) 口径, 没有静默退回全量");
    CHECK(after.ce < before.ce * 0.8, "BC 让 CE 明显下降");
    CHECK(after.top1Pct > before.top1Pct, "BC 让 prior top-1 上升");
    CHECK(after.entropy < before.entropy, "策略被推尖 (熵下降, 与 BC 的目标一致)");

    /* [4] critic 逐字节不变 */
    const unsigned long long criticDigestAfter = netDigest(agent.ppo.critic, "bc_tmp_critic_b.dat");
    CHECK(criticDigestBefore != 0 && criticDigestBefore == criticDigestAfter,
          "BC 之后 critic 的权重文件逐字节相同 (BC 不碰价值头)");
    /*
       lastLoss 没被 BC 写过 —— 注意**NaN 不等于 NaN**, 所以不能直接写 ==:
       一个"从没学过 critic"的 agent 上 lastLoss 就是 NaN, 而 NaN != NaN 会让这条
       断言假红 (本测试第一版正是这么红的)。
    */
    const double ll = agent.ppo.lastLoss;
    const bool lastLossUntouched =
        (std::isnan(ll) && std::isnan(lastLossBefore)) || (ll == lastLossBefore);
    CHECK(lastLossUntouched,
          "BC 没有写过 lastLoss (那是 critic 的 MSE, BC 只写 lastActorLoss)");

    /* [5] 权重往返: BC 的产物能被同一个 agent 载回来, 读数逐位相同 */
    std::printf("\n[5] 权重往返 (BC 存的权重能被载回来)\n");
    const bool saved = agent.saveModel("bc_tmp_ppo");
    CHECK(saved, "saveModel 成功");
    {
        PPOMCTSAgent reloaded(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                              RL::PPO::Backbone::MlpExperts);
        CHECK(reloaded.loadModel("bc_tmp_ppo"), "loadModel 成功 (结构指纹通过)");
        BC::Metrics m2;
        BC::evaluate(reloaded, set, m2);
        CHECK(std::fabs(m2.ce - after.ce) < 1e-9 && m2.top1Hits == after.top1Hits,
              "载入之后读数逐位相同 (权重真的存下来了)");
    }

    /* [7] 口径对照: 全量 8100 维 (maskedTrainHead=false) */
    std::printf("\n[7] 口径对照: 全量 8100 维 softmax (maskedTrainHead=false)\n");
    {
        PPOMCTSAgent denseAg(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                             RL::PPO::Backbone::MlpExperts);
        denseAg.ppo.maskedTrainHead = false;
        int il2 = 0;
        std::vector<RL::BCSample> set2 = label(denseAg, 24, 1, 4, 555u, il2);
        BC::Metrics b2;
        BC::evaluate(denseAg, set2, b2);
        long long denseUsed = 0;
        for (int ep = 0; ep < 4; ep++) {
            std::vector<RL::BCSample> chunk = set2;
            denseUsed += BC::update(denseAg, chunk, 0.004f).used;
        }
        BC::Metrics a2;
        BC::evaluate(denseAg, set2, a2);
        std::printf("    全量口径: CE %.4f -> %.4f (top-1 %.2f%% -> %.2f%%)\n",
                    b2.ce, a2.ce, b2.top1Pct, a2.top1Pct);
        CHECK(denseUsed == (long long)set2.size() * 4, "全量口径的样本都被用上");
        CHECK(a2.ce < b2.ce, "全量口径也能降 CE (对照臂本身是能跑的)");
        CHECK(denseAg.ppo.bcSparseSteps == 0, "对照臂一次都没走稀疏路径");
        CHECK(denseAg.ppo.bcSamples == (long long)set2.size() * 4, "对照臂把样本计在 Dense 口径下");

        /*
           ---- 两个口径的**归一化差别** (Z ≡ 1 vs Z < 1) ----
           这是"两个学习问题不同"的直接证据, 也是 README / docs 里那句
           "合法集上的概率质量 Z 实测 0.51~0.59" 的可复核版本:
             * 合法列口径 (actionMasked, R1 推理 = R2 训练同一个 softmax):
               概率只在合法列上归一 ⇒ Σ_{a∈合法} = **1**;
             * 全量口径 (actorP.forward): 8100 个槽位一起归一 ⇒ 合法集上只剩 Z < 1,
               剩下的质量分给了这个局面**根本走不了**的槽位。
           注意 actionMasked 是**推理**口径, 与 maskedTrainHead 无关 —— 所以这里
           用它量"合法列口径"、用全量前向量"全量口径", 两条各自都是生产代码。
        */
        {
            const RL::BCSample &s0 = set2[0];
            std::vector<float> probs;
            const bool ok0 = denseAg.ppo.actionMasked(s0.state, s0.legalIdx, probs);
            double sum0 = 0.0;
            for (std::size_t i = 0; i < probs.size(); i++) { sum0 += (double)probs[i]; }
            CHECK(ok0 && std::fabs(sum0 - 1.0) < 1e-4,
                  "合法列口径: 合法集上的概率和 == 1 (Z ≡ 1)");

            /*
               全量口径的 Z 取**整批平均**而不是单条: 单个局面上的 Z 波动很大
               (与"这个局面的合法着法先验多强"有关), 而 docs 里引用的 0.51~0.59 是
               均值口径 —— 两者的差别正是"单条读数不能当结论"的一个小例子。
            */
            double zSum = 0.0;
            int zN = 0;
            for (std::size_t k = 0; k < set2.size(); k++) {
                RL::Tensor &full = denseAg.ppo.actorP.forward(set2[k].state);
                double z = 0.0;
                for (std::size_t j = 0; j < set2[k].legalIdx.size(); j++) {
                    z += (double)full[(std::size_t)set2[k].legalIdx[j]];
                }
                zSum += z;
                zN++;
            }
            const double zMean = (zN > 0) ? zSum / (double)zN : 0.0;
            std::printf("    合法集上的质量: 合法列口径 Σ=%.6f, 全量口径 **批平均 Z=%.4f**"
                        " (Z<1 = 概率质量被非法槽位分走)\n", sum0, zMean);
            /*
               这个数**依赖网络的训练状态**, 所以断言只写"严格小于 1":
                 * 随机初始化的网络上 Z ≈ 合法着法数/8100 ≈ 0.005 (就是这次测到的量级);
                 * R2 (合法列口径) 训过的权重上, 质量几乎全在合法列上 ⇒ Z 接近 1;
                 * 历史记录里 `bench_ppo_distill` 那批旧口径权重上实测 0.51~0.59
                   (见 chinesechess/docs/issues_review.md 的 R1 一节)。
               三者都不是"对/错", 而是同一个问题的三个状态 —— 写在这里免得后人拿一个
               数字去断言另一个状态。
            */
            CHECK(zMean > 0.0 && zMean < 0.999,
                  "全量口径: 合法集上的质量 Z < 1 (两个学习问题确实不同)");
        }
    }
}

/* ============================================================
 *  [3][6] 单局面过拟合 + 负对照
 * ============================================================ */
static void testOverfitAndNegativeControl()
{
    std::printf("\n[3b] 单局面过拟合: P(老师) -> ~1 (梯度方向的最短判据)\n");
    RL::Random::setSeed(31415u);

    Chess env;
    env.reset();
    PPOMCTSAgent agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);

    int illegal = 0;
    std::vector<RL::BCSample> set = label(agent, 1, 2, 4, 42u, illegal);
    CHECK(set.size() == 1, "造出 1 条样本");

    BC::Metrics before;
    BC::evaluate(agent, set, before);
    std::vector<RL::BCSample> one(1, set[0]);
    for (int it = 0; it < 200; it++) {
        BC::update(agent, one, 0.02f);
    }
    BC::Metrics after;
    BC::evaluate(agent, set, after);
    std::printf("    P(老师) %.5f -> %.5f, CE %.4f -> %.4f\n",
                before.pTeacher, after.pTeacher, before.ce, after.ce);
    CHECK(after.pTeacher > 0.9, "过拟合到 P(老师着法) > 0.9");
    CHECK(after.ce < 0.15, "CE -> 接近 0");

    std::printf("\n[6] 负对照: 老师着法不在合法集里\n");
    /* 视角一致但着法非法: 取棋盘上第 0 个合法着法再改成"从 (0,0) 走到 (0,1)" */
    Chess pos;
    makePosition(3, 42u, pos, 4);
    const int color = pos.sideToMove;
    agent.chess = pos;
    {
        std::vector<Step *> legal;
        std::vector<int> idx;
        RL::Tensor mask((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
        agent.getLegalActions(color, legal, idx, mask);
        CHECK(!idx.empty(), "局面有合法着法");
        Steps::instance().put(legal);
    }
    Step bogus;                     /* valid=false */
    RL::BCSample s;
    BC::SampleFail why = BC::SampleFail::None;
    CHECK(!BC::sampleFrom(agent, pos, color, bogus, s, &why)
              && why == BC::SampleFail::TeacherInvalid,
          "无效的 Step -> TeacherInvalid");

    /*
       构造一个"合法集里没有它"的着法: 把某个合法着法的**终点**改到棋盘另一角。
       合法性由 sample() 判定, 所以这里只保证下标不在 legalIdx 里 (这正是要测的)。
    */
    Step fake;
    {
        std::vector<Step *> legal;
        std::vector<int> idx;
        RL::Tensor mask((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
        agent.getLegalActions(color, legal, idx, mask);
        fake = *legal[0];
        Steps::instance().put(legal);
        /* 把一个着法整体挪到"从 (9,8) 到 (0,0)": 几乎必然不在合法集里 */
        fake.pos = Pos(9, 8);
        fake.nextPos = Pos(0, 0);
        fake.valid = true;
    }
    bool notInLegal = true;
    {
        std::vector<Step *> legal;
        std::vector<int> idx;
        RL::Tensor mask((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
        agent.getLegalActions(color, legal, idx, mask);
        const int ai = agent.stepToActionIdx(fake, color);
        for (std::size_t i = 0; i < idx.size(); i++) { if (idx[i] == ai) { notInLegal = false; } }
        Steps::instance().put(legal);
    }
    CHECK(notInLegal, "构造出来的着法确实不在合法集里 (负对照成立)");
    why = BC::SampleFail::None;
    CHECK(!BC::sampleFrom(agent, pos, color, fake, s, &why)
              && why == BC::SampleFail::TeacherIllegal,
          "不在合法集里的着法 -> TeacherIllegal (而不是产出一条零信息样本)");

    /*
       内核层再查一遍: 就算调用方硬塞一条目标落空的样本, bcGradSparse 也必须
       **丢弃**它并计数 (它给的梯度是 π 而不是 0 —— 见 rl/bc.h 第 2 条)。
    */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        int il = 0;
        std::vector<RL::BCSample> one2 = label(g, 1, 1, 4, 9u, il);
        CHECK(one2.size() == 1, "内核自检用的一条样本造好了");
        RL::BCSample bad = one2[0];
        bad.targetIdx.assign(1, 999999);      /* 不可能属于任何合法集 */
        bad.targetProb.assign(1, 1.0f);
        const long long missBefore = g.ppo.bcTargetMisses;
        const long long samplesBefore = g.ppo.bcSamples;
        const RL::PPO::BcOutcome oc =
            g.ppo.bcGradSparse(bad.state, bad.legalIdx, bad.targetIdx, bad.targetProb);
        CHECK(oc == RL::PPO::BcOutcome::TargetMissed, "内核把目标落空的样本判成 TargetMissed");
        CHECK(g.ppo.bcTargetMisses == missBefore + 1, "内核把它数进了 bcTargetMisses");
        CHECK(g.ppo.bcSamples == samplesBefore, "内核**没有**把它算成一次更新 (被丢弃)");
    }
}

/* ============================================================
 *  [4][5][8] SAC 三支
 * ============================================================
 * 三个 SAC 类是**互不继承的独立类** (repo 的刻意选择, 见 sacazagent.h 顶部),
 * 所以这里用模板 + 一个"再造一个同类实例"的工厂 lambda (构造签名三支不同:
 * SACAZAgent 没有 expertHidden/auxLossCoef 两个参数, 它的骨干是纯 MLP)。
 */
template <class SACLike>
static void trainSacBC(SACLike &agent, const char *tag,
                       const std::vector<RL::BCSample> &set,
                       BC::Metrics &before, BC::Metrics &after,
                       long long &used, long long &missed)
{
    BC::evaluate(agent, set, before);

    used = 0;
    missed = 0;
    for (int ep = 0; ep < 6; ep++) {
        std::mt19937 rng(2000u + (unsigned)ep);
        std::vector<RL::BCSample> shuffled = set;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        for (std::size_t i = 0; i < shuffled.size(); i += 8) {
            const std::size_t hi = std::min(shuffled.size(), i + 8);
            std::vector<RL::BCSample> chunk(shuffled.begin() + (long)i, shuffled.begin() + (long)hi);
            const BC::UpdateStat st = BC::update(agent, chunk, 0.004f);
            used += st.used;
            missed += st.targetMiss;
        }
    }
    BC::evaluate(agent, set, after);
    std::printf("    %s: top-1 %.2f%% -> %.2f%%, P(老师) %.5f -> %.5f, CE %.4f -> %.4f"
                " (用上 %lld 条, 落空 %lld)\n",
                tag, before.top1Pct, after.top1Pct, before.pTeacher, after.pTeacher,
                before.ce, after.ce, used, missed);

    CHECK(missed == 0, "SAC: 没有样本因为目标落空被丢弃");
    CHECK(after.ce < before.ce * 0.9, "SAC: BC 让 CE 明显下降");
    CHECK(after.top1Pct > before.top1Pct, "SAC: BC 让 prior top-1 上升");
}

/*
 * 独立口径 (TrunkMode::Separate): actor / q1 / q2 是三张各自背包干的网。
 * 断言: actor 变了, q1/q2 **逐字节**不变。
 */
template <class SACLike, class MakeFn>
static void runSacSeparateCase(SACLike &agent, const char *tag, MakeFn makeFresh)
{
    std::printf("\n[4] %s (独立口径): BC 学得动 / Q 网络不被碰\n", tag);
    int illegal = 0;
    std::vector<RL::BCSample> set = label(agent, 30, 1, 5, 2024u, illegal);
    CHECK(!set.empty() && illegal == 0, "SAC: 标签全部落在合法集里");

    const unsigned long long q1Before = netDigest(agent.q1, "bc_tmp_q1_a.dat");
    const unsigned long long q2Before = netDigest(agent.q2, "bc_tmp_q2_a.dat");
    const unsigned long long actorBefore = netDigest(agent.actor, "bc_tmp_actor_a.dat");

    BC::Metrics before, after;
    long long used = 0, missed = 0;
    trainSacBC(agent, tag, set, before, after, used, missed);

    const unsigned long long q1After = netDigest(agent.q1, "bc_tmp_q1_b.dat");
    const unsigned long long q2After = netDigest(agent.q2, "bc_tmp_q2_b.dat");
    const unsigned long long actorAfter = netDigest(agent.actor, "bc_tmp_actor_b.dat");
    CHECK(actorBefore != actorAfter, "SAC: actor 被更新了");
    CHECK(q1Before != 0 && q1Before == q1After && q2Before == q2After,
          "SAC: q1/q2 逐字节不变 (BC 只动策略路径)");

    /* 权重往返: 存下来的权重能被同类新实例载入, 读数逐位相同 */
    const std::string prefix = std::string("bc_tmp_") + tag;
    CHECK(agent.saveModel(prefix), "SAC: saveModel 成功");
    {
        SACLike *reloaded = makeFresh();
        CHECK(reloaded->loadModel(prefix), "SAC: loadModel 成功 (结构指纹通过)");
        BC::Metrics m2;
        BC::evaluate(*reloaded, set, m2);
        CHECK(std::fabs(m2.ce - after.ce) < 1e-9, "SAC: 载入之后 CE 逐位相同");
        delete reloaded;
    }
}

/*
 * 共享骨干口径 (TrunkMode::Shared): **一个骨干 + 三个头**。
 * 这一支的断言必须与独立口径**分开写**, 否则会把预期的语义读成缺陷:
 *   * `agent.actor` / `agent.q1` 这些"视图"都**包含骨干** (共享同一批层对象),
 *     所以它们**都会变** (骨干变了) —— 拿它们当"没被碰过"的证据是错的;
 *   * 真正的断言是: **Q 头自己的权重** (q1Head / q2Head) 逐字节不变, 而
 *     骨干 (trunk) 与策略头 (actorHead) 确实被更新了。
 */
template <class SACLike, class MakeFn>
static void runSacSharedCase(SACLike &agent, const char *tag, MakeFn makeFresh)
{
    std::printf("\n[4] %s (共享骨干): 骨干会变 / Q 头不变\n", tag);
    int illegal = 0;
    std::vector<RL::BCSample> set = label(agent, 30, 1, 5, 2024u, illegal);
    CHECK(!set.empty() && illegal == 0, "SAC(共享): 标签全部落在合法集里");

    const unsigned long long trunkBefore = netDigest(agent.trunk, "bc_tmp_trunk_a.dat");
    const unsigned long long headBefore = netDigest(agent.actorHead, "bc_tmp_ahead_a.dat");
    const unsigned long long q1hBefore = netDigest(agent.q1Head, "bc_tmp_q1h_a.dat");
    const unsigned long long q2hBefore = netDigest(agent.q2Head, "bc_tmp_q2h_a.dat");

    BC::Metrics before, after;
    long long used = 0, missed = 0;
    trainSacBC(agent, tag, set, before, after, used, missed);

    const unsigned long long trunkAfter = netDigest(agent.trunk, "bc_tmp_trunk_b.dat");
    const unsigned long long headAfter = netDigest(agent.actorHead, "bc_tmp_ahead_b.dat");
    const unsigned long long q1hAfter = netDigest(agent.q1Head, "bc_tmp_q1h_b.dat");
    const unsigned long long q2hAfter = netDigest(agent.q2Head, "bc_tmp_q2h_b.dat");
    CHECK(trunkBefore != trunkAfter, "共享口径: 骨干被策略梯度更新了 (共享表示的预期代价)");
    CHECK(headBefore != headAfter, "共享口径: 策略头被更新了");
    CHECK(q1hBefore != 0 && q1hBefore == q1hAfter && q2hBefore == q2hAfter,
          "共享口径: **Q 头自己的权重**逐字节不变");

    const std::string prefix = std::string("bc_tmp_") + tag;
    CHECK(agent.saveModel(prefix), "SAC(共享): saveModel 成功");
    {
        SACLike *reloaded = makeFresh();
        CHECK(reloaded->loadModel(prefix), "SAC(共享): loadModel 成功 (4 个文件的口径)");
        BC::Metrics m2;
        BC::evaluate(*reloaded, set, m2);
        CHECK(std::fabs(m2.ce - after.ce) < 1e-9, "SAC(共享): 载入之后 CE 逐位相同");
        delete reloaded;
    }
}

static void testSAC()
{
    Chess env;
    env.reset();

    RL::Random::setSeed(4242u);
    {
        SACAZAgent agent(env, 16, 0.99f, 0.001f, 1.5f, SACAZAgent::TrunkMode::Separate);
        runSacSeparateCase(agent, "sac_sep",
                           [&env]() { return new SACAZAgent(env, 16, 0.99f, 0.001f, 1.5f,
                                                            SACAZAgent::TrunkMode::Separate); });
    }
    {
        SACAZAgent agent(env, 16, 0.99f, 0.001f, 1.5f, SACAZAgent::TrunkMode::Shared);
        runSacSharedCase(agent, "sac_shared",
                         [&env]() { return new SACAZAgent(env, 16, 0.99f, 0.001f, 1.5f,
                                                          SACAZAgent::TrunkMode::Shared); });
    }
    /* [8] 稀疏 MoE 骨干的冒烟 (同一套胶水在另一支骨干上也要能跑) */
    {
        SACAZMoEMlpAgent agent(env, 16, 0.99f, 0.001f, 1.5f, 16, 0.1f,
                               SACAZMoEMlpAgent::TrunkMode::Separate);
        runSacSeparateCase(agent, "sac_moe_mlp",
                           [&env]() { return new SACAZMoEMlpAgent(env, 16, 0.99f, 0.001f, 1.5f, 16, 0.1f,
                                                                  SACAZMoEMlpAgent::TrunkMode::Separate); });
    }
}

/* ============================================================
 *  [9] 软目标 (多深度一致): "不直接用 onehot 会不会更好" 的落地口径
 * ============================================================
 *
 * 这一节盯的是**软目标的接口契约**, 不是"它是不是更好" —— 后者只有 A/B 实验能回答
 * (4000 局面 / 深度 3 / 8 epoch / 4 个种子: 可比口径的**留出 KL 4/4 都更低**, 而硬口径的
 * 留出 top-1 略低 3/4, `train−留出` 差 4/4 都更小; 见 chinesechess/docs/behavior_cloning_2026_10.md §9)。
 * 契约有四条:
 *
 *   (a) `softTargetFromAB` 的输出**真的是一个概率分布**: 每项 > 0、Σ = 1、
 *       每一项都是合法着法、同一着法被多层选中时**合并**;
 *   (b) 深度 1 (只有一层投票) 必然退化成 one-hot ⇒ H(t) = 0。这条是"软目标没有
 *       把旧口径偷偷换掉"的判据: 用户没勾那个开关时读到的数与以前逐位一致;
 *   (c) **多老师 `sampleFrom` 的合法性闸门是整条的**: 任何一个候选着法不合法 ⇒
 *       整条样本作废, 不做"丢掉不合法的那几项"。丢了之后 Σt < 1, 而 dL/dz = π − t
 *       在 Σt ≠ 1 时不再是"匹配一个分布" —— 梯度里多出一份偏置, 读数上看不出来;
 *   (d) CE 的**下界就是 H(t)**: 用一份手算的 (π, t) 对照 `maskedCrossEntropy` 与
 *       独立的 H(t) + KL(t‖π)。这是文档里那句"软目标的 CE 不能与 one-hot 的 CE
 *       直接比"的数值依据 —— 它一旦不成立, 报告里的 targetH 就是装饰。
 */
static void testSoftTargets()
{
    std::printf("\n[9] 软目标 (多深度一致): 分布契约 / one-hot 退化 / 整条闸门 / CE 下界\n");

    /* ---- (a)+(b) softTargetFromAB: 分布 + 退化 ---- */
    {
        int nonOneHot = 0, oneHotDepth1 = 0, checked = 0;
        double worstSumErr = 0.0;
        bool allLegal = true;
        for (int i = 0; i < 12; i++) {
            Chess pos;
            makePosition(i, 777u, pos, 6);
            const int color = pos.sideToMove;

            /* 这个局面的完整合法集 (判断"老师给的着法合不合法"的基准) */
            Chess env;
            env.reset();
            env = pos;
            std::vector<Step *> legal;
            env.sample(color, legal);
            std::vector<std::pair<int, int> > legalKey;
            for (std::size_t k = 0; k < legal.size(); k++) {
                legalKey.push_back(std::make_pair((int)legal[k]->id,
                                                 (int)(legal[k]->nextPos.x * 10
                                                       + legal[k]->nextPos.y)));
            }
            Steps::instance().put(legal);
            if (legalKey.empty()) { continue; }
            checked++;

            for (int depths = 1; depths <= 3; depths += 2) {
                Chess board = pos;
                std::vector<Step> mv;
                std::vector<float> pr;
                if (!BC::softTargetFromAB(board, color, depths, depths, mv, pr)) { continue; }
                CHECK(mv.size() == pr.size() && !mv.empty(),
                      "软目标: 着法与权重等长且非空");
                double sum = 0.0;
                for (std::size_t k = 0; k < pr.size(); k++) {
                    CHECK(pr[k] > 0.0f, "软目标: 每一项权重都 > 0 (0 权重的项不该出现)");
                    sum += (double)pr[k];
                    const int key = (int)mv[k].id
                                    + (int)(mv[k].nextPos.x * 10 + mv[k].nextPos.y) * 1000;
                    bool found = false;
                    for (std::size_t j = 0; j < legalKey.size(); j++) {
                        if (legalKey[j].first + legalKey[j].second * 1000 == key) { found = true; }
                    }
                    if (!found) { allLegal = false; }
                }
                worstSumErr = std::max(worstSumErr, std::fabs(sum - 1.0));
                /* 同一着法不能出现两次 (合并过的证据: 下标必须互不相同) */
                for (std::size_t x = 0; x < mv.size(); x++) {
                    for (std::size_t y = x + 1; y < mv.size(); y++) {
                        CHECK(!(mv[x].id == mv[y].id && mv[x].nextPos == mv[y].nextPos),
                              "软目标: 同一个着法被合并成一项 (不是重复投票)");
                    }
                }
                if (depths == 1) {
                    if (mv.size() == 1 && std::fabs((double)pr[0] - 1.0) < 1e-6) { oneHotDepth1++; }
                } else if (mv.size() > 1) {
                    nonOneHot++;
                }
            }
        }
        std::printf("    检查了 %d 个局面; Σp 的最大偏差 = %.3e\n", checked, worstSumErr);
        CHECK(checked >= 8, "软目标: 造出了足够多的局面");
        CHECK(worstSumErr < 1e-6, "软目标: Σp == 1 (真的是一个概率分布)");
        CHECK(allLegal, "软目标: 每一项都是该局面的**合法**着法");
        CHECK(oneHotDepth1 > 0, "软目标: 深度 1 退化成 one-hot (只有一项且 p=1 ⇒ H(t)=0)");
        CHECK(nonOneHot > 0, "软目标: 深度 3 在多数局面上真的给出多于一项 (H(t)>0)");
    }

    /* ---- 目标熵的定义 (手算一个已知分布) ---- */
    {
        RL::BCSample s;
        s.targetIdx.push_back(1);
        s.targetIdx.push_back(2);
        s.targetProb.push_back(0.5f);
        s.targetProb.push_back(0.5f);
        CHECK(std::fabs(BC::targetEntropyOf(s) - std::log(2.0)) < 1e-6,
              "H(t) 在半半分布上 == ln 2");
        s.targetProb[0] = 1.0f; s.targetProb[1] = 0.0f;
        CHECK(std::fabs(BC::targetEntropyOf(s)) < 1e-9, "H(t) 在 one-hot 上 == 0");
    }

    /* ---- (c) 多老师 sampleFrom: 归一 / 合并 / 整条闸门 ---- */
    {
        Chess env;
        env.reset();
        PPOMCTSAgent agent(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                           RL::PPO::Backbone::MlpExperts);
        RL::Random::setSeed(20240901u);

        Chess pos;
        makePosition(5, 42u, pos, 5);
        const int color = pos.sideToMove;

        Chess probe = pos;
        std::vector<Step *> legal;
        probe.sample(color, legal);
        CHECK(legal.size() >= 2, "多老师: 这个局面至少有两个合法着法");
        if (legal.size() >= 2) {
            Step m0 = *legal[0];
            Step m1 = *legal[1];
            Steps::instance().put(legal);

            /* 未归一权重 -> 归一 (票数写成 1/3/1, Σ=5) */
            std::vector<Step> tv;
            std::vector<float> pv;
            tv.push_back(m0); pv.push_back(1.0f);
            tv.push_back(m1); pv.push_back(3.0f);
            tv.push_back(m0); pv.push_back(1.0f);
            RL::BCSample s;
            BC::SampleFail why = BC::SampleFail::None;
            const bool ok = BC::sampleFrom(agent, pos, color, tv, pv, s, &why);
            CHECK(ok, "多老师: 合法候选造出样本");
            if (ok) {
                double sum = 0.0;
                for (std::size_t k = 0; k < s.targetProb.size(); k++) {
                    sum += (double)s.targetProb[k];
                }
                CHECK(std::fabs(sum - 1.0) < 1e-6, "多老师: 权重被强制归一 (Σt == 1)");
                CHECK(s.targetIdx.size() == 2, "多老师: 重复的着法被合并成一项");
                /* m0 两票 = 2/5 */
                for (std::size_t k = 0; k < s.targetIdx.size(); k++) {
                    if (s.targetIdx[k] == agent.stepToActionIdx(m0, color)) {
                        CHECK(std::fabs((double)s.targetProb[k] - 0.4) < 1e-5,
                              "多老师: 合并后的权重 == 票数占比 (2/5)");
                    }
                }
            }

            /* 整条闸门: 一个候选不合法 ⇒ 整条作废 (不是丢掉那一项) */
            Step fake;
            {
                std::vector<Step *> lg;
                std::vector<int> idx;
                RL::Tensor mask((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
                agent.chess = pos;
                agent.getLegalActions(color, lg, idx, mask);
                fake = *lg[0];
                Steps::instance().put(lg);
                fake.pos = Pos(9, 8);
                fake.nextPos = Pos(0, 0);
                fake.valid = true;
            }
            std::vector<Step> tv2;
            std::vector<float> pv2;
            tv2.push_back(m0); pv2.push_back(1.0f);
            tv2.push_back(fake); pv2.push_back(1.0f);
            why = BC::SampleFail::None;
            RL::BCSample s2;
            const bool ok2 = BC::sampleFrom(agent, pos, color, tv2, pv2, s2, &why);
            CHECK(!ok2 && why == BC::SampleFail::TeacherIllegal,
                  "多老师: 只要有一项不合法, **整条**样本作废 (TeacherIllegal)");

            /* 单老师重载与"只有一个候选的多老师"逐位一致 (旧路径没被换口径) */
            RL::BCSample a1, a2;
            const bool okA = BC::sampleFrom(agent, pos, color, m0, a1);
            std::vector<Step> one;
            std::vector<float> oneP;
            one.push_back(m0); oneP.push_back(1.0f);
            const bool okB = BC::sampleFrom(agent, pos, color, one, oneP, a2);
            CHECK(okA && okB, "单老师/多老师: 两条路都能造出样本");
            bool same = (a1.targetIdx == a2.targetIdx)
                        && (a1.targetProb == a2.targetProb)
                        && (a1.legalIdx == a2.legalIdx)
                        && (a1.posHash == a2.posHash);
            CHECK(same, "单老师重载 == 单候选多老师重载 (one-hot 路径逐位不变)");
            CHECK(a1.targetProb.size() == 1 && std::fabs((double)a1.targetProb[0] - 1.0) < 1e-6,
                  "one-hot 样本: 只有一项且权重为 1");
        }
    }

    /* ---- (d) CE 的下界就是 H(t): CE = H(t) + KL(t‖π) ---- */
    {
        const int A = 5;
        RL::Tensor pi(A, 1), target(A, 1);
        /* 合法集 = {0,1,2,3,4} 全用上 (掩码不影响这条等式), 目标是一个三项分布 */
        target.fill(0.0f);  pi.fill(0.0f);
        target[0] = 0.5f; target[1] = 0.25f; target[2] = 0.25f;
        pi[0] = 0.2f; pi[1] = 0.3f; pi[2] = 0.1f; pi[3] = 0.35f; pi[4] = 0.05f;

        double h = 0.0, kl = 0.0;
        for (int a = 0; a < A; a++) {
            const double t = (double)target[a];
            const double p = (double)pi[a];
            if (t > 0.0) { h -= t * std::log(t); kl += t * std::log(t / p); }
        }
        const double ce = RL::maskedCrossEntropy(pi, target);
        std::printf("    CE = %.6f, H(t) = %.6f, KL = %.6f (H+KL = %.6f)\n",
                    ce, h, kl, h + kl);
        CHECK(std::fabs(ce - (h + kl)) < 1e-6, "掩码 CE 与软目标一致: CE == H(t) + KL(t‖π)");
        /* π == t 时 CE 恰好落在下界上 (这条是"CE 不可能降到 0"的数值证据) */
        RL::Tensor piExact(A, 1);
        piExact.fill(0.0f);
        for (int a = 0; a < A; a++) { piExact[a] = target[a]; }
        CHECK(std::fabs(RL::maskedCrossEntropy(piExact, target) - h) < 1e-6,
              "π == t 时 CE 恰好等于 H(t) (软目标的 CE 下界)");
        RL::Tensor oneHot(A, 1);
        oneHot.fill(0.0f); oneHot[0] = 1.0f;
        /*
           "只看 argmax 那一项" 的口径会算成 −log π(argmax); 软目标是**整个支撑集**求和,
           所以它严格更大 (π 在支撑集上不是一个点)。这条盯的正是"评估口径换了一半" ——
           metrics 里的 CE 一旦退回 one-hot 写法, 软目标那一臂的读数会被系统性压低。
        */
        const double ceArgmaxOnly = -std::log((double)oneHot[0] + 1e-8);
        const double ceFull = RL::maskedCrossEntropy(oneHot, target);
        std::printf("    软目标 CE = %.6f > 只看 argmax 的 %.6f\n", ceFull, ceArgmaxOnly);
        CHECK(ceFull > ceArgmaxOnly + 1e-6,
              "软目标: CE 是**整个支撑集**上的 −Σt·log π (不是只看 argmax 那一项)");
        CHECK(ceFull > h, "软目标: CE 永远不低于 H(t) (下界)");
    }
}

/* ============================================================
 *  [10] AWR (Advantage-Weighted Regression)
 * ============================================================
 *  [2026-12-18 §T2] 四条承诺, 每条一个闸门 (默认路径逐位不变是第四条):
 *    1. 加权 CE 的梯度就是 `w·(p − t)` (解析, 不是"看起来像");
 *    2. 权重 = exp(clamp(A/β)), 端点必须真的被打到 (β 小 ⇒ 饱和) 或真的≈1 (β 大);
 *    3. 没有完整合法集的样本**跳过并计数**, 且整批都跳过时**不动优化器**;
 *    4. 端到端: β→∞ (权重≈1) 时 AWR 退化成 BC ⇒ P(老师) 一样能过拟合到 > 0.9。
 */
static void testAwr()
{
    std::printf("\n[10] AWR: 加权 CE 的梯度 / exp(A/β) 权重与端点 / 跳过与空批\n");
    RL::Random::setSeed(27182u);

    Chess env;
    env.reset();

    /* ---- 造样本 ---- */
    int illegal = 0;
    std::vector<RL::BCSample> set;
    {
        PPOMCTSAgent lab(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                         RL::PPO::Backbone::MlpExperts);
        set = label(lab, 3, 2, 4, 77u, illegal);
    }
    CHECK(set.size() >= 2, "造出 ≥2 条样本 (AWR 的素材)");

    /* ---- (1) 加权 dlogit 的解析闸门: w=4 必须**恰好**是 w=1 的四倍 ---- */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        const RL::BCSample &s0 = set[0];
        std::vector<float> p1, p4;
        g.ppo.gradProbe = &p1;
        g.ppo.bcGradSparse(s0.state, s0.legalIdx, s0.targetIdx, s0.targetProb, 1.0f);
        g.ppo.gradProbe = &p4;
        g.ppo.bcGradSparse(s0.state, s0.legalIdx, s0.targetIdx, s0.targetProb, 4.0f);
        g.ppo.gradProbe = nullptr;
        CHECK(!p1.empty() && p1.size() == p4.size(), "gradProbe 拿到了两条同长度的梯度");
        double worst = 0.0;
        int worstI = -1;
        float worstA = 0.0f, worstB = 0.0f;
        for (std::size_t i = 0; i + 1 < p1.size(); i += 2) {
            const double want = 4.0 * (double)p1[i + 1];
            const double got = (double)p4[i + 1];
            const double d = std::fabs(got - want);
            if (d > worst) { worst = d; worstI = (int)(i / 2); worstA = (float)want; worstB = (float)got; }
        }
        std::printf("    w=4 与 4×w=1 的最大差 = %.3e (最坏点 i=%d: %.6f vs %.6f)\n",
                    worst, worstI, (double)worstA, (double)worstB);
        CHECK(worst < 1e-6, "dlogit(w=4) == 4×dlogit(w=1) (加权 CE 的梯度 = w·(p − t))");

        /* w=1.0f 走的是**未加权**分支 ⇒ 与不传 weight 的默认调用逐位相同 */
        std::vector<float> pd;
        g.ppo.gradProbe = &pd;
        g.ppo.bcGradSparse(s0.state, s0.legalIdx, s0.targetIdx, s0.targetProb);
        g.ppo.gradProbe = nullptr;
        bool same = (pd.size() == p1.size());
        for (std::size_t i = 0; same && i < pd.size(); i++) { if (pd[i] != p1[i]) { same = false; } }
        CHECK(same, "weight 默认值 == 1.0f, 且与改动前的 dlogit/probs **逐位**相同");

        /* w ≤ 0 的样本在 AWR 目标里"不该学" ⇒ 丢弃 + 计数 */
        const long long miss0 = g.ppo.bcTargetMisses;
        const long long sp0 = g.ppo.bcSamples;
        const RL::PPO::BcOutcome oc =
            g.ppo.bcGradSparse(s0.state, s0.legalIdx, s0.targetIdx, s0.targetProb, 0.0f);
        CHECK(oc == RL::PPO::BcOutcome::TargetMissed, "w=0 的样本被判成 TargetMissed");
        CHECK(g.ppo.bcSamples == sp0 && g.ppo.bcTargetMisses == miss0,
              "w=0 不计进 bcSamples 与 bcTargetMisses (它既没学也不是目标落空)");
    }

    /* ---- (2) 权重端点: β 大 ⇒ ≈1; β 小 ⇒ 两端都打到 exp(±clip) ---- */
    /* 每条样本各入两遍, 价值目标 +1 / −1 ⇒ 优势有正有负, 权重两端才都会被抽到 */
    auto fillPool = [&](PPOMCTSAgent &g) {
        for (std::size_t i = 0; i < set.size(); i++) {
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb,
                            1.0f, set[i].legalIdx, std::vector<float>());
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb,
                            -1.0f, set[i].legalIdx, std::vector<float>());
        }
    };
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        fillPool(g);
        CHECK(g.ppo.replaySize() == 2 * set.size(), "回放池装进了全部样本 (每条 +1/−1 各一遍)");
        /* ⚠ `awrLearnFromReplay` 要求 pool >= batch (与 learnFromReplay 同一前置条件) */
        const int batch = (int)g.ppo.replaySize(), epochs = 20;
        const bool ok = g.ppo.awrLearnFromReplay((std::size_t)batch, epochs, 0.001f,
                                                 /*beta*/ 1.0e6f, /*clip*/ 5.0f);
        CHECK(ok, "β=1e6 的 AWR 跑通");
        const double wMean = (g.ppo.awrSamples > 0)
                                 ? (g.ppo.awrWeightSum / (double)g.ppo.awrSamples) : 0.0;
        std::printf("    β=1e6: 样本 %lld 条 (期望 %d), 权重 min %.6f max %.6f 均值 %.6f\n",
                    g.ppo.awrSamples, batch * epochs,
                    g.ppo.awrWeightMin, g.ppo.awrWeightMax, wMean);
        CHECK(g.ppo.awrSamples == (long long)batch * epochs,
              "β=1e6: 参与更新的样本数 == batch×epochs (一条都没丢)");
        CHECK(std::fabs(g.ppo.awrWeightMin - 1.0) < 1e-3 &&
                  std::fabs(g.ppo.awrWeightMax - 1.0) < 1e-3,
              "β=1e6 ⇒ 权重两端都 ≈ 1 (AWR 退化成 BC)");
    }
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        fillPool(g);
        const int batch = (int)g.ppo.replaySize(), epochs = 20;
        const float clip = 3.0f;
        const bool ok = g.ppo.awrLearnFromReplay((std::size_t)batch, epochs, 0.001f,
                                                 /*beta*/ 0.001f, clip);
        CHECK(ok, "β=0.001 的 AWR 跑通");
        if (!ok) {
            std::printf("    ⚠ β=0.001 那一臂没跑通 (pool=%zu, batch=%d)\n",
                        g.ppo.replaySize(), batch);
        }
        const double hi = std::exp((double)clip), lo = std::exp(-(double)clip);
        std::printf("    β=0.001 clip=%.1f: 权重 min %.6f (下端点 %.6f) max %.6f (上端点 %.6f)\n",
                    (double)clip, g.ppo.awrWeightMin, lo, g.ppo.awrWeightMax, hi);
        CHECK(std::fabs(g.ppo.awrWeightMax - hi) / hi < 2e-3,
              "β 很小时上端点**真的**被裁到 exp(+clip)");
        CHECK(std::fabs(g.ppo.awrWeightMin - lo) / lo < 5e-2,
              "β 很小时下端点**真的**被裁到 exp(−clip)");
        const double wMean = g.ppo.awrWeightSum / (double)g.ppo.awrSamples;
        std::printf("    权重均值 %.4f (两端都在 ⇒ 批平均权重不是 1)\n", wMean);
        CHECK(wMean > 1.0, "优势有正有负时批平均权重 > 1 (读数与「两端饱和」一致)");
    }

    /* ---- (2b) [2026-12-19 §T24] AWR 批读数 + 可换的优势基线 (awrAdvBaselineRate) ----
       为什么要有这一段: "AWR 顺带训 critic" 在实测里让读数掉 32~40pp (critic 冻结的对照臂
       只动 +1.7pp), 候选机制是 V 拟合上 G ⇒ |G−V|→0 ⇒ w→1.0 ⇒ AWR 退化成**无权重** BC。
       要判这件事必须先把读数打出来 (awrLast*), 并且要能把"经 V 耦合"与"critic 的批回归"
       分开测 (emaRate>0 ⇒ 基线换成不走 critic 的 EMA)。
       这里用**解析值**钉住: pool 只有 1 条 (G=+1), batch=1, epochs=1 ⇒
         * 默认 (rate=0): A = G − V, `awrLastVMean` 必须等于**更新前**的 V;
         * rate>0: 直接把 `awrRefV` 摆成 0.25 且 count=1 ⇒ A = 1 − 0.25 = 0.75 ⇒
           w = exp(0.75/β) 是个解析数, 且 ref 事后被更新成 G。
    */
    {
        /* (2b-1) 默认口径 (基线 = critic): 读数写到位, 且 V 读的是**更新前**的值 */
        {
            PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                           RL::PPO::Backbone::MlpExperts);
            g.ppo.addReplay(set[0].state, set[0].targetIdx, set[0].targetProb, 1.0f,
                            set[0].legalIdx, std::vector<float>());
            const float v0 = g.ppo.value(set[0].state);
            const bool ok = g.ppo.awrLearnFromReplay(1, 1, 0.001f, /*beta*/ 0.5f, 5.0f);
            CHECK(ok, "[§T24] 默认口径 AWR 跑通");
            std::printf("    [§T24] 默认: N=%lld | w [%.6f, %.6f] 均值 %.6f | "
                        "|G−V| 均值 %.6f (G %.6f, V %.6f, 更新前 V %.6f)\n",
                        g.ppo.awrLastCount, g.ppo.awrLastWMin, g.ppo.awrLastWMax,
                        g.ppo.awrLastWMean, g.ppo.awrLastAdvAbsMean,
                        g.ppo.awrLastGMean, g.ppo.awrLastVMean, (double)v0);
            CHECK(g.ppo.awrLastCount == 1, "[§T24] 批读数记到 1 条样本");
            CHECK(std::fabs(g.ppo.awrLastGMean - 1.0) < 1e-6, "[§T24] G 均值就是目标本身");
            CHECK(std::fabs(g.ppo.awrLastVMean - (double)v0) < 1e-5,
                  "[§T24] V 读的是**更新前**的 critic 输出 (批尾回归不能污染本批的 A)");
            CHECK(std::fabs(g.ppo.awrLastAdvAbsMean - std::fabs(1.0 - (double)v0)) < 1e-5,
                  "[§T24] |G−V| 均值与 |目标 − 更新前 V| 一致");
        }
        /* (2b-2) 换成 EMA 基线: w 变成解析数 exp((G − ref)/β), ref 事后更新成 G */
        {
            PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                           RL::PPO::Backbone::MlpExperts);
            g.ppo.addReplay(set[0].state, set[0].targetIdx, set[0].targetProb, 1.0f,
                            set[0].legalIdx, std::vector<float>());
            const float beta = 0.5f;
            g.ppo.awrAdvBaselineRate = 1.0f;     /* rate=1 ⇒ ref 事后直接变成 G */
            g.ppo.awrRefV = 0.25;                /* 假装前面已经见过一个样本 */
            g.ppo.awrRefVCount = 1;
            const bool ok = g.ppo.awrLearnFromReplay(1, 1, 0.001f, beta, 5.0f);
            CHECK(ok, "[§T24] EMA 基线口径 AWR 跑通");
            const double wantW = std::exp((1.0 - 0.25) / (double)beta);   /* exp(1.5) */
            std::printf("    [§T24] EMA 基线: w [%.6f, %.6f] 均值 %.6f (解析 %.6f) | "
                        "|G−ref| 均值 %.6f (解析 0.75) | ref %.6f\n",
                        g.ppo.awrLastWMin, g.ppo.awrLastWMax, g.ppo.awrLastWMean, wantW,
                        g.ppo.awrLastAdvAbsMean, g.ppo.awrRefV);
            CHECK(std::fabs(g.ppo.awrLastWMean - wantW) / wantW < 1e-5,
                  "[§T24] rate=1 时 w == exp((G − ref)/β) (解析值 exp(1.5)=4.481689)");
            CHECK(std::fabs(g.ppo.awrLastAdvAbsMean - 0.75) < 1e-6,
                  "[§T24] |G−ref| 均值 == 0.75 (基线真的不是 critic)");
            CHECK(std::fabs(g.ppo.awrRefV - 1.0) < 1e-9,
                  "[§T24] rate=1 ⇒ ref 事后被更新成本样本的 G");
            /* 紧接着再来一批: ref 已是 G ⇒ A=0 ⇒ w=1.0 (端点塌到 1 的样子就看这两行) */
            const bool ok2 = g.ppo.awrLearnFromReplay(1, 1, 0.001f, beta, 5.0f);
            CHECK(ok2, "[§T24] 第二批跑通");
            CHECK(std::fabs(g.ppo.awrLastWMean - 1.0) < 1e-6,
                  "[§T24] ref 追上 G 之后 w 恰好 1.0 —— 这就是权重塌陷的形状");
            CHECK(g.ppo.awrLastAdvAbsMean < 1e-9, "[§T24] 塌陷时 |G−ref| == 0");
        }
    }

    /* ---- (3) 没有完整合法集的样本: 跳过 + 计数 + **不动优化器** ---- */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        g.ppo.addReplay(set[0].state, set[0].targetIdx, set[0].targetProb, 1.0f,
                        std::vector<int>() /* 没有合法集 */, std::vector<float>());
        const long long steps0 = g.ppo.bcSteps;
        const long long samples0 = g.ppo.bcSamples;
        /* pool = 1 ⇒ batch 只能取 1 (前置条件 pool >= batch), 靠 epochs 攒出 8 次抽取 */
        const bool ok = g.ppo.awrLearnFromReplay(1, 8, 0.001f, 1.0f, 5.0f);
        CHECK(ok, "全是无合法集样本时也返回 true (只是没学到东西)");
        CHECK(g.ppo.awrSkippedNoLegal == 8, "无合法集的样本被**逐条**跳过并计数 (1×8=8)");
        CHECK(g.ppo.awrSamples == 0, "没有任何样本参与更新");
        CHECK(g.ppo.bcSteps == steps0, "整批都被跳过时**优化器一步都不走** (bcSteps 不变)");
        CHECK(g.ppo.bcSamples == samples0, "bcSamples 不变 (不会虚报学了一轮)");
    }

    /* ---- (4) 端到端: β→∞ 时 AWR == BC, 一样能过拟合到 P(老师) > 0.9 ---- */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        std::vector<RL::BCSample> one(1, set[0]);
        g.ppo.addReplay(set[0].state, set[0].targetIdx, set[0].targetProb, 1.0f,
                        set[0].legalIdx, std::vector<float>());
        BC::Metrics before, after;
        BC::evaluate(g, one, before);
        for (int it = 0; it < 200; it++) {
            g.ppo.awrLearnFromReplay(1, 1, 0.02f, /*beta*/ 1.0e6f, /*clip*/ 5.0f);
        }
        BC::evaluate(g, one, after);
        std::printf("    AWR(β=1e6): P(老师) %.5f -> %.5f, CE %.4f -> %.4f (样本 %lld 条)\n",
                    before.pTeacher, after.pTeacher, before.ce, after.ce, g.ppo.awrSamples);
        CHECK(after.pTeacher > 0.9, "AWR 把 P(老师) 推到 > 0.9 (梯度路径真的在改策略)");
        CHECK(after.ce < 0.15, "AWR 的 CE -> 接近 0");
        /* 加权 CE 账本: w≈1 时 awrLossSum 与 bc 的 CE 账本同量级 */
        const double avgWce = g.ppo.awrLossSum / (double)g.ppo.awrSamples;
        const double avgW = g.ppo.awrWeightSum / (double)g.ppo.awrSamples;
        std::printf("    Σ(w·CE)=%.4f, Σw=%.1f ⇒ 加权批平均 CE=%.4f, 平均权重=%.4f\n",
                    g.ppo.awrLossSum, g.ppo.awrWeightSum, avgWce, avgW);
        CHECK(avgWce > 0.0 && avgW > 0.0, "加权 CE 账本有读数 (不是 0 —— 不是空账)");
    }
}

/* ============================================================
 *  [11] 辅助任务"站在对方位置思考决策"（对手决策预测, §T5）
 * ============================================================
 *  四条承诺:
 *    1. 默认 (环境变量不设) ⇒ 头**不建**、`paramCount()` 不变 (权重文件格式不变);
 *    2. 开了 ⇒ 头建出来 (`auxOppHeadEnabled`), 且**不进** `paramCount()` (不进权重文件);
 *    3. 目标落空的样本**跳过并计数**, 不学 (与 bcGradSparse 同一条纪律);
 *    4. 端到端: 辅助 CE **真的降** (头在自己学 —— 不降就说明优化器没走到它);
 *    5. 系数为 0 时一条辅助样本都不走 (与改动前逐位相同)。
 */
static void testAuxOpp()
{
    std::printf("\n[11] 辅助任务（对手决策预测）: 建头/不进权重格式/跳过/真的在学\n");
    RL::Random::setSeed(16180u);

    Chess env;
    env.reset();

    /* 先把"没开辅助头"的对照 agent 造出来 (此时环境变量还没设) */
    long long baseParams = 0;
    {
        PPOMCTSAgent twin(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                          RL::PPO::Backbone::MlpExperts);
        baseParams = twin.ppo.paramCount();
        CHECK(!twin.ppo.auxOppHeadEnabled(), "默认: 辅助头**没有**建出来");
        CHECK(twin.ppo.auxOppParamCount() == 0, "默认: 辅助头参数量读数 == 0");
        CHECK(twin.auxOppCoef == 0.0f, "默认: agent 侧辅助系数 == 0");
    }

    /* 环境变量必须在**构造前**设 (头是建网时决定的层) */
#if defined(_MSC_VER)
    _putenv_s("CHESS_PPO_AUX_OPP", "0.5");
#else
    setenv("CHESS_PPO_AUX_OPP", "0.5", 1);
#endif
    int illegal = 0;
    std::vector<RL::BCSample> set;
    {
        PPOMCTSAgent lab(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                         RL::PPO::Backbone::MlpExperts);
        set = label(lab, 3, 2, 4, 91u, illegal);
    }
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(g.ppo.auxOppHeadEnabled(), "CHESS_PPO_AUX_OPP>0 ⇒ 辅助头建出来了");
        CHECK(g.auxOppCoef == 0.5f && g.ppo.auxOppCoef == 0.5f,
              "环境变量同时把 agent 侧与 PPO 侧的系数设成 0.5");
        const long long wantAux = (long long)PPOMCTSAgent::ACTION_DIM * 16 +
                                  (long long)PPOMCTSAgent::ACTION_DIM;
        std::printf("    辅助头参数量 %lld (解析值 %lld), paramCount %lld (对照 %lld)\n",
                    g.ppo.auxOppParamCount(), wantAux,
                    g.ppo.paramCount(), baseParams);
        CHECK(g.ppo.auxOppParamCount() == wantAux,
              "辅助头 = 一层 Linear(hidden→actionDim)（多一个 bias）");
        CHECK(g.ppo.paramCount() == baseParams,
              "辅助头**不进** paramCount ⇒ 权重文件格式不变（不会被存盘）");

        /* ---- (3) 目标没落在合法集里 ⇒ 跳过并计数 ---- */
        g.ppo.addReplay(set[0].state, set[0].targetIdx, set[0].targetProb, 1.0f,
                        set[0].legalIdx, std::vector<float>(),
                        set[0].legalIdx,                       /* 对手合法集: 复用本步的 */
                        std::vector<int>(1, 999999),           /* 不可能在合法集里 */
                        std::vector<float>(1, 1.0f));
        const long long skip0 = g.ppo.auxOppSkipped;
        const long long aux0 = g.ppo.auxOppSamples;
        g.ppo.awrLearnFromReplay(1, 4, 0.001f, 1.0e6f, 5.0f);
        std::printf("    目标落空: auxOppSkipped %lld -> %lld, auxOppSamples %lld -> %lld\n",
                    skip0, g.ppo.auxOppSkipped, aux0, g.ppo.auxOppSamples);
        CHECK(g.ppo.auxOppSkipped > skip0, "目标落空的辅助样本被跳过并计数");
        CHECK(g.ppo.auxOppSamples == aux0, "落空的样本**没有**算成一次辅助更新");
    }

    /* ---- (4) 端到端: 辅助 CE 真的降 ---- */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        /* 每条样本的"对手目标"就取另一条样本的着法 (合法集用对应那条的合法集) */
        for (std::size_t i = 0; i < set.size(); i++) {
            const std::size_t j = (i + 1) % set.size();
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb, 1.0f,
                            set[i].legalIdx, std::vector<float>(),
                            set[j].legalIdx, set[j].targetIdx, set[j].targetProb);
        }
        const int batch = (int)g.ppo.replaySize();
        double firstCe = -1.0, lastCe = -1.0;
        long long firstN = 0, lastN = 0;
        for (int it = 0; it < 30; it++) {
            const long long n0 = g.ppo.auxOppSamples;
            const double l0 = g.ppo.auxOppLossSum;
            g.ppo.awrLearnFromReplay((std::size_t)batch, 1, 0.02f, 1.0e6f, 5.0f);
            const long long dn = g.ppo.auxOppSamples - n0;
            const double dl = g.ppo.auxOppLossSum - l0;
            const double ce = (dn > 0) ? (dl / (double)dn) : -1.0;
            if (it == 0) { firstCe = ce; firstN = dn; }
            lastCe = ce; lastN = dn;
        }
        std::printf("    辅助 CE: 首批 %.4f (样本 %lld) -> 末批 %.4f (样本 %lld)（30 步之后）\n",
                    firstCe, firstN, lastCe, lastN);
        CHECK(firstCe > 0.0 && lastCe > 0.0, "辅助 CE 有读数 (不是空账)");
        CHECK(lastCe < firstCe * 0.9,
              "辅助 CE 真的在降 (>10%): 辅助头的优化器确实走到了它");
    }

    /* ---- (5) 系数 0: 一条辅助目标都不走 ---- */
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        g.ppo.auxOppCoef = 0.0f;    /* 头建了, 但系数是 0 */
        for (std::size_t i = 0; i < set.size(); i++) {
            const std::size_t j = (i + 1) % set.size();
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb, 1.0f,
                            set[i].legalIdx, std::vector<float>(),
                            set[j].legalIdx, set[j].targetIdx, set[j].targetProb);
        }
        g.ppo.awrLearnFromReplay((std::size_t)g.ppo.replaySize(), 2, 0.001f, 1.0e6f, 5.0f);
        std::printf("    系数 0: auxOppSamples=%lld, auxOppLossSum=%.4f\n",
                    g.ppo.auxOppSamples, g.ppo.auxOppLossSum);
        CHECK(g.ppo.auxOppSamples == 0 && g.ppo.auxOppLossSum == 0.0,
              "系数 0 ⇒ 辅助损失一分钱都不算 (与改动前同一条路径)");
    }

#if defined(_MSC_VER)
    _putenv_s("CHESS_PPO_AUX_OPP", "");
#else
    unsetenv("CHESS_PPO_AUX_OPP");
#endif
}

/* ============================================================
 *  [12] 另外两个辅助任务（局面评估预测 / 危险棋子预测）+ SFT→RL 退火
 * ============================================================
 *  承诺:
 *    1. 两个头都是"构造时决定"的层; 默认不建; 建了也**不进** `paramCount()`
 *       (局面评估头 = h+1 = 17 参数; 危险棋子头 = 90h+90 = 1530 参数 @h=16 —— 逐格 sigmoid);
 *    2. 局面评估预测的损失 (Φ(s_t) 的 MSE) 真的降;
 *    3. 危险棋子预测（= 我方将要被吃的棋子, 逐格多标签 BCE）的损失真的降;
 *    4. 非法目标 (NaN / 越界格子) 跳过并计数, 不学;
 *    5. 退火: `awrBetaEffective()` 从 `awrBetaStart` 线性降到 `awrBeta`
 *       (按 totalEpisodes), 默认 **不退火** ⇒ 与改动前逐位相同。
 */
static void setEnv(const char *name, const char *val)
{
#if defined(_MSC_VER)
    _putenv_s(name, val);
#else
    if (val == nullptr || *val == '\0') { unsetenv(name); }
    else { setenv(name, val, 1); }
#endif
}

static void testAuxEvalDangerAndAnneal()
{
    std::printf("\n[12] 辅助任务（局面评估预测/危险棋子预测）+ SFT→RL 退火\n");
    RL::Random::setSeed(3141592u);

    Chess env;
    env.reset();
    const int H = 16;

    long long baseParams = 0;
    {
        PPOMCTSAgent twin(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                          RL::PPO::Backbone::MlpExperts);
        baseParams = twin.ppo.paramCount();
        CHECK(!twin.ppo.auxEvalHeadEnabled() && !twin.ppo.auxDangerHeadEnabled(),
              "默认: 局面评估头与危险棋子头**都没有**建");
        CHECK(twin.ppo.auxEvalParamCount() == 0 && twin.ppo.auxDangerParamCount() == 0,
              "默认: 两个头的参数量读数都是 0");
        CHECK(twin.auxEvalCoef == 0.0f && twin.auxDangerCoef == 0.0f,
              "默认: agent 侧两个系数都是 0");
    }

    setEnv("CHESS_PPO_AUX_EVAL", "0.25");
    setEnv("CHESS_PPO_AUX_DANGER", "0.25");
    int illegal = 0;
    std::vector<RL::BCSample> set;
    {
        PPOMCTSAgent lab(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                         RL::PPO::Backbone::MlpExperts);
        set = label(lab, 3, 2, 4, 55u, illegal);
    }
    {
        PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(g.ppo.auxEvalHeadEnabled() && g.ppo.auxDangerHeadEnabled(),
              "CHESS_PPO_AUX_EVAL / _DANGER > 0 ⇒ 两个头都建出来了");
        std::printf("    局面评估头 %lld 参数 (解析 %d), 危险棋子头 %lld 参数 (解析 %d),"
                    " paramCount %lld (对照 %lld)\n",
                    g.ppo.auxEvalParamCount(), H + 1,
                    g.ppo.auxDangerParamCount(), 91 * (H + 1),
                    g.ppo.paramCount(), baseParams);
        CHECK(g.ppo.auxEvalParamCount() == (long long)(H + 1),
              "局面评估头 = 一层 Tanh(h→1)（多一个 bias）");
        CHECK(g.ppo.auxDangerParamCount() == (long long)(91 * (H + 1)),
              "危险棋子头 = 一层 Linear(h→91)（我方棋子格 ∪{不丢子} 的 softmax, 单类 CE）");
        CHECK(g.ppo.paramCount() == baseParams,
              "两个新头都**不进** paramCount ⇒ 权重文件格式仍然不变");

        /* 池: 每条样本带 Φ 目标 (交替 +0.5/−0.5) 与"我方将要被吃的棋子"格子集合
           [2026-12-19 §T1] 危险头现在走 **softmax (我方棋子格 ∪ {不丢子})**:
           掩码 = 3 格 (固定), 目标 = 其中一格 或 "不丢子"(-1)。 */
        std::vector<int> mask3;
        mask3.push_back(4); mask3.push_back(14); mask3.push_back(24);
        for (std::size_t i = 0; i < set.size(); i++) {
            const float pe = ((i % 2) == 0) ? 0.5f : -0.5f;
            std::vector<int> danger;
            int dtgt = -1;
            if ((i % 3) != 0) {
                dtgt = mask3[i % mask3.size()];
                danger.push_back(dtgt);
            }
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb, 1.0f,
                            set[i].legalIdx, std::vector<float>(),
                            std::vector<int>(), std::vector<int>(), std::vector<float>(),
                            /*hasPosEval*/ true, pe, /*hasDanger*/ true, danger,
                            mask3, dtgt);
        }
        const int batch = (int)g.ppo.replaySize();
        /*
           ⚠ 判据必须是**窗口平均**而不是单批读数: 每批只有 `batch`=3 条样本, 而主任务的
           骨干也在同步更新 ⇒ 单批读数会在 0.04~0.33 之间大幅抖动 (实测)。前 5 批的均值
           vs 最后 5 批的均值才是"头在学"的判据。
        */
        const int kWindow = 5;
        double firstEval = 0.0, lastEval = 0.0, firstDanger = 0.0, lastDanger = 0.0;
        int nFirst = 0, nLast = 0;
        const int kSteps = 40;
        for (int it = 0; it < kSteps; it++) {
            const long long e0 = g.ppo.auxEvalSamples, d0 = g.ppo.auxDangerSamples;
            const double el0 = g.ppo.auxEvalLossSum, dl0 = g.ppo.auxDangerLossSum;
            g.ppo.awrLearnFromReplay((std::size_t)batch, 1, 0.02f, 1.0e6f, 5.0f);
            const long long de = g.ppo.auxEvalSamples - e0;
            const long long dd = g.ppo.auxDangerSamples - d0;
            const bool inFirst = (it < kWindow);
            const bool inLast = (it >= kSteps - kWindow);
            if (de > 0 && dd > 0) {
                const double ve = (g.ppo.auxEvalLossSum - el0) / (double)de;
                const double vd = (g.ppo.auxDangerLossSum - dl0) / (double)dd;
                if (inFirst) { firstEval += ve; firstDanger += vd; nFirst++; }
                if (inLast) { lastEval += ve; lastDanger += vd; nLast++; }
            }
        }
        if (nFirst > 0) {
            firstEval /= (double)nFirst;
            firstDanger /= (double)nFirst;
        }
        if (nLast > 0) {
            lastEval /= (double)nLast;
            lastDanger /= (double)nLast;
        }
        std::printf("    局面评估 MSE: 前 %d 批均值 %.5f -> 后 %d 批均值 %.5f\n",
                    nFirst, firstEval, nLast, lastEval);
        std::printf("    危险棋子 CE : 前 %d 批均值 %.5f -> 后 %d 批均值 %.5f\n",
                    nFirst, firstDanger, nLast, lastDanger);
        CHECK(firstEval > 0.0 && lastEval < firstEval * 0.9,
              "局面评估预测的 MSE 真的在降 (窗口均值 -10% 以上)");
        CHECK(firstDanger > 0.0 && lastDanger < firstDanger * 0.9,
              "危险棋子预测的 CE 真的在降 (窗口均值 -10% 以上)");

        /* 非法目标: NaN 的 Φ / 越界格子 ⇒ 跳过并计数 */
        {
            const long long s0 = g.ppo.auxEvalSkipped, d0 = g.ppo.auxDangerSkipped;
            RL::PPO::BcAuxTargets bad;
            bad.hasPosEval = true;
            bad.posEvalTarget = std::nanf("");
            bad.auxEvalCoef = 0.25f;
            bad.hasDanger = true;
            bad.dangerMask = new std::vector<int>(1, 200);   /* 越界 (= 0..89 之外) */
            bad.dangerTarget = -1;
            bad.auxDangerCoef = 0.25f;
            g.ppo.bcGradSparse(set[0].state, set[0].legalIdx, set[0].targetIdx,
                               set[0].targetProb, 1.0f, bad);
            std::printf("    非法目标: evalSkipped %lld->%lld, dangerSkipped %lld->%lld\n",
                        s0, g.ppo.auxEvalSkipped, d0, g.ppo.auxDangerSkipped);
            CHECK(g.ppo.auxEvalSkipped == s0 + 1, "NaN 的 Φ 目标被跳过并计数");
            CHECK(g.ppo.auxDangerSkipped == d0 + 1, "越界的危险掩码被跳过并计数");
            delete bad.dangerMask;
            bad.dangerMask = nullptr;
            /*
               [§T1] 目标格**不在掩码里** ⇒ 也要丢弃并计数 (半份标签比没有更糟):
               掩码 = {4,14,24}, 目标 = 55。
            */
            const long long d1 = g.ppo.auxDangerSkipped;
            static std::vector<int> mask3b;
            mask3b.clear();
            mask3b.push_back(4); mask3b.push_back(14); mask3b.push_back(24);
            bad.dangerMask = &mask3b;
            bad.dangerTarget = 55;
            g.ppo.bcGradSparse(set[0].state, set[0].legalIdx, set[0].targetIdx,
                               set[0].targetProb, 1.0f, bad);
            CHECK(g.ppo.auxDangerSkipped == d1 + 1, "目标格不在掩码里 ⇒ 丢弃并计数");
        }
    }
    setEnv("CHESS_PPO_AUX_EVAL", "");
    setEnv("CHESS_PPO_AUX_DANGER", "");

    /* ---- (4-bis) [2026-12-19 §T2] 终局势能预测头: 建头 / 参数 / 真的在学 ---- */
    setEnv("CHESS_PPO_AUX_TERMEVAL", "0.25");
    {
        PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(g.ppo.auxTermEvalHeadEnabled() && !g.ppo.auxEvalHeadEnabled() &&
                  !g.ppo.auxOppHeadEnabled() && !g.ppo.auxDangerHeadEnabled(),
              "只开终局势能头 (其余三个不建)");
        CHECK(g.ppo.auxTermEvalParamCount() == (long long)(H + 1),
              "终局势能头 = 一层 Tanh(h→1)（与局面评估头同构, 17 参数 @h=16）");
        CHECK(g.ppo.paramCount() == baseParams,
              "终局势能头也**不进** paramCount ⇒ 权重文件格式不变");
        CHECK(g.auxTermEvalCoef == 0.25f && g.ppo.auxTermEvalCoef == 0.25f,
              "环境变量把 agent 侧与 PPO 侧的系数都设成 0.25");
        for (std::size_t i = 0; i < set.size(); i++) {
            const float te = ((i % 2) == 0) ? 0.8f : -0.8f;
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb, 1.0f,
                            set[i].legalIdx, std::vector<float>(),
                            std::vector<int>(), std::vector<int>(), std::vector<float>(),
                            false, 0.0f, false, std::vector<int>(), std::vector<int>(), -1,
                            /*hasTermEval*/ true, te);
        }
        const int batch = (int)g.ppo.replaySize();
        double firstTe = 0.0, lastTe = 0.0;
        int nF = 0, nL = 0;
        const int kW2 = 5, kS2 = 40;
        for (int it = 0; it < kS2; it++) {
            const long long t0 = g.ppo.auxTermEvalSamples;
            const double l0 = g.ppo.auxTermEvalLossSum;
            g.ppo.awrLearnFromReplay((std::size_t)batch, 1, 0.02f, 1.0e6f, 5.0f);
            const long long dt = g.ppo.auxTermEvalSamples - t0;
            if (dt > 0) {
                const double v = (g.ppo.auxTermEvalLossSum - l0) / (double)dt;
                if (it < kW2) { firstTe += v; nF++; }
                if (it >= kS2 - kW2) { lastTe += v; nL++; }
            }
        }
        if (nF > 0) { firstTe /= (double)nF; }
        if (nL > 0) { lastTe /= (double)nL; }
        std::printf("    终局势能 MSE: 前 %d 批均值 %.5f -> 后 %d 批均值 %.5f\n",
                    nF, firstTe, nL, lastTe);
        CHECK(firstTe > 0.0 && lastTe < firstTe * 0.9,
              "终局势能预测的 MSE 真的在降 (窗口均值 -10% 以上)");
        /* 非有限目标要跳过并计数 */
        {
            const long long s0 = g.ppo.auxTermEvalSkipped;
            RL::PPO::BcAuxTargets bad;
            bad.hasTermEval = true;
            bad.termEvalTarget = std::nanf("");
            bad.auxTermEvalCoef = 0.25f;
            g.ppo.bcGradSparse(set[0].state, set[0].legalIdx, set[0].targetIdx,
                               set[0].targetProb, 1.0f, bad);
            CHECK(g.ppo.auxTermEvalSkipped == s0 + 1, "NaN 的终局势能目标被跳过并计数");
        }
    }
    setEnv("CHESS_PPO_AUX_TERMEVAL", "");

    /* ---- (4-ter) [2026-12-19 §T3/§T5] 战术事件头 (4 类) + 终局方式头 (5 类) ---- */
    setEnv("CHESS_PPO_AUX_TACTICS", "0.25");
    setEnv("CHESS_PPO_AUX_END", "0.25");
    {
        PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(g.ppo.auxTacticsHeadEnabled() && g.ppo.auxEndHeadEnabled(),
              "§T3/§T5: 战术事件头 (h→4) 与终局方式头 (h→5) 都建出来了");
        std::printf("    战术事件头 %lld 参数 (解析 %d), 终局方式头 %lld 参数 (解析 %d)\n",
                    g.ppo.auxTacticsParamCount(), 4 * (H + 1),
                    g.ppo.auxEndParamCount(), 5 * (H + 1));
        CHECK(g.ppo.auxTacticsParamCount() == (long long)(4 * (H + 1)),
              "战术事件头 = 一层 Linear(h→4)（4 类）");
        CHECK(g.ppo.auxEndParamCount() == (long long)(5 * (H + 1)),
              "终局方式头 = 一层 Linear(h→5)（5 类）");
        CHECK(g.ppo.paramCount() == baseParams,
              "两个新头都**不进** paramCount ⇒ 权重文件格式不变");
        /* 池: 类别轮流取 (0..3 / 0..4) */
        for (std::size_t i = 0; i < set.size(); i++) {
            g.ppo.addReplay(set[i].state, set[i].targetIdx, set[i].targetProb, 1.0f,
                            set[i].legalIdx, std::vector<float>(),
                            std::vector<int>(), std::vector<int>(), std::vector<float>(),
                            false, 0.0f, false, std::vector<int>(), std::vector<int>(), -1,
                            false, 0.0f,
                            /*hasTactics*/ true, (int)(i % 4),
                            /*hasEnd*/ true, (int)(i % 5));
        }
        const int batch = (int)g.ppo.replaySize();
        /*
           ⚠ 判据用**更长的窗口 + 更小的 lr**: 4/5 类的 CE 在 40 步里会被共享 trunk 的抖动
           打断（实测 it=30 时 raw CE 已降到 0.41，it=35~38 又弹回 1.5~1.9 —— 那是主任务
           在这个 3 条样本的小池上过拟合导致的 h 抖动）。所以 lr 降到 0.01、步数 120、
           窗口 10，仍然比"前 10 批 vs 后 10 批"的均值。
        */
        double fT = 0.0, lT = 0.0, fE = 0.0, lE = 0.0;
        int nF = 0, nL = 0;
        const int kW3 = 10, kS3 = 120;
        for (int it = 0; it < kS3; it++) {
            const long long t0 = g.ppo.auxTacticsSamples, e0 = g.ppo.auxEndSamples;
            const double tl0 = g.ppo.auxTacticsLossSum, el0 = g.ppo.auxEndLossSum;
            g.ppo.awrLearnFromReplay((std::size_t)batch, 1, 0.01f, 1.0e6f, 5.0f);
            const long long dt = g.ppo.auxTacticsSamples - t0;
            const long long de = g.ppo.auxEndSamples - e0;
            if (dt > 0 && de > 0) {
                const double vt = (g.ppo.auxTacticsLossSum - tl0) / (double)dt;
                const double ve = (g.ppo.auxEndLossSum - el0) / (double)de;
                if (it < kW3) { fT += vt; fE += ve; nF++; }
                if (it >= kS3 - kW3) { lT += vt; lE += ve; nL++; }
            }
        }
        if (nF > 0) { fT /= (double)nF; fE /= (double)nF; }
        if (nL > 0) { lT /= (double)nL; lE /= (double)nL; }
        std::printf("    战术事件 CE: 前 %d 批 %.5f -> 后 %d 批 %.5f | "
                    "终局方式 CE: %.5f -> %.5f\n", nF, fT, nL, lT, fE, lE);
        CHECK(fT > 0.0 && lT < fT * 0.9, "战术事件预测 CE 真的在降 (窗口均值 -10% 以上)");
        CHECK(fE > 0.0 && lE < fE * 0.9, "终局方式预测 CE 真的在降 (窗口均值 -10% 以上)");
        /* 越界类别 ⇒ 跳过并计数 */
        {
            const long long s1 = g.ppo.auxTacticsSkipped, s2 = g.ppo.auxEndSkipped;
            RL::PPO::BcAuxTargets bad;
            bad.hasTactics = true;
            bad.tacticsClass = 9;       /* 合法只有 0..3 */
            bad.auxTacticsCoef = 0.25f;
            bad.hasEnd = true;
            bad.endClass = 9;           /* 合法只有 0..4 */
            bad.auxEndCoef = 0.25f;
            g.ppo.bcGradSparse(set[0].state, set[0].legalIdx, set[0].targetIdx,
                               set[0].targetProb, 1.0f, bad);
            CHECK(g.ppo.auxTacticsSkipped == s1 + 1, "越界的战术事件类别被跳过并计数");
            CHECK(g.ppo.auxEndSkipped == s2 + 1, "越界的终局方式类别被跳过并计数");
        }
    }
    setEnv("CHESS_PPO_AUX_TACTICS", "");
    setEnv("CHESS_PPO_AUX_END", "");

    /* ---- (4-quater) [2026-12-19 §T5] 终局方式的类别真值 (确定性: 手工 2 步轨迹) ---- */
    setEnv("CHESS_PPO_AUX_END", "0.25");
    {
        auto endClassOf = [&](bool isDraw, int drawReason, float outcome) {
            /* 返回 traj[0] 的终局方式类别; -1 = 这条样本没带目标 */
            PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                           RL::PPO::Backbone::MlpExperts);
            g.replayBatchSize = 0;
            g.ppo.clearReplay();
            g.mirrorAugment = false;
            RL::Tensor state((std::size_t)PPOMCTSAgent::STATE_DIM, 1);
            state.fill(0.0f);
            g.encodeState(state);
            RL::Tensor target((std::size_t)PPOMCTSAgent::ACTION_DIM, 1);
            target.fill(0.0f);
            target[10 * 90 + 30] = 1.0f;
            std::vector<RL::Step> traj;
            traj.emplace_back(state, target, 0.0f);
            traj.back().potential = 0.2f;
            traj.emplace_back(state, target, 0.0f);
            traj.back().potential = -0.1f;
            g.commitEpisode(traj, outcome, nullptr, 0.0f, false,
                            /*outcomeAlreadyShaped*/ false, isDraw, drawReason);
            if (g.ppo.replaySize() == 0) { return -99; }
            const RL::PPO::ReplaySample &s = g.ppo.replay.front();
            return s.hasEnd ? s.endClass : -1;
        };
        const int win0 = endClassOf(false, -1, 1.0f);   /* 最后走子方赢 ⇒ 第 0 步与赢家同边 */
        const int rep = endClassOf(true, (int)Chess::DRAW_REPEAT, 0.0f);
        const int lim = endClassOf(true, (int)Chess::DRAW_NO_CAPTURE60, 0.0f);
        const int oth = endClassOf(true, -1, 0.0f);
        std::printf("    终局方式类别: 胜局(第0步) %d | 三次重复 %d | 限着 %d | 未给原因 %d\n",
                    win0, rep, lim, oth);
        CHECK(win0 == 0 || win0 == 1,
              "[§T5] 分胜负局给出 0/1 (我胜/我负, 由与赢家同边与否决定)");
        CHECK(rep == 2, "[§T5] DRAW_REPEAT ⇒ 类 2 (和·三次重复)");
        CHECK(lim == 3, "[§T5] DRAW_NO_CAPTURE60 ⇒ 类 3 (和·60 回合无吃子)");
        CHECK(oth == 4, "[§T5] 没给 drawReason 的和棋 ⇒ 类 4 (和·其它)");
    }
    setEnv("CHESS_PPO_AUX_END", "");

    /* ---- (5) SFT→RL 退火: awrBetaEffective() 的线性退火 ---- */
    {
        PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        g.awrBeta = 0.5f;
        g.awrBetaStart = 0.0f;
        g.awrAnnealEpisodes = 100;
        CHECK(g.awrBetaEffective() == 0.5f,
              "默认 (不提退火起点) ⇒ awrBetaEffective() == awrBeta, 与改动前逐位相同");
        g.awrBetaStart = 1.0e6f;
        g.totalEpisodes = 0;
        const float b0 = g.awrBetaEffective();
        g.totalEpisodes = 50;
        const float b50 = g.awrBetaEffective();
        g.totalEpisodes = 100;
        const float b100 = g.awrBetaEffective();
        g.totalEpisodes = 250;
        const float b250 = g.awrBetaEffective();
        std::printf("    β 退火 (起点 1e6 → 0.5, 100 局): ep0=%.3f ep50=%.3f ep100=%.3f ep250=%.3f\n",
                    (double)b0, (double)b50, (double)b100, (double)b250);
        CHECK(std::fabs((double)b0 - 1.0e6) < 1.0, "ep0 ⇒ β == 起点 (纯监督那一端)");
        CHECK(std::fabs((double)b50 - 500000.25) < 1.0, "ep50 ⇒ 线性中点 500000.25");
        CHECK(std::fabs((double)b100 - 0.5) < 1e-6, "ep100 ⇒ β == awrBeta (退火到头)");
        CHECK(std::fabs((double)b250 - 0.5) < 1e-6, "超过退火窗口 ⇒ 夹在 awrBeta (不越界)");
        g.awrBeta = 0.0f;
        CHECK(!(g.awrBetaEffective() > 0.0f),
              "awrBeta<=0 (AWR 关) ⇒ 原样返回 <=0 ⇒ 仍然走老的 PPO 路径");
    }

    /* ---- (6) [2026-12-19 §T6] 辅助系数退火: 1 → 0 线性 ---- */
    {
        PPOMCTSAgent g(env, H, 0.99f, 0.001f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        g.auxAnnealEpisodes = 0;
        CHECK(g.auxCoefScaleEffective() == 1.0f,
              "默认 (不给退火局数) ⇒ 辅助系数因子恒 1.0f (逐位不变)");
        g.auxAnnealEpisodes = 100;
        g.totalEpisodes = 0;
        const float a0 = g.auxCoefScaleEffective();
        g.totalEpisodes = 25;
        const float a25 = g.auxCoefScaleEffective();
        g.totalEpisodes = 100;
        const float a100 = g.auxCoefScaleEffective();
        g.totalEpisodes = 500;
        const float a500 = g.auxCoefScaleEffective();
        std::printf("    辅助系数退火 (100 局): ep0=%.3f ep25=%.3f ep100=%.3f ep500=%.3f\n",
                    (double)a0, (double)a25, (double)a100, (double)a500);
        CHECK(a0 == 1.0f, "ep0 ⇒ 因子 1.0 (辅助全开)");
        CHECK(std::fabs((double)a25 - 0.75) < 1e-6, "ep25 ⇒ 0.75 (线性)");
        CHECK(a100 == 0.0f, "ep100 ⇒ 0 (交还给主损失)");
        CHECK(a500 == 0.0f, "超过窗口 ⇒ 夹在 0 (不越界成负)");
        /* 退火因子写进 ppo.auxCoefScale (唯一读取口) */
        g.auxOppCoef = 0.5f;
        g.ppo.auxOppCoef = 0.5f;
        g.totalEpisodes = 90;
        g.awrBeta = 0.5f;
        g.ppo.auxCoefScale = 1.0f;
        g.learnFromReplayDispatch();
        CHECK(std::fabs((double)g.ppo.auxCoefScale - 0.1) < 1e-6,
              "learnFromReplayDispatch() 把退火因子写进 ppo.auxCoefScale (ep90/100 ⇒ 0.1)");
    }
}

/* ============================================================
 *  [13] 端到端 (逐项验证): 真自对弈 → commitEpisode → 回放池 → AWR + 三个辅助头
 * ============================================================
 *  前面几节都是**单元级**闸门 (把样本手工塞进池子)。这一节走**生产线**:
 *  真跑 `trainSelfPlay` (真正的搜索 + commitEpisode + 学习), 于是它盯的是
 *  "目标到底有没有从 commitEpisode 一路填到 PPO 的辅助损失里"这条链 ——
 *  单元测试全绿而这条链断掉的情形(某处忘了填/被某个 if 短路)才是最难查的。
 *
 *  这一节专抓的一个坑 (本轮逐项验证抓到的):
 *    `danger` 目标要用到对手的着手列表, 而那份列表原来只在 `auxOppCoef != 0` 时摊开
 *    ⇒ **只开 AUX_DANGER** 时危险头一条目标都收不到, 且**不报错**。
 *    这里专门跑一个"只开 DANGER"的臂来钉住它。
 */
static void testEndToEndSelfPlay()
{
    std::printf("\n[13] 端到端: 真自对弈 → commitEpisode → 池子 → AWR + 三个辅助头\n");
    RL::Random::setSeed(20261218u);

    Chess env;
    env.reset();

    /* ---- (a) 三个辅助任务 + AWR 全开: 池子里三类目标都要有, 三个头都要吃到样本 ---- */
    setEnv("CHESS_PPO_AUX_OPP", "0.5");
    setEnv("CHESS_PPO_AUX_EVAL", "0.25");
    setEnv("CHESS_PPO_AUX_DANGER", "0.25");
    setEnv("CHESS_PPO_AUX_TERMEVAL", "0.25");
    setEnv("CHESS_PPO_AUX_TACTICS", "0.25");
    setEnv("CHESS_PPO_AUX_END", "0.25");
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.01f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(g.ppo.auxOppHeadEnabled() && g.ppo.auxEvalHeadEnabled() &&
                  g.ppo.auxDangerHeadEnabled(),
              "端到端: 三个辅助头都建出来了 (环境变量在构造前设)");
        g.awrBeta = 0.5f;
        g.replayBatchSize = 8;      /* 池子要 ≥ batch 才有更新 (默认 64 在 2 局短局里够不到) */
        g.replayEpochs = 1;
        g.openingPlies = 4;         /* 两局要是同一个开局, 池子里就是同一盘棋 */
        g.trainSelfPlay(2, 8, 20, /*verbose*/ false);
        std::printf("    自对弈 2 局 (8 模拟/步, ≤20 手): 池子 %lld 条, totalEpisodes=%d\n",
                    g.ppo.replaySize(), g.getTotalEpisodes());
        CHECK(g.getTotalEpisodes() >= 2, "真的提交了 ≥2 局 (commitEpisode 走到了)");
        CHECK(g.ppo.replaySize() >= 8, "回放池够大 (≥ 8 = replayBatchSize)");

        long long nOpp = 0, nEval = 0, nDanger = 0, nDangerHit = 0, nDangerCells = 0;
        long long nDangerMulti = 0, nMaskSum = 0, nTargetOk = 0, nNoDanger = 0;
        for (std::size_t i = 0; i < g.ppo.replay.size(); i++) {
            const RL::PPO::ReplaySample &s = g.ppo.replay[i];
            if (s.hasOppAux()) { nOpp++; }
            if (s.hasPosEval) { nEval++; }
            if (s.hasDanger) {
                nDanger++;
                if (!s.dangerCells.empty()) { nDangerHit++; }
                nDangerCells += (long long)s.dangerCells.size();
                if (s.dangerCells.size() > 1) { nDangerMulti++; }
                /* [§T1] softmax 口径: 合法集 = 我方棋子格; 目标要么在集里, 要么是 -1(不丢子) */
                nMaskSum += (long long)s.myCellMask.size();
                if (s.dangerTarget < 0) {
                    nNoDanger++;
                } else {
                    for (std::size_t k = 0; k < s.myCellMask.size(); k++) {
                        if (s.myCellMask[k] == s.dangerTarget) { nTargetOk++; break; }
                    }
                }
            }
        }
        std::printf("    池内目标: 对手决策 %lld / 局面评估 %lld / 危险棋子 %lld "
                    "(其中'将会丢子' %lld 条, 共 %lld 枚, 一次丢多枚的 %lld 条)\n",
                    nOpp, nEval, nDanger, nDangerHit, nDangerCells, nDangerMulti);
        if (nDanger > 0) {
            std::printf("    危险头 softmax 形状: 平均合法集 %.1f 类 (我方子数+1) | 目标'不丢子' %lld 条"
                        " | 目标在合法集内 %lld 条\n",
                        (double)nMaskSum / (double)nDanger, nNoDanger, nTargetOk);
        }
        CHECK(nOpp > 0, "commitEpisode 把**对手决策**目标填进了池子");
        CHECK(nEval > 0, "commitEpisode 把**局面评估**目标 (Φ) 填进了池子");
        CHECK(nDanger > 0, "commitEpisode 把**危险棋子**目标填进了池子");
        CHECK(nDangerHit > 0,
              "「我方将要被吃的棋子」真的会非空 (窗口内会丢子 —— 否则这个标签是退化的)");
        CHECK(nTargetOk == nDangerHit,
              "[§T1] 每个'会丢子'的目标格都落在合法集里 (掩码与目标同源, 不会 SelfInconsistent)");
        /*
           [§T2] 终局势能目标的**奇偶不变量**: 同一局里相邻两步的走子方互为对手 ⇒
           |target| 必须相等、符号必须相反（label_t = (L−t 偶 ? −Φ_N : +Φ_N)）。
        */
        /*
           [§T3/§T5] 战术事件 (4 类) 与终局方式 (5 类) 的目标必须真的进了池子:
           战术事件看"非零类"占比 (对手下一步真的会吃子/将军)、终局方式看类别取值是否合法。
        */
        {
            long long nTac = 0, nTacNonZero = 0, nEndSeen = 0, nEndBad = 0;
            long long endHist[5] = { 0, 0, 0, 0, 0 };
            for (std::size_t i = 0; i < g.ppo.replay.size(); i++) {
                const RL::PPO::ReplaySample &s = g.ppo.replay[i];
                if (s.hasTactics) {
                    nTac++;
                    if (s.tacticsClass != 0) { nTacNonZero++; }
                    if (s.tacticsClass < 0 || s.tacticsClass > 3) { nEndBad++; }
                }
                if (s.hasEnd) {
                    nEndSeen++;
                    if (s.endClass < 0 || s.endClass > 4) { nEndBad++; }
                    else { endHist[s.endClass]++; }
                }
            }
            std::printf("    战术事件目标 %lld 条 (非零类 %lld) | 终局方式目标 %lld 条 "
                        "(类分布 %lld/%lld/%lld/%lld/%lld)\n",
                        nTac, nTacNonZero, nEndSeen,
                        endHist[0], endHist[1], endHist[2], endHist[3], endHist[4]);
            CHECK(nTac > 0, "[§T3] commitEpisode 把**战术事件**目标填进了池子");
            CHECK(nTacNonZero > 0, "[§T3] 至少一部分样本的对手下一步真的会吃子/将军 (非退化)");
            CHECK(nEndBad == 0, "[§T3/§T5] 类别取值全部合法 (战术 0..3 / 终局 0..4)");
            CHECK(g.ppo.auxTacticsSamples > 0, "[§T3] 战术事件头在真训练里吃到了样本");
            /*
               [§T5] 终局方式**要求"这一局真的结束了"**: 截断局（手数上限）没有终局
               ⇒ 按契约不给这个目标（`outcomeAlreadyShaped=true` 那条）。20 手的短局
               通常就是截断, 所以这里只打印、不断言"一定有", 类别真值由 [12] 的
               `endClassOf()` 确定性检查覆盖。
            */
            std::printf("    [§T5] 这两局没有终局 (被手数上限截断 ⇒ 按契约不给终局方式目标)\n"
                        "          或是终局方式目标 %lld 条 (终局局数 = %lld)\n",
                        nEndSeen, nEndSeen);
        }
        {
            long long nTe = 0, nAlt = 0, nSame = 0;
            float prev = 0.0f;
            bool havePrev = false;
            for (std::size_t i = 0; i < g.ppo.replay.size(); i++) {
                const RL::PPO::ReplaySample &s = g.ppo.replay[i];
                /*
                   ⚠ 镜像增广那一支**不带**辅助目标 (契约如此) ⇒ 池子里每隔一条 hasTermEval=0。
                   这些样本**跳过但不打断**序列 —— 带目标的那些仍按步序排列。
                */
                if (!s.hasTermEval) { continue; }
                nTe++;
                if (havePrev && std::fabs((double)s.termEvalTarget) ==
                                std::fabs((double)prev)) {
                    if ((s.termEvalTarget > 0.0f) != (prev > 0.0f)) { nAlt++; }
                    else { nSame++; }
                }
                prev = s.termEvalTarget;
                havePrev = true;
            }
            std::printf("    终局势能目标 %lld 条 | 相邻同幅翻转 %lld 次 | 同幅同号 %lld 次\n",
                        nTe, nAlt, nSame);
            CHECK(nTe > 0, "commitEpisode 把**终局势能**目标填进了池子");
            /* 同一局里走子方交替 ⇒ 同幅必翻转; 跨局边界允许至多 1 处同号 */
            CHECK(nAlt > nSame, "[§T2] 相邻两步的终局势能目标同幅翻转多了同幅同号 (走子方交替 ⇒ 取负)");
            CHECK(nAlt >= nTe / 2, "[§T2] 至少一半的相邻对发生同幅翻转");
        }
        std::printf("    学习读数: AWR 样本 %lld | 辅助样本 对手 %lld / 评估 %lld / 危险 %lld\n",
                    g.ppo.awrSamples, g.ppo.auxOppSamples,
                    g.ppo.auxEvalSamples, g.ppo.auxDangerSamples);
        CHECK(g.ppo.awrSamples > 0, "AWR 路径真的被走到 (awrSamples > 0 ⇒ 不是老 PPO 口径)");
        CHECK(g.ppo.auxOppSamples > 0 && g.ppo.auxEvalSamples > 0 &&
                  g.ppo.auxDangerSamples > 0,
              "三个辅助头都在真训练里吃到了样本");
        /*
           [2026-12-19 §8 理论分析的可测判据 / §T1 换标签空间后的对照]
           **危险头还会不会退化到"只会预测基率"?**
           旧的 90 格逐格 sigmoid: 逐格正例率 p≈0.5% ⇒ H(p)=0.031 vs 随机 0.693
           ⇒ 95% 的 loss 降幅只是学基率。
           现在的 softmax (我方棋子格 ∪{不丢子}): 类别数平均 ≈ (我方子数+1)，
           所以**随机水平 = ln(合法集大小)**；"只会预测基率"的地板 = H(不丢子占比)。
           把这两个数字打出来，读数才不会被误读。
        */
        if (nDanger > 0) {
            const double avgClasses =
                ((double)nMaskSum / (double)nDanger) + 1.0;      /* +1 = 不丢子类 */
            const double pLose = (double)nDangerHit / (double)nDanger;
            const double hBase = -((pLose > 0.0) ? pLose * std::log(pLose) : 0.0)
                                 - ((pLose < 1.0) ? (1.0 - pLose) * std::log(1.0 - pLose) : 0.0);
            const double learned = (g.ppo.auxDangerSamples > 0)
                                       ? (g.ppo.auxDangerLossSum /
                                          (double)g.ppo.auxDangerSamples)
                                       : -1.0;
            std::printf("    危险头: 平均合法集 %.1f 类 ⇒ 随机 CE = ln(%.1f) = %.4f"
                        " | 会丢子占比 %.1f%% ⇒ 「只猜基率」地板 H = %.4f"
                        " | 实测平均 CE(含 coef) = %.5f\n",
                        avgClasses, avgClasses, std::log(avgClasses),
                        100.0 * pLose, hBase, learned);
        }
    }

    /* ---- (b) 只开 DANGER (不开 OPP): 危险目标仍然要填得出来 ---- */
    setEnv("CHESS_PPO_AUX_OPP", "");
    setEnv("CHESS_PPO_AUX_EVAL", "");
    setEnv("CHESS_PPO_AUX_TERMEVAL", "");
    setEnv("CHESS_PPO_AUX_TACTICS", "");
    setEnv("CHESS_PPO_AUX_END", "");
    setEnv("CHESS_PPO_AUX_DANGER", "0.25");
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.01f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        CHECK(!g.ppo.auxOppHeadEnabled() && !g.ppo.auxEvalHeadEnabled() &&
                  g.ppo.auxDangerHeadEnabled(),
              "只开危险棋子头 (另两个不建)");
        g.awrBeta = 0.5f;
        g.replayBatchSize = 8;
        g.replayEpochs = 1;
        g.openingPlies = 4;
        g.trainSelfPlay(2, 8, 20, /*verbose*/ false);
        long long nDanger = 0, nDangerHit = 0;
        for (std::size_t i = 0; i < g.ppo.replay.size(); i++) {
            if (g.ppo.replay[i].hasDanger) {
                nDanger++;
                if (!g.ppo.replay[i].dangerCells.empty()) { nDangerHit++; }
            }
        }
        /* [§T1] 掩码也必须在 (softmax 的合法集), 否则头会收不到样本 */
        long long nMask = 0;
        for (std::size_t i = 0; i < g.ppo.replay.size(); i++) {
            if (g.ppo.replay[i].hasDanger && !g.ppo.replay[i].myCellMask.empty()) { nMask++; }
        }
        std::printf("    只开 DANGER: 带掩码的样本 %lld 条\n", nMask);
        CHECK(nMask == nDanger, "[§T1] 每条带危险目标的样本都带 softmax 掩码");
        std::printf("    只开 DANGER: 池内危险目标 %lld 条 (其中非空 %lld), 危险头样本 %lld\n",
                    nDanger, nDangerHit, g.ppo.auxDangerSamples);
        CHECK(nDanger > 0,
              "只开 DANGER 也能填出目标 (本轮修掉的坑: 对手着法列表原来只在 AUX_OPP 时摊开)");
        CHECK(g.ppo.auxDangerSamples > 0, "只开 DANGER 时危险头也真的吃到了样本");
    }

    /* ---- (c) 退火在真训练里生效: 局数涨 ⇒ 有效 β 降 ---- */
    setEnv("CHESS_PPO_AUX_DANGER", "");
    {
        PPOMCTSAgent g(env, 16, 0.99f, 0.01f, 1.414f, 16, 0.1f, true,
                       RL::PPO::Backbone::MlpExperts);
        g.awrBeta = 0.5f;
        g.awrBetaStart = 1.0e4f;
        g.awrAnnealEpisodes = 4;
        g.replayBatchSize = 8;
        g.replayEpochs = 1;
        g.openingPlies = 4;
        const float b0 = g.awrBetaEffective();
        g.trainSelfPlay(2, 8, 20, /*verbose*/ false);
        const float b1 = g.awrBetaEffective();
        std::printf("    β 退火 (起点 1e4 → 0.5, 4 局): 训练前 %.1f → 训练后 %.1f (ep=%d)\n",
                    (double)b0, (double)b1, g.getTotalEpisodes());
        CHECK(b1 < b0, "真训练之后有效 β 真的降了 (退火跟着 totalEpisodes 走)");
        CHECK(b1 >= 0.5f - 1e-6f, "退火不会退过终点 awrBeta");
    }
}

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("=== 行为克隆 (BC) 的口径与承诺 ===\n");

    testMaskedGradient();
    testPPO();
    testOverfitAndNegativeControl();
    testSAC();
    testSoftTargets();
    testAwr();
    testAuxOpp();
    testAuxEvalDangerAndAnneal();
    testEndToEndSelfPlay();

    std::printf("\n=== 断言 %d 项, 失败 %d 项 ===\n", g_checks, g_failed);
    if (g_failed == 0) {
        std::printf("全部通过\n");
    }
    return (g_failed == 0) ? 0 : 1;
}
