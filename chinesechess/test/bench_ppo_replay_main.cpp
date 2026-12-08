#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chess.h"
#include "ppomcts_agent.h"

/*
   ================================================================
   [2026-11 D0.2] 单样本成本: "生成一条" vs "重放一条"
   ================================================================
   为什么需要这个工具: "提高数据利用效率"整件事的前提是**重放比重生成便宜**。
   工程里唯一记录过这组数的注释是 `src/rl/ppo.h:714-716`（重生成 55 ms / 重放 20 ms /
   重放+累积 7 ms），而那是 **P3 那一轮、MLP 专家骨干**上量的 —— 之后换过 TB、
   token-MoE、共享 trunk 三套骨干，这个数**再没被重测过**。没有它，
   `reuseTarget`（D2）该设 4 还是 8 就只能靠猜。

   它量两件事（各自**只**量那一半，互不污染）:
     A. 生成: `trainSelfPlay` + `replayBatchSize=0`（只入池不学习）⇒ ms / 条样本;
     B. 重放: `learnFromReplay(batch, epochs)` 重复 reps 次 ⇒ ms / draw。
   外加二者之比 —— 这就是"复用一次便宜几倍"的唯一依据。

   用法（不进 ctest: 它跑真实自对弈，耗时以分钟计）:
     bench_ppo_replay --games=2 --sims=8 --batch=32 --epochs=2 --reps=4
   注意口径: 设备批学习默认开（`CHESS_GPU_TRAIN` 未设时），此时 B 段走的是
   **没有 legalIdx 掩码、没有 oldProb** 的那条路（见 D0.3/Q5 的说明），
   所以输出里必须打印"设备批次数"——两套口径的 ms/draw 不可直接比。
   ================================================================ */

namespace {

struct Cfg {
    int games  = 2;      /* A 段自对弈局数 */
    int sims   = 8;      /* 每步模拟次数 (低档: 只量样本产率, 不量棋力) */
    int simsHi = 0;      /* 高 sims 档 (0 ⇒ 自动 = sims x 5); 两点拟合用 */
    int plies  = 60;     /* 每局手数上限 */
    int batch  = 32;     /* B 段批大小 */
    int epochs = 2;      /* B 段每遍抽多少批 */
    int reps   = 4;      /* B 段重复几次 (摊掉首次建链/建缓冲的一次性成本) */
    unsigned seed = 20261120;
};

double nowSec()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

} // namespace

int main(int argc, char *argv[])
{
    Cfg c;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        const std::size_t eq = a.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = a.substr(0, eq);
        const std::string v = a.substr(eq + 1);
        if (k == "--games")       { c.games  = std::atoi(v.c_str()); }
        else if (k == "--sims")   { c.sims   = std::atoi(v.c_str()); }
        else if (k == "--sims-hi"){ c.simsHi = std::atoi(v.c_str()); }
        else if (k == "--plies")  { c.plies  = std::atoi(v.c_str()); }
        else if (k == "--batch")  { c.batch  = std::atoi(v.c_str()); }
        else if (k == "--epochs") { c.epochs = std::atoi(v.c_str()); }
        else if (k == "--reps")   { c.reps   = std::atoi(v.c_str()); }
        else if (k == "--seed")   { c.seed   = (unsigned)std::atoi(v.c_str()); }
    }
    if (c.games <= 0 || c.sims <= 0 || c.plies <= 0 || c.batch <= 0 || c.epochs <= 0 || c.reps <= 0) {
        std::printf("参数非法。用法: bench_ppo_replay --games=2 --sims=8 --plies=60 "
                    "--batch=32 --epochs=2 --reps=4\n");
        return 2;
    }

    RL::Random::setSeed(c.seed);
    Chess env;
    PPOMCTSAgent ag(env);
    ag.ppo.resetUtilizationCounters();
    ag.rootNoise = false;         /* 成本读数不该被根噪声的采样开销污染 */
    ag.replayBatchSize = 0;       /* A 段: 只入池、绝不学习 (commitEpisode 的唯一开关) */
    ag.learnStepsPerEpisode = 0;

    std::printf("=== D0.2 单样本成本 ===\n");
    std::printf("配置: %d 局 x %d sims x %d ply | B 段 batch=%d epochs=%d reps=%d | seed=%u\n",
                c.games, c.sims, c.plies, c.batch, c.epochs, c.reps, c.seed);

    /* ---------- A. 生成一条样本贵多少 ----------
       ⚠ 关键: "生成一条样本"的成本**几乎全是搜索**, 而搜索是按模拟次数计价的。
       在 8 sims 下量出来的 ms/条, 拿到生产的 400 sims 上去用会错一个量级 ——
       所以这里在**两个 sims 档位**各跑一遍, 解出 (每模拟成本, 每决策固定成本) 两个量,
       再折算到生产预算。这也是本工程"读数必须能对账"的纪律: 一个比值单独看会骗人。 */
    const int spp = ag.mirrorAugment ? 2 : 1;   /* 每条决策入池几条样本 (镜像增广=2) */
    const int simsLo = c.sims;
    const int simsHi = (c.simsHi > 0) ? c.simsHi : (c.sims * 5);

    const long long addsLo = ag.ppo.replayAdds();
    const double tA0 = nowSec();
    ag.trainSelfPlay(c.games, simsLo, c.plies, false);
    const double dtLo = nowSec() - tA0;
    const long long addedLo = ag.ppo.replayAdds() - addsLo;

    const long long addsHi = ag.ppo.replayAdds();
    const double tA1 = nowSec();
    ag.trainSelfPlay(c.games, simsHi, c.plies, false);
    const double dtHi = nowSec() - tA1;
    const long long addedHi = ag.ppo.replayAdds() - addsHi;

    if (addedLo <= 0 || addedHi <= 0) {
        std::printf("**A 段没有产出样本** —— 检查 trainSelfPlay 是否真的在入池\n");
        return 1;
    }
    const double decLo = (double)addedLo / (double)spp;
    const double decHi = (double)addedHi / (double)spp;
    const double perDecLo = 1000.0 * dtLo / decLo;      /* ms / 决策 */
    const double perDecHi = 1000.0 * dtHi / decHi;
    const double msPerSim = (perDecHi - perDecLo) / (double)(simsHi - simsLo);
    const double perDecFixed = perDecLo - (double)simsLo * msPerSim;

    std::printf("A 生成: %d sims -> %.1f ms/决策 | %d sims -> %.1f ms/决策 "
                "(每条决策入池 %d 条样本)\n",
                simsLo, perDecLo, simsHi, perDecHi, spp);
    std::printf("  拟合: **%.2f ms/模拟** + %.2f ms/决策 的固定成本\n", msPerSim, perDecFixed);

    /* ---------- B. 重放一条便宜多少 ---------- */
    ag.replayBatchSize = c.batch;     /* 之后的 learnFromReplay 用这个批 */
    const long long drawsBefore = ag.ppo.replayDraws();
    const long long gpuBefore   = ag.ppo.gpuLearnSteps();
    const double tB0 = nowSec();
    int okCalls = 0;
    for (int i = 0; i < c.reps; i++) {
        if (ag.ppo.learnFromReplay((std::size_t)c.batch, c.epochs, ag.learningRate)) { okCalls++; }
    }
    const double dtB = nowSec() - tB0;
    const long long draws = ag.ppo.replayDraws() - drawsBefore;
    const long long gpuSteps = ag.ppo.gpuLearnSteps() - gpuBefore;
    if (draws <= 0) {
        std::printf("**B 段没有 draw** (learnFromReplay 成功 %d/%d 次) —— 池不够批?\n",
                    okCalls, c.reps);
        return 1;
    }
    const double msPerDraw = 1000.0 * dtB / (double)draws;
    std::printf("B 重放: %.2f s / %lld draw = **%.2f ms/draw** (%d/%d 次调用成功, 设备批 %lld 次)\n",
                dtB, draws, msPerDraw, okCalls, c.reps, gpuSteps);

    /* ---------- 结论: 折算到生产模拟预算 ---------- */
    /* 训练局的生产预算是 BG_TRAIN_SIMS = 400 (chessboard_internal.hpp); 决策路径是 1400/1600。
       这里给 400 那一档 —— "一条训练样本值不值得复用"就是以它为分母的。 */
    const int prodSims = 400;
    const double genPerDecision = perDecFixed + (double)prodSims * msPerSim;
    const double genPerSample = genPerDecision / (double)spp;
    std::printf("生产折算 (%d sims/步): 生成 %.1f ms/决策 = **%.1f ms/条样本**\n",
                prodSims, genPerDecision, genPerSample);
    if (msPerDraw > 0.0) {
        std::printf("比值: 生成一条 / 重放一条 = **%.1fx**%s\n",
                    genPerSample / msPerDraw,
                    (genPerSample / msPerDraw < 1.0)
                        ? "  <- **小于 1: 在生产的 400 sims 下, 重放比重生成还贵!**"
                        : "");
        std::printf("判读: n 次复用的总成本 = 生成 1 条 + n x 重放。所以 R 的经济上界 ≈ "
                    "(生成成本 / 重放成本) 的量级 —— 本比值 <1 时, **提高 R 只是在烧算力**,\n"
                    "      应当先去修'每条样本太贵'(批大小/骨干/设备) 而不是加 epochs。\n");
        if (gpuSteps > 0) {
            std::printf("⚠ 本次 B 段走了**设备批**路径（无 legalIdx 掩码、无 oldProb，见 Q5）:\n"
                        "   这个 ms/draw 与 CPU 路径的口径不同, 不可混用。要量 CPU 口径请设 "
                        "CHESS_GPU_TRAIN=0 再跑一次。\n");
        }
    }
    /* 自检: 计数器确实在动 (A 段只入池、B 段只抽取, 所以这个 R 是两段混合出来的,
       **不是生产口径的 R** —— 生产口径的 R 见 train_ppo 收尾那行)。 */
    std::printf("自检: 入池 %lld 条 / 抽取 %lld 次 (混合两段, R=%.2f 无生产含义)\n",
                ag.ppo.replayAdds(), ag.ppo.replayDraws(), ag.ppo.reuseFactor());
    return 0;
}
