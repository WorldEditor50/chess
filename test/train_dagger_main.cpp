/*
 * train_dagger_main.cpp — DAgger 式纠偏：在**学生自己走到的局面**上用老师打标签
 * ============================================================================
 * 用户口径：「实现并验证 DAgger 式纠偏」。
 *
 * 它补的是 `train_bc` 的一个结构性缺口：
 *   `bcrun.hpp` 的 `makePosition()` 用**随机开局**造局面 ⇒ 学生只学到"老师在**随机**
 *   局面上会走什么"，而它自己下棋时会走到**完全不同的局面**（尤其是它自己的失误把
 *   局面导向的那一支）。这就是 docs/token_moe_agent_2026_10.md §6.0 记的
 *   "BC 保真度 ≠ 棋力"。
 *
 * 做法（DAgger 的 β=0 版本：学生自己走，老师只负责标注）：
 *   1. 载入学生（默认 `weights/_sft_mlp`，Backbone::MlpExperts）；
 *   2. **学生自对弈**若干局，每一步都：(a) 老师（ABAggent，深度可调）给出最优着法 /
 *      软分布；(b) 学生自己的着法仍然照走（所以局面是**学生分布的**）；
 *   3. 把 (学生所在局面, 老师的标签) 收成样本；
 *   4. 在这些样本上跑 BC（`RL::PPO::bcGradSparse` + `bcApplyGradients`，只更新策略头，
 *      与 `train_bc` 完全同一条路径）；
 *   5. 可多轮迭代（每轮用新学生重新采样）。
 *
 * 为什么只更新策略头（与 train_bc 一致）：BC 的承诺就是"只改策略"，
 * `lastLoss`（critic 的 MSE）一个字节都不该被 BC 碰 —— 这一点 `test_bc` 有断言。
 * ⚠ 但这也意味着 **critic 仍然是未训练的**，而 MCTS 的叶子估值全靠它 ——
 *   这是本轮实验要单独记录的一条边界，不在本工具里解决。
 *
 * 用法：
 *   train_dagger [--load=weights/_sft_mlp] [--save=weights/_dagger_mlp]
 *                 [--rounds=2] [--games=20] [--sims=200] [--depth=4]
 *                 [--epochs=4] [--batch=32] [--lr=0.002] [--seed=20260101]
 *                 [--soft=1]
 * 退出码 0 = 正常；非 0 = 参数/载入/保存问题。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "abagent.h"
#include "bcagent.hpp"
#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/ppo.h"
#include "rl/util.hpp"
#include "stone.h"

namespace {

struct Cfg {
    std::string load = "weights/_sft_mlp";
    std::string save = "weights/_dagger_mlp";
    int rounds = 2;         /* DAgger 迭代轮数 (= 学生重采样几次) */
    int games = 20;         /* 每轮学生自对弈局数 */
    int sims = 200;         /* 学生每步的模拟次数 (决定它走到哪些局面) */
    int maxPlies = 80;      /* 每局手数上限 */
    int depth = 4;          /* 老师 = ABAgent 的深度 */
    int epochs = 4;         /* 每轮 BC 的 epoch 数 */
    int batch = 32;
    float lr = 0.002f;
    unsigned seed = 20260101u;
    bool soft = true;       /* 软目标 (多深度一致性), 与 train_bc --soft 同口径 */
    int softDepths = 0;     /* 0 = 用 depth */
};

/* 一个样本: 学生所在局面 + 老师的标签 (下标/概率, 稀疏) */
struct Sample {
    RL::Tensor state;
    std::vector<int> idx;
    std::vector<float> prob;
    std::vector<int> legal;
};

struct Stats {
    long long decisions = 0;   /* 学生做过多少次决策 (= 候选样本数) */
    long long sampled = 0;     /* 其中被老师成功标注的 */
    long long agree = 0;       /* 学生的着法 == 老师的最优着法 (DAgger 的纠偏量读数) */
    long long skipped = 0;     /* 老师没给标签 (无合法走法 / 采样失败) */
};

/* 学生自己走一步 (不训练), 返回它的着法 —— 用来推进到"学生分布"的下一个局面 */
Step studentMove(PPOMCTSAgent &stu, Chess &env, int color, int sims)
{
    return stu.selectMove(color, sims, 0.0f);
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("train_dagger — DAgger 式纠偏 (在学生自己走到的局面上用老师打标签)\n");

    Cfg cfg;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [a](const char *k) -> const char * {
            const std::size_t n = std::strlen(k);
            return (std::strncmp(a, k, n) == 0) ? (a + n) : nullptr;
        };
        if (const char *v = val("--load=")) { cfg.load = v; }
        else if (const char *v = val("--save=")) { cfg.save = v; }
        else if (const char *v = val("--rounds=")) { cfg.rounds = std::atoi(v); }
        else if (const char *v = val("--games=")) { cfg.games = std::atoi(v); }
        else if (const char *v = val("--sims=")) { cfg.sims = std::atoi(v); }
        else if (const char *v = val("--plies=")) { cfg.maxPlies = std::atoi(v); }
        else if (const char *v = val("--depth=")) { cfg.depth = std::atoi(v); }
        else if (const char *v = val("--epochs=")) { cfg.epochs = std::atoi(v); }
        else if (const char *v = val("--batch=")) { cfg.batch = std::atoi(v); }
        else if (const char *v = val("--lr=")) { cfg.lr = (float)std::atof(v); }
        else if (const char *v = val("--seed=")) { cfg.seed = (unsigned)std::strtoul(v, nullptr, 10); }
        else if (const char *v = val("--soft=")) { cfg.soft = (std::atoi(v) != 0); }
        else if (const char *v = val("--soft-depths=")) { cfg.softDepths = std::atoi(v); }
    }
    if (cfg.rounds < 1) { cfg.rounds = 1; }
    if (cfg.games < 1) { cfg.games = 1; }
    if (cfg.sims < 1) { cfg.sims = 1; }

    std::printf("  学生权重 : %s (Backbone::MlpExperts)\n", cfg.load.c_str());
    std::printf("  轮数 %d x 每轮 %d 局 x %d 模拟/步 | 老师 AB d%d | BC %d epoch, batch %d, lr %g\n",
                cfg.rounds, cfg.games, cfg.sims, cfg.depth, cfg.epochs, cfg.batch,
                (double)cfg.lr);

    /* 学生: 与界面 AGENT_PPOMCTS_MLP / _MLP_COT 同一个类、同一个骨干 */
    Chess env;
    env.reset();
    PPOMCTSAgent stu(env, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/true,
                     RL::PPO::Backbone::MlpExperts);
    stu.replayBatchSize = 0;      /* 本工具只走 BC 那一条路, 不用回放池 */
    stu.learnFromSearch = false;
    stu.treeReuse = false;
    if (!stu.loadModel(cfg.load)) {
        std::printf("[错误] 载入学生权重失败: %s (结构与 Backbone::MlpExperts 不符?)\n",
                    cfg.load.c_str());
        return 2;
    }
    std::printf("  [0] 学生载入成功 (策略头参数 %lld)\n", (long long)stu.ppo.paramCount());

    RL::Random::setSeed(cfg.seed);

    for (int round = 0; round < cfg.rounds; round++) {
        /* ---------------- (1) 采样: 学生自对弈, 老师标注 ---------------- */
        std::vector<Sample> pool;
        Stats st;
        const double t0 = (double)clock() / (double)CLOCKS_PER_SEC;
        for (int g = 0; g < cfg.games; g++) {
            env.reset();
            env.sideToMove = Stone::COLOR_RED;
            for (int ply = 0; ply < cfg.maxPlies; ply++) {
                const int color = env.sideToMove;
                if (env.getResult(color) != Chess::RESULT_ONGOING) { break; }
                /* 老师只读: 用**当前局面**取标签 (棋盘在 Sample 里自己编码) */
                RL::BCSample s;
                BC::SampleFail why = BC::SampleFail::None;
                bool ok = false;
                if (cfg.soft) {
                    const int depths = (cfg.softDepths > 0) ? cfg.softDepths : cfg.depth;
                    std::vector<Step> mv;
                    std::vector<float> pr;
                    Chess teacherBoard = env;
                    if (BC::softTargetFromAB(teacherBoard, color, cfg.depth, depths,
                                             mv, pr, std::vector<float>())) {
                        ok = BC::sampleFrom(stu, env, color, mv, pr, s, &why);
                    }
                } else {
                    Chess teacherBoard = env;
                    ABAgent ab(teacherBoard, cfg.depth);
                    const Step best = ab.getBestMove(color);
                    if (best.valid) {
                        std::vector<Step> mv{ best };
                        std::vector<float> pr{ 1.0f };
                        ok = BC::sampleFrom(stu, env, color, mv, pr, s, &why);
                    }
                }
                /* 学生自己走 (无论标注成功与否 —— 局面必须是**学生分布的**) */
                const Step mine = studentMove(stu, env, color, cfg.sims);
                st.decisions++;
                if (!mine.valid) { break; }
                if (ok) {
                    Sample out;
                    out.state = s.state;
                    out.idx = s.targetIdx;
                    out.prob = s.targetProb;
                    out.legal = s.legalIdx;
                    pool.push_back(std::move(out));
                    st.sampled++;
                    /* 纠偏量: 学生的着法是否就是老师的最优着法 */
                    if (!s.targetIdx.empty()) {
                        const int teacherIdx = s.targetIdx[0];
                        if (stu.stepToActionIdx(mine, color) == teacherIdx) { st.agree++; }
                    }
                } else {
                    st.skipped++;
                }
                double r = 0.0;
                Step mv = mine;
                env.moveForward(&mv, r);
            }
        }
        const double t1 = (double)clock() / (double)CLOCKS_PER_SEC;
        std::printf("\n[%d] 采样: %lld 次决策, 标注成功 %lld, 跳过 %lld | 学生与老师一致 %.1f%% "
                    "| %.1f s\n",
                    round + 1, st.decisions, st.sampled, st.skipped,
                    (st.sampled > 0) ? 100.0 * (double)st.agree / (double)st.sampled : 0.0,
                    t1 - t0);
        if (pool.empty()) {
            std::printf("  **没有可用样本, 本轮跳过** (老师没给出标签?)\n");
            continue;
        }

        /* ---------------- (2) BC: 只更新策略头 (与 train_bc 同一条路径) ---------------- */
        const long long n0 = stu.ppo.bcSamples;
        const long long step0 = stu.ppo.bcSteps;
        long long used = 0;
        long long skippedBad = 0;
        for (int ep = 0; ep < cfg.epochs; ep++) {
            int inBatch = 0;
            for (std::size_t i = 0; i < pool.size(); i++) {
                const Sample &s = pool[i];
                const RL::PPO::BcOutcome oc =
                    stu.ppo.bcGradSparse(s.state, s.legal, s.idx, s.prob);
                if (oc == RL::PPO::BcOutcome::TargetMissed) {
                    skippedBad++;
                    continue;
                }
                used++;
                if (++inBatch >= cfg.batch) {
                    stu.ppo.bcApplyGradients(cfg.lr);
                    inBatch = 0;
                }
            }
            if (inBatch > 0) { stu.ppo.bcApplyGradients(cfg.lr); }
            std::printf("  [%d] epoch %d/%d: 累计 BC 样本 %lld, 优化器步 %lld\n",
                        round + 1, ep + 1, cfg.epochs, stu.ppo.bcSamples - n0,
                        stu.ppo.bcSteps - step0);
        }
        std::printf("  [%d] BC 完成: 本次参与更新 %lld 条 (目标落空 %lld 条), 新增步数 %lld\n",
                    round + 1, used, skippedBad, stu.ppo.bcSteps - step0);
    }

    std::printf("\n[保存] %s ...\n", cfg.save.c_str());
    if (!stu.saveModel(cfg.save)) {
        std::printf("[错误] 保存失败\n");
        return 3;
    }
    std::printf("  -> %s (actor/critic 两个文件)\n", cfg.save.c_str());
    std::printf("\n【判读】DAgger 的纠偏量 = 采样段里\"学生与老师一致\"的百分比:\n"
                "  * 该值低 ⇒ 学生在该局面上确实会走错, 这些样本正是随机开局采不到的;\n"
                "  * 下一轮该值上升 ⇒ 纠偏有效 (但**棋力**必须用对局读数验证, 不能用它代替)。\n");
    return 0;
}
