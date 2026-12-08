/*
 * train_dagger_main.cpp — DAgger 式纠偏：在**学生自己走到的局面**上用老师打标签
 * ============================================================================
 * 用户口径：「实现并验证 DAgger 式纠偏」。
 *
 * 它补的是 `train_bc` 的一个结构性缺口：
 *   `bcrun.hpp` 的 `makePosition()` 用**随机开局**造局面 ⇒ 学生只学到"老师在**随机**
 *   局面上会走什么"，而它自己下棋时会走到**完全不同的局面**（尤其是它自己的失误把
 *   局面导向的那一支）。这就是 chinesechess/docs/token_moe_agent_2026_10.md §6.0 记的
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
 *
 * [2026-11 V1] 价值头监督（`--value=1`，默认**关**）：
 *   上面那句话留下的洞就是本节要补的：**BC/DAgger 训出来的模型带着一个从没被训练过的
 *   价值头**。它有两个实实在在的下游 —— MCTS 的叶子估值（1600 次模拟里大部分"思考"
 *   都在拿它当评估）与思维链的 C2"定招后复核"（拿 V(best) 与 V(次优) 的边际当第二意见）。
 *   2026-11-22 的配对读数里，只开复核的那一臂是唯一整体得分率显著下降的臂
 *   （50.5%，配对 CI [−16.9, −1.1]pp）—— 机制就在这里。
 *
 *   目标从哪来（不用新标签，老师那次搜索**本来就算出来了**）：
 *     `ABAgent::getLastScore()` = 根节点分值（黑方视角），abagent.h 的注释里写明的用途
 *     就是"价值头蒸馏 (Step 2)"。本工具用 `BC::softTargetFromAB(..., &rootScore)`
 *     顺手取出来，换算成**走子方视角**并归一化到 [−1, +1]：
 *         t = clamp(±rootScore / --value-scale, −1, +1)
 *   ⚠ 口径边界（必须与读数一起报）：AB 的根循环是"保持当前最好"的窗口写法 ⇒ 这个分值是
 *     MAX 节点的**下界** / MIN 节点的**上界**（偏向 0，不是无偏估计）。同一口径下方向
 *     一致，可以当回归目标；不能当"精确胜率"做概率解释。
 *
 *   与 BC 的**对称性**（这是设计约束，不是巧合）：
 *     `bcGradSparse`/`bcApplyGradients`      只动 actor    （承诺 critic 不动）
 *     `valueGrad`/`valueApplyGradients`      只动 critic   （承诺 actor 不动）
 *   本工具把两条承诺都**当场量出来**：训练前后各取一次 actor/critic 的权重摘要，
 *   打印"actor 变了/没变"、"critic 变了/没变"。
 *
 * 用法：
 *   train_dagger [--load=weights/_sft_mlp] [--save=weights/_dagger_mlp]
 *                 [--rounds=2] [--games=20] [--sims=200] [--depth=4]
 *                 [--epochs=4] [--batch=32] [--lr=0.002] [--seed=20260101]
 *                 [--soft=1] [--bc=1]
 *                 [--value=0|1] [--value-scale=1.0] [--value-lr=0.002]
 *                 [--value-epochs=0] [--value-batch=32] [--holdout=10]
 * 退出码 0 = 正常；非 0 = 参数/载入/保存问题。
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

    /* ---- [2026-11 V1] 价值头监督 (默认全关 = 与改版前逐位相同) ---- */
    bool bc = true;         /* 关掉 = 只训价值头 (actor 冻结, 用来做单变量对照) */
    int value = 0;          /* 0 = 不训价值头; 1 = 用 AB 根分值当目标 */
    float valueScale = 1.0f; /* AB 根分值 -> [−1,1] 的分母 (见文件头说明) */
    float valueLr = 0.002f;
    int valueEpochs = 0;    /* 0 = 用 --epochs */
    int valueBatch = 32;
    int holdout = 10;       /* 留出百分比: 报"训前/训后"的 MSE, 不留出就等于自测 */
};

/* 一个样本: 学生所在局面 + 老师的标签 (下标/概率, 稀疏) + [V1] 价值目标 */
struct Sample {
    RL::Tensor state;
    std::vector<int> idx;
    std::vector<float> prob;
    std::vector<int> legal;
    float valueTarget = 0.0f;   /* 走子方视角, [−1,1]; 非有限 = 这条样本没有价值目标 */
};

struct Stats {
    long long decisions = 0;   /* 学生做过多少次决策 (= 候选样本数) */
    long long sampled = 0;     /* 其中被老师成功标注的 */
    long long agree = 0;       /* 学生的着法 == 老师的最优着法 (DAgger 的纠偏量读数) */
    long long skipped = 0;     /* 老师没给标签 (无合法走法 / 采样失败) */
    /* [V1] 价值目标的分布读数 (决定 --value-scale 该设多少; 见文件头) */
    long long vTargets = 0;    /* 拿到有限根分值的条数 */
    long long vClamped = 0;    /* 归一化后撞到 ±1 (说明 scale 太小) */
    long long vNoScore = 0;    /* 老师没给有效根分值 (无合法走法 / 必败) */
    long long vPos = 0;        /* 归一化后 t > 0 的条数 (看老师是不是系统性地"走子方好") */
    double vAbsSum = 0.0;
    double vAbsMax = 0.0;
    double vSignedSum = 0.0;   /* 带符号的均值: 诊断"常量偏置"(见采样段的打印说明) */
};

/* ------------------------------------------------------------------
 *  权重摘要 (与 test_bc 的 netDigest 同一做法): 存一次盘再对字节做 FNV-1a。
 *  用途: **当场**证明"只动 critic / 只动 actor"这两条承诺 —— 靠读代码不算证据。
 * ------------------------------------------------------------------ */
unsigned long long netDigest(RL::Net &net, const std::string &path)
{
    if (net.save(path) != 0) {
        std::printf("  [WARN] netDigest: save 失败 (%s)\n", path.c_str());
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

/* ------------------------------------------------------------------
 *  价值头在**留出集**上的读数。
 *  为什么不用"训练集 MSE"当唯一读数: 价值头容量不小, 训练集 MSE 会一路掉而泛化不一定;
 *  真正要回答的是"这个 V 能不能当第二意见" —— 所以一起报:
 *    mse        : 批平均 (V − t)² (越小越准)
 *    signPct    : |t| ≥ 0.1 的子集上 V 与 t **同号**的比例 (C2 用的正是方向信息)
 *    meanAbsV   : V 的量级 (≈0 说明价值头塌成常数 —— 那是 C2 最坏的情形)
 * ------------------------------------------------------------------ */
struct ValMetrics {
    long long n = 0;
    double mse = 0.0;
    double signPct = 0.0;
    double meanAbsV = 0.0;
};

ValMetrics valueMetrics(PPOMCTSAgent &stu, const std::vector<Sample> &pool,
                        std::size_t from, std::size_t to)
{
    ValMetrics m;
    double se = 0.0;
    double av = 0.0;
    long long signN = 0;
    long long signHit = 0;
    for (std::size_t i = from; i < to && i < pool.size(); i++) {
        const float t = pool[i].valueTarget;
        if (!std::isfinite((double)t)) { continue; }
        const double v = (double)stu.ppo.value(pool[i].state);
        const double e = v - (double)t;
        se += e * e;
        av += std::fabs(v);
        m.n++;
        if (std::fabs((double)t) >= 0.1) {
            signN++;
            if ((v > 0.0) == ((double)t > 0.0)) { signHit++; }
        }
    }
    if (m.n > 0) {
        m.mse = se / (double)m.n;
        m.meanAbsV = av / (double)m.n;
    }
    m.signPct = (signN > 0) ? 100.0 * (double)signHit / (double)signN : 0.0;
    return m;
}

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
        else if (const char *v = val("--bc=")) { cfg.bc = (std::atoi(v) != 0); }
        else if (const char *v = val("--value=")) { cfg.value = std::atoi(v); }
        else if (const char *v = val("--value-scale=")) { cfg.valueScale = (float)std::atof(v); }
        else if (const char *v = val("--value-lr=")) { cfg.valueLr = (float)std::atof(v); }
        else if (const char *v = val("--value-epochs=")) { cfg.valueEpochs = std::atoi(v); }
        else if (const char *v = val("--value-batch=")) { cfg.valueBatch = std::atoi(v); }
        else if (const char *v = val("--holdout=")) { cfg.holdout = std::atoi(v); }
    }
    if (cfg.rounds < 1) { cfg.rounds = 1; }
    if (cfg.games < 1) { cfg.games = 1; }
    if (cfg.sims < 1) { cfg.sims = 1; }
    /*
       价值监督的参数闸门: **响亮失败**而不是静默退化成"没训"。
       (`--value-scale=0` 会让归一化除零 -> 目标恒 ±1 或 inf; `--value-batch<1` 会让
        优化器永远不调 —— 这两种"看起来在训、其实什么都没发生"是本工程记过很多次的坑。)
       ⚠ `--value-scale` **允许为负**: 那不是笔误, 而是**反号对照臂**的开关 ——
         它让目标整体取反 (raw = persp / scale = −persp/|scale|)。用途: 一次 200 局配对里
         "训好的 critic 让棋变差"这种读数, 有两个同样可能的解释 ——
         ① 老师的浅层估值本身不适合当叶子价值, ② 价值头的**符号口径搞反了**。
         反号臂能把它们分开: 若反号臂**更好** ⇒ 是符号问题 (我的 bug);
         若反号臂**更差或一样差** ⇒ 符号没搞反, 结论落在"浅层估值有害"上。
    */
    if (cfg.value != 0 && cfg.value != 1) {
        std::printf("[错误] --value=%d 未定义 (0=关, 1=AB 根分值)\n", cfg.value);
        return 1;
    }
    if (cfg.value == 1 && cfg.valueScale == 0.0f) {
        std::printf("[错误] --value-scale 不能为 0 (它是 AB 根分值 -> [−1,1] 的分母)\n");
        return 1;
    }
    if (cfg.value == 1 && cfg.valueBatch < 1) {
        std::printf("[错误] --value-batch=%d 必须 ≥ 1 (否则优化器永远不会被调用)\n",
                    cfg.valueBatch);
        return 1;
    }
    if (cfg.valueEpochs <= 0) { cfg.valueEpochs = cfg.epochs; }
    if (cfg.holdout < 0) { cfg.holdout = 0; }
    if (cfg.holdout > 50) { cfg.holdout = 50; }

    std::printf("  学生权重 : %s (Backbone::MlpExperts)\n", cfg.load.c_str());
    std::printf("  轮数 %d x 每轮 %d 局 x %d 模拟/步 | 老师 AB d%d | BC %d epoch, batch %d, lr %g%s\n",
                cfg.rounds, cfg.games, cfg.sims, cfg.depth, cfg.epochs, cfg.batch,
                (double)cfg.lr, cfg.bc ? "" : " (BC 已关: actor 冻结)");
    if (cfg.value == 1) {
        std::printf("  价值头 : 开 | 目标 = AB-d%d 根分值 (走子方视角) / scale %g%s, 夹到 ±1\n"
                    "           来 | %d epoch, batch %d, lr %g | 留出 %d%%\n",
                    cfg.depth, (double)cfg.valueScale,
                    (cfg.valueScale < 0.0f) ? " (**反号对照臂**: 目标整体取反)" : "",
                    cfg.valueEpochs, cfg.valueBatch,
                    (double)cfg.valueLr, cfg.holdout);
    } else {
        std::printf("  价值头 : 关 (critic 一个字节都不动 —— 与改版前逐位相同)\n");
    }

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
                /*
                   [2026-11 V1] 老师那次搜索的**根分值** (黑方视角) —— 价值头的监督目标。
                   `--value=0` 时也照样取出 (只是不用): 它是同一次搜索的副产品, 不取白不取,
                   而且"采样与目标来自同一次搜索"这件事本身就是口径的一部分。
                */
                double rootScore = std::numeric_limits<double>::quiet_NaN();
                if (cfg.soft) {
                    const int depths = (cfg.softDepths > 0) ? cfg.softDepths : cfg.depth;
                    std::vector<Step> mv;
                    std::vector<float> pr;
                    Chess teacherBoard = env;
                    if (BC::softTargetFromAB(teacherBoard, color, cfg.depth, depths,
                                             mv, pr, std::vector<float>(), &rootScore)) {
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
                        if (ab.getScoreValid()) { rootScore = ab.getLastScore(); }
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
                    /*
                       ---- 价值目标: 黑方视角 -> **走子方视角**, 再归一化到 [−1,1] ----
                       为什么必须换算视角: 价值头吃的是 `state` 编码, 它的语义是
                       "**当前走子方**有多好" (在线路径的 valueTarget 就是这个口径)。
                         AB 的根分值是**黑方视角** (evaluate() 的约定: 正 = 黑优)。
                       直接把黑方视角的分数喂进去, 会让一半样本的目标整体反号 —— 而这种
                       错误不会报任何错, 只会让价值头学成"两方都差不多"。
                    */
                    if (cfg.value == 1 && std::isfinite(rootScore)) {
                        const double persp = (color == Stone::COLOR_BLACK) ? rootScore : -rootScore;
                        const double raw = persp / (double)cfg.valueScale;
                        const double cl = std::max(-1.0, std::min(1.0, raw));
                        out.valueTarget = (float)cl;
                        st.vTargets++;
                        st.vAbsSum += std::fabs(cl);
                        st.vSignedSum += cl;
                        if (cl > 0.0) { st.vPos++; }
                        if (std::fabs(cl) > st.vAbsMax) { st.vAbsMax = std::fabs(cl); }
                        if (std::fabs(raw) > 1.0) { st.vClamped++; }
                    } else if (cfg.value == 1) {
                        out.valueTarget = std::numeric_limits<float>::quiet_NaN();
                        st.vNoScore++;
                    }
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
        /* [V1] 价值目标的分布读数 —— `--value-scale` 该设多少由它决定 */
        if (cfg.value == 1) {
            std::printf("  [V1] 价值目标: %lld 条 | 平均 |t| %.3f, 最大 |t| %.3f | "
                        "撞 ±1 %lld 条 (%.1f%%) | 老师无有效根分值 %lld 条\n",
                        st.vTargets,
                        (st.vTargets > 0) ? st.vAbsSum / (double)st.vTargets : 0.0,
                        st.vAbsMax, st.vClamped,
                        (st.vTargets > 0) ? 100.0 * (double)st.vClamped / (double)st.vTargets : 0.0,
                        st.vNoScore);
            /*
               带符号的均值与正目标占比: 这两个数分开读 ——
                 * 平均 |t| 大而带符号均值 ≈ 0  ⇒ 目标在"走子方视角"上是**对称**的,
                   说明根分值的视角换算没问题;
                 * 带符号均值明显 ≠ 0 (例如 +0.2) ⇒ 存在**常量偏置**, 那会让价值头
                   几乎对所有局面输出同一个数 (叶子估值失去分辨力), 是"训了却没用"
                   的一种典型形态 (不是 bug, 是信号本身的问题)。
            */
            std::printf("       带符号均值 %+.3f | t > 0 的占比 %.1f%% "
                        "(两者都接近 0%/50% 才说明视角换算没搞反)\n",
                        (st.vTargets > 0) ? st.vSignedSum / (double)st.vTargets : 0.0,
                        (st.vTargets > 0) ? 100.0 * (double)st.vPos / (double)st.vTargets : 0.0);
            std::printf("       (撞 ±1 的比例高 ⇒ --value-scale 太小, 目标被削平; "
                        "平均 |t| ≈ 0 ⇒ 老师认为局面都均势, 目标信息量低)\n");
        }

        /* ---------------- (2) BC: 只更新策略头 (与 train_bc 同一条路径) ---------------- */
        if (cfg.bc) {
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

        /* ---------------- (3) [V1] 价值头: 只更新 critic (与 BC 互为镜像) ---------------- */
        if (cfg.value == 1) {
            /*
               留出集: 取 pool 的**尾部** (采样顺序 = 对局顺序, 尾部是"后面几局"的局面)。
               不随机会更好复跑 (同一 seed ⇒ 同一划分)。留出为 0 就等于"自测", 读数会说谎,
               所以打印时会把这一点写出来。
            */
            const std::size_t nHold =
                (std::size_t)((long long)pool.size() * (long long)cfg.holdout / 100);
            const std::size_t nTrain = pool.size() - nHold;
            long long usable = 0;
            for (std::size_t i = 0; i < nTrain; i++) {
                if (std::isfinite((double)pool[i].valueTarget)) { usable++; }
            }
            if (usable == 0) {
                std::printf("  [V1] **这一轮没有可用的价值目标** (老师全都没给根分值), 跳过\n");
                continue;
            }
            const ValMetrics before = valueMetrics(stu, pool, nTrain, pool.size());
            const unsigned long long actorBefore = netDigest(stu.ppo.actorP, "_dag_tmp_actor_a");
            const unsigned long long criticBefore = netDigest(stu.ppo.critic, "_dag_tmp_critic_a");
            const long long vs0 = stu.ppo.valueSamples;
            const long long vst0 = stu.ppo.valueSteps;

            for (int ep = 0; ep < cfg.valueEpochs; ep++) {
                stu.ppo.resetMoeBatchStats();
                int inBatch = 0;
                for (std::size_t i = 0; i < nTrain; i++) {
                    const Sample &s = pool[i];
                    if (!std::isfinite((double)s.valueTarget)) { continue; }
                    stu.ppo.valueGrad(s.state, s.valueTarget);
                    if (++inBatch >= cfg.valueBatch) {
                        stu.ppo.valueApplyGradients(cfg.valueLr);
                        stu.ppo.resetMoeBatchStats();
                        inBatch = 0;
                    }
                }
                if (inBatch > 0) { stu.ppo.valueApplyGradients(cfg.valueLr); }
                std::printf("  [V1] epoch %d/%d: 累计价值样本 %lld, 优化器步 %lld, "
                            "最近一批 lastLoss %.6f\n",
                            ep + 1, cfg.valueEpochs, stu.ppo.valueSamples - vs0,
                            stu.ppo.valueSteps - vst0, stu.ppo.lastLoss);
            }

            const ValMetrics after = valueMetrics(stu, pool, nTrain, pool.size());
            const unsigned long long actorAfter = netDigest(stu.ppo.actorP, "_dag_tmp_actor_b");
            const unsigned long long criticAfter = netDigest(stu.ppo.critic, "_dag_tmp_critic_b");

            /*
               两条承诺的**当场读数** (靠读代码不算证据):
                 * actor 逐字节不变  —— valueGrad 只反到 critic;
                 * critic 变了        —— 否则就是"训了但没生效" (那比没训更糟)。
               留出集上的 MSE / 同号率 / |V| 用来回答"这个 V 能不能当第二意见 (C2)"。
            */
            std::printf("  [V1] 留出集 (n=%lld%s) 训前: MSE %.6f | 同号率 %.1f%% | 平均 |V| %.4f\n",
                        before.n, (cfg.holdout == 0) ? ", **就是训练集**" : "",
                        before.mse, before.signPct, before.meanAbsV);
            std::printf("  [V1] 留出集 (n=%lld) 训后: MSE %.6f | 同号率 %.1f%% | 平均 |V| %.4f\n",
                        after.n, after.mse, after.signPct, after.meanAbsV);
            std::printf("  [V1] 承诺核对: actor 摘要 %016llX -> %016llX (%s) | "
                        "critic 摘要 %016llX -> %016llX (%s)\n",
                        actorBefore, actorAfter,
                        (actorBefore != 0 && actorBefore == actorAfter) ? "逐字节不变 OK"
                                                                       : "**变了 = 违背承诺**",
                        criticBefore, criticAfter,
                        (criticBefore != criticAfter) ? "变了 OK" : "**没变 = 训练没生效**");
            std::printf("  [V1] 丢弃计数: 非有限目标 %lld 条 (必须为 0)\n",
                        stu.ppo.valueTargetSkips);
        }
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
