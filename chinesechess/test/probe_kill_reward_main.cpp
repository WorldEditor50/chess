/*
 * probe_kill_reward_main.cpp - "贪婪杀敌"口径的**奖励信号读数** (不进 ctest)
 * ============================================================================
 *
 * 为什么需要它 (用户口径):
 *   用户: "这个策略的目的是解决将奖励稠密化, 并且放大奖励信号, 但初步测试仍然比不过
 *          mcts-800"。
 *
 *   这两件事**都不能靠肉眼从对局结果读出来**: 对局比分把"奖励口径"和"权重训到什么程度"
 *   混在一起 (工程里已记过: 随机初始化的新 agent 打 MCTS-800 就是 33%~56%, 见
 *   chinesechess/docs/dqnmcts_moe_mcts800_2026_09.md §2; 而训过 200 步的 mlp 自对弈权重是 41.2%,
 *   SFT 版才是 59.5%, 见 chinesechess/docs/agent_optimization_plan_2026_11.md §9.1/§9.3)。
 *   也就是说 **"比不过 MCTS-800" 这件事本身不构成奖励设计好坏的证据** —— 它首先取决于
 *   有没有训练。要先能回答"奖励信号到底稠不稠、大不大", 才谈得上调。
 *
 * 本工具给的就是那两个数 (与 `test_reward_diag` [4] 同一口径, 但可**扫**):
 *
 *   (A) 稠密度: 价值目标 |target| > 0.1 的样本占比 (test_reward_diag 的硬判据是 >30%,
 *       而它在默认口径上一直读到 0.0% —— 那条 FAIL 是改动前就存在的, 见本轮的核实)。
 *   (B) 幅值: |target| 的 均值/中位/最大 (= critic 要拟合的那条曲线的量级)。
 *   (C) 势能 Φ 的**逐手变化**: 安静着法里有多少手的 ΔΦ 不可忽略。这是"稠密化"的
 *       直接机制 —— Φ 若只在吃子时才跳变, 那它就和稀疏的材质奖励没有区别。
 *   (D) 奖励成分: 吃子手的占比 / Σ|材质项| 与 |终局| 之比 (= "材质是否压过胜负")。
 *
 * 为什么要扫多个 arm 而不是只量当前界面口径:
 *   这四个旋钮**耦合**(材质系数 x 终局缩放 = 材质/胜负之比), 单个数的好坏没有意义。
 *   本工具一次跑完几条臂, 让"往哪个方向调"有读数可依。
 *
 * 用法:
 *   cmake --build <build> --target probe_kill_reward
 *   <build>/probe_kill_reward                       # 默认: 2 局 x 60 手上限 x 16 模拟
 *   <build>/probe_kill_reward --games=4 --sims=32 --moves=80
 *   <build>/probe_kill_reward --arm=kill            # 只跑一条臂 (arms: 见 kArms)
 *   <build>/probe_kill_reward --learn=6             # 额外量一次"学得动吗" (critic 相对 MSE)
 *
 * ⚠ 口径说明 (别读错):
 *   * 模拟次数只影响 π 目标, **不影响** valueTarget 的构造 (后者只由奖励/势能/自举决定),
 *     所以这里用很小的 sims 就够, 不必按界面的 1600 跑;
 *   * 每个 arm 都是**全新的随机权重**。这是刻意的: 我们要量的是"目标分布"(奖励口径的
 *     性质), 不是"训完多强"。critic 的 MSE 在这里没有可比性 (它取决于随机初始化的那
 *     一份网), 所以本工具**不**报 loss, 只报目标分布。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "chessboard.h"     /* 只为读界面口径 (greedyKillValuesOf) —— 单一来源 */
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

/* ============================================================
 *  配置
 * ============================================================ */
struct Cfg {
    int games = 2;
    int sims = 16;        /* 只影响 π 目标; 见文件头的口径说明 */
    int moves = 60;       /* 一局手数上限 (与界面训练同档) */
    int quietProbe = 40;  /* 安静着法测 ΔΦ 的手数 */
    int learn = 0;        /* >0 = 额外跑这么多局**真正学习**, 报告 critic 的拟合度 */
    std::string onlyArm;  /* 非空 = 只跑这一条臂 */
};

Cfg g_cfg;

/* 一条实验臂: 四个贪婪旋钮 + 势能开关 */
struct Arm {
    const char *name;
    const char *note;
    bool greedyKill;
    float materialCoef;
    float captureBonus;
    float terminalScale;
    float posWeight;
    float shapingAlpha;
};

/*
   臂的清单。前一条是现役默认口径, 其余是**贪婪口径的调优方向**:
     kill        : 界面当前口径 (运行时被 `greedyKillValuesOf` 覆盖 ⇒ 永远等于真跑的那个)
     kill-matonly: 第一版 (位置权重 0 ⇒ Φ 只留材质, 安静着法零信号)
     kill+a1/a3  : α 的剂量 (1 / 3), 与界面的 2 对照
     kill+term1  : 只把终局还原成 1.0 (单独看"终局缩放"对信号的影响)
     drain       : 失控对照 (材质抬得过高且终局压到 0.05)
*/
const Arm kArms[] = {
    { "default",       "现役默认口径 (材质 x0.1 + 位置势能)", false, 0.1f, 0.0f, 1.0f, 1.0f, 1.0f },
    { "kill",          "贪婪杀敌·界面当前口径",               true,  0.2f, 0.03f, 0.15f, 1.0f, 2.0f },
    { "kill-matonly",  "第一版 (位置权重 0: Φ 只留材质)",     true,  0.2f, 0.03f, 0.15f, 0.0f, 1.0f },
    { "kill+a1",       "贪婪杀敌 + 位置势能 (α=1)",           true,  0.2f, 0.03f, 0.15f, 1.0f, 1.0f },
    { "kill+a3",       "贪婪杀敌 + 位置势能 (α=3, 更放大)",   true,  0.2f, 0.03f, 0.15f, 1.0f, 3.0f },
    { "kill+term1",    "贪婪杀敌 + 位置势能 + 终局不缩",      true,  0.2f, 0.03f, 1.0f,  1.0f, 2.0f },
    { "drain",         "失控对照 (材质 x0.5 终局 x0.05)",     true,  0.5f, 0.05f, 0.05f, 0.0f, 1.0f },
};
const int kArmCount = (int)(sizeof(kArms) / sizeof(kArms[0]));

/* ============================================================
 *  一条臂的读数
 * ============================================================ */
struct Report {
    std::size_t samples = 0;
    double meanAbs = 0.0, medianAbs = 0.0, maxAbs = 0.0;
    double shareGt01 = 0.0;    /* |target| > 0.1 的占比  ← 稠密度 (test_reward_diag 的判据) */
    double shareGt001 = 0.0;   /* |target| > 0.01 的占比 (更松的一档) */
    double stdTarget = 0.0;    /* 目标的离散度 = critic 可利用的信号能量 */
    double captureShare = 0.0; /* 有吃子的手占比 */
    double sumAbsMaterial = 0.0; /* Σ|显式材质项| */
    double sumAbsTerminal = 0.0; /* Σ|终局项| */
    double quietDeltaPhi = 0.0;  /* 安静着法里 |ΔΦ|>1e-3 的占比 ← 势能的逐手稠密度 */
    double meanAbsDeltaPhiQuiet = 0.0;
    /* ---- 学习口径 (只在 --learn=N 时填) ---- */
    int learnSteps = 0;
    double criticMse = 0.0;      /* getLastTrainLoss() = critic 的 MSE */
    double relMse = 0.0;         /* criticMse / σ²(目标) —— 尺度无关的拟合度 */
};

void applyArm(PPOMCTSAgent &ag, const Arm &a)
{
    ag.greedyKill          = a.greedyKill;
    ag.greedyMaterialCoef  = a.materialCoef;
    ag.greedyCaptureBonus  = a.captureBonus;
    ag.greedyTerminalScale = a.terminalScale;
    ag.greedyPosWeight     = a.posWeight;
    /*
       α **两个成员都写**: 贪婪口径读 `greedyShapingAlpha`, 默认口径读 `shapingAlpha`
       (见 shapingAlphaEffective)。两处都设成同一个数, 这一条臂的 α 才没有歧义 ——
       只写一处的话, "greedyKill 开关一翻, α 就变成另一个值"这种坑会被读成"α 没用"。
    */
    ag.greedyShapingAlpha  = a.shapingAlpha;
    ag.shapingAlpha        = a.shapingAlpha;
    /* 只收集、不学习: 学习会把池子里的目标改写成"学过的"版本, 读数就不纯了 */
    ag.replayBatchSize = 0;
}

/*
 *  (C) 势能的逐手变化 —— "稠密化"的直接机制
 *
 *  口径: 从标准开局起, 反复随机走一步**不吃子**的合法棋并读 `potentialOf(sideToMove)`,
 *  统计相邻两手之间 |ΔΦ| > 1e-3 的比例。
 *  ⚠ 必须只走安静着法: 挑"有吃子"的着法会让这个数虚高, 而要回答的正是"安静着法
 *    有没有信号" (test_reward_diag [6] 用的是同一个手法)。
 */
void probeQuietPhi(Chess &env, PPOMCTSAgent &ag, Report &rep, int plies)
{
    env.reset();
    std::mt19937 rng(20240914u);   /* 独立 RNG: 不碰 RL::Random, 免得影响后面的 trainSelfPlay */
    double prev = (double)ag.potentialOf(env.sideToMove);
    int changed = 0, total = 0;
    double sumAbs = 0.0;
    std::vector<Step *> legal;
    for (int ply = 0; ply < plies; ply++) {
        legal.clear();
        env.sample(env.sideToMove, legal);       /* 合法着法 (Step* 来自对象池) */
        if (legal.empty()) {
            Steps::instance().put(legal);
            break;
        }
        /* 只挑**不吃子**的着法; 一手都没有就跳过这一手 (但仍然要落子推进局面) */
        std::vector<Step *> quiet;
        quiet.reserve(legal.size());
        for (std::size_t i = 0; i < legal.size(); i++) {
            if (legal[i]->nextId == Stone::ID_NONE) { quiet.push_back(legal[i]); }
        }
        std::vector<Step *> &pickPool = quiet.empty() ? legal : quiet;
        std::uniform_int_distribution<std::size_t> pick(0, pickPool.size() - 1);
        Step *chosen = pickPool[pick(rng)];
        Step applied = *chosen;                  /* 拷一份: put 之后指针就回池了 */
        const bool isQuiet = (applied.nextId == Stone::ID_NONE);
        Steps::instance().put(legal);
        double dummy = 0.0;
        env.moveForward(&applied, dummy);
        const double phi = (double)ag.potentialOf(env.sideToMove);
        if (isQuiet) {
            const double d = std::fabs(phi - prev);
            sumAbs += d;
            if (d > 1e-3) { changed++; }
            total++;
        }
        prev = phi;
    }
    if (total > 0) {
        rep.quietDeltaPhi = (double)changed / (double)total;
        rep.meanAbsDeltaPhiQuiet = sumAbs / (double)total;
    }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    RL::Random::setSeed(20240914u);

    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (std::strncmp(s, "--games=", 8) == 0)       { g_cfg.games = std::atoi(s + 8); }
        else if (std::strncmp(s, "--sims=", 7) == 0)   { g_cfg.sims = std::atoi(s + 7); }
        else if (std::strncmp(s, "--moves=", 8) == 0)  { g_cfg.moves = std::atoi(s + 8); }
        else if (std::strncmp(s, "--quiet=", 8) == 0)  { g_cfg.quietProbe = std::atoi(s + 8); }
        else if (std::strncmp(s, "--learn=", 8) == 0)  { g_cfg.learn = std::atoi(s + 8); }
        else if (std::strncmp(s, "--arm=", 6) == 0)    { g_cfg.onlyArm = s + 6; }
        else {
            std::printf("[错误] 未知参数 %s (可选: --games= --sims= --moves= --quiet= --learn= --arm=)\n", s);
            return 2;
        }
    }
    if (g_cfg.games <= 0 || g_cfg.sims <= 0 || g_cfg.moves <= 0) {
        std::printf("[错误] --games/--sims/--moves 都必须 > 0\n");
        return 2;
    }

    std::printf("=== probe_kill_reward: 奖励信号的稠密度与幅值 ===\n");
    std::printf("口径: %d 局 x %d 手上限 x %d 模拟 (随机权重; 只读目标分布, 不训练)\n\n",
                g_cfg.games, g_cfg.moves, g_cfg.sims);

    /*
        先打一行"界面口径到底是多少" —— 与下面 arm 表对账, 免得"工具里调好的数"与
        "界面上真跑的数"两张皮 (本工程最怕的那类静默偏移)。
    */
    {
        bool on = false;
        float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 0.0f, sa = 1.0f;
        ChessBoard::greedyKillValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                       &on, &mc, &cb, &ts, &pw, &sa);
        std::printf("界面口径 (ChessBoard::greedyKillValuesOf): 开=%d 材质=%.2f 每子=%.2f "
                    "终局=%.2f 位置权重=%.2f α=%.2f\n\n",
                    (int)on, (double)mc, (double)cb, (double)ts, (double)pw, (double)sa);
    }

    for (int a = 0; a < kArmCount; a++) {
        Arm arm = kArms[a];
        if (!g_cfg.onlyArm.empty() && g_cfg.onlyArm != arm.name) { continue; }
        /*
           `kill` 这条臂的五个数**一律来自 ChessBoard::greedyKillValuesOf** ——
           这样"探针量到的口径"与"界面真跑的口径"不可能漂开 (本工程最怕的那类静默偏移)。
        */
        if (std::strcmp(arm.name, "kill") == 0) {
            bool on = false;
            float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
            ChessBoard::greedyKillValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                           &on, &mc, &cb, &ts, &pw, &sa);
            if (!on) {
                std::printf("--- arm: kill ---\n"
                            "   (口径开关关着 => 与 mlp 老口径逐位相同, 跳过)\n\n");
                continue;
            }
            arm.greedyKill = true;
            arm.materialCoef = mc;
            arm.captureBonus = cb;
            arm.terminalScale = ts;
            arm.posWeight = pw;
            arm.shapingAlpha = sa;
        }

        Chess env;
        env.reset();
        PPOMCTSAgent ag(env, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/true,
                        RL::PPO::Backbone::MlpExperts);
        applyArm(ag, arm);

        Report rep;
        /* ---- (C) 先测势能的逐手稠密度 (与对局无关, 单独一段随机走子) ---- */
        {
            Chess quietEnv;
            quietEnv.reset();
            PPOMCTSAgent quietAg(quietEnv, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                                 /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
            applyArm(quietAg, arm);
            probeQuietPhi(quietEnv, quietAg, rep, g_cfg.quietProbe);
        }

        /* ---- (A)(B)(D) 真实 trainSelfPlay -> 回放池 ---- */
        RL::Random::setSeed(20240914u);
        ag.trainSelfPlay(g_cfg.games, g_cfg.sims, g_cfg.moves, false, 1.0f, 0.1f);

        const std::size_t n = ag.ppo.replaySize();
        rep.samples = n;
        if (n > 0) {
            std::vector<double> absT;
            absT.reserve(n);
            double sum = 0.0, sumSq = 0.0, maxAbs = 0.0;
            int gt01 = 0, gt001 = 0;
            for (std::size_t i = 0; i < n; i++) {
                const double t = (double)ag.ppo.replay[i].valueTarget;
                const double at = std::fabs(t);
                absT.push_back(at);
                sum += at;
                sumSq += t * t;
                maxAbs = std::max(maxAbs, at);
                if (at > 0.1) { gt01++; }
                if (at > 0.01) { gt001++; }
            }
            std::sort(absT.begin(), absT.end());
            rep.meanAbs = sum / (double)n;
            rep.medianAbs = absT[absT.size() / 2];
            rep.maxAbs = maxAbs;
            rep.shareGt01 = (double)gt01 / (double)n;
            rep.shareGt001 = (double)gt001 / (double)n;
            (void)sumSq;
            /* 离散度按**带符号**的目标算 (critic 要拟合的是带符号的那条曲线) */
            double sumSigned = 0.0, sumSignedSq = 0.0;
            for (std::size_t i = 0; i < n; i++) {
                const double t = (double)ag.ppo.replay[i].valueTarget;
                sumSigned += t;
                sumSignedSq += t * t;
            }
            const double mu = sumSigned / (double)n;
            const double var = std::max(0.0, sumSignedSq / (double)n - mu * mu);
            rep.stdTarget = std::sqrt(var);
        }

        /* ---- (D) 奖励成分: 从轨迹里数吃子手 / 材质项 / 终局项 ---- */
        {
            /* 重新跑一局, 这次直接看每手的 rawReward 与 potential (轨迹是局部的,
               所以用一个"边跑边记"的探针: 只统计 replay 里的 rawReward 字段) */
            double sumAbsRaw = 0.0;
            int captures = 0;
            for (std::size_t i = 0; i < n; i++) {
                const RL::PPO::ReplaySample &s = ag.ppo.replay[i];
                sumAbsRaw += std::fabs((double)s.rawReward);
                /*
                   一次吃子的即时奖励在两种口径下都 > 每步代价的 10 倍
                   (默认 0.049 / 贪婪 0.129 vs 0.001), 所以这是个稳健的判据。
                */
                if (std::fabs((double)s.rawReward) > 0.005) { captures++; }
            }
            rep.captureShare = (n > 0) ? (double)captures / (double)n : 0.0;
            rep.sumAbsMaterial = sumAbsRaw;
            /*
               终局项: 这里的样本是**截断/终局**混合, 终局那一项的幅值就是
               `terminalRewardScale()` (自举值另算), 所以直接读口径即可。
            */
            rep.sumAbsTerminal = (arm.greedyKill ? (double)arm.terminalScale : 1.0);
        }

        /* ---- 打印 ---- */
        std::printf("--- arm: %s (%s) ---\n", arm.name, arm.note);
        std::printf("   旋钮: greedyKill=%d 材质=%.2f 每子=%.2f 终局=%.2f 位置权重=%.2f α=%.1f\n",
                    (int)arm.greedyKill, (double)arm.materialCoef, (double)arm.captureBonus,
                    (double)arm.terminalScale, (double)arm.posWeight,
                    (double)arm.shapingAlpha);
        std::printf("   [C] 势能逐手稠密度: 安静着法里 |ΔΦ|>1e-3 的占比 = %.1f%% "
                    "(平均 |ΔΦ| = %.4f)\n",
                    100.0 * rep.quietDeltaPhi, rep.meanAbsDeltaPhiQuiet);
        if (rep.samples == 0) {
            std::printf("   [A/B] 没有样本 (跳过)\n\n");
            continue;
        }
        std::printf("   [A] 稠密度: |target|>0.1 占比 = %.1f%% | >0.01 占比 = %.1f%% "
                    "(条数 %llu)\n",
                    100.0 * rep.shareGt01, 100.0 * rep.shareGt001,
                    (unsigned long long)rep.samples);
        std::printf("   [B] 幅值  : 均值=%.4f 中位=%.4f 最大=%.4f | 目标标准差=%.4f\n",
                    rep.meanAbs, rep.medianAbs, rep.maxAbs, rep.stdTarget);
        std::printf("   [D] 成分  : 吃子手占比=%.1f%% | Σ|即时奖励|=%.2f | 终局项=%.2f\n",
                    100.0 * rep.captureShare, rep.sumAbsMaterial, rep.sumAbsTerminal);

        /*
           ---- (E) 学得动吗 (只有 --learn=N 时跑) ----
           为什么要这一节: [A]/[B] 只说明"目标有信号、够大", 不说明 critic **拟合得动**。
           目标放大 2 倍而 MSE 也放大 4 倍的话, 相对误差没变 —— 那就谈不上"信号更好用"。
           所以这里报两个数:
             criticMse : getLastTrainLoss() (critic 的 MSE, 绝对值)
             relMse    : criticMse / σ²(目标)  ← **尺度无关**, 跨臂可比
           ⚠ 样本量与更新次数在各臂之间**完全一致** (同样的 seed/局数/模拟数), 所以这是
             配对比较; 但它仍是"随机权重起步 + 十几局"的短程读数, 只能用来排序候选口径,
             不能当成"棋力强多少"的证据。
        */
        if (g_cfg.learn > 0) {
            Chess learnEnv;
            learnEnv.reset();
            PPOMCTSAgent learner(learnEnv, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                                 /*withGrad=*/true, RL::PPO::Backbone::MlpExperts);
            applyArm(learner, arm);
            learner.replayBatchSize = 32;   /* 显式给批大小: 两臂必须同一条学习节律 */
            RL::Random::setSeed(20240914u);
            learner.trainSelfPlay(g_cfg.learn, g_cfg.sims, g_cfg.moves, false, 1.0f, 0.1f);
            rep.learnSteps = learner.learnSteps;
            rep.criticMse = (double)learner.getLastTrainLoss();
            const double sigma2 = rep.stdTarget * rep.stdTarget;
            rep.relMse = (sigma2 > 1e-12) ? rep.criticMse / sigma2 : 0.0;
            std::printf("   [E] 学习  : 更新 %d 次 | critic MSE=%.6f | 相对 MSE=%.4f "
                        "(MSE/σ², 越小越好)\n",
                        rep.learnSteps, rep.criticMse, rep.relMse);
        }
        std::printf("\n");
    }

    std::printf("=== [F] 同权重下 默认口径 vs 贪婪口径 的走子是否逐手相同 ===\n");
    /*
       这一节回答的是用户那句"初步测试比不过 mcts-800"最容易被误读的地方:
       奖励口径**只影响学习**, 不进网络、不进前向。所以在**同一份权重**下, 两支的
       selectMove 必须**逐手相同** —— 也就是说"载入权重直接打 MCTS-800"这个测试里,
       贪婪口径**根本不起作用**, 两臂的比分差只能来自噪声/开局/先后手, 与奖励设计无关。

       做法: 用**同一个 seed** 构造两次 agent (RL::Random 是带种子的, 所以两次随机初始化
       逐位相同 ⇒ 两支是同一个网络的两个副本), 各在一份相同的棋盘上跑同样的局面,
       比 (起点, 终点) 是否一致。温度 0 + 关掉根噪声 = 纯 argmax。
    */
    {
        using CB = ChessBoard;
        const int kPositions = 4;
        const int kSims = 64;
        Chess envA;
        envA.reset();
        RL::Random::setSeed(20241123u);
        PPOMCTSAgent refArm(envA, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                            /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
        refArm.rootNoise = false;
        refArm.evalRootNoise = false;

        Chess envB;
        envB.reset();
        RL::Random::setSeed(20241123u);   /* **同一个 seed** ⇒ 同一个初始网络 */
        PPOMCTSAgent killArm(envB, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                             /*withGrad=*/false, RL::PPO::Backbone::MlpExperts);
        killArm.rootNoise = false;
        killArm.evalRootNoise = false;
        bool on = false;
        float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
        CB::greedyKillValuesOf(CB::AGENT_PPOMCTS_MLP_KILL, &on, &mc, &cb, &ts, &pw, &sa);
        killArm.greedyKill = on;
        killArm.greedyMaterialCoef = mc;
        killArm.greedyCaptureBonus = cb;
        killArm.greedyTerminalScale = ts;
        killArm.greedyPosWeight = pw;
        killArm.greedyShapingAlpha = sa;

        int same = 0, total = 0;
        std::mt19937 rng(20241123u);
        for (int p = 0; p < kPositions; p++) {
            /* 两份**相同**的局面: 先随机走 p*6 手 (同一颗 RNG, 所以两边走法相同) */
            std::mt19937 adv(20241123u + (unsigned)p);
            Chess bA = envA, bB = envA;   /* 同一个起点 */
            for (int k = 0; k < p * 6; k++) {
                std::vector<Step *> legal;
                bA.sample(bA.sideToMove, legal);
                if (legal.empty()) { Steps::instance().put(legal); break; }
                std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
                Step applied = *legal[pick(adv)];
                Steps::instance().put(legal);
                double dummy = 0.0;
                bA.moveForward(&applied, dummy);
            }
            bB = bA;                      /* 两边局面逐位相同 */

            /*
               selectMove 用的是 agent **自己的** chess 成员 (签名里没有棋盘), 所以这里
               按 `valueOfPosition` 的同一纪律临时换/还原 —— 两个 agent 各拿一份逐位相同的局面。
            */
            refArm.chess = bA;
            killArm.chess = bB;
            const Step mRef = refArm.selectMove(bA.sideToMove, kSims, 0.0f);
            const Step mKill = killArm.selectMove(bB.sideToMove, kSims, 0.0f);
            total++;
            const bool equal = (mRef.id == mKill.id && mRef.nextId == mKill.nextId);
            if (equal) { same++; }
            std::printf("   局面 %d: 默认=(%d->%d) 贪婪=(%d->%d) %s\n", p,
                        mRef.id, mRef.nextId, mKill.id, mKill.nextId,
                        equal ? "一致" : "**不同**");
        }
        std::printf("   一致 %d / %d\n", same, total);
        std::printf("   读法: 奖励口径不进网络、不进前向 ⇒ 同权重下**必须**逐手相同。\n");
        std::printf("         所以\"载入权重直接打 MCTS-800\"这个测试里, 贪婪口径不起作用;\n");
        std::printf("         要比出奖励口径的差别, 只有**训练**这一条路 (见文件头)。\n");
        if (same != total) {
            std::printf("   ⚠ 出现不一致 = 有东西把奖励口径泄漏进了推理 (例如某个分支读了\n");
            std::printf("     greedy 成员去改搜索), 那是 bug, 不是特性。\n");
            return 1;
        }
    }

    std::printf("=== 读法 ===\n");
    std::printf("  [C] 是**根因**: Φ 若只在吃子时跳变, 那它和稀疏的材质奖励没有区别 ——\n");
    std::printf("      位置/将安全项才是唯一逐手变化的成分 (默认口径里 [C] 应当明显 > 0)。\n");
    std::printf("  [A] 是 test_reward_diag [4] 的同一判据 (>30% 才算'有信号')。\n");
    std::printf("  [B] 是 critic 要拟合的量级; 它**不是**越大越好 —— 目标方差太大会让\n");
    std::printf("      MSE 长期下不去 (工程里已实测过'V 越大越有害'那一档, 见 §7 的剂量扫描)。\n");
    std::printf("  ⚠ 本工具**不**测棋力: 随机权重打 MCTS-800 的读数是 33%%~56%%,\n");
    std::printf("    与奖励设计无关 (见文件头)。棋力要另跑 bench_agent_arena 的配对局。\n");
    return 0;
}
