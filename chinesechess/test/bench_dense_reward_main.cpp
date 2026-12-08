/*
 * bench_dense_reward_main.cpp - "稠密奖励口径"的**配对棋力对照** (不进 ctest)
 * ============================================================================
 *
 * 为什么需要它 (用户口径):
 *   用户给了一整套"多层面同时动手"的稀疏奖励方案 (奖励塑形 / 训练信号来源 / 探索 /
 *   课程), 并要求**对比验证棋力**。
 *
 *   这件事在本工程有两条硬约束, 决定了本工具长什么样:
 *
 *   ① **奖励口径不进网络、不进前向** (`probe_kill_reward` 的 [F] 实测: 同权重下两支
 *      `selectMove` **逐手相同**)。所以"载入同一份权重直接对打"永远得到 50% —— 那不是
 *      读数, 是恒等式。要量出奖励口径的差别, 只有**训练**这一条路。
 *   ② 从**随机权重**出发跑几十局, 两臂都还在"乱下"区间 (文档: 随机初始化 vs MCTS-800
 *      是 33%~56%), 差别会被噪声吃掉。所以本工具从**同一份已训练权重**出发
 *      (`weights/_sft_mlp` 之类), 让两臂只差"奖励口径"这一项。
 *
 * 另一条让它值得跑的理由 (来自本工程自己的记录):
 *   SFT 出来的权重 **critic 从来没被训练过** (`BC 只写 lastActorLoss`, 见
 *   chinesechess/docs/agent_optimization_plan_2026_11.md §9.2 的"口径自检"一行)。而 MCTS 的叶子
 *   估值读的就是 critic ⇒ 从 `_sft_mlp` 出发、只做"critic + actor 的短程再训练",
 *   恰好是"稠密奖励有没有让 value 学得更准"最有判别力的实验条件。
 *
 * 它做什么 (一次运行 = 一场完整实验):
 *   1. 两臂各自**载入同一份权重** (同一份起点, 单一变量);
 *   2. 各自**训练 N 局** (同 seed / 同随机开局 / 同模拟数 / 同学习节拍);
 *   3. **配对对打**: 同一批随机开局, 每个开局两局 (A 先红再黑), 统计得分率 + Wilson 95% CI;
 *   4. 同时报**训练前后的 critic 读数** (MSE、价值目标的稠密度与幅值) —— 那是"棋力差"
 *      的因果链, 分数只是终点。
 *
 * 用法:
 *   cmake --build <build> --target bench_dense_reward
 *   # 默认: 从 _sft_mlp 出发, 两臂各训 40 局 (16 模拟), 再对打 40 对 = 80 局
 *   <build>/bench_dense_reward --load=weights/_sft_mlp
 *   # 快速冒烟 (接线用, 不是读数):
 *   <build>/bench_dense_reward --load=weights/_sft_mlp --train=4 --pairs=4 --sims=16
 *
 * ⚠ 统计口径 (别把噪声读成结论):
 *   n=80 局时 Wilson 区间半宽约 ±11pp; 要分辨 60% 与 50% 需要 n≥100 对以上。
 *   本工具会把区间跨过 50% 的场次显式标成 `inconclusive` —— 与 bench_agent_arena 同一口径。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "chessboard.h"      /* 只为读界面口径 (greedyKillValuesOf) —— 单一来源 */
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

/* ============================================================
 *  配置
 * ============================================================ */
struct Cfg {
    std::string load = "weights/_sft_mlp";  /* 两臂共同的起点 (单一变量) */
    int train = 40;        /* 每臂训练局数 (0 = 不训练, 只对打 = 阴性对照) */
    int trainSims = 16;    /* 训练时的每步模拟数 (省时间; 只影响数据质量, 不影响口径) */
    int trainMoves = 60;   /* 训练局手数上限 (与界面训练同档) */
    int pairs = 40;        /* 对打的配对数 (每对 2 局: A 先红再黑) => 总 2*pairs 局) */
    int evalSims = 64;     /* 对打时两臂的模拟数 (必须相同 = 等预算) */
    int evalMoves = 120;   /* 对打局手数上限 (与界面一致, 谁先到上限按子力裁定) */
    unsigned seed = 20241123u;
    /*
       ---- [2026-11] 臂 B 的**训练 seed** (默认 = 臂 A 的 seed) ----
       这是本工具最重要的一个对照开关: 把两臂的口径设成**完全相同**、只让训练 seed 不同,
       就得到**零分布** (null distribution) —— 两臂没有任何真实差异时, 这套"训练+配对对打"
       流程自己会摆动多少。
       为什么必须有它: 实测同一口径换 seed, 配对得分率在 **17.8% ↔ 48.6%** 之间跳
       (差 31pp), 而单次运行给出的 Wilson 区间看起来"不跨 50%"。也就是说**没有零分布,
       任何"某臂更强"的读数都无法解释** —— 分不清是配置差异还是训练随机性。
       用法: `--seed=555 --seed-b=777` 且把 --b-* 全部设成与 A 相同。
    */
    unsigned seedB = 0;    /* 0 = 跟随 seed (两臂同 seed, 这是旧的对照臂口径) */
    bool verbose = false;
    /*
       ---- 臂 B 的覆盖旋钮 (消融用) ----
       为什么必须有它们: 界面那套口径同时改了**四件事** (材质/每子/终局/α)。第一轮实测
       B 赢 74:16 (−266 Elo) 时, 这个差可能来自任何一项 —— 尤其是 α:
       α 乘在势能上 ⇒ critic 学到的 V 尺度也 ×2 ⇒ **MCTS 的叶子价值尺度变了**,
       而"叶子价值尺度"本身就会改搜索行为 (工程实测过"V 越大越有害"的剂量曲线)。
       不把这四件事拆开, 就无法判断"稠密化"到底有没有功劳。
       任一项未给 = 用界面口径 (单一来源)。
    */
    float bMat = -1.0f, bBonus = -1.0f, bTerm = -1.0f, bPos = -1.0f, bAlpha = -1.0f;
    float bBeta = 0.0f;    /* valueMixSearch: V_root 混入价值目标 (§二-4) */
    /* [2026-11 防黑客] 两条安全阀: -1 = 用界面口径; >=0 覆盖 */
    float bDraw = -1.0f;   /* 和棋值 = fraction × 终局量级 */
    /*
       ⚠ 单独一个"是否给过"的标志: 和棋惩罚的**合法值是负数**, 所以拿
       `bDraw >= 0.0f` 当"给了没给"的判据是错的 —— 那样 `--b-draw=-0.1` 会被当成
       "没给", 静默退回界面口径。本轮实测踩到了它: 同 seed 的"开/关"两组读数
       **逐位相同** (胜/和/负、熵、吃子数全一样), 正是这个死旋钮的形状。
       `-1.0f` 仍留着当"未给"的显示值, 判断一律看这个 bool。
    */
    bool  bDrawGiven = false;
    int   bDecay = -1;     /* 塑形衰减窗口 (局); 0 = 不退火 */
    float bAlphaTo = -1.0f;/* 退火终点 α */
    /* [2026-11] U1: leafValueScale —— 与 α 相乘决定 MCTS 叶子价值的量级。
       工程实测过"V 越大越有害"的剂量曲线, 而 α 放大后 critic 学到的 V 尺度也变大,
       所以这两个旋钮**必须一起扫**。默认 -1 = 不覆盖 (类值 1.0)。
       两侧都要能设: A 的剂量也要能扫, 否则"只改 B"会被误读成"改口径有用"。 */
    float aLeaf = -1.0f, bLeaf = -1.0f;
    int maxMovesOverride = -1;
};

Cfg g_cfg;

/* 一条臂的口径: 直接用界面那五个数 (或默认口径) */
struct ArmCfg {
    const char *name = "default";
    bool greedyKill = false;
    float materialCoef = 0.1f;
    float captureBonus = 0.0f;
    float terminalScale = 1.0f;
    float posWeight = 1.0f;
    float shapingAlpha = 1.0f;
    float valueMixSearch = 0.0f;   /* [方案 §二-4] V_root 混入价值目标 */
    /* [2026-11 防黑客] 两条安全阀 */
    float drawFraction = 0.0f;     /* 和棋值 = fraction × 终局量级 (0 = 和棋为 0) */
    int   decayEpisodes = 0;       /* >0 = 塑形衰减窗口 */
    float alphaTo = 1.0f;          /* 退火终点 */
};

void applyArm(PPOMCTSAgent &ag, const ArmCfg &a)
{
    ag.greedyKill          = a.greedyKill;
    ag.greedyMaterialCoef  = a.materialCoef;
    ag.greedyCaptureBonus  = a.captureBonus;
    ag.greedyTerminalScale = a.terminalScale;
    ag.greedyPosWeight     = a.posWeight;
    ag.greedyShapingAlpha  = a.shapingAlpha;
    ag.shapingAlpha        = a.shapingAlpha;
    ag.valueMixSearch      = a.valueMixSearch;
    ag.drawRewardFraction   = a.drawFraction;
    ag.shapingDecayEpisodes = a.decayEpisodes;
    ag.shapingAlphaTo       = a.alphaTo;
}

/* ============================================================
 *  [2026-11 U4] 策略熵 —— "策略塌缩"的直接读数
 * ============================================================
 *  方案里反复强调"稀疏奖励下策略容易塌缩 (缩头)"。本工程此前**没有这条读数**,
 *  于是"有没有塌缩"只能靠棋力间接推。这里直接量: 取该 agent 在**当前局面**上、
 *  对**合法集**归一的策略分布, 算归一化熵 H/log(|A_legal|) ∈ [0,1]。
 *    ≈1 = 近乎均匀 (没学到偏好)   ≈0 = 几乎 one-hot (塌缩)
 *  ⚠ 用 `actionMasked` 而不是 visits: visits 被搜索预算截断 (sims < 分支数时每孩子
 *    恰好 1 次 ⇒ 分布恒均匀), 那会把"搜索没铺开"误读成"策略均匀"。
 *    策略头是网络的**输出**, 不受预算影响 —— 这才是"塌缩"该量的东西。
 */
double policyEntropyNorm(PPOMCTSAgent &ag, const Chess &c, int color)
{
    ag.chess = c;
    RL::Tensor state(PPOMCTSAgent::STATE_DIM, 1);
    ag.encodeStateFor(color, state);
    std::vector<Step *> steps;
    std::vector<int> idx;
    RL::Tensor mask(PPOMCTSAgent::ACTION_DIM, 1);
    ag.getLegalActions(color, steps, idx, mask);
    Steps::instance().put(steps);
    if (idx.size() < 2) { return -1.0; }     /* 只有一手可走: 熵无定义, 不计 */
    std::vector<float> probs;
    if (!ag.ppo.actionMasked(state, idx, probs) || probs.empty()) { return -1.0; }
    double h = 0.0, sum = 0.0;
    for (float p : probs) { sum += (double)p; }
    if (sum <= 0.0) { return -1.0; }
    for (float p : probs) {
        const double q = (double)p / sum;
        if (q > 1e-12) { h -= q * std::log(q); }
    }
    const double hmax = std::log((double)probs.size());
    return (hmax > 1e-12) ? (h / hmax) : -1.0;
}

/* 从界面元数据取"稠密口径" (单一来源: 与界面真跑的口径永不漂开), 再按覆盖旋钮改 */
ArmCfg denseArmFromBoard()
{
    ArmCfg a;
    a.name = "dense";
    bool on = false;
    float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
    ChessBoard::greedyKillValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                   &on, &mc, &cb, &ts, &pw, &sa);
    a.greedyKill = on;
    a.materialCoef = mc;
    a.captureBonus = cb;
    a.terminalScale = ts;
    a.posWeight = pw;
    a.shapingAlpha = sa;
    /* 消融覆盖 (>=0 才生效) */
    if (g_cfg.bMat >= 0.0f)   { a.materialCoef = g_cfg.bMat; }
    if (g_cfg.bBonus >= 0.0f) { a.captureBonus = g_cfg.bBonus; }
    if (g_cfg.bTerm >= 0.0f)  { a.terminalScale = g_cfg.bTerm; }
    if (g_cfg.bPos >= 0.0f)   { a.posWeight = g_cfg.bPos; }
    if (g_cfg.bAlpha >= 0.0f) { a.shapingAlpha = g_cfg.bAlpha; }
    a.valueMixSearch = g_cfg.bBeta;
    /* [2026-11 防黑客] 安全阀: 未给就用界面口径 (单一来源); 判断看 bDrawGiven */
    if (g_cfg.bDrawGiven) { a.drawFraction = g_cfg.bDraw; }
    else {
        int decayEp = 0;
        float alphaTo = 1.0f, drawFrac = 0.0f;
        ChessBoard::antiHackValuesOf(ChessBoard::AGENT_PPOMCTS_MLP_KILL,
                                     &decayEp, &alphaTo, &drawFrac);
        a.drawFraction = drawFrac;
        a.decayEpisodes = decayEp;
        a.alphaTo = alphaTo;
    }
    if (g_cfg.bDecay >= 0) { a.decayEpisodes = g_cfg.bDecay; }
    if (g_cfg.bAlphaTo >= 0.0f) { a.alphaTo = g_cfg.bAlphaTo; }
    return a;
}

/* Wilson 95% 区间 (与 bench_agent_arena 同一口径) */
void wilson(double wins, double n, double &lo, double &hi)
{
    if (n <= 0.0) { lo = 0.0; hi = 1.0; return; }
    const double z = 1.959963984540054;
    const double p = wins / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double half = (z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom;
    lo = std::max(0.0, center - half);
    hi = std::min(1.0, center + half);
}

/* 价值目标的体检 (与 probe_kill_reward 的 [A]/[B] 同口径) */
struct TargetStat {
    std::size_t n = 0;
    double meanAbs = 0.0;
    double shareGt01 = 0.0;
    double stdTarget = 0.0;
};

TargetStat targetStatOf(const PPOMCTSAgent &ag)
{
    TargetStat st;
    st.n = ag.ppo.replaySize();
    if (st.n == 0) { return st; }
    double sumAbs = 0.0, s1 = 0.0, s2 = 0.0;
    int many = 0;
    for (std::size_t i = 0; i < st.n; i++) {
        const double t = (double)ag.ppo.replay[i].valueTarget;
        sumAbs += std::fabs(t);
        s1 += t;
        s2 += t * t;
        if (std::fabs(t) > 0.1) { many++; }
    }
    st.meanAbs = sumAbs / (double)st.n;
    st.shareGt01 = (double)many / (double)st.n;
    const double mu = s1 / (double)st.n;
    st.stdTarget = std::sqrt(std::max(0.0, s2 / (double)st.n - mu * mu));
    return st;
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (std::strncmp(s, "--load=", 7) == 0)        { g_cfg.load = s + 7; }
        else if (std::strncmp(s, "--train=", 8) == 0)  { g_cfg.train = std::atoi(s + 8); }
        else if (std::strncmp(s, "--train-sims=", 13) == 0) { g_cfg.trainSims = std::atoi(s + 13); }
        else if (std::strncmp(s, "--train-moves=", 14) == 0) { g_cfg.trainMoves = std::atoi(s + 14); }
        else if (std::strncmp(s, "--pairs=", 8) == 0)  { g_cfg.pairs = std::atoi(s + 8); }
        else if (std::strncmp(s, "--sims=", 7) == 0)   { g_cfg.evalSims = std::atoi(s + 7); }
        else if (std::strncmp(s, "--moves=", 8) == 0)  { g_cfg.evalMoves = std::atoi(s + 8); }
        else if (std::strncmp(s, "--seed=", 7) == 0)   { g_cfg.seed = (unsigned)std::strtoul(s + 7, nullptr, 10); }
        else if (std::strncmp(s, "--seed-b=", 9) == 0) { g_cfg.seedB = (unsigned)std::strtoul(s + 9, nullptr, 10); }
        else if (std::strncmp(s, "--b-mat=", 8) == 0)  { g_cfg.bMat = (float)std::atof(s + 8); }
        else if (std::strncmp(s, "--b-bonus=", 10) == 0) { g_cfg.bBonus = (float)std::atof(s + 10); }
        else if (std::strncmp(s, "--b-term=", 9) == 0) { g_cfg.bTerm = (float)std::atof(s + 9); }
        else if (std::strncmp(s, "--b-pos=", 8) == 0)  { g_cfg.bPos = (float)std::atof(s + 8); }
        else if (std::strncmp(s, "--b-alpha=", 10) == 0) { g_cfg.bAlpha = (float)std::atof(s + 10); }
        else if (std::strncmp(s, "--b-beta=", 9) == 0) { g_cfg.bBeta = (float)std::atof(s + 9); }
        else if (std::strncmp(s, "--b-draw=", 9) == 0) { g_cfg.bDraw = (float)std::atof(s + 9); g_cfg.bDrawGiven = true; }
        else if (std::strncmp(s, "--b-decay=", 10) == 0) { g_cfg.bDecay = std::atoi(s + 10); }
        else if (std::strncmp(s, "--b-alpha-to=", 13) == 0) { g_cfg.bAlphaTo = (float)std::atof(s + 13); }
        else if (std::strncmp(s, "--a-leaf=", 9) == 0)  { g_cfg.aLeaf = (float)std::atof(s + 9); }
        else if (std::strncmp(s, "--b-leaf=", 9) == 0)  { g_cfg.bLeaf = (float)std::atof(s + 9); }
        else if (std::strcmp(s, "--verbose") == 0)     { g_cfg.verbose = true; }
        else {
            std::printf("[错误] 未知参数 %s\n"
                        "  可选: --load= --train= --train-sims= --train-moves= --pairs= "
                        "--sims= --moves= --seed= --verbose\n"
                        "  消融 (只改臂 B): --b-mat= --b-bonus= --b-term= --b-pos= "
                        "--b-alpha= --b-beta= --b-draw= --b-decay= --b-alpha-to=\n", s);
            return 2;
        }
    }

    const ArmCfg armA = ArmCfg();          /* 默认口径 (= 界面上 mlp 那一支) */
    const ArmCfg armB = denseArmFromBoard();

    std::printf("=== bench_dense_reward: 稠密奖励口径的配对棋力对照 ===\n");
    std::printf("起点权重: %s (两臂**同一份**)\n", g_cfg.load.c_str());
    std::printf("臂 A (default): greedy=%d 材质=%.2f 每子=%.2f 终局=%.2f 位置=%.2f α=%.2f β=%.2f"
                " | 和棋=%.3f 衰减=%d 局->α%.2f\n",
                (int)armA.greedyKill, (double)armA.materialCoef, (double)armA.captureBonus,
                (double)armA.terminalScale, (double)armA.posWeight,
                (double)armA.shapingAlpha, (double)armA.valueMixSearch,
                (double)armA.drawFraction, armA.decayEpisodes, (double)armA.alphaTo);
    std::printf("臂 B (dense)  : greedy=%d 材质=%.2f 每子=%.2f 终局=%.2f 位置=%.2f α=%.2f β=%.2f"
                " | 和棋=%.3f 衰减=%d 局->α%.2f\n",
                (int)armB.greedyKill, (double)armB.materialCoef, (double)armB.captureBonus,
                (double)armB.terminalScale, (double)armB.posWeight,
                (double)armB.shapingAlpha, (double)armB.valueMixSearch,
                (double)armB.drawFraction, armB.decayEpisodes, (double)armB.alphaTo);
    std::printf("训练: 每臂 %d 局 x %d 手上限 x %d 模拟 | 对打: %d 对 x 2 局 x %d 模拟 (等预算)\n\n",
                g_cfg.train, g_cfg.trainMoves, g_cfg.trainSims, g_cfg.pairs, g_cfg.evalSims);

    const int trainSeedB = (g_cfg.seedB != 0u) ? (int)g_cfg.seedB : (int)g_cfg.seed;
    std::printf("训练 seed: A=%u | B=%d%s\n", g_cfg.seed, trainSeedB,
                (g_cfg.seedB != 0u) ? "  <== **不同 seed**: 这是零分布对照" : "");

    /* ------------------------------------------------------------
     *  1. 两臂各建一份 agent, 载入**同一份**权重, 各自训练
     * ------------------------------------------------------------ */
    Chess envA;
    envA.reset();
    Chess envB;
    envB.reset();
    RL::Random::setSeed(g_cfg.seed);
    PPOMCTSAgent a(envA, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/true,
                   RL::PPO::Backbone::MlpExperts);
    RL::Random::setSeed((unsigned)trainSeedB);
    PPOMCTSAgent b(envB, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f, /*withGrad=*/true,
                   RL::PPO::Backbone::MlpExperts);
    applyArm(a, armA);
    applyArm(b, armB);
    if (g_cfg.aLeaf >= 0.0f) { a.leafValueScale = g_cfg.aLeaf; }
    if (g_cfg.bLeaf >= 0.0f) { b.leafValueScale = g_cfg.bLeaf; }
    std::printf("叶子价值缩放: A=%.2f | B=%.2f (与 α 相乘决定搜索里的价值量级)\n",
                (double)a.leafValueScale, (double)b.leafValueScale);

    if (!a.loadModel(g_cfg.load)) {
        std::printf("[错误] 臂 A 载入 %s 失败 (参数结构与 MlpExperts 不符?)\n",
                    g_cfg.load.c_str());
        return 1;
    }
    if (!b.loadModel(g_cfg.load)) {
        std::printf("[错误] 臂 B 载入 %s 失败\n", g_cfg.load.c_str());
        return 1;
    }
    std::printf("两臂已载入同一份权重 (单一变量 = 奖励口径)\n");

    /* 训练前的目标体检 (0 局时池子是空的; 这里只占位, 训练后再读) */
    std::vector<RL::Diag::GameStat> logA, logB;
    if (g_cfg.train > 0) {
        /*
           训练口径: 同 seed / 同随机开局手数 / 同模拟数 / 同学习节拍。
           `openingPlies > 0` 让每局从不同的随机开局起步 —— 否则同一个权重下每一局都是
           同一盘棋 (见 ppomcts_agent.h 的 openingPlies 说明)。
        */
        for (auto *ag : {&a, &b}) {
            ag->openingPlies = 6;
            ag->replayBatchSize = 32;
            ag->gameLog = nullptr;
        }
        /*
           `openingSeed` 跟着**各自那一臂的训练 seed** 走: 随机开局是训练随机性的一部分,
           零分布对照要连它一起变 —— 否则"只有网络更新的随机流不同"会低估真实摆幅。
        */
        a.openingSeed = (unsigned long long)g_cfg.seed;
        b.openingSeed = (unsigned long long)trainSeedB;
        /*
           [2026-11] 数**训练局的结束方式** —— 这是"和棋惩罚到底会不会触发"的唯一依据。
           和棋口径只在"规则判和"时生效 (重复局面 / 60 回合无吃子),
           而**截断局 (手数上限) 按设计不算和棋**。如果训练局绝大多数是截断,
           那么再大的和棋惩罚也几乎不会触发 —— 它在训练侧等于禁用。
        */
        a.gameLog = &logA;
        b.gameLog = &logB;
        auto t0 = std::chrono::steady_clock::now();
        RL::Random::setSeed(g_cfg.seed);
        a.trainSelfPlay(g_cfg.train, g_cfg.trainSims, g_cfg.trainMoves, false, 1.0f, 0.1f);
        const double secA = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        t0 = std::chrono::steady_clock::now();
        RL::Random::setSeed((unsigned)trainSeedB);
        b.trainSelfPlay(g_cfg.train, g_cfg.trainSims, g_cfg.trainMoves, false, 1.0f, 0.1f);
        const double secB = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();

        const TargetStat stA = targetStatOf(a);
        const TargetStat stB = targetStatOf(b);
        std::printf("\n--- 训练侧读数 (因果链: 信号 -> critic -> 叶子估值 -> 棋力) ---\n");
        std::printf("  臂 A: %d 局 %.1f s | 更新 %d 次 | critic MSE=%.6f\n",
                    g_cfg.train, secA, a.learnSteps, (double)a.getLastTrainLoss());
        std::printf("        价值目标: 条数 %llu 均值|t|=%.4f |t|>0.1 占 %.1f%% σ=%.4f\n",
                    (unsigned long long)stA.n, stA.meanAbs,
                    100.0 * stA.shareGt01, stA.stdTarget);
        std::printf("  臂 B: %d 局 %.1f s | 更新 %d 次 | critic MSE=%.6f\n",
                    g_cfg.train, secB, b.learnSteps, (double)b.getLastTrainLoss());
        std::printf("        价值目标: 条数 %llu 均值|t|=%.4f |t|>0.1 占 %.1f%% σ=%.4f\n",
                    (unsigned long long)stB.n, stB.meanAbs,
                    100.0 * stB.shareGt01, stB.stdTarget);

        /* [2026-11] 训练局结束方式: 决定"和棋惩罚会不会触发" */
        auto reportEnds = [](const char *who, const std::vector<RL::Diag::GameStat> &log) {
            int mate = 0, ruleDraw = 0, trunc = 0, other = 0;
            for (const auto &g : log) {
                if (g.endKind == RL::Diag::END_MATE) { mate++; }
                else if (g.endKind == RL::Diag::END_DRAW_REPEAT
                         || g.endKind == RL::Diag::END_DRAW_NO_CAPTURE60) { ruleDraw++; }
                else if (g.endKind == RL::Diag::END_TRUNCATED) { trunc++; }
                else { other++; }
            }
            std::printf("        训练局结束方式 (%s): 将杀/困毙 %d | **规则判和 %d** | 截断 %d | 其它 %d"
                        "  (只有'规则判和'那一格会触发和棋惩罚)\n",
                        who, mate, ruleDraw, trunc, other);
            return ruleDraw;
        };
        const int ruleDrawA = reportEnds("A", logA);
        const int ruleDrawB = reportEnds("B", logB);
        if (ruleDrawA == 0 && ruleDrawB == 0) {
            std::printf("        ⚠ **两个臂的训练局里都没有'规则判和'** ⇒ 和棋惩罚在训练侧几乎不会"
                        "触发 (截断局按设计不算和棋), 所以它对训练结果的影响必然很小\n");
        }
    } else {
        std::printf("\n(--train=0: 不训练, 这一场就是**阴性对照** —— 两臂应完全同分)\n");
    }

    /* ------------------------------------------------------------
     *  2. 配对对打: 同一批随机开局, 每个开局两局 (A 先红再黑)
     * ------------------------------------------------------------ */
    /*
       对打时两臂都**冻结学习** (replayBatchSize=0 且不调 trainSelfPlay),
       并且关掉根噪声/温度 —— 与 bench_agent_arena 的评测口径一致:
         * 温度 0 = argmax;
         * 根噪声关 = 同一权重 + 同一局面 ⇒ 逐位可复现。
       这样"两局的差别"才能归因到 A/B 本身。
    */
    for (auto *ag : {&a, &b}) {
        ag->replayBatchSize = 0;
        ag->rootNoise = false;
        ag->evalRootNoise = false;
    }

    int aWins = 0, bWins = 0, draws = 0, broken = 0;
    double aMaterialSum = 0.0;   /* A 视角的子力差累计 (连续判据, 比胜负更敏感) */
    /* [2026-11 U4/U7] 策略熵与吃子数 */
    double entASum = 0.0, entBSum = 0.0;
    int    entACnt = 0, entBCnt = 0;
    int    capA = 0, capB = 0;   /* 各自吃掉的子数 (个) */
    int games = 0;
    std::mt19937_64 openRng(g_cfg.seed);

    auto materialOf = [](const Chess &c, int color) {
        double sum = 0.0;
        for (int i = 0; i < 32; i++) {
            const Stone *s = c.stones[i];
            if (s == nullptr || !s->alive || s->color != color) { continue; }
            if (s->type == Stone::TYPE_JIANG) { continue; }
            sum += s->value;
        }
        return sum;
    };

    auto tEval = std::chrono::steady_clock::now();
    for (int p = 0; p < g_cfg.pairs; p++) {
        for (int swap = 0; swap < 2; swap++) {
            Chess c;
            c.reset();
            /* 随机开局: 用**这一对**共用的 rng 状态 ⇒ 两局从同一个局面出发 */
            std::mt19937_64 advOpen(g_cfg.seed + (unsigned long long)p);
            for (int k = 0; k < 6; k++) {
                std::vector<Step *> legal;
                c.sample(c.sideToMove, legal);
                if (legal.empty()) { Steps::instance().put(legal); break; }
                std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
                Step applied = *legal[pick(advOpen)];
                Steps::instance().put(legal);
                double dummy = 0.0;
                c.moveForward(&applied, dummy);
            }

            const int aColor = (swap == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
            int plies = 0;
            bool bad = false;
            while (true) {
                int res = c.getResult(c.sideToMove);
                if (res != Chess::RESULT_ONGOING) { break; }
                if (plies >= g_cfg.evalMoves) { break; }   /* 到上限: 按子力裁定 */
                const bool aTurn = (c.sideToMove == aColor);
                PPOMCTSAgent &ag = aTurn ? a : b;
                /*
                   selectMove 用的是 agent **自己的** chess 成员 (签名里没有棋盘), 所以每手
                   都把当前局面灌进去 —— 与 `valueOfPosition` 的同一纪律 (直接改 agent 的
                   棋盘会留下"AI 在下一个不存在的局面上下棋"这种极难查的状态)。
                   ⚠ 两名 agent 每手都灌同一个 `c`, 所以两手之间它们各自的 chess 可能停在
                     上一步的局面 —— 这不影响读数 (每手入口都会重新灌), 但**不要**在这里
                     指望"另一个 agent 的棋盘是当前的"。
                */
                ag.chess = c;
                /* [U4] 策略熵: 每手都记 (走子前那一刻的策略分布) */
                {
                    const double e = policyEntropyNorm(ag, c, c.sideToMove);
                    if (e >= 0.0) {
                        if (aTurn) { entASum += e; entACnt++; }
                        else       { entBSum += e; entBCnt++; }
                    }
                }
                const Step m = ag.selectMove(c.sideToMove, g_cfg.evalSims, 0.0f);
                if (!m.valid) { bad = true; break; }
                /* [U7] 吃子数: "多吃" 这一条断言的是**个数**变多, 不是奖励变大 */
                if (m.nextId != Stone::ID_NONE) {
                    if (aTurn) { capA++; } else { capB++; }
                }
                double dummy = 0.0;
                c.moveForward(&m, dummy);
                plies++;
            }

            games++;
            if (bad) {
                broken++;
                if (g_cfg.verbose) { std::printf("  [对 %d 局 %d] **非法走法**\n", p, swap); }
                continue;
            }

            /* 结果: 终局按胜负, 到上限按子力裁定 (与 MCTS-800 那套协议一致) */
            int res = c.getResult(c.sideToMove);
            double aScore = 0.0;   /* A 视角 +1/0/-1 */
            if (res == Chess::RESULT_ONGOING) {
                const double diff = materialOf(c, aColor)
                                    - materialOf(c, aColor == Stone::COLOR_RED
                                                        ? Stone::COLOR_BLACK
                                                        : Stone::COLOR_RED);
                aMaterialSum += diff;
                aScore = (diff > 1e-9) ? 1.0 : (diff < -1e-9 ? -1.0 : 0.0);
            } else {
                const int winner = winnerOfResult(res);
                const double diff = materialOf(c, aColor)
                                    - materialOf(c, aColor == Stone::COLOR_RED
                                                        ? Stone::COLOR_BLACK
                                                        : Stone::COLOR_RED);
                aMaterialSum += diff;
                aScore = (winner == Stone::COLOR_NONE) ? 0.0
                                                       : ((winner == aColor) ? 1.0 : -1.0);
            }
            if (aScore > 0.0)      { aWins++; }
            else if (aScore < 0.0) { bWins++; }
            else                   { draws++; }
            if (g_cfg.verbose) {
                std::printf("  [对 %d 局 %d] A 执%s %d 手 -> %s\n", p, swap,
                            (aColor == Stone::COLOR_RED) ? "红" : "黑", plies,
                            (aScore > 0.0) ? "A 胜" : (aScore < 0.0 ? "B 胜" : "和"));
            }
        }
    }
    const double evalSec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tEval).count();

    /* ------------------------------------------------------------
     *  3. 汇总
     * ------------------------------------------------------------ */
    const double decided = (double)(aWins + bWins);
    const double scoreAll = (double)(aWins * 2 + draws) / (2.0 * (double)std::max(1, games));
    const double scoreDecided = (decided > 0.0) ? (double)aWins / decided : 0.5;
    double lo = 0.0, hi = 0.0;
    wilson((double)aWins, decided, lo, hi);
    const double elo = (scoreDecided > 0.0 && scoreDecided < 1.0)
                           ? (-400.0 * std::log10(1.0 / scoreDecided - 1.0))
                           : 0.0;
    std::printf("\n=== 对打读数 (%d 局, %.1f s, %.2f s/局) ===\n", games, evalSec,
                evalSec / std::max(1, games));
    std::printf("  A(默认) %d 胜 / B(稠密) %d 胜 / 和 %d / 非法 %d\n",
                aWins, bWins, draws, broken);
    /*
       [2026-11] **按臂分列的 胜/和/负** —— 这是"防黑客"那条最要紧的读数。
       只看聚合得分率会漏掉一个致命形状: **和棋被换成了输局**。
       工程实测过它 (chinesechess/docs/agent_optimization_plan_2026_11.md §9.3 的 C3 候选带宽:
       "14 个和棋换成 14 个输局"); 而"和棋惩罚"在机制上正好有这个风险 ——
       它把和棋压低, agent 可能改用"赌博式"走法去搏胜, 结果输得更多。
       所以下面把两臂各自的 胜/和/负 分开印, 并直接给出"和棋变化 vs 负局变化"的对照。
    */
    std::printf("  A: %d 胜 / %d 和 / %d 负        B: %d 胜 / %d 和 / %d 负\n",
                aWins, draws, bWins, bWins, draws, aWins);
    /* [U4] 策略熵: "有没有塌缩"的直接读数 (见 policyEntropyNorm 的说明) */
    std::printf("  策略熵 (归一化 H/log|合法|, 1=均匀 0=塌缩): A=%.4f (n=%d) | B=%.4f (n=%d) | Δ=%+.4f\n",
                (entACnt > 0) ? entASum / entACnt : -1.0, entACnt,
                (entBCnt > 0) ? entBSum / entBCnt : -1.0, entBCnt,
                ((entBCnt > 0) ? entBSum / entBCnt : 0.0)
                    - ((entACnt > 0) ? entASum / entACnt : 0.0));
    /* [U7] 吃子个数: `greedyCaptureBonus` 的规格是"多吃", 它必须体现在个数上 */
    std::printf("  吃子数: A=%d (%+.2f/局) | B=%d (%+.2f/局)\n",
                capA, (double)capA / std::max(1, games),
                capB, (double)capB / std::max(1, games));
    std::printf("  得分率 (A 视角, 全部局)      = %.1f%%\n", 100.0 * scoreAll);
    std::printf("  得分率 (A 视角, 只算分胜负局) = %.1f%%   Wilson 95%% CI [%.1f%%, %.1f%%]\n",
                100.0 * scoreDecided, 100.0 * lo, 100.0 * hi);
    std::printf("  Elo 差 (A - B) = %+.0f\n", elo);
    std::printf("  子力差 (A 视角, 连续判据): 合计 %+.2f / 每局 %+.3f\n",
                aMaterialSum, aMaterialSum / std::max(1, games));
    if (lo <= 0.5 && hi >= 0.5) {
        std::printf("  >>> **inconclusive**: 区间跨过 50%%, 这一场分不出差别\n");
        std::printf("      (n=%d 的分胜负局约需 n>=100 才敢对 60%% vs 50%% 下结论)\n",
                    (int)decided);
    } else {
        std::printf("  >>> 区间**不**跨 50%%: %s 更强 (但仍是单一场次, 复跑一次再下结论)\n",
                    (scoreDecided > 0.5) ? "A(默认口径)" : "B(稠密口径)");
    }
    if (broken > 0) {
        std::printf("  ⚠ 出现 %d 局非法走法 —— 整场作废, 先修机制再看比分\n", broken);
    }
    return (broken > 0) ? 1 : 0;
}
