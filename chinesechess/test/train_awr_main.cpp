/*
 * train_awr_main.cpp - **AWR 阶段**（SFT 之后、RL 之前的一次性离线加权回归）
 * ============================================================================
 *
 * 为什么必须是**独立阶段**而不是 RL 环内的一个开关（2026-12-19 用户口径 +
 * docs/tjong_style_training_2026_12.md §11.4）：
 *
 *   * 现状（错的组织方式）：`PPOMCTSAgent::learnFromReplayDispatch()` 把 AWR 与 PPO
 *     放在**同一个更新槽位**上互斥分派（`awrBeta > 0` ⇒ AWR，否则 PPO），于是每局
 *     都在"用 AWR 更新"—— 实测（T26，20 局同协议）：
 *         AWR β=0.5  → 探针一致率 22.0% → 18.5%   (β=2.0 17.5% / critic 冻结 16.0%)
 *         在线 PPO    → 22.0% → **25.5%**（起点一致率 35.0% → **45.5%**）
 *     也就是说：**AWR 在环内把 SFT 先验练坏，而在线 PPO 那一支在改进它**。
 *     T24-B（40 局、自检通过）另量到：AWR 顺带训 critic ⇒ **−24.8pp**，
 *     critic 冻结 ⇒ **+0.8pp**。
 *
 *   * 正确的组织方式（本工具）：AWR 是 **SFT → RL 之间的一个离线阶段**：
 *       ① 用**当前（SFT）策略**采 `--games` 局，只入池不学习（`replayBatchSize = 0`）；
 *       ② 在池子上做 `--updates` 次 `awrLearnFromReplay`（w = exp(clamp((G−V)/β))），
 *          **V 冻结**（`awrTrainCritic = false`）—— 离线 AWR 的定义就是"V 是行为策略的值"；
 *       ③ 存盘。之后由 `train_ppo`（β 不设 = 在线 PPO）接着跑 RL。
 *     这样三件事互不干扰：SFT 给先验、AWR 用一份**固定数据 + 固定 V** 重新加权、
 *     RL 用在线 PPO 继续自对弈。
 *
 * 契约（不变量）：
 *   * 本工具**不设任何默认值**，不跑它则一切与改动前逐位相同；
 *   * 阶段内**不训 critic**（要更好的价值请用 `bench_ppo_distill` 或 RL 阶段的在线回归）；
 *   * 采集与在线训练**同一套标签口径**（都走 `commitEpisode`）⇒ 池里的 `G` 可比；
 *   * 池子小于一个批就**不会**有任何更新（实测 3 局 31 条 < 批 64 ⇒ 0 步）—— 报告会写清。
 *
 * 用法：
 *   train_awr --load=weights/base --save=weights/base_awr --games=20 --updates=200
 *             [--sims=400] [--moves=60] [--opening=6] [--seed=20261218]
 *             [--beta=0.5] [--clip=5.0] [--batch=64] [--epochs=2] [--lr=0.001]
 *             [--opponents=mixed] [--mcts-share=0] [--ab-max-depth=4] [--ab-min-depth=1]
 *             [--backbone=<RL::PPO::backboneKey 的短名>] [--critic-train=0|1] [--quiet]
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

struct Cfg
{
    std::string loadPrefix;
    std::string savePrefix;
    int    games = 20;          /* 采集局数 */
    int    updates = 200;       /* AWR 优化器更新次数 */
    int    sims = 400;          /* 采集时 PPO 侧每步模拟 */
    int    moves = 60;          /* 每局手数上限 */
    int    opening = 6;         /* 随机开局手数 */
    unsigned seed = 20261218u;
    float  beta = 0.5f;
    float  clip = 5.0f;
    int    batch = 64;
    int    epochs = 2;
    float  lr = 0.001f;
    bool   mixed = false;
    float  mctsShare = 0.0f;
    int    abMaxDepth = 4;
    int    abMinDepth = 1;
    std::string backbone = "mlp";
    int    criticTrain = 0;     /* 0 = 冻结 critic（离线 AWR 的定义；默认） */
    bool   verbose = true;
};

Cfg g;

void usage()
{
    std::printf(
        "train_awr —— AWR 阶段（SFT 之后、RL 之前；离线加权回归，critic 冻结）\n"
        "  --load=PREFIX --save=PREFIX   (权重前缀; 与界面/训练同一份格式)\n"
        "  --games=G        采集局数 (默认 20; 只入池不学习)\n"
        "  --updates=K      AWR 更新次数 (默认 200)\n"
        "  --sims=N --moves=M --opening=P --seed=S\n"
        "  --beta=f --clip=f --batch=N --epochs=N --lr=f\n"
        "  --opponents=mixed --mcts-share=f --ab-max-depth=D --ab-min-depth=D\n"
        "  --backbone=mlp|tb|conv|conv-dense|seq|... (RL::PPO::backboneKey 的短名)\n"
        "  --critic-train=0|1   --quiet\n");
}

bool parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const std::size_t eq = a.find('=');
        const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
        const std::string v = (eq == std::string::npos) ? std::string() : a.substr(eq + 1);
        if (k == "--help" || k == "-h") { usage(); return false; }
        else if (k == "--load")   { g.loadPrefix = v; }
        else if (k == "--save")   { g.savePrefix = v; }
        else if (k == "--games")  { g.games = std::atoi(v.c_str()); }
        else if (k == "--updates"){ g.updates = std::atoi(v.c_str()); }
        else if (k == "--sims")   { g.sims = std::atoi(v.c_str()); }
        else if (k == "--moves")  { g.moves = std::atoi(v.c_str()); }
        else if (k == "--opening"){ g.opening = std::atoi(v.c_str()); }
        else if (k == "--seed")   { g.seed = (unsigned)std::strtoul(v.c_str(), nullptr, 10); }
        else if (k == "--beta")   { g.beta = (float)std::atof(v.c_str()); }
        else if (k == "--clip")   { g.clip = (float)std::atof(v.c_str()); }
        else if (k == "--batch")  { g.batch = std::atoi(v.c_str()); }
        else if (k == "--epochs") { g.epochs = std::atoi(v.c_str()); }
        else if (k == "--lr")     { g.lr = (float)std::atof(v.c_str()); }
        else if (k == "--opponents") { g.mixed = (v == "mixed" || v == "1"); }
        else if (k == "--mcts-share")   { g.mctsShare = (float)std::atof(v.c_str()); }
        else if (k == "--ab-max-depth") { g.abMaxDepth = std::atoi(v.c_str()); }
        else if (k == "--ab-min-depth") { g.abMinDepth = std::atoi(v.c_str()); }
        else if (k == "--backbone")     { g.backbone = v; }
        else if (k == "--critic-train") { g.criticTrain = std::atoi(v.c_str()); }
        else if (k == "--quiet")        { g.verbose = false; }
        else { std::fprintf(stderr, "未知参数: %s\n", a.c_str()); return false; }
    }
    return true;
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (!parseArgs(argc, argv)) { return 2; }
    if (g.loadPrefix.empty() || g.savePrefix.empty()) {
        std::printf("[错误] --load 与 --save 都必须给\n");
        usage();
        return 2;
    }
    /*
       [2026-12-20 R17] 这里原来把 `--backbone=conv` 映成了 **ConvDense** —— 错的。
       全仓口径 (`RL::PPO::backboneKey()` / `parseBackbone()`) 是：
         `conv`       = ConvExperts（MoE 专家，`weights/ppomcts_conv_agent.dat`）；
         `conv-dense` = ConvDense  （无 MoE 深卷积，`ppomcts_conv_dense_agent.dat`）。
       这正是上一轮"把 conv 映成 ConvDense、于是把 '载入失败' 误判成 '权重不兼容'"
       那个坑。现在统一走 `parseBackbone()`：既修掉错映射，也不再各维护一份名字表。
    */
    RL::PPO::Backbone bb = RL::PPO::Backbone::MlpExperts;
    {
        RL::PPO::Backbone parsed = RL::PPO::Backbone::MlpExperts;
        if (!RL::PPO::parseBackbone(g.backbone.c_str(), parsed)) {
            std::printf("[错误] 未知骨干: %s (可用名见 RL::PPO::backboneKey: "
                        "mlp|tb|conv|conv-dense|seq|tok-moe|...)\n", g.backbone.c_str());
            return 2;
        }
        bb = parsed;
    }
    std::printf("骨干   : %s (%s)\n", g.backbone.c_str(), RL::PPO::backboneKey(bb));
    /* 随机流必须整体钉住（否则"同一命令两次不同"—— docs §10.7 的教训） */
    RL::Random::setSeed(g.seed);
    RL::Random::setLegacySeed(g.seed);

    Chess board;
    board.reset();
    PPOMCTSAgent ag(board, 64, 0.99f, 0.001f, 0.7f, 64, 0.1f, /*withGrad=*/true, bb);
    /* 训练口径的环境变量旋钮（和棋稠密化 / fan backward / 辅助头 / 残差价值目标）：
       AWR 的标签在 commitEpisode 里生成 ⇒ 它与在线训练必须同一套口径。 */
    applyTjongTrainingEnv(&ag);
    if (!ag.loadModel(g.loadPrefix)) {
        std::printf("[错误] 载入 %s 失败（与骨干 %s 不符?）\n", g.loadPrefix.c_str(),
                    RL::PPO::backboneName(bb));
        return 2;
    }
    std::printf("=== AWR 阶段 (离线加权回归) ===\n");
    std::printf("权重   : %s\n", g.loadPrefix.c_str());
    std::printf("阶段   : 采集 %d 局 (只入池) → %d 次 AWR 更新 (batch=%d x %d epoch, lr=%.4f, "
                "β=%.3f, clip=%.1f) | critic 训练=%s\n",
                g.games, g.updates, g.batch, g.epochs, (double)g.lr, (double)g.beta,
                (double)g.clip, (g.criticTrain != 0) ? "开" : "**关(冻结: 离线 AWR 的定义)**");
    std::printf("对手池 : %s | MCTS 份额 %.2f | AB 深度 %d..%d\n",
                g.mixed ? "混合" : "自对弈(对手=自己)", (double)g.mctsShare,
                g.abMinDepth, g.abMaxDepth);

    if (g.mixed) {
        ag.enableMixedOpponentTraining(g.mctsShare, g.sims, g.abMaxDepth, g.abMinDepth);
    }
    ag.openingPlies = g.opening;
    ag.openingSeed = (unsigned long long)g.seed;

    /* ---- ① 采集：只入池不学习 ---- */
    ag.replayBatchSize = 0;      /* 唯一的"不学习"开关 (见 ppomcts_agent.cpp:3584) */
    auto t0 = std::chrono::steady_clock::now();
    ag.trainSelfPlay(g.games, g.sims, g.moves, g.verbose, 1.0f, 0.1f);
    const double secCollect = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[采集] %.1f s | 入池 %lld 条 | 对局 %d\n", secCollect,
                (long long)ag.ppo.replaySize(), g.games);
    if (ag.ppo.replaySize() < (std::size_t)g.batch) {
        std::printf("[警告] 池子 %lld < 批 %d ⇒ AWR **一次都不会更新** "
                    "(多采几局, 或减小 --batch)\n",
                    (long long)ag.ppo.replaySize(), g.batch);
    }

    /* ---- ② AWR 更新（critic 冻结）---- */
    ag.ppo.awrTrainCritic = (g.criticTrain != 0);
    ag.ppo.auxCoefScale = 1.0f;   /* 本阶段不做辅助系数退火（退火是 RL 阶段的节奏） */
    long long done = 0;
    for (int i = 0; i < g.updates; i++) {
        if (ag.ppo.awrLearnFromReplay((std::size_t)g.batch, g.epochs, g.lr, g.beta, g.clip)) {
            done++;
        }
    }
    std::printf("[AWR] 更新 %lld / %d 次 | 样本 %lld | w 区间 [%.4f, %.4f] 均值 %.4f | "
                "|G−V| 均值 %.4f (G 均值 %.4f, V 均值 %.4f)\n",
                done, g.updates, ag.ppo.awrSamples,
                ag.ppo.awrLastWMin, ag.ppo.awrLastWMax, ag.ppo.awrLastWMean,
                ag.ppo.awrLastAdvAbsMean, ag.ppo.awrLastGMean, ag.ppo.awrLastVMean);

    /* ---- ③ 存盘 ---- */
    if (!ag.saveModel(g.savePrefix)) {
        std::printf("[错误] 保存 %s 失败\n", g.savePrefix.c_str());
        return 1;
    }
    std::printf("[保存] %s -> 成功（下一步用 train_ppo 跑 RL，β 不设 = 在线 PPO）\n",
                g.savePrefix.c_str());
    return 0;
}
