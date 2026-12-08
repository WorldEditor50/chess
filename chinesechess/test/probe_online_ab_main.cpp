/*
 * probe_online_ab_main.cpp - GUI 在线路径的 A/B 驱动 (不进 ctest)
 * ============================================================================
 *
 * 补的是 `chinesechess/docs/ppo_optimization_2026_09.md` §5 点名的**工具空缺**:
 *
 *   "在线/边下边学路径 (GUI 每一手都会走的那条) 的 actor 信号是退化的 ... 改它需要
 *    新的对照协议 (GUI 每手都会走这条路径, 而现在**没有任何 bench 驱动
 *    PPOMCTSAgent::exploreAndTrain 做配对 A/B**)"
 *
 * 所以本工具只做一件事: **把 GUI 那套每手训练跑出来, 并做同起点配对 A/B**。
 *
 * 口径 (与界面对齐):
 *   每一手 = `ag.exploreAndTrain(color, rollout)` (rollout 收集 + 在线更新)
 *           再 `ag.selectMove(color, sims, 0)` (真实决策)。
 *   于是"训练"发生在**真实的搜索之前**, 与 `preTrainThenDecide` 的顺序一致。
 *
 * 三臂 (同起点权重 / 同 seed / 同开局):
 *   A_off    : `advantagePolicy=false`, `onlineAccumMoves=1`   —— 改动前的口径
 *   B_adv    : `advantagePolicy=true `, `onlineAccumMoves=1`   —— 策略梯度按回报加权
 *   C_accumK : `advantagePolicy=false`, `onlineAccumMoves=K`   —— 每 K 手才更新一次
 *
 * 读数 (缺一条就不足以判读):
 *   1. **每手上报的损失** (critic MSE, 界面那条曲线) 的均值/末值;
 *   2. **策略锐度**: 固定探针局面集上, 网络先验在合法集上的归一化熵 H/log|A| 与 top-1
 *      份额 (退化 = 走向均匀 ⇒ 搜索拿不到先验);
 *   3. **价值头塌平**: 同一批局面上 V 的标准差 (接近 0 = V 变成常数);
 *   4. **对"自己的起点权重"的配对对局**: 得分率 + **终局材料差** (和棋多时它比得分率
 *      分辨力高, 与 `bench_agent_arena` 同一条口径)。
 *
 * ⚠ 本工具**不改**生产路径: A 臂就是默认口径。
 *
 * 用法:
 *   cmake --build <build> --target probe_online_ab
 *   <build>/probe_online_ab --games=4 --sims=32 --rollout=32 --plies=60 ^
 *       --eval-sims=200 --eval-games=8 --accum=8 --load=weights/ppomcts_mlp_agent.dat
 *
 * 不带 `--load` 时用**同一个随机初始化**造一份起点权重
 * (`weights/_temp_online_ab_start_*`), 三臂都从它出发。
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "chess.h"
#include "chessstate.h"
#include "ppomcts_agent.h"
#include "rl/util.hpp"

namespace {

struct Cfg {
    int games     = 4;      /* 每臂训练局数 */
    int sims      = 32;     /* 每手搜索预算 (训练期的决策) */
    int rollout   = 32;     /* 每手探索步数 (与界面的"探索+预训练"同一语义) */
    int maxPlies  = 60;     /* 每局手数上限 */
    int opening   = 4;      /* 随机开局步数 (由局号决定, 三臂同一批) */
    int evalGames = 8;      /* 每臂评估局数 (配对开局 x 两侧交换) */
    int evalSims  = 200;    /* 评估期的搜索预算 (与训练期分开: 评估要能分出胜负) */
    int accum     = 8;      /* C 臂的 onlineAccumMoves */
    int loopK     = 2;      /* 只对 --backbone=seq-loop: 循环深度 (界面那支是 2) */
    bool lossFreeBias = true;  /* 与界面 applyPpoBalance 同口径 (MoE 无辅助损失偏置均衡) */
    int probePos  = 12;     /* 策略锐度/塌平探针的局面数 */
    int hidden    = 64;
    int expert    = 64;
    unsigned seed = 777u;
    std::string loadPrefix;  /* 空 = 随机初始化一份起点权重 */
    std::string backbone  = "mlp";
    std::string posKey;      /* 只对 seq 骨干: 1d | 2d | rope (空 = 用类默认) */
    std::string csv;
    bool verbose = false;
};

Cfg g_cfg;

void parseArgs(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto val = [&](const char *key) -> const char* {
            const std::size_t n = std::strlen(key);
            if (std::strncmp(a, key, n) == 0 && a[n] == '=') { return a + n + 1; }
            return nullptr;
        };
        if (const char *v = val("--games"))      { g_cfg.games = std::atoi(v); }
        else if (const char *v = val("--sims"))  { g_cfg.sims = std::atoi(v); }
        else if (const char *v = val("--rollout")) { g_cfg.rollout = std::atoi(v); }
        else if (const char *v = val("--plies")) { g_cfg.maxPlies = std::atoi(v); }
        else if (const char *v = val("--opening")) { g_cfg.opening = std::atoi(v); }
        else if (const char *v = val("--eval-games")) { g_cfg.evalGames = std::atoi(v); }
        else if (const char *v = val("--eval-sims")) { g_cfg.evalSims = std::atoi(v); }
        else if (const char *v = val("--accum")) { g_cfg.accum = std::atoi(v); }
        else if (const char *v = val("--lossfree-bias")) { g_cfg.lossFreeBias = (std::atoi(v) != 0); }
        else if (const char *v = val("--loop-k")) { g_cfg.loopK = std::atoi(v); }
        else if (const char *v = val("--probe-pos")) { g_cfg.probePos = std::atoi(v); }
        else if (const char *v = val("--hidden")) { g_cfg.hidden = std::atoi(v); }
        else if (const char *v = val("--expert")) { g_cfg.expert = std::atoi(v); }
        else if (const char *v = val("--seed"))  { g_cfg.seed = (unsigned)std::atoi(v); }
        else if (const char *v = val("--load"))  { g_cfg.loadPrefix = v; }
        else if (const char *v = val("--backbone")) { g_cfg.backbone = v; }
        else if (const char *v = val("--pos"))   { g_cfg.posKey = v; }
        else if (const char *v = val("--csv"))   { g_cfg.csv = v; }
        else if (std::strcmp(a, "--verbose") == 0) { g_cfg.verbose = true; }
        else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            std::printf(
                "用法: probe_online_ab [--games=4] [--sims=32] [--rollout=32] [--plies=60]\n"
                "                      [--opening=4] [--eval-games=8] [--eval-sims=200]\n"
                "                      [--accum=8] [--probe-pos=12] [--hidden=64] [--expert=64]\n"
                "                      [--seed=N] [--load=PREFIX] [--backbone=mlp|tb|seq]\n"
                "                      [--pos=1d|2d|rope] [--lossfree-bias=0|1] [--csv=PATH]\n"
                "口径: 每手 exploreAndTrain(rollout) + selectMove(sims);\n"
                "      三臂 A=默认 / B=回报加权 / C=每 accum 手更新一次; 同起点/同 seed/同开局;\n"
                "      评估 = 对'自己的起点'做配对对局 (得分率 + 终局材料差)。\n");
            std::exit(0);
        }
        else { std::fprintf(stderr, "未知参数: %s (--help 看用法)\n", a); std::exit(2); }
    }
    if (g_cfg.games < 1) { g_cfg.games = 1; }
    if (g_cfg.sims < 1) { g_cfg.sims = 1; }
    if (g_cfg.rollout < 1) { g_cfg.rollout = 1; }
    if (g_cfg.maxPlies < 2) { g_cfg.maxPlies = 2; }
    if (g_cfg.opening < 0) { g_cfg.opening = 0; }
    if (g_cfg.evalGames < 1) { g_cfg.evalGames = 1; }
    if (g_cfg.evalSims < 1) { g_cfg.evalSims = 1; }
    if (g_cfg.accum < 1) { g_cfg.accum = 1; }
    if (g_cfg.probePos < 1) { g_cfg.probePos = 1; }
}

/* 随机开局: 由局号决定 (与 bench_draw_stat / bench_value_rank 同一纪律) */
void openingFor(int gameIndex, Chess &c)
{
    c.reset();
    std::mt19937 rng((unsigned)(g_cfg.seed + (unsigned)gameIndex * 7919u));
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < g_cfg.opening; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) { Steps::instance().put(legal); return; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        const int saved = c.sideToMove;
        c.sideToMove = turn;
        c.moveForward(&chosen, dummy);
        c.sideToMove = saved;
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

RL::PPO::Backbone parseBackbone()
{
    /* 各界面 PPO 变体对应的骨干 (与 chessboard_agentprofile.cpp 的 kPpoVariants 同源) */
    if (g_cfg.backbone == "mlp")            { return RL::PPO::Backbone::MlpExperts; }
    if (g_cfg.backbone == "tb")             { return RL::PPO::Backbone::TbExperts; }
    if (g_cfg.backbone == "seq")            { return RL::PPO::Backbone::SeqExperts; }
    if (g_cfg.backbone == "seq-plain")      { return RL::PPO::Backbone::SeqPlain; }
    if (g_cfg.backbone == "seq-mlp")        { return RL::PPO::Backbone::SeqThenMlpExperts; }
    if (g_cfg.backbone == "tok-moe")        { return RL::PPO::Backbone::SeqTokenMoe; }
    if (g_cfg.backbone == "tok-moe-shared") { return RL::PPO::Backbone::SeqTokenMoeShared; }
    if (g_cfg.backbone == "seq-loop")       { return RL::PPO::Backbone::SeqLoop; }
    std::fprintf(stderr,
                 "未知骨干: %s (mlp|tb|seq|seq-plain|seq-mlp|tok-moe|tok-moe-shared|seq-loop)\n",
                 g_cfg.backbone.c_str());
    std::exit(2);
}

/*
 * 构造"这一个界面变体"的 agent。
 * 与 `makePpomctsVariant` 的那张表同源: tok-moe-shared 必须带 hierPolicy/thinkingHead
 * (否则权重布局对不上, loadModel 会拒); seq-loop 必须带 loopK。其余变量保持类默认。
 * ⚠ 定义放在 applyPosMode / applyGuiBalance **之后** (它们要先声明才能在这里调用)。
 */
std::unique_ptr<PPOMCTSAgent> makeAgent(Chess &c, RL::PPO::Backbone bb, bool withGrad);

/* 位置编码必须在**载入权重之前**设: 它是权重文件自描述的一部分 */
void applyPosMode(PPOMCTSAgent &ag)
{
    if (g_cfg.posKey.empty()) { return; }
    if (!ag.setExpertPosMode(g_cfg.posKey)) {
        std::fprintf(stderr, "位置编码设置失败: --pos=%s (只对 seq 骨干有效, 键 1d|2d|rope)\n",
                     g_cfg.posKey.c_str());
        std::exit(2);
    }
}

/*
   与界面 `applyPpoBalance` 同一口径的 MoE 均衡接线 (偏置均衡默认开、rate=0.01) ——
   界面就是带着它训练的, 本工具不带的话读数不是同一条路径 (偏置只进 top-k 比较,
   但不进权重文件, 所以漏掉它"看不出来")。
*/
void applyGuiBalance(PPOMCTSAgent &ag)
{
    ag.setLossFreeBias(g_cfg.lossFreeBias, 0.01f);
}

/* (定义) 见上面的前置声明: 一个界面变体 = 骨干 + 位置编码 + 均衡接线 */
std::unique_ptr<PPOMCTSAgent> makeAgent(Chess &c, RL::PPO::Backbone bb, bool withGrad)
{
    const bool shared = (bb == RL::PPO::Backbone::SeqTokenMoeShared);
    const int loopK = (bb == RL::PPO::Backbone::SeqLoop) ? g_cfg.loopK : 0;
    std::unique_ptr<PPOMCTSAgent> ag(new PPOMCTSAgent(
        c, g_cfg.hidden, 0.99f, 0.001f, 1.414f, g_cfg.expert, 0.1f, withGrad, bb,
        /*convBlocks=*/0, /*convCoordPlanes=*/true,
        /*seqTokDim=*/0, /*seqAdaptive=*/true,
        /*tokenMoeE=*/4, /*tokenMoeK=*/1, /*tokenMoeLastOnly=*/true, /*tokenMoeAuxCoef=*/0.0f,
        /*hierPolicy=*/shared, /*thinkingHead=*/shared,
        /*boundedCriticHead=*/false, loopK));
    applyPosMode(*ag);
    applyGuiBalance(*ag);
    return ag;
}

double materialOf(const Chess &c, int color)
{
    double sum = 0.0;
    for (int i = 0; i < 32; i++) {
        Stone *s = c.stones[i];
        if (s == nullptr || !s->alive) { continue; }
        if (s->type == Stone::TYPE_JIANG) { continue; }
        if (s->color == color) { sum += (double)s->value; }
    }
    return sum;
}

struct Sharpen {
    double entropy = 0.0;     /* 归一化熵 H/log|A| (1 = 均匀, 0 = one-hot) */
    double top1 = 0.0;        /* 平均 top-1 份额 */
    double vMean = 0.0;
    double vStd = 0.0;        /* 价值头塌平监控 (接近 0 = V 变成常数) */
    int n = 0;
};

/*
 * 固定探针局面集上的"策略锐度 + 价值塌平"读数。
 * 口径: 先验来自 `ppo.actionMasked` (合法集上归一, Z≡1) —— 与搜索消费的同一个量。
 */
Sharpen probeQuality(PPOMCTSAgent &ag, Chess &c)
{
    Sharpen r;
    double eSum = 0.0, tSum = 0.0;
    double vSum = 0.0, vSumSq = 0.0;
    int n = 0, vn = 0;
    for (int i = 0; i < g_cfg.probePos; i++) {
        openingFor(i + 1000, c);   /* 与训练局分开的一批局面 */
        const int turn = (g_cfg.opening % 2 == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
        if (c.getResult(turn) != Chess::RESULT_ONGOING) { continue; }
        std::vector<Step *> legal;
        std::vector<int> legalIdx;
        RL::Tensor mask(PPOMCTSAgent::ACTION_DIM, 1);
        const int saved = c.sideToMove;
        c.sideToMove = turn;
        ag.getLegalActions(turn, legal, legalIdx, mask);
        Steps::instance().put(legal);
        c.sideToMove = saved;
        if (legalIdx.size() < 2) { continue; }
        RL::Tensor state(PPOMCTSAgent::STATE_DIM, 1);
        ag.encodeStateFor(turn, state);
        std::vector<float> probs;
        if (!ag.ppo.actionMasked(state, legalIdx, probs) || probs.size() != legalIdx.size()) {
            continue;
        }
        double h = 0.0, top1 = 0.0;
        for (std::size_t k = 0; k < probs.size(); k++) {
            if (probs[k] > 0.0f) { h -= (double)probs[k] * std::log((double)probs[k]); }
            if (probs[k] > top1) { top1 = probs[k]; }
        }
        const double hmax = std::log((double)legalIdx.size());
        eSum += (hmax > 1e-9) ? (h / hmax) : 0.0;
        tSum += top1;
        n++;
        double v = 0.0;
        if (ag.valueOfPosition(c, turn, v)) { vSum += v; vSumSq += v * v; vn++; }
    }
    r.n = n;
    if (n > 0) { r.entropy = eSum / n; r.top1 = tSum / n; }
    if (vn > 0) {
        r.vMean = vSum / vn;
        const double var = vSumSq / vn - r.vMean * r.vMean;
        r.vStd = std::sqrt(var > 0.0 ? var : 0.0);
    }
    return r;
}

struct ArmCfg {
    std::string name;
    bool advantage;
    int accum;
};

/* 一臂的训练结果 */
struct ArmResult {
    ArmCfg cfg;
    std::string weights;
    long long updates = 0;
    double lossSum = 0.0;
    int lossN = 0;
    double lossLast = 0.0;
    Sharpen before, after;
    std::vector<double> perGameLoss;
};

/*
 * 训练一臂: 每手 exploreAndTrain(rollout) + selectMove(sims)。
 * `advantage` 与 `accum` 是三臂之间仅有的差别。
 */
ArmResult trainArm(const ArmCfg &ac, const std::string &startPrefix, Chess &c,
                   RL::PPO::Backbone bb)
{
    ArmResult res;
    res.cfg = ac;
    res.weights = "weights/_temp_online_ab_" + ac.name;

    std::unique_ptr<PPOMCTSAgent> ag = makeAgent(c, bb, /*withGrad=*/true);
    ag->learnFromSearch = false;            /* 只走 rollout 那条在线路径 */
    ag->ppo.advantagePolicy = ac.advantage;
    ag->ppo.onlineAccumMoves = ac.accum;
    ag->ppo.resetOnlineAccumCounters();
    if (!ag->loadModel(startPrefix)) {
        std::printf("[错误] %s 臂载入起点权重失败: %s\n", ac.name.c_str(), startPrefix.c_str());
        std::exit(1);
    }
    res.before = probeQuality(*ag, c);
    RL::Random::setSeed(g_cfg.seed);        /* 三臂的探索采样流同源 */

    for (int g = 0; g < g_cfg.games; g++) {
        openingFor(g, c);
        int turn = (g_cfg.opening % 2 == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
        int plies = 0;
        double gameLoss = 0.0;
        int gameN = 0;
        while (plies < g_cfg.maxPlies) {
            if (c.getResult(turn) != Chess::RESULT_ONGOING) { break; }
            const int stepsBefore = ag->getLearnSteps();
            ag->exploreAndTrain(turn, g_cfg.rollout);
            if (ag->getLearnSteps() > stepsBefore) {
                const float loss = ag->getLastTrainLoss();
                if (std::isfinite(loss)) {
                    res.lossSum += (double)loss;
                    res.lossN++;
                    res.lossLast = (double)loss;
                    gameLoss += (double)loss;
                    gameN++;
                }
            }
            const Step s = ag->selectMove(turn, g_cfg.sims, 0.0f);
            if (!s.valid) { break; }
            double dummy = 0.0;
            c.moveForward(&s, dummy);
            turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            plies++;
        }
        res.updates = ag->getLearnSteps();
        res.perGameLoss.push_back(gameN > 0 ? gameLoss / gameN : 0.0);
        if (g_cfg.verbose) {
            std::printf("    %s 局 %d: %d ply | 平均损失 %.6f | 累计更新 %lld\n",
                        ac.name.c_str(), g + 1, plies, res.perGameLoss.back(), res.updates);
        }
    }
    res.after = probeQuality(*ag, c);
    if (!ag->saveModel(res.weights)) {
        std::printf("[错误] %s 臂保存权重失败: %s\n", ac.name.c_str(), res.weights.c_str());
        std::exit(1);
    }
    return res;
}

/*
 * 配对对局: "起点权重" vs "某一臂训练后的权重", 两侧交换 + 配对开局。
 * 返回该臂的得分与**终局材料差** (和棋多时材料差比得分率分辨力高)。
 */
struct Score {
    int win = 0, draw = 0, loss = 0;
    int games = 0;
    double matSum = 0.0;
    double matSumSq = 0.0;
    double rate() const
    {
        return (games > 0) ? ((double)win + 0.5 * (double)draw) / (double)games : 0.0;
    }
    double matMean() const { return (games > 0) ? matSum / games : 0.0; }
    double matCI() const
    {
        if (games < 2) { return 0.0; }
        const double m = matMean();
        const double var = matSumSq / games - m * m;
        return 1.96 * std::sqrt((var > 0.0 ? var : 0.0) / games);
    }
};

Score evaluateVsStart(const std::string &armWeights, const std::string &startPrefix,
                      Chess &c, RL::PPO::Backbone bb)
{
    /* 两个不学习的实例: selectMove 不会更新 (learnFromSearch=false), 也不调 exploreAndTrain */
    std::unique_ptr<PPOMCTSAgent> arm = makeAgent(c, bb, /*withGrad=*/false);
    std::unique_ptr<PPOMCTSAgent> start = makeAgent(c, bb, /*withGrad=*/false);
    arm->learnFromSearch = false;
    start->learnFromSearch = false;
    if (!arm->loadModel(armWeights)) {
        std::printf("[错误] 评估: 载入 %s 失败\n", armWeights.c_str());
        std::exit(1);
    }
    if (!start->loadModel(startPrefix)) {
        std::printf("[错误] 评估: 载入起点权重 %s 失败\n", startPrefix.c_str());
        std::exit(1);
    }
    RL::Random::setSeed(g_cfg.seed + 991u);   /* 评估局与训练局分开的随机流 */

    Score sc;
    for (int g = 0; g < g_cfg.evalGames; g++) {
        for (int side = 0; side < 2; side++) {
            const int armColor = (side == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
            openingFor(g, c);
            int turn = (g_cfg.opening % 2 == 0) ? Stone::COLOR_RED : Stone::COLOR_BLACK;
            int plies = 0;
            int end = Chess::RESULT_ONGOING;
            while (plies < g_cfg.maxPlies) {
                end = c.getResult(turn);
                if (end != Chess::RESULT_ONGOING) { break; }
                PPOMCTSAgent &mover = (turn == armColor) ? *arm : *start;
                const Step s = mover.selectMove(turn, g_cfg.evalSims, 0.0f);
                if (!s.valid) { end = Chess::RESULT_DRAW; break; }
                double dummy = 0.0;
                c.moveForward(&s, dummy);
                turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
                plies++;
            }
            if (end == Chess::RESULT_ONGOING) { end = Chess::RESULT_DRAW; }  /* 台架截断按和棋计 */
            sc.games++;
            if (end == Chess::RESULT_DRAW) {
                sc.draw++;
            } else {
                /* 只看是不是该臂执的那个颜色赢 (RESULT_RED_WIN / RESULT_BLACK_WIN) */
                const int winnerColor = (end == Chess::RESULT_RED_WIN) ? Stone::COLOR_RED
                                                                       : Stone::COLOR_BLACK;
                if (winnerColor == armColor) { sc.win++; } else { sc.loss++; }
            }
            /* 终局材料差 (arm 侧 - 起点侧), 只用非将子力, 与奖励口径同一刻度 */
            const double armMat = materialOf(c, armColor);
            const double startMat = materialOf(c,
                                               (armColor == Stone::COLOR_RED)
                                                   ? Stone::COLOR_BLACK : Stone::COLOR_RED);
            const double diff = armMat - startMat;
            sc.matSum += diff;
            sc.matSumSq += diff * diff;
        }
    }
    return sc;
}

/* Wilson 区间 (n 局, 得分率按 0.5 记和棋) */
void wilson(double p, int n, double &lo, double &hi)
{
    if (n <= 0) { lo = hi = 0.0; return; }
    const double z = 1.96;
    const double denom = 1.0 + z * z / n;
    const double center = (p + z * z / (2.0 * n)) / denom;
    const double half = (z / denom) * std::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n));
    lo = center - half;
    hi = center + half;
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    parseArgs(argc, argv);
    const RL::PPO::Backbone bb = parseBackbone();

    Chess c;
    c.reset();

    /* ---- 起点权重: 给定了就用; 没给就用**同一个随机初始化**造一份落盘 (三臂共用) ---- */
    std::string startPrefix = g_cfg.loadPrefix;
    if (startPrefix.empty()) {
        startPrefix = "weights/_temp_online_ab_start";
        RL::Random::setSeed(g_cfg.seed);
        std::unique_ptr<PPOMCTSAgent> seedAg = makeAgent(c, bb, /*withGrad=*/true);
        if (!seedAg->saveModel(startPrefix)) {
            std::printf("[错误] 起点权重写盘失败: %s\n", startPrefix.c_str());
            return 1;
        }
        std::printf("起点权重 : %s (由 seed=%u 的随机初始化生成)\n", startPrefix.c_str(),
                    g_cfg.seed);
    } else {
        std::printf("起点权重 : %s (三臂共用)\n", startPrefix.c_str());
    }

    std::printf("=== 在线路径 A/B (GUI 每手 exploreAndTrain -> learnSelfPlay) ===\n");
    std::printf("口径     : rollout=%d + 搜索 %d | 每局 ≤%d ply | 随机开局 %d | 训练 %d 局/臂\n"
                "           评估 %d 局/臂 (配对开局 x 两侧, 每步 %d 模拟) | 骨干=%s%s"
                " | MoE 偏置均衡=%s (与界面同口径)\n",
                g_cfg.rollout, g_cfg.sims, g_cfg.maxPlies, g_cfg.opening, g_cfg.games,
                2 * g_cfg.evalGames, g_cfg.evalSims, RL::PPO::backboneName(bb),
                (g_cfg.posKey.empty() ? "" : (" 位置编码=" + g_cfg.posKey).c_str()),
                g_cfg.lossFreeBias ? "开" : "关");

    const ArmCfg arms[3] = {
        {"A_off",    false, 1},
        {"B_adv",    true,  1},
        {"C_accum" + std::to_string(g_cfg.accum), false, g_cfg.accum},
    };
    ArmResult res[3];
    for (int i = 0; i < 3; i++) { res[i] = trainArm(arms[i], startPrefix, c, bb); }

    for (int i = 0; i < 3; i++) {
        const ArmResult &r = res[i];
        std::printf("--- 臂 %s ---\n", r.cfg.name.c_str());
        std::printf("  在线更新次数 %lld | 上报损失 均值 %.6f (末值 %.6f, n=%d)\n",
                    r.updates, (r.lossN > 0 ? r.lossSum / r.lossN : 0.0), r.lossLast, r.lossN);
        std::printf("  先验锐度: 归一化熵 %.4f -> %.4f | top1 %.4f -> %.4f\n",
                    r.before.entropy, r.after.entropy, r.before.top1, r.after.top1);
        std::printf("  价值头  : V 均值 %.4f -> %.4f | V 标准差 %.4f -> %.4f\n",
                    r.before.vMean, r.after.vMean, r.before.vStd, r.after.vStd);
        std::printf("  权重     : %s\n", r.weights.c_str());
    }

    std::printf("\n=== 对'自己的起点权重'的配对对局 (胜/和/负 + 终局材料差) ===\n");
    Score sc[3];
    for (int i = 0; i < 3; i++) {
        sc[i] = evaluateVsStart(res[i].weights, startPrefix, c, bb);
        double lo = 0.0, hi = 0.0;
        wilson(sc[i].rate(), sc[i].games, lo, hi);
        std::printf("  %-8s %2d/%2d/%2d  得分率 %.1f%% 区间 [%.1f%%, %.1f%%] | "
                    "材料差 %+.2f ± %.2f\n",
                    res[i].cfg.name.c_str(), sc[i].win, sc[i].draw, sc[i].loss,
                    sc[i].rate() * 100.0, lo * 100.0, hi * 100.0,
                    sc[i].matMean(), sc[i].matCI());
    }
    std::printf("\n判读 (先说清分辨率: 每臂 %d 局, Wilson 区间宽约 ±15pp —— 只够判大效应):\n",
                2 * g_cfg.evalGames);
    std::printf("  * 得分率/材料差 > 起点 ⇒ 这一轮在线训练把棋**下强**了;\n");
    std::printf("  * 得分率/材料差 < 起点 ⇒ 训练把棋**下弱**了 —— '越训越差'的直接读数;\n");
    std::printf("  * 三臂之差才是本工具要回答的那件事 (单臂读数里含起点本身的状态)。\n");

    if (!g_cfg.csv.empty()) {
        FILE *f = std::fopen(g_cfg.csv.c_str(), "wb");
        if (f) {
            std::fprintf(f, "arm,updates,loss_mean,loss_last,ent_before,ent_after,"
                            "vstd_before,vstd_after,score,win,draw,loss,games,mat_mean,mat_ci\n");
            for (int i = 0; i < 3; i++) {
                const ArmResult &r = res[i];
                std::fprintf(f, "%s,%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%d,%d,%d,%d,%.4f,%.4f\n",
                             r.cfg.name.c_str(), r.updates,
                             (r.lossN > 0 ? r.lossSum / r.lossN : 0.0), r.lossLast,
                             r.before.entropy, r.after.entropy, r.before.vStd, r.after.vStd,
                             sc[i].rate(), sc[i].win, sc[i].draw, sc[i].loss, sc[i].games,
                             sc[i].matMean(), sc[i].matCI());
            }
            std::fclose(f);
        }
    }
    return 0;
}
