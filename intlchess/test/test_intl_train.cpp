/*
 * test_intl_train.cpp - 训练链路冒烟测试 (走共用层 rlcommon 的通用训练器)
 *
 * 判据 (与 intlchess/docs/agent_design.md §6 对齐):
 *   * 三种骨干 x 两种训练目标 都能跑完"自对弈 -> 训练 -> 落盘 -> 载入"且损失有限;
 *   * 载入后的网络与保存前逐位一致 (前向输出差 < 1e-5);
 *   * RL 玩家能真的下完一局 (合法性由对局循环保证);
 *   * PPO 的 clipFraction 在 [0,1] 内且 logits 不塌 (熵 > 0)。
 *
 * 这里**不再**出现 intlchess 自己的训练器 (`nn_train.*` 已删): 训练循环在
 * `rlcommon/src/alg/selfplay.cpp`, 本测试只提供一个 `ChessEnv` 工厂。
 * 为了快, 用极小配置 (2 局 x 8 sims x 1 epoch)。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

#include "alg/selfplay.h"      /* 共用层: 训练器 */
#include "intl_chess_env.h"    /* 本模块的 adapter */
#include "intl_board.h"
#include "intl_player_agents.h"
#include "intl_rl_player.h"
#include "nn/nn_net.h"

using namespace intl;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

static rlcommon::TrainConfig makeCfg(rlcommon::nn::Backbone bb, rlcommon::Trainer tr)
{
    rlcommon::TrainConfig cfg;
    cfg.net.backbone = bb;
    cfg.net.actionDim = nn::kActionDim;
    cfg.net.stateDim = nn::kStateDim;
    cfg.net.auxDim = nn::kAuxDim;
    cfg.trainer = tr;
    cfg.games = 2;
    cfg.sims = 8;
    cfg.epochs = 1;
    cfg.maxPlies = 24;
    cfg.temperatureMoves = 4;
    cfg.batchSize = 16;
    cfg.evalGames = 0;
    cfg.verbose = false;
    cfg.seed = 2026;
    if (bb == rlcommon::nn::Backbone::MLP) {
        cfg.net.hidden = 32;
    } else {
        cfg.net.dim = 16;
        cfg.net.layers = 1;
        cfg.net.heads = 4;
        cfg.net.ffnHidden = 24;
        cfg.net.experts = 4;
        cfg.net.topK = 2;
    }
    return cfg;
}

static const char *bbName(rlcommon::nn::Backbone b)
{
    return b == rlcommon::nn::Backbone::MLP ? "mlp"
         : (b == rlcommon::nn::Backbone::Transformer ? "transformer" : "moe");
}

/* 每局一个新环境 (共用层的约定: 环境由工厂给) */
static rlcommon::EnvFactory chessEnvFactory()
{
    return []() { return std::unique_ptr<rlcommon::IGameEnv>(new ChessEnv()); };
}

static void testTrainEach(rlcommon::nn::Backbone bb, rlcommon::Trainer tr,
                          const std::string &path)
{
    std::printf("[train] %s x %s (共用层训练器)\n", bbName(bb),
                rlcommon::trainerName(tr).c_str());
    const rlcommon::TrainConfig cfg = makeCfg(bb, tr);
    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    std::unique_ptr<rlcommon::TrainerBase> trainer =
        rlcommon::makeTrainer(cfg, *net, chessEnvFactory());
    CHECK(trainer != nullptr);
    const rlcommon::TrainStats st = trainer->run();
    CHECK(st.gamesPlayed == cfg.games);
    CHECK(st.samplesCollected > 0);
    CHECK(std::isfinite(st.policyLoss));
    CHECK(std::isfinite(st.valueLoss));
    CHECK(std::isfinite(st.entropy));
    /* PPO 的 policyLoss 是"裁剪后的代理目标"(-J), 符号不保证; AZ 的 CE 必须非负 */
    if (tr == rlcommon::Trainer::AlphaZero) {
        CHECK(st.policyLoss >= 0.0);
    }
    CHECK(st.valueLoss >= 0.0);
    if (tr == rlcommon::Trainer::PPO) {
        CHECK(st.clipFraction >= 0.0 && st.clipFraction <= 1.0);
        CHECK(st.entropy > 0.0);
    }

    /* 保存 + 载入往返: 权重逐位一致, 前向输出差 < 1e-5 */
    CHECK(net->save(path));
    rlcommon::nn::Rng rng2(999);
    std::unique_ptr<rlcommon::nn::INet> net2 = rlcommon::nn::makeNet(cfg.net, rng2);
    CHECK(net2 != nullptr);
    CHECK(net2->load(path));
    Board b;
    b.setFen(Board::startFen());
    const rlcommon::nn::NetOut o1 = nn::forwardPosition(*net, b, {});
    const rlcommon::nn::NetOut o2 = nn::forwardPosition(*net2, b, {});
    double diff = 0.0;
    for (size_t i = 0; i < o1.policy.count(); i++) {
        diff = std::max(diff, (double)std::fabs(o1.policy[i] - o2.policy[i]));
    }
    if (diff >= 1e-5) {
        std::printf("  [dbg] %s x %s roundtrip diff=%.3e\n", bbName(bb),
                    rlcommon::trainerName(tr).c_str(), diff);
    }
    CHECK(diff < 1e-5);
    double pDiff = 0.0;
    for (size_t i = 0; i < net->paramCount(); i++) {
        pDiff = std::max(pDiff,
                         (double)std::fabs(net->parameters()[i] - net2->parameters()[i]));
    }
    CHECK(pDiff < 1e-9);
    std::remove(path.c_str());
}

static void testRlPlayerPlays()
{
    std::printf("[play] RL 玩家 (纯策略/MCTS) 能下完一局\n");
    rlcommon::TrainConfig cfg =
        makeCfg(rlcommon::nn::Backbone::MLP, rlcommon::Trainer::AlphaZero);
    cfg.games = 1;
    cfg.sims = 4;
    cfg.maxPlies = 16;
    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    std::unique_ptr<rlcommon::TrainerBase> trainer =
        rlcommon::makeTrainer(cfg, *net, chessEnvFactory());
    trainer->run();
    std::shared_ptr<rlcommon::nn::INet> shared(net.release());
    for (RlInferMode mode : { RlInferMode::PurePolicy, RlInferMode::MctsAZ }) {
        RlPlayer p(shared, mode, 8, 1.5f, "test", std::cout);
        Board b;
        b.reset();
        std::vector<uint64_t> history;
        history.push_back(b.hash());
        int plies = 0;
        for (; plies < 20; plies++) {
            if (b.result() != Board::ONGOING) {
                break;
            }
            std::vector<Move> legal;
            b.generateLegal(legal);
            if (legal.empty()) {
                break;
            }
            const Move m = p.chooseMove(b, legal, history);
            CHECK(m.valid());
            Move c = m;
            CHECK(b.isLegal(c));
            b.makeMove(c);
            history.push_back(b.hash());
        }
        CHECK(plies > 0);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   /* 崩溃时也要看到进度 */
    std::printf("==== intlchess 训练链路测试 (共用层训练器) ====\n");
    for (rlcommon::nn::Backbone bb : { rlcommon::nn::Backbone::MLP,
                                       rlcommon::nn::Backbone::Transformer,
                                       rlcommon::nn::Backbone::MoE }) {
        for (rlcommon::Trainer tr :
             { rlcommon::Trainer::AlphaZero, rlcommon::Trainer::PPO }) {
            testTrainEach(bb, tr, std::string("./test_model_") + bbName(bb) + "_" +
                                      rlcommon::trainerName(tr) + ".dat");
        }
    }
    testRlPlayerPlays();
    std::printf("\n==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
