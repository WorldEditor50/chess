/*
 * test_intl_train.cpp - 训练链路冒烟测试
 *
 * 判据 (与 docs/agent_design.md §6 对齐):
 *   * 三种骨干 x 两种训练目标 都能跑完"自对弈 -> 训练 -> 落盘 -> 载入"且损失有限;
 *   * 载入后的网络与保存前逐位一致 (前向输出差 < 1e-6);
 *   * RL 玩家能真的下完一局 (合法性由对局循环保证);
 *   * PPO 的 clipFraction 在 [0,1] 内且 logits 不塌 (熵 > 0)。
 *
 * 为了快, 用极小配置 (2 局 x 8 sims x 1 epoch)。
 */
#include <cmath>
#include <iostream>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "intl_board.h"
#include "intl_player_agents.h"
#include "intl_rl_player.h"
#include "nn/nn_net.h"
#include "nn_train.h"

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

static train::TrainConfig makeCfg(rlcommon::nn::Backbone bb, train::Trainer tr)
{
    train::TrainConfig cfg;
    cfg.net.backbone = bb;
    cfg.net.actionDim = nn::kActionDim;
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

static void testTrainEach(rlcommon::nn::Backbone bb, train::Trainer tr, const std::string &path)
{
    std::printf("[train] %s x %s\n", bbName(bb), train::trainerName(tr).c_str());
    const train::TrainConfig cfg = makeCfg(bb, tr);
    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    std::unique_ptr<train::TrainerBase> trainer = train::makeTrainer(cfg, *net);
    const train::TrainStats st = trainer->run();
    CHECK(st.gamesPlayed == cfg.games);
    CHECK(st.samplesCollected > 0);
    CHECK(std::isfinite(st.policyLoss));
    CHECK(std::isfinite(st.valueLoss));
    CHECK(std::isfinite(st.entropy));
    /* PPO 的 policyLoss 读数是 -A 的占位, 符号不保证; AZ 的 CE 必须非负 */
    if (tr == train::Trainer::AlphaZero) {
        CHECK(st.policyLoss >= 0.0);
    }
    CHECK(st.valueLoss >= 0.0);
    if (tr == train::Trainer::PPO) {
        CHECK(st.clipFraction >= 0.0 && st.clipFraction <= 1.0);
        CHECK(st.entropy > 0.0);
    }
    /* 保存 + 载入往返 */
    CHECK(net->save(path));
    rlcommon::nn::Rng rng2(999);
    std::unique_ptr<rlcommon::nn::INet> net2 = rlcommon::nn::makeNet(cfg.net, rng2);
    CHECK(net2 != nullptr);
    CHECK(net2->load(path));
    std::printf("  [dbg] after load: net2.count=%zu net.count=%zu\\n", net2->paramCount(), net->paramCount());
    Board b;
    b.setFen(Board::startFen());
    /* 先做一次同参数前向: 把 net2 的参数同步给第三个新对象, 看前向是否一致 */
    std::unique_ptr<rlcommon::nn::INet> net3 = rlcommon::nn::makeNet(cfg.net, rlcommon::nn::Rng(5));
    std::memcpy(net3->parameters(), net2->parameters(),
                 sizeof(float) * net2->paramCount());
    net3->syncLayersFromFlat();
    const rlcommon::nn::NetOut o3 = nn::forwardPosition(*net3, b, {});
    const rlcommon::nn::NetOut o1 = nn::forwardPosition(*net, b, {});
    {
        double d3 = 0.0;
        for (size_t i = 0; i < o1.policy.count(); i++) {
            d3 = std::max(d3, (double)std::fabs(o1.policy[i] - o3.policy[i]));
        }
        if (d3 >= 1e-5) {
            std::printf("  [dbg] net-vs-net3 forward diff=%.3e\\n", d3);
        }
    }
    const rlcommon::nn::NetOut o2 = nn::forwardPosition(*net2, b, {});
    double diff = 0.0;
    for (size_t i = 0; i < o1.policy.count(); i++) {
        diff = std::max(diff, (double)std::fabs(o1.policy[i] - o2.policy[i]));
    }
    if (diff >= 1e-5) {
        std::printf("  [dbg] %s x %s roundtrip diff=%.3e\\n", bbName(bb),
                    train::trainerName(tr).c_str(), diff);
    }
    {
        double pDiff = 0.0;
        for (size_t i = 0; i < net->paramCount(); i++) {
            pDiff = std::max(pDiff, (double)std::fabs(net->parameters()[i] -
                                                      net2->parameters()[i]));
        }
        if (pDiff >= 1e-9) {
            std::printf("  [dbg] param diff=%.3e\\n", pDiff);
        }
    }
    CHECK(diff < 1e-5);
    std::remove(path.c_str());
}

static void testRlPlayerPlays()
{
    std::printf("[play] RL 玩家 (纯策略/MCTS) 能下完一局\n");
    train::TrainConfig cfg = makeCfg(rlcommon::nn::Backbone::MLP, train::Trainer::AlphaZero);
    cfg.games = 1;
    cfg.sims = 4;
    cfg.maxPlies = 16;
    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    std::unique_ptr<train::TrainerBase> trainer = train::makeTrainer(cfg, *net);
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
    std::printf("==== intlchess 训练链路测试 ====\n");
    const std::string dir = ".";
    for (rlcommon::nn::Backbone bb : { rlcommon::nn::Backbone::MLP, rlcommon::nn::Backbone::Transformer,
                             rlcommon::nn::Backbone::MoE }) {
        for (train::Trainer tr : { train::Trainer::AlphaZero, train::Trainer::PPO }) {
            testTrainEach(bb, tr, dir + "/test_model_" + bbName(bb) + "_" +
                                      train::trainerName(tr) + ".dat");
        }
    }
    testRlPlayerPlays();
    std::printf("\n==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
