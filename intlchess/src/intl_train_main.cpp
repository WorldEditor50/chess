/*
 * intl_train_main.cpp - 训练命令行
 *
 * 用法:
 *   intlchess_train --backbone mlp|transformer|moe --trainer az|ppo \
 *                   --games 10 --sims 64 --epochs 2 --lr 1e-3 \
 *                   --eval 0 --out model.dat [--quick]
 *
 * --quick  = 给冒烟测试用的极小配置 (2 局 x 16 sims x 1 epoch)
 *
 * 输出: 每局的 plies/结果/样本数, 每代的 policyLoss/valueLoss/entropy/clipFrac,
 * 可选的"对 random"评估, 以及落盘的权重路径。
 */
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "nn/nn_net.h"
#include "nn_train.h"

using namespace intl;
using namespace intl::train;

static void usage()
{
    std::printf(
        "intlchess_train [options]\n"
        "  --backbone mlp|transformer|moe   骨干 (默认 mlp)\n"
        "  --trainer az|ppo                 训练目标 (默认 az)\n"
        "  --games N                       自对弈局数 (默认 10)\n"
        "  --sims N                        每手 MCTS 模拟次数 (默认 64)\n"
        "  --epochs N                      每代训练轮数 (默认 2)\n"
        "  --lr V                          学习率 (默认 1e-3)\n"
        "  --batch N                       批大小 (默认 64)\n"
        "  --temps N                       前 N 手用温度采样 (默认 6)\n"
        "  --maxplies N                    一局手数上限 (默认 120)\n"
        "  --moe-aux V                     MoE 负载均衡权重 (默认 0.01)\n"
        "  --eval N                        每代对 random 评估局数 (默认 0)\n"
        "  --out PATH                      权重输出 (默认 model_rl.dat)\n"
        "  --seed N                        随机种子 (默认 20261201)\n"
        "  --quick                         极小配置 (冒烟)\n");
}

int main(int argc, char **argv)
{
    TrainConfig cfg;
    cfg.net.backbone = rlcommon::nn::Backbone::MLP;
    cfg.net.actionDim = nn::kActionDim;
    bool quick = false;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&](std::string &out) -> bool {
            if (i + 1 >= argc) {
                return false;
            }
            out = argv[++i];
            return true;
        };
        std::string v;
        if (a == "--backbone") {
            if (!next(v)) return 2;
            if (v == "mlp") cfg.net.backbone = rlcommon::nn::Backbone::MLP;
            else if (v == "transformer") cfg.net.backbone = rlcommon::nn::Backbone::Transformer;
            else if (v == "moe") cfg.net.backbone = rlcommon::nn::Backbone::MoE;
            else { std::printf("未知骨干: %s\n", v.c_str()); return 2; }
        } else if (a == "--trainer") {
            if (!next(v)) return 2;
            if (v == "az" || v == "alphazero") cfg.trainer = Trainer::AlphaZero;
            else if (v == "ppo") cfg.trainer = Trainer::PPO;
            else { std::printf("未知训练目标: %s\n", v.c_str()); return 2; }
        } else if (a == "--games") { if (!next(v)) return 2; cfg.games = std::atoi(v.c_str()); }
        else if (a == "--sims") { if (!next(v)) return 2; cfg.sims = std::atoi(v.c_str()); }
        else if (a == "--epochs") { if (!next(v)) return 2; cfg.epochs = std::atoi(v.c_str()); }
        else if (a == "--lr") { if (!next(v)) return 2; cfg.lr = (float)std::atof(v.c_str()); }
        else if (a == "--batch") { if (!next(v)) return 2; cfg.batchSize = std::atoi(v.c_str()); }
        else if (a == "--temps") { if (!next(v)) return 2; cfg.temperatureMoves = std::atoi(v.c_str()); }
        else if (a == "--maxplies") { if (!next(v)) return 2; cfg.maxPlies = std::atoi(v.c_str()); }
        else if (a == "--moe-aux") { if (!next(v)) return 2; cfg.moeAuxWeight = (float)std::atof(v.c_str()); }
        else if (a == "--eval") { if (!next(v)) return 2; cfg.evalGames = std::atoi(v.c_str()); }
        else if (a == "--out") { if (!next(v)) return 2; cfg.outPath = v; }
        else if (a == "--seed") { if (!next(v)) return 2; cfg.seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10); }
        else if (a == "--quick") { quick = true; }
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::printf("未知参数: %s\n", a.c_str()); return 2; }
    }

    if (quick) {
        cfg.games = 2;
        cfg.sims = 16;
        cfg.epochs = 1;
        cfg.maxPlies = 40;
        cfg.evalGames = 2;
        cfg.temperatureMoves = 4;
    }
    if (cfg.outPath.empty()) {
        cfg.outPath = "model_rl.dat";
    }
    cfg.verbose = true;

    /* 骨干的默认尺寸: 小网 (CPU 上几十秒能跑完一轮冒烟) */
    if (cfg.net.backbone == rlcommon::nn::Backbone::MLP) {
        cfg.net.hidden = 128;
    } else if (cfg.net.backbone == rlcommon::nn::Backbone::Transformer) {
        cfg.net.dim = 32;
        cfg.net.layers = 2;
        cfg.net.heads = 4;
        cfg.net.ffnHidden = 48;
    } else {
        cfg.net.dim = 32;
        cfg.net.layers = 2;
        cfg.net.heads = 4;
        cfg.net.ffnHidden = 48;
        cfg.net.experts = 4;
        cfg.net.topK = 2;
    }

    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    std::printf("==== intlchess_train ====\n");
    std::printf("backbone=%s trainer=%s games=%d sims=%d epochs=%d lr=%g maxPlies=%d\n",
                net->describe().c_str(), trainerName(cfg.trainer).c_str(), cfg.games,
                cfg.sims, cfg.epochs, cfg.lr, cfg.maxPlies);
    std::fflush(stdout);

    std::unique_ptr<TrainerBase> trainer = makeTrainer(cfg, *net);
    const TrainStats st = trainer->run();

    std::printf("\n==== 汇总 ====\n");
    std::printf("games=%d samples=%d avgPlies=%.1f\n", st.gamesPlayed,
                st.samplesCollected, st.avgPlies);
    std::printf("policyLoss=%.4f valueLoss=%.4f entropy=%.3f clipFrac=%.3f\n",
                st.policyLoss, st.valueLoss, st.entropy, st.clipFraction);
    if (st.randomGames > 0) {
        std::printf("vs random: %dW %dD %dL / %d\n", st.randomWins, st.randomDraws,
                    st.randomGames - st.randomWins - st.randomDraws, st.randomGames);
    }
    std::printf("model: %s\n", cfg.outPath.c_str());
    return 0;
}
