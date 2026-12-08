/*
 * intl_train_main.cpp - 训练命令行 (走共用层 rlcommon 的通用训练器)
 *
 * 与旧实现的区别: 训练循环/搜索/优化器都在 `rlcommon` 里, 本文件只做
 *   1) 解析参数; 2) 构造网络; 3) 用 `ChessEnv` 工厂喂给通用训练器。
 * 这样"算法"与"规则"彻底分家 —— 同一个 rlcommon 训练器也能直接训练中国象棋
 * (只要那边提供一个 IGameEnv adapter)。
 */
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "alg/selfplay.h"
#include "intl_chess_env.h"
#include "nn/nn_net.h"

using namespace intl;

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
        "  --prior-temp V                  先验温度: p <- p^(1/V) (默认 1; <1 更信策略头)\n"
        "  --moe-aux V                     MoE 负载均衡损失权重 (默认 0=关; 建议 0.01)\n"
        "  --eval N                        每代对 random 评估局数 (默认 0)\n"
        "  --out PATH                      权重输出 (默认 model_rl.dat)\n"
        "  --seed N                        随机种子 (默认 20261201)\n"
        "  --init PATH                     从已有权重继续训练 (A/B 用: 同一起点)\n"
        "  --quick                         极小配置 (冒烟)\n");
}
int main(int argc, char **argv)
{
    rlcommon::TrainConfig cfg;
    cfg.net.backbone = rlcommon::nn::Backbone::MLP;
    cfg.net.actionDim = intl::nn::kActionDim;   /* 4096: 国际象棋的 from-to 双射 */
    bool quick = false;
    std::string initPath;   /* --init: 从已有权重继续训练 (A/B 的"同起点"口径) */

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
            if (v == "az" || v == "alphazero") cfg.trainer = rlcommon::Trainer::AlphaZero;
            else if (v == "ppo") cfg.trainer = rlcommon::Trainer::PPO;
            else { std::printf("未知训练目标: %s\n", v.c_str()); return 2; }
        } else if (a == "--games") { if (!next(v)) return 2; cfg.games = std::atoi(v.c_str()); }
        else if (a == "--sims") { if (!next(v)) return 2; cfg.sims = std::atoi(v.c_str()); }
        else if (a == "--epochs") { if (!next(v)) return 2; cfg.epochs = std::atoi(v.c_str()); }
        else if (a == "--lr") { if (!next(v)) return 2; cfg.lr = (float)std::atof(v.c_str()); }
        else if (a == "--batch") { if (!next(v)) return 2; cfg.batchSize = std::atoi(v.c_str()); }
        else if (a == "--temps") { if (!next(v)) return 2; cfg.temperatureMoves = std::atoi(v.c_str()); }
        else if (a == "--maxplies") { if (!next(v)) return 2; cfg.maxPlies = std::atoi(v.c_str()); }
        else if (a == "--prior-temp") {
            if (!next(v)) return 2;
            cfg.priorTemperature = (float)std::atof(v.c_str());
            if (cfg.priorTemperature <= 0.0f) {
                std::printf("--prior-temp 必须 > 0 (1 = 不锐化)\n");
                return 2;
            }
        }
        else if (a == "--moe-aux") {
            if (!next(v)) return 2;
            /* MoE 负载均衡辅助损失权重 (Switch Transformer: L = E·Σf·P; 典型 0.01)。
             * 默认 0 = 关; 非 moe 骨干上它无效 (net 侧空操作)。 */
            cfg.moeAuxWeight = (float)std::atof(v.c_str());
        }
        else if (a == "--eval") { if (!next(v)) return 2; cfg.evalGames = std::atoi(v.c_str()); }
        else if (a == "--out") { if (!next(v)) return 2; cfg.outPath = v; }
        else if (a == "--seed") { if (!next(v)) return 2; cfg.seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10); }
        else if (a == "--init") {
            if (!next(v)) return 2;
            initPath = v;
        }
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
    if (!initPath.empty()) {
        /* 从已有权重继续: A/B 必须从**同一个起点**出发, 否则比的不是配方而是初始化 */
        if (!net->load(initPath)) {
            std::printf("权重载入失败: %s\n", initPath.c_str());
            return 2;
        }
        std::printf("==== intlchess_train (init=%s) ====\n", initPath.c_str());
    } else {
        std::printf("==== intlchess_train ====\n");
    }
    std::printf("backbone=%s trainer=%s games=%d sims=%d epochs=%d lr=%g maxPlies=%d priorTemp=%g\n",
                net->describe().c_str(), rlcommon::trainerName(cfg.trainer).c_str(), cfg.games,
                cfg.sims, cfg.epochs, cfg.lr, cfg.maxPlies, (double)cfg.priorTemperature);
    std::fflush(stdout);

    /* 环境工厂: 每局一个新 ChessEnv (共用层只认 IGameEnv) */
    auto envFactory = []() { return std::unique_ptr<rlcommon::IGameEnv>(new ChessEnv()); };
    std::unique_ptr<rlcommon::TrainerBase> trainer =
        rlcommon::makeTrainer(cfg, *net, envFactory);
    const rlcommon::TrainStats st = trainer->run();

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
