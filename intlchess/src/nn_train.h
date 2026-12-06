#ifndef INTL_TRAIN_H
#define INTL_TRAIN_H

/*
 * ============================================================================
 *  nn_train.h - 自对弈训练器 (AlphaZero 目标 / PPO 目标)
 * ============================================================================
 *
 *  两个训练器共用同一条流水线, 差别只在"损失怎么由样本算出来":
 *
 *    AlphaZero: L = CE(π_visit ‖ p_θ) + λ_v·MSE(v_θ, z) + λ_moe·aux
 *    PPO:       L = -min(ρ·A, clip(ρ,1±clip)·A) + λ_v·MSE(V, G) - β·H
 *              ρ = π_θ/π_old, A 由 GAE(γ=1, λ=0.95) 从终局 z 反推 (见 .cpp)
 *
 *  两者都**批量 + 多 epoch** 更新: 这正是与"蒸馏式 PPO"(每手一次更新、
 * 目标就是被采样那一手) 的关键区别(评审 B3)。
 *
 *  数据流 (一局):
 *    局面 s_t --MCTS(网络)--> 访问分布 π_t 与选中走法 a_t --落子--> s_{t+1}
 *    终局得到 z (走子方视角) 后, 每条样本的 value 目标都是 z, 但符号按"该样本
 *    走子方是否与终局赢家同色"取.
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "intl_board.h"
#include "nn_mcts.h"
#include "nn/nn_net.h"

namespace intl {
namespace train {

enum class Trainer { AlphaZero = 0, PPO = 1 };

std::string trainerName(Trainer t);

/* ---------------------------------------------------------------------------
 *  一条样本
 * ------------------------------------------------------------------------- */
struct Sample
{
    std::vector<float> feat;    /* nn::kInputDim */
    std::vector<float> aux;     /* nn::kAuxDim */
    std::vector<float> policyTarget;  /* 4096, 已按合法 mask 归一 (AZ 的 π_visit) */
    std::vector<float> mask;          /* 4096, 合法掩码 */
    float valueTarget = 0.0f;         /* 该局面走子方视角的终局值 */
    /* PPO 专用 */
    std::vector<float> oldPolicy;     /* 4096, 采样时的策略分布 (含 mask 与温度) */
    float oldValue = 0.0f;
    float advantage = 0.0f;

    int ply = 0;
    int sideToMove = 0;
};

/* ---------------------------------------------------------------------------
 *  配置
 * ------------------------------------------------------------------------- */
struct TrainConfig
{
    Trainer trainer = Trainer::AlphaZero;
    rlcommon::nn::NetConfig net;
    int games = 10;             /* 自对弈局数 */
    int sims = 64;              /* MCTS 模拟次数 */
    int temperatureMoves = 6;   /* 前 N 手用 τ=1 采样, 之后 τ→0 */
    float temperature = 1.0f;
    float c_puct = 1.5f;
    int maxPlies = 120;         /* 一局手数上限 (截断记和, 并单独统计) */
    int batchSize = 64;
    int epochs = 2;             /* 每代在整批样本上过几遍 */
    float lr = 1e-3f;
    float valueWeight = 0.5f;
    float entropyWeight = 0.01f;
    float clipEps = 0.2f;       /* PPO 的 clip 系数 */
    float moeAuxWeight = 0.01f;
    uint64_t seed = 20261201ull;
    std::string outPath;        /* 每代落盘的文件 (空 = 不落盘) */
    int evalGames = 0;          /* 每代结束后对 random 的评估局数 (0 = 不评估) */
    bool verbose = true;
};

/* 一局的统计 */
struct GameStats
{
    int plies = 0;
    Board::Result result = Board::ONGOING;
    Board::DrawReason draw = Board::NOT_DRAW;
    bool truncated = false;
    int samples = 0;
};

struct TrainStats
{
    int gamesPlayed = 0;
    int samplesCollected = 0;
    double policyLoss = 0.0;    /* 最后一个 epoch 的平均 */
    double valueLoss = 0.0;
    double entropy = 0.0;
    double clipFraction = 0.0;  /* PPO: 被裁的样本比例 */
    int randomWins = 0;
    int randomDraws = 0;
    int randomGames = 0;
    double avgPlies = 0.0;
};

/* ---------------------------------------------------------------------------
 *  Trainer 的实现
 * ------------------------------------------------------------------------- */
class TrainerBase
{
public:
    TrainerBase(const TrainConfig &cfg, rlcommon::nn::INet &net);
    virtual ~TrainerBase() = default;

    /* 自对弈一局; 把样本追加进 out, 返回该局统计 */
    GameStats playGame(std::vector<Sample> &out);

    /* 用一批样本训练 epochs 轮; 返回本批的损失统计 */
    TrainStats trainBatch(const std::vector<Sample> &samples);

    /* 整轮: games 局自对弈 + 训练 + (可选) 评估 + 落盘 */
    TrainStats run();

    const TrainConfig &config() const { return m_cfg; }
    rlcommon::nn::INet &net() { return m_net; }

    /* 用当前网络对"随机走法"评估 evalGames 局 (交替先后手), 返回胜/平/负 */
    void evalAgainstRandom(int games, int *wins, int *draws, int *losses);

protected:
    /* 由样本算损失并把梯度累加进 net.grad(); 返回本批统计。
     * 子类实现"目标的算法部分", 共同的优化器/裁剪/更新在 .cpp 里。 */
    virtual void computeGradients(const std::vector<Sample> &samples,
                                  TrainStats &stats) = 0;

    TrainConfig m_cfg;
    rlcommon::nn::INet &m_net;
    rlcommon::nn::Rng m_rng;
    /* Adam 状态 (与 net.parameters() 同长) */
    std::vector<float> m_adamM;
    std::vector<float> m_adamV;
    int m_adamT = 0;

    void adamStep(float lr);
};

std::unique_ptr<TrainerBase> makeTrainer(const TrainConfig &cfg, rlcommon::nn::INet &net);

/* 便捷: 从局面 + 网络 做一手 MCTS 决策 (训练与对弈共用) */
mcts::MctsResult decideWithNet(rlcommon::nn::INet &net, const Board &board,
                               const std::vector<uint64_t> &history, int sims,
                               float temperature, float c_puct, bool dirichlet,
                               uint64_t seed);

} // namespace train
} // namespace intl

#endif // INTL_TRAIN_H
