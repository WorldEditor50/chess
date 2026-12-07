#ifndef RLCOMMON_SELFPLAY_H
#define RLCOMMON_SELFPLAY_H

/*
 * ============================================================================
 *  selfplay.h - 游戏无关的自对弈 / PUCT 搜索 / 训练循环 (共用层)
 * ============================================================================
 *
 *  这一层只认两个接口: `IGameEnv`(环境) 与 `Evaluator`(叶子估值)。
 *  ****不允许** include 任何游戏头文件** —— 两个游戏分别实现 adapter:
 *    * 国际象棋: `intlchess/src/intl_chess_env.{h,cpp}` (4096 双射动作空间)
 *    * 中国象棋: 下一阶段 (8100/128 两套动作空间, 见 docs/rlcommon_shared_layer_plan_2026_12.md)
 *
 *  从这里开始, "算法"与"规则"彻底分家:
 *    * 算法 (本文件): PUCT 树、终局裁决、π 目标、GAE/优势、Adam、落盘;
 *    * 规则 (adapter): 状态编码、合法动作、落子、终局、哈希。
 *
 *  ⚠ 三个"只有一个正确答案"的口径 (与旧栈评审对应):
 *    1. 值一律是**当前走子方视角**; 回传时按"与叶子的距离"翻号 —— 只翻一处。
 *    2. 终局由 `IGameEnv::result()` 裁决 (含将杀/困毙/和棋), 不用"王还在不在"。
 *    3. π 目标 = 根访问分布 (AZ) 或 网络策略 (PPO), 两者都只算**合法动作**。
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "env/ienv.h"
#include "nn/nn_net.h"
/* 搜索骨架 (PUCT / Evaluator / terminalValueFor) 在 search/mcts.h 里;
 * 本文件只做"自对弈 + 训练循环", 但沿用了它作为训练器的默认叶子估值器。 */
#include "search/mcts.h"

namespace rlcommon {

/* ---------------------------------------------------------------------------
 *  训练配置 / 样本 / 统计
 * ------------------------------------------------------------------------- */
enum class Trainer { AlphaZero = 0, PPO = 1 };
std::string trainerName(Trainer t);

struct TrainConfig
{
    Trainer trainer = Trainer::AlphaZero;
    nn::NetConfig net;
    int games = 10;
    int sims = 64;
    int temperatureMoves = 6;
    float temperature = 1.0f;
    float c_puct = 1.5f;
    int maxPlies = 120;
    int batchSize = 64;
    int epochs = 2;
    float lr = 1e-3f;
    float valueWeight = 0.5f;
    float entropyWeight = 0.01f;
    float clipEps = 0.2f;
    uint64_t seed = 20261201ull;
    std::string outPath;
    int evalGames = 0;
    bool verbose = true;
};

struct Sample
{
    std::vector<float> state;       /* 环境编码 */
    std::vector<float> policyTarget;/* AZ: π_visit; PPO 不填 (用 oldPolicy) */
    std::vector<float> mask;        /* 合法掩码 (长度 = actionDim) */
    std::vector<float> oldPolicy;   /* PPO: 采样时的分布 */
    float valueTarget = 0.0f;       /* 该局面走子方视角的终局值 */
    float oldValue = 0.0f;
    float advantage = 0.0f;
};

struct GameStats
{
    int plies = 0;
    EnvResult result = EnvResult::ONGOING;
    bool truncated = false;
    int samples = 0;
};

struct TrainStats
{
    int gamesPlayed = 0;
    int samplesCollected = 0;
    double policyLoss = 0.0;
    double valueLoss = 0.0;
    double entropy = 0.0;
    double clipFraction = 0.0;
    int randomWins = 0;
    int randomDraws = 0;
    int randomGames = 0;
    double avgPlies = 0.0;
};

/* ---------------------------------------------------------------------------
 *  Trainer: 自对弈 + 训练; 环境由工厂给 ("每局一个新环境")
 * ------------------------------------------------------------------------- */
using EnvFactory = std::function<std::unique_ptr<IGameEnv>()>;

class TrainerBase
{
public:
    TrainerBase(const TrainConfig &cfg, nn::INet &net, EnvFactory envFactory);
    virtual ~TrainerBase() = default;

    GameStats playGame(std::vector<Sample> &out);
    TrainStats trainBatch(const std::vector<Sample> &samples);
    TrainStats run();
    void evalAgainstRandom(int games, int *wins, int *draws, int *losses);

    const TrainConfig &config() const { return m_cfg; }
    nn::INet &net() { return m_net; }

protected:
    virtual void computeGradients(const std::vector<Sample> &samples,
                                  TrainStats &stats) = 0;

    TrainConfig m_cfg;
    nn::INet &m_net;
    EnvFactory m_envFactory;
    nn::Rng m_rng;
    std::vector<float> m_adamM, m_adamV;
    int m_adamT = 0;
    void adamStep(float lr);

    /* 当前局面所有合法动作索引 (每次新建, 不缓存指针) */
    static std::vector<int> legalOf(IGameEnv &env);
};

std::unique_ptr<TrainerBase> makeTrainer(const TrainConfig &cfg, nn::INet &net,
                                         EnvFactory envFactory);

} // namespace rlcommon

#endif // RLCOMMON_SELFPLAY_H
