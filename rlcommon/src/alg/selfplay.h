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

namespace rlcommon {

/* ---------------------------------------------------------------------------
 *  Evaluator: 给定局面, 产出 (动作先验, 走子方视角价值)
 * ------------------------------------------------------------------------- */
struct Evaluation
{
    std::vector<float> prior;   /* 长度 = actionDim(); 未过 mask */
    float value = 0.0f;         /* 走子方视角, [-1, 1] */
    bool fromNetwork = false;
    std::vector<float> promo;   /* 可选: 升变辅助头 (国际象棋用) */
};

class Evaluator
{
public:
    virtual ~Evaluator() = default;
    /* current: 要评估的局面 (合法动作由环境给); 返回 false = 无法评估 */
    virtual bool evaluate(IGameEnv &current, Evaluation &out) = 0;
    /* 先验向量的长度 (与环境 actionDim 一致) */
    virtual int actionDim() const = 0;
};

/* 网络叶子: 用 nn::INet 的策略/价值头; actionDim 来自环境 */
class NetEvaluator : public Evaluator
{
public:
    explicit NetEvaluator(nn::INet &net) : m_net(net) {}
    bool evaluate(IGameEnv &current, Evaluation &out) override;
    int actionDim() const override;
private:
    nn::INet &m_net;
    std::vector<float> m_feat;
};

/* 随机 rollout 叶子: 随机走到终局, 终局值当价值; 不产先验 (均匀)。
 * 这是"没有网络的 MCTS"对照通道 (与 AZ 共用同一棵树)。 */
class RolloutEvaluator : public Evaluator
{
public:
    RolloutEvaluator(int maxPly, uint64_t seed);
    bool evaluate(IGameEnv &current, Evaluation &out) override;
    int actionDim() const override;
private:
    int m_maxPly;
    uint64_t m_seed;
    uint64_t m_calls = 0;
};

/* ---------------------------------------------------------------------------
 *  搜索配置 / 结果
 * ------------------------------------------------------------------------- */
struct SearchOptions
{
    int iterations = 64;
    float c_puct = 1.5f;
    float fpuReduction = 0.0f;   /* 0 = AlphaZero 默认; >0 会压掉一步杀 (实测) */
    bool addDirichlet = false;
    float dirichletAlpha = 0.3f;
    float dirichletEps = 0.25f;
    float temperature = 0.0f;    /* 0 = argmax; >0 = 按访问数^(1/T) 采样 */
    uint64_t seed = 0x5EEDC0DEull;
};

struct SearchResult
{
    int action = -1;             /* 选中的动作索引 (环境空间) */
    float bestValue = 0.0f;      /* 被选中那一手的价值 (走子方视角) */
    float rootValue = 0.0f;      /* 根平均价值 (注: 会被输掉的兄弟稀释) */
    std::vector<int> visits;     /* 根各动作访问次数 */
    std::vector<int> actions;    /* 与 visits 对齐的动作索引 */
    std::vector<float> rootPolicy;  /* 归一化的根访问分布 (AZ 的 π 目标) */
    int expandedNodes = 0;
    int leafEvals = 0;
    std::string note;
};

/* 选中的动作 (无合法动作时 -1) */
int searchPuct(IGameEnv &game, Evaluator &eval, const SearchOptions &opt,
               SearchResult &out);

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

/* 终局结果 -> 某方 (0=先手, 1=后手) 视角的值; 公开, 供 Evaluator/搜索共用 */
float terminalValueFor(EnvResult r, int side);

} // namespace rlcommon

#endif // RLCOMMON_SELFPLAY_H
