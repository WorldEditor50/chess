#ifndef RLCORE_SELFPLAY_H
#define RLCORE_SELFPLAY_H

/*
 * ============================================================================
 *  selfplay.h - 游戏无关的自对弈 / PUCT 搜索 / 训练循环 (共用层)
 * ============================================================================
 *
 *  这一层只认两个接口: `IGameEnv`(环境) 与 `Evaluator`(叶子估值)。
 *  ****不允许** include 任何游戏头文件** —— 两个游戏分别实现 adapter:
 *    * 国际象棋: `intlchess/src/intl_chess_env.{h,cpp}` (4096 双射动作空间)
 *    * 中国象棋: 下一阶段 (8100/128 两套动作空间, 见 rlcore/docs/rlcore_shared_layer_plan_2026_12.md)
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
/* ⚠ 老棋 Net 已移入 nn/legacy（标记 deprecated）；C3 把 PPO 迁进 alg/ 时一起替换 */
#include "nn/legacy/nn_net.h"
/* 搜索骨架 (PUCT / Evaluator / terminalValueFor) 在 search/mcts.h 里;
 * 本文件只做"自对弈 + 训练循环", 但沿用了它作为训练器的默认叶子估值器。 */
#include "search/mcts.h"

namespace RL {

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
    /* 先验温度 (见 SearchOptions::priorTemperature): 1 = 不锐化。
     * 自对弈时也生效 —— 它是"策略头有多可信"的直接旋钮。 */
    float priorTemperature = 1.0f;
    int maxPlies = 120;
    int batchSize = 64;
    int epochs = 2;
    float lr = 1e-3f;
    float valueWeight = 0.5f;
    float entropyWeight = 0.01f;
    float clipEps = 0.2f;
    /* PPO 的 GAE 参数 (AZ 训练不用; 留在配置里是为了"同一份自对弈代码") */
    float gamma = 0.99f;
    float gaeLambda = 0.95f;
    /* MoE 负载均衡辅助损失的权重 (Switch Transformer: L = E·Σ f_i·P_i, 典型 0.01)。
     * 0 = 关; 非 MoE 骨干上它无效 (net 侧是空操作)。 */
    float moeAuxWeight = 0.0f;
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
    int action = -1;                /* 实际走过的动作 (PPO 的比率要算它) */
    float valueTarget = 0.0f;       /* 该局面走子方视角的终局值 */
    float oldValue = 0.0f;
    float advantage = 0.0f;
};

/* ---------------------------------------------------------------------------
 *  PPO 的单样本目标与 GAE —— 两个纯函数, 单独可测 (不需要网络)
 * ---------------------------------------------------------------------------
 *  为什么单独拿出来: 这两个公式是最容易"写反一个符号/漏一个 1/N 却照样能跑"的地方,
 *  旧栈的稠密 CE 与稀疏 clip 两套 PPO 目标就是这么分叉的 (方案文档 §6 风险 3)。
 *  现在只有一份语义, 且被 test_rlcore_alg 用数值差分钉住。
 */

/* PPO 裁剪目标的**损失梯度** (对 logits):
 *   rho   = p(a) / p_old(a)                (只在这个样本走过的动作 a 上定义)
 *   J     = min(rho*A, clip(rho,1-eps,1+eps)*A)
 *   dL/dlogit_i = -dJ/dlogit_i * scale
 *   dJ/dlogit_i = rho*A*( [i==a] - p_i )   (未裁剪时; 裁剪生效时为 0)
 * out 长度 = probs.size(); 非合法位 (mask<=0) 一律 0。
 * scale 一般取 1/N (批平均)。 */
void ppoPolicyGrad(const std::vector<float> &probs, const std::vector<float> &oldProbs,
                   const std::vector<float> &mask, int action, float advantage,
                   float clipEps, float scale, std::vector<float> &out);

/* 广义优势估计 (单局, 视角必须统一到同一个走子方):
 *   delta_t = r_t + gamma * V_{t+1} - V_t      (V_T = bootstrap)
 *   A_t     = delta_t + gamma*lambda*A_{t+1}   (A_T = 0)
 * rewards/values 长度 = n; bootstrap 是"最后一步之后"的价值
 * (未终局被截断时传网络给的值; 终局传终局值)。返回长度 n 的优势。
 * 注意: 内部按反向递推, 不做标准化 —— 标准化由调用方决定 (它改变优势的可比性)。 */
std::vector<float> computeAdvantagesGae(const std::vector<float> &rewards,
                                        const std::vector<float> &values, float bootstrap,
                                        float gamma, float lambda);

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
    /* MoE 负载均衡损失 (已是 E·Σf·P 的值; 完全均匀 = 1, 全塌到一个专家 → E)。
     * 非 MoE 骨干或 moeAuxWeight=0 时恒为 0。 */
    double moeAuxLoss = 0.0;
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

} // namespace RL


/* 兼容别名 (2026-12): 本库统一用 RL 命名空间; 老调用点 `rlcore::X` 继续可用 */
namespace rlcore = RL;

#endif // RLCORE_SELFPLAY_H
