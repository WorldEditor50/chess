#ifndef RLCORE_SEARCH_MCTS_H
#define RLCORE_SEARCH_MCTS_H

/*
 * ============================================================================
 *  mcts.h - 游戏无关的 PUCT 树骨架 (共用层)
 * ============================================================================
 *
 *  输入只有两样: `IGameEnv`(局面怎么走) 与 `Evaluator`(叶子怎么估)。
 *  本文件 **不允许** include 任何游戏头文件 —— 国际象棋、中国象棋各给一个 adapter
 *  即可复用同一棵树 (规则差异全部在 adapter 里)。
 *
 *  ---- 三个"只有一个正确答案"的口径 (写进头文件, 因为踩过) ----
 *
 *  1. **值的视角**: 每个节点存的值永远是"该节点走子方视角" (赢 = +1)。
 *     回传时只按"与叶子的距离"翻一次号 —— 全树唯一一处翻号在 backup 里。
 *     (旧栈 B15/B16 的 UCB1 符号与叶子 frame 混用就是这么错的。)
 *
 *  2. **终局裁决**: 一律走 `IGameEnv::result()` (含将杀/困毙/和棋/重复),
 *     **不**用"王还在不在"这种便宜判据 (B17)。
 *
 *  3. **叶子在哪个局面展开**: 必须在"沿路径走到的那个局面"上展开。第一版实现
 *     犯过这个错 —— 展开时用的是**根局面**, 于是每个叶子拿到的是根的先验、
 *     根的合法集、根的终局判定, 深度 >1 的子树全错, 而且表面上照样能跑出
 *     "策略损失在下降"。 所以: `expand(IGameEnv&, Node&)` 显式接收当前局面。
 *
 *  ---- 搜索的物理过程 ----
 *     select: 从根按 PUCT (父方视角 Q + c_puct*P*sqrt(N)/(1+n)) 下降
 *     expand: 到叶子后用 Evaluator 取 (先验, 价值); 终局叶子直接取终局值
 *     backup: 沿路径累计, 按距离翻号
 *     pick:   访问次数 argmax (temperature=0) 或 访问数^(1/T) 采样
 */

#include <cstdint>
#include <string>
#include <vector>

#include "env/ienv.h"
/* ⚠ 老棋 Net 已移入 nn/legacy（标记 deprecated）；C3 把 PPO 迁进 alg/ 时一起替换 */
#include "nn/legacy/nn_net.h"

namespace RL {

/* ---------------------------------------------------------------------------
 *  终局结果 -> 某方 (0 = 先手, 1 = 后手) 视角的值
 *  搜索的 backup 与训练的 z 目标共用这一个换算, 避免"两处各写一遍各错一遍"。
 * ------------------------------------------------------------------------- */
float terminalValueFor(EnvResult r, int side);

/* ---------------------------------------------------------------------------
 *  Evaluator: 给定局面, 产出 (动作先验, 走子方视角价值)
 * ------------------------------------------------------------------------- */
struct Evaluation
{
    std::vector<float> prior;   /* 长度 = actionDim(); **概率分布**: 合法位之和 = 1,
                                 * 非法位 = 0 (网络侧由 maskedSoftmax 保证)。
                                 * ⚠ 别把 logits 直接放进来 —— 下游 (PUCT 先验归一、
                                 * PPO 的 p_old) 都按概率用, 混用会让先验/比率全错。 */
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

/* 网络叶子: 用 nn::INet 的策略/价值头 (aux 传 nullptr = 全 0 辅助输入)。
 * 输出的是**合法位上的 softmax 概率**, 不是策略头的 logits —— 契约见 Evaluation。 */
class NetEvaluator : public Evaluator
{
public:
    explicit NetEvaluator(nn::INet &net) : m_net(net) {}
    bool evaluate(IGameEnv &current, Evaluation &out) override;
    int actionDim() const override;
private:
    nn::INet &m_net;
    std::vector<float> m_feat;
    std::vector<float> m_mask;   /* 合法掩码 (0/1), 复用避免每次分配 4096 个 float */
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
    /* 先验温度: p ← p^(1/T) 再归一 (等价于对策略头做 softmax(z/T))。
     * 1.0 = 不锐化 (默认); <1 更锐 (更信任策略头), >1 更平 (更依赖搜索)。
     * 为什么要有这个旋钮: 未训练/小样本的网络, 其策略头在合法动作上几乎是均匀的
     * (实测开局 max prior 0.064 vs 均匀 0.05), 64 次模拟下几乎没有引导作用; 而
     * 2026-12 修正 prior 口径**之前**的旧代码 (clamp(logit,0) 再归一) 恰好等价于
     * "温度 ~0.2 + 把一半走法硬清零" —— 那点意外的锐化在 400 局规模上竟然更有效
     * (见 rlcore/docs/rlcore_shared_layer_plan_2026_12.md §4.1 第 13 条)。
     * 于是把"意外的锐化"变成一个**显式参数**, 这样语义正确性与锐化强度可以分开调,
     * 不必再靠 bug 提供。 */
    float priorTemperature = 1.0f;
    uint64_t seed = 0x5EEDC0DEull;
};

struct SearchResult
{
    int action = -1;             /* 选中的动作索引 (环境空间) */
    float bestValue = 0.0f;      /* 被选中那一手的价值 (走子方视角) */
    float rootValue = 0.0f;      /* 根平均价值 (注: 会被输掉的兄弟稀释) */
    std::vector<int> visits;     /* 根各动作访问次数 */
    std::vector<int> actions;    /* 与 visits 对齐的动作索引 */
    std::vector<float> rootPrior;   /* 与 actions 对齐的**归一化后**先验 (已含温度与
                                     * Dirichlet)。用途: 断言"温度到底改了什么",
                                     * 以及排查"先验是不是全均匀/全被饿死"。 */
    std::vector<float> rootPolicy;  /* 归一化的根访问分布 (AZ 的 π 目标) */
    int expandedNodes = 0;
    int leafEvals = 0;
    std::string note;
};

/* 主入口: 从 game 的**当前局面**出发搜 opt.iterations 次。
 * 返回值 = 选中的动作索引; 无合法动作时返回 -1 (out.note 说明原因)。
 * game 本身在返回时与调用前同一局面 (内部用 clone 走子, 不改调用方的局面)。 */
int searchPuct(IGameEnv &game, Evaluator &eval, const SearchOptions &opt,
               SearchResult &out);

} // namespace RL


/* 兼容别名 (2026-12): 本库统一用 RL 命名空间; 老调用点 `rlcore::X` 继续可用 */
namespace rlcore = RL;

#endif // RLCORE_SEARCH_MCTS_H
