#ifndef INTL_MCTS_H
#define INTL_MCTS_H

/*
 * ============================================================================
 *  intl_mcts.h - PUCT 蒙特卡洛树搜索 (AlphaZero 式) + 纯 rollout 对照
 * ============================================================================
 *
 *  一棵树, 三种用法(设计文档 §3.2):
 *
 *   1. **MCTS+AZ**: 叶子用(策略头先验, 价值头估值)展开 —— 训练与主力对弈。
 *   2. **MCTS(rollout)**: 叶子用随机走法滚到底, 赢/平/输当估值 —— 无网络对照。
 *   3. **训练采样器**: 同 1, 但根节点加 Dirichlet 噪声并输出温度后的访问分布。
 *
 *  符号口径(这是整个搜索里最容易错、也最难在读数里看出来的地方):
 *    * 树里每个节点都存"轮到谁走"(side)。
 *    * `value` 一律是**该节点走子方视角**的 [0] 值: 赢 = +1。
 *    * 选择时用父节点视角的 Q = W/N (W 是"从父节点看"的累计值)。
 *    * 回传时按"每层节点自己的 side"翻号 —— 代码里只有 **一处** 翻号
 *      (`backup()` 里的 `const float v = ...`), 其它地方一律用节点视角。
 *  仓库里那套(DQN+MCTS)的 UCB1 用错了符号(B15)、叶子 frame 混用(B16),
 *  所以这里的口径要写在头文件里, 而不是只活在实现里。
 *
 *  终局一律走 `Board::result()`(含将杀/困毙/子力不足/50 回合/三次重复),
 *  不用"王还在不在"那种便宜判据(B17)。
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "intl_board.h"
#include "nn/nn_net.h"   /* INet / Rng / kActionDim */
#include "nn_board.h"
#include "nn_encode.h"

namespace intl {
namespace mcts {

/* ---------------------------------------------------------------------------
 *  叶子估值接口: 给一个局面, 返回 (先验概率, 价值)
 *  先验概率长度 = 4096 (nn::kActionDim), 未过 mask; 价值是"轮到走子方"视角。
 * ------------------------------------------------------------------------- */
struct LeafEval
{
    /* 网络的策略先验 (4096 长度, 与 nn::LegalSet 的 mask 同口径) */
    std::vector<float> prior;
    /* 该局面的"走子方视角"价值, [-1,1] */
    float value = 0.0f;
    /* 是否用了网络 (false = rollout 模式, 只填 value) */
    bool fromNet = false;
};

/* 叶子评估回调: board 是待评估局面, history 是"含当前局面在内"的哈希历史。
 * 返回 false 表示"无法评估"(例如 rollout 里跑满 200 ply 还没终局, 按 0 处理)。 */
using LeafFn = std::function<bool(const Board &board,
                                  const std::vector<uint64_t> &history,
                                  LeafEval &out)>;

struct MctsOptions
{
    int iterations = 64;        /* 模拟次数 */
    float c_puct = 1.5f;        /* PUCT 探索常数 */
    float fpuReduction = 0.0f;  /* 未访问子节点的 Q 初值: 父 Q - fpu (None 的占位为 0) */
    bool addDirichlet = false;  /* 训练时根节点加噪声 */
    float dirichletAlpha = 0.3f;
    float dirichletEps = 0.25f;
    float temperature = 0.0f;   /* 0 = argmax; >0 = 按访问数^(1/T) 采样 */
    int maxRolloutPly = 200;    /* rollout 模式的长度上限 */
    uint64_t seed = 0xABCDEF1234ull;
};

struct MctsResult
{
    Move move;                       /* 选中的走法 (参数 temperature 下) */
    int64_t bestIndex = -1;          /* 该走法在 4096 空间里的 idx */
    float rootValue = 0.0f;          /* 根节点平均价值 (走子方视角) */
    /* 被选中的那一手的价值 (走子方视角) —— 断言"搜索认为该走法值多少"要用它。
     * 根平均值会被"输掉的兄弟"稀释: 一步杀局面里根平均值甚至可以是负的。 */
    float bestValue = 0.0f;
    std::vector<int> visits;         /* 根节点各走法的访问次数 (按 rootChildren 顺序) */
    std::vector<int> rootActionIdx;  /* 根节点展开的 4096 idx (与 visits 对齐) */
    int expandedNodes = 0;
    int leafEvals = 0;
    std::string note;
};

/* 把先验概率 (4096) 与合法 mask 融合成"只含合法走法"的先验。
 * 合法 idx 上先验 = max(prior[idx], eps); 其余为 0; 返回值已归一。
 * eps 保证即使网络给某合法走法 0 概率, 它也不会被永久排除。 */
void maskedPrior(const std::vector<float> &prior, const nn::LegalSet &legal,
                 std::vector<float> &out, float eps = 1e-4f);

/* ---------------------------------------------------------------------------
 *  搜索器
 * ------------------------------------------------------------------------- */
class Searcher
{
public:
    explicit Searcher(MctsOptions opt = MctsOptions()) : m_opt(opt) {}
    ~Searcher();

    void setOptions(const MctsOptions &opt) { m_opt = opt; }
    const MctsOptions &options() const { return m_opt; }

    /* 主入口: 从 board 出发搜 N 次。history 是含当前局面在内的哈希历史。
     * leaf 必须是"纯函数"(不改棋盘, 不需要线程安全: 本实现单线程)。 */
    MctsResult search(const Board &board, const std::vector<uint64_t> &history,
                      const LeafFn &leaf);

    /* 根节点访问分布 (含根在内) —— 给 AZ 训练当 π 目标。调用前先 search。 */
    const std::vector<float> &rootVisitDistribution() const { return m_rootDist; }

private:
    /* 树节点: 不存棋盘, 靠"沿路径 make/unmake"维护当前局面 */
    struct Node
    {
        int parent = -1;
        Move move;                 /* 从父节点过来的走法 */
        int actionIdx = -1;        /* 走法在 4096 空间里的 idx */
        float prior = 0.0f;        /* 网络先验 (已按合法集归一) */
        int visits = 0;
        float valueSum = 0.0f;     /* 从**本节点走子方**视角累计 */
        float value = 0.0f;        /* 展开时叶子给的值 (本节点走子方视角) */
        std::vector<Node> children;
        bool terminal = false;
        float terminalValue = 0.0f;
        bool expanded = false;
    };

    MctsOptions m_opt;
    std::vector<Node> m_root;      /* m_root[0] 是根 (v 里存子节点) */
    std::vector<float> m_rootDist;
    Board m_board;                 /* 当前节点对应的局面 (沿路径维护) */
    std::vector<Move> m_path;
    std::vector<uint64_t> m_lineHashes;
    rlcommon::nn::Rng m_rng;

    void pushMove(Move m);
    void popMove();
    float terminalValue(const Board &b) const;
};

/* 便捷: 一次性搜索 */
MctsResult searchOnce(const Board &board, const std::vector<uint64_t> &history,
                      const LeafFn &leaf, const MctsOptions &opt);

/* ---------------------------------------------------------------------------
 *  两个现成的叶子评估器
 * ------------------------------------------------------------------------- */

/* 网络叶子: 用 rlcommon::nn::INet 的策略/价值头 (调用方负责把网络准备好)。 */
LeafFn makeNetLeaf(rlcommon::nn::INet &net);

/* 随机 rollout 叶子: 从当前局面随机走到底, 用终局结果当价值 (先验留空)。
 * 这是"没有网络的 MCTS"对照通道。 */
LeafFn makeRolloutLeaf(int maxPly, uint64_t seed);

/* ---------------------------------------------------------------------------
 *  两个现成的叶子评估器
 * ------------------------------------------------------------------------- */

/* 网络叶子: 用 rlcommon::nn::INet 的策略/价值头 (调用方负责把网络准备好)。 */
LeafFn makeNetLeaf(rlcommon::nn::INet &net);

/* 随机 rollout 叶子: 从当前局面随机走到底, 用终局结果当价值 (先验留空)。
 * 这是"没有网络的 MCTS"对照通道。 */
LeafFn makeRolloutLeaf(int maxPly, uint64_t seed);

} // namespace mcts
} // namespace intl

#endif // INTL_MCTS_H
