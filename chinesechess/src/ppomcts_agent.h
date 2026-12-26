#ifndef PPOMCTS_AGENT_H
#define PPOMCTS_AGENT_H

#include <vector>
#include <string>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <algorithm>
#include <atomic>          /* [2026-12-25] g_bcTrainingHint (行为克隆 ↔ 策略目标 的界面联动) */
#include <unordered_map>
#include "chess.h"
#include "aiagent.h"
#include "rl/ppo.h"
#include "rl/diag.h"

/*
 * PPOMCTSAgent - AlphaZero-style PPO+MCTS Chess Agent
 *
 * Combines Proximal Policy Optimization (PPO) neural network with
 * Monte Carlo Tree Search (MCTS), following the AlphaZero paradigm:
 *
 *   - PPO's actor network provides policy priors P(s,a) for MCTS
 *   - PPO's critic network provides state value estimates V(s)
 *   - MCTS uses PUCT formula for selection:
 *       U(s,a) = Q(s,a) + c_puct * P(s,a) * sqrt(N_parent) / (1 + N_child)
 *   - Instead of random rollouts, evaluation uses the PPO value head
 *   - After MCTS, the improved policy target is proportional to visit counts
 *
 * ==========================================================================
 *  2026-09 改版 (三处)
 * ==========================================================================
 *
 * 1) 状态编码: 90 维标量棋盘 -> **16 个平面 x 90 格 = 1440 维**
 *
 *    原来是"每格一个数"(`0=空 / ±棋子类型值`)。那等于把 14 种棋子塞进 1 个通道,
 *    既表达不了"这个格子上同时是哪一方的什么子"之外的任何结构, 也表达不了任何
 *    派生信息。现在改成平面 (plane) 编码:
 *
 *      plane 0..13 : 7 类棋子 x {己方, 对方}, 即 `type*2 + (是己方 ? 0 : 1)`
 *      plane 14    : 该格**被对方攻击** (威胁平面)
 *      plane 15    : 该格有**己方棋子且被对方攻击** (己方子受威胁)
 *
 *    并且整盘按**规范视角**镜像: 轮到黑方时把 x 反射成 9-x。于是同一个网络对红黑
 *    双方看到的都是"我方的子在自己的下方、对方在上面", 不需要再从非对称编码里
 *    反推"该谁走" —— 这也是 AlphaZero 必须做的规范化。本工程 EVABAgent 与
 *    SACAZAgent 的 1260 维编码用的是同一约定 (那两个只有 14 个平面, 没有威胁平面)。
 *
 * 2) 动作编码: 128 维哈希 -> **8100 维无碰撞的 (from, to)**
 *
 *    原来 `stepToActionIdx` 是 `(id*37 + x*13 + y*7) % 128`: 2880 种可能落进
 *    128 个槽位, 平均 22 个不同的走法共用一个槽位。后果是策略目标被摊平到错误
 *    的槽位上 (落子本身仍正确 —— 选择走法是按节点访问数取的, 不是按动作索引)。
 *    现在换成双射:
 *
 *      actionIdx = fromCell * 90 + toCell      (cell = x*9 + y, 规范视角)
 *
 *    8100 = 90x90, 覆盖中国象棋所有可能的 (起点, 终点), 且**与棋子 id 无关**
 *    (棋子的 id 会随吃子变化, 用它做索引会让"同一个走法"在不同局面下不稳定)。
 *    与状态一样按规范视角镜像, 所以红黑双方的"同一步棋"共享同一个动作槽位。
 *
 * 3) 网络骨干: 稠密 MOE -> 稀疏 MoE (见 rl/ppo.h)
 *
 * ==========================================================================
 *  注意: 改动 2 牵出了搜索里的一个既有缺陷, 一并修了
 * ==========================================================================
 *
 * 边 (parent -> child) 的先验必须来自**父节点**的策略:
 *     P(parent, a) = pi_theta(s_parent)[a]
 * 原来的代码是拿**子节点**的策略来索引父节点的动作
 * (`childPolicy[chosenAction]`) —— 那既用错了网络 (子节点的策略描述的是下一手
 * 走棋方的选择), 也用错了视角。在旧的"绝对坐标 + 哈希"编码下两者恰好共用同一个
 * 坐标帧, 所以这个错误只表现为先验质量差; 换成规范视角之后两个帧会直接错开
 * (父节点按红方视角、子节点按黑方视角), 先验会变成完全无关的数。现在两处搜索
 * (selectMove 与 trainSelfPlay) 都改成在**展开前**求父节点策略。
 *
 * 顺带去掉了一次纯浪费的前向: 原来每个模拟要算 2 次 actor + 2 次 critic
 * (子节点策略 + 叶子估值, 而"子节点"和"叶子"就是同一个局面 —— 算了两次),
 * 现在每个模拟是 1 次 actor (父节点策略) + 1 次 critic (叶子价值)。
 */
class PPOMCTSAgent : public AgentBase
{
public:
    /* ----------------------------------------------------------------
     *  状态编码: 19 个平面 x 90 格  (14 棋子 + 2 威胁 + 3 规则上下文)
     *
     *  规则上下文那 3 个平面是本轮从 DQNAB 推广过来的（见 src/chessstate.h）：
     *  象棋是双人零和、完全信息、交替行动的 Markov Game，而**裸棋盘 + 轮到谁不是
     *  Markov 状态** —— 三次重复判和、60 回合无吃子判和、长将/循环都依赖历史，
     *  而它们决定终局。只喂棋子平面时，「同一局面的第 2 次出现」与「第 3 次出现
     *  （立刻判和）」会编码成**同一个向量**，那 V(s) 就不是 s 的函数。
     * ---------------------------------------------------------------- */
    static constexpr int CELLS = 90;                 /* 10 行 x 9 列 */
    static constexpr int PIECE_TYPES = 7;
    static constexpr int PIECE_PLANES = PIECE_TYPES * 2;   /* 7 类 x {己方, 对方} */
    static constexpr int PLANE_ATTACKED = PIECE_PLANES;          /* 14: 被对方攻击 */
    static constexpr int PLANE_UNDER_ATTACK = PIECE_PLANES + 1;  /* 15: 己方子被攻击 */
    /* 规则上下文: 无吃子进度 / 重复次数 / 将军 (顺序与 ChessState::CTX_* 一致) */
    static constexpr int PLANE_HALFMOVE = PIECE_PLANES + 2;      /* 16 */
    static constexpr int PLANE_REPEAT   = PIECE_PLANES + 3;      /* 17 */
    static constexpr int PLANE_CHECK    = PIECE_PLANES + 4;      /* 18 */
    static constexpr int PLANES = PIECE_PLANES + 5;              /* 19 */
    static constexpr int STATE_DIM = PLANES * CELLS;             /* 1710 */
    /*
       ================================================================
        [2026-12-24 M8] **状态编码的语义版本** (写进权重文件头的第 5 个字段)
       ================================================================
       权重文件只记**形状** (19 平面 x 90 格 = 1710 元素), 不记"这 1710 个数是什么
       意思"。于是最危险的那类改动 —— **平面数不变、语义变了** (把 PLANE_REPEAT 换成
       另一个全局量、改 PLANE_HALFMOVE 的分母、改视角镜像的口径) —— 载入会
       **静默成功**: 层数对、结构指纹对、元素总数也对, 然后网络在一份它没学过的编码上
       继续前向, 输出全是垃圾, 一句报错都没有。
       本工程对"交叉载入"的承诺 (README / test_match) 只覆盖**结构**, 没覆盖**语义**。

       做法: 这个函数是**唯一来源** —— 任何改动 `encodeStateFor` 语义 (平面含义 /
       数值口径 / 视角约定 / 归一化分母) 的提交都必须同时把它最后一个分量 v1→v2。
       它被塞进 `ppo.weightSemanticTag` ⇒ 随权重文件走 ⇒ 载入时对不上就**拒绝**。
       ⚠ 默认路径不变: 存量权重没有这个字段 ⇒ 照旧接受 (只计数 Net::tagMissingOnLoad),
         所以这次改动**不会**让 `weights/` 下的文件集体失效 (C14 那个坑)。
       ================================================================
    */
    static const char *stateEncodingTag()
    {
        /* 分量: 项目 / 平面数 / 状态维 / 语义版本 —— 改语义就改最后一个 */
        return "xiangqi/planes19/state1710/v1";
    }

    /* ----------------------------------------------------------------
     *  动作编码: from*90 + to (无碰撞, 规范视角)
     * ---------------------------------------------------------------- */
    static constexpr int ACTION_DIM = CELLS * CELLS;             /* 8100 */

public:
    Chess &chess;
    RL::PPO ppo;
    /*
       [2026-12 R1.14] 这个 agent 载入权重时用什么常驻位宽:
         * 两者都 false => fp32（与改动前逐位相同）
         * useFp16Resident           => fp16 常驻（前向 1.47x）
         * useQ8Resident             => INT8/Q8_0 常驻（前向 2.20x; 优先级高于 fp16）
       构造时默认取当前全局开关（env CHESS_FP16 / CHESS_Q8），也可以在
       loadModel() 之前直接赋值做 A/B 对打。
    */
    bool useFp16Resident = RL::Random::fp16Resident();
    bool useQ8Resident = RL::Random::q8Resident();                    /* PPO: actorP (policy), critic (value) */
    float gamma;
    float learningRate;
    float c_puct;                   /* PUCT exploration constant */
    int expertHidden;               /* 稀疏 MoE 的 MLP 专家隐层宽度 (只有
                                       Backbone::MlpExperts 用它;
                                       TransformerBlock 专家的 FFN 宽度由
                                       PPO_MOE_TB_DFF 决定, 见 rl/ppo.h) */
    /*
       [2026-10 第五轮] 只对 `Backbone::SeqThenMlpExperts` 读的两个构造期量 (与
       `RL::PPO` 同名参数一一对应, 语义见 ppo.h 构造函数那段):
         seqTokDim   : seq trunk 的 token 宽度 (0 = 用 expertHidden);
         seqAdaptive : 是否插入全局摘要适配层 (false = 纯 seq -> MoE 对照臂)。
       其它骨干不读它们。
    */
    int seqTokDim = 0;
    bool seqAdaptive = true;
    /*
       [2026-10 第五轮] 只对 `Backbone::SeqTokenMoe` 读的四个构造期量 (与 `RL::PPO`
       同名参数一一对应, 语义见 ppo.h 构造函数那段)。
    */
    int tokenMoeE = 4;
    int tokenMoeK = 1;
    bool tokenMoeLastOnly = true;
    float tokenMoeAuxCoef = 0.0f;
    float moeAuxCoef;               /* 稀疏 MoE 负载均衡辅助损失系数 */
    /*
       ----------------------------------------------------------------
       [2026-10] 无辅助损失偏置均衡 (Loss-Free Balancing, arXiv:2408.15664)
       ----------------------------------------------------------------
       为什么 PPO 这条骨干需要它: **只靠辅助损失拉不平负载** —— 实测在同一批真实棋局
       状态上 `coef` 开到 10, MaxVio 仍恒为理论最大值 3.000、有效专家 1.00 (根因是辅助
       损失的梯度正比于饿死专家自己的门控概率 ≈0, 放大系数乘的仍是 0)。
       而把均衡的作用点换到"top-k 的 argmax 比较项"之后, 同一实验里 MaxVio 0.29~0.32、
       有效专家 4.00。机制与刻度坑见 `src/rl/ppo.h` 里同名成员的说明; 受控实验见
       `chinesechess/docs/moe_gate_experiment_2026_10.md` 的 [3b] 与 §8。

       这两个成员是"转发": agent 构造时把它们交给 `ppo` (见 ppomcts_agent.cpp 的构造
       函数) —— 与 SAC 那两个 MoE agent 暴露同名成员的**口径一致**, 于是"开均衡"这件事
       在四条骨干上是同一个写法, 不必记住谁在哪一层。
       **默认关**, 关着时与改动前逐位相同。
    */
    bool  lossFreeBias = false;
    float lossFreeBiasRate = 0.01f;
    /*
       门控结构的本地记录: 0 = 线性 (默认), >0 = MLP 门控的隐层宽度。
       真源是各 MoE 层自己的 `gateStruct/gateHidden`, 但这个数是"这一支到底是什么结构"
       的唯一可读证据 —— 没有它, "以为开了 MLP 门控其实没开"是完全静默的。
    */
    int gateMlpHidden = 0;
    /*
       开/关均衡 (见上面的说明)。**必须用这个 setter**, 不要只改 agent 上的成员:
       单一真源在 `ppo.moeLossFreeBias` 里, 只改一处会静默不生效。
    */
    void setLossFreeBias(bool on, float rate = 0.01f);

    /*
       ----------------------------------------------------------------
       [2026-10] 门控结构: 线性 (默认) / 三层 MLP  (与 SAC 那两支同一个接口)
       ----------------------------------------------------------------
       现状的门控是 `wg·x + bg` 然后 softmax —— 也就是**用 E 张超平面切状态空间**。
       三层版本是 `d_model -> hidden (tanh) -> E -> softmax`, 能表达"子力 且 位置 且
       被将军"这类组合判据 (实测路由纯度 +0.15~+0.31)。
       ⚠ 但它**不是负载均衡的手段**, 而且方向很可能相反: 同一份受控实验里 MLP 门控的
       负荷反而更偏 (MaxVio 0.30 -> 1.43~1.79、有效专家 3.9 -> 2.0~2.5), 端到端在 SAC
       支上"训练侧更均衡 (0.049->0.009) 而评测侧更偏 (0.264->0.598)"。所以正确用法是
       **MLP 门控 + 无辅助损失偏置均衡配对**: 前者负责"路由得更准", 后者负责"负载别塌"
       (见 chinesechess/docs/moe_gate_experiment_2026_10.md 的 §0/§7 与 chessboard.cpp 的同名常量)。

       ⚠⚠ **打开它会让旧权重文件作废**: 线性门控的 `wg` 是 (E, d_model), MLP 门控是
       `wg1(hidden,d_model) + wg2(E,hidden)` —— 形状不同, `Net::load` 的参数量守卫会
       **明确拒绝**, 也就是从随机初始化重练。`Node` 侧还会写一行 `#GATE:mlp:<hidden>`
       自描述标记, 所以"MLP 权重喂给线性网络"不会静默错位。
       ⚠ 必须在**任何前向之前**调用 (构造点之后立刻): 它会重建并重新初始化门控权重。
       `0` = 保持线性门控 (默认, 与改动前逐位相同)。
    */
    void enableMlpGate(int hidden);
    int  mlpGateHidden() const { return gateMlpHidden; }
    /*
       本实例的骨干 (构造时定, 之后不要改: 网络已经按它建好了)。
       公开是为了让自检面板与测试能读出来 —— 同一个类支撑两个界面 agent,
       面板上不写清骨干就会张冠李戴 (与 SACAZAgent 的 backbone 同理)。
    */
    RL::PPO::Backbone backbone = RL::PPO::Backbone::TbExperts;
    /* [2026-10] 两个专家级旋钮的"当前值" (只读诊断 + clone 时要带过去) */
    std::string seqPosKeyUsed = "1d";
    float expertDropoutUsed = 0.0f;
    /* [2026-12] 循环深度 (只对 Backbone::SeqLoop; 构造期量, 只读诊断) */
    int loopK = 0;

    /* Training statistics */
    int totalEpisodes;
    int totalWins[2];               /* [0]=red, [1]=black */
    /*
       [2026-10] **优化器更新次数** —— 决策收尾上报损失时的判据:
       `reportLearnedLoss` 只在它前进了才上报 (与 SAC 的 getLearnSteps 同名同口径,
       见 chessboard.h 的 reportLearnedLoss 模板)。它在三处 +1:
         * exploreAndTrain 的 learnSelfPlay (rollout 那条路径);
         * commitEpisode 的 learnFromReplay (自对弈/回放那条路径);
         * learnFromSearchStep / notifyGameResult 里的 learnFromReplay (决策样本这条路径)。
       全部发生在**持有 m_agentMutex 的决策/训练路径**里, 所以用普通 int 即可。
    */
    int learnSteps = 0;

    /* Online training trajectory */
    std::vector<RL::Step> m_onlineTrajectory;

    /* ----------------------------------------------------------------
     *  AlphaZero-style MCTS Node
     * ---------------------------------------------------------------- */
    struct AZNode {
        int parentID;                /* index of parent (-1 for root) */
        int parentAction;            /* action index that led to this node */
        Step step;                   /* the move that led to this node */

        /* ----------------------------------------------------------------
         *  B-5: 置换表的键与深度
         * ----------------------------------------------------------------
         *  hash  : 这个节点对应局面的 Zobrist 键 (`Chess::computeHash()`, 已含走棋方)。
         *          创建子节点时算一次 (32 次 XOR, 便宜), 用它把节点登记进置换表,
         *          下一次搜索同一个局面时就能**直接复用这棵子树**。
         *  depth : 相对**当前根**的深度 (根 = 0)。只用来决定"哪些节点进置换表"
         *          (浅层节点的统计更可信、复用价值也更高)。
         * ---------------------------------------------------------------- */
        unsigned long long hash;
        int depth;

        /* Tree statistics */
        int visitCount;
        double totalValue;           /* sum of value estimates */
        double prior;                /* PPO policy prior P(s,a) */

        /* Children */
        std::vector<int> childIDs;
        std::vector<int> untriedActionIndices; /* actions not yet expanded */
        std::vector<Step> untriedSteps;

        /* ----------------------------------------------------------------
         *  [2026-10 第五轮] ★Z1: 该节点的**策略先验缓存**
         * ----------------------------------------------------------------
         *  `priorActionIndices` / `priorValues` = 该节点**完整合法集**上的策略前向
         *  结果 (即 `ppo.actionMasked(parentState, 完整合法集, …)` 的输出),
         *  首次展开时算一次, 之后一直复用。`priorCached=false` 表示还没算过。
         *
         *  为什么可以缓存: 节点的局面与它的合法着法集在**节点被创建时**就固定了,
         *  而先验是"局面 + 完整合法集"的确定性函数 (稀疏 softmax 的归一化分母正是
         *  这个集合) ⇒ 同一个节点无论被展开多少次, 这一份输出都**逐位相同**。
         *  原来是每次展开都重算一遍 (一个节点有几个孩子就重算几次; 根节点在 1600
         *  模拟里被展开 ~40 次), 那是纯重复计算 —— 省下来的是**搜索吞吐**。
         *
         *  口径不变: 选中的动作与返回的 prior 与缓存前逐位相同 (见
         *  `pickUntriedByPrior` 里"按动作下标查表"的说明) ⇒ 这是**只省算力、
         *  不改行为**的一项。`azPriorCache=false` 可切回逐步重算做 A/B。
         *
         *  ⚠ 与树复用 (B-5) 的关系: 复用只在**同一局内**发生 (权重不变), 所以缓存的
         *  先验仍然有效; 跨局必然重开一棵树 (B-5 的接受条件), 缓存不会跨局残留。
         *  内存: 每节点约 (|合法集| × (4 + 4) + 24) B ≈ 350 B, 1600 节点约 0.5 MB/次决策。
         * ---------------------------------------------------------------- */
        std::vector<int>   priorActionIndices;
        std::vector<float> priorValues;
        bool priorCached;

        /* Current color at this node */
        int currentColor;

        AZNode()
            : parentID(-1), parentAction(-1), hash(0), depth(0),
              visitCount(0), totalValue(0.0), prior(0.0),
              priorCached(false),
              currentColor(Stone::COLOR_NONE) {}
        AZNode(int pid, int pa, const Step &st, float p, int color,
               unsigned long long h = 0, int d = 0)
            : parentID(pid), parentAction(pa), step(st), hash(h), depth(d),
              visitCount(0), totalValue(0.0), prior(p),
              priorCached(false),
              currentColor(color) {}

        double getQ() const {
            return visitCount > 0 ? totalValue / (double)visitCount : 0.0;
        }
    };

    std::vector<AZNode> nodes;

    /* ================================================================
     *  B-5: 置换表 + 子树复用 (2026-09)
     * ================================================================
     *  在这之前每 ply 都是 `nodes.clear()` —— 每一步都从零重搜。而搜索的绝大部分
     *  结果本来就是**可以留给下一步**的: 走子之后, 我们落子到达的那个局面正是上一棵
     *  树里的一个子节点 (自对弈里 100% 命中), 它的子节点、先验、访问计数、Q 估计
     *  全都还在。把它们丢掉等于每一步都白扔一次搜索。
     *
     *  这里做两件事:
     *   1. **置换表**: `hash -> 节点下标` 的映射 (键是 `Chess::computeHash()`, 已含
     *      走棋方)。子节点创建时登记, 下次搜索同一局面直接命中。
     *   2. **子树复用**: 命中之后把那个节点**当作新的根**, 它的子树与统计全部继续用
     *      (PUCT 从继承来的访问计数/Q 上继续, 而不是从 0 开始)。
     *
     *  为什么安全 (以及哪些地方是刻意的取舍):
     *   * **同一局内**复用: 网络权重在一局里不变, 先验仍然有效。
     *   * **跨局必须失效**: 命中只有在"从上一棵树的根往下 ≤ 2 步可达"时才接受
     *     (自对弈里"我们的着法子节点"= 1 步、"对手的应着"= 2 步)。于是上一局的节点
     *     ——包括每个新对局都会遇到的初始局面——**必然不可达 ⇒ 新开一棵树**,
     *     不会把上一局的访问计数带进新一局。另外 `trainSelfPlay` / `warmupFromCurrent`
     *     在每局开头显式 `resetSearchTree()`, `loadModel()` 也会重置 (换了权重就作废)。
     *   * **重复局面/60 回合**: Zobrist 键只看棋子位置与走棋方, 不含 halfMoveClock 与
     *     历史。树内本来就不做终局判定 (叶子用 critic 估值), 所以这与既有口径一致;
     *     真正判和仍由 `Chess::getResult()` 在 rollout/自对弈那一层负责。
     *   * **策略目标会变** (这是一处**行为变化**, 不是等价优化): 自对弈的策略目标
     *     π ∝ 根节点访问计数, 而复用之后这些计数**跨 ply 累积** (AlphaZero 的标准做法,
     *     如 ELF/Leela)。所以等模拟数下的目标分布更尖。要关掉整个机制就用
     *     `treeReuse = false` 做 A/B。
     *   * 内存: 复用让同一局里的树**越滚越大** (这正是收益来源), 所以有 `treeNodeCap`
     *     兜底 —— 超了就把整棵树和置换表一起丢掉重来。
     * ================================================================ */
    bool treeReuse = true;
    std::size_t treeNodeCap = 50000;   /* 节点数上限 (超过就整棵重来) */
    int ttMaxDepth = 12;               /* 只把深度 ≤ 它的节点登记进置换表 */

    /* ================================================================
     *  训练对手池 (混合对局) —— 见下面 训练对手池 一节的完整说明 (2026-10 第四轮)
     * ================================================================
     *  全空 (默认) = 纯自对弈, 行为与改动前逐位相同。对手实例**绑定在本 agent 的
     *  `chess` 上** —— 与 bench_agent_arena 的"所有 agent 必须绑定同一个棋盘"
     *  是同一条纪律 (各持一个棋盘的后果是"第二个走子的那一方永远被判非法走子")。
     *
     *  ⚠ `TrainOpponent` / `OpponentUse` 必须在**成员声明之前**定义 (C++ 里成员的类型
     *  要先可见), 所以这两个小结构放在这里而不是与那几个方法挨着。
     * ================================================================ */
    struct TrainOpponent
    {
        std::string name;            /* "MCTS" / "AB-L1" … (读数与日志用) */
        float weight = 0.0f;         /* 采样概率 (和为 1) */
        int abDepth = 0;             /* 0 = MCTS; >0 = ABAgent 的深度 */
        /*
           [2026-12-20 R7] **初始权重**: 池子刚建好（配置口径归一化后）那一刻的权重。
           为什么不记它不行: 打开 PFSP 之后 `weight` 每 N 局就被重排一次，报告里那一列
           是**归一化后的当前份额** ⇒ 读者会把它当成"我配的 50/12.5x4"，于是
           "PFSP 到底把谁压下去了"只能靠猜。有 initialWeight 才能把两列并排看。
        */
        float initialWeight = 0.0f;
        std::shared_ptr<AgentBase> agent;   /* 绑定在**本 agent 的棋盘**上 */
        int games = 0;               /* 被抽中的局数 */
        int plies = 0;               /* 它真的走了多少手 */
        int unmatched = 0;           /* 着法非法/问不到而回退给学习方的次数 */
        /*
           [2026-10 第六轮] PFSP 的强度统计: 学习方对这一档的得分 ×2
           (胜 2 / 和 1 / 负 0)。整数累加 —— 用 float 累加会让"同一 seed 两次跑"
           在长会话里漂开一位, 而本工程的复现口径是逐行相同。
        */
        int score2 = 0;
    };
    struct OpponentUse
    {
        std::string name;
        float weight = 0.0f;
        /* [2026-12-20 R7] 池子建好那一刻的权重 (PFSP 重排之前的配置口径)；
           与 `weight` 并排印出来,"PFSP 把谁压下去/抬起来"才读得出来。 */
        float initialWeight = 0.0f;
        int games = 0;
        int plies = 0;
        int unmatched = 0;
        int score2 = 0;
        /* 学习方对这一档的得分率 (含拉普拉斯先验, 0 局 = 0.5), 见 RL::MixedPool::StrengthStat */
        float scoreRate = 0.5f;
    };
    std::vector<TrainOpponent> m_opponents;
    bool m_mixedOpponents = false;
    float m_mctsShare = 0.5f;
    int m_mctsIterations = 800;
    int m_oppGames = 0;
    /*
       学习方**真正进了轨迹**的手数 (混合对局里用来核对"对手的手不进样本"这条边界:
       对手走的手只推进局面, 不计进这里)。纯自对弈时它 == "学习方走的手数"。
    */
    int m_learnerPlies = 0;
    /*
       [2026-10 第六轮] **可复现性**: 混合对手里的 MCTS 与 `MCTS` 自己的 rollout 都走
       `std::rand()`, 而它是 `std::srand(time(nullptr))` 播种的 (`mcts.cpp:67`、
       本文件构造处) ⇒ 同一条命令两次跑出**不同的对局**, 进而 PFSP 的权重也不同。
       非零 = 每局用 `plainRngSeed + 7919*(局号+1)` 显式播种 (语义与
       `bench_agent_arena --seed-mcts-rng` 完全相同)。0 = 不播种 (默认, 与改动前逐位相同)。
       ⚠ 只影响 `std::rand()`; 学习方自己的搜索走 `RL::Random` (由 setSeed 控制)。
    */
    unsigned plainRngSeed = 0;
    unsigned m_plainRngEpisode = 0;

    /* ================================================================
     *  [2026-10 第六轮] 训练侧防漂移的三个旋钮（**全部默认关**）
     * ================================================================
     *  背景（`chinesechess/docs/moe_gate_experiment_2026_10.md` §12 与第六轮的诊断）：
     *  弱对手能把训练拖慢、把价值基线抬高，而"实力是否下降"在本工程**从来没有
     *  被测出过**（`bench_agent_arena` 等时对局全是和棋）。所以这三项都不是
     *  "更强的训练法"，而是**降低漂移概率**的手段；每一项都独立可测、可单独回退。
     *
     *  1. `pfspEnabled` —— 混合对手池从"均匀分布"改成"前沿采样"：
     *     `w_i ∝ (1 - 得分率_i)^eta`，MCTS 份额不低于 `pfspMctsFloor`，
     *     每一档不低于 `pfspMinShare`。理由与地板的作用见
     *     `rl/mixed_opponents.hpp` 的 `pfspWeights` 说明。
     *     关 = 与"均匀分布采样"那条既有口径**逐位相同**（不画随机数、不改权重）。
     *  2. `sampleFilterTop1Share` / `sampleFilterValueAbs` —— 入池前的**样本过滤**：
     *     π 目标的最大份额超过 `top1Share`（已决定的局面，CE 梯度信息量≈0），
     *     或 |折现回报| 超过 `valueAbs`（一边倒）的样本**不入池**。
     *     0 = 不过滤（默认，与改动前逐位相同）。先量再加：`keptSamples/filteredSamples`
     *     两个计数器就是"这一批里有多少已决定局面"的读数。
     *  3. `valueMixSearch` —— 终局价值目标与**搜索根的 Q** 混合：
     *     `target = (1-β)·终局回报 + β·Q_root`，β = `valueMixSearch`（0 = 纯终局）。
     *     动机：终局结果是所有学习信号里**最依赖对手强弱**的那一个（对弱手多半是
     *     "赢"），而搜索根 Q 与对手无关。单位是同一个（critic 学的就是塑形后的值，
     *     根 Q 也是塑形后的值），但这一项是本轮**证据最弱**的一条，默认关，
     *     且只在"最后搜索的根与最后走子方是同一边"时生效（否则符号会反）。
     */
    bool pfspEnabled = false;
    float pfspEta = 2.0f;
    float pfspMctsFloor = 0.5f;
    float pfspMinShare = 0.05f;
    int pfspRefreshGames = 1;         /* 每 N 局重排一次 (<=0 当 1) */
    int m_pfspGamesSinceRefresh = 0;  /* 距上次重排又下了几局 (成员: 跨 trainSelfPlay 调用累计) */

    float sampleFilterTop1Share = 0.0f;
    float sampleFilterValueAbs = 0.0f;

    float valueMixSearch = 0.0f;

    /* 入池计数的**分母**（没有它们，"过滤掉多少"只能靠猜） */
    long long keptSamples = 0;
    long long filteredSamples = 0;
    /*
       [2026-10 第六轮] π 目标 top-1 份额的**分布**（5 档直方图 + 均值）。
       为什么必须有它: 样本过滤的阈值不能拍脑袋 —— 第一轮实测（8 sims）里
       `--filter-top1=0.9` 过滤率是 **0.0%**，说明那个模拟预算下 π 根本不尖。
       先看这份分布，再决定阈值要放多高（或换到多少 sims）。
       代价: 每个样本一次 `|合法集|` 的循环（几十次浮点加法），相对一次前向可忽略。
    */
    long long keptShareBins[5] = {0, 0, 0, 0, 0};   /* <=0.2 / <=0.4 / <=0.6 / <=0.8 / >0.8 */
    double keptTop1ShareSum = 0.0;
    long long keptShareCount = 0;

    /* ================================================================
     *  根节点 Dirichlet 噪声 (AlphaZero 的探索机制, 2026-09 补)
     * ================================================================
     *  为什么必须有它: 这套搜索的"扩展开关"是**确定性**的 (按先验挑最大的未展开着法),
     *  而象棋终局判罚又让和棋极多。没有根噪声时, 自对弈的多样性只剩"按访问分布采样"
     *  这一条 —— 而访问分布本身还是被同一份先验决定的。于是低先验的着法 (典型是吃子)
     *  可能**整局都不会被模拟一次**, 搜索永远拿不到它的 Q, 网络也就永远学不到它
     *  (这正是"越训越窄 / 开局塌成一条线"的直接机制之一)。
     *
     *  做法 (标准 AlphaZero): 只在**自对弈取数据**时把根先验改成
     *      P' = (1-eps)·P + eps·Dir(alpha)
     *  并按手数把 eps 线性退火到 0 (开局探索、残局收敛)。
     *  **评测 / 对局一律不开** (selectMove 走 withRootNoise=false) —— 否则量出来的棋力
     *  会被探索噪声污染, 而且改动前后不可比。
     *
     *  取值: alpha 与合法着法数有关, 象棋中局约 40 个候选, 取 0.4 (既不至于退化成
     *  均匀分布、也不会全压在一两个着法上); eps=0.25 是 AlphaZero 的常用值;
     *  只在前 rootNoiseMoves 手加 (之后 eps 退到 0 自动关闭)。
     * ================================================================ */
    bool rootNoise = true;
    float rootNoiseAlpha = 0.4f;
    float rootNoiseEps = 0.25f;
    int rootNoiseMoves = 30;           /* 只在前 N 手加噪声 (之后自动关闭) */
    /*
       评测路径 (selectMove) 是否也加根噪声。**默认 false**, 打开只为做诊断 A/B:
       诊断矩阵里的"Dirichlet 有效性"就是"关掉 η 重跑同一个根, 比较吃子着的访问数变化"
       —— 加了噪声吃子 N 从 0 涨起来 = 噪声在救命; 加了也没用 = leaf Q 把吃子压得太死,
       回去修 value。生产路径 (对局/评测) 必须保持 false, 否则量出来的棋力掺了探索噪声。
    */
    bool evalRootNoise = false;
    /* 根先验的"加噪后"版本 (按动作下标索引); 只在 m_rootNoiseActive 时被采用 */
    std::vector<float> m_rootPriorNoised;
    bool m_rootNoiseActive = false;
    int m_plyInGame = 0;               /* 本局已搜索过的手数 (噪声退火用; resetSearchTree 归零) */

    /* 新一局 / 换权重: 清空树与置换表 (计数器一并归零, 便于诊断) */
    void resetSearchTree();
    /* 当前根在 `nodes` 里的下标 (-1 = 还没有树) */
    int currentRoot() const { return m_rootID; }
    /* 只读诊断: 置换表命中次数 / 共创建过多少节点 / 置换表条目数 */
    long long ttReuseHits() const { return m_reuseHits; }
    long long ttNodesCreated() const { return m_nodesCreated; }
    std::size_t ttSize() const { return m_tt.size(); }

    /*
     *  取"当前局面的根": 置换表命中且**从上一棵树的根 ≤ maxDepth 步可达**时复用那个
     *  节点 (连同它的子树与统计), 否则新建一个根。三个搜索入口统一走它。
     *  `color` 必须等于棋盘当前的走棋方 (规范视角与哈希都依赖它)。
     *
     *  withRootNoise (2026-09): 是否给本局的根先验加 Dirichlet 噪声。**只有自对弈取
     *  数据那条路传 true**; 评测与对局保持默认 false (见上面 rootNoise 的说明)。
     *  为 true 时每次取根都会把 m_plyInGame +1, 作为噪声退火的手数。
     */
    int acquireRoot(int color, bool withRootNoise = false);

    /*
     *  给根节点的先验加 Dirichlet 噪声 (只在 withRootNoise=true 的取根路径里调用)。
     *  把"加噪后的完整合法集先验"写进 m_rootPriorNoised 并置 m_rootNoiseActive,
     *  pickUntriedByPrior 在根节点上改用它 (于是 U 项与存进孩子的 prior 都是加噪的)。
     */
    void applyRootNoise(int rootID, int color, int ply);

    /* targetID 是否在 fromID 的子树里、且在 maxDepth 层以内 (只向下走 childIDs) */
    bool reachableWithin(int fromID, int targetID, int maxDepth) const;

    /* 置换表本体与计数器 (全部是搜索状态, 不参与任何对外语义) */
    std::unordered_map<unsigned long long, int> m_tt;   /* 局面键 -> 节点下标 */
    int m_rootID = -1;                                  /* 当前根 (-1 = 无树) */
    long long m_reuseHits = 0;                          /* 复用命中次数 */
    long long m_nodesCreated = 0;                       /* 本轮共创建多少节点 */

    /* ----------------------------------------------------------------
     *  Encoding / Action Helpers
     * ---------------------------------------------------------------- */

    /* 棋盘绝对格子索引 (10x9) */
    static int cellOf(const Pos &p) { return p.x * 9 + p.y; }

    /*
       规范视角下的格子索引: 轮到黑方时上下镜像 (x -> 9-x)。
       状态平面与动作索引都用它, 两者必须一致 —— 否则先验/策略会串帧。
    */
    static int canonicalCell(const Pos &p, int color)
    {
        const int x = (color == Stone::COLOR_BLACK) ? (9 - p.x) : p.x;
        return x * 9 + p.y;
    }

    /* 用棋盘当前的 sideToMove 作为视角 (rolloutFromCurrent 会先把它设成 color) */
    void encodeState(RL::Tensor &state);
    /* 显式指定视角 */
    void encodeStateFor(int color, RL::Tensor &state);

    void getLegalActions(int color,
                         std::vector<Step*> &steps,
                         std::vector<int> &actionIndices,
                         RL::Tensor &actionMask);
    /* [2026-11 O21] 同上但**不产出 8100 维掩码** —— 搜索展开路径专用 (掩码在那里没有读者),
       省掉每次展开一次的分配 + 两遍清零 + 填 1 (1600 模拟 ≈ 200 MB 纯 memset)。 */
    void getLegalActionsBare(int color,
                             std::vector<Step*> &steps,
                             std::vector<int> &actionIndices);
    /*
       Step -> 动作索引 (双射, 无碰撞; 必须在 color 的规范视角下算)。

       **const**: 它是它两个实参的纯函数 (只读 s 的坐标, 再走静态的 canonicalCell),
       不读也不写任何成员。标上 const 是为了让 selfCheckReport() 这个 const 只读
       自检能**直接调生产路径这一份公式**验证"双射" —— 在自检里重抄一遍公式等于
       验证了个假的 (旧 DQN 的 probe 就是这么干的, 见 dqnmcts_agent.cpp 里那段
       "改一处必须改两处"的注释)。
    */
    int stepToActionIdx(const Step &s, int color) const;
    float computeReward(const Step &s, int color);

    /*
       [④] 学习口径的奖励: 界面奖励曲线取这一份 (材质 x0.1 + 每步代价 + 势能塑形),
       终局用基类默认的 ±1 (本 agent 的终局值就是 outcomeForMover, 见 2272/2641 行)。
    */
    bool hasLearningReward() const override { return true; }
    float learningStepReward(const Step &s, int color) override
    {
        return computeReward(s, color);
    }
    std::string rewardCaliperName() const override { return std::string("学习口径"); }

    /* ----------------------------------------------------------------
     *  势能塑形 (PBRS, Phase 2): 把"棋盘局面价值评估"接进训练信号
     * ----------------------------------------------------------------
     *  Φ(局面) = tanh(走子方视角的 Chess::evaluate() / SCALE) ∈ (-1,1),
     *  每步奖励加 Φ(s_i) + γ·Φ(s_{i+1})。推导与"不改变最优策略"的验证写在
     *  stone.h 的 potentialReward()/shapedStepReward() 上面。
     *
     *  evaluate() 是**黑方视角** (正 = 黑好), 而 Φ 要的是**走子方视角**,
     *  所以轮到红方时取负。这个换算与 encodeState 的规范视角是同一件事的两面。
     * ---------------------------------------------------------------- */
    float potentialOf(int colorToMove);

    /*
     *  [2026-10 第五轮] R-2 用的帮手: 某一方**非将**棋子的价值合计。
     *  口径与 `ChessState::materialPhase` 一致 (跳过将 —— 它的价值就是"被吃"= 终局),
     *  子力价值取自 `Stone::value` (与 `computeReward` 里 `victim->value` 同一份)。
     */
    double materialOfColor(int color);

    /*
     *  把势能塑形**原地**写进轨迹每一手的 reward:
     *      reward_i <- reward_i + Φ(s_i) + γ·Φ(s_{i+1})
     *  (推导见 stone.h 的 shapedStepReward())。之后 learnSelfPlay / commitEpisode
     *  正常算折现回报即可, RL 内核不需要知道"势能"这件事 —— 依赖方向保持
     *  "agent 依赖 RL 内核", 不是反过来。
     *
     *  **只能对同一条轨迹调用一次**: 它原地累加, 重复调用会把塑形项叠加两次。
     */
    void applyPotentialShaping(std::vector<RL::Step> &trajectory) const;

    /* 边界项用的"最后一步落子后"的势能 (已乘 α; 塑形关闭或 α=0 时为 0) */
    float finalPhiScaled(const std::vector<RL::Step> &trajectory) const;

    /*
     *  势能塑形总开关 (默认开)。留它出来**只为做 A/B 消融**: 关掉之后 Φ 恒为 0,
     *  价值目标就退回到"自举 + 材质"这条基线, 于是"塑形到底有没有用"能被量出来
     *  (见 chinesechess/docs/training_optimization.md 的验证一节)。
     *  做成**成员**而不是全局静态: 多线程分身训练的每个 worker 都要能各带一份设置,
     *  用全局变量会变成数据竞争。
     */
    bool potentialShaping = true;

    /*
     *  势能强度 α: 实际加进奖励的是 `α · (Φ(s_i) + γ·Φ(s_{i+1}))`。
     *
     *  留它出来是为了**退火**与 A/B: 因为 α·Φ 仍然是**状态函数**, 所以**任何 α 都
     *  保持策略不变性** (见 stone.h 的推导), 于是"先弱塑形后强塑形"可以连续过渡 ——
     *  比"先只给材质、再换 PST、最后切纯终端"那种三段硬切稳得多 (换奖励函数会让
     *  已经拟合好的价值函数瞬间失效)。
     *  α = 0 就是"无塑形"的对照。
     */
    float shapingAlpha = 1.0f;

    /*
     *  材质奖励是否由**显式奖励**承担 (默认 true = 当前口径)。
     *
     *  PBRS 的不变性只覆盖**势能那一半**; 显式材质项是不受保护的额外稠密奖励, 它
     *  会实打实地把策略推向"吃子优先"。而 Φ = tanh(evaluatePositional/2) 里**也含
     *  材质** —— 两处都给就是重复计账: 一次吃子既拿显式奖励、又拿势能差。
     *  标准做法是二选一 (Ng et al. 1999: 中间奖励只留势能差)。
     *  置 false 即为那个对照: 显式奖励只留每步代价, 材质完全交给 Φ。
     */
    bool materialRewardEnabled = true;

    /*
     * ====================================================================
     *  [2026-10 第五轮] R-2: 混合对手池下的**材质回报补齐** (默认 false)
     * ====================================================================
     *  问题 (读代码可见): 混合对局里**只有学习方自己的手进轨迹**
     *  (`trainSelfPlay` 里对手那一支只 `moveForward`、不记样本), 而显式材质项是按
     *  "**我这手**吃了什么"给的 (`computeReward` → `stepReward`) —— **被吃没有任何
     *  即时惩罚**。纯自对弈里这没问题 (对手那一手也在轨迹里, 经 negamax 号翻转后
     *  等价于我方的 −0.1v, 两边平衡), 但换成真对手之后这一项直接消失:
     *
     *      学习方轨迹的稠密回报 **系统性偏高** (缺了"对手吃我的子"那一项),
     *      而 V 正是 MCTS 的叶子估值 ⇒ 搜索会**低估对手的威胁**。
     *
     *  这条偏差不在混合池那一轮的账里 (`chinesechess/docs/mixed_opponent_training_2026_10.md`
     *  §2.1 只讨论了"off-policy 却打着 on-policy 标签"的策略面问题)。
     *
     *  置 true 时的口径 (区间一致): 对手走完那一手之后, 把**学习方材质的变化**
     *  `REWARD_MATERIAL_COEF × (我的材质_后 − 我的材质_前)` 折进学习方上一手的奖励,
     *  并把上一手的势能 Φ **重测到"对手应完"之后的局面** —— 于是
     *  "奖励"与"势能"覆盖的是同一个区间 (两次学习方决策之间), 自举与 telescoping
     *  的配对关系也保持一致。
     *
     *  ⚠ 只在**混合对局**这一支有对手; 纯自对弈 (每一手都是学习方) 不受影响,
     *  所以开它不会改变"纯自对弈"的读数。默认 false = 与改动前逐位相同 (A/B 的对照臂)。
     */
    bool mixedOpponentMaterialDelta = false;

    /*
     * ====================================================================
     *  [2026-11 用户口径] **贪婪杀敌 (greedy kill) 奖励口径** —— 界面那一支
     *  `AGENT_PPOMCTS_MLP_KILL` 的默认口径, 由 `ChessBoard::applyGreedyKillProfile` 设置
     * ====================================================================
     *  用户: "增加新的 PPO + MOE + MLP agent 实现贪婪杀敌策略, 强调多吃对方棋子优先,
     *        弱化短期杀将能力"。
     *
     *  这是一个**故意不追求棋力**的一支: 它把"吃子"抬到比"赢"更值钱, 把"杀将"压到
     *  接近噪声。它存在的意义与工程里其它对照臂一样 —— 把"吃子驱动 vs 胜负驱动"这条
     *  轴单独拎出来量 (同一骨干 `Backbone::MlpExperts`、同一套搜索/训练, 只换奖励)。
     *
     *  ⚠ **默认全关**: `greedyKill=false` 时下面五个数一个都不读 ⇒ 与改动前逐位相同
     *    (mlp / mlp-cot / 其余 9 支 PPO 骨干的历史读数保持可比)。这也是本工程的纪律:
     *    新机制只能由**界面那一层**显式打开, 类默认必须是老口径。
     *
     *  四条机制各管一件事, 一起读才对得上下面那句"吃子优先" (第 (4)(5) 条是
     *  [2026-11 调优] 补的: 没有它们, (1)(2)(3) 的"吃子优先"根本没有稠密信号可用):
     *
     *   (1) `greedyMaterialCoef` 替换 `stone.h` 的 `REWARD_MATERIAL_COEF` (0.1):
     *       取 **0.2** ⇒ 車 0.10 / 馬炮 0.06 / 仕相 0.04 / 兵 0.02 (单位 = `Stone::value`)。
     *       一方全部非将子力 = 3.5, 所以"吃光对方"= 0.70 (默认口径下是 0.35)。
     *   (2) `greedyCaptureBonus` 每吃一个子**再加**一个定额 (**0.03**): "多吃"要按**个数**
     *       记账, 否则"吃两个兵"与"吃一个馬"在奖励上可能倒挂, 而策略会学成"只挑大的吃一次"。
     *       加上它之后: 車 0.13 / 馬炮 0.09 / 仕相 0.07 / 兵 0.05, 一方 15 子吃光 = 1.15。
     *   (3) `greedyTerminalScale` 把终局 ±1 缩到 **0.15**: 吃車 (0.13) ≈ 0.87 个赢盘,
     *       吃車+吃馬 (0.22) 已是 1.5 个赢盘 —— 这就是"弱化短期杀将"的**主杠杆**:
     *       价值头 V 的目标被压低之后, MCTS 的叶子估值不再为"三手内将死"支付溢价,
     *       搜索也就不再把模拟花在杀棋路线上。材质/终局之比从默认的 0.35 抬到 7.67
     *       (**22 倍**), 这是本支唯一真正要动的东西。
     *   (4) `greedyPosWeight` 是势能 Φ 里"位置/将安全"那一份的权重。
     *       ⚠ **[2026-11 调优] 它必须是 1.0, 第一版设成 0 是个 bug**: 设成 0 之后
     *       `Φ = tanh(材质差/2)` 在两次吃子之间是**常数** ⇒ ΔΦ≡0 ⇒ 占九成的安静着法
     *       **一点信号都没有**, 与"把奖励稠密化"正好相反。实测 (probe_kill_reward [C],
     *       只走不吃子的着法逐手读 Φ):
     *           位置权重 0 → 安静着法 |ΔΦ|>1e-3 占 0.0%, |target|>0.1 占 0.0%
     *           位置权重 1 → 100.0% / 53.9%
     *       即 `evaluatePositional()` 里的空间/机动性/将安全/士象完整度是 Φ **唯一逐手
     *       变化**的来源 (材质与终局天生稀疏)。**它仍是状态函数** ⇒ PBRS 的"不改变最优
     *       策略"不变性依然成立, 所以保留它既稠密化了信号, 又不改最优解。
     *       完整的口径表与读数见 `chinesechess/docs/kill_reward_densification_2026_11.md`。
     *   (5) `greedyShapingAlpha` (**α = 2.0**) 把稠密那一部分放大一倍 —— 这是"放大奖励
     *       信号"的旋钮。α·Φ 仍是状态函数 ⇒ 对任何 α 都不改最优策略, 所以可以放心扫。
     *       实测: α=1 → |target|>0.1 占 53.9% / σ 0.144; α=2 → 83.3% / σ 0.403
     *       (默认口径是 67.2% / 0.180)。
     *
     *  ⚠ 量级约束 (这四个数**不能**随手放大): critic 头是 `Tanh(h) -> Linear(1)`
     *    (**输出不封顶**, 所以不是结构限制), 但工程实测过"叶子价值越大越有害"的剂量
     *    曲线 (`chinesechess/docs/agent_optimization_plan_2026_11.md` §7)。本口径把 `max|target|`
     *    控制在 **0.87** (默认口径 0.46); α=3 会到 1.41 并进入那条剂量区 ——
     *    所以 α=3 是下一轮该用**配对局**验证的臂, 不是现在就该写进默认值的数。
     *
     *  ⚠ 与 `materialRewardEnabled` 的关系: 贪婪口径下**显式材质项与材质势能同时开**,
     *    这在默认口径下是刻意的重复计账 (见 `materialRewardEnabled` 的说明: 显式材质
     *    不受 PBRS 不变性保护, 会把策略推向吃子优先) —— 而"推向吃子优先"**正是本支
     *    的规格**。要量"势能那一半有多少功劳", 把 `materialRewardEnabled` 置 false
     *    就是那个对照臂 (此时一股棋只剩 Φ 的 0.14 量级跳变)。
     *
     *  ⚠ 终局缩放**同时作用于截断局的自举值** (`bootstrapOutcome()` 返回的 ±V):
     *    两边都是"未来会怎样"的度量, 一起缩才与"终局不值钱"这个规格自洽。
     */
    bool  greedyKill          = false;
    /* 四个数的**出厂值**与 `ChessBoard::KILL_*` 逐字相同 —— 界面路径由
       `applyGreedyKillProfile` 覆盖写; 这里是"自己 new 一个 agent 再打开开关"时拿到的口径
       (bench / 单测走那条路)。两处若漂开, 面板读数与 bench 读数就没法互相对照。 */
    float greedyMaterialCoef  = 0.2f;
    float greedyCaptureBonus  = 0.03f;
    float greedyTerminalScale = 0.15f;
    float greedyPosWeight     = 1.0f;
    /*
     *  **稠密信号的放大器** (α): 贪婪口径下势能强度的**独立旋钮**。
     *
     *  为什么贪婪口径需要自己的 α (而不是复用 `shapingAlpha`): 界面上"这一支用哪一套口径"
     *  必须**一个开关说清**。若 α 还从 `shapingAlpha` 取, 那就变成"两个地方都要设对",
     *  而漏设的表现只是"信号小一倍" —— 面板与测试都看不出来 (本工程反复栽的那类)。
     *  ⇒ `greedyKill=true` 时, 势能强度一律取这里; `shapingAlpha` 那一档 A/B 只在
     *    非贪婪 agent 上生效 (两者不会同时被读)。
     *
     *  为什么是 2.0 (实测, 见 test/probe_kill_reward_main.cpp 与
     *  chinesechess/docs/kill_reward_densification_2026_11.md):
     *      α=1: |target|>0.1 占 53.9%, 目标 σ=0.144, 相对 MSE 0.98
     *      α=2: |target|>0.1 占 83.3%, 目标 σ=0.403, 相对 MSE 0.83  ← 选它
     *  即 α=2 同时提高稠密度与幅值, 而且 critic 的**尺度无关**拟合误差还更低。
     *  ⚠ α·Φ 仍是状态函数 ⇒ PBRS 的"不改变最优策略"不变性对任何 α 成立 (见 stone.h),
     *    所以这个旋钮只改"信号有多强", 不改"最优解在哪"。这也意味着它可以安全地扫。
     */
    float greedyShapingAlpha  = 2.0f;

    /*
     * ====================================================================
     *  [2026-11] **防黑客** (reward hacking) 的两个旋钮 —— 默认全关 (= 逐位不变)
     * ====================================================================
     *  用户口径 (第二版方案 §三): "必须配合衰减和潜在奖赏等价, 防止 agent 学会贪吃子、
     *  刷将军的黑客行为"。本工程**已经有**潜在奖赏等价 (PBRS, 见 stone.h) 和"不吃子
     *  只有每步代价"这两道防线; 这里补的是另外两道:
     *
     *  (1) **塑形衰减** `shapingDecayEpisodes` / `shapingAlphaTo`
     *      α 随训练进度从"当前值"线性降到 `shapingAlphaTo`。这是**放大得以安全**的关键:
     *      前期把稠密信号放大 (α=2) 让 critic 先学到东西, 后期退回默认口径 (α=1)
     *      让"真正的目标"接管 —— 否则 agent 会长期优化塑形项而不是赢棋。
     *      ⚠ 退火**终点不要给 0**: α=0 等于把稠密信号整个关掉 (安静着法零信号, 见
     *        chinesechess/docs/kill_reward_densification_2026_11.md 的实测)。退到 1.0 就够。
     *      ⚠ 退火让 α 变成**非平稳**的, 于是 critic 要追一个移动的尺度 —— 工程里
     *        `shapingAlpha` 的注释本来就写了"留它出来是为了退火", 所以这是**被设计
     *        允许**的用法, 但退火窗口不能短于 critic 的跟随速度 (经验值: 数百局以上)。
     *
     *  (2) **和棋惩罚** `drawRewardFraction`
     *      和棋的终局值 = `drawRewardFraction * terminalRewardScale()`。
     *      ⚠ 为什么按**终局量级**的**比例**给, 而不是写死 −0.1:
     *        写死 −0.1 会与 `greedyTerminalScale` (0.15) 打架 —— 那时"输"是 −0.15、
     *        "和"是 −0.10, 两者只差 0.05, agent 会**拿和棋去换赌博**. 本工程实测过
     *        这类事故的形状: "14 个和棋换成 14 个输局" (C3 候选带宽那一轮)。
     *        按比例给 (fraction=−0.1 ⇒ 和棋 = 输的 10%) 无论终局怎么缩放, 序与间距都
     *        不会坏。默认 0.0 = 和棋仍然是 0 = 与改动前逐位相同。
     *  ⚠ 两个旋钮都**不进权重文件** (它们是训练口径), 所以"存盘/读盘看不出来"——
     *    这正是必须让面板能读到它们的原因 (见 selfCheckReport 的"防黑客"一节)。
     */
    int   shapingDecayEpisodes = 0;    /* >0 才生效: 在这么多局内线性退火 */
    float shapingAlphaTo       = 1.0f; /* 退火终点 (建议 1.0, 不要 0) */
    float drawRewardFraction   = 0.0f; /* 和棋终局值 = fraction × terminalRewardScale() */

    /*
     *  终局值的缩放系数 (单一写法): 贪婪口径下 = `greedyTerminalScale`, 否则 1.0。
     *  三条终局通道 (`commitEpisode` 的 finalOutcome、`endOnline`、`exploreAndTrain` 的
     *  finalOutcome) 都读它 —— 各写一遍的话, "某一条通道没缩"这种错**不会报错**,
     *  只会让"终局到底值多少钱"在几条路径上不同。
     */
    float terminalRewardScale() const
    {
        return greedyKill ? greedyTerminalScale : 1.0f;
    }

    /*
     *  势能强度 α 的**实际取值** (单一写法): 贪婪口径用 `greedyShapingAlpha`, 否则用
     *  `shapingAlpha`; 若开了**塑形衰减** (`shapingDecayEpisodes > 0`), 再按已练局数
     *  从该值线性退火到 `shapingAlphaTo`。
     *
     *  势能相关的四处 (finalPhiScaled / applyPotentialShaping / learnFromSearchStep /
     *  自检面板) 全部读它 —— 见 `greedyShapingAlpha` 的说明: "这一支用哪一套口径"
     *  只能有一个开关, 否则就是"漏设一处、信号小一半且看不出来"。
     *  ⚠ 退火按 `totalEpisodes` 算 (每提交一局 +1), 所以它是**训练进度**的函数, 不是
     *    "调用次数"的函数 —— 后者会让"一局里调两次"的两条路径退火速度不同。
     */
    float shapingAlphaEffective() const
    {
        const float base = greedyKill ? greedyShapingAlpha : shapingAlpha;
        if (shapingDecayEpisodes <= 0) {
            return base;   /* 默认: 不退火, 与改动前逐位相同 */
        }
        float t = (float)totalEpisodes / (float)shapingDecayEpisodes;
        if (!(t > 0.0f)) { t = 0.0f; }   /* 同时挡住 NaN */
        if (t > 1.0f) { t = 1.0f; }
        return base + (shapingAlphaTo - base) * t;
    }

    /* 和棋的终局值 (按终局量级的**比例**给, 见 `drawRewardFraction` 的说明) */
    float drawTerminalValue() const
    {
        return drawRewardFraction * terminalRewardScale();
    }

    /*
     *  ================================================================
     *   [2026-12-18 §T3] 终局值的两种"稠密化" (参考麻将 agent Tjong 的 fan backward)
     *     fanBackwardScale : 番数加权 —— 赢的价值随"赢得有多彻底"缩放
     *     drawDenseScale   : 和棋稠密化 —— 和棋不再是 0, 而是"落子后局面谁更好"
     *  ================================================================
     *
     *  为什么需要 (本仓库的实测处境, 不是论文里的动机):
     *    * 训练局里**判和占大头** (rl/ppo.h 记 87%); 和棋的终局值恒为 0 ⇒ 那一大批
     *      样本的 MC 目标是 0, critic 只能学到一个常数, 策略项也没法区分
     *      "我优势但没赢下来"与"我劣势但守和了" —— 这正是 `drawRewardFraction`
     *      (整体惩罚和棋) 之外**缺的另一半**: 后者只说"和棋不好", 不说"哪一种和棋"。
     *    * 赢局的终局值恒为 +1 ⇒ "二十回合前就赢定的碾压"与"对手送将的侥幸"
     *      在价值目标上**一模一样**, 而 PPO 的优势估计完全依赖这个差别。
     *
     *  两者用的都是**同一个**量, 也必须是同一个 (否则两处口径会漂):
     *      scoreLastMover = −Φ(s_end+1) = −trajectory.back().potential
     *    它在 (−1,1) 内, 是"要走下一步的那一方(对手)"的势能取负 ⇒ **最后一步走子方**
     *    对落子后局面的价值判断, 与 `finalOutcome` 同一视角 (胜 +1 / 负 −1)。
     *    ⚠ 视角错这一步不会报错, 只会把"优势但和棋"学成"该庆幸" —— 所以两个系数的
     *      注释里都写清"乘的是走子方视角的量"。
     *
     *  落点 (都在 `commitEpisode` 内, 各只有一处):
     *    * 和棋: `finalOutcome = drawTerminalValue() + drawDenseScale × scoreLastMover`
     *      (在 `terminalIsDraw` 分支里, 与 `drawRewardFraction` 同一处);
     *    * 番数: `finalOutcome += fanBackwardScale × scoreLastMover`, 且**只在分胜负的
     *      真终局**生效, 两个闸门都要过:
     *        - `!terminalIsDraw` —— 和棋已由 `drawDenseScale` 用**同一个** scoreLastMover
     *          稠密化过, 两个一起开就变成 (d+f)·scoreLastMover = 同一个量乘两遍;
     *        - `!outcomeAlreadyShaped` —— 那是截断局自举 (`bootstrapOutcome()` 返回 ±V),
     *          在自举局上再加"终局看起来多好"等于把价值函数算两遍 (症状是价值头来回漂,
     *          不会报错)。
     *    ⚠ 两个系数默认 **0.0f** ⇒ `0.0f * x == 0` 且 `finalOutcome + 0 == finalOutcome`
     *      ⇒ 与改动前**逐位相同** (可以放 A/B: 开关只在这里)。
     *    ⚠ 它们**不进权重文件** (和 `drawRewardFraction` 一样是训练口径), 面板读数请
     *      看 `selfCheckReport` 的"防黑客"一节。
     */
    float drawDenseScale    = 0.0f;   /* 和棋终局值 += scale × scoreLastMover */
    float fanBackwardScale  = 0.0f;   /* 终局值 += scale × scoreLastMover (仅真终局) */

    /*
     *  ================================================================
     *   [2026-12-19 §T4] **Φ 残余分解**（把"重复"变成"分工"）
     *  ================================================================
     *  现状（`potentialShaping` 开）：价值目标已经被 PBRS 塑形为 `V′ = V + α·Φ`
     *  （步奖励含 Φ 差、终局减边界项）。于是"预测静态 Φ"与"预测 V′"**学的是同一个成分**
     *  —— §8.3-1 的判据 1（信息增量）不成立，这也是辅助头没带来收益的原因之一。
     *
     *  残余分解: 让 critic 学**未塑形**的回报 `G`，Φ 那一份交给 `auxEval`（或手工评估）
     *  显式提供，推理时合成 `V_used = V_critic + α·Φ`（PBRS 的"不改变最优策略"保证
     *  这样拆是干净的：Φ 只是势能平移）。
     *
     *  两个开关必须配套（各管一头，缺一条就不自洽）:
     *    * `residualValueTarget` —— `commitEpisode` **跳过**势能塑形与边界项 ⇒ critic 学 G；
     *    * `leafHandAdd` —— 推理期叶子值 = `V_nn + leafHandAdd·tanh(v_hand/K)`
     *      （**加性**，不是 `leafHandBlend` 那个凸组合；默认 0 = 关）。
     *  由环境变量 `CHESS_PPO_RESIDUAL_EVAL=f` 一次设两个（f>0 ⇒ residual=true,
     *  leafHandAdd=f; 典型 f = 1.0 与 `shapingAlpha` 同量级）。默认全 0 ⇒ 逐位不变。
     */
    bool  residualValueTarget = false;
    float leafHandAdd         = 0.0f;

    /*
     *  [2026-12-18 §T5] **辅助任务 "站在对方位置思考决策" 的系数**（默认 0 = 关）。
     *  非 0 ⇒ `commitEpisode` 给每条样本附上"对手在下一步的决策分布 + 那一步的完整
     *  合法集", `RL::PPO` 用**同一个 h** 多学一份掩码交叉熵（见 ppo.h 的 §T5 段）。
     *  ⚠ 头是**建网时**决定的 (`CHESS_PPO_AUX_OPP` 必须在构造前设置) —— 构造完再改
     *    这个成员不会把层建出来 (静默 no-op)。这里保留成员是为了让"这一支到底开没开"
     *    在 agent 侧可读 (入池处按它决定填不填对手目标)。
     */
    float auxOppCoef = 0.0f;
    /*
     *  [2026-12-18 §T5] 另外两个辅助任务的系数（用户口径: "局面评估预测、危险棋子预测"）:
     *    `auxEvalCoef`   : 预测走子方视角的势能 Φ(s_t)（= 经典评估器的蒸馏）;
     *    `auxDangerCoef` : **危险棋子 = 我方将要被吃的棋子**（用户 2026-12-18 澄清）:
     *                      **我方棋子格 ∪ {不丢子} 上的 softmax（单类 CE）**, 标签 = 在
     *                      `dangerHorizon` 手内会被吃掉的那一枚（取最贵的; -1 = 不丢子）。
     *                      [2026-12-19 §T1] 从"90 格逐格 sigmoid"换成 softmax + 掩码池:
     *                      逐格正例率只有 0.5% ⇒ 95% 的 loss 降幅只是在学基率。
     *                      `dangerHorizon` 默认也 4 → **2**（只看对手下一手, 正例率翻倍）。
     *  同样**头是建网时决定的** (CHESS_PPO_AUX_EVAL / CHESS_PPO_AUX_DANGER 要在构造前设)。
     */
    float auxEvalCoef   = 0.0f;
    float auxTermEvalCoef = 0.0f;   /* [§T2] 终局势能预测 Φ(s_N) */
    float auxDangerCoef = 0.0f;
    float auxTacticsCoef = 0.0f;    /* [§T3] 对手下一步战术事件 (4 类) */
    float auxEndCoef = 0.0f;        /* [§T5] 终局方式 (5 类) */
    /*
     *  [2026-12-18 §T5-rev] 危险棋子的**视野**（单位: 半手 / ply, 默认 4 = 看对手与我的
     *  各一手之后再各一手）。用户口径: "危险棋子预测是指预测我方将要被吃的棋子" ——
     *  "将要被吃"必须给一个窗口, 否则这个问题没有定义。
     *  标签 = 我方**在这个窗口内被吃掉**的子, 它们在 s_t 时站的格子 (可多个, 可空)。
     *  ⚠ 它只改**标签**, 不改网络形状 ⇒ 换它不用重训到不同构型 (但读数不可混)。
     */
    int dangerHorizon = 2;

    /* 最后一步走子方对"落子后局面"的位置分 (见上面 §T3 的说明), ∈ (−1,1) */
    float finalScoreLastMover(const std::vector<RL::Step> &trajectory) const
    {
        if (trajectory.empty()) {
            return 0.0f;
        }
        return -trajectory.back().potential;
    }

    /*
     *  ================================================================
     *   [2026-12-18 §T2] AWR 的训练开关 + 唯一分派口
     *  ================================================================
     *  `awrBeta > 0` ⇒ 每步学习走 `RL::PPO::awrLearnFromReplay` (加权回归),
     *  `awrBeta <= 0` (默认 0) ⇒ 与改动前**逐位相同**的 `learnFromReplay`。
     *  用"非零"而不是"bool 开关 + 温度"两个旋钮: 本工程栽过"旋钮看起来接上了、
     *  其实被另一个默认值短路"的事故 (见 `reuseTarget` 那一段), 一个数最能生效。
     *  `awrMaxWeight` 是 exp 指数的端点裁剪 (权重的上界 e^w), 默认 5.0 ⇒ w ∈ [0.0067,148].
     *  三个调用点 (`commitEpisode` / 两个在线口径) 全部走 `learnFromReplayDispatch()` ——
     *  只改一处的话, 会出现"离线用 AWR、在线用 PPO"而**看不出**的混合口径。
     */
    float awrBeta      = 0.0f;   /* >0 才生效: AWR 的温度 β (优势 → 权重) */
    float awrMaxWeight = 5.0f;   /* exp 指数端点裁剪 */
    /*
     *  ================================================================
     *   [2026-12-18 §T6] **SFT 预热 → RL 的退火切换**
     *  ================================================================
     *  用户口径: "SFT 预热或许可以以退火方式切换到 RL 训练"。
     *
     *  在 AWR 里 β 就是"监督 ↔ RL"的插值参数:
     *    β → ∞  ⇒ w = exp(A/β) ≡ 1        ⇒ 目标退化成**纯监督交叉熵**(= SFT 那一套);
     *    β → 小 ⇒ 只有优势大的样本权重大  ⇒ 激进 RL。
     *  所以"从 SFT 预热平滑切到 RL"就是**让 β 从 `awrBetaStart` 线性降到 `awrBeta`**,
     *  退火写法与 `shapingAlphaEffective()` 完全一致 (按 `totalEpisodes`), 这样
     *  "一局里调两次"的两条路径退火速度相同 (那是上一轮踩过的坑)。
     *
     *  ⚠ 默认 `awrBetaStart <= 0` 或 `awrAnnealEpisodes <= 0` ⇒ **不退火**,
     *    `awrBetaEffective() == awrBeta` ⇒ 与改动前逐位相同。
     *  ⚠ 退火只在 `awrBeta > 0` (AWR 开着) 时有意义: `awrBeta <= 0` 时这个函数原样返回。
     *  ⚠ 起点不要写成 0 或很小的数: 那等于"从最激进开始退火", 与"预热"相反。
     * ================================================================
     */
    float awrBetaStart      = 0.0f;   /* >0 才生效: 退火起点 (建议 1e6 = 纯监督) */
    int   awrAnnealEpisodes = 0;      /* >0 才生效: 在这么多局内线性退到 awrBeta */
    float awrBetaEffective() const;
    /*
     *  [2026-12-19 §T6] **辅助系数的退火**（与上面的 β 退火同源）:
     *  辅助任务是**前期塑形** —— 借一个稠密/低噪的任务给共享的 64 维 `h`;
     *  后期应该交还给主损失，否则它一直占着 h 的方向（判据 4）。
     *  `auxAnnealEpisodes > 0` 时，因子从 1 线性退到 0（按 `totalEpisodes`）;
     *  默认 0 ⇒ 因子恒 1.0f ⇒ 与改动前逐位相同。
     *  因子由 `learnFromReplayDispatch()` 写进 `ppo.auxCoefScale`（唯一读取口）。
     */
    int   auxAnnealEpisodes = 0;
    float auxCoefScaleEffective() const;
    bool learnFromReplayDispatch();

    /*
     *  贪婪口径下"吃这一手值多少"的唯一写法 (显式那一半; 势能那一半在 Φ 里)。
     *  与 `stone.h` 的 `stepReward()` 同源: 吃将不单设 (它是终局, 由 (3) 承担),
     *  不吃子只留每步代价。`victimValue` 取 `Stone::value`。
     */
    float greedyStepReward(bool capturedSomething, bool capturedJiang, double victimValue) const
    {
        if (!capturedSomething || capturedJiang) {
            return REWARD_STEP_COST;
        }
        return greedyMaterialCoef * (float)victimValue + greedyCaptureBonus + REWARD_STEP_COST;
    }

    /*
     * ====================================================================
     *  P0.1 (2026-09): 无界面常驻训练器的两个钩子
     * ====================================================================
     *
     * ---- (1) 按局统计的日志指针 ----
     * 非空时, trainSelfPlay **每局结束追加一条** RL::Diag::GameStat (结果/手数/
     * 和棋原因/结束方式/开局哈希/吃子数)。
     *
     * 为什么做成"写进调用方的 vector"而不是回调: 训练器要的是**全部分桶**而不是
     * 逐局事件, 一个 vector 指针就够了, 不需要 <functional> 与动态分配; 而且
     * nullptr (默认) 时行为与改动前逐位相同 —— 不做统计的调用方 (GUI / 单测 /
     * 其它 bench) 零影响。
     *
     * 与 bench_diag 的分工: 那边是**自己驱动** selectMove 收集逐手诊断 (不训练);
     * 这里是**训练路径** (trainSelfPlay) 的按局统计 —— 前者量"搜索干不干净",
     * 后者量"这一轮自对弈到底在下什么样的棋"。
     */
    std::vector<RL::Diag::GameStat> *gameLog = nullptr;

    /*
     * ---- (2) 随机开局手数 ----
     * trainSelfPlay 每局是 `chess.reset()` 起手, 于是**同一个权重下每一局都是同一盘棋**
     * (温度退火到 0.1 之后更是如此) —— 开局多样性会退化成 1 种, 而且"和棋分桶"会
     * 反复量到同一盘棋。>0 时每局先随机走 N 手合法棋再开始自对弈。
     *
     * 与各 bench 的 `--opening=N` 是同一套做法 (bench_diag 的 randomOpening), 只是
     * 这里做进了训练路径本身。默认 0 = 行为不变。
     * 只影响**对局起点**, 不影响 π 目标 / 价值目标 / PBRS 的任何口径。
     */
    int openingPlies = 0;
    /* 随机开局的种子 (固定 = 可复现; 只被 openingPlies > 0 时使用) */
    unsigned long long openingSeed = 20240901ull;

    /*
     *  一局开始前必须先设好: 首手**之前**那个局面的势能 (它是第 0 步的 Φ_before)。
     *  之所以不在 commitEpisode 里算, 是因为那时棋盘已经停在终局局面了。
     */
    float m_phiInit = 0.0f;

    /* ================================================================
     *  [2026-11 V2] 叶子价值的**缩放系数** (诊断/对照用, 默认 1.0 = 逐位不变)
     * ================================================================
     *  为什么要这个旋钮 (它不是一个"超参", 而是一个**判据**):
     *  §11.4 的配对读数给出了一条反直觉的事实 —— 把价值头训**准** (留出 MSE 0.0047,
     *  同号率 100%) 之后, 1600 模拟的这支 agent **弱了 51 Elu** (31 胜 / 2 负 / 167 和);
     *  而反号对照臂 (≈ 噪声) 与未训练的 critic 打平。对这条读数最自然的解释是:
     *     V≈0 时 Q 几乎恒为 0 ⇒ PUCT 退化成"按先验走", 等于让监督出来的策略直接下棋;
     *     V 有量级时, 每一步的 Q 都被"只搜了 4 层的材料+位置表"覆盖掉策略的判断。
     *  若这个解释对, 那么**把 V 按 α 缩小**应该出现**剂量-反应**: α 越小越接近"按先验走"
     *  那一侧。所以这个旋钮存在的唯一目的就是把那条解释变成可测的读数:
     *      α = 1 (现役) / 0.5 / 0.25 / 0 … 看棋力怎么走。
     *
     *  ⚠ 三条口径:
     *   1. **只缩"网络给出的价值"**, 不缩终局值 (±1 是真值, 缩它等于改规则);
     *   2. 默认 1.0f ⇒ `v * 1.0f` 在 IEEE 下逐位等于 `v`, 既有行为**一个字节都不变**;
     *   3. `valueOfPosition` (界面的"价值评估"曲线) **不缩** —— 那是"网络怎么看这个局面"
     *      的读数, 缩了就不再是网络的原话 (与 lastLoss/权重摘要是同一类"读数不许被改"的纪律)。
     * ================================================================ */
    float leafValueScale = 1.0f;

    /* ----------------------------------------------------------------
     *  [2026-12 棋力评估] 手工评估混进叶子值（EVAB 式 blend）
     *
     *  为什么需要: `bench_value_rank` 实测本网络"一步展开"只能解释约 1/3 的搜索排序
     *  （ρ=0.31–0.39、top-1 5–7%），而 `ABAgent` 用 `Chess::evaluate()` 在 depth=2 就
     *  全胜 —— 手工评估的**排序**比 critic 可信。于是给搜索一个可选开关:
     *
     *      v_leaf = (1−b)·(V_nn · leafValueScale) + b·tanh(v_hand / K)
     *
     *  `v_hand` 取自 `Chess::evaluate()`（**黑方视角**，正=黑有利），这里换成
     *  **叶子走棋方视角**再压到 [−1,1]（与 critic 的 V 同量纲）。
     *
     *  ⚠ **默认 `leafHandBlend = 0` ⇒ 现行为逐位不变**（与 `leafValueScale` 同一纪律:
     *  不传参的路径一个字节都不动）。`leafHandK` 是把 `evaluate()` 的**子力量级**
     *  折到 [−1,1] 的尺度 —— **量纲见下面那段 [2026-12 修正]（原写法错了约 200 倍）**。读数与用法见
     *  `chinesechess/docs/agent_strength_eval_2026_12.md` §6 候选 1。
     * ---------------------------------------------------------------- */
    /*
       ⚠⚠ [2026-12 修正] **`leafHandK` 的量纲原先差了约 200 倍（这是真 bug，不是调参）**
       `Chess::evaluate()` 的单位是 `Stone::value_*`（`stone.h`）：車 0.5 / 马 0.3 / 炮 0.3 /
       兵 0.1 / 士 0.2 / 象 0.2，单方全部非将子力 = **3.5**，再加 PST（每子 ≤0.22）
       ⇒ **量程约 ±4.5**（`stone.h` 的 `REWARD_POTENTIAL_SCALE` 一节也写着同一个数）。
       原实现按"子力量级 ~10³"取了 K = 400（auto 挡还会放大到 3200）⇒
       `tanh(v_hand/K)` 的最大值只有 9.9e-3、中局典型值 **5e-4** ⇒
       **手工评估实际上没有进搜索**：它比终局 ±1 小 2–3 个数量级，也比 PUCT 探索项
       `c·P·√N/(1+n)` 小约 3 个数量级 ⇒ 那一档搜索退化成"先验 + 探索 + 一步杀检测"，
       与 b=0（把 critic 关掉）在效果上是同一件事的两种说法。

       读数（同一轮、等时 150 ms、40 局配对开局、`ppomcts_seq_agent.dat` seq/2d）：
       **K=2 对 K=auto(≈3200) = 12 胜 0 负 28 和（65.0%，配对 t=+4.49，p<0.05）、
       终局材料差 +2.0 [+1.86, +2.21]**（n=40）。见
       `chinesechess/docs/agent_strength_eval_2026_12.md` §9。

       ⇒ 现在的默认 K 与仓库既有的势能归一**同源**：`REWARD_POTENTIAL_SCALE = 2.0`
       （"单个車 0.5 → 0.24、明显优势 3.0 → 0.90"）。
       ⚠ 顺带作废 §2.6.1 的"tanh 饱和"解释：K=400/2000/auto 三格的 tanh 值都在 1e-3
       量级 ⇒ 三格之间的差别只是**平局打破的次序**不同，不是剂量反应。
    */
    /*
       [2026-12 B1] **目标分布的温度** (`visitDistribution*` 那一侧, 默认 1.0)。

       借自 AlphaXiang: 他们的策略目标是 `pi_target ∝ (visits + 1e-12)^(1/target_T)`,
       `target_T` 默认 1.0、`<= 1e-6` 退化成 one-hot; 而**选点用另一个温度**
       (`temperature_move`) ⇒ **标签的锐度与行为的锐度彻底分开**
       (`xqcpp_ext_hist8_115.cpp:1796-1844`)。
       本仓库此前这两件事是绑死的: `visitDistribution` 就是 `visit/total` (T≡1),
       "标签有多尖"**没有旋钮** —— 而这正是训练侧最该能调的一格
       (AlphaXiang 的同源读数: 训练模拟数 256→800 之所以有用, 就是因为它把标签变尖了)。

       ⚠ `1.0` = **走原来的循环, 逐位不变** (不是"算完再归一") —— 历史标签与读数
         因此一位不动。`< 1` 更尖 (集中到访问最多的那些), `> 1` 更平。
    */
    float targetTemperature = 1.0f;
    float leafHandBlend = 0.0f;
    float leafHandK = 2.0f;
    /*
       [2026-12] **K 的自动挡**（`leafHandKAuto`，见下：**现在默认关**）。
       规则（保留给实验）：`K = leafHandKBase · sqrt(sims / 64)`（sims 取 `selectMove`
       的入参，由 `lastSelectSims` 带进来；夹在 [KBase/8, 8·KBase]）。
       ⚠ 原来的写法把下限写成常数 8（当时 KBase=400，8 只是"远小于 KBase"）—— KBase 改成
       2.0 之后那个常数会把 K 抬到 8 ⇒ 值是设计意图的 4 倍，所以下限一并按 KBase 换算。
       ⚠ 外部显式给了 `leafHandK`（台架的 `--hand-k-ppo-*`）时会把 `leafHandKAuto`
       置 false ⇒ 用你给的那个数，不被本规则覆盖。
    */
    float leafHandKBase = 2.0f;
    /*
       `leafHandKAuto` **默认关**（2026-12 修正）：它的原始依据是"K 小时 tanh 把量级压平"
       —— 而上一条注释已经算出，那一档的 tanh 值本来就在 1e-3 量级，三格的差别是平局打破
       而不是剂量反应 ⇒ 自动挡没有可测依据，且实测放大后会更差（等时 150 ms、40 局配对：
       K=2 对 K=auto = 12 胜 0 负 28 和，材料差 +2.0）。
       保留开关只为实验（`K = leafHandKBase·sqrt(sims/64)`，夹在 [base/8, 8·base]）。
       ⚠ 外部显式给了 `leafHandK`（台架 `--hand-k-ppo-*`）时它会被置 false，用你给的那个数。
    */
    bool leafHandKAuto = false;
    int lastSelectSims = 64;      /* selectMove 设进来，供 blendHandEval 算 K */
    /*
       [2026-12] `b >= 1` ⇒ critic 的 V 权重恰好为 0 ⇒ **不必做那次 critic 前向**。
       省下来的正是叶子估值的一半访存（critic 与 actor 各 47 MB/sim）：
       调用点会跳过 `ppo.value(...)` / `encodeState(...)`，直接返回手工评估归一。
       （策略先验仍要走网络 —— 那是另一路，且 `azPriorCache` 命中时不会再前向。）
    */
    bool leafHandOnly() const
    {
        /* [§T4] 加性模式 (leafHandAdd>0) 需要 critic 的 V ⇒ 不能只算手工评估 */
        return leafHandBlend >= 1.0f && !(leafHandAdd > 0.0f);
    }
    /*
       [2026-12] 叶子手工评估用哪一份分数（**默认 true** = `evaluatePositional()`）:
         false: `Chess::evaluate()`            = 材质 + PST（0.10 µs/叶子）
         true : `Chess::evaluatePositional()`  = 上面那份 + 将安全/空间/机动性/士象（0.65 µs）

       为什么改默认（实测，不是棋理猜测）: K 的量纲修好之后（§9）**叶子评估就是这个搜索的
       唯一引擎**；局面项是 2026-11 为势能 Φ 写的、刻意比材质小一个量级，**从没进过搜索的
       叶子**。等时 150 ms、配对开局、两侧 b=1.0 K=2.0 c=0.7 的头对头读数：
         * seed 20261221、16 局：**87.5%**（12 胜 0 负 4 和、配对 **t=+5.61**、
           材料 **+1.0** [+0.66,+1.33]）
         * seed 20270101、24 局：**79.2%**（15 胜 1 负 8 和、配对 **t=+7.00**、
           材料 **+0.8** [+0.42,+1.21]）
         ⇒ 并账 **40 局 27 胜 1 负 12 和 = 82.5%**，材料差 CI 两批都整段为正。
       成本：叶子评估 0.10 → 0.65 µs，相对每次模拟 ≥100 µs 可忽略（且 `b=1.0` 已经省掉了
       critic 前向）。
       ⚠ 只影响 `leafHandBlend > 0` 的那条路 —— `b=0`（成员默认）在 `blendHandEval` 第一行
       就返回，`test_ppomcts` 的默认路径一个字节不变。回到旧行为：`CHESS_PPO_HAND_POS=0`
       （界面）/ `--hand-pos-ppo-a=0`（台架），不需要改代码。
       读数与命令见 `chinesechess/docs/agent_strength_eval_2026_12.md` §12。
    */
    bool leafHandPositional = true;
    /*
       ================================================================
       [2026-12-20 Q1] **叶子静态搜索 (quiescence)** —— 默认 0 = 关 (逐位不变)
       ================================================================
       为什么需要它（2026-12-20 的 AB 阶梯读数，见 tjong 文档 §12.4）:
         * 生产口径下本 agent 对 ab-1/ab-2 是 87.5% / 71.2%，对 ab-3/ab-4 是 34.2% / 11.7%；
         * 而 **ab-4 每步墙钟 121 ms ≈ 本 agent 105 ms** 却赢 88% ⇒ 差距不在预算。
       结构差异是**静态叶子**：`evaluatePositional()` 在"我刚吃一个子、对方马上能吃回来"的
       局面里照实给分，而 AZ 式搜索**没有剪枝**去结构性消掉这种静态假象（AB 有 quiescence）。
       MCTS 只能靠访问数把它摊平 ⇒ 1600 模拟不够。

       做法：叶子评估不再直接吃静态分，而是先跑一层**只搜吃子**的 negamax
       (`quiesceSearch`，stand-pat + MVV-LVA 排序 + 窗口剪枝，与 `ABAgent::quiescenceSearch`
       同一套写法)，深度 = `leafQuiesce`（1 = 只看一层吃子/回吃）。
       量纲不变：原始分仍在 `evaluatePositional()` 的单位里，最后照旧 `tanh(q / leafHandK)`。
       终局（将杀/困毙/判和）在每个 q 节点都按 `Chess::getResult()` 判 —— 与 `evaluateLeaf`
       同口径，不吃将也不把"被将杀"当成普通吃子。
       ⚠ 默认 `0` ⇒ `blendHandEval` 里一个分支都不多走（默认路径逐位不变）。
       ⚠ 只对 `leafHandBlend > 0`（手工评估）那条路有意义；`b<1`（critic 叶子）时 q 值仍会
         被混进手工那一半，但整条路本身已被证否（见 §11.8），不要用它做棋力判据。
       代价（估算）：叶子 0.65 µs → ~10–15 µs（走法生成 ~6 µs + 每个吃子一次评估），
       相对 190 µs/模拟约 +5–8%；实测见 tjong §12.4 的 Q1 读数。
    */
    int leafQuiesce = 0;
    /*
       [2026-12-21 Q1-b] 两个修正项（默认都关 ⇒ 与 Q1 原样逐位相同）：
         * `leafQuiesceDecoupled = true`：**吃子搜索内部改用材质+PST**（`evaluate()`），
           静止分仍是 `evaluatePositional()`，增量按材质增量补回。理由：Q1 的八个配置全部
           变差，怀疑"取吃子最大值"把局面项（将安全/空间/机动性）的噪声一起放大了 ——
           那些项是给"根节点静态估值"写的，不是给"哪一步吃子最好"当排序函数用的。
         * `leafQuiesceCap > 0`（原始单位，0.5 ≈ 一个車）：把吃子带来的增量**夹在** [0, cap]。
           理由：stand-pat + 取最大值让每个叶子都被往**走子方**推，无剪枝的 MCTS + tanh
           会把 Q 的动态范围压平。
    */
    bool leafQuiesceDecoupled = false;
    float leafQuiesceCap = 0.0f;
    /*
       叶子静态搜索：返回**走子方视角**的原始分（`evaluatePositional()` 单位）。
       `const` 是因为它只通过 `chess` 这个**引用成员**做 moveForward/moveBack（引用成员在
       const 成员函数里仍是非 const 引用），而调用点 `blendHandEval` 是 const —— 这条
       "在 const 函数里下棋再还原"的写法与 `valueOfPosition`（同样靠 `chess = before` 还原）
       是同一族约定。
       `positionalInside` = 吃子搜索**内部**用哪份分（true 局面评估 / false 材质+PST）。
    */
    double quiesceSearch(int color, double alpha, double beta, int depth,
                         bool positionalInside) const;
    /* 静止分（走子方视角）；`positional` 选局面评估 / 材质+PST */
    double quiesceStandScore(int color, bool positional) const;
    /* 把 v_net 按 leafHandBlend/leafHandK 混上手工评估（b=0 时原样返回） */
    double blendHandEval(double vNet) const;

    /*
       ================================================================
        [2026-12 遗留表 P2 收尾] **时间闸**（opt-in，默认关）
       ================================================================
       `> 0` 时 `selectMove` 在跑满 `timeBudgetMs` 毫秒处停下，`simulations`
       退化成**上限**（不传一个很大的上限它就会提前停在触顶）。默认 **0 = 关**
       ⇒ 与改动前**逐位相同**。

       为什么需要它：`--budget` 那套"标定 ms/模拟 → 反推 sims"的路径有个**结构性**
       缺陷 —— 每步成本随局面浮动 3–4×（中局分支多 ⇒ 新增节点多 ⇒ 先验前向多），
       实测同一批命令定出的 sims 在 **514–1308** 之间跳（±40%），而这 40% 足以把
       结论方向翻过来：**真等时 45.3%** vs **A 花 2.4–3× 时间 73.8%**。
       时间闸把预算从"模拟数"换成"墙钟"，误差直接落到 ±5%（见
       `chinesechess/docs/agent_strength_eval_2026_12.md` §2.5.3）。

       ⚠ 代价（口径上必须说清）：**模拟数随机器与负载浮动** ⇒ 带时间闸的读数
       **不可逐位复现**。要复现就得回去用 `--sims`（等模拟数口径）。
    */
    float timeBudgetMs = 0.0f;
    /*
       只读读数是 `lastUsedSims`（最近一次 selectMove **真的**跑了多少次模拟）。
       `lastSelectSims` 记的是**入参**（上限）—— 两个数在开了时间闸之后会不同，
       混淆它们就会把"上限 20000"当成"真的搜了 20000 次"。
    */
    int lastUsedSims = 0;

    /* ----------------------------------------------------------------
     *  左右镜像 (P6, 2026-09)
     * ----------------------------------------------------------------
     *  中国象棋在 **y -> 8-y** (把棋盘左右翻一下) 下是一个**规则对称**:
     *  九宫在 y=3..5 正好居中、河界横跨全部 9 列、車/馬/炮/兵/帥/仕/相 的走法形状
     *  在 y 方向上都对称。所以一个合法局面左右翻过来还是合法局面, "同一步棋"翻过来
     *  还是那一步。注意这跟 encodeState 里那个 x -> 9-x 的**规范视角镜像**是两件事:
     *  那个是为了"红黑共用一套权重"而做的坐标变换 (必须做, 且它同时换了视角),
     *  这个纯粹是数据增广的对称性。x -> 9-x **不是**增广可用的对称 —— 它会把红方的子
     *  搬到黑方半场去, 翻出来的不是一个真实局面。
     *
     *  于是 **(state, 策略目标, 价值目标) 三元组可以整体翻一倍使用**: 数据量白拿一倍,
     *  而且两个样本是同一个权重的同一侧, 不存在"红黑权重不共享"的老问题。
     *  验证见 test_ppomcts 的 [测试10] (镜像走法序列 + 增广接线),
     *  多线程下的数据效率见 chinesechess/docs/agents_design.md §17.7。
     * ---------------------------------------------------------------- */
    /* 规范视角下格子 (x, y) -> (x, 8-y) 的像; 自反 (mirrorCell(mirrorCell(c)) == c) */
    static int mirrorCell(int cell) { return (cell / 9) * 9 + (8 - cell % 9); }
    /* 动作索引的像: (from, to) 两个格子各自镜像 (CELLS=90 进制) */
    static int mirrorActionIdx(int actionIdx)
    {
        return mirrorCell(actionIdx / CELLS) * CELLS + mirrorCell(actionIdx % CELLS);
    }
    /* 逐平面把格子镜像: dst[p*CELLS + mirrorCell(c)] = src[p*CELLS + c] */
    static void mirrorPlanes(const RL::Tensor &src, RL::Tensor &dst);

    /* ----------------------------------------------------------------
     *  PPO + MCTS core
     * ---------------------------------------------------------------- */
    /* PUCT score for a child node */
    double getPUCT(int childID, int parentVisits) const;

    /*
     *  Phase 4.1 + R1: 用**稀疏策略前向**求父节点先验, 并按先验挑一个未展开着法。
     *  三个搜索入口 (selectMove / trainSelfPlay / warmupFromCurrent) 共用它。
     *
     *  为什么必须改 (Phase 4.1): 原来三处都是 `std::rand() % size` **随机**挑 ——
     *  先验完全没参与"展开哪个孩子"。中局约 40 个合法着法, 而一次决策只有 80 次模拟,
     *  于是前 ~40 次模拟全花在随机铺开 40 个孩子上 (每次还都要跑一遍 actor + critic
     *  前向), PUCT 根本没机会起作用。按先验挑之后, 最初几次模拟就集中在最有希望的
     *  候选上 —— 这正是"把有效搜索空间压小"的机制本身 (见 chinesechess/docs/agents_design.md 的
     *  搜索一节)。
     *
     *  顺带: 搜索里不再用 std::rand(), 于是 RL::Random::setSeed() 能真正控制整条搜索的
     *  可复现性 (多线程分身训练也受影响)。
     *
     *  R1 之后, 先验不再来自"全量 8100 维策略", 而是来自 ppo.actionMasked ——
     *  **只算这个节点完整合法着法集合那几列** (策略头 2.07 MB -> ~10 KB 权重流量,
     *  见 chinesechess/docs/training_optimization.md §9.4)。数值上等价于"全量 softmax 后取合法集
     *  再归一化", 所以**合法动作之间的相对大小完全不变 ⇒ 展开顺序不变**。
     *
     *  返回 untriedActionIndices 里的下标 (调用方还要从 untriedSteps 里取同步的那一项);
     *  priorOut = 选中动作的先验 P(s_parent, a)。
     *  legalIdx / probs 是复用的出参 (节点的完整合法动作集与其稀疏概率, 一一对应) ——
     *  调用方在模拟循环外各留一份, 免得每次都重新分配。
     *
     *  **不是 const**: 稀疏路径要在网络上跑一次部分前向。
     */
    int pickUntriedByPrior(int nodeID, const RL::Tensor &parentState,
                           std::vector<int> &legalIdx,
                           std::vector<float> &probs,
                           float &priorOut);

    /*
       把根节点的**访问计数**归一化成策略目标分布 (π ∝ N, τ=1), 与
       SACAZAgent::visitDistribution 同一约定。

       为什么必须换成它: 搜索的全部价值就在"根节点各候选的相对访问次数"上。一次
       80 次模拟的搜索里, 被选中的那个动作往往只比其它候选多访问一两次 —— 只保留
       它的 one-hot, 等于把搜索退化成一个"随机挑一步"的采样器, actor 学的只是行为
       克隆, AlphaZero 赖以工作的那个**改进算子**被丢掉了。

       返回 false 表示没有任何访问计数 (全部为 0), 调用方应退回 one-hot。
    */
    bool visitDistribution(int rootID, RL::Tensor &pi) const;

    /*
       稀疏版: 只输出非零项 (下标 + 概率)。回放池里存的就是它 —— 存 8100 维稠密分布
       是每步 32 KB, 存非零项只有 ~40 项 (~320 B)。稠密版 visitDistribution 就是
       它加一层展开, 两者共用同一份实现。
    */
    bool visitDistributionSparse(int rootID,
                                 std::vector<int> &actionIdx,
                                 std::vector<float> &actionProb) const;

    /*
     *  ---- 从根的访问计数里"出招" (2026-09: 唯一口径) ----
     *
     *  temp > 0.1 : 按 N^(1/temp) 归一化后**采样** (AlphaZero 的出招口径, 探索靠它);
     *  temp <= 0.1: 取访问数最多的孩子 (argmax, 确定性)。
     *
     *  为什么要抽成一个函数: 原来这段逻辑在 trainSelfPlay 里内联了一份, 而
     *  `selectMove(color, simulations, temp)` 的 temp 参数**根本没被读取** —— 它
     *  永远走 argmax, 与文档注释 (\"or sample from visit distribution if temp > 0\")
     *  不符, 任何传 temp>0 想拿到探索采样的调用方都静默地拿到了确定性结果。
     *  现在两处共用同一实现, 口径不可能再漂移。
     *
     *  返回 -1 表示"没有任何访问计数"(sum(visits)==0), 调用方按无效着法处理 ——
     *  这与改动前 trainSelfPlay 的分支条件完全一致。
     */
    int pickRootChildByVisits(int rootID, float temp);

    /*
       ================================================================
        [2026-12 P4-T2] **根选点口径**（opt-in，默认 `Visits` = 与改动前逐位相同）
       ================================================================
       为什么把它当成 P4 的第一步：`heads_policy_value_regret_2026_12.md` §6 的 T2
       是"把'根选点 = 访问 argmax'换成'在 Q̂ 上的遗憾匹配'"——**零新参数、零训练**，
       而遗憾匹配在确定性选点下的 argmax 恰是 `argmax Q`（`[Q−c]^+` 的 argmax 与
       `Q` 的 argmax 同解，只要存在 Q > c 的孩子）⇒ T2 的实质就是
       **"按 Q 出招 vs 按访问数出招"** 这一个单变量对照。

       `Visits` 是 AlphaZero 的标准做法（访问数本身就是"搜索对这一步的信心"），
       但 T1 已经量过：**价值头的一步展开只能解释约 1/4 的搜索排序**
       （ρ=0.25–0.39、top-1 5–10%），而 **网络首选 == 搜索首选 0%**。
       在"排序本就不可信"的前提下，"按 Q 出招"到底更好还是更坏，是实测问题。

       ⚠ 为什么需要 `rootPickMinVisits`：只访问过 1 次的孩子，它的 Q 就是**叶子估值**
       （b=1.0 时 = 手工评估），拿它跟"访问 500 次的孩子"的累加 Q 比大小并不公平 ——
       QMinN 就是"只在访问数 ≥ N 的孩子里按 Q 选"。
    */
    enum class RootPick {
        Visits = 0,   /* 默认：访问数 argmax（与改动前逐位相同） */
        Q,            /* 全部孩子里按 Q argmax（N ≥ 1） */
        QMinN         /* 只在 N ≥ rootPickMinVisits 的孩子里按 Q argmax（没有就退回 Visits） */
    };
    RootPick rootPick = RootPick::Visits;
    int rootPickMinVisits = 3;
    /* 只读读数: 最近一次 selectMove 的根选点走了哪个分支（0=visits 1=Q 2=QMinN 3=退回） */
    int lastRootPickMode = 0;

    /* ----------------------------------------------------------------
     *  ---- 叶子估值 (三个搜索入口的唯一口径) ----
     *
     *  **终局叶子必须给真实胜负, 不能交给 critic。** 走到评估段时棋盘正停在叶子局面
     *  (moveForward 已把 sideToMove 翻成叶子的走棋方)。若这个局面已经终局
     *  (将杀/困毙/吃将/三次重复/60 回合), 它的价值是**确定的**, 让一个只学过"评估"
     *  的网络去猜, 搜索就永远看不见"一步杀" —— 诊断仪表盘实测过: 一步杀命中率
     *  **0/20 = 0%**, 白吃子 16.7% (见 bench_diag)。SACAZAgent 一直有 terminalValue(),
     *  这条路径一直没有, 两个 agent 的搜索口径本来就不一致。
     *
     *  返回**叶子走棋方**视角的价值 (与 backup 的视角约定一致):
     *  判和 -> 0, 叶子走棋方被将死/困毙 -> -1, 对方被将死 -> +1。
     *  非终局才走 encodeState + ppo.value。
     * ---------------------------------------------------------------- */
    double evaluateLeaf(RL::Tensor &leafStateScratch);
    /*
       [2026-11 O22] 同上, 但用**节点信息**代替"生成一遍走法"来判断将杀/困毙
       (三个搜索循环的 Phase 3 用这个; 判定口径与 evaluateLeaf 逐条一致)。
    */
    double evaluateLeafAtNode(int nodeID, RL::Tensor &leafStateScratch);

    /* ----------------------------------------------------------------
     *  ---- 价值探针 (2026-10): 给界面的"价值评估"曲线用 ----
     *
     *  做什么: 把 `pos` 当作当前局面, 返回**走子方视角**的 V(s) (critic 的一次前向,
     *  无梯度、不写任何训练状态)。它与搜索用的是同一个网络、同一套编码口径, 所以
     *  曲线量的就是"critic 在那个局面上到底说了什么"。
     *
     *  为什么需要它 (而不是复用 evaluateLeaf): `evaluateLeaf` 是**搜索内部**的一步,
     *  它依赖叶子张量 scratch、并且对终局返回真实胜负 —— 那是"搜索看到的价值",
     *  不是"critic 对**当前局面**的估值"。要做 EV/校准 (V 对真实结果), 必须拿到后者。
     *
     *  为什么把棋盘当参数传: 调用方 (ChessBoard) 手里才有那一刻的**对局局面副本**,
     *  而 agent 自己的 `chess` 是决策用的临时棋盘。这里内部做"临时换棋盘 + 还原",
     *  与 BC 的 sampleFrom 同一手法 (跑完必须还原, 否则 agent 手里会留一个别的局面)。
     * ---------------------------------------------------------------- */
    bool valueOfPosition(Chess &pos, int color, double &out);

    /* ----------------------------------------------------------------
     *  ---- 搜索诊断 (健康度观测, 2026-09) ----
     *
     *  棋力是滞后指标; 能回答"搜索这一层设计对不对"的是根上的这几个量。本函数把它们
     *  整理成 RL::Diag::RootDiag (纯只读, 不改任何搜索状态, 不影响可复现性)。
     *
     *  **必须在一次搜索刚结束时调用** (selectMove / trainSelfPlay 的一手之后):
     *  那时棋盘已回退到根局面, 节点统计也还是那一手的。
     *
     *  它做三件别处做不到的事:
     *   1. **吃子 vs 退让 的 Q 分组** —— "搜索是不是怕吃子"只有这里能回答。
     *      注意 Q 要取负号换算到根走棋方视角 (见 rl/diag.h 的 qForParent)。
     *   2. **KL(访问分布 || 先验)** —— 搜索到底有没有给出网络先验之外的信息。
     *      ≈0 就说明搜索白跑 (目标只是在复现先验), 这正是本工程量过的"地板"问题。
     *   3. **展开覆盖率 children/legal** —— 20 次模拟对 38.7 个分支时它是 0.5,
     *      意味着**一次深挖都没有** (见 chessboard.cpp 里 BG_TRAIN_SIMS 的长注释)。
     *
     *  返回 false 表示"没有可诊断的根" (无树 / 零访问)。
     * ---------------------------------------------------------------- */
    bool rootDiag(RL::Diag::RootDiag &out) const;

    /* ================================================================
     *  [2026-11 C1] 最佳变化线 (principal variation)
     * ================================================================
     *  背景 (chinesechess/docs/agent_optimization_plan_2026_11.md C1): 搜索树里本来就有
     *  一整条"推理链" —— 每一步的 N / Q / P 都在 `nodes` 里 —— 但选完招就丢了。
     *  于是三件事同时做不到:
     *    ① 人看不到"它到底想了什么" (面板只有根的横截面);
     *    ② 那条链没法当**监督信号** (PV 上每个局面的搜索值都能当 critic 的 TD 目标);
     *    ③ "定招之后的复核" (C2) 没有地方挂 —— 它需要"当前这条线"的第二个方案。
     *
     *  口径 (三条都要守住, 否则这条读数会说谎):
     *    * `step` 是**从父局面走出的一手**, 所以第 0 项就是根选出的那一手;
     *    * `visits` 是该孩子自己的访问数 N (不是"根分摊"、不是累计到根的);
     *    * `q` 是**该孩子自己走棋方视角**的 Q (与 getPUCT 里 `-child.getQ()` 同一份;
     *      要换到根走棋方视角就取负), 面板里两个视角都印出来, 免得读反。
     *  只读: 只走 `nodes` 的下标, 不碰棋盘、不改任何统计。深度上限默认 16 手
     *  (够看清一条战术线; 再长也只是把"模拟少的深层节点"印出来)。
     */
    struct PvEntry {
        Step   step;
        int    visits = 0;
        double q      = 0.0;   /* 该节点走棋方视角 */
        float  prior  = 0.0f;
    };
    std::vector<PvEntry> bestLine;          /* 最近一次 selectMove 的 PV (只读快照) */
    void extractBestLine(int maxPlies = 16);
    /* PV 的文本形态 (自检面板 / "思考说明"的原料): 每行都印 N / Q / P, 可对账 */
    std::string bestLineReport() const;
    /* [2026-11 C6] 把"为什么走这一手"写成读数 (每行都能指回 rootDiag/bestLine) */
    std::string decisionNarrative() const;

    /* ================================================================
     *  [2026-11 O12] 一次 MCTS 模拟的复用缓冲 + 唯一实现
     * ================================================================
     *  三段搜索循环 (selectMove / trainSelfPlay / warmupFromCurrent) 原来各自声明
     *  一份同名的局部缓冲, 并各抄一份 100~160 行的模拟体。现在缓冲在这里, 循环只留
     *  一行 `runOneSimulation(rootID, scratch)`。
     *  两个张量在构造时按 STATE_DIM 分配 (循环里反复 new 上千维张量是这套代码早先
     *  的最大分配热点, 见 selectMove 里 O21 的说明)。
     * ================================================================ */
    struct SimScratch {
        std::vector<int>   path;              /* 根 → 叶子的节点下标链 */
        std::vector<Step>  stepsToExecute;    /* 沿链要落的子 (回溯时按反序撤销) */
        std::vector<int>   legalIdx;          /* 稀疏先验: 合法动作下标 */
        std::vector<float> probs;             /* 稀疏先验: 对应的概率 */
        float              prior = 0.0f;      /* 本次展开选中的那一手的先验 */
        RL::Tensor         parentState;       /* 展开时编码的父局面 */
        RL::Tensor         leafState;         /* 叶子估值编码的局面 */
        SimScratch() : parentState(STATE_DIM, 1), leafState(STATE_DIM, 1) {}
    };
    /* 跑一次模拟; 返回本次落到的**叶子节点下标** (供诊断/复核使用) */
    int runOneSimulation(int rootID, SimScratch &sc);

    /* ================================================================
     *  [2026-11 C2] 定招后的"复核" (propose → verify)
     * ================================================================
     *  动机: 本工程量过两个"敢不敢做正确事"的病灶 (一步杀命中 0/20、白吃子命中 10%),
     *  它们不是"评估差一点", 而是**没有一道专门检查"这手会不会挨打"**。
     *  做法: 取"定招"与"根上 Q 最高的另一手", 各自再加深 verifySims 次模拟,
     *  只有后者比前者高出 verifyMargin 才换手 (平手不换 —— Q 是 O(N) 个样本的估计)。
     *  **默认关** (verifyPass=false) ⇒ 一行都不执行, 与改动前**逐位相同**。
     *  读数: verifyRuns / verifySwaps (面板会印) —— "复核有没有起作用"只能靠这两个数
     *  回答, 棋力读数太滞后 (见 chinesechess/docs/agent_optimization_plan_2026_11.md 的 C2)。
     * ================================================================ */
    bool      verifyPass = false;
    int       verifySims = 0;        /* 0 = 自动: simulations/8, 夹在 [8,256] */
    float     verifyMargin = 0.02f;  /* Q 差超过它才换手 (分数在 (-1,1) 空间) */
    /*
       ================================================================
        [2026-12-26] **"加深复核" 的两个旋钮** (默认值 ⇒ 与改动前逐位相同)
       ================================================================
       问题 (用户口径): "验证**加深思维链**能否提升胜率"。
       现状: C2 复核只复核 **2 个**候选 (定招 + 根上 Q 最高的另一个), 每个候选
       加深 `simulations/8` (夹 ≤256) 次模拟、只跑 **1 轮**。
       加深 = 更宽 (更多候选) 或更深 (每个候选更多模拟)。它**不是白给的**:
       主搜索 + 候选数×每候选模拟 是同一个总预算 ⇒ 加深只能从**主搜索**里挪,
       这就是一个纯预算问题 —— "一次复核里的模拟 vs 主搜索里的模拟, 谁更值钱"。
       所以两条 A/B 都必须按 **等总模拟** 报 (台架日志里印出这笔账)。

         * `verifyCands`: 复核候选数 (**含定招**), 夹在 [2,8]。
           2 = 老口径 (**逐位不变**); 3..8 = 定招 + 根上 Q 最高的 (k−1) 个其它
           已访问孩子。上界 8 是语义的一部分: 复核是"多想一步", 不是重排整棵树。
         * `verifySims > 0` 显式给出时**绕过** [8,256] 的自动夹取 (加深要 >256)。

       读数 (「加深到底跑起来了没有」只能靠数, 见 opt_ledger §0.1 方法学第 1 条):
         `verifyCandsUsed` / `verifySimsUsed` = 最近一次复核**实际**用到的
         候选数与每候选模拟数 (0 = 还没跑过)。
       ================================================================
    */
    int       verifyCands = 2;       /* 复核候选数 (含定招), 夹在 [2,8] */
    int       verifyCandsUsed = 0;   /* 最近一次复核实际用到的候选数 (0 = 还没跑过) */
    int       verifySimsUsed = 0;    /* 最近一次复核每候选的模拟数 (0 = 还没跑过) */
    long long verifyRuns = 0;
    long long verifySwaps = 0;
    /* 返回复核之后的定招 (通常就是传进来的 chosenID) */
    int verifyDecision(int rootID, int chosenID, int simulations);

    /* ================================================================
     *  [2026-12-24 P2] **"搜索看不到吃子序列" 的两个最便宜的修法** (默认全关)
     * ================================================================
     *  证据 (`docs/ppo_vs_distill_split_2026_12.md` §13):
     *    * 对 ab-3 的负局里 **76% 净亏 ≥1 子、均值 −1.41**（胜局 +0.45）⇒ 输法是
     *      "先丢子再被杀"; 材料差随模拟数单调改善（−1.7 → −1.2 → −0.3 → +0.1）
     *      ⇒ **丢子来自搜索看不到吃子序列**（我们的叶子是静态评估、**没有静态搜索**;
     *      `ABAgent` 自带 `quiescenceSearch`，所以它同样的毫秒数里能看穿 2~3 步交换）。
     *    * AlphaXiang 的对照读数：他们在叶子加 **mate-1 终止态扩展** + 根层 mate-1 护栏,
     *      **零训练**把 d5 从 16.7% 抬到 47.5%（根护栏只触发 7/100 局 ⇒ 收益主要在**叶子**）。
     *
     *  本项实现两件**终止态精确判定**（不是"再做一个估值近似" —— 那正是 Q1 被否掉的原因）：
     *
     *   1. `leafMate1`：`evaluateLeaf` 里, 叶子走棋方**有一步杀** ⇒ 直接返回 +0.95
     *      （跳过网络前向）。它补的正是"静态评估把一步杀局面当普通局面"的洞。
     *      代价：每个叶子一次 1 层走法枚举 + 逐步试走判定（实测见下）。
     *   2. `rootMate1Guard`：根上**定招之后**再检查一次 —— 如果走完这一手**对手有一步杀**，
     *      就按访问数从大到小找第一手"走完对手没有一步杀"的候选替换它（全都送杀则保持原判）。
     *      代价：≤ 根孩子数个（~40）× 对手走法数（~40）次试走 —— **只在每次决策一次**,
     *      相对 1600 模拟（~100 ms）可忽略（实测见下）。
     *
     *  ⚠ 两个都**默认关** ⇒ 与改动前逐位相同。读数：`mate1LeafHits` / `guardChecks` /
     *    `guardSwaps` / `guardKept` —— "它到底触发了没有"必须是个数（本仓库的纪律）。
     * ================================================================ */
    bool      leafMate1 = false;
    bool      rootMate1Guard = false;
    long long mate1LeafHits = 0;    /* 叶子处判定出"这一步有杀"的次数 */
    long long mate1Probes = 0;      /* 叶子处真正做了判定（可选: 估代价用） */
    long long guardChecks = 0;      /* 根护栏检查了几个候选 */
    long long guardSwaps = 0;       /* 根护栏换掉了几次定招 */
    long long guardKept = 0;        /* 全部候选都送杀 ⇒ 保持原判的次数 */
    /* 该局面走子方有没有一步杀（会临时改造 chess 并原样还原 —— 调用方无需保存棋盘） */
    bool hasMateInOneFor(int color);
    /* ================================================================
     *  [2026-12-24 S3] 根层 alpha-beta 复核 (默认关 ⇒ 一个字节都不改)
     * ================================================================
     *  `rootAbVerifyK > 0` 时: 取根孩子里**访问数前 k** 的候选, 每个候选让 `ABAgent`
     *  (深度 `rootAbVerifyDepth`) 从**该候选之后的对手位置**搜一次并读根分值;
     *  取分值最高者, 只有它超过定招 `rootAbVerifyMargin` 才改选。
     *  动机 (docs/opt_ledger_2026_12.md §7.5): 这条线的天花板是**搜索深度**
     *  (同权重 100→6400 模拟: 1.7%→59.2%; 对手 ab-3→ab-4: 48.3%→18.3%),
     *  而 MCTS 叶子是静态评估、看不见两层之后的反击 —— AB 恰好只在这种窄而深的地方强。
     *  代价: 每次决策 k 次 AB 搜索 (ab-3 ≈ 11 ms, ab-2 ≈ 4 ms) ⇒ **必须按等时口径评**。
     *  读数: `rootAbChecks / rootAbSwaps / rootAbKept` —— swaps==0 就是"从没改过招"。
     *  ⚠ `rootAbHashBad` 必须恒为 0 (复核后棋盘还原失败会让整局失真)。
     * ================================================================ */
    int   rootAbVerifyK = 0;
    int   rootAbVerifyDepth = 2;
    float rootAbVerifyMargin = 0.0f;
    long long rootAbChecks = 0;
    long long rootAbSwaps = 0;
    long long rootAbKept = 0;
    long long rootAbHashBad = 0;

    /* ================================================================
     *  [2026-11 C3] 候选带宽 (两阶段: 先想 k 个方案, 再在 k 个里论证)
     * ================================================================
     *  动机 (见 chinesechess/docs/agent_optimization_plan_2026_11.md C3): 1600 次模拟摊到 40+ 个
     *  根孩子 ≈ 每个 40 次, 深度上不去。做法: 先跑 `bandWarmupSims` 次不设带宽的模拟,
     *  再按访问数取前 k 个孩子作为**候选带**, 之后根层选择只在带内进行。
     *  **默认关** (candidateBand=0) ⇒ m_band 恒空 ⇒ 与改动前逐位相同。
     *  强不变量: 带开着时**被选中的那一手必定在带内** (带外没有访问)。
     *  ⚠ 带宽只服务当前这一次搜索: selectMove 搜完立刻 `m_band.clear()`。
     * ================================================================ */
    int candidateBand = 0;        /* 0 = 关; k = 带大小 (夹到 32) */
    int bandWarmupSims = 0;       /* 0 = 自动: max(2k, simulations/8) */
    std::vector<int> m_band;      /* 当前这一次搜索的候选带 (空 = 未启用) */
    void buildCandidateBand(int rootID, int k);
    /*
       [C3] 上一次建好的候选带 (只读快照, 供测试/面板断言用)。
       为什么留着它: `m_band` 在搜索结束时就被清空 (它不能跨搜索存在), 而"选中的那一手
       到底在不在带内"是这条机制**唯一**可断言的强不变量 —— 没有快照就只能靠肉眼。
    */
    std::vector<int> m_lastBand;
    const std::vector<int> &lastCandidateBand() const { return m_lastBand; }
    bool inCandidateBand(int id) const;

    /*
     *  调试钩子: 把根的已展开着法按访问数排序打印 (P/Q/N 三列 + 是否吃子)。
     *  用来人工核对"吃子着排第几" —— 这是最省事的单局面定位手段。
     */
    void printSortedRoot(int limit = 10) const;

    /* ----------------------------------------------------------------
     *  自检 (界面"模型自检"面板) —— 契约见 aiagent.h 的 selfCheckReport
     *
     *  报告三类**只读**事实 (一律用 `Chess` 的副本试算, 绝不碰 this->chess, 也不改
     *  任何搜索状态):
     *
     *   1. **表示健康度** —— 状态平面布局、规则上下文到底可不可观测、动作编码是不是
     *      双射。这一层是本 agent 与 90 维老编码的分水岭: 老编码下"同一盘面的第 2 次
     *      与第 3 次出现 (第 3 次直接判和)"逐字节不可分 ⇒ V(s) 不是 s 的函数,
     *      Bellman 备份的前提就破了。用"标准开局"这份**确定性**样本算一次, 于是它
     *      与训练进度无关, 面板一打开就有数 (对照: DQN 的"动作别名"只能靠对局累计
     *      统计, 训练期间一直显示 0)。
     *
     *   2. **根搜索判读** —— 根上的 孩子/ΣN/覆盖率/top1 份额/访问熵/KL(访问||先验)。
     *      面板里最有用的一节: 模拟数不比分支数大多少时, 每个孩子恰好拿到 1 次访问,
     *      策略目标退化成"我自己先验前 N 名上的均匀分布" ⇒ 搜索对目标的信息量是零
     *      (推导与实测见 chessboard.cpp 的 BG_TRAIN_SIMS: 20 次模拟对 38.7 个分支)。
     *      只在 `currentRoot() >= 0` 时读现有树的读数, **不起新搜索**。
     *
     *   3. **训练/规格口径** —— PUCT 常数/折扣/学习率/回放规模、PBRS 塑形与显式材质
     *      奖励是否**重复计账**、根噪声在评测路径上是否关闭、树复用命中率、MoE 专家
     *      负载 (路由塌陷)、最近一次 loss。参数量只报**容量**, 不报棋力。
     *
     *  刻意**不**报"棋力": 面板能回答的是"这个模型值不值得继续训", 而不是"它有多强"。
     *  后者只有带 95% 区间的锚点对局 (bench_anchor) 能回答 —— 末行写明了这一点。
     * ---------------------------------------------------------------- */
    std::string selfCheckReport() const override;

    /* ----------------------------------------------------------------
     *  自对弈 -> 回放池 -> 多 epoch 批量学习 (P3 + P4, 2026-09)
     *
     *  旧路径是"一整条轨迹做完折现回报, 然后逐步 trainStep" —— 每条样本恰好被用一次,
     *  而且每次都单独跑一遍全参数优化器 (实测优化器占一步的 66%)。
     *  新路径把样本推进回放池, 每次从池里采样 batchSize 条、过 epochs 遍, 梯度累积后
     *  只做一次优化器更新。实测: 一局 100 步, 2.3 倍便宜的同时更新次数还从 100 涨到
     *  128 (rl/ppo.h 里算了这笔账)。
     * ---------------------------------------------------------------- */
    /* 每次学习的批大小 / 过几遍 */
    int replayBatchSize = 64;
    int replayEpochs = 2;
    /*
       [2026-09] 每局自对弈结束后做几次"批学习" (默认 1 = 与改动前逐位一致)。
       `RL::PPO::learnFromReplay(batch, epochs, lr)` 无论抽多少样本都**只调一次优化器**
       (见 rl/ppo.cpp 的 applyGradients), 所以"一局 = 1 步 RMSProp"; 一次 20 局的会话
       总共只有约 20 步 —— 而每步的位移又被逐张量 L2 归一化定死成 ~lr (见
       rl/optimize.h 与 net.hpp 的 clipGrad), 于是"把损失乘一个常数"这类手段在这里
       **完全无效**, 唯一能改变"一局走多远"的就是步数。

       这与 SAC 那一轮定位到的主缺陷 (目标网 20 局只移动 2~4%) 是同一类问题:
       学习节拍相对于会话长度太小。设成 K 表示每局把池子里的经验过 K 个批
       (每个批都重新抽样), 用来做 A/B; 判据见 chinesechess/docs/train_ppo_optimization_2026_09.md。
    */
    int learnStepsPerEpisode = 1;
    /*
       ================================================================
       [2026-11 D2] `reuseTarget`: 每新增一条样本要被学几次 (节拍与产出解耦)
       ================================================================
       与 `learnStepsPerEpisode` 的分工 (三档优先级, 从上到下):
         1. `learnStepsPerEpisode > 1` ⇒ 显式步数覆盖 (既有语义, 手工 A/B 用);
         2. `reuseTarget > 1`         ⇒ 按本局产出算 ceil(reuseTarget × adds / (批 × epoch));
         3. 两者都是默认值            ⇒ 1 步 (**与改动前逐位相同**)。
       ⚠ 判据是 `> 1` 不是 `> 0`: 前者的默认值就是 1, 用"非零"表达"显式覆盖"会让本项
         永远被短路 (第一版就是这么错的, 实测 `--reuse-target=4` 时 R 仍是 1.07)。

       为什么需要这个量 (本轮实测): 默认配置下
           R = (64 × 2 × 1) / 120 = **1.07**    ← 每份数据平均只被看一次
       而生成/重放的实测成本是 **1101 ms/条 vs 41 ms/draw = 26.9×** (D0.2, 400 sims 口径),
       所以把 R 抬到 4~8 是"用 4%~17% 的墙钟换 3.7 倍复用"。

       两条必须一起看的代价:
         * `R=4.27` 时 **clip 坐标 38.4%** (D0.3) ⇒ 提高复用与信任域互相抵消, 要配 D5;
         * steps 同时是"优化器步数" ⇒ 它也是唯一能改变"一次会话走多远"的杠杆
           (逐张量 L2 归一化让每步位移恒为 ~lr), 所以这一项一次买到两件事。
       默认 1 = 与改动前逐位相同 (120 条入池时 ceil(120/128) = 1)。
    */
    int reuseTarget = 1;

    /*
       左右镜像数据增广 (P6, 见上面 mirrorCell 的说明): 每一条样本进池时, 顺手把
       (state, 动作下标, 价值目标) 整体翻一下再存一份。

       代价是回放池的消耗速度翻倍 (learner 每轮抽 64 条, 其中一半是镜像样本),
       换来的是同一局自对弈产生的**有效数据量翻倍** —— 而生成一局样本实测约 2.4 s,
       重放一条约 20 ms, 镜像一条只是几次内存拷贝, 这笔账非常划算。
       关掉它 (`= false`) 可以得到严格未增广的对照组。
    */
    bool mirrorAugment = true;

    /*
        R1 A/B 开关 (2026-09, 默认 true = 稀疏路径: 策略头只算合法列)。

        false 复现 **R1 之前**的口径: 全量策略前向, 而且先验**直接用原始概率**
        (`p_full(a)`, 合法集上的质量 Z 没有被除掉)。

        为什么要留这个开关: R1 的两条路径在"合法动作之间的相对大小"上完全一致
        (所以展开顺序不变), 但**先验的绝对尺度**不同 —— 稀疏路径给的是"在合法集上
        归一化"的概率, 比原始 p_full 大了 1/Z 倍, 而 PUCT 的探索项 `c_puct·P·√N/(1+n)`
        对 P 是线性的, 于是等于把 c_puct 乘了 1/Z。同权重、同局面、只改这一处的配对
        A/B (bench_policy_agreement --ab=1) 才能把"选点变了多少"量出来, 而不是靠
        "两次运行的聚合一致率差不多"这种弱证据。
    */
    bool sparsePolicyHead = true;

    /*
       ================================================================
       [2026-10 第五轮] ★Z1: 节点先验缓存 (默认开)
       ================================================================
       问题 (读代码可见): `pickUntriedByPrior` 每次调用都做一次完整骨干前向
       (`ppo.actionMasked`), 而它**每次展开一个孩子就被调用一次** —— 一个节点有几个
       合法着法就被重算几次 (根节点在 1600 模拟里约 40 次)。每次模拟的前向次数是
       "1 次 actor (选中的节点) + 1 次 critic (新建的孩子)", 其中 **actor 那一次里
       绝大多数是同一个局面的重复计算**。

       做法: 把"完整合法集 + 其先验"缓存进 `AZNode` (见那里字段的说明),
       首次展开算一次, 之后按**动作下标**查表。

       收益 (推导, 见 chinesechess/docs/expert_search_optimization_plan_2026_10.md §5.1):
       N 次模拟的骨干前向从 `2N` 降到 `N + D` (D = 树里被展开过的节点数),
       D 由搜索树形状决定 ⇒ 约 1.4~1.6× (上界 2×)。D 可通过下面的
       `azPriorCacheMisses()` (它就是"真正做了前向的节点数") 直接读出来。

       ⚠ 默认开的前提是"**逐位不变**": 选中动作与 prior 都不该变。判据:
       `azPriorCache=false` 与 `true` 两臂在同一 seed 下的决策/访问分布应相同
       (A/B 用 `setAzPriorCache()`); 若不同, 说明"合法集不变"这条假设在这条路径上
       不成立, 此时应把它改回 false 并查清原因。
    */
    bool azPriorCache = true;
    long long m_priorCacheHits = 0;
    long long m_priorCacheMisses = 0;
    void setAzPriorCache(bool on) { azPriorCache = on; }
    bool azPriorCacheEnabled() const { return azPriorCache; }

    /*
       ================================================================
        [2026-11 O17] ★Z2: **叶子估值与前向融合** (共享 trunk 专用, 默认关)
       ================================================================
        背景: Z1 之后, 一次模拟的前向次数是 `2N -> N + D`, 但那 `N + D` 里仍有
        一件结构性浪费 —— 新建的孩子**既要价值**(这一次模拟)... 其实不需要:
        它的价值要马上用, 而它的**策略先验要等它自己被展开时才会被用到**, 那可能是
        几十次模拟之后。分离骨干下这两件事必须各跑一次骨干 (两个不同的局面, 无法合并);
        而**共享 trunk 下它们本来就是同一次前向的两个输出** (策略头 + 价值头)。

        做法 (`evaluateLeafAtNode` 里): 共享口径且本开关打开时, 对刚建出来的孩子
        调一次 `PPO::evalLeafShared()` —— **一次骨干前向**同时拿到
           * 叶子价值 (这一模拟要用),
           * 该节点完整合法集上的策略先验 (顺手写进 Z1 的缓存, 之后不再重算)。
        于是每模拟的骨干前向从 `N + D + N` (策略 N 次 + 价值 N 次, 减掉缓存命中)
        降到稳态下的 **1 次/模拟**。

        为什么默认关: 分离骨干上它没有任何作用 (`hasSharedTrunk()` 为假 ⇒ 一行不执行),
        而共享口径下它**会改变"先验是在哪一模拟算出来的"**, 从而改变浮点求和顺序
        (合法集的顺序在创建时与首次展开时相同 ⇒ 数值应当逐位一致, 这一点由
        `test_ppomcts` 的 C8 节断言)。别为了让读数好看而默认打开 —— 先量。

        读数: `fusedLeafEvals()` (真的融合了多少次) 与
        `ppo.sharedTrunk()->trunkForwards` (骨干前向总数) 一起看:
        关 -> 约 2N; 开 -> 约 N。
       ================================================================
    */
    bool fuseLeafEval = false;
    long long m_fusedLeafEvals = 0;
    long long fusedLeafEvals() const { return m_fusedLeafEvals; }
    void resetFusedLeafEvals() { m_fusedLeafEvals = 0; }

    /*
       ================================================================
        [2026-11 C5] **思考头驱动搜索控制** (默认关; 只有共享 trunk + 思考头才有意义)
       ================================================================
        计划 §4 C5 的口径: 同一次前向里的小头, 输出用于 (a) 将军延伸的触发、
        (b) 搜索的豁免/收紧、(c) 候选带过滤; **不作为主损失的目标**。
        本轮落地的是 (c) 里的**候选带宽度**这一条 (控制律写在 selectMove 那一段),
        因为它是这套搜索里代价最直接、又能被断言的一个旋钮:
            k' = clamp(round(k·(0.5 + sharpness)), 1, 2k)
        思考头的训练是**自监督**的 —— 目标来自搜索本身已有的两个量 (训练目标的归一化
        熵 / |价值目标|), 不需要新标签, 也不向策略与价值目标注入任何梯度
        (见 `shared_trunk.hpp` 的 C5 一节, 那里写明了"完全不训练的随机头 = 纯噪声"
        这条判断)。

        读数: `m_thinkControls` (真的按思考信号改了带宽的次数) 与
        `m_lastSharpness / m_lastDecisive` (最近一次的思考信号)。
        关掉时一行都不执行 ⇒ 与 C7 的口径逐位相同。
       ================================================================
    */
    bool thinkControl = false;
    long long m_thinkControls = 0;
    float m_lastSharpness = 0.5f;   /* 0 = 搜索目标平坦, 1 = 一手独大 */
    float m_lastDecisive = 0.5f;    /* 0 = 和棋倾向, 1 = 决胜 */
    int m_lastBandByThink = 0;      /* 最近一次被思考信号改成的带宽 (0 = 没改过) */
    /*
       [2026-11 C5-②] 最近一次被思考信号改成的**复核门槛** (0 = 没改过)。
       候选带宽度与复核门槛是两条**独立**控制律, 各有自己的读数 ——
       同一次决策里两条都开时 `m_thinkControls` 会 +2 (它数的是"控制动作次数")。
    */
    float m_verifyMarginByThink = 0.0f;
    /*
       ================================================================
        [2026-11 C5-③] **将军延伸** (默认关)
       ================================================================
        经典引擎的"将军延伸"是"对将军的着法多搜一层"; 本条搜索是 AZ 式的、**没有深度
        概念**, 所以它在 AZ 里的等价物是: **让走出将军的那几手不被候选带挤出去**。
        触发条件 = 思考头的决胜信号超过阈值; 动作 = 把它们并进根上的候选带;
        代价 = 根上一次 make/unmake 扫描; 读数 = `checkExtensions()`。

        为什么需要显式开关: 它会**改变根的带宽内容**（带内成员多了几个），也就改变了
        搜索树形状。默认关 ⇒ 与 C7 口径逐位相同。
       ================================================================
    */
    bool checkExtension = false;
    float checkExtThreshold = 0.5f;   /* decisive 超过它就触发 */
    long long m_checkExtensions = 0;  /* 累计并进带内的着法数 */
    int m_lastCheckExt = 0;           /* 最近一次加了几个 */
    /* [C5-③ 读数] 最近一次扫描的范围与命中: 扫了几个孩子 / 带外孩子里有几个是将军。
       没有这两个数时, "计数为 0"既可能是"机制没跑"、也可能是"没有可挡的东西"。 */
    int m_checkScanKids = 0;
    int m_checkScanHits = 0;          /* 带外(即已有孩子)里命中几个将军 */
    int m_checkScanUntriedHits = 0;   /* 未展开的着法里命中几个将军 (只作读数) */
    int m_lastUnprotectedChecks = 0;  /* 延伸之后仍被挡在带外的将军着法数 (必须 0) */
    long long checkExtensions() const { return m_checkExtensions; }
    int lastCheckExt() const { return m_lastCheckExt; }
    int checkScanKids() const { return m_checkScanKids; }
    int checkScanHits() const { return m_checkScanHits; }
    int checkScanUntriedHits() const { return m_checkScanUntriedHits; }
    int lastUnprotectedChecks() const { return m_lastUnprotectedChecks; }
    long long thinkControls() const { return m_thinkControls; }
    float lastThinkSharpness() const { return m_lastSharpness; }
    float lastThinkDecisive() const { return m_lastDecisive; }
    int lastBandByThink() const { return m_lastBandByThink; }
    float lastVerifyMarginByThink() const { return m_verifyMarginByThink; }
    /* 命中 = 复用了缓存 (省下一次前向); 未命中 = 真的做了前向 (≈ 被展开过的节点数) */
    long long azPriorCacheHits() const { return m_priorCacheHits; }
    long long azPriorCacheMisses() const { return m_priorCacheMisses; }
    void resetAzPriorCacheStats() { m_priorCacheHits = 0; m_priorCacheMisses = 0; }

    /*
       一局结束: 按折现回报把这条轨迹推进回放池, 池子够大时触发一次批量学习。
       轨迹里的策略目标是稠密的 (RL::Step 只放得下一个 Tensor), 但**进池时立刻转成
       稀疏** —— 长期占内存的是回放池, 不是这条临时轨迹。

       参数是**非 const** 引用: 函数会先把势能塑形原地写进每一手的 reward
       (见 applyPotentialShaping)。轨迹是调用方的局部变量, 用完即弃。

       `legalPerStep` (R2, 可选): 与 trajectory **同步**的"每一手局面的完整合法着法下标"。
       训练侧的稀疏口径需要它才能划出 softmax 的分母 —— 轨迹只带策略目标 (访问分布),
       而访问分布只是合法集的一个**子集**, 拿它当分母等于把没被搜索访问到的合法着法
       从策略里抹掉。不给 = 旧的全量 8100 维口径。
    */
    /*
       `searchValueRoot` / `searchValueValid` ([2026-10 第六轮], 可选):
       最后搜索根节点的 Q（塑形后的值, 与 `finalOutcome` 同一量纲、同一视角）。
       只在 `valueMixSearch > 0` **且** `searchValueValid` 时参与混合:
           target = (1-β)·(终局项) + β·Q_root
       动机: 终局结果是所有学习信号里**最依赖对手强弱**的那一个。跳过它的条件
       （β=0 / 根 Q 无效 / 最后搜索的根与最后走子方不是同一边）都不改任何数值
       ⇒ 默认路径与改动前逐位相同。
    */
    void commitEpisode(std::vector<RL::Step> &trajectory, float finalOutcome,
                       const std::vector<std::vector<int>> *legalPerStep = nullptr,
                       float searchValueRoot = 0.0f,
                       bool searchValueValid = false,
                       /*
                          [2026-11 O6] `finalOutcome` 的**口径开关**:
                          true  = 它已经是"塑形后"的值 (critic 的 -V′, 已含 αΦ)
                                  ⇒ 不再减边界项 Φ(s_end+1);
                          false = 它是未塑形的 -V(s_end+1) ⇒ 照常减 (默认)。
                          为什么需要它: 截断自举 `bootstrapOutcome()` 返回的正是 -V′,
                          而本函数原来**无条件**减 Φ ⇒ 那条路把 Φ 减了两次, 价值目标
                          多出 -γ·α·Φ(s_end+1), 再以 (-γ)^k 沿轨迹交替传播 (看起来像
                          "价值头没学会", 实际是公式错)。
                          默认 false ⇒ 其余调用点逐位不变 (只有自举那两处传 true,
                          且传的是 `truncationBootstrap`, A/B 的另一臂也不动)。
                       */
                       bool outcomeAlreadyShaped = false,
                       /*
                          [2026-11 防黑客] `terminalIsDraw`:
                          true = 这一局是**和棋**。此时 `finalOutcome` 一律被
                                 `drawTerminalValue()` 取代 (默认 0.0f ⇒ 与改动前逐位相同),
                                 因为"和棋值"是口径而不是调用方算出来的数 ——
                                 各调用点各写一遍就会出现"某一条路径忘了给和棋惩罚"。
                          ⚠ 与 `outcomeAlreadyShaped` 的分工: 那个说的是"塑形边界项",
                            这个说的是"和棋口径", 两件事互不替代。
                       */
                       bool terminalIsDraw = false,
                       /*
                          [2026-12-19 §T5] 和棋原因 (`Chess::DrawReason`): 0 非和棋 /
                          1 三次重复 / 2 60 回合无吃子 / **-1 调用方没给** ⇒ 终局方式头记
                          "和·其它"(类 4)。它只喂 `auxEndCoef` 那个头, 不影响价值/势能目标。
                       */
                       int drawReason = -1);

    /*
       ---- 截断局的自举 (2026-09) ----
       自对弈走到手数上限仍未分胜负时, 原来一律 `commitEpisode(traj, 0.0f)` —— 也就是
       告诉 critic "这些局面的回报是 0"。而象棋和棋极多、手数上限又低 (GUI 训练只给
       60 手), 于是**大部分轨迹的价值目标都是 0**, critic 只学得到"和棋"。
       正确的做法是用 bootstrapping: 把最后一步之后的局面交给 critic 估值, 取负号
       换算到最后一步走子方的视角 (此刻轮到对手走, 所以 V 是对手视角的)。
       口径与在线路径 endOnline 完全一致 (那边一直是这么做的), 所以两条路的学习问题
       不再不同。用 truncationBootstrap=false 可回到旧口径做 A/B。
    */
    bool truncationBootstrap = true;
    /* 估值最后一步之后的局面, 返回"最后一步走子方视角"的自举终局值 (clamp 到 ±1) */
    float bootstrapOutcome();

    /*
       R2: 取某个节点的**完整合法着法集** (未展开项 ∪ 已展开孩子的 parentAction)。
       与 pickUntriedByPrior 里那套构造同源, 理由见那里的长注释。
    */
    void legalIndicesOf(int nodeID, std::vector<int> &out) const;

    /* ----------------------------------------------------------------
     *  稀疏 MoE 诊断 (只读, 不参与决策; 给测试与调参用)
     * ---------------------------------------------------------------- */
    int moeExpertCount() const { return ppo.moeExpertCount(); }
    int moeTopK() const { return ppo.moeTopK(); }
    int moeLayerCount() const { return ppo.moeLayerCount(); }
    long long actorParamCount() const { return ppo.actorParamCount(); }
    long long criticParamCount() const { return ppo.criticParamCount(); }
    void moeUsage(std::vector<long long> &out) const { ppo.moeUsage(out); }
    /*
       [2026-10] 按前向来源拆开的专家使用次数 (训练批 / 推理)。判"均衡机制有没有生效"
       必须看**训练侧**那一列 —— 搜索前向在数量上压倒训练批, 只看合计会把"搜索访问到的
       局面分布"当成"训练批的路由分布" (与 SAC 两个 MoE agent 的 moeUsageSplit 同口径)。
    */
    void moeUsageSplit(std::vector<long long> &trainOut,
                       std::vector<long long> &inferOut) const
    {
        ppo.moeUsageSplit(trainOut, inferOut);
    }
    /* 读一份无辅助损失偏置的快照 (每个专家一个 b_i; 没开均衡时为空) */
    void moeBiasSnapshot(std::vector<float> &out) const { ppo.moeBiasSnapshot(out); }
    /*
       [2026-10] 划出"训练批"的边界: 清掉 MoE 门控的批统计 (usageBatch / 门控概率和 /
       输入和 / 前向次数), 保留生命周期累计。
       为什么公开: 训练侧/推理侧的划分靠**批边界**而不是靠 `forward(inference=true)`
       (本工程的搜索路径调的是默认值 false, 靠那个参数划分会得到"推理侧恒为 0")。
       正常调用方不需要它 —— `learnFromReplay` / `learnSelfPlay` / `trainStep` 各自在
       开头调一次。它公开是给**诊断工具**用的: 在"采完数据、开始学习"这个边界上划一刀,
       否则那一段推理前向会被算进第一个训练批里 (读数直接失真, 而且看不出来)。
    */
    void resetMoeBatchStats() { ppo.resetMoeBatchStats(); }
    void resetMoeUsage() { ppo.resetMoeUsage(); }
    /*
       [2026-10] 实时路由探针 (界面呼吸灯; 见 rl/moe_route_probe.hpp 的 MoERouteProbe)。
       [2026-10 第五轮] **两条并列的路**: 棋盘级 MoE 用 `ppo.moeRouteProbe()`, token 级
       MoE 用 `ppo.tokenMoeRouteProbe()`。这支 agent 只注册一个指针给界面, 所以这里按
       骨干分派 —— 少了这个分支, tok-moe 骨干上的灯就永远不亮 (用户报的就是这个)。
    */
    const RL::MoERouteProbe *moeRouteProbe() const
    {
        const RL::MoERouteProbe *p = ppo.moeRouteProbe();
        if (p != nullptr) { return p; }
        return ppo.tokenMoeRouteProbe();
    }
    /*
       ------------------------------------------------------------------
       [2026-10 第五轮 · 诊断] **专家 × 格子** 的路由图与路由纯度
       ------------------------------------------------------------------
       设计文档 §6.10 承诺过、一直没做的那张图。只有"每专家累计 token 计数"时,
       "E 个专家各 1/E" 与 "专家按格子分工" 在读数上完全一样 —— 于是"扩到两层 /
       k=2 / E=8"这种决定没有依据。这里补上两条读数:
         * `tokenMoeCellUsage`: 长度 T*E 的计数表 (行主序 t*E+i), 只统计 actor;
         * `cellHeatmapReport`: 自检面板里的 10 行 × 9 列热图 + 路由纯度
           (随机基线 = 1/E; 明显高于它才叫分工)。
       两者都**只读**, 不进参数/梯度/权重; 没有 token 级 MoE 时返回空/一行"不适用"。
    */
    void tokenMoeCellUsage(std::vector<long long> &out) const { ppo.tokenMoeCellUsage(out); }
    void cellHeatmapReport(std::string &out) const;

    /*
       ----------------------------------------------------------------
       [2026-10] 梯度裁剪口径 (见 rl/optimize.h 的 GradClipMode)
       ----------------------------------------------------------------
       默认是 `GRAD_CLIP_PER_TENSOR_UNIT_NORM` (= 老行为, 逐位不变), 所以不调它
       就什么都不变。`GRAD_CLIP_GLOBAL_NORM` 时 `norm` 是全网范数上限。
       为什么做成 agent 上的 setter: 界面/工具需要在**建网之后、训练之前**统一切换
       (与 `setLossFreeBias` / `enableMlpGate` 同一种接线方式)。
    */
    void setGradClip(int mode, float norm = 1.0f)
    {
        ppo.gradClipMode = mode;
        if (norm > 0.0f) { ppo.gradClipNorm = norm; }
        /* 非 legacy 口径下梯度范数是裁剪本身要用的, 必须打开 */
        if (mode != RL::GRAD_CLIP_PER_TENSOR_UNIT_NORM) { ppo.trackGradNorm = true; }
    }
    /* 打开/关闭"每步读一次梯度范数" (诊断用; 默认关, 见 rl/ppo.h 的说明) */
    void setTrackGradNorm(bool on) { ppo.trackGradNorm = on; }
    bool trackGradNormEnabled() const { return ppo.trackGradNorm; }
    int   gradClipModeValue() const { return ppo.gradClipMode; }
    float gradClipNormValue() const { return ppo.gradClipNorm; }
    /* 最近一次优化器调用**之前**的梯度范数 (只读诊断; 关掉裁剪后判断 lr 的依据) */
    double actorGradNorm() const { return ppo.actorGradNorm; }
    double criticGradNorm() const { return ppo.criticGradNorm; }
    /*
       批边界的"结算": 训练侧计数 + 无辅助损失偏置的控制回路, 必须排在
       `addAuxGradient`/优化器之前。在线三条学习路径各自内部已调;
       **BC 那条路 (`BC::update`) 也从 2026-10 起调它** —— 见 src/bcagent.hpp。
    */
    void finalizeMoeBatch() { ppo.finalizeMoeBatch(); }

    /*
       [2026-10] 两个"专家级旋钮" (位置编码模式 / dropout)。
       与 `setGradClip` 同一种接线方式: 建网之后、训练之前调一次。
         * `posKey`: "1d"(默认) / "2d"(10 行 + 9 列可学) / "rope"(无参数, 相对位置);
         * `dropoutP`: 0 表示关闭 (默认)。
       [2026-10 第五轮] 遍历范围扩到**整条链的每一层**: 除了 MoE 层转发给专家之外,
       `SeqThenMlpExperts` 的 seq trunk (在 MoE 外面) 与 `ConvThenSeq` 的第二层也
       实现了这两个虚函数, 于是它们的位置编码/dropout 现在**真的设得上**。
       两者都返回 bool: **false = 这个骨干没有任何一层支持**,
       所以调用方 (train_bc / train_ppo / 界面) 必须检查返回值并响亮报错,
       而不是"设了却没生效" (本工程被静默不生效咬过多次)。
    */
    bool setExpertPosMode(const std::string &posKey)
    {
        const bool ok = ppo.setExpertPosMode(posKey);
        if (ok) { seqPosKeyUsed = posKey; }
        return ok;
    }
    bool setExpertDropout(float p)
    {
        const bool ok = ppo.setExpertDropout(p);
        if (ok) { expertDropoutUsed = p; }
        return ok;
    }
    std::string posModeInUse() const { return seqPosKeyUsed; }
    float expertDropoutInUse() const { return expertDropoutUsed; }

    /*
       [2026-10] TB 专家的结构读数 (只读; 非 TB 骨干返回 -1 / 0)。
       面板上打它们是为了让"请求的头数 != 实用的头数"这种偏差**当场可见** ——
       这类偏差在本工程里只会表现为"慢 + 容量少", 不报错、不改任何既有读数
       (见 rl/ppo.h 顶部的头数口径修正)。
    */
    int tbHeadsRequested() const { return ppo.tbHeadsRequested(); }
    int tbHeadsUsed() const { return ppo.tbHeadsUsed(); }
    int tbHeadDim() const { return ppo.tbHeadDim(); }
    long long tbAttnElements() const { return ppo.tbAttnElements(); }
    void tbExpertParamBreakdown(long long &attn, long long &ffn, long long &ln) const
    {
        ppo.tbExpertParamBreakdown(attn, ffn, ln);
    }

    /*
       ================================================================
        [2026-12-25] **行为克隆 ↔ 策略目标 的界面联动**
        （用户口径，原话："**行为克隆走 SFT，行为克隆关闭走 RL**"）
       ================================================================
       界面把两件事分开: BC 下拉框 (克隆哪一个 AB) 决定"现在是不是在克隆";
       而**训练用的策略目标**应当跟着它走:
         * **行为克隆 开着** (`hint > 0`, = 老师的 AB 深度) ⇒ **SFT**: `policyObjective = Distill`
           —— 监督蒸馏 (对搜索访问分布的交叉熵), 与 BC 那条路 (模仿 AB 老师) 同一族:
           两者都是**监督**学习, 不是"用回报改策略"。
         * **行为克隆 关着** (`hint == 0`) ⇒ **RL**: `policyObjective = ClippedPpo`
           (真 PPO: 采样动作上的裁剪代理 + GAE), 并同时套上**唯一量到有效的那一配**:
             `ppoAdvSource = 1` (优势基线 = **搜索根 Q**)
             `ppoAdvBeta  = 1.0` (AWR 权重 `exp(clamp(A/β))`)
             `ppoAdvDropBelow = 0.0` (丢弃 A<0 的样本)
             `ppoGaeLambda = 0.95` (λ 扫描里最优那一档)
           读数见 docs/opt_ledger_2026_12.md §1/§0.2: 4 粒 41.8% vs 控制臂 36.1%
           = **+5.7pp (t=3.97)**; 头对头 56.2% 胜 SFT 起点。
         * **未设置** (`hint < 0`, 默认) ⇒ **什么都不改** ⇒ 命令行 / 台架 / 单测路径
           (它们直接调 `train_ppo`/`PPOMCTSAgent`) **逐位不变**。

       为什么是**进程级开关**而不是 per-agent 成员 (与 `Chess::setLongCheckLoses` 同一种做法):
       界面的"主 agent 在线学习"与"后台训练 clone"必须是**同一口径**, 而 clone 是**每轮新建**
       的对象 —— 逐个 agent 去设, 一定会漏一个 (本工程"旋钮打错边、静默没生效"已经踩过好几次)。
       读它的是**训练入口** (`trainSelfPlay` / `beginOnline` / `learnFromSearchStep`),
       不是决策热路径 ⇒ 每次训练入口一次原子读, 零成本。
       ================================================================
    */
    /*
       -1 = 未设置 (默认, 逐位不变); 0 = 行为克隆关 (⇒ RL); >0 = 行为克隆开 (老师深度, ⇒ SFT)。
       进程级 (见上面那段说明) —— 唯一写入点是界面的 BC 下拉框 (ChessBoard::setBcTeacherDepth)
       与 ChessBoard 构造时按初始状态同步一次。
    */
    static std::atomic<int> g_bcTrainingHint;
    static void setBcTrainingHint(int depth)
    {
        g_bcTrainingHint.store(depth, std::memory_order_relaxed);
    }
    static int bcTrainingHint()
    {
        return g_bcTrainingHint.load(std::memory_order_relaxed);
    }
    /*
       把当前 hint 套到 `this` 的 ppo 上, 返回**实际生效**的策略目标 (供日志读)。
       `hint < 0` ⇒ 原样返回, **一个字段都不动**。
    */
    RL::PPO::PolicyObjective applyTrainingObjectiveFromHint();
    /* "现在是 SFT 还是 RL" 的一行人话 (界面/日志用) */
    std::string trainingObjectiveLine() const;
    /*
       [2026-12-26] **critic 现在到底在哪被用到** 的一行人话 (自检面板 / 日志 / 单测读它)。

       为什么必须印: 2026-12-26 把这件事查清了 —— 在默认口径 (`b=1.0` + `--adv-source=searchq`)
       下 **critic 在决策时 0 次前向**(叶子走 `leafHandOnly()`)、**优势基线也不用它**(用搜索根 Q,
       实测退回步数 = 0), 它**只剩"截断局末步自举"一个用途**(`truncationBootstrap`)。
       这么重要的一个事实如果只写在文档里, 面板上就只能看到"有 critic 这个头" ——
       而"它在不在干活"必须由 agent 自己报出来 (本工程对"旋钮没接上/静默失效"的纪律)。
    */
    std::string criticUsageLine() const;

    /* Online training (human-vs-AI) */
    void beginOnline();
    void recordOnline(const Step& s, int color, const RL::Tensor& stateBefore);
    void endOnline(int winner, int myColor);

public:
    PPOMCTSAgent(Chess &chess_,
                 int hiddenDim = 64,
                 float gamma_ = 0.99f,
                 float lr = 0.001f,
                 /*
                    [2026-12] `cpuct` 默认 **1.414f → 0.7f**。
                    为什么：PUCT 的探索项 `c·P·√N/(1+n)` 是**相对 Q 的量级**定的，而 2026-12
                    把叶子估值的手工评估从 `K=400`（量纲错，值 ≈0）修成 `K=2.0` 之后，
                    Q 的量级从 ~1e-3 回到 ±1 —— 同一个 c 现在对应的相对探索强度完全不同。
                    读数（等时 150 ms、配对开局、两侧 b=1.0 K=2.0、同一检查点）：
                      * c=0.7 对 c=1.414 = **81.2%**（16 局 11 胜 1 负 4 和，配对 t=+3.42，
                        材料差 +1.0 [+0.42,+1.55]）；
                      * c=2.5 对 c=1.414 = **25.0%**（1 胜 9 负 6 和，t=−3.74）；
                      * c=0.35 / c=0.5 对锚 c=0.7 = 62.5% / 56.2%（**都不显著**，t=+1.08/+0.55）
                        ⇒ **好区间是 [0.35, 0.7]**，取 0.7 这一端（探索别减太狠）。
                    见 `chinesechess/docs/agent_strength_eval_2026_12.md` §10。
                    ⚠ 界面那一路的构造点 (`makePpomctsVariant`) 显式传 c_puct，
                    所以它另有一处同值改动 + `CHESS_PPO_CPUCT` 覆盖开关。
                 */
                 float cpuct = 0.7f,
                 int expertHidden_ = 64,
                 float moeAuxCoef_ = 0.1f,
                 /* false = 只做搜索/推理的网络 (供多线程分身训练的 worker 用,
                    见 rl/ppo.h 的同名参数)。worker 必须同时把 replayBatchSize 设成 0,
                    否则它会在没有梯度的网络上尝试学习。 */
                 bool withGrad_ = true,
                 /*
                    ---- 骨干 (2026-09) ----
                    这一个类现在支撑**两个界面 agent**:
                      AGENT_PPOMCTS     -> Backbone::TbExperts  (默认, E=4 top-1,
                                           TransformerBlock<16,360> 专家)
                      AGENT_PPOMCTS_MLP -> Backbone::MlpExperts (E=8 top-2, MlpExpert)
                    与 SACAZAgent 支撑 AGENT_SACAZ / AGENT_SACAZ_MOE 是同一种做法:
                    算法、搜索、训练、自检**一份代码**, 差别只在骨干 —— 于是两种骨干
                    可以在界面上直接对弈比较, 而不必维护两份会漂移的实现。
                    默认值是现役骨干, 所以既有调用方 (测试/bench/train_ppo) 行为不变。
                 */
                 RL::PPO::Backbone backbone_ = RL::PPO::Backbone::TbExperts,
                 /*
                    [2026-10-17] **只对 Backbone::ConvDense 生效** (见 rl/ppo.h 的同名参数):
                      convBlocks_      : 残差块数 (0 = PPO_CONV_DENSE_BLOCKS = 6, 比 ConvExperts 的 4 深);
                      convCoordPlanes_ : 是否拼 4 个零参数坐标/区域通道 (true = 23 通道)。
                    两者都带默认值, 所以既有调用方 (测试/bench/train_ppo) 行为逐位不变。
                 */
                 int convBlocks_ = 0,
                 bool convCoordPlanes_ = true,
                 /*
                    [2026-10 第五轮] 只对 Backbone::SeqThenMlpExperts 生效的两个旋钮
                    (见 rl/ppo.h 构造函数那段): seqTokDim_ = trunk token 宽度 (0 =
                    expertHidden_), seqAdaptive_ = 是否插入全局摘要适配层。带默认值 ⇒
                    既有调用方 (测试/bench/train/界面) 行为逐位不变。
                 */
                 int seqTokDim_ = 0,
                 bool seqAdaptive_ = true,
                 /*
                    [2026-10 第五轮] 只对 Backbone::SeqTokenMoe 生效的四个旋钮
                    (见 rl/ppo.h 构造函数那段): tokenMoeE_/K_/LastOnly_/AuxCoef_。
                    带默认值 ⇒ 既有调用方 (测试/bench/train/界面) 行为逐位不变。
                 */
                 int tokenMoeE_ = 4,
                 int tokenMoeK_ = 1,
                 bool tokenMoeLastOnly_ = true,
                 float tokenMoeAuxCoef_ = 0.0f,
                 /*
                    [2026-11 C4/C5] 两个**只对共享 trunk 口径生效**的构造期开关
                    (转交给 `RL::PPO`; 默认都关 ⇒ 既有骨干与只做 O17 时的网逐位相同):
                      hierPolicy_   : 增一个 from 头, 策略概率走 π(from)·π(to|from);
                      thinkingHead_ : 增一个思考头, 输出两个 (0,1) 控制信号。
                 */
                 bool hierPolicy_ = false,
                 bool thinkingHead_ = false,
                 /*
                    [2026-11 M2c] 有界 critic 头 (Tanh 输出层)。必须在构造时给,
                    否则就等于"设了一个已经建好层的开关" (静默 no-op)。默认 false。
                 */
                 bool boundedCriticHead_ = false,
                 /*
                    [2026-12] **只对 Backbone::SeqLoop 生效**的循环深度
                    (见 rl/ppo.h 的 loopK 与 chinesechess/docs/loop_transformer_agent_2026_12.md)。
                    带默认值 0 ⇒ 既有调用方行为逐位不变; SeqLoop 骨干上必须 >= 1,
                    否则 RL::PPO 构造期响亮 abort。
                 */
                 int loopK_ = 0,
                 /*
                    [2026-12-20 R14] conv 骨干的**空间注意力**（每专家 +19 参数），转交
                    `RL::PPO` 的 `convSpatialAttn`。`-1` = 不指定 ⇒ 沿用进程级环境变量
                    `CHESS_CONV_SPATIAL_ATTN`（旧行为，所有既有调用方逐位不变）；
                    `0` = 强制关；`1` = 强制开。
                    为什么要它: 开/关的参数量指纹不同 ⇒ 同一进程里"开注意力"与"不带"的
                    两个 agent 以前**没法共存**（一侧开了会把另一侧的检查点拒载），
                    于是 conv+注意力 vs conv 的配对头对头做不了（R14）。
                 */
                 int spatialAttn_ = -1);

    ~PPOMCTSAgent() = default;

    /* 骨干别名与名字 (自检面板与界面显示用); 见 RL::PPO::Backbone */
    using Backbone = RL::PPO::Backbone;
    static const char *backboneName(Backbone b) { return RL::PPO::backboneName(b); }
    Backbone getBackbone() const { return backbone; }
    /* [2026-12] 循环深度 (Backbone::SeqLoop 才非 0; 工具/自检用) */
    int loopDepth() const { return loopK; }
    /*
       [2026-12-20 R14] 空间注意力**实际生效**的状态 (从建好的网读回来, 不是构造参数回显)。
       非 conv 系骨干恒 false。
    */
    bool spatialAttnInUse() const { return ppo.convSpatialAttnInUse(); }

    /* AgentBase interface */
    Step getBestMove(int color) override;
    std::string getName() const override;
    /*
     * 走子前先"探索环境 + 在线训练一次"再决策 (仿 snakeAI 的决策流程, 见 aiagent.h):
     * 从当前局面用本 agent 的探索策略滚若干步收集经验, 在线训练一次, 然后才走子。
     * 探索期间用 moveForward/moveBack 试走, 结束时会原样回退, 不影响真棋局。
     */
    bool exploreAndTrain(int color, int rolloutSteps,
                         const OpponentPolicy &opponent = OpponentPolicy()) override;
    /* ----------------------------------------------------------------
     *  Public API
     * ---------------------------------------------------------------- */

    /* Select a move using PPO+MCTS search (no exploration during search)
     *  color        : side to move
     *  simulations  : number of MCTS iterations
     *  temp         : temperature for final move selection (0 = argmax) */
    Step selectMove(int color, int simulations,
                    float temp = 0.0f);

    /* Train via self-play using PPO+MCTS:
     *   - At each position, run MCTS guided by PPO
     *   - Sample the move from the MCTS visit distribution
     *   - Store trajectories and train PPO at the end */
    void trainSelfPlay(int episodes, int simulations,
                       int maxMoves = 200, bool verbose = true,
                       float tempRoot = 1.0f, float tempFinal = 0.1f);

    /*
       ================================================================
       [2026-10 第四轮] **训练对手池 (混合对局)**
       ================================================================
       用户口径: "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
       其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。

       语义 (三条, 缺一条就不是这句话的意思):
         * **每局抽一个对手** (而不是每手): "对局数量占 50%" 说的是**局**的比例;
         * 采样 = 一次 `U(0,1)` 落在权重累积区间的那一段 ⇒ MCTS **50%**,
           AB-L1/2/3/4 **各 12.5%** (由 `mctsShare` 与 `abMaxDepth` 参数化,
           默认就是用户口径的 0.5 / 4 档);
         * 用 `RL::Random` (与 `setSeed` 同一颗引擎) ⇒ 同一 seed 下**同一串对手序列**,
           训练可复现 —— 这也是本工程所有随机性的统一口径。

       ⚠ 两条必须写清楚的**边界** (它们决定了这个功能的适用范围):
        1. **对手的手不进学习方的样本**。自对弈里"对手那一半"是学习方自己采样出来的,
           所以记成它的动作转移是 on-policy; 换成真对手之后同一份记录会变成
           "off-policy 却打着 on-policy 的标签" (PPO 要行为策略) ⇒ 那是实打实的偏差。
           所以对手的手**只推进局面**: 学习方自己的转移落在"被真对手应手之后的局面"上,
           回报因此带着对手的影响 —— 这正是"从对手身上学"的内容。
           (与 `OpponentPolicy` 的纪律逐字相同, 见 aiagent.h 顶部。)
        2. **每局换先手** (奇数局对手执红) —— 否则红黑两侧的样本量会不对称,
           而象棋的先手优势很大 (判据与 `bench_agent_arena` 的"交换先后手"同源)。

       默认**关**: 不开时 `trainSelfPlay` 的行为与改动前**逐位相同**
       (不画额外的随机数、不建任何对手实例)。
       (`TrainOpponent` / `OpponentUse` 两个结构定义在成员声明那一段, 见那里的说明。)
    */
    /*
       启用混合对手训练: `mctsShare` 给 MCTS, 剩下的**平分**给深度 1..`abMaxDepth` 的 AB。
       `mctsIterations` 是 MCTS 对手每手的预算 (界面 MCTS agent 是 800, 也是本函数的默认)。
    */
    void enableMixedOpponentTraining(float mctsShare = 0.5f,
                                     int mctsIterations = 800,
                                     int abMaxDepth = 4,
                                     /* [2026-12-19 §T11] 只放深度 >= abMinDepth 的档
                                        (默认 1 ⇒ 与改动前逐位相同) */
                                     int abMinDepth = 1);
    /*
       [2026-10 第七轮] **冻结快照对手**：把一个"已经载入历史权重的 agent 实例"接成
       池子里的一档（`abDepth = -2`，见 `rl/mixed_opponents.hpp` 的约定）。
       为什么要它: "当前最优快照"是最标准的防遗忘对手 —— AB/MCTS 是**脚本型**陪练，
       它们的强度不随你成长；而过去的自己是唯一"会跟着你一起变强"的参照。
       ⚠ 实例必须
           * 绑定**同一个** `Chess`（与 `bench_agent_arena` 的同一条纪律）；
           * 已经载入了权重（`loadModel(prefix)` 成功）；
           * **不学习**（`getBestMove` 本身不训；不要去调 learnFromSearch）。
       份额参与归一化；`weight <= 0` 时按 0.2 处理（避免"加了却永远抽不到"这种静默失效）。
    */
    void addFrozenSnapshotOpponent(const std::string &name, float weight,
                                   const std::shared_ptr<AgentBase> &agent,
                                   int abDepth = -2);
    /* 池子里有没有冻结快照这种条目（读数/测试用） */
    int frozenSnapshotOpponentCount() const;
    void disableMixedOpponentTraining();
    bool mixedOpponentTrainingEnabled() const { return m_mixedOpponents; }
    float mixedOpponentMctsShare() const { return m_mctsShare; }
    int mixedOpponentMctsSims() const { return m_mctsIterations; }
    /* 混合对局里"抽中过对手"的局数 (对照总对局数就能看出采样有没有生效) */
    int mixedOpponentGames() const { return m_oppGames; }
    /* 学习方进过轨迹的手数 (对手的手不计; 见 m_learnerPlies 的说明) */
    int learnerPlyCount() const { return m_learnerPlies; }
    std::vector<OpponentUse> trainOpponentUsage() const;
    /* 这一手该由对手走吗 (供测试直接核对"换先手"与"对手不进样本"两条边界) */
    int mixedOpponentColorForEpisode(int episode) const
    {
        return (episode % 2 == 0) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }

    /* Warmup: self-play several episodes from current board state (in place) */
    void warmupFromCurrent(int episodes = 5, int simulations = 200,
                           int maxMoves = 200);

    /* Save / Load PPO weights */
    bool saveModel(const std::string &actorPath,
                   const std::string &criticPath);
    bool loadModel(const std::string &actorPath,
                   const std::string &criticPath);

    /* Convenience: save both actor & critic from a single file prefix.
       (e.g., saveModel("model") saves to "model_actor" and "model_critic") */
    bool saveModel(const std::string &filepath);
    bool loadModel(const std::string &filepath);

    /* Statistics */
    int getTotalEpisodes() const { return totalEpisodes; }
    /*
       [2026-11 O5] **提交次数 / 局数** 读数。

       为什么需要它: O5 修的是"判和局被 commitEpisode 提交两次"（样本重复入池、
       势能塑形叠两层、胜率分母虚高）, 而这三条后果**一条都不会报错**。
       修法与断言只在条件那一行 (收尾块只看 RESULT_ONGOING), 谁也保证不了
       以后不会有人加出第二个提交点。所以这里留一个比值:
            commitCalls / totalEpisodes  ⇒  应当 ≈ 1.00
       自对弈里每局恰好提交一次; 明显 >1 就说明又有一局被提交了两次
       (面板与 `selfCheckReport` 都会印这一行)。
       `notifyGameResult / learnFromSearchStep` 不经过 commitEpisode, 所以不受影响。
    */
    long long commitCalls() const { return m_commitCalls; }
    long long m_commitCalls = 0;
    /*
     * 最近一次 trainStep 的 critic 价值 MSE (界面"训练损失曲线"用):
     *   loss = (V(s) - 目标回报)²  —— 与 DQN 报的"平均平方 TD 误差"同类可比。
     * (actor 的交叉熵在 RL::PPO::lastActorLoss 里, 目前不上图。)
     */
    float getLastTrainLoss() const override { return (float)ppo.lastLoss; }
    /*
       actor 的交叉熵 (同一批的批平均)。界面目前只画了 critic 的 MSE —— 只看一半训练:
       策略离"搜索给出的走法"有多远, 是这个量才反映得出来的。留一个只读访问器,
       供诊断程序与后续的曲线接线使用。
    */
    float getLastActorLoss() const { return (float)ppo.lastActorLoss; }
    float getWinRate(int color = Stone::COLOR_BLACK) const {
        int idx = (color == Stone::COLOR_BLACK) ? 1 : 0;
        return totalEpisodes > 0 ? (float)totalWins[idx] / totalEpisodes : 0.0f;
    }

    /*
       ================================================================
       [2026-10] 从**自己的搜索**学一次 —— AlphaZero 的核心信号 (与 SAC 同形态)
       ================================================================
       用户实测报的现象: "PPO agent 不勾选走子预训练, 似乎无法使得 MOE 负载均衡,
       也没有 LOSS 曲线"。代码上确实如此, 而且根因与当年 SAC 被投诉的是**同一个洞**:
         * 界面的 per-move 学习**只**由 preTrainThenDecide 的 rollout 驱动, 而它被
           "走子前先探索+预训练"勾选框短路;
         * PPO 的 rollout 样本策略目标是**采样动作 one-hot**(见 exploreAndTrain 的
           onTrans), 搜索算出来的 π_MCTS 在真实决策里一次都没用上;
         * 没有训练批 ⇒ MoE 的均衡机制(辅助损失/无损失偏置)没有批可更新 ⇒ 面板上
           "负载均衡"根本不会发生; 损失曲线也没有点。
       本方法把"已经花掉的几千次模拟算出来的那棵树"接进学习回路: 每次**真实决策**
       之后, 把 (s, π_MCTS, 合法集, 采集时策略概率, 自举价值目标) 作为一条**软目标**
       样本入回放池 (RL::PPO::ReplaySample), 再走一次 `learnFromReplay(batch, epochs)`。
       损失**仍是 PPO 的**: 软目标交叉熵 + 价值 MSE + 用采集时概率 `oldProb` 做 ratio
       裁剪 (信任域)。这不是 SAC 那种 off-policy 最大熵 actor, 也不引入新算法 ——
       本工程后台训练的 `commitEpisode → learnFromReplay` 一直就是这么学的。
       价值目标的口径与 rollout 完全一致 (含势能塑形与截断自举), 见 .cpp 的实现。

       ⚠ **默认关**: 直接 `selectMove()` 的工具/测试 (test_ppomcts 等) 行为与改动前
       逐位相同。界面在"决策收尾"里按条件打开 (见 chessboard.h 的
       finishDecisionSearchPPO): 只在"本手没有 rollout"(勾选框关 + 探索步数>0)、
       且对弈模式/角色允许学习、且不在问对手时打开 —— 勾选框开着时由 rollout 那条
       路径学, 不重复一次更新。
       ⚠ 回放池不足一个批 (replayBatchSize, 默认 64) 时只入池不更新 —— 与
       commitEpisode 的同一条约定 (不做"1 条样本学一次"的旁路)。
    */
    bool learnFromSearch = false;
    /*
       ================================================================
       [2026-11 Q2] recordDecisionSamples —— 只**记录**真实决策样本, 不立刻学
       ================================================================
       现象 (与 SACAZ 那一支 2026-10 修过的是同一条事故): `notifyGameResult` 只认
       `isDecision` 样本 (`ppomcts_agent.cpp` 的终局回填段), 而那个标记**只有**
       `learnFromSearchStep` 会置位。于是界面把"走子前先探索+预训练"勾上时
       (`finishDecisionSearchPPO` 的闸门含 `!m_preTrainEnabled`), 池里一条决策样本都没有
       ⇒ 人机对弈的输赢**整局被丢掉**, 而日志只会说"没有可挂的真实决策样本"。

       做法 (照 SACAZ 的 `recordDecisionSamples`, 同一条解耦): 把"记录"与"学一次"分开 ——
       打开它之后每步决策照样入池一条 (含 π_MCTS 软目标 + legalIdx + oldProb),
       但**不调 learnFromReplay**。代价 = 一次编码 + 一次 π 拷贝。

       默认 false = 与改动前逐位相同 (直接调 selectMove 的测试/工具不受影响)。
       界面在 `finishDecisionSearchPPO` 里按 `searchLearningEnabled()` 打开 —— 那意味着
       池里会多出"每手一条"的决策样本 (池内容因此变化, 这是本项的预期行为, 不是副作用)。
       ⚠ 记录而不学的时候, 那些样本要等**下一次**真正的批学习才会被训练;
       若整个会话都没有别的学习触发点, 它们只是在池里躺着 (受容量限制) —— 那仍比丢掉好,
       但别误以为在学 (面板的 `数据利用` 行会显示入池却没有 draws 增长)。
    */
    bool recordDecisionSamples = false;
    /* 一个真实决策 -> 一条软目标样本 (+ 池子够大时一次批更新)。
       `learn = false` 时只入池、不更新 (见 `recordDecisionSamples`)。
       返回 true = 这次真的发生了一次优化器更新 (界面据此上报损失)。 */
    bool learnFromSearchStep(int color, int actionIdx, const Step &step,
                             const RL::Tensor &piVisit, bool learn = true);
    /*
       终局回填 (与 SAC 的 notifyGameResult 同一条通道): 把"这一局的结果"挂到
       **最后一条真实决策样本**上 (改它的价值目标, 并触发一次回放批更新)。
       返回 true = 接住了 (真的改写了样本); 幂等: 那条样本已经带终局就直接返回 true。
       ⚠ 前提: 调用时棋盘停在终局那一手**之后** (ChessBoard::notifyHumanGameEnd 的
       三个调用点全部满足 —— 终局值走 outcomeForMover, 不需要棋盘本身)。
    */
    bool notifyGameResult(int chessResult, int perspective) override;
    /* 优化器更新次数 (reportLearnedLoss 模板按名字取; 与 SAC 同名) */
    int getLearnSteps() const { return learnSteps; }
    /* 测试/诊断: 最后一条"真实决策样本"的 (reward, done)。只读, 不改任何状态。 */
    bool lastDecisionSample(float &reward, bool &done) const;

    /* ================================================================
     *  [2026-10 第六轮] 训练侧防漂移的接线口 (全部默认关; 见成员那一节的说明)
     * ================================================================
     *  `enablePfsp` 只改"混合对手池的权重怎么算", 不碰采样器本身:
     *  采样仍然是每局一次 U(0,1) 落在累积权重区间上 ⇒ 同一 seed 下对手序列
     *  与"每 N 局重排一次"的边界一起可复现。
     *  ⚠ 池子为空 (= 纯自对弈) 时它是**空操作**; 关掉时训练路径一行额外代码都不执行。
     */
    void enablePfsp(bool on, float eta = 2.0f, float mctsFloor = 0.5f,
                    float minShare = 0.05f, int refreshGames = 1);
    bool pfspOn() const { return pfspEnabled; }
    /*
       按当前逐对手统计重排一遍权重（纯函数 `RL::MixedPool::pfspWeights`）。
       实现在 `ppo_train_opponents.cpp`（与池子构造同一个 TU）。
       池子为空 ⇒ 空操作；`pfspEnabled == false` 时**不要**调它（否则会改权重）。
    */
    void refreshOpponentWeightsPfsp();
    /*
       样本过滤 / 价值目标混合的 setter (理由与量纲见上面成员那一节)。
       `top1Share <= 0` / `valueAbs <= 0` / `mix <= 0` 一律表示"关"。
    */
    void setSampleFilter(float top1Share, float valueAbs);
    void setValueMixSearch(float mix);
    /* 本轮累计的"入池 / 被过滤"样本数 (过滤关着时 filteredSamples 恒为 0) */
    long long keptSampleCount() const { return keptSamples; }
    long long filteredSampleCount() const { return filteredSamples; }
    void resetSampleCounters() { keptSamples = 0; filteredSamples = 0; }

    /*
       ================================================================
       [2026-11 Q6] 设备/口径读数: "这次到底在 GPU 上算, 还是在 CPU 上算"
       ================================================================
       为什么必须是个**可打印的字符串**而不是一个 bool: 这台机器上"有设备"和
       "走设备路径"是两件事 (后者还要求骨干是 TB-MoE 三段结构、非共享 trunk、
       非分层/思考头 —— 见 `rl/gpu/ppo.hpp` 的 detect3)。而且设备路径与 CPU 路径
       **学的不是同一个问题** (设备路径不读 legalIdx/oldProb, 见 Q5):
       全量 8100 softmax + 纯交叉熵 vs 合法列 masked softmax + 裁剪代理目标。
       所以面板/日志里唯一能解释"这批读数属于哪套口径"的证据就是这一行。
         * `gpuDevice()`        —— 设备摘要 + 本 agent 的设备学习开关 (构造时定下);
         * `gpuLearningActive()` —— PPO 里 `gpuLearn_` 的真值 (可能就是 false);
         * `gpuLearnSteps()`    —— 真正走了设备整批路径的更新次数 (运行期累计)。
    */
    const std::string& gpuDevice() const { return m_gpuDevice; }
    bool gpuLearningActive() const { return ppo.gpuLearningEnabled(); }
    long long gpuLearnSteps() const { return ppo.gpuLearnSteps(); }
    std::string m_gpuDevice;
};

/*
 *  ================================================================
 *   [2026-12-18 §T2/§T3] 训练口径的**环境变量旋钮**（自由函数；实现在 ppomcts_agent.cpp）
 *  ================================================================
 *  四个变量, 默认全空 ⇒ **一个字节都不改**（与改动前逐位相同）:
 *    CHESS_PPO_AWR_BETA=f     AWR 温度 β (>0 才生效; 见 RL::PPO::awrLearnFromReplay)
 *    CHESS_PPO_AWR_CLIP=f     exp 指数端点裁剪 (默认 5.0)
 *    CHESS_PPO_DRAW_DENSE=f   和棋稠密化系数 (和棋终局值 += f×scoreLastMover)
 *    CHESS_PPO_FAN_BACK=f     fan backward 系数 (分胜负终局 += f×scoreLastMover)
 *  为什么走环境变量: 它们**只影响训练**, 界面/对局里改只会让人以为"棋力变了";
 *  台架 (`bench_agent_arena` / `bench_vs_mcts`) 直接继承进程环境, A/B 只要各设一次。
 *  ⚠ **两个调用点**（都不是可选的）:
 *     1. `ChessBoard::makePpomctsVariant()` —— 界面/实例工厂；
 *     2. 台架自己 —— `bench_agent_arena` 是**直接** `new PPOMCTSAgent(...)`,
 *        不走那个工厂 ⇒ 只写在工厂里的话, 调参那条路上环境变量是**哑的**
 *        (本工程反复记过的"旋钮打下去没反应")。
 *  ⚠ 它必须声明在这个 **Qt 无关** 的头里: `chessboard.h` 会 include `<QWidget>`，
 *    台架编不进去 —— 第一版把它放在 chessboard.h 就栽在这里
 *    (`error C2653: "ChessBoard": 不是类或命名空间名称`)。
 *  ⚠ 生效时**响亮报告**一行 (stderr): 静默改训练口径会变成"同一个 agent 两套数"。
 * ================================================================
 */
void applyTjongTrainingEnv(PPOMCTSAgent *ag);

#endif // PPOMCTS_AGENT_H
