#ifndef EVAGENT_H
#define EVAGENT_H

#include <string>
#include <vector>
#include <array>
#include <chrono>
#include "chess.h"
#include "aiagent.h"
#include "rl/net.hpp"
#include "rl/layer.h"
#include "rl/loss.h"

/*
 * EVABAgent - 学会评估的 Alpha-Beta (Evaluation-network + Alpha-Beta)
 *
 * 设计见 chinesechess/docs/agent_evab_design.md。一句话: 用**搜索**保证棋理正确 (合法性/将杀/
 * 困毙/和棋/时间控制), 用**学习到的评估网络**提供"看得准"的叶子值, 两者用 blend
 * 混合, 于是 blend=0 时它就是"ABAgent + 置换表 + 迭代加深 + 更好的走法排序",
 * blend 随训练爬到 1 时网络接管评估。
 *
 * 用到的现有组件:
 *   RL::Net / RL::Layer<Tanh>      : 价值网络 (1260 -> 48 -> 1)
 *   RL::Loss::MSE::df              : 值回归损失
 *   Net::RMSProp                   : 优化器 (mini-batch: 逐样本累积梯度后更新一次)
 *   RL::Tensor + rl/simd_ops.hpp   : 1260 维 GEMV 走 SIMD 快路径 (~6 us/次评估)
 *   Chess::sample                  : 只产生合法走法的生成器
 *   Chess::evaluate()              : 手工评估, 作为引导基线
 *   Chess::computeHash / isRepetition / getResult : 置换表键 与 和棋判定
 */
class EVABAgent : public AgentBase
{
public:
    /* ---- 状态编码: 7 种棋子 x 2 方 x 90 格 ---- */
    static constexpr int PLANES = 17;
    static constexpr int CELLS = 90;
    /* 14 个棋子平面 + 3 个规则上下文 (无吃子进度/重复次数/将军), 见 src/chessstate.h */
    static constexpr int PLANE_HALFMOVE = 14;
    static constexpr int PLANE_REPEAT   = 15;
    static constexpr int PLANE_CHECK    = 16;
    static constexpr int STATE_DIM = PLANES * CELLS;   /* 1530 */

    /* 终局分值: 与 (-1,1) 的正常评估拉开距离, 保证"将杀优先于一切" */
    static constexpr double MATE = 1000.0;
    /* 无胜负时的搜索无穷大 */
    static constexpr double INF = 1e9;
    /*
     * 零宽窗口的宽度。
     *
     * ⚠ 这个常量是 2026-10 第二轮量出来的一个**真错**: 经典引擎用整数分 (centipawn),
     * 所以"零窗"写成 `alpha + 1` 就够了; 而 EVAB 的分数被压在 (-1,1) 上, 1.0 等于
     * **半个搜索区间** —— 于是 PVS 的"先零窗问一句"和期望窗口的 ±0.25 都几乎不剪枝
     * (实测: 开/关 PVS 的节点数一模一样 40 014, 窗口重搜次数恒为 0)。
     * 正确做法: 零窗宽度取远小于分数的分辨率 (1e-6), 期望窗口取 (~0.02), 并按 4x 加宽。
     */
    static constexpr double WINDOW_EPS = 1e-6;
    /* 手工评估 -> (-1,1) 的压缩尺度 (见设计文档第四节) */
    static constexpr float EVAL_SCALE = 3.0f;

    /* 置换表条目 */
    struct TTEntry {
        unsigned long long key;   /* 完整键 (桶下标只用低若干位, 碰撞靠它否决) */
        double score;             /* 用 double: 与搜索里的分数同精度 (float 会让边界比较翻转) */
        int id;                   /* 走法: 起点棋子 id */
        int nextId;               /* 走法: 被吃子 id (ID_NONE = -1) */
        short depth;              /* 剩余深度 (-1 = 空条目) */
        unsigned char flag;       /* 0 = 空, 1 = EXACT, 2 = LOWER, 3 = UPPER */
        signed char fromCell;     /* 起点格 = x*9+y */
        signed char toCell;       /* 终点格 = x*9+y */
        /*
           [2026-11 O15] 这一条目是在**哪一代评估口径**下搜出来的。

           原来"blend 一变就整表 clearTT()": 那条规则保证条目不会跨口径被误用, 代价是
           每爬一次 blend 就要写 524288 个条目 (≈16.8 MB), 而跨手复用 (本类明确记为
           收益: "对手的应手正是我们上一手搜过的子树") 当场全部作废 ——
           两条规则互相抵消, 谁也没得到好处。
           现在: `gen != m_ttGen` 的条目等同于空 (不参与探测, 可被直接覆盖),
           于是口径变了只是"旧条目过期", 不需要写整张表。
           放在结构体末尾正好落进原来的 padding (8+8+4+4+2+1+1+1=29 → 30, 仍 32 字节),
           `sizeof(TTEntry)` 不变。
        */
        unsigned char gen = 0;

        /*
           [2026-11 O15] **显式的"空条目"构造**。

           为什么必须写: 构造函数里 `m_tt.assign(TT_BUCKETS*2, TTEntry())` 走的是
           **值初始化**; 而本结构体一旦有默认成员初始化器 (`gen = 0`), 值初始化就变成
           "调用隐式默认构造 + 不碰其他成员" ⇒ `depth` / `key` / `flag` 是**未初始化**
           的栈/堆残值。原来的代码没有踩到这一点是靠运气: 空条目的 marker 正是
           `depth == -1`, 而 0 或垃圾值可能被读成"有效条目"。
           现在把 marker 显式写在构造里 ⇒ "新表 = 全部空条目" 有保证。
           (`gen = 0` 是第二道保险: 0 永远不等于 `m_ttGen`(从 1 开始), 所以即便
           有人复制了一份脏内存, 也进不了探测。)
        */
        TTEntry() : key(0), score(0.0), id(0), nextId(Stone::ID_NONE),
                    depth(-1), flag(0), fromCell(0), toCell(0), gen(0) {}
    };
    /*
     * 平表 + 2 路桶 (2026-10 第二轮优化)。
     *
     * 原来用 `std::unordered_map<unsigned long long, TTEntry>`:
     *   * 每个节点一次哈希查找 (≈30~50 ns, 还带 cache miss);
     *   * 命中率 16% ⇒ 84% 的节点是**插入**, 而 unordered_map 的插入是一次
     *     malloc + 链表挂接 —— 一个 depth-5 搜索 (11 万节点) 就是十几万次分配;
     *   * 超 40 万项时整体 clear(), 而且 getBestMove() 每手都清空 —— 跨手信息全丢。
     * 换成定长数组后: 桶下标 = key & mask (一条 and), 命中/插入都是一次内存写,
     * 条目里带完整 key 所以碰撞会被否决 (不会返回别的局面的分数)。
     * 桶的内存量: 1<<18 个桶 x 2 项 x 32 B = 16 MB。
     */
    static constexpr std::size_t TT_BUCKETS = (std::size_t)1 << 18;

    /* 自对弈样本 */
    struct Sample {
        RL::Tensor state;
        float target;
    };

public:
    Chess &chess;
    RL::Net valueNet;

    /*
     * 学习评估与手工评估的混合比例。
     *   0.0 -> 叶子 = tanh(手工评估/S), 行为等价于 ABAgent (但搜索更强)
     *   1.0 -> 叶子 = 价值网络输出
     *
     * **它不再是"永远 0"**: 每次成功的在线更新之后 blend 会向 blendMax 爬一步
     * (见 exploreAndTrain 里的阶梯), 回滚时退回去。以前这里只有初值 0、没有任何
     * 地方改它, 于是界面上那个"learned eval"其实一次都没参与过决策 —— 实测
     * (build/evab_probe2.cpp) 20 次在线更新里网络输出只动了 1.4e-4, 而 blend 恒为 0。
     */
    float blend;
    /*
     * blend 的爬升上限与每步增量 (见 exploreAndTrain)。
     * 上限取 0.3 而不是 1.0 有两个实测理由:
     *   1. 网络是**照着"0.5 手工评估 + 0.5 搜索评分"训练的**, 训好之后它本来就
     *      接近手工评估 (实测 |net-hand| ≈ 0.02), 再往上加权重买不到多少差别;
     *   2. 只要 blend > 0, 叶子评估就要跑一次网络前向 (1260->48->1 ≈ 60k MAC,
     *      而手工评估只有几十次运算) —— 实测 depth=5 时 blend=0 是 60 ms/步,
     *      blend=0.5 是 724~858 ms/步 (12~14 倍)。**评估变贵 = 搜索变浅**,
     *      所以让网络"接管评估"在当前实现下是亏的。
     */
    float blendMax;
    float blendStep;
    /* 搜索预算: 深度上限 + 时间上限 (毫秒, 0 = 不限时) */
    int maxDepth;
    long long timeBudgetMs;
    /*
     * 置换表是否**每手清空** (对照臂, 默认 false = 跨手保留)。
     * 改动前的实现是每手 clear() —— 上一手搜过的子树在下一手全丢。保留的理由是
     * 标准的: 条目带完整 key, 换局面也读不错; 而且对手的应手正是我们上一手
     * 搜过的子树。test_evab profile 的"连续 10 手"一节量了这个差。
     */
    bool clearTTPerMove;

    /*
     * ---- 三个"剪枝/延伸"开关 (2026-10 第四轮, 默认全开) ----
     * 每一个都配一个 A/B 开关: 它们的收益是"等时更深", 而代价是可能错过杀棋,
     * 所以必须能被单独关掉复测 (test_evab profile 的开关那一节)。
     *   usePVS            : 主变例搜索 —— 先零窗试搜, fail-high 再全窗重搜
     *                       (根节点与内部节点都是: 第一个走法全窗, 其余零窗);
     *   useLMR            : 迟走法削减 —— 靠后的静着法先少搜一层, fail-high 再补;
     *   useCheckExtension : 将军延伸 —— 被将时多搜一层 (被将的路线不能靠"评估"蒙);
     *   useAspiration     : 期望窗口 —— 迭代加深的下一层只搜"上一层结果 ± 窗口",
     *                       fail-high/fail-low 就成倍加宽重搜。**默认关**:
     *                       实测 (depth 5, 同一局面) 开着是 39 255 节点 / 66.0 ms,
     *                       关着是 38 693 节点 / 59.5 ms —— 重搜次数恒为 0, 说明窗口
     *                       压根没失败过, 只是把"精确值"换成了"边界值"(TT 里存
     *                       UPPER/LOWER), 反而拖慢了后续排序。深度上限只有 5~6 层的
     *                       时候这个机制没有发挥空间; 一旦改成"只按时间搜"、迭代加深
     *                       会到 10 层以上, 它才值得重新量一次。
     */
    bool usePVS;
    bool useLMR;
    bool useCheckExtension;
    bool useAspiration;
    /* 期望窗口的初始半宽 (分数空间是 (-1,1) / ±MATE) 与加宽倍数 */
    double aspirationWindow;
    double aspirationWiden;
    /* 期望窗口重搜次数 (诊断: 0 说明窗口从来没失败过, 也就没起作用) */
    long long getAspirationResearches() const { return m_aspirationResearches; }
    /* LMR 的参数: 第几个走法之后开始削减 / 至少多深才削减 */
    int lmrFirstMove;
    int lmrMinDepth;
    /*
     * "探索 + 在线训练"这一轮的**时间上限** (毫秒, 0 = 不限时)。
     * 为什么需要它: 探索的每一步都要跑一次 labelDepth 层的 negamax 当标签, 而界面上
     * "预训步数"默认 64 —— 深度 4 时就是 64 × ~25 ms ≈ 1.6 s, 深度 5 时 ~12 s。
     * 有了时间上限, 步数就变成"上限"而不是"承诺", 单步思考时间可控;
     * 实际滚了多少步会写进 getExploreInfo()。
     */
    long long exploreBudgetMs;
    /* 训练时对局结果标签的权重 (其余权重给 TD-leaf 的搜索根评分) */
    float outcomeWeight;
    /*
     * 在线训练的标签里**手工评估**占的权重 (其余给"更深搜索的根评分")。
     *
     * 为什么这个数是问题: 网络第一级就是"模仿手工评估" (实测 |net−hand| ≈ 0.02),
     * 所以标签里那一半 hand 项**没有携带任何新信息** —— 它只是在教网络"别离开你
     * 已经会的东西"。而搜索标签 (labelDepth 层 negamax 的根评分) 才带着手写评估
     * 没有的深度信息。原实现是 0.5/0.5, 现在默认 0.25/0.75 (test_evab labels 一节
     * 量了"网络离深标签更近了多少")。
     * ⚠ 把它调低会让下面那道 |net−hand| 门控更容易拒绝更新 —— 判据本身也在挡路,
     *   见 chinesechess/docs/agent_evab_design.md §10.8。
     */
    float labelHandWeight;
    /* 训练时以 eps 概率随机走子, 保证自对弈数据的多样性 */
    float exploreEps;
    float learningRate;

public:
    explicit EVABAgent(Chess &chess_, int hiddenDim = 48, int depth = 4,
                       long long budgetMs = 0);

    /* AgentBase */
    Step getBestMove(int color) override;
    std::string getName() const override;

    /*
     * 自检报告 (界面"模型自检"面板的数据源)。
     * 契约见 aiagent.h: **只读、可重复调用、不动棋盘** —— 所以这里只报静态结构
     * 与搜索/训练计数, 不跑搜索、不调 netHandGap() (那个函数会在 this->chess 上
     * 随机试走, 违反只读契约)。
     */
    std::string selfCheckReport() const override;

    /*
     * EVAB 版的"先探索环境 + 预训练再决策"。
     *
     * 它的"探索"本来就是搜索 (迭代加深会把当前局面看到第 maxDepth 层), 所以这里
     * 额外做的是**把这次探索的结果蒸馏回价值网络**: 从当前局面滚若干步, 用搜索的
     * 根评分当 TD-leaf 标签更新一次网络。
     *
     * 保守是刻意的: 实测(见 chinesechess/docs/agent_evab_design.md 8.3)不受约束的在线更新会把
     * 评估带偏、棋力反而下降。因此这里 (a) 目标值向手工评估锚定一半, (b) 更新后
     * 检查网络与手工评估的差距, 超过阈值就**整段回滚**。
     */
    bool exploreAndTrain(int color, int rolloutSteps,
                         const OpponentPolicy &opponent = OpponentPolicy()) override;

    /* 搜索入口: 迭代加深 + alpha-beta; 返回的 Step.valid == false 表示无合法走法 */
    Step search(int color, int depth, long long budgetMs = 0);

    /*
     * 指定走法的搜索评分 (完整窗口), depth 为总层数。
     * 主要用于测试: 用来验证"镜像等价的走法必须得到相同的分数"这条对称性 ——
     * 搜索里任何颜色相关的偏差都会在这里暴露, 而在对局统计里会被淹掉。
     */
    double scoreMove(int color, const Step &s, int depth);

    /* 叶子评估 (当前走棋方视角, (-1,1); 终局为 +/-MATE) */
    double evaluateLeaf(int color);

    /*
     * 用"随机走子 + 手工评估"生成样本, 先把价值网络拉到"不比手工评估差"的起点。
     *
     * 这一步是引导阶梯的第一级, 也是最关键的一级: 直接让一个随机初始化的网络接管
     * 评估 (blend=1) 会把引擎瞬间拉垮 —— 网络的输出和手工评估差着十万八千里,
     * 搜索拿到的叶子值就是噪声。先模仿, 再自举。
     *   positions : 生成多少样本
     *   maxPlies  : 每个局面的最大随机步数
     *   batchSize : 每次参数更新的样本数
     *   epochs    : 遍历样本的轮数
     * 返回最后一个 epoch 的平均绝对误差。
     */
    double pretrainFromHandEval(int positions, int maxPlies,
                                int batchSize = 32, int epochs = 8);

    /*
     * 自对弈训练 (见设计文档第六节)。
     *   games        : 本轮的局数
     *   playDepth    : 对局时搜索深度 (要快)
     *   labelDepth   : 生成 TD-leaf 标签时的搜索深度 (>= playDepth 才会"蒸馏"更深的信息)
     *   maxMoves     : 单局步数上限
     *   batchSize    : 每次参数更新的样本数 (这一项很关键: 把整轮样本攒成一次更新
     *                  等于整轮只走一步梯度, 那是什么都学不到的)
     * 返回本轮的平均 |预测 - 标签|。
     */
    double trainSelfPlay(int games, int playDepth, int labelDepth,
                         int maxMoves, bool verbose, int batchSize = 32);

    bool saveModel(const std::string &path);
    bool loadModel(const std::string &path);

    /*
     * ============================================================
     *  ---- 叶子评估快路径 (2026-10, 第一轮优化) ----
     * ============================================================
     * 事实: 首层是 1530 维 **one-hot** 输入上的稠密 GEMV。一局最多 32 个子 + 3 个
     * 规则平面(常数平面) ⇒ 1530 个输入里只有 ~35 个非零, 98% 的乘加在乘 0。
     * 实测 (test_evab profile): 手工评估 90 ns, 网络评估 **9.3 us** (100x) ——
     * 而 blend>0 时它是搜索里**唯一**的新增成本 (depth5 同一局面: 92 ms -> 1071 ms),
     * 这就是 blend 被压在 0.3 的全部理由 (见上面 blendMax 的注释)。
     *
     * 做法: 首层权重转置成 [in][out] 存一份, 评估时只累加非零列 —— 棋子逐个累加,
     * 规则平面用"整平面权重和"折算 (常数平面 x 权重和 = 逐格累加 90 次), 于是每次
     * 评估 ~35 个 48 维累加而不是 1530x48。**编码也一并省掉** (不需要那份 1530 维
     * 张量了), 只剩 32 个棋子的枚举 + 3 个规则标量。实测 9.3 us -> 0.70 us。
     *
     *   useSparseEval = false 时回退到 valueNet.forward() 的 dense 路径 (对照臂;
     *   两条路径的加法顺序不同, 只差最后几位 —— 见 sparseDenseMaxDiff())。
     */
    bool useSparseEval;
    /*
     * 首层/输出层权重变了之后**必须**调 (dense 路径不需要, 快路径缓存的是转置副本)。
     * 同步点: 构造 / pretrainFromHandEval / trainSelfPlay / exploreAndTrain (含回滚)
     * / loadModel / **任何把 valueNet 赋给另一个实例之后**。漏了一个的后果是
     * "训练完却还在用旧权重评估" —— 不报错、只是白训 (或两个实例各用一份旧权重)。
     */
    void refreshEvalFastPath();
    long long getSparseEvals() const { return m_sparseEvals; }
    /* 快路径 vs dense 前向在若干随机局面上的最大逐元素差 (测试用) */
    double sparseDenseMaxDiff(int samples = 16);

    /*
     * 在线更新前后, 网络与手工评估在若干局面上的平均差距。
     * 用来做"变差就回滚"的判据: 偏离手工评估太远说明网络已经跑飞了。
     */
    double netHandGap(int samples = 24);

    /* 统计 (供测试/UI 报告) */
    long long getNodes() const { return m_nodes; }
    long long getTTProbes() const { return m_ttProbes; }
    long long getTTHits() const { return m_ttHits; }
    long long getTTStores() const { return m_ttStores; }
    int getReachedDepth() const { return m_reachedDepth; }
    long long getLeafEvals() const { return m_leafEvals; }
    /* 最近一次 search() 的根评分 (当前走棋方视角): 训练时用作 TD-leaf 标签 */
    double getLastRootScore() const { return m_lastRootScore; }
    /*
     * 最近一次在线训练 (trainBatch) 的平均绝对误差, 界面的"训练损失曲线"用。
     * 这里用 MAE 而不是 MSE: EVAB 的价值网目标就是"网络分 vs 手写评估分"的差,
     * 报差值的绝对值最直观。
     */
    float getLastTrainLoss() const override { return m_lastLoss; }
    void resetStats();

private:
    /* 搜索状态 */
    std::vector<TTEntry> m_tt;            /* 平表: TT_BUCKETS 个桶 x 2 项 */
    std::vector<Step> m_killers;          /* ply*2 + 0/1 */
    /*
       [2026-11 O16] 历史启发 —— 从 `std::unordered_map<int,int>` 换成**定长数组**。

       键是 `s.id * CELLS + s.nextPos.x*9 + s.nextPos.y` (`historyIndex`), 而
       `s.id` 只有 0..33 (32 个棋子 + 占位), 格子 0..89 ⇒ 值域是 [0, 33*90+89] = [0, 3059]。
       用 unordered_map 的代价全在热路径上: `scoreMoves` 对**每个候选走法**查一次
       (一个节点 ~40 次哈希查找 + 可能的 cache miss), depth 5 的 11 万节点就是百万级;
       而且值涨过 100000 之后要把**整张表**遍历一遍减半 (满载时又是一次 O(n) 抖动)。
       数组版: 一次下标访问, 减半是一次 4096 元素的循环 (每 search 最多几次)。
       `HISTORY_SLOTS` 取 4096 而不是 3060 是为了留余量: 万一将来 `Step.id` 的取值范围
       变了, 越界会是"静默写坏别人"(数组不做越界检查), 所以这里宁可大一点, 并用
       `historyIndex` 里的钳位保证不会越界。
    */
    static constexpr int HISTORY_SLOTS = 4096;
    std::array<int, HISTORY_SLOTS> m_history{};
    std::vector<Step> m_path;             /* 当前搜索路径 (目前未使用) */
    std::chrono::steady_clock::time_point m_deadline;
    bool m_aborted;
    int m_horizon;                        /* 当前迭代加深的层数上限 */
    /* 统计 */
    long long m_nodes;
    long long m_ttProbes;
    long long m_ttHits;
    long long m_ttStores;
    long long m_leafEvals;
    int m_reachedDepth;
    double m_lastRootScore;
    float m_lastLoss = std::numeric_limits<float>::quiet_NaN();  /* 见 getLastTrainLoss */
    /* 平表置换表的记账: 非空条目数 (自检读数) 与"建表时的 blend" (变了就作废) */
    long long m_ttCount = 0;
    float m_ttBlend = 0.0f;
    /*
       [2026-11 O15] 置换表的**评估口径代数**。

       语义: 条目里的 `gen` 只在等于 `m_ttGen` 时才算数。口径变了 (blend 爬动) 就把
       `m_ttGen` 加一 —— 这是一次**整数自增**, 而不是 16.8 MB 的清表。
       为什么这比清表好 (两条都是本类自己的读数/注释推出来的):
         * 跨手复用是明确收益 ("对手的应手正是我们上一手搜过的子树"), 而清表把它
           抹掉了; 过期机制保留"同口径"的条目, 只淘汰不同口径的;
         * 清表是内存带宽动作 (524288 条 × 3 字段), 每次在线更新之后都付一次;
           自增是 O(1)。
       回卷处理: `unsigned char` 用尽 (255 代) 就真清一次表并回到 1 —— 那次清表是
       "必须的", 因为代数空间用完了; 0 保留给"空条目"。
    */
    unsigned char m_ttGen = 1;
    long long m_aspirationResearches = 0;
    /* 网络隐藏层宽度 (在线更新时要按同样的结构造一份备份用于回滚) */
    int m_hiddenDim;
    /* 复用缓冲, 避免每次评估都分配 STATE_DIM 维张量 */
    RL::Tensor m_stateBuf;
    /* ---- 评估快路径的缓存 (refreshEvalFastPath 维护) ---- */
    std::vector<float> m_wT;            /* 首层权重转置 [in][out], STATE_DIM x H */
    std::vector<float> m_bIn;           /* 首层偏置 (H) */
    std::vector<float> m_wOut;          /* 输出层权重 (H) */
    float m_bOut = 0.0f;                /* 输出层偏置 */
    std::vector<float> m_ctxPlaneSum;   /* 3 个规则平面各自的整平面权重和 [3][H] */
    std::vector<float> m_hidden;        /* 评估临时向量 (H) */
    std::vector<float> m_mulBuf;        /* 评估临时向量之二 (H, 常数平面用) */
    long long m_sparseEvals = 0;        /* 快路径评估次数 (自检/测试读数) */

public:
    /*
       公开是为了让测试能断言"状态里确实带规则上下文" (test_evab [1]): 走 4 手可逆循环
       回到同一个局面时, 棋子平面必须逐位相同而规则上下文必须变。
       与 PPOMCTSAgent / DQNABAgent 的 encodeStateFor 一样是公开的 —— 编码是 agent 与
       网络之间的**契约**, 检查它不该需要 friend。
    */
    void encodeCanonical(int color, RL::Tensor &state) const;

private:
    double negamax(int color, int depth, double alpha, double beta, int ply);
    double quiescence(int color, double alpha, double beta, int ply);
    /* 叶子评估的网络值走快路径 (见 useSparseEval / refreshEvalFastPath) */
    double evalNetSparse(int color);
    void clearTT();
    /* [2026-11 O15] 评估口径换代: O(1), 取代"改 blend 就整表 clearTT()" */
    void bumpTtGen();
    void scoreMoves(std::vector<Step*> &steps, int ply, const Step *ttMove);
    void recordKiller(int ply, const Step &s);
    /*
       [2026-11 O16] 历史表下标 —— **必须钳到 [0, HISTORY_SLOTS)**。
       值域本来是 [0, 3060] (s.id ≤ 33, 格子 ≤ 89), 但 `Step` 是公共类型, 谁也不能
       保证以后没有人塞一个更大的 id 进来; 而 `std::array::operator[]` 不做边界检查
       ⇒ 一次越界写就是"静默写坏相邻成员" (最坏是写坏 m_killers 的头部)。
       钳位只在**理论值域之外**才生效, 所以正常路径的行为一个字节都不变。
    */
    int historyIndex(const Step &s) const
    {
        const int idx = s.id * CELLS + (s.nextPos.x * 9 + s.nextPos.y);
        if (idx < 0) { return 0; }
        if (idx >= HISTORY_SLOTS) { return HISTORY_SLOTS - 1; }
        return idx;
    }
    bool timeUp();
    void clearSearchState();
};

#endif // EVAGENT_H
