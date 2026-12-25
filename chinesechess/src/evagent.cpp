#include "evagent.h"

#include "chessstate.h"   /* 完备 Markov 状态的公共实现 (规则上下文/规范格/动作双射) */
#include "rl/simd_ops.hpp"   /* 快路径: 48 维一行的累加走 SIMD 内核 */
#include <algorithm>
#include <cmath>
#include <cstdio>

/*
 * EVABAgent - 实现说明见 evagent.h 与 chinesechess/docs/agent_evab_design.md。
 */

namespace {

/*
   初始化缩放 (1/sqrt(fan_in))。
   `Layer` 的构造函数把权重初始化成 U(-1,1); 而 EVAB 的输入是 1260 维 one-hot
   (一局最多 32 个子 -> 约 32 个 1), 于是第一层 pre-activation 的标准差约
   sqrt(32/3) ≈ 3.3 —— tanh **一开始就饱和**, 网络输出恒为 ±1:
   实测探针 (build/evab_probe2.cpp) 里任意局面的输出都是 0.998, 与手工评估的差距
   |net-hand| ≈ 0.95。这样的网络既学不动 (梯度 ~0) 也帮不上忙 (输出是常数),
   "学习到的评估"从来没有真正生效过。
   按 1/sqrt(fan_in) 缩放一遍把 pre-activation 拉回 ~0.5, 网络才有表达力。
   (同一个修法在 sacazagent.cpp / dqn 系里已经用了。
*/
void scaleLayerInit(RL::Net &net)
{
    for (std::size_t i = 0; i < net.size(); i++) {
        RL::iFcLayer *fc = dynamic_cast<RL::iFcLayer *>(net[i]);
        if (fc == nullptr) {
            continue;
        }
        const float fanIn = (float)(fc->inputDim > 1 ? fc->inputDim : 1);
        const float s = 1.0f / std::sqrt(fanIn);
        for (std::size_t k = 0; k < fc->w.numel(); k++) {
            fc->w[k] *= s;
        }
        for (std::size_t k = 0; k < fc->b.numel(); k++) {
            fc->b[k] *= s;
        }
    }
}

} // namespace

/* ============================================================
 *  构造 / 基本信息
 * ============================================================ */
EVABAgent::EVABAgent(Chess &chess_, int hiddenDim, int depth, long long budgetMs)
    : AgentBase(),
      chess(chess_),
      valueNet(RL::Layer<RL::Tanh>::_(STATE_DIM, hiddenDim, true, true),
               RL::Layer<RL::Tanh>::_(hiddenDim, 1, true, true)),
      blend(0.0f),
      blendMax(0.3f),
      blendStep(0.05f),
      maxDepth(depth),
      timeBudgetMs(budgetMs),
      clearTTPerMove(false),
      usePVS(true),
      useLMR(true),
      useCheckExtension(true),
      useAspiration(false),          /* 实测在这套分数尺度上没有收益, 见头文件的说明 */
      aspirationWindow(0.02),
      aspirationWiden(4.0),
      lmrFirstMove(4),
      lmrMinDepth(3),
      exploreBudgetMs(600),
      outcomeWeight(0.5f),
      labelHandWeight(0.25f),
      exploreEps(0.15f),
      learningRate(0.002f),
      useSparseEval(true),
      m_aborted(false),
      m_horizon(0),
      m_nodes(0),
      m_ttProbes(0),
      m_ttHits(0),
      m_ttStores(0),
      m_leafEvals(0),
      m_reachedDepth(0),
      m_lastRootScore(0.0),
      m_hiddenDim(hiddenDim)
{
    m_stateBuf = RL::Tensor(STATE_DIM, 1);
    m_killers.resize(2 * 64);
    /* 平表置换表: 定长分配 (TT_BUCKETS 个桶 x 2 项), depth = -1 表示空条目 */
    m_tt.assign(TT_BUCKETS * 2, TTEntry());
    for (std::size_t i = 0; i < m_tt.size(); i++) {
        m_tt[i].depth = -1;
        m_tt[i].flag = 0;
        m_tt[i].nextId = Stone::ID_NONE;
    }

    /*
       初始化缩放: 见文件开头 scaleLayerInit 的长注释 —— 不缩放的话网络一上来就
       tanh 饱和, 输出恒为 ±1, "学习到的评估"这件事从来没有真正生效过。
    */
    scaleLayerInit(valueNet);

    /*
       评估快路径: 权重缩放完之后必须刷一遍转置副本, 否则快路径用的是"还没缩放"
       的权重 —— 那种偏差不报错, 只在棋力上表现为 blend=1 时对局崩掉。
    */
    m_hidden.assign((std::size_t)(hiddenDim > 0 ? hiddenDim : 1), 0.0f);
    m_mulBuf.assign((std::size_t)(hiddenDim > 0 ? hiddenDim : 1), 0.0f);
    refreshEvalFastPath();
}

std::string EVABAgent::getName() const
{
    char buf[128];
    /*
       名字里**不放 blend**。它是损失曲线的分线键 (MainWindow::lossSeriesFor 用 agent
       名字建曲线), 而 blend 在训练过程中是会变的 —— 一开始写成 "..., blend=%.2f" 的
       结果是 EVAB 每变一次 blend 就多出一条曲线 (实测一局下来 6 条同名曲线)。
       当前 blend 值照样看得到: 它在 getExploreInfo() 里 ("... blend 0.00->0.05")。
       [2026-12-25] 名字统一成"组件清单"格式, 且与 `agentDisplayName(AGENT_EVAB)`
       **逐字相同** —— 这个名字就是损失曲线的分线键, 与下拉框/报告不同名的话,
       曲线会多出一条"看起来是另一个 agent"的线 (同 reason 见
       chessboard_agentmeta.cpp 的 agentDisplayName 上面那段)。搜索深度仍在
       getExploreInfo() 与自检报告里, 名字里不放它。
    */
    std::snprintf(buf, sizeof(buf), "evab + alpha-beta");
    return buf;
}

void EVABAgent::resetStats()
{
    m_nodes = m_ttProbes = m_ttHits = m_ttStores = m_leafEvals = 0;
    m_reachedDepth = 0;
    m_aspirationResearches = 0;
}

/* ============================================================
 *  状态编码: 规范视角 (轮到谁走, 谁就在"下方")
 * ============================================================ */
void EVABAgent::encodeCanonical(int color, RL::Tensor &state) const
{
    state.fill(0.0f);
    /*
       14 个棋子平面 (规范视角) + **3 个**规则上下文平面 (无吃子/重复/将军), 由公共实现
       写出 (src/chessstate.h) —— 镜像与规则口径都只有一份, 不在这里重写。
       ⚠ 掩码必须显式给 CTX_RULES: 本 agent 的布局是 17 个平面, 而"5 个全写"的那条
       便捷入口会写满 19 个平面 —— 第一版就是那么调的, 结果越界写 180 个 float,
       实测直接堆损坏崩溃 (0xC0000374)。
    */
    ChessState::encodeWithContext(const_cast<Chess &>(chess), color, &state[0], 0,
                                  ChessState::CTX_RULES, true, REWARD_MAX_PLIES);
}

/* ============================================================
 *  叶子评估
 * ============================================================ */

double EVABAgent::evaluateLeaf(int color)
{
    const int over = chess.isGameOver();
    if (over == Stone::COLOR_BLACK) {
        return (color == Stone::COLOR_BLACK) ? MATE : -MATE;
    }
    if (over == Stone::COLOR_RED) {
        return (color == Stone::COLOR_RED) ? MATE : -MATE;
    }

    /*
       blend=0 时**只**要手工评估: 网络一次前向都没发生 (自检面板也是这么报的),
       这一支的行为等价于 "ABAgent + 置换表 + 迭代加深 + 更好的排序"。
    */
    if (blend <= 0.0f) {
        double hand = chess.evaluate();
        if (color == Stone::COLOR_RED) {
            hand = -hand;
        }
        return std::tanh(hand / (double)EVAL_SCALE);
    }

    m_leafEvals++;
    /*
       网络值: 走快路径 (只累加非零列) 还是 dense forward, 由 useSparseEval 决定。
       快路径见 refreshEvalFastPath() 的注释 —— 实测 9.2 us -> 0.77 us。
    */
    double v = 0.0;
    if (useSparseEval) {
        v = evalNetSparse(color);
    } else {
        encodeCanonical(color, m_stateBuf);
        RL::Tensor &out = valueNet.forward(m_stateBuf, true);
        v = (double)out[0];
    }
    if (blend >= 1.0f) {
        return v;
    }
    /* blend=1 时不需要手工评估 (那 90 ns 在快路径的总成本里已经占了十分之一) */
    double hand = chess.evaluate();
    if (color == Stone::COLOR_RED) {
        hand = -hand;
    }
    const double handN = std::tanh(hand / (double)EVAL_SCALE);
    return (double)blend * v + (1.0 - (double)blend) * handN;
}

/* ============================================================
 *  叶子评估快路径
 *
 *  为什么值得单独写: 首层是 1530 维 one-hot 上的稠密 GEMV (1530x48 = 73 440 次
 *  乘加), 而一局最多 32 个子 + 3 个规则平面 => 真正非零的输入只有 ~35 个。
 *  稠密前向实测 9.2 us/次 (手工评估 90 ns), 而 blend>0 的每个叶子都要多付这一整份
 *  —— depth 5 的搜索因此从 93 ms 变成 1028 ms (同一局面, test_evab profile),
 *  这也是 blend 上限只有 0.3 的理由 (见 evagent.h 里 blendMax 的注释)。
 *
 *  做法 (三条):
 *    1. 首层权重转置成 [in][out], 评估时**只读非零那几行** (每行 48 个 float 连续);
 *    2. 规则上下文是"常数平面" (整平面同一个值), 于是它对隐藏层的贡献 =
 *       值 x 整平面权重和 —— 预先把每个规则平面的 90 行加起来存 m_ctxPlaneSum;
 *    3. 不再编码 1530 维张量: 棋子直接从 m_children 枚举, 口径与 ChessState::
 *       encodePiecePlanes 逐字一致 (plane = type*2 + (不是己方), 格用 canonicalCell)。
 *
 *  **为什么口径要逐字照抄 encodePiecePlanes**: 快路径与 dense 前向是两个实现,
 *  一旦规范化/镜像/平面顺序分叉, 网络看到的输入就变了 —— 训练照跑、不报错,
 *  只是"评估函数变成了另一个函数"。判据是 sparseDenseMaxDiff() (逐元素 <=1e-6),
 *  test_evab [1] 与 profile 模式都会断言它。
 * ============================================================ */
void EVABAgent::refreshEvalFastPath()
{
    const int H = (m_hiddenDim > 0) ? m_hiddenDim : 1;
    const std::size_t nIn = (std::size_t)STATE_DIM;

    m_wT.assign(nIn * (std::size_t)H, 0.0f);
    m_bIn.assign((std::size_t)H, 0.0f);
    m_wOut.assign((std::size_t)H, 0.0f);
    m_bOut = 0.0f;
    m_ctxPlaneSum.assign((std::size_t)(3 * H), 0.0f);
    m_hidden.assign((std::size_t)H, 0.0f);
    m_mulBuf.assign((std::size_t)H, 0.0f);

    RL::iFcLayer *fc0 = (valueNet.size() > 0)
                            ? dynamic_cast<RL::iFcLayer *>(valueNet[0]) : nullptr;
    RL::iFcLayer *fc1 = (valueNet.size() > 1)
                            ? dynamic_cast<RL::iFcLayer *>(valueNet[1]) : nullptr;
    if (fc0 == nullptr || fc1 == nullptr) {
        /* 结构对不上: 留着空缓存, evaluateLeaf 会自然退回 dense 路径 */
        useSparseEval = false;
        return;
    }
    if ((std::size_t)fc0->inputDim != nIn || (std::size_t)fc0->outputDim != (std::size_t)H) {
        useSparseEval = false;
        return;
    }

    /* ---- 首层: w 形状 (H, STATE_DIM) -> 转置成 [in][out] ---- */
    {
        const RL::Tensor &w = fc0->w;
        const std::size_t s0 = (std::size_t)w.stride()[0];
        const std::size_t s1 = (std::size_t)w.stride()[1];
        const float *wd = w.data();
        for (int a = 0; a < H; a++) {
            const float *row = wd + (std::size_t)a * s0;
            for (int k = 0; k < STATE_DIM; k++) {
                m_wT[(std::size_t)k * (std::size_t)H + (std::size_t)a] = row[(std::size_t)k * s1];
            }
        }
    }
    if (fc0->bias && fc0->b.numel() > 0) {
        const std::size_t sb = (std::size_t)fc0->b.stride()[0];
        for (int a = 0; a < H; a++) {
            m_bIn[(std::size_t)a] = fc0->b.data()[(std::size_t)a * sb];
        }
    }

    /* ---- 输出层: w 形状 (1, H), b 形状 (1) ---- */
    {
        const RL::Tensor &w = fc1->w;
        const std::size_t s1 = (std::size_t)w.stride()[1];
        for (int a = 0; a < H; a++) {
            m_wOut[(std::size_t)a] = w.data()[(std::size_t)a * s1];
        }
        if (fc1->bias && fc1->b.numel() > 0) {
            m_bOut = fc1->b.data()[0];
        }
    }

    /* ---- 规则平面: 平面 14/15/16 的 90 个输入行的权重和 ---- */
    for (int p = 0; p < 3; p++) {
        for (int cell = 0; cell < CELLS; cell++) {
            const std::size_t k = (std::size_t)((PLANE_HALFMOVE + p) * CELLS + cell);
            for (int a = 0; a < H; a++) {
                m_ctxPlaneSum[(std::size_t)p * (std::size_t)H + (std::size_t)a]
                    += m_wT[k * (std::size_t)H + (std::size_t)a];
            }
        }
    }
}

double EVABAgent::evalNetSparse(int color)
{
    const int H = m_hiddenDim;
    float *acc = m_hidden.data();
    std::copy(m_bIn.begin(), m_bIn.begin() + H, acc);
    m_sparseEvals++;

    /*
       1) 棋子平面: 与 ChessState::encodePiecePlanes 同一口径 (plane = type*2 + 不是己方,
       格用 canonicalCell)。H = 48 -> 每行 6 个 AVX 向量, 逐元素加法与标量写法同值。

       注意这里**不排序**: dense 的 GEMV 走 SIMD 内核, 内核本身对 k 做了多累加器展开
       (重结合), 所以两条路径的加法顺序本来就不同, 逐元素差 ~1e-7 是浮点舍入而非缺陷
       (实测 5.96e-08); 断言用 1e-6 (test_evab [1]), 而不是逐位相等。
    */
    const float *wT = m_wT.data();
    float *mulBuf = m_mulBuf.data();
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.m_children[(std::size_t)i];
        if (s == nullptr || s->alive == false) {
            continue;
        }
        if (s->type < 0 || s->type >= 7) {
            continue;
        }
        const int plane = s->type * 2 + ((s->color == color) ? 0 : 1);
        const int cell = ChessState::canonicalCell(s->pos.x, s->pos.y, color);
        const std::size_t k = (std::size_t)(plane * CELLS + cell);
        const float *row = wT + k * (std::size_t)H;
        RL::simdops::add(acc, acc, row, (std::size_t)H);
    }

    /* 2) 规则上下文平面 (常数平面 x 整平面权重和) */
    {
        double ctx[ChessState::CTX_COUNT];
        ChessState::contextValues(chess, color, ctx, REWARD_MAX_PLIES);
        const int which[3] = { ChessState::CTX_HALFMOVE, ChessState::CTX_REPEAT,
                               ChessState::CTX_CHECK };
        for (int p = 0; p < 3; p++) {
            const float v = (float)ctx[which[p]];
            if (v == 0.0f) {
                continue;
            }
            const float *row = m_ctxPlaneSum.data() + (std::size_t)p * (std::size_t)H;
            RL::simdops::mul(mulBuf, row, v, (std::size_t)H);
            RL::simdops::add(acc, acc, mulBuf, (std::size_t)H);
        }
    }

    /* 3) 隐藏层激活 + 输出层 (与 Layer<Tanh> 的语义一致: 两层都 tanh) */
    for (int a = 0; a < H; a++) {
        acc[a] = std::tanh(acc[a]);
    }
    float o = m_bOut;
    for (int a = 0; a < H; a++) {
        o += m_wOut[(std::size_t)a] * acc[a];
    }
    return (double)std::tanh(o);
}

double EVABAgent::sparseDenseMaxDiff(int samples)
{
    if (samples < 1) {
        samples = 1;
    }
    /* 沿随机走法采样, 每个局面对比一次 "快路径 vs dense forward" */
    const double keepBlend = blend;
    const bool keepSparse = useSparseEval;
    std::vector<Step> path;
    double maxDiff = 0.0;
    for (int i = 0; i < samples; i++) {
        const int turn = chess.sideToMove;
        blend = 1.0f;
        useSparseEval = true;
        const double fast = evaluateLeaf(turn);
        useSparseEval = false;
        const double dense = evaluateLeaf(turn);
        maxDiff = std::max(maxDiff, std::fabs(fast - dense));

        std::vector<Step*> legal;
        chess.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            break;
        }
        Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
        Steps::instance().put(legal);
        double d = 0.0;
        chess.moveForward(&s, d);
        path.push_back(s);
    }
    for (std::size_t i = path.size(); i > 0; i--) {
        double d = 0.0;
        chess.moveBack(&path[i - 1], d);
    }
    blend = keepBlend;
    useSparseEval = keepSparse;
    return maxDiff;
}

/* ============================================================
 *  走法排序: 置换表走法 -> 吃子(MVV-LVA) -> 杀手 -> 历史启发
 * ============================================================ */
namespace {
int victimValue(int type)
{
    switch (type) {
    case Stone::TYPE_JIANG: return 10000;
    case Stone::TYPE_CHE:   return 500;
    case Stone::TYPE_MA:    return 300;
    case Stone::TYPE_PAO:   return 300;
    case Stone::TYPE_SHI:   return 200;
    case Stone::TYPE_XIANG: return 200;
    case Stone::TYPE_BING:  return 100;
    default:                return 0;
    }
}
int attackerValue(int type)
{
    switch (type) {
    case Stone::TYPE_JIANG: return 0;
    case Stone::TYPE_BING:  return 1;
    case Stone::TYPE_SHI:   return 2;
    case Stone::TYPE_XIANG: return 3;
    case Stone::TYPE_MA:    return 4;
    case Stone::TYPE_PAO:   return 4;
    case Stone::TYPE_CHE:   return 5;
    default:                return 10;
    }
}
} /* namespace */

void EVABAgent::recordKiller(int ply, const Step &s)
{
    if (ply < 0 || (std::size_t)(2*ply + 1) >= m_killers.size()) {
        return;
    }
    Step &k0 = m_killers[2*ply + 0];
    Step &k1 = m_killers[2*ply + 1];
    const bool same0 = (k0.id == s.id && k0.nextPos == s.nextPos && k0.pos == s.pos);
    if (same0) {
        return;
    }
    k1 = k0;
    k0 = s;
}

void EVABAgent::scoreMoves(std::vector<Step*> &steps, int ply, const Step *ttMove)
{
    const std::size_t n = steps.size();
    std::vector<int> score(n, 0);
    for (std::size_t i = 0; i < n; i++) {
        Step *s = steps[i];
        int sc = 0;
        if (s->nextId != Stone::ID_NONE) {
            Stone *victim = chess.m_children[s->nextId];
            Stone *attacker = chess.m_children[s->id];
            if (victim != nullptr && attacker != nullptr) {
                sc = 100000 + victimValue(victim->type)*10 - attackerValue(attacker->type);
            }
        }
        if (ttMove != nullptr && ttMove->valid &&
            s->id == ttMove->id && s->nextPos == ttMove->nextPos) {
            sc += 1000000;
        } else if (ply >= 0 && (std::size_t)(2*ply + 1) < m_killers.size()) {
            const Step &k0 = m_killers[2*ply + 0];
            const Step &k1 = m_killers[2*ply + 1];
            if (k0.id == s->id && k0.nextPos == s->nextPos && k0.pos == s->pos) {
                sc += 50000;
            } else if (k1.id == s->id && k1.nextPos == s->nextPos && k1.pos == s->pos) {
                sc += 40000;
            }
        }
        /* 历史启发: 安静走法之间也要有顺序 (O16: 数组直取, 不再哈希查找) */
        sc += m_history[(std::size_t)historyIndex(*s)];
        score[i] = sc;
    }
    /* 选择排序: n 只有几十, 且要求稳定地只看前几个, 用简单选择排序即可 */
    for (std::size_t i = 0; i + 1 < n; i++) {
        std::size_t best = i;
        for (std::size_t j = i + 1; j < n; j++) {
            if (score[j] > score[best]) {
                best = j;
            }
        }
        if (best != i) {
            std::swap(steps[i], steps[best]);
            std::swap(score[i], score[best]);
        }
    }
}

bool EVABAgent::timeUp()
{
    if (timeBudgetMs <= 0) {
        return false;
    }
    return std::chrono::steady_clock::now() >= m_deadline;
}

void EVABAgent::clearTT()
{
    for (std::size_t i = 0; i < m_tt.size(); i++) {
        m_tt[i].depth = -1;
        m_tt[i].flag = 0;
        m_tt[i].key = 0;
        m_tt[i].gen = 0;        /* [2026-11 O15] 0 = 空条目 (任何代数都不认) */
    }
    m_ttCount = 0;
}

/*
 *  [2026-11 O15] bumpTtGen —— "评估口径变了"时的 O(1) 处理
 *
 *  比 clearTT() 便宜的地方: 不清表, 只让旧条目过期 (见 evagent.h 里 `m_ttGen` 的说明)。
 *  `unsigned char` 用尽 (255 代) 时才真的清一次 —— 那次是必须的, 因为代数空间用完了;
 *  代数 0 保留给空条目, 所以回卷后从 1 重新开始。
 */
void EVABAgent::bumpTtGen()
{
    if (m_ttGen == 255) {
        clearTT();
        m_ttGen = 1;
        return;
    }
    m_ttGen++;
    /*
       记账: `m_ttCount` 是"当前代数下的有效条目数", 换代之后一个都不算 ⇒ 归零。
       面板上读到的因此仍然是"这张表现在有多少可用的条目", 口径没变。
    */
    m_ttCount = 0;
}

void EVABAgent::clearSearchState()
{
    /*
       置换表**不在这里清**: 它跨手保留 (标准的引擎做法 —— 上一手搜索过的子树
       在下一手仍然有效, 而且条目里带完整 key, 不会因为换了局面而读错)。
       只有"评估口径变了"(blend 变了) 才整表作废, 见 search() 入口。
    */
    std::fill(m_history.begin(), m_history.end(), 0);
    std::fill(m_killers.begin(), m_killers.end(), Step());
}

/* ============================================================
 *  静态搜索 (negamax)
 *
 *  **被将时不能 stand-pat** (2026-10 第三轮修复): stand-pat 的语义是"我可以不动,
 *  按静态评估记分", 但被将的一方**必须**应着 —— 原实现在这里直接返回静态评估,
 *  于是"将被杀"会被当成"材质略亏"。实测 (test_evab [1] 的"炮抽将"局面):
 *  一个已经完全被将死的局面, 静态搜索给出的分数是 -0.97 而不是 -MATE。
 *  现在: 被将时生成**全部**走法 (应着), 不 stand-pat, 只剩静态评估作为层数上限处的
 *  保守截断。
 * ============================================================ */
double EVABAgent::quiescence(int color, double alpha, double beta, int ply)
{
    if ((++m_nodes & 1023) == 0 && timeUp()) {
        m_aborted = true;
        return alpha;
    }
    const int over = chess.isGameOver();
    if (over != Stone::COLOR_NONE) {
        return (over == color) ? (MATE - ply) : -(MATE - ply);
    }
    if (chess.isRepetition()) {
        return 0.0;
    }

    const bool inCheck = chess.isInCheck(color);
    double best = alpha;
    if (!inCheck) {
        const double standPat = evaluateLeaf(color);
        if (standPat >= beta) {
            return standPat;
        }
        if (standPat > alpha) {
            alpha = standPat;
        }
        best = alpha;
    }
    if (ply >= m_horizon + 4) {
        /* 吃子延伸的层数上限, 防止极端局面下的爆炸。被将时没有"不动"这个选项,
           只能用静态评估做保守截断 (可能低估, 但不至于把被将局面当成 0)。 */
        return inCheck ? evaluateLeaf(color) : alpha;
    }

    std::vector<Step*> all;
    chess.samplePseudo(color, all);
    /* 候选 = 吃子; 被将时 = 全部走法 (应着)。其余还回对象池。 */
    std::vector<Step*> moves;
    std::vector<Step*> unused;
    moves.reserve(all.size());
    unused.reserve(all.size());
    for (Step *s : all) {
        if (!inCheck && s->nextId == Stone::ID_NONE) {
            unused.push_back(s);
            continue;
        }
        if (chess.isLegalMoveInternal(color, s, inCheck)) {
            moves.push_back(s);
        } else {
            unused.push_back(s);
        }
    }
    if (!unused.empty()) {
        Steps::instance().put(unused);
    }

    scoreMoves(moves, ply, nullptr);

    if (moves.empty()) {
        /* 被将且一个应着都不合法 = 将杀; 没被将时 moves 为空只是"没有吃子" */
        Steps::instance().put(moves);
        return inCheck ? -(MATE - ply) : best;
    }

    for (std::size_t i = 0; i < moves.size(); i++) {
        Step *s = moves[i];
        double r = 0;
        chess.moveForward(s, r);
        const double score = -quiescence((color == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                                     : Stone::COLOR_RED,
                                         -beta, -best, ply + 1);
        chess.moveBack(s, r);
        if (m_aborted) {
            Steps::instance().put(moves);
            return best;
        }
        if (score > best) {
            best = score;
        }
        if (best >= beta) {
            break;
        }
    }
    Steps::instance().put(moves);
    return best;
}

/* ============================================================
 *  Alpha-Beta 主搜索 (negamax)
 * ============================================================ */
double EVABAgent::negamax(int color, int depth, double alpha, double beta, int ply)
{
    if ((++m_nodes & 1023) == 0 && timeUp()) {
        m_aborted = true;
        return alpha;
    }

    const int over = chess.isGameOver();
    if (over != Stone::COLOR_NONE) {
        return (over == color) ? (MATE - ply) : -(MATE - ply);
    }
    if (chess.isRepetition()) {
        return 0.0;
    }
    /*
       将军延伸 (限定版): 只在**靠近叶子的两层**延伸 (depth <= 2)。无限延伸会把
       互相将军的路线炸成一棵大树 —— 实测 (test_evab profile 的开关表) 不设限时,
       同一局面的节点数反而从 3.8 万涨到 4.3 万、10 手连走的节点数涨了 33%。
       近叶层的延伸才是"别把将被杀当成安静局面"真正需要的地方; 再往上的将军由
       静态搜索 + 置换表兜着。
    */
    if (depth > 0 && depth <= 2 && useCheckExtension && ply < 2 * (m_horizon + 8)
        && chess.isInCheck(color)) {
        depth++;
    }
    if (depth <= 0) {
        return quiescence(color, alpha, beta, ply);
    }

    /* ---- 置换表探测 (平表 + 2 路桶, 见 evagent.h 的 TT_BUCKETS 注释) ---- */
    /*
       O(1) 的增量键 (chess.h 的 hashCached)。以前这里每节点调一次 computeHash()
       —— 32 个棋子的全量重算 (实测 26 ns/次), 加上 isRepetition 与每次 moveForward
       里的 pushHistory。search() 入口处的 refreshHash() 保证它与棋盘一致。
    */
    const unsigned long long key = chess.hashCached();
    const std::size_t slot = (std::size_t)(key & (unsigned long long)(TT_BUCKETS - 1)) * 2;
    TTEntry *b0 = &m_tt[slot];
    TTEntry *b1 = &m_tt[slot + 1];
    /*
       [2026-11 O15] "有效条目" = `depth >= 0` **且** 代数 == 当前代数。
       代数 (`gen`) 是替换掉"改 blend 就 clearTT()"的那个机制: 条目不再整表作废,
       只是**过期**, 于是
         * 跨手复用 (本来是明确收益: "对手的应手正是我们上一手搜过的子树") 不会被
           一次在线更新抹掉;
         * 过期条目仍可被**覆盖**, 所以不等价于"永远不清表"(内存/信息都不会无限陈旧)。
       见 evagent.h 里 `m_ttGen` 与 search() 入口处的说明。
    */
    auto live = [this](const TTEntry &e) {
        return e.depth >= 0 && e.gen == m_ttGen;
    };
    /* 两个槽都可能装着同一个 key (同一局面被存过两次) —— 取**更深**的那个,
       否则会拿一个浅条目的分数去做截断, 白白丢掉深信息 (实测这样写会多 17% 节点) */
    const TTEntry *te = nullptr;
    if (live(*b0) && b0->key == key) {
        te = b0;
    }
    if (live(*b1) && b1->key == key && (te == nullptr || b1->depth > te->depth)) {
        te = b1;
    }
    const Step *ttMove = nullptr;
    Step ttStep;
    m_ttProbes++;
    if (te != nullptr) {
        /* 条目里存的是具体走法; 使用时还要在合法走法列表里匹配上才采用, 所以
           即使桶下标碰撞也只会损失一点排序质量, 不会走出非法棋。 */
        ttStep.id = te->id;
        ttStep.nextId = te->nextId;
        ttStep.pos = Pos(te->fromCell / 9, te->fromCell % 9);
        ttStep.nextPos = Pos(te->toCell / 9, te->toCell % 9);
        ttStep.reward = 0;
        ttStep.valid = true;
        ttMove = &ttStep;
        if (te->depth >= depth) {
            m_ttHits++;
            /* 杀棋分数要按 ply 还原 (存储时存的是"离根的距离"版本) */
            double sc = te->score;
            if (sc >= MATE - 100) {
                sc -= ply;
            } else if (sc <= -(MATE - 100)) {
                sc += ply;
            }
            if (te->flag == 1) {
                return sc;                    /* EXACT */
            }
            if (te->flag == 2 && sc > alpha) {
                alpha = sc;                   /* LOWER */
            } else if (te->flag == 3 && sc < beta) {
                beta = sc;                    /* UPPER */
            }
            if (alpha >= beta) {
                return sc;
            }
        }
    }

    /* ---- 生成合法走法 ---- */
    std::vector<Step*> steps;
    chess.sample(color, steps);
    if (steps.empty()) {
        /* 将杀 / 困毙: 中国象棋里困毙同样判负 */
        return -(MATE - ply);
    }
    scoreMoves(steps, ply, ttMove);

    if (ply + 1 > m_reachedDepth) {
        m_reachedDepth = ply + 1;
    }

    const double alphaOrig = alpha;
    double best = -INF;
    int bestIdx = -1;
    const int childColor = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    for (std::size_t i = 0; i < steps.size(); i++) {
        Step *s = steps[i];
        /*
           LMR: 靠后的**静着法**先少搜一层 (吃子/前几个走法不削减); 如果它真的
           超出了 alpha, 再用原深度补一次全窗搜索 —— 削减只影响"明显差的走法",
           不影响最终分数。
        */
        int reduction = 0;
        if (useLMR && depth >= lmrMinDepth && (int)i >= lmrFirstMove
            && s->nextId == Stone::ID_NONE) {
            reduction = 1;
        }
        double r = 0;
        chess.moveForward(s, r);
        double score;
        if (usePVS && i > 0) {
            /* 零窗试搜: 只关心"有没有超过 alpha", 不关心超多少。
               窗口宽度用 WINDOW_EPS 而不是 1.0 —— 见头文件里那条真错的说明。 */
            score = -negamax(childColor, depth - 1 - reduction, -alpha - WINDOW_EPS, -alpha, ply + 1);
            if (score > alpha && (reduction > 0 || score < beta)) {
                /* fail-high: 用完整窗口 + 原深度重搜 (这里才是真正的分数) */
                score = -negamax(childColor, depth - 1, -beta, -alpha, ply + 1);
            }
        } else {
            score = -negamax(childColor, depth - 1 - reduction, -beta, -alpha, ply + 1);
            if (reduction > 0 && score > alpha) {
                score = -negamax(childColor, depth - 1, -beta, -alpha, ply + 1);
            }
        }
        chess.moveBack(s, r);
        if (m_aborted) {
            Steps::instance().put(steps);
            return best > -INF ? best : alpha;
        }
        if (score > best) {
            best = score;
            bestIdx = (int)i;
        }
        if (score > alpha) {
            alpha = score;
        }
        if (alpha >= beta) {
            /* 剪枝: 记录杀手 + 历史启发 */
            if (s->nextId == Stone::ID_NONE) {
                recordKiller(ply, *s);
                /*
                   [2026-11 O16] 历史表是定长数组: 直取下标更新; 超过阈值就把**整张表**
                   减半 (原来是遍历 unordered_map)。4000 个 int 的循环, 每个 search 至多
                   几次, 比"每节点一次哈希查找"便宜得多, 也不再是满载时的 O(n) 抖动。
                */
                {
                    const std::size_t hi = (std::size_t)historyIndex(*s);
                    m_history[hi] += depth*depth;
                    if (m_history[hi] > 100000) {
                        for (std::size_t k = 0; k < m_history.size(); k++) {
                            m_history[k] /= 2;
                        }
                    }
                }
            }
            break;
        }
    }
    if (bestIdx < 0) {
        bestIdx = 0;
    }

    /* ---- 置换表存储 ----
       TT 里存的是**具体走法**, 使用时还要在合法走法列表里匹配上才采用,
       所以即使桶下标碰撞, 也只会损失一点排序质量, 不会走出非法棋。 */
    {
        /* 两路桶的替换策略 (O15 之后"空槽"= 从未写过 **或** 代数过期):
           * 同 key 的**有效**槽优先 (原地更新, 免得同一个局面在桶里占两份);
           * 否则用空槽 (含过期槽);
           * 都占着且有效时换掉**更浅**的那个 —— 但如果新条目比两者都浅 2 层以上,
           就干脆不存 (用浅值覆盖深值会真的丢信息, 而 TT 的作用正是存深值)。
           过期槽可以直接覆盖: 它那套分数属于**另一个评估口径**, 留着只会占位。 */
        TTEntry *dst = nullptr;
        if (live(*b0) && b0->key == key) {
            dst = b0;
        } else if (live(*b1) && b1->key == key) {
            dst = b1;
        } else if (!live(*b0)) {
            dst = b0;
        } else if (!live(*b1)) {
            dst = b1;
        } else {
            const short shallower = (b1->depth < b0->depth) ? b1->depth : b0->depth;
            if ((short)depth + 2 >= shallower) {
                dst = (b1->depth < b0->depth) ? b1 : b0;
            }
        }
        if (dst == nullptr) {
            Steps::instance().put(steps);
            return best;                    /* 太浅: 不覆盖深条目 */
        }
        if (!live(*dst)) {
            m_ttCount++;                    /* 记账口径: 当前代数下的有效条目数 */
        }
        dst->gen = m_ttGen;
        dst->key = key;
        dst->depth = (short)((depth > 32000) ? 32000 : depth);
        double sc = best;
        /* 存"离根的距离"版本, 便于按 ply 还原 */
        if (sc >= MATE - 100) {
            sc += ply;
        } else if (sc <= -(MATE - 100)) {
            sc -= ply;
        }
        dst->score = sc;
        if (best <= alphaOrig) {
            dst->flag = 3;                    /* UPPER */
        } else if (best >= beta) {
            dst->flag = 2;                    /* LOWER */
        } else {
            dst->flag = 1;                    /* EXACT */
        }
        const Step *bm = steps[bestIdx];
        dst->id = bm->id;
        dst->nextId = bm->nextId;
        dst->fromCell = (signed char)(bm->pos.x * 9 + bm->pos.y);
        dst->toCell = (signed char)(bm->nextPos.x * 9 + bm->nextPos.y);
        m_ttStores++;
    }

    Steps::instance().put(steps);
    return best;
}

/* ============================================================
 *  搜索入口: 迭代加深
 * ============================================================ */
Step EVABAgent::search(int color, int depth, long long budgetMs)
{
    /*
       增量哈希的自愈点: 任何"直接改棋盘"的调用方 (别的 agent 的 warmup、GUI 摆局面)
       都可能让 m_hash 过期; 一次 26 ns 的全量重算换取"搜索里的键一定对"。
    */
    chess.refreshHash();
    /*
       置换表的作废条件: 评估口径变了 (blend 被在线训练改过)。TT 里的分数是
       "以这套叶子评估搜出来的值", 口径一变它们就不再是同一个函数的输出。

       [2026-11 O15] 处理方式从 `clearTT()` 换成 `bumpTtGen()`:
         * 原来每次 blend 爬一步就要写 524288 个条目 (≈16.8 MB), 而**跨手复用**
           (本类记过很多次的设计收益: "对手的应手正是我们上一手搜过的子树")
           当场全部作废 —— 于是"保 TT"与"保口径"互相抵消, 谁也没得到好处;
         * 现在只让旧条目**过期** (探测时不认, 但可被覆盖), 于是口径对了,
           而同口径的深层子树照样跨手复用。
       代价: 旧代数的条目会占用桶位直到被覆盖 —— 这是"用一点内存换跨手复用",
       与 clearTTPerMove 那条对照臂无关 (那个仍然真的清表)。
    */
    if (std::fabs((double)blend - (double)m_ttBlend) > 1e-6) {
        bumpTtGen();
        m_ttBlend = blend;
    }
    if (budgetMs > 0) {
        m_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budgetMs);
    } else if (timeBudgetMs > 0) {
        m_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeBudgetMs);
    }
    m_aborted = false;

    std::vector<Step*> rootSteps;
    chess.sample(color, rootSteps);
    if (rootSteps.empty()) {
        Steps::instance().put(rootSteps);
        return Step();                       /* valid == false */
    }

    /* 根节点的合法走法先存下来 (池里的对象在递归中不会被回收, 但保守起见还是拷一份) */
    std::vector<Step> roots;
    roots.reserve(rootSteps.size());
    for (Step *s : rootSteps) {
        roots.push_back(*s);
    }
    Steps::instance().put(rootSteps);

    Step best = roots[0];
    double bestScore = -INF;
    bool havePrev = false;                   /* 上一层是否已有结果 (第一层没有) */
    double prevScore = 0.0;

    for (int d = 1; d <= depth; d++) {
        m_horizon = d;
        /* 上一层的根走法先试: 迭代加深最直接的收益 */
        std::stable_partition(roots.begin(), roots.end(), [&best](const Step &s) {
            return s.id == best.id && s.nextPos == best.nextPos;
        });

        /*
           ---- 期望窗口 (aspiration window) ----
           只搜"上一层的结果 ± aspirationWindow"; fail-high / fail-low 就把窗口成倍
           加宽重搜 (重搜靠置换表, 很便宜)。它**不该改变选出来的走法** ——
           判据见 test_evab profile 的开关表 (开/关必须选出同一手)。
        */
        double window = (havePrev && useAspiration) ? aspirationWindow : INF;
        const int childColor = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                           : Stone::COLOR_RED;
        bool completed = true;
        double localBest = -INF;
        Step localBestStep = best;
        for (;;) {
            double alpha = havePrev ? (prevScore - window) : -INF;
            const double alphaStart = alpha;
            const double beta = havePrev ? (prevScore + window) : INF;
            localBest = -INF;
            localBestStep = best;
            completed = true;
            for (std::size_t i = 0; i < roots.size(); i++) {
                Step s = roots[i];
                double r = 0;
                chess.moveForward(&s, r);
                /*
                   根节点也走 PVS: 第一个走法全窗, 其余先零窗 (只问"是否比当前最好更好"),
                   真的更好再用全窗重搜拿准确分数。零窗搜索的节点数是全窗的几分之一。
                */
                double score;
                if (usePVS && i > 0) {
                    /* 零窗 (宽度 WINDOW_EPS, 见头文件的说明: 分数空间是 (-1,1)) */
                    score = -negamax(childColor, d - 1, -alpha - WINDOW_EPS, -alpha, 1);
                    if (score > alpha) {
                        score = -negamax(childColor, d - 1, -beta, -alpha, 1);
                    }
                } else {
                    score = -negamax(childColor, d - 1, -beta, -alpha, 1);
                }
                chess.moveBack(&s, r);
                if (m_aborted) {
                    completed = false;
                    break;
                }
                if (score > localBest) {
                    localBest = score;
                    localBestStep = s;
                }
                if (score > alpha) {
                    alpha = score;
                }
                if (alpha >= beta) {
                    break;                   /* fail-high: 这一层剩下的不用搜 */
                }
            }
            if (!completed || !havePrev) {
                break;                       /* 中止 / 第一层: 没有窗口可加宽 */
            }
            const bool failHigh = (localBest >= beta);
            const bool failLow = (localBest <= alphaStart);
            if (!failHigh && !failLow) {
                break;                       /* 窗口命中 */
            }
            window *= aspirationWiden;
            m_aspirationResearches++;
            if (window >= 1e6 || window <= 0.0) {
                window = INF;                /* 兜底: 退回全窗 */
            }
        }
        if (!completed) {
            break;                            /* 用上一层已完成的结果 */
        }
        best = localBestStep;
        bestScore = localBest;
        prevScore = bestScore;
        havePrev = true;
        /* 已经算出必胜/必败, 再深搜没有意义 */
        if (bestScore >= MATE - 100 || bestScore <= -(MATE - 100)) {
            break;
        }
        if (timeUp()) {
            break;
        }
    }
    m_lastRootScore = bestScore;
    return best;
}

Step EVABAgent::getBestMove(int color)
{
    clearSearchState();
    resetStats();
    if (clearTTPerMove) {
        clearTT();                       /* 对照臂: 模拟改动前"每手清空" */
        m_ttBlend = blend;
    }
    return search(color, maxDepth, timeBudgetMs);
}

/*
 * scoreMove: 走 s 之后的局面评分 (当前走棋方视角, 完整窗口)。
 * 用于对称性测试: 一个颜色无关的搜索, 对镜像等价的走法必须给出相同的分数。
 */
double EVABAgent::scoreMove(int color, const Step &s, int depth)
{
    if (depth <= 0) {
        return evaluateLeaf(color);
    }
    chess.refreshHash();          /* 直接调 negamax 的入口: 先把增量哈希拉齐 */
    /*
       m_horizon 也要设: 将军延伸的 ply 上限是 `2*(m_horizon+8)`, 而 scoreMove 不走
       search() —— 不设的话它就等于"上一次 search 留下的值", 同一份调用在不同上下文
       里会给出不同结果 (镜像对称测试正好会暴露这种不一致)。
    */
    m_horizon = depth;
    double r = 0;
    chess.moveForward(const_cast<Step *>(&s), r);
    const double v = -negamax((color == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                          : Stone::COLOR_RED,
                              depth - 1, -INF, INF, 1);
    chess.moveBack(const_cast<Step *>(&s), r);
    return v;
}

/* ============================================================
 *  自对弈训练: TD-leaf + 引导阶梯
 * ============================================================ */
/*
 * trainBatch: 把样本按 batchSize 分组, 每组累积梯度后做一次 RMSProp。
 *
 * 这一点是训练能不能work的关键: 早先的实现把整轮 (几百个样本) 的梯度累积起来
 * 只调用一次 RMSProp —— 于是"一轮 = 一步梯度", 三轮训练总共走了 3 步, 学不到
 * 任何东西 (实测 blend 爬到 1.0 之后对局 0 胜 6 负)。按小批量更新后, 一轮就有
 * 几十步。
 * 返回本轮最后一个 batch 的平均绝对误差。
 */
static double trainBatch(RL::Net &net, std::vector<EVABAgent::Sample> &samples,
                         int batchSize, float lr)
{
    if (samples.empty()) {
        return 0.0;
    }
    if (batchSize < 1) {
        batchSize = 1;
    }
    RL::Tensor target(1, 1);
    double lastErr = 0.0;
    int inBatch = 0;
    double batchErr = 0.0;
    for (std::size_t i = 0; i < samples.size(); i++) {
        RL::Tensor &out = net.forward(samples[i].state);
        batchErr += std::fabs((double)out[0] - (double)samples[i].target);
        target[0] = samples[i].target;
        net.backward(samples[i].state, RL::Loss::MSE::df(out, target));
        inBatch++;
        if (inBatch >= batchSize) {
            net.RMSProp(lr, 0.9f, 0.0f);
            lastErr = batchErr / (double)inBatch;
            batchErr = 0.0;
            inBatch = 0;
        }
    }
    if (inBatch > 0) {
        net.RMSProp(lr, 0.9f, 0.0f);
        lastErr = batchErr / (double)inBatch;
    }
    return lastErr;
}

double EVABAgent::pretrainFromHandEval(int positions, int maxPlies,
                                       int batchSize, int epochs)
{
    std::vector<Sample> samples;
    samples.reserve((std::size_t)positions);

    chess.reset();
    for (int i = 0; i < positions; i++) {
        if (i % maxPlies == 0) {
            chess.reset();
        }
        int turn = chess.sideToMove;
        std::vector<Step*> legal;
        chess.sample(turn, legal);
        if (legal.empty()) {
            chess.reset();
            Steps::instance().put(legal);
            continue;
        }
        /* 标签 = 手工评估 (规范视角下与 evaluateLeaf(blend=0) 完全一致) */
        Sample s;
        s.state = RL::Tensor(STATE_DIM, 1);
        encodeCanonical(turn, s.state);
        const double hand = std::tanh((turn == Stone::COLOR_RED ? -chess.evaluate()
                                                                : chess.evaluate())
                                      / (double)EVAL_SCALE);
        s.target = (float)hand;
        samples.push_back(s);

        Step *mv = legal[(std::size_t)(std::rand() % (int)legal.size())];
        double d = 0;
        chess.moveForward(mv, d);
        Steps::instance().put(legal);
    }
    chess.reset();

    double err = 0.0;
    for (int e = 0; e < epochs; e++) {
        err = trainBatch(valueNet, samples, batchSize, learningRate);
    }
    refreshEvalFastPath();   /* 权重变了 -> 快路径的转置副本必须跟着换 */
    m_lastLoss = (float)err;   /* 界面"训练损失曲线"用, 见 getLastTrainLoss */
    return err;
}

double EVABAgent::trainSelfPlay(int games, int playDepth, int labelDepth,
                                int maxMoves, bool verbose, int batchSize)
{
    if (labelDepth < playDepth) {
        labelDepth = playDepth;
    }
    std::vector<Sample> samples;
    samples.reserve((std::size_t)games * maxMoves);

    for (int g = 0; g < games; g++) {
        chess.reset();
        int turn = Stone::COLOR_RED;
        int moveCount = 0;
        int result = Chess::RESULT_DRAW;

        /* 本局按访问顺序记录的 (状态, 搜索根评分, 行棋方) */
        struct Rec { RL::Tensor state; float score; int color; };
        std::vector<Rec> recs;

        for (moveCount = 0; moveCount < maxMoves; moveCount++) {
            int r = chess.getResult(turn);
            if (r != Chess::RESULT_ONGOING) {
                result = r;
                break;
            }

            std::vector<Step*> legal;
            chess.sample(turn, legal);
            if (legal.empty()) {
                result = (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                                    : Chess::RESULT_RED_WIN;
                Steps::instance().put(legal);
                break;
            }

            /* 探索: 以 eps 概率随机走, 保证自对弈数据的多样性 */
            const bool randomMove = ((float)std::rand() / (float)RAND_MAX) < exploreEps;
            Step chosen;

            /* 先记录"走之前"的状态快照 */
            Rec rec;
            rec.state = RL::Tensor(STATE_DIM, 1);
            encodeCanonical(turn, rec.state);
            rec.color = turn;
            rec.score = 0.0f;

            if (randomMove) {
                chosen = *legal[(std::size_t)(std::rand() % (int)legal.size())];
                /* 随机走法没有搜索评分: 标签只由对局结果提供 */
            } else {
                /*
                   走法用 playDepth 选 (便宜), 标签用 labelDepth 的根评分 (更准)。
                   两者相同就只搜一次。这正是 TD-leaf 的做法: V 的目标值是
                   "以 V 为叶子再搜 labelDepth 层"的结果, 比 V 本身更接近真值,
                   反复迭代就把更深的信息蒸馏进网络。
                */
                clearSearchState();
                chosen = search(turn, playDepth, 0);
                if (!chosen.valid) {
                    chosen = *legal[0];
                }
                rec.score = (float)m_lastRootScore;
                if (labelDepth > playDepth) {
                    clearSearchState();
                    search(turn, labelDepth, 0);
                    rec.score = (float)m_lastRootScore;
                }
            }
            recs.push_back(rec);

            /* 落子 */
            double dummy2 = 0.0;
            chess.moveForward(&chosen, dummy2);
            Steps::instance().put(legal);
            turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;

            int after = chess.getResult(turn);
            if (after != Chess::RESULT_ONGOING) {
                result = after;
                moveCount++;
                break;
            }
        }

        /* ---- 生成标签 ---- */
        for (std::size_t i = 0; i < recs.size(); i++) {
            float searchLabel = recs[i].score;
            if (searchLabel > 1.0f) {
                searchLabel = 1.0f;
            } else if (searchLabel < -1.0f) {
                searchLabel = -1.0f;
            }
            float outcome = 0.0f;
            if (result == Chess::RESULT_RED_WIN) {
                outcome = (recs[i].color == Stone::COLOR_RED) ? 1.0f : -1.0f;
            } else if (result == Chess::RESULT_BLACK_WIN) {
                outcome = (recs[i].color == Stone::COLOR_BLACK) ? 1.0f : -1.0f;
            }
            Sample s;
            s.state = recs[i].state;
            s.target = outcomeWeight*outcome + (1.0f - outcomeWeight)*searchLabel;
            samples.push_back(s);
        }

        if (verbose) {
            std::printf("    game %3d/%d: %s, %d moves, samples=%zu\n",
                        g + 1, games,
                        (result == Chess::RESULT_RED_WIN) ? "red win"
                        : (result == Chess::RESULT_BLACK_WIN) ? "black win" : "draw",
                        moveCount, samples.size());
        }
    }

    if (samples.empty()) {
        return 0.0;
    }

    const double err = trainBatch(valueNet, samples, batchSize, learningRate);
    refreshEvalFastPath();   /* 权重变了 -> 快路径的转置副本必须跟着换 */
    m_lastLoss = (float)err;   /* 界面"训练损失曲线"用, 见 getLastTrainLoss */
    return err;
}

bool EVABAgent::saveModel(const std::string &path)
{
    if (valueNet.save(path) != 0) {
        return false;
    }
    return weightFileWritten(path);
}

bool EVABAgent::loadModel(const std::string &path)
{
    if (!weightFileReadable(path)) {
        return false;
    }
    const int rc = valueNet.load(path);
    if (rc == 0) {
        refreshEvalFastPath();          /* 载入的权重同样要进快路径 */
    }
    return rc == 0;
}

/* ============================================================
 *  走子前的"探索环境 + 预训练": 把这次探索蒸馏回价值网络
 * ============================================================ */
double EVABAgent::netHandGap(int samples)
{
    /* 沿随机走法采样若干局面, 比较网络输出与手工评估 */
    const double keepBlend = blend;
    std::vector<Step> path;
    double sum = 0.0;
    int n = 0;
    for (int i = 0; i < samples; i++) {
        const int turn = chess.sideToMove;
        std::vector<Step*> legal;
        chess.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            break;
        }
        blend = 1.0f;
        const double netV = evaluateLeaf(turn);
        blend = 0.0f;
        const double handV = evaluateLeaf(turn);
        sum += std::fabs(netV - handV);
        n++;
        Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
        double d = 0;
        chess.moveForward(&s, d);
        path.push_back(s);
        Steps::instance().put(legal);
    }
    for (std::size_t i = path.size(); i > 0; i--) {
        double d = 0;
        chess.moveBack(&path[i - 1], d);
    }
    blend = keepBlend;
    return (n > 0) ? sum/(double)n : 0.0;
}

bool EVABAgent::exploreAndTrain(int color, int rolloutSteps, const OpponentPolicy &opponent)
{
    if (rolloutSteps <= 0) {
        return false;
    }
    /*
       ---- P1: 对手参数 ----
       本 agent 的探索**不是** rolloutFromCurrent (它自己滚随机合法走法 + 用搜索评分
       当标签), 所以对手那一半由这里的循环自己处理。见下面循环里的那一段:
       EVAB 的样本是 (局面 -> 价值), 与"谁选了这一步"无关 ⇒ 对手的着法在这里**照记**,
       是纯粹的数据增广 (那条"不能把对手动作冒充成自己动作"的纪律只对带动作标签的
       agent 成立: PG / DQN / PPO / SAC / DQNAB)。
    */
    OpponentPolicy opp = opponent;
    int opponentBudget = opp.valid() ? opp.budget : 0;

    /*
       1) 备份当前权重以便回滚。
       注意 Net 的拷贝构造是**浅拷贝** (只复制 shared_ptr<layer>), 所以
       `RL::Net backup = valueNet;` 与本体共用同一组层, 回滚会变成空操作。
       必须按同样的结构新建一份, 再用 copyTo() 把权重复制过去。
    */
    RL::Net backup(RL::Layer<RL::Tanh>::_(STATE_DIM, m_hiddenDim, true, false),
                   RL::Layer<RL::Tanh>::_(m_hiddenDim, 1, true, false));
    valueNet.copyTo(backup);
    const double gapBefore = netHandGap(12);

    /*
       2) 从当前局面滚若干步 ("探索环境"), 每步用**搜索的根评分**做 TD-leaf 标签。
       探索走的是随机合法走法 (不是搜索最优, 否则样本没有多样性), 全程在真棋盘上
       用 moveForward 试走, 结束时按相反顺序回退。
    */
    std::vector<Sample> samples;
    std::vector<Step> path;
    int turn = color;
    /*
       探索必须对棋盘零副作用, 包括 sideToMove: moveForward/moveBack 会让它来回
       翻转, 回退完最后一手后它停在 color, 如果调用方传的 color 与棋盘当前的
       sideToMove 不一致就会改掉棋盘状态。所以先存原值, 结束时无条件恢复。
    */
    const int savedSideToMove = chess.sideToMove;
    chess.sideToMove = color;
    /*
       直接改 sideToMove 会让**增量哈希**过期 (键里含"轮到谁"), 而下面的探索
       要直接用 negamax 搜索 —— 入口这里重算一次, 出口再算一次。
    */
    chess.refreshHash();
    /*
       标签深度 = 决策深度 - 1, 但**上限 4**: 探索每一步都要跑一次这个深度的
       negamax, 而界面上"预训步数"默认 64 —— 深度 5 的标签就是 64 × ~90 ms ≈ 6 s/步,
       深度 6 是 ~12 s/步, 界面直接没法用。标签只是训练目标, 不需要和决策一样深。
    */
    int labelDepth = (maxDepth > 2) ? (maxDepth - 1) : 2;
    if (labelDepth > 4) {
        labelDepth = 4;
    }
    /* 整轮探索的时间上限 (见 exploreBudgetMs 的注释); 0 = 不限 */
    const auto exploreStart = std::chrono::steady_clock::now();
    int rolled = 0;

    for (int i = 0; i < rolloutSteps; i++) {
        if (exploreBudgetMs > 0) {
            const long long used =
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - exploreStart).count();
            if (used >= exploreBudgetMs) {
                break;
            }
        }
        std::vector<Step*> legal;
        chess.sample(turn, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            break;
        }
        Step chosen = *legal[(std::size_t)(std::rand() % (int)legal.size())];
        /*
           ---- P1: 轮到对手时改问真实对手 ----
           对手给的着法必须**在当前合法集里**才对得上 (它的编码/规则与这里同源,
           所以正常情况下一定对得上; 对不上说明两边表示漂了, 计一次 unmatched 并回退
           到随机合法走法)。见上面函数头那段: 这里照记样本, 因为 EVAB 的样本是价值。
        */
        if (turn != color && opponentBudget > 0 && (bool)opp.stepFor) {
            const Step ostep = opp.stepFor(turn);
            bool matched = false;
            if (ostep.valid) {
                for (std::size_t li = 0; li < legal.size(); li++) {
                    const Step &cand = *legal[li];
                    if (cand.id == ostep.id && cand.nextPos.x == ostep.nextPos.x
                        && cand.nextPos.y == ostep.nextPos.y && cand.nextId == ostep.nextId) {
                        chosen = cand;
                        matched = true;
                        break;
                    }
                }
            }
            if (matched) {
                opponentBudget--;
                opp.used++;
            } else {
                opp.unmatched++;
            }
        }
        Steps::instance().put(legal);
        rolled++;

        const int next = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
        double d = 0;
        chess.moveForward(&chosen, d);

        /* 标签 = 0.5 * 手工评估 + 0.5 * 搜索评分, 都归一到 (-1,1), 刻意的保守 */
        /*
           视角修正 (2026-09): 这里必须用 **turn**, 不能用 next。
           moveForward 之后轮到 next 走, 所以 Chess::evaluate() (黑为正的绝对口径)
           翻到"走子方视角"得到的是 **next** 的视角; 而这一条样本的状态是按 turn 编码的
           (下面 encodeCanonical(turn, ...)), searchV = -negamax(next, ...) 也是 turn
           的视角。原来 hand 用 next、另两项用 turn, 于是手工那一半的符号是反的 ——
           两项按 0.5/0.5 相加等于互相抵消掉一半信号, 而且不报任何错。
           见 chinesechess/docs/agents_design.md §17。
        */
        const double hand = std::tanh((turn == Stone::COLOR_RED ? -chess.evaluate()
                                                                : chess.evaluate())
                                      / (double)EVAL_SCALE);
        const double searchV = -negamax(next, labelDepth - 1, -INF, INF, 1);
        const double clamped = std::max(-1.0, std::min(1.0, searchV));

        Sample s;
        s.state = RL::Tensor(STATE_DIM, 1);
        encodeCanonical(turn, s.state);
        s.target = (float)((double)labelHandWeight * hand
                           + (1.0 - (double)labelHandWeight) * clamped);
        samples.push_back(s);

        path.push_back(chosen);
        turn = next;
        if (chess.isGameOver() != Stone::COLOR_NONE) {
            break;
        }
    }

    for (std::size_t i = path.size(); i > 0; i--) {
        double d = 0;
        chess.moveBack(&path[i - 1], d);
    }
    chess.sideToMove = savedSideToMove;
    chess.refreshHash();
    std::fill(m_history.begin(), m_history.end(), 0);

    if (samples.empty()) {
        m_exploreInfo = "探索 0 步 (没有可用局面)";
        return false;
    }

    /* 3) 小批量更新: 学习率刻意压到离线训练的 1/10 */
    RL::Tensor target(1, 1);
    const int batch = 16;
    int inBatch = 0;
    double errSum = 0.0;   /* 本轮的训练损失 (界面"训练损失曲线"用) */
    for (std::size_t i = 0; i < samples.size(); i++) {
        RL::Tensor &out = valueNet.forward(samples[i].state);
        target[0] = samples[i].target;
        errSum += std::fabs((double)out[0] - (double)samples[i].target);
        valueNet.backward(samples[i].state, RL::Loss::MSE::df(out, target));
        if (++inBatch >= batch) {
            valueNet.RMSProp(learningRate*0.1f, 0.9f, 0.0f);
            inBatch = 0;
        }
    }
    if (inBatch > 0) {
        valueNet.RMSProp(learningRate*0.1f, 0.9f, 0.0f);
    }
    /*
       权重变了: 快路径的转置副本必须在**下面那道 netHandGap 之前**换掉, 否则门控
       比较的是"新权重 vs 旧权重的网络输出", 判据本身就不成立。
    */
    refreshEvalFastPath();
    /*
       上报这一轮的**训练损失** (平均 |预测 - 标签|)。以前只有离线训练
       (trainBatch) 会写 m_lastLoss, 而界面走的是这里的在线训练 —— 于是界面上
       EVAB 的损失曲线永远是空的 ("其他 agent 在对弈时无法显示训练损失")。
       放在回滚判断**之前**报告: 即使这一轮被回滚, "这轮训练到了什么程度"也是真实的
       数据, 而且回滚本身也要能在曲线上看出来 (下一轮损失会跳回去)。
    */
    m_lastLoss = (float)(errSum / (double)samples.size());

    /* 4) 变差就回滚: 与手工评估的差距明显变大 = 这一轮把网络带偏了 */
    const double gapAfter = netHandGap(12);
    if (gapAfter > gapBefore + 0.05) {
        backup.copyTo(valueNet);
        refreshEvalFastPath();          /* 回滚也是一次权重变更 */
        /*
           回滚时把 blend 也退回去: 网络刚被证明"这一轮把它带偏了", 那就更不该让
           它参与决策。退两步、进一步, 所以坏网络会自然被压回 0。
        */
        blend = std::max(0.0f, blend - 2.0f * blendStep);
        m_exploreInfo = "探索 " + std::to_string((int)samples.size())
                        + (samples.size() < (std::size_t)rolloutSteps ? " 步(时间上限)"
                                                                     : " 步")
                        + ", 更新后偏差 " + std::to_string(gapAfter)
                        + " > " + std::to_string(gapBefore) + " -> 已回滚 (blend "
                        + std::to_string(blend) + ")"
                        + opponentRolloutInfo(opp);
        return false;
    }

    /*
       5) 让学习到的评估参与决策 (blend 阶梯) —— **只在有证据时爬**
       原来的规则是"这一轮没把网络带偏 (偏差没涨超过 0.05) 就往上爬一步"，那等于
       "没变差就让它接管"，而"没变差"在几百个样本上是零证据。
       实测 (bench_evab_arena，等时 40 局，配对开局)：
         每手"探索 + 在线训练 + blend 阶梯"的一侧  vs  只搜不训的一侧
         → **35.0%** [22.1%, 50.5%]（两边每手都是 ~120 ms）
       也就是"这笔训练在当前配方下不赚"。原因可以分开看：label 探针 (test_evab
       labels) 显示在线更新把 |net−hand| 从 0.054 推到 0.066~0.069 —— 网络确实
       在漂，而漂的方向不是"更准"，只是"更远离手工锚"。于是 blend 从 0 爬到 0.3
       的过程就是**拿没有验证过的评估去换掉手工评估**。
       现在的规则: 只有偏差**真的下降** (至少 0.001) 才爬一步; 其余情况停在原处。
       blend 仍然会爬 —— 但只在有证据时 (与离线那条 `acceptNet` 门控的语义对齐:
       "只有通过才把 blend 往上抬"，见 chinesechess/docs/agent_evab_design.md §8.3)。
    */
    const float blendBefore = blend;
    if (gapAfter < gapBefore - 1e-3) {
        blend = std::min(blendMax, blend + blendStep);
    }
    if (blend != blendBefore) {
        m_leafEvals = 0;   /* 统计口径变了: 从这里开始叶子会真的走网络 */
    }
    m_exploreInfo = "探索 " + std::to_string((int)samples.size())
                    + " 步" + (samples.size() < (std::size_t)rolloutSteps ? "(时间上限)" : "")
                    + ", 价值网络更新 1 次 (|net-hand| "
                    + std::to_string(gapBefore) + "->" + std::to_string(gapAfter)
                    + (blend != blendBefore ? ", blend 上升 " : ", blend 不变 ") 
                    + std::to_string(blendBefore) + "->" + std::to_string(blend) + ")"
                    + opponentRolloutInfo(opp);
    return true;
}

/* ============================================================
 *  selfCheckReport —— 界面"模型自检"面板的数据源
 *
 *  这里只报告**结构 / 口径**类事实, 判读写在各行末尾。EVAB 与别的 agent 不同的
 *  两点, 也正是这个面板最该说清楚的两点:
 *
 *   (1) **动作不是网络输出的**。它没有 128 槽的哈希动作头 (DQN/PG/SAC+AZ 那套
 *       编码在开局就会把几十个合法着法挤进更少的槽位), 走法由 alpha-beta 搜索
 *       在合法着法集上直接选出 —— 动作层不存在别名, 这一项天生干净。
 *   (2) **叶子评估是混合的**: blend=0 时叶子完全等于手工评估 (Chess::evaluate),
 *       此时它的行为就是 "ABAgent + 置换表 + 迭代加深 + 更好的走法排序"; blend>0
 *       时网络才参与。所以"网络到底有没有在起作用"要读 blend 与叶子评估次数,
 *       而不是读损失 —— 这曾经是个真 bug: blend 初值 0 且**没有任何地方改它**,
 *       界面上那个 "learned eval" 一次都没生效过 (见 evagent.h 里 blend 的注释)。
 *
 *  刻意**不**在这里跑搜索 (那是几百毫秒), 也**不**调 netHandGap() —— 后者会在
 *  this->chess 上随机试走, 而本函数被约定为只读 (GUI 线程可能在搜索线程工作时
 *  调用它, 见 aiagent.h 的契约)。
 *
 *  也不报"棋力": 损失只说明网络与自己的目标一致, 自对弈胜负里两边是同一份权重。
 *  棋力只有带置信区间的锚点对局 (bench_anchor) 能回答。
 * ============================================================ */
std::string EVABAgent::selfCheckReport() const
{
    char buf[320];
    std::string out;

    /* ---- 1. 表示层: 状态编码 ---- */
    std::snprintf(buf, sizeof(buf),
                  "状态 %d 维 = %d 平面 x %d 格 (14 棋子平面 + 3 规则上下文)\n",
                  STATE_DIM, PLANES, CELLS);
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "规则上下文通道: 3 个 (无吃子进度 / 重复次数 / 被将) -> 三次重复、"
                  "自然限着、将军都可观测\n");
    out += buf;

    /* ---- 2. 动作层: 由搜索给出, 没有动作头 ---- */
    std::snprintf(buf, sizeof(buf),
                  "动作层: alpha-beta 在**合法着法集**上直接选 (无 %d 槽哈希头), "
                  "不存在动作别名\n", 128);
    out += buf;

    /* ---- 3. 叶子评估: 手工 / 网络的混合比例 ---- */
    std::snprintf(buf, sizeof(buf),
                  "叶子评估: blend=%.2f (0=纯手工评估, 1=网络接管), 上限 %.2f, "
                  "手工尺度 %.1f | 网络评估走%s\n",
                  (double)blend, (double)blendMax, (double)EVAL_SCALE,
                  useSparseEval ? "快路径(只累加 one-hot 的非零列, 实测 ~0.7 us/次)"
                                : "dense 前向(对照臂, 实测 ~9 us/次)");
    out += buf;
    /*
       blend 的阶梯规则 (2026-10)：**只有偏差真的下降才上升**。以前是"没变差就爬"，
       等时对局实测那一版是负收益 (每手训练的一侧 35.0% vs 只搜的一侧)，见
       chinesechess/docs/agent_evab_design.md §10.8b。
    */
    std::snprintf(buf, sizeof(buf),
                  "  blend 阶梯: 只在 |net-hand| 真下降 (>=0.001) 时 +%.2f; "
                  "涨过 0.05 整段回滚并把 blend 退两步\n",
                  (double)blendStep);
    out += buf;
    if (getLeafEvals() == 0) {
        std::snprintf(buf, sizeof(buf),
                      "  blend=0 时网络前向一次都没发生 -> 这一支现在等价于"
                      "\"AB + 置换表 + 迭代加深 + PVS/LMR\"\n");
    } else {
        std::snprintf(buf, sizeof(buf),
                      "  本轮已发生网络叶子评估 %lld 次 (快路径: 32 个棋子的非零列累加, "
                      "不是 1260x%d 的整块 GEMV)\n",
                      getLeafEvals(), m_hiddenDim);
    }
    out += buf;

    /* ---- 4. 搜索预算与上一次搜索的规模 ---- */
    const long long probes = getTTProbes();
    const double hitRate = (probes > 0) ? (double)getTTHits() / (double)probes : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "搜索: 深度上限 %d, 时间上限 %lld ms | 上次到达深度 %d, 节点 %lld\n",
                  maxDepth, timeBudgetMs, getReachedDepth(), getNodes());
    out += buf;
    /*
       剪枝/延伸的开关注: 这些是**等时更深**的手段, 而每一个都可能错过杀棋,
       所以面板必须能报出它们当前是开是关 (关掉它们是 A/B 时的对照臂)。
    */
    std::snprintf(buf, sizeof(buf),
                  "剪枝: PVS=%s LMR=%s 将军延伸(<=2层)=%s 期望窗口=%s\n",
                  usePVS ? "开" : "关", useLMR ? "开" : "关",
                  useCheckExtension ? "开" : "关", useAspiration ? "开" : "关");
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "置换表: %lld/%lld 项非空 (平表 2 路桶, 跨手复用=%s) | 探测 %lld, "
                  "命中 %lld (%.1f%%), 写入 %lld\n",
                  m_ttCount, (long long)(TT_BUCKETS * 2),
                  clearTTPerMove ? "关(每手清空, 对照臂)" : "开",
                  probes, getTTHits(), 100.0 * hitRate, getTTStores());
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "置换表键: 增量 Zobrist (走子 = xor 2~4 个键; 全量重算 26 ns/次), "
                  "重复局面判定读缓存\n");
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "最近一次根评分 (走棋方视角, ±%.0f 为将杀): %.3f\n",
                  MATE, m_lastRootScore);
    out += buf;

    /* ---- 5. 在线训练口径 ---- */
    const float loss = getLastTrainLoss();
    std::snprintf(buf, sizeof(buf),
                  "在线训练: 学习率 %.4f, 标签的手工锚权重 %.2f, 结果标签权重 %.2f, "
                  "随机走子概率 %.2f, 探索时间上限 %lld ms\n",
                  (double)learningRate, (double)labelHandWeight, (double)outcomeWeight,
                  (double)exploreEps, exploreBudgetMs);
    out += buf;
    if (std::isfinite(loss)) {
        std::snprintf(buf, sizeof(buf),
                      "最近一次在线损失 (平均 |预测-标签|): %.4f | 参数量 %lld\n",
                      (double)loss, valueNet.paramCount());
    } else {
        std::snprintf(buf, sizeof(buf),
                      "最近一次在线损失: 还没训练过 | 参数量 %lld\n",
                      valueNet.paramCount());
    }
    out += buf;

    out += "以上是表示/口径事实, **不是棋力**; 棋力请用 bench_anchor 的锚点对局\n";
    return out;
}