/*
 * mcts.cpp - 游戏无关的 PUCT 树骨架 (实现)
 *
 * 每次模拟做四件事: select (PUCT 下降) / expand (叶子估值) / backup (按距离翻号) /
 * 下一次。树里不存棋盘: 每次模拟从 `game` 克隆一个局面副本沿路径 step 下去,
 * 用完即弃 —— 这比 make/unmake 慢一点, 但不会有"撤销不干净"这类隐性错误
 * (旧栈 Board::unmakeMove 就因为哈希是 XOR 对称的假设错过一次, 见 intl_board.cpp)。
 */
#include "search/mcts.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <utility>

namespace rlcommon {

namespace {

/* 按权重 (访问数^1/T) 抽一个下标; 全零时退回第一个 */
int sampleByWeights(const std::vector<float> &w, nn::Rng &rng)
{
    double total = 0.0;
    for (float x : w) {
        total += x > 0.0f ? x : 0.0f;
    }
    if (total <= 0.0) {
        return w.empty() ? -1 : 0;
    }
    const double u = (double)rng.uniform01() * total;
    double acc = 0.0;
    for (size_t i = 0; i < w.size(); i++) {
        acc += w[i] > 0.0f ? w[i] : 0.0f;
        if (u < acc) {
            return (int)i;
        }
    }
    return (int)w.size() - 1;
}

} // namespace

/* =========================================================================
 *  终局结果 -> 某方视角的值
 * ========================================================================= */

float terminalValueFor(EnvResult r, int side)
{
    if (r == EnvResult::DRAW) {
        return 0.0f;
    }
    if (r == EnvResult::FIRST_WINS) {
        return side == 0 ? 1.0f : -1.0f;
    }
    if (r == EnvResult::SECOND_WINS) {
        return side == 0 ? -1.0f : 1.0f;
    }
    return 0.0f;
}

/* =========================================================================
 *  Evaluator 实现
 * ========================================================================= */

namespace {

/* [实验通道] 见 NetEvaluator::evaluate 里的说明。只读一次环境变量。 */
bool legacyPriorEnabled()
{
    static const bool on = [] {
        const char *v = std::getenv("RLCOMMON_PRIOR_LEGACY");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

} // namespace

bool NetEvaluator::evaluate(IGameEnv &current, Evaluation &out)
{
    m_feat.resize((size_t)current.stateDim());
    current.encodeState(m_feat.data());
    /* aux 传 nullptr: 环境的 stateDim 若把辅助特征也算进去, 这里只用前
     * stateDim 个当输入; 对国际象棋 (1284 = 64*20 + 4) 等价于"辅助输入全 0",
     * 与旧训练器的行为一致。 */
    const nn::NetOut o = m_net.forward(m_feat.data(), nullptr);

    /* ------------------------------------------------------------------
     *  策略头是 logits, 而 `Evaluation::prior` 的契约是**概率分布** ——
     *  这里必须过"合法位上的 softmax"。直接把 logits 交出去曾经是两个 bug 的
     *  同一个根因 (2026-12 查出, 症状见 test_rlcommon_alg 的 PPO 门禁):
     *    * PUCT 的先验归一 (searchPuct) 按"概率"处理: 只累加正值再除以总和
     *      => 负 logit 的走法先验恒为 0 (永远不被探索), 正 logit 之间也不成比例;
     *    * PPO 的 p_old 走 normalizeMasked (负值截 0 再归一)
     *      => rho 在**第一次参数更新之前**就偏离 1, 实测 clipFrac=0.975
     *      (epochs=1, 单 batch, 理论上必为 0)。也就是说那段时间里"PPO"其实
     *      不是 PPO: 比率错、裁剪一直在生效、策略梯度方向被截断。
     *  两种下游用法都只认概率, 所以修在这里 (一处), 不在两个调用点各修一遍。
     * ------------------------------------------------------------------ */
    const size_t A = (size_t)current.actionDim();
    out.prior.assign(A, 0.0f);
    const std::vector<int> &legal = current.legalActions();
    m_mask.assign(A, 0.0f);
    for (int a : legal) {
        if (a >= 0 && (size_t)a < A) {
            m_mask[(size_t)a] = 1.0f;
        }
    }
    if (!nn::maskedSoftmax(o.policy, m_mask, out.prior)) {
        /* 无合法动作 (终局根): 交给 searchPuct 的"无先验"分支处理 */
        out.prior.assign(A, 0.0f);
    }

    /* ------------------------------------------------------------------
     *  [实验通道] RLCOMMON_PRIOR_LEGACY=1 ⇒ 退回"直接交 logits"的旧行为。
     *  存在的唯一目的: 给 §4.1 第 13 条做**同轮对照** —— 同一台机器、同一份代码、
     *  只差先验口径, 各训一臂再配对打。没有这条通道, "修复让训练变好了吗"就只能
     *  拿跨轮/跨预算的两个模型比, 那种比较说明不了任何事 (本仓库的规则 3)。
     *  与 `CHESS_DQNMCTS_LEGACY_LEAF` 是同一个套路。生产路径不要设这个变量;
     *  设了之后 `test_rlcommon_alg` 的两条门禁会当场红 (那是刻意的)。
     * ------------------------------------------------------------------ */
    if (legacyPriorEnabled()) {
        out.prior = o.policy.vec();
    }

    out.value = o.value;
    out.fromNetwork = true;
    if (!o.promo.empty()) {
        out.promo = o.promo.vec();
    }
    return true;
}

int NetEvaluator::actionDim() const
{
    return (int)m_net.config().actionDim;
}

RolloutEvaluator::RolloutEvaluator(int maxPly, uint64_t seed)
    : m_maxPly(maxPly > 0 ? maxPly : 200), m_seed(seed ? seed : 0x9E3779B9ull)
{
}

bool RolloutEvaluator::evaluate(IGameEnv &current, Evaluation &out)
{
    /* 用 clone 滚随机对局: 不碰调用方的环境 */
    std::unique_ptr<IGameEnv> sim(current.clone());
    /* 值的视角是**叶子局面的走子方**, 不是滚到最后那个终局局面的走子方!
     * 终局局面的 sideToMove 是输家, 拿它去查表会让每一次 rollout 都返回 -1
     * (test_rlcommon_search 的 rollout 用例就是这么抓到根节点全是 -1 的)。 */
    const int leafSide = current.sideToMove();
    const int maxPly = m_maxPly;
    const uint64_t call = ++m_calls;
    nn::Rng rng(m_seed ^ (call * 0x9E3779B97F4A7C15ull));
    std::vector<int> legal;
    for (int ply = 0; ply < maxPly; ply++) {
        if (sim->result() != EnvResult::ONGOING) {
            break;
        }
        /* 出参必须每次清空: getLegalActions 类是追加语义 (规则 6 的坑) */
        legal.clear();
        for (int a : sim->legalActions()) {
            legal.push_back(a);
        }
        if (legal.empty()) {
            break;
        }
        const int pick = legal[(size_t)rng.randInt((int)legal.size())];
        sim->step(pick);
    }
    out.value = 0.0f;
    if (sim->result() != EnvResult::ONGOING) {
        out.value = terminalValueFor(sim->result(), leafSide);
    }
    /* 均匀先验: 长度必须取**环境的** actionDim (本类的 actionDim() 返回 -1,
     * 拿它当长度会变成 assign(SIZE_MAX) 直接 bad_alloc) */
    out.prior.assign((size_t)current.actionDim(), 0.0f);
    out.fromNetwork = false;
    return true;
}

int RolloutEvaluator::actionDim() const
{
    return -1;   /* 未知 (均匀先验): 由调用方从环境取 */
}

/* =========================================================================
 *  PUCT 搜索
 * ========================================================================= */

int searchPuct(IGameEnv &game, Evaluator &eval, const SearchOptions &opt,
               SearchResult &out)
{
    struct Node
    {
        float prior = 0.0f;
        int visits = 0;
        float valueSum = 0.0f;    /* 本节点走子方视角累积 */
        float value = 0.0f;       /* 展开时叶子给的值 (本节点走子方视角) */
        bool expanded = false;
        bool terminal = false;
        std::vector<std::unique_ptr<Node>> children;
        std::vector<int> actions;   /* 与 children 对齐 */
    };

    out = SearchResult();
    nn::Rng rng(opt.seed ? opt.seed : 1);
    Node root;
    int leafEvals = 0;

    /* 在 curGame 这个**当前局面**上展开 node (不是根局面!) */
    auto expand = [&](IGameEnv &curGame, Node &node) {
        if (node.expanded) {
            return;
        }
        node.expanded = true;
        const EnvResult r = curGame.result();
        if (r != EnvResult::ONGOING) {
            node.terminal = true;
            node.value = terminalValueFor(r, curGame.sideToMove());
            return;
        }
        Evaluation ev;
        if (!eval.evaluate(curGame, ev)) {
            ev.prior.assign((size_t)curGame.actionDim(), 0.0f);
            ev.value = 0.0f;
        }
        leafEvals++;
        node.value = std::max(-1.0f, std::min(1.0f, ev.value));

        std::vector<int> legal;
        for (int a : curGame.legalActions()) {
            legal.push_back(a);
        }
        if (legal.empty()) {
            /* 无合法动作: 视作和棋 (adapter 应当在 result() 里就把这种情况
             * 判成终局; 走到这里说明 adapter 与契约不一致, 但不要崩) */
            node.terminal = true;
            node.value = 0.0f;
            out.note = "leaf has no legal action";
            return;
        }
        std::vector<float> prior = ev.prior;
        /* 先验按**动作索引**索引 (不是状态维度): 长度不足时补零, 长度多余不管 */
        if ((int)prior.size() < curGame.actionDim()) {
            prior.resize((size_t)curGame.actionDim(), 0.0f);
        }
        /* 只保留合法动作; 先验必须**在合法动作上归一** (P 和 = 1)。
         * 不归一会有两个实测后果:
         *   1) rollout 叶子的先验是全 0, 被 eps 抬到 1e-6 后探索项 u≈0,
         *      搜索退化成"只看 Q";
         *   2) 这时未访问的兄弟节点 q = parentQ - fpu 与已访问节点打平,
         *      tie-break 按索引走, 于是永远只走第一个孩子 ——
         *      test_rlcommon_search 的 rollout 用例(一直挑"取 1")就是这么抓到的。 */
        double priorSum = 0.0;
        for (int a : legal) {
            if (a >= 0 && a < (int)prior.size() && prior[(size_t)a] > 0.0f) {
                priorSum += (double)prior[(size_t)a];
            }
        }
        const float n = (float)legal.size();
        const bool uniformPrior = priorSum <= 1e-12;
        /* 先验温度 (opt.priorTemperature): p ← p^(1/T) 再归一。
         * 只作用在**已归一、非负**的概率上 —— 这样对任何 Evaluator 都成立
         * (对 softmax(z) 来说等价于 softmax(z/T), 但本函数不认识 z)。 */
        const float pTemp =
            (opt.priorTemperature > 0.0f) ? std::max(0.05f, std::min(20.0f, opt.priorTemperature))
                                          : 1.0f;
        const bool sharpen = std::fabs(pTemp - 1.0f) > 1e-6f;
        std::vector<std::pair<int, float>> items;
        items.reserve(legal.size());
        for (int a : legal) {
            float p = uniformPrior
                          ? 1.0f / n
                          : (float)((double)((a >= 0 && a < (int)prior.size()) ? prior[(size_t)a]
                                                                             : 0.0f) /
                                    priorSum);
            if (p < 0.0f) {
                p = 0.0f;
            }
            items.emplace_back(a, p);
        }
        if (sharpen && !uniformPrior) {
            const float invT = 1.0f / pTemp;
            double sumT = 0.0;
            for (auto &it : items) {
                it.second = (it.second > 0.0f) ? std::pow(it.second, invT) : 0.0f;
                sumT += (double)it.second;
            }
            if (sumT > 1e-12) {
                for (auto &it : items) {
                    it.second = (float)((double)it.second / sumT);
                }
            } else {
                /* 全部下溢成 0: 退回均匀, 不让树失去引导 */
                for (auto &it : items) {
                    it.second = 1.0f / n;
                }
            }
        }
        for (auto &it : items) {
            float p = it.second;
            /* Dirichlet 噪声加在归一后的先验上 (两者和为 1, 混合后仍为 1) */
            if (opt.addDirichlet) {
                p = p * (1.0f - opt.dirichletEps) + opt.dirichletEps / n;
            }
            it.second = std::max(p, 1e-6f);
        }
        std::stable_sort(items.begin(), items.end(),
                         [](const std::pair<int, float> &x, const std::pair<int, float> &y) {
                             return x.second > y.second;
                         });
        node.children.clear();
        node.actions.clear();
        for (auto &it : items) {
            auto ch = std::make_unique<Node>();
            ch->prior = it.second;
            node.children.push_back(std::move(ch));
            node.actions.push_back(it.first);
        }
    };

    for (int it = 0; it < opt.iterations; it++) {
        /* 从根局面克隆一个可走子的副本; 每次模拟重建 (用完即弃) */
        std::unique_ptr<IGameEnv> curGame(game.clone());
        std::vector<Node *> path;

        /* 下降 -> 在**第一个未展开的节点**上展开 -> 立刻回传。
         *
         * 这里的控制流被写错过一次: 原写法是"展开 child 后继续循环", 而 expand 会
         * 给这个孩子建出 children, 于是"遇到空 children 才停"的条件永远不成立 ——
         * 一次模拟从根一路下到终局 (国际象棋实测深度约 86 步, 每次模拟 86 次网络
         * 前向, 慢 90 倍, `leafEvals=5531/64 次迭代`)。搜索因此退化成"用网络做一次
         * 完整 rollout", 而表面上照样能选中正确的着法 (终局值仍被算进去), 所以
         * 玩具环境里完全看不出来 —— 是"搜索开销对照"那一栏把它量出来的。
         * 现在: 未展开 => 展开并 break; 已展开 => 按 PUCT 下降。 */
        auto *cur = &root;
        path.push_back(cur);
        for (;;) {
            if (!cur->expanded) {
                expand(*curGame, *cur);
                break;
            }
            if (cur->terminal || cur->children.empty()) {
                break;   /* 终局节点没有孩子 */
            }
            /* PUCT (父方视角)
             * 节点存的是"**本节点**走子方视角"的值 (见 backup); 而选择要回答的
             * 问题是"父方走哪一步对我最好" —— 所以必须取负号。漏掉这个负号,
             * 搜索会专门挑对自己**最差**的那一手, 而且表面上照样跑得动
             * (test_rlcommon_search 的 "pile=4 必败应得 -1" 断言就是抓这个的)。 */
            const float parentQ = cur->visits > 0 ? cur->valueSum / (float)cur->visits : 0.0f;
            const float sqrtPat = std::sqrt((float)cur->visits + 1.0f);
            int best = 0;
            float bestScore = -1e30f;
            for (size_t i = 0; i < cur->children.size(); i++) {
                const Node &ch = *cur->children[i];
                const float q = ch.visits > 0
                                    ? -(ch.valueSum / (float)ch.visits)
                                    : (ch.terminal ? -ch.value
                                                   : parentQ - opt.fpuReduction);
                const float u = opt.c_puct * ch.prior * sqrtPat / (1.0f + (float)ch.visits);
                if (q + u > bestScore) {
                    bestScore = q + u;
                    best = (int)i;
                }
            }
            curGame->step(cur->actions[(size_t)best]);
            cur = cur->children[(size_t)best].get();
            path.push_back(cur);
        }

        /* 回传: 叶值按"与叶子的距离"翻号; 节点值一律存本节点走子方视角 */
        const int last = (int)path.size() - 1;
        const float leafVal = path[(size_t)last]->value;
        for (int i = last; i >= 0; i--) {
            const int dist = last - i;
            const float v = ((dist % 2) == 0) ? leafVal : -leafVal;
            path[(size_t)i]->visits++;
            path[(size_t)i]->valueSum += v;
        }
    }

    out.leafEvals = leafEvals;
    out.expandedNodes = 1 + (int)root.children.size();
    out.rootValue = root.visits > 0 ? root.valueSum / (float)root.visits : 0.0f;
    /* 调试出口 (不设环境变量时零成本): 打印根的各分支访问数与均值,
     * 排查"搜索认为某手值多少"时唯一靠得住的读数 */
    if (std::getenv("RLCOMMON_MCTS_DBG") != nullptr) {
        std::printf("[mcts] root visits=%d vsum=%.3f value=%.3f iters=%d\n", root.visits,
                    root.valueSum, out.rootValue, opt.iterations);
        for (size_t i = 0; i < root.children.size(); i++) {
            const Node &ch = *root.children[i];
            std::printf("   a=%-4d prior=%.3f visits=%-4d vsum=%8.3f avg=%8.3f "
                        "leaf=%.3f term=%d kids=%zu\n",
                        root.actions[i], ch.prior, ch.visits, ch.valueSum,
                        ch.visits > 0 ? ch.valueSum / (float)ch.visits : 0.0f, ch.value,
                        ch.terminal ? 1 : 0, ch.children.size());
        }
        std::fflush(stdout);
    }
    if (root.children.empty()) {
        out.note = out.note.empty() ? "no legal action" : out.note;
        return -1;
    }

    double totalVisits = 0.0;
    for (auto &ch : root.children) {
        totalVisits += ch->visits;
    }
    out.rootPolicy.assign((size_t)game.actionDim(), 0.0f);
    for (size_t i = 0; i < root.children.size(); i++) {
        out.actions.push_back(root.actions[i]);
        out.visits.push_back(root.children[i]->visits);
        out.rootPrior.push_back(root.children[i]->prior);
        out.rootPolicy[(size_t)root.actions[i]] =
            totalVisits > 0.0 ? (float)(root.children[i]->visits / totalVisits) : 0.0f;
    }

    int chosen = 0;
    if (opt.temperature <= 1e-6f) {
        for (size_t i = 1; i < out.visits.size(); i++) {
            if (out.visits[i] > out.visits[(size_t)chosen]) {
                chosen = (int)i;
            }
        }
    } else {
        const float invT = 1.0f / opt.temperature;
        std::vector<float> w(out.visits.size(), 0.0f);
        for (size_t i = 0; i < out.visits.size(); i++) {
            w[i] = std::pow((float)out.visits[i], invT);
        }
        chosen = sampleByWeights(w, rng);
        if (chosen < 0) {
            chosen = 0;
        }
    }
    const Node &bestNode = *root.children[(size_t)chosen];
    const float bestChild = bestNode.visits > 0 ? bestNode.valueSum / (float)bestNode.visits
                                                : bestNode.value;
    out.action = out.actions[(size_t)chosen];
    /* bestValue 报**根方视角** (与 MctsResult.bestValue 的口径一致):
     * "搜索认为这一手对走子方值多少" —— 所以是子节点值的相反数。 */
    out.bestValue = -bestChild;
    out.note = "iters=" + std::to_string(opt.iterations) +
               ", nodes=" + std::to_string(out.expandedNodes) +
               ", leafEvals=" + std::to_string(leafEvals);
    return out.action;
}

} // namespace rlcommon
