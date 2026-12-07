/*
 * test_rlcommon_search.cpp - 搜索骨架 (search/mcts) 的回归测试
 *
 * 关键: 这里**不用任何棋规则**, 用一个"取石子"玩具环境 (单堆, 每次取 1..3,
 * 取到最后一个者胜)。它对搜索提出的要求与围棋/象棋完全同构:
 *   * 深度 >1 的子树是真的子树 (叶子必须在"沿路径走到的那个局面"上展开);
 *   * 值一律是**走子方视角**, 选择时必须换成父方视角 (符号口径);
 *   * 终局由 result() 裁决;
 *   * π 目标 = 根访问分布, 只落在合法动作上。
 *
 * 为什么必须用玩具环境而不是国际象棋: 取石子的**最优值可以闭式解出**
 * (剩 4 的倍数对走子方必败), 所以"搜索有没有搜对"能一行断言, 而不需要
 * 一个"看起来还行"的对手来间接证明。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "search/mcts.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                            \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  " fmt "\n", __FILE__, __LINE__,      \
                        ##__VA_ARGS__);                                      \
        }                                                                    \
    } while (0)

/* =========================================================================
 *  玩具环境: 单堆取石子 (take-away)
 *    动作 0/1/2 = 取 1/2/3 个; 取走最后一个者胜; pile=0 时对走子方是输。
 * ========================================================================= */
class TakeAwayEnv : public rlcommon::IGameEnv
{
public:
    static constexpr int kActionDim = 3;

    explicit TakeAwayEnv(int pile = 7) { resetTo(pile, 0); }

    void reset() override { resetTo(7, 0); }
    void resetTo(int pile, int side)
    {
        m_pile = pile;
        m_side = side;
        m_res = rlcommon::EnvResult::ONGOING;
        m_ply = 0;
        m_stack.clear();
        m_legal.clear();
        refreshLegal();
    }

    int encodeState(float *out) const override
    {
        out[0] = (float)m_pile / 8.0f;
        out[1] = (float)m_side;
        return 2;
    }
    int stateDim() const override { return 2; }
    int actionDim() const override { return kActionDim; }
    const std::vector<int> &legalActions() const override { return m_legal; }

    rlcommon::StepResult step(int action) override
    {
        rlcommon::StepResult r;
        bool ok = false;
        for (int a : m_legal) {
            if (a == action) {
                ok = true;
                break;
            }
        }
        if (!ok || m_res != rlcommon::EnvResult::ONGOING) {
            return r;   /* 非法/已终局: 不改局面 (可观测的调用方 bug) */
        }
        Snapshot s{ m_pile, m_side, m_res, m_ply };
        m_stack.push_back(s);
        m_pile -= action + 1;
        m_side = 1 - m_side;
        m_ply++;
        if (m_pile == 0) {
            /* 刚走完的一方赢 (side 已经翻了, 所以赢家是 1 - m_side) */
            m_res = (1 - m_side) == 0 ? rlcommon::EnvResult::FIRST_WINS
                                      : rlcommon::EnvResult::SECOND_WINS;
            r.reward = 1.0f;
        }
        refreshLegal();
        r.done = m_res != rlcommon::EnvResult::ONGOING;
        r.result = m_res;
        return r;
    }

    rlcommon::EnvResult result() const override { return m_res; }
    int sideToMove() const override { return m_side; }
    uint64_t hash() const override
    {
        return (uint64_t)m_pile * 131ull + (uint64_t)m_side * 7ull +
               (uint64_t)m_res * 100003ull;
    }
    int moveToAction(int moveIndex) const override { return moveIndex; }
    int actionToMove(int action) const override { return action; }

    void undo() override
    {
        if (m_stack.empty()) {
            return;
        }
        const Snapshot s = m_stack.back();
        m_stack.pop_back();
        m_pile = s.pile;
        m_side = s.side;
        m_res = s.res;
        m_ply = s.ply;
        refreshLegal();
    }

    rlcommon::IGameEnv *clone() const override { return new TakeAwayEnv(*this); }

private:
    struct Snapshot
    {
        int pile;
        int side;
        rlcommon::EnvResult res;
        int ply;
    };

    void refreshLegal()
    {
        m_legal.clear();
        if (m_res != rlcommon::EnvResult::ONGOING) {
            return;
        }
        for (int a = 0; a < kActionDim; a++) {
            if (a + 1 <= m_pile) {
                m_legal.push_back(a);
            }
        }
    }

    int m_pile = 7;
    int m_side = 0;
    rlcommon::EnvResult m_res = rlcommon::EnvResult::ONGOING;
    std::vector<int> m_legal;
    std::vector<Snapshot> m_stack;
};

/* =========================================================================
 *  精确估值器: 取石子的最优值 (走子方视角), 与搜索完全独立
 *    pile == 0          -> -1 (轮到谁走谁已经输了)
 *    pile % 4 == 0      -> -1 (取 4 的倍数者败: 对手总能补回 4)
 *    否则               -> +1 (取到 pile%4 即可)
 *  这里不用递归, 直接用闭式解 —— 参考实现必须是**独立路径** (规则 4)。
 * ========================================================================= */
static float exactValue(int pile)
{
    if (pile <= 0) {
        return -1.0f;
    }
    return (pile % 4 == 0) ? -1.0f : 1.0f;
}

class ExactEvaluator : public rlcommon::Evaluator
{
public:
    bool evaluate(rlcommon::IGameEnv &current, rlcommon::Evaluation &out) override
    {
        /* 环境编码只给了 pile/8 与 side; 用 step 的副作用反推 pile 不方便,
         * 所以这里按契约直接读环境: 编码第 0 位 * 8 = pile */
        float buf[2] = { 0.0f, 0.0f };
        current.encodeState(buf);
        const int pile = (int)std::lround(buf[0] * 8.0f);
        out.prior.assign((size_t)current.actionDim(), 0.0f);
        /* 先验故意给"均匀": 若搜索看的是根局面而不是叶子局面, 均匀先验 +
         * 常量值会让三个动作的访问数被摊平 —— 断言会立刻抓到。 */
        for (int a : current.legalActions()) {
            out.prior[(size_t)a] = 1.0f;
        }
        out.value = exactValue(pile);
        out.fromNetwork = false;
        return true;
    }
    int actionDim() const override { return TakeAwayEnv::kActionDim; }
};

/* ========================================================================= */

int main()
{
    using namespace rlcommon;

    /* ---- 0) 终局值换算 ---- */
    CHECK(terminalValueFor(EnvResult::FIRST_WINS, 0) == 1.0f);
    CHECK(terminalValueFor(EnvResult::FIRST_WINS, 1) == -1.0f);
    CHECK(terminalValueFor(EnvResult::SECOND_WINS, 0) == -1.0f);
    CHECK(terminalValueFor(EnvResult::SECOND_WINS, 1) == 1.0f);
    CHECK(terminalValueFor(EnvResult::DRAW, 0) == 0.0f);
    CHECK(terminalValueFor(EnvResult::DRAW, 1) == 0.0f);
    CHECK(terminalValueFor(EnvResult::ONGOING, 0) == 0.0f);

    /* ---- 1) 唯一胜着: 5->取1, 6->取2, 7->取3; 4 与 8 是败局 ---- */
    {
        const int winPiles[3] = { 5, 6, 7 };
        for (int i = 0; i < 3; i++) {
            TakeAwayEnv env(winPiles[i]);
            ExactEvaluator ev;
            SearchOptions so;
            so.iterations = 128;
            so.seed = 424242;
            SearchResult sr;
            const int action = searchPuct(env, ev, so, sr);
            const int expect = winPiles[i] % 4 - 1;   /* pile%4 个 -> 索引少 1 */
            CHECK_MSG(action == expect, "pile=%d 选中 %d, 期望 %d (bestValue=%.3f)",
                      winPiles[i], action, expect, sr.bestValue);
            CHECK_MSG(sr.bestValue > 0.5f, "pile=%d bestValue=%.3f (期望 明显为正)",
                      winPiles[i], sr.bestValue);
            CHECK_MSG(sr.rootValue > 0.5f, "pile=%d rootValue=%.3f (期望 >0.5)",
                      winPiles[i], sr.rootValue);
        }
        const int losePiles[2] = { 4, 8 };
        for (int i = 0; i < 2; i++) {
            TakeAwayEnv env(losePiles[i]);
            ExactEvaluator ev;
            SearchOptions so;
            so.iterations = 128;
            SearchResult sr;
            const int action = searchPuct(env, ev, so, sr);
            CHECK_MSG(action >= 0 && action < 3, "pile=%d 选中的动作非法 (%d)",
                      losePiles[i], action);
            /* 必败局: Q 只能是**负的**; 到不到 -1 取决于迭代数 (见下面的收敛表) */
            CHECK_MSG(sr.bestValue < -0.5f, "pile=%d bestValue=%.3f (期望 明显为负)",
                      losePiles[i], sr.bestValue);
            CHECK_MSG(sr.rootValue < 0.0f, "pile=%d rootValue=%.3f (期望 <0)",
                      losePiles[i], sr.rootValue);
        }
    }

    /* ---- 1b) 收敛表: 迭代越多, 必胜局的 bestValue 越接近 +1, 必败局越接近 -1 ----
     * 这张表是"搜索真的在收敛"的证据; 也说明为什么断言只写符号与量级:
     * 有限的探索次数下 Q 一定偏向 0 (探索会强制走一些坏棋)。 */
    {
        const int iters[4] = { 32, 128, 512, 1024 };
        float winPrev = -2.0f, losePrev = 2.0f;
        std::printf("  [收敛表] pile=7 (必胜) / pile=8 (必败):\n");
        for (int i = 0; i < 4; i++) {
            TakeAwayEnv w(7), l(8);
            ExactEvaluator ev;
            SearchOptions so;
            so.iterations = iters[i];
            so.seed = 777;
            SearchResult sw, sl;
            searchPuct(w, ev, so, sw);
            searchPuct(l, ev, so, sl);
            std::printf("    iters=%-5d win: action=%d best=%+.3f   lose: action=%d best=%+.3f\n",
                        iters[i], sw.action, sw.bestValue, sl.action, sl.bestValue);
            CHECK_MSG(sw.bestValue >= winPrev - 1e-3f, "iters=%d 必胜局未单调上升 (%.3f -> %.3f)",
                      iters[i], winPrev, sw.bestValue);
            CHECK_MSG(sl.bestValue <= losePrev + 1e-3f, "iters=%d 必败局未单调下降 (%.3f -> %.3f)",
                      iters[i], losePrev, sl.bestValue);
            winPrev = sw.bestValue;
            losePrev = sl.bestValue;
        }
    }

    /* ---- 2) π 目标 = 根访问分布: 只落合法动作, 和为 1, 总访问 = 迭代数 ---- */
    {
        TakeAwayEnv env(7);
        ExactEvaluator ev;
        SearchOptions so;
        so.iterations = 100;
        SearchResult sr;
        searchPuct(env, ev, so, sr);
        CHECK((int)sr.rootPolicy.size() == TakeAwayEnv::kActionDim);
        double sum = 0.0;
        int visitSum = 0;
        for (int a : env.legalActions()) {
            sum += sr.rootPolicy[(size_t)a];
        }
        for (int v : sr.visits) {
            visitSum += v;
        }
        CHECK(std::fabs(sum - 1.0) < 1e-4);
        /* 第 1 次模拟只用来展开根 (没有孩子可访问), 所以根**孩子**的访问数之和
         * 恰好是 iterations-1。这条断言同时守住"一次模拟只展开一个节点"的结构:
         * 如果降级成"一次模拟下到底", 访问数仍会等于 iterations-1, 但 leafEvals
         * 会暴涨 —— 所以下面再钉一条 leafEvals 上界。 */
        CHECK(visitSum == so.iterations - 1);
        CHECK_MSG(sr.leafEvals <= so.iterations,
                  "leafEvals=%d > iterations=%d: 一次模拟展开了不止一个节点",
                  sr.leafEvals, so.iterations);
        CHECK((int)sr.actions.size() == 3);
        /* 每个合法动作至少被访问一次 (未访问的兄弟会让先验白给) */
        for (int v : sr.visits) {
            CHECK(v > 0);
        }
    }

    /* ---- 3) 深度 >1: pile=2 的子树里 pile=1 之后必须能看见终局 ---- */
    {
        TakeAwayEnv env(2);   /* 取 2 个获胜 (动作索引 1) */
        ExactEvaluator ev;
        SearchOptions so;
        so.iterations = 64;
        SearchResult sr;
        const int action = searchPuct(env, ev, so, sr);
        CHECK_MSG(action == 1, "pile=2 选中 %d, 期望 1", action);
        CHECK(sr.bestValue > 0.9f);
        /* 树里确实展开过终局叶子: 存在被选中的孩子, 其价值是 +1 */
        CHECK(sr.expandedNodes >= 2);
    }

    /* ---- 4) 搜索不改调用方的局面 (契约: 内部用 clone 走子) ---- */
    {
        TakeAwayEnv env(6);
        ExactEvaluator ev;
        const uint64_t h0 = env.hash();
        const int s0 = env.sideToMove();
        const int n0 = (int)env.legalActions().size();
        const int ply0 = env.plyCount();
        SearchOptions so;
        so.iterations = 32;
        SearchResult sr;
        searchPuct(env, ev, so, sr);
        CHECK(env.hash() == h0);
        CHECK(env.sideToMove() == s0);
        CHECK((int)env.legalActions().size() == n0);
        CHECK(env.plyCount() == ply0);
    }

    /* ---- 5) 终局局面: 返回 -1, 不崩 ---- */
    {
        TakeAwayEnv env;
        env.step(2);          /* 7 -> 4 */
        env.step(0);          /* 4 -> 3 */
        env.step(2);          /* 3 -> 0: 终局 */
        CHECK(env.result() != EnvResult::ONGOING);
        CHECK(env.legalActions().empty());
        ExactEvaluator ev;
        SearchOptions so;
        so.iterations = 16;
        SearchResult sr;
        const int action = searchPuct(env, ev, so, sr);
        CHECK(action == -1);
        CHECK(!sr.note.empty());
    }

    /* ---- 6) rollout 叶子 (无网络通道): 7 -> 仍应选中"取 3" ---- */
    {
        TakeAwayEnv env(7);
        RolloutEvaluator ev(200, 987654321ull);
        SearchOptions so;
        so.iterations = 400;
        so.seed = 13579;
        SearchResult sr;
        const int action = searchPuct(env, ev, so, sr);
        CHECK_MSG(action == 2, "rollout: pile=7 选中 %d, 期望 2 (visits=%d,%d,%d)",
                  action, sr.visits.size() > 0 ? sr.visits[0] : -1,
                  sr.visits.size() > 1 ? sr.visits[1] : -1,
                  sr.visits.size() > 2 ? sr.visits[2] : -1);
        CHECK(sr.leafEvals > 0);
    }

    /* ---- 7) 同种子确定: 两次搜索逐项一致 ---- */
    {
        TakeAwayEnv e1(7), e2(7);
        ExactEvaluator ev;
        SearchOptions so;
        so.iterations = 64;
        so.seed = 2024;
        SearchResult a, b;
        const int aa = searchPuct(e1, ev, so, a);
        const int bb = searchPuct(e2, ev, so, b);
        CHECK(aa == bb);
        CHECK(a.visits == b.visits);
        CHECK(a.rootPolicy == b.rootPolicy);
    }

    /* ---- 8) 温度采样: 分布仍只在合法动作上, 且不同种子能给出不同结果 ---- */
    {
        bool varied = false;
        for (uint64_t seed = 1; seed <= 24; seed++) {
            TakeAwayEnv env(6);
            ExactEvaluator ev;
            SearchOptions so;
            so.iterations = 8;      /* 少量迭代 -> 访问分布接近均匀, 采样才会散开 */
            so.temperature = 1.0f;
            so.addDirichlet = true;
            so.dirichletEps = 0.5f;
            so.seed = seed;
            SearchResult sr;
            const int action = searchPuct(env, ev, so, sr);
            CHECK(action >= 0 && action < TakeAwayEnv::kActionDim);
            if (action != 1) {
                varied = true;
            }
        }
        CHECK(varied);
    }

    /* ---- 9) 先验只影响排序, 不影响"只能落合法动作" ---- */
    {
        TakeAwayEnv env(1);       /* 只有"取 1"合法 */
        ExactEvaluator ev;
        SearchOptions so;
        so.iterations = 16;
        SearchResult sr;
        const int action = searchPuct(env, ev, so, sr);
        CHECK(action == 0);
        CHECK((int)sr.actions.size() == 1);
        CHECK(sr.rootPolicy[0] > 0.99f);
        CHECK(sr.rootPolicy[(size_t)1] == 0.0f);
        CHECK(sr.rootPolicy[(size_t)2] == 0.0f);
    }

    std::printf("==== test_rlcommon_search: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
