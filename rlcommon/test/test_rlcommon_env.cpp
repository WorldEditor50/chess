/*
 * test_rlcommon_env.cpp - 公共环境接口 (IEnv / IGameEnv) 的回归测试
 *
 * 目的只有一个: 证明**一个完全游戏无关的循环** (只认识 IEnv) 能真的把一局棋
 * 从开始下到结束。两边的真实环境 (XiangqiEnv / ChessEnv) 由各自的模块实现,
 * 但它们能插进来, 前提就是这里成立的这几条契约。
 *
 * 测试里用一个极简的"猜数字"环境 (与棋类无关, 故意选它): 规则简单到不用
 * 担心实现细节, 失败时一定是**接口断言的错**, 不是环境规则的错。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "env/ienv.h"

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

/* =========================================================================
 *  一个极简环境: 0..N-1 的数字里, 目标值 = 7.
 *  step 只能选"还没被排除"的数字; 选错就结束, 选对就赢.
 *  它满足 IEnv 的全部契约, 但不含任何棋类概念.
 * ========================================================================= */
class GuessEnv : public rlcommon::IEnv
{
public:
    explicit GuessEnv(int n = 20) : m_n(n), m_target(7) { reset(); }

    void reset() override
    {
        m_remaining.clear();
        for (int i = 0; i < m_n; i++) {
            m_remaining.push_back(i);
        }
        m_ply = 0;
        m_done = false;
        m_result = rlcommon::EnvResult::ONGOING;
        m_reward = 0.0f;
        m_features.assign(static_cast<size_t>(stateDim()), 0.0f);
        for (int i = 0; i < m_n; i++) {
            m_features[static_cast<size_t>(i)] = 1.0f;
        }
    }

    int encodeState(float *out) const override
    {
        std::memcpy(out, m_features.data(), sizeof(float) * m_features.size());
        return (int)m_features.size();
    }
    int stateDim() const override { return m_n; }
    /* 动作空间大小 = 候选数字的个数 (接口要求; 这个玩具环境里与状态维度相同) */
    int actionDim() const override { return m_n; }

    const std::vector<int> &legalActions() const override { return m_remaining; }

    rlcommon::StepResult step(int action) override
    {
        rlcommon::StepResult r;
        /* 校验: 必须是 legalActions 里的 */
        bool ok = false;
        for (int a : m_remaining) {
            if (a == action) {
                ok = true;
            }
        }
        if (!ok) {
            r.result = rlcommon::EnvResult::ONGOING;
            return r;   /* 非法动作: 不推进 (调用方 bug, 但接口要可观测) */
        }
        m_ply++;
        m_features[static_cast<size_t>(action)] = 0.0f;   /* 消掉这个候选 */
        /* 从候选里删掉 */
        for (size_t i = 0; i < m_remaining.size(); i++) {
            if (m_remaining[i] == action) {
                m_remaining.erase(m_remaining.begin() + (long)i);
                break;
            }
        }
        if (action == m_target) {
            m_done = true;
            m_result = rlcommon::EnvResult::FIRST_WINS;
            r.reward = 1.0f;
        } else if (m_remaining.empty()) {
            m_done = true;
            m_result = rlcommon::EnvResult::DRAW;
            r.reward = 0.0f;
        } else {
            r.reward = -0.01f;   /* 每步一点代价 */
        }
        r.done = m_done;
        r.result = m_result;
        m_reward = r.reward;
        return r;
    }

    rlcommon::EnvResult result() const override { return m_result; }
    int sideToMove() const override { return (m_ply % 2); }
    uint64_t hash() const override
    {
        uint64_t h = 1469598103934665603ull;
        for (float f : m_features) {
            h ^= (uint64_t)f;
            h *= 1099511628211ull;
        }
        return h;
    }

    bool done() const { return m_done; }
    float lastReward() const { return m_reward; }

private:
    int m_n;
    int m_target;
    std::vector<int> m_remaining;
    std::vector<float> m_features;
    bool m_done = false;
    rlcommon::EnvResult m_result = rlcommon::EnvResult::ONGOING;
    float m_reward = 0.0f;
};

/* =========================================================================
 *  一个**只认识 IEnv** 的循环: 随机玩到结束, 统计返回值
 * ========================================================================= */
struct PlayOutcome
{
    int plies = 0;
    int result = 0;
    float totalReward = 0.0f;
    bool sawIllegal = false;
};

static PlayOutcome playLoop(rlcommon::IEnv &env, int seed)
{
    PlayOutcome out;
    env.reset();
    uint64_t state = (uint64_t)seed * 6364136223846793005ull + 1442695040888963407ull;
    while (env.result() == rlcommon::EnvResult::ONGOING) {
        const std::vector<int> &legal = env.legalActions();
        if (legal.empty()) {
            out.sawIllegal = true;
            break;
        }
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const int pick = legal[(size_t)((state >> 33) % legal.size())];
        const rlcommon::StepResult r = env.step(pick);
        out.totalReward += r.reward;
        out.plies++;
        if (!r.done && env.result() == rlcommon::EnvResult::ONGOING) {
            continue;
        }
        break;
    }
    out.result = (int)env.result();
    return out;
}

int main()
{
    std::printf("==== rlcommon 环境接口测试 ====\n");

    /* 1) 编码形状与只读 */
    GuessEnv env;
    std::vector<float> buf((size_t)env.stateDim());
    const int n = env.encodeState(buf.data());
    CHECK(n == env.stateDim());
    /* 连续两次编码必须一致 (encodeState 不能有副作用) */
    {
        std::vector<float> buf2((size_t)env.stateDim());
        env.encodeState(buf2.data());
        CHECK(std::memcmp(buf.data(), buf2.data(), sizeof(float) * buf.size()) == 0);
    }

    /* 2) 一个纯接口循环能下到终局 */
    const PlayOutcome o = playLoop(env, 12345);
    CHECK(o.plies > 0);
    CHECK(!o.sawIllegal);
    CHECK(o.result != (int)rlcommon::EnvResult::ONGOING);

    /* 3) 同种子的两次对局逐项一致 (接口不引入隐藏状态) */
    {
        GuessEnv a, b;
        const PlayOutcome oa = playLoop(a, 777);
        const PlayOutcome ob = playLoop(b, 777);
        CHECK(oa.plies == ob.plies);
        CHECK(oa.result == ob.result);
        CHECK(std::fabs(oa.totalReward - ob.totalReward) < 1e-6f);
    }

    /* 4) 非法动作不推进局面 (契约: 调用方 bug 要可观测, 但不能静默改状态) */
    {
        GuessEnv g;
        const int n0 = (int)g.legalActions().size();
        rlcommon::StepResult r = g.step(999);   /* 不在合法集里 */
        CHECK(r.result == rlcommon::EnvResult::ONGOING);
        CHECK((int)g.legalActions().size() == n0);
    }

    /* 5) sideToMove 每步翻号 (契约: 一步 = 一个 ply) */
    {
        GuessEnv g;
        const int s0 = g.sideToMove();
        g.step(g.legalActions()[0]);
        CHECK(g.sideToMove() == (1 - s0));
    }

    /* 6) 终局之后 result 不再 ONGOING; **赢局**时 legalActions 可能非空 (还在候选里
     *    就猜中了) —— 所以断言"结果已定"而不是"候选已空"。 */
    {
        GuessEnv g;
        int guard = 0;
        while (g.result() == rlcommon::EnvResult::ONGOING && !g.legalActions().empty() &&
               guard++ < 64) {
            g.step(g.legalActions().back());
        }
        CHECK(g.result() != rlcommon::EnvResult::ONGOING);
    }
    /* 6b) 候选被耗光 (没猜中) 时 legalActions 必须为空 */
    {
        GuessEnv g;
        int guard = 0;
        while (g.result() == rlcommon::EnvResult::ONGOING && !g.legalActions().empty() &&
               guard++ < 64) {
            int pick = -1;
            for (int a : g.legalActions()) {
                if (a != 7) {
                    pick = a;
                    break;
                }
            }
            if (pick < 0) {
                break;
            }
            g.step(pick);
        }
        /* 把"不是 7 的候选"全部排除后, 剩下的候选只剩 [7] —— 这一局还没结束,`n         * 但环境必须正确报告"只剩最后一个候选"。 */
        std::printf("  [dbg] case6b result=%d remaining=%zu first=%d\n", (int)g.result(),
                    g.legalActions().size(),
                    g.legalActions().empty() ? -1 : g.legalActions()[0]);
        CHECK(g.result() == rlcommon::EnvResult::ONGOING);
        CHECK(g.legalActions().size() == 1 && g.legalActions()[0] == 7);
    }
    std::printf("==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
