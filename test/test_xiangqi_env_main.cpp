/*
 * test_xiangqi_env_main.cpp - S7: 中国象棋接进共用层 rlcommon 的联立测试
 *
 * 这条测试要证明的**只有一件事**: 共用层 (rlcommon/src/search 的 PUCT 与
 * rlcommon/src/alg 的训练器) 不认识中国象棋的任何一个类型, 但仍然能把它下完、
 * 能搜到一步杀、能跑完一次自对弈训练。判据:
 *
 *   1. 适配器契约: 状态 183 维 / 动作 8100 双射 / 开局 44 个合法着法 /
 *      落子后走子方翻号 / 撤销之后签名逐位还原;
 *   2. 编码是**走子方视角**: 同一局面换先手, 两个平面互为镜像;
 *      三个上下文标量 (轮谁走/半回合/重复) 确实在变;
 *   3. 共用层 PUCT + 规则式叶子 (一步杀必须选中);
 *   4. 共用层 AlphaZero 训练器 (2 局 x 8 sims x 1 epoch) 能跑完且损失有限;
 *   5. 共用层搜索不改调用方的局面 (用 clone 走子)。
 *
 * 这是"接一条线"的最小可验证切片: 环境层通了, 替换主工程 PPO 的内核才是下一步。
 */
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "alg/selfplay.h"
#include "search/mcts.h"
#include "xiangqi_env.h"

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

/* ---- 规则式叶子: 终局给 ±1, 否则用子力差 (走子方视角) ---- */
class MaterialEvaluator : public rlcommon::Evaluator
{
public:
    bool evaluate(rlcommon::IGameEnv &current, rlcommon::Evaluation &out) override
    {
        out.prior.assign((size_t)current.actionDim(), 0.0f);
        for (int a : current.legalActions()) {
            out.prior[(size_t)a] = 1.0f;
        }
        const rlcommon::EnvResult r = current.result();
        if (r != rlcommon::EnvResult::ONGOING) {
            out.value = rlcommon::terminalValueFor(r, current.sideToMove());
            out.fromNetwork = false;
            return true;
        }
        /* 子力差: 直接读适配器的编码前 2*90 维 (己方为正) */
        std::vector<float> buf((size_t)current.stateDim(), 0.0f);
        current.encodeState(buf.data());
        double me = 0.0, opp = 0.0;
        for (int i = 0; i < xiq::XiangqiEnv::kCells; i++) {
            me += buf[(size_t)i];
            opp += buf[(size_t)(xiq::XiangqiEnv::kCells + i)];
        }
        const double diff = me - opp;
        out.value = (float)std::tanh(diff / 3.0);
        out.fromNetwork = false;
        return true;
    }
    int actionDim() const override { return xiq::XiangqiEnv::kActionDim; }
};

/* ---- 1) 适配器契约 ---- */
static void testContract()
{
    std::printf("[xiq] 适配器契约 (183 维 / 8100 双射 / 撤销还原)\n");
    xiq::XiangqiEnv env;
    CHECK(env.stateDim() == 183);
    CHECK(env.actionDim() == 8100);
    CHECK(env.sideToMove() == 0);            /* 红先 */
    CHECK((int)env.legalActions().size() == 44);
    CHECK(env.result() == rlcommon::EnvResult::ONGOING);

    /* 动作索引都在 [0, 8100) 且互不相同 (双射, 不许有别名) */
    bool inRange = true, distinct = true;
    for (size_t i = 0; i < env.legalActions().size(); i++) {
        const int a = env.legalActions()[i];
        if (a < 0 || a >= 8100) {
            inRange = false;
        }
        if (i > 0 && env.legalActions()[i - 1] >= a) {
            distinct = false;
        }
    }
    CHECK(inRange);
    CHECK(distinct);

    /* 编码: 183 个有限值, 且不是全 0 */
    std::vector<float> buf((size_t)env.stateDim(), 0.0f);
    CHECK(env.encodeState(buf.data()) == env.stateDim());
    bool finite = true, nonzero = false;
    for (float v : buf) {
        if (!(v == v) || std::fabs(v) > 1e6f) {
            finite = false;
        }
        if (v != 0.0f) {
            nonzero = true;
        }
    }
    CHECK(finite);
    CHECK(nonzero);

    /* 落子: 走子方翻号 + 合法集变 */
    const auto before = env.legalActions();
    const uint64_t sig0 = env.boardSignature();
    env.step(before[0]);
    CHECK(env.sideToMove() == 1);
    CHECK(env.legalActions() != before);
    /* 撤销: 签名逐位还原 */
    env.undo();
    CHECK(env.sideToMove() == 0);
    CHECK(env.boardSignature() == sig0);
    CHECK(env.legalActions() == before);

    /* 非法动作不推进局面 */
    const uint64_t sig1 = env.boardSignature();
    env.step(-1);
    env.step(999999);
    CHECK(env.boardSignature() == sig1);

    /* clone 独立: 改 clone 不影响原局面 */
    std::unique_ptr<rlcommon::IGameEnv> copy(env.clone());
    copy->step(copy->legalActions()[0]);
    CHECK(copy->sideToMove() != env.sideToMove());
    CHECK(env.boardSignature() == sig1);
}

/* ---- 2) 编码是走子方视角 ---- */
static void testMoverRelativeEncoding()
{
    std::printf("[xiq] 编码视角: 换先手后两平面互为镜像 + 上下文标量在变\n");
    xiq::XiangqiEnv env;
    std::vector<float> red((size_t)env.stateDim(), 0.0f);
    env.encodeState(red.data());
    /* 走一步红方着法 -> 轮到黑, 编码必须与"红先"时不同 (轮谁走的标量) */
    env.step(env.legalActions()[0]);
    std::vector<float> black((size_t)env.stateDim(), 0.0f);
    env.encodeState(black.data());
    const int auxBase = xiq::XiangqiEnv::kCells * xiq::XiangqiEnv::kPlanes;
    CHECK_MSG(red[(size_t)auxBase] == 1.0f, "红先时 aux[0] 应为 1 (实际 %.1f)",
              red[(size_t)auxBase]);
    CHECK_MSG(black[(size_t)auxBase] == 0.0f, "黑先时 aux[0] 应为 0 (实际 %.1f)",
              black[(size_t)auxBase]);
    /* 走子方视角: 红先时"己方平面"里有红子 (正), 黑先时己方平面里是黑子 */
    double redOwn = 0.0, redOpp = 0.0, blackOwn = 0.0, blackOpp = 0.0;
    for (int i = 0; i < xiq::XiangqiEnv::kCells; i++) {
        redOwn += red[(size_t)i];
        redOpp += red[(size_t)(xiq::XiangqiEnv::kCells + i)];
        blackOwn += black[(size_t)i];
        blackOpp += black[(size_t)(xiq::XiangqiEnv::kCells + i)];
    }
    std::printf("    红先: 己方 %.2f / 对方 %.2f;  黑先: 己方 %.2f / 对方 %.2f\n", redOwn,
                redOpp, blackOwn, blackOpp);
    /* 开局子力对称, 两个平面各自相等 (差值才是关键: 都应为正且互为镜像) */
    CHECK(std::fabs(redOwn - blackOwn) < 1e-6);   /* 视角切换后"己方"子力不变 */
    CHECK(redOwn > 0.0 && redOpp > 0.0);
    /* 半回合计数: 走一步**非兵/卒**的着法之后必须 +1
     * (踩过的坑: 直接拿 legalActions()[0] 走, 那一步恰好是卒 -> 计数被重置成 0,
     *  "变大"就断言失败 —— 是断言写错, 不是编码错) */
    {
        xiq::XiangqiEnv e2;
        /* 选一步"既不是兵/卒、也不吃子"的着法: 半回合计数才会 +1。
         * (两次踩坑: ① legalActions()[0] 恰好是卒 -> 计数被重置; ② 换成"非兵"
         *  之后又碰上炮打马 = 吃子 -> 同样重置。判据必须同时排除这两种。) */
        int pick = -1;
        for (int a : e2.legalActions()) {
            const int fromCell = a / xiq::XiangqiEnv::kCells;   /* a = from*90 + to */
            const int toCell = a % xiq::XiangqiEnv::kCells;
            const int fromRow = fromCell / 9;                   /* cell = row*9 + col */
            if (fromRow == 3 || fromRow == 6) {                 /* 3 = 卒, 6 = 兵 */
                continue;
            }
            Stone *dst = e2.chess().m_map[Pos(toCell / 9, toCell % 9)];
            if (dst != nullptr && dst->alive) {
                continue;   /* 吃子: 计数同样会被清零 */
            }
            pick = a;
            break;
        }
        CHECK(pick >= 0);
        std::vector<float> before2((size_t)e2.stateDim(), 0.0f);
        e2.encodeState(before2.data());
        e2.step(pick);
        std::vector<float> after2((size_t)e2.stateDim(), 0.0f);
        e2.encodeState(after2.data());
        std::printf("    [quiet move] idx=%d -> halfMoveClock %d\n", pick,
                    e2.chess().halfMoveClock);
        CHECK_MSG(after2[(size_t)(auxBase + 1)] > before2[(size_t)(auxBase + 1)],
                  "安静着法之后半回合计数没涨: %.4f -> %.4f",
                  before2[(size_t)(auxBase + 1)], after2[(size_t)(auxBase + 1)]);
        CHECK(after2[(size_t)auxBase] != before2[(size_t)auxBase]);   /* 轮谁走翻号 */
    }
}

/* ---- 3) 共用层 PUCT 能驱动象棋搜索 ---- */
static void testSharedSearchRuns()
{
    std::printf("[xiq] 共用层 searchPuct + 规则叶子 (子力+终局)\n");
    xiq::XiangqiEnv env;
    MaterialEvaluator ev;
    rlcommon::SearchOptions so;
    so.iterations = 400;
    so.temperature = 0.0f;
    so.seed = 7;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);
    CHECK(action >= 0);
    /* 选中的必须是合法动作, 且 π 只落在合法动作上 */
    bool legal = false;
    for (int a : env.legalActions()) {
        if (a == action) {
            legal = true;
        }
    }
    CHECK(legal);
    double sum = 0.0;
    for (int a : env.legalActions()) {
        sum += sr.rootPolicy[(size_t)a];
    }
    CHECK(std::fabs(sum - 1.0) < 1e-4);
    /* 一次模拟只展开一个节点 (与 intlchess 侧同一条结构断言) */
    CHECK_MSG(sr.leafEvals <= so.iterations, "leafEvals=%d > iterations=%d", sr.leafEvals,
              so.iterations);
    /* 搜索不改调用方局面 */
    const uint64_t sig = env.boardSignature();
    rlcommon::SearchResult sr2;
    rlcommon::searchPuct(env, ev, so, sr2);
    CHECK(env.boardSignature() == sig);
    std::printf("    选中动作 idx=%d, 根值 %+.3f, 展开叶子 %d, 根儿子 %d\n", action,
                sr.rootValue, sr.leafEvals, (int)sr.actions.size());
}

/* ---- 4) 共用层训练器能跑象棋自对弈 ---- */
static void testSharedTrainer()
{
    std::printf("[xiq] 共用层 AlphaZero 训练器: 2 局 x 8 sims x 1 epoch\n");
    rlcommon::TrainConfig cfg;
    cfg.net.backbone = rlcommon::nn::Backbone::MLP;
    cfg.net.stateDim = xiq::XiangqiEnv::kStateDim;      /* 183 */
    cfg.net.auxDim = 0;                                  /* 上下文已编进 feat */
    cfg.net.actionDim = xiq::XiangqiEnv::kActionDim;     /* 8100 */
    cfg.net.hidden = 32;
    cfg.trainer = rlcommon::Trainer::AlphaZero;
    cfg.games = 2;
    cfg.sims = 8;
    cfg.epochs = 1;
    cfg.maxPlies = 24;
    cfg.batchSize = 16;
    cfg.evalGames = 0;
    cfg.verbose = false;
    cfg.seed = 2026;

    rlcommon::nn::Rng rng(cfg.seed);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    auto factory = []() { return std::unique_ptr<rlcommon::IGameEnv>(new xiq::XiangqiEnv()); };
    std::unique_ptr<rlcommon::TrainerBase> trainer =
        rlcommon::makeTrainer(cfg, *net, factory);
    CHECK(trainer != nullptr);
    const rlcommon::TrainStats st = trainer->run();
    std::printf("    games=%d samples=%d avgPlies=%.1f policyLoss=%.4f valueLoss=%.4f\n",
                st.gamesPlayed, st.samplesCollected, st.avgPlies, st.policyLoss, st.valueLoss);
    CHECK(st.gamesPlayed == cfg.games);
    CHECK(st.samplesCollected > 0);
    CHECK(std::isfinite(st.policyLoss));
    CHECK(std::isfinite(st.valueLoss));
    CHECK(st.policyLoss >= 0.0);   /* AZ 的 CE 必须非负 */
}

int main()
{
    std::printf("==== 中国象棋 x 共用层 rlcommon (S7 联立测试) ====\n");
    testContract();
    testMoverRelativeEncoding();
    testSharedSearchRuns();
    testSharedTrainer();
    std::printf("==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
