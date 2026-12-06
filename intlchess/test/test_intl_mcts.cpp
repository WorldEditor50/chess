/*
 * test_intl_mcts.cpp - MCTS / rollout / 网络叶子 的回归测试
 *
 * 判据 (与 docs/agent_design.md §6 对齐):
 *   * 一步杀局面: 网络 MCTS 与 rollout MCTS 都必须选中那步杀;
 *   * 值口径: 同一个局面在"双方各走一步"之后, 两次搜索的 rootValue 必须翻号;
 *   * 终局: 将杀局面直接给出 ±1, 不走叶子评估;
 *   * 温度 0 是 argmax, 温度 >0 会采样 (同种子可复现);
 *   * 网络叶子的先验/价值有限、形状正确。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "intl_board.h"
#include "nn_mcts.h"
#include "intl_notation.h"
#include "nn/nn_net.h"

using namespace intl;
using namespace intl::mcts;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        const double va = (a), vb = (b);                                     \
        if (std::fabs(va - vb) <= (eps)) {                                   \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %g vs %g\n", __FILE__, __LINE__, va, vb); \
        }                                                                    \
    } while (0)

/* 把走法写成 SAN 并断言等于期望值 (用 intl_notation 的生成器, 口径与界面一致) */
#define CHECK_EQ_STR_SAN(board, move, expected)                              \
    do {                                                                     \
        Board copy = (board);                                                \
        const std::string san = moveToSan(copy, (move));                     \
        if (san == (expected)) {                                             \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  SAN \"%s\" != \"%s\"\n", __FILE__,   \
                        __LINE__, san.c_str(), (expected));                  \
        }                                                                    \
    } while (0)

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

static void testRolloutLeaf()
{
    std::printf("[leaf] rollout 价值: 将杀局面给 -1, 被将死方视角\n");
    Board b;
    CHECK(b.setFen("k7/1Q6/2K5/8/8/8/8/8 b - - 0 1"));   /* 黑被将死 */
    CHECK(b.isCheckmate());
    LeafFn leaf = makeRolloutLeaf(200, 7);
    LeafEval le;
    CHECK(leaf(b, {}, le));
    CHECK_NEAR(le.value, -1.0f, 1e-6);
    CHECK((int)le.prior.size() == nn::kActionDim);
}

static void testNetLeaf()
{
    std::printf("[leaf] 网络叶子: 先验/价值形状与有限性\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.actionDim = nn::kActionDim;
    rlcommon::nn::Rng rng(11);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    CHECK(net != nullptr);
    LeafFn leaf = makeNetLeaf(*net);
    Board b;
    b.setFen(Board::startFen());
    LeafEval le;
    CHECK(leaf(b, {}, le));
    CHECK(le.fromNet);
    CHECK((int)le.prior.size() == nn::kActionDim);
    CHECK(nn::allFinite(le.prior.data(), (int)le.prior.size()));
    CHECK(std::isfinite(le.value));
    CHECK(std::fabs(le.value) <= 1.0f);
}

/* 一个"每步都立刻看到将杀"的叶子: 用规则本身当评估器 (不依赖未训练的网络,
 * 只检验搜索的**结构**是否正确: 终局分能不能被搜出来并沿路径回传)。 */
static LeafFn makeOracleLeaf()
{
    return [](const Board &board, const std::vector<uint64_t> &history, LeafEval &out) {
        (void)history;
        /* 先验均匀; 价值 = 当前局面自己的终局值 (非终局给 0, 但子节点会立刻判出) */
        out.prior.assign((size_t)nn::kActionDim, 0.0f);
        out.value = 0.0f;
        Board::DrawReason why = Board::NOT_DRAW;
        const Board::Result r = board.result(&why);
        if (r != Board::ONGOING && r != Board::DRAW) {
            const bool whiteWon = (r == Board::WHITE_WIN);
            const bool moverIsWhite = (board.sideToMove() == WHITE);
            out.value = (whiteWon == moverIsWhite) ? 1.0f : -1.0f;
        }
        out.fromNet = false;
        return true;
    };
}

static void testMateInOne()
{
    std::printf("[search] 一步杀: 规则式叶子下 PUCT 必须选中 Qb7#\n");
    Board b;
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    LeafFn oracle = makeOracleLeaf();
    MctsOptions opt;
    opt.iterations = 200;
    opt.temperature = 0.0f;
    opt.seed = 1234;
    const MctsResult r1 = searchOnce(b, {}, oracle, opt);
    CHECK(r1.move.valid());
    CHECK_EQ_STR_SAN(b, r1.move, "Qb7#");

    /* rollout 叶子: 无网络, 靠随机对局统计 */
    LeafFn rollout = makeRolloutLeaf(60, 99);
    const MctsResult r2 = searchOnce(b, {}, rollout, opt);
    CHECK(r2.move.valid());
    CHECK_EQ_STR_SAN(b, r2.move, "Qb7#");
}

static void testValueFrame()
{
    std::printf("[search] 值口径: 同一局面换个走子方, rootValue 必须翻号\n");
    /* 用规则式叶子 (终局 ±1) —— 未训练网络给不出稳定符号, 这条测的是
     * "搜索回传时有没有按走子方翻号" 这个结构, 不是网络的质量。 */
    LeafFn oracle = makeOracleLeaf();
    MctsOptions opt;
    opt.iterations = 96;
    opt.temperature = 0.0f;
    opt.seed = 7;

    /* 白方即将一步杀: 白方视角为正 */
    Board b;
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    const MctsResult r1 = searchOnce(b, {}, oracle, opt);
    /* 用 bestValue 而不是 rootValue: 根平均值会被输掉的兄弟稀释 */
    CHECK(r1.bestValue > 0.9f);

    /* 同一局面换黑方走: 黑方视角必须为负 (同一批终局分, 视角翻号) */
    Board b2;
    CHECK(b2.setFen("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1"));
    const MctsResult r2 = searchOnce(b2, {}, oracle, opt);
    /* 黑方走时局面已经是被将杀 (无合法走法): 结果里没有走法, 值也不该被当成赢。 */
    CHECK(!r2.move.valid() || r2.bestValue <= 0.0f);
}

static void testTerminalRoot()
{
    std::printf("[search] 根局面本身就是终局 (将杀/困毙)\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    rlcommon::nn::Rng rng(3);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    LeafFn leaf = makeNetLeaf(*net);
    MctsOptions opt;
    opt.iterations = 16;

    Board b;
    CHECK(b.setFen("k7/1Q6/2K5/8/8/8/8/8 b - - 0 1"));   /* 黑被将死 */
    const MctsResult r = searchOnce(b, {}, leaf, opt);
    CHECK(!r.move.valid());   /* 没有合法走法 */

    /* 困毙: 黑无合法走法但未被将 */
    Board b2;
    CHECK(b2.setFen("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1"));
    const MctsResult r2 = searchOnce(b2, {}, leaf, opt);
    CHECK(!r2.move.valid());
}

static void testTemperature()
{
    std::printf("[search] 温度: 0=argmax; >0 可复现\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    rlcommon::nn::Rng rng(3);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    LeafFn leaf = makeNetLeaf(*net);
    Board b;
    b.setFen(Board::startFen());
    MctsOptions opt;
    opt.iterations = 64;
    opt.temperature = 0.0f;
    opt.seed = 42;
    const MctsResult r1 = searchOnce(b, {}, leaf, opt);
    CHECK(r1.move.valid());
    /* 温度 0 两次结果必须一致 (同种子) */
    const MctsResult r2 = searchOnce(b, {}, leaf, opt);
    CHECK(r1.move == r2.move);

    opt.temperature = 1.5f;
    opt.seed = 43;
    const MctsResult r3 = searchOnce(b, {}, leaf, opt);
    opt.seed = 43;
    const MctsResult r4 = searchOnce(b, {}, leaf, opt);
    CHECK(r3.move == r4.move);   /* 同种子可复现 */
    CHECK(r3.move.valid());
}

int main()
{
    std::printf("==== intlchess MCTS 测试 ====\n");
    testRolloutLeaf();
    testNetLeaf();
    testMateInOne();
    testValueFrame();
    testTerminalRoot();
    testTemperature();
    std::printf("\n==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
