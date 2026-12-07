/*
 * test_intl_search_common.cpp - 共用层搜索 + 国际象棋 adapter 的联对立项 (S8)
 *
 * 玩具环境 (rlcommon/test/test_rlcommon_search.cpp) 证明的是"搜索骨架本身对不对";
 * 这里证明的是**国际象棋 adapter 真的能驱动它**, 而且是"按象棋语义"驱动:
 *
 *   1. 一步杀: 共用层 searchPuct + 规则式叶子 (Oracle) 必须选中 Qb7#;
 *   2. 无网络通道: 同一局面换成 RolloutEvaluator 也必须选中 Qb7#;
 *   3. 值口径: 同一局面换走子方, bestValue 必须翻号 (结构断言, 不是网络质量);
 *   4. 与旧实现 (`nn_mcts::searchOnce`) 对拍: 同一网络/同一先验/同一迭代数,
 *      选中走法是否一致, 根访问分布的 L1 距离是多少 —— 打印实测值, 不藏起来;
 *   5. 终局判定: 三次重复必须是和棋 (adapter 的 result() 负责, 共用层只认它)。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "alg/selfplay.h"        /* rlcommon::TrainConfig 等 (本文件不用, 但保证头能一起编) */
#include "intl_board.h"
#include "intl_chess_env.h"
#include "intl_notation.h"
#include "nn/nn_net.h"
#include "nn_board.h"
#include "nn_mcts.h"             /* 旧实现: 对拍用 */
#include "search/mcts.h"         /* 共用层: 被测对象 */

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

using intl::Board;
using intl::Move;
using intl::WHITE;
using intl::BLACK;

/* =========================================================================
 *  规则式叶子: 终局给 ±1, 未终局给 0 (先验均匀)。
 *  这就是"不靠网络、只靠规则 + 搜索"的对照通道。
 * ========================================================================= */
class OracleEvaluator : public rlcommon::Evaluator
{
public:
    bool evaluate(rlcommon::IGameEnv &current, rlcommon::Evaluation &out) override
    {
        out.prior.assign((size_t)current.actionDim(), 0.0f);
        for (int a : current.legalActions()) {
            out.prior[(size_t)a] = 1.0f;
        }
        const rlcommon::EnvResult r = current.result();
        out.value = (r == rlcommon::EnvResult::ONGOING)
                        ? 0.0f
                        : rlcommon::terminalValueFor(r, current.sideToMove());
        out.fromNetwork = false;
        return true;
    }
    int actionDim() const override { return intl::nn::kActionDim; }
};

/* 旧的 LeafFn 版规则叶子 (与上面同一口径, 用于和 nn_mcts 对拍) */
static intl::mcts::LeafFn makeLegacyOracleLeaf()
{
    return [](const Board &board, const std::vector<uint64_t> &history,
              intl::mcts::LeafEval &out) {
        (void)history;
        const Board::Result r = board.result();
        out.prior.assign((size_t)intl::nn::kActionDim, 0.0f);
        for (int idx : intl::nn::legalActionIndices(board)) {
            out.prior[(size_t)idx] = 1.0f;
        }
        out.value = 0.0f;
        if (r != Board::ONGOING) {
            const bool whiteWon = (r == Board::WHITE_WIN);
            const bool moverIsWhite = (board.sideToMove() == WHITE);
            const bool draw = (r == Board::DRAW);
            out.value = draw ? 0.0f : ((whiteWon == moverIsWhite) ? 1.0f : -1.0f);
        }
        out.fromNet = false;
        return true;
    };
}

/* 把共用层的动作索引换成 (Board 上的) 走法, 便于用 SAN 断言 */
static Move moveOfAction(const Board &b, int action)
{
    return intl::nn::LegalSet::fromBoard(b).moveFor(action);
}

/* ========================================================================= */

static void testMateInOneWithOracle()
{
    std::printf("[common] 一步杀 (Oracle 叶子, 共用层 searchPuct)\n");
    Board b;
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));

    intl::ChessEnv env;
    env.setPosition(b, { b.hash() });
    OracleEvaluator ev;
    rlcommon::SearchOptions so;
    so.iterations = 200;
    so.temperature = 0.0f;
    so.seed = 1234;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);

    CHECK(action >= 0);
    const Move chosen = moveOfAction(b, action);
    const std::string san = intl::moveToSan(b, chosen);
    CHECK_MSG(intl::sanEquals(san, "Qb7#"), "选中 %s, 期望 Qb7#", san.c_str());
    CHECK_MSG(sr.bestValue > 0.9f, "bestValue=%.3f (一步杀应为 +1)", sr.bestValue);

    /* 同一局面 + 旧实现: 必须选同一手 (两条实现路径的语义一致) */
    intl::mcts::MctsOptions opt;
    opt.iterations = 200;
    opt.temperature = 0.0f;
    opt.seed = 1234;
    const intl::mcts::MctsResult legacy =
        intl::mcts::searchOnce(b, {}, makeLegacyOracleLeaf(), opt);
    CHECK(legacy.move.valid());
    const std::string legacySan = intl::moveToSan(b, legacy.move);
    CHECK_MSG(intl::sanEquals(legacySan, "Qb7#"), "旧实现选中 %s", legacySan.c_str());
    CHECK_MSG(chosen == legacy.move, "新旧选中走法不一致: %s vs %s", san.c_str(),
              legacySan.c_str());
}

static void testMateInOneWithRollout()
{
    std::printf("[common] 一步杀 (rollout 叶子, 无网络)\n");
    Board b;
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    intl::ChessEnv env;
    env.setPosition(b, { b.hash() });
    rlcommon::RolloutEvaluator ev(60, 99);
    rlcommon::SearchOptions so;
    so.iterations = 200;
    so.temperature = 0.0f;
    so.seed = 1234;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);
    CHECK(action >= 0);
    const std::string san = intl::moveToSan(b, moveOfAction(b, action));
    CHECK_MSG(intl::sanEquals(san, "Qb7#"), "选中 %s, 期望 Qb7#", san.c_str());
}

static void testValueFrame()
{
    std::printf("[common] 值口径: 换走子方 bestValue 必须翻号\n");
    intl::ChessEnv envW, envB;
    Board bw, bb;
    CHECK(bw.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    CHECK(bb.setFen("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1"));
    envW.setPosition(bw, { bw.hash() });
    envB.setPosition(bb, { bb.hash() });

    OracleEvaluator ev;
    rlcommon::SearchOptions so;
    so.iterations = 96;
    so.temperature = 0.0f;
    so.seed = 7;
    rlcommon::SearchResult sw, sb;
    const int aw = rlcommon::searchPuct(envW, ev, so, sw);
    const int ab = rlcommon::searchPuct(envB, ev, so, sb);
    /* 白方一步杀: 白方视角为正 */
    CHECK(aw >= 0);
    CHECK(sw.bestValue > 0.9f);
    /* 黑方走: 局面已经是被将杀 (无合法走法) -> 没有走法, 值不该被当成赢 */
    CHECK(ab == -1);
    CHECK(sb.bestValue <= 0.0f);
}

static void testAgainstLegacyNet()
{
    std::printf("[common] 与旧实现 (nn_mcts) 对拍: 同一网络 / 同一迭代数\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(20261207);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);

    /* 开局局面 (合法走法 20 个, 先验/价值都由同一份随机网络给) */
    Board b;
    b.reset();

    intl::ChessEnv env;
    env.setPosition(b, { b.hash() });
    rlcommon::NetEvaluator ev(*net);
    rlcommon::SearchOptions so;
    so.iterations = 128;
    so.c_puct = 1.5f;
    so.temperature = 0.0f;
    so.seed = 42;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);

    intl::mcts::MctsOptions opt;
    opt.iterations = 128;
    opt.c_puct = 1.5f;
    opt.temperature = 0.0f;
    opt.seed = 42;
    const intl::mcts::MctsResult legacy =
        intl::mcts::searchOnce(b, { b.hash() }, intl::mcts::makeNetLeaf(*net), opt);

    CHECK(action >= 0);
    CHECK(legacy.move.valid());
    const Move mine = moveOfAction(b, action);
    const std::string mineSan = intl::moveToSan(b, mine);
    const std::string legacySan = intl::moveToSan(b, legacy.move);
    std::printf("    共用层选中 %s / 旧实现选中 %s\n", mineSan.c_str(), legacySan.c_str());

    /* 根访问分布: 两边都用 4096 维 (各自只填合法位) 的归一化分布比较 */
    std::vector<double> pA((size_t)intl::nn::kActionDim, 0.0), pB((size_t)intl::nn::kActionDim, 0.0);
    for (size_t i = 0; i < sr.actions.size(); i++) {
        pA[(size_t)sr.actions[i]] = (double)sr.visits[i] / (double)so.iterations;
    }
    for (size_t i = 0; i < legacy.rootActionIdx.size(); i++) {
        pB[(size_t)legacy.rootActionIdx[i]] = (double)legacy.visits[i] / (double)opt.iterations;
    }
    double l1 = 0.0;
    for (size_t i = 0; i < pA.size(); i++) {
        l1 += std::fabs(pA[i] - pB[i]);
    }
    std::printf("    根访问分布 L1 距离 = %.4f (两次实现各自一棵树, 只要求选点一致)\n", l1);
    CHECK_MSG(mine == legacy.move, "选点不一致: %s vs %s", mineSan.c_str(), legacySan.c_str());
    /* 两条实现路径不同 (树结构 + RNG 流), 分布不可能逐位一致; 这里钉住"同一量级" */
    CHECK_MSG(l1 < 0.5, "根访问分布 L1=%.4f 偏离过大", l1);
}

static void testRepetitionIsDraw()
{
    std::printf("[common] 终局判定: 三次重复必须是和棋\n");
    intl::ChessEnv env;   /* 标准开局 */
    CHECK(env.result() == rlcommon::EnvResult::ONGOING);
    const int g1 = intl::makeSquare(6, 0), f3 = intl::makeSquare(5, 2);
    const int g8 = intl::makeSquare(6, 7), f6 = intl::makeSquare(5, 5);
    /* 只走两只马来回: 1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6 4.Ng1 Ng8
     *   -> 开局局面出现在 ply 0 / 4 / 8, 共三次 */
    const int pairs[8][2] = { { g1, f3 }, { g8, f6 }, { f3, g1 }, { f6, g8 },
                              { g1, f3 }, { g8, f6 }, { f3, g1 }, { f6, g8 } };
    for (int i = 0; i < 8; i++) {
        Move m;
        m.from = pairs[i][0];
        m.to = pairs[i][1];
        Board before = env.board();
        const std::string san = intl::moveToSan(before, m);
        CHECK_MSG(env.applyMove(m), "第 %d 手 (%s) 不合法", i + 1, san.c_str());
    }
    std::printf("    走完 8 手 (1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6 4.Ng1 Ng8): "
                "history=%zu halfmove=%d repetition=%d\n",
                env.history().size(), env.board().halfmoveClock(),
                env.board().repetitionCount(env.history()));
    CHECK(env.repetitionDraw());
    CHECK(env.result() == rlcommon::EnvResult::DRAW);

    /* 和棋局面: 搜索必须返回 -1 (没有合法动作可说), 且不崩 */
    OracleEvaluator ev;
    rlcommon::SearchOptions so;
    so.iterations = 16;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);
    CHECK(action == -1);
}

static void testEncoding()
{
    std::printf("[common] 编码/动作空间与共用层约定一致\n");
    intl::ChessEnv env;
    CHECK(env.stateDim() == intl::nn::kInputDim);
    CHECK(env.actionDim() == intl::nn::kActionDim);
    std::vector<float> buf((size_t)env.stateDim(), -7.0f);
    const int n = env.encodeState(buf.data());
    CHECK(n == env.stateDim());
    bool finite = true;
    for (float v : buf) {
        if (!(v == v) || std::fabs(v) > 1e6f) {
            finite = false;
            break;
        }
    }
    CHECK(finite);
    /* 开局 20 个合法走法, 索引必须落在 [0, 4096) */
    CHECK((int)env.legalActions().size() == 20);
    bool inRange = true;
    for (int a : env.legalActions()) {
        if (a < 0 || a >= env.actionDim()) {
            inRange = false;
        }
    }
    CHECK(inRange);
    /* 落子之后 side 翻号, 动作索引换一批 */
    const auto before = env.legalActions();
    env.step(before[0]);
    CHECK(env.sideToMove() == 1);
    CHECK(env.legalActions().size() != before.size() || env.legalActions() != before);
    env.undo();
    CHECK(env.sideToMove() == 0);
    CHECK(env.legalActions() == before);
}

static void testIncrementalHash()
{
    std::printf("[common] 增量哈希 == 重算哈希 (每一手都查, 200 手随机对局)\n");
    intl::ChessEnv env;
    rlcommon::nn::Rng rng(13579);
    int checked = 0;
    for (int ply = 0; ply < 200; ply++) {
        if (env.result() != rlcommon::EnvResult::ONGOING) {
            break;
        }
        const auto legal = env.legalActions();
        if (legal.empty()) {
            break;
        }
        env.step(legal[(size_t)rng.randInt((int)legal.size())]);
        Board probe;
        const bool ok = probe.setFen(env.board().fen());
        CHECK_MSG(ok, "ply %d 的 FEN 回读失败", ply);
        CHECK_MSG(probe.hash() == env.board().hash(),
                  "ply %d 增量哈希 %016llx != 重算 %016llx (fen=%s)", ply,
                  (unsigned long long)env.board().hash(),
                  (unsigned long long)probe.hash(), env.board().fen().c_str());
        /* 历史尾元素必须就是当前局面 (重复判定依赖它) */
        CHECK(env.history().back() == env.board().hash());
        checked++;
        if (g_fail > 0) {
            break;   /* 第一条失败就停: 后面的读数没有意义 */
        }
    }
    std::printf("    检查了 %d 手\n", checked);
}

int main()
{
    testEncoding();
    testIncrementalHash();
    testMateInOneWithOracle();
    testMateInOneWithRollout();
    testValueFrame();
    testAgainstLegacyNet();
    testRepetitionIsDraw();
    std::printf("==== test_intl_search_common: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
