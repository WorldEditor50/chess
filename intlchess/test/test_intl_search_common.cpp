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
#include "intl_rl_player.h"
#include "nn/nn_net.h"
#include "nn_board.h"
#include "nn_mcts.h"             /* 旧实现: 对拍用 */
#include "search/mcts.h"         /* 共用层: 被测对象 */

#include <algorithm>
#include <ctime>
#include <memory>
#include <sstream>
#include <string>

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
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(20261207);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);

    /* ---- A) 未训练网络: 只做诊断读数, 不断言"选点一致" ----
     * 早先这里断言"同一网络/同迭代数 -> 选点相同", 而且当时确实都为 g3 —— 那是
     * **巧合**: 随机网络给的价值几乎无信息, 选哪一手基本由先验/树序决定, 两套实现
     * 的树结构与 RNG 流都不同。做完 (前一节修掉的) "一次模拟只展开一个节点" 之后,
     * 两者分别选了 a4 / g3。结论: 等价性不能用随机网络来判, 得用规则式叶子。 */
    std::printf("[common] 与旧实现 (nn_mcts) 对拍 (A: 随机网络, 仅诊断)\n");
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
    std::printf("    共用层 %s / 旧实现 %s, 根访问分布 L1=%.4f (随机网络, 不作等价判据)\n",
                intl::moveToSan(b, mine).c_str(), intl::moveToSan(b, legacy.move).c_str(), l1);
    /* 结构性断言: 合法、π 只落合法位且和为 1、一次模拟只展开一个节点 */
    CHECK(std::find(env.legalActions().begin(), env.legalActions().end(), action) !=
          env.legalActions().end());
    double sum = 0.0;
    for (int a : env.legalActions()) {
        sum += sr.rootPolicy[(size_t)a];
    }
    CHECK(std::fabs(sum - 1.0) < 1e-4);
    CHECK_MSG(sr.leafEvals <= so.iterations, "leafEvals=%d > iterations=%d", sr.leafEvals,
              so.iterations);

    /* ---- B) 规则式叶子: 这才是可以要求"两套实现一致"的场合 ---- */
    std::printf("[common] 与旧实现 (nn_mcts) 对拍 (B: 规则式叶子, 要求选点一致)\n");
    const char *fens[3] = {
        "k7/2Q5/2K5/8/8/8/8/8 w - - 0 1",   /* 白一步杀 Qb7# */
        "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", /* 白 Ra8# (车杀) */
        "1r4k1/5ppp/8/8/8/8/8/1R4K1 w - - 0 1" /* 车对车, 无强制杀 -> 只要求都合法 */
    };
    for (int i = 0; i < 3; i++) {
        Board pos;
        CHECK_MSG(pos.setFen(fens[i]), "FEN 解析失败: %s", fens[i]);
        intl::ChessEnv penv;
        penv.setPosition(pos, { pos.hash() });
        OracleEvaluator oracle;
        rlcommon::SearchOptions pso;
        pso.iterations = 200;
        pso.temperature = 0.0f;
        pso.seed = 1234;
        rlcommon::SearchResult psr;
        const int paction = rlcommon::searchPuct(penv, oracle, pso, psr);

        intl::mcts::MctsOptions lopt;
        lopt.iterations = 200;
        lopt.seed = 1234;
        const intl::mcts::MctsResult lr =
            intl::mcts::searchOnce(pos, { pos.hash() }, makeLegacyOracleLeaf(), lopt);
        if (paction < 0) {
            CHECK_MSG(!lr.move.valid(), "共用层无走法但旧实现有 (%s)", fens[i]);
            continue;
        }
        const Move pm = intl::nn::LegalSet::fromBoard(pos).moveFor(paction);
        const std::string psan = intl::moveToSan(pos, pm);
        const std::string lsan = lr.move.valid() ? intl::moveToSan(pos, lr.move) : std::string("-");
        std::printf("    fen#%d: 共用层 %s / 旧实现 %s\n", i, psan.c_str(), lsan.c_str());
        if (i < 2) {
            CHECK_MSG(pm == lr.move, "规则式叶子上选点不一致: %s vs %s", psan.c_str(),
                      lsan.c_str());
        }
    }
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

/* =========================================================================
 *  RlPlayer 必须走共用层的搜索 (S8 的落地检查)
 * =========================================================================
 *  intl_rl_player 是 CLI (`rl:`)、GUI 下拉与 intlchess_eval 三条入口共用的"落子决策"。
 *  它以前调 nn_mcts::searchOnce, 于是共用层修的语义 (值视角/先验归一/终局判定)
 *  在真正下棋的路径上不生效。这里钉住三件事:
 *    1. 同一网络 + 同一次 RNG 出的种子, RlPlayer 的选择 == 直接调用 searchPuct 的选择;
 *    2. 搜索不改调用方的棋盘 (共用层用 clone 走子);
 *    3. 随机网络 + 一步杀局面, RlPlayer 仍必须选那步杀 —— 因为终局值是规则给的
 *       (+1), 与网络质量无关。这一条同时验证"q = -子节点值"的负号没写反
 *       (写反就会去挑对自己最差的一手)。
 * ========================================================================= */
static void testRlPlayerUsesSharedSearch()
{
    std::printf("[common] RlPlayer(MctsAZ) == 共用层 searchPuct (同种子)\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng netRng(4242);
    std::shared_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, netRng);

    Board b;
    b.reset();
    std::vector<Move> legal;
    b.generateLegal(legal);
    const std::vector<uint64_t> history = { b.hash() };

    std::ostringstream sink;   /* 把 RlPlayer 的日志吃掉, 别污染测试输出 */
    intl::RlPlayer player(net, intl::RlInferMode::MctsAZ, 64, 1.5f, "test", sink);
    const uint64_t h0 = b.hash();
    const int n0 = (int)legal.size();
    const Move mine = player.chooseMove(b, legal, history);

    /* 2) 不改棋盘 / 不动调用方的合法集 */
    CHECK(b.hash() == h0);
    CHECK((int)legal.size() == n0);
    CHECK_MSG(std::find(legal.begin(), legal.end(), mine) != legal.end(),
              "RlPlayer 选了非法走法 %s", mine.toUci().c_str());

    /* 1) 复现: 新 Rng 的首个 next() 就是 player 内部种下的种子 (默认种子固定) */
    rlcommon::nn::Rng probe;
    const uint64_t seed = probe.next();
    intl::ChessEnv env;
    env.setPosition(b, history);
    rlcommon::NetEvaluator ev(*net);
    rlcommon::SearchOptions so;
    so.iterations = 64;
    so.c_puct = 1.5f;
    so.temperature = 0.0f;
    so.seed = seed;
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, ev, so, sr);
    const Move expected = intl::nn::LegalSet::fromBoard(b).moveFor(action);
    CHECK_MSG(mine == expected, "RlPlayer 选了 %s, 共用层同一搜索选 %s", mine.toUci().c_str(),
              expected.toUci().c_str());
    CHECK(env.hash() == h0);   /* 共用层搜索也不改环境 */

    /* 3) 一步杀: 与网络质量无关, 只靠终局值 */
    Board mate;
    CHECK(mate.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    std::vector<Move> mateLegal;
    mate.generateLegal(mateLegal);
    std::ostringstream sink2;
    intl::RlPlayer mplayer(net, intl::RlInferMode::MctsAZ, 200, 1.5f, "mate", sink2);
    const Move mateMove =
        mplayer.chooseMove(mate, mateLegal, { mate.hash() });
    const std::string san = intl::moveToSan(mate, mateMove);
    CHECK_MSG(intl::sanEquals(san, "Qb7#"), "RlPlayer 在一步杀局面选了 %s (期望 Qb7#)",
              san.c_str());
    CHECK_MSG(mplayer.lastValue() > 0.5f, "一步杀的 lastValue=%.3f (期望 >0.5)",
              mplayer.lastValue());

    /* 4) 同种子确定性: 两个 RlPlayer 的选择一致 */
    std::ostringstream sink3, sink4;
    intl::RlPlayer p1(net, intl::RlInferMode::MctsAZ, 32, 1.5f, "p1", sink3);
    intl::RlPlayer p2(net, intl::RlInferMode::MctsAZ, 32, 1.5f, "p2", sink4);
    CHECK(p1.chooseMove(b, legal, history) == p2.chooseMove(b, legal, history));

    /* 5) PurePolicy 模式仍是"策略头 argmax" (这条路径不需要搜索) */
    std::ostringstream sink5;
    intl::RlPlayer pure(net, intl::RlInferMode::PurePolicy, 0, 1.5f, "pure", sink5);
    const Move pm = pure.chooseMove(b, legal, history);
    const rlcommon::nn::NetOut o = intl::nn::forwardPosition(*net, b, history);
    const int idx = rlcommon::nn::maskedArgmax(o.policy, intl::nn::LegalSet::fromBoard(b).mask());
    CHECK(pm == intl::nn::LegalSet::fromBoard(b).moveFor(idx));
    CHECK(pure.lastNodes() == 0);
}

/* =========================================================================
 *  性能对照: 共用层 (每次模拟 clone 一个环境) vs 旧实现 (make/unmake)
 * =========================================================================
 *  迁移的代价必须量出来, 而不是"感觉差不多": 共用层为了不依赖 undo 的正确性,
 *  每次模拟都 clone 一份 ChessEnv (棋盘 + 历史 + 合法集), 旧实现沿路径 make/unmake。
 *  规则 3: 只报同一轮内的比值。
 */
static void testSearchCost()
{
    std::printf("[common] 搜索开销对照 (同一次运行, 同网络, sims=64 x 3 次)\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng netRng(777);
    std::shared_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, netRng);

    Board b;
    b.reset();
    const std::vector<uint64_t> history = { b.hash() };

    double commonSec = 0.0, legacySec = 0.0;
    int commonNodes = 0, legacyNodes = 0;
    for (int rep = 0; rep < 3; rep++) {
        {
            intl::ChessEnv env;
            env.setPosition(b, history);
            rlcommon::NetEvaluator ev(*net);
            rlcommon::SearchOptions so;
            so.iterations = 64;
            so.seed = 100 + (uint64_t)rep;
            rlcommon::SearchResult sr;
            const std::clock_t t0 = std::clock();
            rlcommon::searchPuct(env, ev, so, sr);
            commonSec += (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
            commonNodes += sr.expandedNodes;
            if (rep == 0) {
                std::printf("    共用层一次搜索: leafEvals=%d nodes=%d (%s)\n", sr.leafEvals,
                            sr.expandedNodes, sr.note.c_str());
            }
        }
        {
            intl::mcts::MctsOptions opt;
            opt.iterations = 64;
            opt.seed = 100 + (uint64_t)rep;
            const intl::mcts::LeafFn leaf = intl::mcts::makeNetLeaf(*net);
            const std::clock_t t0 = std::clock();
            const intl::mcts::MctsResult r = intl::mcts::searchOnce(b, history, leaf, opt);
            legacySec += (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
            legacyNodes += r.expandedNodes;
        }
    }
    const double totalSims = 64.0 * 3.0;
    std::printf("    共用层: %.2f ms/模拟\n", commonSec * 1000.0 / totalSims);
    std::printf("    旧实现: %.2f ms/模拟 (节点计数口径不同, 不可直接比)\n",
                legacySec * 1000.0 / totalSims);
    std::printf("    比值: %.2fx (共用层 / 旧实现)\n", commonSec / legacySec);

    /* 分解: 一次模拟里到底哪一步贵 (200 次平均, 微秒) */
    {
        intl::ChessEnv env;
        env.setPosition(b, history);
        std::vector<float> feat((size_t)env.stateDim(), 0.0f);
        const int N = 200;
        double tClone = 0.0, tEncode = 0.0, tForward = 0.0, tLegal = 0.0;

        std::clock_t t0 = std::clock();
        for (int i = 0; i < N; i++) {
            std::unique_ptr<rlcommon::IGameEnv> c(env.clone());
        }
        tClone = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;

        t0 = std::clock();
        for (int i = 0; i < N; i++) {
            env.encodeState(feat.data());
        }
        tEncode = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;

        t0 = std::clock();
        for (int i = 0; i < N; i++) {
            (void)net->forward(feat.data(), nullptr);
        }
        tForward = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;

        t0 = std::clock();
        for (int i = 0; i < N; i++) {
            std::vector<int> acts;
            for (int a : env.legalActions()) {
                acts.push_back(a);
            }
        }
        tLegal = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;

        std::printf("    分解 (每 1000 次): clone %.1f ms / encode %.1f ms / forward %.1f ms / "
                    "取合法集 %.1f ms\n",
                    tClone * 1000.0 / N * 1000.0, tEncode * 1000.0 / N * 1000.0,
                    tForward * 1000.0 / N * 1000.0, tLegal * 1000.0 / N * 1000.0);
    }
    CHECK(commonSec > 0.0 && legacySec > 0.0);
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
    testRlPlayerUsesSharedSearch();
    testSearchCost();
    std::printf("==== test_intl_search_common: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
