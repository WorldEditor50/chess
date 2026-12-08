/*
 * test_intl_search_common.cpp - 共用层搜索 + 国际象棋 adapter 的联对立项 (S8)
 *
 * 玩具环境 (rlcommon/test/test_rlcommon_search.cpp) 证明的是"搜索骨架本身对不对";
 * 这里证明的是**国际象棋 adapter 真的能驱动它**, 而且是"按象棋语义"驱动:
 *
 *   1. 一步杀: 共用层 searchPuct + 规则式叶子 (Oracle) 必须选中 Qb7#;
 *   2. 无网络通道: 同一局面换成 RolloutEvaluator 也必须选中 Qb7#;
 *   3. 值口径: 同一局面换走子方, bestValue 必须翻号 (结构断言, 不是网络质量);
 *   4. 随机网络下的结构判据 (合法 / π 归一 / 一次模拟只展开一个节点) + 三个
 *      规则式叶子场景 (Qb7# / Ra8# / 无强制杀);
 *   5. 终局根: 将杀与困毙都必须返回 -1 (原 test_intl_mcts 的场景之一);
 *   6. 温度: 0 = argmax 且同种子 visits 逐位一致, >0 同种子也可复现;
 *   7. 终局判定: 三次重复必须是和棋 (adapter 的 result() 负责, 共用层只认它);
 *   8. RlPlayer(MctsAZ) 与直接调用 searchPuct 同一选点 —— 三条对弈入口共用一棵树;
 *   9. 增量 Zobrist 与 FEN 重算逐手一致 (200 手随机对局), 搜索开销分解。
 *
 * 注: 早先这里和旧实现 (`nn_mcts::searchOnce`) 对拍过, 但**随机网络上"选点一致"
 * 是巧合** (随机网络的价值几乎无信息); 真正可比的场合是规则式叶子, 那三个局面
 * 两边完全一致。旧实现已于 S8 收尾删除, 现在仓库里只有一套 PUCT。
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
#include "intl_player_agents.h"   /* mcts: spec 工厂 (无网络 MCTS) */
#include "intl_rl_player.h"
#include "nn/nn_net.h"
#include "nn_board.h"
#include "search/mcts.h"         /* 共用层: 被测对象 */

#include <algorithm>
#include <set>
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

/* =========================================================================
 *  随机网络下的**结构**判据 + 三个规则式叶子的场景
 * =========================================================================
 *  这里不再和旧实现 (nn_mcts) 对拍 —— 那个实现已经删掉了 (S8 收尾): 同一仓库里
 *  留两套 PUCT 才是真正的风险。历史证据在 commit 与文档 §4.1 里: 规则式叶子上
 *  两边选点完全一致 (Qb7# / Ra8# / Rxb8#), 而随机网络上"选点一致"是巧合 ——
 *  随机网络给的价值几乎无信息, 选哪一手基本由先验/树序决定。
 * ========================================================================= */
static void testSearchStructureOnChess()
{
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(20261207);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);

    std::printf("[common] 随机网络下的结构判据 (合法性 / π 归一 / 一次模拟一个节点)\n");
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

    CHECK(action >= 0);
    const Move mine = moveOfAction(b, action);
    std::printf("    选中 %s (rootValue=%+.3f bestValue=%+.3f)\n",
                intl::moveToSan(b, mine).c_str(), sr.rootValue, sr.bestValue);
    CHECK(std::find(env.legalActions().begin(), env.legalActions().end(), action) !=
          env.legalActions().end());
    double sum = 0.0;
    for (int a : env.legalActions()) {
        sum += sr.rootPolicy[(size_t)a];
    }
    CHECK(std::fabs(sum - 1.0) < 1e-4);
    /* 一次模拟只展开一个节点 (修过"下到底"的退化, 这里钉住不回退) */
    CHECK_MSG(sr.leafEvals <= so.iterations, "leafEvals=%d > iterations=%d", sr.leafEvals,
              so.iterations);

    /* 三个规则式叶子场景: 一步杀必须选出来; 无解局面只要求"有合法走法且值合理" */
    struct Case
    {
        const char *fen;
        const char *expectSan;   /* nullptr = 只要合法 */
    };
    const Case cases[3] = {
        { "k7/2Q5/2K5/8/8/8/8/8 w - - 0 1", "Qb7#" },
        { "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Ra8#" },
        { "1r4k1/5ppp/8/8/8/8/8/1R4K1 w - - 0 1", nullptr }
    };
    for (int i = 0; i < 3; i++) {
        Board pos;
        CHECK_MSG(pos.setFen(cases[i].fen), "FEN 解析失败: %s", cases[i].fen);
        intl::ChessEnv penv;
        penv.setPosition(pos, { pos.hash() });
        OracleEvaluator oracle;
        rlcommon::SearchOptions pso;
        pso.iterations = 200;
        pso.temperature = 0.0f;
        pso.seed = 1234;
        rlcommon::SearchResult psr;
        const int paction = rlcommon::searchPuct(penv, oracle, pso, psr);
        CHECK_MSG(paction >= 0, "fen#%d 搜索没给出走法", i);
        if (paction < 0) {
            continue;
        }
        const Move pm = intl::nn::LegalSet::fromBoard(pos).moveFor(paction);
        const std::string san = intl::moveToSan(pos, pm);
        std::printf("    fen#%d: %s (bestValue=%+.3f)\n", i, san.c_str(), psr.bestValue);
        if (cases[i].expectSan != nullptr) {
            CHECK_MSG(intl::sanEquals(san, cases[i].expectSan), "fen#%d 选了 %s, 期望 %s", i,
                      san.c_str(), cases[i].expectSan);
        }
    }
}

/* 根局面本身就是终局: 将杀 / 困毙都必须返回 -1 且不崩 */
static void testTerminalRoots()
{
    std::printf("[common] 终局根局面 (将杀 / 困毙)\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(3);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    rlcommon::NetEvaluator ev(*net);
    rlcommon::SearchOptions so;
    so.iterations = 16;
    const char *fens[2] = {
        "k7/1Q6/2K5/8/8/8/8/8 b - - 0 1",   /* 黑被将杀 */
        "k7/2Q5/2K5/8/8/8/8/8 b - - 0 1"    /* 困毙: 黑无合法走法但未被将 */
    };
    for (int i = 0; i < 2; i++) {
        Board pos;
        CHECK_MSG(pos.setFen(fens[i]), "FEN 解析失败: %s", fens[i]);
        CHECK_MSG(pos.result() != Board::ONGOING, "fen#%d 应当已是终局", i);
        intl::ChessEnv env;
        env.setPosition(pos, { pos.hash() });
        CHECK(env.legalActions().empty());
        rlcommon::SearchResult sr;
        const int action = rlcommon::searchPuct(env, ev, so, sr);
        CHECK_MSG(action == -1, "fen#%d 终局局面返回了走法 %d", i, action);
        CHECK(sr.bestValue <= 0.0f);
    }
}

/* 温度: 0 = argmax 且同种子逐位可复现; >0 也要可复现 (种子固定) */
static void testTemperature()
{
    std::printf("[common] 温度: 0 = argmax; >0 同种子可复现\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 32;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(3);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    Board b;
    b.setFen(Board::startFen());
    intl::ChessEnv env;
    env.setPosition(b, { b.hash() });
    rlcommon::NetEvaluator ev(*net);
    rlcommon::SearchOptions so;
    so.iterations = 64;
    so.temperature = 0.0f;
    so.seed = 42;
    rlcommon::SearchResult a, a2;
    const int actA = rlcommon::searchPuct(env, ev, so, a);
    const int actA2 = rlcommon::searchPuct(env, ev, so, a2);
    CHECK(actA >= 0);
    CHECK(actA == actA2);
    CHECK(a.visits == a2.visits);

    so.temperature = 1.5f;
    so.seed = 43;
    rlcommon::SearchResult c, d;
    const int actC = rlcommon::searchPuct(env, ev, so, c);
    const int actD = rlcommon::searchPuct(env, ev, so, d);
    CHECK(actC >= 0 && actD >= 0);
    CHECK(actC == actD);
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
 *  搜索开销 (回归护栏)
 * =========================================================================
 *  一次模拟里的固定成本 = 1 次环境 clone + 1 次编码 + 1 次网络前向 + 沿路径 step。
 *  这里把耗时打出来 (规则 3: 只报同一轮内的数与比值), 并断言"一次模拟只展开一个
 *  节点"这个结构, 因为**"一次模拟下到底"正是上一轮花 90 倍时间的原因**。
 */
static void testSearchCost()
{
    std::printf("[common] 搜索开销 (同一次运行, 同网络, sims=64 x 3 次)\n");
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

    double commonSec = 0.0;
    for (int rep = 0; rep < 3; rep++) {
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
        CHECK_MSG(sr.leafEvals <= so.iterations, "leafEvals=%d > iterations=%d", sr.leafEvals,
                  so.iterations);
        if (rep == 0) {
            std::printf("    一次搜索: leafEvals=%d nodes=%d (%s)\n", sr.leafEvals,
                        sr.expandedNodes, sr.note.c_str());
        }
    }
    const double totalSims = 64.0 * 3.0;
    std::printf("    合计: %.2f ms/模拟 (旧实现同口径 0.16 ms/模拟)\n",
                commonSec * 1000.0 / totalSims);

    /* 分解: 一次模拟里到底哪一步贵 (200 次平均) */
    {
        intl::ChessEnv env;
        env.setPosition(b, history);
        std::vector<float> feat((size_t)env.stateDim(), 0.0f);
        const int N = 200;
        std::clock_t t0 = std::clock();
        for (int i = 0; i < N; i++) {
            std::unique_ptr<rlcommon::IGameEnv> c(env.clone());
        }
        const double tClone = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
        t0 = std::clock();
        for (int i = 0; i < N; i++) {
            env.encodeState(feat.data());
        }
        const double tEncode = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
        t0 = std::clock();
        for (int i = 0; i < N; i++) {
            (void)net->forward(feat.data(), nullptr);
        }
        const double tForward = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
        std::printf("    分解 (每 1000 次): clone %.1f ms / encode %.1f ms / forward %.1f ms\n",
                    tClone * 5000.0, tEncode * 5000.0, tForward * 5000.0);
    }
    CHECK(commonSec > 0.0);
}

/* =========================================================================
 *  无网络 MCTS agent (`mcts:<sims>` spec)
 * =========================================================================
 *  这一层是"搜索本身值多少"的对照通道: 与 RlPlayer(MctsAZ) 用同一棵树、同一个
 *  动作空间, 唯一差别是叶子走 RolloutEvaluator。这里钉三件事:
 *    1. spec 解析: 合法写法能造出 agent, 非法写法必须**明确报错**(不能静默造出
 *       一个 sims=64 的 agent —— 那会让"A/B 配置打错了"变成"结果没差别");
 *    2. 一步杀: 完全不靠网络也必须选中 Qb7# (叶子是终局, 值恒 +1, 只靠树);
 *    3. 整局合法性: 与 random 对完两局, 非法走法计数必须为 0。
 * ========================================================================= */
static void testRolloutMctsAgent()
{
    std::printf("[common] 无网络 MCTS agent (mcts: spec)\n");

    /* 1) spec 解析 */
    std::string err;
    std::unique_ptr<intl::PlayerBase> a64 = intl::makeAgentFromSpec("mcts:64", &err);
    CHECK_MSG(a64 != nullptr, "mcts:64 构造失败: %s", err.c_str());
    if (a64) {
        CHECK_MSG(a64->name().find("64") != std::string::npos, "name=%s", a64->name().c_str());
    }
    err.clear();
    std::unique_ptr<intl::PlayerBase> aOpt =
        intl::makeAgentFromSpec("mcts:32:rollout=40:c_puct=1.2:temp=0.5", &err);
    CHECK_MSG(aOpt != nullptr, "带选项的 mcts spec 构造失败: %s", err.c_str());
    /* 非法写法必须拒绝 (而不是退回默认值) */
    err.clear();
    CHECK(intl::makeAgentFromSpec("mcts:abc", &err) == nullptr);
    CHECK_MSG(err.find("选项") != std::string::npos, "错误信息里没说清选项: %s", err.c_str());
    err.clear();
    CHECK(intl::makeAgentFromSpec("mcts:", &err) == nullptr);
    err.clear();
    CHECK(intl::makeAgentFromSpec("mcts:64:", &err) == nullptr);
    err.clear();
    CHECK(intl::makeAgentFromSpec("mctsXYZ", &err) == nullptr);
    CHECK_MSG(err.find("mcts:") != std::string::npos, "总错误信息没列出 mcts: 写法: %s",
              err.c_str());

    /* 2) 一步杀: 只靠树 + 终局值 */
    Board mate;
    CHECK(mate.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    std::vector<Move> mateLegal;
    mate.generateLegal(mateLegal);
    std::ostringstream sink;
    intl::MctsPlayer mplayer(200, 1.5f, 60, 0.0f, 4242, sink);
    const Move mateMove = mplayer.chooseMove(mate, mateLegal, { mate.hash() });
    const std::string san = intl::moveToSan(mate, mateMove);
    CHECK_MSG(intl::sanEquals(san, "Qb7#"), "无网络 MCTS 在一步杀局面选了 %s (期望 Qb7#)",
              san.c_str());
    /* leafEvals 只数**非终局**叶子: 终局叶子 (含 Qb7# 之后的将杀) 由 result() 直接裁决,
     * 不走 Evaluator。所以这里断言的是"不超过模拟数且确实在评估", 不是"等于 200"
     * (第一版断言写成 ==200, 实测 21 —— 这个局面里 179 次模拟撞在终局叶子上)。 */
    CHECK_MSG(mplayer.lastLeafEvals() > 0 && mplayer.lastLeafEvals() <= 200,
              "leafEvals=%d (应在 (0, 200]; 终局叶子不调 Evaluator)",
              mplayer.lastLeafEvals());

    /* 3) 整局合法性 (两局, 与 random 交替执白) + 单手耗时读数 */
    std::unique_ptr<intl::PlayerBase> mcts = intl::makeAgentFromSpec("mcts:16:rollout=40", &err);
    CHECK_MSG(mcts != nullptr, "mcts:16:rollout=40 构造失败: %s", err.c_str());
    std::unique_ptr<intl::PlayerBase> rnd = intl::makeAgentFromSpec("random", &err);
    CHECK(rnd != nullptr);
    if (mcts && rnd) {
        const std::clock_t t0 = std::clock();
        const intl::MatchResult mr = intl::playMatch(*mcts, *rnd, 2, 120, false);
        const double sec = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
        std::printf("    2 局 (mcts:16:rollout=40 vs random): 非法 %d, 截断 %d, 用时 %.2f s\n",
                    mr.illegal, mr.truncated, sec);
        CHECK_MSG(mr.illegal == 0, "无网络 MCTS 走出了 %d 次非法着法", mr.illegal);
        CHECK_MSG(mr.games == 2, "只完成了 %d 局", mr.games);
    }
}

/* =========================================================================
 *  rl: spec 的两个温度 (先验温度 priortemp= / 选点温度 temp=)
 * =========================================================================
 *  只测解析这一层: 造 RlPlayer 需要真实权重, 而解析是"配置打错"最容易静默变默认值的
 *  地方 (本仓库已经吃过"打错一个字符 → 变成默认配置 → 结论是没差别"的亏)。
 * ========================================================================= */
static void testRlSpecTemperatures()
{
    std::printf("[common] rl: spec 的 priortemp= / temp= 解析\n");
    std::string err;
    intl::RlSpec rs;
    CHECK(intl::parseRlSpec("rl:m.dat:mlp:sims=8", rs, &err));
    CHECK(rs.priorTemperature == 1.0f);
    CHECK(rs.actionTemperature == 0.0f);

    err.clear();
    CHECK(intl::parseRlSpec("rl:m.dat:mlp:sims=8:priortemp=0.5:temp=1.5", rs, &err));
    CHECK_MSG(std::fabs(rs.priorTemperature - 0.5f) < 1e-6f, "priortemp=%.3f",
              (double)rs.priorTemperature);
    CHECK_MSG(std::fabs(rs.actionTemperature - 1.5f) < 1e-6f, "temp=%.3f",
              (double)rs.actionTemperature);

    /* 非法值必须拒绝 (priortemp<=0 / temp<0) */
    err.clear();
    CHECK(!intl::parseRlSpec("rl:m.dat:mlp:priortemp=0", rs, &err));
    CHECK_MSG(err.find("priortemp") != std::string::npos, "错误信息没提 priortemp: %s",
              err.c_str());
    err.clear();
    CHECK(!intl::parseRlSpec("rl:m.dat:mlp:temp=-1", rs, &err));
    CHECK_MSG(err.find("temp") != std::string::npos, "错误信息没提 temp: %s", err.c_str());

    /* 选点温度真的会改选点: 同一局面 temp=0 必然每次都一样, temp>0 在换种子后应出现不同 */
    Board b;
    b.reset();
    std::vector<Move> legal;
    b.generateLegal(legal);
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.hidden = 16;
    cfg.stateDim = intl::nn::kStateDim;
    cfg.auxDim = intl::nn::kAuxDim;
    cfg.actionDim = intl::nn::kActionDim;
    rlcommon::nn::Rng rng(4242);
    std::shared_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    std::ostringstream sink;
    /* 用 UCI 字符串做集合: Move 没有 operator<, 而这里只关心"有没有出现第二种走法"。
     * 注意必须**复用同一个 agent**: 每个 RlPlayer 内部的 Rng 是同一个默认种子,
     * 新建实例会得到同样的 so.seed —— 那样连 temp>0 也"看起来没有随机性"
     * (第一版就是这么错的: 12 个新实例只选出 1 种走法)。 */
    std::set<std::string> greedy, sampled;
    intl::RlPlayer g(net, intl::RlInferMode::MctsAZ, 24, 1.5f, "g", sink, 1.0f, 0.0f);
    intl::RlPlayer s(net, intl::RlInferMode::MctsAZ, 24, 1.5f, "s", sink, 1.0f, 2.0f);
    for (int rep = 0; rep < 12; rep++) {
        greedy.insert(g.chooseMove(b, legal, { b.hash() }).toUci());
        sampled.insert(s.chooseMove(b, legal, { b.hash() }).toUci());
    }
    std::printf("    temp=0 选过的走法 %d 种, temp=2 选过的走法 %d 种 (各 12 次)\n",
                (int)greedy.size(), (int)sampled.size());
    CHECK_MSG(greedy.size() == 1, "temp=0 不是确定性的: %d 种走法", (int)greedy.size());
    CHECK_MSG(sampled.size() > 1, "temp=2 没有产生采样多样性: %d 种走法",
              (int)sampled.size());
}

int main()
{
    testEncoding();
    testIncrementalHash();
    testMateInOneWithOracle();
    testMateInOneWithRollout();
    testValueFrame();
    testSearchStructureOnChess();
    testTerminalRoots();
    testTemperature();
    testRepetitionIsDraw();
    testRlPlayerUsesSharedSearch();
    testRolloutMctsAgent();
    testRlSpecTemperatures();
    testSearchCost();
    std::printf("==== test_intl_search_common: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
