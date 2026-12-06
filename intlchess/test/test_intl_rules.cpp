/*
 * test_intl_rules.cpp - 国际象棋规则内核 + 记谱 + 对局 + 搜索 的回归测试
 *
 * 为什么 perft 是这里的主闸门:
 *   走法生成是整盘棋里**唯一一处**"错一个 bit 就全盘皆错"的地方 —— 少生成一个
 *   合法走法不会让程序崩, 只会让 AI 少一种选择; 多生成一个非法走法则会让
 *   "合法走法"这个词失去意义。perft 用公开的基准数字 (CPW) 逐层对账,
 *   每一层的数字都是别人算过很多遍的, 不是我们自己数出来的。
 *
 * 用法: test_intl_rules [--quick] [--verbose]
 *   --quick  跳过 depth 4 的 perft (CI 里几分钟的机器用)
 */
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_game.h"
#include "intl_notation.h"
#include "intl_search.h"

using namespace intl;

static int g_pass = 0;
static int g_fail = 0;
static bool g_verbose = false;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::cout << "  [FAIL] " << __FILE__ << ":" << __LINE__ << "  "  \
                      << #cond << "\n";                                      \
        }                                                                    \
    } while (0)

#define CHECK_EQ_STR(a, b)                                                   \
    do {                                                                     \
        const std::string sa = (a), sb = (b);                                \
        if (sa == sb) {                                                      \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::cout << "  [FAIL] " << __FILE__ << ":" << __LINE__ << "  "  \
                      << "\"" << sa << "\" != \"" << sb << "\"\n";           \
        }                                                                    \
    } while (0)

#define CHECK_EQ_INT(a, b)                                                   \
    do {                                                                     \
        const long long va = (long long)(a), vb = (long long)(b);            \
        if (va == vb) {                                                      \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::cout << "  [FAIL] " << __FILE__ << ":" << __LINE__ << "  "  \
                      << va << " != " << vb << "\n";                          \
        }                                                                    \
    } while (0)

/* =========================================================================
 *  perft: 公开基准 (Chess Programming Wiki - Perft Results)
 * ========================================================================= */

struct PerftCase {
    const char *name;
    const char *fen;
    int depth;
    uint64_t expected;
};

static void runPerft(bool quick)
{
    std::cout << "[perft] 公开基准对账\n";
    const PerftCase cases[] = {
        { "start d1", Board::startFen().c_str(), 1, 20 },
        { "start d2", Board::startFen().c_str(), 2, 400 },
        { "start d3", Board::startFen().c_str(), 3, 8902 },
        { "start d4", Board::startFen().c_str(), 4, 197281 },
        /* Kiwipete: 易位/过路兵/双象/被将后的走法混合体 */
        { "kiwipete d1",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          1, 48 },
        { "kiwipete d2",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          2, 2039 },
        { "kiwipete d3",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          3, 97862 },
        /* position 3: 只有 14 个走法, 但全是边界 (王在开放格 / 黑的易位权) */
        { "pos3 d1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 1, 14 },
        { "pos3 d2", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 2, 191 },
        { "pos3 d3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2812 },
        { "pos3 d4", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238 },
        /* position 4: 升变 / 吃过路兵 / 单方易位权 (48 个升变) */
        { "pos4 d1", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
          1, 6 },
        { "pos4 d2", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
          2, 264 },
        { "pos4 d3", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
          3, 9467 },
        /* position 5: 底线升变与"刚被吃的子" (CPW 注明它在 depth 3 抓到过老引擎的 bug) */
        { "pos5 d1",
          "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 1, 44 },
        { "pos5 d2",
          "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2, 1486 },
        { "pos5 d3",
          "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379 },
        /* position 6: 封闭的中局, 46 步里含大量"被牵制的子不能动" */
        { "pos6 d1",
          "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
          1, 46 },
        { "pos6 d2",
          "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
          2, 2079 },
        { "pos6 d3",
          "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
          3, 89890 },
    };

    for (const PerftCase &c : cases) {
        if (quick && c.depth >= 4) {
            continue;
        }
        Board b;
        if (!b.setFen(c.fen)) {
            g_fail++;
            std::cout << "  [FAIL] FEN 装载失败: " << c.fen << "\n";
            continue;
        }
        const uint64_t got = b.perft(c.depth);
        if (got == c.expected) {
            g_pass++;
            if (g_verbose) {
                std::cout << "  ok   " << c.name << " = " << got << "\n";
            }
        } else {
            g_fail++;
            std::cout << "  [FAIL] " << c.name << " perft(" << c.depth
                      << ") = " << got << ", 期望 " << c.expected << "\n";
        }
    }
    std::cout << "  共 " << (sizeof(cases) / sizeof(cases[0]))
              << " 条 perft (--quick 时跳过 depth>=4)\n";
}

/* =========================================================================
 *  FEN 往返 / 走法撤销
 * ========================================================================= */

static void testFenRoundTrip()
{
    std::cout << "[FEN] 往返一致性\n";
    const char *fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/6B1/2B1P3/8/PPP1QPPP/R4RK1 w - - 0 10",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "8/8/8/8/8/8/8/K6k w - - 0 1",
    };
    for (const char *f : fens) {
        Board b;
        CHECK(b.setFen(f));
        CHECK_EQ_STR(b.fen(), f);
    }
    /* 非法 FEN 必须被拒绝, 且不改变原局面 */
    Board b;
    const std::string before = b.fen();
    CHECK(!b.setFen("8/8/8/8/8/8/8/8 w - - 0 1"));      /* 没有王 */
    CHECK(!b.setFen("rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1")); /* 只有 7 行 */
    CHECK_EQ_STR(b.fen(), before);
}

static void testMakeUnmake()
{
    std::cout << "[make/unmake] 撤销后局面逐位一致\n";
    /* 混着走的: 王车易位 / 吃过路兵 / 升变 / 普通吃子 */
    const char *fens[] = {
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "8/8/4k3/8/8/4P3/3p4/4K3 b - - 0 1",
    };
    for (const char *f : fens) {
        Board b;
        CHECK(b.setFen(f));
        const std::string fen0 = b.fen();
        const uint64_t hash0 = b.hash();
        std::vector<Move> legal;
        b.generateLegal(legal);
        for (const Move &m : legal) {
            Move copy = m;
            b.makeMove(copy);
            b.unmakeMove(copy);
            if (b.fen() != fen0 || b.hash() != hash0) {
                g_fail++;
                std::cout << "  [FAIL] make/unmake 不还原 (" << fen0
                          << " 走 " << m.toUci() << " -> " << b.fen() << ")\n";
            } else {
                g_pass++;
            }
        }
    }

    /* 过路兵全流程: e2e4 之后 e4 格必须能被 d5 吃过路兵 (FEN 里 ep 格生效) */
    Board b;
    CHECK(b.setFen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"));
    std::vector<Move> legal;
    b.generateLegal(legal);
    bool foundEp = false;
    for (const Move &m : legal) {
        if (m.flags & MF_EN_PASSANT) {
            foundEp = true;
        }
    }
    CHECK(foundEp);
    /* 走完再撤销, 被吃的兵必须回来 */
    Move ep;
    for (const Move &m : legal) {
        if (m.flags & MF_EN_PASSANT) {
            ep = m;
        }
    }
    const std::string before = b.fen();
    Move epCopy = ep;
    b.makeMove(epCopy);
    CHECK(b.pieceAt(parseSquare("d5")) == NO_PIECE);
    b.unmakeMove(epCopy);
    CHECK_EQ_STR(b.fen(), before);
    CHECK(b.pieceAt(parseSquare("d5")) == B_PAWN);
}

/* =========================================================================
 *  规则: 易位 / 升变 / 将杀 / 困毙 / 和棋
 * ========================================================================= */

static void testRules()
{
    std::cout << "[rules] 特例规则\n";
    Board b;

    /* 王车易位可用 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    std::vector<Move> legal;
    b.generateLegal(legal);
    CHECK_EQ_INT(legal.size(), 5);   /* 王 5 步, 无车不能易位 */

    CHECK(b.setFen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"));
    b.generateLegal(legal);
    {
        int castles = 0;
        for (const Move &m : legal) {
            if (m.flags & (MF_CASTLE_K | MF_CASTLE_Q)) {
                castles++;
            }
        }
        CHECK_EQ_INT(castles, 2);
    }
    /* 经过格被攻击时不能易位 (黑车 f4 沿 f 列攻击 f1; 白王在 h1 不在被将状态,
     * 所以"正在被将"这条不会替我们挡住 —— 挡住的必须是"经过格被攻击") */
    CHECK(b.setFen("r3k2r/8/8/8/5r2/8/8/R4K1R w KQkq - 0 1"));
    b.generateLegal(legal);
    {
        int castles = 0;
        for (const Move &m : legal) {
            if (m.flags & (MF_CASTLE_K | MF_CASTLE_Q)) {
                castles++;
            }
        }
        CHECK_EQ_INT(castles, 0);
    }

    /* 升变: 四个选项都在 */
    CHECK(b.setFen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1"));
    b.generateLegal(legal);
    {
        int promos = 0;
        for (const Move &m : legal) {
            if (m.flags & MF_PROMOTION) {
                promos++;
            }
        }
        CHECK_EQ_INT(promos, 4);
    }

    /* 将杀: 黑王 a8, 白后 c7 -> b7 将杀 (后从 b7 斜攻 a8; a7 被后守、b7 被白王 c6 守)。
     * 注意 c7->c8 **不是** 将/杀: 后在 c8 攻的是 b8 所在的行 (b8-c8 同行),
     * 与 a8 既不同列也不同行/斜线 —— 黑王只要不走 b8 就完全不被将。
     * 这条注释是踩出来的: 一开始把 Qc8 当成将杀写进了断言。 */
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
    {
        const Move m = parseMove("c7b7", b);
        CHECK(m.valid());
        Move c = m;
        b.makeMove(c);
        CHECK(b.inCheck(BLACK));
        CHECK(b.isCheckmate());
        CHECK_EQ_INT(b.result(), (int)Board::WHITE_WIN);
        b.unmakeMove(c);
    }
    /* 反例: Qc8 是**将军**(后从 c8 沿 8 线攻击 a8 的黑王), 但**不是将杀** ——
     * 黑王可以走 b7 (b7 不在后 c8 的列/行/斜线上, 白王 c6 也够不着 b7)。
     * 这条注释是踩出来的: 一开始以为 c8 攻不到 a8 (把"8 线"当成了文件行)。 */
    {
        CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
        const Move m = parseMove("c7c8", b);
        CHECK(m.valid());
        Move c = m;
        b.makeMove(c);
        CHECK(b.inCheck(BLACK));      /* 是将军 */
        CHECK(!b.isCheckmate());      /* 不是将杀 (有 Kb7) */
        b.unmakeMove(c);
    }

    /* 困毙: 黑王 a8, 白后 c7 (没有将军), 黑无合法走法 */
    CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 b - - 0 1"));
    CHECK(!b.inCheck(BLACK));
    CHECK(b.isStalemate());
    CHECK_EQ_INT(b.result(), (int)Board::DRAW);

    /* 子力不足 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    CHECK(b.insufficientMaterial());
    CHECK(b.setFen("4k3/8/8/8/8/8/8/3BK3 w - - 0 1"));
    CHECK(b.insufficientMaterial());       /* K+B vs K */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/3NK3 w - - 0 1"));
    CHECK(b.insufficientMaterial());       /* K+N vs K */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"));
    CHECK(!b.insufficientMaterial());      /* 双象不是子力不足 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"));
    CHECK(!b.insufficientMaterial());      /* 有车 */

    /* 50 回合: 半回合计数满 100 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/R3K3 w - - 100 1"));
    {
        Board::DrawReason why = Board::NOT_DRAW;
        CHECK_EQ_INT(b.result(&why), (int)Board::DRAW);
        CHECK_EQ_INT(why, (int)Board::DRAW_FIFTY_MOVE);
    }
}

/* =========================================================================
 *  记谱: SAN 生成与解析
 * ========================================================================= */

static void testNotation()
{
    std::cout << "[notation] SAN 生成/解析\n";
    Board b;
    std::vector<Move> legal;
    b.generateLegal(legal);
    /* 开局 20 步里每一手的 SAN 都能被 parseMove 还原成同一个走法 */
    int roundTripOk = 0, roundTripBad = 0;
    for (const Move &m : legal) {
        Board copy = b;
        const std::string san = moveToSan(copy, m);
        const Move back = parseMove(san, copy);
        if (back == m) {
            roundTripOk++;
        } else {
            roundTripBad++;
            std::cout << "  [FAIL] SAN \"" << san << "\" (" << m.toUci()
                      << ") 解析成 " << back.toUci() << "\n";
        }
    }
    CHECK_EQ_INT(roundTripBad, 0);
    CHECK_EQ_INT(roundTripOk, 20);
    CHECK_EQ_STR(moveToSan(b, parseMove("e2e4", b)), "e4");
    CHECK_EQ_STR(moveToSan(b, parseMove("g1f3", b)), "Nf3");
    CHECK_EQ_STR(moveToSan(b, parseMove("e2-e4", b)), "e4");

    /* 消歧: 两匹马都能到 d2 -> Nbd2 / Nfd2 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1"));
    CHECK_EQ_STR(moveToSan(b, parseMove("b1d2", b)), "Nbd2");
    CHECK_EQ_STR(moveToSan(b, parseMove("f1d2", b)), "Nfd2");
    CHECK(parseMove("Nbd2", b) == parseMove("b1d2", b));

    /* 易位 */
    CHECK(b.setFen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"));
    CHECK_EQ_STR(moveToSan(b, parseMove("e1g1", b)), "O-O");
    CHECK_EQ_STR(moveToSan(b, parseMove("e1c1", b)), "O-O-O");
    CHECK(parseMove("O-O", b).flags & MF_CASTLE_K);
    CHECK(parseMove("0-0-0", b) == Move());   /* 本实现只认字母 O 的写法 */
    CHECK(parseMove("O-O-O", b).flags & MF_CASTLE_Q);

    /* 将军后缀 */
    CHECK(b.setFen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"));
    CHECK_EQ_STR(moveToSan(b, parseMove("d1d8", b)), "Qd8+");
    /* 将杀后缀 */
    CHECK(b.setFen("k7/8/1QK5/8/8/8/8/8 w - - 0 1"));
    const std::string mateSan = moveToSan(b, parseMove("b6b7", b));
    CHECK(mateSan == "Qb7#");
}

/* =========================================================================
 *  对局层: 三次重复 / 悔棋 / 终局
 * ========================================================================= */

static void testGameLayer()
{
    std::cout << "[game] 三次重复 / 悔棋\n";
    IntlGame g;
    g.setFen(Board::startFen());
    CHECK_EQ_INT(g.result(), (int)Board::ONGOING);

    /* Nf3 Nf6 Ng1 Ng8 跑两轮 = 开局局面第 3 次出现 */
    const char *cycle[] = { "g1f3", "g8f6", "f3g1", "f6g8" };
    for (int round = 0; round < 2; round++) {
        for (const char *c : cycle) {
            Board copy = g.board();
            const Move m = parseMove(c, copy);
            CHECK(m.valid());
            const Board::Result before = g.result();
            CHECK_EQ_INT(before, (int)Board::ONGOING);
            CHECK(g.play(m));
        }
    }
    {
        Board::DrawReason why = Board::NOT_DRAW;
        CHECK_EQ_INT(g.result(&why), (int)Board::DRAW);
        CHECK_EQ_INT(why, (int)Board::DRAW_THREEFOLD);
    }

    /* 悔棋: 回退一手之后必须回到 "三次重复之前" 的合法局面 */
    CHECK(g.undo(1));
    CHECK_EQ_INT(g.result(), (int)Board::ONGOING);
    CHECK_EQ_INT(g.plyCount(), 7);

    /* 悔棋到底 (清空) 后 FEN 必须等于开局 */
    CHECK(g.undo(100));
    CHECK_EQ_INT(g.plyCount(), 0);
    CHECK_EQ_STR(g.board().fen(), Board::startFen());
}

/* =========================================================================
 *  搜索: 将杀 / 合法走法 / 不白送子
 * ========================================================================= */

static void testSearch()
{
    std::cout << "[search] 将杀与走法合法性\n";
    Engine engine;

    /* 一步杀: 白后 c7 有两条将杀: Qb7# (b7 攻 a8/a 列) 与 Qc8# (c8 攻 a8 所在的 8 线)。
     * 不限定具体是哪一条 —— 判据是"选出来的这一手真的把对手将死", 并把分值打到
     * 将杀档。 */
    {
        Board b;
        CHECK(b.setFen("k7/2Q5/2K5/8/8/8/8/8 w - - 0 1"));
        SearchOptions opt;
        opt.depth = 2;
        opt.maxTimeMs = 3000;
        const SearchResult r = engine.search(b, {}, opt);
        CHECK(r.move.valid());
        {
            Board after = b;
            Move c = r.move;
            after.makeMove(c);
            CHECK(after.isCheckmate());
        }
        CHECK(r.score > kMateScore - 1000);
        CHECK(r.nodes > 0);
    }

    /* 多一个后: 深度 4 必须选合法走法, 且评估明显为正 */
    {
        Board b;
        CHECK(b.setFen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"));
        SearchOptions opt;
        opt.depth = 4;
        opt.maxTimeMs = 3000;
        const SearchResult r = engine.search(b, {}, opt);
        CHECK(r.move.valid());
        std::vector<Move> legal;
        b.generateLegal(legal);
        bool inLegal = false;
        for (const Move &m : legal) {
            if (m == r.move) {
                inLegal = true;
            }
        }
        CHECK(inLegal);
        CHECK(r.score > 500);   /* 多一个后 (900) 的评估应该明显为正 */
    }

    /* 必须应将: 白王 e1 被 e2 车将军, 非法走法不能被选中 */
    {
        Board b;
        CHECK(b.setFen("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"));
        CHECK(b.inCheck(WHITE));
        SearchOptions opt;
        opt.depth = 3;
        opt.maxTimeMs = 1000;
        const SearchResult r = engine.search(b, {}, opt);
        CHECK(r.move.valid());
        std::vector<Move> legal;
        b.generateLegal(legal);
        bool inLegal = false;
        for (const Move &m : legal) {
            if (m == r.move) {
                inLegal = true;
            }
        }
        CHECK(inLegal);
        /* 王此时唯一的走法是吃 e2 的车 (d1/f1/d2/f2 都还在车/王的控制下) */
        CHECK_EQ_STR(r.move.toUci(), "e1e2");
    }
}

/* ========================================================================= */

int main(int argc, char **argv)
{
    bool quick = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(argv[i], "--verbose") == 0) {
            g_verbose = true;
        }
    }

    std::cout << "==== intlchess 规则/搜索测试 ====\n";
    testFenRoundTrip();
    testMakeUnmake();
    testRules();
    testNotation();
    testGameLayer();
    testSearch();
    runPerft(quick);

    std::cout << "\n==== 结果: 通过 " << g_pass << ", 失败 " << g_fail << " ====\n";
    return g_fail == 0 ? 0 : 1;
}
