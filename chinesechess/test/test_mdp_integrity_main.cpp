/*
 * test_mdp_integrity_main.cpp - MDP 完整性的三条断言 (M6 / M7)
 *
 * 背景 (docs/opt_ledger_2026_12.md §6.3 的 M6/M7, 来自外部建议的第 1 段):
 *   把 PPO 的损失换成"采样动作上的裁剪代理"之后, 数学成立的前提变成
 *   **环境必须是一个 MDP**: 状态 s_t 必须含有一切影响 (转移, 终局, 奖励) 的信息。
 *   否则 V(s) 就不是 s 的函数、GAE 的自举 A_t = delta_t − γλ·A_{t+1} 会把
 *   "同一张棋盘上的两种真实情况"当成同一个状态去平均。
 *
 *   本仓库此前的状态里**没有历史**: 19 个平面只有棋盘/威胁 + 本轮才补上的
 *   PLANE_HALFMOVE / PLANE_REPEAT / PLANE_CHECK (ppomcts_agent.cpp:393-395)。
 *   所以这条线有两个**能当场证伪**的断言:
 *
 *     [1] M6  叶子终局 ⇔ 引擎终局 (同一口径、按叶子走棋方视角):
 *             走 `evaluateLeafAtNode` —— **搜索真正调用的入口**
 *             (不是 `evaluateLeaf`: 2026-12-24 的 leafMate1 就因为写错入口而两臂逐局相同);
 *             终局位置必须给**精确**的 ±1 / 0 (与 `getResult` 同胜负、同视角),
 *             非终局位置必须**严格**落在 (−1, 1) 内 (叶子不许编造终局值);
 *             并且"无棋可走"这条分支 (搜索从节点的合法集读, 不是重新生成)
 *             只能落在 `sample()` 真的为空的位置上。
 *
 *     [2] M7  编码平面 ⇔ 规则上下文相位 (逐格逐位):
 *             `encodeStateFor` 写进 PLANE_HALFMOVE / PLANE_REPEAT / PLANE_CHECK 的
 *             值必须**恒等于** `ChessState::halfmovePhase / repetitionPhase /
 *             checkPhase` —— 两处各算一份是这类编码最容易出的漂移
 *             (网络学的是另一个游戏)。
 *             外加 `repetitionCount(c) >= 3 ⇔ c.isRepetition()` (chessstate.h 的承诺)。
 *
 *     [3] M6-b 历史是**承重**的 (为什么非有那三个平面不可):
 *             同一个 Zobrist 键 (= 同棋盘 + 同走棋方) 可以分别是"未终局"和"判和" ——
 *             只要它是第 1 次 / 第 3 次出现。把这两处都挑出来, 断言
 *             键相同而 `getResult` 不同 ⇒ 只看棋盘的状态不是 MDP 的状态。
 *
 * 不依赖 Qt 界面; 用一个 withGrad=false 的小网络建 agent (秒级)。
 * ⚠ 本文件**不**断言 M8 (把编码语义版本写进权重文件): 那要改权重文件格式,
 *   属结构性改动, 见 docs/opt_ledger_2026_12.md §6.3。
 */
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "chess.h"
#include "chessstate.h"
#include "ppomcts_agent.h"

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s  (%s:%d)\n", (msg), __FILE__, __LINE__); \
        }                                                            \
    } while (0)

/* ------------------------------------------------------------------
 *  小工具: 摆局面 / 随机走子
 * ------------------------------------------------------------------ */
static void clearBoard(Chess &c)
{
    for (int i = 0; i < 32; i++) {
        c.m_children[i]->alive = false;
    }
    c.m_map.clear();
    c.history.clear();
    c.sideToMove = Stone::COLOR_RED;
    c.halfMoveClock = 0;
}

static void place(Chess &c, int id, int x, int y)
{
    Stone *s = c.m_children[id];
    s->alive = true;
    s->pos = Pos(x, y);
    c.m_map[Pos(x, y)] = s;
}

/* sample() 返回的是对象池里的指针 —— 拷出内容后必须 put 回去 (规则 6 的邻居: 复用出参/池) */
static std::vector<Step> legalDrain(Chess &c, int color)
{
    std::vector<Step *> steps;
    c.sample(color, steps);
    std::vector<Step> out;
    out.reserve(steps.size());
    for (Step *s : steps) {
        out.push_back(*s);
    }
    Steps::instance().put(steps);
    return out;
}

/* 位置摘要 (打印最坏点用; 规则 4: 失败要打出"哪个局面") */
static std::string digest(Chess &c)
{
    char buf[160];
    std::snprintf(buf, sizeof(buf), "side=%s hm=%d hist=%d hash=%016llx",
                  (c.sideToMove == Stone::COLOR_RED) ? "RED" : "BLK",
                  c.halfMoveClock, (int)c.history.size(),
                  (unsigned long long)c.computeHash());
    return std::string(buf);
}

/*
   直接改棋盘 (= 不走 moveForward) 之后**必须** refreshHash():
   m_hash 是增量维护的, 只认 moveForward/moveBack 的落子; 摆局面之后不刷新,
   isRepetition() 读到的就是上一个局面的键 —— 本文件第一版就是这么写坏的
   (现象: 三次重复判不出来、repetitionCount 与 isRepetition 互相矛盾)。
   契约见 chess.h:223 的 '⚠ 唯一的新约定'。
*/
static void settle(Chess &c)
{
    c.refreshHash();
}

/* 结果名 */
static const char *resultName(int r)
{
    switch (r) {
    case Chess::RESULT_ONGOING:   return "ONGOING";
    case Chess::RESULT_RED_WIN:   return "RED_WIN";
    case Chess::RESULT_BLACK_WIN: return "BLACK_WIN";
    case Chess::RESULT_DRAW:      return "DRAW";
    default:                      return "?";
    }
}

/* ------------------------------------------------------------------
 *  [1] M6: 叶子终局 ⇔ 引擎终局 (走搜索真正的入口)
 * ------------------------------------------------------------------ */
static void testLeafTerminalMatchesEngine(PPOMCTSAgent &ag)
{
    std::printf("\n[1] M6 叶子终局 ⇔ 引擎终局 (evaluateLeafAtNode, 搜索真正的入口)\n");

    RL::Tensor scratch(PPOMCTSAgent::STATE_DIM, 1);
    /*
       搜索里"无棋可走"这条分支 (evaluateLeafAtNode ③) 是从**节点**读的:
       孩子与未展开着法都为空 ⇒ 该节点没有合法着法。
       ⚠ 所以测这一条时**必须**把节点摆成搜索在那个局面真实的样子:
         * 有合法着法 ⇒ untriedActionIndices 非空;
         * 没有合法着法 ⇒ 两个向量都空。
       第一版把所有局面都配了一个空节点, 于是每个局面都被判成"无棋可走"、叶子恒为 −1
       (计数器 fabricated 立刻把这条抓了出来) —— 这正是"探针的输入形状必须来自生产调用点"
       (规则 5b) 的又一个现场。
    */
    unsigned int seed = 20261224u;
    int games = 0;
    int terminalChecked = 0;
    int noMoveChecked = 0;
    int nonTerminalChecked = 0;
    int mismatch = 0;
    int fabricated = 0;
    int noMoveButEngineSaysOngoing = 0;
    int noMoveButLeafNotLoss = 0;
    double maxNonTerminalAbs = 0.0;
    std::string worstNonTerminal;
    std::string worstMismatch;

    for (int g = 0; g < 120; g++) {
        Chess c;
        c.reset();
        games++;
        for (int ply = 0; ply < 240; ply++) {
            const int side = c.sideToMove;
            const std::vector<Step> moves = legalDrain(c, side);
            const int res = c.getResult(side);

            /* 复现搜索在这个局面上的节点形态 (见上) */
            ag.nodes.clear();
            PPOMCTSAgent::AZNode n(-1, -1, ::Step(), 0.0f, side);
            if (!moves.empty()) { n.untriedActionIndices.assign(moves.size(), 0); }
            ag.nodes.push_back(n);

            ag.chess = c;
            const double v = ag.evaluateLeafAtNode(0, scratch);

            /* ③ 只在"真的没有合法着法"时才允许成立 */
            if (moves.empty()) {
                noMoveChecked++;
                if (res == Chess::RESULT_ONGOING) { noMoveButEngineSaysOngoing++; }
                if (!(v == -1.0 || (res == Chess::RESULT_DRAW && v == 0.0))) {
                    noMoveButLeafNotLoss++;
                }
            }

            if (res != Chess::RESULT_ONGOING) {
                /* 终局叶子: 值必须**精确**等于引擎胜负 (按叶子走棋方视角) */
                double want = 0.0;
                if (res == Chess::RESULT_DRAW) {
                    want = 0.0;
                } else {
                    const int winner = (res == Chess::RESULT_RED_WIN) ? Stone::COLOR_RED
                                                                     : Stone::COLOR_BLACK;
                    want = (winner == side) ? 1.0 : -1.0;
                }
                const double diff = std::fabs(v - want);
                terminalChecked++;
                if (!(diff == 0.0)) {
                    mismatch++;
                    if (worstMismatch.empty()) {
                        char buf[256];
                        std::snprintf(buf, sizeof(buf),
                                      "leaf=%.6f want=%.6f %s %s",
                                      v, want, resultName(res), digest(c).c_str());
                        worstMismatch = buf;
                    }
                }
                break;      /* 这盘到头了 */
            }

            /* 非终局叶子: 值必须严格落在 (−1,1) —— 叶子不许编造终局值 */
            if (!(std::fabs(v) < 1.0)) {
                fabricated++;
                if (worstNonTerminal.empty()) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "leaf=%.6f %s", v, digest(c).c_str());
                    worstNonTerminal = buf;
                }
            } else if (std::fabs(v) > maxNonTerminalAbs) {
                maxNonTerminalAbs = std::fabs(v);
            }
            nonTerminalChecked++;

            if (moves.empty()) { break; }
            /* 随机走一步 (确定性 LCG: 同一份二进制每次跑出同一批局面) */
            seed = seed * 1664525u + 1013904223u;
            const std::size_t pick = (std::size_t)((seed >> 8) % moves.size());
            Step chosen = moves[pick];
            double r = 0.0;
            c.moveForward(&chosen, r);
        }
    }
    std::printf("    随机对局 %d 盘: 终局叶子 %d 个 (其中无棋可走 %d 个), 非终局叶子 %d 个\n",
                games, terminalChecked, noMoveChecked, nonTerminalChecked);
    CHECK(terminalChecked >= 10, "随机对局里至少要遇到 10 个终局叶子 (样本够了才谈得上断言)");
    CHECK(nonTerminalChecked >= 500, "随机对局里至少要看 500 个非终局叶子");
    CHECK(noMoveButEngineSaysOngoing == 0, "无棋可走 ⇒ 引擎必须判终局 (③ 不许比 getResult 更松)");
    CHECK(noMoveButLeafNotLoss == 0, "无棋可走 ⇒ 叶子给 −1 (轮走方负), 判和则给 0");
    CHECK(mismatch == 0, "终局叶子: 值 == 引擎胜负 (精确相等, 按叶子走棋方视角)");
    CHECK(fabricated == 0, "非终局叶子: |v| < 1 (没有编造终局值)");
    if (!worstMismatch.empty()) { std::printf("    最坏点(终局): %s\n", worstMismatch.c_str()); }
    if (!worstNonTerminal.empty()) { std::printf("    最坏点(非终局): %s\n", worstNonTerminal.c_str()); }
    std::printf("    非终局叶片 |v| 最大值 = %.6f (严格 < 1.0)\n", maxNonTerminalAbs);

    /* --- ① 将帅被吃 (isGameOver): 摆一个红帅已死的局面 --- */
    {
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);      /* 只有黑将活着 */
        c.sideToMove = Stone::COLOR_BLACK;
        settle(c);
        ag.nodes.clear();
        ag.nodes.push_back(PPOMCTSAgent::AZNode(-1, -1, ::Step(), 0.0f, Stone::COLOR_BLACK));
        ag.chess = c;
        const double vBlack = ag.evaluateLeafAtNode(0, scratch);
        c.sideToMove = Stone::COLOR_RED;
        settle(c);
        ag.nodes.clear();
        ag.nodes.push_back(PPOMCTSAgent::AZNode(-1, -1, ::Step(), 0.0f, Stone::COLOR_RED));
        ag.chess = c;
        const double vRed = ag.evaluateLeafAtNode(0, scratch);
        CHECK(c.getResult(Stone::COLOR_BLACK) == Chess::RESULT_BLACK_WIN,
              "红帅已死 ⇒ getResult(BLACK) == BLACK_WIN");
        CHECK(vBlack == 1.0, "红帅已死, 黑方走 ⇒ 叶子 +1 (按叶子走棋方视角)");
        CHECK(vRed == -1.0, "红帅已死, 红方走 ⇒ 叶子 −1");
        std::printf("    ① 将帅被吃: v(黑走)=%.1f v(红走)=%.1f\n", vBlack, vRed);
    }

    /* --- (b) 判和的两条路必须能作为叶子被识别 (② isDraw) --- */
    {
        /* 60 回合自然限着: 只剩两将, 直接把计数推满 */
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_RED_JIANG, 9, 5);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);
        c.halfMoveClock = 120;
        settle(c);
        ag.nodes.clear();
        ag.nodes.push_back(PPOMCTSAgent::AZNode(-1, -1, ::Step(), 0.0f, Stone::COLOR_RED));
        ag.nodes[0].untriedActionIndices.assign(4, 0);   /* 有走法 ⇒ 终局只能来自 ② */
        ag.chess = c;
        const double v = ag.evaluateLeafAtNode(0, scratch);
        Chess::DrawReason dr = Chess::DRAW_NONE;
        const int res = c.getResult(c.sideToMove, &dr);
        CHECK(res == Chess::RESULT_DRAW && dr == Chess::DRAW_NO_CAPTURE60,
              "60 回合限着: getResult == DRAW 且原因 = DRAW_NO_CAPTURE60");
        CHECK(v == 0.0, "60 回合限着的叶子值必须精确为 0");
        std::printf("    60 回合叶子: v=%.6f %s (%s)\n", v, resultName(res), digest(c).c_str());
    }
    {
        /* 三次重复 (与 test_rules §6 同一个循环: 两将各自在两个格子来回) */
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_RED_JIANG, 9, 5);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);
        const int cycle[4][5] = {
            { Stone::ID_RED_JIANG,   9, 5, 8, 5 },
            { Stone::ID_BLACK_JIANG, 0, 3, 1, 3 },
            { Stone::ID_RED_JIANG,   8, 5, 9, 5 },
            { Stone::ID_BLACK_JIANG, 1, 3, 0, 3 },
        };
        double r = 0.0;
        settle(c);                       /* 摆完子必须刷新增量键 (见 settle 的注释) */
        for (int round = 0; round < 3; round++) {
            for (int i = 0; i < 4; i++) {
                Step s;
                s.id = cycle[i][0];
                s.pos = Pos(cycle[i][1], cycle[i][2]);
                s.nextPos = Pos(cycle[i][3], cycle[i][4]);
                s.nextId = Stone::ID_NONE;
                s.reward = 0;
                s.valid = true;
                c.moveForward(&s, r);
            }
        }
        ag.nodes.clear();
        ag.nodes.push_back(PPOMCTSAgent::AZNode(-1, -1, ::Step(), 0.0f, c.sideToMove));
        ag.nodes[0].untriedActionIndices.assign(4, 0);   /* 有走法 ⇒ 终局只能来自 ② */
        ag.chess = c;
        const double v = ag.evaluateLeafAtNode(0, scratch);
        Chess::DrawReason dr = Chess::DRAW_NONE;
        const int res = c.getResult(c.sideToMove, &dr);
        CHECK(res == Chess::RESULT_DRAW && dr == Chess::DRAW_REPEAT,
              "三次重复: getResult == DRAW 且原因 = DRAW_REPEAT");
        CHECK(v == 0.0, "三次重复的叶子值必须精确为 0");
        std::printf("    三次重复叶子: v=%.6f %s (%s)\n", v, resultName(res), digest(c).c_str());
    }

    ag.nodes.clear();
}

/* ------------------------------------------------------------------
 *  [2] M7: 编码平面 ⇔ 规则上下文相位 (逐格逐位)
 * ------------------------------------------------------------------ */
static void testEncoderPlanesMatchPhases(PPOMCTSAgent &ag)
{
    std::printf("\n[2] M7 编码平面 ⇔ ChessState 相位 (逐格逐位相等)\n");

    RL::Tensor st(PPOMCTSAgent::STATE_DIM, 1);

    int positions = 0;
    int planeBad = 0;
    int repBad = 0;
    double worstDiff = 0.0;
    std::string worstWhere;
    double seenHalf[3] = {0.0, 0.0, 0.0};
    double seenRep[3] = {0.0, 0.0, 0.0};
    double seenChk[3] = {0.0, 0.0, 0.0};

    auto probe = [&](Chess &c) {
        ag.chess = c;
        ag.encodeStateFor(c.sideToMove, st);
        /*
           相位是 double, 平面里存的是 `(float)` 后的值 (fillPlane 的形参就是 float) ——
           所以期望值要按 **float 口径**比。第一版拿 double 去比, 得到 max|Δ| = 9.9e-9
           并把 53820 格判成"不符": 那是两个精度的差, 不是漂移。
        */
        const double wantHalf = (double)(float)ChessState::halfmovePhase(c);
        const double wantRep  = (double)(float)ChessState::repetitionPhase(c);
        const double wantChk  = (double)(float)ChessState::checkPhase(c, c.sideToMove);
        /* `operator[]` 是线性下标 (仅连续张量), 与 encodeStateFor 的写入口径一致 */
        const int offHalf = PPOMCTSAgent::PLANE_HALFMOVE * 90;
        const int offRep  = PPOMCTSAgent::PLANE_REPEAT * 90;
        const int offChk  = PPOMCTSAgent::PLANE_CHECK * 90;
        for (int i = 0; i < 90; i++) {
            const double pHalf = (double)st[offHalf + i];
            const double pRep  = (double)st[offRep + i];
            const double pChk  = (double)st[offChk + i];
            const double d1 = std::fabs(pHalf - wantHalf);
            const double d2 = std::fabs(pRep  - wantRep);
            const double d3 = std::fabs(pChk  - wantChk);
            const double d = (d1 > d2 ? d1 : d2) > d3 ? (d1 > d2 ? d1 : d2) : d3;
            if (d > worstDiff) {
                worstDiff = d;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "cell=%d half %.6f/%.6f rep %.6f/%.6f chk %.6f/%.6f %s",
                              i, pHalf, wantHalf, pRep, wantRep, pChk, wantChk,
                              digest(c).c_str());
                worstWhere = buf;
            }
            if (d != 0.0) { planeBad++; }
        }
        /* chessstate.h 的承诺: repetitionCount(c) >= 3 ⇔ c.isRepetition() */
        const bool byCount = (ChessState::repetitionCount(c) >= 3);
        const bool byEngine = c.isRepetition();
        if (byCount != byEngine) { repBad++; }
        positions++;
        /* 直方图: 三个平面到底取过哪些值 (没取到 1/3、2/3、1 就说明样本没覆盖) */
        auto bump = [](double v, double out[3]) {
            if (v <= 1e-9) { out[0] += 1.0; }
            else if (v < 0.999) { out[1] += 1.0; }
            else { out[2] += 1.0; }
        };
        bump(wantHalf, seenHalf);
        bump(wantRep, seenRep);
        bump(wantChk, seenChk);
    };

    /* --- 随机对局里的局面 --- */
    unsigned int seed = 777u;
    for (int g = 0; g < 12; g++) {
        Chess c;
        c.reset();
        for (int ply = 0; ply < 60; ply++) {
            if (c.getResult(c.sideToMove) != Chess::RESULT_ONGOING) { break; }
            probe(c);
            const std::vector<Step> moves = legalDrain(c, c.sideToMove);
            if (moves.empty()) { break; }
            seed = seed * 1664525u + 1013904223u;
            Step chosen = moves[(std::size_t)((seed >> 8) % moves.size())];
            double r = 0.0;
            c.moveForward(&chosen, r);
        }
    }
    /* --- 重复局面 (让 PLANE_REPEAT 取到 1/3、2/3、1) --- */
    {
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_RED_JIANG, 9, 5);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);
        const int cycle[4][5] = {
            { Stone::ID_RED_JIANG,   9, 5, 8, 5 },
            { Stone::ID_BLACK_JIANG, 0, 3, 1, 3 },
            { Stone::ID_RED_JIANG,   8, 5, 9, 5 },
            { Stone::ID_BLACK_JIANG, 1, 3, 0, 3 },
        };
        double r = 0.0;
        settle(c);
        probe(c);
        for (int round = 0; round < 3; round++) {
            for (int i = 0; i < 4; i++) {
                Step s;
                s.id = cycle[i][0];
                s.pos = Pos(cycle[i][1], cycle[i][2]);
                s.nextPos = Pos(cycle[i][3], cycle[i][4]);
                s.nextId = Stone::ID_NONE;
                s.reward = 0;
                s.valid = true;
                c.moveForward(&s, r);
                probe(c);
            }
        }
    }
    /* --- halfMoveClock 推进 (让 PLANE_HALFMOVE 取到非零值) --- */
    {
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_RED_JIANG, 9, 5);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);
        settle(c);
        for (int k = 0; k < 4; k++) {
            c.halfMoveClock = 30 * (k + 1);
            probe(c);
        }
    }
    /* --- 被将军的局面 (让 PLANE_CHECK 取到 1) --- */
    {
        Chess c;
        clearBoard(c);
        place(c, Stone::ID_RED_JIANG, 9, 5);
        place(c, Stone::ID_BLACK_JIANG, 0, 3);
        place(c, Stone::ID_BLACK_CHE1, 9, 0);   /* 同列 (x=9) ⇒ 红帅被将军 */
        settle(c);
        probe(c);
    }

    std::printf("    探了 %d 个局面: 平面不符 %d 格/次, repetitionCount⇔isRepetition 不符 %d 次\n",
                positions, planeBad, repBad);
    std::printf("    值分布(0 / 中间值 / 1): 无吃子钟 %d/%d/%d | 重复 %d/%d/%d | 将军 %d/%d/%d\n",
                (int)seenHalf[0], (int)seenHalf[1], (int)seenHalf[2],
                (int)seenRep[0],  (int)seenRep[1],  (int)seenRep[2],
                (int)seenChk[0],  (int)seenChk[1],  (int)seenChk[2]);
    CHECK(positions > 300, "至少探 300 个局面");
    CHECK(planeBad == 0, "三个平面的每个格子都 == ChessState 的相位值 (逐位相等)");
    CHECK(repBad == 0, "repetitionCount(c) >= 3 ⇔ c.isRepetition()");
    CHECK(seenRep[1] > 0, "样本里出现过 0 < 重复相位 < 1 的局面 (否则 M7 没测到点上)");
    CHECK(seenRep[2] > 0, "样本里出现过重复相位 == 1 (判和那一格) 的局面");
    CHECK(seenHalf[1] > 0, "样本里出现过 0 < halfmovePhase < 1 的局面");
    CHECK(seenChk[2] > 0, "样本里出现过被将军 (checkPhase == 1) 的局面");
    std::printf("    最坏点: max|平面 − 相位| = %.3e", worstDiff);
    if (!worstWhere.empty()) { std::printf("  (%s)", worstWhere.c_str()); }
    std::printf("\n");
}

/* ------------------------------------------------------------------
 *  [3] M6-b: 历史是承重的 —— 同键不同结局
 * ------------------------------------------------------------------ */
static void testHistoryIsLoadBearing()
{
    std::printf("\n[3] M6-b 同一个 Zobrist 键可以既是 ONGOING 又是 DRAW (只看棋盘不是 MDP 状态)\n");

    Chess c;
    clearBoard(c);
    place(c, Stone::ID_RED_JIANG, 9, 5);
    place(c, Stone::ID_BLACK_JIANG, 0, 3);
    const int cycle[4][5] = {
        { Stone::ID_RED_JIANG,   9, 5, 8, 5 },
        { Stone::ID_BLACK_JIANG, 0, 3, 1, 3 },
        { Stone::ID_RED_JIANG,   8, 5, 9, 5 },
        { Stone::ID_BLACK_JIANG, 1, 3, 0, 3 },
    };
    double r = 0.0;
    settle(c);
    unsigned long long keyFirst = 0;
    int resFirst = Chess::RESULT_ONGOING;
    int sameKeyDrawSeen = 0;
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < 4; i++) {
            Step s;
            s.id = cycle[i][0];
            s.pos = Pos(cycle[i][1], cycle[i][2]);
            s.nextPos = Pos(cycle[i][3], cycle[i][4]);
            s.nextId = Stone::ID_NONE;
            s.reward = 0;
            s.valid = true;
            c.moveForward(&s, r);
            /* 每个"两将都回到原位"的时刻 (i==3) 是一个候选重复点 */
            if (i == 3) {
                const unsigned long long key = c.computeHash();
                const int res = c.getResult(c.sideToMove);
                std::printf("    round %d: hash=%016llx hm=%d result=%s\n",
                            round, key, c.halfMoveClock, resultName(res));
                if (round == 0) {
                    keyFirst = key;
                    resFirst = res;
                } else if (key == keyFirst && res == Chess::RESULT_DRAW) {
                    /*
                       同一把 Zobrist 键 (棋盘 + 走棋方完全一样) 但结论不同 ——
                       差别只在 history / halfMoveClock。把这两处都挑出来逐条断言。
                       (round 1 也是同一把键、但还没到三次 ⇒ ONGOING, 所以门槛要卡在
                        "这一处已经判和"上, 否则第 2 轮就会误报 —— 第一版就是这样。)
                    */
                    sameKeyDrawSeen++;
                    CHECK(resFirst == Chess::RESULT_ONGOING,
                          "同键: 第 1 次出现是 ONGOING, 判和那一处是 DRAW");
                }
            }
        }
    }
    CHECK(keyFirst != 0, "拿到了第一个重复点的键");
    CHECK(sameKeyDrawSeen >= 1, "循环里至少有一次'同键但已判和' (否则这条断言没被执行)");

    /* 关键结论: 单靠 (棋盘 + 走棋方) 不能决定终局 ⇒ PLANE_REPEAT / PLANE_HALFMOVE 必须进状态 */
    int keyOnly = 0;
    {
        Chess c2;
        clearBoard(c2);
        place(c2, Stone::ID_RED_JIANG, 9, 5);
        place(c2, Stone::ID_BLACK_JIANG, 0, 3);
        settle(c2);
        const unsigned long long k0 = c2.computeHash();
        const int r0 = c2.getResult(c2.sideToMove);
        double rr = 0.0;
        unsigned long long kDraw = 0;
        int rDraw = 0;
        for (int round = 0; round < 3; round++) {
            for (int i = 0; i < 4; i++) {
                Step s;
                s.id = cycle[i][0];
                s.pos = Pos(cycle[i][1], cycle[i][2]);
                s.nextPos = Pos(cycle[i][3], cycle[i][4]);
                s.nextId = Stone::ID_NONE;
                s.reward = 0;
                s.valid = true;
                c2.moveForward(&s, rr);
            }
            if (round == 2) { kDraw = c2.computeHash(); rDraw = c2.getResult(c2.sideToMove); }
        }
        if (k0 == kDraw && r0 != rDraw) { keyOnly++; }
        std::printf("    起点 hash=%016llx result=%s | 三循环后 hash=%016llx result=%s\n",
                    k0, resultName(r0), kDraw, resultName(rDraw));
    }
    CHECK(keyOnly == 1,
          "同键 (棋盘+走棋方相同) 的两个局面: 一个 ONGOING 一个 DRAW ⇒ 历史必须进状态");
}

/* ------------------------------------------------------------------
 *  [4] [2026-12-24 S3] 根层 alpha-beta 复核的"钩子有没有接上"
 *
 *  S3 的效果只能靠等时对局判 (docs/opt_ledger_2026_12.md §8.5), 但**"它到底跑没跑"
 *  必须是一条便宜、确定的断言 —— 否则"没效果"与"没接上"在读数上完全一样
 *  (本轮第一版的 §7.3 就吃过这个: 退火钩子没接上, 整臂仍是常数 β=4)。
 *  这里钉三件:
 *    * `rootAbVerifyK > 0` 时 `rootAbChecks > 0` (复核真的被调用过);
 *    * `rootAbHashBad == 0` (复核之后棋盘**原样还原** —— 还原失败会让整局失真);
 *    * 关着 (`k = 0`) 时 `rootAbChecks` 恒为 0 (默认路径一次都不跑)。
 * ------------------------------------------------------------------ */
static void testRootAbVerifyHook(PPOMCTSAgent &ag)
{
    std::printf("\n[4] S3 根层 AB 复核: 钩子接上 / 棋盘还原 / 默认关时零调用\n");

    /* --- 关着: 一次都不该跑 --- */
    ag.rootAbVerifyK = 0;
    ag.chess.reset();
    const long long checksBefore = ag.rootAbChecks;
    (void)ag.selectMove(Stone::COLOR_RED, 40, 0.0f);
    CHECK(ag.rootAbChecks == checksBefore, "k=0 ⇒ 复核一次都不跑 (默认路径零开销)");

    /* --- 开着: 至少要跑几次, 且棋盘一个字节都不能变 --- */
    ag.rootAbVerifyK = 3;
    ag.rootAbVerifyDepth = 1;       /* 深度 1 只为一件事: 让这一步跑得便宜 */
    ag.chess.reset();
    const unsigned long long hashBefore = ag.chess.hashCached();
    const std::size_t histBefore = ag.chess.history.size();
    (void)ag.selectMove(Stone::COLOR_RED, 60, 0.0f);
    std::printf("    复核 %lld 次: 改选 %lld / 保持 %lld | 棋盘还原失败 %lld\n",
                ag.rootAbChecks - checksBefore, ag.rootAbSwaps, ag.rootAbKept,
                ag.rootAbHashBad);
    CHECK(ag.rootAbChecks > checksBefore, "k=3 ⇒ 复核至少跑过一次 (候选 x 一次 AB)");
    CHECK(ag.rootAbChecks - checksBefore >= 3, "k=3 ⇒ 至少 3 个候选被复核过");
    CHECK(ag.rootAbHashBad == 0, "复核后棋盘**原样还原** (增量哈希没变)");
    CHECK(ag.chess.hashCached() == hashBefore,
          "selectMove 结束后棋盘哈希与调用前一致");
    CHECK(ag.chess.history.size() == histBefore,
          "selectMove 结束后 history 长度与调用前一致 (没有多记/少记)");
    ag.rootAbVerifyK = 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    std::printf("=== MDP 完整性断言 (M6 叶子终局 ⇔ 引擎终局 / M7 编码平面 ⇔ 相位) ===\n");

    Chess env;
    env.reset();
    /* withGrad=false + 小网络: 本测试只要编码与叶子入口, 不做任何梯度 */
    PPOMCTSAgent ag(env, 32, 0.99f, 0.001f, 1.414f, 32, 0.1f, /*withGrad=*/false);
    /*
       b = 1 ⇒ 叶子手工评估那条路 (不求 critic 网络): 断言因此是**确定性的**,
       与随机初始权重无关 —— 否则"|v| < 1"会掺进网络输出的随机性。
    */
    ag.leafHandBlend = 1.0f;

    testLeafTerminalMatchesEngine(ag);
    testEncoderPlanesMatchPhases(ag);
    testHistoryIsLoadBearing();
    testRootAbVerifyHook(ag);

    std::printf("\n=== 断言 %d 项, 失败 %d 项 ===\n", g_checks, g_failed);
    if (g_failed == 0) { std::printf("全部通过\n"); }
    return (g_failed == 0) ? 0 : 1;
}
