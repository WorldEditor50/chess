/*
 * test_evab_main.cpp - EVABAgent 训练 + 对抗测试
 *
 * 与仓库里其它 test_* 不同, 这里会真的给出"强弱"的证据: 同一进程内交替先后手打
 * 若干局, 统计 胜/和/负, 并对比 blend=0 (纯手工评估, 等价于"更强的 ABAgent") 与
 * blend 训练之后的同一套搜索 —— 用来说明增益到底来自搜索还是来自学习评估。
 *
 * 用法:
 *   test_evab train <games> <playDepth> <labelDepth> <maxMoves> <rounds>
 *   test_evab match <opponent> <games> <depth>       opponent: ab|mcts|dqn|pg
 *   test_evab profile [maxDepth]                      成本扫描 (深度 x blend)
 *   test_evab
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <chrono>
#include <cmath>
#include "evagent.h"
#include "abagent.h"
#include "mcts.h"
#include "dqnagent.h"
#include "pgagent.h"
#include "rl/cpuinfo.hpp"

struct Score { int win; int loss; int draw; };

static const char *resultName(int r)
{
    switch (r) {
    case Chess::RESULT_RED_WIN:   return "red win";
    case Chess::RESULT_BLACK_WIN: return "black win";
    default:                      return "draw";
    }
}

/*
 * 打一局: redAgent 走红, blackAgent 走黑。
 *
 * 关键: 所有 agent 都必须绑定到**这同一个** chess 上。agent 持有的是 Chess&,
 * 如果它们绑的是另一个棋盘 (例如 main 里的那个, 从不推进), 它们会一直对同一个
 * 初始局面思考、反复给出同一步棋, 而真正对局在另一个棋盘上进行 —— 结果毫无意义。
 * (这正是 test_main.cpp 里那个 `static ABAgent abAI(chess, 8)` 的坑。)
 *
 * openingPlies: 先随机走这么多步再交给 agent。**这是让"强弱"可测的关键**:
 * 开局阶段几乎所有走法的评分都差不多 (手工评估只有材质 + PST, 区分不出开局好坏),
 * 于是胜负往往由"排序的随机性"决定而不是由强弱决定。随机开局把这一层噪声去掉,
 * 让对局从真正有差异的中局开始。
 */
static int playGame(Chess &chess, AgentBase *redAgent, AgentBase *blackAgent,
                    int maxMoves, bool verbose, int openingPlies = 0)
{
    chess.reset();
    int turn = Stone::COLOR_RED;
    for (int m = 0; m < maxMoves; m++) {
        int r = chess.getResult(turn);
        if (r != Chess::RESULT_ONGOING) {
            return r;
        }
        Step s;
        if (m < openingPlies) {
            std::vector<Step*> legal;
            chess.sample(turn, legal);
            if (legal.empty()) {
                Steps::instance().put(legal);
                return (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                                  : Chess::RESULT_RED_WIN;
            }
            s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
            Steps::instance().put(legal);
        } else {
            AgentBase *agent = (turn == Stone::COLOR_RED) ? redAgent : blackAgent;
            s = agent->getBestMove(turn);
        }
        if (!s.valid) {
            return (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                              : Chess::RESULT_RED_WIN;
        }
        double dummy = 0.0;
        chess.moveForward(&s, dummy);
        if (verbose && (m % 10 == 0)) {
            std::printf("      move %3d: turn=%s (%d,%d)->(%d,%d)\n", m + 1,
                        (turn == Stone::COLOR_RED) ? "red" : "black",
                        s.pos.x, s.pos.y, s.nextPos.x, s.nextPos.y);
        }
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
    return Chess::RESULT_DRAW;
}

/* evab 与对手交替先后手打 games 局 */
static Score matchVs(Chess &chess, AgentBase *evab, AgentBase *opponent, int games,
                     int maxMoves, bool verbose, int openingPlies = 0)
{
    Score sc = {0, 0, 0};
    for (int g = 0; g < games; g++) {
        const bool evabIsRed = (g % 2 == 0);
        AgentBase *red = evabIsRed ? evab : opponent;
        AgentBase *black = evabIsRed ? opponent : evab;
        int r = playGame(chess, red, black, maxMoves, verbose, openingPlies);
        if (r == Chess::RESULT_DRAW) {
            sc.draw++;
        } else if ((r == Chess::RESULT_RED_WIN) == evabIsRed) {
            sc.win++;
        } else {
            sc.loss++;
        }
        std::printf("    game %2d/%d: evab=%s -> %-9s  (W%d D%d L%d)\n",
                    g + 1, games, evabIsRed ? "red" : "black", resultName(r),
                    sc.win, sc.draw, sc.loss);
    }
    return sc;
}

static void report(const char *label, const Score &sc)
{
    const int n = sc.win + sc.loss + sc.draw;
    const double rate = (n > 0) ? (sc.win + 0.5*sc.draw)/(double)n : 0.0;
    std::printf("  %-34s W%2d D%2d L%2d   得分率 %.1f%%\n",
                label, sc.win, sc.draw, sc.loss, rate*100.0);
}

/* ============================================================
 *  0. 完备 Markov 状态 (本轮从 DQNAB 推广到 EVAB)
 * ============================================================
 *  这个测试原来是"打印信息型"的 (没有断言), 所以这里加一个最小的断言宏 ——
 *  "状态里有没有规则上下文"这件事必须有判据, 不能靠读输出。
 * ============================================================ */
static int g_checks = 0;
static int g_failed = 0;

#define printf_check(cond, msg) do {                                  \
        ++g_checks;                                                   \
        if (!(cond)) {                                                \
            ++g_failed;                                               \
            std::printf("  [FAIL] %s\n", (msg));                      \
        }                                                             \
    } while (0)

/* ============================================================
 *  1. 搜索自身的性能特征 (置换表 / 迭代加深 / 排序 的效果)
 * ============================================================ */

/* 摆局面的两个小工具 (见各自的注释); 先声明, 供下面的探针用 */
static void clearBoardOf(Chess &chess);
static void placeStoneOf(Chess &chess, int id, int x, int y);

/*
 * 静态搜索的"被将不能 stand-pat"一条的判据。
 *
 * 局面 (红先): 黑将 (0,4) | 红帅 (9,4) | 红炮 (4,4) 挡着"飞将"那条线 |
 * 红车 (1,8) | 红兵 (2,4)。
 * 红走 车(1,8)->(0,8): 黑将被同一行的车将军; 应着只有三个:
 *   (0,3)/(0,5) 仍在这一行车能打到的格上, (1,4) 被红兵看着 —— 三个都不合法
 *   ⇒ **将杀**。
 * (飞将那条线必须用炮挡着: 本引擎把"两将照面"实现成"可以吃将", 所以照着
 *  那条线不是将杀的来源 —— 第一次构造局面时就栽在这里, 实测黑方唯一的合法
 *  走法是 (0,4)->(9,4) 吃红将。)
 *
 * 旧实现 (被将时照样 stand-pat, 而且只搜吃子) 在这一步给的是"材质略亏",
 * 于是引擎看不见"被将杀"。这条错了不会报错, 只会静默地弱。
 */
static void testQuiescenceInCheck(Chess &chess, bool verbose)
{
    chess.reset();
    clearBoardOf(chess);
    placeStoneOf(chess, Stone::ID_BLACK_JIANG, 0, 4);
    placeStoneOf(chess, Stone::ID_RED_JIANG, 9, 4);
    placeStoneOf(chess, Stone::ID_RED_PAO1, 4, 4);
    placeStoneOf(chess, Stone::ID_RED_CHE1, 1, 8);
    placeStoneOf(chess, Stone::ID_RED_BING1, 2, 4);
    chess.sideToMove = Stone::COLOR_RED;
    chess.refreshHash();

    Step mateMove;
    mateMove.id = Stone::ID_RED_CHE1;
    mateMove.pos = Pos(1, 8);
    mateMove.nextPos = Pos(0, 8);
    mateMove.nextId = Stone::ID_NONE;
    mateMove.reward = 0;
    mateMove.valid = true;

    /* 先确认这个局面确实是"红走这步就把黑将死" (否则下面的断言在测别的东西) */
    {
        Step mv = mateMove;
        double d = 0.0;
        chess.moveForward(&mv, d);
        const int res = chess.getResult(Stone::COLOR_BLACK);
        std::vector<Step*> legal;
        chess.sample(Stone::COLOR_BLACK, legal);
        if (verbose) {
            std::printf("  核对: getResult(黑)=%d (RED_WIN=%d) | 黑方合法走法 %zu 个 | "
                        "红将 alive=%d 黑将 alive=%d\n",
                        res, (int)Chess::RESULT_RED_WIN, legal.size(),
                        (int)chess.redJiang.alive, (int)chess.blackJiang.alive);
            for (Step *s : legal) {
                std::printf("    黑方合法: id=%d (%d,%d)->(%d,%d) capture=%d\n",
                            s->id, s->pos.x, s->pos.y, s->nextPos.x, s->nextPos.y,
                            (int)s->nextId);
            }
        }
        Steps::instance().put(legal);
        printf_check(res == Chess::RESULT_RED_WIN,
                     "构造成立: 黑方在炮离开飞将线之后确实无合法走法 (将杀)");
        chess.moveBack(&mv, d);
        chess.refreshHash();
    }

    EVABAgent probe(chess, 48, 4, 0);
    probe.blend = 0.0f;
    const double v = probe.scoreMove(Stone::COLOR_RED, mateMove, 1);
    std::printf("  静态搜索: 将杀打分 %.1f (MATE=%.0f; 旧实现这里给的是正负 1 内的材质分)\n",
                v, EVABAgent::MATE);
    printf_check(v > EVABAgent::MATE - 100.0, "被将杀的局面在静态搜索里被认成将杀");
    chess.reset();
    chess.sideToMove = Stone::COLOR_RED;
    chess.refreshHash();
}

static void clearBoardOf(Chess &chess)
{
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.m_children[(std::size_t)i];
        s->alive = false;
    }
    chess.m_map.clear();
    chess.history.clear();
    chess.halfMoveClock = 0;
    chess.refreshHash();
}
static void placeStoneOf(Chess &chess, int id, int x, int y)
{
    Stone *s = chess.m_children[(std::size_t)id];
    s->alive = true;
    s->pos = Pos(x, y);
    chess.m_map[Pos(x, y)] = s;
    chess.refreshHash();
}

/*
 * 颜色无关性 (镜像对称): 初始局面在 (x,y) -> (9-x,y) 且交换红黑之后完全对称,
 * 所以红方的每个走法与黑方的镜像走法**必须得到相同的搜索分数**。
 *
 * 为什么这是必需的: 对局统计会把颜色偏差淹掉 (一局输赢和一方的系统性偏弱看起来
 * 一样), 而这类偏差会让 AI 执一方时明显更弱。这里的搜索里有 PVS / LMR / 将军延伸
 * / 置换表 / 杀手 / 历史启发 —— 任何一个引入"黑方/红方走法顺序不同"的实现,
 * 都会在这一条上现形。
 *
 * 子力 id 的红黑对应: 红 0..15、黑 16..31, 同一套顺序 (见 stone.h 的枚举),
 * 所以镜像走法就是 id+16、x -> 9-x。
 */
static void testMirrorSymmetry(Chess &chess, bool verbose)
{
    chess.reset();
    const int depths[3] = { 2, 3, 4 };
    EVABAgent evab(chess, 48, 4, 0);
    evab.blend = 0.0f;
    for (int di = 0; di < 3; di++) {
        const int d = depths[di];
        /*
           先把红方的走法**拷出来**再还回对象池: 下面每次 scoreMove 都会跑一次完整
           搜索 (大量 get/put), 拿着池里的裸指针跨过它是不安全的 (第一版就是这样,
           实测直接访问冲突崩溃 0xC0000005)。
        */
        std::vector<Step> redMoves;
        {
            std::vector<Step*> legal;
            chess.sample(Stone::COLOR_RED, legal);
            for (Step *rp : legal) {
                redMoves.push_back(*rp);
            }
            Steps::instance().put(legal);
        }
        int pairs = 0;
        double maxDiff = 0.0;
        bool allMirrorLegal = true;
        for (const Step &red : redMoves) {
            Step black;
            /*
               镜像映射: 走子的 id 红->黑是 **+16**, 而**被吃的子**黑->红是 **-16**
               (红方吃的是黑子, 镜像之后黑方吃的是红子)。第一版两边都写 +16, 于是
               nextId 变成 33..47 —— 越界, moveForward 直接访问冲突崩溃 (ASan:
               chess.cpp:713 `m_children[s->nextId]` 的 `dst->color`)。
            */
            black.id = red.id + 16;
            black.pos = Pos(9 - red.pos.x, red.pos.y);
            black.nextPos = Pos(9 - red.nextPos.x, red.nextPos.y);
            black.nextId = (red.nextId == Stone::ID_NONE) ? Stone::ID_NONE
                                                          : (red.nextId - 16);
            black.reward = 0;
            black.valid = true;

            /* 前提: 红方的每个合法走法, 镜像过去也必须是黑方的合法走法 */
            if (!chess.isLegalMove(Stone::COLOR_BLACK, &black)) {
                allMirrorLegal = false;
            }
            const double vr = evab.scoreMove(Stone::COLOR_RED, red, d);
            const double vb = evab.scoreMove(Stone::COLOR_BLACK, black, d);
            maxDiff = std::max(maxDiff, std::fabs(vr - vb));
            pairs++;
        }
        std::printf("  对称性 depth %d: 可比走法 %d 对, 最大镜像分数差 = %.9f%s\n",
                    d, pairs, maxDiff, allMirrorLegal ? "" : "  (⚠ 有镜像走法不合法)");
        (void)verbose;
        printf_check(allMirrorLegal, "红方每个合法走法镜像过去都是黑方的合法走法");
        printf_check(maxDiff <= 1e-9, "镜像走法的搜索分数逐位相同 (颜色无关)");
    }
    chess.reset();
    chess.sideToMove = Stone::COLOR_RED;
    chess.refreshHash();
}

static void testSearchProfile()
{
    std::printf("\n========================================\n");
    std::printf("  [1] 搜索特征: 迭代加深 + 置换表 + 排序\n");
    std::printf("========================================\n");

    Chess chess;
    EVABAgent evab(chess, 48, 5, 0);
    evab.blend = 0.0f;                      /* 纯手工评估, 只看搜索本身 */

    /*
       ---- 完备 Markov 状态 (本轮从 DQNAB 推广) ----
       象棋是双人零和、完全信息、交替行动的 Markov Game; **裸棋盘 + 轮到谁不是 Markov
       状态** —— 三次重复判和 / 60 回合无吃子判和都依赖历史, 而它们决定终局。
       价值网的输入必须携带这些规则上下文, 否则「同一局面的第 2 次与第 3 次出现」是
       同一个输入而价值不同, V(s) 就不是 s 的函数。
       判据: 走 4 手可逆循环回到同一个局面 —— 棋子平面逐位相同, 规则上下文必须变。
    */
    {
        chess.reset();
        RL::Tensor s0(EVABAgent::STATE_DIM, 1);
        evab.encodeCanonical(Stone::COLOR_RED, s0);
        const int boardPlanes = EVABAgent::PLANE_HALFMOVE;   /* 14: 前面全是棋子平面 */
        const float rep0 = s0[(std::size_t)(EVABAgent::PLANE_REPEAT * EVABAgent::CELLS)];
        const float hm0  = s0[(std::size_t)(EVABAgent::PLANE_HALFMOVE * EVABAgent::CELLS)];

        const int from[4] = { 9 * 9 + 1, 0 * 9 + 1, 7 * 9 + 2, 2 * 9 + 2 };
        const int to[4]   = { 7 * 9 + 2, 2 * 9 + 2, 9 * 9 + 1, 0 * 9 + 1 };
        int played = 0;
        for (int k = 0; k < 4; k++) {
            const int turn = chess.sideToMove;
            std::vector<Step*> legal;
            chess.sample(turn, legal);
            Step *mv = nullptr;
            for (std::size_t i = 0; i < legal.size(); i++) {
                if (legal[i]->pos.x == from[k] / 9 && legal[i]->pos.y == from[k] % 9 &&
                    legal[i]->nextPos.x == to[k] / 9 && legal[i]->nextPos.y == to[k] % 9) {
                    mv = legal[i];
                    break;
                }
            }
            if (mv == nullptr) { Steps::instance().put(legal); break; }
            Step copy = *mv;
            Steps::instance().put(legal);
            double d = 0.0;
            chess.moveForward(&copy, d);
            played++;
        }
        RL::Tensor s1(EVABAgent::STATE_DIM, 1);
        evab.encodeCanonical(chess.sideToMove, s1);
        double boardDiff = 0.0;
        for (int p = 0; p < boardPlanes; p++) {
            for (int cell = 0; cell < EVABAgent::CELLS; cell++) {
                const std::size_t k = (std::size_t)(p * EVABAgent::CELLS + cell);
                boardDiff = std::max(boardDiff, std::fabs((double)s1[k] - (double)s0[k]));
            }
        }
        const float rep1 = s1[(std::size_t)(EVABAgent::PLANE_REPEAT * EVABAgent::CELLS)];
        const float hm1  = s1[(std::size_t)(EVABAgent::PLANE_HALFMOVE * EVABAgent::CELLS)];
        std::printf("  完备状态: %d 维 (14 棋子平面 + 3 规则上下文); 4 手循环后 "
                    "棋平面差 %.1e, 重复 %.3f -> %.3f, 无吃子 %.4f -> %.4f\n",
                    EVABAgent::STATE_DIM, boardDiff, (double)rep0, (double)rep1,
                    (double)hm0, (double)hm1);
        printf_check(played == 4, "走完 4 手可逆循环 (回到起始局面)");
        printf_check(boardDiff == 0.0, "循环之后棋子平面逐位相同 (确实是同一个局面)");
        printf_check(rep1 > rep0, "**规则上下文变了** —— 状态不再是裸棋盘");
        printf_check(hm1 > hm0, "无吃子计数进了状态 (60 回合判和的风险可见)");
        chess.reset();
    }

    const int depths[] = {2, 3, 4, 5};
    for (int d : depths) {
        chess.reset();
        evab.resetStats();
        auto t0 = std::chrono::steady_clock::now();
        Step best = evab.search(Stone::COLOR_BLACK, d, 0);
        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        const long long probes = evab.getTTProbes();
        const long long hits = evab.getTTHits();
        std::printf("  depth %d: %6lld ms  节点 %8lld  叶子评估 %8lld  置换表命中 %6.1f%%  "
                    "达到深度 %d  走法 (%d,%d)->(%d,%d)\n",
                    d, ms, evab.getNodes(), evab.getLeafEvals(),
                    probes > 0 ? 100.0*(double)hits/(double)probes : 0.0,
                    evab.getReachedDepth(),
                    best.pos.x, best.pos.y, best.nextPos.x, best.nextPos.y);
    }

    /*
       评估有**两条实现** (dense valueNet.forward 与只累加非零列的快路径) —— 这是
       最典型的一类静默缺陷: 分叉了也照常训练, 只是网络看到的是另一个局面。
       这里要求在随机权重上逐元素一致 (两条路径只差加法顺序, 容差 1e-6)。
    */
    {
        chess.reset();
        EVABAgent probe(chess, 48, 4, 0);
        const double d = probe.sparseDenseMaxDiff(16);
        std::printf("  评估快路径 vs dense 前向: 最大逐元素差 %.2e (16 个局面)\n", d);
        printf_check(d <= 1e-6, "评估快路径与 dense 前向逐元素一致 (<=1e-6)");
        chess.reset();
    }

    /*
       ---- 增量 Zobrist 哈希 (chess.cpp) ----
       它是搜索里用得最密的一条缓存: 置换表键 / isRepetition / pushHistory 都读它。
       写错不会报错 (只是 TT 命中错、重复局面漏判), 所以必须有断言:
         (a) 每次落子之后 hashCached() == computeHashFull();
         (b) 连走 40 手再逐手回退, 键回到起点值 (增量更新严格对称);
         (c) "直接改棋盘"的旧路径 (DQN/PG 的 warmup 快照-恢复) 之后仍然一致,
             而真正改坏时 refreshHash() 能拉回来。
    */
    {
        chess.reset();
        const unsigned long long h0 = chess.hashCached();
        printf_check(h0 == chess.computeHashFull(), "初始局面的增量键 == 全量重算");

        std::vector<Step> played;
        bool allMatch = true;
        for (int m = 0; m < 40; m++) {
            std::vector<Step*> legal;
            chess.sample(chess.sideToMove, legal);
            if (legal.empty()) { Steps::instance().put(legal); break; }
            Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
            Steps::instance().put(legal);
            double d = 0.0;
            chess.moveForward(&s, d);
            played.push_back(s);
            if (chess.hashCached() != chess.computeHashFull()) { allMatch = false; }
        }
        printf_check(allMatch, "40 手之内每步 moveForward 后的增量键都 == 全量重算");

        bool undoMatch = true;
        for (std::size_t i = played.size(); i > 0; i--) {
            double d = 0.0;
            chess.moveBack(&played[i - 1], d);
            if (chess.hashCached() != chess.computeHashFull()) { undoMatch = false; }
        }
        printf_check(undoMatch, "逐手 moveBack 之后的增量键都 == 全量重算");
        printf_check(chess.hashCached() == h0, "全部回退后键回到初始值 (增量更新对称)");

        /* (c) 模拟 DQN/PG warmup 的"直接改棋盘 + 原地恢复" */
        Stone *probeStone = chess.m_children[Stone::ID_RED + 1];
        const Pos savePos = probeStone->pos;
        const bool saveAlive = probeStone->alive;
        probeStone->pos = Pos(5, 4);            /* 直接挪, 不走 moveForward */
        chess.m_map[Pos(5, 4)] = probeStone;
        probeStone->pos = savePos;              /* 再原地恢复 (warmup 就是这么做的) */
        probeStone->alive = saveAlive;
        chess.m_map.clear();
        for (int i = 0; i < 32; i++) {
            Stone *s = chess.m_children[(std::size_t)i];
            if (s != nullptr && s->alive) { chess.m_map[s->pos] = s; }
        }
        printf_check(chess.hashCached() == chess.computeHashFull(),
                     "直接改棋盘再恢复 (warmup 口径) 之后增量键仍然一致");
        probeStone->pos = Pos(5, 4);
        chess.m_map[Pos(5, 4)] = probeStone;
        chess.refreshHash();
        printf_check(chess.hashCached() == chess.computeHashFull(),
                     "refreshHash() 能拉回被直接改坏的棋盘");
        probeStone->pos = savePos;
        chess.refreshHash();
        chess.reset();
    }

    /*
       ---- 静态搜索: 被将时不能 stand-pat ----
       局面与判据见 testQuiescenceInCheck() 的注释 (这里只跑断言, 不打印核对信息)。
    */
    testQuiescenceInCheck(chess, false);

    /* ---- 颜色无关性 (镜像对称): 见 testMirrorSymmetry() 的注释 ---- */
    testMirrorSymmetry(chess, false);

    /*
       ---- 自检面板的文字必须与本轮的实现一致 (界面是唯一的"人眼通道") ----
       这里钉三件最容易漂的事: ①报告仍在报"这不是棋力"的口径; ②评估走的是快路径
       而不是 dense; ③剪枝/延伸的开关与置换表的跨手复用状态确实被报出来了。
       自检报告有"只读、可重复"的契约 (aiagent.h), 所以这里只断言文字, 不跑搜索。
    */
    {
        chess.reset();
        EVABAgent report(chess, 48, 6, 0);
        report.blend = 0.0f;
        const std::string text = report.selfCheckReport();
        printf_check(text.find("不是棋力") != std::string::npos,
                     "自检报告写明'这不是棋力'的口径");
        printf_check(text.find("快路径") != std::string::npos,
                     "自检报告写明网络评估走的是快路径");
        printf_check(text.find("PVS=") != std::string::npos
                         && text.find("LMR=") != std::string::npos,
                     "自检报告列出 PVS/LMR/将军延伸/期望窗口的开关");
        printf_check(text.find("跨手复用") != std::string::npos,
                     "自检报告写明置换表是否跨手复用");
        printf_check(text == report.selfCheckReport(),
                     "自检报告可重复调用 (逐字节相同)");
        chess.reset();
        chess.sideToMove = Stone::COLOR_RED;
        chess.refreshHash();
    }
}

/* ============================================================
 *  4. 在线训练的**标签**：手工锚占多少，会影响网络离"深标签"多远吗
 *
 *  背景（本轮第 ④ 项）：网络的第一级是"模仿手工评估"（实测 |net−hand| ≈ 0.02），
 *  所以在线标签里那一半 hand 项**没有新信息** —— 它教的是"别离开你已经会的东西"；
 *  带深度信息的只有搜索根评分。默认已从 0.5/0.5 改成 0.25/0.75。
 *
 *  这里要回答两件事（同一批局面、同一份起始权重，只改这个权重）：
 *    ① |net − 深标签|（以手工评估为叶子的 depth-5 搜索）会不会更小 —— 也就是
 *        "网络有没有学到手写评估里没有的东西"；
 *    ② |net − hand| 会怎么变 —— 它是**现行门控**的判据，变大意味着"这一轮会被回滚"。
 *  于是同一张表就能看出"想学得更多"和"门控允许学多少"之间的张力。
 * ============================================================ */
static void measureGaps(EVABAgent &evab, Chess &chess, int samples,
                        double &handGap, double &deepGap)
{
    /* 固定种子的随机路径: 两臂量的必须是**同一批局面** (与全局 rand 无关) */
    std::mt19937 rng(777u);
    chess.reset();
    evab.refreshEvalFastPath();
    double hs = 0.0, ds = 0.0;
    int n = 0;
    for (int i = 0; i < samples; i++) {
        /* 先随机走 6 步 (第一轮) / 每轮再推进 2 步, 让局面分散一点 */
        const int plies = (i == 0) ? 6 : 2;
        bool ok = true;
        for (int k = 0; k < plies; k++) {
            std::vector<Step*> legal;
            chess.sample(chess.sideToMove, legal);
            if (legal.empty()) { Steps::instance().put(legal); ok = false; break; }
            Step s = *legal[(std::size_t)(rng() % legal.size())];
            Steps::instance().put(legal);
            double d = 0.0;
            chess.moveForward(&s, d);
        }
        if (!ok) { break; }
        const int turn = chess.sideToMove;
        const double keepBlend = evab.blend;
        evab.blend = 0.0f;
        evab.search(turn, 5, 0);                     /* 以手工评估为叶子的深标签 */
        const double deep = evab.getLastRootScore();
        const double hand = evab.evaluateLeaf(turn);
        evab.blend = 1.0f;
        const double net = evab.evaluateLeaf(turn);
        evab.blend = keepBlend;
        hs += std::fabs(net - hand);
        ds += std::fabs(net - deep);
        n++;
    }
    chess.reset();
    chess.sideToMove = Stone::COLOR_RED;
    chess.refreshHash();
    handGap = (n > 0) ? hs / n : 0.0;
    deepGap = (n > 0) ? ds / n : 0.0;
}

static void testOnlineLabels(Chess &chess, int rounds)
{
    std::printf("\n========================================\n");
    std::printf("  [4] 在线标签的手工锚权重: 0.50 vs 0.25\n");
    std::printf("========================================\n");
    const float weights[2] = { 0.50f, 0.25f };
    for (int a = 0; a < 2; a++) {
        std::srand(20261001);
        RL::Random::setSeed(20261001u);
        chess.reset();
        EVABAgent evab(chess, 48, 4, 0);
        evab.blend = 0.0f;
        evab.labelHandWeight = weights[a];
        evab.pretrainFromHandEval(300, 12, 32, 4);    /* 引导阶梯第 0 级: 先模仿 */

        double hand0 = 0.0, deep0 = 0.0, hand1 = 0.0, deep1 = 0.0;
        measureGaps(evab, chess, 12, hand0, deep0);

        int accepted = 0, rolled = 0;
        for (int r = 0; r < rounds; r++) {
            /* 每轮从"随机走 6 步"的局面出发, 与 GUI 的每手一探一致 */
            std::vector<Step> path;
            for (int k = 0; k < 6; k++) {
                std::vector<Step*> legal;
                chess.sample(chess.sideToMove, legal);
                if (legal.empty()) { Steps::instance().put(legal); break; }
                Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
                Steps::instance().put(legal);
                double d = 0.0;
                chess.moveForward(&s, d);
                path.push_back(s);
            }
            const bool ok = evab.exploreAndTrain(chess.sideToMove, 32);
            if (ok) { accepted++; } else { rolled++; }
            for (std::size_t i = path.size(); i > 0; i--) {
                double d = 0.0;
                chess.moveBack(&path[i - 1], d);
            }
            chess.refreshHash();
        }
        measureGaps(evab, chess, 12, hand1, deep1);

        std::printf("  labelHandWeight=%.2f: 接受 %2d / 回滚 %2d 轮 | "
                    "|net−hand| %.4f → %.4f | |net−深标签(d5)| %.4f → %.4f\n",
                    (double)weights[a], accepted, rolled, hand0, hand1, deep0, deep1);
    }
    chess.reset();
    chess.sideToMove = Stone::COLOR_RED;
    chess.refreshHash();
}

/* ============================================================
 *  1b. 成本扫描 (profile 模式)
 *
 *  为什么单独一个模式: 后面每一轮优化都要有"改动前后的**同一张表**" ——
 *  depth 2..5 在 blend = 0 / 0.3 / 1.0 下的 ms、节点数、叶子评估次数、TT 命中率,
 *  外加**单次叶子评估的 ns** (那是 blend>0 唯一的成本来源) 与手工评估的 ns。
 *
 *  不进默认流程: 它要跑几十秒(甚至几分钟), 而默认流程要能在 ctest 里跑完。
 *
 *  一个重要细节: 所有配置必须在**同一个局面**上搜索, 否则节点数不可比 ——
 *  所以先把棋盘随机走 10 步停在一个中局局面, 再逐个配置新建 agent 量。
 * ============================================================ */
static void randomPlies(Chess &chess, int plies)
{
    for (int i = 0; i < plies; i++) {
        std::vector<Step*> legal;
        chess.sample(chess.sideToMove, legal);
        if (legal.empty()) {
            Steps::instance().put(legal);
            break;
        }
        Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
        Steps::instance().put(legal);
        double d = 0.0;
        chess.moveForward(&s, d);
    }
}

/* 单次叶子评估的 ns: blend=0 (手工) / blend=1 dense / blend=1 快路径 各量一遍 */
static void measureLeafEvalNs(Chess &chess, double &handNs, double &denseNs,
                              double &sparseNs, double &maxDiff, int iters = 20000)
{
    EVABAgent evab(chess, 48, 4, 0);
    const int color = chess.sideToMove;
    volatile double acc = 0.0;

    evab.blend = 0.0f;                              /* 手工评估 */
    for (int i = 0; i < 2000; i++) { acc = acc + evab.evaluateLeaf(color); }  /* 预热 */
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) { acc = acc + evab.evaluateLeaf(color); }
    auto t1 = std::chrono::steady_clock::now();
    handNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters;

    evab.blend = 1.0f;                              /* 价值网络: dense forward */
    evab.useSparseEval = false;
    for (int i = 0; i < 2000; i++) { acc = acc + evab.evaluateLeaf(color); }
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) { acc = acc + evab.evaluateLeaf(color); }
    t1 = std::chrono::steady_clock::now();
    denseNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters;

    evab.useSparseEval = true;                      /* 价值网络: 快路径 */
    for (int i = 0; i < 2000; i++) { acc = acc + evab.evaluateLeaf(color); }
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) { acc = acc + evab.evaluateLeaf(color); }
    t1 = std::chrono::steady_clock::now();
    sparseNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters;
    (void)acc;

    maxDiff = evab.sparseDenseMaxDiff(24);
}

static void testCostProfile(Chess &chess, const std::vector<int> &depths,
                            const std::vector<float> &blends)
{
    std::printf("\n========================================\n");
    std::printf("  [P] 成本扫描: 同一中局局面, 深度 x blend\n");
    std::printf("========================================\n");

    /*
       固定种子: 这条扫描的全部意义是"改动前/改动后同一张表", 而局面与**网络初始权重**
       都必须逐次相同 —— RL::Random 的基种子默认 0 (= 由线程身份决定, 跨次运行随机),
       于是 blend>0 的节点数每次都不一样 (实测 depth4 能从 14k 到 33k)。
    */
    std::srand(20261001);
    RL::Random::setSeed(20261001u);
    chess.reset();
    randomPlies(chess, 10);
    const int color = chess.sideToMove;

    double handNs = 0.0, denseNs = 0.0, sparseNs = 0.0, maxDiff = 0.0;
    {
        /* 权重指纹: 用来确认"两次运行面对的是同一个网络" (否则 blend>0 的表不可比) */
        EVABAgent probe(chess, 48, 4, 0);
        RL::iFcLayer *fc0 = dynamic_cast<RL::iFcLayer *>(probe.valueNet[0]);
        std::printf("  权重指纹: w0=%.9f w1=%.9f b0=%.9f\n",
                    fc0 ? (double)fc0->w[0] : 0.0, fc0 ? (double)fc0->w[1] : 0.0,
                    fc0 ? (double)fc0->b[0] : 0.0);
    }
    measureLeafEvalNs(chess, handNs, denseNs, sparseNs, maxDiff);
    std::printf("  单次叶子评估: 手工 %.0f ns | 网络 dense %.0f ns (%.1fx) | "
                "网络快路径 %.0f ns (%.1fx, dense 的 %.2fx)\n",
                handNs, denseNs, handNs > 0.0 ? denseNs / handNs : 0.0,
                sparseNs, handNs > 0.0 ? sparseNs / handNs : 0.0,
                denseNs > 0.0 ? sparseNs / denseNs : 0.0);
    std::printf("  快路径 vs dense 前向: 最大逐元素差 = %.2e (24 个随机局面)\n",
                maxDiff);
    printf_check(maxDiff <= 1e-6, "评估快路径与 dense 前向逐元素一致 (<=1e-6)");

    /*
       搜索的另外两个"每个节点都要付"的成本, 也量出来 —— 不然下一轮优化就只能拍脑袋:
         * computeHash(): 全量重算 32 个棋子的 Zobrist 键 (TT 探测 + isRepetition
           + 每次 moveForward 里的 pushHistory 各算一次);
         * isRepetition(): 上面的哈希 + 扫 halfMoveClock 窗口的 history。
    */
    {
        const int iters = 20000;
        volatile unsigned long long sum = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) { sum = sum + chess.computeHash(); }
        auto t1 = std::chrono::steady_clock::now();
        const double hashNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        volatile int rep = 0;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) { rep = rep + (chess.isRepetition() ? 1 : 0); }
        t1 = std::chrono::steady_clock::now();
        const double repNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        volatile int chk = 0;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) {
            chk = chk + (chess.isInCheck(chess.sideToMove) ? 1 : 0);
        }
        t1 = std::chrono::steady_clock::now();
        const double chkNs = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
        std::printf("  computeHash %.0f ns/次 | isRepetition %.0f ns/次 (窗口 %d 条) | "
                    "isInCheck %.0f ns/次\n",
                    hashNs, repNs, chess.halfMoveClock, chkNs);
        (void)sum; (void)rep; (void)chk;
    }

    /* 两条评估路径各跑一遍完整的 深度 x blend 扫描 = 同一局面上的一次 A/B */
    const bool sparseFlags[2] = { false, true };
    const char *sparseNames[2] = { "dense (改动前的口径)", "快路径 (改动后)" };
    for (int s = 0; s < 2; s++) {
        std::printf("\n  --- 评估路径: %s ---\n", sparseNames[s]);
        std::printf("  %-6s %-4s %9s %10s %10s %9s %7s %8s\n",
                    "blend", "d", "ms", "nodes", "leafEvals", "ns/leaf", "TT%", "root");
        for (std::size_t b = 0; b < blends.size(); b++) {
            for (std::size_t k = 0; k < depths.size(); k++) {
                EVABAgent evab(chess, 48, depths[k], 0);
                evab.blend = blends[b];
                evab.useSparseEval = sparseFlags[s];
                auto t0 = std::chrono::steady_clock::now();
                Step best = evab.getBestMove(color);
                auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const long long leaves = evab.getLeafEvals();
                const long long probes = evab.getTTProbes();
                const long long hits = evab.getTTHits();
                std::printf("  %-6.2f %-4d %9.1f %10lld %10lld %9.0f %6.1f%% %8.3f\n",
                            (double)blends[b], depths[k], ms, evab.getNodes(), leaves,
                            leaves > 0 ? ms * 1e6 / (double)leaves : 0.0,
                            probes > 0 ? 100.0 * (double)hits / (double)probes : 0.0,
                            evab.getLastRootScore());
                (void)best;
            }
        }
    }
    chess.reset();
    std::printf("\n  (同一局面, 深度上限由构造参数给定, 不限时; ns/leaf 只在 blend>0 时有意义)\n");

    /*
       ---- 连续 10 手: 置换表跨手保留 vs 每手清空 ----
       这是"平表 + 跨手保留"的主要收益来源, 单次搜索量不出来: 对手的应手正是我们
       上一手搜过的子树。两臂从**同一局面**出发, 深度相同, 只差"每手是否清表"。
    */
    {
        const int moves = 10;
        const int depth = 4;
        struct Arm { bool clearPerMove; const char *name; } arms[2] = {
            { true,  "每手清空 (改动前的口径)" },
            { false, "跨手保留 (改动后)" },
        };
        std::printf("\n  --- 连续 %d 手 @ depth %d: 置换表跨手复用 ---\n", moves, depth);
        for (int a = 0; a < 2; a++) {
            std::srand(20261001);
            RL::Random::setSeed(20261001u);
            chess.reset();
            randomPlies(chess, 10);

            EVABAgent evab(chess, 48, depth, 0);
            evab.blend = 0.0f;
            evab.clearTTPerMove = arms[a].clearPerMove;

            double totalMs = 0.0;
            long long totalNodes = 0;
            long long probes = 0;
            long long hits = 0;
            int playedMoves = 0;
            for (int m = 0; m < moves; m++) {
                const int turn = chess.sideToMove;
                if (chess.getResult(turn) != Chess::RESULT_ONGOING) { break; }
                auto t0 = std::chrono::steady_clock::now();
                Step best = evab.getBestMove(turn);
                auto t1 = std::chrono::steady_clock::now();
                totalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
                totalNodes += evab.getNodes();
                probes += evab.getTTProbes();
                hits += evab.getTTHits();
                if (!best.valid) { break; }
                double d = 0.0;
                chess.moveForward(&best, d);
                playedMoves++;
            }
            std::printf("  %s: %2d 手, 合计 %7.1f ms (平均 %6.1f ms/手), 节点 %8lld, "
                        "TT 命中 %5.1f%%\n",
                        arms[a].name, playedMoves, totalMs,
                        playedMoves > 0 ? totalMs / playedMoves : 0.0, totalNodes,
                        probes > 0 ? 100.0 * (double)hits / (double)probes : 0.0);
        }
        chess.reset();
    }

    /*
       ---- 剪枝/延伸开关: 同一局面、同一深度, 逐个关掉 ----
       判据两件: ①节点数/耗时下降多少; ②**PVS / 期望窗口必须与关闭时选出同一个走法**
       (它们只是"先用窄窗口问一句", 不改变最终分数 —— 变了就是有 bug)。
    */
    {
        std::printf("\n  --- 剪枝/延伸开关 (同一局面, depth 5, blend=0) ---\n");
        struct Cfg { const char *name; bool pvs; bool lmr; bool ext; bool asp; } cfgs[7] = {
            { "全部开启 (改动后)", true,  true,  true,  false },
            { "PVS 关",            false, true,  true,  false },
            { "LMR 关",            true,  false, true,  false },
            { "将军延伸 关",        true,  true,  false, false },
            { "期望窗口 开 (默认关)", true,  true,  true,  true  },
            { "全部关闭 (改动前)",  false, false, false, false },
            { "全部关闭+期望窗口",  false, false, false, true  },
        };
        Step refMove;
        double refScore = 0.0;
        Step aspOnMove;
        double aspOnScore = 0.0;
        Step allOffMove;
        double allOffScore = 0.0;
        for (int c = 0; c < 7; c++) {
            std::srand(20261001);
            RL::Random::setSeed(20261001u);
            chess.reset();
            randomPlies(chess, 10);
            const int color = chess.sideToMove;

            EVABAgent evab(chess, 48, 5, 0);
            evab.blend = 0.0f;
            evab.usePVS = cfgs[c].pvs;
            evab.useLMR = cfgs[c].lmr;
            evab.useCheckExtension = cfgs[c].ext;
            evab.useAspiration = cfgs[c].asp;
            auto t0 = std::chrono::steady_clock::now();
            Step best = evab.getBestMove(color);
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  %-18s %8.1f ms  节点 %8lld  TT命中 %5.1f%%  根评分 %.3f  "
                        "走法 (%d,%d)->(%d,%d)  窗口重搜 %lld\n",
                        cfgs[c].name, ms, evab.getNodes(),
                        evab.getTTProbes() > 0
                            ? 100.0 * (double)evab.getTTHits() / (double)evab.getTTProbes()
                            : 0.0,
                        evab.getLastRootScore(), best.pos.x, best.pos.y,
                        best.nextPos.x, best.nextPos.y,
                        evab.getAspirationResearches());
            if (c == 0) {
                refMove = best;
                refScore = evab.getLastRootScore();
            } else if (c == 4) {
                aspOnMove = best;
                aspOnScore = evab.getLastRootScore();
            } else if (c == 5) {
                allOffMove = best;
                allOffScore = evab.getLastRootScore();
            }
        }
        chess.reset();
        /* 正确性判据: 窄窗口搜索不许改变根节点选出的走法 */
        const bool allSame = (refMove.id == allOffMove.id)
                             && (refMove.nextPos == allOffMove.nextPos);
        const bool aspSame = (refMove.id == aspOnMove.id)
                             && (refMove.nextPos == aspOnMove.nextPos);
        std::printf("  自检: PVS+LMR+延伸 开/关 走法%s (根评分 %.6f vs %.6f); "
                    "期望窗口 开/关 走法%s (根评分 %.6f vs %.6f)\n",
                    allSame ? "一致" : "**不一致**", refScore, allOffScore,
                    aspSame ? "一致" : "**不一致**", refScore, aspOnScore);
        printf_check(allSame, "开启 PVS+LMR+将军延伸 不改变根节点选出的走法");
        printf_check(aspSame, "开启期望窗口 不改变根节点选出的走法");
    }

    /*
       ---- 等时到达深度: blend>0 现在到底还吃不吃深度 ----
       这是第 ② 项优化的真正目的: 改动前 blend=0.3 的叶子评估贵 11 倍, 等时下会明显
       更浅。注意这不是**纯成本**读数: 换一套叶子评估会改变整棵树 (排序/剪枝都变),
       所以"到达深度"里混着"评估好坏"的成分; 纯成本读数是上面那张**固定深度**的表
       (depth 5 时 blend=0.3 是 1.4x)。这里回答的是实际操作问题:
       在同样的时间里, 敢不敢让网络参与评估。
    */
    {
        std::printf("\n  --- 等时到达深度 (同一局面, 预算 200 ms) ---\n");
        const float blends3[3] = { 0.0f, 0.3f, 1.0f };
        for (int b = 0; b < 3; b++) {
            std::srand(20261001);
            RL::Random::setSeed(20261001u);
            chess.reset();
            randomPlies(chess, 10);
            const int color = chess.sideToMove;
            EVABAgent evab(chess, 48, 12, 200);   /* 深度给大, 由时间控制 */
            evab.blend = blends3[b];
            auto t0 = std::chrono::steady_clock::now();
            Step best = evab.getBestMove(color);
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::printf("  blend %.2f: %7.1f ms  到达深度 %2d  节点 %8lld  叶子评估 %8lld\n",
                        (double)blends3[b], ms, evab.getReachedDepth(), evab.getNodes(),
                        evab.getLeafEvals());
            (void)best;
        }
        chess.reset();
    }
}

/* ============================================================
 *  2. 用一轮自对弈验证学习确实在收敛 (标签拟合误差下降)
 * ============================================================ */
static void testLearning(Chess &chess, int games, int playDepth, int labelDepth,
                         int maxMoves, int rounds)
{
    std::printf("\n========================================\n");
    std::printf("  [2] 价值网络训练: 模仿手工评估 -> TD-leaf 自举\n");
    std::printf("========================================\n");

    EVABAgent evab(chess, 48, playDepth, 0);
    evab.blend = 0.0f;                       /* 从"纯手工评估"这个已知基线出发 */

    /* --- 第 0 级: 模仿手工评估 (引导阶梯的第一级, 也是最重要的一级) --- */
    std::printf("\n  [0] 模仿手工评估 (随机局面 + 手工标签)\n");
    for (int e = 1; e <= 3; e++) {
        double err = evab.pretrainFromHandEval(600, 12, 32, 4);
        std::printf("    epoch %2d: 平均|net - hand| = %.4f\n", e, err);
    }
    {
        Chess probe;
        probe.reset();
        double sumAbs = 0.0;
        int n = 0;
        for (int m = 0; m < 60; m++) {
            std::vector<Step*> legal;
            probe.sample(Stone::COLOR_RED, legal);
            if (legal.empty()) {
                break;
            }
            Step s = *legal[(std::size_t)(std::rand() % (int)legal.size())];
            Steps::instance().put(legal);
            evab.blend = 1.0f;
            const double netV = evab.evaluateLeaf(Stone::COLOR_RED);
            evab.blend = 0.0f;
            const double handV = evab.evaluateLeaf(Stone::COLOR_RED);
            sumAbs += std::fabs(netV - handV);
            n++;
            double dummy = 0.0;
            probe.moveForward(&s, dummy);
        }
        std::printf("    模仿后平均 |net - hand| = %.4f (%d 个局面; 越小 = 越贴合手工评估)\n",
                    n > 0 ? sumAbs/n : 0.0, n);
    }

    /* --- 之后: TD-leaf 自对弈自举, blend 阶梯上升 --- */
    std::printf("\n  [1] TD-leaf 自对弈 (playDepth=%d, labelDepth=%d)\n",
                playDepth, labelDepth);
    for (int r = 0; r < rounds; r++) {
        auto t0 = std::chrono::steady_clock::now();
        double err = evab.trainSelfPlay(games, playDepth, labelDepth, maxMoves, false, 32);
        auto t1 = std::chrono::steady_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        float next = std::min(1.0f, evab.blend + 0.25f);
        std::printf("    round %2d: 平均|预测-标签| = %.4f   blend %.2f -> %.2f   (%lld ms)\n",
                    r + 1, err, (double)evab.blend, (double)next, ms);
        evab.blend = next;
    }
}

/* ============================================================
 *  3. 对抗: 先验证"blend=0 时就是更强的 ABAgent", 再看学习后的增益
 * ============================================================ */

/*
 * 接受门槛 (acceptance gate)。
 *
 * 这是引导阶梯缺了就危险的那一环: 训练目标是"拟合搜索出来的值", 而拟合得好
 * 不等于**下得好** —— 参数比样本多得多 (1260x48 = 60k 权重, 一轮只有几百个样本),
 * 很容易把评估带偏。实测里 blend 直接爬到 1.0 时对局成绩会崩 (0 胜 6 负)。
 *
 * 所以规则是: 新网络必须先在同一局面对阵"当前采用的配置"(blend=0, 即手工评估)
 * 不落下风, 才被采用。两个实例共享同一份网络权重 (Net 的拷贝是浅拷贝, 正好符合
 * 这里的用途), 只有 blend 不同 —— 于是这局对局衡量的纯粹是"这个网络值不值得用"。
 */
static bool acceptNet(Chess &chess, EVABAgent &trained, int games, int depth,
                      int maxMoves, int openingPlies)
{
    EVABAgent baseline(chess, 48, depth, 0);
    /*
       [2026-11 O9b] 原来是 `baseline.valueNet = trained.valueNet;` —— 那时 Net 的拷贝
       赋值是**浅拷贝** (共用同一批层对象), 本函数的用途恰好需要这一点。现在浅拷贝
       构造/赋值已 `= delete` (它害过两次: evagent 的回滚、dqnab 的备份都变成空操作),
       所以改成**显式**别名 `shareLayersFrom()` —— 语义与改动前逐位相同 (同一份权重),
       而"共用"这件事从"碰巧成立"变成"写在调用点上"。
    */
    baseline.valueNet.shareLayersFrom(trained.valueNet);      /* 同一份权重 */
    /*
       ⚠ 赋值网络之后必须刷新评估快路径: 快路径缓存的是**转置副本**, 它不会跟着
       valueNet 的赋值自己更新 (见 evagent.h 的 refreshEvalFastPath 注释)。
       漏这一步的症状是"两个实例其实用着两份不同时代的权重", 而且不报错。
    */
    baseline.refreshEvalFastPath();
    baseline.blend = 0.0f;                     /* 手工评估 = 当前采用的配置 */
    trained.blend = 1.0f;                      /* 候选: 完全由网络评估 */

    std::printf("\n  [接受门槛] 候选(blend=1) vs 现行(blend=0), %d 局\n", games);
    Score sc = matchVs(chess, &trained, &baseline, games, maxMoves, false, openingPlies);
    report("候选 vs 现行", sc);
    const int n = sc.win + sc.loss + sc.draw;
    const double rate = (n > 0) ? (sc.win + 0.5*sc.draw)/(double)n : 0.0;
    const bool ok = (rate >= 0.5);
    std::printf("  => %s (得分率 %.1f%%)\n", ok ? "接受新网络" : "拒绝新网络, 保留手工评估",
                rate*100.0);
    return ok;
}

static void testMatches(Chess &chess, int games, int depth, int maxMoves)
{
    /*
       随机开局步数: 前 6 步随机, 之后交给 agent。
       不做这一步的话, 开局几乎所有走法评分相同, 胜负由排序的随机性决定,
       测出来的是"谁的排序运气好", 不是"谁更强"。
    */
    const int OPENING = 6;

    std::printf("\n========================================\n");
    std::printf("  [3] 对抗测试 (每项 %d 局, 交替先后手, 前 %d 步随机开局)\n",
                games, OPENING);
    std::printf("========================================\n");

    /* --- 3a: blend=0, 只靠搜索 (置换表 + 迭代加深 + 排序) --- */
    {
        std::printf("\n  --- EVAB (blend=0, 纯手工评估) ---\n");
        EVABAgent evab(chess, 48, depth, 0);
        evab.blend = 0.0f;
        ABAgent ab(chess, depth);
        Score sc = matchVs(chess, &evab, &ab, games, maxMoves, false, OPENING);
        report("vs ABAgent (同深度)", sc);

        MCTS mcts(chess, 1.414f);
        Score sc2 = matchVs(chess, &evab, &mcts, games, maxMoves, false, OPENING);
        report("vs MCTS (600 次模拟)", sc2);
    }

    /* --- 3b: 等时对比: EVAB 限时, ABAgent 固定深度 ---
       EVAB 的搜索快得多 (深度 5 约 145 ms, ABAgent 同深度约 3.1 s), 所以"等深度"
       不是公平比较 —— 引擎之间正确的比法是**等时间**。 */
    {
        std::printf("\n  --- 等时对抗: EVAB(限时 %d ms) vs ABAgent(固定深度 %d) ---\n",
                    200, depth + 1);
        EVABAgent evab(chess, 48, 12, 200);   /* 深度上限给大, 由时间控制 */
        evab.blend = 0.0f;
        ABAgent ab(chess, depth + 1);
        Score sc = matchVs(chess, &evab, &ab, games, maxMoves, false, OPENING);
        report("vs ABAgent (深一层)", sc);
    }

    /* --- 3c: 训练后的网络评估 (先模仿手工评估, 再 TD-leaf), 经接受门槛 --- */
    {
        std::printf("\n  --- EVAB (训练 + 接受门槛) ---\n");
        EVABAgent evab(chess, 48, depth, 0);
        evab.blend = 0.0f;
        std::printf("  模仿手工评估...\n");
        double err = 0.0;
        for (int e = 0; e < 3; e++) {
            err = evab.pretrainFromHandEval(600, 12, 32, 4);
        }
        std::printf("    最后一个 batch 的 |net - hand| = %.4f\n", err);
        evab.blend = 1.0f;                     /* 模仿完成后先当作候选 */

        /* 只模仿手工评估的网络值不值得用? 让门槛说了算 */
        const bool acceptedAfterImitate = acceptNet(chess, evab, games, depth,
                                                    maxMoves, OPENING);
        if (!acceptedAfterImitate) {
            evab.blend = 0.0f;
            std::printf("  (两段训练都未通过门槛 -> 保留手工评估, 这是设计上允许的结果)\n");
        }
    }

    /* --- 3d: 与不搜索的 RL agent 对比 --- */
    {
        std::printf("\n  --- EVAB (blend=0) vs 不搜索的 RL agent ---\n");
        EVABAgent evab(chess, 48, depth, 0);
        evab.blend = 0.0f;

        DQNAgent dqn(chess, 64, 0.99f, 0.001f, 1.0f);
        Score sc = matchVs(chess, &evab, &dqn, games, maxMoves, false, OPENING);
        report("vs DQNAgent (未训练)", sc);

        PGEagent pg(chess, 64, 0.9f, 0.01f, 1.0f);
        Score sc2 = matchVs(chess, &evab, &pg, games, maxMoves, false, OPENING);
        report("vs PGEagent (未训练)", sc2);
    }
}

int main(int argc, char *argv[])
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("  SIMD: %s\n", RL::cpuinfo::describe().c_str());
    std::printf("========================================\n");
    std::printf("  中国象棋 - EVAB Agent (学会评估的 Alpha-Beta)\n");
    std::printf("========================================\n");
    std::srand((unsigned int)std::time(nullptr));

    Chess chess;

    /* 默认: 全部跑一遍, 且参数取得比较小, 便于快速看到结果 */
    int games = 6;
    int depth = 4;
    int maxMoves = 160;

    if (argc >= 2 && std::strcmp(argv[1], "symmetry") == 0) {
        /* 只跑镜像对称 (颜色无关性) 这一节, 带逐深度打印 */
        testMirrorSymmetry(chess, true);
        std::printf("\n  %d 项断言, %d 项失败\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (argc >= 2 && std::strcmp(argv[1], "labels") == 0) {
        /* 用法: test_evab labels [rounds] —— 在线标签的手工锚权重 0.5 vs 0.25 */
        const int rounds = (argc >= 3) ? std::atoi(argv[2]) : 12;
        testOnlineLabels(chess, rounds);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "matecheck") == 0) {
        /* 只跑"静态搜索被将不能 stand-pat"这一条, 带局面核对打印 (迭代用) */
        testQuiescenceInCheck(chess, true);
        std::printf("\n  %d 项断言, %d 项失败\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (argc >= 2 && std::strcmp(argv[1], "profile") == 0) {
        /* 用法: test_evab profile [maxDepth]
           深度 2..maxDepth (默认 5) x blend {0, 0.3, 1.0}, 同一中局局面。 */
        int maxD = (argc >= 3) ? std::atoi(argv[2]) : 5;
        if (maxD < 2) { maxD = 2; }
        if (maxD > 6) { maxD = 6; }
        std::vector<int> depths;
        for (int d = 2; d <= maxD; d++) { depths.push_back(d); }
        const std::vector<float> blends = { 0.0f, 0.3f, 1.0f };
        testCostProfile(chess, depths, blends);
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "train") == 0) {
        int g = (argc > 2) ? std::atoi(argv[2]) : 4;
        int pd = (argc > 3) ? std::atoi(argv[3]) : 3;
        int ld = (argc > 4) ? std::atoi(argv[4]) : 4;
        int mm = (argc > 5) ? std::atoi(argv[5]) : 120;
        int rd = (argc > 6) ? std::atoi(argv[6]) : 3;
        testLearning(chess, g, pd, ld, mm, rd);
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "match") == 0) {
        int n = (argc > 3) ? std::atoi(argv[3]) : 8;
        int d = (argc > 4) ? std::atoi(argv[4]) : 4;
        EVABAgent evab(chess, 48, d, 0);
        evab.blend = 0.0f;
        if (std::strcmp(argv[2], "ab") == 0) {
            ABAgent ab(chess, d);
            report("vs ABAgent", matchVs(chess, &evab, &ab, n, maxMoves, false));
        } else if (std::strcmp(argv[2], "mcts") == 0) {
            MCTS mcts(chess, 1.414f);
            report("vs MCTS", matchVs(chess, &evab, &mcts, n, maxMoves, false));
        } else if (std::strcmp(argv[2], "dqn") == 0) {
            DQNAgent dqn(chess, 64, 0.99f, 0.001f, 1.0f);
            report("vs DQNAgent", matchVs(chess, &evab, &dqn, n, maxMoves, false));
        } else if (std::strcmp(argv[2], "pg") == 0) {
            PGEagent pg(chess, 64, 0.9f, 0.01f, 1.0f);
            report("vs PGEagent", matchVs(chess, &evab, &pg, n, maxMoves, false));
        } else {
            std::printf("unknown opponent: %s\n", argv[2]);
            return 2;
        }
        return 0;
    }

    std::printf("\n  参数: %d 局/项, 深度 %d, 单局最多 %d 步\n", games, depth, maxMoves);

    testSearchProfile();
    testLearning(chess, 4, 3, 4, 100, 3);
    testMatches(chess, games, depth, maxMoves);

    std::printf("\n========================================\n");
    std::printf("  EVAB Agent 测试完成! %d 项断言, %d 项失败\n", g_checks, g_failed);
    std::printf("========================================\n");
    return g_failed == 0 ? 0 : 1;
}
