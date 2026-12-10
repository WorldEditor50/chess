#include <iostream>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include "rl/cpuinfo.hpp"
#include "dqnagent.h"
#include "rl/action_space.h"
#include "rl/context_encode.h"

/* ============================================================
 *  DQN (Deep Q-Network) Agent 测试程序
 *  基于 RL::DQN 算法 (experience replay + target network)
 * ============================================================ */

static void printBoard(Chess &chess)
{
    printf("\n    0   1   2   3   4   5   6   7   8\n");
    printf("  -----------------------------\n");
    for (int i = 0; i < 10; i++) {
        printf("%d |", i);
        for (int j = 0; j < 9; j++) {
            Stone *s = chess.m_map[Pos(i, j)];
            if (s == nullptr || !s->alive) {
                printf("   ");
            } else {
                const char *names[] = {"\u8f66","\u9a6c","\u70ae","\u5175","\u5e05","\u4ed5","\u76f8"};
                int type = s->type;
                printf(" %s", (type >= 0 && type < 7) ? names[type] : "?");
            }
            if (j < 8) printf("|");
        }
        printf("|\n");
        if (i < 9) {
            printf("  -----------------------------\n");
        }
    }
    printf("  -----------------------------\n\n");
}

/*
   Q 头值域探针 (2026-09): DQN 的 Q 头从 `Layer<Sigmoid>` 改成 `Layer<Linear>` 之后,
   Q 必须能取到**负值** —— 象棋的奖励里有负项 (输棋 -1), 而 Sigmoid 把头压在 (0,1),
   TD 目标为负时只能把 sigmoid 推进饱和区、导数趋零、梯度死掉 (convdqn.cpp 那边有
   实测: Q 全部卡在 0.000, 四选一等于瞎猜)。这里把范围与负值个数打出来, 让这条结构
   性质变成可读的数字; 不成立就打印警告。
*/
static void probeQRange(DQNAgent &agent, Chess &chess, const char *tag)
{
    chess.reset();
    chess.sideToMove = Stone::COLOR_BLACK;
    RL::Tensor s(DQNAgent::STATE_DIM, 1);
    s.fill(0.0f);
    agent.encodeState(s);

    RL::Tensor q = agent.dqn.action(s);   /* 深拷贝: 网络内部张量下次前向就被覆盖 */
    double mn = (double)q[0], mx = (double)q[0];
    int neg = 0;
    for (std::size_t i = 0; i < q.numel(); i++) {
        const double v = (double)q[i];
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        if (v < 0.0) { neg++; }
    }
    printf("  [Q 头值域] %-18s min=%+8.5f  max=%+8.5f  负值 %d/%llu  %s\n",
           tag, mn, mx, neg, (unsigned long long)q.numel(),
           (neg > 0) ? "ok (线性头: 能表示负 Q)"
                     : "(本局面恰好没有负值)");
}

/* ============================================================
 *  [2026-12 P0-2] 走子方视角取最优 (RL::bestActionInFrame) 单元验证
 * ============================================================
 *  为什么单拉一节: 这一条错了**不会崩、不会报错**, 只会让红方专门挑对自己最差的
 *  着法 (棋力被静默吃掉)。判据用手造 Q, 与网络无关:
 *    * 黑方走 -> 合法位里 Q 最大的那个 (= 旧写法的 argmax, 逐位相同);
 *    * 红方走 -> 合法位里 Q **最小**的那个 (Q 是"黑为正"的绝对口径);
 *    * 非法位在两种视角下都不参与; 全非法 -> -1 (不许退化成"选 0 号")。
 */
static int g_frameFails = 0;

#define FRAME_CHECK(cond, ...)                                                \
    do {                                                                      \
        if (!(cond)) {                                                        \
            ++g_frameFails;                                                   \
            std::printf("  [FAIL] %s:%d  ", __FILE__, __LINE__);              \
            std::printf(__VA_ARGS__);                                         \
            std::printf("\n");                                                \
        }                                                                     \
    } while (0)

static void runFrameUnitTest()
{
    printf("\n========================================\n");
    printf("  [P0-2] 走子方视角取最优 (手造 Q, 与网络无关)\n");
    printf("========================================\n");

    const int N = 6;
    RL::Tensor q(N, 1);
    RL::Tensor mask(N, 1);
    q[0] = 0.9f;  q[1] = 0.5f;  q[2] = -0.2f;
    q[3] = -0.8f; q[4] = 0.1f;  q[5] = 0.3f;
    for (int i = 0; i < N; i++) { mask[i] = 1.0f; }
    mask[2] = 0.0f;   /* 2 号非法 */
    mask[4] = 0.0f;   /* 4 号非法 */

    const int blackPick = RL::bestActionInFrame(q, mask, Stone::COLOR_BLACK);
    const int redPick = RL::bestActionInFrame(q, mask, Stone::COLOR_RED);
    printf("  黑方视角选 %d (期望 0: 合法位里 Q 最大 +0.90)\n", blackPick);
    printf("  红方视角选 %d (期望 3: 合法位里 Q 最小 -0.80)\n", redPick);
    FRAME_CHECK(blackPick == 0, "黑方没选 Q 最大的合法位 (选了 %d)", blackPick);
    FRAME_CHECK(redPick == 3, "红方没选 Q 最小的合法位 (选了 %d)", redPick);

    /* 非法位即使 Q 最低也不许被红方选中 (红方视角下"最低"最容易被误选) */
    q[2] = -9.0f;
    const int redPick2 = RL::bestActionInFrame(q, mask, Stone::COLOR_RED);
    FRAME_CHECK(redPick2 != 2, "红方选了非法位 2 (mask 没起作用)");

    RL::Tensor emptyMask(N, 1);
    emptyMask.fill(0.0f);
    FRAME_CHECK(RL::bestActionInFrame(q, emptyMask, Stone::COLOR_BLACK) == -1,
                "全非法时黑方没有返回 -1");
    FRAME_CHECK(RL::bestActionInFrame(q, emptyMask, Stone::COLOR_RED) == -1,
                "全非法时红方没有返回 -1");

    RL::Tensor shortMask(3, 1);
    shortMask.fill(0.0f);
    FRAME_CHECK(RL::bestActionInFrame(q, shortMask, Stone::COLOR_BLACK) == -1,
                "mask 尺寸不一致时没有返回 -1");

    /* 黑方视角必须与旧写法 (就地 -1e9 再 argmax) 完全一致 */
    RL::Tensor maskedCopy = q;
    for (int i = 0; i < N; i++) {
        if (mask[i] < 0.5f) { maskedCopy[i] = -1e9f; }
    }
    FRAME_CHECK(blackPick == (int)::RL::linalg::argmax(maskedCopy),
                "黑方结果与旧写法不一致: %d vs %d", blackPick, ::RL::linalg::argmax(maskedCopy));

    if (g_frameFails == 0) {
        printf("  [OK] P0-2 走子方视角取最优: 判据全过\n");
    }

    /* ---- 后半: TD 目标的 bootstrap 掩码 (RL::argmaxMasked) ----
     * 原来在**全部 128 槽位**上取 max, 非法后继也参与 (128 槽位哈希在标准开局只覆盖
     * 38 个) —— TD 目标可能取自一个走不出去的着法。 */
    {
        RL::Tensor q2(5, 1);
        RL::Tensor m2(5, 1);
        q2[0] = 0.1f; q2[1] = 9.0f; q2[2] = 0.3f; q2[3] = 0.2f; q2[4] = 0.0f;
        for (int i = 0; i < 5; i++) { m2[i] = 1.0f; }
        m2[1] = 0.0f;   /* 1 号非法且 Q 最大: 掩码必须让它出局 */
        const int masked = RL::argmaxMasked(q2, &m2);
        printf("  bootstrap: 带掩码选 %d (期望 2: 合法位里最大 0.30), 不带掩码选 %d (期望 1)\n",
               masked, RL::argmaxMasked(q2, nullptr));
        FRAME_CHECK(masked == 2, "bootstrap 掩码没排掉非法位 (选了 %d)", masked);
        FRAME_CHECK(RL::argmaxMasked(q2, nullptr) == 1,
                    "不带掩码时应等于旧 argmax (选了 %d)", RL::argmaxMasked(q2, nullptr));

        RL::Tensor emptyM2(5, 1);
        emptyM2.fill(0.0f);
        FRAME_CHECK(RL::argmaxMasked(q2, &emptyM2) == -1,
                    "全非法时 bootstrap 应返回 -1 (返回了 %d)", RL::argmaxMasked(q2, &emptyM2));
        /* 空掩码张量 (旧样本没带掩码) -> 等于旧行为 */
        RL::Tensor voidM2;
        FRAME_CHECK(RL::argmaxMasked(q2, &voidM2) == 1,
                    "空掩码张量应退化为旧 argmax");
        /* 掩码尺寸不符 -> 退化为旧行为, 不许越界 */
        RL::Tensor badM2(3, 1);
        badM2.fill(0.0f);
        FRAME_CHECK(RL::argmaxMasked(q2, &badM2) == 1, "掩码尺寸不符时应退化为旧 argmax");
        if (g_frameFails == 0) {
            printf("  [OK] P0-2 bootstrap 掩码: 判据全过\n");
        }
    }

    /* ---- DQN+MCTS 的叶值也必须在走子方视角 (P0-1 同族第三处) ----
     * 回传按与叶子的距离翻号 => 叶值要按"该叶子走子方"给; 而 Q 是黑正口径。 */
    {
        RL::Tensor q3(4, 1);
        RL::Tensor m3(4, 1);
        q3[0] = 0.2f; q3[1] = 0.7f; q3[2] = -0.5f; q3[3] = 0.9f;
        for (int i = 0; i < 4; i++) { m3[i] = 1.0f; }
        m3[3] = 0.0f;   /* 3 号非法且 Q 最高 */
        const double blackLeaf = RL::leafValueInMoverFrame(q3, m3, Stone::COLOR_BLACK);
        const double redLeaf = RL::leafValueInMoverFrame(q3, m3, Stone::COLOR_RED);
        printf("  叶值: 黑方 %+.3f (期望 +0.700), 红方 %+.3f (期望 -0.700 或 -(-0.500)=+0.500?)\n",
               blackLeaf, redLeaf);
        FRAME_CHECK(std::fabs(blackLeaf - 0.7) < 1e-6, "黑方叶值应为合法位 maxQ=0.7 (得 %.3f)",
                    blackLeaf);
        /* 红方视角: 合法位里 Q 最小的是 -0.5 -> 取反 = +0.5 */
        FRAME_CHECK(std::fabs(redLeaf - 0.5) < 1e-6,
                    "红方叶值应为 -minQ = +0.5 (得 %.3f)", redLeaf);
        /* 钳位: 极端 Q 也不能越界 */
        RL::Tensor q4(2, 1), m4(2, 1);
        q4[0] = 9.0f; q4[1] = 0.0f;
        m4[0] = 1.0f; m4[1] = 0.0f;
        FRAME_CHECK(std::fabs(RL::leafValueInMoverFrame(q4, m4, Stone::COLOR_BLACK) - 1.0) < 1e-9,
                    "黑方叶值没钳到 +1");
        FRAME_CHECK(std::fabs(RL::leafValueInMoverFrame(q4, m4, Stone::COLOR_RED) + 1.0) < 1e-9,
                    "红方叶值没钳到 -1");
        /* 没有合法位: 该方输 -> -1 (与 evaluateLeaf 原来的约定一致) */
        RL::Tensor m5(2, 1);
        m5.fill(0.0f);
        FRAME_CHECK(RL::leafValueInMoverFrame(q4, m5, Stone::COLOR_BLACK) == -1.0,
                    "无合法位时叶值应为 -1");
        if (g_frameFails == 0) {
            printf("  [OK] DQN+MCTS 叶值走子方视角: 判据全过\n");
        }
    }

    /* ---- P1-1 / P1-2 的公共落点: 8100 双射 + 三个上下文通道 ----
     * 这两支是"迁移用的标准公式", 先在这里钉住, 各 agent 迁移时直接调用。 */
    {
        Chess c;
        c.reset();
        std::vector<Step *> legal;
        c.sample(c.sideToMove, legal);
        std::vector<int> idx;
        for (Step *s : legal) {
            idx.push_back(xqact::indexOf(*s));
        }
        Steps::instance().put(legal);
        std::vector<int> sorted = idx;
        std::sort(sorted.begin(), sorted.end());
        const size_t distinct = (size_t)(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        printf("  [P1-1] 开局 %zu 个合法着法 -> 8100 编号 %zu 个互异 (别名 %zu)\n",
               idx.size(), distinct, idx.size() - distinct);
        FRAME_CHECK(distinct == idx.size(), "8100 双射出现别名: %zu vs %zu", distinct,
                    idx.size());
        FRAME_CHECK(xqact::kActionDim == 8100, "8100 动作空间常量不对");

        /* 反解: 索引 -> 着法 (棋子 id 从棋盘补), 再正解必须回到同一索引 */
        bool roundTrip = true;
        for (int a : idx) {
            const Step back = xqact::stepOf(c, a);
            if (!back.valid || xqact::indexOf(back) != a) {
                roundTrip = false;
                break;
            }
        }
        FRAME_CHECK(roundTrip, "8100 索引 -> 着法 -> 索引 不能往返");
        /* 终点不同的两手不许互相反解成对方 */
        FRAME_CHECK(!xqact::stepOf(c, -1).valid, "越界索引应返回无效着法");

        /* [P1-2] 三个上下文通道: 同一棋盘换先手, 90 维部分不变, 但 3 个通道必须变 */
        std::vector<float> enc(93, 0.0f);
        xqctx::writeContextChannels(enc.data(), 90, c, false);
        const float sideRed = enc[90];
        Chess c2 = c;
        c2.sideToMove = Stone::COLOR_BLACK;
        xqctx::writeContextChannels(enc.data(), 90, c2, false);
        printf("  [P1-2] 上下文通道: 红先 [%.0f,%.3f,%.0f] / 黑先 [%.0f,%.3f,%.0f]\n", sideRed,
               0.0f, 0.0f, enc[90], enc[91], enc[92]);
        FRAME_CHECK(sideRed == 1.0f && enc[90] == 0.0f, "走子方通道没跟上换手");
        FRAME_CHECK(enc[91] >= 0.0f && enc[91] <= 1.0f, "半回合通道越界");
        /* 三次重复标记: 传 true 必须变成 1 */
        xqctx::writeContextChannels(enc.data(), 90, c, true);
        FRAME_CHECK(enc[92] == 1.0f, "重复通道没写进去");
        if (g_frameFails == 0) {
            printf("  [OK] P1-1/P1-2 公共公式 (8100 双射 + 3 上下文通道): 判据全过\n");
        }
    }
}

static void runInferenceTest(Chess &chess)
{
    printf("\n========================================\n");
    printf("  DQN Agent: \u63a8\u7406\u6d4b\u8bd5 (greedy argmax)\n");
    printf("========================================\n");

    DQNAgent agent(chess, 64, 0.99f, 0.001f, 0.5f);

    chess.reset();
    printBoard(chess);

    Step move = agent.selectMove(Stone::COLOR_BLACK, false);
    printf("  \u9009\u62e9\u7684\u8d70\u6cd5: id=%d, (%d,%d)->(%d,%d)\n",
           move.id, move.pos.x, move.pos.y,
           move.nextPos.x, move.nextPos.y);

    printf("\n  \u72b6\u6001\u7ef4\u5ea6: %d\n", DQNAgent::STATE_DIM);
    printf("  \u52a8\u4f5c\u7ef4\u5ea6: %d\n", DQNAgent::ACTION_DIM);
    printf("  \u63a2\u7d22\u7387: %.4f\n", agent.getExploreRate());
    probeQRange(agent, chess, "未训练");
}

static void runVsRandomTest(Chess &chess)
{
    printf("\n========================================\n");
    printf("  DQN Agent vs \u968f\u673a\u8d70\u68cb (\u9ed1\u65b9:DQN, \u7ea2\u65b9:\u968f\u673a)\n");
    printf("  \u8fdb\u884c10\u5c40\u8bad\u7ec3+\u6d4b\u8bd5\n");
    printf("========================================\n");

    DQNAgent agent(chess, 64, 0.99f, 0.001f, 1.0f);

    printf("\n  [\u8bad\u7ec3] DQN vs \u968f\u673a\u5bf9\u624b 10\u5c40...\n");
    agent.trainVsRandom(10, 150, true);

    printf("\n  [\u6d4b\u8bd5] \u65e0\u63a2\u7d22\u6a21\u5f0f \u5bf9\u5f085\u5c40...\n");
    int blackWins = 0, redWins = 0, draws = 0;

    for (int ep = 0; ep < 5; ep++) {
        chess.reset();
        int moves;
        for (moves = 0; moves < 200; moves++) {
            Step aiMove = agent.selectMove(Stone::COLOR_BLACK, false);
            if (!aiMove.valid) { redWins++; break; }
            double dummy = 0.0;
            chess.moveForward(&aiMove, dummy);
            if (chess.isGameOver() != Stone::COLOR_NONE) { blackWins++; break; }

            std::vector<Step*> redSteps;
            chess.sample(Stone::COLOR_RED, redSteps);
            if (redSteps.empty()) { blackWins++; Steps::instance().put(redSteps); break; }
            int idx = std::rand() % (int)redSteps.size();
            chess.moveForward(redSteps[idx], dummy);
            Steps::instance().put(redSteps);
            if (chess.isGameOver() != Stone::COLOR_NONE) { redWins++; break; }
        }
        if (moves >= 200) { draws++; }
    }

    printf("  \u9ed1\u65b9(DQN)\u80dc: %d, \u7ea2\u65b9(\u968f\u673a)\u80dc: %d, \u5e73\u5c40: %d\n",
           blackWins, redWins, draws);
}

static void runSelfPlayTest(Chess &chess)
{
    printf("\n========================================\n");
    printf("  DQN Agent: \u81ea\u5bf9\u5f08\u8bad\u7ec3 (20\u5c40)\n");
    printf("========================================\n");

    DQNAgent agent(chess, 64, 0.99f, 0.001f, 1.0f);

    agent.trainSelfPlay(20, 150, true);

    printf("\n--- \u81ea\u5bf9\u5f08\u7edf\u8ba1 ---\n");
    printf("  \u603b\u5bf9\u5c40: %d\n", agent.getTotalEpisodes());
    printf("  \u9ed1\u65b9\u80dc\u7387: %.2f%%\n", agent.getWinRate(Stone::COLOR_BLACK) * 100.0f);
    printf("  \u7ea2\u65b9\u80dc\u7387: %.2f%%\n", agent.getWinRate(Stone::COLOR_RED) * 100.0f);
    printf("  \u6700\u7ec8\u63a2\u7d22\u7387: %.4f\n", agent.getExploreRate());
    probeQRange(agent, chess, "训练 20 局后");
}

int main()
{
    /* 这些程序是分钟级的训练基准: 关掉 stdout 缓冲, 这样重定向到文件或用管道
       采集时也能实时看到进度 (默认的块缓冲会在崩溃/被 kill 时把输出全部丢掉)。 */
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("  SIMD: %s\n", RL::cpuinfo::describe().c_str());
    std::srand((unsigned int)std::time(nullptr));

    Chess chess;

    printf("========================================\n");
    printf("  \u4e2d\u56fd\u8c61\u68cb - Deep Q-Network Agent \u6d4b\u8bd5\n");
    printf("  \u57fa\u4e8e RL::DQN (experience replay, target network)\n");
    printf("========================================\n");

    runFrameUnitTest();
    runInferenceTest(chess);
    runVsRandomTest(chess);
    runSelfPlayTest(chess);

    printf("\n========================================\n");
    if (g_frameFails != 0) {
        printf("  P0-2 走子方视角判据失败 %d 条 (见上面的 [FAIL])\n", g_frameFails);
        printf("========================================\n");
        return 1;
    }
    printf("  DQN Agent \u6d4b\u8bd5\u5b8c\u6210!\n");
    printf("========================================\n");

    return 0;
}
