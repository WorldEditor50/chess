/*
 * chessboard_match.cpp —— **两个 agent 互相对打 (arena)** (2026-11 结构优化 · 阶段 1 / P2)
 *
 * 从 `chessboard.cpp` 搬出来的: `MatchStats` 的三种输出 (实时行 / 每场汇总 / 每局明细) /
 * typeForTurn / **一局** (playMatchGame) / **一场的每局循环** (bgMatchGameSeries)。
 *
 * ⚠ `matchAgents` 本身**留在 chessboard.cpp**, 不在这里 —— 它 setup 里挂着 4 个 RAII
 *   守卫 (FrozenGuard / PlayDivertGuard / AutoBcGuard / BgResumeGuard), 必须在它自己的
 *   栈帧里析构: 搬进别的函数会**当场释放**, 冻结对手 / 权重改道 / 自动 BC 会立刻失效,
 *   而界面上看不出来 (那正是"对弈期间不落盘"这条口径的实现方式)。它调 bgMatchGameSeries
 *   走 chessboard.h 里的声明。
 *
 * 本 TU **不**负责: 决策 (chessboard_think.cpp) / 棋局状态机 (chessboard_gameflow.cpp) /
 *                  渲染 / 诊断。
 * 依赖:        chessboard.h + chessboard_internal.hpp + 各 agent 的完整类型
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "bcagent.hpp"
#include "rl/bc_auto.hpp"
#include "rl/diag.h"
#include "rl/mixed_opponents.hpp"
#include "rl/sparse_moe.hpp"
#include "rl/weightio.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <chrono>
#include <cmath>
#include <vector>


/*
 * captureLine - "该吃的时候吃了吗" 的一行读数 (2026-09, O1)
 *
 * 为什么单独一个函数: 它要出现在**三处** (实时比分行 / 每局明细 / 整场汇总), 三处各写
 * 一份格式化迟早会漂 —— 本工程已经有过"同一个量在屏幕与导出文件里不一致"的事故。
 *
 * 两个刻意的选择:
 *   * 分母为 0 时说"无机会", **不印 0.0%**: "一次吃子机会都没遇到"与"有机会一次都没吃"
 *     是两件完全不同的事, 混成一个 0% 会把后者的严重性稀释掉 (前者只是这局没碰面);
 *   * 同时印 **分子/分母** 与百分比: 只印百分比时, 5% 背后的 "2/40" 与 "20/400"
 *     在读数上是两回事, 而后者才说明"样本够多, 结论可信"。
 */
QString ChessBoard::MatchStats::captureLine() const
{
    auto one = [](const QString &who, int chosen, int avail) -> QString {
        if (avail <= 0) {
            return QStringLiteral("%1 无机会").arg(who);
        }
        return QStringLiteral("%1 %2/%3=%4%")
            .arg(who)
            .arg(chosen)
            .arg(avail)
            .arg(100.0 * (double)chosen / (double)avail, 0, 'f', 1);
    };
    return QStringLiteral("该吃时吃到: ")
           + one(QStringLiteral("A"), capChosenA, capAvailA) + QStringLiteral("  ")
           + one(QStringLiteral("B"), capChosenB, capAvailB);
}

QString ChessBoard::MatchStats::summary() const
{
    QString s = QStringLiteral("%1 %2 : %3 %4")
                    .arg(agentA).arg(winA).arg(winB).arg(agentB);
    if (draws > 0) {
        s += QStringLiteral(" (和 %1)").arg(draws);
    }
    s += QStringLiteral("  共 %1 局 / %2 手").arg(games).arg(plies);
    if (agentErrors > 0) {
        s += QStringLiteral("  [%1 次无效走法已兜底]").arg(agentErrors);
    }
    if (aborted) {
        s += QStringLiteral("  [已中止]");
    }
    /*
       [O1] 把"该吃的时候吃了吗"放进**比分那一行**: 这一行是用户在对弈过程中与结束时
       都会看到的位置, 而吃子与否正是他报告的那个现象。A/B 的指代由 detail() 的
       "参赛方"一段给出 (与比分行 "%1 : %3" 同一套 A/B 约定)。
    */
    if (capAvailA > 0 || capAvailB > 0) {
        s += QStringLiteral("  |  ") + captureLine();
    }
    return s;
}

QString ChessBoard::MatchStats::detail() const
{
    QString d = summary();
    d += QStringLiteral("\n\n参赛方:\n  A = %1\n  B = %2").arg(agentA, agentB);
    /*
       ---- 这一场到底学不学 (P0-a 对弈模式) ----
       必须写在报告里: 在它之前, "比分"与"训练"是混在一起的 —— 双方都在学, 于是
       "A 赢了 B" 既可能因为 A 变强、也可能因为 B 变弱。用户读到的却只是一行比分。
       这里把模式**直接印出来**, 于是读数自带前提, 不再需要读者自己去悟。
    */
    /*
       [2026-10 第四轮] **混合对手池: 按对手分组的比分** (用户口径: "增加 B 方混合 agent")
       ────────────────────────────────────────────────────────────────
       为什么必须有这一段: 池子出场的那一方**每局换对手**, 所以上面那行总分是
       "对一堆不同强度对手的**混合**比分" —— 单独看它归因不了 (输了不知道输给谁)。
       这里按抽中的对手分组给出 胜/负/和, 并说明池子出场了几局 (与 Σgames 对账)。
    */
    if (!poolStats.empty()) {
        d += QStringLiteral("\n混合对手池: 出场 %1 局 (逐对手):").arg(poolGames);
        for (std::size_t i = 0; i < poolStats.size(); i++) {
            const PoolStat &ps = poolStats[i];
            /* 以**池子那一方**为视角报 胜/负/和, 免得读者再去换算 A/B */
            d += QStringLiteral("\n  %1: %2 局  %3 胜 / %4 负 / %5 和")
                     .arg(ps.name).arg(ps.games).arg(ps.wins).arg(ps.losses).arg(ps.draws);
        }
        d += QStringLiteral("\n  ⚠ 总分是**混合**比分 (每局对手不同); 要下结论请看逐对手那一行");
    }
    d += QStringLiteral("\n对弈模式: %1").arg(modeName);
    /*
       ---- B 方到底冻住了什么 (P0-b 收尾) ----
       "这一场学不学"与"这一场的权重会不会变"是**两件事**, 而比分只在前者被写清时
       才有解释力。这一行把后者也印出来: 报告里说"冻结"时, 读者必须能知道冻的是
       "B 那一手不学习"还是"B 的权重逐字节不变" —— 两者对结论的支持强度完全不同。
    */
    if (!frozenNote.isEmpty()) {
        d += QStringLiteral("\nB 方冻结口径: %1").arg(frozenNote);
    }
    if (frozenToSnapshot) {
        d += QStringLiteral("\n  B 方用开场快照走了 %1 手").arg(frozenDecisions);
    }
    if (frozenAuditDone) {
        d += QStringLiteral("\n  逐字节审计: %1")
                 .arg(frozenWeightsUnchanged
                          ? QStringLiteral("B 方的权重与开场快照**逐字节相同**")
                          : QStringLiteral("!! B 方的权重与开场快照**不同** (冻结是假的)"));
    }
    if (bgRoundsSkippedByMode > 0) {
        d += QStringLiteral("\n  后台训练: 本模式下跳过了 %1 轮 (不写主 agent 权重)")
                 .arg(bgRoundsSkippedByMode);
    }
    /*
       ---- [2026-10-16 用户口径] 连败自动克隆的本场记录 ----
       必须印: "没触发"与"触发过且已还原"在比分上长得一模一样, 而前者说明这一场
       输得还不算惨、后者说明本场**中途换过老师** —— 逐局明细里那几行 [BC-AUTO]
       只是流水, 这里给的是结论行。
    */
    if (autoBcEngages > 0) {
        d += QStringLiteral("\n  连败自动克隆: 本场触发 %1 次 (首次触发时已连败 %2 局; "
                            "老师 = AB 深度 4, 胜一局或本场结束时还原)")
                 .arg(autoBcEngages).arg(autoBcStreakAtEngage);
    }
    if (!learnsSomething) {
        d += QStringLiteral("\n  注: 本场**不能**当作棋力结论 —— 只有固定参照物 +"
                            " 对照口径下的比分才可归因 (见 chinesechess/docs/agents_design.md §10.3"
                            " 与 bench_anchor 的锚点对局)");
    }
    d += QStringLiteral("\n\n每局明细 (每局交换先后手):\n");
    d += log;
    if (plies > 0) {
        const double avg = double(totalThinkMs) / double(plies);
        d += QStringLiteral("\n思考耗时: 累计 %1 s, 平均 %2 ms/手, 单步最长 %3 ms")
                 .arg(totalThinkMs / 1000.0, 0, 'f', 1)
                 .arg(avg, 0, 'f', 0)
                 .arg(maxThinkMs);
    }
    return d;
}

ChessBoard::AgentType ChessBoard::typeForTurn(int turn, AgentType redType,
                                              AgentType blackType) const
{
    return (turn == Stone::COLOR_RED) ? redType : blackType;
}

/* 打一局: 红方 redType, 黑方 blackType。返回 Chess::RESULT_*, 被中止则返回 ONGOING */
int ChessBoard::playMatchGame(AgentType redType, AgentType blackType, bool aIsRed,
                              MatchStats &st, double &rewardRed, double &rewardBlack,
                              double &rewardA, double &rewardB)
{
    rewardRed = 0.0;
    rewardBlack = 0.0;
    rewardA = 0.0;
    rewardB = 0.0;
    /*
       [2026-10] 价值评估: 本局的 (V, mover) 采样从**空**开始。
       放在函数头而不是"第一次采样时清": 上一局如果是**被中止**的 (matchAgents 里那条
       break), 它的残留会被这一局接着用 —— 而那些样本对应的 z 谁也说不清。
    */
    m_valueGameV.clear();
    m_valueGameSampleIdx.clear();
    m_valueGameStep.clear();
    m_valueGameStepMover.clear();
    /*
      红/黑 -> A/B 的换算只写一次 (以前 matchAgents 里又算了一遍, 两处规则必须永远
      一致, 否则"逐局明细里的奖励"和"曲线上的点"会对不上)。被中止时也要同步一次,
      所以包成 lambda, 每个出口都调。
    */
    auto syncAB = [&]() {
        rewardA = aIsRed ? rewardRed : rewardBlack;
        rewardB = aIsRed ? rewardBlack : rewardRed;
    };
    /*
       本局"A 方是不是执红" —— 每局都要重写 (matchAgents 每局交换先后手),
       决策路径靠它把"这一手替谁下"换算成 SideRole (见下面 setSideRole 那一处)。
    */
    m_matchAIsRed = aIsRed;
    /*
       ---- ④ 两本账 (本次改动新增) ----
       `rewardRed/rewardBlack` 从此是"**曲线口径**的即时累计": 哪一方有学习口径就用
       学习口径, 没有就用引擎口径 (见下面每手的取值)。另外两对本地的账只用于
         * 本局的 RewardAccounting (断言/自检要能同时看到两个口径);
         * 曲线口径的**选择** (learnOk* 一旦为真就一直用学习口径)。
       `movesRed/movesBlack` 是"每步代价"那一项的乘数, 断言里的换算关系要用到它。
    */
    double engineRed = 0.0, engineBlack = 0.0;
    double learnRed = 0.0, learnBlack = 0.0;
    int movesRed = 0, movesBlack = 0;
    bool learnOkRed = false, learnOkBlack = false;
    {
        QMutexLocker locker(&mutex);
        chess.reset();
    }
    int turn = Stone::COLOR_RED;
    int moves = 0;
    int ret = Chess::RESULT_DRAW;

    while (moves < m_maxPliesPerGame) {
        if (m_matchAbort.load()) {
            syncAB();
            return Chess::RESULT_ONGOING;
        }
        m_selfPlayMoveNo = moves + 1;

        {
            QMutexLocker locker(&mutex);
            const int r = chess.getResult(turn);
            if (r != Chess::RESULT_ONGOING) {
                ret = r;
                break;
            }
        }

        const AgentType who = typeForTurn(turn, redType, blackType);
        /*
           ---- 告诉决策路径"这一手在替谁下" (P0-a/P0-b 对弈模式) ----
           A 方 = 学习者 (待评估/待训练那一方), B 方 = 冻结的对手。
           决策路径只看到一个 AgentType, 分不出它是 A 还是 B (同一个类型可能两边都在用),
           所以这个角色必须由对局循环来填。
        */
        setSideRole(((turn == Stone::COLOR_RED) == aIsRed) ? SIDE_LEARNER : SIDE_FROZEN);
        /*
           ---- [P1] 顺手把"这一手的对手是哪个类型"也填上 ----
           探索的对手参数要用它 (preTrainThenDecide 只知道自己替谁决策, 而对手是**另一边**)。
           这里是唯一知道"A/B 与红黑怎么对应"的地方 —— 在别处按 m_agentType 猜会猜错:
           对弈里 m_agentType 是界面上选中的那个, 与场上这手是谁毫无关系。
        */
        m_rolloutOpponentType = (who == redType) ? blackType : redType;
        auto t0 = std::chrono::steady_clock::now();
        Step step = aiThinkForAgent(turn, who);
        auto t1 = std::chrono::steady_clock::now();
        const long long ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        st.totalThinkMs += ms;
        if (ms > st.maxThinkMs) {
            st.maxThinkMs = ms;
        }
        st.plies++;
        /* 让界面的"AI思考时间"标签逐手跳动 */
        emit aiThinkFinished(ms);

        /* 无合法走法 (将杀 / 困毙) */
        if (!step.valid) {
            /*
               先分清"真的无棋可走"和"agent 返回了一个无效走法"。
               后者不是将杀 —— 以前直接把 !step.valid 当成"走棋方被将死", 于是一个
               抽风的 agent 会让对局在没走过任何一步的情况下被判负 (界面上就是
               "棋子没动, 我却输了")。这里用第一个合法走法兜底, 并把次数记下来。
            */
            std::vector<Step *> legal;
            {
                QMutexLocker locker(&mutex);
                chess.sample(turn, legal);
                if (!legal.empty()) {
                    /*
                       这个分支正常永远不该进。真进来了说明某个 agent 的搜索返回了
                       无效走法 —— 那是个 bug, 但**不能让它决定胜负**: 用第一个合法
                       走法兜底, 并把次数记进 MatchStats (显示在比分行里)。
                    */
                    std::fprintf(stderr,
                                 "[arena] agent(%d) 返回无效走法 (第 %d 局第 %d 手): "
                                 "valid=%d id=%d pos=(%d,%d)->(%d,%d), "
                                 "仍有 %zu 个合法走法, 已兜底\n",
                                 (int)who, st.games + 1, moves + 1,
                                 (int)step.valid, step.id,
                                 step.pos.x, step.pos.y, step.nextPos.x, step.nextPos.y,
                                 legal.size());
                    step = *legal[0];
                    st.agentErrors++;
                }
            }
            Steps::instance().put(legal);
        }

        if (!step.valid) {
            /* 确实没有合法走法 -> 走棋方被将杀 / 困毙 */
            ret = (turn == Stone::COLOR_RED) ? Chess::RESULT_BLACK_WIN
                                             : Chess::RESULT_RED_WIN;
            break;
        }

        /*
           ---- [2026-10 用户口径] 对局中行为克隆: **学生走一手** -> 一条样本 ----
           判据与上一版不同 (这是本轮的口径改动): 老师不再由对手充当, 而是**下拉框**选的
           那一档 AB, 所以这里判的是"**走这一手的这一方是不是能做 BC 的学生**" ——
           对手是谁 (AB / 别的 agent / 人) 完全不参与判定。
           三个条件缺一不可 (与 bcSampleForHumanTurn 那三个逐条对齐):
             * 下拉框不是"关" (老师深度 > 0);
             * 模式是**训练对局** —— 评估/只对弈声称"权重不变", 而 BC 是学习;
             * 走这一手的 agent 有 BC 路径 (PPO 两支 / SAC 三支)。
           判定放在棋盘锁**外面** (只读几个 atomic/常量), 位置样本在锁内拷, 干活在锁外 ——
           锁的顺序因此只有一种 (棋盘 -> agent), 与 getAgentSelfCheck / 下面那段
           终局值同步 (envLock) 完全一致。
        */
        const bool bcOn = (m_bcTeacherDepth.load() > 0) && (m_matchMode.load() == MATCH_TRAIN)
                          && bcSupported(who);
        const AgentType bcStudent = who;
        Chess bcPos;
        /* 走这一手的是哪一方 (BC 样本的 color 必须是它, 而不能读下面已经被翻过的 turn) */
        int bcMover = Stone::COLOR_NONE;
        /*
           ---- [2026-10] 价值评估: 这一手的 V(s) 探针 ----
           同一个时序要求 (必须在 moveForward 之前取局面), 但它服务的是另一件事:
           BC 要的是"学生这一手"当监督样本, 而价值评估要的是"agent 在**这个局面**上
           把价值估成了多少", 局末再与真实胜负对照 (EV/校准)。
           只在**走这一手的 agent 有标量 V 头**时采 (PPO 两支); 代价是一次 critic 前向。
        */
        const bool valueProbeOn = valueProbeOfSupported(who);
        Chess vPos;
        int vMover = Stone::COLOR_NONE;
        /*
           本手之前的**引擎口径**累计奖励 —— 用来求"这一手的引擎口径即时奖励"。
           ⚠ 必须用引擎口径 (engineRed/engineBlack), **不是** rewardRed/rewardBlack:
           后者是"有学习口径就用学习口径、否则回退引擎口径"的两本账, 与 AB/MCTS 对弈时
           一局之内会混两种口径 (材质 ×0.1 与 ×1), 于是折扣回报被对手那本账主导, V 与它
           反着走 ⇒ 曲线上读到负值 (用户报的"与 MCTS 对弈数值小于 0")。
           引擎口径对每一手都有定义、且与 agent 类型无关 ⇒ 不再混口径。
        */
        const double rewBeforeEngRed = engineRed;
        const double rewBeforeEngBlack = engineBlack;
        /*
           这一手的走子方: **必须在棋盘锁之前取** —— 锁内 `turn` 会被翻到下一手
           (下面那段"sideToMove 必须跟着 turn 走"), 锁后再读就是下一手的走子方了。
        */
        const int valueMoverNow = turn;

        {
            QMutexLocker locker(&mutex);
            double totalReward = 0;
            /* 走这一步的是 turn 方, moveForward 之前先记下来 */
            const int mover = turn;
            /*
               ---- 对局中行为克隆: 把"学生这一手"的原局面拷一份 ----
               必须在 moveForward **之前**: 此刻棋盘还是这一步的原局面, 而"轮到走棋的
               就是学生" —— 这正是那条样本的定义 (学生的局面 + 老师在该局面上的着法)。
               与下面的吃子读数、学习口径即时奖励是同一个时序要求, 三处必须在同一刻取。
            */
            if (bcOn) {
                bcPos = chess;
                bcMover = turn;
            }
            /* 价值探针的局面副本 (同一个"落子之前"的时刻) */
            if (valueProbeOn) {
                vPos = chess;
                vMover = turn;
            }
            /*
               ================================================================
               [O1, 2026-09] 吃子行为: "该吃的时候吃了吗"
               ================================================================
               位置与下面那条学习口径即时奖励**同一个时序要求**: 必须在 moveForward
               之前 —— 此刻棋盘还没动, 于是 `chess.sample()` 给出的就是这一手的**完整**
               合法集, 而 `step` 就是真正要走出的那一手 (无效走法已在上面兜底替换过)。
               两件事因此严格对应同一个局面, 这就是这个读数全部准确性的来源。

               代价: 每手多一次走法生成 (~40 手)。相对一次 agent 决策 (ms 到 s 级)
               可以忽略, 而它换来的是界面上**唯一**能回答"吃子无动于衷"的数
               (奖励曲线不是合适的仪器 —— 见 MatchStats 里那段与 docs 的说明)。

               累计**直接写进 st**、不存本局局部量: 本函数有一条"被中止就 early return"
               的路径, 用局部量 + 函数末尾累加的话, 被中止的那一局会被漏掉。
               归属用 `aIsRed` 换算成 A/B, 与奖励记账、胜负记账同一处规则。
            */
            {
                std::vector<Step *> legalCap;
                chess.sample(turn, legalCap);
                bool capAvail = false;
                for (std::size_t li = 0; li < legalCap.size(); li++) {
                    if (legalCap[li]->nextId != Stone::ID_NONE) {
                        capAvail = true;
                        break;
                    }
                }
                Steps::instance().put(legalCap);
                const bool capChosen = (step.nextId != Stone::ID_NONE);
                const bool moverIsA = ((turn == Stone::COLOR_RED) == aIsRed);
                if (capAvail) {
                    (moverIsA ? st.capAvailA : st.capAvailB)++;
                }
                if (capChosen) {
                    (moverIsA ? st.capChosenA : st.capChosenB)++;
                    /* 材质**原值**, 不含将 (吃将必然是终局, value_jiang=1000 会顶爆这个数) */
                    if (step.nextId >= 0 && step.nextId < 32
                        && chess.stones[step.nextId] != nullptr
                        && chess.stones[step.nextId]->type != Stone::TYPE_JIANG) {
                        (moverIsA ? st.matGainedA : st.matGainedB)
                            += chess.stones[step.nextId]->value;
                    }
                }
            }
            /*
               ---- ④ 学习口径的即时奖励: **必须在 moveForward 之前算** ----
               `computeReward` 要按 `s.nextId` 去读被吃子的 value, 而 moveForward 会把
               它置成 alive=false (见 stone.h 的 stepReward 注释)。这是本改动唯一一处
               顺序敏感的地方, 放错位置的表现是"吃子奖励恒为 0" —— 曲线看起来正常,
               只是永远只有每步代价。
            */
            const double learnNow = learningStepRewardOrNaN(who, step, mover);
            chess.moveForward(&step, totalReward);
            /*
               环境奖励记账。`Chess::moveForward` 的 totalReward 是**黑方视角**的记账
               (吃红子 +value, 吃黑子 −value), 而 RL agent 学的是"走子方视角"的奖励
               (与 SACAZAgent::computeReward、终局 ±1 同一套约定), 所以这里换算过去。
               换算公式: 黑方视角 == −(红方视角), 于是
                 红方走: 走子方收益 = −totalReward
                 黑方走: 走子方收益 = +totalReward
               (实测探针: 红炮吃黑马 totalReward = −0.30, 即红方收益 +0.30。)
            */
            const double moverReward =
                (mover == Stone::COLOR_RED) ? -totalReward : totalReward;
            /* 两本账都记 (见 RewardAccounting 的说明): 引擎口径恒记; 学习口径在 agent
               给了数的时候记 —— 纯搜索 agent (Alpha-Beta / MCTS) 没有学习口径, 它的曲线
               就继续用引擎口径, 只是界面上会**标注**出来。 */
            if (mover == Stone::COLOR_RED) {
                engineRed += moverReward;
                movesRed++;
                if (std::isfinite(learnNow)) {
                    learnRed += learnNow;
                    learnOkRed = true;
                }
            } else {
                engineBlack += moverReward;
                movesBlack++;
                if (std::isfinite(learnNow)) {
                    learnBlack += learnNow;
                    learnOkBlack = true;
                }
            }
            /*
               曲线取哪一本账: 有学习口径就用学习口径 (本次改动的**目的**), 否则回退引擎
               口径。学习口径一旦拿到过值 (learnOk*), 本局就一直用它 —— 不能逐手在两个
               口径之间跳 (那会把曲线变成一条量纲来回变的折线)。
            */
            rewardRed = learnOkRed ? learnRed : engineRed;
            rewardBlack = learnOkBlack ? learnBlack : engineBlack;
            /* A/B 的归属由 aIsRed 换算, 这里只管红黑 */
            /* sideToMove 必须跟着 turn 走, 否则下一手 getResult 会看错方 */
            turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            chess.sideToMove = turn;
        }
        /*
           ---- [2026-10 用户口径] 对局中行为克隆: 学生这一手 -> 一条样本 -> 一次 actor 更新 ----
           放在棋盘锁**外面**、下一手决策**之前**: 那一刻没有别的 agent 在工作, 所以
           只短暂持 agent 锁; 一次更新在 MLP 骨干上是毫秒级, 相对一步决策 (0.3~8 s)
           可以忽略。老师那一手由 bcOnStudentMove 在**局面副本**上现场搜 (深度取自下拉框)。
        */
        if (bcOn) {
            bcOnStudentMove(bcStudent, bcPos, bcMover);
        }
        /*
           ---- [2026-10] 价值评估: 采这一手的 V(s) ----
           与 BC 一样在棋盘锁**外面**做 (只短暂持 agent 锁): 探针会临时换 agent 的棋盘
           副本再还原, 所以必须在锁内 (m_agentMutex 保护常驻实例的全部读写)。
           采不到就跳过 —— 不支持的 agent (SAC 是 Q 不是 V) / 实例还没建 / NaN 都不算错。

           ⚠ 即时奖励要**每一手都记** (不只采到 V 的那些): z 是"该手之后的折扣回报",
             求和要从这一手走到局末, 中间对手那些手一样要计入 (漏掉它们, z 就不是回报)。
        */
        {
            const double stepEngRed = engineRed - rewBeforeEngRed;
            const double stepEngBlack = engineBlack - rewBeforeEngBlack;
            m_valueGameStep.push_back((valueMoverNow == Stone::COLOR_RED) ? stepEngRed
                                                                         : stepEngBlack);
            m_valueGameStepMover.push_back(valueMoverNow);
        }
        if (valueProbeOn) {
            double v = 0.0;
            bool got = false;
            {
                std::lock_guard<std::mutex> agentLock(m_agentMutex);
                got = valueProbeOf(who, vPos, vMover, v);
            }
            if (got) {
                m_valueGameV.push_back(v);
                m_valueGameSampleIdx.push_back((int)m_valueGameStep.size() - 1);
            }
        }
        /*
            每手报一次"本局累计"奖励进度 (锁外 emit: 信号是队列投递到 GUI 线程的,
            持锁期间碰 Qt 的元对象系统没必要)。
            一局几百手、十几分钟, 只在局末报一次的话, 整局过程中奖励曲线一动不动 ——
            用户反馈"对弈时奖励曲线没有更新"就是这个原因。
        */
        syncAB();
        emit matchRewardProgress(m_matchGameNo.load(), moves + 1, rewardA, rewardB);
        moves++;
    }

    /*
       ---- 终局值 (④ 之后按**口径**取, 不再一律 ±1) ----
       学习口径的 agent 走它自己的 `terminalReward()`: SAC 塑形开着 (rewardShape=2) 时
       那是 ±(1 + 败方剩余材质/3.5)。**必须**问 agent 要, 不能在界面这侧照抄一份公式 ——
       抄一份就等于"界面上显示的游戏"与"它真正学的游戏"是两个 (见 sacazagent.h 的
       rewardShape 说明: 三个终局出口只允许有一个来源)。
       引擎口径 (Alpha-Beta / MCTS / EVAB) 仍然是 ±1, 和棋 0。
    */
    if (learnOkRed || learnOkBlack) {
        /*
           同步 env 到**终局局面**再取终局值: SAC 的 terminalReward 在塑形开着时要数
           "败方还剩多少材质", 而 env 此刻停在最后一手**之前** (它只在每手决策前 sync
           一次)。不同步的话它数的是上一手, 曲线上的终局值会比它真正学到的少一个子。
        */
        std::lock_guard<std::mutex> envLock(m_agentMutex);
        env = chess;
    }
    double termRed = 0.0, termBlack = 0.0;
    if (learnOkRed) {
        const double t = learningTerminalRewardOrNaN(redType, ret, Stone::COLOR_RED);
        termRed = std::isfinite(t) ? t : outcomeForMover(ret, Stone::COLOR_RED);
    } else {
        termRed = outcomeForMover(ret, Stone::COLOR_RED);
    }
    if (learnOkBlack) {
        const double t = learningTerminalRewardOrNaN(blackType, ret, Stone::COLOR_BLACK);
        termBlack = std::isfinite(t) ? t : outcomeForMover(ret, Stone::COLOR_BLACK);
    } else {
        termBlack = outcomeForMover(ret, Stone::COLOR_BLACK);
    }
    rewardRed += termRed;
    rewardBlack += termBlack;
    /* 局末这一点也换算进去, 于是出参就是"本局最终值" */
    syncAB();

    /* ---- ④ 记下本局的两种口径账 (断言/自检用, 见 RewardAccounting) ---- */
    m_lastReward.clear();
    m_lastReward.engineImmediateA = aIsRed ? engineRed : engineBlack;
    m_lastReward.engineImmediateB = aIsRed ? engineBlack : engineRed;
    m_lastReward.learnImmediateA = aIsRed ? learnRed : learnBlack;
    m_lastReward.learnImmediateB = aIsRed ? learnBlack : learnRed;
    m_lastReward.learnTerminalA = aIsRed ? termRed : termBlack;
    m_lastReward.learnTerminalB = aIsRed ? termBlack : termRed;
    m_lastReward.engineTerminalA = aIsRed ? outcomeForMover(ret, Stone::COLOR_RED)
                                          : outcomeForMover(ret, Stone::COLOR_BLACK);
    m_lastReward.engineTerminalB = aIsRed ? outcomeForMover(ret, Stone::COLOR_BLACK)
                                          : outcomeForMover(ret, Stone::COLOR_RED);
    m_lastReward.movesA = aIsRed ? movesRed : movesBlack;
    m_lastReward.movesB = aIsRed ? movesBlack : movesRed;
    m_lastReward.learnCaliperA = aIsRed ? learnOkRed : learnOkBlack;
    m_lastReward.learnCaliperB = aIsRed ? learnOkBlack : learnOkRed;

    /*
       达到步数上限: 原来 selfPlay 按 evaluate() 判胜 (score == 0 也返回红胜),
       于是"平局"分支永远不可达。现在直接判和棋 —— 中国象棋的自然限着本来就是和棋。
    */
    return ret;
}

/* ============================================================================
 *  [2026-11 结构优化 · 阶段 0.5] 一场对弈的**每局循环** (声明见 chessboard.h)
 * ============================================================================
 *  搬自 matchAgents 中间的 `for (int g = 0; g < games; ++g)` (247 行)。
 *  ⚠ matchAgents 的 setup 部分**没有搬**: 里面挂着 4 个 RAII 守卫
 *    (FrozenGuard / PlayDivertGuard / AutoBcGuard / BgResumeGuard), 它们必须在
 *    那个函数的栈帧里析构 —— 搬进 helper 会当场释放, 冻结/改道/自动 BC 全会立刻失效。
 *  ⚠ 参数名与 setup 里的局部变量同名 ⇒ 循环体一个字符都没改 (缩进也没动)。
 * ============================================================================
 */
void ChessBoard::bgMatchGameSeries(int games, AgentType typeA, AgentType typeB, bool usePool,
                                                    const std::vector<RL::MixedPool::Entry> &pool,
                                                    MatchStats &st)
{
    for (int g = 0; g < games; ++g) {
        if (m_matchAbort.load()) {
            st.aborted = true;
            break;
        }
        m_matchGameNo = g + 1;

        /* 每局交换先后手: 偶数局 A 执红, 奇数局 B 执红 */
        const bool aIsRed = (g % 2 == 0);
        AgentType redType = aIsRed ? typeA : typeB;
        AgentType blackType = aIsRed ? typeB : typeA;
        /*
           ================================================================
           [2026-10 第四轮] **混合对手池** (用户口径: "增加 B 方混合 agent")
           ================================================================
           这一方如果是 AGENT_MIXED_POOL, 那么**本局**先抽一个真 agent, 抽中谁就由谁下完
           这一局 (整局固定 —— 每手换对手不是"混合对局", 而且那样连"这一局输给谁"都说不清)。
           抽签走 RL::MixedPool::sampleIndex (与**训练侧**的陪练池同源, 见
           rl/mixed_opponents.hpp), 随机数取同一颗 RL::Random ⇒ 同一 seed 可复现。

           ⚠ 三条必须一起做的记账 (缺一条这场比分的口径就不成立):
             1. 抽中的落点写回 redType/blackType ⇒ 其余对局机制 (决策路径/快照/奖励/
                模式闸门) 一行都不用改, 它看到的是一支正常的 agent;
             2. **逐对手分组**: 把这一局的胜负记到抽中那一支名下 (st.poolStats) ——
                一场里每局换对手时, 总分是"对一堆不同强度的混合比分", 只有分组之后
                才能归因;
             3. st.poolGames 累计"池子出场的局数", 与 Σgames 对账。

           ⚠ **两边都选池子**是允许的, 但必须**各自独立抽一次**: 只抽一次、只替换 A 方的话,
           B 方会带着 `AGENT_MIXED_POOL` 走进决策 switch, 而那里**没有这一档** (它不是一个
           真 agent), 结局是"每手退化成第一个合法走法"这种**看着有比分**的假对局。
           两边都抽时, 逐对手那一栏的名字带 A/B 前缀 —— 否则同名对手会把两方(互为对手)
           的胜负混进同一行, 归因又丢了。
           ================================================================
        */
        struct PoolDraw {
            int row = -1;        /* 本局在 st.poolStats 里的那一行 (-1 = 这一方没用池子) */
            int onSideA = 0;     /* 抽中的对手这一局在 A(1)/B(0) */
            bool used = false;
        };
        PoolDraw drawA, drawB;
        if (usePool) {
            const bool bothPools = (typeA == AGENT_MIXED_POOL) && (typeB == AGENT_MIXED_POOL);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            for (int slotSide = 0; slotSide < 2; ++slotSide) {   /* 0 = A 方, 1 = B 方 */
                const bool sideIsPool = (slotSide == 0) ? (typeA == AGENT_MIXED_POOL)
                                                        : (typeB == AGENT_MIXED_POOL);
                if (!sideIsPool) { continue; }
                PoolDraw &draw = (slotSide == 0) ? drawA : drawB;
                const int slot = RL::MixedPool::sampleIndex(pool, uni(RL::Random::engine));
                if (slot < 0) { continue; }      /* 空池: 这一方这一局不抽 (正常不会发生) */
                const RL::MixedPool::Entry &e = pool[(std::size_t)slot];
                /*
                   深度 -> 界面上那一档 AB。**不许**写 `AGENT_AB_L1 + (abDepth - 1)`:
                   界面枚举里 AB 只有 L1/L2/L3, 深度 4 是主"Alpha-Beta"档, 而
                   `AGENT_AB_L1 + 3` == 16 == AGENT_SACAZ_MOE_MLP (见
                   rl/mixed_opponents.hpp 的 matchAbLevelOfDepth)。
                */
                AgentType sampled = AGENT_ALPHABETA;
                if (e.abDepth > 0) {
                    const int level = RL::MixedPool::matchAbLevelOfDepth(e.abDepth);
                    if (level < 0) {
                        /* 界面上没有这一档: 报警 + 用主 AB 档兜底 (不静默取近似) */
                        qWarning() << "[混合对手池] 池子里的" << QString::fromStdString(e.name)
                                   << "深度" << e.abDepth
                                   << "在界面上没有对应档位, 已按主 Alpha-Beta 档出场";
                    } else if (level > 0) {
                        sampled = (AgentType)((int)AGENT_AB_L1 + (level - 1));
                    }
                } else {
                    sampled = AGENT_MCTS;
                }
                /* 抽中的落点写回红/黑: A 方执红时替换 redType, 否则替换 blackType */
                if (slotSide == 0) { if (aIsRed) { redType = sampled; } else { blackType = sampled; } }
                else               { if (aIsRed) { blackType = sampled; } else { redType = sampled; } }
                /* 逐对手的槽位: 名字相同的对手复用一行 (池子里的名字是稳定的) */
                const QString rowName = bothPools
                    ? QStringLiteral("%1: %2")
                          .arg(slotSide == 0 ? QStringLiteral("A 方") : QStringLiteral("B 方"))
                          .arg(QString::fromStdString(e.name))
                    : QString::fromStdString(e.name);
                int row = -1;
                for (std::size_t i = 0; i < st.poolStats.size(); i++) {
                    if (st.poolStats[i].name == rowName) { row = (int)i; break; }
                }
                if (row < 0) {
                    MatchStats::PoolStat ps;
                    ps.name = rowName;
                    st.poolStats.push_back(ps);
                    row = (int)st.poolStats.size() - 1;
                }
                st.poolStats[(std::size_t)row].games++;
                draw.row = row;
                draw.onSideA = (slotSide == 0) ? 1 : 0;
                draw.used = true;
                st.poolGames++;      /* 池子"出场"的局数: 两边都是池子时这一局算 2 */
            }
        }
        double rewardRed = 0.0;
        double rewardBlack = 0.0;
        double rewardA = 0.0;
        double rewardB = 0.0;
        /*
           [O1] 本局的吃子行为 = 打完这一局之后 st 里那两个累计量的**差**。
           为什么要取差而不是让 playMatchGame 多返回几个出参: 出参已经有 4 个了, 再加
           4 个会让签名难以阅读; 而"累计量的差"是现成的、且**天然覆盖被中止的局**
           (playMatchGame 里有一条 early return, 用出参就得在两处都写一遍)。
        */
        const int capAvailA0 = st.capAvailA, capChosenA0 = st.capChosenA;
        const int capAvailB0 = st.capAvailB, capChosenB0 = st.capChosenB;
        const int res = playMatchGame(redType, blackType, aIsRed, st, rewardRed,
                                      rewardBlack, rewardA, rewardB);
        /*
           [2026-10 第四轮] 把这一局的胜负记到**抽中的那一支**名下 —— 这就是"按对手分组
           报比分"的来源。池子那一方是红还是黑, 由 draw.onSideA + aIsRed 两个布尔决定。
           被中止的局 (res == RESULT_ONGOING) 不计进任何一栏: 它没有终局, 归因不了。
           两边都是池子时会有**两笔**: 各自以**自己那一方**为视角记 (一方胜必伴随另一方
           负), 这正是"抽到谁、输给了谁"要说清的东西。
        */
        if (res != Chess::RESULT_ONGOING) {
            const PoolDraw *draws[2] = { &drawA, &drawB };
            for (int k = 0; k < 2; ++k) {
                const PoolDraw &dr = *draws[k];
                if (!dr.used) { continue; }
                const bool poolIsRed = (dr.onSideA != 0) ? aIsRed : (!aIsRed);
                MatchStats::PoolStat &ps = st.poolStats[(std::size_t)dr.row];
                if (res == Chess::RESULT_DRAW) { ps.draws++; }
                else if ((res == Chess::RESULT_RED_WIN) == poolIsRed) { ps.wins++; }
                else { ps.losses++; }
            }
        }
        const int gCapAvailA = st.capAvailA - capAvailA0;
        const int gCapChosenA = st.capChosenA - capChosenA0;
        const int gCapAvailB = st.capAvailB - capAvailB0;
        const int gCapChosenB = st.capChosenB - capChosenB0;
        if (res == Chess::RESULT_ONGOING) {
            st.aborted = true;      /* playMatchGame 用 ONGOING 表示"被中止" */
            /*
               [2026-10] 被中止的这一局**不折算 z** (没有真实结果), 但本局已经采到的
               (V, mover) 必须丢掉 —— 留着的话它们会在下一局结束时被当成"有胜负的样本"
               折进去, 而 z 是拿下一局的结果算的 (那是**跨局错配**, 会让 EV 完全失真)。
            */
            m_valueGameV.clear();
            m_valueGameSampleIdx.clear();
            m_valueGameStep.clear();
            m_valueGameStepMover.clear();
            break;
        }
        /*
           ---- [2026-10] 价值评估: 本局结束 -> 折算 z -> 更新滚动窗口 -> 可能出点 ----
           放在这里 (而不是 playMatchGame 里) 的原因: **只有这里知道这一局算不算数**
           (上面那条 break 就是"不算数"), 而且 st.games 的语义 = 已完成的局数。
           两种 z 口径都在 valueDiagOnGameEnd 里算: 真实胜负 (±1/0) 与**该手之后的折扣
           回报** (与 critic 的 γ 同口径, 是"曲线一直空着"那个问题的解 —— 胜负口径在
           "被采样的手结果符号全一样"时 zVar=0, EV 数学上无定义)。
        */
        valueDiagOnGameEnd(res, st.games + 1);

        /*
            A/B 视角的本局环境奖励: playMatchGame 已经按 aIsRed 换算好了 (出参),
            这里直接用 —— 不要再自己算一遍 (两份规则迟早会分叉)。
        */
        const double rA = rewardA;
        const double rB = rewardB;

        QString line = QStringLiteral("  第 %1 局: 红=%2 黑=%3 -> ")
                           .arg(g + 1)
                           .arg(aIsRed ? st.agentA : st.agentB,
                                aIsRed ? st.agentB : st.agentA);
        /* [2026-10-16] 本局结果要先**提升到外面**: 连败自动克隆那一段 (下面) 要用它,
           而它原来只在 else 分支里可见 —— 在那里重算一遍就是第二份胜负规则。 */
        const bool aDraw = (res == Chess::RESULT_DRAW);
        bool aWon = false;
        if (aDraw) {
            line += QStringLiteral("和棋");
            st.draws++;
        } else {
            const bool redWon = (res == Chess::RESULT_RED_WIN);
            aWon = (redWon == aIsRed);
            line += aWon ? QStringLiteral("%1 胜").arg(st.agentA)
                         : QStringLiteral("%1 胜").arg(st.agentB);
            if (aWon) {
                st.winA++;
            } else {
                st.winB++;
            }
        }
        st.games++;
        /*
           ---- [2026-10-16 用户口径] 连败 -> 自动行为克隆 (模仿 AB 深度 4) ----
           位置就是"一局结束、胜负已知"的唯一一处 (与 valueDiagOnGameEnd / st.games 同一个
           语义点), 且在**任何锁之外**: 自动克隆触发时要调 bcResetMatchStats (它碰 m_bcBuf,
           只有局间安全), 而 playMatchGame 内部是每手都持锁的热路径。
           实现与全部口径 (谁算"负"、和棋怎么办、怎么还原) 见 autoBcOnGameEnd。
        */
        autoBcOnGameEnd(typeA, typeB, aWon, aDraw, st);
        /*
           每局明细里带上"本局环境奖励": 这条曲线的意义是"模型下完一局拿到了多少
           奖励", 所以它同时也是逐局明细的一部分 (界面上的列表直接用它)。
           **口径必须一起写出来** (2026-09): 学习口径 (材质 x0.1) 与引擎口径 (材质 x1)
           差 10 倍, 不标口径的数字在事后回看时无法解释 (用户就是拿引擎口径的 4.5 推出
           "材质比赢棋重要 3.5 倍" 的)。哪一方用哪个口径由 agent 自己决定 —— 纯搜索
           agent (Alpha-Beta / MCTS) 没有学习口径, 仍旧是引擎口径。
        */
        const QString rewardText =
            QStringLiteral("  奖励 A=%1[%2] B=%3[%4]")
                .arg(rA, 0, 'f', 2)
                .arg(m_lastReward.learnCaliperA ? QStringLiteral("学习口径")
                                                : QStringLiteral("引擎口径"))
                .arg(rB, 0, 'f', 2)
                .arg(m_lastReward.learnCaliperB ? QStringLiteral("学习口径")
                                                : QStringLiteral("引擎口径"));
        /*
           [O1] 本局的"该吃的时候吃了吗"。放在**每局那一行**里 (而不只放整场汇总):
           逐局明细是用户事后回看的地方, 而"吃子无动于衷"往往是**某一类局面**才发生
           (例如对方送子时不吃) —— 只有逐局能看到它是不是均匀分布的。
           口径与整场那一行 (captureLine) 完全一致, 只是这里只印本局。
        */
        const QString capText =
            QStringLiteral("  该吃时吃到 A=%1/%2 B=%3/%4")
                .arg(gCapChosenA).arg(gCapAvailA)
                .arg(gCapChosenB).arg(gCapAvailB);
        st.log += line + QStringLiteral("  (%1 手)").arg(m_selfPlayMoveNo.load())
                  + rewardText + capText + QStringLiteral("\n");

        emit matchGameFinished(st.games, games, line + rewardText + capText);
        /* ---- 实时比分 (界面用, 见 matchScoreChanged 的注释) ---- */
        {
            QString score = QStringLiteral("%1 %2 : %3 %4")
                                .arg(st.agentA).arg(st.winA).arg(st.winB).arg(st.agentB);
            score += QStringLiteral("   和 %1").arg(st.draws);
            score += QStringLiteral("   (%1/%2 局)").arg(st.games).arg(games);
            /*
               [O1] 实时比分那一行也带上"该吃的时候吃了吗"的**整场累计**:
               这一行是用户在对弈过程中一直盯着的位置, 而吃子与否正是他报告的现象。
               整场累计 + 每局明细里各有一份, 于是"一直是这个水平"与"只是这一局异常"
               能当场分开 (见 captureLine 的说明)。
            */
            if (st.capAvailA > 0 || st.capAvailB > 0) {
                score += QStringLiteral("   该吃时吃到 A=%1/%2 B=%3/%4")
                             .arg(st.capChosenA).arg(st.capAvailA)
                             .arg(st.capChosenB).arg(st.capAvailB);
            }
            emit matchScoreChanged(score);
        }
        emit gameRewardSample(st.games, st.agentA, st.agentB, rA, rB);
    }
}

/* ============================================================================
 *  [2026-11 结构优化 · 阶段 1 / P4] matchAgents —— **整场对弈的驱动**
 * ============================================================================
 *  它是从 chessboard.cpp 整条搬过来的 (P2 时因为 setup 里挂着 4 个 RAII 守卫
 *  而留在原处, 这一批整体搬进本 TU)。守卫 (FrozenGuard / PlayDivertGuard /
 *  AutoBcGuard / BgResumeGuard) 仍在**它自己的栈帧**里构造与析构, 语义一位没变。
 * ============================================================================
 */



/* ================================================================
 *  Agent 对 Agent 对弈 (arena)
 *
 *  和原来的 selfPlay 的区别: selfPlay 是"同一个 agent 自己跟自己下", 只能看
 *  它能不能收敛; 这里让**两个不同的 agent** 打若干局, 用来比较强弱。
 *
 *  两条方法学上的要求 (少任何一条, 结果都没有解释力):
 *
 *   1. 每局交换先后手。中国象棋先手(红)优势很大, 固定谁执红的话最后只是在测
 *      "谁执红", 而不是"谁更强"。所以胜负按参赛者 A/B 记, 不按红黑记。
 *   2. 局数要够。单局的偶然性足以翻转结论, 所以界面上局数做成可配置, 并且
 *      逐局列出明细 (谁执红、谁胜、多少手)。
 * ================================================================ */


ChessBoard::MatchStats ChessBoard::matchAgents(AgentType typeA, AgentType typeB, int games)
{
    MatchStats st;
    st.agentA = agentDisplayName(typeA);
    st.agentB = agentDisplayName(typeB);
    /*
       ---- 把本场的对弈模式写进报告 (P0-a) ----
       在这里**快照**模式而不是在 detail() 里现读: 一场对弈可能跑很久, 期间用户可能
       又改了模式 —— 报告必须描述**这一场实际用的**那个模式, 否则"报告说评估、其实是
       在训练"就是一个假的读数 (本工程最怕的那类静默失效)。
    */
    st.modeName = matchModeName(m_matchMode.load());
    st.learnsSomething = matchLearnsSomething() && m_preTrainEnabled.load();
    if (games < 1) {
        games = 1;
    }

    /*
       ================================================================
        ---- B 方冻住的是什么 (P0-b 收尾): 学习, 还是**权重**? ----
       ================================================================
       用户口径: "现在冻结的只是'学习', 不是'权重'". 前者拦得住 B 自己更新, 拦不住
       **A 的更新经由共用实例流到 B 身上** —— 而"每个 agent 类型只有一个常驻实例"
       (m_sfXXX) 意味着 A == B 类型时两者就是同一张网: A 学一次, B 的棋力当场变一次。
       所以这里在开场做一次判定并把结论写进报告, 三种强度分得清:
         · 评估模式 + A/B 同类型  -> **取快照 + 建冻结实例** (最强口径);
         · 评估模式 + A/B 不同类型-> 两个实例, A 的学习写不到 B (后台训练已停摆);
         · 只对弈不学习           -> 双方都不学, 且后台训练本模式停摆。
       ⚠ 快照必须在**对局循环之前**取: A 的第一手决策里就有一次在线更新, 而它与 B
         共用实例 —— 放到后面取, 快照里就混进了 A 的更新 (见 freezeOpponentToSnapshot)。
       RAII: 无论正常结束、被中止还是提前 return, 冻结实例与临时文件都必须拆掉:
         留着的后果是**下一场**会继续用上一场的快照下棋, 而那没有任何读数能反映。
    */
    struct FrozenGuard {
        ChessBoard *self;
        ~FrozenGuard() { self->releaseFrozenOpponent(); }
    } frozenGuard{this};

    /*
       ---- 对弈期间: 权重不落盘 (2026-10 用户口径) ----
       必须**早于**下面那句 freezeOpponentToSnapshot 武装: 评估模式的开场快照本身也是一份
       权重文件, 它就在这场对弈的准备阶段写出来 —— 晚一步武装就漏掉它 (而那一份是
       3 x 146 MB 量级, 正好是最该被拦下的那种)。

       RAII: 正常结束 / 被中止 / 提前 return 三条路都要解除 (与 FrozenGuard 同一手法)。
       两个作用域取或 (见头文件): 这里是"整场", 人机那一局是另一个开关。

       ⚠ 训练对弈模式下后台训练**照常跑**, 它那一轮的权重往返因此走内存 —— 这就是本
         开关存在的理由; 评估/只对弈模式下后台训练本来就被 isBackgroundTrainingPaused()
         整体停摆, 那时改道只是"顺手也成立"。
    */
    m_playDivertMatch.store(true);
    updatePlayWeightDivert();
    struct PlayDivertGuard {
        ChessBoard *self;
        ~PlayDivertGuard()
        {
            self->m_playDivertMatch.store(false);
            self->updatePlayWeightDivert();
        }
    } playDivertGuard{this};
    /*
       ---- [2026-10-16 用户口径] 连败自动克隆: 本场归零 + **任何退出路径都还原** ----
       用户口径: "在对弈训练中如果连续负5局就启用行为克隆模仿 ab agent-4 直到胜一局"。
       归零的理由与上面两条计数归零相同: 报告里的数必须是**本场**的。
       RAII 还原是硬要求而不是讲究: 自动克隆临时改写的是 `m_bcTeacherDepth`, 而人机那条路
       (`bcSampleForHumanTurn`) 只看 `> 0` —— 漏还原就等于那个自动打开的 4 **静默漏进
       人机对局** (另一个作用域), 且没有任何报错。中止 / 提前 return / 正常结束三条路
       都要走到这里, 所以用守卫而不是在函数末尾补一行 (与上面的 FrozenGuard 同一手法)。
       `m_bcAutoRestoreDepth` 在**开场**就记下用户的下拉框值 —— 触发时不再读, 因为触发
       那一刻下拉框可能已经被用户动过了。
    */
    m_bcAutoStreak.store(0);
    m_bcAutoActive.store(false);
    m_bcAutoRestoreDepth.store(m_bcTeacherDepth.load());
    m_bcAutoEngagedCount.store(0);
    struct AutoBcGuard {
        ChessBoard *self;
        ~AutoBcGuard()
        {
            /* 只有"自动开着的"才还原: 用户自己的选择不该被这里覆盖 */
            if (self->m_bcAutoActive.exchange(false)) {
                self->m_bcTeacherDepth.store(self->m_bcAutoRestoreDepth.load());
            }
        }
    } autoBcGuard{this};
    /*
       计数归零: 报告里的"B 方用快照走了几手"必须是**本场**的数 ——
       不归零的话, 一场没有快照的对局会带上上一场留下的数字 (那是假的读数)。
    */
    m_frozenDecisions.store(0);
    const int bgSkippedBefore = m_bgRoundsSkippedByMode.load();

    /*
       ---- [2026-10 用户口径] 对局中行为克隆: 每场归零 + 记下这一场的"学生/老师" ----
       归零的理由与上面那条计数归零相同: 报告里的 samples/updates/CE 必须是**本场**的数,
       不归零的话"这一场一项都没克隆"会带上上一场的读数 (那是假的读数)。
       学生/老师只在这里认得出来 (对局循环里只知道"这一手是谁在走"), 所以在这里算好。
       老师来自**下拉框** (与对手无关), 学生在 A/B 里挑 —— 两侧都能做 BC 时**两边都在
       克隆**, 报告里如实写出两个人的名字。
       `bcHasStudent` 与界面上的下拉框启用条件**同一份实现** —— 两边各写一遍的话,
       "下拉框亮着但场上什么也没发生"迟早会发生。
    */
    {
        const int teacherDepth = m_bcTeacherDepth.load();
        const bool anyStudent = bcHasStudent(typeA, typeB);
        const bool bcWillRun = (teacherDepth > 0) && (m_matchMode.load() == MATCH_TRAIN)
                               && anyStudent;
        QString studentLabel;
        if (bcWillRun) {
            const bool sa = bcSupported(typeA);
            const bool sb = bcSupported(typeB);
            if (sa && sb) {
                studentLabel = QStringLiteral("%1 + %2 (两侧都在克隆)")
                                   .arg(agentDisplayName(typeA), agentDisplayName(typeB));
            } else {
                studentLabel = agentDisplayName(sa ? typeA : typeB);
            }
        }
        bcResetMatchStats(studentLabel, bcWillRun ? bcTeacherName(teacherDepth) : QString());
        if (teacherDepth > 0 && !bcWillRun) {
            /*
               选了老师但没生效, 必须**说清原因** (否则用户只会看到"选了没用"):
               两种原因是完全不同的两件事 —— 模式不对, 或者这一对选手没有学生。
            */
            emit bcProgress(QStringLiteral(
                "[BC] 本场没有做行为克隆: %1")
                .arg(m_matchMode.load() == MATCH_TRAIN
                         ? QStringLiteral("A/B 两边都不是能做 BC 学生的 agent "
                                          "(只有 %1 / %2 / %3 / %4 / %5 这五支能做学生)")
                               /* [2026-12-25] 模型名走单一来源 (agentDisplayName), 不手抄 */
                               .arg(agentDisplayName(AGENT_PPOMCTS),
                                    agentDisplayName(AGENT_PPOMCTS_MLP),
                                    agentDisplayName(AGENT_SACAZ),
                                    agentDisplayName(AGENT_SACAZ_MOE),
                                    agentDisplayName(AGENT_SACAZ_MOE_MLP))
                         : QStringLiteral("对弈模式不是\"训练对局\" (评估/只对弈模式下"
                                          " 权重必须不变, 而 BC 是学习)")));
        }
    }
    {
        const MatchMode m = m_matchMode.load();
        if (m == MATCH_NO_LEARN) {
            st.frozenNote = QStringLiteral("双方都不学, 且后台训练在本模式下停摆"
                                           " ⇒ 本场没有任何写权重的路径");
        } else if (m == MATCH_TRAIN) {
            st.frozenNote = QStringLiteral("训练模式: 不冻结任何一方 (双方都在学,"
                                           " 权重本来就会变)");
        } else if (typeA == AGENT_MIXED_POOL && typeB == AGENT_MIXED_POOL) {
            /*
               [2026-10 第四轮] 两边都是混合对手池时**不需要快照**, 也不该套用下面那两条
               判据: 池子抽出来的每一档 (MCTS / AB-L1..L4) 都**没有可训练权重** ——
               决策是每手现场构造搜索器的 (见 aiThinkForAgentRaw 的 AB/MCTS 分支),
               所以"A 学一次 B 就变一次"这条通道在这里根本不存在。
               写清楚这件事的理由与 P0-b 相同: 报告里那句"冻结口径"是结论可信度的前提,
               让读者看到"冻结快照没建起来"会被误读成"本场比分不可归因"。
            */
            st.frozenNote = QStringLiteral("双方都是混合对手池: 抽出的 MCTS / AB 各档都没有"
                                           "可训练权重 (每手现场构造搜索器), 且两边"
                                           "**各自独立抽样** ⇒ 不存在'B 跟着 A 变'的通道"
                                           " (快照不需要)");
        } else if (typeA != typeB) {
            st.frozenNote = QStringLiteral("A/B 不是同一个 agent 类型 ⇒ 各自一个常驻实例,"
                                           " A 的学习写不到 B 身上; 后台训练本模式停摆"
                                           " ⇒ B 的权重无写入路径 (不需要快照)");
        } else if (!m_opponentSnapshotEnabled) {
            /* 对照口径: 显式关掉快照, 让"共用实例导致 B 跟着变"这件事能被测出来 */
            st.frozenNote = QStringLiteral("!! 权重快照被显式关闭 (对照口径): A/B 共用同一个"
                                           " 实例 ⇒ A 每学一次 B 就变一次, 本场比分**不可"
                                           " 归因** (这正是 P0-b 要修掉的那个洞)");
        } else {
            QString note;
            st.frozenToSnapshot = freezeOpponentToSnapshot(typeB, note);
            st.frozenNote = note;
            if (!st.frozenToSnapshot && st.frozenNote.isEmpty()) {
                st.frozenNote = QStringLiteral("B 方的权重快照没能建起来");
            }
        }
    }

    /*
       ---- 暂停后台训练 (P0-b): "冻结"必须包括权重不变 ----
       后台训练每轮会把权重同步回主 agent, 而对弈用的就是这个主 agent。若不暂停,
       "评估对局 / 只对弈不学习"这两个模式声称的冻结只是"这一手不学习", 权重仍会在
       局与局之间被换掉 —— 报告与读数都会骗人。
       放在这里 (而不是每手) 的理由: 一次调用就够, 且它内部会等"正在飞的那一轮"收尾,
       所以对局期间不会有任何后台写权重。
       ⚠ 训练模式下**不暂停**: 那种模式下双方本来就在学, 停不停后台都改变不了
         "权重会变"这件事, 而停掉会让"一边对弈一边后台训练"这个既有用法失效。
       [P0-b 收尾] 这一层之外还有第二层: 训练线程自己也会在**每一轮开头**与**写权重
       之前**判一次对弈模式 (见 isBackgroundTrainingPaused), 于是人机对战那条路
       (不在本函数里) 与"局与局之间"同样不会被后台权重改动污染。保留本层的理由:
       它是个**屏障** —— 它返回时保证"在飞的那一轮"已经收尾或被丢弃, 而且即使用户
       在对局中途把模式切回"训练对局", 这一场也仍然全程无后台写入。
       RAII: 无论正常结束、被中止还是提前 return, 都要恢复。
    */
    const bool pauseBg = (m_matchMode.load() != MATCH_TRAIN) && m_bgTraining.load();
    if (pauseBg) {
        pauseBackgroundTraining();
    }
    struct BgResumeGuard {
        ChessBoard *self;
        bool active;
        ~BgResumeGuard() { if (active) { self->resumeBackgroundTraining(); } }
    } bgGuard{this, pauseBg};

    /*
       对弈期间屏蔽玩家点击。用独立标志而不是改 state —— state 是给 AI 工作线程
       看的, 改它会把那个线程也唤醒起来思考, 于是两个线程同时写同一张棋盘。
    */
    m_selfPlaying = true;
    m_selfPlayMoveNo = 0;
    m_matchAbort = false;
    m_matchRunning = true;
    m_matchGames = games;
    m_matchGameNo = 0;

    /*
       如果玩家是在"AI 正在思考"的时候按下的开始对弈, 棋盘上还有一个在飞的一手。
       把代数 +1 让它作废、把 state 收回 IDLE, 否则工作线程会和这里的对弈线程
       同时写 chess。
    */
    {
        QMutexLocker locker(&mutex);
        ++m_thinkGeneration;
        state = STATE_IDEL;
        selectID = -1;
        condit.wakeAll();
    }

    emit aiThinkingStarted(QStringLiteral("%1 vs %2").arg(st.agentA, st.agentB),
                           m_preTrainEnabled.load() ? m_preTrainSteps.load() : 0);
    emit matchStarted(st.agentA, st.agentB, games);

    /*
       [2026-10 第四轮] 本场对弈的**混合对手池** (只在 A/B 里有 AGENT_MIXED_POOL 时才建)。
       为什么在这里建 (而不是每局建、也不是函数内 static):
         * 每局建 ⇒ 每局都要归一化一遍权重 (同一个池子, 白算);
         * 函数内 `static` ⇒ 只在**第一次**进入时初始化, 之后配置被改过 (界面上是那个勾选框,
           占比/深度走 `setMixedOpponentConfig` 或出厂常量) 再开一局, 用的还是老权重 ——
           这是最坏的一种错: 读数看起来正常, 但与当前设置不一致。所以每场对弈**重算一次**。
       权重与采样的**唯一定义**在 rl/mixed_opponents.hpp (与训练侧的陪练池同一个函数),
       随机数取同一颗 RL::Random ⇒ 同一 seed 下对手序列可复现。
    */
    const bool usePool = (typeA == AGENT_MIXED_POOL || typeB == AGENT_MIXED_POOL);
    const std::vector<RL::MixedPool::Entry> pool = usePool
        ? RL::MixedPool::defaultPool(m_mixedMctsShare.load(), m_mixedAbDepth.load(),
                                     m_mixedMctsSims.load())
        : std::vector<RL::MixedPool::Entry>();
    if (usePool) {
        qInfo() << "[混合对手池] 本场对弈的对手分布:" << QString::fromStdString(
            RL::MixedPool::describe(pool));
    }

    bgMatchGameSeries(games, typeA, typeB, usePool, pool, st);

    /*
       ---- 冻结的**证据** (P0-b 收尾) ----
       审计在拆冻结实例之前做 (它比的就是那个实例此刻的权重): 把 B 方全程用过的实例
       的权重再存一份, 与开场快照逐字节比对。默认关闭 —— 它要额外写一次权重文件;
       打开它的场合是"要证据"(测试 / 需要写进报告的评估)。
    */
    if (m_frozenWeightAudit && m_frozenOpponent != nullptr) {
        st.frozenAuditDone = true;
        st.frozenWeightsUnchanged = auditFrozenOpponentWeights();
    }
    st.bgRoundsSkippedByMode = m_bgRoundsSkippedByMode.load() - bgSkippedBefore;
    st.frozenDecisions = m_frozenDecisions.load();

    /*
       ---- [2026-10] 对局中行为克隆的收尾报告 ----
       放在这里 (而不是每局) 的理由: 与"这条曲线是一整场的"同一口径 —— 用户勾的是一个
       **开关**, 他要知道的是"这一场克隆了多少、学没学动", 而不是每一局的碎数。
       它同时写 m_bcReport (自检面板) 与对局明细 (逐局列表里那一行)。
    */
    bcFinishMatchReport(st);

    m_matchRunning = false;
    m_selfPlaying = false;
    m_selfPlayMoveNo = 0;
    m_matchGameNo = 0;
    m_matchGames = 0;
    emit aiThinkingStopped();
    emit matchFinished(st.summary(), st.detail());
    return st;
}
