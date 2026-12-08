/*
 * chessboard_gameflow.cpp —— **对局流程** (2026-11 结构优化 · 阶段 1 / P2)
 *
 * 从 `chessboard.cpp` 搬出来的一整块: 走子线程循环 (process) / 重置 (reset) /
 * 终局 (checkGameOver) / 切换 agent 与奖励开关 / 对手一手 (opponentStepForRollout) /
 * "先探索预训练再决策" (preTrainThenDecide)。
 *
 * 为什么这一组是一块: 它们是**棋局状态机**本身 —— 谁走、走完谁醒、终局怎么收尾。
 * 与"决策怎么算"(chessboard_think.cpp, P2-b 待搬) 和"两个 agent 对打"(chessboard_match.cpp,
 * P2-c 待搬) 是三层不同的东西, 分开之后读状态机不用再翻过决策与竞技场。
 *
 * 本 TU **不**负责: 渲染 (chessboard_render.cpp) / 元数据 (chessboard_agentmeta.cpp) /
 *                  诊断面板 (chessboard_diagnostics.cpp) / 决策算法 (待搬)。
 * 依赖:        chessboard.h + chessboard_internal.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

/*
   下面这四个头是为了**完整类型**: `setDynamicRewardEnabled` 要按 agent 类型调
   `applyRewardMethod`(模板在 chessboard_internal.hpp 里), 而 chessboard.h 对这几个
   独立类只做了前向声明 —— 模板体在实例化时必须有完整定义, 否则报 C2027。
   (与 chessboard_diagnostics.cpp 需要它们的理由不同: 那边是为了读结构读数。)
*/
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <chrono>
#include <string>


void ChessBoard::process()
{
    /*
       回到"等待玩家走棋"并宣告思考结束。
       顺序很重要: 必须**先把 state 落成 IDLE, 再**发 aiThinkingStopped ——
       状态条的可见性看的就是 state, 反过来的话 GUI 处理队列消息时可能又多画一帧。
    */
    auto backToIdle = [this]() {
        {
            QMutexLocker locker(&mutex);
            color = Stone::COLOR_RED;
            state = STATE_IDEL;
            selectID = -1;
            condit.wakeAll();
        }
        emit aiThinkingStopped();
        QMetaObject::invokeMethod(this, [this](){ update(); }, Qt::QueuedConnection);
    };

    /*
       ================================================================
        ---- 主循环为什么是 for (;;) 而不是 while (state != STATE_TERMINATE) ----
        ================================================================
        用户报障 (2026-09): "人机对弈时黑方胜利后, 沙漏显示 agent 未加载, 选择黑方
        对弈 agent 失效, 红方下第一个棋后黑方无限等待"。

        原来的条件 `while (state != STATE_TERMINATE)` 与**终局**用的是同一个 state:
        终局分支里 `state = STATE_TERMINATE; ... continue;` 之后循环条件立刻为假 ⇒
        线程函数 return ⇒ **AI 自己结束一局之后, 这个应手线程就永久消失了**。
        于是:
          * 按"开局" (reset()) 只把 state 改回 IDEL —— 没有任何人重新起线程;
          * 红方再落子 -> state=THINKING + wakeAll, 但**没有等待者** ⇒ "黑方无限等待";
          * 换对战 agent 也没有人去用它应手 ⇒ "选择黑方对弈 agent 失效";
          * 沙漏从此收不到 aiThinkingStarted, 而 resetToIdle() 又把 agent 名清空了
            ⇒ 显示 "(未选择 agent)" ⇒ 用户读成"agent 未加载"。

        为什么不是"在 reset() 里重新起线程": reset() 与工作线程之间**无法**安全地
        重新 join/新建 —— reset() 可能在"工作线程刚判定完终局、还没跑出循环"的那一瞬
        发生, 那样 join() 会一直等一个永远不会退出的循环 (它看到 state 又是 IDLE 就继续
        转)。把"线程该不该活着"与"这一局结没结束"解耦, 才是这件事的正解。

        所以: 终局只把 state 停在 STATE_TERMINATE (棋盘继续拒收点击, 这仍然是对的),
        **线程留在等待里**; 下一次 reset() 把它叫醒, 它接着服务新的一局。
        唯一退出点是 m_processStop (析构里置位 + wakeAll, 见成员注释)。
    */
    for (;;) {
        {
            QMutexLocker locker(&mutex);
            /*
               这里必须是 while 而不是 if, 而且醒来后**必须重新检查 state**。

               原来写的是 `if (state != STATE_THINKING) condit.wait(&mutex);`, 醒来就
               直接往下走去搜索。条件变量本来就会虚假唤醒, 而 reset() 和 matchAgents()
               都会在 state 仍是 IDLE 的时候 wakeAll() (它们只是想叫醒"正在思考"的
               worker, 让它作废在飞的那一步) —— 于是空闲的 worker 被叫醒后照跑
               aiThink(), 一边搜索一边往 env 的 history 里 push_back。
               如果这时另一个线程 (Agent 对弈线程) 也在用同一个 env, 两边同时改
               env.history 就是 double-free / 堆损坏 (ASan 实测抓到的就是这个)。

               现在多一个退出条件: m_processStop (析构里置位)。state == TERMINATE
               不再退出循环 —— 那只是"这一局完了, 先等着"。
            */
            while (state != STATE_THINKING && !m_processStop.load()) {
                condit.wait(&mutex);
            }
            if (m_processStop.load()) {
                break;
            }
        }

        /* 计时开始 */
        auto t0 = std::chrono::steady_clock::now();
        /* 记下代数, 用来识别"思考途中被按了开局" */
        const unsigned gen = m_thinkGeneration.load();

        emit aiThinkingStarted(agentDisplayName(m_agentType), m_preTrainSteps.load());

        /* AI(黑方) 决策 */
        dbgLog(QStringLiteral("process: 准备调用 aiThink(黑方)"));
        const double tThinkDbg = dbgNowMs();
        Step step = aiThink(Stone::COLOR_BLACK);
        dbgWait(QStringLiteral("process: aiThink 返回 (valid=%1)")
                    .arg((int)step.valid), dbgNowMs() - tThinkDbg);

        /* 计时结束 */
        auto t1 = std::chrono::steady_clock::now();
        long long elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        /* 思考期间玩家按了"开局" -> 这一步连同它的计时一起作废 */
        if (gen != m_thinkGeneration.load()) {
            backToIdle();
            continue;
        }

        /* 检查AI是否有合法走法 (将杀 / 困毙) */
        if (!step.valid) {
            /*
               先分清"真的没棋可走"和"agent 返回了一个无效走法"。后者不是将杀:
               以前直接把 !step.valid 当成"AI 被将死", 于是一个抽风的 agent 会让对局
               在**一步都没落子**的情况下判红方胜 —— 界面上就是"棋子没动, 我却赢了",
               而且从此不能走棋。这里用第一个合法走法兜底。
            */
            std::vector<Step *> legal;
            {
                QMutexLocker locker(&mutex);
                chess.sample(Stone::COLOR_BLACK, legal);
                if (!legal.empty()) {
                    std::fprintf(stderr,
                                 "[aiThink] agent 返回无效走法 (有 %zu 个合法走法), "
                                 "已用第一个合法走法兜底\n", legal.size());
                    step = *legal[0];
                }
            }
            Steps::instance().put(legal);
        }

        if (!step.valid) {
            /* 确实没有合法走法 -> 红方胜 */
            state = STATE_TERMINATE;
            emit aiThinkingStopped();
            /* [P1 人机终局通道] AI 被将死/困毙在这一手之前就发生了 (它没棋可走) ——
               终局反馈要挂在它**上一步**的决策样本上, 见 notifyHumanGameEnd。 */
            notifyHumanGameEnd(Chess::RESULT_RED_WIN);
            emit sendResult(Chess::RESULT_RED_WIN);
            QMetaObject::invokeMethod(this, [this](){ update(); }, Qt::QueuedConnection);
            continue;
        }

        emitStage(QStringLiteral("③ 落子"));

        /* 通过引擎执行走法 (与 GUI 线程的绘制互斥) */
        int result = Chess::RESULT_ONGOING;
        bool discarded = false;
        {
            QMutexLocker locker(&mutex);
            /* 在锁内再确认一次代数: reset() 也是在这个锁内 +1 的, 两者不会交错 */
            if (gen != m_thinkGeneration.load()) {
                discarded = true;
            } else {
                double totalReward = 0;
                chess.moveForward(&step, totalReward);
                chess.sideToMove = Stone::COLOR_RED;
                result = chess.getResult(chess.sideToMove);
            }
        }
        if (discarded) {
            backToIdle();
            continue;
        }

        if (result != Chess::RESULT_ONGOING) {
            emit aiThinkFinished(elapsedMs);
            state = STATE_TERMINATE;
            emit aiThinkingStopped();
            /* [P1 人机终局通道] 这一手是 AI 自己走完的 —— 它的 learnFromSearchStep 已经
               写过终局 (幂等, 重复通知不会写第二遍/不会多更新一次)。仍然统一在这里调:
               "凡终局必通知"只有一条规则, 才不会将来漏掉某一支 (例如和棋那一路)。 */
            notifyHumanGameEnd(result);
            emit sendResult(result);
            QMetaObject::invokeMethod(this, [this](){ update(); }, Qt::QueuedConnection);
            continue;
        }

        /* 通知UI更新 (在主线程更新QLabel等) */
        emit aiThinkFinished(elapsedMs);

        /* 回到等待玩家状态 */
        backToIdle();
    }
}

void ChessBoard::reset()
{
    /*
       [2026-10 移除] 这里原来是"reset() 必须同时退出回放模式"的修复 —— 原实现只重置
       棋盘、不清 m_replayGameId, 而 mousePressEvent 开头有 `if (isReplayMode()) return;`,
       于是选过一次历史对局之后按"开局"也点不动 (replayModeExited 声明了、连接了、
       却从来没被 emit 过)。回放功能整体删除后这个失效模式连同修复一起消失:
       现在没有回放模式, 也就不存在"退出"这件事。
    */
    {
        QMutexLocker locker(&mutex);
        /*
            +1 之后, 正在思考的那一步会在 process() 里发现"代数变了"而主动作废。
           没有这一条时, reset() 只把 state 改回 IDEL 就返回, 而工作线程还在算,
           算完照样落子 —— 落到**重置后的新棋盘**上, 表现为"我刚开了新局, 对方
           却已经走了一步"。
        */
        ++m_thinkGeneration;
        chess.reset();
        selectID = -1;
        color = Stone::COLOR_RED;
        state = STATE_IDEL;
        condit.wakeAll();
    }
    /*
       ---- "开局"= 上一局到此为止 (2026-10 对弈期间权重不落盘) ----
       解除而不是武装, 理由有两条:
         * **"人机这一局"的起点是"玩家落第一子"** (见 mousePressEvent): 按下开局之后
           可能很久都不落子, 那段时间算不算"对弈期间"没有客观答案, 而按"第一子"算
           既明确又已经是"棋在下"的状态;
         * **reset() 在界面之外被大量当成"摆回开局"的管道** (test/bench/probe 十几个
           main 都调它)。在那里武装改道 = 那些工具**后续保存的权重全部改道到内存**,
           盘上什么都不留 —— 不报错、只是文件不见了, 正是本工程最怕的那种静默失效。
        (press 开局 时若上一局还没走完, 它也一样到此为止 —— 与棋盘被重摆这件事一致。)
    */
    setHumanGameInProgress(false);
    if (m_animTimer != nullptr) {
        m_animTimer->stop();
    }
    if (m_busyClickTimer != nullptr) {
        m_busyClickTimer->stop();
    }
    m_busyClickSeen = false;
    m_thinkStage.clear();
    update();
}

void ChessBoard::checkGameOver(int result)
{
    QString msg;
    if (result == Chess::RESULT_RED_WIN) {
        msg = "红方胜!";
    } else if (result == Chess::RESULT_BLACK_WIN) {
        msg = "黑方胜!";
    } else {
        /* RESULT_DRAW: 三次重复局面 或 60 回合自然限着 */
        msg = "平局!";
    }
    QMessageBox::information(this, "游戏结束", msg);
}

void ChessBoard::setAgentType(AgentType type)
{
    m_agentType = type;
}

/*
 * setDynamicRewardEnabled —— 界面上的"动态奖励"开关（用户口径: 保留旧的奖励方法）
 *
 * 说明、边界与三条警告都写在 chessboard.h 的那一段里。这里只说实现上的两点:
 *
 *  1. **四个旋钮是普通成员**（不是建网期参数）⇒ 对**已经建好的实例**当场生效。
 *     所以这个 setter 不需要重建任何 agent（重建会让"这一局下到一半"的实例被换掉,
 *     而 `moeDense` 那类建网期参数才必须走构造参数 —— 两者的区别见
 *     sacazmoetbagent.h 里那条警告）。
 *  2. **要遍历三支**：三个类各有自己的实例（`m_sfSACAZ` / `m_sfSACAZMoe` /
 *     `m_sfSACAZMoeMlp`），漏一支的表现是"那一支还在用旧奖励"而在面板上完全看不出来。
 *     59e5233 还原版**不在**这里 —— 它连这几个成员都没有（刻意的, 见 sacazlegacyagent.h）。
 */
void ChessBoard::setDynamicRewardEnabled(bool on)
{
    m_dynamicReward = on;
    if (m_sfSACAZ != nullptr) {
        applyRewardMethod(*m_sfSACAZ, on);
    }
    if (m_sfSACAZMoe != nullptr) {
        applyRewardMethod(*m_sfSACAZMoe, on);
    }
    if (m_sfSACAZMoeMlp != nullptr) {
        applyRewardMethod(*m_sfSACAZMoeMlp, on);
    }
    qInfo().noquote() << QStringLiteral("[reward] 奖励方法 = %1%2")
                             .arg(on ? QStringLiteral("动态奖励 (rewardShape=3, 材质 ×1.5 / 终局 ×1.5)")
                                     : QStringLiteral("旧奖励 (rewardShape=0, 材质 ×0.1 + 终局 ±1)"))
                             .arg(on ? QStringLiteral("  ⚠ 自对弈训练里 done 样本=0 ⇒ 杀将那一半目前不生效, "
                                                      "实测只改到吃子那一半")
                                     : QString());
}

/* ================================================================
 *  aiThink - 根据当前选中的agent类型选择走法
 *
 *  AI Agent 类型:
 *    AGENT_ALPHABETA : Alpha-Beta 剪枝 (深度 AB_DEPTH=4 —— 这一行原文写"深度 5",
 *                      与实际常量不符, 2026-09 一并改正)
 *    AGENT_AB_L1/L2/L3 : 同一搜索的三档弱等级 (深度 1/2/3)。**纯搜索、无权重**:
 *                      深度由 ChessBoard::abDepthOf() 单一来源给出。
 *    AGENT_MCTS      : 蒙特卡洛树搜索 (800次模拟)
 *    AGENT_PG        : Policy Gradient (PGEagent)
 *    AGENT_DQN       : Deep Q-Network (DQNAgent)
 *    AGENT_PPOMCTS   : PPO+MCTS AlphaZero风格 (**1600 次模拟**, 见 PPO_SIMS ——
 *                      2026-10 第二轮与 MLP 专家对齐; 这一行原文写"80"、后来写"400",
 *                      都与当时的常量不符, 一并改正)
 *    AGENT_PPOMCTS_CONV : 同一个算法, 骨干 = **无 MoE 的深 ConvResNet** (独立类
 *                      `PPOMCTSConvAgent`, 6 个残差块; 2026-10-17 起替代原 MoE 版)
 *                      (**同 1600 次模拟** —— 它的每模拟代价与 seq 同量级)
 *    AGENT_DQNMCTS   : DQN+MCTS (默认 200 次迭代, 见 DQNMCTS_ITERATIONS)
 *    AGENT_EVAB      : EVAB - 学会评估的 Alpha-Beta (见 chinesechess/docs/agent_evab_design.md)
 * ================================================================ */
/*
 * opponentStepForRollout - "问对手一手" (P1)
 *
 * 时机与契约:
 *   * 由 preTrainThenDecide 装进 OpponentPolicy.stepFor, 在学习方的**探索**里被调用;
 *   * 调用发生时, 学习方的决策正持有 m_agentMutex (整段决策都在锁内, 见
 *     aiThinkForAgentRaw), 所以这里可以直接调 decideOnEnvRawLocked —— 它的契约正是
 *     "调用方已持有 m_agentMutex"。**绝不能**改成调用 aiThinkForAgentRaw: 那会再拿一次
 *     同一把非递归锁 ⇒ 自锁死锁 (这条注释就是为了拦住那次"看起来更省事"的改动)。
 *
 * 三件必须做的事 (每件都对应一个具体的坏结果):
 *   1. **角色换成对手那一方**: 评估模式下 A 是学习者、B 是冻结方; 学习方的探索里问的是
 *      B, 所以这一手要按 B 的角色判 (实例选择/搜索学习掩码都读它)。忘了换的后果是
 *      评估模式下 B 被问到时**用了常驻实例或允许学习** —— 冻结失效且没有读数。
 *   2. **m_opponentQueryDepth +1**: 让 preTrainThenDecide 与 searchLearningEnabled 在
 *      查询期间一律拒绝学习 (见这两处的注释)。
 *   3. **失败计数**: 问不到 (无效 Step) 时计一次, 由探索回退到自对弈 —— 静默回退会让
 *      "对手参数没生效"看起来与"对手参数没开"一模一样。
 */
Step ChessBoard::opponentStepForRollout(AgentType type, int turn)
{
    m_opponentQueryCount.fetch_add(1);
    const SideRole saved = m_sideRole;
    setSideRole(saved == SIDE_LEARNER ? SIDE_FROZEN : SIDE_LEARNER);
    m_opponentQueryDepth++;
    const Step s = decideOnEnvRawLocked(turn, type);
    m_opponentQueryDepth--;
    setSideRole(saved);
    if (!s.valid) {
        m_opponentQueryUnmatched.fetch_add(1);
    }
    return s;
}

/* ================================================================
 *  preTrainThenDecide - 走子前的"先探索环境 + 预训练" (仿 snakeAI)
 *
 *  snakeAI 的每个 Agent::xxxAction() 都是三步: 先把当前状态记下来, 再从当前状态
 *  出发用探索策略滚若干步、用这批新鲜经验在线训练一次, 最后才基于当前状态做决策。
 *  这里把同一套流程套在所有 agent 上 —— 有监督式的 agent (Alpha-Beta / MCTS)
 *  的 exploreAndTrain() 是空实现, EVAB 则把探索结果蒸馏回评估网络, 所以调用它对
 *  它们无害; 而且探索全程用 moveForward/moveBack 试走并原样回退, 不会改动真棋局。
 * ================================================================ */
std::string ChessBoard::preTrainThenDecide(AgentBase *agent, int color)
{    if (agent == nullptr) {
        emitStage(QStringLiteral("① 搜索 / 决策"));
        return std::string();
    }
    /*
       [2026-10 用户报] "不勾选 rollout 不能显示损失曲线, MoE 负载直方图显示也不正常"。
       这两条的根因是同一个: 界面上那两个读数都挂在 **aiExploreInfo 这个信号**上
       (探索标签直接写它; 自检 worker —— 其中包含 MoE 累计快照 —— 由它那一条连接触发
       刷新), 而下面三条"本手不训练"的出口原来**从不 emit**。于是关掉
       "走子前先探索+预训练"之后: 标签永远停在 "-", 自检面板/MoE 直方图停在旧读数或
       "尚无前向" —— 而 agent 明明还在搜索 (推理前向一直在走), 用户只能读成"坏了"。
       这里把"为什么没训练"报给界面。注意: 这三条**没有训练**, 所以没有损失可报
       (不上报 trainLossSample 不是漏了, 是本来就没有)。
    */
    auto reportNoTraining = [this](const QString &why) {
        {
            QMutexLocker locker(&m_infoMutex);
            m_lastExploreInfo = why.toStdString();
        }
        emit aiExploreInfo(why);
    };
    /*
       ---- P1: "正在问对手一手"期间不许探索/训练 ----
       问对手 = 走一次它的决策协议 (decideOnEnvRawLocked), 而那条路也会走到本函数。
       不拦住的话, "问对手一手"会让对手在**学习方的探索过程中**自己再探索 + 训练一次:
       对手的权重被悄悄改了 (评估模式当场失效), 而且会无限递归 (对手的探索又要问它的
       对手)。所以查询期间直接返回 —— 问对手**只要它的着法**, 不要它的学习。
       ⚠ 这一条**故意不往界面报**: 它是学习方探索内部的一次嵌套查询 (每问一手都会走到),
       报出来会把探索标签刷成"对手查询…", 把真正的探索说明顶掉。
    */
    if (m_opponentQueryDepth > 0) {
        m_opponentQueryLearnBlocked.fetch_add(1);
        return std::string("对手查询: 只取着法, 不探索不训练");
    }
    if (!m_preTrainEnabled.load()) {
        emitStage(QStringLiteral("① 搜索 / 决策"));
        reportNoTraining(QStringLiteral("已关闭（\"走子前先探索+预训练\"没勾选：本手不跑 rollout；"
                                        "支持\"从自己的搜索学一次\"的 agent (SAC/PPO/DQN+AB) "
                                        "仍会每手学一次）"));
        return std::string("探索+预训练: 已关闭");
    }
    /*
       ---- 对弈模式的闸门 (P0-a) ----
       评估模式 (只让 A 方学) 与"只对弈不学习"模式下, 这一手**不做**在线更新。
       闸门放在这里而不是放在界面那个勾选框上: 后者只是"用户想不想训", 而这里是
       "本场对局的语义允不允许训" —— 两者都在, 取与。理由见 chessboard.h 的 MatchMode。
    */
    if (!perMoveLearningEnabled()) {
        m_matchLearningBlocked.fetch_add(1);
        emitStage(QStringLiteral("① 搜索 / 决策 (本场对局禁用在线学习: %1)")
                      .arg(matchModeName(m_matchMode.load())));
        reportNoTraining(QStringLiteral("本场对局禁用在线学习（%1）：本手不训练，损失曲线不会有新点")
                             .arg(matchModeName(m_matchMode.load())));
        return std::string("探索+预训练: 本场对局模式已禁用 (评估/只对弈模式)");
    }
    const int steps = m_preTrainSteps.load();
    if (steps <= 0) {
        /* 步数设成 0 等价于关掉探索 (界面上允许这么设, 用来做对照) */
        emitStage(QStringLiteral("① 搜索 / 决策 (探索步数=0)"));
        reportNoTraining(QStringLiteral("已关闭（探索步数=0：本手不跑 rollout；"
                                        "SAC 那几支\"从自己的搜索学一次\"不受步数控制，"
                                        "PPO 的决策样本要步数>0 才开）"));
        return std::string("探索+预训练: 已关闭 (步数=0)");
    }
    emitStage(QStringLiteral("① 探索环境 + 预训练 (≤%1 步)").arg(steps));
    /*
       ---- P1: 把"对手在这个局面上会怎么走"交给探索 ----
       默认 budget = 0 ⇒ 探索里对手那一半仍然由学习方自己的策略产生, 与改动前**逐字相同**。
       打开的条件有四条, 每条都对应一个"不打开"的正当理由:
         * 开关与预算 (用户没开 / 预算是 0);
         * **正在对弈** —— 只有对局循环知道对手是谁 (m_rolloutOpponentType);
         * 那一手是不是在问对手 (m_opponentQueryDepth, 否则递归);
         * 对手类型是不是一个**有决策分支**的 agent —— 哨兵 AGENT_MCTS 表示"没有对手"
           (人机对战), 那时保持自对弈。MCTS 自己作为对手类型是合法的, 所以哨兵用它
           与"真选了 MCTS 当对手"共用同一个值, 判据落在 m_matchRunning 上 (见上面第二条)。
    */
    OpponentPolicy opp;
    if (m_opponentInRollout && m_opponentRolloutPlies > 0
        && m_matchRunning.load() && m_opponentQueryDepth == 0) {
        const AgentType oppType = m_rolloutOpponentType;
        opp.budget = m_opponentRolloutPlies;
        opp.name = agentDisplayName(oppType).toStdString();
        opp.stepFor = [this, oppType](int turn) -> Step {
            return opponentStepForRollout(oppType, turn);
        };
    }
    const bool trained = agent->exploreAndTrain(color, steps, opp);
    std::string info = agent->getExploreInfo();
    if (info.empty()) {
        info = trained ? "已预训练" : "无需预训练 (该 agent 没有在线可训练参数)";
    }
    /*
       上报这次在线训练的损失 (界面的"训练损失曲线")。不上报损失的 agent 返回 NaN
       (见 AgentBase::getLastTrainLoss), 曲线控件会直接丢弃这个点 —— 所以这里不需要
       区分"是 0"和"没上报", 用 isfinite 判断即可。
    */
    {
        const float loss = agent->getLastTrainLoss();
        if (std::isfinite(loss)) {
            emit trainLossSample((double)loss, QString::fromStdString(agent->getName()),
                                 m_trainSampleNo.fetch_add(1) + 1);
        }
    }
    {
        QMutexLocker locker(&m_infoMutex);
        m_lastExploreInfo = info;
    }
    /*
       用信号把说明送到界面, 而不是让 GUI 线程去读 m_lastExploreInfo ——
       这里在 AI 工作线程, 直接读同一个 std::string 是数据竞争 (A7 那一类)。
    */
    emit aiExploreInfo(QString::fromStdString(info));
    emitStage(QStringLiteral("② 搜索 / 决策"));
    return info;
}
