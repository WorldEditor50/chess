/*
 * chessboard_think.cpp —— **决策主链** (2026-11 结构优化 · 阶段 1 / P2)
 *
 * 从 `chessboard.cpp` 搬出来的是"一手棋怎么算出来"的整条链:
 *   aiThink → aiThinkRaw → aiThinkRawLocked / aiThinkForAgent(Raw) → decideOnEnvRawLocked
 *   外加人机那条路 (humanTurnAiMoveForTest / humanEndChannel / notifyHumanGameEnd)
 *   与合法性闸门 (legalStepOrFallback)。
 *
 * 链里那 46 个 `bgThink_*` / `bgDecide_*` 是阶段 0.5 从两个 500 行的 switch 里逐字抽出来的
 * 每支 agent 一个分支函数 (当时同文件, 现在同 TU) —— 它们必须与这里的主链住在一起,
 * 否则"这个类型走哪条分支"又要跨文件读。
 *
 * ⚠ 两条契约 (原文, 一字未改):
 *   · 这些函数**都要求调用方已持有 m_agentMutex**;
 *   · `env` 已经是当前局面 (本 TU 不负责摆棋, 那是 aiThinkForAgentRaw 的事)。
 *
 * 本 TU **不**负责: 棋局状态机 (chessboard_gameflow.cpp) / 对打 (待搬) /
 *                  建实例与权重存取 (待搬) / 诊断 (chessboard_diagnostics.cpp)。
 * 依赖:        chessboard.h + chessboard_internal.hpp + 各 agent 的完整类型
 *              (决策要 new 出对应类 / 调它们的方法 ⇒ 前向声明不够)
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "bcagent.hpp"            /* 行为克隆胶水层 (人机路径那几步要用) */
#include "rl/bc_auto.hpp"
#include "rl/weightio.hpp"        /* 改道: 决策期间不落盘 */
#include "rl/sparse_moe.hpp"
#include "rl/mixed_opponents.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <chrono>
#include <memory>
#include <string>


/* ================================================================
 *  aiThink - 使用当前选中的 agent 类型决策
 *
 *  这里是"决策 -> 合法性闸门"两步里的第一步: 那个大 switch 现在在 aiThinkRaw 里,
 *  结果统一过一遍 legalStepOrFallback (见它的注释)。
 * ================================================================ */
Step ChessBoard::aiThink(int color)
{
    /*
       ---- 人机对战: AI 固定是"冻结的对手" (P0-b) ----
       为什么必须在这里填角色: 在它之前, 人机这条路**完全绕过**了对弈模式 ——
       用户把模式设成"评估对局 / 只对弈不学习", 然后跟 AI 下棋, AI 照常每手训练,
       界面上一个字都没说 (一个控件两种语义)。
       语义定成"人 = 学习者(A), AI = 冻结的对手(B)": 因为人机对战里**人的棋力不会被
       这个程序改变**, 所以"待评估的那一方"只能是人。于是:
         * 训练模式   : 双方都能学 ⇒ AI 照旧 (与改动前一致);
         * 评估模式   : 只让人学 —— 人没有可训练参数 ⇒ AI 不学 (等价于"只对弈");
         * 只对弈模式 : AI 不学。
       AI 执黑是 process() 的既有约定 (见那里的 aiThink(Stone::COLOR_BLACK))。
       ⚠ 这里**委托**给 humanTurnAiMoveForTest, 一份实现两处用: 否则测试钩子与生产
         路径会各写一遍, 而"两处各写一遍"正是本工程反复栽跟头的地方 (SAC 掩码漏改那次)。
    */
    return humanTurnAiMoveForTest(color);
}

/*
 * humanTurnAiMoveForTest - 测试钩子: 走一次人机对战的 AI 决策 (P0-b)
 *
 * 与 process() 里那一步逐行相同 (先填角色、再 aiThinkRaw), 见 chessboard.h 的说明。
 * 存在的唯一理由是"人机路径受不受对弈模式约束"必须能被测试钉住 —— 而 aiThink 是私有。
 */
Step ChessBoard::humanTurnAiMoveForTest(int color)
{
    const double t0 = dbgNowMs();
    dbgLog(QStringLiteral("aiThink 开始 (color=%1, agent=%2)")
               .arg(color).arg(agentDisplayName(m_agentType)));
    setSideRole(sideRoleForHumanGame());
    const Step step = aiThinkRaw(color);
    /*
       ---- [2026-10 用户口径] 人机对战里也要能"顺便克隆" ----
       用户口径要的就是"与人类棋手对弈时照常做行为克隆" (老师来自下拉框, 与人无关)。
       时机: **决策之后**、落子之前 —— 此刻 `chess` 还是"AI 要走的那一步"的原局面,
       正是那条样本的定义 (学生=AI 的局面 + 下拉框那一档 AB 在该局面的着法)。
       为什么在 humanTurnAiMoveForTest 而不是 aiThinkRaw 里: 这个函数是**两份实现共用**
       的那一份 (aiThink 与测试钩子都委托给它), 放这里人机路径不会漏、测试也覆盖得到。
       三个闸门 (老师>0 / 训练模式 / 这一支能做学生) 都在 bcSampleForHumanTurn 里。
    */
    bcSampleForHumanTurn(m_agentType, color);
    const double waited = dbgNowMs() - t0;
    dbgWait(QStringLiteral("aiThink 结束 (valid=%1)").arg((int)step.valid), waited);
    return legalStepOrFallback(color, step, agentDisplayName(m_agentType));
}

/* ================================================================
 *  notifyHumanGameEnd - 把"人机这一局的结果"交给当前 agent
 * ================================================================
 *
 * 洞的形态、为什么必须有它、以及闸门口径见 chessboard.h 的同名声明 (那里是唯一的
 * 说明处)。这里是三件事的实现要点:
 *
 *  1. **闸门只有一处**: `updateEnabledForSide(sideRoleForHumanGame())` —— 与两条在线
 *     学习路径同一个判据。人机里 AI 固定是 SIDE_FROZEN, 所以"评估对局 / 只对弈不学习"
 *     下这条反馈不写 (那两个模式承诺"权重也不变", 而挂终局会立刻触发一次 learnBatch)。
 *  2. **锁**: 要改 agent 的回放池 (还可能做一次 learnBatch), 与"决策 / 权重保存 /
 *     后台训练同步回主 agent"共用 `m_agentMutex`。调用方不持有棋盘 mutex, 锁序与别处
 *     一致。对局线程 / GUI 线程都会调它 (三个终局点分别在 process() 与人落子的那条路)。
 *  3. **agent 决定接不接**: 三支 SAC+AZ、DQN+MCTS (MoE+TB 专家) 与 **PPO 三支**
 *     会接 (把终局挂到最后一条真实决策样本上, 幂等); 纯搜索与没有 decision 样本的
 *     rollout 系 agent 默认 no-op 返回 false。
 *     **返回 false 必须打日志** ——
 *     否则这条通道会静默地什么都不做, 而"没生效"与"没输过"在读数上长得一样。
 */
/*
 * ================================================================
 *  humanEndChannel - 人机终局反馈: 这个 agent 归哪一类 (2026-10, 见头文件)
 * ================================================================
 * 写成**显式名单**而不是"默认归某一类": 新增一个 agent 类型时, 默认归类会让它静默地
 * 落到"无需反馈"那一档 —— 而"这一支到底学不学、有没有可挂的样本"是必须逐支想清楚的事
 * (这正是 2026-10 那次"PPO 被说成纯搜索"的根因: 它落在了一个**凑合**的默认分支上)。
 * 名单里每一支的机制依据:
 *   PureSearch        : AgentBase 没有可训练参数 (AB 各档按深度, MCTS 无权重);
 *   RealSample        : 实现了 notifyGameResult 且保留 decision 样本 (SAC 三支 +
 *                       DQN+MCTS MoE + **PPO 三支** (2026-10 起 learnFromSearchStep
 *                       会存"真实决策样本", 终局回填挂到它上面));
 *   Rollout           : 在学, 但样本是"从某局面滚出去的一串" —— DQN / DQN+AB / EVAB /
 *                       SAC 还原版两支 (后两支同样没有 decision 样本这条通道)。
 */
ChessBoard::HumanEndChannel ChessBoard::humanEndChannel(AgentType type)
{
    switch (type) {
    case AGENT_ALPHABETA:
    case AGENT_AB_L1:
    case AGENT_AB_L2:
    case AGENT_AB_L3:
    case AGENT_MCTS:
        return HUMAN_END_PURE_SEARCH;
    case AGENT_SACAZ:
    case AGENT_SACAZ_MOE:
    case AGENT_SACAZ_MOE_MLP:
    case AGENT_DQNMCTS_MOE:
    /*
       [2026-10] **PPO 三支也接终局回填**了: learnFromSearchStep 会把每手真实决策
       存成一条软目标样本, notifyGameResult 把局终 ±1 写到"最后一条"上 (与 SAC 同一
       条通道)。以前这里把 PPO 归在 Rollout 那一类, 于是"人把 AI 将死"的那一局输赢
       被直接丢掉 —— 用户报"没有 LOSS 曲线"时, 这正好是最后一环。
    */
    case AGENT_PPOMCTS:
    case AGENT_PPOMCTS_MLP:
    case AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 新骨干: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-11 O17] 共享 trunk: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-11] MLP 专家 + 思维链: 同一个类, 终局回填通道逐字相同 (档位不影响这条通道) */
    case AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同一个类, 终局回填通道逐字相同
       (奖励口径不影响这条通道; 回填的终局值会经 terminalRewardScale 缩放, 与其它路径同一式) */
    case AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_TOKMOE_KILL:
    /* [2026-12] 循环深度: 同一个类, 终局回填通道逐字相同 */
    case AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 终局回填通道逐字相同 (档位不影响这条通道) */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        return HUMAN_END_REAL_SAMPLE;
    /* 显式列出而不是 default: 见上面的理由 (新增一支时编译器会提醒这里要想一次) */
    case AGENT_PG:
    case AGENT_DQN:
    case AGENT_DQNMCTS:
    case AGENT_EVAB:
    case AGENT_DQNAB:
    case AGENT_SACAZ_OLD:
    case AGENT_SACAZ_OLD_MOE:
        return HUMAN_END_ROLLOUT;
    }
    return HUMAN_END_ROLLOUT;
}

bool ChessBoard::notifyHumanGameEnd(int result)
{
    if (result == Chess::RESULT_ONGOING) {
        return false;      /* 还有棋可走: 三个调用点都不会传它, 这是兜底 */
    }
    /*
       ---- 人机这一局结束 ⇒ 解除"对弈期间权重不落盘" (2026-10) ----
       放在**所有提前 return 之前**: 下面有好几条"本模式下不写学习回路"的提前返回,
       把解除写在后面就会漏掉它们 —— 而漏掉的表现是"这一局之后权重再也不落盘",
       直到退出为止 (不崩、不报错, 只是盘上的临时文件从此不再更新)。
       放在这里也保证"凡终局都解除": 人走的那一手将死 / AI 被将死 / 和棋三条路都经过
       本函数 (见 mousePressEvent 与 process 的调用点)。
    */
    setHumanGameInProgress(false);
    const char *resText = (result == Chess::RESULT_RED_WIN)   ? "红胜 (人赢了)"
                        : (result == Chess::RESULT_BLACK_WIN) ? "黑胜 (AI 赢了)"
                        : (result == Chess::RESULT_DRAW)      ? "和棋"
                                                              : "未知结果";
    if (!updateEnabledForSide(sideRoleForHumanGame())) {
        m_humanEndMissed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: 本模式 (%2) 下不写入学习回路 —— "
                              "评估/只对弈要的是权重也不变")
                   .arg(QString::fromUtf8(resText), matchModeName(m_matchMode.load()));
        return false;
    }

    /* AI 执黑是 process() 的既有约定; 终局反馈挂在**它**那一方最后那次决策上 */
    const int aiColor = Stone::COLOR_BLACK;
    /*
       ---- [2026-10] "没有这条通道" 必须**分成三类**说清楚, 不能一句话盖过去 ----
       原来的代码把纯搜索 (AB / MCTS) 与 rollout 系 (DQN / EVAB) 合成一类, 日志
       于是打出 "PPO+MCTS 没有终局通道 (纯搜索 / 终局值随 rollout 进池的那几支), 无需反馈"。
       用户当场指出来: **PPO+MCTS 不是纯搜索, 它在学**。那句话有三个问题:

         1. **事实错**: PPO 有可训练参数, 而且每手都在学 (走子前 `exploreAndTrain` ->
            `learnSelfPlay`; 自对弈那条路还会 `commitEpisode` 进池)。把它与 AB/MCTS
            并列会让人以为人机对弈这一局白下了;
         2. **机制说反了一半**: rollout 的终局值确实进得去 —— 但只在**它自己的 rollout
            走到终局**时 (agentrollout 在 `done` 时把 r 换成走子方视角的 ±1,
            `ppomcts_agent.cpp` 的 `terminalReward`)。而**结束这一局的那一手是"人"走的**,
            AI 最后那次决策样本的终局值只是 `-V(s')` 自举 (同文件
            `exploreAndTrain` 里"自举: V(s_end+1) …"那一段), 真实胜负**不会**回填到它身上;
            [2026-10 更新] PPO 三支现在也有 "真实决策样本" 通道了 (learnFromSearchStep),
            所以它们归 REAL_SAMPLE, 这句历史描述只对 DQN / EVAB / DQN+AB 那一档成立;
         3. 于是"无需反馈"是**结论性措辞**, 而正确的说法是"这条通道对它们**不适用**,
            因为池里没有可挂的"真实决策样本" —— 它们的学习发生在自对弈/rollout 里。

       所以判据换成"**这个 agent 到底学不学**" —— 现在由 `humanEndChannel(AgentType)`
       (纯函数, 见本文件上面的实现与 chessboard.h 的声明) 一次给出三档之一:
         * 不学 (AB 各档 / MCTS) -> 保持原话;
         * 在学但样本来自 rollout -> 单独一条日志, 并如实说明"这一局的胜负只经由
           `-V(s')` 间接进去".
       ⚠ 与"DQMCTS_MOE 也有这条通道"同一类教训: 把不同机制压成一句话, 只会让排查走错方向。
    */
    const bool channelClass = (humanEndChannel(m_agentType) == HUMAN_END_REAL_SAMPLE);
    /* 纯搜索那一档 (没有可训练参数) 由**类型**决定 —— 与实例建没建出来无关 */
    const bool pureSearchClass = (humanEndChannel(m_agentType) == HUMAN_END_PURE_SEARCH);
    bool instanceExists = false;

    bool taken = false;
    {
        std::lock_guard<std::mutex> agentLock(m_agentMutex);
        AgentBase *agent = nullptr;
        switch (m_agentType) {
        /*
           只有"有真实决策样本"这一类的七支会接 (见 humanEndChannel): 它们实现了
           `notifyGameResult`, 池里也真的存了那种样本。其余类型的默认实现返回 false
           已经表达了"接不住" —— 那一句日志由 humanEndChannel 分类决定怎么写。
        */
        case AGENT_SACAZ:         agent = m_sfSACAZ;         break;
        case AGENT_SACAZ_MOE:     agent = m_sfSACAZMoe;      break;
        case AGENT_SACAZ_MOE_MLP: agent = m_sfSACAZMoeMlp;   break;
        /* DQN+MCTS (MoE+TB 专家): 独立类, 池里的 decision 样本由终局回填 (幂等) */
        case AGENT_DQNMCTS_MOE:   agent = m_sfDQNMCTSMOE;    break;
        /* [2026-10] PPO 三支: learnFromSearchStep 存的 "真实决策样本" 同样接终局回填 */
        case AGENT_PPOMCTS:       agent = m_sfPPOMCTS;       break;
        case AGENT_PPOMCTS_MLP:   agent = m_sfPPOMCTSMLP;    break;
        /* [2026-11] MLP 专家 + 思维链: **自己的**实例 (与 mlp 那一支不是同一个对象,
           拿错就会把终局值写进另一支的样本池) */
        case AGENT_PPOMCTS_MLP_COT: agent = m_sfPPOMCTSMLPCot; break;
        /* [2026-11] MLP 专家 + 贪婪杀敌: **自己的**实例 (奖励旋钮是实例成员, 拿错就会把
           终局值写进另一支的样本池, 而且那条样本的目标还带着对方的奖励口径) */
        case AGENT_PPOMCTS_MLP_KILL: agent = m_sfPPOMCTSMLPKill; break;
        /* [2026-11] token-MoE + 贪婪杀敌: 自己的实例 (拿错就会把终局值写进基座的样本池) */
        case AGENT_PPOMCTS_TOKMOE_KILL: agent = m_sfPPOMCTSTokMoeKill; break;
        case AGENT_PPOMCTS_CONV:  agent = m_sfPPOMCTSConv;   break;
        /* [2026-10 第五轮] 新骨干: 同一个类, 池里的 decision 样本同样由终局回填 */
        case AGENT_PPOMCTS_SEQMLP: agent = m_sfPPOMCTSSeqMlp; break;
        /* [2026-10 第五轮] token 级 MoE: 同上 */
        case AGENT_PPOMCTS_TOKMOE: agent = m_sfPPOMCTSTokMoe; break;
        /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同上 */
        case AGENT_PPOMCTS_SEQPLAIN: agent = m_sfPPOMCTSSeqPlain; break;
        /* [2026-11 O17] 共享 trunk: 同上 */
        case AGENT_PPOMCTS_TOKMOE_SHARED: agent = m_sfPPOMCTSTokMoeShared; break;
        /* [2026-12] 循环深度: 自己的实例 (拿错会把终局值写进另一支的样本池) */
        case AGENT_PPOMCTS_SEQLOOP: agent = m_sfPPOMCTSSeqLoop; break;
        /* [2026-12-18] MoE conv 专家 + 思维链: 自己的实例 (与 AGENT_PPOMCTS_CONV 不是同一个对象) */
        case AGENT_PPOMCTS_CONV_MOE_COT: agent = m_sfPPOMCTSConvMoeCot; break;
        default:                                             break;
        }
        instanceExists = (agent != nullptr);
        if (agent != nullptr) {
            taken = agent->notifyGameResult(result, aiColor);
        }
    }

    if (taken) {
        m_humanEndFed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: 已交给 %2 —— 它最后那一步的决策样本"
                              "按此改写 (done + 终局奖励), 并已更新一次")
                   .arg(QString::fromUtf8(resText), agentDisplayName(m_agentType));
    } else if (pureSearchClass) {
        m_humanEndMissed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: %2 是纯搜索 agent (没有可训练参数), "
                              "这一局的胜负对它没有意义 —— 无需反馈")
                   .arg(QString::fromUtf8(resText), agentDisplayName(m_agentType));
    } else if (!channelClass) {
        /*
           ---- [2026-10] rollout 系 (PPO / DQN / DQN+AB / EVAB) 单独一条 ----
           它们**在学**, 只是"学习"发生在自对弈/rollout 里: 池里的样本是它自己从某个
           局面滚出去的那一串, 而**结束这一局的那一手是"人"走的** ⇒ 它最后那次真实决策
           的终局值只能由 `-V(s')` 自举 (见 ppomcts_agent.cpp 的自举那一段), 真实胜负
           不会回填。
           这与 SAC 那三支的差别是**有没有存"真实决策样本"可挂**, 不是"学不学"。
        */
        m_humanEndMissed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: %2 **在学** (每一手都在学), 但它池里没有"
                              "\"真实决策样本\"可挂 —— 这一局的胜负不会回填到它最后那一步, "
                              "只经自举 -V(s') 与后续 rollout/自对弈间接进入学习回路 "
                              "(SAC 那几支存了决策样本, 所以它们能回填; 这是两支口径的差别)")
                   .arg(QString::fromUtf8(resText), agentDisplayName(m_agentType));
    } else if (!instanceExists) {
        m_humanEndMissed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: %2 还没有实例 (这一局它一步没走过), 无需反馈")
                   .arg(QString::fromUtf8(resText), agentDisplayName(m_agentType));
    } else {
        m_humanEndMissed.fetch_add(1);
        qInfo().noquote()
            << QStringLiteral("[human] 终局 %1: %2 没有可挂的真实决策样本 "
                              "(learnFromSearch 关着 / 这局还没走过一手) —— "
                              "这一局的输赢没有进学习回路")
                   .arg(QString::fromUtf8(resText), agentDisplayName(m_agentType));
    }
    return taken;
}

/* ================================================================
 *  legalStepOrFallback - 决策输出的合法性闸门
 *
 *  为什么要有它: agent 的搜索在若干局面下会返回**默认构造**的 Step
 *  (valid=false, id=0, pos=(0,0)), 而调用方一律把 valid=false 读成"这一步真无棋
 *  可走" -> 直接判走棋方负。用户 2026-09 的报障就是这么来的:
 *      [arena] agent(0) 返回无效走法 (第 6 局第 55 手): valid=0 id=0 pos=(0,0)->(0,0),
 *              仍有 1 个合法走法, 已兜底
 *  根因已修在源头 (ABAgent 在"每一步都输"时不再丢掉候选; MCTS 系在"根有合法走法
 *  但一个孩子都没展开"时不再返回空 Step), 但这类错误的**形状**会在每个 agent、
 *  每个新分支里重复出现, 而后果 (无中生有地判负) 比"走一步不理想的棋"严重得多。
 *  所以在这里再加一道统一闸门:
 *    * 无效走法 + 棋盘上还有合法走法 -> 取第一个合法走法兜底, 并打一行日志,
 *      **带上是谁返回的** (原来那条日志只报 agent 编号, 排查时要回去数枚举);
 *    * 真的无棋可走 -> 原样返回无效 Step, 由调用方判负 (这是唯一正确的语义)。
 *
 *  时机刻意选在"决策之后、落子之前", 所以它不能改棋盘: 只做一次 sample() (纯读),
 *  用完立刻把 Step 还回对象池。
 * ================================================================ */
Step ChessBoard::legalStepOrFallback(int color, const Step &step, const QString &who)
{
    if (step.valid) {
        return step;
    }
    dbgLog(QStringLiteral("legalStepOrFallback: 收到无效走法, 正在等棋盘锁 (who=%1)").arg(who));
    const double tw = dbgNowMs();
    std::vector<Step *> legal;
    {
        QMutexLocker locker(&mutex);
        dbgWait(QStringLiteral("legalStepOrFallback: 拿到棋盘锁"), dbgNowMs() - tw);
        chess.sample(color, legal);
    }
    Step fallback;
    if (!legal.empty()) {
        qWarning().noquote()
            << QStringLiteral("[gate] %1 返回无效走法 (id=%2 pos=(%3,%4)->(%5,%6)), "
                              "棋盘上仍有 %7 个合法走法, 已用第一手兜底")
                   .arg(who)
                   .arg(step.id)
                   .arg(step.pos.x).arg(step.pos.y)
                   .arg(step.nextPos.x).arg(step.nextPos.y)
                   .arg((int)legal.size());
        fallback = *legal[0];
    }
    Steps::instance().put(legal);
    return fallback;
}

Step ChessBoard::aiThinkRaw(int color)
{
    /*
       [2026-11 O11] **锁策略与 aiThinkForAgentRaw 收敛成同一套**:
       一次 `m_agentMutex` 包住"复制 env + 整段决策"。

       原来这里是"锁内复制 env, 锁在复制之后结束", 然后每个 case 各自再拿一次同一把锁
       —— 中间留了一个**没有锁的窗口**。那个窗口不是理论问题: `env` 是所有 agent 共用的
       试走棋盘, 两条决策路径 (人机 processThread 与对弈线程) 可以并发, 于是 A 复制完 env
       之后、还没拿到 case 锁时, B 可以复制 env 并先在它上面搜一遍 ⇒ **A 拿着 B 的局面
       做决策**。表现是"AI 在一个人机对局里走出对弈局的着法", 而两边都不报错。

       现在与 `aiThinkForAgentRaw` 逐字同构: 本函数只做"拿锁 + 复制 + 转发", 真正的
       switch 在 `aiThinkRawLocked()` 里 (契约: 调用方已持有 m_agentMutex)。
       原来那 19 处 case 内的 `lock_guard` 随之删除 —— 它们在新结构下会**自锁死**
       (std::mutex 非递归)。锁粒度只变大、不缩小: "决策全程串行"本来就是这套代码的口径
       (见 aiThinkForAgentRaw 的同一段说明)。
    */
    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    const double tw = dbgNowMs();
    dbgWait(QStringLiteral("aiThinkRaw: 拿到 env 锁 (复制棋盘)"), dbgNowMs() - tw);
    env = chess;
    return aiThinkRawLocked(color);
}

/* ============================================================================
 *  [2026-11 结构优化 · 阶段 0.5] 思考主链的 23 个分支 (声明见 chessboard.h)
 * ============================================================================
 *  `aiThinkRawLocked` 原来是一个 543 行的函数, 其中 500 多行是**一个**
 *  `switch (m_agentType)`。每个 case 自成一体、只读 color 与成员 => 逐字搬成
 *  23 个成员函数, switch 本体收缩成一张转发表。
 *
 *  ⚠ 参数名刻意与原来的局部变量同名 (color) => 分支体**一个字符都没改**。
 *  ⚠ 这条链是思考/决策热路径: 改动后必须 test_match 全绿。
 * ============================================================================
 */

/*
 * aiThinkRawLocked 的 AGENT_ALPHABETA / AGENT_AB_L1 / AGENT_AB_L2 / AGENT_AB_L3 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_AlphaBeta(int color)
{
    /*
       Agent 以前声明成函数内的 static, 于是它只在第一次调用时构造, 永远绑定
       在"当时那个 env" 上 —— 一旦出现第二个 ChessBoard (或 env 先被销毁),
       就是悬垂引用。ABAgent 本身只是一个引用 + 一个深度整数, 每步新建的代价
       可以忽略。
       锁: Alpha-Beta 与 MCTS 没有"网络"可保护, 但它们**在这张共用的 env 上
       搜索** (moveForward/moveBack 会改 env.history), 所以同样要持锁 ——
       否则与上面那段注释里说的读者/写者撞在一起。
       深度按**类型**取 (三档弱等级 = 深度 1/2/3, AGENT_ALPHABETA = AB_DEPTH):
       状态条上印的必须是**实际用于搜索的那个深度** —— 以前三处都写死 AB_DEPTH,
       于是选了别的等级时状态条会报一个假数字。
    */
    const int depth = abDepthOf(m_agentType);
    emitStage(QStringLiteral("① 搜索 / 决策 (Alpha-Beta 深度 %1)").arg(depth));
    ABAgent abAI(env, depth);
    return abAI.getBestMove(color);
}

/*
 * aiThinkRawLocked 的 AGENT_MCTS 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_MCTS(int color)
{
    /* 蒙特卡洛树搜索 (同样在共用的 env 上搜索, 见 AB 分支的说明) */
    emitStage(QStringLiteral("① 搜索 / 决策 (MCTS %1 次模拟)").arg(MCTS_SIMS));
    MCTS mctsAI(env, 1.414f);
    return mctsAI.findBestMove(color, agentSimsOf(AGENT_MCTS));
}

/*
 * aiThinkRawLocked 的 AGENT_PG 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PG(int color)
{
    /* Policy Gradient: 按概率分布采样 */
    /* 与后台训练线程互斥: 训练线程会在同一把锁内 loadPolicy() 改写网络权重 */
    if (m_sfPG == nullptr) {
        m_sfPG = new PGEagent(env, 64, 0.9f, 0.01f, 1.0f);
        applyPgTruncationReward(*m_sfPG);
        auto it = s_weightPaths.find(AGENT_PG);
        if (it != s_weightPaths.end())
            m_sfPG->loadPolicy(it->second);
    }
    preTrainThenDecide(m_sfPG, color);   /* 先探索环境+预训练, 再决策 */
    return m_sfPG->selectMove(color, false); /* false = greedy/deterministic */
}

/*
 * aiThinkRawLocked 的 AGENT_DQN 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_DQN(int color)
{
    /* Deep Q-Network: argmax Q-value */
    if (m_sfDQN == nullptr) {
        m_sfDQN = new DQNAgent(env, 64, 0.99f, 0.001f, 1.0f);
        auto it = s_weightPaths.find(AGENT_DQN);
        if (it != s_weightPaths.end())
            m_sfDQN->loadModel(it->second);
    }
    preTrainThenDecide(m_sfDQN, color);
    return m_sfDQN->selectMove(color, false); /* false = no exploration */
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS(int color)
{
    /* PPO + MCTS (AlphaZero风格): argmax */
    if (m_sfPPOMCTS == nullptr) {
        m_sfPPOMCTS = makePpomctsAgent(env);   /* 骨干 + 位置编码一处给全, 见 makePpomctsAgent */
        applyPpoBalance(*m_sfPPOMCTS);
        auto it = s_weightPaths.find(AGENT_PPOMCTS);
        if (it != s_weightPaths.end())
            m_sfPPOMCTS->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTS, color);
    /* [2026-10] finishDecisionSearchPPO: 勾选框关着时每手从自己的搜索学一次
       (π_MCTS 软目标) + 损失上报; 勾选框开着时由 above 的 rollout 那条路径学。
       见 chessboard.h 的 finishDecisionSearchPPO 说明。 */
    return finishDecisionSearchPPO(m_sfPPOMCTS, [&] {
        return m_sfPPOMCTS->selectMove(color, agentSimsOf(AGENT_PPOMCTS), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_MLP 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_MLP(int color)
{
    /* 同一个算法, 骨干 = 稀疏 MoE + MLP 专家 (E=8 top-2); 见 aiThinkRaw 的同一支 */
    if (m_sfPPOMCTSMLP == nullptr) {
        m_sfPPOMCTSMLP = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
        applyPpoBalance(*m_sfPPOMCTSMLP);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSMLP->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSMLP, color);
    return finishDecisionSearchPPO(m_sfPPOMCTSMLP, [&] {
        return m_sfPPOMCTSMLP->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_MLP_COT 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_MLP_COT(int color)
{
    /*
       [2026-11] 同一个算法、同一个类/同一个骨干 (稀疏 MoE + MLP 专家 E=8 top-2),
       差别只有默认开着第一档思维链档位 ⇒ 构造必须走 makePpomctsMlpCotAgent:
       手抄一遍参数的老路是"结构对了、档位却没开", 而档位不进权重文件, 载入/对弈
       全都不会报错 (只有读数少一节)。见 aiThinkRawLocked 的同一支。
    */
    if (m_sfPPOMCTSMLPCot == nullptr) {
        m_sfPPOMCTSMLPCot = makePpomctsMlpCotAgent(env);
        applyPpoBalance(*m_sfPPOMCTSMLPCot);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP_COT);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSMLPCot->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSMLPCot, color);
    /*
       [2026-11 C7] 决策前**再写一次**思维链档位: `ChessBoard::setCotEnabled` 因此在
       运行期就生效, 而"构造时装配"与"决策时装配"调的是同一个函数 (与 token-MoE 那
       两个入口同一写法) —— 不会长出两套口径。
    */
    applyCotProfile(m_sfPPOMCTSMLPCot, AGENT_PPOMCTS_MLP_COT);
    return finishDecisionSearchPPO(m_sfPPOMCTSMLPCot, [&] {
        return m_sfPPOMCTSMLPCot->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP_COT), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_MLP_KILL 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_MLP_KILL(int color)
{
    /*
       [2026-11] 同一个算法、同一个类/同一个骨干 (稀疏 MoE + MLP 专家 E=8 top-2),
       差别只有**奖励口径** (贪婪杀敌) ⇒ 构造必须走 makePpomctsMlpKillAgent:
       手抄一遍参数的老路是"结构对了、奖励却没换", 而奖励不进权重文件, 载入/对弈/
       存盘全都不会报错 (只有棋风与读数安静地不同)。见 aiThinkRawLocked 的同一支。
    */
    if (m_sfPPOMCTSMLPKill == nullptr) {
        applyPpoBalance(*m_sfPPOMCTSMLPKill);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP_KILL);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSMLPKill->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSMLPKill, color);
    /*
       决策前**再写一次**贪婪口径: `ChessBoard::setGreedyKillEnabled` 因此在运行期
       就生效, 而"构造时装配"与"决策时装配"调的是同一个函数 (与档位那几支同一写法)。
    */
    applyGreedyKillProfile(m_sfPPOMCTSMLPKill, AGENT_PPOMCTS_MLP_KILL);
    return finishDecisionSearchPPO(m_sfPPOMCTSMLPKill, [&] {
        return m_sfPPOMCTSMLPKill->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP_KILL), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_TOKMOE_KILL 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_TOKMOE_KILL(int color)
{
    /* token-MoE base + dense reward profile: build via its own factory. */
    if (m_sfPPOMCTSTokMoeKill == nullptr) {
        m_sfPPOMCTSTokMoeKill = makePpomctsTokMoeKillAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoeKill);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE_KILL);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSTokMoeKill->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSTokMoeKill, color);
    applyGreedyKillProfile(m_sfPPOMCTSTokMoeKill, AGENT_PPOMCTS_TOKMOE_KILL);
    return finishDecisionSearchPPO(m_sfPPOMCTSTokMoeKill, [&] {
        return m_sfPPOMCTSTokMoeKill->selectMove(
            color, agentSimsOf(AGENT_PPOMCTS_TOKMOE_KILL), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_CONV 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_CONV(int color)
{
    /*
       [2026-10 第三轮] 同一个算法, 骨干 = 稀疏 MoE + conv2d+ResNet 专家 (E=4 top-1)。
       构造走 makePpomctsConvAgent (参数一处给全, 含通道数); 模拟预算 = PPO_SIMS,
       与 seq 那一支同档 —— conv 专家实测 0.123 ns/MAC, 一次模拟与 seq 同量级,
       所以**不新增预算常量** (新增一个数就是给"两支到底谁强"再掺一个变量)。
    */
    if (m_sfPPOMCTSConv == nullptr) {
        m_sfPPOMCTSConv = makePpomctsConvAgent(env);
        applyPpoBalance(*m_sfPPOMCTSConv);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_CONV);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSConv->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSConv, color);
    return finishDecisionSearchPPO(m_sfPPOMCTSConv, [&] {
        return m_sfPPOMCTSConv->selectMove(color, agentSimsOf(AGENT_PPOMCTS_CONV), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_SEQMLP 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_SEQMLP(int color)
{
    /*
       [2026-10 第五轮] 新骨干: seq 提特征 + 全局摘要适配 -> 稀疏 MoE(MLP 专家)。
       模拟预算 = PPO_SIMS: 每模拟代价与 seq 那一支同量级 (~3.7-4.0 ms), 与另外两支
       刻意对齐 —— "哪个骨干更强"在界面口径下才可回答 (而不是在比预算)。
    */
    if (m_sfPPOMCTSSeqMlp == nullptr) {
        m_sfPPOMCTSSeqMlp = makePpomctsSeqMlpAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqMlp);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQMLP);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSSeqMlp->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSSeqMlp, color);
    return finishDecisionSearchPPO(m_sfPPOMCTSSeqMlp, [&] {
        return m_sfPPOMCTSSeqMlp->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQMLP), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_TOKMOE 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_TOKMOE(int color)
{
    /*
       [2026-10 第五轮] token 级 MoE: 模拟预算 = PPO_SIMS (与 seq / seqmlp 同档)。
       trunk 算力没变 (注意力还是那两层), 只把 FFN 换成 k 个小专家 (k=1 时 ≈ 共享 FFN),
       所以"哪个骨干更强"仍是在同预算下比较。
    */
    if (m_sfPPOMCTSTokMoe == nullptr) {
        m_sfPPOMCTSTokMoe = makePpomctsTokMoeAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoe);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSTokMoe->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSTokMoe, color);
    /*
       [2026-11 C7] 决策前**再写一次**思维链档位: 于是 `ChessBoard::setCotEnabled`
       在运行期就生效 (A/B 不必重启), 而"构造时装配"与"决策时装配"调的是同一个函数,
       不会长出两套口径。关档位时写进去的就是三个默认值 ⇒ 与改动前逐位相同。
    */
    applyCotProfile(m_sfPPOMCTSTokMoe, AGENT_PPOMCTS_TOKMOE);
    return finishDecisionSearchPPO(m_sfPPOMCTSTokMoe, [&] {
        return m_sfPPOMCTSTokMoe->selectMove(color, agentSimsOf(AGENT_PPOMCTS_TOKMOE), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_SEQPLAIN 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_PPOMCTS_SEQPLAIN(int color)
{
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂: 模拟预算 = PPO_SIMS。
       它的每模拟代价实测与 seq 同档 (200 模拟/步 ⇒ 415 ms/步, 与 seq 的 415 相同),
       所以与 seq / seqmlp 在**同一预算**下比较 —— 这正是它进界面的用途。
    */
    if (m_sfPPOMCTSSeqPlain == nullptr) {
        m_sfPPOMCTSSeqPlain = makePpomctsSeqPlainAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqPlain);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQPLAIN);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSSeqPlain->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSSeqPlain, color);
    return finishDecisionSearchPPO(m_sfPPOMCTSSeqPlain, [&] {
        return m_sfPPOMCTSSeqPlain->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQPLAIN), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_TOKMOE_SHARED 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
/*
 * aiThinkRawLocked 的 AGENT_PPOMCTS_SEQLOOP 分支
 * (与 SEQPLAIN / TOKMOE 的分支同一套: 构造走唯一工厂, 模拟预算 = PPO_SIMS)
 */
Step ChessBoard::bgThink_PPOMCTS_SEQLOOP(int color)
{
    /*
       [2026-12] 循环深度 (1 块 × loopK=2, 权重共享; A2 臂)。
       构造必须走 makePpomctsSeqLoopAgent (含 loopK=2 + 2d 位置编码) —— 手抄参数会让
       权重里的 `#LOOP:2` 标记 / 参数量与网对不上, 每次载入都失败。
       模拟预算 = PPO_SIMS: 每模拟代价与 seq 同档 (A2 与 A1 本是同算力对照)。
    */
    if (m_sfPPOMCTSSeqLoop == nullptr) {
        m_sfPPOMCTSSeqLoop = makePpomctsSeqLoopAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqLoop);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQLOOP);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSSeqLoop->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSSeqLoop, color);
    return finishDecisionSearchPPO(m_sfPPOMCTSSeqLoop, [&] {
        return m_sfPPOMCTSSeqLoop->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQLOOP), 0.0f);
    });
}

Step ChessBoard::bgThink_PPOMCTS_CONV_MOE_COT(int color)
{
    /*
       [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 (AGENT_PPOMCTS_CONV_MOE_COT)。
       构造必须走 makePpomctsConvMoeCotAgent (ConvExperts + 实测档思维链) —— 手抄参数会让
       参数量/档位与权重对不上。模拟预算 = `agentSimsOf(...)` = `cotMainSims()`
       (它开着 C2 复核, 预算跟档位走, 与 MLP+思维链 同一个口径)。
    */
    if (m_sfPPOMCTSConvMoeCot == nullptr) {
        m_sfPPOMCTSConvMoeCot = makePpomctsConvMoeCotAgent(env);
        applyPpoBalance(*m_sfPPOMCTSConvMoeCot);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_CONV_MOE_COT);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSConvMoeCot->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSConvMoeCot, color);
    /*
       [2026-12-18] 决策前**再写一次**思维链档位 —— 与 token-MoE / MLP+思维链 那两个入口
       同一写法, 于是 `ChessBoard::setCotEnabled` 在运行期就生效 (构造时装配与决策时装配
       调的是同一个 `applyCotProfile`, 不会长出两套口径)。
    */
    applyCotProfile(m_sfPPOMCTSConvMoeCot, AGENT_PPOMCTS_CONV_MOE_COT);
    return finishDecisionSearchPPO(m_sfPPOMCTSConvMoeCot, [&] {
        return m_sfPPOMCTSConvMoeCot->selectMove(color,
                                                 agentSimsOf(AGENT_PPOMCTS_CONV_MOE_COT), 0.0f);
    });
}

Step ChessBoard::bgThink_PPOMCTS_TOKMOE_SHARED(int color)
{
    /*
       [2026-11 O17] actor/critic 共享 trunk 的 token-MoE。
       构造走 makePpomctsTokMoeSharedAgent (含 E/K + 2d 编码 + 思维链档位 +
       叶子融合开关), 模拟预算 = PPO_TOKMOE_SHARED_SIMS (每模拟只跑一次骨干,
       所以比 tok-moe 多; 要等预算对照就把那个常量改成 1400)。
    */
    if (m_sfPPOMCTSTokMoeShared == nullptr) {
        m_sfPPOMCTSTokMoeShared = makePpomctsTokMoeSharedAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoeShared);
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE_SHARED);
        if (it != s_weightPaths.end())
            m_sfPPOMCTSTokMoeShared->loadModel(it->second);
    }
    preTrainThenDecide(m_sfPPOMCTSTokMoeShared, color);
    /* [2026-11 C7] 决策前重写一次档位 ⇒ 开关运行期即生效 (与另外两个入口同一写法) */
    applyCotProfile(m_sfPPOMCTSTokMoeShared, AGENT_PPOMCTS_TOKMOE_SHARED);
    return finishDecisionSearchPPO(m_sfPPOMCTSTokMoeShared, [&] {
        return m_sfPPOMCTSTokMoeShared->selectMove(
            color, agentSimsOf(AGENT_PPOMCTS_TOKMOE_SHARED), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_DQNMCTS 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_DQNMCTS(int color)
{
    /*
       training 必须是 false。以前传 true, 而 DQNMCTS 的 exploringRate 初值
       是 1.0 且只在 endOnlineEpisode()/learn() 里衰减 (GUI 从不调用),
       于是 selectMove 几乎必然在根节点挑一个**随机**子节点 —— 界面上的
       "DQN+MCTS" 实际上一直在随机走子。迭代数也从 6 提到 200。
    */
    if (m_sfDQNMCTS == nullptr) {
        m_sfDQNMCTS = new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
        auto it = s_weightPaths.find(AGENT_DQNMCTS);
        if (it != s_weightPaths.end())
            m_sfDQNMCTS->loadModel(it->second);
    }
    preTrainThenDecide(m_sfDQNMCTS, color);
    return m_sfDQNMCTS->selectMove(color, agentSimsOf(AGENT_DQNMCTS), false);
}

/*
 * aiThinkRawLocked 的 AGENT_EVAB 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_EVAB(int color)
{
    /* EVAB: 学会评估的 Alpha-Beta (见 chinesechess/docs/agent_evab_design.md) */
    if (m_sfEVAB == nullptr) {
        m_sfEVAB = new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
        auto it = s_weightPaths.find(AGENT_EVAB);
        if (it != s_weightPaths.end())
            m_sfEVAB->loadModel(it->second);
    }
    /* EVAB 的"探索"就是它的搜索; 这里额外把探索结果蒸馏回评估网络 */
    preTrainThenDecide(m_sfEVAB, color);
    return m_sfEVAB->getBestMove(color);
}

/*
 * aiThinkRawLocked 的 AGENT_SACAZ 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_SACAZ(int color)
{
    /* SAC + MCTS + AlphaZero: 最大熵 critic 给 PUCT 搜索提供叶子估值 */
    if (m_sfSACAZ == nullptr) {
        m_sfSACAZ = new SACAZAgent(env, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
        auto it = s_weightPaths.find(AGENT_SACAZ);
        if (it != s_weightPaths.end()) {
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfSACAZ->loadModel(prefix);
        }
    }
    preTrainThenDecide(m_sfSACAZ, color);
    /* temp = 0: 取访问数最多的走法 (确定性)。
       走 finishDecisionSearch 而不是裸调 selectMove: 它同时负责
         (a) selectMove 里那次 learnFromSearch 的损失上报, 以及
         (b) **对弈模式的掩码** —— 评估/只对弈模式下把 learnFromSearch 关掉。
       实测 (test_match [2.7c]): 这条路径不受界面"探索+预训练"勾选框控制, 所以
       模式掩码只能在这里装。 */
    return finishDecisionSearch(m_sfSACAZ, [&] {
        return m_sfSACAZ->selectMove(color, agentSimsOf(AGENT_SACAZ), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_SACAZ_MOE 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_SACAZ_MOE(int color)
{
    /*
       SAC + MCTS + AlphaZero, 骨干 = 稀疏路由 MoE + TransformerBlock 专家
       (E=4, top-1)。刻意用很少的模拟次数: 一次模拟 ~10.9 ms, 16 次约 175 ms。
       注意这 175 ms **只是搜索**: 每步还要跑一次在线 learnBatch, 界面上实测
       约 2.3 s/手 (见 chinesechess/docs/agents_design.md 13.6)。
    */
    if (m_sfSACAZMoe == nullptr) {
        /*
           正常路径下这里**不会**是 nullptr —— startupLoad() 已经预加载过它了
           (用户要求"程序启动时加载所有模型")。留着这一支是兜底: 权重文件缺失、
           或者以后有人又把预加载改掉时, 至少能构造出一个可用 agent, 而不是
           空指针崩掉。
        */
        m_sfSACAZMoe = createSACAZMoETbAgent(env, false, m_dynamicReward);
        auto it = s_weightPaths.find(AGENT_SACAZ_MOE);
        if (it != s_weightPaths.end()) {
            /*
               兜底路径同样要弹"请稍候": 这个变体的权重是 3 x 146 MB, 读一次
               实测 6 秒。这些信号是队列投递到 GUI 线程的, 在工作线程 emit 是安全的。
            */
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取 3 个 146 MB 权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfSACAZMoe->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(m_sfSACAZMoe, color);
{
        /* 走 finishDecisionSearch: 上报那次 learnFromSearch 的损失 + 装对弈模式掩码 */
        return finishDecisionSearch(m_sfSACAZMoe, [&] {
            return m_sfSACAZMoe->selectMove(color, agentSimsOf(AGENT_SACAZ_MOE), 0.0f);
        });
    }
}

/*
 * aiThinkRawLocked 的 AGENT_SACAZ_MOE_MLP 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_SACAZ_MOE_MLP(int color)
{
    /*
       [2026-09 独立类] **MoE + MLP 专家**那一支 (AGENT_SACAZ_MOE_MLP)。与上面那一支
       完全对称 —— 同一个算法、同一套口径, 只有骨干与类不同。它自己那些参数:
     * 模拟次数 SACAZ_MOE_MLP_SIMS (比 TB 大一档: 一次模拟 ~2.9 ms vs ~5.4 ms);
     * 权重是**共享口径的 4 个文件** (trunk + 三个头), 前缀由它自己的类给出
       (weights/sacaz_moe_mlp_shared_agent) —— 与 TB 那一支**不同前缀**。
    */
    if (m_sfSACAZMoeMlp == nullptr) {
        /* 兜底构造 (正常路径由 startupLoad() 预加载, 同上面那一支) */
        m_sfSACAZMoeMlp = createSACAZMoEMlpAgent(env, false, m_dynamicReward);
        auto it = s_weightPaths.find(AGENT_SACAZ_MOE_MLP);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_MOE_MLP)));
            std::string prefix = it->second;
            const std::string suffix = "_actorhead";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfSACAZMoeMlp->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(m_sfSACAZMoeMlp, color);
    return finishDecisionSearch(m_sfSACAZMoeMlp, [&] {
        return m_sfSACAZMoeMlp->selectMove(color, agentSimsOf(AGENT_SACAZ_MOE_MLP), 0.0f);
    });
}

/*
 * aiThinkRawLocked 的 AGENT_SACAZ_OLD 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_SACAZ_OLD(int color)
{
    /*
       SAC + MCTS + AlphaZero 的 59e5233 行为还原版: 同一份搜索/训练代码, 另一套口径
       (熵比 0.98 / alpha lr 1e-3 / critic 不钳位+纯 MSE / 叶子全量估值), 见
       src/sacazlegacyagent.h。模拟次数与 AGENT_SACAZ 相同 (256): 两者是同一骨干、
       同一表示, 给的预算不同就没法把差别归给口径。
    */
    if (m_sfSACAZOld == nullptr) {
        m_sfSACAZOld = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD);
        auto it = s_weightPaths.find(AGENT_SACAZ_OLD);
        if (it != s_weightPaths.end()) {
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfSACAZOld->loadModel(prefix);
        }
    }
    preTrainThenDecide(m_sfSACAZOld, color);
    /* temp = 0: 取访问数最多的走法 (确定性), 与 AGENT_SACAZ 同一口径 */
{
        /*
           59e5233 还原版**没有** learnFromSearch 那条路径 (见
           createSACAZLegacyAgent 的注释), 所以这里用普通收尾钩子: 它只负责
           "决策 + 那次更新的损失上报", 不需要装掩码。
        */
        return finishDecision(m_sfSACAZOld, [&] {
            return m_sfSACAZOld->selectMove(color, agentSimsOf(AGENT_SACAZ_OLD), 0.0f);
        });
    }
}

/*
 * aiThinkRawLocked 的 AGENT_SACAZ_OLD_MOE 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_SACAZ_OLD_MOE(int color)
{
    /*
       ---- 59e5233 行为还原版 + TB 专家骨干 ----
       与上面 AGENT_SACAZ_MOE 完全对称: 同一个类、同一套还原口径, 只换骨干。
       模拟次数也照那一档给 (SACAZ_MOE_SIMS = 16, 一次模拟 ~10.9 ms ≈ 175 ms/手):
       给 256 次的话一步就是 2.8 s, 而且与 AGENT_SACAZ_MOE 的对照就不再是
       "同预算、不同口径"了。
    */
    if (m_sfSACAZOldMoe == nullptr) {
        /* 兜底: 正常路径下 startupLoad() 已经预加载过它 */
        m_sfSACAZOldMoe = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD_MOE);
        auto it = s_weightPaths.find(AGENT_SACAZ_OLD_MOE);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取 3 个 146 MB 权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_OLD_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfSACAZOldMoe->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(m_sfSACAZOldMoe, color);
    /* temp = 0: 取访问数最多的走法 (确定性), 与两支 SACAZ 同一口径 */
    {
        /* 同上面两支: 还原版没有 learnFromSearch, 用普通收尾钩子即可 */
        return finishDecision(m_sfSACAZOldMoe, [&] {
            return m_sfSACAZOldMoe->selectMove(color, agentSimsOf(AGENT_SACAZ_OLD_MOE), 0.0f);
        });
    }
}

/*
 * aiThinkRawLocked 的 AGENT_DQNAB 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_DQNAB(int color)
{
    /*
       DQN+AB: AB 当 DQN 的 planning head。
       每步的搜索预算是 `DQNAB_NODES` (节点数, 不是模拟次数): TB 骨干实测
       ~3 ms/节点, 512 节点 ≈ 1.5 s/步, 能搜到 2~3 层; 同样预算换成 MLP 骨干
       只要几毫秒、能搜到 4~6 层 (同一套算法, 见 dqnabagent.h §5)。
       这里给 256 (约 0.8 s/步) —— 与 SACAZ_MOE 的 175 ms 同一量级, 但那 175 ms
       是"16 次 MCTS 模拟", 这里是"256 个节点的 alpha-beta", 信息量不同。
    */
    if (m_sfDQNAB == nullptr) {
        /* 正常路径下 startupLoad() 已经预加载过它; 这里只是兜底 */
        m_sfDQNAB = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                         DQNABAgent::Backbone::SparseMoeTb);
        auto it = s_weightPaths.find(AGENT_DQNAB);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取主干 + 两个头的权重…")
                                 .arg(agentDisplayName(AGENT_DQNAB)));
            std::string prefix = it->second;
            const std::string suffix = "_trunk";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfDQNAB->loadModel(prefix);
            emit busyFinished();
        }
    }
    m_sfDQNAB->nodeBudget = DQNAB_NODES;
    preTrainThenDecide(m_sfDQNAB, color);
    /* temp = 0: 取搜索值最大的那一手 (确定性) */
    return m_sfDQNAB->selectMove(color, 0.0f);
}

/*
 * aiThinkRawLocked 的 AGENT_DQNMCTS_MOE 分支
 * (从那个 543 行的 switch 里逐字抽出; 参数 color 与原来的局部变量同名 => 体未改一个字符)
 * (switch 的分支键是成员 m_agentType, 成员函数里可直接读, 不必传参)
 */
Step ChessBoard::bgThink_DQNMCTS_MOE(int color)
{
    /*
       ---- DQN+MCTS (稀疏MoE+TB专家), 独立类 DQNMCTSMOETbAgent ----
       与上面 AGENT_DQNAB 那一支同形 (懒构造 + 载权重 + 定预算 + 决策), 差别只在
       "预算"这个词的口径: DQNAB 是**节点数**, 本类是 MCTS 的**模拟次数**
       (DQNMCTS_MOE_SIMS = 120, 见那个常数的注释: 一次叶子估值 ~2.9 ms, 120 次约
       364 ms/步; 40 次时搜索会退化成"每个孩子各访问一次 + 按先验取第一手",
       实测两个预算的着法一致率 0%)。
       ⚠ `selectMove` 的第二个参数传 0 = "用成员 simulations", 所以上面那行赋值是
       **必需**的, 不是冗余: 不设它就跑构造函数的默认值 (与界面常数脱钩)。
       ⚠ 构造参数必须与 makeAgentInstance / loadAgentModel / 后台训练那几处**逐字一致**
       (隐层 64 / gamma 0.99 / lr 0.001 / eps 1.0 / c_puct 1.5, denseMoe 走默认 false),
       否则 save/load 的结构指纹对不上 (每一轮都载入失败)。
    */
    if (m_sfDQNMCTSMOE == nullptr) {
        /* 正常路径下 startupLoad() 已经预加载过它; 这里只是兜底 */
        m_sfDQNMCTSMOE = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                                               1.0f, 1.5f);
        auto it = s_weightPaths.find(AGENT_DQNMCTS_MOE);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取主干 + Q 头的权重…")
                                 .arg(agentDisplayName(AGENT_DQNMCTS_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_trunk";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            m_sfDQNMCTSMOE->loadModel(prefix);
            emit busyFinished();
        }
    }
    m_sfDQNMCTSMOE->simulations = DQNMCTS_MOE_SIMS;
    preTrainThenDecide(m_sfDQNMCTSMOE, color);
    /*
       走 finishDecisionSearch (与 SAC 两支同一个收尾钩子), 而不是直接 return:
         1. **对弈模式掩码**: 评估 / 只对弈模式下必须把"从自己的搜索学一次"
            (learnFromSearch) 在一手之内关掉 —— 那两条模式承诺"权重也不变",
            而每次真实决策都会存一条 decision 样本并按节拍更新一次;
         2. **损失上报**: 这一手真的学过就要上曲线 (按 getLearnSteps 有没有前进判断)。
       temp = 0: 取访问数最多的走法 (确定性), 与旧类 AGENT_DQNMCTS 同一收尾口径。
    */
    return finishDecisionSearch(m_sfDQNMCTSMOE, [&] {
        return m_sfDQNMCTSMOE->selectMove(color, 0, 0.0f);
    });
}

Step ChessBoard::aiThinkRawLocked(int color)
{
    /*
       契约 (与 decideOnEnvRawLocked 相同): **调用方已持有 `m_agentMutex`**,
       且 `env` 已经是当前局面。本函数不再加任何锁。
    */
    switch (m_agentType) {
    case AGENT_ALPHABETA:
    case AGENT_AB_L1:
    case AGENT_AB_L2:
    case AGENT_AB_L3:
        return bgThink_AlphaBeta(color);
    case AGENT_MCTS:
        return bgThink_MCTS(color);
    case AGENT_PG:
        return bgThink_PG(color);
    case AGENT_DQN:
        return bgThink_DQN(color);
    case AGENT_PPOMCTS:
        return bgThink_PPOMCTS(color);
    case AGENT_PPOMCTS_MLP:
        return bgThink_PPOMCTS_MLP(color);
    case AGENT_PPOMCTS_MLP_COT:
        return bgThink_PPOMCTS_MLP_COT(color);
    case AGENT_PPOMCTS_MLP_KILL:
        return bgThink_PPOMCTS_MLP_KILL(color);
    case AGENT_PPOMCTS_TOKMOE_KILL:
        return bgThink_PPOMCTS_TOKMOE_KILL(color);
    case AGENT_PPOMCTS_CONV:
        return bgThink_PPOMCTS_CONV(color);
    case AGENT_PPOMCTS_SEQMLP:
        return bgThink_PPOMCTS_SEQMLP(color);
    case AGENT_PPOMCTS_TOKMOE:
        return bgThink_PPOMCTS_TOKMOE(color);
    case AGENT_PPOMCTS_SEQPLAIN:
        return bgThink_PPOMCTS_SEQPLAIN(color);
    /* [2026-12] 循环深度 (1 块 × loopK): 同一套搜索/训练, 只有骨干里的循环不同 */
    case AGENT_PPOMCTS_SEQLOOP:
        return bgThink_PPOMCTS_SEQLOOP(color);
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一套搜索/训练, 骨干 = ConvExperts + 实测档 */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        return bgThink_PPOMCTS_CONV_MOE_COT(color);
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        return bgThink_PPOMCTS_TOKMOE_SHARED(color);
    case AGENT_DQNMCTS:
        return bgThink_DQNMCTS(color);
    case AGENT_EVAB:
        return bgThink_EVAB(color);
    case AGENT_SACAZ:
        return bgThink_SACAZ(color);
    case AGENT_SACAZ_MOE:
        return bgThink_SACAZ_MOE(color);
    case AGENT_SACAZ_MOE_MLP:
        return bgThink_SACAZ_MOE_MLP(color);
    case AGENT_SACAZ_OLD:
        return bgThink_SACAZ_OLD(color);
    case AGENT_SACAZ_OLD_MOE:
        return bgThink_SACAZ_OLD_MOE(color);
    case AGENT_DQNAB:
        return bgThink_DQNAB(color);
    case AGENT_DQNMCTS_MOE:
        return bgThink_DQNMCTS_MOE(color);
    default: {
        /*
           兜底: 走到这里说明**这个 agent 类型没有自己的决策 case** (新增类型忘了接线),
           于是退回 Alpha-Beta 默认深度。以前这里连一句日志都没有 —— 表现是"选中的
           agent 像 Alpha-Beta"而界面上看不出原因。加一行 warning 让它当场可见
           (与 backgroundTrainLoop 里那条"该 agent 的后台训练尚未接入"同一个思路)。
        */
        qWarning() << "[aiThink] 该 agent 类型没有决策分支, 回退 Alpha-Beta:"
                   << agentDisplayName(m_agentType);
        emitStage(QStringLiteral("① 搜索 / 决策 (Alpha-Beta 深度 %1)").arg(AB_DEPTH));
        ABAgent abAIDefault(env, AB_DEPTH);
        return abAIDefault.getBestMove(color);
    }
    }
}

/* ================================================================
 *  aiThinkForAgent - 使用指定agent类型在env副本上决策
 *
 *  用于 self play. 先将 chess 复制到 env, 然后在 env 上搜索.
 *  所有 agent 实例引用 env 而非 chess, 确保搜索过程中的
 *  moveForward/moveBack 不影响主棋盘状态.
 *
 *  注意: 在调用之前必须确保 chess 处于正确的当前局面
 * ================================================================ */
Step ChessBoard::aiThinkForAgent(int color, AgentType agentType)
{
    const Step step = aiThinkForAgentRaw(color, agentType);
    return legalStepOrFallback(color, step, agentDisplayName(agentType));
}

Step ChessBoard::aiThinkForAgentRaw(int color, AgentType agentType)
{
    /*
       Copy current game state to env so agents can mutate env freely
       during search without touching the main board.
       **这一步与下面的 AB/MCTS 分支都要拿 `m_agentMutex`** —— 理由见
       aiThinkRaw 顶部那段长注释 (env 是所有 agent 共用的试走棋盘, ASan 实测:
       不加锁的 `env = chess` 与加锁的读者相撞, 在 Chess 的拷贝构造里堆越界写)。

       ---- [P0-b/P1] 锁从"每个 case 各拿一次"提到**整段决策** ----
       原来这里是"锁内复制 env" + "每个 case 各自再拿一次同一把锁"。两处新增的调用者
       需要一段**不加锁、也不锁第二次**的决策体:
         * P1: 学习方的探索滚到"对手那一手"时要问真实对手 —— 问的时机在**学习方决策的
           锁内**, 而那时再进一次同一个 case 就是 std::mutex 的**自锁死锁** (非递归锁)。
       所以改成: 本函数拿一次锁, 整段决策都在锁内; 真正的 switch 在
       decideOnEnvRawLocked() 里, 它的契约就是"调用方已持有 m_agentMutex"。
       锁的粒度只是**变大** (原来是 env 复制之后有一个小窗口是不锁的), 没有任何调用者
       依赖那个窗口, 而"决策全程串行"本来就是这套代码的口径 (见 saveCurrentAgentModel)。
    */
    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    const double tw = dbgNowMs();
    dbgWait(QStringLiteral("aiThinkForAgentRaw: 拿到 env 锁 (复制棋盘, agent=%1)")
                .arg(agentDisplayName(agentType)), dbgNowMs() - tw);
    env = chess;
    return decideOnEnvRawLocked(color, agentType);
}

/*
 * decideOnEnvRawLocked - "在 env 上按类型决策" (契约: **调用方必须已持有 m_agentMutex**)
 *
 * 为什么单独存在 (而不是并进 aiThinkForAgentRaw): 见上面那段 —— P1 的"问对手一手"
 * 发生在学习方决策的锁内, 那里**不能**再进一次这个 switch 的加锁版本。
 * 它**不动 env 的内容**: 调用方负责把局面摆好 (aiThinkForAgentRaw 是 `env = chess`;
 * 探索路径是"探索本来就在 env 上试走到了那一手")。
 */
/* ============================================================================
 *  [2026-11 结构优化 · 阶段 0.5] 决策主链的 21 个分支 (声明见 chessboard.h)
 * ============================================================================
 *  `decideOnEnvRawLocked` 原来是一个 499 行的函数, 其中 496 行是**一个** switch。
 *  每个 case 都自成一体、只读 color/agentType 与成员 ⇒ 逐字搬成 21 个成员函数,
 *  switch 本体收缩成一张转发表 (留下来是因为它是"类型 -> 分支"的唯一映射, 便于一眼看全)。
 *
 *  ⚠ 参数名刻意与原来的局部变量同名 (color / agentType) ⇒ 分支体**一个字符都没改**。
 *  ⚠ 这条链是决策热路径: 改动后必须 test_match（含 arena / 人机 / 价值曲线）全绿。
 * ============================================================================
 */

/*
 * decideOnEnvRawLocked 的 AGENT_ALPHABETA / AGENT_AB_L1 / AGENT_AB_L2 / AGENT_AB_L3 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_AlphaBeta(int color, AgentType agentType)
{
    const int depth = abDepthOf(agentType);     /* 同上: 深度按类型取, 不写死 */
    emitStage(QStringLiteral("① 搜索 / 决策 (Alpha-Beta 深度 %1)").arg(depth));
    ABAgent abAIForAgent(env, depth);
    return abAIForAgent.getBestMove(color);
}

/*
 * decideOnEnvRawLocked 的 AGENT_MCTS 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_MCTS(int color, AgentType agentType)
{
    emitStage(QStringLiteral("① 搜索 / 决策 (MCTS %1 次模拟)").arg(MCTS_SIMS));
    MCTS mctsAI(env, 1.414f);
    return mctsAI.findBestMove(color, agentSimsOf(AGENT_MCTS));
}

/*
 * decideOnEnvRawLocked 的 AGENT_PG 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PG(int color, AgentType agentType)
{
    /*
       ---- 这一手用哪个实例 (P0-b 收尾: 冻结快照) ----
       decisionInstance 只在"这一手是冻结的 B 方 + 本类型有开场快照"时换成快照实例,
       其余情况原样返回常驻实例 —— 判断只有一处 (frozenOpponentOverrideFor),
       11 个 case 都不自己写 if (那种写法必然漏掉某一支, 见 aiagent 的 SAC 掩码事故)。
    */
    PGEagent *ag = decisionInstance(m_sfPG, AGENT_PG);
    if (ag == nullptr) {
        m_sfPG = new PGEagent(env, 64, 0.9f, 0.01f, 1.0f);
        applyPgTruncationReward(*m_sfPG);
        ag = m_sfPG;
    }
    preTrainThenDecide(ag, color);
    return ag->selectMove(color, false);
}

/*
 * decideOnEnvRawLocked 的 AGENT_DQN 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_DQN(int color, AgentType agentType)
{
    DQNAgent *ag = decisionInstance(m_sfDQN, AGENT_DQN);
    if (ag == nullptr) {
        m_sfDQN = new DQNAgent(env, 64, 0.99f, 0.001f, 1.0f);
        ag = m_sfDQN;
    }
    preTrainThenDecide(ag, color);
    return ag->selectMove(color, false);
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS(int color, AgentType agentType)
{
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTS, AGENT_PPOMCTS);
    if (ag == nullptr) {
        m_sfPPOMCTS = makePpomctsAgent(env);   /* 骨干 + 位置编码一处给全, 见 makePpomctsAgent */
        applyPpoBalance(*m_sfPPOMCTS);
        ag = m_sfPPOMCTS;
    }
    preTrainThenDecide(ag, color);
    /* [2026-10] 同 aiThinkRaw 那一支: 勾选框关着时每手从搜索学一次 (π_MCTS 软目标) */
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_DQNMCTS 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_DQNMCTS(int color, AgentType agentType)
{
    DQNMCTSAgent *ag = decisionInstance(m_sfDQNMCTS, AGENT_DQNMCTS);
    if (ag == nullptr) {
        m_sfDQNMCTS = new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
        ag = m_sfDQNMCTS;
    }
    preTrainThenDecide(ag, color);
    /* self-play 走贪心 (training=false), 否则恒为 1.0 的探索率会让它随机走子 */
    return ag->selectMove(color, agentSimsOf(AGENT_DQNMCTS), false);
}

/*
 * decideOnEnvRawLocked 的 AGENT_EVAB 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_EVAB(int color, AgentType agentType)
{
    EVABAgent *ag = decisionInstance(m_sfEVAB, AGENT_EVAB);
    if (ag == nullptr) {
        m_sfEVAB = new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
        ag = m_sfEVAB;
    }
    preTrainThenDecide(ag, color);
    return ag->getBestMove(color);
}

/*
 * decideOnEnvRawLocked 的 AGENT_SACAZ 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_SACAZ(int color, AgentType agentType)
{
    SACAZAgent *ag = decisionInstance(m_sfSACAZ, AGENT_SACAZ);
    if (ag == nullptr) {
        m_sfSACAZ = new SACAZAgent(env, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
        ag = m_sfSACAZ;
    }
    preTrainThenDecide(ag, color);
    /* 走 finishDecisionSearch: 上报那次 learnFromSearch 的损失 + 装对弈模式掩码。
       ⚠ 这一支曾经漏改过: aiThinkRaw 与 aiThinkForAgentRaw 各有一份 SAC 分支,
         而**对弈走的是后者** —— 只改了前者的话, 评估模式下 SAC 照样每手更新,
         在读数上表现为"B 侧 20 次而不是 0 次", 极难归因 (见 [2.7d] 的注释)。 */
    return finishDecisionSearch(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_SACAZ), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_SACAZ_MOE 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_SACAZ_MOE(int color, AgentType agentType)
{
    /* [2026-09 独立类] 决策实例的类型 = SACAZMoETbAgent (不再是 SACAZAgent) */
    SACAZMoETbAgent *ag = decisionInstance(m_sfSACAZMoe, AGENT_SACAZ_MOE);
    if (ag == nullptr) {
        m_sfSACAZMoe = createSACAZMoETbAgent(env, false, m_dynamicReward);
        ag = m_sfSACAZMoe;
        /*
           以前这里**只建对象、不载权重** —— 于是对弈里用到这个 agent 时跑的是
           随机初始化的网络 (界面上"选了它却像没训练过"), 而它自己在 aiThink
           路径里又会载权重, 两条路径行为不一致。
           现在正常路径都由 startupLoad() 预加载, 这一支只是兜底, 但仍然保持
           "建了对象就把权重载上"的行为, 免得两条兜底路径再分叉。
        */
        auto it = s_weightPaths.find(AGENT_SACAZ_MOE);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取 3 个 146 MB 权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(ag, color);
{
        /* 走 finishDecisionSearch: 上报那次 learnFromSearch 的损失 + 装对弈模式掩码 */
        return finishDecisionSearch(ag, [&] {
            return ag->selectMove(color, agentSimsOf(AGENT_SACAZ_MOE), 0.0f);
        });
    }
}

/*
 * decideOnEnvRawLocked 的 AGENT_SACAZ_MOE_MLP 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_SACAZ_MOE_MLP(int color, AgentType agentType)
{
    /*
       [2026-09 独立类] **MoE + MLP 专家**那一支 (与上面那一支对称: 同一条兜底约定
       "建了对象就把权重载上", 只有骨干/类/前缀/模拟次数不同)。
    */
    SACAZMoEMlpAgent *ag = decisionInstance(m_sfSACAZMoeMlp, AGENT_SACAZ_MOE_MLP);
    if (ag == nullptr) {
        m_sfSACAZMoeMlp = createSACAZMoEMlpAgent(env, false, m_dynamicReward);
        ag = m_sfSACAZMoeMlp;
        auto it = s_weightPaths.find(AGENT_SACAZ_MOE_MLP);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_MOE_MLP)));
            std::string prefix = it->second;
            const std::string suffix = "_actorhead";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearch(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_SACAZ_MOE_MLP), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_SACAZ_OLD 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_SACAZ_OLD(int color, AgentType agentType)
{
    /*
       59e5233 行为还原版: 与上面 AGENT_SACAZ 那一支同一条兜底约定
       (建了对象就把权重载上), 但构造的是**独立类** SACAZLegacyAgent ——
       口径不同, 所以权重前缀也独立 (weights/sacaz_old_agent*)。
    */
    SACAZLegacyAgent *ag = decisionInstance(m_sfSACAZOld, AGENT_SACAZ_OLD);
    if (ag == nullptr) {
        m_sfSACAZOld = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD);
        ag = m_sfSACAZOld;
        auto it = s_weightPaths.find(AGENT_SACAZ_OLD);
        if (it != s_weightPaths.end()) {
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
        }
    }
    preTrainThenDecide(ag, color);
{
        /* 决策里可能用自己的搜索样本学了一次 (learnFromSearch), 那次损失也要上曲线 */
        /*
           59e5233 还原版**没有** learnFromSearch 那条路径 (见
           createSACAZLegacyAgent 的注释), 所以这里用普通收尾钩子: 它只负责
           "决策 + 那次更新的损失上报", 不需要装掩码。
        */
        return finishDecision(ag, [&] {
            return ag->selectMove(color, agentSimsOf(AGENT_SACAZ_OLD), 0.0f);
        });
    }
}

/*
 * decideOnEnvRawLocked 的 AGENT_SACAZ_OLD_MOE 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_SACAZ_OLD_MOE(int color, AgentType agentType)
{
    /*
       59e5233 行为还原版 + TB 专家骨干 (与上面 AGENT_SACAZ_MOE 对称):
       同一条"建了对象就把权重载上"的兜底约定, 前缀独立
       (weights/sacaz_old_moe_agent*)。
    */
    SACAZLegacyAgent *ag = decisionInstance(m_sfSACAZOldMoe, AGENT_SACAZ_OLD_MOE);
    if (ag == nullptr) {
        m_sfSACAZOldMoe = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD_MOE);
        ag = m_sfSACAZOldMoe;
        auto it = s_weightPaths.find(AGENT_SACAZ_OLD_MOE);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取 3 个 146 MB 权重文件…")
                                 .arg(agentDisplayName(AGENT_SACAZ_OLD_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_actor";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
            emit busyFinished();
        }
    }
    preTrainThenDecide(ag, color);
    {
        /* 同上面两支: 还原版没有 learnFromSearch, 用普通收尾钩子即可 */
        return finishDecision(ag, [&] {
            return ag->selectMove(color, agentSimsOf(AGENT_SACAZ_OLD_MOE), 0.0f);
        });
    }
}

/*
 * decideOnEnvRawLocked 的 AGENT_DQNAB 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_DQNAB(int color, AgentType agentType)
{
    DQNABAgent *ag = decisionInstance(m_sfDQNAB, AGENT_DQNAB);
    if (ag == nullptr) {
        m_sfDQNAB = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                         DQNABAgent::Backbone::SparseMoeTb);
        ag = m_sfDQNAB;
        /* 与上面 SACAZ_MOE 同一条约定: 建了对象就把权重载上, 两条兜底路径不许分叉 */
        auto it = s_weightPaths.find(AGENT_DQNAB);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取主干 + 两个头的权重…")
                                 .arg(agentDisplayName(AGENT_DQNAB)));
            std::string prefix = it->second;
            const std::string suffix = "_trunk";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
            emit busyFinished();
        }
    }
    ag->nodeBudget = DQNAB_NODES;
    preTrainThenDecide(ag, color);
    return ag->selectMove(color, 0.0f);
}

/*
 * decideOnEnvRawLocked 的 AGENT_DQNMCTS_MOE 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_DQNMCTS_MOE(int color, AgentType agentType)
{
    /*
       ---- DQN+MCTS (稀疏MoE+TB专家), 独立类 DQNMCTSMOETbAgent ----
       与上面 AGENT_DQNAB 那一支同形。**这一支必须与 aiThinkRaw 里那一支同时存在**:
       两条决策路径各有一份 switch, 人机走 aiThinkRaw, 对弈 (含问对手一手) 走这里 ——
       以前 SAC 就漏改过其中一处 (见上面 AGENT_SACAZ 分支的注释: 表现是"评估模式下
       B 方仍然每手更新"), 那种漏洞在读数上极难归因。
       `simulations` 用 DQNMCTS_MOE_SIMS (120): 一次叶子估值 ~2.9 ms ⇒ 约 364 ms/步,
       而 40 次会让搜索退化成"每个孩子各访问一次 + 按先验取第一手"
       (见那个常数的注释与 bench 的一致率证据); `selectMove` 的第二参传 0 = 用该成员值。
    */
    DQNMCTSMOETbAgent *ag = decisionInstance(m_sfDQNMCTSMOE, AGENT_DQNMCTS_MOE);
    if (ag == nullptr) {
        m_sfDQNMCTSMOE = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                                               1.0f, 1.5f);
        ag = m_sfDQNMCTSMOE;
        /* 与上面 SACAZ_MOE / DQNAB 同一条约定: 建了对象就把权重载上, 两条兜底路径不许分叉 */
        auto it = s_weightPaths.find(AGENT_DQNMCTS_MOE);
        if (it != s_weightPaths.end()) {
            emit busyStarted(QStringLiteral("正在载入"),
                             QStringLiteral("首次使用 %1: 读取主干 + Q 头的权重…")
                                 .arg(agentDisplayName(AGENT_DQNMCTS_MOE)));
            std::string prefix = it->second;
            const std::string suffix = "_trunk";
            if (prefix.size() > suffix.size()
                && prefix.compare(prefix.size() - suffix.size(), suffix.size(), suffix) == 0) {
                prefix.erase(prefix.size() - suffix.size());
            }
            ag->loadModel(prefix);
            emit busyFinished();
        }
    }
    ag->simulations = DQNMCTS_MOE_SIMS;   /* 与 aiThinkRaw 同一预算 */
    preTrainThenDecide(ag, color);
    /* 走 finishDecisionSearch (对弈模式掩码 + 损失上报), 与 aiThinkRaw 那一支一致 */
    return finishDecisionSearch(ag, [&] {
        return ag->selectMove(color, 0, 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_MLP 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_MLP(int color, AgentType agentType)
{
    /*
       PPO+MCTS+AlphaZero, 骨干 = 稀疏 MoE + **MLP 专家** (E=8 top-2): 与
       AGENT_PPOMCTS 共享同一份实现, 只有骨干这一项不同 (见 chessboard.h 的枚举注释)。
       模拟次数 = PPO_MLP_SIMS, 它 **= PPO_SIMS** (2026-10 第二轮: 两支刻意对齐;
       它仍是最便宜的一支: MLP 专家 ~0.22 ms/模拟 vs seq 的 ~3.7 ms/模拟)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSMLP, AGENT_PPOMCTS_MLP);
    if (ag == nullptr) {
        m_sfPPOMCTSMLP = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
        applyPpoBalance(*m_sfPPOMCTSMLP);
        ag = m_sfPPOMCTSMLP;
        /* 与上面 DQNAB / SACAZ_MOE 同一条约定: 建了对象就把权重载上 */
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_MLP_COT 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_MLP_COT(int color, AgentType agentType)
{
    /*
       [2026-11] 与上面 mlp 那一支**同一个类/同一个骨干** (稀疏 MoE + MLP 专家 E=8
       top-2), 差别只有默认开着第一档思维链档位。因此构造走 makePpomctsMlpCotAgent
       那一个工厂 (档位只有它给全) —— 手抄参数就是"结构/档位对不上"的老路。
       模拟次数 = agentSimsOf(AGENT_PPOMCTS_MLP_COT) (PPO_MLP_COT_SIMS): 档位让
       每步多花在 PV/复核上, 预算按**总模拟数**对齐 (见那个常量的算术)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSMLPCot, AGENT_PPOMCTS_MLP_COT);
    if (ag == nullptr) {
        m_sfPPOMCTSMLPCot = makePpomctsMlpCotAgent(env);
        applyPpoBalance(*m_sfPPOMCTSMLPCot);
        ag = m_sfPPOMCTSMLPCot;
        /* 与上面各支同一条约定: 建了对象就把权重载上 */
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP_COT);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    /* [2026-11 C7] 同上: 决策前重写一次档位 ⇒ 开关运行期即生效 (见另一处决策入口) */
    applyCotProfile(ag, AGENT_PPOMCTS_MLP_COT);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP_COT), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_MLP_KILL 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_MLP_KILL(int color, AgentType agentType)
{
    /*
       [2026-11] 与上面两支 mlp **同一个类/同一个骨干** (稀疏 MoE + MLP 专家 E=8
       top-2), 差别只有奖励口径 (贪婪杀敌)。因此构造走 makePpomctsMlpKillAgent
       那一个工厂 (奖励只有它给全) —— 手抄参数就是"结构对了、奖励没换"的老路。
       模拟次数 = agentSimsOf(AGENT_PPOMCTS_MLP_KILL) = PPO_MLP_SIMS: 骨干与搜索
       都没变, 变的只有奖励 ⇒ 等预算对弈的前提成立。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSMLPKill, AGENT_PPOMCTS_MLP_KILL);
    if (ag == nullptr) {
        m_sfPPOMCTSMLPKill = makePpomctsMlpKillAgent(env);
        applyPpoBalance(*m_sfPPOMCTSMLPKill);
        ag = m_sfPPOMCTSMLPKill;
        /* 与上面各支同一条约定: 建了对象就把权重载上 */
        auto it = s_weightPaths.find(AGENT_PPOMCTS_MLP_KILL);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    /* [2026-11] 同上: 决策前重写一次贪婪口径 ⇒ 开关运行期即生效 (见另一处决策入口) */
    applyGreedyKillProfile(ag, AGENT_PPOMCTS_MLP_KILL);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_MLP_KILL), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_TOKMOE_KILL 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_TOKMOE_KILL(int color, AgentType agentType)
{
    /* same as above: factory only; budget = agentSimsOf(...) = PPO_TOKMOE_SIMS. */
    PPOMCTSAgent *ag2 = decisionInstance(m_sfPPOMCTSTokMoeKill, AGENT_PPOMCTS_TOKMOE_KILL);
    if (ag2 == nullptr) {
        m_sfPPOMCTSTokMoeKill = makePpomctsTokMoeKillAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoeKill);
        ag2 = m_sfPPOMCTSTokMoeKill;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE_KILL);
        if (it != s_weightPaths.end()) {
            ag2->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag2, color);
    applyGreedyKillProfile(ag2, AGENT_PPOMCTS_TOKMOE_KILL);
    return finishDecisionSearchPPO(ag2, [&] {
        return ag2->selectMove(color, agentSimsOf(AGENT_PPOMCTS_TOKMOE_KILL), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_CONV 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_CONV(int color, AgentType agentType)
{
    /*
       [2026-10 第三轮] PPO+MCTS+AlphaZero, 骨干 = 稀疏 MoE + **conv2d+ResNet 专家**
       (E=4 top-1): 与 AGENT_PPOMCTS / _MLP 共享同一份实现, 只有骨干这一项不同。
       模拟次数 = PPO_SIMS (与 seq 那一支同档: 一次模拟代价同量级, 见 aiThinkRaw 的说明)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSConv, AGENT_PPOMCTS_CONV);
    if (ag == nullptr) {
        /* 构造参数只有 makePpomctsConvAgent 一处 (含通道数), 免得两处漂开 */
        m_sfPPOMCTSConv = makePpomctsConvAgent(env);
        applyPpoBalance(*m_sfPPOMCTSConv);
        ag = m_sfPPOMCTSConv;
        /* 与上面 DQNAB / SACAZ_MOE / PPO-MLP 同一条约定: 建了对象就把权重载上 */
        auto it = s_weightPaths.find(AGENT_PPOMCTS_CONV);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_CONV), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_TOKMOE 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_TOKMOE(int color, AgentType agentType)
{
    /*
       [2026-10 第五轮] token 级 MoE: 与另外几支 PPO 共享同一份实现, 只有骨干不同。
       构造走 makePpomctsTokMoeAgent (含 E/K/只换最后一层 + 2d 编码)。
       模拟次数 = PPO_TOKMOE_SIMS (1400): 实测每模拟代价 ≈ seq 的 1.15x (批量 GEMM
       内核之后), 1400 让一手仍 ≈ 6 s —— 理由与实测读数写在那个常量的注释里。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSTokMoe, AGENT_PPOMCTS_TOKMOE);
    if (ag == nullptr) {
        m_sfPPOMCTSTokMoe = makePpomctsTokMoeAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoe);
        ag = m_sfPPOMCTSTokMoe;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    /* [2026-11 C7] 同上: 决策前重写一次档位 ⇒ 开关运行期即生效 (见另一处决策入口) */
    applyCotProfile(ag, AGENT_PPOMCTS_TOKMOE);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_TOKMOE), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_SEQMLP 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_SEQMLP(int color, AgentType agentType)
{
    /*
       [2026-10 第五轮] 新骨干 (seq 提特征 + 全局摘要适配 -> 稀疏 MoE(MLP 专家)):
       与 AGENT_PPOMCTS / _MLP / _CONV 共享同一份实现, 只有骨干不同。
       模拟次数 = PPO_SIMS (与 seq 同档); 构造走 makePpomctsSeqMlpAgent (含 2d 编码)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSSeqMlp, AGENT_PPOMCTS_SEQMLP);
    if (ag == nullptr) {
        m_sfPPOMCTSSeqMlp = makePpomctsSeqMlpAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqMlp);
        ag = m_sfPPOMCTSSeqMlp;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQMLP);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQMLP), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_SEQPLAIN 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_SEQPLAIN(int color, AgentType agentType)
{
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂 (单 trunk + 共享 FFN):
       与其余 PPO 共享同一份实现, 只有骨干不同。模拟次数 = PPO_SIMS (与 seq 同档);
       构造走 makePpomctsSeqPlainAgent (含 2d 编码, 一处给全)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSSeqPlain, AGENT_PPOMCTS_SEQPLAIN);
    if (ag == nullptr) {
        m_sfPPOMCTSSeqPlain = makePpomctsSeqPlainAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqPlain);
        ag = m_sfPPOMCTSSeqPlain;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQPLAIN);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQPLAIN), 0.0f);
    });
}

/*
 * decideOnEnvRawLocked 的 AGENT_PPOMCTS_TOKMOE_SHARED 分支
 * （从那个 499 行的 switch 里逐字抽出; 参数与原来的局部变量同名, 所以体未改一个字符）
 */
Step ChessBoard::bgDecide_PPOMCTS_SEQLOOP(int color, AgentType agentType)
{
    /*
       [2026-12] 循环深度 (1 块 × loopK=2, 权重共享; A2 臂) 的决策入口。
       与其它 PPO 共享同一份实现, 只有骨干不同; 构造走 makePpomctsSeqLoopAgent
       (含 loopK + 2d 编码, 一处给全), 模拟预算 = PPO_SIMS。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSSeqLoop, AGENT_PPOMCTS_SEQLOOP);
    if (ag == nullptr) {
        m_sfPPOMCTSSeqLoop = makePpomctsSeqLoopAgent(env);
        applyPpoBalance(*m_sfPPOMCTSSeqLoop);
        ag = m_sfPPOMCTSSeqLoop;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_SEQLOOP);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_SEQLOOP), 0.0f);
    });
}

Step ChessBoard::bgDecide_PPOMCTS_CONV_MOE_COT(int color, AgentType agentType)
{
    /*
       [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 的决策入口。
       与其它 PPO 共享同一份实现, 只有骨干 (ConvExperts) + 实测档思维链不同;
       构造走 makePpomctsConvMoeCotAgent (一处给全), 模拟预算 = cotMainSims()
       (档位跟预算一起走, 与 MLP+思维链 同口径)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSConvMoeCot, AGENT_PPOMCTS_CONV_MOE_COT);
    if (ag == nullptr) {
        m_sfPPOMCTSConvMoeCot = makePpomctsConvMoeCotAgent(env);
        applyPpoBalance(*m_sfPPOMCTSConvMoeCot);
        ag = m_sfPPOMCTSConvMoeCot;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_CONV_MOE_COT);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    /* [2026-12-18] 决策前再写一次思维链档位 ⇒ setCotEnabled 运行期生效 (同 MLP+思维链) */
    applyCotProfile(ag, AGENT_PPOMCTS_CONV_MOE_COT);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_CONV_MOE_COT), 0.0f);
    });
}

Step ChessBoard::bgDecide_PPOMCTS_TOKMOE_SHARED(int color, AgentType agentType)
{
    /*
       [2026-11 O17] 共享 trunk 那一支: 与其余 PPO 共享同一份实现, 只有"骨干份数"
       与"头怎么接"不同 (新类 RL::SharedTrunkNet)。模拟次数 =
       PPO_TOKMOE_SHARED_SIMS (每模拟只跑一次骨干 ⇒ 比 tok-moe 多);
       构造走 makePpomctsTokMoeSharedAgent (含 E/K + 2d 编码 + 档位 + 融合开关)。
    */
    PPOMCTSAgent *ag = decisionInstance(m_sfPPOMCTSTokMoeShared,
                                       AGENT_PPOMCTS_TOKMOE_SHARED);
    if (ag == nullptr) {
        m_sfPPOMCTSTokMoeShared = makePpomctsTokMoeSharedAgent(env);
        applyPpoBalance(*m_sfPPOMCTSTokMoeShared);
        ag = m_sfPPOMCTSTokMoeShared;
        auto it = s_weightPaths.find(AGENT_PPOMCTS_TOKMOE_SHARED);
        if (it != s_weightPaths.end()) {
            ag->loadModel(it->second);
        }
    }
    preTrainThenDecide(ag, color);
    /* [2026-11 C7] 决策前重写一次档位 (运行期生效; 与另外两处决策入口同一写法) */
    applyCotProfile(ag, AGENT_PPOMCTS_TOKMOE_SHARED);
    return finishDecisionSearchPPO(ag, [&] {
        return ag->selectMove(color, agentSimsOf(AGENT_PPOMCTS_TOKMOE_SHARED), 0.0f);
    });
}

Step ChessBoard::decideOnEnvRawLocked(int color, AgentType agentType)
{
    switch (agentType) {
    case AGENT_ALPHABETA:
    case AGENT_AB_L1:
    case AGENT_AB_L2:
    case AGENT_AB_L3:
        return bgDecide_AlphaBeta(color, agentType);
    case AGENT_MCTS:
        return bgDecide_MCTS(color, agentType);
    case AGENT_PG:
        return bgDecide_PG(color, agentType);
    case AGENT_DQN:
        return bgDecide_DQN(color, agentType);
    case AGENT_PPOMCTS:
        return bgDecide_PPOMCTS(color, agentType);
    case AGENT_DQNMCTS:
        return bgDecide_DQNMCTS(color, agentType);
    case AGENT_EVAB:
        return bgDecide_EVAB(color, agentType);
    case AGENT_SACAZ:
        return bgDecide_SACAZ(color, agentType);
    case AGENT_SACAZ_MOE:
        return bgDecide_SACAZ_MOE(color, agentType);
    case AGENT_SACAZ_MOE_MLP:
        return bgDecide_SACAZ_MOE_MLP(color, agentType);
    case AGENT_SACAZ_OLD:
        return bgDecide_SACAZ_OLD(color, agentType);
    case AGENT_SACAZ_OLD_MOE:
        return bgDecide_SACAZ_OLD_MOE(color, agentType);
    case AGENT_DQNAB:
        return bgDecide_DQNAB(color, agentType);
    case AGENT_DQNMCTS_MOE:
        return bgDecide_DQNMCTS_MOE(color, agentType);
    case AGENT_PPOMCTS_MLP:
        return bgDecide_PPOMCTS_MLP(color, agentType);
    case AGENT_PPOMCTS_MLP_COT:
        return bgDecide_PPOMCTS_MLP_COT(color, agentType);
    case AGENT_PPOMCTS_MLP_KILL:
        return bgDecide_PPOMCTS_MLP_KILL(color, agentType);
    case AGENT_PPOMCTS_TOKMOE_KILL:
        return bgDecide_PPOMCTS_TOKMOE_KILL(color, agentType);
    case AGENT_PPOMCTS_CONV:
        return bgDecide_PPOMCTS_CONV(color, agentType);
    case AGENT_PPOMCTS_TOKMOE:
        return bgDecide_PPOMCTS_TOKMOE(color, agentType);
    case AGENT_PPOMCTS_SEQMLP:
        return bgDecide_PPOMCTS_SEQMLP(color, agentType);
    case AGENT_PPOMCTS_SEQPLAIN:
        return bgDecide_PPOMCTS_SEQPLAIN(color, agentType);
    /* [2026-12] 循环深度 (1 块 × loopK): 同一套决策, 只有骨干里的循环不同 */
    case AGENT_PPOMCTS_SEQLOOP:
        return bgDecide_PPOMCTS_SEQLOOP(color, agentType);
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一套决策, 骨干 = ConvExperts + 实测档 */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        return bgDecide_PPOMCTS_CONV_MOE_COT(color, agentType);
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        return bgDecide_PPOMCTS_TOKMOE_SHARED(color, agentType);
    default:
        /* 兜底: 同 aiThinkRaw 的 default (加一行 warning, 让它不是静默的降级) */
        qWarning() << "[aiThinkForAgent] 该 agent 类型没有决策分支, 回退 Alpha-Beta:"
                   << agentDisplayName(agentType);
        emitStage(QStringLiteral("① 搜索 / 决策 (Alpha-Beta 深度 %1)").arg(AB_DEPTH));
        ABAgent abAIForAgentDef(env, AB_DEPTH);
        return abAIForAgentDef.getBestMove(color);
    }
}
