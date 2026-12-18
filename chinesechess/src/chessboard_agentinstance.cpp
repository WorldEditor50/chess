/*
 * chessboard_agentinstance.cpp —— **实例的按需创建与权重存取** (阶段 1 / P4)
 *
 *   · agentInstance / makeAgentInstance: 按类型取实例、懒建 (单一构造入口);
 *   · frozenOpponentOverrideFor: 冻结对手时换成的"开场快照实例";
 *   · saveWeightsOf / loadWeightsInto / saveCurrentAgentModel / loadAgentModel:
 *     权重往返的四个口 (含"结构指纹对不上就拒绝"的守卫);
 *   · defaultWeightPath / hasAgentInstance: 标准路径与"有没有实例"。
 *
 * ⚠ 这里的每一个构造点都必须与 chessboard_think.cpp 的决策分支**逐字一致**:
 *   结构指纹对不上 = 每轮载入失败 (不静默, 但白跑)。
 * 依赖: chessboard.h + chessboard_internal.hpp + 各 agent 完整类型
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "rl/weightio.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QDir>
#include <QFile>
#include <QString>
#include <QCoreApplication>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>





/* ================================================================
 *  ---- 对弈模式 (P0-a, 2026-09, dev-selfplay) ----
 * ================================================================
 *
 * 动机与三条语义见 chessboard.h 的 MatchMode 注释。这里只说明**为什么判据写在这里**:
 *
 *   * 在它之前, "对弈时学不学"这件事**没有任何单一判据** —— 每一手都无条件走
 *     preTrainThenDecide, 而 SAC 还有第二条路径 (selectMove 里的 learnFromSearch)。
 *     实测 (test_match [2.7c]): 关掉界面的"探索+预训练"之后, PPO 0 次更新、
 *     而 SAC+AZ **仍然每手 20 次** —— 于是"关掉探索 = 只看不下"只对一部分 agent 成立。
 *   * 所以本模式必须**同时**管住两条路径, 而且判据只能有一处, 否则一定会漏:
 *       ① 每手一次更新 (preTrainThenDecide)          -> updateEnabledForSide
 *       ② 从自己的搜索学一次 (SAC learnFromSearch)   -> searchLearningEnabled
 *     两者在 MATCH_NO_LEARN 下都返回 false; MATCH_EVAL 下只放行 A 那一侧。
 *
 * ⚠ 用 `m_matchRunning` 区分"这是对弈还是人机": 人机对战 (aiThink) 沿用原有行为,
 *   不受对弈模式影响 (用户没有要求改人机那条路)。
 */

AgentBase *ChessBoard::agentInstance(AgentType type) const
{    /* 静态成员: 与 aiThinkForAgentRaw 里按需 new 出来的是**同一批对象** (单一来源)。 */
    switch (type) {
    case AGENT_PG:          return m_sfPG;
    case AGENT_DQN:         return m_sfDQN;
    case AGENT_PPOMCTS:     return m_sfPPOMCTS;
    case AGENT_PPOMCTS_MLP: return m_sfPPOMCTSMLP;
    /* [2026-10 第三轮] 同一个类的第三个骨干 (conv2d+ResNet 专家) */
    case AGENT_PPOMCTS_CONV: return m_sfPPOMCTSConv;
    /* [2026-10 第五轮] 同一个类的第四个骨干 (seq 提特征 + 摘要适配 + MLP 专家) */
    case AGENT_PPOMCTS_SEQMLP: return m_sfPPOMCTSSeqMlp;
    /* [2026-10 第五轮] 同一个类的第五个骨干 (token 级 MoE) */
    case AGENT_PPOMCTS_TOKMOE: return m_sfPPOMCTSTokMoe;
    /* [2026-11 O17] 同一个类的第七个骨干 (共享 trunk): 自己的常驻实例 */
    case AGENT_PPOMCTS_TOKMOE_SHARED: return m_sfPPOMCTSTokMoeShared;
    /* [2026-11] MLP 专家 + 思维链: 自己的常驻实例 (与 mlp 那一支不同对象) */
    case AGENT_PPOMCTS_MLP_COT: return m_sfPPOMCTSMLPCot;
    /* [2026-11] MLP 专家 + 贪婪杀敌: 自己的常驻实例 (奖励旋钮是实例成员, 不能共用) */
    case AGENT_PPOMCTS_MLP_KILL: return m_sfPPOMCTSMLPKill;
    /* [2026-11] token-MoE + greedy-kill: its own resident instance */
    case AGENT_PPOMCTS_TOKMOE_KILL: return m_sfPPOMCTSTokMoeKill;
    /* [2026-10 第五轮 · 下一步实验] 同一个类的第六个骨干 (无路由对照臂) */
    case AGENT_PPOMCTS_SEQPLAIN: return m_sfPPOMCTSSeqPlain;
    /* [2026-12] 循环深度 (1 块 × loopK, 权重共享): 自己的常驻实例 */
    case AGENT_PPOMCTS_SEQLOOP: return m_sfPPOMCTSSeqLoop;
    /* [2026-12-18] MoE conv 专家 + 思维链: 自己的常驻实例 (档位是实例成员, 不能与 conv-dense 共用) */
    case AGENT_PPOMCTS_CONV_MOE_COT: return m_sfPPOMCTSConvMoeCot;
    case AGENT_DQNMCTS:     return m_sfDQNMCTS;
    case AGENT_EVAB:        return m_sfEVAB;
    case AGENT_SACAZ:       return m_sfSACAZ;
    case AGENT_SACAZ_MOE:   return m_sfSACAZMoe;
    case AGENT_SACAZ_MOE_MLP: return m_sfSACAZMoeMlp;
    case AGENT_SACAZ_OLD:   return m_sfSACAZOld;
    case AGENT_SACAZ_OLD_MOE: return m_sfSACAZOldMoe;
    case AGENT_DQNAB:       return m_sfDQNAB;
    /* DQN+MCTS (MoE+TB 专家): 独立类 (src/dqnmctsmoetbagent.h) */
    case AGENT_DQNMCTS_MOE: return m_sfDQNMCTSMOE;
    default:                return nullptr;   /* Alpha-Beta / MCTS: 没有常驻对象 */
    }
}

/* ================================================================
 *  ---- 冻结对手 (B 方) 的权重快照 (P0-b 收尾) ----
 *
 *  语义与理由见 chessboard.h 的那一段。这里只写**三个容易写错的地方**:
 *
 *  1. 快照必须在**对局循环之前**取。放到"B 第一手决策时再取"看起来更省 (那时常驻
 *     实例一定已经建好了), 但**A 已经学过一手了** —— 而 A 与 B 共用同一个常驻实例,
 *     于是那份"开场快照"里已经混进了 A 的第一次更新。表现是"评估仍然不完全干净",
 *     且完全看不出来 (差的那一点梯度没有任何读数)。
 *  2. 常驻实例不存在时, 先按**决策路径同一套参数**把它建出来 + 载入扫描到的权重,
 *     再取快照。判据用 s_weightPaths (与 startupLoad 同一份), 不能自己拼文件名 ——
 *     PPO+MCTS 曾经因为"扫描的名字与实际写出的名字不一致"而从来没被载入过。
 *     ⚠ 这里**只在该类型没有实例时**才调 loadAgentModel: 实例已存在时再 load 会把
 *     内存里已经学到的东西覆盖掉 (评估模式里 A 的在线学习成果)。
 *  3. 冻结实例的类型分派与决策路径共用 makeAgentInstance: 构造参数写错的后果是
 *     save/load 结构指纹不匹配 (当场失败) 或**静默换骨干** (SAC 三支), 两种都不该
 *     靠"记得同步改两处"来避免。
 *  4. **[2026-11 O1] 构造参数必须与常驻实例**逐字一致**, 尤其是 `shared` 口径**。
 *     事故形态 (chinesechess/docs/agent_optimization_plan_2026_11.md O1): 常驻那 10 个构造点
 *     全是 `shared=false` (Separate 口径), 而这里原来写的是 `true` (Shared 口径) ——
 *     两种口径写出的文件集**互斥** (`_actor/_q1/_q2` vs `_trunk/_actorhead/_q1head`,
 *     见 sacazmoetbagent.cpp 的 saveModel/loadModel), 于是
 *       freeze: ①存常驻实例 (Separate) → `_actor...`
 *               ②建冻结实例 (Shared)  → ③load 只找 `_trunk` → **读不到**
 *     表现是"评估模式下 B 其实没被冻结": A 每学一次, B 用的那份权重当场就变,
 *     而报告里那一行会写"冻结失败" —— 但胜负已经算完了。
 *     所以这两处 `shared` 一律 `false`; 以后加新 agent 时, 这个参数必须从常驻构造点
 *     抄, 不许在这里另写一个值。
 * ================================================================ */

/*
 * frozenOpponentOverrideFor - 这一手要不要改用冻结实例 (唯一判据)
 *
 * 三个条件必须同时成立:
 *   * 有冻结实例 (评估模式开场建好了);
 *   * 类型对得上 (每个类型的 case 只会问到自己的类型);
 *   * **这一手是冻结方** (SIDE_FROZEN) 且**正在对弈**。
 * 最后一条是"人机那条路不许被卷进来"的保险: 冻结实例只在 matchAgents 生命周期内存在,
 * 而人机决策 (aiThinkRaw) 从不在对局期间发生 —— 就算以后有人让它发生, 这里也会拦住
 * (人机里 AI 也是 SIDE_FROZEN, 但它用的必须是它自己那份常驻权重)。
 */
AgentBase *ChessBoard::frozenOpponentOverrideFor(AgentType type) const
{
    if (m_frozenOpponent == nullptr || type != m_frozenOpponentType) {
        return nullptr;
    }
    if (!m_matchRunning.load() || m_sideRole != SIDE_FROZEN) {
        return nullptr;
    }
    /*
       诊断计数: "B 方实际用快照走了多少手"。
       为什么需要它: "建了冻结实例"与"决策真的走了它"是两件事 —— 只断言前者的话,
       decisionInstance 那一行被谁改回 m_sfXXX 都测不出来 (而那就是本工程最怕的
       "改了但静默失效")。计数为 0 = 快照建了却没被用上。
    */
    m_frozenDecisions.fetch_add(1);
    return m_frozenOpponent;
}

/*
 * makeAgentInstance - 按类型新建一个实例 (不登记到常驻指针上)
 *
 * 构造参数必须与 aiThinkForAgentRaw / loadAgentModel / 后台训练那几处**逐字一致**;
 * 与 SAC 三支共用 createSACAZAgent / createSACAZLegacyAgent 那一条"唯一构造点"
 * 约定 (见那两个函数的注释)。
 */
AgentBase *ChessBoard::makeAgentInstance(AgentType type)
{
    switch (type) {
    case AGENT_PG: {
        PGEagent *pg = new PGEagent(env, 64, 0.9f, 0.01f, 1.0f);
        applyPgTruncationReward(*pg);
        return pg;
    }
    case AGENT_DQN:       return new DQNAgent(env, 64, 0.99f, 0.001f, 1.0f);
    case AGENT_PPOMCTS: {
        /*
           `applyPpoBalance` 必须在**任何前向之前**调用 —— 它给 MoE 门控接线
           (偏置均衡默认开; MLP 门控按常量决定)。见 applyPpoBalance 的说明。
           `enableMlpGate` 是幂等的, 所以"工厂建网"与"决策路径兜底建网"两处都接
           也不会互相破坏。
        */
        PPOMCTSAgent *ag = makePpomctsAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_MLP: {
        /* 骨干参数 (64, 0.1f, true, MlpExperts) 必须与决策路径一致, 否则结构指纹对不上 */
        PPOMCTSAgent *ag = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_MLP_COT: {
        /*
           [2026-11] 与 mlp 那一支是**同一个类/同一个骨干**, 差别只有默认开着第一档思维链
           档位 (见 makePpomctsMlpCotAgent)。所以构造必须走它自己那一个工厂: 手抄一遍
           (看起来"参数都写对了") 的老路是结构/档位对不上 —— 档位不进权重文件, 权重往
           返一次也看不出来, 只有读数会安静地少一节。
        */
        PPOMCTSAgent *ag = makePpomctsMlpCotAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_MLP_KILL: {
        /*
           [2026-11] 与 mlp 那一支是**同一个类/同一个骨干**, 差别只有奖励口径
           (贪婪杀敌, 见 makePpomctsMlpKillAgent)。构造必须走它自己那一个工厂: 手抄
           一遍 "参数都写对了" 的老路得到的是"结构一样、奖励没换"的实例, 而奖励不进
           权重文件 ⇒ 载入/保存/对弈全都看不出来, 只有读数和棋力会安静地不同。
        */
        PPOMCTSAgent *ag = makePpomctsMlpKillAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_TOKMOE_KILL: {
        /* token-MoE base, only the reward profile differs -> must use its own factory. */
        PPOMCTSAgent *ag2 = makePpomctsTokMoeKillAgent(env);
        applyPpoBalance(*ag2);
        return ag2;
    }
    case AGENT_PPOMCTS_CONV: {
        /*
           conv 骨干那一支: 参数 (含通道数 = PPO_CONV_CHANNELS) 只有 makePpomctsConvAgent
           一处给全 —— 手抄一遍就是"训练用的那一支与决策用的那一支结构不一致"的老路。
        */
        PPOMCTSAgent *ag = makePpomctsConvAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_SEQMLP: {
        /*
           [2026-10 第五轮] 新骨干: 参数 (含 seqTokDim / seqAdaptive / 2d 位置编码) 只有
           makePpomctsSeqMlpAgent 一处给全 —— 与 conv 那一支同一条纪律: 手抄参数就是
           "训练用的那一支与决策用的那一支结构指纹对不上"的老路。
        */
        PPOMCTSAgent *ag = makePpomctsSeqMlpAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_TOKMOE: {
        /*
           [2026-10 第五轮] token 级 MoE: 参数 (含 E/K/只换最后一层/2d 位置编码) 只有
           makePpomctsTokMoeAgent 一处给全 —— 同一条纪律: 手抄参数就是"训练用的那支与
           决策用的那支结构指纹/路由开关对不上"的老路。
        */
        PPOMCTSAgent *ag = makePpomctsTokMoeAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_SEQPLAIN: {
        /*
           [2026-10 第五轮 · 下一步实验] 无路由对照臂: 参数 (含 2d 位置编码) 只有
           makePpomctsSeqPlainAgent 一处给全 —— 同一条纪律 (手抄参数 = 结构指纹对不上)。
        */
        PPOMCTSAgent *ag = makePpomctsSeqPlainAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_SEQLOOP: {
        /* [2026-12] 循环深度: 参数 (含 loopK=2 + 2d 位置编码) 只有 makePpomctsSeqLoopAgent 一处给全 */
        PPOMCTSAgent *ag = makePpomctsSeqLoopAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_CONV_MOE_COT: {
        /*
           [2026-12-18] MoE conv2d+ResNet 专家 + 思维链: 参数 (ConvExperts + 实测档思维链)
           只有 makePpomctsConvMoeCotAgent 一处给全 —— 同一条纪律: 手抄参数就是
           "训练/决策两支结构或档位对不上"的老路。
        */
        PPOMCTSAgent *ag = makePpomctsConvMoeCotAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_PPOMCTS_TOKMOE_SHARED: {
        /*
           [2026-11 O17] 共享 trunk: 参数 (含 E/K + 2d 位置编码 + 思维链档位 +
           叶子融合开关) 只有 makePpomctsTokMoeSharedAgent 一处给全 —— 同一条纪律:
           手抄参数就是"训练用的那支与决策用的那支"结构/档位对不上的老路。
        */
        PPOMCTSAgent *ag = makePpomctsTokMoeSharedAgent(env);
        applyPpoBalance(*ag);
        return ag;
    }
    case AGENT_DQNMCTS:   return new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
    case AGENT_EVAB:      return new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
    case AGENT_SACAZ:     return createSACAZAgent(env, AGENT_SACAZ, m_dynamicReward);
    /*
       [2026-09 独立类] AGENT_SACAZ_MOE 走它自己的构造点 (`SACAZMoETbAgent`) ——
       与 AGENT_SACAZ (纯 MLP 的 SACAZAgent) 已经不是同一个类了, 手写
       `new SACAZAgent(...)` 也建不出这支骨干 (它会静默变成纯 MLP)。
    */
    case AGENT_SACAZ_MOE: return createSACAZMoETbAgent(env, false, m_dynamicReward);
    /* [2026-09 独立类] MoE+MLP 那一支: 同样走它自己的构造点 (手写 new SACAZAgent 建不出这个骨干) */
    case AGENT_SACAZ_MOE_MLP: return createSACAZMoEMlpAgent(env, false, m_dynamicReward);
    /* 还原版是**独立类**: 必须走它自己那个构造点, 手写 new SACAZAgent 会静默换口径 */
    case AGENT_SACAZ_OLD:     return createSACAZLegacyAgent(env, AGENT_SACAZ_OLD);
    case AGENT_SACAZ_OLD_MOE: return createSACAZLegacyAgent(env, AGENT_SACAZ_OLD_MOE);
    case AGENT_DQNAB: {
        DQNABAgent *a = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                       DQNABAgent::Backbone::SparseMoeTb);
        a->nodeBudget = DQNAB_NODES;      /* 与 aiThinkRaw 同一预算, 否则搜索行为不一致 */
        return a;
    }
    case AGENT_DQNMCTS_MOE: {
        /*
           [2026-09 dev-dqnmcts-moetb] 独立类 DQNMCTSMOETbAgent。构造参数必须与
           aiThinkRaw / loadAgentModel / 后台训练那几处**逐字一致** (见本函数头注释) ——
           它不含骨干开关 (denseMoe 走默认 false), 所以两处 ctor 的差别只可能在
           隐层宽度与那几个超参上。
        */
        DQNMCTSMOETbAgent *a = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                                                     1.0f, 1.5f);
        a->simulations = DQNMCTS_MOE_SIMS;   /* 与 aiThinkRaw 同一预算 */
        return a;
    }
    default:
        return nullptr;   /* 纯搜索 agent (AB 各档 / MCTS): 没有实例可建 */
    }
}

/*
 * saveWeightsOf / loadWeightsInto - "指定实例"的权重读写 (类型分派只有这一份)
 *
 * saveCurrentAgentModel / loadAgentModel 与冻结快照的取数、审计都走这里:
 * 三处各写一遍 switch 的话, "新加一个 agent 类型"时漏掉一处就是静默失效
 * (而那正是本工程反复栽的那个跟头)。
 */
bool ChessBoard::saveWeightsOf(AgentBase *inst, AgentType type, const std::string &filepath)
{
    if (inst == nullptr) {
        return false;
    }
    switch (type) {
    case AGENT_PG:          return static_cast<PGEagent *>(inst)->savePolicy(filepath);
    case AGENT_DQN:         return static_cast<DQNAgent *>(inst)->saveModel(filepath);
    case AGENT_PPOMCTS:     return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-11] MLP 专家 + 思维链: 写同样的 _actor/_critic */
    case AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同一个类, 写同样的 _actor/_critic (前缀不同) */
    case AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类, 写同样的 _actor/_critic (前缀不同) */
    case AGENT_PPOMCTS_TOKMOE_KILL:
    case AGENT_PPOMCTS_MLP: return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-10 第三轮] conv 骨干那一支: 同一个类, 只是权重文件不同 (<prefix>_actor/_critic) */
    case AGENT_PPOMCTS_CONV: return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-10 第五轮] 新骨干: 同一个类的第四个 Backbone, 写同样的 _actor/_critic */
    case AGENT_PPOMCTS_SEQMLP: return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-10 第五轮] token 级 MoE: 同一个类的第五个 Backbone, 写同样的 _actor/_critic */
    case AGENT_PPOMCTS_TOKMOE: return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类的第六个 Backbone, 同样两个文件 */
    case AGENT_PPOMCTS_SEQPLAIN:
        return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-12] 循环深度: 同一个类, 写自己前缀的 _actor/_critic (带 #LOOP:2 标记) */
    case AGENT_PPOMCTS_SEQLOOP:
        return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 写自己前缀的 _actor/_critic */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    /* [2026-11 O17] 共享 trunk: 同样两个文件 (`_critic` 里只有价值头, 见 save 的说明) */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        return static_cast<PPOMCTSAgent *>(inst)->saveModel(filepath);
    case AGENT_DQNMCTS:     return static_cast<DQNMCTSAgent *>(inst)->saveModel(filepath);
    case AGENT_EVAB:        return static_cast<EVABAgent *>(inst)->saveModel(filepath);
    case AGENT_SACAZ:       return static_cast<SACAZAgent *>(inst)->saveModel(filepath);
    case AGENT_SACAZ_MOE:   return static_cast<SACAZMoETbAgent *>(inst)->saveModel(filepath);
    case AGENT_SACAZ_MOE_MLP: return static_cast<SACAZMoEMlpAgent *>(inst)->saveModel(filepath);
    case AGENT_SACAZ_OLD:
        return static_cast<SACAZLegacyAgent *>(inst)->saveModel(filepath);
    case AGENT_SACAZ_OLD_MOE:
        return static_cast<SACAZLegacyAgent *>(inst)->saveModel(filepath);
    case AGENT_DQNAB:       return static_cast<DQNABAgent *>(inst)->saveModel(filepath);
    /* DQN+MCTS (MoE+TB 专家): 独立类, 写 <prefix>_trunk + <prefix>_q (见 weightFilesOf) */
    case AGENT_DQNMCTS_MOE:
        return static_cast<DQNMCTSMOETbAgent *>(inst)->saveModel(filepath);
    default:                return false;      /* 纯搜索 agent: 没有权重 */
    }
}

bool ChessBoard::loadWeightsInto(AgentBase *inst, AgentType type, const std::string &filepath)
{
    if (inst == nullptr) {
        return false;
    }
    switch (type) {
    case AGENT_PG:          return static_cast<PGEagent *>(inst)->loadPolicy(filepath);
    case AGENT_DQN:         return static_cast<DQNAgent *>(inst)->loadModel(filepath);
    case AGENT_PPOMCTS:     return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    case AGENT_PPOMCTS_MLP: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-10 第三轮] 同上: 三个骨干预共一个类, 差别只在权重文件的前缀 */
    case AGENT_PPOMCTS_CONV: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-10 第五轮] 新骨干: 同一个类的第四个 Backbone, 读同样的 _actor/_critic */
    case AGENT_PPOMCTS_SEQMLP: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-10 第五轮] token 级 MoE: 读同样的 _actor/_critic */
    case AGENT_PPOMCTS_TOKMOE: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 读同样的 _actor/_critic */
    case AGENT_PPOMCTS_SEQPLAIN: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-12] 循环深度: 读自己前缀的 _actor/_critic (带 #LOOP:2 标记, 错配响亮失败) */
    case AGENT_PPOMCTS_SEQLOOP: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-12-18] MoE conv 专家 + 思维链: 读自己前缀的 _actor/_critic (ConvExperts 结构) */
    case AGENT_PPOMCTS_CONV_MOE_COT: return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    /* [2026-11 O17] 共享 trunk: 读自己的 _actor (骨干+策略头) / _critic (价值头) */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-11] MLP 专家 + 思维链: 读自己的 _actor/_critic */
    case AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: 读自己的 _actor/_critic */
    case AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 读自己的 _actor/_critic */
    case AGENT_PPOMCTS_TOKMOE_KILL:
        return static_cast<PPOMCTSAgent *>(inst)->loadModel(filepath);
    case AGENT_DQNMCTS:     return static_cast<DQNMCTSAgent *>(inst)->loadModel(filepath);
    case AGENT_EVAB:        return static_cast<EVABAgent *>(inst)->loadModel(filepath);
    case AGENT_SACAZ:       return static_cast<SACAZAgent *>(inst)->loadModel(filepath);
    case AGENT_SACAZ_MOE:   return static_cast<SACAZMoETbAgent *>(inst)->loadModel(filepath);
    case AGENT_SACAZ_MOE_MLP: return static_cast<SACAZMoEMlpAgent *>(inst)->loadModel(filepath);
    case AGENT_SACAZ_OLD:
        return static_cast<SACAZLegacyAgent *>(inst)->loadModel(filepath);
    case AGENT_SACAZ_OLD_MOE:
        return static_cast<SACAZLegacyAgent *>(inst)->loadModel(filepath);
    case AGENT_DQNAB:       return static_cast<DQNABAgent *>(inst)->loadModel(filepath);
    /* DQN+MCTS (MoE+TB 专家): 独立类, 读同样的 <prefix>_trunk + <prefix>_q */
    case AGENT_DQNMCTS_MOE:
        return static_cast<DQNMCTSMOETbAgent *>(inst)->loadModel(filepath);
    default:                return false;      /* 纯搜索 agent: 没有权重 */
    }
}


/* ================================================================
 *  保存AI模型权重
 * ================================================================ */

/*
 * defaultWeightPath - 每个 agent 的正式权重路径 (单一来源)
 *
 * 这些字符串以前散在 shutdownSave() 里, 而"对弈结束后保存"在 GUI 里另有一套
 * (走文件对话框, 默认文件名还不一样) —— 两套名字不一致就会静默失效: 用户以为
 * 存上了, 下次启动读的却是另一个文件。现在统一到这里。
 */
/*
   [2026-11 遗留修复 · 表驱动] 原来是 21 个 case 的 switch;
   现在是一张表 + 一次线性查表 (agent 类型只有 27 个, 查表开销可忽略)。
   加一支 agent = 表里加一行 (以前是 switch 里加一个 case)。
   每个 case 的注释逐字挪到对应表行上方 (同一注释块只出现一次)。
*/
struct DefaultWeightPathEntry
{
    ChessBoard::AgentType type;
    std::string value;
};
static const DefaultWeightPathEntry kDefaultWeightPathTable[] = {
    { ChessBoard::AGENT_PG, "weights/pg_agent.dat" },
    { ChessBoard::AGENT_DQN, "weights/dqn_agent.dat" },
    /* PPO+MCTS 系: 前缀 -> <prefix>_actor / _critic (两种骨干各一个文件前缀)
    [2026-10] AGENT_PPOMCTS 的骨干换成了序列 Transformer 专家 (见 PPOMCTS_BACKBONE),
    所以它的前缀也换了 —— 结构指纹不同, 沿用旧前缀只会每次都载入失败, 而旧文件
    (`weights/ppomcts_agent.dat_*`, TB 结构) 留在盘上给 TB/MLP 那一侧用, 不会被覆盖。 */
    { ChessBoard::AGENT_PPOMCTS, "weights/ppomcts_seq_agent.dat" },
    { ChessBoard::AGENT_PPOMCTS_MLP, "weights/ppomcts_mlp_agent.dat" },
    /*
    [2026-10 第五轮] 新骨干 (seq 提特征 + 摘要适配 + MLP 专家) 的正式前缀。
    原因与上面那条完全一样: 结构指纹不同, 必须新找一个名字 —— 绝不能复用
    `ppomcts_mlp_agent.dat` (参数量差 91,731 + 741, 载入会拒; 更糟的是后台训练
    的自动保存会覆盖现役 MLP 骨干的权重)。
    */
    { ChessBoard::AGENT_PPOMCTS_SEQMLP, "weights/ppomcts_seqmlp_agent.dat" },
    /*
    [2026-10 第五轮] token 级 MoE 的正式前缀。必须单独一个名字: 它写出的权重里
    多出 `#TOKMOE:E:K:D:dff:mask` 标记行, 参数总量也比 seq-mlp 大 (最后一层 FFN 换成
    E 个专家) —— 复用任何既有前缀都会让"载入时结构不符"变成一次看起来像文件损坏的失败。
    */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE, "weights/ppomcts_tokmoe_agent.dat" },
    /*
    [2026-11 O17] 共享 trunk 那一支的正式前缀。**必须单独一个名字**: 它的参数量
    比 tok-moe 少一份骨干, 而且 `_critic` 文件里只有价值头 (没有骨干) ——
    复用 tok-moe 的前缀会让载入变成"看起来像文件损坏"的结构不匹配失败。
    */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED, "weights/ppomcts_tokmoe_shared_agent.dat" },
    /* [2026-11] MLP 专家 + 思维链: 结构同 mlp 那一支, 但口径不同 ⇒ 必须分开存 */
    { ChessBoard::AGENT_PPOMCTS_MLP_COT, "weights/ppomcts_mlp_cot_agent.dat" },
    /*
    [2026-11] MLP 专家 + 贪婪杀敌: **结构同 mlp 那一支逐位相同** (同一个骨干、同样两个
    文件、同样参数量), 所以"载错权重"这件事**参数守卫挡不住** —— 前缀是唯一的分界线。
    共用 `ppomcts_mlp_agent.dat` 的后果是两支的权重互相覆盖, 而且载入一定会成功,
    只有棋风/读数会安静地变成另一支的 (与 mlp-cot 分开存是同一条纪律)。
    */
    { ChessBoard::AGENT_PPOMCTS_MLP_KILL, "weights/ppomcts_mlp_kill_agent.dat" },
    /*
    [2026-11] token-MoE + 贪婪杀敌: 结构与基座**逐位相同** (同骨干、同两个文件),
    参数守卫挡不住交叉载入 ⇒ 前缀是唯一分界线, 必须分开存。
    */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL, "weights/ppomcts_tokmoe_kill_agent.dat" },
    /*
    [2026-10 第五轮 · 下一步实验] 无路由对照臂的正式前缀。必须单独一个名字:
    它的参数量 (actor 727,735) 与 seq (1,009,772) / seqmlp / tok-moe (802,491) 都不同,
    复用任何既有前缀都会让"载入时结构不符"变成一次看起来像文件损坏的失败。
    */
    { ChessBoard::AGENT_PPOMCTS_SEQPLAIN, "weights/ppomcts_seqplain_agent.dat" },
    /*
    [2026-12] 循环深度 (seq-loop) 的正式前缀。**必须单独一个名字**:
    它写出的权重里多一行 `#LOOP:2` 标记, 参数量 (actor ~842,860) 与 seq / seqplain 都不同,
    复用任何前缀都会让"载入时结构不匹配"变成一次看起来像文件损坏的失败。
    */
    { ChessBoard::AGENT_PPOMCTS_SEQLOOP, "weights/ppomcts_seqloop_agent.dat" },
    /*
    [2026-12-18 用户口径] **MoE conv2d+ResNet 专家 + 思维链** 的正式前缀。
    它**刻意沿用** `weights/ppomcts_conv_agent.dat` —— 那份 6.9 MB 的检查点就是 MoE 版
    conv 的 (actor 1,291,884 参数), 与本支的骨干 (Backbone::ConvExperts, E=4 top-1)
    **逐位相同** ⇒ 界面一装上就有真权重, 不是空网。上面 AGENT_PPOMCTS_CONV 那段注释里
    "该前缀不再被读取"这句因此作废: 它现在归本支 (那一支用的是
    `ppomcts_conv_dense_agent.dat`, 无 MoE, 两者结构不同, 互不通用)。
    */
    { ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT, "weights/ppomcts_conv_agent.dat" },
    /*
    [2026-10-17 用户口径] **AGENT_PPOMCTS_CONV 换成独立类** (`PPOMCTSConvAgent`:
    无 MoE 的深 ConvResNet, 6 个残差块)。前缀**必须随结构换名** —— 新结构少 3 份专家
    与门控, 参数总量与张量写序都变了; 共用 `ppomcts_conv_agent` 会让
    "载入旧 MoE 权重" 变成一次**看起来像文件损坏**的失败, 而不是一句"这不是我这一支的权重"。
    因此:
    * 存量 `weights/ppomcts_conv_agent.dat_*` (MoE 版, 6.9 MB) **不再被读取**,
    但文件保留 —— bench/train 工具仍能建 MoE 版做对照;
    * 本支从空网起步 (`ppomcts_conv_dense_agent`), 想有强度必须自己训/BC。
    */
    { ChessBoard::AGENT_PPOMCTS_CONV, "weights/ppomcts_conv_dense_agent.dat" },
    { ChessBoard::AGENT_DQNMCTS, "weights/dqnmcts_agent.dat" },
    { ChessBoard::AGENT_EVAB, "weights/evab_agent.dat" },
    /* SAC+AZ 系: 前缀 -> <prefix>_actor / _q1 / _q2 (共享口径那一支是 _trunk + 三个头) */
    { ChessBoard::AGENT_SACAZ, SACAZAgent::defaultWeightPrefix() },
    /*
    [2026-09 dev-sacmoetb] SAC+AZ-MoE 改用**共享骨干**口径 ⇒ 必须换前缀。
    为什么不能继续用 "weights/sacaz_moe_agent": 两个口径写出的文件**个数与语义都
    不同** (独立: _actor/_q1/_q2 三份完整网络; 共享: _trunk/_actorhead/_q1head/_q2head),
    共用一个前缀时 `loadModel` 会去找 _trunk 而找不到 -> 返回 false (还算看得见),
    但更坏的是"有人为了兼容而补一条回退": 那会把独立口径的 `_actor/_q1/_q2` 里的
    **第一份骨干**当成共享骨干、另外两份直接丢掉 —— 静默、不报错、训练还在继续。
    */
    /*
    [2026-09 独立类] TB 那一支的前缀现在由**它自己的类**给出 (拆分前借的是
    SACAZAgent 的静态函数, 因为两个骨干挤在一个类里)。值不变 = 界面存量模型照旧能载入。
    */
    { ChessBoard::AGENT_SACAZ_MOE, SACAZMoETbAgent::sharedWeightPrefix() },
    /*
    MoE+MLP 那一支: 它自己的前缀 (weights/sacaz_moe_mlp_shared_agent)。
    **绝不能用 TB 那个值**: 两者骨干不同 ⇒ 权重结构不同, 共用前缀会让一个骨干
    静默覆盖另一个 (见 sacazmoemlpagent.cpp 里 sharedWeightPrefix 的说明)。
    */
    { ChessBoard::AGENT_SACAZ_MOE_MLP, SACAZMoEMlpAgent::sharedWeightPrefix() },
    /*
    59e5233 行为还原版: **独立前缀**, 由那个类自己给出 (weights/sacaz_old_agent)。
    绝不能用 SACAZAgent::defaultWeightPrefix() —— 那是"当前口径"那一支的文件,
    两者参数结构相同, 结构指纹挡不住, 于是错误只会在训练很多轮之后以
    "棋力对不上训练量"的形式出现。见 sacazlegacyagent.h 的头注释。
    它的 TB 专家骨干那一支再分一个前缀 (同一个类的另一个 Backbone ⇒ 另一个
    参数量), 由类的重载 defaultWeightPrefix(Backbone) 给出**单一来源** ——
    这里不再手抄字符串, 免得两条前缀漂移。
    */
    { ChessBoard::AGENT_SACAZ_OLD, SACAZLegacyAgent::defaultWeightPrefix() },
    { ChessBoard::AGENT_SACAZ_OLD_MOE, SACAZLegacyAgent::defaultWeightPrefix(SACAZLegacyAgent::Backbone::SparseMoeTb) },
    /*
    DQN+AB: 前缀 -> <prefix>_trunk / _v / _a。
    [2026-10-15] 改走**类自己的** `defaultWeightPrefix()` —— 本轮它的骨干换成了
    序列专家 (`-DDQNAB_MOE_EXPERT_SEQ=1`), 前缀随之变成 `weights/dqnab_seq_agent`;
    这里如果继续手抄 "weights/dqnab_agent", 启动扫描/退出保存探测的就是 TB 那一份
    文件名, 而类的存取守卫会拒绝它 ⇒ **界面这一支永远读写不了权重** (正是本文件
    反复记过的"前缀手抄成两份就会漂移"的形状)。默认构建下这个函数返回的仍是
    `weights/dqnab_agent`, 与改动前逐字相同。
    */
    { ChessBoard::AGENT_DQNAB, DQNABAgent::defaultWeightPrefix() },
    /*
    [2026-09 dev-dqnmcts-moetb] DQN+MCTS (稀疏MoE+TB专家): **前缀** ->
    <prefix>_trunk / <prefix>_q (不是文件名)。
    与旧类 AGENT_DQNMCTS 的 `weights/dqnmcts_agent.dat` 刻意分开: 两者参数量与结构
    都不同, 共用前缀 = 后训练的那一支静默覆盖另一支 (理由见类的头注释"权重文件"段)。
    字符串取自类自己的 `defaultWeightPrefix()` (与三支 SAC 同一手法): 前缀一旦手抄成
    两份, weightFilesOf() 探测的名字就会与 saveModel 写出的名字漂移 —— 那正是
    PPO+MCTS 当年 279 MB 权重从来没被载入过的形状 (见上面那段说明)。
    */
    { ChessBoard::AGENT_DQNMCTS_MOE, DQNMCTSMOETbAgent::defaultWeightPrefix() },
};

/*
   ============================================================================
    [2026-12] **权重根目录探测**（"从 build 目录启动界面 ⇒ 一个权重都载不到"）
   ============================================================================
   为什么要它:`kDefaultWeightPathTable` 里的路径是 `weights/xxx`, **相对进程的当前
   工作目录**。2026-12 的目录重组把 `weights/` 挪到了 `chinesechess/weights/`, 而
   `build/Desktop_…/weights/` 里现在只剩测试写的 `_temp_*` ⇒ 从 build 目录启动
   `chess.exe`（仓库自己的 `tools/verify_*.ps1` 就是这么启的）时**一个权重都不载入**,
   界面静默地在随机权重上跑 —— selfcheck 只打一行"没有已加载的模型"。

   实测（2026-12-16, `chess.exe` + `QT_QPA_PLATFORM=offscreen`）:
     * cwd = `build/Desktop_Qt_6_9_2_MSVC2022_64bit-Release`:
       `[selfcheck] 没有已加载的模型 (weights/ 下没有权重文件…)` —— **没有一行 `[weights] … ms`**
     * cwd = `chinesechess`（weights 在它下面）:
       `[weights] PPO+MCTS: 329 ms` / token-MoE+kill 115 / MLP+cot 430 / MLP+kill 429 /
       seq-mlp 471 / seq+tok-MoE 117 / seq-plain 98 —— 7 组全部载入, 并且每支都印
       `[PPOMCTS] 叶子估值手工混入: b=1.00 K=2.00` 与 `= evaluatePositional()`

   做法（**只在 cwd 下找不到时才找**, 找到就换根, 一个都没找到就保持老行为逐字不变）:
     ① `weights/`（cwd 下, 老行为）—— 有文件就用它, **不打印任何东西**;
     ② 可执行文件目录起算的若干候选（见 kCands）, 第一个"里面确实有某个 agent 权重文件"
        的目录胜出, 并**响亮打一行** `[weights] 根目录 = …（cwd 下没有 weights/）`;
     ③ 都没有 ⇒ 返回空根 = 与改动前逐字相同（测试/bench 里的临时权重路径不受影响）。

   ⚠ 探测用 `agentWeightFilesOf()` 的**同一份名字**（不另写一套文件名 —— "启动扫描的
     名字与 saveModel 写出来的名字必须同源"这条纪律见 lifecycle 里那段教训）。
     递归保护: 探测时会回调 `defaultWeightPath()`, 所以下面先把 `g_weightRootDone`
     置真再把结果填进 `g_weightRootResolved`（内层调用看到的是"空根"= 老行为）。
   ============================================================================ */
static std::string g_weightRootResolved;
static bool g_weightRootDone = false;

static std::string weightPathBaseName(const std::string &p)
{
    const std::size_t pos = p.find_last_of("/\\");
    return (pos == std::string::npos) ? p : p.substr(pos + 1);
}

/* 这个目录（带尾斜杠）里是否**真有**某个 agent 的权重文件 */
static bool weightDirHasAnyFile(const std::string &dir)
{
    for (int t = 0; t < (int)ChessBoard::AGENT_COUNT; t++) {
        const std::vector<std::string> files =
            ChessBoard::agentWeightFilesOf((ChessBoard::AgentType)t);
        for (std::size_t i = 0; i < files.size(); i++) {
            std::ifstream probe(dir + weightPathBaseName(files[i]), std::ios::binary);
            if (probe.good()) { return true; }
        }
    }
    return false;
}

/* 空串 = 沿用老行为（相对 "weights/"）；否则是带尾斜杠的根目录 */
static const std::string &weightRootResolve()
{
    if (g_weightRootDone) { return g_weightRootResolved; }
    g_weightRootDone = true;
    g_weightRootResolved.clear();
    if (weightDirHasAnyFile("weights/")) { return g_weightRootResolved; }   /* 老行为 */
    const std::string appDir = QCoreApplication::applicationDirPath().toStdString();
    /* ⚠ 候选里用 `..` 拼出来的路径先 cleanPath（否则日志里印的是
       `…/Desktop_…/../../weights/` 这种带 `..` 的形式，看起来像没算对） */
    const std::string kCands[] = {
        QDir(QString::fromStdString(appDir + "/weights")).absolutePath().toStdString() + "/",
        QDir(QString::fromStdString(appDir + "/../../weights")).absolutePath().toStdString() + "/",
        QDir(QString::fromStdString(appDir + "/../../../weights")).absolutePath().toStdString() + "/",
        QDir(QString::fromStdString(appDir + "/../../../chinesechess/weights")).absolutePath().toStdString() + "/",
        QDir(QStringLiteral("chinesechess/weights")).absolutePath().toStdString() + "/"
    };
    for (const std::string &c : kCands) {
        if (weightDirHasAnyFile(c)) {
            g_weightRootResolved = c;
            std::fprintf(stderr,
                         "[weights] 根目录 = %s（cwd 下没有 weights/；2026-12 目录重组后"
                         " weights/ 在 chinesechess/ 下）\n",
                         c.c_str());
            return g_weightRootResolved;
        }
    }
    return g_weightRootResolved;   /* 都没找到 ⇒ 与改动前逐字相同 */
}

std::string ChessBoard::defaultWeightPath(AgentType agentType)
{
    for (const DefaultWeightPathEntry &e : kDefaultWeightPathTable) {
        if (e.type != agentType) { continue; }
        const std::string &root = weightRootResolve();
        if (root.empty()) { return e.value; }                 /* 老行为, 逐字不变 */
        return root + weightPathBaseName(e.value);
    }
    return std::string();   /* 原 default 分支 */
}

bool ChessBoard::hasAgentInstance(AgentType agentType) const
{
    switch (agentType) {
    case AGENT_PG:        return m_sfPG != nullptr;
    /* [2026-11] token-MoE + 贪婪杀敌: 自己的常驻实例 */
    case AGENT_PPOMCTS_TOKMOE_KILL: return m_sfPPOMCTSTokMoeKill != nullptr;
    case AGENT_DQN:       return m_sfDQN != nullptr;
    case AGENT_PPOMCTS:   return m_sfPPOMCTS != nullptr;
    case AGENT_DQNMCTS:   return m_sfDQNMCTS != nullptr;
    case AGENT_EVAB:      return m_sfEVAB != nullptr;
    case AGENT_SACAZ:     return m_sfSACAZ != nullptr;
    case AGENT_SACAZ_MOE: return m_sfSACAZMoe != nullptr;
    case AGENT_SACAZ_MOE_MLP: return m_sfSACAZMoeMlp != nullptr;
    case AGENT_SACAZ_OLD: return m_sfSACAZOld != nullptr;
    case AGENT_SACAZ_OLD_MOE: return m_sfSACAZOldMoe != nullptr;
    case AGENT_DQNAB:  return m_sfDQNAB != nullptr;
    /* DQN+MCTS (MoE+TB 专家): 独立类, 有自己的常驻实例 */
    case AGENT_DQNMCTS_MOE: return m_sfDQNMCTSMOE != nullptr;
    case AGENT_PPOMCTS_MLP: return m_sfPPOMCTSMLP != nullptr;
    /* [2026-10 第三轮] conv 骨干那一支: 自己的常驻实例 (退出保存按这一列决定存不存) */
    case AGENT_PPOMCTS_CONV: return m_sfPPOMCTSConv != nullptr;
    /* [2026-10 第五轮] 新骨干: 自己的常驻实例 */
    case AGENT_PPOMCTS_SEQMLP: return m_sfPPOMCTSSeqMlp != nullptr;
    /* [2026-10 第五轮] token 级 MoE: 自己的常驻实例 */
    case AGENT_PPOMCTS_TOKMOE: return m_sfPPOMCTSTokMoe != nullptr;
    /* [2026-11 O17] 共享 trunk: 自己的常驻实例 */
    case AGENT_PPOMCTS_TOKMOE_SHARED: return m_sfPPOMCTSTokMoeShared != nullptr;
    /* [2026-11] MLP 专家 + 思维链: 自己的常驻实例 */
    case AGENT_PPOMCTS_MLP_COT: return m_sfPPOMCTSMLPCot != nullptr;
    /* [2026-11] MLP 专家 + 贪婪杀敌: 自己的常驻实例 (退出保存按这一列决定存不存) */
    case AGENT_PPOMCTS_MLP_KILL: return m_sfPPOMCTSMLPKill != nullptr;
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 自己的常驻实例 */
    case AGENT_PPOMCTS_SEQPLAIN: return m_sfPPOMCTSSeqPlain != nullptr;
    /* [2026-12] 循环深度: 自己的常驻实例 */
    case AGENT_PPOMCTS_SEQLOOP: return m_sfPPOMCTSSeqLoop != nullptr;
    /* [2026-12-18] MoE conv 专家 + 思维链: 自己的常驻实例 */
    case AGENT_PPOMCTS_CONV_MOE_COT: return m_sfPPOMCTSConvMoeCot != nullptr;
    default:              return false;
    }
}

bool ChessBoard::saveCurrentAgentModel(AgentType agentType, const std::string &filepath)
{
    /*
       保存也可能很慢 (稀疏 MoE 骨干 28.7 M 参数, 权重按文本编码时是几百 MB), 所以
       同样报一次"请稍候"。用 RAII 保证**任何返回路径**都会发 busyFinished ——
       以前手工在每个 return 前收尾的话, 漏一个分支就是"弹窗永远挂着"。
    */
    struct BusyGuard {
        ChessBoard *self;
        explicit BusyGuard(ChessBoard *s, const QString &what) : self(s)
        {
            emit self->busyStarted(QStringLiteral("正在保存"), what);
        }
        ~BusyGuard() { emit self->busyFinished(); }
    } guard(this, QStringLiteral("写出 %1 的权重…")
                       .arg(agentDisplayName(agentType)));

    /*
       ================================================================
        ---- 必须与"决策"和"后台训练"串行 (2026-09, 用户报的崩溃) ----
       ================================================================
       这条路径原来是**裸的**: 它直接从调用方的线程去序列化主 agent 的网络。
       而同时对同一个网络动手的还有两处, 都规规矩矩拿着 `m_agentMutex`:
         * AI / 对弈线程: aiThink* 的 RL 分支 (整段决策都在锁内);
         * 后台训练线程: 每轮开头的 `saveModel(_temp_train*)` 与结尾的
           `loadModel(_temp_train*)` 同步回主 agent。
       于是"对弈结束 → 静默保存权重"正好撞上"后台训练正在把新权重写进同一个网络":
       一个是 `Net::save` 在遍历层、逐个张量编码, 另一个是 `Net::load` 在往那些张量里
       写 —— 数据竞争, 表现就是**保存到一半崩掉** (用户报的就是这个)。
       现在这条路径也进同一把锁: 保存期间决策与训练会等它 (一次 558 MB 权重的写入
       约 9 s, 这在"对局刚结束"的时刻不挡任何人的操作), 但谁都别想同时改那张网。
       调用方 (MainWindow 的保存线程 / shutdownSave) 都不持有这把锁, 所以不会自锁。
    */
    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    /*
       [诊断] 拿到锁 = 从这一刻起到写盘结束, **任何** AI 决策/自检/训练都要排队。
       用户报障"黑方无限等待"如果指向这里, 日志会显示:
           saveCurrentAgentModel: 已拿到 agent 锁, 开始写盘 ...
           saveCurrentAgentModel: 写盘结束 —— waited N ms
       而 AI 那边会显示 "aiThinkRaw: 拿到 env 锁 —— waited M ms", M 就是被挡的时间。
    */
    const double tSave = dbgNowMs();
    dbgLog(QStringLiteral("saveCurrentAgentModel: 已拿到 agent 锁, 开始写盘 (agent=%1)")
               .arg(agentDisplayName(agentType)));
    /* RAII: 无论从哪个分支 return, 都会记下这次"持锁多久" */
    struct SaveTimer {
        double t0;
        const char *who;
        ~SaveTimer()
        {
            dbgWait(QStringLiteral("saveCurrentAgentModel: 写盘结束 (agent=%1)")
                        .arg(QString::fromUtf8(who)), dbgNowMs() - t0);
        }
    } saveTimer{tSave, agentDisplayName(agentType).toUtf8().constData()};

    /*
       ---- 类型分派走 saveWeightsOf (P0-b 收尾: 与"冻结快照的取数/审计"共用一份) ----
       原来这里是一个 11 分支的 switch, 而"把指定实例的权重写出去"这件事现在有**三个**
       调用方 (本函数 / 冻结快照 / 逐字节审计) —— 三份 switch 意味着"以后加一个 agent
       类型"时漏掉一处就是静默失效 (保存说成功、文件却没写)。所以口径统一到
       saveWeightsOf: 它只认"实例 + 类型 + 路径", 不关心实例是不是常驻的那一个。
       注意 filepath 的语义**仍按类型** (单文件 / 前缀), 这一点由各 agent 的 save* 决定,
       与 defaultWeightPath 的约定一致。
    */
    return saveWeightsOf(agentInstance(agentType), agentType, filepath);
}

/*
 * loadAgentModel - 把权重装进常驻实例 (saveCurrentAgentModel 的反向操作)
 *
 * 用途见 chessboard.h 的说明: "评估对局"要求两次实验之间能还原到同一个出发点,
 * 因为 matchAgents 会让常驻 agent 就地更新。
 *
 * 三条约定, 每条都是为了不留下静默失效:
 *   1. **实例不存在就先建**: 用与 aiThinkRaw / aiThinkForAgentRaw 的分支**逐字相同**的
 *      构造参数。写错一个参数 (骨干/宽度) 不会报错, 而是让 load 因结构指纹失败 ——
 *      那时本函数返回 false, 调用方必须当失败处理 (绝不"当作成功继续跑")。
 *   2. **纯搜索 agent 返回 false**: AB 各档 / MCTS 没有权重可装。用 abDepthOf() 判,
 *      这样以后再加 AB 档位也不会漏 (与 backgroundTrainLoop 同一判据)。
 *   3. 与"决策/训练/保存"共用 `m_agentMutex`: loadModel 会往网络里写整份权重,
 *      与搜索/保存抢同一批张量就会崩 (2026-09 用户报的那个崩溃, 见 saveCurrentAgentModel)。
 */
bool ChessBoard::loadAgentModel(AgentType agentType, const std::string &filepath)
{
    if (abDepthOf(agentType) > 0 || agentType == AGENT_MCTS) {
        return false;      /* 纯搜索 agent: 没有参数可载 */
    }
    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    switch (agentType) {
    case AGENT_PG: {
        if (m_sfPG == nullptr) { m_sfPG = new PGEagent(env, 64, 0.9f, 0.01f, 1.0f);
            applyPgTruncationReward(*m_sfPG); }
        return m_sfPG->loadPolicy(filepath);
    }
    case AGENT_DQN: {
        if (m_sfDQN == nullptr) { m_sfDQN = new DQNAgent(env, 64, 0.99f, 0.001f, 1.0f); }
        return m_sfDQN->loadModel(filepath);
    }
    case AGENT_PPOMCTS: {
        if (m_sfPPOMCTS == nullptr) {
            m_sfPPOMCTS = makePpomctsAgent(env);   /* 骨干 + 位置编码一处给全, 见 makePpomctsAgent */
            applyPpoBalance(*m_sfPPOMCTS);
        }
        return m_sfPPOMCTS->loadModel(filepath);
    }
    case AGENT_PPOMCTS_MLP: {
        /* 构造参数必须与 aiThinkRaw 那一支逐字一致 (含骨干), 否则结构指纹对不上 */
        if (m_sfPPOMCTSMLP == nullptr) {
            m_sfPPOMCTSMLP = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
            applyPpoBalance(*m_sfPPOMCTSMLP);
        }
        return m_sfPPOMCTSMLP->loadModel(filepath);
    }
    case AGENT_PPOMCTS_MLP_COT: {
        /* [2026-11] 与 mlp 那一支同一个类/同一个骨干, 差别只有默认开着的思维链档位 ——
           所以这一支的构造也必须走 makePpomctsMlpCotAgent (手抄参数会少掉档位, 而档位
           不进权重文件 ⇒ 载入照样成功, 只是实例少了那一节能力) */
        if (m_sfPPOMCTSMLPCot == nullptr) {
            m_sfPPOMCTSMLPCot = makePpomctsMlpCotAgent(env);
            applyPpoBalance(*m_sfPPOMCTSMLPCot);
        }
        return m_sfPPOMCTSMLPCot->loadModel(filepath);
    }
    case AGENT_PPOMCTS_MLP_KILL: {
        /* [2026-11] 与 mlp 那一支同一个类/同一个骨干, 差别只有奖励口径 —— 所以这一支的
           构造也必须走 makePpomctsMlpKillAgent (手抄参数会少掉贪婪口径, 而奖励不进权重
           文件 ⇒ 载入照样成功, 只是实例还在用老口径) */
        if (m_sfPPOMCTSMLPKill == nullptr) {
            m_sfPPOMCTSMLPKill = makePpomctsMlpKillAgent(env);
            applyPpoBalance(*m_sfPPOMCTSMLPKill);
        }
        return m_sfPPOMCTSMLPKill->loadModel(filepath);
    }
    case AGENT_PPOMCTS_TOKMOE_KILL: {
        /* [2026-11] 构造必须走 makePpomctsTokMoeKillAgent (奖励不进权重文件 ⇒ 手抄参数
           载入照样成功, 只是实例还在用老口径)。 */
        if (m_sfPPOMCTSTokMoeKill == nullptr) {
            m_sfPPOMCTSTokMoeKill = makePpomctsTokMoeKillAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoeKill);
        }
        return m_sfPPOMCTSTokMoeKill->loadModel(filepath);
    }
    case AGENT_PPOMCTS_CONV: {
        /* 同上: 参数 (含通道数 = PPO_CONV_CHANNELS) 只有 makePpomctsConvAgent 一处 */
        if (m_sfPPOMCTSConv == nullptr) {
            m_sfPPOMCTSConv = makePpomctsConvAgent(env);
            applyPpoBalance(*m_sfPPOMCTSConv);
        }
        return m_sfPPOMCTSConv->loadModel(filepath);
    }
    case AGENT_PPOMCTS_SEQMLP: {
        /* 新骨干: 参数 (含 2d 位置编码) 只有 makePpomctsSeqMlpAgent 一处 */
        if (m_sfPPOMCTSSeqMlp == nullptr) {
            m_sfPPOMCTSSeqMlp = makePpomctsSeqMlpAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqMlp);
        }
        return m_sfPPOMCTSSeqMlp->loadModel(filepath);
    }
    case AGENT_PPOMCTS_TOKMOE: {
        /* [2026-10 第五轮] token 级 MoE: 参数 (含 E/K/2d 位置编码) 只有 makePpomctsTokMoeAgent 一处 */
        if (m_sfPPOMCTSTokMoe == nullptr) {
            m_sfPPOMCTSTokMoe = makePpomctsTokMoeAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoe);
        }
        return m_sfPPOMCTSTokMoe->loadModel(filepath);
    }
    case AGENT_PPOMCTS_SEQPLAIN: {
        /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 参数 (含 2d 位置编码) 只有
           makePpomctsSeqPlainAgent 一处给全 */
        if (m_sfPPOMCTSSeqPlain == nullptr) {
            m_sfPPOMCTSSeqPlain = makePpomctsSeqPlainAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqPlain);
        }
        return m_sfPPOMCTSSeqPlain->loadModel(filepath);
    }
    case AGENT_PPOMCTS_SEQLOOP: {
        /* [2026-12] 循环深度: 参数 (含 loopK=2 + 2d 编码) 只有 makePpomctsSeqLoopAgent 一处给全 */
        if (m_sfPPOMCTSSeqLoop == nullptr) {
            m_sfPPOMCTSSeqLoop = makePpomctsSeqLoopAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqLoop);
        }
        return m_sfPPOMCTSSeqLoop->loadModel(filepath);
    }
    case AGENT_PPOMCTS_CONV_MOE_COT: {
        /* [2026-12-18] MoE conv 专家 + 思维链: 参数 (ConvExperts + 实测档思维链) 只有
           makePpomctsConvMoeCotAgent 一处给全 */
        if (m_sfPPOMCTSConvMoeCot == nullptr) {
            m_sfPPOMCTSConvMoeCot = makePpomctsConvMoeCotAgent(env);
            applyPpoBalance(*m_sfPPOMCTSConvMoeCot);
        }
        return m_sfPPOMCTSConvMoeCot->loadModel(filepath);
    }
    case AGENT_PPOMCTS_TOKMOE_SHARED: {
        /* [2026-11 O17] 共享 trunk: 参数 (含 E/K + 2d 编码 + 档位 + 融合开关) 只有
           makePpomctsTokMoeSharedAgent 一处给全 */
        if (m_sfPPOMCTSTokMoeShared == nullptr) {
            m_sfPPOMCTSTokMoeShared = makePpomctsTokMoeSharedAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoeShared);
        }
        return m_sfPPOMCTSTokMoeShared->loadModel(filepath);
    }
    case AGENT_DQNMCTS: {
        if (m_sfDQNMCTS == nullptr) {
            m_sfDQNMCTS = new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
        }
        return m_sfDQNMCTS->loadModel(filepath);
    }
    case AGENT_EVAB: {
        if (m_sfEVAB == nullptr) {
            m_sfEVAB = new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
        }
        return m_sfEVAB->loadModel(filepath);
    }
    case AGENT_SACAZ: {
        if (m_sfSACAZ == nullptr) {
            m_sfSACAZ = new SACAZAgent(env, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
        }
        /* filepath 是前缀 -> _actor / _q1 / _q2 */
        return m_sfSACAZ->loadModel(filepath);
    }
    case AGENT_SACAZ_MOE: {
        if (m_sfSACAZMoe == nullptr) {
            m_sfSACAZMoe = createSACAZMoETbAgent(env, false, m_dynamicReward);
        }
        return m_sfSACAZMoe->loadModel(filepath);
    }
    /* [2026-09 独立类] MoE+MLP 那一支: 自己的实例 + 自己的 loadModel (shared 口径 4 个文件) */
    case AGENT_SACAZ_MOE_MLP: {
        if (m_sfSACAZMoeMlp == nullptr) {
            m_sfSACAZMoeMlp = createSACAZMoEMlpAgent(env, false, m_dynamicReward);
        }
        return m_sfSACAZMoeMlp->loadModel(filepath);
    }
    case AGENT_SACAZ_OLD: {
        /* 必须走 createSACAZLegacyAgent: 手写 new SACAZAgent 会静默退回当前口径 */
        if (m_sfSACAZOld == nullptr) {
            m_sfSACAZOld = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD);
        }
        return m_sfSACAZOld->loadModel(filepath);
    }
    case AGENT_SACAZ_OLD_MOE: {
        if (m_sfSACAZOldMoe == nullptr) {
            m_sfSACAZOldMoe = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD_MOE);
        }
        return m_sfSACAZOldMoe->loadModel(filepath);
    }
    case AGENT_DQNAB: {
        if (m_sfDQNAB == nullptr) {
            m_sfDQNAB = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                       DQNABAgent::Backbone::SparseMoeTb);
            m_sfDQNAB->nodeBudget = DQNAB_NODES;
        }
        return m_sfDQNAB->loadModel(filepath);
    }
    case AGENT_DQNMCTS_MOE: {
        /*
           [2026-09 dev-dqnmcts-moetb] 独立类 DQNMCTSMOETbAgent。
           构造参数与 aiThinkRaw / decideOnEnvRawLocked / makeAgentInstance / 后台训练
           那几处**逐字一致** (见本函数头注释), 预算也一起定下来 (selectMove 传 0 时用成员值)。
        */
        if (m_sfDQNMCTSMOE == nullptr) {
            m_sfDQNMCTSMOE = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                                                   1.0f, 1.5f);
            m_sfDQNMCTSMOE->simulations = DQNMCTS_MOE_SIMS;
        }
        /* filepath 是前缀 -> _trunk / _q */
        return m_sfDQNMCTSMOE->loadModel(filepath);
    }
    default:
        return false;
    }
}

