/*
 * chessboard_agentmeta.cpp —— **agent 的元数据与查询** (2026-11 结构优化 · 阶段 1)
 *
 * 从 `chessboard.cpp` 搬出来的两块:
 *   · 三个**自由函数** (agentDisplayName / agentCanExplore / agentHasLearningRewardTable):
 *     它们原来住在那份单文件的匿名 namespace 里。搬成独立 TU 后必须是**外部链接**
 *     (否则别的 TU 看不到), 所以这里的定义前面没有 `static`、也没有匿名 namespace ——
 *     声明在 chessboard_internal.hpp。
 *   · 15 个 `ChessBoard::` 成员查询 (matchModeName ... resetAgentNonParamState):
 *     纯查表/纯字符串, 没有副作用, 是本次拆分里最安全的一块。
 *
 * 本 TU **不**负责: 建 agent (agentfactory, 待搬) / 建实例与存取权重 (agentinstance, 待搬) /
 *                  决策链与训练 (仍在 chessboard.cpp)。
 * 依赖:        chessboard.h + chessboard_internal.hpp
 *
 * ⚠ `agentDisplayName` 是**单一来源**: 对弈日志 / 奖励曲线 / 比分表 / 自检面板全靠它出名字,
 *   所以改动它等于改动所有读数里的名字 (本文件在 AB 三档上踩过"两个参赛方同名"的坑)。
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include <QDebug>
#include <QStringList>


/* ============================================================================
 *  一、三个自由函数 (原在 chessboard.cpp 的匿名 namespace 里; 现在外部链接)
 * ============================================================================ */




/*
 * [2026-12-25 用户口径] **模型名统一成"组件清单"格式**：
 *     `ppo + mcts + alphazero + moe + mlp`（小写 token，` + ` 连接，有哪个组件写哪个）
 * 用户原话: "重新命名下拉框的模型名，按照类似 ppo + mcts + alphazero + moe + mlp 格式命名"。
 *
 * 三条目的 (不只是好看):
 *   1. **一眼看出这支 agent 由哪几块组成** —— 之前是中文括号注释 ("(seq提特征+摘要适配+MLP专家)"
 *      这种), 既长又难比; 现在两个名字一比就知道差在哪一块;
 *   2. **名字里不再写"监督蒸馏"/"真PPO"**: 训练口径从 2026-12-25 起由界面的**行为克隆开关**
 *      决定 (BC 开 ⇒ SFT / 关 ⇒ RL, 见 opt_ledger_2026_12.md §10), 不再由 agent 类型决定
 *      ⇒ 把训练口径写进名字会**说谎**;
 *   3. 读数里的名字 (对弈日志 / 奖励曲线 / 比分表 / 自检面板 / BC 老师下拉框) 与界面的
 *      **下拉框标签逐字相同** (下拉框那条在 mainwindow.cpp 的 kAgents[]),
 *      于是"下拉框选的是 A、报告里写的是 B"这类对不上不再可能。
 *
 * token 含义 (只在真有的地方写):
 *   ppo / dqn / sac / evab      —— 算法族
 *   mcts / alpha-beta           —— 搜索
 *   alphazero                   —— AlphaZero 式 (PUCT + 访问分布当策略目标)
 *   maxent                      —— SAC 的最大熵
 *   moe                         —— 稀疏专家混合 (棋盘级路由)
 *   tokmoe                      —— token 级路由
 *   seq / convres / tb / mlp    —— 骨干/专家类型 (序列 Transformer / 卷积残差 / TransformerBlock / MLP)
 *   plain / loop / shared       —— seq 主干的变体 (无路由 / 循环深度 / 共享 trunk)
 *   cot / kill                  —— 思维链档位 / 贪婪杀敌奖励口径
 *   depth N / C=N / 800sims     —— 纯搜索那几档的超参
 */
QString agentDisplayName(ChessBoard::AgentType type)
{
    switch (type) {
    case ChessBoard::AGENT_ALPHABETA:
        return QStringLiteral("alpha-beta + depth %1").arg(ChessBoard::abDepthOf(type));
    /*
       Alpha-Beta 的三档弱等级: 名字里**必须**带上深度 —— 对弈日志/奖励曲线/比分表上
       只用 "alpha-beta" 的话, 四档同名, 读数就没法读了。
       深度值来自 abDepthOf() (单一来源), 不在这里手抄数字。
    */
    case ChessBoard::AGENT_AB_L1:
        return QStringLiteral("alpha-beta + depth %1").arg(ChessBoard::abDepthOf(type));
    case ChessBoard::AGENT_AB_L2:
        return QStringLiteral("alpha-beta + depth %1").arg(ChessBoard::abDepthOf(type));
    case ChessBoard::AGENT_AB_L3:
        return QStringLiteral("alpha-beta + depth %1").arg(ChessBoard::abDepthOf(type));
    case ChessBoard::AGENT_MCTS:      return QStringLiteral("mcts + 800sims");
    case ChessBoard::AGENT_PG:        return QStringLiteral("policy-gradient + reinforce");
    case ChessBoard::AGENT_DQN:       return QStringLiteral("dqn");
    /*
       AGENT_PPOMCTS 的骨干是 `PPOMCTS_BACKBONE = SeqExperts`(序列 Transformer 专家, 棋盘级
       top-k 路由) ⇒ `moe + seq`。它**不是** tb 那一支 (tb 只是枚举里顺序靠前的旧默认),
       名字必须按实际骨干写。
    */
    case ChessBoard::AGENT_PPOMCTS:   return QStringLiteral("ppo + mcts + alphazero + moe + seq");
    case ChessBoard::AGENT_DQNMCTS:   return QStringLiteral("dqn + mcts + alphazero");
    case ChessBoard::AGENT_EVAB:      return QStringLiteral("evab + alpha-beta");
    case ChessBoard::AGENT_SACAZ:     return QStringLiteral("sac + mcts + alphazero + maxent");
    /*
       SAC+AZ-MoE 的专家骨干按宏分叉 (界面构建是 seq; 老构建是 tb) —— 与下拉框
       (mainwindow.cpp kAgents[]) 的宏分叉**同一套**, 两种构建下都不许说谎。
    */
#if defined(SACAZ_MOE_EXPERT_SEQ) && SACAZ_MOE_EXPERT_SEQ
    case ChessBoard::AGENT_SACAZ_MOE:
        return QStringLiteral("sac + mcts + alphazero + maxent + moe + seq");
#else
    case ChessBoard::AGENT_SACAZ_MOE:
        return QStringLiteral("sac + mcts + alphazero + maxent + moe + tb");
#endif
    /* [2026-09 独立类] 稀疏 MoE + **MLP 专家**那一支 (SACAZMoEMlpAgent) */
    case ChessBoard::AGENT_SACAZ_MOE_MLP:
        return QStringLiteral("sac + mcts + alphazero + maxent + moe + mlp");
    /* 59e5233 行为还原版 (独立类 SACAZLegacyAgent): MLP 骨干 / 稀疏 MoE+TB 专家骨干 */
    case ChessBoard::AGENT_SACAZ_OLD: return QStringLiteral("sac + mcts + alphazero + legacy");
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
        return QStringLiteral("sac + mcts + alphazero + legacy + moe");
    case ChessBoard::AGENT_DQNAB:  return QStringLiteral("dqn + alpha-beta");
    /*
       [2026-09 dev-dqnmcts-moetb] DQN+MCTS 的**MoE 专家骨干**那一支 (独立类
       DQNMCTSMOETbAgent)。名字里必须带上骨干口径 —— 与 AGENT_DQNMCTS 在同一个
       下拉框里, 两者在日志/奖励曲线/比分表上不能同名 (同名 = 读数没法归因)。
       [2026-10-15] 专家按用户口径换成序列 Transformer ⇒ 名字跟着宏走: 界面构建
       带 `-DDQNMCTS_MOE_EXPERT_SEQ=1` 时这一支是 seq (表示也换成 19×90),
       不带宏的构建 (test/bench) 仍是 TB —— 两种构建下这里都不许说谎。
    */
#if defined(DQNMCTS_MOE_EXPERT_SEQ) && DQNMCTS_MOE_EXPERT_SEQ
    case ChessBoard::AGENT_DQNMCTS_MOE: return QStringLiteral("dqn + mcts + alphazero + moe + seq");
#else
    case ChessBoard::AGENT_DQNMCTS_MOE: return QStringLiteral("dqn + mcts + alphazero + moe + tb");
#endif
    case ChessBoard::AGENT_PPOMCTS_MLP: return QStringLiteral("ppo + mcts + alphazero + moe + mlp");
    /*
       [2026-10 第三轮] 监督蒸馏+MCTS 的 conv2d+ResNet 专家骨干那一支。名字里必须带上骨干口径
       —— 三支 PPO 在同一个下拉框里, 日志/奖励曲线/比分表上不能同名 (同名 = 读数没法归因)。
    */
    case ChessBoard::AGENT_PPOMCTS_CONV: return QStringLiteral("ppo + mcts + alphazero + convres");
    /*
       [2026-10 第四轮] **混合对手池** (它不是一支网): 这一方每一局抽一个真 agent
       (MCTS 50% + AB-L1..L4 各 12.5%) 来下这一局。名字里写清它是池子, 否则
       比分表上会让人以为存在第五支 PPO。
    */
    case ChessBoard::AGENT_MIXED_POOL: return QStringLiteral("mixed-pool + mcts + ab1-4");
    /*
       [2026-10 第五轮] 新 agent: 序列Transformer提特征 + 全局摘要适配 -> 稀疏MoE(MLP专家)。
       名字必须写全"seq提特征 + 摘要适配 + MLP 专家"三段 —— 下拉框/日志/比分表上
       另外两支 PPO 已经分别叫 seq / MLP, 少了任何一段都会归因错。
    */
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
        return QStringLiteral("ppo + mcts + alphazero + seq + moe + mlp");
    /*
       [2026-10 第五轮] token 级 MoE 那一支。名字里必须写明"token级MoE" ——
       它与上面那支的差别正是路由粒度, 两者若同名就没法在比分表上归因。
    */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
        return QStringLiteral("ppo + mcts + alphazero + seq + tokmoe");
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂 (单 trunk + 共享 FFN)。
       名字里必须写明"无路由" —— 它与 seq / seqmlp / tok-moe 三支共用同一份 seq trunk,
       比分表上若同名就完全没法归因。
    */
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
        return QStringLiteral("ppo + mcts + alphazero + seq + plain");
    /*
       [2026-12] 循环深度 (seq-loop): 名字必须写明"循环深度" —— 它与 seq / seqplain
       共用同一份 seq token 化, 差别是**每个块应用 loopK 次** (权重共享); 比分表上若同名
       就完全没法归因 (这一支存在的意义正是那个对照)。
    */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
        return QStringLiteral("ppo + mcts + alphazero + seq + loop");
    /*
       [2026-12-18] **MoE + ConvResNet + 思维链**。名字必须同时写"MoE卷积残差"与"思维链":
       它与 `AGENT_PPOMCTS_CONV`(无 MoE 的深卷积残差, 无档位) 是**同一族的两格**,
       比分表上若同名就完全没法归因。
    */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
        return QStringLiteral("ppo + mcts + alphazero + moe + convres + cot");
    /*
       [2026-11 O17] actor/critic **共享 trunk** 的 token-MoE (新类 SharedTrunkNet)。
       名字里必须写"共享trunk" —— 它与 "seq+token级MoE" 是**同一个骨干只换头怎么接**,
       两者若同名, 比分表上就完全没法归因 (这也正是它存在的意义)。
    */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
        return QStringLiteral("ppo + mcts + alphazero + seq + tokmoe + shared");
    /*
       [2026-11] 第十支: 骨干与 "监督蒸馏+MCTS (稀疏MoE+MLP专家)" **完全相同**,
       差别只有"默认开着第一档思维链"。名字里必须写明"思维链" —— 两支若同名,
       比分表上就完全没法归因 (这一支存在的意义正是那个对照)。
    */
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
        return QStringLiteral("ppo + mcts + alphazero + moe + mlp + cot");
    /*
       [2026-11] 第十一支: 骨干与 "监督蒸馏+MCTS (稀疏MoE+MLP专家)" **完全相同**, 差别只有
       奖励口径 (贪婪杀敌: 材质 x0.2 + 每子 +0.03 / 终局 x0.15 / 纯材质势能)。
       名字里必须写明"贪婪杀敌" —— 三支 MLP 骨干若同名, 比分表上完全没法归因
       (这一支存在的意义正是那个对照)。
    */
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
        return QStringLiteral("ppo + mcts + alphazero + moe + mlp + kill");
    /*
       [2026-11] 第十二支: 基座是 token-MoE (序列 Transformer + 每格路由), 奖励换成同一套
       稠密口径 (注册表 kDenseRewardRegs 里的一条)。名字必须写明"token级MoE+贪婪杀敌"
       —— 与基座 "seq+token级MoE" 若同名, 比分表上完全没法归因。
    */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
        return QStringLiteral("ppo + mcts + alphazero + seq + tokmoe + kill");
    }
    return QStringLiteral("agent");
}

/* 哪些 agent 真的实现了 exploreAndTrain (决定状态条显示"① 探索"还是"① 搜索")
   [2026-11 修遗留] 原来在 chessboard_internal.hpp 里声明成外部链接, 但其实**只有本 TU
   用** (唯一的调用方是下面的 agentCanExploreOf) ⇒ 按那个头的纪律 #1 收回成 TU 内部符号,
   头里的声明一并删掉。以后若真需要跨 TU 用, 加声明时请同时在那个头的归属表里登一行。 */
static bool agentCanExplore(ChessBoard::AgentType type)
{
    switch (type) {
    case ChessBoard::AGENT_PG:
    case ChessBoard::AGENT_DQN:
    case ChessBoard::AGENT_PPOMCTS:
    case ChessBoard::AGENT_DQNMCTS:
    case ChessBoard::AGENT_EVAB:
    case ChessBoard::AGENT_SACAZ:
    case ChessBoard::AGENT_SACAZ_MOE:
    case ChessBoard::AGENT_SACAZ_MOE_MLP:
    case ChessBoard::AGENT_SACAZ_OLD:
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
    case ChessBoard::AGENT_DQNAB:
    /* 本类实现了 exploreAndTrain (AgentBase 口径), 所以状态条上是"① 探索" */
    case ChessBoard::AGENT_DQNMCTS_MOE:
    case ChessBoard::AGENT_PPOMCTS_MLP:
    /* conv 骨干那一支同样实现了 exploreAndTrain (同一个类), 所以状态条上是"① 探索" */
    case ChessBoard::AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 新骨干 (seq 提特征 + 摘要适配 + MLP 专家): 同一个类 */
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE 那一支: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-11 O17] 共享 trunk 那一支: 同一个类 (PPOMCTSAgent), 同样实现了 exploreAndTrain */
    /* [2026-11] MLP 专家 + 第一档思维链: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-11] MLP 专家 + 贪婪杀敌奖励: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
    /* [2026-12] 循环深度 (seq-loop): 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 同样实现了 exploreAndTrain */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
        return true;
    default:
        return false;
    }
}

/*
 * [④] 哪些 agent 有"学习口径"的奖励 (即时奖励有它自己的量纲: 材质 x0.1 + 每步代价)。
 *
 * 为什么这里要有一张**静态表** (而不是只问对象): 界面在**开局前**就要把口径标签写在
 * 曲线名上, 那时对象可能还没建 (它们是每手决策时按需 new 出来的)。运行期取数时仍然
 * 以对象自己的 `hasLearningReward()` 为准 (见 learningStepRewardOrNaN) —— 两者必须
 * 一致, test_match [2.19] 拿真实对象对过表。
 *
 * EVAB 故意不在表里: 它的"探索"产物是蒸馏给评估网络的 (没有 computeReward),
 * 环境奖励对它就是引擎那本账。
 */
bool agentHasLearningRewardTable(ChessBoard::AgentType type)
{
    switch (type) {
    case ChessBoard::AGENT_PG:
    case ChessBoard::AGENT_DQN:
    case ChessBoard::AGENT_PPOMCTS:
    case ChessBoard::AGENT_PPOMCTS_MLP:
    /* conv 骨干那一支的奖励口径与另外两支 PPO 逐字相同 (同一个类) */
    case ChessBoard::AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 同一个类的第四个骨干: 奖励口径与另外三支 PPO 逐字相同 */
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE: 同一个类, 奖励口径逐字相同 */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类, 奖励口径逐字相同 */
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-11 O17] 共享 trunk: 同一个类, 奖励口径逐字相同 */
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类, 同样有"学习口径" */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
    /* [2026-11] MLP 专家 + 思维链: 同一个类, 奖励口径逐字相同 */
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
    /*
       [2026-11] MLP 专家 + 贪婪杀敌: **同样有**"学习口径"(否则奖励曲线会退回引擎口径,
       把 ±35 量级的引擎账画在 ±1 量级的曲线上), 只是**系数不同** —— 标签由
       `agentRewardCaliperLabel` 显式写成"贪婪口径", 两张曲线因此不会被误比大小。
    */
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
    /* [2026-12] 循环深度 (seq-loop): 同一个类, 奖励口径逐字相同 */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 奖励口径逐字相同 (档位不改奖励) */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
    case ChessBoard::AGENT_DQNMCTS:
    case ChessBoard::AGENT_SACAZ:
    case ChessBoard::AGENT_SACAZ_MOE:
    case ChessBoard::AGENT_SACAZ_MOE_MLP:
    case ChessBoard::AGENT_SACAZ_OLD:
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
    case ChessBoard::AGENT_DQNAB:
    /* DQN+MCTS (MoE+TB 专家) 有 computeReward 口径 (走子方视角的材质 + 每步代价) */
    case ChessBoard::AGENT_DQNMCTS_MOE:
        return true;
    default:   /* AGENT_ALPHABETA / AGENT_MCTS / AGENT_EVAB */
        return false;
    }
}

/* ================================================================
 *  [诊断] 卡顿定位日志 (2026-09, 用户报障 "人机对弈黑方赢了之后卡住")
 * ================================================================
 *
 * 为什么要有它: "黑方赢了之后再次开局, 黑方进入无限等待" 这类现象在**代码上看不出来**
 * —— 它有可能是 (a) 等某把锁, (b) 状态机停在某个 case, (c) 搜索真的在跑但极慢。
 * 三者在界面上完全一样 (都是"没反应")。所以这里在关键路径上打**带线程号与耗时**的日志,
 * 一眼就能区分:
 *     [dbg] ... (tid=12345)  -> 谁在执行
 *     [dbg] ... waited 8200 ms -> 它等了多久
 *
 * 判读方法 (用户报障的现场):
 *   * 如果最后一行是 "aiThink: 等 m_agentMutex ..." 且 waited 很大
 *       -> 有人长时间持有该锁 (最可能是**保存权重**, 见 saveCurrentAgentModel)。
 *   * 如果最后一行是 "process: state=..." 而之后再没有 "aiThink" 行
 *       -> 状态机没把 AI 唤醒 (重置/终局路径漏了唤醒)。
 *   * 如果 "aiThink: 开始" 与 "aiThink: 结束" 之间只差正常耗时
 *       -> AI 其实在跑, 是**搜索太慢** (例如随机初始化权重 + 大模拟次数)。
 *
 * 用环境变量 CHESS_DEBUG_LOCKS=1 打开。**默认关闭**: 这些行在落子/决策路径上, 常态
 * 跑不该为它们付出格式化字符串 + 写 stderr 的代价 (排查卡死时再打开, 见上表的判读方法)。
 * (原来的注释写的是"默认打开", 与 `dbgEnabled()` 的实际取值不一致 —— 以代码为准。)
 */

/* ============================================================================
 *  二、15 个元数据查询 (ChessBoard 成员)
 * ============================================================================ */

QString ChessBoard::matchModeName(MatchMode m)
{
    switch (m) {
    case MATCH_TRAIN:    return QStringLiteral("训练对局 (双方各自学习)");
    case MATCH_EVAL:     return QStringLiteral("评估对局 (冻结 B 方, 只让 A 方学)");
    case MATCH_NO_LEARN: return QStringLiteral("只对弈不学习 (纯对照, 两条学习路径都关)");
    }
    return QStringLiteral("未知模式");
}

bool ChessBoard::matchLearnsSomething() const
{
    return m_matchMode.load() != MATCH_NO_LEARN;
}

/*
 * ---- 学习闸门 (唯一判据) ----
 *
 * 语义表 (role x mode):
 *
 *      role             TRAIN   EVAL    NO_LEARN
 *      SIDE_LEARNER      学      学       不学
 *      SIDE_FROZEN       学     不学      不学
 *      SIDE_PURE_SEARCH  不学    不学      不学      (没有可训练参数, 与模式无关)
 *
 * 对弈: 每一手由 playMatchGame 按"红方是否 A 方"填 role (A=LEARNER, B=FROZEN)。
 * 人机: AI 固定执黑 ⇒ role 固定 = SIDE_FROZEN (见 process())。所以"评估对局/只对弈"
 *       对人机**同样生效**, 一个控件一种语义 (这是 P0-b 补掉的那个洞)。
 */
bool ChessBoard::updateEnabledForSide(SideRole role) const
{
    if (role == SIDE_PURE_SEARCH) {
        return false;      /* 纯搜索 agent 本来就不学 —— 与模式无关 */
    }
    switch (m_matchMode.load()) {
    case MATCH_TRAIN:    return true;                                   /* 双方各自学 */
    case MATCH_EVAL:     return role == SIDE_LEARNER;                   /* 只让学习者学 */
    case MATCH_NO_LEARN: return false;                                  /* 都不学 */
    }
    return true;
}

bool ChessBoard::searchLearningEnabled() const
{
    /*
       两条学习路径必须同进同退: 口径就是 updateEnabledForSide 那一个函数。
       [P1] 另加一条:**正在问对手一手**时一律不许学 —— SAC+AZ 的 selectMove 里带着
       learnFromSearch 那条更新路径, 而"问对手"就是走一次 selectMove。不拦住的话,
       学习方的探索会让**对手**每被问到一次就更新一次 (评估模式下 B 方当场就不是冻结的了,
       而且这条更新发生在谁都看不见的地方)。
    */
    if (m_opponentQueryDepth > 0) {
        m_opponentQueryLearnBlocked.fetch_add(1);
        return false;
    }
    return updateEnabledForSide(m_sideRole);
}

bool ChessBoard::perMoveLearningEnabled() const
{
    if (m_sideRole == SIDE_PURE_SEARCH) {
        return false;
    }
    return updateEnabledForSide(m_sideRole);
}

/*
 * 决策收尾的两个模板都定义在头文件里 (reportLearnedLoss 也在那里) —— 它们必须看到
 * agent 的具体类型才能取 getLearnSteps()/learnFromSearch, 而 AgentBase 上没有这些接口。
 * 这里只保留**非模板**的判据实现 (matchModeName / updateEnabledForSide / ...),
 * 它们是模式语义的唯一来源。
 */

/*
 * reportLearnedLossOf - "决策里学了一次"的**口径唯一实现** (头文件里那个模板转到这里)。
 *
 * 只有 learnSteps **前进**了才上报: 一次决策可能有两次更新 (rollout + 搜索样本),
 * 无条件上报会让损失曲线一步出现两个点, 把"每手一个点"的口径弄乱。
 *
 * [2026-09] 参数是 `AgentBase *` + 两个进度数 (不是 `SACAZAgent *`): 还原版
 * SACAZLegacyAgent 与 SACAZAgent 是**两个没有继承关系的类**, 只有 AgentBase 这一层
 * 是公共的 —— 而"是否上报"的口径本来就只依赖 learnSteps 有没有前进, 与是哪一支无关
 * (还原版没有"从搜索学一次"这条路径, 所以它永远走到不前进那一支, 这里不需要特判)。
 */
void ChessBoard::reportLearnedLossOf(AgentBase *agent, int learnSteps, int learnStepsBefore)
{
    if (agent == nullptr || learnSteps <= learnStepsBefore) {
        return;      /* 这一步没发生更新 (例如 learnFromSearch 关着, 或池子还不够一个批) */
    }
    const float loss = agent->getLastTrainLoss();
    if (std::isfinite(loss)) {
        emit trainLossSample((double)loss, QString::fromStdString(agent->getName()),
                             m_trainSampleNo.fetch_add(1) + 1);
    }
}

/* ================================================================
 *  ---- ④ 奖励曲线的"学习口径" (2026-09, 见 aiagent.h 的说明) ----
 * ================================================================ */

bool ChessBoard::agentHasLearningReward(AgentType type)
{
    return agentHasLearningRewardTable(type);
}

QString ChessBoard::agentRewardCaliperLabel(AgentType type)
{
    if (!agentHasLearningRewardTable(type)) {
        return QStringLiteral("引擎口径(材质x1+终局±1)");
    }
    /*
       [2026-11] **贪婪杀敌那一支的口径与其他 PPO 支不同** (材质 x0.2 + 每子 +0.03,
       终局 x0.15, 势能 α=2), 所以标签必须跟着说清楚 —— 否则同一张图上"材质x0.1"与
       实际的 0.2 差 2 倍、α 又差 2 倍, 两条曲线会被直接比大小。这与文件头 §1.1 记的
       那个坑是同一类。
    */
    if (greedyKillProfileAppliesTo(type)) {
        bool on = false;
        float mc = 0.0f, cb = 0.0f, ts = 1.0f, pw = 1.0f, sa = 1.0f;
        greedyKillValuesOf(type, &on, &mc, &cb, &ts, &pw, &sa);
        if (on) {
            return QStringLiteral("学习口径·贪婪杀敌(材质x%1+每子+%2+终局x%3+α%4)")
                .arg((double)mc, 0, 'g', 3)
                .arg((double)cb, 0, 'g', 3)
                .arg((double)ts, 0, 'g', 3)
                .arg((double)sa, 0, 'g', 3);
        }
        /* 口径开关关掉 ⇒ 这一支此刻跑的就是 mlp 的老奖励, 标签也必须这么说 */
        return QStringLiteral("学习口径(材质x0.1+每步代价+终局±1) [贪婪口径已关]");
    }
    return QStringLiteral("学习口径(材质x0.1+每步代价+终局±1)");
}

/*
 * abDepthOf - "这个 agent 类型用多深的 Alpha-Beta" (单一来源)
 *
 * 返回 0 = **不是 Alpha-Beta**, 调用方不该拿它去构造 ABAgent。判 0 而不是判
 * ">= 1", 是为了让"忘了给新类型登记深度"变成**当场可见**的行为 (走到 default 兜底,
 * 而不是静默按某个深度下棋)。AGENT_ALPHABETA 保持在 AB_DEPTH(=4), 与新增的
 * 三档无关 —— 见 chessboard.h 里那个函数的注释。
 */
/*
 *  [2026-11 O13·第一步] 显示名的可检视入口 —— 实现就是那个匿名命名空间里的 switch。
 *  为什么要绕一层: 显示名原本只活在本 TU 的匿名命名空间里, "两支同名"这条不变量
 *  没有任何测试能断言 (而代码里有五处注释在重复它)。现在 test_gui_seq_wiring
 *  会对全部 23 个类型取名字, 断言"不落回兜底名 + 两两不同"。
 */
/* ==================================================================
 *  [2026-11 O13②·预算列] agentSimsOf —— "这一支每步给多少模拟"的唯一来源
 * ==================================================================
 *  见 chessboard.h 里同名函数的说明。要点:
 *   * **未知/不使用模拟预算**的类型返回 0 (AB 各档 / PG / DQN / EVAB / 混合池);
 *   * PPO 家族的四个分支里, tok-moe 单独一档 (1400, 它每模拟贵 1.15x);
 *     其余四支都 = PPO_SIMS (刻意对齐, 见 PPO_SIMS/PPO_MLP_SIMS 的注释);
 *   * SAC 的两支还原版沿用现役的两档 (SACAZ_SIMS / SACAZ_MOE_SIMS), 与改动前一致;
 *   * 数值全部来自本文件的 file-static, 而那些 file-static 现在一律指向
 *     `src/agentbudget.h` (O14) —— 所以"改预算"只有一处可改。
 *  ⚠ 这个函数**只**回答"预算多少", 不回答"能不能训练/怎么建" (那是别的表的事)。
 * ================================================================== */
/* ==================================================================
 *  [2026-11 O13③] 三个元数据入口: canExplore / 权重前缀 / 权重文件清单
 * ==================================================================
 *  实现全部**转调已有实现**, 不改任何行为 —— 这一步的目的是让"界面看到的事实"
 *  从"只活在匿名命名空间里"变成"可以被测试断言" (见 chessboard.h 的说明)。
 * ================================================================== */
bool ChessBoard::agentCanExploreOf(AgentType type)
{
    return agentCanExplore(type);
}

std::string ChessBoard::agentWeightPrefixOf(AgentType type)
{
    return defaultWeightPath(type);
}

std::vector<std::string> ChessBoard::agentWeightFilesOf(AgentType type)
{
    return weightFilesOf(type);
}


/*
   [2026-11 遗留修复 · 表驱动] 原来是 27 个 case 的 switch;
   现在是一张表 + 一次线性查表 (agent 类型只有 27 个, 查表开销可忽略)。
   加一支 agent = 表里加一行 (以前是 switch 里加一个 case)。
   每个 case 的注释逐字挪到对应表行上方。

   ⚠ **表里只能放常量口径**。原 switch 是每次调用都重新求值, 而表是**静态初始化时**
   算一次 —— 于是任何"跟运行时开关走"的取值 (档位 setCotTier / 口径开关) 一旦直接写成
   `f()` 就会被冻在启动那一刻的值上, 表现为"改了档位, 预算不变"。
   这类条目必须把函数挂在 `dyn` 上 (每次查表实时算), 把 `value` 留 0。
   当前属于这一类的是**开花所有"带思维链档位"的 PPO 变体**: AGENT_PPOMCTS_MLP_COT 与
   AGENT_PPOMCTS_CONV_MOE_COT (2026-12-18 新增) —— 它们的预算由 setCotTier 决定
   (实测档 1280 / 旧档 1160), 所以必须挂 `dyn = &ChessBoard::cotMainSims`。
*/
struct AgentSimsEntry
{
    ChessBoard::AgentType type;
    int value;                  /* 常量口径 (dyn == nullptr 时用它) */
    int (*dyn)();               /* 非空 = 每次查表实时求值 (跟档位/开关走的那些) */
};
static const AgentSimsEntry kAgentSimsTable[] = {
    { ChessBoard::AGENT_MCTS, MCTS_SIMS },
    { ChessBoard::AGENT_PPOMCTS, PPO_SIMS },
    { ChessBoard::AGENT_PPOMCTS_MLP, PPO_MLP_SIMS },
    { ChessBoard::AGENT_PPOMCTS_CONV, PPO_SIMS },
    { ChessBoard::AGENT_PPOMCTS_SEQMLP, PPO_SIMS },
    { ChessBoard::AGENT_PPOMCTS_SEQPLAIN, PPO_SIMS },
    /* [2026-12] 循环深度: 每模拟代价与 seq 同档 (实测 213 ms/步 @200 sims) ⇒ 同预算 */
    { ChessBoard::AGENT_PPOMCTS_SEQLOOP, PPO_SIMS },
    /*
       [2026-12-18] MoE conv2d+ResNet 专家 + 思维链: 它开着实测档的 C2 复核 ⇒ 预算必须
       **跟档位走** (与 MLP+思维链 同一行口径: 按总模拟数对齐; 静态初始化时求值会失效,
       所以挂 `dyn` 而不是写常数)。
    */
    { ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT, 0, &ChessBoard::cotMainSims },
    /*
       [2026-12-26 用户口径] token-MoE 的两支拿 CoT **完整档** ⇒ 预算也跟着档位走
       (按总模拟 ≈1750 反算: 1273 + 159 复核 + 318 候选带)。挂 `dyn` 而不是写常数,
       与 MLP+思维链 那两行同一条纪律 —— 档位与预算必须同一处决定。
    */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE, 0, &ChessBoard::cotMainSimsTokMoe },
    /* [2026-11 O17] 共享 trunk: 每模拟只跑**一次**骨干 ⇒ 同墙钟能给更多模拟 (见常量) */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED, PPO_TOKMOE_SHARED_SIMS },
    /*
    [2026-11] MLP 专家 + 思维链: 预算按**总模拟数** ≈1600 对齐, 而且**跟档位走**
    (实测档 1280 = 1280 + 2·160 只复核; 旧档 1160 = 1160 + 145 + 290 含候选带)。
    见 `setCotTier` 的注释与文件头那段预算反算。

    ⚠ 必须挂 `dyn` 而不是写 `cotMainSims()`: 后者在静态初始化时求值, 档位一改就失效
    (test_gui_seq_wiring 的 (c)/(d) 两条断言就是钉这个的)。静态成员取址要限定名。
    */
    { ChessBoard::AGENT_PPOMCTS_MLP_COT, 0, &ChessBoard::cotMainSims },
    /*
    [2026-11] MLP 专家 + 贪婪杀敌: 预算**就是** mlp 那一档 (`PPO_MLP_KILL_SIMS`
    = `PPO_MLP_SIMS`) —— 骨干/搜索/档位都没变, 变的只有奖励 ⇒ 等预算对弈的前提成立,
    比分差可以归因到奖励这一项 (理由写在那个常量的注释里)。
    */
    { ChessBoard::AGENT_PPOMCTS_MLP_KILL, PPO_MLP_KILL_SIMS },
    /* [2026-11] token-MoE + greedy-kill: same tier as its base (1400) */
    /* [2026-12-26] 它现在也拿 CoT 完整档 ⇒ 预算同样跟档位走 (与基座同一行口径) */
    { ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL, 0, &ChessBoard::cotMainSimsTokMoe },
    { ChessBoard::AGENT_DQNMCTS, DQNMCTS_ITERATIONS },
    { ChessBoard::AGENT_DQNMCTS_MOE, DQNMCTS_MOE_SIMS },
    { ChessBoard::AGENT_SACAZ, SACAZ_SIMS },
    { ChessBoard::AGENT_SACAZ_OLD, SACAZ_SIMS },
    { ChessBoard::AGENT_SACAZ_MOE, SACAZ_MOE_SIMS },
    { ChessBoard::AGENT_SACAZ_OLD_MOE, SACAZ_MOE_SIMS },
    { ChessBoard::AGENT_SACAZ_MOE_MLP, SACAZ_MOE_MLP_SIMS },
    { ChessBoard::AGENT_DQNAB, DQNAB_NODES },
    /* 纯搜索 / 不用模拟预算的那几支: 明确的 0 (不是"忘了填") */
    { ChessBoard::AGENT_ALPHABETA, 0 },
    { ChessBoard::AGENT_AB_L1, 0 },
    { ChessBoard::AGENT_AB_L2, 0 },
    { ChessBoard::AGENT_AB_L3, 0 },
    { ChessBoard::AGENT_PG, 0 },
    { ChessBoard::AGENT_DQN, 0 },
    { ChessBoard::AGENT_EVAB, 0 },
    { ChessBoard::AGENT_MIXED_POOL, 0 },
};

int ChessBoard::agentSimsOf(AgentType type)
{
    for (const AgentSimsEntry &e : kAgentSimsTable) {
        if (e.type != type) { continue; }
        /* dyn 非空 = 这一支的预算跟运行时开关走 (档位), 必须**每次**现算 —— 见表头说明 */
        return e.dyn ? e.dyn() : e.value;
    }
    return 0;   /* 原 default 分支 */
}


QString ChessBoard::agentDisplayNameOf(AgentType type)
{
    return agentDisplayName(type);
}

int ChessBoard::abDepthOf(AgentType type)
{
    switch (type) {
    case AGENT_ALPHABETA: return AB_DEPTH;
    case AGENT_AB_L1:     return AB_L1_DEPTH;
    case AGENT_AB_L2:     return AB_L2_DEPTH;
    case AGENT_AB_L3:     return AB_L3_DEPTH;
    default:              return 0;      /* 不是 Alpha-Beta */
    }
}

/*
 * ==================================================================
 *  [2026-11] 把某个 agent 的**非参数状态**复位 (PPO 家族: MoE loss-free 偏置 + 批统计)
 * ==================================================================
 *  为什么需要它 (本轮修 test_match 那 3 条红时挖出来的): PPO 的 loss-free 均衡偏置
 *  **故意不进权重文件、也不被 copyTo 复制** (它们不是参数)。于是
 *      "saveModel 快照 -> 训练 -> loadModel 还原"
 *  **并不能**把 agent 带回同一个出发点 —— 偏置还带着上一段训练的残留, 而它直接参与
 *  专家选择。表现就是"同一份权重、同一个开局、只换对手, 第一次训练损失就不一样",
 *  而且不报任何错。
 *  ⇒ 任何"从同一出发点跑两条臂"的实验 (测试/bench) 在 loadModel 之后必须调它。
 *  生产路径**不调用** (那会改变训练行为); 它默认只作用于已存在的实例, 没有实例时
 *  什么也不做。
 */
void ChessBoard::resetAgentNonParamState(AgentType type)
{
    AgentBase *inst = agentInstance(type);
    if (inst == nullptr) {
        return;
    }
    switch (type) {
    case AGENT_PPOMCTS:
    case AGENT_PPOMCTS_MLP:
    case AGENT_PPOMCTS_CONV:
    case AGENT_PPOMCTS_SEQMLP:
    case AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-12] 循环深度: 同一个类, loss-free 偏置同样在"不参数化"那一类里 */
    case AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 同样要清 loss-free 偏置 */
    case AGENT_PPOMCTS_CONV_MOE_COT:
    case AGENT_PPOMCTS_TOKMOE:
    case AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-11] MLP 专家 + 思维链: 同一个类, loss-free 均衡偏置同样在"不参数化"那一类里 ——
       漏掉它, 从同一出发点跑两条臂的实验会带着上一段训练的残留偏置开跑 */
    case AGENT_PPOMCTS_MLP_COT:
        static_cast<PPOMCTSAgent *>(inst)->ppo.resetNonParamState();
        break;
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同一个类 —— 同样要清 loss-free 偏置, 否则
       "从同一出发点跑两条臂"的实验会带着上一段训练的残留偏置开跑 */
    case AGENT_PPOMCTS_MLP_KILL:
        static_cast<PPOMCTSAgent *>(inst)->ppo.resetNonParamState();
        break;
    /* [2026-11] token-MoE + greedy-kill: same class, must also reset loss-free bias */
    case AGENT_PPOMCTS_TOKMOE_KILL:
        static_cast<PPOMCTSAgent *>(inst)->ppo.resetNonParamState();
        break;
    default:
        break;      /* 其它 agent 没有这类非参数控制回路 (或者不该被这个测试碰) */
    }
}
