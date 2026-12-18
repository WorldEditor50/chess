/*
 * chessboard_agentfactory.cpp —— **建 agent 的工厂与权重路径表** (阶段 1 / P4)
 *
 *   · tmpWeightsOf: 每支的**临时**权重前缀 (后台训练那一轮的往返用它);
 *   · createSACAZ* ×4: SAC 家族的四个独立类各自的唯一构造点;
 *   · sacazTrainSims: 训练用的模拟预算;
 *   · kWeightAgents / weightFilesOf: 哪些支有权重、每个支的文件名家族。
 *
 * ⚠ 每一支的前缀都**必须不同**: 结构指纹挡不住"同构但口径不同"的交叉载入,
 *   共用前缀就是给"载错权重"留门 (sacmoetb 那轮的真 bug)。
 * 依赖: chessboard.h + chessboard_internal.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <string>
#include <vector>


/*
 * ================================================================
 *  [2026-10 门控实验] MLP 门控 (三层: d_model -> hidden -> E)
 * ================================================================
 *  把骨干的**线性门控**（`wg·x + bg`，即 4 个超平面切状态空间）换成
 *  `d_model -> hidden (tanh) -> E -> softmax` 的 MLP 门控。
 *
 *  ---- 为什么默认是 0（关）而不是像偏置均衡那样默认开 ----
 *  三条，都是实测而不是偏好:
 *   1. **它会让现有权重文件作废。** 线性门控的 `wg` 是 (E, d_model)，MLP 门控是
 *      `wg1 (hidden,d_model) + wg2 (E,hidden)` —— 形状不同，`Net::load` 的参数量守卫
 *      会**明确拒绝**。也就是说：打开它的那一刻，界面上这两支 agent 的存量模型
 *      （weights/sacaz_moe_tb* 与 sacaz_moe_mlp*）全部载不进来，只能从随机初始化重练。
 *      偏置均衡没有这个问题（它是非参数缓冲），所以它可以默认开。
 *   2. **棋力没有结论。** 20 局自对弈 + 8 局对 MCTS-800 的对照里，得分率
 *      50.0% -> 43.8%，95% 区间 [31.5, 56.0] **跨过 50%**；而且同一次运行里
 *      "材料差"的方向与得分率**相反**（−0.24 -> +0.40）。n=8 不足以谈差别。
 *   3. **推理侧的负载均衡反而更差**（这是反直觉但可解释的一条）：
 *      训练侧 MaxVio 0.049 -> **0.009**（更均衡），而评测（MCTS-800 对局）侧的
 *      MaxVio 0.264 -> **0.598**（更不均衡），最弱专家份额 19.65% -> 12.35%。
 *      原因：偏置只在 `learnBatch` 的批边界更新，它均衡的是**训练分布**；MLP 门控
 *      表达力更强 ⇒ 能把训练分布拟合得更平，但换到对局分布上更偏。
 *      **"偏置均衡"不等于"到处都均衡"。**
 *
 *  ---- 要启用就把它改成 >0（例如 64）----
 *  `static constexpr int SACAZ_MOE_MLP_GATE_HIDDEN = 64;`
 *  然后**必须重训**这两支（旧权重会被拒），并用锚点 Elo 判定
 *  （`bench_anchor`，~80 Elo 分辨力；8 局分辨不出来）。
 *
 *  成本（实测，20 局自对弈）: 参数量 +162,312（+0.28%），训练耗时 +0.8%
 *  —— 门控本身几乎免费，代价全在"旧权重作废"与"训练难度"上。
 * ================================================================
 */


/*
 * ================================================================
 *  createSACAZAgent / createSACAZLegacyAgent —— SAC 三支的**唯一**构造点
 * ================================================================
 * 为什么必须只有一处: 三支的**参数结构完全相同** (都是 iFcLayer 的 w/b),
 * 所以"构造错了哪一支 / 少传了哪个参数"不会让 save/load 失败 —— 它会**静默地**按另一套
 * 口径跑 (AGENT_SACAZ_MOE 少传 backbone 就是 TB->MLP 的静默换骨干;
 * AGENT_SACAZ_OLD 建成当前口径那一支, 两者连参数量都一样)。
 * 本文件已经因为"三处各写一遍构造参数"栽过一次 (见 weightFilesOf 的注释), 所以:
 *   * 决策路径 (aiThinkRaw / aiThinkForAgentRaw)、启动预加载、后台训练的兜底建网、
 *     以及每轮的训练 clone, 全部走这两个函数;
 *   * AGENT_SACAZ_OLD 构造的是**独立类** SACAZLegacyAgent (口径硬编码在那边的构造函数里),
 *     界面这一层不手抄它的口径值。
 *
 * ---- [2026-09 拆分] 为什么是**两个**函数而不是一个 ----
 * 还原版与当前口径现在**没有任何继承关系** (用户口径: "用不同的 C++ 类把新旧 SAC agent
 * 区分开", 见 sacazlegacyagent.h 的头注释), 于是两者的指针类型互不兼容 ——
 * 一个返回 `SACAZAgent *` 的函数**装不下** SACAZLegacyAgent。这正是要的效果:
 * 谁想让两支共用一条构造路径, 编译器当场拦下来, 不用靠注释提醒。
 * 反过来, 也**不许**用 reinterpret_cast / static_cast 或"改回继承"来消除这个错误 ——
 * 那会静默地把还原版变回当前口径 (两者的权重结构相同, save/load 不会报错)。
 *
 * 返回 nullptr = 这个 agent 类型不是**本函数负责的那一支** (调用方不该走到这里)。
 */
SACAZAgent *createSACAZAgent(Chess &board, ChessBoard::AgentType type,
                                   bool dynamicReward = false)
{
    switch (type) {
    case ChessBoard::AGENT_SACAZ: {
        SACAZAgent *a = new SACAZAgent(board, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
        /* [2026-09 奖励方法开关] 新建的实例按当前开关写一遍 (默认 = 旧奖励) */
        applyRewardMethod(*a, dynamicReward);
        return a;
    }
    default:
        return nullptr;
    }
}

/*
 * createSACAZMoETbAgent —— 稀疏 MoE + **TB 专家**那一支的**唯一**构造点
 * (界面类型 AGENT_SACAZ_MOE)。
 *
 * **[2026-09 独立类拆分]** 这一支原来是 `SACAZAgent` + `Backbone::SparseMoeTb`,
 * 现在它是**自己的类** `SACAZMoETbAgent` (src/sacazmoetbagent.h/.cpp):
 * 骨干在那边硬编码, 与纯 MLP / MoE-MLP / 59e5233 还原版**互不继承** —— 改一个文件
 * 碰不到另一个。构造参数与拆分前**逐字对应** (只是少了一个 Backbone 实参)。
 *
 * 这里只给**形状参数**: hidden 64 / gamma 0.99 / lr 0.001 / cpuct 1.5, 与 AGENT_SACAZ
 * 那一支逐字相同, 于是"口径 vs 骨干"这两个变量不会混在一起。
 *
 * `shared` = 是否用**共享骨干 + 三头**口径 (TrunkMode::Shared):
 *   * AGENT_SACAZ_MOE (界面那一支) 用 Shared;
 *   * 后台自对弈快照 / 兜底构造用 Separate (与拆分前 m_sfSACAZMoe 那条路径一致)。
 */
SACAZMoETbAgent *createSACAZMoETbAgent(Chess &board, bool shared,
                                            bool dynamicReward = false)
{
    /*
       [2026-09 dev-sacmoetb] 这一支用**共享骨干 + 三头**口径 (TrunkMode::Shared)。
       两个改动一起进, 它们的账要分开记:

       (1) **TB 专家的头数口径** (tbHonorHeads: 默认就是修好的口径, 这里不传)。
           `MOE_TB_HEADS = 15` 原来在 `d_model = STATE_DIM = 1263 = 3 x 421` 上被
           "头数必须整除 d_model" 的规则**静默降成 3 个头** (实测单专家前向
           15.7 ms vs 5.4 ms, 3.0 倍; 而且 15 个 head 对象全都分配、只用 3 个)。
           这是修 bug, 所以默认就是修好的; 想复现旧读数要显式传 false。

       (2) **共享骨干**: 原来五张网各自背一整套骨干 (TB 专家下 28.8 M 参数/张,
           合计 144 M)。现在骨干只留在线/目标各一份, actor/q1/q2 退化成三个只有
           输出层的头。实测 (test_sacaz [17B], 同权重同局面, **当时是 E=4/top-1**):
               参数量      143,903,940 -> 57,586,536   (2.50x 少)
               learnBatch  649.9 ms/批 -> 225.6 ms/批  (2.88x 快)
               selectMove  9.3 ms/模拟 -> 4.1 ms/模拟   (2.24x 快)
           而且 π / Q / V **逐位相同** (把独立口径的三个骨干也设成同一份之后)。
           于是"同一套算法、同样的预算"下能跑的模拟次数从 ~19 变成 ~42。

       ⚠ **[2026-10 E/top-k 又切回 4/1] 上面那三行数字现在是"当前档"的读数, 因为
            `MOE_TB_EXPERTS/MOE_TB_TOPK` 已经按用户口径降回 4/1。** 中间那一版
           (E=8/top-2) 的读数保留在这里做对照 —— 它正是"要不要再提上去"的依据:
               唯一参数量 57,586,536 (E=4/1) -> **114,969,680** (E=8/2, 2.00x, 实测);
               峰值工作集 577 MB -> **1,138 MB** (1.97x, 实测);
               learnBatch 225.6 ms/批 -> 约 **450 ms/批** (32 条 ≈ 3.6 s/手, top-2 翻倍)。
           工作集的量法 (E=8 那个数; 换成 E=4 只需同命令重跑):
               bench_sacmoetb_train --train-games=2 --train-sims=8 --train-plies=24
                 --learn-every=4 --openings=1 --opening=4 --eval-plies=20 --eval-sims=8
                 --opponent=ab --aux=0.1 --lossfree-bias=1 --lossfree-bias-rate=0.01
           跑的时候每 0.4 s 采一次 WorkingSet64/PeakWorkingSet64 取最大
           (E=8 那次 = **1,138 MB**, 日志 build/gate_moe_out/E8k2_workingset.txt)。
           改这两个常量时**这里也要改**, 见 `sacazmoetbagent.h` 的 MOE_TB_EXPERTS。

       **权重文件必须换前缀** (weights/sacaz_moe_shared_agent): 共享口径写 4 个文件
       (trunk + 三个头), 独立口径写 3 个 (_actor/_q1/_q2), 两者的 `_q1` 语义完全
       不同 —— 共用一个前缀等于给"载错文件"留门。见 sacazagent.h 的
       sharedWeightPrefix 说明。**旧权重载不进这一支**, 它要从头训练。
    */
    SACAZMoETbAgent *a = new SACAZMoETbAgent(
        board, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f, 64, SACAZ_MOE_AUX,
        shared ? SACAZMoETbAgent::TrunkMode::Shared
               : SACAZMoETbAgent::TrunkMode::Separate);
    /*
       ---- [2026-10-16 用户口径] 动作输出**与 PPO 对齐** ----
       用户口径: "sac agent 对齐 ppo agent 输出"。

       上一轮 (2026-10-15) 的口径是"序列专家那一支保留 128 槽哈希动作", 于是 SAC 的
       **输入** (19×90 = 1710, 对齐表示) 与 PPO 同构、而**输出**不同构: PPO 的策略是
       8100 双射上的合法集掩码分布, SAC 则把同一局面的着法哈希到 128 个槽位
       (实测同局面平均挤掉 5.16 个着法)。两个 agent 的输出空间不同构 ⇒ "算法对照"
       那一层没法解释 (见 sacazagent.cpp 的 stepToActionIdx 与 chinesechess/docs/agents_design.md §11)。

       本次改成**同类输出口径**: 不打开 `legacyHashAction` (保持类默认 false), 于是
       `stepToActionIdx` 走 `canonicalCell(from)*90 + canonicalCell(to)` —— 与
       PPOMCTSAgent **逐字同一个公式/同一个 8100 双射**, 策略也是同一套
       "合法集上归一化的掩码 softmax" (policy / policySparse / sparseLeaf 都按 legalIdx)。

       代价与边界 (必须和这条口径一起读, 否则下一步会误读):
         * **不增加任何参数**: `ACTION_DIM` 是编译期常量 (对齐表示下恒为 8100), 头张量
           本来就是 8100 宽 —— 这一改只改"可达槽位", 不改参数/数据比。上一轮"掉约
           200 Elo 归因于动作头宽度"那条账 (chinesechess/docs/sac_regression_2026_09.md /
           conv_resnet_moe_analysis.md §7) 量的是**对齐表示 + 稠密 8100 头**这一整档,
           所以本轮这一改的棋力**没有实测**: 它是用户口径变更, 需重训后复核。
         * **盘上没有 seq 口径的 SAC 权重** (只有 `_temp_train_sacaz_moe_shared_*` 这类
           临时文件, 且是 10-12 的 TB 口径), 所以这一改没有作废任何模型;
           但要训练/对局就得重新训练 (`train_bc_sacaz_seq` 等)。
         * 128 槽哈希**没有删掉**: 它仍是类上的运行时消融开关 (`legacyHashAction=true`
           可单独隔离"动作空间"这个变量), `test_sacaz_aligned_seq` 验证的正是对齐 +
           双射那一档 —— 界面现在与那条测试同口径了, 不再分叉。
         * 历史记录: 实测"对齐 + 哈希"会让 `test_sacaz_aligned_seq` 的 4 条学习动力学
           断言不成立 (见 chinesechess/docs/expert_search_optimization_plan_2026_10.md §10.3),
           那 4 条是按双射定标的 —— 这也是选双射而非哈希的一条独立佐证。
    */
    /*
       ---- 这个变体**不**开"从搜索学一次" (2026-09 用户口径) ----
       一次 learnBatch(32) 在稀疏 MoE+TB 骨干上实测 **228 ms/样本**(见 test_sacaz [12d]),
       32 条就是 **7.3 s/手** —— 加上界面本来就有的那一轮, 一步要十几秒。MLP 骨干那一支
       是 0.95 ms/样本(32 条约 30 ms), 所以那条路径的开销可以忽略, 这一条不行。
       等它有了便宜的头/批(见 docs 里的待办)再一起打开。

       ---- [2026-09 dev-sacmoetb] 那个"待办"已经做了一半, 但这一行仍然保留 ----
       共享骨干 + 头数口径之后, 同一台机器上实测 learnBatch 从 649.9 降到 225.6 ms/批
       (2.88x, test_sacaz [17B])。但 32 条仍然要 ~1.8 s/手 —— 对 175 ms/步的界面预算
       还是太贵, 所以这一行**不动**。要开就删掉它, 并用
       `bench_sacaz_vs_ab --trunk=shared --budget=175` 复核一步的真实耗时。
    */
    a->learnFromSearch = false;
    /*
       [2026-10] 但**终局通道必须留着**: learnFromSearch 关掉之后, 池里就再也没有
       hasSearch=true 的样本, 而 `notifyGameResult`(人机对弈终局) 正是要把结果挂到
       那样一条样本上 —— 关着 learnFromSearch 且不记录的话, 人把 AI 将死的那一局
       输赢被直接丢掉 (用户实测日志: "没有可挂的真实决策样本 ... 这一局的输赢没有进
       学习回路")。这正是文档里"解决终局样本稀疏"的四个出口之一 (§11 人机对弈通道)。
       记录本身几乎免费 (一次稀疏编码 + π 拷贝); 那批样本会在下一次 learnBatch
       (界面上是"走子前先探索+预训练"那条路径) 被一起训练。
    */
    a->recordDecisionSamples = true;
    /* [2026-09 奖励方法开关] 同上 (默认 = 旧奖励) */
    applyRewardMethod(*a, dynamicReward);
    /* [2026-10 门控实验] 无辅助损失偏置均衡 (见 SACAZ_MOE_LOSSFREE 的说明) */
    applyLossFreeBias(*a);
    /* [2026-10 门控实验] MLP 门控 (默认关; 见 SACAZ_MOE_MLP_GATE_HIDDEN 的说明)。
       必须在任何前向之前装上, 所以就在构造点后立刻调。 */
    applyMlpGate(*a);
    return a;
}

/*
 * createSACAZMoEMlpAgent —— 稀疏 MoE + **MLP 专家**那一支的**唯一**构造点
 * (界面类型 AGENT_SACAZ_MOE_MLP)。
 *
 * **[2026-09 独立类拆分]** 它是独立类 `SACAZMoEMlpAgent`。这一支以前**只能在 bench 里
 * 跑到** (拆分前它是 `Backbone::SparseMoeMlp` 的取值), 现在接进界面下拉框 ——
 * "两个独立类都在产品路径上"这句话才算成立。
 *
 * 口径与另外两支**逐字对齐**: hidden 64 / gamma 0.99 / lr 0.001 / cpuct 1.5、
 * expertHidden 64 + aux = SACAZ_MOE_AUX; `shared` = 共享骨干 + 三头口径。
 * 实测这一支比 TB 便宜得多 (2.90 M 参数 / ~2.9 ms/模拟 vs 57.6 M / ~5.4 ms),
 * 所以界面模拟次数按 SACAZ_MOE_MLP_SIMS 给。
 */
SACAZMoEMlpAgent *createSACAZMoEMlpAgent(Chess &board, bool shared,
                                              bool dynamicReward = false)
{
    SACAZMoEMlpAgent *a = new SACAZMoEMlpAgent(
        board, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f, 64, SACAZ_MOE_AUX,
        shared ? SACAZMoEMlpAgent::TrunkMode::Shared
               : SACAZMoEMlpAgent::TrunkMode::Separate);
    /*
       "从自己的搜索学一次"这一支**开着**: MoE-MLP 的 learnBatch 便宜得多
       (TB 那一支实测 225.6 ms/批 ⇒ 32 条约 1.8 s/手, 所以那边必须关掉)。
       开着的收益是 AlphaZero 的核心信号 (π_MCTS 进策略目标), 见 sacazagent.h 那段说明。
    */
    a->learnFromSearch = true;
    /* [2026-09 奖励方法开关] 同上 (默认 = 旧奖励) */
    applyRewardMethod(*a, dynamicReward);
    /* [2026-10 门控实验] 无辅助损失偏置均衡 (与 TB 支同一口径) */
    applyLossFreeBias(*a);
    /* [2026-10 门控实验] MLP 门控 (与 TB 支同一口径; 默认关) */
    applyMlpGate(*a);
    return a;
}

/*
 * createSACAZLegacyAgent —— 59e5233 行为还原版 (AGENT_SACAZ_OLD / AGENT_SACAZ_OLD_MOE)
 * 的**唯一**构造点。
 *
 * 为什么单独一个函数: 见上面那段 (两个类互不兼容, 不能合用一个返回类型)。
 * 这里只给**形状参数**: hidden 64 / gamma 0.99 / lr 0.001 / cpuct 1.5, 与 AGENT_SACAZ
 * 那一支逐字相同, 于是"口径 vs 骨干"这两个变量不会混在一起。骨干由界面类型决定:
 *   * AGENT_SACAZ_OLD     -> Mlp (与 AGENT_SACAZ 同骨干、同表示, 差别只剩口径);
 *   * AGENT_SACAZ_OLD_MOE -> SparseMoeTb + expertHidden 64 + aux SACAZ_MOE_AUX
 *                            (与 AGENT_SACAZ_MOE 逐字相同, 差别同样只剩口径)。
 * 口径 (目标熵 0.98 / alpha 学习率 1e-3 / critic 目标不夹 + 纯 MSE / 叶子全量估值 /
 * 目标网 tau=1e-3 每 64 步 / 没有"从自己的搜索学一次") 全部硬编码在
 * SACAZLegacyAgent 自己的构造函数与实现里, 界面这一层一个字都不手抄。
 * 本类**没有**任何奖励塑形开关, 所以这里也没有可传的口径参数。
 *
 * 返回 nullptr = 这个 agent 类型不是**这两支中的任何一个** (调用方不该走到这里)。
 */
SACAZLegacyAgent *createSACAZLegacyAgent(Chess &board, ChessBoard::AgentType type)
{
    switch (type) {
    case ChessBoard::AGENT_SACAZ_OLD:
        return new SACAZLegacyAgent(board, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
        /*
           TB 专家骨干: 参数与 AGENT_SACAZ_MOE **逐字相同** (只有类不同)。
           注意本类**没有** learnFromSearch 那条路径, 所以 SACAZAgent 那一支在这里的
           "关掉从搜索学一次" 那行代码在本函数里没有对应物 —— 还原版本来就是只读搜索。
           [2026-10-15] 专家换成序列 Transformer 时, 同 `createSACAZMoETbAgent`
           那一条: 界面口径用 128 槽哈希动作 (类默认值保持 false)。

           [2026-10-16 用户口径] **本支(还原版 SAC+AZ-OLD-MoE)不动** —— "SAC legacy
           不修改": 动作口径仍按 2026-10-15 的口径钉在 128 槽哈希上, 与上面
           `createSACAZMoETbAgent` 那一段(已改为与 PPO 对齐的双射)**刻意不同口径**。
           这是用户明确要求的例外, 不是漏改: 对照两支的进展时, 这一支代表"哈希动作 +
           序列专家"那一档, 主支代表"双射动作 + 序列专家"那一档。
        */
        {
            SACAZLegacyAgent *ag = new SACAZLegacyAgent(
                board, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f,
                SACAZLegacyAgent::Backbone::SparseMoeTb, 64, SACAZ_MOE_AUX);
#if defined(SACAZ_LEGACY_MOE_EXPERT_SEQ) && SACAZ_LEGACY_MOE_EXPERT_SEQ
            ag->legacyHashAction = true;
#endif
            return ag;
        }
    default:
        return nullptr;      /* 不是这两支 (调用方不该走到这里) */
    }
}

/* 这个 agent 类型的后台训练每步给多少模拟次数 (见 BG_TRAIN_SACAZ* 的注释) */
int sacazTrainSims(ChessBoard::AgentType type)
{
    /*
       TB 专家骨干的两支 (AGENT_SACAZ_MOE / AGENT_SACAZ_OLD_MOE) 走 64 次那一档:
       一次模拟 ~10.9 ms, 界面预算 (16 次) 对**训练**不够 —— 训练要的是 π 目标质量。
    */
    return (type == ChessBoard::AGENT_SACAZ_MOE || type == ChessBoard::AGENT_SACAZ_OLD_MOE)
               ? BG_TRAIN_SACAZ_MOE_SIMS
               : BG_TRAIN_SACAZ_SIMS;
}


/*
 * ---- 有权重文件的 agent 名单 (单一来源) ----
 * 顺序 = "启动加载顺序" = "自检面板的列举顺序": 大的/慢的放后面, 这样启动日志里
 * 一眼能看出是哪一组在耗时 (稀疏 MoE 那一组是 3 x 146 MB)。
 *
 * [2026-10 用户口径] **PG / DQN / SAC 行为还原版(两支) 移出这张表** ——
 * 用户要求"界面下拉框移除 PG, DQN, SAC legacy agent, 减少加载时间"。界面上不再可选,
 * 启动时也就不该再为它们读盘 + 建网 (实测这两件事在它们身上要 ~11.2 s)。
 * 类、权重前缀、bench/测试全都留着; 自检面板的横向列举也随之不再列它们
 * (见 mainwindow.cpp 的 kAll 与 kAgents 两处注释里的同一段说明):
 *   * PG                 —— 实测 146 ms (权重只 8.6 MB)
 *   * DQN                —— 实测 171 ms (权重只 8.6 MB)
 *   * AGENT_SACAZ_OLD    —— 实测 43 ms (MLP 还原版, 权重 0.5 MB x3)
 *   * AGENT_SACAZ_OLD_MOE —— **实测 建网 4499 ms + 读权重 6300 ms** (5 个 TB 专家网络
 *                             + 3 x 146 MB), 这一支就是省下来的大头
 * 要恢复某一条: 这里加回枚举 + 下面那段加载代码加回对应分支 (两处都要)。
 */
const ChessBoard::AgentType kWeightAgents[] = {
    ChessBoard::AGENT_EVAB,
    /* [2026-11] token-MoE + 贪婪杀敌: 与基座同量级, 同一组 */
    ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL,
    ChessBoard::AGENT_PPOMCTS_MLP,
    /*
       [2026-10 第三轮] conv2d+ResNet 专家骨干那一支: 权重只有 ~4.3 MB (819,948 参数),
       与 MLP 那一支同属"毫秒级读盘", 所以排在 TB 那两组之前读起来最清楚。
    */
    ChessBoard::AGENT_PPOMCTS_CONV,
    /*
       [2026-10 第五轮] seq 提特征 + 摘要适配 + MLP 专家那一支: 权重与 MLP 那一支同量级
       (2.54 M 参数 + 小适配层), 放到"毫秒级读盘"这一组里, 排在两个 MLP 骨干之间。
    */
    ChessBoard::AGENT_PPOMCTS_SEQMLP,
    /*
       [2026-10 第五轮] token 级 MoE 那一支: 权重比 seq-mlp 略大 (最后一层 block 的 FFN
       被换成 E 个专家, E=4 时参数 ×4), 但仍是"几 MB 级" —— 放在同一组里。
    */
    ChessBoard::AGENT_PPOMCTS_TOKMOE,
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂 (单 trunk + 共享 FFN): 权重 727,735
       参数 (actor) / 3.x MB —— 与 seq 那一支同量级, 放进"毫秒级读盘"这组。
    */
    ChessBoard::AGENT_PPOMCTS_SEQPLAIN,
    /* [2026-12] 循环深度 (1 块 × loopK, 权重共享): 权重 ~3.5 MB, 毫秒级读盘 */
    ChessBoard::AGENT_PPOMCTS_SEQLOOP,
    /* [2026-12-18] MoE conv 专家 + 思维链: 权重 6.9 MB (1,291,884 参数), 毫秒级读盘 */
    ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT,
    /*
       [2026-11 O17] 共享 trunk 的 token-MoE: 权重比 tok-moe **少一份骨干** (一次性省掉
       一整张网), 所以也放进"毫秒级读盘"这组 —— 这是它相对 tok-moe 的直接好处之一。
    */
    ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED,
    /* [2026-11] MLP 专家 + 第一档思维链: 权重与 mlp 那一支同量级 (几十 MB), 同一组 */
    ChessBoard::AGENT_PPOMCTS_MLP_COT,
    /* [2026-11] MLP 专家 + 贪婪杀敌: 结构与 mlp 那一支相同 ⇒ 同一组 (同样几十 MB) */
    ChessBoard::AGENT_PPOMCTS_MLP_KILL,
    ChessBoard::AGENT_DQNMCTS,
    ChessBoard::AGENT_PPOMCTS,
    ChessBoard::AGENT_SACAZ,
    /*
       [2026-10-16 用户口径] **AGENT_DQNAB 移出这张表** —— 与 mainwindow.cpp 下拉框那
       一条同步 (两处必须同时改, 见那边的完整说明: 评估结论是"设计不合理", 动作是
       "移出产品面但保留代码")。它是列表里最重的一支, 不再为它读盘 + 建网。
       类 / 权重前缀 / test_dqnab / bench_dqnab_vs_ab / train_bc_dqn --agent=dqnab
       全都留着; 要恢复就是这里加回枚举 + 下面那段加载代码 (两处都要)。
    */
    ChessBoard::AGENT_SACAZ_MOE,
  /*
     [2026-09 独立类] MoE + MLP 专家那一支: 排在 TB 那一组之后。
     它比 TB 小得多 (2.9 M 参数), 但也属于"稀疏 MoE 那一组", 所以紧跟其后读起来最清楚。
  */
  ChessBoard::AGENT_SACAZ_MOE_MLP,
    /*
       [2026-09 dev-dqnmcts-moetb] DQN+MCTS (MoE+TB 专家) 排在最后: 它也是
       "3 x 146 MB 量级"的那一组 (主干 + 头), 放在大的那一组之后读启动日志最清楚。
    */
    ChessBoard::AGENT_DQNMCTS_MOE
};

/*
 * weightFilesOf - 这个 agent 的 saveModel(prefix) 到底会写出哪些文件。
 *
 * 为什么要有它: "前缀"和"真实文件名"的关系原来散在三处
 *   (a) 启动扫描权重的那张表, (b) defaultWeightPath(), (c) 各 agent 的 saveModel)。
 * 三份知识一旦漂移就是**静默失效**: PPO+MCTS 的扫描表探测的是裸的
 * `weights/ppomcts_agent.dat`, 而它写出的是 `..._actor` / `..._critic` ——
 * 于是那 279 MB x 2 的权重从来没被载入过, 界面上一句报错都没有。
 * 现在只有这一个函数知道命名规则, 启动扫描与自检面板都用它。
 */
std::vector<std::string> weightFilesOf(ChessBoard::AgentType type)
{
    const std::string p = ChessBoard::defaultWeightPath(type);
    if (p.empty()) {
        return std::vector<std::string>();      /* 纯搜索 agent: 没有权重可存 */
    }
    switch (type) {
    /* 一个模型两个文件: actor + critic (PPO 系的两个骨干都是这样) */
    case ChessBoard::AGENT_PPOMCTS:
    case ChessBoard::AGENT_PPOMCTS_MLP:
    /* conv 骨干那一支同样是 <prefix>_actor / <prefix>_critic (前缀不同) */
    case ChessBoard::AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 新骨干: PPO 家族的同一套两文件命名 (<prefix>_actor / _critic) */
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE: PPO 家族的同一套两文件命名 */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同样是 <prefix>_actor / _critic */
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-12] 循环深度 (seq-loop): 同样是 PPO 家族的两文件命名 */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同样两个文件 (<prefix>_actor / _critic) */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
    /*
       [2026-11 O17] 共享 trunk: **仍然是两个文件** (界面的元数据表与
       `test_gui_seq_wiring` [8] 都钉住"PPO 家族 = 2 个文件"), 但布局不同:
         `_actor`  = [骨干 | 策略头]     (骨干只此一份)
         `_critic` = [价值头]            (不再有骨干)
       两个文件都走 `Net` 的既有格式 ⇒ 损坏/截断/跨骨干载入的拒绝逻辑一行都不用重写。
    */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-11] MLP 专家 + 思维链: 同样是 <prefix>_actor / _critic (与 mlp 那一支一致) */
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同样两个文件 (布局与 mlp 一致, 只是前缀不同) */
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 同样两个文件 (布局与基座一致, 前缀不同) */
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
        return { p + "_actor", p + "_critic" };
    /* 一个模型三个文件: actor + 双 critic */
    case ChessBoard::AGENT_SACAZ:
    case ChessBoard::AGENT_SACAZ_MOE:
    case ChessBoard::AGENT_SACAZ_MOE_MLP:
    case ChessBoard::AGENT_SACAZ_OLD:
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
        return { p + "_actor", p + "_q1", p + "_q2" };
    /* 一个模型三个文件: 主干 + V 头 + A 头 */
    case ChessBoard::AGENT_DQNAB:
        return { p + "_trunk", p + "_v", p + "_a" };
    /*
       一个模型三个文件: 主干 + Q 头 + 第二个 Q 头 (twinCritic 用)。
       ⚠ 第二个头**无条件写**: 文件个数与名字不许依赖运行时开关 —— 否则载入方
       就得猜"这一次有没有 _q2", 而猜错的表现是"载入失败"或者更坏: 半载入。
       (类里 `twinCritic` 默认关, 但头照样存在, 打开时立刻生效。)
       ⚠ 两个家族的 `_trunk` 同名 —— 所以前缀必须不同 (见 TMP_WEIGHTS_DQNMCTS_MOE
       与 defaultWeightPath() 的说明)。
    */
    case ChessBoard::AGENT_DQNMCTS_MOE:
        return { p + "_trunk", p + "_q", p + "_q2" };
    /* 单文件 */
    default:
        return { p };
    }
}

