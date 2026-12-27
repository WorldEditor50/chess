#ifndef CHESSBOARD_H
#define CHESSBOARD_H

#include <QWidget>
#include <QPaintEvent>
#include <QPainter>
#include <QMouseEvent>
#include <QMessageBox>
#include <QTimer>
#include <QElapsedTimer>
#include <QMutex>
#include <QWaitCondition>
#include <QVector>
#include <QString>
#include <thread>
#include <mutex>
#include <atomic>
#include <condition_variable>   /* 后台训练的 pause/resume (P0-b) */
#include <functional>   /* finishDecision 的"决策回调"参数 (P0-a 对弈模式) */
#include <vector>
#include <map>
#include <fstream>
#include "chess.h"
/*
   行为克隆的口径层 (RL::BCSample): 对局中克隆要把样本缓冲起来, 所以这个类型要在
   头文件里可见。它只依赖 rl/tensor.hpp (本工程本来就到处都在用它), 不引入 Qt、
   也不引入任何 agent 头 —— 所以放在这里不会把 chessboard.h 变重。
*/
#include "rl/bc.h"
#include "gamedb.h"
#include "abagent.h"
#include "mcts.h"
#include "pgagent.h"
#include "dqnagent.h"
#include "ppomcts_agent.h"
#include "dqnmcts_agent.h"
#include "evagent.h"
#include "sacazagent.h"
#include "dqnabagent.h"
#include "dqnmctsmoetbagent.h"

/*
   [2026-10] 实时路由探针 (界面呼吸灯) 的**前向声明**。
   为什么不在本头文件包含 `rl/sparse_moe.hpp`: 那个头很重 (transformer / expert / net
   都在里面), 而这里只需要一个**指针**成员 (`m_liveMoeProbe`) —— 与下面几个 agent 类的
   "只前置声明"是同一个做法 (它们也把 sparse_moe.hpp 留给自己的 .cpp)。
   探针的完整定义只在 chessboard.cpp 里需要 (那边读它的原子快照)。
*/
namespace RL {
class MoERouteProbe;
}

/*
   [2026-11 结构优化 · 阶段 0.5] 混合对手池的条目类型 —— 同样只**前置声明**:
   `bgMatchGameSeries` 的签名里只是 `const std::vector<Entry>&`, 而池子的权重与
   采样 (rl/mixed_opponents.hpp) 只在 chessboard.cpp 里需要。与上面 MoERouteProbe /
   下面几个 agent 类是同一个做法: 头文件不把实现拖进来。
*/
namespace RL {
namespace MixedPool {
struct Entry;
}
}

/*
   AGENT_SACAZ_OLD 的实例类型。这里只**前置声明**就够了 (成员是指针, 上报损失是个模板),
   真正的定义在 src/sacazlegacyagent.cpp 里 —— 头文件不必把那份实现拖进来。
   [2026-09] 它不再是 SACAZAgent 的派生类, 所以不能拿 SACAZAgent* 存它 (那是编译错误,
   刻意如此: 两个类现在是**独立实现**)。见 sacazlegacyagent.h。
*/
class SACAZLegacyAgent;

/*
   AGENT_SACAZ_MOE 的实例类型。**[2026-09 独立类拆分]** 它原来也是 SACAZAgent
   (只是构造时传 `Backbone::SparseMoeTb`), 现在 TB 专家那一支是**自己的类**
   `SACAZMoETbAgent` (src/sacazmoetbagent.h/.cpp) —— 与 SACAZAgent / SACAZMoEMlpAgent
   互不继承, 改一个文件碰不到另一个。这里同样只前置声明 (成员是指针)。
*/
class SACAZMoETbAgent;
/* [2026-09 独立类] AGENT_SACAZ_MOE_MLP 的实例类型 (稀疏 MoE + MLP 专家) */
class SACAZMoEMlpAgent;

class ChessBoard : public QWidget
{
    Q_OBJECT
public:
    enum State {
        STATE_IDEL = 0,      /* 等待玩家走棋 */
        STATE_THINKING,      /* AI正在后台思考 */
        STATE_TERMINATE      /* 游戏结束 */
    };

    /* AI Agent type identifiers */
    enum AgentType {
        AGENT_ALPHABETA = 0,    /* Alpha-Beta Pruning (ABAgent) */
        AGENT_MCTS,              /* Monte Carlo Tree Search */
        AGENT_PG,                /* Policy Gradient (PGEagent) */
        AGENT_DQN,               /* Deep Q-Network (DQNAgent) */
        /*
           PPO + MCTS AlphaZero-style (PPOMCTSAgent)。
           [2026-10] 骨干 = **序列 Transformer 专家** (SeqExperts, 见 chessboard.cpp 的
           PPOMCTS_BACKBONE), 权重前缀 weights/ppomcts_seq_agent.dat;
           [2026-10 第二轮] **位置编码 = 可学 2D** (PPOMCTS_POS_MODE = "2d"),
           模拟预算 1600 (与 AGENT_PPOMCTS_MLP 对齐)。实测与依据见
           chinesechess/docs/seq_transformer_encoding_eval_2026_10.md。
        */
        AGENT_PPOMCTS,
        AGENT_DQNMCTS,           /* DQN + MCTS (DQNMCTSAgent) */
        AGENT_EVAB,              /* EVAB: 学会评估的 Alpha-Beta (EVABAgent) */
        AGENT_SACAZ,             /* SAC + MCTS + AlphaZero (SACAZAgent) */
        /*
           SAC + MCTS + AlphaZero, 但骨干换成**稀疏路由 MoE + TransformerBlock
           专家** (E=4, top-1): 参数量 ~4 个 TB 专家, 算力只算 1 个。
           代价实测 ~10.9 ms/模拟 (MLP 骨干 0.07 ms/模拟), 所以模拟次数要小得多
           (见 SACAZ_MOE_SIMS), 一次走子约 175 ms。
        */
        AGENT_SACAZ_MOE,
        /*
           DQN+AB: **把 Alpha-Beta 当成 DQN 的 planning head**。
           网络 (稀疏 MoE + TB 专家骨干 + Dueling 双头: V + A) 学 Q(s,a); AB 用它排序、
           用它当叶子; TD 目标来自"从 s' 展开若干层后的值"。搜索与训练细节见
           src/dqnabagent.h 顶部的长注释。
        */
        AGENT_DQNAB,
        /*
           PPO+MCTS+AlphaZero 的**另一个骨干**: 稀疏 MoE + **MLP 专家** (E=8 top-2),
           也就是 2026-09 那次改版之前的配置 (当时它是唯一骨干, 见 rl/ppo.h 顶部)。
           与 AGENT_PPOMCTS (2026-10 起 = **序列 Transformer 专家**, E=4 top-1) 的关系:
             * **算法、搜索、训练、自检是同一份代码** (同一个 PPOMCTSAgent 类, 只是
               构造时传的 Backbone 不同) —— 与 AGENT_SACAZ / AGENT_SACAZ_MOE 同一种
               做法, 所以两者能在界面上直接对弈比较, 而不是两份会漂移的实现;
             * 差别只在骨干: MlpExpert 便宜 ~17x/模拟 (seq 实测 3.71 ms/模拟)、容量小
               (2.15 M vs seq 的 1.0 M actor 参数), 所以同一时间预算下它能跑更多模拟
               —— 但 [2026-10 第二轮] 两支的模拟预算已按用户口径**对齐**
               (`PPO_MLP_SIMS = PPO_SIMS = 1600`), 于是"哪个骨干更强"在界面口径下
               可以回答, 而不是在比搜索预算;
             * **权重文件不同** (weights/ppomcts_mlp_agent.dat): 两种骨干参数量不同,
               权重格式的结构指纹也保证交叉载入当场失败, 不会静默串权重。
           **必须追加在枚举末尾**: 这些值会经 GUI 下拉框的 userData 传出去
           (见 mainwindow.cpp 的 kAgents), 插在中间会静默改变既有 agent 的编号。
        */
        AGENT_PPOMCTS_MLP,
        /*
           SAC+MCTS+AlphaZero 的**行为还原版**: 复现提交 59e5233 的那一支。
           它是一个**独立的 C++ 类** SACAZLegacyAgent (src/sacazlegacyagent.h/.cpp),
           不是同一个类里的运行时开关 —— 用户口径 (2026-09): "用不同的 C++ 类把新旧
           SAC agent 区分开"。
           [2026-09 后续] 它**不再继承** SACAZAgent (那是它 2026-09 之前的样子):
           用户口径是"以后任何对 SACAZAgent 的默认值或实现改动都不可能渗进还原版",
           所以这一支自带一份 SAC 实现 —— 见 sacazlegacyagent.h 的头注释 (那里有一张
           口径表 + 一条"不许再继承回去"的 static_assert), 代价是共享算法上的修复要
           **刻意**决定要不要同步过来。与 AGENT_SACAZ 的关系:
             * **两份独立实现** (代码是刻意的 1:1 拷贝 + 59e5233 的口径): 那边改默认值
               或改行为, 这边**不会跟着变** (这正是要的效果);
             * 口径按 `git show 59e5233:src/sacazagent.cpp` 逐项核对过: 目标熵 0.98 /
               alpha 学习率 1e-3 / critic 目标**不钳位且纯 MSE** / 叶子估值走**全量** /
               没有"从自己的搜索学一次" / 目标网 tau=1e-3 每 64 步。完整表见
               sacazlegacyagent.h 的头注释;
             * **不含奖励塑形、不含任何 critic 值域约束** (用户 2026-09 追加口径):
               连成员都没有, 任何 flag 都打不开;
             * **权重文件独立** (`weights/sacaz_old_agent_*`): 两者参数结构完全相同
               (都是 iFcLayer 的 w/b), 结构指纹挡不住串权重; 而训练口径不同 ⇒ 共用
               前缀会让两边**静默**互相覆盖 (用户口径: 新旧权重必须用不同名字)。
           **必须追加在枚举末尾**: 这些值会经 GUI 下拉框的 userData 传出去
           (见 mainwindow.cpp 的 kAgents), 插在中间会静默改变既有 agent 的编号。
        */
        AGENT_SACAZ_OLD,
        /*
           ---- 59e5233 行为还原版的**另一个骨干**: 稀疏 MoE + TransformerBlock 专家 ----
           与 AGENT_SACAZ_OLD 的关系 = AGENT_SACAZ_MOE 与 AGENT_SACAZ 的关系:
           **同一个类 (SACAZLegacyAgent)、同一套 59e5233 口径**, 只有构造时传的
           Backbone 不同 (Mlp -> SparseMoeTb)。用途是在**同一个还原口径**下量"骨干换
           TB 专家值多少", 而不是让骨干与口径两个变量混在一次对比里。
             * 口径仍然全部硬编码在那个类里 (目标熵 0.98 / alpha 学习率 1e-3 /
               critic 目标不夹 + 纯 MSE / 叶子估值全量 / 目标网 tau=1e-3 每 64 步);
               本类型**不引入任何新开关** —— 它只是同一个类的另一个骨干;
             * 算力贵得多 (一个 TB 专家前向实测 ~3.2 ms, MLP 骨干 0.07 ms/模拟),
               所以模拟次数按 AGENT_SACAZ_MOE 那一档给 (SACAZ_MOE_SIMS = 16,
               后台训练 BG_TRAIN_SACAZ_MOE_SIMS = 64);
             * **权重文件独立** (`weights/sacaz_old_moe_agent_*`): 前缀与
               AGENT_SACAZ_OLD 的不同 —— 两者的参数量差不多 (都是 iFcLayer 的 w/b),
               命名上分开才不用靠猜"这是哪一支的权重"。
           **必须追加在枚举末尾**: 这些值会经 GUI 下拉框的 userData 传出去
           (见 mainwindow.cpp 的 kAgents), 插在中间会静默改变既有 agent 的编号。
        */
        AGENT_SACAZ_OLD_MOE,
        /*
           ================================================================
           ---- Alpha-Beta 的三档弱等级 (2026-09, 用户口径: "1 到 3 level 加进下拉框") ----
           ================================================================
           AGENT_ALPHABETA 是同一个搜索、深度 AB_DEPTH(=4)。这三档**只是深度不同**:
               AGENT_AB_L1 -> 深度 1
               AGENT_AB_L2 -> 深度 2
               AGENT_AB_L3 -> 深度 3
           【实测 2026-09 · `test_ab benchmark` · 本机 · 初始局面】每步 0 / 3 / 34 ms
           (对照: 深度 4 = 90 ms, 深度 5 = 1920 ms)。

           用途: **当陪练与标尺**。它们是"棋力可调、且完全不随训练漂移"的对手 ——
           既要跟它下 (对弈), 也要拿它当"模型有没有变强"的参照。

           ⚠ **它们没有任何可训练的权重**: 叶子价值全部来自 Chess::evaluate()
           (材质 + 子力位置表, 常量写死在 chess.cpp), 所以:
             * exploreAndTrain() 走 AgentBase 的默认空实现 (aiagent.h:108),
               即"轮到它走"时**不会**训练, 也不可能被训练;
             * getLastTrainLoss() 恒为 NaN -> 损失曲线上没有它的点 (这是正确行为,
               不是"训练没跑起来"); selfCheckReport 里写明了这一句;
             * 与它下棋时, 学习型 agent 默认学的仍然是**它自己滚出来的经验** ——
               [P1, 2026-09 更新] 现在可以打开"对手入训"(setOpponentInRolloutEnabled):
               探索里轮到对手的手会去问**真实对手**(AB 就是 AB 的搜索), 于是它的棋
               参与了数据生成。默认关闭 (理由见那一段说明); 打开后对手的着法**只推进
               局面、不记成学习方的样本** (那是"off-policy 冒充 on-policy", 见 aiagent.h
               的 OpponentPolicy)。
           这一条不是可以靠"多跑几轮"绕过的: 本工程对"纯搜索 agent"的口径一直是
           "有棋力、没有学习" (见 aiagent.h 的 hasLearningReward / AB 的自检报告)。

           **必须追加在枚举末尾**: 同上面几条 —— 值会经 GUI 下拉框的 userData 传出去。
           **不要**把它们插到 AGENT_ALPHABETA 旁边去"排得好看"。
        */
        AGENT_AB_L1,
        AGENT_AB_L2,
        AGENT_AB_L3,
        /*
           SAC + MCTS + AlphaZero, 骨干换成**稀疏路由 MoE + MLP 专家** (E=8, top-2)。
           [2026-09 独立类拆分] 它是**独立类** `SACAZMoEMlpAgent`
           (src/sacazmoemlpagent.h/.cpp) —— 与另外两支 SAC 互不继承:
             * AGENT_SACAZ          纯 MLP                        (SACAZAgent)
             * AGENT_SACAZ_MOE      稀疏 MoE(E=4,top-1) + TB 专家  (SACAZMoETbAgent)
             * AGENT_SACAZ_MOE_MLP  稀疏 MoE(E=8,top-2) + MLP 专家 (SACAZMoEMlpAgent)
           为什么给它一个界面入口: 那一支以前**只能在 bench 里跑到** (它是
           `Backbone::SparseMoeMlp` 的取值), 而拆分之后"一个骨干 = 一个类",
           把它接进下拉框才谈得上"两支独立类都在产品路径上"。
           代价实测**比 TB 那一支便宜得多**: 共享骨干口径下 2.90 M 参数、~2.9 ms/模拟
           (TB 是 57.6 M / ~5.4 ms/模拟), 所以模拟次数按 SACAZ_MOE_MLP_SIMS 给。
           **权重文件独立** (weights/sacaz_moe_mlp_agent*): 三支结构指纹不同,
           交叉载入当场失败, 不会静默串权重。
           **追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_SACAZ_MOE_MLP,
        /*
           ================================================================
           DQN+MCTS, 但骨干换成**稀疏路由 MoE + TransformerBlock 专家** ——
           也就是"SAC 那条线上已经被实测过的优化"搬进 DQN+MCTS 的这一支。
           ================================================================
           它是一个**独立类** `DQNMCTSMOETbAgent`
           (src/dqnmctsmoetbagent.h/.cpp), 与 `DQNMCTSAgent` (AGENT_DQNMCTS)
           **互不继承、互不包含** —— 旧的那一支、以及它的权重文件
           `weights/dqnmcts_agent.dat`, 一位不动。
           **不要**把它当成 `AGENT_DQNMCTS` 的"另一个开关": "改这一支不许碰那一支"
           这件事在枚举这一层就要能读出来 (两个类型 = 两个类 = 两个文件)。

           搬过来的东西 (逐条出处见 dqnmctsmoetbagent.h 的头注释):
             * 骨干: 稀疏 MoE E=4 / top-1, 专家 = TransformerBlock<15, 315, HonorHeads=true>
               (同一个专家前向的实测口径与 SACAZMoETbAgent 的 TB 那一支逐字相同);
             * 表示: 规范视角 14 子力平面 + 3 个规则上下文标量 ⇒ STATE_DIM = 1263
               (旧类是 90 维, 而且没有走子方通道);
             * 搜索: PUCT + 先验, 且 Q 的符号按 **negamax** 取负 (旧类的 getUCB1 漏了
               这个负号 —— "评估越准错得越狠", 见 chinesechess/docs/session_2026_09_sac.md);
             * 学习: Double DQN / clampTarget + Huber / 多 epoch 回放 / 梯度累积;
             * 终局: 搜索叶子与训练目标同走一个 `terminalReward` 出口 (旧类的
               evaluateLeaf 用 `isGameOver()`, 将杀/困毙/重复/限着一概不算终局);
             * 外部终局通道 (`AgentBase::notifyGameResult`), 所以它要在人机对弈的
               终局广播名单里 (见 chessboard.cpp 的 notifyHumanGameEnd);
             * 只读自检面板 (骨干指纹 / 表示 / 搜索 / 学习 / 终局通道的读数)。

           **权重文件独立**: 前缀 `weights/dqnmcts_moe_agent`, 两个文件
           (`_trunk` + `_q`) —— 与旧类的**单文件** `weights/dqnmcts_agent.dat`
           刻意不同。两者参数量与结构都不同 (交叉载入会当场失败), 但命名上必须能回答
           "这是哪一支的权重": 共用前缀 = 后训练的那一支静默覆盖另一支。

           **必须追加在枚举末尾**: 这些值会经 GUI 下拉框的 userData 传出去
           (见 mainwindow.cpp 的 kAgents), 插在中间会静默改变既有 agent 的编号。
           同理, **不要**把它插到 AGENT_DQNMCTS 旁边去"排得好看" ——
           下拉框里的位置由 mainwindow.cpp 的 kAgents 决定, 与枚举值无关。
        */
        AGENT_DQNMCTS_MOE,
        /*
           ================================================================
           PPO+MCTS+AlphaZero 的**第三个骨干**: **无 MoE 的深 ConvResNet**
           (`Backbone::ConvDense`, 独立类 `PPOMCTSConvAgent`) —— 界面类型 AGENT_PPOMCTS_CONV。
           ================================================================
           [2026-10-17 用户口径] 这个槽位原来跑的是"稀疏 MoE + conv2d+ResNet 专家
           (ConvExperts, E=4 top-1)", 现在换成**单独类 + 无 MoE + 加深**:
           用户口径 "使用单独类实现 PPO + MCTS + ConvResNet agent, 不使用 MOE,
           ConvResNet 加深网络, 代替 chess 程序现有 ConvResNetExpert 对应的 agent"。
           搜索/训练/自检仍然复用 `PPOMCTSAgent` 一份代码 (新类是它的派生类), 所以三支
           依然能在界面上直接对弈比较, 而不是三份会漂移的实现。
             * 骨干把状态**当成图像**看: 19 通道 x 10 行 x 9 列 + 4 个坐标/区域通道,
               3x3 卷积 + **6 个残差块** (MoE 版是 4) + 1x1 头 (见 src/rl/conv_resnet.hpp);
             * **没有门控/专家集合/负载均衡/辅助损失** —— 一份主干就是全部容量;
               依据见 `chinesechess/docs/conv_resnet_moe_analysis.md` §0.b/§0.c 的实测;
             * 坐标/区域通道是**运行时开关** (`PPOMCTSConvAgent::CONV_COORD_PLANES` /
               构造参数 `coordPlanes`), 供消融 (23 vs 19 通道);
             * **权重前缀更换** (`weights/ppomcts_conv_dense_agent.dat`): 新结构少 3 份专家
               与门控, 参数总量与写序都变了 —— 与 MoE 版共用前缀等于给"载错权重"留门;
             * MoE 版**没有删**: `Backbone::ConvExperts` 仍在, bench/train 工具与
               `chinesechess/docs/conv_resnet_agent_2026_10.md` 的读数仍靠它对照。
           ⚠ 这一支**没有位置编码旋钮** (`setExpertPosMode` 对 conv 骨干返回 false,
             只有 seq 骨干有 1d/2d/rope), 所以它的构造点**刻意不调** applyPpomctsPosMode。
           **必须追加在枚举末尾**: 这些值会经 GUI 下拉框的 userData 传出去
           (见 mainwindow.cpp 的 kAgents), 插在中间会静默改变既有 agent 的编号。
        */
        AGENT_PPOMCTS_CONV,
        /*
           ================================================================
           [2026-10 第四轮] **混合对手池 (B 方混合 agent)** —— 界面上的"虚拟 agent"
           ================================================================
           用户口径: "增加 B 方混合 agent"。

           它不是一支真网: 被选中的那一方**每一局**从池子里抽一个真 agent 来下这一局
           (MCTS 占 50%, AB-L1/L2/L3/L4 各 12.5%, 均匀分布采样, 抽中谁整局固定) ——
           池子的权重与采样在 `src/rl/mixed_opponents.hpp` 里**唯一定义**, 与
           **训练**侧的陪练池 (PPOMCTSAgent 的"训练对手池") 同源, 所以"训练时的对手
           分布"与"对局时的对手分布"不会漂开。

           两处必须一起读的口径:
             * 比分**按对手分组报** (MatchStats::poolStats + 报告里那一行): 一场对局里
               每局换对手时, 总分是"对一堆不同强度对手的混合比分", 单独看它归因不了;
             * 它能放在 **A 或 B 任一侧** (下拉框里两边都能选), 但"混合对手"只在
               **对局**里生效 —— 它没有权重、不参与训练、也没有自检报告 (自检面板
               只报池子的构成与逐对手局数)。
           ================================================================
        */
        AGENT_MIXED_POOL,
        /*
           ================================================================
           [2026-10 第五轮 用户口径] **PPO+MCTS (+AlphaZero) 的第六种骨干**:
           序列 Transformer **提特征** -> 全局摘要适配 -> 稀疏 MoE(MLP 专家)。
           ================================================================
           用户: "整理以上方法实现新的 agent, 实现全新的 Transformer 适配方案, MLP 专家也
           同样适配优化"。它复用 `PPOMCTSAgent` 一份代码 (与 AGENT_PPOMCTS /
           AGENT_PPOMCTS_MLP 同一种做法), 差别只在构造时传的
           `Backbone::SeqThenMlpExperts`:
             * seq trunk (`PPOSeqExpert`, 90 token x 19 维) 只做**特征提取**;
             * `SeqSummaryAdapter` (本轮的"新适配方案"): 逐平面均值/最大值 (38 维) 经
               小投影变成逐平面偏置, 广播回每个格子 —— token 特征里因此混入了
               **少量全局摘要**, router 与 MLP 专家都吃得到 (见 rl/seq_adapter.hpp);
             * 稀疏 MoE `SparseMoE<MlpExpert, 8, 2>`: **MLP 专家也做了适配** —— 它们
               吃到的是"带摘要的 token 特征", 隐层宽度由 expertHidden 独立控制,
               trunk 的 token 宽度由 seqTokDim 独立控制 (不再共用一个数)。
           代价 (估算, 依据同机实测的 seq 骨干): 每模拟 ~3.7-4.0 ms (MLP 骨干 ~0.22 ms),
           所以模拟预算与另外两支 PPO 对齐 (`PPO_SIMS = 1600`), 一手约 6 s。
           权重前缀独立 (`weights/ppomcts_seqmlp_agent.dat`): 层类型指纹与参数量都与
           其它骨干不同, 交叉载入会被 `Net::load` 明确拒绝。
           **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_SEQMLP,
        /*
           ================================================================
           [2026-10 第五轮 用户口径] **PPO+MCTS 的第七种骨干 / token 级 MoE**:
           序列 Transformer 的每个 block 里, 共享 FFN 换成"每格各自 top-k 路由"的
           E 个小 FFN (`chinesechess/docs/token_moe_design.md`, 实现 `rl/token_moe.hpp`)。
           ================================================================
           用户: "按设计实现新的 agent"。与 AGENT_PPOMCTS_SEQMLP 的差别**只有路由粒度**:
             * seq-mlp : 整局面 1710 维向量在 MoE 里选**一次** top-k 专家;
             * tok-moe : **每个 token (每格)** 在 block 的 FFN 里各自选 top-k 小专家。
           于是 router 天然吃到"token 隐表示 + 少量全局摘要" —— trunk 内部的注意力已经把
           全局信息混进每个 token, **不再需要额外摘要层** (这也是与上一支的关键区别)。
           默认形态 E=4 / K=1 / 只换最后一层 block 的 FFN / loss-free 偏置均衡开 /
           辅助损失 0: 算力 ≈ 共享 FFN, 参数 ×E (最后一层 ~3 倍参数, 见设计文档 §5)。
           权重前缀独立 (`weights/ppomcts_tokmoe_agent.dat`): 层类型指纹、参数量与
           写序全都不同, 交叉载入会被 `Net::load` 明确拒绝。
           **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_TOKMOE,
        /*
           ================================================================
           [2026-10 第五轮 · 下一步实验] **PPO+MCTS 的第八种骨干 / 无路由对照臂**:
           序列 Transformer(**单 trunk**) + **共享 FFN** —— 没有任何棋盘级、
           也没有任何每格路由 (`Backbone::SeqPlain`, 见 rl/ppo.h)。
           ================================================================
           它进界面的理由**不是"更可能赢"**, 而是**它是其余序列骨干的唯一干净对照**:
           用户看下拉框时, 需要能把"路由"与"不路由"在同一套搜索/训练/评估下对打 ——
           这正是 `chinesechess/docs/token_moe_agent_2026_10.md` §6.5 做的事(读数: 与 tok-moe 的留出
           CE 只差 0.031 nats、200 局头对头 52.8%、材料差 CI 跨 0 ⇒ 路由没换来棋力,
           却要多付 4 倍 FFN 参数)。
           代价: 每模拟与 seq 同档 (~2.1 ms, 实测 415 ms/步 @200 sims), 所以模拟预算
           用 `PPO_SIMS = 1600` (与 seq / seqmlp 对齐)。
           权重前缀独立 (`weights/ppomcts_seqplain_agent.dat`): 参数量与其它序列骨干都
           不同(727,735 vs 802,491 vs 1,009,772), 交叉载入会被 `Net::load` 明确拒绝。
           **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_SEQPLAIN,
        /*
           ================================================================
           [2026-11 O17 用户口径] **PPO+MCTS 的第九种骨干 / actor-critic 共享 trunk**:
           与 `AGENT_PPOMCTS_TOKMOE` **同一个骨干** (token 级 MoE), 唯一差别是
           "头怎么接" —— 它把 actor 与 critic 的骨干**合并成一份**
           (`Backbone::SeqTokenMoeShared`, 实现是新类 `RL::SharedTrunkNet`)。
           ================================================================
           用户: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk, 然后接入完整的思维链"。

           为什么值得单独占一个枚举 (而不是"改一行常量"):
             * 它对**四件事**同时改了口径 —— 每模拟的骨干前向次数 (2 -> 1)、参数量
               (约 1/2)、优化器的更新次数 (骨干只更新一次)、权重文件布局
               (`_critic` 里不再有骨干)。任何一条都不是"改一个数";
             * 与 tok-moe 构成**单变量对照**: 同一骨干、同一搜索、同一预算, 只换"共享
               与否"。要回答的问题很具体 —— 那份共享的 trunk 到底是"省一半算力"还是
               "把两种目标搅在一起"。

           权重前缀独立 (`weights/ppomcts_tokmoe_shared_agent.dat`): 参数量比 tok-moe
           少一份骨干、`_critic` 文件里只有价值头, 所以两边交叉载入都会被
           `Net::load` 明确拒绝 (参数量/形状指纹守卫)。

           思维链: 这一支**默认开着完整思维链档位** (C1 PV / C2 复核 / C3 候选带宽 /
           C6 决策说明), 与 tok-moe 同一条口径 —— 见 `applyCotProfile`。
           而且因为它"一次前向同时给出策略与价值", 档位与"单次前向"不冲突
           (搜索的 `fuseLeafEval` 复用同一个 h)。

           **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_TOKMOE_SHARED,
        /*
           ================================================================
           [2026-11 用户口径] **PPO+MCTS 的第十种骨干 / MLP 专家 + 第一档思维链**
           骨干与现役 `AGENT_PPOMCTS_MLP` **完全相同**（`Backbone::MlpExperts`，E=8 top-2），
           唯一差别是**默认打开第一档思维链档位**（C1 PV / C2 定招后复核 / C3 候选带宽 /
           C6 决策说明，见 `ChessBoard::applyCotProfile`）。
           ================================================================
           为什么不直接给 `AGENT_PPOMCTS_MLP` 打开：那一支是本工程最常拿来做对照的
           **便宜骨干**（每模拟 ~0.22-0.39 ms），它的历史读数与"等预算对弈"口径必须
           保持可用。档位一开就多 ~37.5% 模拟（warm-up + 复核），那是**换了一个实验
           条件**，不能悄悄落在老 agent 上。
           模拟预算按"**总模拟数**与其它 PPO 骨干对齐"给（`PPO_MLP_COT_SIMS`），而不是
           把 1600 直接抄过来 —— 见那个常量处的算术。
           权重前缀独立（`weights/ppomcts_mlp_cot_agent.dat`）：结构与 mlp 那一支相同，
           但**口径不同**（开着档位），必须分开存，否则两边的读数会互相污染。
           **必须追加在枚举末尾**（同上面几条的理由）：值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_MLP_COT,
        /*
           ================================================================
           [2026-11 用户口径] **PPO+MCTS 的第十一种骨干 / MLP 专家 + 贪婪杀敌奖励**
           骨干与现役 `AGENT_PPOMCTS_MLP` **完全相同**（`Backbone::MlpExperts`，E=8 top-2），
           搜索/训练/存盘也是同一份实现（同一个类 `PPOMCTSAgent`）。唯一差别是**奖励口径**：
           见 `PPOMCTSAgent::greedyKill` 那一段，由 `ChessBoard::applyGreedyKillProfile`
           一处设置。
           ================================================================
           用户: "增加新的 PPO + MOE + MLP agent 实现贪婪杀敌策略, 强调多吃对方棋子优先,
                  弱化短期杀将能力"。

           四条机制（默认值即界面口径，算术见 `ChessBoard::KILL_*` 常量的注释，单位是
           `stone.h` 的 `Stone::value` —— 一方全部非将子力 = 3.5）:
             * 材质系数 0.1 -> **0.2**（車 0.10 / 兵 0.02，默认口径是 0.05 / 0.01）；
             * 每吃一个子再 **+0.03**（"多吃"按个数记账 ⇒ 車 0.13 / 兵 0.05）；
             * 终局 ±1 -> **±0.15**（"弱化短期杀将"：吃車 ≈ 0.87 个赢盘，
               吃車+吃馬 = 1.5 个赢盘）；
             * 势能 Φ 里的位置/将安全项权重 **1.0**（与默认口径**同一份 Φ**）;
             * 势能强度 **α = 2.0**（把稠密那部分放大一倍; α·Φ 仍是状态函数 ⇒ 不改最优策略）。
           材质/终局之比因此从默认的 0.35 抬到 **7.67（22 倍）** —— "吃子优先"在数字上成立。

           ---- [2026-11 调优] 位置权重为什么**必须**是 1.0 (第一版写错了) ----
           用户口径: "这个策略的目的是解决将奖励稠密化, 并且放大奖励信号"。
           第一版把位置权重设成 0 (想"弱化杀将"), 结果**把稠密化本身关掉了**:
           `Φ = tanh(材质差/2)` 在两次吃子之间是常数 ⇒ ΔΦ≡0 ⇒ 占九成的安静着法零信号。
           实测 (test/probe_kill_reward, 只走不吃子的着法逐手读 Φ):
               位置权重 0 → 安静着法 |ΔΦ|>1e-3 占 **0.0%**, |target|>0.1 占 **0.0%**
               位置权重 1 → 同上 **100.0%** / **53.9%**; 再加 α=2 → **83.3%**
           ⇒ 位置/空间/机动性/将安全是 Φ **唯一逐手变化**的来源, "稠密化"只能靠它;
             材质与终局天生都是稀疏的。完整读数与口径表见
             `chinesechess/docs/kill_reward_densification_2026_11.md`。

           ⚠ **奖励口径不影响推理**: 它不进网络、不进前向。同权重下贪婪支与 mlp 支
             `selectMove` **逐手相同** (probe_kill_reward [F] 实测 4/4) ⇒ "载入权重直接打
             MCTS-800"这种对照里两支的比分差只可能来自噪声/开局/先后手。要比出奖励口径的
             差别, 只有**训练**这一条路。
           ⚠ α 可以扫 (PBRS 不变性对任何 α 成立), 但目标幅值要留在安全区:
             α=2 时 max|target| = 0.87 (默认口径 0.46); α=3 会到 1.41 并进入工程实测过的
             "叶子价值越大越有害"剂量区 (agent_optimization_plan_2026_11.md §7) ——
             α=3 是**下一轮该用配对局验证的臂**, 不是现在就该写进默认值的数。

           ⚠ 这是一支**故意不追求棋力**的实验臂，不是"更强的 agent"。它存在的理由与
             工程里其它对照臂（seqplain / mlp-cot）一样：把"吃子驱动 vs 胜负驱动"这条轴
             单独拎出来，在**同一骨干、同一搜索、同一预算**下与 `AGENT_PPOMCTS_MLP`
             对打。所以它**不许**顺手改掉 mlp 那一支的默认口径（历史读数要可比）。

           ⚠ 模拟预算 = `PPO_MLP_SIMS`（= `PPO_SIMS`，与 mlp 同档）：骨干与搜索都没变，
             变的是奖励 ⇒ "等预算对弈"的前提成立，两支的比分差可以归因到奖励这一项。
             它**不拿**思维链档位（`cotProfileAppliesTo` 恒 false），否则又多一个变量。

           权重前缀独立（`weights/ppomcts_mlp_kill_agent.dat`）：结构与 mlp 那一支**逐位
           相同**，参数总量守卫挡不住交叉载入 ⇒ 前缀是唯一的分界线，必须分开存，
           否则两边的读数会互相污染（与 mlp-cot 同一条纪律）。

           **必须追加在枚举末尾**（同上面几条的理由）：值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_MLP_KILL,
        /*
           ================================================================
           [2026-11 用户口径] **PPO+MCTS 的第十二种骨干 / token-MoE + 稠密奖励口径**
           骨干与现役 `AGENT_PPOMCTS_TOKMOE` **完全相同**（`Backbone::SeqTokenMoe`，
           序列 Transformer + 每格 top-k 路由，E=4 top-1），搜索/训练/存盘同一份实现。
           唯一差别是**奖励口径**：与 `AGENT_PPOMCTS_MLP_KILL` 共用同一份 profile
           （材质 0.2 + 每子 0.03 / 终局 0.15 / 位置权重 1.0 / α=2 / 塑形衰减 2000 局），
           由 `ChessBoard` 的**注册表** `kDenseRewardRegs` 决定，见那里的说明。
           ================================================================
           用户: "将当前所有策略优化应用到所有带 transformer 的 agent"。

           为什么先只做这一支 (而不是一次加五支): 每加一个 agent 类型要动约 32 处接线
           (枚举/显示名/canExplore/奖励表/预算/构造工厂/两个决策入口/存读/自检/MoE 面板/
           终局回填/BC/价值探针/可训练/后台训练四件套/临时前缀/正式前缀/文件清单/
           主窗口三处/测试三张表)。**一次做五支 = 160 处**, 出错概率远高于收益。
           所以先把"口径"做成**按类型查表的注册表**(加一行即可), 再用这一支做完整样板;
           其余四支 (PPOMCTS / SEQMLP / SEQPLAIN / TOKMOE_SHARED) 的精确接线清单见
           chinesechess/docs/sparse_reward_optimization_plan_2026_11.md §11, 照本支复制即可。

           ⚠ 它是 token-MoE 骨干 ⇒ 每模拟比 MLP 那一支贵 ~1.15x, 所以模拟预算沿用
             `PPO_TOKMOE_SIMS`(1400) 而不是 mlp 的 1600 —— 与基座 `AGENT_PPOMCTS_TOKMOE`
             **同档**, 这样"它 vs 基座"才是等预算对照。
           ⚠ 权重前缀独立 (`weights/ppomcts_tokmoe_kill_agent.dat`): 参数量与基座相同,
             结构守卫挡不住交叉载入 ⇒ 前缀是唯一分界线 (与 mlp 那一对同一纪律)。
           **必须追加在枚举末尾** (值经 GUI 下拉框 userData 传出去)。
        */
        AGENT_PPOMCTS_TOKMOE_KILL,
        /*
           ================================================================
           [2026-12] **PPO+MCTS 的第十三种骨干 / 循环深度 (Loop Transformer)**
           与 `AGENT_PPOMCTS_SEQPLAIN` 同样只有一层 seq trunk, 但**每个 block 应用 loopK 次**
           (权重共享), 即 A2 臂: 1 块 × 2 次 = 与 2 块堆叠**同算力、半参数**。
           ================================================================
           用户口径: "按照方案实现 agent" + "接入 chess 程序"
           (方案与读数: chinesechess/docs/loop_transformer_agent_2026_12.md)。
           为什么值得一个界面槽位 (尽管 P2 gate 是 No-Go, 用户口径明确要求接入):
             * 它是唯一能回答"循环 vs 堆叠"的**界面口径**对照: 与 `AGENT_PPOMCTS` 同一套
               搜索/训练/评估, 只差骨干里的循环 (P1/P2 的读数见文档 §9.3/§9.4);
             * 结构 = `Backbone::SeqLoop` (1 块 × loopK=2, E=4 top-1 的棋盘级 MoE), 每模拟
               代价与 seq 那一支同档 (实测 213 ms/步 @200 sims) ⇒ 模拟预算 **PPO_SIMS**。
            ⚠ 权重格式带 `#LOOP:2` 自描述标记 (循环**不改参数量** ⇒ 结构指纹拦不住错配,
              载入侧对不上会**响亮失败**, 见 seq_transformer.hpp 的 read/failLoop);
              前缀独立 (`weights/ppomcts_seqloop_agent.dat`), 与 seq/seqplain 互不通用。
            ⚠ 它**不拿**思维链档位 (cotProfileAppliesTo 恒 false): 那一档是为了让 tok-moe/
              共享 trunk 的决策可读, 而这一支要回答的是"循环深度值不值" —— 加档位就多一个变量。
            **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_SEQLOOP,
        /*
           ================================================================
           [2026-12-18] **PPO+MCTS+MoE+ConvResNet+思维链** (界面类型 AGENT_PPOMCTS_CONV_MOE_COT)
           ================================================================
           用户口径: "增加 ppo + mcts + alphazero + moe + convres + cot agent 到 gui 程序"。
           它补上的是**当前界面缺的那一格**:
             * `AGENT_PPOMCTS_CONV` 是**无 MoE 的深 ConvResNet** (独立类 `PPOMCTSConvAgent`,
               `Backbone::ConvDense`) —— 它的 MoE 前身 (2026-10-17 之前那一支) 已从界面上撤掉;
             * 本支 = **有 MoE 的 conv2d+ResNet 专家** (`Backbone::ConvExperts`,
               `SparseMoE<ConvResNetExpert, 4, 1>`) **+ 实测档思维链** (`verifyPass`)。

           三条口径:
             1. **权重前缀沿用 `weights/ppomcts_conv_agent.dat`** —— 那份检查点就是 MoE 版
                conv 的 (1,291,884 参数), 与本支的骨干**逐位相同** ⇒ 界面一启动就能载入真权重
                (不是空网)。旧文档里"该前缀不再被读取"这句话因此作废: 它现在归本支。
             2. **思维链只加 C2 复核**（`cotProfileAppliesTo()` 把它列进去）—— 2026-12-18 的
                实测（80 局并账 34 胜 12 负 = 63.75%）支持"C2 复核在叶子值修好之后是正收益",
                C3 候选带保持关（实测档）。
             3. **模拟预算 = `PPO_SIMS`**（与 seq / seq-dense-conv 同档; MoE conv 专家比
                6 块 dense conv 便宜, 但为了与既有读数可比不单独调）。
            ⚠ **必须追加在枚举末尾** (同上面几条的理由): 值经 GUI 下拉框 userData 传出去。
        */
        AGENT_PPOMCTS_CONV_MOE_COT,
        /*
           ---- [2026-11 结构优化 · 阶段 0.3] 哨兵: **必须是最后一个, 永远不要给它赋值** ----

           为什么要有它: agent 类型在 5 处**必须同时登记** (kPpoVariants[] /
           kBgTrainableAgents[] / bgTrainRoundDispatch / decideOnEnvRawLocked /
           aiThinkRawLocked)。改造前漏一处是**静默**的 —— 那一支永远学不动、或静默
           回退 Alpha-Beta (本文件在 EVAB 上栽过一次)。本工程没有开 /W4, 所以编译器
           的"switch 未覆盖枚举值"诊断帮不上忙。

           有了它就能在 chessboard.cpp 里写一条 static_assert 钉住**当前的枚举个数**:
           新增一个 AgentType ⇒ 那条断言当场编译失败 ⇒ 作者被迫去看那 5 处并把这个
           数字 +1。这是本工程能做到的"把漏改变成编译错误"。
           ⚠ 它不是一个真 agent: 不要为它建实例 / 载权重 / 加进任何 switch 分支。
        */
        AGENT_COUNT
    };

public:
    explicit ChessBoard(QWidget *parent = nullptr);
    ~ChessBoard();

    /*
       [2026-10 移除] 这里原有 isReplayMode / loadReplayGame / replayPrev / replayNext /
       replayIndex / replayTotal / replayGameId —— 棋谱回放的功能面。
       删的理由见 mainwindow.h 里 private slots 顶部那段: 写入端从未接线
       (`GameDatabase::startGame/recordMove/endGame` 全仓零调用), 所以"选历史对局 ->
       逐步回放"这条链路**结构性不可达**; MainWindow 侧对应的 UI 与槽也一并删了。
       `GameDatabase` 与 chess_games.db 保留 (下面构造函数里那句 open 不动)。
    */

    /* Agent 选择 */
    void setAgentType(AgentType type);
    AgentType getAgentType() const { return m_agentType; }

    /*
     * ================================================================
     *  ---- 对弈模式 (P0-a, 2026-09, dev-selfplay) ----
     * ================================================================
     *
     * 为什么需要它 (用户提问: "对弈的 A/B 双方都是自己实现 (自对弈), 是否合理?"):
     * 在它之前, 界面上**没有** "这是训练还是评估" 这个概念 —— 每一手都会走
     * aiThinkForAgent -> preTrainThenDecide -> exploreAndTrain, 于是对弈总是"双方各自
     * 在学", 而"谁能赢"这件事因此**不可归因**: 得分变化既可能来自我方变强, 也可能来自
     * 对手(也在学)变弱。更糟的是"学"不止一条路径 (见下面 MatchMode 的说明) ——
     * 实测 (test_match [2.7c]) SAC+AZ 在关掉"探索+预训练"之后**仍然每手更新**。
     *
     * 三条语义 (由 perMoveLearningEnabled() / searchLearningEnabled() 统一给出):
     *
     *   MATCH_TRAIN   双方各自学习 —— **双方各自自对弈**, 不是互相学(对手的棋默认不进
     *                 训练数据 —— [P1] 现在可以打开"对手入训"让它进, 见
     *                 setOpponentInRolloutEnabled)。这是"训练对局"。
     *   MATCH_EVAL    **冻结对手, 只让一方学**: 谁被冻结是调用方的事 —— 对弈里
     *                 "A 方是待评估者、B 方是参照物", 所以只让 A 那一侧学。
     *                 这是"评估对局": 比分变化因此可以归因到 A 自己的变化上。
     *   MATCH_NO_LEARN 双方都不学, **两条学习路径都关掉** ⇒ "只对弈不学习"的纯对照。
     *                 这是唯一能让"这一场比分"直接可比的口径 (chinesechess/docs/agents_design.md
     *                 §10.3 第 7 条: 棋力结论只能来自"预训练 = 0"的对照)。
     *
     * ⚠ MATCH_EVAL / MATCH_NO_LEARN 都必须**同时**关掉两条学习路径, 否则"不学"是假的:
     *     ① preTrainThenDecide 的探索+预训练 (受界面"探索步数"控制);
     *     ② SAC+AZ 的 learnFromSearch (在 selectMove 里, **不受那个勾选框控制**,
     *        原来界面上根本关不掉它)。
     *   两条都由本模式统一管辖 —— 这正是 [2.7c] 实测出来的那个洞。
     *
     * ⚠ 本模式**只作用于对弈** (matchAgents)。人机对战那条路 (aiThink) 不受影响。
     * ⚠ 对局的**双方**用同一个模式 (不是每方一个开关): "评估对局"的定义是"A 学、B 冻结",
     *   把它做成两个独立开关会允许"A 学、B 也学"(= MATCH_TRAIN) 与"A 不学、B 也不学"
     *   (= MATCH_NO_LEARN) 这两种等价写法, 于是"模式"这个词就失去意义了。
     */
    enum MatchMode {
        MATCH_TRAIN = 0,      /* 双方各自学习 (默认; 与改动前的行为一致) */
        MATCH_EVAL,           /* 冻结对手, 只让 A 方学 */
        MATCH_NO_LEARN        /* 双方都不学 (只对弈) */
    };
    void setMatchMode(MatchMode m) { m_matchMode = m; }
    MatchMode getMatchMode() const { return m_matchMode; }
    /* 界面/报告用的名字 (同时是"这一场到底学不学"的唯一表述) */
    static QString matchModeName(MatchMode m);
    /* 这一场会不会发生在线学习 (用于对局报告与界面提示) */
    bool matchLearnsSomething() const;

    /* 启动加载: 异步加载数据库和AI模型权重 */
    void startupLoad();
    bool isStartupComplete() const { return m_startupComplete.load(); }

    /*
     * ---- Agent 对 Agent 对弈 ----
     *
     * A/B 是"两个参赛者", 不是红黑。中国象棋先手优势很大, 固定谁执红的话
     * 结果只是在测"谁执红", 所以 matchAgents 每局交换先后手, 胜负按参赛者统计。
     */
    struct MatchStats {
        QString agentA;
        QString agentB;
        int games = 0;              /* 实际打完的局数 (可能被中止) */
        int winA = 0;
        int winB = 0;
        int draws = 0;
        int plies = 0;              /* 总手数 */
        int agentErrors = 0;        /* agent 返回无效走法的次数 (用合法走法兜底) */
        long long totalThinkMs = 0; /* 累计思考时间 */
        long long maxThinkMs = 0;   /* 单步最长思考时间 */
        QString log;                /* 每局一行 */
        bool aborted = false;
        /*
           本场的对弈模式 (P0-a)。**必须有**: 比分本身不带前提, 而"这一场学不学"
           决定了它能不能被读成棋力结论。由 matchAgents 在开场时写进报告。
             modeName        : 模式名 (界面/报告显示)
             learnsSomething : 本场会不会发生在线学习 (用于那句"不能当棋力结论"的提示)
        */
        QString modeName;
        bool learnsSomething = true;
        /*
           ================================================================
           ---- "B 方到底冻住了什么" (P0-b 收尾) ----
           ================================================================
           必须在报告里出现, 而且必须**分情况**: "冻结"在这套代码里有三种强度, 读数
           完全不同, 而它们在比分行上长得一模一样:
             · frozenToSnapshot  : B 走的是**开场权重快照** (独立实例) ⇒ A 怎么学都
                                   影响不到 B, B 的权重逐字节不变。最强的口径;
             · 独立实例 (不同 agent 类型): B 与 A 本来就是两个对象 ⇒ A 的学习写不到
                                   B 身上 (但 B 自己那份权重仍是常驻实例);
             · 不可训练 (纯搜索 AB / MCTS): B 没有权重 ⇒ "冻结"平凡成立。
           frozenNote 是给报告看的**一句话** (由 matchAgents 填), 上面三个 bool 是
           给断言用的机器可读版本 —— 只有字符串的话, 测试就只能靠 contains 猜。
        */
        /*
           ================================================================
           [2026-10 第四轮] **混合对手池**的逐对手比分 (用户口径: "增加 B 方混合 agent")
           ================================================================
           为什么必须分组: 一场对局里如果每局换一个对手, 总比分就是"对一堆不同强度的
           混合比分", 单独看它**归因不了** (输了不知道输给谁) —— 所以这里把每一局的
           对手记下来, 赛后再按对手分组给出 胜/负/和。`poolGames` = 池子出场的局数。
           ================================================================
        */
        struct PoolStat {
            QString name;      /* "MCTS(800)" / "AB-L2" … */
            int games = 0;
            int wins = 0;      /* 池子那一方赢的局数 */
            int losses = 0;
            int draws = 0;
        };
        std::vector<PoolStat> poolStats;   /* 空 = 本场没有用池子 */
        int poolGames = 0;                 /* == Σ poolStats[*].games */
        /*
           ================================================================
           [2026-10-16 用户口径] 连败 -> 自动行为克隆的**本场记录**
           ================================================================
           用户口径: "在对弈训练中如果连续负5局就启用行为克隆模仿 ab agent-4 直到胜一局"。
           这两个数回答的是"本场到底触发过没有、触发时已经连败几局" —— 只靠日志行
           不够: 报告是用户事后唯一会翻的地方, 而"没有触发"与"触发了但已还原"在比分上
           长得一模一样。
        */
        int autoBcEngages = 0;        /* 本场自动启用的次数 (0 = 没触发) */
        int autoBcStreakAtEngage = 0; /* 第一次触发那一局的连败数 (阈值) */
        QString frozenNote;
        bool frozenToSnapshot = false;      /* 真的用了开场快照实例 */
        bool frozenAuditDone = false;       /* 做了逐字节审计 */
        bool frozenWeightsUnchanged = false;/* 审计结果: B 的权重逐字节不变 */
        /*
           B 方**实际**用快照实例走了多少手。
           为什么这条读数必须进报告: "建了快照实例"与"决策真的走了它"是两件事, 而后者
           才是"冻结"生效的地方。计数为 0 时上面那个 frozenToSnapshot 就是个空承诺。
        */
        int frozenDecisions = 0;
        /* 本场因为"模式"被跳过的后台训练轮数 (与冻结同源, 读数要一起看) */
        int bgRoundsSkippedByMode = 0;
        /*
           ================================================================
           [O1, 2026-09] 吃子行为 —— "该吃的时候吃了吗"（整场累计）
           ================================================================
           用户报的现象是"杀将棋有一定的效果, 但吃其他棋子又变得无动于衷"。这句话在界面上
           原来**没有任何读数**能回答: 奖励曲线不是合适的仪器 —— 实测 (见
           chinesechess/docs/capture_readings_2026_09.md) 单次吃一个車, 学习口径下只占纵轴 1.3 px
           (118 px 高的图), 换成引擎口径也只是 3.9 px, **而终局会从 26 px 缩到 8 px**:
           换口径是拆东墙补西墙, 不是修好。所以这件事只能靠**数字**回答, 就放在这里。

           口径 (与 rl/diag.h 的 isCaptureStep、bench_sac_learn 的"吃子行为"一节一致):
             * capAvail  : 轮到自己**且有**吃子着法可选的手数 (条件比例的分母);
             * capChosen : 真走了吃子着法的手数;
             * nextId != ID_NONE 就是吃子 (见 stone.h 的 Step 说明);
             * matGained : 吃到的材质**原值**, **不含将** (吃将必然是终局,
               value_jiang=1000 会把这一个数顶爆)。
           分母为 0 时 captureLine() 会说"无机会"而不是印 0.0% ——
           "一次机会都没遇到"与"有机会一次都没吃"是两件完全不同的事。
        */
        int capAvailA = 0, capChosenA = 0;
        int capAvailB = 0, capChosenB = 0;
        double matGainedA = 0.0, matGainedB = 0.0;
        QString summary() const;    /* 一行比分 */
        QString detail() const;     /* 比分 + 每局明细 + 耗时 */
        /* 一行"该吃的时候吃了吗" (A/B 各一个条件比例); 三处显示共用这一份格式化 */
        QString captureLine() const;
    };

    /* 让两个 agent 互相对弈 games 局 (每局交换先后手), 阻塞直到结束或被中止 */
    MatchStats matchAgents(AgentType typeA, AgentType typeB, int games);

    /*
       ========================================================================
        [2026-11 结构优化 · 阶段 0.5] matchAgents 的**每局循环**
       ========================================================================
        搬自 matchAgents 中间的 `for (int g = 0; g < games; ++g)` (247 行)。
        ⚠ setup 那 246 行**没有搬**: 里面挂着 4 个 RAII 守卫
          (FrozenGuard / PlayDivertGuard / AutoBcGuard / BgResumeGuard), 必须在
          matchAgents 的栈帧里析构 —— 搬进 helper 会当场释放, 冻结/改道/自动 BC 立刻失效。
        ⚠ 参数名与 setup 里的局部变量同名 ⇒ 循环体一个字符都没改。
        `RL::MixedPool::Entry` 在本头里只做**前置声明** (见文件上方), 完整定义
        (池子的权重与采样) 只在 chessboard.cpp 里需要。
       ========================================================================
    */
    void bgMatchGameSeries(int games, AgentType typeA, AgentType typeB, bool usePool,
                           const std::vector<RL::MixedPool::Entry> &pool, MatchStats &st);

    /*
     * ---- "自由走子"调试开关 (2026-09, 用户要求) ----
     *
     * 用途: 让**玩家能故意输给 AI** (送将 / 不应将 / 走出两将照面), 以便快速复现
     * "黑方赢了之后"那类终局相关的现象。
     *
     * 为什么需要它: `moveStone` 用 `Chess::isLegalMove` 统一校验, 而那条校验会剔除
     * "走后自家将被攻击"的着法 (含不应将、自杀、照面) —— 那是**正确的象棋规则**,
     * 所以玩家在规则之内**无法**快速送死。
     *
     * ⚠ 打开之后规则不再保护你: 可以自杀、可以不应将。**默认关闭**, 而且它是调试用,
     *   界面上带明确标注 —— 不要把它当成正常对局的一部分。
     */
    void setFreeMoveEnabled(bool on) { m_freeMove = on; }
    bool isFreeMoveEnabled() const { return m_freeMove; }

    /*
     * ---- 启动时"到底有没有载入模型"的一句话总结 (2026-09, 用户报障) ----
     *
     * 报障是"点击开局模型未载入"。查下来**不是 bug**: `weights/` 是 gitignore 的运行期
     * 产物, 一次都没存过权重时它里面就是空的, 自检面板照实写"启动时未载入 (扫描没命中)"
     * 是对的。但这句话原来**只出现在日志与自检面板里**, 而用户按"开局"时看不到它们 ——
     * 于是"没有模型"这件事只表现为"AI 下得很差/像随机", 没有任何一条人能看见的提示。
     *
     * 这个方法给界面用: 返回**一行**纯文本 (命中几组 / 缺哪几组)。
     * 只在**启动加载完成之后**有意义 (之前 s_weightPaths 还没扫完, 会误报成"全缺")。
     */
    std::string weightLoadSummary() const;
    /*
     * 同一件事的**详细说明** (多行): 为什么没有权重、怎么才会产生、去哪儿看每个文件在不在。
     * 与 weightLoadSummary 分开的理由: 那一行要放进 QListWidget 的**单行**里, 而这里
     * 要放进它的 tooltip —— 单行里塞换行会被压平成一团, 反而看不清。
     */
    std::string weightLoadHint() const;

    /*
     * ---- 测试钩子: 走一次"人机对战"的 AI 决策 (P0-b) ----
     *
     * 为什么需要它: 人机那条路 (aiThink) 是 private, "人机对战也受对弈模式约束"这件事
     * 在测试里**没有入口**可以钉住 —— 而它正是 P0-b 修掉的洞 (用户把模式设成
     * 评估/只对弈, 跟 AI 下棋时 AI 照常每手训练, 界面上一个字都没说)。
     * 给测试留一个显式命名的钩子, 好过让这条路径无人覆盖。
     *
     * 语义: 与 process() 里那一步逐行相同 (先 setSideRole(sideRoleForHumanGame()),
     * 再 aiThinkRaw + 合法性闸门), 而且 aiThink 本身**委托**给它 —— 一份实现两处用,
     * 不会像"SAC 掩码只改了一半"那样漂移。
     *
     * ⚠ 必须放在**本段 (public)**。放在 private 段里测试会报 C2248 —— 这与
     *   power-of-two 无关, 纯粹是这个文件的段边界很长, 很容易看错。
     */
    Step humanTurnAiMoveForTest(int color);

    /*
     * ================================================================
     *  ---- 人机对弈的终局反馈 (2026-09, 用户问"人机对弈 agent 能不能学"时补的洞) ----
     * ================================================================
     *
     * 洞的形态 (代码核对, 不是猜的):
     *   SAC+AZ 的终局值只在"**它自己**那一手结束了对局"时写进学习回路
     *   (learnFromSearchStep 里 moveForward 之后 getResult() 非 ONGOING 才写
     *   done=true + terminalReward)。而人机对弈里 AI 执黑, **结束这一局的那一手是
     *   人**走的:
     *     * 人把 AI 将死 / 困毙 -> 终局发生在人的落子上 (mouseReleaseEvent);
     *     * AI 自己没棋可走 -> process() 判红胜, 而 AI 最后那条决策样本仍是 done=false;
     *     * 全工程只有三处 `emit sendResult`, 全在人机那条路上, 而它们原来**只**更新
     *       界面 (state / sendResult), 一句话都没告诉学习器。
     *   于是 AI 输掉的一局, 学习器拿不到 −1: 价值目标 y = r + γV(s') 只能靠搜索**估**,
     *   "杀将"这个信号在人机对弈里是**断的**而不是"弱"的。
     *
     * 修法: 三个终局点统一调本函数, 由它把结果交给当前 agent
     * (`AgentBase::notifyGameResult`, 见 aiagent.h) —— agent 自己决定接不接:
     *   * 三支 SAC+AZ: 把终局挂到"最后一条真实决策样本"(hasSearch=true) 上, 幂等;
     *   * 纯搜索 / rollout 系 agent: 默认 no-op, 返回 false (它们没有这条样本)。
     *
     * 闸门: 与两条在线学习路径**同一个判据** —— 人机里 AI 固定是 SIDE_FROZEN
     * (sideRoleForHumanGame()), 于是"评估对局 / 只对弈不学习"下这条反馈同样不写
     * (那两个模式承诺的是"权重也不变", 而这条反馈会立刻触发一次 learnBatch)。
     * 一个控件一种语义: 想让 AI 学, 模式就得是"训练对局"。
     *
     * 返回值 = agent 真的接住了 (调用方据此决定打不打日志, 以及测试据此断言)。
     * ⚠ 必须在**落子之后、reset 之前**调用 (agent 要按当前棋盘算终局奖励), 且
     *   三个调用点都在 `emit sendResult` 旁边 —— 位置错了会静默地什么都不发生。
     */
    bool notifyHumanGameEnd(int result);

    /*
     * ---- 测试钩子: 内部局面 (2026-09, 人机对弈流程的回归用) ----
     *
     * 为什么需要它: 用户报障的那条链路是**整块 UI 状态机** ——
     *   "红方点击落子 -> state=THINKING -> 工作线程决策 -> 终局 -> 再按开局 -> 红方再落子"
     * 而它依赖的 `state` / `color` / `chess` 全是 private, 于是"AI 自己结束一局之后
     * 下一局还有没有人应手"这件事在测试里**没有入口**可以钉住 (只能靠人手点界面复现,
     * 而那正是这个 bug 逃过全部测试的原因)。
     *
     * 语义: 只暴露内部棋盘本身 (摆特殊局面 / 读落子结果)。**不要**用它绕过
     * moveStone/mousePressEvent —— 那些状态迁移才是被测对象 (用法见
     * test/probe_hvai_flow_main.cpp)。
     */
    Chess &boardForTest() { return chess; }

    /*
     * 每局的手数上限 (默认 300)。达到上限即判和棋。
     * 主要给自动化测试用: 把上限调小就能在几秒内跑完一整场对弈, 从而验证
     * "交换先后手 / 比分归属 / 中止"这些逻辑, 而不必真下几百手。
     */
    static constexpr int DEFAULT_MAX_PLIES = 300;
    void setMaxPliesPerGame(int n) { m_maxPliesPerGame = n > 0 ? n : 1; }
    int getMaxPliesPerGame() const { return m_maxPliesPerGame; }
    /* 请求中止对弈: 在每一手之间检查, 最迟一手之内生效 */
    void abortMatch() { m_matchAbort = true; }
    bool isMatchRunning() const { return m_matchRunning.load(); }

    /*
     * ================================================================
     *  ---- 对弈期间的"权重不落盘" (2026-10 用户口径) ----
     * ================================================================
     * 用户口径 (原话): **"对弈期间不更新保存模型权重"**。
     * 与用户确认过的两条口径:
     *   1. **范围** = 人机对弈 + 界面"开始对弈"的整场, 两种都算;
     *   2. **程度** = **学习照常** (每手在线更新 + 后台训练), 但对弈期间
     *      **一个权重文件都不写** —— 唯一落盘点仍是退出时的
     *      saveAllInstantiatedAgentsOnExit()。
     *
     * 机制 (实现放在 rl/weightio.hpp): 对弈期间把**临时权重路径**
     * (`weights/_temp*`, 也就是后台训练那一轮的往返文件 + 评估模式的开场快照/审计)
     * 的读写改到内存里。它在 `Net::save/load` 上只判一次, 所以**所有 agent 自动适用**
     * (十几个类各写一遍"内存版往返"就是十四份迟早漂移的实现)。
     *
     * 代价 (写清楚, 别被当成免费): 一轮训练里该 agent 的临时权重会在内存里多留一份
     * (稀疏 MoE 那几支约 400 MB), 一轮结束就 drop 掉 —— 峰值 +1 份, 不累积。
     *
     * 三条边界:
     *   * **标准权重路径不受影响** (退出保存照旧写盘): 把标准路径也改道 = "点了保存,
     *     退出后全没了"的静默丢数据;
     *   本类的两个开关分别对应两条路径 (对人机那一局 / 对整场对弈), 取或 ——
     *     用两个标志而不是一个引用计数, 是为了"对弈中人机终局"这类交叠不会提前解开;
     *   * **退出时强制关掉** (见 saveAllInstantiatedAgentsOnExit): 用户完全可以
     *     在一局棋下到一半时关窗。
     *
     * ---- 人机这一局的起止点 (刻意的选择, 说清楚免得被当成漏了一段) ----
     *   * 起点 = **玩家落第一子** (mousePressEvent 里那一步成功之后);
     *   * 终点 = **终局** (notifyHumanGameEnd, 人机三条终局路径都经过它) 或 **"开局"**
     *     (reset 把棋盘重摆 = 上一局到此为止)。
     *   为什么起点不是"按下开局": 按下开局之后可能很久都不落子, 那段时间算不算"对弈期间"
     *   没有客观答案。更要紧的是**界面之外**: `reset()` 在 test/bench/probe 十几个 main 里
     *   都是"摆回开局"的管道, 在那里武装改道会让那些工具后续保存的权重**全部改道到内存**
     *   (盘上什么都不留, 且不报错) —— 这正是本工程最怕的静默失效。
     *   整场对弈那一侧没有这个问题: 它只在 matchAgents 里武装 (RAII, 三条退出路径都解除)。
     */
    bool isPlayWeightDivertOn() const;
    /* 诊断: 改道发生了多少次 / 多少字节 —— "机制生效"与"没生效"必须有不同读数 */
    int divertedWeightWrites() const;
    long long divertedWeightBytes() const;
    /*
     * 人机那一局的进行状态 (只由本类内部调用: reset()/"玩家走子"/终局三处)。
     * 公开读的那一半给测试与其他面板用; **置位那一半公开**是为了让测试能在不真的
     * 走一盘棋的情况下把"对弈期间"这一段钉住 (见 test_match 的 [2.22])。
     */
    bool isHumanGameInProgress() const { return m_playDivertHuman.load(); }
    void setHumanGameInProgress(bool on);

    /* 保存当前agent的权重文件 */
    bool saveCurrentAgentModel(AgentType agentType, const std::string &filepath);
    /*
     * 把权重文件**装进该类型的常驻实例** (saveCurrentAgentModel 的反向操作)。
     *
     * 为什么需要它 (dev-selfplay, 2026-09): "对弈评估"要能回答"只换一个因素, 结果变不变",
     * 而 matchAgents 会让常驻 agent **就地更新** —— 两次实验之间必须能把权重还原到同一个
     * 出发点, 否则比出来的是训练历史, 不是那个因素 (test_match [2.7c] 第一版就是这么
     * 假失败的)。界面的"评估模式"也要用它来装冻结对手的权重。
     *
     * 语义:
     *   * 实例还没建 -> 先按**决策路径同一套构造参数**建出来 (与 aiThinkRaw 的分支逐字
     *     一致, 否则结构指纹对不上、load 会直接失败);
     *   * 纯搜索 agent (AB/MCTS 各档) 没有权重 -> 返回 false;
     *   * 载入失败 (文件不在 / 结构与指纹不匹配 / 参数量守卫没过) 返回 false, 且
     *     **不改动**已有网络 (各 agent 的 loadModel 保证失败时不半写)。
     */
    bool loadAgentModel(AgentType agentType, const std::string &filepath);
    /*
       [2026-11] 把某个 agent 的**非参数状态**复位 (PPO 家族: MoE 的 loss-free 均衡偏置
       + 批统计)。**为什么"载入权重"不够**: 那两套偏置故意不进权重文件、也不被
       `copyTo` 复制 (它们是控制回路的状态, 不是参数), 而它们直接参与专家选择 ⇒
       "同一份权重" 与 "同一个行为" 不是一回事。任何"从同一出发点跑两条臂"的
       A/B 实验 (测试 / bench) 都必须在 `loadAgentModel` 之后调它。
       生产路径不调用 (那会改变训练行为); 没有实例时是空操作。
    */
    void resetAgentNonParamState(AgentType agentType);
    /*
     * 某个 agent 的"标准权重路径" (weights/ 下的正式文件名)。
     * shutdownSave() 与"对弈结束后静默保存"都用它 —— 以前这两处各写一份, 很容易
     * 出现"存到 A 处、启动时读 B 处"这种静默失效。
     * SAC+AZ 系的一个模型是三个文件, 所以它返回的是**前缀**。
     */
    static std::string defaultWeightPath(AgentType agentType);
    /* 这个 agent 是否已经实例化过 (没实例化就没有权重可存, 静默保存要跳过) */
    bool hasAgentInstance(AgentType agentType) const;

    /*
     * 是否在每次走子前先"探索环境 + 预训练一次" (仿 snakeAI 的决策流程, 见 aiagent.h)。
     * 默认打开; 关掉就是"直接决策"(原来的行为)。
     */
    void setPreTrainEnabled(bool on) { m_preTrainEnabled = on; }
    bool isPreTrainEnabled() const { return m_preTrainEnabled; }
    /* 每次探索的步数上限; 设为 0 等价于不做探索 */
    void setPreTrainSteps(int steps) { m_preTrainSteps = steps; }
    int getPreTrainSteps() const { return m_preTrainSteps.load(); }
    /* 每次"探索环境 + 预训练"的说明 (线程安全) */
    std::string getLastExploreInfo() const;
    /*
       ================================================================
       [2026-10 第四轮] **混合对手池** (后台训练的对手, 用户口径)
       ================================================================
       用户口径: "实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
       其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。

       这一组是**界面上的开关** (训练面板里的"混合对手池"勾选框): 勾上之后, 两个 PPO
       变体 (AGENT_PPOMCTS / AGENT_PPOMCTS_CONV) 的**后台训练 clone** 会带着对手池训练
       —— 每局按均匀分布抽一个对手 (MCTS 占 `mctsShare`, 其余平分给 AB-L1..L4),
       对手的手只推进局面、**不进学习方的样本**, 且每局换先手 (完整说明见
       `ppomcts_agent.h` 的"训练对手池"一节)。

       默认值在构造函数里从 `chessboard.cpp` 的四个常量取一次, 所以"什么都不动"时
       行为与那一版逐位相同。⚠ 代价: MCTS 对手 800 次迭代 ≈ 1.0 s/手 ⇒ 一局 60 手
       上限大约多花 ~30 s; 把 `mctsSims` 调小可以换墙钟。
       ================================================================
    */
    void setMixedOpponentTrainingEnabled(bool on) { m_mixedOpponents.store(on); }
    bool isMixedOpponentTrainingEnabled() const { return m_mixedOpponents.load(); }
    void setMixedOpponentConfig(float mctsShare, int mctsSims, int abMaxDepth);
    float getMixedOpponentMctsShare() const { return m_mixedMctsShare.load(); }
    int getMixedOpponentMctsSims() const { return m_mixedMctsSims.load(); }
    int getMixedOpponentAbDepth() const { return m_mixedAbDepth.load(); }

    /*
     * 当前 agent 的**自检报告** (界面"模型自检"面板的数据源)。
     *
     * 转发给 `AgentBase::selfCheckReport()` (见 aiagent.h 的口径说明)。
     * 为什么要有这一层转发而不是让 GUI 直接拿 agent:
     *   * GUI 线程拿到的 agent 指针是 `m_agents` 里的那个, 而**自对弈训练跑在
     *     后台线程的 clone 上** —— 主 agent 的计数器在训练期间不会动。这个转发
     *     就是明确标注这件事的地方 (面板上会打印"主 agent 计数, 后台训练在 clone 上"),
     *     免得面板显示 0 时被读成"没训练过"。
     *   * 没有选中 agent / 该 agent 不支持自检时返回空串, 由 GUI 决定怎么显示。
     */
    std::string getAgentSelfCheck() const;

    /*
     * 指定 agent 类型的自检报告 (同上, 但可以查"不是当前选中"的那一个)。
     * 面板上的"全部模型自检"与启动日志都用它 —— 自检的价值在于**横向对比**:
     * 哪几个 agent 的动作编码有别名、哪几个能看见规则上下文, 一眼就能排出来。
     */
    std::string getAgentSelfCheck(AgentType type) const;

    /*
     * ================================================================
     *  [2026-10 门控实验] 稀疏 MoE 的**专家负载快照** (界面 MoeLoadView 的数据源)
     * ================================================================
     *  为什么单独做一个接口、而不是让界面去读 agent:
     *    * 那几个计数器要在 `m_agentMutex` 上读 (后台训练线程可能正在 loadModel
     *      把整份权重写进同一个网络), 所以**不能在 GUI 线程直接调** ——
     *      与 `getAgentSelfCheck` 完全同一条约束、同一把锁, 界面侧也复用同一个 worker;
     *    * 它是**纯数据** (没有 QString / 没有格式化), 所以 MoeLoadView 可以只依赖
     *      这个结构, 不必反向依赖 GUI 的字符串口径。
     *
     *  `train` / `infer` 分开是本接口的重点: 生命周期累计混着 MCTS 推理前向, 而推理
     *  前向在数量上通常压倒训练前向 —— 只看合计会把"搜索访问到的局面分布"当成
     *  "训练批的路由分布", 判不出均衡机制有没有生效。
     *
     *  返回 false = 这个 agent 没有稀疏 MoE 层 (纯 MLP / AB / MCTS ...), 或者它的
     *  常驻实例还没建出来。两种情况下 `out.applicable` 都为 false, 由界面显示
     *  "不适用"而不是画一排 0 (后者会被误读成"负载是 0")。
     */
    struct MoeLoadSnapshot {
        /*
           `capable` 与 `applicable` 的区别是实测逼出来的: SAC+AZ-MoE 的常驻实例是
           **懒建**的 (第一次决策/预热时才建网), 所以"选中了这个 agent"与"它有计数器"
           之间有一段时间差。只用一个标志的话, 那段时间会显示成"该 agent 没有稀疏 MoE"
           —— 而它其实有, 只是**实例还没建出来**。界面必须把这两件事分开说,
           否则用户会以为选错了 agent。
        */
        bool capable = false;       /* 这个 agent **类型**有已接线的 MoE 读数吗 */
        bool applicable = false;    /* 实例在、而且真的读到了专家数 */
        /*
           [2026-10-17 用户报的现象] **这一支在设计上就没有 MoE** —— 与 `capable`
           (类型有读数但实例懒建) 是**两种完全不同的"没有柱条"**, 必须分开。
           用户实测报的正是这条: 界面选中新换上的"PPO+MCTS (深卷积残差,无MoE)"之后,
           MoE 负载面板一片空白, 而面板当时给的话是"有稀疏 MoE, 但实例还没建出来 ——
           让它先走一步就会出现读数"。那句话对**懒建**成立, 对这一支是错的:
           走了也不会有 MoE 读数 (它的主干是一份卷积, 没有门控)。
           为什么"懒建"与"设计上没有"必须区分: 前者让用户去等, 后者让用户去换 agent ——
           提示说错了, 用户下一步就做错。
        */
        bool moeFree = false;       /* 这一支**结构上**没有 MoE (不是懒建, 也不是没接线) */
        bool splitReady = false;    /* 训练侧/推理侧分开的计数可用吗 */
        /*
           agent 的显示名 (如 "SAC+AZ-MoE")。**必须带上**: 控件在"不适用"时如果只写
           "当前 agent 没有稀疏 MoE", 用户没法判断是自己选错了 agent、还是这个功能坏了
           —— 实测就是这么被问的 ("负载均衡状态控件并没有显示")。
        */
        std::string agentName;
        int  experts = 0;           /* 专家数 E */
        int  topK = 0;              /* 每次前向激活几个专家 */
        std::vector<long long> train;   /* 训练批的前向 (各专家被选中次数) */
        std::vector<long long> infer;   /* 推理/搜索的前向 (= 合计 − 训练侧) */
        std::vector<long long> total;   /* 生命周期合计 (splitReady=false 时只有它) */
    };
    bool getMoeLoad(MoeLoadSnapshot &out) const;
    bool getMoeLoad(AgentType type, MoeLoadSnapshot &out) const;

    /*
     * ================================================================
     *  [2026-10] "此刻哪个专家在工作" —— **无锁**实时路由读数
     * ================================================================
     *  为什么不能复用上面那个接口 (这是本接口存在的全部理由):
     *    `getMoeLoad` 要在 `m_agentMutex` 上读, 而 **AI 的整段决策都持着那把锁**
     *    (见 chessboard.cpp 的 aiThinkForAgentRaw: `env` 是所有 agent 共用的试走棋盘,
     *    决策期间不许有第二个读者)。于是"在锁上读"的路径在**思考中会一直阻塞** ——
     *    而"思考中"恰好是唯一想看实时路由的时刻。
     *
     *  做法: MoE 层在每次 forward 末尾把路由发布进一个无锁探针
     *  (`RL::MoERouteProbe`), `getMoeLoad` 在**持锁**的那一次顺手把探针**指针**存进
     *  `m_liveMoeProbe` (一个 atomic, 指针在层对象生命周期内稳定), 之后 GUI 线程就
     *  可以按自己的节奏无锁地反复读它。**读的是原子快照, 不是 agent 内部状态。**
     *
     *  所以: 本函数不加锁、不阻塞、可以每几十毫秒调一次; 返回 false = 当前 agent 不是
     *  带 MoE 的那几个 (或它的探针还没登记) —— 界面据此不画呼吸灯, 而不是画一排 0。
     */
    struct MoeLiveRoute {
        /*
           这两个上限**必须与 `RL::MoERouteProbe` 的一致**, 但它们写在这里是有意的:
           chessboard.h 不包含 `rl/sparse_moe.hpp` (它很重, 而这里只需要一个指针),
           所以不能拿那边的常量当数组维度。一致性由 chessboard.cpp 里的
           `static_assert` 钉住 —— 那边一改, 这里**编译不过** (而不是悄悄截断)。
        */
        static constexpr int kMaxExperts = 32;
        static constexpr int kMaxPicked = 32;

        bool     available = false;   /* 指针登记过, 且读到了稳定快照 */
        bool     active = false;      /* 最近 ~1 秒里真的有前向 (灯该亮) */
        unsigned serial = 0;          /* 前向序号 —— 界面据此判断"是不是新的" */
        int      experts = 0;
        int      pickedCount = 0;
        int      picked[kMaxPicked];  /* 最近一次前向选中的专家 */
        float    pickedW[kMaxPicked]; /* 它对应的门控概率 */
        bool     dense = false;       /* 全算 (等算力对照) */
        float    heat[kMaxExperts];   /* 最近 ~1 秒的活跃强度 */
        float    heatTotal = 0.0f;    /* Σheat (归一化用) */
        double   ageSec = -1.0;       /* 距上一次前向多久 (秒) */
    };
    bool liveMoeRoute(MoeLiveRoute &out) const;

    /*
     * 这个 agent 的权重文件在磁盘上长什么样 (存不存在、多大)。
     *
     * 为什么要放进面板: "权重到底载进来了没有"是**静默失效**的高发区 ——
     * PPO+MCTS 就曾经因为"扫描的名字与实际写出的名字不一致"而从来没被载入过,
     * 界面上却看不出任何异常 (见 weightFilesOf 的注释)。把这几个文件的存在性
     * 与大小直接打在自检面板上, 这类问题就不再需要靠猜。
     */
    std::string getAgentWeightStatus(AgentType type) const;

    /* 程序退出时保存所有已初始化的agent权重 */
    void shutdownSave();

    /*
     * ---- 退出时保存**全部已实例化的可训练 agent** (2026-09 用户口径) ----
     *
     * 用户要求: "只有程序退出时再保存模型"。
     *
     * 为什么需要这个独立入口 (而不是直接用 saveCurrentAgentModel 逐个存):
     *   1. 保存是**同步**的 (退出路径上无所谓, 但必须知道会等多久): PPO+MCTS 一份
     *      266 + 264 MB, 写盘 2 s 量级; 稀疏 MoE 三支是 3 x 146 MB, 十几秒。
     *   2. 判据与 saveCurrentAgentModel 一样: 只存**确实实例化过**的 agent
     *      (纯搜索的 AB 各档 / MCTS 没有实例 ⇒ 没有权重可存)。
     *   3. 这样"哪里会写盘"就只有两处: 后台训练的临时文件 (weights/_temp_train*) 与
     *      **本函数** —— 对局/终局路径上再也不会写盘, 那是"黑方无限等待"的根因。
     *
     * 返回: 成功保存的 agent 数 (供退出日志用)。
     */
    int saveAllInstantiatedAgentsOnExit();

    /* 后台持续训练: 克隆agent在后台自我对弈, 每4轮同步权重回主agent */
    void startBackgroundTraining();
    void stopBackgroundTraining();

    /*
     * 后台训练**一轮**的规模 (默认 1 局 x 60 手, 见 chessboard.cpp 的 BG_TRAIN_*)。
     *
     * 为什么要有这个开关: 一轮的时长直接决定"关窗要等多久" (训练线程只在每轮开头看
     * 停止标志), 而不同 agent 的一轮成本差两三个数量级 —— PPO+MCTS / DQN+MCTS 是
     * 分钟级, SAC+AZ-MoE 几十秒, PG/DQN 秒级。把它做成可调的, 测试就能把一轮缩到
     * 几手, 在秒级验证"某个 agent 的训练往返到底接没接上" (EVAB 曾经因为支路根本
     * 不存在而空转了很多轮, 正是缺这样一条断言)。
     * 参数会被夹到 >= 1; 下一轮开始时生效 (不会打断正在跑的那一轮)。
     *
     * ⚠️ maxMoves 低于 **32** 时, SAC+AZ / DQN+AB 这一轮会一次梯度更新都不做
     * (它们的 learnBatch 在"回放池 < batchSize(32)"时直接返回), 损失曲线也不会上报
     * —— 表现是"训练在跑但什么都没发生"。缩短轮次只适合验证**接线**是否通。
     */
    /*
       [2026-11] `sims` = 这一轮每手的模拟次数 (<=0 ⇒ 用 BG_TRAIN_SIMS)。
       **为什么需要这个旋钮** (`test_match` 的 [2.7k] 两条正对照一直红):
       那条测试验的是"后台训练真的会把权重同步回主 agent", 它等了 30 s。而一轮的
       墙钟时间 ≈ roundMaxMoves × sims × 每模拟代价 —— TB 骨干下
       `40 手 × BG_TRAIN_SIMS(400) × ~3 ms ≈ 48 s` **比等待窗口还长**, 于是正对照
       必然红, 而红线说的是"这台机器慢", 不是"机制坏了"(实测 [2.7k] 那段日志里
       "模式跳过 26 轮" 说明线程是活的、只是在忙)。
       ⇒ 验证**接线**时把 sims 调小 (例如 32), 一轮就回到 1~2 s;
         `-1` 保持原口径, 所以既有调用方与生产行为一个字节都不变。
    */
    void setBackgroundTrainRound(int episodes, int maxMoves, int sims = -1);
    int getBackgroundTrainEpisodes() const { return m_bgTrainEpisodes.load(); }
    int getBackgroundTrainMaxMoves() const { return m_bgTrainMaxMoves.load(); }
    int getBackgroundTrainSims() const { return m_bgTrainSims.load(); }
    /* [2026-11] 后台训练的四态读数 (见 m_bgRounds* 那段说明; 测试与面板都读它) */
    int getBgRoundsStarted()  const { return m_bgRoundsStarted.load(); }
    int getBgRoundsNotWired() const { return m_bgRoundsNotWired.load(); }
    int getBgRoundsSeedFail() const { return m_bgRoundsSeedFail.load(); }
    int getBgRoundsSeedOK()   const { return m_bgRoundsSeedOK.load(); }
    int getBgRoundsApplied()  const { return m_bgRoundsApplied.load(); }

signals:
    /*
     * 终局结果, 取值是 Chess::Result (RESULT_RED_WIN / RESULT_BLACK_WIN /
     * RESULT_DRAW)。以前这里传的是 Stone::COLOR_* 并且用 COLOR_NONE 表示平局,
     * 结果"无法判断平局"这件事在整条链路上都表达不出来。
     */
    void sendResult(int result);
    /* AI思考完成, 耗时(毫秒) */
    void aiThinkFinished(long long elapsedMs);

    /*
     * ---- 思考过程可视化 (在后台线程 emit, 队列投递到 GUI 线程) ----
     *
     * 思考期间 mousePressEvent 会拒绝落子 (这是对的: 轮到 AI 走), 但界面上原本
     * 没有任何反馈 —— 玩家看到的是"棋子没动, 我也点不动", 分不清"还在算"和"卡死"。
     * 加入"走子前先探索+预训练"之后单步思考涨到秒级, 这三个信号就是为此加的:
     *   aiThinkingStarted : 开始思考 (谁在想 + 本次探索步数上限)
     *   aiThinkingStage   : 阶段推进 ("① 探索环境 + 预训练" / "② 搜索 / 决策" / "③ 落子")
     *   aiThinkingStopped : 思考真正结束 (含"思考途中按了开局"这种被打断的情况)
     */
    void aiThinkingStarted(const QString &agentName, int exploreSteps);
    void aiThinkingStage(const QString &stage);
    void aiThinkingStopped();
    /* 本次"探索环境 + 预训练"的结果说明, 供界面显示 */
    void aiExploreInfo(const QString &info);

    /* ---- Agent 对弈进度 ---- */
    void matchStarted(const QString &agentA, const QString &agentB, int games);
    void matchGameFinished(int gameNo, int games, const QString &line);
    void matchFinished(const QString &summary, const QString &detail);
    /*
     * ---- 对弈实时比分 ----
     * 每打完一局 emit 一次。界面用它把"当前几比几"实时显示出来 (以前只有在整场
     * 结束时才弹一个结果框, 中途只能看到"第 n/N 局完成")。
     * scoreLine 形如 "A 2 : 1 B   和 1", 已经算好可以直接显示。
     */
    void matchScoreChanged(const QString &scoreLine);
    /*
     * ---- 指标曲线用的采样 ----
     * gameRewardSample   : 每局结束后两位参赛者各自拿到的**本局环境奖励累计**
     *                      (走子方视角; 即时奖励与终局值都在里面)
     * matchRewardProgress: 一局**进行中**每手一次的"本局累计"环境奖励 (同样走子方
     *                      视角, 同样含即时奖励, 但**不含**局末的终局值 —— 那个由
     *                      gameRewardSample 补上最后一点)
     * trainLossSample    : 每完成一次在线训练上报一次损失 (哪个 agent / 第几次)
     * 三者都在后台线程 emit, 队列投递到 GUI 线程后进曲线。
     *
     * **[2026-09 ④] 奖励的"口径"**: 奖励曲线现在取 agent **自己的学习口径**
     *   (材质 x REWARD_MATERIAL_COEF(0.1) + 每步代价 + 终局; SAC 开着塑形时终局是
     *    ±(1+败方材质/3.5))。没有学习口径的纯搜索 agent (Alpha-Beta / MCTS / EVAB)
     *   仍旧是引擎口径 (材质 x1 + 终局 ±1), 曲线名与逐局明细里都会标出来。
     *   **两个口径差 10 倍** —— 同一张图上混着两种口径的线时不可直接比大小
     *   (见 RewardAccounting 与 chinesechess/docs/sac_learn_reward_2026_09.md §1.1)。
     *
     * 为什么要有 matchRewardProgress: 一局可能有几百手、跑十几分钟 (实测 276 手
     * 621 秒), 而 gameRewardSample 一局只发一次 —— 用户看到的是"对弈时奖励曲线
     * 一直不动", 会以为曲线坏了。现在每手一个点, 曲线在对局过程中就在走。
     */
    void gameRewardSample(int gameNo, const QString &agentA, const QString &agentB,
                          double rewardA, double rewardB);
    void matchRewardProgress(int gameNo, int ply, double rewardA, double rewardB);
    void trainLossSample(double loss, const QString &agent, int step);

    /*
     * ---- "请稍候"(载入/保存模型权重) ----
     * 权重读写可能很慢 (老格式的十进制文本权重一个文件 16 MB; 稀疏 MoE 骨干
     * 28.7 M 参数), 期间界面必须给出"在干活"的反馈, 否则看起来就是卡死。
     * 这里只负责**报告状态**, 弹窗长什么样由界面决定 (见 src/busydialog.h)。
     *   busyStarted  : 开始读写 (标题 + 第一行说明)
     *   busyMessage  : 进度说明变了 (例如"正在载入 EVAB 权重…")
     *   busyFinished : 结束 (无论成功失败都要发, 否则弹窗会一直挂着)
     */
    void busyStarted(const QString &title, const QString &message);
    void busyMessage(const QString &message);
    void busyFinished();

    /*
     * ---- 行为克隆 (BC, 与 AB 对弈时勾选) 的进度行 ----
     * 在**对弈线程**里 emit —— 与 trainLossSample / aiThinkingStage 同一做法
     * (auto 连接会按线程自动排队投递到 GUI 线程, 界面里不许直接碰控件)。
     *   line = 一行**已经排版好**的读数 (形如 "[BC] ... samples=12 updates=12 CE=2.4183"),
     *          里面刻意留了 ASCII 记号 (samples=/updates=/CE=), 好让 UIA 脚本能断言。
     * 只有一条信号 (没有"bcFinished"): 对局中克隆没有"开始/结束"这两个时刻 ——
     * 它的生命周期就是**这一场对局**, 而这一场的收尾由 matchFinished 那条既有路径报告。
     */
    void bcProgress(const QString &line);
    /*
     * ---- [2026-10-16 用户口径] 连败自动克隆"刚被触发" ----
     * 与 bcProgress 分开的理由: 界面在收到这一条时必须做一件 bcProgress 做不到的事 ——
     * **补建 BC 曲线的两条线**。线是在每场开始时按"下拉框 ≠ 关 且 有学生"武装的
     * (`armBcChartSeries`), 而自动克隆是在**场中**才打开老师的, 那时线还没建 ⇒
     * `CurveChart::addPoint` 会**静默 return** ⇒ "明明在克隆, 曲线一直空着"
     * (本工程刚为这个静默付过一次账)。所以触发时刻必须有独立的一条信号。
     * `teacherDepth` = 自动克隆实际用的老师深度 (= AB_DEPTH, 界面上那一档 Alpha-Beta)。
     */
    void bcAutoEngaged(int teacherDepth);
    /*
     * ---- [2026-10] BC 保真度采样 (给"行为克隆"那条曲线) ----
     *
     * 为什么要单独一条信号: `bcProgress` 是**文本进度**, 而"克隆得像不像老师"这件事
     * 需要的是**可画成曲线的数**。四个量都在同一口径下算 (`BC::evaluate`, 与训练同一个
     * 合法集掩码口径), 于是曲线和命令行 `train_bc` 报的是同一个东西:
     *   updateNo : 第几次 actor 更新 (横轴)
     *   top1Pct  : **一致率** —— 策略头单独选中的着法 == 老师那一手 的比例 (%)
     *   pTeacher : 策略头给老师那一手的平均概率 (界面按 % 画, 与 top1 同一量纲)
     *   ce       : 这一批的交叉熵 (不上曲线 —— 与上面两个不同量纲, 放进图下的读数行)
     *   windowN  : 这一批是"最近多少条样本"上算的 (曲线量的是**当前窗口**, 不是全程)
     *
     * 发射频率: 每若干次更新一次 (窗口至少 8 条样本才开始, 否则前几个点是 0%/100% 的噪声)。
     */
    void bcFidelitySample(int updateNo, double top1Pct, double pTeacher, double ce,
                          int windowN);
    /*
     * ---- [2026-10] "这一局人机开始了" (玩家落下本局第一子) ----
     *
     * 存在的理由只有一个: 界面要在这个时刻给"行为克隆"那条曲线**建线**。
     * 人机那条路没有 `matchStarted`(那是 Agent 对 Agent 才有的"场开始"), 而
     * `CurveChart::addPoint` 在序列不存在时是**静默 return** —— 于是"人机里 BC 明明在
     * 训练、曲线却一直空着"(用户报的缺口)。发在 `setHumanGameInProgress` 的
     * false->true 跳变点上, 也就是**每局一次**, 与"人机 BC 读数按局归零"同一口径。
     * ⚠ 它是"这一局开始了", **不是** "BC 生效了": 老师下拉框 = 关 / 对战AI 不是
     *   PPO/SAC 时, 界面收到信号也只是把曲线清空并把原因写在读数行里。
     */
    void humanGameStarted();
    /*
     * ---- [2026-10] 价值评估 (EV/校准) 的一次读数, 给"价值评估"那条曲线 ----
     *
     * 为什么必须有它: 损失曲线画的是 critic 的 **MSE**, 而 MSE 是最弱的那一层证据 ——
     * 它的目标是**自举**的 (TD/GAE 用 V(s')), 所以"损失在降"可能与"价值是对的"无关,
     * 也看不见"V 是不是还不如常数预测"。真正能回答"critic 有没有用"的是
     * `rl/diag.h` 里那一套: **解释方差 EV**(无量纲, 0 = 与"永远预测均值"同水平,
     * <0 = 还不如常数)与**校准误差**(往哪个方向偏) —— 而它们都要**真实结果 z**,
     * 所以只能在"一局结束"这个时刻算。
     *
     * 口径 (与 bench_diag 的 [1b] 同一套, 见 rl/diag.h 的 zFromGameResult):
     *   V : 每手记录时是**走子方视角**的 critic 输出;
     *   z : 同一手折算成**走子方视角**的真实结果 (+1/0/−1);
     *   窗口: 最近若干手 (跨局滚动, FIFO) —— 量的是"**当前**水平", 不是全程平均。
     *
     * ⚠ `hasVar == false` (zVar ≈ 0, 例如全是和棋/台架截断) 时**不发这条信号** ——
     *   EV 在那一刻是**无定义**而不是 0, 而曲线上的 0 看起来就是"和常数预测一样烂"
     *   (本工程第一次踩这条时读到的就是这个假的 0)。
     */
    void valueDiagSample(int gameNo, double evWin, double rhoEng, double evEng,
                         double calibErr, int pairs, double zVarWin, double zVarEng);
    /* [2026-10 移除] replayIndexChanged / replayModeExited 两个回放信号已删 */
    /* 启动加载完成 */
    void startupComplete();
public slots:
    void checkGameOver(int result);
    void reset();
public:
    /*
       [2026-11 Q2] **只给测试**的一个 public 转发入口。

       为什么需要: `aiThink` / `aiThinkForAgent` / `aiThinkForAgentRaw` 全在 private 段,
       而界面级测试必须能触发 `finishDecisionSearchPPO` 那道闸门 (它决定什么时候把
       `recordDecisionSamples` 打开 —— 闸门错了, 单元测试全绿而界面那条通道仍然是死的)。
       本工程对这类需求的既有做法就是"把入口放到 public 段并写明只给测试用"
       (见本文件 :775 的同一条纪律: 放在 private 段里测试会报 C2248)。

       它**只是转发**, 一行额外逻辑都没有 —— 于是"测试跑的那条路"与"界面跑的那条路"
       是同一条, 不存在"测试通过但线上不生效"的缝隙。
    */
    Step aiThinkForTest(int color, ChessBoard::AgentType agentType)
    {
        return aiThinkForAgent(color, agentType);
    }
private:
    Pos getStonePos(const QPoint &pos);
    QPoint getStoneCenter(int x, int y);
    QRect getRect(QPoint &center);
    void drawStone(QPainter &p, const Stone *stone);
    Stone *selectStone(const QPoint &point);
    bool moveStone(const QPoint &point);
    void process();
    /* [2026-10 移除] applyReplayStep / applyDbStep 两个回放内部函数已删 */
    /* AI决策 - 根据当前选中的agent类型选择走法 */
    Step aiThink(int color);

    /* Self Play 内部: 使用指定agent决策 */
    Step aiThinkForAgent(int color, AgentType agentType);

    /*
     * 上面两个函数的"纯决策"部分 (不带合法性闸门)。
     * 拆出来的理由: 决策结果必须先过一遍 legalStepOrFallback() —— 直接在两个大
     * switch 的每个 return 上套一层的话, 以后新增 agent 分支时必然漏掉几个。
     */
    Step aiThinkRaw(int color);
    /*
       [2026-11 O11] `aiThinkRaw` 的**决策体** (契约: 调用方已持有 m_agentMutex,
       且 env 已经是当前局面)。拆分理由与 `decideOnEnvRawLocked` 相同 —— 让
       "复制 env" 与 "整段决策" 落在**同一个锁区间**里, 消除原来的无锁窗口
       (见 .cpp 里 aiThinkRaw 的长注释)。
       它仍然保留自己那份 switch (与 decideOnEnvRawLocked 内容相近但**不完全相同**:
       这里的分支是"建实例时顺便读权重"的老口径, 而 decideOnEnvRawLocked 走
       decisionInstance / 冻结快照)。两份 switch 合一属于 O12/O13 的范围, 不在这次改。
    */
    Step aiThinkRawLocked(int color);
    Step aiThinkForAgentRaw(int color, AgentType agentType);
    /*
     * ----------------------------------------------------------------
     *  ---- "在 env 上按类型决策" (P0-b 冻结快照 / P1 对手查询 的公共入口) ----
     * ----------------------------------------------------------------
     * aiThinkForAgentRaw 原来是"把 chess 复制进 env" + "一个 11 分支的 switch"两件事
     * 写在一个函数里。后来有两处需要在**不改动 env** 的前提下用某个 agent 决策:
     *   * P0-b: 冻结的 B 方走的是**快照实例** (由 decisionInstance 选实例, 与这里无关);
     *   * P1  : 学习方的探索滚到"对手那一手"时, 要问**真实对手**在这个局面上怎么走 ——
     *           此刻棋盘正是 env (探索就在 env 上试走), 而"问"必须**不**做
     *           `env = chess` (那会把探索到一半的局面整份覆盖掉)。
     * 所以把 switch 抽成 decideOnEnvRawLocked(): **调用方必须已经持有 m_agentMutex**
     * (它内部逐 case 加锁; 而探索路径本来就在决策的锁内), 且它**不碰** env 的内容。
     * 抽成一处而不是再抄一份 switch: 抄一份就是"SAC 掩码只改了一半"那类事故的温床。
     */
    Step decideOnEnvRawLocked(int color, AgentType agentType);

    /*
       ========================================================================
        [2026-11 结构优化 · 阶段 0.5] decideOnEnvRawLocked 的 23 个分支
       ========================================================================
        那个函数原来是 499 行, 其中 496 行是**一个** switch。每个 case 都自成一体、
        只读 color / agentType 与成员, 所以逐字搬成 23 个私有成员函数, switch 本体
        收缩成一张转发表 (留在原处: 它是"类型 -> 分支"的唯一映射, 便于一眼看全)。

        为什么做成成员而不是文件级 static: 分支里要碰 env / m_sf* / emitStage /
        decisionInstance 这些私有状态。参数名刻意与原来的局部变量**同名**
        (color / agentType) ⇒ 分支体一个字符都没改。

        ⚠ 这是决策热路径: 改这里必须 test_match（arena / 人机 / 价值曲线）全绿。
       ========================================================================
    */
    Step bgDecide_AlphaBeta(int color, AgentType agentType);
    Step bgDecide_MCTS(int color, AgentType agentType);
    Step bgDecide_PG(int color, AgentType agentType);
    Step bgDecide_DQN(int color, AgentType agentType);
    Step bgDecide_PPOMCTS(int color, AgentType agentType);
    Step bgDecide_DQNMCTS(int color, AgentType agentType);
    Step bgDecide_EVAB(int color, AgentType agentType);
    Step bgDecide_SACAZ(int color, AgentType agentType);
    Step bgDecide_SACAZ_MOE(int color, AgentType agentType);
    Step bgDecide_SACAZ_MOE_MLP(int color, AgentType agentType);
    Step bgDecide_SACAZ_OLD(int color, AgentType agentType);
    Step bgDecide_SACAZ_OLD_MOE(int color, AgentType agentType);
    Step bgDecide_DQNAB(int color, AgentType agentType);
    Step bgDecide_DQNMCTS_MOE(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_MLP(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_MLP_COT(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_MLP_KILL(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_TOKMOE_KILL(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_CONV(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_TOKMOE(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_SEQMLP(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_SEQPLAIN(int color, AgentType agentType);
    Step bgDecide_PPOMCTS_TOKMOE_SHARED(int color, AgentType agentType);
    /* [2026-12] 循环深度 (1 块 × loopK, 权重共享; A2 臂) */
    Step bgDecide_PPOMCTS_SEQLOOP(int color, AgentType agentType);
    /* [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 */
    Step bgDecide_PPOMCTS_CONV_MOE_COT(int color, AgentType agentType);

    /*
       ========================================================================
        [2026-11 结构优化 · 阶段 0.5] aiThinkRawLocked 的 23 个分支
       ========================================================================
        `aiThinkRawLocked` 原来 543 行, 其中 500 多行是**一个** `switch (m_agentType)`
        （这一支是"建实例时顺便读权重"的老口径, 与 decideOnEnvRawLocked 相近但**不等价**,
        见上面 decideOnEnvRawLocked 那段说明 —— 两者都没有合并, 只各自瘦身）。
        分支键是成员 `m_agentType`, 成员函数里可直接读, 所以参数只有 color。
       ========================================================================
    */
    Step bgThink_AlphaBeta(int color);
    Step bgThink_MCTS(int color);
    Step bgThink_PG(int color);
    Step bgThink_DQN(int color);
    Step bgThink_PPOMCTS(int color);
    Step bgThink_PPOMCTS_MLP(int color);
    Step bgThink_PPOMCTS_MLP_COT(int color);
    Step bgThink_PPOMCTS_MLP_KILL(int color);
    Step bgThink_PPOMCTS_TOKMOE_KILL(int color);
    Step bgThink_PPOMCTS_CONV(int color);
    Step bgThink_PPOMCTS_SEQMLP(int color);
    Step bgThink_PPOMCTS_TOKMOE(int color);
    Step bgThink_PPOMCTS_SEQPLAIN(int color);
    Step bgThink_PPOMCTS_TOKMOE_SHARED(int color);
    /* [2026-12] 循环深度 (1 块 × loopK, 权重共享; A2 臂) */
    Step bgThink_PPOMCTS_SEQLOOP(int color);
    /* [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 */
    Step bgThink_PPOMCTS_CONV_MOE_COT(int color);
    Step bgThink_DQNMCTS(int color);
    Step bgThink_EVAB(int color);
    Step bgThink_SACAZ(int color);
    Step bgThink_SACAZ_MOE(int color);
    Step bgThink_SACAZ_MOE_MLP(int color);
    Step bgThink_SACAZ_OLD(int color);
    Step bgThink_SACAZ_OLD_MOE(int color);
    Step bgThink_DQNAB(int color);
    Step bgThink_DQNMCTS_MOE(int color);


    /*
     * 决策输出的合法性闸门 (见 chessboard.cpp 的实现注释):
     * agent 返回无效走法、而棋盘上还有合法走法时, 用第一个合法走法兜底并报警。
     * 真的无棋可走 (将杀/困毙/和棋前的终局) 时把无效 Step 原样返回。
     */
    Step legalStepOrFallback(int color, const Step &step, const QString &who);
protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
private:
    constexpr static int offsetX = 50;
    constexpr static int offsetY = 50;
    constexpr static int gridSize = 60;
    constexpr static int stoneRadius = 24;
    Chess chess;
    Chess env;
    int selectID;
    int color;
    std::atomic<State> state;
    /*
     * ================================================================
     *  ---- 让 process() 退出的**唯一**开关 (2026-09 用户报障) ----
     * ================================================================
     *
     * 报障原文: "人机对弈时黑方胜利后, 沙漏显示 agent 未加载, 选择黑方对弈 agent
     * 失效, 红方下第一个棋后黑方无限等待"。
     *
     * 根因: `process()` 原来的主循环是 `while (state != STATE_TERMINATE)`, 而**终局**
     * 恰恰就是把 state 置成 STATE_TERMINATE —— 于是"**AI 自己**走出将杀/困毙/判和"
     * 的那一局结束时, 那个 continue 之后循环条件立刻为假, 线程函数 return ⇒
     * **人机对弈的应手线程永久消失** (玩家自己走出终局那一支不会: 那条路上没有 wakeAll,
     * 工作线程还在 condit.wait 里睡着, reset() 一叫它又回来了 —— 这也解释了为什么
     * 报障偏偏是"黑方胜利后")。
     *
     * 之后的三件事全都由它解释:
     *   * 按"开局" -> reset() 只把 state 改回 IDEL (没有任何人再起线程);
     *   * 红方落子 -> state=THINKING + wakeAll, 但**没有等待者** ⇒ "黑方无限等待";
     *   * 换对战 agent 也没人去用它应手 ⇒ "选择黑方对弈 agent 失效";
     *   * 沙漏 (ThinkingIndicator) 再收不到 aiThinkingStarted, 而按"开局"时
     *     resetToIdle() 会把 agent 名清空 ⇒ 那一行显示 "(未选择 agent)"
     *     ⇒ 用户读成"agent 未加载"。
     *
     * 现在主循环是 `for (;;)`: 终局只把 state 停在 STATE_TERMINATE (棋盘继续拒收点击,
     * 这仍然是对的), **线程留在等待里**, 下一次 reset() 把它叫醒, 它接着服务新的一局。
     * 唯一退出点是本标志 (析构里置位 + wakeAll) —— 线程生命周期与"这一局结没结束"
     * 彻底解耦。
     */
    std::atomic<bool> m_processStop{false};
    /*
     * mutex 声明成 mutable: 自检 (const 方法) 要对真棋盘取一份**副本**再交给 agent,
     * 所以它必须能在 const 里上锁 (见 ChessBoard::getAgentSelfCheck 的说明)。
     * 保护的仍然是同一批数据 (chess / env / state), 语义没变。
     */
    mutable QMutex mutex;
    QWaitCondition condit;
    std::thread processThread;
    /* Self-Play 期间为 true: 只用于屏蔽玩家点击 (AI 工作线程不看它) */
    std::atomic<bool> m_selfPlaying{false};
    /* 数据库记录 */
    int m_currentGameId;
    int m_moveCount;
    bool m_dbEnabled;
    /* [2026-10 移除] 回放状态 m_replayGameId / m_replayIndex / m_replaySteps 已删 */
    /* AI Agent */
    AgentType m_agentType;

    /* Self Play agent 实例 (静态以保证跨函数调用存活) */
    static PGEagent *m_sfPG;
    static DQNAgent *m_sfDQN;
    static PPOMCTSAgent *m_sfPPOMCTS;
    /* PPO+MCTS 的 MLP 专家骨干那一个变体 (AGENT_PPOMCTS_MLP): 同一个类, 不同 Backbone */
    static PPOMCTSAgent *m_sfPPOMCTSMLP;
    /*
       [2026-10 第五轮] PPO+MCTS 的**第六种骨干** (AGENT_PPOMCTS_SEQMLP):
       序列Transformer提特征 -> 全局摘要适配 -> 稀疏MoE(MLP专家)。同一个类, 不同骨干。
    */
    static PPOMCTSAgent *m_sfPPOMCTSSeqMlp;
    /*
       [2026-10 第五轮] PPO+MCTS 的**第七种骨干** (AGENT_PPOMCTS_TOKMOE):
       序列 Transformer 的 FFN 换成 token 级 MoE。同一个类, 不同骨干。
    */
    static PPOMCTSAgent *m_sfPPOMCTSTokMoe;
    /*
       [2026-10 第五轮 · 下一步实验] PPO+MCTS 的**第八种骨干** (AGENT_PPOMCTS_SEQPLAIN):
       单 trunk + 共享 FFN、无任何路由的**对照臂**。同一个类, 不同骨干。
    */
    static PPOMCTSAgent *m_sfPPOMCTSSeqPlain;
    /*
       [2026-11 O17] PPO+MCTS 的**第九种骨干** (AGENT_PPOMCTS_TOKMOE_SHARED):
       与第七种**同一个骨干**, 但 actor/critic **共享 trunk** (新类 `RL::SharedTrunkNet`)。
       同一个 agent 类, 不同骨干枚举 —— 所以搜索/训练/存盘全部复用同一份实现。
    */
    static PPOMCTSAgent *m_sfPPOMCTSTokMoeShared;
    /*
       [2026-11] 第十种骨干 (AGENT_PPOMCTS_MLP_COT): 与 AGENT_PPOMCTS_MLP 同一个类、
       同一个骨干，差别只有"默认开着第一档思维链档位"。它需要自己的常驻实例 ——
       否则两边的 verifyRuns/候选带/权重文件会互相污染。
    */
    static PPOMCTSAgent *m_sfPPOMCTSMLPCot;
    /*
       [2026-11] 第十一种骨干 (AGENT_PPOMCTS_MLP_KILL): 与 AGENT_PPOMCTS_MLP 同一个类、
       同一个骨干，差别只有"奖励口径是贪婪杀敌"(见 PPOMCTSAgent::greedyKill)。
       它需要自己的常驻实例 —— 奖励旋钮是**实例成员**, 共用实例就是"改一支等于改两支"
       (而且权重前缀不同, 两边的样本池也必须分开)。
    */
    static PPOMCTSAgent *m_sfPPOMCTSMLPKill;
    /*
       [2026-11] 第十二种骨干 (AGENT_PPOMCTS_TOKMOE_KILL): 基座是 token-MoE 那一支
       (序列 Transformer + 每格路由), 奖励换成同一套稠密口径。
       自己的常驻实例 —— 奖励旋钮是实例成员, 共用实例就是"改一支等于改两支"。
    */
    static PPOMCTSAgent *m_sfPPOMCTSTokMoeKill;
    /*
       [2026-12] PPO+MCTS 的**第十三种骨干** (AGENT_PPOMCTS_SEQLOOP): 1 块 × loopK 次
       (权重共享) = A2 臂。同一个类, 不同 Backbone + 构造参数 loopK。
    */
    static PPOMCTSAgent *m_sfPPOMCTSSeqLoop;
    /* 同上, 骨干换成 conv2d + ResNet 专家 (AGENT_PPOMCTS_CONV) */
    static PPOMCTSAgent *m_sfPPOMCTSConv;
    /*
       [2026-12-18] `AGENT_PPOMCTS_CONV_MOE_COT`: 有 MoE 的 conv2d+ResNet 专家 (ConvExperts)
       + 实测档思维链。**必须有自己的常驻实例** —— 思维链档位 (verifyPass) 是实例成员,
       与 AGENT_PPOMCTS_CONV(ConvDense, 无档位) 共用实例就会改到那一支的行为。
    */
    static PPOMCTSAgent *m_sfPPOMCTSConvMoeCot;
    static DQNMCTSAgent *m_sfDQNMCTS;
    static EVABAgent *m_sfEVAB;
    static SACAZAgent *m_sfSACAZ;
    static SACAZMoETbAgent *m_sfSACAZMoe;   /* 独立类: 稀疏 MoE + TB 专家骨干 */
    static SACAZMoEMlpAgent *m_sfSACAZMoeMlp; /* 独立类: 稀疏 MoE + MLP 专家骨干 */
    static SACAZLegacyAgent *m_sfSACAZOld;      /* 行为还原版: 独立类 (59e5233), MLP 骨干 */
    static SACAZLegacyAgent *m_sfSACAZOldMoe;   /* 同上, 但骨干换成稀疏 MoE + TB 专家 */
    static DQNABAgent *m_sfDQNAB; /* AB 当 DQN 的 planning head (见 dqnabagent.h) */
    /* DQN+MCTS 的 MoE+TB 专家骨干那一支 (AGENT_DQNMCTS_MOE): 独立类, 见下面枚举里的说明 */
    static DQNMCTSMOETbAgent *m_sfDQNMCTSMOE;

    /* "走子前先探索环境 + 预训练"开关 (仿 snakeAI) */
    std::atomic<bool> m_preTrainEnabled{true};    std::atomic<int> m_preTrainSteps{64};
    /* 训练损失样本的序号 (背景线程与 AI 线程都会 +1, 故用 atomic) */
    std::atomic<int> m_trainSampleNo{0};
    std::string m_lastExploreInfo;
    mutable QMutex m_infoMutex;            /* 保护 m_lastExploreInfo (跨线程读写) */

    /*
     * 对当前 agent 执行一次"探索环境 + 预训练", 然后是决策。
     * 返回探索出来的说明文字 (给界面用)。
     *
     * [P1] 探索时是否把**对手的棋**纳入数据, 由 public 段的 setOpponentInRollout* 决定:
     * 打开后本函数会把"对手在这个局面上会怎么走"作为 OpponentPolicy 传给
     * `agent->exploreAndTrain()`; 对手类型由 m_rolloutOpponentType 给出 (对局循环每手
     * 填一次)。人机对战那条路没有对手 agent ⇒ 拿不到对手策略, 于是保持自对弈。
     */
    std::string preTrainThenDecide(AgentBase *agent, int color);


    /*
     * [2026-09 新] 决策里"从自己的搜索学了一次"之后, 把损失送上损失曲线。
     *
     * 为什么需要它: 界面的 per-move 学习原来**只**由 preTrainThenDecide 驱动 ——
     * 关掉"探索+预训练"勾选框就完全不训练, 损失曲线也永远是空的 (用户实测报的现象)。
     * SAC 现在在 selectMove 里会把自己的搜索样本学一次 (SACAZAgent::learnFromSearch),
     * 但那一次更新发生在 preTrainThenDecide **之外**, 没人上报 —— 于是"都在学, 曲线
     * 却不动"就又出现了。这个方法把那条路径补上。
     *
     * 判据是 **learnSteps 是否前进** (不是"每手无条件上报"): 一次决策最多可能有两次
     * 更新 (rollout 一次 + 搜索样本一次), 无条件上报会把"每手一个点"的口径弄乱。
     *
     * [2026-09 独立类拆分] 这里是个**模板**, 参数从 `SACAZAgent *` 放宽成"任何有
     * getLearnSteps() / getLastTrainLoss() / getName() 的 agent": 59e5233 还原版
     * (SACAZLegacyAgent) 现在**不是** SACAZAgent 的派生类, 一个非模板签名接不住它,
     * 而两个类之间**不许**做类型转换 (见 sacazlegacyagent.h 的头注释)。实际口径写在
     * reportLearnedLossOf() 里 —— 只有一份, 不会两边漂移。
     */
    template <class AgentT>
    void reportLearnedLoss(AgentT *agent, int teachStepsBefore)
    {
        /*
           getLearnSteps() 只在"会学习的 agent"上有 (AgentBase 没有这个接口), 所以读取
           必须留在模板里: 模板参数负责**取数**, 非模板的 reportLearnedLossOf 负责**口径**。
        */
        reportLearnedLossOf(agent, agent != nullptr ? agent->getLearnSteps() : 0,
                            teachStepsBefore);
    }

    /* reportLearnedLoss 模板的公共实现 (定义在 .cpp: 信号与曲线口径不进头文件) */
    void reportLearnedLossOf(AgentBase *agent, int learnSteps, int teachStepsBefore);

    /* ----------------------------------------------------------------
     *  ---- 对弈模式 (P0-a) 的判据与决策收尾钩子 ----
     *  只有一处实现, 决策路径与"装/拆掩码"都从这里取, 免得两处漂移。
     * ---------------------------------------------------------------- */

    /*
     * ----------------------------------------------------------------
     *  ---- 这一手"谁在学" (P0-a 的判据输入; 2026-09 统一) ----
     * ----------------------------------------------------------------
     * 为什么要把它**独立于 MatchMode** 做成一个枚举, 而不是一个 bool:
     *   对弈路径 (aiThinkForAgent) 是"替 A 方或 B 方决策", 而人机路径 (aiThink) 里
     *   AI 固定执黑 (见 process())、玩家是人 —— 同一套模式在两处的含义**本来就不一样**。
     *   原来用 `bool m_sideBeingDecided` (= "红方是否 A 方") 表达, 人机那条路根本填不出     *   这个值, 于是它只能默认 true ⇒ 人机对战**完全绕过**了对弈模式 (用户把模式设成
     *   "只对弈不学习" 之后跟 AI 下棋, AI 照常每手训练, 界面上一个字都没说)。
     *   现在两处都从**自己的实际角色**填这个值, 判据只有一份, 不会两套语义。
     */
    enum SideRole {
        SIDE_LEARNER = 0,      /* 这一手的 agent 是"学习者" (待评估/待训练那一方) */
        SIDE_FROZEN,           /* 这一手的 agent 是"冻结的对手" (被参照那一方) */
        SIDE_PURE_SEARCH       /* 纯搜索 agent: 本来就没有可训练参数 (AB 各档 / MCTS) */
    };

    /*
     * 这一手**要不要做"探索环境 + 预训练"** (第一条学习路径)。
     * 只在 SIDE_LEARNER 下允许; 人机对战里 AI 是 SIDE_FROZEN, 因此"只对弈不学习"
     * 与"评估对局"对人机**同样生效** —— 一个控件一种语义。
     * 之后再叠加界面上的"探索+预训练"开关与步数 (>0)。
     */
    bool perMoveLearningEnabled() const;
    /*
     * 第二条学习路径 (SAC 的 learnFromSearch) 这一手允不允许。
     * 口径与 perMoveLearningEnabled 完全一致 —— 两条路径必须同进同退。
     */
    bool searchLearningEnabled() const;
    /*
     * 判据本体: 该角色在当前模式下要不要学 (唯一一处实现, 上面两个只是它的两种叫法)。
     * 公开是为了让测试能直接钉住那张 role x mode 表, 不必绕道对局。
     */
    bool updateEnabledForSide(SideRole role) const;
    /*
     * 设置"这一手谁在学"。生产者只有两处 (对弈循环 / 人机 process), 都在**决策之前**
     * 写, 且与决策同线程 (对弈线程或 AI 工作线程) —— 没有并发写入。
     */
    void setSideRole(SideRole r) { m_sideRole = r; }
    SideRole sideRole() const { return m_sideRole; }
    /* 人类对战那条路里 AI 的角色 (AI 固定执黑, 见 process()) */
    static SideRole sideRoleForHumanGame() { return SIDE_FROZEN; }

    /*
     * ----------------------------------------------------------------
     *  ---- 决策到底用哪个实例 (冻结快照的**唯一**注入点) ----
     * ----------------------------------------------------------------
     * 为什么是一个模板 + 一个非模板判据, 而不是在每个 case 里写 if:
     * 决策路径有 11 个 case (见 aiThinkForAgentRaw), 每个 case 都要"拿本类型的实例"。
     * 把"要不要换成冻结实例"的判断写 11 遍, 迟早会漏一支 —— 而漏掉的表现是
     * "某个 agent 在评估模式下 B 方悄悄用常驻实例下棋", 读数上完全看不出来
     * (那正是 P0-a 里 SAC 掩码漏改一次的同类错误)。
     *
     * 模板负责 static_cast (调用方按**自己的类型**声明局部指针, 所以这里的转换一定
     * 是同一个类型 —— 冻结实例就是用该类型的构造参数建出来的, 见 makeAgentInstance)。
     * 判据在 frozenOpponentOverrideFor 里, 只有一处。
     */
    AgentBase *frozenOpponentOverrideFor(AgentType type) const;
    template <class AgentT>
    AgentT *decisionInstance(AgentT *resident, AgentType type) const
    {
        AgentBase *o = frozenOpponentOverrideFor(type);
        return (o != nullptr) ? static_cast<AgentT *>(o) : resident;
    }

    /*
     * ---- 冻结快照的生命周期 (只在 matchAgents 里用; 见头文件上面那段说明) ----
     *   freezeOpponentToSnapshot : 取快照 + 建冻结实例 (失败时把原因写进 outNote)
     *   releaseFrozenOpponent    : 删实例 + 删除临时文件 (RAII 保证一定被调)
     * 返回值: 真的建好了冻结实例。
     */
    bool freezeOpponentToSnapshot(AgentType type, QString &outNote);
    void releaseFrozenOpponent();
    /*
     * 按类型**新建**一个实例 (不登记到常驻指针上): 冻结实例用它, loadAgentModel 的
     * "实例不存在就先建" 也用它 —— 构造参数只有这一处, 与决策路径逐字一致。
     * 返回 nullptr = 这个类型没有常驻实例 (纯搜索 agent: AB 各档 / MCTS)。
     */
    AgentBase *makeAgentInstance(AgentType type);
    /*
     * 对**指定的实例**存取权重 (saveCurrentAgentModel / loadAgentModel 的公共实现)。
     * 为什么要指出实例: 冻结实例不在常驻指针上, 但它同样要能被存/载 (取快照、审计)。
     * 两者的差别只在"用哪个对象", 类型分派必须共用一份 —— 否则审计与生产会各写一套。
     */
    bool saveWeightsOf(AgentBase *inst, AgentType type, const std::string &filepath);
    bool loadWeightsInto(AgentBase *inst, AgentType type, const std::string &filepath);
    /*
     * 审计: 冻结实例此刻的权重 vs 开场快照, 逐字节比 (返回 true = 逐字节相同)。
     * 只在 setFrozenWeightAuditEnabled(true) 时由 matchAgents 调用 (要额外写一次权重)。
     */
    bool auditFrozenOpponentWeights();
    /*
     * 决策的两个收尾钩子 (把"决策 + 损失上报 + 模式掩码"收在一处)。
     *
     * 为什么要有它们: 原来每个 RL 分支各自写 `const int stepsBefore = ...; selectMove(...);
     * reportLearnedLoss(...)`, 而 SAC 系还要额外处理 learnFromSearch —— 五处重复。
     * 模式一加进来, 那种写法必然漏掉某一支, 于是"评估模式"在某些 agent 上静默失效。
     *
     * 两个都是**模板** (与 reportLearnedLoss 同一手法): getLearnSteps() / learnFromSearch
     * 只在具体 agent 上有, AgentBase 上没有这些接口 —— 一个非模板签名要么接不住它们,
     * 要么就得在基类上开洞。
     *
     *   finishDecision       : 普通 RL 分支 (PG / DQN / PPO+MCTS / DQN+MCTS / EVAB / DQNAB)
     *   finishDecisionSearch : 带 learnFromSearch 的分支 (SAC+AZ 的两支)
     */
    template <class AgentT>
    Step finishDecision(AgentT *agent, const std::function<Step()> &decide)
    {
        const int stepsBefore = agent->getLearnSteps();
        Step s = decide();
        reportLearnedLoss(agent, stepsBefore);
        return s;
    }
    template <class SACLike>
    Step finishDecisionSearch(SACLike *agent, const std::function<Step()> &decide)
    {
        const int stepsBefore = agent->getLearnSteps();
        /*
           掩码: 本模式若禁止"从自己的搜索学一次", 就在这一手内把它关掉, 决策完再还原。
           用 before 暂存原值 —— 还原回去的是**agent 自己的配置**, 不是我们改成的值,
           所以不会把用户/测试设过的 learnFromSearch=false 悄悄打开。
        */
        const bool before = agent->learnFromSearch;
        agent->learnFromSearch = before && searchLearningEnabled();
        Step s = decide();
        agent->learnFromSearch = before;
        reportLearnedLoss(agent, stepsBefore);
        return s;
    }
    /*
       ================================================================
       [2026-10] finishDecisionSearchPPO —— PPO 三支 (seq / MLP / conv) 的决策收尾
       ================================================================
       与 finishDecisionSearch 同一套收尾 (模式掩码 + 损失上报), 但"何时从搜索学一次"
       多两条 PPO 专属判据 —— 用户实测口径: "PPO agent 不勾选走子预训练, 似乎无法使得
       MOE 负载均衡, 也没有 LOSS 曲线":

         * **只在"本手没有 rollout"时追加** (m_preTrainEnabled == false):
           勾选框开着时由 rollout 那条路径学 (learnSelfPlay), 这里再追加就是每手
           两次更新, 会把既有的 rollout 读数带偏 (test_match [2.7c] 实验1 的口径);
         * **探索步数 > 0**: steps==0 是与改动前逐字相同的"不做在线学习"对照
           (chinesechess/docs/agents_design.md §10.3; test_match [2.7c] 实验2a 用 0 步断言
           "PPO 一次更新都不做"), 所以它也必须挡住决策样本。
         * 模式/角色/问对手仍走 searchLearningEnabled() (与 SAC 同一条判据)。

       打开后: 勾选框关着的对弈/人机里, PPO 每手都有一条 π_MCTS 软目标样本,
       MoE 均衡 ("finalizeMoeBatch") 与损失曲线因此不再依赖那个勾选框。
       ⚠ agent 侧的 `learnFromSearch` **默认是 false** (直接调 selectMove 的工具/
       测试行为与改动前逐位相同), 所以这里的赋值**只看判据**、不看 before;
       决策完无条件恢复 before (把界面这一手的"授权"收回去)。
    */
    template <class AgentT>
    Step finishDecisionSearchPPO(AgentT *agent, const std::function<Step()> &decide)
    {
        const int stepsBefore = agent->getLearnSteps();
        const bool before = agent->learnFromSearch;
        agent->learnFromSearch = searchLearningEnabled()
                                 && !m_preTrainEnabled.load()
                                 && m_preTrainSteps.load() > 0;
        /*
           [2026-11 Q2] "记录"与"学习"解耦 —— 但两者的闸门**不是同一条**:
             * 学习 (`learnFromSearch`) 的判据是 `searchLearningEnabled()`
               (模式 × 角色 × 是否在问对手, 见 updateEnabledForSide);
             * 记录 (`recordDecisionSamples`) 的判据只有两条:
               ① **不在问对手**（问对手时那一步不是学习方的决策）;
               ② **不是 MATCH_NO_LEARN**（那个模式的契约是"只对弈不学习",
                  连样本都不该积攒, 否则"纯对照"就不纯了）。

           为什么记录要比学习宽一档（照 SACAZ 那一支的口径, 见
           chessboard_agentfactory.cpp:209-218）:
             * `MATCH_EVAL` 下 AI 那一侧是 SIDE_FROZEN ⇒ `searchLearningEnabled()` 为假,
               但**样本仍然要记** —— 否则人机对局在评估模式下结束, 输赢又被丢掉;
             * 记录本身**不碰优化器**（只多一次编码 + 一次 π 拷贝）, 所以它不会让
               评估比分失去可比性, 也不会让"冻结"失效。
        */
        const bool beforeRecord = agent->recordDecisionSamples;
        agent->recordDecisionSamples = (m_opponentQueryDepth == 0)
                                       && (m_matchMode.load() != MATCH_NO_LEARN);
        Step s = decide();
        agent->learnFromSearch = before;
        agent->recordDecisionSamples = beforeRecord;
        reportLearnedLoss(agent, stepsBefore);
        return s;
    }
    /*
     * 诊断计数: 本次对局里"因为模式而被禁止更新"的次数 (每手最多一次)。
     * 为什么需要它: 模式生效与否**在读数上极难分辨** —— "B 侧更新 20 次而不是 40 次"
     * 既可能是"掩码关掉了一条路径", 也可能是"另一条路径本来就没触发"。只有把闸门
     * 被踩下的次数直接数出来, 才能区分这两种情况 (第一版 [2.7d] 就卡在这里)。
     */
    std::atomic<int> m_matchLearningBlocked{0};
    /*
     * ---- 人机终局通道的接线读数 (2026-09, 见 notifyHumanGameEnd) ----
     *
     * 为什么这两个计数必须有 (与上面 matchLearningBlocked 同一条理由):
     *   "终局反馈交出去了没有"**在读数上分辨不出来** —— agent 收到 −1 之后什么都不会
     *   打印, 而"没收到"在界面上长得一模一样: 棋局照样结束、比分照样对。
     *   于是接线写错 (调早了/调晚了/漏了某个终局点) 的表现是**完全静默**的。
     *   把"交出去了几次 / 该交而没交几次"直接数出来, 才分得清:
     *     * fed > 0                : 这条通道真的在工作;
     *     * missed > 0 且 fed = 0  : 通道在, 但一次也没交出去 (模式闸门 / 没有实例 /
     *                                没有可挂的样本);
     *     * 两个都是 0             : 这一局还没结束 (或者压根没走到终局点)。
     *   missed 的口径 = "终局发生了, 但学习回路没拿到东西", 四种原因各有一条日志
     *   (模式不允许 / 这个 agent 类型没有这条通道 / 还没有实例 / 没有可挂的样本) ——
     *   计数告诉你"有没有漏", 日志告诉你"漏在哪一处"。
     */
    std::atomic<long long> m_humanEndFed{0};
    std::atomic<long long> m_humanEndMissed{0};
public:
    int matchLearningBlockedCount() const { return m_matchLearningBlocked.load(); }
    long long humanEndFedCount() const { return m_humanEndFed.load(); }
    long long humanEndMissedCount() const { return m_humanEndMissed.load(); }

    /*
     * ================================================================
     *  [2026-10] 人机终局反馈把当前 agent 归到哪一类 (可测的唯一入口)
     * ================================================================
     * 为什么把这件事从 `notifyHumanGameEnd` 里提出来做成一个纯函数:
     *   这条判断原来内联在日志分支里, 于是它**错了也没人能钉住** —— 而它确实错过:
     *   2026-10 用户看到的那行
     *     "[human] 终局 红胜 (人赢了): PPO+MCTS 没有终局通道 (纯搜索 / 终局值随 rollout
     *      进池的那几支), 无需反馈"
     *   把 PPO+MCTS 与纯搜索并列 —— 而 PPO **在学** (每一手 `exploreAndTrain` ->
     *   `learnSelfPlay`), 那句"无需反馈"读起来像"这一局白下了"。
     *   提出来之后, `test_match [2.21]` 能直接对每一种 agent 类型断言它归哪一类, 而不是
     *   靠读日志猜。
     *
     * 三类的区别是**机制**上的, 不是措辞上的:
     *   * PureSearch          : 没有可训练参数 (AB 各档 / MCTS) —— 反馈无意义;
     *   * RealDecisionSample  : 池里存了"真实决策样本", 终局可以挂上去 (SAC 系三支 +
     *                           DQN+MCTS MoE)。**这是唯一"接得住"的一类**;
     *   * RolloutTrained      : 在学, 但学习发生在自对弈/rollout 里 —— 人机里"结束这一局
     *                           的那一手是**人**走的, 而它没有可挂的样本, 于是真实胜负只能
     *                           经自举 `-V(s')` 与后续 rollout 间接进入回路
     *                           (PPO 系 / DQN / DQN+AB / EVAB / SAC 还原版两支)。
     */
    enum HumanEndChannel {
        HUMAN_END_PURE_SEARCH = 0,   /* 纯搜索: 没有可训练参数 */
        HUMAN_END_REAL_SAMPLE,       /* 有"真实决策样本"可挂 -> notifyGameResult 会接住 */
        HUMAN_END_ROLLOUT            /* 在学, 但样本来自 rollout, 没有可挂的样本 */
    };
    static HumanEndChannel humanEndChannel(AgentType type);
private:
    /*
     * 当前这一手在替谁决策 (对弈里 "这一手是 A 方还是 B 方"; 人机里 AI 固定是冻结方)。
     * 由对弈循环与 process() 在**决策之前**写 (同线程, 无并发写)。
     */
    SideRole m_sideRole = SIDE_LEARNER;

    /* ---- 后台训练线程的"暂停" (P0-b) ---- */
    /*
     * 为什么必须能暂停: 后台训练每轮把 clone 的权重**同步回主 agent** —— 而对弈用的
     * 就是这个主 agent。于是"评估对局 / 只对弈不学习"这两个声称冻结的模式下, 权重
     * 仍会在局与局之间被后台线程换掉 (报告写"双方都不学", 读起来却像权重也是固定的)。
     * 冻结必须包含**权重不变**, 否则 chinesechess/docs/agents_design.md §10.3 第 7 条那个
     * "预训练 = 0 的对照" 口径根本不成立。
     *
     * 实现选择 (为什么不是 stop/start 线程): 对弈本身跑在后台线程上, 从那里 stop 会
     * join 自己 → 死锁; 而且 stopBackgroundTraining 与关窗路径会并发调用。
     * 这里用"标志 + 条件变量": 训练线程在**每轮开头**等 (以及收尾同步前再确认一次),
     * 对局结束时唤醒。线程生命周期完全不变, 任何线程都能安全 pause/resume。
     */
    std::atomic<bool> m_bgPaused{false};
    std::mutex m_bgPauseMutex;
    std::condition_variable m_bgPauseCv;

    /* ---- B 方权重快照 (P0-b 收尾; 语义见头文件上面那段) ---- */
    /*
     * 冻结实例本身。**唯一**的读取点是 frozenOpponentOverrideFor (决策路径每手查一次),
     * 写入点是 freezeOpponentToSnapshot / releaseFrozenOpponent —— 只有对弈线程会碰它
     * (matchAgents 只被一条线程调用), 且全程在 m_agentMutex 的决策段内被使用。
     */
    AgentBase *m_frozenOpponent = nullptr;              /* 非空 = 冻结生效 */
    AgentType m_frozenOpponentType = AGENT_ALPHABETA;   /* m_frozenOpponent 的类型 */
    std::string m_frozenSnapshotPath;                   /* 开场快照文件 (前缀) */
    std::string m_frozenAuditPath;                      /* 审计文件 (前缀) */
    bool m_opponentSnapshotEnabled = true;              /* 见 setOpponentSnapshotEnabled */
    bool m_frozenWeightAudit = false;                   /* 见 setFrozenWeightAuditEnabled */
    /*
     * "B 方实际用快照实例走了多少手" (诊断; 由 frozenOpponentOverrideFor 累加)。
     * 决策路径上的计数用 atomic: 它是 const 方法里累加的, 而 const 方法可能被
     * GUI 线程(自检/报告)与对弈线程同时调用 —— 与 m_matchLearningBlocked 同一手法。
     */
    mutable std::atomic<int> m_frozenDecisions{0};

    /* ---- P1: 对手参数 (语义见 public 段那一大段说明) ---- */
    bool m_opponentInRollout = false;      /* 默认关: 行为与改动前逐字相同 */
    /*
       奖励方法开关: **默认 false = 旧奖励**（用户口径: 保留旧的）。
       见上面 setDynamicRewardEnabled 的说明 —— 它不是棋力旋钮, 而且"杀将"那一半
       在当前训练协议下没有样本（done=0）。
    */
    bool m_dynamicReward = false;
    int m_opponentRolloutPlies = 1;        /* 打开时每次探索最多问对手几手 */
    std::atomic<int> m_opponentQueryCount{0};
    std::atomic<int> m_opponentQueryUnmatched{0};
    /* "问对手时的学习被拦下"的次数 (见 public 段 opponentQueryLearnBlockedCount) */
    mutable std::atomic<int> m_opponentQueryLearnBlocked{0};
    /*
     * 这一手的**对手**是哪个 agent 类型 (对局循环每手在 setSideRole 旁边填一次)。
     * 为什么要有它: preTrainThenDecide 只知道"正在替谁决策", 而对手参数要的是**另一边**
     * 的类型; 由 playMatchGame 填是唯一知道 A/B 与红黑对应关系的地方。
     * AGENT_MCTS 兼作"没有对手"的哨兵 (人机对战 / 未开局时)。
     */
    AgentType m_rolloutOpponentType = AGENT_MCTS;
    /*
     * 查询深度 (P1): "现在是学习方的探索在问对手"期间 > 0。
     * 两个用途, 都是防嵌套/防偷学:
     *   * preTrainThenDecide 在查询期间直接返回 (不许对手在被问时自己再探索/训练);
     *   * searchLearningEnabled() 在查询期间返回 false (SAC 的 learnFromSearch 那条路)。
     * 用 int 而不是 bool: 对手查询是完全可能重入的 (以后若给对手也开对手参数),
     * 那时 > 1 仍然表示"深处不许学", 语义不用改。
     */
    int m_opponentQueryDepth = 0;
    /*
     * 问对手一次着法 (P1)。
     * ⚠ 只能在**已经持有 m_agentMutex** 的决策路径里调用 (它走 decideOnEnvRawLocked,
     *   那个函数内部逐 case 再拿同一把锁 —— 从锁外调用才会死锁, 从锁内调用是安全的
     *   前提: preTrainThenDecide 的所有调用点都在决策分支的锁内)。
     * 返回的 Step 无效 = 问不到 (此时调用方回退自对弈)。
     */
    Step opponentStepForRollout(AgentType type, int turn);
public:
    /*
     * 暂停 / 恢复后台训练 (P0-b)。**public**: 对弈线程要用 (matchAgents 里的 RAII 守卫
     * 是个局部结构体, 拿不到 private 成员)。
     *
     * pauseBackgroundTraining 返回后保证: 后台线程**不再改动主 agent 的权重**
     * (它要么还没开始新一轮, 要么正持有主 agent 的锁做收尾同步 —— 本函数会等那把锁,
     *  并且在锁内复查暂停标志, 所以"在飞的那一轮"不会再写)。
     * resumeBackgroundTraining 唤醒它继续。
     */
    void pauseBackgroundTraining();
    void resumeBackgroundTraining();
    /* 后台训练线程此刻在不在跑 (测试与界面用; 见 [2.7f]) */
    bool isBackgroundTrainingRunning() const { return m_bgTraining.load(); }

    /*
     * ---- 后台训练**此刻会不会改动主 agent 的权重** (P0-b 收尾) ----
     *
     * 为什么除了 isBackgroundTrainingRunning 还需要它: 线程在跑 ≠ 它在改权重。
     * 有两种情况线程活着但不写权重:
     *   ① 显式的 pause (对弈用 RAII 包住整场, 见 matchAgents);
     *   ② **对弈模式不是"训练对局"** —— 评估/只对弈模式声称冻结, 而冻结必须
     *      包含"权重不变", 所以后台训练在这两种模式下**整体停摆** (不再同步权重回
     *      主 agent), 不只是"对局那一手不学"。
     *
     * 为什么 ② 不能只靠"对弈期间 pause 一下"(P0-b 第一版就是这么做的, 不够):
     *   * **人机对战那条路不在 matchAgents 里** —— 用户把模式设成评估/只对弈, 然后
     *     跟 AI 下棋, 后台训练照样在局中把 AI (= 冻结的 B 方) 的权重换掉;
     *   * **局与局之间**也在改: 一场 4 局的评估, 局间的后台同步会把 B 方的权重换掉,
     *     于是"每一局面对的对手都不同", 比分照样不可归因。
     * 所以判据放在**模式**上 (它本来就是"这一场学不学"的唯一权威开关), 由训练线程
     * 每轮开头 + 写权重前各判一次。
     */
    bool isBackgroundTrainingPaused() const;
    /*
     * 上一条的第二半: "因为模式"而被跳过的轮数 (诊断用)。
     * 没有它, 界面上"后台训练好像没动静"既可能是模式拦住了、也可能是线程根本没起来,
     * 两者读数相同而原因完全不同 (与 matchLearningBlockedCount 同一条理由)。
     */
    int backgroundRoundsSkippedByMode() const { return m_bgRoundsSkippedByMode.load(); }

    /*
     * ================================================================
     *  ---- 行为克隆 (BC): 对局/人机里"顺便"克隆**下拉框选定的 AB** (2026-10) ----
     * ================================================================
     *
     * 用户口径 (2026-10, 原话): **"行为克隆勾选框改成下拉框选择要克隆的 abagent，
     * 与将要对弈的对方 agent 或者人类棋手无关，训练的时候参考下拉框选择的 abagent
     * 的决策进行行为克隆训练"**。
     *
     * 于是: **老师由下拉框选**, 与"这一场的对手是谁"彻底解耦 —— 对手是 AB 的某一档、
     * 是别的 agent、还是**人**, BC 都照常进行。与上一版口径的差别是根本性的:
     *
     *   上一版: 老师 = **对面的那个 AB** ⇒ 只有"一边 AB + 一边可训练 agent"时才可用,
     *           而且一场只能克隆对面那一档 (对手换成 MCTS, 整个功能就不可用了);
     *   这一版: 老师 = **下拉框里那一档 AB**, 学生的每个局面都由它现场搜一手当标签。
     *
     * ---- 样本定义 (这是本机制的全部要点) ----
     * **学生要走的每一个局面** (= 轮到学生走棋、还没落子的那一刻) 是一条样本:
     *   * 状态/动作一律用**学生自己**的编码口径 (encodeStateFor + stepToActionIdx,
     *     两者同一个 color) —— 与 `train_bc` / `bcagent.hpp` 完全同一套, 所以两条路的
     *     样本定义不可能漂移;
     *   * 标签 = **下拉框那一档 AB 在这个局面上搜出来的那一手**: 在**局面副本**上现场跑
     *     `ABAgent(depth)`, 既不碰学生手里的棋盘、也不碰对局棋盘、更不需要额外加锁;
     *   * 于是"克隆"与"对弈/人机"是同一次运行, 不需要任何单独的 BC 入口。
     *
     * ⚠ 与上一版相比,**取样的轮次换了** (必须写清楚, 因为读数会跟着变): 上一版取的是
     *   "**对手(AB)**走的那一手", 这一版取的是"**学生**走的那一手所在的局面"。理由是
     *   上面的解耦: 老师不再是场上的人, 就没有"对手那一手"可抄; 而"学生自己的局面"
     *   本来就是它真要做决策的那个分布 (BC 的标准口径, 也避免在分布之外学)。
     *
     * ---- 节奏与口径 ----
     *   * **学生每走一手** => 一条样本 + **一次** actor 更新: 批 = 缓冲区里最多
     *     `kBcBatch` 条 (不足就用全部)。不攒够 64 条再更新: 一局只有几十手,
     *     等攒够就等于这一局白克隆;
     *   * 缓冲区上限 `kBcBufferCap` (FIFO), 于是"越近的局面权重越大"这件事是显式的;
     *   * 学习率 `kBcLr` 与命令行工具的默认一致 (0.002), RMSProp 逐张量归一化 ⇒
     *     "每手一次更新"的位移是有界的 (不是"一局下来权重跑飞");
     *   * **只在"训练对局"模式下生效**: 评估/只对弈模式声称"权重不变", 而 BC 是学习 ——
     *     让它在那两种模式下偷偷改权重, 正是 P0-b 修掉的那类静默失效。
     *
     * ---- 三条与既有约定对齐的行为 ----
     *   1. **只改内存里的权重**: 与"对弈期间不落盘"同一条口径, 唯一落盘点是退出。
     *   2. **不独占 agent**: 更新发生在"已经落子、下一手决策之前"的空档里, 只短暂持有
     *      `m_agentMutex` —— 不像"单独跑一次 BC"那样要整段占住几分钟。老师的 AB 搜索
     *      在任何锁之外完成 (只用副本), 见 bcOnStudentMove。
     *   3. **读数是"这一场/这一局"的累计**: 对局每场归零一次, 人机那条路**每局**归零
     *      一次 (那里没有"场"这个概念), 都写进自检面板。
     */
    /* 这个 agent 类型能不能做 BC 的学生 (PPO 三支 + SAC 三支; 见 bcSupported 的判据) */
    static bool bcSupported(AgentType type);
    /*
     * 这个 agent 类型能不能报**标量 V(s)** —— 价值评估曲线 (EV/校准) 的采样前提。
     * 只有 PPO 那几支 (seq / mlp / conv): 它们的 critic 就是 V(s); SAC 三支的批评家是
     * Q(s,a) (目标不同), 拿 Q 冒充 V 会让 EV 的含义变掉, 所以那边明确"没有这条读数"
     * (界面上说明原因)。
     */
    static bool valueProbeOfSupported(AgentType type)
    {
        return type == AGENT_PPOMCTS || type == AGENT_PPOMCTS_MLP
               || type == AGENT_PPOMCTS_CONV
               /* [2026-10 第五轮] 新骨干的 critic 同样是标量 V(s) (同一个类) */
               || type == AGENT_PPOMCTS_SEQMLP
               /* [2026-10 第五轮] token 级 MoE 的 critic 同样是标量 V(s) (同一个类) */
               || type == AGENT_PPOMCTS_TOKMOE
               /* [2026-10 第五轮 · 下一步实验] 无路由对照臂的 critic 同样是标量 V(s) */
               || type == AGENT_PPOMCTS_SEQPLAIN
               /*
                  [2026-11 补齐] 下面三支**结构上同样是 `Tanh(h) -> Linear(1)` 的标量 V(s)**,
                  但以前漏在这张门禁清单里 —— 后果是界面按 `valueProbeOfSupported` 门禁
                  (`chessboard.cpp` 里 `valueProbeOn` 那一处) **静默关掉**它们的价值校准曲线:
                  不报错、不提示, 只是那一支永远没有 VALUE 读数。
                  这不是"新支才有的问题": MLP+思维链 与 共享trunk 两支从加进枚举那天起就漏了。
                  ⇒ 以后新增 PPO 骨干**必须同时**改三张表: `valueProbeOf` 的 switch、
                    这张门禁、以及 `agentHasLearningRewardTable`。
               */
               || type == AGENT_PPOMCTS_MLP_COT
               || type == AGENT_PPOMCTS_TOKMOE_SHARED
               || type == AGENT_PPOMCTS_MLP_KILL
               || type == AGENT_PPOMCTS_TOKMOE_KILL
               /* [2026-12] 循环深度 (seq-loop) 的 critic 同样是标量 V(s) (同一个类) */
               || type == AGENT_PPOMCTS_SEQLOOP
               /* [2026-12-18] MoE conv2d+ResNet 专家 + 思维链: 同一个类的 critic, 同样是标量 V(s) */
               || type == AGENT_PPOMCTS_CONV_MOE_COT;
    }
    /*
     * 这一对选手**能不能**开"对局中克隆": 只要**至少一侧**是能做 BC 的学生就行 ——
     * 老师由下拉框选, 与对手是谁无关 (这正是 2026-10 的口径)。两侧都能做学生时
     * **两边各在自己的局面上克隆**。
     * 界面据此启用/禁用那个下拉框, 并把原因写在提示里 (与库里同一份判据)。
     */
    static bool bcHasStudent(AgentType a, AgentType b);
    /*
     * 老师深度 = 下拉框里那一档 Alpha-Beta 的搜索深度; **0 = 关** (默认)。
     * 1/2/3/4 分别对应界面上的 Alpha-Beta L1/L2/L3/(深度=4) 四档 —— 深度与档位在本
     * 工程里一一对应 (abDepthOf 是唯一来源), 所以只存一个 int: 少一个"开关与档位
     * 可能不一致"的状态。
     */
    int bcTeacherDepth() const { return m_bcTeacherDepth.load(); }
    /*
       [2026-12-25 用户口径] "**行为克隆走 SFT，行为克隆关闭走 RL**"
       ----------------------------------------------------------------
       这个 setter 现在**同时**决定"训练用哪套策略目标" (见 PPOMCTSAgent::setBcTrainingHint):
         深度 > 0 (行为克隆开) ⇒ `policyObjective = Distill` (**SFT**: 监督蒸馏);
         深度 = 0 (行为克隆关) ⇒ `policyObjective = ClippedPpo` (**RL**: 真 PPO) +
                                 量到有效的那一配 (搜索根 Q 基线 / β=1 / 丢弃 A<0 / λ=0.95)。
       为什么写在 setter 里而不是每个训练入口各写一遍: BC 开关是**单一来源**, 而训练入口有
       十几处 (主 agent 在线学习 + 12 个后台训练 clone) —— 逐个接线必然漏一处, 那就是
       "旋钮打错边、静默没生效"的老坑。实现上它只是给 PPOMCTSAgent 的进程级 hint 赋值,
       后者在**训练入口**才被读, 决策热路径不受影响。
       定义在 chessboard_bc.cpp (行为克隆那个 TU)。
    */
    void setBcTeacherDepth(int depth);
    /* 现在的"策略目标 + BC 状态"一行话 (日志 / 自检面板 / 测试都读它) */
    QString ppoTrainingObjectiveLine() const;
    /*
     * ---- [2026-10] 软目标开关 (用户问题: "不直接使用 onehot 通过 abagent 计算概率
     *      分布再进行行为克隆是否会更好?") ----
     *
     * true  => 老师给的是**多深度一致性的分布** (深度 1..D 各投一票, 票数/D 当概率),
     *         目标熵 H(t) > 0, 损失 = 合法集上的交叉熵 (其下界就是 H(t));
     * false => 老师只给最深那一层的一手 (one-hot), H(t) = 0, 损失 = 掩码 NLL。
     * 同样是 atomic 的理由与 `m_bcTeacherDepth` 相同 (GUI 线程写, 对弈/人机线程读)。
     *
     * ⚠ 默认 **关**: 实测 (4000 局面 / 深度 3 / 8 epoch / **4 个种子**成对比较, 见
     *   chinesechess/docs/behavior_cloning_2026_10.md §9) 两个指标**方向相反** —— 可比口径
     *   **留出 KL (CE − H(t)) 4/4 个种子都更低** (均值 2.379 → 1.866), 而硬口径
     *   **留出 top-1 略低** (38.59% → 36.78%, 3/4 个种子; 单种子符号不一致 ⇒ 只能算"没变好"),
     *   `train−留出` 差 4/4 都更小 (0.427 → 0.280), 策略熵不塌, 代价约 +12~14% 打标签时间。
     *   所以它是"可选开关"而不是新默认 —— 把默认换掉等于**悄悄换掉所有人读数的口径**
     *   (软目标的 CE 与 one-hot 的 CE 不是同一把尺), 与"动态奖励 / 对手入训"同一个口径。
     */
    bool isBcSoftTarget() const { return m_bcSoftTarget.load(); }
    void setBcSoftTarget(bool on) { m_bcSoftTarget.store(on); }
    /*
       [2026-10-16 用户口径] 连败自动克隆的阈值与状态 (默认 5; 见 m_bcAutoStreak 的说明)。

       为什么把阈值做成可写: 它是"多久算输惨了"这一个**判据**, 而与棋力无关 ——
       写死的话, 想验证"触发之后到底有没有用"就只能改代码重编 (本工程反复吃过
       "判据不可注入 ⇒ 只能靠改源码做实验"的亏)。默认值仍是用户口径的 5, 一个字没变。
    */
    int bcAutoLossThreshold() const { return m_bcAutoThreshold.load(); }
    void setBcAutoLossThreshold(int n) { m_bcAutoThreshold.store(n > 0 ? n : 1); }
    bool isBcAutoCloningActive() const { return m_bcAutoActive.load(); }
    int bcAutoEngagedCount() const { return m_bcAutoEngagedCount.load(); }
    /* 深度 -> 显示名 (唯一来源: 界面下拉框、对局报告、面板全都用这一份) */
    static QString bcTeacherName(int depth);
    /*
     * 最近一次"对局中克隆"的报告 (纯文本, 多行; 没跑过时为空)。
     * 界面把它拼进"模型自检"面板 —— 那个面板回答的正是"这个模型值不值得继续训",
     * 而 BC 的读数 (样本数 / 更新次数 / CE / 口径自检) 属于同一类问题。
     * 拼进面板而不是新加控件还有一个具体的理由: 中间那一列没有滚动区, 少一个视图
     * 就少一类"看不见"的坑 (见 mainwindow.ui 里那段说明)。
     */
    QString bcReportText() const;

    /*
     * ================================================================
     *  ---- P1: 让对手的棋进入训练数据 (exploreAndTrain 的对手参数) ----
     * ================================================================
     *
     * 用户口径: "对手的棋仍然不进训练数据 (exploreAndTrain 没有对手参数) —— 模式解决的
     * 是'能不能归因', 不是'能不能从对手身上学'"。
     *
     * 机制: 学习方每手决策前的探索 (rolloutFromCurrent) 原来是**纯自对弈** ——
     * "对手那一半"也由学习方自己的策略采样。打开这个开关后, 探索里轮到对手的那些手
     * 改问**真实对手**: 同一个 AgentType 在**同一个局面**上的决策协议, 与它对局时走的
     * 是同一条代码 (decideOnEnvRawLocked)。于是学习方的样本落在"被真对手应手之后的
     * 局面"上, 回报也带着对手的影响 —— 这就是"从对手身上学"的内容。
     *
     * 四条必须写清的边界 (否则这个开关会被误读成"从对手身上学"的万能药):
     *   1. **对手的着法不记成学习方的样本** (理由见 aiagent.h 的 OpponentPolicy):
     *      自对弈里那一半是学习方自己采样的, 换成真对手就会变成"off-policy 却打着
     *      on-policy 标签" —— 对 REINFORCE/PPO 是实打实的偏差。所以只推进局面。
     *      (唯一的例外是 EVAB: 它的样本是"局面 -> 价值", 与谁选的动作无关, 见那边的注释。)
     *   2. **对手在被问到时不许学习**: 问一次对手 = 走一次它的决策协议, 而 SAC+AZ 的
     *      selectMove 里带着 learnFromSearch 那条更新路径 —— 不拦住的话, "问对手一手"
     *      会让对手在**学习方的探索过程中**悄悄更新一次 (读数上天翻地覆, 而且嵌套).
     *      拦住有两层: preTrainThenDecide 在查询期间直接跳过; searchLearningEnabled()
     *      在查询期间返回 false (那条路径的掩码就走它)。
     *   3. **只在对弈里有对手**: 人机对战没有"对手的策略" (人是人), 那条路保持自对弈。
     *   4. **默认关闭, 而且有手数预算**: 问一次对手 = 一次完整决策 (SAC+AZ 实测 2.3 s/手),
     *      而一次探索要滚几十手。默认 0 = 行为与改动前逐字相同; 打开时默认只问最前面
     *      1 手 (即"对手对学习方第一步的应手"), 这是"能负担 + 有意义"的那个点。
     *
     * ⚠ 口径提醒 (为什么默认关闭): 价值/策略目标从此**条件化于这个对手**。
     *   同一份权重里混进"对不同对手"的数据时, V(s) 学的是平均值 —— 那是"对手特征没进
     *   状态"的必然后果 (见 AGENT_ALPHABETA 的注释与 docs 里的待办)。
     *   所以它适合"专门练一个对手"的场景, 而不是无脑常开。
     */
    void setOpponentInRolloutEnabled(bool on) { m_opponentInRollout = on; }
    bool isOpponentInRolloutEnabled() const { return m_opponentInRollout; }

    /*
       ================================================================
       [2026-09 奖励方法开关] setDynamicRewardEnabled —— 界面上的"动态奖励"
       ================================================================
       用户口径: **保留旧的奖励方法**（默认就是它），新的那一套只在显式打开时生效。

         * `false`（默认）= **旧奖励**：`rewardShape = 0`
           —— 即时 = 材质 × REWARD_MATERIAL_COEF(0.1) + 每步代价；终局 = 引擎真值 ±1。
           这一支**一个字都没动**，历史读数与它对得上。
         * `true` = **动态奖励**：`rewardShape = 3` + 出厂参数
           （`mateScoreMode = 0` 三因子等权 / `matRewardBoost = mateRewardBoost = 0.5`）
           —— 按局面评估 e 在"吃子 / 杀将"之间分配一个**固定预算**（两个倍数之和恒 2.5）。
           见 `src/sacazagent.h` 的 `rewardShape = 3` 一节与
           `chinesechess/docs/sacmoetb_pos_reward_2026_09.md`。

       三条必须先说清的边界（否则这个开关会被读成"变强的旋钮"）:

         1. **它不是棋力旋钮，本轮实测也没有量出棋力差别**
            （`chinesechess/docs/sacmoetb_pos_reward_2026_09.md` §9 四条臂全部落在噪声里；
            `chinesechess/docs/sacmoetb_independent_classes_2026_09.md` §8 是界面读数复核）。
         2. **"杀将"那一半目前是死的**：实测自对弈训练里 `done` 样本 = 0
            （一局走到手数上限被截断，截断那一步 `done` 仍为 false），而终局倍率只作用在
            `terminalReward()` 上 ⇒ 打开这个开关**实际只改到"吃子那一半"**。
            "后期重杀将"要真起作用得先让训练见到终局（那份文档 §10.3）。
         3. **它改变训练出来的权重**：两套奖励训出的不是同一个东西。所以要它和
            "从哪份权重起训"一起记录，否则会出现"棋力对不上训练量"。

       实现: 四个旋钮都是**普通成员**（不是建网期参数），所以开关随时可改、对**已建好的
       实例当场生效**；本函数遍历当前存在的 SAC 实例写一遍，新建实例时
       （`createSACAZAgent` / `createSACAZMoETbAgent` / `createSACAZMoEMlpAgent`
       以及后台训练的 clone）也会按当前值写一遍。
       **59e5233 还原版 (SACAZLegacyAgent) 不受影响** —— 它连这几个成员都没有。
       ================================================================
    */
    void setDynamicRewardEnabled(bool on);
    bool isDynamicRewardEnabled() const { return m_dynamicReward; }
    /* 每次探索最多问对手几次 (夹到 >= 0; 0 = 不问, 即使开关是开的) */
    void setOpponentRolloutPlies(int n) { m_opponentRolloutPlies = (n > 0) ? n : 0; }
    int getOpponentRolloutPlies() const { return m_opponentRolloutPlies; }
    /*
     * 诊断: 到目前为止**问过对手多少次**、其中多少次它没给出可用着法 (无效 Step)。
     * 没有这两个数, "开了开关"与"开关真的生效"在读数上完全一样 —— 而本工程最怕的
     * 就是这种静默失效 (与 matchLearningBlockedCount 同一条理由)。
     * (另一类回退 —— "给出的着法不在当前合法集里" —— 由探索侧的 OpponentPolicy.unmatched
     *  计数, 它会出现在探索说明里; 两处分开是因为一个发生在取着法时, 一个发生在用它时。)
     */
    int opponentQueryCount() const { return m_opponentQueryCount.load(); }
    int opponentQueryUnmatchedCount() const { return m_opponentQueryUnmatched.load(); }
    /*
     * 第三个数: "问对手这一手时, **本来会发生的学习**被拦下"的次数。
     * 为什么必须有它: 上面那个"对手没上报损失"的断言有两种解释 —— ① 被拦住了;
     * ② 那条学习路径本来就没触发 (例如池子不够一个批)。两者读数一样而含义完全不同,
     * 与 [2.7d] 里"闸门踩下次数"是同一条理由。
     */
    int opponentQueryLearnBlockedCount() const
    {
        return m_opponentQueryLearnBlocked.load();
    }

    /*
     * ================================================================
     *  ---- B 方冻结成一份**权重快照** (P0-b 收尾, 2026-09) ----
     * ================================================================
     *
     * 用户口径 (原话): "也没把 B 方冻结成一份权重快照 (现在冻结的只是'学习', 不是
     * '权重')".
     *
     * 洞的形态 (为什么会漏): MATCH_EVAL 之前只做了一件事 —— **禁止 B 那一手学习**
     * (updateEnabledForSide 的 role x mode 表)。可 A 与 B 可以是**同一个 agent 类型**,
     * 而常驻实例**每个类型只有一个** (m_sfXXX): 于是 "A 学" 与 "B 用" 是**同一张网**。
     * A 每学一次, B 的棋力当场就变一次 —— 一局之内 B 都在漂移, 比分不可归因。
     * 这正是"局内非平稳"的第二个来源 (第一个是对手在学, 已由 P0-a 的模式解决;
     * 第三个是后台训练, 已由 isBackgroundTrainingPaused 解决)。
     *
     * 修法: 评估模式开场时, 把 B 方当时的权重**取一份快照**, 并用这份快照单独建一个
     * **冻结实例**; 对局期间 B 那一手走的就是这个实例 (见 decisionInstance)。
     *   * 快照在**对局循环之前**取 (A 还没学过一次) —— 它是"开场权重"的字面定义;
     *   * 冻结实例**没有任何写入路径**: B 那一手不学习 (模式闸门), 后台训练已停摆,
     *     A 学的是常驻实例 (另一个对象)。三条合起来 ⇒ B 的权重逐字节不变。
     *   * 只有 `typeA == typeB` 时才需要它: 类型不同时 A 与 B 本来就是两个对象,
     *     A 的学习写不到 B 身上 (报告里会把这两种情况分开写清)。
     *
     * 为什么不做成"每场都建一个冻结实例": B 方的模型可能是 3 x 146 MB, 每场多写一次
     * 快照 (十几秒) 换来的只是"把一个已经成立的结论再证一遍"。类型不同时报告里写明
     * "B 与 A 不是同一个实例 ⇒ 权重无写入路径", 这比多花十几秒更有信息量。
     *
     * 逐字节审计 (可选, setFrozenWeightAuditEnabled): 对局结束时把**冻结实例**当前的
     * 权重再存一份, 与开场快照逐字节比对, 把结果写进对局报告。它是给测试与"要证据"
     * 的场合用的: 逻辑上冻结实例不可能被写, 而"不可能"必须能被量出来 (本工程的口径)。
     * 默认关闭 —— 它要额外写一次权重文件 (SAC+AZ 系约十几秒)。
     */
    bool isOpponentSnapshotEnabled() const { return m_opponentSnapshotEnabled; }
    void setOpponentSnapshotEnabled(bool on) { m_opponentSnapshotEnabled = on; }
    void setFrozenWeightAuditEnabled(bool on) { m_frozenWeightAudit = on; }
    /* 上一场评估对局有没有真的把 B 方冻到快照实例上 (报告与测试用) */
    bool isOpponentFrozenToSnapshot() const { return m_frozenOpponent != nullptr; }
    /* 冻结实例此刻的 AgentType (没有冻结实例时无意义; 见上一条) */
    AgentType frozenOpponentType() const { return m_frozenOpponentType; }

    /* ---- 思考过程可视化 (全部只在 GUI 线程读写, 除了 m_thinkGeneration) ---- */
    void initThinkVisuals();
    /* 棋盘顶部那条状态提示的矩形 (只看这块重绘, 不重画整个棋盘) */
    QRect thinkingOverlayRect() const;
    void drawThinkingOverlay(QPainter &painter);
    /* 发阶段信号时带上"对弈 2/4 局 · 第 17 手"之类的前缀 */
    void emitStage(const QString &stage);
    QString stagePrefix() const;
    /* "开局"会 +1, 用来丢弃"思考途中被重开"的那一步棋 */
    std::atomic<unsigned> m_thinkGeneration{0};
    std::atomic<int> m_selfPlayMoveNo{0};
    QTimer *m_animTimer = nullptr;         /* 状态条动画, ~25 fps */
    int m_animPhase = 0;
    QElapsedTimer m_thinkClock;            /* 本轮思考的实时计时 */
    QString m_thinkStage;                  /* 当前阶段文字 */
    QTimer *m_busyClickTimer = nullptr;    /* "思考中点击已被忽略"提示的消退计时 */
    bool m_busyClickSeen = false;

    /* ---- Agent 对弈状态 (对弈线程写, 状态条/前缀读, 故用 atomic) ---- */
    std::atomic<bool> m_matchRunning{false};
    std::atomic<bool> m_matchAbort{false};
    /*
       ---- 对弈期间的权重不落盘 (2026-10): 两个作用域, 取或 ----
       m_playDivertMatch: matchAgents 整场 (RAII 置位/清除, 三条退出路径都走)
       m_playDivertHuman: 人机那一局 (reset()/"玩家走子"置位, 终局清除)
       为什么不是"一个引用计数": 计数要配对, 而"对弈跑到一半玩家按开局/人机终局"
       这类交叠里, 配对错误的表现就是"改道提前解开" —— 那等于这条口径静默失效。
       两个布尔取或没有配对问题。两者都只在 GUI 线程 / 对弈线程的变化点写。
    */
    std::atomic<bool> m_playDivertMatch{false};
    std::atomic<bool> m_playDivertHuman{false};
    /* 把两个作用域重新合到 WeightIO 的开关上 (状态没变就什么都不做) */
    void updatePlayWeightDivert();
    std::atomic<int> m_matchGameNo{0};
    std::atomic<int> m_matchGames{0};
    /*
       对弈模式 (P0-a): 写在"开始对弈"之前 (GUI/测试线程), 由对弈线程每手读。
       atomic 是因为它可能在另一线程被改 (例如勾选框变化), 而决策路径每手都要查它。
    */
    std::atomic<MatchMode> m_matchMode{MATCH_TRAIN};
    /* 对弈中"A 方是不是执红" (每局开始写; MATCH_EVAL 靠它判断这一手替谁决策) */
    bool m_matchAIsRed = true;
    int m_maxPliesPerGame = DEFAULT_MAX_PLIES;   /* 单局手数上限, 到顶判和 */
    /*
     * 打一局: 红方用 redType, 黑方用 blackType; 返回 Chess::RESULT_*。
     * aIsRed 说明"这一局 A 方是不是执红", 只用来把红/黑两本账换算成 A/B 两本账
     * (换算出来的值同时用于 rewardA/rewardB 出参和每手的 matchRewardProgress)。
     * rewardRed / rewardBlack / rewardA / rewardB 都是**出参**: 本局各方累计到的
     * **奖励曲线上那条口径**的累计值 (见下面的 RewardAccounting) + 终局值。
     * A/B 的换算是**唯一**在这里做的, 调用方不要再自己算一遍。
     * 被中止时返回 ONGOING, 四个出参停在中止那一刻的值。
     */
    int playMatchGame(AgentType redType, AgentType blackType, bool aIsRed, MatchStats &st,
                      double &rewardRed, double &rewardBlack, double &rewardA,
                      double &rewardB);

public:
    /*
     * ================================================================
     *  ---- ④ 一局的奖励账 (两种口径都记, 2026-09) ----
     * ================================================================
     * 为什么两种都记 (而不是只留"曲线用的那一种"):
     *   1. 端到端断言需要一个**可比对**的参照。学习口径与引擎口径之间有一条精确关系:
     *        学习即时 = 0.1 x 引擎即时 − 0.001 x 该方手数      (与棋局无关, 逐手可验)
     *      只留一种口径的话, 这条换算规则就只能"看着代码相信", 而本工程的教训是
     *      "看着等价"不算数 (见 chinesechess/docs/session_2026_09_sac.md §4)。
     *   2. 换口径会**破坏界面历史读数的可比性** (旧截图/旧 CSV 是引擎口径)。把两本账
     *      都留在结构里, 事后至少要能解释差多少。
     *
     * 字段口径:
     *   engineImmediate* : 引擎口径的即时奖励累计 (材质 x1, 已换算成**走子方视角**)
     *   engineTerminal*  : 引擎口径的终局值 (±1 / 和棋: 0)
     *   learnImmediate*  : 学习口径的即时奖励累计 (材质 x0.1 + 每步代价)
     *   learnTerminal*   : 学习口径的终局值 (SAC 塑形开着时是 ±(1+败方材质/3.5))
     *   moves*           : 该方在本局走子的手数 (每步代价那一项的乘数)
     *   learnCaliper*    : true = 这个 agent **有**学习口径 (曲线就用它); false = 纯搜索
     *                      agent, 曲线用引擎口径 (界面上以标签标注)
     *   curve*()         : 曲线上实际取的那个值 (先取即时累计再取终局, 与信号的分工一致)
     */
    struct RewardAccounting {
        double engineImmediateA = 0.0, engineImmediateB = 0.0;
        double engineTerminalA = 0.0, engineTerminalB = 0.0;
        double learnImmediateA = 0.0, learnImmediateB = 0.0;
        double learnTerminalA = 0.0, learnTerminalB = 0.0;
        int movesA = 0, movesB = 0;
        bool learnCaliperA = false, learnCaliperB = false;
        /* 曲线上的"本局累计"(不含终局) —— 每手 emit 的那个值 */
        double curveImmediateA() const
        {
            return learnCaliperA ? learnImmediateA : engineImmediateA;
        }
        double curveImmediateB() const
        {
            return learnCaliperB ? learnImmediateB : engineImmediateB;
        }
        /* 曲线上的"本局最终值" —— 局末 emit 的那个值 */
        double curveFinalA() const
        {
            return learnCaliperA ? (learnImmediateA + learnTerminalA)
                                 : (engineImmediateA + engineTerminalA);
        }
        double curveFinalB() const
        {
            return learnCaliperB ? (learnImmediateB + learnTerminalB)
                                 : (engineImmediateB + engineTerminalB);
        }
        void clear() { *this = RewardAccounting(); }
    };
    /*
     * 最近**打完**的那一局的奖励账。
     * 线程契约: 由对弈线程在 playMatchGame 里写; 读它要等这一局结束 (测试是同步调
     * matchAgents 之后读)。界面不用它 (界面走信号)。
     */
    const RewardAccounting &lastRewardAccounting() const { return m_lastReward; }

    /* 该 agent 类型有没有"学习口径"的奖励 (纯搜索 agent: 没有) */
    static bool agentHasLearningReward(AgentType type);

    /*
     * ---- Alpha-Beta 的等级口径 (单一来源) ----
     *
     * 返回这个 agent 类型的 AB 搜索深度; 返回 0 = **这个类型不是 Alpha-Beta**。
     *
     * 为什么要有它: 深度原来写死在各决策分支里 (HEAD 上是 5 处
     * `ABAgent abAI(env, AB_DEPTH)` + 5 处 `emitStage(... AB_DEPTH)`), 一加等级就
     * 必然出现"某一支还印着深度 4、实际按别的深度在下"这种假状态文字 (本工程已经栽过
     * 好几次同类问题: 注释写深度 8 / 标签写深度 4 / 实际 5)。现在"谁是多少级"只有
     * 这一个地方知道。
     *
     * ⚠ 两个 `default:` 兜底分支 (`aiThinkRaw` / `aiThinkForAgentRaw`) **仍然**用
     *   AB_DEPTH —— 那是"这个类型没有自己的决策 case"的兜底, 不是任何一档等级的深度,
     *   所以它**故意**不查这张表 (并且会打一条 qWarning, 免得降级是静默的)。
     *   也就是说"仍然写死 AB_DEPTH"的地方只剩这两处兜底, 它们是刻意的。
     *
     * `AGENT_ALPHABETA` 保持**原有深度 AB_DEPTH(=4) 不变** —— 它是对照组的既有口径,
     * 老读数/老脚本可比性不能被这次新增改动破坏。
     */
    static int abDepthOf(AgentType type);

    /* ================================================================
     *  [2026-11 O13·第一步] agent 显示名的**可检视入口**
     * ================================================================
     *  显示名原来只活在 `chessboard.cpp` 的匿名命名空间里 (一个 17 分支的 switch,
     *  带 4 处 `#if` 骨干分叉), 于是**没有任何测试能断言它**。而"两支 agent 同名"
     *  正是本工程反复记过的事故形式 —— 代码里有五处注释写着同一句话:
     *  "两者在日志/奖励曲线/比分表上不能同名 (同名 = 读数没法归因)"。
     *  把名字暴露成一个静态入口之后, `test_gui_seq_wiring` 就能把那条不变量
     *  钉成断言 (名字唯一 + 不落回兜底名)。真正把 33 个 switch 变成查表是 O13
     *  的后续步, 见 chinesechess/docs/agent_optimization_plan_2026_11.md。
     * ================================================================ */
    static QString agentDisplayNameOf(AgentType type);

    /* ================================================================
     *  [2026-11 O13②·预算列] "这一支每步给多少模拟"
     * ================================================================
     *  原来这条知识**内联在两个决策 switch 的 31 处参数里**
     *  (`selectMove(color, PPO_SIMS, 0.0f)` 之类), 于是
     *    * 改一支的预算要改两处 (aiThinkRawLocked 与 decideOnEnvRawLocked 各一份),
     *      而这两份**已经开始漂**: 同一个家族的两个分支曾经写过不同的常量;
     *    * 没有任何测试能断言"界面给这一支多少" —— 面板上印的与真正传下去的可能不同。
     *  现在只有这一处知道答案; 两个 switch 一律写 `agentSimsOf(<本 case 的类型>)`。
     *  返回 0 = 这一支**不使用模拟预算** (AB 各档 / PG / DQN / EVAB / 混合池),
     *  调用方据此不该传这个参数 (它们走的不是 selectMove(color, sims, temp))。
     *  ⚠ 数值本身仍然来自 `src/agentbudget.h` 与 chessboard.cpp 的 file-static
     *    (后者现在一律指向前者), 所以"预算"只有两级: 常量定义 → 这张表。
     * ================================================================ */
    static int agentSimsOf(AgentType type);

    /* ================================================================
     *  [2026-11 O13③] "这一支实现了 exploreAndTrain 吗" 的可检视入口
     * ================================================================
     *  这条事实决定状态条上写"① 探索"还是"① 搜索", 原来只活在 chessboard.cpp
     *  的匿名命名空间里 (一个 17 分支的 switch), **没有任何测试能断言它**。
     *  于是"某支 agent 明明实现了 exploreAndTrain, 状态条却写着搜索"这类错位
     *  只能靠人眼看出来 (而本工程记过好几起"界面说 A、实际跑 B")。
     *  纯搜索的三支 (AB 各档 / MCTS / 混合池) 是**唯一**必须为 false 的:
     *  它们没有可训练参数, 连"探索"这个概念都不成立。
     * ================================================================ */
    static bool agentCanExploreOf(AgentType type);

    /* ================================================================
     *  [2026-11 O13③] 权重文件清单 (改名/换前缀时唯一的对账面)
     * ================================================================
     *  `weightFilesOf` 原来是 chessboard.cpp 里的 file-static, 只有在同一个 TU 里
     *  才看得见 —— 于是"启动扫描探测的名字"与"saveModel 写出的名字"是否一致,
     *  没有任何测试能在**两个文件都编好之后**对一次账。
     *  暴露成静态入口之后, `test_gui_seq_wiring` 可以断言:
     *    * 每个有前缀的类型, 文件清单非空;
     *    * 清单里每一项都以该类型的前缀开头 (不会串到别的 agent);
     *    * 纯搜索 agent 的清单为空 (AB 各档 / MCTS / 混合池);
     *    * 同一批 PPO 骨干的文件个数相同 (它们共用同一套 _actor/_critic 命名)。
     * ================================================================ */
    static std::vector<std::string> agentWeightFilesOf(AgentType type);

    /* ================================================================
     *  [2026-11 C7] "完整思维链"档位 —— 接线到 **token-MoE** 那一支
     * ================================================================
     *  背景: C1(PV) / C2(定招后复核) / C3(候选带宽) / C6(结构化决策说明) 四项都实现在
     *  `PPOMCTSAgent` 里, 所以**每个 PPO 骨干都继承它们** —— 但 `verifyPass` 与
     *  `candidateBand` 的默认值是关的, 而界面从来没有地方设置它们 ⇒ 这四项在
     *  token-MoE 上实际**一次都没生效过** (只活在测试里)。这一节把它们接上。
     *
     *  口径 (三条, 都必须能读出来/能关掉):
     *    1. **只对 token-MoE 默认开** (`AGENT_PPOMCTS_TOKMOE`), 其余 PPO 骨干保持关
     *       —— token-MoE 是"做路由对照实验"的那一支, 也是本工程里最需要"看清它为什么
     *       走这一手"的一支 (它的路由/专家分工已经很难从读数里读懂);
     *    2. **只影响决策** (`selectMove`): 复核与带宽都只在"真正出招"那条路上生效,
     *       自对弈/训练三条路径一行都不碰 (带宽需要 `m_band`, 它只在 selectMove 里建,
     *       所以训练路径天然不受影响);
     *    3. `setCotEnabled(false)` ⇒ 与改动前**逐位相同** (A/B 开关, 也是回归判据)。
     *       装配点有两类, 调的是同一个 `applyCotProfile`: (a) `makePpomctsTokMoeAgent()`
     *       —— token-MoE 的唯一构造点; (b) 两个决策入口在 `selectMove` 之前再写一次 ⇒
     *       **开关运行期即生效**, 不必重启。
     *
     *  ⚠ 为什么不是"全局默认开": C2 每次决策多花 ≤ 2×sims/8 次模拟, C3 会收窄根上的
     *    探索面。这两件事都会改变读数, 而"等预算对弈"是本工程比较各骨干的前提 ——
     *    所以默认只开在这一支上, 并且面板里印出档位与计数 (`verifyRuns/verifySwaps`、
     *    候选带大小), 让"它开着"是可见的。
     * ================================================================ */
    static void setCotEnabled(bool on);
    static bool cotEnabled();
    /*
     *  ================================================================
     *  [2026-11-23 ★实测档] 档位**口径**选择 (0 = Legacy 旧档 / 1 = Measured 实测档)
     *  ================================================================
     *  为什么要有"两套口径"而不是把旧值直接改掉: 2026-11-22 那批消融读数是**用旧档
     *  跑出来的**, 而它当时被我误读成"单项"读数 (真因是 bench 把 `--cot-ppo-a=2/3`
     *  折叠成 1, 见 chinesechess/docs/agent_optimization_plan_2026_11.md §12)。修正后重跑的读数
     *  把两件事分开了 (同一 SFT 权重、同一开局集、MCTS-800 锚点、预算对齐):
     *      全关 @1600          27/8/65    59.5%
     *      只复核 (C2) @1280   34/4/62    65.0%   ← 胜局最多、输局最少
     *      只候选带 (C3)@1422  27/22/51   52.5%   ← 14 个和棋换成 14 个输局
     *  ⇒ 默认口径改成 **C2 开、C3 关**, 主搜索预算跟着从 1160 调到 **1280**
     *    (总模拟仍是 1600: S + 2·S/8 = 1.25·S)。
     *
     *  `Legacy` 保留的唯一目的是**复跑历史读数**; `setCotEnabled(false)` 仍然把整档
     *  关掉 ⇒ 与"档位出现之前"逐位相同 (回归判据)。
     *  ================================================================
     */
    static void setCotTier(int tier);      /* 0 = Legacy, 1 = Measured (默认) */
    static int  cotTier();
    /* 当前档位下, 思维链那一支每步的主搜索模拟数 (Legacy 1160 / Measured 1280) */
    static int  cotMainSims();
    /*
       [2026-12-26] **token-MoE 家族**的每步主搜索预算 (它们现在拿 CoT 完整档, 见
       `cotProfileCompute` 的 legacyForType): 总模拟仍 ≈1750 ⇒ 主搜索 1273。
       与 `cotMainSims()` 同一条纪律: 预算跟着档位走, 不在表里写死一个数。
    */
    static int  cotMainSimsTokMoe();
    /*
       档位落到这一支身上**具体是什么值** (只读, 不需要实例 ⇒ 测试可直接断言)。
       返回值与 `applyCotProfile` 写进 agent 的两个字段**同源** (同一份算法),
       所以"面板/测试看到的口径"与"真的生效的口径"不可能对不上。
    */
    static void cotProfileValuesOf(AgentType type, bool *verify, int *band);
    /* 这一支会不会拿到"完整思维链"档位 (纯元数据: 不需要实例, 测试可直接断言) */
    static bool cotProfileAppliesTo(AgentType type);

    /*
       ================================================================
       [2026-11] **贪婪杀敌**奖励口径 (AGENT_PPOMCTS_MLP_KILL)
       ================================================================
       与 `cotProfileAppliesTo` 同一个手法: 口径落成**纯元数据**, 不需要实例就能断言
       ⇒ 测试能钉住"哪一支拿它、拿到的四个数是多少", 而不必先跑一次搜索。
       `greedyKillProfileAppliesTo` 是"这一支会不会拿到"的唯一来源, `applyGreedyKillProfile`
       读的就是它 —— 于是"面板/测试看到的口径"与"真的生效的口径"不可能对不上
       (本工程反复栽的"改一处忘了改两处"就是靠这种单一来源挡的)。
    */
    static bool greedyKillProfileAppliesTo(AgentType type);
    /*
       落在这支身上的**五个**数 (任一指针可为 nullptr)。默认口径下全是"关"那一档,
       调用方据此就不会误读成"贪婪杀敌开着"。
       ⚠ `shapingAlpha` 回报的是**生效值**: 口径关掉时它恒为 1.0 (那时这一支跑的就是
          mlp 的老奖励, 留着 2.0 的 α 就不再"逐位相同"了)。
    */
    static void greedyKillValuesOf(AgentType type, bool *on, float *materialCoef,
                                   float *captureBonus, float *terminalScale,
                                   float *posWeight, float *shapingAlpha);
    /*
       [2026-11 防黑客] 两条安全阀 (塑形衰减 / 和棋惩罚) 的**生效值**。
       它们不进权重文件, 所以"某一支到底开着没开"在盘上看不出来 —— 面板与测试都读这里。
       口径关掉时回报 "关" (0 / 0), 因为那时这一支与 mlp 逐位相同。
    */
    static void antiHackValuesOf(AgentType type, int *decayEpisodes, float *alphaTo,
                                 float *drawFraction);
    /*
       口径总开关 (默认开): 关掉之后 `AGENT_PPOMCTS_MLP_KILL` 的奖励与
       `AGENT_PPOMCTS_MLP` **逐位相同** —— 这是"贪婪那一支到底差在哪"的 A/B 前提
       (与 `setCotEnabled` 同一个角色)。它只改**元数据**, 已经在跑的实例要等下一次
       `applyGreedyKillProfile` 才跟着变 (决策前会再写一次, 所以运行期即生效)。
    */
    static void setGreedyKillEnabled(bool on);
    static bool greedyKillEnabled();

    /* 该类型的权重前缀 (空 = 没有可训练权重)。与 defaultWeightPath 同口径。 */
    static std::string agentWeightPrefixOf(AgentType type);
    /*
     * 奖励曲线的口径标签 (界面用, 挂在曲线名后面):
     *   有学习口径 -> "学习口径(材质x0.1+每步代价+终局±1)"
     *   没有       -> "引擎口径(材质x1+终局±1)"
     * 为什么要标出来: 两个口径差 10 倍, 同一张图上 A 用学习口径、B 用引擎口径时
     * **两条线不可直接比大小** —— 标签是这件事唯一的提示 (见 §1.1 的坑)。
     */
    static QString agentRewardCaliperLabel(AgentType type);

private:
    /* 取该类型的 agent 实例 (没建过 = nullptr; 纯搜索 agent 永远 nullptr) */
    AgentBase *agentInstance(AgentType type) const;
    /* 学习口径的即时奖励; 没有口径 (或实例还没建) 时返回 NaN, 调用方回退引擎口径 */
    double learningStepRewardOrNaN(AgentType type, const Step &step, int mover);
    /* 学习口径的终局值; 同上 */
    double learningTerminalRewardOrNaN(AgentType type, int result, int mover);
    RewardAccounting m_lastReward;
    /* 是否轮到这个 agent 走 (对弈中 arena 用) */
    AgentType typeForTurn(int turn, AgentType redType, AgentType blackType) const;
    /* 自由走子 (调试): 见 setFreeMoveEnabled 的说明。只在 GUI 线程读写。 */
    bool m_freeMove = false;

    /* 启动加载状态 */
    std::atomic<bool> m_startupComplete{false};
    static std::map<AgentType, std::string> s_weightPaths;  /* 已发现的权重文件路径 */

    /* 后台训练 */
    std::thread m_bgTrainThread;

    /*
       ========================================================================
        [2026-11 结构优化 · 阶段 0.4 第二轮] backgroundTrainLoop 的四段
       ========================================================================
        主循环从 611 行降下来靠的就是这几个**私有**成员函数
        （公开 API 一位不动 —— 全部落在现有 `private:` 段里）：
           bgRoundGate        暂停 / 模式闸门（含"只报一次"的日志状态，走参数）
           bgEnsureMainAgent  "主 agent 还没建就先建出来"（原来那 164 行的大块）
           bgSeedTmpWeights   把主 agent 权重写成种子临时文件（失败 = 本轮不训）
           bgSyncBackToMain   训练完把权重同步回主 agent（只在四件套全通时调）

       为什么做成**成员**而不是文件级 static：它们要碰 m_bgPauseMutex / m_agentMutex /
       m_sf* 这些私有状态。做成成员之后**函数体逐字不动**；若做成文件级 static，
       得为它造一大堆别名（像 bgTrainRound_* 那样），反而多一层要维护的映射。
       这条取舍与 rl/weightio.hpp 的"改道"是同一类：能不改字节就不改字节。
       ========================================================================
    */
    enum BgGateResult { BG_GATE_PROCEED, BG_GATE_SKIP, BG_GATE_STOP };
    BgGateResult bgRoundGate(bool &modeGateReported);
    void bgEnsureMainAgent(AgentType type);
    bool bgSeedTmpWeights(AgentType type, const char *tmpWeights);
    /* 返回 false = 第二轮暂停检查拦下的 (调用处必须 `continue`: 原语义还要跳过循环尾部的 drop) */
    bool bgSyncBackToMain(AgentType type, const char *tmpWeights);

    /*
     * ---- 行为克隆 (BC, 下拉框选老师) 的状态 (见上面那段说明) ----
     *
     * `m_bcTeacherDepth` 是 atomic: 写在 GUI 线程 (下拉框), 读在**对弈线程 / 人机
     * worker 线程** (每一手都要读)。其余几个在"干活的那条线程"里串行读写 (样本缓冲、
     * 统计), 所以不需要同步 —— 唯一对外的出口是 `m_bcReport` (拼好的文本, 用下面那把
     * 独立的小锁保护)。
     * `m_bcReport` 用**独立的**一把锁而不是 m_agentMutex: 后者在决策路径里会被整段持有
     * (一次思考可能几秒), 用它保护报告会让"读最近一次报告"跟着卡住, 而报告正是界面
     * 每次刷新面板都要读的东西。
     */
    std::atomic<int> m_bcTeacherDepth{0};       /* 0 = 关; 1/2/3/4 = AB 深度 (下拉框选) */
    std::atomic<bool> m_bcSoftTarget{false};    /* [2026-10] 软目标 (多深度一致), 默认关 */
    std::vector<RL::BCSample> m_bcBuf;      /* 这一场从学生的局面上攒到的样本 (FIFO) */
    long long m_bcSamples = 0;              /* 本场累计样本数 */
    long long m_bcUpdates = 0;              /* 本场累计 actor 更新次数 */
    long long m_bcMissed = 0;               /* 本场"没能做成样本"的条数 (目标落空/无合法集) */
    double m_bcLastCe = -1.0;               /* 最近一次批平均 CE */
    double m_bcFirstCe = -1.0;              /* 第一条样本的批平均 CE (用来看"有没有在降") */
    /* 最近一次"保真度窗口"的读数 (进对局报告; 由 bcCollectFromStudent 填)
       ⚠ 窗口 CE 与"批平均 CE"(m_bcLastCe) 是**两个口径**: 前者是最近 64 条上的 CE,
       后者是最近一个训练批上的 CE。混用会把"第一条 -> 最后一条"那个读数变成
       "第一条批 vs 最后一个窗口", 于是它的方向失去意义 —— 所以分成两个成员。 */
    double m_bcLastTop1 = -1.0;
    double m_bcLastPTeacher = -1.0;
    double m_bcLastFidCe = -1.0;
    int m_bcLastWindow = 0;
    /*
     * [2026-10] 软目标 (多深度一致) 的**老师侧**读数: 目标熵 H(t) 的累计与条数。
     * 为什么要它: CE 是"学生 vs 老师"的数, 换了软目标之后 CE 的**下界**从 0 变成 H(t)
     * (CE = H(t) + KL(t‖π)), 于是"CE 2.41 vs 2.58"这种对比**只在同一个 H(t) 下可比**。
     * 报告里印出 H(t) 才能回答"这个 CE 到底是学得差还是老师本身就模糊"。
     * 只在软目标那条路上累加 (`m_bcSoftSamples` 同时是"软样本条数"的计数器)。
     */
    double m_bcTargetEntropySum = 0.0;
    long long m_bcSoftSamples = 0;
    /*
     * "这一场开始时在线训练上报过多少次损失"的基线 (2026-10)。
     * 报告里的 `onlineSteps=` = `m_trainSampleNo - m_bcOnlineBase` —— 它回答的是
     * "**BC 与在线训练(探索+预训练)同时开着的时候, 在线那条路到底有没有真的跑**":
     * 两个开关互相独立 (都能开), 而"都开着"与"只有一个在跑"在读数上必须分得开,
     * 否则用户没法判断自己看到的 CE 趋势是哪条路造成的。
     * (PPO 那一支的在线训练就是探索+预训练这条路, 见 aiThinkRaw 的 PPO 分支。)
     */
    long long m_bcOnlineBase = 0;
    mutable std::mutex m_bcMutex;
    QString m_bcReport;
    /* 这一场的"学生 / 老师"名字 (只用于报告: 对局循环里认不出"A 还是 B") */
    QString m_bcMatchAgent;
    QString m_bcMatchTeacher;
    /*
       ==================================================================
       [2026-10-16 用户口径] 连败 -> 自动行为克隆 (模仿 AB 深度 4)
       ==================================================================
       用户口径: "在对弈训练中如果连续负5局就启用行为克隆模仿 ab agent-4 直到胜一局"。

       为什么用"临时改写 m_bcTeacherDepth"而不是另立一条 BC 通道:
         * 每手的 gate (`bcOn` 那一行) **本来就每手重读** m_bcTeacherDepth, 所以局间
           改它, 下一局第一手就生效 —— 不需要在 playMatchGame 的热路径里加分支;
         * 学生/老师的判定 (bcSupported / bcHasStudent)、样本缓冲、批更新、报告全部
           复用既有那一套 —— 另开一条路就是第二份实现, 两份迟早分叉。
       反过来说, 这也意味着**必须还原**: `bcSampleForHumanTurn` 只看 m_bcTeacherDepth > 0,
       所以自动打开的 4 如果漏还原, 会静默漏进**人机对局** (那是另一个作用域)。
       所以: 胜一局还原、整场结束(含中止)也由 RAII 守卫还原。

       ⚠ 与 m_bcTeacherDepth 同一把"谁写"的纪律: 只有对弈线程在局间写, GUI 线程读;
         这里用 atomic 的理由与 m_bcTeacherDepth 完全相同。
    */
    std::atomic<int> m_bcAutoStreak{0};        /* A 方(学习者)当前连续负了几局 */
    std::atomic<int> m_bcAutoThreshold{5};     /* 触发阈值 (用户口径 = 5) */
    std::atomic<bool> m_bcAutoActive{false};   /* 自动克隆是否正在生效 */
    std::atomic<int> m_bcAutoRestoreDepth{0};  /* 触发时保存的"用户下拉框值" (还原目标) */
    std::atomic<int> m_bcAutoEngagedCount{0};  /* 本场触发次数 (报告用) */
    /*
     * 人机那条路的"一局一次"归零标志 (2026-10): 人机没有"场"的概念, 而读数必须是
     * **这一局**的累计 ⇒ 第一次采样时归零 (compare-exchange, 只有第一次为真),
     * 终局/重开 (setHumanGameInProgress(false)) 时清掉。
     * atomic: 终局那条路可能从 worker 线程走 (process() -> notifyHumanGameEnd)。
     */
    std::atomic<bool> m_bcHumanSession{false};
    /*
     * ---- 价值评估 (EV/校准) 的采样 (2026-10) ----
     *
     * 与 BC 那套状态同一风格, 但目的不同: BC 量的是"像不像老师", 这里量的是
     * "**critic 说的价值对不对**"。三段数据:
     *   m_valueGameV / m_valueGameMover : **本局**攒的每手 (V, 走子方) —— 局末才知道 z;
     *   m_valueWinV  / m_valueWinZ      : 跨局滚动的 (V, z) 窗口 (FIFO, 上限见常量);
     *   m_valuePairs / m_valueGames     : 读数用 (对数 / 已计入的局数)。
     * ⚠ 采样只在**对局那条路** (§playMatchGame) 做: 那里才有"每手都是同一个 agent 自己
     *   决策"的干净口径; 人机那条路 AI 只走一半的手, 混进来会让"这个 V 是谁的"说不清。
     */
    std::vector<double> m_valueGameV;        /* 采到 V 的那些手 */
    std::vector<int> m_valueGameSampleIdx;   /* 它们在下面两个"整局"数组里的下标 */
    /*
     * **整局**每一手的 (即时奖励, 走子方) —— 不只是采样到的那些手。
     * ⚠ 只记**引擎口径** (材质×1 + 终局 ±1, `engineRed/engineBlack`)!
     *   (用户实测三次之后定的): 第一版记的是 `rewardRed/rewardBlack`, 那两本账是
     *   "有学习口径就用学习口径、否则回退引擎口径" ⇒ 与 AB/MCTS 对弈时 **一场之内两种
     *   口径混在一起** (PPO 那边材质×0.1, 对手那边×1), 于是折扣回报被对手那本账主导,
     *   V 与它自然"反着走" ⇒ 曲线上读到负值(用户报的"与 MCTS 对弈价值曲线偏低数值小于 0")。
     *   引擎口径对**每一手**都有定义且与 agent 无关 ⇒ 不再混口径。
     */
    std::vector<double> m_valueGameStep;
    std::vector<int> m_valueGameStepMover;
    std::vector<double> m_valueWinV;
    std::vector<double> m_valueWinZ;        /* z 口径 1: 真实胜负 (+1/0/−1, 走子方视角) */
    std::vector<double> m_valueWinZEng;     /* z 口径 2: 引擎口径的折扣回报 (均匀口径, 不混) */
    long long m_valuePairs = 0;
    int m_valueGames = 0;    /* 对局循环 / 人机路径里的钩子 (定义在 .cpp) */
    void bcResetMatchStats(const QString &agentLabel, const QString &teacherLabel);
    template <class AgentT>
    void bcCollectFromStudent(AgentT *ag, const Chess &pos, int color, const Step &teacher,
                              const std::vector<Step> &softMoves,
                              const std::vector<float> &softProbs);
    void bcOnStudentMove(AgentType studentType, const Chess &pos, int color);
    /* 人机那条路: 自己从 chess 拷一份局面, 然后与对局循环走同一段 bcOnStudentMove */
    void bcSampleForHumanTurn(AgentType studentType, int color);
    /* 报告正文 (进行中也调它 —— 人机那条路没有"场结束"这个时机) */
    QString bcComposeReport() const;
    /* 每手把"走子方视角的 V(s)"推进本局的采样缓冲 (不支持的 agent 直接返回 false) */
    bool valueProbeOf(AgentType type, Chess &pos, int color, double &out);
    /* 局末: 把本局的 (V, mover) 折算成 (V, z) 进滚动窗口, 窗口够大就发一次读数 */
    void valueDiagOnGameEnd(int result, int gameNo);
    void bcFinishMatchReport(MatchStats &st);
    /*
       [2026-10-16 用户口径] 连败自动克隆的**局间钩子** (每局结束、结果已知时调一次)。

       只在 matchAgents 的对局循环里调 (= 局边界、**不持**棋盘锁与 agent 锁) ——
       它内部会调 bcResetMatchStats, 而那一位会碰 m_bcBuf, 只有局间安全。
       aWon/aDraw 是**A 方(学习者)视角**的本局结果 (A 的胜负口径见 playMatchGame)。
    */
    void autoBcOnGameEnd(AgentType typeA, AgentType typeB, bool aWon, bool aDraw,
                         MatchStats &st);
    /*
       atomic: 置位/清位在 GUI 线程 (start/stop), 而读取在训练线程的循环条件、
       以及暂停闸门的 wait 谓词里 —— 一个普通 bool 被两条线程读写是数据竞争
       (原来就是, 2026-09 顺手改成 atomic)。
    */
    std::atomic<bool> m_bgTraining{false};
    /* "因为对弈模式不是训练对弈"而被跳过的轮数 (见 backgroundRoundsSkippedByMode) */
    std::atomic<int> m_bgRoundsSkippedByMode{0};
    /* [2026-11] 一轮每手的模拟次数 (<=0 = BG_TRAIN_SIMS); 见 setBackgroundTrainRound */
    std::atomic<int> m_bgTrainSims{-1};
    /*
       ================================================================
        [2026-11] 后台训练的**四态读数** (为什么"训练不动"必须能被读出来)
       ================================================================
        起因: `test_match` 的 [2.7k] 有两条正对照一直红 ("训练模式下后台训练确实会
        把新权重同步回主 agent"), 而排查时发现:
          * 闸门是开的 (有断言钉住);
          * 线程是活的 (评估模式下"模式跳过 N 轮"在涨);
          * 日志里**一条 `[train]` 消息都没有** —— 但这条证据**不可靠**:
            qInfo/qWarning 在控制台测试里不保证落到 stdout (它们走的是 Qt 的
            消息通道), 所以"没看到警告"不等于"没有发生"。
        ⇒ 不靠日志, 靠计数。四个计数器分别钉住四个**会产生"什么都没发生"的出口**:
             started   : 过了闸门、准备开始一轮
             notWired  : 这一支没接训练 (trainable=false) ⇒ 本轮什么也不做
             seedFail  : 种子权重没写出去 (!seeded) ⇒ 跳过本轮
             applied   : 本轮真的训练并写回了 (roundApplied)
        不变量 (可断言): `notWired + seedFail + applied <= started`, 且
        "权重变了" ⟺ `applied` 在涨。任何一条正对照红了, 先看这四个数落在哪个出口。
       ================================================================
    */
    std::atomic<int> m_bgRoundsStarted{0};
    std::atomic<int> m_bgRoundsNotWired{0};
    std::atomic<int> m_bgRoundsSeedFail{0};
    std::atomic<int> m_bgRoundsSeedOK{0};
    std::atomic<int> m_bgRoundsApplied{0};
    /*
     * 一轮的规模 (见 setBackgroundTrainRound)。用 atomic: GUI/测试线程写、训练线程
     * 每轮开头读, 两边不需要更强的同步 (读到的是"上一轮或这一轮"的规模, 都合法)。
     * 初值 = chessboard.cpp 里的 BG_TRAIN_EPISODES / BG_TRAIN_MAX_MOVES。
     */
    /*
       [2026-10 第四轮] 混合对手池的开关与参数 (界面训练面板的那一个勾选框)。
       真值由**构造函数**从 chessboard.cpp 的 BG_TRAIN_* 常量取 (单一来源)。
    */
    std::atomic<bool> m_mixedOpponents{false};
    std::atomic<float> m_mixedMctsShare{0.5f};
    std::atomic<int> m_mixedMctsSims{800};
    std::atomic<int> m_mixedAbDepth{4};    std::atomic<int> m_bgTrainEpisodes{1};
    std::atomic<int> m_bgTrainMaxMoves{60};
    /*
       ================================================================
       [2026-11 D1] 后台训练的**跨轮回放池** (默认关 = 每轮新池 = 改动前行为)
       ================================================================
       现象 (本轮实测): `bgTrainRound_PPOMCTS` 每轮新建一个 `PPOMCTSAgent clone`,
       而回放池是 `RL::PPO` 的实例成员 ⇒ 一轮结束池随 clone 析构 ⇒ **一轮 ≈89 s 的搜索
       产物只被学 1.07 次就扔掉** (R 读数见 D0.1)。

       做法: 池的载体从 agent 提到这里, 每轮"交出去 → 训练 → 收回来"。
       ⚠ 三条纪律 (细节见 `RL::PPO::adoptReplay` 的注释):
         1. 交接必须是 swap (O(1)), 不是逐条拷贝;
         2. 接管后**口径画像计数要按内容重算** (Q5 的设备闸门靠 `replayMasked_` 决策);
         3. 早退路径 (载入失败等) 也必须把池收回来 —— 用 `BgPoolGuard` 的析构做,
            而不是在每个 return 前手写一遍 (本工程吃过"某条路径漏一处"的亏)。

       ⚠ 风险 (与 D3 是一对): 跨轮之后样本带的是**上一轮的 `p_old`** ⇒ ρ 会跑飞、
       被裁成零梯度。所以本项默认关, 且必须与 D3 (年龄加权采样) 同轮验收 ——
       否则只会得到"池变大了, 但抽到的样本更没用"。
    */
    bool m_bgTrainCarryPool = false;
    std::deque<RL::PPO::ReplaySample> m_bgTrainPool;
public:
    void setBgTrainCarryPool(bool on) { m_bgTrainCarryPool = on; }
    bool bgTrainCarryPool() const { return m_bgTrainCarryPool; }
    /* 面板/日志读数: 跨轮池里现在有多少条 (D1 的验收判据之一) */
    std::size_t bgTrainPoolSize() const { return m_bgTrainPool.size(); }
    std::deque<RL::PPO::ReplaySample> &bgTrainPool() { return m_bgTrainPool; }
private:

    /*
     * mutable: 自检 (const 方法) 要读常驻 agent 的内部状态, 而那与"决策中的搜索"和
     * "后台训练的载入/保存"是同一批数据 —— 必须进同一把锁
     * (见 ChessBoard::getAgentSelfCheck 的说明)。
     */
    mutable std::mutex m_agentMutex;       /* 保护主agent权重读写 */

    /*
       [2026-10] 实时路由探针的**指针登记** (界面呼吸灯)。
       为什么是"一个原子指针"而不是"每次去 agent 里找": 找那一步要在 `m_agentMutex`
       上读 agent 内部, 而思考中那把锁被整段决策占着 —— 于是只能在**持锁的路径上**
       (`getMoeLoad`, 每手棋/切换 agent 时都会走)顺手登记一次, 之后 GUI 线程无锁地读。

       为什么指针是安全的: 探针住在 MoE 层里, 而层住在 agent 的网络里; 这几个常驻
       agent 在本进程内**从不析构** (懒建之后一直留着), 所以指针在登记之后一直有效。
       `nullptr` = 当前 agent 不是带 MoE 的那几个 -> 界面不画呼吸灯。
    */
    /*
       mutable 的理由与 m_agentMutex 完全相同: 登记发生在 `getMoeLoad` 里, 而它是
       **const 方法** (自检那一族约定), 但登记本身是写操作。
    */
    mutable std::atomic<const RL::MoERouteProbe *> m_liveMoeProbe{nullptr};    void backgroundTrainLoop();            /* 训练线程主循环 */
};

/*
   [2026-12] **PPO 家族的界面构造点**（实现与那张规格表在 chessboard_agentprofile.cpp）。
   提到头文件是为了让测试能直接断言"每个 PPO 变体都吃同一份推理口径":
   2026-12 的 `leafHandBlend=1.0 / leafHandK=2.0 / leafHandPositional / c_puct=0.7`
   三次默认值改动都只在这一个函数里落地，而 `PPOMCTSConvAgent` 那一支原来提前 `return`
   ⇒ 静默停在旧口径。回归闸门见 `test/test_gui_seq_wiring_main.cpp` 的 `[12]` 节。
   ⚠ 构造出来的对象归调用方 delete（返回的是裸指针，与 `makeAgentInstance` 同一约定）。
*/
PPOMCTSAgent *makePpomctsVariant(Chess &env, ChessBoard::AgentType type);

#endif // CHESSBOARD_H
