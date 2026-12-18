/*
 * chessboard_diagnostics.cpp —— **诊断面板与价值曲线** (2026-11 结构优化 · 阶段 1)
 *
 * 从 `chessboard.cpp` 搬出来的两块 (都是"只读、给界面看"的代码):
 *   · 自检面板与运行时读数: getLastExploreInfo / getAgentSelfCheck(×2) / getMoeLoad(×2) /
 *     liveMoeRoute / getAgentWeightStatus / stagePrefix / emitStage
 *   · 价值评估曲线: 那段设计说明 + kValue* 常量 + zWinnerOf + valueProbeOf +
 *     valueDiagOnGameEnd
 *
 * 为什么这两块归一个 TU: 它们的**唯一消费者都是界面读数** (自检面板 / MoE 呼吸灯 /
 * 价值校准曲线), 而且都不改训练状态 (valueProbeOf 明确是只读探针)。把它们放在一起,
 * "面板上这一行是从哪来的" 就不用跨三个文件找。
 *
 * 本 TU **不**负责: 决策 (bgThink_* / bgDecide_*) / 训练 (bgTrainRound_* / backgroundTrainLoop) /
 *                  建实例与权重存取 (待搬)。
 * 依赖:        chessboard.h + chessboard_internal.hpp (+ rl/diag.h / rl/sparse_moe.hpp:
 *              自检面板要读 MoE 负载与价值校准的**实测**读数, 这两个头只在诊断路径用)
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "rl/diag.h"    /* EV / 校准: 价值曲线的口径 (zFromGameResult / valueDiagOf) */
#include "rl/sparse_moe.hpp"  /* 实时路由探针的完整定义 (liveMoeRoute 要读原子快照) */
#include "rl/mixed_opponents.hpp"  /* 混合对手池的权重/采样 (自检面板要报"这一场抽了谁") */

/* 自检面板要读**各支自己的**结构读数 (专家数 / topK / TB 头数 / 参数量) => 需要完整类型 */
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QDir>
#include <QFile>
#include <QStringList>

#include <cmath>
#include <fstream>
#include <limits>
#include <vector>


std::string ChessBoard::getLastExploreInfo() const
{
    QMutexLocker locker(&m_infoMutex);
    return m_lastExploreInfo;
}

/*
 * 指定 agent 的自检报告 (界面"模型自检"面板 / 启动日志)。
 *
 * 按**指定的 agent 类型**取对应的那一份实例 (s_ 系列的静态指针, 与
 * preTrainThenDecide 用的是同一批对象) —— 不能"遍历所有 agent 返回第一个非空的",
 * 那会在切到别的 agent 之后继续显示上一个的自检结果。
 *
 * 两条路径的差别值得写下来:
 *   * PG / DQN / PPO+MCTS / DQN+MCTS / EVAB / SAC+AZ x2 / DQN+AB 都有**常驻实例**
 *     (m_sfXXX), 直接转发它们自己的 selfCheckReport();
 *   * Alpha-Beta / MCTS **没有常驻实例** —— 它们每一步都是现场构造一个 (见
 *     aiThinkRaw), 所以这里也现场造一个, 棋盘用**副本** (只读契约不受影响)。
 * 指针可能为 nullptr (该 agent 的权重文件没找到 ⇒ 没建过网), 此时返回空串,
 * 由 GUI 显示"没有自检项"。
 *
 * 报告函数被约定为**只读、可重复调用、不动棋盘** (见 aiagent.h 的契约), 所以可以在
 * GUI 线程直接调用。
 *
 * ---- 但"只读"不等于"可以并发" (2026-09, 用户报的崩溃) ----
 * 报告读的是**常驻 agent 的内部状态** (搜索树、网络计数器、MoE 直方图), 而同一时刻
 * 后台训练线程可能正在 `loadModel()` 把整份权重写进那个网络, AI/对弈线程也可能正在
 * 搜索 (它会往 `nodes` 里 push_back —— 迭代器失效, 读到已释放的内存)。
 * 所以只要是常驻实例, 一律取 `m_agentMutex` 再读: 这条锁与
 * `aiThink*` 的决策、`backgroundTrainLoop` 的载入/保存是同一把。
 * 代价是调用方可能等上几秒 (一次 PPO 决策 ~3.2 s, 一份 558 MB 权重的读写 ~9 s),
 * 所以 **GUI 线程不能直接调它** —— 面板刷新走 MainWindow 的后台 worker
 * (见 mainwindow.cpp 的 requestSelfCheckPanelUpdate)。
 *
 * 注意 (界面上也写明了, 否则 0 会被误读): 那些**对局累计**的计数来自主 agent,
 * 而 GUI 的后台训练跑在 clone 上、每轮才把权重同步回来 —— 训练期间这里的计数
 * 不会增长。所以各 agent 的报告里都同时给出"标准开局"那一份**确定性**读数
 * (与训练进度无关, 一打开就能看)。
 */
std::string ChessBoard::getAgentSelfCheck() const
{
    return getAgentSelfCheck(m_agentType);
}

std::string ChessBoard::getAgentSelfCheck(AgentType type) const
{
    /*
       Alpha-Beta (含三档弱等级) / MCTS 没有常驻实例 (每一步现场构造一个), 它们只碰
       **棋盘副本**, 与 agent 锁无关, 所以先处理掉 —— 这样下面那段"常驻实例"的临界区里
       不会同时持有 `mutex`(棋盘) 与 `m_agentMutex`, 两把锁的获取顺序只有一种。
    */
    if (abDepthOf(type) > 0 || type == AGENT_MCTS) {
        Chess probe;
        {
            /*
               只在这一个地方对真棋盘取副本, 所以要上锁: 调用方 (GUI worker) 读自检时,
               AI 工作线程可能正在走子 (其它 agent 的报告只碰自己的棋盘/网络)。
            */
            QMutexLocker locker(&mutex);
            probe = chess;
        }
        if (type != AGENT_MCTS) {
            /* 深度按**类型**取 (三档弱等级各自一份报告), 不写死 AB_DEPTH */
            ABAgent ab(probe, abDepthOf(type));
            return ab.selfCheckReport();
        }
        MCTS mcts(probe, 1.414f);
        return mcts.selfCheckReport();
    }

    /*
       [2026-10 第四轮] **混合对手池**: 它不是一支网 (没有实例/权重), 所以这里报的是
       "这一档会抽出什么" —— 池子构成 + 权重 + 深度到界面档位的映射 + 与训练侧同源的
       说明。为什么要有一份报告而不是空串: 面板上显示"没有自检项"会让读者以为这是
       "还没接线" (与 AB/MCTS 那两个真有自检的纯搜索 agent 看不出区别), 而这一档的
       口径恰恰是"它自己不下棋, 它每局替你选一个真对手"。
       只读、不建实例、不碰棋盘 ⇒ 与 AB/MCTS 那两支一样放在报表锁之外。
    */
    if (type == AGENT_MIXED_POOL) {
        const std::vector<RL::MixedPool::Entry> pool =
            RL::MixedPool::defaultPool(m_mixedMctsShare.load(), m_mixedAbDepth.load(),
                                       m_mixedMctsSims.load());
        std::string s = "混合对手池 (对局侧伪 agent, 没有权重/实例)\n";
        s += "  本场构成: " + RL::MixedPool::describe(pool) + "\n";
        s += "  抽签: 每局开头一次 U(0,1) 落在权重累积区间; 整局固定 (抽中谁下完这一局)\n";
        s += "  来源: 与训练侧陪练池是**同一个** rl/mixed_opponents.hpp (分布不会漂开)\n";
        for (std::size_t i = 0; i < pool.size(); i++) {
            if (pool[i].abDepth <= 0) { continue; }
            const int lvl = RL::MixedPool::matchAbLevelOfDepth(pool[i].abDepth);
            char buf[160];
            if (lvl == 0) {
                std::snprintf(buf, sizeof(buf),
                              "  %s (深度 %d) -> 界面档位: Alpha-Beta (主档)\n",
                              pool[i].name.c_str(), pool[i].abDepth);
            } else if (lvl > 0) {
                std::snprintf(buf, sizeof(buf), "  %s (深度 %d) -> 界面档位: AB-L%d\n",
                              pool[i].name.c_str(), pool[i].abDepth, lvl);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "  %s (深度 %d) -> !! 界面上没有这一档 (按主 AB 档出场并报警)\n",
                              pool[i].name.c_str(), pool[i].abDepth);
            }
            s += buf;
        }
        s += "  比分: 按抽中的对手分组记进报告 (那一段以「混合对手池: 出场 N 局」开头)\n";
        /*
           [2026-10] 报告必须自带"不是棋力"的口径 (与其余 agent 的自检同一约定,
           见 test_match [2.11] 的断言): 混和对手池没有权重/实例, 它的"出场 N 局"
           与比分只是**构成与抽签口径**的事实, 不能被读成"这个 agent 训得好不好"。
        */
        s += "  以上是构成/抽签口径的事实, **不是棋力** —— 它没有权重/实例, "
             "不存在'训练得好不好'这回事";
        return s;
    }

    /* 常驻实例: 与决策/训练串行 (理由见函数头那段"只读不等于可以并发") */
    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    switch (type) {
    case AGENT_DQNMCTS:
        if (m_sfDQNMCTS != nullptr) {
            return m_sfDQNMCTS->selfCheckReport();
        }
        break;
    case AGENT_PG:
        if (m_sfPG != nullptr) {
            return m_sfPG->selfCheckReport();
        }
        break;
    case AGENT_DQN:
        if (m_sfDQN != nullptr) {
            return m_sfDQN->selfCheckReport();
        }
        break;
    case AGENT_PPOMCTS:
        if (m_sfPPOMCTS != nullptr) {
            return m_sfPPOMCTS->selfCheckReport();
        }
        break;
    case AGENT_EVAB:
        if (m_sfEVAB != nullptr) {
            return m_sfEVAB->selfCheckReport();
        }
        break;
    case AGENT_SACAZ:
        if (m_sfSACAZ != nullptr) {
            return m_sfSACAZ->selfCheckReport();
        }
        break;
    case AGENT_SACAZ_MOE:
        if (m_sfSACAZMoe != nullptr) {
            return m_sfSACAZMoe->selfCheckReport();
        }
        break;
    /* [2026-09 独立类] MoE+MLP 那一支有自己的实例与自检报告 (不能落到上面那一支去) */
    case AGENT_SACAZ_MOE_MLP:
        if (m_sfSACAZMoeMlp != nullptr) {
            return m_sfSACAZMoeMlp->selfCheckReport();
        }
        break;
    case AGENT_SACAZ_OLD:
        if (m_sfSACAZOld != nullptr) {
            return m_sfSACAZOld->selfCheckReport();
        }
        break;
    case AGENT_SACAZ_OLD_MOE:
        if (m_sfSACAZOldMoe != nullptr) {
            return m_sfSACAZOldMoe->selfCheckReport();
        }
        break;
    case AGENT_DQNAB:
        if (m_sfDQNAB != nullptr) {
            return m_sfDQNAB->selfCheckReport();
        }
        break;
    /*
       [2026-09 dev-dqnmcts-moetb] DQN+MCTS (MoE+TB 专家) 的只读自检: 它报的是骨干指纹
       (专家数/topK/注意力头请求数 vs 实用数)、表示口径、搜索的 PUCT 符号、学习读数
       与终局通道 —— 全是**只能靠读数发现**的静默失效, 所以面板上必须有它一格。
       没有实例时返回空串 (与上面各支一致: "没有实例"与"报告为空"在界面上由
       getAgentWeightStatus 那一行区分)。
    */
    case AGENT_DQNMCTS_MOE:
        if (m_sfDQNMCTSMOE != nullptr) {
            return m_sfDQNMCTSMOE->selfCheckReport();
        }
        break;
    case AGENT_PPOMCTS_MLP:
        if (m_sfPPOMCTSMLP != nullptr) {
            return m_sfPPOMCTSMLP->selfCheckReport();
        }
        break;
    /*
       [2026-10 第三轮] conv2d+ResNet 专家骨干那一支: 自检报告里那一节骨干读数由
       `PPOMCTSAgent::selfCheckReport` 按 Backbone 分派给出 (见 ppomcts_agent.cpp) ——
       不在这里转述, 免得两处漂移。
    */
    case AGENT_PPOMCTS_CONV:
        if (m_sfPPOMCTSConv != nullptr) {
            return m_sfPPOMCTSConv->selfCheckReport();
        }
        break;
    /* [2026-10 第五轮] 新骨干的自检: 分派给同一个类的 selfCheckReport (按 Backbone 分支) */
    case AGENT_PPOMCTS_SEQMLP:
        if (m_sfPPOMCTSSeqMlp != nullptr) {
            return m_sfPPOMCTSSeqMlp->selfCheckReport();
        }
        break;
    /* [2026-10 第五轮] token 级 MoE 的自检: 同一个类的 selfCheckReport (按 Backbone 分派) */
    case AGENT_PPOMCTS_TOKMOE:
        if (m_sfPPOMCTSTokMoe != nullptr) {
            return m_sfPPOMCTSTokMoe->selfCheckReport();
        }
        break;
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂的自检: 同一个类的 selfCheckReport */
    case AGENT_PPOMCTS_SEQPLAIN:
        if (m_sfPPOMCTSSeqPlain != nullptr) {
            return m_sfPPOMCTSSeqPlain->selfCheckReport();
        }
        break;
    /* [2026-12] 循环深度 (seq-loop) 的自检: 同一个类的 selfCheckReport (按 Backbone 分支) */
    case AGENT_PPOMCTS_SEQLOOP:
        if (m_sfPPOMCTSSeqLoop != nullptr) {
            return m_sfPPOMCTSSeqLoop->selfCheckReport();
        }
        break;
    /* [2026-12-18] MoE conv 专家 + 思维链 的自检: 同一个类的 selfCheckReport (按 Backbone 分支) */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        if (m_sfPPOMCTSConvMoeCot != nullptr) {
            return m_sfPPOMCTSConvMoeCot->selfCheckReport();
        }
        break;
    /* [2026-11 O17] 共享 trunk 的自检: 同一个类的 selfCheckReport (里面多一节"共享口径") */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        if (m_sfPPOMCTSTokMoeShared != nullptr) {
            return m_sfPPOMCTSTokMoeShared->selfCheckReport();
        }
        break;
    /* [2026-11] MLP 专家 + 思维链 的自检: 同一个类的 selfCheckReport */
    case AGENT_PPOMCTS_MLP_COT:
        if (m_sfPPOMCTSMLPCot != nullptr) {
            return m_sfPPOMCTSMLPCot->selfCheckReport();
        }
        break;
    /* [2026-11] MLP 专家 + 贪婪杀敌 的自检: 同一个类的 selfCheckReport
       (报告里多一节"奖励 (贪婪杀敌)" —— 那一支与 mlp 结构相同, 这是面板上唯一能看出
        "它到底吃的是哪一套奖励"的地方) */
    case AGENT_PPOMCTS_MLP_KILL:
        if (m_sfPPOMCTSMLPKill != nullptr) {
            return m_sfPPOMCTSMLPKill->selfCheckReport();
        }
        break;
    /* [2026-11] token-MoE + 贪婪杀敌 的自检 (报告里多一节"奖励 (贪婪杀敌)") */
    case AGENT_PPOMCTS_TOKMOE_KILL:
        if (m_sfPPOMCTSTokMoeKill != nullptr) {
            return m_sfPPOMCTSTokMoeKill->selfCheckReport();
        }
        break;
    /* AGENT_ALPHABETA / AGENT_MCTS 在函数开头就返回了 (它们不碰常驻 agent) */
    default:
        break;
    }
    return std::string();
}

/*
 * ================================================================
 *  getMoeLoad —— 稀疏 MoE 的专家负载快照 (界面 MoeLoadView 的数据源)
 * ================================================================
 *  与 `getAgentSelfCheck` **同一把锁、同一条约束**: 常驻实例的内部计数器要在
 *  `m_agentMutex` 上读, 所以 GUI 线程不能直接调它 —— 界面侧复用自检那个 worker。
 *
 *  哪些 agent 有稀疏 MoE 层 (本工程目前这些):
 *    * AGENT_SACAZ_MOE      -> SACAZMoETbAgent    (TB 专家,  E=4 top-1)
 *    * AGENT_SACAZ_MOE_MLP  -> SACAZMoEMlpAgent   (MLP 专家, E=8 top-2)
 *    * AGENT_DQNMCTS_MOE    -> DQNMCTSMOETbAgent  (TB 专家,  E=4 top-1)
 *    * AGENT_PPOMCTS / _MLP / _CONV -> PPOMCTSAgent (seq / MLP / conv 专家各一种)
 *  前两个的**训练侧/推理侧拆分**已经接线 (`moeUsageSplit`: 训练侧由 learnBatch 在批
 *  边界累计); 第三个目前只有生命周期合计 (`moeUsage`), 所以 `splitReady=false` ——
 *  界面会明说这一点, 而不是拿合计冒充训练侧。
 *
 *  注意 `AGENT_SACAZ_OLD_MOE` (59e5233 还原版) **故意不报**: 那一支的存在意义就是
 *  复现旧行为, 它的路由读数属于"历史口径", 混进这张均衡视图只会误导。
 */
bool ChessBoard::getMoeLoad(MoeLoadSnapshot &out) const
{
    return getMoeLoad(m_agentType, out);
}

bool ChessBoard::getMoeLoad(AgentType type, MoeLoadSnapshot &out) const
{
    out = MoeLoadSnapshot();
    /* 显示名一律先填上 (见 MoeLoadSnapshot::agentName 的说明): 控件的"不适用"文案
       要靠它说清"你选的是哪一个 agent", 否则用户分不清"选错了"和"功能坏了" */
    out.agentName = agentDisplayName(type).toStdString();

    /*
       [2026-10] 实时探针的登记也在这条路径上 (见 m_liveMoeProbe 的说明)。
       **先无条件清空**: 下面每个 case 只在真拿到探针时才登记 —— 于是"换成没有 MoE 的
       agent 之后呼吸灯还留着上一个 agent 的读数"这件事不可能发生 (那种残留正是本工程
       反复栽的"静默错读数")。
    */
    m_liveMoeProbe.store(nullptr, std::memory_order_release);

    /* 与 getAgentSelfCheck 一样: 先处理掉不碰常驻 agent 的类型, 让临界区里只有一把锁 */
    if (abDepthOf(type) > 0 || type == AGENT_MCTS) {
        return false;
    }

    std::lock_guard<std::mutex> agentLock(m_agentMutex);
    switch (type) {
    case AGENT_SACAZ_MOE:
        /* 先记下"这个类型有已接线的读数" —— 实例可能是懒建的 (还没走过一步), 那时
           applicable 仍为 false, 但 capable 为 true, 界面据此报"实例还没建出来" */
        out.capable = true;
        if (m_sfSACAZMoe != nullptr) {
            out.experts = m_sfSACAZMoe->moeExpertCount();
            out.topK = m_sfSACAZMoe->moeTopK();
            m_sfSACAZMoe->moeUsageSplit(out.train, out.infer);
            m_sfSACAZMoe->moeUsage(out.total);
            out.splitReady = true;
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfSACAZMoe->moeRouteProbe(), std::memory_order_release);
        }
        break;
    case AGENT_SACAZ_MOE_MLP:
        out.capable = true;
        if (m_sfSACAZMoeMlp != nullptr) {
            out.experts = m_sfSACAZMoeMlp->moeExpertCount();
            out.topK = m_sfSACAZMoeMlp->moeTopK();
            m_sfSACAZMoeMlp->moeUsageSplit(out.train, out.infer);
            m_sfSACAZMoeMlp->moeUsage(out.total);
            out.splitReady = true;
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfSACAZMoeMlp->moeRouteProbe(), std::memory_order_release);
        }
        break;
    case AGENT_DQNMCTS_MOE:
        out.capable = true;
        if (m_sfDQNMCTSMOE != nullptr) {
            out.experts = m_sfDQNMCTSMOE->moeExpertCount();
            out.topK = m_sfDQNMCTSMOE->moeTopK();
            m_sfDQNMCTSMOE->moeUsage(out.total);
            /* 这一支还没接训练/推理拆分 -> 明说, 不拿合计冒充训练侧 */
            out.splitReady = false;
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfDQNMCTSMOE->moeRouteProbe(), std::memory_order_release);
        }
        break;
    case AGENT_PPOMCTS:
        /*
           [2026-10] PPO+MCTS 两类骨干也**有**稀疏 MoE, 而且 `PPOMCTSAgent::moeUsage`
           一直是接好的 (它把 actor 与 critic 两个网络的逐专家计数相加)。第一版只覆盖
           了三个 agent, 结果是"选到 PPO 那一支就什么都不显示" —— 用户当场报了
           "负载均衡状态控件并没有显示"。这里补上。
           **[2026-10 第二轮]** 训练侧/推理侧的拆分也补齐了: `RL::PPO::finalizeMoeBatch()`
           在批边界累计训练侧 (`moeUsageSplit`), 于是界面上这一支与 SAC 那两支**同口径**
           —— 而这一列正是判断"均衡机制有没有生效"的唯一依据 (合计里混着数量上压倒性的
           搜索前向, 见 rl/ppo.h 的说明)。
        */
        out.capable = true;
        if (m_sfPPOMCTS != nullptr) {
            out.experts = m_sfPPOMCTS->moeExpertCount();
            out.topK = m_sfPPOMCTS->moeTopK();
            m_sfPPOMCTS->moeUsage(out.total);
            m_sfPPOMCTS->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTS->moeRouteProbe(), std::memory_order_release);
        }
        break;
    case AGENT_PPOMCTS_MLP:
        out.capable = true;
        if (m_sfPPOMCTSMLP != nullptr) {
            out.experts = m_sfPPOMCTSMLP->moeExpertCount();
            out.topK = m_sfPPOMCTSMLP->moeTopK();
            m_sfPPOMCTSMLP->moeUsage(out.total);
            m_sfPPOMCTSMLP->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSMLP->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /*
       [2026-11] MLP 专家 + 思维链: 同一个类/同一个骨干 (MlpExperts, E=8 top-2), 所以读数
       口径与上面 mlp 那一支**逐字相同**; 唯一必须换掉的是实例 —— 探针也得指向自己的那一
       份, 否则呼吸灯显示的是另一支的专家路由 (两支持同时存在, 且各自在训)。
    */
    case AGENT_PPOMCTS_MLP_COT:
        out.capable = true;
        if (m_sfPPOMCTSMLPCot != nullptr) {
            out.experts = m_sfPPOMCTSMLPCot->moeExpertCount();
            out.topK = m_sfPPOMCTSMLPCot->moeTopK();
            m_sfPPOMCTSMLPCot->moeUsage(out.total);
            m_sfPPOMCTSMLPCot->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSMLPCot->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /*
       [2026-11] MLP 专家 + 贪婪杀敌: 同一个骨干 (MlpExperts, E=8 top-2), 所以读数口径与
       上面两支**逐字相同**; 唯一必须换掉的是实例与探针 —— 否则呼吸灯显示的是另一支的
       专家路由 (三支 MLP 骨干可以同时存在, 且各自在训)。
    */
    case AGENT_PPOMCTS_MLP_KILL:
        out.capable = true;
        if (m_sfPPOMCTSMLPKill != nullptr) {
            out.experts = m_sfPPOMCTSMLPKill->moeExpertCount();
            out.topK = m_sfPPOMCTSMLPKill->moeTopK();
            m_sfPPOMCTSMLPKill->moeUsage(out.total);
            m_sfPPOMCTSMLPKill->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSMLPKill->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个骨干 ⇒ 读数口径与基座逐字相同, 只换实例与探针 */
    case AGENT_PPOMCTS_TOKMOE_KILL:
        out.capable = true;
        if (m_sfPPOMCTSTokMoeKill != nullptr) {
            out.experts = m_sfPPOMCTSTokMoeKill->moeExpertCount();
            out.topK = m_sfPPOMCTSTokMoeKill->moeTopK();
            m_sfPPOMCTSTokMoeKill->moeUsage(out.total);
            m_sfPPOMCTSTokMoeKill->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSTokMoeKill->moeRouteProbe(),
                                 std::memory_order_release);
        }
        break;
    /*
       [2026-10 第三轮] 稀疏 MoE + conv 专家那一支的读数。**⚠ [2026-10-17 起] 这个槽位
       已换成独立类 `PPOMCTSConvAgent`（无 MoE 的深卷积主干）**，所以：
         * 实例还没有 -> capable=true, applicable=false（懒建，与以前一样）；
         * 实例在、但 `moeExpertCount() == 0` -> **moeFree=true**：判定为"这一支结构上
           没有 MoE"，而不是"懒建" —— 后者会让面板叫用户"先走一步"，而走了也不会出现读数
           （用户就是据此报的"MoE 负载的显示似乎没蓝色柱条"）。
    */
    case AGENT_PPOMCTS_CONV:
        if (m_sfPPOMCTSConv != nullptr) {
            out.experts = m_sfPPOMCTSConv->moeExpertCount();
            out.topK = m_sfPPOMCTSConv->moeTopK();
            m_sfPPOMCTSConv->moeUsage(out.total);
            m_sfPPOMCTSConv->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            if (out.applicable) {
                out.capable = true;
                m_liveMoeProbe.store(m_sfPPOMCTSConv->moeRouteProbe(), std::memory_order_release);
            } else {
                /* 结构上没有 MoE: 不登记探针, 也不把自己标成 capable (那是懒建的口径) */
                out.moeFree = true;
            }
        } else {
            out.capable = true;   /* 实例还没建: 这一种才该说"先走一步" */
        }
        break;
    /*
       [2026-10 第五轮] 新骨干 (seq 提特征 + 摘要适配 + 稀疏 MoE)。它**有** MoE (E=8 top-2),
       所以读数口径与 AGENT_PPOMCTS_MLP 那一支逐字相同: 训练侧/推理侧拆分由
       `RL::PPO::finalizeMoeBatch()` 在批边界累计 (与 seq 那一支同一份实现)。
    */
    case AGENT_PPOMCTS_SEQMLP:
        out.capable = true;
        if (m_sfPPOMCTSSeqMlp != nullptr) {
            out.experts = m_sfPPOMCTSSeqMlp->moeExpertCount();
            out.topK = m_sfPPOMCTSSeqMlp->moeTopK();
            m_sfPPOMCTSSeqMlp->moeUsage(out.total);
            m_sfPPOMCTSSeqMlp->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSSeqMlp->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /*
       [2026-10 第五轮] token 级 MoE 那一支: 它**没有**棋盘级 SparseMoE 层 (路由发生在
       每个 block 的 FFN 里, 每 token 各自选), 所以 `moeExpertCount()` 恒为 0 ——
       但"每专家被多少 token 选中"这个读数**是有的** (TokenMoEFFN 的生命周期计数)。
       口径差异必须写在读数里, 否则面板会把"路由粒度不同"误读成"没有 MoE":
         * experts/topK = token 级的 E/K (不是棋盘级 MoE 的 E/topK);
         * total = 每专家累计 token 计数 (一个 token 会给 k 个专家各加 1);
         * train/infer 拆分**没有** (token 级 MoE 的统计不区分前向来源) ⇒ splitReady=false;
         * **呼吸灯**: 用 token 级自己的探针 (`PPO::tokenMoeRouteProbe`), `w` 是**负载份额**
           而不是某一次 top-k 的门控概率 —— 见 token_moe.hpp 里 probe 成员的注释。
           ⚠ 这一行曾经漏掉, 用户看到的现象就是"这个模型的 MoE 负载没有呼吸显示"。
    */
    case AGENT_PPOMCTS_TOKMOE:
        out.capable = true;
        if (m_sfPPOMCTSTokMoe != nullptr) {
            out.experts = m_sfPPOMCTSTokMoe->tokenMoeE;
            out.topK = m_sfPPOMCTSTokMoe->tokenMoeK;
            m_sfPPOMCTSTokMoe->ppo.tokenMoeUsage(out.total);
            out.splitReady = false;
            out.applicable = (out.experts > 0);
            out.moeFree = !out.applicable;
            m_liveMoeProbe.store(m_sfPPOMCTSTokMoe->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /*
       [2026-11 O17] 共享 trunk 那一支: **同一个 token-MoE 骨干** (E/K 相同), 所以负载
       面板的读法与上面完全一致 —— 唯一不同的是骨干只有一份, 所以"容量/流量"读数
       天然是 tok-moe 的一半 (那是结构, 不是缺陷; 见 `PPO::criticSideMoes` 的去重)。
    */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        out.capable = true;
        if (m_sfPPOMCTSTokMoeShared != nullptr) {
            out.experts = m_sfPPOMCTSTokMoeShared->tokenMoeE;
            out.topK = m_sfPPOMCTSTokMoeShared->tokenMoeK;
            m_sfPPOMCTSTokMoeShared->ppo.tokenMoeUsage(out.total);
            out.splitReady = false;
            out.applicable = (out.experts > 0);
            out.moeFree = !out.applicable;
            m_liveMoeProbe.store(m_sfPPOMCTSTokMoeShared->moeRouteProbe(),
                                 std::memory_order_release);
        }
        break;
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂: **结构上没有任何 MoE**(棋盘级与每格
       都没有), 所以面板要走 `moeFree` 那一档 —— 文案是"这一支没有 MoE 层, 本面板不适用
       (不是故障), 想看负载请换带'稀疏MoE'字样的 agent"。
       ⚠ 这一条**必须显式写**: 不写就落进 default ⇒ 面板会报"实例还没建出来, 让它先走一步"
       (那是懒建的说法), 而它其实**永远不会有** MoE 读数 —— 与 conv-dense 那支记过的事故同类。
    */
    case AGENT_PPOMCTS_SEQPLAIN:
        out.capable = true;
        out.applicable = false;
        out.moeFree = true;          /* 不是故障: 这一支的 FFN 就是那一个共享的 */
        break;
    /*
       [2026-12] 循环深度 (seq-loop): 有棋盘级 MoE (SparseMoE<SeqTransformerExpert, 4, 1>,
       与 seq 那一支同口径), 所以负载读数与 SEQMLP/TOKMOE 同一套: 训练侧/推理侧拆分由
       `RL::PPO::finalizeMoeBatch()` 在批边界累计 (同一个类)。
    */
    case AGENT_PPOMCTS_SEQLOOP:
        out.capable = true;
        if (m_sfPPOMCTSSeqLoop != nullptr) {
            out.experts = m_sfPPOMCTSSeqLoop->moeExpertCount();
            out.topK = m_sfPPOMCTSSeqLoop->moeTopK();
            m_sfPPOMCTSSeqLoop->moeUsage(out.total);
            m_sfPPOMCTSSeqLoop->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSSeqLoop->moeRouteProbe(), std::memory_order_release);
        }
        break;
    /*
       [2026-12-18] MoE conv2d+ResNet 专家 + 思维链: 有棋盘级 MoE (SparseMoE<ConvResNetExpert,
       4, 1>) ⇒ 负载读数与 SEQMLP/TOKMOE/SEQLOOP 同一套 (同一个类)。
    */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        out.capable = true;
        if (m_sfPPOMCTSConvMoeCot != nullptr) {
            out.experts = m_sfPPOMCTSConvMoeCot->moeExpertCount();
            out.topK = m_sfPPOMCTSConvMoeCot->moeTopK();
            m_sfPPOMCTSConvMoeCot->moeUsage(out.total);
            m_sfPPOMCTSConvMoeCot->moeUsageSplit(out.train, out.infer);
            out.splitReady = !out.train.empty();
            out.applicable = (out.experts > 0);
            m_liveMoeProbe.store(m_sfPPOMCTSConvMoeCot->moeRouteProbe(),
                                 std::memory_order_release);
        }
        break;
    default:
        break;
    }
    return out.applicable;
}

/*
 * ================================================================
 *  liveMoeRoute —— "此刻哪个专家在工作" (**不加锁**)
 * ================================================================
 *  读的是 MoE 层里的无锁探针, 不是 agent 的内部状态 —— 所以本函数可以在 AI 思考中
 *  每几十毫秒调一次 (那时 `m_agentMutex` 被整段决策占着, 加锁的路径会一直阻塞)。
 *  详细理由见 chessboard.h 的 MoeLiveRoute 与 rl/sparse_moe.hpp 的 MoERouteProbe。
 *
 *  返回 false 的三种情形 (界面据此不画呼吸灯, 而不是画一排 0):
 *    * 当前 agent 不是带稀疏 MoE 的那几个 (探针没登记);
 *    * 登记过但这一帧读到"正在写"(seqlock 奇数) —— 宁可少画一帧;
 *    * 从来没有前向过 (还没走过子 / 还没训练过)。
 */
bool ChessBoard::liveMoeRoute(MoeLiveRoute &out) const
{
    /*
       两个上限必须与探针的一致 (理由见 chessboard.h 的 MoeLiveRoute): 头文件不包含
       sparse_moe.hpp, 所以只能各写一份 —— 这一行就是"两份不许漂移"的钉子。
       漂移的后果是**静默截断** (呼吸灯认不出某个专家), 所以宁可编译不过。
    */
    static_assert(MoeLiveRoute::kMaxExperts == RL::MoERouteProbe::kMaxExperts,
                  "MoeLiveRoute::kMaxExperts 与 RL::MoERouteProbe::kMaxExperts 不一致");
    static_assert(MoeLiveRoute::kMaxPicked == RL::MoERouteProbe::kMaxPicked,
                  "MoeLiveRoute::kMaxPicked 与 RL::MoERouteProbe::kMaxPicked 不一致");

    out = MoeLiveRoute();
    const RL::MoERouteProbe *probe = m_liveMoeProbe.load(std::memory_order_acquire);
    if (probe == nullptr) {
        return false;
    }

    RL::MoERouteProbe::Snapshot snap;
    if (!probe->read(snap)) {
        return false;
    }
    out.serial = snap.serial;
    out.experts = snap.experts;
    out.pickedCount = snap.picked;
    out.dense = snap.dense;
    for (int k = 0; k < MoeLiveRoute::kMaxPicked; k++) {
        out.picked[k] = snap.idx[k];
        out.pickedW[k] = snap.w[k];
    }

    RL::MoERouteProbe::Heat heat;
    probe->readHeat(heat);
    out.heatTotal = heat.total;
    out.ageSec = heat.ageSec;
    for (int i = 0; i < MoeLiveRoute::kMaxExperts; i++) {
        out.heat[i] = heat.v[i];
    }
    /* active 的判据用**热度的总量**而不是"读到了快照": 快照只是"有过前向", 而灯要表达的是
       "**现在**在干活" —— 停止计算 ~3τ 之后热度衰减到 5% 以下, 灯自己灭。 */
    out.active = (heat.total > 0.0f);
    out.available = true;
    return true;
}

/*
 * 权重文件在磁盘上的状态 (自检面板顶端那两行)。
 *
 * 判据只有一个: weightFilesOf() 给出的那些文件**在不在**、多大。文件名单一来源的
 * 理由见 weightFilesOf 的注释 (PPO+MCTS 曾经因为三份名字漂移而从来没被载入过)。
 * 这里刻意连"没找到"也报出来 —— "权重没载进来"的默认表现就是**静默地**从随机
 * 初始化开始跑, 面板上必须能看见。
 */
std::string ChessBoard::getAgentWeightStatus(AgentType type) const
{
    const std::vector<std::string> files = weightFilesOf(type);
    std::string out;
    if (files.empty()) {
        return out;      /* 纯搜索 agent: 没有权重, 不占版面 */
    }
    char buf[512];
    /*
       "启动加载有没有真的载上它"与"文件在不在"是两件事:
       文件在、但 s_weightPaths 里没有这一项, 说明**扫描的名字与实际写出的名字
       不一致** —— 那正是 PPO+MCTS 那个静默失效的形状, 所以两件事都报。
    */
    const bool loaded = (s_weightPaths.find(type) != s_weightPaths.end());
    std::snprintf(buf, sizeof(buf), "权重文件: %s\n",
                  loaded ? "启动时已载入 (扫描命中)" : "启动时**未**载入 (扫描没命中)");
    out += buf;
    for (const std::string &f : files) {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        if (!in.good()) {
            std::snprintf(buf, sizeof(buf), "  %s : 不存在\n", f.c_str());
        } else {
            const long long bytes = (long long)in.tellg();
            std::snprintf(buf, sizeof(buf), "  %s : %lld KB\n", f.c_str(), bytes / 1024);
        }
        out += buf;
    }
    if (!loaded) {
        out += "  -> 扫描没命中时, 这个 agent 跑的是随机初始化的网络"
               " (名字对不上就是静默失效, 见 weightFilesOf 的注释)\n";
    }
    return out;
}

QString ChessBoard::stagePrefix() const
{
    if (m_matchRunning.load()) {
        const int g = m_matchGameNo.load();
        const int tot = m_matchGames.load();
        const int ply = m_selfPlayMoveNo.load();
        if (g > 0) {
            return QStringLiteral("对弈 %1/%2 局 · 第 %3 手 · ").arg(g).arg(tot).arg(ply);
        }
        return QStringLiteral("对弈 · ");
    }
    if (m_selfPlaying.load()) {
        const int no = m_selfPlayMoveNo.load();
        if (no > 0) {
            return QStringLiteral("自对弈 第 %1 步 · ").arg(no);
        }
        return QStringLiteral("自对弈 · ");
    }
    return QString();
}

void ChessBoard::emitStage(const QString &stage)
{
    /*
       [P1] "问对手一手"时, 状态条上必须能看出这行字是**对手**的阶段:
       那一手走的是对手的决策代码 (它自己会 emit 自己的阶段文字, 例如"Alpha-Beta 深度 1"),
       而此刻轮到的是**学习方** —— 不加这个前缀, 用户看到的就是"轮到我走, 屏幕上却写着
       Alpha-Beta 深度 1"这种解释不通的读数 (一次决策最多闪一下, 但那一下会让人以为选错了 agent)。
    */
    const QString who = (m_opponentQueryDepth > 0) ? QStringLiteral("对手查询 · ") : QString();
    emit aiThinkingStage(stagePrefix() + who + stage);
}

/* ============================================================================
 *  ---- [2026-10] 价值评估 (EV/校准): 从每手的 V(s) 到一条曲线 ----
 * ============================================================================
 *
 * 用户口径: "在奖励窗口增加一个 tab 显示价值评估曲线"。
 *
 * 那条曲线画的是 **解释方差 EV**, 不是损失 —— 因为损失曲线 (critic MSE) 是最弱的一层
 * 证据: 它的目标是**自举**的 (TD/GAE 用 V(s')), 于是"损失在降"可以与"价值是错的"并存
 * (一个把 Q 学成常数、或者靠自举把材质当终局的网络, MSE 一样可以很低)。能与真实结果
 * 对照的两个量在 `rl/diag.h` 里早就有了 (`explainedVariance` / `calibration` /
 * `calibrationError`) —— `bench_diag` 用它们定位过一次真正的缺陷 (实测 **EV = −0.0293**
 * = "还不如常数预测", 283 个样本里 281 个落在同一个桶)。缺的只是**界面上的曲线**。
 *
 * 三个刻意的决定 (每条都对应一类"曲线会给出假读数"的风险):
 *
 *  1. **z 用真实胜负, 不用自举目标**: 每手记 (V, 走子方), 局末按胜负折算 (+1/0/−1,
 *     走子方视角)。用自举目标算 EV 是循环论证 —— "V 能预测 V 的目标"不含任何信息。
 *     折算口径抽成纯函数 (`RL::Diag::zFromGameResult`), 由 test_diag 钉住。
 *  2. **zVar ≈ 0 时不出点**: 全是和棋 (或台架截断判和) 时 EV 按定义无解, 而曲线上的 0
 *     看起来就是"V 和常数预测一样烂" —— 本工程第一次使用 EV 时踩的就是这个假 0。
 *  3. **滚动窗口而不是全程平均**: 量的是"现在准不准"。窗口**跨局保留** (与损失曲线一样
 *     是跨场连续的), 但每手都进窗口, 所以它天然是"最近这些手"。
 *
 * 代价: 每手一次 critic 前向 (MLP 骨干 ~0.14 ms, TB 骨干 ~3.6 ms), 相对一步决策
 * (0.3~8 s) 可以忽略, 而且它是**纯只读探针** (不写任何训练状态)。
 */

namespace {
/* 滚动窗口上限 (对数): 一局 ~60 手, 2000 对 ≈ 最近 30 局。 */
constexpr std::size_t kValueWindowCap = 2000;
/*
 * 出一个点至少要多少对样本。**32** (原为 64): 用户实测的典型配置是"PPO 和 AB 打 1~3 局",
 * 而**只采有 V 头那一方**的着手 ⇒ 一局 ~30 手对手 + ~30 手自己 ≈ 30 对, 两局才刚好 60 对
 * —— 于是"打开克隆训练后没有价值曲线"(用户报的)里有一半原因就是这个门槛。
 * 代价是噪声: n=32 时 ρ 的标准误差 ≈ 1/√32 ≈ 0.18, n=64 时 ≈ 0.125 ⇒ 读数行必须**把
 * pairs 一起写出来**(它已经不画在曲线上), 让人知道这个点有多可信。
 */
constexpr int kValueMinPairs = 32;
/* 折扣因子: 必须与 critic 的价值目标同一个 γ (PPOMCTSAgent 构造里的 0.99)。 */
constexpr double kValueGamma = 0.99;

/* Chess::RESULT_* -> z 的胜者口径 (0 = 红, 1 = 黑, −1 = 和/未定) */
int zWinnerOf(int result)
{
    if (result == Chess::RESULT_RED_WIN) {
        return Stone::COLOR_RED;
    }
    if (result == Chess::RESULT_BLACK_WIN) {
        return Stone::COLOR_BLACK;
    }
    return -1;
}
} // namespace

bool ChessBoard::valueProbeOf(AgentType type, Chess &pos, int color, double &out)
{
    AgentBase *base = agentInstance(type);
    if (base == nullptr) {
        return false;               /* 实例还没建 (懒建): 这一手不采 */
    }
    /*
       只有 PPO 那几支 (seq / mlp / conv) 有**标量 V 头** (critic)。SAC 三支的批评家是
       Q(s,a) 而不是 V(s), EV/校准在那边要换一套口径 (目标不同), 所以这里明确返回 false
       —— 让界面保持"没有这条读数的 agent 就说明原因"的语义, 而不是塞一个含义不同的数。
    */
    switch (type) {
    case AGENT_PPOMCTS:
    case AGENT_PPOMCTS_MLP:
    /* [2026-11] MLP 专家 + 思维链: critic 同样是标量 V(s) (同一个类), 值校准曲线同样成立 */
    case AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: critic 同样是标量 V(s); 只是**目标口径**是贪婪那一套
       (终局 x0.4 / 纯材质势能) —— 值校准曲线依然成立, 读它时必须连着奖励标签一起读 */
    case AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: critic 同样是标量 V(s) ⇒ 值校准曲线成立 */
    case AGENT_PPOMCTS_TOKMOE_KILL:
    /* [2026-10 第三轮] conv 骨干那一支的 critic 同样是标量 V(s), 所以这条读数也成立 */
    case AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 新骨干的 critic 也是标量 V(s) (同一个类), 价值校准曲线成立 */
    case AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE 的 critic 也是标量 V(s) (同一个类), 值校准曲线成立 */
    case AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂的 critic 也是标量 V(s) (同一个类) */
    case AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-11 O17] 共享 trunk 的 value 头也是标量 V(s) —— 值校准曲线同样成立 */
    /* [2026-12] 循环深度 (seq-loop) 的 critic 也是标量 V(s) (同一个类), 值校准成立 */
    case AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链 的 critic 也是标量 V(s) (同一个类) */
    case AGENT_PPOMCTS_CONV_MOE_COT:
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        return static_cast<PPOMCTSAgent *>(base)->valueOfPosition(pos, color, out);
    default:
        return false;
    }
}

void ChessBoard::valueDiagOnGameEnd(int result, int gameNo)
{
    /*
       两种 z 口径各进一份窗口 (2026-10, 用户实测"完成 4 轮对弈都没有曲线"之后补的):
         z1 = 真实胜负 (±1/0, 走子方视角) —— "V 能不能预测胜负";
         z2 = 本局最终学习口径回报 (连续量) —— "V 与 critic 真正在学的那个目标是否一致"。
       为什么两个都给: z1 只有三个取值, 被采样的那些手**结果符号全一样**时 Var(z1) = 0
       ⇒ EV 无定义 ⇒ 曲线刻意不出点 (那是对的, 但实测里很常见: 只采到一边的手 (对手不是
       PPO) 而它一路输 ⇒ 全是 −1 ⇒ 永远空)。z2 是连续量, 几乎总有方差, 于是曲线能用。
    */
    std::vector<double> zWin, zEng;
    /* z 口径 1 的 mover 序列: 从"整局数组"里按采样下标取出 (两个数组一一对应) */
    std::vector<int> sampledMovers;
    sampledMovers.reserve(m_valueGameSampleIdx.size());
    for (std::size_t s = 0; s < m_valueGameSampleIdx.size(); s++) {
        const int i = m_valueGameSampleIdx[s];
        if (i >= 0 && (std::size_t)i < m_valueGameStepMover.size()) {
            sampledMovers.push_back(m_valueGameStepMover[(std::size_t)i]);
        }
    }
    RL::Diag::zFromGameResult(m_valueGameV, sampledMovers, zWinnerOf(result), zWin);
    /*
       z 口径 2 = 该手之后的**折扣回报** (引擎口径, 每一手都有定义 ⇒ 与对手是谁无关)。
       γ 取 0.99 —— 与 `PPOMCTSAgent(env, 64, 0.99f, …)` 里那个 gamma 同一个数。
       ⚠ 它**不**是 V 的训练口径 (V 学的是学习口径、材质×0.1), 所以两者尺度不同 ⇒
         对这条 z 用的是**尺度无关**的 ρ (见 rl/diag.h 的 pearson): EV 在跨口径下会被
         尺度差吃满 (实测读到过 −24.3), 而 ρ 只问"同向吗"。
    */
    RL::Diag::zFromDiscountedReturnToGo(m_valueGameStep, m_valueGameStepMover,
                                        m_valueGameSampleIdx, kValueGamma, zEng);
    if (!zWin.empty()) {
        RL::Diag::appendWindow(m_valueWinV, m_valueWinZ, m_valueGameV, zWin,
                               kValueWindowCap);
        RL::Diag::appendWindow(m_valueWinV, m_valueWinZEng, m_valueGameV, zEng,
                               kValueWindowCap);
        m_valuePairs += (long long)zWin.size();
        m_valueGames++;
    }
    m_valueGameV.clear();
    m_valueGameSampleIdx.clear();
    m_valueGameStep.clear();
    m_valueGameStepMover.clear();

    const RL::Diag::ValueDiag dw = RL::Diag::valueDiagOf(m_valueWinV, m_valueWinZ,
                                                         kValueMinPairs, 10);
    /*
       第二条线用 **ρ(V, 引擎口径折扣回报)** 而不是 EV: 尺度无关, 所以"V 学的是学习口径、
       z 是引擎口径"这件事不再把读数毁掉 (那是用户实测"与 MCTS 对弈数值 < 0"的根因之一)。
       同时把 EV_eng 也算出来放进读数行 —— 谁想看尺度敏感的那个版本都有, 但曲线上画 ρ。
    */
    const RL::Diag::ValueDiag de = RL::Diag::valueDiagOf(m_valueWinV, m_valueWinZEng,
                                                         kValueMinPairs, 10);
    const bool rhoOk = de.enough && de.zHasVariance;
    const double rhoEng = rhoOk ? RL::Diag::pearson(m_valueWinV, m_valueWinZEng) : 0.0;
    /*
       ⚠ **每一局结束都发一次信号**, 哪怕算不出来 (值为 NaN, CurveChart 会丢掉不画点)。
       为什么: 用户实测"几轮对弈都没有曲线"时, 界面上**必须能看出为什么** —— 而"没采到
       样本(pairs 不足)"与"采到了但没有方差"是两件事, 下一步动作完全不同。
       原来把这种情况写成面板里的一行说明, 但**面板在对局结束时会整段刷新**(setPlainText),
       那一行当场被冲掉 —— 于是用户看到的就是"什么都没有"(实测踩到)。
       现在状态由**读数行**承载 (常驻控件, 不会被冲掉)。
    */
    const double nan = std::numeric_limits<double>::quiet_NaN();
    emit valueDiagSample(gameNo, dw.ok ? dw.ev : nan, rhoOk ? rhoEng : nan,
                         de.zHasVariance ? de.ev : nan,
                         dw.zHasVariance ? dw.calibErr : nan,
                         dw.n, dw.zVar, de.zVar);
    const QString nf = QStringLiteral("(n/a)");
    /*
       ⚠ 面板行**只在真的采到样本时才写** (`dw.n > 0`): 否则一场 AB-vs-EVAB 的百局对局会
       每局往面板扔一行 "pairs=0", 把面板刷满 —— 那和"每 2 秒刷一条警告"是同一类噪声,
       刷屏之后就不再有人看它了。曲线/读数行的状态仍然每局更新 (信号照发)。
    */
    if (dw.n > 0) {
        emit bcProgress(QStringLiteral(
            "[value] 价值评估: EV_win=%1 rho_eng=%2 EV_eng=%3 pairs=%4"
            " zVar_win=%5 zVar_eng=%6")
            .arg(dw.ok ? QString::number(dw.ev, 'f', 4) : nf)
            .arg(rhoOk ? QString::number(rhoEng, 'f', 4) : nf)
            .arg(de.zHasVariance ? QString::number(de.ev, 'f', 4) : nf)
            .arg(dw.n)
            .arg(dw.zVar, 0, 'f', 6).arg(de.zVar, 0, 'f', 6));
    }
}

