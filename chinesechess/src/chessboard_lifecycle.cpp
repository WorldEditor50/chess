/*
 * chessboard_lifecycle.cpp —— **实例生命周期与启动加载** (阶段 1 / P4)
 *
 *   · 20 个 `m_sf*` 单例的定义 (静态成员初始化) 与 s_weightPaths;
 *   · startupLoad: 启动线程里"扫 weights/ -> 预建实例 -> 载权重"的整条路;
 *   · weightLoadSummary / weightLoadHint: 面板上"哪些权重没找到"的两段读数;
 *   · mixedOpponentRoundLine: 本轮训练抽到哪些陪练的一行日志;
 *   · ChessBoard 的构造与析构 (含走子线程的启停与"必须显式置 m_processStop"那条)。
 *
 * 文件末尾保留了"回放功能已移除"的历史注记 —— 它讲的是**为什么删**与**删掉的
 * 那个 nextId 错误**, 与生命周期无关但没别处可挂, 留着以免将来重写时再踩。
 * 依赖: chessboard.h + chessboard_internal.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "rl/cpuinfo.hpp"
#include "rl/mixed_opponents.hpp"
#include "rl/weightio.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QDir>
#include <QString>

#include <chrono>
#include <string>
#include <vector>



/* Static member initialization */
PGEagent *ChessBoard::m_sfPG = nullptr;
DQNAgent *ChessBoard::m_sfDQN = nullptr;
PPOMCTSAgent *ChessBoard::m_sfPPOMCTS = nullptr;
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSMLP = nullptr;
/* [2026-10-17] AGENT_PPOMCTS_CONV = **独立类** PPOMCTSConvAgent (无 MoE 的深卷积主干);
   它派生自 PPOMCTSAgent, 所以这里的指针类型不用改 (复用搜索/训练/自检一份代码) */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSConv = nullptr;
/* [2026-10 第五轮] 新骨干 (AGENT_PPOMCTS_SEQMLP): 同一个类, 不同 Backbone */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSSeqMlp = nullptr;
/* [2026-10 第五轮] token 级 MoE 那一支 (AGENT_PPOMCTS_TOKMOE): 同一个类, 不同 Backbone */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSTokMoe = nullptr;
/* [2026-10 第五轮 · 下一步实验] 无路由对照臂 (AGENT_PPOMCTS_SEQPLAIN): 同一个类, 不同 Backbone */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSSeqPlain = nullptr;
/* [2026-12] 循环深度那一支 (AGENT_PPOMCTS_SEQLOOP): 同一个类, 不同 Backbone (SeqLoop) + loopK */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSSeqLoop = nullptr;
/* [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 (AGENT_PPOMCTS_CONV_MOE_COT): 同一个类 */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSConvMoeCot = nullptr;
/*
   [2026-11 O17] actor/critic **共享 trunk** 的 token-MoE (AGENT_PPOMCTS_TOKMOE_SHARED):
   同一个类 (PPOMCTSAgent), 不同 Backbone (SeqTokenMoeShared) —— 骨干只有一份,
   所以它比 m_sfPPOMCTSTokMoe **省一整张网的内存**。
*/
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSTokMoeShared = nullptr;
/* [2026-11] 第十种骨干 (AGENT_PPOMCTS_MLP_COT): 与 mlp 那一支同一个类/同一个骨干, 只是开着档位 */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSMLPCot = nullptr;
/* [2026-11] 第十一种骨干 (AGENT_PPOMCTS_MLP_KILL): 同一个类/同一个骨干, 奖励换成贪婪杀敌 */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSMLPKill = nullptr;
/* [2026-11] 第十二种骨干 (AGENT_PPOMCTS_TOKMOE_KILL): 基座 token-MoE, 奖励换成稠密口径 */
PPOMCTSAgent *ChessBoard::m_sfPPOMCTSTokMoeKill = nullptr;
DQNMCTSAgent *ChessBoard::m_sfDQNMCTS = nullptr;
EVABAgent *ChessBoard::m_sfEVAB = nullptr;
SACAZAgent *ChessBoard::m_sfSACAZ = nullptr;
SACAZMoETbAgent *ChessBoard::m_sfSACAZMoe = nullptr;   /* 独立类: 稀疏 MoE + TB 专家 */
SACAZMoEMlpAgent *ChessBoard::m_sfSACAZMoeMlp = nullptr; /* 独立类: 稀疏 MoE + MLP 专家 */
SACAZLegacyAgent *ChessBoard::m_sfSACAZOld = nullptr;      /* 独立类, 不是 SACAZAgent 的派生类 */
SACAZLegacyAgent *ChessBoard::m_sfSACAZOldMoe = nullptr;   /* 同一口径 + TB 专家骨干 */
DQNABAgent *ChessBoard::m_sfDQNAB = nullptr;
/* DQN+MCTS (MoE+TB 专家) 那一支: 独立类 (src/dqnmctsmoetbagent.h/.cpp) */
DQNMCTSMOETbAgent *ChessBoard::m_sfDQNMCTSMOE = nullptr;
std::map<ChessBoard::AgentType, std::string> ChessBoard::s_weightPaths;

/*
 * startupLoad - 异步加载数据库和AI模型权重
 *
 * 在后台线程中运行, 完成以下工作:
 *   1. 打开 SQLite 棋局数据库
 *   2. 扫描 weights/ 目录下的预训练权重文件
 *   3. 预创建 agent 实例并加载权重
 *
 * 完成后通过 QMetaObject::invokeMethod 在主线程发送
 * startupComplete 信号, 通知 MainWindow 启用界面.
 */
void ChessBoard::startupLoad()
{
    /*
       报告本构建实际启用的 SIMD 指令集。SIMD 内核是编译期选的 (见 rl/cpuinfo.hpp),
       所以"这个二进制到底会不会用 AVX2"没法靠猜 —— 启动时打一行日志, 排查性能
       问题时就不用先怀疑环境。
    */
    qInfo().noquote() << "[SIMD]" << QString::fromStdString(RL::cpuinfo::describe());

    /*
       启动阶段的"请稍候": 读 7 组权重可能要好几秒 (老格式是十进制文本, DQN+MCTS
       一个文件就 16 MB), 界面上必须有个沙漏在转。这些信号是队列投递到 GUI 线程的,
       所以在这里(工作线程)emit 是安全的。
    */
    emit busyStarted(QStringLiteral("正在载入"),
                     QStringLiteral("读取棋局数据库与模型权重…"));

    /* ---- 1. 打开数据库 ---- */
    GameDatabase::instance().open("chess_games.db");

    /* ---- 2. 扫描权重文件 ---- */
    /*
       ---- 这一段的教训 (2026-09): "写出来的文件名"必须只有**一个来源** ----
       启动扫描的表、defaultWeightPath()、各 agent 的 saveModel(prefix) 原来是三份
       各自维护的名字。监督蒸馏+MCTS 就栽在这里: saveModel(prefix) 写的是
       `weights/ppomcts_agent.dat_actor` / `_critic`, 而扫描表里探测的是裸的
       `weights/ppomcts_agent.dat` —— 于是它的权重**从来没在启动时被载入过**
       (磁盘上确实有那 279 MB 的两个文件), 界面上却看不出任何异常。
       现在扫描的名字由 weightFilesOf() 统一给出, 它就是"saveModel(prefix) 会写出
       哪些文件"的同一份表述; 自检面板显示的也是这一份。
    */
    for (AgentType t : kWeightAgents) {
        for (const std::string &f : weightFilesOf(t)) {
            std::ifstream probe(f, std::ios::binary);
            if (probe.good()) {
                /* s_weightPaths 存的是**前缀** (单文件 agent 就是文件本身):
                   下面 load*() 都按"前缀"用 (PPO 系再各自拼 _actor/_critic)。 */
                s_weightPaths[t] = defaultWeightPath(t);
                break;
            }
        }
    }

    /* ---- 3. 预创建 self-play agent 并加载权重 ----
       每一组都记一条耗时日志: 权重可能有几百 MB, 启动慢的时候要能一眼看出是哪一组
       (实测: 稀疏 MoE 那 3 个 146 MB 文件占了大头, 其余六组加起来不到 1 秒)。 */
    auto loadClock = std::chrono::steady_clock::now();
    auto logLoad = [&loadClock](const char *what) {
        const auto now = std::chrono::steady_clock::now();
        const long long ms = (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                                 now - loadClock).count();
        qInfo().noquote() << QStringLiteral("[weights] %1: %2 ms")
                                 .arg(QString::fromUtf8(what)).arg(ms);
        loadClock = now;
    };
    /*
       [2026-10 用户口径] 这里原来还有 PG / DQN 两段预加载 (各 ~0.15 s), 与后面
       SAC 59e5233 还原版那两段。用户要求"下拉框移除 PG, DQN, SAC legacy agent,
       减少加载时间" ⇒ 这四支既不预热也不在界面上出现 (名单见 kWeightAgents 的注释)。
       它们的类与权重文件都还在: 真要用 (`decideOnEnvRawLocked` 的对应 case 仍在,
       会按需构造), 或者靠 bench/测试自己 new —— 只是不再为它们付启动时间。
    */
    /*
       [2026-11 修遗留 · §11.19.4] 下面 17 段是同构的:
         "开工信号 -> 需要才建实例 -> 剥掉探测后缀 -> loadModel -> 记一条耗时日志"
      这段不变量在拆分前是**手抄 5 遍**的 —— 剥后缀那三行
       (`prefix.size() > suffix.size() && prefix.compare(...) == 0` 然后 erase)
       在 SACAZ / SACAZ_MOE / SACAZ_MOE_MLP / DQNAB / DQNMCTS_MOE 各写了一次。
       而它的失效形状正是最怕的那种: **探测用的文件名与 loadModel 要的前缀差一个后缀时,
       载入静默失败**(或者更糟 —— 读到上一轮别的结构)。所以收成两处,
       各段只剩"怎么建 + 什么后缀 + 什么标签"这三件事。

       ⚠ **构造那一步刻意留在原地**, 不并进 `makeAgentInstance`:
         每支的构造参数与口径接线 (applyPpoBalance / 思维链档位 / 奖励口径) 都不一样,
         而"手抄一遍参数 = 结构对、口径没换"正是历史上反复栽的静默失效 (见 §11.1 第 1 条)。
         这里抽出来的只有"跟 agent 语义无关"的那一半; 每段行为与逐支手写**逐字等价**:
         同一个 emit 文案、同一次构造调用、同一条日志、同一个后缀、同一个载入顺序。
    */
    auto stripProbeSuffix = [](std::string s, const char *suffix) {
        const std::string suf(suffix);
        if (!suf.empty() && s.size() > suf.size()
            && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
            s.erase(s.size() - suf.size());
        }
        return s;
    };
    /* "需要才建 -> 记建网耗时 -> 载权重 -> 记读权重耗时"
       ⚠ `buildLabel` 必须**无条件**打一条 (空串则不打): 原来那四段里
         `logLoad("…建网…")` 就写在 `if (slot == nullptr)` 的**外面**, 于是"这次没建网、
         只读了权重"也会记一条 (耗时≈0)。启动慢的时候正是靠这两条的**差值**判断
         "是建网慢还是读盘慢", 所以它不能只在真建了网时才打。 */
    /*
       [2026-12-25] `label` 改成 QString 并由**调用方传 `agentDisplayName(AGENT_xxx)`** ——
       原来这里手抄了 12 份"监督蒸馏+MCTS (…)"字面量, 与下拉框/显示名是**第三张名字表**
       (2026-12-25 用户口径把模型名统一成 `ppo + mcts + alphazero + moe + mlp` 格式之后,
       这一处如果还手抄就会立刻漂移)。现在它从单一来源取, 名字再改这里自动跟上。
       `buildLabel` 同理改成 QString (空 = 不打): 剩下三处"建网"标签也按
       `agentDisplayName(...) + " 建网(…)"` 拼, 不许再手抄模型名。
    */
    auto loadInto = [&logLoad](auto *&slot, const QString &buildLabel, auto build,
                               const std::string &path, const QString &label) {
        if (slot == nullptr) { build(); }
        if (!buildLabel.isEmpty()) { logLoad(buildLabel.toUtf8().constData()); }
        slot->loadModel(path);
        logLoad(label.toUtf8().constData());
    };
    if (s_weightPaths.count(AGENT_PPOMCTS)) {
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS)));
        loadInto(m_sfPPOMCTS, QString(), [&]() {
            m_sfPPOMCTS = makePpomctsAgent(env);   /* 骨干 + 位置编码一处给全, 见 makePpomctsAgent */
            /* MoE 均衡 + 门控接线 (必须在任何前向之前; 见 applyPpoBalance) */
            applyPpoBalance(*m_sfPPOMCTS);
        }, s_weightPaths[AGENT_PPOMCTS], agentDisplayName(AGENT_PPOMCTS));
    }
    if (s_weightPaths.count(AGENT_EVAB)) {
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_EVAB)));
        loadInto(m_sfEVAB, QString(), [&]() {
            m_sfEVAB = new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
        }, s_weightPaths[AGENT_EVAB], agentDisplayName(AGENT_EVAB));
    }
    if (s_weightPaths.count(AGENT_DQNMCTS)) {
        emit busyMessage(QStringLiteral("正在载入 %1 权重… (文件较大，可能要几秒)").arg(agentDisplayName(AGENT_DQNMCTS)));
        loadInto(m_sfDQNMCTS, QString(), [&]() {
            m_sfDQNMCTS = new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
        }, s_weightPaths[AGENT_DQNMCTS], agentDisplayName(AGENT_DQNMCTS));
    }
    if (s_weightPaths.count(AGENT_SACAZ)) {
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_SACAZ)));
        loadInto(m_sfSACAZ, QString(), [&]() {
            m_sfSACAZ = new SACAZAgent(env, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
        }, stripProbeSuffix(s_weightPaths[AGENT_SACAZ], "_actor") /* 路径是前缀: 去掉结尾的 "_actor" */,
           agentDisplayName(AGENT_SACAZ));
    }
    if (s_weightPaths.count(AGENT_SACAZ_MOE)) {
        /*
           用户要求"程序启动时加载所有模型": 这个变体也在这里预加载 (以前为了启动速度
           改成了懒加载 —— 它一个模型是三个文件、每个 146 MB)。
           代价是启动变慢, 所以: (a) 它在七组权重里放**最后**, 前面几组几秒就完事、
           用户能在沙漏窗里看到进度一条条过; (b) 期间由"请稍候"沙漏窗给反馈;
           (c) 下面每载一组都记一条耗时日志, 慢了能一眼看出是哪一组。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重… (3 个 146 MB 文件)").arg(agentDisplayName(AGENT_SACAZ_MOE)));
        loadInto(m_sfSACAZMoe,
                 /* 拆开量: 5 个网络 x 28.7 M 参数的"分配 + 随机初始化"本身就不是小数目 */
                 agentDisplayName(AGENT_SACAZ_MOE) + QStringLiteral(" 建网(5 x 28.7M 参数)"),
                 [&]() {
            m_sfSACAZMoe = createSACAZMoETbAgent(env, false, m_dynamicReward);
        }, stripProbeSuffix(s_weightPaths[AGENT_SACAZ_MOE], "_actor"),
           agentDisplayName(AGENT_SACAZ_MOE) + QStringLiteral(" 读权重(3 x 146 MB)"));
    }
    if (s_weightPaths.count(AGENT_SACAZ_MOE_MLP)) {
        /*
           [2026-09 独立类] MoE+MLP 那一支的预加载: 与 TB 那一块对称, 只换类/前缀/文件数。
           共享口径写 4 个文件 (trunk + 三个头), 所以拨掉的是 "_actorhead" 后缀
           (不是独立口径的 "_actor")。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_SACAZ_MOE_MLP)));
        loadInto(m_sfSACAZMoeMlp,
                 agentDisplayName(AGENT_SACAZ_MOE_MLP) + QStringLiteral(" 建网(稀疏 MoE + MLP 专家)"),
                 [&]() {
            m_sfSACAZMoeMlp = createSACAZMoEMlpAgent(env, false, m_dynamicReward);
        }, stripProbeSuffix(s_weightPaths[AGENT_SACAZ_MOE_MLP], "_actorhead"),
           agentDisplayName(AGENT_SACAZ_MOE_MLP) + QStringLiteral(" 读权重(4 个文件)"));
    }
    /*
       [2026-10 用户口径] 这里原来是 SAC 的 59e5233 **行为还原版**两支的预加载
       (MLP 骨干 43 ms + MoE/TB 骨干 "建网 4499 ms + 读权重 6300 ms")。
       与 PG/DQN 一起从启动路径上摘掉了 —— 省下来的 ~11.2 s 里, **这一支占 10.8 s**。
       还原版的能力没有被删: `SACAZLegacyAgent` 两个 Backbone 都在,
       `test_sacaz` [14] 节与 `bench_sacaz_vs_ab --legacy` 仍在跑它们; 界面上只是选不到。
    */
    if (s_weightPaths.count(AGENT_PPOMCTS_MLP)) {
        /*
           监督蒸馏+MCTS 的 MLP 专家变体 (2026-09)。它排在 TB 那一支**前面**: MLP 专家
           的权重小得多 (约 3.6 M 参数, 几 MB), 读起来是毫秒级, 放在大的那组之前
           能让启动日志的顺序更好读。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_MLP)));
        loadInto(m_sfPPOMCTSMLP, QString(), [&]() {
            /*
               前 5 个参数与 TB 那一支的构造**逐字一致** (hidden 64 / gamma 0.99 /
               lr 0.001 / c_puct 1.414), 后三个是 PPOMCTSAgent 的默认值
               (expertHidden 64 / moeAuxCoef 0.1 / withGrad true) —— 它们必须写出来,
               因为骨干是第 9 个参数。参数含 MoE 结构, 写错会让 save/load 的结构指纹
               对不上 (每一轮都载入失败)。
            */
            m_sfPPOMCTSMLP = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
            applyPpoBalance(*m_sfPPOMCTSMLP);
        }, s_weightPaths[AGENT_PPOMCTS_MLP], agentDisplayName(AGENT_PPOMCTS_MLP));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_TOKMOE_KILL)) {
        /* [2026-11] token-MoE + 贪婪杀敌 的预加载: 与上面那块对称, 只换实例/前缀。
           构造必须走 makePpomctsTokMoeKillAgent —— 口径只有它给全。 */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_TOKMOE_KILL)));
        loadInto(m_sfPPOMCTSTokMoeKill, QString(), [&]() {
            m_sfPPOMCTSTokMoeKill = makePpomctsTokMoeKillAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoeKill);
        }, s_weightPaths[AGENT_PPOMCTS_TOKMOE_KILL], agentDisplayName(AGENT_PPOMCTS_TOKMOE_KILL));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_MLP_COT)) {
        /*
           [2026-11] MLP 专家 + 思维链的预加载: 与上面 mlp 那一块对称, 只换实例/前缀。
           构造必须走 makePpomctsMlpCotAgent —— 第一档思维链档位 (C1 PV / C2 定招后复核 /
           C3 候选带宽 / C6 决策说明) 只有它给全。手抄一遍参数会得到一个"结构一样、档位
           没开"的实例, 而档位不进权重文件: 载入成功、对弈照跑, 只是读数安静地少一节 ——
           这正是本工程反复栽的那种静默失效。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_MLP_COT)));
        loadInto(m_sfPPOMCTSMLPCot, QString(), [&]() {
            m_sfPPOMCTSMLPCot = makePpomctsMlpCotAgent(env);
            applyPpoBalance(*m_sfPPOMCTSMLPCot);
        }, s_weightPaths[AGENT_PPOMCTS_MLP_COT], agentDisplayName(AGENT_PPOMCTS_MLP_COT));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_MLP_KILL)) {
        /*
           [2026-11] MLP 专家 + 贪婪杀敌 的预加载: 与上面两块对称, 只换实例/前缀。
           构造必须走 makePpomctsMlpKillAgent —— 奖励口径 (greedyKill + 四个系数) 只有它给全。
           手抄一遍参数的后果**尤其隐蔽**: 结构完全一样, 载入成功、对弈照跑, 只是这一支
           安静地在用 mlp 的老奖励 —— 正是本工程反复栽的那种静默失效。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_MLP_KILL)));
        loadInto(m_sfPPOMCTSMLPKill, QString(), [&]() {
            m_sfPPOMCTSMLPKill = makePpomctsMlpKillAgent(env);
            applyPpoBalance(*m_sfPPOMCTSMLPKill);
        }, s_weightPaths[AGENT_PPOMCTS_MLP_KILL], agentDisplayName(AGENT_PPOMCTS_MLP_KILL));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_CONV)) {
        /*
           [2026-10 第三轮] conv2d+ResNet 专家骨干那一支的预加载: 与 MLP 那块对称。
           它的权重最小 (819,948 参数 ≈ 4.3 MB 文本), 读盘是毫秒级。
           ⚠ 构造必须走 makePpomctsConvAgent: 第 6 个参数在 conv 专家里是**通道数**,
           手抄成 64 会让结构指纹对不上 (表现是每一轮载入都失败)。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_CONV)));
        loadInto(m_sfPPOMCTSConv, QString(), [&]() {
            m_sfPPOMCTSConv = makePpomctsConvAgent(env);
            applyPpoBalance(*m_sfPPOMCTSConv);
        }, s_weightPaths[AGENT_PPOMCTS_CONV], agentDisplayName(AGENT_PPOMCTS_CONV));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_SEQMLP)) {
        /*
           [2026-10 第五轮] 新骨干的预加载: 与上面 Conv 那一块对称。
           构造必须走 makePpomctsSeqMlpAgent (含 2d 位置编码 + 唯一构造点) —— 手抄一遍
           参数会让结构指纹对不上 (表现是每一轮载入都失败)。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_SEQMLP)));
        loadInto(m_sfPPOMCTSSeqMlp, QString(), [&]() {
            m_sfPPOMCTSSeqMlp = makePpomctsSeqMlpAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqMlp);
        }, s_weightPaths[AGENT_PPOMCTS_SEQMLP], agentDisplayName(AGENT_PPOMCTS_SEQMLP));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_TOKMOE)) {
        /*
           [2026-10 第五轮] token 级 MoE 的预加载: 与上面两块对称。
           构造必须走 makePpomctsTokMoeAgent (含 2d 位置编码 + E/K 配置) ——
           手抄一遍会让"权重里的 #TOKMOE 标记 / 参数量"与网对不上, 每次载入都失败。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_TOKMOE)));
        loadInto(m_sfPPOMCTSTokMoe, QString(), [&]() {
            m_sfPPOMCTSTokMoe = makePpomctsTokMoeAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoe);
        }, s_weightPaths[AGENT_PPOMCTS_TOKMOE], agentDisplayName(AGENT_PPOMCTS_TOKMOE));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_TOKMOE_SHARED)) {
        /*
           [2026-11 O17] 共享 trunk 的预加载: 与上面那一块对称。
           构造必须走 makePpomctsTokMoeSharedAgent —— 它给出 E/K + 2d 编码 + 思维链档位
           + 叶子融合开关; 手抄一遍会让"权重布局 (骨干只有一份 / `_critic` 只有价值头)"
           与网对不上, 每次载入都失败。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_TOKMOE_SHARED)));
        loadInto(m_sfPPOMCTSTokMoeShared, QString(), [&]() {
            m_sfPPOMCTSTokMoeShared = makePpomctsTokMoeSharedAgent(env);
            applyPpoBalance(*m_sfPPOMCTSTokMoeShared);
        }, s_weightPaths[AGENT_PPOMCTS_TOKMOE_SHARED], agentDisplayName(AGENT_PPOMCTS_TOKMOE_SHARED));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_SEQLOOP)) {
        /*
           [2026-12] 循环深度那一支的预加载: 与上面几块对称。
           构造必须走 makePpomctsSeqLoopAgent (含 loopK=2 + 2d 位置编码) —— 手抄一遍会让
           权重里的 `#LOOP:2` 标记 / 参数量与网对不上, 每次载入都失败。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_SEQLOOP)));
        loadInto(m_sfPPOMCTSSeqLoop, QString(), [&]() {
            m_sfPPOMCTSSeqLoop = makePpomctsSeqLoopAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqLoop);
        }, s_weightPaths[AGENT_PPOMCTS_SEQLOOP], agentDisplayName(AGENT_PPOMCTS_SEQLOOP));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_SEQPLAIN)) {
        /*
           [2026-10 第五轮 · 下一步实验] 无路由对照臂的预加载: 与上面几块对称。
           构造必须走 makePpomctsSeqPlainAgent (含 **2d 位置编码**) —— 手抄一遍会让
           "权重里的 POS2D 标记 / 参数量" 与网对不上, 每次载入都失败。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_SEQPLAIN)));
        loadInto(m_sfPPOMCTSSeqPlain, QString(), [&]() {
            m_sfPPOMCTSSeqPlain = makePpomctsSeqPlainAgent(env);
            applyPpoBalance(*m_sfPPOMCTSSeqPlain);
        }, s_weightPaths[AGENT_PPOMCTS_SEQPLAIN], agentDisplayName(AGENT_PPOMCTS_SEQPLAIN));
    }
    if (s_weightPaths.count(AGENT_PPOMCTS_CONV_MOE_COT)) {
        /*
           [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 的预加载: 与上面几块对称。
           构造必须走 makePpomctsConvMoeCotAgent (ConvExperts + 实测档思维链) ——
           手抄一遍会让"参数量 / 档位"与权重对不上。前缀沿用
           `weights/ppomcts_conv_agent.dat`（MoE 版 conv 的既有检查点, 1,291,884 参数）。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_PPOMCTS_CONV_MOE_COT)));
        loadInto(m_sfPPOMCTSConvMoeCot, QString(), [&]() {
            m_sfPPOMCTSConvMoeCot = makePpomctsConvMoeCotAgent(env);
            applyPpoBalance(*m_sfPPOMCTSConvMoeCot);
        }, s_weightPaths[AGENT_PPOMCTS_CONV_MOE_COT], agentDisplayName(AGENT_PPOMCTS_CONV_MOE_COT));
    }
    if (s_weightPaths.count(AGENT_DQNAB)) {
        emit busyMessage(QStringLiteral("正在载入 %1 权重… (主干 146 MB + 两个头)").arg(agentDisplayName(AGENT_DQNAB)));
        loadInto(m_sfDQNAB,
                 agentDisplayName(AGENT_DQNAB) + QStringLiteral(" 建网(主干 37.5 M 参数)"), [&]() {
            m_sfDQNAB = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                             DQNABAgent::Backbone::SparseMoeTb);
        }, stripProbeSuffix(s_weightPaths[AGENT_DQNAB], "_trunk") /* 探测串是 <prefix>_trunk */,
           agentDisplayName(AGENT_DQNAB) + QStringLiteral(" 读权重(主干 + V 头 + A 头)"));
    }
    if (s_weightPaths.count(AGENT_DQNMCTS_MOE)) {
        /*
           [2026-09 dev-dqnmcts-moetb] DQN+MCTS (MoE+TB 专家) 的预加载: 与 DQN+AB 那块对称。
           ⚠ 这里"建网"本身就不便宜 (稀疏 MoE + 4 个 TB 专家 = ~29 M 参数的
           "分配 + 随机初始化"), 与 TB 那一组 SAC 一样: 单独记一条耗时日志,
           启动慢的话能一眼看出是这一步, 而不是"读文件慢"。DQN+AB 也是同样地
           在启动时**急切**建网 (用户口径: 启动时加载所有模型), 所以这里照做。
           `denseMoe` 走默认值 false (就是稀疏路由那一支; 等参数对照组只在 bench 里开)。
        */
        emit busyMessage(QStringLiteral("正在载入 %1 权重…").arg(agentDisplayName(AGENT_DQNMCTS_MOE)));
        loadInto(m_sfDQNMCTSMOE,
                 agentDisplayName(AGENT_DQNMCTS_MOE) + QStringLiteral(" 建网(稀疏 MoE + 4 个 TB 专家)"),
                 [&]() {
            m_sfDQNMCTSMOE = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                                                   1.0f, 1.5f);
        }, stripProbeSuffix(s_weightPaths[AGENT_DQNMCTS_MOE], "_trunk"),
           agentDisplayName(AGENT_DQNMCTS_MOE) + QStringLiteral(" 读权重(主干 + Q 头)"));
    }

    /* ---- 4. 启动时给每个**已加载的模型**跑一遍自检 (2026-09) ---- */
    /*
       用户的要求是"所有模型都配上自检方法", 而自检的价值不只是"界面上有个面板":
       它的契约是**只读、可重复调用、不动棋盘** (见 aiagent.h), 所以启动时把每个已
       加载的模型都跑一遍非常便宜 (每个几十微秒, 大头是 alpha-beta 那一次 1 层搜索),
       而且能立刻暴露"权重根本没载进来 / 结构与文件对不上"这类**静默失效**。
       这里每个模型只打一行 (表示层摘要), 完整报告在界面右侧的"模型自检"面板
       (以及那个"全部模型自检"按钮给的横向对照)。
    */
    {
        QStringList checked;
        for (AgentType t : kWeightAgents) {
            if (!hasAgentInstance(t)) {
                continue;
            }
            const QString firstLine =
                QString::fromStdString(getAgentSelfCheck(t)).section(QLatin1Char('\n'), 0, 0);
            qInfo().noquote() << QStringLiteral("[selfcheck] %1: %2")
                                     .arg(agentDisplayName(t), firstLine);
            checked << agentDisplayName(t);
        }
        if (checked.isEmpty()) {
            qInfo().noquote()
                << QStringLiteral("[selfcheck] 没有已加载的模型 (weights/ 下没有权重文件; "
                                  "纯搜索 agent 的自检在界面上看)");
        }
    }

    /* ---- 5. 启动后台训练 & 通知主线程加载完成 ---- */
    emit busyMessage(QStringLiteral("初始化完成"));
    emit busyFinished();
    m_startupComplete = true;

    /* 启动后台训练线程 (神经网络agent持续自我对弈提升棋力) */
    startBackgroundTraining();

    QMetaObject::invokeMethod(this, [this]() {
        emit startupComplete();
    }, Qt::QueuedConnection);
}

/*
 * weightLoadSummary - 启动时"有没有模型"的一句话 (界面用; 见头文件里的说明)
 *
 * 为什么要有它: 用户报障"点击开局模型未载入", 查下来是"`weights/` 是 gitignore 的运行期
 * 产物, 没存过权重时它就是空的" —— 代码没错, 但这件事**只在日志/自检面板里**说, 而用户
 * 按"开局"时看不到那两处。于是"没有模型"表现为"AI 下得像随机", 没有任何人能看见的提示。
 * 这一行就挂在**对局列表**(开局后必看的那个面板) 的最上面。
 *
 * 判据用的是 `s_weightPaths` (启动扫描的命中结果), 所以它只有在扫描之后才有意义 ——
 * 调用点是 startupComplete 之后 (见 MainWindow 的连接)。
 */
std::string ChessBoard::weightLoadSummary() const
{
    QStringList have;
    QStringList missing;
    for (AgentType t : kWeightAgents) {
        if (s_weightPaths.count(t) != 0) {
            have << agentDisplayName(t);
        } else {
            missing << agentDisplayName(t);
        }
    }

    /*
       ⚠ 这一行会被放进 QListWidget 的**单个条目**里 —— 所以不许有换行
         (换行会被压平成一团, 比不写还难读)。细节在 weightLoadHint() 里 (tooltip)。
    */
    if (have.isEmpty()) {
        return QStringLiteral("⚠ 未载入任何模型权重 (%1 组全缺) —— 权重是运行期产物, "
                              "正常关窗 (退出程序) 后才会写到 weights/ (悬停看说明)")
                   .arg(missing.size()).toStdString();
    }
    if (!missing.isEmpty()) {
        return QStringLiteral("启动时载入 %1/%2 组权重; 缺失: %3 (这些 agent 从随机初始化开始)")
                   .arg(have.size()).arg(have.size() + missing.size())
                   .arg(missing.join(QStringLiteral(", "))).toStdString();
    }
    return QStringLiteral("启动时载入 %1/%2 组权重 (全部命中)")
               .arg(have.size()).arg(have.size()).toStdString();
}

std::string ChessBoard::weightLoadHint() const
{
    QStringList have;
    QStringList missing;
    for (AgentType t : kWeightAgents) {
        if (s_weightPaths.count(t) != 0) {
            have << agentDisplayName(t);
        } else {
            missing << agentDisplayName(t);
        }
    }

    QString s;
    if (have.isEmpty()) {
        s += QStringLiteral("⚠ 没有载入任何模型权重\n");
        s += QStringLiteral("weights/ 下没有权重文件 (%1 组全部缺失): %2\n")
                 .arg(missing.size()).arg(missing.join(QStringLiteral(", ")));
        s += QStringLiteral("此时每个 agent 都从**随机初始化**开始 —— 棋力接近随机。\n"
                            "这不是模型坏了, 而是**还没有权重**。\n");
        s += QStringLiteral("\n权重是**运行期产物** (weights/ 被 .gitignore 忽略, "
                            "所以新克隆的仓库里本来就没有):\n"
                            "  · **正常关窗 (退出程序)** 时按标准名字写出 (shutdownSave);\n"
                            "  · 对弈期间**一律不落盘** (2026-10 用户口径: 对弈期间不更新保存"
                            "模型权重) —— 学习照常, 退出时统一保存;\n"
                            "  · 非正常结束 (任务管理器 / 崩溃 / 关机) **不会**保存, 那一场的"
                            "更新会丢。\n");
        s += QStringLiteral("\n每个文件在不在, 看右侧\"模型自检\"面板第一段 "
                            "(它印的是**实际文件名**, 不是前缀)。");
    } else {
        s += QStringLiteral("启动时载入 %1/%2 组权重\n")
                 .arg(have.size()).arg(have.size() + missing.size());
        if (!missing.isEmpty()) {
            s += QStringLiteral("缺失: %1\n(这些 agent 从随机初始化开始)")
                     .arg(missing.join(QStringLiteral(", ")));
        }
    }
    return s.toStdString();
}

/*
   [2026-10 第四轮] 把"这一轮训练抽到了哪些对手"写成一行日志。
   为什么要有它: 采样比例错了 (少一档 AB / 全抽 MCTS) 在损失曲线上**完全看不出来**,
   而这一行是界面路径上唯一能看见它的地方 (工具侧的对应读数是 train_ppo 的直方图)。
   口径: 每轮一行, 列出"名字 (占比) 局数/手数"; 全 0 局的对手也印出来, 便于发现问题。
*/
QString mixedOpponentRoundLine(const PPOMCTSAgent &ag)
{
    const std::vector<PPOMCTSAgent::OpponentUse> pool = ag.trainOpponentUsage();
    if (pool.empty()) {
        return QString();
    }
    QString s = QStringLiteral("[train] 混合对手: 共 %1 局 |").arg(ag.mixedOpponentGames());
    for (std::size_t i = 0; i < pool.size(); i++) {
        s += QStringLiteral(" %1(%.3f) %2局/%3手")
                 .arg(QString::fromStdString(pool[i].name))
                 .arg((double)pool[i].weight, 0, 'f', 3)
                 .arg(pool[i].games)
                 .arg(pool[i].plies);
    }
    s += QStringLiteral(" | 学习方进轨迹 %1 手").arg(ag.learnerPlyCount());
    return s;
}
ChessBoard::ChessBoard(QWidget *parent) :
    QWidget(parent),
    selectID(-1),
    color(Stone::COLOR_RED),
    state(STATE_IDEL),
    m_currentGameId(-1),
    m_moveCount(0),
    m_dbEnabled(false),
    m_agentType(AGENT_ALPHABETA)
{
    /*
       [2026-10 第四轮] 混合对手池的**默认值来自那四个常量** (单一来源): 只有一处决定
       "出厂口径", 而界面上那个勾选框 (setMixedOpponentTrainingEnabled) 改的是运行期值。
    */
    m_mixedOpponents.store(BG_TRAIN_MIXED_OPPONENTS);
    m_mixedMctsShare.store(BG_TRAIN_MCTS_SHARE);
    m_mixedMctsSims.store(BG_TRAIN_OPPONENT_MCTS_SIMS);
    m_mixedAbDepth.store(BG_TRAIN_OPPONENT_AB_DEPTH);
    /*
       [2026-12-25 用户口径] "行为克隆走 SFT，行为克隆关闭走 RL" ——
       **进程级策略目标开关的初值必须与界面初始状态一致**: BC 默认关 (`m_bcTeacherDepth = 0`)
       ⇒ 初值 = 0 ⇒ RL (真 PPO + 有效那一配)。
       为什么要在构造时同步一次: 上面那个 setter 只在下拉框**变化**时被调,
       而"界面开着、用户从没碰过下拉框"是最常见的情况 —— 不同步的话训练会停在库默认
       (监督蒸馏), 也就是"用户以为在跑 RL、其实是 SFT" (静默错配)。
       ⚠ 这是**行为改动**: 界面后台训练/在线学习默认从"监督蒸馏"切到真 PPO。
         命令行与单测不受影响 (它们不构造 ChessBoard; 且 hint 默认 -1 ⇒ 一个字段都不动)。
    */
    PPOMCTSAgent::setBcTrainingHint(m_bcTeacherDepth.load() > 0 ? m_bcTeacherDepth.load() : 0);
    qInfo().noquote() << QStringLiteral("[train] 初始训练口径: %1").arg(ppoTrainingObjectiveLine());
    connect(this, &ChessBoard::sendResult,
            this, &ChessBoard::checkGameOver, Qt::QueuedConnection);
    initThinkVisuals();
    processThread = std::thread(&ChessBoard::process, this);
}


ChessBoard::~ChessBoard()
{
    /* 先停止后台训练 */
    stopBackgroundTraining();

    {
        QMutexLocker locker(&mutex);
        /*
           m_processStop 是 process() **唯一**的退出条件 (见 chessboard.h 的成员注释):
           state = TERMINATE 只表示"这一局完了", 线程会留在等待里继续服务下一局 ——
           所以关窗时必须显式置位, 否则 join() 会一直等下去。
        */
        m_processStop = true;
        state = STATE_TERMINATE;
        condit.wakeAll();
    }
    if (processThread.joinable()) {
        processThread.join();
    }
}


/* ================================================================
 *  [2026-10 移除] 回放功能 (applyDbStep / loadReplayGame / replayPrev /
 *  replayNext / applyReplayStep)
 * ================================================================
 *  这五个函数连同 MainWindow 侧的回放 UI 一起删除。删的理由是这条链路
 *  **结构性不可达**, 不是"没用": 写入端从未接线 (`GameDatabase::startGame /
 *  recordMove / endGame` 全仓零调用, 见 chinesechess/docs/analysis.md 第 357 行与
 *  chinesechess/docs/issues_review.md 第 1000 / 2739 行), 所以"选历史对局 -> 逐步回放"
 *  永远走不到。`GameDatabase` 与 chess_games.db 保留 (构造函数里那句 open 不动)。
 *
 *  顺带记一条被删掉的修正, 免得将来重写时再踩: 原来的三处回放代码都写成
 *  `step->nextId = dbStep.toX;` —— 把终点**列坐标**(0..8) 当成了棋子 id;
 *  moveForward/moveBack 会用 nextId 去索引 m_children 并结算收益, 语义完全错,
 *  而且 step->valid 一直是 false。
 */

