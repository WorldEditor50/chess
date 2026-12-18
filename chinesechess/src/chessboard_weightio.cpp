/*
 * chessboard_weightio.cpp —— **权重写盘策略** (阶段 1 / P4)
 *
 * 用户口径: "对弈期间不更新保存模型权重"。这条口径在这里落地:
 *   · 改道 (updatePlayWeightDivert / isPlayWeightDivertOn / divertedWeight*):
 *     对弈期间把**临时路径**的读写改到内存 (见 rl/weightio.hpp);
 *   · 冻结对手 (freezeOpponentToSnapshot / releaseFrozenOpponent / auditFrozen* /
 *     verifyTransientWeightPathsOnce / weightBytesEqual / weightBlobExists):
 *     开场把 B 方的权重固定成快照, 审计时逐字节比对;
 *   · 学习口径的奖励映射 (learningStepRewardOrNaN / learningTerminalRewardOrNaN);
 *   · 退出保存 (shutdownSave / saveAllInstantiatedAgentsOnExit) —— **唯一**会把
 *     权重写到正式路径的地方。
 *
 * ⚠ 三条边界不许动 (见 chessboard.h 与 docs): 标准路径永不被改道; 对弈期间
 *   一个临时文件都不落盘; 退出保存是唯一的正式落盘点。
 * 依赖: chessboard.h + chessboard_internal.hpp + rl/weightio.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "rl/weightio.hpp"

#include <QDebug>
#include <QDir>
#include <QFile>
#include <QString>

#include <fstream>
#include <iterator>
#include <string>



/*
 * 冻结快照的文件前缀 (单一来源): 每种类型一个, 免得两个类型互相覆盖
 * (与 tmpWeightsOf 同一条理由 —— 那种覆盖是静默的, 表现只是"快照不是我取的那份")。
 */
static std::string frozenSnapshotPathOf(ChessBoard::AgentType type)
{
    return std::string("weights/_temp_match_frozen_") + std::to_string((int)type);
}
static std::string frozenAuditPathOf(ChessBoard::AgentType type)
{
    return std::string("weights/_temp_match_frozen_audit_") + std::to_string((int)type);
}

/* ================================================================
 *  ---- 对弈期间的"权重不落盘" (2026-10 用户口径) ----
 * ================================================================
 *
 * 用户口径与三条边界写在 chessboard.h 的 public 段 (那里是给人看的), 机制写在
 * rl/weightio.hpp (那里是实现)。这里只做三件事: 自检前缀判据、把两个作用域合到
 * 那一个开关上、以及退出前的强制解除。
 */

/*
 * 运行期自检: "所有临时权重路径都以 WeightIO 的前缀开头"。
 * 改道的判据就是这个前缀, 而它一旦漂移 (有人新加一条临时路径用了别的名字/别的位置),
 * "对弈期间不落盘"就会**静默失效**: 那一条临时文件照旧写盘, 而读数上与生效完全一样。
 * 所以在第一次武装改道时核对一遍 —— 本工程的惯例是"约定必须有一条能响的检查"。
 */
static void verifyTransientWeightPathsOnce()
{
    static std::once_flag onceFlag;
    std::call_once(onceFlag, []() {
        const std::string paths[] = {
            TMP_WEIGHTS,
            TMP_WEIGHTS_PPOMCTS_MLP,
            /* [2026-10 第三轮] conv 骨干那一支的临时前缀也在这条检查里:
               它一旦漂出 `weights/_temp` 前缀, "对弈期间不落盘"就对它静默失效 */
            TMP_WEIGHTS_PPOMCTS_CONV,
            /* [2026-10 第五轮] 新骨干的临时前缀同样必须命中 `weights/_temp` */
            TMP_WEIGHTS_PPOMCTS_SEQMLP,
            /* [2026-12] 循环深度那一支的临时前缀也在这条检查里:
               漂出 `weights/_temp` 前缀 ⇒ "对弈期间不落盘"对它静默失效 */
            TMP_WEIGHTS_PPOMCTS_SEQLOOP,
            /* [2026-12-18] MoE conv 专家 + 思维链 那一支的临时前缀同理 */
            TMP_WEIGHTS_PPOMCTS_CONV_MOE_COT,
            TMP_WEIGHTS_SACAZ,
            TMP_WEIGHTS_SACAZ_MOE,
            TMP_WEIGHTS_SACAZ_MOE_MLP,
            TMP_WEIGHTS_SACAZ_OLD,
            TMP_WEIGHTS_SACAZ_OLD_MOE,
            TMP_WEIGHTS_DQNAB,
            TMP_WEIGHTS_DQNMCTS_MOE,
            /* 快照/审计那两条是拼出来的 (每种类型一个), 至少抽查两种类型 */
            frozenSnapshotPathOf(ChessBoard::AGENT_SACAZ),
            frozenSnapshotPathOf(ChessBoard::AGENT_DQNAB),
            frozenAuditPathOf(ChessBoard::AGENT_PPOMCTS),
        };
        QStringList bad;
        for (const std::string &p : paths) {
            if (!RL::WeightIO::isTransientPath(p)) {
                bad << QString::fromStdString(p);
            }
        }
        if (!bad.isEmpty()) {
            qWarning().noquote()
                << QStringLiteral("[weights] 这些临时权重路径没命中 '%1' 前缀, "
                                  "对弈期间它们会**照旧落盘** (改道对它们无效): %2")
                       .arg(QString::fromLatin1(RL::WeightIO::kTransientPrefix),
                            bad.join(QStringLiteral(", ")));
        }
    });
}

void ChessBoard::updatePlayWeightDivert()
{
    verifyTransientWeightPathsOnce();
    const bool want = m_playDivertMatch.load() || m_playDivertHuman.load();
    if (want == RL::WeightIO::divertEnabled()) {
        return;                     /* 状态没变: 不重复打日志 (每手都会调到这里) */
    }
    RL::WeightIO::setDivertEnabled(want);
    if (want) {
        /*
           计数从零开始: "本场改道了几次"才是报告要的数, 跨场累加会让第二场之后
           的读数说不清是哪一场的 (与 m_frozenDecisions 每次归零同一条理由)。
        */
        RL::WeightIO::resetCounters();
        qInfo().noquote()
            << QStringLiteral("[weights] 对弈期间权重不落盘: 已开启 (临时权重路径 %1* "
                              "改走内存 —— 后台训练照常, 退出时统一保存)")
                   .arg(QString::fromLatin1(RL::WeightIO::kTransientPrefix));
    } else {
        qInfo().noquote()
            << QStringLiteral("[weights] 对弈期间权重不落盘: 已关闭 "
                              "(本场改道 %1 次 / %2 字节; 之后临时权重照旧写盘)")
                   .arg((qlonglong)RL::WeightIO::divertedWrites())
                   .arg((qlonglong)RL::WeightIO::divertedBytes());
    }
}

bool ChessBoard::isPlayWeightDivertOn() const
{
    return RL::WeightIO::divertEnabled();
}

int ChessBoard::divertedWeightWrites() const
{
    return (int)RL::WeightIO::divertedWrites();
}

long long ChessBoard::divertedWeightBytes() const
{
    return RL::WeightIO::divertedBytes();
}

void ChessBoard::setHumanGameInProgress(bool on)
{
    /*
       [2026-10] "这一局人机开始了" 的**唯一**时刻: 玩家落下这一局的**第一子**时
       (`m_playDivertHuman` false -> true)。为什么在这里发信号、而不是新加一个 reset 钩子:
       * 本函数在**每次**玩家落子时都会被调 (幂等), 所以只有这个跳变能代表"新的一局";
       * 人机那条路**没有** `matchStarted` 那种"场开始"信号, 而界面需要它来给
         "行为克隆" 那条曲线建线 —— 不建线的话 `CurveChart::addPoint` 是**静默 return**,
         表现就是"人机里 BC 明明在训练, 曲线却一直空着"(2026-10 用户报的缺口)。
       为什么按"玩家第一子"算而不是按"按了开局": 启动后直接走子也是一局棋, 而那时没人
       按过开局 —— 与上面那条"对弈期间权重不落盘"的起算口径逐字一致。
    */
    const bool was = m_playDivertHuman.exchange(on);
    if (on && !was) {
        emit humanGameStarted();
    }
    /*
       [2026-10] 人机那一局的 BC 读数在**这一局结束时**(或重开一局时) 收尾:
       清掉"本局已经归零过"的标志 ⇒ 下一局的第一次采样会重新归零 (见 bcSampleForHumanTurn)。
       人机没有"场"的概念, 所以"一局"就是读数的单位 —— 与对局那条路每场归零同一个口径。
    */
    if (!on) {
        m_bcHumanSession.store(false);
    }
    updatePlayWeightDivert();
}

/*
 * freezeOpponentToSnapshot - 取开场快照 + 建冻结实例
 *
 * 返回 true = 冻结实例建好了 (B 那一手从此走它)。任何一步失败都返回 false, 并把
 * **原因**写进 outNote (由调用方写进对局报告) —— 静默失败在这里最危险: 报告照样说
 * "评估对局", 而 B 其实还是那张会被 A 改的网。
 */
bool ChessBoard::freezeOpponentToSnapshot(AgentType type, QString &outNote)
{
    outNote.clear();
    if (abDepthOf(type) > 0 || type == AGENT_MCTS) {
        outNote = QStringLiteral("%1 没有可训练权重 (纯搜索) ⇒ '冻结'平凡成立")
                      .arg(agentDisplayName(type));
        return false;
    }
    /*
       常驻实例必须先在 (快照要从它身上取)。**只在它不存在时**才走 loadAgentModel:
       已存在时再 load 会把 A 已经学到的权重覆盖掉。
    */
    if (agentInstance(type) == nullptr) {
        std::string path = defaultWeightPath(type);
        auto it = s_weightPaths.find(type);
        if (it != s_weightPaths.end()) {
            path = it->second;
        }
        /* 返回值故意忽略: 载入失败时实例仍在 (随机初始化), 与决策路径的兜底同一行为;
           这里要的只是"取快照的对象存在", 而"有没有载入"由下面那句 note 说明。 */
        const bool loaded = loadAgentModel(type, path);
        if (!loaded) {
            outNote += QStringLiteral("(提示: %1 的权重没能从 %2 载入, 快照取的是当前内存里的权重) ")
                           .arg(agentDisplayName(type))
                           .arg(QString::fromStdString(path));
        }
    }

    m_frozenSnapshotPath = frozenSnapshotPathOf(type);
    {
        std::lock_guard<std::mutex> agentLock(m_agentMutex);
        if (!saveWeightsOf(agentInstance(type), type, m_frozenSnapshotPath)) {
            outNote += QStringLiteral("!! B 方权重快照**写盘失败** ⇒ 本场没有冻结到快照 "
                                      "(回退为'只冻结学习', 见报告末行的说明)");
            m_frozenSnapshotPath.clear();
            return false;
        }
    }

    m_frozenOpponent = makeAgentInstance(type);
    if (m_frozenOpponent == nullptr) {
        outNote += QStringLiteral("!! 建冻结实例失败 (%1) ⇒ 本场没有冻结到快照")
                       .arg(agentDisplayName(type));
        m_frozenSnapshotPath.clear();
        return false;
    }
    {
        std::lock_guard<std::mutex> agentLock(m_agentMutex);
        if (!loadWeightsInto(m_frozenOpponent, type, m_frozenSnapshotPath)) {
            outNote += QStringLiteral("!! 快照载入冻结实例失败 ⇒ 本场没有冻结到快照"
                                      " (绝不能让它拿随机权重去下棋)"
                                      " 排错第一步: 比一下 makeAgentInstance 与常驻构造点的"
                                      "**构造参数**是否逐字一致 —— SAC+AZ 的两支 MoE"
                                      " 有 shared/separate 两种口径, 文件集互斥"
                                      " (`_trunk` vs `_actor`), 参数不一致就会「存得下、读不回」"
                                      " (2026-11 O1 就是这么坏的)");
            delete m_frozenOpponent;
            m_frozenOpponent = nullptr;
            QFile::remove(QString::fromStdString(m_frozenSnapshotPath));
            m_frozenSnapshotPath.clear();
            return false;
        }
    }
    m_frozenOpponentType = type;
    m_frozenDecisions.store(0);      /* 本场重新计数 (见 frozenOpponentOverrideFor) */
    /*
       ---- 快照已经把冻结实例喂饱了 ⇒ 没开审计就可以放掉内存里那一份 (2026-10) ----
       对弈期间 `m_frozenSnapshotPath` 是**写进内存**的 (它命中 weights/_temp 前缀 ⇒
       走 rl/weightio.hpp 的改道), 而它在正常口径下只被"建冻结实例"读一次。
       不开审计时那份字节再没人要 —— 留着就是"评估一场多占一份 B 方权重" (稀疏 MoE
       是 3 x 146 MB)。开了审计则**必须留着**: 审计是拿"冻结实例现在的权重"与它逐字节
       比, 而快照从未落盘, 放掉之后就没有比对方了 (见 auditFrozenOpponentWeights)。
    */
    if (!m_frozenWeightAudit) {
        RL::WeightIO::drop(m_frozenSnapshotPath);
    }
    outNote += QStringLiteral("B 方 (%1) 已冻结为**开场权重快照**: 独立实例, A 的学习"
                              "写不到它身上, 后台训练也不会碰它")
                   .arg(agentDisplayName(type));
    qInfo().noquote() << QStringLiteral("[match] 冻结对手快照: %1 -> %2")
                             .arg(agentDisplayName(type))
                             .arg(QString::fromStdString(m_frozenSnapshotPath));
    return true;
}

/*
 * releaseFrozenOpponent - 拆掉冻结实例 (并删掉两份临时文件)
 *
 * 一定由 matchAgents 的 RAII 守卫调用 (正常结束 / 被中止 / 提前 return 三条路都要走)。
 * 不释放的后果不只是内存: 下一次对弈的"类型对得上 + 角色是冻结方"会让它**继续被用**,
 * 而它的权重是上一场的快照 —— 那种错没有任何读数能反映出来。
 */
void ChessBoard::releaseFrozenOpponent()
{
    if (m_frozenOpponent != nullptr) {
        delete m_frozenOpponent;
        m_frozenOpponent = nullptr;
    }
    /*
       [2026-10 对弈期间不落盘] 这两份文件在对弈期间是**内存里**的 (改道), 所以下面那些
       QFile::remove 会是 no-op —— 真正要放掉的是内存副本, 由这两句做。放在最前面:
       路径稍后就被 clear(), 那时再也找不到它们了 (那就是"几百 MB 再也放不掉"的形状)。
    */
    if (!m_frozenSnapshotPath.empty()) {
        RL::WeightIO::drop(m_frozenSnapshotPath);
    }
    if (!m_frozenAuditPath.empty()) {
        RL::WeightIO::drop(m_frozenAuditPath);
    }
    if (!m_frozenSnapshotPath.empty()) {
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_actor"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_critic"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_q1"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_q2"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_trunk"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_v"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath + "_a"));
        QFile::remove(QString::fromStdString(m_frozenSnapshotPath));
        m_frozenSnapshotPath.clear();
    }
    if (!m_frozenAuditPath.empty()) {
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_actor"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_critic"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_q1"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_q2"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_trunk"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_v"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath + "_a"));
        QFile::remove(QString::fromStdString(m_frozenAuditPath));
        m_frozenAuditPath.clear();
    }
}

/*
 * frozenAuditOk - 逐字节审计: 冻结实例此刻的权重 vs 开场快照
 *
 * 为什么值得写: 逻辑上冻结实例没有任何写入路径, 但"逻辑上不会"在本工程不算证据 ——
 * 用户要的是"B 的权重确实没变"这个可量的结论。做法是把冻结实例的权重再存一份, 与
 * 开场快照逐字节比对 (权重文件是确定性序列化, 同一个网络存两次字节相同)。
 * 多文件家族 (PPO 两文件 / SAC 三文件 / DQNAB 三文件) 逐个后缀比。
 *
 * 只在 m_frozenWeightAudit 打开时调用 (它要额外写一次权重文件)。
 */
/*
 * [2026-10 对弈期间不落盘] 逐字节比对必须**走同一套"内存优先、磁盘回落"的读法**
 * (见 rl/weightio.hpp): 对弈期间这两份权重都在内存里, 用 ifstream 去读会两个都打不开
 * ⇒ 审计恒假 ⇒ 报告说"B 的权重变了", 而真相是"它们根本没在磁盘上"。
 * 这是"机制生效了, 读数说它没生效"的典型形状, 也正是 weightFileWritten/Readable
 * 那两处要一起改的原因。
 */
static bool weightBytesEqual(const std::string &a, const std::string &b)
{
    std::string sa, sb;
    if (!RL::WeightIO::readBytes(a, sa) || !RL::WeightIO::readBytes(b, sb)) {
        return false;
    }
    return !sa.empty() && sa == sb;
}

/* 这一份权重此刻在不在 (内存里有, 或者磁盘上有) */
static bool weightBlobExists(const std::string &path)
{
    return RL::WeightIO::exists(path);
}

bool ChessBoard::auditFrozenOpponentWeights()
{
    if (m_frozenOpponent == nullptr || m_frozenSnapshotPath.empty()) {
        return false;
    }
    const AgentType type = m_frozenOpponentType;
    const std::string audit = frozenAuditPathOf(type);
    m_frozenAuditPath = audit;
    {
        std::lock_guard<std::mutex> agentLock(m_agentMutex);
        if (!saveWeightsOf(m_frozenOpponent, type, audit)) {
            return false;
        }
    }
    /* 后缀表与 weightFilesOf 一致: 单文件 agent 就是前缀本身 */
    static const char *kSuffixes[] = { "", "_actor", "_critic", "_q1", "_q2",
                                       "_trunk", "_v", "_a" };
    bool anyCompared = false;
    for (const char *sfx : kSuffixes) {
        const std::string a = m_frozenSnapshotPath + sfx;
        if (!weightBlobExists(a)) {
            continue;      /* 这个后缀不存在 (该 agent 不是这种文件布局) */
        }
        if (!weightBytesEqual(a, audit + sfx)) {
            return false;
        }
        anyCompared = true;
    }
    return anyCompared;
}

double ChessBoard::learningStepRewardOrNaN(AgentType type, const Step &step, int mover)
{
    if (!agentHasLearningRewardTable(type)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    AgentBase *agent = agentInstance(type);
    /*
       对象还没建 = 该方在本局还没走过一手。返回 NaN 表示"这一手拿不到学习口径值",
       调用方按"还没拿到"处理 (learnOk* 只在真拿到值时才置真), 于是曲线在拿到之前
       显示引擎口径 —— 这种局面只会出现在"某一方一手都没走"的极端短局里, 正常对局
       第一手决策就会把对象建出来 (见 aiThinkForAgentRaw 的 lazy new)。
    */
    if (agent == nullptr || !agent->hasLearningReward()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (double)agent->learningStepReward(step, mover);
}

double ChessBoard::learningTerminalRewardOrNaN(AgentType type, int result, int mover)
{
    if (!agentHasLearningRewardTable(type)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    AgentBase *agent = agentInstance(type);
    if (agent == nullptr || !agent->hasLearningReward()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (double)agent->learningTerminalReward(result, mover);
}


/* ================================================================
 *  后台训练线程
 *
 *  克隆当前agent, 在独立棋盘上持续自我对弈训练.
 *  每4轮训练后将权重同步回主agent.
 *  每次训练前从主棋盘复制当前棋局状态.
 * ================================================================ */





/* ================================================================
 *  shutdownSave - 程序退出时保存所有已初始化agent的权重
 *
 *  将权重保存到 weights/ 目录下的标准路径.
 *  只保存已创建(非nullptr)的agent.
 * ================================================================ */
void ChessBoard::shutdownSave()
{
    /* 确保 weights 目录存在 */
    QDir().mkpath("weights");

    /*
       保存 aiThink / aiThinkForAgent 共享的 neural agent 权重。
       路径全部走 defaultWeightPath() —— 与"退出时统一保存"用的是同一份,
       不会再出现"存这边、读那边"的静默失效。
       (EVAB 曾经漏在这里: 它是界面上可选、能被在线训练的 agent, 但退出时从来不落盘,
        于是每次启动都从随机价值网络重新开始, 上一局学到的东西全丢。)
    */
    const int saved = saveAllInstantiatedAgentsOnExit();
    qInfo().noquote() << QStringLiteral("[weights] 退出保存: %1 个 agent 已写盘").arg(saved);
}

/*
 * saveAllInstantiatedAgentsOnExit - 退出时把**所有已实例化**的可训练 agent 存到标准路径
 *
 * 用户口径 (2026-09): "只有程序退出时再保存模型"。
 *
 * 这是**唯一**会把权重写到正式路径的地方 (另一处写盘是后台训练的临时文件
 * weights/_temp_train*)。之所以要把它单独成函数并公开: 退出路径在 MainWindow 的析构里,
 * 那里要能明确表达"这一步就是在保存", 而不是让"哪里写盘"散在多个事件回调里 ——
 * 后者正是这次卡顿的来源: 终局回调里也存一次, 而保存持 m_agentMutex 写 530 MB,
 * 把同一把锁上的 AI 决策挡住 (实测 2.4 s 的保存让一次决策从 6.1 s 涨到 8.4 s)。
 *
 * 只存 hasAgentInstance 为真的 agent: 纯搜索的 AB 各档 / MCTS 从来没有实例,
 * 也就没有权重可存 —— 与 backgroundTrainLoop 同一判据。
 */
int ChessBoard::saveAllInstantiatedAgentsOnExit()
{
    QDir().mkpath("weights");

    /*
       ---- 退出保存之前: **强行解除**对弈期间的权重改道 (2026-10) ----
       这是"不落盘"那条口径的最后一条边界: 用户完全可以在**一局棋下到一半**时关窗,
       那时 m_playDivertHuman 还开着。标准权重路径 (下面 defaultWeightPath) 本来就不
       受改道影响, 所以这条防线**不是**为了这一次保存 —— 它是为了"将来有人在退出路径上
       写临时文件"的那一天: 改道还开着的话, 那些字节会写进内存, 然后随进程一起消失,
       而日志上一切正常 (静默丢数据, 本工程最怕的形状)。
       把判据写死在这里 (而不是靠"调用方记得先解除"), 是因为退出路径只有这一个入口。
    */
    if (RL::WeightIO::divertEnabled()) {
        qInfo().noquote()
            << QStringLiteral("[weights] 退出保存: 先解除对弈期间的权重改道 "
                              "(本场改道 %1 次 / %2 字节) —— 标准权重路径本来就写磁盘")
                   .arg((qlonglong)RL::WeightIO::divertedWrites())
                   .arg((qlonglong)RL::WeightIO::divertedBytes());
        m_playDivertMatch.store(false);
        m_playDivertHuman.store(false);
        RL::WeightIO::setDivertEnabled(false);
    }

    /*
       ================================================================
        [2026-11 O2] 名单不再手抄: 直接遍历 `kWeightAgents`
       ================================================================
       事故形态 (chinesechess/docs/agent_optimization_plan_2026_11.md O2): 这里原来手抄 17 项,
       漏了 `AGENT_SACAZ_MOE_MLP` —— 它在 kWeightAgents / hasAgentInstance /
       下拉框里都有, 唯独这份保存名单没有。表现: 界面上能选、能训练, 退出后
       "什么都没写", 而且日志上只是"N 个 agent 已写盘"少了一个数, 没有任何一行报错。
       函数末尾原来那段注释自己写过这种事故的形状 ("EVAB 当年就是这么漏的"),
       说明"再加一条注释"这条路已经用尽了。

       现在改成**派生**: 保存名单 = kWeightAgents (README 说的"有实例/有权重前缀
       那一批"的单一来源)。它们一一对应, 因为"没实例就没得存", 而 kWeightAgents
       之外的 agent 根本不会被创建。

       `kLegacySavers` 是唯一的例外, 刻意保留: 这五支已从下拉框与预加载移除
       (见 kWeightAgents 的注释), 今天 `hasAgentInstance()` 恒为假 ⇒ 一行都不执行。
       留着是为"哪天真要恢复"时不必再回来补这里 —— 但**兜底条件换成 `hasAgentInstance`**,
       于是就算它们被恢复而忘了加进 kWeightAgents, 也不会又静默丢一次。
    */
    static const AgentType kLegacySavers[] = {
        AGENT_PG, AGENT_DQN, AGENT_SACAZ_OLD, AGENT_SACAZ_OLD_MOE, AGENT_DQNAB
    };
    int saved = 0;
    auto saveOne = [&](AgentType t) {
        if (!hasAgentInstance(t)) {
            return;
        }
        const bool ok = saveCurrentAgentModel(t, defaultWeightPath(t));
        qInfo().noquote() << QStringLiteral("[weights] 退出保存 %1: %2")
                                 .arg(agentDisplayName(t))
                                 .arg(ok ? QStringLiteral("成功") : QStringLiteral("失败"));
        if (ok) {
            saved++;
        }
    };
    for (AgentType t : kWeightAgents) { saveOne(t); }
    for (AgentType t : kLegacySavers) { saveOne(t); }
    return saved;
}

