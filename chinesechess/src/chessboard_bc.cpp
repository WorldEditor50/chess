/*
 * chessboard_bc.cpp —— **行为克隆 (BC) 的界面侧** (2026-11 结构优化 · 阶段 1 / P3)
 *
 * 从 `chessboard.cpp` 搬出来的整块 BC: 入口 (bcSupported / bcReportText) / 老师与学生
 * 的配对 (bcHasStudent / bcTeacherName) / 采样与在线更新 (bcCollectFromStudent(模板) /
 * bcOnStudentMove / bcSampleForHumanTurn) / 报告 (bcComposeReport / bcFinishMatchReport) /
 * 连败自动克隆的接线 (autoBcOnGameEnd)。
 *
 * ⚠ `bcCollectFromStudent` 是**模板成员**, 它的 14 个实例化点全在本 TU 内
 *   (bcOnStudentMove 里按 agent 类型分支调用) ⇒ 可以安全地一起搬。若哪天在别的 TU
 *   调用它, 那 14 个特化就得跟着走 —— 编译期会立刻报"找不到定义"。
 *
 * ⚠ 纯判据 (连败阈值那套) 不在本 TU: 它在 `rl/bc_auto.hpp` (test_bc_auto 钉住),
 *   本 TU 只做"读判据 -> 调 agent"。
 *
 * 本 TU **不**负责: 决策 (chessboard_think.cpp) / 对打 (chessboard_match.cpp) /
 *                  后台训练 (chessboard_bgtrain.cpp, P3-b 待搬)。
 * 依赖:        chessboard.h + chessboard_internal.hpp + bcagent.hpp / rl/bc_auto.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "bcagent.hpp"      /* BC 胶水层: sampleFrom / update (与工具侧同源) */
#include "rl/bc_auto.hpp"   /* 连败自动克隆的纯判据 */
#include "rl/sparse_moe.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QString>

#include <chrono>
#include <string>
#include <vector>


/* ============================================================================
 *  ---- 行为克隆 (BC) 的界面入口 (2026-10) ----
 * ============================================================================
 * 五件事 (顺序即实现顺序):
 *   1. bcSupported  : 哪些 agent 有 BC 路径 (PPO 两支 + SAC 三支);
 *   2. runBcOn      : 一次运行 (四种 agent 类共用; 流程在 src/bcrun.hpp);
 *   3. behaviorCloningWorker: 后台线程主体 (独占 agent + 暂停后台训练 + 发信号);
 *   4. startBehaviorCloning / bcReportText: 界面调的那两个入口。
 *
 * 为什么这些放在 chessboard.cpp 而不是 mainwindow.cpp: 独占 agent 的两个机制
 * (`m_agentMutex` 与 `pauseBackgroundTraining`) 都在这一侧。理由与三条行为约定
 * 见 chessboard.h 里 startBehaviorCloning 上面那一整段。
 */

bool ChessBoard::bcSupported(AgentType type)
{
    switch (type) {
    case AGENT_PPOMCTS:
    case AGENT_PPOMCTS_MLP:
    /* [2026-11] MLP 专家 + 思维链: 同一个类 + 同一套胶水层 (档位只改搜索口径, 不改 BC 通路) */
    case AGENT_PPOMCTS_MLP_COT:
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同一个类 + 同一套胶水层 (奖励口径只改训练信号, 不改 BC 通路) */
    case AGENT_PPOMCTS_MLP_KILL:
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类 + 同一套胶水层 */
    case AGENT_PPOMCTS_TOKMOE_KILL:
    /* [2026-10 第三轮] conv 骨干那一支也走同一条 BC 路径 (同一个类 + 同一个胶水层) */
    case AGENT_PPOMCTS_CONV:
    /* [2026-10 第五轮] 新骨干: 同一个类 + 同一个胶水层 (BC 由 bcGradSparse 走合法列口径) */
    case AGENT_PPOMCTS_SEQMLP:
    /* [2026-10 第五轮] token 级 MoE: 同一个类 + 同一套胶水层 (BC 用 bcGradSparse 走合法列口径) */
    case AGENT_PPOMCTS_TOKMOE:
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类 + 同一套胶水层 */
    case AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-11 O17] 共享 trunk: 同一个类 + 同一套胶水层 (BC 走 bcGradSparse 合法列口径) */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
    /* [2026-12] 循环深度: 同一个类 + 同一套胶水层 (BC 走 bcGradSparse 合法列口径) */
    case AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类 + 同一套胶水层 (档位不改 BC 通路) */
    case AGENT_PPOMCTS_CONV_MOE_COT:
    case AGENT_SACAZ:
    case AGENT_SACAZ_MOE:
    case AGENT_SACAZ_MOE_MLP:
        return true;
    default:
        /*
           剩下的类型各有**明确**的理由, 而不是"还没做"含糊过去:
             * Alpha-Beta 四档 / MCTS : 没有可训练参数 (没有策略头可克隆);
             * PG / DQN / DQN+MCTS / DQN+AB / EVAB: 有策略头, 但本轮只把 BC 接到了
               PPO 与 SAC 两条线 (PG/DQN 已从界面下拉框移除, EVAB/DQN+AB 的 BC 口径
               需要各自单独定义 —— 见 chinesechess/docs/behavior_cloning_2026_10.md 的"边界");
             * SAC+AZ-59e5233 两支: 行为还原版, 按本工程惯例不许新机制渗进去。
        */
        return false;
    }
}

QString ChessBoard::bcReportText() const
{
    std::lock_guard<std::mutex> lock(m_bcMutex);
    return m_bcReport;
}

/* ============================================================================
 *  ---- [2026-12-25] 行为克隆 ↔ 策略目标: "行为克隆走 SFT，行为克隆关闭走 RL" ----
 * ============================================================================
 * 用户口径 (原话): **"行为克隆走 SFT，行为克隆关闭走 RL"**。
 *
 * 落地方式只有一行: 这里 (BC 开关的**唯一**写入点) 把当前 BC 状态写进
 * `PPOMCTSAgent::setBcTrainingHint(depth)` 这个**进程级**开关; 由 agent 在**训练入口**
 * (`trainSelfPlay` / `learnFromSearchStep` / `beginOnline`) 读它并套策略目标:
 *     BC 开 (depth > 0) ⇒ `Distill`  (**SFT**: 监督蒸馏, 与 BC 那条"模仿老师"同族);
 *     BC 关 (depth == 0) ⇒ `ClippedPpo` (**RL**: 真 PPO) + 有效那一配
 *                          (搜索根 Q 基线 / β=1 / 丢弃 A<0 / λ=0.95)。
 *
 * 为什么是"一个进程级开关 + 训练入口读"而不是"给每个 agent 设一次":
 *   界面的训练入口有十几处 (主 agent 的在线学习 + 12 个后台训练 clone, 而且 clone 是
 *   **每轮新建**的对象)。逐个接线必然漏一处, 而漏的表现是"界面在训 SFT 却以为是 RL"
 *   —— 本工程"旋钮打错边、静默没生效"已经踩过好几次 (见 opt_ledger_2026_12.md §0.1 第 1 条)。
 *
 * ⚠ 这是一条**行为改动**: 界面默认 BC = 关 ⇒ 后台训练/在线学习从"监督蒸馏"切到**真 PPO**。
 *   为了不静默: 每次切换都打一行 qInfo (`[train] 策略目标: …`), 内容读 `trainingObjectiveLine()`。
 *   库/命令行那条路不受影响: hint 默认 -1 ⇒ 一个字段都不动 (逐位不变)。
 * ============================================================================
 */
void ChessBoard::setBcTeacherDepth(int depth)
{
    const int prev = m_bcTeacherDepth.load();
    m_bcTeacherDepth.store(depth);
    /* 界面口径 → agent 层的进程级开关 (BC 开 ⇒ SFT; 关 ⇒ RL) */
    PPOMCTSAgent::setBcTrainingHint(depth > 0 ? depth : 0);
    if (prev != depth) {
        const bool bcOn = (depth > 0);
        qInfo().noquote()
            << QStringLiteral("[train] 行为克隆 %1%2 ⇒ 训练策略目标 = %3")
                   .arg(bcOn ? QStringLiteral("开") : QStringLiteral("关"))
                   .arg(bcOn ? QStringLiteral("(老师 AB 深度 %1)").arg(depth)
                             : QStringLiteral(""))
                   .arg(bcOn ? QStringLiteral("**SFT** (监督蒸馏: 对搜索访问分布的交叉熵)")
                             : QStringLiteral("**RL** (真 PPO: 裁剪代理+GAE, "
                                              "优势基线=搜索根Q / β=1 / 丢弃A<0 / λ=0.95)"));
    }
}

/* 现在生效的"策略目标 + BC 状态"一行话 (自检面板 / 日志 / 单测读它) */
QString ChessBoard::ppoTrainingObjectiveLine() const
{
    const int depth = bcTeacherDepth();
    if (depth > 0) {
        return QStringLiteral("SFT(监督蒸馏) | 行为克隆=开(老师 AB 深度 %1)").arg(depth);
    }
    return QStringLiteral("RL(真PPO: 优势基线=搜索根Q, β=1, 丢弃A<0, λ=0.95) | 行为克隆=关"
                          " | critic 只剩截断自举, 见自检面板的 critic 用途行");
}

/* ============================================================================
 *  ---- 行为克隆 (BC): 与 AB 对弈时"顺便"克隆 (2026-10) ----
 * ============================================================================
 * 用户口径: **"在与 abagent 对弈时可另外勾选行为克隆训练, 不另外单独做行为克隆训练"**。
 * 接口与三条行为约定的说明在 chessboard.h; 这里只记实现上的四个决定:
 *
 *   1. **样本在 moveForward 之前取**: 那一刻棋盘还是"对手将要走的那一步"的**原局面**,
 *      而 `step` 就是它真正要走出的那一手 —— 两者严格对应同一个局面, 这正是这条样本
 *      全部准确性的来源 (与 [O1] 的吃子读数、学习口径的即时奖励是同一个时序要求,
 *      三个都必须在同一处取, 否则它们描述的不是同一手棋)。
 *      做法: 在棋盘锁里面**拷一份** Chess (几 KB), 出了锁再去做 BC ——
 *      锁的顺序因此只有一种 (棋盘锁 -> agent 锁), 与 getAgentSelfCheck 一致。
 *   2. **每一条 AB 着法立刻更新一次**, 而不是攒够 64 条再更新: 一局只有几十手 AB 着法,
 *      攒批等于这一局白克隆。批 = 缓冲区里最近 `kBcBatch` 条 (不足就用全部)。
 *   3. **只在"训练对局"模式下生效**: 评估/只对弈声称"权重不变", 而 BC 是学习 ——
 *      让它在那两种模式下偷偷改权重, 正是 P0-b 修掉的那类静默失效。
 *   4. **不额外占时间**: 更新发生在"对手走完、下一手决策之前"的空档里, 只短暂持有
 *      agent 锁; 一次更新在 MLP 骨干上是毫秒级 (TB 骨干几十毫秒), 相对一步决策
 *      (0.3~8 s) 可以忽略。
 */

/* 这几个刻度放在文件里 (与其它 BG_* 同一手法), 改它们等于改学习问题 */
namespace {
constexpr int    kBcBatch     = 32;      /* 一次更新的批 (缓冲区不足时用全部) */
constexpr std::size_t kBcBufCap = 512;   /* 样本缓冲上限 (FIFO; 512 x 1710 x 4B ≈ 3.5 MB) */
constexpr float  kBcLr        = 0.002f;  /* 与命令行工具 train_bc 的默认一致 */
constexpr int    kBcReportEveryUpdates = 8;   /* 面板上每几次更新打一行 (第一次必打) */
/*
 * ---- 保真度采样 (那条"行为克隆"曲线) ----
 * `kBcFidEvery`: 每几次 actor 更新算一次一致率/CE。
 * `kBcFidWindow`: 在"最近多少条样本"上算 —— 曲线量的是**当前窗口**的保真度, 不是
 *   全程平均 (全程平均会把"早期很烂"永久混在里面, 趋势就看不出来了)。
 * `kBcFidMin`: 窗口至少几条才开始算: 1 条样本上的一致率只有 0% 或 100%, 那是噪声,
 *   画上去会被读成"一开始就很差/很好"。
 * 代价: 一次 evaluate = 窗口条数的前向 (≤64 次, MLP 骨干约 10~30 ms), 每 4 次更新一次
 *   ⇒ 相对一步决策 (0.3~8 s) 可以忽略。
 */
constexpr int    kBcFidEvery  = 4;
constexpr std::size_t kBcFidWindow = 64;
constexpr std::size_t kBcFidMin    = 8;
} // namespace

bool ChessBoard::bcHasStudent(AgentType a, AgentType b)
{
    /*
       只看"有没有学生"。老师不再由对手充当 (2026-10 用户口径: 下拉框选 AB, 与对手
       无关), 所以"对手是不是 AB"这件事**完全不参与**判定 —— 两边都是 AB 时
       bcSupported 全为假, 照样返回 false (没有学生就没有可克隆的策略头)。
    */
    return bcSupported(a) || bcSupported(b);
}

/*
 * bcTeacherName - 深度 -> 显示名 (唯一来源)
 *
 * 界面下拉框、对局报告、模型自检面板全都用这一份: 三处各写一遍的话, 迟早出现
 * "下拉框写着 L2 而报告里印着深3"这种**看起来像功能坏了**的不一致。
 * 名字本身取自 agentDisplayName (与 A/B 下拉框同一份), 所以选老师的下拉框与
 * 选对手的下拉框用的是同一套叫法。
 */
QString ChessBoard::bcTeacherName(int depth)
{
    switch (depth) {
    case AB_L1_DEPTH: return agentDisplayName(AGENT_AB_L1);
    case AB_L2_DEPTH: return agentDisplayName(AGENT_AB_L2);
    case AB_L3_DEPTH: return agentDisplayName(AGENT_AB_L3);
    case AB_DEPTH:    return agentDisplayName(AGENT_ALPHABETA);
    default:
        /*
           [2026-12] **更深的老师 5..9**（用户口径:"增加 ab-agent-5,6,7,8,9 做 SFT"）。
           界面下拉框里能当**对手**的 AB 只有 4 档, 但"克隆老师"的深度是一个自由整数
           (`ABAgent::getBestMove(color, depth)` 直接吃它) ⇒ 名字在这里给。
           ⚠ 实测代价（每手一个标签, 本机）: d5 1.1 s / d6 8.5 s; 外推 d7 ≈ 70 s、
           d8 ≈ 10 min、d9 ≈ 1.2 h —— 界面的 BC 是"学生每落一手打一个标签", d7 以上
           会看起来卡死; 批量深老师 SFT 请走命令行 `train_bc --depth=N --soft=1`。
        */
        if (depth >= 5 && depth <= 9) {
            return QStringLiteral("AB深度%1").arg(depth);
        }
        /* 0 = 关; 其它值不该出现 —— 但不要静默: 报告里要看得出来 */
        return QStringLiteral("(未选老师)");
    }
}

void ChessBoard::bcResetMatchStats(const QString &agentLabel, const QString &teacherLabel)
{
    /*
       ⚠ 这里**不清 `m_bcHumanSession`**: 那个人机侧的"一局一次"标志的清除点是
       setHumanGameInProgress(false) (终局 / 重开), 而不是每次归零。混在一起的话,
       人机那条路会在"第一次采样归零"之后又被谁重置一次标志 ⇒ 每手都归零一次 ⇒
       读数永远只有 1 条样本 (看起来像"克隆没生效")。
    */
    m_bcBuf.clear();
    m_bcSamples = 0;
    m_bcUpdates = 0;
    m_bcMissed = 0;
    m_bcLastCe = -1.0;
    m_bcFirstCe = -1.0;
    m_bcLastTop1 = -1.0;
    m_bcLastPTeacher = -1.0;
    m_bcLastFidCe = -1.0;
    m_bcLastWindow = 0;
    /* 软目标那条路的累计量也要清 (否则报告里的 targetH 会跨场平均) */
    m_bcTargetEntropySum = 0.0;
    m_bcSoftSamples = 0;
    m_bcMatchAgent = agentLabel;
    m_bcMatchTeacher = teacherLabel;
    /* 在线训练那条路的基线 (见 m_bcOnlineBase 的说明): onlineSteps = 当前 - 基线 */
    m_bcOnlineBase = m_trainSampleNo.load();
    std::lock_guard<std::mutex> lock(m_bcMutex);
    m_bcReport.clear();
}

/*
 * 一条样本 -> 一次 actor 更新 (学生自己的局面 + 下拉框那一档 AB 的着法当标签)。
 *
 * **模板**: 四种 agent 类 (PPO 两支共用 PPOMCTSAgent; SAC 三支各一个类) 的
 * sampleFrom/update 是不同的重载, 所以由调用方按具体类型分发 (见 bcOnStudentMove)。
 */
template <class AgentT>
void ChessBoard::bcCollectFromStudent(AgentT *ag, const Chess &pos, int color,
                                      const Step &teacher,
                                      const std::vector<Step> &softMoves,
                                      const std::vector<float> &softProbs)
{
    /*
       ⚠ `sampleFrom` 会把 agent 自己的棋盘引用改成它正在编码的局面 (agent 的编码器
       读的是自己那份 Chess) —— 而那份就是本棋盘的 `env`。跑完要还原: 不还原的话,
       下一个决策虽然会 `env = chess` 覆盖掉它, 但"BC 顺手换掉了 agent 手里的棋盘"
       这件事一旦在别的路径上暴露, 表现是"AI 在一个不存在的局面上下棋", 极难查。
    */
    Chess boardBefore = ag->chess;

    RL::BCSample s;
    /* 软目标时用多老师重载 (分布); 否则 one-hot。两条路的合法性闸门是同一份实现。 */
    const bool ok = softMoves.empty()
                        ? BC::sampleFrom(*ag, pos, color, teacher, s)
                        : BC::sampleFrom(*ag, pos, color, softMoves, softProbs, s);
    ag->chess = boardBefore;
    if (!ok) {
        /*
           没做成样本的两种情形都**不是**崩溃, 但都不能静默: 要么这个局面没有合法
           着法 (终局), 要么老师的着法不在合法集里 (视角/索引不一致 —— 那是缺陷)。
           记进 m_bcMissed, 报告里会印出来。
        */
        m_bcMissed++;
        return;
    }

    if (m_bcBuf.size() >= kBcBufCap) {
        m_bcBuf.erase(m_bcBuf.begin());
    }
    m_bcBuf.push_back(s);
    m_bcSamples++;
    /*
       [2026-10] 软目标那条路上顺手累加**老师侧**的目标熵 H(t) (报告里要用):
       软目标的 CE 下界是 H(t) (CE = H(t) + KL(t‖π)), 不印 H(t) 的话"CE 变大了"这句话
       就没法解读 —— 是学生学差了, 还是老师本身就模糊? 这里记的是**样本上**的 H(t)
       (与 `train_bc` 报告里那个"标签"行同一口径: 同一条样本的同一个量)。
    */
    if (!softMoves.empty()) {
        m_bcTargetEntropySum += BC::targetEntropyOf(s);
        m_bcSoftSamples++;
    }

    const std::size_t take = std::min<std::size_t>((std::size_t)kBcBatch, m_bcBuf.size());
    std::vector<RL::BCSample> batch(m_bcBuf.end() - (long)take, m_bcBuf.end());
    const BC::UpdateStat u = BC::update(*ag, batch, kBcLr);
    if (!std::isfinite(u.ce)) {
        /* 这一批一条都没用上 (目标全落空 / 结构不合格): 只记不计 */
        return;
    }
    if (m_bcFirstCe < 0.0) {
        m_bcFirstCe = (double)u.ce;
    }
    m_bcLastCe = (double)u.ce;
    m_bcUpdates++;

    /*
       面板上的实时一行 (每 kBcReportEveryUpdates 次一次, 第一次必打)。
       刻意留 ASCII 记号 (samples= / updates= / CE= / teacher-depth=): verify_bc_ui.ps1
       要用 UIA 断言它 —— 脚本必须是 ASCII-only (无 BOM 的 .ps1 会被按 ANSI 解码)。
       `teacher-depth=` 这一项 (2026-10) 是给"报告里的老师是不是下拉框选的那一档"用的:
       面板在**对局进行中**只会追加这一行 (整段刷新要等自检刷新时机), 所以老师档位必须
       出现在这一行里 —— 否则脚本只能等到对局结束才断言得到 (第一版就是这么假失败的)。
    */
    if (m_bcUpdates == 1 || (m_bcUpdates % kBcReportEveryUpdates) == 0) {
        emit bcProgress(QStringLiteral("[BC] 克隆 AB 的着法: samples=%1 updates=%2"
                                       " 批=%3 CE=%4 (目标落空 %5) [teacher-depth=%6 soft=%7]")
                            .arg(m_bcSamples).arg(m_bcUpdates).arg((qulonglong)take)
                            .arg(m_bcLastCe, 0, 'f', 4).arg(m_bcMissed)
                            .arg(m_bcTeacherDepth.load())
                            .arg(m_bcSoftTarget.load() ? 1 : 0));
    }
    /*
       ---- 报告正文也刷新一次 (2026-10) ----
       人机那条路没有"场结束"这个时机, 而面板在别的时机 (选中 agent / 每一手探索后 /
       每场结束) 会**整段刷新**(setPlainText) —— 只在场末写报告的话, 人机里勾了克隆
       也读不到任何读数 (用户看到的就是"勾了没用")。正文只有几行字符串拼接, 相对一次
       actor 更新 (毫秒级) 可以忽略。
    */
    {
        std::lock_guard<std::mutex> lock(m_bcMutex);
        m_bcReport = bcComposeReport();
    }

    /*
       ---- 保真度采样: "克隆得像不像老师" (曲线与图下读数用) ----
       与上面那行**文本进度**是两件事: 进度行说的是"练到第几次", 这里说的是"练得怎么样"。
       四个量的口径与命令行 `train_bc` 完全一致 (同一个 `BC::evaluate`):
         * 一致率 = 策略头单独选中的着法 == 老师那一手 的比例 —— 这是 BC 的**训练目标本身**,
           也是唯一能回答"克隆到底成不成功"的数 (它上升**不是**棋力证据, 报告里写明了);
         * P(老师着法) = 策略头给老师那一手的平均概率 (0~1, 画图时 ×100);
         * CE = 同一个合法集掩码口径下的批平均交叉熵;
         * 窗口 = 最近 `kBcFidWindow` 条样本 (量的是**当前**水平, 不是全程平均)。
    */
    if (m_bcUpdates > 0 && (m_bcUpdates % kBcFidEvery) == 0
        && m_bcBuf.size() >= kBcFidMin) {
        const std::size_t w = std::min<std::size_t>(kBcFidWindow, m_bcBuf.size());
        std::vector<RL::BCSample> window(m_bcBuf.end() - (long)w, m_bcBuf.end());
        BC::Metrics fm;
        BC::evaluate(*ag, window, fm);
        if (fm.n > 0) {
            m_bcLastTop1 = fm.top1Pct;
            m_bcLastPTeacher = fm.pTeacher;
            m_bcLastFidCe = fm.ce;        /* 注意: **不是** m_bcLastCe (那是训练批的口径) */
            m_bcLastWindow = fm.n;
            emit bcFidelitySample((int)m_bcUpdates, fm.top1Pct, fm.pTeacher, fm.ce, fm.n);
        }
    }
}

void ChessBoard::bcOnStudentMove(AgentType studentType, const Chess &pos, int color)
{
    const int depth = m_bcTeacherDepth.load();
    if (depth <= 0) {
        return;
    }
    /*
       ---- 老师那一手: 在**局面副本**上现场搜一次 ----
       为什么用副本: ABAgent 的搜索会真的 moveForward/moveBack (它会改 `history`,
       见 aiThinkRaw 里那段 AB 分支的说明) —— 直接拿 `pos` 去搜, 就会把搜索过程写进
       这条样本的**状态编码**里 (编码要看规则历史), 样本当场被污染, 而且看不出来。
       所以搜索用另一个副本, `pos` 保持"学生要落子前那一刻"的原样。
       为什么**不加锁**: 搜索只用这个局部副本、不碰 agent、也不碰共享的 `env`,
       所以它不属于"棋盘锁 / agent 锁"那一对临界区; 深度 1~4 实测 0~90 ms 一次。
    */
    Chess teacherBoard = pos;
    Step teacher;
    /*
       ---- [2026-10] 软目标 (用户问题: "不直接使用 onehot、通过 abagent 计算概率分布
            再进行行为克隆是否会更好?") ----
       打开时老师给出的是**多深度一致性的分布** (深度 1..D 各投一票), 而不是一只手。
       为什么用"多深度一致性"而不是"根分值 Boltzmann": AB 的根循环是窗口写法, 非最优
       孩子的返回是**界**而不是精确分值 ⇒ 拿它做 softmax 等于在裁剪 artifact 上克隆
       (理由与实测都在 bcagent.hpp 的 softTargetFromAB 与文档 §9)。
       实测结论 (4000 局面 / 深度 3 / 8 epoch / **4 个种子**成对比较, 见文档 §9): 两个指标
       **方向相反** —— 可比口径 **留出 KL (CE − H(t)) 4/4 都更低** (2.379→1.866), 硬口径
       **留出 top-1 略低** (38.59%→36.78%, 3/4 个种子且符号不一致 ⇒ 只能算"没变好");
       `train−留出` 差 4/4 都更小 (0.427→0.280) 且策略熵不塌; 代价约 +12~14% 打标签时间。
       所以它是**可选开关**, 默认关 (与"动态奖励/对手入训"同一口径)。
    */
    std::vector<Step> softMoves;
    std::vector<float> softProbs;
    if (m_bcSoftTarget.load()) {
        if (!BC::softTargetFromAB(teacherBoard, color, depth, depth, softMoves, softProbs)) {
            m_bcMissed++;
            return;
        }
        teacher = softMoves.front();        /* 报告/落空计数仍用最深那一层的主着法 */
    } else {
        ABAgent ab(teacherBoard, depth);
        teacher = ab.getBestMove(color);
    }
    if (!teacher.valid) {
        /* 这个局面没有合法着法 (终局) —— 与"目标落空"合并计数, 报告里会印出来 */
        m_bcMissed++;
        return;
    }

    AgentBase *base = agentInstance(studentType);
    if (base == nullptr) {
        /* 学生还没有实例 (懒建): 这一手当作没选老师 —— 建实例是决策路径的职责 */
        m_bcMissed++;
        return;
    }
    /*
       只短暂持有 agent 锁: 对弈线程在这一刻没有别的 agent 工作, 而自检 worker
       可能正好在读同一个 agent 的权重 (它是另一条线程) —— 那一层必须挡住。
    */
    std::lock_guard<std::mutex> lock(m_agentMutex);
    switch (studentType) {
    case AGENT_PPOMCTS:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    case AGENT_PPOMCTS_MLP:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-11] MLP 专家 + 思维链: 同一个类, 同一份采集 (学生实例由 agentInstance 按类型给) */
    case AGENT_PPOMCTS_MLP_COT:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-11] MLP 专家 + 贪婪杀敌: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_MLP_KILL:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-11] token-MoE + 贪婪杀敌: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_TOKMOE_KILL:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-10 第三轮] conv 骨干那一支: 与另外两支 PPO 同一个类 ⇒ 同一份采集 */
    case AGENT_PPOMCTS_CONV:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-10 第五轮] 新骨干: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_SEQMLP:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-10 第五轮] token 级 MoE: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_TOKMOE:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_SEQPLAIN:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-12] 循环深度: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_SEQLOOP:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_CONV_MOE_COT:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    /* [2026-11 O17] 共享 trunk: 同一个类, 同一份采集 */
    case AGENT_PPOMCTS_TOKMOE_SHARED:
        bcCollectFromStudent(static_cast<PPOMCTSAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    case AGENT_SACAZ:
        bcCollectFromStudent(static_cast<SACAZAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    case AGENT_SACAZ_MOE:
        bcCollectFromStudent(static_cast<SACAZMoETbAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    case AGENT_SACAZ_MOE_MLP:
        bcCollectFromStudent(static_cast<SACAZMoEMlpAgent *>(base), pos, color, teacher, softMoves, softProbs);
        break;
    default:
        break;      /* bcHasStudent 已经拦过了; 这里只是不让它静默走错路 */
    }
}

/*
 * bcSampleForHumanTurn - 人机那条路上的"学生走一手 -> 一条样本" (2026-10)
 *
 * 用户口径要的就是这个: **与人类棋手对弈时照常克隆** (老师来自下拉框, 与人无关)。
 * 对局循环 (playMatchGame) 里已经有一个"落子前拷好的局面", 人机这条路没有 ——
 * 所以在这里自己拷一份, 之后与对局那条路**共用同一段** bcOnStudentMove。
 *
 * 锁序: 先拿棋盘锁拷完就放, 再进 bcOnStudentMove 里的 agent 锁 —— 与对局循环、
 * getAgentSelfCheck 一样只有"棋盘 -> agent"这一种顺序。
 *
 * 三个闸门 (与对局那条路逐条对齐, 否则"人机能偷偷改权重"就会重演 P0-b 那个洞):
 *   * 老师深度 > 0 (下拉框不是"关");
 *   * 模式 = 训练对局;
 *   * 这一手的 AI 那一支**能做 BC 学生** (纯搜索的 AB/MCTS 没有策略头可克隆)。
 */
void ChessBoard::bcSampleForHumanTurn(AgentType studentType, int color)
{
    if (m_bcTeacherDepth.load() <= 0) {
        return;
    }
    if (m_matchMode.load() != MATCH_TRAIN) {
        return;
    }
    if (!bcSupported(studentType)) {
        return;
    }
    /*
       人机没有"场"的概念, 所以读数按**一局**归零: 第一次采样时归零一次
       (exchange 保证只有第一次为真), 终局/重开时由 setHumanGameInProgress(false) 清标志。
       不归零的话"这一局一条都没克隆"会带上上一局的读数 (那是假的读数);
       每手都归零的话读数永远只有 1 条样本 (看起来像"克隆没生效")。
    */
    if (!m_bcHumanSession.exchange(true)) {
        bcResetMatchStats(agentDisplayName(studentType),
                          bcTeacherName(m_bcTeacherDepth.load()));
    }
    Chess pos;
    {
        QMutexLocker locker(&mutex);
        pos = chess;
    }
    bcOnStudentMove(studentType, pos, color);
}

/*
 * 报告正文 (每做一次 actor 更新就刷新一次 -> 面板随时读得到当前读数)。
 *
 * 为什么抽成一个函数 (2026-10): 报告有两个消费时机 —— "对局结束" (对局那条路) 与
 * "面板每次刷新" (人机那条路**没有场结束**, 只在场末写的话面板一刷新就把读数冲掉,
 * 用户看到的就是"勾了没用")。正文只写一份, 两个时机都调它, 读数不会分叉。
 *
 * 三条读数必须一起给, 缺一个就会被误读:
 *   * samples/updates: "克隆到底有没有在发生" (全是 0 就说明下拉框还停在"关"上);
 *   * CE 的变化 (第一条 -> 最后一条): "有没有在学" —— 只看最后一个 CE 没法判断方向;
 *   * targetMissed: **目标落空**的条数 (视角/索引不一致的信号), 非零必须显眼。
 */
QString ChessBoard::bcComposeReport() const
{
    if (m_bcMatchAgent.isEmpty() && m_bcSamples == 0 && m_bcMissed == 0) {
        return QString();       /* 本场没开这个功能: 不写报告 (面板上保留上一次的读数) */
    }
    QString text;
    /*
       ⚠ 行尾那个 `[teacher-depth=N]` 是**机器记号** (ASCII, 0 = 关): verify_bc_ui.ps1
       要断言"报告里印的老师就是下拉框选的那一档" —— 而档位的显示名是中文, 那个脚本
       必须 ASCII-only (无 BOM 的 .ps1 会被 Windows PowerShell 按 ANSI 解码, 代码里的
       中文会把脚本解析坏)。与自检面板里的 "MaxVio / Loss-Free" 同一个做法。
    */
    text += QStringLiteral("=== 对局中行为克隆 (BC): 学生=%1, 老师=%2 (下拉框选)"
                           " [teacher-depth=%3] ===\n")
                .arg(m_bcMatchAgent.isEmpty() ? QStringLiteral("(未记录)") : m_bcMatchAgent,
                     m_bcMatchTeacher.isEmpty() ? QStringLiteral("(未记录)") : m_bcMatchTeacher,
                     QString::number(m_bcTeacherDepth.load()));
    /*
       ⚠ 这一行里的 ASCII 记号 (match-summary / samples= / updates= / targetMissed= /
       onlineSteps=) 是**刻意**的: tools/verify_bc_ui.ps1 用 UIA 读面板文本断言它,
       而那个脚本必须 ASCII-only (无 BOM 的 .ps1 会被 Windows PowerShell 按 ANSI 解码,
       代码里的中文会把脚本解析坏)。与自检面板里的 "MaxVio / Loss-Free" 同一个做法:
       机器要读的记号用 ASCII, 其余照旧用中文。
       [2026-10] `onlineSteps=` = 这一场里**在线训练(探索+预训练)**上报过多少次损失。
       BC 与它是两个独立开关 (都能开), 所以"都开着"与"只有一个在跑"必须分得开 ——
       否则用户看到的 CE 趋势到底是谁造成的就没法判断。
       [2026-10 修] 这条报告原来把上面那句写在 emit 出去的一行里 —— 而面板在**对局结束时
       会整段刷新**(setPlainText), 那一行当场被冲掉 ⇒ 脚本读不到 "match-summary"。
       现在它放在**存进 bcReportText 的报告正文**里, 于是每次刷新都跟着回来。
    */
    text += QStringLiteral("本场汇总 (match-summary): samples=%1 updates=%2 targetMissed=%3"
                           " onlineSteps=%4 soft=%5\n")
                .arg(m_bcSamples).arg(m_bcUpdates).arg(m_bcMissed)
                .arg(std::max<long long>(0, m_trainSampleNo.load() - m_bcOnlineBase))
                .arg(m_bcSoftTarget.load() ? 1 : 0);
    /*
       [2026-12-25] **训练口径那一行** (用户口径: "行为克隆走 SFT，行为克隆关闭走 RL")。
       与上面那些读数同一个纪律: 界面上必须能一眼读出"现在训的是哪套目标" ——
       否则"跑的是 RL 还是 SFT"只能靠猜 (而两套的棋力含义完全不同)。
    */
    text += QStringLiteral("训练口径 (train-objective): %1\n").arg(ppoTrainingObjectiveLine());
    /*
       ---- [2026-10] 软目标那一行: 老师给的分布有多"软" ----
       只在真的攒到软样本时印。`targetH` 是**老师侧**的量 (平均目标熵 H(t)):
         * 软目标下 CE 的下界 = H(t) (CE = H(t) + KL(t‖π)) —— 于是
           "CE 2.41 (软) vs 2.58 (one-hot)" 这类对比只在同 H(t) 下可比, 必须一起看;
         * H(t) = 0 只可能来自 one-hot (深度只有一层, 票全压在一手上);
         * H(t) 越大 = 各深度越不一致 = 这个局面上"老师自己都不确定",
           此时 CE 高**不代表**学生差 (KL 才是"像不像老师"的那部分)。
    */
    if (m_bcSoftSamples > 0) {
        const double h = m_bcTargetEntropySum / (double)m_bcSoftSamples;
        text += QStringLiteral("软目标 (soft targets, 多深度一致): 软样本=%1/%2 targetH=%3\n")
                    .arg(m_bcSoftSamples).arg(m_bcSamples).arg(h, 0, 'f', 4);
        /*
           ⚠ **深度 1 时软目标退化成 one-hot** (`softTargetFromAB` 只有一层可投票 ⇒
           唯一候选 p=1 ⇒ H(t)=0)。这不是缺陷 (它正是"深度 1 与旧口径逐位一致"那条保证),
           但如果报告里只印一个 `targetH=0`, 用户看到的就是"勾了软目标、读数却是 0" ——
           分不清"没生效"和"退化了"。所以这里明说原因与下一步动作。
        */
        if (h <= 1e-9 && m_bcTeacherDepth.load() <= 1) {
            text += QStringLiteral("  ⚠ 深度=1 时**只有一票** ⇒ 目标退化成 one-hot (H(t)=0), "
                                   "软目标此时与默认口径**完全一致**; 想真的用软目标请把老师"
                                   "选成 L2 或更深\n");
        }
    }
    /*
       ---- [2026-10] 保真度一行 (与"行为克隆"那条曲线同一口径) ----
       口径说明写在 `bcCollectFromStudent` 的采样处; 这里只把最后那个窗口的读数写进报告。
       `fidelity` 这个词刻意保留英文 (机器要读): verify_bc_ui.ps1 断言这一行。
       ⚠ top-1 是 BC 的**训练目标本身**, 报告末尾那三条边界里写着"它不是棋力证据" ——
         这一行也不例外 (chinesechess/docs/training_optimization.md §7.10: 一致率涨 9 倍而胜率没动)。
    */
    if (m_bcLastTop1 >= 0.0) {
        text += QStringLiteral("保真度 (fidelity, 最近 %1 条样本): top-1=%2% P(teacher)=%3% CE=%4\n")
                    .arg(m_bcLastWindow)
                    .arg(m_bcLastTop1, 0, 'f', 2)
                    .arg(m_bcLastPTeacher * 100.0, 0, 'f', 2)
                    .arg(m_bcLastFidCe, 0, 'f', 4);
    }
    if (m_bcUpdates > 0) {
        const double drop = (m_bcFirstCe > 0.0 && m_bcLastCe > 0.0)
                                ? (m_bcFirstCe / m_bcLastCe) : 0.0;
        /*
           ⚠ 这里必须用 Qt 的 %1/%2,**不是** printf 的 %.4f —— 写错的表现是运行期刷
           "QString::arg: Argument missing" 并且文本里留下一串 "%.4f" (本轮踩过)。
           命令行那一侧之所以是 %.4f: 那边走 std::snprintf。
        */
        text += QStringLiteral("批平均 CE: 第一条 %1 -> 最后一条 %2")
                    .arg(m_bcFirstCe, 0, 'f', 4).arg(m_bcLastCe, 0, 'f', 4);
        /*
           ⚠ 措辞必须**跟着方向走**: 第一条样本时的批只有 1 条 (批 = 缓冲区里最多 32 条),
           它的 CE 可能恰好很低 —— 那么"最后一条更小"这件事就不成立, 而报告里却写着
           "(降 0.32x)" 的话, 读起来像"学坏了"。所以 <1 时明说方向未定。
        */
        if (drop >= 1.0) {
            text += QStringLiteral(" (降 %1x)").arg(drop, 0, 'f', 2);
        } else {
            text += QStringLiteral(" (最后一条更大: 前几条是 1 条样本的批, 噪声大 —— "
                                   "一局的样本太少, 方向看多场累计)");
        }
        text += QStringLiteral("\n");
    } else {
        text += QStringLiteral("**一次 actor 更新都没做** —— 检查: 老师下拉框是不是还停在\"关\" / "
                               "模式是不是被切成\"评估 / 只对弈\"了 (那两种模式下本功能不生效)\n");
    }
    if (m_bcSoftTarget.load()) {
        text += QStringLiteral("口径: 只更新**策略头** (PPO 的 BC 路径整段不含 critic; "
                               "SAC 独立口径下 q1/q2 逐字节不变), 损失 = 合法集上的掩码交叉熵; "
                               "目标是**软分布** (深度 1..D 各投一票) ⇒ 其下界是 H(t), "
                               "看 CE 时必须与上面那行的 targetH 一起看\n");
    } else {
        text += QStringLiteral("口径: 只更新**策略头** (PPO 的 BC 路径整段不含 critic; "
                               "SAC 独立口径下 q1/q2 逐字节不变), 损失 = 合法集上的掩码交叉熵 "
                               "(目标是 one-hot ⇒ H(t)=0, CE 就是 NLL)\n");
    }
    text += QStringLiteral("[注] 只改了**内存里的权重**: 与既有约定一致, 唯一的落盘点是"
                           "退出程序时 (或你自己按保存)。\n");
    return text;
}

/*
 * 一场结束时: 把报告正文落进 m_bcReport, 并在对局明细里留一行。
 *
 * 另外写明"只改了内存里的权重" —— 否则用户会去 weights/ 找一个不存在的文件。
 * (正文本身在 bcComposeReport 里; 这里只管"落盘时机"与那一行明细。)
 */
void ChessBoard::bcFinishMatchReport(MatchStats &st)
{
    const QString text = bcComposeReport();
    if (text.isEmpty()) {
        return;         /* 本场没开这个功能: 不动报告 (面板上保留上一次的读数) */
    }
    {
        std::lock_guard<std::mutex> lock(m_bcMutex);
        m_bcReport = text;
    }
    /* 对局明细里也留一行 (用户回看逐局列表时看得到), 同时让面板实时更新一次。
       刻意带 ASCII 记号 (match-summary / samples= / updates= / targetMissed=):
       verify_bc_ui.ps1 要用 UIA 断言这一行, 而那个脚本必须是 ASCII-only
       (无 BOM 的 .ps1 会被 Windows PowerShell 按 ANSI 解码) —— 与自检面板里的
       "MaxVio / Loss-Free" 是同一个做法: 机器要读的记号用 ASCII。 */
    const QString oneLine = QStringLiteral("[BC] 本场汇总 (match-summary): samples=%1"
                                           " updates=%2 targetMissed=%3")
                                .arg(m_bcSamples).arg(m_bcUpdates).arg(m_bcMissed);
    st.log += QStringLiteral("  ") + oneLine + QStringLiteral("\n");
    emit bcProgress(oneLine);
}

/* ============================================================================
 *  autoBcOnGameEnd - 连败 -> 自动行为克隆 (模仿 AB 深度 4)   [2026-10-16 用户口径]
 * ============================================================================
 * 用户口径: "在对弈训练中如果连续负5局就启用行为克隆模仿 ab agent-4 直到胜一局"。
 *
 * 每一条口径都写在这里, 因为每一条都**可以被读成另一件事**:
 *
 *  1. **谁在"负"**: A 方 = 学习者 (与 playMatchGame 的 A/B 约定同一份)。B 方的负
 *     不算 —— 否则"A 赢了对方"也会触发克隆 (把功能做反了, 而且读数看不出来)。
 *  2. **怎么数**: 负 +1、胜清零、**和棋也清零**(和棋不是负, 连败就此打断)。
 *     即触发条件 = "连续 N 局既没和也没胜"。
 *  3. **只在训练对局** (`MATCH_TRAIN`): 评估 / 只对弈的契约是"权重不变"(见每手
 *     `bcOn` 那一行 gate), 而 BC 是学习 ⇒ 那些模式下**连计数都不做**, 免得报告里
 *     留下一个"本可以触发"的状态 (读数必须自带前提)。
 *  4. **触发后**: 老师深度临时改成 `AB_DEPTH` (= 4, 界面上那一档 Alpha-Beta;
 *     与 mixed_opponents.hpp 的 `matchAbLevelOfDepth(4)` 是同一个映射 —— 当年正是
 *     这条映射写错, 让"AB-L4"落到 SAC+AZ-MoE 那一档上)。**学生不变**, 仍由
 *     `bcSupported` 按 A/B 实测类型决定。
 *  5. **撤销**: 胜一局 -> 还原用户下拉框的值并关掉; 整场结束 (含中止) 由 matchAgents
 *     里的 RAII 守卫还原。漏还原 = 那个 4 静默漏进人机对局 (另一个作用域)。
 *  6. **报告**: 触发那一刻重设本场汇总 (学生标签写"自动: …", 老师写 AB-4 的名字)。
 *     不重设的话报告会印出"学生=(未记录) 老师=(未记录)"而与 `teacher-depth=4` 自相矛盾
 *     (学生/老师是**开场**那一刻认出来的, 那会儿本场根本没在克隆)。
 *     代价: samples/updates 从**触发那一刻**重新计数 —— 所以报告里明写"自动启用后",
 *     否则"本场只更新了 40 次"会被读成"整场只更新了 40 次"。
 *  7. **线程**: 只在对局线程的局间调用 (不持棋盘锁 / agent 锁) —— 它内部会调
 *     bcResetMatchStats, 而那一位会碰 m_bcBuf, 只有局间安全。
 * ============================================================================ */
void ChessBoard::autoBcOnGameEnd(AgentType typeA, AgentType typeB, bool aWon, bool aDraw,
                                 MatchStats &st)
{
    /* 3) 模式闸门 */
    if (m_matchMode.load() != MATCH_TRAIN) {
        return;
    }

    const int threshold = (m_bcAutoThreshold.load() > 0) ? m_bcAutoThreshold.load() : 1;
    const bool hasStudent = bcSupported(typeA);

    /*
       判据在**纯函数**里 (`src/rl/bc_auto.hpp`) —— 那样 `test_bc_auto` 才能把
       "胜 / 负 / 和 × 阈值前后 × 有无学生"逐条钉住, 而不需要在这里跑一整场对局。
       本函数只做三件有副作用的事: 把状态落回成员、改老师深度、发信号/写报告。
    */
    RL::BcAuto::State in;
    in.streak = m_bcAutoStreak.load();
    in.active = m_bcAutoActive.load();
    const RL::BcAuto::Decision d =
        RL::BcAuto::advance(in, threshold, aWon, aDraw, hasStudent);

    m_bcAutoStreak.store(d.streak);
    if (d.active != in.active) {
        m_bcAutoActive.store(d.active);
    }

    switch (d.step) {
    case RL::BcAuto::Step::Disengage: {
        /* 5) 胜一局: 关掉自动克隆, 还原用户的选择 (判据已在 advance 里做了) */
        const int restore = m_bcAutoRestoreDepth.load();
        m_bcTeacherDepth.store(restore);
        const QString restored = (restore > 0) ? bcTeacherName(restore)
                                               : QStringLiteral("关");
        st.log += QStringLiteral("  [BC-AUTO] 连败后胜一局 -> 自动克隆结束, 老师还原为 %1\n")
                      .arg(restored);
        emit bcProgress(QStringLiteral(
            "[BC-AUTO] 胜一局 -> 自动克隆结束, 老师深度还原为 %1").arg(restored));
        return;
    }
    case RL::BcAuto::Step::Engage: {
        /* ---- 武装 ---- */
        /* 还原目标 = 触发这一刻的下拉框值 (对局中控件是禁用的, 所以它 == 开场那个值;
           但如果将来放开禁用, 这里记的是"用户现在要的", 比开场快照更对)。 */
        m_bcAutoRestoreDepth.store(m_bcTeacherDepth.load());
        m_bcTeacherDepth.store(AB_DEPTH);
        m_bcAutoEngagedCount.fetch_add(1);

        /* 6) 本场汇总重设: 标签从此不再"未记录" */
        const QString studentLabel =
            bcSupported(typeB)
                ? QStringLiteral("自动: %1 + %2 (连败触发, 两侧都在克隆)")
                      .arg(agentDisplayName(typeA), agentDisplayName(typeB))
                : QStringLiteral("自动: %1 (连败触发)").arg(agentDisplayName(typeA));
        bcResetMatchStats(studentLabel, bcTeacherName(AB_DEPTH));

        if (st.autoBcEngages == 0) {
            st.autoBcStreakAtEngage = d.streak;
        }
        st.autoBcEngages++;

        const QString note = QStringLiteral(
            "[BC-AUTO] A 方连败 %1 局 -> 自动启用行为克隆 (老师 = %2, 深度 %3), "
            "下一局起生效; 胜一局即结束")
            .arg(d.streak).arg(bcTeacherName(AB_DEPTH)).arg(AB_DEPTH);
        st.log += QStringLiteral("  ") + note + QStringLiteral("\n");
        emit bcProgress(note);
        /* 界面用这一条补建 BC 曲线 (线原本只在开场按下拉框武装, 场中才开老师会画不出点) */
        emit bcAutoEngaged(AB_DEPTH);
        return;
    }
    case RL::BcAuto::Step::CountLoss: {
        /*
           学生闸门: 没到 BC 路径的 agent (纯搜索 / 没有策略头) 点了也没用。
           "没用"必须说出来 —— 静默的判据就是下一次的误读。只在**刚好到阈值**那一次说。
        */
        if (!hasStudent && d.streak == threshold) {
            st.log += QStringLiteral("  [BC-AUTO] A 方已连败 %1 局, 但 %2 没有行为克隆路径 -> 未启用\n")
                          .arg(d.streak).arg(agentDisplayName(typeA));
            emit bcProgress(QStringLiteral(
                "[BC-AUTO] A 方已连败 %1 局, 但 %2 没有行为克隆路径 -> 未启用自动克隆")
                .arg(d.streak).arg(agentDisplayName(typeA)));
        }
        return;
    }
    case RL::BcAuto::Step::None:
    default:
        return;
    }
}
