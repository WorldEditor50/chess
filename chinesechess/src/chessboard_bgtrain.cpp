/*
 * chessboard_bgtrain.cpp —— **后台训练** (2026-11 结构优化 · 阶段 1 / P3)
 *
 * 从 `chessboard.cpp` 搬出来的整条后台训练线:
 *   · 控制面: start / stop / pause / resume / setMixedOpponentConfig / setBackgroundTrainRound
 *     与停摆判据 isBackgroundTrainingPaused;
 *   · 一轮到底怎么训: `BgRoundCtx` + 21 个 `bgTrainRound_*` + 分发器;
 *   · 准入与接线: `kBgTrainableAgents` / `bgAgentTrainable` / 编译期哨兵 static_assert;
 *   · 主循环: `backgroundTrainLoop` 与它的四段 (闸门 / 建主 agent / 种子 / 写回同步)。
 *
 * 这一块**自带一套并发约定** (看 chessboard.h 的成员注释): m_bgPauseMutex 与
 * m_agentMutex 的获取顺序、条件变量不许在持锁时 wait、以及"每轮四态读数"
 * (started / seedOK / seedFail / applied) 的自洽性。搬文件**不改**这些约定 ——
 * 它们全部靠成员与注释表达, 没有一条依赖"在同一文件里"。
 *
 * 本 TU **不**负责: 对打 (chessboard_match.cpp 调 bgMatchGameSeries 之外的部分) /
 *                  决策 (chessboard_think.cpp) / BC (chessboard_bc.cpp) /
 *                  建实例与权重存取 (P4 待搬; 现在走 chessboard_internal.hpp 的声明)。
 * 依赖:        chessboard.h + chessboard_internal.hpp + 各 agent 完整类型 + rl/weightio.hpp
 */

#include "chessboard.h"
#include "chessboard_internal.hpp"

#include "rl/weightio.hpp"          /* 改道: 临时权重的读写可能在内存里 */
#include "rl/mixed_opponents.hpp"   /* 混合对手池 (训练侧的陪练采样) */
#include "rl/sparse_moe.hpp"
#include "sacazlegacyagent.h"
#include "sacazmoetbagent.h"
#include "sacazmoemlpagent.h"
#include "ppomctsconvagent.h"

#include <QDebug>
#include <QDir>
#include <QString>

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>


void ChessBoard::startBackgroundTraining()
{
    if (m_bgTraining) return;
    m_bgTraining = true;
    m_bgTrainThread = std::thread(&ChessBoard::backgroundTrainLoop, this);
}

void ChessBoard::stopBackgroundTraining()
{
    m_bgTraining = false;
    if (m_bgTrainThread.joinable()) {
        /*
           注意: 训练线程只在**每轮**开始时检查 m_bgTraining, 而一轮是"克隆权重 ->
           训练 BG_TRAIN_EPISODES 局", 所以关窗的等待时间由单轮时长决定。
           轮次规模就是按这个约束选的 (见 BG_TRAIN_* 常量), 不要随手调大。
           想亲自量这个等待时间, 用 setBackgroundTrainRound() 把一轮缩小即可。
        */
        m_bgTrainThread.join();
    }
}

void ChessBoard::setMixedOpponentConfig(float mctsShare, int mctsSims, int abMaxDepth)
{
    /*
       参数越界时**纠正到合法区间** —— 与 PPOMCTSAgent::enableMixedOpponentTraining 同一条
       口径 (两处都做, 因为"界面上填错了"与"库里被直接调用"是两条入口)。
    */
    if (mctsShare < 0.0f) { mctsShare = 0.0f; }
    if (mctsShare > 1.0f) { mctsShare = 1.0f; }
    if (abMaxDepth < 0) { abMaxDepth = 0; }
    m_mixedMctsShare.store(mctsShare);
    m_mixedMctsSims.store((mctsSims > 0) ? mctsSims : 800);
    m_mixedAbDepth.store(abMaxDepth);
}

void ChessBoard::setBackgroundTrainRound(int episodes, int maxMoves, int sims)
{
    m_bgTrainEpisodes = (episodes > 0) ? episodes : 1;
    m_bgTrainMaxMoves = (maxMoves > 0) ? maxMoves : 1;
    /* sims <= 0 ⇒ 保持原口径 (BG_TRAIN_SIMS); 见头文件那段"为什么需要这个旋钮" */
    m_bgTrainSims = (sims > 0) ? sims : -1;
}

/*
 * pauseBackgroundTraining - 让后台训练**停止改动主 agent 的权重** (P0-b)
 *
 * 为什么是"停止改动权重"而不是"停掉线程": 后台训练的一轮是
 *     克隆权重 -> 独立棋盘上自对弈 -> 训好写回临时文件 -> **同步回主 agent**
 * 而"同步回主 agent"那一步才是会污染评估的那件事。线程本身停不停无所谓。
 *
 * 做法: 置 m_bgPaused, 然后**等训练线程确认它不再持有主 agent 的锁**。
 * 等锁这一下是必要的: 否则"对局开始"与"某一轮的收尾同步"可以交错 —— 那一轮在
 * 暂停之前就已经在飞, 它会在对局中途把权重换掉 (这正是要拦的东西)。
 *
 * 死锁分析 (为什么从对弈线程调它是安全的):
 *   * 对弈线程不持有 m_agentMutex 时调它 (调用点在 matchAgents 开场, 见那里的注释);
 *   * 训练线程要么还没拿到锁 (立刻放行), 要么正持有锁做一次 loadModel —— 它会很快放锁,
 *     然后看到 m_bgPaused 并去 wait (不再开始新一轮)。
 *   * 训练线程**不会**在持有 m_agentMutex 的时候等条件变量 (见 backgroundTrainLoop
 *     里 pause 检查的位置), 所以不存在"我等你放锁、你等我 resume"的环。
 */
void ChessBoard::pauseBackgroundTraining()
{
    m_bgPaused = true;
    {
        /* 拿一次锁就够了: 能拿到 = 当前没有人在写主 agent 的权重 */
        std::unique_lock<std::mutex> lock(m_agentMutex);
    }
    /* 通知训练线程醒来去 wait (它可能正等在 wait_for 的超时上) */
    m_bgPauseCv.notify_all();
}

void ChessBoard::resumeBackgroundTraining()
{
    {
        std::lock_guard<std::mutex> lock(m_bgPauseMutex);
        m_bgPaused = false;
    }
    m_bgPauseCv.notify_all();
}

/*
 * isBackgroundTrainingPaused - "后台训练此刻不许改主 agent 的权重吗" (P0-b 收尾)
 *
 * 两个来源, 取或:
 *   * m_bgPaused     : 显式 pause (matchAgents 用 RAII 包住整场, 见那里的注释);
 *   * 对弈模式 ≠ 训练: 评估/只对弈模式声称"冻结", 而冻结必须包含**权重不变**。
 *
 * 为什么模式这一条要做成**整体停摆**而不是"对局期间暂停一下": 见头文件里那段说明
 * (人机那条路不在 matchAgents 里; 局与局之间也在同步权重)。
 */
bool ChessBoard::isBackgroundTrainingPaused() const
{
    return m_bgPaused.load() || m_matchMode.load() != MATCH_TRAIN;
}

namespace {
/*
 * ============================================================================
 *  [2026-11 结构优化 · 阶段 0.4] 后台训练的 **每支 agent 一轮**
 *  从 1216 行的 backgroundTrainLoop 里逐字抽出: 21 支各一个函数 + 一个分发器。
 * ============================================================================
 *  为什么能抽: 那段 switch 的每个 case 只用到 9 个局部量 + 1 个成员 (m_dynamicReward)
 *  + 5 个 public 成员调用, 所以能整体搬到文件级, **不需要动 chessboard.h**。
 *  抽出之后: "加一支可训练 agent" = spec 表 1 行 + 这里 1 个函数 + 分发器 1 行
 *  (改造前要改 5 处 switch, 约 738 行)。
 *
 *  ⚠ 每个函数体都是**逐字拷贝**, 允许的文本变换只有三种, 抽取脚本逐一复核过:
 *    ① case 里的 break; -> return;  (这一段没有任何循环, 53 个 break 全是 case 出口)
 *    ② 前导空白 12 格 (纯对齐)
 *    ③ 5 个 public 成员调用加 self. 前缀 (只在代码区替换, 注释里一字未动)
 *  ⚠ 别名块是为了让函数体**零重命名**: 别名与原先的局部变量同名, 于是
 *    "只搬家、不改语义" 可以用 diff 自证 (见 chinesechess/docs/code_structure_optimization_plan_2026_11.md §7)。
 * ============================================================================
 */
struct BgRoundCtx
{
    ChessBoard &self;             /* 主对象: 少数几处要读它的开关 (混合对手池 / 思维链预算) */
    ChessBoard::AgentType type;   /* 本轮训练的 agent 类型 (= m_agentType 的快照) */
    Chess &trainChess;      /* 独立训练棋盘 (从初始局面开始) */
    const char *tmpWeights; /* 临时权重路径 (= tmpWeightsOf(type)) */
    int episodes;           /* 本轮局数 */
    int maxMoves;           /* 每局手数上限 */
    int sims;               /* 每手模拟次数 */
    bool dynamicReward;     /* 主 agent 的"动态奖励"开关 (只有 DQN+AB 那一支读它) */
    float &roundLoss;       /* 出参: 本轮损失 (NaN = 这一支不上报损失) */
    bool &roundApplied;     /* 出参: 载入+训练+写回是否都成功 */
};

/* AGENT_PG — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PG(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    PGEagent clone(trainChess, 64, 0.9f, 0.01f, 1.0f);
    /* [2026-11] **这一支才是真正在训练的那一支** —— 漏了它, 主 agent 上
       打开了截断奖励也不会影响后台训练 (两者是不同的对象)。 */
    applyPgTruncationReward(clone);
    if (!clone.loadPolicy(tmpWeights)) {
        qWarning() << "[train] PG clone 载入种子权重失败, 本轮丢弃";
        return;
    }
    clone.train(roundEpisodes, roundMaxMoves, true, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.savePolicy(tmpWeights)) {
        qWarning() << "[train] PG 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_DQN — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_DQN(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    DQNAgent clone(trainChess, 64, 0.99f, 0.001f, 1.0f);
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] DQN clone 载入种子权重失败, 本轮丢弃";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] DQN 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* ============================================================
 *  [2026-11 D1] 跨轮回放池的交接守卫
 * ============================================================
 *  构造: 把 ChessBoard 持有的池**交给**本轮的 clone (swap, O(1));
 *  析构: **无条件收回来** —— 于是"载入失败 / 训练中途 return / 抛异常不让抛"这些
 *        早退路径都不会把一轮的样本弄丢。手写"每个 return 前收一次"是本工程
 *        反复栽的形态 (某条分支漏一处, 静默丢数据)。
 *  `enabled == false` 时两处都是空操作 ⇒ 与改动前逐位相同。
 */
namespace {
class BgPoolGuard
{
public:
    BgPoolGuard(std::deque<RL::PPO::ReplaySample> &pool, RL::PPO &ppo, bool enabled,
                const char *tag)
        : m_pool(pool), m_ppo(ppo), m_enabled(enabled), m_tag(tag)
    {
        if (!m_enabled) { return; }
        m_adopted = (long long)m_pool.size();
        m_ppo.adoptReplay(m_pool);
        qInfo().noquote() << QStringLiteral("[train] D1 跨轮池(%1): 接管 %2 条")
                                 .arg(QString::fromUtf8(m_tag)).arg(m_adopted);
    }
    ~BgPoolGuard()
    {
        if (!m_enabled) { return; }
        const long long kept = (long long)m_ppo.replaySize();
        m_pool = m_ppo.takeReplay();
        /*
           读数放在析构里而不是各分支的 return 之前: 收回必须发生在**所有**退出路径上,
           而打印只是它的副产品。把两件事写在一处, 就不可能出现"收了但没印/印了但没收"。
        */
        qInfo().noquote() << QStringLiteral("[train] D1 跨轮池(%1): 本轮结束 %2 条 (接管 %3)")
                                 .arg(QString::fromUtf8(m_tag)).arg(kept).arg(m_adopted);
    }
    BgPoolGuard(const BgPoolGuard &) = delete;
    BgPoolGuard &operator=(const BgPoolGuard &) = delete;
private:
    std::deque<RL::PPO::ReplaySample> &m_pool;
    RL::PPO &m_ppo;
    bool m_enabled;
    const char *m_tag;
    long long m_adopted = 0;
};
} // namespace

/* AGENT_PPOMCTS — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /* 骨干必须显式传 PPOMCTS_BACKBONE: 类默认是 TB, 传漏了 clone 的结构就与
       主 agent 不一致 (loadModel 会因结构指纹不匹配而每一轮都失败)。
       位置编码同理, 而且它必须在 `loadModel` **之前**设好 —— 模式是权重文件
       自描述的一部分 (2d 多一行 POS2D 标记, 参数量也不同)。 */
    PPOMCTSAgent clone(trainChess, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                       true, PPOMCTS_BACKBONE);
    applyPpomctsPosMode(clone);
    /*
       训练 clone 必须与主 agent 用**同一套** MoE 均衡/门控接线 —— 否则
       "训练用的那一支"与"决策用的那一支"不是同一个东西, 而且这件事情
       在权重往返上**看不出来** (偏置是非参数缓冲, 不进权重文件)。
    */
    applyPpoBalance(clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(clone, /*verbose=*/false);
    clone.applyTrainingObjectiveFromHint();
    /*
       [2026-10 第四轮] **混合对手池** (用户口径): 这一轮训练里每局按均匀分布
       抽一个对手 —— MCTS 50%, AB-L1..L4 各 12.5%。对手的手只推进局面, **不进
       学习方的样本** (见 ppomcts_agent.h 的"训练对手池"一节)。
       池子是运行期对象、不进权重文件, 所以放在 loadModel 前/后都等价; 关键是
       必须在 `trainSelfPlay` 之前。
    */
    if (self.isMixedOpponentTrainingEnabled()) {
        clone.enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                          self.getMixedOpponentMctsSims(),
                                          self.getMixedOpponentAbDepth());
    }
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    /*
       [2026-11 D1] 跨轮回放池: **载入成功之后**才接管 —— 载入失败时池还在 ChessBoard 里,
       这一轮什么都没发生, 不该把它挪来挪去。守卫的析构负责收回 (含早退路径)。
       读数: 交接前后各印一次条数, 这是"池到底有没有活过一轮"的唯一证据。
    */
    /* [2026-11 D1] 跨轮回放池: 守卫在构造时接管、析构时收回 (含早退路径), 读数也在里面印。 */
    BgPoolGuard poolGuard(self.bgTrainPool(), clone.ppo, self.bgTrainCarryPool(), "ppomcts");
    /*
       [2026-10 第二轮] 后台训练**刻意不用** PPO_SIMS(1600), 仍走
       BG_TRAIN_SIMS(400): 决策预算是"一步等多久", 训练预算是"一轮多久"。
       实测 seq 骨干 3.71 ms/模拟 ⇒ 60 手一轮在 400 次下约 **89 s**、
       在 1600 次下约 **357 s** —— 后者会把后台训练循环变成"一轮 6 分钟",
       而 400 已经远大于分支数 (~39, π 目标有信息量的分水岭, 见
       BG_TRAIN_SIMS 的长注释)。MLP 那一支用 PPO_MLP_SIMS 是因为它便宜
       (0.35 s/手 ⇒ 一轮 21 s), 不是因为它该有更大预算。
    */
    /* [2026-10 第四轮] 本轮抽到了哪些对手 (界面路径上唯一能看见采样的地方) */
    {
        const QString line = mixedOpponentRoundLine(clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone.trainSelfPlay(roundEpisodes, roundSims,
                        roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_MLP — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_MLP(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       MLP 专家骨干的同一套往返。模拟次数用 PPO_MLP_SIMS (与界面同一预算):
       一轮 60 手在 MLP 专家上约 21 s (0.35 s/手, 一次模拟便宜 ~17x),
       而 seq 那一支同规模要分钟级 —— 这正是这条支路值得接的原因。
       骨干必须显式传: 默认是 TB, 传漏了 clone 的结构就与主 agent 不一致,
       loadModel 会因结构指纹不匹配而每一轮都失败。
    */
    PPOMCTSAgent clone(trainChess, 64, 0.99f, 0.001f, 1.414f, 64, 0.1f,
                       true, RL::PPO::Backbone::MlpExperts);
    /* 与 AGENT_PPOMCTS 那一支同一条纪律: 均衡/门控接线必须与主 agent 一致
       (`enableMlpGate` 还必须在 loadModel **之前** —— 门控形状不同的话
       权重文件读侧会明确拒绝, 而不是静默错位)。 */
    applyPpoBalance(clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(clone, /*verbose=*/false);
    clone.applyTrainingObjectiveFromHint();
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone.ppo, c.self.bgTrainCarryPool(), "mlp");
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS-MLP clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, PPO_MLP_SIMS,
                        roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS-MLP 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_MLP_COT — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_MLP_COT(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-11] MLP 专家 + 思维链的同一套往返 (与上面 mlp 那一支逐段对称)。
       clone 必须走 **makePpomctsMlpCotAgent**: 这一支与 mlp 是同一个类/同一个
       骨干, 差别只有默认开着第一档思维链档位 —— 手抄参数 (或直接退回上面那支
       的手写 new) 得到的是"结构一样、档位没开"的 clone, 而档位不进权重文件,
       load/save 都不会报错: 训练侧缺档位, 权重往返**看不出来**。
       模拟次数用 `cotMainSims()`: 与 mlp 那一支拿 PPO_MLP_SIMS 的规矩一致 ——
       训练 clone 与决策实例同一预算 (而且同一档位), 两支的读数才可比。
       `unique_ptr` 保证每条 break 都释放那一份网络 (它带着搜索/前向缓存)。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsMlpCotAgent(trainChess));
    /* 与上面两支同一条纪律: 均衡/门控接线必须与主 agent 一致, 且在 loadModel
       之前 (偏置是非参数缓冲, 不进权重文件 —— 漏掉在读数上看不出来) */
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "mlp-cot");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MLP专家+思维链) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone->trainSelfPlay(roundEpisodes, self.cotMainSims(),
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MLP专家+思维链) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_TOKMOE_KILL — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_TOKMOE_KILL(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-11] token-MoE + 贪婪杀敌的同一套往返 (与 mlp-kill 那一支逐段对称)。
       clone 必须走 **makePpomctsTokMoeKillAgent**: 手抄参数 (或直接退回基座那支)
       得到的是"结构一样、口径没换"的 clone, 而奖励不进权重文件 ⇒ 训练侧在
       老口径下学, 权重往返**看不出来**。
       模拟次数用 `PPO_TOKMOE_KILL_SIMS` (= PPO_TOKMOE_SIMS), 与基座同档。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsTokMoeKillAgent(trainChess));
    /* 与上面几支同一条纪律: 均衡/门控接线必须与主 agent 一致, 且在 loadModel 之前 */
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "tokmoe-kill");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (token级MoE+贪婪杀敌) clone 载入种子权重失败,"
                   << "本轮丢弃 (临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone->trainSelfPlay(roundEpisodes, PPO_TOKMOE_KILL_SIMS,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (token级MoE+贪婪杀敌) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_MLP_KILL — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_MLP_KILL(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-11] MLP 专家 + 贪婪杀敌的同一套往返 (与上面两支 mlp 逐段对称)。
       clone 必须走 **makePpomctsMlpKillAgent**: 这一支与 mlp 是同一个类/同一个
       骨干, 差别只有奖励口径 —— 手抄参数 (或直接退回上面那支的手写 new) 得到的是
       "结构一样、奖励没换"的 clone, 而奖励不进权重文件, load/save 都不会报错:
       训练侧在老奖励下学, 权重往返**看不出来**, 只有棋风会不对。
       模拟次数用 `PPO_MLP_KILL_SIMS` (= PPO_MLP_SIMS): 与 mlp 那一支同一预算 ——
       训练 clone 与决策实例同预算同奖励, 两支的读数才可比。
       `unique_ptr` 保证每条 break 都释放那一份网络 (它带着搜索/前向缓存)。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsMlpKillAgent(trainChess));
    /* 与上面几支同一条纪律: 均衡/门控接线必须与主 agent 一致, 且在 loadModel
       之前 (偏置是非参数缓冲, 不进权重文件 —— 漏掉在读数上看不出来) */
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "mlp-kill");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MLP专家+贪婪杀敌) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone->trainSelfPlay(roundEpisodes, PPO_MLP_KILL_SIMS,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MLP专家+贪婪杀敌) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_CONV — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_CONV(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-10 第三轮] conv 骨干那一支的同一套往返。
       clone 走**堆对象 + makePpomctsConvAgent**: 构造参数 (含通道数) 只有那
       一处 —— 手抄一遍参数就是"clone 与主 agent 结构不一致"的老路 (结构指纹
       会让每一轮 load 都失败, 不静默但白跑)。`unique_ptr` 保证每条 break 都
       释放那一份网络 (它带着 4 个专家的前向/反向缓存)。
       模拟预算 = BG_TRAIN_SIMS: 训练预算是"一轮多久", 不是"一步等多久",
       与 seq 那一支同档 (决策路径才用 PPO_SIMS)。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsConvAgent(trainChess));
    /* 与另外两支同一条纪律: 均衡/门控接线必须与主 agent 一致, 且在 loadModel
       之前 (偏置是非参数缓冲, 不进权重文件 —— 漏掉在读数上看不出来) */
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    /* [2026-10 第四轮] 混合对手池 (与 seq 那一支同一条口径, 见那里的注释) */
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "conv");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (深卷积残差,无MoE) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (深卷积残差,无MoE) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_SEQMLP — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_SEQMLP(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-10 第五轮] 新骨干的同一套往返。
       clone 走 makePpomctsSeqMlpAgent (含 2d 位置编码) —— 构造参数只有那一处;
       手抄参数就是"clone 与主 agent 结构不一致"的老路 (结构指纹会让每一轮
       load 都失败, 不静默但白跑)。`unique_ptr` 保证每条 break 都释放那份
       网络 (它带着 seq trunk 的缓存)。
       模拟预算 = BG_TRAIN_SIMS: 训练预算看"一轮多久", 与 seq/conv 同档。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsSeqMlpAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "seqmlp");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq提特征+摘要适配+MLP专家) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq提特征+摘要适配+MLP专家) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_TOKMOE — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_TOKMOE(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-10 第五轮] token 级 MoE 的同一套往返。
       clone 走 makePpomctsTokMoeAgent (含 E/K + 2d 位置编码) —— 构造参数只有
       那一处; 手抄参数就是"clone 与主 agent 结构不一致"的老路 (路由开关或 E/K
       一旦不同, 权重里的 `#TOKMOE` 标记会让每一轮 load 都失败)。
       模拟预算 = BG_TRAIN_SIMS: 与 seq/seqmlp/conv 同档。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsTokMoeAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "tokmoe");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq+token级MoE) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq+token级MoE) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_TOKMOE_SHARED — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_TOKMOE_SHARED(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-11 O17] 共享 trunk 的同一套往返。
       clone 走 makePpomctsTokMoeSharedAgent (含 E/K + 2d 编码 + 档位 + 融合开关)
       —— 构造参数只有那一处; 手抄参数就是"clone 与主 agent 结构不一致"的老路
       (而这一支的权重布局与 tok-moe **不同**: `_critic` 里只有价值头,
        抄错一次就是每轮 load 都失败)。
       模拟预算 = BG_TRAIN_SIMS: 与 seq/seqmlp/conv/tok-moe 同档 ——
       刻意**不用界面那一档** (2000): 后台训练要的是"同协议可比", 不是"同墙钟"。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsTokMoeSharedAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "tokmoe-shared");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (token级MoE/共享trunk) clone 载入种子权重失败,"
                   << "本轮丢弃 (临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (token级MoE/共享trunk) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* [2026-12] 循环深度 (seq-loop, A2 臂) 的训练轮: 与 seqplain 同一套往返, 只有 clone
   的工厂不同 (makePpomctsSeqLoopAgent 给全 loopK=2 + 2d 编码; 手抄参数会让权重里的
   `#LOOP:2` 标记 / 参数量与 clone 对不上)。模拟预算 = BG_TRAIN_SIMS (与 seq 同档)。 */
static void bgTrainRound_PPOMCTS_CONV_MOE_COT(BgRoundCtx &c)
{
    /*
       [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 的训练轮: 与 conv/seq 同一套往返,
       只有 clone 的工厂不同 (`makePpomctsConvMoeCotAgent` 给全 ConvExperts + 实测档
       思维链)。模拟预算 = BG_TRAIN_SIMS (每模拟代价与 conv 同档)。
    */
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsConvMoeCotAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(),
                          "conv-moe-cot");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MoE卷积残差+思维链) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (MoE卷积残差+思维链) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

static void bgTrainRound_PPOMCTS_SEQLOOP(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsSeqLoopAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "seqloop");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq主干/循环深度) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq主干/循环深度) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_PPOMCTS_SEQPLAIN — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_PPOMCTS_SEQPLAIN(BgRoundCtx &c)
{
    ChessBoard &self = c.self;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-10 第五轮 · 下一步实验] 无路由对照臂的同一套往返。
       clone 走 makePpomctsSeqPlainAgent (含 2d 位置编码) —— 构造参数只有那一处;
       手抄参数就是"clone 与主 agent 结构不一致"的老路。
       模拟预算 = BG_TRAIN_SIMS: 与 seq/seqmlp/tok-moe 同档。
    */
    std::unique_ptr<PPOMCTSAgent> clone(makePpomctsSeqPlainAgent(trainChess));
    applyPpoBalance(*clone);
    /*
       [2026-12-25] **训练 clone 也必须用与决策实例同一套叶子/探索口径**
       (b=1.0 / K=2.0 / c_puct=0.7 / evaluatePositional): 它原来停在类默认
       (b=0 critic 叶子 + c_puct=1.414) ⇒ 自对弈的**标签**来自旧口径的搜索。
       `train_ppo --leaf-protocol=prod` 修的就是这条 (5 臂并账 +8.7pp / t=4.72)。
       另外按界面当前的行为克隆开关套策略目标 (BC 开 ⇒ SFT; 关 ⇒ RL; 未设置 ⇒ 不动)。
    */
    applyPpoLeafProtocol(*clone, /*verbose=*/false);
    clone->applyTrainingObjectiveFromHint();
    if (self.isMixedOpponentTrainingEnabled()) {
        clone->enableMixedOpponentTraining(self.getMixedOpponentMctsShare(),
                                           self.getMixedOpponentMctsSims(),
                                           self.getMixedOpponentAbDepth());
    }
    BgPoolGuard poolGuard(c.self.bgTrainPool(), clone->ppo, c.self.bgTrainCarryPool(), "seqplain");
    if (!clone->loadModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq主干/无路由) clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络架构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    {
        const QString line = mixedOpponentRoundLine(*clone);
        if (!line.isEmpty()) { qInfo().noquote() << line; }
    }
    clone->trainSelfPlay(roundEpisodes, roundSims,
                         roundMaxMoves, false);
    roundLoss = clone->getLastTrainLoss();
    if (!clone->saveModel(tmpWeights)) {
        qWarning() << "[train] PPO+MCTS (seq主干/无路由) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_DQNMCTS — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_DQNMCTS(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    const int roundSims = c.sims;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    DQNMCTSAgent clone(trainChess, 128, 0.99f, 0.001f, 1.0f, 1.414f);
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] DQN+MCTS clone 载入种子权重失败, 本轮丢弃";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, roundSims,
                        roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] DQN+MCTS 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_EVAB — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_EVAB(BgRoundCtx &c)
{
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       EVAB 的"训练"是 TD-leaf 自对弈蒸馏 (见 evagent.h):
         trainSelfPlay(games, playDepth, labelDepth, maxMoves, verbose, batch)
       选步用 playDepth (便宜), 标签用 labelDepth 的根评分 (更准) ——
       参数取值见 BG_TRAIN_EVAB_* 的注释。
    */
    EVABAgent clone(trainChess, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] EVAB clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络结构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, BG_TRAIN_EVAB_PLAY_DEPTH,
                        BG_TRAIN_EVAB_LABEL_DEPTH, roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] EVAB 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/*
 * trainSACRound —— SAC 三支共享的"一轮训练"往返
 *   clone 载入种子权重 -> 自对弈 -> 写回临时文件
 *
 * 三支的这份往返**逐字相同** (只有模拟次数不同), 所以写成一处; 返回 false = 本轮不能
 * 同步回主 agent (载入或写回失败)。诊断里带上 agent 名字: 三支共用前缀会让日志里的
 * "SAC 载入失败"分不清是哪一支。
 *
 * [2026-09] 这里是个**模板**, 不是 `SACAZAgent &`: AGENT_SACAZ / AGENT_SACAZ_MOE 的
 * clone 是 SACAZAgent, 而 AGENT_SACAZ_OLD 的是 SACAZLegacyAgent —— 两个**没有继承
 * 关系**的类 (见 createSACAZAgent 的注释)。参数只要满足"有 loadModel / trainSelfPlay /
 * getLastTrainLoss / saveModel"就能用, 这比给两个类各写一遍往返、或硬塞一个公共基类都小,
 * 也不会让两支的口径有机会混起来。
 */
template <class AgentT>
inline bool trainSACRound(AgentT &clone,
                          const char *tmpWeights,
                          const QString &label,
                          int episodes,
                          int sims,
                          int maxMoves,
                          float &lossOut)
{
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train]" << label << "clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络口径不匹配? 路径" << tmpWeights << ")";
        return false;
    }
    clone.trainSelfPlay(episodes, sims, maxMoves, false);
    lossOut = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train]" << label << "训练权重写回失败, 本轮丢弃";
        return false;
    }
    return true;
}

/* AGENT_SACAZ — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_SACAZ(BgRoundCtx &c)
{
    /*
       ---- SAC+AZ / SAC+AZ-MoE / SAC+AZ-59e5233 (2026-09 补齐) ----
       与 SAC+AZ 的其它入口同一条往返: clone 用**独立棋盘** trainChess 自对弈
       (trainSelfPlay 内部自己 reset 棋盘), 模拟次数按骨干分开给 (见
       BG_TRAIN_SACAZ_SIMS / BG_TRAIN_SACAZ_MOE_SIMS 的注释)。
       损失是 critic 的 MSE (getLastTrainLoss), 上界面那条"训练损失曲线"。
       **clone 必须与主 agent 同一支**: 三支的参数结构完全相同 (都是 iFcLayer
       的 w/b), 所以建成另一支不会让 loadModel 失败 —— 它只会静默地按另一套口径
       训练 (目标熵/alpha 学习率/critic 目标/叶子估值口径不同)。AGENT_SACAZ_OLD
       因此在这里构造**独立类** SACAZLegacyAgent; 共享的往返写成 trainSACRound()
       (模板: 两个类没有继承关系, 参数化比共用基类小, 也不会让口径混起来)。
    */
    ChessBoard::AgentType type = c.type;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    const bool m_dynamicReward = c.dynamicReward;  /* 同名别名, 体逐字不变 */
    SACAZAgent clone(trainChess, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
    /* [2026-09 奖励方法开关] 克隆体与主 agent 必须同一套奖励, 否则训出来的
       权重与"面板上那一支"不是同一个东西 */
    applyRewardMethod(clone, m_dynamicReward);
    roundApplied = trainSACRound(clone, tmpWeights, agentDisplayName(type),
                                 roundEpisodes, sacazTrainSims(type),
                                 roundMaxMoves, roundLoss);
    return;
}

/* AGENT_SACAZ_MOE — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_SACAZ_MOE(BgRoundCtx &c)
{
    ChessBoard::AgentType type = c.type;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    /*
       [2026-09 独立类] 克隆体也是**独立类** `SACAZMoETbAgent` ——
       与 AGENT_SACAZ_MOE 的构造点同一套形状参数 (Separate 口径),
       否则"训练用的克隆"与"决策用的实例"就是两支不同的网。
    */
    SACAZMoETbAgent clone(trainChess, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f,
                          64, SACAZ_MOE_AUX);
    /* [2026-10 门控实验] clone 必须与主 agent 同一套路由口径,
       否则"训练用的克隆"与"决策用的实例"不是同一个东西 */
    applyLossFreeBias(clone);
    applyMlpGate(clone);
    roundApplied = trainSACRound(clone, tmpWeights, agentDisplayName(type),
                                 roundEpisodes, sacazTrainSims(type),
                                 roundMaxMoves, roundLoss);
    return;
}

/* AGENT_SACAZ_MOE_MLP — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_SACAZ_MOE_MLP(BgRoundCtx &c)
{
    /*
       [2026-09 独立类] MoE+MLP 那一支的克隆体: 同样是**独立类**、
       同一套形状参数 (Separate 口径 + expertHidden 64 + aux SACAZ_MOE_AUX)。
       形状参数必须与 createSACAZMoEMlpAgent(env, false, m_dynamicReward) 逐字一致, 否则
       "训练用的克隆"与"回主 agent 的权重"两边结构对不上 (loadModel 当场失败 = 每轮白跑)。
    */
    ChessBoard::AgentType type = c.type;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    SACAZMoEMlpAgent clone(trainChess, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f,
                           64, SACAZ_MOE_AUX,
                           SACAZMoEMlpAgent::TrunkMode::Separate);
    /* [2026-10 门控实验] clone 必须与主 agent 同一套路由口径 */
    applyLossFreeBias(clone);
    applyMlpGate(clone);
    roundApplied = trainSACRound(clone, tmpWeights, agentDisplayName(type),
                                 roundEpisodes, sacazTrainSims(type),
                                 roundMaxMoves, roundLoss);
    return;
}

/* AGENT_SACAZ_OLD — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_SACAZ_OLD(BgRoundCtx &c)
{
    ChessBoard::AgentType type = c.type;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    SACAZLegacyAgent clone(trainChess, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
    roundApplied = trainSACRound(clone, tmpWeights, agentDisplayName(type),
                                 roundEpisodes, sacazTrainSims(type),
                                 roundMaxMoves, roundLoss);
    return;
}

/* AGENT_SACAZ_OLD_MOE — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_SACAZ_OLD_MOE(BgRoundCtx &c)
{
    /*
       还原版 + TB 专家骨干: clone 的骨干必须与主 agent **同一支**
       (SparseMoeTb + 同样的专家宽度/辅助系数), 否则结构指纹会让 loadModel
       当场失败 —— 那种失败是"每轮都丢弃", 不是静默错误, 但白跑。
    */
    ChessBoard::AgentType type = c.type;
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    SACAZLegacyAgent clone(trainChess, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f,
                           SACAZLegacyAgent::Backbone::SparseMoeTb,
                           64, SACAZ_MOE_AUX);
    roundApplied = trainSACRound(clone, tmpWeights, agentDisplayName(type),
                                 roundEpisodes, sacazTrainSims(type),
                                 roundMaxMoves, roundLoss);
    return;
}

/* AGENT_DQNAB — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_DQNAB(BgRoundCtx &c)
{
    /*
       ---- DQN+AB (2026-09 补齐) ----
       trainSelfPlay(episodes, maxMoves, verbose, tempRoot, tempFinal) 内部按
       nodeBudget 搜 (与界面同一预算 DQNAB_NODES), 标签来自 Planned 目标。
       注意它的主干是 37.5 M 参数的稀疏 MoE: 一次临时文件的往返是 ~276 MB 写 +
       两次读 (实测启动读一次 3.8 s, 见 [weights] DQN+AB 那两行), 所以这一支的
       一轮明显比 PG/DQN 贵 —— 仍然远小于它自己那 60 手的搜索开销。
    */
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    DQNABAgent clone(trainChess, DQNAB_HIDDEN, 0.99f, 0.001f,
                     DQNABAgent::Backbone::SparseMoeTb);
    clone.nodeBudget = DQNAB_NODES;      /* 与主 agent / 界面同一预算 */
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] DQN+AB clone 载入种子权重失败, 本轮丢弃"
                   << "(临时文件与当前网络结构不匹配? 路径" << tmpWeights << ")";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] DQN+AB 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* AGENT_DQNMCTS_MOE — 从 backgroundTrainLoop 的训练轮 switch 逐字抽出 (2026-11 阶段 0.4) */
static void bgTrainRound_DQNMCTS_MOE(BgRoundCtx &c)
{
    /*
       ---- DQN+MCTS (稀疏MoE+TB专家), 2026-09 dev-dqnmcts-moetb ----
       与上面 DQN+AB 那一支同一条往返 (clone -> 独立棋盘 -> 载种子 -> 自对弈 ->
       写回), 差别在训练接口与预算口径:
     * `trainSelfPlay(episodes, simulations, maxMoves, verbose)` 的第三个参数是
       **模拟次数** (不是节点数), 给 DQNMCTS_MOE_SIMS;
     * 训练用多少次模拟与界面决策**同一个常数** —— 它是"这次训练花多少时间"
       的唯一旋钮 (一个 TB 专家前向 ~5-6 ms, 40 次 ≈ 175 ms/步)。
       ⚠ clone 的构造参数必须与主 agent **逐字一致** (denseMoe 走默认 false),
     否则结构指纹让 loadModel 每轮失败 (不静默, 但白跑)。
    */
    Chess &trainChess = c.trainChess;
    const char *tmpWeights = c.tmpWeights;
    const int roundEpisodes = c.episodes;
    const int roundMaxMoves = c.maxMoves;
    float &roundLoss = c.roundLoss;
    bool &roundApplied = c.roundApplied;
    DQNMCTSMOETbAgent clone(trainChess, DQNMCTS_MOE_HIDDEN, 0.99f, 0.001f,
                            1.0f, 1.5f);
    clone.simulations = DQNMCTS_MOE_SIMS;   /* 与主 agent / 界面同一预算 */
    if (!clone.loadModel(tmpWeights)) {
        qWarning() << "[train] DQN+MCTS (稀疏MoE+TB专家) clone 载入种子权重失败, "
                      "本轮丢弃 (临时文件与当前网络结构不匹配? 路径"
                   << tmpWeights << ")";
        return;
    }
    clone.trainSelfPlay(roundEpisodes, DQNMCTS_MOE_SIMS, roundMaxMoves, false);
    roundLoss = clone.getLastTrainLoss();
    if (!clone.saveModel(tmpWeights)) {
        qWarning() << "[train] DQN+MCTS (稀疏MoE+TB专家) 训练权重写回失败, 本轮丢弃";
        return;
    }
    roundApplied = true;
    return;
}

/* 分发: 一轮训练交给对应那一支。加一支 agent 要在 spec 表之外再补这两行。 */
static void bgTrainRoundDispatch(ChessBoard::AgentType type, BgRoundCtx &c)
{
    /*
       [2026-11 D1] 跨轮池现在接在**全部 10 个 PPO 分支**上 (ppomcts / mlp / mlp-cot /
       mlp-kill / tokmoe / tokmoe-kill / tokmoe-shared / conv / seqmlp / seqplain)。
       其余分支 (PG / DQN / DQN+MCTS / DQNAB / EVAB / SAC 系列) 用的是**别的 agent 类**,
       它们的回放池不是 `RL::PPO` 的池 —— 那些支路不适用本机制, 但也不能"静默无效":
       请求了跨轮池却选了它们时必须说出来 (本工程头号 bug 类: 开关看着生效、其实没接)。
    */
    bool isPpo = false;
    switch (type) {
    case ChessBoard::AGENT_PPOMCTS:
    case ChessBoard::AGENT_PPOMCTS_MLP:
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
    case ChessBoard::AGENT_PPOMCTS_CONV:
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
    /* [2026-12] 循环深度 (seq-loop): 同一个 RL::PPO, 跨轮池同样适用 */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
    /* [2026-12-18] MoE conv 专家 + 思维链: 同一个 RL::PPO, 跨轮池同样适用 */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
        isPpo = true;
        break;
    default:
        break;
    }
    if (c.self.bgTrainCarryPool() && !isPpo) {
        qWarning().noquote()
            << QStringLiteral("[train] D1: 跨轮回放池只对 PPO 系列生效 (它的池是 RL::PPO 的), "
                              "当前分支 (%1) 用的是别的 agent 类 ⇒ 本轮池不会跨轮保留")
                   .arg(ChessBoard::agentDisplayNameOf(type));
    }
    switch (type) {
    case ChessBoard::AGENT_PG:
        bgTrainRound_PG(c);
        break;
    case ChessBoard::AGENT_DQN:
        bgTrainRound_DQN(c);
        break;
    case ChessBoard::AGENT_PPOMCTS:
        bgTrainRound_PPOMCTS(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_MLP:
        bgTrainRound_PPOMCTS_MLP(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_MLP_COT:
        bgTrainRound_PPOMCTS_MLP_COT(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL:
        bgTrainRound_PPOMCTS_TOKMOE_KILL(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_MLP_KILL:
        bgTrainRound_PPOMCTS_MLP_KILL(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_CONV:
        bgTrainRound_PPOMCTS_CONV(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_SEQMLP:
        bgTrainRound_PPOMCTS_SEQMLP(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_TOKMOE:
        bgTrainRound_PPOMCTS_TOKMOE(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED:
        bgTrainRound_PPOMCTS_TOKMOE_SHARED(c);
        break;
    case ChessBoard::AGENT_PPOMCTS_SEQPLAIN:
        bgTrainRound_PPOMCTS_SEQPLAIN(c);
        break;
    /* [2026-12] 循环深度 (seq-loop): 与 seqplain 同一套往返, 只有 clone 工厂不同 */
    case ChessBoard::AGENT_PPOMCTS_SEQLOOP:
        bgTrainRound_PPOMCTS_SEQLOOP(c);
        break;
    /* [2026-12-18] MoE conv 专家 + 思维链: 与 seqplain 同一套往返, 只有 clone 工厂不同 */
    case ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT:
        bgTrainRound_PPOMCTS_CONV_MOE_COT(c);
        break;
    case ChessBoard::AGENT_DQNMCTS:
        bgTrainRound_DQNMCTS(c);
        break;
    case ChessBoard::AGENT_EVAB:
        bgTrainRound_EVAB(c);
        break;
    case ChessBoard::AGENT_SACAZ:
        bgTrainRound_SACAZ(c);
        break;
    case ChessBoard::AGENT_SACAZ_MOE:
        bgTrainRound_SACAZ_MOE(c);
        break;
    case ChessBoard::AGENT_SACAZ_MOE_MLP:
        bgTrainRound_SACAZ_MOE_MLP(c);
        break;
    case ChessBoard::AGENT_SACAZ_OLD:
        bgTrainRound_SACAZ_OLD(c);
        break;
    case ChessBoard::AGENT_SACAZ_OLD_MOE:
        bgTrainRound_SACAZ_OLD_MOE(c);
        break;
    case ChessBoard::AGENT_DQNAB:
        bgTrainRound_DQNAB(c);
        break;
    case ChessBoard::AGENT_DQNMCTS_MOE:
        bgTrainRound_DQNMCTS_MOE(c);
        break;
    /*
       ---- [2026-11 结构优化 · 阶段 0.3] 兜底从"警告一次"改成**硬失败** ----
       走到这里只有两种可能, 两种都是**编程错误** (不是运行时状态):
         (a) 可训练表说这支能训, 分发器却没有这一支 (新增 agent 时漏了表或这里两行之一);
         (b) 出现了 kBgTrainableAgents[] 之外的**新枚举值** (新增 AgentType 却忘了登记)。
       以前这里是 qWarning + break ⇒ 那一支每 2 秒安静地空转一轮, applied 计数不动,
       日志里只有一条很容易被淹掉的警告 (EVAB 正是这么空转了很多轮)。
       为什么敢用 qFatal: 不可训练的 agent **到不了这里** —— 它们在 bgAgentTrainable
       那道闸门就被挡掉了。所以"到了 default"与 makePpomctsVariant 里"忘记登记 spec 表"
       是同一类事故 (本文件已有 qFatal 先例)。宁可当场崩, 也不要静默学不动。
    */
    default:
        qFatal("[train] agent 类型 %d 既不在可训练表里、也没有训练轮实现 "
               "(表 = kBgTrainableAgents[], 分发 = bgTrainRoundDispatch) —— "
               "新增 agent 时必须两处同时登记",
               (int)type);
    }
}

/*
 * ============================================================================
 *  [2026-11 结构优化 · 阶段 0.2] "这支 agent 有没有可训练权重" 的**唯一一张表**
 * ============================================================================
 *  改造前这是 backgroundTrainLoop 里一个 21 个 case 的 switch, 与上面
 *  bgTrainRoundDispatch 的 21 个 case **必须手工保持同步** —— 漏一处的表现是
 *  "该 agent 的后台训练尚未接入" 或 "种子权重写入失败", 而且**不崩、不报错**,
 *  只是那一支永远学不动 (本文件在 EVAB 上栽过一次, 注释里记着)。
 *  现在: 这张表是"能不能训"的唯一来源, 一致性问题交给两条读数钉住 ——
 *    ① 分发器的 default 里那条 qWarning (表有、分发器没有 ⇒ 当场响);
 *    ② probe_bg_train_round 的"四件套全通" (两处都命中才会让 applied 前进)。
 *  原 switch 里的注释**逐条保留**在下面各行旁 (它们是"为什么这一支在表里"的依据)。
 * ============================================================================
 */

/*
 * ============================================================================
 *  [2026-11 结构优化 · 阶段 0.3] **"新增 agent 忘了登记" 的编译期兜底**
 * ============================================================================
 *  一个 AgentType 在 5 处必须同时想到:
 *      ① kPpoVariants[]              (PPO 家族的构造规格)
 *      ② kBgTrainableAgents[]        (后台训练准入)
 *      ③ bgTrainRoundDispatch        (那一支怎么训)
 *      ④ decideOnEnvRawLocked        (那一支怎么决策)
 *      ⑤ aiThinkRawLocked            (那一支怎么思考)
 *  本工程没开 /W4, 所以编译器的"switch 未覆盖枚举值"帮不上忙。这里用
 *  `AgentType::AGENT_COUNT` 这个**哨兵**把"枚举个数"钉住: 新增一个类型 ⇒ 下面这条
 *  断言当场失败 ⇒ 作者被迫回去看那 5 处, 然后把这里的数字 +1。
 *  这就是本工程能做到的"把静默漏改变成编译错误"(以前漏一处的表现是
 *  "那一支永远学不动"或"静默回退 Alpha-Beta", 都不崩、不报错)。
 *  ⚠ 改这条断言里的数字时, 顺手确认 ①~⑤ 都登记了 —— 数字本身不校验内容。
 * ============================================================================
 */
static_assert((int)ChessBoard::AGENT_COUNT == 29,
              "新增了 AgentType: 请同步 ①kPpoVariants[] ②kBgTrainableAgents[] "
              "③bgTrainRoundDispatch ④decideOnEnvRawLocked ⑤aiThinkRawLocked, "
              "然后把这条 static_assert 里的 27 改成新的 AGENT_COUNT 值");

static const ChessBoard::AgentType kBgTrainableAgents[] = {
    ChessBoard::AGENT_PG,
    ChessBoard::AGENT_DQN,
    ChessBoard::AGENT_PPOMCTS,
    ChessBoard::AGENT_DQNMCTS,
    ChessBoard::AGENT_EVAB,
    /* 2026-09: 补齐剩下三个有可训练权重的 agent; 后来又加了 59e5233 还原版的
       TB 专家骨干那一支 —— 至此**界面上的十一个 agent 里所有"有权重可训"的都
       接上了** (AB / MCTS 没有权重, 不在此列)。 */
    ChessBoard::AGENT_SACAZ,
    ChessBoard::AGENT_SACAZ_MOE,
    ChessBoard::AGENT_SACAZ_MOE_MLP,
    ChessBoard::AGENT_SACAZ_OLD,
    ChessBoard::AGENT_SACAZ_OLD_MOE,
    ChessBoard::AGENT_DQNAB,
    /* [2026-09 dev-dqnmcts-moetb] DQN+MCTS (稀疏MoE+TB专家): 有可训练权重, 已接入
       (它下面四个 switch 里都有 case —— 漏一个的表现是"该 agent 的后台训练尚未
       接入"或"种子权重写入失败", 见 4981 行那段说明) */
    ChessBoard::AGENT_DQNMCTS_MOE,
    ChessBoard::AGENT_PPOMCTS_MLP,
    /* [2026-11] MLP 专家 + 思维链: 有可训练权重, 下面四个 switch 里都补了 case
       (漏一个的表现是"该 agent 的后台训练尚未接入"或"种子权重写入失败") */
    ChessBoard::AGENT_PPOMCTS_MLP_COT,
    /* [2026-11] MLP 专家 + 贪婪杀敌: 有可训练权重, 下面四个 switch 里都必须有 case
       (漏一个的表现与上面完全相同 —— 而那正是本工程反复栽的那种静默失效) */
    ChessBoard::AGENT_PPOMCTS_MLP_KILL,
    /* [2026-11] token-MoE + 贪婪杀敌: 有可训练权重, 下面四个 switch 里都必须有 case */
    ChessBoard::AGENT_PPOMCTS_TOKMOE_KILL,
    /* [2026-10 第三轮] conv 骨干那一支: 有可训练权重, 下面四个 switch 里都有 case
       (漏一个的表现是"该 agent 的后台训练尚未接入"或"种子权重写入失败") */
    ChessBoard::AGENT_PPOMCTS_CONV,
    /* [2026-10 第五轮] 新骨干: 有可训练权重, 下面四个 switch 里都有 case */
    ChessBoard::AGENT_PPOMCTS_SEQMLP,
    /* [2026-10 第五轮] token 级 MoE: 有可训练权重, 下面四个 switch 里都有 case */
    ChessBoard::AGENT_PPOMCTS_TOKMOE,
    /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 有可训练权重, 同样四个 switch 都有 case */
    ChessBoard::AGENT_PPOMCTS_SEQPLAIN,
    /* [2026-11 O17] 共享 trunk: 有可训练权重 (骨干只有一份), 四个 switch 都补了 case */
    ChessBoard::AGENT_PPOMCTS_TOKMOE_SHARED,
    /* [2026-12] 循环深度 (seq-loop): 有可训练权重, 四个 switch 都补了 case */
    ChessBoard::AGENT_PPOMCTS_SEQLOOP,
    /* [2026-12-18] MoE conv 专家 + 思维链: 有可训练权重, 四个 switch 都补了 case */
    ChessBoard::AGENT_PPOMCTS_CONV_MOE_COT,
};
static const int kBgTrainableCount =
    (int)(sizeof(kBgTrainableAgents) / sizeof(kBgTrainableAgents[0]));

/* 后台训练的准入判据 (唯一的答案来源; 见上面那张表的注释) */
static bool bgAgentTrainable(ChessBoard::AgentType type)
{
    for (int i = 0; i < kBgTrainableCount; i++) {
        if (kBgTrainableAgents[i] == type) { return true; }
    }
    return false;
}
}  // namespace


/* ============================================================================
 *  [2026-11 结构优化 · 阶段 0.4 第二轮] backgroundTrainLoop 的四段
 *  (声明在 chessboard.h 的 `private:` 段; 公开 API 一位不动)
 * ============================================================================
 *  四段都是**逐字搬运**, 唯一变换是缩进 (12sp->4sp) 与闸门段的 break/continue -> 返回值。
 *  于是"只搬家、不改语义"可以用 diff 自证 (chinesechess/docs/code_structure_optimization_plan_2026_11.md §7)。
 *  剩下留在主循环里的是"连接件": 本轮规模、trainable 闸门、四态读数、训练轮分发、drop。
 * ============================================================================
 */

/*
 * ---- 段 1/4: 暂停 / 模式闸门 (P0-b) ----
 * 搬自 backgroundTrainLoop 的循环开头。原来的块级 `break`(退出循环) 与 `continue`(跳过本轮)
 * 在这里变成两个返回值 —— 这是本段唯一允许的语义级搬运 (控制流只能用返回值表达)。
 * 原文两条边界逐字保留在函数体里 (条件变量不许在持 m_agentMutex 时 wait / 闸门含对弈模式)。
 */
ChessBoard::BgGateResult ChessBoard::bgRoundGate(bool &modeGateReported)
{
    {
        std::unique_lock<std::mutex> pauseLock(m_bgPauseMutex);
        m_bgPauseCv.wait_for(pauseLock, std::chrono::milliseconds(200),
                             [this] { return !isBackgroundTrainingPaused()
                                             || !m_bgTraining; });
    }
    if (!m_bgTraining) {
        return BG_GATE_STOP;
    }
    if (isBackgroundTrainingPaused()) {
        /*
           区分"模式拦下的"与"显式暂停的": 只有前者要计数与报一次 —— 显式暂停是
           对弈期间每场都会发生的事, 报出来没有信息量。
        */
        if (m_matchMode.load() != MATCH_TRAIN) {
            m_bgRoundsSkippedByMode.fetch_add(1);
            if (!modeGateReported) {
                modeGateReported = true;
                qInfo().noquote()
                    << QStringLiteral("[train] 后台训练已按对弈模式停摆 (模式 = %1): "
                                      "本模式下不再把训练权重同步回主 agent —— "
                                      "评估/只对弈要的是**权重也不变**, 不只是"
                                      "'这一手不学'。切回'训练对局'即自动恢复。")
                           .arg(matchModeName(m_matchMode.load()));
            }
        }
        return BG_GATE_SKIP;      /* 不开始新一轮 (也不碰主 agent) */
    }
    modeGateReported = false;   /* 恢复后, 下一次停摆再报一次 */
    return BG_GATE_PROCEED;   /* 闸门放行 */
}

/*
 * ---- 段 2/4: "主 agent 还没建就先建出来" ----
 * 搬自 backgroundTrainLoop。整块是 `{ std::lock_guard(m_agentMutex); switch (type) ... }`:
 * 只读 type、只写 m_sf* 与 s_weightPaths ⇒ 边界干净, 做成成员后**函数体逐字不动**。
 */
void ChessBoard::bgEnsureMainAgent(AgentType type)
{
    {
        std::lock_guard<std::mutex> lock(m_agentMutex);
        switch (type) {
        case AGENT_PG:
            if (m_sfPG == nullptr)
                m_sfPG = new PGEagent(env, 64, 0.9f, 0.01f, 1.0f);
        applyPgTruncationReward(*m_sfPG);
            break;
        case AGENT_DQN:
            if (m_sfDQN == nullptr)
                m_sfDQN = new DQNAgent(env, 64, 0.99f, 0.001f, 1.0f);
            break;
        case AGENT_PPOMCTS:
            if (m_sfPPOMCTS == nullptr) {
                m_sfPPOMCTS = makePpomctsAgent(env);   /* 骨干 + 位置编码一处给全, 见 makePpomctsAgent */
                applyPpoBalance(*m_sfPPOMCTS);
            }
            break;
        case AGENT_PPOMCTS_MLP:
            /* 构造参数必须与 aiThinkRaw / aiThinkForAgentRaw 那一支逐字一致
               (含骨干), 否则训练 clone 与主 agent 的结构指纹对不上, 每轮都载入失败 */
            if (m_sfPPOMCTSMLP == nullptr) {
                m_sfPPOMCTSMLP = makePpomctsVariant(env, AGENT_PPOMCTS_MLP);
                applyPpoBalance(*m_sfPPOMCTSMLP);
            }
            break;
        /*
           [2026-11] MLP 专家 + 思维链: 与 mlp 那一支**同一个类/同一个骨干**, 差别只有
           默认开着第一档思维链档位 ⇒ 不能照上面那样手抄参数, 必须走 makePpomctsMlpCotAgent。
           理由与决策路径同一条: 档位/结构只要有一处与主 agent 不同, 下面那个训练 clone
           的权重往返就会对不上 (而档位不进权重文件, 失败还看不出来)。
        */
        case AGENT_PPOMCTS_MLP_COT:
            if (m_sfPPOMCTSMLPCot == nullptr) {
                m_sfPPOMCTSMLPCot = makePpomctsMlpCotAgent(env);
                applyPpoBalance(*m_sfPPOMCTSMLPCot);
            }
            break;
        /*
           [2026-11] MLP 专家 + 贪婪杀敌: 同样**同一个类/同一个骨干**, 差别只有奖励口径
           ⇒ 必须走 makePpomctsMlpKillAgent。理由与上面那条同一条: 奖励口径只要有一处与
           主 agent 不同, 下面那个训练 clone 训出来的就是"另一套目标下的棋", 而奖励
           不进权重文件, 权重往返**看不出来**。
        */
        case AGENT_PPOMCTS_MLP_KILL:
            if (m_sfPPOMCTSMLPKill == nullptr) {
                m_sfPPOMCTSMLPKill = makePpomctsMlpKillAgent(env);
                applyPpoBalance(*m_sfPPOMCTSMLPKill);
            }
            break;
        /* [2026-11] token-MoE + 贪婪杀敌: 同样走 makePpomctsTokMoeKillAgent (含 E/K + 口径) */
        case AGENT_PPOMCTS_TOKMOE_KILL:
            if (m_sfPPOMCTSTokMoeKill == nullptr) {
                m_sfPPOMCTSTokMoeKill = makePpomctsTokMoeKillAgent(env);
                applyPpoBalance(*m_sfPPOMCTSTokMoeKill);
            }
            break;
        /* [2026-10 第三轮] conv 骨干那一支同样走 makePpomctsConvAgent (参数一处给全) */
        case AGENT_PPOMCTS_CONV:
            if (m_sfPPOMCTSConv == nullptr) {
                m_sfPPOMCTSConv = makePpomctsConvAgent(env);
                applyPpoBalance(*m_sfPPOMCTSConv);
            }
            break;
        /* [2026-10 第五轮] 新骨干: 同样走 makePpomctsSeqMlpAgent (含 2d 编码, 一处给全) */
        case AGENT_PPOMCTS_SEQMLP:
            if (m_sfPPOMCTSSeqMlp == nullptr) {
                m_sfPPOMCTSSeqMlp = makePpomctsSeqMlpAgent(env);
                applyPpoBalance(*m_sfPPOMCTSSeqMlp);
            }
            break;
        /* [2026-10 第五轮] token 级 MoE: 同样走 makePpomctsTokMoeAgent (含 E/K, 一处给全) */
        case AGENT_PPOMCTS_TOKMOE:
            if (m_sfPPOMCTSTokMoe == nullptr) {
                m_sfPPOMCTSTokMoe = makePpomctsTokMoeAgent(env);
                applyPpoBalance(*m_sfPPOMCTSTokMoe);
            }
            break;
        /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同样走 makePpomctsSeqPlainAgent */
        case AGENT_PPOMCTS_SEQPLAIN:
            if (m_sfPPOMCTSSeqPlain == nullptr) {
                m_sfPPOMCTSSeqPlain = makePpomctsSeqPlainAgent(env);
                applyPpoBalance(*m_sfPPOMCTSSeqPlain);
            }
            break;
        /* [2026-12] 循环深度: 同样走 makePpomctsSeqLoopAgent (含 loopK + 2d 编码, 一处给全) */
        case AGENT_PPOMCTS_SEQLOOP:
            if (m_sfPPOMCTSSeqLoop == nullptr) {
                m_sfPPOMCTSSeqLoop = makePpomctsSeqLoopAgent(env);
                applyPpoBalance(*m_sfPPOMCTSSeqLoop);
            }
            break;
        /* [2026-12-18] MoE conv 专家 + 思维链: 同样走 makePpomctsConvMoeCotAgent (一处给全) */
        case AGENT_PPOMCTS_CONV_MOE_COT:
            if (m_sfPPOMCTSConvMoeCot == nullptr) {
                m_sfPPOMCTSConvMoeCot = makePpomctsConvMoeCotAgent(env);
                applyPpoBalance(*m_sfPPOMCTSConvMoeCot);
            }
            break;
        /* [2026-11 O17] 共享 trunk: 同样走 makePpomctsTokMoeSharedAgent (含 E/K + 档位
           + 融合开关, 一处给全) —— 漏掉这里会让"训练 clone"与决策实例结构对不上 */
        case AGENT_PPOMCTS_TOKMOE_SHARED:
            if (m_sfPPOMCTSTokMoeShared == nullptr) {
                m_sfPPOMCTSTokMoeShared = makePpomctsTokMoeSharedAgent(env);
                applyPpoBalance(*m_sfPPOMCTSTokMoeShared);
            }
            break;
        case AGENT_DQNMCTS:
            if (m_sfDQNMCTS == nullptr)
                m_sfDQNMCTS = new DQNMCTSAgent(env, 128, 0.99f, 0.001f, 1.0f, 1.414f);
            break;
        case AGENT_EVAB:
            /* 与 aiThink/aiThinkForAgent 用同一组构造参数 (宽度/深度/时间预算),
               否则"主 agent 的权重"和"训练 clone 的网络"结构会对不上, load 直接失败 */
            if (m_sfEVAB == nullptr)
                m_sfEVAB = new EVABAgent(env, 48, EVAB_DEPTH, EVAB_BUDGET_MS);
            break;
        /*
           ---- 这三个的构造参数同样必须与 aiThinkRaw 那一支逐字一致 ----
           (宽度 / 骨干 / c_puct / 专家宽度 / 辅助系数)。任何一个不同, 主 agent 与
           训练 clone 的网络结构就对不上, 而 save/load 的结构指纹会让整轮 load 失败
           —— 表现是"每轮都在报载入失败", 不是静默错误, 但也白跑。
           权重已经在 startupLoad() 里载好了 (正常路径下这里不会是 nullptr); 这一支
           只是兜底: 没扫到权重文件时也建一个能训的实例。
        */
        case AGENT_SACAZ:
            if (m_sfSACAZ == nullptr)
                m_sfSACAZ = new SACAZAgent(env, SACAZ_HIDDEN, 0.99f, 0.001f, 1.5f);
            break;
        case AGENT_SACAZ_MOE:
            if (m_sfSACAZMoe == nullptr)
                m_sfSACAZMoe = createSACAZMoETbAgent(env, false, m_dynamicReward);
            break;
        /* [2026-09 独立类] MoE+MLP 那一支: 自己的实例 + 自己的构造点
           (落到上面那一支去就会**用 TB 的骨干**建出来, 而且一声不响) */
        case AGENT_SACAZ_MOE_MLP:
            if (m_sfSACAZMoeMlp == nullptr)
                m_sfSACAZMoeMlp = createSACAZMoEMlpAgent(env, false, m_dynamicReward);
            break;
        /*
           ---- 59e5233 行为还原版 ----
           构造必须走 createSACAZLegacyAgent(): 这一支用的是**独立类**
           SACAZLegacyAgent, 在这里手写 `new SACAZAgent(...)` 会静默退回当前口径
           (两者参数结构完全相同, 连 save/load 都不会报错)。
        */
        case AGENT_SACAZ_OLD:
            if (m_sfSACAZOld == nullptr)
                m_sfSACAZOld = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD);
            break;
        /* 同上, 但骨干是稀疏 MoE + TB 专家 (同一个类的另一个 Backbone) */
        case AGENT_SACAZ_OLD_MOE:
            if (m_sfSACAZOldMoe == nullptr)
                m_sfSACAZOldMoe = createSACAZLegacyAgent(env, AGENT_SACAZ_OLD_MOE);
            break;
        case AGENT_DQNAB:
            if (m_sfDQNAB == nullptr) {
                m_sfDQNAB = new DQNABAgent(env, DQNAB_HIDDEN, 0.99f, 0.001f,
                                           DQNABAgent::Backbone::SparseMoeTb);
                m_sfDQNAB->nodeBudget = DQNAB_NODES;   /* 与 aiThinkRaw 同一预算 */
            }
            break;
        /*
           [2026-09 dev-dqnmcts-moetb] DQN+MCTS (稀疏MoE+TB专家): 构造参数与
           aiThinkRaw / decideOnEnvRawLocked / makeAgentInstance / loadAgentModel
           **逐字一致** (含 denseMoe 走默认 false), 预算同样在这里定下来 ——
           主 agent 与下面那个训练 clone 的网络结构必须一模一样, 否则结构指纹
           让整轮 load 失败 (表现是"每轮都在报载入失败": 不静默, 但白跑)。
        */
        case AGENT_DQNMCTS_MOE:
            if (m_sfDQNMCTSMOE == nullptr) {
                m_sfDQNMCTSMOE = new DQNMCTSMOETbAgent(env, DQNMCTS_MOE_HIDDEN, 0.99f,
                                                       0.001f, 1.0f, 1.5f);
                m_sfDQNMCTSMOE->simulations = DQNMCTS_MOE_SIMS;  /* 与 aiThinkRaw 同一预算 */
            }
            break;
        default: break;
        }
    }
}

/*
 * ---- 段 3/4: 把主 agent 的权重写成种子临时文件 ----
 * 搬自 backgroundTrainLoop 的 `bool seeded = false; { ... }`（声明一起搬, 所以变成返回值）。
 * 返回 false = 这一步没写出去 ⇒ 本轮**绝不能训**: 否则 clone 从随机初始化开始训练,
 * 再把随机权重同步回主 agent —— 那正是"跑了很多轮完全没有效果"的成因 (见调用处注释)。
 */
bool ChessBoard::bgSeedTmpWeights(AgentType type, const char *tmpWeights)
{
    bool seeded = false;
    {
        std::lock_guard<std::mutex> lock(m_agentMutex);
        switch (type) {
        case AGENT_PG:
            if (m_sfPG) seeded = m_sfPG->savePolicy(tmpWeights);
            break;
        case AGENT_DQN:
            if (m_sfDQN) seeded = m_sfDQN->saveModel(tmpWeights);
            break;
        case AGENT_PPOMCTS:
            if (m_sfPPOMCTS) seeded = m_sfPPOMCTS->saveModel(tmpWeights);
            break;
        case AGENT_PPOMCTS_MLP:
            if (m_sfPPOMCTSMLP) seeded = m_sfPPOMCTSMLP->saveModel(tmpWeights);
            break;
        /* [2026-11] MLP 专家 + 思维链: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_MLP_COT) ——
           与 mlp 那一支共用前缀的话, 两支的种子/成果会在同一个文件上互相覆盖 */
        case AGENT_PPOMCTS_MLP_COT:
            if (m_sfPPOMCTSMLPCot) seeded = m_sfPPOMCTSMLPCot->saveModel(tmpWeights);
            break;
        /* [2026-11] MLP 专家 + 贪婪杀敌: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_MLP_KILL) ——
           结构与 mlp 那一支**逐位相同**, 共用前缀会让两支的种子/成果在同一个文件上
           互相覆盖, 而且载入一定会成功 (参数守卫挡不住) */
        case AGENT_PPOMCTS_MLP_KILL:
            if (m_sfPPOMCTSMLPKill) seeded = m_sfPPOMCTSMLPKill->saveModel(tmpWeights);
            break;
        /* [2026-11] token-MoE + 贪婪杀敌: 写自己的临时前缀 (结构同基座, 守卫挡不住) */
        case AGENT_PPOMCTS_TOKMOE_KILL:
            if (m_sfPPOMCTSTokMoeKill) seeded = m_sfPPOMCTSTokMoeKill->saveModel(tmpWeights);
            break;
        /* [2026-10 第三轮] conv 骨干那一支: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_CONV) */
        case AGENT_PPOMCTS_CONV:
            if (m_sfPPOMCTSConv) seeded = m_sfPPOMCTSConv->saveModel(tmpWeights);
            break;
        /* [2026-10 第五轮] 新骨干: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_SEQMLP) */
        case AGENT_PPOMCTS_SEQMLP:
            if (m_sfPPOMCTSSeqMlp) seeded = m_sfPPOMCTSSeqMlp->saveModel(tmpWeights);
            break;
        /* [2026-10 第五轮] token 级 MoE: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_TOKMOE) */
        case AGENT_PPOMCTS_TOKMOE:
            if (m_sfPPOMCTSTokMoe) seeded = m_sfPPOMCTSTokMoe->saveModel(tmpWeights);
            break;
        /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 自己的临时前缀 */
        case AGENT_PPOMCTS_SEQPLAIN:
            if (m_sfPPOMCTSSeqPlain) seeded = m_sfPPOMCTSSeqPlain->saveModel(tmpWeights);
            break;
        /* [2026-12] 循环深度: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_SEQLOOP, 带 #LOOP:2 标记) */
        case AGENT_PPOMCTS_SEQLOOP:
            if (m_sfPPOMCTSSeqLoop) seeded = m_sfPPOMCTSSeqLoop->saveModel(tmpWeights);
            break;
        /* [2026-12-18] MoE conv 专家 + 思维链: 写自己的临时前缀 */
        case AGENT_PPOMCTS_CONV_MOE_COT:
            if (m_sfPPOMCTSConvMoeCot) seeded = m_sfPPOMCTSConvMoeCot->saveModel(tmpWeights);
            break;
        /* [2026-11 O17] 共享 trunk: 写自己的临时前缀 (TMP_WEIGHTS_PPOMCTS_TOKMOE_SHARED) */
        case AGENT_PPOMCTS_TOKMOE_SHARED:
            if (m_sfPPOMCTSTokMoeShared) seeded = m_sfPPOMCTSTokMoeShared->saveModel(tmpWeights);
            break;
        case AGENT_DQNMCTS:
            if (m_sfDQNMCTS) seeded = m_sfDQNMCTS->saveModel(tmpWeights);
            break;
        case AGENT_EVAB:
            if (m_sfEVAB) seeded = m_sfEVAB->saveModel(tmpWeights);
            break;
        /* 多文件家族: 路径是**前缀** -> <prefix>_actor/_q1/_q2 或 _trunk/_v/_a */
        case AGENT_SACAZ:
            if (m_sfSACAZ) seeded = m_sfSACAZ->saveModel(tmpWeights);
            break;
        case AGENT_SACAZ_MOE:
            if (m_sfSACAZMoe) seeded = m_sfSACAZMoe->saveModel(tmpWeights);
            break;
        /* [2026-09 独立类] MoE+MLP: 自己的实例 + **自己的临时前缀** (TMP_WEIGHTS_*) */
        case AGENT_SACAZ_MOE_MLP:
            if (m_sfSACAZMoeMlp) seeded = m_sfSACAZMoeMlp->saveModel(tmpWeights);
            break;
        case AGENT_SACAZ_OLD:
            if (m_sfSACAZOld) seeded = m_sfSACAZOld->saveModel(tmpWeights);
            break;
        case AGENT_SACAZ_OLD_MOE:
            if (m_sfSACAZOldMoe) seeded = m_sfSACAZOldMoe->saveModel(tmpWeights);
            break;
        case AGENT_DQNAB:
            if (m_sfDQNAB) seeded = m_sfDQNAB->saveModel(tmpWeights);
            break;
        /* [2026-09 dev-dqnmcts-moetb] 同上: 前缀 -> <prefix>_trunk / _q */
        case AGENT_DQNMCTS_MOE:
            if (m_sfDQNMCTSMOE) seeded = m_sfDQNMCTSMOE->saveModel(tmpWeights);
            break;
        default: break;
        }
    }
    return seeded;
}

/*
 * ---- 段 4/4: 训练完把权重同步回主 agent ----
 * 搬自 backgroundTrainLoop。**只在四件套全通时调**（`roundApplied` 那道判断留在调用处）。
 * ⚠ 段内那个 switch 的 `break` 属于 switch 本身, 所以本段**不做** break->return 的变换。
 * ⚠ 但段内有**一处块级 `continue`**（第二轮暂停检查 P0-b）: 原语义是"跳过本轮剩下的全部",
 *    包括主循环尾部那次 `m_bgRoundsStarted` 与 `drop`。所以本函数返回 bool, 由调用处
 *    `continue` —— 直接写 `return` 会漏掉尾部那两句, 读数与内存释放都会跟着变。
 */
bool ChessBoard::bgSyncBackToMain(AgentType type, const char *tmpWeights)
{
    {
        std::lock_guard<std::mutex> lock(m_agentMutex);
        /*
           [P0-b 收尾] 判据与循环开头是**同一个** isBackgroundTrainingPaused():
           它把对弈模式也算进来 ⇒ 用户在某一轮训练**跑到一半时**把模式切成
           评估/只对弈, 那一轮的成果同样会被丢弃, 而不是"赶在冻结生效之前先写进去"。
        */
        if (isBackgroundTrainingPaused()) {
            if (m_matchMode.load() != MATCH_TRAIN) {
                m_bgRoundsSkippedByMode.fetch_add(1);
            }
            return false;      /* 安全: lock_guard 会析构 (见暂停闸门的死锁分析) */
        }
        switch (type) {
        case AGENT_PG:
            if (m_sfPG && !m_sfPG->loadPolicy(tmpWeights)) {
                qWarning() << "[train] PG 权重同步回主 agent 失败";
            }
            break;
        case AGENT_DQN:
            if (m_sfDQN && !m_sfDQN->loadModel(tmpWeights)) {
                qWarning() << "[train] DQN 权重同步回主 agent 失败";
            }
            break;
        case AGENT_PPOMCTS:
            if (m_sfPPOMCTS && !m_sfPPOMCTS->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS 权重同步回主 agent 失败";
            }
            break;
        case AGENT_PPOMCTS_MLP:
            if (m_sfPPOMCTSMLP && !m_sfPPOMCTSMLP->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS-MLP 权重同步回主 agent 失败";
            }
            break;
        /* [2026-11] MLP 专家 + 思维链: 从**自己的**临时前缀同步回**自己的**实例
           (拿成 m_sfPPOMCTSMLP 就是把 CoT 那一支训出来的权重倒进对照臂) */
        case AGENT_PPOMCTS_MLP_COT:
            if (m_sfPPOMCTSMLPCot && !m_sfPPOMCTSMLPCot->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (MLP专家+思维链) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-11] MLP 专家 + 贪婪杀敌: 从自己的临时前缀同步回自己的实例
           (拿成 m_sfPPOMCTSMLP 就是把贪婪那一支训出来的权重倒进对照臂) */
        case AGENT_PPOMCTS_MLP_KILL:
            if (m_sfPPOMCTSMLPKill && !m_sfPPOMCTSMLPKill->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (MLP专家+贪婪杀敌) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-11] token-MoE + 贪婪杀敌: 从自己的临时前缀同步回自己的实例 */
        case AGENT_PPOMCTS_TOKMOE_KILL:
            if (m_sfPPOMCTSTokMoeKill && !m_sfPPOMCTSTokMoeKill->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (token级MoE+贪婪杀敌) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-10 第三轮] conv 骨干那一支: 从**自己的**临时前缀同步回**自己的**实例 */
        case AGENT_PPOMCTS_CONV:
            if (m_sfPPOMCTSConv && !m_sfPPOMCTSConv->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (深卷积残差,无MoE) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-10 第五轮] 新骨干: 从**自己的**临时前缀同步回**自己的**实例 */
        case AGENT_PPOMCTS_SEQMLP:
            if (m_sfPPOMCTSSeqMlp && !m_sfPPOMCTSSeqMlp->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (seq提特征+摘要适配+MLP专家) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-10 第五轮] token 级 MoE: 从**自己的**临时前缀同步回**自己的**实例 */
        case AGENT_PPOMCTS_TOKMOE:
            if (m_sfPPOMCTSTokMoe && !m_sfPPOMCTSTokMoe->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (seq+token级MoE) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-10 第五轮 · 下一步实验] 无路由对照臂: 同上 */
        case AGENT_PPOMCTS_SEQPLAIN:
            if (m_sfPPOMCTSSeqPlain && !m_sfPPOMCTSSeqPlain->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (seq主干/无路由) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-12] 循环深度: 从自己的临时前缀同步回自己的实例 */
        case AGENT_PPOMCTS_SEQLOOP:
            if (m_sfPPOMCTSSeqLoop && !m_sfPPOMCTSSeqLoop->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (seq主干/循环深度) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-12-18] MoE conv 专家 + 思维链: 从自己的临时前缀同步回自己的实例 */
        case AGENT_PPOMCTS_CONV_MOE_COT:
            if (m_sfPPOMCTSConvMoeCot && !m_sfPPOMCTSConvMoeCot->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (MoE卷积残差+思维链) 权重同步回主 agent 失败";
            }
            break;
        /* [2026-11 O17] 共享 trunk: 从**自己的**临时前缀同步回**自己的**实例 */
        case AGENT_PPOMCTS_TOKMOE_SHARED:
            if (m_sfPPOMCTSTokMoeShared && !m_sfPPOMCTSTokMoeShared->loadModel(tmpWeights)) {
                qWarning() << "[train] PPO+MCTS (token级MoE/共享trunk) 权重同步回主 agent 失败";
            }
            break;
        case AGENT_DQNMCTS:
            if (m_sfDQNMCTS && !m_sfDQNMCTS->loadModel(tmpWeights)) {
                qWarning() << "[train] DQN+MCTS 权重同步回主 agent 失败";
            }
            break;
        case AGENT_EVAB:
            if (m_sfEVAB && !m_sfEVAB->loadModel(tmpWeights)) {
                qWarning() << "[train] EVAB 权重同步回主 agent 失败";
            }
            break;
        /* 这三个是 2026-09 补齐的 (多文件模型: 路径是前缀, 与写种子用的是同一个) */
        case AGENT_SACAZ:
            if (m_sfSACAZ && !m_sfSACAZ->loadModel(tmpWeights)) {
                qWarning() << "[train] SAC+AZ 权重同步回主 agent 失败";
            }
            break;
        case AGENT_SACAZ_MOE:
            if (m_sfSACAZMoe && !m_sfSACAZMoe->loadModel(tmpWeights)) {
                qWarning() << "[train] SAC+AZ-MoE 权重同步回主 agent 失败";
            }
            break;
        /* [2026-09 独立类] MoE+MLP: 从**自己的**临时文件同步回**自己的**实例 */
        case AGENT_SACAZ_MOE_MLP:
            if (m_sfSACAZMoeMlp && !m_sfSACAZMoeMlp->loadModel(tmpWeights)) {
                qWarning() << "[train] SAC+AZ-MoE-MLP 权重同步回主 agent 失败";
            }
            break;
        case AGENT_SACAZ_OLD:
            /*
               注意 loadModel 只看**参数结构**, 两支完全相同 ⇒ 它不会替我们发现
               "同步错了哪一支"。错误的防线在构造处 (createSACAZAgent) 与
               tmpWeightsOf (独立前缀), 不在这里。
            */
            if (m_sfSACAZOld && !m_sfSACAZOld->loadModel(tmpWeights)) {
                qWarning() << "[train] SAC+AZ-59e5233 权重同步回主 agent 失败";
            }
            break;
        case AGENT_SACAZ_OLD_MOE:
            /* 同上: 防线在构造处 (createSACAZLegacyAgent 的骨干分支) 与
               tmpWeightsOf (独立前缀), 不在这里 */
            if (m_sfSACAZOldMoe && !m_sfSACAZOldMoe->loadModel(tmpWeights)) {
                qWarning() << "[train] SAC+AZ-59e5233-MoE 权重同步回主 agent 失败";
            }
            break;
        case AGENT_DQNAB:
            if (m_sfDQNAB && !m_sfDQNAB->loadModel(tmpWeights)) {
                qWarning() << "[train] DQN+AB 权重同步回主 agent 失败";
            }
            break;
        /* [2026-09 dev-dqnmcts-moetb] 从**自己的**临时前缀同步回**自己的**实例 */
        case AGENT_DQNMCTS_MOE:
            if (m_sfDQNMCTSMOE && !m_sfDQNMCTSMOE->loadModel(tmpWeights)) {
                qWarning() << "[train] DQN+MCTS (稀疏MoE+TB专家) 权重同步回主 agent 失败";
            }
            break;
        default: break;
        }
    }
    return true;
}

void ChessBoard::backgroundTrainLoop()
{
    QDir().mkpath("weights");
    /*
       "这一支没接后台训练"的消息**每种 agent 只报一次**:
       这个循环是每 2 秒重试一次的, 每轮都报的话就会看到一行警告每 2 秒刷一次 ——
       警告刷屏之后就不再是警告了 (EVAB 没接的那段时间正是这样: 那条"种子权重写入
       失败"每 2 秒刷一次, 反倒把真实原因淹掉了)。切到别的 agent 再切回来也不重报。
    */
    std::set<AgentType> notWiredWarned;
    /*
       "因为模式停摆"的消息同样**只报一次**: 这个循环每 200 ms 转一圈, 每圈都报的话
       日志会被同一句话刷满 (与上面那条"尚未接入"同一条理由)。
    */
    bool modeGateReported = false;

    while (m_bgTraining) {
        /*
           ---- 暂停闸门 (P0-b) ----
           等在这里而不是 sleep 轮询: 对局结束时会 notify (见 resumeBackgroundTraining)。
           ⚠ 条件变量的 wait **不能**在持有 m_agentMutex 时做 (那会与
             pauseBackgroundTraining 的"拿一次锁"互等, 见那里的死锁分析)。

           [P0-b 收尾] 闸门条件从"m_bgPaused"扩成 isBackgroundTrainingPaused():
           后者还把**对弈模式**算进来 —— 评估/只对弈模式下这条线程整体停摆, 于是在
           人机对战与局间这两个 matchAgents 管不到的时刻, 它也不会去改主 agent 的权重。
        */
        {
            const BgGateResult gate = bgRoundGate(modeGateReported);
            if (gate == BG_GATE_STOP)   { break; }
            if (gate == BG_GATE_SKIP)   { continue; }
        }

        AgentType type = m_agentType;
        /* 本轮的规模 (默认 = BG_TRAIN_*, 测试可以调小, 见 setBackgroundTrainRound) */
        const int roundEpisodes = m_bgTrainEpisodes.load();
        const int roundMaxMoves = m_bgTrainMaxMoves.load();
        /*
           [2026-11] 这一轮每手的模拟次数。默认 BG_TRAIN_SIMS (生产口径),
           `setBackgroundTrainRound(..., sims)` 可以把它调小 —— 只给"验证接线"的
           测试用: TB 骨干下一轮 (40 手 x 400 模拟 x ~3 ms ≈ 48 s) 比测试的等待窗口
           还长, 于是正对照会红在"机器慢"上 (见头文件那段说明)。
        */
        const int roundSims = (m_bgTrainSims.load() > 0) ? m_bgTrainSims.load() : BG_TRAIN_SIMS;

        /*
           ---- 这一步的后台训练接没接? (2026-09) ----
           原来这里只写了一句"Alpha-Beta / MCTS 没有可训练权重就跳过", 而真正的分支
           判断散在下面三个 switch 里。于是 EVAB (界面上可选、也确实有在线训练) 在
           **三个 switch 里都没有 case**: seeded 永远是 false, 日志报的却是
           "[train] 种子权重写入失败 ... 路径 weights/_temp_train.dat" ——
           一条把"这一支根本没接"说成"文件写不出去"的误导性诊断 (用户报障)。
           现在把"有没有接入"和"写盘成不成功"分成两件事报:
             * 没接入 (还没为它写训练分支的 agent) -> 明说"尚未接入";
             * 接入了但写盘失败 -> 保留原来那条"种子权重写入失败"。
        */
        const bool trainable = bgAgentTrainable(type);
        if (!trainable) {
            /*
               纯搜索 agent (Alpha-Beta 各等级 / MCTS) 是**预期**没有后台训练的:
               它们没有可训练权重, 落到这里不报警。
               [2026-09] 这里的判据从"枚举点名"改成 abDepthOf(type) > 0 —— 加了三档
               AB 等级之后, 再按枚举逐个点名就会漏掉新类型, 于是每次轮转都打一条
               "该 agent 的后台训练尚未接入"的假警告, 把真正的"忘了接线"淹掉。
            */
            /*
               [2026-10 第四轮] `AGENT_MIXED_POOL` 也归进"预期没有后台训练"这一支:
               它不是一个真 agent, 而是**对局时**每局抽一个真对手的开关 (它自己没有权重,
               也没有实例)。不排除它的话, 用户把下拉框选到"混合对手池"就会每轮刷一条
               "该 agent 的后台训练尚未接入"的假警告 —— 与当初给 AB 三档做的那次修正
               同一个理由 (假警告会把真正的"忘了接线"淹掉)。
            */
            if (abDepthOf(type) == 0 && type != AGENT_MCTS && type != AGENT_MIXED_POOL
                && notWiredWarned.insert(type).second) {
                /* 现在十一个 agent 里"有权重可训"的**全部**接上了, 所以这一支只有在
                   以后新增 agent 类型而忘了接线时才会响 —— 留着它就是为了那一天:
                   这条消息以前被"种子权重写入失败"顶替, 结果 EVAB 空转了很多轮而
                   没人发现。 */
                qWarning() << "[train] 该 agent 的后台训练尚未接入, 跳过本轮:"
                           << agentDisplayName(type);
            }
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }

        /* 确保主agent已创建 (可能还未首次使用) */
        bgEnsureMainAgent(type);

        /* ---- 克隆主agent权重到临时文件 ---- */
        const char *tmpWeights = tmpWeightsOf(type);
        /*
           ---- 先放掉上一轮留在内存里的那一份 (2026-10 对弈期间不落盘) ----
           一轮的往返是"写种子 -> clone 读 -> clone 写回 -> 主 agent 读", 对弈期间这四步
           都在内存里 (见 rl/weightio.hpp), 而这份字节的寿命就到"主 agent 读完"为止
           (上一轮结尾已经 drop 过一次)。这里再 drop 一次是给"上一轮被中途丢弃"那种
           情况兜底: 模式切换/暂停会让一轮在同步之前就 continue 掉, 那份内存副本就会
           一直留到下一次写同一个路径 —— 单看内存不是灾难, 但"看不见的几百 MB" 不值得留。
           在这一行之后才写种子, 所以这次 drop 不可能命中本轮要用的数据。
        */
        /* [2026-11] 四态读数之一: 过了闸门、真的要开始一轮 (上一版这一行没插进去,
           于是读数里 started 恒为 0, 而 seedOK=96 —— 读数自身也要能自洽) */
        m_bgRoundsStarted.fetch_add(1);
        RL::WeightIO::drop(tmpWeights);
        const bool seeded = bgSeedTmpWeights(type, tmpWeights);

        /*
           ---- 种子权重写不出去就**不要训这一轮** (2026-09) ----
           一轮训练是个往返: 主agent --写--> 临时文件 --读--> clone(训练) --写-->
           临时文件 --读--> 主agent。这些 save/load 原来**全部忽略返回值**, 于是第一步
           写失败时: clone 拿不到种子 ⇒ 从**它自己的随机初始化**开始训 ⇒ 把随机权重写回
           临时文件 ⇒ 再同步回主 agent。结果是"每轮把模型重置一次, 却一句报错都没有",
           表现就是"跑了很多轮完全没有效果"。
           所以这里把写失败当成硬失败: 报出来、睡 2 秒重试 (与上面"没有可训练权重"那条
           同样的节奏, 避免忙等), 绝不带着"随机权重"继续。

           注意这条消息**只**表示"写盘失败"这一个意思 —— "这一支还没接入训练" 由上面
           的 trainable 分支单独报 (以前两者共用这条消息, 于是 EVAB 那种"没写"被读成
           "写不出去", 排查方向完全错了)。
        */
        if (!seeded) {
            m_bgRoundsSeedFail.fetch_add(1);   /* [2026-11] 四态读数: 种子权重没写出去 */
            qWarning() << "[train] 种子权重写入失败, 跳过本轮训练: agent"
                       << agentDisplayName(type) << "路径" << tmpWeights;
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }
        m_bgRoundsSeedOK.fetch_add(1);         /* [2026-11] 四态读数: 种子写成功 */

        /* ---- 在独立棋盘上创建克隆agent并训练4轮 ---- */
        bool roundApplied = false;   /* 本轮成果是否真的写回并同步 (见下面各 case) */
        {
            Chess trainChess;  /* 独立训练棋盘: 从初始局面开始 */
            /*
               这一轮训练结束后的损失 (界面的"训练损失曲线")。不上报损失的 agent
               (PG/PPO/DQN+MCTS 的训练循环里没有 scalar loss) 保持 NaN -> 不上图。
            */
            float roundLoss = std::numeric_limits<float>::quiet_NaN();

            /*
               ---- 每个 case 都必须检查载入与写回的返回值 (2026-09) ----
               种子文件刚由上面写好, 所以 clone 的 loadModel **应该**成功; 若失败,
               说明架构/版本对不上 (例如改了状态编码而临时文件是旧的), 那么这一轮
               训练的就是一个"随机初始化的 clone", 它的成果绝不能写回主 agent。
               同理, 写回失败表示本轮成果没落盘, 也不该拿去同步主 agent。
            */
            BgRoundCtx roundCtx{ *this, type, trainChess, tmpWeights, roundEpisodes, roundMaxMoves,
                                 roundSims, m_dynamicReward, roundLoss, roundApplied };
            bgTrainRoundDispatch(type, roundCtx);

            if (std::isfinite(roundLoss)) {
                emit trainLossSample((double)roundLoss, agentDisplayName(type),
                                     m_trainSampleNo.fetch_add(1) + 1);
            }
        }

        /*
           ---- 训练好的权重同步回主agent ----
           只有 roundApplied (载入成功 && 写回成功) 才同步。否则主 agent 会去读一个
           没被更新过、甚至可能不存在的临时文件 —— 而它的 loadModel 一旦静默失败,
           主 agent 就还是旧权重, 界面上却看不出任何异常。
        */
        if (!roundApplied) {
            m_bgRoundsNotWired.fetch_add(1);   /* [2026-11] 四态读数: 本轮没产出可写回的权重 */
            std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        m_bgRoundsApplied.fetch_add(1);        /* [2026-11] 四态读数: 本轮真的训练并写回了 */
        /*
           ---- 第二轮暂停检查 (P0-b): **在锁内**判, 就在写主 agent 之前 ----
           这一轮可能是在"暂停请求到达之前"就已经开跑的在飞轮次, 所以必须再确认一次。
           顺序很关键: **先拿 m_agentMutex, 再读 m_bgPaused**。反过来 (先读再抢锁) 会留下
           一个窗口 —— pauseBackgroundTraining 在那个窗口里拿到锁并返回 (它以为已经没人在
           写了), 而我们随后拿到锁把权重写了进去, 于是"冻结"是假的。
           拿到锁之后读到的 paused 一定是最新的: pause 置位在前、抢锁在后。
           丢弃这一轮是"浪费一点算力", 写进去则是"评估结论被悄悄污染"。
        */
        if (!bgSyncBackToMain(type, tmpWeights)) {
            continue;   /* 第二轮暂停检查拦下的: 本轮成果丢弃 (lock_guard 已析构) */
        }

        /*
           ---- 一轮结束 ⇒ 放掉内存里的那一份临时权重 (2026-10 对弈期间不落盘) ----
           对弈期间这条往返全在内存里 (见 rl/weightio.hpp), 而它的字节可能与整个网络
           同量级 (稀疏 MoE 那几支是 3 x 146 MB)。**在这里 drop** 而不是等改道关闭:
           改道可能整场对弈都开着, 放着不管就是"每一支都留一份在内存里"。
           位置必须在**同步回主 agent 之后**: 上面那个 switch 用的还是这份字节。
           另外每轮开头也会 drop 一次 (见那段注释): 万一某一轮在中途被丢弃 (模式切换 /
           暂停), 那份内存副本就不会留到下一轮才放掉。
        */
        /* [2026-11] 四态读数之一: 过了闸门、真的要开始一轮 (上一版这一行没插进去,
           于是读数里 started 恒为 0, 而 seedOK=96 —— 读数自身也要能自洽) */
        m_bgRoundsStarted.fetch_add(1);
        RL::WeightIO::drop(tmpWeights);
    }
}

