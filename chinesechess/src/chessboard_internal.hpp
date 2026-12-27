#ifndef CHESSBOARD_INTERNAL_HPP
#define CHESSBOARD_INTERNAL_HPP

/*
 * ============================================================================
 *  chessboard_internal.hpp —— `ChessBoard` 的**拆分内部头**（2026-11 结构优化）
 * ============================================================================
 *
 * 为什么要有它:
 *   `src/chessboard.cpp` 曾经是 10639 行的单文件 (全仓唯一超 1 万行的文件), 里面有
 *   大量**文件级**符号 (`static` 常量 / `static` 帮助函数 / 匿名 namespace / 模板)。
 *   一旦按功能把实现拆成多个 .cpp, 那些"只有本 TU 可见"的东西就必须有地方声明 ——
 *   这个头就是那个地方。它们**不是公开 API**: 只有 `src/chessboard_*.cpp` 才该包含本头
 *   (公众面仍然只有 `chessboard.h`)。
 *
 * ⚠ **三条纪律** (踩过才知道疼, 见 chinesechess/docs/code_structure_optimization_plan_2026_11.md §3.2):
 *   1. **本头只放"跨 TU 必需"的东西**, 不放实现细节:
 *        · 常量 / 小工具函数 → `inline` (每个 TU 自带一份, 无 ODR 问题);
 *        · 模板 → 定义必须在这里 (放 .cpp 里会在别的 TU 链接期炸成 LNK2019);
 *        · 大函数 → **只放声明**, 定义留在它原来的 TU (去掉 `static`, 换外部链接);
 *        · 不要 include 重头 (rl/ppo.h / sparse_moe.hpp 等): 用前向声明。
 *   2. **函数声明下面必须写清"定义在哪个 TU + 已知调用方"** —— 这是给以后的人 / agent
 *      看的索引: 匿名 namespace 拆掉之后, "改这个函数会波及谁"不再能靠"都在一个文件里"
 *      看出来, 只能靠这张表 + grep。
 *   3. **不变量**: 往本头里加东西时, 先问"能不能不放这里" (放进某个 TU 的匿名 namespace
 *      更好)。本头越长, 每次改它的重编放大越大。
 *
 * ---- 符号归属表 (本头有什么 / 定义落在哪个 TU) -------------------------------
 *   [本头内联]  kPi / shortElapsed / dbgEnabled / dbgTid / dbgNowMs / dbgPrint /
 *               dbgLog / dbgWait                 —— 纯帮助函数, 每个 TU 自带一份
 *               (全部从 chessboard.cpp 的匿名 namespace 原样搬来)
 *   [本头常量]  预算镜像   AB_* / MCTS_SIMS / EVAB_* / *_SIMS / DQNAB_NODES
 *               训练出厂   BG_TRAIN_*            (分组与顺序要求见它自己那一段)
 *               临时前缀   TMP_WEIGHTS_*         (17 个, 按 agent 家族分, 含构建变体守卫)
 *               口径旋钮   SACAZ_MOE_* / PPO_MOE_* / PPOMCTS_BACKBONE / SACAZ_HIDDEN
 *   [本头模板]  applyRewardMethod / applyPpoBalance / applyLossFreeBias / applyMlpGate
 *               定义必须留在头: 三个构造 TU (agentfactory / agentprofile / bgtrain)
 *               都要实例化, 模板定义放进 .cpp 会在另外两个 TU 链接期炸成 LNK2019
 *   [只放声明]  -> chessboard_agentmeta.cpp     agentDisplayName /
 *                                               agentHasLearningRewardTable
 *               -> chessboard_agentfactory.cpp  weightFilesOf / createSACAZ* /
 *                                               sacazTrainSims / kWeightAgents
 *               -> chessboard_agentprofile.cpp  makePpomcts* / applyPpomctsPosMode /
 *                                               applyCotProfile / applyGreedyKillProfile /
 *                                               applyPgTruncationReward / tmpWeightsOf
 *               -> chessboard_lifecycle.cpp     mixedOpponentRoundLine
 *               -> chessboard_bgtrain.cpp       trainSACRound (模板; 只有那一个 TU 用,
 *                                               2026-11 已按纪律 #1/#3 下移到它的匿名
 *                                               namespace, 本头只留这条指针)
 *   ⚠ 决策链的 bgThink_* / bgDecide_* 声明在 **chessboard.h**, 不在本头。
 * ---------------------------------------------------------------------------
 */

#include <QString>

#include <chrono>
#include <cmath>    /* kPi 的取值来源 */
#include <cstdarg>
#include <cstdio>
#include <functional>
#include <thread>

#include "chessboard.h"   /* ChessBoard::AgentType —— 下面几个帮助函数的签名要用 */
#include "agentbudget.h"  /* AgentBudget::k* —— 下面那张预算常量表逐个引用它 (单一来源) */

/*
   ---- agent 元数据表 (定义在 chessboard_agentmeta.cpp) ----
   ⚠ 这两个原来是 chessboard.cpp 匿名 namespace 里的函数, 拆分前那个文件里就有 53 处
     调用 (`agentDisplayName` 一个占 53 处); 拆 TU 之后 `agentDisplayName` 分布在 10 个
     TU 里。它们必须是外部链接, 声明放这里, 定义统一落在 `chessboard_agentmeta.cpp`
     —— 改它们之前先看那张代理表。
   ⚠ `agentCanExplore` **已在本轮收回成 chessboard_agentmeta.cpp 的 TU 内部符号**
     (它本来就只有一个 TU 用), 所以不在这里声明 —— 这是本头纪律 #1 的应用, 不是遗漏。
*/
QString agentDisplayName(ChessBoard::AgentType type);
bool agentHasLearningRewardTable(ChessBoard::AgentType type);

/*
   ---- 某个 agent 的**权重文件名家族** (定义在 chessboard_agentfactory.cpp) ----
   返回 前缀 / 前缀_actor / 前缀_critic / 前缀_q1 / 前缀_q2 … 里实际存在的那些
   (见实现处的注释: 它是"载入 / 存盘 / 自检面板"三处共用的唯一来源)。
   原来是文件作用域的 `static`; 现在外部链接 + 声明放这里 —— **定义一个字没动**。
   调用方: 6 个 chessboard_* TU + 5 个 agent 类自己 (dqnabagent / sacazagent /
   sacazlegacyagent / sacazmoemlpagent / sacazmoetbagent)。
*/
std::vector<std::string> weightFilesOf(ChessBoard::AgentType type);

/* 圆周率: 原来在 chessboard.cpp 的匿名 namespace 里, 只有渲染那几处用 */
inline constexpr double kPi = 3.14159265358979323846;

/*
   ---- 后台训练与口径的结构常量 (逐字从 chessboard.cpp 搬来) ----
   `PPOMCTS_BACKBONE` 是 `static const` (不是 constexpr) —— 类型来自 rl/ppo.h,
   而那个头经 ppomcts_agent.h 已经进来了, 所以这里不需要额外 include。
*/
static constexpr int BG_TRAIN_EVAB_PLAY_DEPTH = 3;
static constexpr int BG_TRAIN_EVAB_LABEL_DEPTH = 4;
static const RL::PPO::Backbone PPOMCTS_BACKBONE = RL::PPO::Backbone::SeqExperts;
static constexpr float SACAZ_MOE_AUX = 0.1f;

static constexpr bool  SACAZ_MOE_LOSSFREE = true;
static constexpr float SACAZ_MOE_LOSSFREE_RATE = 0.01f;
static constexpr int SACAZ_MOE_MLP_GATE_HIDDEN = 0;

/* PPO 的 MoE 均衡/门控接线常量 (applyPpoBalance 的模板体要用 ⇒ 必须在它之前) */
static constexpr bool  PPO_MOE_LOSSFREE = true;
static constexpr float PPO_MOE_LOSSFREE_RATE = 0.01f;
static constexpr int   PPO_MOE_MLP_GATE_HIDDEN = 0;

/*
   ================================================================
   [2026-11] PPO 回放池的**界面口径** (D4/D7/D6/D8 的落点)
   ================================================================
   为什么放在界面层而不是类默认值: 本工程的纪律是"类默认 = 逐位不变"
   （test/bench/历史读数都靠它可比）。界面这一层才是"我们决定实际怎么跑"的地方 ——
   与 `PPO_MOE_LOSSFREE`（类默认 false、界面开 true）同一条纪律。

   * **D4 `PPO_POOL_AUTO`**: 池容量按"复用窗口"对齐
     `capacity = clamp(reuseTarget × 128 × 16, 240, 20000)`。
     实测（`train_ppo --pool-auto=1`）: 容量 20000 → **2048**、state 内存 ≈130 MB → **13 MB**，
     而训练读数**逐位相同**（R=1.07、探针 |ΔV|=0.209312）。界面同时最多 10 个 PPO 实例
     ⇒ 这条省的是**百 MB 级常驻内存**，不是"提效率"。因为界面在线路径每手只入池 1 条，
     2048 条 ≈ 30 局以上的在线样本，远不会触顶。
   * **D7 `PPO_REUSE_CAP`**: 每样本抽取上限。界面在线路径的 R 是 **~128**（每手 1 条样本、
     每局多次批学习），而池可能只有几十条 ⇒ "同一条被学上百次"就是小池过拟合。
     cap=8 的含义: 正常池（≥ 128/8 = 16 条）**根本不会触发**；只有池小到"每条都要被看
     >8 次"时才封顶 —— 这正是它要防的那个场景。**可达性边界**: `cap ≥ draws/池大小`
     才可能被真正守住，否则抽样器按设计退回无约束（见 rl/ppo.h 的 pickReplayIndex）。
   * **D6 `PPO_INFO_WEIGHT`**: 信息量加权抽样。**界面默认 0（关）** —— 它换的是抽样分布，
     而 2400 局 round-robin 给出的是"无可测棋力差异"（Elo ±21 全重叠）。等有更好的裁决力再谈。
   * **D8 `PPO_SAMPLE_BANK`**: 样本库落盘（空 = 关）。界面里它会引入"每轮写盘"的新 I/O 面，
     且文件格式的口径指纹只覆盖训练口径 —— 默认关，留一个常量当开关。
   ================================================================
 */
static constexpr bool  PPO_POOL_AUTO = true;
static constexpr int   PPO_REUSE_CAP = 8;
static constexpr float PPO_INFO_WEIGHT = 0.0f;
static constexpr const char *PPO_SAMPLE_BANK = "";

/*
   ================================================================
   [2026-12] PPO **在线路径** (GUI 每手 exploreAndTrain -> learnSelfPlay) 的两个口径
   ================================================================
   为什么这一层必须有一个开关: 界面默认的"探索+预训练"让 agent **每一手**都做一次
   优化器更新, 而优化器 (RMSProp 逐坐标归一 + clipGrad 逐张量单位化) 的每步位移
   恒等于 ~lr ⇒ "每手一步" = 每手一次固定尺寸的随机游走。后果实测 (`probe_online_ab`,
   起点 = `weights/ppomcts_mlp_agent.dat`, 4 局 GUI 口径训练 + 对自身起点的 16 局配对):

     臂                         得分率      终局材料差        先验top1(0.266→)  V 标准差(0.022→)
     A 默认 (无加权, 每手一步)  40.6%     -0.24 ± 0.29          0.201            0.0043  ← 塌平
     B 回报加权 (advantagePolicy) 50.0%   **+0.47 ± 0.17**     0.152            0.0087
     C 每 8 手一步 (accum=8)    43.8%     -0.09 ± 0.32          0.157            0.0225

   ⇒ 默认口径**把 agent 训弱了** (得分率 < 50%、材料净亏、critic 输出标准差塌到 0.004),
      这就是"越训越差"的直接读数; 回报加权把材料差拉正 (CI 不含 0)。
   ⚠ 分辨率: 每臂只有 16 局 ⇒ 只够判大效应。≥100 局 / 3 seeds 的确认仍是必要的
     ("通过"之前不要把这条当棋力结论; 见 chinesechess/docs/ppo_optimization_2026_09.md 的方法学一节)。

   * **`PPO_ONLINE_ADVANTAGE`**: 策略梯度按该步折现回报加权 (REINFORCE)。
     数学上这是"回报第一次进 actor 梯度"; 关掉 = 类默认 (逐位同改动前)。
   * **`PPO_ONLINE_ACCUM`**: 每 K 手才更新一次优化器 (梯度逐手累积)。K=1 = 逐位同改动前;
     实测 K=8 保住了 critic 的 V 标准差 (0.0225), 但材料差仍略负 ⇒ **保持 1, 只留作
     A/B 旋钮** (工具: `probe_online_ab --accum=8`)。
   ================================================================
 */
static constexpr bool PPO_ONLINE_ADVANTAGE = true;
static constexpr int  PPO_ONLINE_ACCUM = 1;

/*
   ---- 调试打印 (CHESS_DEBUG_LOCKS=1 打开; 默认关闭) ----
   这几个原来是 chessboard.cpp 里的**嵌套匿名 namespace**, 逐字搬到这里只为让
   拆分后的每个 TU 都能用 (决策链 / 渲染 / 训练都会打这几行)。
   为什么 inline 而不是 static: 头文件里的 static 函数会让每个 TU 各有一份拷贝,
   链接器不会合并 —— 而它们是纯函数, 一份就够。
*/
inline bool dbgEnabled()
{
    static const bool on = (qEnvironmentVariableIntValue("CHESS_DEBUG_LOCKS") != 0);
    return on;
}
inline long long dbgTid()
{
    return (long long)std::hash<std::thread::id>()(std::this_thread::get_id());
}
inline double dbgNowMs()
{
    using namespace std::chrono;
    return (double)duration_cast<microseconds>(
               steady_clock::now().time_since_epoch()).count() / 1000.0;
}
/*
   直接 printf 到 **stderr** (用户口径: "直接printf")。

   为什么是 stderr 而不是 stdout, 为什么不用 qInfo:
     * 本程序是 **Console 子系统** (PE Subsystem=3, 实测), 所以两个流都有去处;
       但 **stdout 是带缓冲的** —— 重定向到文件时整块才 flush, 排查卡死时
       "日志里什么都没有"就是这么来的 (本仓库已经吃过一次这个亏)。stderr 不带缓冲,
       卡死/崩溃时最后几行一定已经在终端上。
     * `qInfo()` 在 MSVC 构建下走 Qt 的消息处理器, 默认送给 `OutputDebugString`,
       只有挂调试器才看得到 —— 用户在 cmd 里跑却"一行日志都没有", 就是因为它。
   主程序另外装了一个 Qt 消息处理器把这些转发到文件 (见 main.cpp), 但诊断路径
   这里是**直连 printf**, 不再经过 Qt。
*/
inline void dbgPrint(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}
inline void dbgLog(const QString &what)
{
    if (!dbgEnabled()) { return; }
    dbgPrint("[dbg] %s (tid=%lld)", what.toUtf8().constData(), dbgTid());
}
inline void dbgWait(const QString &what, double ms)
{
    if (!dbgEnabled()) { return; }
    dbgPrint("[dbg] %s -- waited %lld ms (tid=%lld)",
             what.toUtf8().constData(), (long long)ms, dbgTid());
}

/* 状态条上的短耗时: "3.24s" / "1:05" */
inline QString shortElapsed(long long ms){
    if (ms < 0) {
        ms = 0;
    }
    const long long totalSec = ms / 1000;
    const int centi = static_cast<int>((ms % 1000) / 10);
    if (totalSec >= 60) {
        return QStringLiteral("%1:%2").arg(totalSec / 60).arg(totalSec % 60, 2, 10, QChar('0'));
    }
    return QStringLiteral("%1.%2s").arg(totalSec).arg(centi, 2, 10, QChar('0'));
}

/*
   ---- 预算常量 (agent 元数据与后台训练共用) ----
   逐字从 chessboard.cpp 搬来: 它们原来是文件作用域常量, 拆 TU 后必须共享。
   `static constexpr` 在头里 = 每个 TU 各一份 + 内部链接 ⇒ 无 ODR 问题,
   而且文本一位没改 (连行尾注释一起), 所以"只搬家"可以 diff 自证。
   ⚠ 这些数字是**预算口径** (每步多少模拟/多深): 改它们等于改所有读数,
     必须重跑 test_match 与对应 bench (见 chinesechess/docs/ 里各轮的实测表)。
*/
static constexpr int AB_DEPTH = AgentBudget::kAbDepth;            /* Alpha-Beta 搜索深度 */
static constexpr int AB_L1_DEPTH = AgentBudget::kAbL1Depth;
static constexpr int AB_L2_DEPTH = AgentBudget::kAbL2Depth;
static constexpr int AB_L3_DEPTH = AgentBudget::kAbL3Depth;
static constexpr int MCTS_SIMS = AgentBudget::kMctsSims;         /* MCTS 模拟次数 */

/*
   ---- 后台训练的出厂口径 (跨 TU: 构造函数与后台训练都要用) ----
   ⚠ 顺序要求: BG_TRAIN_SACAZ_SIMS 引用 BG_TRAIN_SIMS, 所以后者必须先出现。
   `static constexpr` 保持原样 (每个 TU 一份, 内部链接, 无 ODR 问题)。
*/
static constexpr int BG_TRAIN_SIMS = 400;     /* MCTS 类 agent 每步的模拟次数 (须远大于分支数) */
static constexpr int BG_TRAIN_EPISODES = 1;   /* 每轮训练局数 */
static constexpr int BG_TRAIN_MAX_MOVES = 60; /* 每局步数上限 (必须 > 32, 见上) */
static constexpr bool BG_TRAIN_MIXED_OPPONENTS = true;
static constexpr float BG_TRAIN_MCTS_SHARE = 0.5f;            /* 用户口径: MCTS 占一半 */
static constexpr int BG_TRAIN_OPPONENT_MCTS_SIMS = MCTS_SIMS; /* = 800, 与界面 MCTS agent 同预算 */
static constexpr int BG_TRAIN_OPPONENT_AB_DEPTH = 4;          /* AB-L1..L4 平分剩下的一半 */
static constexpr int BG_TRAIN_SACAZ_SIMS = BG_TRAIN_SIMS;
static constexpr int BG_TRAIN_SACAZ_MOE_SIMS = 64;

/*
   ---- 后台训练的**临时权重前缀** (逐字从 chessboard_agentprofile.cpp 搬来) ----
   跨 TU: tmpWeightsOf (agentprofile) / verifyTransientWeightPathsOnce (weightio) /
   后台训练的 seed 与 drop (bgtrain) 三处都要用。
   ⚠ 那些 `#if defined(...EXPERT_SEQ)` 守卫是**构建变体**的分界, 逐字保留。
*/
/*
 * 后台训练用的**临时权重路径** (前缀; 单文件 agent 就是文件本身)。
 *
 * 为什么每个多文件家族要给**不同的**前缀: 它们写出的文件名是
 *   PPO+MCTS      -> <prefix>_actor / <prefix>_critic
 *   PPO+MCTS-MLP  -> <prefix>_actor / <prefix>_critic   (与上一行**同名**, 所以前缀必须不同)
 *   SAC+AZ        -> <prefix>_actor / _q1 / _q2
 *   SAC+AZ-MoE    -> <prefix>_actor / _q1 / _q2
 *   DQN+AB        -> <prefix>_trunk / _v / _a
 * 而 `TMP_WEIGHTS` ("weights/_temp_train.dat") 是共用前缀 —— 于是 PPO 的 `_actor`
 * 与 SAC+AZ 的 `_actor` **同名**。虽然结构指纹会让误读当场失败 (不会静默串权重),
 * 但那是"靠断言兜住的设计", 不值得留着; 同一时刻只有一支在跑, 用不同前缀最省事,
 * 也免得把上一支的残留文件读进来。
 */
static const char *TMP_WEIGHTS       = "weights/_temp_train.dat";        /* 单文件 + PPO(TB) */
static const char *TMP_WEIGHTS_PPOMCTS_MLP = "weights/_temp_train_ppomcts_mlp";
/*
   [2026-10 第三轮] conv2d+ResNet 专家骨干那一支 (AGENT_PPOMCTS_CONV) 的临时前缀。
   **必须独立**: PPO 这三支写出的文件名是同一对 `<prefix>_actor` / `<prefix>_critic`,
   共用前缀 = 上一轮留下的那一份会被本轮 loadModel 读到 (结构指纹会当场拒绝, 但"靠断言
   兜住的设计"不值得留 —— 见上面那段说明)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_CONV = "weights/_temp_train_ppomcts_conv";
/*
   [2026-10 第五轮] 新骨干 (AGENT_PPOMCTS_SEQMLP: seq 提特征 + 摘要适配 + MLP 专家)
   的临时前缀。**必须独立**: 它写出的同样是 `<prefix>_actor` / `<prefix>_critic`,
   与另外两支 PPO 同名 —— 共用前缀就是让上一轮残留进本轮 (结构指纹会拒, 但按本工程
   的纪律, "靠断言兜住"不如从命名上分开)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_SEQMLP = "weights/_temp_train_ppomcts_seqmlp";
/*
   [2026-10 第五轮] token 级 MoE 那一支 (AGENT_PPOMCTS_TOKMOE) 的临时前缀。
   同样**必须独立**: 它的权重文件里多出每层 block 的 `#TOKMOE:...` 标记行,
   与 seq / seqmlp 互不通用 (结构指纹 + 参数量 + 写序都不同)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_TOKMOE = "weights/_temp_train_ppomcts_tokmoe";
/*
   [2026-10 第五轮 · 下一步实验] 无路由对照臂 (AGENT_PPOMCTS_SEQPLAIN) 的临时前缀。
   同样**必须独立**: 它与 seq 那一支的参数量/定位都不同 (727,735 vs 1,009,772),
   共用前缀会让上一轮的残留被本轮读到 (结构指纹会拒, 但按纪律从命名上分开)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_SEQPLAIN = "weights/_temp_train_ppomcts_seqplain";
/*
   [2026-12] 循环深度那一支 (AGENT_PPOMCTS_SEQLOOP) 的临时前缀。
   同样**必须独立**: 它的参数量 (actor 约 842,860) 与 seq (1,009,772) / seqplain (727,735)
   都不同, 共用前缀会让上一轮的残留被本轮读到 (结构指纹会拒, 但按纪律从命名上分开);
   而且权重里有 `#LOOP:2` 标记 —— 与没有标记的任何一支互不通用。
*/
static const char *TMP_WEIGHTS_PPOMCTS_SEQLOOP = "weights/_temp_train_ppomcts_seqloop";
/*
   [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 (AGENT_PPOMCTS_CONV_MOE_COT) 的临时前缀。
   同样**必须独立**: 它写出的也是 `<prefix>_actor` / `<prefix>_critic`, 与 AGENT_PPOMCTS_CONV
   的临时前缀 (`weights/_temp_train_ppomcts_conv`) 只差一个名字 —— 共用就会把"另一支跑剩的
   那一轮"当成本轮的起点读到 (结构指纹相同 ⇒ 守卫拦不住, 这正是最坏的那种静默)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_CONV_MOE_COT = "weights/_temp_train_ppomcts_conv_moe_cot";
/*
   [2026-11 O17] actor/critic **共享 trunk** 那一支 (AGENT_PPOMCTS_TOKMOE_SHARED) 的临时前缀。
   必须独立, 而且理由比上面几支更强: 它的权重**文件布局**就不同 ——
   `_actor` = [骨干|策略头], `_critic` = **[价值头]** (不含骨干)。
   与 tok-moe 的前缀共用会让"上一轮的残留被本轮读到", 而两边的元素总数不同,
   载入会失败 (结构指纹会拒, 但按纪律从命名上就分开)。
*/
static const char *TMP_WEIGHTS_PPOMCTS_TOKMOE_SHARED =
    "weights/_temp_train_ppomcts_tokmoe_shared";
/* [2026-11] MLP 专家 + 第一档思维链 的临时前缀。结构同 mlp 那一支, 但**口径不同**
   (开着档位), 必须分开, 否则两轮训练会互相覆盖到对方的前缀上。 */
static const char *TMP_WEIGHTS_PPOMCTS_MLP_COT = "weights/_temp_train_ppomcts_mlp_cot";
/* [2026-11] MLP 专家 + 贪婪杀敌 的临时前缀。**结构与 mlp 那一支逐位相同** (同一个骨干、
   同样两个文件、同样参数量) ⇒ 参数守卫挡不住交叉载入, 前缀是唯一的分界线。共用前缀的
   后果是"两支轮流把对方的权重读成自己的种子", 而且**不会报错** (结构完全对得上)。 */
static const char *TMP_WEIGHTS_PPOMCTS_MLP_KILL = "weights/_temp_train_ppomcts_mlp_kill";
/* [2026-11] token-MoE + 贪婪杀敌 的临时前缀。结构与基座**逐位相同** (同骨干、同两文件),
   参数守卫挡不住交叉载入 ⇒ 前缀是唯一分界线。 */
static const char *TMP_WEIGHTS_PPOMCTS_TOKMOE_KILL = "weights/_temp_train_ppomcts_tokmoe_kill";
static const char *TMP_WEIGHTS_SACAZ = "weights/_temp_train_sacaz";
/*
   [2026-09 dev-sacmoetb] AGENT_SACAZ_MOE 改成共享骨干口径 ⇒ 临时文件前缀也跟着换。
   不换的后果与正式前缀那条一样 (共享口径写 _trunk/_actorhead/..., 独立口径写
   _actor/_q1/_q2): 上一次会话留下的 _actor/_q1/_q2 会被新一轮的 loadModel 找不到
   _trunk 而失败 —— 或者在有人补了回退之后被**静默当成共享骨干**读进来。

   [2026-10-15] 本轮 SACAZ_MOE 的专家换成序列 Transformer (`SACAZ_MOE_EXPERT_SEQ=1`,
   表示同时切到 19×90) ⇒ 临时前缀也必须跟着分: 后台训练的临时文件是"带结构指纹的
   权重容器", 与正式前缀同一条纪律 —— 两种构建共用同一个临时文件, 就会把 TB 结构的
   权重留给 seq 结构那一轮去读 (参数量守卫会拒, 但那是"训练中途莫名失败"的形状)。
*/
#if defined(SACAZ_MOE_EXPERT_SEQ) && SACAZ_MOE_EXPERT_SEQ
static const char *TMP_WEIGHTS_SACAZ_MOE = "weights/_temp_train_sacaz_moe_seq_shared";
#else
static const char *TMP_WEIGHTS_SACAZ_MOE = "weights/_temp_train_sacaz_moe_shared";
#endif
/* [2026-09 独立类] MoE+MLP 那一支的临时前缀: **必须独立** (与另外几支共用会让后台训练互相覆盖) */
static const char *TMP_WEIGHTS_SACAZ_MOE_MLP = "weights/_temp_train_sacaz_moe_mlp_shared";
/*
   行为还原版 SAC (AGENT_SACAZ_OLD = 独立类 SACAZLegacyAgent) 的临时前缀。
   **必须有独立前缀**: 与 AGENT_SACAZ 共用会让两个 agent 的后台训练互相覆盖权重
   (两者的训练口径不同, 覆盖之后是"棋力对不上训练量"这种没法归因的现象)。
*/
static const char *TMP_WEIGHTS_SACAZ_OLD = "weights/_temp_train_sacaz_old";
/*
   还原版的**专家骨干**那一支 (AGENT_SACAZ_OLD_MOE) 的临时前缀。
   同样必须独立: 它与 AGENT_SACAZ_OLD 是"同一个类、不同骨干", 参数量差不多但结构不同 ——
   共用前缀至少会让"这个临时文件是哪一支的"变成只能靠猜。

   [2026-10-15] 本轮这一支的专家换成序列 Transformer
   (`SACAZ_LEGACY_MOE_EXPERT_SEQ=1`, 表示同时切到 19×90) ⇒ 临时前缀再分一份:
   与上面 TMP_WEIGHTS_SACAZ_MOE 同一条理由 (两种构建的权重结构不同, 不能互相覆盖)。
*/
#if defined(SACAZ_LEGACY_MOE_EXPERT_SEQ) && SACAZ_LEGACY_MOE_EXPERT_SEQ
static const char *TMP_WEIGHTS_SACAZ_OLD_MOE = "weights/_temp_train_sacaz_old_moe_seq";
#else
static const char *TMP_WEIGHTS_SACAZ_OLD_MOE = "weights/_temp_train_sacaz_old_moe";
#endif
#if defined(DQNAB_MOE_EXPERT_SEQ) && DQNAB_MOE_EXPERT_SEQ
/* [2026-10-15] 专家换成序列 Transformer ⇒ 独立的临时前缀 (结构不同, 不能与 TB 那一份互覆盖) */
static const char *TMP_WEIGHTS_DQNAB = "weights/_temp_train_dqnab_seq";
#else
static const char *TMP_WEIGHTS_DQNAB = "weights/_temp_train_dqnab";
#endif
/*
   [2026-09 dev-dqnmcts-moetb] DQN+MCTS (MoE+TB 专家) 那一支的临时前缀。
   **必须独立**: 它写出的文件名是 `<prefix>_trunk` / `<prefix>_q`, 而 DQN+AB 写的是
   `<prefix>_trunk` / `_v` / `_a` —— `_trunk` **同名**。共用前缀就是"两支持续互相
   覆盖主干" (同一时刻只有一支在跑, 但上一轮的残留会让本轮 loadModel 读到别的结构),
   与上面 PPO/SAC 那几段是同一条理由。
*/
#if defined(DQNMCTS_MOE_EXPERT_SEQ) && DQNMCTS_MOE_EXPERT_SEQ
/* [2026-10-15] 专家换成序列 Transformer + 表示切到 19×90 ⇒ 独立的临时前缀 */
static const char *TMP_WEIGHTS_DQNMCTS_MOE = "weights/_temp_train_dqnmcts_moe_seq";
#else
static const char *TMP_WEIGHTS_DQNMCTS_MOE = "weights/_temp_train_dqnmcts_moe";
#endif
static constexpr int PPO_SIMS = AgentBudget::kPpoSims;         /* PPO+MCTS 每次决策的模拟次数 */
static constexpr int PPO_MLP_SIMS = PPO_SIMS; /* = PPO_SIMS (两支刻意对齐) */
static constexpr int PPO_TOKMOE_SIMS = AgentBudget::kPpoTokMoeSims;
/* [2026-12-26] token-MoE 家族 CoT 完整档 (复核 + 候选带) 的主搜索预算: 总模拟仍 ≈1750 */
static constexpr int PPO_TOKMOE_FULL_TIER_SIMS = AgentBudget::kPpoTokMoeFullTierSims;
static constexpr int PPO_TOKMOE_SHARED_SIMS = AgentBudget::kPpoTokMoeSharedSims;
static constexpr int PPO_MLP_KILL_SIMS = PPO_MLP_SIMS;
static constexpr int PPO_TOKMOE_KILL_SIMS = PPO_TOKMOE_SIMS;
static constexpr int DQNMCTS_ITERATIONS = AgentBudget::kDqnmctsSims;/* DQN+MCTS 每次决策的迭代次数 */
static constexpr int DQNMCTS_MOE_SIMS = AgentBudget::kDqnmctsMoeSims;
static constexpr int SACAZ_SIMS = AgentBudget::kSacazSims;
static constexpr int SACAZ_MOE_SIMS = AgentBudget::kSacazMoeSims;
static constexpr int SACAZ_MOE_MLP_SIMS = AgentBudget::kSacazMoeMlpSims;
static constexpr int DQNAB_NODES = AgentBudget::kDqnabNodes;

/*
   ---- 奖励口径的**唯一一处写法** (模板 ⇒ 定义必须在头里, 见 §3.2) ----
   原来是 chessboard.cpp 的 `template <class A> static void applyRewardMethod`。
   拆 TU 之后 agentfactory / gameflow / bgtrain 都要用 ⇒ 定义搬到这里, 只把
   `static` 换成 `inline` (调用点实测: agentfactory 3 处 / gameflow 4 处 / bgtrain 1 处)。
*/
/*
 * ================================================================
 *  applyRewardMethod —— "用哪一套奖励"的唯一一处写法
 * ================================================================
 *  用户口径: **保留旧的奖励方法**, 新的那一套只在显式打开时生效。
 *
 *  这个模板对**任何**带那四个旋钮的 SAC 类都成立（三个当前口径的类同名同义）:
 *    * `dynamic = false` -> `rewardShape = 0` = 旧奖励（材质 ×0.1 + 每步代价 + 终局 ±1）。
 *      这一支的代码一个字没动, 历史读数与它逐位对得上。
 *    * `dynamic = true`  -> `rewardShape = 3` + 出厂参数（三因子等权 / 0.5 / 0.5）。
 *
 *  三个按钮/克隆点都调它: 两个构造工厂、后台训练的 clone。
 *  写在同一处是刻意的 —— 三份实现各自手抄一遍, 迟早有一支漏掉,
 *  而"漏掉"的表现只是"这一支还在用旧奖励", 面板上完全看不出来。
 * ================================================================
 */
template <class A>
inline void applyRewardMethod(A &a, bool dynamic)
{
    a.rewardShape = dynamic ? 3 : 0;
    a.mateScoreMode = 0;                 /* 0 = 数量+价值+优势 三因子等权 (出厂口径) */
    a.matRewardBoost = 0.5f;             /* 均势满盘时材质 ×1.5, 永不归零 */
    a.mateRewardBoost = 0.5f;            /* 残局/大势已定时终局 ×1.5, 永不归零 */
}

/*
   ---- agent 工厂与口径接线 (只放声明; 定义在 chessboard_agentfactory.cpp) ----
   为什么要跨 TU: 决策链 (chessboard_think.cpp) 要按类型 new 出对应类, 并套上
   同一套"均衡/档位/杀敌"口径接线。**它们是这一套接线的唯一写法** (见定义处每个
   @note: 手抄一遍就会有一支漏掉, 而漏掉的表现只是"那一支还在用旧口径",
   面板上看不出来)。改签名 = 改所有构造点, 见调用方: think 链 / agentinstance /
   bgtrain / startupLoad。
   [P4 已完成] 它们的**定义**已随拆分搬进 chessboard_agentfactory.cpp (createSACAZ* /
   weightFilesOf / sacazTrainSims / kWeightAgents), `makePpomcts*` 与 `apply*Profile`
   一族定义在 chessboard_agentprofile.cpp —— 声明留在这里, 与本头上面那张归属表一致。
*/
PPOMCTSAgent *makePpomctsAgent(Chess &env);
PPOMCTSAgent *makePpomctsConvAgent(Chess &env);
PPOMCTSAgent *makePpomctsSeqMlpAgent(Chess &env);
PPOMCTSAgent *makePpomctsTokMoeAgent(Chess &env);
PPOMCTSAgent *makePpomctsSeqPlainAgent(Chess &env);
/* [2026-12] 循环深度 (1 块 × loopK, 权重共享; A2 臂) —— 见 chessboard_agentprofile.cpp */
PPOMCTSAgent *makePpomctsSeqLoopAgent(Chess &env);
/* [2026-12-18] MoE conv2d+ResNet 专家 + 思维链 (AGENT_PPOMCTS_CONV_MOE_COT) */
PPOMCTSAgent *makePpomctsConvMoeCotAgent(Chess &env);
PPOMCTSAgent *makePpomctsMlpCotAgent(Chess &env);
PPOMCTSAgent *makePpomctsMlpKillAgent(Chess &env);
PPOMCTSAgent *makePpomctsTokMoeKillAgent(Chess &env);
PPOMCTSAgent *makePpomctsTokMoeSharedAgent(Chess &env);
PPOMCTSAgent *makePpomctsVariant(Chess &env, ChessBoard::AgentType type);
void applyPpomctsPosMode(PPOMCTSAgent &ag);
/*
 * [2026-12-25] **界面"叶子/探索口径"的唯一实现** (b=1.0 / K=2.0 / c_puct=0.7 /
 * evaluatePositional; 三个 CHESS_PPO_HAND_* / CHESS_PPO_CPUCT 环境变量覆盖照旧生效)。
 * 定义在 chessboard_agentprofile.cpp。`verbose=true` = 决策路径 (照旧打印那两行),
 * `verbose=false` = 后台训练 clone (不重复打印)。
 * ⚠ 为什么要有它: 这套口径原来只写在 `makePpomctsVariant` 里 ⇒ 只作用在**决策实例**上,
 *   而**训练 clone** 是另建的实例 (停在类默认 b=0 critic 叶子 + c_puct=1.414) ⇒
 *   训练标签来自"旧口径的搜索"。那正是 `train_ppo --leaf-protocol=prod` 修掉的那条。
 */
void applyPpoLeafProtocol(PPOMCTSAgent &ag, bool verbose);
void applyCotProfile(PPOMCTSAgent *ag, ChessBoard::AgentType type);
void applyGreedyKillProfile(PPOMCTSAgent *ag, ChessBoard::AgentType type);
void applyPgTruncationReward(PGEagent &ag);
SACAZAgent *createSACAZAgent(Chess &board, ChessBoard::AgentType type, bool dynamicReward);
SACAZMoETbAgent *createSACAZMoETbAgent(Chess &board, bool shared, bool dynamicReward);
SACAZMoEMlpAgent *createSACAZMoEMlpAgent(Chess &board, bool shared, bool dynamicReward);
SACAZLegacyAgent *createSACAZLegacyAgent(Chess &board, ChessBoard::AgentType type);

static constexpr int EVAB_DEPTH = AgentBudget::kEvabDepth;
static constexpr long long EVAB_BUDGET_MS = AgentBudget::kEvabBudgetMs;
static constexpr int SACAZ_HIDDEN = 64;       /* SAC+AZ 的网络隐层宽度 */
static constexpr int DQNAB_HIDDEN = 64;    /* DQN+AB 的头隐层宽度 */
static constexpr int DQNMCTS_MOE_HIDDEN = 64;

/*
 * ================================================================
 *  [2026-10] PPO 两支的同一套"均衡 + 门控"接线 (唯一一处写法)
 * ================================================================
 *  为什么必须写成函数而不是每个构造点手抄: PPO 两支拆分前在 chessboard.cpp 里有
 *  **七个**构造点 (预加载 ×2、三个按需决策实例、后台兜底建网、后台训练 clone ×2)。
 *  手抄七遍迟早漏一处, 而"漏掉"的表现只是"这一支还在用旧路由" —— 面板上完全看不出来;
 *  clone 漏掉更糟: 训练用的那一支与决策用的实例就不是同一个东西 (权重往返看不出来,
 *  因为 `biasGate` 是控制回路状态, 不进权重文件、不进参数量)。
 *  (拆分后这七个点分布在 agentinstance / agentprofile / lifecycle / think / bgtrain
 *   五个 TU 里 —— 正是"必须写成一处"的最强理由。)
 *  ⚠ `enableMlpGate` 必须在**任何前向之前**调用 (它会重建并重新初始化门控权重),
 *  所以只能在构造点之后立刻调 —— 这里就是。
 * ================================================================
 */
template <class A>
inline void applyPpoBalance(A &a)
{
    a.setLossFreeBias(PPO_MOE_LOSSFREE, PPO_MOE_LOSSFREE_RATE);
    if (PPO_MOE_MLP_GATE_HIDDEN > 0) {
        a.enableMlpGate(PPO_MOE_MLP_GATE_HIDDEN);
    }
    /*
       ---- [2026-11 D4/D7/D6] 回放池口径 (与上面同一处写法, 所以 60 个构造点全都拿到) ----
       为什么放在这里: `applyPpoBalance` 已经是**所有** PPO 构造点（决策实例 / 后台 clone /
       预加载 / 兜底建网）的唯一接线处。池策略漏掉 clone 的后果比门控漏掉更直接:
       训练用的那一支会保留 20000 容量与无上限抽样，而面板/决策实例用新口径 ——
       读数会"看起来生效了"，实际训练那一支没变。
    */
    if (PPO_POOL_AUTO) {
        /* 界面没有 reuseTarget 的概念（在线路径每手入池 1 条），按 rt=1 对齐即可 */
        const int rt = (a.reuseTarget > 0) ? a.reuseTarget : 1;
        a.ppo.replayCapacity = a.ppo.capacityForReuse(rt, 128);
    }
    a.ppo.reuseCap = PPO_REUSE_CAP;
    a.ppo.infoWeight = PPO_INFO_WEIGHT;
    /*
       [2026-12] 在线路径的两个口径 (类默认 false / 1 = 逐位同改动前; 界面这一层才生效,
       与 PPO_MOE_LOSSFREE 同一条纪律)。读数与取舍见本文件上面那两个常量的注释,
       工具 = probe_online_ab (A/B 驱动)。
       ⚠ **回报加权目前只对 MLP 骨干打开**: 它是唯一在两套口径（偏置均衡开/关）下都测到
         正材料差的骨干 (两套都是 +0.47, CI 不含 0)。seq 家族与 tok-moe 的 8~16 局对局
         给出的符号不一致（tok-moe 的 A 臂材料差 −0.62±0.22, B 反而没救回来）⇒ 那些骨干
         暂时保持**类默认**（关），等 ≥100 局 × 3 seeds 的读数再翻；`probe_online_ab`
         的 A/B 臂不受这条限制，随时可以复测。见 chinesechess/docs/ppo_online_advantage_2026_12.md §9。
    */
    a.ppo.advantagePolicy =
        PPO_ONLINE_ADVANTAGE
        && (a.getBackbone() == RL::PPO::Backbone::MlpExperts);
    a.ppo.onlineAccumMoves = PPO_ONLINE_ACCUM;
}


/*
   ---- 后备训练/口径的模板与小工具 ----
   模板定义必须在头里 (否则别的 TU 链接期 LNK2019); 普通函数只放声明。
   [P4 已完成] 普通函数的**定义**已搬进 chessboard_agentfactory.cpp (createSACAZ* /
   weightFilesOf / sacazTrainSims) 与 chessboard_agentprofile.cpp (makePpomcts* /
   apply*Profile / tmpWeightsOf) —— 去掉 static 换成外部链接, 定义一个字没动。
   ⚠ 例外: `trainSACRound` 虽然也是模板, 但**只有 chessboard_bgtrain.cpp 用**,
     已按本头纪律 #1/#3 下移到那个 TU 的匿名 namespace (上面归属表里那条指针)。
*/
/*
 * ================================================================
 *  applyLossFreeBias —— "两个 MoE 支要不要开偏置均衡"的唯一一处写法
 * ================================================================
 *  与 applyRewardMethod 同一个理由: **四个点**(两个构造工厂 + 两个后台训练的 clone)
 *  各手抄一遍的话, 迟早有一支漏掉, 而"漏掉"的表现只是"这一支还在用旧路由",
 *  面板上完全看不出来 —— 更糟的是 clone 漏掉会让**训练用的那一支**与决策用的实例
 *  不是同一个东西 (权重往返看不出来, 因为偏置不进权重文件、不进参数量)。
 *
 *  只对两个 MoE 独立类成立 (它们有同名同义的这两个成员); 纯 MLP / legacy 支没有
 *  稀疏 MoE 层 —— 所以**不要**把这个模板用到它们上面 (调用点只有那四个)。
 * ================================================================
 */
template <class A>
inline void applyLossFreeBias(A &a)
{
    /*
       走 setter 而不是直接写两个成员 (2026-10): 单一真源在 `RL::PPO` / agent 内部的
       MoE 层上, "只改了 agent 的成员"是**静默不生效**的 —— 那正是本工程反复栽的
       "旋钮没接线"那一类。`SACAZMoETbAgent` / `SACAZMoEMlpAgent` / `PPOMCTSAgent`
       三者都有这个同名同签名的 setter, 所以这一个模板对三支都成立。
    */
    a.setLossFreeBias(SACAZ_MOE_LOSSFREE, SACAZ_MOE_LOSSFREE_RATE);
}

/*
 *  与 applyLossFreeBias 同一个理由写成一处: **四个点**(两个构造工厂 + 两个后台训练
 *  clone) 各手抄一遍的话迟早漏一支, 而"漏掉"的表现只是"这一支还在用线性门控",
 *  面板上完全看不出来 —— 更糟的是 clone 漏掉会让训练用的那一支与决策实例不是同一个东西。
 *  ⚠ `enableMlpGate` 必须在**任何前向之前**调用, 所以只能在构造点后立刻调 (这里就是)。
 */
template <class A>
inline void applyMlpGate(A &a)
{
    if (SACAZ_MOE_MLP_GATE_HIDDEN > 0) {
        a.enableMlpGate(SACAZ_MOE_MLP_GATE_HIDDEN);
    }
}

/*
   ---- trainSACRound ----
   [2026-11 修遗留] 它原来在这里 (注释 + 模板体共 36 行), 但**只有 chessboard_bgtrain.cpp
   一个 TU 用** ⇒ 按本头纪律 #1/#3 搬进那个 TU 的匿名 namespace (定义在 bgTrainRound_SACAZ
   之前)。模板搬到 .cpp 是安全的: 实例化点也只在那一个 TU 里。
*/

const char *tmpWeightsOf(ChessBoard::AgentType type);
int sacazTrainSims(ChessBoard::AgentType type);
QString mixedOpponentRoundLine(const PPOMCTSAgent &ag);

/*
   ---- 有权重的 agent 名单 (定义在 chessboard_agentfactory.cpp) ----
   启动加载 (chessboard_lifecycle.cpp 的 startupLoad) 按这张表扫 weights/;
   加一支有权重的 agent 必须同时进这张表, 否则它永远不会被预加载。
*/
/*
   ⚠ **长度必须与定义处的条目数一致** (这里写死了 18):
   2026-12-18 加 AGENT_PPOMCTS_CONV_MOE_COT 时这里还是 17 ⇒ 编译报
   `C2078 初始值设定项太多` —— 那其实是这条声明在替你数条目 (好消息,
   但如果有人"改成不写长度"就失去了这个提醒)。加一支 agent 时**两处一起改**。
*/
extern const ChessBoard::AgentType kWeightAgents[18];   /* 长度固定: 见定义处的 18 个条目 */

#endif  /* CHESSBOARD_INTERNAL_HPP */
