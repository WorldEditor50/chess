#include "ppomcts_agent.h"

#include "chessstate.h"   /* 完备 Markov 状态的公共实现 (规则上下文/规范格/动作双射) */
/*
   [2026-12-24 S3] 根层 alpha-beta 复核要在搜索这边**独立跑一次 AB**, 所以这个 TU
   直接 include `abagent.h` (只用 `ABAgent(chess, depth)` / `getBestMove` /
   `getLastScore` / `getScoreValid`)。
   链接面: 凡是链 `ppomcts_agent.cpp` 的目标都必须同时链 `abagent.cpp`
   (train_ppo / bench_agent_arena / CHESS_CORE 都链了; 缺了会在链接期报
   `ABAgent::getBestMove` 未定义 —— 那是响亮失败, 不是静默退化)。
*/
#include "abagent.h"
#include "rl/layer.h"
#include "rl/loss.h"
#include "rl/mixed_opponents.hpp"   /* [2026-10 第六轮] PFSP 重排 (纯头文件, 不引入链接面) */
#include "agentrollout.hpp"
#include "rl/util.hpp"
#include "rl/gpudevice.hpp"   /* [2026-11 Q6] deviceAvailable / deviceSummary */

#include <cstdio>         /* selfCheckReport / printSortedRoot: std::snprintf */
#include <random>         /* P0.1: 随机开局 (playRandomOpening) */
#include <cstdlib>        /* std::getenv —— 训练进度诊断 (见 ppoTrainTrace) */
#include <chrono>         /* [2026-12 P2 尾] 时间闸 (timeBudgetMs) 用的 steady_clock */
#include <cstdarg>

/* ================================================================
 *  训练进度诊断 (2026-09)
 *
 *  为什么需要: 当时 `trainSelfPlay` 在某些调用顺序下稳定崩在 0xC0000005, 而 Release
 *  构建没有 PDB, 拿不到符号化栈。把"崩前最后到达的阶段/手数"写进文件是零成本、可复现
 *  的定位手段: 读最后一行就知道死在搜索、commitEpisode 还是存盘。
 *
 *  **后来的结论**: 那次崩溃的真因不在本函数, 而在调用方 (bench_agent_arena 的 train
 *  分支无条件访问了 `A.sac`, `--a=ppo` 时是空指针)。但这组标记保留下来 —— 训练路径
 *  本来就长、本来就难定位, 留着它下次直接能用。它没有断言, 不属于长期机制。
 *
 *  只在设了环境变量 `PPO_TRAIN_TRACE=<文件名>` 时写文件; 未设时只剩一次
 *  `std::getenv` 调用 (每手一次, 与一次 8ms 的网络前向相比可忽略)。
 * ================================================================ */
namespace {

FILE *g_ppoTrace = nullptr;
bool g_ppoTraceInit = false;

void ppoTrainTrace(const char *fmt, ...)
{
    if (!g_ppoTraceInit) {
        g_ppoTraceInit = true;
        const char *p = std::getenv("PPO_TRAIN_TRACE");
        if (p != nullptr && *p != '\0') {
            g_ppoTrace = std::fopen(p, "w");
        }
    }
    if (g_ppoTrace == nullptr) { return; }
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(g_ppoTrace, fmt, ap);
    va_end(ap);
    std::fflush(g_ppoTrace);
}

} // namespace

/* ================================================================
 *  PPOMCTSAgent - PPO + MCTS (AlphaZero-style) implementation
 *
 *  Combines PPO neural network (policy + value) with MCTS tree
 *  search. The PPO actor provides prior probabilities P(s,a) and
 *  the PPO critic provides state values V(s) that replace random
 *  rollouts.
 * ================================================================ */

/* ------------------------------------------------------------------
 *  Constructor
 * ------------------------------------------------------------------ */
/*
   [2026-12-18 §T5] 三个辅助任务（对手决策预测 / 局面评估预测 / 危险棋子预测）的系数,
   从环境变量读。为什么要在**构造前**读: 三个辅助头都是**建网时**决定的层
   (`RL::PPO` 的构造参数 `auxOppHead/auxEvalHead/auxDangerHead`) —— "构造完再设成员"
   不会把层建出来 (那是静默 no-op, 本工程记过这类账)。写成一个文件级小函数: 构造
   初始化列表与 ctor 体读的是**同一个**数。
*/
static float auxEnvCoef(const char *name)
{
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return 0.0f;
    }
    const float c = (float)std::atof(v);
    return (c > 0.0f) ? c : 0.0f;
}

PPOMCTSAgent::PPOMCTSAgent(Chess &chess_,
                           int hiddenDim,
                           float gamma_,
                           float lr,
                           float cpuct,
                           int expertHidden_,
                           float moeAuxCoef_,
                           bool withGrad_,
                           RL::PPO::Backbone backbone_,
                           int convBlocks_,
                           bool convCoordPlanes_,
                           int seqTokDim_,
                           bool seqAdaptive_,
                           int tokenMoeE_,
                           int tokenMoeK_,
                           bool tokenMoeLastOnly_,
                           float tokenMoeAuxCoef_,
                           bool hierPolicy_,
                           bool thinkingHead_,
                           bool boundedCriticHead_,
                           int loopK_,
                           int spatialAttn_)
    : AgentBase(),
      chess(chess_),
      ppo(STATE_DIM, hiddenDim, ACTION_DIM,
          expertHidden_ > 0 ? expertHidden_ : 64,
          moeAuxCoef_,
          withGrad_,
          backbone_,
          convBlocks_,
          convCoordPlanes_,
          seqTokDim_,
          seqAdaptive_,
          tokenMoeE_,
          tokenMoeK_,
          tokenMoeLastOnly_,
          tokenMoeAuxCoef_,
          hierPolicy_,
          thinkingHead_,
          boundedCriticHead_,
          loopK_,
          /* [2026-12-18 §T5] 三个辅助头都必须在**构造时**决定 (层是建网时建出来的) */
          auxEnvCoef("CHESS_PPO_AUX_OPP") > 0.0f,
          auxEnvCoef("CHESS_PPO_AUX_EVAL") > 0.0f,
          auxEnvCoef("CHESS_PPO_AUX_DANGER") > 0.0f,
          auxEnvCoef("CHESS_PPO_AUX_TERMEVAL") > 0.0f,
          auxEnvCoef("CHESS_PPO_AUX_TACTICS") > 0.0f,
          auxEnvCoef("CHESS_PPO_AUX_END") > 0.0f,
          /* [2026-12-20 R14] per-agent 空间注意力: -1 = 沿用 CHESS_CONV_SPATIAL_ATTN */
          spatialAttn_),
      gamma(gamma_),
      learningRate(lr),
      c_puct(cpuct),
      expertHidden(expertHidden_ > 0 ? expertHidden_ : 64),
      seqTokDim(seqTokDim_ > 0 ? seqTokDim_ : (expertHidden_ > 0 ? expertHidden_ : 64)),
      seqAdaptive(seqAdaptive_),
      tokenMoeE(tokenMoeE_), tokenMoeK(tokenMoeK_),
      tokenMoeLastOnly(tokenMoeLastOnly_), tokenMoeAuxCoef(tokenMoeAuxCoef_),
      moeAuxCoef(moeAuxCoef_),
      backbone(backbone_),
      loopK(loopK_),
      totalEpisodes(0)
{
    totalWins[0] = 0;
    totalWins[1] = 0;
    /*
       [2026-12-24 M8] 状态编码的语义标签: 在**构造时**就挂到 ppo 上, 于是本 agent
       的所有权重往返 (saveModel / loadModel / 后台训练的临时文件 / GUI 的存读)
       都自动带标签、自动核对 —— 不靠"每个调用点记得设", 那种约定迟早会漏。
       存量权重文件没有这个字段 ⇒ 照旧接受 (计数 Net::tagMissingOnLoad)。
    */
    ppo.weightSemanticTag = stateEncodingTag();
    /*
       [2026-10] 无辅助损失偏置均衡: 单一真源是 `RL::PPO` 的 `moeLossFreeBias` /
       `moeLossFreeBiasRate` (成员, 可以在训练中途改), 本 agent 的同名成员只是"转发壳"
       —— 沿用 SAC 那两个 MoE agent 的写法, 让"开均衡"在四条骨干上是同一句话。
       默认 false ⇒ 与改动前逐位相同。
    */
    ppo.moeLossFreeBias = lossFreeBias;
    ppo.moeLossFreeBiasRate = lossFreeBiasRate;
    ppo.exploringRate = 1.0f;
    /*
       [2026-12-18 §T5] 三个辅助任务的系数: 头已经在初始化列表里按**同一组**环境变量
       建好了 (见 auxEnvCoef), 这里只是把系数写到两处 (agent 侧写轨迹/样本里的目标,
       PPO 侧做反传)。默认 0 ⇒ 与改动前逐位相同。
         CHESS_PPO_AUX_OPP    : 对手决策预测 ("站在对方位置思考决策")
         CHESS_PPO_AUX_EVAL   : 局面评估预测 (预测 Φ(s_t))
         CHESS_PPO_AUX_DANGER : 危险棋子预测 (对手下一步会吃我哪个子)
    */
    auxOppCoef    = auxEnvCoef("CHESS_PPO_AUX_OPP");
    auxEvalCoef   = auxEnvCoef("CHESS_PPO_AUX_EVAL");
    auxTermEvalCoef = auxEnvCoef("CHESS_PPO_AUX_TERMEVAL");
    auxDangerCoef = auxEnvCoef("CHESS_PPO_AUX_DANGER");
    auxTacticsCoef = auxEnvCoef("CHESS_PPO_AUX_TACTICS");
    auxEndCoef = auxEnvCoef("CHESS_PPO_AUX_END");
    ppo.auxOppCoef = auxOppCoef;
    ppo.auxEvalCoef = auxEvalCoef;
    ppo.auxTermEvalCoef = auxTermEvalCoef;
    ppo.auxDangerCoef = auxDangerCoef;
    ppo.auxTacticsCoef = auxTacticsCoef;
    ppo.auxEndCoef = auxEndCoef;
    /*
       [2026-11 Q6] **GPU 学习路径**（`rl/gpu/`）: 先探测设备, 有设备才启用。

       三种输入决定这一次到底走哪条路 (优先级从上到下):
         1. `CHESS_GPU_TRAIN=0`  ⇒ **强制 CPU**(A/B 与"CPU 口径基线"用它);
         2. `CHESS_GPU_TRAIN=1`  ⇒ 强制尝试设备, 但**设备不存在时仍然回落 CPU**
            (显式要求不等于设备存在; 回落会打印原因, 不静默);
         3. 未设 ⇒ 探测: 有 GPU 型 OpenCL 设备就启用, 没有就**不启用**
            (改动前是"无条件启用、靠 learnFromReplayGpu 每次 bail" —— 结果一样,
             但每步白跑一次探测分支, 而且面板上看不出这一支到底学的是哪套口径)。

       生效条件与回退: 设备可用 + 结构是 "TB-MoE 骨干 → Tanh → 输出头"(非共享 trunk、
       非分层/思考头、维度自检通过) 才走设备整批训练; 任何不匹配都**自动回退**逐样本
       CPU 路径。`ppo.lastLearnUsedGpu()` 报告实际走了哪条。

       ⚠ 口径警告 (Q5): 设备路径**不读 legalIdx 也不读 oldProb** ⇒ 它学的是
       "全量 8100 softmax + 纯交叉熵", 与 CPU 路径不是同一个学习问题。
       所以"本次走的是哪条"必须能被打印出来 —— `gpuDevice()` / `gpuLearningActive()`
       两个读数就是为这件事存在的 (面板与 train_ppo 都会印)。

       ⚠ 为什么 `setGpuSyncEachStep(true)`：MCTS 推理在主机侧，学习步之后主机必须拿到
       最新权重，所以每步把设备权重同步回主机（152 MB；实测 B=64 时整步仍快 3.5–4×）。
       等"批量叶子评估"也上设备后，这次同步可以摊到存档/交接时再做。
    */
    {
        const char *gpuEnv = std::getenv("CHESS_GPU_TRAIN");
        const bool forcedOff = (gpuEnv != nullptr) && (std::atoi(gpuEnv) == 0);
        const bool forcedOn  = (gpuEnv != nullptr) && (std::atoi(gpuEnv) != 0);
        const bool haveDev   = RL::gpu::deviceAvailable();

        if (forcedOff) {
            m_gpuDevice = RL::gpu::deviceSummary() + " | 设备学习: 关 (CHESS_GPU_TRAIN=0)";
        } else if (haveDev) {
            ppo.enableGpuLearning(true);
            ppo.setGpuSyncEachStep(true);
            m_gpuDevice = RL::gpu::deviceSummary() + " | 设备学习: 开";
        } else {
            /* 没有设备: 不启用。forcedOn 时额外说明"显式要求了但本机没有" —— 这条
               分支以前只会在 learnFromReplayGpu 里静默 bail, 查起来就是"为什么没快"。 */
            ppo.enableGpuLearning(false);
            m_gpuDevice = RL::gpu::deviceSummary()
                          + (forcedOn ? " | 设备学习: 回落 CPU (CHESS_GPU_TRAIN=1 但本机无可用设备)"
                                      : " | 设备学习: 关 (无可用设备 ⇒ 走 CPU)");
        }
    }
    /* [2026-11 R1] 播种的唯一来源 (见 rl/util.hpp 的 envSeed/seedLegacySrand):
       设 CHESS_SEED ⇒ 跨进程可复现; 没设 ⇒ 改动前的墙钟口径。 */
    RL::Random::seedLegacySrand();
}

/*
   ---- [2026-10] 均衡开关的 setter ----
   为什么需要它 (而不是让调用方直接写两个成员): 单一真源在 `ppo` 里, 而 agent 上那两个
   成员是构造时拷贝的**快照**。若调用方只改 agent 的成员, 真正生效的 `ppo.moeLossFreeBias`
   还是旧值 —— 那正是本工程反复栽的"改了源码/改了旋钮但没生效"那一类静默失败。
   把"写两处"收进一个函数, 调用方就不可能只写一半。
   `train_ppo` / `bench_gate_moe` / `bench_ppo_mt` 都走这里。默认关。
*/
void PPOMCTSAgent::setLossFreeBias(bool on, float rate)
{
    lossFreeBias = on;
    lossFreeBiasRate = (rate > 0.0f) ? rate : 0.0f;
    ppo.moeLossFreeBias = lossFreeBias;
    ppo.moeLossFreeBiasRate = lossFreeBiasRate;
    /*
       [2026-10 第五轮] token 级 MoE 的均衡是**另一套开关**, 但用户口径里的"开均衡"
       应当是同一句话 —— 所以这里一并转发。两边默认都是开/0.01 (见 rl/token_moe.hpp
       与 rl/ppo.h), 所以既有骨干的数值不受影响; tok-moe 骨干上"关掉均衡"也只需要
       这一处调用。
    */
    ppo.setTokenMoeLossFreeBias(lossFreeBias, lossFreeBiasRate);
}

/*
   ---- [2026-10] MLP 门控 (三层: d_model -> hidden -> E) ----
   与 `SACAZMoETbAgent::enableMlpGate` / `SACAZMoEMlpAgent::enableMlpGate` **同形同一套
   理由** (三个类互不继承, 所以是三份实现而不是一份继承 —— 与那两个类之间的处理一致)。

   为什么 PPO 这条骨干也该有它: 现状的线性门控只能用 E 张超平面切状态空间, 而真实棋局
   状态的**方向几乎共线** (实测随机对平均余弦 0.9032, 见 chinesechess/docs/moe_gate_experiment_2026_10.md
   的 [3a]) —— 在这么窄的一个锥里放超平面, 表达力先于均衡成为瓶颈。MLP 门控实测买到
   路由纯度 +0.15~+0.31 (线性路由只能"两个专家凑一个区域")。

   ⚠ 但它**不是**负载均衡的手段, 方向甚至相反 (MLP 门控的 MaxVio 0.30 -> 1.43~1.79)。
   正确用法是**与无辅助损失偏置均衡配对**: 前者管"路由得更准", 后者管"负载别塌"。
   这一点在 SAC 支上是实测过的 (chessboard.cpp 的 SACAZ_MOE_MLP_GATE_HIDDEN 注释)。

   去重按**指针**做: 与 SAC 那两支同一个理由 —— 重复调用会重建张量并重抽一遍随机数,
   功能上"碰巧"还行, 但白花内存与随机数, 而且"这一支的门控到底是哪一个"会变得说不清。
*/
void PPOMCTSAgent::enableMlpGate(int hidden)
{
    if (hidden < 1) {
        return;
    }
    /*
       幂等守卫 (**这一层是必须的**): 安装动作会重建张量并重抽一遍随机数, 所以重复调用
       不是"无害的重复", 而是"把已经训练过的门控抹掉重来"。调用点分散在若干处
       (构造工厂 / 按需建网 / 后台 clone / 训练 clone), 只要有一处重复就会静默毁掉训练
       —— 一行比较把它变成不可能。`RL::PPO::enableMlpGate` 自己只有"意图层面"的守卫
       (已经是 MLP 就返回), 挡不住"同一 hidden 被调第二次"。
    */
    if (gateMlpHidden == hidden) {
        return;
    }
    /*
       实际安装委派给 `RL::PPO` —— 本文件**不**直接摸稀疏 MoE 层:
       `RL::ISparseMoE` 定义在 `rl/sparse_moe.hpp`, 而那一个头把 transformer/expert/net
       全拉进来 (很重), 本 .cpp 一直刻意只依赖 `rl/layer.h` + `rl/loss.h`。
       MoE 的责任留在 `RL::PPO` 里, 与 `resetMoeBatchStats` / `moeUsageSplit` 同一分工。
    */
    ppo.enableMlpGate(hidden);
    gateMlpHidden = hidden;
}

/* AgentBase interface */
Step PPOMCTSAgent::getBestMove(int color)
{
    return selectMove(color, 400, 0.0f);
}

/*
 * 名字里**只在 MLP 骨干时**带上后缀: 曲线是按 agent 名分线的 (mainwindow 的
 * lossSeriesFor), 而 TB 骨干是现役配置 —— 它的名字必须保持原样, 否则既有的
 * 基准/测试里那些按名字比对的地方会全部失效。骨干在构造时定, 所以名字是稳定的。
 */
std::string PPOMCTSAgent::getName() const
{
    /*
       [2026-12-25 用户口径] 模型名统一成"组件清单"格式:
           `ppo + mcts + alphazero + moe + mlp`
       规范与 token 表见 chessboard_agentmeta.cpp 的 agentDisplayName() 上面那段注释。
       这里按**实际骨干**出名字 (backbone 成员), 且与界面的下拉框/显示名同一套词表 ——
       名字里不写"监督蒸馏"/"真PPO": 训练口径现在由行为克隆开关决定 (BC 开 ⇒ SFT / 关 ⇒ RL)。
    */
    if (backbone == Backbone::MlpExperts) {
        return "ppo + mcts + alphazero + moe + mlp";
    }
    if (backbone == Backbone::LayerExperts) {
        return "ppo + mcts + alphazero + moe + layer";
    }
    if (backbone == Backbone::SeqExperts) {
        return "ppo + mcts + alphazero + moe + seq";
    }
    if (backbone == Backbone::SeqThenMlpExperts) {
        return "ppo + mcts + alphazero + seq + moe + mlp";
    }
    if (backbone == Backbone::SeqTokenMoe) {
        return "ppo + mcts + alphazero + seq + tokmoe";
    }
    if (backbone == Backbone::SeqPlain) {
        return "ppo + mcts + alphazero + seq + plain";
    }
    return "ppo + mcts + alphazero";
}

/* ------------------------------------------------------------------
 *  encodeStateFor: 局面 -> PLANES x CELLS 的平面编码 (规范视角)
 *
 *    plane 0..13 : 7 类棋子 x {己方, 对方}, 下标 = type*2 + (是己方 ? 0 : 1)
 *    plane 14    : 该格被对方攻击
 *    plane 15    : 该格有己方棋子且被对方攻击
 *
 *  "己方"= color, 并且轮到黑方时把 x 反射成 9-x, 于是同一个网络看到的永远是
 *  "我方的子在自己这边" (见头文件的说明)。平面里的值是 0/1 而不是 ±类型值 ——
 *  平面编码的整个意义就是让"某格上是哪一方的什么子"各占一个独立通道。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::encodeStateFor(int color, RL::Tensor &state)
{
    state.fill(0.0f);

    const int me   = (color == Stone::COLOR_BLACK) ? Stone::COLOR_BLACK
                                                   : Stone::COLOR_RED;
    const int them = (me == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                              : Stone::COLOR_RED;

    /* ---- 棋子平面 ---- */
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        if (s == nullptr || s->alive == false) continue;
        if (s->type < 0 || s->type >= PIECE_TYPES) continue;

        const int isMine = (s->color == me) ? 0 : 1;
        const int plane  = s->type * 2 + isMine;
        const int cell   = canonicalCell(s->pos, me);
        state[plane * CELLS + cell] = 1.0f;
    }

    /* ---- 威胁平面 ----
       逐格问 Chess::isAttacked(): 它是按棋子类型做几何判定 (而不是为每个敌方棋子
       重新生成一遍走法形状), 本来就是为搜索热路径写的。90 次调用/次编码, 代价实测
       见 chinesechess/docs/agents_design.md 的性能一节。
       先在**绝对坐标**下算一遍, 再统一映射到规范视角 —— 两个坐标系混用是这类
       编码最容易出的错。
    */
    bool attackedAbs[CELLS];
    for (int c = 0; c < CELLS; c++) {
        const Pos p(c / 9, c % 9);
        attackedAbs[c] = chess.isAttacked(p, them);
        if (attackedAbs[c]) {
            state[PLANE_ATTACKED * CELLS + canonicalCell(p, me)] = 1.0f;
        }
    }

    /* ---- 己方子受威胁: "该格上有己方子" 与 "该格被攻击" 的交集 ---- */
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        if (s == nullptr || s->alive == false) continue;
        if (s->color != me) continue;

        if (attackedAbs[cellOf(s->pos)]) {
            state[PLANE_UNDER_ATTACK * CELLS + canonicalCell(s->pos, me)] = 1.0f;
        }
    }

    /*
       ---- 规则上下文平面 (本轮从 DQNAB 推广过来, 见 src/chessstate.h) ----
       三个全局标量铺满 90 格: 无吃子进度 / 重复次数 / 是否被将军。
       **必须进状态**: 同一局面的第 1 次与第 2 次出现棋盘逐位相同, 但第 3 次直接判和 ——
       不编码它, V(s) 就不是 s 的函数, Bellman 备份的前提 (P(s'|s,a) 只依赖 s) 就破了。
       数值口径一律取 ChessState 里那一份 (与引擎 isRepetition 同窗口同判据), 不另写。
    */
    ChessState::fillPlane(&state[0], PLANE_HALFMOVE, (float)ChessState::halfmovePhase(chess));
    ChessState::fillPlane(&state[0], PLANE_REPEAT, (float)ChessState::repetitionPhase(chess));
    ChessState::fillPlane(&state[0], PLANE_CHECK, (float)ChessState::checkPhase(chess, me));
}

void PPOMCTSAgent::encodeState(RL::Tensor &state)
{
    /*
       视角取自棋盘当前的 sideToMove。搜索里走法是真正落在棋盘上的 (moveForward
       会翻转它), 所以每个节点读到的就是该节点的走棋方; rolloutFromCurrent 进来时
       也会先把 sideToMove 设成 color, 探索阶段同样正确。
    */
    encodeStateFor(chess.sideToMove, state);
}

/* ------------------------------------------------------------------
 *  getLegalActions
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::getLegalActions(int color,
                                   std::vector<Step*> &steps,
                                   std::vector<int> &actionIndices,
                                   RL::Tensor &actionMask)
{
    actionMask.fill(0.0f);
    getLegalActionsBare(color, steps, actionIndices);
    for (std::size_t i = 0; i < actionIndices.size(); i++) {
        actionMask[actionIndices[i]] = 1.0f;
    }
}

/*
 *  [2026-11 O21] `getLegalActions` 的**不带掩码**版本。
 *
 *  为什么要它: 搜索里三处"展开一个孩子"只需要"合法走法 + 动作下标" ——
 *  那份 8100 维掩码在那条路径上**从不被读**(它服务的是 rollout 与训练侧的稀疏口径)。
 *  而原写法是: 每次展开 `RL::Tensor mask(8100,1)` (分配) + `zero()` (清零) +
 *  函数内再 `zero()` 一次 + 填 ~40 个 1 + 随后丢进垃圾桶。1600 模拟 ⇒
 *  3 200 次堆分配 + ~200 MB 纯 memset, 全是没有读者的写。
 *  本函数只做"生成合法走法 + 算动作下标", 语义与带掩码版**在 steps/indices 上逐位相同**
 *  (掩码只是 indices 的一个副产物), 所以替换后搜索行为不变。
 */
void PPOMCTSAgent::getLegalActionsBare(int color,
                                       std::vector<Step*> &steps,
                                       std::vector<int> &actionIndices)
{
    chess.sample(color, steps);
    actionIndices.clear();
    actionIndices.reserve(steps.size());
    for (Step *s : steps) {
        actionIndices.push_back(stepToActionIdx(*s, color));
    }
}

/* ------------------------------------------------------------------
 *  stepToActionIdx:  无碰撞的 (from, to) 双射
 *
 *      actionIdx = fromCell * CELLS + toCell        (cell = x*9 + y)
 *
 *  8100 = 90x90 覆盖中国象棋所有可能的 (起点, 终点) 组合, 不同走法永不共用槽位。
 *
 *  两个刻意的选择:
 *    * 与棋子 id 无关。旧哈希用的是 (棋子id, 终点), 但 id 会随吃子被回收复用,
 *      于是"同一格走到同一格"在不同局面下可能落到不同槽位 —— 策略学不到稳定的东西。
 *      用格子坐标就没有这个问题。
 *    * 与状态一样按 color 做规范镜像, 所以红黑双方的"同一步棋"共享同一个动作槽位,
 *      与规范视角的棋盘编码保持一致。
 * ------------------------------------------------------------------ */
int PPOMCTSAgent::stepToActionIdx(const Step &s, int color) const
{
    const int from = canonicalCell(s.pos, color);
    const int to   = canonicalCell(s.nextPos, color);
    return from * CELLS + to;
}

/* ------------------------------------------------------------------
 *  mirrorPlanes: 逐平面做 y -> 8-y 的格子镜像 (P6, 见头文件)
 *
 *  先把形状与内容整体拷过来 (src/dst 允许是同一块内存也无所谓, 因为所有读都发生在
 *  写之前的那份 src 上), 然后逐平面覆盖。第 4 列 (y=4) 自映射, 其余两两互换,
 *  所以每次写都能从 src 读到正确的源值, 不存在"读到自己刚写的"的顺序依赖。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::mirrorPlanes(const RL::Tensor &src, RL::Tensor &dst)
{
    /*
       ⚠ [2026-12 G37] 这里必须是**深拷贝**（`.clone()`）。v1 的 `dst = src;` 是值拷贝
       （所以原实现正确），v2 的 Tensor 赋值只**共享 Storage** ⇒ dst 与 src 是同一块
       内存，随后的逐平面 `dst[...] = src[...]` 变成"在别名上原地交换"：
         * 调用方传出去的 src **被就地改成了镜像**（P6 增广在
           `learnFromSearch` 里正是拿它去生成镜像样本 ⇒ 原样本被静默改掉）；
         * `mirrorPlanes(sa, saM)` 这种"想比对原/镜像"的写法退化成自己跟自己比。
       这与 G19/G22/G33 是同一类根因（v2 拷贝共享 Storage），在 SIP 里是第 5 处。
    */
    dst = src.clone();
    const std::size_t n = src.numel();
    const std::size_t planes = n / (std::size_t)CELLS;
    for (std::size_t p = 0; p < planes; p++) {
        const std::size_t base = p * (std::size_t)CELLS;
        for (int c = 0; c < CELLS; c++) {
            const int mc = mirrorCell(c);
            if (mc == c) {
                continue;   /* y=4 那一列不动 */
            }
            dst[base + (std::size_t)mc] = src[base + (std::size_t)c];
        }
    }
}

/* ------------------------------------------------------------------
 *  computeReward:  一步的即时奖励 (走子方视角, 含每步代价)
 *
 *  Phase 1 起统一走 stone.h 的 stepReward(): 材质系数 0.1、吃將按终局量级、
 *  每步代价 -0.005。原因与实测数字见 stone.h 里 REWARD_* 的说明。
 * ------------------------------------------------------------------ */
float PPOMCTSAgent::computeReward(const Step &s, int color)
{
    (void)color;   /* 走子方视角, 与颜色无关 */

    if (!materialRewardEnabled) {
        /*
           材质完全交给势能 Φ (A/B 对照, 见头文件 materialRewardEnabled 的说明):
           显式奖励只留每步代价。两处都给会让"吃子"变成不受 PBRS 不变性保护的额外
           稠密奖励, 把策略推向吃子优先。
        */
        return REWARD_STEP_COST;
    }

    /*
       [2026-11] **贪婪杀敌口径** (只由 AGENT_PPOMCTS_MLP_KILL 打开, 见头文件):
       同一份结构, 只把"吃这一手值多少钱"换成"材质 x `greedyMaterialCoef` + 每个子再
       + `greedyCaptureBonus`" (界面口径 0.2 / 0.03, 算术见 `ChessBoard::KILL_*` 的注释)。
       ⚠ 走法与默认口径**逐字同构** —— 同样先看 `s.nextId`、同样**不检查** `victim->alive`
       (理由见下面那段), 于是"落子前调用"与"落子后调用"这两类调用点读到的仍然是同一个值
       (本函数被两类调用点共用: `learnFromSearchStep` 在落子**前**, 训练/在线两条在
       落子**后**)。把判据写成依赖棋盘当前状态的任何东西 (例如"对方是否被将军")
       都会在这两类调用点上取到不同的帧 —— 那是本工程记过很多次的静默错口径。
    */
    if (s.nextId == Stone::ID_NONE) {
        return greedyKill ? greedyStepReward(false, false, 0.0)
                          : stepReward(false, false, 0.0);
    }

    Stone *victim = chess.stones[s.nextId];
    /*
       不检查 victim->alive —— 见 pgagent.cpp 里同一处的说明: 调用方常在
       moveForward() 之后求奖励, 那时被吃子已 alive=false, 加判断会让吃子奖励
       恒为 0 (吃将那条分支也不可达)。
    */
    if (victim == nullptr) {
        return greedyKill ? greedyStepReward(false, false, 0.0)
                          : stepReward(false, false, 0.0);
    }

    /*
       吃將不再单设 +100: 吃將本来就是**终局**, 单设 100 会让同一个胜负事件同时有
       100 (即时) 与 1 (终局常量) 两种量级, 而 100 还会经折现递推放大成 ±100 量级的
       价值目标。现在按终局量级给。

       符号约定 (2026-09 修正, 见 chinesechess/docs/agents_design.md §17.2): 即时奖励是**走子方
       视角**的 —— 吃掉对方一个子永远是收益。原来写的是
       `(color == COLOR_BLACK) ? reward : -reward` (黑方视角), 于是红方白吃一个
       黑车会拿到负奖励, 与同一批经验里的终局奖励 (走子方视角的 ±1) 正好相反。
       Chess::moveForward 的 totalReward 是另一套 (黑方视角) 记账, 两者同源;
       回归钉在 test_match 的 [2.6] 节。
    */
    const bool isJiang = (victim->type == Stone::TYPE_JIANG);
    if (greedyKill) {
        return greedyStepReward(true, isJiang, victim->value);
    }
    return stepReward(true, isJiang, victim->value);
}

/* ------------------------------------------------------------------
 *  potentialOf: 当前棋盘的势能 Φ, 走子方视角, 归一化到 (-1,1)
 *
 *  Chess::evaluate() 是**黑方视角** (正 = 黑好), Φ 要的是**走子方视角**, 所以
 *  colorToMove 是红方时取负 —— 与 encodeState 的规范视角是同一件事的两面。
 * ------------------------------------------------------------------ */
float PPOMCTSAgent::potentialOf(int colorToMove)
{
    /*
       用 evaluatePositional() 而不是 evaluate(): 前者额外含"将安全 / 空间 / 机动性 /
       士象完整度"这些**局面价值** —— 势能 Φ 正是把这份"藏在空间位置里的未来价值"
       提前搬进当前学习目标的那条通道 (推导见 stone.h 的 PBRS 一节)。
       它只在这里被调用 (每手两次), 所以可以算得细; ABAgent 的叶子评估仍用便宜的
       evaluate(), 两边的分工见 chess.h 的说明。
    */
    /*
       [2026-11] **贪婪杀敌口径**: 把 Φ 里"位置/将安全"那一份的权重降到
       `greedyPosWeight` (默认 0)。默认 0 时 Φ 退化成纯材质势能:
           Φ(s) = tanh((我的非将子力 − 对方非将子力) / REWARD_POTENTIAL_SCALE)
       这么做有两个理由, 与 `greedyKill` 的规格一一对应:
         * evaluatePositional() 里的**将安全 / 空间 / 机动性**正是"杀将倾向"的来源
           (它给"贴近对方将"的局面加分), 留着它谈"弱化短期杀将"就是自相矛盾;
         * 材质差是状态函数 ⇒ PBRS 的"不改变最优策略"不变性**依然成立**, 所以这一条
           只改"信号有多密", 不改"最优解在哪"。`greedyPosWeight > 0` 时按权重线性混合
           两份走子方视角的量 (1 = 纯位置, 0 = 纯材质), 留它出来只为做剂量对照。
       子力价值口径与 `materialOfColor` 一致 (跳过将 —— 将的价值就是"被吃" = 终局)。
    */
    if (greedyKill) {
        const int opp = (colorToMove == Stone::COLOR_BLACK) ? Stone::COLOR_RED
                                                            : Stone::COLOR_BLACK;
        const double matFrame = materialOfColor(colorToMove) - materialOfColor(opp);
        if (greedyPosWeight <= 0.0f) {
            /* 纯材质势能: **不**调 evaluatePositional() (它与本规格相反, 而且不便宜) */
            return potentialReward((float)matFrame);
        }
        const double e = chess.evaluatePositional();   /* 黑方视角 */
        const double moverFrame = (colorToMove == Stone::COLOR_BLACK) ? e : -e;
        const double w = (greedyPosWeight > 1.0f) ? 1.0 : (double)greedyPosWeight;
        return potentialReward((float)(w * moverFrame + (1.0 - w) * matFrame));
    }
    const double e = chess.evaluatePositional();   /* 黑方视角 */
    const double moverFrame = (colorToMove == Stone::COLOR_BLACK) ? e : -e;
    return potentialReward((float)moverFrame);
}

/* ------------------------------------------------------------------
 *  materialOfColor: 某一方**非将**棋子的价值合计 (R-2 用, 2026-10 第五轮)
 *
 *  口径与 ChessState::materialPhase 逐条一致: 跳过 `TYPE_JIANG` (将的价值就是
 *  "被吃" = 终局本身, 由 ±REWARD_TERMINAL 承担), 子力价值取 `Stone::value`
 *  (与 computeReward 里 `victim->value` 的同一份来源 —— 两处口径必须同源)。
 * ------------------------------------------------------------------ */
double PPOMCTSAgent::materialOfColor(int color)
{
    double sum = 0.0;
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        if (s == nullptr || !s->alive) continue;
        if (s->color != color) continue;
        if (s->type == Stone::TYPE_JIANG) continue;
        sum += (double)s->value;
    }
    return sum;
}

/* ------------------------------------------------------------------
 *  applyPotentialShaping: 把势能塑形原地写进轨迹 (Phase 2, 见头文件)
 *
 *  相邻两步共享同一个局面, 所以 Φ_before(i) = Φ_after(i-1) = trajectory[i-1].potential,
 *  只有第 0 步需要额外的 m_phiInit (调用方在一局开始前设好)。
 * ------------------------------------------------------------------ */
/* 边界项用的"最后一步落子后"的势能 (已乘 α; 塑形关闭或 α=0 时为 0) */
float PPOMCTSAgent::finalPhiScaled(const std::vector<RL::Step> &traj) const
{
    /* [2026-11] 用 shapingAlphaEffective(): 贪婪口径的 α 走 greedyShapingAlpha,
       两者不会同时被读 (见头文件里那两个成员的说明) */
    const float alpha = shapingAlphaEffective();
    if (!potentialShaping || alpha == 0.0f || traj.empty()) {
        return 0.0f;
    }
    return traj.back().potential * alpha;
}

void PPOMCTSAgent::applyPotentialShaping(std::vector<RL::Step> &trajectory) const
{
    const float alpha = shapingAlphaEffective();
    if (!potentialShaping || alpha == 0.0f || trajectory.empty()) {
        return;   /* A/B 消融 (α=0) 或关掉塑形: Φ 恒为 0, 奖励保持原样 */
    }
    /*
       α 是势能强度 (可退火): α·Φ 仍然是状态函数, 所以**任何 α 都保持策略不变性**
       (推导里把 Φ 换成 αΦ 即可), 于是"由弱到强"连续过渡不会让价值函数失效。
    */
    float phiBefore = m_phiInit * alpha;
    for (std::size_t t = 0; t < trajectory.size(); t++) {
        const float phiAfter = trajectory[t].potential * alpha;
        trajectory[t].reward = shapedStepReward(trajectory[t].reward,
                                               phiBefore,
                                               phiAfter,
                                               gamma);
        phiBefore = phiAfter;
    }
}

/* ------------------------------------------------------------------
 *  pickUntriedByPrior: 按先验挑未展开着法 (Phase 4.1 + R1)
 *
 *  先验现在是**稀疏策略前向**的结果 (ppo.actionMasked): 只算这个节点完整合法着法
 *  集合那几十列, 而不是把策略头 (64x8100 = 2.07 MB) 整块读一遍。R1 的收益全部
 *  来自这里 —— 而且语义等价 (子集重新归一 == 全量 softmax 后取子集), 合法动作之间
 *  的相对大小完全不变, 所以**展开顺序与全量写法逐次相同**。
 *
 *  合法集为什么是"untried + 已展开孩子的 parentAction":
 *    节点的合法着法集在它被创建时就是完整的 (untried = 全量合法集), 之后每展开一个
 *    就把它从 untried 移走、变成一个孩子。所以两者的并集恒等于该节点的完整合法集。
 *    **必须用完整合法集, 不能用"当前还剩的 untried"**: 稀疏概率是在这个集合上归一化
 *    的, 如果每次只用剩下的未展开项, 那么最后一个孩子的先验会变成 1.0 (集合只剩它
 *    一个), 兄弟之间的先验尺度会随展开顺序漂移 —— 那是 PUCT 的分数被污染。
 *
 *  线性扫一遍未展开列表 (中局约 40 项, 代价可忽略), 取概率最大的那个。
 * ------------------------------------------------------------------ */
int PPOMCTSAgent::pickUntriedByPrior(int nodeID, const RL::Tensor &parentState,
                                     std::vector<int> &legalIdx,
                                     std::vector<float> &probs,
                                     float &priorOut)
{
    AZNode &node = nodes[(std::size_t)nodeID];

    /*
       ---- ★Z1 (2026-10 第五轮): 先验缓存 ----
       这一段原来**每次调用**都做一次完整骨干前向 (下面那个 actionMasked / action)。
       而它每次展开一个孩子就被调用一次 ⇒ 同一个节点有几个合法着法就被重算几次
       (根节点在 1600 模拟里 ~40 次)。缓存的条件与安全性论证见 `AZNode` 的字段注释:

         * 节点的局面与完整合法集在创建时固定;
         * 先验是"局面 + 完整合法集"的确定性函数 (稀疏 softmax 的分母就是这个集合);
         * 集合不变式: `untried ∪ 已展开孩子的 parentAction` **恒等于**完整合法集
           (untried 只在"挑走一个并把它变成孩子"这一步被 erase, 见三处调用点的成对写法)
           ⇒ 首次调用时算出来的那一份, 与后续每次重算的结果**逐位相同**。

       于是默认 (azPriorCache=true) 走缓存, 只是把重复的前向省掉;
       `azPriorCache=false` 切回逐步重算 —— 两臂的决策与访问分布应逐位相同,
       那正是这一项"只省算力、不改行为"的验收方式。
    */
    if (!azPriorCache || !node.priorCached) {
        legalIdx.clear();
        legalIdx.reserve(node.untriedActionIndices.size() + node.childIDs.size());
        for (std::size_t i = 0; i < node.untriedActionIndices.size(); i++) {
            legalIdx.push_back(node.untriedActionIndices[i]);
        }
        for (std::size_t i = 0; i < node.childIDs.size(); i++) {
            legalIdx.push_back(nodes[(std::size_t)node.childIDs[i]].parentAction);
        }

        if (sparsePolicyHead) {
            ppo.actionMasked(parentState, legalIdx, probs);
        } else {
            /*
               R1 之前的对照口径 (A/B 用, 见头文件 sparsePolicyHead): 全量策略前向, 先验
               直接取 p_full(a) —— 合法集上的质量 Z 没有被除掉。这是**逐字复现**改动前的
               搜索行为, 所以 "sparsePolicyHead=true/false" 的配对差就是 R1 的全部影响。
            */
            RL::Tensor &full = ppo.action(parentState);
            probs.resize(legalIdx.size());
            for (std::size_t i = 0; i < legalIdx.size(); i++) {
                const int a = legalIdx[i];
                probs[i] = (a >= 0 && a < ppo.actionDim) ? full[(std::size_t)a] : 0.0f;
            }
        }

        if (azPriorCache) {
            node.priorActionIndices = legalIdx;
            node.priorValues        = probs;
            node.priorCached        = true;
            m_priorCacheMisses++;      /* "这个节点真的做了一次前向" */
        }
    } else {
        /* 命中: 直接把缓存搬进出参 (保持 legalIdx/probs 的出参口径不变) */
        legalIdx = node.priorActionIndices;
        probs    = node.priorValues;
        m_priorCacheHits++;
    }

    /*
       ---- 根节点的 Dirichlet 噪声 (2026-09) ----
       根上开着噪声时, 改用 applyRootNoise 预先算好的"加噪先验" (按动作下标索引)。
       覆盖发生在**算完网络先验之后**, 因为噪声的定义就是"在网络先验上做凸组合";
       这个覆盖同时作用于下面两个出口 —— "挑哪个未展开着法"和返回给调用方的 prior
       (它会存进孩子、进 PUCT 的 U 项)。只改前者等于噪声没接上探索强度。
    */
    if (m_rootNoiseActive && nodeID == m_rootID && !m_rootPriorNoised.empty()) {
        probs.resize(legalIdx.size());
        for (std::size_t i = 0; i < legalIdx.size(); i++) {
            const int a = legalIdx[i];
            probs[i] = (a >= 0 && a < ACTION_DIM)
                           ? m_rootPriorNoised[(std::size_t)a]
                           : 0.0f;
        }
    }

    /*
       取"某个动作的先验" —— **必须按动作下标查, 不能按下标对齐取**:
       未命中时 legalIdx 的前 `untried.size()` 项确实就是 untried (旧代码依赖这一点),
       但**命中缓存**时 legalIdx 的顺序是"首次展开时"的顺序, 那个对齐关系不再成立。
       按动作下标查表对两条路径给出同一批数值 (缓存里的集合包含所有 untried 动作),
       而查找是 O(|合法集|) 的线性扫 (中局约 40 项) —— 代价可忽略。
    */
    const auto priorOfAction = [&](int action) -> float {
        for (std::size_t k = 0; k < legalIdx.size(); k++) {
            if (legalIdx[k] == action) {
                return (k < probs.size()) ? probs[k] : 0.0f;
            }
        }
        return 0.0f;
    };

    int best = 0;
    float bestP = -1.0f;
    for (std::size_t i = 0; i < node.untriedActionIndices.size(); i++) {
        const float p = priorOfAction(node.untriedActionIndices[i]);
        if (p > bestP) {
            bestP = p;
            best = (int)i;
        }
    }
    priorOut = (bestP > 0.0f) ? bestP : 0.0f;
    return best;
}

/* ------------------------------------------------------------------
 *  getPUCT:  PUCT score for a child node
 *
 *  Formula:
 *    U(s,a) = -Q(s,a) + c_puct * P(s,a) * sqrt(N_parent) / (1 + N_child)
 *
 *  Unvisited children return a very large score to ensure they
 *  are explored first.
 *
 *  ---- 符号约定 (2026-09 修正, 这是一个"不报错但致命"的 bug) ----
 *
 *  子节点里存的 Q 是**子节点走棋方**的价值: backup 沿父链逐层翻号 (见 selectMove
 *  的 Phase 4 与 trainSelfPlay 里同一段), 而价值头的训练口径也正是"走子方视角"
 *  (RL::PPO::discountedReturns 的 r = reward - gamma*r; test_ppomcts 的
 *  "discounted-return sign convention" 一节把这条钉成断言)。
 *
 *  子节点的走棋方**恰好就是父节点走棋方的对手** (父走一手, 轮到对手), 所以父节点
 *  要挑"对自己好"的着法, 必须取**负号**再比大小。漏掉它不会报任何错, 只会让搜索
 *  去最大化**对手**的价值 —— 即专挑对自己最差的着法, 而且**评估越准错得越狠**。
 *
 *  症状 (与本次排查的两条报告完全吻合):
 *   * "loss 一路降、棋力不涨甚至越训越臭" —— 策略被蒸馏向搜索选出的坏着法;
 *   * "胆小不吃子" —— 吃子后轮到对手、对手少一个大子, 该子节点 Q 对对手为负,
 *     于是吃子在根上被算成亏着, 而"平推不交换"的子节点 Q ≈ 0 反而更大。
 *
 *  最小验算 (可直接手算): 根为红方, A 走后红将死黑 ⇒ A 的 Q = -1;
 *  B 走后黑将死红 ⇒ B 的 Q = +1。红方该选 A, 而漏负号会选 B。
 *  单测: test_ppomcts 的 "PUCT sign" 一节用一棵手搭的两孩子树把这条钉住。
 * ------------------------------------------------------------------ */
double PPOMCTSAgent::getPUCT(int childID, int parentVisits) const
{
    const AZNode &child = nodes[childID];

    if (child.visitCount == 0) {
        /* Always explore unvisited nodes first */
        return std::numeric_limits<double>::max();
    }

    /* 取负号的理由见上面的符号约定: 子节点的 Q 是对手视角的 */
    const double q = -child.getQ();         /* -Q(s,a) = -W/N */
    const double puct = c_puct * child.prior
                        * std::sqrt((double)parentVisits)
                        / (1.0 + (double)child.visitCount);

    return q + puct;
}

/* ------------------------------------------------------------------
 *  visitDistributionSparse / visitDistribution: 根节点访问计数 -> 策略目标 (π ∝ N)
 *
 *  约定与 SACAZAgent::visitDistribution 完全一致 (那边是 AlphaZero 路线的
 *  参考实现), 这样两个 MCTS agent 的策略目标是同一口径, 便于交叉比较。
 *
 *  实现在稀疏版里, 稠密版只是它的展开 —— 免得两处各写一遍归一化再慢慢漂移。
 * ------------------------------------------------------------------ */
bool PPOMCTSAgent::visitDistributionSparse(int rootID,
                                           std::vector<int> &actionIdx,
                                           std::vector<float> &actionProb) const
{
    actionIdx.clear();
    actionProb.clear();
    if (rootID < 0 || (std::size_t)rootID >= nodes.size()) {
        return false;
    }
    const AZNode &root = nodes[(std::size_t)rootID];

    int total = 0;
    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const AZNode &c = nodes[(std::size_t)root.childIDs[k]];
        if (c.parentAction >= 0 && c.parentAction < ACTION_DIM) {
            total += c.visitCount;
        }
    }
    if (total <= 0) {
        return false;
    }

    const float inv = 1.0f / (float)total;
    /*
       [2026-12 B1] 目标温度: `targetTemperature == 1.0` (默认) 时**走上面那段原样的
       归一化** —— 不是"算完 pow 再归一" (那会引入一次额外的浮点运算, 历史标签就不
       逐位相同了)。只有显式给了别的温度才走 `visits^(1/T)` 归一 (AlphaXiang 的口径)。
    */
    const bool useTemp = !(targetTemperature == 1.0f) && (targetTemperature > 1e-6f);
    double sumT = 0.0;
    if (useTemp) {
        const double invT = 1.0 / (double)targetTemperature;
        for (std::size_t k = 0; k < root.childIDs.size(); k++) {
            const AZNode &c = nodes[(std::size_t)root.childIDs[k]];
            if (c.parentAction >= 0 && c.parentAction < ACTION_DIM && c.visitCount > 0) {
                sumT += std::pow((double)c.visitCount, invT);
            }
        }
        if (!(sumT > 1e-12) || !std::isfinite(sumT)) { sumT = 0.0; }
    }
    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const AZNode &c = nodes[(std::size_t)root.childIDs[k]];
        if (c.parentAction >= 0 && c.parentAction < ACTION_DIM && c.visitCount > 0) {
            actionIdx.push_back(c.parentAction);
            if (useTemp && sumT > 0.0) {
                actionProb.push_back((float)(std::pow((double)c.visitCount,
                                                      1.0 / (double)targetTemperature) / sumT));
            } else {
                actionProb.push_back((float)c.visitCount * inv);
            }
        }
    }
    return !actionIdx.empty();
}

bool PPOMCTSAgent::visitDistribution(int rootID, RL::Tensor &pi) const
{
    pi.fill(0.0f);
    std::vector<int> idx;
    std::vector<float> prob;
    if (!visitDistributionSparse(rootID, idx, prob)) {
        return false;
    }
    for (std::size_t k = 0; k < idx.size(); k++) {
        pi[(std::size_t)idx[k]] = prob[k];
    }
    return true;
}

/* ------------------------------------------------------------------
 *  pickRootChildByVisits: 从根的访问计数里出招 (唯一口径, 2026-09)
 *
 *  temp > 0.1  : 按 N^(1/temp) 采样 —— 探索就靠它 (训练/自对弈取数据)
 *  temp <= 0.1 : 取访问最多的孩子 (argmax) —— 评测/对局要确定性
 *
 *  这段逻辑原来内联在 trainSelfPlay 里, 而 `selectMove(color, sims, temp)` 的 temp
 *  **从头到尾没被读过**: 它永远走 argmax。也就是说公开 API 承诺的"temp > 0 时按访问
 * 分布采样"根本没实现 —— 任何传 temp>0 的调用方 (例如想给自对弈或基准加探索的)
 *  都会静默地拿到确定性结果。现在两处共用这一个实现, 口径不可能再漂移。
 *
 *  返回 -1 表示"根的访问计数总和为 0"。这与改动前 trainSelfPlay 的分支条件一致
 *  (`bestChildID >= 0 && totalVisits > 0`), 所以对既有行为是保守的。
 * ------------------------------------------------------------------ */
int PPOMCTSAgent::pickRootChildByVisits(int rootID, float temp)
{
    if (rootID < 0 || (std::size_t)rootID >= nodes.size()) {
        return -1;
    }
    const AZNode &root = nodes[(std::size_t)rootID];

    int bestChildID = -1;
    int maxVisits = -1;
    int totalVisits = 0;
    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const int childID = root.childIDs[k];
        const int v = nodes[(std::size_t)childID].visitCount;
        totalVisits += v;
        if (v > maxVisits) {
            maxVisits = v;
            bestChildID = childID;
        }
    }
    if (bestChildID < 0 || totalVisits <= 0) {
        return -1;
    }

    /*
       [2026-12 P4-T2] 根选点改按 Q（opt-in；默认 `Visits` ⇒ 下面这一整段都不执行，
       与改动前**逐位相同**）。语义见 ppomcts_agent.h 的 `RootPick` 说明。
       只在**低温柔性**（temp <= 0.1，评测/对局口径）下生效 —— 高温那一支是"按访问
       分布采样"，它服务于自对弈取数据的探索，不该被这个旋钮改掉。
    */
    lastRootPickMode = 0;
    if (rootPick != RootPick::Visits && temp <= 0.1f) {
        const int minV = (rootPick == RootPick::QMinN) ? rootPickMinVisits : 1;
        int bestQid = -1;
        double bestQ = -1e30;
        int bestQvisits = -1;
        for (std::size_t k = 0; k < root.childIDs.size(); k++) {
            const int childID = root.childIDs[k];
            const AZNode &child = nodes[(std::size_t)childID];
            if (child.visitCount < minV) { continue; }
            const double q = child.getQ();
            /* 平局时取访问更多的（与 Visits 口径同序），再平局取靠前的孩子 */
            if (q > bestQ + 1e-12 ||
                (std::fabs(q - bestQ) <= 1e-12 && child.visitCount > bestQvisits)) {
                bestQ = q;
                bestQid = childID;
                bestQvisits = child.visitCount;
            }
        }
        if (bestQid >= 0) {
            lastRootPickMode = (rootPick == RootPick::QMinN) ? 2 : 1;
            return bestQid;
        }
        lastRootPickMode = 3;   /* 没有满足 minV 的孩子 ⇒ 退回访问数 argmax */
    }

    if (temp <= 0.1f) {
        return bestChildID;                 /* 低温柔性: 确定性 argmax */
    }

    /*
       温度采样。注意**保持与原实现逐位相同**的写法 (同一个稠密 ACTION_DIM 张量、
       同样的填充顺序、同一次 categorical 调用): RL::Random::categorical 内部是
       std::discrete_distribution, 输入相同才给出同一条随机序列, 否则自对弈的可复现性
       (RL::Random::setSeed) 会变。
    */
    RL::Tensor visitProbs(ACTION_DIM, 1);
    visitProbs.fill(0.0f);
    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const AZNode &child = nodes[(std::size_t)root.childIDs[k]];
        if (child.parentAction < 0 || child.parentAction >= ACTION_DIM) {
            continue;
        }
        const double prob = std::pow((double)child.visitCount,
                                     1.0 / (double)temp);
        visitProbs[(std::size_t)child.parentAction] = (float)prob;
    }
    float sum = 0.0f;
    for (int i = 0; i < ACTION_DIM; i++) {
        sum += visitProbs[(std::size_t)i];
    }
    if (sum > 1e-9f) {
        for (int i = 0; i < ACTION_DIM; i++) {
            visitProbs[(std::size_t)i] /= sum;
        }
    }
    const int chosenAction = RL::Random::categorical(visitProbs);

    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const int childID = root.childIDs[k];
        if (nodes[(std::size_t)childID].parentAction == chosenAction) {
            return childID;
        }
    }
    /* 采样到了一个没有对应孩子的下标 (理论上不会发生): 退回 argmax 而不是给无效着法 */
    return bestChildID;
}

/* ------------------------------------------------------------------
 *  evaluateLeaf: 叶子估值 (三个搜索入口的唯一口径, 2026-09)
 *
 *  这是诊断仪表盘直接抓出来的一个缺陷: 原来三处都是无条件
 *      encodeState(leafState); reward = ppo.value(leafState);
 *  于是"一步杀"那步落子后, 叶子被交给一个只会**评估**的 critic 去猜 (它甚至不知道
 *  这个局面已经终局), 搜索因此看不见任何战术终点。bench_diag 实测: 一步杀命中率
 *  **0/20**, 而白吃子(非终局, 靠 V 比较)有 16.7% —— 这个 0% 与 16.7% 的对比就是
 *  "终局没做特殊处理"的直接证据。
 *
 *  成本: 每个模拟多一次 getResult (以将/困毙/判和/60 回合的判定), 相对一次网络前向
 *  (当前骨干约 8 ms/模拟) 可以忽略; 小网络下它是可观的一小块, 但正确性优先 ——
 *  "搜索看不见将杀"是不可接受的。
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------
 *  evaluateLeafAtNode —— [2026-11 O22] 叶子估值的**免走法生成**版本
 *
 *  为什么需要它 (纯性能, 判定口径与 evaluateLeaf 完全一致):
 *
 *  `evaluateLeaf` 每个模拟都调一次 `chess.getResult()`, 而它的实现是
 *      isGameOver()  →  isDraw()  →  **hasLegalMoves(colorToMove)**
 *  最后那一步是一次**完整的走法生成 + 逐着合法性过滤** (≈40 次 make/unmake/isInCheck),
 *  只为了回答一个问题:"轮到走的这一方还有没有棋"。而这个问题**在节点被创建时就已经
 *  回答过了**: 展开这个叶子时 `getLegalActionsBare()` 刚刚生成了它的完整合法集, 全部
 *  存进 `untriedActionIndices`, 之后每展开一个就从里面搬走一个变成孩子 ——
 *  所以
 *      `untriedActionIndices.empty() && childIDs.empty()`  ⇔  该局面**没有任何合法走法**
 *  (前者空 = 全展开完或原本就空; 后者空 = 一个都没展开过 ⇒ 原本就空)。
 *  中国象棋里困毙同样判负, 所以"无棋可走"一律是**轮走方输**。
 *
 *  第二个省下来的是 `isDraw()` 里的 `refreshHash()`: 它每次全量重算 32 子的 Zobrist。
 *  `isDraw()` 仍然是必要的一次调用 (重复局面/60 回合要看历史), 但它是 O(1)+窗口扫描,
 *  比一次走法生成便宜一个量级; 而且它自带"halfMoveClock < 4 直接 false"的前置判据。
 *
 *  三条判定的**顺序必须与 getResult 一致**, 否则会改变终局语义:
 *     ① 将帅是否还在 (isGameOver, 两次 bool 比较)
 *     ② 判和 (isDraw: 重复 / 60 回合无吃子)
 *     ③ 无棋可走 (用节点信息代替走法生成)
 *  ②在③之前: getResult 也是这个顺序, 所以"既是判和又无棋可走"的局面两边都记和棋。
 * ------------------------------------------------------------------ */
double PPOMCTSAgent::evaluateLeafAtNode(int nodeID, RL::Tensor &leafStateScratch)
{
    const int leafColor = chess.sideToMove;      /* 叶子的走棋方 (视角基准) */
    /* ① 将帅被吃: 与 getResult 的第一步同口径 (isGameOver 只读两个 alive 标志) */
    const int over = chess.isGameOver();
    if (over != Stone::COLOR_NONE) {
        return (over == leafColor) ? 1.0 : -1.0;
    }
    /* ② 规则和棋 (重复 / 60 回合无吃子) */
    if (chess.isDraw()) {
        return 0.0;
    }
    /* ③ 无棋可走 = 将杀 / 困毙 ⇒ 轮走方输 (信息来自节点, 不再生成一遍走法) */
    if (nodeID >= 0 && (std::size_t)nodeID < nodes.size()) {
        const AZNode &n = nodes[(std::size_t)nodeID];
        if (n.untriedActionIndices.empty() && n.childIDs.empty()) {
            return -1.0;
        }
    }
    /*
       [2026-12-24 P2] **叶子一步杀扩展**（`leafMate1`，默认关）。
       ⚠ 位置必须是这里 —— 搜索走的是 `evaluateLeafAtNode`（见 runOneSimulation 的
         调用点）, 不是 `evaluateLeaf`; 第一版把判定写进 `evaluateLeaf`, 结果 base 与
         leaf 两臂**逐局相同**（连 ms/步都一样）: 那个函数根本没被调用（本仓库"旋钮
         静默没接上"的又一条现场记录）。
       口径: 叶子走棋方有一步杀 ⇒ 直接给 +0.95（叶子走棋方视角, 与上面终局那几行同约定）,
       并跳过网络前向。
    */
    if (leafMate1) {
        mate1Probes++;
        if (hasMateInOneFor(leafColor)) {
            mate1LeafHits++;
            return 0.95;
        }
    }
    encodeState(leafStateScratch);
    /*
       ================================================================
        [2026-11 O17] ★Z2: 融合"叶子价值"与"该节点的策略先验" —— **一次骨干前向**
       ================================================================
       走到这里说明这个叶子**不是终局** (上面三条判定都没命中), 所以价值必须问网络。
       而此刻 `nodeID` 恰好就是"这一模拟刚建出来的孩子": 它的完整合法集在创建时
       就已经在 `untriedActionIndices` 里 (一个孩子都还没展开), 而 Z1 的缓存里
       还没有它 —— 也就是说, **它的策略先验迟早要算, 而且算的就是这个局面**。

       分离骨干下这两件事必须各跑一次骨干 (策略与价值是两张网);
       共享 trunk 下它们是**同一次前向的两个头** ⇒ 合并成一次 (`PPO::evalLeafShared`)。

       三条不满足就退回原来的两次调用 (一个字节都不变):
         ① 不是共享口径 (`hasSharedTrunk()` 假) 或开关没开;
         ② 该节点的先验已经缓存过 (没有可省的);
         ③ 该节点已经没有未展开着法 (合法集不完整, 算出来的先验与 Z1 的口径不同)。
       ================================================================
    */
    if (fuseLeafEval && azPriorCache && ppo.hasSharedTrunk() &&
        nodeID >= 0 && (std::size_t)nodeID < nodes.size()) {
        AZNode &n = nodes[(std::size_t)nodeID];
        if (!n.priorCached && !n.untriedActionIndices.empty()) {
            std::vector<float> probs;
            float v = 0.0f;
            if (ppo.evalLeafShared(leafStateScratch, n.untriedActionIndices, probs, v)) {
                /*
                   写进 Z1 的缓存。**顺序必须用 `untriedActionIndices` 的原顺序** ——
                   那正是 Z1 在"首次展开"时构造 legalIdx 的顺序 (此时孩子一个都没有),
                   所以这份缓存与"不融合时首次展开算出来的那一份"逐位相同
                   (同一局面、同一集合、同一求和顺序)。
                */
                n.priorActionIndices = n.untriedActionIndices;
                n.priorValues        = probs;
                n.priorCached        = true;
                m_fusedLeafEvals++;
                return blendHandEval((double)v * (double)leafValueScale);
            }
        }
    }
    /*
       [2026-12] `b ≥ 1` ⇒ critic 的 V 权重恰为 0 ⇒ **不做这次 critic 前向**
       （省一半叶子访存：critic 与 actor 各约 47 MB/模拟）。策略先验那条路照旧。
    */
    if (leafHandOnly()) { return blendHandEval(0.0); }
    return blendHandEval((double)ppo.value(leafStateScratch) * (double)leafValueScale);
}

/*
 * blendHandEval - 把手工评估按 leafHandBlend 混进网络叶子值（默认 b=0 = 原样返回）
 *
 * 口径（与 `Chess::evaluate()` 的注释逐条对齐）:
 *   * `evaluate()` 返回的是 **黑方视角** 的子力+位置分（正 = 黑有利）；
 *     ⚠⚠ **量纲是 ±4.5、不是 ~10³**（`Stone::value_*`: 車 0.5 / 马 0.3 / 兵 0.1 …, 加 PST
 *     ≤0.22/子）—— 原先按 ~10³ 取 K=400，使 `tanh(v/K) ≤ 9.9e-3`、手工评估等于没进搜索。
 *     现在默认 K=2.0，与 `stone.h` 的 `REWARD_POTENTIAL_SCALE` 同源（见头文件的修正说明）；
 *   * 搜索需要的是 **叶子走棋方** 视角 ⇒ 红走时取负；
 *   * critic 的 V 在 [−1,1] 量级 ⇒ 用 `tanh(v_hand / leafHandK)` 折到同量纲；
 *   * 终局值（±1/0）**不走这里** —— 它们是真值，混进来等于改规则（与 leafValueScale
 *     的第 1 条口径相同）。
 *
 * b=0 时**直接返回 vNet**（一次乘法都不做），保证默认路径逐位不变。
 */
/*
 * [2026-12-20 Q1] quiesceSearch — 叶子的**只搜吃子**静态搜索（null-window negamax）
 *
 * 与 `ABAgent::quiescenceSearch`（abagent.cpp:200）同一套写法，三处照抄的纪律:
 *   1. `samplePseudo()` 生成、`isLegalMoveInternal()` 只对**吃子**逐个校验
 *      （对几十个安静走法做"走后是否被将"的完整校验是纯浪费）；
 *   2. MVV-LVA 排序（大子先吃、小兵先上），alpha/beta 剪枝；
 *   3. 生成出来的 Step* 一律还给 `Steps::instance()` 对象池（热路径上不泄漏）。
 * 两处与 ABAgent 不同（这是 MCTS 叶子，不是 AB 根）:
 *   * 静止分用 `evaluatePositional()`（若 `leafHandPositional`），与叶子主口径一致
 *     —— 用 `evaluate()` 会让"静止"与"叶子"两份分不同源；
 *   * 每个 q 节点先判 `Chess::getResult()`（将杀/困毙/判和/重复/60 回合），与
 *     `evaluateLeaf` 同口径 —— 否则"吃子吃到把对方将死"会被当成普通吃子。
 *
 * 返回值 = **走子方视角**的原始分（`evaluatePositional()` 单位；吃将/被将杀用 ±kMate）。
 */
/* [2026-12-21 Q1-b] 静止分（走子方视角）；`positional` 选 `evaluatePositional()` / `evaluate()` */
double PPOMCTSAgent::quiesceStandScore(int color, bool positional) const
{
    const double raw = positional ? chess.evaluatePositional() : chess.evaluate();
    return (color == Stone::COLOR_BLACK) ? raw : -raw;
}

double PPOMCTSAgent::quiesceSearch(int color, double alpha, double beta, int depth,
                                   bool positionalInside) const
{
    constexpr double kMate = 1e6;   /* tanh(kMate / K) == 1.0（与终局 ±1 同值） */
    const int res = chess.getResult(color);
    if (res != Chess::RESULT_ONGOING) {
        const int winner = winnerOfResult(res);
        if (winner == Stone::COLOR_NONE) { return 0.0; }
        return (winner == color) ? kMate : -kMate;
    }
    /*
       静止分: 黑方视角 → 走子方视角。
       [2026-12-21 Q1-b] `positionalInside` = 这次吃子搜索**内部**用哪一份分：
         true  = `evaluatePositional()`（Q1 的原样：含 将安全/空间/机动性/士象）
         false = `evaluate()`（材质+PST —— **只让材质决定"吃哪个"**）
       为什么要有这个开关: Q1 的读数（tjong §12.6，八个配置全部变差）提示"取吃子最大值"
       会把 `evaluatePositional()` 里那些**不干净**的局面项一起放大 —— 而局面项是给"根节点静态
       估值"设计的，没打算被当作"哪一步吃子最好"的排序函数。解耦之后，静止分仍是局面评估，
       只有**吃子增量**是纯材质。
    */
    const double raw = positionalInside ? chess.evaluatePositional() : chess.evaluate();
    double stand = (color == Stone::COLOR_BLACK) ? raw : -raw;
    if (depth <= 0) { return stand; }
    if (stand >= beta) { return beta; }
    if (stand > alpha) { alpha = stand; }

    std::vector<Step *> all;
    chess.samplePseudo(color, all);
    std::vector<Step *> caps;
    std::vector<Step *> quiet;
    quiet.reserve(all.size());
    for (Step *s : all) {
        if (s->nextId != Stone::ID_NONE) { caps.push_back(s); } else { quiet.push_back(s); }
    }
    Steps::instance().put(quiet);
    if (caps.empty()) { return alpha; }

    /* 只对吃子做合法性校验（走后自己被将 / 照面） */
    {
        const bool inCheck = chess.isInCheck(color);
        std::vector<Step *> legalCaps, rejected;
        legalCaps.reserve(caps.size());
        for (Step *s : caps) {
            if (chess.isLegalMoveInternal(color, s, inCheck)) { legalCaps.push_back(s); }
            else { rejected.push_back(s); }
        }
        if (!rejected.empty()) { Steps::instance().put(rejected); }
        caps.swap(legalCaps);
    }
    if (caps.empty()) { return alpha; }

    /* MVV-LVA: 先吃大子、先用小子吃 */
    if (caps.size() > 1) {
        auto pieceVal = [](int type) -> int {
            switch (type) {
            case Stone::TYPE_JIANG: return 0;
            case Stone::TYPE_CHE:   return 6;
            case Stone::TYPE_MA:    return 4;
            case Stone::TYPE_PAO:   return 4;
            case Stone::TYPE_SHI:   return 2;
            case Stone::TYPE_XIANG: return 2;
            case Stone::TYPE_BING:  return 1;
            default:                return 1;
            }
        };
        std::vector<int> sc(caps.size(), 0);
        for (std::size_t i = 0; i < caps.size(); i++) {
            Stone *v = chess.stones[caps[i]->nextId];
            Stone *a = chess.stones[caps[i]->id];
            if (v != nullptr && a != nullptr) {
                sc[i] = pieceVal(v->type) * 100 - pieceVal(a->type);
            }
        }
        for (std::size_t i = 0; i + 1 < caps.size(); i++) {
            for (std::size_t j = i + 1; j < caps.size(); j++) {
                if (sc[j] > sc[i]) {
                    std::swap(caps[i], caps[j]);
                    std::swap(sc[i], sc[j]);
                }
            }
        }
    }

    const int other = (color == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    double totalReward = 0.0;
    for (Step *s : caps) {
        chess.moveForward(s, totalReward);
        const double v = -quiesceSearch(other, -beta, -alpha, depth - 1, positionalInside);
        chess.moveBack(s, totalReward);
        if (v >= beta) { Steps::instance().put(caps); return beta; }
        if (v > alpha) { alpha = v; }
    }
    Steps::instance().put(caps);
    return alpha;
}

double PPOMCTSAgent::blendHandEval(double vNet) const
{
    /*
       [2026-12-19 §T4] **加性**模式优先: `leafHandAdd > 0` ⇒ 叶子值 = `V_nn + add·hand`
       （残余分解的推理合成；与下面的凸组合 `(1−w)V + w·hand` 不是一回事）。
       默认 0 ⇒ 走原来的路径, 逐位不变。
    */
    const bool additive = (leafHandAdd > 0.0f);
    if (!additive && !(leafHandBlend > 0.0f)) { return vNet; }
    double w = additive ? 0.0 : (double)leafHandBlend;
    if (w > 1.0) { w = 1.0; }
    /*
       [2026-12] `leafHandPositional`（**默认 true**）: 叶子手工评估用
       `evaluatePositional()`（材质+PST **+ 将安全/空间/机动性/士象完整**）而不是
       `evaluate()`。成本 0.10 → 0.65 µs/叶子（相对每次模拟 ≥100 µs 可忽略）。
       实测（等时 150 ms、配对开局、两侧 b=1.0 K=2.0 c=0.7、头对头）：
       16 局 **87.5%**（t=+5.61）与 24 局 **79.2%**（t=+7.00），并账 40 局 = **82.5%**、
       材料差两批 CI 都整段为正。读数见 `agent_strength_eval_2026_12.md` §12。
    */
    const double s = leafHandPositional ? chess.evaluatePositional() : chess.evaluate();
    /* 黑方视角: 正 = 黑有利 */
    double vSide = (chess.sideToMove == Stone::COLOR_BLACK) ? s : -s;
    /*
       [2026-12-20 Q1] **叶子静态搜索**（`leafQuiesce > 0` 才走这里；默认 0 ⇒ 上面那两行原样执行）。
       为什么在这里而不是在 `evaluateLeaf`: 叶子分只在 `blendHandEval` 这一处产生，把"吃什么
       分"收进同一个函数 ⇒ 不会出现"两个地方各算一份手工评估"。返回值已经是**走子方**视角，
       所以不再做红黑翻转。
    */
    if (leafQuiesce > 0) {
        /*
           [2026-12-21 Q1-b] 两个新的可调项（默认都关 ⇒ 与 Q1 的原样逐位相同）:
             * `leafQuiesceDecoupled`：吃子搜索**内部**改用 `evaluate()`（材质+PST），
               静止分仍是 `evaluatePositional()`；增量按"材质增量"补回静止分。
               ⇒ 解决"取吃子最大值把局面项的噪声一起放大"这个怀疑。
             * `leafQuiesceCap > 0`：把增量**夹在** [0, cap]（原始单位，0.5 ≈ 一个車）。
               ⇒ 解决"每个叶子都被往走子方推、Q 动态范围被压平"这个怀疑。
        */
        const int me = chess.sideToMove;
        const double stand = quiesceStandScore(me, leafHandPositional);
        const bool posInside = !leafQuiesceDecoupled && leafHandPositional;
        const double base0 = leafQuiesceDecoupled ? quiesceStandScore(me, false) : stand;
        const double q = quiesceSearch(me, -2e6, 2e6, leafQuiesce, posInside);
        double delta = q - base0;
        if (delta < 0.0) { delta = 0.0; }   /* stand-pat: 不吃子总是一个选项 */
        if (leafQuiesceCap > 0.0f && delta > (double)leafQuiesceCap) {
            delta = (double)leafQuiesceCap;
        }
        vSide = stand + delta;
    }
    /*
       [2026-12] K 的来源：**默认 = `leafHandK`（2.0，量纲与 `evaluate()` 对齐）**。
       `leafHandKAuto` 现在默认 **false**：它的原始依据（"深搜下 tanh 把量级压平"，来自
       800 模拟下 K=400→5.0% / K=2000→25.0%）在量纲修正后作废 —— 那三格的 tanh 值本来都
       在 1e-3 量级，差别只是平局打破次序。打开它时为 `K = base·sqrt(sims/64)`，
       夹在 [base/8, 8·base]。
       显式给了 `leafHandK`（台架 `--hand-k-ppo-*`）时 `leafHandKAuto` 已被置 false。
    */
    double k = (leafHandK > 1e-6f) ? (double)leafHandK : 2.0;
    if (leafHandKAuto) {
        const double base = (leafHandKBase > 1e-6f) ? (double)leafHandKBase : 2.0;
        double sims = (double)(lastSelectSims > 0 ? lastSelectSims : 64);
        double r = sims / 64.0;
        if (r < 0.25) { r = 0.25; }
        k = base * std::sqrt(r);
        /* 下限按 base 换算（原来是常数 8 —— 那是 KBase=400 时代的数，见头文件） */
        if (k < base / 8.0) { k = base / 8.0; }
        if (k > 8.0 * base) { k = 8.0 * base; }
    }
    const double hand = std::tanh(vSide / k);
    /* [§T4] 加性合成: V_critic(未塑形) + add·Φ_hand */
    if (additive) { return vNet + (double)leafHandAdd * hand; }
    return (1.0 - w) * vNet + w * hand;
}

/*
 * [2026-12-24 P2] **该走子方有没有一步杀** (叶子 mate-1 扩展 / 根层护栏共用的唯一实现)。
 *
 * 做法: 枚举 color 的全部合法着法, 逐个试走, 看 `getResult(对手)` 是不是"我胜"。
 * 一步杀 = **终止态精确判定**, 不是估值近似 —— 这是它与被否掉的 Q1（叶子吃子静态搜索、
 * 9 配置全 No-Go）的根本区别: Q1 把叶子值换成"取吃子最大值"(放大噪声), 这里只回答
 * "这一步是不是直接赢了"(是就 +0.95, 不是就照旧走评估)。
 *
 * ⚠ `chess` 必须原样还原 (搜索用它做树遍历) —— 每步 `moveForward` 之后一定 `moveBack`,
 *   并且 `Steps` 对象池要在拷完 Step 之后立刻 `put` (指针会被复用)。
 */
bool PPOMCTSAgent::hasMateInOneFor(int color)
{
    std::vector<Step *> legal;
    chess.sample(color, legal);
    if (legal.empty()) { return false; }
    std::vector<Step> moves;
    moves.reserve(legal.size());
    for (std::size_t i = 0; i < legal.size(); i++) {
        if (legal[i] != nullptr && legal[i]->valid) { moves.push_back(*legal[i]); }
    }
    Steps::instance().put(legal);      /* 拷完再还池: 指针会被复用 */
    for (std::size_t i = 0; i < moves.size(); i++) {
        double dummy = 0.0;
        chess.moveForward(&moves[i], dummy);
        const int opp = chess.sideToMove;
        /*
           [优化 2026-12-24] **只对"给将军"的着法去数对手的合法着法** —— 一手杀必然是将杀
           (将死的前提是对方被将且无解), 所以先做一次 `isInCheck` 这个便宜的判定,
           不将军的着法直接跳过 `sample` (原来每一手都算 getResult ⇒ 实测 4.6x 墙钟)。
           代价: 会漏掉"困毙"(无棋可走但不是被将) —— 中国象棋里那也算赢, 但极罕见,
           而且它本来就是静态评估能看出来的 (对方无子可动通常伴随子力碾压)。
           口径上记一句: `mate1LeafHits` 因此是**将杀**的计数, 不是"困毙"的。
        */
        bool mate = false;
        if (chess.isInCheck(opp)) {
            std::vector<Step *> resp;
            chess.sample(opp, resp);
            mate = resp.empty();
            Steps::instance().put(resp);
        }
        chess.moveBack(&moves[i], dummy);
        if (mate) { return true; }
    }
    return false;
}

double PPOMCTSAgent::evaluateLeaf(RL::Tensor &leafStateScratch)
{
    const int leafResult = chess.getResult(chess.sideToMove);
    if (leafResult != Chess::RESULT_ONGOING) {
        const int winner = winnerOfResult(leafResult);
        if (winner == Stone::COLOR_NONE) {
            return 0.0;                                   /* 判和 */
        }
        /* 必须按**叶子走棋方**视角给: 此刻 chess.sideToMove 就是叶子的走棋方 */
        return (winner == chess.sideToMove) ? 1.0 : -1.0;
    }
    if (leafHandOnly()) { return blendHandEval(0.0); }   /* b≥1 ⇒ 不必算 critic 的 V */
    encodeState(leafStateScratch);
    return blendHandEval((double)ppo.value(leafStateScratch) * (double)leafValueScale);
}

/*
 * valueOfPosition - 价值探针 (2026-10, 界面的"价值评估"曲线)
 *
 * 与 evaluateLeaf 的差别 (这是它能存在的理由): evaluateLeaf 是**搜索内部**的一步, 它
 * 对终局给真实胜负、非终局才问 critic —— 那是"搜索看到的价值"; 而 EV/校准要的是
 * "**critic 对这个局面**说了什么", 所以这里**不判终局**, 老老实实问网络。
 *
 * 口径: 返回值是**走子方 (color) 视角**的估值 —— 与 z (那一手的真实结果, 同视角)
 * 直接可比。视角搞反会让 EV 掉成负数, 而看起来像"critic 坏了" (见 rl/diag.h 的
 * zFromGameResult)。
 *
 * 棋盘临时换/还原: agent 的 `chess` 是决策用的临时棋盘, 直接改它会留下"AI 在一个
 * 不存在的局面上下棋"这种极难查的状态 —— 与本文件里 BC 的 sampleFrom 同一纪律。
 */
bool PPOMCTSAgent::valueOfPosition(Chess &pos, int color, double &out)
{
    Chess before = chess;
    chess = pos;
    /*
       ⚠ 张量**必须先按维度分配**: `encodeStateFor` 开头是 `state.zero()`, 它对一个
       零尺寸的张量是空操作, 而随后的 `state(idx) = …` 会直接越界写 —— 表现是**整个
       程序在第一次采样的那一刻崩掉**(本轮实测: 界面对局开始几秒后窗口消失, 脚本后面
       所有断言都读不到控件)。本工程在 SAC 那一侧踩过同一个坑 (未分配张量 -> 0xC0000005)。
    */
    RL::Tensor st(STATE_DIM, 1);
    encodeStateFor(color, st);
    const float v = ppo.value(st);
    chess = before;
    if (!std::isfinite((double)v)) {
        return false;               /* NaN 不上曲线 (会把整条折线画没) */
    }
    out = (double)v;
    return true;
}

/* ------------------------------------------------------------------
 *  rootDiag: 把根的访问/Q/先验整理成诊断量 (只读, 2026-09)
 *
 *  为什么这些量值得单独抽出来: 棋力是滞后指标, 而"搜索这一层设计对不对"当场就能看。
 *  尤其是**吃子 vs 退让的 Q 分组** —— 报告里那句"胆小不吃子"在代码层只有这一个
 *  地方能被直接量化。判读口径写进 rl/diag.h 的 Aggregates::print。
 *
 *  三个必须注意的口径:
 *   1. Q 取**负号**换算到根走棋方视角 (子节点存的是它自己走棋方的价值)。
 *   2. 先验在**已展开集合**上重归一后再算熵/KL —— 否则未展开着的概率质量会把
 *      KL 压低, 看起来像"搜索没纠正网络", 而实际原因是"那些着法还没被展开"。
 *   3. `legalCount` 用 legalIndicesOf (未展开 ∪ 已展开), 它等于该节点的**完整**合法集;
 *      用它做分母才是真正的"展开覆盖率"。
 * ------------------------------------------------------------------ */
bool PPOMCTSAgent::rootDiag(RL::Diag::RootDiag &out) const
{
    out = RL::Diag::RootDiag();
    if (m_rootID < 0 || (std::size_t)m_rootID >= nodes.size()) {
        return false;
    }
    const AZNode &root = nodes[(std::size_t)m_rootID];

    /* 完整合法集 (未展开 ∪ 已展开) —— 展开覆盖率的分母 */
    std::vector<int> legal;
    legalIndicesOf(m_rootID, legal);
    out.legalCount = (int)legal.size();

    const std::size_t nc = root.childIDs.size();
    if (nc == 0) {
        return false;                      /* 一次模拟都没跑过: 没有可诊断的东西 */
    }

    std::vector<double> visits(nc, 0.0);
    std::vector<double> priors(nc, 0.0);
    double sumPrior = 0.0;
    for (std::size_t k = 0; k < nc; k++) {
        const int cid = root.childIDs[k];
        if (cid < 0 || (std::size_t)cid >= nodes.size()) {
            continue;
        }
        const AZNode &c = nodes[(std::size_t)cid];
        visits[k] = (double)c.visitCount;
        priors[k] = (double)c.prior;
        sumPrior += (double)c.prior;
        out.totalVisits += c.visitCount;
    }
    if (out.totalVisits <= 0) {
        return false;                      /* 零访问: 分布无意义 */
    }

    std::vector<double> pv(nc, 0.0);
    for (std::size_t k = 0; k < nc; k++) {
        pv[k] = visits[k] / (double)out.totalVisits;
    }
    std::vector<double> pp(nc, 0.0);
    if (sumPrior > 1e-12) {
        for (std::size_t k = 0; k < nc; k++) {
            pp[k] = priors[k] / sumPrior;
        }
    }

    out.children = (int)nc;
    out.expandCoverage = (out.legalCount > 0)
                             ? (double)nc / (double)out.legalCount : 0.0;
    out.topShare = 0.0;
    for (std::size_t k = 0; k < nc; k++) {
        if (pv[k] > out.topShare) { out.topShare = pv[k]; }
    }
    out.visitEntropy = RL::Diag::entropy(pv);
    out.priorEntropy = RL::Diag::entropy(pp);
    out.priorKl = RL::Diag::klDivergence(pv, pp);

    /* ---- 吃子 / 退让 分组 (核心: "搜索是不是怕吃子") ---- */
    const double kNegInf = -std::numeric_limits<double>::infinity();
    double qCapMax = kNegInf;
    double qQuietMax = kNegInf;
    int bestVisits = -1;
    for (std::size_t k = 0; k < nc; k++) {
        const int cid = root.childIDs[k];
        if (cid < 0 || (std::size_t)cid >= nodes.size()) {
            continue;
        }
        const AZNode &c = nodes[(std::size_t)cid];
        /* Q 换算到**根走棋方**视角 (子节点是对手视角 ⇒ 取负) */
        const double q = RL::Diag::qForParent(c.totalValue, c.visitCount);
        /* nextId != ID_NONE 就是吃子 (见 stone.h 的 Step 说明) */
        const bool isCap = (c.step.nextId != Stone::ID_NONE);
        if (isCap) {
            out.captureCount++;
            out.captureVisits += c.visitCount;
            if (q > qCapMax) { qCapMax = q; }
        } else if (q > qQuietMax) {
            qQuietMax = q;
        }
        /* 访问最多的着法是否为吃子: 用严格大于, 与 pickRootChildByVisits 的 argmax 同规则 */
        if (c.visitCount > bestVisits) {
            bestVisits = c.visitCount;
            out.bestIsCapture = isCap ? 1 : 0;
        }
    }
    out.captureVisitShare = (double)out.captureVisits / (double)out.totalVisits;
    out.qCaptureMax = (out.captureCount > 0) ? RL::Diag::safe(qCapMax) : 0.0;
    out.qQuietMax = (qQuietMax != kNegInf) ? RL::Diag::safe(qQuietMax) : 0.0;
    out.valid = true;
    return true;
}

/* ------------------------------------------------------------------
 *  selfCheckReport —— 界面"模型自检"面板的数据源 (2026-09)
 *
 *  为什么这一份报告值得单独写 (面板上其它读数都答不了这些问题):
 *
 *   (a) **损失与自对弈胜率都不能判断"值不值得继续训"** (见 aiagent.h 的契约)。
 *       本 agent 的损失与棋力脱节得尤其厉害: 本工程实测同一份 PPO 权重对 AB 深度 4
 *       是 0 胜 1 和 23 负, 而面板上的损失看着很正常。
 *
 *   (b) 本 agent 是"**完备 MDP**"的那一个 —— 状态里真的带规则上下文 (无吃子进度/
 *       重复次数/被将), 动作是 8100 维**双射**而不是 128 槽哈希。这两条恰恰是
 *       DQN+MCTS 那套老编码的两个已知病灶 (见 dqnmcts_agent.cpp 的自检报告)。
 *       所以这里要把"好"的那一半**明确写出来**: 表示层没有别名、规则历史可观测,
 *       于是"棋力不动"的根因只能在别处 (搜索预算/奖励口径/数据), 不该再回头查编码。
 *
 *   (c) **搜索预算是本 agent 最常见的"白跑"** —— 模拟数不比根的分支数大多少时,
 *       前 #legal 次模拟只是把先验最高的那些孩子各展开一次 (每人恰好 1 次访问),
 *       于是 π_target = "我自己先验前 N 名上的均匀分布", 出招再从这个分布里采样:
 *       搜索对策略目标的信息量是**零**, 目标反而成了一个把先验抹平的算子。
 *       实测口径: 象棋中局根平均 38.7 个合法着法, 20 次模拟 ⇒ 0 次深挖
 *       (推导见 chessboard.cpp 的 BG_TRAIN_SIMS)。这一节是面板里最有用的读数。
 *
 *   (d) 奖励与探索的口径容易"接错线"而看不出来: PBRS 的 Φ 里**已含材质**,
 *       显式材质奖励同时为开就是一次吃子计账两次 (Ng 1999: 中间奖励只留势能差);
 *       根噪声若开在评测路径上, 量出来的棋力就掺了探索噪声、改动前后不可比。
 *       两项都直接印出来 + 一句判读。
 *
 *  **只读**: 全部走 `Chess` 副本与现有树的读数 (rootDiag), 不改任何成员、不动棋盘、
 *  不起新搜索。开销: 一次开局合法着法生成 + 一次 MoE 计数快照, 远低于一帧;
 *  合法着法列表是从 Steps 池里借的, 用完立刻 put 回去。
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------
 *  cellHeatmapReport —— "专家 × 格子" 路由热图 + 路由纯度 (2026-10 第五轮 · 诊断)
 *
 *  为什么需要它 (设计文档 §6.10 一直欠着的那张图):
 *    自检面板原来只有"每专家累计 token 计数"。而 E 个专家**均匀轮流**与"专家真的按
 *    格子分工"在那种读数上完全一样 (都是 1/E 上下) —— 于是"要不要扩到两层 block /
 *    k=2 / E=8"这类决定没有依据, 只能凭感觉加参数。这张 10 行 × 9 列的表能直接看出:
 *      * 哪些格子**总是**走同一个专家 (分工);
 *      * 分工是按棋盘位置出现的 (边兵/中路/九宫), 还是按 token 序号出现的
 *        (后者说明学到的是"光栅位置偏置", 不是棋理);
 *      * 路由纯度明显高于 1/E 才叫分工; 贴着基线的部分就是"没有偏好"。
 *
 *  口径 (三处必须写清, 否则读数会被误读):
 *    * 只统计 **actor** (策略网), 生命周期累计 (`PPO::tokenMoeCellUsage` 的注释解释了
 *      为什么不与 critic 相加);
 *    * 一个 token = 一个格子: 状态是"19 通道 × 10 行 × 9 列"的平面优先展平, 所以
 *      第 t 个 token 对应棋盘 (行 t/9, 列 t%9);
 *    * K>1 时每格一帧有 K 票, 份额按列归一后同义; `.` 的门槛 = 基线 + 10 个百分点。
 *  只读: 一次 vector 拷贝 (T*E 个 long long = 90*4), 不起搜索、不改任何成员。
 * ------------------------------------------------------------------ */
/* ==================================================================
 *  [2026-11 C1] extractBestLine —— 把"最佳变化线"从树里抽出来
 * ==================================================================
 *  做法: 从当前根出发, 每一步挑"访问数最大的**已展开**孩子", 走到底 (上限 maxPlies)。
 *  为什么按访问数而不是按 Q: 与 `pickRootChildByVisits` 的评测口径同源 —— 访问数是
 *  "这条线被多少条模拟验证过", 而单次 Q 是 O(1) 个样本的估值 (critic 未训好时更不可信)。
 *  什么时候会"断": 孩子一个都没展开 (模拟数少于分支数时必然发生) ⇒ 停在那一层,
 *  这不是错, 面板会印出"到第 k 手为止 (该处的孩子尚未展开)"。
 *
 *  只读: 只走 nodes 的下标。**不动棋盘** —— 所以它可以在 selectMove 收尾、棋盘已
 *  恢复成根局面之后调用, 也可以在自检面板里读上一次的快照。
 * ================================================================== */
void PPOMCTSAgent::extractBestLine(int maxPlies)
{
    bestLine.clear();
    if (m_rootID < 0 || (std::size_t)m_rootID >= nodes.size()) {
        return;
    }
    int cur = m_rootID;
    for (int ply = 0; ply < maxPlies; ply++) {
        const AZNode &node = nodes[(std::size_t)cur];
        if (node.childIDs.empty()) {
            break;                      /* 这一层还没展开过孩子 */
        }
        int bestID = -1;
        int bestVisits = -1;
        for (int cid : node.childIDs) {
            if (cid < 0 || (std::size_t)cid >= nodes.size()) {
                continue;
            }
            const int v = nodes[(std::size_t)cid].visitCount;
            if (v > bestVisits) {
                bestVisits = v;
                bestID = cid;
            }
        }
        if (bestID < 0 || bestVisits <= 0) {
            break;                      /* 孩子都零访问: 没有可报告的线 */
        }
        const AZNode &child = nodes[(std::size_t)bestID];
        PvEntry e;
        e.step = child.step;
        e.visits = child.visitCount;
        e.q = child.getQ();             /* 该节点**自己**走棋方视角 */
        e.prior = (float)child.prior;
        bestLine.push_back(e);
        cur = bestID;
    }
}

/* ------------------------------------------------------------------
 *  bestLineReport —— PV 的文本形态 (自检面板 / C6 的"思考说明"基础)
 *
 *  每一行都必须能指回一个下标里的量 (N / Q / P), 不许有"生成出来的解释":
 *  这个面板的读者拿它跟 `rootDiag` 的横截面对账, 两边对不上就说明有 bug。
 * ------------------------------------------------------------------ */
std::string PPOMCTSAgent::bestLineReport() const
{
    if (bestLine.empty()) {
        return std::string("最佳变化: (无 —— 上一次搜索没有展开出可报告的线; "
                           "模拟数少于根的分支数时必然如此)\n");
    }
    std::string out;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "最佳变化 (按访问数选线, 共 %d 手):\n",
                  (int)bestLine.size());
    out += buf;
    for (std::size_t i = 0; i < bestLine.size(); i++) {
        const PvEntry &e = bestLine[i];
        /* 第 0 手是根走棋方视角; 之后逐层换边 —— 面板把两个视角都标出来, 免得读反 */
        const char *side = ((i % 2) == 0) ? "根方" : "对方";
        std::snprintf(buf, sizeof(buf),
                      "  %2d. (%d,%d)->(%d,%d)  N=%-5d Q=%+.3f (%s视角)  P=%.3f%s\n",
                      (int)i + 1, e.step.pos.x, e.step.pos.y,
                      e.step.nextPos.x, e.step.nextPos.y,
                      e.visits, e.q, side,
                      (double)e.prior,
                      (e.step.nextId != Stone::ID_NONE) ? "  (吃子)" : "");
        out += buf;
    }
    return out;
}

/* ==================================================================
 *  [2026-11 C6] decisionNarrative —— 把"为什么走这一手"写成读数
 * ==================================================================
 *  这不是"让模型解释自己"(那需要一个语言模型), 而是把**已经存在的数字**
 *  组织成一句人话: 每一行都必须能在 `rootDiag()` / `bestLine` 里找到同名量。
 *  纪律 (与自检面板其余部分一致): **不许有生成出来的解释** —— 一旦某句话指不回
 *  一个读数, 这句话就会在下次改动后悄悄变成错的。
 *
 *  它回答的问题 (也是读曲线的人最常问的三个):
 *    ① 这一手是"算出来的"还是"网络本来就想走"的?   → N 占比 + KL(访问‖先验)
 *    ② 搜索有没有真的深挖, 还是只把根铺开了一层?     → 展开覆盖率 + 访问熵 + 首选份额
 *    ③ 它敢不敢吃子 (本工程记录过的老毛病) ?         → 吃子份额 + Q(吃子) vs Q(退让)
 * ================================================================== */
std::string PPOMCTSAgent::decisionNarrative() const
{
    std::string out;
    char buf[512];

    if (bestLine.empty()) {
        return std::string("决策说明: (无 —— 上一次搜索没有留下可读的根统计)\n");
    }
    RL::Diag::RootDiag rd;
    const bool haveDiag = rootDiag(rd);

    /* ---- ① 这一手: 访问/价值/先验 ---- */
    const PvEntry &e0 = bestLine[0];
    const double shareOfRoot = (haveDiag && rd.totalVisits > 0)
                                   ? (double)e0.visits / (double)rd.totalVisits
                                   : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "决策说明 (数字均来自 rootDiag / bestLine, 不含任何生成式解释):\n"
                  "  * 走这一手 (%d,%d)->(%d,%d): 访问 N=%d (占根总计 %.1f%%), "
                  "Q=%+.3f (根方视角), 先验 P=%.3f%s\n",
                  e0.step.pos.x, e0.step.pos.y, e0.step.nextPos.x, e0.step.nextPos.y,
                  e0.visits, shareOfRoot * 100.0,
                  /* bestLine 里第 0 项的 q 是**该节点自己**(=根走棋方)视角 */
                  e0.q, (double)e0.prior,
                  (e0.step.nextId != Stone::ID_NONE) ? "  [吃子]" : "");
    out += buf;

    /* ---- 对手最强应手 (PV 第 2 项; 没有就明说"还没搜到那么深") ---- */
    if (bestLine.size() >= 2) {
        const PvEntry &e1 = bestLine[1];
        std::snprintf(buf, sizeof(buf),
                      "  * 对手最强应手: (%d,%d)->(%d,%d)  该子节点被访问 %d 次, "
                      "Q=%+.3f (对方视角)\n",
                      e1.step.pos.x, e1.step.pos.y, e1.step.nextPos.x, e1.step.nextPos.y,
                      e1.visits, e1.q);
        out += buf;
    } else {
        out += "  * 对手最强应手: 尚不可知 —— 选中的那个孩子在**下一层还没展开**"
               " (模拟数不足以把线往下推一层)\n";
    }

    if (!haveDiag) {
        out += "  * 搜索形状/KL/吃子口径: 无 (根的统计还没建立)\n";
        return out;
    }

    /* ---- ② 搜索形状: 是深挖还是只铺开一层 ---- */
    std::snprintf(buf, sizeof(buf),
                  "  * 搜索形状: 展开覆盖 %d/%d 个合法着法 (%.1f%%), 访问熵 %.3f nats, "
                  "首选份额 %.2f\n"
                  "    判读: 覆盖率低 + 首选份额高 = 只铺开一层并早早锁定; "
                  "覆盖率接近 1 且熵高 = 铺得很平、没深挖 (见 BG_TRAIN_SIMS 的说明)\n",
                  rd.children, rd.legalCount, rd.expandCoverage * 100.0,
                  rd.visitEntropy, rd.topShare);
    out += buf;

    /* ---- ③ 搜索纠正网络的程度 ---- */
    std::snprintf(buf, sizeof(buf),
                  "  * 搜索对网络先验的纠正: KL(访问‖先验) = %.3f nats "
                  "(先验熵 %.3f) —— 接近 0 表示搜索几乎原样照抄网络\n",
                  rd.priorKl, rd.priorEntropy);
    out += buf;

    /* ---- ④ 吃子口径 (工程里记录过的"胆小不吃子") ---- */
    std::snprintf(buf, sizeof(buf),
                  "  * 吃子口径: 已展开吃子 %d 个, 拿到 %.1f%% 的访问; "
                  "Q(吃子)最好 %+.3f vs Q(退让)最好 %+.3f; 访问最多的那一手%s吃子\n",
                  rd.captureCount, rd.captureVisitShare * 100.0,
                  rd.qCaptureMax, rd.qQuietMax,
                  rd.bestIsCapture ? "是" : "**不是**");
    out += buf;

    /* ---- ⑤ [2026-11 C7] 思维链档位: "它开着"必须是可见的 ---- */
    /*
       这三项 (复核 / 候选带 / PV) 都会改变决策, 所以"开着还是关着"必须印出来 ——
       否则"这一手为什么和上一手不一样"就无从归因。计数来自 verifyRuns/verifySwaps,
       带宽来自 lastCandidateBand() (搜完 m_band 就清空, 快照是唯一还读得到的地方)。
    */
    std::snprintf(buf, sizeof(buf),
                  "  * 思维链档位: 复核=%s (跑 %lld 次 / 改判 %lld 次, margin=%g; "
                  "最近一次: %d 个候选 x %d 模拟/候选); "
                  "候选带宽=%d (最近一次带内 %d 个); PV=%d 手\n",
                  verifyPass ? "开" : "关",
                  verifyRuns, verifySwaps, (double)verifyMargin,
                  verifyCandsUsed, verifySimsUsed,
                  candidateBand, (int)lastCandidateBand().size(),
                  (int)bestLine.size());
    out += buf;
    /*
       [2026-11-23 V2] 叶子价值缩放: 它直接改变搜索看什么, 所以"缩没缩、缩到多少"
       必须与档位一起印出来 —— 否则同一个 agent 报出两种强度, 没人能归因。
       1.000 是默认口径 (不缩), 与改动前逐位相同。
    */
    std::snprintf(buf, sizeof(buf), "  * 叶子价值缩放: %g (1 = 不缩; 只缩网络值, 不缩终局 ±1)\n",
                  (double)leafValueScale);
    out += buf;
    return out;
}

void PPOMCTSAgent::cellHeatmapReport(std::string &out) const
{
    const int rows = 10;
    const int cols = 9;
    const int T = rows * cols;
    const int E = (tokenMoeE > 0) ? tokenMoeE : 0;
    std::vector<long long> cells;
    ppo.tokenMoeCellUsage(cells);
    if (E <= 0 || (int)cells.size() < T * E) {
        out += "    专家 x 格子 热图: 不适用 (本骨干没有 token 级 MoE, 或还没有任何前向)\n";
        return;
    }
    const double baseline = 1.0 / (double)E;
    const double mark = baseline + 0.10;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "    专家 x 格子 热图 (每格的主导专家下标 0..%d; '.' = 主导份额 < %.0f%%"
                  " = 没有明显偏好; '?' = 该格还没有计数):\n",
                  E - 1, mark * 100.0);
    out += buf;
    double puritySum = 0.0;
    int counted = 0;
    for (int r = 0; r < rows; r++) {
        std::string line = "      ";
        for (int c = 0; c < cols; c++) {
            const int t = r * cols + c;
            long long tot = 0;
            long long best = 0;
            int bi = -1;
            for (int i = 0; i < E; i++) {
                const long long v = cells[(std::size_t)t * E + (std::size_t)i];
                tot += v;
                if (v > best) { best = v; bi = i; }
            }
            if (tot <= 0) {
                line += " ?";
                continue;
            }
            const double share = (double)best / (double)tot;
            puritySum += share;
            counted++;
            if (share >= mark) {
                std::snprintf(buf, sizeof(buf), " %d", bi);
            } else {
                std::snprintf(buf, sizeof(buf), " .");
            }
            line += buf;
        }
        out += line + "\n";
    }
    const double purity = (counted > 0) ? puritySum / (double)counted : -1.0;
    std::snprintf(buf, sizeof(buf),
                  "    路由纯度 (每格主导份额均值) = %.3f | 随机基线 = %.3f (E=%d) ⇒ %s\n",
                  purity, baseline, E,
                  (purity < 0.0) ? "还没有前向"
                  : (purity < baseline * 1.10) ? "**接近随机 = 还没有学到分工** (此时扩 E/K 只会加参数)"
                  : (purity < baseline * 1.40) ? "弱分工 (有一部分格子偏固定专家)"
                  : "有明显分工 (值得继续用这支骨干的结构)");
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "    ⚠ 读法: 纯度是**actor** 的生命周期累计; 与 critic 的路由是两回事 "
                  "(不要拿棋盘级 MoE 的\"一帧只挑 1~2 个\"的口径来读这张表)\n");
    out += buf;
}

std::string PPOMCTSAgent::selfCheckReport() const
{
    char buf[512];
    std::string out;

    /*
       ================= [2026-11 C1] 最佳变化线 (PV) =================
       为什么放在**最前面**: 这一节是这台 agent 唯一一处"它想了什么"的直接读数,
       而下面所有读数 (骨干/覆盖率/路由) 都是横截面。先给人一条线, 再给一堆表。

       口径 (三条, 面板上要能自己检查):
         * 第 0 手就是上一次 `selectMove` 真正走出的那一手 (按访问数选线);
         * `N` 是那一手自己被模拟的次数, `Q` 是**该步走棋方**视角;
         * 线在第 k 手断掉 = 那一层的孩子还没被展开 (模拟数少于分支数时必然发生),
           不是"搜索失败"。
       ⚠ 它记的是"**做出这一手时**所依据的搜索": 之后若 `learnFromSearch` 触发了
       一次更新, 网络权重已变, 而这条线仍是旧权重下的结论 —— 这是正确口径, 别去
       "顺手刷新"它。
    */
    out += bestLineReport();
    out += "\n";
    /*
       [2026-11 C6] "为什么走这一手" —— 与上面的 PV 同一份快照, 只是把读数组装成句子。
       放在最前面的理由与 PV 相同: 下面所有读数都是**横截面**(骨干/覆盖率/路由), 而这两节
       是这台 agent 唯一"它在想什么"的直接证据。每句都必须能指回一个数字 —— 一旦某句
       指不回去, 那句话就会在下次改动后悄悄变成错的 (本工程把这种文字叫"假状态文字")。
    */
    out += decisionNarrative();
    out += "\n";
    /*
       ================= [2026-11-23] 档位一览 (面板必须能一眼看到) =================
       为什么单列一行: 档位/缩放这三件事**直接改变它走哪一手**, 而上面两节 (PV / 说明)
       在"还没走过一手"时是空的 —— 那时候面板上就没法回答"复核开着吗"。
       这一行**恒有内容**, 且全部是**从 agent 自己身上读出来的**字段 (不是口令值):
         * 复核 (C2)     : 实测档开 (锚点 65.0%, 输局 8->4);
         * 候选带宽 (C3) : 实测档 0 (单独开会把 14 个和棋换成 14 个输局);
         * 叶子价值缩放  : 1 = 不缩 (缩到 0.25 与关掉无差别, 见文档 §13)。
       "档位口径代号" (Legacy/Measured) 住在 ChessBoard 里 (它决定 sims 预算),
       所以这里只印**落到这个 agent 身上的实际值** —— 两处各印一份必然漂移。
    */
    std::snprintf(buf, sizeof(buf),
                  "思维链档位: 复核=%s | 候选带宽=%d | 叶子价值缩放=%g | PV=%d 手\n"
                  "  判读: 复核/带宽/缩放都会改变它走哪一手; 预算是 ChessBoard::cotMainSims() "
                  "(Measured 档 = 1280, 旧档 = 1160)\n",
                  verifyPass ? "开" : "关", candidateBand, (double)leafValueScale,
                  (int)bestLine.size());
    out += buf;
    out += "\n";

    /*
       [2026-11 O5] 回合提交读数: `commitEpisode` 调用次数 / 自对弈局数。
       自对弈里**每局恰好提交一次** ⇒ 比值应当 ≈ 1.00; 明显 >1 就是又有一局被提交了两次
       (判和局双提交那笔事故的三条后果 —— 样本重复入池、Φ 叠两层、胜率分母虚高 ——
        一条都不会报错, 只有这个比值能看出来)。
       分母为 0 时只印分子 (还没跑过自对弈)。
    */
    {
        const long long commits = commitCalls();
        const int eps = getTotalEpisodes();
        if (eps > 0) {
            std::snprintf(buf, sizeof(buf),
                          "回合提交: commitEpisode %lld 次 / 自对弈 %d 局 = %.2f 次/局 "
                          "(应当 ≈ 1.00; >1 说明有局被提交两次)\n",
                          commits, eps, (double)commits / (double)eps);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "回合提交: commitEpisode %lld 次 / 自对弈 0 局 (还没跑过自对弈)\n",
                          commits);
        }
        out += buf;
    }

    /* ================= 1. 表示层 (本 agent 是完备 MDP 的那一个) ============ */
    /*
       ---- 先报骨干 (2026-09) ----
       这一个类支撑**两个界面 agent** (AGENT_PPOMCTS / AGENT_PPOMCTS_MLP), 两者的
       参数量、每模拟耗时、每步模拟预算都不同。面板不写清骨干就会张冠李戴 ——
       "同一个名字读数却不一样"会被记到错的账上 (与 SACAZAgent 的自检同一个理由)。
    */
    /*
       ⚠ [2026-10 第五轮] token 级 MoE 骨干**没有**棋盘级 SparseMoE 层, 所以
       `moeExpertCount()/moeTopK()` 恒为 0 —— 直接打出来会变成"专家 0 个", 让面板
       看起来像"这支没有 MoE"。那一行改成报 **token 级的 E/K** (真正的路由粒度),
       下面还有专门的一节报"换了哪几层 block"。
    */
    if (backbone == Backbone::SeqTokenMoe) {
        std::snprintf(buf, sizeof(buf),
                      "骨干: %s | token 级专家 E=%d top-%d (每格各自路由) | 隐层 %d\n",
                      backboneName(backbone), tokenMoeE, tokenMoeK, expertHidden);
    } else if (backbone == Backbone::SeqTokenMoeShared) {
        /*
           [2026-11 O17] 共享 trunk 那一支: 骨干与上面**同一套**, 差别是头怎么接。
           这一行必须把"共享"与两个结构性数字一起印出来 (参数量 / 骨干前向次数) ——
           否则"它到底省了什么"在面板上一个读数也看不到。
        */
        std::snprintf(buf, sizeof(buf),
                      "骨干: %s | token 级专家 E=%d top-%d (每格各自路由) | 隐层 %d | "
                      "**共享 trunk**: 参数 %lld (分离口径 %lld, 约 1/%.2f)\n",
                      backboneName(backbone), tokenMoeE, tokenMoeK, expertHidden,
                      (long long)ppo.paramCount(),
                      (long long)(ppo.sharedTrunk() ? ppo.sharedTrunk()->separateParamCount() : 0),
                      (ppo.sharedTrunk() && ppo.paramCount() > 0)
                          ? (double)ppo.sharedTrunk()->separateParamCount() / (double)ppo.paramCount()
                          : 0.0);
    } else if (backbone == Backbone::SeqPlain) {
        /* [2026-10 第五轮 · 下一步实验] 单 trunk + 共享 FFN: **没有**专家/门控,
           `moeExpertCount()` 恒为 0 —— 打成"专家 0 个"会被读成故障, 所以单列一行。 */
        std::snprintf(buf, sizeof(buf),
                      "骨干: %s | **无专家/无门控** (1 份 seq trunk, 共享 FFN) | token 宽 %d\n",
                      backboneName(backbone),
                      (seqTokDim > 0) ? seqTokDim : expertHidden);
    } else {
        std::snprintf(buf, sizeof(buf), "骨干: %s | 专家 %d 个, topK=%d | 隐层 %d\n",
                      backboneName(backbone), moeExpertCount(), moeTopK(), expertHidden);
    }
    out += buf;
    /*
       ⚠ 这里原来是 `if (MlpExperts) ... else ...` 两分支 —— 加第三/第四种骨干之后它会把
       新骨干错报成 TB 专家 (读数张冠李戴是本工程记过很多次的事), 所以按枚举逐个写清, 不留兜底。
    */
    /*
       [2026-12] **策略目标** (本工程一次名实之辩): 长期被叫作 PPO 的那条路径, 在自对弈上
       其实是**对搜索访问分布的监督蒸馏** (`dL/dz = p − t`, 无 GAE / 无优势, 回报从不进
       actor 的梯度 —— 审计见 selfplay_stall_2026_12.md §1)。界面这 14 支全部是蒸馏。
       这一行**必须印**: 否则"面板上那条 PPO 曲线是谁的曲线"没人说得清。
       两个实现与冻结边界见 chinesechess/docs/ppo_vs_distill_split_2026_12.md。
    */
    out += "  策略目标: ";
    out += ppo.policyObjectiveName();
    out += "\n";
    /*
       [2026-12-26] critic 的用途 (面板必须能回答"critic 现在在不在干活"):
       默认口径下它在决策路径上是 **0 次前向**、优势基线也不用它(搜索根 Q), 只剩
       "截断局末步自举" 一个用途 —— 这个事实以前只能从文档读, 面板上看不出来。
       读数与判据见 agent_strength_eval_2026_12.md §17.5。
    */
    out += "  ";
    out += criticUsageLine();
    out += "\n";
    switch (backbone) {
    case Backbone::MlpExperts:
        out += "  界面 agent 类型 ppo + mcts + alphazero + moe + mlp (AGENT_PPOMCTS_MLP): "
               "MlpExpert (2 层 tanh MLP, 隐层 64) 便宜 ~25x, 容量小 ~21x (2.45 M vs 52.4 M 参数)\n";
        break;
    case Backbone::LayerExperts:
        out += "  实验骨干 (未接界面): Layer<Gelu> 专家 —— **无 MHA**, 每个专家 d²+d 参数\n";
        break;
    case Backbone::SeqExperts: {
        /*
           [2026-10] 真正的序列 Transformer: 读数与前三支**不可比**, 所以口径要写全 ——
           "token 数 / token 宽度 / 头数 / 层数 / 注意力矩阵规模" 缺一个都会被误读。
           [2026-10 第二轮] 这一支**已经接进界面** (AGENT_PPOMCTS, 见 chessboard.cpp 的
           PPOMCTS_BACKBONE), 所以原来那句"实验骨干 (未接界面)"是过期读数, 已改。
        */
        const int dkSeq = expertHidden / (RL::PPO::SEQ_HEADS > 0 ? RL::PPO::SEQ_HEADS : 1);
        std::snprintf(buf, sizeof(buf),
                      "  现役骨干 (界面 AGENT_PPOMCTS): **真正的序列 Transformer** —— %d 个 token "
                      "(每格一个), token 宽 %d, %d 头 (d_k=%d), %d 层, 注意力矩阵 %d x %d\n",
                      RL::PPO::SEQ_LEN, expertHidden, RL::PPO::SEQ_HEADS, dkSeq,
                      RL::PPO::SEQ_BLOCKS, RL::PPO::SEQ_LEN, RL::PPO::SEQ_LEN);
        out += buf;
        out += "    按 key 轴**逐行** softmax + Pre-LN 残差 "
               "(与 TB 专家的单向量外积 + 全局 softmax 是两种东西, 见文档 §10)\n";
        /*
           [2026-10 第二轮] **位置编码是用户可见的口径** (界面用 `2d`), 所以必须报出来:
           它是权重文件自描述的一部分 (非 1d 多一行 POS2D 标记且参数量不同), 换模式必须
           重训; 而"设了却没生效"这类事故在本工程记过很多次 —— 面板是唯一能当场看见
           它的地方 (位参数量 1d 5,760 / 2d 1,216 / rope 0, 所以三个模式在面板上可分)。
        */
        std::snprintf(buf, sizeof(buf), "    位置编码: %s | 专家 dropout: %.3f "
                                        "(模式与权重文件必须一致, 不一致时载入会响亮失败)\n",
                      posModeInUse().c_str(), (double)expertDropoutInUse());
        out += buf;
        break;
    }
    case Backbone::TbExperts:
        out += "  TransformerBlock 专家 (E=4 top-1) —— 旧默认骨干; "
               "界面 AGENT_PPOMCTS 现在走 SeqExperts (序列 Transformer)\n";
        break;
    case Backbone::ConvExperts:
        /*
           [2026-10 第三轮] conv2d+ResNet 专家 (界面 AGENT_PPOMCTS_CONV)。
           这一支的**表示口径**与另外四支都不同 (状态被当成图像而不是词袋), 而且它的
           "hidden" 是**通道数** —— 不写出来就会被按 MLP/seq 的语义误读。
           参数与算力取自 conv_resnet.hpp 的设计读数 (44,275 参数 / 3.97 M MAC 每专家,
           PPO actor = 4 专家 + 门控 + 头 = 819,948), 与 test_conv_resnet 的断言同源。
        */
        std::snprintf(buf, sizeof(buf),
                      "  棋盘图像骨干 (界面 AGENT_PPOMCTS_CONV): conv2d+ResNet 专家 —— "
                      "%d 通道 x 10 行 x 9 列 (+%d 个坐标/区域通道), %d 个残差块, "
                      "1x1 头\n",
                      RL::PPO::CONV_CHANNELS, RL::ConvResNetExpert::COORD_PLANES,
                      RL::PPO::CONV_BLOCKS);
        out += buf;
        out += "    每专家 44,275 参数 / 每次前向约 3.97 M MAC (actor = 819,948 参数; "
               "实测 0.123 ns/MAC)\n";
        out += "    ⚠ 权重**与 tb/mlp/seq 三种骨干都不通用** (参数量与写序都不同): "
               "交叉载入会被结构指纹拒绝, 前缀也另起一个\n";
        break;
    case Backbone::SeqThenMlpExperts:
        /*
           [2026-10 第五轮] 序列 Transformer 提特征 -> 全局摘要适配 -> 稀疏 MoE(MLP 专家)。
           这一支是"新 agent + 新适配方案 + MLP 专家适配"的落点, 面板必须把**哪几段在变**
           写全 (token 宽度 / 块数 / 头数 / 适配层是否在 / 专家 E/topK/隐层) ——
           "同一张面板、读数却对不上"是本工程记过很多次的账。
           ⚠ trunk 在 MoE **外面**: `tbHeadsRequested()` 走的是 MoE 的第 0 个专家
           (MlpExpert → -1), 所以序列读数只能在这里直接报。
        */
        {
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            std::snprintf(buf, sizeof(buf),
                          "  新骨干 (界面 AGENT_PPOMCTS_SEQMLP): 序列Transformer提特征 "
                          "(token 宽 %d, %d 头, %d 层) -> 全局摘要适配 (%s) -> "
                          "稀疏MoE(MLP专家, E=%d top-%d, 隐层 %d)\n",
                          tok, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS,
                          seqAdaptive ? "逐平面均值/最大值 -> 逐平面偏置"
                                      : "关 (对照臂: 纯 seq -> MoE)",
                          moeExpertCount(), moeTopK(), expertHidden);
            out += buf;
            std::snprintf(buf, sizeof(buf),
                          "    位置编码: %s (trunk 在 MoE 外面, 由 PPO::setExpertPosMode "
                          "逐层设置) | 适配层参数: 19*(2*19)+19 = 741/网\n",
                          posModeInUse().c_str());
            out += buf;
            out += "    ⚠ 权重与 tb/mlp/seq/conv 全都不通用 (层类型指纹 + 参数量都不同): "
                   "前缀另起 weights/ppomcts_seqmlp_agent.dat\n";
        }
        break;
    case Backbone::SeqTokenMoe:
        /*
           [2026-10 第五轮] token 级 MoE (`chinesechess/docs/token_moe_design.md`)。
           面板要把"变的是什么"写全: 路由粒度 (每 token 各自 top-k)、E/K、换了哪几层
           block 的 FFN、均衡机制 (loss-free 偏置 / 辅助损失)。否则只看到"又一个骨干",
           而实际上**每一个 token 都在独立选专家** —— 这是与棋盘级 MoE 唯一的差别。
        */
        {
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            std::snprintf(buf, sizeof(buf),
                          "  新骨干 (界面 AGENT_PPOMCTS_TOKMOE): 序列Transformer "
                          "(token 宽 %d, %d 头, %d 层) 的 FFN 换成 token 级 MoE "
                          "(E=%d top-%d, %s), 每 token 各自路由\n",
                          tok, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS,
                          tokenMoeE, tokenMoeK,
                          tokenMoeLastOnly ? "只在最后一层 block" : "每一层 block 都换");
            out += buf;
            std::snprintf(buf, sizeof(buf),
                          "    均衡: loss-free 偏置 (默认开)%s | 每局面前向路由 %d 次 "
                          "(= token 数 x 帧数)\n",
                          tokenMoeAuxCoef > 0.0f ? " + Switch 辅助损失" : "",
                          RL::PPO::SEQ_LEN);
            out += buf;
            {
                std::vector<long long> u;
                ppo.tokenMoeUsage(u);
                if (!u.empty()) {
                    std::string line = "    每专家累计 token 计数: ";
                    for (std::size_t i = 0; i < u.size(); i++) {
                        std::snprintf(buf, sizeof(buf), "%s%lld", (i == 0 ? "" : " / "), u[i]);
                        line += buf;
                    }
                    out += line + "\n";
                }
            }
            /*
               [2026-10 第五轮 · 诊断] **专家 × 格子 的路由图** (设计文档 §6.10)。
               只有总量时, "E 个专家各 1/E" 与 "专家按格子分工" 在读数上完全一样; 这张
               10 行 × 9 列的表才是"分工 vs 噪声"的判据:
                 * 打印的是**每格的主导专家下标** (0..E-1), `.` = 该格的主导份额还不到
                   随机基线 + 10 个百分点 (没有明显偏好);
                 * 第二行给出**路由纯度** = 每格主导份额的平均 —— 随机路由的基线是 1/E
                   (E=4 时 25%), 所以"明显高于 25%"才叫分工;
                 * 口径: 只统计 actor (策略网), 生命周期累计, 多 block 相加 (见 ppo.cpp)。
               面板放它的理由: 这是唯一能回答"专家到底学到了什么"的读数, 也是决定要不要
               扩到"两层 block / k=2 / E=8"的依据 —— 没有它就只是在加参数。
            */
            cellHeatmapReport(out);
            out += "    ⚠ 权重与 tb/mlp/seq/conv/seqmlp 全都不通用 (层类型指纹 + 参数量): "
                   "前缀另起 weights/ppomcts_tokmoe_agent.dat\n";
        }
        break;
    case Backbone::SeqPlain:
        /*
           [2026-10 第五轮 · 下一步实验] **单 trunk + 共享 FFN, 无任何路由**。
           它的读数必须写清"它是一个对照臂" —— 面板上它和 SeqTokenMoe 的差别只有
           "FFN 是共享的那一个还是 E 个专家", 参数/算力/口径全在下面两行:
             * 算力 ≈ token MoE 那一支 (K=1 时 FFN 的 MAC 相同);
             * 参数 = 1 份 seq 专家 (tok-moe 是 E 份) ⇒ 它买的是"容量"而不是"算力"。
           这一句是它存在的全部意义: 没有它, "每格路由值不值"这个问题的对照臂是缺的
           (chinesechess/docs/token_moe_agent_2026_10.md §6.2 第 3 条)。
        */
        {
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            std::snprintf(buf, sizeof(buf),
                          "  对照骨干 (未接界面): 单 trunk 序列Transformer "
                          "(token 宽 %d, %d 头, %d 层) + **共享 FFN, 无任何路由**\n",
                          tok, RL::PPO::SEQ_HEADS, RL::PPO::SEQ_BLOCKS);
            out += buf;
            std::snprintf(buf, sizeof(buf),
                          "    与 token 级 MoE 那一支**只差 FFN**: 算力相同 (K=1 时 FFN 的 MAC "
                          "相同), 参数 = 1 份专家 (tok-moe = %d 份) | 位置编码: %s\n",
                          tokenMoeE, posModeInUse().c_str());
            out += buf;
            out += "    ⚠ 它是**对照臂**: 用来回答\"每格路由 vs 不路由\"(与 tok-moe 比)\n"
                   "       和\"棋盘级路由 vs 无路由\"(与 seq 比)。权重与 seq / tok-moe 都不通用\n";
        }
        break;
    }
    /*
       ---- [2026-10] TB 专家的结构读数 (头口径 / 参数构成) ----
       "请求 16 头、实用 15 头"这件事在修正前**任何读数都不变** (只是慢一点、容量少一点),
       所以这三个数必须打在面板上: 它比读模板参数可靠, 也是 test_ppo_backbone 的断言对象。
    */
    {
        const int hReq = tbHeadsRequested();
        const int hUse = tbHeadsUsed();
        const int hDim = tbHeadDim();
        if (hReq > 0) {
            std::snprintf(buf, sizeof(buf),
                          "  注意力头: 请求 %d / 实用 %d / d_k %d / 注意力元素 %lld\n",
                          hReq, hUse, hDim, tbAttnElements());
            out += buf;
            if (hReq != hUse) {
                std::snprintf(buf, sizeof(buf),
                              "  **警告: 请求 %d 头但只跑了 %d 头 (d_model=%d 不被 %d 整除 ⇒ "
                              "静默降级)** —— 见 rl/ppo.h 顶部的头数口径修正\n",
                              hReq, hUse, STATE_DIM, hReq);
                out += buf;
            }
        }
        long long pa = 0, pf = 0, pl = 0;
        tbExpertParamBreakdown(pa, pf, pl);
        if (pa + pf + pl > 0) {
            const double tot = (double)(pa + pf + pl);
            std::snprintf(buf, sizeof(buf),
                          "  专家参数构成: 注意力 %lld (%.1f%%) / FFN %lld (%.1f%%) / "
                          "LN %lld (%.2f%%)\n",
                          pa, 100.0 * (double)pa / tot, pf, 100.0 * (double)pf / tot,
                          pl, 100.0 * (double)pl / tot);
            out += buf;
        }
    }
    /*
       ---- [2026-10] 优化器的裁剪口径 + 梯度范数 ----
       `clipGrad` 的真实语义是"逐张量梯度归一化到单位长度" (不是裁剪), 而 RMSProp 的逐坐标
       归一又会把整张量的等比缩放抵消掉 ⇒ 换裁剪口径**不是**训练问题的解药 (实测见
       chinesechess/docs/tb_expert_training_2026_10.md §3)。梯度范数默认不采集, 这里宁可说"未采集"
       也不打一个恒为 0 的假数。
    */
    {
        std::snprintf(buf, sizeof(buf), "梯度裁剪: %s",
                      RL::gradClipModeName(gradClipModeValue()));
        out += buf;
        if (gradClipModeValue() == RL::GRAD_CLIP_GLOBAL_NORM) {
            std::snprintf(buf, sizeof(buf), " (上限 %.3g)", (double)gradClipNormValue());
            out += buf;
        }
        if (trackGradNormEnabled()) {
            std::snprintf(buf, sizeof(buf), " | 最近一次梯度范数: actor %.4g / critic %.4g\n",
                          actorGradNorm(), criticGradNorm());
        } else {
            std::snprintf(buf, sizeof(buf),
                          " | 梯度范数: 未采集 (trackGradNorm=off, 见 rl/ppo.h 的说明)\n");
        }
        out += buf;
    }
    std::snprintf(buf, sizeof(buf),
                  "表示: 状态 %d 维 = %d 平面 x %d 格\n", STATE_DIM, PLANES, CELLS);
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "  平面 0..%d: %d 类棋子 x {己方, 对方} (规范视角) | %d: 被对方攻击"
                  " | %d: 己方子被攻击\n",
                  PIECE_PLANES - 1, PIECE_TYPES, PLANE_ATTACKED, PLANE_UNDER_ATTACK);
    out += buf;
    std::snprintf(buf, sizeof(buf),
                  "  平面 %d/%d/%d: 规则上下文 无吃子进度 / 重复次数 / 被将"
                  " (同一标量铺满 90 格)\n",
                  PLANE_HALFMOVE, PLANE_REPEAT, PLANE_CHECK);
    out += buf;
    out += "  规则上下文**可观测** (本编码与旧 90 维编码的分水岭): 同一盘面的第 2 次"
           "与第 3 次出现编码不同, 而第 3 次直接判和\n";
    out += "  旧 90 维编码 (每格一个子力值) 下这两者逐字节相同 => V(s) 不是 s 的函数,"
           " 判和规则网络读不到\n";
    out += "  规范视角: 轮到黑方时 x -> 9-x (canonicalCell/mirrorCell/mirrorPlanes),"
           " 红黑共用同一套权重\n";
    std::snprintf(buf, sizeof(buf),
                  "动作: %d 维 = %d x %d 的 (from, to), actionIdx = from*%d + to\n",
                  ACTION_DIM, CELLS, CELLS, CELLS);
    out += buf;
    out += "  与棋子 id 无关 (id 会随吃子回收复用, 用它做索引会让同一个走法漂移)\n";

    /*
       动作编码的**双射验证**: 在"标准开局"这份**确定性**样本上数一遍 —— 与当前棋盘
       和训练进度都无关, 所以面板一打开就有数 (老编码的"动作别名"只能靠对局累计统计,
       训练期间一直显示 0)。用的就是生产路径那一份 `stepToActionIdx` (已标 const),
       而不是在这里重抄公式 —— 重抄一遍等于验证了个假的。
    */
    int openingLegal = 0;
    int openingDistinct = 0;
    int mirrorInvolutive = 0;
    {
        /* 只读副本: GUI 线程上绝不能碰 this->chess (搜索线程可能正在用它) */
        Chess probe(chess);
        probe.reset();
        std::vector<Step *> legal;
        probe.sample(probe.sideToMove, legal);

        openingLegal = (int)legal.size();
        std::vector<int> idx;
        idx.reserve(legal.size());
        for (std::size_t i = 0; i < legal.size(); i++) {
            const int a = stepToActionIdx(*legal[i], probe.sideToMove);
            idx.push_back(a);
            /* 镜像自反 (mirrorCell 自反 ⇒ 两次镜像回到原值): 双向无别名的旁证 */
            if (mirrorActionIdx(mirrorActionIdx(a)) == a) {
                mirrorInvolutive++;
            }
        }
        /* 着法列表是从 Steps 池借的, 必须还回去 (不还就是池子泄漏) */
        Steps::instance().put(legal);

        std::sort(idx.begin(), idx.end());
        openingDistinct = (int)(std::unique(idx.begin(), idx.end()) - idx.begin());
    }
    if (openingLegal > 0) {
        std::snprintf(buf, sizeof(buf),
                      "动作编码: 双射 (开局 %d 个合法着法 -> %d 个动作下标, %s)"
                      " | 镜像自反 %d/%d\n",
                      openingLegal, openingDistinct,
                      (openingDistinct == openingLegal) ? "无别名" : "**有别名: 编码坏了**",
                      mirrorInvolutive, openingLegal);
        out += buf;
    } else {
        /* 开局位置不可能没有合法着法; 真出现说明棋局生成坏了, 说清楚而不是印 0 别名 */
        out += "动作编码: 双射 (开局合法着法数为 0, 没法在这份样本上验证"
               " —— 检查 sample/reset)\n";
    }
    out += "  对照: 旧 128 槽哈希 (id*37 + x*13 + y*7) % 128 —— 全空间 2880 种走法挤进"
           " 128 个槽位 (平均 22 个/槽); 开局实测 44 个合法着法只落在 38 个槽位上 (挤掉 6 个),"
           " 策略目标被摊平到错误槽位\n";

    /* ================= 2. 根搜索诊断 (面板里最有用的读数) ============ */
    /*
       只在**已有树**时读 (currentRoot() < 0 = 本进程还没走过一手)。rootDiag 自己会
       再挡一次 (无树/零访问返回 false), 这里两层都留着 —— 它被 GUI 线程调用, 而树
       是搜索线程写过的, 宁可多判一次也不能读越界。
    */
    if (currentRoot() < 0) {
        out += "根搜索: 还没有搜索数据 (本进程还没走过一手)\n";
    } else {
        RL::Diag::RootDiag d;
        if (!rootDiag(d) || d.children <= 0 || d.totalVisits <= 0) {
            out += "根搜索: 有树, 但一个孩子都还没展开 (或零访问), 没有可判读的分布\n";
        } else {
            /* 不可能的取值一律夹回合法区间, 免得面板上出现 >1 的"份额" */
            double topShare = d.topShare;
            if (!(topShare >= 0.0)) { topShare = 0.0; }        /* 顺手挡掉 NaN */
            if (topShare > 1.0) { topShare = 1.0; }
            std::snprintf(buf, sizeof(buf),
                          "根搜索: 孩子 %d/合法 %d (覆盖 %.2f) | ΣN %d | top1 份额 %.2f"
                          " | 访问熵 %.2f nats | KL(访问||先验) %.2f\n",
                          d.children, d.legalCount, d.expandCoverage, d.totalVisits,
                          topShare, d.visitEntropy, d.priorKl);
            out += buf;

            /* ---- (i) ΣN vs 分支数: 这一条直接决定"搜索有没有给出信息" ---- */
            const int deep = d.totalVisits - d.children;
            if (deep <= 0) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: ΣN %d <= 分支数 %d -> 每个孩子平均只有 %.2f 次访问,"
                              " 访问分布退化成\"自己先验前 %d 名的均匀分布\" ⇒ 搜索对"
                              "策略目标零信息\n",
                              d.totalVisits, d.children,
                              (double)d.totalVisits / (double)d.children, d.children);
                out += buf;
                out += "        (这就是 BG_TRAIN_SIMS 从 20 提到 400 的那个病: 20 次模拟"
                       "对 38.7 个分支 = 0 次深挖; 深挖余量 = ΣN − 分支数)\n";
            } else if (deep < d.children) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: ΣN %d 只比分支数 %d 大 %d 次 -> 目标仍以\"每孩子"
                              "一次\"的均匀分布为主, 搜索只贡献了一点点信息 (深挖余量 %.0f%%)\n",
                              d.totalVisits, d.children, deep,
                              100.0 * (double)deep / (double)d.totalVisits);
                out += buf;
            } else {
                std::snprintf(buf, sizeof(buf),
                              "  判读: ΣN %d 远大于分支数 %d -> 有真正的深挖"
                              " (余量 %d 次, 占 %.0f%%)\n",
                              d.totalVisits, d.children, deep,
                              100.0 * (double)deep / (double)d.totalVisits);
                out += buf;
            }

            /* ---- (ii) top1 份额 > 0.7 = 过早锁定 (阈值同 rl/diag.h 的仪表盘) ---- */
            if (topShare > 0.70) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: top1 份额 %.2f > 0.70 -> 过早锁定 (其余候选的 Q"
                              "基本没被更新, 深挖都花在一个着法上了)\n",
                              topShare);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "  判读: top1 份额 %.2f <= 0.70 -> 没有过早锁定\n", topShare);
            }
            out += buf;

            /* ---- (iii) KL(访问||先验) ≈ 0 = 搜索只是在复现先验 (白跑) ---- */
            if (d.priorKl < 0.05) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: KL %.3f ≈ 0 -> 搜索没纠正网络 (目标只是在复现"
                              "先验, 这一手白跑)\n",
                              d.priorKl);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "  判读: KL %.3f 明显 > 0 -> 搜索给出了先验之外的信息"
                              " (这正是它该干的活)\n",
                              d.priorKl);
            }
            out += buf;

            /* ---- (iv) 展开覆盖率 < 1 = 有合法着法整局拿不到 Q ---- */
            if (d.expandCoverage < 0.999 && d.legalCount > d.children) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: 覆盖 %.2f < 1 -> 还有 %d 个合法着法从未被展开"
                              " (低先验着法拿不到自己的 Q, 正是根噪声要救的那件事)\n",
                              d.expandCoverage, d.legalCount - d.children);
                out += buf;
            } else {
                std::snprintf(buf, sizeof(buf),
                              "  判读: 覆盖 %.2f -> 全部合法着法都被展开过 (先验没有把"
                              "任何着法挡在门外)\n",
                              d.expandCoverage);
                out += buf;
            }

            /* ---- (v) 访问熵 vs 均匀上界 ln(children): 分布有多尖 ---- */
            if (d.children > 1) {
                const double hUniform = std::log((double)d.children);
                std::snprintf(buf, sizeof(buf),
                              "  判读: 访问熵 %.2f nats / 均匀上界 ln%d=%.2f (占 %.0f%%)"
                              " -> %s\n",
                              d.visitEntropy, d.children, hUniform,
                              (hUniform > 1e-9) ? 100.0 * d.visitEntropy / hUniform : 0.0,
                              (d.visitEntropy < 0.3 * hUniform)
                                  ? "分布很尖, 访问集中在少数候选" : "没有异常集中");
                out += buf;
            }

            /* ---- (vi) 吃子 vs 退让: rl/diag.h 点名的"胆小"核心读数 ---- */
            if (d.captureCount > 0) {
                const double qGap = d.qCaptureMax - d.qQuietMax;
                std::snprintf(buf, sizeof(buf),
                              "  搜索偏好: 吃子着法访问份额 %.2f | Q(吃子)max %.3f -"
                              " Q(退让)max %.3f = %+.3f%s\n",
                              d.captureVisitShare, d.qCaptureMax, d.qQuietMax, qGap,
                              (qGap < -0.02)
                                  ? "  <- 为负: 搜索认为吃子不如退让 (\"胆小不吃子\")"
                                  : "");
                out += buf;
            }
        }
    }

    /* ================= 3. 训练 / 规格口径 ============ */
    std::snprintf(buf, sizeof(buf),
                  "训练口径: c_puct=%.3f | gamma=%.3f | lr=%.4g | 回放 %d/批 x %d epoch"
                  " | 镜像增广=%s | 稀疏策略头=%s | 优化器=%s\n",
                  (double)c_puct, (double)gamma, (double)learningRate,
                  replayBatchSize, replayEpochs,
                  mirrorAugment ? "开" : "关", sparsePolicyHead ? "开" : "关",
                  ppo.useAdam ? "Adam(b1=0.9,b2=0.95)" : "RMSProp");
    out += buf;
    /* [2026-11 M1] 打开了 Adam 却走共享 trunk ⇒ 那几步实际是 RMSProp, 必须可见 */
    if (ppo.useAdam && ppo.adamSharedTrunkFallbacks() > 0) {
        std::snprintf(buf, sizeof(buf),
                      "  ⚠ 优化器: 已开 Adam, 但有 %lld 步走**共享 trunk**(暂不支持) ⇒ 实际 RMSProp\n",
                      ppo.adamSharedTrunkFallbacks());
        out += buf;
    }
    /*
       ---- [2026-11 D0.1] 数据利用: R 与池年龄 ----
       为什么必须印出来: "一条样本被学了几次"= `batch × epochs × learnSteps / 每轮新增`，
       而三条路径上它分别是 ~1.07 / ~128 / ~1~2，相差两个数量级。这个数以前**完全不显示**，
       于是"加高数据利用效率"的改动既无法对账、也无法归因。
       判读: R≈1 表示每份数据只被看一次（当前后台训练的口径），R≥4 才谈得上"复用"；
       年龄是"抽到它时它已经多老了"（单位=入池条数），桶宽 2 倍 ⇒ 只给上界。
    */
    std::snprintf(buf, sizeof(buf),
                  "数据利用: 入池 %lld 条 / 抽取 %lld 次 ⇒ R=%.2f | 池 %zu/%zu"
                  " | 年龄(入池条数) 中位<=%.0f, 90%%<=%.0f | 设备批 %lld 次 | 近窗 %.1f%%\n",
                  ppo.replayAdds(), ppo.replayDraws(), ppo.reuseFactor(),
                  ppo.replaySize(), ppo.replayCapacity,
                  ppo.ageQuantile(0.5), ppo.ageQuantile(0.9), ppo.gpuLearnSteps(),
                  ppo.recentDrawShare() * 100.0);
    out += buf;
    /*
       [2026-11 D6/D7/S1] 抽样与池的口径 —— 三件事一起印, 因为它们的读法互相牵连:
         * 局面重复率 (S1): 池里有多少条是同一局面的复本。它同时回答
           "D6 的加权能不能分散开"与"S2 的书值不值得做"（实测 1.8% ⇒ 不做）;
         * 信息量拒绝 (D6): 0% ⇒ 要么没开（界面默认关），要么权重恒等（等价于没做）;
         * 封顶跳过 (D7): 0 ⇒ 池里没有样本被抽到上限 ⇒ 上限没起作用（正常池就该是 0）;
           忽然很大 ⇒ 池相对 draws 太小（正是要防的小池过拟合），同时说明"上限真的在拦"。
    */
    std::snprintf(buf, sizeof(buf),
                  "  抽样口径: 局面重复率 %.1f%% (不同 %lld/%lld) | 信息量拒绝 %.1f%%"
                  " | 封顶跳过 %lld 次 (上限 %d, %s)\n",
                  ppo.duplicateShare() * 100.0, ppo.distinctStates(), ppo.replayAdds(),
                  ppo.infoRejectShare() * 100.0, ppo.capSkips(), ppo.reuseCap,
                  (ppo.reuseCap > 0) ? "启用" : "关");
    out += buf;
    if (ppo.gpuLearnSteps() > 0) {
        /*
           [2026-11 Q5] 设备批路径的口径警告 —— 这一条是**读代码看出来的**, 不是猜:
           `learnFromReplayGpu` (rl/ppo.cpp) 把样本按 `state + 稠密 8100 维 target` 上传,
           **从不读 `legalIdx` 也从不读 `oldProb`** ⇒ 它学的是"全量 softmax + 纯交叉熵"
           (R2 之前的老口径), 而 CPU 路径学的是"合法列 masked softmax (Z≡1) + 裁剪代理目标"。
           两者是**两个不同的学习问题**, 而界面默认就走设备那条 (`CHESS_GPU_TRAIN` 未设时开)。
           所以: 面板上这一行不是优化建议, 是"这次的读数属于哪一套口径"的判据。
        */
        out += "  ⚠ 口径: 本次有更新走了**设备批**路径 ⇒ 那几步没有 legalIdx 掩码也没有信任域"
               "（全量 8100 softmax + 纯交叉熵）。与 CPU 路径的读数不可直接比较，见 Q5\n";
    }
    if (ppo.replayDraws() > 0 && ppo.reuseFactor() < 2.0) {
        out += "  判读: R<2 ⇒ 每份数据平均只被学一次（回放池在当队列用）。"
               "加 `reuseTarget`/`learnStepsPerEpisode` 是唯一能改变它的阀门"
               "（见 chinesechess/docs/optimization_master_plan_2026_11.md D2）\n";
    }
    /*
       ---- [2026-11 Q6] 设备与口径 ----
       一行说明"这次在哪算"。判读: 只要有 `设备批 N 次 > 0`, 那 N 次就是**另一套口径**
       (全量 8100 softmax + 纯交叉熵), 与 CPU 路径的 loss / 信任域读数不可混比。
    */
    std::snprintf(buf, sizeof(buf),
                  "设备: %s | 设备学习=%s | 已走设备批 %lld 次\n",
                  m_gpuDevice.c_str(), ppo.gpuLearningEnabled() ? "开" : "关",
                  ppo.gpuLearnSteps());
    out += buf;
    /*
       [2026-11 Q5] 打开了设备学习却一次都没走设备 —— 必须说出原因。
       以前这条回退是**静默**的 ("设备不可用"只在 CHESS_GPU_TRACE 时打到 stderr),
       于是"为什么这一支没变快"只能靠猜; 更糟的是它同时意味着**口径换了一套**。
    */
    if (ppo.gpuLearningEnabled() && ppo.gpuLearnSteps() == 0) {
        out += "  回退原因: ";
        out += ppo.lastGpuBailReason().empty() ? std::string("(还没学过, 无记录)")
                                               : ppo.lastGpuBailReason();
        out += "  ⇒ 本次走 CPU 口径 (合法列 masked softmax + 信任域)\n";
    } else if (ppo.gpuLearnSteps() > 0) {
        out += "  ⚠ 那些设备批学的是**稠密 8100 softmax + 纯交叉熵**, 与 CPU 口径不同 (见 Q5)\n";
    }
    /*
       ---- [2026-11 D0.3] 信任域: 被裁掉的坐标/样本 ----
       判读: `全裁样本` > 0 就是"这些 draw 只付了前向+反向的钱"。它是 R 的**另一端**：
       把 R 提上去、却让一半 draw 被裁成零梯度，收益会互相抵消。
    */
    std::snprintf(buf, sizeof(buf),
                  "信任域: clip 坐标 %.1f%% | 全裁样本 %.1f%%（参与 ratio 的样本 %lld 条）\n",
                  ppo.clipFraction() * 100.0, ppo.fullyClippedShare() * 100.0,
                  ppo.ratioSamples());
    out += buf;
    if (sparsePolicyHead) {
        out += "  判读: 稀疏策略头=开 -> 先验是\"合法集上归一\"的概率, 比全量 p_full 大 1/Z 倍;"
               " PUCT 的 U 项对 P 线性, 于是等价于 c_puct/Z (A/B 用 sparsePolicyHead=false)\n";
    } else {
        out += "  判读: 稀疏策略头=关 -> 先验直接用原始 p_full (合法集上的质量 Z 没被除掉),"
               " 探索项比稀疏路径弱 1/Z 倍: 这是 R1 之前的口径\n";
    }

    std::snprintf(buf, sizeof(buf),
                  "奖励 (PBRS): 势能塑形=%s alpha=%.2f%s | 显式材质奖励=%s | 截断自举=%s"
                  " | 混合池材质补齐=%s\n",
                  potentialShaping ? "开" : "关", (double)shapingAlphaEffective(),
                  greedyKill ? " (贪婪口径: 取自 greedyShapingAlpha)" : "",
                  materialRewardEnabled ? "开" : "关",
                  truncationBootstrap ? "开" : "关",
                  mixedOpponentMaterialDelta ? "开" : "关");
    out += buf;
    /*
       ---- [2026-11 防黑客] 塑形衰减 + 和棋惩罚 ----
       为什么必须在面板上印出来: 这两个旋钮**不进权重文件** (它们是训练口径), 所以
       "存盘/读盘"看不出某一支到底开着没开 —— 与档位 (verifyPass) 同一类问题。
       而且它们正是"放大奖励"的安全阀: 只放大不衰减 = 长期优化塑形项而不是赢棋。
    */
    std::snprintf(buf, sizeof(buf),
                  "奖励 (防黑客): 塑形衰减=%s (已练 %d 局, 当前 α=%.3f -> 终点 %.2f, 窗口 %d 局)"
                  " | 和棋值=%.4f (终局量级的 %.0f%%)\n",
                  (shapingDecayEpisodes > 0) ? "开" : "关",
                  totalEpisodes, (double)shapingAlphaEffective(),
                  (double)shapingAlphaTo, shapingDecayEpisodes,
                  (double)drawTerminalValue(), (double)(drawRewardFraction * 100.0f));
    out += buf;
    if (shapingDecayEpisodes > 0 && shapingAlphaTo <= 0.0f) {
        out += "  ⚠ 判读: 退火**终点是 0** ⇒ 训练后期稠密信号被整个关掉 (安静着法零信号)。\n"
               "     建议退到 1.0 (默认口径), 不要退到 0 —— 见 chinesechess/docs/kill_reward_densification_2026_11.md\n";
    } else if (shapingDecayEpisodes > 0) {
        out += "  判读: 衰减中 —— α 是**非平稳**的 (critic 在追一个移动的尺度), 所以窗口不能短于"
               " critic 的跟随速度\n";
    } else if (drawRewardFraction != 0.0f) {
        out += "  判读: 和棋惩罚开着, 但**没有衰减** ⇒ 放大后的塑形会一路留到最后;"
               " 建议与塑形衰减一起用\n";
    } else {
        out += "  判读: 两道防线都关 = 与改动前逐位相同 (和棋仍为 0, α 不退火)\n";
    }
    if (!potentialShaping || shapingAlphaEffective() <= 0.0f) {
        out += "  判读: 塑形关闭或 α=0 -> 价值目标只剩 材质 + gamma*maxQ 这条基线"
               " (这是 A/B 对照口径, 不是默认)\n";
    } else if (materialRewardEnabled) {
        out += "  判读: Φ=tanh(evaluate/2) 里**已含材质**, 显式材质奖励又为开 ⇒ 一次吃子"
               "被计账两次 (Ng 1999: 中间奖励只留势能差); materialRewardEnabled=false 是那个对照\n";
    } else {
        out += "  判读: 材质只由 Φ 承担 (标准做法), 显式项只剩每步代价; 任意 α 都是状态"
               "函数, 保持策略不变性, 可退火\n";
    }
    /*
       ---- [2026-11] 贪婪杀敌口径的读数 (只对 AGENT_PPOMCTS_MLP_KILL 有内容) ----
       为什么必须在自检里印出来: 这一支与 mlp/mlp-cot **结构完全相同**、权重文件只差前缀,
       于是"它到底吃的是哪一套奖励"在面板上唯一的可读证据就是这几行。默认口径下
       greedyKill=false, 这里只印一句"关", 老 agent 的报告逐字不变。
    */
    if (greedyKill) {
        std::snprintf(buf, sizeof(buf),
                      "奖励 (贪婪杀敌): 开 | 材质系数=%.2f (默认口径 %.2f) | 每子另加=%.2f"
                      " | 终局缩放=%.2f | 势能里位置权重=%.2f | 势能强度 α=%.2f\n",
                      (double)greedyMaterialCoef, (double)REWARD_MATERIAL_COEF,
                      (double)greedyCaptureBonus, (double)greedyTerminalScale,
                      (double)greedyPosWeight, (double)greedyShapingAlpha);
        out += buf;
        std::snprintf(buf, sizeof(buf),
                      "  判读: 吃車 %.2f / 吃馬炮 %.2f / 吃兵 %.2f / 赢一盘 %.2f "
                      "⇒ 吃車+吃馬 ≈ %.1f 个赢盘; 势能 Φ=%s\n",
                      (double)(greedyMaterialCoef * Stone::value_che + greedyCaptureBonus),
                      (double)(greedyMaterialCoef * Stone::value_ma + greedyCaptureBonus),
                      (double)(greedyMaterialCoef * Stone::value_bing + greedyCaptureBonus),
                      (double)greedyTerminalScale,
                      (double)((greedyMaterialCoef * (Stone::value_che + Stone::value_ma)
                                + 2.0 * greedyCaptureBonus)
                               / (greedyTerminalScale > 0.0f ? greedyTerminalScale : 1.0f)),
                      (greedyPosWeight <= 0.0f) ? "tanh(纯材质差/2) (无将安全/位置项)"
                                                : "位置+材质的加权混合");
        out += buf;
        /*
           [2026-11 调优] 稠密化的**根因读数**: 势能的位置/将安全项是唯一逐手变化的成分。
           它一旦被置 0, Φ 在两次吃子之间是常数 ⇒ ΔΦ=0 ⇒ 安静着法零信号 (与稀疏的材质
           奖励没有区别)。实测 (probe_kill_reward [C]): 位置权重 0 → 0.0%, 位置权重 1 →
           100%。所以这里直接把它印成一句判读, 面板上就能发觉"这一支的稠密化被关掉了"。
        */
        if (greedyPosWeight < 1.0f) {
            out += "  判读: **位置权重 < 1** ⇒ Φ 只在吃子时跳变, 安静着法零信号"
                   " (稠密化失效); 界面口径是 1.0\n";
        } else {
            out += "  判读: 位置权重 = 1 ⇒ Φ 与默认口径同一份 (逐手变化), 稠密信号完整;\n"
                   "        贪婪口径只改了**材质/终局的相对权重**与**α 的放大倍数**\n";
        }
        out += "  判读: 终局缩放只乘\"真实胜负/自举值\", 不乘 PBRS 边界项 Φ(s_end+1) ——"
               " 混在一起缩就不是严格的势能塑形\n";
    } else {
        out += "  奖励 (贪婪杀敌): 关 (默认口径, 与 mlp / mlp-cot 逐位相同)\n";
    }
    if (mixedOpponentMaterialDelta) {
        out += "  判读: 混合池材质补齐=开 -> 对手那一手造成的**学习方**材质变化已折进上一手"
               "的奖励, 且势能重测到对手应完之后 (奖励与势能同区间); 纯自对弈不受影响\n";
    } else if (m_mixedOpponents) {
        out += "  判读: 混合池开着而材质补齐=关 -> 学习方回报里**缺了\"对手吃我的子\"**这一项"
               " (对手的手不进轨迹), 稠密回报系统性偏高; 这是 A/B 的对照臂\n";
    }

    std::snprintf(buf, sizeof(buf),
                  "根噪声: rootNoise=%s alpha=%.2f eps=%.2f 仅前 %d 手 | 评测路径"
                  " evalRootNoise=%s\n",
                  rootNoise ? "开" : "关", (double)rootNoiseAlpha, (double)rootNoiseEps,
                  rootNoiseMoves, evalRootNoise ? "开" : "关");
    out += buf;
    if (evalRootNoise) {
        out += "  判读: 评测路径也加噪 = 只该用于诊断 A/B; 生产对局必须关, 否则量出来的"
               "棋力掺了探索噪声、改动前后不可比\n";
    } else {
        out += "  判读: 只有自对弈取数据加噪 (eps 按手数退火到 0), 评测/对局不加 ->"
               " 棋力读数不含探索噪声\n";
    }

    std::snprintf(buf, sizeof(buf),
                  "树复用: %s | ttMaxDepth=%d | 置换表 %llu 条 | 命中 %lld 次 / 共创建"
                  " %lld 个节点\n",
                  treeReuse ? "开" : "关", ttMaxDepth,
                  (unsigned long long)ttSize(), ttReuseHits(), ttNodesCreated());
    out += buf;
    if (!treeReuse) {
        out += "  判读: 每 ply 从零重搜 (改动前的口径), 搜索成本白扔; 打开才有"
               " ELF/Leela 那种跨 ply 累积的策略目标\n";
    } else if (ttReuseHits() == 0) {
        out += "  判读: 还没命中过 (每局首次取根必然如此) -> 整局都不涨才说明复用没生效\n";
    } else {
        out += "  判读: 落子到达的局面就是上一棵树的孩子 (自对弈里 100% 可达), 统计与"
               "先验跨 ply 继续用 -> 等模拟数下 π 目标更尖\n";
    }

    /*
       ---- ★Z1: 节点先验缓存 (2026-10 第五轮) ----
       "未命中"就是**真的做了一次骨干前向的节点数** (≈ 被展开过的节点数 D),
       "命中"就是被省掉的重复前向次数。一次决策的骨干前向数从 2N 降到 N + D
       (N = 模拟次数) ⇒ 这个比值就是那一项收益的读数, 不必靠猜。
    */
    const long long cacheHits   = azPriorCacheHits();
    const long long cacheMisses = azPriorCacheMisses();
    std::snprintf(buf, sizeof(buf),
                  "先验缓存 (★Z1): %s | 命中 %lld / 未命中 %lld (未命中 ≈ 被展开过的节点数)\n",
                  azPriorCache ? "开" : "关", cacheHits, cacheMisses);
    out += buf;
    if (!azPriorCache) {
        out += "  判读: 关 -> 每次展开都重算该节点的策略前向 (改动前口径, 这是 A/B 的对照臂)\n";
    } else if (cacheHits + cacheMisses == 0) {
        out += "  判读: 还没搜索过 (计数为零 = 没跑, 不是没生效)\n";
    } else {
        std::snprintf(buf, sizeof(buf),
                      "  判读: 命中率 %.1f%% -> 每次模拟的骨干前向从 2 次降到 1 + D/N 次"
                      " (D=%lld, N=模拟次数); 决策应与 azPriorCache=false 逐位相同\n",
                      (double)cacheHits * 100.0 / (double)(cacheHits + cacheMisses),
                      cacheMisses);
        out += buf;
    }

    /*
       ---- ★Z2 (2026-11 O17): 叶子估值与前向融合 (只有共享 trunk 才有意义) ----
       这一节是"每模拟骨干前向 2 -> 1"的**唯一**读数来源: 它必须与 Z1 的命中率
       一起看 —— Z1 省的是"同一个节点的重复前向", Z2 省的是"叶子价值与叶子的策略
       本来可以合并成一次"。两者叠加后稳态下是 **1 次骨干前向/模拟**。
    */
    if (ppo.hasSharedTrunk()) {
        const long long tf = ppo.sharedTrunk() ? ppo.sharedTrunk()->trunkForwards : 0;
        const long long tb = ppo.sharedTrunk() ? ppo.sharedTrunk()->trunkBackwards : 0;
        std::snprintf(buf, sizeof(buf),
                      "共享 trunk (O17/★Z2): %s | 骨干前向 %lld 次 / 反向 %lld 次 | "
                      "融合估值 %lld 次\n",
                      fuseLeafEval ? "开" : "关", tf, tb, m_fusedLeafEvals);
        out += buf;
        if (!fuseLeafEval) {
            out += "  判读: 融合关 -> 叶子价值与叶子的策略各跑一次骨干 (2 次/模拟, "
                   "这是 A/B 的对照臂)\n";
        } else {
            out += "  判读: 融合开 -> 叶子的价值与策略**共用同一次骨干前向**; "
                   "配合 Z1 的缓存, 稳态应 ≈ 1 次/模拟\n";
        }
    }

    /*
       ---- R-5: critic 目标的夹断读数 (2026-10 第五轮) ----
       为什么必须印出来: 势能塑形把单步上界从 0.35 抬到 ~2.34, 而 `clampValue` 默认 2.0
       ⇒ 目标完全可能被夹成常数 (被夹的样本 = 该样本的价值目标不再是真实回报)。
       计数器一直在 `RL::PPO::criticDiag` 里, 但**自检面板此前没有读它**
       (rl/ppo.h 的注释写着"GUI 自检 读 criticDiag()", 实际没有) ⇒ 这里补上。
    */
    {
        const RL::PPO::CriticDiag &cd = ppo.criticDiag;
        const double clampPct = (cd.total > 0)
                                    ? (double)cd.clamped * 100.0 / (double)cd.total
                                    : 0.0;
        const double targetMean = (cd.total > 0) ? cd.targetAbsSum / (double)cd.total : 0.0;
        const double valueMean  = (cd.total > 0) ? cd.valueAbsSum / (double)cd.total : 0.0;
        std::snprintf(buf, sizeof(buf),
                      "critic 目标: clampValue=%.2f | 夹断 %lld/%lld (%.2f%%) |"
                      " |target| 均值 %.3f 最大 %.3f | |V| 均值 %.3f\n",
                      (double)ppo.clampValue, cd.clamped, cd.total, clampPct,
                      targetMean, cd.targetAbsMax, valueMean);
        out += buf;
        if (cd.total == 0) {
            out += "  判读: 还没有训练样本 (计数为零 = 没跑)\n";
        } else if (clampPct > 1.0) {
            out += "  判读: 目标被夹的比例 >1% -> 这些样本的价值目标被换成了常数,"
                   " critic 学不到区分度; 要么抬 clampValue, 要么降 shapingAlpha"
                   " (塑形后 |r'| 上界约 2.34, 已越过默认的 2.0)\n";
        } else {
            out += "  判读: 夹断比例很低 -> clampValue 与当前奖励量级匹配\n";
        }
    }

    /* ---- MoE 规模与专家负载 (容量 ≠ 棋力) ---- */
    const int moeLayers = moeLayerCount();
    const int moeExperts = moeExpertCount();
    const int moeK = moeTopK();
    std::snprintf(buf, sizeof(buf),
                  "MoE: %d 层 x %d 专家 (topK=%d, auxCoef=%.2f) | actor 参数 %lld |"
                  " critic 参数 %lld (容量, 不是棋力)\n",
                  moeLayers, moeExperts, moeK, (double)moeAuxCoef,
                  actorParamCount(), criticParamCount());
    out += buf;
    /*
       ---- [2026-10] 路由均衡口径必须**自报** ----
       与 SAC 那两支同一个理由: 无辅助损失偏置是**非参数缓冲** —— 不进权重文件、
       不进 paramCount、不进结构指纹, 所以"这一支到底开没开"从别处**一个读数都看不出来**,
       而它直接决定专家负载是 MaxVio≈0 还是 0.3~0.5 (见
       chinesechess/docs/moe_gate_experiment_2026_10.md §12)。
       门控结构同理: "以为开了 MLP 门控其实没开"完全静默。
    */
    std::snprintf(buf, sizeof(buf),
                  "  均衡口径: %s (偏置 rate=%.4g) | 门控 %s (隐层 %d) | 偏置不进权重/"
                  "不进参数量\n",
                  ppo.moeLossFreeBias ? "辅助损失 + 无辅助损失偏置 (Loss-Free Balancing)"
                                      : "**仅辅助损失 (改动前的行为)**",
                  (double)ppo.moeLossFreeBiasRate,
                  (gateMlpHidden > 0) ? "MLP 三层 (d->h->E)" : "线性 单层仿射 (出厂口径)",
                  gateMlpHidden);
    out += buf;

    /*
       ---- 专家负载: **按前向来源拆开**报 ----
       `moeUsage` 读的是生命周期累计, 它混着"训练批的前向"与"MCTS 展开/叶子估值的前向",
       而后者在数量上通常压倒前者 ⇒ 只看合计会把"搜索访问到的局面分布"当成"训练批的
       路由分布", 于是**判不出均衡机制有没有生效** (这正是本工程栽过的那一类错读数)。
       口径与界面上的 MoE 负载控件、bench_ppo_moe_balance 完全一致:
         MaxVio = max_i share_i/(1/E) − 1 (0 = 完美均衡, 与 Loss-Free 论文同口径);
         有效专家 = 份额 > 5% 的个数。**不报 max/min** —— 它对"最弱专家是 1.1% 还是 2.7%"
         过敏, 容易把噪声当趋势 (那两个数只在诊断工具里留一份原始计数)。
    */
    std::vector<long long> trUsage, infUsage;
    moeUsageSplit(trUsage, infUsage);
    std::vector<long long> usage;
    moeUsage(usage);   /* 两个网络的专家使用次数逐专家相加 (只读快照) */
    if (!usage.empty()) {
        auto loadLine = [](const char *name, const std::vector<long long> &v,
                           char *bufOut, std::size_t bufLen) {
            long long tot = 0;
            for (std::size_t i = 0; i < v.size(); i++) { tot += v[i]; }
            if (tot <= 0) {
                std::snprintf(bufOut, bufLen, "  %s: 无前向", name);
                return;
            }
            double mx = 0.0, mn = 1.0;
            int eff = 0;
            for (std::size_t i = 0; i < v.size(); i++) {
                const double sh = (double)v[i] / (double)tot;
                if (sh > mx) { mx = sh; }
                if (sh < mn) { mn = sh; }
                if (sh > 0.05) { eff++; }
            }
            std::snprintf(bufOut, bufLen,
                          "  %s: 前向 %lld | MaxVio %.3f | 最小份额 %.1f%% | 有效专家 %d/%d",
                          name, tot, mx * (double)v.size() - 1.0, 100.0 * mn, eff,
                          (int)v.size());
        };
        char lineTr[192], lineInf[192], lineAll[192];
        loadLine("训练侧", trUsage, lineTr, sizeof(lineTr));
        loadLine("推理侧", infUsage, lineInf, sizeof(lineInf));
        loadLine("合计  ", usage, lineAll, sizeof(lineAll));
        out += std::string("  MaxVio = max_share/(1/E) − 1 (0 = 完美均衡); 有效专家 = 份额 >5%\n");
        out += std::string(lineTr) + "   <== 判均衡机制看这一列\n";
        out += std::string(lineInf) + "   (搜索访问分布, 不是训练批的路由分布)\n";
        out += std::string(lineAll) + "\n";
        if (!trUsage.empty()) {
            long long trTot = 0, trDead = 0;
            for (std::size_t i = 0; i < trUsage.size(); i++) {
                trTot += trUsage[i];
                if (trUsage[i] <= 0) { trDead++; }
            }
            if (trTot <= 0) {
                out += "  判读: 训练侧还没有前向 (没学过 / 这一支还没跑过批学习) -> "
                       "不能据此判路由塌陷\n";
            } else if (trDead > 0) {
                std::snprintf(buf, sizeof(buf),
                              "  判读: 训练侧有 %lld 个专家从未被选中 -> 路由塌陷;"
                              " 看均衡口径那一行 (偏置均衡默认应已打开)\n", trDead);
                out += buf;
            }
        }
    } else {
        /* 骨干不是稀疏 MoE 时 moeUsage 为空 —— 说"不适用", 而不是印 0 个专家 */
        out += "  专家使用: 这个骨干没有稀疏 MoE 层 -> 负载均衡不适用 (无专家可塌陷)\n";
    }

    /* ---- 最近一次学习的损失 (NaN = 该 agent 不上报, 曲线直接丢点) ---- */
    const float criticLoss = getLastTrainLoss();
    const float actorLoss = getLastActorLoss();
    char criticText[32];
    char actorText[32];
    if (std::isfinite(criticLoss)) {
        std::snprintf(criticText, sizeof(criticText), "%.5g", (double)criticLoss);
    } else {
        std::snprintf(criticText, sizeof(criticText), "未上报");
    }
    if (std::isfinite(actorLoss)) {
        std::snprintf(actorText, sizeof(actorText), "%.5g", (double)actorLoss);
    } else {
        std::snprintf(actorText, sizeof(actorText), "未上报");
    }
    std::snprintf(buf, sizeof(buf),
                  "最近一次学习: critic MSE=%s | actor CE=%s | 累计局数 %d\n",
                  criticText, actorText, totalEpisodes);
    out += buf;
    out += "  判读: 损失只说明网络与自己的目标一致 (把 Q/V 学成常数也能很低), 与棋力"
           "无关; \"未上报\"= NaN, 曲线丢点而不是画假水平线\n";

    out += "以上是表示/口径事实, **不是棋力**; 棋力只有带 95% 置信区间的锚点对局"
           " (bench_anchor 的 Elo 差) 能回答\n";
    return out;
}

/* ------------------------------------------------------------------
 *  printSortedRoot: 把根的已展开着法按访问数排序打印 (P/Q/N + 是否吃子)
 *
 *  这是最省事的单局面定位手段: 挑一个"明显该吃"的局面跑一次搜索, 看吃子着排第几、
 *  它的 Q 是正还是负 —— 一眼就能分开"网络不给吃子先验"与"搜索把吃子算成亏着"。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::printSortedRoot(int limit) const
{
    if (m_rootID < 0 || (std::size_t)m_rootID >= nodes.size()) {
        std::printf("[root] 没有树 (先跑一次 selectMove)\n");
        return;
    }
    const AZNode &root = nodes[(std::size_t)m_rootID];

    struct Row {
        int visits = 0;
        double q = 0.0;
        double prior = 0.0;
        int isCap = 0;
        int fx = 0, fy = 0, tx = 0, ty = 0;
    };
    std::vector<Row> rows;
    rows.reserve(root.childIDs.size());
    for (std::size_t k = 0; k < root.childIDs.size(); k++) {
        const int cid = root.childIDs[k];
        if (cid < 0 || (std::size_t)cid >= nodes.size()) {
            continue;
        }
        const AZNode &c = nodes[(std::size_t)cid];
        Row r;
        r.visits = c.visitCount;
        r.q = RL::Diag::qForParent(c.totalValue, c.visitCount);
        r.prior = c.prior;
        r.isCap = (c.step.nextId != Stone::ID_NONE) ? 1 : 0;
        r.fx = c.step.pos.x; r.fy = c.step.pos.y;
        r.tx = c.step.nextPos.x; r.ty = c.step.nextPos.y;
        rows.push_back(r);
    }
    std::sort(rows.begin(), rows.end(),
              [](const Row &a, const Row &b) { return a.visits > b.visits; });

    std::printf("[root] 走棋方=%s, 已展开 %d 个孩子 (按访问数排序)\n",
                (root.currentColor == Stone::COLOR_RED) ? "RED" : "BLACK",
                (int)rows.size());
    std::printf("   %-16s %6s %8s %9s %s\n", "move", "N", "Q(parent)", "prior", "吃子");
    const int n = (limit > 0 && (int)rows.size() > limit) ? limit : (int)rows.size();
    for (int i = 0; i < n; i++) {
        char mv[32];
        std::snprintf(mv, sizeof(mv), "(%d,%d)->(%d,%d)",
                      rows[(std::size_t)i].fx, rows[(std::size_t)i].fy,
                      rows[(std::size_t)i].tx, rows[(std::size_t)i].ty);
        std::printf("   %-16s %6d %8.4f %9.4f %s\n",
                    mv, rows[(std::size_t)i].visits, rows[(std::size_t)i].q,
                    rows[(std::size_t)i].prior,
                    rows[(std::size_t)i].isCap ? "吃" : "");
    }
}

/* ------------------------------------------------------------------
 *  commitEpisode: 一局 -> 回放池 -> 批量学习 (P3 + P4, 见 ppomcts_agent.h)
 *
 *  为什么要"进池时转稀疏": 回放池是长期占内存的那个 (20000 条 x 1440 状态 ≈ 115 MB),
 *  策略目标如果按 8100 维稠密存就是每步 32 KB —— 20000 条直接 640 MB。存非零项
 *  (~40 项) 只有 320 B, 差 100 倍, 而且不丢 P5 那套软目标的信息。
 *
 *  mirrorAugment (P6): 每条样本再存一份左右镜像 —— 价值目标不变 (局面对称, 胜负
 *  关系当然不变), 动作下标整体镜像 (双射, 所以同一份目标分布里的不同动作镜像后
 *  仍然互不相同, 不会把概率叠到同一个槽位上)。
 *
 *  势能塑形 (Phase 2): 进池前先把"棋盘局面价值评估"作为势能加进每步奖励 ——
 *  见下面 shaped[] 那一段与 stone.h 的推导。没有它, 截断 rollout 的价值目标全是
 *  0.005~0.01 量级 (诊断 [4] 实测 |target|>0.1 的样本占 0%), critic 只能学成常数。
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------
 *  legalIndicesOf (R2): 节点的**完整合法着法集**
 *
 *  与 pickUntriedByPrior 里那套构造同源: 节点创建时 untried = 全量合法集, 之后每展开
 *  一个就从 untried 移走、变成一个孩子 —— 所以"未展开 ∪ 已展开孩子的 parentAction"
 *  恒等于该节点的完整合法集。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::legalIndicesOf(int nodeID, std::vector<int> &out) const
{
    out.clear();
    if (nodeID < 0 || (std::size_t)nodeID >= nodes.size()) {
        return;
    }
    const AZNode &node = nodes[(std::size_t)nodeID];
    out.reserve(node.untriedActionIndices.size() + node.childIDs.size());
    for (std::size_t i = 0; i < node.untriedActionIndices.size(); i++) {
        out.push_back(node.untriedActionIndices[i]);
    }
    for (std::size_t i = 0; i < node.childIDs.size(); i++) {
        const int c = node.childIDs[i];
        if (c >= 0 && (std::size_t)c < nodes.size()) {
            out.push_back(nodes[(std::size_t)c].parentAction);
        }
    }
}

/* ------------------------------------------------------------------
 *  commitEpisode (P3 + P4 + R2)
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------
 *  bootstrapOutcome: 截断局的"终局值"用 critic 自举 (2026-09)
 *
 *  调用时机: 自对弈跑到手数上限仍未分胜负时, 棋盘停在**最后一步落子之后**的局面,
 *  此时 chess.sideToMove 是**对手** (moveForward 会翻转走棋方)。
 *
 *  口径: `encodeState` 按 chess.sideToMove 编码 ⇒ ppo.value(...) 是**对手视角**的
 *  价值; 取负号才是"最后一步走子方"视角 —— 这正是 commitEpisode 的 finalOutcome
 *  所需的口径 (终局值按最后一步走子方给)。
 *
 *  为什么是"取代 0"而不是"加到 0 上": finalOutcome 是回报递推的起点
 *  (returns[i] = reward_i - gamma*returns[i+1], 起点是 -finalOutcome)。传 0 等于断言
 *  "这局是均势和棋", 传 ±V 才是"按当前估值继续下下去会怎样"。
 *
 *  量纲: 与在线路径 endOnline 一致 (同样 clamp 到 ±1, 与 REWARD_TERMINAL 同量级)。
 *  势能塑形的边界项由 commitEpisode 自己扣 (它减掉 Φ(s_end+1)), 这里不必管 ——
 *  这正是"塑形不改最优策略"那条不变性所要求的。
 * ------------------------------------------------------------------ */
float PPOMCTSAgent::bootstrapOutcome()
{
    RL::Tensor lastState(STATE_DIM, 1);
    encodeState(lastState);                 /* 按 chess.sideToMove = 对手 编码 */
    float v = -(float)ppo.value(lastState);
    if (!(v > -1.0f)) {
        v = -1.0f;                          /* 同时挡住 NaN */
    }
    if (v > 1.0f) {
        v = 1.0f;
    }
    return v;
}

/* ------------------------------------------------------------------
 *  applyTjongTrainingEnv: 训练口径的环境变量旋钮 (§T2/§T3)
 *
 *  四个变量默认全空 ⇒ 一个字节都不改（逐位不变）。两个调用点:
 *  界面工厂 `makePpomctsVariant()` 与台架自己 (`bench_agent_arena` 直接
 *  `new PPOMCTSAgent(...)`, 不走工厂 ⇒ 漏了它环境变量在调参那条路是哑的)。
 *  声明在 ppomcts_agent.h 而不是 chessboard.h: 后者 include `<QWidget>`,
 *  台架 (Qt 无关) 编不进去。
 * ------------------------------------------------------------------ */
void applyTjongTrainingEnv(PPOMCTSAgent *ag)
{
    if (ag == nullptr) {
        return;
    }
    float awrBeta = 0.0f, awrClip = 5.0f, drawDense = 0.0f, fanBack = 0.0f, auxOpp = 0.0f;
    float auxEval = 0.0f, auxDanger = 0.0f, auxTermEval = 0.0f, auxTactics = 0.0f, auxEnd = 0.0f;
    struct EnvKnob { const char *name; float *dst; };
    EnvKnob knobs[10] = { { "CHESS_PPO_AWR_BETA", &awrBeta },
                          { "CHESS_PPO_AWR_CLIP", &awrClip },
                          { "CHESS_PPO_DRAW_DENSE", &drawDense },
                          { "CHESS_PPO_FAN_BACK", &fanBack },
                          { "CHESS_PPO_AUX_OPP", &auxOpp },
                          { "CHESS_PPO_AUX_EVAL", &auxEval },
                          { "CHESS_PPO_AUX_DANGER", &auxDanger },
                          { "CHESS_PPO_AUX_TERMEVAL", &auxTermEval },
                          { "CHESS_PPO_AUX_TACTICS", &auxTactics },
                          { "CHESS_PPO_AUX_END", &auxEnd } };
    bool anySet = false;
    for (int i = 0; i < 10; i++) {
        const char *v = std::getenv(knobs[i].name);
        if (v != nullptr && *v != '\0') {
            *knobs[i].dst = (float)std::atof(v);
            anySet = true;
        }
    }
    if (!(awrClip > 0.0f)) { awrClip = 5.0f; }   /* 端点裁剪必须给: 没有它 w 能到 e^8 */
    ag->awrBeta = awrBeta;
    ag->awrMaxWeight = awrClip;
    /*
       [2026-12-18 §T2-fix] AWR 要不要**同时训价值头**（默认 1 = 要）。
       为什么有开关: 2026-12-18 之前的所有 AWR 读数（第一屏 / 教师屏 / 对教师训练屏）
       都是"critic 冻结"那一版测出来的 —— 把它们与新口径混在一起就不能归因了。
       设 0 = 回到只训 actor 的老行为（复现旧读数用）。
    */
    {
        const char *vc = std::getenv("CHESS_PPO_AWR_CRITIC");
        if (vc != nullptr && *vc != '\0') {
            ag->ppo.awrTrainCritic = (std::atoi(vc) != 0);
            anySet = true;
        }
    }
    /*
       [2026-12-19 §T24] AWR 的优势基线来源 (`CHESS_PPO_AWR_ADV_BASELINE=<rate>`):
         * 不设 (默认 0) ⇒ 用当前 critic 的 `V(s)` —— 原口径, **逐位不变**;
         * > 0          ⇒ 用**不走 critic** 的 EMA 基线 (每个样本
           `ref ← (1−rate)·ref + rate·G`), 权重 w = exp((G − ref)/β)。
       为什么要这个开关: 实测 (docs §10.7(e)) "AWR 顺带训 critic" 在 12 局 / 10 次更新上
       让读数掉 32~40pp, 而 critic 冻结的对照臂只动 +1.7pp。候选机制: V 拟合上 G ⇒
       |G−V|→0 ⇒ w→1 ⇒ AWR 退化成**无权重** BC。这个开关把"权重塌陷(经 V 耦合)"与
       "critic 的批尾回归本身"分开测: critic 照样训、只换基线 ——
       若掉幅消失 ⇒ 是耦合; 若照掉 ⇒ 是 critic 那一步的问题。
    */
    {
        const char *vb = std::getenv("CHESS_PPO_AWR_ADV_BASELINE");
        if (vb != nullptr && *vb != '\0') {
            const float rate = (float)std::atof(vb);
            if (rate > 0.0f) {
                ag->ppo.awrAdvBaselineRate = rate;
                anySet = true;
            }
        }
    }
    /* [2026-12-18 §T6] SFT→RL 退火: β 起点与退火局数 (默认 0 = 不退火, 逐位不变) */
    {
        /* [2026-12-18 §T5-rev] 危险棋子的预测视野 (半手数; 默认 2) */
        const char *hz = std::getenv("CHESS_PPO_AUX_DANGER_HORIZON");
        if (hz != nullptr && *hz != '\0') {
            const int v = std::atoi(hz);
            if (v > 0) { ag->dangerHorizon = v; anySet = true; }
        }
        /* [2026-12-19 §T6] 辅助系数退火: 在这么多局内从 1 线性退到 0 */
        const char *an = std::getenv("CHESS_PPO_AUX_ANNEAL_EPISODES");
        if (an != nullptr && *an != '\0') {
            const int v = std::atoi(an);
            ag->auxAnnealEpisodes = (v > 0) ? v : 0;
            anySet = true;
        }
        /*
           [2026-12-19 §T4] **Φ 残余分解**: `CHESS_PPO_RESIDUAL_EVAL=f` (f>0)
           一次设两个配套开关 —— critic 学未塑形回报 + 推理期加性合成 V+leafHandAdd·Φ。
        */
        const char *rv = std::getenv("CHESS_PPO_RESIDUAL_EVAL");
        if (rv != nullptr && *rv != '\0') {
            const float v = (float)std::atof(rv);
            ag->residualValueTarget = (v > 0.0f);
            ag->leafHandAdd = (v > 0.0f) ? v : 0.0f;
            anySet = true;
            if (v > 0.0f) {
                std::fprintf(stderr,
                             "[PPOMCTS] Φ 残余分解**已开** (CHESS_PPO_RESIDUAL_EVAL=%.2f): "
                             "critic 学未塑形回报, 推理期 leaf = V_nn + %.2f·Φ_hand"
                             "（≈ V′=V+αΦ 的等价拆分）\n",
                             (double)v, (double)v);
                std::fflush(stderr);
            }
        }
        const char *bs = std::getenv("CHESS_PPO_AWR_BETA_START");
        const char *ae = std::getenv("CHESS_PPO_AWR_ANNEAL_EPISODES");
        if (bs != nullptr && *bs != '\0') {
            const float v = (float)std::atof(bs);
            ag->awrBetaStart = (v > 0.0f) ? v : 0.0f;
            anySet = true;
        }
        if (ae != nullptr && *ae != '\0') {
            const int v = std::atoi(ae);
            ag->awrAnnealEpisodes = (v > 0) ? v : 0;
            anySet = true;
        }
    }
    ag->drawDenseScale = drawDense;
    ag->fanBackwardScale = fanBack;
    ag->auxOppCoef = (auxOpp > 0.0f) ? auxOpp : 0.0f;
    ag->auxEvalCoef = (auxEval > 0.0f) ? auxEval : 0.0f;
    ag->auxTermEvalCoef = (auxTermEval > 0.0f) ? auxTermEval : 0.0f;
    ag->auxDangerCoef = (auxDanger > 0.0f) ? auxDanger : 0.0f;
    ag->auxTacticsCoef = (auxTactics > 0.0f) ? auxTactics : 0.0f;
    ag->auxEndCoef = (auxEnd > 0.0f) ? auxEnd : 0.0f;
    ag->ppo.auxOppCoef = ag->auxOppCoef;
    ag->ppo.auxEvalCoef = ag->auxEvalCoef;
    ag->ppo.auxTermEvalCoef = ag->auxTermEvalCoef;
    ag->ppo.auxDangerCoef = ag->auxDangerCoef;
    ag->ppo.auxTacticsCoef = ag->auxTacticsCoef;
    ag->ppo.auxEndCoef = ag->auxEndCoef;
    /*
       ⚠ 三个辅助头都是**建网时**决定的层。构造函数已经在初始化列表里按同一组环境变量
       读过一次, 所以正常路径下这里不会触发; 触发说明"环境变量是构造之后才设的" ⇒ 头没
       建出来, 系数是哑的。响亮说出来, 不静默 (否则读数会变成"辅助任务无效"而其实是没开)。
    */
    const struct { const char *nm; float coef; bool built; } auxChk[6] = {
        { "CHESS_PPO_AUX_OPP",      ag->auxOppCoef,      ag->ppo.auxOppHeadEnabled() },
        { "CHESS_PPO_AUX_EVAL",     ag->auxEvalCoef,     ag->ppo.auxEvalHeadEnabled() },
        { "CHESS_PPO_AUX_DANGER",   ag->auxDangerCoef,   ag->ppo.auxDangerHeadEnabled() },
        { "CHESS_PPO_AUX_TERMEVAL", ag->auxTermEvalCoef, ag->ppo.auxTermEvalHeadEnabled() },
        { "CHESS_PPO_AUX_TACTICS",  ag->auxTacticsCoef,  ag->ppo.auxTacticsHeadEnabled() },
        { "CHESS_PPO_AUX_END",      ag->auxEndCoef,      ag->ppo.auxEndHeadEnabled() },
    };
    for (int i = 0; i < 6; i++) {
        if (auxChk[i].coef > 0.0f && !auxChk[i].built) {
            std::fprintf(stderr,
                         "[PPOMCTS] ⚠ %s=%.3f 但**辅助头没建**"
                         "（头必须在构造时决定 ⇒ 这个环境变量要在进程启动前设好）\n",
                         auxChk[i].nm, (double)auxChk[i].coef);
            std::fflush(stderr);
        }
    }
    if (anySet) {
        std::fprintf(stderr,
                     "[PPOMCTS] Tjong 风格训练口径: AWR β=%.3f (clip %.2f) / "
                     "和棋稠密化=%.3f / fan backward=%.3f / 辅助任务: 对手决策=%.3f "
                     "局面评估=%.3f 终局势能=%.3f 危险棋子=%.3f 战术事件=%.3f 终局方式=%.3f"
                     "（环境变量覆盖；默认全 0 = 老口径，见 "
                     "docs/tjong_style_training_2026_12.md）\n",
                     (double)awrBeta, (double)awrClip,
                     (double)drawDense, (double)fanBack,
                     (double)auxOpp, (double)auxEval, (double)auxTermEval,
                     (double)auxDanger, (double)auxTactics, (double)auxEnd);
        /*
           [2026-12-19 §T24] 这两个"读出来才算数"的开关必须打出来 (本仓库最贵的一类错就是
           "设了却没生效"): critic 是否参与训练、AWR 的优势基线是 critic 还是 EMA。
        */
        if (!ag->ppo.awrTrainCritic || ag->ppo.awrAdvBaselineRate > 0.0f) {
            std::fprintf(stderr,
                         "[PPOMCTS] AWR 口径: critic 训练=%s | 优势基线=%s (rate %.4f)\n",
                         ag->ppo.awrTrainCritic ? "开" : "关(冻结, 复现旧读数用)",
                         (ag->ppo.awrAdvBaselineRate > 0.0f)
                             ? "EMA(不走 critic; CHESS_PPO_AWR_ADV_BASELINE)"
                             : "critic V(s)",
                         (double)ag->ppo.awrAdvBaselineRate);
        }
        if (ag->awrBetaStart > 0.0f && ag->awrAnnealEpisodes > 0) {
            std::fprintf(stderr,
                         "[PPOMCTS] SFT→RL 退火: β 从 %.3f 在 %d 局内线性降到 %.3f "
                         "（β→∞ 就是纯监督交叉熵，见 §T6）\n",
                         (double)ag->awrBetaStart, ag->awrAnnealEpisodes,
                         (double)ag->awrBeta);
        }
        std::fflush(stderr);
    }
}

/* ------------------------------------------------------------------
 *  learnFromReplayDispatch: 每步学习的**唯一**分派口 (§T2)
 *
 *  `awrBeta > 0` ⇒ AWR (加权回归, 见 ppo.h 的推导与 `awrLearnFromReplay`);
 *  否则 ⇒ 原来的 `learnFromReplay` (PPO ratio/裁剪)。
 *  为什么必须有这个函数: 学习步有**三个**调用点 (决策收尾 / 两条在线口径),
 *  各自写一遍 `if (awrBeta>0)` 就必然有一天漏一处 —— 那时"离线 AWR + 在线 PPO"
 *  会同时生效, 而两者的权重口径不同, 症状只是"loss 曲线怪", 查起来极贵。
 *  返回值口径与 `learnFromReplay` 完全一致 (是否真的更新了一次)。
 * ------------------------------------------------------------------ */
/* ------------------------------------------------------------------
 *  awrBetaEffective: AWR 温度 β 的**唯一**读取口 (§T6 退火)
 *
 *  β 在 AWR 里就是"监督 ↔ RL"的插值参数 (β→∞ ⇒ w≡1 ⇒ 纯监督交叉熵), 所以
 *  "SFT 预热以退火方式切到 RL" = β 从 `awrBetaStart` 线性降到 `awrBeta`。
 *  退火写法照抄 `shapingAlphaEffective()` (按 totalEpisodes, 每提交一局 +1):
 *  按"调用次数"算的话, 一局里调两次的两条路径退火速度会不同。
 *  ⚠ 默认 `awrBetaStart <= 0 || awrAnnealEpisodes <= 0` ⇒ 不退火, 返回 awrBeta
 *    ⇒ 与改动前逐位相同。
 * ------------------------------------------------------------------ */
float PPOMCTSAgent::awrBetaEffective() const
{
    if (!(awrBeta > 0.0f)) {
        return awrBeta;               /* AWR 关着: 原样返回 (<=0) */
    }
    if (!(awrBetaStart > 0.0f) || awrAnnealEpisodes <= 0) {
        return awrBeta;               /* 默认: 不退火, 逐位不变 */
    }
    float t = (float)totalEpisodes / (float)awrAnnealEpisodes;
    if (!(t > 0.0f)) { t = 0.0f; }    /* 同时挡住 NaN */
    if (t > 1.0f) { t = 1.0f; }
    return awrBetaStart + (awrBeta - awrBetaStart) * t;
}

float PPOMCTSAgent::auxCoefScaleEffective() const
{
    if (auxAnnealEpisodes <= 0) {
        return 1.0f;                      /* 默认: 不退火, 逐位不变 */
    }
    float t = (float)totalEpisodes / (float)auxAnnealEpisodes;
    if (!(t > 0.0f)) { t = 0.0f; }        /* 同时挡住 NaN */
    if (t > 1.0f) { t = 1.0f; }
    return 1.0f - t;                      /* 1 → 0 线性 */
}

bool PPOMCTSAgent::learnFromReplayDispatch()
{
    /*
       [§T6] 辅助系数的退火因子在这里写一次 —— 这是它唯一的读取口
       （awrLearnFromReplay 构造辅助目标时乘上它）。
    */
    ppo.auxCoefScale = auxCoefScaleEffective();
    const float beta = awrBetaEffective();
    if (beta > 0.0f) {
        return ppo.awrLearnFromReplay((std::size_t)replayBatchSize,
                                      replayEpochs,
                                      learningRate,
                                      beta,
                                      awrMaxWeight);
    }
    return ppo.learnFromReplay((std::size_t)replayBatchSize, replayEpochs, learningRate);
}

void PPOMCTSAgent::commitEpisode(std::vector<RL::Step> &trajectory,
                                 float finalOutcome,
                                 const std::vector<std::vector<int>> *legalPerStep,
                                 float searchValueRoot,
                                 bool searchValueValid,
                                 bool outcomeAlreadyShaped,
                                 bool terminalIsDraw,
                                 /*
                                    [2026-12-19 §T5] 和棋的原因（`Chess::DrawReason`）:
                                    0 = 不是和棋, 1 = 三次重复, 2 = 60 回合无吃子。
                                    -1 = 调用方没给 ⇒ 终局方式头记"和·其它"(类 4)。
                                  */
                                 int drawReason)
{
    if (trajectory.empty()) {
        return;
    }
    /*
       终局方式的标签要用**未被覆盖**的胜负符号（下面 `terminalIsDraw` 会把 `finalOutcome`
       换成 `drawTerminalValue()`）⇒ 先存一份。
    */
    const float rawOutcome = finalOutcome;
    m_commitCalls++;      /* [2026-11 O5] 读数: 与 totalEpisodes 的比值应当 ≈ 1.00 */
    /* [2026-11 D2] 本局入池条数的起点 —— 收尾算 "steps = ceil(reuseTarget × adds / 批)" 用 */
    const long long addsBefore = ppo.replayAdds();
    /*
       [2026-11 防黑客] 和棋口径**只有这一处**: 调用方只说"这是和棋", 值由
       `drawTerminalValue()` 给 (默认 0.0f ⇒ 与改动前逐位相同)。这样"和棋惩罚"
       不会因为某个调用点忘了给而半生效 —— 本工程反复栽的正是那类"某条路径漏一处"。
    */
    if (terminalIsDraw) {
        /*
           [2026-12-18 §T3] 和棋稠密化: 和棋不再是常数 0, 而是"落子后局面谁更好"。
             scoreLastMover = −Φ(s_end+1) 是**最后一步走子方**的视角 (与 finalOutcome
             同视角) ⇒ "我优势但和了"得到负值、"我劣势但守和"得到正值。
           ⚠ `drawDenseScale == 0.0f` 时 `0.0f * x == 0.0f` 且 `v + 0.0f == v`
             ⇒ 与改动前**逐位相同**（A/B 的开关就在这一行）。
           ⚠ 必须在 `applyPotentialShaping` **之前**读 `potential` —— 塑形只改 reward,
             不改 potential, 但把顺序写死可以防后人把这段挪到累加之后。
        */
        finalOutcome = drawTerminalValue() + drawDenseScale * finalScoreLastMover(trajectory);
    }
    /*
       [2026-12-18 §T3] fan backward（Tjong 的"番数回溯"在本工程的等价物）:
       终局值再按"这一局赢得有多彻底"加一笔 `fanBackwardScale × scoreLastMover`。
       ⚠ 只在**分胜负的真终局**生效, 两个闸门:
         1. `terminalIsDraw` ⇒ 跳过: 和棋已经由 `drawDenseScale` 用**同一个**
            scoreLastMover 稠密化过 ⇒ 两个系数一起开就会变成 (d+f)·scoreLastMover,
            那只是把同一个量乘了两遍 (读数上看不出, 调参时会以为两个旋钮各自有效);
         2. `outcomeAlreadyShaped == true` ⇒ 跳过: 那是截断局自举
            (`bootstrapOutcome()` 返回 ±V), 在自举局上再按局面加分 = 把价值算两遍。
       ⚠ 放在 `terminalRewardScale()` 缩放**之前** ⇒ 贪婪杀敌口径下它跟着同比例缩小,
         与"终局有多值钱"保持一致 (否则那一支会变成"赢的 +1 缩成 0.15、番数部分却不缩")。
       ⚠ `fanBackwardScale == 0.0f` ⇒ 逐位不变。
    */
    if (fanBackwardScale != 0.0f && !terminalIsDraw && !outcomeAlreadyShaped) {
        finalOutcome += fanBackwardScale * finalScoreLastMover(trajectory);
    }
    /*
       ================================================================
        ⚠ [2026-11 O5] **本函数只能对同一条 `trajectory` 调用一次**
       ================================================================
       理由 (两条, 都会静默发生):
         1. 下面的 `applyPotentialShaping(trajectory)` 是**原地累加** —— 调两次就是
            2×Φ 的 reward, 而 PBRS 的"不改变最优策略"只在**一次**平移下成立;
         2. 每次调用都会把整条轨迹的每条样本再 `addReplay` 一遍 ⇒ 回放池里一半是重复样本。
       事故形态 (已修): `trainSelfPlay` / `warmupFromCurrent` 的局内终止分支
       (将杀 / 困毙 / **判和**走同一条路) 自己提交一次后 `break`, 而循环结束后的
       收尾块又用 `getResult()` 重判一次、且条件里带着 `RESULT_DRAW` —— 判和局于是
       被提交两次。按本工程的实测口径判和是训练局的大头 (rl/ppo.h 记 87%),
       所以那条错误覆盖了绝大多数局, 而它三条后果 (重复样本 / 2×Φ / 胜率分母虚高)
       一个都不会报错。
       收尾块的条件已改为只看 `RESULT_ONGOING`; 谁以后要加新的提交点, 请回头读这一段。
       ================================================================
    */

    /*
       ---- 势能塑形: r'_i = r_i + Φ(s_i) + γ·Φ(s_{i+1}) ----
       直接原地写进轨迹, 之后照常算折现回报。Φ 的作用是给"安静局面"一个非零目标
       (棋盘局面价值评估), 而且**不改变最优策略**: 同一局面下各着法的 Q 只被平移
       同一个 Φ(s), 排序不变 (推导见 stone.h)。
       (参数因此不再是 const —— 轨迹是调用方的局部变量, 用完即弃。)
    */
    /*
       [2026-12-19 §T4] 残余分解: `residualValueTarget` 开时**跳过势能塑形**
       （也跳过下面的边界项）⇒ critic 学的是**未塑形**的回报 G，Φ 那一份交给
       手工评估/`auxEval` 在推理期加回去（`leafHandAdd`）。默认关 ⇒ 逐位不变。
    */
    if (!residualValueTarget) {
        applyPotentialShaping(trajectory);
    }
    /*
       终局常量也必须跟着势能一起平移 —— 这是 PBRS 的**边界项**, 漏了它就不是严格的
       势能塑形 (数值上表现为"塑形与不塑形之差 ≠ Φ(s_0)")。

       推导: V'(x) = V(x) + Φ(x), 而 finalOutcome 的口径是"最后一步走子方"对
       **落子后局面**的价值 (= -V(s_end+1), 因为那个局面轮到对手走)。平移后
       -V'(s_end+1) = -V(s_end+1) - Φ(s_end+1) = finalOutcome - Φ(s_end+1),
       而 Φ(s_end+1) 正是最后一步记下的 trajectory.back().potential。
    */
    /*
       [2026-11 O6] `finalOutcome` 的**口径**现在显式了 (参数 `outcomeAlreadyShaped`)。

       这个洞是这样来的: 本函数假设传进来的 `finalOutcome` 是**未塑形**的
       `-V(s_end+1)`, 于是统一减掉边界项 Φ(s_end+1)。但截断局的自举
       `bootstrapOutcome()` 返回的是 `-(float)ppo.value(...)` —— critic 学的目标
       本来就是塑形后的 V′ = V + αΦ, 所以它已经是**塑形口径**了。于是 Φ 被减了**两次**,
       目标多出 `-γ·α·Φ(s_end+1)`（|·| ≤ 0.99), 并经 `r_i - γ r_{i+1}` 以 `(-γ)^k`
       交替铺到整条轨迹上 —— 交替符号这件事让它看起来像"价值头没学会", 而不像
       "公式错了"。

       同一个文件里的另一条自举路径 (`exploreAndTrain` / `endOnline`) 一直是对的:
       那边明确写着"**不需要再做势能平移**"并直接调 `learnSelfPlay`。
       于是三条路径、两套口径, 肉眼看不出 —— 现在由调用方说清楚自己是哪一种。
    */
    const float shiftedOutcome =
        outcomeAlreadyShaped
            ? finalOutcome * terminalRewardScale()
            : (residualValueTarget
                   ? (finalOutcome * terminalRewardScale())   /* [§T4] 未塑形: 不减去边界项 */
                   : (finalOutcome * terminalRewardScale() - finalPhiScaled(trajectory)));
    /*
       [2026-11] **终局缩放** (`terminalRewardScale()`): 默认口径下恒为 1.0 ⇒ 逐位不变;
       只有贪婪杀敌那一支 (`AGENT_PPOMCTS_MLP_KILL`) 把它乘成 `greedyTerminalScale`
       (界面口径 0.15)。
       它乘在 **PBRS 边界项之前** —— 边界项 `Φ(s_end+1)` 是"势能平移", 不是"终局有多值钱",
       混在一起缩放就不是严格的势能塑形了 (表现为"塑形与不塑形之差 ≠ Φ(s_0)")。
       ⚠ 截断局的自举值 (`bootstrapOutcome()` 的 ±V) 走 `outcomeAlreadyShaped=true` 那条,
         它同样被缩放 —— 两边都是"未来会怎样"的度量, 一起缩才与"终局不值钱"自洽。
    */
    /*
       ---- [2026-10 第六轮] 价值目标混合 (默认关: β = 0 ⇒ 与改动前逐位相同) ----
       终局结果是所有学习信号里最依赖"跟谁下"的那一个: 打弱对手多半是"赢",
       于是 critic 的 V 均值被系统性抬高, 而搜索的 PUCT 又是拿这个 V 当尺子的
       —— 这条通路一旦漂移,**策略会跟着变差但 loss 照降** (本工程最怕的那类)。
       搜索根的 Q 与对手强弱无关(它是自己搜出来的), 所以按 β 把两者混起来。
       量纲: critic 学的就是塑形后的值, 根 Q 也是塑形后的值 ⇒ 可以直接线性混合。
       视角: 只在"最后搜索的根"与"最后走子方"同一边时才混 (否则两者差一个负号,
       而这种错**不会报错**, 只会把价值头教反)。
    */
    float valueTarget = shiftedOutcome;
    if (valueMixSearch > 0.0f && searchValueValid) {
        float beta = valueMixSearch;
        if (beta > 1.0f) { beta = 1.0f; }
        valueTarget = (1.0f - beta) * shiftedOutcome + beta * searchValueRoot;
    }
    /*
       [2026-11 M2] λ-return 开关: `lambdaReturn <= 0` ⇒ 纯 MC, **与改动前逐位相同**
       (走的还是原来那一行 `discountedReturns`)。
       打开后每局多 T 次前向 (T = 本局步数): 取 V(s_t) 只为给 t-1 那一步做自举。
       判读用 `|V| 均值 / |target| 均值` 这个比率 (面板的 critic 读数里有), 不要只看 loss。
    */
    std::vector<float> returns;
    if (ppo.lambdaReturn > 0.0f) {
        std::vector<float> valuesAtStep(trajectory.size(), 0.0f);
        for (std::size_t t = 0; t < trajectory.size(); t++) {
            valuesAtStep[t] = (float)ppo.value(trajectory[t].state);
        }
        returns = ppo.lambdaReturns(trajectory, valueTarget, valuesAtStep);
    } else {
        returns = ppo.discountedReturns(trajectory, valueTarget);
    }

    /*
       ================================================================
       [2026-12] **真 PPO 的优势** (只在 `policyObjective == ClippedPpo` 时算)

       为什么必须在这里算而不在回放池里算: GAE 要**整条轨迹**的 V(s_t) 与即时奖励,
       回放池里的样本是逐条打散的, 到那一步已经看不出"下一步是谁"了。
       代价: 每局多 T 次前向 (与 lambdaReturn 那一支同一份代价, 而且**共用同一次取值**:
       两边都要 valuesAtStep, 所以下面只在需要时各取一次)。
       `valueTarget` (塑形/终局/自举之后的) 就是 GAE 的末步 continuation ——
       与 discountedReturns / lambdaReturns 的末步口径**完全相同**。
       `advantages[t]` 会被写进回放样本, 供 `accumulateGradSparse` 的新口径读。
       ================================================================
    */
    std::vector<float> advantages;
    if (ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo && !trajectory.empty()) {
        /*
           [2026-12-23 N1] **优势的基线**: `ppoAdvSource == 1` ⇒ 用这一手的**搜索根 Q**
           当 V (它比 critic 的输出更会排搜索 Q —— critic 与搜索 Q 的秩相关只有
           0.176~0.224)。缺那一步的读数就退回 critic 的 V 并计数 (静默混两种基线更糟)。
           默认 0 ⇒ 与改动前逐位相同 (只调 ppo.value, 一次 `getQ()` 都不多调)。
        */
        std::vector<float> gaeValues(trajectory.size(), 0.0f);
        for (std::size_t t = 0; t < trajectory.size(); t++) {
            if (ppo.ppoAdvSource == 1 && trajectory[t].hasSearchQ) {
                gaeValues[t] = trajectory[t].searchQ;
            } else {
                if (ppo.ppoAdvSource == 1) { ppo.ppoSearchQMiss_++; }
                gaeValues[t] = (float)ppo.value(trajectory[t].state);
            }
        }
        std::vector<float> stepRewards(trajectory.size(), 0.0f);
        for (std::size_t t = 0; t < trajectory.size(); t++) {
            stepRewards[t] = trajectory[t].reward;
        }
        /*
           [2026-12-24 P11] 标准化口径:
             * 默认 (ppoAdvNormalizeBatch=false) ⇒ **局内**标准化 (现状, 逐位不变);
             * ppoAdvNormalizeBatch=true ⇒ 这里只算**原始** A (normalize=false), 标准化
               推迟到 `learnFromReplay` 的**批**上 (那边才有"批")。
        */
        const bool rawAdv = (ppo.ppoAdvNormalize && ppo.ppoAdvNormalizeBatch);
        advantages = ppo.gaeAdvantages(stepRewards, gaeValues, valueTarget, ppo.gamma,
                                       ppo.ppoGaeLambda, rawAdv ? false : ppo.ppoAdvNormalize);
        if (advantages.size() != trajectory.size()) { advantages.clear(); }
    }

    /*
       [2026-12-18 §T5] 辅助任务 ("站在对方位置思考决策") 的**目标**先摊开一份:
       第 t 步的辅助目标是**对手在第 t+1 步的决策分布** (`trajectory[t+1].action`),
       它的合法集是 `legalPerStep[t+1]`。做法与主任务**同一个提取口径** (同一个循环:
       只为 `a[i] > 0` 的槽位推进去) ⇒ 两边的稀疏目标不会出现两种语义。
       ⚠ 最后一步 (t+1 == N) 没有"下一步" ⇒ 没有辅助目标 (那份样本只做主任务)。
       ⚠ `auxOppCoef == 0` (默认) 时**完全不填** ⇒ 与改动前逐位相同。
    */
    std::vector<std::vector<int>>   oppIdxAll;
    std::vector<std::vector<float>> oppProbAll;
    /*
       ⚠ [2026-12-18 逐项验证抓到的坑] 这里原来只判 `auxOppCoef != 0` —— 于是
       **只开危险棋子预测 (AUX_DANGER) 而不开对手决策预测 (AUX_OPP)** 时,
       `oppIdxAll` 全是空 ⇒ 危险目标一条都填不出来, 而且**不报错**(读数只会显示
       "危险头没学到东西", 看起来像"这个辅助任务没用")。现在两个系数任一非 0 都摊开。
    */
    if (auxOppCoef != 0.0f || auxDangerCoef != 0.0f) {
        const std::size_t N = trajectory.size();
        oppIdxAll.assign(N, std::vector<int>());
        oppProbAll.assign(N, std::vector<float>());
        for (std::size_t t = 0; t + 1 < N; t++) {
            const RL::Tensor &aNext = trajectory[t + 1].action;
            const std::size_t nn = (aNext.numel() < (std::size_t)ACTION_DIM)
                                       ? aNext.numel() : (std::size_t)ACTION_DIM;
            for (std::size_t i = 0; i < nn; i++) {
                if (aNext[i] > 0.0f) {
                    oppIdxAll[t].push_back((int)i);
                    oppProbAll[t].push_back(aNext[i]);
                }
            }
        }
    }
    /*
       [2026-12-18 §T5] 辅助任务 2/3 的目标 (用户口径: "局面评估预测、危险棋子预测"):
         * 局面评估预测: 第 t 步的目标 = **走子方视角**的势能 Φ(s_t)。
           它在轨迹里的位置与 `applyPotentialShaping` 读 `phiBefore` 的写法**完全一致**
           (t=0 是 `m_phiInit`, 之后是上一步记下的 `potential`) —— 因为 `potential`
           记的就是"落子后、轮到对手"那一刻的势能, 也就是**下一步走子方**视角。
           视角搞反不会报错, 只会教出一个"符号相反"的评估头, 所以只读这一处来源。
         * 危险棋子预测: 目标 = 第 t 步的**对手**在第 t+1 步落子上站着的**我的子**的格子。
           推导 (三步, 都可以验): 动作索引 = `from*90 + to` ⇒ `to = idx % 90` (对手视角);
           该格上是否站着我方子, **在 s_{t+1} 的张量里判** (`isMine=1` 平面 = 我的子,
           因为 s_{t+1} 的走子方是对手); 报出去时再过一次 `ChessState::mirrorCell`
           换回**我的视角** (头吃的是 h(s_t))。否则 = "不丢子"(标签 90, `dangerCell = -1`)。
           ⚠ 用 s_t 判是**错的**: a_t 已经走过, 被吃掉的常常是刚被我送到那一格的子。
           ⚠ 没有"下一步"(最后一步) 时**不带**这个目标 (不能把"未知"当成"不丢子")。
    */
    const std::size_t Ntraj = trajectory.size();
    std::vector<float> posEvalAll;
    /*
       [2026-12-19 §T2] **终局势能预测**的目标: `Φ(s_N)`（终局局面的势能）按步数奇偶翻到
       该步走子方视角。
       推导（与 §2.3-bis 的 Φ 口径同源）: `trajectory[L].potential`（L = N−1）记的是
       **落子后、轮到对手**那一刻的势能 ⇒ 它是"L 的对手"视角; 换算到 L 的走子方视角要取负;
       再按 (L − t) 的奇偶翻（走子方交替）。⇒ label_t = (L−t 偶 ? −Φ_N : +Φ_N)。
    */
    std::vector<float> termEvalAll;
    if (auxTermEvalCoef != 0.0f && Ntraj > 0) {
        const std::size_t L = Ntraj - 1;
        const float phiN = trajectory[L].potential;
        termEvalAll.assign(Ntraj, 0.0f);
        for (std::size_t t = 0; t < Ntraj; t++) {
            termEvalAll[t] = (((L - t) % 2) == 0) ? -phiN : phiN;
        }
    }
    std::vector<std::vector<int>> dangerAll;
    std::vector<std::vector<int>> myMaskAll;   /* [§T1] 危险头的合法集 = 我方棋子格 */
    std::vector<int> dangerTgtAll;             /* [§T1] 被吃那一枚的格子 (-1 = 不丢子) */
    std::vector<char>  hasDangerAll;
    if (auxEvalCoef != 0.0f) {
        posEvalAll.assign(Ntraj, 0.0f);
        for (std::size_t t = 0; t < Ntraj; t++) {
            posEvalAll[t] = (t == 0) ? m_phiInit : trajectory[t - 1].potential;
        }
    }
    /*
       [2026-12-19 §T3] **对手下一步的战术事件**（4 类, 该步走子方视角）:
         0 = 无 / 1 = 吃我的子 / 2 = 将我 / 3 = 两者都有。
       标签来源（都在轨迹里，不需要棋盘）:
         * 吃我的子: 对手 a_{t+1} 的落点在 `s_{t+1}` 的 `isMine=1` 平面上有我的子
           （`s_{t+1}` 的走子方是对手 ⇒ isMine=1 = 我的子, 与危险头同一套推导）;
         * 将我: `s_{t+2}` 的 **check 平面** > 0.5 —— `s_{t+2}` 的走子方回到我,
           那里的 check 就是"我是否被将军"（对手 a_{t+1} 造成的）。
       ⚠ 需要 t+2 < Ntraj 且 a_{t+1} 可读 ⇒ 否则**整条不给**（看不全 ≠ 没事件）。
    */
    std::vector<int>  tacticsAll;
    std::vector<char> hasTacticsAll;
    if (auxTacticsCoef != 0.0f) {
        tacticsAll.assign(Ntraj, 0);
        hasTacticsAll.assign(Ntraj, 0);
        const int kPiecePlanes = ChessState::PIECE_PLANES / 2;
        const std::size_t cells = (std::size_t)ChessState::CELLS;
        for (std::size_t t = 0; t + 2 < Ntraj; t++) {
            const RL::Tensor &aNext = trajectory[t + 1].action;
            const std::size_t nn = (aNext.numel() < (std::size_t)ACTION_DIM)
                                       ? aNext.numel() : (std::size_t)ACTION_DIM;
            int bestIdx = -1;
            float bestP = 0.0f;
            for (std::size_t i = 0; i < nn; i++) {
                if (aNext[i] > bestP) { bestP = aNext[i]; bestIdx = (int)i; }
            }
            if (bestIdx < 0) { continue; }
            const RL::Tensor &sNext = trajectory[t + 1].state;
            const RL::Tensor &sNext2 = trajectory[t + 2].state;
            if (cells == 0 ||
                sNext.numel() < cells * (std::size_t)(kPiecePlanes * 2) ||
                sNext2.numel() < cells * (std::size_t)(kPiecePlanes * 2)) {
                continue;
            }
            /* 吃我的子: 落点上有我的子 (s_{t+1} 的 isMine=1 平面) */
            const int toOpp = bestIdx % (int)cells;
            bool captures = false;
            for (int tp = 0; tp < kPiecePlanes; tp++) {
                const std::size_t plane = (std::size_t)(tp * 2 + 1);
                if (sNext[plane * cells + (std::size_t)toOpp] > 0.5f) {
                    captures = true;
                    break;
                }
            }
            /* 将我: s_{t+2} 的 check 平面 */
            const bool inCheck = (sNext2[(std::size_t)PLANE_CHECK * cells] > 0.5f);
            tacticsAll[t] = (captures ? 1 : 0) + (inCheck ? 2 : 0);
            hasTacticsAll[t] = 1;
        }
    }
    /*
       [2026-12-19 §T5] **终局方式**（5 类, 该步走子方视角）:
         0 我胜 / 1 我负 / 2 和·三次重复 / 3 和·60 回合无吃子 / 4 和·其它。
       决定规则:
         * 分胜负: 赢家 = 最后一步走子方（当且仅当 rawOutcome > 0）; 该步走子方与他同边
           (L−t 偶) ⇒ 我胜, 否则我负;
         * 和棋: 按 `drawReason` 分 2/3/4（-1 = 调用方没给 ⇒ 记 4 "和·其它"）;
         * 截断局自举（`outcomeAlreadyShaped`）**不给这个目标** —— 那一局没有终局。
       ⚠ 用 `rawOutcome`（进函数时还没被 drawTerminalValue 覆盖的那个值）判胜负。
    */
    std::vector<int>  endAll;
    std::vector<char> hasEndAll;
    if (auxEndCoef != 0.0f && Ntraj > 0 && !outcomeAlreadyShaped) {
        endAll.assign(Ntraj, 4);
        hasEndAll.assign(Ntraj, 1);
        const std::size_t L = Ntraj - 1;
        if (terminalIsDraw) {
            const int cls = (drawReason == (int)Chess::DRAW_REPEAT) ? 2
                            : ((drawReason == (int)Chess::DRAW_NO_CAPTURE60) ? 3 : 4);
            for (std::size_t t = 0; t < Ntraj; t++) { endAll[t] = cls; }
        } else {
            const bool lastMoverWon = (rawOutcome > 0.0f);
            for (std::size_t t = 0; t < Ntraj; t++) {
                const bool sameSideAsLast = (((L - t) % 2) == 0);
                endAll[t] = (sameSideAsLast == lastMoverWon) ? 0 : 1;
            }
        }
    }
    /*
       [2026-12-18 §T5-rev] **危险棋子 = 我方将要被吃的棋子**（用户 2026-12-18 的澄清:
       "危险棋子预测是指预测我方将要被吃的棋子"）。

       第一版标的其实是对手的**落点**（"对手下一手会吃我哪一格"）；现在改成
       **"我方哪些子会在接下来的 H 手里被吃掉，它们此刻（s_t）站在哪几格"**。
       做法（全部自监督，不需要棋盘，只读轨迹里的张量 + 着法）:
         1) 从 s_t 的 14 个棋子平面解出"我方每个子站在哪一格"（isMine=0 平面 = 我方）；
         2) 沿着轨迹**逐手推进 H 手**，每步取 `trajectory[u].action` 的 argmax 作为
            该步实际走的那一手。帧变换: 第 u 步的着法在**当时走子方**的规范视角里,
            `u−t` 为奇数 ⇒ 走子方是对手 ⇒ 它的视角是我的镜像 ⇒ `from/to` 各 mirrorCell 一次;
            偶数 ⇒ 同一视角, 不动;
         3) 谁的格子在对手落点上 ⇒ 这个子被吃, 记下它在 **s_t 时的格子** 进标签集合。
       ⚠ 为什么要"推进"而不是"只看 s_t 有没有子": 我这一手（以及中间的几手）会移动子,
         只有推进才知道被吃的到底是我原先哪一个子（第一版就是这么错的, 见 §6.2）。
       ⚠ 标签集合**可以为空**（这个窗口内不丢子）—— 那也是一条要学的信息, 所以
         `hasDangerAll=1` 且 `dangerAll[t]` 为空。
       ⚠ 窗口内任何一步的着法分布是空的（采不到 argmax）⇒ **整条样本不给这个目标**
         （宁可不带, 也不能把"看不全"当成"不丢子"）。
    */
    if (auxDangerCoef != 0.0f) {
        dangerAll.assign(Ntraj, std::vector<int>());
        myMaskAll.assign(Ntraj, std::vector<int>());
        dangerTgtAll.assign(Ntraj, -1);
        hasDangerAll.assign(Ntraj, 0);
        const int kPiecePlanes = ChessState::PIECE_PLANES / 2;   /* 棋子类型数 (己/敌各一半) */
        const std::size_t cells = (std::size_t)ChessState::CELLS;
        const int horizon = (dangerHorizon > 0) ? dangerHorizon : 2;   /* 单位: 手 (ply); 默认 2 */
        for (std::size_t t = 0; t + 1 < Ntraj; t++) {
            const RL::Tensor &st = trajectory[t].state;
            if (cells == 0 || st.numel() < cells * (std::size_t)(kPiecePlanes * 2)) {
                continue;   /* 张量形状不符: 不给目标 */
            }
            /* 1) 解出我方的子: cell -> 子编号; 子编号 -> s_t 时的格子 */
            std::vector<int> idAtCell(cells, -1);
            std::vector<int> cellAtT;
            std::vector<int> pieceType;   /* 子编号 -> 棋子类型 (多枚被吃时挑最贵的那枚) */
            for (std::size_t c = 0; c < cells; c++) {
                for (int tp = 0; tp < kPiecePlanes; tp++) {
                    const std::size_t plane = (std::size_t)(tp * 2 + 0);   /* isMine=0 = 我方 */
                    if (st[plane * cells + c] > 0.5f) {
                        idAtCell[c] = (int)cellAtT.size();
                        cellAtT.push_back((int)c);
                        pieceType.push_back(tp);
                        break;
                    }
                }
            }
            if (cellAtT.empty()) {
                continue;   /* 没有我方子 (不该发生): 不给目标 */
            }
            /* [2026-12-19 §T1] 危险头的**合法集** = 我方所有子的格子（升序, 与 cellAtT 同序） */
            myMaskAll[t] = cellAtT;
            std::vector<char> captured(cellAtT.size(), 0);
            /* 2) 沿轨迹推进 H 手 */
            const std::size_t lastStep = (std::min)(Ntraj - 1, t + (std::size_t)horizon);
            bool complete = true;
            for (std::size_t u = t + 1; u <= lastStep; u++) {
                const RL::Tensor &au = trajectory[u].action;
                const std::size_t nn = (au.numel() < (std::size_t)ACTION_DIM)
                                           ? au.numel() : (std::size_t)ACTION_DIM;
                int bestIdx = -1;
                float bestP = 0.0f;
                for (std::size_t i = 0; i < nn; i++) {
                    if (au[i] > bestP) { bestP = au[i]; bestIdx = (int)i; }
                }
                if (bestIdx < 0) {
                    complete = false;    /* 这一步采不到 argmax 的着法: 看不全 ⇒ 整条不给 */
                    break;
                }
                int from = bestIdx / (int)cells;
                int to = bestIdx % (int)cells;
                if (((u - t) & 1u) != 0u) {
                    /* 走子方是对手 ⇒ 它的规范视角是我的镜像 */
                    from = ChessState::mirrorCell(from / 9, from % 9);
                    to = ChessState::mirrorCell(to / 9, to % 9);
                }
                const int mover = idAtCell[(std::size_t)from];
                const int victim = idAtCell[(std::size_t)to];
                if (victim >= 0 && victim != mover) {
                    captured[(std::size_t)victim] = 1;   /* 我的子被吃 (对手走到它所在的格) */
                    idAtCell[(std::size_t)to] = -1;
                }
                if (mover >= 0) {
                    idAtCell[(std::size_t)from] = -1;
                    idAtCell[(std::size_t)to] = mover;
                }
            }
            if (!complete) {
                myMaskAll[t].clear();
                continue;
            }
            /* 3) 标签 = 被吃的那些子在 s_t 时的格子 (我的视角); 单类 CE ⇒ 取最贵的
               (子力值越大越优先; 同时丢多枚实测 0/38, 只作兜底) */
            int best = -1;
            int bestVal = -1;
            for (std::size_t k = 0; k < cellAtT.size(); k++) {
                if (captured[k] == 0) { continue; }
                dangerAll[t].push_back(cellAtT[k]);
                const int val = (int)pieceType[k];
                if (val > bestVal) { bestVal = val; best = cellAtT[k]; }
            }
            dangerTgtAll[t] = best;   /* -1 = 不丢子 (类 90) */
            hasDangerAll[t] = 1;
        }
    }

    std::vector<int> idx;
    std::vector<float> prob;
    std::vector<int> legal;
    std::vector<int> oppLegal;
    std::vector<int> mirrorIdx;
    std::vector<int> mirrorLegal;
    RL::Tensor mirrorState;
    for (std::size_t t = 0; t < trajectory.size(); t++) {
        const RL::Tensor &a = trajectory[t].action;
        idx.clear();
        prob.clear();
        const std::size_t n = (a.numel() < (std::size_t)ACTION_DIM) ? a.numel()
                                                                   : (std::size_t)ACTION_DIM;
        for (std::size_t i = 0; i < n; i++) {
            if (a[i] > 0.0f) {
                idx.push_back((int)i);
                prob.push_back(a[i]);
            }
        }
        if (idx.empty()) {
            continue;   /* 没有目标的样本不推进去 (addReplay 也会挡掉) */
        }
        /*
           R2: 这一手局面的完整合法集 (调用方按 ply 收集)。没有就给空 -> 旧口径。
        */
        if (legalPerStep != nullptr && t < legalPerStep->size() &&
            !(*legalPerStep)[t].empty()) {
            legal = (*legalPerStep)[t];
        } else {
            legal.clear();
        }
        /*
           信任域 (2026-09): **入库时**把这个局面的策略概率算一份存下来, 作为 PPO
           ratio 的分母 p_old。
           为什么必须现在算: `learnFromReplay` 时 actor 已经被更新过, 那时重算出来的是
           p_new; 拿 p_new 当分母等于恒等比值 1, 裁剪项完全失效 —— 那正是本仓库改版前
           的状态 (策略项只有交叉熵 = 行为克隆, 见 ppo.h 顶部"无 clip"的自述)。
           口径: 用 actionMasked (合法集上归一, Z≡1), 与 accumulateGradSparse 里的
           probs 同一归一化 —— 两边口径不同的话 ratio 会带一个常数因子, 裁剪阈值
           就失去意义。取不到 (没有合法集/没有梯度缓冲) 时留空 -> 自动退化。
        */
        std::vector<float> oldProb;
        if (!legal.empty()) {
            if (!ppo.actionMasked(trajectory[t].state, legal, oldProb)) {
                oldProb.clear();
            }
        }
        /*
           ---- [2026-10 第六轮] 入池前的样本过滤 (两个阈值都默认 0 = 关) ----
           为什么要有它: 打弱对手时"已经赢定的局面"会占掉很大一部分样本, 而那种
           局面上 π 目标近乎 one-hot —— 交叉熵的梯度信息量≈0, 但样本量照占。
           两条判据各管一件事:
             * `sampleFilterTop1Share`: π 的最大份额超过它 ⇒ 这一手没有选择余地;
             * `sampleFilterValueAbs`  : |折现回报| 超过它 ⇒ 一边倒的局面。
           计数写在 `keptSamples/filteredSamples` 里 —— "过滤掉多少"必须是个读数,
           否则调阈值就成了没依据的手感 (本工程的惯例如是)。
        */
        bool keepSample = true;
        double sumProb = 0.0;
        float maxProb = 0.0f;
        for (std::size_t i = 0; i < prob.size(); i++) {
            sumProb += (double)prob[i];
            if (prob[i] > maxProb) { maxProb = prob[i]; }
        }
        const double top1Share = (sumProb > 0.0) ? ((double)maxProb / sumProb) : 0.0;
        if (sampleFilterTop1Share > 0.0f && top1Share > (double)sampleFilterTop1Share) {
            keepSample = false;
        }
        if (keepSample && sampleFilterValueAbs > 0.0f &&
            std::fabs((double)returns[t]) > (double)sampleFilterValueAbs) {
            keepSample = false;
        }
        if (!keepSample) {
            filteredSamples++;
            continue;
        }
        keptSamples++;
        /*
           阈值校准用的读数（与过滤开关无关, 总是记）: π 的 top-1 份额落在哪一档。
           第一轮实测就是靠它发现的"8 sims 下 0.9 的阈值一个都没滤掉"。
        */
        {
            int bin = 0;
            if (top1Share > 0.8) { bin = 4; }
            else if (top1Share > 0.6) { bin = 3; }
            else if (top1Share > 0.4) { bin = 2; }
            else if (top1Share > 0.2) { bin = 1; }
            keptShareBins[bin]++;
            keptTop1ShareSum += top1Share;
            keptShareCount++;
        }
        /*
           [2026-12-18 §T5] 辅助目标: 对手在第 t+1 步的决策分布 + 那个局面的**完整合法集**
           (掩码 softmax 的分母必须是完整合法集, 与主任务同一纪律)。
           取不到 (最后一步 / 调用方没给 legalPerStep) 就留空 ⇒ 这条样本不参与辅助损失。
           ⚠ 镜像增广那一支**不**带辅助目标: 对手着法在镜像后的下标要另算一遍, 而
             "辅助头"这一支本轮只走非镜像路径 (写一半的镜像目标比没有更糟)。
        */
        oppLegal.clear();
        if (auxOppCoef != 0.0f && t + 1 < trajectory.size() &&
            !oppIdxAll[t].empty() && legalPerStep != nullptr &&
            t + 1 < legalPerStep->size() && !(*legalPerStep)[t + 1].empty()) {
            oppLegal = (*legalPerStep)[t + 1];
        }
        ppo.addReplay(trajectory[t].state, idx, prob, returns[t], legal, oldProb,
                      oppLegal, oppLegal.empty() ? std::vector<int>() : oppIdxAll[t],
                      oppLegal.empty() ? std::vector<float>() : oppProbAll[t],
                      /* [2026-12-18 §T5] 局面评估预测 / 危险棋子预测 的目标 */
                      auxEvalCoef != 0.0f && t < posEvalAll.size(),
                      (t < posEvalAll.size()) ? posEvalAll[t] : 0.0f,
                      auxDangerCoef != 0.0f && t < hasDangerAll.size() && hasDangerAll[t] != 0,
                      (t < dangerAll.size()) ? dangerAll[t] : std::vector<int>(),
                      /* [§T1] 危险头的 softmax 合法集 (我方棋子格) + 目标格 */
                      (t < myMaskAll.size()) ? myMaskAll[t] : std::vector<int>(),
                      (t < dangerTgtAll.size()) ? dangerTgtAll[t] : -1,
                      /* [§T2] 终局势能预测的目标 Φ(s_N) (该步走子方视角) */
                      auxTermEvalCoef != 0.0f && t < termEvalAll.size(),
                      (t < termEvalAll.size()) ? termEvalAll[t] : 0.0f,
                      /* [§T3/§T5] 对手下一步战术事件类别 / 终局方式类别 */
                      auxTacticsCoef != 0.0f && t < hasTacticsAll.size() && hasTacticsAll[t] != 0,
                      (t < tacticsAll.size()) ? tacticsAll[t] : 0,
                      auxEndCoef != 0.0f && t < hasEndAll.size() && hasEndAll[t] != 0,
                      (t < endAll.size()) ? endAll[t] : 0,
                      /*
                         [2026-12] 真 PPO 的两个字段: 实际走过的那一手 + 该步优势。
                         `policyObjective == Distill` (默认) 时**不被读** ⇒ 逐位不变。
                      */
                      trajectory[t].sampledAction,
                      (t < advantages.size()) ? advantages[t] : 0.0f);

        if (mirrorAugment) {
            mirrorIdx.resize(idx.size());
            for (std::size_t i = 0; i < idx.size(); i++) {
                mirrorIdx[i] = mirrorActionIdx(idx[i]);
            }
            mirrorLegal.resize(legal.size());
            for (std::size_t i = 0; i < legal.size(); i++) {
                mirrorLegal[i] = mirrorActionIdx(legal[i]);
            }
            mirrorPlanes(trajectory[t].state, mirrorState);
            /*
               镜像样本的 p_old: 策略在镜像局面上必须**重新算**而不是把 oldProb 重排 ——
               规范视角下"镜像局面"与"原局面"是两个不同的输入, π(镜面) 一般 ≠ π(原面),
               把概率按镜像下标搬过去会得到一个错的 ratio 分母 (不会报错, 只是噪声)。
               镜像后的合法集用 mirrorLegal, 但**状态**必须用镜像后的状态。
            */
            std::vector<float> mirrorOld;
            if (!mirrorLegal.empty()) {
                if (!ppo.actionMasked(mirrorState, mirrorLegal, mirrorOld)) {
                    mirrorOld.clear();
                }
            }
            ppo.addReplay(mirrorState, mirrorIdx, prob, returns[t], mirrorLegal, mirrorOld,
                          /* [2026-12] 镜像样本的新口径字段: 动作下标必须**镜像后**的那个
                             (与 mirrorIdx/mirrorLegal 同一处理), 优势照抄 (镜像不改变 A).
                             默认 Distill 口径下这两个参数不被读。 */
                          std::vector<int>(), std::vector<int>(), std::vector<float>(),
                          false, 0.0f, false, std::vector<int>(), std::vector<int>(), -1,
                          false, 0.0f, false, 0, false, 0,
                          (trajectory[t].sampledAction >= 0)
                              ? mirrorActionIdx(trajectory[t].sampledAction) : -1,
                          (t < advantages.size()) ? advantages[t] : 0.0f);
        }
    }

    /*
       池子够大就开始批量学习: 每次采样 batchSize 条、过 epochs 遍, 一次优化器更新。

       [2026-09 F1-同型] `learnStepsPerEpisode` (默认 1 = 与改动前逐位一致):
       `learnFromReplay` 无论抽多少样本都**只调一次优化器** (rl/ppo.cpp 的 applyGradients),
       所以原来"一局 = 1 步"。实测 `train_ppo --games=20` 一共只有约 **20 步** RMSProp ——
       而这一步的位移还被逐张量 L2 归一化定死成 ~lr, 于是"20 局之后权重几乎没动"。
       这与 SAC 那一轮定位到的主缺陷 (目标网 20 局只移动 2~4%) 是**同一类**问题:
       "学习节拍相对于会话长度太小", 只是它表现在优化器步数上而不是目标网上。
       设成 K 就是"每局把池子里的经验过 K 个批" (每批都重新抽样), 用来做 A/B。
    */
    if (replayBatchSize > 0 && ppo.replaySize() >= (std::size_t)replayBatchSize) {
        /*
           [2026-11 D2] 节拍与产出解耦: `reuseTarget` 是"每新增一条样本要被学几次"。

           为什么需要它 (本轮实测): 默认 `learnStepsPerEpisode = 1` 与"这一局入了多少
           样本"无关 ⇒ R = (batch × epochs × steps) / adds ≈ 128/120 = **1.07**, 也就是
           "每份数据平均只被看一次, 池子在当队列用"。而实测经济学支持更高的 R:
           生产 400 sims 下生成一条 **1101 ms**, 重放一条只要 **41 ms**(26.9×)。

           算式 (与 D0.1 的读数同一口径):
             steps = ceil(reuseTarget × 本局入池条数 / (batchSize × epochs))
           `reuseTarget = 1` 且本局 120 条时 ceil(120/128) = 1 ⇒ **与改动前逐位相同**
           (这就是本项的"默认不变"保证)。
           算式与**优先级** (三档, 从上到下):
             1. `learnStepsPerEpisode > 1` ⇒ 显式步数覆盖 (既有语义, A/B 用);
             2. `reuseTarget > 1`        ⇒ 按本局产出算: ceil(reuseTarget × adds / (批 × epoch));
             3. 两者都是默认值           ⇒ **1 步** (= 与改动前逐位相同)。
           ⚠ 为什么第 1 档写成 `> 1` 而不是 `> 0`: 它的**默认值就是 1**。
             第一版写成 `> 0` 优先, 于是 `--reuse-target=4` 永远走不到 (实测: R 仍是 1.07),
             这是个"旋钮看起来接上了、其实被另一条默认值短路"的典型 —— 必须用"非默认值"
             而不是"非零值"来表达"显式覆盖"。
        */
        int steps = 1;
        if (learnStepsPerEpisode > 1) {
            steps = learnStepsPerEpisode;
        } else if (reuseTarget > 1) {
            const long long adds = ppo.replayAdds() - addsBefore;
            const long long denom = (long long)replayBatchSize * (long long)((replayEpochs > 0) ? replayEpochs : 1);
            if (adds > 0 && denom > 0) {
                const long long want = ((long long)reuseTarget * adds + denom - 1) / denom;
                if (want > (long long)steps) { steps = (int)want; }
            }
        }
        for (int i = 0; i < steps; i++) {
            if (learnFromReplayDispatch()) {
                learnSteps++;    /* 决策收尾的上报判据 (见头文件 learnSteps) */
            }
        }
    }
}

/* ------------------------------------------------------------------
 *  B-5: 置换表 + 子树复用 (见头文件里那一大段说明)
 *
 *  acquireRoot 是三个搜索入口唯一的"取根"入口。它做三件事:
 *    1. 算当前局面的 Zobrist 键, 查置换表;
 *    2. 命中且**从上一棵树的根 ≤ 2 步可达** -> 复用那个节点 (连带子树与统计);
 *       否则新建一个根 (并把键登记进表);
 *    3. 节点数超过 treeNodeCap 时先把整棵树丢掉 (内存兜底)。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::resetSearchTree()
{
    nodes.clear();
    /*
       [2026-11 O26] 预留一小段容量: 树在自对弈里会一路长到 treeNodeCap, 而 `nodes`
       从不 reserve ⇒ 增长时要把**每个节点里 3 个 vector** 连同先验缓存整体搬迁多次。
       这里刻意只预留 4096 个 (不是 treeNodeCap=50000): 预留 50k 会一次性占掉 ~10 MB,
       而绝大多数决策只用到几百个节点 —— 4096 覆盖"常见局"的绝大多数增长, 再往后
       的扩容代价被均摊到很长的生命周期里。
       `reserve` 只增不减, 所以它是**跨决策复用**的 (不会每次 reset 都花一次分配)。
    */
    if (nodes.capacity() < 4096) {
        nodes.reserve(4096);
    }
    m_tt.clear();
    m_rootID = -1;
    m_reuseHits = 0;
    m_nodesCreated = 0;
    /* 新一局: 根噪声的手数计数与"加噪后先验"一并失效 (见 rootNoise 的说明) */
    m_plyInGame = 0;
    m_rootNoiseActive = false;
    m_rootPriorNoised.clear();
}

bool PPOMCTSAgent::reachableWithin(int fromID, int targetID, int maxDepth) const
{
    if (fromID < 0 || targetID < 0) {
        return false;
    }
    if (fromID == targetID) {
        return true;
    }
    if (maxDepth <= 0 || (std::size_t)fromID >= nodes.size()) {
        return false;
    }
    /* 逐层向下 BFS (只看 childIDs; 两层在 80 次模拟的树上最多几千个节点, 可忽略) */
    std::vector<int> frontier;
    frontier.push_back(fromID);
    for (int d = 0; d < maxDepth; d++) {
        std::vector<int> next;
        for (std::size_t k = 0; k < frontier.size(); k++) {
            const int id = frontier[k];
            if ((std::size_t)id >= nodes.size()) {
                continue;
            }
            const std::vector<int>& kids = nodes[(std::size_t)id].childIDs;
            for (std::size_t c = 0; c < kids.size(); c++) {
                if (kids[c] == targetID) {
                    return true;
                }
                next.push_back(kids[c]);
            }
        }
        if (next.empty()) {
            return false;
        }
        frontier.swap(next);
    }
    return false;
}

int PPOMCTSAgent::acquireRoot(int color, bool withRootNoise)
{
    /*
       根噪声的手数: `ply` 是**本手**的编号 (0 起), 只在自对弈取数据时递增 ——
       评测/对局路径不计数, 于是噪声退火不会被"下过多少盘"污染。
       每次取根都要先把上一手的 m_rootNoiseActive 清掉, 否则关掉噪声后根上还会
       残留上一手的加噪先验。
    */
    const int ply = m_plyInGame;
    if (withRootNoise) {
        m_plyInGame++;
    }
    m_rootNoiseActive = false;

    /*
       treeReuse = false 时**逐字复现改动前**的行为: 每 ply 一棵新树 (原来是 nodes.clear())。
       注意只清树、不清计数器 —— m_nodesCreated / m_reuseHits 是整局的累计量, 两条路都要能比。
    */
    if (!treeReuse) {
        nodes.clear();
        m_rootID = -1;
    }

    /*
       键必须按"轮到 color 走"算: Chess::computeHash() 把 sideToMove 也算进去, 而调用方
       棋盘上的 sideToMove 不一定等于 color (测试里就是 reset() 之后直接走 BLACK)。
       这里临时对齐再还原, 保证同一个局面在任何调用路径下算出的键都一样。
    */
    const int savedSide = chess.sideToMove;
    chess.sideToMove = color;
    const unsigned long long key = chess.computeHash();
    chess.sideToMove = savedSide;

    int reused = -1;
    if (treeReuse) {
        std::unordered_map<unsigned long long, int>::const_iterator it = m_tt.find(key);
        if (it != m_tt.end()) {
            const int idx = it->second;
            if (idx >= 0 && (std::size_t)idx < nodes.size() &&
                nodes[(std::size_t)idx].hash == key) {
                /*
                   只在"从上一棵树的根往下 ≤ 2 步可达"时接受 —— 上一局的节点 (以及每个
                   新对局都会遇到的初始局面) 必然不可达, 于是自动退化成新开一棵树,
                   不会把上一局的访问计数/陈旧先验带进新一局。理由见头文件。
                */
                if (m_rootID < 0 || reachableWithin(m_rootID, idx, 2)) {
                    reused = idx;
                }
            }
        }
    }

    /*
       [2026-11 O7] **内存兜底必须在"复用成功"时也生效**。

       原来是 `if (reused < 0 && nodes.size() >= treeNodeCap)` —— 而纯自对弈里
       "落子到达的局面 = 上一棵树的孩子", 复用几乎 100% 命中 ⇒ 这个 if **永远不执行**,
       可每 ply 仍然新增 `simulations` 个节点。60 ply × 1600 模拟 → 10⁵ 量级节点,
       每个节点还带 ~40 条 `untriedSteps` 副本 (≈1.9 KB) ⇒ 数百 MB, 而且 `nodes`
       从不 reserve (增长时每个节点的 3~5 个 vector 全要搬迁)。
       也就是说: cap 恰恰在**最需要它的那条路径上**失效了。

       现在无条件检查; 清树之后 `reused` 的下标作废, 必须显式置 -1 让下面走"新建根"
       (否则会用旧下标去索引已经清空的 nodes —— 那是越界)。
       `key` 仍在作用域内, 所以新根照样会登记进 m_tt。
    */
    if (nodes.size() >= treeNodeCap) {
        resetSearchTree();
        reused = -1;
    }

    if (reused >= 0) {
        m_reuseHits++;
        m_rootID = reused;
        nodes[(std::size_t)reused].parentID = -1;
        nodes[(std::size_t)reused].parentAction = -1;
        if (withRootNoise) {
            applyRootNoise(reused, color, ply);
        }
        return reused;
    }

    /* ---- 新建一个根 ---- */
    std::vector<Step*> rootSteps;
    std::vector<int> rootActionIndices;
    RL::Tensor rootActionMask(ACTION_DIM, 1);
    rootActionMask.fill(0.0f);
    getLegalActions(color, rootSteps, rootActionIndices, rootActionMask);

    if (rootActionIndices.empty()) {
        /*
            这个局面没有合法走法 (被将死/困毙/无棋可走) —— 不建节点, 返回 -1 让调用方
            走"当前走子方输了"的分支 (三个入口原来各自用 rootSteps.empty() 判这一条,
            B-5 把它收进这里, 移动生成只做一次)。
        */
        Steps::instance().put(rootSteps);
        m_rootID = -1;
        return -1;
    }

    AZNode rootNode(-1, -1, ::Step(), 0.0f, color, key, 0);
    for (std::size_t i = 0; i < rootActionIndices.size(); i++) {
        rootNode.untriedActionIndices.push_back(rootActionIndices[i]);
        rootNode.untriedSteps.push_back(*rootSteps[i]);
    }
    Steps::instance().put(rootSteps);

    nodes.push_back(std::move(rootNode));   /* [2026-11 O26] 同 runOneSimulation 的说明 */
    const int id = (int)nodes.size() - 1;
    m_nodesCreated++;
    if (treeReuse && ttMaxDepth >= 0) {
        m_tt[key] = id;
    }
    m_rootID = id;
    if (withRootNoise) {
        applyRootNoise(id, color, ply);
    }
    return id;
}

/* ------------------------------------------------------------------
 *  applyRootNoise: 把根节点的先验换成 (1-eps)P + eps·Dir(alpha)
 *
 *  为什么在"取根"这里做, 而不是等第一个孩子被展开时: 根的先验要同时影响两件事 ——
 *  (a) 未展开着法的**展开顺序** (pickUntriedByPrior 按先验挑最大的),
 *  (b) 已展开孩子存下来的 `prior`, 也就是 PUCT 的 U 项。
 *  两者都必须用加噪后的先验, 否则噪声只改了顺序、没改探索强度, 等于白加。
 *
 *  口径: 稀疏前向 `ppo.actionMasked`, 与 pickUntriedByPrior 完全一致 (合法集上归一),
 *  所以"加噪前的 P"和搜索实际用的 P 是同一个东西。
 *
 *  eps 按手数线性退火: 第 0 手 eps = rootNoiseEps, 到 rootNoiseMoves 手降到 0
 *  (之后整个函数直接返回, 不再有任何开销)。
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::applyRootNoise(int rootID, int color, int ply)
{
    if (!rootNoise || rootNoiseEps <= 0.0f) {
        return;
    }
    if (ply >= rootNoiseMoves) {
        return;                     /* 开局阶段已过: 残局要收敛, 不加噪声 */
    }
    if (rootID < 0 || (std::size_t)rootID >= nodes.size()) {
        return;
    }

    /* 根的**完整合法着法集** (未展开 ∪ 已展开孩子的 parentAction) —— 与先验同一口径 */
    std::vector<int> legalIdx;
    legalIndicesOf(rootID, legalIdx);
    if (legalIdx.empty()) {
        return;
    }

    /* 网络先验: 显式按 color 编码 (此刻 chess.sideToMove 未必等于 color) */
    const int savedSide = chess.sideToMove;
    chess.sideToMove = color;
    RL::Tensor rootState(STATE_DIM, 1);
    encodeState(rootState);
    chess.sideToMove = savedSide;

    std::vector<float> probs;
    ppo.actionMasked(rootState, legalIdx, probs);

    /* Dirichlet(alpha) 噪声与线性退火 */
    std::vector<float> noise(legalIdx.size());
    RL::Random::dirichlet(noise, rootNoiseAlpha);

    const float t = (rootNoiseMoves > 1)
                        ? (float)ply / (float)(rootNoiseMoves - 1)
                        : 0.0f;
    float eps = rootNoiseEps * (1.0f - (t > 1.0f ? 1.0f : t));
    if (eps <= 0.0f) {
        return;
    }

    m_rootPriorNoised.assign((std::size_t)ACTION_DIM, 0.0f);
    for (std::size_t i = 0; i < legalIdx.size(); i++) {
        const int a = legalIdx[i];
        if (a < 0 || a >= ACTION_DIM) {
            continue;
        }
        const float p = (i < probs.size()) ? probs[i] : 0.0f;
        m_rootPriorNoised[(std::size_t)a] = (1.0f - eps) * p + eps * noise[i];
    }
    m_rootNoiseActive = true;
}

/* ------------------------------------------------------------------
 *  learnFromSearchStep —— 一次真实决策 -> 一条 AlphaZero 软目标样本 (+ 一次批更新)
 *
 *  与 SACAZAgent::learnFromSearchStep 同一形态, 但**损失与信任域是 PPO 的**:
 *  样本直接进 RL::PPO 的回放池 (软目标 π_MCTS + 完整合法集 + 采集时策略概率),
 *  池子够一个批 (replayBatchSize) 时调一次 learnFromReplay —— 与后台训练的
 *  commitEpisode → learnFromReplay 是同一条学习口径, 不引入 SAC 那种 off-policy
 *  最大熵 actor (详见头文件 learnFromSearch 的说明)。
 *
 *  价值目标与 rollout 口径**逐字一致** (单步):
 *      target = r' + γ·finalOutcome
 *      r'      = shapedStepReward(r, Φ(s)α, Φ(s')α, γ)   ← 与 applyPotentialShaping 同一式
 *      finalOutcome = done ? (outcomeForMover − Φ(s')α) : clamp(−V(s'), −1, 1)
 *  代入 done 那一支化简得 `target = r + Φ(s)α + γ·outcomeForMover` —— 这正是
 *  终局回填 (notifyGameResult) 重写同一个样本时要用的式子, 所以样本里存下了
 *  rawReward 与 phiBeforeScaled (见 rl/ppo.h 的 ReplaySample)。
 *
 *  三条必须保证的细节 (与 SAC 那边是同一组):
 *   1. **对棋盘零副作用**: 即时奖励在 moveForward **之前**算 (被吃子此刻还活着),
 *      试走完 moveBack, 并恢复 sideToMove;
 *   2. **动作下标与合法集同源**: 合法集由 getLegalActions 给, π 的下标来自
 *      visitDistribution, 两者都是 stepToActionIdx 的同一套编码;
 *   3. **采集时策略概率**: 用**当前** actor 在该局面的合法集概率算 oldProb 入库 ——
 *      训练时 actor 已经变过, 现场重算出来的是 p_new, 拿它当 ratio 分母等于没有
 *      信任域 (见 rl/ppo.h 的 oldProb 说明)。
 * ------------------------------------------------------------------ */
bool PPOMCTSAgent::learnFromSearchStep(int color, int actionIdx, const Step &step,
                                       const RL::Tensor &piVisit, bool learn)
{
    (void)actionIdx;          /* 同一套编码下的选中动作; 软目标样本不需要单独存它 */
    ppoTrainTrace("[lfs] step enter valid=%d color=%d\n", (int)step.valid, color);
    if (!step.valid) {
        return false;
    }
    /*
       [2026-12-25] 在线学习 (人机/对弈的"真实决策样本") 也是训练入口 ⇒ 这里同样套
       "界面口径"的策略目标 (hint<0 ⇒ 不动 ⇒ 命令行/台测路径逐位不变)。
    */
    applyTrainingObjectiveFromHint();
    /*
       1) s 的状态编码: 显式用 color —— selectMove 返回前已把 sideToMove 还原成
       调用方的值, 它不一定等于 color (测试里就是这么压的), 不能靠 encodeState。
    */
    RL::Tensor state(STATE_DIM, 1);
    encodeStateFor(color, state);

    /* 2) 合法集 (π 的下标空间) */
    std::vector<Step *> legalSteps;
    std::vector<int> legalIdx;
    RL::Tensor mask(ACTION_DIM, 1);
    getLegalActions(color, legalSteps, legalIdx, mask);
    Steps::instance().put(legalSteps);
    if (legalIdx.empty()) {
        return false;
    }

    /* 3) 即时奖励: 必须在落子之前 (落子会把被吃子置 alive=false) */
    const float rawReward = computeReward(step, color);

    /* 4) 势能 Φ(s) / Φ(s'): 试走一手, 拿 s' / done / V(s') */
    const float alpha = (potentialShaping && shapingAlphaEffective() != 0.0f)
                            ? shapingAlphaEffective() : 0.0f;
    const float phiBeforeScaled = alpha * potentialOf(color);
    const int savedSideToMove = chess.sideToMove;
    chess.sideToMove = color;
    RL::Tensor nextState(STATE_DIM, 1);
    Step applied = step;
    double dummy = 0.0;
    chess.moveForward(&applied, dummy);
    const float phiAfterScaled = alpha * potentialOf(chess.sideToMove);
    const int gameResult = chess.getResult(chess.sideToMove);
    const bool done = (gameResult != Chess::RESULT_ONGOING);
    encodeState(nextState);   /* sideToMove 此刻 = 对手, 与 rollout 的 nextState 同口径 */
    float finalOutcome;
    if (done) {
        /* 终局: 真实胜负 − Φ(s') —— 与 exploreAndTrain 的 finalOutcome 同一式。
           [2026-11] 终局缩放只乘在"真实胜负"上, 不乘 PBRS 边界项 (见 commitEpisode);
           [2026-11 防黑客] 和棋改走 `drawTerminalValue()` (默认 0 ⇒ 逐位不变) */
        const float z = (gameResult == Chess::RESULT_DRAW)
                            ? drawTerminalValue()
                            : outcomeForMover(gameResult, color) * terminalRewardScale();
        finalOutcome = z - phiAfterScaled;
    } else {
        finalOutcome = -(float)ppo.value(nextState);
        finalOutcome = std::max(-1.0f, std::min(1.0f, finalOutcome));
        /* [2026-11] 自举值同样被终局缩放 (贪婪口径下"未来"与"终局"一起缩) */
        finalOutcome *= terminalRewardScale();
    }
    chess.moveBack(&applied, dummy);
    chess.sideToMove = savedSideToMove;

    /* 5) 价值目标: 单步折现回报 (与 commitEpisode 的 returns[last] 同口径) */
    const float shapedReward = shapedStepReward(rawReward, phiBeforeScaled,
                                                phiAfterScaled, gamma);
    const float valueTarget = shapedReward + gamma * finalOutcome;

    /* 6) π_MCTS 稀疏化 + 采集时策略概率 (ratio 裁剪的分母) */
    RL::Tensor pi = piVisit;          /* 拷贝一份: Tensor 的 const 取值接口口径不一 */
    std::vector<int> piIdx;
    std::vector<float> piProb;
    for (std::size_t k = 0; k < legalIdx.size(); k++) {
        const int a = legalIdx[k];
        if (a >= 0 && a < ACTION_DIM && pi[(std::size_t)a] > 0.0f) {
            piIdx.push_back(a);
            piProb.push_back(pi[(std::size_t)a]);
        }
    }
    if (piIdx.empty()) {
        return false;                 /* 一次都没展开: 没有策略目标可学 */
    }
    std::vector<float> oldProb;
    if (!ppo.actionMasked(state, legalIdx, oldProb)) {
        oldProb.clear();              /* 取不到就退化 (与 commitEpisode 同一做法) */
    }

    /* 7) 入池 + 池子够一个批时学一次 (与 commitEpisode 的同一条约定)
       [2026-11 Q2] `learn=false` = 只记录不更新 (recordDecisionSamples 那条路):
       样本照常带 isDecision/终局回填所需的字段, 但不触发优化器。 */
    ppo.addReplay(state, piIdx, piProb, valueTarget, legalIdx, oldProb);
    {
        RL::PPO::ReplaySample &slot = ppo.replay.back();
        slot.isDecision = true;
        slot.done = done;
        slot.rawReward = rawReward;
        slot.phiBeforeScaled = phiBeforeScaled;
        /*
           [2026-12-25] **RL 口径下这条样本也要能进策略梯度**。
           决策样本原来只带"监督目标" (π_MCTS 分布 + 终局值), `sampledAction` / `advantage`
           都是空的 ⇒ 界面口径一旦切到 `ClippedPpo` (行为克隆关 ⇒ RL), `accumulateGradSparse`
           会把这些样本**静默**丢出策略项 (只更 critic) —— 那正是本工程最怕的"静默退化"。
           所以在这里补齐:
             sampledAction = 这一手**真正走出**的动作 (`actionIdx`, 原来被 (void) 掉了);
             advantage     = **一步 TD 误差** `valueTarget − V(s)` (与 GAE 的 δ_t 同一个式子)。
           ⚠ 监督蒸馏口径 (Distill) 下这两个字段不被读 ⇒ 对旧口径零影响。
        */
        slot.sampledAction = actionIdx;
        {
            const float vNow = ppo.value(state);
            slot.advantage = valueTarget - (std::isfinite((double)vNow) ? vNow : 0.0f);
        }
    }
    if (learn && replayBatchSize > 0 && ppo.replaySize() >= (std::size_t)replayBatchSize) {
        ppoTrainTrace("[lfs] step batch 达到 (pool=%zu >= %d), 调 learnFromReplay\n",
                      ppo.replaySize(), replayBatchSize);
        if (learnFromReplayDispatch()) {
            learnSteps++;
            ppoTrainTrace("[lfs] step 更新完成 learnSteps=%d loss=%g\n",
                          learnSteps, (double)getLastTrainLoss());
            return true;              /* 真的更新了一次 (界面据此上报损失) */
        }
    }
    return false;
}

/* ------------------------------------------------------------------
 *  notifyGameResult —— 终局回填 (与 SAC 的 notifyGameResult 同一条通道)
 *
 *  细节 (与 SAC 逐条对应):
 *   1. **幂等**: 先找"最后一条真实决策样本"; 它已经带终局就直接返回 true ——
 *      "AI 自己把对方将死"那一手在 learnFromSearchStep 里已经写过终局, 而棋盘的
 *      终局通知在三个点上都会发, 同一条样本被通知两次是常态, 不是异常。
 *   2. **目标按"最后一步 = 终局"换算**: target = r + Φ(s)α + γ·terminal ——
 *      与 learnFromSearchStep 的 done 分支化简后同一个式子。
 *   3. 改写完立刻学一次 (与 SAC 同一做法); 池子不够一个批时那条样本先躺在池里,
 *      等后面的批次抽到它 (既有行为, 不另造旁路)。
 * ------------------------------------------------------------------ */
bool PPOMCTSAgent::notifyGameResult(int chessResult, int perspective)
{
    if (chessResult == Chess::RESULT_ONGOING) {
        return false;      /* 还有棋可走: 不是终局, 什么都不该发生 */
    }
    for (auto it = ppo.replay.rbegin(); it != ppo.replay.rend(); ++it) {
        if (!it->isDecision) {
            continue;      /* rollout / 自对弈样本: 不是"这一局的真实决策", 跳过 */
        }
        if (it->done) {
            return true;   /* 已经带终局 (自己将死对方那一手): 幂等, 不重复写 */
        }
        it->done = true;
        /* [2026-11] 终局缩放 (贪婪杀敌口径; 默认 1.0 ⇒ 逐位不变): 只缩终局那一项;
           [2026-11 防黑客] 和棋改走 drawTerminalValue() (默认 0 ⇒ 逐位不变) */
        const float terminal = (chessResult == Chess::RESULT_DRAW)
                                   ? drawTerminalValue()
                                   : outcomeForMover(chessResult, perspective)
                                         * terminalRewardScale();
        it->valueTarget = it->rawReward + it->phiBeforeScaled + gamma * terminal;
        /*
           [2026-12-25] 终局回填之后, RL 口径要的**一步 TD 优势**也得跟着重算
           (否则它还是"没终局时"那个值: `A = 目标 − V(s)` 与 GAE 的 δ_t 同式)。
           只对带 sampledAction 的样本做 (监督路径不带 ⇒ 不动)。
        */
        if (it->sampledAction >= 0) {
            const float vNow = ppo.value(it->state);
            it->advantage = it->valueTarget - (std::isfinite((double)vNow) ? vNow : 0.0f);
        }
        if (replayBatchSize > 0 && ppo.replaySize() >= (std::size_t)replayBatchSize) {
            if (learnFromReplayDispatch()) {
                learnSteps++;
            }
        }
        return true;
    }
    return false;          /* 池里没有真实决策样本 (learnFromSearch 关着 / 一步没走) */
}

bool PPOMCTSAgent::lastDecisionSample(float &reward, bool &done) const
{
    for (auto it = ppo.replay.rbegin(); it != ppo.replay.rend(); ++it) {
        if (!it->isDecision) {
            continue;
        }
        reward = it->rawReward;
        done = it->done;
        return true;
    }
    return false;
}

/* ------------------------------------------------------------------
 *  selectMove:  监督蒸馏+MCTS for a single move decision
 *
 *  1. Encode the current board state
 *  2. Run MCTS simulations:
 *     - Selection: traverse tree using PUCT
 *     - Expansion: add a new node
 *     - Evaluation: use PPO value head (no random rollouts)
 *     - Backpropagation: propagate value through path
 *  3. Return the move at the root with highest visit count
 *     (or sample from visit distribution if temp > 0)
 * ------------------------------------------------------------------ */
/* ==================================================================
 *  [2026-11 O12] runOneSimulation —— 一次 MCTS 模拟的**唯一实现**
 * ==================================================================
 *  原来 selectMove / trainSelfPlay / warmupFromCurrent 各自抄了一份 100~160 行的
 *  同构循环体 (选择 / 展开 / 叶子估值 / 备份 / 回退), 三份的注释已经开始各自漂移
 *  (只有 selectMove 那一份写全了 "先验为什么必须来自父节点" 这类理由)。
 *  合并之后:
 *    * 改一次搜索 = 改一处 (本工程历史上"同一处口径在三份里漂开"发生过多次);
 *    * 缓冲统一在 SimScratch 里 (两个 STATE_DIM 张量 + 三个 vector), 循环只剩一行;
 *    * 返回**叶子节点下标** —— C2 的"定招后复核"要在"一次模拟"这个粒度上做,
 *      有了这个入口才可能在同一原语上加深, 而不必再抄第四份循环。
 *  语义与合并前**逐位相同**: 函数体是从 selectMove 那一份逐行搬过来的
 *  (只把局部变量换成 `sc.*`), 一个判断都没改。
 * ================================================================== */
int PPOMCTSAgent::runOneSimulation(int rootID, SimScratch &sc)
{
    sc.path.clear();
    sc.path.push_back(rootID);
    int nodeID = rootID;

    /* ====== Phase 1: SELECTION ======
     *
     * Traverse the tree using PUCT until we reach a node
     * that still has untried actions or is a leaf.
     *
     * We need to execute moves on the actual board to
     * keep it in sync with tree traversal.
     */

    /* We need to replay moves from root to current node */
    /* Build a sequence of steps from root to current node */
    sc.stepsToExecute.clear();     /* [O21] 复用 (见循环外的说明) */

    while (nodes[nodeID].untriedActionIndices.empty()
           && !nodes[nodeID].childIDs.empty()) {

        int parentVisits = nodes[nodeID].visitCount;
        int bestChild = -1;
        double bestPUCT = -std::numeric_limits<double>::max();

        /*
           [2026-11 C3] **只在根上**启用候选带宽: 带外的根孩子不参与 PUCT 选择。
           为什么只限根: 带宽回答的是"这一手在几个方案里比", 深层节点上再收窄
           等于人为截断变化 —— 那是另一件事 (且没法用当前读数验收)。
           什么时候是空的: candidateBand=0 (默认) ⇒ m_band 恒空 ⇒ 这一行一个字节都不执行,
           与改动前**逐位相同**。复核 (C2) 以候选孩子为临时根跑时, `nodeID == rootID`
           仍然成立但 m_band 已被外层清空 (见 selectMove 的收尾), 所以不会被误用。
        */
        const bool useBand = (nodeID == rootID) && !m_band.empty();

        for (int childID : nodes[nodeID].childIDs) {
            if (useBand && !inCandidateBand(childID)) { continue; }
            double puct = getPUCT(childID, parentVisits);
            if (puct > bestPUCT) {
                bestPUCT = puct;
                bestChild = childID;
            }
        }

        if (bestChild < 0) break;

        /* Record the step to execute later */
        sc.stepsToExecute.push_back(nodes[bestChild].step);

        nodeID = bestChild;
        sc.path.push_back(nodeID);
    }

    /* Execute all steps along the path */
    double dummyReward = 0.0;
    for (const Step &s : sc.stepsToExecute) {
        chess.moveForward(&s, dummyReward);
    }

    /* ====== Phase 2: EXPANSION ====== */
    if (!nodes[nodeID].untriedActionIndices.empty()) {
        /*
           Phase 4.1 + R1: 先求**父节点**的策略 (稀疏: 只算合法列), 再按先验挑
           未展开着法。

           边 (parent -> child) 的先验是 P(s_parent, a) = pi_theta(s_parent)[a],
           必须用父节点的网络输出, 而且必须与动作下标处在同一个规范视角。原来的
           代码拿的是子节点的策略 (`childPolicy[chosenAction]`): 那既用错了网络
           (子节点的策略描述的是下一手走棋方的选择), 也用错了视角 —— 换成规范视角
           后两个帧会直接错开, 先验会变成完全无关的数。此刻棋子还没落, 棋盘正是
           父节点局面。

           挑法也从 `std::rand() % size` (随机) 改成**按先验最大**: 随机挑等于让
           先验完全不参与"展开哪个孩子", 而中局约 40 个合法着法、一次决策只有 80
           次模拟, 于是前 ~40 次模拟全花在随机铺开 40 个孩子上。

           R1 (2026-09): `ppo.action(sc.parentState)` (全量 8100 列, 2.07 MB 权重流量)
           换成 `ppo.actionMasked` (只算合法列, ~10 KB) —— 两者在合法集上的相对
           大小完全一致, 所以展开顺序不变 (见 pickUntriedByPrior 的说明)。
        */
        encodeState(sc.parentState);
        const int moveIdx = pickUntriedByPrior(nodeID, sc.parentState,
                                               sc.legalIdx, sc.probs,
                                               sc.prior);
        int chosenAction = nodes[nodeID].untriedActionIndices[moveIdx];
        Step chosenStep = nodes[nodeID].untriedSteps[moveIdx];
        float prior = sc.prior;
        if (prior < 1e-9f) prior = 1e-9f; /* avoid zero prior */

        /* Remove from untried list */
        nodes[nodeID].untriedActionIndices.erase(
            nodes[nodeID].untriedActionIndices.begin() + moveIdx);
        nodes[nodeID].untriedSteps.erase(
            nodes[nodeID].untriedSteps.begin() + moveIdx);

        /* Execute the move */
        chess.moveForward(&chosenStep, dummyReward);

        /* Create child node */
        int nextColor = (nodes[nodeID].currentColor == Stone::COLOR_RED)
                            ? Stone::COLOR_BLACK
                            : Stone::COLOR_RED;

        AZNode newNode(nodeID, chosenAction, chosenStep, prior, nextColor);

        /*
           B-5: 记下这个子局面 (棋子位置 + 走棋方) 的置换表键并登记进去 ——
           下一步真的落子走到这里时, 整棵子树连同访问计数/Q 会被直接复用
           (自对弈里必然命中: 那边两边都是同一个 agent)。键必须现在算: 棋盘刚走完
           chosenStep, 正停在这个子局面上。
        */
        newNode.hash = chess.computeHash();
        newNode.depth = nodes[nodeID].depth + 1;
        if (treeReuse && newNode.depth <= ttMaxDepth) {
            m_tt[newNode.hash] = (int)nodes.size();   /* push_back 之后就是它的下标 */
        }
        m_nodesCreated++;

        /* Pre-compute legal moves for the child */
        std::vector<Step*> childSteps;
        std::vector<int> childActionIndices;
        /* [O21] 展开路径不需要 8100 维掩码 (那里没有读者), 见 getLegalActionsBare */
        getLegalActionsBare(nextColor, childSteps, childActionIndices);

        for (std::size_t i = 0; i < childActionIndices.size(); i++) {
            newNode.untriedActionIndices.push_back(childActionIndices[i]);
            newNode.untriedSteps.push_back(*childSteps[i]);
        }
        Steps::instance().put(childSteps);

        /*
           [2026-11 O26] `std::move` 而不是逐字拷贝: AZNode 里有 **3 个 vector**
           (untriedActionIndices / untriedSteps / childIDs) 加两枚先验缓存数组。
           按值 push_back 会把它们逐个深拷贝一遍 —— 每个模拟一次, 1600 模拟就是 1600 组
           分配; 而 `newNode` 在下面一行之后就再也不用了 (后面只用它的下标)。
           移动是**零语义变化**的 (只把指针搬过去)。
        */
        nodes.push_back(std::move(newNode));
        int newNodeID = (int)nodes.size() - 1;
        nodes[nodeID].childIDs.push_back(newNodeID);

        nodeID = newNodeID;
        sc.path.push_back(nodeID);
    }

    /* ====== Phase 3: EVALUATION ======
     *
     * Instead of random rollouts, use the PPO critic value
     * estimate V(s) as the leaf evaluation.
     *
     * 这里只要**价值**: 叶子自己的策略先验会在它被展开的那次模拟里用到 (那时它
     * 扮演的是"父节点"), 所以不必现在再算一遍。原来的代码每个模拟把同一个局面
     * 算了两遍 (子节点策略 + 叶子估值), 其中策略那一次还是被用错帧的。
     */
    /*
       叶子估值统一走 evaluateLeaf(): **终局叶子给真实 ±1** (而不是交给 critic 猜),
       非终局才用 ppo.value。这一步是诊断仪表盘抓出来的 —— 不做它, 搜索看不见
       一步杀 (bench_diag 实测命中率 0/20)。详见 evaluateLeaf 的注释。
    */
    double reward = evaluateLeafAtNode(nodeID, sc.leafState);   /* [O22] 用节点信息判终局, 免一次走法生成 */

    /* ====== Phase 4: BACKPROPAGATION ====== */
    for (int i = (int)sc.path.size() - 1; i >= 0; i--) {
        nodes[sc.path[i]].visitCount++;
        nodes[sc.path[i]].totalValue += reward;
        reward = -reward;       /* flip perspective */
    }

    /* Undo all moves played during this iteration */
    /* We need to undo in reverse order */
    for (int i = (int)sc.path.size() - 1; i > 0; i--) {
        const Step &s = nodes[sc.path[i]].step;
        chess.moveBack(&s, dummyReward);
    }
    return nodeID;
}

/* ==================================================================
 *  [2026-11 C2] verifyDecision —— 定招后的"复核"
 * ==================================================================
 *  返回**复核之后的定招** (通常就是传进来的 chosenID)。
 *
 *  口径 (三条, 都是为了让这条路径可归因):
 *   1. 候选 = 定招 + 根上 Q 最高的 (verifyCands−1) 个其它已访问孩子。
 *      **默认 verifyCands=2** ⇒ 只取两个 (老口径, 逐位不变): 取更多会摊薄预算,
 *      而复核要回答的是"这一手是不是明显比别的差", 不是重排整棵树;
 *      [2026-12-26] verifyCands 可设 3..8 = **"更深的复核"**, 用于量
 *      "加深思维链值不值" (代价: 候选数×verifySims 从主搜索预算里挪走);
 *   2. **加深用的是同一个原语** (runOneSimulation): 把候选孩子当临时根再跑几轮,
 *      于是展开顺序/先验/叶子估值/备份口径与主搜索**完全一致** —— 复核不是另一套搜索;
 *   3. 换手需要**超出 margin 的优势** (Q 是 O(N) 个样本的估计, 平手时不换):
 *      否则复核会变成"用更多噪声替换原决定", 那是负收益。
 *
 *  只读补充: 复核会真的加深候选子树 (访问数/Q 会变) —— 那正是它的作用:
 *  把预算花在"已经选中或几乎选中"的那条线上。计数 (verifyRuns/verifySwaps)
 *  在调用方维护。
 * ================================================================== */
int PPOMCTSAgent::verifyDecision(int rootID, int chosenID, int simulations)

{
    const AZNode &root = nodes[(std::size_t)rootID];
    if (root.childIDs.size() < 2) {
        return chosenID;                     /* 只有一个孩子: 没有可复核的对手 */
    }
    /* ---- 1) 候选: 定招 + 根上 Q 最高的 (k−1) 个其它已访问孩子 ----
       [2026-12-26] k = verifyCands (默认 2 = 老口径, **逐位不变**)。
       ⚠ 候选必须在**任何 runOneSimulation 之前**挑完: 模拟会 push_back 到 nodes,
         而上面那个 `root` 是节点向量里的引用 —— 模拟之后再读它就是悬垂引用。
       ⚠ 决策路径**零分配**: 候选放在定长数组里 (上界 8), 不 new vector。 */
    int kCand = verifyCands;
    if (kCand < 2) { kCand = 2; }
    if (kCand > 8) { kCand = 8; }
    int cand[8];
    int nCand = 0;
    cand[nCand++] = chosenID;
    for (int slot = 1; slot < kCand; slot++) {
        int bestOther = -1;
        double bestOtherQ = -std::numeric_limits<double>::max();
        for (int cid : root.childIDs) {
            if (cid < 0 || (std::size_t)cid >= nodes.size()) { continue; }
            if (nodes[(std::size_t)cid].visitCount <= 0) { continue; }   /* 没访问过就没有 Q 可比 */
            bool used = false;
            for (int j = 0; j < nCand; j++) { if (cand[j] == cid) { used = true; break; } }
            if (used) { continue; }
            const double qRoot = -nodes[(std::size_t)cid].getQ();        /* 换到根走棋方视角 */
            if (qRoot > bestOtherQ) { bestOtherQ = qRoot; bestOther = cid; }
        }
        if (bestOther < 0) { break; }          /* 没有更多已访问候选: 就复核已挑到的这些 */
        cand[nCand++] = bestOther;
    }
    if (nCand < 2) {
        return chosenID;
    }
    /* ---- 2) 预算: 默认 simulations/8, 夹在 [8, 256] ---- */
    int sims = verifySims;
    if (sims <= 0) {
        sims = simulations / 8;
        if (sims < 8) { sims = 8; }
        if (sims > 256) { sims = 256; }
    }
    /* ---- 3) 对每个候选各自加深, 再按 Q 比较 (定招那一格恒为 cand[0]) ---- */
    double qAfter[8];
    for (int i = 0; i < nCand; i++) { qAfter[i] = 0.0; }
    const int savedRoot = m_rootID;
    SimScratch sc;    /* 所有候选复用一个缓冲 (与 O21 同一条纪律: 决策路径零分配) */
    for (int i = 0; i < nCand; i++) {
        const int cid = cand[i];
        double dummy = 0.0;
        /* 棋盘要真的停在这个候选的局面上, 否则"以它为根"的模拟是错的 */
        chess.moveForward(&nodes[(std::size_t)cid].step, dummy);
        m_rootID = cid;
        for (int s = 0; s < sims; s++) {
            runOneSimulation(cid, sc);
        }
        chess.moveBack(&nodes[(std::size_t)cid].step, dummy);
        qAfter[i] = -nodes[(std::size_t)cid].getQ();
    }
    m_rootID = savedRoot;
    /* 读数: 「加深到底跑了没有」只能靠数 (候选数/每候选模拟数) */
    verifyCandsUsed = nCand;
    verifySimsUsed = sims;
    /* ---- 4) 只有明显更好才换 (margin 是"平手不换"的那条线) ---- */
    if (!std::isfinite(qAfter[0])) {
        return chosenID;                 /* 定招那一格拿不到读数 ⇒ 不改 (与护栏同一口径) */
    }
    int bestIdx = -1;
    for (int i = 1; i < nCand; i++) {
        if (!std::isfinite(qAfter[i])) { continue; }
        if (bestIdx < 0 || qAfter[i] > qAfter[bestIdx]) { bestIdx = i; }
    }
    if (bestIdx < 0) {
        return chosenID;
    }
    if (qAfter[bestIdx] > qAfter[0] + (double)verifyMargin) {
        return cand[bestIdx];
    }
    return chosenID;
}


/* ==================================================================
 *  [2026-11 C3] 候选带宽: 构建与查询
 * ==================================================================
 *  `buildCandidateBand` 取根上"访问数前 k"的孩子作为候选带 (平手时按先验降序,
 *  再平手按节点下标升序 —— **必须有确定的次序**, 否则"同一 seed 选出同一手"
 *  这条断言在带宽开着时会随机飘)。
 *  `inCandidateBand` 是带内查询: 带最多 32 项, 线性扫描比任何哈希都便宜。
 *
 *  ⚠ 带宽只服务**当前这一次搜索**: 调用方 (selectMove) 必须在搜完立刻 `m_band.clear()`
 *   —— 否则 C2 的复核 (以候选孩子为临时根) 会误用它。
 * ================================================================== */
void PPOMCTSAgent::buildCandidateBand(int rootID, int k)
{
    m_band.clear();
    if (rootID < 0 || (std::size_t)rootID >= nodes.size() || k <= 0) {
        return;
    }
    const AZNode &root = nodes[(std::size_t)rootID];
    if ((int)root.childIDs.size() <= k) {
        m_band = root.childIDs;          /* 全部进带 (没有可筛的) */
        m_lastBand = m_band;
        return;
    }
    /* (visits, prior, id) 三元组排序: 先访问数降序, 再先验降序, 最后下标升序 */
    std::vector<int> ids = root.childIDs;
    std::stable_sort(ids.begin(), ids.end(), [this](int a, int b) {
        const int va = nodes[(std::size_t)a].visitCount;
        const int vb = nodes[(std::size_t)b].visitCount;
        if (va != vb) { return va > vb; }
        const double pa = nodes[(std::size_t)a].prior;
        const double pb = nodes[(std::size_t)b].prior;
        if (pa != pb) { return pa > pb; }
        return a < b;
    });
    m_band.assign(ids.begin(), ids.begin() + k);
    m_lastBand = m_band;      /* 只读快照 (见头文件 lastCandidateBand 的说明) */
}

bool PPOMCTSAgent::inCandidateBand(int id) const
{
    for (std::size_t i = 0; i < m_band.size(); i++) {
        if (m_band[i] == id) { return true; }
    }
    return false;
}


Step PPOMCTSAgent::selectMove(int color, int simulations, float temp)
{
    /*
       B-5: 这里原来是无条件 `nodes.clear()` —— 每一步都从零重搜。现在改成向置换表
       要根 (见 acquireRoot): 同一局里"对手刚走的那个局面"如果在我们上一棵树的
       两步以内, 那棵子树连同统计一起接着用。

       注意: 局面来自**另一局**时 (bench/测试里每次都是独立局面) 命中不可达 ⇒ 新开
       一棵树, 行为与改动前逐位相同 —— 这也是"改动不影响独立局面选点"那条断言的依据。
    */
    /*
       评测路径默认**不加**根噪声 (evalRootNoise=false) —— 量棋力时不能掺探索噪声。
       打开它只为诊断 A/B ("Dirichlet 有效性": 同一局面开/关噪声, 看吃子着拿到多少访问)。
    */
    const int rootID = acquireRoot(color, evalRootNoise);

    /*
       [2026-12] 记录本次选点的模拟数 —— `blendHandEval` 的**自动 K 挡**（`leafHandKAuto`，
       现在默认关）用它放大 `K`。⚠ 那个挡的依据（"K=400 时 5.0% / K=2000 时 25.0%"）
       已被量纲修正作废：当时 K 的量纲错了约 200 倍，三格的 tanh 值都在 1e-3 量级
       ⇒ 差别是平局打破而不是剂量反应。见 `agent_strength_eval_2026_12.md` §2.6.1 与 §9。
    */
    lastSelectSims = (simulations > 0) ? simulations : 1;

    /*
       [2026-12 P2 收尾] **时间闸**（`timeBudgetMs > 0` 才生效，默认 0 = 关）。
       从这里开始计时：把 `simulations` 退化成上限, 到时间就停 (见头文件里那段
       为什么必须有的说明: 用"标定 sims"做等时只能到 ±40%, 而 40% 能把结论方向
       翻过来)。`lastUsedSims` 记**真的**跑了多少次模拟。
       ⚠ `overBudget()` 每次模拟查一次 steady_clock (~20 ns), 相对一次模拟的
       ≥0.1 ms 可以忽略 —— 不需要"每 N 次查一次"的折中, 那样反而会在 N 很大时
       让实际时长超出预算。
    */
    const bool useTimeBox = (timeBudgetMs > 0.0f);
    const auto timeBoxStart = std::chrono::steady_clock::now();
    const auto overBudget = [&]() -> bool {
        if (!useTimeBox) { return false; }
        const double el = (double)std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now() - timeBoxStart)
                              .count();
        return el >= (double)timeBudgetMs * 1000.0;
    };
    int usedSims = 0;

    /* 这个局面没有合法走法 (被将死/困毙): 返回"无效走法"让调用方自己判负。
       acquireRoot 已经把棋盘恢复原样 (它只临时对齐 sideToMove 算哈希)。 */
    if (rootID < 0) {
        lastUsedSims = 0;
        return Step();
    }

    /* 这一步的真棋盘视角对齐在下面 (搜索期间 encodeState 依赖 chess.sideToMove) */

    /*
       搜索期间 encodeState 要靠 chess.sideToMove 决定规范视角, 而 moveForward /
       moveBack 会翻转它。调用方传进来的 color 不一定等于棋盘当前的 sideToMove
       (测试里就是 chess.reset() 之后直接 selectMove(BLACK)), 所以先对齐, 结束时
       原样恢复 —— 与 agentrollout.hpp 里同样的理由, 对调用方的棋盘零副作用。
    */
    const int savedSideToMove = chess.sideToMove;
    chess.sideToMove = color;


    /*
       [2026-11 O12] 三段搜索循环的模拟体已合并到 runOneSimulation();
       缓冲 (父/叶张量 + 三个 vector + path/stepsToExecute) 统一在 SimScratch 里。

       [2026-11 C3] **候选带宽** (两阶段: 先想 k 个方案, 再在 k 个里论证):
         ① 先在**不设带宽**的情况下跑 `warm` 次模拟 (默认 max(2k, simulations/8)),
            让根上铺开、拿到统计;
         ② 按访问数取前 k 个孩子作为**候选带**, 之后所有模拟的根层选择只在带内进行;
         ③ 搜完立刻清空带 (m_band), 免得被 C2 的复核或下一次决策复用。
       为什么这能提高"有效深度": 1600 次模拟摊到 40+ 个孩子 ≈ 每个 40 次, 摊薄得厉害;
       把后 7/8 的预算集中到 k 个候选上, 同样的墙钟时间能把线推深一层。
       代价: 带外的着法再也拿不到访问 (这是刻意的取舍) —— 所以**默认关**
       (candidateBand=0), 且必须用对局读数验证是否值得 (本工具有 bench_agent_arena)。
       可断言的强不变量: 带开着时,**被选中的那一手必定在带内** (带外没有访问)。
    */
    SimScratch simScratch;
    if (candidateBand > 0) {
        int bandK = candidateBand;
        if (bandK > 32) { bandK = 32; }
        /*
           ================================================================
            [2026-11 C5] **思考头驱动候选带宽度** (开关 `thinkControl`, 默认关)
           ================================================================
            为什么让搜索参数随局面变: 固定的 k 是"所有局面都值得看同样多的候选"的
            假设, 而实战里"这一手有多难(xiǎn)"差别很大 —— 尖锐局面 (少数几手决定胜负)
            该看少一点、深一点, 平坦局面该多铺开。思考头输出的 `sharpness ∈ (0,1)`
            正是"搜索目标有多尖"的自监督预测量 (见 shared_trunk.hpp 的 C5 一节)。

            控制律 (刻意简单、可读、可断言):
                k' = clamp(round(k · (0.5 + sharpness)), 1, 2k)
              sharpness→0 (平坦) ⇒ k' ≈ k/2 → 更窄更深; →1 (尖锐) ⇒ k' ≈ 1.5k → 更宽。
              **只在 [1, 2k] 内变** —— 上界就是 `candidateBand` 的两倍, 免得一个训练
              早期乱跳的头把带宽放大到"等于没有带"。
            代价: 根上一次额外的骨干前向 (只为拿思考信号), 相对整次决策可忽略。
            ⚠ 关掉 `thinkControl` 时这一整段**一行都不执行** ⇒ 与 C7 的口径逐位相同。
           ================================================================
        */
        if (thinkControl && ppo.hasSharedTrunk() && ppo.thinkingHeadEnabled()) {
            RL::Tensor rootState(STATE_DIM, 1);
            encodeState(rootState);
            std::vector<int> rootLegal;
            rootLegal.reserve(nodes[(std::size_t)rootID].childIDs.size());
            {
                /* 根的完整合法集 = 已展开孩子 ∪ 未展开 (与 Z1 的不变式同一条) */
                const AZNode &r = nodes[(std::size_t)rootID];
                rootLegal = r.untriedActionIndices;
                for (std::size_t i = 0; i < r.childIDs.size(); i++) {
                    rootLegal.push_back(nodes[(std::size_t)r.childIDs[i]].parentAction);
                }
            }
            std::vector<float> thinkProbs;
            float thinkValue = 0.0f;
            if (!rootLegal.empty() &&
                ppo.evalLeafShared(rootState, rootLegal, thinkProbs, thinkValue)) {
                const std::vector<float> &sig = ppo.lastThinkSignals();
                if (sig.size() >= 2) {
                    m_lastSharpness = sig[0];
                    m_lastDecisive  = sig[1];
                    double kd = (double)candidateBand * (0.5 + (double)sig[0]);
                    int k2 = (int)(kd + 0.5);
                    if (k2 < 1) { k2 = 1; }
                    if (k2 > 2 * candidateBand) { k2 = 2 * candidateBand; }
                    bandK = k2;
                    m_lastBandByThink = bandK;
                    m_thinkControls++;
                }
            }
        }
        /*
           ================================================================
            [2026-11 C5-③] **将军延伸**: 决胜局面下，走出将军的那几手**不许被带宽挡掉**
           ================================================================
            先说清它在这个搜索里**是什么** —— 这一步不能靠类比:
            经典引擎的"将军延伸"是"对将军的着法多搜一层"，而这条搜索是 AZ 式的:
            **没有深度概念**（每个节点一旦展开就由 critic 给一个标量值，不存在
            "再深一层"），所以"多搜一层"没有对应物。它在 AZ 里的**等价物**是
            "让这几步不被候选带挤出去" —— 带宽把模拟预算收窄到 k 个候选，而被收窄
            掉的里面如果正好有"走出将军"的那一手，搜索就**结构性地看不见**它。
            这恰恰是本工程记过的病灶类型（"搜索看不见将杀"不可接受）。

            触发条件（与 C5 的意图一致：只在决胜局面触发，避免常态开销）:
                `decisive > checkExtThreshold`（默认 0.5）
            动作: 把根上"走出将军"的合法着法**并进候选带**（已在带内则不动）。
            代价: 根上一次 make/unmake 扫描（中局约 40 手），一次决策一次。
            读数: `m_checkExtensions`（真的被并进带内的着法数）与
                  `m_lastCheckExt`（最近一次加了几个）。
            默认 `checkExtension=false` ⇒ 一行都不执行 ⇒ 与 C7 口径**逐位相同**。

            ⚠ 判"将军"必须**逐手 make/unmake**（不是近似）: 用
              `chess.isInCheck(对手色)`, 并在**同一手**上 moveBack 还原。
              还原顺序与搜索里那三处同一条纪律（错了会让整棵后续搜索都在假局面上跑）。
           ================================================================
        */
        int warm = bandWarmupSims;
        if (warm <= 0) {
            warm = bandK * 2;
            if (warm < simulations / 8) { warm = simulations / 8; }
            if (warm > simulations) { warm = simulations; }
        }
        for (int sim = 0; sim < warm; sim++) {
            if (overBudget()) { break; }   /* [时间闸] 默认关 ⇒ 一次都不跳 */
            runOneSimulation(rootID, simScratch);
            usedSims++;
        }
        /* [2026-11] 顺序是硬约束: **先建带, 再让将军延伸往里加**。
           第一版把延伸写在建带之前, 于是它 push 进 m_band 的东西被
           buildCandidateBand 整个覆盖掉 —— 表现是机制跑了但计数恒为 0。 */
        buildCandidateBand(rootID, bandK);
        if (checkExtension && thinkControl && ppo.hasSharedTrunk() &&
            m_lastDecisive > checkExtThreshold) {
            /*
               ⚠ 扫的是**已展开的孩子**, 不是"未展开的着法" —— 这是第一版最隐蔽的
               一处自相矛盾: 未展开的着法**根本没有孩子节点**, 而候选带里放的是
               **节点下标**, 于是那一版永远加不进任何东西 (计数恒为 0, 而"看起来
               机制在跑")。能被带宽"挡在搜索之外"的, 只可能是已经有节点的那些。
            */
            const AZNode &root = nodes[(std::size_t)rootID];
            int added = 0;
            double restoreReward = 0.0;
            /*
               mover 取**棋盘此刻的走子方**, 而不是 `root.currentColor`:
               延伸跑在建带之后、主搜索之前, 棋盘正是根局面 (与 runOneSimulation
               进入时同一条状态), 所以 `chess.sideToMove` 就是根走子方。
               用棋盘上那一份, 少一层"节点字段有没有被正确初始化"的假设。
            */
            const int mover = chess.sideToMove;
            const std::size_t kidCount = root.childIDs.size();
            m_checkScanKids = (int)kidCount;
            m_checkScanHits = 0;
            for (std::size_t q = 0; q < kidCount; q++) {
                const int cid = root.childIDs[q];
                bool inBand = false;
                for (std::size_t b = 0; b < m_band.size(); b++) {
                    if (m_band[b] == cid) { inBand = true; break; }
                }
                if (inBand) { continue; }          /* 已经在带里 ⇒ 没被挡 */
                Step s = nodes[(std::size_t)cid].step;
                chess.moveForward(&s, restoreReward);
                /*
                   ⚠ 对手色**不能**写成 `-mover`: `Stone::COLOR_RED = 0, COLOR_BLACK = 1`
                   (见 stone.h), 于是 `-mover` 对红方仍是 0 (= 自己)、对黑方是 -1。
                   第一版写的就是 `isInCheck(-mover)` —— "红方走完却去问红方有没有被将"
                   恒为假 ⇒ 计数恒为 0, 而代码看起来完全正常。这是本轮 C5-③ 抓到的
                   第二个自相矛盾 (第一个是"扫未展开的着法却要它的节点下标")。
                   全仓的惯用写法是显式二分 (见 runOneSimulation 里的 nextColor)。
                */
                const int opp = (mover == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                            : Stone::COLOR_RED;
                const bool givesCheck = chess.isInCheck(opp);
                chess.moveBack(&s, restoreReward);
                if (!givesCheck) { continue; }
                m_checkScanHits++;                 /* [读数] 带外孩子里有几个是将军 */
                m_band.push_back(cid);
                added++;
            }
            /*
               [读数] 再扫一遍**未展开**的合法着法, 只为了回答"这个局面到底有没有
               将军着法"。它无法被并进带 (没有节点下标), 但"命中 0"必须能被区分成
               "这一手还没展开"与"判将军写错了" —— C5-③ 的一整轮排查就卡在这个区分上。
            */
            for (std::size_t i = 0; i < root.untriedSteps.size(); i++) {
                Step s = root.untriedSteps[i];
                chess.moveForward(&s, restoreReward);
                const int op2 = (mover == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                            : Stone::COLOR_RED;
                const bool ck = chess.isInCheck(op2);
                chess.moveBack(&s, restoreReward);
                if (ck) { m_checkScanUntriedHits++; }
            }
            /* 后置不变式: **已经是孩子**的将军着法, 延伸之后必须全在带内 (应为 0) */
            m_lastUnprotectedChecks = 0;
            for (std::size_t q = 0; q < kidCount; q++) {
                const int cid = root.childIDs[q];
                bool inB = false;
                for (std::size_t b = 0; b < m_band.size(); b++) {
                    if (m_band[b] == cid) { inB = true; break; }
                }
                if (inB) { continue; }
                Step s = nodes[(std::size_t)cid].step;
                chess.moveForward(&s, restoreReward);
                const int op3 = (mover == Stone::COLOR_RED) ? Stone::COLOR_BLACK
                                                            : Stone::COLOR_RED;
                const bool ck = chess.isInCheck(op3);
                chess.moveBack(&s, restoreReward);
                if (ck) { m_lastUnprotectedChecks++; }
            }
            if (added > 0) {
                m_lastCheckExt = added;
                m_checkExtensions += added;
            }
        }
        for (int sim = warm; sim < simulations; sim++) {
            if (overBudget()) { break; }
            runOneSimulation(rootID, simScratch);
            usedSims++;
        }
        m_band.clear();          /* 带宽只服务这一次搜索 (C2 的复核会以孩子为临时根) */
    } else {
        for (int sim = 0; sim < simulations; sim++) {
            if (overBudget()) { break; }
            runOneSimulation(rootID, simScratch);
            usedSims++;
        }
    }
    lastUsedSims = usedSims;   /* [时间闸] 读数: 真的跑了多少次模拟 */

    /* ---- Select the best move ---- */
    /*
       出招现在走唯一的那个函数 (pickRootChildByVisits):
         temp <= 0.1 -> argmax over visits (评测/对局, 确定性)
         temp >  0.1 -> 按 N^(1/temp) 采样 (探索)
       在本次改动之前, 这里的 `temp` 参数**从未被读取**, 所以无论调用方传什么都是
       argmax —— 与函数注释承诺的行为不符。修复后调用方传 0.0f 的结果与改动前**逐位
       相同** (走同一个 argmax 分支), 所以评测基线与既有基准都不受影响。
    */
    chess.sideToMove = savedSideToMove;   /* 恢复调用方的棋盘视角 (见本函数开头的说明) */

    int chosenID = pickRootChildByVisits(rootID, temp);

    /*
       ================================================================
       [2026-12-24 P2] **根层一步杀护栏**（`rootMate1Guard`，默认关）

       动机（§13 的证据 + AlphaXiang 的 `our_root_mate1_blunder_guard`）:
       我们的搜索看不见"走完这一手，对手下一步就杀" —— 因为那是 2 层之后的事,
       而叶子是静态评估。这一层护栏是**精确判定**（不是估值）: 对每个根孩子试走一步,
       再看对手有没有一步杀。
       规则: 定招若"送一步杀", 就按**访问数从大到小**找第一手不送杀的替换它;
             全都送杀则**保持原判**（不换, 计数 `guardKept`）。
       代价: 每次决策 ≤ 根孩子数 × 对手走法数 次试走 —— 只在决策时一次,
             相对 1600 模拟（~100 ms）可忽略; 与叶子扩展（每个叶子都要做）不是一档。
       读数: `guardChecks` / `guardSwaps` / `guardKept` —— "它到底触发了几次"。
       ================================================================
    */
    if (rootMate1Guard && chosenID >= 0 && (std::size_t)rootID < nodes.size()) {
        const AZNode &root = nodes[(std::size_t)rootID];
        /* 定招走完之后, 对手有没有一步杀 */
        auto blundersIntoMate = [&](int childID) -> bool {
            const AZNode &ch = nodes[(std::size_t)childID];
            Step mv = ch.step;
            double dummy = 0.0;
            chess.moveForward(&mv, dummy);
            const bool bad = hasMateInOneFor(chess.sideToMove);
            chess.moveBack(&mv, dummy);
            guardChecks++;
            return bad;
        };
        if (blundersIntoMate(chosenID)) {
            /* 按访问数从大到小试, 取第一手不送杀的 */
            std::vector<int> order;
            order.reserve(root.childIDs.size());
            for (std::size_t i = 0; i < root.childIDs.size(); i++) {
                const int cid = root.childIDs[i];
                if (cid < 0 || (std::size_t)cid >= nodes.size()) { continue; }
                if (nodes[(std::size_t)cid].parentAction < 0) { continue; }
                order.push_back(cid);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return nodes[(std::size_t)a].visitCount > nodes[(std::size_t)b].visitCount;
            });
            int picked = chosenID;
            for (std::size_t i = 0; i < order.size(); i++) {
                if (order[i] == chosenID) { continue; }
                if (nodes[(std::size_t)order[i]].visitCount <= 0) { continue; }
                if (!blundersIntoMate(order[i])) { picked = order[i]; break; }
            }
            if (picked != chosenID) {
                chosenID = picked;
                guardSwaps++;
            } else {
                guardKept++;
            }
        }
    }

    /*
       ================================================================
       [2026-12-24 S3] **根层 alpha-beta 复核**（`rootAbVerifyK > 0`，默认关）

       动机（docs/opt_ledger_2026_12.md §2/§7.5 的"搜索侧最后一个未验证候选"）:
       同一个权重，把模拟数从 100 加到 6400 只从 1.7% 涨到 59.2%，而把**对手**从 ab-3
       换到 ab-4 就从 48.3% 掉到 18.3% —— 也就是说这条线的天花板是**搜索深度**，
       不是网络的先验。MCTS 在这里的短板很具体：叶子是静态评估，看不见"走完这手
       对手就反击"的两层战术；而 alpha-beta 恰好只在**窄而深**的地方强。
       两者是互补的（外部建议 C 的三段之一）。

       做法（与 `rootMate1Guard` 同一个位置、同一种风格 —— 定招之后的**事后复核**）：
         1. 取根孩子里**访问数前 k** 的候选（`rootAbVerifyK`）;
         2. 每个候选：试走这一手 ⇒ 让 `ABAgent`（深度 `rootAbVerifyDepth`）从**对手**的
            位置搜一次 ⇒ 读 `getLastScore()`（**黑方视角**，所以要按根走棋方换算符号）;
         3. 取分值最高的候选；只有它**超过**当前定招超过 `rootAbVerifyMargin` 才改选。
       代价: 每次决策 k × 一次 AB 搜索。实测 ab-3 ≈ 11 ms/步、ab-2 ≈ 4 ms/步，
       相对 1600 模拟（~100 ms）是同量级 ⇒ **必须用等时口径评**，不能只看等模拟。
       读数: `rootAbChecks` / `rootAbSwaps` / `rootAbKept` —— 尤其 `rootAbSwaps`：
       它是"AB 复核真的改过招吗"的唯一证据（= 0 就说明这条护栏在当前权重下从不动手）。
       ⚠ 棋盘必须原样还原：每次 moveForward 之后一定 moveBack，并核对增量哈希没变。
       ================================================================
    */
    if (rootAbVerifyK > 0 && chosenID >= 0 && (std::size_t)rootID < nodes.size()) {
        const AZNode &root = nodes[(std::size_t)rootID];
        std::vector<int> cand;
        cand.reserve(root.childIDs.size());
        for (std::size_t i = 0; i < root.childIDs.size(); i++) {
            const int cid = root.childIDs[i];
            if (cid < 0 || (std::size_t)cid >= nodes.size()) { continue; }
            if (nodes[(std::size_t)cid].parentAction < 0) { continue; }
            if (nodes[(std::size_t)cid].visitCount <= 0) { continue; }
            cand.push_back(cid);
        }
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            return nodes[(std::size_t)a].visitCount > nodes[(std::size_t)b].visitCount;
        });
        if (cand.size() > (std::size_t)rootAbVerifyK) {
            cand.resize((std::size_t)rootAbVerifyK);
        }
        if (!cand.empty()) {
            const int mover = chess.sideToMove;         /* 根走棋方 (本函数已恢复视角) */
            int   bestID = -1;
            double bestScore = -1.0e30;
            double chosenScore = 0.0;
            bool   chosenValid = false;
            int   hashBad = 0;
            for (std::size_t i = 0; i < cand.size(); i++) {
                const int cid = cand[i];
                Step mv = nodes[(std::size_t)cid].step;
                double dummy = 0.0;
                const unsigned long long hBefore = chess.hashCached();
                chess.moveForward(&mv, dummy);
                double rootView = 0.0;
                bool ok = false;
                {
                    ABAgent ab(chess, rootAbVerifyDepth);
                    ab.getBestMove(chess.sideToMove);    /* 轮到对手: 他的最顽抗应手 */
                    ok = ab.getScoreValid();
                    const double s = ab.getLastScore();  /* AB 口径: **黑方视角** */
                    rootView = (mover == Stone::COLOR_BLACK) ? s : -s;
                }
                chess.moveBack(&mv, dummy);
                if (chess.hashCached() != hBefore) { hashBad++; }
                rootAbChecks++;
                if (cid == chosenID) {
                    chosenScore = rootView;
                    chosenValid = ok;
                }
                if (ok && rootView > bestScore) {
                    bestScore = rootView;
                    bestID = cid;
                }
            }
            /*
               改选条件: 复核过的两个分数都有效 + 更优 + 超出余量。
               `!chosenValid` (定招没进候选/那一步没有分数) ⇒ **不改** —— 与护栏一样,
               "拿不到读数"不该变成一个改招的理由。
            */
            if (bestID >= 0 && bestID != chosenID && chosenValid &&
                bestScore > chosenScore + (double)rootAbVerifyMargin) {
                chosenID = bestID;
                rootAbSwaps++;
            } else {
                rootAbKept++;
            }
            if (hashBad > 0) { rootAbHashBad += hashBad; }
        }
    }
    /*
       ================================================================
        [2026-11 C2] 定招后复核 (propose → verify), **默认关**
       ================================================================
       动机: 本工程量过两个"敢不敢做正确事"的病灶 —— 一步杀命中率 0/20、
       白吃子命中率 10%。它们都不是"评估差一点", 而是**没有一道专门检查
       "这手会不会挨打"**。复核是最接近"多想一步"的确定形式:
         1. 取候选: 定招 + 根上 Q 最高的 (verifyCands−1) 个其它孩子 (默认 1 个 ⇒ 最多两个);
         2. 对每个候选**单独加深**: 把它当临时根再跑 `verifySims` 次模拟
            (用唯一的模拟原语 runOneSimulation ⇒ 口径与主搜索完全一致);
         3. 只有某个候选的 Q 比定招高出 `verifyMargin` 才换手 —— 复核只负责
            "发现明显更差的那一手", 不负责重排整棵树。
       代价: ≤ verifyCands × verifySims 次模拟 (verifySims=0 时自动取 simulations/8, 上限 256;
       显式给 >0 时不夹 ⇒ 2026-12-26 的"更深的复核"可以 >256)。
       默认 `verifyPass=false` ⇒ 一行都不执行, 与改动前**逐位相同**。
       打开后 `verifyRuns / verifySwaps` 是它唯一的读数 (自检面板会印)。
       ================================================================
    */
    if (verifyPass && chosenID >= 0) {
        /*
           ================================================================
            [2026-11 C5-②] **复核门槛也由思考头驱动** (开关 `thinkControl`)
           ================================================================
            这是 C5 的第二条控制律 (第一条是候选带宽度, 见上面那一段)。

            为什么门槛该随局面变: `verifyMargin` 的语义是"次优那手要高出多少才值得
            改判", 它对应的是"这一手有多确定"。在**决胜局面** (一颗子树很快见分晓)
            上, 一次复核加深的 Q 估计本身更可信, 门槛该低一点 (愿意改判); 在**平坦
            局面** (大量着法估值相近) 上, Q 的噪声就是主导, 门槛该高一点 (别乱改)。

            控制律 (单调、可断言、双向都有界):
                m' = verifyMargin · (1.5 − decisive)          // decisive ∈ (0,1)
                m' 夹在 [marginLo, marginHi] = [0.002, 0.20]
            即 decisive→1 时 m' → 0.5·verifyMargin (更愿意改判),
               decisive→0 时 m' → 1.5·verifyMargin (更保守)。
            ⚠ **必须夹紧**: 不夹的话一个训练早期乱跳的头会把门槛推到 0 (每步都改判,
              C2 退化成"随机换手") 或推到 > 1 (永不改判, 复核变成纯开销)。
              这两个失效都不会报错, 只会让 `verifySwaps` 跑到 0 或 100% ——
              所以夹紧的上下界是**语义的一部分**, 不是保险丝。
            ⚠ 只在**这一次决策**里生效: 复核结束后立刻还原 `verifyMargin`
              (它是 agent 的常驻字段, 改完不还会污染下一次决策与面板读数)。

            读数: `m_verifyMarginByThink` (最近一次被改成的门槛, 0 = 没改) 与
                  `m_thinkControls` (累计次数, 与候选带那条合用一个计数器)。
            关掉 `thinkControl` 时这一整段不执行 ⇒ 与 C7/C2 口径**逐位相同**。
           ================================================================
        */
        double effectiveMargin = (double)verifyMargin;
        bool thinkTouched = false;
        if (thinkControl && ppo.hasSharedTrunk() && ppo.thinkingHeadEnabled() &&
            !ppo.lastThinkSignals().empty() && ppo.lastThinkSignals().size() >= 2) {
            const float decisive = ppo.lastThinkSignals()[1];
            double m = (double)verifyMargin * (1.5 - (double)decisive);
            const double kLo = 0.002, kHi = 0.20;
            if (m < kLo) { m = kLo; }
            if (m > kHi) { m = kHi; }
            effectiveMargin = m;
            m_verifyMarginByThink = (float)m;
            m_thinkControls++;
            thinkTouched = true;
        }
        const float savedMargin = verifyMargin;
        if (thinkTouched) {
            verifyMargin = (float)effectiveMargin;
        }
        const int picked = verifyDecision(rootID, chosenID, simulations);
        verifyMargin = savedMargin;      /* 立刻还原: 它是常驻字段, 不能留在临时值上 */
        verifyRuns++;
        if (picked != chosenID) {
            verifySwaps++;
            ppoTrainTrace("[verify] 复核改判: %d -> %d (margin=%g)\n",
                          chosenID, picked, (double)effectiveMargin);
        }
        chosenID = picked;
    }
    /*
       [2026-11 C1] 把这一手的"最佳变化线"抽出来存成只读快照。
       位置: 棋盘已经恢复成根局面 (上一行), 树仍然是刚搜完的那棵 ⇒ 抽出来的
       N/Q/P 与"选招所依据的那棵树"逐项一致。
       代价: O(深度); 不动棋盘、不改任何统计 (extractBestLine 只读 nodes)。
       ⚠ 必须在 `learnFromSearchStep` **之前**抽: 那条路径会触发一次优化器更新,
       而训练更新会改变网络权重 —— 之后树里的先验就属于旧网络了 (见 3C.6)。
       也就是说这条 PV 记的是"**做出这一手时**它所依据的搜索", 这是它作为
       解释/监督信号唯一有意义的口径。
    */
    extractBestLine();
    if (chosenID >= 0) {
        /*
           [2026-10] 从**自己的搜索**学一次 (见头文件 learnFromSearch 的说明)。
           位置刻意放在这里: 棋盘已恢复成根局面 (上面的试走都退回了), π 与搜索树
           都还在 —— 于是这一步不需要重新搜索, 代价只有"试走一手再退回 + 一次重放批"。
           对局 / 评测 / 自对弈 (temp>0) 都走这里, 所以三种场景的口径一致。
        */
        if ((learnFromSearch || recordDecisionSamples) &&
            nodes[(std::size_t)chosenID].parentAction >= 0) {
            ppoTrainTrace("[lfs] hook enter chosen=%d parentAction=%d learn=%d record=%d\n",
                          chosenID, nodes[(std::size_t)chosenID].parentAction,
                          (int)learnFromSearch, (int)recordDecisionSamples);
            RL::Tensor piVisit(ACTION_DIM, 1);
            if (visitDistribution(rootID, piVisit)) {
                /* [2026-11 Q2] 第 5 个参数 = 要不要真的更新:
                   勾选框开着时只记录 (交给 rollout 那条路学), 关着时记录 + 学一次。
                   两条路都只**入池一条**, 不存在"同一步入两次"的问题。 */
                const bool upd = learnFromSearchStep(color, nodes[(std::size_t)chosenID].parentAction,
                                                     nodes[(std::size_t)chosenID].step, piVisit,
                                                     learnFromSearch);
                ppoTrainTrace("[lfs] hook done upd=%d learnSteps=%d pool=%zu\n",
                              (int)upd, learnSteps, ppo.replaySize());
            } else {
                ppoTrainTrace("[lfs] hook visitDistribution 返回 false (根没有访问分布)\n");
            }
        } else {
            ppoTrainTrace("[lfs] hook skip learn=%d chosen=%d\n",
                          (int)learnFromSearch, chosenID);
        }
        return nodes[(std::size_t)chosenID].step;
    }

    /*
       根有合法走法却一个孩子都没展开 (simulations <= 0, 或循环里没走到展开):
       以前直接返回 Step() (valid=false) -> 调用方读成"真无棋可走" -> 判负, 而棋盘上
       还有棋可下 (同 ABAgent 的"全负不返回走法", 见 abagent.cpp 的长注释)。
       兜底取根节点未展开列表的第一手 (合法集的副本)。
    */
    if (!nodes[(std::size_t)rootID].untriedSteps.empty()) {
        return nodes[(std::size_t)rootID].untriedSteps.front();
    }

    return Step();
}

/* ------------------------------------------------------------------
 *  P0.1 (2026-09): 无界面常驻训练器用的两个小工具
 *
 *  为什么放在**训练路径**里而不是让训练器自己复制一份自对弈循环:
 *  复制一份 = 两条路会各自漂移 (π 目标 / PBRS / 截断自举 / R2 的 legalPerStep
 *  只要有一处不一致, 量出来的东西就不是训练在学的东西)。所以这里只加最小的钩子:
 *  gameLog (按局统计) 与 openingPlies (起点随机化), 默认值下行为逐位不变。
 * ------------------------------------------------------------------ */
namespace {

/*
 * 从当前局面随机走 plies 手**合法**棋 (与中国象棋各 bench 的 --opening 同一做法)。
 * 返回 false 表示中途出现了终局局面 (此时棋盘停在那个终局上, 调用方必须 reset)。
 * 返回 true 时 chess.sideToMove 就是下一步该走的一方 —— 调用方**必须**用它,
 * 不能再假设"总是黑先走": 硬写颜色会让 loop 第一步改掉 sideToMove 而走错一方。
 */
bool playRandomOpening(Chess &c, int plies, unsigned long long seed)
{
    std::mt19937_64 rng(seed);
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> steps;
        c.sample(c.sideToMove, steps);
        if (steps.empty()) {
            Steps::instance().put(steps);
            return false;
        }
        std::uniform_int_distribution<int> pick(0, (int)steps.size() - 1);
        const Step s = *steps[(std::size_t)pick(rng)];
        Steps::instance().put(steps);
        double dummy = 0.0;
        c.moveForward(&s, dummy);
        if (c.getResult(c.sideToMove) != Chess::RESULT_ONGOING) {
            return false;   /* 随机开局撞上将杀/和棋: 这一局起点作废 */
        }
    }
    return true;
}

/*
 * 把一局的统计整理成 RL::Diag::GameStat。
 * 吃子数由调用方在逐手循环里数 (与 bench_diag 的 isCaptureStep 同口径: Step::nextId),
 * **不用**"终局盘面反推" —— 吃将也会让一个子离场, 反推会把它算成普通吃子。
 */
void fillGameStat(RL::Diag::GameStat &g, long long index, int plies, int result,
                  int endKind, int drawReason, unsigned long long openingHash,
                  int capRed, int capBlack)
{
    g.gameIndex = index;
    g.result = result;
    g.plies = plies;
    g.openingHash = openingHash;
    g.capturesByRed = capRed;
    g.capturesByBlack = capBlack;
    g.endKind = endKind;
    g.drawReason = drawReason;
}

}  // namespace

/* ------------------------------------------------------------------
 *  trainSelfPlay:  监督蒸馏+MCTS self-play training loop
 *
 *  For each episode:
 *    1. Run MCTS from the current position
 *    2. Sample a move from the MCTS visit distribution (with temp)
 *    3. Store (state, MCTS policy target, final game result)
 *    4. At the end of the game, use the stored trajectories to
 *       train the PPO network (both actor and critic)
 *
 *  NOTE: This is a simplified version. A full AlphaZero
 *  implementation would also store MCTS visit distributions as
 *  policy targets and do multiple epochs of training.
 * ------------------------------------------------------------------ */
/*
   [2026-12-25] 行为克隆 ↔ 策略目标 的界面联动 (见 ppomcts_agent.h 的长注释)。
   进程级开关: **-1 = 未设置 ⇒ 一个字段都不动** (命令行/台架/单测逐位不变)。
*/
std::atomic<int> PPOMCTSAgent::g_bcTrainingHint{-1};

RL::PPO::PolicyObjective PPOMCTSAgent::applyTrainingObjectiveFromHint()
{
    const int hint = bcTrainingHint();
    if (hint < 0) {
        return ppo.policyObjective;      /* 未设置 ⇒ 不动 (默认口径) */
    }
    if (hint > 0) {
        /* **行为克隆开着 ⇒ SFT** (监督蒸馏): 与 BC 那条"模仿 AB 老师"同属监督学习 */
        ppo.policyObjective = RL::PPO::PolicyObjective::Distill;
        return ppo.policyObjective;
    }
    /* **行为克隆关着 ⇒ RL** (真 PPO) + 唯一量到有效的那一配 */
    ppo.policyObjective = RL::PPO::PolicyObjective::ClippedPpo;
    ppo.ppoGaeLambda    = 0.95f;   /* λ 扫描最优 (0.95 45.4% vs λ=1 的 38.8%) */
    ppo.ppoAdvSource    = 1;       /* 优势基线 = **搜索根 Q** */
    ppo.ppoAdvBeta      = 1.0f;    /* AWR 权重 exp(clamp(A/β)) */
    ppo.ppoAdvDropBelow = 0.0f;    /* 丢弃 A<0 的样本 */
    /*
       [2026-12-26] **critic 剩下的两个旋钮**: 这一轮查清了"critic 在默认口径下只剩
       `truncationBootstrap`(截断局末步自举) 一个用途"(决策时 0 次前向 / 优势基线用搜索根 Q)。
       于是给界面两个**环境变量**, 好把 FAQ 里那两条 A/B 直接在界面里跑 (不用命令行):
         CHESS_PPO_BOOTSTRAP=0|1   0 ⇒ 截断局 finalOutcome=0 (critic 在训练里就彻底不出场了)
         CHESS_PPO_VALUE_MIX=F     value 目标掺多少"搜索根 Q" (0=不掺; 1=全用搜索 Q)
       不设 ⇒ **一个字段都不动** (默认 = 现在跑的: 自举开、不掺)。
       ⚠ 只在界面这条 (hint>=0) 生效 ⇒ 命令行/台架/单测逐位不变。
    */
    if (const char *v = std::getenv("CHESS_PPO_BOOTSTRAP")) {
        if (*v != '\0') { truncationBootstrap = (std::atoi(v) != 0); }
    }
    if (const char *v = std::getenv("CHESS_PPO_VALUE_MIX")) {
        if (*v != '\0') {
            valueMixSearch = (float)std::atof(v);
            if (!(valueMixSearch >= 0.0f)) { valueMixSearch = 0.0f; }
            if (valueMixSearch > 1.0f) { valueMixSearch = 1.0f; }
        }
    }
    return ppo.policyObjective;
}

/* "现在是 SFT 还是 RL" 的一行人话 —— 日志/自检面板读它 (否则"跑的是哪套"只能靠猜) */
std::string PPOMCTSAgent::trainingObjectiveLine() const
{
    const int hint = bcTrainingHint();
    const char *bc = (hint < 0) ? "未设置(库默认)" : ((hint > 0) ? "开" : "关");
    std::string s = std::string("策略目标 = ") + ppo.policyObjectiveName();
    if (ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo) {
        s += " (RL: 裁剪代理 + GAE";
        s += (ppo.ppoAdvSource == 1) ? ", 优势基线=搜索根Q" : ", 优势基线=critic";
        s += ", β=" + std::to_string((double)ppo.ppoAdvBeta);
        s += ", λ=" + std::to_string((double)ppo.ppoGaeLambda);
        s += ", 截断自举=" + std::string(truncationBootstrap ? "开" : "关");
        s += ")";
    } else {
        s += " (SFT: 监督蒸馏 = 对搜索访问分布的交叉熵)";
    }
    s += " | 行为克隆=" + std::string(bc);
    if (hint > 0) { s += "(老师 AB 深度 " + std::to_string(hint) + ")"; }
    return s;
}

/*
   [2026-12-26] critic 的用途一行话 (自检面板 / 日志 / 单测)。
   口径与读数: chinesechess/docs/agent_strength_eval_2026_12.md §17.5 与
   `opt_ledger_2026_12.md` §12.6 —— 默认 (b=1.0 + 搜索根 Q 基线) 下
     * 决策: **0 次** critic 前向 (叶子 `leafHandOnly()`; 实测一次 critic 前向
       216 us, 而整次模拟只有 57.6 us ⇒ 装不下, 所以真的是 0 次);
     * 优势基线: **搜索根 Q** (退回 critic 的步数有计数器 `ppoSearchQMiss_`);
     * 截断自举: 用 (±V) —— 这是它**唯一**还在用的地方;
     * value 目标: 纯塑形回报 或 掺 `valueMixSearch` 的搜索根 Q。
*/
std::string PPOMCTSAgent::criticUsageLine() const
{
    char buf[512];
    const bool leafUsesCritic = !leafHandOnly();
    std::snprintf(buf, sizeof(buf),
                  "critic 用途: 决策=%s (b=%.2f) | 优势基线=%s (退回critic步数=%lld) | "
                  "截断自举=%s | value目标=%s (mix=%.2f)",
                  leafUsesCritic ? "每模拟1次前向" : "**0 次前向** (叶子=手工评估)",
                  (double)leafHandBlend,
                  (ppo.ppoAdvSource == 1) ? "**搜索根Q**" : "critic 的 V",
                  ppo.ppoSearchQMiss(),
                  truncationBootstrap ? "**用它的 ±V**" : "关 (截断局 target=0)",
                  (valueMixSearch > 0.0f) ? "混搜索根Q" : "纯塑形回报",
                  (double)valueMixSearch);
    return buf;
}

void PPOMCTSAgent::trainSelfPlay(int episodes, int simulations,
                                 int maxMoves, bool verbose,
                                 float tempRoot, float tempFinal)
{
    const int printInterval = std::max(1, episodes / 10);
    /*
       [2026-12-25] 训练入口套一次"界面口径"的策略目标 (hint<0 ⇒ 不动)。
       必须在**任何一局开始之前**: `commitEpisode` 是按 policyObjective 决定要不要算 GAE 的。
    */
    applyTrainingObjectiveFromHint();

    for (int ep = 0; ep < episodes; ep++) {
        /*
           [2026-12-24 P12] β 退火 (默认关 ⇒ 不动 ppoAdvBeta, 逐位不变):
           β 在 `accumulateGradSparse` 里是**每次优化器批**读的, 所以这里每局开头推进一次
           就够了 (一局内 β 恒定)。口径与读数见 rl/ppo.h 的 ppoAdvBetaStart 注释。

           ⚠ 必须用 `advanceAdvBeta()`（局号记在对象里, 跨调用累积）, **不能**传 `ep`:
           `train_ppo` 是一局一调 `trainSelfPlay(1, …)`, 于是 `ep` 恒为 0 —— 第一版传
           `ep`, 整臂 β 一直停在起点 4.0（读数: 权重均值 1.168、末行印 β=4.000）。
        */
        ppo.advanceAdvBeta();
        /*
           [2026-10 第六轮] 显式的每局 `std::srand`: MCTS 对手 (BudgetMcts) 的 rollout
           用的是 `std::rand()`, 而它由 `time()` 播种 ⇒ 不给播种时"同一 seed 两次跑出不同
           对局", PFSP 的权重跟着不同 (权重来自对局结果)。0 = 不播种 (默认)。
        */
        if (plainRngSeed != 0 && m_mixedOpponents) {
            std::srand(plainRngSeed + 7919u * (m_plainRngEpisode + 1));
            m_plainRngEpisode++;
        }
        chess.reset();
        int currentColor = Stone::COLOR_BLACK;
        /*
           P0.1: 起点随机化 (默认 openingPlies = 0 -> 与改动前逐位相同)。
           不随机化时, 同一个权重下**每一局都是同一盘棋**, 于是"开局多样性"会退化成
           1 种、"和棋分桶"反复量同一盘棋 —— 量出来的是台架的缺陷, 不是模型的。
        */
        if (openingPlies > 0) {
            bool opened = false;
            for (int attempt = 0; attempt < 8 && !opened; attempt++) {
                chess.reset();
                opened = playRandomOpening(chess, openingPlies,
                                           openingSeed
                                               + (unsigned long long)ep * 0x9E3779B1ull
                                               + (unsigned long long)attempt);
            }
            if (opened) {
                currentColor = chess.sideToMove;   /* 轮到谁由棋盘决定, 不能硬写 */
            } else {
                /* 8 次都没造出非终局起点 (几乎不可能): 退回标准开局, 保证这一局合法 */
                chess.reset();
                currentColor = Stone::COLOR_BLACK;
            }
        }
        /* P0.1: 本局统计的局部量 (只在 gameLog != nullptr 时才会被用到) */
        unsigned long long openingHash = 0;
        int capRed = 0, capBlack = 0;
        /*
           ================================================================
           [2026-10 第四轮] **本局的对手** (混合对局): 一次 U(0,1) 落在权重累积区间
           ================================================================
           采样发生在**每局开头** (不是每手): 用户口径说的是"对局数量占 50%"。
           用 `RL::Random` 而不是新开一颗引擎 —— 同一 seed 下对手序列可复现,
           而且它与"随机开局"共用同一个随机流 (顺序固定: 先开局后抽对手, 两者都只在
           每局开头各画一次数)。
           `oppColor` 每局翻转 (奇数局对手执红): 见头文件那两条边界里的第 2 条。
           ================================================================
        */
        int oppIdx = -1;
        int oppColor = -1;
        if (m_mixedOpponents) {
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            const float u = uni(RL::Random::engine);
            float acc = 0.0f;
            for (std::size_t i = 0; i < m_opponents.size(); i++) {
                acc += m_opponents[i].weight;
                if (u <= acc || i + 1 == m_opponents.size()) { oppIdx = (int)i; break; }
            }
            if (oppIdx >= 0) {
                m_oppGames++;
                m_opponents[(std::size_t)oppIdx].games++;
                oppColor = mixedOpponentColorForEpisode(ep);
            }
        }
        /*
           [2026-10 第六轮] PFSP 的记账入口。学习方 = 对手的对侧。
           `learnerScore2Of` 把终局换算成学习方视角的得分 ×2 (胜 2 / 和 1 / 负 0);
           `finishEpisodePfsp` 累计得分并按 `pfspRefreshGames` 的边界重排权重。
           **默认关** (pfspEnabled=false) ⇒ 只读一个 bool, 与改动前逐位相同。
        */
        const int learnerColorForScore = (oppColor == Stone::COLOR_RED)
                                             ? Stone::COLOR_BLACK
                                             : Stone::COLOR_RED;
        auto learnerScore2Of = [&](int winnerColor, bool isDraw) -> int {
            if (isDraw) { return 1; }
            return (winnerColor == learnerColorForScore) ? 2 : 0;
        };
        auto finishEpisodePfsp = [&](int learnerScore2) {
            if (!m_mixedOpponents || oppIdx < 0) { return; }
            /*
               ⚠ 记账**不受** `pfspEnabled` 管: 这是报告里的读数 (得分率/权重归因),
               而不是只有 PFSP 才需要的东西。第一版把两件事绑在一起, 于是 PFSP 关着时
               报告里每一档都显示"得分率 0.14 (0/10 分)" —— 而那些局其实是**截断和棋**
               (应当记 1 分)。那是"读数会说谎"的又一例 (本工程同型事故见
               chinesechess/docs/moe_gate_experiment_2026_10.md §8.3)。int 累加不舍入、不画随机数 ⇒
               对训练数值没有任何影响, 默认路径仍然逐位相同。
            */
            m_opponents[(std::size_t)oppIdx].score2 += learnerScore2;
            if (!pfspEnabled) { return; }
            m_pfspGamesSinceRefresh++;
            const int refresh = (pfspRefreshGames > 0) ? pfspRefreshGames : 1;
            if (m_pfspGamesSinceRefresh >= refresh) {
                m_pfspGamesSinceRefresh = 0;
                refreshOpponentWeightsPfsp();
            }
        };
        /*
           B-5: **每局**清一次树 (而不是每 ply 清一次)。一局之内子树跨 ply 复用,
           跨局必须失效 —— 否则每个新对局都会在初始局面上命中上一局的根。
           (acquireRoot 的"≤2 步可达"判据也会挡住跨局命中, 这里是显式的双保险。)
        */
        resetSearchTree();

        /*
           [2026-10 第六轮] "最后搜索的根"的值与走子方 —— 只给价值目标混合用
           (`valueMixSearch > 0` 时才会被写; 默认关 ⇒ 这些变量一行都不影响数值)。
           `lastRootMover` 必须是**搜索那一手的走子方**, 不是当前轮到的走子方:
           两者在"对手那一手直接把棋走完"的分支上是相反的, 混进去等于给价值头上反号。
        */
        float lastRootQ = 0.0f;
        bool lastRootQValid = false;
        int lastRootMover = Stone::COLOR_NONE;

        /* Store trajectories for training */
        std::vector<RL::Step> trajectory;
        /* R2: 每一手局面的完整合法着法集 (与 trajectory 同步, 供训练侧稀疏口径用) */
        std::vector<std::vector<int>> legalPerStep;
        std::vector<int> legalScratch;

        for (int moveNum = 0; moveNum < maxMoves; moveNum++) {
            /* Compute temperature: linearly annealed */
            float temp = tempRoot
                       + (tempFinal - tempRoot)
                       * (float)moveNum / (float)maxMoves;

            /*
               规范视角靠 chess.sideToMove 决定, 而它不一定等于 currentColor:
               Chess::reset() 把 sideToMove 置成 RED, 本函数却每局都从 BLACK 开始
               (自对弈的既有约定)。不对齐的话每局第一步都会用**对手**的视角编码。
               之后 moveForward 会按落子方的颜色重设 sideToMove, 两者自然一致。
            */
            chess.sideToMove = currentColor;
            /*
               ================================================================
               [2026-10 第四轮] 混合对局: 这一手轮到对手 ⇒ 由对手 agent 直接走
               ================================================================
               三条纪律 (缺一条就会静默出错):
                1. **不入 trajectory / legalPerStep** —— 对手的着法不是学习方采样出来的,
                   记进去就是把 off-policy 的动作打上 on-policy 的标签 (PPO 要的是行为策略);
                   它只**推进局面**, 让学习方下一手的转移落在"被真对手应手之后"。
                2. **着法逐手校验** (与 bench_agent_arena 同): 非法/无效着法记一次
                   `unmatched` 并**回退到学习方自己走这一手** —— 不是静默跳过, 更不是把
                   非法着法落到棋盘上。
                3. 对手也可能**直接终局** (它把学习方将死了): 那条分支按"最后一手是
                   **对手**"给终局值, 与学习方那条分支用**同一个**表达式
                   `outcomeForMover(gameResult, currentColor)`。
               ================================================================
            */
            if (oppIdx >= 0 && currentColor == oppColor) {
                TrainOpponent &op = m_opponents[(std::size_t)oppIdx];
                Step oppStep;
                /*
                   **只走虚函数** `AgentBase::getBestMove` —— 对手的模拟预算由
                   `ppo_train_opponents.cpp` 里的 `BudgetMcts` 子类实现。
                   这里若 `static_cast<MCTS*>` 再调 `findBestMove`, 就会让**本文件**
                   产生对 mcts.cpp 的符号依赖, 而本文件被 15 个目标链接
                   (其中大多数根本不用这个功能) ⇒ 那 15 个目标都要补两个 .cpp。
                */
                oppStep = op.agent->getBestMove(currentColor);
                std::vector<Step *> oppLegal;
                chess.sample(currentColor, oppLegal);
                const bool oppOk = oppStep.valid && !oppLegal.empty()
                                   && chess.isLegalMove(currentColor, &oppStep);
                Steps::instance().put(oppLegal);
                if (oppOk) {
                    /*
                       [2026-10 第五轮] R-2: 对手这一手造成的**学习方材质变化**要折进
                       学习方上一手的奖励 —— 否则"被吃"在这一支里没有任何即时惩罚
                       (对手的手不进轨迹 ⇒ 纯自对弈里那条 negamax 号翻转的抵账不存在)。
                       默认 (mixedOpponentMaterialDelta=false) 一行都不执行 ⇒ 与改动前
                       逐位相同。推导与它所修的那条偏差见头文件同名成员的说明。
                    */
                    const int learnerColor = (currentColor == Stone::COLOR_RED)
                                                 ? Stone::COLOR_BLACK
                                                 : Stone::COLOR_RED;
                    const double learnerMatBefore =
                        mixedOpponentMaterialDelta ? materialOfColor(learnerColor) : 0.0;

                    double dummy = 0.0;
                    chess.moveForward(&oppStep, dummy);
                    op.plies++;

                    if (mixedOpponentMaterialDelta && !trajectory.empty()) {
                        const double delta =
                            materialOfColor(learnerColor) - learnerMatBefore;
                        trajectory.back().reward +=
                            (float)(REWARD_MATERIAL_COEF * delta);
                        /*
                           势能也重测到"对手应完"之后的局面: 这样
                           `applyPotentialShaping` 给上一手加的 Φ(s_i)+γΦ(s_{i+1})
                           覆盖的区间与上面那条奖励**是同一个区间**
                           (两次学习方决策之间), 配对关系不被对手那一手撕开。
                        */
                        trajectory.back().potential = potentialOf(chess.sideToMove);
                    }
                    if (oppStep.nextId != Stone::ID_NONE) {
                        if (currentColor == Stone::COLOR_RED) { capRed++; } else { capBlack++; }
                    }
                    if (moveNum + 1 == 8) { openingHash = chess.computeHash(); }

                    Chess::DrawReason drawReason = Chess::DRAW_NONE;
                    const int gameResult = chess.getResult(chess.sideToMove, &drawReason);
                    if (gameResult != Chess::RESULT_ONGOING) {
                        /* 终局值按**最后一步走子方** (= 对手) 的视角给 */
                        const float outcomeForLastMover =
                            outcomeForMover(gameResult, currentColor);
                        if (!trajectory.empty()) {
                            /* [2026-10 第六轮] 价值目标混合: 对手这一手不是搜索出来的,
                               所以 `lastRootMover == currentColor` 必然为假 (对手没搜索)
                               ⇒ 这一支**不会**混入根 Q。条件写出来而不是省略, 是为了让
                               "为什么这里没混"在代码里可读。 */
                            commitEpisode(trajectory, outcomeForLastMover, &legalPerStep,
                                          lastRootQ,
                                          lastRootQValid && lastRootMover == currentColor,
                                          /*outcomeAlreadyShaped=*/false,
                                          /*terminalIsDraw=*/gameResult == Chess::RESULT_DRAW,
                                          /*[§T5] drawReason=*/(int)drawReason);
                        }
                        const int winnerColor = winnerOfResult(gameResult);
                        finishEpisodePfsp(learnerScore2Of(winnerColor,
                                                          gameResult == Chess::RESULT_DRAW));
                        totalEpisodes++;
                        if (winnerColor == Stone::COLOR_BLACK) { totalWins[1]++; }
                        if (winnerColor == Stone::COLOR_RED) { totalWins[0]++; }
                        if (gameLog != nullptr) {
                            RL::Diag::GameStat gs;
                            int kind = RL::Diag::END_MATE;
                            if (gameResult == Chess::RESULT_DRAW) {
                                kind = (drawReason == Chess::DRAW_NO_CAPTURE60)
                                           ? RL::Diag::END_DRAW_NO_CAPTURE60
                                           : RL::Diag::END_DRAW_REPEAT;
                            }
                            fillGameStat(gs, (long long)ep + 1, moveNum + 1, gameResult,
                                         kind, (int)drawReason, openingHash,
                                         capRed, capBlack);
                            gameLog->push_back(gs);
                        }
                        if (verbose && (ep % printInterval == 0 || ep == episodes - 1)) {
                            printf("  Episode %4d/%d: 对手 %s 走到第 %d 手 -> %s\n",
                                   ep + 1, episodes, op.name.c_str(), moveNum + 1,
                                   (gameResult == Chess::RESULT_DRAW)
                                       ? "和"
                                       : ((winnerColor == Stone::COLOR_BLACK) ? "黑胜"
                                                                             : "红胜"));
                        }
                        break;
                    }
                    currentColor = (currentColor == Stone::COLOR_RED)
                                       ? Stone::COLOR_BLACK
                                       : Stone::COLOR_RED;
                    continue;    /* 这一手走完, 进入下一手 */
                }
                op.unmatched++;   /* 问不到/非法 ⇒ 回退给学习方走这一手 */
            }
            /* 势能塑形 (Phase 2): 首手之前那个局面的势能, 是第 0 步的 Φ_before */
            /*
               [2026-11 O8] `m_phiInit` = **第一条样本之前**那个局面的势能 (PBRS 的 Φ(s_0))。

               原来这行在**每一 ply** 都无条件执行, 而 `commitEpisode` 只在局末读它一次
               (用它算 trajectory[0] 的 Φ_before) ⇒ 拿到的其实是"最后一手之前"的势能。
               后果: 首样本的塑形项错 O(1), 而单步奖励的量级只有 1e-3~1e-1 ——
               "首样本被一条错误的势能项主导"; 更要紧的是 PBRS 的
               `Σ塑形 = Φ(s_0) − Φ(s_end)` 这条不变量在首样本上不成立,
               而它正是"势能塑形不改变最优策略"的全部依据。
               用 `trajectory.empty()` 当判据而不是 `moveNum == 0`: 混合对手局里
               前几手可能是**对手**走的 (那几手不进 trajectory), Φ(s_0) 必须取
               "学习方第一条转移之前"的那个局面, 不是"第 0 手之前"。
            */
            if (trajectory.empty()) {
                m_phiInit = potentialOf(currentColor);
            }
            ppoTrainTrace("[ppo] ep=%d move=%d phi 完成\n", ep, moveNum);

            /* Encode current state */
            RL::Tensor state(STATE_DIM, 1);
            encodeState(state);
            ppoTrainTrace("[ppo] ep=%d move=%d encode 完成 (sideToMove=%d)\n",
                          ep, moveNum, chess.sideToMove);

            /*
               Run MCTS to get improved policy.
               B-5: 不再 `nodes.clear()` —— 向置换表要根: 上一步我们落子到达的那个局面
               就在上一棵树里, 它的子树/先验/访问计数直接接着用 (见 acquireRoot)。

               ---- 自对弈取数据: 这里开根节点 Dirichlet 噪声 (2026-09) ----
               这是**唯一**开噪声的入口 (理由见头文件 rootNoise 一节): 这套搜索的展开是
               确定性的 (按先验挑最大), 若再没有根噪声, 低先验着法 (典型是吃子) 可能
               整局都不会被模拟到, 搜索拿不到它的 Q, 网络就永远学不到它。
               selectMove (评测/对局) 与 warmupFromCurrent 都保持不开 —— 量棋力时不能
               掺探索噪声, 而且必须与改动前可比。
            */
            const int rootID = acquireRoot(currentColor, /*withRootNoise=*/true);
            ppoTrainTrace("[ppo] ep=%d move=%d acquireRoot=%d\n", ep, moveNum, rootID);

            if (rootID < 0) {
                /* 没有合法走法: 当前走子方输 (acquireRoot 返回 -1, 见那里的说明) */
                int winner = (currentColor == Stone::COLOR_RED)
                                 ? Stone::COLOR_BLACK
                                 : Stone::COLOR_RED;
                /*
                   没有合法走法的是 currentColor, 赢家是对手 —— 而"最后一手"正是对手
                   走的, 所以最后一步走子方就是赢家, 终局值 +1。
                   (原来这里也是 (winner == BLACK) ? 1 : -1 的黑方视角, 与下面 else
                    分支是同一个错, 一并修掉。)
                */
                const float outcomeForLastMover = 1.0f;

                /* Train PPO on trajectory with terminal outcome */
                if (!trajectory.empty()) {
                    /* [2026-10 第六轮] 最后搜索的根是**赢家**那一手的 (它刚把对方将死),
                       与"最后走子方"同一边 ⇒ 可以混入它的 Q。 */
                    commitEpisode(trajectory, outcomeForLastMover, &legalPerStep,
                                  lastRootQ,
                                  lastRootQValid && lastRootMover == winner);
                }

                finishEpisodePfsp(learnerScore2Of(winner, /*isDraw=*/false));
                totalEpisodes++;
                if (winner == Stone::COLOR_BLACK) totalWins[1]++;
                if (winner == Stone::COLOR_RED) totalWins[0]++;

                /* P0.1: 按局统计 (根节点就没有合法走法 = 将杀/困毙) */
                if (gameLog != nullptr) {
                    RL::Diag::GameStat gs;
                    const int res = (winner == Stone::COLOR_RED) ? Chess::RESULT_RED_WIN
                                                                 : Chess::RESULT_BLACK_WIN;
                    fillGameStat(gs, (long long)ep + 1, moveNum, res,
                                 RL::Diag::END_MATE, (int)Chess::DRAW_NONE,
                                 openingHash, capRed, capBlack);
                    gameLog->push_back(gs);
                }

                if (verbose && (ep % printInterval == 0 || ep == episodes - 1)) {
                    printf("  Episode %4d/%d: %s wins (no moves), %d moves, win_rate=%.2f\n",
                           ep + 1, episodes,
                           (winner == Stone::COLOR_BLACK) ? "Black(AI)" : "Red",
                           moveNum, getWinRate(Stone::COLOR_BLACK));
                }
                break;
            }

            /*
               R2: 记下这一手局面的**完整合法集**, 与这一手进轨迹的样本一一对应
               (展开只是把着法从 untried 挪进 childIDs, 并集不变, 所以什么时候取都一样)。
            */
            legalIndicesOf(rootID, legalScratch);
            legalPerStep.push_back(legalScratch);

            /* [2026-11 O12] 模拟体已合并到 runOneSimulation() (见该函数的说明) */
            SimScratch simScratch;
            for (int sim = 0; sim < simulations; sim++) {
                runOneSimulation(rootID, simScratch);
            }

            /* --- Select move from MCTS visit distribution --- */
            /*
               出招统一走 pickRootChildByVisits (2026-09)。原来这里内联了一整份
               "temp>0.1 就按 N^(1/temp) 采样、否则 argmax" 的实现 —— 而
               selectMove() 的 temp 参数从未被读取, 于是同一个语义在两条路径上行为不同。
               抽出去之后两边不可能再漂移; 采样的数学与随机数调用顺序**逐位保持不变**
               (同一个稠密张量、同一次 categorical), 所以自对弈的可复现性不受影响。
            */
            Step chosenStep;
            int chosenAction = -1;

            ppoTrainTrace("[ppo] ep=%d move=%d 模拟循环结束 (nodes=%zu)\n",
                          ep, moveNum, nodes.size());
            /*
               [2026-10 第六轮] 记下这一手搜索根的 Q（塑形后的值、根走棋方视角）。
               [2026-12-23 N1] 取它的条件放宽到"真 PPO 用搜索 Q 当优势基线"这条新口径:
                 `valueMixSearch > 0` (老的"价值目标混搜索 Q") **或**
                 `policyObjective == ClippedPpo && ppoAdvSource == 1` (新的优势基线)。
               两个条件都不成立时**连 getQ() 都不调** ⇒ 默认路径与改动前逐位相同。
            */
            const bool needRootQ =
                (valueMixSearch > 0.0f) ||
                (ppo.policyObjective == RL::PPO::PolicyObjective::ClippedPpo
                 && ppo.ppoAdvSource == 1);
            if (needRootQ) {
                const AZNode &rootNode = nodes[(std::size_t)rootID];
                lastRootQ = (float)rootNode.getQ();
                lastRootQValid = (rootNode.visitCount > 0);
                lastRootMover = currentColor;
            }
            const int chosenID = pickRootChildByVisits(rootID, temp);
            ppoTrainTrace("[ppo] ep=%d move=%d chosenID=%d\n", ep, moveNum, chosenID);
            if (chosenID >= 0) {
                chosenStep = nodes[(std::size_t)chosenID].step;
                chosenAction = nodes[(std::size_t)chosenID].parentAction;

                /* Execute move on the board */
                double dummyReward = 0.0;
                chess.moveForward(&chosenStep, dummyReward);

                /* P0.1: 逐手数吃子 (口径同 bench_diag 的 isCaptureStep: Step::nextId) */
                if (chosenStep.nextId != Stone::ID_NONE) {
                    if (currentColor == Stone::COLOR_RED) { capRed++; } else { capBlack++; }
                }
                /* 开局多样性: 第 8 手局面的哈希 (与 bench_diag 同一口径) */
                if (moveNum + 1 == 8) {
                    openingHash = chess.computeHash();
                }

                /* Check game over —— Phase 6: 统一走 getResult()
                   (一次覆盖 将杀/困毙/吃将/三次重复/60 回合判和; 原来 isGameOver()
                   只认"将不在了", 于是将杀与判和都不会让这一局结束)。 */
                Chess::DrawReason drawReason = Chess::DRAW_NONE;
                int gameResult = chess.getResult(chess.sideToMove, &drawReason);
                if (gameResult != Chess::RESULT_ONGOING) {
                    /*
                       P0.1: 按局统计 (只在调用方要的时候记)。和棋**分原因** ——
                       把三次重复与自然限着混成一桶, "和棋率高"就没法归因
                       (口径见 rl/diag.h 的 GameEndKind)。
                    */
                    if (gameLog != nullptr) {
                        RL::Diag::GameStat gs;
                        int kind = RL::Diag::END_MATE;
                        if (gameResult == Chess::RESULT_DRAW) {
                            kind = (drawReason == Chess::DRAW_NO_CAPTURE60)
                                       ? RL::Diag::END_DRAW_NO_CAPTURE60
                                       : RL::Diag::END_DRAW_REPEAT;
                        }
                        fillGameStat(gs, (long long)ep + 1, moveNum + 1, gameResult,
                                     kind, (int)drawReason, openingHash,
                                     capRed, capBlack);
                        gameLog->push_back(gs);
                    }
                    /*
                       终局值必须按**最后一步走子方**的视角给 —— 此刻走子方就是
                       currentColor (还没翻转)。原先各处按黑方视角算, 与走子方视角的
                       即时奖励、规范视角的状态编码三者不一致 ⇒ 红方赢的棋对红方
                       反而成了"在输" (不报错, 只是学不动)。
                    */
                    const float outcomeForLastMover =
                        outcomeForMover(gameResult, currentColor);

                    /* Store final transition:
                       即时奖励与其它步同一口径, 终局由 finalOutcome 统一加。
                       策略目标用根节点的访问分布 (见 visitDistribution 的说明) */
                    RL::Tensor policyTarget(ACTION_DIM, 1);
                    if (!visitDistribution(rootID, policyTarget)) {
                        policyTarget.fill(0.0f);
                        if (chosenAction >= 0) policyTarget[chosenAction] = 1.0f;
                    }
                    trajectory.emplace_back(state, policyTarget,
                                            computeReward(chosenStep, currentColor));
                    m_learnerPlies++;   /* [2026-10 第四轮] 学习方真的进轨迹的手 (对手走的不计, 见 m_learnerPlies) */
                    /* 势能塑形 (Phase 2): 记下落子**之后**局面的势能 Φ(s_{i+1}) */
                    trajectory.back().potential = potentialOf(chess.sideToMove);
                    /* [2026-12] 真 PPO 要用: 这一手**实际走了哪个动作** (绝对下标) */
                    trajectory.back().sampledAction = chosenAction;
                    /*
                       [2026-12-23 N1] 这一手的**搜索根 Q** (走子方视角) —— 只在
                       `ppoAdvSource == 1` (用搜索 Q 当优势基线) 或 valueMixSearch>0 时有值;
                       否则 `hasSearchQ=false` ⇒ 新口径会退回 critic 的 V 并计数。
                    */
                    trajectory.back().searchQ = lastRootQ;
                    trajectory.back().hasSearchQ = lastRootQValid && lastRootMover == currentColor;

                    /* Train PPO on complete trajectory */
                    if (!trajectory.empty()) {
                        ppoTrainTrace("[ppo] ep=%d move=%d commitEpisode(终局) 开始 "
                                      "(traj=%zu, legalPerStep=%zu)\n",
                                      ep, moveNum, trajectory.size(), legalPerStep.size());
                        commitEpisode(trajectory, outcomeForLastMover, &legalPerStep,
                                      lastRootQ,
                                      lastRootQValid && lastRootMover == currentColor,
                                      /*outcomeAlreadyShaped=*/false,
                                      /*terminalIsDraw=*/gameResult == Chess::RESULT_DRAW);
                        ppoTrainTrace("[ppo] ep=%d move=%d commitEpisode(终局) 结束\n",
                                      ep, moveNum);
                    }
                    /* [2026-10 第六轮] PFSP 记账 (胜 2 / 和 1 / 负 0, 学习方视角) */
                    finishEpisodePfsp(learnerScore2Of(winnerOfResult(gameResult),
                                                      gameResult == Chess::RESULT_DRAW));

                    totalEpisodes++;
                    /*
                       统计必须走 winnerOfResult(): `gameResult` 是 Chess::Result, 而
                       RESULT_RED_WIN(1) 与 COLOR_BLACK(1) 数值撞号 —— 直接比较会把红胜
                       记成黑胜, 黑胜则谁都匹配不上 (胜率面板一直是错的, 且不报错)。
                    */
                    const int winnerColor = winnerOfResult(gameResult);
                    if (winnerColor == Stone::COLOR_BLACK) totalWins[1]++;
                    if (winnerColor == Stone::COLOR_RED) totalWins[0]++;

                    if (verbose && (ep % printInterval == 0 || ep == episodes - 1)) {
                        printf("  Episode %4d/%d: %s, %d moves, win_rate=%.2f\n",
                               ep + 1, episodes,
                               (winnerColor == Stone::COLOR_BLACK) ? "Black(AI) wins"
                             : (winnerColor == Stone::COLOR_RED)   ? "Red wins"
                                                                   : "Draw",
                               moveNum + 1, getWinRate(Stone::COLOR_BLACK));
                    }
                    break;
                }

                /* Store transition: 策略目标 = 根节点的访问分布, 不再是"被采样那一步"的 one-hot */
                RL::Tensor policyTarget(ACTION_DIM, 1);
                if (!visitDistribution(rootID, policyTarget)) {
                    policyTarget.fill(0.0f);
                    if (chosenAction >= 0) policyTarget[chosenAction] = 1.0f;
                }
                float reward = computeReward(chosenStep, currentColor);
                trajectory.emplace_back(state, policyTarget, reward);
                /* 同上: 只有学习方自己的手进轨迹 */ m_learnerPlies++;
                /* 势能塑形 (Phase 2): 落子后局面的势能 Φ(s_{i+1}) */
                trajectory.back().potential = potentialOf(chess.sideToMove);
                /* [2026-12] 真 PPO 要用: 这一手**实际走了哪个动作** (绝对下标) */
                trajectory.back().sampledAction = chosenAction;
                /* [2026-12-23 N1] 这一手的搜索根 Q (走子方视角; 没取到 ⇒ hasSearchQ=false) */
                trajectory.back().searchQ = lastRootQ;
                trajectory.back().hasSearchQ = lastRootQValid && lastRootMover == currentColor;

                /* Switch side */
                currentColor = (currentColor == Stone::COLOR_RED)
                                   ? Stone::COLOR_BLACK
                                   : Stone::COLOR_RED;
            } else {
                /* No legal moves - game over */
                int winner = (currentColor == Stone::COLOR_RED)
                                 ? Stone::COLOR_BLACK
                                 : Stone::COLOR_RED;
                /*
                   没有合法走法的是 currentColor (被将死/困毙), 赢家是它的**对手** ——
                   而"最后一手"正是对手走的, 所以最后一步走子方就是赢家, 终局值 +1。
                   原来传的是黑方视角的 (winner == BLACK) ? 1 : -1, 同样是错帧。
                */
                const float outcomeForLastMover = 1.0f;

                if (!trajectory.empty()) {
                    commitEpisode(trajectory, outcomeForLastMover, &legalPerStep);
                }
                totalEpisodes++;
                if (winner == Stone::COLOR_BLACK) totalWins[1]++;
                if (winner == Stone::COLOR_RED) totalWins[0]++;
                /* P0.1: 按局统计 (无合法走法 = 将杀/困毙, 终局值 +1 给对手) */
                if (gameLog != nullptr) {
                    RL::Diag::GameStat gs;
                    const int res = (winner == Stone::COLOR_RED) ? Chess::RESULT_RED_WIN
                                                                 : Chess::RESULT_BLACK_WIN;
                    fillGameStat(gs, (long long)ep + 1, moveNum, res,
                                 RL::Diag::END_MATE, (int)Chess::DRAW_NONE,
                                 openingHash, capRed, capBlack);
                    gameLog->push_back(gs);
                }
                if (verbose && (ep % printInterval == 0 || ep == episodes - 1)) {
                    printf("  Episode %4d/%d: %s wins, %d moves, win_rate=%.2f\n",
                           ep + 1, episodes,
                           (winner == Stone::COLOR_BLACK) ? "Black(AI)" : "Red",
                           moveNum, getWinRate(Stone::COLOR_BLACK));
                }
                break;
            }
        }

        /* Draw if maxMoves reached */
        /*
       只有在"循环跑到步数上限、并且没有分出胜负"时才计为和棋。
       这里原来只判断 isGameOver() == COLOR_NONE, 而"轮到走的一方没有合法走法"
       (将杀/困毙) 并不会让将帅消失 —— 于是那条分支已经计数过一次之后, 这里会再
       计一次局数。改用 getResult() 判断是否已分胜负。
    */
        const int finalResult = chess.getResult(chess.sideToMove);
        if (finalResult == Chess::RESULT_ONGOING) {   /* [2026-11 O5] 判和已在局内提交过, 见 commitEpisode 顶部的长注释 */
            if (!trajectory.empty()) {
                /*
                   ---- 截断局的自举 (2026-09) ----
                   原来一律传 0.0f, 等于告诉 critic "这些局面的回报就是 0"。而象棋和棋
                   极多、手数上限又低 (GUI 训练只给 60 手), 于是大部分轨迹的价值目标都是
                   0, critic 只学得到"和棋", 搜索的叶子估值也就没有区分度。
                   现在用 critic 对"最后一步之后局面"的估值自举 —— 口径与在线路径
                   endOnline 完全一致 (那边一直这么做), 两条路的学习问题不再不同。
                   truncationBootstrap=false 可切回旧口径做 A/B。
                */
                const float bootOutcome = truncationBootstrap ? bootstrapOutcome() : 0.0f;
                /* [2026-10 第六轮] 截断局**不做**价值混合: 这里的终局项已经是
                   critic 自举值 (与对手强弱无关), 再混一个根 Q 等于把同一份估计
                   加两次。β 关着时这条分支与改动前逐位相同。 */
                /*
                   [2026-11 O6] 第 6 个参数 = "这个 finalOutcome 已经是塑形口径"。
                   它**就等于 `truncationBootstrap`**: 开着时 bootOutcome 来自 critic
                   (= -V′, 已含 αΦ, 所以不能再减一次边界项); 关着时它是由上面的
                   0.0f 兜底出来的"未塑形常量", 按 PBRS 就该照常减 Φ(s_end+1)。
                   特意不做成常量 true —— 那样会把 A/B 的另一臂也一起改掉。
                */
                commitEpisode(trajectory, bootOutcome, &legalPerStep,
                              0.0f, false, /*outcomeAlreadyShaped=*/truncationBootstrap);
            }
            /* [2026-10 第六轮] 截断/规则判和: 学习方视角算和 (得分 ×2 = 1) */
            finishEpisodePfsp(1);
            totalEpisodes++;
            /*
               P0.1: 按局统计 —— 截断局必须与"规则判和"分开记 (END_TRUNCATED)。
               这是本工程最容易被误读的一个数: 一局上限 60 ply 时,"和棋多"里的大头
               往往是**台架截断**, 不是规则和棋, 更不是"棋力到顶"
               (见 chinesechess/docs/rl_plan_optimized.md §0.2)。
            */
            if (gameLog != nullptr) {
                RL::Diag::GameStat gs;
                int kind = RL::Diag::END_TRUNCATED;
                int reason = (int)Chess::DRAW_NONE;
                int res = Chess::RESULT_DRAW;
                if (finalResult == Chess::RESULT_DRAW) {
                    /* 防御性分支: 这一手就判和 (上面那条路径已经会 break, 这里兜底) */
                    Chess::DrawReason dr = Chess::DRAW_NONE;
                    res = chess.getResult(chess.sideToMove, &dr);
                    reason = (int)dr;
                    kind = (dr == Chess::DRAW_NO_CAPTURE60)
                               ? RL::Diag::END_DRAW_NO_CAPTURE60
                               : RL::Diag::END_DRAW_REPEAT;
                }
                fillGameStat(gs, (long long)ep + 1, maxMoves, res, kind, reason,
                             openingHash, capRed, capBlack);
                gameLog->push_back(gs);
            }
            if (verbose && (ep % printInterval == 0 || ep == episodes - 1)) {
                printf("  Episode %4d/%d: Draw (%d moves)\n",
                       ep + 1, episodes, maxMoves);
            }
        }
    }
}

/* ==================================================================
 *  [2026-10 第六轮] 训练侧防漂移: PFSP 重排 + 三个 setter
 * ==================================================================
 *  为什么住在这里而不是 `ppo_train_opponents.cpp`（对手池的构造在那里）:
 *  `trainSelfPlay` 会调 `refreshOpponentWeightsPfsp`, 而本文件被 20+ 个目标直接
 *  链接（test_ppomcts / bench_ppo_* / test_diag …），那些目标**不含**
 *  ppo_train_opponents.cpp（它存在的唯一理由是 MCTS/ABAgent 的符号，见它的顶部 §4）。
 *  放在那里会让全部那些目标 LNK2019 —— 第一次构建就是这样炸的，所以写在这里当路标。
 *  这里只依赖 `rl/mixed_opponents.hpp` 这个纯头文件 ⇒ 不增加任何链接面。
 */
void PPOMCTSAgent::enablePfsp(bool on, float eta, float mctsFloor,
                              float minShare, int refreshGames)
{
    if (eta < 0.0f) { eta = 0.0f; }
    if (mctsFloor < 0.0f) { mctsFloor = 0.0f; }
    if (mctsFloor > 1.0f) { mctsFloor = 1.0f; }
    if (minShare < 0.0f) { minShare = 0.0f; }
    if (refreshGames <= 0) { refreshGames = 1; }
    pfspEnabled = on;
    pfspEta = eta;
    pfspMctsFloor = mctsFloor;
    pfspMinShare = minShare;
    pfspRefreshGames = refreshGames;
    m_pfspGamesSinceRefresh = 0;
    /*
       打开时**立刻**按现有统计重排一次: 池子刚建好时统计全 0, 重排结果与均匀分布
       一致（拉普拉斯先验让"没打过"不被当成"弱"）。这样"打开 PFSP"从第一局就生效,
       而不是要等 `pfspRefreshGames` 局之后。
    */
    if (pfspEnabled) { refreshOpponentWeightsPfsp(); }
}

void PPOMCTSAgent::refreshOpponentWeightsPfsp()
{
    if (m_opponents.empty()) { return; }
    std::vector<RL::MixedPool::Entry> pool(m_opponents.size());
    std::vector<RL::MixedPool::StrengthStat> stat(m_opponents.size());
    for (std::size_t i = 0; i < m_opponents.size(); i++) {
        pool[i].name = m_opponents[i].name;
        pool[i].weight = m_opponents[i].weight;
        pool[i].abDepth = m_opponents[i].abDepth;
        pool[i].mctsSims = (m_opponents[i].abDepth == 0) ? m_mctsIterations : 0;
        stat[i].games = m_opponents[i].games;
        stat[i].score2 = m_opponents[i].score2;
    }
    const std::vector<float> w = RL::MixedPool::pfspWeights(pool, stat, pfspEta,
                                                           pfspMctsFloor,
                                                           pfspMinShare);
    for (std::size_t i = 0; i < m_opponents.size() && i < w.size(); i++) {
        m_opponents[i].weight = w[i];
    }
}

void PPOMCTSAgent::setSampleFilter(float top1Share, float valueAbs)
{
    sampleFilterTop1Share = (top1Share > 0.0f) ? top1Share : 0.0f;
    sampleFilterValueAbs = (valueAbs > 0.0f) ? valueAbs : 0.0f;
}

void PPOMCTSAgent::setValueMixSearch(float mix)
{
    if (mix < 0.0f) { mix = 0.0f; }
    if (mix > 1.0f) { mix = 1.0f; }
    valueMixSearch = mix;
}

/* ------------------------------------------------------------------
 *  warmupFromCurrent
 * ------------------------------------------------------------------ */
void PPOMCTSAgent::warmupFromCurrent(int episodes, int simulations,
                                     int maxMoves)
{
    if (episodes <= 0) return;

    /* ---- Save current board state ---- */
    struct StoneSave { int x, y, alive; };
    std::vector<StoneSave> saved(32);
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        saved[i] = {s->pos.x, s->pos.y, s->alive};
    }

    /* ---- Self-play episodes using MCTS + PPO ---- */
    for (int ep = 0; ep < episodes; ep++) {
        /* Restore to saved state */
        for (int i = 0; i < 32; i++) {
            Stone *s = chess.stones[i];
            s->alive = saved[i].alive;
            s->pos.x = saved[i].x;
            s->pos.y = saved[i].y;
        }
        chess.m_map.clear();
        for (int i = 0; i < 32; i++) {
            Stone *s = chess.stones[i];
            if (s && s->alive) chess.m_map[s->pos] = s;
        }
        chess.history.clear();
        /* B-5: 每局清一次树 (一局之内 subtree 跨 ply 复用), 同 trainSelfPlay */
        resetSearchTree();

        /* ---- Play one episode with MCTS-guided PPO ---- */
        int currentColor = Stone::COLOR_BLACK;
        std::vector<RL::Step> trajectory;
        /* R2: 每一手局面的完整合法着法集 (与 trajectory 同步) */
        std::vector<std::vector<int>> legalPerStep;
        std::vector<int> legalScratch;

        for (int moveNum = 0; moveNum < maxMoves; moveNum++) {
            /* 规范视角靠 chess.sideToMove, 而 Chess::reset() 把它置成 RED、本函数却
               从 BLACK 开始走 —— 不对齐的话第一步会用**对手**的视角编码 (同 trainSelfPlay) */
            chess.sideToMove = currentColor;
            /* 势能塑形 (Phase 2): 首手之前那个局面的势能, 是第 0 步的 Φ_before */
            /*
               [2026-11 O8] `m_phiInit` = **第一条样本之前**那个局面的势能 (PBRS 的 Φ(s_0))。

               原来这行在**每一 ply** 都无条件执行, 而 `commitEpisode` 只在局末读它一次
               (用它算 trajectory[0] 的 Φ_before) ⇒ 拿到的其实是"最后一手之前"的势能。
               后果: 首样本的塑形项错 O(1), 而单步奖励的量级只有 1e-3~1e-1 ——
               "首样本被一条错误的势能项主导"; 更要紧的是 PBRS 的
               `Σ塑形 = Φ(s_0) − Φ(s_end)` 这条不变量在首样本上不成立,
               而它正是"势能塑形不改变最优策略"的全部依据。
               用 `trajectory.empty()` 当判据而不是 `moveNum == 0`: 混合对手局里
               前几手可能是**对手**走的 (那几手不进 trajectory), Φ(s_0) 必须取
               "学习方第一条转移之前"的那个局面, 不是"第 0 手之前"。
            */
            if (trajectory.empty()) {
                m_phiInit = potentialOf(currentColor);
            }

            RL::Tensor state(STATE_DIM, 1);
            encodeState(state);

            /* ---- MCTS: Selection + Expansion + Backprop ----
               B-5: 不再每 ply `nodes.clear()`, 改成向置换表要根 (见 acquireRoot);
               本局的树在每局开头由 resetSearchTree() 清过一次。 */
            const int rootID = acquireRoot(currentColor);

            if (rootID < 0) {
                int winner = (currentColor == Stone::COLOR_RED)
                                 ? Stone::COLOR_BLACK : Stone::COLOR_RED;
                /* 最后一手是赢家走的 -> 最后一步走子方 = 赢家 -> 终局值 +1
                   (同 trainSelfPlay 那两处修正, 原来这里是黑方视角) */
                const float outcomeForLastMover = 1.0f;
                if (!trajectory.empty()) {
                    commitEpisode(trajectory, outcomeForLastMover, &legalPerStep);
                }
                totalEpisodes++;
                if (winner == Stone::COLOR_BLACK) totalWins[1]++;
                if (winner == Stone::COLOR_RED) totalWins[0]++;
                break;
            }

            /* R2: 这一手局面的完整合法集 (与 trajectory 一一对应) */
            legalIndicesOf(rootID, legalScratch);
            legalPerStep.push_back(legalScratch);

            /* [2026-11 O12] 模拟体已合并到 runOneSimulation() (见该函数的说明) */
            SimScratch simScratch;
            for (int sim = 0; sim < simulations; sim++) {
                runOneSimulation(rootID, simScratch);
            }

            /* Select move from MCTS visit distribution */
            int bestChildID = -1;
            int maxVisits = -1;
            int totalVisits = 0;
            for (int childID : nodes[rootID].childIDs) {
                totalVisits += nodes[childID].visitCount;
                if (nodes[childID].visitCount > maxVisits) {
                    maxVisits = nodes[childID].visitCount;
                    bestChildID = childID;
                }
            }

            Step chosenStep;
            int chosenAction = -1;

            if (bestChildID >= 0 && totalVisits > 0) {
                /* Argmax (temperature=0) for warmup — deterministic */
                chosenStep = nodes[bestChildID].step;
                chosenAction = nodes[bestChildID].parentAction;

                double dummyReward = 0.0;
                chess.moveForward(&chosenStep, dummyReward);

                int gameResult = chess.getResult(chess.sideToMove);
                if (gameResult != Chess::RESULT_ONGOING) {
                    /* 终局值按最后一步走子方 (= currentColor, 还没翻转) 的视角 ——
                       与 trainSelfPlay 同一处修正, Phase 6 起统一走 getResult() */
                    const float outcomeForLastMover =
                        outcomeForMover(gameResult, currentColor);
                    /* 策略目标 = 根节点的访问分布 (同 trainSelfPlay) */
                    RL::Tensor policyTarget(ACTION_DIM, 1);
                    if (!visitDistribution(rootID, policyTarget)) {
                        policyTarget.fill(0.0f);
                        if (chosenAction >= 0) policyTarget[chosenAction] = 1.0f;
                    }
                    trajectory.emplace_back(state, policyTarget,
                                            computeReward(chosenStep, currentColor));
                    /* 势能塑形 (Phase 2): 记下落子**之后**局面的势能 Φ(s_{i+1}) */
                    trajectory.back().potential = potentialOf(chess.sideToMove);
                    /* [2026-12] 真 PPO 要用: 这一手**实际走了哪个动作** (绝对下标) */
                    trajectory.back().sampledAction = chosenAction;
                    if (!trajectory.empty()) {
                        commitEpisode(trajectory, outcomeForLastMover, &legalPerStep,
                                      /*searchValueRoot=*/0.0f, /*searchValueValid=*/false,
                                      /*outcomeAlreadyShaped=*/false,
                                      /*terminalIsDraw=*/gameResult == Chess::RESULT_DRAW,
                                      /*[§T5] drawReason=*/-1 /* 这处调用没取 DrawReason ⇒ 记"和·其它" */);
                    }
                    totalEpisodes++;
                    /* 同 trainSelfPlay: 必须用 winnerOfResult 换算 (Chess::Result 与
                       Stone::Color 数值错位, 直接比较会把红胜记成黑胜) */
                    const int winnerColor = winnerOfResult(gameResult);
                    if (winnerColor == Stone::COLOR_BLACK) totalWins[1]++;
                    if (winnerColor == Stone::COLOR_RED) totalWins[0]++;
                    break;
                }

                RL::Tensor policyTarget(ACTION_DIM, 1);
                if (!visitDistribution(rootID, policyTarget)) {
                    policyTarget.fill(0.0f);
                    if (chosenAction >= 0) policyTarget[chosenAction] = 1.0f;
                }
                float reward = computeReward(chosenStep, currentColor);
                trajectory.emplace_back(state, policyTarget, reward);
                /* 势能塑形 (Phase 2): 落子后局面的势能 Φ(s_{i+1}) */
                trajectory.back().potential = potentialOf(chess.sideToMove);
                /* [2026-12] 真 PPO 要用: 这一手**实际走了哪个动作** (绝对下标) */
                trajectory.back().sampledAction = chosenAction;

                currentColor = (currentColor == Stone::COLOR_RED)
                                   ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            } else {
                int winner = (currentColor == Stone::COLOR_RED)
                                 ? Stone::COLOR_BLACK : Stone::COLOR_RED;
                /* 最后一手是赢家走的 -> 最后一步走子方 = 赢家 -> 终局值 +1
                   (同 trainSelfPlay 那处修正) */
                const float outcomeForLastMover = 1.0f;
                if (!trajectory.empty()) {
                    commitEpisode(trajectory, outcomeForLastMover, &legalPerStep);
                }
                totalEpisodes++;
                if (winner == Stone::COLOR_BLACK) totalWins[1]++;
                if (winner == Stone::COLOR_RED) totalWins[0]++;
                break;
            }
        }

        /*
       只有在"循环跑到步数上限、并且没有分出胜负"时才计为和棋。
       这里原来只判断 isGameOver() == COLOR_NONE, 而"轮到走的一方没有合法走法"
       (将杀/困毙) 并不会让将帅消失 —— 于是那条分支已经计数过一次之后, 这里会再
       计一次局数。改用 getResult() 判断是否已分胜负。
    */
        const int finalResult = chess.getResult(chess.sideToMove);
        if (finalResult == Chess::RESULT_ONGOING) {   /* [2026-11 O5] 判和已在局内提交过, 见 commitEpisode 顶部的长注释 */
            if (!trajectory.empty()) {
                /*
                   ---- 截断局的自举 (2026-09) ----
                   原来一律传 0.0f, 等于告诉 critic "这些局面的回报就是 0"。而象棋和棋
                   极多、手数上限又低 (GUI 训练只给 60 手), 于是大部分轨迹的价值目标都是
                   0, critic 只学得到"和棋", 搜索的叶子估值也就没有区分度。
                   现在用 critic 对"最后一步之后局面"的估值自举 —— 口径与在线路径
                   endOnline 完全一致 (那边一直这么做), 两条路的学习问题不再不同。
                   truncationBootstrap=false 可切回旧口径做 A/B。
                */
                const float bootOutcome = truncationBootstrap ? bootstrapOutcome() : 0.0f;
                /*
                   [2026-11 O6] 第 6 个参数 = "这个 finalOutcome 已经是塑形口径"。
                   它**就等于 `truncationBootstrap`**: 开着时 bootOutcome 来自 critic
                   (= -V′, 已含 αΦ, 所以不能再减一次边界项); 关着时它是由上面的
                   0.0f 兜底出来的"未塑形常量", 按 PBRS 就该照常减 Φ(s_end+1)。
                   特意不做成常量 true —— 那样会把 A/B 的另一臂也一起改掉。
                */
                commitEpisode(trajectory, bootOutcome, &legalPerStep,
                              0.0f, false, /*outcomeAlreadyShaped=*/truncationBootstrap);
            }
            totalEpisodes++;
        }
    }

    /* ---- Restore original board state ---- */
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        s->alive = saved[i].alive;
        s->pos.x = saved[i].x;
        s->pos.y = saved[i].y;
    }
    chess.m_map.clear();
    for (int i = 0; i < 32; i++) {
        Stone *s = chess.stones[i];
        if (s && s->alive) chess.m_map[s->pos] = s;
    }
    chess.history.clear();
}

/* ------------------------------------------------------------------
 *  saveModel / loadModel
 * ------------------------------------------------------------------ */
bool PPOMCTSAgent::saveModel(const std::string &actorPath,
                             const std::string &criticPath)
{
    /*
       内核的 save 自己做了原子写 + 落盘检查, 现在也会返回真实结果 (见 rl/ppo.cpp)。
       两个判据都用上: 内核结果为主, "文件是否真的在且非空"作为兜底。
    */
    const bool ok = ppo.save(actorPath, criticPath);
    return ok && weightFileWritten(actorPath) && weightFileWritten(criticPath);
}

bool PPOMCTSAgent::loadModel(const std::string &actorPath,
                             const std::string &criticPath)
{
    if (!weightFileReadable(actorPath) || !weightFileReadable(criticPath)) {
        return false;
    }
    /*
       [2026-12 R1.14] 常驻位宽是**每 agent 一份**（成员 useFp16Resident /
       useQ8Resident）: 载入前把它临时设进全局开关, 载入完再还原 —— 因为各层的
       fp16/int8 副本是在 iFcLayer::read() 里按开关建的, 只有一个进程级入口。
       这样同一个进程里可以让 A 走 fp32、B 走 Q8（200 局 A/B 对打就靠这个）。
    */
    const bool savedFp16 = RL::Random::fp16Resident();
    const bool savedQ8 = RL::Random::q8Resident();
    RL::Random::setFp16Resident(useFp16Resident);
    RL::Random::setQ8Resident(useQ8Resident);
    struct Restore {
        bool f; bool q;
        ~Restore() { RL::Random::setFp16Resident(f); RL::Random::setQ8Resident(q); }
    } restoreGuard{savedFp16, savedQ8};
    (void)restoreGuard;
    /*
       ---- 必须传播内核的真实结果 (2026-09 修) ----
       内核的 load 在"层数 / 结构指纹 / CRC 不匹配"时会**拒绝载入并保持网络不变**, 但
       原来这里丢弃了它的返回值, 只按"文件可读"就返回 true —— 于是**过期或损坏的检查点
       被静默忽略, 同时报告成功**。对"每轮保存 -> 载入 -> 继续训"的循环这是最坏的失败
       形态: 静默退化成每次从随机权重重来, 表现就是"跑了很多轮完全没有效果", 而且
       一句报错都没有 (实测: bench_ppo_sims 打印 "A 成功 / B 成功", 而 stderr 同时
       在喊"参数量不匹配 ... 拒绝载入")。
    */
    if (!ppo.load(actorPath, criticPath)) {
        /* 载入失败 ⇒ 网络没变 ⇒ 树仍然有效, 不 resetSearchTree() */
        return false;
    }
    /*
       B-5: 换了权重就把树丢掉 —— 树里的先验与 Q 全是旧网络算出来的, 复用它们等于
       拿旧策略继续搜。这里与"新一局"是同一类失效条件。
    */
    resetSearchTree();
    return true;
}

bool PPOMCTSAgent::saveModel(const std::string &filepath)
{
    return saveModel(filepath + "_actor", filepath + "_critic");
}

bool PPOMCTSAgent::loadModel(const std::string &filepath)
{
    return loadModel(filepath + "_actor", filepath + "_critic");
}

/* ------------------------------------------------------------------ */
/*  Online training (human-vs-AI)                                      */
/* ------------------------------------------------------------------ */
void PPOMCTSAgent::beginOnline()
{
    m_onlineTrajectory.clear();
    /*
       [2026-12-25] 人机那条路每局开头套一次"界面口径"的策略目标。
       与 `trainSelfPlay` / `learnFromSearchStep` 是同一个入口函数 (hint<0 ⇒ 不动)。
    */
    applyTrainingObjectiveFromHint();
    /* B-5: 新的一局 (人机) —— 上一局的搜索树作废, 否则同一个初始局面会命中旧树 */
    resetSearchTree();
    /* 势能塑形 (Phase 2): 线上路径同样需要首手之前的势能 */
    m_phiInit = potentialOf(chess.sideToMove);
}

void PPOMCTSAgent::recordOnline(const Step& s, int color, const RL::Tensor& stateBefore)
{
    RL::Tensor oneHotAction(ACTION_DIM, 1);
    oneHotAction.fill(0.0f);
    int aidx = stepToActionIdx(s, color);
    oneHotAction[aidx] = 1.0f;
    float reward = computeReward(s, color);
    m_onlineTrajectory.emplace_back(stateBefore, oneHotAction, reward);
    /* 势能塑形 (Phase 2): 线上路径的 Φ(s_{i+1})(调用方在落子之后才记录) */
    m_onlineTrajectory.back().potential = potentialOf(chess.sideToMove);
}

void PPOMCTSAgent::endOnline(int winner, int myColor)
{
    float finalOutcome = 0.0f;
    if (winner == myColor) finalOutcome = 1.0f;
    else if (winner != Stone::COLOR_NONE) finalOutcome = -1.0f;
    /* [2026-11] 终局缩放 (贪婪杀敌口径; 默认 1.0 时逐位不变) —— 见 commitEpisode 的说明 */
    finalOutcome *= terminalRewardScale();
    /*
       [2026-11 防黑客] 和棋 (winner == COLOR_NONE) 改走 `drawTerminalValue()`, 默认 0.0f
       ⇒ 与改动前逐位相同。写在这里而不是并进上面的 `*= scale`: 和棋值是**口径**,
       不是一个"缩放过的 0"。
    */
    if (winner == Stone::COLOR_NONE) {
        finalOutcome = drawTerminalValue();
    }

    if (!m_onlineTrajectory.empty()) {
        /* 势能塑形 (Phase 2): 与自对弈路径同一套 */
        applyPotentialShaping(m_onlineTrajectory);
        ppo.learnSelfPlay(m_onlineTrajectory, finalOutcome, learningRate);
    }

    totalEpisodes++;
    if (winner == Stone::COLOR_BLACK) totalWins[1]++;
    if (winner == Stone::COLOR_RED) totalWins[0]++;

    m_onlineTrajectory.clear();
}



/* ------------------------------------------------------------------ */
/*  exploreAndTrain: 走子前"先探索环境 + 在线训练一次" (仿 snakeAI)      */
/* ------------------------------------------------------------------ */
bool PPOMCTSAgent::exploreAndTrain(int color, int rolloutSteps, const OpponentPolicy &opponent)
{
    if (rolloutSteps <= 0) {
        return false;
    }
    /*
       [2026-12-25] 界面的"探索+预训练" (每手一次的 rollout 学习) 也是训练入口 ⇒
       同样套一次"界面口径"的策略目标 (hint<0 ⇒ 不动, 命令行/台测逐位不变)。
    */
    applyTrainingObjectiveFromHint();

    /*
       探索策略: 从 PPO actor 的策略分布里采样 (对应 snakeAI 的 gumbelMax/采样)。

       **必须按合法走法掩码**: 策略头覆盖全部 8100 个 (起点, 终点) 组合, 而任一局面
       只有几十个合法走法。rolloutFromCurrent 拿到索引后是在"合法走法索引表"里查的,
       查不到就退化成"走第一个合法走法"。不掩码地采样, 命中合法走法的概率只有百分之
       几, 探索实际会变成恒定走 legal[0] —— 策略永远得不到按自己意愿走子的机会, 也就
       学不到东西。(旧的 128 槽哈希编码下, 碰撞让这个漏洞大部分时候看不出来。)

       R1 (2026-09): 这里本来就是"全量策略 -> 只在合法集上归一 -> 采样", 与
       `ppo.actionMasked` 是**同一件事** (它内部就是子集 softmax), 所以直接换成稀疏
       路径: 每步省掉策略头 2.07 MB 的权重读取 (在线路径一次 rollout 有几十步)。
       采样只在合法集上做 (紧凑向量), 数学上与原写法一致 (原写法在 8100 维上采样,
       非法槽位已被置 0)。
    */
    auto pick = [this](const RL::Tensor &state, int turn) -> int {
        std::vector<Step*> legal;
        std::vector<int> actionIndices;
        RL::Tensor mask(ACTION_DIM, 1);
        getLegalActions(turn, legal, actionIndices, mask);
        Steps::instance().put(legal);
        if (actionIndices.empty()) {
            return -1;   /* 没有合法走法: rolloutFromCurrent 会用第一个合法走法兜底 */
        }

        std::vector<float> probs;
        if (sparsePolicyHead) {
            if (!ppo.actionMasked(state, actionIndices, probs) || probs.empty()) {
                return -1;
            }
        } else {
            /* R1 之前的对照口径 (A/B 用): 全量策略 -> 只在合法集上归一 */
            RL::Tensor policy = ppo.action(state);
            probs.resize(actionIndices.size());
            double sum = 0.0;
            for (std::size_t k = 0; k < actionIndices.size(); k++) {
                const float p = policy[(std::size_t)actionIndices[k]];
                probs[k] = p;
                sum += (double)p;
            }
            if (sum > 1e-12) {
                for (std::size_t k = 0; k < probs.size(); k++) {
                    probs[k] = (float)((double)probs[k] / sum);
                }
            }
        }
        if (probs.empty()) {
            return -1;
        }
        RL::Tensor compact(probs.size(), 1);
        for (std::size_t k = 0; k < probs.size(); k++) {
            compact[k] = probs[k];
        }
        const int pos = RL::Random::categorical(compact);
        if (pos < 0 || (std::size_t)pos >= actionIndices.size()) {
            return actionIndices[0];
        }
        return actionIndices[(std::size_t)pos];
    };

    std::vector<RL::Step> traj;
    traj.reserve((std::size_t)rolloutSteps);
    /*
       只记"轨迹是否真的走到了终局"以及那一手的奖励。终局值必须来自终局本身,
       不能拿任意一手(可能是中局)的即时奖励冒充。
    */
    bool rolloutEnded = false;
    float terminalReward = 0.0f;
    /*
       自举 (Phase 2) 用: 留下最后一手的 nextState —— 截断时用它的价值当头。
       Tensor 赋值是深拷贝, 所以这里存下来不会被后续 rollout 覆盖。
    */
    RL::Tensor lastNextState;
    bool haveNextState = false;
    auto onTrans = [this, &traj, &rolloutEnded, &terminalReward,
                    &lastNextState, &haveNextState](
                       const Step &/*chosen*/, int actionIdx,
                       const RL::Tensor &s, const RL::Tensor &ns,
                       float r, bool done) {
        RL::Tensor oneHot(ACTION_DIM, 1);
        oneHot.fill(0.0f);
        oneHot[actionIdx] = 1.0f;
        traj.emplace_back(s, oneHot, r);
        /*
           势能塑形 (Phase 2): agentrollout 是**先落子再回调**, 所以此刻棋盘的
           sideToMove 已经是走子方的对手 —— potentialOf(chess.sideToMove) 正是
           Φ(s_{i+1}) (落子后局面的势能), 与 Step::potential 的定义一致。
        */
        traj.back().potential = potentialOf(chess.sideToMove);
        lastNextState = ns;
        haveNextState = true;
        if (done) {
            /* agentrollout.hpp 在 done 时把 r 换成了 (gameResult == turn) ? 1 : -1,
               也就是**走子方视角**的终局结果 —— 正是 learnSelfPlay 需要的口径 */
            rolloutEnded = true;
            terminalReward = r;
        }
    };

    /* 首手之前的势能 (第 0 步的 Φ_before); 必须在下棋之前取 */
    m_phiInit = potentialOf(chess.sideToMove);
    /* 局部副本: rolloutFromCurrent 会把"真用了几手对手着法"回填到它里面 (P1) */
    OpponentPolicy opp = opponent;
    const int collected = rolloutFromCurrent(*this, chess, color, rolloutSteps, pick, onTrans, opp);

    bool trained = false;
    bool didApply = false;   /* [2026-12] 这一手是否真的动了一次优化器 (K>1 时可能只累积) */
    if (!traj.empty()) {
        /*
           finalOutcome 的口径是"最后一步走子方视角" (见 rl/ppo.h)。

           走到终局时: 用 agentrollout 给的那个走子方视角的 ±1 ✓
           **没走到终局时: 用自举** —— V(s_end+1) 是"轮到走棋的一方(即最后一步
           走子方的对手)"的价值, 取负就换到最后一步走子方的视角。

           原来是传 0 (截断)。那等于假设"此后双方均势", 而材质奖励缩小 20 倍之后
           "0" 就等于"没有信号": 诊断实测改动前 |value target|>0.1 的样本占比 0%,
           critic 只能学成一个常数 —— 这是"安静局面没有位置感"的直接原因。
        */
        float finalOutcome = 0.0f;
        /*
           [2026-11] 终局缩放 (贪婪杀敌口径; 默认 1.0 ⇒ 逐位不变): 乘在**真实终局/自举**
           那一项上, **不乘** PBRS 边界项 —— 边界项是"势能平移", 不是"终局有多值钱"
           (见 commitEpisode 里同一段推导)。
        */
        const float outScale = terminalRewardScale();
        if (rolloutEnded) {
            /*
               终局常量要跟着势能一起平移 (PBRS 的边界项): 见 commitEpisode 里同一处
               的推导 —— finalOutcome' = finalOutcome - Φ(落子后局面)。
               [2026-11 防黑客] **和棋走 `drawTerminalValue()`**: rollout 在终局给的
               `r` 是 `outcomeForMover(...)`, 和棋时为 **0.0** —— 如果照抄 `0 * outScale`,
               这一条路径就**绕过**了和棋惩罚, 于是"人机/rollout 那条路的和棋"与
               "自对弈那条路的和棋"值不同。这正是本工程反复栽的"某条路径漏一处"
               (和棋口径现在收敛到 `commitEpisode` + 这里共两处, 两处都读同一个函数)。
               `done` 分支里 `r == 0` 只可能是和棋 (gameResult 已 != ONGOING), 所以这个
               判据是精确的。
            */
            const float z = (terminalReward == 0.0f) ? drawTerminalValue()
                                                     : terminalReward * outScale;
            finalOutcome = z - finalPhiScaled(traj);
        } else if (haveNextState) {
            /*
               自举: V(s_end+1) 是"轮到走棋的一方(即最后一步走子方的对手)"的价值,
               取负就换到最后一步走子方的视角。
               **注意这里不需要再做势能平移** —— 价值头学到的目标已经是 V + Φ
               (塑形后的口径), 所以 -V'(s_end+1) 本身就是平移过的终局值。
            */
            finalOutcome = -(float)ppo.value(lastNextState);
            /* 价值头理论上在 (-1,1); 夹一下防止未收敛时给出离谱的自举值 */
            finalOutcome = std::max(-1.0f, std::min(1.0f, finalOutcome));
            finalOutcome *= outScale;
        }
        /* 势能塑形 (Phase 2): 原地写进 reward, 再交给 RL 内核算折现回报 */
        applyPotentialShaping(traj);
        /*
           [2026-12] 在线路径的**步数**阀门 (`onlineAccumMoves`, 见 rl/ppo.h 的说明):
           K>1 时梯度逐手累积、每 K 手才更新一次优化器 —— 优化器每步位移被逐张量
           归一化定死成 ~lr, 于是"每手一步"= 每手一次固定尺寸的随机游走, 这正是
           "越训越差"的机制。默认 K=1 ⇒ 逐位同改动前。
        */
        const bool applyNow =
            (ppo.onlineAccumMoves <= 1)
                ? true
                : (ppo.onlineAccumPending + 1 >= (long long)ppo.onlineAccumMoves);
        ppo.learnSelfPlay(traj, finalOutcome, learningRate, applyNow);
        if (applyNow) {
            learnSteps++;      /* 一次优化器更新 (决策收尾的上报判据, 见头文件 learnSteps) */
        }
        didApply = applyNow;
        trained = true;
    }
    m_exploreInfo = "rollout " + std::to_string(collected)
                    + (didApply ? " 步, PPO 更新 1 次"
                                : " 步, PPO 梯度已累积 (每 " + std::to_string(ppo.onlineAccumMoves)
                                      + " 手更新一次)")
                    + (rolloutEnded ? " (到终局)" : " (截断+自举)")
                    + opponentRolloutInfo(opp);
    return trained;
}