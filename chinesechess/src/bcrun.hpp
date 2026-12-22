#ifndef BCRUN_HPP
#define BCRUN_HPP

/*
 * ============================================================================
 *  bcrun.hpp - 行为克隆 (BC) 的 **运行层**: 一次完整的"打标签 -> 训练 -> 读数"
 * ============================================================================
 *
 * 分工 (第五层, 接在 src/bcagent.hpp 之上):
 *
 *   1. `rl/bc.{h,cpp}`   —— 口径层 (BCSample / 掩码 CE 与它的解析梯度)
 *   2. `rl/ppo.{h,cpp}`  —— PPO 的稀疏内核 (actor-only 的 BC 反向)
 *   3. `bcagent.hpp`     —— agent 胶水层 (sampleFrom / update / evaluate)
 *   4. **本文件**         —— 一次完整运行: 造局面 -> AB 老师打标签 -> 划分 -> 训练
 *                           -> 训练/留出读数 -> 口径自检。**流程与措辞只有这一份**。
 *   5. 使用者             —— `test/train_bc_main.cpp` (命令行) 与
 *                           `ChessBoard::startBehaviorCloning` (界面按钮)。
 *
 * 为什么必须有这一层 (而不是界面自己再写一遍循环): 界面上那个按钮报出来的数
 * 必须与命令行工具**同源** —— 否则"界面上 top-1 到 42%"与"命令行 top-1 到 35%"
 * 会同时存在, 而两者的差别只来自"谁抄错了一行"。本工程为同一类问题付过账
 * (见 bcagent.hpp 顶部那段"四个副本"的说明)。所以:
 *   * 训练循环、留出集划分、读数口径、进度措辞**都在这里**;
 *   * 命令行只剩"解析参数 -> 建 agent -> 打印"三件事;
 *   * 界面只剩"起线程 -> 把行转发进面板"。
 *
 * ⚠ 一条已知的副作用 (调用方必须知道): `BC::sampleFrom` 会把 **agent 自己的棋盘
 *   引用** 改成它正在编码的那个局面 (agent 的编码器读的是自己那份 Chess)。本层在
 *   结束时**把它还原**成进来时的局面, 于是"跑完 BC 之后 agent 手里的棋盘还是原来
 *   那一盘" —— 界面上的决策路径虽然每次都会 `env = chess` 重新同步, 但把这条做进
 *   来之后, "BC 跑完棋盘的引用被换掉了"就不需要任何人再记得 (棋盘引用被换掉的表现
 *   会是"AI 忽然在一个不存在的局面上下棋", 而且极难查)。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <type_traits>
#include <string>
#include <vector>

#include "abagent.h"
#include "bcagent.hpp"
#include "mcts.h"
/*
   [2026-10] Q 类 agent (DQN+AB / DQN+MCTS) 的 BC 重载**必须在这里就可见**:
   `BC::evaluate` / `BC::update` 在 `run()` 里是**限定名的依赖调用**
   (`BC::evaluate(agent, ...)`), 而依赖名只在**模板定义点**做名字查找 ——
   晚包含 (例如只在 .cpp 里) 就会编不过, 或者更糟: 退到 `template<class SACLike>`
   那个重载上去 (它要 `ag.policy(...)`, Q agent 没有 ⇒ 实例化期才报错)。
*/
#include "bcdqnagent.hpp"
#include "chess.h"

namespace BCRun {

/*
   [2026-12-24] `run<AgentT>` 对**所有**带策略头的 agent 类型都实例化 (PPOMCTS / DQNAB /
   DQNMCTS-MoE / SACAZ...), 而 critic 监督那一支只对 `PPOMCTSAgent` 有意义 (它才有
   `RL::PPO::valueGrad` / `valueApplyGradients`)。用 SFINAE 检出 `ppo` 成员, 只在有的
   类型上编译那一段 ⇒ 其它 agent 走 BC 时行为逐位不变 (也编得过)。
*/
template <class T, class = void>
struct HasPpoMember : std::false_type {};
template <class T>
struct HasPpoMember<T, std::void_t<decltype(std::declval<T &>().ppo)>> : std::true_type {};

/* ============================================================
 *  配置 (超参 + 数据规模)
 * ============================================================ */
struct Config {
    int positions = 1000;      /* 造多少个局面 (每个局面一条样本) */
    int teacherDepth = 3;      /* 老师 = ABAgent 的搜索深度 */
    int openingPlies = 8;      /* 造局面时先从开局随机走几手 (与 bench_ppo_distill 同一做法) */
    int epochs = 8;
    int batch = 64;
    float lr = 0.002f;
    unsigned seed = 20240901u;
    int holdoutEvery = 5;      /* 每 N 条抽 1 条进留出集 (0 = 全部进训练集) */
    int reportEvery = 1;       /* 每几个 epoch 回调一次读数 */
    int maxPositions = -1;     /* 冒烟: >0 时把训练集截断到这个条数 (留出集不动) */

    /*
       ---- [2026-10] 软目标 (用户问: "不直接使用 onehot、通过 abagent 计算概率分布
            再进行行为克隆是否会更好?") ----
       老师的标签从 one-hot 换成**多深度一致性**给出的分布 (见 bcagent.hpp 的
       softTargetFromAB): 深度 1..softDepths 各投一票, 票数占比 = 权重。
       为什么选它而不是"根分值 Boltzmann": AB 的根循环是窗口写法, 非最优孩子的返回是
       **界**而不是精确分值 ⇒ 拿它做 softmax 等于在裁剪 artifact 上克隆 (理由详述在
       softTargetFromAB 的注释里)。
       `softDepths <= 0` = 用 teacherDepth (即"最深那一层 + 它更浅的几种看法")。
       `softLinearWeight` = 让深的那层更重 (w_d ∝ d) 而不是每层等权。
    */
    bool softTargets = false;
    int softDepths = 0;
    bool softLinearWeight = false;

    /*
       ================================================================
       [2026-12-24] **SFT 阶段顺带训 critic**（用户口径: "能否在 SFT 阶段训练 critic"）

       为什么这件事值得做: 真 PPO 的优势是 `GAE(V_critic)`, 而 critic 与**搜索 Q** 的
       秩相关只有 0.176~0.224（本仓库既有读数）⇒ 优势里的 V 很可能是噪声。
       在此之前 critic 只在自对弈那条路上被训练（每局 1 次批学习, 位移恒 ≈ lr）,
       **SFT 阶段完全不碰它** ⇒ 一个刚做完 SFT 的策略必然带着一个"没被训过的" critic。
       本项把 AB 的**根分值**顺手当成价值目标（老师那次搜索本来就算出来了, 零额外搜索）:
           t = clamp( ±rootScore / valueScale , −1 , +1 )     (± = 换成走子方视角)
       然后用 `valueGrad` / `valueApplyGradients` 单独训 critic（承诺 **actor 一字节不动**,
       与 BC 只动策略头那条承诺对称）。
       ⚠ 默认 `valueSupervision = false` ⇒ **一个字节都不改**（既有读数与口径不变）。

       `valueScale`: AB 根分值的量纲 = `Chess::evaluate()` 的子力值; 归一到 [−1,1] 的分母。
                     `train_dagger` 的默认是 1.0; 这里沿用。`<= 0` 会被拒绝（除零）。
       `valueEpochs`: 0 = 用 `epochs`（与策略那一侧同步）。
       ================================================================
    */
    bool valueSupervision = false;
    float valueScale = 1.0f;
    float valueLr = 0.002f;
    int valueEpochs = 0;       /* 0 = 用 epochs */
    int valueBatch = 32;

    /*
       ---- [2026-10 第五轮] **teacher 换成 MCTS**(用户口径见
            chinesechess/docs/token_moe_agent_2026_10.md §6.0.3 的"目标换成蒸馏 MCTS 的访问分布") ----
       `teacherSims > 0` = 老师不是 AB 深度, 而是**纯 MCTS 跑 `teacherSims` 次模拟**,
       标签 = 根节点的访问分布 π ∝ N (见 `MCTS::rootVisitDistribution`)。这些着法天然
       都在合法集里 (树的孩子来自走法生成器), 所以 `TeacherIllegal` 那一档理论上恒为 0 ——
       若不为 0, 说明视角/索引有问题, 报告里会直接看见。
       `0`(默认) = 原来的 ABAgent 老师, 既有行为逐位不变。

       ⚠ 代价: 1.0 s/局面左右 (本机 MCTS-800 实测出手 ≈ 1.0 s) ⇒ 600 局面约 10 分钟。
       所以这个臂的读数必须**与"同数据量的 AB 老师"对照**才成立 (600 vs 600), 不能拿它
       去比 6000 条数据的那一臂 —— 那样"换了 teacher"与"少了 10 倍数据"两个原因混在一起。
    */
    int teacherSims = 0;
    double teacherExploration = 1.414;   /* UCB1 的 C (与界面 MCTS 同一口径) */

    /*
       ---- 取消钩子 (可省; 空 = 从不取消) ----
       为什么它必须存在 (而不是只靠 progress 回调返回 false): 取消要能发生在**任何**
       阶段。界面那条路的取消来自"关窗"(析构里置标志再 join), 而**打标签**这一段
       (8000 局面 x 深度 3 ≈ 2 分钟) 一个回调都不产生 —— 只靠 progress 的话, 用户
       按下关闭之后最多要等两分钟。

       本函数会被**频繁**调用 (打标签每 128 个局面一次、训练每个批一次), 所以它必须是
       一个廉价的读 (界面上传的是 `m_bcCancel.load()`)。
    */
    std::function<bool()> cancelRequested;
};

/* ============================================================
 *  结果 (界面与命令行都读它)
 * ============================================================ */
struct Result {
    int trainN = 0, holdoutN = 0;
    /* 三种"不合格"必须分开数 (混成一个"跳过"会把缺陷读成常态, 见 bcagent.hpp) */
    int teacherInvalid = 0;    /* 老师没给出有效着法 */
    int noLegalMoves = 0;      /* 局面本来就没有合法着法 (终局/困毙) */
    int teacherIllegal = 0;    /* **老师的着法不在合法集里** = 视角/索引算错了 */
    unsigned long long uniquePositions = 0;
    /*
       [2026-10] 软目标那一臂的两个读数:
         labelEntropy = 标签（老师分布）的平均熵 —— 它**就是 CE 的下界** (CE ≥ H(t)),
                        所以必须与 CE 一起报, 否则"CE 降不到 0"会被读成"学得差";
         softLabels   = 这一轮用的是不是软目标 (报告要能自证口径)。
    */
    double labelEntropy = 0.0;
    bool softLabels = false;
    BC::Metrics trainBefore, holdoutBefore, trainAfter, holdoutAfter;
    long long updates = 0, samplesUsed = 0, targetMissed = 0;
    double labelSec = 0.0, trainSec = 0.0;
    /* [2026-12-24] critic 监督那一支的读数 (默认全 0 / −1 = 没跑) */
    long long vSamples = 0;    /* 带价值目标的样本数 */
    long long vUpdates = 0;    /* 优化器步数 */
    double vAbsMean = 0.0;     /* |t| 均值 (目标量纲的读数) */
    double vMseTrainBefore = -1.0, vMseTrainAfter = -1.0;
    double vMseHoldBefore = -1.0, vMseHoldAfter = -1.0;
    bool aborted = false;      /* 回调要求中止 (界面上的取消) */
    std::string error;         /* 非空 = 没能开跑 (可用样本不足等) */
};

inline double nowSec()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e9;
}

/* 从开局随机走 `opening` 手得到一个局面 (与权重无关, 只由 seed+index 决定) */
inline void makePosition(int index, const Config &cfg, Chess &out)
{
    out.reset();
    out.sideToMove = Stone::COLOR_RED;
    std::mt19937 rng((unsigned)(cfg.seed + (unsigned)index * 7919u));
    for (int i = 0; i < cfg.openingPlies; i++) {
        std::vector<Step *> legal;
        out.sample(out.sideToMove, legal);
        if (legal.empty()) break;
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        out.moveForward(&chosen, dummy);
    }
}

/*
 * 跑一次完整的 BC。
 *
 * `progress(line, result)` 每到一个里程碑被调用一次 (打完标签 / 每个 epoch / 训练结束):
 *   * line   = **已经排版好的那一行** (命令行直接 printf, 界面直接进面板 —— 两边看到的
 *              是同一句话, 这是"同源"这条纪律的落地方式);
 *   * result = 到这一步为止的读数 (界面可以边跑边显示 top-1/CE);
 *   * 返回值 = false 表示**请求中止** (界面上的取消按钮); 中止后本次不保存、
 *     `out.aborted = true`。
 *
 * 返回 false = 没跑起来 (`out.error` 说明原因: 可用样本不足)。
 */
template <class AgentT, class ProgressFn>
bool run(AgentT &agent, const Config &cfg, ProgressFn &&progress, Result &out)
{
    out = Result();

    /*
       进来时的棋盘引用: 跑完要还原 (见文件头那条副作用说明)。
       `Chess` 的拷贝是深拷贝, 这里只拷一次, 代价可以忽略。
    */
    Chess boardBefore = agent.chess;

    /* ---- 1. 造局面 + 用 AB 老师打标签 ---- */
    Chess envAb;
    envAb.reset();
    ABAgent ab(envAb, cfg.teacherDepth);
    /*
       [2026-10 第五轮] teacher = 纯 MCTS 那一档 (cfg.teacherSims > 0)。
       与 AB 老师互斥、且**不共用棋盘**: MCTS 会真的在 envM 上走子/回退, 而 AB 老师也会动
       envAb —— 两个对象分开, 免得"老师之间互相污染局面"这种很难查的读数漂移。
    */
    Chess envM;
    envM.reset();
    std::unique_ptr<MCTS> mcts;
    if (cfg.teacherSims > 0) {
        mcts.reset(new MCTS(envM, cfg.teacherExploration));
    }

    std::vector<RL::BCSample> trainSet, holdout;
    std::set<unsigned long long> uniq;
    /* 取消钩子 (空 = 从不取消); 打标签这一段也要能被打断, 见 Config::cancelRequested */
    auto cancelled = [&cfg]() { return cfg.cancelRequested && cfg.cancelRequested(); };
    bool abortedEarly = false;
    /* 软目标那一臂: 标签熵的平均 (写进报告 —— CE 的下界就是它, 见 Metrics::targetEntropy) */
    double softLabelEntropySum = 0.0;
    long long softLabelN = 0;
    const double t0 = nowSec();
    for (int i = 0; i < cfg.positions; i++) {
        if ((i & 127) == 0 && i > 0 && cancelled()) { abortedEarly = true; break; }
        Chess pos;
        makePosition(i, cfg, pos);
        const int color = pos.sideToMove;

        /*
           老师: 一次搜索拿到根分值 + 选点。
           `getScoreValid()` 是"这次搜索有没有分数可言"的官方判据 (没有合法走法时为
           false) —— 用它当闸门, 而不是"看返回值像不像默认 Step"。
           [2026-10] 软目标那一臂: 老师的标签换成**多深度一致性**的分布 (深度
           1..softDepths 各投一票)。注意它**仍然用同一个 ABAgent 类型与同一个棋盘口径**,
           只是标签从 one-hot 变成分布 —— 这样 A/B 的差别只有"标签软硬"这一项。
        */
        envAb = pos;
        RL::BCSample s;
        BC::SampleFail why = BC::SampleFail::None;
        bool sampled = false;
        /*
           [2026-12-24] **价值目标**: 老师那次 AB 搜索的根分值 (黑方视角) —— 零额外搜索。
           只有 `cfg.valueSupervision` 开着时才去取/才用 (默认关 ⇒ 一个字都不改)。
           取不到 (AB 说没有分 / MCTS 当老师那一路没有根分值) ⇒ hasValue=false 并计数。
        */
        double rootScore = std::numeric_limits<double>::quiet_NaN();
        if (mcts != nullptr) {
            /* ---- teacher = MCTS: 标签是根访问分布 (π ∝ N) ---- */
            envM = pos;
            mcts->clearTree();
            const Step best = mcts->findBestMove(color, cfg.teacherSims);
            std::vector<Step> mv;
            std::vector<float> pr;
            if (!best.valid || !mcts->rootVisitDistribution(mv, pr)) {
                out.teacherInvalid++;
                continue;
            }
            sampled = BC::sampleFrom(agent, pos, color, mv, pr, s, &why);
            if (sampled) { softLabelEntropySum += BC::targetEntropyOf(s); softLabelN++; }
        } else if (cfg.softTargets) {
            const int depths = (cfg.softDepths > 0) ? cfg.softDepths : cfg.teacherDepth;
            std::vector<float> weights;
            if (cfg.softLinearWeight) {
                weights.reserve((std::size_t)depths);
                for (int d = 1; d <= depths; d++) { weights.push_back((float)d); }
            }
            std::vector<Step> softMoves;
            std::vector<float> softProbs;
            if (!BC::softTargetFromAB(envAb, color, cfg.teacherDepth, depths,
                                      softMoves, softProbs, weights,
                                      /*rootScoreOut=*/&rootScore)) {
                out.teacherInvalid++;
                continue;
            }
            sampled = BC::sampleFrom(agent, pos, color, softMoves, softProbs, s, &why);
            if (sampled) { softLabelEntropySum += BC::targetEntropyOf(s); softLabelN++; }
        } else {
            const Step move = ab.getBestMove(color, cfg.teacherDepth);
            if (!ab.getScoreValid() || !move.valid) { out.teacherInvalid++; continue; }
            /* [2026-12-24] 顺手取根分值 (老师这次搜索本来就算出来了) */
            rootScore = (double)ab.getLastScore();
            sampled = BC::sampleFrom(agent, pos, color, move, s, &why);
        }
        if (!sampled) {
            if (why == BC::SampleFail::TeacherIllegal) { out.teacherIllegal++; }
            else if (why == BC::SampleFail::NoLegalMoves) { out.noLegalMoves++; }
            else { out.teacherInvalid++; }
            continue;
        }
        /*
           [2026-12-24] 把根分值换成**走子方视角**并归一化到 [−1,1] (SFT 阶段的 critic 监督)。
           视角换算不能省: 价值头吃 state (语义 = "当前走子方有多好"), 而 AB 的根分值是
           黑方视角 —— 不换会让一半样本反号, 且不报任何错。
           `cfg.valueSupervision == false` (默认) ⇒ 这一整块不执行。
        */
        if (cfg.valueSupervision && std::isfinite(rootScore)) {
            const double persp = (color == Stone::COLOR_BLACK) ? rootScore : -rootScore;
            double raw = persp / (double)cfg.valueScale;
            const double cl = std::max(-1.0, std::min(1.0, raw));
            s.valueTarget = (float)cl;
            s.hasValue = true;
            out.vSamples++;
            out.vAbsMean += std::fabs(cl);
        }
        uniq.insert(s.posHash);
        if (cfg.holdoutEvery > 0 && (i % cfg.holdoutEvery) == 0) {
            holdout.push_back(s);
        } else {
            trainSet.push_back(s);
        }
    }
    out.labelSec = nowSec() - t0;
    out.trainN = (int)trainSet.size();
    out.holdoutN = (int)holdout.size();
    out.uniquePositions = (unsigned long long)uniq.size();
    out.labelEntropy = (softLabelN > 0) ? (softLabelEntropySum / (double)softLabelN) : 0.0;
    out.softLabels = cfg.softTargets || (mcts != nullptr);   /* MCTS teacher 也是分布标签 */

    if (trainSet.empty() || holdout.empty()) {
        if (out.holdoutN == 0 && out.trainN > 0) {
            /*
               只给了训练集 (holdoutEvery=0) 也是合法的: 那就用训练集当"留出"来报读数,
               而不是报"可用样本不足" —— 读数会因此偏乐观, 这一点在报告里写明。
            */
            holdout = trainSet;
            out.holdoutN = out.trainN;
        } else {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "可用样本不足 (训练 %d / 留出 %d) —— 检查 positions / openingPlies",
                          out.trainN, out.holdoutN);
            out.error = buf;
            agent.chess = boardBefore;
            return false;
        }
    }

    {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[1] 标注完成: 训练 %d / 留出 %d 条, %.1f s (%.1f ms/局面)%s",
                      out.trainN, out.holdoutN, out.labelSec,
                      1000.0 * out.labelSec / (double)std::max(1, cfg.positions),
                      abortedEarly ? "  **打标签阶段被取消**" : "");
        if (!progress(std::string(buf), out)) { out.aborted = true; agent.chess = boardBefore; return true; }
        if (abortedEarly) {
            out.aborted = true;
            agent.chess = boardBefore;
            return true;
        }

        std::snprintf(buf, sizeof(buf),
                      "    不合格: 老师无有效着法 %d / 局面无合法着法 %d /"
                      " **老师着法不在合法集 %d** (最后一个 = 视角或索引算错)",
                      out.teacherInvalid, out.noLegalMoves, out.teacherIllegal);
        progress(std::string(buf), out);

        std::snprintf(buf, sizeof(buf),
                      "    局面去重: %llu 个互不相同的局面 / %d 个尝试过 label 的局面",
                      out.uniquePositions, cfg.positions);
        progress(std::string(buf), out);

        if (out.teacherIllegal > 0) {
            progress(std::string("    **警告**: 老师着法不在合法集里 —— 这些样本会被内核"
                                 "**丢弃** (目标落空时 L≡0 而 dL/dz = π ≠ 0: 一条没有信息"
                                 "却会改权重的样本), 读数的可信度下降"), out);
        }
    }

    if (cfg.maxPositions > 0 && (int)trainSet.size() > cfg.maxPositions) {
        trainSet.resize((std::size_t)cfg.maxPositions);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "    (冒烟: 训练集截断到 %d 条)", cfg.maxPositions);
        progress(std::string(buf), out);
    }

    /* ---- 2. 训练前的读数 ---- */
    BC::evaluate(agent, trainSet, out.trainBefore);
    BC::evaluate(agent, holdout, out.holdoutBefore);
    {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[2] 克隆前: 训练 top-1 %.2f%% P(老师) %.5f CE %.4f 熵 %.4f |"
                      " 留出 top-1 %.2f%% P(老师) %.5f CE %.4f 熵 %.4f",
                      out.trainBefore.top1Pct, out.trainBefore.pTeacher, out.trainBefore.ce,
                      out.trainBefore.entropy,
                      out.holdoutBefore.top1Pct, out.holdoutBefore.pTeacher, out.holdoutBefore.ce,
                      out.holdoutBefore.entropy);
        if (!progress(std::string(buf), out)) { out.aborted = true; agent.chess = boardBefore; return true; }
    }

    /* ---- 3. 训练 (只更新策略头) ---- */
    const double t1 = nowSec();
    std::mt19937 rng(cfg.seed ^ 0x5bd1e995u);
    double lastBatchCe = 0.0;
    for (int ep = 0; ep < cfg.epochs; ep++) {
        std::shuffle(trainSet.begin(), trainSet.end(), rng);
        int batches = 0;
        bool abortThisEpoch = false;
        std::vector<RL::BCSample> chunk;
        chunk.reserve((std::size_t)std::max(1, cfg.batch));
        for (std::size_t i = 0; i < trainSet.size(); i++) {
            chunk.push_back(trainSet[i]);
            if ((int)chunk.size() < cfg.batch && i + 1 < trainSet.size()) { continue; }
            /*
               每个批边界查一次取消 —— 界面上的取消来自"关窗"(析构里置标志再 join),
               而打标签那一段最长可以到分钟级, 只按 epoch 检查的话关窗要等到这一轮跑完。
            */
            if (cancelled()) { abortThisEpoch = true; break; }
            const BC::UpdateStat st = BC::update(agent, chunk, cfg.lr);
            if (std::isfinite(st.ce)) { lastBatchCe = (double)st.ce; out.updates++; }
            out.samplesUsed += st.used;
            out.targetMissed += st.targetMiss;
            chunk.clear();
            batches++;
        }
        if (abortThisEpoch) {
            out.aborted = true;
            out.trainSec = nowSec() - t1;
            agent.chess = boardBefore;
            return true;
        }
        if (cfg.reportEvery > 0
            && ((ep + 1) % cfg.reportEvery == 0 || ep + 1 == cfg.epochs)) {
            BC::evaluate(agent, trainSet, out.trainAfter);
            BC::evaluate(agent, holdout, out.holdoutAfter);
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "[3] epoch %d/%d: %d 个批 (累计 %lld 次更新 / %lld 条样本),"
                          " 最近一批 CE %.4f | top-1 训练 %5.2f%% / 留出 %5.2f%% |"
                          " CE 训练 %.4f / 留出 %.4f",
                          ep + 1, cfg.epochs, batches, out.updates, out.samplesUsed, lastBatchCe,
                          out.trainAfter.top1Pct, out.holdoutAfter.top1Pct,
                          out.trainAfter.ce, out.holdoutAfter.ce);
            if (!progress(std::string(buf), out)) {
                out.aborted = true;
                out.trainSec = nowSec() - t1;
                agent.chess = boardBefore;
                return true;
            }
        }
    }
    out.trainSec = nowSec() - t1;

    /*
       ================================================================
       [2026-12-24] **critic 监督** (SFT 阶段的第三步; 默认 `valueSupervision=false` 时整段不执行)

       为什么在 SFT 阶段做: 做完 SFT 的策略必然带一个"从没被训过的" critic, 而真 PPO 的
       优势是 `GAE(V_critic)` —— critic 与搜索 Q 的秩相关只有 0.176~0.224 (既有读数)。
       这里用**老师那次搜索的根分值**当目标 (零额外搜索), 用 `valueGrad` /
       `valueApplyGradients` 单独训 critic ⇒ **actor 一字节不动** (与 BC 只动策略头那条
       承诺对称, 两边的 Mse/CE 读数都要各报各的)。
       `valueEpochs = 0` ⇒ 用 `epochs`。
       ================================================================
    */
    if constexpr (HasPpoMember<AgentT>::value) {
    if (cfg.valueSupervision && out.vSamples > 0) {
        const int vEpochs = (cfg.valueEpochs > 0) ? cfg.valueEpochs : cfg.epochs;
        const int vBatch = std::max(1, cfg.valueBatch);
        /* 参与训练的样本下标 (只有带价值目标的那些) */
        std::vector<std::size_t> vt;
        for (std::size_t i = 0; i < trainSet.size(); i++) {
            if (trainSet[i].hasValue) { vt.push_back(i); }
        }
        std::vector<std::size_t> vh;
        for (std::size_t i = 0; i < holdout.size(); i++) {
            if (holdout[i].hasValue) { vh.push_back(i); }
        }
        auto mseOf = [&](const std::vector<RL::BCSample> &set,
                         const std::vector<std::size_t> &idx) -> double {
            if (idx.empty()) { return -1.0; }
            double acc = 0.0;
            for (std::size_t k = 0; k < idx.size(); k++) {
                const RL::BCSample &s = set[idx[k]];
                const double v = (double)agent.ppo.value(s.state);
                const double e = v - (double)s.valueTarget;
                acc += e * e;
            }
            return acc / (double)idx.size();
        };
        out.vMseTrainBefore = mseOf(trainSet, vt);
        out.vMseHoldBefore = mseOf(holdout, vh);
        {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "[3b] critic 监督: %lld 条样本 (训练 %zu / 留出 %zu), |t| 均值 %.4f,"
                          " 训前 MSE 训练 %.4f / 留出 %.4f  (lr=%.4f, epochs=%d, batch=%d)",
                          out.vSamples, vt.size(), vh.size(),
                          (out.vSamples > 0) ? (out.vAbsMean / (double)out.vSamples) : 0.0,
                          out.vMseTrainBefore, out.vMseHoldBefore,
                          (double)cfg.valueLr, vEpochs, vBatch);
            if (!progress(std::string(buf), out)) {
                out.aborted = true; agent.chess = boardBefore; return true;
            }
        }
        std::mt19937 vrng(cfg.seed ^ 0x9e3779b9u);
        for (int ep = 0; ep < vEpochs && !vt.empty(); ep++) {
            std::shuffle(vt.begin(), vt.end(), vrng);
            int inBatch = 0;
            for (std::size_t k = 0; k < vt.size(); k++) {
                if (cancelled()) { out.aborted = true; agent.chess = boardBefore; return true; }
                const RL::BCSample &s = trainSet[vt[k]];
                agent.ppo.valueGrad(s.state, s.valueTarget);
                if (++inBatch >= vBatch) {
                    agent.ppo.valueApplyGradients(cfg.valueLr);
                    out.vUpdates++;
                    inBatch = 0;
                }
            }
            if (inBatch > 0) { agent.ppo.valueApplyGradients(cfg.valueLr); out.vUpdates++; }
        }
        out.vMseTrainAfter = mseOf(trainSet, vt);
        out.vMseHoldAfter = mseOf(holdout, vh);
        {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "[3b] critic 监督完成: 更新 %lld 次, MSE 训练 %.4f -> %.4f |"
                          " 留出 %.4f -> %.4f",
                          out.vUpdates, out.vMseTrainBefore, out.vMseTrainAfter,
                          out.vMseHoldBefore, out.vMseHoldAfter);
            progress(std::string(buf), out);
        }
    }
    }  /* end if constexpr (HasPpoMember<AgentT>::value) */

    agent.chess = boardBefore;      /* 还原棋盘引用 (见文件头) */
    return true;
}

/* ============================================================
 *  报告排版 (命令行与界面共用同一套措辞)
 * ============================================================ */

/* 跑之前那一屏 (说明这一次在什么口径下跑) */
inline std::string formatHeader(const Config &cfg, const char *agentLabel,
                                const char *backboneDesc, const char *modeDesc)
{
    char buf[1024];
    /* 老师那一栏: AB 深度 / MCTS 模拟次数 (两者互斥, 见 Config::teacherSims) */
    char teacher[96];
    char label[160];
    if (cfg.teacherSims > 0) {
        std::snprintf(teacher, sizeof(teacher), "MCTS %d 次模拟 (根访问分布 π ∝ N)",
                      cfg.teacherSims);
        std::snprintf(label, sizeof(label),
                      "**软目标 (MCTS 根访问分布)**: 只含 visits > 0 的孩子, 已归一");
    } else {
        std::snprintf(teacher, sizeof(teacher), "Alpha-Beta 深度 %d", cfg.teacherDepth);
        std::snprintf(label, sizeof(label), "%s",
                      cfg.softTargets
                          ? "**软目标 (多深度一致性)**: 深度 1..N 各投一票, 票数占比 = 分布"
                          : "one-hot (老师那一手)");
    }
    std::snprintf(buf, sizeof(buf),
                  "=== 行为克隆 (BC): 老师 = %s ===\n"
                  "agent    : %s (%s)\n"
                  "口径     : %s\n"
                  "标签     : %s\n"
                  "样本     : %d 个局面 (随机开局 %d 手, seed=%u)\n"
                  "训练     : batch=%d, epochs=%d, lr=%.4f (只更新策略头)\n",
                  teacher, agentLabel, backboneDesc, modeDesc, label,
                  cfg.positions, cfg.openingPlies, cfg.seed,
                  cfg.batch, cfg.epochs, (double)cfg.lr);
    return std::string(buf);
}

/*
 * 跑完之后的报告。`totalSec` = 整段耗时 (含建网), 由调用方给。
 * 最后那三条"怎么读这份报告"是刻意写死在报告里的 —— prior top-1 是 BC 的**训练
 * 目标本身**, 不写清楚就会被当成棋力证据 (chinesechess/docs/training_optimization.md §7.10)。
 */
inline std::string formatReport(const Config &cfg, const Result &r,
                                const char *agentLabel, const char *backboneDesc,
                                const char *caliperLines, double totalSec)
{
    char buf[4096];
    const double trainCeDrop = (r.trainAfter.ce > 0.0) ? r.trainBefore.ce / r.trainAfter.ce : 0.0;
    const double holdCeDrop = (r.holdoutAfter.ce > 0.0) ? r.holdoutBefore.ce / r.holdoutAfter.ce : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "%s\n"
                  "[4] 克隆后 (训练 %.1f s, %lld 次 actor 更新):\n"
                  "    训练   n=%-6d prior top-1 %6.2f%%   P(老师着法) %.5f   CE %.4f   策略熵 %.4f\n"
                  "    留出   n=%-6d prior top-1 %6.2f%%   P(老师着法) %.5f   CE %.4f   策略熵 %.4f\n"
                  "    CE 下降: 训练 %.4f -> %.4f (%.2fx), 留出 %.4f -> %.4f (%.2fx)\n"
                  "    标签: %s (平均 H(t): 训练 %.4f / 留出 %.4f; **CE 的下界就是它**, 软目标不可能降到 0)\n"
                  "    train/留出 CE 差 = %.3f nats (>1 说明已经在过拟合, 该加数据而不是加步数)\n"
                  "    KL 口径 (CE − H(t), 软/one-hot **唯一可比**的那一列): 训练 %.4f -> %.4f, 留出 %.4f -> %.4f"
                  "  (train/留出 KL 差 = %.3f)\n"
                  "%s"
                  "\n[7] 怎么读这份报告 (三条边界):\n"
                  "    * prior top-1 是 **BC 的训练目标本身** —— 它高只说明「克隆成功了」;\n"
                  "      这个数上升之后, 「与 AB 的一致率」就不再是独立的棋力证据 (参照要换成更深的 AB);\n"
                  "    * 上限就是老师: 模仿 AB 深度 %d, 不可能越过它;\n"
                  "    * 棋力只有锚点对局能回答 (bench_anchor / bench_policy_agreement), 本工具不测棋力。\n"
                  "总耗时 %.1f s\n",
                  (r.aborted ? "**本次被中止 (用户取消): 上面的读数是中止那一刻的**\n" : ""),
                  r.trainSec, r.updates,
                  r.trainAfter.n, r.trainAfter.top1Pct, r.trainAfter.pTeacher,
                  r.trainAfter.ce, r.trainAfter.entropy,
                  r.holdoutAfter.n, r.holdoutAfter.top1Pct, r.holdoutAfter.pTeacher,
                  r.holdoutAfter.ce, r.holdoutAfter.entropy,
                  r.trainBefore.ce, r.trainAfter.ce, trainCeDrop,
                  r.holdoutBefore.ce, r.holdoutAfter.ce, holdCeDrop,
                  (cfg.teacherSims > 0)
                      ? "软目标 (MCTS 根访问分布)"
                      : (r.softLabels ? "软目标 (多深度一致性)" : "one-hot"),
                  r.trainAfter.targetEntropy,
                  r.holdoutAfter.targetEntropy,
                  r.holdoutAfter.ce - r.trainAfter.ce,
                  r.trainBefore.ce - r.trainBefore.targetEntropy,
                  r.trainAfter.ce - r.trainAfter.targetEntropy,
                  r.holdoutBefore.ce - r.holdoutBefore.targetEntropy,
                  r.holdoutAfter.ce - r.holdoutAfter.targetEntropy,
                  (r.holdoutAfter.ce - r.holdoutAfter.targetEntropy)
                      - (r.trainAfter.ce - r.trainAfter.targetEntropy),
                  (caliperLines != nullptr) ? caliperLines : "",
                  cfg.teacherDepth, totalSec);
    (void)agentLabel;
    (void)backboneDesc;
    return std::string(buf);
}

/* ============================================================
 *  口径自检 (PPO 有内核级计数器; SAC 三支只有"更新了哪一路")
 * ============================================================ */
inline std::string caliperFor(PPOMCTSAgent &ag, const Result &r)
{
    char buf[1200];
    std::snprintf(buf, sizeof(buf),
                  "\n[5] 口径自检 (PPO): BC 样本 %lld, 其中走合法列口径 %lld, actor 更新 %lld 次\n"
                  "    参与更新的样本 %lld 条; **目标落空 (不在合法集里) 被丢弃 %lld 条**%s\n"
                  "    critic 是否被 BC 动过: 否 (BC 路径整段不含 critic 前向/反向, 见 rl/ppo.cpp)\n"
                  "    lastLoss (critic 的 MSE) 是否被 BC 写过: 否 (BC 只写 lastActorLoss = 批平均 CE)\n"
                  /*
                     [2026-10] 两条新读数:
                       * 梯度裁剪口径 —— 老口径 `clipGrad` 的真实语义是"逐张量梯度归一化到
                         单位长度"(不是裁剪), 而 RMSProp 的逐坐标归一会把任何整张量的等比
                         缩放抵消掉 ⇒ 三种模式在实用尺度上是同一条轨迹 (见 rl/optimize.h);
                       * 最近一批的 actor 梯度范数 —— 以前没有这个数, 而"关掉裁剪之后学习率
                         要不要跟"只能靠它判断。
                  */
                  "    梯度裁剪: %s | 最近一批 actor 梯度范数: %.6g\n"
                  "    MoE 批边界: finalizeMoeBatch() 已在每个批之前调用 "
                  "(BC 期间也走无辅助损失偏置回路; 见 src/bcagent.hpp)\n",
                  ag.ppo.bcSamples, ag.ppo.bcSparseSteps, ag.ppo.bcSteps,
                  r.samplesUsed, r.targetMissed,
                  (r.targetMissed > 0) ? "  <-- 造样本那一层的视角/索引算错了" : "",
                  RL::gradClipModeName(ag.ppo.gradClipMode), ag.ppo.actorGradNorm);
    return std::string(buf);
}

template <class SACLike>
std::string caliperFor(SACLike &ag, const Result &r)
{
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "\n[5] 口径自检 (SAC): 骨干口径 = %s\n"
                  "    只更新策略路径: %s\n"
                  "    参与更新的样本 %lld 条 (共 %lld 个批); **目标落空被丢弃 %lld 条**%s\n",
                  ag.sharedTrunk() ? "共享骨干+三头 (TrunkMode::Shared)"
                                   : "独立网络 (TrunkMode::Separate)",
                  ag.sharedTrunk() ? "trunk + actorHead (Q 头权重一个字节不动, 但共享骨干的表示会变)"
                                   : "actor (q1/q2 一个字节不动)",
                  r.samplesUsed, r.updates, r.targetMissed,
                  (r.targetMissed > 0) ? "  <-- 造样本那一层的视角/索引算错了" : "");
    return std::string(buf);
}

/*
 * ============================================================
 *  [2026-10] Q 类 agent 的口径自检 (DQN+AB / DQN+MCTS)
 * ============================================================
 *  为什么必须各写一份 (而不是复用 SAC 那个模板): 那一段会打印"只更新策略路径 /
 *  共享骨干"这类话 —— 对 Q agent **一句都不成立** (它们没有策略头, BC 改的必然是
 *  **主干 + 那个 Q/优势头**)。报告不许撒谎, 所以这里把真话说全:
 *    * 改了什么: DQNAB = 主干 (MoE/Square-Tanh) + A 头; DQNMCTS = trunk + qHead;
 *    * **没改什么**: DQNAB 的 V 头 (逐批校验和验过, 见 src/bcdqnagent.hpp);
 *      DQNMCTS 的 q2 头 / 目标网;
 *    * 边界: 监督的是 "Q 隐含的合法列先验", 不是真实决策策略 (根搜索值 / PUCT),
 *      而且 CE 的绝对值与 PPO/SAC 的 BC **不可比** (logits 是值头, 量纲不同)。
 */
inline std::string caliperFor(DQNABAgent &ag, const Result &r)
{
    char buf[1600];
    std::snprintf(buf, sizeof(buf),
                  "\n[5] 口径自检 (DQN+AB, dueling 双头): π = 合法列上 softmax(Q / T), T = %.1f\n"
                  "    监督对象: **Q 隐含的合法列先验** —— 不是 agent 的真实决策策略\n"
                  "              (DQNAB 决策走根搜索值 softmax(v_a/T); 本口径只看根节点 Q 的排序)\n"
                  "    BC 必然改主干 (m_trunk: 稀疏MoE + Tanh) 与 A 头 (m_aHead);"
                  " **V 头 (m_vHead) 一个字节不动**\n"
                  "      —— 依据 Q_i = V + A_i − mean_legal(A) 且 Σ(π−t)=0 ⇒ dL/dV ≡ 0;\n"
                  "         本工具每批首尾各取一次 V 头权重校验和, 不一致**当场 abort** (见 src/bcdqnagent.hpp)\n"
                  "    目标网 (m_trunkT/m_vHeadT/m_aHeadT) 与回放池: 一个字节不动\n"
                  "    MoE 负载均衡辅助损失: **刻意不加** (加了就不是纯 CE 梯度了; 代价 = BC 期间路由无均衡回路)\n"
                  "    参与更新的样本 %lld 条 (共 %lld 个批); **目标落空被丢弃 %lld 条**%s\n"
                  "    V 头校验通过 %lld 个批; Σπ(合法列) != 1 的样本 %lld 条 (必须是 0)\n"
                  "    本口径读过的样本 (evaluate + update 累计): %lld\n"
                  "    广度: hidden=%d, expert(tokDim)=%d, 骨干=%s, 值门控%s\n"
                  "    ⚠ CE 的绝对值与 PPO/SAC 的 BC **不可比** (这里的 logits 是值头, 量纲由 TD loss 定);\n"
                  "       成立的只有「同 teacher / 同数据 / 同 seed 下换宽度」的相对比较\n",
                  BC::DQN_BC_TEMP, r.samplesUsed, r.updates, r.targetMissed,
                  (r.targetMissed > 0) ? "  <-- 造样本那一层的视角/索引算错了" : "",
                  BC::Dqn::vHeadGuarded, BC::Dqn::piMassWarn, BC::Dqn::samples,
                  ag.hiddenDim, ag.expertHidden,
                  DQNABAgent::MOE_EXPERT_SEQ ? "稀疏MoE(序列Transformer专家)" : "稀疏MoE(TB专家)",
                  ag.valueGateEnabled ? "开 (只作用于 learnBatch, 本路径不经过)" : "关");
    return std::string(buf);
}

inline std::string caliperFor(DQNMCTSMOETbAgent &ag, const Result &r)
{
    char buf[1600];
    std::snprintf(buf, sizeof(buf),
                  "\n[5] 口径自检 (DQN+MCTS, PUCT): π = 合法**槽位**上 softmax(Q / T), T = %.1f\n"
                  "    监督对象: **Q 隐含的合法列先验** —— 不是 agent 的真实决策策略 (真实决策走 PUCT + priors)\n"
                  "    BC 必然改 trunk (稀疏MoE + Tanh) 与 qHead (Q 头); q2 头 / 目标网 / 回放池一个字节不动\n"
                  "      ⚠ qNet 是 trunk+qHead 的**视图**: 对它再调一次 RMSProp 等于学习率翻倍, 本路径一次都不调\n"
                  "    MoE 负载均衡辅助损失: **刻意不加** (加了就不是纯 CE 梯度了; 代价 = BC 期间路由无均衡回路)\n"
                  "    参与更新的样本 %lld 条 (共 %lld 个批); **目标落空被丢弃 %lld 条**%s\n"
                  "    Σπ(合法槽位) != 1 的样本 %lld 条 (必须是 0)\n"
                  "    本口径读过的样本 (evaluate + update 累计): %lld\n"
                  "    动作空间: %d 个**哈希槽** (有别名) ⇒ top-1/CE 的分母是**槽位数**, 不是着法数;\n"
                  "              别名槽在 π 里只算一次 (整段运行累计并掉 %lld 次; 这一项不是错误)\n"
                  "    广度: hidden=%d, expert(tokDim)=%d, 骨干=%s, twinCritic=%s\n"
                  "    ⚠ CE 的绝对值与 PPO/SAC 的 BC **不可比** (这里的 logits 是值头, 量纲由 TD loss 定);\n"
                  "       成立的只有「同 teacher / 同数据 / 同 seed 下换宽度」的相对比较\n",
                  BC::DQN_BC_TEMP, r.samplesUsed, r.updates, r.targetMissed,
                  (r.targetMissed > 0) ? "  <-- 造样本那一层的视角/索引算错了" : "",
                  BC::Dqn::piMassWarn, BC::Dqn::samples,
                  DQNMCTSMOETbAgent::ACTION_DIM, BC::Dqn::aliasDropped,
                  ag.hiddenDim, ag.expertHidden, ag.backboneName(),
                  ag.twinCritic ? "开" : "关");
    return std::string(buf);
}

} // namespace BCRun

#endif // BCRUN_HPP
