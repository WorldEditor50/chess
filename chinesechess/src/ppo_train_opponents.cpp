/*
 * ppo_train_opponents.cpp — 混合对手训练池的**构造**（2026-10 第四轮）
 * ============================================================================
 *
 * 为什么这一段单独一个 TU（而不是写在 ppomcts_agent.cpp 里）：
 *   构造对手池需要 `MCTS` 与 `ABAgent` 两个类（它们的构造函数与 `findBestMove`
 *   定义在 mcts.cpp / abagent.cpp 里）。把它们拖进 ppomcts_agent.cpp，会让
 *   **15 个**已经链接了该文件的目标（train_ppo / bench_ppo_* / test_diag /
 *   test_sacaz_aligned …）突然都需要再加两个 .cpp —— 而其中大多数根本不用这个功能。
 *   放到独立 TU 之后：**只有真正打开混合对手的目标**才需要加这三个文件
 *   （CHESS_CORE 与 train_ppo / test_mixed_opponents），其余一行都不用改。
 *
 * 用户口径（原文）："实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
 * 其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"。
 * 语义、两条边界（对手的手不进样本 / 每局换先手）与默认行为见
 * `src/ppomcts_agent.h` 的"训练对手池"一节；这里是它的落地。
 *
 * ⚠ 一个实现上的细节：`trainSelfPlay` 里**只通过虚函数** `AgentBase::getBestMove`
 *   驱动对手（不 static_cast 到 MCTS）—— 否则 ppomcts_agent.cpp 又会重新引用
 *   `MCTS::findBestMove` 这个符号，把 15 个目标的链接问题带回来。
 *   于是"对手的模拟预算"由这里的 `BudgetMcts` 子类实现：它是 MCTS 的一个薄壳，
 *   把 `getBestMove` 覆写成 `findBestMove(color, budget)`。
 */
#include "ppomcts_agent.h"

#include "abagent.h"
#include "mcts.h"
#include "rl/mixed_opponents.hpp"   /* [2026-10 第六轮] PFSP 重排 (与对局侧同一份实现) */

namespace {

/*
   带预算的 MCTS 对手。
   为什么需要它: `MCTS::getBestMove(color)` 写死了 800 次迭代（= 界面 MCTS agent 的
   预算），而 `findBestMove(color, iterations)` 是**非虚**的成员 —— 在 ppomcts_agent.cpp
   里直接调它就会产生对 mcts.cpp 的符号依赖。这个薄壳把预算做成虚函数路径上的东西，
   于是"混合对手"这条链路只需要**一个** TU 知道 MCTS 的存在。
*/
class BudgetMcts : public MCTS
{
public:
    BudgetMcts(Chess &env, int iterations)
        : MCTS(env, 1.414), iters(iterations > 0 ? iterations : 800) {}
    Step getBestMove(int color) override { return findBestMove(color, iters); }
    std::string getName() const override
    {
        return std::string("MCTS(") + std::to_string(iters) + ")";
    }
private:
    int iters;
};

}  // namespace

void PPOMCTSAgent::enableMixedOpponentTraining(float mctsShare, int mctsIterations,
                                               int abMaxDepth, int abMinDepth)
{
    /*
       与用户口径逐条对齐（见头文件那一节）：
         * MCTS 拿到 `mctsShare`（默认 0.5）；
         * 剩下的 `1 - mctsShare` **平分**给深度 1..abMaxDepth 的 AB（默认 4 档 ⇒ 各 0.125）；
         * 采样用 `RL::Random`（在 trainSelfPlay 里），同一 seed 下对手序列可复现。
       参数越界时**纠正到合法区间并写进读数**，而不是静默换一种分布训练 ——
       "以为在用 50/12.5x4，其实全抽到 MCTS" 这种偏差在损失曲线上完全看不出来。
    */
    if (mctsShare < 0.0f) { mctsShare = 0.0f; }
    if (mctsShare > 1.0f) { mctsShare = 1.0f; }
    if (abMaxDepth < 0) { abMaxDepth = 0; }
    /*
       [2026-12-19 §T11] `abMinDepth`（默认 1）: 只建深度 `abMinDepth..abMaxDepth` 的档。
       用途: "对手池只放最强那一档"（abMin=abMax=4）—— §7.4 的读数显示混入弱对手会把
       策略拉向吃弱对手。份额仍是 `(1 − mctsShare) / 档位数`。
       ⚠ 越界同样**纠正到合法区间**（min<1 ⇒ 1; min>max ⇒ max），与上面几条同一条纪律。
    */
    if (abMinDepth < 1) { abMinDepth = 1; }
    if (abMaxDepth < 1) {
        abMinDepth = 1;               /* 没有 AB 档 (abMaxDepth=0) ⇒ 下界保持在 1, nAb=0 */
    } else if (abMinDepth > abMaxDepth) {
        abMinDepth = abMaxDepth;
    }
    m_mctsShare = mctsShare;
    m_mctsIterations = (mctsIterations > 0) ? mctsIterations : 800;

    m_opponents.clear();
    m_oppGames = 0;
    if (mctsShare > 0.0f) {
        TrainOpponent o;
        o.name = std::string("MCTS(") + std::to_string(m_mctsIterations) + ")";
        o.weight = mctsShare;
        o.abDepth = 0;
        o.agent = std::make_shared<BudgetMcts>(chess, m_mctsIterations);
        m_opponents.push_back(o);
    }
    const int nAb = (abMaxDepth >= abMinDepth && abMaxDepth >= 1)
                        ? (abMaxDepth - abMinDepth + 1) : 0;
    const float abW = (nAb > 0) ? (1.0f - mctsShare) / (float)nAb : 0.0f;
    for (int d = abMinDepth; d <= abMaxDepth; d++) {
        /*
           **权重为 0 的档位不建** (mctsShare=1 时 AB 的权重全是 0): 采样上它们永远不会
           被抽到, 但留在池子里会让读数变成"5 个对手 (其中 4 个权重 0)" —— 而读数是给人
           看的, 它必须与"实际会被抽到的对手"一一对应。也省下 4 个 ABAgent 实例。
        */
        if (abW <= 0.0f) { break; }
        TrainOpponent o;
        o.name = std::string("AB-L") + std::to_string(d);
        o.weight = abW;
        o.abDepth = d;
        o.agent = std::make_shared<ABAgent>(chess, d);
        m_opponents.push_back(o);
    }
    /*
       权重归一（浮点上界）—— 采样是按累积权重取的，和不等于 1 会让"最后一个对手"
       多吃一点（差多少吃多少）。这里显式归一，让"权重"与"概率"永远是一回事。
    */
    float sum = 0.0f;
    for (std::size_t i = 0; i < m_opponents.size(); i++) { sum += m_opponents[i].weight; }
    if (sum > 0.0f) {
        for (std::size_t i = 0; i < m_opponents.size(); i++) { m_opponents[i].weight /= sum; }
    }
    m_mixedOpponents = !m_opponents.empty();
    /* [2026-12-20 R7] 记住"配置口径"的权重（PFSP 之后 `weight` 会被重排） */
    for (std::size_t i = 0; i < m_opponents.size(); i++) {
        m_opponents[i].initialWeight = m_opponents[i].weight;
    }
}

void PPOMCTSAgent::disableMixedOpponentTraining()
{
    m_opponents.clear();
    m_mixedOpponents = false;
    m_oppGames = 0;
}

/* ================================================================
 *  [2026-10 第七轮] 冻结快照对手
 * ================================================================
 *  住在**本 TU** 而不是 ppomcts_agent.cpp 的理由: 它只动池子的成员 (与
 *  `enableMixedOpponentTraining` 同一件事), 不引入任何新符号 ⇒ 不会把那些
 *  不链接本文件的 20+ 个目标拖下水 (踩过这个坑, 见 ppomcts_agent.cpp 的同名注释)。
 */
void PPOMCTSAgent::addFrozenSnapshotOpponent(const std::string &name, float weight,
                                             const std::shared_ptr<AgentBase> &agent,
                                             int abDepth)
{
    if (!agent) { return; }
    float w = (weight > 0.0f) ? weight : 0.2f;
    TrainOpponent o;
    o.name = name;
    o.weight = w;
    o.initialWeight = w;   /* [2026-12-20 R7] 配置口径 */
    /* -2 = 冻结快照 (见 rl/mixed_opponents.hpp 的三值约定: 0=锚点, >0=AB, -2=快照) */
    o.abDepth = (abDepth == 0) ? -2 : abDepth;
    o.agent = agent;
    m_opponents.push_back(o);

    /* 归一化: 与 enableMixedOpponentTraining 同一条纪律 ("权重"与"概率"是一回事)。
       [2026-12-20 R7] **两列各自归一** —— 当前份额与配置口径各自都是一个概率分布,
       混用一个和会把"新加的一档把谁挤小了"算错。 */
    float sum = 0.0f, sumInit = 0.0f;
    for (std::size_t i = 0; i < m_opponents.size(); i++) {
        sum += m_opponents[i].weight;
        sumInit += m_opponents[i].initialWeight;
    }
    if (sum > 0.0f) {
        for (std::size_t i = 0; i < m_opponents.size(); i++) { m_opponents[i].weight /= sum; }
    }
    if (sumInit > 0.0f) {
        for (std::size_t i = 0; i < m_opponents.size(); i++) {
            m_opponents[i].initialWeight /= sumInit;
        }
    }
    m_mixedOpponents = !m_opponents.empty();
    /* 打开 PFSP 时立刻按新池子重排一次: 否则新加的这一档要等下一次边界才拿到权重 */
    if (pfspEnabled) { refreshOpponentWeightsPfsp(); }
}

int PPOMCTSAgent::frozenSnapshotOpponentCount() const
{
    int n = 0;
    for (std::size_t i = 0; i < m_opponents.size(); i++) {
        if (m_opponents[i].abDepth == -2) { n++; }
    }
    return n;
}

std::vector<PPOMCTSAgent::OpponentUse> PPOMCTSAgent::trainOpponentUsage() const
{
    std::vector<OpponentUse> out;
    out.reserve(m_opponents.size());
    for (std::size_t i = 0; i < m_opponents.size(); i++) {
        OpponentUse u;
        u.name = m_opponents[i].name;
        u.weight = m_opponents[i].weight;
        /* [2026-12-20 R7] 配置口径那一列（PFSP 重排之前） */
        u.initialWeight = (m_opponents[i].initialWeight > 0.0f)
                              ? m_opponents[i].initialWeight
                              : m_opponents[i].weight;
        u.games = m_opponents[i].games;
        u.plies = m_opponents[i].plies;
        u.unmatched = m_opponents[i].unmatched;
        /* [2026-10 第六轮] PFSP 的强度读数: 得分率必须在报告里看得见,
           否则"权重为什么变成这样"无法归因 (只能靠回看命令行参数)。 */
        u.score2 = m_opponents[i].score2;
        RL::MixedPool::StrengthStat st;
        st.games = m_opponents[i].games;
        st.score2 = m_opponents[i].score2;
        u.scoreRate = st.scoreRate();
        out.push_back(u);
    }
    return out;
}

/* ================================================================
 *  [2026-10 第六轮] 训练侧防漂移: PFSP 重排 + 三个 setter
 * ================================================================
 *  ⚠ 它们**不住在这个 TU**: `trainSelfPlay` (ppomcts_agent.cpp) 会调
 *  `refreshOpponentWeightsPfsp`, 而 `ppomcts_agent.cpp` 被 20+ 个目标直接链接
 *  (test_ppomcts / bench_ppo_* …), 那些目标**不**包含本文件 (本文件存在的理由是
 *  MCTS/ABAgent 的符号, 见顶部 §4)。把 PFSP 放在这里会让全部那些目标 LNK2019。
 *  它们的实现在 `ppomcts_agent.cpp` 的 `trainSelfPlay` 之后 —— 那边只依赖
 *  `rl/mixed_opponents.hpp` 这个纯头文件, 不引入任何新链接面。
 */
