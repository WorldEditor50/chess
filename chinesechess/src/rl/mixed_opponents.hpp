#ifndef RL_MIXED_OPPONENTS_HPP
#define RL_MIXED_OPPONENTS_HPP
/*
 * mixed_opponents.hpp — **混合对手池**的公共件（权重 / 采样 / 统计）
 * ============================================================================
 *
 * 用户口径（原文）："实现 mcts, abagent-1,2,3,4 混合对局, mcts 对局数量占 50%,
 * 其余 abagent 平分, 按照均匀分布采样选择 agent 对弈训练"，后续追加：
 * "增加 B 方混合 agent"。
 *
 * 同一个口径有两处使用者，**采样与权重必须完全一致**（否则"训练时的对手分布"与
 * "对局时的对手分布"会漂开，而两者的读数会被放在一起比较）：
 *   1. **训练**：`PPOMCTSAgent::trainSelfPlay` 的陪练（见 `ppo_train_opponents.cpp`
 *      与 `ppomcts_agent.h` 的"训练对手池"一节）—— 学习方 vs 抽中的陪练；
 *   2. **对局**：界面 A/B 下拉框里的 **`AGENT_MIXED_POOL`**（见 chessboard.cpp）——
 *      被选中的那一方**每局**从池子里抽一个真 agent 来下这一局。
 * 所以抽出来一个头文件：第二份拷贝出现时才抽文件，这是本工程的惯例。
 *
 * 三条由本文件**唯一定义**的东西：
 *   * **权重**：MCTS 拿 `mctsShare`（默认 0.5），剩下的**平分**给 AB 深度 1..abMaxDepth
 *     （默认 4 档 ⇒ 每档 0.125）；和为 1（归一化在 `defaultPool` 里做）。
 *   * **采样**：一次 `U(0,1)` 落在权重累积区间的那一段（`sampleIndex` 是**纯函数**，
 *     便于用直方图断言钉住"均匀分布"）。
 *   * **名字**：`"MCTS(800)"` / `"AB-L1"` … —— 报告与日志里必须能一眼看出抽到了谁。
 *
 * ⚠ 使用者的责任（本文件不碰随机数引擎）：**在同一颗 `RL::Random` 引擎上取 U(0,1)**，
 *   这样同一 seed 下对手序列可复现（本工程所有随机性的统一口径）。
 */
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace RL {
namespace MixedPool {

/* 池子的一项：名字 / 权重 / "怎么造出这一支"的标识 */
struct Entry
{
    std::string name;      /* "MCTS(800)" / "AB-L1" … */
    float weight = 0.0f;   /* 采样概率（`defaultPool` 归一化后和为 1） */
    /*
       `abDepth == 0` ⇒ 这一项是 MCTS（预算在 name 里写着，使用者自己知道怎么建）；
       `abDepth > 0` ⇒ ABAgent 的搜索深度。
       （用 int 而不是枚举：两处使用者的 agent 类不同 —— 训练侧建 `BudgetMcts`/`ABAgent`，
       对局侧建界面的 `AGENT_MCTS`/`AGENT_AB_L*`，所以这里只描述"是什么"。）
    */
    int abDepth = 0;
    int mctsSims = 0;      /* 仅 MCTS 项用（0 = 使用者的默认预算） */
};

/*
   默认池：MCTS 占 `mctsShare`，其余平分给深度 1..`abMaxDepth`。
   ⚠ **权重为 0 的档位不生成**（mctsShare=1 时没有 AB、mctsShare=0 时没有 MCTS）：
   留在池子里会让读数变成"5 个对手（其中 4 个权重 0）"，而读数必须与"实际会被抽到的
   对手"一一对应（与训练侧那条口径相同）。
*/
/*
   [2026-12-19 §T11] `abMinDepth`（默认 **1** ⇒ 与改动前逐位相同）：
   只把深度 `abMinDepth..abMaxDepth` 的档位放进池子。
   为什么需要: §7.4 的读数显示"混入深度 1..3 的弱对手"会把策略拉向吃弱对手
   （对 ab-3 从 31.2% 涨到 50~62.5%，对**教师** ab-4 反而从 37.5% 掉到 6.2~12.5%）。
   要验证"对手池只放最强那一档"就必须能把 1..3 关掉 —— 原来 `--ab-max-depth=4`
   永远是 1..4 各 25%，改不了下界。
   ⚠ 份额仍是 `(1 − mctsShare) / 档位数`：`min=4,max=4` 时那唯一一档拿满 `1−mctsShare`。
*/
inline std::vector<Entry> defaultPool(float mctsShare = 0.5f, int abMaxDepth = 4,
                                      int mctsSims = 800, int abMinDepth = 1)
{
    if (mctsShare < 0.0f) { mctsShare = 0.0f; }
    if (mctsShare > 1.0f) { mctsShare = 1.0f; }
    if (abMaxDepth < 0) { abMaxDepth = 0; }
    if (abMinDepth < 1) { abMinDepth = 1; }
    if (abMaxDepth < 1) {
        abMinDepth = 1;        /* 没有 AB 档 ⇒ 下界留 1, abCount 会是 0 */
    } else if (abMinDepth > abMaxDepth) {
        abMinDepth = abMaxDepth;
    }

    std::vector<Entry> pool;
    if (mctsShare > 0.0f) {
        Entry e;
        e.name = std::string("MCTS") + (mctsSims > 0 ? ("(" + std::to_string(mctsSims) + ")")
                                                     : std::string());
        e.weight = mctsShare;
        e.abDepth = 0;
        e.mctsSims = mctsSims;
        pool.push_back(e);
    }
    const int abCount = (abMaxDepth >= abMinDepth && abMaxDepth >= 1)
                            ? (abMaxDepth - abMinDepth + 1) : 0;
    const float abW = (abCount > 0) ? (1.0f - mctsShare) / (float)abCount : 0.0f;
    for (int d = abMinDepth; d <= abMaxDepth && abW > 0.0f; d++) {
        Entry e;
        e.name = std::string("AB-L") + std::to_string(d);
        e.weight = abW;
        e.abDepth = d;
        pool.push_back(e);
    }
    /* 归一化：采样按累积权重取，和不等于 1 会让"最后一个对手"多吃一点 */
    float sum = 0.0f;
    for (std::size_t i = 0; i < pool.size(); i++) { sum += pool[i].weight; }
    if (sum > 0.0f) {
        for (std::size_t i = 0; i < pool.size(); i++) { pool[i].weight /= sum; }
    }
    return pool;
}

/*
   采样：`u ∈ [0,1)` 落在哪一段累积权重上。返回 -1 = 空池（使用者应回退到"不抽"）。
   刻意做成**纯函数**（不碰随机数引擎）：分布性质因此可以用"喂一批 u"直接断言，
   而两处使用者共用它 ⇒ 训练与对局的对手分布**同源**。
*/
inline int sampleIndex(const std::vector<Entry> &pool, float u)
{
    if (pool.empty()) { return -1; }
    float acc = 0.0f;
    for (std::size_t i = 0; i < pool.size(); i++) {
        acc += pool[i].weight;
        if (u <= acc || i + 1 == pool.size()) { return (int)i; }
    }
    return (int)pool.size() - 1;
}

/* "MCTS 0.500 + AB-L1 0.125 + …" —— 报告/日志里的一行说明 */
inline std::string describe(const std::vector<Entry> &pool)
{
    std::string s;
    for (std::size_t i = 0; i < pool.size(); i++) {
        if (i > 0) { s += " + "; }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s %.3f", pool[i].name.c_str(),
                      (double)pool[i].weight);
        s += buf;
    }
    return s;
}

/* ================================================================
 *  PFSP 重排（2026-10 第六轮：训练侧防漂移）
 * ================================================================
 *  问题：`defaultPool` 是**均匀/固定**的（MCTS 50% + AB 各 12.5%），
 *  而弱档（AB-L1/L2）在前几轮之后得分率就饱和到接近 1.0 —— 它们**永久占用**
 *  25% 的局数却不再提供任何信息，反而把样本推向"如何惩罚送子"这类不可迁移的局面。
 *
 *  PFSP（prioritized fictitious self-play）的取舍是：把局数花在**前沿**上，
 *  即"当前还没打赢的那一档"。同时必须留两条地板，否则会掉进相反的病：
 *    * **MCTS 强度地板**：锚点份额不允许低于 `mctsFloor`（默认 0.5）——
 *      没有强对手在池子里，学出来的只是"欺负弱手"的技巧；
 *    * **每档最小份额**：任何 AB 档不允许低于 `minShare`（默认 0.05）——
 *      否则一旦被打到 1.0 就再也不会被抽到，从此**永远看不到**它是否已经变强
 *      （前沿会单边移动，且这是不可逆的）。
 *
 *  权重只由"学习方对该档的得分率"决定，**不碰随机数**、**不改采样** ——
 *  采样仍然是 `sampleIndex(pool, u)`，所以同一 seed 下对手序列依旧可复现
 *  （前提：重排发生在**同样的局数边界**上，见 pfspRefreshGames）。
 *
 *  ⚠ **重排只在 AB 档之间进行**：锚点（MCTS）的份额固定为 `max(基准权重, mctsFloor)`，
 *  不会因为"已经打赢 MCTS"而被调低。理由：锚点是**绝对强度参照**，不是陪练——
 *  它的份额被调低之后，"还打不打得过强手"这件事就再也没有读数了。
 *  要让锚点占比变小，改的是 `mctsShare`（池子的口径），不是 PFSP。
 *
 *  ⚠ 默认**关闭**（`PPOMCTSAgent::pfspEnabled = false`）：关着时训练侧一行都不执行，
 *  与"均匀分布采样"那条既有口径逐位相同。
 */

/* 某一档的强度统计（学习方视角的得分） */
struct StrengthStat
{
    int games = 0;     /* 已经和这一档下过多少局 */
    int score2 = 0;    /* 得分 ×2：胜 2 / 和 1 / 负 0（整数累加，避免浮点漂移） */

    /*
       拉普拉斯先验 (score+1)/(games+2)：**0 局时恰为 0.5**。
       没有它，一个还没抽到过的档位会被当成"得分率 0 = 最弱"顶到最大权重，
       于是重排的第一轮就把局数全压在它身上 —— 那是"没数据"被当成"弱证据"。
    */
    float scoreRate() const
    {
        const float g = (float)games;
        const float s = (float)score2 * 0.5f;
        return (s + 1.0f) / (g + 2.0f);
    }
};

/*
   `abDepth` 的三值约定（训练侧与对局侧共用）：
       0    ⇒ **锚点**：MCTS（它的份额固定为 `max(基准, mctsFloor)`，不参与重排）
     > 0    ⇒ ABAgent 的搜索深度（参与 PFSP 重排）
     = -2   ⇒ **冻结快照对手**（一个载入了历史权重的同构 agent）——它**参与重排**
              （已经打爆的旧版本会像别的弱档一样被压低，只保留 minShare 地板），
              但**不是锚点**：锚点回答的是"还打不打得过强手"，快照回答的是"有没有
              被过去的自己超过"。两者不能混成一个槽位。

   重排：返回与 `pool` 等长、和为 1 的权重。
     * 锚点取 `max(基准权重, mctsFloor)`；没有锚点时全部份额在其余档之间分配。
     * 其余各项的相对权重 = `(1 - p)^eta`（p = 该档得分率，eta 默认 2）：
       打不赢的档权重高（去前沿），已经打爆的档权重按幂次衰减。
     * 每档再抬到 `minShare` 的地板上（若地板之和大于剩余份额，按可行性等比压小）。
   边界：`pool` 为空返回空；`eta = 0` 退化成"其余档均匀"，只保留强度地板。
*/
inline std::vector<float> pfspWeights(const std::vector<Entry> &pool,
                                      const std::vector<StrengthStat> &stat,
                                      float eta = 2.0f,
                                      float mctsFloor = 0.5f,
                                      float minShare = 0.05f)
{
    std::vector<float> out(pool.size(), 0.0f);
    if (pool.empty()) { return out; }
    if (eta < 0.0f) { eta = 0.0f; }
    if (mctsFloor < 0.0f) { mctsFloor = 0.0f; }
    if (mctsFloor > 1.0f) { mctsFloor = 1.0f; }
    if (minShare < 0.0f) { minShare = 0.0f; }

    /* 1) 找锚点（**只认 abDepth == 0**；快照条目 abDepth = -2 不是锚点，见上面的约定） */
    int anchor = -1;
    for (std::size_t i = 0; i < pool.size(); i++) {
        if (pool[i].abDepth == 0) { anchor = (int)i; break; }
    }
    float anchorW = 0.0f;
    if (anchor >= 0) {
        anchorW = (pool[(std::size_t)anchor].weight > mctsFloor)
                      ? pool[(std::size_t)anchor].weight
                      : mctsFloor;
        if (anchorW > 1.0f) { anchorW = 1.0f; }
    }

    /* 2) AB 的相对强度 */
    const std::size_t nAb = pool.size() - (anchor >= 0 ? 1u : 0u);
    if (nAb == 0) {
        if (anchor >= 0) { out[(std::size_t)anchor] = 1.0f; }
        return out;
    }
    std::vector<float> raw(pool.size(), 0.0f);
    float rawSum = 0.0f;
    for (std::size_t i = 0; i < pool.size(); i++) {
        if ((int)i == anchor) { continue; }
        const float p = (i < stat.size()) ? stat[i].scoreRate() : 0.5f;
        float r = 1.0f;
        if (eta > 0.0f) {
            const float edge = (p < 1.0f) ? (1.0f - p) : 0.0f;
            r = std::pow(edge, eta);
        }
        /* 打爆的档（p = 1 ⇒ r = 0）不能真给 0：地板在下面兜底，这里只防除零 */
        if (!(r > 0.0f)) { r = 1e-6f; }
        raw[i] = r;
        rawSum += r;
    }

    /* 3) 剩余份额 + 最小份额地板（地板之和不得超过剩余，否则等比压小） */
    float rest = 1.0f - anchorW;
    if (rest < 0.0f) { rest = 0.0f; }
    float ms = minShare;
    if (ms * (float)nAb > rest) { ms = rest / (float)nAb; }
    const float free = rest - ms * (float)nAb;

    for (std::size_t i = 0; i < pool.size(); i++) {
        if ((int)i == anchor) { continue; }
        const float share = (rawSum > 0.0f) ? (raw[i] / rawSum) : (1.0f / (float)nAb);
        out[i] = ms + free * share;
    }
    if (anchor >= 0) { out[(std::size_t)anchor] = anchorW; }

    /* 4) 归一（浮点上界；和为 1 让"权重"与"概率"永远是一回事） */
    float sum = 0.0f;
    for (std::size_t i = 0; i < out.size(); i++) { sum += out[i]; }
    if (sum > 0.0f) {
        for (std::size_t i = 0; i < out.size(); i++) { out[i] /= sum; }
    }
    return out;
}

/* 逐对手的计数（两处使用者各自的统计表都用它） */
struct Tally
{
    std::string name;
    float weight = 0.0f;
    int games = 0;
    int plies = 0;
};

/*
   `abDepth` -> **界面上的 AB 档位序号**（对局侧用; 训练侧直接用深度建 ABAgent, 不经此处）。

   ⚠ 这个函数存在的唯一原因是一次真实事故口径: 界面枚举里 AB 只有 **L1/L2/L3** 三档
   （深度 1/2/3）, **深度 4 就是下拉框里那一档"Alpha-Beta"**（AB_DEPTH=4）, 它**不是**
   `AGENT_AB_L3 + 1`。曾经对局侧写的是 `AGENT_AB_L1 + (abDepth - 1)`, 于是"AB-L4"落到
   枚举值 16 = **AGENT_SACAZ_MOE_MLP** —— 一个完全不同的 agent（SAC+AZ 稀疏 MoE）被当成
   "深度 4 的 AB"上场, 而报告里那一行仍写着 AB-L4, 甚至因为对方有"学习口径"奖励而
   打印出 SAC 的奖励数字: 看着正常、归因全错。所以映射必须**显式**列出来:
       返回 1..3 ⇒ 第 k 档 (AGENT_AB_L1 + k - 1)
       返回 0    ⇒ "主 Alpha-Beta 档" (深度 4)
       返回 -1   ⇒ 界面上**没有**这一档 (调用方必须报警, 不许静默取近似)
*/
inline int matchAbLevelOfDepth(int abDepth)
{
    switch (abDepth) {
    case 1: return 1;
    case 2: return 2;
    case 3: return 3;
    case 4: return 0;      /* 深度 4 == 主 Alpha-Beta 档 */
    default: return -1;    /* 5 及以上: 界面上没有对应档位 */
    }
}

} /* namespace MixedPool */
} /* namespace RL */

#endif // RL_MIXED_OPPONENTS_HPP
