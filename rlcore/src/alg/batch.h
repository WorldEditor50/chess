/*
 * ============================================================================
 *  rlcore/alg/batch.h - 从样本聚成批 (稠密合法掩码 + 稀疏目标摊开)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §2.1/§3（A1）。
 *
 *  批 = "算法 update 一次要看到的一小组样本"。本类只做**搬运与摊开**，不做任何
 *  数值算法（数值全在 `loss::` / `layers::` / `linalg::` / `optim::`）:
 *    * 观测: `states()` (B, inDim)、`nextStates()` (B, inDim)（后者给 A2 的
 *      bootstrapping）；
 *    * 合法掩码: `masks()` (B, actionDim)，严格 0.0f / 1.0f；
 *    * **下一个局面的合法掩码**: `nextMasks()` (B, actionDim)，严格 0.0f / 1.0f ——
 *      A2 的 TD 目标里 `max_a' Q(s',a')` 只能在它上面取（样本没给 `nextLegal` 时
 *      按该行的 `masks()` 填，条数记进 `BatchStats::nextMaskless`）；
 *    * 目标: `targets()` (B, actionDim)，把样本的**稀疏目标**摊成稠密行；
 *    * 行为读数: action / logp / value / reward / nextValue / done / truncated
 *      （向量，按行同序）；
 *    * 折扣: `gamma()`（**构造参数注入**，默认 0.99 —— 不在任何算法里硬编码）；
 *      A2 起的一步目标走 `alg/td.h` 的 `makeTdTarget`，DQN/DDPG/SAC 共用同一套语义。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 终止语义（A2 的前置项，口径定在 `alg/td.h`）
 *  ----------------------------------------------------------------------------
 *  只有 `done` 一个标志**不够**，它把两件不同的事混成了一件:
 *    * **真终局** (terminal) —— 分出胜负/algo 明确终止 ⇒ 目标 = r，不 bootstrap；
 *    * **截断** (truncated) —— 到步数上限/外部中断 ⇒ 局面没输没赢，**必须**
 *      bootstrap，目标 = r + γ·V(s')。把它当终局就是把"到点"教成"价值 0"。
 *  本类只负责**如实记录与分类计数**（`BatchStats` 的 terminal / truncated /
 *  continuing 三项加起来 == samples），目标公式在 `alg/td.h` 一处算完。
 *  另外两条边界: `done && truncated` 同时为真按 truncated 处理并计入
 *  `doneAndTruncated`；想 bootstrap 却没有 `nextState` 的行**一律按 terminal**
 *  （拿 0 当 V(s') 会把目标算成 r + 0，看起来"正常"、其实是静默错），计入
 *  `truncatedNoNext`。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 掩码与稀疏目标的口径（与 chinesechess/src/rl/bc.cpp 的 denseMaskAndTarget 对齐）
 *  ----------------------------------------------------------------------------
 *    * 掩码 = 该局面的**完整**合法集（softmax 的分母）。样本没给掩码时按"全合法"
 *      处理（全 1 行），并在 `BatchStats::maskless` 里计数 —— 那不是"细节"，
 *      而是"这条样本没有分母信息"，读数里必须看得见；
 *    * 目标只收"**既是目标、又在掩码里**"的下标；越界与掩码外的项**丢掉**
 *      （掩码之外的概率恒为 0，留着它就是在给一个恒 0 的量算交叉熵）;
 *    * 至少有一项落进掩码才算这条样本可用；**一项都没落进 ⇒ 拒收**（`add` 返回 -1
 *      并计入 `BatchStats::targetMiss`）。理由见 `alg/sample.h` 文件头第 2 条:
 *      t ≡ 0 时的梯度是 π 而不是 0 —— "目标落空"比"白跑"更坏。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 深拷贝语义（本文件存在的第二理由）
 *  ----------------------------------------------------------------------------
 *  值**拷进本对象自己的稠密缓冲**，不持有样本的张量、也不持有调用方缓冲的视图:
 *  于是"样本存进批之后再改原张量"不会改变批里的任何值 —— 这条正是
 *  `docs/tensor_v1_to_v2_semantic_breaks_2026_12.md` 第 3 条要防的静默错
 *  （整条轨迹共用一块缓冲）。闸门: `test_rlcore_bc.cpp` 的 [E]。
 *  返回的 `states()` 等是**共享 storage 的只读视图**（省一次拷贝），因此
 *  `add()` 之后先前取到的视图可能失效（扩容会重建缓冲）—— 不要跨 add 持有它们。
 *
 *  不含任何游戏常量: inDim / actionDim 全由构造参数注入（规则 9）。
 * ============================================================================
 */
#ifndef RLCORE_ALG_BATCH_H
#define RLCORE_ALG_BATCH_H

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "alg/sample.h"
#include "data/tensor.h"
#include "linalg/elementwise.h"

namespace RL {
namespace alg {

/*
 *  批的诊断读数（规则 9: 诊断不进算法热路径 ⇒ 单独的小结构，不塞进 UpdateStats）。
 *  ⚠ 规则 6（复用出参放大读数）: `clear()` 会把这些计数一起归零，不会跨批累计。
 */
struct BatchStats
{
    int64_t samples = 0;      /* 真的进批的样本数 */
    int64_t rejected = 0;     /* 被拒的样本总数 */
    int64_t targetMiss = 0;   /* 其中: 目标全部落在合法掩码之外 (t≡0 ⇒ 必须丢弃) */
    int64_t noTarget = 0;     /* 其中: 既没有稀疏目标, action 也不是合法下标 */
    int64_t noState = 0;      /* 其中: 没有状态 */
    int64_t legalTotal = 0;   /* 进批样本的合法动作总数 (覆盖率诊断) */
    int64_t maskless = 0;     /* 其中没有给掩码的样本数 (按"全合法"处理) */
    /* ---- A2: "下一个局面"的合法集 (TD 目标的 max_a' 只在它上面取) ---- */
    int64_t nextMaskless = 0; /* 其中没有给 nextLegal 的样本数 (按该行的 legal 填) */
    /* ---- 终止语义的读数 (A2: 见 alg/td.h。三个计数加起来 = samples) ---- */
    int64_t terminal = 0;      /* 真终局: done 且非截断 ⇒ 目标 = r */
    int64_t truncated = 0;     /* 截断/超时 ⇒ 必须 bootstrap (目标 = r + γ·V(s')) */
    int64_t continuing = 0;    /* 既非终局也非截断 ⇒ 正常一步转移, 同样 bootstrap */
    int64_t truncatedNoNext = 0; /* 截断但没给 nextState ⇒ 只能当 terminal (见 td.h 的 forced) */
    int64_t doneAndTruncated = 0;/* done 与 truncated 同时为真 ⇒ 冲突, 按 truncated 处理 */
};

/* 行扩容: 新建 zeros((newRows,width)) 再把前 oldRows 行拷过去 (视图对拷, 走 linalg) */
namespace detail {

inline Tensor resizedRows(const Tensor &src, int64_t oldRows, int64_t newRows, int64_t width)
{
    Tensor dst = Tensor::zeros(Shape{(int)newRows, (int)width});
    if (oldRows > 0 && src.valid() && src.numel() > 0) {
        Tensor dstHead = dst.slice(0, 0, (int)oldRows);
        const Tensor srcHead = src.slice(0, 0, (int)oldRows);
        RL::linalg::copyTo(dstHead, srcHead);   /* 覆盖写; 两个视图都连续 */
    }
    return dst;
}

}  // namespace detail

class Batch
{
public:
    /* capacity = 0 表示按需增长（第一次 8 行，之后翻倍）
     * gamma   = 折扣因子（**构造参数注入**, 不在任何算法里硬编码；
     *           A2 的 1-step TD 目标 = r + γ·V(s')，见 alg/td.h） */
    Batch(int64_t inDim, int64_t actionDim, int64_t capacity = 0, float gamma = 0.99f)
        : m_inDim(inDim), m_actionDim(actionDim), m_gamma(gamma)
    {
        if (inDim <= 0 || actionDim <= 0) {
            throw std::invalid_argument("RL::alg::Batch: inDim / actionDim 必须为正");
        }
        if (capacity < 0) {
            throw std::invalid_argument("RL::alg::Batch: capacity 不能为负");
        }
        requireGamma(gamma);
        m_states = Tensor::zeros(Shape{0, (int)inDim});
        m_nextStates = Tensor::zeros(Shape{0, (int)inDim});
        m_masks = Tensor::zeros(Shape{0, (int)actionDim});
        m_nextMasks = Tensor::zeros(Shape{0, (int)actionDim});
        m_targets = Tensor::zeros(Shape{0, (int)actionDim});
        if (capacity > 0) { reserve(capacity); }
    }

    int64_t inDim() const noexcept { return m_inDim; }
    int64_t actionDim() const noexcept { return m_actionDim; }
    int64_t size() const noexcept { return m_size; }
    int64_t capacity() const noexcept { return m_cap; }
    bool empty() const noexcept { return m_size == 0; }

    /* 折扣因子（0 = 只看一步, 1 = 不折扣）。校验在 [0,1] */
    float gamma() const noexcept { return m_gamma; }
    void setGamma(float g)
    {
        requireGamma(g);
        m_gamma = g;
    }

    /* 预分配行数（不改变 size） */
    void reserve(int64_t rows)
    {
        if (rows <= m_cap) { return; }
        int64_t cap = m_cap > 0 ? m_cap : 8;
        while (cap < rows) { cap *= 2; }
        m_states = detail::resizedRows(m_states, m_size, cap, m_inDim);
        m_nextStates = detail::resizedRows(m_nextStates, m_size, cap, m_inDim);
        m_masks = detail::resizedRows(m_masks, m_size, cap, m_actionDim);
        m_nextMasks = detail::resizedRows(m_nextMasks, m_size, cap, m_actionDim);
        m_targets = detail::resizedRows(m_targets, m_size, cap, m_actionDim);
        /* 行为读数用 reserve（不是 resize）: 它们的大小必须**恰好等于 size()** ——
           读出比样本多一截的向量，就会在下游变成"多算了几条样本"。 */
        m_action.reserve((std::size_t)cap);
        m_logp.reserve((std::size_t)cap);
        m_value.reserve((std::size_t)cap);
        m_reward.reserve((std::size_t)cap);
        m_nextValue.reserve((std::size_t)cap);
        m_done.reserve((std::size_t)cap);
        m_truncated.reserve((std::size_t)cap);
        m_hasNextState.reserve((std::size_t)cap);
        m_cap = cap;
    }

    /*
     *  清空（容量保留）。**计数一起归零** —— 规则 6: 复用出参/缓冲时不得让读数
     *  跨批累计（那会把"这一批的拒收数"读成历史总和）。
     */
    void clear()
    {
        m_size = 0;
        m_action.clear();
        m_logp.clear();
        m_value.clear();
        m_reward.clear();
        m_nextValue.clear();
        m_done.clear();
        m_truncated.clear();
        m_hasNextState.clear();
        m_stats = BatchStats();
    }

    /*
     *  追加一条样本。返回新行下标；**-1 = 拒收**（结构不合法 / 目标落空），
     *  拒收原因进 `stats()`。形状/维度类的错误是**编程错误**，直接抛异常
     *  （静默降级会让"维度弄错了"变成"读数看起来正常"）。
     */
    int64_t add(const Sample &s)
    {
        if (!s.valid()) {
            ++m_stats.rejected;
            ++m_stats.noState;
            return -1;
        }
        requireNumel(s.state, "state");
        if (s.nextState.valid()) { requireNumel(s.nextState, "nextState"); }
        if (s.hasMask() && (int64_t)s.legal.bits() != m_actionDim) {
            throw std::invalid_argument(
                "RL::alg::Batch::add: 样本的合法掩码宽 " + std::to_string(s.legal.bits()) +
                " != actionDim " + std::to_string(m_actionDim) +
                " (合法性拿错了分母位置 = 静默学坏)");
        }
        if (s.hasNextMask() && (int64_t)s.nextLegal.bits() != m_actionDim) {
            throw std::invalid_argument(
                "RL::alg::Batch::add: 样本的 nextLegal 宽 " +
                std::to_string(s.nextLegal.bits()) + " != actionDim " +
                std::to_string(m_actionDim) + " (TD 目标的 max 会取错位置)");
        }
        if (!s.hasTarget()) {
            ++m_stats.rejected;
            ++m_stats.noTarget;
            return -1;
        }
        if (!s.targetIdx.empty() && s.targetIdx.size() != s.targetProb.size()) {
            throw std::invalid_argument("RL::alg::Batch::add: 稀疏目标的下标与概率长度不同");
        }

        reserve(m_size + 1);
        const int row = (int)m_size;

        /* ---- 1. 观测行: 值拷进自己的缓冲 (深拷贝; 行拷贝用 memcpy, 不是数值算子) ---- */
        const std::size_t rowBytes = (std::size_t)m_inDim * sizeof(float);
        unsigned char hasNext = 0;
        {
            const Tensor src = s.state.isContiguous() ? s.state : s.state.contiguous();
            std::memcpy(m_states.data() + m_size * m_inDim, src.data(), rowBytes);
        }
        if (s.nextState.valid()) {
            const Tensor src = s.nextState.isContiguous() ? s.nextState : s.nextState.contiguous();
            std::memcpy(m_nextStates.data() + m_size * m_inDim, src.data(), rowBytes);
            hasNext = 1;
        } else {
            std::memset(m_nextStates.data() + m_size * m_inDim, 0, rowBytes);
            hasNext = 0;
        }

        /* ---- 2. 掩码行: 完整合法集 (严格 0/1) ---- */
        Tensor maskRow = m_masks.slice(0, row, row + 1);
        int64_t legalCount = 0;
        bool maskless = false;
        if (s.hasMask()) {
            s.legal.toMask(maskRow);
            legalCount = (int64_t)s.legal.count();
        } else {
            maskRow.fill(1.0f);
            legalCount = m_actionDim;
            maskless = true;
        }

        /*
         *  ---- 2b. 下一个局面的合法掩码 (A2: TD 目标的 max_a' 只在它上面取) ----
         *  没给 nextLegal 时按**该行的 legal** 填 (不是全 1): "s 与 s' 的合法集只差一步"
         *  是比"全合法"更接近真值的近似, 且条数记进 `BatchStats::nextMaskless` ——
         *  这是看得见的口径, 不是静默兜底。要精确就逐条给 nextLegal。
         */
        Tensor nextMaskRow = m_nextMasks.slice(0, row, row + 1);
        bool nextMaskless = false;
        if (s.hasNextMask()) {
            s.nextLegal.toMask(nextMaskRow);
        } else {
            RL::linalg::copyTo(nextMaskRow, maskRow);
            nextMaskless = true;
        }

        /* ---- 3. 稀疏目标摊开 (掩码之外与越界的项丢掉) ---- */
        Tensor targetRow = m_targets.slice(0, row, row + 1);
        targetRow.fill(0.0f);
        const float *mk = maskRow.data();
        float *tg = targetRow.data();
        bool covered = false;
        if (!s.targetIdx.empty()) {
            for (std::size_t k = 0; k < s.targetIdx.size(); ++k) {
                const int a = s.targetIdx[k];
                if (a < 0 || (int64_t)a >= m_actionDim) { continue; }   /* 越界: 丢 */
                if (!(mk[a] > 0.5f)) { continue; }                      /* 掩码外: 丢 */
                tg[a] += s.targetProb[k];
                if (s.targetProb[k] > 0.0f) { covered = true; }
            }
        } else {
            const int a = s.action;
            if (a >= 0 && (int64_t)a < m_actionDim) {
                if (mk[a] > 0.5f) {
                    tg[a] += 1.0f;   /* 单点目标: one-hot, Σt = 1 */
                    covered = true;
                }
            }
        }
        if (!covered) {
            ++m_stats.rejected;
            ++m_stats.targetMiss;
            return -1;   /* 这一行不计入 size, 也不累计 legalTotal/maskless */
        }

        /* ---- 4. 行为读数 + 提交 ---- */
        m_action.push_back(s.action);
        m_logp.push_back(s.logp);
        m_value.push_back(s.value);
        m_reward.push_back(s.reward);
        m_nextValue.push_back(s.nextValue);
        m_done.push_back(s.done ? 1u : 0u);
        m_truncated.push_back(s.truncated ? 1u : 0u);
        m_hasNextState.push_back(hasNext);
        ++m_stats.samples;

        /* ---- 5. 终止语义的分类计数 (口径见 alg/td.h; 三个分类加起来 == samples) ---- */
        if (s.done && s.truncated) { ++m_stats.doneAndTruncated; }   /* 冲突: 按 truncated 处理 */
        if (s.truncated) {
            ++m_stats.truncated;
            if (!hasNext) { ++m_stats.truncatedNoNext; }              /* 想 bootstrap 却没有 s' */
        } else if (s.done) {
            ++m_stats.terminal;
        } else {
            ++m_stats.continuing;
        }

        m_stats.legalTotal += legalCount;
        if (maskless) { ++m_stats.maskless; }
        if (nextMaskless) { ++m_stats.nextMaskless; }
        ++m_size;
        return (int64_t)row;
    }

    /* 逐条追加; 返回真的进批的条数 */
    int64_t addAll(const std::vector<Sample> &v)
    {
        int64_t ok = 0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (add(v[i]) >= 0) { ++ok; }
        }
        return ok;
    }

    /* ---------------- 只读视图 (共享 storage; 不要跨 add 持有) ---------------- */
    Tensor states() const { return m_states.slice(0, 0, (int)m_size); }          /* (B,inDim) */
    Tensor nextStates() const { return m_nextStates.slice(0, 0, (int)m_size); }  /* (B,inDim) */
    Tensor masks() const { return m_masks.slice(0, 0, (int)m_size); }            /* (B,A) */
    Tensor targets() const { return m_targets.slice(0, 0, (int)m_size); }        /* (B,A) */
    /* "下一个局面"的合法掩码 (B,A) 0/1 —— A2: TD 目标的 max_a' 只在它上面取 */
    Tensor nextMasks() const { return m_nextMasks.slice(0, 0, (int)m_size); }

    /*
     *  覆盖写一行的 `nextValue`（A2 起 `alg/td.h::makeTdTarget` 的 bootstrap 项）。
     *  为什么需要写入口: `nextValue` 是**采样那一刻**的行为策略估计, 而 1-step 目标里
     *  的 V(s') 必须由**目标网络在当前权重下**给出 —— 两者不是一个量。`alg/dqn.h`
     *  的 update 因此用自己的目标网络重算一遍再写回来 (规则 6: 覆盖写, 不 append)。
     *  终止/截断的判定仍然只在 `alg/td.h`, 这里只换数据。
     */
    void setNextValue(int64_t row, float v)
    {
        if (row < 0 || row >= m_size) {
            throw std::out_of_range("RL::alg::Batch::setNextValue: 行下标 " +
                                    std::to_string(row) + " 越界 (批大小 " +
                                    std::to_string(m_size) + ")");
        }
        m_nextValue[(std::size_t)row] = v;
    }
    /* 整列覆盖写; 长度必须**恰好**等于 size() (短了就是"静默漏掉几行") */
    void setNextValues(const std::vector<float> &v)
    {
        if ((int64_t)v.size() != m_size) {
            throw std::invalid_argument("RL::alg::Batch::setNextValues: 元素数 " +
                                        std::to_string(v.size()) + " != 批大小 " +
                                        std::to_string(m_size));
        }
        for (int64_t r = 0; r < m_size; ++r) { m_nextValue[(std::size_t)r] = v[(std::size_t)r]; }
    }

    /* ---------------- 行为读数 (按行同序) ---------------- */
    const std::vector<int> &actions() const noexcept { return m_action; }
    const std::vector<float> &logps() const noexcept { return m_logp; }
    const std::vector<float> &values() const noexcept { return m_value; }
    const std::vector<float> &rewards() const noexcept { return m_reward; }
    const std::vector<float> &nextValues() const noexcept { return m_nextValue; }
    const std::vector<unsigned char> &dones() const noexcept { return m_done; }
    const std::vector<unsigned char> &truncateds() const noexcept { return m_truncated; }
    const std::vector<unsigned char> &hasNextStates() const noexcept { return m_hasNextState; }

    const BatchStats &stats() const noexcept { return m_stats; }

private:
    static void requireGamma(float g)
    {
        /* NaN 也要挡住: `!(g >= 0 && g <= 1)` 对 NaN 为真 */
        if (!(g >= 0.0f && g <= 1.0f)) {
            throw std::invalid_argument("RL::alg::Batch: gamma 必须在 [0,1], 传进来的是 " +
                                        std::to_string(g));
        }
    }

    void requireNumel(const Tensor &t, const char *what) const
    {
        if (t.numel() != m_inDim) {
            throw std::invalid_argument(std::string("RL::alg::Batch::add: 样本 ") + what +
                                        " 元素数 " + std::to_string((long long)t.numel()) +
                                        " != inDim " + std::to_string(m_inDim));
        }
    }

    int64_t m_inDim = 0;
    int64_t m_actionDim = 0;
    int64_t m_size = 0;
    int64_t m_cap = 0;
    float m_gamma = 0.99f;

    Tensor m_states;
    Tensor m_nextStates;
    Tensor m_masks;
    Tensor m_nextMasks;
    Tensor m_targets;

    std::vector<int> m_action;
    std::vector<float> m_logp;
    std::vector<float> m_value;
    std::vector<float> m_reward;
    std::vector<float> m_nextValue;
    std::vector<unsigned char> m_done;
    std::vector<unsigned char> m_truncated;
    std::vector<unsigned char> m_hasNextState;

    BatchStats m_stats;
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_BATCH_H
