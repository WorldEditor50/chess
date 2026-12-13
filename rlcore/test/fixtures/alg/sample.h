/*
 * ============================================================================
 *  rlcore/alg/sample.h - 交互样本 (state/action/logp/value/reward/nextState/done)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §2.1/§2.2。
 *
 *  一条样本 = 一次"环境交互"或"老师示范"的全部输入，**不含任何游戏知识**
 *  （状态编码、动作维度、合法集都由游戏侧 adapter 填进来）。字段刻度:
 *    * `state` / `nextState` —— 观测张量。`nextState` 在 BC 里不用，A2 的
 *      bootstrapping（1-step TD 目标 r + γ·V(s')）要用，所以现在就留好位置；
 *    * `action` —— 实际执行的动作下标（也是 BC 的单点目标来源）；
 *    * `logp` / `value` —— 采样时的行为策略对数概率与价值估计（PPO 的 ratio、
 *      GAE 的 V 都用它，**不是**"再算一遍"——那是静默漂移的来源）；
 *    * `reward` / `nextValue` / `done` / `truncated` —— 一步转移（A2 起才参与计算）。
 *      ⚠ `done` 与 `truncated` 是**两件事**（详见 `alg/td.h` 与 batch.h 的诊断计数）:
 *        - `done = true` 且 `truncated = false` —— **真终局**（terminal）: 不 bootstrap,
 *          1-step 目标 = r；
 *        - `truncated = true` —— **截断/超时**（时间上限、外部中断）: 局面并没有"输赢
 *          已定"，**必须** bootstrap，目标 = r + γ·V(s')。把它当终局就是把"到点截止"
 *          教成"价值为 0"，这是 RL 里最经典的静默错之一；
 *        - 两者都为 false —— 正常一步转移，同样要 bootstrap。
 *      `truncated` 优先级高于 `done`（两个都写时按 truncated 处理，并在
 *      `BatchStats::doneAndTruncated` 里计数 —— 冲突必须看得见）；
 *    * `legal` —— 该局面的**完整**合法动作集（softmax 的分母，见下面第 1 条）；
 *    * `nextLegal` —— **下一个局面**的完整合法动作集（A2 起参与计算: TD 目标里的
 *      `max_a' Q(s',a')` 只在它上面取）。它与 `legal` 是两套：棋类里 s 与 s' 的
 *      合法集几乎总不同，混用会让 TD 目标取自"走不出去的着法"（见下面第 3 条）；
 *    * `targetIdx` / `targetProb` —— 可选**稀疏目标**（老师分布/搜索访问分布）。
 *      空表示"用 action 当单点目标"（BC 的常态）。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 深拷贝语义（本文件存在的第一理由）
 *  ----------------------------------------------------------------------------
 *  `docs/tensor_v1_to_v2_semantic_breaks_2026_12.md` 第 3 条: v1 的
 *  `Transition`/`Step` 直接存 state/action —— 于是整条轨迹的样本**全部指向调用方
 *  同一块缓冲**（一条轨迹变成一份数据），而 v2 的 `Tensor` 拷贝只共享引用计数的
 *  `Storage`，连"值语义"都不再兜底。所以:
 *    * 凡是通过 `setState()` / `setNextState()` 存进来的张量**一律 `clone()`**；
 *    * **拷贝构造 / 拷贝赋值也 clone**（否则两个样本共享一块缓冲，"改一个"等于
 *      "改两个"，且不报错）；
 *    * 移动构造/移动赋值保持廉价（所有权转移，不产生第二条别名）。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 两条口径（写错不报错，只静默学坏 —— 抄自 chinesechess/src/rl/bc.h 的结论）
 *  ----------------------------------------------------------------------------
 *  1. **legal 必须是该局面的完整合法集**，不是"搜索访问到的那几个"。它是 softmax
 *     的分母: 拿子集当分母 = 把没写进去的合法着法从策略里抹掉（那不是"不该走"，
 *     而是"不存在"）。
 *  2. **目标必须落在合法集里**。目标落空时 t ≡ 0，而
 *         L = −Σ t·log π ≡ 0（损失读数看起来完美）
 *         dL/dz = π − t = π ≠ 0（**不是**零梯度）
 *     于是它给出一个"把这个局面所有合法 logit 一起抬高"的方向 —— 对这一条样本
 *     无效（softmax 平移不变），但会实实在在改别的局面的权重。所以:
 *        * `targetCovered()` 是自检（造样本的一层先用它）；
 *        * `alg/batch.h` 的 `add()` 会**再查一次并拒收**（返回 -1 并计数），
 *          内核不静默地用 t ≡ 0 的样本推权重。
 * ============================================================================
 */
#ifndef RLCORE_ALG_SAMPLE_H
#define RLCORE_ALG_SAMPLE_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "data/tensor.h"
#include "facilities/mask_bits.h"

namespace RL {
namespace alg {

namespace detail {

/* 深拷贝一个观测张量: CPU / 非空 / **clone()**（不只是 contiguous()） */
inline Tensor clonedObservation(const Tensor &t, const char *what)
{
    if (!t.valid()) {
        throw std::logic_error(std::string("RL::alg::Sample::") + what + ": 空张量");
    }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::alg::Sample::") + what +
                                 ": 设备侧张量先 to(Device::CPU)");
    }
    if (t.numel() <= 0) {
        throw std::invalid_argument(std::string("RL::alg::Sample::") + what + ": 元素数为 0");
    }
    return t.clone();   /* clone() 总是拷一份 (顺带把非连续视图压成连续) */
}

/*
 *  合法集赋值 (两组 setLegal / setNextLegal 共用一份实现)。
 *  ⚠ 消息前缀用调用方给的名字 —— 既有两个 setLegal 的报错串**逐字不变**
 *  (`RL::alg::Sample::setLegalFromMask: ...`), 加 nextLegal 不改变既有可观察行为。
 */
inline void fillMaskFromTensor(facilities::MaskBits &dst, const Tensor &mask, const char *what)
{
    if (!mask.valid()) {
        throw std::logic_error(std::string("RL::alg::Sample::") + what + ": 空张量");
    }
    if (!mask.isContiguous()) {
        throw std::invalid_argument(std::string("RL::alg::Sample::") + what + ": 掩码必须连续");
    }
    dst.reset((int)mask.numel());
    dst.fromMask(mask);
}

inline void fillMaskFromIndices(facilities::MaskBits &dst, const std::vector<int> &idx,
                                int actionDim, const char *what)
{
    if (actionDim < 0) {
        throw std::invalid_argument(std::string("RL::alg::Sample::") + what +
                                    ": actionDim 不能为负");
    }
    dst.reset(actionDim);
    for (std::size_t k = 0; k < idx.size(); ++k) {
        const int a = idx[k];
        if (a < 0 || a >= actionDim) {
            throw std::out_of_range(std::string("RL::alg::Sample::") + what + ": 下标 " +
                                    std::to_string(a) + " 越界 (actionDim " +
                                    std::to_string(actionDim) + ")");
        }
        dst.set(a, true);
    }
}

}  // namespace detail

/*
 *  一条样本。默认构造 = "空样本"（`valid()` 为 false，`Batch::add` 会拒收并计数）。
 *  所有"存入"的入口都做深拷贝；直接给成员赋值也在语义上允许（调用方自己负责），
 *  但那样就绕过了这里的 clone —— 生产路径请走 setXxx()。
 */
struct Sample
{
    /* ---- 观测 ---- */
    Tensor state;        /* s   (元素数 = inDim) */
    Tensor nextState;    /* s'  (BC 不用; A2 的 bootstrapping 用) */

    /* ---- 动作与行为策略读数 ---- */
    int action = -1;     /* 实际执行的动作下标 */
    float logp = 0.0f;   /* 采样时 π(a|s) 的对数 */
    float value = 0.0f;  /* 采样时 V(s) */

    /* ---- 一步转移 (A2 起参与计算) ---- */
    float reward = 0.0f;    /* r */
    float nextValue = 0.0f; /* 采样时 V(s') */
    bool done = false;      /* 真终局 (终局时 nextState 可以不填, 目标不含 bootstrap) */
    bool truncated = false; /* 截断/超时: 局"结束"但没输赢 ⇒ **必须** bootstrap (见文件头) */

    /* ---- 该局面的完整合法集 (softmax 的分母) ---- */
    facilities::MaskBits legal;

    /*
     *  **下一个局面**的完整合法集 (A2 的 bootstrapping 要用)。
     *  ⚠ 为什么不复用 `legal`: `legal` 是**当前局面** s 的动作分母 —— `act()` 用它,
     *  BC 用它当 softmax 的分母; 而 TD 目标里的 `max_a' Q(s',a')` 只能在 **s'** 的
     *  合法集上取。棋类里两者的合法集几乎总不相同, 拿 s 的掩码去限制 s' 的 argmax
     *  会让目标取自一个**走不出去的着法** —— chinesechess/src/rl/dqn.cpp 的
     *  2026-12 P0-2 记的就是这条 (128 槽位哈希在标准开局只覆盖 38 个, TD 目标取自
     *  "走不出去的着法"的估值, 不崩、不报错, 只是 Q 朝空气收敛)。
     *  没给 (bits() == 0) 时 `alg/batch.h` 会按该行的 `legal` 填, 并把条数记进
     *  `BatchStats::nextMaskless` —— "按当前局面的合法集近似"是看得见的口径,
     *  不是静默兜底。
     */
    facilities::MaskBits nextLegal;

    /* ---- 可选稀疏目标 (老师分布) ---- */
    std::vector<int> targetIdx;
    std::vector<float> targetProb;

    /* 局面键 (Zobrist 一类)。**不参与任何计算**，只给"批里有多少互不相同的局面"
     * 这类诊断读数用（回放池去重率）。 */
    unsigned long long posHash = 0ULL;

    Sample() = default;

    /* 深拷贝: 两个样本**不共享**任何缓冲 (见文件头) */
    Sample(const Sample &o) { assignFrom(o); }
    Sample &operator=(const Sample &o)
    {
        if (this != &o) { assignFrom(o); }
        return *this;
    }
    Sample(Sample &&) noexcept = default;
    Sample &operator=(Sample &&) noexcept = default;

    /* ---------------- 写入口 (一律深拷贝) ---------------- */
    void setState(const Tensor &s) { state = detail::clonedObservation(s, "setState"); }
    void setNextState(const Tensor &s) { nextState = detail::clonedObservation(s, "setNextState"); }

    /* 单点目标: 清掉稀疏目标, 用 action 当 one-hot (BC 的常态) */
    void setTargetAction(int a)
    {
        action = a;
        targetIdx.clear();
        targetProb.clear();
    }
    /* 稀疏/软目标: 与 targetIdx 等长的概率表; 和不必为 1 (见 batch.h 的归约口径) */
    void setTargetSparse(const std::vector<int> &idx, const std::vector<float> &prob)
    {
        if (idx.size() != prob.size()) {
            throw std::invalid_argument("RL::alg::Sample::setTargetSparse: 下标与概率长度不同 (" +
                                        std::to_string(idx.size()) + " vs " +
                                        std::to_string(prob.size()) + ")");
        }
        targetIdx = idx;
        targetProb = prob;
    }
    /* 从稠密掩码 (mask[a] > 0.5f 记合法) 建位图; 长度必须等于 actionDim */
    void setLegalFromMask(const Tensor &mask)
    {
        detail::fillMaskFromTensor(legal, mask, "setLegalFromMask");
    }
    /* 从合法下标表建位图 (actionDim 由调用方注入 —— 本文件不知道任何动作维度) */
    void setLegalIndices(const std::vector<int> &idx, int actionDim)
    {
        detail::fillMaskFromIndices(legal, idx, actionDim, "setLegalIndices");
    }
    /* 下一个局面的合法集 (同上两条语义; A2 的 TD 目标专用) */
    void setNextLegalFromMask(const Tensor &mask)
    {
        detail::fillMaskFromTensor(nextLegal, mask, "setNextLegalFromMask");
    }
    void setNextLegalIndices(const std::vector<int> &idx, int actionDim)
    {
        detail::fillMaskFromIndices(nextLegal, idx, actionDim, "setNextLegalIndices");
    }

    /* ---------------- 读 ---------------- */
    /* 结构自检: 缺状态就用不了 (目标的部分由 Batch::add 再查一次) */
    bool valid() const { return state.valid() && state.numel() > 0; }
    /* 真终局: done 且不是截断 ⇒ 1-step 目标 = r, 不 bootstrap */
    bool isTerminal() const { return done && !truncated; }
    /* 给了合法掩码 (bits > 0)；没给 = "全合法" */
    bool hasMask() const { return legal.bits() > 0; }
    int legalCount() const { return legal.count(); }
    /* 给了"下一个局面"的合法掩码 (A2: bootstrap 的 max 口径); 没给 = 由 Batch 按 legal 填 */
    bool hasNextMask() const { return nextLegal.bits() > 0; }
    int nextLegalCount() const { return nextLegal.count(); }
    /* 有目标来源: 稀疏目标非空, 或 action 合法 */
    bool hasTarget() const { return !targetIdx.empty() || action >= 0; }
    /* 目标概率之和 (诊断: "老师分布归一了没有"; 不进计算) */
    double targetMass() const
    {
        double s = 0.0;
        for (std::size_t k = 0; k < targetProb.size(); ++k) { s += (double)targetProb[k]; }
        return s;
    }

    /* 合法动作下标 (升序追加; 出参先 clear —— 规则 6: 复用出参不得放大读数) */
    void legalIndices(std::vector<int> &out) const { legal.indices(out); }

    /* 目标里权重最大的那一项的下标 (-1 = 空); 与 bc.h 的 argmaxTarget 同口径 */
    int argmaxTarget() const
    {
        int best = -1;
        float bestP = 0.0f;
        for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); ++k) {
            if (targetProb[k] > bestP) {
                bestP = targetProb[k];
                best = targetIdx[k];
            }
        }
        return best;
    }

    /*
     * 目标是否**至少有一项**落在合法集里 (只数权重大于 0 的项)。
     * 没给掩码时按"全合法"处理 ⇒ 只要有一项 prob > 0 就算覆盖。
     * 这是 BC 的"目标落空"自检 (见文件头第 2 条): 落空必须**丢弃**这条样本。
     */
    bool targetCovered() const
    {
        const int dim = legal.bits();
        for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); ++k) {
            if (!(targetProb[k] > 0.0f)) { continue; }
            const int a = targetIdx[k];
            if (a < 0) { continue; }
            if (dim == 0) { return true; }        /* 没有掩码 = 全合法 */
            if (a >= dim) { continue; }
            if (legal.test(a)) { return true; }
        }
        return false;
    }

    /* 清空成空样本 (mask_bits 也复位; posHash 归零) */
    void clear()
    {
        state = Tensor();
        nextState = Tensor();
        action = -1;
        logp = 0.0f;
        value = 0.0f;
        reward = 0.0f;
        nextValue = 0.0f;
        done = false;
        truncated = false;
        legal.reset(0);
        nextLegal.reset(0);
        targetIdx.clear();
        targetProb.clear();
        posHash = 0ULL;
    }

private:
    /* 深拷贝: 张量 clone, 其余按值 (MaskBits 内部是 std::vector, 本身深拷贝) */
    void assignFrom(const Sample &o)
    {
        state = o.state.valid() ? o.state.clone() : Tensor();
        nextState = o.nextState.valid() ? o.nextState.clone() : Tensor();
        action = o.action;
        logp = o.logp;
        value = o.value;
        reward = o.reward;
        nextValue = o.nextValue;
        done = o.done;
        truncated = o.truncated;
        legal = o.legal;
        nextLegal = o.nextLegal;
        targetIdx = o.targetIdx;
        targetProb = o.targetProb;
        posHash = o.posHash;
    }
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_SAMPLE_H
