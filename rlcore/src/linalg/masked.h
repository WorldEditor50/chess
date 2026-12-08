/*
 * ============================================================================
 *  rlcore/linalg/masked.h - 带上/下界掩码的 softmax 与"软价值"
 * ============================================================================
 *
 *  为什么单独一个头: 这三个算子在 chinesechess 的 4 个 agent 里各抄了一遍
 *  (`maskedSoftmax` / `maskedSoftmaxBackward` / `softValueFrom`,
 *  见 rlcore/docs/agent_component_extraction_2026_12.md 的 C1), 而它们**不含任何
 *  游戏知识** —— 掩码本身就是"哪些动作合法"的浮点向量 (1 = 合法)。
 *
 *  精度口径 (重要, 与 chess 现实现**逐位相同**):
 *    * 最大合法 logit 用 float 比较 (严格大于才更新, 取首个);
 *    * exp 用 `std::exp(float - float)` (float 实参, 走 float 重载);
 *    * 分母用 **float 顺序累加** (不是 double) —— 这是为了与 chess 现有的
 *      `maskedSoftmax` 逐位对拍。换成 double 累加会让 softmax 分母末位不同,
 *      "逐位对拍"这个验收手段就失效了;
 *    * 全部非法 (掩码全 0) 时输出全 0 并返回 0 (调用方必须自己处理这种情况);
 *    * 累加和 <= 0 时同样输出全 0。
 *
 *  布局要求: 三个操作数都必须**连续**且 numel 相同 (一维动作向量); 非连续视图
 *  请先 `.contiguous()`。出参不能与任何输入是同一个对象 (`pi` 会被先清零)。
 * ============================================================================
 */
#ifndef RLCORE_LINALG_MASKED_H
#define RLCORE_LINALG_MASKED_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireActionVector(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
    if (!t.isContiguous()) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 要求连续张量; 先 contiguous()");
    }
}

inline void requireSameNumel(const Tensor &a, const Tensor &b, const char *what)
{
    if (a.numel() != b.numel()) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 的两个操作数 numel 不同 (" +
                                    std::to_string((long long)a.numel()) + " vs " +
                                    std::to_string((long long)b.numel()) + ")");
    }
}

}  // namespace detail

/*
 *  pi = masked_softmax(logits)  —— 只对 mask > 0.5 的槽位归一, 其余位严格 0。
 *  返回合法槽位数; 返回 0 表示无合法动作 (此时 pi 全 0)。
 */
inline int maskedSoftmaxTo(Tensor &pi, const Tensor &logits, const Tensor &mask)
{
    detail::requireActionVector(pi, "maskedSoftmaxTo(pi)");
    detail::requireActionVector(logits, "maskedSoftmaxTo(logits)");
    detail::requireActionVector(mask, "maskedSoftmaxTo(mask)");
    detail::requireSameNumel(pi, logits, "maskedSoftmaxTo");
    detail::requireSameNumel(pi, mask, "maskedSoftmaxTo");
    if (pi.data() == logits.data() || pi.data() == mask.data()) {
        throw std::invalid_argument("RL::linalg::maskedSoftmaxTo: 出参不能与输入共用缓冲");
    }

    const int64_t n = pi.numel();
    float *p = pi.data();
    const float *z = logits.data();
    const float *m = mask.data();
    for (int64_t i = 0; i < n; ++i) { p[i] = 0.0f; }

    float maxLogit = -std::numeric_limits<float>::max();
    bool any = false;
    int legal = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (m[i] > 0.5f) {
            any = true;
            ++legal;
            if (z[i] > maxLogit) { maxLogit = z[i]; }
        }
    }
    if (!any) { return 0; }

    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (m[i] > 0.5f) {
            const float e = std::exp(z[i] - maxLogit);
            p[i] = e;
            sum += e;
        }
    }
    if (sum <= 0.0f) {
        for (int64_t i = 0; i < n; ++i) { p[i] = 0.0f; }
        return 0;
    }
    const float inv = 1.0f / sum;
    for (int64_t i = 0; i < n; ++i) { p[i] *= inv; }
    return legal;
}

/* 便捷版: 返回新的 pi 张量 (形状同 logits) */
inline Tensor maskedSoftmax(const Tensor &logits, const Tensor &mask)
{
    detail::requireActionVector(logits, "maskedSoftmax(logits)");
    Tensor pi = logits.clone();
    maskedSoftmaxTo(pi, logits, mask);
    return pi;
}

/*
 *  masked softmax 的反向: dz_i = pi_i > 0 ? pi_i·(g_i − Σ_a g_a·π_a) : 0
 *  非法槽位 pi_i = 0 ⇒ 梯度为 0, 与掩码语义一致 (永远不会把非法动作抬起来)。
 *  注意这里**不需要** mask 参数: pi 里非法位已经是 0。
 */
inline void maskedSoftmaxBackwardTo(Tensor &dz, const Tensor &pi, const Tensor &g)
{
    detail::requireActionVector(dz, "maskedSoftmaxBackwardTo(dz)");
    detail::requireActionVector(pi, "maskedSoftmaxBackwardTo(pi)");
    detail::requireActionVector(g, "maskedSoftmaxBackwardTo(g)");
    detail::requireSameNumel(dz, pi, "maskedSoftmaxBackwardTo");
    detail::requireSameNumel(dz, g, "maskedSoftmaxBackwardTo");
    if (dz.data() == pi.data() || dz.data() == g.data()) {
        throw std::invalid_argument("RL::linalg::maskedSoftmaxBackwardTo: 出参不能与输入共用缓冲");
    }

    const int64_t n = dz.numel();
    float *d = dz.data();
    const float *pp = pi.data();
    const float *gp = g.data();
    float dot = 0.0f;
    for (int64_t i = 0; i < n; ++i) { dot += gp[i] * pp[i]; }
    for (int64_t i = 0; i < n; ++i) {
        d[i] = (pp[i] > 0.0f) ? (pp[i] * (gp[i] - dot)) : 0.0f;
    }
}

/*
 *  软价值 (SAC 的 V(s) = Σ_a π_a·(min(Q1,Q2)_a − α·log π_a)), 只在
 *  mask>0.5 且 π_a>0 的槽位上累加。累加用 **float** 顺序累加 (与 chess 现实现
 *  `softValueFrom` 逐位相同)。alpha = 0 时等价于 Σ π_a·min(Q1,Q2)_a。
 */
inline float softValueOf(const Tensor &pi, const Tensor &mask,
                         const Tensor &q1, const Tensor &q2, float alpha)
{
    detail::requireActionVector(pi, "softValueOf(pi)");
    detail::requireActionVector(mask, "softValueOf(mask)");
    detail::requireActionVector(q1, "softValueOf(q1)");
    detail::requireActionVector(q2, "softValueOf(q2)");
    detail::requireSameNumel(pi, mask, "softValueOf");
    detail::requireSameNumel(pi, q1, "softValueOf");
    detail::requireSameNumel(pi, q2, "softValueOf");

    const int64_t n = pi.numel();
    const float *pp = pi.data();
    const float *mp = mask.data();
    const float *a1 = q1.data();
    const float *a2 = q2.data();
    float v = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (mp[i] <= 0.5f || pp[i] <= 0.0f) { continue; }
        const float qmin = (a1[i] < a2[i]) ? a1[i] : a2[i];
        const float ent = alpha * std::log(pp[i]);
        v += pp[i] * (qmin - ent);
    }
    return v;
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_MASKED_H
