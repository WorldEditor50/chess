/*
 * ============================================================================
 *  rlcore/loss/huber.h - Huber / smooth-L1 (价值头的稳健损失)
 * ============================================================================
 *
 *      r_i = p_i − t_i
 *      h(r) = 0.5·r²                (|r| <= δ)
 *           = δ·(|r| − 0.5·δ)        (|r| >  δ)
 *      L    = (1/N) · Σ_i m_i · h(r_i)
 *      dh/dr= r                     (|r| <= δ)
 *           = δ·sign(r)              (|r| >  δ)
 *
 *  为什么价值头要用它: 回报的离群点 (一局意外的大胜/大败) 在 MSE 下会把价值头
 *  拽飞; Huber 在 |r| > δ 之后梯度被钳成常数 δ, 与"价值只需要排序正确"的口径一致。
 *  δ 默认 1.0 (归一化回报的量级)。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_HUBER_H
#define RLCORE_LOSS_HUBER_H

#include <cmath>
#include <stdexcept>

#include "data/tensor.h"
#include "loss/loss.h"
#include "loss/reduction.h"

namespace RL {
namespace loss {

class Huber : public iLoss
{
public:
    explicit Huber(float delta = 1.0f, Reduction r = Reduction::Mean) : m_delta(delta),
                                                                        reduction(r)
    {
        if (!(m_delta > 0.0f)) {
            throw std::invalid_argument("RL::loss::Huber: delta 必须为正");
        }
    }

    const char *name() const override { return "Huber"; }
    float delta() const { return m_delta; }
    Reduction reduction = Reduction::Mean;   /* [C6] 默认 = 改动前口径（按合法元素数取均值） */

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "Huber::value");
        detail::Masked in(pred, target, mask);
        const int64_t n = in.pred.numel();
        const int64_t cnt = detail::enabledCount(in.maskPtr, n);
        if (cnt <= 0) { return 0.0f; }
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        const double delta = (double)m_delta;
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i)) { continue; }
            const double r = (double)pp[i] - (double)tp[i];
            const double a = std::fabs(r);
            acc += (a <= delta) ? 0.5 * r * r : delta * (a - 0.5 * delta);
        }
        return (float)(acc / reductionDivisor(reduction, cnt));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "Huber::grad");
        detail::Masked in(pred, target, mask);
        Tensor d(in.pred.shape());
        const int64_t n = d.numel();
        float *dp = d.data();
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        const int64_t cnt = detail::enabledCount(in.maskPtr, n);
        if (cnt <= 0) {
            for (int64_t i = 0; i < n; ++i) { dp[i] = 0.0f; }
            return d;
        }
        const float inv = (reduction == Reduction::Sum) ? 1.0f : (1.0f / (float)cnt);
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i)) {
                dp[i] = 0.0f;
                continue;
            }
            const float r = pp[i] - tp[i];
            const float a = std::fabs(r);
            const float h = (a <= m_delta) ? r : ((r > 0.0f) ? m_delta : -m_delta);
            dp[i] = h * inv;
        }
        return d;
    }

private:
    float m_delta;
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_HUBER_H
