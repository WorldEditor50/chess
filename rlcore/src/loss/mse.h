/*
 * ============================================================================
 *  rlcore/loss/mse.h - 均方误差 (逐元素, 对**合法元素**取均值)
 * ============================================================================
 *
 *      L = (1/N) · Σ_i m_i · (p_i − t_i)²          N = 合法元素个数
 *      dL/dp_i = 2 · m_i · (p_i − t_i) / N
 *
 *  N 用"合法元素个数"而不是总元素数: 掩码的语义是"这些位置不参与训练",
 *  拿总元素数做分母会让合法位置的梯度被掩掉的数量稀释 (与 0 填充混在一起就看不出来)。
 *  mask 为空时 N = numel。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_MSE_H
#define RLCORE_LOSS_MSE_H

#include <cstdint>

#include "data/tensor.h"
#include "loss/loss.h"
#include "loss/reduction.h"

namespace RL {
namespace loss {

class Mse : public iLoss
{
public:
    /* [C6] 归约标签：默认 Mean（= 改动前的口径，逐位不变）；Sum 用于"批求和"口径 */
    explicit Mse(Reduction r = Reduction::Mean) : reduction(r) {}

    const char *name() const override { return "Mse"; }
    Reduction reduction = Reduction::Mean;

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "Mse::value");
        detail::Masked in(pred, target, mask);
        const int64_t n = in.pred.numel();
        const int64_t cnt = detail::enabledCount(in.maskPtr, n);
        if (cnt <= 0) { return 0.0f; }
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        double acc = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i)) { continue; }
            const double r = (double)pp[i] - (double)tp[i];
            acc += r * r;
        }
        return (float)(acc / reductionDivisor(reduction, cnt));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "Mse::grad");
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
        /* Mean 的算术形状与改动前逐位相同: `2.0f / (float)cnt` */
        const float scale = (reduction == Reduction::Sum) ? 2.0f : (2.0f / (float)cnt);
        for (int64_t i = 0; i < n; ++i) {
            dp[i] = detail::maskOn(in.maskPtr, i) ? scale * (pp[i] - tp[i]) : 0.0f;
        }
        return d;
    }
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_MSE_H
