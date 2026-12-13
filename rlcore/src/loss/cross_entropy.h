/*
 * ============================================================================
 *  rlcore/loss/cross_entropy.h - 交叉熵 (pred 已经是**概率**, 不在这里做 softmax)
 * ============================================================================
 *
 *      L = −Σ_i m_i · t_i · ln(max(p_i, floor))
 *
 *  口径 (与 chinesechess/src/rl/diag.h:103 的 `crossEntropy` **逐项一致**):
 *    * 只累加 t_i > 0 的项;
 *    * 概率下限 floor = 1e-12 (避免 ln 0 拉出 inf);
 *    * **double** 顺序累加, 最后转 float 返回;
 *    * 支持稀疏目标: Σt < 1 时值就是"那几个目标项的 −ln p", 不做归一化。
 *
 *  对 pred 的梯度 (pred = 概率 p):
 *      dL/dp_i = −m_i · t_i / max(p_i, floor)
 *  这是"链式上一站"的梯度, 与 chess 的 `CrossEntropy::df` 同口径 (e = −t/p)。
 *  **logits 口径**在 `SoftmaxCrossEntropy::grad()` (复合了 softmax 的雅可比转置,
 *  稀疏目标时是 p·Σt − t 而不是 p − t)。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_CROSS_ENTROPY_H
#define RLCORE_LOSS_CROSS_ENTROPY_H

#include <cmath>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "loss/loss.h"
#include "loss/reduction.h"

namespace RL {
namespace loss {

class CrossEntropy : public iLoss
{
public:
    explicit CrossEntropy(float floor = detail::kCeFloor, Reduction r = Reduction::Sum)
        : m_floor(floor), reduction(r)
    {
        if (!(m_floor > 0.0f)) {
            throw std::invalid_argument("RL::loss::CrossEntropy: floor 必须为正");
        }
    }

    const char *name() const override { return "CrossEntropy"; }
    float floor() const { return m_floor; }
    /* [C6] 归约标签：默认 Sum（= 改动前的口径，逐位不变）。Mean 时按**行数**平均
       （一行 = 一个分布；与 EntropyBonus 的自然计数一致）。 */
    Reduction reduction = Reduction::Sum;

    /* 数值 (double 累加; 批求和, 不做批平均) */
    double sumValue(const Tensor &pred, const Tensor &target, const Tensor *mask = nullptr) const
    {
        detail::requireLossInputs(pred, target, mask, "CrossEntropy::value");
        detail::Masked in(pred, target, mask);
        const int64_t n = in.pred.numel();
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        double ce = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i)) { continue; }
            if (!(tp[i] > 0.0f)) { continue; }
            ce -= (double)tp[i] * std::log((double)prob(pp[i]));
        }
        return ce;
    }

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        const double s = sumValue(pred, target, mask);
        return (float)(s / reductionDivisor(reduction, detail::rowsOf(pred)));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "CrossEntropy::grad");
        detail::Masked in(pred, target, mask);
        Tensor d(in.pred.shape());
        float *dp = d.data();
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        const int64_t n = d.numel();
        const float norm =
            (reduction == Reduction::Sum) ? 1.0f
                                          : (float)(1.0 / reductionDivisor(
                                                               reduction, detail::rowsOf(in.pred)));
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i) || !(tp[i] > 0.0f)) {
                dp[i] = 0.0f;   /* 掩掉的位置与 t=0 的位置: 精确的 0 */
                continue;
            }
            dp[i] = -(tp[i] / prob(pp[i])) * norm;
        }
        return d;
    }

protected:
    /* 概率下限 (diag.h 的 `p > kFloor ? p : kFloor`) */
    float prob(float p) const { return (p > m_floor) ? p : m_floor; }

    float m_floor;
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_CROSS_ENTROPY_H
