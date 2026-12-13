/*
 * ============================================================================
 *  rlcore/loss/kl.h - KL 散度 (与参考策略的偏离; PPO/SAC 的约束项)
 * ============================================================================
 *
 *      L = Σ_i m_i · t_i · ln( t_i / max(p_i, floor) )
 *
 *  口径与 `chinesechess/src/rl/diag.h:119` 的 `klDivergence` **逐项一致**:
 *    * 只累加 t_i > 0 的项 (t_i = 0 的项对 KL 的贡献是 0);
 *    * 概率下限 1e-12 (与 diag.h 同值), double 顺序累加;
 *    * 浮点噪声可能给出 -1e-17, **负值截到 0** (KL 不会为负)。
 *
 *  对 p 的梯度: dL/dp_i = −m_i · t_i / max(p_i, floor)  (t_i <= 0 时为 0)
 *  与 `CrossEntropy::grad` 形状相同 —— 差别只在"t 是什么"(KL 里 t 是**参考策略**,
 *  CE 里 t 是老师标签), 这也是 PPO 里 kl 项与 policy 项能共用同一个反向通道的原因。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_KL_H
#define RLCORE_LOSS_KL_H

#include <cmath>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "loss/loss.h"
#include "loss/reduction.h"

namespace RL {
namespace loss {

class KlDiv : public iLoss
{
public:
    /* [C6] 归约标签：默认 Sum（= 改动前的口径，逐位不变）；Mean 时按**行数**平均 */
    explicit KlDiv(float floor = detail::kCeFloor, Reduction r = Reduction::Sum)
        : m_floor(floor), reduction(r)
    {
        if (!(m_floor > 0.0f)) {
            throw std::invalid_argument("RL::loss::KlDiv: floor 必须为正");
        }
    }

    const char *name() const override { return "KlDiv"; }
    float floor() const { return m_floor; }
    Reduction reduction = Reduction::Sum;

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "KlDiv::value");
        detail::Masked in(pred, target, mask);
        const int64_t n = in.pred.numel();
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        double kl = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i)) { continue; }
            if (!(tp[i] > 0.0f)) { continue; }
            const double pi = (double)prob(pp[i]);
            kl += (double)tp[i] * std::log((double)tp[i] / pi);
        }
        if (kl < 0.0) { kl = 0.0; }   /* 浮点噪声; 与 diag.h 同处理 */
        return (float)(kl / reductionDivisor(reduction, detail::rowsOf(in.pred)));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "KlDiv::grad");
        detail::Masked in(pred, target, mask);
        Tensor d(in.pred.shape());
        float *dp = d.data();
        const float *pp = in.pred.data();
        const float *tp = in.target.data();
        const int64_t n = d.numel();
        const float norm = (float)(1.0 / reductionDivisor(reduction, detail::rowsOf(in.pred)));
        for (int64_t i = 0; i < n; ++i) {
            if (!detail::maskOn(in.maskPtr, i) || !(tp[i] > 0.0f)) {
                dp[i] = 0.0f;
                continue;
            }
            dp[i] = -(tp[i] / prob(pp[i])) * norm;
        }
        return d;
    }

private:
    float prob(float p) const { return (p > m_floor) ? p : m_floor; }

    float m_floor;
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_KL_H
