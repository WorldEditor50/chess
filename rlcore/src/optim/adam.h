/*
 * ============================================================================
 *  rlcore/optim/adam.h - Adam (C8)
 * ============================================================================
 *
 *  与 chinesechess/src/rl/optimize.h 的 `Optimize::Adam` **逐位同口径**:
 *
 *      m  = α·m + (1−α)·dw
 *      v  = β·v + (1−β)·dw²
 *      m̂  = m/(1−αᵗ) ,  v̂ = v/(1−βᵗ)            ← 偏差修正
 *      w  = (1−γ)·w − lr·m̂/(√v̂ + 1e-9)
 *
 *  ⚠ **参数语义与论文命名相反**（这是 chess 的历史口径，照搬不改，免得从 chess 迁过来的
 *  调用点"形参错位"）:
 *    * `alpha` = **一阶矩**的衰减系数（论文 β1，常取 0.9）；
 *    * `beta`  = **二阶矩**的衰减系数（论文 β2）。
 *
 *  ⚠ **偏差修正的幂是本对象的状态**：`m_alphaPow` 从 1 开始，每次 `step` 前
 *  `*= alpha`（与 chess `Net::AdamMode` 的 `alpha_ *= alpha` 一致）。所以
 *  "新建一个 Adam 对象" = "从 t=1 重来" —— 这条在 chess 的 M1 文档里明确写过，
 *  也是后台训练每轮新建 clone 时必须知道的事。需要手工控制时用
 *  `setAutoBiasCorrection(false)` + `setBiasCorrectionPowers(aPow, bPow)`。
 *
 *  权重衰减是**解耦**形式（`(1−γ)·w`，不是 `g += γ·w`），也就是 AdamW 的形式 ——
 *  chess 的 PPO 注释里对此有专门说明（"本工程结构上已经是 AdamW"）。
 * ============================================================================
 */
#ifndef RLCORE_OPTIM_ADAM_H
#define RLCORE_OPTIM_ADAM_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "optim/optimizer.h"

namespace RL {
namespace optim {

class Adam : public iOptimizer
{
public:
    Adam(float lr = 0.001f, float alpha = 0.9f, float beta = 0.999f,
         float weightDecay = 0.0f, bool autoBiasCorrection = true)
        : m_lr(lr), m_alpha(alpha), m_beta(beta), m_gamma(weightDecay),
          m_autoBias(autoBiasCorrection)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::Adam: lr 必须为正"); }
        if (alpha <= 0.0f || alpha >= 1.0f) {
            throw std::invalid_argument("RL::optim::Adam: alpha 必须在 (0,1)");
        }
        if (beta <= 0.0f || beta >= 1.0f) {
            throw std::invalid_argument("RL::optim::Adam: beta 必须在 (0,1)");
        }
    }
    const char *name() const override { return "Adam"; }
    using iOptimizer::step;

    /* 手工控制偏差修正: 关掉自动累乘, 直接用给定的幂 (与 chess 的 alpha_/beta_ 形参等价) */
    void setAutoBiasCorrection(bool on) { m_autoBias = on; }
    void setBiasCorrectionPowers(float alphaPow, float betaPow)
    {
        m_alphaPow = alphaPow;
        m_betaPow = betaPow;
        m_autoBias = false;
    }
    float alphaPower() const { return m_alphaPow; }
    float betaPower() const { return m_betaPow; }

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        detail::ensureState(m_m, params, true);
        detail::ensureState(m_v, params, true);
        clipIfNeeded(grads);
        if (m_autoBias) {
            m_alphaPow *= m_alpha;
            m_betaPow *= m_beta;
        }
        const float aCorr = 1.0f - m_alphaPow;      /* 与 chess 的 (1 − alpha_) 同口径 */
        const float bCorr = 1.0f - m_betaPow;
        if (!(aCorr > 0.0f) || !(bCorr > 0.0f)) {
            throw std::logic_error("RL::optim::Adam: 偏差修正分量为 0 (alphaPow/betaPow 是否给了 1?)");
        }
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            float *mm = m_m[k].data();
            float *vv = m_v[k].data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                mm[i] = m_alpha * mm[i] + (1.0f - m_alpha) * dw[i];
                vv[i] = m_beta * vv[i] + (1.0f - m_beta) * dw[i] * dw[i];
                const float mHat = mm[i] / aCorr;
                const float vHat = vv[i] / bCorr;
                w[i] = (1.0f - m_gamma) * w[i] - m_lr * mHat / (std::sqrt(vHat) + 1e-9f);
            }
        }
        finish(grads);
    }

private:
    float m_lr, m_alpha, m_beta, m_gamma;
    bool m_autoBias = true;
    float m_alphaPow = 1.0f, m_betaPow = 1.0f;
    std::vector<Tensor> m_m, m_v;
};

}  // namespace optim
}  // namespace RL

#endif  // RLCORE_OPTIM_ADAM_H
