/*
 * ============================================================================
 *  rlcore/optim/rmsprop.h - RMSProp / AdaDelta (C8)
 * ============================================================================
 *
 *  与 chinesechess/src/rl/optimize.h 的 `Optimize::RMSProp` / `AdaDelta` **逐位同口径**:
 *
 *      RMSProp : v = ρ·v + (1−ρ)·dw² ;  w = (1−γ)·w − lr·dw/(√v + 1e-9)
 *      AdaDelta: v = ρ·v + (1−ρ)·dw² ;
 *                δ = ρ·δ + (1−ρ)·dw′² ;
 *                dw′ = √((δ+1e-9)/(v+1e-9)) ;  w = (1−γ)·w − lr·dw′
 *
 *  ⚠ RMSProp 的 `v` 有**冷启动**现象: 第一次更新时 v=(1−ρ)dw² 很小 ⇒ 步长被放大到
 *  接近 lr·dw/|dw| = lr 的量级（符号化）。chess 的 GPU 测试里用一个与 |g| 同量级的
 *  `v0` 初始化来消除这个判定噪声；本类也提供 `initV(v0)` 同一个口子。
 * ============================================================================
 */
#ifndef RLCORE_OPTIM_RMSPROP_H
#define RLCORE_OPTIM_RMSPROP_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "optim/optimizer.h"

namespace RL {
namespace optim {

class RmsProp : public iOptimizer
{
public:
    explicit RmsProp(float lr = 0.001f, float rho = 0.9f, float weightDecay = 0.0f)
        : m_lr(lr), m_rho(rho), m_gamma(weightDecay)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::RmsProp: lr 必须为正"); }
        if (rho <= 0.0f || rho >= 1.0f) {
            throw std::invalid_argument("RL::optim::RmsProp: rho 必须在 (0,1)");
        }
    }
    const char *name() const override { return "RMSProp"; }
    using iOptimizer::step;

    /* 冷启动时的 v 初值（0 = 标准冷启动；给 |g| 同量级的值可消除符号抖动） */
    void setV0(float v0) { m_v0 = v0; }

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        const bool fresh = m_v.empty();
        detail::ensureState(m_v, params, true);
        if (fresh && m_v0 != 0.0f) {
            for (Tensor &t : m_v) {
                float *p = t.data();
                for (int64_t i = 0; i < t.numel(); ++i) { p[i] = m_v0; }
            }
        }
        clipIfNeeded(grads);
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            float *v = m_v[k].data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                v[i] = m_rho * v[i] + (1.0f - m_rho) * dw[i] * dw[i];
                w[i] = (1.0f - m_gamma) * w[i] - m_lr * dw[i] / (std::sqrt(v[i]) + 1e-9f);
            }
        }
        finish(grads);
    }

private:
    float m_lr, m_rho, m_gamma;
    float m_v0 = 0.0f;
    std::vector<Tensor> m_v;
};

class AdaDelta : public iOptimizer
{
public:
    explicit AdaDelta(float lr = 1.0f, float rho = 0.95f, float weightDecay = 0.0f)
        : m_lr(lr), m_rho(rho), m_gamma(weightDecay)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::AdaDelta: lr 必须为正"); }
        if (rho <= 0.0f || rho >= 1.0f) {
            throw std::invalid_argument("RL::optim::AdaDelta: rho 必须在 (0,1)");
        }
    }
    const char *name() const override { return "AdaDelta"; }
    using iOptimizer::step;

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        detail::ensureState(m_v, params, true);
        detail::ensureState(m_delta, params, true);
        detail::ensureState(m_dwPrime, params, true);
        clipIfNeeded(grads);
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            float *v = m_v[k].data();
            float *delta = m_delta[k].data();
            float *dwPrime = m_dwPrime[k].data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                v[i] = m_rho * v[i] + (1.0f - m_rho) * dw[i] * dw[i];
                delta[i] = m_rho * delta[i] + (1.0f - m_rho) * dwPrime[i] * dwPrime[i];
                dwPrime[i] = std::sqrt((delta[i] + 1e-9f) / (v[i] + 1e-9f));
                w[i] = (1.0f - m_gamma) * w[i] - m_lr * dwPrime[i];
            }
        }
        finish(grads);
    }

private:
    float m_lr, m_rho, m_gamma;
    std::vector<Tensor> m_v, m_delta, m_dwPrime;
};

}  // namespace optim
}  // namespace RL

#endif  // RLCORE_OPTIM_RMSPROP_H
