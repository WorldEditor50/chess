/*
 * ============================================================================
 *  rlcore/optim/sgd.h - SGD / 动量 SGD / Adagrad (C8)
 * ============================================================================
 *
 *  与 chinesechess/src/rl/optimize.h 的 `Optimize::SGD` / `SGDM` / `Adagrad` **逐位同口径**:
 *
 *      SGD   : w = (1−γ)·w − lr·dw
 *      SGDM  : m = (1−γ)·m − α·dw ;  w −= lr·m          ← 注意 γ 是动量衰减, 两处都用它
 *      Ada   : r += dw² ;  w = (1−γ)·w − lr·dw/(√r + 1e-9)
 *
 *  裁剪在 `iOptimizer` 里统一做（默认 per-tensor unit norm，与 chess 的老行为一致）。
 *  这里刻意**不复用 `linalg` 的逐元素函数**：`linalg` 的 `*To` 都是"累加到出参"语义，
 *  而这里是原地更新 w，一行循环比拼三层调用更清楚，也保证与 chess 的累加顺序一致。
 * ============================================================================
 */
#ifndef RLCORE_OPTIM_SGD_H
#define RLCORE_OPTIM_SGD_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "optim/optimizer.h"

namespace RL {
namespace optim {

/* 普通 SGD（γ=0 时就是标准 SGD） */
class Sgd : public iOptimizer
{
public:
    explicit Sgd(float lr = 0.001f, float weightDecay = 0.0f)
        : m_lr(lr), m_gamma(weightDecay)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::Sgd: lr 必须为正"); }
    }
    const char *name() const override { return "SGD"; }
    using iOptimizer::step;

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        clipIfNeeded(grads);
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                w[i] = (1.0f - m_gamma) * w[i] - m_lr * dw[i];
            }
        }
        finish(grads);
    }

    float learningRate() const { return m_lr; }
    void setLearningRate(float v) { m_lr = v; }

private:
    float m_lr = 0.001f;
    float m_gamma = 0.0f;
};

/* 动量 SGD: m = (1−γ)·m − α·dw ; w −= lr·m */
class Sgdm : public iOptimizer
{
public:
    explicit Sgdm(float lr = 0.001f, float momentum = 0.9f, float weightDecay = 0.0f)
        : m_lr(lr), m_alpha(momentum), m_gamma(weightDecay)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::Sgdm: lr 必须为正"); }
    }
    const char *name() const override { return "SGDM"; }
    using iOptimizer::step;

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        detail::ensureState(m_m, params, true);
        clipIfNeeded(grads);
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            float *mm = m_m[k].data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                mm[i] = (1.0f - m_gamma) * mm[i] - dw[i] * m_alpha;
                w[i] -= m_lr * mm[i];
            }
        }
        finish(grads);
    }

private:
    float m_lr, m_alpha, m_gamma;
    std::vector<Tensor> m_m;
};

/* Adagrad: r += dw² ; w = (1−γ)·w − lr·dw/(√r + 1e-9) */
class Adagrad : public iOptimizer
{
public:
    explicit Adagrad(float lr = 0.01f, float weightDecay = 0.0f)
        : m_lr(lr), m_gamma(weightDecay)
    {
        if (lr <= 0.0f) { throw std::invalid_argument("RL::optim::Adagrad: lr 必须为正"); }
    }
    const char *name() const override { return "Adagrad"; }
    using iOptimizer::step;

    void step(const std::vector<Tensor *> &params, const std::vector<Tensor *> &grads) override
    {
        detail::requireAligned(params, grads);
        detail::ensureState(m_r, params, true);
        clipIfNeeded(grads);
        for (std::size_t k = 0; k < params.size(); ++k) {
            float *w = params[k]->data();
            const float *dw = grads[k]->data();
            float *r = m_r[k].data();
            const int64_t n = params[k]->numel();
            for (int64_t i = 0; i < n; ++i) {
                r[i] += dw[i] * dw[i];
                w[i] = (1.0f - m_gamma) * w[i] - m_lr * dw[i] / (std::sqrt(r[i]) + 1e-9f);
            }
        }
        finish(grads);
    }

private:
    float m_lr, m_gamma;
    std::vector<Tensor> m_r;
};

}  // namespace optim
}  // namespace RL

#endif  // RLCORE_OPTIM_SGD_H
