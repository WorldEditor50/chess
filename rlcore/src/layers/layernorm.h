/*
 * ============================================================================
 *  rlcore/layers/layernorm.h - LayerNorm (沿最后一维逐行, 有偏方差)
 * ============================================================================
 *
 *  形状:  x (..., D)   gamma (D)   beta (D)   y (..., D)
 *        秩 >= 2 (B,D) 与 (B,T,D) 都支持: 前面的维**摊平成行**, 每行独立归一化。
 *        摊平实现 (而不是给 3-D 单开一份) 的理由: 两套循环迟早漂, 而"沿最后一维"
 *        的定义与秩无关。
 *
 *  前向:  mu = mean_d(x);  var = mean_d((x-mu)²) (有偏, 与生产实现同口径);
 *         sig = sqrt(var + eps);  xhat = (x-mu)/sig;  y = gamma*xhat + beta
 *  反向:  dX = (gamma/sig) ⊙ (dY - mean_d(dY) - xhat·mean_d(dY·xhat))
 *         dGamma += Σ_rows dY·xhat;   dBeta += Σ_rows dY
 *  反向公式是标准结果 (逐行独立), 与有限差分闸门对拍过 (见 test_rlcore_layers)。
 */
#ifndef RLCORE_LAYERS_LAYERNORM_H
#define RLCORE_LAYERS_LAYERNORM_H

#include <cmath>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

class LayerNorm : public iLayer
{
public:
    LayerNorm(int dim, float eps = 1e-5f) : m_dim(dim), m_eps(eps), m_gamma(dim), m_beta(dim)
    {
        if (dim <= 0) { throw std::invalid_argument("RL::layers::LayerNorm: dim 必须为正"); }
        m_gamma.fill(1.0f);
        m_beta.fill(0.0f);
        m_params.push_back(&m_gamma);
        m_params.push_back(&m_beta);
        detail::bindGrads(m_params, m_gradStore, m_grads);
    }

    const char *name() const override { return "LayerNorm"; }
    int64_t paramCount() const override { return (int64_t)m_dim * 2; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "LayerNorm::forward");
        if (x.rank() < 2) {
            throw std::invalid_argument("RL::layers::LayerNorm: 输入至少 2 维 (..., D)");
        }
        if ((int)x.shape()[x.rank() - 1] != m_dim) {
            throw std::invalid_argument("RL::layers::LayerNorm: 末维 " +
                                        std::to_string((long long)x.shape()[x.rank() - 1]) +
                                        " 与 dim " + std::to_string(m_dim) + " 不符");
        }
        const int rows = (int)(x.numel() / (int64_t)m_dim);   /* 前面各维摊平成行 */
        m_shape = x.shape();
        m_rows = rows;
        m_x = x.isContiguous() ? x : x.contiguous();
        m_xhat = Tensor{rows, m_dim};
        m_sig = Tensor{rows};
        Tensor y{rows, m_dim};
        const float *xp = m_x.data();
        const float *gp = m_gamma.data();
        const float *bp = m_beta.data();
        float *yp = y.data();
        float *xh = m_xhat.data();
        float *sg = m_sig.data();
        for (int b = 0; b < rows; ++b) {
            const float *row = xp + (std::size_t)b * (std::size_t)m_dim;
            float *oh = xh + (std::size_t)b * (std::size_t)m_dim;
            float *oy = yp + (std::size_t)b * (std::size_t)m_dim;
            double mu = 0.0;
            for (int j = 0; j < m_dim; ++j) { mu += (double)row[j]; }
            mu /= (double)m_dim;
            double var = 0.0;
            for (int j = 0; j < m_dim; ++j) {
                const double d = (double)row[j] - mu;
                var += d * d;
            }
            var /= (double)m_dim;
            const float sig = (float)std::sqrt(var + (double)m_eps);
            sg[b] = sig;
            for (int j = 0; j < m_dim; ++j) {
                const float v = (row[j] - (float)mu) / sig;
                oh[j] = v;
                oy[j] = gp[j] * v + bp[j];
            }
        }
        /* 把 (rows, dim) 还原成原形状 (秩 ≥ 2 时 view 是零拷贝) */
        return y.view(m_shape);
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "LayerNorm::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::LayerNorm::backward: 先 forward"); }
        if (dY.numel() != m_x.numel()) {
            throw std::invalid_argument("RL::layers::LayerNorm::backward: dY 元素数不符");
        }
        const int rows = m_rows;
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{rows, m_dim};
        const float *dp = dYc.data();
        const float *xh = m_xhat.data();
        const float *gp = m_gamma.data();
        const float *sg = m_sig.data();
        float *dxp = dX.data();
        float *gg = m_grads[0]->data();
        float *gb = m_grads[1]->data();
        for (int b = 0; b < rows; ++b) {
            const float *drow = dp + (std::size_t)b * (std::size_t)m_dim;
            const float *hrow = xh + (std::size_t)b * (std::size_t)m_dim;
            float *orow = dxp + (std::size_t)b * (std::size_t)m_dim;
            const float sig = sg[b];
            double mean_dy = 0.0, mean_dy_xhat = 0.0;
            for (int j = 0; j < m_dim; ++j) {
                mean_dy += (double)drow[j];
                mean_dy_xhat += (double)drow[j] * (double)hrow[j];
            }
            mean_dy /= (double)m_dim;
            mean_dy_xhat /= (double)m_dim;
            for (int j = 0; j < m_dim; ++j) {
                const float dnorm =
                    drow[j] - (float)mean_dy - hrow[j] * (float)mean_dy_xhat;
                orow[j] = dnorm * gp[j] / sig;
                gg[j] += drow[j] * hrow[j];
                gb[j] += drow[j];
            }
        }
        return dX.view(m_shape);
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    Tensor &gamma() { return m_gamma; }
    Tensor &beta() { return m_beta; }

private:
    int m_dim;
    float m_eps;
    int m_rows = 0;
    Shape m_shape;
    Tensor m_gamma;
    Tensor m_beta;
    Tensor m_x, m_xhat, m_sig;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_LAYERNORM_H
