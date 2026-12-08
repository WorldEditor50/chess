/*
 * ============================================================================
 *  rlcore/layers/conv.h - Conv1d / Conv2d (stride=1, padding=0, 无 dilation)
 * ============================================================================
 *
 *  形状:
 *    Conv1d: x (N, C, L)     W (O, C, K)        b (O)  y (N, O, L-K+1)
 *    Conv2d: x (N, C, H, Wd) W (O, C, KH, KW)   b (O)  y (N, O, H-KH+1, Wd-KW+1)
 *
 *  前向/反向都是朴素直接卷积 —— 先保证语义与梯度正确 (闸门见 test_rlcore_layers 的
 *  有限差分); 性能路径 (im2col + GEMM) 留到接线时, 因为 im2col 的列序一旦错就是静默错位。
 *  bias=false 时不建 b (paramCount 少 O 个)。
 */
#ifndef RLCORE_LAYERS_CONV_H
#define RLCORE_LAYERS_CONV_H

#include <cmath>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

class Conv1d : public iLayer
{
public:
    Conv1d(int inCh, int outCh, int kernel, bool bias = true, unsigned seed = 0x5A5Au)
        : m_cin(inCh), m_cout(outCh), m_k(kernel), m_bias(bias),
          m_W(outCh, inCh, kernel), m_b(outCh)
    {
        if (inCh <= 0 || outCh <= 0 || kernel <= 0) {
            throw std::invalid_argument("RL::layers::Conv1d: 尺寸必须为正");
        }
        initWeights(seed);
        std::vector<Tensor *> ps;
        ps.push_back(&m_W);
        if (m_bias) { ps.push_back(&m_b); }
        m_params = ps;
        detail::bindGrads(m_params, m_gradStore, m_grads);
    }

    const char *name() const override { return "Conv1d"; }
    int64_t paramCount() const override
    {
        return (int64_t)m_W.numel() + (m_bias ? (int64_t)m_b.numel() : 0);
    }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "Conv1d::forward");
        const int N = x.shape()[0], C = x.shape()[1], L = x.shape()[2];
        if (C != m_cin) { throw std::invalid_argument("RL::layers::Conv1d: 通道数不匹配"); }
        if (L < m_k) { throw std::invalid_argument("RL::layers::Conv1d: 序列短于核"); }
        const int Lo = L - m_k + 1;
        m_x = x.isContiguous() ? x : x.contiguous();
        m_xshape = x.shape();
        Tensor y{N, m_cout, Lo};
        const float *xp = m_x.data();
        const float *wp = m_W.data();
        const float *bp = m_bias ? m_b.data() : nullptr;
        float *yp = y.data();
        for (int n = 0; n < N; ++n) {
            for (int o = 0; o < m_cout; ++o) {
                const float biasv = bp ? bp[o] : 0.0f;
                for (int l = 0; l < Lo; ++l) {
                    double acc = (double)biasv;
                    for (int c = 0; c < C; ++c) {
                        const float *xrow =
                            xp + (((std::size_t)n * (std::size_t)C + (std::size_t)c) *
                                  (std::size_t)L);
                        const float *wk =
                            wp + (((std::size_t)o * (std::size_t)C + (std::size_t)c) *
                                  (std::size_t)m_k);
                        for (int k = 0; k < m_k; ++k) { acc += (double)xrow[l + k] * (double)wk[k]; }
                    }
                    yp[(((std::size_t)n * (std::size_t)m_cout + (std::size_t)o) *
                        (std::size_t)Lo) + (std::size_t)l] = (float)acc;
                }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "Conv1d::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Conv1d::backward: 先 forward"); }
        const int N = m_xshape[0], C = m_xshape[1], L = m_xshape[2];
        const int Lo = L - m_k + 1;
        if (dY.shape()[1] != m_cout || dY.shape()[2] != Lo) {
            throw std::invalid_argument("RL::layers::Conv1d::backward: dY 形状不符");
        }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{N, C, L};
        dX.fill(0.0f);
        const float *xp = m_x.data();
        const float *wp = m_W.data();
        const float *dp = dyc.data();
        float *dxp = dX.data();
        float *gw = m_grads[0]->data();
        float *gb = m_bias ? m_grads[1]->data() : nullptr;
        for (int n = 0; n < N; ++n) {
            for (int o = 0; o < m_cout; ++o) {
                for (int l = 0; l < Lo; ++l) {
                    const float g =
                        dp[(((std::size_t)n * (std::size_t)m_cout + (std::size_t)o) *
                            (std::size_t)Lo) + (std::size_t)l];
                    if (gb) { gb[o] += g; }
                    for (int c = 0; c < C; ++c) {
                        float *drow = dxp + (((std::size_t)n * (std::size_t)C + (std::size_t)c) *
                                             (std::size_t)L);
                        const float *xrow = xp + (((std::size_t)n * (std::size_t)C +
                                                   (std::size_t)c) * (std::size_t)L);
                        const float *wrow = wp + (((std::size_t)o * (std::size_t)C +
                                                   (std::size_t)c) * (std::size_t)m_k);
                        float *gwrow = gw + (((std::size_t)o * (std::size_t)C +
                                              (std::size_t)c) * (std::size_t)m_k);
                        for (int k = 0; k < m_k; ++k) {
                            drow[l + k] += g * wrow[k];        /* 用权重, 先读后写 */
                            gwrow[k] += g * xrow[l + k];
                        }
                    }
                }
            }
        }
        return dX;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    Tensor &weight() { return m_W; }
    Tensor &bias() { return m_b; }

private:
    void initWeights(unsigned seed)
    {
        m_W.fill(0.0f);
        m_b.fill(0.0f);
        unsigned state = seed;
        const float scale = std::sqrt(6.0f / (float)(m_cin * m_k + m_cout * m_k));
        float *p = m_W.data();
        for (int64_t i = 0; i < m_W.numel(); ++i) {
            state = state * 1664525u + 1013904223u;
            const float u = (float)((state >> 8) & 0xFFFFFF) / 16777216.0f;
            p[i] = (u * 2.0f - 1.0f) * scale;
        }
    }

    int m_cin, m_cout, m_k;
    bool m_bias;
    Tensor m_W, m_b;
    Tensor m_x;
    Shape m_xshape;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

class Conv2d : public iLayer
{
public:
    Conv2d(int inCh, int outCh, int kh, int kw, bool bias = true, unsigned seed = 0xC0FFEEu)
        : m_cin(inCh), m_cout(outCh), m_kh(kh), m_kw(kw), m_bias(bias),
          m_W(outCh, inCh, kh, kw), m_b(outCh)
    {
        if (inCh <= 0 || outCh <= 0 || kh <= 0 || kw <= 0) {
            throw std::invalid_argument("RL::layers::Conv2d: 尺寸必须为正");
        }
        m_W.fill(0.0f);
        m_b.fill(0.0f);
        unsigned state = seed;
        const float scale = std::sqrt(6.0f / (float)(inCh * kh * kw + outCh * kh * kw));
        float *p = m_W.data();
        for (int64_t i = 0; i < m_W.numel(); ++i) {
            state = state * 1664525u + 1013904223u;
            const float u = (float)((state >> 8) & 0xFFFFFF) / 16777216.0f;
            p[i] = (u * 2.0f - 1.0f) * scale;
        }
        std::vector<Tensor *> ps;
        ps.push_back(&m_W);
        if (m_bias) { ps.push_back(&m_b); }
        m_params = ps;
        detail::bindGrads(m_params, m_gradStore, m_grads);
    }

    const char *name() const override { return "Conv2d"; }
    int64_t paramCount() const override
    {
        return (int64_t)m_W.numel() + (m_bias ? (int64_t)m_b.numel() : 0);
    }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 4, "Conv2d::forward");
        const int N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], Wd = x.shape()[3];
        if (C != m_cin) { throw std::invalid_argument("RL::layers::Conv2d: 通道数不匹配"); }
        const int Ho = H - m_kh + 1, Wo = Wd - m_kw + 1;
        if (Ho <= 0 || Wo <= 0) { throw std::invalid_argument("RL::layers::Conv2d: 图小于核"); }
        m_x = x.isContiguous() ? x : x.contiguous();
        m_xshape = x.shape();
        Tensor y{N, m_cout, Ho, Wo};
        const float *xp = m_x.data();
        const float *wp = m_W.data();
        const float *bp = m_bias ? m_b.data() : nullptr;
        float *yp = y.data();
        for (int n = 0; n < N; ++n) {
            for (int o = 0; o < m_cout; ++o) {
                const float biasv = bp ? bp[o] : 0.0f;
                for (int ho = 0; ho < Ho; ++ho) {
                    for (int wo = 0; wo < Wo; ++wo) {
                        float acc = biasv;
                        for (int c = 0; c < C; ++c) {
                            for (int kh = 0; kh < m_kh; ++kh) {
                                for (int kw = 0; kw < m_kw; ++kw) {
                                    const std::size_t xo =
                                        (((std::size_t)n * (std::size_t)C + (std::size_t)c) *
                                             (std::size_t)H +
                                         (std::size_t)(ho + kh)) *
                                            (std::size_t)Wd +
                                        (std::size_t)(wo + kw);
                                    const std::size_t wo2 =
                                        (((std::size_t)o * (std::size_t)C + (std::size_t)c) *
                                             (std::size_t)m_kh +
                                         (std::size_t)kh) *
                                            (std::size_t)m_kw +
                                        (std::size_t)kw;
                                    acc += xp[xo] * wp[wo2];
                                }
                            }
                        }
                        yp[(((std::size_t)n * (std::size_t)m_cout + (std::size_t)o) *
                                (std::size_t)Ho +
                            (std::size_t)ho) *
                               (std::size_t)Wo +
                           (std::size_t)wo] = acc;
                    }
                }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 4, "Conv2d::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Conv2d::backward: 先 forward"); }
        const int N = m_xshape[0], C = m_xshape[1], H = m_xshape[2], Wd = m_xshape[3];
        const int Ho = H - m_kh + 1, Wo = Wd - m_kw + 1;
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{N, C, H, Wd};
        dX.fill(0.0f);
        const float *xp = m_x.data();
        const float *wp = m_W.data();
        const float *dp = dyc.data();
        float *dxp = dX.data();
        float *gw = m_grads[0]->data();
        float *gb = m_bias ? m_grads[1]->data() : nullptr;
        for (int n = 0; n < N; ++n) {
            for (int o = 0; o < m_cout; ++o) {
                for (int ho = 0; ho < Ho; ++ho) {
                    for (int wo = 0; wo < Wo; ++wo) {
                        const float g =
                            dp[(((std::size_t)n * (std::size_t)m_cout + (std::size_t)o) *
                                    (std::size_t)Ho +
                                (std::size_t)ho) *
                                   (std::size_t)Wo +
                               (std::size_t)wo];
                        if (gb) { gb[o] += g; }
                        for (int c = 0; c < C; ++c) {
                            for (int kh = 0; kh < m_kh; ++kh) {
                                for (int kw = 0; kw < m_kw; ++kw) {
                                    const std::size_t xo =
                                        (((std::size_t)n * (std::size_t)C + (std::size_t)c) *
                                             (std::size_t)H +
                                         (std::size_t)(ho + kh)) *
                                            (std::size_t)Wd +
                                        (std::size_t)(wo + kw);
                                    const std::size_t wo2 =
                                        (((std::size_t)o * (std::size_t)C + (std::size_t)c) *
                                             (std::size_t)m_kh +
                                         (std::size_t)kh) *
                                            (std::size_t)m_kw +
                                        (std::size_t)kw;
                                    dxp[xo] += g * wp[wo2];        /* 用权重 */
                                    gw[wo2] += g * xp[xo];
                                }
                            }
                        }
                    }
                }
            }
        }
        return dX;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
    }

    Tensor &weight() { return m_W; }
    Tensor &bias() { return m_b; }

private:
    int m_cin, m_cout, m_kh, m_kw;
    bool m_bias;
    Tensor m_W, m_b;
    Tensor m_x;
    Shape m_xshape;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_CONV_H
