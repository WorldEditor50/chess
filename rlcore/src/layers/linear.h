/*
 * ============================================================================
 *  rlcore/layers/linear.h - 全连接层 (y = x·Wᵀ + b)
 * ============================================================================
 *
 *  形状约定 (行主序 2-D):  x (B, in)   W (out, in)   b (out)   y (B, out)
 *  前向: y = x·Wᵀ + b            —— 走 linalg::matmulNtAcc (A·Bᵀ 内核)
 *  反向: dX = dY·W               —— linalg::matmulAcc   (A·B)
 *        dW += dYᵀ·x             —— linalg::matmulTnAcc (Aᵀ·B)
 *        db += Σ_rows dY         —— 逐列求和 (行 = batch)
 *  bias=false 时 b 不存在 (paramCount 少 out 个)。
 */
#ifndef RLCORE_LAYERS_LINEAR_H
#define RLCORE_LAYERS_LINEAR_H

#include <cmath>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/gemm.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

using RL::linalg::matmulAcc;
using RL::linalg::matmulNtAcc;
using RL::linalg::matmulTnAcc;

class Linear : public iLayer
{
public:
    explicit Linear(int inDim, int outDim, bool bias = true, unsigned seed = 0u)
        : m_in(inDim), m_out(outDim), m_bias(bias),
          m_W(outDim, inDim), m_b(outDim)
    {
        if (inDim <= 0 || outDim <= 0) {
            throw std::invalid_argument("RL::layers::Linear: 维度必须为正");
        }
        m_W.fill(0.0f);
        m_b.fill(0.0f);
        /* 确定性初始化 (Xavier-uniform): 便于测试与可复现 */
        unsigned state = seed ? seed : 0x1234567u;
        const float scale = std::sqrt(6.0f / (float)(inDim + outDim));
        float *p = m_W.data();
        for (int64_t i = 0; i < m_W.numel(); ++i) {
            state = state * 1664525u + 1013904223u;
            const float u = (float)((state >> 8) & 0xFFFFFF) / 16777216.0f;   /* [0,1) */
            p[i] = (u * 2.0f - 1.0f) * scale;
        }
        std::vector<Tensor *> ps;
        ps.push_back(&m_W);
        if (m_bias) { ps.push_back(&m_b); }
        m_params = ps;
        detail::bindGrads(m_params, m_gradStore, m_grads);
    }

    const char *name() const override { return "Linear"; }
    int64_t paramCount() const override
    {
        return (int64_t)m_W.numel() + (m_bias ? (int64_t)m_b.numel() : 0);
    }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "Linear::forward");
        if ((int)x.shape()[1] != m_in) {
            throw std::invalid_argument("RL::layers::Linear: 输入列数 " +
                                        std::to_string(x.shape()[1]) + " != inDim " +
                                        std::to_string(m_in));
        }
        m_x = x.isContiguous() ? x : x.contiguous();
        Tensor y{(int)x.shape()[0], m_out};
        y.fill(0.0f);
        matmulNtAcc(y, m_x, m_W);                 /* y += x·Wᵀ */
        if (m_bias) {
            float *yp = y.data();
            const float *bp = m_b.data();
            for (int b = 0; b < y.shape()[0]; ++b) {
                float *row = yp + (std::size_t)b * (std::size_t)m_out;
                for (int j = 0; j < m_out; ++j) { row[j] += bp[j]; }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 2, "Linear::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Linear::backward: 先 forward"); }
        if (dY.shape()[1] != m_out) {
            throw std::invalid_argument("RL::layers::Linear::backward: dY 列数不匹配");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{(int)m_x.shape()[0], m_in};
        dX.fill(0.0f);
        matmulAcc(dX, dYc, m_W);                  /* dX = dY·W */
        /* dW += dYᵀ·x  (out,in) = (B,out)ᵀ·(B,in) */
        matmulTnAcc(*m_grads[0], dYc, m_x);
        if (m_bias) {
            /* db += Σ_rows dY */
            float *gb = m_grads[1]->data();
            const float *dp = dYc.data();
            for (int b = 0; b < dYc.shape()[0]; ++b) {
                const float *row = dp + (std::size_t)b * (std::size_t)m_out;
                for (int j = 0; j < m_out; ++j) { gb[j] += row[j]; }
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
    int inDim() const { return m_in; }
    int outDim() const { return m_out; }

private:
    int m_in;
    int m_out;
    bool m_bias;
    Tensor m_W;
    Tensor m_b;
    Tensor m_x;                    /* 缓存输入 (一行一次 forward) */
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_LINEAR_H
