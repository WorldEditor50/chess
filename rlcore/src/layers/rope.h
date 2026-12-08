/*
 * ============================================================================
 *  rlcore/layers/rope.h - 旋转位置编码 (RoPE)
 * ============================================================================
 *
 *  形状: x (B, T, D), D 必须为偶数; 位置 = 时间下标 t (可加偏移)。
 *  每一对相邻维度 (2i, 2i+1) 作为二维向量旋转:
 *      angle_i(t) = t · base^(-2i/D)
 *      y0 = x0·cos - x1·sin ;  y1 = x0·sin + x1·cos
 *  反向就是**转置旋转** (逆旋转):
 *      dx0 = dy0·cos + dy1·sin ;  dx1 = -dy0·sin + dy1·cos
 *  无参数 (paramCount==0); 反向不依赖 forward 缓存的位置 —— 位置是确定的。
 *  闸门: ① 旋转保范数; ② df 与有限差分对拍 (见 test_rlcore_layers)。
 */
#ifndef RLCORE_LAYERS_ROPE_H
#define RLCORE_LAYERS_ROPE_H

#include <cmath>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

class RoPE : public iLayer
{
public:
    RoPE(int dim, float base = 10000.0f) : m_dim(dim), m_base(base)
    {
        if (dim <= 0 || (dim % 2) != 0) {
            throw std::invalid_argument("RL::layers::RoPE: dim 必须是正偶数");
        }
        m_invFreq.resize((std::size_t)(dim / 2));
        for (int i = 0; i < dim / 2; ++i) {
            m_invFreq[(std::size_t)i] = std::pow(m_base, -2.0f * (float)i / (float)dim);
        }
    }

    const char *name() const override { return "RoPE"; }
    int64_t paramCount() const override { return 0; }

    /* posOffset: 时间下标的起点 (增量推理时传已见长度) */
    Tensor forward(const Tensor &x, int posOffset)   /* 无默认值: 否则与下面的 1 参 override 冲突 */
    {
        detail::requireInput(x, 3, "RoPE::forward");
        const int B = x.shape()[0], T = x.shape()[1], D = x.shape()[2];
        if (D != m_dim) { throw std::invalid_argument("RL::layers::RoPE: 末维与 dim 不符"); }
        m_shape = x.shape();
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        Tensor y{B, T, D};
        const float *xp = xc.data();
        float *yp = y.data();
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const std::size_t base =
                    ((std::size_t)b * (std::size_t)T + (std::size_t)t) * (std::size_t)D;
                for (int i = 0; i < D / 2; ++i) {
                    const float ang = (float)(t + posOffset) * m_invFreq[(std::size_t)i];
                    const float c = std::cos(ang), s = std::sin(ang);
                    const std::size_t j0 = base + (std::size_t)(2 * i);
                    const float x0 = xp[j0], x1 = xp[j0 + 1];
                    yp[j0] = x0 * c - x1 * s;
                    yp[j0 + 1] = x0 * s + x1 * c;
                }
            }
        }
        m_posOffset = posOffset;
        return y;
    }

    Tensor forward(const Tensor &x) override { return forward(x, 0); }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "RoPE::backward");
        const int B = dY.shape()[0], T = dY.shape()[1], D = dY.shape()[2];
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{B, T, D};
        const float *dp = dyc.data();
        float *dxp = dX.data();
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < T; ++t) {
                const std::size_t base =
                    ((std::size_t)b * (std::size_t)T + (std::size_t)t) * (std::size_t)D;
                for (int i = 0; i < D / 2; ++i) {
                    const float ang = (float)(t + m_posOffset) * m_invFreq[(std::size_t)i];
                    const float c = std::cos(ang), s = std::sin(ang);
                    const std::size_t j0 = base + (std::size_t)(2 * i);
                    const float y0 = dp[j0], y1 = dp[j0 + 1];
                    dxp[j0] = y0 * c + y1 * s;
                    dxp[j0 + 1] = -y0 * s + y1 * c;
                }
            }
        }
        return dX;
    }

    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

    int dim() const { return m_dim; }

private:
    int m_dim;
    float m_base;
    std::vector<float> m_invFreq;
    Shape m_shape;
    int m_posOffset = 0;
    std::vector<Tensor *> m_grads;      /* 空: 无参数 */
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_ROPE_H
