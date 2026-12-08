/*
 * ============================================================================
 *  rlcore/layers/pool.h - 最大池化 / 平均池化 (1-D 与 2-D)
 * ============================================================================
 *
 *  语义照搬 chinesechess/src/rl/conv2d.hpp 的 `MaxPooling2d` / `AvgPooling2d`
 *  (只是把布局换成 rlcore 的 (N,C,H,W), 并去掉"就地 ei.zero()"那种 iLayer 旧约定):
 *
 *      输出几何: Ho = (H − Kh)/Sh + 1 , Wo = (W − Kw)/Sw + 1   (窗口必须完整落在输入内)
 *      最大池化: y = max(window)         反向: 梯度只回到**取到最大值的那个位置**
 *                                          (严格 `>` 比较 ⇒ 并列时取窗口内第一个)
 *      平均池化: y = Σwindow / (Kh·Kw)    反向: 把 dY/(Kh·Kw) 均分给窗口内所有位置
 *
 *  ⚠ 为什么"窗口必须完整"而不是边缘截断: chess 的几何公式就是整数除法
 *  `(H − K)/S + 1`, 截断会把"输出尺寸"和"实际参与的位置"变成两套口径, 是最容易
 *  静默错的地方。输入比核还小时本实现**响亮抛异常**(chess 那边会 clamp 成 1, 我们
 *  不照抄这一点: 那种静默退化只会把错误推到后面)。
 *
 *  ⚠ 重叠窗口 (stride < kernel) 时最大池化的反向是**累加**(多个输出可能指向同一输入
 *  位置), 平均池化同理 —— 两个实现都按 "dX[idx] += ..." 做, 不是赋值。
 *
 *  1-D 池化 = 2-D 池化在 (N,C,1,L) 上做 kh=1 (视图零拷贝), 输出再 view 回 (N,C,Lo)。
 *  这样 1-D 与 2-D 不会有两套数值实现 (一旦两套, 迟早漂)。
 *
 *  形状:  x (N,C,H,W) -> y (N,C,Ho,Wo) ;  1-D: x (N,C,L) -> y (N,C,Lo)
 *  参数量 0 个 (池化无参数)。全部算子走逐元素/比较, 无矩阵乘 ⇒ 与标量参考**逐位相同**。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_POOL_H
#define RLCORE_LAYERS_POOL_H

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

namespace detail {

/* 输出长度: 窗口必须完整落在输入内, 否则响亮失败 */
inline int poolOutLen(int in, int k, int s, const char *what)
{
    if (k <= 0) { throw std::invalid_argument(std::string(what) + ": kernel 必须为正"); }
    if (s <= 0) { throw std::invalid_argument(std::string(what) + ": stride 必须为正"); }
    if (in < k) {
        throw std::invalid_argument(std::string(what) + ": 输入长度 " + std::to_string(in) +
                                    " < kernel " + std::to_string(k));
    }
    return (in - k) / s + 1;
}

}  // namespace detail

/* ============================ 2-D 最大池化 ============================ */
class MaxPool2d : public iLayer
{
public:
    /* stride 传 0 ⇒ 取 kernel (不重叠); 负数**不**当默认值, 直接报错 */
    MaxPool2d(int kh, int kw, int sh = 0, int sw = 0)
        : m_kh(kh), m_kw(kw), m_sh((sh == 0) ? kh : sh), m_sw((sw == 0) ? kw : sw)
    {
        if (kh <= 0 || kw <= 0) { throw std::invalid_argument("RL::layers::MaxPool2d: kernel 必须为正"); }
        if (m_sh <= 0 || m_sw <= 0) {
            throw std::invalid_argument("RL::layers::MaxPool2d: stride 必须为正");
        }
    }

    const char *name() const override { return "MaxPool2d"; }
    int64_t paramCount() const override { return 0; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 4, "MaxPool2d::forward");
        const int N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
        const int Ho = detail::poolOutLen(H, m_kh, m_sh, "MaxPool2d");
        const int Wo = detail::poolOutLen(W, m_kw, m_sw, "MaxPool2d");
        m_x = x.isContiguous() ? x : x.contiguous();
        m_shape = x.shape();
        m_N = N; m_C = C; m_H = H; m_W = W; m_Ho = Ho; m_Wo = Wo;
        Tensor y{N, C, Ho, Wo};
        m_arg.assign((std::size_t)((int64_t)N * C * Ho * Wo), 0);
        const float *xp = m_x.data();
        float *yp = y.data();
        std::size_t oi = 0;
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < C; ++c) {
                const float *plane = xp + ((std::size_t)n * C + c) * (std::size_t)(H * W);
                float *out = yp + ((std::size_t)n * C + c) * (std::size_t)(Ho * Wo);
                for (int i = 0; i < Ho; ++i) {
                    for (int j = 0; j < Wo; ++j) {
                        float best = -std::numeric_limits<float>::max();
                        int bestIdx = 0;
                        for (int u = 0; u < m_kh; ++u) {
                            const int r = i * m_sh + u;
                            const float *rowp = plane + (std::size_t)r * W;
                            for (int v = 0; v < m_kw; ++v) {
                                const int col = j * m_sw + v;
                                const float val = rowp[col];
                                if (val > best) {          /* 严格 > ⇒ 并列取窗口内第一个 */
                                    best = val;
                                    bestIdx = r * W + col; /* 记**输入平面内**的线性下标 */
                                }
                            }
                        }
                        out[(std::size_t)i * Wo + j] = best;
                        m_arg[oi++] = bestIdx;
                    }
                }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::MaxPool2d::backward: 先 forward"); }
        detail::requireInput(dY, 4, "MaxPool2d::backward");
        if (dY.shape()[0] != m_N || dY.shape()[1] != m_C || dY.shape()[2] != m_Ho ||
            dY.shape()[3] != m_Wo) {
            throw std::invalid_argument("RL::layers::MaxPool2d::backward: dY 形状应为 (N,C,Ho,Wo)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{m_shape};
        dX.fill(0.0f);
        const float *dp = dYc.data();
        float *dxp = dX.data();
        const std::size_t planeIn = (std::size_t)(m_H * m_W);
        const std::size_t planeOut = (std::size_t)(m_Ho * m_Wo);
        std::size_t oi = 0;
        for (int n = 0; n < m_N; ++n) {
            for (int c = 0; c < m_C; ++c) {
                float *plane = dxp + ((std::size_t)n * m_C + c) * planeIn;
                const float *din = dp + ((std::size_t)n * m_C + c) * planeOut;
                for (std::size_t t = 0; t < planeOut; ++t) {
                    /* 累加: 重叠窗口时多个输出可能指向同一个输入位置 */
                    plane[(std::size_t)m_arg[oi++]] += din[t];
                }
            }
        }
        return dX;
    }

    int outHeight() const { return m_Ho; }
    int outWidth() const { return m_Wo; }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    int m_kh, m_kw, m_sh, m_sw;
    int m_N = 0, m_C = 0, m_H = 0, m_W = 0, m_Ho = 0, m_Wo = 0;
    Shape m_shape;
    Tensor m_x;
    std::vector<int> m_arg;      /* 每个输出位置对应的输入线性下标 (平面内) */
    std::vector<Tensor *> m_grads;
};

/* ============================ 2-D 平均池化 ============================ */
class AvgPool2d : public iLayer
{
public:
    AvgPool2d(int kh, int kw, int sh = 0, int sw = 0)
        : m_kh(kh), m_kw(kw), m_sh((sh == 0) ? kh : sh), m_sw((sw == 0) ? kw : sw)
    {
        if (kh <= 0 || kw <= 0) { throw std::invalid_argument("RL::layers::AvgPool2d: kernel 必须为正"); }
        if (m_sh <= 0 || m_sw <= 0) {
            throw std::invalid_argument("RL::layers::AvgPool2d: stride 必须为正");
        }
    }

    const char *name() const override { return "AvgPool2d"; }
    int64_t paramCount() const override { return 0; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 4, "AvgPool2d::forward");
        const int N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
        const int Ho = detail::poolOutLen(H, m_kh, m_sh, "AvgPool2d");
        const int Wo = detail::poolOutLen(W, m_kw, m_sw, "AvgPool2d");
        m_x = x.isContiguous() ? x : x.contiguous();
        m_shape = x.shape();
        m_N = N; m_C = C; m_H = H; m_W = W; m_Ho = Ho; m_Wo = Wo;
        Tensor y{N, C, Ho, Wo};
        const float *xp = m_x.data();
        float *yp = y.data();
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < C; ++c) {
                const float *plane = xp + ((std::size_t)n * C + c) * (std::size_t)(H * W);
                float *out = yp + ((std::size_t)n * C + c) * (std::size_t)(Ho * Wo);
                for (int i = 0; i < Ho; ++i) {
                    for (int j = 0; j < Wo; ++j) {
                        float acc = 0.0f;
                        for (int u = 0; u < m_kh; ++u) {
                            const int r = i * m_sh + u;
                            const float *rowp = plane + (std::size_t)r * W;
                            for (int v = 0; v < m_kw; ++v) { acc += rowp[j * m_sw + v]; }
                        }
                        /* 与 chess 一致: 先累加再**除以** K·K (不是乘 1/(K·K)) ——
                           两种写法的末位不同, 逐位对拍时会被抓到 */
                        out[(std::size_t)i * Wo + j] = acc / (float)(m_kh * m_kw);
                    }
                }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::AvgPool2d::backward: 先 forward"); }
        detail::requireInput(dY, 4, "AvgPool2d::backward");
        if (dY.shape()[0] != m_N || dY.shape()[1] != m_C || dY.shape()[2] != m_Ho ||
            dY.shape()[3] != m_Wo) {
            throw std::invalid_argument("RL::layers::AvgPool2d::backward: dY 形状应为 (N,C,Ho,Wo)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{m_shape};
        dX.fill(0.0f);
        const float scale = 1.0f / (float)(m_kh * m_kw);
        const float *dp = dYc.data();
        float *dxp = dX.data();
        for (int n = 0; n < m_N; ++n) {
            for (int c = 0; c < m_C; ++c) {
                float *plane = dxp + ((std::size_t)n * m_C + c) * (std::size_t)(m_H * m_W);
                const float *din = dp + ((std::size_t)n * m_C + c) * (std::size_t)(m_Ho * m_Wo);
                for (int i = 0; i < m_Ho; ++i) {
                    for (int j = 0; j < m_Wo; ++j) {
                        const float e = din[(std::size_t)i * m_Wo + j] * scale;
                        if (e == 0.0f) { continue; }
                        for (int u = 0; u < m_kh; ++u) {
                            const int r = i * m_sh + u;
                            float *rowp = plane + (std::size_t)r * m_W;
                            for (int v = 0; v < m_kw; ++v) { rowp[j * m_sw + v] += e; }
                        }
                    }
                }
            }
        }
        return dX;
    }

    int outHeight() const { return m_Ho; }
    int outWidth() const { return m_Wo; }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    int m_kh, m_kw, m_sh, m_sw;
    int m_N = 0, m_C = 0, m_H = 0, m_W = 0, m_Ho = 0, m_Wo = 0;
    Shape m_shape;
    Tensor m_x;
    std::vector<Tensor *> m_grads;
};

/* ============================ 1-D 池化 (2-D 的 (N,C,1,L) 特例) ============================ */
class MaxPool1d : public iLayer
{
public:
    MaxPool1d(int k, int s = 0) : m_core(1, k, 1, (s > 0 ? s : k)), m_k(k) {}
    const char *name() const override { return "MaxPool1d"; }
    int64_t paramCount() const override { return 0; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "MaxPool1d::forward");
        const Tensor x4 = x.isContiguous() ? x.view(Shape{x.shape()[0], x.shape()[1], 1, x.shape()[2]})
                                           : x.contiguous().view(Shape{x.shape()[0], x.shape()[1], 1, x.shape()[2]});
        const Tensor y4 = m_core.forward(x4);
        m_outShape = Shape{x.shape()[0], x.shape()[1], y4.shape()[3]};
        return y4.view(m_outShape);
    }
    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "MaxPool1d::backward");
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        const Tensor d4 = dYc.view(Shape{dY.shape()[0], dY.shape()[1], 1, dY.shape()[2]});
        return m_core.backward(d4);
    }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    MaxPool2d m_core;
    int m_k;
    Shape m_outShape;
    std::vector<Tensor *> m_grads;
};

class AvgPool1d : public iLayer
{
public:
    AvgPool1d(int k, int s = 0) : m_core(1, k, 1, (s > 0 ? s : k)), m_k(k) {}
    const char *name() const override { return "AvgPool1d"; }
    int64_t paramCount() const override { return 0; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "AvgPool1d::forward");
        const Tensor x4 = x.isContiguous() ? x.view(Shape{x.shape()[0], x.shape()[1], 1, x.shape()[2]})
                                           : x.contiguous().view(Shape{x.shape()[0], x.shape()[1], 1, x.shape()[2]});
        const Tensor y4 = m_core.forward(x4);
        m_outShape = Shape{x.shape()[0], x.shape()[1], y4.shape()[3]};
        return y4.view(m_outShape);
    }
    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "AvgPool1d::backward");
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        const Tensor d4 = dYc.view(Shape{dY.shape()[0], dY.shape()[1], 1, dY.shape()[2]});
        return m_core.backward(d4);
    }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    AvgPool2d m_core;
    int m_k;
    Shape m_outShape;
    std::vector<Tensor *> m_grads;
};

/* ============================ 全局平均池化 ============================ */
/*
 *  (N,C,H,W) -> (N,C,1,1): 每个通道对整张图取平均。反向把 dY/(H·W) 均分回整张图。
 *  为什么返回 (N,C,1,1) 而不是 (N,C): 保持"空间维存在但为 1", 这样后面的
 *  Linear/reshape 不用特判秩, 也避免"展平顺序"这种静默错。
 */
class GlobalAvgPool2d : public iLayer
{
public:
    const char *name() const override { return "GlobalAvgPool2d"; }
    int64_t paramCount() const override { return 0; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 4, "GlobalAvgPool2d::forward");
        const int N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
        m_x = x.isContiguous() ? x : x.contiguous();
        m_N = N; m_C = C; m_H = H; m_W = W;
        Tensor y{N, C, 1, 1};
        const float inv = 1.0f / (float)(H * W);
        const float *xp = m_x.data();
        float *yp = y.data();
        for (int n = 0; n < N; ++n) {
            for (int c = 0; c < C; ++c) {
                const float *plane = xp + ((std::size_t)n * C + c) * (std::size_t)(H * W);
                float acc = 0.0f;
                for (int t = 0; t < H * W; ++t) { acc += plane[t]; }
                yp[(std::size_t)n * C + c] = acc * inv;
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::GlobalAvgPool2d::backward: 先 forward"); }
        detail::requireInput(dY, 4, "GlobalAvgPool2d::backward");
        if (dY.shape()[0] != m_N || dY.shape()[1] != m_C) {
            throw std::invalid_argument("RL::layers::GlobalAvgPool2d::backward: dY 形状应为 (N,C,1,1)");
        }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{m_N, m_C, m_H, m_W};
        const float inv = 1.0f / (float)(m_H * m_W);
        const float *dp = dYc.data();
        float *dxp = dX.data();
        for (int n = 0; n < m_N; ++n) {
            for (int c = 0; c < m_C; ++c) {
                const float e = dp[(std::size_t)n * m_C + c] * inv;
                float *plane = dxp + ((std::size_t)n * m_C + c) * (std::size_t)(m_H * m_W);
                for (int t = 0; t < m_H * m_W; ++t) { plane[t] = e; }
            }
        }
        return dX;
    }

    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

private:
    int m_N = 0, m_C = 0, m_H = 0, m_W = 0;
    Tensor m_x;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_POOL_H
