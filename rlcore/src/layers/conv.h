/*
 * ============================================================================
 *  rlcore/layers/conv.h - Conv1d / Conv2d (支持 stride / padding)
 * ============================================================================
 *
 *  形状（N = 批、C = 输入通道、O = 输出通道、K = 核边长、S = stride、P = padding）:
 *    Conv1d: x (N, C, L)      W (O, C, K)        b (O)  y (N, O, Lo)
 *    Conv2d: x (N, C, H, Wd)  W (O, C, Kh, Kw)   b (O)  y (N, O, Ho, Wo)
 *
 *  几何（与 chess `conv2d.hpp` 的 iConv2d 同一公式，非法组合**响亮失败**）:
 *    Lo = (L + 2P − K)/S + 1        Ho/Wo = (H|Wd + 2P − K)/S + 1
 *    要求 L + 2P >= K（padding 之后仍小于核就 throw，不做静默 clamp）
 *
 *  两条实现路径（`setNaive(bool)` 切换，默认走 im2col）:
 *
 *  ┌ **朴素** —— 直接卷积，float 累加、收缩维按 (c, u, v) 升序、**bias 最后加**。
 *  │   这是"参考实现"：口径与 chinesechess `conv2d()` 逐位相同（那边也是单 float
 *  │   累加器、同样的 (ic,u,v) 顺序，bias 在卷积之后另加）。
 *  └ **im2col + GEMM** —— 见 `backends/simd/im2col.h`:
 *        y(o, pos) = Σ_k W2d(o,k)·col(k,pos)      (k = ((c·Kh)+u)·Kw+v)
 *      前向 → `linalg::matmulAcc`（AVX2 分块内核）
 *      反向 → `matmulNtAcc` 累加 dW、`matmulTnAcc` 得 dCol、`col2im2d` 散回 dX
 *      读数: 生产形状 8.55–15.53×（`rlcore/docs/conv_simd_gpu_plan_2026_12.md`）
 *
 *  ⚠ 两条路径**不是逐位相同**的：im2col 走 SIMD 分块/点积内核，累加顺序与标量不同
 *  （口径 C3）。所以闸门是: 朴素路径 ↔ chess 参考 **memcmp**（逐位）、
 *  im2col 路径 ↔ 朴素路径 **容差**（atol/rel，打印最坏点）。
 *
 *  ⚠ Conv1d **不是**第二份数值实现：它把 (N,C,L) 视作 (N,C,1,L)、把 (O,C,K) 视作
 *  (O,C,1,K) 后直接复用 Conv2d 的那套内核（视图零拷贝，权重展平顺序天然一致）。
 *  这样"1-D 与 2-D 走同一条路径"，不会有第二份数字慢慢漂。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_CONV_H
#define RLCORE_LAYERS_CONV_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/simd/conv3x3.h"
#include "backends/simd/im2col.h"
#include "data/tensor.h"
#include "layers/layer.h"
#include "linalg/gemm.h"

namespace RL {
namespace layers {

namespace detail {

/*
 *  朴素前向（参考实现）: 单 float 累加器、(c,u,v) 升序、bias 最后加。
 *  x (C,H,W)、w (O,C,kh,kw)、y (O,Ho,Wo) 都是**单样本**的行主序缓冲。
 */
inline void convForwardNaive(const float *x, int C, int H, int W,
                             const float *w, int O, int kh, int kw,
                             int stride, int pad, int Ho, int Wo,
                             const float *b, float *y)
{
    for (int o = 0; o < O; ++o) {
        const float *wo = w + (std::size_t)o * (std::size_t)C * kh * kw;
        for (int ho = 0; ho < Ho; ++ho) {
            for (int wox = 0; wox < Wo; ++wox) {
                float acc = 0.0f;
                for (int c = 0; c < C; ++c) {
                    const float *xc = x + (std::size_t)c * (std::size_t)(H * W);
                    const float *wc = wo + (std::size_t)c * (std::size_t)(kh * kw);
                    for (int u = 0; u < kh; ++u) {
                        const int r = ho * stride + u - pad;
                        if (r < 0 || r >= H) { continue; }
                        const float *xr = xc + (std::size_t)r * (std::size_t)W;
                        const float *wr = wc + (std::size_t)u * (std::size_t)kw;
                        for (int v = 0; v < kw; ++v) {
                            const int col = wox * stride + v - pad;
                            if (col < 0 || col >= W) { continue; }
                            acc += xr[col] * wr[v];
                        }
                    }
                }
                if (b != nullptr) { acc += b[o]; }
                y[((std::size_t)o * (std::size_t)Ho + (std::size_t)ho) * (std::size_t)Wo +
                  (std::size_t)wox] = acc;
            }
        }
    }
}

/* 朴素反向（参考实现）: dx/dw 都是 `+=`，db 按输出位置求和 */
inline void convBackwardNaive(const float *x, int C, int H, int W,
                              const float *w, int O, int kh, int kw,
                              int stride, int pad, int Ho, int Wo,
                              const float *dy, float *dx, float *dw, float *db)
{
    for (int o = 0; o < O; ++o) {
        const float *wo = w + (std::size_t)o * (std::size_t)C * kh * kw;
        float *dwo = dw + (std::size_t)o * (std::size_t)C * kh * kw;
        for (int ho = 0; ho < Ho; ++ho) {
            for (int wox = 0; wox < Wo; ++wox) {
                const float g =
                    dy[((std::size_t)o * (std::size_t)Ho + (std::size_t)ho) * (std::size_t)Wo +
                       (std::size_t)wox];
                if (db != nullptr) { db[o] += g; }
                for (int c = 0; c < C; ++c) {
                    float *dxc = dx + (std::size_t)c * (std::size_t)(H * W);
                    const float *xc = x + (std::size_t)c * (std::size_t)(H * W);
                    const float *wc = wo + (std::size_t)c * (std::size_t)(kh * kw);
                    float *dwc = dwo + (std::size_t)c * (std::size_t)(kh * kw);
                    for (int u = 0; u < kh; ++u) {
                        const int r = ho * stride + u - pad;
                        if (r < 0 || r >= H) { continue; }
                        float *dxr = dxc + (std::size_t)r * (std::size_t)W;
                        const float *xr = xc + (std::size_t)r * (std::size_t)W;
                        const float *wr = wc + (std::size_t)u * (std::size_t)kw;
                        float *dwr = dwc + (std::size_t)u * (std::size_t)kw;
                        for (int v = 0; v < kw; ++v) {
                            const int col = wox * stride + v - pad;
                            if (col < 0 || col >= W) { continue; }
                            dxr[col] += g * wr[v];      /* 用权重 */
                            dwr[v] += g * xr[col];      /* 用输入 */
                        }
                    }
                }
            }
        }
    }
}

}  // namespace detail

class Conv2d : public iLayer
{
public:
    /* stride / padding 追加在最后，既有调用（inCh,outCh,kh,kw,bias,seed）不变 */
    Conv2d(int inCh, int outCh, int kh, int kw, bool bias = true, unsigned seed = 0xC0FFEEu,
           int stride = 1, int pad = 0)
        : m_cin(inCh), m_cout(outCh), m_kh(kh), m_kw(kw), m_stride(stride), m_pad(pad),
          m_bias(bias), m_W(outCh, inCh, kh, kw), m_b(outCh)
    {
        if (inCh <= 0 || outCh <= 0 || kh <= 0 || kw <= 0) {
            throw std::invalid_argument("RL::layers::Conv2d: 尺寸必须为正");
        }
        if (stride <= 0) { throw std::invalid_argument("RL::layers::Conv2d: stride 必须为正"); }
        if (pad < 0) { throw std::invalid_argument("RL::layers::Conv2d: padding 不能为负"); }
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

    /* 参考实现 / 快速路径切换（默认 im2col） */
    void setNaive(bool on) { m_naive = on; }
    bool naive() const { return m_naive; }
    /*
     *  3x3/s1/p1 的 direct 内核开关。
     *  ⚠ 默认 **false**: C3 实测 direct(15–17 GF/s) 比 im2col+GEMM(29–38 GF/s) 慢
     *  1.9–2.3 倍 —— 见 docs/conv_simd_gpu_plan_2026_12.md §3.2。留这个口子是为了
     *  继续试验与同轮 A/B，不是因为它更好。
     */
    void setDirect3x3(bool on) { m_direct3x3 = on; }
    bool direct3x3Enabled() const { return m_direct3x3; }
    int stride() const { return m_stride; }
    int padding() const { return m_pad; }
    /* 本条实例实际会走哪条快速路径（诊断/测试用） */
    bool usesDirect3x3() const
    {
        return !m_naive && m_direct3x3 && m_kh == 3 && m_kw == 3 && m_stride == 1 && m_pad == 1;
    }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 4, "Conv2d::forward");
        const int N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], Wd = x.shape()[3];
        if (C != m_cin) { throw std::invalid_argument("RL::layers::Conv2d: 通道数不匹配"); }
        const int Ho = simdops::convOutLen(H, m_kh, m_stride, m_pad, "Conv2d");
        const int Wo = simdops::convOutLen(Wd, m_kw, m_stride, m_pad, "Conv2d");
        m_x = x.isContiguous() ? x : x.contiguous();
        m_xshape = x.shape();
        m_N = N; m_H = H; m_Wd = Wd; m_Ho = Ho; m_Wo = Wo;
        Tensor y{N, m_cout, Ho, Wo};
        const float *bp = m_bias ? m_b.data() : nullptr;
        float *yp = y.data();
        if (m_naive) {
            const std::size_t inPer = (std::size_t)C * H * Wd;
            const std::size_t outPer = (std::size_t)m_cout * Ho * Wo;
            for (int n = 0; n < N; ++n) {
                detail::convForwardNaive(m_x.data() + (std::size_t)n * inPer, C, H, Wd,
                                         m_W.data(), m_cout, m_kh, m_kw, m_stride, m_pad, Ho, Wo,
                                         bp, yp + (std::size_t)n * outPer);
            }
            return y;
        }
        /* --- 3x3 / s1 / p1 的 direct 内核（免 im2col 搬运） --- */
        if (usesDirect3x3()) {
            const int Hp = H + 2, Wp = Wd + 2;
            ensurePadBuffers(C, Hp * Wp);
            for (int n = 0; n < N; ++n) {
                simdops::pad3x3(m_x.data() + (std::size_t)n * (std::size_t)C * H * Wd,
                                C, H, Wd, m_xpad.data());
                simdops::conv3x3s1p1FwdPad(m_xpad.data(), C, H, Wd, m_W.data(), m_cout, bp,
                                           yp + (std::size_t)n * (std::size_t)m_cout * Ho * Wo);
            }
            return y;
        }
        /* --- im2col + GEMM --- */
        const int K = C * m_kh * m_kw;
        const int colN = Ho * Wo;
        ensureBuffers(K, colN);
        for (int n = 0; n < N; ++n) {
            simdops::im2col2d(m_x.data() + (std::size_t)n * (std::size_t)C * H * Wd,
                              C, H, Wd, m_kh, m_kw, m_stride, m_pad, Ho, Wo, m_col.data());
            /* 每个样本: out(Cout, colN) = W2d(Cout,K) · col(K,colN) */
            m_out.fill(0.0f);
            linalg::matmulAcc(m_out, w2d(), m_col);
            const float *op = m_out.data();
            float *dst = yp + (std::size_t)n * (std::size_t)m_cout * colN;
            for (int o = 0; o < m_cout; ++o) {
                const float bo = bp ? bp[o] : 0.0f;
                const float *src = op + (std::size_t)o * colN;
                float *d = dst + (std::size_t)o * colN;
                for (int t = 0; t < colN; ++t) { d[t] = src[t] + bo; }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 4, "Conv2d::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Conv2d::backward: 先 forward"); }
        const int N = m_N, C = m_cin, H = m_H, Wd = m_Wd, Ho = m_Ho, Wo = m_Wo;
        if (dY.shape()[0] != N || dY.shape()[1] != m_cout || dY.shape()[2] != Ho ||
            dY.shape()[3] != Wo) {
            throw std::invalid_argument("RL::layers::Conv2d::backward: dY 形状不符");
        }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{N, C, H, Wd};
        dX.fill(0.0f);
        float *gw = m_grads[0]->data();
        float *gb = m_bias ? m_grads[1]->data() : nullptr;
        const std::size_t inPer = (std::size_t)C * H * Wd;
        const std::size_t outPer = (std::size_t)m_cout * Ho * Wo;

        if (m_naive) {
            for (int n = 0; n < N; ++n) {
                detail::convBackwardNaive(m_x.data() + (std::size_t)n * inPer, C, H, Wd,
                                          m_W.data(), m_cout, m_kh, m_kw, m_stride, m_pad, Ho, Wo,
                                          dyc.data() + (std::size_t)n * outPer,
                                          dX.data() + (std::size_t)n * inPer, gw, gb);
            }
            return dX;
        }
        /* --- 3x3 / s1 / p1 的 direct 内核 --- */
        if (usesDirect3x3()) {
            const int Hp = H + 2, Wp = Wd + 2;
            ensurePadBuffers(C, Hp * Wp);
            for (int n = 0; n < N; ++n) {
                const float *xn = m_x.data() + (std::size_t)n * inPer;
                simdops::pad3x3(xn, C, H, Wd, m_xpad.data());
                m_dxpad.fill(0.0f);
                simdops::conv3x3s1p1BwdPad(m_xpad.data(), C, H, Wd, m_W.data(), m_cout,
                                           dyc.data() + (std::size_t)n * outPer,
                                           m_dxpad.data(), gw, gb);
                simdops::unpad3x3(m_dxpad.data(), C, H, Wd,
                                  dX.data() + (std::size_t)n * inPer);
            }
            return dX;
        }
        /* --- im2col 反向 --- */
        const int K = C * m_kh * m_kw;
        const int colN = Ho * Wo;
        ensureBuffers(K, colN);
        for (int n = 0; n < N; ++n) {
            const float *xn = m_x.data() + (std::size_t)n * inPer;
            const Tensor dOut = dyc.view(Shape{N, m_cout, Ho, Wo})
                                    .slice(0, n, n + 1)
                                    .view(Shape{m_cout, colN});
            simdops::im2col2d(xn, C, H, Wd, m_kh, m_kw, m_stride, m_pad, Ho, Wo, m_col.data());
            /* dW += dOut(O,colN) · col(K,colN)ᵀ  （累积, 不清零） */
            linalg::matmulNtAcc(m_grads[0]->view(Shape{m_cout, K}), dOut, m_col);
            if (gb != nullptr) {
                const float *dp = dOut.data();
                for (int o = 0; o < m_cout; ++o) {
                    const float *row = dp + (std::size_t)o * colN;
                    float s = 0.0f;
                    for (int t = 0; t < colN; ++t) { s += row[t]; }
                    gb[o] += s;
                }
            }
            /* dCol = W2d(O,K)ᵀ · dOut(O,colN) */
            m_dcol.fill(0.0f);
            linalg::matmulTnAcc(m_dcol, w2d(), dOut);
            simdops::col2im2d(m_dcol.data(), C, H, Wd, m_kh, m_kw, m_stride, m_pad, Ho, Wo,
                              dX.data() + (std::size_t)n * inPer);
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
    /*
     *  权重按 2-D 收缩矩阵看: (Cout, C·Kh·Kw) —— 展平顺序与 im2col 的行序一致。
     *  **每次都现取视图**（O(1)、不分配）：缓存一份视图会在"载入权重时整个 Tensor
     *  被重新赋值"之后仍然指向旧 block —— 那是静默读错权重。
     */
    Tensor w2d() const { return m_W.view(Shape{m_cout, m_cin * m_kh * m_kw}); }

    void ensureBuffers(int K, int colN)
    {
        if (!m_col.valid() || m_col.shape()[0] != K || m_col.shape()[1] != colN) {
            m_col = Tensor{K, colN};
            m_dcol = Tensor{K, colN};
            m_out = Tensor{m_cout, colN};
        }
    }
    /* 3x3 direct 内核的零填充缓冲: (C, Hp*Wp) 与它的梯度副本 */
    void ensurePadBuffers(int C, int hwPad)
    {
        if (!m_xpad.valid() || m_xpad.shape()[0] != C || m_xpad.shape()[1] != hwPad) {
            m_xpad = Tensor{C, hwPad};
            m_dxpad = Tensor{C, hwPad};
        }
    }

    int m_cin, m_cout, m_kh, m_kw, m_stride, m_pad;
    bool m_bias;
    bool m_naive = false;
    bool m_direct3x3 = false;    /* C3 实测在 GEMM 面前不划算, 默认关 (见 setDirect3x3) */
    int m_N = 0, m_H = 0, m_Wd = 0, m_Ho = 0, m_Wo = 0;
    Tensor m_W, m_b;
    Tensor m_x;
    Shape m_xshape;
    Tensor m_col, m_dcol, m_out;
    Tensor m_xpad, m_dxpad;      /* 3x3 direct 内核用: (C, (H+2)*(W+2)) */
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

/* ============================== Conv1d ============================== */
/*
 *  实现方式: 把 (N,C,L) 视作 (N,C,1,L)、(O,C,K) 视作 (O,C,1,K) 后**复用 Conv2d 的
 *  内核**（视图零拷贝，权重展平顺序一致）。所以 1-D 没有第二份数值实现。
 */
class Conv1d : public iLayer
{
public:
    Conv1d(int inCh, int outCh, int kernel, bool bias = true, unsigned seed = 0x5A5Au,
           int stride = 1, int pad = 0)
        : m_cin(inCh), m_cout(outCh), m_k(kernel), m_stride(stride), m_pad(pad),
          m_bias(bias), m_W(outCh, inCh, kernel), m_b(outCh)
    {
        if (inCh <= 0 || outCh <= 0 || kernel <= 0) {
            throw std::invalid_argument("RL::layers::Conv1d: 尺寸必须为正");
        }
        if (stride <= 0) { throw std::invalid_argument("RL::layers::Conv1d: stride 必须为正"); }
        if (pad < 0) { throw std::invalid_argument("RL::layers::Conv1d: padding 不能为负"); }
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
    void setNaive(bool on) { m_naive = on; }
    bool naive() const { return m_naive; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "Conv1d::forward");
        const int N = x.shape()[0], C = x.shape()[1], L = x.shape()[2];
        if (C != m_cin) { throw std::invalid_argument("RL::layers::Conv1d: 通道数不匹配"); }
        const int Lo = simdops::convOutLen(L, m_k, m_stride, m_pad, "Conv1d");
        m_x = x.isContiguous() ? x : x.contiguous();
        m_xshape = x.shape();
        m_N = N; m_L = L; m_Lo = Lo;
        const float *bp = m_bias ? m_b.data() : nullptr;
        /* 视图: (N,C,L) -> (N,C,1,L); 权重 (O,C,K) -> (O,C,1,K) */
        const Tensor x4 = m_x.view(Shape{N, C, 1, L});
        Tensor y{N, m_cout, Lo};
        const std::size_t inPer = (std::size_t)C * L;
        const std::size_t outPer = (std::size_t)m_cout * Lo;
        if (m_naive) {
            for (int n = 0; n < N; ++n) {
                detail::convForwardNaive(x4.data() + (std::size_t)n * inPer, C, 1, L,
                                         m_W.data(), m_cout, 1, m_k, m_stride, m_pad, 1, Lo,
                                         bp, y.data() + (std::size_t)n * outPer);
            }
            return y;
        }
        const int K = C * m_k;
        const int colN = Lo;                     /* Ho = 1 */
        ensureBuffers(K, colN);
        const Tensor w2d = m_W.view(Shape{m_cout, K});
        for (int n = 0; n < N; ++n) {
            simdops::im2col2d(x4.data() + (std::size_t)n * inPer, C, 1, L, 1, m_k, m_stride,
                              m_pad, 1, Lo, m_col.data());
            m_out.fill(0.0f);
            linalg::matmulAcc(m_out, w2d, m_col);
            const float *op = m_out.data();
            float *dst = y.data() + (std::size_t)n * outPer;
            for (int o = 0; o < m_cout; ++o) {
                const float bo = bp ? bp[o] : 0.0f;
                const float *src = op + (std::size_t)o * colN;
                float *d = dst + (std::size_t)o * colN;
                for (int t = 0; t < colN; ++t) { d[t] = src[t] + bo; }
            }
        }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "Conv1d::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Conv1d::backward: 先 forward"); }
        const int N = m_N, C = m_cin, L = m_L, Lo = m_Lo;
        if (dY.shape()[1] != m_cout || dY.shape()[2] != Lo) {
            throw std::invalid_argument("RL::layers::Conv1d::backward: dY 形状不符");
        }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dX{N, C, L};
        dX.fill(0.0f);
        float *gw = m_grads[0]->data();
        float *gb = m_bias ? m_grads[1]->data() : nullptr;
        const std::size_t inPer = (std::size_t)C * L;
        const std::size_t outPer = (std::size_t)m_cout * Lo;
        const Tensor x4 = m_x.view(Shape{N, C, 1, L});
        if (m_naive) {
            for (int n = 0; n < N; ++n) {
                detail::convBackwardNaive(x4.data() + (std::size_t)n * inPer, C, 1, L,
                                          m_W.data(), m_cout, 1, m_k, m_stride, m_pad, 1, Lo,
                                          dyc.data() + (std::size_t)n * outPer,
                                          dX.data() + (std::size_t)n * inPer, gw, gb);
            }
            return dX;
        }
        const int K = C * m_k;
        const int colN = Lo;
        ensureBuffers(K, colN);
        const Tensor w2d = m_W.view(Shape{m_cout, K});
        for (int n = 0; n < N; ++n) {
            const Tensor dOut = dyc.view(Shape{N, m_cout, Lo}).slice(0, n, n + 1)
                                    .view(Shape{m_cout, colN});
            simdops::im2col2d(x4.data() + (std::size_t)n * inPer, C, 1, L, 1, m_k, m_stride,
                              m_pad, 1, Lo, m_col.data());
            linalg::matmulNtAcc(m_grads[0]->view(Shape{m_cout, K}), dOut, m_col);
            if (gb != nullptr) {
                const float *dp = dOut.data();
                for (int o = 0; o < m_cout; ++o) {
                    const float *row = dp + (std::size_t)o * colN;
                    float s = 0.0f;
                    for (int t = 0; t < colN; ++t) { s += row[t]; }
                    gb[o] += s;
                }
            }
            m_dcol.fill(0.0f);
            linalg::matmulTnAcc(m_dcol, w2d, dOut);
            simdops::col2im2d(m_dcol.data(), C, 1, L, 1, m_k, m_stride, m_pad, 1, Lo,
                              dX.data() + (std::size_t)n * inPer);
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
    void ensureBuffers(int K, int colN)
    {
        if (!m_col.valid() || m_col.shape()[0] != K || m_col.shape()[1] != colN) {
            m_col = Tensor{K, colN};
            m_dcol = Tensor{K, colN};
            m_out = Tensor{m_cout, colN};
        }
    }

    int m_cin, m_cout, m_k, m_stride, m_pad;
    bool m_bias;
    bool m_naive = false;
    int m_N = 0, m_L = 0, m_Lo = 0;
    Tensor m_W, m_b;
    Tensor m_x;
    Shape m_xshape;
    Tensor m_col, m_dcol, m_out;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_CONV_H
