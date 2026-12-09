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

#include "backends/gpu/conv.h"
#include "backends/simd/conv3x3.h"
#include "backends/simd/im2col.h"
#include "backends/simd/winograd3x3.h"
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
    /*
     *  Winograd F(2x2,3x3) 开关（C4）。默认关 —— 先量后决，读数见
     *  docs/conv_simd_gpu_plan_2026_12.md §3.4。
     */
    void setWinograd(bool on) { m_winograd = on; }
    bool winogradEnabled() const { return m_winograd; }
    /*
     *  G1: GPU 前向（im2col + 后端现有的 rl_gemm_batch）。默认关。
     *  ⚠ 只有**前向**走 GPU；反向仍走 CPU 的 im2col 路径（GPU 反向要另接
     *  `gemm_batch_t` / `gemm_batch_x`，见 docs/conv_simd_gpu_plan_2026_12.md §3.6）。
     *  设备不可用时 forward 会静默回退 CPU（`gpuUsedLast()` 记录实际走了哪条）。
     */
    void setGpu(bool on) { m_gpu = on; }
    bool gpuEnabled() const { return m_gpu; }
    bool gpuUsedLast() const { return m_gpuUsedLast; }
    static bool gpuAvailable() { return RL::gpu::convDeviceAvailable(); }
    int stride() const { return m_stride; }
    int padding() const { return m_pad; }
    /* 本条实例实际会走哪条快速路径（诊断/测试用） */
    bool usesWinograd() const
    {
        return !m_naive && m_winograd && m_kh == 3 && m_kw == 3 && m_stride == 1 && m_pad == 1;
    }
    bool usesDirect3x3() const
    {
        return !m_naive && !usesWinograd() && m_direct3x3 && m_kh == 3 && m_kw == 3 &&
               m_stride == 1 && m_pad == 1;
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
        /* --- Winograd F(2x2,3x3) --- */
        if (usesWinograd()) {
            forwardWino(m_x.data(), N, yp);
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
        /* --- G1: GPU 前向（im2col 行版 + 后端 rl_gemm_batch）；失败回退 CPU --- */
        if (m_gpu && !m_naive) {
            if (forwardGpu(m_x.data(), N, yp)) { return y; }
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
        /* --- Winograd 反向 --- */
        if (usesWinograd()) {
            backwardWino(dyc.data(), N, dX.data());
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

    /* ---------------- G1: GPU 前向 ---------------- */
    bool forwardGpu(const float *xsrc, int N, float *yp)
    {
        const int C = m_cin, O = m_cout;
        const int Ho = m_Ho, Wo = m_Wo;
        const int K = C * m_kh * m_kw;
        const int posPer = Ho * Wo;
        const int S = N * posPer;
        m_gpuUsedLast = false;
        if (!RL::gpu::convDeviceAvailable()) { return false; }
        /* patches (S, K) 行主序 + out (S, O) */
        if (!m_gPatches.valid() || (std::size_t)m_gPatches.numel() != (std::size_t)S * K) {
            m_gPatches = Tensor{(int)((std::size_t)S * K)};
        }
        if (!m_gOut.valid() || (std::size_t)m_gOut.numel() != (std::size_t)S * O) {
            m_gOut = Tensor{(int)((std::size_t)S * O)};
        }
        for (int n = 0; n < N; ++n) {
            RL::simdops::im2col2dRows(xsrc + (std::size_t)n * C * m_H * m_Wd, C, m_H, m_Wd,
                                      m_kh, m_kw, m_stride, m_pad, Ho, Wo,
                                      m_gPatches.data() + (std::size_t)n * posPer * K);
        }
        if (!m_gpuCache.forward(m_gPatches.data(), S, K, w2d().data(), O, m_gOut.data())) {
            return false;
        }        /* (S,O) -> y[N][O][pos]：逐样本把 o 维与 pos 维换回来 + 加 bias */
        const float *bp = m_bias ? m_b.data() : nullptr;
        const float *op = m_gOut.data();
        for (int n = 0; n < N; ++n) {
            float *yn = yp + (std::size_t)n * O * posPer;
            const float *on = op + (std::size_t)n * posPer * O;
            for (int o = 0; o < O; ++o) {
                const float bo = bp ? bp[o] : 0.0f;
                float *dst = yn + (std::size_t)o * posPer;
                for (int t = 0; t < posPer; ++t) {
                    dst[t] = on[(std::size_t)t * O + o] + bo;
                }
            }
        }
        m_gpuUsedLast = true;
        return true;
    }

    /* ---------------- Winograd F(2x2,3x3) 的编排（内核在 backends/simd/winograd3x3.h） ----------------
     *  内存布局（都在成员 scratch 里，按形状惰性分配）:
     *     V : [16][C][T]      U : [16][O][C]      M : [16][O][T]
     *  T = tilesH*tilesW，tilesH = ceil(H/2), tilesW = ceil(W/2)。
     *  每个变换位置 p 都是一次连续的 (O,C)·(C,T) 矩阵乘 ⇒ 直接复用 linalg::matmul*。
     */
    void ensureWinoBuffers(int C, int O, int T)
    {
        const std::size_t vn = (std::size_t)16 * C * T;
        const std::size_t un = (std::size_t)16 * O * C;
        const std::size_t mn = (std::size_t)16 * O * T;
        if (!m_wV.valid() || (std::size_t)m_wV.numel() != vn) { m_wV = Tensor{(int)vn}; }
        if (!m_wdV.valid() || (std::size_t)m_wdV.numel() != vn) { m_wdV = Tensor{(int)vn}; }
        if (!m_wU.valid() || (std::size_t)m_wU.numel() != un) { m_wU = Tensor{(int)un}; }
        if (!m_wM.valid() || (std::size_t)m_wM.numel() != mn) { m_wM = Tensor{(int)mn}; }
        if (!m_wdM.valid() || (std::size_t)m_wdM.numel() != mn) { m_wdM = Tensor{(int)mn}; }
        if (!m_wdU.valid() || (std::size_t)m_wdU.numel() != un) { m_wdU = Tensor{(int)un}; }
        const int hwPad = (m_H + 2) * (m_Wd + 2);
        ensurePadBuffers(C, hwPad);
    }

    /* V = Bᵀ d B（逐 tile / 逐通道）
     * ⚠ 4x4 窗口可能越出填充图（H/W 是奇数时最后一排 tile 会盖到 2*tiles+3 > Hp）:
     * 越界部分按**零**处理（等价于更大一圈的零填充），绝不能直接读/写，
     * 那是堆越界（第一版就是这样崩的）。 */
    void winoTransformInput(const float *xsrc, int C, int T)
    {
        const int Hp = m_H + 2, Wp = m_Wd + 2;
        const int tilesH = (m_H + 1) / 2, tilesW = (m_Wd + 1) / 2;
        simdops::pad3x3(xsrc, C, m_H, m_Wd, m_xpad.data());
        float d[16], v[16];
        for (int c = 0; c < C; ++c) {
            const float *pc = m_xpad.data() + (std::size_t)c * Hp * Wp;
            for (int ti = 0; ti < tilesH; ++ti) {
                for (int tj = 0; tj < tilesW; ++tj) {
                    for (int r = 0; r < 4; ++r) {
                        const int rr = ti * 2 + r;
                        if (rr >= Hp) {
                            for (int k = 0; k < 4; ++k) { d[r * 4 + k] = 0.0f; }
                            continue;
                        }
                        const float *rowp = pc + (std::size_t)rr * Wp;
                        for (int k = 0; k < 4; ++k) {
                            const int cc = tj * 2 + k;
                            d[r * 4 + k] = (cc < Wp) ? rowp[cc] : 0.0f;
                        }
                    }
                    simdops::winoInputTransform(d, v);
                    const int tile = ti * tilesW + tj;
                    for (int p = 0; p < 16; ++p) {
                        m_wV.data()[((std::size_t)p * C + c) * T + tile] = v[p];
                    }
                }
            }
        }
    }

    void winoTransformFilter(int C, int O)
    {
        float g[9], u[16];
        for (int o = 0; o < O; ++o) {
            for (int c = 0; c < C; ++c) {
                const float *gp = m_W.data() + ((std::size_t)o * C + c) * 9;
                for (int t = 0; t < 9; ++t) { g[t] = gp[t]; }
                simdops::winoFilterTransform(g, u);
                for (int p = 0; p < 16; ++p) {
                    m_wU.data()[((std::size_t)p * O + o) * C + c] = u[p];
                }
            }
        }
    }

    void forwardWino(const float *xsrc, int N, float *yp)
    {
        const int C = m_cin, O = m_cout;
        const int Ho = m_Ho, Wo = m_Wo;
        const int tilesH = (m_H + 1) / 2, tilesW = (m_Wd + 1) / 2;
        const int T = tilesH * tilesW;
        ensureWinoBuffers(C, O, T);
        winoTransformFilter(C, O);
        const float *bp = m_bias ? m_b.data() : nullptr;
        for (int n = 0; n < N; ++n) {
            winoTransformInput(xsrc + (std::size_t)n * C * m_H * m_Wd, C, T);
            /* 16 次 (O,C)·(C,T) 矩阵乘 */
            for (int p = 0; p < 16; ++p) {
                /* 出参切片必须是**非 const** 的 Tensor (需要 fill / 作为矩阵乘目标) */
                Tensor mp = m_wM.view(Shape{16, O, T}).slice(0, p, p + 1).view(Shape{O, T});
                mp.fill(0.0f);
                const Tensor up = m_wU.view(Shape{16, O, C}).slice(0, p, p + 1).view(Shape{O, C});
                const Tensor vp = m_wV.view(Shape{16, C, T}).slice(0, p, p + 1).view(Shape{C, T});
                linalg::matmulAcc(mp, up, vp);
            }
            /* 输出变换 + 加 bias + 写回（tile 可能越界 ⇒ 只写有效输出） */
            float m[16], y[4];
            float *yn = yp + (std::size_t)n * O * Ho * Wo;
            for (int o = 0; o < O; ++o) {
                const float bo = bp ? bp[o] : 0.0f;
                for (int ti = 0; ti < tilesH; ++ti) {
                    for (int tj = 0; tj < tilesW; ++tj) {
                        const int tile = ti * tilesW + tj;
                        for (int p = 0; p < 16; ++p) {
                            m[p] = m_wM.data()[((std::size_t)p * O + o) * T + tile];
                        }
                        simdops::winoOutputTransform(m, y);
                        for (int r = 0; r < 2; ++r) {
                            const int oh = ti * 2 + r;
                            if (oh >= Ho) { continue; }
                            for (int cc = 0; cc < 2; ++cc) {
                                const int ow = tj * 2 + cc;
                                if (ow >= Wo) { continue; }
                                yn[((std::size_t)o * Ho + oh) * Wo + ow] = y[r * 2 + cc] + bo;
                            }
                        }
                    }
                }
            }
        }
    }

    void backwardWino(const float *dysrc, int N, float *dxs)
    {
        const int C = m_cin, O = m_cout;
        const int Ho = m_Ho, Wo = m_Wo, Hp = m_H + 2, Wp = m_Wd + 2;
        const int tilesH = (m_H + 1) / 2, tilesW = (m_Wd + 1) / 2;
        const int T = tilesH * tilesW;
        ensureWinoBuffers(C, O, T);
        winoTransformFilter(C, O);
        float *gb = m_bias ? m_grads[1]->data() : nullptr;
        float g[9], dg[9];
        for (int n = 0; n < N; ++n) {
            const float *xn = m_x.data() + (std::size_t)n * C * m_H * m_Wd;
            const float *dyn = dysrc + (std::size_t)n * O * Ho * Wo;
            simdops::pad3x3(xn, C, m_H, m_Wd, m_xpad.data());
            /* V（反向要重算: 前向的 scratch 已被覆盖） */
            winoTransformInput(xn, C, T);
            /* dM = A dY Aᵀ；同时累加 db */
            float y4[4], m4[16];
            m_wdM.fill(0.0f);
            for (int o = 0; o < O; ++o) {
                for (int ti = 0; ti < tilesH; ++ti) {
                    for (int tj = 0; tj < tilesW; ++tj) {
                        const int tile = ti * tilesW + tj;
                        for (int r = 0; r < 2; ++r) {
                            const int oh = ti * 2 + r;
                            for (int cc = 0; cc < 2; ++cc) {
                                const int ow = tj * 2 + cc;
                                float v = 0.0f;
                                if (oh < Ho && ow < Wo) {
                                    v = dyn[((std::size_t)o * Ho + oh) * Wo + ow];
                                    if (gb) { gb[o] += v; }
                                }
                                y4[r * 2 + cc] = v;
                            }
                        }
                        simdops::winoOutputTransformT(y4, m4);
                        for (int p = 0; p < 16; ++p) {
                            m_wdM.data()[((std::size_t)p * O + o) * T + tile] = m4[p];
                        }
                    }
                }
            }
            /* dU[p] += dM[p] · V[p]ᵀ ; dV[p] = U[p]ᵀ · dM[p] */
            m_wdU.fill(0.0f);
            for (int p = 0; p < 16; ++p) {
                const Tensor dmp = m_wdM.view(Shape{16, O, T}).slice(0, p, p + 1).view(Shape{O, T});
                const Tensor vp = m_wV.view(Shape{16, C, T}).slice(0, p, p + 1).view(Shape{C, T});
                Tensor dup = m_wdU.view(Shape{16, O, C}).slice(0, p, p + 1).view(Shape{O, C});
                linalg::matmulNtAcc(dup, dmp, vp);
            }
            /* dV[p] = U[p]ᵀ · dM[p]（每位置一次 (C,O)·(O,T) 的转置矩阵乘） */
            for (int p = 0; p < 16; ++p) {
                const Tensor dmp = m_wdM.view(Shape{16, O, T}).slice(0, p, p + 1).view(Shape{O, T});
                const Tensor up = m_wU.view(Shape{16, O, C}).slice(0, p, p + 1).view(Shape{O, C});
                Tensor dvp = m_wdV.view(Shape{16, C, T}).slice(0, p, p + 1).view(Shape{C, T});
                dvp.fill(0.0f);
                linalg::matmulTnAcc(dvp, up, dmp);
            }
            /* dX = B dV Bᵀ 逐 tile 反变换 + 散回 */
            m_dxpad.fill(0.0f);
            float dVp[16], dx4[16];
            for (int ti = 0; ti < tilesH; ++ti) {
                for (int tj = 0; tj < tilesW; ++tj) {
                    const int tile = ti * tilesW + tj;
                    for (int c = 0; c < C; ++c) {
                        for (int p = 0; p < 16; ++p) {
                            dVp[p] = m_wdV.data()[((std::size_t)p * C + c) * T + tile];
                        }
                        simdops::winoInputTransformT(dVp, dx4);
                        float *pc = m_dxpad.data() + (std::size_t)c * Hp * Wp;
                        for (int r = 0; r < 4; ++r) {
                            const int rr = ti * 2 + r;
                            if (rr >= Hp) { continue; }        /* 越界不写 (见 winoTransformInput 的说明) */
                            float *rowp = pc + (std::size_t)rr * Wp;
                            for (int k = 0; k < 4; ++k) {
                                const int cc = tj * 2 + k;
                                if (cc < Wp) { rowp[cc] += dx4[r * 4 + k]; }
                            }
                        }
                    }
                }
            }
            simdops::unpad3x3(m_dxpad.data(), C, m_H, m_Wd, dxs + (std::size_t)n * C * m_H * m_Wd);
            /* dW: dg = Gᵀ dU G（跨样本累加） */
            for (int o = 0; o < O; ++o) {
                for (int c = 0; c < C; ++c) {
                    float u[16];
                    for (int p = 0; p < 16; ++p) {
                        u[p] = m_wdU.data()[((std::size_t)p * O + o) * C + c];
                    }
                    simdops::winoFilterTransformT(u, dg);
                    float *gp = m_grads[0]->data() + ((std::size_t)o * C + c) * 9;
                    for (int t = 0; t < 9; ++t) { gp[t] += dg[t]; }
                }
            }
        }
    }

    int m_cin, m_cout, m_kh, m_kw, m_stride, m_pad;
    bool m_bias;
    bool m_naive = false;
    bool m_direct3x3 = false;    /* C3 实测在 GEMM 面前不划算, 默认关 (见 setDirect3x3) */
    bool m_winograd = false;     /* C4: 先量后决, 默认关 (见 setWinograd) */
    bool m_gpu = false;          /* G1: GPU 前向, 默认关 (见 setGpu) */
    bool m_gpuUsedLast = false;  /* 最近一次 forward 是否真的走了 GPU */
    int m_N = 0, m_H = 0, m_Wd = 0, m_Ho = 0, m_Wo = 0;
    Tensor m_W, m_b;
    Tensor m_x;
    Shape m_xshape;
    Tensor m_col, m_dcol, m_out;
    Tensor m_xpad, m_dxpad;      /* 3x3 direct / Winograd 用: (C, (H+2)*(W+2)) */
    /* Winograd scratch: V/dV (16*C*T)、U/dU (16*O*C)、M/dM (16*O*T) */
    Tensor m_wV, m_wdV, m_wU, m_wdU, m_wM, m_wdM;
    /* G1 GPU 前向 scratch: patches (S,K) 与 out (S,O)，外加可复用的 GEMM 句柄 */
    Tensor m_gPatches, m_gOut;
    RL::gpu::ConvGemmCache m_gpuCache;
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
