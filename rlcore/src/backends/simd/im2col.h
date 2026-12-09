/*
 * ============================================================================
 *  rlcore/backends/simd/im2col.h - 卷积的 im2col / col2im (纯 float*, 无 Tensor)
 * ============================================================================
 *
 *  为什么放在 backends/ 而不是 layers/: 规则 9 要求"GPU / SIMD 只进 backends/，
 *  内核只认 float* + 显式形状 + 布局约定，不依赖 Tensor 类型"。这两个函数正是这种
 *  内核：它就是一次带边界裁剪的搬运，没有任何 Tensor 语义。
 *
 *  布局约定（与 layers::Conv2d 的权重同序，改这里必须同步改那边）:
 *    * 输入  x  : (C, H, W)     行主序（单样本; 批量由调用方按样本循环）
 *    * 权重  W  : (O, C, kh, kw)  —— 展平后收缩维按下标 k = ((c*kh) + u)*kw + v
 *    * 输出  y  : (O, Ho, Wo)
 *    * col 矩阵 : (K, Ho*Wo)，K = C*kh*kw；**行 = 收缩维（c,u,v 升序）**，
 *                 列 = 输出位置（ho*Wo + wo 升序）
 *
 *  于是"卷积 = 一次矩阵乘":
 *      y(o, pos) = Σ_k W2d(o, k) · col(k, pos)        (ikkj: matmulAcc)
 *  这就是 `probe_conv_cost` 量到的 8.5–15.5× 的来源（朴素是 0.31–0.59 GF/s）。
 *
 *  边界裁剪: 窗口越出输入的部分按 **zero-padding** 处理（col 里写 0），
 *  col2im 反向时**必须只累加落在输入内的位置**，否则越界写。
 * ============================================================================
 */
#ifndef RLCORE_BACKENDS_SIMD_IM2COL_H
#define RLCORE_BACKENDS_SIMD_IM2COL_H

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace RL {
namespace simdops {

/* 输出几何: 必须与 layers::Conv2d/Conv1d 的 forward 用同一公式 */
inline int convOutLen(int in, int k, int stride, int pad, const char *what)
{
    if (k <= 0) { throw std::invalid_argument(std::string(what) + ": kernel 必须为正"); }
    if (stride <= 0) { throw std::invalid_argument(std::string(what) + ": stride 必须为正"); }
    if (pad < 0) { throw std::invalid_argument(std::string(what) + ": padding 不能为负"); }
    const int span = in + 2 * pad - k;
    if (span < 0) {
        throw std::invalid_argument(std::string(what) + ": 输入(加 padding 后)小于核");
    }
    return span / stride + 1;
}

/*
 *  im2col: x (C,H,W) + zero-pad -> col (K, Ho*Wo)
 *  行主序 (c, u, v)；col 的"列"是输出位置。
 */
inline void im2col2d(const float *x, int C, int H, int W,
                     int kh, int kw, int stride, int pad, int Ho, int Wo,
                     float *col)
{
    const int K = C * kh * kw;
    const int colN = Ho * Wo;
    for (int c = 0; c < C; ++c) {
        const float *plane = x + (std::size_t)c * (std::size_t)(H * W);
        for (int u = 0; u < kh; ++u) {
            for (int v = 0; v < kw; ++v) {
                const int row = (c * kh + u) * kw + v;
                float *dst = col + (std::size_t)row * (std::size_t)colN;
                for (int ho = 0; ho < Ho; ++ho) {
                    const int r = ho * stride + u - pad;
                    float *drow = dst + (std::size_t)ho * (std::size_t)Wo;
                    if (r < 0 || r >= H) {
                        for (int wo = 0; wo < Wo; ++wo) { drow[wo] = 0.0f; }
                        continue;
                    }
                    const float *src = plane + (std::size_t)r * (std::size_t)W;
                    for (int wo = 0; wo < Wo; ++wo) {
                        const int colIdx = wo * stride + v - pad;
                        drow[wo] = (colIdx < 0 || colIdx >= W) ? 0.0f : src[colIdx];
                    }
                }
            }
        }
    }
    (void)K;
}

/*
 *  col2im: 反向的伴随 —— 把 dcol (K, Ho*Wo) 按同一套下标**累加**回 dx (C,H,W)。
 *  `dx` 必须先清零（本函数是 `+=` 语义，与卷积反向的多窗口重叠一致）。
 */
inline void col2im2d(const float *dcol, int C, int H, int W,
                     int kh, int kw, int stride, int pad, int Ho, int Wo,
                     float *dx)
{
    const int colN = Ho * Wo;
    for (int c = 0; c < C; ++c) {
        float *plane = dx + (std::size_t)c * (std::size_t)(H * W);
        for (int u = 0; u < kh; ++u) {
            for (int v = 0; v < kw; ++v) {
                const int row = (c * kh + u) * kw + v;
                const float *src = dcol + (std::size_t)row * (std::size_t)colN;
                for (int ho = 0; ho < Ho; ++ho) {
                    const int r = ho * stride + u - pad;
                    if (r < 0 || r >= H) { continue; }
                    const float *srow = src + (std::size_t)ho * (std::size_t)Wo;
                    float *dst = plane + (std::size_t)r * (std::size_t)W;
                    for (int wo = 0; wo < Wo; ++wo) {
                        const int colIdx = wo * stride + v - pad;
                        if (colIdx < 0 || colIdx >= W) { continue; }
                        dst[colIdx] += srow[wo];
                    }
                }
            }
        }
    }
}

/*
 *  im2col 的"行版": 输出 (S, K)，S = Ho*Wo 个 patch，每行一个 patch 的收缩维。
 *  GPU 后端的内核是 `rl_gemm_batch`（Y[s,m] += Σ_k X[s,k]·W[m,k]），它要的正是
 *  这个方向 —— 所以 GPU 路径不能复用上面的 (K, S) 布局。
 */
inline void im2col2dRows(const float *x, int C, int H, int W,
                         int kh, int kw, int stride, int pad, int Ho, int Wo,
                         float *col)
{
    const int K = C * kh * kw;
    const int S = Ho * Wo;
    for (int pos = 0; pos < S; ++pos) {
        const int ho = pos / Wo, wo = pos % Wo;
        float *row = col + (std::size_t)pos * (std::size_t)K;
        int kk = 0;
        for (int c = 0; c < C; ++c) {
            const float *plane = x + (std::size_t)c * (std::size_t)(H * W);
            for (int u = 0; u < kh; ++u) {
                const int r = ho * stride + u - pad;
                for (int v = 0; v < kw; ++v) {
                    const int colIdx = wo * stride + v - pad;
                    row[kk++] = (r < 0 || r >= H || colIdx < 0 || colIdx >= W)
                                    ? 0.0f
                                    : plane[(std::size_t)r * W + colIdx];
                }
            }
        }
    }
}

}  // namespace simdops
}  // namespace RL

#endif  // RLCORE_BACKENDS_SIMD_IM2COL_H
