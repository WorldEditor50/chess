/*
 * ============================================================================
 *  rlcore/linalg/gemm.h - Tensor 上的矩阵乘/向量乘 (T2 第一块)
 * ============================================================================
 *
 *  语义 (与本仓库既有纪律一致):
 *    * **累加**: 所有函数都是 `C += ...` / `y += ...`, 调用方负责先清零
 *      (与 simdops 的 `mm_*`、旧 `MM::` 完全一致);
 *    * **K 方向按升序累加**: 内核与标量回退都是 k 从 0 到 K-1 逐个累加 ⇒
 *      与旧实现逐位相同 (见 probe_sum_kernels / probe_avx2_gemv 的历史口径);
 *    * 操作数可以是零拷贝视图 (转置/切片)。**不连续的源会先 contiguous() 拷一份**
 *      —— T2 阶段先把语义做对, 热路径的"免拷贝"在后续接入时再优化;
 *    * 目标 (C / y) 必须是连续、可写、CPU 侧; 设备张量请先 to(CPU)。
 *
 *  命名: 按用户 2026-12 的决定, 暂保留四字母别名 (ikkj / ikjk / kikj) 作为对拍
 *  术语, 但**函数名用 BLAS 风格的 nn / nt / tn** (全名见 rlcore/docs/architecture.md)。
 */
#ifndef RLCORE_LINALG_GEMM_H
#define RLCORE_LINALG_GEMM_H

#include <cstddef>
#include <stdexcept>
#include <string>

#include "backends/simd/simd_ops.hpp"
#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline const Tensor &contigOrCopy(const Tensor &t, Tensor &scratch)
{
    if (t.isContiguous()) { return t; }
    scratch = t.contiguous();
    return scratch;
}

inline void requireCpu(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what +
                                 " 在设备侧; 先 to(Device::CPU)");
    }
}

/* 标量回退: C[i][j] += Σ_k A[i][k]·B[k][j] (k 升序, float 累加) */
inline void mulAccScalar(float *c, std::size_t m, std::size_t n, const float *a, std::size_t k,
                         const float *b)
{
    for (std::size_t i = 0; i < m; ++i) {
        float *ci = c + i * n;
        const float *ai = a + i * k;
        for (std::size_t j = 0; j < n; ++j) { ci[j] += ai[0] * b[j]; }
        for (std::size_t t = 1; t < k; ++t) {
            const float av = ai[t];
            const float *bt = b + t * n;
            for (std::size_t j = 0; j < n; ++j) { ci[j] += av * bt[j]; }
        }
    }
}

/* C += A·Bᵀ (A: m×k, B: n×k, C: m×n), float 累加 / k 升序 —— 与内核逐位同口径 */
inline void mulNtAccScalar(float *c, std::size_t m, std::size_t n, const float *a,
                           std::size_t k, const float *b)
{
    for (std::size_t i = 0; i < m; ++i) {
        const float *ai = a + i * k;
        for (std::size_t j = 0; j < n; ++j) {
            const float *bj = b + j * k;
            float acc = 0.0f;
            for (std::size_t t = 0; t < k; ++t) { acc += ai[t] * bj[t]; }
            c[i * n + j] += acc;
        }
    }
}

}  // namespace detail

/* ============================================================
 *  C += A·B     (A: M×K, B: K×N, C: M×N)      ≡ 旧 MM::ikkj
 * ============================================================ */
inline void matmulAcc(Tensor &C, const Tensor &A, const Tensor &B)
{
    detail::requireCpu(C, "C");
    detail::requireCpu(A, "A");
    detail::requireCpu(B, "B");
    if (C.rank() != 2 || A.rank() != 2 || B.rank() != 2) {
        throw std::invalid_argument("RL::linalg::matmulAcc: 三个操作数都必须是 2 维");
    }
    const std::size_t M = (std::size_t)A.shape()[0], K = (std::size_t)A.shape()[1];
    const std::size_t K2 = (std::size_t)B.shape()[0], N = (std::size_t)B.shape()[1];
    if (K != K2) {
        throw std::invalid_argument("RL::linalg::matmulAcc: K 不匹配 (A " + std::to_string(K) +
                                    " vs B " + std::to_string(K2) + ")");
    }
    if ((std::size_t)C.shape()[0] != M || (std::size_t)C.shape()[1] != N) {
        throw std::invalid_argument("RL::linalg::matmulAcc: C 形状应为 (" + std::to_string(M) +
                                    "," + std::to_string(N) + ")");
    }
    if (!C.isContiguous()) {
        throw std::logic_error("RL::linalg::matmulAcc: C 必须连续 (目标不接受 stride 视图)");
    }
    Tensor sa, sb;
    const Tensor &Ac = detail::contigOrCopy(A, sa);
    const Tensor &Bc = detail::contigOrCopy(B, sb);
    float *c = C.data();
    const float *a = Ac.data();
    const float *b = Bc.data();
    if (simdops::mm_ikkj(c, M, N, a, M, K, b, K, N)) { return; }
    detail::mulAccScalar(c, M, N, a, K, b);
}

/* ============================================================
 *  C += A·Bᵀ    (A: M×K, B: N×K, C: M×N)      ≡ 旧 MM::ikjk
 * ============================================================ */
inline void matmulNtAcc(Tensor &C, const Tensor &A, const Tensor &B)
{
    detail::requireCpu(C, "C");
    detail::requireCpu(A, "A");
    detail::requireCpu(B, "B");
    if (C.rank() != 2 || A.rank() != 2 || B.rank() != 2) {
        throw std::invalid_argument("RL::linalg::matmulNtAcc: 三个操作数都必须是 2 维");
    }
    const std::size_t M = (std::size_t)A.shape()[0], K = (std::size_t)A.shape()[1];
    const std::size_t N = (std::size_t)B.shape()[0], K2 = (std::size_t)B.shape()[1];
    if (K != K2) {
        throw std::invalid_argument("RL::linalg::matmulNtAcc: K 不匹配");
    }
    if ((std::size_t)C.shape()[0] != M || (std::size_t)C.shape()[1] != N) {
        throw std::invalid_argument("RL::linalg::matmulNtAcc: C 形状应为 (" + std::to_string(M) +
                                    "," + std::to_string(N) + ")");
    }
    if (!C.isContiguous()) {
        throw std::logic_error("RL::linalg::matmulNtAcc: C 必须连续");
    }
    Tensor sa, sb;
    const Tensor &Ac = detail::contigOrCopy(A, sa);
    const Tensor &Bc = detail::contigOrCopy(B, sb);
    float *c = C.data();
    const float *a = Ac.data();
    const float *b = Bc.data();
    /*
     *  M == 1 快路径 (2026-12 探针驱动): `mmShapeOk` 要求四个维度都 >= 内核步长
     *  (AVX2 float = 32), batch=1 必然不满足 ⇒ 原来会掉进标量三重循环。
     *  而 M==1 的 NT 乘恰好是"B 的每一行与 A 那一行做点积", 正是 gemv_ikkj 的形状:
     *      C[0][j] += Σ_k A[0][k]·B[j][k] = dot(B[j], A[0])
     *  读数见 rlcore/test/probe_layer_return_cost.cpp 的 E 列: 该路径比标量快
     *  3.96–4.63×（1265→64 80.7us → 19.3us; 64→8100 347us → 87.6us）。
     *
     *  口径: 走 SIMD dot (多累加器, 与 k 升序标量**非**逐位) —— 与本文件其它 NT 路径
     *  同一口径 (C3), 验收用容差闸门而不是 memcmp。
     */
    if (M == 1 && simdops::gemv_ikkj(c, N, b, K, a)) { return; }
    if (simdops::mm_ikjk(c, M, N, a, M, K, b, N, K)) { return; }
    detail::mulNtAccScalar(c, M, N, a, K, b);
}

/* ============================================================
 *  C += Aᵀ·B    (A: K×M, B: K×N, C: M×N)      ≡ 旧 MM::kikj
 * ============================================================ */
inline void matmulTnAcc(Tensor &C, const Tensor &A, const Tensor &B)
{
    detail::requireCpu(C, "C");
    detail::requireCpu(A, "A");
    detail::requireCpu(B, "B");
    if (C.rank() != 2 || A.rank() != 2 || B.rank() != 2) {
        throw std::invalid_argument("RL::linalg::matmulTnAcc: 三个操作数都必须是 2 维");
    }
    const std::size_t K = (std::size_t)A.shape()[0], M = (std::size_t)A.shape()[1];
    const std::size_t K2 = (std::size_t)B.shape()[0], N = (std::size_t)B.shape()[1];
    if (K != K2) {
        throw std::invalid_argument("RL::linalg::matmulTnAcc: K 不匹配");
    }
    if ((std::size_t)C.shape()[0] != M || (std::size_t)C.shape()[1] != N) {
        throw std::invalid_argument("RL::linalg::matmulTnAcc: C 形状应为 (" + std::to_string(M) +
                                    "," + std::to_string(N) + ")");
    }
    if (!C.isContiguous()) {
        throw std::logic_error("RL::linalg::matmulTnAcc: C 必须连续");
    }
    Tensor sa, sb;
    const Tensor &Ac = detail::contigOrCopy(A, sa);
    const Tensor &Bc = detail::contigOrCopy(B, sb);
    float *c = C.data();
    const float *a = Ac.data();
    const float *b = Bc.data();
    if (simdops::mm_kikj(c, M, N, a, K, M, b, K, N)) { return; }
    /* 标量回退: 把 Aᵀ 想成 (A 的列) 与 B 的行做点积, k 升序 */
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (std::size_t t = 0; t < K; ++t) { acc += a[t * M + i] * b[t * N + j]; }
            c[i * N + j] += acc;
        }
    }
}

/* ============================================================
 *  y += W·x     (W: M×K, x: K 或 K×1, y: M 或 M×1)    ≡ 旧 MM::gemv_ikkj
 * ============================================================ */
inline void gemvAcc(Tensor &y, const Tensor &W, const Tensor &x)
{
    detail::requireCpu(y, "y");
    detail::requireCpu(W, "W");
    detail::requireCpu(x, "x");
    if (W.rank() != 2) { throw std::invalid_argument("RL::linalg::gemvAcc: W 必须是 2 维"); }
    const std::size_t M = (std::size_t)W.shape()[0], K = (std::size_t)W.shape()[1];
    if (x.numel() != (int64_t)K) {
        throw std::invalid_argument("RL::linalg::gemvAcc: x 的元素数必须等于 W 的列数");
    }
    if (y.numel() != (int64_t)M) {
        throw std::invalid_argument("RL::linalg::gemvAcc: y 的元素数必须等于 W 的行数");
    }
    if (!y.isContiguous()) { throw std::logic_error("RL::linalg::gemvAcc: y 必须连续"); }
    Tensor sw, sx;
    const Tensor &Wc = detail::contigOrCopy(W, sw);
    const Tensor &xc = detail::contigOrCopy(x, sx);
    float *yp = y.data();
    const float *w = Wc.data();
    const float *xp = xc.data();
    if (simdops::gemv_ikkj(yp, M, w, K, xp)) { return; }
    for (std::size_t i = 0; i < M; ++i) {
        float acc = 0.0f;
        for (std::size_t k = 0; k < K; ++k) { acc += w[i * K + k] * xp[k]; }
        yp[i] += acc;
    }
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_GEMM_H
