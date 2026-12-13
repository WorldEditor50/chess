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
    /*
     *  N == 1 快路径（2026-12，与 `matmulNtAcc` 的 M == 1 那条**成对**）:
     *
     *      C(M×1) += A(M×K) · B(K×1)  ⇒  C[i] += dot(A_row_i, B)
     *
     *  这正是 `gemv_ikkj` 的形状。**不加这一行就会掉进标量三重循环** ——
     *  `mm_ikkj` 的 `mmShapeOk` 要求四个维度都 ≥ 内核步长（AVX2 float = 32），
     *  而 N == 1 必然不满足 ⇒ 1260×1260 的权重乘一个列向量会退化成 1.6 M 次标量 MAC。
     *
     *  这个形状恰好是**棋侧 agent 的推理与训练主路径**（单样本 ⇒ N=1）:
     *  实测（同一台机器、同一份二进制，`bench_ppo_backbone_tb`）它让 TB 骨干的
     *  单次模拟从 4.4 ms 涨到 29.4 ms（**6.6×**）、MLP 骨干 0.135 → 0.301 ms（2.2×），
     *  训练批 2.5 s → 11.2 s（4.5×）。口径与 `matmulNtAcc` 的 gemv 快路径一致
     *  （SIMD dot，累加顺序与标量**非逐位**；同 C3 ⇒ 验收用容差闸门）。
     */
    if (N == 1 && simdops::gemv_ikkj(c, M, a, K, b)) { return; }
    /*
     *  M == 1 快路径（2026-12 续）:  C(1×N) += A(1×K) · B(K×N)
     *      ⇒ 逐 k 做一次 **SAXPY**:  c[0..N) += a[k] · B_row_k
     *  B 的行是连续的（row-major），所以这是纯向量加乘，可被自动向量化；
     *  而标量三重循环在这里是"K 次带步长的逐元素乘加"，实测慢 3–5 倍。
     *  形状来源：`Linear::backward` 的 `dX = dY·W`（单样本 ⇒ M=1、N=in）。
     *  ⚠ 累加顺序与标量版不同（直接累加到 c，而不是先攒 acc）⇒ 非逐位，
     *  与同文件其它 SIMD 路径同一口径（C3，容差闸门）。
     */
    if (M == 1) {
        for (std::size_t k = 0; k < K; ++k) {
            const float ak = a[k];
            const float *bk = b + k * N;
            for (std::size_t j = 0; j < N; ++j) { c[j] += ak * bk[j]; }
        }
        return;
    }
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
    /*
     *  K == 1 快路径（2026-12 续，与 `matmulTnAcc` 的 K==1 那条**成对**）:
     *
     *      C(M×N) += A(M×1) · B(N×1)ᵀ   ⇒   C[i][j] += a[i] · b[j]      （外积累加）
     *
     *  这是**权重梯度**的形状（`g.w += dY·xᵀ`，单样本 ⇒ K=1）。`mm_ikjk` 的
     *  `mmShapeOk` 要求 x1Col(=K) ≥ 内核步长 ⇒ K=1 必然不满足 ⇒ 掉进标量三重循环。
     *  实测这一条是 MHA 反向的大头（`probe_tb_segments`）：
     *      `g.wq/wk/wv` 每头 3 张 (114×1710) + `g.wo` 一张 (1710×1710)
     *      ⇒ 15 头 × 3 × 195 k + 2.92 M ≈ 11.6 M 次标量乘加。
     *  内层 j 对 b 与 c 都连续 ⇒ 可自动向量化。
     *  每个 (i,j) 只有**一项**乘积（K=1）⇒ 与标量回退**逐位相同**。
     */
    if (K == 1) {
        const float *a0 = a;          /* M×1（连续） */
        const float *b0 = b;          /* N×1（连续） */
        for (std::size_t i = 0; i < M; ++i) {
            const float ai = a0[i];
            float *ci = c + i * N;
            for (std::size_t j = 0; j < N; ++j) { ci[j] += ai * b0[j]; }
        }
        return;
    }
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
    /*
     *  K == 1 快路径（2026-12，单样本训练的主形状）:
     *
     *      C(M×N) += A(1×M)ᵀ · B(1×N)   ⇒   C[i][j] += a[i] · b[j]      （外积累加）
     *
     *  `mm_kikj` 的 `mmShapeOk` 要求 x1Row(=K) ≥ 内核步长（AVX2 = 32），K == 1 必然不满足
     *  ⇒ 掉进下面的标量三重循环（内层 t 只转一圈 ⇒ 1.6 M 次标量 MAC，完全没向量化）。
     *  而 `PPO::accumulateGrad` 是**逐样本**调用的（`learnBatch` 里一条样本一次前向+反向），
     *  所以"权重梯度 dW += dYᵀ·x" 在训练全程都是这个形状。
     *
     *  数值口径: 这里每个 (i,j) 只有**一项**乘积（t 循环只有 t=0），所以 `c += a*b`
     *  与标量回退的 `acc = a*b; c += acc` **逐位相同**（一次舍入，顺序唯一）。
     *  实测（`bench_ppo_backbone_tb`，TB 骨干批学习 24 次）见提交信息。
     */
    if (K == 1) {
        const float *a0 = a;          /* 1×M（连续） */
        const float *b0 = b;          /* 1×N（连续） */
        for (std::size_t i = 0; i < M; ++i) {
            const float ai = a0[i];
            float *ci = c + i * N;
            for (std::size_t j = 0; j < N; ++j) { ci[j] += ai * b0[j]; }
        }
        return;
    }
    /*
     *  N == 1 快路径（2026-12 续）:  C(M×1) += A(K×M)ᵀ · B(K×1)
     *      ⇒ 逐 k 做一次 SAXPY:  c[0..M) += b[k] · A_row_k
     *  A 的行连续（row-major）⇒ 向量加乘；标量三重循环这里是"K 次带步长取列"。
     *  形状来源：`ei += wqᵀ·dq` 这类"权重转置乘向量"（MHA 反向 / 门控反向的主形状）。
     *  累加顺序与标量版不同（直接累加到 c）⇒ 非逐位，同 C3。
     */
    if (N == 1) {
        for (std::size_t k = 0; k < K; ++k) {
            const float bk = b[k];
            const float *ak = a + k * M;
            for (std::size_t i = 0; i < M; ++i) { c[i] += bk * ak[i]; }
        }
        return;
    }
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
