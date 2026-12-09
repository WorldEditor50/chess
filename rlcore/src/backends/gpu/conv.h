/*
 * ============================================================================
 *  rlcore/backends/gpu/conv.h - 卷积的 GPU 编排（G1: im2col + 现有 rl_gemm_batch）
 * ============================================================================
 *
 *  为什么**不需要写新的 GPU 内核**: 后端已经有一个批量 GEMM
 *
 *      rl_gemm_batch:  Y[s][m] += Σ_k X[s][k] · W[m][k]
 *
 *  而 im2col 之后卷积就是"每个 patch 一行"的矩阵乘:
 *
 *      y[patch][o] = Σ_k patch[patch][k] · W[o][k]
 *
 *  所以 GPU 卷积 = "patches(S,K) 上传 → gemm_batch → (S,O) 拷回"，用的是现有内核。
 *  唯一的适配是布局：`simdops::im2col2dRows` 生成 (S, K)（行 = patch），与 CPU 侧
 *  GEMM 用的 (K, S) 方向相反（那边的 ikkj 是 C += A·B）。
 *
 *  ⚠ PCIe 是硬约束（device 测试实测 4 MB 往返 2.20 ms ≈ 4.0 GB/s）。按生产形状算:
 *      conv1 23→32 3×3 p1 @10×9（单样本）: patches 90×207×4 = 74 KB
 *                                        + 权重 32×207×4 = 26 KB
 *                                        + 输出 90×32×4  = 11 KB  ≈ 111 KB
 *      ⇒ 单是往返就 ~0.028 ms，而 CPU 的 im2col+GEMM 前向约 0.045–0.059 ms。
 *      批 64 时 patches 6.6 MB ⇒ 往返 ~1.65 ms，CPU 全流程 64×0.059 ≈ 3.76 ms
 *      ⇒ 这时才有 ~2× 的潜在收益。
 *  所以本文件只做**前向**编排，默认关闭（`layers::Conv2d::setGpu(true)` 才用），
 *  读数由 `test_rlcore_conv [F]` 给出（G1 的结论就是"默认不开"）。
 *
 *  数值口径: GPU 内核的累加顺序与 CPU 的 AVX2 分块内核不同 ⇒ 与朴素路径**不逐位**，
 *  闸门用容差（相对 1e-4 量级）。
 * ============================================================================
 */
#ifndef RLCORE_BACKENDS_GPU_CONV_H
#define RLCORE_BACKENDS_GPU_CONV_H

#include <cstddef>
#include <cstring>

#include "backends/gpu/backend.hpp"

namespace RL {
namespace gpu {

/* 设备是否可用（OpenCL 运行期加载成功 + 枚举到 GPU） */
inline bool convDeviceAvailable()
{
#ifdef RLCORE_ENABLE_OPENCL
    return RL::gpu::probe().available;
#else
    return false;
#endif
}

/*
 *  一整个批的 im2col 卷积前向:
 *      patches : (S, K) 行主序，S = N*Ho*Wo，K = C*kh*kw
 *      w       : (O, K) 行主序（= 权重展平）
 *      out     : (S, O) 行主序（覆盖写，内部先清零）
 *  返回 false = 设备不可用/失败（调用方回退 CPU）。
 */
inline bool convIm2colForward(const float *patches, int S, int K,
                              const float *w, int O, float *out)
{
#ifdef RLCORE_ENABLE_OPENCL
    if (!RL::gpu::probe().available) { return false; }
    GpuMatrix gm;
    if (!gm.set(w, (std::size_t)O, (std::size_t)K)) { return false; }
    /* gemm_batch 是**累加**语义 ⇒ 出参先清零 */
    std::memset(out, 0, (std::size_t)S * (std::size_t)O * sizeof(float));
    return gm.gemm_batch(patches, (std::size_t)S, out);
#else
    (void)patches; (void)S; (void)K; (void)w; (void)O; (void)out;
    return false;
#endif
}

/*
 *  可跨调用复用的 GEMM 句柄: GpuMatrix 的设备缓冲在 `set()` 相同形状时会复用，
 *  但**新建 GpuMatrix 每次都要重新分配**（实测这是单次调用里最大的一块固定开销：
 *  batch 1 的传输量只有 110 KB ≈ 0.028 ms，而整次调用之前要 0.20 ms）。
 *  注意: 权重**值**必须每次上传（训练中会被优化器原地改写，Tensor 的 version 也不会
 *  因外部直接写 data() 而自增），所以这里只省"分配"，不省"上传"（36 KB ≈ 9 µs）。
 */
class ConvGemmCache
{
public:
    bool forward(const float *patches, int S, int K, const float *w, int O, float *out)
    {
#ifdef RLCORE_ENABLE_OPENCL
        if (!RL::gpu::probe().available) { return false; }
        if (!m_w.set(w, (std::size_t)O, (std::size_t)K)) { return false; }
        std::memset(out, 0, (std::size_t)S * (std::size_t)O * sizeof(float));
        return m_w.gemm_batch(patches, (std::size_t)S, out);
#else
        (void)patches; (void)S; (void)K; (void)w; (void)O; (void)out;
        return false;
#endif
    }
    bool valid() const { return m_w.valid(); }

private:
    GpuMatrix m_w;
};

}  // namespace gpu
}  // namespace RL

#endif  // RLCORE_BACKENDS_GPU_CONV_H
