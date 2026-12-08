/*
 * ============================================================================
 *  rlcore/linalg/stats.h - 统计与度量 (L2, 迁移自 N-spirits LinAlg 的语义)
 * ============================================================================
 *
 *  与 N-spirits 的对应与差异 (见 rlcore/docs/linalg_migration_from_nspirits_2026_12.md):
 *    * `columnMean` / `columnVariance`: 都是"第 0 维是 batch, 其余是特征"的口径;
 *      方差**有偏**(除以 rows) —— 与 N-spirits 一致, 也与生产 LayerNorm 一致;
 *      结果是**覆盖写**到出参 (它也是这样: 先累加再除), 不做 += 累加;
 *    * `dot/cosine/distL1/distL2`: 返回标量。`dot` 优先走 `simdops::dot` (多累加器),
 *      **不是**标量 k 升序, 所以与 N-spirits 的标量实现不逐位相同 (C3), 测试按
 *      double 参考 + 容差比;
 *    * 只有秩 2 的形态在本文件里承诺 (N-spirits 也是 2-D); N 维的列统计等接入
 *      LayerNorm 组件时再按需扩展, 不在这里偷偷加。
 */
#ifndef RLCORE_LINALG_STATS_H
#define RLCORE_LINALG_STATS_H

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "backends/simd/simd_ops.hpp"
#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireCpu(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
}

inline void require2D(const Tensor &t, const char *what)
{
    requireCpu(t, what);
    if (t.rank() != 2) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 必须是 2 维 (rows,cols)");
    }
}

/* 取连续数据指针 (不连续就先拷一份, 仅为读取) */
inline const float *dataOf(const Tensor &t, Tensor &scratch)
{
    if (t.isContiguous()) { return t.data(); }
    scratch = t.contiguous();
    return scratch.data();
}

}  // namespace detail

/* out[j] = mean_i x[i][j]   (有偏, 除以 rows; 覆盖写; out 的元素数 == cols) */
inline void columnMean(Tensor &out, const Tensor &x)
{
    detail::require2D(x, "columnMean 的 x");
    const int rows = x.shape()[0], cols = x.shape()[1];
    if (out.numel() != (int64_t)cols) {
        throw std::invalid_argument("RL::linalg::columnMean: out 的元素数应等于列数");
    }
    detail::requireCpu(out, "out");
    if (!out.isContiguous()) { throw std::logic_error("RL::linalg::columnMean: out 必须连续"); }
    Tensor sx;
    const float *p = detail::dataOf(x, sx);
    float *o = out.data();
    for (int j = 0; j < cols; ++j) {
        double acc = 0.0;
        for (int i = 0; i < rows; ++i) { acc += (double)p[(std::size_t)i * (std::size_t)cols + j]; }
        o[j] = (float)(acc / (double)rows);
    }
}

/* out[j] = (1/rows)·Σ_i (x[i][j] - mean[j])²  (有偏) */
inline void columnVariance(Tensor &out, const Tensor &x, const Tensor &mean)
{
    detail::require2D(x, "columnVariance 的 x");
    const int rows = x.shape()[0], cols = x.shape()[1];
    if (mean.numel() != (int64_t)cols) {
        throw std::invalid_argument("RL::linalg::columnVariance: mean 的元素数应等于列数");
    }
    if (out.numel() != (int64_t)cols) {
        throw std::invalid_argument("RL::linalg::columnVariance: out 的元素数应等于列数");
    }
    detail::requireCpu(mean, "mean");
    detail::requireCpu(out, "out");
    if (!mean.isContiguous() || !out.isContiguous()) {
        throw std::logic_error("RL::linalg::columnVariance: mean/out 必须连续");
    }
    Tensor sx;
    const float *p = detail::dataOf(x, sx);
    const float *mu = mean.data();
    float *o = out.data();
    for (int j = 0; j < cols; ++j) {
        const double m = (double)mu[j];
        double acc = 0.0;
        for (int i = 0; i < rows; ++i) {
            const double d = (double)p[(std::size_t)i * (std::size_t)cols + j] - m;
            acc += d * d;
        }
        o[j] = (float)(acc / (double)rows);
    }
}

/* 点积 (元素数相同即可, 不要求同形状; 走 simdops::dot) */
inline double dotAcc(const Tensor &a, const Tensor &b)
{
    detail::requireCpu(a, "dot 的 a");
    detail::requireCpu(b, "dot 的 b");
    if (a.numel() != b.numel()) {
        throw std::invalid_argument("RL::linalg::dot: 元素数不同 (" + std::to_string(a.numel()) +
                                    " vs " + std::to_string(b.numel()) + ")");
    }
    Tensor sa, sb;
    const float *pa = detail::dataOf(a, sa);
    const float *pb = detail::dataOf(b, sb);
    const std::size_t n = (std::size_t)a.numel();
    if (n == 0) { return 0.0; }
    return (double)simdops::dot(pa, pb, n);
}

inline float dot(const Tensor &a, const Tensor &b) { return (float)dotAcc(a, b); }

/* cos(a,b) = <a,b> / (|a|·|b|); 任一范数为 0 时返回 NaN (不静默改语义) */
inline float cosine(const Tensor &a, const Tensor &b)
{
    const double d = dotAcc(a, b);
    const double na = dotAcc(a, a);
    const double nb = dotAcc(b, b);
    return (float)(d / std::sqrt(na * nb));
}

/* distL1(a,b) = Σ|a-b|; distL2(a,b) = sqrt(Σ(a-b)²) (N-spirits 的 normL1/normL2) */
inline double distL1(const Tensor &a, const Tensor &b)
{
    detail::requireCpu(a, "distL1 的 a");
    detail::requireCpu(b, "distL1 的 b");
    if (a.numel() != b.numel()) {
        throw std::invalid_argument("RL::linalg::distL1: 元素数不同");
    }
    Tensor sa, sb;
    const float *pa = detail::dataOf(a, sa);
    const float *pb = detail::dataOf(b, sb);
    double acc = 0.0;
    for (int64_t i = 0; i < a.numel(); ++i) { acc += std::fabs((double)pa[i] - (double)pb[i]); }
    return acc;
}

inline double distL2(const Tensor &a, const Tensor &b)
{
    detail::requireCpu(a, "distL2 的 a");
    detail::requireCpu(b, "distL2 的 b");
    if (a.numel() != b.numel()) {
        throw std::invalid_argument("RL::linalg::distL2: 元素数不同");
    }
    Tensor sa, sb;
    const float *pa = detail::dataOf(a, sa);
    const float *pb = detail::dataOf(b, sb);
    double acc = 0.0;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const double d = (double)pa[i] - (double)pb[i];
        acc += d * d;
    }
    return std::sqrt(acc);
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_STATS_H
