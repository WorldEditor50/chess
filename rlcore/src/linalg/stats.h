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
#include "linalg/reduce.h"   /* mean()：covariance 与旧实现用同一个均值口径 */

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

/* ============================================================================
 *  2026-12：从 `chinesechess/src/rl/util.hpp` 挑过来的**算法无关**统计量
 * ============================================================================
 *  挑选原则（见 `docs/utility_port_2026_12.md`）：
 *    * 纯标量数学、与场景无关 → 进 rlcore；
 *    * 探索/采样策略（ε-greedy、Gumbel-softmax、noise）→ **留游戏**（算法口径，
 *      使用点全在 dqn/convdqn/sac/dpg/ddpg/drpg/mpg/convpg/qlstm 里）。
 *
 *  ⚠ 逐位口径（与旧实现完全相同，`test_rlcore_util.cpp` 里逐位对拍）：
 *    * 全部用 **float 顺序累加**（旧实现如此，不要"顺手"改成 double）；
 *    * `covariance` **不除以 n** —— 旧实现就如此，它是"未归一化协方差"。改成除以 n
 *      会让调用点量级整体缩小 n 倍，而且不报错；
 *    * `gmean` 的 `1/n` 指数是 **double**（旧实现 `1.0/numel`），结果再收回 float；
 *    * 空张量：旧实现返回 NaN（0/0）。框架侧**响亮失败** —— 有意的口径差异。
 * ============================================================================ */

namespace detail {

inline void requireStatsInput(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧");
    }
    if (!t.isContiguous()) {
        throw std::logic_error(std::string("RL::linalg: ") + what + " 必须连续");
    }
    if (t.numel() <= 0) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what +
                                    " 的元素数为 0（该统计量在 n=0 时无定义）");
    }
}

}  // namespace detail

/* 围绕给定均值的总体方差：Σ(x_i − u)² / n（float 累加，与旧 `RL::variance` 逐位相同） */
inline float varianceAround(const Tensor &x, float u)
{
    detail::requireStatsInput(x, "varianceAround");
    const float *p = x.data();
    const int64_t n = x.numel();
    float sigma = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float d = p[i] - u;
        sigma += d * d;
    }
    return sigma / (float)n;
}

/* 未归一化协方差：Σ(x1−E x1)(x2−E x2)（**不除以 n**，与旧实现一致） */
inline float covariance(const Tensor &x1, const Tensor &x2)
{
    detail::requireStatsInput(x1, "covariance(x1)");
    detail::requireStatsInput(x2, "covariance(x2)");
    if (x1.numel() != x2.numel()) {
        throw std::invalid_argument("RL::linalg::covariance: 两个张量元素数不符");
    }
    const float u = mean(x1);
    const float v = mean(x2);
    const float *p1 = x1.data();
    const float *p2 = x2.data();
    const int64_t n = x1.numel();
    float covar = 0.0f;
    for (int64_t i = 0; i < n; ++i) { covar += (p1[i] - u) * (p2[i] - v); }
    return covar;
}

/* 调和平均：n / Σ(1/x_i)（float 累加；含 0 时按 IEEE 得 inf/NaN，不静默改语义） */
inline float hmean(const Tensor &x)
{
    detail::requireStatsInput(x, "hmean");
    const float *p = x.data();
    const int64_t n = x.numel();
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) { s += 1.0f / p[i]; }
    return (float)n / s;
}

/* 几何平均：pow(Π x_i, 1/n)（指数用 double，与旧实现一致） */
inline float gmean(const Tensor &x)
{
    detail::requireStatsInput(x, "gmean");
    const float *p = x.data();
    const int64_t n = x.numel();
    float s = 1.0f;
    for (int64_t i = 0; i < n; ++i) { s *= p[i]; }
    return (float)std::pow((double)s, 1.0 / (double)n);
}

/* 三阶中心矩 Σ(x−u)³/n（偏度用；旧名 `RL::M3`） */
inline float moment3(const Tensor &x, float u)
{
    detail::requireStatsInput(x, "moment3");
    const float *p = x.data();
    const int64_t n = x.numel();
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float d = p[i] - u;
        s += d * d * d;
    }
    return s / (float)n;
}

/* 四阶中心矩 Σ(x−u)⁴/n（峰度用；旧名 `RL::M4`） */
inline float moment4(const Tensor &x, float u)
{
    detail::requireStatsInput(x, "moment4");
    const float *p = x.data();
    const int64_t n = x.numel();
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float d = p[i] - u;
        s += d * d * d * d;
    }
    return s / (float)n;
}

/* 正态密度：exp(−(x−u)²/(2σ²)) / sqrt(2πσ²)（与旧 `RL::gaussian` 逐位相同） */
inline float gaussianPdf(float x, float u, float sigma)
{
    const float s2 = sigma * sigma;
    return std::exp(-0.5f * (x - u) * (x - u) / s2) / std::sqrt(2.0f * 3.1415926535898f * s2);
}

/* 标量夹紧到 [lo, hi]（旧 `RL::clip`）。
   ⚠ 旧文件里的 `clamp(Tensor&, lo, hi)` **有 bug**（第二行用的是未夹紧的 `xi`，
   于是下界被丢掉），这里只搬标量版，不搬那个原地版。 */
inline float clipScalar(float x, float lo, float hi)
{
    if (x < lo) { return lo; }
    if (x > hi) { return hi; }
    return x;
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_STATS_H
