/*
 * ============================================================================
 *  rlcore/linalg/softmax.h - softmax / logistic 及其雅可比转置乘 (M1)
 * ============================================================================
 *
 *  为什么单独一个头: MoE 的门控就是一个"对 E 个专家做 softmax（或标准 logistic）
 *  再取 top-k"的算子; 而 chess 侧的门控反向要显式用 softmax 的雅可比转置
 *  (`Softmax::jacobian_transpose_mul`)。这两个东西在 rlcore 里还没有。
 *
 *  精度口径 (与 chinesechess `src/rl/activate.h` 的 `Softmax::f` 逐位相同):
 *    * 先减最大值 (`y[i] = x[i] - max`), max 用 float 严格比较取首个;
 *    * `y[i] = std::exp(y[i])` (float 实参走 float 重载);
 *    * 分母 `s` 用 **float 顺序累加**;
 *    * 最后 **除以** s (`y[i] /= s`), 不是乘 1/s —— chess 的 softmax 是除法,
 *      而 agent 里的 maskedSoftmax 是乘法, 两者末位不同, 不能混用。
 *
 *  雅可比转置乘 (O(N), 不构造 N×N 矩阵):
 *      J[i][j] = y[i]·(δ_ij − y[j])       (对称)
 *      (Jᵀ·v)[i] = y[i]·(v[i] − Σ_k y[k]·v[k])
 *  与 `linalg::maskedSoftmaxBackwardTo` 同式 (后者额外把 y=0 的位置置 0, 结果相同,
 *  因为 y=0 时 y·(...) 本来就是 0)。
 * ============================================================================
 */
#ifndef RLCORE_LINALG_SOFTMAX_H
#define RLCORE_LINALG_SOFTMAX_H

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "linalg/masked.h"   /* 复用 detail::requireActionVector / requireSameNumel */

namespace RL {
namespace linalg {

/*
 *  原地 softmax (对整块 numel 当作一个向量; 与 chess 对 (N,1) 张量的用法一致)。
 *  返回 false 表示张量为空 (什么都没做)。
 */
inline bool softmaxTo(Tensor &y)
{
    detail::requireActionVector(y, "softmaxTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    float maxValue = p[0];
    for (int64_t i = 1; i < n; ++i) {
        if (p[i] > maxValue) { maxValue = p[i]; }
    }
    for (int64_t i = 0; i < n; ++i) { p[i] = p[i] - maxValue; }
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        p[i] = std::exp(p[i]);
        s += p[i];
    }
    for (int64_t i = 0; i < n; ++i) { p[i] = p[i] / s; }
    return true;
}

/* 便捷版: 返回新的 softmax 结果 (不修改输入) */
inline Tensor softmax(const Tensor &x)
{
    Tensor y = x.clone();
    softmaxTo(y);
    return y;
}

/*
 *  out = Jᵀ_softmax(y) · v  =  y ⊙ (v − <y,v>)
 *  三个操作数连续、numel 相同; out 可以是新张量, 但**不能**与 v 共用缓冲时直接写
 *  (本函数先算 dot 再逐元素写, 所以 out 与 v 同一缓冲是安全的; 与 y 同一缓冲不安全)。
 */
inline void softmaxJacobianTmulTo(Tensor &out, const Tensor &y, const Tensor &v)
{
    detail::requireActionVector(out, "softmaxJacobianTmulTo(out)");
    detail::requireActionVector(y, "softmaxJacobianTmulTo(y)");
    detail::requireActionVector(v, "softmaxJacobianTmulTo(v)");
    detail::requireSameNumel(out, y, "softmaxJacobianTmulTo");
    detail::requireSameNumel(out, v, "softmaxJacobianTmulTo");
    const int64_t n = out.numel();
    const float *yp = y.data();
    const float *vp = v.data();
    float dot = 0.0f;
    for (int64_t k = 0; k < n; ++k) { dot += yp[k] * vp[k]; }
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = yp[i] * (vp[i] - dot); }
}

/*
 *  标准 logistic (不是 RL::Sigmoid 的 1.702 斜率版本 —— 后者是 GELU 近似用的
 *  "硬 sigmoid", 比标准 logistic 陡得多, 拿它做门控会与文献不可比)。
 *  分段写法避免 exp 溢出。
 */
inline float logisticF(float z)
{
    if (z >= 0.0f) {
        const float e = std::exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(z);
    return e / (1.0f + e);
}

/* dσ/dz = σ·(1−σ), 用输出值算 */
inline float logisticDeriv(float y) { return y * (1.0f - y); }

/* 原地 logistic */
inline bool logisticTo(Tensor &y)
{
    detail::requireActionVector(y, "logisticTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    for (int64_t i = 0; i < n; ++i) { p[i] = logisticF(p[i]); }
    return true;
}

/* out = v ⊙ σ'(y)  (逐元素; y 是 logistic 的**输出**) */
inline void logisticBackwardTo(Tensor &out, const Tensor &y, const Tensor &v)
{
    detail::requireActionVector(out, "logisticBackwardTo(out)");
    detail::requireActionVector(y, "logisticBackwardTo(y)");
    detail::requireActionVector(v, "logisticBackwardTo(v)");
    detail::requireSameNumel(out, y, "logisticBackwardTo");
    detail::requireSameNumel(out, v, "logisticBackwardTo");
    const int64_t n = out.numel();
    const float *yp = y.data();
    const float *vp = v.data();
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = vp[i] * logisticDeriv(yp[i]); }
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_SOFTMAX_H
