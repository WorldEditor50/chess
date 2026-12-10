/*
 * ============================================================================
 *  rlcore/linalg/unary.h - 逐元素非线性 (tanh / relu / gelu) 及其反向
 * ============================================================================
 *
 *  规则 9 说得很清楚: 数值算子放 `RL::linalg` 自由函数, 层只做编排。激活就是
 *  "一个逐元素算子 + 一个层包装", 所以算子在这里, 类在 `layers/activation.h`。
 *
 *  口径:
 *    * 全部按**逐元素**处理, 形状任意 (只看 numel, 连续);
 *    * `tanh` 用 `std::tanh` (float 重载);
 *    * `relu` 在 0 处取 0 (`x > 0` 才通过), 反向同判据 (与 chess `reluDeriv` 一致);
 *    * `gelu` 用 tanh 近似:  0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)));
 *      反向对 x 求导 (需要**输入** x, 不是输出)。
 * ============================================================================
 */
#ifndef RLCORE_LINALG_UNARY_H
#define RLCORE_LINALG_UNARY_H

#include <cmath>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "linalg/masked.h"   /* 复用 detail::requireActionVector / requireSameNumel */

namespace RL {
namespace linalg {

constexpr float kGeluC = 0.7978845608028654f;   /* sqrt(2/pi) */
constexpr float kGeluA = 0.044715f;

inline float geluF(float x)
{
    const float x3 = x * x * x;
    const float u = kGeluC * (x + kGeluA * x3);
    return 0.5f * x * (1.0f + std::tanh(u));
}

inline float geluDeriv(float x)
{
    const float x2 = x * x;
    const float x3 = x2 * x;
    const float u = kGeluC * (x + kGeluA * x3);
    const float t = std::tanh(u);
    const float du = kGeluC * (1.0f + 3.0f * kGeluA * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}

/* ---------------- tanh ---------------- */
inline bool tanhTo(Tensor &y)
{
    detail::requireActionVector(y, "tanhTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    for (int64_t i = 0; i < n; ++i) { p[i] = std::tanh(p[i]); }
    return true;
}
/* out = v ⊙ (1 − y²), y 是 tanh 的输出 */
inline void tanhBackwardTo(Tensor &out, const Tensor &y, const Tensor &v)
{
    detail::requireActionVector(out, "tanhBackwardTo(out)");
    detail::requireActionVector(y, "tanhBackwardTo(y)");
    detail::requireActionVector(v, "tanhBackwardTo(v)");
    detail::requireSameNumel(out, y, "tanhBackwardTo");
    detail::requireSameNumel(out, v, "tanhBackwardTo");
    const int64_t n = out.numel();
    const float *yp = y.data();
    const float *vp = v.data();
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = vp[i] * (1.0f - yp[i] * yp[i]); }
}

/* ---------------- relu ---------------- */
inline bool reluTo(Tensor &y)
{
    detail::requireActionVector(y, "reluTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    for (int64_t i = 0; i < n; ++i) { if (p[i] < 0.0f) { p[i] = 0.0f; } }
    return true;
}
/* out = v ⊙ (y > 0 ? 1 : 0), y 是 relu 的输出 */
inline void reluBackwardTo(Tensor &out, const Tensor &y, const Tensor &v)
{
    detail::requireActionVector(out, "reluBackwardTo(out)");
    detail::requireActionVector(y, "reluBackwardTo(y)");
    detail::requireActionVector(v, "reluBackwardTo(v)");
    detail::requireSameNumel(out, y, "reluBackwardTo");
    detail::requireSameNumel(out, v, "reluBackwardTo");
    const int64_t n = out.numel();
    const float *yp = y.data();
    const float *vp = v.data();
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = (yp[i] > 0.0f) ? vp[i] : 0.0f; }
}

/* ---------------- gelu (tanh 近似) ---------------- */
inline bool geluTo(Tensor &y)
{
    detail::requireActionVector(y, "geluTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    for (int64_t i = 0; i < n; ++i) { p[i] = geluF(p[i]); }
    return true;
}
/* out = v ⊙ gelu'(x), x 是**输入** (不是输出) */
inline void geluBackwardTo(Tensor &out, const Tensor &x, const Tensor &v)
{
    detail::requireActionVector(out, "geluBackwardTo(out)");
    detail::requireActionVector(x, "geluBackwardTo(x)");
    detail::requireActionVector(v, "geluBackwardTo(v)");
    detail::requireSameNumel(out, x, "geluBackwardTo");
    detail::requireSameNumel(out, v, "geluBackwardTo");
    const int64_t n = out.numel();
    const float *xp = x.data();
    const float *vp = v.data();
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = vp[i] * geluDeriv(xp[i]); }
}

/* ============================================================================
 *  gelu（**精确 erf 版**）—— 与上面 tanh 近似版**并存的两种口径**，不要混用。
 *
 *  为什么要有两个：`chinesechess` / `nn/legacy` 的口径是**精确 erf**
 *  （`nn_tensor.cpp:190` 与 `nn_layers.cpp:505`），D2' 要把国际象棋的 MLP/Transformer
 *  agent 从 legacy 迁到 `layers/composite` 并逐项对拍，就必须能原样复现 erf 版；
 *  而 rlcore 既有的 `layers::Gelu` 是 tanh 近似（`geluF`）。
 *  实测两者差 **4.73e-4 @ x=2.7**（见 `docs/composite_backbones_spec_2026_12.md` §1）——
 *  直接复用近似版会把对拍容差撑到 1e-3，等于失去闸门意义。
 *
 *      gelu_erf(x)      = 0.5·x·(1 + erf(x/√2))
 *      gelu_erf'(x)     = Φ(x) + x·φ(x) ,  Φ = 0.5(1+erf(x/√2)),  φ = exp(−x²/2)/√(2π)
 *
 *  与 legacy 的常数逐位同源（0.70710678f / 0.3989422804014327f）。
 * ============================================================================ */
constexpr float kGeluErfInvSqrt2 = 0.70710678f;
constexpr float kInvSqrt2Pi = 0.3989422804014327f;

inline float geluErfF(float x)
{
    return 0.5f * x * (1.0f + std::erf(x * kGeluErfInvSqrt2));
}

inline float geluErfDeriv(float x)
{
    const float phi = 0.5f * (1.0f + std::erf(x * kGeluErfInvSqrt2));
    const float pdf = kInvSqrt2Pi * std::exp(-0.5f * x * x);
    return phi + x * pdf;
}

inline bool geluErfTo(Tensor &y)
{
    detail::requireActionVector(y, "geluErfTo");
    const int64_t n = y.numel();
    if (n == 0) { return false; }
    float *p = y.data();
    for (int64_t i = 0; i < n; ++i) { p[i] = geluErfF(p[i]); }
    return true;
}

/* out = v ⊙ gelu_erf'(x)，x 是**输入**（不是输出） */
inline void geluErfBackwardTo(Tensor &out, const Tensor &x, const Tensor &v)
{
    detail::requireActionVector(out, "geluErfBackwardTo(out)");
    detail::requireActionVector(x, "geluErfBackwardTo(x)");
    detail::requireActionVector(v, "geluErfBackwardTo(v)");
    detail::requireSameNumel(out, x, "geluErfBackwardTo");
    detail::requireSameNumel(out, v, "geluErfBackwardTo");
    const int64_t n = out.numel();
    const float *xp = x.data();
    const float *vp = v.data();
    float *op = out.data();
    for (int64_t i = 0; i < n; ++i) { op[i] = vp[i] * geluErfDeriv(xp[i]); }
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_UNARY_H
