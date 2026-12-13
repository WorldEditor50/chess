/*
 * ============================================================================
 *  rlcore/policies/policies.h - 编译期策略标签 (规则 9: 变体走标签, 不堆分支)
 * ============================================================================
 *
 *  这里是**空类型 + static 函数**: 没有虚函数、没有对象状态、没有运行期分派。
 *  `layers/`、`loss/`、`optim/` 用模板参数或 `using` 别名引用它们, 于是
 *  "换激活/换门控/换归约/换裁剪" 都变成**换一个类型**, 编译期就定死。
 *
 *  契约:
 *    * 每个标签都有 `static constexpr const char *name()` —— 日志/存盘要认它,
 *      测试钉住字符串 (改了名字 = 改了外部可观察行为);
 *    * **激活标签**给 `f(x)` 与 `df(x)` (一阶导数, 按**输入** x 求值) 以及张量版
 *      `applyTo(y)` / `backwardTo(out, x, y, dy)`; 数值一律转调 `RL::linalg` 的算子,
 *      不在这里重写一行内核 (生产路径与闸门因此共用同一份实现);
 *    * **门控标签**只有向量版 (`applyTo` / `backwardTo`): softmax 没有逐元素导数,
 *      给它硬造一个 `df` 只会招来误用;
 *    * **归约标签**给 `reduce(acc, n)` (double 累加值 -> float), 只在损失归约处用;
 *    * **裁剪标签**给 `apply(grads, clipNorm)` 与 `mode()`; `apply` 直接转调
 *      `optim::clipGrads(tag.mode())`, 所以标签与运行期枚举**永远同一口径**。
 *
 *  向后兼容: 现有 `ActKind` / `GradClipMode` 枚举**原样保留**作为运行期入口,
 *  新代码只走标签 (文档 §2.4 / §4 R4)。
 * ============================================================================
 */
#ifndef RLCORE_POLICIES_POLICIES_H
#define RLCORE_POLICIES_POLICIES_H

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/softmax.h"
#include "linalg/unary.h"
#include "optim/optimizer.h"

namespace RL {
namespace policies {

/* ============================== 激活标签 ============================== */
/*
 *  约定: `df(x)` 的实参是**输入** x (与 `geluDeriv` 一致), 不是输出。
 *  张量版的 `backwardTo(out, x, y, dy)` 同时拿到输入 x 与输出 y —— 各个算子挑它
 *  需要的那个 (gelu 要 x, tanh/relu 要 y), 调用方不用记哪一层是哪种。
 */

struct Gelu
{
    static constexpr const char *name() { return "gelu"; }
    static float f(float x) { return RL::linalg::geluF(x); }
    static float df(float x) { return RL::linalg::geluDeriv(x); }
    static void applyTo(Tensor &y) { RL::linalg::geluTo(y); }
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dy)
    {
        (void)y;
        RL::linalg::geluBackwardTo(out, x, dy);   /* gelu' 需要输入 x */
    }
};

struct Relu
{
    static constexpr const char *name() { return "relu"; }
    /* 与 linalg::reluTo 同判据 (`x < 0` 才置 0, 于是 -0.0f 保持 -0.0f) */
    static float f(float x) { return (x < 0.0f) ? 0.0f : x; }
    static float df(float x) { return (f(x) > 0.0f) ? 1.0f : 0.0f; }
    static void applyTo(Tensor &y) { RL::linalg::reluTo(y); }
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dy)
    {
        (void)x;
        RL::linalg::reluBackwardTo(out, y, dy);   /* relu' 只看输出是否为正 */
    }
};

struct Tanh
{
    static constexpr const char *name() { return "tanh"; }
    static float f(float x) { return std::tanh(x); }
    static float df(float x)
    {
        const float t = std::tanh(x);
        return 1.0f - t * t;
    }
    static void applyTo(Tensor &y) { RL::linalg::tanhTo(y); }
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dy)
    {
        (void)x;
        RL::linalg::tanhBackwardTo(out, y, dy);   /* tanh' = 1 - y² */
    }
};

struct Identity
{
    static constexpr const char *name() { return "identity"; }
    static float f(float x) { return x; }
    static float df(float x) { (void)x; return 1.0f; }
    static void applyTo(Tensor &y) { (void)y; }
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dy)
    {
        (void)x;
        (void)y;
        RL::linalg::copyTo(out, dy);   /* 无参数的恒等: 出参 = dy */
    }
};

/*
 *  GeluErf —— **精确 erf 口径**的标签（与 tanh 近似版的 `Gelu` 并存，不要混用）。
 *  存在的理由见 `layers/activation.h` 的 `GeluErf` 注释：legacy/棋侧的 GELU 是 erf 版，
 *  两者差 4.73e-4 @x=2.7，混用会把对拍容差逼到 1e-3。名字用 `gelu-erf`，
 *  与 `layers::actSpec(ActKind::GeluErf).policyName` 一致（C5 的闸门会逐项核对）。
 */
struct GeluErf
{
    static constexpr const char *name() { return "gelu-erf"; }
    static float f(float x) { return RL::linalg::geluErfF(x); }
    static float df(float x) { return RL::linalg::geluErfDeriv(x); }
    static void applyTo(Tensor &y) { RL::linalg::geluErfTo(y); }
    static void backwardTo(Tensor &out, const Tensor &x, const Tensor &y, const Tensor &dy)
    {
        (void)y;
        RL::linalg::geluErfBackwardTo(out, x, dy);   /* erf 版 gelu' 也要输入 x */
    }
};

/* ============================== 门控标签 ============================== */
/*
 *  MoE 的门控: 专家维度上做 softmax (或标准 logistic), 再取 top-k。
 *  没有逐元素 `df` —— 反向要用雅可比转置 (softmax) 或 σ(1−σ) (logistic),
 *  两者的形状语义不同, 所以统一走 `backwardTo`。
 */

struct GateSoftmax
{
    static constexpr const char *name() { return "gate-softmax"; }
    /* y = softmax(x) —— 与 linalg::softmaxTo **同一个内核** */
    static void applyTo(Tensor &y) { RL::linalg::softmaxTo(y); }
    /* out = Jᵀ_softmax(y)·v = y ⊙ (v − <y,v>) */
    static void backwardTo(Tensor &out, const Tensor &y, const Tensor &v)
    {
        RL::linalg::softmaxJacobianTmulTo(out, y, v);
    }
};

struct GateLogistic
{
    static constexpr const char *name() { return "gate-logistic"; }
    static float f(float z) { return RL::linalg::logisticF(z); }
    /* σ'(z) = σ(z)·(1−σ(z)), 直接转调 linalg 的口径 */
    static float df(float z) { return RL::linalg::logisticDeriv(RL::linalg::logisticF(z)); }
    static void applyTo(Tensor &y) { RL::linalg::logisticTo(y); }
    static void backwardTo(Tensor &out, const Tensor &y, const Tensor &v)
    {
        RL::linalg::logisticBackwardTo(out, y, v);
    }
};

/* ============================== 归约标签 ============================== */
/*
 *  损失归约: 输入是 double 累加和 + 元素个数, 输出是要进梯度的 float。
 *  Mean 在 n<=0 时返回 0 (而不是 NaN): "没有参与元素" 与 "平均为 0" 在这里等价。
 */

struct ReductionSum
{
    static constexpr const char *name() { return "sum"; }
    static float reduce(double acc, std::int64_t n)
    {
        (void)n;
        return (float)acc;
    }
};

struct ReductionMean
{
    static constexpr const char *name() { return "mean"; }
    static float reduce(double acc, std::int64_t n)
    {
        if (n <= 0) { return 0.0f; }
        return (float)(acc / (double)n);
    }
};

/* ============================ 梯度裁剪标签 ============================ */
/*
 *  三种模式与 `optim::GradClipMode` 一一对应 (名字也对应), `apply` 直接转调
 *  `optim::clipGrads(mode())` ⇒ 标签路径与运行期枚举路径**逐位同一口径**。
 *  ⚠ PerTensorUnitNorm 与 GlobalNorm 的差别不是风格: 前者让每个张量都走单位步长
 *  (本仓库大量结论的前提), 后者是全网等比缩小。
 */

struct ClipNone
{
    static constexpr const char *name() { return "none"; }
    static constexpr RL::optim::GradClipMode mode() { return RL::optim::GradClipMode::None; }
    static void apply(const std::vector<Tensor *> &grads, float clipNorm)
    {
        RL::optim::clipGrads(grads, mode(), clipNorm);
    }
};

struct ClipPerTensor
{
    static constexpr const char *name() { return "per-tensor-unit-norm"; }
    static constexpr RL::optim::GradClipMode mode()
    {
        return RL::optim::GradClipMode::PerTensorUnitNorm;
    }
    static void apply(const std::vector<Tensor *> &grads, float clipNorm)
    {
        RL::optim::clipGrads(grads, mode(), clipNorm);
    }
};

struct ClipGlobal
{
    static constexpr const char *name() { return "global-norm"; }
    static constexpr RL::optim::GradClipMode mode()
    {
        return RL::optim::GradClipMode::GlobalNorm;
    }
    static void apply(const std::vector<Tensor *> &grads, float clipNorm)
    {
        RL::optim::clipGrads(grads, mode(), clipNorm);
    }
};

/* 运行期 -> 编译期: 把 `GradClipMode` 收敛到标签 (一处 switch, 不是到处散着写) */
template <class Fn>
inline void dispatchGradClip(RL::optim::GradClipMode m, Fn &&fn)
{
    switch (m) {
    case RL::optim::GradClipMode::PerTensorUnitNorm: fn(ClipPerTensor()); break;
    case RL::optim::GradClipMode::GlobalNorm: fn(ClipGlobal()); break;
    case RL::optim::GradClipMode::None: fn(ClipNone()); break;
    }
}

}  // namespace policies
}  // namespace RL

#endif  // RLCORE_POLICIES_POLICIES_H
