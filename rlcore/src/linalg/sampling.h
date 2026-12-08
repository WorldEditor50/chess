/*
 * ============================================================================
 *  rlcore/linalg/sampling.h - 采样算子 (L4, 迁移自 N-spirits 的 bernoulli/gaussian 语义)
 * ============================================================================
 *
 *  与 N-spirits 的关键差异 (见 rlcore/docs/linalg_migration_from_nspirits_2026_12.md):
 *    * 它用**全局** `Random::engine`；这里把 rng 作为**参数**传进来 —— 同种子可复现
 *      是硬要求（AGENTS 规则 7 的教训：随机流一走岔，整张对比就废了）；
 *    * 模板化在"有 uniform01() 的 RngT"上 —— 于是 `linalg` 不依赖 `nn`；
 *      rlcore 自己的 `RL::nn::Rng` 与任何同样接口的引擎都能直接用；
 *    * 采样顺序是**行主序的完整遍历**（与归约/拷贝一致），所以"同种子 ⇒ 同序列"
 *      与张量形状无关（只要元素数相同）。
 *
 *  正态采样用 Box–Muller（只用 uniform01），不复用 `nn::Rng::normal()` ——
 *  这样采样序列的可复现性只取决于"uniform01 的调用次数与顺序"，与具体引擎实现解耦。
 */
#ifndef RLCORE_LINALG_SAMPLING_H
#define RLCORE_LINALG_SAMPLING_H

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireSamplingTarget(const Tensor &x, const char *what)
{
    if (!x.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (x.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
    if (!x.isContiguous()) {
        throw std::logic_error(std::string("RL::linalg: ") + what + " 必须是连续张量");
    }
}

}  // namespace detail

/* Bernoulli(p): x[i] = 1 (u < p) 或 0。p 会被夹到 [0,1]。 */
template <class RngT>
inline void bernoulliInto(Tensor &x, float p, RngT &rng)
{
    detail::requireSamplingTarget(x, "bernoulliInto 的 x");
    float th = p;
    if (!(th > 0.0f)) { th = 0.0f; }        /* NaN 也当 0 */
    if (th > 1.0f) { th = 1.0f; }
    float *o = x.data();
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) { o[i] = (rng.uniform01() < th) ? 1.0f : 0.0f; }
}

/* 高斯 N(mu, sigma): Box–Muller, 每次样消耗两次 uniform01。sigma 取绝对值。 */
template <class RngT>
inline void gaussianInto(Tensor &x, float mu, float sigma, RngT &rng)
{
    detail::requireSamplingTarget(x, "gaussianInto 的 x");
    const float s = std::fabs(sigma);
    constexpr float kTwoPi = 6.28318530717958647692f;
    float *o = x.data();
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) {
        float u1 = rng.uniform01();          /* [0,1) */
        if (u1 <= 0.0f) { u1 = 1e-7f; }      /* log(0) 保护: 仍可复现 (常数替代) */
        const float u2 = rng.uniform01();
        const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPi * u2);
        o[i] = mu + s * z;
    }
}

/* inverted dropout 掩码: x[i] = (u < keep) ? 1/keep : 0 (期望恒为 1, 推理不用再缩放)。
   keep 夹到 (0,1]; keep<=0 时全部置 0 (退化成"全丢弃", 不产生 inf)。 */
template <class RngT>
inline void dropoutMaskInto(Tensor &x, float keep, RngT &rng)
{
    detail::requireSamplingTarget(x, "dropoutMaskInto 的 x");
    if (!(keep > 0.0f)) {
        x.fill(0.0f);
        return;
    }
    const float k = (keep > 1.0f) ? 1.0f : keep;
    const float scale = 1.0f / k;
    float *o = x.data();
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) { o[i] = (rng.uniform01() < k) ? scale : 0.0f; }
}

/* x += mask*y : 常见的"dropout 生效"形态 (先把 mask 采进临时张量, 再逐元素乘)。
   这里只提供 mask 的生成; 组合运算用 elementwise.h 的 mulTo/scaleTo, 不新增内核。 */

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_SAMPLING_H
