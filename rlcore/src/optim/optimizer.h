/*
 * ============================================================================
 *  rlcore/optim/optimizer.h - 优化器接口与梯度裁剪 (规则 9: 优化器必须是类)
 * ============================================================================
 *
 *  从 chinesechess/src/rl/optimize.h 迁入。那边是 `namespace Optimize` 里的 **8 个自由
 *  函数**（SGD / SGDM / Adagrad / AdaDelta / RMSProp / Adam / clamp，以及 util.hpp 的
 *  lerp 软更新），状态（v/m/δ 缓冲）由**调用方**一层层自己持有 —— 于是
 *  "哪些层有动量缓冲"这件事散落在 20+ 个 iLayer 的成员里，换优化器要改一圈。
 *
 *  这里的形态（AGENTS 规则 9 的要求）:
 *    * `iOptimizer` 是接口：`step(params, grads)` 一步更新，**状态放在对象里**；
 *    * 具体算法各成一个类（`Sgd` / `Sgdm` / `Adagrad` / `AdaDelta` / `RmsProp` / `Adam`），
 *      变体靠换类，不靠 `#ifdef` 或模式字符串；
 *    * 参数与梯度按**顺序对应**的两个 `std::vector<Tensor*>` 给（就是 `iLayer::params()` /
 *      `iLayer::grads()` 的形状），所以"层 → 优化器"的接线只有一行；
 *    * 状态按**参数下标**建（与 chess 的"每层一个 v/m"等价）；因此**不要重排 `params()`
 *      的顺序**，否则状态会错位 —— 这也是 chess 里 `write/read` 的顺序纪律。
 *
 *  梯度裁剪（与 chess 同口径，三种模式）:
 *    * `PerTensorUnitNorm`（默认，旧行为）: 每个张量 `dw /= ‖dw‖₂ + 1e-8`；
 *    * `GlobalNorm`: 先算全参数的范数，超过 `clipNorm` 时**整体等比缩小**；
 *    * `None`: 不裁剪。
 *  ⚠ 前两种的差别不是风格：`PerTensorUnitNorm` 让**每个张量都走单位步长**，
 *  于是"深浅层拿一样的步长"（eprint §4 的恒步长 regime），这是本仓库大量结论的前提。
 * ============================================================================
 */
#ifndef RLCORE_OPTIM_OPTIMIZER_H
#define RLCORE_OPTIM_OPTIMIZER_H

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace optim {

/* ---------------- 梯度裁剪模式（与 chess 的 enum 同名同序） ---------------- */
enum class GradClipMode {
    PerTensorUnitNorm = 0,   /* 旧行为: dw /= ‖dw‖ + 1e-8 (默认) */
    GlobalNorm = 1,          /* 全网范数, 超限时整体等比缩小 */
    None = 2                 /* 不裁剪 */
};

inline const char *gradClipModeName(GradClipMode m)
{
    switch (m) {
    case GradClipMode::PerTensorUnitNorm: return "per-tensor-unit-norm(legacy)";
    case GradClipMode::GlobalNorm:        return "global-norm";
    case GradClipMode::None:              return "none";
    }
    return "?";
}

/* 解析 "legacy"/"global"/"none" 等别名（大小写不敏感）；失败返回 false */
inline bool parseGradClipMode(const char *s, GradClipMode &out)
{
    if (s == nullptr) { return false; }
    std::string v(s);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i] >= 'A' && v[i] <= 'Z') { v[i] = (char)(v[i] - 'A' + 'a'); }
    }
    if (v == "legacy" || v == "unit" || v == "per-tensor" || v == "1") {
        out = GradClipMode::PerTensorUnitNorm;
        return true;
    }
    if (v == "global" || v == "global-norm" || v == "clip") {
        out = GradClipMode::GlobalNorm;
        return true;
    }
    if (v == "none" || v == "off" || v == "0") {
        out = GradClipMode::None;
        return true;
    }
    return false;
}

namespace detail {

/* ‖t‖₂：double 累加（与 chess 的 Tensor::norm2 同口径） */
inline double l2Norm(const Tensor &t)
{
    const float *p = t.data();
    double s = 0.0;
    for (int64_t i = 0; i < t.numel(); ++i) { s += (double)p[i] * (double)p[i]; }
    return std::sqrt(s);
}

/* 原地按系数缩放（梯度裁剪用） */
inline void scaleInPlace(Tensor &t, float s)
{
    float *p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) { p[i] *= s; }
}

/* 原地除以标量: 必须**真的做除法**, 不能写成乘 1/s —— chess 的裁剪是 `dw /= n`,
   两者末位不同, 逐位对拍会当场红（口径 C3）。 */
inline void divideInPlace(Tensor &t, float d)
{
    float *p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) { p[i] = p[i] / d; }
}

inline void requireAligned(const std::vector<Tensor *> &params,
                           const std::vector<Tensor *> &grads)
{
    if (params.size() != grads.size()) {
        throw std::invalid_argument("RL::optim: params 与 grads 数量不一致 (" +
                                    std::to_string(params.size()) + " vs " +
                                    std::to_string(grads.size()) + ")");
    }
    for (std::size_t i = 0; i < params.size(); ++i) {
        if (params[i] == nullptr || grads[i] == nullptr) {
            throw std::invalid_argument("RL::optim: params/grads 里有空指针");
        }
        if (params[i]->numel() != grads[i]->numel()) {
            throw std::invalid_argument("RL::optim: 第 " + std::to_string(i) +
                                        " 个参数与梯度的元素数不一致");
        }
    }
}

}  // namespace detail

/* 按模式裁剪一批梯度（原地） */
inline void clipGrads(const std::vector<Tensor *> &grads, GradClipMode mode,
                     float globalClipNorm = 1.0f)
{
    switch (mode) {
    case GradClipMode::None:
        return;
    case GradClipMode::PerTensorUnitNorm:
        for (Tensor *g : grads) {
            const float n = (float)detail::l2Norm(*g) + 1e-8f;   /* 与 chess 同口径 */
            detail::divideInPlace(*g, n);
        }
        return;
    case GradClipMode::GlobalNorm: {
        double s = 0.0;
        for (const Tensor *g : grads) {
            const double n = detail::l2Norm(*g);
            s += n * n;
        }
        const double total = std::sqrt(s);
        if (total > (double)globalClipNorm && total > 0.0) {
            const float k = (float)((double)globalClipNorm / total);
            for (Tensor *g : grads) { detail::scaleInPlace(*g, k); }
        }
        return;
    }
    }
}

/* ============================ iOptimizer ============================ */
/*
 *  一次 `step` 做: 裁剪（可选）→ 每个参数按算法更新 → 可选清零梯度（与 chess 的
 *  "优化器跑完自动 zeroGrad" 一致，调用方就不用再记得清一次）。
 */
class iOptimizer
{
public:
    virtual ~iOptimizer() = default;
    virtual const char *name() const = 0;

    virtual void step(const std::vector<Tensor *> &params,
                      const std::vector<Tensor *> &grads) = 0;

    /* 便捷: 直接喂一层（或任何 iLayer）的参数/梯度 */
    void step(layers::iLayer &layer) { step(layer.params(), layer.grads()); }

    void setGradClipMode(GradClipMode m) { m_clip = m; }
    GradClipMode gradClipMode() const { return m_clip; }
    void setGlobalClipNorm(float v) { m_globalClip = v; }
    float globalClipNorm() const { return m_globalClip; }
    void setZeroGradAfterStep(bool on) { m_zeroAfter = on; }
    bool zeroGradAfterStep() const { return m_zeroAfter; }

    int64_t stepCount() const { return m_steps; }

protected:
    /* 裁剪（受 m_clip 控制的公共前置步骤） */
    void clipIfNeeded(const std::vector<Tensor *> &grads)
    {
        clipGrads(grads, m_clip, m_globalClip);
    }
    void finish(const std::vector<Tensor *> &grads)
    {
        ++m_steps;
        if (m_zeroAfter) {
            for (Tensor *g : grads) { g->fill(0.0f); }
        }
    }

    GradClipMode m_clip = GradClipMode::PerTensorUnitNorm;
    float m_globalClip = 1.0f;
    bool m_zeroAfter = true;
    int64_t m_steps = 0;
};

/* 状态缓冲的惰性分配: 形状按参数来, 变了就重建 (与 chess 的"每层 v/m"等价) */
namespace detail {

inline void ensureState(std::vector<Tensor> &store, const std::vector<Tensor *> &params,
                        bool needMatch)
{
    bool rebuild = store.size() != params.size();
    if (!rebuild) {
        for (std::size_t i = 0; i < params.size(); ++i) {
            if (store[i].numel() != params[i]->numel()) { rebuild = true; break; }
        }
    }
    if (!rebuild) { return; }
    store.clear();
    store.reserve(params.size());
    for (const Tensor *p : params) {
        store.emplace_back(p->shape());
        store.back().fill(0.0f);
    }
    (void)needMatch;
}

}  // namespace detail

}  // namespace optim
}  // namespace RL

#endif  // RLCORE_OPTIM_OPTIMIZER_H
