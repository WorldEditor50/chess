/*
 * ============================================================================
 *  rlcore/optim/clamp.h - 权重夹取 / 软更新 (C8: chess 的第 8 个"自由函数")
 * ============================================================================
 *
 *  从 chinesechess 迁入两个**不属于任何单一算法**的算子（它们原来分别是
 *  `Optimize::clamp` 与 `util.hpp::lerp`，后者是 `softUpdateTo` 的唯一实现路径）:
 *
 *    clampWeights(w, lo, hi, rng): 越界的元素**从 [lo,hi] 重新采样**（不是夹到边界！）。
 *        这个语义必须保留：它在本仓库被用来把"训练跑飞的权重"拉回可行域，
 *        夹到边界会让大量元素堆在边界上（信息丢失、且下一次照样越界）。
 *        ⚠ 因为要重采样，**顺序会改数值**：`clamp` 与优化器的调用顺序一变，
 *        "哪个参数拿到哪个随机数"就变了（值集合相同、分配不同）。chess 的
 *        seq_transformer 抽类时就是在这里踩过一次"顺序不等价"，见
 *        rlcore/docs/seq_transformer_design.md §8.2。
 *
 *    softUpdate(target, source, r): target = (1−r)·target + r·source  （Polyak 软更新）
 *        与 chess `lerp(Tensor&, const Tensor&, float)` 逐位同口径。
 *
 *  两者都是"参数集合级"的操作，所以放在 `optim/` 里而不是 `linalg/`：
 *  它们的作用对象是**训练中的参数**，和优化器同一层语义。
 * ============================================================================
 */
#ifndef RLCORE_OPTIM_CLAMP_H
#define RLCORE_OPTIM_CLAMP_H

#include <cmath>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "nn/nn_tensor.h"   /* RL::nn::Rng (uniform01) */

namespace RL {
namespace optim {

/* 越界元素从 [lo,hi] 重新采样（与 chess Optimize::clamp 同语义） */
inline void clampWeights(Tensor &w, float lo, float hi, nn::Rng &rng)
{
    if (!(lo <= hi)) { throw std::invalid_argument("RL::optim::clampWeights: 要求 lo <= hi"); }
    float *p = w.data();
    const float span = hi - lo;
    for (int64_t i = 0; i < w.numel(); ++i) {
        if (p[i] > hi || p[i] < lo) {
            p[i] = lo + span * rng.uniform01();
        }
    }
}

/* 一批参数一起夹取（顺序按 params 顺序；见头注里"顺序会改数值"的说明） */
inline void clampWeights(std::vector<Tensor *> params, float lo, float hi, nn::Rng &rng)
{
    for (Tensor *p : params) { clampWeights(*p, lo, hi, rng); }
}

/* Polyak 软更新: target = (1−r)·target + r·source */
inline void softUpdate(Tensor &target, const Tensor &source, float r)
{
    if (target.numel() != source.numel()) {
        throw std::invalid_argument("RL::optim::softUpdate: 两个张量元素数不同");
    }
    float *tp = target.data();
    const float *sp = source.data();
    for (int64_t i = 0; i < target.numel(); ++i) {
        tp[i] = (1.0f - r) * tp[i] + r * sp[i];
    }
}

/* 一对（组）张量的软更新: 用于 target 网络 */
inline void softUpdate(const std::vector<Tensor *> &targets,
                       const std::vector<Tensor *> &sources, float r)
{
    if (targets.size() != sources.size()) {
        throw std::invalid_argument("RL::optim::softUpdate: 两组张量数量不同");
    }
    for (std::size_t i = 0; i < targets.size(); ++i) {
        softUpdate(*targets[i], *sources[i], r);
    }
}

}  // namespace optim
}  // namespace RL

#endif  // RLCORE_OPTIM_CLAMP_H
