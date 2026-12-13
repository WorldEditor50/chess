/*
 * ============================================================================
 *  rlcore/linalg/reduce.h - Tensor 上的归约 (T2 第一块)
 * ============================================================================
 *
 *  语义:
 *    * **行主序完整遍历** (最后一维最快), 与 chinesechess `Tensor_::posOf` 的
 *      遍历顺序一致 —— 于是对同一份数据, 归约结果与旧实现逐位相同;
 *    * 累加用 double, 最后再转回 float (与旧 `Tensor_::sum()` 的 double 累加一致);
 *    * 接受任意 stride 的视图 (不拷贝): 走 odometer 用 stride 定位;
 *    * `argmax` 取**首个**最大值 (严格大于才更新, 与旧实现一致);
 *    * `norm2` = sqrt(Σx²) (double 累加 → double 开方 → float)。
 */
#ifndef RLCORE_LINALG_REDUCE_H
#define RLCORE_LINALG_REDUCE_H

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireReducible(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
}

template <typename Visitor>
inline void forEach(const Tensor &t, Visitor &&visit)
{
    const float *base = t.data();
    const int r = t.rank();
    if (r == 0) { visit(base[0]); return; }
    /*
       [2026-12 G36] **连续张量走线性快路径**：下面的下标行走对每个元素都要重算
       `Σ ids[d]·stride[d]`，在 52 M 参数的张量上把 `norm2` 拖成每元素数纳秒级
       （RMSProp 的裁剪路径每层都要算一次）。连续时按 base[0..numel) 线性走，
       **访问顺序与下标行走完全相同（行主序）** ⇒ 累加顺序不变 ⇒ 逐位相同
       （`probe_rmsprop_exact` 的 clipGrad=true 一组钉住）。
    */
    if (t.isContiguous()) {
        const int64_t n = t.numel();
        for (int64_t i = 0; i < n; ++i) { visit(base[i]); }
        return;
    }
    int ids[kMaxRank] = {0};
    for (;;) {
        int64_t off = 0;
        for (int d = 0; d < r; ++d) { off += (int64_t)ids[d] * t.stride()[d]; }
        visit(base[off]);
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < t.shape()[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
}

}  // namespace detail

inline double sumDouble(const Tensor &t)
{
    detail::requireReducible(t, "sum");
    double acc = 0.0;
    detail::forEach(t, [&](float v) { acc += (double)v; });
    return acc;
}

inline float sum(const Tensor &t) { return (float)sumDouble(t); }

inline float mean(const Tensor &t)
{
    const int64_t n = t.numel();
    if (n <= 0) { throw std::invalid_argument("RL::linalg::mean: 空张量"); }
    return (float)(sumDouble(t) / (double)n);
}

inline float maxValue(const Tensor &t)
{
    detail::requireReducible(t, "max");
    if (t.numel() <= 0) { throw std::invalid_argument("RL::linalg::maxValue: 空张量"); }
    bool first = true;
    float best = 0.0f;
    detail::forEach(t, [&](float v) {
        if (first || v > best) { best = v; first = false; }
    });
    return best;
}

/* 行主序下的第一个最大元素平铺下标 (首个最大值, 严格大于才更新) */
inline int64_t argmax(const Tensor &t)
{
    detail::requireReducible(t, "argmax");
    if (t.numel() <= 0) { throw std::invalid_argument("RL::linalg::argmax: 空张量"); }
    int64_t idx = 0, bestIdx = 0;
    bool first = true;
    float best = 0.0f;
    detail::forEach(t, [&](float v) {
        if (first || v > best) { best = v; bestIdx = idx; first = false; }
        ++idx;
    });
    return bestIdx;
}

inline float norm2(const Tensor &t)
{
    detail::requireReducible(t, "norm2");
    double acc = 0.0;
    detail::forEach(t, [&](float v) { acc += (double)v * (double)v; });
    return (float)std::sqrt(acc);
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_REDUCE_H
