/*
 * ============================================================================
 *  rlcore/linalg/elementwise.h - 逐元素算子 (L1, 迁移自 N-spirits LinAlg 的语义)
 * ============================================================================
 *
 *  与 N-spirits 的关系 (见 rlcore/docs/linalg_migration_from_nspirits_2026_12.md):
 *    * 借语义, 不借实现: 它返回新张量; 我们沿用本库约定 —— **累加到出参**,
 *      唯一的例外是 `lerpTo`/`lerpInPlace` (它的定义就是"混合成新值", 覆盖写);
 *    * 支持**同秩广播** (某维相等, 或其中一侧为 1); 用 `Tensor::broadcastTo` 得到的
 *      stride=0 视图做, 不拷贝;
 *    * 出参必须是连续、可写、CPU 侧; 操作数可以是任意 stride 视图;
 *    * 逐元素运算没有求和顺序问题 (不像 GEMM), 所以这里不用管 C3 的舍入口径。
 */
#ifndef RLCORE_LINALG_ELEMENTWISE_H
#define RLCORE_LINALG_ELEMENTWISE_H

#include <cstddef>
#include <stdexcept>
#include <string>

#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireCpuWritable(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
    if (!t.isContiguous()) {
        throw std::logic_error(std::string("RL::linalg: ") + what + " 必须是连续张量");
    }
}

/* 以 out 的形状为准做同秩广播检查, 并用 stride=0 视图表示被广播的一侧 */
inline Tensor broadcastOperand(const Tensor &op, const Shape &outShape, const char *what)
{
    if (op.rank() != outShape.rank()) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what +
                                    " 的秩与出参不同 (不支持降秩广播)");
    }
    return op.broadcastTo(outShape);   /* 形状不符时内部抛 invalid_argument */
}

/* 按 out 的行主序遍历, 用两侧的 stride (广播维为 0) 定位 */
template <typename Op>
inline void runElementwise(Tensor &out, const Tensor &a, const Tensor &b, Op op)
{
    requireCpuWritable(out, "出参");
    const Tensor A = broadcastOperand(a, out.shape(), "第一操作数");
    const Tensor B = broadcastOperand(b, out.shape(), "第二操作数");
    float *o = out.data();
    const float *pa = A.data();
    const float *pb = B.data();
    const int r = out.rank();
    const int64_t n = out.numel();
    if (n == 0) { return; }
    if (r == 0) {
        o[0] += op(pa[0], pb[0]);
        return;
    }
    int ids[kMaxRank] = {0};
    for (;;) {
        int64_t oa = 0, ob = 0, oo = 0;
        for (int d = 0; d < r; ++d) {
            oa += (int64_t)ids[d] * A.stride()[d];
            ob += (int64_t)ids[d] * B.stride()[d];
            oo += (int64_t)ids[d] * out.stride()[d];
        }
        o[oo] += op(pa[oa], pb[ob]);
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < out.shape()[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
}

}  // namespace detail

/* out += a + b */
inline void addTo(Tensor &out, const Tensor &a, const Tensor &b)
{
    detail::runElementwise(out, a, b, [](float x, float y) { return x + y; });
}
/* out += a - b */
inline void subTo(Tensor &out, const Tensor &a, const Tensor &b)
{
    detail::runElementwise(out, a, b, [](float x, float y) { return x - y; });
}
/* out += a * b */
inline void mulTo(Tensor &out, const Tensor &a, const Tensor &b)
{
    detail::runElementwise(out, a, b, [](float x, float y) { return x * y; });
}
/* out += a / b (b 含 0 时按 IEEE 得到 inf/nan, 不静默改语义) */
inline void divTo(Tensor &out, const Tensor &a, const Tensor &b)
{
    detail::runElementwise(out, a, b, [](float x, float y) { return x / y; });
}
/* out += x * s (标量版, 对应 N-spirits 的隐式标量乘) */
inline void scaleTo(Tensor &out, const Tensor &x, float s)
{
    detail::runElementwise(out, x, x, [s](float v, float) { return v * s; });
}

namespace detail {
/* lerp 是覆盖写: out = (1-α)x1 + α x2 */
template <typename Fn>
inline void runLerp(Tensor &out, const Tensor &x1, const Tensor &x2, float alpha, Fn fn)
{
    requireCpuWritable(out, "出参");
    const Tensor A = broadcastOperand(x1, out.shape(), "x1");
    const Tensor B = broadcastOperand(x2, out.shape(), "x2");
    float *o = out.data();
    const float *pa = A.data();
    const float *pb = B.data();
    const int r = out.rank();
    if (out.numel() == 0) { return; }
    if (r == 0) {
        o[0] = fn(pa[0], pb[0], alpha);
        return;
    }
    int ids[kMaxRank] = {0};
    for (;;) {
        int64_t oa = 0, ob = 0, oo = 0;
        for (int d = 0; d < r; ++d) {
            oa += (int64_t)ids[d] * A.stride()[d];
            ob += (int64_t)ids[d] * B.stride()[d];
            oo += (int64_t)ids[d] * out.stride()[d];
        }
        o[oo] = fn(pa[oa], pb[ob], alpha);
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < out.shape()[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
}
}  // namespace detail

/* out = (1-α)·x1 + α·x2 (EMA / Polyak / 软目标混合) */
inline void lerpTo(Tensor &out, const Tensor &x1, const Tensor &x2, float alpha)
{
    detail::runLerp(out, x1, x2, alpha,
                    [](float a, float b, float w) { return (1.0f - w) * a + w * b; });
}

/* x1 = (1-α)·x1 + α·x2 (原地) */
inline void lerpInPlace(Tensor &x1, const Tensor &x2, float alpha)
{
    lerpTo(x1, x1, x2, alpha);
}

/* out = a (覆盖写, 便于把视图搬进连续缓冲而不额外分配) */
inline void copyTo(Tensor &out, const Tensor &a)
{
    detail::requireCpuWritable(out, "出参");
    const Tensor A = detail::broadcastOperand(a, out.shape(), "a");
    float *o = out.data();
    const float *pa = A.data();
    const int r = out.rank();
    if (out.numel() == 0) { return; }
    int ids[kMaxRank] = {0};
    for (;;) {
        int64_t oa = 0, oo = 0;
        for (int d = 0; d < r; ++d) {
            oa += (int64_t)ids[d] * A.stride()[d];
            oo += (int64_t)ids[d] * out.stride()[d];
        }
        o[oo] = pa[oa];
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < out.shape()[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_ELEMENTWISE_H
