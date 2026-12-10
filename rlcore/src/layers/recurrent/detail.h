/*
 * ============================================================================
 *  rlcore/layers/recurrent/detail.h - 循环单元共用的小工具（GRU / LSTM 共用）
 * ============================================================================
 *
 *  为什么单独一个头：`lstm.h` 若直接 include `gru.h` 只是为了拿几个两行的循环
 *  工具，就把"LSTM 依赖 GRU"这条假依赖刻进了目录结构（规则 9 的可预期性）。
 *  这里只放 **逐元素的碎活**，不含任何递推逻辑。
 *
 *  ⚠ 两个名字族别混：
 *    * `*To`（在 `linalg` 里）是**累加语义**：`out += a op b`；
 *    * `*Into`（这里）是**赋值语义**：`out = a op b`。
 *  把 `mulTo(out, a, b)` 当赋值用会多叠一项 —— 本轮在 `h=(1−z)⊙n+z⊙h_prev` 上真的
 *  踩到过（H=1 的探针全绿、H>1 立刻错），详见 `architecture.md` §6.0。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_RECURRENT_DETAIL_H
#define RLCORE_LAYERS_RECURRENT_DETAIL_H

#include <cmath>
#include <stdexcept>
#include <string>

#include "data/tensor.h"

namespace RL {
namespace layers {
namespace recurrent_detail {

/* z (B,H) += b (H)：逐行加同一个偏置向量。
   同秩广播要先造 (1,H) 视图再 broadcastTo，每步都建视图反而更绕，所以直接写循环。 */
inline void addRowBias(Tensor &z, const Tensor &b)
{
    const int B = (int)z.shape()[0];
    const int H = (int)z.shape()[1];
    float *zp = z.data();
    const float *bp = b.data();
    for (int i = 0; i < B; ++i) {
        float *row = zp + (std::size_t)i * (std::size_t)H;
        for (int j = 0; j < H; ++j) { row[j] += bp[j]; }
    }
}

/* db (H) += Σ_rows d (B,H) */
inline void addColSum(Tensor &db, const Tensor &d)
{
    const int B = (int)d.shape()[0];
    const int H = (int)d.shape()[1];
    const float *dp = d.data();
    float *bp = db.data();
    for (int i = 0; i < B; ++i) {
        const float *row = dp + (std::size_t)i * (std::size_t)H;
        for (int j = 0; j < H; ++j) { bp[j] += row[j]; }
    }
}

/* 全 1 / 全 v 的 (B,H) 缓冲 */
inline Tensor filled(int B, int H, float v)
{
    Tensor t = Tensor::zeros(Shape{B, H});
    t.fill(v);
    return t;
}

inline void requireAssignable(const Tensor &out, const Tensor &a, const char *what)
{
    if (!out.valid() || !out.isContiguous()) {
        throw std::logic_error(std::string("RL::layers::recurrent_detail::") + what +
                               ": 出参必须是连续张量");
    }
    if (out.numel() != a.numel()) {
        throw std::invalid_argument(std::string("RL::layers::recurrent_detail::") + what +
                                    ": 元素数不符");
    }
}

/* out = a ⊙ b（out 与 a/b 是同一缓冲时按同一元素读写，安全） */
inline void mulInto(Tensor &out, const Tensor &a, const Tensor &b)
{
    requireAssignable(out, a, "mulInto");
    requireAssignable(out, b, "mulInto");
    float *op = out.data();
    const float *ap = a.data();
    const float *bp = b.data();
    const int64_t n = out.numel();
    for (int64_t i = 0; i < n; ++i) { op[i] = ap[i] * bp[i]; }
}

/* out = a − b */
inline void subInto(Tensor &out, const Tensor &a, const Tensor &b)
{
    requireAssignable(out, a, "subInto");
    requireAssignable(out, b, "subInto");
    float *op = out.data();
    const float *ap = a.data();
    const float *bp = b.data();
    const int64_t n = out.numel();
    for (int64_t i = 0; i < n; ++i) { op[i] = ap[i] - bp[i]; }
}

/* out += in（逐元素、同形） */
inline void accumulateInto(Tensor &out, const Tensor &in)
{
    requireAssignable(out, in, "accumulateInto");
    float *op = out.data();
    const float *ip = in.data();
    const int64_t n = out.numel();
    for (int64_t i = 0; i < n; ++i) { op[i] += ip[i]; }
}

}  // namespace recurrent_detail
}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_RECURRENT_DETAIL_H
