/*
 * ============================================================================
 *  rlcore/loss/softmax_cross_entropy.h - softmax(logits) 上的交叉熵 (复合版)
 * ============================================================================
 *
 *      L = −Σ_i m_i · t_i · ln(max(π_i, floor)) ,   π = masked_softmax(logits)
 *      dL/dlogits_i = π_i · Σt − t_i        (合法列)
 *                   = 0                    (非法列, **精确的 0**)
 *
 *  ⚠ **稀疏目标 (Σt < 1) 时梯度不是 p − t**, 而是 p·Σt − t。其来源是
 *  "dL/dπ = −t/π 复合 softmax 的雅可比转置":
 *      (Jᵀ·g)_i = π_i·(g_i − Σ_k π_k·g_k),  g_k = −t_k/π_k
 *              = −t_i + π_i·Σ_k t_k
 *  `rlcore/src/backends/gpu/backend.hpp:241` 的 `ce_logit_grad` 注释是同一结论
 *  (设备侧就是这么实现的), 生产侧 `CrossEntropy::df` 给的是 −t/p (那一站),
 *  由最后一层的 softmax 反向复合出 p·Σt − t。
 *
 *  概率一律**逐行**算: 分布轴 = 最后一维 (与 `linalg::softmaxTo` /
 *  `linalg::maskedSoftmaxTo` 同口径 —— 直接转调它们, 不在这里重写一行数值代码)。
 *  mask 给出时按 masked softmax 口径: 只在合法列归一, 非法列 π 严格 0。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_SOFTMAX_CROSS_ENTROPY_H
#define RLCORE_LOSS_SOFTMAX_CROSS_ENTROPY_H

#include <cstring>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "linalg/masked.h"
#include "linalg/softmax.h"
#include "loss/cross_entropy.h"
#include "loss/loss.h"

namespace RL {
namespace loss {

class SoftmaxCrossEntropy : public CrossEntropy
{
public:
    /* [C6] 归约标签沿用父类的成员（默认 Sum = 改动前口径） */
    explicit SoftmaxCrossEntropy(float floor = detail::kCeFloor, Reduction r = Reduction::Sum)
        : CrossEntropy(floor, r) {}

    const char *name() const override { return "SoftmaxCrossEntropy"; }

    /* π = softmax(logits) 逐行; 有 mask 时走 linalg::maskedSoftmaxTo */
    Tensor probabilities(const Tensor &logits, const Tensor *mask = nullptr) const
    {
        detail::requireLossTensor(logits, "logits");
        const Tensor z = detail::contiguousOf(logits);
        Tensor out(z.shape());
        const int64_t width = detail::lastDimOf(z);
        const int64_t rows = detail::rowsOf(z);
        if (width <= 0 || rows <= 0) { return out; }

        Tensor mc;
        if (mask != nullptr) {
            detail::requireLossTensor(*mask, "mask");
            if (mask->numel() != z.numel()) {
                throw std::invalid_argument(
                    "RL::loss::SoftmaxCrossEntropy: mask 元素数必须与 logits 相同");
            }
            mc = detail::contiguousOf(*mask);
        }
        for (int64_t b = 0; b < rows; ++b) {
            const int64_t off = b * width;
            Tensor row = Tensor::fromHost(out.data() + off, Shape{(int)width});
            if (mask != nullptr) {
                const Tensor zrow = Tensor::fromHost(const_cast<float *>(z.data()) + off,
                                                     Shape{(int)width});
                const Tensor mrow = Tensor::fromHost(const_cast<float *>(mc.data()) + off,
                                                    Shape{(int)width});
                RL::linalg::maskedSoftmaxTo(row, zrow, mrow);
            } else {
                std::memcpy(row.data(), z.data() + off, (std::size_t)width * sizeof(float));
                RL::linalg::softmaxTo(row);
            }
        }
        return out;
    }

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        const Tensor pi = probabilities(pred, mask);
        const double s = sumValue(pi, target, mask);
        return (float)(s / reductionDivisor(reduction, detail::rowsOf(pi)));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        detail::requireLossInputs(pred, target, mask, "SoftmaxCrossEntropy::grad");
        const Tensor pi = probabilities(pred, mask);
        const Tensor t = detail::contiguousOf(target);
        Tensor d(pi.shape());
        const int64_t width = detail::lastDimOf(pi);
        const int64_t rows = detail::rowsOf(pi);
        const float *pp = pi.data();
        const float *tp = t.data();
        float *dp = d.data();
        /* [C6] 归约: Sum 时 norm = 1.0f（与原实现逐位相同），Mean 时 1/rows */
        const float norm = (float)(1.0 / reductionDivisor(reduction, rows));
        for (int64_t b = 0; b < rows; ++b) {
            const int64_t off = b * width;
            /* Σt 按**整行**累加 (与设备侧 row_sum 的口径一致: 全列都算, 含掩掉的位置) */
            double sumT = 0.0;
            for (int64_t i = 0; i < width; ++i) { sumT += (double)tp[off + i]; }
            const float st = (float)sumT;
            for (int64_t i = 0; i < width; ++i) {
                const int64_t idx = off + i;
                if (!detail::maskOn(mask, idx)) {
                    dp[idx] = 0.0f;   /* 非法列: 梯度严格 0 */
                    continue;
                }
                dp[idx] = (pp[idx] * st - tp[idx]) * norm;
            }
        }
        return d;
    }
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_SOFTMAX_CROSS_ENTROPY_H
