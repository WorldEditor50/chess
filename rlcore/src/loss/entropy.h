/*
 * ============================================================================
 *  rlcore/loss/entropy.h - 熵奖励项 (PPO 的探索项)
 * ============================================================================
 *
 *      L = −β · H̄ ,   H̄ = 逐行香农熵的平均值
 *      H_row = −Σ_k q_k·ln q_k ,  q_k = p_k / S ,  S = Σ_k p_k (只算 p_k > 0)
 *
 *  口径与 `chinesechess/src/rl/diag.h:81` 的 `entropy` **逐项一致**:
 *  先按行内和归一 (所以"没归一化的打分"也能算), 只累加正项, double 累加。
 *  行内和 <= 0 时该行熵记 0 (不是 NaN: "没访问" ≠ "均匀访问")。
 *
 *  对 p 的梯度 (逐行, 归一化之后):
 *      H = ln S − (1/S)·T ,   T = Σ_k p_k·ln p_k
 *      ∂H/∂p_i = (T − S·ln p_i) / S²        (p_i > 0)
 *              = 0                          (p_i <= 0: 该项对 H 的贡献是 0)
 *      dL/dp_i = −β · (1/rows) · ∂H/∂p_i
 *  p_i <= 0 处取 0 是"该项恒不贡献"的延伸 (ln 0 = −∞ 的极限不进梯度);
 *  有限差分闸门因此只在**严格正**的概率上对拍 (测 example 里 p 都在 0.01 以上)。
 *
 *  有 mask 时先把非法位清零再算熵 —— 这样"扰动被掩掉的 p_i"不会改变值,
 *  与"梯度严格 0"自洽 (否则值变、梯度却是 0, 差分闸门当场红)。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_ENTROPY_H
#define RLCORE_LOSS_ENTROPY_H

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "data/tensor.h"
#include "loss/loss.h"
#include "loss/reduction.h"

namespace RL {
namespace loss {

class EntropyBonus : public iLoss
{
public:
    explicit EntropyBonus(float beta = 1.0f, Reduction r = Reduction::Mean)
        : m_beta(beta), reduction(r) {}

    const char *name() const override { return "EntropyBonus"; }
    float beta() const { return m_beta; }
    /* [C6] 归约标签：默认 Mean（按行平均 = 改动前口径）；Sum 时返回批内总熵 */
    Reduction reduction = Reduction::Mean;

    /* 逐行熵**之和** (nats) —— [C6] 归约标签的 Sum 口径直接用它 */
    double sumEntropy(const Tensor &pred, const Tensor *mask = nullptr) const
    {
        detail::requireLossTensor(pred, "pred");
        const Tensor p = detail::contiguousOf(pred);
        Tensor mc;
        const Tensor *m = nullptr;
        if (mask != nullptr) {
            detail::requireLossTensor(*mask, "mask");
            if (mask->numel() != p.numel()) {
                throw std::invalid_argument("RL::loss::EntropyBonus: mask 元素数必须与 pred 相同");
            }
            mc = detail::contiguousOf(*mask);
            m = &mc;
        }
        const int64_t width = detail::lastDimOf(p);
        const int64_t rows = detail::rowsOf(p);
        if (width <= 0 || rows <= 0) { return 0.0; }
        const float *pp = p.data();
        double total = 0.0;
        for (int64_t b = 0; b < rows; ++b) {
            const int64_t off = b * width;
            double s = 0.0;
            for (int64_t i = 0; i < width; ++i) {
                if (!detail::maskOn(m, off + i)) { continue; }
                if (pp[off + i] > 0.0f) { s += (double)pp[off + i]; }
            }
            if (s <= 0.0) { continue; }
            double h = 0.0;
            for (int64_t i = 0; i < width; ++i) {
                if (!detail::maskOn(m, off + i)) { continue; }
                if (!(pp[off + i] > 0.0f)) { continue; }
                const double q = (double)pp[off + i] / s;
                h -= q * std::log(q);
            }
            total += h;
        }
        return total;
    }

    /* 逐行熵的平均 (nats); 与 diag.h::entropy 同口径（Mean 归约的读数） */
    double meanEntropy(const Tensor &pred, const Tensor *mask = nullptr) const
    {
        const int64_t rows = detail::rowsOf(pred);
        if (rows <= 0) { return 0.0; }
        return sumEntropy(pred, mask) / (double)rows;
    }

    float value(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        (void)target;   /* 熵不涉及目标分布; 参数保留是为了满足 iLoss 契约 */
        if (reduction == Reduction::Sum) { return (float)(-m_beta * sumEntropy(pred, mask)); }
        return (float)(-m_beta * meanEntropy(pred, mask));
    }

    Tensor grad(const Tensor &pred, const Tensor &target,
                const Tensor *mask = nullptr) const override
    {
        (void)target;
        detail::requireLossTensor(pred, "pred");
        const Tensor p = detail::contiguousOf(pred);
        Tensor mc;
        const Tensor *m = nullptr;
        if (mask != nullptr) {
            detail::requireLossTensor(*mask, "mask");
            if (mask->numel() != p.numel()) {
                throw std::invalid_argument("RL::loss::EntropyBonus::grad: mask 元素数必须与 pred 相同");
            }
            mc = detail::contiguousOf(*mask);
            m = &mc;
        }
        Tensor d(p.shape());
        const int64_t width = detail::lastDimOf(p);
        const int64_t rows = detail::rowsOf(p);
        float *dp = d.data();
        const float *pp = p.data();
        const int64_t n = d.numel();
        for (int64_t i = 0; i < n; ++i) { dp[i] = 0.0f; }
        if (width <= 0 || rows <= 0) { return d; }
        /* [C6] 归约: Mean 时 scale = −β/rows（与改动前逐位相同）；Sum 时 scale = −β */
        const double scale = (reduction == Reduction::Sum)
                                 ? -(double)m_beta
                                 : -(double)m_beta / (double)rows;
        for (int64_t b = 0; b < rows; ++b) {
            const int64_t off = b * width;
            double s = 0.0;
            double t = 0.0;
            for (int64_t i = 0; i < width; ++i) {
                if (!detail::maskOn(m, off + i) || !(pp[off + i] > 0.0f)) { continue; }
                const double v = (double)pp[off + i];
                s += v;
                t += v * std::log(v);
            }
            if (s <= 0.0) { continue; }
            const double s2 = s * s;
            for (int64_t i = 0; i < width; ++i) {
                const int64_t idx = off + i;
                if (!detail::maskOn(m, idx) || !(pp[idx] > 0.0f)) {
                    dp[idx] = 0.0f;
                    continue;
                }
                const double dH = (t - s * std::log((double)pp[idx])) / s2;
                dp[idx] = (float)(scale * dH);
            }
        }
        return d;
    }

private:
    float m_beta;
};

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_ENTROPY_H
