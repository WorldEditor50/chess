/*
 * ============================================================================
 *  rlcore/loss/reduction.h - 损失的归约标签 (台账 C6)
 * ============================================================================
 *
 *  为什么要有它：六个损失在 2026-12 之前**各自定了归约口径**，而且不一致 ——
 *    * `Mse` / `Huber`：按**合法元素数**取均值（掩码外的位置不进分母）；
 *    * `EntropyBonus`：按**行**取均值（一行 = 一个分布）；
 *    * `CrossEntropy` / `SoftmaxCrossEntropy` / `KlDiv`：**批求和**（不除行数）。
 *  这不是 bug —— 它们各自被不同调用点用着（PPO 的策略损失要 sum 才能与"每步一条
 *  样本"的梯度累加口径对上，BC 的 CE 报数要均值才可比）。问题是"哪种归约"**写死在
 *  类里**，于是：①同一个算法里换一个 loss 就悄悄换了归一化；②做 A/B 时把"loss 报数
 *  差 n 倍"误读成"训练动力学变了"。规则 9 的纪律是**变体走显式标签**，这就是那个标签。
 *
 *  契约：
 *    * 每个 loss 类都有 `Reduction reduction` 成员，**默认值 = 该类改动前的口径**
 *      （见上面那张表）⇒ 现有调用点一位不变、逐位不变；
 *    * 归约只改"标量与梯度的缩放"：`Mean` 除以该类的**自然计数**
 *      （逐元素损失 = 合法元素数；分布型损失 = 行数），`Sum` 不除；
 *    * 计数为 0（全被掩掉）时两种口径都返回 0 / 全零梯度（不产生 NaN）。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_REDUCTION_H
#define RLCORE_LOSS_REDUCTION_H

#include <cstdint>

namespace RL {
namespace loss {

enum class Reduction
{
    Mean = 0,   /* 除以自然计数 */
    Sum = 1     /* 不除 */
};

inline const char *reductionName(Reduction r)
{
    return (r == Reduction::Sum) ? "sum" : "mean";
}

/* 值 / 梯度的归一化分母：`Sum` 恒为 1，`Mean` 用传入的自然计数（<=0 时也取 1，
   于是"全被掩掉"退化成 0 而不是 NaN）。调用方保持各自的算术形状
   （`acc / (double)cnt` vs `acc`），所以默认口径逐位不变。 */
inline double reductionDivisor(Reduction r, std::int64_t count)
{
    if (r == Reduction::Sum) { return 1.0; }
    return (count > 0) ? (double)count : 1.0;
}

}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_REDUCTION_H
