/*
 * ============================================================================
 *  rlcore/loss/loss.h - 损失类的接口与公共口径 (值 + 梯度分离)
 * ============================================================================
 *
 *  规则 9: "Loss 必须是类"; 算法类只持有 `iLoss&`。本文件只定接口与**公共口径**,
 *  具体损失各一个头 (cross_entropy / softmax_cross_entropy / mse / huber /
 *  entropy / kl) —— 一个实现 = 一个类, 变体靠新增类而不是在一个函数里堆分支。
 *
 *  契约:
 *    * `value()` 返回**标量** (float), `grad()` 返回与 `pred` **同形**的梯度;
 *      两者**分开**, 因为生产路径通常只要梯度 (PPO 的策略损失根本不回传标量),
 *      对拍路径只要标量 (diag.h 的 double 参考实现);
 *    * `pred`/`target`/`mask` 都必须是 CPU 张量; 非连续会被拷一份 (不影响语义);
 *    * `mask == nullptr` 表示"全开"; 给了 mask 就必须与 pred **同元素数** (短掩码是
 *      静默错的来源, 这里响亮失败 —— 比 bc.h 的"越界按非法"更严, 见 §偏离记录);
 *    * mask 的判据是 `> 0.5f` (与 `linalg::maskedSoftmaxTo` / bc.h 的判据一致);
 *    * 掩掉的位置: **值不贡献、梯度严格 0** (不是"很小")。
 *
 *  精度口径 (对拍基准是 `chinesechess/src/rl/diag.h` 的独立 double 标量实现):
 *    * CE / KL / 熵 的累加用 **double**, 概率下限 1e-12 (与 diag.h 同值);
 *    * `grad()` 对 pred 的解析梯度按**乘法**给 (不经除法复合), 稀疏目标时与
 *      logits 口径的差别见 softmax_cross_entropy.h。
 * ============================================================================
 */
#ifndef RLCORE_LOSS_LOSS_H
#define RLCORE_LOSS_LOSS_H

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "data/tensor.h"

namespace RL {
namespace loss {

/* 一个损失: 标量值 + 对 pred 的梯度 (不管优化器, 不管归约标签) */
class iLoss
{
public:
    virtual ~iLoss() = default;

    virtual const char *name() const = 0;
    /* pred/target 同元素数; mask 可空 */
    virtual float value(const Tensor &pred, const Tensor &target,
                        const Tensor *mask = nullptr) const = 0;
    /* 与 pred 同形 */
    virtual Tensor grad(const Tensor &pred, const Tensor &target,
                        const Tensor *mask = nullptr) const = 0;
};

namespace detail {

constexpr float kCeFloor = 1e-12f;   /* 与 chinesechess diag.h 的 kFloor 同值 */

inline void requireLossTensor(const Tensor &t, const char *what)
{
    if (!t.valid()) {
        throw std::logic_error(std::string("RL::loss: ") + what + " 是空张量");
    }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::loss: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
}

/* pred / target 同元素数; mask 若给出必须同元素数 (短掩码响亮失败) */
inline void requireLossInputs(const Tensor &pred, const Tensor &target, const Tensor *mask,
                              const char *what)
{
    requireLossTensor(pred, "pred");
    requireLossTensor(target, "target");
    if (pred.numel() != target.numel()) {
        throw std::invalid_argument(std::string("RL::loss::") + what + ": pred 与 target 元素数不同 (" +
                                    std::to_string((long long)pred.numel()) + " vs " +
                                    std::to_string((long long)target.numel()) + ")");
    }
    if (mask != nullptr) {
        requireLossTensor(*mask, "mask");
        if (mask->numel() != pred.numel()) {
            throw std::invalid_argument(std::string("RL::loss::") + what +
                                        ": mask 元素数必须与 pred 相同 (掩码短了会让非法位置静默参与更新)");
        }
    }
}

inline Tensor contiguousOf(const Tensor &t) { return t.isContiguous() ? t : t.contiguous(); }

/* 掩码判据: > 0.5f 为开 (与 linalg::maskedSoftmaxTo 同口径); 空 mask = 全开 */
inline bool maskOn(const Tensor *mask, int64_t i)
{
    if (mask == nullptr) { return true; }
    return mask->data()[i] > 0.5f;
}

/* 分布轴 = 最后一维; 行数 = numel / 最后一维 (rank 0 视为 1 个元素) */
inline int64_t lastDimOf(const Tensor &t)
{
    if (t.rank() == 0) { return 1; }
    return (int64_t)t.shape()[t.rank() - 1];
}
inline int64_t rowsOf(const Tensor &t)
{
    const int64_t w = lastDimOf(t);
    return w > 0 ? t.numel() / w : 0;
}

/* 合法 (mask 开) 的元素个数 —— 逐元素损失的"均值"分母; 0 表示没有任何合法元素 */
inline int64_t enabledCount(const Tensor *mask, int64_t n)
{
    if (mask == nullptr) { return n; }
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (mask->data()[i] > 0.5f) { ++c; }
    }
    return c;
}

/* 带掩码的把三个张量都变成连续副本 (mask 空时返回无效张量)
   ⚠ 不可拷贝: maskPtr 指向自身成员, 拷一份会让它悬空。 */
struct Masked
{
    Tensor pred;
    Tensor target;
    Tensor mask;
    const Tensor *maskPtr;

    Masked(const Tensor &p, const Tensor &t, const Tensor *m)
        : pred(contiguousOf(p)), target(contiguousOf(t)), maskPtr(nullptr)
    {
        if (m != nullptr) {
            mask = contiguousOf(*m);
            maskPtr = &mask;
        }
    }
    Masked(const Masked &) = delete;
    Masked &operator=(const Masked &) = delete;
};

}  // namespace detail
}  // namespace loss
}  // namespace RL

#endif  // RLCORE_LOSS_LOSS_H
