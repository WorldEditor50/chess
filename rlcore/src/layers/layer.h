/*
 * ============================================================================
 *  rlcore/layers/layer.h - 组件类的统一接口 (rule 9 的 "一个实现 = 一个类")
 * ============================================================================
 *
 *  契约 (与 rlcore/docs/architecture.md §3 一致):
 *    * `forward(x) -> y` 返回**新张量** (值语义, 便于组装与测试; 热路径的免拷贝
 *      in-place 形态留到接线时再加 —— 现在先把语义与梯度做对);
 *    * `backward(dY) -> dX` 做两件事: 返回 dL/dX, 并把参数梯度**累加**到内部
 *      (所以一次训练步内要先 `zeroGrad()`);
 *    * `params()/grads()` 暴露可训练张量, 供优化器与**有限差分闸门**使用;
 *    * 一次 forward 之后才能 backward (中间量缓存在对象里, 与 v1/iLayer 同口径);
 *    * 只做 CPU / F32; 设备张量请先 to(CPU)。
 */
#ifndef RLCORE_LAYERS_LAYER_H
#define RLCORE_LAYERS_LAYER_H

#include <cstdint>
#include <string>
#include <vector>

#include "data/tensor.h"

namespace RL {
namespace layers {

class iLayer
{
public:
    virtual ~iLayer() = default;

    /* 组件名 (日志/报错用) */
    virtual const char *name() const = 0;
    /* 可训练参数个数 (0 = 无参数层, 如 RoPE/激活) */
    virtual int64_t paramCount() const = 0;

    virtual Tensor forward(const Tensor &x) = 0;
    virtual Tensor backward(const Tensor &dY) = 0;

    /* 参数与它们的梯度 (顺序一致); 供优化器 / 有限差分闸门用 */
    virtual std::vector<Tensor *> params() = 0;
    virtual const std::vector<Tensor *> &grads() const = 0;
    virtual void zeroGrad() = 0;
};

namespace detail {

/* 组件内部统一的输入检查: CPU / F32 / 指定秩 */
inline void requireInput(const Tensor &t, int rank, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::layers::") + what + ": 空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::layers::") + what + ": 设备张量先 to(Device::CPU)");
    }
    if (t.rank() != rank) {
        throw std::invalid_argument(std::string("RL::layers::") + what + ": 期望 " +
                                    std::to_string(rank) + " 维, 实得 " + std::to_string(t.rank()));
    }
}

/* 不限制秩的检查 (逐元素层: 激活 / 门控向量等) */
inline void requireAnyRank(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::layers::") + what + ": 空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::layers::") + what + ": 设备张量先 to(Device::CPU)");
    }
}

/* 把参数梯度表与参数表一一对应地攒起来 (构造期调用一次) */
inline void bindGrads(const std::vector<Tensor *> &params, std::vector<Tensor> &gradStore,
                      std::vector<Tensor *> &gradRefs)
{
    gradStore.reserve(params.size());
    gradRefs.clear();
    for (std::size_t i = 0; i < params.size(); ++i) {
        gradStore.emplace_back(params[i]->shape(), params[i]->dtype(), params[i]->device());
        gradStore.back().fill(0.0f);
    }
    for (std::size_t i = 0; i < gradStore.size(); ++i) { gradRefs.push_back(&gradStore[i]); }
}

}  // namespace detail
}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_LAYER_H
