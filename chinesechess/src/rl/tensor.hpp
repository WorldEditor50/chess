#ifndef RL_SHIM_TENSOR_HPP
#define RL_SHIM_TENSOR_HPP
/* ============================================================================
 *  tensor.hpp - 兼容 shim (2026-12 T4)
 *  实现已迁到 rlcore/src/data/tensor_v1.hpp（值语义 + MM 内核 + codec 的 v1 张量）,
 *  命名空间仍是 RL（`RL::Tensor` / `RL::Tensor_` / `RL::MM` / `RL::codec`）。
 *
 *  为什么仍叫 v1 且不改命名空间: T2（把内核/codec 移植进新的 rlcore::Tensor）还没做,
 *  现在一次性改名要同时动 86 处类型引用与全部调用点, 违背"默认路径逐位不变";
 *  T2 完成后本 shim 会切到 rlcore::Tensor, 这个文件随后可删。
 * ============================================================================ */
#include "data/tensor_v1.hpp"

#endif  // RL_SHIM_TENSOR_HPP
