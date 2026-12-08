#ifndef RL_SHIM_TENSOR_HPP
#define RL_SHIM_TENSOR_HPP
/* ============================================================================
 *  tensor.hpp - 【已知破坏 · 待迁移】2026-12
 *
 *  rlcore 的统一张量是 `RL::Tensor`（rlcore/src/data/tensor.h：零拷贝视图 +
 *  Device 维度 + 按行主序的拷贝语义）。旧的 v1 值语义张量（tensor_v1.hpp，
 *  含 MM 内核与 codec）已按要求**弃用** —— 它与新 `RL::Tensor` 同名同签名，
 *  两者共存会让 chess.exe 里出现两份 `RL::Tensor` 定义（ODR 冲突），所以不能保留。
 *
 *  因此本工程（chinesechess）的 `rl/` 层目前**编译不过**：这里 86 处 `Tensor_`
 *  与全部调用点都要换成新 API（`RL::Tensor` + `view/contiguous/to(Device)`），
 *  属于下一步的 chess 侧重接工作（用户口径：先不管其他 chess 工程，专注 rlcore）。
 *
 *  在那之前，本 shim 指向新张量的头文件，让失败是"API 不存在"这种明确错误，
 *  而不是"头文件找不到"。
 * ============================================================================ */
#include "data/tensor.h"

#endif  // RL_SHIM_TENSOR_HPP
