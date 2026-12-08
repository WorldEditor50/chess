#ifndef RL_GPU_SHIM_BACKEND_HPP
#define RL_GPU_SHIM_BACKEND_HPP
/* ============================================================================
 *  backend.hpp - 兼容 shim (2026-12 T3)
 *  实现已迁到 rlcore/src/backends/gpu/ (namespace rlcore::gpu / rlcore::ocl);
 *  这里只做转发 + 命名空间别名, 让 chinesechess 侧的 `#include "rl/gpu/backend.hpp"`
 *  与 `RL::gpu::xxx` 调用点原样继续工作 (见 migration_from_srcrl_2026_12.md 的 shim 策略)。
 * ============================================================================ */
#include "backends/gpu/backend.hpp"

namespace RL {
namespace gpu = ::rlcore::gpu;
/* ocl 别名不需要: chinesechess 侧没有 ocl:: 调用点; 要用请直接 include opencl_dyn.hpp */
}  // namespace RL

#endif  // RL_GPU_SHIM_BACKEND_HPP
