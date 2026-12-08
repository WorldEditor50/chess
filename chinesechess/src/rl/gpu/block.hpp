#ifndef RL_GPU_SHIM_BLOCK_HPP
#define RL_GPU_SHIM_BLOCK_HPP
/* 兼容 shim (2026-12 T3): 实现已迁到 rlcore/src/backends/gpu/block.hpp */
#include "backends/gpu/block.hpp"

namespace RL {
namespace gpu = ::rlcore::gpu;
/* ocl 别名不需要: chinesechess 侧没有 ocl:: 调用点; 要用请直接 include opencl_dyn.hpp */
}  // namespace RL

#endif  // RL_GPU_SHIM_BLOCK_HPP
