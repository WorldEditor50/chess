#ifndef RL_GPU_SHIM_OPENCL_DYN_HPP
#define RL_GPU_SHIM_OPENCL_DYN_HPP
/* 兼容 shim (2026-12 T3): 实现已迁到 rlcore/src/backends/gpu/opencl_dyn.hpp */
#include "backends/gpu/opencl_dyn.hpp"

namespace RL {
namespace gpu = ::rlcore::gpu;
/* ocl 别名不需要: chinesechess 侧没有 ocl:: 调用点; 要用请直接 include opencl_dyn.hpp */
}  // namespace RL

#endif  // RL_GPU_SHIM_OPENCL_DYN_HPP
