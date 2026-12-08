#ifndef RL_GPU_DEVICE_HPP
#define RL_GPU_DEVICE_HPP

#include <cstdint>
#include <string>

#if defined(CHESS_ENABLE_OPENCL)
#include "rl/gpu/backend.hpp"
#endif

/*
   ================================================================
   [2026-11 Q6] GPU 设备探测: 有设备才走设备路径, 没有就走 CPU
   ================================================================
   为什么需要这一层 (它与 `RL::gpu::probe()` 是两件事):

     * `probe()` 在 **backend.cpp** 里, 而那个文件**只在 `CHESS_ENABLE_OPENCL=ON`
       时被编进 RL_CORE** (见 CMakeLists 第 86-96 行)。所以任何"我要不要用设备"
       的决定都必须能在**没有 OpenCL 的构建**里编译 —— 否则一行调用就把整个工程
       钉死在 OpenCL 构建上。这里用 `#if defined(CHESS_ENABLE_OPENCL)` 把两套
       实现放在**同一个 inline 函数**里, 调用方不需要知道构建配置。

     * 本轮真正的问题不在"能不能用", 而在**默认值**: 原来
       `PPOMCTSAgent` 构造函数在 `CHESS_GPU_TRAIN` 未设时**无条件**
       `enableGpuLearning(true)`, 全靠 `learnFromReplayGpu` 内部逐次 bail
       (`:rel: "设备不可用"`)。后果有两个, 而且都不报错:
       ① 没有设备的机器上, 每一次学习都要白跑一遍探测分支;
       ② **有**设备的机器上, 那一步学的是"全量 8100 softmax + 纯交叉熵"的老口径
          (设备路径不读 legalIdx / oldProb, 见 Q5) —— 与 CPU 路径**不是同一个
          学习问题**, 而面板上看不出来。
       所以探测的产物必须**可打印**: `deviceSummary()` 给一行能贴进日志的字符串。

   语义约定 (与 `gpu::probe()` 一致):
     * 探测**进程内缓存一次** (backend 里 `Ctx::tried` 已经做了);
     * 只认 `CL_DEVICE_TYPE_GPU`; 只有 CPU 型 OpenCL 运行时 = **没有设备**
       (本工程的"设备路径"专指可承载 GEMM 链的 GPU, 见 backend.cpp 的 init_ctx);
     * 失败原因取 `DeviceInfo::error`(静态字符串), 不构造异常、不 throw。
   ================================================================ */

namespace rlcore {
namespace gpu {

/* 有没有可用的 GPU 型 OpenCL 设备。没编 OpenCL ⇒ 恒 false (不是错误, 是构建口径)。 */
inline bool deviceAvailable()
{
#if defined(CHESS_ENABLE_OPENCL)
    return probe().available;
#else
    return false;
#endif
}

/* 一行可打印的设备摘要 —— 面板与训练日志都用它, 避免两处各写一份格式化。
   有设备: "有: NVIDIA GeForce RTX 4060 [OpenCL 3.0 CUDA, 24 CU, 8188 MB]"
   没设备: "无: <原因>"                                                          */
inline std::string deviceSummary()
{
#if defined(CHESS_ENABLE_OPENCL)
    const DeviceInfo &d = probe();
    if (!d.available) {
        return std::string("无: ") + (d.error != nullptr ? d.error : "未探测到 GPU 型 OpenCL 设备");
    }
    std::string s = "有: ";
    s += d.name.empty() ? "(未命名设备)" : d.name;
    s += " [";
    s += d.version.empty() ? "?" : d.version;
    s += ", " + std::to_string(d.compute_units) + " CU";
    if (d.global_mem > 0) {
        s += ", " + std::to_string(d.global_mem / (std::uint64_t)(1024 * 1024)) + " MB";
    }
    s += "]";
    return s;
#else
    return "无: 本构建未启用 CHESS_ENABLE_OPENCL (纯 CPU 构建)";
#endif
}

} // namespace gpu
} // namespace rlcore

#endif // RL_GPU_DEVICE_HPP
