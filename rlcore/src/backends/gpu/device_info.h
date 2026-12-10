/*
 * ============================================================================
 *  rlcore/backends/gpu/device_info.h - 设备探测的一行读数 (搬自 chinesechess/src/rl/gpudevice.hpp)
 * ============================================================================
 *
 *  为什么框架里要有这么一层 (它和 `RL::gpu::probe()` 是两件事):
 *
 *    * `probe()` 的实现只在 **backend.cpp**, 而那个文件只在 `RLCORE_ENABLE_OPENCL=ON`
 *      时才编进 rlcore。所以任何"要不要用设备"的决定都必须在**没有 OpenCL 的构建**里
 *      也能编译 / 链接 —— 否则一行调用就把整个工程钉死在 OpenCL 构建上。这里用
 *      `#if defined(RLCORE_ENABLE_OPENCL)` 把两套实现收在**同一个 inline 函数**里,
 *      调用方不需要知道构建配置。
 *    * 真正的坑不在"能不能用", 而在**默认值**: 上层原来在没设备时也照样走设备路径,
 *      全靠下游逐次 bail, 于是①没设备的机器上每次学习都白跑一遍探测分支;
 *      ②**有**设备的机器上, 那条路径学的是"全量 softmax + 纯交叉熵"的旧口径,
 *      与 CPU 路径**不是同一个学习问题**, 而面板上看不出来。
 *      所以探测的产物必须**可打印**: `deviceSummary()` 给一行能贴进日志的字符串。
 *
 *  语义约定:
 *    * 探测**进程内缓存一次** (backend 里 `Ctx::tried` 已经做了, data_copy 同理);
 *    * 只认 `CL_DEVICE_TYPE_GPU`; 只有 CPU 型 OpenCL 运行时 ⇒ **没有设备**;
 *    * 失败原因取 `DeviceInfo::error`(静态字符串), 不构造异常、不 throw。
 *
 *  两个"有没有"是**不同**的问题, 不要混用 (这就是这个头文件存在的意义):
 *    * `enumerable()` —— 枚举到 GPU 型设备了吗 (probe 的口径, 与旧 game 侧
 *      `RL::gpu::deviceAvailable()` 同义);
 *    * `usable()` —— 上下文/队列真的建起来了吗 (`data_copy::available()` 的口径)。
 *      枚举到设备但上下文建不起来时, 打印出来的摘要必须把这件事写出来, 而不是
 *      只报"有设备"然后下游静默回退。
 */
#ifndef RLCORE_BACKENDS_GPU_DEVICE_INFO_H
#define RLCORE_BACKENDS_GPU_DEVICE_INFO_H

#include <cstdint>
#include <string>

#include "data_copy/device_buffer.h"

#if defined(RLCORE_ENABLE_OPENCL)
#include "backends/gpu/backend.hpp"
#endif

namespace RL {
namespace gpu {

/* 枚举到 GPU 型 OpenCL 设备了吗。没编 OpenCL ⇒ 恒 false (构建口径, 不是错误)。
   与旧 game 侧 `RL::gpu::deviceAvailable()` 完全同义。 */
inline bool enumerable()
{
#if defined(RLCORE_ENABLE_OPENCL)
    return probe().available;
#else
    return false;
#endif
}

/* 上下文/队列建好了吗 —— 也就是"真的能上传/回读/跑内核"。
   注意它与 enumerable() 可以不一致 (枚举到设备但建上下文失败)。
   `data_copy::available()` 的实现**总是**编译进 rlcore (device_buffer.cpp 不在
   `RLCORE_ENABLE_OPENCL` 的条件列表里), 所以这里不需要按构建宏分叉 —— 分叉了反而
   会在"没开设备后端但运行时有驱动"的机器上给出与实际能力不符的答案。 */
inline bool usable()
{
    return data_copy::available();
}

/* "本构建没编设备后端"的那句原因。单独露出来是为了让闸门能在**开了 OpenCL 的构建**里
   也核对这句文案 (否则那条分支在本机永远走不到, 改坏了没人发现)。 */
inline const char *notCompiledReason()
{
    return "本构建未启用 RLCORE_ENABLE_OPENCL (纯 CPU 构建)";
}

/* 没有设备时的统一文案: "无: <原因>"。同样单独露出来供闸门核对。 */
inline const char *noDevicePrefix()
{
    return "无: ";
}

/* 一行可打印的设备摘要 —— 面板与训练日志都用它, 避免两处各写一份格式化。
   有设备: "有: NVIDIA GeForce RTX 4060 [OpenCL 3.0 CUDA, 24 CU, 8188 MB]"
   没设备: "无: <原因>"
   枚举到但上下文不可用时在后缀里补 " (上下文不可用: <原因>)" —— 否则日志上看不出
   "有设备却仍在跑 CPU" 这件事。 */
inline std::string deviceSummary()
{
#if defined(RLCORE_ENABLE_OPENCL)
    const DeviceInfo &d = probe();
    if (!d.available) {
        return std::string(noDevicePrefix()) +
               (d.error != nullptr ? d.error : "未探测到 GPU 型 OpenCL 设备");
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
    if (!data_copy::available()) {
        const char *why = data_copy::lastError();
        s += std::string(" (上下文不可用: ") + (why != nullptr ? why : "未知原因") + ")";
    }
    return s;
#else
    return std::string(noDevicePrefix()) + notCompiledReason();
#endif
}

}  // namespace gpu
}  // namespace RL

#endif  // RLCORE_BACKENDS_GPU_DEVICE_INFO_H
