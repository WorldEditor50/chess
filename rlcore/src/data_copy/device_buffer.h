/*
 * ============================================================================
 *  rlcore/data_copy/device_buffer.h - 设备缓冲 + 主机<->设备拷贝 (T3)
 * ============================================================================
 *
 *  设计 (见 rlcore/docs/tensor_design_2026_12.md §4.1 / T3):
 *    * Tensor 的设备维度只需要四件事: 分配、释放、上传、回读;
 *    * 后端用 rlcore 自己的 OpenCL 运行期加载层 (`backends/gpu/opencl_dyn.hpp`,
 *      不链接任何 OpenCL SDK; 缺设备时 available()==false, 上层回退 CPU);
 *    * 缓冲句柄以 `void*` 外露, 类型是 cl_mem —— 本头文件**不**引入任何 OpenCL
 *      类型/头文件, 免得把设备依赖漏给上层 (同 backend.hpp 的纪律);
 *    * 只认 `CL_DEVICE_TYPE_GPU` (与 `rlcore::gpu::probe()` 同口径)。
 */
#ifndef RLCORE_DATA_COPY_DEVICE_BUFFER_H
#define RLCORE_DATA_COPY_DEVICE_BUFFER_H

#include <cstddef>
#include <cstdint>

namespace rlcore {
namespace data_copy {

/* 设备是否可用: OpenCL 运行时加载成功 + 枚举到 GPU 设备 + context/queue 建好 */
bool available();

/* 设备名 (不可用时返回 nullptr) */
const char* deviceName();

/* 分配设备缓冲; 失败返回 nullptr, 原因见 lastError() */
void* allocDevice(std::size_t bytes);
void releaseDevice(void* handle);

/* 主机 <-> 设备 (同步拷贝; 成功返回 true) */
bool uploadDevice(void* handle, const void* host, std::size_t bytes);
bool downloadDevice(void* handle, void* host, std::size_t bytes);

const char* lastError();

/* 诊断计数: 当前存活字节 / 峰值字节 / 累计分配次数 (T3 的读数用) */
void stats(std::uint64_t* liveBytes, std::uint64_t* peakBytes, std::uint64_t* allocCount);

}  // namespace data_copy
}  // namespace rlcore

#endif  // RLCORE_DATA_COPY_DEVICE_BUFFER_H
