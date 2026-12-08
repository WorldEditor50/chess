/*
 * ============================================================================
 *  rlcore/data_copy/device_buffer.cpp - 设备缓冲实现 (OpenCL 运行期加载)
 * ============================================================================
 *
 *  只依赖 rlcore 自己的后端加载层 (`rlcore/ocl`, 见 backends/gpu/opencl_dyn.hpp):
 *  启动时 dlopen/LoadLibrary OpenCL.dll, 取 20 个函数指针; 缺设备不崩、只是
 *  available()==false, 调用方回退 CPU (与 gpu/backend.cpp 同一条纪律)。
 *
 *  线程模型: 与仓库其余 RL 路径一致 —— **单线程使用**; 统计计数用一把小锁保护,
 *  但 context/queue 不做多线程保护。
 */
#include "data_copy/device_buffer.h"

#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "backends/gpu/opencl_dyn.hpp"

namespace rlcore {
namespace data_copy {

namespace {

struct Runtime {
    bool tried = false;
    bool ok = false;
    ocl::cl_platform_id platform = nullptr;
    ocl::cl_device_id device = nullptr;
    ocl::cl_context ctx = nullptr;
    ocl::cl_command_queue queue = nullptr;
    std::string name;
    std::string error;
};

Runtime &runtime()
{
    static Runtime rt;
    return rt;
}

const char *setError(const std::string &msg)
{
    runtime().error = msg;
    return runtime().error.c_str();
}

std::mutex &statsMutex()
{
    static std::mutex m;
    return m;
}

std::unordered_map<void *, std::size_t> &liveBuffers()
{
    static std::unordered_map<void *, std::size_t> m;
    return m;
}

std::uint64_t &liveBytesRef() { static std::uint64_t v = 0; return v; }
std::uint64_t &peakBytesRef() { static std::uint64_t v = 0; return v; }
std::uint64_t &allocCountRef() { static std::uint64_t v = 0; return v; }

std::string deviceInfoString(ocl::cl_device_id dev)
{
    char buf[256] = {0};
    const ocl::Api &a = ocl::api();
    if (a.GetDeviceInfo != nullptr) {
        std::size_t got = 0;
        if (a.GetDeviceInfo(dev, ocl::CL_DEVICE_NAME, sizeof(buf), buf, &got) == ocl::CL_SUCCESS) {
            return std::string(buf);
        }
    }
    return std::string("<unknown>");
}

bool init()
{
    Runtime &rt = runtime();
    if (rt.tried) { return rt.ok; }
    rt.tried = true;

    const ocl::Api &a = ocl::api();
    if (!a.ok()) {
        rt.error = "OpenCL 运行时不可用 (OpenCL.dll/libOpenCL.so 加载失败)";
        return false;
    }

    ocl::cl_platform_id platforms[8] = {nullptr};
    ocl::cl_uint nplat = 0;
    if (a.GetPlatformIDs(8, platforms, &nplat) != ocl::CL_SUCCESS || nplat == 0) {
        rt.error = "没有 OpenCL 平台";
        return false;
    }

    for (ocl::cl_uint i = 0; i < nplat; ++i) {
        ocl::cl_device_id devs[8] = {nullptr};
        ocl::cl_uint ndev = 0;
        if (a.GetDeviceIDs(platforms[i], ocl::CL_DEVICE_TYPE_GPU, 8, devs, &ndev) !=
            ocl::CL_SUCCESS || ndev == 0) {
            continue;
        }
        rt.platform = platforms[i];
        rt.device = devs[0];
        break;
    }
    if (rt.device == nullptr) {
        rt.error = "没有 GPU 类型的 OpenCL 设备 (只有 CPU 类型运行时也算没有设备)";
        return false;
    }

    const ocl::cl_context_properties props[3] = {ocl::CL_CONTEXT_PLATFORM,
                                                (ocl::cl_context_properties)(std::uintptr_t)rt.platform,
                                                0};
    ocl::cl_int err = ocl::CL_SUCCESS;
    rt.ctx = a.CreateContext(props, 1, &rt.device, nullptr, nullptr, &err);
    if (rt.ctx == nullptr || err != ocl::CL_SUCCESS) {
        rt.error = std::string("clCreateContext 失败: ") + ocl::error_name(err);
        return false;
    }
    rt.queue = a.CreateCommandQueue(rt.ctx, rt.device, 0, &err);
    if (rt.queue == nullptr || err != ocl::CL_SUCCESS) {
        rt.error = std::string("clCreateCommandQueue 失败: ") + ocl::error_name(err);
        return false;
    }

    rt.name = deviceInfoString(rt.device);
    rt.ok = true;
    return true;
}

}  // namespace

bool available() { return init(); }

const char *deviceName() { return init() ? runtime().name.c_str() : nullptr; }

const char *lastError() { return runtime().error.empty() ? nullptr : runtime().error.c_str(); }

void *allocDevice(std::size_t bytes)
{
    if (!init()) { return nullptr; }
    if (bytes == 0) { bytes = 1; }   /* OpenCL 不接受 0 字节缓冲 */
    const ocl::Api &a = ocl::api();
    ocl::cl_int err = ocl::CL_SUCCESS;
    ocl::cl_mem buf = a.CreateBuffer(runtime().ctx, ocl::CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (buf == nullptr || err != ocl::CL_SUCCESS) {
        setError(std::string("clCreateBuffer 失败: ") + ocl::error_name(err));
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(statsMutex());
        liveBuffers()[buf] = bytes;
        liveBytesRef() += bytes;
        if (liveBytesRef() > peakBytesRef()) { peakBytesRef() = liveBytesRef(); }
        allocCountRef() += 1;
    }
    return buf;
}

void releaseDevice(void *handle)
{
    if (handle == nullptr) { return; }
    if (!init()) { return; }
    {
        std::lock_guard<std::mutex> lock(statsMutex());
        auto it = liveBuffers().find(handle);
        if (it != liveBuffers().end()) {
            liveBytesRef() -= it->second;
            liveBuffers().erase(it);
        }
    }
    ocl::api().ReleaseMemObject((ocl::cl_mem)handle);
}

bool uploadDevice(void *handle, const void *host, std::size_t bytes)
{
    if (handle == nullptr || host == nullptr) {
        setError("uploadDevice: 句柄或主机指针为空");
        return false;
    }
    if (!init()) { return false; }
    const ocl::cl_int err = ocl::api().EnqueueWriteBuffer(
        runtime().queue, (ocl::cl_mem)handle, ocl::CL_TRUE, 0, bytes, host, 0, nullptr, nullptr);
    if (err != ocl::CL_SUCCESS) {
        setError(std::string("clEnqueueWriteBuffer 失败: ") + ocl::error_name(err));
        return false;
    }
    return true;
}

bool downloadDevice(void *handle, void *host, std::size_t bytes)
{
    if (handle == nullptr || host == nullptr) {
        setError("downloadDevice: 句柄或主机指针为空");
        return false;
    }
    if (!init()) { return false; }
    const ocl::cl_int err = ocl::api().EnqueueReadBuffer(
        runtime().queue, (ocl::cl_mem)handle, ocl::CL_TRUE, 0, bytes, host, 0, nullptr, nullptr);
    if (err != ocl::CL_SUCCESS) {
        setError(std::string("clEnqueueReadBuffer 失败: ") + ocl::error_name(err));
        return false;
    }
    return true;
}

void stats(std::uint64_t *liveBytes, std::uint64_t *peakBytes, std::uint64_t *allocCount)
{
    std::lock_guard<std::mutex> lock(statsMutex());
    if (liveBytes != nullptr) { *liveBytes = liveBytesRef(); }
    if (peakBytes != nullptr) { *peakBytes = peakBytesRef(); }
    if (allocCount != nullptr) { *allocCount = allocCountRef(); }
}

}  // namespace data_copy
}  // namespace rlcore
