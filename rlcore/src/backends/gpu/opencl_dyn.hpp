#ifndef RL_OPENCL_DYN_HPP
#define RL_OPENCL_DYN_HPP
/*
   ============================================================
    [2026-11] OpenCL 的**运行时动态加载层**（不依赖任何 OpenCL SDK/头文件）
   ============================================================
   为什么这样写（而不是照抄 FluidX3D 的 opencl.hpp）:
     * FluidX3D 的封装基于 Khronos 的 C++ 头 (CL/opencl.hpp) + OpenCL.lib —— 本工程
       的构建机（Windows + MSVC + Qt）**默认没有 OpenCL 头文件/导入库**，加依赖会把
       "可选加速器"变成"必须装 SDK"。
     * 本层把 cl.h 里**用得到的那 20 个函数**声明成函数指针，启动时从
       `OpenCL.dll`（Windows）/ `libOpenCL.so`（Linux）里取；Windows 上 OpenCL.dll
       是系统加载器（注册表里登记厂商 ICD），**没有 GPU 也不影响本层加载**，只是
       枚举不到设备 ⇒ 上层返回"不可用"、回退 CPU。
     * 与 FluidX3D 的相同点：设备探测 → Context/Queue → 缓冲 → kernel 的调用序列
       几乎一一对应（见 chinesechess/docs/gpu_opencl_port_feasibility_2026_11.md §1.1），
       所以从它的封装搬到本工程的学习成本很低。
   ============================================================
*/
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace rlcore {
namespace ocl {

// ---- 最小类型集（与 cl.h 的 ABI 一致；只保留本工程用到的） ----
typedef std::int32_t  cl_int;
typedef std::uint32_t cl_uint;
typedef std::uint64_t cl_ulong;
typedef std::uint64_t cl_bitfield;
typedef std::int64_t  cl_context_properties;
typedef void* cl_platform_id;
typedef void* cl_device_id;
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_mem;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_event;

#if defined(_WIN32)
#  define RL_CL_API_CALL __stdcall
#else
#  define RL_CL_API_CALL
#endif

// ---- 常量（只抄用到的；数值与 Khronos 头文件一致） ----
enum : cl_uint {
    CL_DEVICE_TYPE_DEFAULT     = 1u << 0,
    CL_DEVICE_TYPE_CPU         = 1u << 1,
    CL_DEVICE_TYPE_GPU         = 1u << 2,
    CL_DEVICE_TYPE_ACCELERATOR = 1u << 3,
    CL_DEVICE_TYPE_ALL         = 0xFFFFFFFFu,

    CL_DEVICE_TYPE             = 0x1000,
    CL_DEVICE_MAX_COMPUTE_UNITS= 0x1002,
    CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004,
    CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C,
    CL_DEVICE_MAX_MEM_ALLOC_SIZE  = 0x1010,
    CL_DEVICE_GLOBAL_MEM_SIZE     = 0x101F,
    CL_DEVICE_LOCAL_MEM_SIZE      = 0x1023,
    CL_DEVICE_NAME                = 0x102B,
    CL_DEVICE_VENDOR              = 0x102C,
    CL_DEVICE_VERSION             = 0x102F,
    CL_DEVICE_OPENCL_C_VERSION    = 0x103D,

    CL_PLATFORM_PROFILE    = 0x0900,
    CL_PLATFORM_VERSION    = 0x0901,
    CL_PLATFORM_NAME       = 0x0902,
    CL_PLATFORM_VENDOR     = 0x0903,
    CL_PLATFORM_EXTENSIONS = 0x0904,

    CL_CONTEXT_PLATFORM    = 0x1084,
    CL_PROGRAM_BUILD_LOG   = 0x1183,

    CL_MEM_READ_WRITE      = 1u << 0,
    CL_MEM_WRITE_ONLY      = 1u << 2,
    CL_MEM_READ_ONLY       = 1u << 1,
    CL_MEM_COPY_HOST_PTR   = 1u << 5,

    CL_TRUE = 1u,
    CL_FALSE= 0u,

    CL_VALUE_QUEUE_BLOCKING = CL_TRUE
};

enum : cl_int {
    CL_SUCCESS = 0,
    CL_DEVICE_NOT_FOUND = -1,
    CL_BUILD_PROGRAM_FAILURE = -11,
    CL_INVALID_VALUE = -30,
    CL_INVALID_PLATFORM = -32,
    CL_INVALID_DEVICE = -33,
    CL_INVALID_CONTEXT = -34,
    CL_INVALID_COMMAND_QUEUE = -36,
    CL_INVALID_MEM_OBJECT = -38,
    CL_INVALID_PROGRAM = -44,
    CL_INVALID_KERNEL_NAME = -46,
    CL_INVALID_KERNEL = -48,
    CL_INVALID_KERNEL_ARGS = -52,
    CL_INVALID_WORK_GROUP_SIZE = -54,
    CL_INVALID_BUFFER_SIZE = -61,
    CL_OUT_OF_RESOURCES = -5,
    CL_OUT_OF_HOST_MEMORY = -6
};

// ---- 函数指针类型（签名抄自 cl.h） ----
typedef cl_int (RL_CL_API_CALL *PFN_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (RL_CL_API_CALL *PFN_clGetPlatformInfo)(cl_platform_id, cl_uint, std::size_t, void*, std::size_t*);
typedef cl_int (RL_CL_API_CALL *PFN_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (RL_CL_API_CALL *PFN_clGetDeviceInfo)(cl_device_id, cl_uint, std::size_t, void*, std::size_t*);
typedef cl_context (RL_CL_API_CALL *PFN_clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
typedef cl_int (RL_CL_API_CALL *PFN_clReleaseContext)(cl_context);
typedef cl_command_queue (RL_CL_API_CALL *PFN_clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
typedef cl_int (RL_CL_API_CALL *PFN_clReleaseCommandQueue)(cl_command_queue);
typedef cl_mem (RL_CL_API_CALL *PFN_clCreateBuffer)(cl_context, cl_bitfield, std::size_t, void*, cl_int*);
typedef cl_int (RL_CL_API_CALL *PFN_clReleaseMemObject)(cl_mem);
typedef cl_program (RL_CL_API_CALL *PFN_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*);
typedef cl_int (RL_CL_API_CALL *PFN_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (RL_CL_API_CALL *PFN_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, std::size_t, void*, std::size_t*);
typedef cl_int (RL_CL_API_CALL *PFN_clReleaseProgram)(cl_program);
typedef cl_kernel (RL_CL_API_CALL *PFN_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (RL_CL_API_CALL *PFN_clSetKernelArg)(cl_kernel, cl_uint, std::size_t, const void*);
typedef cl_int (RL_CL_API_CALL *PFN_clReleaseKernel)(cl_kernel);
typedef cl_int (RL_CL_API_CALL *PFN_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*, const std::size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (RL_CL_API_CALL *PFN_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, std::size_t, std::size_t, void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (RL_CL_API_CALL *PFN_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, std::size_t, std::size_t, const void*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (RL_CL_API_CALL *PFN_clFinish)(cl_command_queue);

// ---- 加载器本体 ----
struct Api
{
    void* lib = nullptr;
    PFN_clGetPlatformIDs        GetPlatformIDs = nullptr;
    PFN_clGetPlatformInfo       GetPlatformInfo = nullptr;
    PFN_clGetDeviceIDs          GetDeviceIDs = nullptr;
    PFN_clGetDeviceInfo         GetDeviceInfo = nullptr;
    PFN_clCreateContext         CreateContext = nullptr;
    PFN_clReleaseContext        ReleaseContext = nullptr;
    PFN_clCreateCommandQueue    CreateCommandQueue = nullptr;
    PFN_clReleaseCommandQueue   ReleaseCommandQueue = nullptr;
    PFN_clCreateBuffer          CreateBuffer = nullptr;
    PFN_clReleaseMemObject      ReleaseMemObject = nullptr;
    PFN_clCreateProgramWithSource CreateProgramWithSource = nullptr;
    PFN_clBuildProgram          BuildProgram = nullptr;
    PFN_clGetProgramBuildInfo   GetProgramBuildInfo = nullptr;
    PFN_clReleaseProgram        ReleaseProgram = nullptr;
    PFN_clCreateKernel          CreateKernel = nullptr;
    PFN_clSetKernelArg          SetKernelArg = nullptr;
    PFN_clReleaseKernel         ReleaseKernel = nullptr;
    PFN_clEnqueueNDRangeKernel  EnqueueNDRangeKernel = nullptr;
    PFN_clEnqueueReadBuffer     EnqueueReadBuffer = nullptr;
    PFN_clEnqueueWriteBuffer    EnqueueWriteBuffer = nullptr;
    PFN_clFinish                Finish = nullptr;

    inline bool ok() const { return lib != nullptr; }
};

namespace detail {
#if defined(_WIN32)
inline void* open_lib(const char* const* names)
{
    for (const char* const* p = names; *p != nullptr; ++p) {
        HMODULE h = ::LoadLibraryA(*p);
        if (h != nullptr) { return (void*)h; }
    }
    return nullptr;
}
inline void* sym(void* lib, const char* name) { return (void*)::GetProcAddress((HMODULE)lib, name); }
inline void close_lib(void* lib) { if (lib != nullptr) { ::FreeLibrary((HMODULE)lib); } }
#else
inline void* open_lib(const char* const* names)
{
    for (const char* const* p = names; *p != nullptr; ++p) {
        void* h = ::dlopen(*p, RTLD_NOW | RTLD_LOCAL);
        if (h != nullptr) { return h; }
    }
    return nullptr;
}
inline void* sym(void* lib, const char* name) { return ::dlsym(lib, name); }
inline void close_lib(void* lib) { if (lib != nullptr) { ::dlclose(lib); } }
#endif
}  // namespace detail

/* 按需加载一次（函数内 static，C++11 起线程安全）。加载失败时 ok()==false，
   所有上层入口据此返回"不可用"并让调用方回退 CPU —— 不在缺 GPU 的机器上崩。 */
inline Api& api()
{
    static Api a = [] {
        Api r;
        static const char* const kNames[] = {
#if defined(_WIN32)
            "OpenCL.dll",
#elif defined(__APPLE__)
            "/System/Library/Frameworks/OpenCL.framework/OpenCL",
#else
            "libOpenCL.so", "libOpenCL.so.1",
#endif
            nullptr
        };
        r.lib = detail::open_lib(kNames);
        if (r.lib == nullptr) { return r; }
        /* 字段名（去掉 cl 前缀）与符号名分开给：宏里 ## 只能拼出字段，不能拼出
           "clGetPlatformIDs" 这种带 cl 前缀的符号名，所以显式传两个参数。 */
#define RL_OCL_SYM(field, name) r.field = (PFN_##name)detail::sym(r.lib, #name)
        RL_OCL_SYM(GetPlatformIDs, clGetPlatformIDs);
        RL_OCL_SYM(GetPlatformInfo, clGetPlatformInfo);
        RL_OCL_SYM(GetDeviceIDs, clGetDeviceIDs);
        RL_OCL_SYM(GetDeviceInfo, clGetDeviceInfo);
        RL_OCL_SYM(CreateContext, clCreateContext);
        RL_OCL_SYM(ReleaseContext, clReleaseContext);
        RL_OCL_SYM(CreateCommandQueue, clCreateCommandQueue);
        RL_OCL_SYM(ReleaseCommandQueue, clReleaseCommandQueue);
        RL_OCL_SYM(CreateBuffer, clCreateBuffer);
        RL_OCL_SYM(ReleaseMemObject, clReleaseMemObject);
        RL_OCL_SYM(CreateProgramWithSource, clCreateProgramWithSource);
        RL_OCL_SYM(BuildProgram, clBuildProgram);
        RL_OCL_SYM(GetProgramBuildInfo, clGetProgramBuildInfo);
        RL_OCL_SYM(ReleaseProgram, clReleaseProgram);
        RL_OCL_SYM(CreateKernel, clCreateKernel);
        RL_OCL_SYM(SetKernelArg, clSetKernelArg);
        RL_OCL_SYM(ReleaseKernel, clReleaseKernel);
        RL_OCL_SYM(EnqueueNDRangeKernel, clEnqueueNDRangeKernel);
        RL_OCL_SYM(EnqueueReadBuffer, clEnqueueReadBuffer);
        RL_OCL_SYM(EnqueueWriteBuffer, clEnqueueWriteBuffer);
        RL_OCL_SYM(Finish, clFinish);
#undef RL_OCL_SYM
        bool all = true;
        all = all && r.GetPlatformIDs && r.GetPlatformInfo && r.GetDeviceIDs && r.GetDeviceInfo;
        all = all && r.CreateContext && r.ReleaseContext && r.CreateCommandQueue && r.ReleaseCommandQueue;
        all = all && r.CreateBuffer && r.ReleaseMemObject;
        all = all && r.CreateProgramWithSource && r.BuildProgram && r.GetProgramBuildInfo && r.ReleaseProgram;
        all = all && r.CreateKernel && r.SetKernelArg && r.ReleaseKernel;
        all = all && r.EnqueueNDRangeKernel && r.EnqueueReadBuffer && r.EnqueueWriteBuffer && r.Finish;
        if (!all) { detail::close_lib(r.lib); r.lib = nullptr; }
        return r;
    }();
    return a;
}

inline bool available() { return api().ok(); }

/* 错误码 → 名字（只覆盖本工程会检查的那几个；其余印数字） */
inline const char* error_name(cl_int e)
{
    switch (e) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
    case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
    case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
    case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
    case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
    case CL_INVALID_KERNEL_NAME: return "CL_INVALID_KERNEL_NAME";
    case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
    case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_BUFFER_SIZE: return "CL_INVALID_BUFFER_SIZE";
    case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
    default: return "CL_UNKNOWN_ERROR";
    }
}

}  // namespace ocl
}  // namespace rlcore

#endif  // RL_OPENCL_DYN_HPP
