/*
 * probe_llm_asm_gpu_main.cpp - 借鉴评估用的 GPU 内核配对探针（**未接 CMake，手动编译**）
 * ============================================================================
 *
 * 目的: 回答"src/rl/gpu 是否还存在汇编级/内核级优化空间"，方法同上一个探针 ——
 *       把 src/rl/gpu/backend.cpp 里**正在生产使用**的两个内核逐字复制，与两个底层
 *       变体在同一 cl_mem 上成对比较，并带 fp64 参考对拍。
 *
 *   K1  rl_gemv_row      = src/rl/gpu/backend.cpp:51-59   （逐字）
 *                         一行一个 work-item、**单** float4 累加器、无归约
 *   K2  gemv_wg          = 变体：一行一个 workgroup + __local 树归约、合并访存
 *   K3  rl_gemm_batch    = src/rl/gpu/backend.cpp:65-102  （逐字）
 *                         16x16 wg / 每线程 4x4 / **无** __local 分块
 *   K4  gemm_local       = 变体：同映射 + X/W tile 进 __local、8 float4 深
 *   K5  gemm_h / gemv_wg_h = 变体：权重存 fp16（half），float 累加
 *
 * 编译 (MSVC 2022, x64；**不需要 Qt，也不要 OpenCL.lib**，运行时 LoadLibrary("OpenCL.dll")):
 *   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
 *   cl /nologo /O2 /arch:AVX2 /EHsc /MD probe_llm_asm_gpu_main.cpp /Fe:probe_llm_asm_gpu.exe
 *
 * 口径: 与 backend.cpp 的构建开关一致 (-cl-mad-enable -cl-fast-relaxed-math)；
 *       计时为 best-of-5，每例 reps 次，含 clFinish。缓冲区按仓库的补齐布局分配
 *       （行跨距 K4 = ceil(K/64)*16 float4，行数 ceil(M/64)*64 —— 见 backend.cpp:1658,1729），
 *       否则生产内核尾部会读到自己补齐区之外的垃圾，读数与数值都不可信。
 *
 * 结论见 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 6。
 */
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <immintrin.h>

// ---------------------------------------------------------------- OpenCL ABI
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef void* cl_platform_id;
typedef void* cl_device_id;
typedef intptr_t cl_context_properties;
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_mem;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183

struct Loader {
    HMODULE h = nullptr;
    cl_int (*xGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*xGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (*xGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (*xCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (*xCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_program (*xCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (*xBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (*xGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_kernel (*xCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_mem (*xCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (*xEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, void*, void*) = nullptr;
    cl_int (*xEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, void*, void*) = nullptr;
    cl_int (*xSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*xEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, void*, void*) = nullptr;
    cl_int (*xFinish)(cl_command_queue) = nullptr;

    bool load()
    {
        h = LoadLibraryA("OpenCL.dll");
        if (!h) { std::printf("FATAL: no OpenCL.dll\n"); return false; }
#define G(f, n) *(void**)&f = (void*)GetProcAddress(h, n); if (!f) { std::printf("FATAL: missing %s\n", n); return false; }
        G(xGetPlatformIDs, "clGetPlatformIDs")
        G(xGetDeviceIDs, "clGetDeviceIDs")
        G(xGetDeviceInfo, "clGetDeviceInfo")
        G(xCreateContext, "clCreateContext")
        G(xCreateCommandQueue, "clCreateCommandQueue")
        G(xCreateProgramWithSource, "clCreateProgramWithSource")
        G(xBuildProgram, "clBuildProgram")
        G(xGetProgramBuildInfo, "clGetProgramBuildInfo")
        G(xCreateKernel, "clCreateKernel")
        G(xCreateBuffer, "clCreateBuffer")
        G(xEnqueueWriteBuffer, "clEnqueueWriteBuffer")
        G(xEnqueueReadBuffer, "clEnqueueReadBuffer")
        G(xSetKernelArg, "clSetKernelArg")
        G(xEnqueueNDRangeKernel, "clEnqueueNDRangeKernel")
        G(xFinish, "clFinish")
#undef G
        return true;
    }
} C;

// ---------------------------------------------------------------- kernel source
static const char* kSrc = R"CLC(
/* ---- SHIPPED: src/rl/gpu/backend.cpp:51-59, verbatim ---- */
__kernel void rl_gemv_row(__global const float4* W, __global const float4* x,
                          __global float* y, const int K4, const int M)
{
    const int i = get_global_id(0);
    if (i >= M) return;
    float4 a = (float4)(0.0f);
    for (int k = 0; k < K4; k++) a += W[i * K4 + k] * x[k];
    y[i] = a.x + a.y + a.z + a.w;
}

/* ---- VARIANT: one workgroup per output row, coalesced float4 + __local tree reduce ----
   Same memory layout (row-major float4 rows of K4), same result.               */
#define GEMV_LANES 128
__kernel __attribute__((reqd_work_group_size(GEMV_LANES, 1, 1)))
void gemv_wg(__global const float4* W, __global const float4* x,
             __global float* y, const int K4, const int M)
{
    const int row = get_group_id(0);
    if (row >= M) return;
    const int lid = get_local_id(0);
    __global const float4* wrow = W + (size_t)row * K4;
    float4 a = (float4)(0.0f);
    for (int k = lid; k < K4; k += GEMV_LANES) a += wrow[k] * x[k];
    __local float red[GEMV_LANES];
    red[lid] = a.x + a.y + a.z + a.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_LANES / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = red[0];
}

/* ---- SHIPPED: src/rl/gpu/backend.cpp:65-102, verbatim ---- */
__kernel void rl_gemm_batch(__global const float4* W, __global const float4* X,
                            __global float* Y, const int K4, const int M, const int S)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int m0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float4 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = (float4)(0.0f);
    const int sA = min(s0 + 0, S - 1);
    const int sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1);
    const int sD = min(s0 + 3, S - 1);
    for (int k = 0; k < K4; k++) {
        const float4 x0 = X[sA * K4 + k];
        const float4 x1 = X[sB * K4 + k];
        const float4 x2 = X[sC * K4 + k];
        const float4 x3 = X[sD * K4 + k];
        const float4 w0 = W[(m0 + 0) * K4 + k];
        const float4 w1 = W[(m0 + 1) * K4 + k];
        const float4 w2 = W[(m0 + 2) * K4 + k];
        const float4 w3 = W[(m0 + 3) * K4 + k];
        acc[0][0] += x0 * w0; acc[0][1] += x0 * w1; acc[0][2] += x0 * w2; acc[0][3] += x0 * w3;
        acc[1][0] += x1 * w0; acc[1][1] += x1 * w1; acc[1][2] += x1 * w2; acc[1][3] += x1 * w3;
        acc[2][0] += x2 * w0; acc[2][1] += x2 * w1; acc[2][2] += x2 * w2; acc[2][3] += x2 * w3;
        acc[3][0] += x3 * w0; acc[3][1] += x3 * w1; acc[3][2] += x3 * w2; acc[3][3] += x3 * w3;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int m = m0 + j;
            if (m >= M) continue;
            Y[s * M + m] = acc[i][j].x + acc[i][j].y + acc[i][j].z + acc[i][j].w;
        }
    }
}

/* ---- VARIANT: same 16x16 / 4x4 mapping, but X and W tiles staged in __local,
       8 float4 (=32 k) deep per stage. Global reads per tile drop by ~16x.  ---- */
#define TS 16
#define KD 8
__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void gemm_local(__global const float4* W, __global const float4* X,
                __global float* Y, const int K4, const int M, const int S)
{
    __local float4 xs[TS * 4][KD];
    __local float4 ws[TS * 4][KD];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int lid = ty * TS + tx;
    const int m0 = (get_group_id(0) * TS) * 4;      /* 64 W rows per group */
    const int s0 = (get_group_id(1) * TS) * 4;      /* 64 X rows per group */
    const int sA = min(s0 + 0, S - 1), sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1), sD = min(s0 + 3, S - 1);

    float4 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = (float4)(0.0f);

    const int rowA = ty * 4;        /* this thread's 4 X rows inside the tile */
    const int rowW = tx * 4;        /* this thread's 4 W rows inside the tile */
    const int nLoad = TS * 4 * KD;  /* float4 to stage for each operand */

    for (int k0 = 0; k0 < K4; k0 += KD) {
        /* stage: 2 float4 per thread per operand */
        for (int t = lid; t < nLoad; t += TS * TS) {
            const int rr = t / KD, kk = t - rr * KD;
            const int kk_abs = k0 + kk;
            const int xs_row = min(s0 + rr, S - 1);
            const int ws_row = m0 + rr;
            xs[rr][kk] = (kk_abs < K4) ? X[xs_row * K4 + kk_abs] : (float4)(0.0f);
            ws[rr][kk] = (kk_abs < K4) ? W[ws_row * K4 + kk_abs] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int kk_end = min(KD, K4 - k0);
        for (int kk = 0; kk < kk_end; kk++) {
            const float4 x0 = xs[rowA + 0][kk], x1 = xs[rowA + 1][kk];
            const float4 x2 = xs[rowA + 2][kk], x3 = xs[rowA + 3][kk];
            const float4 w0 = ws[rowW + 0][kk], w1 = ws[rowW + 1][kk];
            const float4 w2 = ws[rowW + 2][kk], w3 = ws[rowW + 3][kk];
            acc[0][0] += x0 * w0; acc[0][1] += x0 * w1; acc[0][2] += x0 * w2; acc[0][3] += x0 * w3;
            acc[1][0] += x1 * w0; acc[1][1] += x1 * w1; acc[1][2] += x1 * w2; acc[1][3] += x1 * w3;
            acc[2][0] += x2 * w0; acc[2][1] += x2 * w1; acc[2][2] += x2 * w2; acc[2][3] += x2 * w3;
            acc[3][0] += x3 * w0; acc[3][1] += x3 * w1; acc[3][2] += x3 * w2; acc[3][3] += x3 * w3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + rowA + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int m = m0 + rowW + j;
            if (m >= M) continue;
            Y[s * M + m] = acc[i][j].x + acc[i][j].y + acc[i][j].z + acc[i][j].w;
        }
    }
}
/* ---- VARIANT: fp16 STORAGE (weights halved), float accumulate ---- */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void gemm_h(__global const half* Wh, __global const float4* X,
                     __global float* Y, const int K4, const int M, const int S)
{
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int m0 = (get_group_id(0) * get_local_size(0) + tx) * 4;
    const int s0 = (get_group_id(1) * get_local_size(1) + ty) * 4;
    float4 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = (float4)(0.0f);
    const int sA = min(s0 + 0, S - 1), sB = min(s0 + 1, S - 1);
    const int sC = min(s0 + 2, S - 1), sD = min(s0 + 3, S - 1);
    const int KW = K4 * 4;                      /* half elements per row */
    for (int k = 0; k < K4; k++) {
        const float4 x0 = X[sA * K4 + k], x1 = X[sB * K4 + k];
        const float4 x2 = X[sC * K4 + k], x3 = X[sD * K4 + k];
        const float4 w0 = convert_float4(vload_half4((m0 + 0) * K4 + k, Wh));
        const float4 w1 = convert_float4(vload_half4((m0 + 1) * K4 + k, Wh));
        const float4 w2 = convert_float4(vload_half4((m0 + 2) * K4 + k, Wh));
        const float4 w3 = convert_float4(vload_half4((m0 + 3) * K4 + k, Wh));
        acc[0][0] += x0 * w0; acc[0][1] += x0 * w1; acc[0][2] += x0 * w2; acc[0][3] += x0 * w3;
        acc[1][0] += x1 * w0; acc[1][1] += x1 * w1; acc[1][2] += x1 * w2; acc[1][3] += x1 * w3;
        acc[2][0] += x2 * w0; acc[2][1] += x2 * w1; acc[2][2] += x2 * w2; acc[2][3] += x2 * w3;
        acc[3][0] += x3 * w0; acc[3][1] += x3 * w1; acc[3][2] += x3 * w2; acc[3][3] += x3 * w3;
    }
    for (int i = 0; i < 4; i++) {
        const int s = s0 + i;
        if (s >= S) continue;
        for (int j = 0; j < 4; j++) {
            const int m = m0 + j;
            if (m >= M) continue;
            Y[s * M + m] = acc[i][j].x + acc[i][j].y + acc[i][j].z + acc[i][j].w;
        }
    }
}

__kernel void gemv_wg_h(__global const half* Wh, __global const float4* x,
                        __global float* y, const int K4, const int M)
{
    const int row = get_group_id(0);
    if (row >= M) return;
    const int lid = get_local_id(0);
    float4 a = (float4)(0.0f);
    for (int k = lid; k < K4; k += GEMV_LANES)
        a += x[k] * convert_float4(vload_half4(row * K4 + k, Wh));
    __local float red[GEMV_LANES];
    red[lid] = a.x + a.y + a.z + a.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = GEMV_LANES / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = red[0];
}
)CLC";

// ---------------------------------------------------------------- host helpers
static void f32_to_f16(const float* src, unsigned short* dst, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 v = _mm_loadu_ps(src + i);
        __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i*)(dst + i), h);
    }
    for (; i < n; i++) {
        __m128 v = _mm_set_ss(src[i]);
        __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        dst[i] = (unsigned short)_mm_extract_epi16(h, 0);
    }
}

static double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static void fillrand(std::vector<float>& v, unsigned seed)
{
    unsigned s = seed ? seed : 1u;
    for (auto& f : v) {
        s = s * 1664525u + 1013904223u;
        f = (float)((s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
}

struct Dev {
    cl_context ctx = nullptr;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr;
    std::string name;
    cl_ulong l2 = 0, gmax = 0;
    cl_uint cu = 0;
};

int main()
{
    if (!C.load()) return 1;
    cl_platform_id plat = nullptr;
    cl_uint np = 0;
    if (C.xGetPlatformIDs(1, &plat, &np) != CL_SUCCESS || np == 0) { std::printf("no platform\n"); return 1; }
    cl_device_id dev = nullptr;
    if (C.xGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) != CL_SUCCESS) { std::printf("no GPU\n"); return 1; }

    Dev d;
    char nm[256] = { 0 };
    C.xGetDeviceInfo(dev, 0x102B /*CL_DEVICE_NAME*/, sizeof(nm), nm, nullptr);
    d.name = nm;
    C.xGetDeviceInfo(dev, 0x1016 /*CL_DEVICE_GLOBAL_MEM_CACHE_SIZE/L2 proxy*/, sizeof(cl_ulong), &d.l2, nullptr);
    cl_ulong gmem = 0;
    C.xGetDeviceInfo(dev, 0x101F /*CL_DEVICE_GLOBAL_MEM_SIZE*/, sizeof(cl_ulong), &gmem, nullptr);
    C.xGetDeviceInfo(dev, 0x1002 /*CL_DEVICE_MAX_COMPUTE_UNITS*/, sizeof(cl_uint), &d.cu, nullptr);

    cl_int err = 0;
    d.ctx = C.xCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) { std::printf("ctx fail %d\n", err); return 1; }
    d.q = C.xCreateCommandQueue(d.ctx, dev, 0, &err);
    if (err != CL_SUCCESS) { std::printf("queue fail %d\n", err); return 1; }
    const char* src = kSrc;
    d.prog = C.xCreateProgramWithSource(d.ctx, 1, &src, nullptr, &err);
    err = C.xBuildProgram(d.prog, 1, &dev, "-cl-mad-enable -cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char log[8192] = { 0 };
        C.xGetProgramBuildInfo(d.prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
        std::printf("BUILD FAILED (%d):\n%s\n", err, log);
        return 1;
    }
    std::printf("device: %s | CU=%u | L2(cache)=%.1f MB | GMEM=%.0f MB\n",
                d.name.c_str(), d.cu, d.l2 / 1048576.0, gmem / 1048576.0);
    std::printf("build flags: -cl-mad-enable -cl-fast-relaxed-math\n\n");

    // ============================================================ GEMV
    struct GS { const char* name; int M, K; };
    const GS gs[] = {
        { "60x  64  (tanh/head)", 60, 64 },
        { "360x1710 (FFN)", 360, 1710 },
        { "1710x1710 (Wq/Wk/Wv/Wo)", 1710, 1710 },
        { "8100x  64 (policy head)", 8100, 64 },
    };
    std::printf("== GEMV: shipped rl_gemv_row (row/work-item) vs gemv_wg (workgroup/reduction) ==\n");
    std::printf("%-26s %12s %12s %8s %10s %10s %8s\n", "shape", "row us", "wg us", "speedup",
                "row GF/s", "wg GF/s", "rel|err| vs fp64");
    for (const GS& s : gs) {
        const int M = s.M, K = s.K;
        const int K4 = (K + 3) / 4;
        std::vector<float> W((size_t)M * K4 * 4, 0.0f), X((size_t)K4 * 4, 0.0f);
        fillrand(W, 3);  // W padded rows already 0 in tail
        fillrand(X, 9);
        for (int i = 0; i < M; i++) for (int k = K; k < K4 * 4; k++) W[(size_t)i * K4 * 4 + k] = 0.0f;
        for (int k = K; k < K4 * 4; k++) X[k] = 0.0f;

        cl_mem bw = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   W.size() * sizeof(float), W.data(), &err);
        cl_mem bx = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   X.size() * sizeof(float), X.data(), &err);
        cl_mem by1 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)M * sizeof(float), nullptr, &err);
        cl_mem by2 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)M * sizeof(float), nullptr, &err);

        cl_kernel k1 = C.xCreateKernel(d.prog, "rl_gemv_row", &err);
        cl_kernel k2 = C.xCreateKernel(d.prog, "gemv_wg", &err);
        C.xSetKernelArg(k1, 0, sizeof(cl_mem), &bw); C.xSetKernelArg(k1, 1, sizeof(cl_mem), &bx);
        C.xSetKernelArg(k1, 2, sizeof(cl_mem), &by1); C.xSetKernelArg(k1, 3, sizeof(int), &K4);
        C.xSetKernelArg(k1, 4, sizeof(int), &M);
        C.xSetKernelArg(k2, 0, sizeof(cl_mem), &bw); C.xSetKernelArg(k2, 1, sizeof(cl_mem), &bx);
        C.xSetKernelArg(k2, 2, sizeof(cl_mem), &by2); C.xSetKernelArg(k2, 3, sizeof(int), &K4);
        C.xSetKernelArg(k2, 4, sizeof(int), &M);

        const size_t g1 = (size_t)M; const size_t* l1 = nullptr;
        const size_t g2 = (size_t)M * 128, l2a = 128;
        int reps = std::max(3, std::min(300, (int)(4e8 / ((double)M * K))));
        auto run1 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k1, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr); C.xFinish(d.q); };
        auto run2 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k2, 1, nullptr, &g2, &l2a, 0, nullptr, nullptr); C.xFinish(d.q); };
        run1(); run2();                                   // warm
        double t1 = 1e30, t2 = 1e30;
        for (int t = 0; t < 5; t++) { double a = now_ms(); run1(); t1 = std::min(t1, now_ms() - a); }
        for (int t = 0; t < 5; t++) { double a = now_ms(); run2(); t2 = std::min(t2, now_ms() - a); }
        const double us1 = t1 * 1000.0 / reps, us2 = t2 * 1000.0 / reps;

        std::vector<float> y1(M), y2(M);
        C.xEnqueueReadBuffer(d.q, by1, 1, 0, (size_t)M * sizeof(float), y1.data(), 0, nullptr, nullptr);
        C.xEnqueueReadBuffer(d.q, by2, 1, 0, (size_t)M * sizeof(float), y2.data(), 0, nullptr, nullptr);
        double md = 0;
        for (int i = 0; i < M; i++) md = std::max(md, (double)std::fabs(y1[i] - y2[i]));
        const double gfs1 = 2.0 * M * K / (us1 * 1e-6) / 1e9, gfs2 = 2.0 * M * K / (us2 * 1e-6) / 1e9;
        std::printf("%-26s %12.2f %12.2f %7.2fx %10.1f %10.1f %8.2e\n",
                    s.name, us1, us2, us1 / us2, gfs1, gfs2, md);
        C.xEnqueueNDRangeKernel(d.q, k1, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr); // keep k1 alive
        C.xEnqueueReadBuffer(d.q, by1, 1, 0, (size_t)M * sizeof(float), y1.data(), 0, nullptr, nullptr);
        
    }

    // ============================================================ GEMM
    struct MS { const char* name; int S, M, K; };
    const MS ms[] = {
        { "tiny  64x  64x  64  (oracle)", 64, 64, 64 },
        { "train batch 64x1710x1710", 64, 1710, 1710 },
        { "train batch 32x 360x1710", 32, 360, 1710 },
        { "micro  8x  90x  64", 8, 90, 64 },
    };
    std::printf("\n== GEMM Y[s][m] = sum_k X[s][k]*W[m][k]: shipped (no __local) vs gemm_local ==\n");
    std::printf("%-28s %12s %12s %8s %10s %10s %8s\n", "shape", "shipped us", "local us", "speedup",
                "GFLOP/s", "GFLOP/s", "rel|err| vs fp64");
    for (const MS& s : ms) {
        const int S = s.S, M = s.M, K = s.K;
        const int K4 = ((K + 63) / 64) * 16;   /* keep 64-element (=16 float4) row padding as in repo */
        std::vector<float> W((size_t)M * K4 * 4, 0.0f), X((size_t)S * K4 * 4, 0.0f);
        fillrand(W, 5);
        fillrand(X, 7);
        for (int i = 0; i < M; i++) for (int k = K; k < K4 * 4; k++) W[(size_t)i * K4 * 4 + k] = 0.0f;
        for (int i = 0; i < S; i++) for (int k = K; k < K4 * 4; k++) X[(size_t)i * K4 * 4 + k] = 0.0f;

        cl_mem bw = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, W.size() * sizeof(float), W.data(), &err);
        cl_mem bx = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, X.size() * sizeof(float), X.data(), &err);
        cl_mem by1 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)S * M * sizeof(float), nullptr, &err);
        cl_mem by2 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)S * M * sizeof(float), nullptr, &err);

        cl_kernel k1 = C.xCreateKernel(d.prog, "rl_gemm_batch", &err);
        cl_kernel k2 = C.xCreateKernel(d.prog, "gemm_local", &err);
        int M2 = M, S2 = S, K42 = K4;
        for (cl_kernel kk : { k1, k2 }) {
            C.xSetKernelArg(kk, 0, sizeof(cl_mem), &bw);
            C.xSetKernelArg(kk, 1, sizeof(cl_mem), &bx);
            C.xSetKernelArg(kk, 2, sizeof(cl_mem), (kk == k1 ? &by1 : &by2));
            C.xSetKernelArg(kk, 3, sizeof(int), &K42);
            C.xSetKernelArg(kk, 4, sizeof(int), &M2);
            C.xSetKernelArg(kk, 5, sizeof(int), &S2);
        }
        const size_t lws[2] = { 16, 16 };
        size_t g1[2] = { (size_t)((M + 63) / 64) * 16, (size_t)((S + 63) / 64) * 16 };
        size_t g2[2] = { (size_t)((M + 63) / 64) * 16, (size_t)((S + 63) / 64) * 16 };
        int reps = std::max(1, std::min(50, (int)(1e9 / ((double)S * M * K))));
        auto run1 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k1, 2, nullptr, g1, lws, 0, nullptr, nullptr); C.xFinish(d.q); };
        auto run2 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k2, 2, nullptr, g2, lws, 0, nullptr, nullptr); C.xFinish(d.q); };
        run1(); run2();
        double t1 = 1e30, t2 = 1e30;
        for (int t = 0; t < 3; t++) { double a = now_ms(); run1(); t1 = std::min(t1, now_ms() - a); }
        for (int t = 0; t < 3; t++) { double a = now_ms(); run2(); t2 = std::min(t2, now_ms() - a); }
        const double us1 = t1 * 1000.0 / reps, us2 = t2 * 1000.0 / reps;

        std::vector<float> y1((size_t)S * M), y2((size_t)S * M);
        C.xEnqueueReadBuffer(d.q, by1, 1, 0, y1.size() * sizeof(float), y1.data(), 0, nullptr, nullptr);
        C.xEnqueueReadBuffer(d.q, by2, 1, 0, y2.size() * sizeof(float), y2.data(), 0, nullptr, nullptr);
        double md = 0;
        for (size_t i = 0; i < y1.size(); i++) md = std::max(md, (double)std::fabs(y1[i] - y2[i]));
        double e1 = -1.0, e2 = -1.0, mag = 1.0;
        if ((double)S * M * K <= 3.0e6) {
            for (int s2 = 0; s2 < S; s2++) for (int m2 = 0; m2 < M; m2++) {
                double acc = 0.0;
                for (int k2 = 0; k2 < K; k2++)
                    acc += (double)X[(size_t)s2 * K4 * 4 + k2] * (double)W[(size_t)m2 * K4 * 4 + k2];
                mag = std::max(mag, std::fabs(acc));
                e1 = std::max(e1, std::fabs(acc - (double)y1[(size_t)s2 * M + m2]));
                e2 = std::max(e2, std::fabs(acc - (double)y2[(size_t)s2 * M + m2]));
            }
            e1 /= mag; e2 /= mag;
        }
        const double fl = 2.0 * S * M * K;
        std::printf("%-28s %12.2f %12.2f %7.2fx %10.1f %10.1f  shipped %.3e  local %.3e\n",
                    s.name, us1, us2, us1 / us2, fl / (us1 * 1e-6) / 1e9, fl / (us2 * 1e-6) / 1e9, e1, e2);
        (void)md;
    }
    // ============================================================ fp16 storage
    std::printf("\n== fp16 weight storage (halve the bytes) vs shipped float32 ==\n");
    std::printf("%-26s %12s %12s %8s %10s\n", "case", "fp32 us", "fp16 us", "speedup", "rel diff");
    {
        // --- GEMV 1710x1710 and 360x1710: shipped rl_gemv_row vs gemv_wg_h
        struct HS { const char* name; int M, K; };
        const HS hs[] = { { "GEMV 1710x1710", 1710, 1710 }, { "GEMV 360x1710", 360, 1710 } };
        for (const HS& s : hs) {
            const int M = s.M, K = s.K, K4 = (K + 3) / 4;
            std::vector<float> W((size_t)M * K4 * 4, 0.0f), X((size_t)K4 * 4, 0.0f);
            fillrand(W, 3); fillrand(X, 9);
            for (int i = 0; i < M; i++) for (int k = K; k < K4 * 4; k++) W[(size_t)i * K4 * 4 + k] = 0.0f;
            std::vector<unsigned short> Wh(W.size());
            f32_to_f16(W.data(), Wh.data(), W.size());
            cl_mem bw = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, W.size() * 4, W.data(), &err);
            cl_mem bwh = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Wh.size() * 2, Wh.data(), &err);
            cl_mem bx = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, X.size() * 4, X.data(), &err);
            cl_mem by = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)M * 4, nullptr, &err);
            cl_mem byh = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)M * 4, nullptr, &err);
            cl_kernel k1 = C.xCreateKernel(d.prog, "rl_gemv_row", &err);
            cl_kernel kh = C.xCreateKernel(d.prog, "gemv_wg_h", &err);
            int Mv = M, K4v = K4;
            C.xSetKernelArg(k1, 0, sizeof(cl_mem), &bw); C.xSetKernelArg(k1, 1, sizeof(cl_mem), &bx);
            C.xSetKernelArg(k1, 2, sizeof(cl_mem), &by); C.xSetKernelArg(k1, 3, sizeof(int), &K4v);
            C.xSetKernelArg(k1, 4, sizeof(int), &Mv);
            C.xSetKernelArg(kh, 0, sizeof(cl_mem), &bwh); C.xSetKernelArg(kh, 1, sizeof(cl_mem), &bx);
            C.xSetKernelArg(kh, 2, sizeof(cl_mem), &byh); C.xSetKernelArg(kh, 3, sizeof(int), &K4v);
            C.xSetKernelArg(kh, 4, sizeof(int), &Mv);
            const size_t g1 = (size_t)M, g2 = (size_t)M * 128, l2b = 128;
            int reps = std::max(3, std::min(300, (int)(4e8 / ((double)M * K))));
            auto r1 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k1, 1, nullptr, &g1, nullptr, 0, nullptr, nullptr); C.xFinish(d.q); };
            auto r2 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, kh, 1, nullptr, &g2, &l2b, 0, nullptr, nullptr); C.xFinish(d.q); };
            r1(); r2();
            double t1 = 1e30, t2 = 1e30;
            for (int i = 0; i < 5; i++) { double a = now_ms(); r1(); t1 = std::min(t1, now_ms() - a); }
            for (int i = 0; i < 5; i++) { double a = now_ms(); r2(); t2 = std::min(t2, now_ms() - a); }
            std::vector<float> y1(M), y2(M);
            C.xEnqueueReadBuffer(d.q, by, 1, 0, (size_t)M * 4, y1.data(), 0, nullptr, nullptr);
            C.xEnqueueReadBuffer(d.q, byh, 1, 0, (size_t)M * 4, y2.data(), 0, nullptr, nullptr);
            double md = 0, mag = 1;
            for (int i = 0; i < M; i++) { md = std::max(md, (double)std::fabs(y1[i] - y2[i])); mag = std::max(mag, (double)std::fabs(y1[i])); }
            std::printf("%-26s %12.2f %12.2f %7.2fx %10.2e\n", s.name,
                        t1 * 1000.0 / reps, t2 * 1000.0 / reps, t1 / t2, md / mag);
        }
        // --- GEMM 64x1710x1710: shipped vs gemm_h
        {
            const int S = 64, M = 1710, K = 1710, K4 = ((K + 63) / 64) * 16;
            std::vector<float> W((size_t)M * K4 * 4, 0.0f), X((size_t)S * K4 * 4, 0.0f);
            fillrand(W, 5); fillrand(X, 7);
            for (int i = 0; i < M; i++) for (int k = K; k < K4 * 4; k++) W[(size_t)i * K4 * 4 + k] = 0.0f;
            for (int i = 0; i < S; i++) for (int k = K; k < K4 * 4; k++) X[(size_t)i * K4 * 4 + k] = 0.0f;
            std::vector<unsigned short> Wh(W.size());
            f32_to_f16(W.data(), Wh.data(), W.size());
            cl_mem bw = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, W.size() * 4, W.data(), &err);
            cl_mem bwh = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, Wh.size() * 2, Wh.data(), &err);
            cl_mem bx = C.xCreateBuffer(d.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, X.size() * 4, X.data(), &err);
            cl_mem by1 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)S * M * 4, nullptr, &err);
            cl_mem by2 = C.xCreateBuffer(d.ctx, CL_MEM_WRITE_ONLY, (size_t)S * M * 4, nullptr, &err);
            cl_kernel k1 = C.xCreateKernel(d.prog, "rl_gemm_batch", &err);
            cl_kernel kh = C.xCreateKernel(d.prog, "gemm_h", &err);
            int Mv = M, Sv = S, K4v = K4;
            C.xSetKernelArg(k1, 0, sizeof(cl_mem), &bw); C.xSetKernelArg(k1, 1, sizeof(cl_mem), &bx);
            C.xSetKernelArg(k1, 2, sizeof(cl_mem), &by1); C.xSetKernelArg(k1, 3, sizeof(int), &K4v);
            C.xSetKernelArg(k1, 4, sizeof(int), &Mv); C.xSetKernelArg(k1, 5, sizeof(int), &Sv);
            C.xSetKernelArg(kh, 0, sizeof(cl_mem), &bwh); C.xSetKernelArg(kh, 1, sizeof(cl_mem), &bx);
            C.xSetKernelArg(kh, 2, sizeof(cl_mem), &by2); C.xSetKernelArg(kh, 3, sizeof(int), &K4v);
            C.xSetKernelArg(kh, 4, sizeof(int), &Mv); C.xSetKernelArg(kh, 5, sizeof(int), &Sv);
            const size_t lws[2] = { 16, 16 };
            size_t g[2] = { (size_t)((M + 63) / 64) * 16, (size_t)((S + 63) / 64) * 16 };
            int reps = 5;
            auto r1 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, k1, 2, nullptr, g, lws, 0, nullptr, nullptr); C.xFinish(d.q); };
            auto r2 = [&] { for (int r = 0; r < reps; r++) C.xEnqueueNDRangeKernel(d.q, kh, 2, nullptr, g, lws, 0, nullptr, nullptr); C.xFinish(d.q); };
            r1(); r2();
            double t1 = 1e30, t2 = 1e30;
            for (int i = 0; i < 3; i++) { double a = now_ms(); r1(); t1 = std::min(t1, now_ms() - a); }
            for (int i = 0; i < 3; i++) { double a = now_ms(); r2(); t2 = std::min(t2, now_ms() - a); }
            std::vector<float> y1((size_t)S * M), y2((size_t)S * M);
            C.xEnqueueReadBuffer(d.q, by1, 1, 0, y1.size() * 4, y1.data(), 0, nullptr, nullptr);
            C.xEnqueueReadBuffer(d.q, by2, 1, 0, y2.size() * 4, y2.data(), 0, nullptr, nullptr);
            double md = 0, mag = 1;
            for (size_t i = 0; i < y1.size(); i++) { md = std::max(md, (double)std::fabs(y1[i] - y2[i])); mag = std::max(mag, (double)std::fabs(y1[i])); }
            std::printf("%-26s %12.2f %12.2f %7.2fx %10.2e\n", "GEMM 64x1710x1710",
                        t1 * 1000.0 / reps, t2 * 1000.0 / reps, t1 / t2, md / mag);
        }
    }

    return 0;
}











