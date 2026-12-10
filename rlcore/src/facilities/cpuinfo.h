/*
 * ============================================================================
 *  rlcore/facilities/cpuinfo.h - 运行期 CPU 指令集探测
 * ============================================================================
 *
 *  搬自 `chinesechess/src/rl/cpuinfo.hpp`（128 行）。为什么要在框架层：rlcore 的 SIMD
 *  是**编译期**选择（`CMakeLists.txt` 目录级 `/arch:AVX2`，`simd_ops.hpp` 按 `__AVX2__`
 *  分支），而运行期此前**只有一个** `RLCORE_NO_SIMD` 开关（且只作用于 nn 的 dot 通道）。
 *  于是"这版二进制要求什么指令集 / 这台机器支持不支持"没有任何统一读数 —— 棋侧只在
 *  三处（`chessboard_lifecycle.cpp`、`mainwindow.cpp`×2）自己打印。
 *
 *  ⚠ 能力边界（原文件标题就写着，这里再强调一次，免得被当安全网）：
 *     能回答"编译进来的指令集 vs 本机支持"，**不能**防止"二进制含 AVX2 而 CPU 不支持"
 *     的非法指令崩溃 —— 那要靠 CMake `try_run` 探测后关掉 AVX2，或按翻译单元分档编译。
 *
 *  探测顺序遵循 Intel 手册：先看 CPUID 是否报 AVX2，再确认操作系统已经通过 XCR0 打开
 *  YMM 状态（OSXSAVE + AVX），否则 AVX2 指令"支持"但会 #UD。
 * ============================================================================
 */
#ifndef RLCORE_FACILITIES_CPUINFO_H
#define RLCORE_FACILITIES_CPUINFO_H

#include <string>

#include "backends/simd/simd_ops.hpp"   /* simdops::instructionSet()：本 TU 实际编译进来的指令集 */

namespace RL {
namespace cpuinfo {

#if defined(_MSC_VER)
#include <intrin.h>
inline bool detectAvx2()
{
    int regs[4] = { 0, 0, 0, 0 };
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    /* leaf 1: OSXSAVE (ECX bit 27) 与 AVX (ECX bit 28) */
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) {
        return false;
    }
    /* XCR0 bit1 (SSE) 与 bit2 (YMM) 必须都已置位 */
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }
    /* leaf 7 subleaf 0: EBX bit 5 = AVX2 */
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
}
#elif defined(__GNUC__) || defined(__clang__)
inline bool detectAvx2()
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
}
#else
inline bool detectAvx2()
{
    return false;
}
#endif

/* 这台机器（含操作系统对 YMM 状态的许可）能不能跑 AVX2 */
inline bool avx2Supported()
{
    static const bool value = detectAvx2();
    return value;
}

/* SSE2 是所有 x86-64 的基线，32 位 x86 上才需要探测 */
inline bool sse2Supported()
{
#if defined(_M_X64) || defined(__x86_64__)
    return true;
#elif defined(_M_IX86) || defined(__i386__)
    #if defined(_MSC_VER)
    int regs[4] = { 0, 0, 0, 0 };
    __cpuid(regs, 1);
    return (regs[3] & (1 << 26)) != 0;   /* EDX bit 26 = SSE2 */
    #else
    __builtin_cpu_init();
    return __builtin_cpu_supports("sse2") != 0;
    #endif
#else
    return false;
#endif
}

/* 本翻译单元实际编译进来的指令集（由 simd_ops.hpp 的 #if 决定） */
inline const char *compiledSet() { return simdops::instructionSet(); }

/* 编译进来的指令集与运行时支持情况是否自洽 */
inline bool activeIsUsable()
{
    const std::string s = compiledSet();
    if (s == "AVX2") {
        return avx2Supported();
    }
    if (s == "SSE2") {
        return sse2Supported();
    }
    return true;
}

/*
 * 一行人类可读的说明，例如
 *   "AVX2 kernels active (CPU supports AVX2)"
 *   "AVX2 kernels active (!! CPU reports NO AVX2 - rebuild with -DRLCORE_ENABLE_AVX2=OFF)"
 *   "SSE2 kernels active (CPU supports AVX2)"
 *
 * 注意"编译进来的指令集"是**按翻译单元**决定的：目标没链 rlcore、也没有 /arch:AVX2 时，
 * 它自己那套内联算符就是 SSE2/标量的。所以这行字描述的是**当前这个二进制**，不是整台机器。
 */
inline std::string describe()
{
    const std::string set = compiledSet();
    std::string out = set + " kernels active";
    if (set == "AVX2") {
        out += avx2Supported()
                   ? " (CPU supports AVX2)"
                   : " (!! CPU reports NO AVX2 - rebuild with -DRLCORE_ENABLE_AVX2=OFF)";
    } else if (set == "SSE2") {
        out += avx2Supported() ? " (CPU supports AVX2)" : " (CPU has no AVX2)";
    } else {
        out += " (no SIMD compiled in)";
    }
    return out;
}

}  // namespace cpuinfo
}  // namespace RL

#endif  // RLCORE_FACILITIES_CPUINFO_H
