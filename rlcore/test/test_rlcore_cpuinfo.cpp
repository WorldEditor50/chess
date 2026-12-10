/*
 * ============================================================================
 *  test_rlcore_cpuinfo.cpp - facilities/cpuinfo.h 闸门
 * ============================================================================
 *
 *  cpuinfo 的全部价值就是"读数准确"，所以闸门也只有一种写法：**与旧实现逐字一致**。
 *
 *    1. `avx2Supported() / sse2Supported()` 与旧 `chinesechess/src/rl/cpuinfo.hpp`
 *       在同一次运行里比较（同一台机器、同一个二进制 ⇒ 必须相等）。
 *    2. `compiledSet()` 与 `simdops::instructionSet()` 一致，且**明显**是三种取值之一
 *       （AVX2 / SSE2 / scalar）—— 防止哪天宏判断写反了还"看起来正常"。
 *    3. `activeIsUsable()` 的语义自洽：编译集 AVX2 ⇒ 等价于 avx2Supported()；
 *       SSE2 ⇒ 等价于 sse2Supported()；scalar ⇒ 恒真。
 *    4. `describe()` 与旧实现**逐字相同**（错误提示里的重建命令除外：旧实现写的是
 *       `-DCHESS_ENABLE_AVX2=OFF`，新实现写 `-DRLCORE_ENABLE_AVX2=OFF` —— 这是有意的
 *       差异，闸门里按"除了那个宏名之外的前缀/后缀一致"判定）。
 *    5. **环境变量改名**：`RLCORE_DOT4=0` 与旧名 `CHESS_DOT4=0` 都能关掉 dot4 开关
 *       （改名不能让老脚本失效）。
 * ============================================================================
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "backends/simd/simd_ops.hpp"
#include "facilities/cpuinfo.h"

#ifdef RLCORE_HAS_LEGACY_CPUINFO
/* 旧实现与新实现在同一个命名空间、同一批函数名（这是刻意的：新实现就是旧实现的
   搬迁目标，将来棋侧调用的名字不变）。同一 TU 里同时引入会 ODR 冲突，
   所以用宏把旧实现的**命名空间**改名为 legacy_cpuinfo，再逐个对比。 */
#define cpuinfo legacy_cpuinfo
#include "cpuinfo.hpp"
#undef cpuinfo
#endif

namespace nc = RL::cpuinfo;
#ifdef RLCORE_HAS_LEGACY_CPUINFO
namespace no = RL::legacy_cpuinfo;
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore cpuinfo 闸门 ====\n");

    /* ---------------- 1. 基本读数 + 与旧实现一致性 ---------------- */
    {
        const bool avx2 = nc::avx2Supported();
        const bool sse2 = nc::sse2Supported();
        std::printf("  本机: avx2Supported=%d sse2Supported=%d compiledSet=%s\n", (int)avx2,
                    (int)sse2, nc::compiledSet());
#ifdef RLCORE_HAS_LEGACY_CPUINFO
        CHECK(avx2 == no::avx2Supported());
        CHECK(sse2 == no::sse2Supported());
        CHECK(std::string(nc::compiledSet()) == std::string(no::compiledSet()));
        CHECK(nc::activeIsUsable() == no::activeIsUsable());
        std::printf("  [ok]   avx2/sse2/compiledSet/activeIsUsable 与旧实现一致\n");
#else
        std::printf("  [SKIP] 旧 chinesechess/src/rl/cpuinfo.hpp 不在\n");
#endif
    }

    /* ---------------- 2. compiledSet 取值域 + 与 simdops 对齐 ---------------- */
    {
        const std::string set = nc::compiledSet();
        CHECK(std::string(RL::simdops::instructionSet()) == set);
        CHECK(set == "AVX2" || set == "SSE2" || set == "scalar");
#if defined(__AVX2__)
        CHECK(set == "AVX2");
#else
        CHECK(set != "AVX2");
#endif
        std::printf("  [ok]   compiledSet=%s 与 simdops::instructionSet() 一致，且在三种取值域内\n",
                    set.c_str());
    }

    /* ---------------- 3. activeIsUsable 的语义自洽 ---------------- */
    {
        const std::string set = nc::compiledSet();
        if (set == "AVX2") {
            CHECK(nc::activeIsUsable() == nc::avx2Supported());
        } else if (set == "SSE2") {
            CHECK(nc::activeIsUsable() == nc::sse2Supported());
        } else {
            CHECK(nc::activeIsUsable());
        }
        std::printf("  [ok]   activeIsUsable 与编译集语义自洽\n");
    }

    /* ---------------- 4. describe() 逐字一致（除宏名） ---------------- */
    {
        const std::string mine = nc::describe();
        std::printf("  describe(): %s\n", mine.c_str());
        CHECK(!mine.empty());
        CHECK(mine.find("kernels active") != std::string::npos);
#ifdef RLCORE_HAS_LEGACY_CPUINFO
        const std::string theirs = no::describe();
        /* 唯一允许的差异：重建命令里的宏名（棋侧 CHESS_ENABLE_AVX2 → 框架 RLCORE_ENABLE_AVX2） */
        std::string normalized = theirs;
        const std::string oldMacro = "-DCHESS_ENABLE_AVX2=OFF";
        const std::size_t at = normalized.find(oldMacro);
        if (at != std::string::npos) {
            normalized.replace(at, oldMacro.size(), "-DRLCORE_ENABLE_AVX2=OFF");
        }
        CHECK(mine == normalized);
        if (mine != normalized) {
            std::printf("         旧: %s\n", theirs.c_str());
        }
        std::printf("  [ok]   describe() 与旧实现逐字一致（宏名换成 RLCORE_ 之后）\n");
#endif
    }

    /* ---------------- 5. 环境变量改名：新旧都能关 ---------------- */
    {
        /* 注意：两个开关都是"首次读时初始化"的静态量，同进程内只能测一次真实路径；
           这里直接验 envFlag 的解析规则（它是两个开关共用的入口）。 */
        _putenv_s("RLCORE_DOT4", "0");
        CHECK(RL::simdops::envFlag("RLCORE_DOT4", "CHESS_DOT4") == 0);
        _putenv_s("RLCORE_DOT4", "1");
        CHECK(RL::simdops::envFlag("RLCORE_DOT4", "CHESS_DOT4") == 1);
        _putenv_s("RLCORE_DOT4", "");
        _putenv_s("CHESS_DOT4", "0");
        /* 规范名未设置时回退到旧名（改名不能让老脚本失效） */
        CHECK(RL::simdops::envFlag("RLCORE_DOT4", "CHESS_DOT4") == 0);
        _putenv_s("CHESS_DOT4", "");
        CHECK(RL::simdops::envFlag("RLCORE_DOT4", "CHESS_DOT4") == -1);   /* 都没设 */
        std::printf("  [ok]   环境变量：RLCORE_DOT4 优先、CHESS_DOT4 仍认、都未设返回 -1\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
