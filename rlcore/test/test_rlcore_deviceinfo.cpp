/*
 * ============================================================================
 *  test_rlcore_deviceinfo.cpp - backends/gpu/device_info.h 闸门
 * ============================================================================
 *
 *  device_info 的作用是"把设备探测结果变成一行能贴进日志的字"。所以闸门三条:
 *
 *    1. **两个"有没有"各自与它的权威来源一致**:
 *         enumerable()  == probe().available   (旧 game 侧 deviceAvailable() 的口径)
 *         usable()      == data_copy::available()
 *       并**打印两个读数** —— 它们可以不一致 (枚举到设备但建上下文失败), 这正是
 *       要在日志里看得见的那种情况。
 *    2. **摘要文本与独立参考实现逐字相同** (规则 4: 参考实现是探针里照旧格式重写的
 *       一份格式化, 不是再把 deviceSummary() 调一次)。有设备时摘要必须含设备名、
 *       版本、CU 数; 没设备时必须含原因 —— 不能只剩一句"无"。
 *    3. **"没编设备后端"那句文案**与旧 game 侧逐字一致, 唯一允许的差异是宏名
 *       (CHESS_ENABLE_OPENCL → RLCORE_ENABLE_OPENCL)。这条分支在本机 (有 GPU 的
 *       开发机) 走不到, 所以把文案单独露出来核对, 否则改坏了没人发现。
 * ============================================================================
 */
#include <cstdio>
#include <string>

#include "backends/gpu/device_info.h"

#include "data_copy/device_buffer.h"

#if defined(RLCORE_ENABLE_OPENCL)
#include "backends/gpu/backend.hpp"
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

/* 照旧 game 侧 gpudevice.hpp 的格式**重写**一遍 (独立参考实现, 不调被测函数)。 */
static std::string referenceSummary(bool available, const std::string &name,
                                    const std::string &version, unsigned cu,
                                    unsigned long long memBytes, const char *err,
                                    bool ctxOk, const char *ctxErr)
{
    if (!available) {
        return std::string("无: ") + (err != nullptr ? err : "未探测到 GPU 型 OpenCL 设备");
    }
    std::string s = "有: ";
    s += name.empty() ? "(未命名设备)" : name;
    s += " [";
    s += version.empty() ? "?" : version;
    s += ", " + std::to_string(cu) + " CU";
    if (memBytes > 0) {
        s += ", " + std::to_string(memBytes / (1024ULL * 1024ULL)) + " MB";
    }
    s += "]";
    if (!ctxOk) {
        s += std::string(" (上下文不可用: ") + (ctxErr != nullptr ? ctxErr : "未知原因") + ")";
    }
    return s;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore device_info 闸门 ====\n");

#if !defined(RLCORE_ENABLE_OPENCL)
    std::printf("  [SKIP] 本构建 RLCORE_ENABLE_OPENCL=OFF: probe() 不存在, 只核对文案\n");
    CHECK(RL::gpu::enumerable() == false);
    CHECK(RL::gpu::usable() == RL::data_copy::available());
    CHECK(RL::gpu::deviceSummary() ==
          std::string(RL::gpu::noDevicePrefix()) + RL::gpu::notCompiledReason());
#else
    /* ---------------- 1. 两个"有没有"与各自权威来源一致 ---------------- */
    const RL::gpu::DeviceInfo &d = RL::gpu::probe();
    const bool mineEnum = RL::gpu::enumerable();
    const bool mineUse = RL::gpu::usable();
    const bool copyAvail = RL::data_copy::available();
    std::printf("  探测读数: probe().available=%d enumerable()=%d | "
                "data_copy::available()=%d usable()=%d\n",
                (int)d.available, (int)mineEnum, (int)copyAvail, (int)mineUse);
    if (d.available) {
        std::printf("  设备: name=\"%s\" version=\"%s\" CU=%u mem=%llu B\n",
                    d.name.c_str(), d.version.c_str(), (unsigned)d.compute_units,
                    (unsigned long long)d.global_mem);
    } else {
        std::printf("  没有设备, probe().error=\"%s\"\n",
                    d.error != nullptr ? d.error : "(null)");
    }
    CHECK(mineEnum == d.available);
    CHECK(mineUse == copyAvail);
    if (mineEnum != mineUse) {
        std::printf("  注意: 枚举到设备但上下文不可用 (usable=%d) —— 摘要里必须写出来\n",
                    (int)mineUse);
    }

    /* ---------------- 2. 摘要文本 == 独立参考实现 (逐字) ---------------- */
    {
        const std::string mine = RL::gpu::deviceSummary();
        const std::string want =
            referenceSummary(d.available, d.name, d.version, d.compute_units,
                             d.global_mem, d.error, copyAvail,
                             copyAvail ? nullptr : RL::data_copy::lastError());
        std::printf("  deviceSummary(): %s\n", mine.c_str());
        CHECK(!mine.empty());
        CHECK(mine == want);
        if (mine != want) {
            std::printf("         参考: %s\n", want.c_str());
        }
        /* 前缀 + 分支必备字段: 有设备要报名字/版本/CU, 没设备要报原因 */
        if (d.available) {
            CHECK(mine.rfind("有: ", 0) == 0);
            CHECK(mine.find(!d.name.empty() ? d.name : std::string("(未命名设备)")) !=
                  std::string::npos);
            CHECK(mine.find(!d.version.empty() ? d.version : std::string("?")) !=
                  std::string::npos);
            CHECK(mine.find(" " + std::to_string(d.compute_units) + " CU") !=
                  std::string::npos);
            CHECK(mine.find('[') != std::string::npos && mine.find(']') != std::string::npos);
            if (!copyAvail) {   /* 有设备却仍在 CPU: 摘要必须说出来 */
                CHECK(mine.find("上下文不可用") != std::string::npos);
            }
            std::printf("  [ok]   有设备分支: 名字/版本/CU/上下文状态都在摘要里\n");
        } else {
            CHECK(mine.rfind("无: ", 0) == 0);
            CHECK(mine.size() > std::string("无: ").size() + 2);   /* 不是光一个"无" */
            CHECK(mine.find(d.error != nullptr ? d.error
                                              : "未探测到 GPU 型 OpenCL 设备") !=
                  std::string::npos);
            std::printf("  [ok]   没设备分支: 摘要带原因\n");
        }
    }
#endif

    /* ---------------- 3. "没编设备后端"文案与旧实现逐字一致 (除宏名) ---------------- */
    {
        const std::string mineNoBuild =
            std::string(RL::gpu::noDevicePrefix()) + RL::gpu::notCompiledReason();
        /* 旧 game 侧: "无: 本构建未启用 CHESS_ENABLE_OPENCL (纯 CPU 构建)" */
        std::string legacyNoBuild = mineNoBuild;
        const std::string newMacro = "RLCORE_ENABLE_OPENCL";
        const std::size_t at = legacyNoBuild.find(newMacro);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) {
            legacyNoBuild.replace(at, newMacro.size(), "CHESS_ENABLE_OPENCL");
        }
        std::printf("  没编设备时的文案: %s\n", mineNoBuild.c_str());
        CHECK(legacyNoBuild == "无: 本构建未启用 CHESS_ENABLE_OPENCL (纯 CPU 构建)");
        CHECK(std::string(RL::gpu::noDevicePrefix()) == "无: ");
        std::printf("  [ok]   文案与旧 game 侧一致, 唯一差异是宏名\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
