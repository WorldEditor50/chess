/*
 * ============================================================================
 *  test_rlcore_device.cpp - Tensor 设备维度 / data_copy 的测试 (T3)
 * ============================================================================
 *
 *  验收口径 (见 rlcore/docs/tensor_design_2026_12.md §6 T3):
 *    * CPU -> GPU -> CPU 往返**逐位相同** (float 精确比较, 不是近似);
 *    * 设备张量的元信息 (shape/numel/dtype/device) 与句柄正确, 主机侧访问响亮失败;
 *    * 不连续源 (transpose 视图) 上传时按行主序先连续化 —— 与 CPU 侧 contiguous() 逐位一致;
 *    * 缓冲统计 (data_copy::stats) 在释放后归零, 证明析构真的释放了设备内存。
 *
 *  没有可用设备时**显式跳过** (打印 [SKIP] 与原因), 并把"to(GPU) 必须响亮失败"
 *  这条负路径也断掉 —— 不让它变成静默通过。
 */
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "data_copy/device_buffer.h"

using rlcore::Device;
using rlcore::Shape;
using rlcore::Tensor;
using rlcore::data_copy::available;
using rlcore::data_copy::deviceName;

static int g_pass = 0;
static int g_fail = 0;
static int g_skip = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
            thrown = false;                                                     \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  期望抛出 %s: %s\n", __FILE__, __LINE__, \
                        #ExT, #expr);                                           \
        }                                                                       \
    } while (0)

/* 确定性填充: v[i] = (i % 997) * 0.25f - 100.0f (含负值与小数位, 便于暴露拷贝错位) */
static void fillKnown(Tensor &t)
{
    float *p = t.flat();
    const int64_t n = t.numel();
    for (int64_t i = 0; i < n; ++i) { p[i] = (float)(i % 997) * 0.25f - 100.0f; }
}

static bool sameBits(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    if (a.shape() != b.shape()) { return false; }
    const float *pa = a.flat();
    const float *pb = b.flat();
    return std::memcmp(pa, pb, (std::size_t)(a.numel() * 4)) == 0;
}

/* ---------------------------------------------------------------------------
 * 往返: 每个形状做一次 CPU -> GPU -> CPU, 逐位相同
 * ------------------------------------------------------------------------- */
static void testRoundTrip()
{
    std::printf("[1] CPU -> GPU -> CPU 逐位往返\n");

    struct Case { const char *name; Shape shape; };
    const std::vector<Case> cases = {
        {"19x1 (probe_alloc)", Shape{19, 1}},
        {"90x64 (probe_alloc)", Shape{90, 64}},
        {"8100x64 (probe_gemv 策略头)", Shape{8100, 64}},
        {"90x64x192 (probe_alloc 3 维)", Shape{90, 64, 192}},
        {"2x90x64", Shape{2, 90, 64}},
    };
    for (const auto &c : cases) {
        Tensor host(c.shape);
        fillKnown(host);

        Tensor dev = host.to(Device::GPU);
        CHECK(dev.valid());
        CHECK(dev.device() == Device::GPU);
        CHECK(dev.numel() == host.numel());
        CHECK(dev.shape() == host.shape());
        CHECK(dev.deviceHandle() != nullptr);
        CHECK(dev.version() == 0u);
        /* 主机侧访问设备张量必须响亮失败 */
        CHECK_THROWS(dev.data(), std::runtime_error);
        CHECK_THROWS(dev.flat(), std::runtime_error);
        CHECK_THROWS(dev.fill(0.0f), std::runtime_error);
        CHECK_THROWS(dev.clone(), std::runtime_error);

        Tensor back = dev.to(Device::CPU);
        CHECK(back.device() == Device::CPU);
        CHECK(sameBits(back, host));
        /* 逐元素也抽一遍首尾 (memcmp 之外的可读证据; 用 flat 以免 rank/下标个数不配) */
        CHECK(back.flat()[0] == host.flat()[0]);
        CHECK(back.flat()[back.numel() - 1] == host.flat()[host.numel() - 1]);

        /* 连续上传两次: 读数稳定 */
        Tensor dev2 = host.to(Device::GPU);
        CHECK(sameBits(dev2.to(Device::CPU), host));
        std::printf("  [ok] %-30s numel=%lld\n", c.name, (long long)host.numel());
    }
}

/* ---------------------------------------------------------------------------
 * 不连续源: transpose 视图上传前先连续化, 与 CPU contiguous() 逐位一致
 * ------------------------------------------------------------------------- */
static void testNonContiguousSource()
{
    std::printf("[2] 不连续源 (transpose 视图) 的上传\n");

    Tensor host{90, 64};
    fillKnown(host);
    Tensor view = host.transpose(0, 1);          /* 形状 (64,90), 不连续 */
    CHECK(!view.isContiguous());

    Tensor ref = view.contiguous();              /* 行主序基准 */
    Tensor dev = view.to(Device::GPU);
    CHECK(dev.device() == Device::GPU);
    CHECK((dev.shape() == Shape{64, 90}));
    CHECK(dev.isContiguous());
    Tensor back = dev.to(Device::CPU);
    CHECK(sameBits(back, ref));

    /* 设备张量的不连续视图: 元数据可用, 但连续化/回读按 T3 口径拒绝 */
    Tensor devView = dev.transpose(0, 1);
    CHECK((devView.shape() == Shape{90, 64}));
    CHECK(devView.sharesStorageWith(dev));
    CHECK_THROWS(devView.contiguous(), std::runtime_error);
    CHECK_THROWS(devView.to(Device::CPU), std::runtime_error);
}

/* ---------------------------------------------------------------------------
 * zeros(GPU) 与缓冲统计 (析构后设备内存应归零)
 * ------------------------------------------------------------------------- */
static void testZerosAndStats()
{
    std::printf("[3] zeros(GPU) 与 data_copy 统计\n");

    Tensor z = Tensor::zeros({90, 64}, rlcore::DType::F32, Device::GPU);
    CHECK(z.device() == Device::GPU);
    Tensor zc = z.to(Device::CPU);
    for (int i = 0; i < 90; ++i) {
        for (int j = 0; j < 64; ++j) { CHECK(zc.at(i, j) == 0.0f); }
    }

    /* 同一设备再 to() 一次: 共享, 不新分配 */
    const std::uint64_t allocBefore = [] {
        std::uint64_t a = 0, p = 0, c = 0;
        rlcore::data_copy::stats(&a, &p, &c);
        return c;
    }();
    Tensor z2 = z.to(Device::GPU);
    CHECK(z2.sharesStorageWith(z));
    const std::uint64_t allocAfter = [] {
        std::uint64_t a = 0, p = 0, c = 0;
        rlcore::data_copy::stats(&a, &p, &c);
        return c;
    }();
    CHECK(allocAfter == allocBefore);

    /* 释放所有设备张量后, 存活字节应回到 0 (证明析构走的是 releaseDevice) */
    {
        std::uint64_t live0 = 0, peak = 0, cnt = 0;
        rlcore::data_copy::stats(&live0, &peak, &cnt);
        CHECK(peak > 0);
        CHECK(cnt > 0);
    }
    z = Tensor();
    z2 = Tensor();
    zc = Tensor();
    std::uint64_t live = 1, peak = 0, cnt = 0;
    rlcore::data_copy::stats(&live, &peak, &cnt);
    CHECK(live == 0);
}

/* ---------------------------------------------------------------------------
 * 读数: 一次 90x64x192 的往返耗时与带宽 (单次样本, 只作量级参考)
 * ------------------------------------------------------------------------- */
static void reportBandwidth()
{
    std::printf("[4] 往返带宽读数 (单次样本)\n");

    Tensor host{90, 64, 192};
    fillKnown(host);
    const std::size_t mb = (std::size_t)(host.numel() * 4) / (1024 * 1024);
    const auto t0 = std::chrono::steady_clock::now();
    Tensor dev = host.to(Device::GPU);
    Tensor back = dev.to(Device::CPU);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(sameBits(back, host));
    const std::size_t bytes = (std::size_t)(host.numel() * 4);
    const double gbps = (bytes * 2.0 / 1e9) / (ms / 1000.0);
    std::printf("  [read] 90x64x192 (%zu MB): 往返 %.2f ms => %.2f GB/s (上传+回读)\n", mb, ms,
                gbps);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   /* 崩溃时也要能看到打到了哪一行 */
    std::printf("==== rlcore::Tensor 设备维度 / data_copy 测试 (T3) ====\n");

    if (!available()) {
        std::printf("  [SKIP] 无可用 OpenCL GPU 设备: %s\n",
                    rlcore::data_copy::lastError() != nullptr ? rlcore::data_copy::lastError()
                                                              : "unknown");
        /* 负路径: 没有设备时必须响亮失败, 而不是静默留在主机侧 */
        Tensor host{8, 8};
        CHECK_THROWS(host.to(Device::GPU), std::runtime_error);
        ++g_skip;
        std::printf("\n==== 结果: %d 通过 / %d 失败 / %d 跳过 ====\n", g_pass, g_fail, g_skip);
        return g_fail == 0 ? 0 : 1;
    }

    std::printf("  设备: %s\n", deviceName() != nullptr ? deviceName() : "<unknown>");
    testRoundTrip();
    testNonContiguousSource();
    testZerosAndStats();
    reportBandwidth();

    std::printf("\n==== 结果: %d 通过 / %d 失败 / %d 跳过 ====\n", g_pass, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
