/*
 * probe_rmsprop_exact_main.cpp — `Optimize::RMSProp` 的**逐位对拍 + 计时**闸门
 *
 * 背景（台账 G36）：`PPO::trainStep` = 7114 ms/步，其中 **97.6% 是优化器**
 * （`applyGradients` = 6941 ms；前向 60 ms、反向 108 ms）。网络是 52.4 M 参数的
 * TB 专家骨干，于是 RMSProp 每步要处理 3 组张量（w/v/g）× ~104 M 个元素。
 *
 * 定位到根因：`Optimize::RMSProp` 的内层循环写成 `v[i] = ...; w[i] = ...;`，
 * 而 `Tensor::operator[]` 是 `flat()[i]`，`flat()` 是**非内联**函数（要查连续性、
 * 否则抛异常）⇒ 每个元素 6 次函数调用。实测约 66 ns/元素，比应有的 ~1 ns 慢 ~60×。
 *
 * 本探针存在的意义：修这个热点**必须逐位不变**（训练可复现）。
 *   mode golden : 用当前实现跑 3 步（clipGrad 开/关各一组），把 w/v 写进
 *                 `rmsprop_golden.bin`，并打印 FNV-1a 指纹与耗时
 *   mode check  : 重算并与 golden 逐位比较（max|Δ| 必须为 0、指纹相等），同时报耗时
 * 于是"改了内层循环但数值一位没变"是**可复跑的读数**，不是口头保证（规则 2/4）。
 *
 * 运行: cmake --build <build> --target probe_rmsprop_exact
 *       <build>\probe_rmsprop_exact.exe golden   # 改之前跑一次
 *       <build>\probe_rmsprop_exact.exe check    # 改之后跑
 */
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "rl/optimize.h"
#include "rl/tensor.hpp"

namespace {

constexpr std::size_t kN = 1710u * 1710u;   /* TB 专家的 Wq 层大小 (生产形状) */
const char *kGolden = "rmsprop_golden.bin";

std::uint64_t fnv1a(const float *p, std::size_t n)
{
    std::uint64_t h = 1469598103934665603ull;
    const unsigned char *b = reinterpret_cast<const unsigned char *>(p);
    for (std::size_t i = 0; i < n * sizeof(float); ++i) {
        h ^= (std::uint64_t)b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void fillDet(std::vector<float> &v, unsigned seed, float lo, float hi)
{
    std::uint64_t s = seed;
    for (float &x : v) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = (double)((s >> 11) & ((1ull << 53) - 1)) / (double)(1ull << 53);
        x = (float)((double)lo + ((double)hi - (double)lo) * u);
    }
}

struct Case
{
    const char *name;
    bool clip;
};

/* 跑 3 步优化器（与训练里同一个入口），返回耗时毫秒 */
double runSteps(bool clip, RL::Tensor &w, RL::Tensor &v, RL::Tensor &g, int steps)
{
    using CLK = std::chrono::steady_clock;
    const auto t0 = CLK::now();
    for (int i = 0; i < steps; ++i) {
        RL::Optimize::RMSProp(w, v, g, 0.001f, 0.9f, 0.0f, clip);
    }
    return std::chrono::duration<double, std::milli>(CLK::now() - t0).count() / (double)steps;
}

/* Adam 同样有"每元素 6 次 flat()"的写法 ⇒ 一并量+对拍 */
double runAdamSteps(bool clip, RL::Tensor &w, RL::Tensor &v, RL::Tensor &m, RL::Tensor &g,
                    int steps)
{
    using CLK = std::chrono::steady_clock;
    const auto t0 = CLK::now();
    float a_ = 1.0f, b_ = 1.0f;
    for (int i = 0; i < steps; ++i) {
        RL::Optimize::Adam(w, v, m, g, a_, b_, 0.001f, 0.9f, 0.999f, 0.0f, clip);
        a_ *= 0.9f;
        b_ *= 0.999f;
    }
    return std::chrono::duration<double, std::milli>(CLK::now() - t0).count() / (double)steps;
}

}  // namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string mode = (argc > 1) ? argv[1] : "golden";
    std::printf("=== probe_rmsprop_exact [%s]: n=%zu (1710×1710) ===\n", mode.c_str(), kN);

    const Case cases[2] = {{"clipGrad=true ", true}, {"clipGrad=false", false}};
    /* 两组用例各自的 golden: w/v 各 kN 个 float */
    std::vector<std::vector<float>> goldW, goldV;

    if (mode == "golden") {
        FILE *f = std::fopen(kGolden, "wb");
        if (f == nullptr) { std::printf("无法写 %s\n", kGolden); return 1; }
        const std::uint32_t n32 = (std::uint32_t)kN;
        std::fwrite(&n32, sizeof(n32), 1, f);
        for (const Case &c : cases) {
            std::vector<float> wv(kN), vv(kN), gv(kN), mv(kN);
            fillDet(wv, 0x1234u + (c.clip ? 1u : 0u), -0.5f, 0.5f);
            fillDet(vv, 0x5678u + (c.clip ? 1u : 0u), 0.0f, 1.0f);
            fillDet(gv, 0x9ABCu + (c.clip ? 1u : 0u), -1.0f, 1.0f);
            fillDet(mv, 0xDEF0u + (c.clip ? 1u : 0u), -0.1f, 0.1f);
            RL::Tensor w = RL::Tensor::fromHost(wv.data(), RL::Shape{(int)kN, 1}).clone();
            RL::Tensor v = RL::Tensor::fromHost(vv.data(), RL::Shape{(int)kN, 1}).clone();
            RL::Tensor g = RL::Tensor::fromHost(gv.data(), RL::Shape{(int)kN, 1}).clone();
            const double ms = runSteps(c.clip, w, v, g, 3);
            std::fwrite(w.data(), sizeof(float), kN, f);
            std::fwrite(v.data(), sizeof(float), kN, f);
            std::printf("  [%s] %.1f ms/步, w FNV=%016llx, v FNV=%016llx\n", c.name, ms,
                        (unsigned long long)fnv1a(w.data(), kN),
                        (unsigned long long)fnv1a(v.data(), kN));
            /* Adam：同一个 golden 文件里接着两组 */
            RL::Tensor w2 = RL::Tensor::fromHost(wv.data(), RL::Shape{(int)kN, 1}).clone();
            RL::Tensor v2 = RL::Tensor::fromHost(vv.data(), RL::Shape{(int)kN, 1}).clone();
            RL::Tensor g2 = RL::Tensor::fromHost(gv.data(), RL::Shape{(int)kN, 1}).clone();
            RL::Tensor m2 = RL::Tensor::fromHost(mv.data(), RL::Shape{(int)kN, 1}).clone();
            const double msA = runAdamSteps(c.clip, w2, v2, m2, g2, 3);
            std::fwrite(w2.data(), sizeof(float), kN, f);
            std::fwrite(v2.data(), sizeof(float), kN, f);
            std::printf("  [Adam %s] %.1f ms/步, w FNV=%016llx, v FNV=%016llx\n", c.name, msA,
                        (unsigned long long)fnv1a(w2.data(), kN),
                        (unsigned long long)fnv1a(v2.data(), kN));
        }
        std::fclose(f);
        std::printf("  已写 %s（%zu 个 float × 2 用例 × (w,v)）\n", kGolden, kN);
        return 0;
    }

    /* ---- check: 与 golden 逐位比较 + 计时 ---- */
    FILE *f = std::fopen(kGolden, "rb");
    if (f == nullptr) { std::printf("找不到 %s，先跑 golden 模式\n", kGolden); return 1; }
    std::uint32_t n32 = 0;
    if (std::fread(&n32, sizeof(n32), 1, f) != 1 || n32 != (std::uint32_t)kN) {
        std::printf("golden 尺寸不符 (n=%u, 期望 %zu)\n", n32, kN);
        std::fclose(f);
        return 1;
    }
    int failures = 0;
    auto compareOne = [&](const char *tag, RL::Tensor &w, RL::Tensor &v, const float *gw,
                          const float *gv, double ms) {
        double dw = 0.0, dv = 0.0;
        for (std::size_t i = 0; i < kN; ++i) {
            dw = std::max(dw, std::fabs((double)w.data()[i] - (double)gw[i]));
            dv = std::max(dv, std::fabs((double)v.data()[i] - (double)gv[i]));
        }
        const bool bitW = std::memcmp(w.data(), gw, kN * sizeof(float)) == 0;
        const bool bitV = std::memcmp(v.data(), gv, kN * sizeof(float)) == 0;
        std::printf("  [%s] %.1f ms/步 | w 逐位相同=%d (max|Δ|=%.3g) | v 逐位相同=%d (max|Δ|=%.3g)\n",
                    tag, ms, (int)bitW, dw, (int)bitV, dv);
        std::printf("        w FNV=%016llx (golden %016llx)\n",
                    (unsigned long long)fnv1a(w.data(), kN),
                    (unsigned long long)fnv1a(gw, kN));
        if (!bitW || !bitV) { ++failures; }
    };
    for (const Case &c : cases) {
        std::vector<float> gw(kN), gv(kN), gwA(kN), gvA(kN);
        if (std::fread(gw.data(), sizeof(float), kN, f) != kN ||
            std::fread(gv.data(), sizeof(float), kN, f) != kN ||
            std::fread(gwA.data(), sizeof(float), kN, f) != kN ||
            std::fread(gvA.data(), sizeof(float), kN, f) != kN) {
            std::printf("golden 读取失败\n");
            std::fclose(f);
            return 1;
        }
        std::vector<float> wv(kN), vv(kN), gvv(kN), mv(kN);
        fillDet(wv, 0x1234u + (c.clip ? 1u : 0u), -0.5f, 0.5f);
        fillDet(vv, 0x5678u + (c.clip ? 1u : 0u), 0.0f, 1.0f);
        fillDet(gvv, 0x9ABCu + (c.clip ? 1u : 0u), -1.0f, 1.0f);
        fillDet(mv, 0xDEF0u + (c.clip ? 1u : 0u), -0.1f, 0.1f);
        RL::Tensor w = RL::Tensor::fromHost(wv.data(), RL::Shape{(int)kN, 1}).clone();
        RL::Tensor v = RL::Tensor::fromHost(vv.data(), RL::Shape{(int)kN, 1}).clone();
        RL::Tensor g = RL::Tensor::fromHost(gvv.data(), RL::Shape{(int)kN, 1}).clone();
        const double ms = runSteps(c.clip, w, v, g, 3);
        compareOne(c.name, w, v, gw.data(), gv.data(), ms);

        RL::Tensor w2 = RL::Tensor::fromHost(wv.data(), RL::Shape{(int)kN, 1}).clone();
        RL::Tensor v2 = RL::Tensor::fromHost(vv.data(), RL::Shape{(int)kN, 1}).clone();
        RL::Tensor g2 = RL::Tensor::fromHost(gvv.data(), RL::Shape{(int)kN, 1}).clone();
        RL::Tensor m2 = RL::Tensor::fromHost(mv.data(), RL::Shape{(int)kN, 1}).clone();
        const double msA = runAdamSteps(c.clip, w2, v2, m2, g2, 3);
        compareOne((std::string("Adam ") + c.name).c_str(), w2, v2, gwA.data(), gvA.data(), msA);
    }
    std::fclose(f);
    std::printf("\n==== %s ====\n", failures == 0 ? "逐位相同 (PASS)" : "**不等 (FAIL)**");
    return failures == 0 ? 0 : 1;
}
