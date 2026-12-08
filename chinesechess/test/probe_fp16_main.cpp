/*
 * probe_fp16_main.cpp — P1' 验证：FP16（半精度）权重存储的收益与代价
 *
 * 为什么需要它（chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3 P1'）:
 *   P1' 的建议是"权重/优化器状态用 half 存储、FP32 运算"（FluidX3D 的 FP16S 套路）。
 *   它声称的收益只有一条：**存储与带宽减半**（算力不变）。这个探针在真实形状上量:
 *     [1] fp32 存储 vs fp16 存储的 GEMV 速率（CPU，AVX2+F16C；64 样本）
 *     [2] fp16 量化的**数值漂移**（vs double 参考；训练容差判据）
 *     [3] 真实权重文件（weights/ppomcts_agent.dat_actor）的读取速率 ⇒ 半精度文件
 *         体积/解码字节减半的**加载时间**估计
 *
 * 口径: 读数随机器漂（chinesechess/docs/seq_transformer_design.md §8.4）；只比同一轮内的比值。
 * 运行: cmake --build <build> --target probe_fp16 && <build>\probe_fp16.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#include <immintrin.h>

static double nowUs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::micro>(steady_clock::now() - t0).count();
}

static double medianOf(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* float -> half（RNE；权重域内足够；溢出到 ±inf、下溢到 0） */
static std::uint16_t f32ToF16(float f)
{
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t exp = (x >> 23) & 0xFFu;
    const std::uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (std::uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    }
    std::int32_t e = (std::int32_t)exp - 127 + 15;
    if (e <= 0) { return (std::uint16_t)sign; }
    if (e >= 31) { return (std::uint16_t)(sign | 0x7C00u); }
    std::uint32_t m16 = mant >> 13;
    const std::uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m16 & 1u))) {
        m16++;
        if (m16 == 0x400u) { m16 = 0; e++; if (e >= 31) { return (std::uint16_t)(sign | 0x7C00u); } }
    }
    return (std::uint16_t)(sign | ((std::uint32_t)e << 10) | m16);
}

static float f16ToF32(std::uint16_t h)
{
    const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t x = 0;
    if (exp == 0) {
        x = sign;   /* 下溢到 0（权重域内可接受） */
    } else if (exp == 0x1Fu) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

/* fp32 存储的 GEMV 行（单位步长，AVX2/FMA） */
static float gemvRowFp32(const float *wrow, const float *x, std::size_t k)
{
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wrow + i), _mm256_loadu_ps(x + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < k; i++) { out += wrow[i] * x[i]; }
    return out;
}

/* fp16 存储的 GEMV 行（F16C 硬件转换 + FMA；权重数据减半） */
static float gemvRowFp16(const std::uint16_t *wrow, const float *x, std::size_t k)
{
    __m256 acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i *)(wrow + i));
        const __m256 wf = _mm256_cvtph_ps(h);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < k; i++) { out += f16ToF32(wrow[i]) * x[i]; }
    return out;
}

static float f32ToF16toF32(float f) { return f16ToF32(f32ToF16(f)); }

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_fp16: FP16 权重存储的收益与代价（P1' 验证） ===\n");
    std::printf("  指令集: %s\n", "AVX2+F16C（/arch:AVX2 构建）");

    struct Shape { const char *name; std::size_t m, k; };
    const Shape shapes[] = {
        { "1710x1710", 1710, 1710 },
        { "360x1710",  360, 1710 },
        { "1710x360",  1710, 360 },
        { "8100x64",   8100, 64 },
    };
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    std::printf("\n  [1] 带宽：fp32 存储 vs fp16 存储的 GEMV（64 样本，行主序，单位步长）\n");
    for (const Shape &s : shapes) {
        std::vector<float> w(s.m * s.k), x(64 * s.k);
        for (auto &v : w) { v = uni(rng); }
        for (auto &v : x) { v = uni(rng); }
        std::vector<std::uint16_t> w16(w.size());
        for (std::size_t i = 0; i < w.size(); i++) { w16[i] = f32ToF16(w[i]); }

        std::vector<double> t32, t16;
        for (int r = 0; r < 2; r++) {
            const double t0 = nowUs();
            volatile float acc = 0.0f;
            for (std::size_t smp = 0; smp < 64; smp++) {
                const float *xs = x.data() + smp * s.k;
                for (std::size_t row = 0; row < s.m; row++) {
                    acc += gemvRowFp32(w.data() + row * s.k, xs, s.k);
                }
            }
            (void)acc;
            t32.push_back(nowUs() - t0);
        }
        for (int r = 0; r < 2; r++) {
            const double t0 = nowUs();
            volatile float acc = 0.0f;
            for (std::size_t smp = 0; smp < 64; smp++) {
                const float *xs = x.data() + smp * s.k;
                for (std::size_t row = 0; row < s.m; row++) {
                    acc += gemvRowFp16(w16.data() + row * s.k, xs, s.k);
                }
            }
            (void)acc;
            t16.push_back(nowUs() - t0);
        }
        const double t32m = medianOf(t32), t16m = medianOf(t16);
        const double bytes32 = (double)(s.m * s.k) * 4.0 * 64.0 / 1048576.0;
        const double bytes16 = (double)(s.m * s.k) * 2.0 * 64.0 / 1048576.0;
        std::printf("      %-10s fp32 %8.1f ms (%.1f GB/s) | fp16 %8.1f ms (%.1f GB/s) | 加速 %.2fx\n",
                    s.name, t32m / 1000.0, bytes32 / (t32m / 1e6) / 1024.0, t16m / 1000.0,
                    bytes16 / (t16m / 1e6) / 1024.0, t32m / t16m);
    }

    std::printf("\n  [2] 精度：fp16 量化后的输出漂移（vs double 参考；8 样本 × 每个 shape 前 128 行）\n");
    double worstAll = 0.0;
    for (const Shape &s : shapes) {
        std::vector<float> w(s.m * s.k), x(8 * s.k);
        for (auto &v : w) { v = uni(rng); }
        for (auto &v : x) { v = uni(rng); }
        std::vector<std::uint16_t> w16(w.size());
        for (std::size_t i = 0; i < w.size(); i++) { w16[i] = f32ToF16(w[i]); }
        double worst = 0.0;
        for (std::size_t smp = 0; smp < 8; smp++) {
            const float *xs = x.data() + smp * s.k;
            for (std::size_t row = 0; row < 128 && row < s.m; row++) {
                double ref = 0.0;
                for (std::size_t kk = 0; kk < s.k; kk++) { ref += (double)w[row * s.k + kk] * xs[kk]; }
                const float got = gemvRowFp16(w16.data() + row * s.k, xs, s.k);
                worst = std::max(worst, std::fabs(ref - (double)got) / (1.0 + std::fabs(ref)));
            }
        }
        worstAll = std::max(worstAll, worst);
        std::printf("      %-10s 最大 |diff|/(1+|ref|) = %.2e\n", s.name, worst);
    }
    std::printf("      ⇒ 这是 half 的固有精度（2^-10 ≈ 1e-3/权重，1710 项求和后放大到 1e-3~1e-2）；\n"
                "         P1' 是否落地取决于 **A/B 训练漂移**，不是本探针的通过/不通过\n");

    std::printf("\n  [3] 真实权重文件的读取速率（weights/ppomcts_agent.dat_actor）\n");
    {
        const char *path = "weights/ppomcts_agent.dat_actor";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::printf("      (找不到 %s —— 从仓库根目录运行)\n", path);
        } else {
            const std::streamoff n = f.tellg();
            f.seekg(0, std::ios::beg);
            std::vector<char> buf((std::size_t)n);
            const double t0 = nowUs();
            f.read(buf.data(), n);
            const double t = nowUs() - t0;
            const double mb = (double)n / 1048576.0;
            std::printf("      %s: %.1f MB, 读入 %.1f ms = %.0f MB/s\n", path, mb, t / 1000.0,
                        mb / (t / 1e6));
            std::printf("      ⇒ 若权重以 half 存储（FP16S 套路），文件与 base64 解码字节都减半"
                        "⇒ 同一加载路径时间**约减半**（估计；解码/CRC 也是字节流）\n");
        }
    }

    /* f16ToF32 的往返自检（量化-反量化只保留 10 位尾数） */
    {
        const float v[] = { 0.0f, 1.0f, -2.5f, 0.1f, 1234.5f, -0.001f };
        double worst = 0.0;
        for (float f : v) {
            worst = std::max(worst, std::fabs((double)f - (double)f32ToF16toF32(f)) / (1.0 + std::fabs((double)f)));
        }
        std::printf("\n  [4] 量化往返自检（6 个值）: 最大相对误差 %.2e\n", worst);
        return worst <= 1e-3 ? 0 : 1;
    }
}
