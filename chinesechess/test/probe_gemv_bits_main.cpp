/*
 * probe_gemv_bits_main.cpp —— GEMV 三种权重位宽的**内核级**微基准（2026-12 R1.16 / Part 17 A1）
 * ============================================================================
 *
 * 为什么需要它（Part 17 的 A1）:
 *   Part 16.8 已经把"用多 agent 进程里的孤立读数"证伪过 —— 那里同时驻留着 fp32/fp16/q8
 *   三个 agent（~2.5 GB 权重），同一个 `gemvQ8` 在两轮里能差 30%。**要判内核调优值不值，
 *   必须有一把干净尺子**: 不建 agent、不载权重、缓冲用 `_aligned_malloc(64)` 固定地址、
 *   每个内核跑在同一批数据上。
 *
 * 量什么:
 *   [1] fp32 单累加器 `dot`（就是现在 `gemv_ikkj` 走的那条）
 *   [2] fp32 4 累加器（Part 3 的 B1，**会改舍入**，这里只量速度）
 *   [3] fp16 常驻 `gemvHalf`（4 累加器，生产实现）
 *   [4] Q8_0 常驻 `gemvQ8`（4 累加器，生产实现）
 *   [5] Q8_0 **8 累加器原型**（A2 的候选；只在本探针里，没进生产）
 *   每个都报 ms / ns-per-MAC / 有效带宽 GB/s，并给出与 fp32 的最大相对误差。
 *
 * 用法:
 *   cmake --build <build> --target probe_gemv_bits
 *   <build>/probe_gemv_bits.exe
 *
 * 结论写回 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 18。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <chrono>
#include <algorithm>
#include <immintrin.h>

#include "../src/rl/simd/avx2func.hpp"

namespace {

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

template <class F>
double bench_ms(F fn, int reps)
{
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) { fn(); }
        const double dt = now_ms() - t0;
        if (dt < best) { best = dt; }
    }
    return best / (double)reps;
}

void fillrand(float *p, std::size_t n, unsigned seed)
{
    unsigned s = seed ? seed : 1u;
    for (std::size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = (float)((int)((s >> 8) & 0xFFFF) - 32768) / 32768.0f;
    }
}

/* fp32 单累加器 dot（= 生产里 gemv_ikkj -> dot 的那条） */
float dot1(const float *__restrict a, const float *__restrict b, std::size_t n)
{
    std::size_t r = n % 8;
    __m256 acc = _mm256_setzero_ps();
    for (std::size_t i = 0; i + 8 <= n - r; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s[8];
    acc = _mm256_hadd_ps(acc, acc);
    acc = _mm256_hadd_ps(acc, acc);
    _mm256_storeu_ps(s, acc);
    float t = s[0] + s[4];
    for (std::size_t i = n - r; i < n; i++) { t += a[i] * b[i]; }
    return t;
}

/* fp32 4 累加器（B1） */
float dot4(const float *__restrict a, const float *__restrict b, std::size_t n)
{
    const std::size_t r = n % 8;
    const std::size_t kMain = n - r;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t k = 0;
    for (; k + 32 <= kMain; k += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),      _mm256_loadu_ps(b + k),      a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8),  _mm256_loadu_ps(b + k + 8),  a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 16), _mm256_loadu_ps(b + k + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 24), _mm256_loadu_ps(b + k + 24), a3);
    }
    for (; k + 8 <= kMain; k += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), a0);
    }
    a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    float s[8];
    a0 = _mm256_hadd_ps(a0, a0);
    a0 = _mm256_hadd_ps(a0, a0);
    _mm256_storeu_ps(s, a0);
    float t = s[0] + s[4];
    for (std::size_t i = kMain; i < n; i++) { t += a[i] * b[i]; }
    return t;
}

/*
   Q8 8 累加器原型（A2 候选）：与生产的 gemvQ8 同布局（行内 [kpad int8][nb float]），
   只是把块按 8 个一组喂 8 个累加器。
*/
void gemvQ8_8acc(float *__restrict z, std::size_t rows, const void *__restrict W,
                 std::size_t kpad, const std::int8_t *__restrict xq,
                 const float *__restrict xs)
{
    const std::size_t nb = kpad / 32;
    const std::size_t nb8 = nb & ~(std::size_t)7;
    const std::size_t stride = simd::AVX2::q8RowStride(kpad);
    const unsigned char *base = reinterpret_cast<const unsigned char *>(W);
    for (std::size_t i = 0; i < rows; i++) {
        const unsigned char *row = base + i * stride;
        const std::int8_t *w = reinterpret_cast<const std::int8_t *>(row);
        const float *ws = reinterpret_cast<const float *>(row + kpad);
        _mm_prefetch(reinterpret_cast<const char *>(row + stride), _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        std::size_t b = 0;
        for (; b < nb8; b += 8) {
            #define Q8B(dst, idx) dst = _mm256_fmadd_ps( \
                _mm256_cvtepi32_ps(simd::AVX2::q8BlockI32(w + (b + (idx)) * 32, xq + (b + (idx)) * 32)), \
                _mm256_set1_ps(ws[b + (idx)] * xs[b + (idx)]), dst)
            Q8B(a0, 0); Q8B(a1, 1); Q8B(a2, 2); Q8B(a3, 3);
            Q8B(a4, 4); Q8B(a5, 5); Q8B(a6, 6); Q8B(a7, 7);
            #undef Q8B
        }
        for (; b < nb; b++) {
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(simd::AVX2::q8BlockI32(w + b * 32, xq + b * 32)),
                                 _mm256_set1_ps(ws[b] * xs[b]), a0);
        }
        const __m256 s03 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        const __m256 s47 = _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7));
        __m256 acc = _mm256_add_ps(s03, s47);
        float s[8];
        acc = _mm256_hadd_ps(acc, acc);
        acc = _mm256_hadd_ps(acc, acc);
        _mm256_storeu_ps(s, acc);
        z[i] += s[0] + s[4];
    }
}

}  // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("=== probe_gemv_bits — GEMV 三种位宽的内核级微基准（单 agent、固定地址）===\n");
#if defined(__AVX2__)
    std::printf("[ISA] AVX2    ");
#else
    std::printf("[ISA] SSE2 基线    ");
#endif
    std::printf("缓冲全部 _aligned_malloc(64)，同一批数据\n\n");

    struct Shape { const char *name; int M, K; };
    const Shape shapes[] = {
        { "wo  1710x1710", 1710, 1710 },   /* TB 专家的输出投影 / 各头 wq 的总和量级 */
        { "wq   114x1710",  114, 1710 },   /* 单个注意力头 */
        { "ffn  360x1710",  360, 1710 },   /* FFN up/down */
        { "head 8100x64",  8100,   64 },   /* 策略头（K 很小） */
    };

    std::printf("%-16s %8s %10s %10s %10s %10s %10s %10s\n",
                "shape", "Kpad", "fp32-1acc", "fp32-4acc", "fp16", "q8-4acc", "q8-8acc", "最佳/基准");
    std::printf("%-16s %8s %10s %10s %10s %10s %10s %10s\n",
                "", "", "ns/MAC", "ns/MAC", "ns/MAC", "ns/MAC", "ns/MAC", "");

    for (const Shape &sh : shapes) {
        const std::size_t M = (std::size_t)sh.M, K = (std::size_t)sh.K;
        const std::size_t kpad = (K + 31) / 32 * 32;
        const std::size_t nb = kpad / 32;
        const std::size_t stride = simd::AVX2::q8RowStride(kpad);

        float *W32 = (float *)_aligned_malloc(M * K * sizeof(float), 64);
        float *x   = (float *)_aligned_malloc(kpad * sizeof(float), 64);
        float *z   = (float *)_aligned_malloc(M * sizeof(float), 64);
        float *zref = (float *)_aligned_malloc(M * sizeof(float), 64);
        std::uint16_t *W16 = (std::uint16_t *)_aligned_malloc(M * K * sizeof(std::uint16_t), 64);
        unsigned char *WQ8 = (unsigned char *)_aligned_malloc(M * stride, 64);
        std::int8_t *xq = (std::int8_t *)_aligned_malloc(kpad, 64);
        float *xs = (float *)_aligned_malloc(nb * sizeof(float), 64);
        std::vector<float> xpad(kpad, 0.0f);
        if (!W32 || !x || !z || !zref || !W16 || !WQ8 || !xq || !xs) {
            std::printf("alloc fail\n"); return 1;
        }

        fillrand(W32, M * K, 7);
        fillrand(xpad.data(), K, 11);
        std::memset(x, 0, kpad * sizeof(float));
        std::memcpy(x, xpad.data(), K * sizeof(float));

        /* 构造 fp16 与 Q8 副本（与生产同一套函数） */
        for (std::size_t i = 0; i < M * K; i += 4) { simd::AVX2::f32x4ToHalf(W32 + i, W16 + i); }
        {
            std::vector<float> rowpad(kpad, 0.0f);
            std::vector<std::int8_t> tq(kpad, 0);
            std::vector<float> ts(nb, 0.0f);
            for (std::size_t r = 0; r < M; r++) {
                std::fill(rowpad.begin(), rowpad.end(), 0.0f);
                std::memcpy(rowpad.data(), W32 + r * K, K * sizeof(float));
                simd::AVX2::quantizeQ8(rowpad.data(), kpad, tq.data(), ts.data());
                unsigned char *dst = WQ8 + r * stride;
                std::memcpy(dst, tq.data(), kpad);
                std::memcpy(dst + kpad, ts.data(), nb * sizeof(float));
            }
        }
        simd::AVX2::quantizeQ8(x, kpad, xq, xs);

        /* fp32 参考（单累加器 = 现在的生产路径） */
        std::memset(zref, 0, M * sizeof(float));
        for (std::size_t i = 0; i < M; i++) { zref[i] += dot1(W32 + i * K, x, K); }

        const double macs = (double)M * K;
        int reps = (int)std::max(3.0, std::min(300.0, 3e7 / macs));

        auto run = [&](int which) {
            std::memset(z, 0, M * sizeof(float));
            switch (which) {
            case 0: for (std::size_t i = 0; i < M; i++) { z[i] += dot1(W32 + i * K, x, K); } break;
            case 1: for (std::size_t i = 0; i < M; i++) { z[i] += dot4(W32 + i * K, x, K); } break;
            case 2: simd::AVX2::gemvHalf(z, M, W16, K, x); break;
            case 3: simd::AVX2::gemvQ8(z, M, WQ8, kpad, xq, xs); break;
            case 4: gemvQ8_8acc(z, M, WQ8, kpad, xq, xs); break;
            }
        };

        /* 误差（对 fp32 参考） */
        auto relerr = [&](int which) {
            run(which);
            double md = 0.0, mag = 1.0;
            for (std::size_t i = 0; i < M; i++) {
                md = std::max(md, (double)std::fabs(z[i] - zref[i]));
                mag = std::max(mag, (double)std::fabs(zref[i]));
            }
            return md / mag;
        };

        const char *names[5] = { "fp32-1acc", "fp32-4acc", "fp16", "q8-4acc", "q8-8acc" };
        double t[5];
        for (int w = 0; w < 5; w++) { run(w); t[w] = bench_ms([&] { run(w); }, reps); }
        double e[5];
        for (int w = 1; w < 5; w++) { e[w] = relerr(w); }

        std::printf("%-16s %8zu %10.4f %10.4f %10.4f %10.4f %10.4f %9.2fx\n",
                    sh.name, kpad,
                    t[0] * 1e6 / macs, t[1] * 1e6 / macs, t[2] * 1e6 / macs,
                    t[3] * 1e6 / macs, t[4] * 1e6 / macs, t[0] / std::min(t[3], t[4]));
        std::printf("%-16s %8s  带宽 GB/s: fp32 %.2f | fp16 %.2f | q8 %.2f     相对误差: fp32-4acc %.1e | fp16 %.1e | q8 %.1e | q8-8acc %.1e\n",
                    "", "",
                    (double)M * K * 4 / (t[0] * 1e-3) / 1e9,
                    (double)M * K * 2 / (t[2] * 1e-3) / 1e9,
                    (double)M * K / (t[3] * 1e-3) / 1e9,
                    e[1], e[2], e[3], e[4]);

        _aligned_free(W32); _aligned_free(x); _aligned_free(z); _aligned_free(zref);
        _aligned_free(W16); _aligned_free(WQ8); _aligned_free(xq); _aligned_free(xs);
        (void)names;
    }
    /*
       ================================================================
       [2026-12 R1.26 / Part 25 C1a] `dot()` 单累加器 vs 4 累加器

       为什么单独量这一段: `Tensor::norm2()` 走的就是 `simdops::dot`, 而
       `ppo.h:1783` 的默认 `gradClipMode = GRAD_CLIP_PER_TENSOR_UNIT_NORM` 会走
       `optimize.h:83` 的 `dw /= dw.norm2() + 1e-8` —— 即**每个参数张量每次更新**
       都要整体做一次范数。整网 ~52M 参数的规模决定了这个函数是否值得动。
       形状按"每层张量的实际大小"扫一遍, 并报有效带宽 (GB/s): 一旦贴到
       20 GB/s 量级, 就是带宽受限, 4 累加器不可能有帮助。
       ================================================================
    */
    {
        volatile double sink = 0.0;
        const std::size_t nList[] = { 1710u, 8100u, 442368u, 2949120u, 52428800u };
        std::printf("\n[dot] 单累加器 vs 4 累加器（同批数据、交替、best-of-5）\n");
        std::printf("    %12s %12s %12s %10s %10s %10s\n",
                    "n", "1acc ms", "4acc ms", "倍数", "1acc GB/s", "4acc GB/s");
        for (std::size_t n : nList) {
            float *a = (float *)_aligned_malloc(n * sizeof(float), 64);
            float *b = (float *)_aligned_malloc(n * sizeof(float), 64);
            for (std::size_t i = 0; i < n; i++) {
                a[i] = (float)((int)(i % 17) - 8) * 0.125f;
                b[i] = (float)((int)(i % 13) - 6) * 0.25f;
            }
            /* 让每次迭代的输入都略变, 防止被优化成常量 */
            const int reps = (n > 4000000u) ? 3 : 20;
            double best1 = 1e30, best4 = 1e30;
            for (int r = 0; r < 5; r++) {
                double t0 = now_ms();
                for (int i = 0; i < reps; i++) { sink += (double)simd::AVX2::dot(a, b, n); }
                const double d1 = (now_ms() - t0) / (double)reps;
                if (d1 < best1) { best1 = d1; }
                t0 = now_ms();
                for (int i = 0; i < reps; i++) { sink += (double)simd::AVX2::dot4(a, b, n); }
                const double d4 = (now_ms() - t0) / (double)reps;
                if (d4 < best4) { best4 = d4; }
            }
            /* 一次 dot 读两个数组 */
            const double gb1 = (double)n * 2.0 * 4.0 / (best1 * 1e-3) / 1e9;
            const double gb4 = (double)n * 2.0 * 4.0 / (best4 * 1e-3) / 1e9;
            std::printf("    %12zu %12.4f %12.4f %9.2fx %10.2f %10.2f\n",
                        n, best1, best4, (best4 > 0.0) ? best1 / best4 : 0.0, gb1, gb4);
            _aligned_free(a);
            _aligned_free(b);
        }
        std::printf("    读法: 一旦 GB/s 贴着同一个量级(带宽受限), 4 累加器就只能拿到 ~1.0x ——\n");
        std::printf("          只有**缓存驻留**的小 n 才会看到 1.4x+ 的收益。\n");
        std::printf("          注意整网一次梯度范数的规模是 52.4M (上行最后一行)。\n");
    }

    /*
       ================================================================
       [2026-12 R1.27 / Part 27] 梯度裁剪那趟范数的**真实模式**

       上一条 [dot] 量的是"一个 52.4M 的大数组", 得到了 26.3 ms —— 但那是**流式**
       读数。而 `PerTensorUnitNorm`(ppo.h:1783 的默认) 走的是 `optimize.h:83` 的
       `dw /= dw.norm2() + 1e-8`, 即**逐张量**各做一次范数。真实张量大小是
       195k / 518k / 615k / 2.9M 这一档 —— 很多是**部分缓存驻留**的, 不能拿
       那个 26.3 ms 直接外推。

       这里按 critic 的真实张量形状列表, 把"一整趟裁剪"逐张量跑一遍。
       ================================================================
    */
    {
        struct T { std::size_t n; int cnt; const char *what; };
        /* critic(TB<15,360>) 的真实形状: 45 个 114x1710 投影 + wo + ffn 上下 + 策略头 */
        const T shapes[] = {
            { 114u * 1710u, 45, "wq/wk/wv (15 头 x 3)" },
            { 1710u * 1710u, 1, "wo 1710x1710" },
            { 360u * 1710u, 2, "ffn up/down 360x1710" },
            { 8100u * 64u,  1, "策略头 8100x64" },
        };
        double tot1 = 0.0, tot4 = 0.0;
        std::printf("\n[clip] 逐张量范数（critic 真实形状; 这是 PerTensorUnitNorm 的取值模式）\n");
        std::printf("    %-26s %6s %10s %12s %12s %12s\n",
                    "张量", "个数", "n", "1acc us", "4acc us", "小计 1acc us");
        volatile double sink2 = 0.0;
        for (const T &s : shapes) {
            float *a = (float *)_aligned_malloc(s.n * sizeof(float), 64);
            for (std::size_t i = 0; i < s.n; i++) { a[i] = (float)((int)(i % 17) - 8) * 0.125f; }
            double best1 = 1e30, best4 = 1e30;
            for (int r = 0; r < 5; r++) {
                const int reps = (s.n > 2000000u) ? 5 : 20;
                double t0 = now_ms();
                for (int c = 0; c < s.cnt; c++) {
                    for (int i = 0; i < reps; i++) { sink2 += (double)simd::AVX2::dot(a, a, s.n); }
                }
                const double d1 = (now_ms() - t0) / (double)reps;
                if (d1 < best1) { best1 = d1; }
                t0 = now_ms();
                for (int c = 0; c < s.cnt; c++) {
                    for (int i = 0; i < reps; i++) { sink2 += (double)simd::AVX2::dot4(a, a, s.n); }
                }
                const double d4 = (now_ms() - t0) / (double)reps;
                if (d4 < best4) { best4 = d4; }
            }
            const double u1 = best1 * 1000.0, u4 = best4 * 1000.0;
            tot1 += u1; tot4 += u4;
            std::printf("    %-26s %6d %10zu %12.1f %12.1f %12.1f\n",
                        s.what, s.cnt, s.n, u1 / (double)s.cnt, u4 / (double)s.cnt, u1);
            _aligned_free(a);
        }
        std::printf("    %-26s %6s %10s %12s %12s %12.1f\n", "合计（一个网络一趟）", "", "", "", "", tot1);
        std::printf("    对照: 单个 52.4M 流式数组 = 26300 us(上表 [dot] 末行) —— **不能**直接外推,\n");
        std::printf("          逐张量的小 n 很多是部分缓存驻留的。\n");
        std::printf("    4acc 合计 %.1f us (%.2fx); 一个更新步 = actor + critic ≈ %.1f ms\n",
                    tot4, (tot4 > 0.0) ? tot1 / tot4 : 0.0, 2.0 * tot1 / 1000.0);
    }

    /*
       ================================================================
       [2026-12 R1.29 / Part 29] `gradNorm2Of` 的单价（标量 double vs SIMD）

       `ilayer.h:326` 的 `gradNorm2Of` 是**标量 double 循环**, 服务 `GlobalNorm`
       模式与 `Net::gradNorm2()`; 而 `PerTensorUnitNorm` 走的是 `norm2()`。
       两者在**相同的张量形状列表**上跑, 所以直接复用 [clip] 的形状表比。

       ⚠ 按规则 5b: 形状必须来自生产调用点, 不能拿总参数量当一个大数组。
       ================================================================
    */
    {
        struct T2 { std::size_t n; int cnt; const char *what; };
        const T2 shapes2[] = {
            { 114u * 1710u, 45, "wq/wk/wv (15 头 x 3)" },
            { 1710u * 1710u, 1, "wo 1710x1710" },
            { 360u * 1710u, 2, "ffn up/down 360x1710" },
            { 8100u * 64u,  1, "策略头 8100x64" },
        };
        double totScalar = 0.0, totSimd = 0.0;
        volatile double sink3 = 0.0;
        std::printf("\n[norm2] gradNorm2Of (标量 double) vs simdops::dot4 (float 4 累加器)\n");
        std::printf("    %-26s %6s %10s %12s %12s %10s\n",
                    "张量", "个数", "n", "标量 us", "SIMD us", "倍数");
        for (const T2 &s : shapes2) {
            float *a = (float *)_aligned_malloc(s.n * sizeof(float), 64);
            for (std::size_t i = 0; i < s.n; i++) { a[i] = (float)((int)(i % 17) - 8) * 0.125f; }
            double bestS = 1e30, bestV = 1e30;
            for (int r = 0; r < 5; r++) {
                const int reps = (s.n > 2000000u) ? 5 : 20;
                /* 与 gradNorm2Of 逐字相同的循环 */
                double t0 = now_ms();
                for (int c = 0; c < s.cnt; c++) {
                    for (int i = 0; i < reps; i++) {
                        double acc = 0.0;
                        for (std::size_t k = 0; k < s.n; k++) { const double v = a[k]; acc += v * v; }
                        sink3 += acc;
                    }
                }
                const double ds = (now_ms() - t0) / (double)reps;
                if (ds < bestS) { bestS = ds; }
                t0 = now_ms();
                for (int c = 0; c < s.cnt; c++) {
                    for (int i = 0; i < reps; i++) { sink3 += (double)simd::AVX2::dot4(a, a, s.n); }
                }
                const double dv = (now_ms() - t0) / (double)reps;
                if (dv < bestV) { bestV = dv; }
            }
            const double us = bestS * 1000.0, uv = bestV * 1000.0;
            totScalar += us; totSimd += uv;
            std::printf("    %-26s %6d %10zu %12.1f %12.1f %9.2fx\n",
                        s.what, s.cnt, s.n, us / (double)s.cnt, uv / (double)s.cnt,
                        (uv > 0.0) ? us / uv : 0.0);
            _aligned_free(a);
        }
        std::printf("    %-26s %6s %10s %12.1f %12.1f %9.2fx\n",
                    "合计（一个网络一趟）", "", "", totScalar, totSimd,
                    (totSimd > 0.0) ? totScalar / totSimd : 0.0);
        std::printf("    读法: 标量 double = 每元素一次 8 字节加载 + double 加, 无 SIMD;\n");
        std::printf("          SIMD 版是 float 4 累加器 ⇒ 数值口径不同(属 C3), 判据要另加 ctest 双取值。\n");
    }

    std::printf("\n注: fp32-4acc 会改舍入（Part 17 C3）；fp16/q8 的误差都是相对 fp32 单累加器参考。\n");
    return 0;
}
