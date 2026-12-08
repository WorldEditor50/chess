/*
 * probe_llm_asm_cpu_main.cpp - 借鉴评估用的 CPU 内核配对探针（**未接 CMake，手动编译**）
 * ============================================================================
 *
 * 目的: 把本仓库**正在用**的两段内核逐字复制出来，与 llm.asm 的内核手法在同一台机器、
 *       同一进程、同一轮里成对比较，并把"倍数"和"数值改变"分开度量（带 fp64 参考）。
 *
 *   内核 A  现装 gemv 路径 = src/rl/simd_ops.hpp:489-504 gemv_ikkj
 *           -> src/rl/simd/avx2func.hpp:1073-1095 dot()（**单** __m256 累加器）
 *           -> :40-47 reduce()（两次 vhaddps + storeu + 两次标量加，每个输出付一次）
 *   内核 B  llm.asm FAST_Q8=0 形态：4 个独立 fp32 累加器 + 行首软件预取
 *   内核 C  llm.asm FAST_Q8=1 形态：Q8_0(int8×int8) vpabsb+vpsignb+vpmaddubsw+vpmaddwd
 *           +vcvtdq2ps+vfmadd231ps，4 块(128 B)展开、每 32 字节块一个 fp32 scale
 *   内核 D  现装 matMul64 = src/rl/simd/avx2func.hpp:1303-1379（1 行 × 8 k × 8 j、
 *           **单**累加器 8 深依赖链、z 每 8 个 k 读+写一次）
 *   内核 E  llm.asm 6x16 寄存器分块 = 03-minigpt-train/sgemm.asm:734-855
 *           （12 个 YMM 累加器、k 循环零栈访问、z 每 tile 只读一次写一次）
 *
 * 编译 (MSVC 2022, x64):
 *   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
 *   cl /nologo /O2 /arch:AVX2 /fp:precise /EHsc /MD probe_llm_asm_cpu_main.cpp /Fe:probe_llm_asm_cpu.exe
 *
 * 读数口径: 每例 best-of-5 轮、每轮内 reps 次、单例耗时 = 最优轮 / reps；
 *           max|err| 那一列是**单独重跑一次**（z 先清零）与 fp64 参考之差 —— 计时循环
 *           里 z 是累加的，直接拿来对拍没有意义。
 *
 * 结论见 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 2 / Part 3。
 */
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

static double g_sink = 0.0;

// ---------------------------------------------------------------- helpers
static inline float hsum256(__m256 v)
{
    float r[8];
    v = _mm256_hadd_ps(v, v);
    v = _mm256_hadd_ps(v, v);
    _mm256_storeu_ps(r, v);
    return r[0] + r[4];
}

static void *xalloc(size_t bytes)
{
    void *p = _mm_malloc(bytes, 64);
    if (!p) { std::fprintf(stderr, "alloc fail\n"); std::exit(1); }
    return p;
}

static void fillrand(float *p, size_t n, unsigned seed)
{
    unsigned s = seed ? seed : 1u;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 32768.0f - 1.0f);
    }
}

static double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// best-of-N wall time in ms
template <class F>
static double timeit(F fn, int reps, int rounds = 5)
{
    double best = 1e30;
    for (int r = 0; r < rounds; r++) {
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) fn();
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best / reps;
}

// ================================================================ GEMV A
// current chess: z[i] += dot(W + i*K, x, K), one accumulator + hadd per row
static inline float dot_chess1(const float *__restrict x1, const float *x2, size_t N)
{
    const float *px1 = x1, *px2 = x2;
    size_t r = N % 8;
    __m256 vecy = _mm256_setzero_ps();
    for (size_t i = 0; i < N - r; i += 8) {
        vecy = _mm256_fmadd_ps(_mm256_loadu_ps(px1 + i), _mm256_loadu_ps(px2 + i), vecy);
    }
    float s = hsum256(vecy);
    for (size_t i = N - r; i < N; i++) s += px1[i] * px2[i];
    return s;
}

static void gemv_chess(float *z, size_t rows, const float *W, size_t K, const float *x)
{
    for (size_t i = 0; i < rows; i++) z[i] += dot_chess1(W + i * K, x, K);
}

// ================================================================ GEMV B
// llm.asm FAST_Q8=0 shape: 4 independent fp32 accumulators, prefetch next row
static void gemv_acc4(float *z, size_t rows, const float *W, size_t K, const float *x)
{
    for (size_t i = 0; i < rows; i++) {
        const float *w = W + i * K;
        _mm_prefetch((const char *)(w + K), _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        size_t k = 0;
        for (; k + 32 <= K; k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k +  0), _mm256_loadu_ps(x + k +  0), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k +  8), _mm256_loadu_ps(x + k +  8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16), _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24), _mm256_loadu_ps(x + k + 24), a3);
        }
        for (; k + 8 <= K; k += 8)
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), a0);
        a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        float s = hsum256(a0);
        for (; k < K; k++) s += w[k] * x[k];
        z[i] += s;
    }
}

// ================================================================ GEMV C
// llm.asm FAST_Q8=1: Q8_0 weights (int8 + one fp32 scale per 32) x Q8_0 activations
static inline __m256i q8_block_i32(const int8_t *w, const int8_t *q)
{
    const __m256i vw = _mm256_loadu_si256((const __m256i *)w);
    const __m256i vq = _mm256_loadu_si256((const __m256i *)q);
    const __m256i aq = _mm256_abs_epi8(vq);              // vpabsb
    const __m256i sw = _mm256_sign_epi8(vw, vq);         // vpsignb : w * sign(q)
    const __m256i p16 = _mm256_maddubs_epi16(aq, sw);    // vpmaddubsw
    return _mm256_madd_epi16(p16, _mm256_set1_epi16(1)); // vpmaddwd
}

static void gemv_q8(float *z, size_t rows, const int8_t *Wq, const float *Ws,
                    size_t K, const int8_t *xq, const float *xs)
{
    const size_t nblk = K / 32;
    for (size_t i = 0; i < rows; i++) {
        const int8_t *w    = Wq + i * K;
        const float  *wsc  = Ws + i * nblk;
        _mm_prefetch((const char *)(w + K), _MM_HINT_T0);
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        size_t k = 0, b = 0;
        for (; b + 4 <= nblk; b += 4, k += 128) {
            const __m256 s0 = _mm256_set1_ps(wsc[b + 0] * xs[b + 0]);
            const __m256 s1 = _mm256_set1_ps(wsc[b + 1] * xs[b + 1]);
            const __m256 s2 = _mm256_set1_ps(wsc[b + 2] * xs[b + 2]);
            const __m256 s3 = _mm256_set1_ps(wsc[b + 3] * xs[b + 3]);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_block_i32(w + k +  0, xq + k +  0)), s0, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_block_i32(w + k + 32, xq + k + 32)), s1, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_block_i32(w + k + 64, xq + k + 64)), s2, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_block_i32(w + k + 96, xq + k + 96)), s3, a3);
        }
        for (; b < nblk; b++, k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_block_i32(w + k, xq + k)),
                                 _mm256_set1_ps(wsc[b] * xs[b]), a0);
        }
        a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        z[i] += hsum256(a0);
    }
}

static void quantize_q8(const float *src, int8_t *dst, float *scales, size_t n)
{
    const size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; b++) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; i++) {
            const float a = std::fabs(src[b * 32 + i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        scales[b] = d;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        for (size_t i = 0; i < 32; i++) {
            int v = (int)std::lround(src[b * 32 + i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[b * 32 + i] = (int8_t)v;
        }
    }
}

// ================================================================ GEMM D
// current chess matMul64: 1 row, 8 k-unrolled, 8 j lanes, ONE accumulator chain
static void gemm_chess64(float *__restrict z, size_t zRow, size_t zCol,
                         const float *__restrict x, size_t xCol,
                         const float *__restrict y, size_t yCol)
{
    std::size_t r1 = xCol % 8;
    std::size_t r2 = zCol % 8;
    float xik[8];
    __m256 vecx[8];
    __m256 vecy[8];
    __m256 vecz;
    for (std::size_t i = 0; i < zRow; i++) {
        for (std::size_t k = 0; k < xCol - r1; k += 8) {
            for (int t = 0; t < 8; t++) xik[t] = x[i * xCol + k + t];
            for (int t = 0; t < 8; t++) vecx[t] = _mm256_set1_ps(xik[t]);
            for (std::size_t j = 0; j < zCol - r2; j += 8) {
                for (int t = 0; t < 8; t++) vecy[t] = _mm256_loadu_ps(y + (k + t) * yCol + j);
                vecz = _mm256_loadu_ps(z + i * zCol + j);
                for (int t = 0; t < 8; t++) vecz = _mm256_fmadd_ps(vecx[t], vecy[t], vecz);
                _mm256_storeu_ps(z + i * zCol + j, vecz);
            }
            for (std::size_t j = zCol - r2; j < zCol; j++)
                for (int t = 0; t < 8; t++) z[i * zCol + j] += xik[t] * y[(k + t) * yCol + j];
        }
        for (std::size_t k = xCol - r1; k < xCol; k++) {
            const float v = x[i * xCol + k];
            for (std::size_t j = 0; j < zCol; j++) z[i * zCol + j] += v * y[k * yCol + j];
        }
    }
}

// ================================================================ GEMM E
// llm.asm 6x16: 12 independent accumulators, z loaded/stored once per tile
static void gemm_6x16(float *__restrict z, size_t zRow, size_t zCol,
                      const float *__restrict A, size_t K,
                      const float *__restrict B, size_t Bcols)
{
    size_t i = 0;
    for (; i + 6 <= zRow; i += 6) {
        size_t j = 0;
        for (; j + 16 <= zCol; j += 16) {
            __m256 c0 = _mm256_loadu_ps(z + (i + 0) * zCol + j);
            __m256 c1 = _mm256_loadu_ps(z + (i + 0) * zCol + j + 8);
            __m256 c2 = _mm256_loadu_ps(z + (i + 1) * zCol + j);
            __m256 c3 = _mm256_loadu_ps(z + (i + 1) * zCol + j + 8);
            __m256 c4 = _mm256_loadu_ps(z + (i + 2) * zCol + j);
            __m256 c5 = _mm256_loadu_ps(z + (i + 2) * zCol + j + 8);
            __m256 c6 = _mm256_loadu_ps(z + (i + 3) * zCol + j);
            __m256 c7 = _mm256_loadu_ps(z + (i + 3) * zCol + j + 8);
            __m256 c8 = _mm256_loadu_ps(z + (i + 4) * zCol + j);
            __m256 c9 = _mm256_loadu_ps(z + (i + 4) * zCol + j + 8);
            __m256 ca = _mm256_loadu_ps(z + (i + 5) * zCol + j);
            __m256 cb = _mm256_loadu_ps(z + (i + 5) * zCol + j + 8);
            const float *a0 = A + (i + 0) * K;
            const float *a1 = A + (i + 1) * K;
            const float *a2 = A + (i + 2) * K;
            const float *a3 = A + (i + 3) * K;
            const float *a4 = A + (i + 4) * K;
            const float *a5 = A + (i + 5) * K;
            const float *b = B + j;
            for (size_t k = 0; k < K; k++) {
                const __m256 bl = _mm256_loadu_ps(b);
                const __m256 bh = _mm256_loadu_ps(b + 8);
                __m256 s;
                s = _mm256_broadcast_ss(a0 + k); c0 = _mm256_fmadd_ps(s, bl, c0); c1 = _mm256_fmadd_ps(s, bh, c1);
                s = _mm256_broadcast_ss(a1 + k); c2 = _mm256_fmadd_ps(s, bl, c2); c3 = _mm256_fmadd_ps(s, bh, c3);
                s = _mm256_broadcast_ss(a2 + k); c4 = _mm256_fmadd_ps(s, bl, c4); c5 = _mm256_fmadd_ps(s, bh, c5);
                s = _mm256_broadcast_ss(a3 + k); c6 = _mm256_fmadd_ps(s, bl, c6); c7 = _mm256_fmadd_ps(s, bh, c7);
                s = _mm256_broadcast_ss(a4 + k); c8 = _mm256_fmadd_ps(s, bl, c8); c9 = _mm256_fmadd_ps(s, bh, c9);
                s = _mm256_broadcast_ss(a5 + k); ca = _mm256_fmadd_ps(s, bl, ca); cb = _mm256_fmadd_ps(s, bh, cb);
                b += Bcols;
            }
            _mm256_storeu_ps(z + (i + 0) * zCol + j, c0);
            _mm256_storeu_ps(z + (i + 0) * zCol + j + 8, c1);
            _mm256_storeu_ps(z + (i + 1) * zCol + j, c2);
            _mm256_storeu_ps(z + (i + 1) * zCol + j + 8, c3);
            _mm256_storeu_ps(z + (i + 2) * zCol + j, c4);
            _mm256_storeu_ps(z + (i + 2) * zCol + j + 8, c5);
            _mm256_storeu_ps(z + (i + 3) * zCol + j, c6);
            _mm256_storeu_ps(z + (i + 3) * zCol + j + 8, c7);
            _mm256_storeu_ps(z + (i + 4) * zCol + j, c8);
            _mm256_storeu_ps(z + (i + 4) * zCol + j + 8, c9);
            _mm256_storeu_ps(z + (i + 5) * zCol + j, ca);
            _mm256_storeu_ps(z + (i + 5) * zCol + j + 8, cb);
        }
        // column edge: 2x8 tiles then scalar
        for (; j + 8 <= zCol; j += 8) {
            __m256 c0 = _mm256_loadu_ps(z + (i + 0) * zCol + j);
            __m256 c1 = _mm256_loadu_ps(z + (i + 1) * zCol + j);
            __m256 c2 = _mm256_loadu_ps(z + (i + 2) * zCol + j);
            __m256 c3 = _mm256_loadu_ps(z + (i + 3) * zCol + j);
            __m256 c4 = _mm256_loadu_ps(z + (i + 4) * zCol + j);
            __m256 c5 = _mm256_loadu_ps(z + (i + 5) * zCol + j);
            const float *b = B + j;
            for (size_t k = 0; k < K; k++) {
                const __m256 bl = _mm256_loadu_ps(b);
                __m256 s;
                s = _mm256_broadcast_ss(A + (i + 0) * K + k); c0 = _mm256_fmadd_ps(s, bl, c0);
                s = _mm256_broadcast_ss(A + (i + 1) * K + k); c1 = _mm256_fmadd_ps(s, bl, c1);
                s = _mm256_broadcast_ss(A + (i + 2) * K + k); c2 = _mm256_fmadd_ps(s, bl, c2);
                s = _mm256_broadcast_ss(A + (i + 3) * K + k); c3 = _mm256_fmadd_ps(s, bl, c3);
                s = _mm256_broadcast_ss(A + (i + 4) * K + k); c4 = _mm256_fmadd_ps(s, bl, c4);
                s = _mm256_broadcast_ss(A + (i + 5) * K + k); c5 = _mm256_fmadd_ps(s, bl, c5);
                b += Bcols;
            }
            _mm256_storeu_ps(z + (i + 0) * zCol + j, c0);
            _mm256_storeu_ps(z + (i + 1) * zCol + j, c1);
            _mm256_storeu_ps(z + (i + 2) * zCol + j, c2);
            _mm256_storeu_ps(z + (i + 3) * zCol + j, c3);
            _mm256_storeu_ps(z + (i + 4) * zCol + j, c4);
            _mm256_storeu_ps(z + (i + 5) * zCol + j, c5);
        }
        for (; j < zCol; j++) {
            for (size_t r = 0; r < 6; r++) {
                float s = z[(i + r) * zCol + j];
                for (size_t k = 0; k < K; k++) s += A[(i + r) * K + k] * B[k * Bcols + j];
                z[(i + r) * zCol + j] = s;
            }
        }
    }
    for (; i < zRow; i++) {
        for (size_t j = 0; j < zCol; j++) {
            float s = z[i * zCol + j];
            for (size_t k = 0; k < K; k++) s += A[i * K + k] * B[k * Bcols + j];
            z[i * zCol + j] = s;
        }
    }
}

// ---------------------------------------------------------------- reference
static void gemv_ref(double *z, size_t rows, const float *W, size_t K, const float *x)
{
    for (size_t i = 0; i < rows; i++) {
        double s = z[i];
        for (size_t k = 0; k < K; k++) s += (double)W[i * K + k] * (double)x[k];
        z[i] = s;
    }
}

int main()
{
    std::printf("kernel timing: best-of-5 rounds, MSVC /O2 /arch:AVX2 /fp:precise\n\n");

    // ============================================================= GEMV
    struct GS { const char *name; int M, K; };
    const GS gs[] = {
        { "fc1       360x1710", 360, 1710 },
        { "fc_shrink  90x 360",  90,  360 },
        { "ffn       192x  64", 192,   64 },
        { "out_head   90x 360",  90,  360 },
        { "moe_expert 64x 192",  64,  192 },
        { "big     1024x4096", 1024, 4096 },   // 16 MiB fp32: DRAM-bandwidth bound
        { "xl      2048x2048", 2048, 2048 },   // 16 MiB fp32: DRAM-bandwidth bound
    };
    std::printf("== GEMV (Layer::forward  o = W*x,  chess hot path) ==\n");
    std::printf("%-20s %10s %10s %10s %12s %12s %8s %8s\n",
                "shape", "chess ms", "acc4 ms", "q8 ms", "chess GF/s", "acc4 GF/s", "acc4 x", "q8 x");
    for (const GS &s : gs) {
        const size_t M = (size_t)s.M, K = (size_t)s.K;
        float *W = (float *)xalloc(M * K * sizeof(float));
        float *x = (float *)xalloc(K * sizeof(float));
        float *z = (float *)xalloc(M * sizeof(float));
        float *zc = (float *)xalloc(M * sizeof(float));
        float *zq = (float *)xalloc(M * sizeof(float));
        fillrand(W, M * K, 7);
        fillrand(x, K, 11);
        std::memset(z, 0, M * sizeof(float));
        std::memset(zc, 0, M * sizeof(float));
        std::memset(zq, 0, M * sizeof(float));

        // Q8_0 needs K % 32 == 0: pad rows/vectors with zeros (contributes 0)
        const size_t Kp = (K + 31) / 32 * 32;
        float *Wpad = (float *)xalloc(M * Kp * sizeof(float));
        float *xpad = (float *)xalloc(Kp * sizeof(float));
        std::memset(Wpad, 0, M * Kp * sizeof(float));
        std::memset(xpad, 0, Kp * sizeof(float));
        for (size_t i = 0; i < M; i++)
            std::memcpy(Wpad + i * Kp, W + i * K, K * sizeof(float));
        std::memcpy(xpad, x, K * sizeof(float));

        int8_t *Wq = (int8_t *)xalloc(M * Kp);
        float *Ws = (float *)xalloc(M * (Kp / 32) * sizeof(float));
        int8_t *xq = (int8_t *)xalloc(Kp);
        float *xs = (float *)xalloc((Kp / 32) * sizeof(float));
        quantize_q8(Wpad, Wq, Ws, M * Kp);
        quantize_q8(xpad, xq, xs, Kp);

        const double macs = (double)M * K;
        int reps = (int)std::max(1.0, std::min(20000.0, 4e7 / macs));

        const double tc = timeit([&] { gemv_chess(zc, M, W, K, x); }, reps);
        const double ta = timeit([&] { gemv_acc4(z, M, W, K, x); }, reps);
        const double tq = timeit([&] { gemv_q8(zq, M, Wq, Ws, Kp, xq, xs); }, reps);

        std::vector<double> ref(M, 0.0);
        gemv_ref(ref.data(), M, W, K, x);
        // re-run each kernel once from a zeroed z so the error check is meaningful
        std::memset(zc, 0, M * sizeof(float));
        std::memset(z, 0, M * sizeof(float));
        std::memset(zq, 0, M * sizeof(float));
        gemv_chess(zc, M, W, K, x);
        gemv_acc4(z, M, W, K, x);
        gemv_q8(zq, M, Wq, Ws, Kp, xq, xs);
        double e1 = 0, e2 = 0, e3 = 0;
        for (size_t i = 0; i < M; i++) {
            e1 = std::max(e1, std::fabs(zc[i] - ref[i]));
            e2 = std::max(e2, std::fabs(z[i] - ref[i]));
            e3 = std::max(e3, std::fabs(zq[i] - ref[i]));
        }

        std::printf("%-20s %10.4f %10.4f %10.4f %12.2f %12.2f %7.2fx %7.2fx\n",
                    s.name, tc, ta, tq, macs * 2 / tc / 1e6, macs * 2 / ta / 1e6, tc / ta, tc / tq);
        std::printf("%-20s  max|err| vs fp64: chess %.3e  acc4 %.3e  q8 %.3e\n\n", "",
                    e1, e2, e3);
        g_sink += z[0] + zc[0] + zq[0];
        _mm_free(W); _mm_free(x); _mm_free(z); _mm_free(zc); _mm_free(zq);
        _mm_free(Wq); _mm_free(Ws); _mm_free(xq); _mm_free(xs);
        _mm_free(Wpad); _mm_free(xpad);
    }

    // ============================================================= GEMM
    struct MS { const char *name; int R, K, C; };
    const MS ms[] = {
        { "qkv   (90x 64)x( 64x192)",  90,   64, 192 },
        { "ffnup (90x 64)x( 64x192)",  90,   64, 192 },
        { "proj  (90x192)x(192x 64)",  90,  192,  64 },
        { "ikkj  (90x1710)x(1710x360)", 90, 1710, 360 },
        { "down  (90x192)x(192x 90)",  90,  192,  90 },
    };
    std::printf("== GEMM  z(i,j) += sum_k A(i,k)*B(k,j)   (Tensor::MM::ikkj / seq_transformer) ==\n");
    std::printf("%-28s %10s %10s %10s %10s %8s\n", "shape", "chess ms", "6x16 ms",
                "chess GF/s", "6x16 GF/s", "speedup");
    for (const MS &s : ms) {
        const size_t R = (size_t)s.R, K = (size_t)s.K, C = (size_t)s.C;
        float *A = (float *)xalloc(R * K * sizeof(float));
        float *B = (float *)xalloc(K * C * sizeof(float));
        float *z1 = (float *)xalloc(R * C * sizeof(float));
        float *z2 = (float *)xalloc(R * C * sizeof(float));
        fillrand(A, R * K, 3);
        fillrand(B, K * C, 5);
        std::memset(z1, 0, R * C * sizeof(float));
        std::memset(z2, 0, R * C * sizeof(float));
        const double macs = (double)R * K * C;
        int reps = (int)std::max(1.0, std::min(5000.0, 3e7 / macs));

        const double t1 = timeit([&] { gemm_chess64(z1, R, C, A, K, B, C); }, reps);
        const double t2 = timeit([&] { gemm_6x16(z2, R, C, A, K, B, C); }, reps);

        std::memset(z1, 0, R * C * sizeof(float));
        std::memset(z2, 0, R * C * sizeof(float));
        gemm_chess64(z1, R, C, A, K, B, C);
        gemm_6x16(z2, R, C, A, K, B, C);

        std::vector<double> ref(R * C, 0.0);
        for (size_t i = 0; i < R; i++)
            for (size_t k = 0; k < K; k++) {
                const double a = A[i * K + k];
                for (size_t j = 0; j < C; j++) ref[i * C + j] += a * (double)B[k * C + j];
            }
        double e1 = 0, e2 = 0;
        for (size_t t = 0; t < R * C; t++) {
            e1 = std::max(e1, std::fabs(z1[t] - ref[t]));
            e2 = std::max(e2, std::fabs(z2[t] - ref[t]));
        }
        std::printf("%-28s %10.4f %10.4f %10.2f %10.2f %7.2fx\n", s.name, t1, t2,
                    macs * 2 / t1 / 1e6, macs * 2 / t2 / 1e6, t1 / t2);
        std::printf("%-28s  max|err| vs fp64: chess %.3e  6x16 %.3e\n\n", "", e1, e2);
        g_sink += z1[0] + z2[0];
        _mm_free(A); _mm_free(B); _mm_free(z1); _mm_free(z2);
    }

    std::printf("sink=%f\n", g_sink);
    return 0;
}


