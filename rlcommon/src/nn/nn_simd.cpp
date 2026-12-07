/*
 * nn_simd.cpp - AVX2 通道 + 标量对照通道 (见 nn_simd.h 的口径说明)
 */
#include "nn_simd.h"

#include <cstdlib>

#if defined(_M_AVX2) || defined(__AVX2__)
#define RLCOMMON_HAVE_AVX2 1
#include <immintrin.h>
#else
#define RLCOMMON_HAVE_AVX2 0
#endif

namespace rlcommon {
namespace nn {

namespace {

bool useSimd()
{
    static const bool v = [] {
        if (!RLCOMMON_HAVE_AVX2) {
            return false;
        }
        const char *e = std::getenv("RLCOMMON_NO_SIMD");
        return !(e != nullptr && e[0] != '0');
    }();
    return v;
}

} // namespace

bool simdCompiled()
{
    return RLCOMMON_HAVE_AVX2 != 0;
}

const char *simdName()
{
    return useSimd() ? "avx2" : "scalar";
}

float dotF_scalar(const float *a, const float *b, size_t n)
{
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

float dotF_avx2(const float *a, const float *b, size_t n)
{
#if RLCOMMON_HAVE_AVX2
    /* 每轮吃 16 个 float: 两个 8-float 载入 = 4 个 4-double 部分和。
     * (第一版只按 8 个一轮却载入了 a+i 与 a+i+4, 于是 a[i+4..i+7] 被算了两遍、
     *  a[i+8..i+11] 被重复计入下一轮 —— 结果和标量差 5.8e-3 而不是末几位。
     *  测试里的"两通道差 <= 1e-5"就是为了抓这种错。) */
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a0 = _mm256_loadu_ps(a + i);
        const __m256 b0 = _mm256_loadu_ps(b + i);
        const __m256 a1 = _mm256_loadu_ps(a + i + 8);
        const __m256 b1 = _mm256_loadu_ps(b + i + 8);
        acc0 = _mm256_add_pd(acc0,
                             _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a0)),
                                           _mm256_cvtps_pd(_mm256_castps256_ps128(b0))));
        acc1 = _mm256_add_pd(acc1,
                             _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a0, 1)),
                                           _mm256_cvtps_pd(_mm256_extractf128_ps(b0, 1))));
        acc2 = _mm256_add_pd(acc2,
                             _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a1)),
                                           _mm256_cvtps_pd(_mm256_castps256_ps128(b1))));
        acc3 = _mm256_add_pd(acc3,
                             _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a1, 1)),
                                           _mm256_cvtps_pd(_mm256_extractf128_ps(b1, 1))));
    }
    const __m256d sum = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < n; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
#else
    return dotF_scalar(a, b, n);
#endif
}

float dotF(const float *a, const float *b, size_t n)
{
    return useSimd() ? dotF_avx2(a, b, n) : dotF_scalar(a, b, n);
}

float dotFf(const float *a, const float *b, size_t n)
{
#if RLCOMMON_HAVE_AVX2
    if (useSimd()) {
        /* 8 路 float 部分和 + 尾部标量。与"单路 float 累加"相比只是求和顺序变了
         * (精度通常略升), 与 double 累加的 dotF 不是同一口径 —— 所以单独一条。 */
        __m256 acc = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, acc);
        float s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                  ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        for (; i < n; i++) {
            s += a[i] * b[i];
        }
        return s;
    }
#endif
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        s += a[i] * b[i];
    }
    return s;
}

void scaleF(float *dst, const float *src, float s, size_t n)
{
#if RLCOMMON_HAVE_AVX2
    if (useSimd()) {
        const __m256 vs = _mm256_set1_ps(s);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_mul_ps(vs, _mm256_loadu_ps(src + i));
            _mm256_storeu_ps(dst + i, v);
        }
        for (; i < n; i++) {
            dst[i] = s * src[i];
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        dst[i] = s * src[i];
    }
}

void axpyF(float *acc, const float *src, float s, size_t n)
{
#if RLCOMMON_HAVE_AVX2
    if (useSimd()) {
        const __m256 vs = _mm256_set1_ps(s);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i),
                                             _mm256_loadu_ps(acc + i));
            _mm256_storeu_ps(acc + i, v);
        }
        for (; i < n; i++) {
            acc[i] += s * src[i];
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        acc[i] += s * src[i];
    }
}

} // namespace nn
} // namespace rlcommon
