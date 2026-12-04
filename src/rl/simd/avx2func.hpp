#ifndef AVX2FUNC_HPP
#define AVX2FUNC_HPP
#include <immintrin.h>
#include <vector>
#include <cmath>
#include <iostream>
#include <cstdint>     /* [2026-12 R1.23] std::uint16_t / std::int8_t (fp16 / Q8_0 内核) */
#include <cstring>     /* [2026-12 R1.23] std::memcpy (f32ToHalf 的位操作) */
/* Chess: basic_def.h is not part of this project - the two macros it supplied
   are defined here instead (and only if nothing else defined them already).
   The global pi it also declared is deliberately NOT carried over: RL already
   has its own RL::pi in util.hpp. */
#ifndef FORCE_INLINE
    #ifdef _MSC_VER
        #define FORCE_INLINE __forceinline
        #define VECTORCALL   __vectorcall
    #else
        #define FORCE_INLINE __attribute__((always_inline)) inline
        #define VECTORCALL
        #ifndef __vectorcall
            #define __vectorcall
        #endif
    #endif
#endif

namespace simd {
#if defined(__AVX2__)
template<typename T>
struct Step {
    constexpr static std::size_t value = 0;
};
template<>
struct Step<double> {
    constexpr static std::size_t value = sizeof (__m256d)/sizeof (double);
};
template<>
struct Step<float> {
    constexpr static std::size_t value = sizeof (__m256)/sizeof (float);
};
struct AVX2 {

    inline static float reduce(__m256& ymm)
    {
        float result[8];
        ymm = _mm256_hadd_ps(ymm, ymm);
        ymm = _mm256_hadd_ps(ymm, ymm);
        _mm256_storeu_ps(result, ymm);
        return result[0] + result[4];
    }

    inline static double reduce(__m256d& ymm)
    {
        double result[4];
        ymm = _mm256_hadd_pd(ymm, ymm);
        _mm256_storeu_pd(result, ymm);
        return result[0] + result[2];
    }

    inline static void fill(double* __restrict x, double x0, std::size_t N)
    {
        double* px = x;
        std::size_t r = N%4;
        __m256d vecx0 = _mm256_setr_pd(x0, x0, x0, x0);
        for (std::size_t i = 0; i < N - r; i+=4) {
            _mm256_storeu_pd(px + i, vecx0);
        }
        for (std::size_t i = N - r; i < N; i++) {
            x[i] = x0;
        }
        return;
    }

    inline static void fill(float* __restrict x, float x0, std::size_t N)
    {
        float* px = x;
        std::size_t r = N%8;
        __m256 vecx0 = _mm256_setr_ps(x0, x0, x0, x0, x0, x0, x0, x0);
        for (std::size_t i = 0; i < N - r; i+=8) {
            _mm256_storeu_ps(px + i, vecx0);
        }
        for (std::size_t i = N - r; i < N; i++) {
            x[i] = x0;
        }
        return;
    }

    inline static void add(double* z, const double* __restrict y, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        const double *py = y;
        double *pz = z;
        /* __m256d: AVX double */
        __m256d vecx;
        __m256d vecy;
        __m256d vecz;
        /* step */
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_pd(px + i);
            vecy = _mm256_loadu_pd(py + i);
            /* add */
            vecz = _mm256_add_pd(vecx, vecy);
            /* store result */
            _mm256_storeu_pd(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] + x[i];
        }
        return;
    }

    inline static void sub(double* z, const double* __restrict y, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        const double *py = y;
        double *pz = z;
        /* __m256d: AVX double */
        __m256d vecx;
        __m256d vecy;
        __m256d vecz;
        /* offset */
        /* step */
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_pd(px + i);
            vecy = _mm256_loadu_pd(py + i);
            /* add */
            vecz = _mm256_sub_pd(vecy, vecx);      /* z = y - x */
            /* store result */
            _mm256_storeu_pd(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] - x[i];
        }
        return;
    }

    inline static void mul(double* z, const double* __restrict y, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        const double *py = y;
        double *pz = z;
        /* __m256d: AVX double */
        __m256d vecx;
        __m256d vecy;
        __m256d vecz;
        /* step */
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_pd(px + i);
            vecy = _mm256_loadu_pd(py + i);
            /* add */
            vecz = _mm256_mul_pd(vecx, vecy);
            /* store result */
            _mm256_storeu_pd(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] * x[i];
        }
        return;
    }

    inline static void div(double* z, const double* __restrict y, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        const double *py = y;
        double *pz = z;
        /* __m256d: AVX double */
        __m256d vecx;
        __m256d vecy;
        __m256d vecz;
        /* step */
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_pd(px + i);
            vecy = _mm256_loadu_pd(py + i);
            /* add */
            vecz = _mm256_div_pd(vecy, vecx);      /* z = y / x */
            /* store result */
            _mm256_storeu_pd(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] / x[i];
        }
        return;
    }

    inline static void add(float* z, const float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        const float *py = y;
        float *pz = z;
        /* __m256: AVX2 float */
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        /* step */
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_ps(px + i);
            vecy = _mm256_loadu_ps(py + i);
            /* add */
            vecz = _mm256_add_ps(vecx, vecy);
            /* store result */
            _mm256_storeu_ps(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] + x[i];
        }
        return;
    }

    inline static void sub(float* z, const float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        const float *py = y;
        float *pz = z;
        /* __m256: AVX2 float */
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        /* step */
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_ps(px + i);
            vecy = _mm256_loadu_ps(py + i);
            /* add */
            vecz = _mm256_sub_ps(vecy, vecx);      /* z = y - x */
            /* store result */
            _mm256_storeu_ps(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] - x[i];
        }
        return;
    }

    inline static void mul(float* z, const float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        const float *py = y;
        float *pz = z;
        /* __m256: AVX2 float */
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        /* step */
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_ps(px + i);
            vecy = _mm256_loadu_ps(py + i);
            /* add */
            vecz = _mm256_mul_ps(vecx, vecy);
            /* store result */
            _mm256_storeu_ps(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] * x[i];
        }
        return;
    }

    inline static void div(float* z, const float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        const float *py = y;
        float *pz = z;
        /* __m256: AVX2 float */
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        /* step */
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            /* put 4 double into __m256d */
            vecx = _mm256_loadu_ps(px + i);
            vecy = _mm256_loadu_ps(py + i);
            /* add */
            vecz = _mm256_div_ps(vecy, vecx);      /* z = y / x */
            /* store result */
            _mm256_storeu_ps(pz + i, vecz);
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] / x[i];
        }
        return;
    }

    inline static void add(double* z, const double* __restrict y, double x, std::size_t N)
    {
        const double *py = y;
        double *pz = z;
        __m256d vecx = _mm256_setr_pd(x, x, x, x);
        __m256d vecy;
        __m256d vecz;
        std::size_t step = 4;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_pd(py + i);
            vecz = _mm256_add_pd(vecy, vecx);
            _mm256_storeu_pd(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] + x;
        }
        return;
    }

    inline static void sub(double* z, const double* __restrict y, double x, std::size_t N)
    {
        const double *py = y;
        double *pz = z;
        __m256d vecx = _mm256_setr_pd(x, x, x, x);
        __m256d vecy;
        __m256d vecz;
        std::size_t step = 4;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_pd(py + i);
            vecz = _mm256_sub_pd(vecy, vecx);
            _mm256_storeu_pd(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] - x;
        }
        return;
    }

    inline static void mul(double* z, const double* __restrict y, double x, std::size_t N)
    {
        const double *py = y;
        double *pz = z;
        __m256d vecx = _mm256_setr_pd(x, x, x, x);
        __m256d vecy;
        __m256d vecz;
        std::size_t step = 4;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_pd(py + i);
            vecz = _mm256_mul_pd(vecy, vecx);
            _mm256_storeu_pd(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] * x;
        }
        return;
    }

    inline static void div(double* z, const double* __restrict y, double x, std::size_t N)
    {
        const double *py = y;
        double *pz = z;
        __m256d vecx = _mm256_setr_pd(x, x, x, x);
        __m256d vecy;
        __m256d vecz;
        std::size_t step = 4;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_pd(py + i);
            vecz = _mm256_div_pd(vecy, vecx);   /* z = y / x */
            _mm256_storeu_pd(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] / x;
        }
        return;
    }

    inline static void add(float* z, const float* __restrict y, float x, std::size_t N)
    {
        const float *py = y;
        float *pz = z;
        __m256 vecx = _mm256_setr_ps(x, x, x, x, x, x, x, x);
        __m256 vecy;
        __m256 vecz;
        std::size_t step = 8;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_ps(py + i);
            vecz = _mm256_add_ps(vecy, vecx);
            _mm256_storeu_ps(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] + x;
        }
        return;
    }

    inline static void sub(float* z, const float* __restrict y, float x, std::size_t N)
    {
        const float *py = y;
        float *pz = z;
        __m256 vecx = _mm256_setr_ps(x, x, x, x, x, x, x, x);
        __m256 vecy;
        __m256 vecz;
        std::size_t step = 8;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_ps(py + i);
            vecz = _mm256_sub_ps(vecy, vecx);
            _mm256_storeu_ps(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] - x;
        }
        return;
    }

    inline static void mul(float* z, const float* __restrict y, float x, std::size_t N)
    {
        const float *py = y;
        float *pz = z;
        __m256 vecx = _mm256_setr_ps(x, x, x, x, x, x, x, x);
        __m256 vecy;
        __m256 vecz;
        std::size_t step = 8;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_ps(py + i);
            vecz = _mm256_mul_ps(vecy, vecx);
            _mm256_storeu_ps(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] * x;
        }
        return;
    }

    inline static void div(float* z, const float* __restrict y, float x, std::size_t N)
    {
        const float *py = y;
        float *pz = z;
        __m256 vecx = _mm256_setr_ps(x, x, x, x, x, x, x, x);
        __m256 vecy;
        __m256 vecz;
        std::size_t step = 8;
        std::size_t r = N%step;
        for (std::size_t i = 0; i < N - r; i+= step) {
            vecy = _mm256_loadu_ps(py + i);
            vecz = _mm256_div_ps(vecy, vecx);
            _mm256_storeu_ps(pz + i, vecz);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = y[i] / x;
        }
        return;
    }


    inline static double max(const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        /* align */
        std::size_t r = N%4;
        /* find max value per 8 element */
        __m256d maxVec = _mm256_loadu_pd(px);
        for (std::size_t i = 4; i < N - r; i+=4) {
            __m256d vecx = _mm256_loadu_pd(px + i);
            maxVec = _mm256_max_pd(vecx, maxVec);
        }
        /* find max value in result */
        double result[4];
        _mm256_storeu_pd(result, maxVec);
        double maxValue = result[0];
        for (std::size_t i = 1; i < 4; i++) {
            maxValue = result[i] > maxValue ? result[i] : maxValue;
        }
        /* find max value in the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            maxValue = px[i] > maxValue ? px[i] : maxValue;
        }
        return maxValue;
    }

    inline static float max(const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        /* align */
        std::size_t r = N%8;
        /* find max value per 8 element */
        __m256 maxVec = _mm256_loadu_ps(px);
        for (std::size_t i = 8; i < N - r; i+=8) {
            __m256 vecx = _mm256_loadu_ps(px + i);
            maxVec = _mm256_max_ps(vecx, maxVec);
        }
        /* find max value in result */
        float result[8];
        _mm256_storeu_ps(result, maxVec);
        float maxValue = result[0];
        for (std::size_t i = 1; i < 8; i++) {
            maxValue = result[i] > maxValue ? result[i] : maxValue;
        }
        /* find max value in the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            maxValue = px[i] > maxValue ? px[i] : maxValue;
        }
        return maxValue;
    }


    inline static double min(const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        /* align */
        std::size_t r = N%4;
        /* find min value per 8 element */
        __m256d minVec = _mm256_loadu_pd(px);
        for (std::size_t i = 4; i < N - r; i+=4) {
            __m256d vecx = _mm256_loadu_pd(px + i);
            minVec = _mm256_min_pd(vecx, minVec);
        }
        /* find min value in result */
        double result[4];
        _mm256_storeu_pd(result, minVec);
        double minValue = result[0];
        for (std::size_t i = 1; i < 4; i++) {
            minValue = result[i] < minValue ? result[i] : minValue;
        }
        /* find min value in the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            minValue = px[i] < minValue ? px[i] : minValue;
        }
        return minValue;
    }

    inline static float min(const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        /* align */
        std::size_t r = N%8;
        /* find min value per 8 element */
        __m256 minVec = _mm256_loadu_ps(px);
        for (std::size_t i = 8; i < N - r; i+=8) {
            __m256 vecx = _mm256_loadu_ps(px + i);
            minVec = _mm256_min_ps(vecx, minVec);
        }
        /* find min value in result */
        float result[8];
        _mm256_storeu_ps(result, minVec);
        float minValue = result[0];
        for (std::size_t i = 1; i < 8; i++) {
            minValue = result[i] < minValue ? result[i] : minValue;
        }
        /* find min value in the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            minValue = px[i] < minValue ? px[i] : minValue;
        }
        return minValue;
    }

    inline static double sum(const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        /* init */
        std::size_t r = N%4;
        double result[4] = {0};
        __m256d vecs = _mm256_loadu_pd(result);
        for (std::size_t i = 0; i < N - r; i+=4) {
            __m256d vecx = _mm256_loadu_pd(px + i);
            vecs = _mm256_add_pd(vecs, vecx);
        }
        /* sum up result */
        _mm256_storeu_pd(result, vecs);
        double s = 0;
        for (std::size_t i = 0; i < 4; i++) {
            s += result[i];
        }
        /* sum up the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += px[i];
        }
        return s;
    }

    inline static float sum(const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        /* init */
        std::size_t r = N%8;
        __m256 vecs = _mm256_setzero_ps();
        for (std::size_t i = 0; i < N - r; i+=8) {
            __m256 vecx = _mm256_loadu_ps(px + i);
            vecs = _mm256_add_ps(vecs, vecx);
        }
        /* sum up result */
        float s = reduce(vecs);
        /* sum up the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += px[i];
        }
        return s;
    }
    inline static double product(const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        /* init */
        std::size_t r = N%4;
        double result[4] = {0};
        __m256d vecx;
        __m256d vecs = _mm256_setr_pd(1, 1, 1, 1);
        for (std::size_t i = 0; i < N - r; i+=4) {
            vecx = _mm256_loadu_pd(px + i);
            vecs = _mm256_mul_pd(vecs, vecx);
        }
        float s = 1;
        _mm256_storeu_pd(result, vecs);
        for (std::size_t i = 0; i < 4; i++) {
            s *= result[i];
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s *= px[i];
        }
        return s;
    }

    inline static float product(const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        /* init */
        std::size_t r = N%8;
        float result[8] = {0};
        __m256 vecs = _mm256_setr_ps(1, 1, 1, 1, 1, 1, 1, 1);
        for (std::size_t i = 0; i < N - r; i+=8) {
            __m256 vecx = _mm256_loadu_ps(px + i);
            vecs = _mm256_mul_ps(vecs, vecx);
        }
        float s = 1;
        _mm256_storeu_ps(result, vecs);
        for (std::size_t i = 0; i < 8; i++) {
            s *= result[i];
        }
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s *= px[i];
        }
        return s;
    }

    inline static void sqrt(double* __restrict y, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        double *py = y;
        std::size_t r = N%4;
        __m256d vecx;
        __m256d vecy;
        for (std::size_t i = 0; i < N - r; i+=4) {
            vecx = _mm256_loadu_pd(px + i);
            vecy = _mm256_sqrt_pd(vecx);
            _mm256_storeu_pd(py + i, vecy);
        }
        /* sqrt the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            py[i] = std::sqrt(px[i]);
        }
        return;
    }

    inline static void sqrt(float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        float *py = y;
        std::size_t r = N%8;
        __m256 vecx;
        __m256 vecy;
        for (std::size_t i = 0; i < N - r; i+=8) {
            vecx = _mm256_loadu_ps(px + i);
            vecy = _mm256_sqrt_ps(vecx);
            _mm256_storeu_ps(py + i, vecy);
        }
        /* sqrt the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            py[i] = std::sqrt(px[i]);
        }
        return;
    }

    inline static __m256 VECTORCALL exp256_ps(__m256& x)
    {
        /*
            origin:
                http://software-lisc.fbk.eu/avx_mathfun/avx_mathfun.h
        */
        const static __m256   exp_hi        = _mm256_set1_ps(88.3762626647949f);
        const static __m256   exp_lo        = _mm256_set1_ps(-88.3762626647949f);
        const static __m256   cephes_LOG2EF = _mm256_set1_ps(1.44269504088896341);
        const static __m256   cephes_exp_C1 = _mm256_set1_ps(0.693359375);
        const static __m256   cephes_exp_C2 = _mm256_set1_ps(-2.12194440e-4);
        const static __m256   cephes_exp_p0 = _mm256_set1_ps(1.9875691500E-4);
        const static __m256   cephes_exp_p1 = _mm256_set1_ps(1.3981999507E-3);
        const static __m256   cephes_exp_p2 = _mm256_set1_ps(8.3334519073E-3);
        const static __m256   cephes_exp_p3 = _mm256_set1_ps(4.1665795894E-2);
        const static __m256   cephes_exp_p4 = _mm256_set1_ps(1.6666665459E-1);
        const static __m256   cephes_exp_p5 = _mm256_set1_ps(5.0000001201E-1);
        __m256   tmp           = _mm256_setzero_ps(), fx;
        __m256i  imm0;
        __m256   one           = _mm256_set1_ps(1.0f);

        x     = _mm256_min_ps(x, exp_hi);
        x     = _mm256_max_ps(x, exp_lo);

        /* express exp(x) as exp(g + n*log(2)) */
        fx    = _mm256_mul_ps(x, cephes_LOG2EF);
        fx    = _mm256_add_ps(fx, _mm256_set1_ps(0.5f));
        tmp   = _mm256_floor_ps(fx);
        __m256  mask  = _mm256_cmp_ps(tmp, fx, _CMP_GT_OS);
        mask  = _mm256_and_ps(mask, one);
        fx    = _mm256_sub_ps(tmp, mask);
        tmp   = _mm256_mul_ps(fx, cephes_exp_C1);
        __m256  z     = _mm256_mul_ps(fx, cephes_exp_C2);
        x     = _mm256_sub_ps(x, tmp);
        x     = _mm256_sub_ps(x, z);
        z     = _mm256_mul_ps(x,x);

        __m256  y = cephes_exp_p0;
        y     = _mm256_mul_ps(y, x);
        y     = _mm256_add_ps(y, cephes_exp_p1);
        y     = _mm256_mul_ps(y, x);
        y     = _mm256_add_ps(y, cephes_exp_p2);
        y     = _mm256_mul_ps(y, x);
        y     = _mm256_add_ps(y, cephes_exp_p3);
        y     = _mm256_mul_ps(y, x);
        y     = _mm256_add_ps(y, cephes_exp_p4);
        y     = _mm256_mul_ps(y, x);
        y     = _mm256_add_ps(y, cephes_exp_p5);
        y     = _mm256_mul_ps(y, z);
        y     = _mm256_add_ps(y, x);
        y     = _mm256_add_ps(y, one);

        /* build 2^n */
        imm0  = _mm256_cvttps_epi32(fx);
        imm0  = _mm256_add_epi32(imm0, _mm256_set1_epi32(0x7f));
        imm0  = _mm256_slli_epi32(imm0, 23);
        __m256  pow2n = _mm256_castsi256_ps(imm0);
        y     = _mm256_mul_ps(y, pow2n);
        return y;
    }

    inline static void exp(float* __restrict y, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        float *py = y;
        std::size_t r = N%8;
        __m256 vecx;
        __m256 vecy;
        for (std::size_t i = 0; i < N - r; i+=8) {
            vecx = _mm256_loadu_ps(px + i);
            vecy = exp256_ps(vecx);
            _mm256_storeu_ps(py + i, vecy);
        }
        /* sqrt the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            py[i] = std::exp(px[i]);
        }
        return;
    }

    inline static __m256d VECTORCALL log2_pd(__m256d& x)
    {
        /*
            origin:
                https://stackoverflow.com/questions/45770089/efficient-implementation-of-log2-m256d-in-avx2
        */
        const static __m256i gDoubleExpMask = _mm256_set1_epi64x(0x7ffULL << 52);
        const static __m256i gDoubleExp0 = _mm256_set1_epi64x(1023ULL << 52);
        const static __m256i gTo32bitExp = _mm256_set_epi32(0, 0, 0, 0, 6, 4, 2, 0);
        const static __m128i gExpNormalizer = _mm_set1_epi32(1023);
        //TODO: some 128-bit variable or two 64-bit variables here?
        const static __m256d gCommMul = _mm256_set1_pd(2.0 / 0.693147180559945309417); // 2.0/ln(2)
        const static __m256d gCoeff1 = _mm256_set1_pd(1.0 / 3);
        const static __m256d gCoeff2 = _mm256_set1_pd(1.0 / 5);
        const static __m256d gCoeff3 = _mm256_set1_pd(1.0 / 7);
        const static __m256d gCoeff4 = _mm256_set1_pd(1.0 / 9);
        const static __m256d gVect1 = _mm256_set1_pd(1.0);


        const __m256i exps64 = _mm256_srli_epi64(_mm256_and_si256(gDoubleExpMask, _mm256_castpd_si256(x)), 52);
        const __m256i exps32_avx = _mm256_permutevar8x32_epi32(exps64, gTo32bitExp);
        const __m128i exps32_sse = _mm256_castsi256_si128(exps32_avx);
        const __m128i normExps = _mm_sub_epi32(exps32_sse, gExpNormalizer);
        const __m256d expsPD = _mm256_cvtepi32_pd(normExps);
        const __m256d y = _mm256_or_pd(_mm256_castsi256_pd(gDoubleExp0),
        _mm256_andnot_pd(_mm256_castsi256_pd(gDoubleExpMask), x));

        // Calculate t=(y-1)/(y+1) and t**2
        const __m256d tNum = _mm256_sub_pd(y, gVect1);
        const __m256d tDen = _mm256_add_pd(y, gVect1);
        const __m256d t = _mm256_div_pd(tNum, tDen);
        const __m256d t2 = _mm256_mul_pd(t, t); // t**2

        const __m256d t3 = _mm256_mul_pd(t, t2); // t**3
        const __m256d terms01 = _mm256_fmadd_pd(gCoeff1, t3, t);
        const __m256d t5 = _mm256_mul_pd(t3, t2); // t**5
        const __m256d terms012 = _mm256_fmadd_pd(gCoeff2, t5, terms01);
        const __m256d t7 = _mm256_mul_pd(t5, t2); // t**7
        const __m256d terms0123 = _mm256_fmadd_pd(gCoeff3, t7, terms012);
        const __m256d t9 = _mm256_mul_pd(t7, t2); // t**9
        const __m256d terms01234 = _mm256_fmadd_pd(gCoeff4, t9, terms0123);

        const __m256d log2_y = _mm256_mul_pd(terms01234, gCommMul);
        const __m256d log2_x = _mm256_add_pd(log2_y, expsPD);

        return log2_x;
    }

    inline static void softmax(float* dest, const float* source, size_t size)
    {
        float tmpfloat8[8];
        int count = size / 8;

        // step 1: get maxValue
        float maxValue = source[0];
        if (count > 0) {
        auto maxVal = _mm256_loadu_ps(source);
        for (int i = 1; i < count; i++) {
          maxVal = _mm256_max_ps(maxVal, _mm256_loadu_ps(source + i * 8));
        }
        _mm256_storeu_ps(tmpfloat8, maxVal);
        maxValue = tmpfloat8[0] > tmpfloat8[1] ? tmpfloat8[0] : tmpfloat8[1];
        for (int i = 2; i < 8; i++) {
          maxValue = maxValue > tmpfloat8[i] ? maxValue : tmpfloat8[i];
        }
        }

        // step 2: get exp(x - maxValue) and sum(exp(x - maxValue))
        float sumValue = 0.f;
        if (count > 0) {
            auto sumVal = _mm256_set1_ps(0.f);
            auto p0 = _mm256_set1_ps(0.6931471805599453);
            auto p1 = _mm256_set1_ps(1.4426950408889634);
            auto p2 = _mm256_set1_ps(1.f);
            auto p3 = _mm256_set1_ps(1.f);
            auto p4 = _mm256_set1_ps(0.5);
            auto p5 = _mm256_set1_ps(0.1666666666666666);
            auto p6 = _mm256_set1_ps(0.041666666666666664);
            auto p7 = _mm256_set1_ps(0.008333333333333333);
            auto xMax = _mm256_set1_ps(87);
            auto xMin = _mm256_set1_ps(-87);
            auto basic = _mm256_set1_epi32(1 << 23);
            auto temp127 = _mm256_set1_epi32(127);

            for (int i = 0; i < count; ++i) {
                  auto x = _mm256_sub_ps(_mm256_loadu_ps(source + i * 8),
                                         _mm256_set1_ps(maxValue));
                  x = _mm256_max_ps(x, xMin);
                  x = _mm256_min_ps(x, xMax);
                  auto div = _mm256_mul_ps(x, p1);
                  auto divInt = _mm256_cvtps_epi32(div);
                  div = _mm256_cvtepi32_ps(divInt);
                  auto div2 = _mm256_add_epi32(divInt, temp127);
                  div2 = _mm256_mullo_epi32(div2, basic);
                  auto expBasic = _mm256_castsi256_ps(div2);
                  auto xReamin = _mm256_sub_ps(x, _mm256_mul_ps(div, p0));
                  auto t = xReamin;
                  auto c0 = _mm256_mul_ps(p7, t);
                  auto c1 = _mm256_add_ps(c0, p6);
                  auto c2 = _mm256_mul_ps(c1, t);
                  auto c3 = _mm256_add_ps(c2, p5);
                  auto c4 = _mm256_mul_ps(c3, t);
                  auto c5 = _mm256_add_ps(c4, p4);
                  auto c6 = _mm256_mul_ps(c5, t);
                  auto c7 = _mm256_add_ps(c6, p3);
                  auto c8 = _mm256_mul_ps(c7, t);
                  auto c9 = _mm256_add_ps(c8, p2);
                  auto expRemain = c9;
                  auto expRes = _mm256_mul_ps(expBasic, expRemain);
                  sumVal = _mm256_add_ps(expRes, sumVal);
                  _mm256_storeu_ps(dest + 8 * i, expRes);
            }
            _mm256_storeu_ps(tmpfloat8, sumVal);
            for (int i = 0; i < 8; i++) {
              sumValue += tmpfloat8[i];
            }
        }

        auto param = 0.6931471805599453;
        float xLimit = 87;

        // step 3: get x / sum and store
        for (int i = 0; i < count; ++i) {
            // using  1 / ((1 / x) * sum) instead x * (1 / sum) or x / sum for some bugs
            // in intel cpu
            auto x = _mm256_rcp_ps(_mm256_loadu_ps(dest + 8 * i));
            auto y = _mm256_set1_ps(sumValue);
            auto z = _mm256_rcp_ps(_mm256_mul_ps(x, y));
            _mm256_storeu_ps(dest + 8 * i, z);
        }
    }

    inline static void gelu(float* dst, const float* src, size_t size)
    {
        auto var1 = _mm256_set1_ps(0.044715f);
        auto var2 = _mm256_set1_ps(0.79788458f);
        auto var3 = _mm256_set1_ps(378.f);
        auto var4 = _mm256_set1_ps(17325.f);
        auto var5 = _mm256_set1_ps(135135.f);
        auto var6 = _mm256_set1_ps(28.f);
        auto var7 = _mm256_set1_ps(3150.f);
        auto var8 = _mm256_set1_ps(62370.f);
        auto var9 = _mm256_set1_ps(135135.f);
        auto var10 = _mm256_set1_ps(0.5);
        auto varOne = _mm256_set1_ps(1.f);
        auto varNegOne = _mm256_set1_ps(-1.f);

        for (int i = 0; i < size; i++) {
            // x^3
            auto x = _mm256_loadu_ps(src + i * 8);
            auto y = _mm256_mul_ps(x, x);
            y = _mm256_mul_ps(y, x);
            // 0.044715 * x^3
            y = _mm256_mul_ps(y, var1);
            // 0.044715 * x^3 + x
            y = _mm256_add_ps(y, x);
            // sqrt(2 / PI) * (0.044715 * x^3 + x)
            y = _mm256_mul_ps(y, var2);

            // y = tanh(y)
            {
              auto y2 = _mm256_mul_ps(y, y);
              auto w = _mm256_add_ps(y2, var3);
              w = _mm256_mul_ps(w, y2);
              w = _mm256_add_ps(w, var4);
              w = _mm256_mul_ps(w, y2);
              w = _mm256_add_ps(w, var5);
              w = _mm256_mul_ps(w, y);
              auto z = _mm256_mul_ps(y2, var6);
              z = _mm256_add_ps(z, var7);
              z = _mm256_mul_ps(z, y2);
              z = _mm256_add_ps(z, var8);
              z = _mm256_mul_ps(z, y2);
              z = _mm256_add_ps(z, var9);
              z = _mm256_div_ps(w, z);
              z = _mm256_max_ps(z, varNegOne);
              y = _mm256_min_ps(z, varOne);
            }

            y = _mm256_add_ps(y, varOne);
            y = _mm256_mul_ps(y, x);
            y = _mm256_mul_ps(y, var10);
            _mm256_storeu_ps(dst + i * 8, y);
        }
    }

    inline static double dot(const double* __restrict x1, const double* x2, std::size_t N)
    {
        const double *px1 = x1;
        const double *px2 = x2;
        std::size_t r = N%4;
        __m256d vecx1;
        __m256d vecx2;
        __m256d vecy = _mm256_setzero_pd();
        for (std::size_t i = 0; i < N - r; i+=4) {
            vecx1 = _mm256_loadu_pd(px1 + i);
            vecx2 = _mm256_loadu_pd(px2 + i);
            vecy = _mm256_fmadd_pd(vecx1, vecx2, vecy);
        }
        /* sum up result */
        double s = reduce(vecy);
        /* dot the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += px1[i]*px2[i];
        }
        return s;
    }

    /*
        element wise absolute value: z = |x|.
        The exponent/sign split makes this exact for every finite value and for
        infinities; NaN keeps its payload.  z may alias x.
    */
    inline static void abs(double* z, const double* __restrict x, std::size_t N)
    {
        const double *px = x;
        double *pz = z;
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        const __m256d signMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
        for (std::size_t i = 0; i < N - r; i+= step) {
            _mm256_storeu_pd(pz + i, _mm256_and_pd(_mm256_loadu_pd(px + i), signMask));
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = std::abs(x[i]);
        }
        return;
    }

    inline static void abs(float* z, const float* __restrict x, std::size_t N)
    {
        const float *px = x;
        float *pz = z;
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        const __m256 signMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for (std::size_t i = 0; i < N - r; i+= step) {
            _mm256_storeu_ps(pz + i, _mm256_and_ps(_mm256_loadu_ps(px + i), signMask));
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = std::abs(x[i]);
        }
        return;
    }

    /*
        element wise clamp: z = x < lo ? lo : (x > hi ? hi : x).
        Explicit comparisons (instead of min/max) so that NaN and lo > hi
        behave exactly like the scalar Tensor_::clip.  z may alias x.
    */
    inline static void clip(double* z, const double* __restrict x, double lo, double hi, std::size_t N)
    {
        const double *px = x;
        double *pz = z;
        std::size_t step = sizeof (__m256d)/sizeof (double);
        std::size_t r = N%step;
        const __m256d vlo = _mm256_set1_pd(lo);
        const __m256d vhi = _mm256_set1_pd(hi);
        for (std::size_t i = 0; i < N - r; i+= step) {
            __m256d v = _mm256_loadu_pd(px + i);
            __m256d lt = _mm256_cmp_pd(v, vlo, _CMP_LT_OQ);
            v = _mm256_or_pd(_mm256_and_pd(lt, vlo), _mm256_andnot_pd(lt, v));
            __m256d gt = _mm256_cmp_pd(v, vhi, _CMP_GT_OQ);
            v = _mm256_or_pd(_mm256_and_pd(gt, vhi), _mm256_andnot_pd(gt, v));
            _mm256_storeu_pd(pz + i, v);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = x[i] < lo ? lo : (x[i] > hi ? hi : x[i]);
        }
        return;
    }

    inline static void clip(float* z, const float* __restrict x, float lo, float hi, std::size_t N)
    {
        const float *px = x;
        float *pz = z;
        std::size_t step = sizeof (__m256)/sizeof (float);
        std::size_t r = N%step;
        const __m256 vlo = _mm256_set1_ps(lo);
        const __m256 vhi = _mm256_set1_ps(hi);
        for (std::size_t i = 0; i < N - r; i+= step) {
            __m256 v = _mm256_loadu_ps(px + i);
            __m256 lt = _mm256_cmp_ps(v, vlo, _CMP_LT_OQ);
            v = _mm256_or_ps(_mm256_and_ps(lt, vlo), _mm256_andnot_ps(lt, v));
            __m256 gt = _mm256_cmp_ps(v, vhi, _CMP_GT_OQ);
            v = _mm256_or_ps(_mm256_and_ps(gt, vhi), _mm256_andnot_ps(gt, v));
            _mm256_storeu_ps(pz + i, v);
        }
        for (std::size_t i = N - r; i < N; i++) {
            z[i] = x[i] < lo ? lo : (x[i] > hi ? hi : x[i]);
        }
        return;
    }

    inline static float dot(const float* __restrict x1,
                           const float* x2,
                           std::size_t N)
    {
        const float *px1 = x1;
        const float *px2 = x2;
        std::size_t r = N%8;
        __m256 vecx1;
        __m256 vecx2;
        __m256 vecy = _mm256_setzero_ps();
        for (std::size_t i = 0; i < N - r; i+=8) {
            vecx1 = _mm256_loadu_ps(px1 + i);
            vecx2 = _mm256_loadu_ps(px2 + i);
            vecy = _mm256_fmadd_ps(vecx1, vecx2, vecy);
        }
        /* sum up result */
        float s = reduce(vecy);
        /* dot the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += px1[i]*px2[i];
        }
        return s;
    }

    /*
       ================================================================
       [2026-12 R1.26 / Part 25 C1a] `dot` 的 **4 累加器**版本

       原 `dot` 是单累加器: `vecy = fmadd(x1, x2, vecy)` 是一条**串行依赖链**,
       每 8 个元素都要等一次 FMA 延迟 (4~5 拍); 4 条独立链之后变成吞吐受限。

       ⚠ **会改舍入**: 累加被分成 4 组、最后合并, 所以与单累加器**不逐位相同**
         —— 这是 C3 的典型情形, 因此由 `simdops::dot4()` 开关控制, **默认关**
         (存量 golden 指纹一律不动); 打开方式 `CHESS_DOT4=1`。
       ⚠ 尾部 (N%8) 仍是标量顺序累加, 与旧实现同序。
       ================================================================
    */
    inline static float dot4(const float* __restrict x1,
                             const float* __restrict x2,
                             std::size_t N)
    {
        const std::size_t r = N % 8;
        const std::size_t nv = N - r;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 32 <= nv; i += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i),      _mm256_loadu_ps(x2 + i),      a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i + 8),  _mm256_loadu_ps(x2 + i + 8),  a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i + 16), _mm256_loadu_ps(x2 + i + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i + 24), _mm256_loadu_ps(x2 + i + 24), a3);
        }
        for (; i < nv; i += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), _mm256_loadu_ps(x2 + i), a0);
        }
        __m256 v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        float s = reduce(v);
        for (std::size_t k = nv; k < N; k++) { s += x1[k] * x2[k]; }
        return s;
    }

    inline static double norm2s(const double* __restrict x1, const double* x2, std::size_t N)
    {
        const double *px1 = x1;
        const double *px2 = x2;
        std::size_t r = N%4;
        __m256d vecx1;
        __m256d vecx2;
        __m256d vecx;
        __m256d vecy = _mm256_setzero_pd();
        for (std::size_t i = 0; i < N - r; i+=4) {
            vecx1 = _mm256_loadu_pd(px1 + i);
            vecx2 = _mm256_loadu_pd(px2 + i);
            vecx = _mm256_sub_pd(vecx1, vecx2);
            vecy = _mm256_fmadd_pd(vecx, vecx, vecy);
        }
        /* sum up result */
        double s = reduce(vecy);
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += (px1[i] - px2[i])*(px1[i] - px2[i]);
        }
        return s;
    }

    inline static float norm2s(const float* __restrict x1, const float* x2, std::size_t N)
    {
        const float *px1 = x1;
        const float *px2 = x2;
        std::size_t r = N%8;
        __m256 vecx1;
        __m256 vecx2;
        __m256 vecx;
        __m256 vecy = _mm256_setzero_ps();
        for (std::size_t i = 0; i < N - r; i+=8) {
            vecx1 = _mm256_loadu_ps(px1 + i);
            vecx2 = _mm256_loadu_ps(px2 + i);
            vecx = _mm256_sub_ps(vecx1, vecx2);
            vecy = _mm256_fmadd_ps(vecx, vecx, vecy);
        }
        /* sum up result */
        float s = reduce(vecy);
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += (px1[i] - px2[i])*(px1[i] - px2[i]);
        }
        return s;
    }

    inline static double variance(const double* __restrict x,  double  u, std::size_t N)
    {
        const double *px = x;
        std::size_t r = N%4;
        __m256d vecx1;
        __m256d vecu = _mm256_set1_pd(u);
        __m256d vecx;
        __m256d vecy = _mm256_setzero_pd();
        for (std::size_t i = 0; i < N - r; i+=4) {
            vecx1 = _mm256_loadu_pd(px + i);
            vecx = _mm256_sub_pd(vecx1, vecu);
            vecy = _mm256_fmadd_pd(vecx, vecx, vecy);
        }
        /* sum up result */
        double s = reduce(vecy);
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += (px[i] - u)*(px[i] - u);
        }
        return s/double(N);
    }

    /*
       ================================================================
       [2026-12 R1.23 · 重建] fp16 常驻权重: 转换 + GEMV
       ================================================================
       用途见 `simd_ops.hpp` 的 fp16 段: `toHalf()` 把 fp32 权重舍入成 fp16 常驻,
       前向走 `gemvHalf`（权重少读一半字节）。约定:
         * `f32ToHalf` 是**软件** float->half（RNE），不依赖 F16C 的 `_mm256_cvtph2ps`
           —— 本机 MSVC 14.44 缺 `_mm256_cvtph2ps`（R1.10 实测 C3861），所以
           half->float 也只能用两次 128 位的 `_mm_cvtph_ps` 拼出来。
         * `gemvHalf` 是**累加**语义 (`z[i] +=`)，4 个独立累加器。
         * `n` 一律是**元素个数**，尾部标量收尾。
       ================================================================
    */
    inline static std::uint16_t f32ToHalf(float v)
    {
        std::uint32_t x;
        std::memcpy(&x, &v, sizeof(x));
        const std::uint32_t sign = (x >> 16) & 0x8000u;
        const std::uint32_t expo = (x >> 23) & 0xFFu;
        const std::uint32_t mant = x & 0x7FFFFFu;
        if (expo == 0xFFu) {                      /* inf / NaN */
            if (mant == 0u) { return (std::uint16_t)(sign | 0x7C00u); }
            std::uint32_t m = mant >> 13;
            if (m == 0u) { m = 1u; }              /* 保证 NaN 仍是 NaN */
            return (std::uint16_t)(sign | 0x7C00u | m);
        }
        const int e = (int)expo - 127 + 15;
        if (e >= 31) { return (std::uint16_t)(sign | 0x7C00u); }    /* 上溢 -> inf */
        if (e <= 0) {
            if (e < -10) { return (std::uint16_t)sign; }            /* 下溢 -> 0 */
            const std::uint32_t m = mant | 0x800000u;
            const unsigned shift = (unsigned)(14 - e);
            std::uint32_t r = m >> shift;
            const std::uint32_t rem = m & ((1u << shift) - 1u);
            const std::uint32_t halfway = 1u << (shift - 1u);
            if (rem > halfway || (rem == halfway && (r & 1u) != 0u)) { r += 1u; }
            return (std::uint16_t)(sign | r);
        }
        std::uint32_t r = ((std::uint32_t)e << 10) | (mant >> 13);
        const std::uint32_t rem = mant & 0x1FFFu;
        /* 进位会自然进到指数位, 不需要特判 */
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) { r += 1u; }
        return (std::uint16_t)(sign | r);
    }

    inline static void f32x4ToHalf(const float* __restrict src, std::uint16_t* __restrict dst)
    {
        dst[0] = f32ToHalf(src[0]);
        dst[1] = f32ToHalf(src[1]);
        dst[2] = f32ToHalf(src[2]);
        dst[3] = f32ToHalf(src[3]);
    }

    /* half -> float 的标量版（尾部与软件回退用） */
    inline static float halfToF32(std::uint16_t h)
    {
        const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
        const std::uint32_t expo = (std::uint32_t)(h >> 10) & 0x1Fu;
        const std::uint32_t mant = (std::uint32_t)(h & 0x3FFu);
        std::uint32_t bits;
        if (expo == 0u) {
            if (mant == 0u) {
                bits = sign;
            } else {                              /* 次正规: 规格化 */
                std::uint32_t m = mant;
                std::uint32_t e = 127u - 15u + 1u;
                while ((m & 0x400u) == 0u) { m <<= 1; e -= 1u; }
                m &= 0x3FFu;
                bits = sign | (e << 23) | (m << 13);
            }
        } else if (expo == 0x1Fu) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((expo + (127u - 15u)) << 23) | (mant << 13);
        }
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    /* 8 个 half -> 8 个 float（两次 128 位 cvtph, 见上面的说明） */
    inline static __m256 half8ToFloat(const std::uint16_t* __restrict h)
    {
        const __m128i lo = _mm_loadu_si128((const __m128i*)h);
        const __m128i hi = _mm_loadu_si128((const __m128i*)(h + 4));
        const __m256 v = _mm256_castps128_ps256(_mm_cvtph_ps(lo));
        return _mm256_insertf128_ps(v, _mm_cvtph_ps(hi), 1);
    }

    /* z[i] += sum_k float(W[i][k]) * x[k]   (W 为 fp16 行主序; 累加语义) */
    inline static void gemvHalf(float* __restrict z, std::size_t rows,
                                const std::uint16_t* __restrict W,
                                std::size_t kdim, const float* __restrict x)
    {
        for (std::size_t i = 0; i < rows; i++) {
            const std::uint16_t* wr = W + i * kdim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            std::size_t k = 0;
            for (; k + 32 <= kdim; k += 32) {
                a0 = _mm256_fmadd_ps(half8ToFloat(wr + k),      _mm256_loadu_ps(x + k),      a0);
                a1 = _mm256_fmadd_ps(half8ToFloat(wr + k + 8),  _mm256_loadu_ps(x + k + 8),  a1);
                a2 = _mm256_fmadd_ps(half8ToFloat(wr + k + 16), _mm256_loadu_ps(x + k + 16), a2);
                a3 = _mm256_fmadd_ps(half8ToFloat(wr + k + 24), _mm256_loadu_ps(x + k + 24), a3);
            }
            for (; k + 8 <= kdim; k += 8) {
                a0 = _mm256_fmadd_ps(half8ToFloat(wr + k), _mm256_loadu_ps(x + k), a0);
            }
            /* ⚠ `reduce` 的形参是**非 const 引用**（它会就地做 hadd），所以这里不能写 const */
            __m256 v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            float s = reduce(v);
            for (; k < kdim; k++) { s += halfToF32(wr[k]) * x[k]; }
            z[i] += s;
        }
    }

    /*
       ================================================================
       [2026-12 R1.23 · 重建] INT8 / Q8_0 常驻权重（llm.asm 的 abs/sign 手法）
       ================================================================
       布局（与 `layer.h` 的 buildQ8 约定）: 每行 = `[kpad 个 int8][kpad/32 个 float scale]`,
       行跨距 `q8RowStride(kpad)` = 64 B 对齐。

       点积的关键手法: w·x = |w| · (x·sign(w))。于是
         vpsignb(vw, vw)      -> |w|            (0 仍是 0)
         vpsignb(vx, vw)      -> x·sign(w)      (w=0 时为 0, 而那一位的乘积本来也是 0)
         vpmaddubsw(|w|, ...) -> 相邻两两相加成 16 位（|w|<=128, |x.sign|<=127 ⇒ 不溢出）
         vpmaddwd(..., 1)     -> 8 个 int32
       量化必须把 int8 夹到 [-127,127]（不能出现 -128，否则 psignb 取负会回绕）。
       ================================================================
    */
    inline static __m256i q8BlockI32(const std::int8_t* __restrict w,
                                     const std::int8_t* __restrict x)
    {
        const __m256i vw = _mm256_loadu_si256((const __m256i*)w);
        const __m256i vx = _mm256_loadu_si256((const __m256i*)x);
        const __m256i aw = _mm256_sign_epi8(vw, vw);     /* |w| */
        const __m256i sx = _mm256_sign_epi8(vx, vw);     /* x * sign(w) */
        const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
        return _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    }

    inline static std::size_t q8RowStride(std::size_t kpad)
    {
        const std::size_t nb = kpad / 32;
        const std::size_t bytes = kpad + nb * sizeof(float);
        return (bytes + 63u) / 64u * 64u;
    }

    /* x[kpad] -> xq[kpad] int8 + xs[kpad/32] float（每 32 一个对称 scale） */
    inline static void quantizeQ8(const float* __restrict x, std::size_t kpad,
                                  std::int8_t* __restrict xq, float* __restrict xs)
    {
        const std::size_t nb = kpad / 32;
        for (std::size_t b = 0; b < nb; b++) {
            const float* xb = x + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                const float a = std::fabs(xb[i]);
                if (a > amax) { amax = a; }
            }
            const float d = (amax > 0.0f) ? amax / 127.0f : 0.0f;
            const float id = (d > 0.0f) ? 1.0f / d : 0.0f;
            xs[b] = d;
            for (int i = 0; i < 32; i++) {
                float q = std::nearbyint(xb[i] * id);
                if (q > 127.0f) { q = 127.0f; }
                if (q < -127.0f) { q = -127.0f; }
                xq[b * 32 + i] = (std::int8_t)q;
            }
        }
    }

    /* z[i] += sum_k W[i][k]*x[k]（W 为上面的行内 Q8 布局, xq/xs 是量化后的激活） */
    inline static void gemvQ8(float* __restrict z, std::size_t rows,
                              const void* __restrict W, std::size_t kpad,
                              const std::int8_t* __restrict xq,
                              const float* __restrict xs)
    {
        const std::size_t nb = kpad / 32;
        const std::size_t stride = q8RowStride(kpad);
        const unsigned char* base = (const unsigned char*)W;
        for (std::size_t r = 0; r < rows; r++) {
            const unsigned char* row = base + r * stride;
            const std::int8_t* wq = (const std::int8_t*)row;
            const float* ws = (const float*)(row + kpad);
            /*
               ⚠ 这里**不能**每个块都做一次横向归约（storeu + 7 次标量加）：
               那样 1710x1710 只有 9.46 GB/s，比应有值慢 2.4 倍。正确写法是
               8 条 lane **各自**累加（块内 scale 乘进 lane 就行），整行结束才归约一次。
               (Part 24 的重建读数: 9.46 -> 22.x GB/s)
            */
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            std::size_t b = 0;
            for (; b + 4 <= nb; b += 4) {
                const __m256 s0 = _mm256_set1_ps(ws[b]     * xs[b]);
                const __m256 s1 = _mm256_set1_ps(ws[b + 1] * xs[b + 1]);
                const __m256 s2 = _mm256_set1_ps(ws[b + 2] * xs[b + 2]);
                const __m256 s3 = _mm256_set1_ps(ws[b + 3] * xs[b + 3]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8BlockI32(wq + (b)     * 32, xq + (b)     * 32)), s0, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8BlockI32(wq + (b + 1) * 32, xq + (b + 1) * 32)), s1, a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8BlockI32(wq + (b + 2) * 32, xq + (b + 2) * 32)), s2, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8BlockI32(wq + (b + 3) * 32, xq + (b + 3) * 32)), s3, a3);
            }
            for (; b < nb; b++) {
                const __m256 sc = _mm256_set1_ps(ws[b] * xs[b]);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8BlockI32(wq + b * 32, xq + b * 32)), sc, a0);
            }
            __m256 v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            z[r] += reduce(v);
        }
    }

    /*
       ================================================================
       [2026-12 R1.23 · 重建] 向量化的 tanh / GELU(f) / GELU'(df)
       ================================================================
       标量 `RL::Gelu::f` 在本机是 **20.14 ns/元素**（MSVC 的 `tanhf`），seq 骨干每步
       2 块 x 90 x 192 = 34,560 个元素、正向 + 反向各一遍。这里用**已有的 Cephes exp**
       拼 tanh:  tanh(x) = (e^(2x) - 1) / (e^(2x) + 1),  2x 夹到 [-80, 80]
       绝对误差 ~6e-8；x 很大时在 float 里精确等于 ±1；x 很小时没有 `1-2/(t+1)` 的抵消。

       ⚠ **不要**用本文件里那个老的 `gelu()`：它的有理 tanh 在 |x|>=4 靠 min/max 截断
         到 ±1，绝对误差到 1.8e-4（x=-3.7924 处真值 -1.82e-4 它返回精确的 0），
         而且只有 f、没有 df。判据见 Part 22.4 的 [I2] 表。
       ================================================================
    */
    inline static __m256 tanh256_ps(__m256 x)
    {
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 two = _mm256_set1_ps(2.0f);
        __m256 t = _mm256_mul_ps(x, two);
        t = _mm256_min_ps(t, _mm256_set1_ps(80.0f));       /* exp(80) = 5.5e34 < FLT_MAX */
        t = _mm256_max_ps(t, _mm256_set1_ps(-80.0f));      /* exp(-80) = 1.8e-35 > 0 */
        const __m256 e = exp256_ps(t);
        return _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
    }

    inline static void tanhF(float* __restrict y, const float* __restrict x, std::size_t n)
    {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(y + i, tanh256_ps(_mm256_loadu_ps(x + i)));
        }
        for (; i < n; i++) { y[i] = std::tanh(x[i]); }
    }

    /* f(x) = 0.5 x (1 + tanh(c1 (x + c2 x^3)))  —— 与 activate.h 的 RL::Gelu 同式 */
    inline static __m256 geluF256_ps(__m256 x)
    {
        const __m256 c1 = _mm256_set1_ps(0.79788456080287f);
        const __m256 c2 = _mm256_set1_ps(0.044715f);
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 x2 = _mm256_mul_ps(x, x);
        __m256 inner = _mm256_mul_ps(x2, x);                 /* x^3 */
        inner = _mm256_mul_ps(inner, c2);
        inner = _mm256_add_ps(inner, x);                     /* x + c2 x^3 */
        inner = _mm256_mul_ps(inner, c1);
        const __m256 t = tanh256_ps(inner);
        return _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(one, t), x), half);
    }

    /* df(x) = 0.5 (1 + t + x (c1 (1 + 3 c2 x^2) (1 - t^2)))  —— 同式 */
    inline static __m256 geluDf256_ps(__m256 x)
    {
        const __m256 c1 = _mm256_set1_ps(0.79788456080287f);
        const __m256 c2 = _mm256_set1_ps(0.044715f);
        const __m256 c3 = _mm256_set1_ps(0.134145f);         /* 3 c2 */
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 x2 = _mm256_mul_ps(x, x);
        __m256 inner = _mm256_mul_ps(_mm256_mul_ps(x2, x), c2);
        inner = _mm256_mul_ps(_mm256_add_ps(inner, x), c1);
        const __m256 t = tanh256_ps(inner);
        __m256 q = _mm256_mul_ps(x2, c3);
        q = _mm256_add_ps(q, one);                           /* 1 + 3 c2 x^2 */
        q = _mm256_mul_ps(q, c1);                            /* c1 (1 + 3 c2 x^2) */
        const __m256 t2 = _mm256_mul_ps(t, t);
        q = _mm256_mul_ps(q, _mm256_sub_ps(one, t2));        /* c1 (...) (1 - t^2) */
        q = _mm256_mul_ps(q, x);                             /* x (...) */
        q = _mm256_add_ps(q, _mm256_add_ps(one, t));
        return _mm256_mul_ps(q, half);
    }

    inline static void geluF(float* __restrict y, const float* __restrict x, std::size_t n)
    {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(y + i, geluF256_ps(_mm256_loadu_ps(x + i)));
        }
        for (; i < n; i++) {
            const float xi = x[i];
            const float t = std::tanh(0.79788456080287f * (xi + 0.044715f * xi * xi * xi));
            y[i] = 0.5f * xi * (1.0f + t);
        }
    }

    inline static void geluDf(float* __restrict y, const float* __restrict x, std::size_t n)
    {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(y + i, geluDf256_ps(_mm256_loadu_ps(x + i)));
        }
        for (; i < n; i++) {
            const float xi = x[i];
            const float t = std::tanh(0.79788456080287f * (xi + 0.044715f * xi * xi * xi));
            y[i] = 0.5f * (1.0f + t + xi * (0.79788456080287f * (1.0f + 3.0f * 0.044715f * xi * xi) * (1.0f - t * t)));
        }
    }

    inline static float variance(const float* __restrict x,  float  u, std::size_t N)
    {
        const float *px = x;
        std::size_t r = N%8;
        __m256 vecx1;
        __m256 vecu = _mm256_set1_ps(u);
        __m256 vecx;
        __m256 vecy = _mm256_setzero_ps();
        for (std::size_t i = 0; i < N - r; i+=8) {
            vecx1 = _mm256_loadu_ps(px + i);
            vecx = _mm256_sub_ps(vecx1, vecu);
            vecy = _mm256_fmadd_ps(vecx, vecx, vecy);
        }
        /* sum up result */
        float s = reduce(vecy);
        /* the rest elements */
        for (std::size_t i = N - r; i < N; i++) {
            s += (px[i] - u)*(px[i] - u);
        }
        return s/float(N);
    }

    inline static void matMul(double* __restrict z, std::size_t zRow, std::size_t zCol,
                              const double* __restrict x, std::size_t xRow, std::size_t xCol,
                              const double* __restrict y, std::size_t yRow, std::size_t yCol)
    {
        const double *x_ = x;
        const double *y_ = y;
        double *z_ = z;
        std::size_t r = zCol%4;
        for (std::size_t i = 0; i < zRow; i++) {
            for (std::size_t k = 0; k < xCol; k++) {
                double xik = x_[i*xCol + k];
                __m256d vecx = _mm256_set1_pd(xik);
                for (std::size_t j = 0; j < zCol - r; j+=4) {
                    __m256d vecy = _mm256_loadu_pd(y_ + k*yCol + j);
                    __m256d vecz = _mm256_loadu_pd(z_ + i*zCol + j);
                    /* _mm256_fmadd_ps(a, b, c): a*b + c */
                    vecz = _mm256_fmadd_pd(vecx, vecy, vecz);
                    /* store result */
                    _mm256_storeu_pd(z_ + i*zCol + j, vecz);
                }
                for (std::size_t j = zCol - r; j < zCol; j++) {
                    z_[i*zCol + j] += xik * y_[k*yCol + j];
                }
            }
        }
        return;
    }

    inline static void matMul16(double* __restrict z, std::size_t zRow, std::size_t zCol,
                                const double* __restrict x, std::size_t xRow, std::size_t xCol,
                                const double* __restrict y, std::size_t yRow, std::size_t yCol)
    {
        const double *x_ = x;
        const double *y_ = y;
        double *z_ = z;
        std::size_t r1 = xCol%4;
        std::size_t r2 = zCol%4;
        double xik[4];
        __m256d vecx[4];
        __m256d vecy[4];
        __m256d vecz;
        for (std::size_t i = 0; i < zRow; i++) {
            for (std::size_t k = 0; k < xCol - r1; k+=4) {
                xik[0] = x_[i*xCol + k];
                xik[1] = x_[i*xCol + k + 1];
                xik[2] = x_[i*xCol + k + 2];
                xik[3] = x_[i*xCol + k + 3];
                vecx[0] = _mm256_set1_pd(xik[0]);
                vecx[1] = _mm256_set1_pd(xik[1]);
                vecx[2] = _mm256_set1_pd(xik[2]);
                vecx[3] = _mm256_set1_pd(xik[3]);
                for (std::size_t j = 0; j < zCol - r2; j+=4) {
                    /* put 8 float into __m256 */
                    vecy[0] = _mm256_loadu_pd(y_ + k*yCol + j);
                    vecy[1] = _mm256_loadu_pd(y_ + (k + 1)*yCol + j);
                    vecy[2] = _mm256_loadu_pd(y_ + (k + 2)*yCol + j);
                    vecy[3] = _mm256_loadu_pd(y_ + (k + 3)*yCol + j);
                    vecz  = _mm256_loadu_pd(z_ + i*zCol + j);
                    /* _mm256_fmadd_ps(a, b, c): a*b + c */
                    vecz = _mm256_fmadd_pd(vecx[0], vecy[0], vecz);
                    vecz = _mm256_fmadd_pd(vecx[1], vecy[1], vecz);
                    vecz = _mm256_fmadd_pd(vecx[2], vecy[2], vecz);
                    vecz = _mm256_fmadd_pd(vecx[3], vecy[3], vecz);
                    /* store result */
                    _mm256_storeu_pd(z_ + i*zCol + j, vecz);
                }
                for (std::size_t j = zCol - r2; j < zCol; j++) {
                    z_[i*zCol + j] += xik[0] * y_[k*yCol + j];
                    z_[i*zCol + j] += xik[1] * y_[(k + 1)*yCol + j];
                    z_[i*zCol + j] += xik[2] * y_[(k + 2)*yCol + j];
                    z_[i*zCol + j] += xik[3] * y_[(k + 3)*yCol + j];
                }
            }
        }
        return;
    }

    inline static void matMul(float* __restrict z, std::size_t zRow, std::size_t zCol,
                              const float* __restrict x, std::size_t xRow, std::size_t xCol,
                              const float* __restrict y, std::size_t yRow, std::size_t yCol)
    {
        /*
            origin:
                https://blog.csdn.net/StandCrow/article/details/120206063
        */
        const float *x_ = x;
        const float *y_ = y;
        float *z_ = z;
        std::size_t r = zCol%8;
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        for (std::size_t i = 0; i < zRow; i++) {
            for (std::size_t k = 0; k < xCol; k++) {
                float xik = x_[i*xCol + k];
                vecx = _mm256_set1_ps(xik);
                for (std::size_t j = 0; j < zCol - r; j+=8) {
                    /* put 8 float into __m256 */
                    vecy = _mm256_loadu_ps(y_ + k*yCol + j);
                    vecz = _mm256_loadu_ps(z_ + i*zCol + j);
                    /* _mm256_fmadd_ps(a, b, c): a*b + c */
                    vecz = _mm256_fmadd_ps(vecx, vecy, vecz);
                    /* store result */
                    _mm256_storeu_ps(z_ + i*zCol + j, vecz);
                }
                /* the rest column */
                for (std::size_t j = zCol - r; j < zCol; j++) {
                    z_[i*zCol + j] += xik * y_[k*yCol + j];
                }
            }
        }
        return;
    }

    inline static void matMul64(float* __restrict z, std::size_t zRow, std::size_t zCol,
                                const float* __restrict x, std::size_t xRow, std::size_t xCol,
                                const float* __restrict y, std::size_t yRow, std::size_t yCol)
    {
        /*
           [2026-12 R1.24 · 重建 R1.6] **6 行 x 16 列**分块（12 个累加器）。

           旧实现每个输出元素都是: load z -> 依次 fma k=0..xCol-1 -> store; 但它每处理
           一个 (i, j 块) 就把 y 的 8 个 k 行**重新加载**一遍, 而且每 8 个 FMA 就要一次
           `_mm256_set1_ps` 广播 x —— 即**每次 FMA 摊到一次广播**。

           这里只改分块, 不动算术: 12 个累加器从 z 出发, k 递增、每条 fma 一条链,
           于是每个输出元素的值链与旧实现**逐位相同**(判据: probe_matmul64_bitexact
           的字节级 memcmp, 34 个形状)。
           收益来自: 一次 x 广播同时喂两个 j 寄存器(16 列), 广播/FMA 比从 1.0 降到 0.5。

           寄存器预算: 12 累加器 + 2 个 y 向量 + 1 个 x 广播 = 15 个 ymm。
           边缘(行余数 / 8 宽列余 / 标量列余 / k 余数)一律走与旧实现**逐字相同**的语句。
        */
        const float *x_ = x;
        const float *y_ = y;
        float *z_ = z;
        const std::size_t r1 = xCol % 8;
        const std::size_t r2 = zCol % 8;
        const std::size_t kEnd = xCol - r1;              /* k 的 8 对齐上界 */
        const std::size_t jEnd8 = zCol - r2;             /* 列的 8 对齐上界 */
        const std::size_t jEnd16 = jEnd8 - (jEnd8 % 16); /* 列的 16 对齐上界 */
        const std::size_t iEnd6 = zRow - (zRow % 6);     /* 行的 6 对齐上界 */

        /* ================= 主路径: 6 行 x 16 列 ================= */
        for (std::size_t i = 0; i < iEnd6; i += 6) {
            const float *x0 = x_ + (i + 0) * xCol;
            const float *x1 = x_ + (i + 1) * xCol;
            const float *x2 = x_ + (i + 2) * xCol;
            const float *x3 = x_ + (i + 3) * xCol;
            const float *x4 = x_ + (i + 4) * xCol;
            const float *x5 = x_ + (i + 5) * xCol;
            float *z0 = z_ + (i + 0) * zCol;
            float *z1 = z_ + (i + 1) * zCol;
            float *z2 = z_ + (i + 2) * zCol;
            float *z3 = z_ + (i + 3) * zCol;
            float *z4 = z_ + (i + 4) * zCol;
            float *z5 = z_ + (i + 5) * zCol;
            for (std::size_t k = 0; k < kEnd; k += 8) {
                for (std::size_t j = 0; j < jEnd16; j += 16) {
                    /* 起点是**已存在的 z**（不是 0）—— 逐位相同的前提 */
                    __m256 a0 = _mm256_loadu_ps(z0 + j),      b0 = _mm256_loadu_ps(z0 + j + 8);
                    __m256 a1 = _mm256_loadu_ps(z1 + j),      b1 = _mm256_loadu_ps(z1 + j + 8);
                    __m256 a2 = _mm256_loadu_ps(z2 + j),      b2 = _mm256_loadu_ps(z2 + j + 8);
                    __m256 a3 = _mm256_loadu_ps(z3 + j),      b3 = _mm256_loadu_ps(z3 + j + 8);
                    __m256 a4 = _mm256_loadu_ps(z4 + j),      b4 = _mm256_loadu_ps(z4 + j + 8);
                    __m256 a5 = _mm256_loadu_ps(z5 + j),      b5 = _mm256_loadu_ps(z5 + j + 8);
                    for (int kk = 0; kk < 8; kk++) {
                        const float *yk = y_ + (k + kk) * yCol + j;
                        const __m256 yl = _mm256_loadu_ps(yk);
                        const __m256 yh = _mm256_loadu_ps(yk + 8);
                        __m256 xb;
                        xb = _mm256_broadcast_ss(x0 + k + kk); a0 = _mm256_fmadd_ps(xb, yl, a0); b0 = _mm256_fmadd_ps(xb, yh, b0);
                        xb = _mm256_broadcast_ss(x1 + k + kk); a1 = _mm256_fmadd_ps(xb, yl, a1); b1 = _mm256_fmadd_ps(xb, yh, b1);
                        xb = _mm256_broadcast_ss(x2 + k + kk); a2 = _mm256_fmadd_ps(xb, yl, a2); b2 = _mm256_fmadd_ps(xb, yh, b2);
                        xb = _mm256_broadcast_ss(x3 + k + kk); a3 = _mm256_fmadd_ps(xb, yl, a3); b3 = _mm256_fmadd_ps(xb, yh, b3);
                        xb = _mm256_broadcast_ss(x4 + k + kk); a4 = _mm256_fmadd_ps(xb, yl, a4); b4 = _mm256_fmadd_ps(xb, yh, b4);
                        xb = _mm256_broadcast_ss(x5 + k + kk); a5 = _mm256_fmadd_ps(xb, yl, a5); b5 = _mm256_fmadd_ps(xb, yh, b5);
                    }
                    _mm256_storeu_ps(z0 + j, a0); _mm256_storeu_ps(z0 + j + 8, b0);
                    _mm256_storeu_ps(z1 + j, a1); _mm256_storeu_ps(z1 + j + 8, b1);
                    _mm256_storeu_ps(z2 + j, a2); _mm256_storeu_ps(z2 + j + 8, b2);
                    _mm256_storeu_ps(z3 + j, a3); _mm256_storeu_ps(z3 + j + 8, b3);
                    _mm256_storeu_ps(z4 + j, a4); _mm256_storeu_ps(z4 + j + 8, b4);
                    _mm256_storeu_ps(z5 + j, a5); _mm256_storeu_ps(z5 + j + 8, b5);
                }
                /* 8 宽列余 [jEnd16, jEnd8): 与旧实现的 1 行内核逐字相同, 6 行各来一遍 */
                for (std::size_t j = jEnd16; j < jEnd8; j += 8) {
                    const float *yp = y_ + (k + 0) * yCol + j;
                    __m256 yv[8];
                    yv[0] = _mm256_loadu_ps(yp);
                    yv[1] = _mm256_loadu_ps(yp + yCol);
                    yv[2] = _mm256_loadu_ps(yp + 2 * yCol);
                    yv[3] = _mm256_loadu_ps(yp + 3 * yCol);
                    yv[4] = _mm256_loadu_ps(yp + 4 * yCol);
                    yv[5] = _mm256_loadu_ps(yp + 5 * yCol);
                    yv[6] = _mm256_loadu_ps(yp + 6 * yCol);
                    yv[7] = _mm256_loadu_ps(yp + 7 * yCol);
                    for (int row = 0; row < 6; row++) {
                        const float *xr = x_ + (i + (std::size_t)row) * xCol + k;
                        float *zr = z_ + (i + (std::size_t)row) * zCol + j;
                        __m256 vz = _mm256_loadu_ps(zr);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 0), yv[0], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 1), yv[1], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 2), yv[2], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 3), yv[3], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 4), yv[4], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 5), yv[5], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 6), yv[6], vz);
                        vz = _mm256_fmadd_ps(_mm256_broadcast_ss(xr + 7), yv[7], vz);
                        _mm256_storeu_ps(zr, vz);
                    }
                }
                /* 标量列余 [jEnd8, zCol): 与旧实现逐字相同的 8 条语句 */
                for (std::size_t j = jEnd8; j < zCol; j++) {
                    for (int row = 0; row < 6; row++) {
                        float *zp = z_ + (i + (std::size_t)row) * zCol + j;
                        const float *xp = x_ + (i + (std::size_t)row) * xCol + k;
                        zp[0] += xp[0] * y_[(k + 0) * yCol + j];
                        zp[0] += xp[1] * y_[(k + 1) * yCol + j];
                        zp[0] += xp[2] * y_[(k + 2) * yCol + j];
                        zp[0] += xp[3] * y_[(k + 3) * yCol + j];
                        zp[0] += xp[4] * y_[(k + 4) * yCol + j];
                        zp[0] += xp[5] * y_[(k + 5) * yCol + j];
                        zp[0] += xp[6] * y_[(k + 6) * yCol + j];
                        zp[0] += xp[7] * y_[(k + 7) * yCol + j];
                    }
                }
            }
            /* k 余数 [kEnd, xCol): 与旧实现逐字相同 */
            for (std::size_t k = kEnd; k < xCol; k++) {
                for (int row = 0; row < 6; row++) {
                    const float xik0 = x_[(i + (std::size_t)row) * xCol + k];
                    for (std::size_t j = 0; j < zCol; j++) {
                        z_[(i + (std::size_t)row) * zCol + j] += xik0 * y_[k * yCol + j];
                    }
                }
            }
        }

        /* ================= 行余数 [iEnd6, zRow): 旧实现逐字保留 ================= */
        for (std::size_t i = iEnd6; i < zRow; i++) {
            float xik[8];
            __m256 vecx[8];
            __m256 vecy[8];
            __m256 vecz;
            for (std::size_t k = 0; k < kEnd; k += 8) {
                xik[0] = x_[i*xCol + k];
                xik[1] = x_[i*xCol + k + 1];
                xik[2] = x_[i*xCol + k + 2];
                xik[3] = x_[i*xCol + k + 3];
                xik[4] = x_[i*xCol + k + 4];
                xik[5] = x_[i*xCol + k + 5];
                xik[6] = x_[i*xCol + k + 6];
                xik[7] = x_[i*xCol + k + 7];
                vecx[0] = _mm256_set1_ps(xik[0]);
                vecx[1] = _mm256_set1_ps(xik[1]);
                vecx[2] = _mm256_set1_ps(xik[2]);
                vecx[3] = _mm256_set1_ps(xik[3]);
                vecx[4] = _mm256_set1_ps(xik[4]);
                vecx[5] = _mm256_set1_ps(xik[5]);
                vecx[6] = _mm256_set1_ps(xik[6]);
                vecx[7] = _mm256_set1_ps(xik[7]);
                for (std::size_t j = 0; j < jEnd8; j += 8) {
                    vecy[0] = _mm256_loadu_ps(y_ + (k + 0)*yCol + j);
                    vecy[1] = _mm256_loadu_ps(y_ + (k + 1)*yCol + j);
                    vecy[2] = _mm256_loadu_ps(y_ + (k + 2)*yCol + j);
                    vecy[3] = _mm256_loadu_ps(y_ + (k + 3)*yCol + j);
                    vecy[4] = _mm256_loadu_ps(y_ + (k + 4)*yCol + j);
                    vecy[5] = _mm256_loadu_ps(y_ + (k + 5)*yCol + j);
                    vecy[6] = _mm256_loadu_ps(y_ + (k + 6)*yCol + j);
                    vecy[7] = _mm256_loadu_ps(y_ + (k + 7)*yCol + j);
                    vecz  = _mm256_loadu_ps(z_ + i*zCol + j);
                    vecz = _mm256_fmadd_ps(vecx[0], vecy[0], vecz);
                    vecz = _mm256_fmadd_ps(vecx[1], vecy[1], vecz);
                    vecz = _mm256_fmadd_ps(vecx[2], vecy[2], vecz);
                    vecz = _mm256_fmadd_ps(vecx[3], vecy[3], vecz);
                    vecz = _mm256_fmadd_ps(vecx[4], vecy[4], vecz);
                    vecz = _mm256_fmadd_ps(vecx[5], vecy[5], vecz);
                    vecz = _mm256_fmadd_ps(vecx[6], vecy[6], vecz);
                    vecz = _mm256_fmadd_ps(vecx[7], vecy[7], vecz);
                    _mm256_storeu_ps(z_ + i*zCol + j, vecz);
                }
                for (std::size_t j = jEnd8; j < zCol; j++) {
                    z_[i*zCol + j] += xik[0] * y_[(k + 0)*yCol + j];
                    z_[i*zCol + j] += xik[1] * y_[(k + 1)*yCol + j];
                    z_[i*zCol + j] += xik[2] * y_[(k + 2)*yCol + j];
                    z_[i*zCol + j] += xik[3] * y_[(k + 3)*yCol + j];
                    z_[i*zCol + j] += xik[4] * y_[(k + 4)*yCol + j];
                    z_[i*zCol + j] += xik[5] * y_[(k + 5)*yCol + j];
                    z_[i*zCol + j] += xik[6] * y_[(k + 6)*yCol + j];
                    z_[i*zCol + j] += xik[7] * y_[(k + 7)*yCol + j];
                }
            }
            for (std::size_t k = kEnd; k < xCol; k++) {
                const float xik0 = x_[i*xCol + k];
                for (std::size_t j = 0; j < zCol; j++) {
                    z_[i*zCol + j] += xik0 * y_[k*yCol + j];
                }
            }
        }
        return;
    }

    inline static void conv2d(float *y, std::size_t yC, std::size_t yH, std::size_t yW,
                              const float *kernels, std::size_t kN, std::size_t kC, std::size_t kH, std::size_t kW,
                              const float *x, std::size_t xC, std::size_t xH, std::size_t xW,
                              std::size_t stride=1, std::size_t padding=0)
    {
        const float *x_ = x;
        const float *kernels_ = kernels;
        float *y_ = y;
        __m256 vecx;
        __m256 vecy;
        __m256 vecz;
        std::size_t sK = kH*kW;
        std::size_t sY = yH*yW;
        std::size_t sX = xH*xW;
        std::size_t r = sK%8;
        for (std::size_t n = 0; n < yC; n++) {
            for (std::size_t i = 0; i < yH; i++) {
                for (std::size_t j = 0; j < yW; j++) {

                    std::size_t nij = n*sY + i*yW + j;
                    /* kernels */
                    for (std::size_t c = 0; c < kC; c++) {


                        for (std::size_t si = 0; si < sK; si++) {
                            std::size_t h = si/kW;
                            std::size_t k = si%kW;

                            /* map to input  */
                            std::size_t row = h + i*stride - padding;
                            std::size_t col = k + j*stride - padding;
                            if (row < 0 || row >= xH || col < 0 || col >= xW) {
                                continue;
                            }

                            std::size_t nchk = n*(kC*sK) + c*sK + h*kW + k;
                            std::size_t chw = c*sX + row*xW + col;
                            /* sum up all convolution result */

                            y_[nij] += kernels_[nchk]*x_[chw];

                        }

                    }
                }
            }
        }
        return;
    }

    inline static void transpose(double* __restrict y, std::size_t yRow, std::size_t yCol,
                                 const double* __restrict x, std::size_t xRow, std::size_t xCol)
    {

        /*
            origin:
                https://blog.csdn.net/artorias123/article/details/86524899

                suqure matrix required

            a0,a1,a2,a3             a0,b0,c0,d0
            b0,b1,b2,b3     ->      a1,b1,c1,d1
            c0,c1,c2,c3             a2,b2,c2,d2
            d0,d1,d2,d3             a3,b3,c3,d3

            __m256d = 4 x double
            +--+--+--+--+
            |a1|a2|a3|a4|   low: a1,a3    high: a2,a4
            +--+--+--+--+

            1. _mm256_unpacklo_pd:
                    pick the lows and sort
                    [(a0,a1,a2,a3), (b0,b1,b2,b3)] -> (a0,b0,a2,b2)

            2. _mm256_unpackhi_pd:
                    pick the highs and sort
                    [(a0,a1,a2,a3), (b0,b1,b2,b3)] -> (a1,b1,a3,b3)

            3. _mm256_permute4x64_pd:
                    permute elements by specific order
                    [(a0,a1,a2,a3), (3,2,1,0)b] -> (a3,a2,a1,a0),
                    (3,2,1,0)b -> (11,10,01,00) -> (00,01,10,11) -> 00011011 ->0x1b

            4. _mm256_blend_pd:
                    pick elements from a and b by paramter
                    [(a0,a1,a2,a3), (b0,b1,b2,b3), 0101] -> (a0,b1,a2,b3)
                    0101: 0 -> pick a, 1 -> pick b
            5. transpose4x4:
                    5.1 read all rows:
                                           a0,a1,a2,a3
                                     A =   b0,b1,b2,b3
                                           c0,c1,c2,c3
                                           d0,d1,d2,d3

                    5.2 permute each rows:
                        (2,3,0,1) -> (1,0,3,2) -> 01001110 -> 0x4e
                                            a2,a3,a0,a1
                        (2,3,0,1)A ->  P =  b2,b3,b0,b1
                                            c2,c3,c0,c1
                                            d2,d3,d0,d1

                    5.3 blend rows: 1100 -> 0x0c

                        (A0, P2)            a0,a1,c0,c1
                        (A1, P3)  ->  B =   b0,b1,d0,d1
                        (P0, A2)            a2,a3,c2,c3
                        (P1, A3)            b2,b3,d2,d3

                    5.4 pick low and high between rows:

                        pick low:  (B0,B1)      a0,b0,c0,d0
                        pick high: (B0,B1)  ->  a1,b1,c1,d1
                        pick low:  (B2,B3)      a2,b2,c2,d2
                        pick high: (B2,B3)      a3,b3,c3,d3

                    5.5 store

              6. transpose from A4x4 to Anxn


        */
        const double *px0 = x;
        const double *px1 = x + xCol;
        const double *px2 = x + 2*xCol;
        const double *px3 = x + 3*xCol;
        double *py0 = y;
        double *py1 = y + xCol;
        double *py2 = y + 2*xCol;
        double *py3 = y + 3*xCol;
        double *t = y + 4;
        __m256d A[4];
        __m256d P[4];
        __m256d B[4];
        __m256d C[4];
        for (std::size_t i = 0; i < xRow/4; i++) {
            for (std::size_t j = 0; j < xCol/4; j++) {
                /* load row elements */
                A[0] = _mm256_loadu_pd(px0);
                A[1] = _mm256_loadu_pd(px1);
                A[2] = _mm256_loadu_pd(px2);
                A[3] = _mm256_loadu_pd(px3);
                /* permute each rows: (0, 1, 2, 3) -> (2, 3, 0, 1) */
                P[0] = _mm256_permute4x64_pd(A[0], 0x4E);
                P[1] = _mm256_permute4x64_pd(A[1], 0x4E);
                P[2] = _mm256_permute4x64_pd(A[2], 0x4E);
                P[3] = _mm256_permute4x64_pd(A[3], 0x4E);
                /* blend */
                B[0] = _mm256_blend_pd(A[0], P[2], 0x0C);
                B[1] = _mm256_blend_pd(A[1], P[3], 0x0C);
                B[2] = _mm256_blend_pd(P[0], A[2], 0x0C);
                B[3] = _mm256_blend_pd(P[1], A[3], 0x0C);
                /* pick low and high */
                C[0] = _mm256_unpacklo_pd(B[0], B[1]);
                C[1] = _mm256_unpackhi_pd(B[0], B[1]);
                C[2] = _mm256_unpacklo_pd(B[2], B[3]);
                C[3] = _mm256_unpackhi_pd(B[2], B[3]);
                /* store */
                _mm256_storeu_pd(py0, C[0]);
                _mm256_storeu_pd(py1, C[1]);
                _mm256_storeu_pd(py2, C[2]);
                _mm256_storeu_pd(py3, C[3]);

                px0 += 4; py0 += 4*xCol;
                px1 += 4; py1 += 4*xCol;
                px2 += 4; py2 += 4*xCol;
                px3 += 4; py3 += 4*xCol;

            }
            px0 += 3*xRow; py0 = t;
            px1 += 3*xRow; py1 = t + xRow;
            px2 += 3*xRow; py2 = t + 2*xRow;
            px3 += 3*xRow; py3 = t + 3*xRow;
            t += 4;
        }
        return;
    }

    inline static void transpose(float* __restrict y, std::size_t yRow, std::size_t yCol,
                                 const float* __restrict x, std::size_t xRow, std::size_t xCol)
    {
        /*
           [2026-10] 本内核是本文件里**唯一**用对齐指令的地方: 16 处 `_mm_load_ps`（要求
           16 B 对齐）+ 8 处 `_mm256_store_ps`（要求 32 B 对齐）。`Tensor` 的存储现在由
           `RL::AlignAllocator32` 保证 32 B，所以从 `Tensor::val` 进来的指针是安全的;
           但它是 public 的、谁都能拿**普通指针**来调 —— 不对齐就是 #GP（不是"慢一点"）。

           所以这里加**守卫**: 不对齐就直接响亮失败，而不是赌运气。为什么不是"回退到标量
           转置": 这个内核的 y/x 布局约定是它自己的（8×8 分块 + 自己的行步长约定），
           在**没有人调用它**之前先猜一个可能错的标量回退，比崩掉更危险（本工程最恨的是
           "静默给错值"）。真要支持任意指针, 就照它的约定写回退并补一条断言测试。
        */
        if ((reinterpret_cast<std::size_t>(y) & 31u) != 0 ||
            (reinterpret_cast<std::size_t>(x) & 15u) != 0) {
            std::fprintf(stderr,
                         "[simd::transpose] 输入指针未对齐 (y=%p 需 32 B, x=%p 需 16 B) —— "
                         "这条内核要求对齐 (用了 _mm256_store_ps/_mm_load_ps)。\n"
                         "  用 `RL::Tensor_<float, RL::AlignAllocator32>` 的缓冲, 或先对齐再调用。\n",
                         (const void *)y, (const void *)x);
            std::fflush(stderr);
            std::abort();
        }

        const float *x_ = x;
        float *y_ = y;
        std::size_t r1 = xRow%8;
        std::size_t r2 = xCol%8;
        for (std::size_t i = 0; i < xRow - r1; i+=8) {
            for (std::size_t j = 0; j < xCol - r2; j+=8) {
                __m256 r[8];
                __m256 t[8];
                __m128 x1f[8];
                __m128 x2f[8];
                x1f[0] = _mm_load_ps(x_ + 0*8 + 0);
                x1f[1] = _mm_load_ps(x_ + 1*8 + 0);
                x1f[2] = _mm_load_ps(x_ + 2*8 + 0);
                x1f[3] = _mm_load_ps(x_ + 3*8 + 0);
                x1f[4] = _mm_load_ps(x_ + 0*8 + 4);
                x1f[5] = _mm_load_ps(x_ + 1*8 + 4);
                x1f[6] = _mm_load_ps(x_ + 2*8 + 4);
                x1f[7] = _mm_load_ps(x_ + 3*8 + 4);

                x2f[0] = _mm_load_ps(x_ + 4*8 + 0);
                x2f[1] = _mm_load_ps(x_ + 5*8 + 0);
                x2f[2] = _mm_load_ps(x_ + 6*8 + 0);
                x2f[3] = _mm_load_ps(x_ + 7*8 + 0);
                x2f[4] = _mm_load_ps(x_ + 4*8 + 4);
                x2f[5] = _mm_load_ps(x_ + 5*8 + 4);
                x2f[6] = _mm_load_ps(x_ + 6*8 + 4);
                x2f[7] = _mm_load_ps(x_ + 7*8 + 4);

                r[0] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[0]), x2f[0], 1);
                r[1] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[1]), x2f[1], 1);
                r[2] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[2]), x2f[2], 1);
                r[3] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[3]), x2f[3], 1);
                r[4] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[4]), x2f[4], 1);
                r[5] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[5]), x2f[5], 1);
                r[6] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[6]), x2f[6], 1);
                r[7] = _mm256_insertf128_ps(_mm256_castps128_ps256(x1f[7]), x2f[7], 1);

                t[0] = _mm256_unpacklo_ps(r[0], r[1]);
                t[1] = _mm256_unpackhi_ps(r[0], r[1]);
                t[2] = _mm256_unpacklo_ps(r[2], r[3]);
                t[3] = _mm256_unpackhi_ps(r[2], r[3]);
                t[4] = _mm256_unpacklo_ps(r[4], r[5]);
                t[5] = _mm256_unpackhi_ps(r[4], r[5]);
                t[6] = _mm256_unpacklo_ps(r[6], r[7]);
                t[7] = _mm256_unpackhi_ps(r[6], r[7]);

                __m256 v;

                v = _mm256_shuffle_ps(t[0], t[2], 0x4E);
                r[0] = _mm256_blend_ps(t[0], v, 0xCC);
                r[1] = _mm256_blend_ps(t[2], v, 0x33);

                v = _mm256_shuffle_ps(t[1], t[3], 0x4E);
                r[2] = _mm256_blend_ps(t[1], v, 0xCC);
                r[3] = _mm256_blend_ps(t[3], v, 0x33);

                v = _mm256_shuffle_ps(t[4],t[6], 0x4E);
                r[4] = _mm256_blend_ps(t[4], v, 0xCC);
                r[5] = _mm256_blend_ps(t[6], v, 0x33);

                v = _mm256_shuffle_ps(t[5],t[7], 0x4E);
                r[6] = _mm256_blend_ps(t[5], v, 0xCC);
                r[7] = _mm256_blend_ps(t[7], v, 0x33);

                _mm256_store_ps(y_ + 0*8, r[0]);
                _mm256_store_ps(y_ + 1*8, r[1]);
                _mm256_store_ps(y_ + 2*8, r[2]);
                _mm256_store_ps(y_ + 3*8, r[3]);
                _mm256_store_ps(y_ + 4*8, r[4]);
                _mm256_store_ps(y_ + 5*8, r[5]);
                _mm256_store_ps(y_ + 6*8, r[6]);
                _mm256_store_ps(y_ + 7*8, r[7]);

            }
        }


        return;
    }

    struct MatMul {

        inline static void ikkj(float* __restrict z, std::size_t zRow, std::size_t zCol,
                                const float* __restrict x, std::size_t xRow, std::size_t xCol,
                                const float* __restrict y, std::size_t yRow, std::size_t yCol)
        {
            const float *x_ = x;
            const float *y_ = y;
            float *z_ = z;
            std::size_t r = zCol%8;
            __m256 vecx;
            __m256 vecy;
            __m256 vecz;
            for (std::size_t i = 0; i < zRow; i++) {
                for (std::size_t k = 0; k < xCol; k++) {
                    float xik = x_[i*xCol + k];
                    vecx = _mm256_set1_ps(xik);
                    for (std::size_t j = 0; j < zCol - r; j+=8) {
                        /* put 8 float into __m256 */
                        vecy = _mm256_loadu_ps(y_ + k*yCol + j);
                        vecz = _mm256_loadu_ps(z_ + i*zCol + j);
                        /* _mm256_fmadd_ps(a, b, c): a*b + c */
                        vecz = _mm256_fmadd_ps(vecx, vecy, vecz);
                        /* store result */
                        _mm256_storeu_ps(z_ + i*zCol + j, vecz);
                    }
                    for (std::size_t j = zCol - r; j < zCol; j++) {
                        z_[i*zCol + j] += xik * y_[k*yCol + j];
                    }
                }
            }
            return;
        }

        static void kikj(float* __restrict z, std::size_t zRow, std::size_t zCol,
                         const float* __restrict x, std::size_t xRow, std::size_t xCol,
                         const float* __restrict y, std::size_t yRow, std::size_t yCol)
        {
            /*
                z = x^T * y :  z(i, j) += sum_k x(k, i) * y(k, j),  k in [0, xRow)

                [2026-12 R1.25 · 重建 R1.7] **4 行 x 16 列**分块 (8 个累加器)。
                原来每 (k, j 块) 都要 `load z -> fma -> store z` 一遍, 于是 z 被
                读写 xRow 次; 而且只有一条累加链, 每次 fma 都要等 4~5 拍延迟。

                这里把 8 个输出 (4 行 x 2 个 j 寄存器) 并排放进 8 个累加器:
                  * z 在整段 k 循环里**只读写一次**;
                  * 8 条**独立**的 fma 链 ⇒ 延迟被填满;
                  * 一次 x 广播同时喂两个 j 寄存器 (16 列)。

                逐位相同: 每个输出元素仍是"从初始的 z 出发、k 递增、逐条 fma"的
                同一条值链 —— 旧实现中间的 load/store 只是把同一个 float 存回去,
                不改变值。判据仍是 probe_matmul64_bitexact 的字节级 memcmp。
                寄存器: 8 累加器 + 2 个 y 向量 + 1 个 x 广播 = 11 ymm。
            */
            const float *x_ = x;
            const float *y_ = y;
            float *z_ = z;
            const std::size_t r = zCol % 8;
            const std::size_t jEnd8 = zCol - r;               /* 列的 8 对齐上界 */
            const std::size_t jEnd16 = jEnd8 - (jEnd8 % 16);  /* 列的 16 对齐上界 */
            const std::size_t iEnd4 = zRow - (zRow % 4);      /* 行的 4 对齐上界 */

            /* ================= 主路径: 4 行 x 16 列 ================= */
            for (std::size_t i = 0; i < iEnd4; i += 4) {
                float *z0 = z_ + (i + 0) * zCol;
                float *z1 = z_ + (i + 1) * zCol;
                float *z2 = z_ + (i + 2) * zCol;
                float *z3 = z_ + (i + 3) * zCol;
                for (std::size_t j = 0; j < jEnd16; j += 16) {
                    /* 起点是**已存在的 z** —— 逐位相同的前提 */
                    __m256 a0 = _mm256_loadu_ps(z0 + j), b0 = _mm256_loadu_ps(z0 + j + 8);
                    __m256 a1 = _mm256_loadu_ps(z1 + j), b1 = _mm256_loadu_ps(z1 + j + 8);
                    __m256 a2 = _mm256_loadu_ps(z2 + j), b2 = _mm256_loadu_ps(z2 + j + 8);
                    __m256 a3 = _mm256_loadu_ps(z3 + j), b3 = _mm256_loadu_ps(z3 + j + 8);
                    for (std::size_t k = 0; k < xRow; k++) {
                        const float *yp = y_ + k * yCol + j;
                        const __m256 yl = _mm256_loadu_ps(yp);
                        const __m256 yh = _mm256_loadu_ps(yp + 8);
                        const float *xp = x_ + k * xCol + i;
                        __m256 xb;
                        xb = _mm256_broadcast_ss(xp + 0); a0 = _mm256_fmadd_ps(xb, yl, a0); b0 = _mm256_fmadd_ps(xb, yh, b0);
                        xb = _mm256_broadcast_ss(xp + 1); a1 = _mm256_fmadd_ps(xb, yl, a1); b1 = _mm256_fmadd_ps(xb, yh, b1);
                        xb = _mm256_broadcast_ss(xp + 2); a2 = _mm256_fmadd_ps(xb, yl, a2); b2 = _mm256_fmadd_ps(xb, yh, b2);
                        xb = _mm256_broadcast_ss(xp + 3); a3 = _mm256_fmadd_ps(xb, yl, a3); b3 = _mm256_fmadd_ps(xb, yh, b3);
                    }
                    _mm256_storeu_ps(z0 + j, a0); _mm256_storeu_ps(z0 + j + 8, b0);
                    _mm256_storeu_ps(z1 + j, a1); _mm256_storeu_ps(z1 + j + 8, b1);
                    _mm256_storeu_ps(z2 + j, a2); _mm256_storeu_ps(z2 + j + 8, b2);
                    _mm256_storeu_ps(z3 + j, a3); _mm256_storeu_ps(z3 + j + 8, b3);
                }
                /* 8 宽列余 [jEnd16, jEnd8): 与旧实现逐字相同的 load->fma->store */
                for (std::size_t j = jEnd16; j < jEnd8; j += 8) {
                    for (std::size_t k = 0; k < xRow; k++) {
                        const __m256 vecy = _mm256_loadu_ps(y_ + k * yCol + j);
                        const float *xp = x_ + k * xCol + i;
                        for (int row = 0; row < 4; row++) {
                            float *zp = z_ + (i + (std::size_t)row) * zCol + j;
                            __m256 vecz = _mm256_loadu_ps(zp);
                            vecz = _mm256_fmadd_ps(_mm256_broadcast_ss(xp + row), vecy, vecz);
                            _mm256_storeu_ps(zp, vecz);
                        }
                    }
                }
                /* 标量列余 [jEnd8, zCol): 与旧实现同一条语句 */
                for (std::size_t j = jEnd8; j < zCol; j++) {
                    for (std::size_t k = 0; k < xRow; k++) {
                        for (int row = 0; row < 4; row++) {
                            const float xki = x_[k * xCol + i + (std::size_t)row];
                            z_[(i + (std::size_t)row) * zCol + j] += xki * y_[k * yCol + j];
                        }
                    }
                }
            }

            /* ================= 行余数 [iEnd4, zRow): 旧实现逐字保留 ================= */
            __m256 vecx;
            __m256 vecy;
            __m256 vecz;
            for (std::size_t i = iEnd4; i < zRow; i++) {
                for (std::size_t k = 0; k < xRow; k++) {
                    float xki = x_[k*xCol + i];
                    vecx = _mm256_set1_ps(xki);
                    for (std::size_t j = 0; j < jEnd8; j+=8) {
                        vecy = _mm256_loadu_ps(y_ + k*yCol + j);
                        vecz = _mm256_loadu_ps(z_ + i*zCol + j);
                        vecz = _mm256_fmadd_ps(vecx, vecy, vecz);
                        _mm256_storeu_ps(z_ + i*zCol + j, vecz);
                    }
                    for (std::size_t j = jEnd8; j < zCol; j++) {
                        z_[i*zCol + j] += xki * y_[k*yCol + j];
                    }
                }
            }
            return;
        }
        static void ikjk(float* __restrict z, std::size_t zRow, std::size_t zCol,
                         const float* __restrict x, std::size_t xRow, std::size_t xCol,
                         const float* __restrict y, std::size_t yRow, std::size_t yCol)
        {
            /*
                z = x * y^T : z(i, j) += sum_k x(i, k) * y(j, k), k in [0, xCol)

                y is not contiguous in j, so no vector over j can be loaded from
                it.  Both operands are contiguous in k though, so every element
                is a vectorized dot product of two rows.

                ACCUMULATES (+=), exactly like ikkj/kikj and like the scalar
                fallback in Tensor::MM.  It used to assign, which silently threw
                away everything already in z; unreachable while every call site
                had xCol == 1 (the SIMD dispatch needs every dimension >= one
                vector), but a correctness bug the moment anyone feeds a
                multi-column batch.  See test_grad part C.

                [2026-12 R1.25 · 重建 R1.7] **2 行 x 4 列 = 8 个输出一起算**。
                原来每个输出元素各调一次 `dot()`: 那条路径里 k 链只有**一条**
                累加器, 每次 fma 都要等 4~5 拍延迟 (Part 18 [H] 量到 kdim=64 时
                0.66 ns/MAC, 而同样的数据整批跑只要 0.12)。这里把 8 个输出
                并排放进 8 个累加器 ⇒ 8 条**独立**的 fma 链, 延迟被填满。

                逐位相同: 每个输出的链仍是
                    acc=0; k 以 8 步长 fma; s = reduce(acc); 尾部标量顺序累加
                —— 与 `dot()` 一字不差 (包括 reduce 的 hadd 顺序与尾部顺序),
                所以对拍仍是字节级 memcmp。
            */
            (void)xRow;
            (void)yRow;
            const std::size_t N = xCol;
            const std::size_t r = N % 8;
            const std::size_t nv = N - r;
            std::size_t i = 0;
            for (; i + 2 <= zRow; i += 2) {
                const float *xa = x + i * xCol;
                const float *xc = x + (i + 1) * xCol;
                float *za = z + i * zCol;
                float *zc = z + (i + 1) * zCol;
                std::size_t j = 0;
                for (; j + 4 <= zCol; j += 4) {
                    const float *yj0 = y + (j + 0) * yCol;
                    const float *yj1 = y + (j + 1) * yCol;
                    const float *yj2 = y + (j + 2) * yCol;
                    const float *yj3 = y + (j + 3) * yCol;
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    __m256 a3 = _mm256_setzero_ps();
                    __m256 c0 = _mm256_setzero_ps();
                    __m256 c1 = _mm256_setzero_ps();
                    __m256 c2 = _mm256_setzero_ps();
                    __m256 c3 = _mm256_setzero_ps();
                    for (std::size_t k = 0; k < nv; k += 8) {
                        const __m256 vxa = _mm256_loadu_ps(xa + k);
                        const __m256 vxc = _mm256_loadu_ps(xc + k);
                        const __m256 vy0 = _mm256_loadu_ps(yj0 + k);
                        const __m256 vy1 = _mm256_loadu_ps(yj1 + k);
                        const __m256 vy2 = _mm256_loadu_ps(yj2 + k);
                        const __m256 vy3 = _mm256_loadu_ps(yj3 + k);
                        a0 = _mm256_fmadd_ps(vxa, vy0, a0);
                        a1 = _mm256_fmadd_ps(vxa, vy1, a1);
                        a2 = _mm256_fmadd_ps(vxa, vy2, a2);
                        a3 = _mm256_fmadd_ps(vxa, vy3, a3);
                        c0 = _mm256_fmadd_ps(vxc, vy0, c0);
                        c1 = _mm256_fmadd_ps(vxc, vy1, c1);
                        c2 = _mm256_fmadd_ps(vxc, vy2, c2);
                        c3 = _mm256_fmadd_ps(vxc, vy3, c3);
                    }
                    /* ⚠ reduce 的形参是非 const 引用 (会就地 hadd), 所以累加器必须是
                       可写的左值, 且调用顺序不影响结果 (8 个互相独立) */
                    float s0 = reduce(a0);
                    float s1 = reduce(a1);
                    float s2 = reduce(a2);
                    float s3 = reduce(a3);
                    float t0 = reduce(c0);
                    float t1 = reduce(c1);
                    float t2 = reduce(c2);
                    float t3 = reduce(c3);
                    /* 尾部 (N%8): 与 dot() 同一条语句、同一顺序 */
                    for (std::size_t k = nv; k < N; k++) {
                        const float vxa = xa[k];
                        const float vxc = xc[k];
                        s0 += vxa * yj0[k];
                        s1 += vxa * yj1[k];
                        s2 += vxa * yj2[k];
                        s3 += vxa * yj3[k];
                        t0 += vxc * yj0[k];
                        t1 += vxc * yj1[k];
                        t2 += vxc * yj2[k];
                        t3 += vxc * yj3[k];
                    }
                    za[j + 0] += s0;
                    za[j + 1] += s1;
                    za[j + 2] += s2;
                    za[j + 3] += s3;
                    zc[j + 0] += t0;
                    zc[j + 1] += t1;
                    zc[j + 2] += t2;
                    zc[j + 3] += t3;
                }
                /* 列余数 (<4 列): 逐字用 dot(), 保证逐位相同 */
                for (; j < zCol; j++) {
                    const float *yj = y + j * yCol;
                    za[j] += dot(xa, yj, N);
                    zc[j] += dot(xc, yj, N);
                }
            }
            /* 行余数 (zRow%2 行): 逐字保留旧实现 */
            for (; i < zRow; i++) {
                for (std::size_t j = 0; j < zCol; j++) {
                    z[i*zCol + j] += dot(x + i*xCol, y + j*yCol, xCol);
                }
            }
            return;
        }
        static void kijk(float* __restrict z, std::size_t zRow, std::size_t zCol,
                         const float* __restrict x, std::size_t xRow, std::size_t xCol,
                         const float* __restrict y, std::size_t yRow, std::size_t yCol)
        {
            /*
                z = x^T * y^T : z(i, j) += sum_k x(k, i) * y(j, k), k in [0, xRow)

                y row j is contiguous, x is not: column i is gathered once and
                reused by every j.  ACCUMULATES (+=) — see ikjk above.
            */
            (void)yRow;
            std::vector<float> col(xRow, 0.0f);
            for (std::size_t i = 0; i < zRow; i++) {
                for (std::size_t k = 0; k < xRow; k++) {
                    col[k] = x[k*xCol + i];
                }
                for (std::size_t j = 0; j < zCol; j++) {
                    z[i*zCol + j] += dot(col.data(), y + j*yCol, xRow);
                }
            }
            return;
        }

    };

};

#endif // AVX2
}
#endif // AVX2FUNC_HPP
