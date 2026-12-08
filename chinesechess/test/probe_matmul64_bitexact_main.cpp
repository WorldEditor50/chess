/*
 * probe_matmul64_bitexact_main.cpp —— matMul64 新旧实现的**位级**对拍（未接 CMake，手动编译）
 * ============================================================================
 *
 * 为什么需要它: 2026-12 R1.6 把 `simd::AVX2::matMul64` 从"1 行 × 8 k × 8 列、单累加器"
 * 换成了 6x16 / 12 累加器的分块内核（参考 llm.asm 的 `sgemm.asm:734-855`）。本仓库对
 * 这类改动的门槛不是"误差在容差内"，而是**逐位不变** —— 因为 golden 值被
 * `test_transformer` 的 FNV 指纹、`test_wights`/`netDigest` 等一堆硬字面量钉住。
 *
 * 所以这里把**旧实现逐字复制**一份（R1.6 改动前 git HEAD 的 matMul64，下称 matMul64_old），与新实现
 * 在**同一份输入、同一份 z（累加语义）**上跑，然后 memcmp 整块输出字节。
 *
 * 覆盖点（每条都对应旧实现里一个分支）:
 *   zRow % 6  ∈ {0,1,5}      行余数 → band 助手
 *   zCol % 16 ∈ {0,8,15}     16 宽 tile / 8 宽余块 / 列尾标量
 *   zCol % 8  ∈ {0,1,7}      列尾标量（与旧实现同形的 8 次顺序 +=）
 *   xCol % 8  ∈ {0,1,6}      k 尾（旧实现里 `xCol - r1` 之后那一段）
 *   小形状 (1x1x8 / 3x3x3 / 5x7x9) 与真实形状 (90x64x64 / 90x192x64 / 90x1710x360 …)
 *
 * 编译 (MSVC 2022, x64；与仓库构建同开关，仓库没有设 /fp:，即默认 /fp:precise):
 *   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
 *   cl /nologo /O2 /arch:AVX2 /EHsc /MD probe_matmul64_bitexact_main.cpp /Fe:probe_matmul64_bitexact.exe
 *
 * 期望输出: 每个形状 `bit-exact=True`，且 `ns/MAC` 一列是 旧 → 新 的配对读数。
 * 结论与验收口径写在 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 3 B2 / Part 9 第 1 项。
 */
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#include "../src/rl/simd/avx2func.hpp"   /* 新实现: simd::AVX2::matMul64 */

namespace {

/* ============================================================================
 * matMul64_old —— 逐字复制自 git HEAD 的 src/rl/simd/avx2func.hpp:1303-1379
 * 只改了两处非语义的东西: 函数名加 _old、去掉 struct 内的缩进。
 * 任何"看起来可以顺手优化"的地方都**故意不动** —— 它的作用就是当基准。
 * ========================================================================= */
void matMul64_old(float* __restrict z, std::size_t zRow, std::size_t zCol,
                  const float* __restrict x, std::size_t xRow, std::size_t xCol,
                  const float* __restrict y, std::size_t yRow, std::size_t yCol)
{
    (void)xRow; (void)yRow;
    const float *x_ = x;
    const float *y_ = y;
    float *z_ = z;
    std::size_t r1 = xCol%8;
    std::size_t r2 = zCol%8;
    float xik[8];
    __m256 vecx[8];
    __m256 vecy[8];
    __m256 vecz;
    for (std::size_t i = 0; i < zRow; i++) {
        for (std::size_t k = 0; k < xCol - r1; k+=8) {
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
            for (std::size_t j = 0; j < zCol - r2; j+=8) {
                vecy[0] = _mm256_loadu_ps(y_ + k*yCol + j);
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

            for (std::size_t j = zCol - r2; j < zCol; j++) {
                z_[i*zCol + j] += xik[0] * y_[k*yCol + j];
                z_[i*zCol + j] += xik[1] * y_[(k + 1)*yCol + j];
                z_[i*zCol + j] += xik[2] * y_[(k + 2)*yCol + j];
                z_[i*zCol + j] += xik[3] * y_[(k + 3)*yCol + j];
                z_[i*zCol + j] += xik[4] * y_[(k + 4)*yCol + j];
                z_[i*zCol + j] += xik[5] * y_[(k + 5)*yCol + j];
                z_[i*zCol + j] += xik[6] * y_[(k + 6)*yCol + j];
                z_[i*zCol + j] += xik[7] * y_[(k + 7)*yCol + j];
            }
        }
        for (std::size_t k = xCol - r1; k < xCol; k++) {
            const float xik0 = x_[i*xCol + k];
            for (std::size_t j = 0; j < zCol; j++) {
                z_[i*zCol + j] += xik0 * y_[k*yCol + j];
            }
        }
    }
    return;
}

/* ============================================================================
 * kikj_old / ikjk_old —— 逐字复制自 R1.7 之前的 src/rl/simd/avx2func.hpp
 * （`MatMul::kikj` 与 `MatMul::ikjk`）。同样**故意不动**任何可优化点: 它们当基准。
 * ========================================================================= */
void kikj_old(float* __restrict z, std::size_t zRow, std::size_t zCol,
              const float* __restrict x, std::size_t xRow, std::size_t xCol,
              const float* __restrict y, std::size_t yRow, std::size_t yCol)
{
    (void)yRow;
    const float *x_ = x;
    const float *y_ = y;
    float *z_ = z;
    std::size_t r = zCol%8;
    __m256 vecx;
    __m256 vecy;
    __m256 vecz;
    for (std::size_t i = 0; i < zRow; i++) {
        for (std::size_t k = 0; k < xRow; k++) {
            float xki = x_[k*xCol + i];
            vecx = _mm256_set1_ps(xki);
            for (std::size_t j = 0; j < zCol - r; j+=8) {
                vecy = _mm256_loadu_ps(y_ + k*yCol + j);
                vecz = _mm256_loadu_ps(z_ + i*zCol + j);
                vecz = _mm256_fmadd_ps(vecx, vecy, vecz);
                _mm256_storeu_ps(z_ + i*zCol + j, vecz);
            }
            for (std::size_t j = zCol - r; j < zCol; j++) {
                z_[i*zCol + j] += xki * y_[k*yCol + j];
            }
        }
    }
}

void ikjk_old(float* __restrict z, std::size_t zRow, std::size_t zCol,
              const float* __restrict x, std::size_t xRow, std::size_t xCol,
              const float* __restrict y, std::size_t yRow, std::size_t yCol)
{
    (void)xRow;
    (void)yRow;
    for (std::size_t i = 0; i < zRow; i++) {
        for (std::size_t j = 0; j < zCol; j++) {
            z[i*zCol + j] += simd::AVX2::dot(x + i*xCol, y + j*yCol, xCol);
        }
    }
}

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void fillrand(float* p, std::size_t n, unsigned seed)
{
    unsigned s = seed ? seed : 1u;
    for (std::size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        p[i] = (float)((int)((s >> 8) & 0xFFFF) - 32768) / 32768.0f;
    }
}

template <class F>
double timeit(F fn, int reps)
{
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) fn();
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best / reps;
}

}  // namespace

int main()
{
    struct Case { std::size_t zRow, zCol, xCol; };
    const Case cases[] = {
        /* 极小 / 边界: 行余数、列余数、k 尾全都要走到 */
        { 1,   1,    8 }, { 3,   3,    3 }, { 5,   7,    9 },
        { 6,   8,    8 }, { 6,  16,    8 }, { 6,  16,    9 },
        { 7,  17,    9 }, { 12,  9,   17 }, { 91, 63,   19 },
        /* 本仓库真实形状（seq 骨干 / FC / 策略头 / MoE 专家） */
        { 90,  64,   64 }, { 90, 192,   64 }, { 90,  90,   48 },
        { 90, 192,  192 }, { 90,  360,  90 }, { 90, 8100,  64 },
        { 64, 192,   64 }, { 60,  64,   60 },
        /* 大形状: 分块内核的真正主场 */
        { 90, 360, 1710 }, { 90,  64, 1710 }, { 90, 1710, 360 },
    };

    std::printf("matMul64 新旧实现位级对拍 (MSVC /O2 /arch:AVX2, 默认 /fp:precise)\n");
    std::printf("z 先填随机值 ⇒ 同时校验**累加语义** z += x*y\n\n");
    std::printf("%-22s %9s %9s %9s %8s %8s %8s  %s\n",
                "shape (zRow,zCol,xCol)", "old ms", "new ms", "plain ms", "old ns/M", "new ns/M", "vs plain", "bit-exact");

    int nFail = 0;
    double worstRelDiff = 0.0;
    for (const Case& c : cases) {
        const std::size_t zRow = c.zRow, zCol = c.zCol, xCol = c.xCol;
        std::vector<float> x(zRow * xCol), y(xCol * zCol), z0(zRow * zCol);
        fillrand(x.data(), x.size(), 11);
        fillrand(y.data(), y.size(), 23);
        fillrand(z0.data(), z0.size(), 37);
        std::vector<float> za = z0, zb = z0;

        const double macs = (double)zRow * zCol * xCol;
        int reps = (int)std::max(1.0, std::min(2000.0, 2e7 / macs));

        const double tOld = timeit([&] { matMul64_old(za.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, zCol); }, reps);
        const double tNew = timeit([&] { simd::AVX2::matMul64(zb.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, zCol); }, reps);
        /* 第三列: 未分块内核 (MatMul::ikkj 走的那条) —— 用来回答"关掉 128^3 门槛之后,
           有没有哪个形状比它原来走的路更慢" */
        std::vector<float> zc = z0;
        const double tPlain = timeit([&] { simd::AVX2::matMul(zc.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, zCol); }, reps);

        /* 对拍必须在**同一次**输入上: 重新跑一遍（上面计时里 z 是累加的） */
        za = z0; zb = z0;
        matMul64_old(za.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, zCol);
        simd::AVX2::matMul64(zb.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, zCol);
        const bool bitexact = (std::memcmp(za.data(), zb.data(), za.size() * sizeof(float)) == 0);
        if (!bitexact) {
            nFail++;
            double rel = 0.0, mag = 1.0;
            for (std::size_t i = 0; i < za.size(); i++) {
                rel = std::max(rel, (double)std::fabs(za[i] - zb[i]));
                mag = std::max(mag, (double)std::fabs(za[i]));
            }
            worstRelDiff = std::max(worstRelDiff, rel / mag);
        }

        char shape[64];
        std::snprintf(shape, sizeof(shape), "(%zu,%zu,%zu)", zRow, zCol, xCol);
        std::printf("%-22s %9.4f %9.4f %9.4f %8.4f %8.4f %7.2fx  %s\n",
                    shape, tOld, tNew, tPlain, tOld * 1e6 / macs, tNew * 1e6 / macs, tPlain / tNew,
                    bitexact ? "True" : "**FALSE**");
    }

    // ======================= R1.7: kikj / ikjk 的位级对拍 =======================
    struct CaseK { std::size_t zRow, zCol, xRow, xCol; };   /* z = x^T*y: x[xRow][xCol], y[xRow][zCol] */
    const CaseK ks[] = {
        /* 真实形状: fcBwd 的 gW = dP^T·X / 注意力反向 */
        { 90,  90, 360,   90 }, { 64, 192,  90,  192 }, { 192, 64,  90,   64 },
        { 90, 192,  90,   64 },
        /* 余数: 行%6 / 列%16 / 列%8 */
        { 7,   17,   9,    9 }, { 13,  9,  11,    9 }, { 6,   8,   8,    8 },
    };
    std::printf("\n== kikj (z = x^T*y, fcBwd 的 gW): 旧 vs 新 ==\n");
    std::printf("%-24s %10s %10s %9s %9s %8s  %s\n",
                "shape (zR,zC,xR,xC)", "old ms", "new ms", "old ns/MC", "new ns/MC", "speedup", "bit-exact");
    for (const CaseK& c : ks) {
        const std::size_t zRow = c.zRow, zCol = c.zCol, xRow = c.xRow, xCol = c.xCol;
        std::vector<float> x(xRow * xCol), y(xRow * zCol), z0(zRow * zCol);
        fillrand(x.data(), x.size(), 11); fillrand(y.data(), y.size(), 23); fillrand(z0.data(), z0.size(), 37);
        std::vector<float> za = z0, zb = z0;
        const double macs = (double)zRow * zCol * xRow;
        int reps = (int)std::max(1.0, std::min(2000.0, 2e7 / macs));
        const double tOld = timeit([&] { kikj_old(za.data(), zRow, zCol, x.data(), xRow, xCol, y.data(), xRow, zCol); }, reps);
        const double tNew = timeit([&] { simd::AVX2::MatMul::kikj(zb.data(), zRow, zCol, x.data(), xRow, xCol, y.data(), xRow, zCol); }, reps);
        za = z0; zb = z0;
        kikj_old(za.data(), zRow, zCol, x.data(), xRow, xCol, y.data(), xRow, zCol);
        simd::AVX2::MatMul::kikj(zb.data(), zRow, zCol, x.data(), xRow, xCol, y.data(), xRow, zCol);
        const bool bitexact = (std::memcmp(za.data(), zb.data(), za.size() * sizeof(float)) == 0);
        if (!bitexact) nFail++;
        char shape[64];
        std::snprintf(shape, sizeof(shape), "(%zu,%zu,%zu,%zu)", zRow, zCol, xRow, xCol);
        std::printf("%-24s %10.4f %10.4f %9.4f %9.4f %7.2fx  %s\n", shape, tOld, tNew,
                    tOld * 1e6 / macs, tNew * 1e6 / macs, tOld / tNew, bitexact ? "True" : "**FALSE**");
    }

    struct CaseI { std::size_t zRow, zCol, xCol; };          /* z = x*y^T: x[zRow][xCol], y[zCol][xCol] */
    const CaseI is[] = {
        /* 真实形状: fcFwdBatch / 注意力分数 / 反向重跑 */
        { 90,  64,  192 }, { 90,  90,   48 }, { 90, 192,   64 }, { 90,  64,   64 },
        /* 余数: 行%4 / 列%2 / k%8 */
        { 7,   9,    9 }, { 5,   3,   11 }, { 4,   8,    8 },
    };
    std::printf("\n== ikjk (z = x*y^T, 旧实现每元素一次 dot()): 旧 vs 新 ==\n");
    std::printf("%-20s %10s %10s %9s %9s %8s  %s\n",
                "shape (zR,zC,xC)", "old ms", "new ms", "old ns/MC", "new ns/MC", "speedup", "bit-exact");
    for (const CaseI& c : is) {
        const std::size_t zRow = c.zRow, zCol = c.zCol, xCol = c.xCol;
        std::vector<float> x(zRow * xCol), y(zCol * xCol), z0(zRow * zCol);
        fillrand(x.data(), x.size(), 13); fillrand(y.data(), y.size(), 29); fillrand(z0.data(), z0.size(), 41);
        std::vector<float> za = z0, zb = z0;
        const double macs = (double)zRow * zCol * xCol;
        int reps = (int)std::max(1.0, std::min(2000.0, 2e7 / macs));
        const double tOld = timeit([&] { ikjk_old(za.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, xCol); }, reps);
        const double tNew = timeit([&] { simd::AVX2::MatMul::ikjk(zb.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, xCol); }, reps);
        za = z0; zb = z0;
        ikjk_old(za.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, xCol);
        simd::AVX2::MatMul::ikjk(zb.data(), zRow, zCol, x.data(), xCol, xCol, y.data(), zCol, xCol);
        const bool bitexact = (std::memcmp(za.data(), zb.data(), za.size() * sizeof(float)) == 0);
        if (!bitexact) nFail++;
        char shape[64];
        std::snprintf(shape, sizeof(shape), "(%zu,%zu,%zu)", zRow, zCol, xCol);
        std::printf("%-20s %10.4f %10.4f %9.4f %9.4f %7.2fx  %s\n", shape, tOld, tNew,
                    tOld * 1e6 / macs, tNew * 1e6 / macs, tOld / tNew, bitexact ? "True" : "**FALSE**");
    }

    if (nFail == 0) {
        std::printf("\nOK: 全部 %zu 个形状逐位相同 (字节级 memcmp; matMul64 %zu + kikj %zu + ikjk %zu)。\n",
                sizeof(cases) / sizeof(cases[0]) + sizeof(ks) / sizeof(ks[0]) + sizeof(is) / sizeof(is[0]),
                sizeof(cases) / sizeof(cases[0]), sizeof(ks) / sizeof(ks[0]), sizeof(is) / sizeof(is[0]));
        return 0;
    }
    std::printf("\nFAIL: %d 个形状不是逐位相同, 最差相对差 %.3e\n", nFail, worstRelDiff);
    return 1;
}

