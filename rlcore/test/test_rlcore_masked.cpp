/*
 * ============================================================================
 *  test_rlcore_masked.cpp - P-A1: 掩码 softmax / 反向 / 软价值
 * ============================================================================
 *
 *  验收手段是**逐位对拍**: 参考实现是从 chinesechess 的 `SACAZAgent::maskedSoftmax`
 *  / `maskedSoftmaxBackward` / `softValueFrom` 原样抄过来的标量循环 (同一累加顺序,
 *  同一 float 精度, 同一 `mask > 0.5` 口径)。所以这里比的是 `memcmp`, 不是容差 ——
 *  一旦 rlcore 版把累加改成 double 或换了归一化顺序, 这个闸门会立刻红。
 *
 *  覆盖:
 *    1. N=128 (legacy 动作空间) / N=8100 (对齐动作空间) 两种规模;
 *    2. 掩码全 0 (无合法动作) -> 全 0 且返回 0;
 *    3. 掩码稀疏 (每 7 个留 1) + logits 幅值 30 -> 检验最大值减法的稳定性;
 *    4. logits 全等 -> 均匀分布 (1/n 逐位比较);
 *    5. 反向: dz = π·(g − <π,g>) 且非法位严格 0;
 *    6. 软价值: α = 0.2 与 α = 0 两种 (α = 0 退化成 Σπ·minQ);
 *    7. 错误路径: 非连续 / numel 不等 / 出参与输入共用缓冲, 都要响亮失败。
 */
#include <cmath>
#include <cstdio>
#include <cfloat>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "linalg/masked.h"

using RL::Tensor;
using namespace RL::linalg;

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

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  expect throw %s\n", __FILE__, __LINE__, #ExT); \
        }                                                                       \
    } while (0)

static bool bitEqual(const float *a, const float *b, int64_t n)
{
    return std::memcmp(a, b, (std::size_t)(n * 4)) == 0;
}

/* 最坏点报告 (规则 4): 打印首个不同的下标与两侧的值 */
static void reportFirstDiff(const char *what, const float *a, const float *b, int64_t n)
{
    for (int64_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) {
            std::printf("  [diff] %s 首个不同 idx=%lld  rlcore=%.9g  参考=%.9g\n",
                        what, (long long)i, (double)a[i], (double)b[i]);
            return;
        }
    }
}

/* ---------------------------------------------------------------- 参考实现 */
namespace ref {

/* 逐字抄自 chinesechess/src/sacazagent.cpp :: SACAZAgent::maskedSoftmax */
void maskedSoftmax(const float *logits, const float *mask, float *pi, int64_t n)
{
    for (int64_t i = 0; i < n; ++i) { pi[i] = 0.0f; }
    float maxLogit = -FLT_MAX;
    bool any = false;
    for (int64_t a = 0; a < n; ++a) {
        if (mask[a] > 0.5f) {
            any = true;
            if (logits[a] > maxLogit) { maxLogit = logits[a]; }
        }
    }
    if (!any) { return; }
    float sum = 0.0f;
    for (int64_t a = 0; a < n; ++a) {
        if (mask[a] > 0.5f) {
            const float e = std::exp(logits[a] - maxLogit);
            pi[a] = e;
            sum += e;
        }
    }
    if (sum <= 0.0f) {
        for (int64_t i = 0; i < n; ++i) { pi[i] = 0.0f; }
        return;
    }
    const float inv = 1.0f / sum;
    for (int64_t a = 0; a < n; ++a) { pi[a] *= inv; }
}

/* 逐字抄自 SACAZAgent::maskedSoftmaxBackward */
void maskedSoftmaxBackward(const float *pi, const float *g, float *dz, int64_t n)
{
    float dot = 0.0f;
    for (int64_t a = 0; a < n; ++a) { dot += g[a] * pi[a]; }
    for (int64_t a = 0; a < n; ++a) {
        dz[a] = (pi[a] > 0.0f) ? (pi[a] * (g[a] - dot)) : 0.0f;
    }
}

/* 逐字抄自 SACAZAgent::softValueFrom (关闭 entropyCenter / entropyInTarget 开关,
   即 entropyInTarget == 1 的默认路径) */
float softValueFrom(const float *pi, const float *mask, const float *q1,
                    const float *q2, float alpha, int64_t n)
{
    float v = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (mask[i] <= 0.5f || pi[i] <= 0.0f) { continue; }
        const float qmin = (q1[i] < q2[i]) ? q1[i] : q2[i];
        const float ent = alpha * std::log(pi[i]);
        v += pi[i] * (qmin - ent);
    }
    return v;
}

}  // namespace ref

/* ---------------------------------------------------------------- 造数工具 */
static unsigned g_lcg = 20261205u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* ------------------------------------------------- 1) 逐位对拍: 前向 (两种规模) */
static void testForwardBitExact()
{
    std::printf("[1] 掩码 softmax 逐位对拍 (N=128 / N=8100 / 稀疏掩码)\n");
    struct Case { int n; int maskMode; const char *what; };
    const Case cases[] = {
        { 128,  0, "N=128 全合法" },
        { 128,  1, "N=128 前 100 合法" },
        { 8100, 0, "N=8100 全合法" },
        { 8100, 2, "N=8100 每 7 个留 1" },
    };
    for (const Case &c : cases) {
        const int64_t n = c.n;
        Tensor z{c.n}, m{c.n}, pi{c.n};
        std::vector<float> refPi((std::size_t)n, 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            z.data()[i] = (c.maskMode == 2) ? nextRand(-30.0f, 30.0f) : nextRand(-3.0f, 3.0f);
            bool legal = true;
            if (c.maskMode == 1) { legal = (i < 100); }
            if (c.maskMode == 2) { legal = (i % 7) == 0; }
            m.data()[i] = legal ? 1.0f : 0.0f;
        }
        ref::maskedSoftmax(z.data(), m.data(), refPi.data(), c.n);
        const int legalReturned = maskedSoftmaxTo(pi, z, m);
        const bool same = bitEqual(pi.data(), refPi.data(), c.n);
        double sum = 0.0;
        for (int64_t i = 0; i < c.n; ++i) { sum += (double)pi.data()[i]; }
        double sumIllegal = 0.0;
        for (int64_t i = 0; i < c.n; ++i) {
            if (m.data()[i] <= 0.5f) { sumIllegal += std::fabs((double)pi.data()[i]); }
        }
        std::printf("  %-22s 逐位相同=%s  合法位=%d  和=%.9f  非法位绝对值之和=%.1e\n",
                    c.what, same ? "是" : "否", legalReturned, sum, sumIllegal);
        if (!same) { reportFirstDiff(c.what, pi.data(), refPi.data(), c.n); }
        CHECK(same);
        CHECK(legalReturned > 0 && legalReturned <= (int)c.n);
        CHECK(std::fabs(sum - 1.0) <= 1e-5);
        CHECK(sumIllegal == 0.0);
    }
}

/* ------------------------------------------------------------- 2) 边界: 全 0 掩码 */
static void testNoLegal()
{
    std::printf("[2] 掩码全 0 (无合法动作) -> 全 0 且返回 0\n");
    Tensor z{64}, m{64}, pi{64};
    for (int64_t i = 0; i < 64; ++i) { z.data()[i] = nextRand(-3.0f, 3.0f); m.data()[i] = 0.0f; }
    pi.fill(7.0f);                       /* 故意先写成非 0, 检验真的被清零 */
    const int ret = maskedSoftmaxTo(pi, z, m);
    double absSum = 0.0;
    for (int64_t i = 0; i < 64; ++i) { absSum += std::fabs((double)pi.data()[i]); }
    std::printf("  返回值=%d  全 0=%s\n", ret, (absSum == 0.0) ? "是" : "否");
    CHECK(ret == 0);
    CHECK(absSum == 0.0);
}

/* --------------------------------------------------------- 3) logits 全等 -> 均匀 */
static void testUniform()
{
    std::printf("[3] logits 全等 -> 均匀 1/n\n");
    const int64_t n = 128;
    Tensor z{n}, m{n}, pi{n};
    for (int64_t i = 0; i < n; ++i) { z.data()[i] = -1.25f; m.data()[i] = (i < 64) ? 1.0f : 0.0f; }
    const int ret = maskedSoftmaxTo(pi, z, m);
    bool uniform = true;
    for (int64_t i = 0; i < 64; ++i) {
        if (std::fabs((double)pi.data()[i] - 1.0 / 64.0) > 1e-6) { uniform = false; }
    }
    std::printf("  合法位=%d  pi[0]=%.9g  期望=%.9g  均匀=%s\n", ret, (double)pi.data()[0],
                1.0 / 64.0, uniform ? "是" : "否");
    CHECK(ret == 64);
    CHECK(uniform);
}

/* -------------------------------------------------------- 4) 反向逐位对拍 */
static void testBackwardBitExact()
{
    std::printf("[4] 掩码 softmax 反向逐位对拍\n");
    const int64_t n = 8100;
    Tensor z{n}, m{n}, pi{n}, g{n}, dz{n};
    std::vector<float> refDz((std::size_t)n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        z.data()[i] = nextRand(-3.0f, 3.0f);
        m.data()[i] = ((i % 5) != 0) ? 1.0f : 0.0f;
        g.data()[i] = nextRand(-1.0f, 1.0f);
    }
    maskedSoftmaxTo(pi, z, m);
    ref::maskedSoftmaxBackward(pi.data(), g.data(), refDz.data(), n);
    maskedSoftmaxBackwardTo(dz, pi, g);
    const bool same = bitEqual(dz.data(), refDz.data(), n);
    if (!same) { reportFirstDiff("backward", dz.data(), refDz.data(), n); }

    /* 非法位必须严格 0; 合法位之和应为 0 (softmax 的梯度与常数平移正交) */
    double illegalAbs = 0.0, legalSum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (m.data()[i] <= 0.5f) { illegalAbs += std::fabs((double)dz.data()[i]); }
        else { legalSum += (double)dz.data()[i]; }
    }
    std::printf("  逐位相同=%s  非法位绝对值之和=%.1e  合法位梯度之和=%.3e\n",
                same ? "是" : "否", illegalAbs, legalSum);
    CHECK(same);
    CHECK(illegalAbs == 0.0);
    CHECK(std::fabs(legalSum) <= 1e-4);
}

/* ------------------------------------------------------------ 5) 软价值对拍 */
static void testSoftValueBitExact()
{
    std::printf("[5] 软价值逐位对拍 (alpha=0.2 / alpha=0)\n");
    const int64_t n = 8100;
    Tensor z{n}, m{n}, pi{n}, q1{n}, q2{n};
    for (int64_t i = 0; i < n; ++i) {
        z.data()[i] = nextRand(-3.0f, 3.0f);
        m.data()[i] = ((i % 3) != 0) ? 1.0f : 0.0f;
        q1.data()[i] = nextRand(-1.0f, 1.0f);
        q2.data()[i] = nextRand(-1.0f, 1.0f);
    }
    maskedSoftmaxTo(pi, z, m);
    for (const float alpha : { 0.2f, 0.0f }) {
        const float refV = ref::softValueFrom(pi.data(), m.data(), q1.data(), q2.data(), alpha, n);
        const float gotV = softValueOf(pi, m, q1, q2, alpha);
        const bool same = std::memcmp(&refV, &gotV, 4) == 0;
        if (!same) {
            std::printf("  [diff] alpha=%.3f  rlcore=%.9g  参考=%.9g  |Δ|=%.3e\n", (double)alpha,
                        (double)gotV, (double)refV, std::fabs((double)gotV - (double)refV));
        }
        std::printf("  alpha=%.3f  V=%.9g (参考 %.9g)  逐位相同=%s\n", (double)alpha, (double)gotV,
                    (double)refV, same ? "是" : "否");
        CHECK(same);
    }
}

/* ------------------------------------------------------------- 6) 错误路径 */
static void testErrors()
{
    std::printf("[6] 错误路径\n");
    Tensor big{4, 8}, m{32}, pi{32};
    big.fill(0.5f);
    m.fill(1.0f);
    const Tensor nonContig = big.transpose(0, 1);           /* (8,4) 非连续 */
    CHECK(nonContig.isContiguous() == false);
    CHECK_THROWS(maskedSoftmaxTo(pi, nonContig, m), std::invalid_argument);

    Tensor shortMask{16};
    shortMask.fill(1.0f);
    CHECK_THROWS(maskedSoftmaxTo(pi, m, shortMask), std::invalid_argument);

    /* 出参与输入共用缓冲 */
    Tensor same{32};
    same.fill(0.0f);
    CHECK_THROWS(maskedSoftmaxTo(same, same, m), std::invalid_argument);
    CHECK_THROWS(maskedSoftmaxBackwardTo(same, same, m), std::invalid_argument);
}

int main()
{
    std::printf("==== RL::linalg 掩码 softmax / 软价值 (P-A1) ====\n");
    testForwardBitExact();
    testNoLegal();
    testUniform();
    testBackwardBitExact();
    testSoftValueBitExact();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
