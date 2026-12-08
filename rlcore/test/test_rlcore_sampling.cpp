/*
 * ============================================================================
 *  test_rlcore_sampling.cpp - L4 采样 (bernoulli / gaussian / dropout mask)
 * ============================================================================
 *
 *  闸门 (比统计量更硬):
 *    1. **同种子逐位相同**: 同 seed 两次采样, 序列 memcmp 相等 (bernoulli / gaussian /
 *       dropout 各自验证), 且"中途插入别的采样"不破坏可复现的顺序依赖;
 *    2. 不同种子必须给出不同序列 (否则等于没在用 rng);
 *    3. 取值域: bernoulli ∈ {0,1}; dropout ∈ {0, 1/keep}; gaussian 无值域约束;
 *    4. 统计量: bernoulli 均值 ≈ p; gaussian 均值/标准差 ≈ (mu, sigma) —— 用大样本粗查;
 *    5. 形状无关: 一维 4096 与二维 (64,64) 在同 seed 下序列相同 (行主序遍历);
 *    6. 错误路径: 非连续/空张量要响亮失败。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "linalg/sampling.h"
#include "nn/nn_tensor.h"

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

static bool bitEqual(const Tensor &a, const Tensor &b)
{
    return a.numel() == b.numel() &&
           std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0;
}

/* --------------------------------------------------------------------------
 * 1) 同种子逐位相同 / 不同种子不同 / 形状无关
 * ------------------------------------------------------------------------ */
static void testDeterminism()
{
    std::printf("[1] 同种子逐位相同 / 不同种子不同 / 形状无关\n");

    RL::nn::Rng r1(12345), r2(12345), r3(999);
    Tensor b1{64}, b2{64}, b3{64};
    bernoulliInto(b1, 0.35f, r1);
    bernoulliInto(b2, 0.35f, r2);
    bernoulliInto(b3, 0.35f, r3);
    CHECK(bitEqual(b1, b2));
    CHECK(!bitEqual(b1, b3));

    RL::nn::Rng g1(777), g2(777), g3(778);
    Tensor n1{256}, n2{256}, n3{256};
    gaussianInto(n1, 0.0f, 1.0f, g1);
    gaussianInto(n2, 0.0f, 1.0f, g2);
    gaussianInto(n3, 0.0f, 1.0f, g3);
    CHECK(bitEqual(n1, n2));
    CHECK(!bitEqual(n1, n3));

    RL::nn::Rng d1(2024), d2(2024);
    Tensor m1{128}, m2{128};
    dropoutMaskInto(m1, 0.8f, d1);
    dropoutMaskInto(m2, 0.8f, d2);
    CHECK(bitEqual(m1, m2));

    /* 形状无关: (64,64) 与 (4096,) 同 seed 必须给出同一序列 */
    RL::nn::Rng s1(424242), s2(424242);
    Tensor flat{4096}, grid{64, 64};
    bernoulliInto(flat, 0.5f, s1);
    bernoulliInto(grid, 0.5f, s2);
    CHECK(bitEqual(flat, grid));

    /* 交替调用的顺序依赖: 同 seed 下"先 bernoulli 再 gaussian"可复现 */
    RL::nn::Rng a1(1), a2(1);
    Tensor x1{32}, x2{32}, y1{32}, y2{32};
    bernoulliInto(x1, 0.5f, a1);
    gaussianInto(y1, 0.0f, 1.0f, a1);
    bernoulliInto(x2, 0.5f, a2);
    gaussianInto(y2, 0.0f, 1.0f, a2);
    CHECK(bitEqual(x1, x2));
    CHECK(bitEqual(y1, y2));
}

/* --------------------------------------------------------------------------
 * 2) 取值域
 * ------------------------------------------------------------------------ */
static void testValueDomain()
{
    std::printf("[2] 取值域 (bernoulli 0/1, dropout 0/1/keep)\n");

    RL::nn::Rng r(7);
    Tensor b{4096};
    bernoulliInto(b, 0.3f, r);
    bool ok = true;
    for (int64_t i = 0; i < b.numel(); ++i) {
        const float v = b.flat()[i];
        if (v != 0.0f && v != 1.0f) { ok = false; }
    }
    CHECK(ok);

    const float keep = 0.75f;
    RL::nn::Rng dr(9);
    Tensor m{4096};
    dropoutMaskInto(m, keep, dr);
    const float scale = 1.0f / keep;
    bool ok2 = true;
    int ones = 0;
    for (int64_t i = 0; i < m.numel(); ++i) {
        const float v = m.flat()[i];
        if (v != 0.0f && v != scale) { ok2 = false; }
        if (v == scale) { ++ones; }
    }
    CHECK(ok2);
    const double frac = (double)ones / (double)m.numel();
    CHECK(std::fabs(frac - (double)keep) < 0.02);        /* 保留率 ≈ keep */

    /* keep <= 0 退化: 全 0, 不产生 inf */
    RL::nn::Rng zr(3);
    Tensor z{16};
    dropoutMaskInto(z, 0.0f, zr);
    bool allZero = true;
    for (int64_t i = 0; i < z.numel(); ++i) {
        if (z.flat()[i] != 0.0f) { allZero = false; }
    }
    CHECK(allZero);
}

/* --------------------------------------------------------------------------
 * 3) 统计量: 均值/标准差
 * ------------------------------------------------------------------------ */
static void testStatistics()
{
    std::printf("[3] 统计量 (bernoulli 均值 ≈ p, gaussian ≈ N(mu,sigma))\n");

    const int64_t n = 40000;
    RL::nn::Rng br(123);
    Tensor b{n};
    bernoulliInto(b, 0.3f, br);
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) { sum += (double)b.flat()[i]; }
    const double frac = sum / (double)n;
    std::printf("  [read] bernoulli p=0.30 -> 实测 %0.4f\n", frac);
    CHECK(std::fabs(frac - 0.30) < 0.02);

    RL::nn::Rng gr(456);
    Tensor g{n};
    gaussianInto(g, 2.0f, 0.5f, gr);
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) { m += (double)g.flat()[i]; }
    m /= (double)n;
    double var = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double d = (double)g.flat()[i] - m;
        var += d * d;
    }
    var /= (double)n;
    std::printf("  [read] gaussian mu=2.0 sigma=0.5 -> 实测 mean=%0.4f sd=%0.4f\n", m,
                std::sqrt(var));
    CHECK(std::fabs(m - 2.0) < 0.02);
    CHECK(std::fabs(std::sqrt(var) - 0.5) < 0.02);
}

/* --------------------------------------------------------------------------
 * 4) 错误路径
 * ------------------------------------------------------------------------ */
static void testErrors()
{
    std::printf("[4] 错误路径\n");

    RL::nn::Rng r(1);
    Tensor t{4, 4};
    Tensor view = t.transpose(0, 1);
    CHECK_THROWS(bernoulliInto(view, 0.5f, r), std::logic_error);
    CHECK_THROWS(gaussianInto(view, 0.0f, 1.0f, r), std::logic_error);
    CHECK_THROWS(dropoutMaskInto(view, 0.5f, r), std::logic_error);
    Tensor empty;
    CHECK_THROWS(bernoulliInto(empty, 0.5f, r), std::logic_error);
}

int main()
{
    std::printf("==== RL::linalg L4: sampling (bernoulli / gaussian / dropout) ====\n");
    testDeterminism();
    testValueDomain();
    testStatistics();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
