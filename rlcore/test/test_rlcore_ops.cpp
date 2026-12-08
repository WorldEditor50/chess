/*
 * ============================================================================
 *  test_rlcore_ops.cpp - 逐元素 / 统计度量 / 矩阵小工具 (L1-L3, 迁移自 N-spirits)
 * ============================================================================
 *
 *  口径:
 *    * 逐元素与 1/0 模式的矩阵小工具用**精确相等**断 (整数构造, 无舍入);
 *    * 含累加的统计量对 double 参考用 |Δ| <= atol + rel·max|ref| 比;
 *    * 广播与视图: 用 (1,3)·(2,3)、(转置视图) 当操作数, 与手工展开比对;
 *    * 错误路径: 秩不匹配/出参不连续/越界都要响亮失败。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/matops.h"
#include "linalg/stats.h"

using RL::Device;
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
            std::printf("  [FAIL] %s:%d  期望抛出 %s\n", __FILE__, __LINE__, #ExT); \
        }                                                                       \
    } while (0)

static bool near(double a, double b, double rel, double atol)
{
    return std::fabs(a - b) <= atol + rel * (std::fabs(b) > 1.0 ? std::fabs(b) : 1.0);
}

static void seq(Tensor &t, float base)
{
    float *p = t.flat();
    for (int64_t i = 0; i < t.numel(); ++i) { p[i] = base + (float)((i % 17) - 8) * 0.25f; }
}

/* --------------------------------------------------------------------------
 * 1) 逐元素: 累加语义 / 广播 / 视图 / 错误路径
 * ------------------------------------------------------------------------ */
static void testElementwise()
{
    std::printf("[1] 逐元素 (addTo/subTo/mulTo/divTo/scaleTo/lerp/copyTo)\n");

    Tensor a{2, 3}, b{2, 3}, out{2, 3};
    seq(a, 1.0f);
    seq(b, 2.0f);

    /* addTo 是"累加到出参": 预填 10 后, 结果 = 10 + a + b */
    out.fill(10.0f);
    addTo(out, a, b);
    for (int i = 0; i < out.numel(); ++i) {
        CHECK(out.flat()[i] == 10.0f + a.flat()[i] + b.flat()[i]);
    }

    out.fill(0.0f);
    subTo(out, a, b);
    for (int i = 0; i < out.numel(); ++i) { CHECK(out.flat()[i] == a.flat()[i] - b.flat()[i]); }

    out.fill(0.0f);
    mulTo(out, a, b);
    for (int i = 0; i < out.numel(); ++i) { CHECK(out.flat()[i] == a.flat()[i] * b.flat()[i]); }

    out.fill(0.0f);
    divTo(out, a, b);
    for (int i = 0; i < out.numel(); ++i) { CHECK(out.flat()[i] == a.flat()[i] / b.flat()[i]); }

    out.fill(0.0f);
    scaleTo(out, a, 2.5f);
    for (int i = 0; i < out.numel(); ++i) { CHECK(out.flat()[i] == a.flat()[i] * 2.5f); }

    /* lerp 是覆盖写: out = (1-α)x1 + α x2 */
    Tensor x1{2, 3}, x2{2, 3};
    seq(x1, 0.0f);
    seq(x2, 100.0f);
    out.fill(-7.0f);
    lerpTo(out, x1, x2, 0.25f);
    for (int i = 0; i < out.numel(); ++i) {
        CHECK(out.flat()[i] == 0.75f * x1.flat()[i] + 0.25f * x2.flat()[i]);
    }
    /* 原地版 */
    Tensor y = x1.clone();
    lerpInPlace(y, x2, 1.0f);
    for (int i = 0; i < out.numel(); ++i) { CHECK(y.flat()[i] == x2.flat()[i]); }

    /* 广播: (1,3) 乘 (2,3) */
    Tensor row{1, 3}, m{2, 3}, bc{2, 3};
    seq(row, 5.0f);
    seq(m, 1.0f);
    bc.fill(0.0f);
    mulTo(bc, row, m);
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) { CHECK(bc.at(i, j) == row.at(0, j) * m.at(i, j)); }
    }

    /* 视图当操作数: 转置视图 */
    Tensor bt = b.transpose(0, 1);      /* (3,2) */
    Tensor mv{2, 3};
    seq(mv, 0.0f);
    Tensor outv{2, 3};
    outv.fill(0.0f);
    /* 用 bt 的转置视图再转回来 == b, 结果应与 b 一致 */
    mulTo(outv, mv, bt.transpose(0, 1));
    for (int i = 0; i < outv.numel(); ++i) { CHECK(outv.flat()[i] == mv.flat()[i] * b.flat()[i]); }

    /* copyTo */
    out.fill(0.0f);
    copyTo(out, a.transpose(0, 1).transpose(0, 1));
    for (int i = 0; i < out.numel(); ++i) { CHECK(out.flat()[i] == a.flat()[i]); }

    /* 错误路径 */
    Tensor badRank{3};
    Tensor out2{2, 3};
    CHECK_THROWS(addTo(out2, badRank, b), std::invalid_argument);
    Tensor wide{2, 4};
    CHECK_THROWS(addTo(out2, a, wide), std::invalid_argument);
    Tensor nonContig = a.transpose(0, 1);
    CHECK_THROWS(addTo(nonContig, a.transpose(0, 1), a.transpose(0, 1)),
                 std::logic_error);
    CHECK_THROWS(addTo(out2, Tensor(), b), std::logic_error);
}

/* --------------------------------------------------------------------------
 * 2) 统计与度量
 * ------------------------------------------------------------------------ */
static void testStats()
{
    std::printf("[2] columnMean/columnVariance/dot/cosine/distL1/distL2\n");

    Tensor x{90, 64};
    seq(x, 3.0f);
    Tensor mu{64}, va{64};
    columnMean(mu, x);
    columnVariance(va, x, mu);
    /* double 参考 */
    for (int j = 0; j < 64; ++j) {
        double s = 0.0;
        for (int i = 0; i < 90; ++i) { s += (double)x.at(i, j); }
        const double m = s / 90.0;
        double v = 0.0;
        for (int i = 0; i < 90; ++i) {
            const double d = (double)x.at(i, j) - m;
            v += d * d;
        }
        v /= 90.0;
        CHECK(near((double)mu.flat()[j], m, 1e-6, 1e-6));
        CHECK(near((double)va.flat()[j], v, 1e-6, 1e-6));
    }

    /* 非连续视图输入: 取 (90,128) 的前 64 列切片 —— 形状仍是 (90,64), 行跨距 128 */
    Tensor big{90, 128};
    seq(big, 3.0f);
    Tensor colsl = big.slice(1, 0, 64);
    CHECK(!colsl.isContiguous());
    Tensor mu2{64}, va2{64};
    columnMean(mu2, colsl);
    columnVariance(va2, colsl, mu2);
    for (int j = 0; j < 64; ++j) {
        double s = 0.0;
        for (int i = 0; i < 90; ++i) { s += (double)big.at(i, j); }
        const double m = s / 90.0;
        double vref = 0.0;
        for (int i = 0; i < 90; ++i) {
            const double d = (double)big.at(i, j) - m;
            vref += d * d;
        }
        vref /= 90.0;
        CHECK(near((double)mu2.flat()[j], m, 1e-6, 1e-6));
        CHECK(near((double)va2.flat()[j], vref, 1e-6, 1e-6));
    }

    /* dot/cosine/dist */
    Tensor p{64}, q{64};
    seq(p, 1.0f);
    seq(q, 2.0f);
    double dp = 0.0, np_ = 0.0, nq = 0.0, d1 = 0.0, d2 = 0.0;
    for (int i = 0; i < 64; ++i) {
        dp += (double)p.flat()[i] * (double)q.flat()[i];
        np_ += (double)p.flat()[i] * (double)p.flat()[i];
        nq += (double)q.flat()[i] * (double)q.flat()[i];
        d1 += std::fabs((double)p.flat()[i] - (double)q.flat()[i]);
        const double d = (double)p.flat()[i] - (double)q.flat()[i];
        d2 += d * d;
    }
    CHECK(near(dotAcc(p, q), dp, 1e-6, 1e-6));
    CHECK(near((double)cosine(p, q), dp / std::sqrt(np_ * nq), 1e-6, 1e-6));
    CHECK(near(distL1(p, q), d1, 1e-6, 1e-6));
    CHECK(near(distL2(p, q), std::sqrt(d2), 1e-6, 1e-6));
    /* 视图参与 dot: 与连续副本一致 */
    CHECK(dotAcc(p.transpose(0, 0).view(RL::Shape{64}), q) == dotAcc(p, q));
    CHECK_THROWS(dotAcc(p, Tensor{63}), std::invalid_argument);
    CHECK_THROWS(columnMean(mu, Tensor{90, 64, 2}), std::invalid_argument);
}

/* --------------------------------------------------------------------------
 * 3) 矩阵小工具与行/列操作
 * ------------------------------------------------------------------------ */
static void testMatOps()
{
    std::printf("[3] eye/upTriangle/lowTriangle/trace/diag/exchange/select/copyRow\n");

    Tensor I = eye(4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) { CHECK(I.at(i, j) == (i == j ? 1.0f : 0.0f)); }
    }
    Tensor U = upTriangle(4, 4);          /* 严格上三角 */
    Tensor L = lowTriangle(4, 4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            CHECK(U.at(i, j) == (j > i ? 1.0f : 0.0f));
            CHECK(L.at(i, j) == (j < i ? 1.0f : 0.0f));
            /* 严格上三角是"未来位置" (j > i); eye + upTriangle = 含对角的上三角 ⇒ j >= i */
            CHECK(((I.at(i, j) + U.at(i, j)) > 0.0f) == (j >= i));
        }
    }
    /* 因果掩码语义: 允许 j <= i (看得到过去与当前) ⇒ eye + lowTriangle */
    Tensor causal{4, 4};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            causal.at(i, j) = ((I.at(i, j) + L.at(i, j)) > 0.0f) ? 1.0f : 0.0f;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const bool allowed = causal.at(i, j) > 0.0f;
            CHECK(allowed == (j <= i));
        }
    }

    Tensor A{3, 3};
    for (int i = 0; i < 9; ++i) { A.flat()[i] = (float)(i + 1); }
    CHECK(trace(A) == 1.0f + 5.0f + 9.0f);
    CHECK_THROWS(trace(Tensor{2, 3}), std::invalid_argument);

    Tensor v{3};
    v.flat()[0] = 2.0f;
    v.flat()[1] = -1.0f;
    v.flat()[2] = 7.0f;
    Tensor D = diag(v);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) { CHECK(D.at(i, j) == (i == j ? v.flat()[i] : 0.0f)); }
    }

    /* exchangeRow/Col */
    Tensor B{3, 3};
    for (int i = 0; i < 9; ++i) { B.flat()[i] = (float)i; }
    exchangeRow(B, 0, 2);
    CHECK(B.at(0, 0) == 6.0f && B.at(0, 1) == 7.0f && B.at(0, 2) == 8.0f);
    CHECK(B.at(2, 0) == 0.0f && B.at(2, 1) == 1.0f && B.at(2, 2) == 2.0f);
    exchangeCol(B, 0, 1);
    CHECK(B.at(0, 0) == 7.0f && B.at(0, 1) == 6.0f);
    CHECK_THROWS(exchangeRow(B, 0, 5), std::out_of_range);

    /* selectRow / copyRowInto */
    Tensor src{3, 4};
    seq(src, 9.0f);
    Tensor row{4};
    selectRow(row, src, 2);
    for (int j = 0; j < 4; ++j) { CHECK(row.flat()[j] == src.at(2, j)); }
    Tensor dst{3, 4};
    dst.fill(0.0f);
    copyRowInto(dst, 1, row);
    for (int j = 0; j < 4; ++j) { CHECK(dst.at(1, j) == src.at(2, j)); }
    CHECK(dst.at(0, 0) == 0.0f);
    CHECK_THROWS(selectRow(row, src, 5), std::out_of_range);
    CHECK_THROWS(copyRowInto(dst, 1, Tensor{3}), std::invalid_argument);
}

int main()
{
    std::printf("==== RL::linalg L1-L3 (elementwise / stats / matops) ====\n");
    testElementwise();
    testStats();
    testMatOps();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
