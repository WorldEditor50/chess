/*
 * ============================================================================
 *  test_rlcore_pool.cpp - 最大池化 / 平均池化 / 全局平均池化
 * ============================================================================
 *
 *  闸门:
 *    [A] **逐位对拍** (memcmp): 前向与反向都与 chess 的 `MaxPooling2d` /
 *        `AvgPooling2d` 标量转录逐位相同（池化没有矩阵运算，全部是 float 比较/累加，
 *        所以这里不该有容差）。
 *    [B] 重叠窗口 (stride < kernel) 的反向必须**累加**而不是覆盖。
 *    [C] 有限差分闸门 (规则 4 打印最坏点): dX 与数值差分对拍。
 *    [D] 1-D 与 2-D 等价: (N,C,L) 的 MaxPool1d 与 (N,C,1,L) 的 MaxPool2d 结果逐位相同。
 *    [E] 全局平均池化: 值与反向 (每个位置 dY/(H·W))。
 *    [F] 错误路径: kernel > 输入、秩不对、dY 形状不对。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/pool.h"

using RL::Tensor;
using namespace RL::layers;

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

static unsigned g_lcg = 20261208u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* ===================== [A] 参考实现: 照抄 chess conv2d.hpp ===================== */
namespace ref {

/* chess: MaxPooling2d::forward (o(n,i,j) = max(window), mask 记 h*K+k) */
void maxPool2d(const float *x, int C, int H, int W, int K, int S, float *y, int *arg,
               int Ho, int Wo)
{
    for (int n = 0; n < C; ++n) {
        const float *plane = x + (std::size_t)n * H * W;
        float *out = y + (std::size_t)n * Ho * Wo;
        int *ag = arg + (std::size_t)n * Ho * Wo;
        for (int i = 0; i < Ho; ++i) {
            for (int j = 0; j < Wo; ++j) {
                float maxValue = -1e10f;
                int maxIdx = 0;
                for (int h = 0; h < K; ++h) {
                    for (int k = 0; k < K; ++k) {
                        const float value = plane[(h + i * S) * W + (k + j * S)];
                        if (value > maxValue) {
                            maxValue = value;
                            maxIdx = h * K + k;
                        }
                    }
                }
                out[i * Wo + j] = maxValue;
                ag[i * Wo + j] = maxIdx;
            }
        }
    }
}

/* chess: MaxPooling2d::backward (梯度只回到 mask 指的位置, 累加) */
void maxPool2dBackward(const float *dy, const int *arg, int C, int H, int W, int K, int S,
                       float *dx, int Ho, int Wo)
{
    for (std::size_t t = 0; t < (std::size_t)C * H * W; ++t) { dx[t] = 0.0f; }
    for (int n = 0; n < C; ++n) {
        float *plane = dx + (std::size_t)n * H * W;
        const float *din = dy + (std::size_t)n * Ho * Wo;
        const int *ag = arg + (std::size_t)n * Ho * Wo;
        for (int i = 0; i < Ho; ++i) {
            for (int j = 0; j < Wo; ++j) {
                const int encoded = ag[i * Wo + j];
                const int hOff = encoded / K;
                const int kOff = encoded % K;
                const int hiIdx = hOff + i * S;
                const int wiIdx = kOff + j * S;
                if (hiIdx >= 0 && hiIdx < H && wiIdx >= 0 && wiIdx < W) {
                    plane[hiIdx * W + wiIdx] += din[i * Wo + j];
                }
            }
        }
    }
}

/* chess: AvgPooling2d::forward (Σ/(K·K)) */
void avgPool2d(const float *x, int C, int H, int W, int K, int S, float *y, int Ho, int Wo)
{
    for (int n = 0; n < C; ++n) {
        const float *plane = x + (std::size_t)n * H * W;
        float *out = y + (std::size_t)n * Ho * Wo;
        for (int i = 0; i < Ho; ++i) {
            for (int j = 0; j < Wo; ++j) {
                float u = 0.0f;
                for (int h = 0; h < K; ++h) {
                    for (int k = 0; k < K; ++k) { u += plane[(h + i * S) * W + (k + j * S)]; }
                }
                out[i * Wo + j] = u / (float)(K * K);
            }
        }
    }
}

/* chess: AvgPooling2d::backward (dY/(K·K) 均分, 累加) */
void avgPool2dBackward(const float *dy, int C, int H, int W, int K, int S, float *dx,
                       int Ho, int Wo)
{
    const float scale = 1.0f / (float)(K * K);
    for (std::size_t t = 0; t < (std::size_t)C * H * W; ++t) { dx[t] = 0.0f; }
    for (int n = 0; n < C; ++n) {
        float *plane = dx + (std::size_t)n * H * W;
        const float *din = dy + (std::size_t)n * Ho * Wo;
        for (int i = 0; i < Ho; ++i) {
            for (int j = 0; j < Wo; ++j) {
                const float e = din[i * Wo + j] * scale;
                if (e == 0.0f) { continue; }
                for (int u = 0; u < K; ++u) {
                    for (int v = 0; v < K; ++v) {
                        const int hiIdx = u + i * S;
                        const int wiIdx = v + j * S;
                        if (hiIdx < H && wiIdx < W) { plane[hiIdx * W + wiIdx] += e; }
                    }
                }
            }
        }
    }
}

}  // namespace ref

/* ===================== [A] 逐位对拍: MaxPool2d / AvgPool2d ===================== */
static void testBitExact2d()
{
    std::printf("[A] 2-D 池化与 chess 参考逐位相同 (N=2,C=2)\n");
    struct Case { int H, W, K, S; const char *what; };
    const Case cases[] = {
        { 4, 4, 2, 2, "4x4 K2 S2 (不重叠)" },
        { 6, 6, 3, 2, "6x6 K3 S2 (重叠)" },
        { 7, 5, 3, 3, "7x5 K3 S3 (不整除)" },
        { 5, 9, 2, 3, "5x9 K2 S3 (宽 stride)" },
    };
    const int N = 2, C = 2;
    for (const Case &c : cases) {
        const int Ho = (c.H - c.K) / c.S + 1, Wo = (c.W - c.K) / c.S + 1;
        Tensor x{N, C, c.H, c.W};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

        /* --- max pool --- */
        {
            MaxPool2d mp(c.K, c.K, c.S, c.S);
            const Tensor y = mp.forward(x);
            CHECK(y.shape()[2] == Ho && y.shape()[3] == Wo);
            std::vector<float> ry((std::size_t)C * Ho * Wo, 0.0f);
            std::vector<int> arg((std::size_t)C * Ho * Wo, 0);
            ref::maxPool2d(x.data(), C, c.H, c.W, c.K, c.S, ry.data(), arg.data(), Ho, Wo);
            const bool fwdSame = std::memcmp(y.data(), ry.data(),
                                             (std::size_t)C * Ho * Wo * sizeof(float)) == 0;

            /* dY = y ⇒ 反向 */
            const Tensor dy = y.clone();
            const Tensor dx = mp.backward(dy);
            std::vector<float> rdx((std::size_t)C * c.H * c.W, 0.0f);
            ref::maxPool2dBackward(dy.data(), arg.data(), C, c.H, c.W, c.K, c.S, rdx.data(), Ho, Wo);
            const bool bwdSame = std::memcmp(dx.data(), rdx.data(),
                                             (std::size_t)C * c.H * c.W * sizeof(float)) == 0;
            std::printf("  max %-22s 前向逐位=%s 反向逐位=%s  out=(%d,%d)\n", c.what,
                        fwdSame ? "是" : "否", bwdSame ? "是" : "否", Ho, Wo);
            CHECK(fwdSame);
            CHECK(bwdSame);
        }
        /* --- avg pool --- */
        {
            AvgPool2d ap(c.K, c.K, c.S, c.S);
            const Tensor y = ap.forward(x);
            std::vector<float> ry((std::size_t)C * Ho * Wo, 0.0f);
            ref::avgPool2d(x.data(), C, c.H, c.W, c.K, c.S, ry.data(), Ho, Wo);
            const bool fwdSame = std::memcmp(y.data(), ry.data(),
                                             (std::size_t)C * Ho * Wo * sizeof(float)) == 0;
            const Tensor dy = y.clone();
            const Tensor dx = ap.backward(dy);
            std::vector<float> rdx((std::size_t)C * c.H * c.W, 0.0f);
            ref::avgPool2dBackward(dy.data(), C, c.H, c.W, c.K, c.S, rdx.data(), Ho, Wo);
            const bool bwdSame = std::memcmp(dx.data(), rdx.data(),
                                             (std::size_t)C * c.H * c.W * sizeof(float)) == 0;
            std::printf("  avg %-22s 前向逐位=%s 反向逐位=%s\n", c.what,
                        fwdSame ? "是" : "否", bwdSame ? "是" : "否");
            CHECK(fwdSame);
            CHECK(bwdSame);
        }
    }
}

/* ===================== [B] 重叠窗口反向必须累加 ===================== */
static void testOverlapAccumulate()
{
    std::printf("[B] 重叠窗口 (K=2,S=1) 反向累加\n");
    const int C = 1, H = 4, W = 4, K = 2, S = 1;
    const int Ho = (H - K) / S + 1, Wo = (W - K) / S + 1;   /* 3x3 */
    Tensor x{1, C, H, W};
    /* 让每个 2x2 窗口的最大值都落在 (1,1): 中心放最大, 其余递减 */
    float *xp = x.data();
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            xp[i * W + j] = -std::fabs((float)(i - 1)) - std::fabs((float)(j - 1));
        }
    }
    MaxPool2d mp(K, K, S, S);
    const Tensor y = mp.forward(x);
    Tensor dY = y.clone();
    dY.fill(1.0f);                                  /* 全 1 的 dY: 数"有多少输出路由到这里" */
    const Tensor dX = mp.backward(dY);
    /* 值场在 (1,1) 取到最大, 包含 (1,1) 的窗口是 i∈{0,1}, j∈{0,1} 共 4 个 ⇒ dX[1][1] = 4 */
    const float center = dX.data()[1 * W + 1];
    double total = 0.0;
    for (int64_t t = 0; t < dX.numel(); ++t) { total += (double)dX.data()[t]; }
    std::printf("  中心 dX=%.1f (期望 4)  dX 总和=%.1f (期望 %d = 输出个数)\n",
                (double)center, total, Ho * Wo);
    CHECK(center == 4.0f);
    CHECK(total == (double)(Ho * Wo));
}

/* ===================== [C] 有限差分闸门 ===================== */
static double lossOf(const Tensor &y)
{
    double s = 0.0;
    for (int64_t i = 0; i < y.numel(); ++i) {
        s += 0.5 * (double)y.data()[i] * (double)y.data()[i];
    }
    return s;
}

static void fdGate(const char *label, iLayer &layer, Tensor x, double eps)
{
    const Tensor y = layer.forward(x);
    const Tensor dX = layer.backward(y);
    std::vector<float> num((std::size_t)x.numel(), 0.0f);
    for (int64_t i = 0; i < x.numel(); ++i) {
        const float orig = x.data()[i];
        x.data()[i] = orig + (float)eps;
        const double lp = lossOf(layer.forward(x));
        x.data()[i] = orig - (float)eps;
        const double lm = lossOf(layer.forward(x));
        x.data()[i] = orig;
        num[(std::size_t)i] = (float)((lp - lm) / (2.0 * eps));
    }
    double maxErr = -1.0, wa = 0.0, wb = 0.0;
    int64_t widx = -1;
    for (int64_t i = 0; i < x.numel(); ++i) {
        const double av = dX.data()[i], bv = num[(std::size_t)i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double tol = 2e-4 + 2e-2 * scale;
        const double err = std::fabs(av - bv) / tol;
        if (err > maxErr) { maxErr = err; widx = i; wa = av; wb = bv; }
    }
    std::printf("  %-26s 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)%s\n", label,
                (long long)widx, wa, wb, maxErr, maxErr <= 1.0 ? "" : "  <== 超差");
    CHECK(maxErr <= 1.0);
}

static void testFdGates()
{
    std::printf("[C] 有限差分闸门 (L=0.5Σy², eps=1e-3)\n");
    {
        Tensor x{1, 2, 4, 4};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        MaxPool2d mp(2, 2, 2, 2);
        fdGate("MaxPool2d 4x4 K2 S2", mp, x, 1e-3);
    }
    {
        Tensor x{1, 2, 4, 4};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        AvgPool2d ap(2, 2, 2, 2);
        fdGate("AvgPool2d 4x4 K2 S2", ap, x, 1e-3);
    }
    {
        Tensor x{1, 2, 8};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        MaxPool1d mp(2, 2);
        fdGate("MaxPool1d L=8 K2 S2", mp, x, 1e-3);
    }
    {
        Tensor x{1, 2, 8};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        AvgPool1d ap(2, 2);
        fdGate("AvgPool1d L=8 K2 S2", ap, x, 1e-3);
    }
    {
        Tensor x{1, 2, 4, 4};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        GlobalAvgPool2d gp;
        fdGate("GlobalAvgPool2d 4x4", gp, x, 1e-3);
    }
}

/* ===================== [D] 1-D 与 2-D 等价 ===================== */
static void test1dMatches2d()
{
    std::printf("[D] 1-D 与 2-D(kh=1) 等价\n");
    Tensor x{2, 3, 6};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor x4 = x.view(RL::Shape{2, 3, 1, 6});

    MaxPool1d a(2, 2);
    MaxPool2d b(1, 2, 1, 2);
    const Tensor ya = a.forward(x);
    const Tensor yb = b.forward(x4);
    CHECK(ya.shape()[2] == yb.shape()[3]);
    const bool same = std::memcmp(ya.data(), yb.data(),
                                  (std::size_t)ya.numel() * sizeof(float)) == 0;
    std::printf("  MaxPool 1-D vs 2-D(kh=1) 逐位相同=%s  形状=(%d,%d,%d)\n", same ? "是" : "否",
                ya.shape()[0], ya.shape()[1], ya.shape()[2]);
    CHECK(same);

    AvgPool1d c(3, 3);
    AvgPool2d d(1, 3, 1, 3);
    const Tensor yc = c.forward(x);
    const Tensor yd = d.forward(x4);
    const bool sameAvg = std::memcmp(yc.data(), yd.data(),
                                     (std::size_t)yc.numel() * sizeof(float)) == 0;
    std::printf("  AvgPool 1-D vs 2-D(kh=1) 逐位相同=%s\n", sameAvg ? "是" : "否");
    CHECK(sameAvg);
}

/* ===================== [E] 全局平均池化 ===================== */
static void testGlobalAvg()
{
    std::printf("[E] 全局平均池化 (N=1,C=2,H=3,W=2)\n");
    const int H = 3, W = 2, C = 2;
    Tensor x{1, C, H, W};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = (float)(i + 1); }
    GlobalAvgPool2d gp;
    const Tensor y = gp.forward(x);
    CHECK(y.rank() == 4);
    CHECK(y.shape()[2] == 1 && y.shape()[3] == 1);
    bool ok = true;
    for (int c = 0; c < C; ++c) {
        double expect = 0.0;
        for (int t = 0; t < H * W; ++t) {
            expect += (double)x.data()[(std::size_t)c * H * W + t];
        }
        expect /= (double)(H * W);
        if (std::fabs((double)y.data()[c] - expect) > 1e-5) { ok = false; }
    }
    const Tensor dy = y.clone();
    const Tensor dx = gp.backward(dy);
    bool bwdOk = true;
    for (int c = 0; c < C; ++c) {
        const double expect = (double)dy.data()[c] / (double)(H * W);
        for (int t = 0; t < H * W; ++t) {
            if (std::fabs((double)dx.data()[(std::size_t)c * H * W + t] - expect) > 1e-6) {
                bwdOk = false;
            }
        }
    }
    std::printf("  前向均值正确=%s  反向均分正确=%s  y=[%.4f %.4f]\n", ok ? "是" : "否",
                bwdOk ? "是" : "否", (double)y.data()[0], (double)y.data()[1]);
    CHECK(ok);
    CHECK(bwdOk);
}

/* ===================== [F] 错误路径 ===================== */
static void testErrors()
{
    std::printf("[F] 错误路径\n");
    CHECK_THROWS((MaxPool2d(0, 2)), std::invalid_argument);
    CHECK_THROWS((MaxPool2d(2, 2, -1, 2)), std::invalid_argument);
    Tensor small{1, 1, 3, 3};
    small.fill(1.0f);
    MaxPool2d big(4, 4, 4, 4);
    CHECK_THROWS(big.forward(small), std::invalid_argument);   /* kernel > 输入 */
    AvgPool2d bigAvg(4, 4, 4, 4);
    CHECK_THROWS(bigAvg.forward(small), std::invalid_argument);

    Tensor x{1, 1, 4, 4};
    x.fill(1.0f);
    MaxPool2d mp(2, 2, 2, 2);
    (void)mp.forward(x);
    Tensor badDy{1, 1, 3, 3};
    badDy.fill(1.0f);
    CHECK_THROWS(mp.backward(badDy), std::invalid_argument);
    /* 秩不对 */
    Tensor rank3{1, 4, 4};
    rank3.fill(1.0f);
    CHECK_THROWS(mp.forward(rank3), std::invalid_argument);
    /* 反向必须先 forward */
    MaxPool2d fresh(2, 2, 2, 2);
    CHECK_THROWS(fresh.backward(badDy), std::logic_error);
}

int main()
{
    std::printf("==== RL::layers 池化 (Max/Avg/GlobalAvg) 闸门 ====\n");
    testBitExact2d();
    testOverlapAccumulate();
    testFdGates();
    test1dMatches2d();
    testGlobalAvg();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
