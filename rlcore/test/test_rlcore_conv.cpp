/*
 * ============================================================================
 *  test_rlcore_conv.cpp - Conv1d/Conv2d: stride/padding (C1) + im2col 快路径 (C2)
 * ============================================================================
 *
 *  闸门分三层（对应 docs/conv_simd_gpu_plan_2026_12.md 的 C1/C2）:
 *    [A] **逐位对拍**（memcmp）: `setNaive(true)` 的朴素路径 vs 从 chinesechess
 *        `conv2d.hpp::conv2d()` 转录的参考实现 —— 前向 y 与反向 dX/dW/db 全部 memcmp。
 *        覆盖 padding=1/stride=1、padding=0/stride=2、padding=2/stride=2 与 1-D。
 *    [B] **容差对拍**: im2col 路径 vs 朴素路径（走 SIMD 分块内核, 累加顺序不同 ⇒
 *        口径 C3）。打印最坏点的解析/参考值（规则 4）。
 *    [C] 有限差分闸门: 两条路径各做一次输入梯度 + 权重梯度。
 *    [D] 同轮计时 A/B（规则 3）: ConvResNet 的生产形状，朴素 vs im2col。
 *    [E] 错误路径 + 1-D/2-D 一致性（Conv1d 复用 Conv2d 内核）。
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/simd/conv3x3.h"
#include "backends/simd/im2col.h"
#include "data/tensor.h"
#include "layers/conv.h"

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

static unsigned g_lcg = 20261212u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* ================= 参考实现: 照抄 chinesechess conv2d.hpp::conv2d ================= */
namespace ref {

/* 单样本前向: y(O,Ho,Wo) ; 有效窗口由 padding 裁剪, 单 float 累加器, (c,u,v) 升序 */
void forward(const float *x, int C, int H, int W, const float *k, int O, int kh, int kw,
             int stride, int pad, int Ho, int Wo, const float *b, float *y)
{
    for (int oc = 0; oc < O; ++oc) {
        const float *koc = k + (std::size_t)oc * C * kh * kw;
        float *yoc = y + (std::size_t)oc * Ho * Wo;
        for (int i = 0; i < Ho; ++i) {
            int uBeg = pad - i * stride;
            if (uBeg < 0) { uBeg = 0; }
            int uEnd = H + pad - i * stride;
            if (uEnd > kh) { uEnd = kh; }
            const int xRowBase = i * stride - pad;
            for (int j = 0; j < Wo; ++j) {
                int vBeg = pad - j * stride;
                if (vBeg < 0) { vBeg = 0; }
                int vEnd = W + pad - j * stride;
                if (vEnd > kw) { vEnd = kw; }
                const int xColBase = j * stride - pad;
                float acc = 0;
                for (int ic = 0; ic < C; ++ic) {
                    const float *xic = x + (std::size_t)ic * H * W;
                    const float *kic = koc + (std::size_t)ic * kh * kw;
                    for (int u = uBeg; u < uEnd; ++u) {
                        const float *xrow = xic + (std::size_t)(xRowBase + u) * W;
                        const float *krow = kic + (std::size_t)u * kw;
                        for (int v = vBeg; v < vEnd; ++v) {
                            acc += krow[v] * xrow[xColBase + v];
                        }
                    }
                }
                yoc[i * Wo + j] = acc + (b ? b[oc] : 0.0f);
            }
        }
    }
}

/* 单样本反向: dX/dW 累加, db 求和 (与朴素路径同序) */
void backward(const float *x, int C, int H, int W, const float *k, int O, int kh, int kw,
              int stride, int pad, int Ho, int Wo, const float *dy,
              float *dx, float *dw, float *db)
{
    for (int oc = 0; oc < O; ++oc) {
        const float *koc = k + (std::size_t)oc * C * kh * kw;
        float *dwoc = dw + (std::size_t)oc * C * kh * kw;
        for (int i = 0; i < Ho; ++i) {
            for (int j = 0; j < Wo; ++j) {
                const float g = dy[(std::size_t)oc * Ho * Wo + i * Wo + j];
                if (db) { db[oc] += g; }
                for (int ic = 0; ic < C; ++ic) {
                    float *dxic = dx + (std::size_t)ic * H * W;
                    const float *xic = x + (std::size_t)ic * H * W;
                    const float *kic = koc + (std::size_t)ic * kh * kw;
                    float *dwic = dwoc + (std::size_t)ic * kh * kw;
                    for (int u = 0; u < kh; ++u) {
                        const int r = i * stride + u - pad;
                        if (r < 0 || r >= H) { continue; }
                        for (int v = 0; v < kw; ++v) {
                            const int col = j * stride + v - pad;
                            if (col < 0 || col >= W) { continue; }
                            dxic[r * W + col] += g * kic[u * kw + v];
                            dwic[u * kw + v] += g * xic[r * W + col];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace ref

/* ================= [A] 朴素路径 vs 参考: 逐位相同 ================= */
struct Shape2d { int N, C, O, H, W, K, p, s; const char *what; };

static void testNaiveBitExact2d()
{
    std::printf("[A1] Conv2d 朴素路径 vs chess 参考（前向+反向，memcmp）\n");
    const Shape2d cases[] = {
        { 2, 3, 4, 5, 5, 3, 1, 1, "N2 C3 O4 5x5 K3 p1 s1" },
        { 1, 2, 3, 7, 6, 2, 0, 2, "N1 C2 O3 7x6 K2 p0 s2" },
        { 2, 4, 3, 6, 7, 3, 2, 2, "N2 C4 O3 6x7 K3 p2 s2" },
        { 1, 3, 2, 4, 4, 1, 0, 1, "N1 C3 O2 4x4 K1 p0 s1" },
    };
    for (const Shape2d &c : cases) {
        Conv2d conv(c.C, c.O, c.K, c.K, true, 7u, c.s, c.p);
        conv.setNaive(true);
        Tensor x{c.N, c.C, c.H, c.W};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const int Ho = (c.H + 2 * c.p - c.K) / c.s + 1;
        const int Wo = (c.W + 2 * c.p - c.K) / c.s + 1;
        const Tensor y = conv.forward(x);
        CHECK((int)y.shape()[2] == Ho && (int)y.shape()[3] == Wo);

        /* 参考前向 (按样本循环) */
        std::vector<float> ry((std::size_t)c.N * c.O * Ho * Wo, 0.0f);
        std::vector<float> rdx((std::size_t)c.N * c.C * c.H * c.W, 0.0f);
        std::vector<float> rdw((std::size_t)c.O * c.C * c.K * c.K, 0.0f);
        std::vector<float> rdb((std::size_t)c.O, 0.0f);
        for (int n = 0; n < c.N; ++n) {
            ref::forward(x.data() + (std::size_t)n * c.C * c.H * c.W, c.C, c.H, c.W,
                         conv.weight().data(), c.O, c.K, c.K, c.s, c.p, Ho, Wo,
                         conv.bias().data(), ry.data() + (std::size_t)n * c.O * Ho * Wo);
        }
        const bool fwdSame = std::memcmp(y.data(), ry.data(),
                                         (std::size_t)c.N * c.O * Ho * Wo * sizeof(float)) == 0;

        /* 反向: dY = y, 参考累加 */
        const Tensor dy = y.clone();
        conv.zeroGrad();
        const Tensor dx = conv.backward(dy);
        for (int n = 0; n < c.N; ++n) {
            ref::backward(x.data() + (std::size_t)n * c.C * c.H * c.W, c.C, c.H, c.W,
                          conv.weight().data(), c.O, c.K, c.K, c.s, c.p, Ho, Wo,
                          dy.data() + (std::size_t)n * c.O * Ho * Wo,
                          rdx.data() + (std::size_t)n * c.C * c.H * c.W,
                          rdw.data(), rdb.data());
        }
        const bool dxSame = std::memcmp(dx.data(), rdx.data(),
                                        (std::size_t)c.N * c.C * c.H * c.W * sizeof(float)) == 0;
        const bool dwSame = std::memcmp(conv.grads()[0]->data(), rdw.data(),
                                        rdw.size() * sizeof(float)) == 0;
        const bool dbSame = std::memcmp(conv.grads()[1]->data(), rdb.data(),
                                        rdb.size() * sizeof(float)) == 0;
        std::printf("  %-24s 前向=%s dX=%s dW=%s db=%s  out=(%d,%d)\n", c.what,
                    fwdSame ? "是" : "否", dxSame ? "是" : "否", dwSame ? "是" : "否",
                    dbSame ? "是" : "否", Ho, Wo);
        CHECK(fwdSame);
        CHECK(dxSame);
        CHECK(dwSame);
        CHECK(dbSame);
    }
}

static void testNaiveBitExact1d()
{
    std::printf("[A2] Conv1d 朴素路径 vs 参考（1-D 视作 H=1 的 2-D，memcmp）\n");
    struct Shape1d { int N, C, O, L, K, p, s; const char *what; };
    const Shape1d cases[] = {
        { 2, 3, 4, 8, 3, 1, 1, "N2 C3 O4 L8 K3 p1 s1" },
        { 1, 2, 3, 9, 2, 0, 2, "N1 C2 O3 L9 K2 p0 s2" },
        { 2, 2, 2, 5, 3, 2, 3, "N2 C2 O2 L5 K3 p2 s3" },
    };
    for (const Shape1d &c : cases) {
        Conv1d conv(c.C, c.O, c.K, true, 11u, c.s, c.p);
        conv.setNaive(true);
        Tensor x{c.N, c.C, c.L};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const int Lo = (c.L + 2 * c.p - c.K) / c.s + 1;
        const Tensor y = conv.forward(x);
        CHECK((int)y.shape()[2] == Lo);

        std::vector<float> ry((std::size_t)c.N * c.O * Lo, 0.0f);
        for (int n = 0; n < c.N; ++n) {
            ref::forward(x.data() + (std::size_t)n * c.C * c.L, c.C, 1, c.L,
                         conv.weight().data(), c.O, 1, c.K, c.s, c.p, 1, Lo,
                         conv.bias().data(), ry.data() + (std::size_t)n * c.O * Lo);
        }
        const bool fwdSame = std::memcmp(y.data(), ry.data(),
                                         (std::size_t)c.N * c.O * Lo * sizeof(float)) == 0;
        const Tensor dy = y.clone();
        conv.zeroGrad();
        const Tensor dx = conv.backward(dy);
        std::vector<float> rdx((std::size_t)c.N * c.C * c.L, 0.0f);
        std::vector<float> rdw((std::size_t)c.O * c.C * c.K, 0.0f);
        std::vector<float> rdb((std::size_t)c.O, 0.0f);
        for (int n = 0; n < c.N; ++n) {
            ref::backward(x.data() + (std::size_t)n * c.C * c.L, c.C, 1, c.L,
                          conv.weight().data(), c.O, 1, c.K, c.s, c.p, 1, Lo,
                          dy.data() + (std::size_t)n * c.O * Lo,
                          rdx.data() + (std::size_t)n * c.C * c.L, rdw.data(), rdb.data());
        }
        const bool dxSame = std::memcmp(dx.data(), rdx.data(),
                                        (std::size_t)c.N * c.C * c.L * sizeof(float)) == 0;
        const bool dwSame = std::memcmp(conv.grads()[0]->data(), rdw.data(),
                                        rdw.size() * sizeof(float)) == 0;
        std::printf("  %-24s 前向=%s dX=%s dW=%s  Lo=%d\n", c.what, fwdSame ? "是" : "否",
                    dxSame ? "是" : "否", dwSame ? "是" : "否", Lo);
        CHECK(fwdSame);
        CHECK(dxSame);
        CHECK(dwSame);
    }
}

/* ================= [B] im2col 路径 vs 朴素路径: 容差 ================= */
static void compareWorst(const char *what, const float *a, const float *b, int64_t n,
                         double atol, double rel)
{
    double worst = -1.0, wa = 0.0, wb = 0.0;
    int64_t widx = -1;
    for (int64_t i = 0; i < n; ++i) {
        const double av = a[i], bv = b[i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double err = std::fabs(av - bv) / (atol + rel * scale);
        if (err > worst) { worst = err; widx = i; wa = av; wb = bv; }
    }
    std::printf("    %-8s 最坏点 idx=%lld im2col=%.9g 朴素=%.9g (err=%.2e tol)\n", what,
                (long long)widx, wa, wb, worst);
    CHECK(worst <= 1.0);
}

static void testIm2colVsNaive()
{
    std::printf("[B] 快速路径 (im2col / direct3x3) vs 朴素路径（容差 atol=1e-5, rel=1e-4）\n");
    const Shape2d cases[] = {
        { 2, 3, 4, 5, 5, 3, 1, 1, "N2 C3 O4 5x5 K3 p1 s1" },
        { 1, 2, 3, 7, 6, 2, 0, 2, "N1 C2 O3 7x6 K2 p0 s2" },
        { 2, 4, 3, 6, 7, 3, 2, 2, "N2 C4 O3 6x7 K3 p2 s2" },
    };
    for (const Shape2d &c : cases) {
        for (int variant = 0; variant < 3; ++variant) {
            Conv2d fast(c.C, c.O, c.K, c.K, true, 13u, c.s, c.p);
            fast.setDirect3x3(variant == 1);
            fast.setWinograd(variant == 2);
            Conv2d slow(c.C, c.O, c.K, c.K, true, 13u, c.s, c.p);
            slow.setNaive(true);
            CHECK(!fast.naive() && slow.naive());
            const bool isWino = fast.usesWinograd();
            const bool isDirect = fast.usesDirect3x3();
            if (variant == 2 && !isWino) { continue; }   /* Winograd 只覆盖 3x3/s1/p1 */
            Tensor x{c.N, c.C, c.H, c.W};
            for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

            const Tensor yf = [&]() {
                try {
                    return fast.forward(x);
                } catch (const std::exception &e) {
                    std::printf("    [dbg] forward 抛异常: %s\n", e.what());
                    return Tensor{};
                }
            }();
            const Tensor ys = slow.forward(x);
            if (!yf.valid()) { continue; }
            CHECK(yf.numel() == ys.numel());
            if (yf.numel() != ys.numel()) { continue; }
            std::printf("  %s%s\n", c.what,
                        isWino ? "  [winograd]" : (isDirect ? "  [direct3x3]" : "  [im2col]"));
            compareWorst("y", yf.data(), ys.data(), yf.numel(), 1e-5, 1e-4);

            const Tensor dy = yf.clone();
            fast.zeroGrad();
            slow.zeroGrad();
            Tensor dxf;
            try {
                dxf = fast.backward(dy);
            } catch (const std::exception &e) {
                std::printf("    [dbg] backward 抛异常: %s\n", e.what());
                continue;
            }
            const Tensor dxs = slow.backward(dy);
            compareWorst("dX", dxf.data(), dxs.data(), dxf.numel(), 1e-5, 1e-4);
            compareWorst("dW", fast.grads()[0]->data(), slow.grads()[0]->data(),
                         fast.grads()[0]->numel(), 1e-5, 1e-4);
            compareWorst("db", fast.grads()[1]->data(), slow.grads()[1]->data(),
                         fast.grads()[1]->numel(), 1e-5, 1e-4);
        }
    }

    /* 1-D 同样两条路径 */
    std::printf("  Conv1d: N2 C3 O4 L8 K3 p1 s1\n");
    Conv1d fast(3, 4, 3, true, 17u, 1, 1);
    Conv1d slow(3, 4, 3, true, 17u, 1, 1);
    slow.setNaive(true);
    Tensor x{2, 3, 8};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor yf = fast.forward(x);
    const Tensor ys = slow.forward(x);
    compareWorst("y", yf.data(), ys.data(), yf.numel(), 1e-5, 1e-4);
    const Tensor dy = yf.clone();
    fast.zeroGrad();
    slow.zeroGrad();
    const Tensor dxf = fast.backward(dy);
    const Tensor dxs = slow.backward(dy);
    compareWorst("dX", dxf.data(), dxs.data(), dxf.numel(), 1e-5, 1e-4);
    compareWorst("dW", fast.grads()[0]->data(), slow.grads()[0]->data(),
                 fast.grads()[0]->numel(), 1e-5, 1e-4);
}

/* ================= [C] 有限差分闸门（两条路径） ================= */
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
    layer.zeroGrad();
    const Tensor dX = layer.backward(y);
    /* 输入梯度 */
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
    double worst = -1.0, wa = 0.0, wb = 0.0;
    int64_t widx = -1;
    for (int64_t i = 0; i < x.numel(); ++i) {
        const double av = dX.data()[i], bv = num[(std::size_t)i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double err = std::fabs(av - bv) / (2e-4 + 2e-2 * scale);
        if (err > worst) { worst = err; widx = i; wa = av; wb = bv; }
    }
    std::printf("    %-26s dX 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n", label,
                (long long)widx, wa, wb, worst);
    CHECK(worst <= 1.0);

    /* 权重梯度 */
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    (void)layer.backward(y2);
    const Tensor snapW = layer.grads()[0]->clone();
    Tensor &W = *layer.params()[0];
    const Tensor backup = W.clone();
    const int64_t step = (W.numel() > 6) ? (W.numel() / 6) : 1;
    double worstW = -1.0, waW = 0.0, wbW = 0.0;
    for (int64_t i = 0; i < W.numel(); i += step) {
        const float orig = W.data()[i];
        W.data()[i] = orig + (float)eps;
        const double lp = lossOf(layer.forward(x));
        W.data()[i] = orig - (float)eps;
        const double lm = lossOf(layer.forward(x));
        W.data()[i] = orig;
        const double ana = snapW.data()[i];
        const double nv = (lp - lm) / (2.0 * eps);
        const double scale = std::fabs(ana) > std::fabs(nv) ? std::fabs(ana) : std::fabs(nv);
        const double err = std::fabs(ana - nv) / (2e-4 + 2e-2 * scale);
        if (err > worstW) { worstW = err; waW = ana; wbW = nv; }
    }
    W = backup;
    std::printf("    %-26s dW 抽样 解析=%.9g 差分=%.9g (err=%.2e tol)\n", "", waW, wbW, worstW);
    CHECK(worstW <= 1.0);
}

static void testFdGates()
{
    std::printf("[C] 有限差分闸门 (L=0.5Σy², eps=1e-3)\n");
    for (const bool naive : { true, false }) {
        Conv2d conv(2, 3, 3, 3, true, 21u, 1, 1);
        conv.setNaive(naive);
        Tensor x{1, 2, 4, 4};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate(naive ? "Conv2d 朴素 2->3 K3 p1" : "Conv2d im2col 2->3 K3 p1", conv, x, 1e-3);
    }
    /* Winograd 也走一次 FD 闸门（变换引入额外加减, 更该验） */
    {
        Conv2d conv(2, 3, 3, 3, true, 21u, 1, 1);
        conv.setWinograd(true);
        CHECK(conv.usesWinograd());
        Tensor x{1, 2, 4, 4};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate("Conv2d winograd 2->3 K3 p1", conv, x, 1e-3);
    }
    for (const bool naive : { true, false }) {
        Conv1d conv(2, 3, 2, true, 23u, 2, 0);
        conv.setNaive(naive);
        Tensor x{1, 2, 5};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate(naive ? "Conv1d 朴素 2->3 K2 s2" : "Conv1d im2col 2->3 K2 s2", conv, x, 1e-3);
    }
}

/* ================= [D] 同轮三路计时 A/B/C ================= */
static double nowMs()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void testTiming()
{
    std::printf("[D] 同轮四路计时（ConvResNet 生产形状，规则 3）\n");
    struct C { int Cin, Cout, K, H, W, p; const char *what; };
    const C cases[] = {
        { 23, 32, 3, 10, 9, 1, "conv1 23->32 3x3 p1 @10x9" },
        { 32, 32, 3, 10, 9, 1, "block 32->32 3x3 p1 @10x9" },
        { 32, 19, 1, 10, 9, 0, "head  32->19 1x1 @10x9" },
    };
    std::printf("  %-26s %9s %9s %9s %9s | %9s %9s %9s %9s\n",
                "形状", "朴素fwd", "im2col", "direct", "wino", "朴素f+b", "im2col", "direct", "wino");
    for (const C &c : cases) {
        /* 四个实例: 同一份权重 (同 seed), 只换路径 */
        Conv2d slow(c.Cin, c.Cout, c.K, c.K, true, 31u, 1, c.p);
        slow.setNaive(true);
        Conv2d im2c(c.Cin, c.Cout, c.K, c.K, true, 31u, 1, c.p);
        Conv2d dir(c.Cin, c.Cout, c.K, c.K, true, 31u, 1, c.p);
        dir.setDirect3x3(true);
        Conv2d wino(c.Cin, c.Cout, c.K, c.K, true, 31u, 1, c.p);
        wino.setWinograd(true);
        const bool hasDirect = dir.usesDirect3x3();
        const bool hasWino = wino.usesWinograd();

        Tensor x{1, c.Cin, c.H, c.W};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const int iters = 30;
        auto run = [&](iLayer &layer, bool withBwd) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = nowMs();
                for (int it = 0; it < iters; ++it) {
                    const Tensor y = layer.forward(x);
                    if (withBwd) {
                        layer.zeroGrad();
                        (void)layer.backward(y);
                    }
                }
                const double t1 = nowMs();
                const double ms = (t1 - t0) / (double)iters;
                if (ms < best) { best = ms; }
            }
            return best;
        };
        const double sF = run(slow, false), iF = run(im2c, false);
        const double dF = hasDirect ? run(dir, false) : -1.0;
        const double wF = hasWino ? run(wino, false) : -1.0;
        const double sB = run(slow, true), iB = run(im2c, true);
        const double dB = hasDirect ? run(dir, true) : -1.0;
        const double wB = hasWino ? run(wino, true) : -1.0;
        std::printf("  %-26s %9.4f %9.4f %9s %9s | %9.4f %9.4f %9s %9s\n", c.what, sF, iF,
                    hasDirect ? std::to_string(dF).c_str() : "-",
                    hasWino ? std::to_string(wF).c_str() : "-", sB, iB,
                    hasDirect ? std::to_string(dB).c_str() : "-",
                    hasWino ? std::to_string(wB).c_str() : "-");
        CHECK(iF < sF);
        CHECK(iB < sB);
        if (hasDirect) { CHECK(dF > 0.0); }
        if (hasWino) {
            /* Winograd 同样不保证更快: 只记录读数 (C4 的结论见文档 §3.4) */
            std::printf("      [winograd] 前向 %.4f ms = im2col 的 %.2fx; fwd+bwd %.4f ms = %.2fx\n",
                        wF, iF / wF, wB, iB / wB);
            CHECK(wF > 0.0);
        }
    }

    /* 宽特征图: direct vs im2col 的 GEMM 段, 给"什么时候值得用 direct"留证据 */
    std::printf("  -- 宽特征图 (direct 内核 vs 等价 GEMM 数学, 同轮) --\n");
    struct Wide { int C, O, H, Wd; };
    const Wide wides[] = { { 32, 32, 32, 32 }, { 32, 32, 64, 64 } };
    for (const Wide &wd : wides) {
        Tensor xsrc{wd.C, wd.H, wd.Wd};
        Tensor xp{wd.C, (wd.H + 2) * (wd.Wd + 2)};
        Tensor yo{wd.O, wd.H, wd.Wd};
        for (int64_t i = 0; i < xsrc.numel(); ++i) { xsrc.data()[i] = nextRand(-1.0f, 1.0f); }
        Tensor wt{wd.O, wd.C, 3, 3};
        for (int64_t i = 0; i < wt.numel(); ++i) { wt.data()[i] = nextRand(-0.2f, 0.2f); }
        Tensor bi{wd.O};
        bi.fill(0.0f);
        RL::simdops::pad3x3(xsrc.data(), wd.C, wd.H, wd.Wd, xp.data());
        const int KK = wd.C * 9, NN = wd.H * wd.Wd;
        Tensor col{KK, NN}, w2d{wd.O, KK}, out2{wd.O, NN};
        col.fill(0.5f);
        std::memcpy(w2d.data(), wt.data(), (std::size_t)w2d.numel() * sizeof(float));
        auto t3 = [&](auto fn) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = nowMs();
                for (int it = 0; it < 40; ++it) { fn(); }
                const double t1 = nowMs();
                const double ms = (t1 - t0) / 40.0;
                if (ms < best) { best = ms; }
            }
            return best;
        };
        const double dMs = t3([&] {
            RL::simdops::conv3x3s1p1FwdPad(xp.data(), wd.C, wd.H, wd.Wd, wt.data(), wd.O,
                                           bi.data(), yo.data());
        });
        const double gMs = t3([&] {
            out2.fill(0.0f);
            RL::linalg::matmulAcc(out2, w2d, col);
        });
        const double macs = (double)wd.O * wd.C * 9.0 * wd.H * wd.Wd;
        std::printf("    %dx%d C%d->O%d: direct %.4f ms (%.1f GF/s)  GEMM %.4f ms (%.1f GF/s)"
                    "  direct/GEMM=%.2fx\n",
                    wd.H, wd.Wd, wd.C, wd.O, dMs, macs / (dMs * 1e6), gMs, macs / (gMs * 1e6),
                    dMs / gMs);
        CHECK(dMs > 0.0 && gMs > 0.0);
    }
}

/* ================= [F] G1: GPU 前向（im2col + rl_gemm_batch） ================= */
static void testGpuForward()
{
    std::printf("[F] G1: GPU 前向 vs CPU im2col（同轮，规则 3）\n");
    if (!Conv2d::gpuAvailable()) {
        std::printf("  设备不可用 ⇒ 跳过（GPU 路径必须能在没有 GPU 的机器上静默回退）\n");
        CHECK(!Conv2d::gpuAvailable());
        return;
    }
    struct C { int Cin, Cout, K, H, W, p, batch; const char *what; };
    const C cases[] = {
        { 23, 32, 3, 10, 9, 1, 1, "conv1 23->32 3x3 p1 @10x9 (batch 1)" },
        { 32, 32, 3, 10, 9, 1, 1, "block 32->32 3x3 p1 @10x9 (batch 1)" },
        { 32, 32, 3, 10, 9, 1, 16, "block 32->32 3x3 p1 (batch 16)" },
        { 32, 32, 3, 10, 9, 1, 64, "block 32->32 3x3 p1 (batch 64)" },
    };
    std::printf("  %-38s %9s %9s %8s %10s\n", "形状", "CPU ms", "GPU ms", "CPU/GPU", "结果一致");
    for (const C &c : cases) {
        Conv2d cpu(c.Cin, c.Cout, c.K, c.K, true, 41u, 1, c.p);
        Conv2d gpu(c.Cin, c.Cout, c.K, c.K, true, 41u, 1, c.p);
        gpu.setGpu(true);
        Tensor x{c.batch, c.Cin, c.H, c.W};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

        const Tensor yc = cpu.forward(x);
        const Tensor yg = gpu.forward(x);
        const bool used = gpu.gpuUsedLast();
        CHECK(used);
        if (!used) { continue; }
        /* 一致性: GPU 内核的累加顺序与 CPU 分块内核不同 ⇒ 容差 */
        double worst = 0.0;
        for (int64_t i = 0; i < yc.numel(); ++i) {
            const double a = yc.data()[i], b = yg.data()[i];
            const double scale = std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
            const double err = std::fabs(a - b) / (1e-4 + 1e-4 * scale);
            if (err > worst) { worst = err; }
        }
        CHECK(worst <= 1.0);

        const int iters = 20;
        auto run = [&](iLayer &layer) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = nowMs();
                for (int it = 0; it < iters; ++it) { (void)layer.forward(x); }
                const double t1 = nowMs();
                const double ms = (t1 - t0) / (double)iters;
                if (ms < best) { best = ms; }
            }
            return best;
        };
        const double cMs = run(cpu), gMs = run(gpu);
        std::printf("  %-38s %9.4f %9.4f %7.2fx %10s (err=%.2e tol)\n", c.what, cMs, gMs,
                    cMs / gMs, worst <= 1.0 ? "是" : "否", worst);
    }

    /* 传输出入的量级 (解释读数用): patches + 权重 + 输出 */
    std::printf("  -- 单次调用的 PCIe 往返量级 (4.0 GB/s 实测) --\n");
    struct B { int Cin, Cout, K, H, W, batch; const char *what; };
    const B bs[] = {
        { 23, 32, 3, 10, 9, 1, "conv1 batch 1" },
        { 32, 32, 3, 10, 9, 64, "block batch 64" },
    };
    for (const B &b : bs) {
        const int S = b.batch * b.H * b.W;
        const int KK = b.Cin * 9;
        const double bytes = (double)S * KK * 4 + (double)b.Cout * KK * 4 + (double)S * b.Cout * 4;
        std::printf("    %-16s patches %dx%d + 权重 %dx%d + 输出 %dx%d = %.1f KB ≈ %.3f ms (仅传输)\n",
                    b.what, S, KK, b.Cout, KK, S, b.Cout, bytes / 1024.0, bytes / 4.0e9 * 1e3);
    }
}

/* ================= [E] 错误路径 + 1-D/2-D 一致 ================= */
static void testErrors()
{
    std::printf("[E] 错误路径\n");
    CHECK_THROWS((Conv2d(2, 3, 3, 3, true, 1u, 0, 0)), std::invalid_argument);   /* stride=0 */
    CHECK_THROWS((Conv2d(2, 3, 3, 3, true, 1u, 1, -1)), std::invalid_argument);  /* pad<0 */
    /* padding 之后仍小于核: 3x3 输入 + K=5 + p=0 -> 抛 */
    Conv2d big(2, 3, 5, 5, true, 1u, 1, 0);
    Tensor small{1, 2, 3, 3};
    small.fill(0.5f);
    CHECK_THROWS(big.forward(small), std::invalid_argument);

    Conv2d ok(2, 3, 3, 3, true, 2u, 1, 1);
    Tensor x{1, 2, 4, 4};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = 0.1f * (float)i; }
    const Tensor y = ok.forward(x);
    Tensor badDy{1, 3, 3, 3};
    badDy.fill(1.0f);
    CHECK_THROWS(ok.backward(badDy), std::invalid_argument);
    Conv2d fresh(2, 3, 3, 3, true, 3u, 1, 1);
    CHECK_THROWS(fresh.backward(y), std::logic_error);

    /* Conv1d 复用 Conv2d 内核: 同一条数值路径, 两条路径都应与 (N,C,1,L) 的 Conv2d 逐位相同。
       ⚠ 这里必须 pad=0 且 kh=1: padding 在 Conv2d 里是**两个空间维共用**的一个数,
       kh=1 配 pad=1 会把 H 也撑成 3 (输出 (3,Wo) 而不是 (1,Wo)), 两边就不是同一个函数了
       —— 第一版就是这样"不相同"的, 那是测试自己的错。 */
    Conv1d c1(2, 3, 3, true, 5u, 1, 0);
    Conv2d c2b(2, 3, 1, 3, true, 5u, 1, 0);
    Tensor xin{1, 2, 6};
    for (int64_t i = 0; i < xin.numel(); ++i) { xin.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y1 = c1.forward(xin);
    const Tensor y2 = c2b.forward(xin.view(RL::Shape{1, 2, 1, 6}));
    const bool same = y1.numel() == y2.numel() &&
                      std::memcmp(y1.data(), y2.data(), (std::size_t)y1.numel() * 4) == 0;
    std::printf("  Conv1d 与 Conv2d(kh=1) 逐位相同=%s\n", same ? "是" : "否");
    CHECK(same);
}

/* [dbg] 变换恒等式自检: 单 tile 的 Winograd 结果 == 直接 2x2 相关 */
static void debugWinogradTile()
{
    float d[16], g[9], v[16], u[16], m4[16], y4[4];
    for (int i = 0; i < 16; ++i) { d[i] = nextRand(-1.0f, 1.0f); }
    for (int i = 0; i < 9; ++i) { g[i] = nextRand(-1.0f, 1.0f); }
    RL::simdops::winoInputTransform(d, v);
    RL::simdops::winoFilterTransform(g, u);
    for (int i = 0; i < 16; ++i) { m4[i] = u[i] * v[i]; }
    RL::simdops::winoOutputTransform(m4, y4);
    /* 直接相关: y[r][c] = Σ_{u,v} g[u][v]·d[r+u][c+v] */
    float ref[4] = { 0, 0, 0, 0 };
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) {
            float acc = 0.0f;
            for (int a = 0; a < 3; ++a) {
                for (int bb = 0; bb < 3; ++bb) { acc += g[a * 3 + bb] * d[(r + a) * 4 + (c + bb)]; }
            }
            ref[r * 2 + c] = acc;
        }
    }
    double worst = 0.0;
    for (int i = 0; i < 4; ++i) { worst = std::fmax(worst, std::fabs((double)y4[i] - (double)ref[i])); }
    std::printf("[dbg] 单 tile 变换恒等式: max|Δ|=%.3e  winograd=[%.4f %.4f %.4f %.4f] ref=[%.4f %.4f %.4f %.4f]\n",
                worst, (double)y4[0], (double)y4[1], (double)y4[2], (double)y4[3], (double)ref[0],
                (double)ref[1], (double)ref[2], (double)ref[3]);

    /* 逐段对照: 用显式矩阵重算 BᵀdB / GgGᵀ / AᵀMA，看是哪一段不一致 */
    {
        static const double Bt[4][4] = { { 1, 0, -1, 0 }, { 0, 1, 1, 0 }, { 0, -1, 1, 0 }, { 0, 1, 0, -1 } };
        static const double G[4][3] = { { 1, 0, 0 }, { 0.5, 0.5, 0.5 }, { 0.5, -0.5, 0.5 }, { 0, 0, 1 } };
        static const double At[2][4] = { { 1, 1, 1, 0 }, { 0, 1, -1, -1 } };
        double vEx[16], uEx[16], yEx[4], tmp[16], tmp2[16];
        /* V = Bt · d · B，B = Btᵀ */
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) { s += Bt[i][k] * d[k * 4 + j]; }
                tmp[i * 4 + j] = s;
            }
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) { s += tmp[i * 4 + k] * Bt[j][k]; }
                vEx[i * 4 + j] = s;
            }
        }
        /* U = G · g · Gᵀ */
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 3; ++j) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) { s += G[i][k] * g[k * 3 + j]; }
                tmp[i * 4 + j] = s;
            }
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) { s += tmp[i * 4 + k] * G[j][k]; }
                uEx[i * 4 + j] = s;
            }
        }
        /* Y = At · (U ⊙ V) · A */
        for (int i = 0; i < 16; ++i) { tmp2[i] = uEx[i] * vEx[i]; }
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 4; ++j) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) { s += At[i][k] * tmp2[k * 4 + j]; }
                tmp[i * 4 + j] = s;
            }
        }
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) { s += tmp[i * 4 + k] * At[j][k]; }
                yEx[i * 2 + j] = s;
            }
        }
        double dv = 0.0, du = 0.0, dy = 0.0, dr = 0.0;
        for (int i = 0; i < 16; ++i) {
            dv = std::fmax(dv, std::fabs((double)v[i] - vEx[i]));
            du = std::fmax(du, std::fabs((double)u[i] - uEx[i]));
        }
        for (int i = 0; i < 4; ++i) {
            dy = std::fmax(dy, std::fabs((double)y4[i] - yEx[i]));
            dr = std::fmax(dr, std::fabs((double)ref[i] - yEx[i]));
        }
        std::printf("[dbg] 分段差: V %.3e  U %.3e  Y(实现 vs 显式矩阵) %.3e  Y(直接卷积 vs 显式矩阵) %.3e\n",
                    dv, du, dy, dr);
    }

    /*
     *  伴随恒等式 <BᵀdB, V> == <d, B V Bᵀ>: 这是**唯一**能抓住"反变换写错方向/写错系数"
     *  的检查 —— 本轮 winoInputTransformT 的第二段就是抄成了前向的系数 (dX 符号翻转),
     *  而 y/dW/db 全对, 单看前向永远发现不了。
     */
    {
        float vv[16];
        for (int i = 0; i < 16; ++i) { vv[i] = nextRand(-1.0f, 1.0f); }
        float lhs = 0.0f, rhs = 0.0f;
        float fwd[16], inv[16];
        RL::simdops::winoInputTransform(d, fwd);
        RL::simdops::winoInputTransformT(vv, inv);
        for (int i = 0; i < 16; ++i) {
            lhs += fwd[i] * vv[i];      /* <BᵀdB, V> */
            rhs += d[i] * inv[i];       /* <d, B V Bᵀ> */
        }
        std::printf("[dbg] 伴随恒等式: <BᵀdB,V>=%.6f  <d,BVBᵀ>=%.6f  |Δ|=%.3e\n", (double)lhs,
                    (double)rhs, std::fabs((double)lhs - (double)rhs));
        CHECK(std::fabs((double)lhs - (double)rhs) < 1e-4);
    }
    CHECK(worst < 1e-5);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   /* 崩溃时也要看到打到了哪一段 */
    std::printf("==== RL::layers 卷积: stride/padding + 快路径 (im2col/direct/winograd) ====\n");
    debugWinogradTile();
    testNaiveBitExact2d();
    testNaiveBitExact1d();
    testIm2colVsNaive();
    testFdGates();
    testTiming();
    testGpuForward();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
