/*
 * ============================================================================
 *  probe_conv_cost.cpp - 卷积能不能上 SIMD/GPU: 先量"现状 vs im2col+GEMM"
 * ============================================================================
 *
 *  背景（规则 5b: 形状必须来自生产调用点）:
 *    chinesechess 里真正用卷积的是 `ConvResNetExpert`（conv_resnet.hpp）:
 *      conv1 : Conv2d(23 -> C, 3x3, pad=1) + Tanh
 *      blocks: Conv2d(C -> C, 3x3, pad=1) + Tanh + 残差      (C 默认 32)
 *      head  : Conv2d 1x1 (C -> 19) 线性
 *    输入是 10x9 的棋盘（CELLS=90），pad=1 保持空间尺寸不变。
 *    conv_resnet.hpp 的头注已经记过: "朴素三重循环 ~10 ns/MAC ⇒ 4 M MAC/前向 =
 *    ~40 ms，直接不可用"，所以 chess 那边**已经**走 im2col + `MM::ikjk`。
 *
 *  本探针回答两件事:
 *    A. rlcore 现在这份朴素 `layers::Conv2d`（无 padding）的实际吞吐是多少;
 *    B. 同样这段数学, 换成 "im2col(pad) + linalg::matmulNtAcc（AVX2 分块内核）"
 *       能快多少; 并把 im2col 的搬运成本单独列出来（它是纯内存操作, 不是 MAC）。
 *
 *  计时口径 (规则 3): 所有列在**同一次运行内**各测一遍, 只比较同一行比值。
 * ============================================================================
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "data/tensor.h"
#include "layers/conv.h"
#include "linalg/gemm.h"

using namespace RL;

static volatile float g_sink = 0.0f;

static double nowMs()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static unsigned g_lcg = 20261211u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* 朴素卷积 (带 zero-padding), 与 chess conv2d.hpp::conv2d 同形状约定 (N,C,H,W) */
static void convNaivePadded(const float *x, int N, int Cin, int H, int W,
                            const float *w, int Cout, int K, int stride, int pad,
                            int Ho, int Wo, float *y)
{
    for (int n = 0; n < N; ++n) {
        for (int o = 0; o < Cout; ++o) {
            for (int i = 0; i < Ho; ++i) {
                for (int j = 0; j < Wo; ++j) {
                    float acc = 0.0f;
                    for (int c = 0; c < Cin; ++c) {
                        for (int u = 0; u < K; ++u) {
                            const int r = i * stride + u - pad;
                            if (r < 0 || r >= H) { continue; }
                            for (int v = 0; v < K; ++v) {
                                const int col = j * stride + v - pad;
                                if (col < 0 || col >= W) { continue; }
                                acc += x[((std::size_t)n * Cin + c) * H * W + (std::size_t)r * W + col] *
                                       w[((std::size_t)o * Cin + c) * K * K + (std::size_t)u * K + v];
                            }
                        }
                    }
                    y[((std::size_t)n * Cout + o) * Ho * Wo + (std::size_t)i * Wo + j] = acc;
                }
            }
        }
    }
}

/* im2col: 输入 (N,Cin,H,W) + zero-pad -> 列矩阵 (K*Cin, Ho*Wo), 行主序 (kernel, position) */
static void im2col(const float *x, int N, int Cin, int H, int W, int K, int stride, int pad,
                   int Ho, int Wo, float *col)
{
    const int KR = Cin * K * K;
    const int colN = Ho * Wo;                 /* 每个样本的列数; 样本间按 KR*colN 步进 */
    for (int n = 0; n < N; ++n) {
        float *dst = col + (std::size_t)n * KR * colN;
        for (int c = 0; c < Cin; ++c) {
            for (int u = 0; u < K; ++u) {
                for (int v = 0; v < K; ++v) {
                    const int row = (c * K + u) * K + v;      /* 与权重同序 (c,u,v) */
                    float *dr = dst + (std::size_t)row * colN;
                    for (int i = 0; i < Ho; ++i) {
                        const int r = i * stride + u - pad;
                        if (r < 0 || r >= H) {
                            for (int j = 0; j < Wo; ++j) { dr[(std::size_t)i * Wo + j] = 0.0f; }
                            continue;
                        }
                        const float *src = x + ((std::size_t)n * Cin + c) * H * W + (std::size_t)r * W;
                        for (int j = 0; j < Wo; ++j) {
                            const int colIdx = j * stride + v - pad;
                            dr[(std::size_t)i * Wo + j] =
                                (colIdx < 0 || colIdx >= W) ? 0.0f : src[colIdx];
                        }
                    }
                }
            }
        }
    }
}

struct Case { int Cin, Cout, K, H, W, pad, stride, batch; const char *what; };

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== probe: 卷积 现状(朴素) vs im2col+GEMM ====\n");
    std::printf("形状来自 ConvResNetExpert (10x9 棋盘, 3x3 pad=1; head 1x1)\n\n");

    const Case cases[] = {
        { 23, 32, 3, 10, 9, 1, 1, 1, "conv1 23->32 3x3 p1" },
        { 32, 32, 3, 10, 9, 1, 1, 1, "block 32->32 3x3 p1" },
        { 32, 19, 1, 10, 9, 0, 1, 1, "head  32->19 1x1" },
        { 32, 32, 3, 20, 18, 1, 1, 1, "放大 32->32 3x3 20x18" },
        { 32, 32, 3, 10, 9, 1, 1, 16, "批 16: 32->32 3x3" },
        { 32, 32, 3, 10, 9, 1, 1, 64, "批 64: 32->32 3x3" },
    };

    std::printf("%-26s %10s %11s %11s %9s %9s %9s %8s\n",
                "形状", "MAC", "朴素 ms", "朴素GF/s", "im2col", "GEMM ms", "合计 ms", "加速");
    for (const Case &c : cases) {
        const int N = c.batch;
        const int Ho = (c.H + 2 * c.pad - c.K) / c.stride + 1;
        const int Wo = (c.W + 2 * c.pad - c.K) / c.stride + 1;
        const std::size_t mac = (std::size_t)N * c.Cout * c.Cin * c.K * c.K * Ho * Wo;

        std::vector<float> x((std::size_t)N * c.Cin * c.H * c.W);
        std::vector<float> w((std::size_t)c.Cout * c.Cin * c.K * c.K);
        std::vector<float> y((std::size_t)N * c.Cout * Ho * Wo);
        for (auto &v : x) { v = nextRand(-1.0f, 1.0f); }
        for (auto &v : w) { v = nextRand(-1.0f, 1.0f); }
        std::printf("  [dbg] case %s: Ho=%d Wo=%d MAC=%llu\n", c.what, Ho, Wo,
                    (unsigned long long)mac);

        /* 朴素 */
        int itersNaive = (int)(2.0e8 / (double)(mac > 0 ? mac : 1));
        if (itersNaive < 50) { itersNaive = 50; }
        if (itersNaive > 2000) { itersNaive = 2000; }
        g_sink = 0.0f;
        const double t0 = nowMs();
        for (int it = 0; it < itersNaive; ++it) {
            convNaivePadded(x.data(), N, c.Cin, c.H, c.W, w.data(), c.Cout, c.K, c.stride, c.pad,
                            Ho, Wo, y.data());
            g_sink += y[0];
        }
        const double t1 = nowMs();
        const double naiveMs = (t1 - t0) / (double)itersNaive;
        std::printf("  [dbg] 朴素完成 %.4f ms\n", naiveMs);

        /* im2col + GEMM:  C(outC, HW) += W(outC, Cin*K*K) · col(Cin*K*K, HW)  —— 正是 ikjk 形状 */
        Tensor Wt{c.Cout, c.Cin * c.K * c.K};
        std::memcpy(Wt.data(), w.data(), w.size() * sizeof(float));
        const int KR = c.Cin * c.K * c.K;
        const int colN = N * Ho * Wo;
        std::vector<float> col((std::size_t)KR * colN);
        int iters = itersNaive;
        /* im2col 单独计时 */
        g_sink = 0.0f;
        const double c0 = nowMs();
        for (int it = 0; it < iters; ++it) {
            im2col(x.data(), N, c.Cin, c.H, c.W, c.K, c.stride, c.pad, Ho, Wo, col.data());
            g_sink += col[0];
        }
        const double c1 = nowMs();
        const double im2colMs = (c1 - c0) / (double)iters;
        std::printf("  [dbg] im2col 完成 %.4f ms\n", im2colMs);

        /* GEMM 单独计时: C(Cout,HW) += W(Cout,Cin*K*K) · col(Cin*K*K,HW)  —— 这就是 ikkj 形状 */
        Tensor colT{KR, colN};
        std::memcpy(colT.data(), col.data(), col.size() * sizeof(float));
        Tensor outT{c.Cout, colN};
        {
            /* [dbg] 形状自检: ikkj(A(M,K), B(K,N)) 必须先对得上 */
            std::printf("  [dbg] ikkj 形状: M=%d K=%d N=%d\n", c.Cout, KR, colN);
            Tensor os{c.Cout, colN};
            os.fill(0.0f);
            linalg::matmulAcc(os, Wt, colT);
            std::printf("  [dbg] ikkj ok  z=%.6f\n", (double)os.data()[0]);
        }
        g_sink = 0.0f;
        const double g0 = nowMs();
        for (int it = 0; it < iters; ++it) {
            outT.fill(0.0f);
            linalg::matmulAcc(outT, Wt, colT);
            g_sink += outT.data()[0];
        }
        const double g1 = nowMs();
        const double gemmMs = (g1 - g0) / (double)iters;
        std::printf("  [dbg] GEMM 完成 %.4f ms\n", gemmMs);

        const double naiveGF = (double)mac / (naiveMs * 1e6);
        const double totalMs = im2colMs + gemmMs;
        std::printf("%-26s %10llu %11.4f %11.2f %9.4f %9.4f %9.4f %7.2fx\n",
                    c.what, (unsigned long long)mac, naiveMs, naiveGF, im2colMs, gemmMs,
                    totalMs, naiveMs / totalMs);
    }

    std::printf("\n-- 补充: rlcore 现有 layers::Conv2d (无 padding, 输出 8x7) 的吞吐 --\n");
    {
        layers::Conv2d conv(32, 32, 3, 3, true, 7u);
        Tensor xin{1, 32, 10, 9};
        for (int64_t i = 0; i < xin.numel(); ++i) { xin.data()[i] = nextRand(-1.0f, 1.0f); }
        const std::size_t mac = (std::size_t)32 * 32 * 9 * 8 * 7;
        const int iters = 500;
        g_sink = 0.0f;
        const double t0 = nowMs();
        for (int it = 0; it < iters; ++it) {
            const Tensor y = conv.forward(xin);
            g_sink += y.data()[0];
        }
        const double t1 = nowMs();
        const double ms = (t1 - t0) / (double)iters;
        std::printf("  Conv2d(32->32,3x3) 8x7 输出: %.4f ms/次 = %.2f GF/s (MAC=%llu)\n", ms,
                    (double)mac / (ms * 1e6), (unsigned long long)mac);
    }

    std::printf("\n(sink=%.6g; 单位 ms/次; 比值只在本次运行内可比)\n", (double)g_sink);
    return 0;
}

