/*
 * ============================================================================
 *  probe_layer_return_cost.cpp - "forward/backward 按值返回 Tensor" 到底贵不贵
 * ============================================================================
 *
 *  问题: `Tensor forward(const Tensor &)` 每次按值返回一个新 Tensor。有读者担心
 *  "返回对象 = 一次拷贝", 于是想改成出参 (`forwardInto(x, out)`)。本探针把这件事
 *  拆成三段分别称重, 避免靠猜:
 *
 *    C  仅分配/释放: `Tensor t{m,out};` + 读一个元素 (分配 + shared_ptr 控制块 +
 *       析构) —— 这是"按值返回"的**固定成本下限**;
 *    D  fill + GEMM: 预分配缓冲, 每轮 fill(0) + matmulNtAcc (无 bias);
 *    B  "forwardInto" 等价物: 预分配缓冲, fill + GEMM + 逐行加 bias;
 *    A  `Linear::forward` 按值返回 (现状), 每轮全新分配。
 *
 *  于是 A − B = "每轮一次分配 + 一次按值返回"的净成本, 与 C 对照即可知道它是不是
 *  分配本身。C++17 下按值返回是 **NRVO/保证拷贝消除**, 拷贝构造根本不发生
 *  (Tensor 的拷贝也只是 shared_ptr 引用计数自增), 所以比值应该≈1。
 *
 *  形状来自生产调用点 (规则 5b; 见 chinesechess/src/{sacaz,ppomcts}_agent.*):
 *    状态维 1265 (= 1260 棋子区 + 5 上下文), 隐藏 64, 动作头 128 / 8100,
 *    回放批 64 (sacazagent.h: replayBatchSize = 64), 以及一个"宽层"参照 256x512x512。
 *  MCTS 叶子评估是**逐条**前向 (batch = 1) —— 这才是热路径。
 *
 *  计时口径: 同一次运行内各列各自测 (规则 3), 只比较同一行的比值。
 * ============================================================================
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/linear.h"
#include "linalg/gemm.h"

using namespace RL;
using namespace RL::layers;

static volatile float g_sink = 0.0f;

static double nowMs()
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct Case
{
    int m, in, out;
    const char *what;
};

/* C: 只做"分配 + 释放" */
static double benchAllocOnly(const Case &c, int iters)
{
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        Tensor t{c.m, c.out};
        g_sink += t.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;   /* ns/call */
}

/* D: 预分配 + fill + GEMM (无 bias) */
static double benchGemmOnly(const Tensor &x, const Tensor &W, Tensor &y, int iters)
{
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        y.fill(0.0f);
        linalg::matmulNtAcc(y, x, W);
        g_sink += y.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

/* B: "forwardInto": 预分配 + fill + GEMM + 加 bias */
static double benchForwardInto(const Tensor &x, const Tensor &W, const Tensor &b,
                               Tensor &y, int iters)
{
    const int bRows = y.shape()[0];
    const int out = y.shape()[1];
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        y.fill(0.0f);
        linalg::matmulNtAcc(y, x, W);
        float *yp = y.data();
        const float *bp = b.data();
        for (int r = 0; r < bRows; ++r) {
            float *row = yp + (std::size_t)r * (std::size_t)out;
            for (int j = 0; j < out; ++j) { row[j] += bp[j]; }
        }
        g_sink += y.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

/* A: 现状 —— Linear::forward 按值返回, 每轮新分配 */
static double benchForwardByValue(Linear &lin, const Tensor &x, int iters)
{
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        const Tensor y = lin.forward(x);
        g_sink += y.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

/* E: 专用 GEMV 路径 (只对 m=1 有意义): y += W·x, W 用 (out,in) 的行主序 */
static double benchGemvPath(const Tensor &W, const Tensor &x, Tensor &y, int iters)
{
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        y.fill(0.0f);
        linalg::gemvAcc(y, W, x);
        g_sink += y.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

/* 反向: A' 按值返回 dX (现状) */
static double benchBackwardByValue(Linear &lin, const Tensor &x, const Tensor &dY, int iters)
{
    const Tensor y = lin.forward(x);
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        lin.zeroGrad();
        const Tensor dX = lin.backward(dY);
        g_sink += dX.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

/* 反向: B' 预分配 dX 的等价物 (dX 复用 + 同样几何的梯度累加) */
static double benchBackwardPrealloc(Linear &lin, const Tensor &x, const Tensor &dY,
                                    Tensor &dxBuf, int iters)
{
    const Tensor y = lin.forward(x);
    const Tensor &W = *lin.params()[0];
    g_sink = 0.0f;
    const double t0 = nowMs();
    for (int i = 0; i < iters; ++i) {
        lin.zeroGrad();
        dxBuf.fill(0.0f);
        linalg::matmulAcc(dxBuf, dY, W);                 /* dX = dY·W */
        linalg::matmulTnAcc(*lin.grads()[0], dY, x);     /* dW += dYᵀ·x */
        g_sink += dxBuf.flat()[0];
    }
    const double t1 = nowMs();
    return (t1 - t0) * 1e6 / (double)iters;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== probe: forward/backward 按值返回 Tensor 的净成本 ====\n");
    std::printf("形状来自生产调用点: mcts 叶子 batch=1, 状态维 1265, 隐藏 64, 头 128/8100\n\n");

    const Case cases[] = {
        { 1,   1265, 64,   "mcts叶子 1265->64  (热路径)" },
        { 1,   64,   64,   "隐藏层 64->64      (热路径)" },
        { 1,   64,   128,  "动作头 64->128     (legacy)" },
        { 1,   64,   8100, "动作头 64->8100    (aligned)" },
        { 64,  1265, 64,   "回放批 64x1265->64 (训练)" },
        { 256, 512,  512,  "宽层 256x512->512  (参照)" },
    };

    std::printf("%-30s %8s %9s %9s %9s %9s %8s %8s %9s\n",
                "形状", "iters", "C仅分配", "Dfill+GEMM", "B如出参", "A按值", "A-B", "A/B", "E专用GEMV");
    for (const Case &c : cases) {
        const double flops = 2.0 * (double)c.m * (double)c.in * (double)c.out;
        int iters = (int)(2.0e8 / (flops > 0 ? flops : 1.0));
        if (iters < 2000) { iters = 2000; }
        if (iters > 200000) { iters = 200000; }

        Linear lin(c.in, c.out, true, 7u);
        Tensor x{c.m, c.in};
        x.fill(0.5f);
        const Tensor &W = *lin.params()[0];
        const Tensor &bias = *lin.params()[1];
        Tensor yBuf{c.m, c.out};

        const double cNs = benchAllocOnly(c, iters);
        const double dNs = benchGemmOnly(x, W, yBuf, iters);
        const double bNs = benchForwardInto(x, W, bias, yBuf, iters);
        const double aNs = benchForwardByValue(lin, x, iters);
        const double eNs = (c.m == 1) ? benchGemvPath(W, x, yBuf, iters) : -1.0;
        if (c.m == 1) {
            std::printf("%-30s %8d %9.1f %10.1f %9.1f %9.1f %8.1f %8.3f %9.1f  (A/E=%.2fx)\n",
                        c.what, iters, cNs, dNs, bNs, aNs, aNs - bNs, aNs / bNs, eNs, aNs / eNs);
        } else {
            std::printf("%-30s %8d %9.1f %10.1f %9.1f %9.1f %8.1f %8.3f %9s\n",
                        c.what, iters, cNs, dNs, bNs, aNs, aNs - bNs, aNs / bNs, "-");
        }
    }

    std::printf("\n---- 反向 (dX = dY·W, dW += dYᵀ·x) ----\n");
    std::printf("%-30s %8s %9s %9s %8s %8s\n",
                "形状", "iters", "B'预分配", "A'按值", "A'-B'", "A'/B'");
    for (const Case &c : cases) {
        const double flops = 3.0 * (double)c.m * (double)c.in * (double)c.out;
        int iters = (int)(2.0e8 / (flops > 0 ? flops : 1.0));
        if (iters < 2000) { iters = 2000; }
        if (iters > 100000) { iters = 100000; }

        Linear lin(c.in, c.out, true, 11u);
        Tensor x{c.m, c.in};
        x.fill(0.5f);
        Tensor dY{c.m, c.out};
        dY.fill(0.25f);
        Tensor dxBuf{c.m, c.in};

        const double bNs = benchBackwardPrealloc(lin, x, dY, dxBuf, iters);
        const double aNs = benchBackwardByValue(lin, x, dY, iters);
        std::printf("%-30s %8d %9.1f %9.1f %8.1f %8.3f\n",
                    c.what, iters, bNs, aNs, aNs - bNs, aNs / bNs);
    }

    std::printf("\n(sink=%.6g, 防止编译期消除; 单位 ns/次; 比值只在本次运行内可比)\n",
                (double)g_sink);
    return 0;
}
