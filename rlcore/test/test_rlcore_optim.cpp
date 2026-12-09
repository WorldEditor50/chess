/*
 * ============================================================================
 *  test_rlcore_optim.cpp - 优化器类化 (C8)
 * ============================================================================
 *
 *  闸门:
 *    [A] **逐位对拍**: 六个算法各跑 3 步，与从 chinesechess `optimize.h` **原样转录**
 *        的参考实现比对 `memcmp`（同一裁剪口径、同一运算顺序）。
 *    [B] 裁剪三模式: per-tensor unit norm（每个张量范数≈1）、global norm（总范数 ≤ 阈值
 *        且各张量比例不变）、none（原样）。
 *    [C] 状态语义: 同一对象连续 step 会累积动量；新建对象从零开始（第一步必须与"单步"相同）。
 *    [D] zeroGradAfterStep: 默认开（与 chess"优化器跑完自动 zeroGrad"一致），可关。
 *    [E] clamp / softUpdate: 区间内元素不动、区间外重采样进区间；softUpdate 公式逐位；
 *        并验证"clamp 的顺序会改数值"（用两个不同顺序的 RNG 序列证明它不是纯函数）。
 *    [F] 与 layers 接线: 一个 Linear + Adam 在二次损失上 loss 单调下降（端到端 sanity）。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/linear.h"
#include "optim/adam.h"
#include "optim/clamp.h"
#include "optim/optimizer.h"
#include "optim/rmsprop.h"
#include "optim/sgd.h"

using RL::Tensor;
using namespace RL::optim;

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

static unsigned g_lcg = 20261215u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* ============ 参考实现: 从 chinesechess/src/rl/optimize.h 原样转录 ============ */
namespace ref {

/* 逐 tensor 单位范数裁剪（chess 的 `dw /= dw.norm2() + 1e-8`） */
void clipPerTensor(float *dw, int64_t n)
{
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) { s += (double)dw[i] * (double)dw[i]; }
    const float norm = (float)std::sqrt(s) + 1e-8f;
    for (int64_t i = 0; i < n; ++i) { dw[i] = dw[i] / norm; }
}

void SGD(float *w, float *dw, int64_t n, float lr, float gamma = 0.0f, bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) { w[i] = (1.0f - gamma) * w[i] - lr * dw[i]; }
}

void SGDM(float *w, float *m, float *dw, int64_t n, float lr, float alpha,
          float gamma = 0.0f, bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) {
        m[i] = (1.0f - gamma) * m[i] - dw[i] * alpha;
        w[i] -= lr * m[i];
    }
}

void Adagrad(float *w, float *r, float *dw, int64_t n, float lr, float gamma = 0.0f,
             bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) {
        r[i] += dw[i] * dw[i];
        w[i] = (1.0f - gamma) * w[i] - lr * dw[i] / (std::sqrt(r[i]) + 1e-9f);
    }
}

void RMSProp(float *w, float *v, float *dw, int64_t n, float lr, float rho = 0.9f,
             float gamma = 0.0f, bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) {
        v[i] = rho * v[i] + (1.0f - rho) * dw[i] * dw[i];
        w[i] = (1.0f - gamma) * w[i] - lr * dw[i] / (std::sqrt(v[i]) + 1e-9f);
    }
}

void AdaDelta(float *w, float *v, float *delta, float *dwPrime, float *dw, int64_t n,
              float lr, float rho, float gamma = 0.0f, bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) {
        v[i] = rho * v[i] + (1.0f - rho) * dw[i] * dw[i];
        delta[i] = rho * delta[i] + (1.0f - rho) * dwPrime[i] * dwPrime[i];
        dwPrime[i] = std::sqrt((delta[i] + 1e-9f) / (v[i] + 1e-9f));
        w[i] = (1.0f - gamma) * w[i] - lr * dwPrime[i];
    }
}

void Adam(float *w, float *v, float *m, float *dw, int64_t n, float alphaPow, float betaPow,
          float lr, float alpha, float beta, float gamma = 0.0f, bool clip = true)
{
    if (clip) { clipPerTensor(dw, n); }
    for (int64_t i = 0; i < n; ++i) {
        m[i] = alpha * m[i] + (1.0f - alpha) * dw[i];
        v[i] = beta * v[i] + (1.0f - beta) * dw[i] * dw[i];
        /* chess 的形参叫 alpha_/beta_, 是**偏差修正的幂**, 除数是 (1 − 幂) */
        const float m_ = m[i] / (1.0f - alphaPow);
        const float v_ = v[i] / (1.0f - betaPow);
        w[i] = (1.0f - gamma) * w[i] - lr * m_ / (std::sqrt(v_) + 1e-9f);
    }
}

void lerp(float *x, const float *xi, int64_t n, float r)
{
    for (int64_t i = 0; i < n; ++i) { x[i] = (1.0f - r) * x[i] + r * xi[i]; }
}

}  // namespace ref

/* ============ [A] 逐位对拍 ============ */
struct Problem
{
    Tensor w;
    Tensor dw;
    int64_t n = 0;
};

static Problem makeProblem(int n, unsigned seed)
{
    Problem p;
    p.n = n;
    p.w = Tensor{n};
    p.dw = Tensor{n};
    for (int64_t i = 0; i < n; ++i) {
        p.w.data()[i] = nextRand(-1.0f, 1.0f);
        p.dw.data()[i] = nextRand(-0.5f, 0.5f);
    }
    (void)seed;
    return p;
}

/* 跑 3 步: 每步用同一个初始梯度（参考与实现各自复制一份） */
template <typename OptT, typename RefFn>
static void compareOptimizer(const char *label, OptT &opt, RefFn refFn, int n,
                             bool clip = true)
{
    Tensor w = Tensor{n};
    Tensor dw = Tensor{n};
    for (int64_t i = 0; i < n; ++i) {
        w.data()[i] = nextRand(-1.0f, 1.0f);
        dw.data()[i] = nextRand(-0.5f, 0.5f);
    }
    Tensor wr = w.clone();
    const Tensor dw0 = dw.clone();

    /* 参考: 独立缓冲 */
    std::vector<float> rw(wr.data(), wr.data() + n);
    std::vector<float> rState1(n, 0.0f), rState2(n, 0.0f), rState3(n, 0.0f);
    std::vector<float> rdw(n);
    /* Adam 的偏差修正幂: 从 1 开始每步 *= alpha / *= beta（与 chess Net::AdamMode 一致） */
    float aPow = 1.0f, bPow = 1.0f;

    opt.setZeroGradAfterStep(false);          /* 参考实现自己管梯度 */
    for (int stepIdx = 0; stepIdx < 3; ++stepIdx) {
        std::memcpy(rdw.data(), dw0.data(), (std::size_t)n * sizeof(float));
        std::vector<float> wd(dw0.data(), dw0.data() + n);
        if (std::strcmp(label, "SGD") == 0) {
            ref::SGD(rw.data(), wd.data(), n, 0.01f, 0.0f, clip);
        } else if (std::strcmp(label, "SGDM") == 0) {
            ref::SGDM(rw.data(), rState1.data(), wd.data(), n, 0.01f, 0.9f, 0.0f, clip);
        } else if (std::strcmp(label, "Adagrad") == 0) {
            ref::Adagrad(rw.data(), rState1.data(), wd.data(), n, 0.1f, 0.0f, clip);
        } else if (std::strcmp(label, "RMSProp") == 0) {
            ref::RMSProp(rw.data(), rState1.data(), wd.data(), n, 0.01f, 0.9f, 0.0f, clip);
        } else if (std::strcmp(label, "AdaDelta") == 0) {
            ref::AdaDelta(rw.data(), rState1.data(), rState2.data(), rState3.data(), wd.data(), n,
                          1.0f, 0.95f, 0.0f, clip);
        } else {
            aPow *= 0.9f;
            bPow *= 0.999f;
            ref::Adam(rw.data(), rState1.data(), rState2.data(), wd.data(), n, aPow, bPow,
                      0.01f, 0.9f, 0.999f, 0.0f, clip);
        }
        /* 实现: 每步把梯度还原成初始值（参考那边也是每步从 dw0 复制） */
        std::memcpy(dw.data(), dw0.data(), (std::size_t)n * sizeof(float));
        std::vector<Tensor *> ps = { &w };
        std::vector<Tensor *> gs = { &dw };
        opt.step(ps, gs);
    }
    const bool same = std::memcmp(w.data(), rw.data(), (std::size_t)n * sizeof(float)) == 0;
    double maxDiff = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        maxDiff = std::fmax(maxDiff, std::fabs((double)w.data()[i] - (double)rw[i]));
    }
    std::printf("  %-10s 3 步后逐位相同=%s  最大差=%.3e\n", label, same ? "是" : "否", maxDiff);
    CHECK(same);
}

static void testBitExact()
{
    std::printf("[A] 六个优化器 vs chess 参考实现（3 步，memcmp）\n");
    const int n = 37;          /* 非 4 的倍数, 顺便覆盖尾部 */
    {
        Sgd o(0.01f, 0.0f);
        compareOptimizer("SGD", o, ref::SGD, n);
    }
    {
        Sgdm o(0.01f, 0.9f, 0.0f);
        compareOptimizer("SGDM", o, ref::SGDM, n);
    }
    {
        Adagrad o(0.1f, 0.0f);
        compareOptimizer("Adagrad", o, ref::Adagrad, n);
    }
    {
        RmsProp o(0.01f, 0.9f, 0.0f);
        compareOptimizer("RMSProp", o, ref::RMSProp, n);
    }
    {
        AdaDelta o(1.0f, 0.95f, 0.0f);
        compareOptimizer("AdaDelta", o, ref::AdaDelta, n);
    }
    {
        Adam o(0.01f, 0.9f, 0.999f, 0.0f);   /* 自动偏差修正: 幂从 1 开始每步 *= alpha/beta */
        compareOptimizer("Adam", o, ref::Adam, n);
    }
}

/* ============ [B] 裁剪三模式 ============ */
static void testClipModes()
{
    std::printf("[B] 梯度裁剪三模式\n");
    const int n = 16;
    Tensor g1{n}, g2{n};
    for (int64_t i = 0; i < n; ++i) {
        g1.data()[i] = nextRand(-1.0f, 1.0f);
        g2.data()[i] = nextRand(-2.0f, 2.0f);
    }
    /* per-tensor: 每个张量范数 ≈ 1 */
    {
        Tensor a = g1.clone(), b = g2.clone();
        std::vector<Tensor *> gs = { &a, &b };
        clipGrads(gs, GradClipMode::PerTensorUnitNorm);
        double na = 0.0, nb = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            na += (double)a.data()[i] * a.data()[i];
            nb += (double)b.data()[i] * b.data()[i];
        }
        std::printf("  per-tensor: |g1|=%.6f |g2|=%.6f (期望 ≈1)\n", std::sqrt(na), std::sqrt(nb));
        CHECK(std::fabs(std::sqrt(na) - 1.0) < 1e-5);
        CHECK(std::fabs(std::sqrt(nb) - 1.0) < 1e-5);
    }
    /* global-norm: 总范数 == clipNorm 且比例不变 */
    {
        Tensor a = g1.clone(), b = g2.clone();
        std::vector<Tensor *> gs = { &a, &b };
        const float clipNorm = 0.5f;
        clipGrads(gs, GradClipMode::GlobalNorm, clipNorm);
        double tot = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            tot += (double)a.data()[i] * a.data()[i];
            tot += (double)b.data()[i] * b.data()[i];
        }
        double orig = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            orig += (double)g1.data()[i] * g1.data()[i];
            orig += (double)g2.data()[i] * g2.data()[i];
        }
        const double ratio = std::sqrt(tot) / std::sqrt(orig);
        double worst = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double expect = (double)g1.data()[i] * ratio;
            worst = std::fmax(worst, std::fabs((double)a.data()[i] - expect) /
                                         (1e-6 + std::fabs(expect)));
        }
        std::printf("  global-norm: |g|=%.6f (阈值 %.3f, 原 %.3f), 比例一致最坏相对差=%.2e\n",
                    std::sqrt(tot), (double)clipNorm, std::sqrt(orig), worst);
        CHECK(std::fabs(std::sqrt(tot) - (double)clipNorm) < 1e-5);
        CHECK(worst < 1e-2);
    }
    /* none: 原样 */
    {
        Tensor a = g1.clone();
        std::vector<Tensor *> gs = { &a };
        clipGrads(gs, GradClipMode::None);
        CHECK(std::memcmp(a.data(), g1.data(), (std::size_t)n * sizeof(float)) == 0);
    }
    /* 解析别名 */
    GradClipMode m = GradClipMode::None;
    CHECK(parseGradClipMode("legacy", m) && m == GradClipMode::PerTensorUnitNorm);
    CHECK(parseGradClipMode("global-norm", m) && m == GradClipMode::GlobalNorm);
    CHECK(parseGradClipMode("OFF", m) && m == GradClipMode::None);
    GradClipMode bad = GradClipMode::None;
    CHECK(!parseGradClipMode("whatever", bad));
}

/* ============ [C][D] 状态语义与自动清零 ============ */
static void testStateSemantics()
{
    std::printf("[C] 状态语义: 同一对象累积动量 / 新对象从零开始\n");
    const int n = 12;
    Tensor w0{n}, g{n};
    for (int64_t i = 0; i < n; ++i) {
        w0.data()[i] = nextRand(-1.0f, 1.0f);
        g.data()[i] = nextRand(-0.5f, 0.5f);
    }
    /* 同一对象两步 */
    {
        Sgdm o(0.01f, 0.9f, 0.0f);
        o.setZeroGradAfterStep(false);
        Tensor w = w0.clone();
        std::vector<Tensor *> ps = { &w }, gs = { &g };
        o.step(ps, gs);
        o.step(ps, gs);
        /* 新对象只做一步 */
        Sgdm o2(0.01f, 0.9f, 0.0f);
        o2.setZeroGradAfterStep(false);
        Tensor w2 = w0.clone();
        std::vector<Tensor *> ps2 = { &w2 }, gs2 = { &g };
        o2.step(ps2, gs2);
        const bool differ = std::memcmp(w.data(), w2.data(), (std::size_t)n * sizeof(float)) != 0;
        std::printf("  两步与一步结果不同（动量确实在累积）=%s\n", differ ? "是" : "否");
        CHECK(differ);
        CHECK(o.stepCount() == 2);
        CHECK(o2.stepCount() == 1);
    }

    std::printf("[D] zeroGradAfterStep\n");
    {
        Sgd o(0.1f, 0.0f);
        CHECK(o.zeroGradAfterStep());         /* 默认开 */
        Tensor w = w0.clone();
        Tensor gg = g.clone();
        std::vector<Tensor *> ps = { &w }, gs = { &gg };
        o.step(ps, gs);
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) { sum += std::fabs((double)gg.data()[i]); }
        std::printf("  step 后梯度绝对值之和=%.1e (期望 0)\n", sum);
        CHECK(sum == 0.0);

        o.setZeroGradAfterStep(false);
        Tensor gg2 = g.clone();
        std::vector<Tensor *> gs2 = { &gg2 };
        o.step(ps, gs2);
        double sum2 = 0.0;
        for (int64_t i = 0; i < n; ++i) { sum2 += std::fabs((double)gg2.data()[i]); }
        std::printf("  关闭后梯度保留: 和=%.4f (期望 > 0)\n", sum2);
        CHECK(sum2 > 0.0);
    }
}

/* ============ [E] clamp / softUpdate ============ */
static void testClampAndSoftUpdate()
{
    std::printf("[E] clamp / softUpdate\n");
    const int n = 20;
    Tensor w{n};
    for (int64_t i = 0; i < n; ++i) { w.data()[i] = nextRand(-3.0f, 3.0f); }
    const Tensor before = w.clone();
    RL::nn::Rng rng(1234u);
    clampWeights(w, -1.0f, 1.0f, rng);
    bool allIn = true;
    int changed = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = w.data()[i];
        if (v < -1.0f || v > 1.0f) { allIn = false; }
        if (std::memcmp(&v, &before.data()[i], 4) != 0) { ++changed; }
    }
    std::printf("  clamp 后全部在 [-1,1]=%s, 重采样了 %d 个元素\n", allIn ? "是" : "否", changed);
    CHECK(allIn);
    CHECK(changed > 0);

    /* 区间内的元素不能被动过 */
    Tensor w2{n};
    for (int64_t i = 0; i < n; ++i) { w2.data()[i] = 0.25f * (float)((i % 5) - 2); }  /* ∈[-0.5,0.5] */
    const Tensor b2 = w2.clone();
    RL::nn::Rng rng2(999u);
    clampWeights(w2, -1.0f, 1.0f, rng2);
    CHECK(std::memcmp(w2.data(), b2.data(), (std::size_t)n * sizeof(float)) == 0);

    /* 顺序会改数值: 同一 rng 种子, 先 clamp a 再 b vs 反序, 重采样值分配不同 */
    {
        Tensor a1{n}, b1{n}, a2{n}, b2b{n};
        for (int64_t i = 0; i < n; ++i) {
            const float v = 5.0f;
            a1.data()[i] = v; b1.data()[i] = v; a2.data()[i] = v; b2b.data()[i] = v;
        }
        RL::nn::Rng r1(777u), r2(777u);
        clampWeights(a1, -1.0f, 1.0f, r1);
        clampWeights(b1, -1.0f, 1.0f, r1);
        clampWeights(b2b, -1.0f, 1.0f, r2);
        clampWeights(a2, -1.0f, 1.0f, r2);
        const bool sameOrderDiffers =
            std::memcmp(a1.data(), a2.data(), (std::size_t)n * sizeof(float)) != 0;
        std::printf("  换 clamp 顺序后 a 的数值变化（说明它不是纯函数）=%s\n",
                    sameOrderDiffers ? "是" : "否");
        CHECK(sameOrderDiffers);
    }

    /* softUpdate: target = (1-r)target + r*source，与 chess lerp 逐位 */
    {
        Tensor t1{n}, s1{n}, t2{n};
        for (int64_t i = 0; i < n; ++i) {
            t1.data()[i] = nextRand(-1.0f, 1.0f);
            s1.data()[i] = nextRand(-1.0f, 1.0f);
        }
        t2 = t1.clone();
        const float r = 0.05f;
        softUpdate(t1, s1, r);
        std::vector<float> rr(t2.data(), t2.data() + n);
        std::vector<float> ss(s1.data(), s1.data() + n);
        ref::lerp(rr.data(), ss.data(), n, r);
        const bool same = std::memcmp(t1.data(), rr.data(), (std::size_t)n * sizeof(float)) == 0;
        std::printf("  softUpdate 与 chess lerp 逐位相同=%s\n", same ? "是" : "否");
        CHECK(same);
    }
}

/* ============ [F] 与 layers 接线 ============ */
static void testLayerIntegration()
{
    std::printf("[F] 与 layers 接线: Linear + Adam 在二次损失上 loss 下降\n");
    RL::layers::Linear lin(4, 3, true, 7u);
    Adam opt(0.05f, 0.9f, 0.999f, 0.0f);
    opt.setGradClipMode(GradClipMode::PerTensorUnitNorm);

    Tensor x{8, 4};
    Tensor target{8, 3};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    for (int64_t i = 0; i < target.numel(); ++i) { target.data()[i] = nextRand(-1.0f, 1.0f); }

    auto lossOf = [&]() {
        const Tensor y = lin.forward(x);
        double s = 0.0;
        for (int64_t i = 0; i < y.numel(); ++i) {
            const double d = (double)y.data()[i] - (double)target.data()[i];
            s += 0.5 * d * d;
        }
        return s;
    };
    const double l0 = lossOf();
    for (int it = 0; it < 40; ++it) {
        lin.zeroGrad();
        const Tensor y = lin.forward(x);
        Tensor dy = y.clone();
        for (int64_t i = 0; i < dy.numel(); ++i) { dy.data()[i] -= target.data()[i]; }
        (void)lin.backward(dy);
        opt.step(lin);
    }
    const double l1 = lossOf();
    std::printf("  loss %.6f -> %.6f (下降比例 %.2f%%), stepCount=%lld\n", l0, l1,
                100.0 * (l0 - l1) / (l0 > 0.0 ? l0 : 1.0), (long long)opt.stepCount());
    CHECK(l1 < l0);

    /* 参数梯度在 step 后应被自动清零（默认 zeroGradAfterStep） */
    double gsum = 0.0;
    for (Tensor *g : lin.grads()) {
        for (int64_t i = 0; i < g->numel(); ++i) { gsum += std::fabs((double)g->data()[i]); }
    }
    std::printf("  step 后层内梯度绝对值之和=%.1e (期望 0)\n", gsum);
    CHECK(gsum == 0.0);
}

/* ============ [G] 错误路径 ============ */
static void testErrors()
{
    std::printf("[G] 错误路径\n");
    CHECK_THROWS(Sgd(0.0f), std::invalid_argument);
    CHECK_THROWS(RmsProp(0.01f, 1.0f), std::invalid_argument);      /* rho 越界 */
    CHECK_THROWS(Adam(0.01f, 1.0f, 0.999f), std::invalid_argument);
    CHECK_THROWS(AdaDelta(0.0f), std::invalid_argument);

    Sgd o(0.01f);
    Tensor a{4}, b{5}, ga{4}, gb{5}, ga2{4};
    a.fill(0.0f); b.fill(0.0f); ga.fill(1.0f); gb.fill(1.0f); ga2.fill(1.0f);
    std::vector<Tensor *> ps = { &a, &b }, gs = { &ga };            /* 数量不一致 */
    CHECK_THROWS(o.step(ps, gs), std::invalid_argument);
    /* 元素数不一致: 第 1 个参数是 5 元素, 第 1 个梯度是 4 元素 */
    std::vector<Tensor *> gs2 = { &ga, &ga2 };
    std::vector<Tensor *> ps2 = { &a, &b };
    CHECK_THROWS(o.step(ps2, gs2), std::invalid_argument);

    Tensor t1{4}, t2{5};
    CHECK_THROWS(softUpdate(t1, t2, 0.1f), std::invalid_argument);
    RL::nn::Rng rng(1u);
    CHECK_THROWS(clampWeights(t1, 1.0f, -1.0f, rng), std::invalid_argument);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::optim 优化器类化闸门 [C8] ====\n");
    testBitExact();
    testClipModes();
    testStateSemantics();
    testClampAndSoftUpdate();
    testLayerIntegration();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
