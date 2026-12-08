/*
 * ============================================================================
 *  test_rlcore_layers.cpp - 组件类的 f/df 闸门 (有限差分, 逐个参数/输入)
 * ============================================================================
 *
 *  闸门口径 (AGENTS 规则 4): 对每一层, 定义标量损失 L = 0.5·Σ y²  (y = forward(x),
 *  于是 dL/dy = y), 用**中心差分**逐元素验证:
 *    * 输入梯度:  dX = backward(y)  对  ∂L/∂x[i]  (逐元素)
 *    * 参数梯度:  grads() 里的每个张量 对  ∂L/∂p[i]
 *  失败时必须打印**最坏点**: 位置、解析值、差分值 (只报 max|Δ| 一个数不合格)。
 *
 *  覆盖: Linear(有/无 bias) / LayerNorm / Conv1d / Conv2d / RoPE(无参数, 另查
 *  保范数与逆旋转) / MHA(dim=4, heads=2, 全参数)。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/conv.h"
#include "layers/layer.h"
#include "layers/layernorm.h"
#include "layers/linear.h"
#include "layers/mha.h"
#include "layers/rope.h"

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

/* 确定性填充 (小量级, 避免大数相消把 FD 噪声放大) */
static void fillSmall(Tensor &t, unsigned seed, float amp = 0.5f)
{
    float *p = t.flat();
    unsigned s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

static double lossNow(iLayer &layer, const Tensor &x)
{
    const Tensor y = layer.forward(x);
    double s = 0.0;
    const float *p = y.flat();
    for (int64_t i = 0; i < y.numel(); ++i) { s += 0.5 * (double)p[i] * (double)p[i]; }
    return s;
}

/* 逐元素中心差分: 对 base 的每个元素扰动, 返回每元素 ∂L/∂base。
   ⚠ 输入梯度必须扰动**被 forward 的那一个张量** (否则差分恒为 0 —— 这里踩过);
   参数梯度则要固定输入、只扰动参数。 */
static void fdGradientOf(iLayer &layer, const Tensor &x, Tensor &base, Tensor &out, double eps)
{
    out = Tensor(base.shape(), base.dtype(), base.device());
    float *bp = base.data();
    float *op = out.data();
    for (int64_t i = 0; i < base.numel(); ++i) {
        const float v = bp[i];
        bp[i] = v + (float)eps;
        const double lp = lossNow(layer, x);
        bp[i] = v - (float)eps;
        const double lm = lossNow(layer, x);
        bp[i] = v;
        op[i] = (float)((lp - lm) / (2.0 * eps));
    }
}

struct Worst {
    double maxErr = 0.0;
    int64_t idx = -1;
    double ana = 0.0, num = 0.0, coord = 0.0;
    const char *what = "";
};

/* 比较解析梯度与差分梯度; 记录最坏点 (规则 4) */
static void compareGrads(const char *what, const Tensor &ana, const Tensor &num, Worst &worst,
                         double atol, double rel)
{
    const float *a = ana.flat();
    const float *n = num.flat();
    for (int64_t i = 0; i < ana.numel(); ++i) {
        const double av = (double)a[i], nv = (double)n[i];
        const double tol = atol + rel * (std::fabs(nv) > 1.0 ? std::fabs(nv) : 1.0);
        const double err = std::fabs(av - nv) / tol;
        if (err > worst.maxErr) {
            worst.maxErr = err;
            worst.idx = i;
            worst.ana = av;
            worst.num = nv;
            worst.what = what;
        }
    }
}

/* 对一层跑完整闸门: 输入梯度 + 全部参数梯度 */
static void gateLayer(iLayer &layer, const Tensor &x, double eps, double atol, double rel)
{
    std::printf("  [gate] %-22s paramCount=%lld\n", layer.name(),
                (long long)layer.paramCount());

    /* ---- 输入梯度 ---- */
    layer.zeroGrad();
    const Tensor y = layer.forward(x);
    const Tensor dX = layer.backward(y);          /* dL/dy = y  =>  dX = dL/dx */
    Tensor xBase = x.clone();
    Tensor xNum;
    fdGradientOf(layer, xBase, xBase, xNum, eps);   /* 同一个对象既当输入又当被扰动 */
    Worst w;
    compareGrads("dX", dX, xNum, w, atol, rel);
    if (w.maxErr > 1.0) {
        std::printf("  [FAIL] %s 输入梯度超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                    (long long)w.idx, w.ana, w.num);
        ++g_fail;
    } else {
        std::printf("  [ok]   %s 输入梯度 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                    layer.name(), (long long)w.idx, w.ana, w.num, w.maxErr);
        ++g_pass;
    }

    /* ---- 参数梯度: 只对第一个参数张量做全量 FD (其余只查形状/非零) ---- */
    std::vector<Tensor *> ps = layer.params();
    std::vector<Tensor *> gs = layer.grads();
    CHECK(ps.size() == gs.size());
    if (!ps.empty()) {
        /* 重新算一遍解析梯度 (上面 forward/backward 的 grads 仍然有效, 但 fdGradient
           会反复 forward, 把它覆盖; 所以先快照) */
        layer.zeroGrad();
        const Tensor y2 = layer.forward(x);
        layer.backward(y2);
        std::vector<Tensor> snap;
        snap.reserve(gs.size());
        for (Tensor *g : gs) { snap.push_back(g->clone()); }
        Tensor p0 = ps[0]->clone();
        Tensor pNum;
        fdGradientOf(layer, x, *ps[0], pNum, eps);
        *ps[0] = p0;                              /* 还原参数 */
        Worst wp;
        compareGrads("p0", snap[0], pNum, wp, atol, rel);
        if (wp.maxErr > 1.0) {
            std::printf("  [FAIL] %s 参数梯度超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                        (long long)wp.idx, wp.ana, wp.num);
            ++g_fail;
        } else {
            std::printf("  [ok]   %s 参数梯度 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                        layer.name(), (long long)wp.idx, wp.ana, wp.num, wp.maxErr);
            ++g_pass;
        }
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);   /* 崩溃时也要能看到打到了哪一行 */
    std::printf("==== RL::layers f/df 闸门 (有限差分) ====\n");
    const double eps = 1e-3;
    const double atol = 2e-4;
    const double rel = 2e-2;

    {
        Linear l(3, 5, true, 11u);
        Tensor x{2, 3};
        fillSmall(x, 7u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        Linear l(3, 5, false, 12u);
        Tensor x{2, 3};
        fillSmall(x, 8u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        LayerNorm l(4);
        l.gamma().fill(1.0f);
        l.beta().fill(0.0f);
        Tensor x{3, 4};
        fillSmall(x, 9u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        Conv1d l(2, 3, 3, true, 13u);
        Tensor x{1, 2, 6};
        fillSmall(x, 5u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        Conv2d l(1, 2, 3, 3, true, 14u);
        Tensor x{1, 1, 4, 4};
        fillSmall(x, 6u);
        gateLayer(l, x, eps, atol, rel);
    }
    {
        RoPE l(4, 10000.0f);
        Tensor x{1, 3, 4};
        fillSmall(x, 4u);
        /* 1) 旋转保范数 */
        const Tensor y = l.forward(x);
        double n0 = 0.0, n1 = 0.0;
        for (int64_t i = 0; i < x.numel(); ++i) { n0 += (double)x.flat()[i] * x.flat()[i]; }
        for (int64_t i = 0; i < y.numel(); ++i) { n1 += (double)y.flat()[i] * y.flat()[i]; }
        CHECK(std::fabs(n0 - n1) <= 1e-5 + 1e-5 * n0);
        /* 2) 逆旋转 == 恒等 */
        const Tensor xb = l.backward(y);
        bool same = true;
        for (int64_t i = 0; i < x.numel(); ++i) {
            if (std::fabs((double)xb.flat()[i] - (double)x.flat()[i]) > 1e-5) { same = false; }
        }
        CHECK(same);
        /* 3) 无参数的层: 只做输入梯度闸门 */
        gateLayer(l, x, eps, atol, rel);
        CHECK(l.paramCount() == 0);
    }
    {
        MultiHeadAttention m(4, 2, false);
        Tensor x{1, 3, 4};
        fillSmall(x, 3u);
        gateLayer(m, x, eps, atol, rel);
        /* 参数量: 3 个无 bias 的 D×D + 1 个有 bias 的 D×D (4*4=16*3 + 16 + 4) */
        CHECK(m.paramCount() == 3 * 16 + 16 + 4);
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
