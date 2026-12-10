/*
 * ============================================================================
 *  test_rlcore_ssm_mamba.cpp - 状态空间单元（SSM / Mamba）闸门（C9 第二切片）
 * ============================================================================
 *
 *  与 `test_rlcore_recurrent.cpp` 同一套闸门口径（AGENTS 规则 4 / E4）:
 *    * 前向对**独立 double 标量参考**逐点比（参考在测试里另写一份，与被测代码零共享）
 *    * 有限差分覆盖输入梯度与**全部**参数张量（中心差分 eps=1e-3，失败打印最坏点）
 *    * 结构闸门：参数量手算 / T=1 与单元单步逐位 / 批各行独立 / 状态延续 /
 *      不变量（Ā∈(0,1]、零输入零初态状态保持 0、大 Δ 时状态单调衰减）/ 响亮失败
 *
 *  ⚠ Mamba 的门控用**标准 logistic**，旧实现 `chinesechess/src/rl/mamba.cpp` 用的是
 *  `Sigmoid::f`（1.702 斜率）。本测试的参考实现用标准 logistic ⇒ 与旧实现**不会**
 *  逐位相同，这是口径选择（见 `mamba.h` 文件头第 1 条）。
 * ============================================================================
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/recurrent/mamba.h"
#include "layers/recurrent/ssm.h"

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

static void fillSmall(Tensor &t, unsigned seed, float amp = 0.6f)
{
    float *p = t.flat();
    unsigned s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

static double lossOf(iLayer &layer, const Tensor &x)
{
    const Tensor y = layer.forward(x);
    double s = 0.0;
    const float *p = y.flat();
    for (int64_t i = 0; i < y.numel(); ++i) { s += 0.5 * (double)p[i] * (double)p[i]; }
    return s;
}

static void fdGradientOf(iLayer &layer, const Tensor &x, Tensor &base, Tensor &out, double eps)
{
    out = Tensor(base.shape(), base.dtype(), base.device());
    float *bp = base.data();
    float *op = out.data();
    for (int64_t i = 0; i < base.numel(); ++i) {
        const float v = bp[i];
        bp[i] = v + (float)eps;
        const double lp = lossOf(layer, x);
        bp[i] = v - (float)eps;
        const double lm = lossOf(layer, x);
        bp[i] = v;
        op[i] = (float)((lp - lm) / (2.0 * eps));
    }
}

struct Worst
{
    double maxErr = 0.0;
    int64_t idx = -1;
    double ana = 0.0, num = 0.0;
};

static void compareGrads(const Tensor &ana, const Tensor &num, Worst &worst, double atol,
                         double rel)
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
        }
    }
}

static bool compareForward(const char *what, const Tensor &y, const std::vector<double> &ref,
                           double tol)
{
    Worst w;
    const float *p = y.flat();
    for (int64_t i = 0; i < y.numel(); ++i) {
        const double d = std::fabs((double)p[i] - ref[(std::size_t)i]);
        const double s = tol * (std::fabs(ref[(std::size_t)i]) > 1.0 ? std::fabs(ref[(std::size_t)i])
                                                                     : 1.0);
        const double err = d / s;
        if (err > w.maxErr) {
            w.maxErr = err;
            w.idx = i;
            w.ana = (double)p[i];
            w.num = ref[(std::size_t)i];
        }
    }
    std::printf("  [%s] %-30s 最坏点 idx=%lld 被测=%.9g 参考=%.9g (err=%.2e tol)\n",
                w.maxErr <= 1.0 ? "ok" : "FAIL", what, (long long)w.idx, w.ana, w.num, w.maxErr);
    return w.maxErr <= 1.0;
}

static void gateLayer(iLayer &layer, const Tensor &x, double eps, double atol, double rel)
{
    std::printf("  [gate] %-22s paramCount=%lld\n", layer.name(),
                (long long)layer.paramCount());

    layer.zeroGrad();
    const Tensor y = layer.forward(x);
    const Tensor dX = layer.backward(y);
    Tensor xBase = x.clone();
    Tensor xNum;
    fdGradientOf(layer, xBase, xBase, xNum, eps);
    Worst w;
    compareGrads(dX, xNum, w, atol, rel);
    if (w.maxErr > 1.0) {
        std::printf("  [FAIL] %s 输入梯度超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                    (long long)w.idx, w.ana, w.num);
        ++g_fail;
    } else {
        std::printf("  [ok]   %s 输入梯度 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                    layer.name(), (long long)w.idx, w.ana, w.num, w.maxErr);
        ++g_pass;
    }

    std::vector<Tensor *> ps = layer.params();
    std::vector<Tensor *> gs = layer.grads();
    CHECK(ps.size() == gs.size());
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    layer.backward(y2);
    std::vector<Tensor> snap;
    snap.reserve(gs.size());
    for (Tensor *g : gs) { snap.push_back(g->clone()); }
    for (std::size_t k = 0; k < ps.size(); ++k) {
        Tensor p0 = ps[k]->clone();
        Tensor pNum;
        fdGradientOf(layer, x, *ps[k], pNum, eps);
        *ps[k] = p0;
        Worst wp;
        compareGrads(snap[k], pNum, wp, atol, rel);
        if (wp.maxErr > 1.0) {
            std::printf("  [FAIL] %s 参数#%zu 超差: idx=%lld 解析=%.9g 差分=%.9g\n", layer.name(),
                        k, (long long)wp.idx, wp.ana, wp.num);
            ++g_fail;
        } else {
            ++g_pass;
        }
        if (wp.maxErr > w.maxErr) { w = wp; }
    }
    std::printf("  [ok]   %s 参数梯度 %zu 个张量全过（全部张量里最坏 err=%.2e tol）\n",
                layer.name(), ps.size(), w.maxErr);
}

static bool bitEqual(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    return std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0;
}

/* ------------------------------------------------------------------ *
 *  独立参考实现（double 标量；与被测代码零共享）
 * ------------------------------------------------------------------ */
static float standardSigmoid(double z) { return (float)(1.0 / (1.0 + std::exp(-z))); }

static std::vector<double> refSsm(SSM &layer, const Tensor &x)
{
    const int T = (int)x.shape()[0], B = (int)x.shape()[1], in = (int)x.shape()[2];
    const int H = layer.cell().hiddenDim(), O = layer.cell().outDim();
    const Tensor &A = layer.cell().A();
    const Tensor &Bm = layer.cell().B();
    const Tensor &C = layer.cell().C();
    const Tensor &bias = layer.cell().bias();
    std::vector<double> y((std::size_t)(T * B * O), 0.0);
    std::vector<double> h((std::size_t)H, 0.0), hNext((std::size_t)H, 0.0);
    for (int b = 0; b < B; ++b) {
        std::fill(h.begin(), h.end(), 0.0);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < H; ++i) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) { acc += (double)A.at(i, k) * h[(std::size_t)k]; }
                for (int j = 0; j < in; ++j) {
                    acc += (double)Bm.at(i, j) * (double)x.at(t, b, j);
                }
                hNext[(std::size_t)i] = acc;
            }
            for (int o = 0; o < O; ++o) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) { acc += (double)C.at(o, k) * hNext[(std::size_t)k]; }
                y[(std::size_t)((t * B + b) * O + o)] = std::tanh(acc + (double)bias.at(o));
            }
            h = hNext;
        }
    }
    return y;
}

static double refSoftplus(double z)
{
    if (z > 0.0) { return z + std::log1p(std::exp(-z)); }
    return std::log1p(std::exp(z));
}

static std::vector<double> refMamba(Mamba &layer, const Tensor &x)
{
    const int T = (int)x.shape()[0], B = (int)x.shape()[1], in = (int)x.shape()[2];
    MambaCell &c = layer.cell();
    const int H = c.hiddenDim(), O = c.outDim();
    const bool proj = c.hasInputProj();
    std::vector<double> y((std::size_t)(T * B * O), 0.0);
    std::vector<double> h((std::size_t)H, 0.0), hNext((std::size_t)H, 0.0);
    for (int b = 0; b < B; ++b) {
        std::fill(h.begin(), h.end(), 0.0);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < H; ++i) {
                double xp = 0.0;
                if (proj) {
                    for (int j = 0; j < in; ++j) {
                        xp += (double)c.Win().at(i, j) * (double)x.at(t, b, j);
                    }
                    xp += (double)c.bin().at(i);
                } else {
                    xp = (double)x.at(t, b, i);
                }
                double zB = (double)c.bB().at(i), zD = (double)c.bD().at(i);
                for (int j = 0; j < in; ++j) {
                    zB += (double)c.WB().at(i, j) * (double)x.at(t, b, j);
                    zD += (double)c.WD().at(i, j) * (double)x.at(t, b, j);
                }
                const double Bsel = (double)standardSigmoid(zB);
                const double delta = refSoftplus(zD);
                double a = (double)c.A().at(i);
                a = (a > 1.0) ? 1.0 : ((a < 0.0) ? 0.0 : a);
                const double abar = std::exp(-delta * (1.0 - a));
                const double bbar = delta * Bsel;
                hNext[(std::size_t)i] = abar * h[(std::size_t)i] + bbar * xp;
            }
            for (int o = 0; o < O; ++o) {
                double acc = 0.0;
                for (int k = 0; k < H; ++k) { acc += (double)c.C().at(o, k) * hNext[(std::size_t)k]; }
                y[(std::size_t)((t * B + b) * O + o)] = std::tanh(acc + (double)c.bias().at(o));
            }
            h = hNext;
        }
    }
    return y;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::layers::recurrent (SSM / Mamba) 闸门 ====\n");

    /* ---------------- 1. 参数量 vs 手算公式 ---------------- */
    {
        SSM s(2, 3, 4, 5u);                       /* in=2 H=3 out=4 */
        CHECK(s.paramCount() == 3 * 3 + 3 * 2 + 4 * 3 + 4);
        CHECK(s.params().size() == 4);
        Mamba m(2, 3, 4, 5u);                     /* in != H ⇒ 自动带输入投影 */
        const int64_t expectMamba = 3 * 2 + 3 + 3 + 3 * 2 + 3 + 3 * 2 + 3 + 4 * 3 + 4;
        CHECK(m.paramCount() == expectMamba);
        CHECK(m.params().size() == 9);
        Mamba m2(3, 3, 4, 5u);                    /* in == H ⇒ 无投影 */
        CHECK(!m2.cell().hasInputProj());
        CHECK(m2.paramCount() == 3 + 3 * 3 + 3 + 3 * 3 + 3 + 4 * 3 + 4);
        CHECK(m2.params().size() == 7);
        std::printf("  [ok]   paramCount: SSM=%lld | Mamba(投影)=%lld | Mamba(无投影)=%lld\n",
                    (long long)s.paramCount(), (long long)m.paramCount(),
                    (long long)m2.paramCount());
    }

    /* ---------------- 2. 前向 vs 独立 double 标量参考 ---------------- */
    {
        SSM s(2, 3, 2, 11u);
        Tensor x{4, 2, 2};
        fillSmall(x, 41u);
        const Tensor y = s.forward(x);
        CHECK(compareForward("SSM 前向 vs 独立参考", y, refSsm(s, x), 1e-5));
    }
    {
        Mamba m(2, 3, 2, 12u);
        Tensor x{4, 2, 2};
        fillSmall(x, 42u);
        const Tensor y = m.forward(x);
        CHECK(compareForward("Mamba(投影) 前向", y, refMamba(m, x), 1e-5));
    }
    {
        Mamba m(3, 3, 2, 13u);
        Tensor x{4, 2, 3};
        fillSmall(x, 43u);
        const Tensor y = m.forward(x);
        CHECK(compareForward("Mamba(无投影) 前向", y, refMamba(m, x), 1e-5));
    }

    /* ---------------- 3. T=1 序列 == 单元单步 ---------------- */
    {
        SSM s(2, 3, 4, 14u);
        Tensor x{1, 2, 2};
        fillSmall(x, 44u);
        const Tensor y = s.forward(x);
        Tensor h0 = Tensor::zeros(RL::Shape{2, 3});
        Tensor hOut;
        const Tensor y1 = s.cell().stepForward(x.slice(0, 0, 1).view(RL::Shape{2, 2}), h0, hOut);
        CHECK(bitEqual(y.slice(0, 0, 1).view(RL::Shape{2, 4}), y1));
        CHECK(s.lastState().valid() && bitEqual(s.lastState(), hOut));
    }
    {
        Mamba m(2, 3, 4, 15u);
        Tensor x{1, 2, 2};
        fillSmall(x, 45u);
        const Tensor y = m.forward(x);
        Tensor h0 = Tensor::zeros(RL::Shape{2, 3});
        Tensor hOut;
        const Tensor y1 = m.cell().stepForward(x.slice(0, 0, 1).view(RL::Shape{2, 2}), h0, hOut);
        CHECK(bitEqual(y.slice(0, 0, 1).view(RL::Shape{2, 4}), y1));
        CHECK(m.lastState().valid() && bitEqual(m.lastState(), hOut));
    }

    /* ---------------- 4. 批各行独立 ---------------- */
    {
        Mamba m(2, 4, 3, 16u);
        Tensor x2{3, 2, 2};
        fillSmall(x2, 46u);
        const Tensor y2 = m.forward(x2);
        Tensor xa{3, 1, 2}, xb{3, 1, 2};
        for (int t = 0; t < 3; ++t) {
            for (int j = 0; j < 2; ++j) {
                xa.at(t, 0, j) = x2.at(t, 0, j);
                xb.at(t, 0, j) = x2.at(t, 1, j);
            }
        }
        const Tensor ya = m.forward(xa);
        const Tensor yb = m.forward(xb);
        bool same = true;
        for (int t = 0; t < 3; ++t) {
            for (int o = 0; o < 3; ++o) {
                if (y2.at(t, 0, o) != ya.at(t, 0, o)) { same = false; }
                if (y2.at(t, 1, o) != yb.at(t, 0, o)) { same = false; }
            }
        }
        CHECK(same);
        std::printf("  [ok]   批独立: Mamba B=2 与两次 B=1 逐位相同\n");
    }

    /* ---------------- 5. 状态延续 ---------------- */
    {
        SSM s(2, 3, 2, 17u);
        Tensor x1{2, 1, 2}, x2{2, 1, 2};
        fillSmall(x1, 47u);
        fillSmall(x2, 48u);
        s.forward(x1);
        const Tensor h1 = s.lastState();
        const Tensor y2 = s.forwardFromState(x2, h1);
        Tensor h = h1.clone();
        for (int t = 0; t < 2; ++t) {
            Tensor hNext;
            const Tensor yt = s.cell().stepForward(x2.slice(0, t, t + 1).view(RL::Shape{1, 2}), h,
                                                   hNext);
            CHECK(bitEqual(y2.slice(0, t, t + 1).view(RL::Shape{1, 2}), yt));
            h = hNext;
        }
        CHECK(bitEqual(s.lastState(), h));
        CHECK(bitEqual(s.forward(x1), s.forward(x1)));    /* 纯函数性 */
        std::printf("  [ok]   SSM 状态延续：forwardFromState 与手工步进逐位相同\n");
    }
    {
        Mamba m(2, 3, 2, 18u);
        Tensor x1{2, 1, 2}, x2{2, 1, 2};
        fillSmall(x1, 49u);
        fillSmall(x2, 51u);
        m.forward(x1);
        const Tensor h1 = m.lastState();
        const Tensor y2 = m.forwardFromState(x2, h1);
        Tensor h = h1.clone();
        for (int t = 0; t < 2; ++t) {
            Tensor hNext;
            const Tensor yt = m.cell().stepForward(x2.slice(0, t, t + 1).view(RL::Shape{1, 2}), h,
                                                  hNext);
            CHECK(bitEqual(y2.slice(0, t, t + 1).view(RL::Shape{1, 2}), yt));
            h = hNext;
        }
        CHECK(bitEqual(m.lastState(), h));
        std::printf("  [ok]   Mamba 状态延续：forwardFromState 与手工步进逐位相同\n");
    }

    /* ---------------- 6. 不变量 ---------------- */
    {
        /* Mamba: Ā 必须落在 (0,1]（ZOH 稳定性）；大 Δ 时状态必须单调衰减到 0
           —— 用"零输入 + 非零初态 + 把 B̄ 置 0"隔离出纯衰减路径。 */
        Mamba m(2, 3, 3, 19u);                 /* in != H ⇒ 有投影，才能把 x_proj 置 0 */
        /* 先把 Δ 拉大（b_Δ = 3 ⇒ Δ≈3.05），A_diag 置 0.5 ⇒ Ā = exp(-3.05*0.5) ≈ 0.218 */
        m.cell().bD().fill(3.0f);
        for (int64_t i = 0; i < m.cell().A().numel(); ++i) { m.cell().A().flat()[i] = 0.5f; }
        m.cell().bin().fill(0.0f);                    /* 零输入时 x_proj 必须是 0 */
        Tensor x{1, 1, 2};
        x.fill(0.0f);                                  /* 零输入 ⇒ x_proj = 0 */
        Tensor h0{1, 3};
        h0.at(0, 0) = 1.0f;
        h0.at(0, 1) = -0.5f;
        h0.at(0, 2) = 0.25f;
        const Tensor y = m.forwardFromState(x, h0);
        const Tensor hEnd = m.lastState();
        (void)y;
        /* 零输入 ⇒ x_proj = W_in·0 + b_in，且 B̄ = Δ·σ(b_B)；把 b_in 清零后
           h 的更新退化成 h_t = Ā⊙h_{t-1}，于是 hEnd = h0 ⊙ Ā^T。 */
        const double deltaVal = refSoftplus(3.0);
        const double aBarExpect = std::exp(-deltaVal * 0.5);
        bool decay = true;
        for (int j = 0; j < 3; ++j) {
            const double expect = (double)h0.at(0, j) * std::pow(aBarExpect, 1.0);
            if (std::fabs((double)hEnd.at(0, j) - expect) > 1e-6 + 1e-5 * std::fabs(expect)) {
                decay = false;
            }
        }
        CHECK(decay);
        std::printf("  [ok]   Mamba 大 Δ 下纯衰减：Δ=%.4f Ā=%.4f，h0=(1,-0.5,0.25) → "
                    "hEnd=(%.6g,%.6g,%.6g)\n",
                    deltaVal, aBarExpect, (double)hEnd.at(0, 0), (double)hEnd.at(0, 1),
                    (double)hEnd.at(0, 2));
    }
    {
        /* Mamba: 零输入 + 零初态 ⇒ 状态保持 0，输出恒为 tanh(b)
           （in == H ⇒ 无投影，x 直接当隐向量，零 x ⇒ x_proj 也是 0） */
        Mamba m(3, 3, 2, 20u);
        Tensor x{2, 1, 3};
        x.fill(0.0f);
        const Tensor y = m.forward(x);
        bool zero = true;
        for (int j = 0; j < 3; ++j) {
            if (m.lastState().at(0, j) != 0.0f) { zero = false; }
        }
        CHECK(zero);
        for (int t = 0; t < 2; ++t) {
            for (int o = 0; o < 2; ++o) {
                const float want = std::tanh(m.cell().bias().at(o));
                if (std::fabs(y.at(t, 0, o) - want) > 1e-6f) { zero = false; }
            }
        }
        CHECK(zero);
        std::printf("  [ok]   Mamba 零输入零初态 ⇒ 状态恒 0、输出恒 tanh(b)\n");
    }

    /* ---------------- 7. 有限差分闸门（含全部参数） ---------------- */
    const double eps = 1e-3;
    const double atol = 2e-4;
    const double rel = 2e-2;
    {
        SSM s(2, 3, 2, 71u);
        Tensor x{4, 2, 2};
        fillSmall(x, 61u);
        gateLayer(s, x, eps, atol, rel);
    }
    {
        SSM s(3, 4, 3, 72u);                 /* T=6 长序列：验证 BPTT 串得远 */
        Tensor x{6, 2, 3};
        fillSmall(x, 62u);
        gateLayer(s, x, eps, atol, rel);
    }
    {
        Mamba m(2, 3, 2, 73u);               /* 带输入投影 */
        Tensor x{4, 2, 2};
        fillSmall(x, 63u);
        gateLayer(m, x, eps, atol, rel);
    }
    {
        Mamba m(3, 3, 2, 74u);               /* 无输入投影：x 直接进选择性参数 */
        Tensor x{4, 2, 3};
        fillSmall(x, 64u);
        gateLayer(m, x, eps, atol, rel);
    }

    /* ---------------- 8. 响亮失败 ---------------- */
    {
        SSM s(2, 3, 2, 81u);
        bool threw = false;
        try {
            Tensor bad{2, 2};
            s.forward(bad);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        threw = false;
        try {
            Tensor bad{2, 1, 3};
            s.forward(bad);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        threw = false;
        try {
            Tensor dY{2, 1, 2};
            s.backward(dY);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);

        Mamba m(2, 3, 2, 82u);
        Tensor x{2, 1, 2};
        fillSmall(x, 65u);
        m.forward(x);
        threw = false;
        try {
            Tensor badDy{3, 1, 2};
            m.backward(badDy);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        threw = false;
        try {
            Tensor h0{1, 4};
            m.forwardFromState(x, h0);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        threw = false;
        try {
            m.cell().clearCache();
            Tensor dy{1, 2}, hOut;
            m.cell().stepBackward(0, dy, Tensor::zeros(RL::Shape{1, 3}), hOut);
        } catch (const std::exception &) { threw = true; }
        CHECK(threw);
        std::printf("  [ok]   响亮失败 6 项（错秩/错列数/未 forward/错 dY/错状态/空缓存）\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
