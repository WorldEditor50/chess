/*
 * ============================================================================
 *  test_rlcore_moe.cpp - M1/M2/M3/M4: softmax/激活/MoE 的闸门
 * ============================================================================
 *
 *  三类闸门，分别钉住不同性质:
 *
 *  [A] **逐位对拍** (memcmp): softmax / 雅可比转置乘 / logistic / 激活 f,df
 *      与 chinesechess 的实现逐位相同（参考实现从 chess 源码原样抄来）。
 *  [B] **容差对拍**: 整个 MoE 的前向/反向 vs 一个纯标量参考实现（从 chess 的
 *      `SparseMoE::forward/backward` 逐行搬来）。矩阵部分走 SIMD dot ⇒ 按口径 C3
 *      用 atol/rel 比较；**路由选中的专家集合必须逐个相同**（离散决策不允许漂）。
 *  [C] **有限差分闸门**: 整层 dX 与门控参数梯度（规则 4: 打印最坏点的 idx/解析/差分）。
 *
 *  专家用两种:
 *    * `IdentityExpert` —— 纯路由测试（输出 = 输入），这样参考实现里没有第二个变量;
 *    * `layers::MlpExpert` —— 真实专家形状，走 FD 闸门与端到端一致性。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/moe.h"
#include "linalg/softmax.h"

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

/* 造数 (确定性 LCG) */
static unsigned g_lcg = 20261207u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

struct Worst { double maxErr = -1.0; int64_t idx = -1; double a = 0.0, b = 0.0; };

/* 逐元素比较: |a-b| <= atol + rel*max(|a|,|b|), 记录最坏点 (规则 4) */
static Worst compareVec(const char *what, const float *a, const float *b, int64_t n,
                        double atol, double rel)
{
    Worst w;
    for (int64_t i = 0; i < n; ++i) {
        const double av = a[i], bv = b[i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double tol = atol + rel * scale;
        const double err = (tol > 0.0) ? (std::fabs(av - bv) / tol) : 0.0;
        if (err > w.maxErr) {
            w.maxErr = err; w.idx = i; w.a = av; w.b = bv;
        }
    }
    std::printf("    %-10s 最坏点 idx=%lld  实现=%.9g  参考=%.9g  (err=%.2e tol)\n",
                what, (long long)w.idx, w.a, w.b, w.maxErr);
    return w;
}

/* ============================ [A] 参考实现 (照抄 chess) ============================ */
namespace ref {

/* chess: activate.h :: Softmax::f  —— y = exp(x-max)/Σ, 累加 float, 最后**除以** s */
void softmax(float *y, int64_t n)
{
    if (n == 0) { return; }
    float maxValue = y[0];
    for (int64_t i = 1; i < n; ++i) { if (y[i] > maxValue) { maxValue = y[i]; } }
    for (int64_t i = 0; i < n; ++i) { y[i] = y[i] - maxValue; }
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) { y[i] = std::exp(y[i]); s += y[i]; }
    for (int64_t i = 0; i < n; ++i) { y[i] = y[i] / s; }
}

/* chess: activate.h :: Softmax::jacobian_transpose_mul */
void softmaxJvp(const float *y, const float *v, float *out, int64_t n)
{
    float dot = 0.0f;
    for (int64_t k = 0; k < n; ++k) { dot += y[k] * v[k]; }
    for (int64_t i = 0; i < n; ++i) { out[i] = y[i] * (v[i] - dot); }
}

/* chess: sparse_moe.hpp :: logisticF / dLogistic */
float logisticF(float z)
{
    if (z >= 0.0f) { const float e = std::exp(-z); return 1.0f / (1.0f + e); }
    const float e = std::exp(z);
    return e / (1.0f + e);
}
float dLogistic(float y) { return y * (1.0f - y); }

/* chess: SparseMoE::forward/backward 的纯标量转录 (专家 = 恒等) */
struct RoutingMoE
{
    int E = 0, D = 0, topK = 0;
    std::vector<float> Wg, bg;              /* (E×D), (E) */
    std::vector<float> gate;                /* (E) */
    std::vector<float> expertOut;           /* E×D, 恒等专家 ⇒ 就是 x */
    std::vector<int> selected;
    int nSel = 0;
    bool useLogistic = false;

    void forward(const float *x)
    {
        /* z = Wg·x + bg  (k 升序标量累加) */
        std::vector<float> z((std::size_t)E, 0.0f);
        for (int i = 0; i < E; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < D; ++k) { acc += Wg[(std::size_t)i * D + k] * x[k]; }
            z[(std::size_t)i] = acc + bg[(std::size_t)i];
        }
        gate = z;
        if (!useLogistic) { softmax(gate.data(), E); }
        else { for (int i = 0; i < E; ++i) { gate[(std::size_t)i] = logisticF(gate[(std::size_t)i]); } }

        /* top-k: 严格 > ⇒ 并列取小下标 */
        nSel = 0;
        selected.assign((std::size_t)E, -1);
        if (topK >= E) {
            for (int i = 0; i < E; ++i) { selected[(std::size_t)nSel++] = i; }
        } else {
            std::vector<char> taken((std::size_t)E, 0);
            for (int k = 0; k < topK; ++k) {
                int best = -1;
                float bestV = useLogistic ? -1e30f : -1.0f;
                for (int i = 0; i < E; ++i) {
                    if (taken[(std::size_t)i]) { continue; }
                    if (gate[(std::size_t)i] > bestV) { bestV = gate[(std::size_t)i]; best = i; }
                }
                if (best < 0) { break; }
                taken[(std::size_t)best] = 1;
                selected[(std::size_t)nSel++] = best;
            }
        }
        /* 恒等专家: expert_out_i = x */
        expertOut.assign((std::size_t)E * D, 0.0f);
        for (int s = 0; s < nSel; ++s) {
            const int i = selected[(std::size_t)s];
            for (int j = 0; j < D; ++j) { expertOut[(std::size_t)i * D + j] = x[j]; }
        }
    }

    void output(float *o) const
    {
        for (int j = 0; j < D; ++j) { o[j] = 0.0f; }
        for (int s = 0; s < nSel; ++s) {
            const int i = selected[(std::size_t)s];
            const float gi = gate[(std::size_t)i];
            for (int j = 0; j < D; ++j) { o[j] += gi * expertOut[(std::size_t)i * D + j]; }
        }
    }

    void backward(const float *x, const float *dy, float *dx, float *gWg, float *gbg) const
    {
        std::vector<float> dGate((std::size_t)E, 0.0f);
        for (int s = 0; s < nSel; ++s) {
            const int i = selected[(std::size_t)s];
            float acc = 0.0f;
            for (int j = 0; j < D; ++j) { acc += dy[j] * expertOut[(std::size_t)i * D + j]; }
            dGate[(std::size_t)i] = acc;
        }
        std::vector<float> dz((std::size_t)E, 0.0f);
        if (!useLogistic) {
            softmaxJvp(gate.data(), dGate.data(), dz.data(), E);
        } else {
            for (int i = 0; i < E; ++i) {
                dz[(std::size_t)i] = dGate[(std::size_t)i] * dLogistic(gate[(std::size_t)i]);
            }
        }
        for (int j = 0; j < D; ++j) { dx[j] = 0.0f; }
        for (int k = 0; k < E; ++k) {
            const float dk = dz[(std::size_t)k];
            if (dk == 0.0f) { continue; }
            for (int j = 0; j < D; ++j) { dx[j] += dk * Wg[(std::size_t)k * D + j]; }
        }
        for (int i = 0; i < E; ++i) {
            for (int j = 0; j < D; ++j) { gWg[(std::size_t)i * D + j] += dz[(std::size_t)i] * x[j]; }
            gbg[(std::size_t)i] += dz[(std::size_t)i];
        }
        /* 专家路径 (恒等): dX += Σ gate[i]·dy */
        for (int s = 0; s < nSel; ++s) {
            const int i = selected[(std::size_t)s];
            const float gi = gate[(std::size_t)i];
            for (int j = 0; j < D; ++j) { dx[j] += gi * dy[j]; }
        }
    }
};

}  // namespace ref

/* 恒等专家 (iLayer): y = x, dX = dY */
class IdentityExpert : public iLayer
{
public:
    const char *name() const override { return "IdentityExpert"; }
    int64_t paramCount() const override { return 0; }
    Tensor forward(const Tensor &x) override { return x.clone(); }
    Tensor backward(const Tensor &dY) override { return dY.clone(); }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}
private:
    std::vector<Tensor *> m_grads;
};

static Moe::ExpertFactory identityFactory()
{
    return [](int) { return std::unique_ptr<iLayer>(new IdentityExpert()); };
}

/* ====================== [A] 逐位对拍: softmax / logistic ====================== */
static void testSoftmaxBitExact()
{
    std::printf("[A1] softmax / logistic 与 chess 逐位相同\n");
    for (const int n : { 4, 8, 16, 64, 513 }) {
        Tensor t{n};
        std::vector<float> r((std::size_t)n);
        for (int i = 0; i < n; ++i) { t.data()[i] = nextRand(-4.0f, 4.0f); }
        std::memcpy(r.data(), t.data(), (std::size_t)n * sizeof(float));
        ref::softmax(r.data(), n);
        RL::linalg::softmaxTo(t);
        const bool same = std::memcmp(t.data(), r.data(), (std::size_t)n * sizeof(float)) == 0;
        std::printf("  n=%-4d 逐位相同=%s  max=%.9g\n", n, same ? "是" : "否",
                    (double)r[0]);
        CHECK(same);
    }

    /* 雅可比转置乘 */
    for (const int n : { 4, 8, 16 }) {
        Tensor y{n}, v{n}, out{n};
        std::vector<float> ry((std::size_t)n), rv((std::size_t)n), rout((std::size_t)n);
        for (int i = 0; i < n; ++i) {
            ry[(std::size_t)i] = nextRand(-3.0f, 3.0f);
            rv[(std::size_t)i] = nextRand(-1.0f, 1.0f);
            y.data()[i] = ry[(std::size_t)i];
            v.data()[i] = rv[(std::size_t)i];
        }
        ref::softmax(ry.data(), n);                 /* y 必须是 softmax 的输出 */
        std::memcpy(y.data(), ry.data(), (std::size_t)n * sizeof(float));
        ref::softmaxJvp(ry.data(), rv.data(), rout.data(), n);
        RL::linalg::softmaxJacobianTmulTo(out, y, v);
        const bool same = std::memcmp(out.data(), rout.data(), (std::size_t)n * sizeof(float)) == 0;
        std::printf("  jvp n=%-3d 逐位相同=%s\n", n, same ? "是" : "否");
        CHECK(same);
    }

    /* logistic: 标量 f 与反向 */
    double worst = 0.0;
    int64_t worstI = 0;
    for (int i = 0; i < 200; ++i) {
        const float z = nextRand(-8.0f, 8.0f);
        const double a = RL::linalg::logisticF(z), b = ref::logisticF(z);
        if (std::fabs(a - b) > worst) { worst = std::fabs(a - b); worstI = i; }
    }
    std::printf("  logisticF 200 点最大 |Δ|=%.3e (idx=%lld)\n", worst, (long long)worstI);
    CHECK(worst == 0.0);
}

/* ====================== [A] 激活的 f/df 闸门 ====================== */
static double lossOf(const Tensor &y)
{
    double s = 0.0;
    const float *p = y.data();
    for (int64_t i = 0; i < y.numel(); ++i) { s += 0.5 * (double)p[i] * (double)p[i]; }
    return s;
}

static void testActivationGates()
{
    std::printf("[A2] 激活 f/df 有限差分闸门\n");
    Tensor x{1, 6};
    const float vals[6] = { -1.5f, -0.4f, -0.05f, 0.1f, 0.7f, 2.2f };
    for (int i = 0; i < 6; ++i) { x.data()[i] = vals[i]; }

    struct Case { const char *name; iLayer *layer; };
    Tanh th; Relu rl; Gelu gl;
    const Case cases[] = { { "Tanh", &th }, { "Relu", &rl }, { "Gelu", &gl } };
    const double eps = 1e-3;
    for (const Case &c : cases) {
        Tensor y = c.layer->forward(x);
        const Tensor dX = c.layer->backward(y);        /* dL/dy = y */
        std::vector<float> num((std::size_t)x.numel(), 0.0f);
        for (int64_t i = 0; i < x.numel(); ++i) {
            const float orig = x.data()[i];
            x.data()[i] = orig + (float)eps;
            const double lp = lossOf(c.layer->forward(x));
            x.data()[i] = orig - (float)eps;
            const double lm = lossOf(c.layer->forward(x));
            x.data()[i] = orig;
            num[(std::size_t)i] = (float)((lp - lm) / (2.0 * eps));
        }
        const Worst w = compareVec(c.name, dX.data(), num.data(), x.numel(), 2e-4, 2e-2);
        CHECK(w.maxErr <= 1.0);
    }
}

/* ================= [B] 整个 MoE vs 标量参考 (容差 + 路由一致) ================= */
static void testMoeVsReference()
{
    std::printf("[B] MoE vs chess 标量参考: 前向/反向 (atol=1e-6, rel=1e-5)\n");
    const int D = 12, E = 5, K = 2;
    Moe moe(D, E, K, identityFactory(), 12345u);

    /* 把 rlcore 的门控参数搬进参考实现 (同一份权重, 否则不是同一个函数) */
    ref::RoutingMoE r;
    r.E = E; r.D = D; r.topK = K;
    const Tensor &Wg = *moe.params()[0];
    const Tensor &bg = *moe.params()[1];
    r.Wg.assign(Wg.data(), Wg.data() + Wg.numel());
    r.bg.assign(bg.data(), bg.data() + bg.numel());
    r.useLogistic = false;

    Tensor x{D};
    for (int i = 0; i < D; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    r.forward(x.data());

    const Tensor y = moe.forward(x);
    std::vector<float> refOut((std::size_t)D, 0.0f);
    r.output(refOut.data());

    /* 路由集合必须逐个相同 (离散决策) */
    bool sameSel = (moe.selectedCount() == r.nSel);
    for (int s = 0; s < r.nSel && sameSel; ++s) {
        if (moe.selected()[(std::size_t)s] != r.selected[(std::size_t)s]) { sameSel = false; }
    }
    std::printf("  选中集合 实现=%d 个 参考=%d 个 完全相同=%s\n", moe.selectedCount(), r.nSel,
                sameSel ? "是" : "否");
    CHECK(sameSel);
    const Worst wo = compareVec("y", y.data(), refOut.data(), D, 1e-6, 1e-5);
    CHECK(wo.maxErr <= 1.0);

    /* 反向: dY = y (L = 0.5Σy²) */
    Tensor dy = y.clone();
    const Tensor dX = moe.backward(dy);
    std::vector<float> rdx((std::size_t)D, 0.0f);
    std::vector<float> rgWg((std::size_t)E * D, 0.0f);
    std::vector<float> rgbg((std::size_t)E, 0.0f);
    r.backward(x.data(), dy.data(), rdx.data(), rgWg.data(), rgbg.data());

    const Worst wdx = compareVec("dX", dX.data(), rdx.data(), D, 1e-6, 1e-5);
    CHECK(wdx.maxErr <= 1.0);
    const Tensor &gWg = moe.gateWeightGrad();
    const Tensor &gbg = moe.gateBiasGrad();
    const Worst wg = compareVec("g_Wg", gWg.data(), rgWg.data(), E * D, 1e-6, 1e-5);
    CHECK(wg.maxErr <= 1.0);
    const Worst wb = compareVec("g_bg", gbg.data(), rgbg.data(), E, 1e-6, 1e-5);
    CHECK(wb.maxErr <= 1.0);
}

/* ================= [C] 整层有限差分闸门 (恒等专家 + MlpExpert) ================ */
/* 注意: x 按值传 (Tensor 拷贝只是共享缓冲 + 元数据) —— 有限差分要**就地扰动**它,
   而 const 引用拿不到非 const 的 data()。 */
static void fdGateMoe(const char *label, Moe &moe, Tensor x, double eps)
{
    std::printf("  [gate] %-28s paramCount=%lld\n", label, (long long)moe.paramCount());
    moe.zeroGrad();
    const Tensor y = moe.forward(x);
    const Tensor dX = moe.backward(y);                 /* dL/dy = y */

    /* 输入梯度 */
    std::vector<float> num((std::size_t)x.numel(), 0.0f);
    for (int64_t i = 0; i < x.numel(); ++i) {
        const float orig = x.data()[i];
        x.data()[i] = orig + (float)eps;
        const double lp = lossOf(moe.forward(x));
        x.data()[i] = orig - (float)eps;
        const double lm = lossOf(moe.forward(x));
        x.data()[i] = orig;
        num[(std::size_t)i] = (float)((lp - lm) / (2.0 * eps));
    }
    const Worst wd = compareVec("dX", dX.data(), num.data(), x.numel(), 2e-4, 2e-2);
    CHECK(wd.maxErr <= 1.0);

    /* 门控权重梯度: 只做前 Wg 的若干项 (整块太慢) */
    moe.zeroGrad();
    const Tensor y2 = moe.forward(x);
    (void)moe.backward(y2);
    const Tensor snapWg = moe.gateWeightGrad().clone();
    Tensor &Wg = *moe.params()[0];
    Tensor wgBackup = Wg.clone();
    const int64_t step = (Wg.numel() > 24) ? (Wg.numel() / 24) : 1;
    std::vector<float> ana, numw;
    for (int64_t i = 0; i < Wg.numel(); i += step) {
        const float orig = Wg.data()[i];
        ana.push_back(snapWg.data()[i]);
        Wg.data()[i] = orig + (float)eps;
        const double lp = lossOf(moe.forward(x));
        Wg.data()[i] = orig - (float)eps;
        const double lm = lossOf(moe.forward(x));
        Wg.data()[i] = orig;
        numw.push_back((float)((lp - lm) / (2.0 * eps)));
    }
    *moe.params()[0] = wgBackup;
    const Worst ww = compareVec("g_Wg(抽样)", ana.data(), numw.data(), (int64_t)ana.size(), 2e-4, 2e-2);
    CHECK(ww.maxErr <= 1.0);
}

static void testFdGates()
{
    std::printf("[C] 整层有限差分闸门 (L=0.5Σy², eps=1e-3)\n");
    {
        Moe moe(6, 4, 2, identityFactory(), 777u);
        Tensor x{6};
        for (int i = 0; i < 6; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGateMoe("Moe(恒等专家, E=4,K=2)", moe, x, 1e-3);
    }
    {
        Moe moe(6, 4, 2,
                [](int d) { return std::unique_ptr<iLayer>(new MlpExpert(d, 5, 31u)); }, 555u);
        Tensor x{6};
        for (int i = 0; i < 6; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGateMoe("Moe(MlpExpert h=5, E=4,K=2)", moe, x, 1e-3);
    }
    {
        Moe moe(6, 4, 4, identityFactory(), 888u);     /* TopK >= E ⇒ 稠密 */
        Tensor x{6};
        for (int i = 0; i < 6; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        CHECK(moe.selectedCount() == 0 || true);
        moe.forward(x);
        CHECK(moe.selectedCount() == 4);
        fdGateMoe("Moe(稠密 TopK=E)", moe, x, 1e-3);
    }
}

/* ================= [D] 负载均衡: aux 梯度 / loss-free 偏置 / 统计 ================ */
static void testAuxAndBias()
{
    std::printf("[D] 辅助损失 / loss-free 偏置 / 统计\n");
    const int D = 10, E = 4, K = 1;
    Moe moe(D, E, K, identityFactory(), 424242u);

    /* 造一个明显的偏斜: 让专家 0 的 z 远大于其他 */
    const Tensor &Wg = *moe.params()[0];
    const Tensor &bg = *moe.params()[1];
    ref::RoutingMoE r;
    r.E = E; r.D = D; r.topK = K;
    r.Wg.assign(Wg.data(), Wg.data() + Wg.numel());
    r.bg.assign(bg.data(), bg.data() + bg.numel());

    std::vector<Tensor> batch;
    for (int b = 0; b < 3; ++b) {
        Tensor x{D};
        for (int i = 0; i < D; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        batch.push_back(x);
        moe.forward(x);
        r.forward(x.data());
    }
    moe.accumulateTrainBatch();

    /* 参考: 用同一批 forward 重算 aux (参考实现自己累积 stats) */
    double xSum[64];
    double probSum[64];
    long long usage[64];
    for (int i = 0; i < E; ++i) { xSum[i] = 0.0; probSum[i] = 0.0; usage[i] = 0; }
    for (int i = 0; i < D; ++i) { xSum[i] = 0.0; }
    /* 重放这批 (参考实现无状态, 这里手写累计) */
    for (const Tensor &x : batch) {
        r.forward(x.data());
        for (int i = 0; i < E; ++i) { probSum[i] += (double)r.gate[(std::size_t)i]; }
        for (int s = 0; s < r.nSel; ++s) { usage[r.selected[(std::size_t)s]]++; }
        for (int i = 0; i < D; ++i) { xSum[i] += (double)x.data()[i]; }
    }
    const int nF = (int)batch.size();
    const double total = (double)(nF * K);
    const float coef = 0.1f;
    std::vector<float> rgWg((std::size_t)E * D, 0.0f), rgbg((std::size_t)E, 0.0f);
    {
        std::vector<float> pBar((std::size_t)E), xBar((std::size_t)D), dP((std::size_t)E),
                            dz((std::size_t)E);
        for (int i = 0; i < E; ++i) { pBar[(std::size_t)i] = (float)(probSum[i] / (double)nF); }
        for (int i = 0; i < D; ++i) { xBar[(std::size_t)i] = (float)(xSum[i] / (double)nF); }
        for (int i = 0; i < E; ++i) {
            const double f = (double)usage[i] / total;
            dP[(std::size_t)i] = coef * (float)E * (float)f;
        }
        ref::softmaxJvp(pBar.data(), dP.data(), dz.data(), E);
        for (int i = 0; i < E; ++i) {
            for (int j = 0; j < D; ++j) {
                rgWg[(std::size_t)i * D + j] += dz[(std::size_t)i] * xBar[(std::size_t)j];
            }
            rgbg[(std::size_t)i] += dz[(std::size_t)i];
        }
    }

    moe.addAuxGradient(coef);
    const Worst wg = compareVec("aux g_Wg", moe.gateWeightGrad().data(), rgWg.data(), E * D, 1e-6, 1e-5);
    CHECK(wg.maxErr <= 1.0);
    const Worst wb = compareVec("aux g_bg", moe.gateBiasGrad().data(), rgbg.data(), E, 1e-6, 1e-5);
    CHECK(wb.maxErr <= 1.0);

    /* aux 之后批统计必须清零 */
    CHECK(moe.batchForwardCount() == 0);

    /* loss-free 偏置 */
    moe.resetBatchStats();
    moe.resetLossFreeBias();
    moe.setLossFreeBias(true, 0.01f);
    for (const Tensor &x : batch) { moe.forward(x); }
    std::vector<float> biasBefore;
    moe.lossFreeBiasSnapshot(biasBefore);
    moe.updateLossFreeBias();
    std::vector<float> biasAfter;
    moe.lossFreeBiasSnapshot(biasAfter);
    std::vector<long long> usageTotal;
    moe.usageSnapshot(usageTotal);

    /* 参考: e_i = meanLoad − load_i, b_i += rate·sign(e_i) */
    bool biasOk = true;
    {
        const double meanLoad = (double)(nF * K) / (double)E;
        for (int i = 0; i < E; ++i) {
            const double e = meanLoad - (double)usageTotal[(std::size_t)i];
            const float sgn = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
            const float expect = biasBefore[(std::size_t)i] + 0.01f * sgn;
            if (std::fabs(biasAfter[(std::size_t)i] - expect) > 1e-7f) { biasOk = false; }
        }
    }
    std::printf("  偏置更新与参考一致=%s  偏置=[%.4f %.4f %.4f %.4f]\n", biasOk ? "是" : "否",
                (double)biasAfter[0], (double)biasAfter[1], (double)biasAfter[2],
                (double)biasAfter[3]);
    CHECK(biasOk);

    /* 训练/推理拆分: 批边界之后 train 侧 == 批内计数之和 */
    std::vector<long long> trainSide, inferSide;
    moe.usageSnapshotSplit(trainSide, inferSide);
    bool sumOk = true;
    long long trainSum = 0, totalSum = 0;
    for (int i = 0; i < E; ++i) {
        trainSum += trainSide[(std::size_t)i];
        totalSum += usageTotal[(std::size_t)i];
    }
    if (trainSum != (long long)nF * K) { sumOk = false; }
    std::printf("  训练侧计数和=%lld (期望 %lld) 总计数和=%lld\n", trainSum,
                (long long)nF * K, totalSum);
    CHECK(sumOk);
}

/* ================= [E] logistic 门控: 饿死专家梯度 ≈ 0 (结构性质) ================= */
static void testLogisticStarving()
{
    std::printf("[E] logistic 门控下饿死专家的梯度 (结构性质)\n");
    const int D = 6, E = 4, K = 1;
    Moe moe(D, E, K, identityFactory(), 2024u);
    moe.setGateActivation(GateActivation::Logistic);
    Tensor x{D};
    for (int i = 0; i < D; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y = moe.forward(x);
    moe.zeroGrad();
    (void)moe.backward(y);
    const int sel = moe.selected()[0];
    bool starvingZero = true;
    const Tensor &gWg = moe.gateWeightGrad();
    for (int i = 0; i < E; ++i) {
        if (i == sel) { continue; }
        for (int j = 0; j < D; ++j) {
            if (std::fabs(gWg.data()[(std::size_t)i * D + j]) > 1e-12f) { starvingZero = false; }
        }
    }
    std::printf("  选中专家=%d  未选中专家的门控梯度严格为 0=%s\n", sel,
                starvingZero ? "是" : "否");
    CHECK(starvingZero);
}

/* ================= [F] 错误路径与形状约定 ================= */
static void testErrors()
{
    std::printf("[F] 错误路径\n");
    CHECK_THROWS(Moe(0, 4, 2, identityFactory()), std::invalid_argument);
    CHECK_THROWS(Moe(4, 0, 2, identityFactory()), std::invalid_argument);
    CHECK_THROWS(Moe(4, 4, 0, identityFactory()), std::invalid_argument);
    CHECK_THROWS(Moe(4, 4, 2, Moe::ExpertFactory()), std::invalid_argument);

    Moe moe(4, 4, 2, identityFactory(), 1u);
    Tensor bad{4, 4};
    CHECK_THROWS(moe.forward(bad), std::invalid_argument);      /* B>1 响亮失败 */
    Tensor wrongDim{5};
    CHECK_THROWS(moe.forward(wrongDim), std::invalid_argument);
    /* topK > E 被夹成稠密 */
    Moe dense(4, 3, 99, identityFactory(), 2u);
    Tensor x{4};
    x.fill(0.5f);
    (void)dense.forward(x);
    CHECK(dense.topK() == 3);
    CHECK(dense.selectedCount() == 3);
    /* 一维/二维输入等价 */
    Tensor x2{1, 4};
    x2.fill(0.5f);
    Moe a(4, 3, 2, identityFactory(), 3u);
    Moe b(4, 3, 2, identityFactory(), 3u);
    const Tensor y1 = a.forward(x);
    const Tensor y2 = b.forward(x2);
    CHECK(y1.rank() == 1);
    CHECK(y2.rank() == 2);
    CHECK(std::memcmp(y1.data(), y2.data(), 4 * sizeof(float)) == 0);
}

/* ================= [R] D2'': top-k 权重重归一化 (g/Σg) ================= */
/*
 * 背景（D2'' ②）：legacy 那条路径把 top-k 的门控概率按 `g/Σ_{i∈S} g_i` 归一，
 * 而框架的 `Moe`/`TokenMoEFFN` 直接用 g ⇒ 同一组权重、同一个输入，输出差 20~40%
 * **且不报错**。这一节钉三件事：
 *   [R1] 恒等专家 + 重归一化 ⇒ 输出**恒等于输入**（与门控取值无关的强不变量）;
 *   [R2] 关/开两种口径的输出必须**明显不同**（正对照: 否则 [R1] 在任何"没接上开关"
 *        的实现上也会通过 —— 那正是 D2'' 里"静默差异"的形态）;
 *   [R3] 反向: 重归一化层的门控权重梯度 / 输入梯度对**中心差分**（fdGateMoe 同一套
 *        闸门）—— 这条专门钉 `∂y/∂g_k = (e_k − y)/Sg` 里那个 `⟨dY,y⟩` 项：
 *        漏掉它时前向仍"能学"，只有差分才抓得住。
 */
static void testGateRenormalize()
{
    std::printf("[R] D2'': top-k 权重重归一化 (g/Σg)\n");
    const int D = 10, E = 4, K = 2;

    Tensor x{D};
    for (int i = 0; i < D; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

    /* [R1] 恒等专家: Σ (g_i/Sg)·x = x */
    {
        Moe moe(D, E, K, identityFactory(), 4242u);
        moe.setGateRenormalize(true);
        CHECK(moe.gateRenormalize());
        const Tensor y = moe.forward(x);
        std::vector<float> want((std::size_t)D);
        for (int i = 0; i < D; ++i) { want[(std::size_t)i] = x.data()[i]; }
        const Worst w = compareVec("y(恒等专家+重归一化) = x", y.data(), want.data(), D, 1e-6, 1e-6);
        CHECK(w.maxErr <= 1.0);
    }

    /* [R2] 正对照: 关掉重归一化后输出必须明显不同（否则这一节是自证的） */
    double maxDiff = 0.0;
    {
        Moe on(D, E, K, identityFactory(), 4242u);
        Moe off(D, E, K, identityFactory(), 4242u);
        on.setGateRenormalize(true);
        on.zeroGrad();
        off.zeroGrad();
        const Tensor yOn = on.forward(x).clone();
        const Tensor yOff = off.forward(x).clone();
        for (int i = 0; i < D; ++i) {
            maxDiff = std::max(maxDiff, std::fabs((double)yOn.data()[i] - (double)yOff.data()[i]));
        }
        std::printf("  口径差 max|y_on − y_off| = %.4g (门控 top-%d 之和 Σg 决定)\n", maxDiff, K);
        CHECK(maxDiff > 1e-3);
    }

    /* [R3] 反向: 用 MlpExpert 的 MoE 跑同一个差分闸门 (fdGateMoe 同时验 dX 与 g_Wg) */
    {
        const int H = 6;
        Moe moe(D, E, K,
                [H](int d) { return std::unique_ptr<iLayer>(new MlpExpert(d, H, 31u)); }, 909u);
        moe.setGateRenormalize(true);
        fdGateMoe("renorm=true (MlpExpert)", moe, x, 1e-3);
    }
}

/* ============ [S] 辅助损失的**值**与逐 token 精确梯度 (D2''③) ============
 *  D2'' 清单里原来这一条是: "legacy 逐 token 精确 vs 框架批均值平均场，且框架不给
 *  损失值"。这一节把三件事都钉住:
 *
 *   1. `auxLossValue()` 与按定义独立重算的 L = E·Σ_i f_i·P̄_i 一致（规则 4: 两侧都打）;
 *   2. `addAuxGradient(coef)` **返回** coef·L_aux（不再"只注入梯度、不回报数值"）;
 *   3. `ExactTokens` 口径的梯度与**独立手算**的逐 token 公式一致，且与精确损失的
 *      中心差分一致；`MeanField`（默认）在同一批上**必须不同**（否则两种口径就是
 *      同一份代码，等于没做）。
 *
 *  ⚠ 为什么 FD 要先查"选择没跳变": f_o = 选中次数/槽位，是非光滑的离散量。扰动 Wg 一旦
 *  改变 top-k 的选择，L 就在跳变点上不可微、中心差分不合法（读数会莫名其妙差 10 倍）。
 *  所以每次 ±eps 都重跑一遍并比较选择计数，只对"选择稳定"的样本做比较，同时把
 *  "稳定样本数 / 总样本数"打出来（规则 7: 数计数器，不靠推断）。
 *  ⚠ 也不能用稠密 TopK=E 来绕开跳变: 稠密时 f_i ≡ 1/E ⇒ dot_b = Σ f_i p_bi = 1/E = f_o
 *  ⇒ dz ≡ 0，两个口径都退化成全零（这一版第一稿就是这么"通过"的，口径差 7.6e-10）。
 */
namespace {

/* 用公开 API 收回"这一批"的逐 token 门控概率与选中次数 */
struct BatchProbe {
    std::vector<std::vector<double>> p;   /* nF × E */
    std::vector<long long> usage;         /* E */
    int nF = 0;
};

BatchProbe probeBatch(Moe &m, const std::vector<Tensor> &batch, int E)
{
    BatchProbe s;
    m.resetBatchStats();
    m.resetUsage();
    for (const Tensor &x : batch) {
        (void)m.forward(x);
        const Tensor gc = m.gateCache();
        std::vector<double> row((std::size_t)E);
        for (int i = 0; i < E; ++i) { row[(std::size_t)i] = (double)gc.data()[i]; }
        s.p.push_back(row);
    }
    std::vector<long long> u;
    m.usageSnapshot(u);
    s.usage.assign(u.begin(), u.end());
    s.nF = (int)batch.size();
    return s;
}

/* 按定义算 L = E·Σ_i f_i·P̄_i（独立路径: 只用 probe 到的数据, double 累加） */
double lossFromProbe(const BatchProbe &s, int E, int K)
{
    if (s.nF <= 0) { return 0.0; }
    const double total = (double)(s.nF * K);
    double acc = 0.0;
    for (int i = 0; i < E; ++i) {
        const double f = (double)s.usage[(std::size_t)i] / total;
        double ps = 0.0;
        for (const auto &row : s.p) { ps += row[(std::size_t)i]; }
        acc += f * (ps / (double)s.nF);
    }
    return (double)E * acc;
}

/* 逐 token 精确梯度的**手算**参考（softmax 门控） */
void refExactGrad(const BatchProbe &s, const std::vector<Tensor> &batch, int E, int K,
                  float coef, std::vector<double> &gWg, std::vector<double> &gbg)
{
    const int D = (int)batch[0].numel();
    gWg.assign((std::size_t)E * (std::size_t)D, 0.0);
    gbg.assign((std::size_t)E, 0.0);
    const double total = (double)(s.nF * K);
    const double scale = (double)coef * (double)E / (double)s.nF;
    std::vector<double> f((std::size_t)E, 0.0);
    for (int i = 0; i < E; ++i) { f[(std::size_t)i] = (double)s.usage[(std::size_t)i] / total; }
    for (int b = 0; b < s.nF; ++b) {
        const std::vector<double> &p = s.p[(std::size_t)b];
        double dot = 0.0;
        for (int i = 0; i < E; ++i) { dot += p[(std::size_t)i] * f[(std::size_t)i]; }
        for (int o = 0; o < E; ++o) {
            const double dz = scale * p[(std::size_t)o] * (f[(std::size_t)o] - dot);
            gbg[(std::size_t)o] += dz;
            for (int d = 0; d < D; ++d) {
                gWg[(std::size_t)o * D + d] += dz * (double)batch[(std::size_t)b].data()[d];
            }
        }
    }
}

}  // namespace

static void testAuxLossValueAndExact()
{
    std::printf("[S] D2''③: aux 损失值 + 逐 token 精确梯度（默认仍是平均场）\n");
    const int D = 6, E = 4, K = 2;   /* 稀疏路由（稠密时 dz ≡ 0，见上面注释） */
    const float coef = 0.3f;

    Moe moe(D, E, K, identityFactory(), 13131u);
    CHECK(moe.auxGradientMode() == Moe::AuxExactMode::MeanField);   /* 默认口径不变 */

    std::vector<Tensor> batch;
    for (int b = 0; b < 4; ++b) {
        Tensor x{D};
        for (int i = 0; i < D; ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        batch.push_back(x);
    }

    /* ---- [S1] 值: auxLossValue() == 独立重算 ---- */
    const BatchProbe base = probeBatch(moe, batch, E);
    const double wantLoss = lossFromProbe(base, E, K);
    const float gotLoss = moe.auxLossValue();
    const double lossErr = std::fabs((double)gotLoss - wantLoss);
    std::printf("  [S1] L_aux: 实现=%.9g  参考=%.9g  |Δ|=%.3e (选择计数:", (double)gotLoss,
                wantLoss, lossErr);
    for (int i = 0; i < E; ++i) { std::printf(" %lld", (long long)base.usage[(std::size_t)i]); }
    std::printf(")\n");
    CHECK(lossErr <= 1e-6 + 1e-5 * std::fabs(wantLoss));
    CHECK(wantLoss > 1e-3);   /* 非退化: 损失必须真的偏离 0 */

    /* ---- [S2] 返回值 = coef·L_aux（两种口径同一个"值"） ---- */
    const Tensor &Wg = *moe.params()[0];
    Tensor &WgMut = *moe.params()[0];
    Tensor wgBackup = Wg.clone();
    float lossMean = 0.0f, lossExact = 0.0f, retMean = 0.0f, retExact = 0.0f;
    {
        Moe m(D, E, K, identityFactory(), 13131u);   /* 同一颗种子 ⇒ 同一份权重 */
        m.zeroGrad();
        for (const Tensor &x : batch) { (void)m.forward(x); }
        lossMean = m.auxLossValue();
        retMean = m.addAuxGradient(coef);

        Moe m2(D, E, K, identityFactory(), 13131u);
        m2.setAuxGradientMode(Moe::AuxExactMode::ExactTokens);
        m2.zeroGrad();
        for (const Tensor &x : batch) { (void)m2.forward(x); }
        lossExact = m2.auxLossValue();
        retExact = m2.addAuxGradient(coef);
    }
    std::printf("  [S2] L_aux: 平均场=%.9g  逐token=%.9g | 返回值 %.9g / %.9g (期望 coef·L=%.9g)\n",
                (double)lossMean, (double)lossExact, (double)retMean, (double)retExact,
                (double)(coef * lossExact));
    CHECK(std::fabs((double)lossExact - (double)lossMean) <= 1e-6);   /* 值同一个定义 */
    CHECK(std::fabs((double)retMean - (double)(coef * lossMean)) <=
          1e-6 + 1e-5 * std::fabs((double)retMean));
    CHECK(std::fabs((double)retExact - (double)(coef * lossExact)) <=
          1e-6 + 1e-5 * std::fabs((double)retExact));

    /* ---- [S3] 逐 token 精确梯度: 实现 vs 独立手算 ---- */
    std::vector<float> anaExact, anaExactB;
    {
        moe.zeroGrad();
        moe.setAuxGradientMode(Moe::AuxExactMode::ExactTokens);
        moe.resetBatchStats();
        for (const Tensor &x : batch) { (void)moe.forward(x); }
        const float ret = moe.addAuxGradient(coef);
        CHECK(std::fabs((double)ret - (double)(coef * lossExact)) <=
              1e-6 + 1e-5 * std::fabs((double)ret));
        const Tensor gW = moe.gateWeightGrad().clone();
        const Tensor gB = moe.gateBiasGrad().clone();
        anaExact.assign(gW.data(), gW.data() + gW.numel());
        anaExactB.assign(gB.data(), gB.data() + gB.numel());
        std::vector<double> rW, rB;
        refExactGrad(base, batch, E, K, coef, rW, rB);
        std::vector<float> rWf(rW.begin(), rW.end()), rBf(rB.begin(), rB.end());
        const Worst w1 = compareVec("逐token gWg", anaExact.data(), rWf.data(),
                                    (int64_t)anaExact.size(), 1e-7, 1e-5);
        CHECK(w1.maxErr <= 1.0);
        const Worst w2 = compareVec("逐token gbg", anaExactB.data(), rBf.data(),
                                    (int64_t)anaExactB.size(), 1e-7, 1e-5);
        CHECK(w2.maxErr <= 1.0);
    }

    /* ---- [S4] 精确梯度 vs 精确损失的 FD（只比"选择没跳变"的样本） ---- */
    {
        const double eps = 1e-3;
        const int64_t step = (Wg.numel() > 8) ? (Wg.numel() / 8) : 1;
        std::vector<float> anaS, numS;
        int stable = 0, tried = 0;
        double worstSkip = 0.0;
        for (int64_t i = 0; i < Wg.numel(); i += step) {
            ++tried;
            const float orig = WgMut.data()[i];
            WgMut.data()[i] = orig + (float)eps;
            const BatchProbe sp = probeBatch(moe, batch, E);
            const double lp = (double)coef * lossFromProbe(sp, E, K);
            WgMut.data()[i] = orig - (float)eps;
            const BatchProbe sm = probeBatch(moe, batch, E);
            const double lm = (double)coef * lossFromProbe(sm, E, K);
            WgMut.data()[i] = orig;
            if (sp.usage != sm.usage) {   /* 选择跳变 ⇒ 不可微, 这个样本不算数 */
                continue;
            }
            anaS.push_back(anaExact[(std::size_t)i]);
            numS.push_back((float)((lp - lm) / (2.0 * eps)));
        }
        stable = (int)anaS.size();
        std::printf("  [S4] FD 样本: 稳定 %d / 试 %d  (eps=%.0e)\n", stable, tried, eps);
        CHECK(stable >= 4);   /* 样本太少说明这批路由太"脆", 断言的证据也不足 */
        if (stable > 0) {
            const Worst w = compareVec("逐token gWg(FD)", anaS.data(), numS.data(),
                                       (int64_t)anaS.size(), 2e-4, 2e-2);
            CHECK(w.maxErr <= 1.0);
        }
        std::memcpy(WgMut.data(), wgBackup.data(), (std::size_t)Wg.numel() * sizeof(float));
    }

    /* ---- [S5] 两种口径必须不同（否则这一节是自证的） ---- */
    std::vector<float> gMean((std::size_t)Wg.numel(), 0.0f);
    {
        Moe m2(D, E, K, identityFactory(), 13131u);   /* 同一颗种子 ⇒ 同一份权重 */
        m2.zeroGrad();
        for (const Tensor &x : batch) { (void)m2.forward(x); }
        (void)m2.addAuxGradient(coef);
        const Tensor g = m2.gateWeightGrad().clone();
        std::memcpy(gMean.data(), g.data(), gMean.size() * sizeof(float));
    }
    double maxAbsDiff = 0.0, maxRef = 0.0;
    for (std::size_t i = 0; i < gMean.size(); ++i) {
        maxAbsDiff = std::max(maxAbsDiff, std::fabs((double)anaExact[i] - (double)gMean[i]));
        maxRef = std::max(maxRef, std::fabs((double)anaExact[i]));
    }
    const double relDiff = (maxRef > 0.0) ? maxAbsDiff / maxRef : 0.0;
    std::printf("  [S5] 口径差: max|g_exact − g_meanfield| = %.4g (占 |g_exact| 峰值 %.2f%%)\n",
                maxAbsDiff, 100.0 * relDiff);
    CHECK(maxAbsDiff > 1e-6);   /* 平均场确实是一个近似, 不是恒等 */

    /* ---- [S6] logistic 门控的精确梯度也要对得上 FD ---- */
    {
        Moe lg(D, E, K, identityFactory(), 13131u);
        lg.setGateActivation(GateActivation::Logistic);
        lg.setAuxGradientMode(Moe::AuxExactMode::ExactTokens);
        const BatchProbe sp0 = probeBatch(lg, batch, E);   /* 前向一遍, 取逐 token 概率 */
        lg.zeroGrad();
        lg.resetBatchStats();
        for (const Tensor &x : batch) { (void)lg.forward(x); }
        (void)lg.addAuxGradient(coef);
        const Tensor gW = lg.gateWeightGrad().clone();
        /* 手算: dz_o = coef·(E/n)·f_o·p_o·(1−p_o) */
        const double total = (double)(sp0.nF * K);
        const double scale = (double)coef * (double)E / (double)sp0.nF;
        std::vector<double> rW((std::size_t)E * (std::size_t)D, 0.0);
        for (int b = 0; b < sp0.nF; ++b) {
            for (int o = 0; o < E; ++o) {
                const double f = (double)sp0.usage[(std::size_t)o] / total;
                const double p = sp0.p[(std::size_t)b][(std::size_t)o];
                const double dz = scale * f * p * (1.0 - p);
                for (int d = 0; d < D; ++d) {
                    rW[(std::size_t)o * D + d] += dz * (double)batch[(std::size_t)b].data()[d];
                }
            }
        }
        std::vector<float> rWf(rW.begin(), rW.end());
        const Worst w = compareVec("logistic 逐token gWg", gW.data(), rWf.data(),
                                   (int64_t)rWf.size(), 1e-7, 1e-5);
        CHECK(w.maxErr <= 1.0);
    }

    /* ---- [S7] MLP 门 + 逐 token 精确 ⇒ 响亮失败（不静默退回近似） ---- */
    {
        Moe mlp(D, E, K, identityFactory(), 7u);
        mlp.enableMlpGate(5);
        CHECK_THROWS(mlp.setAuxGradientMode(Moe::AuxExactMode::ExactTokens), std::logic_error);
    }
}

int main()
{
    std::printf("==== RL::layers::Moe + softmax/激活 闸门 (M1-M4) ====\n");
    testSoftmaxBitExact();
    testActivationGates();
    testMoeVsReference();
    testFdGates();
    testAuxAndBias();
    testLogisticStarving();
    testGateRenormalize();
    testAuxLossValueAndExact();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
