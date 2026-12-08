/*
 * ============================================================================
 *  test_rlcore_transformer.cpp - FFN / TransformerBlock / 因果掩码 / LayerNorm 3-D
 * ============================================================================
 *
 *  闸门:
 *    [A] LayerNorm 秩扩展的正确性: (B,T,D) 与把它摊平成 (B*T,D) 的结果**逐位相同**
 *        （摊平实现 vs "专门为 3-D 再写一份" 是两种走法, 这里钉住前者与逐行定义一致）。
 *    [B] FFN 有限差分闸门 (输入梯度 + 采样参数梯度)。
 *    [C] TransformerBlock 有限差分闸门 (pre-LN + 两条残差): 输入梯度 + 四个子层各采样
 *        一个参数（ln1.gamma / attn.q.W / ffn.up.W / ln2.beta）。规则 4: 打印最坏点。
 *    [D] 因果掩码的**结构性质**（两向都测）:
 *        打开时扰动 t=2 ⇒ y[t=0] 逐位不变; 关闭时扰动 t=2 ⇒ y[t=0] 必须变化。
 *        这一条比任何数值闸门都硬: 它钉的是"未来信息有没有泄漏", 而不是"数值差多少"。
 *    [E] 错误路径: dim 不能被 heads 整除 / 秩不对 / dY 形状不对 / 先 forward 才能 backward。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/layernorm.h"
#include "layers/transformer.h"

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

static unsigned g_lcg = 20261209u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static double lossOf(const Tensor &y)
{
    double s = 0.0;
    for (int64_t i = 0; i < y.numel(); ++i) {
        s += 0.5 * (double)y.data()[i] * (double)y.data()[i];
    }
    return s;
}

struct Worst { double maxErr = -1.0; int64_t idx = -1; double a = 0.0, b = 0.0; };

static Worst compareVec(const char *what, const float *a, const float *b, int64_t n,
                        double atol, double rel)
{
    Worst w;
    for (int64_t i = 0; i < n; ++i) {
        const double av = a[i], bv = b[i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double tol = atol + rel * scale;
        const double err = (tol > 0.0) ? (std::fabs(av - bv) / tol) : 0.0;
        if (err > w.maxErr) { w.maxErr = err; w.idx = i; w.a = av; w.b = bv; }
    }
    std::printf("    %-14s 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n", what,
                (long long)w.idx, w.a, w.b, w.maxErr);
    return w;
}

/* ================= [A] LayerNorm: (B,T,D) vs 摊平的 (B*T,D) 逐位相同 ================= */
static void testLayerNorm3d()
{
    std::printf("[A] LayerNorm 3-D 与摊平实现逐位相同\n");
    const int B = 2, T = 3, D = 5;
    LayerNorm ln(D);
    ln.gamma().fill(0.7f + 0.1f);
    ln.beta().fill(-0.2f);
    for (int i = 0; i < D; ++i) {
        ln.gamma().data()[i] = 0.5f + 0.1f * (float)i;
        ln.beta().data()[i] = -0.1f * (float)i;
    }
    Tensor x{B, T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y3 = ln.forward(x);
    const Tensor y2 = ln.forward(x.view(RL::Shape{B * T, D}));
    const bool fwdSame = std::memcmp(y3.data(), y2.data(),
                                     (std::size_t)y3.numel() * sizeof(float)) == 0;

    /* 反向同样要比 (梯度是按行的, 摊平不改变语义) */
    ln.zeroGrad();
    const Tensor dy3 = y3.clone();
    const Tensor dx3 = ln.backward(dy3);
    const Tensor g3 = ln.grads()[0]->clone();
    ln.zeroGrad();
    const Tensor dy2 = dy3.view(RL::Shape{B * T, D});
    const Tensor dx2 = ln.backward(dy2);
    const Tensor g2 = ln.grads()[0]->clone();
    const bool bwdSame = std::memcmp(dx3.data(), dx2.data(),
                                     (std::size_t)dx3.numel() * sizeof(float)) == 0;
    const bool gradSame = std::memcmp(g3.data(), g2.data(),
                                      (std::size_t)g3.numel() * sizeof(float)) == 0;
    std::printf("  前向逐位=%s 反向逐位=%s 参数梯度逐位=%s  y 形状=(%d,%d,%d)\n",
                fwdSame ? "是" : "否", bwdSame ? "是" : "否", gradSame ? "是" : "否",
                y3.shape()[0], y3.shape()[1], y3.shape()[2]);
    CHECK(fwdSame);
    CHECK(bwdSame);
    CHECK(gradSame);
    CHECK(y3.rank() == 3);
}

/* ================== 通用 FD 闸门: 输入梯度 + 采样参数梯度 ================== */
static void fdGate(const char *label, iLayer &layer, Tensor x, double eps, bool sampleParams)
{
    std::printf("  [gate] %-30s paramCount=%lld\n", label, (long long)layer.paramCount());
    layer.zeroGrad();
    const Tensor y = layer.forward(x);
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
    const Worst wd = compareVec("dX", dX.data(), num.data(), x.numel(), 2e-4, 2e-2);
    CHECK(wd.maxErr <= 1.0);

    if (!sampleParams) { return; }

    /* 参数梯度: 重新算一遍解析值并快照, 然后对每个参数张量抽 3 个位置做差分 */
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    (void)layer.backward(y2);
    std::vector<Tensor> snap;
    const std::vector<Tensor *> gs = layer.grads();
    snap.reserve(gs.size());
    for (Tensor *g : gs) { snap.push_back(g->clone()); }

    std::vector<Tensor *> ps = layer.params();
    for (std::size_t pi = 0; pi < ps.size(); ++pi) {
        Tensor &p = *ps[pi];
        const Tensor backup = p.clone();
        std::vector<float> ana, nump;
        const int64_t step = (p.numel() > 3) ? (p.numel() / 3) : 1;
        for (int64_t i = 0; i < p.numel(); i += step) {
            const float orig = p.data()[i];
            ana.push_back(snap[pi].data()[i]);
            p.data()[i] = orig + (float)eps;
            const double lp = lossOf(layer.forward(x));
            p.data()[i] = orig - (float)eps;
            const double lm = lossOf(layer.forward(x));
            p.data()[i] = orig;
            nump.push_back((float)((lp - lm) / (2.0 * eps)));
        }
        p = backup;
        char tag[64];
        std::snprintf(tag, sizeof(tag), "p%02d(抽样)", (int)pi);
        const Worst wp = compareVec(tag, ana.data(), nump.data(), (int64_t)ana.size(), 2e-4, 2e-2);
        CHECK(wp.maxErr <= 1.0);
    }
}

static void testFfandBlockGates()
{
    std::printf("[B] FeedForward 有限差分闸门\n");
    {
        FeedForward f(6, 5, ActKind::Gelu, 21u);
        Tensor x{2, 6};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate("FeedForward(6->5->6, Gelu)", f, x, 1e-3, true);
    }
    std::printf("[C] TransformerBlock 有限差分闸门 (pre-LN, causal)\n");
    {
        TransformerBlock blk(8, 2, 6, ActKind::Gelu, true, 1e-5f, 33u);
        Tensor x{1, 3, 8};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate("Block(d=8,h=2,ffn=6,causal)", blk, x, 1e-3, true);
    }
}

/* ================= [D] 因果掩码: 未来信息不得泄漏 ================= */
static void testCausalMask()
{
    std::printf("[D] 因果掩码 (两向都测)\n");
    const int T = 4, D = 8;

    auto build = [&](bool causal) {
        std::unique_ptr<TransformerBlock> blk(
            new TransformerBlock(D, 2, 6, ActKind::Gelu, causal, 1e-5f, 44u));
        return blk;
    };

    for (const bool causal : { true, false }) {
        std::unique_ptr<TransformerBlock> blk = build(causal);
        Tensor x{1, T, D};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const Tensor y0 = blk->forward(x);

        /*
         *  扰动最后一个时间步。⚠ 扰动量必须**不是同向常数**: 全维同加一个常数时,
         *  LayerNorm 的前向是平移不变的 (x+c 与 x 归一化后相同, 差值在 float 下常常
         *  逐位相等) —— 于是"未来信息泄漏"根本测不出来。第一版测试就是这么假绿的
         *  (它后来暴露失败, 反而说明扰动方式错了)。这里用逐维不同的量。
         */
        Tensor x2 = x.clone();
        for (int j = 0; j < D; ++j) {
            x2.data()[(std::size_t)(T - 1) * D + j] += 0.25f * (float)(j % 3) + 0.4f;
        }
        const Tensor y1 = blk->forward(x2);

        const bool same0 = std::memcmp(y0.data(), y1.data(), (std::size_t)D * sizeof(float)) == 0;
        const bool lastChanged =
            std::memcmp(y0.data() + (std::size_t)(T - 1) * D,
                        y1.data() + (std::size_t)(T - 1) * D, (std::size_t)D * sizeof(float)) != 0;

        /* 直接检查注意力概率: 因果时第 0 行除第 0 列外必须严格 0; 非因果时末列必须 > 0 */
        const std::vector<Tensor> &ps = blk->attention().probs();
        bool maskOk = !ps.empty();
        if (maskOk) {
            const float *p0 = ps[0].data();                 /* 头 0 的第 0 行 (T 个元素) */
            if (causal) {
                for (int c = 1; c < T; ++c) {
                    if (p0[c] != 0.0f) { maskOk = false; }
                }
            } else {
                if (!(p0[T - 1] > 0.0f)) { maskOk = false; }
            }
        }
        std::printf("  causal=%d: y[t=0] 不变=%s (期望 %s), y[t=%d] 变化=%s, "
                    "p[0][尾部]=%.6g 掩码结构符合=%s\n",
                    (int)causal, same0 ? "是" : "否", causal ? "是" : "否", T - 1,
                    lastChanged ? "是" : "否",
                    ps.empty() ? -1.0 : (double)ps[0].data()[T - 1], maskOk ? "是" : "否");
        CHECK(lastChanged);
        CHECK(maskOk);
        if (causal) {
            CHECK(same0);
        } else {
            CHECK(!same0);
        }
    }
}

/* ================= [E] 错误路径 ================= */
static void testErrors()
{
    std::printf("[E] 错误路径\n");
    CHECK_THROWS((TransformerBlock(8, 3)), std::invalid_argument);   /* 8 % 3 != 0 */
    CHECK_THROWS((FeedForward(0, 4)), std::invalid_argument);
    CHECK_THROWS((FeedForward(4, 0)), std::invalid_argument);

    TransformerBlock blk(8, 2, 6, ActKind::Relu, true, 1e-5f, 55u);
    Tensor bad{8};                                     /* 秩 1 */
    CHECK_THROWS(blk.forward(bad), std::invalid_argument);
    Tensor good{1, 3, 8};
    good.fill(0.1f);
    const Tensor y = blk.forward(good);
    Tensor badDy{1, 2, 8};
    badDy.fill(1.0f);
    CHECK_THROWS(blk.backward(badDy), std::invalid_argument);
    CHECK(y.rank() == 3);

    TransformerBlock fresh(8, 2, 6, ActKind::Relu, true, 1e-5f, 56u);
    CHECK_THROWS(fresh.backward(y), std::logic_error);   /* 先 forward 才能 backward */

    /* setCausal 可在构造后切换 (装配期用) */
    fresh.setCausal(false);
    CHECK(fresh.causal() == false);
    fresh.setCausal(true);
    CHECK(fresh.causal() == true);
    CHECK(fresh.attention().causal() == true);
}

int main()
{
    std::printf("==== RL::layers Transformer 组件闸门 (FFN / Block / 因果掩码) ====\n");
    testLayerNorm3d();
    testFfandBlockGates();
    testCausalMask();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
