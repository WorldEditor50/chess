/*
 * ============================================================================
 *  test_rlcore_policies.cpp - 编译期策略标签 (S4)
 * ============================================================================
 *
 *  闸门 (见 rlcore/docs/c1_c2_evaluate_loss_policies_plan_2026_12.md §3 S4):
 *    [A] 每个**激活标签**的 f/df 与 `RL::linalg` 现有实现**逐位**对拍
 *        (参考通道 = 把同一个算子作用在单元素张量上的 linalg 函数, 规则 5 写清来源);
 *    [B] 门控标签 (softmax / logistic) 的向量版与 linalg 逐位对拍;
 *    [C] 归约标签 (sum/mean) 与手算 double 对拍;
 *    [D] 裁剪标签 (per-tensor / global / none) 与 `optim::clipGrads(枚举)` 逐位对拍,
 *        并验证"per-tensor 之后每个张量范数≈1 / global 之后总范数==阈值";
 *    [E] 标签版 FeedForward / Transformer 与装配层 `makeFeedForward(ActKind, …)` 对拍
 *        （C5-A1 之后两条路是**同一份实现**，闸门因此钉的是"枚举→标签的分派正确"）
 *        (同一个 seed ⇒ 权重逐位相同, 差别只能来自"激活怎么被选中");
 *    [F] `name()` 字符串稳定 (日志/存盘要靠它认模式)。
 *
 *  逐位对拍的判据是**位模式相等**(memcmp), 不是 |Δ|<eps —— 这些标签的数值全部转调
 *  linalg, 任何末位差异都说明"它没真的用同一个内核"。
 * ============================================================================
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/policy_layers.h"
#include "linalg/elementwise.h"
#include "linalg/softmax.h"
#include "linalg/unary.h"
#include "optim/optimizer.h"
#include "policies/policies.h"

using RL::Shape;
using RL::Tensor;
using namespace RL::layers;
namespace pol = RL::policies;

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

static bool bitEqual(float a, float b)
{
    std::uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}

static void fillDeterministic(Tensor &t, unsigned seed, float amp = 0.5f)
{
    float *p = t.flat();
    unsigned s = seed ? seed : 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

/* 一个 f/df 对拍用的输入网格 (含边界与奇点: -0.0f / 0 / 极小 / 大值 / 随机) */
static std::vector<float> makeGrid()
{
    std::vector<float> g{-1e6f, -30.0f, -10.0f, -5.0f, -3.7924f, -1.5f, -1.0f, -0.5f,
                         -1e-8f, -0.0f, 0.0f, 1e-8f, 0.5f, 1.0f, 1.5f, 3.7924f,
                         5.0f, 10.0f, 30.0f, 1e6f};
    unsigned s = 0x51EDu;
    for (int i = 0; i < 40; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        g.push_back((u * 2.0f - 1.0f) * 8.0f);
    }
    return g;
}

/* 参考通道: 把 linalg 的原地算子作用在一个单元素张量上 (来源: linalg::*To) */
static float linalgF(float x, bool (*fn)(Tensor &))
{
    float v = x;
    Tensor t = Tensor::fromHost(&v, Shape{1});
    fn(t);
    return t.data()[0];
}

/* 参考通道: linalg 的反向算子 out = v ⊙ g'(op), v = 1 (来源: linalg::*BackwardTo) */
static float linalgDf(float opValue, void (*fn)(Tensor &, const Tensor &, const Tensor &))
{
    Tensor out(Shape{1});
    out.fill(0.0f);
    float yv = opValue;
    float vv = 1.0f;
    const Tensor y = Tensor::fromHost(&yv, Shape{1});
    const Tensor v = Tensor::fromHost(&vv, Shape{1});
    fn(out, y, v);
    return out.data()[0];
}

/* 逐位对拍一个 (标签, linalg) 函数对; 失败打印最坏点 */
static void gateBitwise(const char *tag, const std::vector<float> &xs, float (*tagFn)(float),
                        float (*refFn)(float))
{
    int mismatch = 0;
    int64_t firstIdx = -1;
    float firstTag = 0.0f, firstRef = 0.0f;
    double worstAbs = 0.0;
    int64_t worstIdx = -1;
    float worstTag = 0.0f, worstRef = 0.0f;
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const float a = tagFn(xs[i]);
        const float b = refFn(xs[i]);
        if (!bitEqual(a, b)) {
            if (firstIdx < 0) {
                firstIdx = (int64_t)i;
                firstTag = a;
                firstRef = b;
            }
            ++mismatch;
        }
        const double d = std::fabs((double)a - (double)b);
        if (worstIdx < 0 || d > worstAbs) {
            worstAbs = d;
            worstIdx = (int64_t)i;
            worstTag = a;
            worstRef = b;
        }
    }
    std::printf("    [%s] %zu 个采样点, 位模式不同 %d 个; 最坏 |Δ| = %.3e (x=%.9g: 标签 %.9g vs "
                "linalg %.9g)\n",
                tag, xs.size(), mismatch, worstAbs, (double)xs[(std::size_t)worstIdx],
                (double)worstTag, (double)worstRef);
    if (firstIdx >= 0) {
        std::printf("      首个不一致: x=%.9g 标签 %.9g vs linalg %.9g\n",
                    (double)xs[(std::size_t)firstIdx], (double)firstTag, (double)firstRef);
    }
    CHECK(mismatch == 0);
}

/* ---------------- [A] 激活标签 f/df 逐位 ---------------- */
static void testActivationTags()
{
    std::printf("\n[A] 激活标签的 f/df 与 RL::linalg 逐位对拍\n");
    const std::vector<float> xs = makeGrid();

    /* f: 参考 = linalg 的原地算子作用在单元素张量上 */
    gateBitwise("Gelu::f", xs, &pol::Gelu::f,
                [](float x) { return linalgF(x, &RL::linalg::geluTo); });
    gateBitwise("Relu::f", xs, &pol::Relu::f,
                [](float x) { return linalgF(x, &RL::linalg::reluTo); });
    gateBitwise("Tanh::f", xs, &pol::Tanh::f,
                [](float x) { return linalgF(x, &RL::linalg::tanhTo); });

    /* df: 参考 = linalg 的反向算子, v=1, 操作数是该算子的**输出** (gelu 是**输入**) */
    gateBitwise("Gelu::df", xs, &pol::Gelu::df, [](float x) {
        return linalgDf(x, &RL::linalg::geluBackwardTo);   /* gelu' 按输入 */
    });
    gateBitwise("Relu::df", xs, &pol::Relu::df, [](float x) {
        return linalgDf(pol::Relu::f(x), &RL::linalg::reluBackwardTo);   /* relu' 按输出 */
    });
    gateBitwise("Tanh::df", xs, &pol::Tanh::df, [](float x) {
        return linalgDf(pol::Tanh::f(x), &RL::linalg::tanhBackwardTo);   /* tanh' 按输出 */
    });

    /* Identity: f 就是恒等, df 恒 1 (参考 = "什么都不做" / linalg::copyTo 的口径) */
    {
        int mismatch = 0;
        for (std::size_t i = 0; i < xs.size(); ++i) {
            if (!bitEqual(pol::Identity::f(xs[i]), xs[i])) { ++mismatch; }
            if (!bitEqual(pol::Identity::df(xs[i]), 1.0f)) { ++mismatch; }
        }
        std::printf("    [Identity] %zu 个采样点, f/df 不一致 %d 个\n", xs.size(), mismatch);
        CHECK(mismatch == 0);
        /* 张量版: applyTo 是 no-op, backwardTo 等价于 copyTo */
        Tensor y(Shape{4});
        fillDeterministic(y, 0x1u);
        const Tensor before = y.clone();
        pol::Identity::applyTo(y);
        bool unchanged = true;
        for (int64_t i = 0; i < y.numel(); ++i) {
            if (!bitEqual(y.data()[i], before.data()[i])) { unchanged = false; }
        }
        CHECK(unchanged);
        Tensor dx(Shape{4});
        dx.fill(0.0f);
        pol::Identity::backwardTo(dx, before, before, before);
        bool same = true;
        for (int64_t i = 0; i < dx.numel(); ++i) {
            if (!bitEqual(dx.data()[i], before.data()[i])) { same = false; }
        }
        CHECK(same);
    }

    /* 标签名 = 小写算子名 (日志用) */
    std::printf("    name(): %s / %s / %s / %s\n", pol::Gelu::name(), pol::Relu::name(),
                pol::Tanh::name(), pol::Identity::name());
}

/* ---------------- [B] 门控标签 ---------------- */
static void testGateTags()
{
    std::printf("\n[B] 门控标签 (softmax / logistic) 与 linalg 逐位对拍\n");
    const int64_t n = 6;
    Tensor z(Shape{(int)n});
    fillDeterministic(z, 0x2Bu, 2.0f);

    /* softmax: 前向 + 雅可比转置反向 */
    {
        Tensor a = z.clone();
        Tensor b = z.clone();
        pol::GateSoftmax::applyTo(a);
        RL::linalg::softmaxTo(b);
        bool same = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!bitEqual(a.data()[i], b.data()[i])) { same = false; }
        }
        std::printf("    [GateSoftmax] forward 逐位相同 = %d\n", (int)same);
        CHECK(same);

        Tensor v(Shape{(int)n});
        fillDeterministic(v, 0x3Cu, 1.0f);
        Tensor d1(Shape{(int)n}), d2(Shape{(int)n});
        d1.fill(0.0f);
        d2.fill(0.0f);
        pol::GateSoftmax::backwardTo(d1, a, v);
        RL::linalg::softmaxJacobianTmulTo(d2, a, v);
        bool sameB = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!bitEqual(d1.data()[i], d2.data()[i])) { sameB = false; }
        }
        std::printf("    [GateSoftmax] backward(Jᵀ·v) 逐位相同 = %d\n", (int)sameB);
        CHECK(sameB);
        /* 与 maskedSoftmaxBackwardTo 同式 (后者在 π=0 处额外置 0, 结果相同) */
        Tensor d3(Shape{(int)n});
        d3.fill(0.0f);
        RL::linalg::maskedSoftmaxBackwardTo(d3, a, v);
        bool sameC = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!bitEqual(d1.data()[i], d3.data()[i])) { sameC = false; }
        }
        CHECK(sameC);
    }

    /* logistic: f/df 与 linalg 逐位 */
    {
        const std::vector<float> xs = makeGrid();
        gateBitwise("GateLogistic::f", xs, &pol::GateLogistic::f,
                    [](float x) { return RL::linalg::logisticF(x); });
        gateBitwise("GateLogistic::df", xs, &pol::GateLogistic::df, [](float x) {
            return RL::linalg::logisticDeriv(RL::linalg::logisticF(x));
        });

        Tensor a = z.clone();
        Tensor b = z.clone();
        pol::GateLogistic::applyTo(a);
        RL::linalg::logisticTo(b);
        bool same = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!bitEqual(a.data()[i], b.data()[i])) { same = false; }
        }
        CHECK(same);

        Tensor v(Shape{(int)n});
        fillDeterministic(v, 0x3Cu, 1.0f);
        Tensor d1(Shape{(int)n}), d2(Shape{(int)n});
        d1.fill(0.0f);
        d2.fill(0.0f);
        pol::GateLogistic::backwardTo(d1, a, v);
        RL::linalg::logisticBackwardTo(d2, a, v);
        bool sameB = true;
        for (int64_t i = 0; i < n; ++i) {
            if (!bitEqual(d1.data()[i], d2.data()[i])) { sameB = false; }
        }
        CHECK(sameB);
        std::printf("    [GateLogistic] f/df/forward/backward 逐位相同 = %d\n", (int)(same && sameB));
    }
    std::printf("    name(): %s / %s\n", pol::GateSoftmax::name(), pol::GateLogistic::name());
}

/* ---------------- [C] 归约标签 ---------------- */
static void testReductionTags()
{
    std::printf("\n[C] 归约标签 (sum / mean)\n");
    const double acc = 3.5 + 1.25 + 0.125;
    const std::int64_t n = 4;
    const float sum = pol::ReductionSum::reduce(acc, n);
    const float mean = pol::ReductionMean::reduce(acc, n);
    std::printf("    double acc=%.9g n=%lld -> sum=%.9g mean=%.9g\n", acc, (long long)n,
                (double)sum, (double)mean);
    CHECK(bitEqual(sum, (float)acc));
    CHECK(bitEqual(mean, (float)(acc / (double)n)));
    /* n <= 0: mean 返回 0 (不是 NaN) */
    CHECK(pol::ReductionMean::reduce(acc, 0) == 0.0f);
    CHECK(pol::ReductionMean::reduce(acc, -3) == 0.0f);
    CHECK(bitEqual(pol::ReductionSum::reduce(acc, 0), (float)acc));
    std::printf("    name(): %s / %s\n", pol::ReductionSum::name(), pol::ReductionMean::name());
}

/* ---------------- [D] 裁剪标签 ---------------- */
static void testClipTags()
{
    std::printf("\n[D] 梯度裁剪标签与 optim::clipGrads(枚举) 逐位对拍\n");
    /* 三个不同范数的梯度张量 */
    std::vector<Tensor> store(3);
    for (int i = 0; i < 3; ++i) {
        store[(std::size_t)i] = Tensor(Shape{4});
        fillDeterministic(store[(std::size_t)i], 0x70u + (unsigned)i, (float)(i + 1));
    }
    std::vector<Tensor> a = store;   /* 深拷贝 (Tensor 的拷贝是共享 storage! 必须 clone) */
    std::vector<Tensor> b = store;
    std::vector<Tensor *> pa, pb;
    for (int i = 0; i < 3; ++i) {
        a[(std::size_t)i] = store[(std::size_t)i].clone();
        b[(std::size_t)i] = store[(std::size_t)i].clone();
        pa.push_back(&a[(std::size_t)i]);
        pb.push_back(&b[(std::size_t)i]);
    }

    struct Case
    {
        const char *name;
        void (*tagApply)(const std::vector<Tensor *> &, float);
        RL::optim::GradClipMode mode;
    };
    const Case cases[3] = {
        {"ClipNone", &pol::ClipNone::apply, RL::optim::GradClipMode::None},
        {"ClipPerTensor", &pol::ClipPerTensor::apply, RL::optim::GradClipMode::PerTensorUnitNorm},
        {"ClipGlobal", &pol::ClipGlobal::apply, RL::optim::GradClipMode::GlobalNorm},
    };
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 3; ++i) {
            a[(std::size_t)i] = store[(std::size_t)i].clone();
            b[(std::size_t)i] = store[(std::size_t)i].clone();
        }
        cases[c].tagApply(pa, 0.5f);
        RL::optim::clipGrads(pb, cases[c].mode, 0.5f);
        bool same = true;
        for (int i = 0; i < 3; ++i) {
            for (int64_t k = 0; k < a[(std::size_t)i].numel(); ++k) {
                if (!bitEqual(a[(std::size_t)i].data()[k], b[(std::size_t)i].data()[k])) {
                    same = false;
                }
            }
        }
        /* 模式读数 */
        double totalSq = 0.0;
        double n0 = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            double s = 0.0;
            for (int64_t k = 0; k < a[(std::size_t)i].numel(); ++k) {
                s += (double)a[(std::size_t)i].data()[k] * (double)a[(std::size_t)i].data()[k];
            }
            totalSq += s;
            if (i == 0) { n0 = std::sqrt(s); }
            if (i == 1) { n1 = std::sqrt(s); }
            if (i == 2) { n2 = std::sqrt(s); }
        }
        std::printf("    [%s] 与枚举路径逐位相同 = %d; 各张量范数 = %.6f / %.6f / %.6f, 总范数 = "
                    "%.6f\n",
                    cases[c].name, (int)same, n0, n1, n2, std::sqrt(totalSq));
        CHECK(same);
        if (cases[c].mode == RL::optim::GradClipMode::PerTensorUnitNorm) {
            CHECK(std::fabs(n0 - 1.0) < 1e-5);
            CHECK(std::fabs(n1 - 1.0) < 1e-5);
            CHECK(std::fabs(n2 - 1.0) < 1e-5);
        }
        if (cases[c].mode == RL::optim::GradClipMode::GlobalNorm) {
            CHECK(std::fabs(std::sqrt(totalSq) - 0.5) < 1e-5);
        }
    }
    std::printf("    name(): %s / %s / %s\n", pol::ClipNone::name(), pol::ClipPerTensor::name(),
                pol::ClipGlobal::name());
}

/* ---------------- [E] 标签版层 vs 装配层（同一份实现的两条入口） ---------------- */
static double worstDiff(const char *tag, const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) {
        std::printf("    [%s] 元素数不同\n", tag);
        return 1e30;
    }
    const float *pa = a.data();
    const float *pb = b.data();
    double worst = 0.0;
    int64_t worstIdx = -1;
    float worstA = 0.0f, worstB = 0.0f;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const double d = std::fabs((double)pa[i] - (double)pb[i]);
        if (worstIdx < 0 || d > worst) {
            worst = d;
            worstIdx = i;
            worstA = pa[i];
            worstB = pb[i];
        }
    }
    std::printf("    [%s] max|Δ| = %.3e, 最坏点 i=%lld: 标签版 %.9g vs ActKind 版 %.9g\n", tag,
                worst, (long long)worstIdx, (double)worstA, (double)worstB);
    return worst;
}

template <class Tag>
static void compareFeedForward(const char *label, ActKind kind)
{
    const int rows = 4, dim = 8, hidden = 16;
    const unsigned seed = 0x1234u;
    /*
     *  C5-A1 之后 `FeedForward` 是模板（激活编译期定死），枚举路只剩**装配层**
     *  `makeFeedForward(ActKind, …)` 一个入口。这条闸门因此变成"装配层的分派结果
     *  与直接指定标签的结果逐位相同" —— 比原来更强：它同时钉住了 switch 的映射。
     */
    const std::unique_ptr<iLayer> ff = makeFeedForward(kind, dim, hidden, seed);
    TaggedFeedForward<Tag> tff(dim, hidden, seed);

    std::printf("  -- %s (paramCount: 标签版 %lld / ActKind 版 %lld, 名字 %s vs %s)\n", label,
                (long long)tff.paramCount(), (long long)ff->paramCount(), tff.name(), ff->name());
    CHECK(tff.paramCount() == ff->paramCount());

    Tensor x(Shape{rows, dim});
    fillDeterministic(x, 0x9u, 1.0f);
    Tensor dY(Shape{rows, dim});
    fillDeterministic(dY, 0xAu, 1.0f);

    const Tensor y1 = tff.forward(x);
    const Tensor y2 = ff->forward(x);
    CHECK(worstDiff("FeedForward forward", y1, y2) <= 1e-6);

    const Tensor d1 = tff.backward(dY);
    const Tensor d2 = ff->backward(dY);
    CHECK(worstDiff("FeedForward backward dX", d1, d2) <= 1e-6);

    /* 参数梯度逐项 */
    const std::vector<Tensor *> g1 = tff.grads();
    const std::vector<Tensor *> g2 = ff->grads();
    CHECK(g1.size() == g2.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < g1.size() && i < g2.size(); ++i) {
        const std::string tag = "grad[" + std::to_string(i) + "]";
        const double d = worstDiff(tag.c_str(), *g1[i], *g2[i]);
        if (d > worst) { worst = d; }
    }
    CHECK(worst <= 1e-6);
}

static void testTaggedLayers()
{
    std::printf("\n[E] 标签版 FeedForward / Transformer 与装配层 makeFeedForward 对拍 (1e-6)\n");
    compareFeedForward<pol::Gelu>("TaggedFeedForward<Gelu>", ActKind::Gelu);
    compareFeedForward<pol::Relu>("TaggedFeedForward<Relu>", ActKind::Relu);
    compareFeedForward<pol::Tanh>("TaggedFeedForward<Tanh>", ActKind::Tanh);

    /* 激活层本身: TaggedActivation<Tag> vs layers::Gelu/Relu/Tanh */
    {
        TaggedActivation<pol::Gelu> ta;
        Gelu ga;
        Tensor x(Shape{5});
        fillDeterministic(x, 0xBu, 1.5f);
        CHECK(worstDiff("TaggedActivation<Gelu> forward", ta.forward(x), ga.forward(x)) <= 1e-6);
        Tensor dY(Shape{5});
        fillDeterministic(dY, 0xCu, 1.0f);
        CHECK(worstDiff("TaggedActivation<Gelu> backward", ta.backward(dY), ga.backward(dY)) <=
              1e-6);
        std::printf("    TaggedActivation<Gelu>::name() = %s\n", ta.name());
    }

    /*
     *  Transformer: 只换 FFN 段（编译期标签 vs 同一个标签走 FFNFactory 钩子）。
     *  C5-A2 之后 `Transformer` 是模板、不再接受 `ActKind`，所以这里两边的对照是
     *  "聚合（装配层按枚举造，实际落到同一标签）" vs "钩子（工厂显式给标签）"。
     */
    {
        const int B = 2, T = 3, dim = 8, heads = 2, ffn = 16;
        const float eps = 1e-5f;
        const unsigned seed = 0x400u;
        Transformer<pol::Gelu> ref(dim, heads, ffn, true, eps, seed);
        const std::unique_ptr<iLayer> tag =
            makeTaggedTransformer<pol::Gelu>(dim, heads, ffn, true, eps, seed);
        std::printf("    Transformer: paramCount 标签版 %lld / 枚举装配层 %lld\n",
                    (long long)tag->paramCount(), (long long)ref.paramCount());
        CHECK(tag->paramCount() == ref.paramCount());

        Tensor x(Shape{B, T, dim});
        fillDeterministic(x, 0xDu, 1.0f);
        Tensor dY(Shape{B, T, dim});
        fillDeterministic(dY, 0xEu, 1.0f);

        const Tensor y1 = tag->forward(x);
        const Tensor y2 = ref.forward(x);
        CHECK(worstDiff("Transformer forward", y1, y2) <= 1e-6);
        const Tensor d1 = tag->backward(dY);
        const Tensor d2 = ref.backward(dY);
        CHECK(worstDiff("Transformer backward dX", d1, d2) <= 1e-6);

        const std::vector<Tensor *> g1 = tag->params();
        const std::vector<Tensor *> g2 = ref.params();
        CHECK(g1.size() == g2.size());
        const std::vector<Tensor *> &gg1 = tag->grads();
        const std::vector<Tensor *> &gg2 = ref.grads();
        CHECK(gg1.size() == gg2.size());
        double worst = 0.0;
        for (std::size_t i = 0; i < gg1.size() && i < gg2.size(); ++i) {
            const std::string t2 = "tfgrad[" + std::to_string(i) + "]";
            const double d = worstDiff(t2.c_str(), *gg1[i], *gg2[i]);
            if (d > worst) { worst = d; }
        }
        CHECK(worst <= 1e-6);
    }
}

/* ---------------- [F] name() 稳定性 ---------------- */
static void testNames()
{
    std::printf("\n[F] name() 字符串稳定 (日志/存盘依赖)\n");
    struct Row
    {
        const char *got;
        const char *want;
    };
    const Row rows[] = {
        {pol::Gelu::name(), "gelu"},
        {pol::Relu::name(), "relu"},
        {pol::Tanh::name(), "tanh"},
        {pol::Identity::name(), "identity"},
        {pol::GateSoftmax::name(), "gate-softmax"},
        {pol::GateLogistic::name(), "gate-logistic"},
        {pol::ReductionMean::name(), "mean"},
        {pol::ReductionSum::name(), "sum"},
        {pol::ClipPerTensor::name(), "per-tensor-unit-norm"},
        {pol::ClipGlobal::name(), "global-norm"},
        {pol::ClipNone::name(), "none"},
    };
    for (std::size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        std::printf("    %-24s -> %s\n", rows[i].got, rows[i].want);
        CHECK(std::strcmp(rows[i].got, rows[i].want) == 0);
    }
    /* 运行期枚举 <-> 标签 的对应关系也钉住 */
    CHECK(pol::ClipPerTensor::mode() == RL::optim::GradClipMode::PerTensorUnitNorm);
    CHECK(pol::ClipGlobal::mode() == RL::optim::GradClipMode::GlobalNorm);
    CHECK(pol::ClipNone::mode() == RL::optim::GradClipMode::None);
    /* 两种路径都能编译: ActKind 枚举版 (上面 [E] 已用到) 与标签版并存 */
    const std::unique_ptr<iActivation> enumAct = makeActivation(ActKind::Tanh);
    const std::unique_ptr<iActivation> tagAct = makeTaggedActivation<pol::Tanh>();
    std::printf("    两条激活路径并存: %s / %s\n", enumAct->name(), tagAct->name());
    CHECK(std::strcmp(enumAct->name(), "Tanh") == 0);
    CHECK(std::strcmp(tagAct->name(), "tanh") == 0);
}

/* ============================================================================
 *  [G] C5 形态 B：`ActKind` → 实现的那张表（把 switch 收成数据）
 * ============================================================================
 *  `layers::actSpec(k)` 是"标签 → 实现"的**唯一出处**，三列都可断言：
 *    label / policyName / make()。
 *  这一节要钉住三件事（任何一条不成立，表就与原来的 switch 不等价）：
 *    [G1] 四个标签的 label 与 policyName 与 `policies::*::name()` 逐项对应；
 *    [G2] `makeActivation(k)` 造出来的层，前向/反向与**直接构造的类**逐位相同
 *         （bit-exact：`memcmp`，不是容差比较 —— 这条正是"表与 switch 逐位相同"）；
 *    [G3] 未知序号：`makeActivation` 响亮抛 `std::invalid_argument`，而只读的
 *         `actKindName` 保持改动前的行为（返回 "?"、不抛）。
 */
static void testActSpecTable()
{
    std::printf("\n[G] C5: ActKind → 激活实现的函数表（switch 收成数据）\n");
    using RL::layers::ActKind;
    using RL::layers::actKindName;
    using RL::layers::actSpec;
    using RL::layers::makeActivation;
    namespace pol = RL::policies;

    struct Row
    {
        ActKind kind;
        const char *label;
        const char *policyName;
        const char *policyTagName;   /* policies::*::name() */
    };
    const Row rows[] = {
        { ActKind::Tanh, "Tanh", "tanh", pol::Tanh::name() },
        { ActKind::Relu, "Relu", "relu", pol::Relu::name() },
        { ActKind::Gelu, "Gelu", "gelu", pol::Gelu::name() },
        { ActKind::GeluErf, "GeluErf", "gelu-erf", pol::GeluErf::name() },
    };
    for (const Row &r : rows) {
        const RL::layers::ActSpec &sp = actSpec(r.kind);
        std::printf("    %-8s label=%-8s policyName=%-9s policies::name()=%s\n", r.label,
                    sp.label, sp.policyName, r.policyTagName);
        CHECK(std::strcmp(sp.label, r.label) == 0);
        CHECK(std::strcmp(sp.policyName, r.policyName) == 0);
        /* 表里的小写名必须与标签路径的名字一致（两条路只是大小写/连字符不同） */
        CHECK(std::strcmp(sp.policyName, r.policyTagName) == 0);
        /* actKindName 与 label 一致 */
        CHECK(std::strcmp(actKindName(r.kind), r.label) == 0);
    }

    /* [G2] 逐位对拍：表造出来的层 vs 直接构造的类 */
    {
        RL::Tensor x(RL::Shape{5, 3});
        unsigned s = 0x5EEDu;
        for (int64_t i = 0; i < x.numel(); ++i) {
            s = s * 1664525u + 1013904223u;
            x.data()[i] = (float)((double)((s >> 8) & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 2.0f;
        }
        RL::Tensor dy(RL::Shape{5, 3});
        for (int64_t i = 0; i < dy.numel(); ++i) {
            s = s * 1664525u + 1013904223u;
            dy.data()[i] = (float)((double)((s >> 8) & 0xFFFF) / 65536.0) - 0.5f;
        }
        struct Pair
        {
            ActKind kind;
            const char *label;
            RL::layers::iActivation *direct;
        };
        RL::layers::Tanh th;
        RL::layers::Relu rl;
        RL::layers::Gelu gl;
        RL::layers::GeluErf ge;
        const Pair pairs[] = {
            { ActKind::Tanh, "Tanh", &th },
            { ActKind::Relu, "Relu", &rl },
            { ActKind::Gelu, "Gelu", &gl },
            { ActKind::GeluErf, "GeluErf", &ge },
        };
        for (const Pair &p : pairs) {
            const std::unique_ptr<RL::layers::iActivation> viaTable = makeActivation(p.kind);
            const RL::Tensor yT = viaTable->forward(x);
            const RL::Tensor yD = p.direct->forward(x);
            const RL::Tensor dxT = viaTable->backward(dy);
            const RL::Tensor dxD = p.direct->backward(dy);
            const bool fwdSame =
                yT.numel() == yD.numel() &&
                std::memcmp(yT.data(), yD.data(), (std::size_t)yT.numel() * sizeof(float)) == 0;
            const bool bwdSame =
                dxT.numel() == dxD.numel() &&
                std::memcmp(dxT.data(), dxD.data(), (std::size_t)dxT.numel() * sizeof(float)) == 0;
            std::printf("    %-8s 前向逐位相同=%d 反向逐位相同=%d (y[0]=%.9g dx[0]=%.9g)\n",
                        p.label, (int)fwdSame, (int)bwdSame, (double)yT.data()[0],
                        (double)dxT.data()[0]);
            CHECK(fwdSame);
            CHECK(bwdSame);
        }
    }

    /* [G3] 越界：造对象响亮失败；只读的名字查询保持 "?" */
    {
        const ActKind bogus = (ActKind)97;
        bool thrown = false;
        try {
            (void)makeActivation(bogus);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        std::printf("    未知序号 97: makeActivation 抛异常=%d, actKindName=\"%s\"\n", (int)thrown,
                    actKindName(bogus));
        CHECK(thrown);
        CHECK(std::strcmp(actKindName(bogus), "?") == 0);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::policies 编译期标签 [S4] ====\n");
    testActivationTags();
    testGateTags();
    testReductionTags();
    testClipTags();
    testTaggedLayers();
    testNames();
    testActSpecTable();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
