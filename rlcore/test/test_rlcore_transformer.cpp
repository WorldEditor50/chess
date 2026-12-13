/*
 * ============================================================================
 *  test_rlcore_transformer.cpp - FFN / Transformer / 因果掩码 / LayerNorm 3-D
 * ============================================================================
 *
 *  闸门:
 *    [A] LayerNorm 秩扩展的正确性: (B,T,D) 与把它摊平成 (B*T,D) 的结果**逐位相同**
 *        （摊平实现 vs "专门为 3-D 再写一份" 是两种走法, 这里钉住前者与逐行定义一致）。
 *    [B] FFN 有限差分闸门 (输入梯度 + 采样参数梯度)。
 *    [C] Transformer 有限差分闸门 (pre-LN + 两条残差): 输入梯度 + 四个子层各采样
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
#include "layers/ffn.h"            /* C5-A1: FeedForward<Act> 搬到这里 */
#include "layers/layernorm.h"
#include "layers/transformer.h"
#include "layers/transformer_encoder.h"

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

/*
 *  FD 判据必须带**噪声地板**: 梯度接近 0 的坐标上，中心差分量的是 float32 舍入噪声
 *  （≈ |L|·4e-7/eps），不是实现误差。深一点的网络（本文件的完整编码器 L=2 层）|L| 更大，
 *  没有这一项就会把"解析≈0、差分≈3e-4"的格子判成错（seq_transformer 的测试早就记过
 *  这条教训，这里把它变成这个文件的共用判据）。
 */
static Worst compareVec(const char *what, const float *a, const float *b, int64_t n,
                        double atol, double rel, double noise = 0.0)
{
    Worst w;
    for (int64_t i = 0; i < n; ++i) {
        const double av = a[i], bv = b[i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double tol = atol + rel * scale + noise;
        const double err = (tol > 0.0) ? (std::fabs(av - bv) / tol) : 0.0;
        if (err > w.maxErr) { w.maxErr = err; w.idx = i; w.a = av; w.b = bv; }
    }
    std::printf("    %-14s 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol%s)\n", what,
                (long long)w.idx, w.a, w.b, w.maxErr,
                noise > 0.0 ? ", 含噪声地板" : "");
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
    const double L0 = lossOf(y);
    const double noise0 = std::fabs(L0) * 4e-7 / eps;   /* 差分噪声地板 (见 compareVec 的说明) */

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
    const Worst wd = compareVec("dX", dX.data(), num.data(), x.numel(), 2e-4, 2e-2, noise0);
    CHECK(wd.maxErr <= 1.0);

    if (!sampleParams) { return; }

    /* 参数梯度: 重新算一遍解析值并快照, 然后对每个参数张量抽 3 个位置做差分 */
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    (void)layer.backward(y2);
    const double Lbase = lossOf(y2);
    const double noise = std::fabs(Lbase) * 4e-7 / eps;   /* float32 中心差分的噪声地板 */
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
        const Worst wp = compareVec(tag, ana.data(), nump.data(), (int64_t)ana.size(), 2e-4, 2e-2,
                                    noise);
        CHECK(wp.maxErr <= 1.0);
    }
}

static void testFfandBlockGates()
{
    std::printf("[B] FeedForward 有限差分闸门\n");
    {
        /* C5-A1: 激活在编译期由标签定死（原本是运行期 ActKind::Gelu） */
        FeedForward<RL::policies::Gelu> f(6, 5, 21u);
        Tensor x{2, 6};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate("FeedForward(6->5->6, Gelu)", f, x, 1e-3, true);
    }
    std::printf("[C] Transformer 有限差分闸门 (pre-LN, causal)\n");
    {
        Transformer<RL::policies::Gelu> blk(8, 2, 6, true, 1e-5f, 33u);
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
        std::unique_ptr<Transformer<RL::policies::Gelu>> blk(
            new Transformer<RL::policies::Gelu>(D, 2, 6, causal, 1e-5f, 44u));
        return blk;
    };

    for (const bool causal : { true, false }) {
        std::unique_ptr<Transformer<RL::policies::Gelu>> blk = build(causal);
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
    CHECK_THROWS((Transformer<RL::policies::Gelu>(8, 3)), std::invalid_argument);   /* 8 % 3 != 0 */
    CHECK_THROWS((FeedForward<RL::policies::Gelu>(0, 4)), std::invalid_argument);
    CHECK_THROWS((FeedForward<RL::policies::Gelu>(4, 0)), std::invalid_argument);

    Transformer<RL::policies::Relu> blk(8, 2, 6, true, 1e-5f, 55u);
    Tensor bad{8};                                     /* 秩 1 */
    CHECK_THROWS(blk.forward(bad), std::invalid_argument);
    Tensor good{1, 3, 8};
    good.fill(0.1f);
    const Tensor y = blk.forward(good);
    Tensor badDy{1, 2, 8};
    badDy.fill(1.0f);
    CHECK_THROWS(blk.backward(badDy), std::invalid_argument);
    CHECK(y.rank() == 3);

    Transformer<RL::policies::Relu> fresh(8, 2, 6, true, 1e-5f, 56u);
    CHECK_THROWS(fresh.backward(y), std::logic_error);   /* 先 forward 才能 backward */

    /* setCausal 可在构造后切换 (装配期用) */
    fresh.setCausal(false);
    CHECK(fresh.causal() == false);
    fresh.setCausal(true);
    CHECK(fresh.causal() == true);
    CHECK(fresh.attention().causal() == true);
}

/* ================= [G] 完整编码器 TransformerEncoder ================= */
/*
 *  C5-A4 之后 `TransformerEncoder` 按激活标签模板化，运行期入口是装配层
 *  `makeTransformerEncoder(ActKind, …) -> unique_ptr<iLayer>`。本套测试要拿
 *  具体类型的访问器（posLength / positional / positionalGrad），所以走装配层之后
 *  就地转回 `<policies::Gelu>` 那支 —— 转换失败就响亮抛（不静默回退）。
 */
static std::unique_ptr<TransformerEncoder<RL::policies::Gelu>> makeEnc(
    int dim, int heads, int layers, int ffn, ActKind kind, bool causal, bool usePos, bool finalNorm,
    float eps, unsigned seed)
{
    std::unique_ptr<iLayer> base = makeTransformerEncoder(kind, dim, heads, layers, ffn, causal,
                                                          usePos, finalNorm, eps, seed);
    TransformerEncoder<RL::policies::Gelu> *e =
        dynamic_cast<TransformerEncoder<RL::policies::Gelu> *>(base.get());
    if (e == nullptr) { throw std::runtime_error("makeEnc: 装配层给出的类型不符"); }
    base.release();
    return std::unique_ptr<TransformerEncoder<RL::policies::Gelu>>(e);
}

static void testEncoder()
{
    std::printf("[G] TransformerEncoder (完整编码器: 位置嵌入 + N 层 + 最终 LN)\n");
    const int D = 8, H = 2, L = 2, F = 6, T = 4;
    auto encOwn = makeEnc(D, H, L, F, ActKind::Gelu, /*causal=*/false, /*usePos=*/true,
                          /*finalNorm=*/true, 1e-5f, 91u);
    auto &enc = *encOwn;
    Tensor x{T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y = enc.forward(x);
    CHECK(y.rank() == 2);
    CHECK(enc.posLength() == T);

    /* 参数量: N 层 x (ln1 2D + attn(3D² + D²+D) + ffn(2D·F+D+F) + ln2 2D) + pos T·D + 最终 LN 2D */
    const int64_t perLayer = 2LL * D + (3LL * D * D) + (int64_t)D * D + D + (2LL * D * F + D + F) +
                             2LL * D;
    const int64_t expect = (int64_t)L * perLayer + (int64_t)T * D + 2LL * D;
    std::printf("  参数量 %lld (期望 %lld), 位置嵌入长度 %d\n", (long long)enc.paramCount(),
                (long long)expect, enc.posLength());
    CHECK(enc.paramCount() == expect);

    /* 关掉最终 LN ⇒ 少 2D 个参数 */
    auto noLnOwn = makeEnc(D, H, L, F, ActKind::Gelu, false, true, false, 1e-5f, 91u);
    auto &noLn = *noLnOwn;
    Tensor x2{T, D};
    x2.fill(0.5f);
    (void)noLn.forward(x2);
    CHECK(noLn.paramCount() == expect - 2LL * D);

    /* 序列长度变化必须响亮失败（位置嵌入长度固定） */
    Tensor xLong{5, D};
    xLong.fill(0.1f);
    CHECK_THROWS(enc.forward(xLong), std::invalid_argument);

    /* (T,D) 与 (1,T,D) 结果逐位相同 */
    auto aOwn = makeEnc(D, H, L, F, ActKind::Gelu, false, true, true, 1e-5f, 77u);
    auto &a = *aOwn;
    auto bOwn = makeEnc(D, H, L, F, ActKind::Gelu, false, true, true, 1e-5f, 77u);
    auto &b = *bOwn;
    Tensor x3{1, T, D};
    for (int64_t i = 0; i < x3.numel(); ++i) { x3.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y2d = a.forward(x3.view(RL::Shape{T, D}));
    const Tensor y3d = b.forward(x3);
    const bool sameShape = (y3d.rank() == 3) &&
                           std::memcmp(y2d.data(), y3d.data(),
                                       (std::size_t)y2d.numel() * sizeof(float)) == 0;
    std::printf("  (T,D) 与 (1,T,D) 逐位相同=%s\n", sameShape ? "是" : "否");
    CHECK(sameShape);

    /* 有限差分闸门: 输入梯度 + 抽样参数 + **位置嵌入梯度** */
    {
        auto eOwn = makeEnc(D, H, L, F, ActKind::Gelu, false, true, true, 1e-5f, 92u);
        auto &e = *eOwn;
        Tensor xx{T, D};
        for (int64_t i = 0; i < xx.numel(); ++i) { xx.data()[i] = nextRand(-1.0f, 1.0f); }
        fdGate("TransformerEncoder(d=8,L=2)", e, xx, 1e-3, true);
        e.zeroGrad();
        const Tensor y0 = e.forward(xx);
        (void)e.backward(y0);
        const Tensor snapPos = e.positionalGrad()->clone();
        Tensor &posT = e.positional();
        const Tensor backup = posT.clone();
        double worst = 0.0;
        const int64_t step = (posT.numel() > 6) ? (posT.numel() / 6) : 1;
        const double Lbase = lossOf(e.forward(xx));
        const double noise = std::fabs(Lbase) * 4e-7 / 1e-3;
        for (int64_t i = 0; i < posT.numel(); i += step) {
            const float orig = posT.data()[i];
            posT.data()[i] = orig + 1e-3f;
            const double lp = lossOf(e.forward(xx));
            posT.data()[i] = orig - 1e-3f;
            const double lm = lossOf(e.forward(xx));
            posT.data()[i] = orig;
            const double ana = snapPos.data()[i];
            const double num = (lp - lm) / (2.0 * 1e-3);
            const double scale = std::fabs(ana) > std::fabs(num) ? std::fabs(ana) : std::fabs(num);
            worst = std::fmax(worst, std::fabs(ana - num) / (2e-4 + 2e-2 * scale + noise));
        }
        posT = backup;
        std::printf("    位置嵌入梯度 抽样 最坏 err=%.2e tol\n", worst);
        CHECK(worst <= 1.0);
    }

    /* 因果性（完整编码器层面） */
    {
        auto cOwn = makeEnc(D, H, L, F, ActKind::Gelu, /*causal=*/true, true, true, 1e-5f, 93u);
        auto &c = *cOwn;
        Tensor xx{T, D};
        for (int64_t i = 0; i < xx.numel(); ++i) { xx.data()[i] = nextRand(-1.0f, 1.0f); }
        const Tensor y0 = c.forward(xx);
        Tensor x2b = xx.clone();
        for (int j = 0; j < D; ++j) {
            x2b.data()[(std::size_t)(T - 1) * D + j] += 0.4f + 0.25f * (float)(j % 3);
        }
        const Tensor y1 = c.forward(x2b);
        const bool same0 = std::memcmp(y0.data(), y1.data(), (std::size_t)D * sizeof(float)) == 0;
        const bool lastChanged = std::memcmp(y0.data() + (std::size_t)(T - 1) * D,
                                             y1.data() + (std::size_t)(T - 1) * D,
                                             (std::size_t)D * sizeof(float)) != 0;
        std::printf("  causal: y[t=0] 不变=%s, y[t=%d] 变化=%s\n", same0 ? "是" : "否", T - 1,
                    lastChanged ? "是" : "否");
        CHECK(same0);
        CHECK(lastChanged);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::layers Transformer 组件闸门 (FFN / 单层 / 完整编码器) ====\n");
    testLayerNorm3d();
    testFfandBlockGates();
    testCausalMask();
    testEncoder();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
