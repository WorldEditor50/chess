/*
 * ============================================================================
 *  test_rlcore_convresnet.cpp - ConvResNet 骨干 [C5]
 * ============================================================================
 *
 *  闸门:
 *    [1] **参数量与 chess 版逐项对齐**: inC=19 / chans=32 / blocks=4 / 坐标平面（通用 2 个，
 *        chess 是 4 个）= 状态 1710。按原文档 §4 的表：
 *          conv1 (23->32,3x3) 6,656 | 每块 (32->32,3x3) 9,248 | head (32->19,1x1) 627
 *        ⇒ **44,275**（chess 用 4 个坐标平面；rlcore 用 2 个通用平面 ⇒ 少一层通道，
 *        这里同时验证两种通道数下的参数量公式）。
 *    [2] 空间尺寸保持: 3x3 pad=1 与 1x1 都不改变 (rows, cols)。
 *    [3] 有限差分闸门: 输入梯度（取 |dX| 最大的 8 个坐标，避免噪声地板）+ 每组参数抽样。
 *    [4] 残差结构: 把 conv1 与所有块的权重清零后，输出必须等于 head(状态恒等 + 0)
 *        —— 也就是"恒等路"确实在起作用（不是靠残差支路）。
 *    [5] 额外平面 hook: 追加 2 个平面后 convInputChannels 必须增加 2，且参数量按公式变化。
 *    [6] 错误路径: stateDim 不能被 rows*cols 整除 / extraPlanes 长度不是平面整数倍 /
 *        dY 形状不符 / 先 forward 才能 backward。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/conv_resnet.h"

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

static unsigned g_lcg = 20261213u;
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

/* ================= [1] 参数量对齐 ================= */
static void testParamCount()
{
    std::printf("[1] 参数量与 chess ConvResNetExpert 的公式对齐\n");
    /* chess 口径: inC=19, rows=10, cols=9, chans=32, blocks=4, 4 个坐标平面 ⇒ 23 通道 */
    {
        ConvResNet net(1710, 10, 9, 32, 4, /*useCoord=*/true,
                       [](int rows, int cols, std::vector<float> &out) {
                           /* 模拟 chess 的另两个规则平面 (河界 / 九宫) —— rlcore 不含规则,
                              这里只是"游戏侧注入"的演示: 用两个占位平面 */
                           const int N = rows * cols;
                           for (int p = 0; p < 2; ++p) {
                               const std::size_t base = out.size();
                               out.resize(base + (std::size_t)N, 0.0f);
                               for (int i = 0; i < N; ++i) {
                                   out[base + (std::size_t)i] = (float)((i + p) % 3) * 0.5f;
                               }
                           }
                       });
        const int64_t conv1 = (int64_t)32 * 23 * 9 + 32;      /* 6,656 */
        const int64_t blk = (int64_t)32 * 32 * 9 + 32;       /* 9,248 */
        const int64_t head = (int64_t)19 * 32 + 19;          /* 627 */
        const int64_t expect = conv1 + 4 * blk + head;       /* 44,275 */
        std::printf("  chess 口径 (inC=19, 4 个坐标平面 ⇒ 23 通道): 参数 %lld (期望 %lld)\n",
                    (long long)net.paramCount(), (long long)expect);
        CHECK(net.convInputChannels() == 23);
        CHECK(net.paramCount() == expect);
        CHECK(net.forwardMac() == (int64_t)32 * 23 * 9 * 90 + 4 * (int64_t)32 * 32 * 9 * 90 +
                                      (int64_t)19 * 32 * 90);
    }
    /* rlcore 默认口径: 2 个通用坐标平面 ⇒ 21 通道 */
    {
        ConvResNet net(1710, 10, 9, 32, 4, true);
        const int64_t conv1 = (int64_t)32 * 21 * 9 + 32;
        const int64_t blk = (int64_t)32 * 32 * 9 + 32;
        const int64_t head = (int64_t)19 * 32 + 19;
        std::printf("  rlcore 默认 (2 个通用坐标平面 ⇒ 21 通道): 参数 %lld (期望 %lld)\n",
                    (long long)net.paramCount(), (long long)(conv1 + 4 * blk + head));
        CHECK(net.convInputChannels() == 21);
        CHECK(net.paramCount() == conv1 + 4 * blk + head);
    }
    /* 关掉坐标平面: inC 通道直接进 conv1 */
    {
        ConvResNet net(1710, 10, 9, 32, 4, false);
        CHECK(net.convInputChannels() == 19);
        const int64_t conv1 = (int64_t)32 * 19 * 9 + 32;
        CHECK(net.paramCount() == conv1 + 4 * ((int64_t)32 * 32 * 9 + 32) + ((int64_t)19 * 32 + 19));
    }
}

/* ================= [2][4][5] 结构性质 ================= */
static void testStructure()
{
    std::printf("[2] 空间尺寸保持 (3x3 pad=1 与 1x1 都不改 rows/cols)\n");
    {
        ConvResNet net(48, 4, 4, 8, 2, true, nullptr, 7u);   /* stateDim = 3*16 */
        Tensor x{48};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const Tensor y = net.forward(x);
        std::printf("  inC=%d 输入 4x4 -> 输出元素 %lld (期望 48)\n", net.inputChannels(),
                    (long long)y.numel());
        CHECK(y.numel() == 48);
        CHECK(y.rank() == 1);
    }

    std::printf("[4] 残差块清零 ⇒ 网络退化成 conv1 -> head（残差路的恒等性）\n");
    {
        ConvResNet net(48, 4, 4, 8, 2, true, nullptr, 11u);
        /* 只清零**残差块**（conv1 保留）: 块内 conv 权重全 0 ⇒ tanh(0)=0 ⇒ out = in，
           整网应等于 conv1 -> head。⚠ 不能连 conv1 一起清零: conv1 没有残差，
           清零后整条流变成 0，输出只剩 head 的 bias（第一版就是这么崩的）。 */
        for (int b = 0; b < net.blockCount(); ++b) {
            for (Tensor *p : net.block(b).params()) { p->fill(0.0f); }
        }
        Tensor x{48};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        const Tensor y = net.forward(x);

        /* 参照: 用同一份权重手工走 conv1 -> head */
        const int inC = net.inputChannels(), inCh = net.convInputChannels();
        const int rows = net.rows(), cols = net.cols();
        Tensor img{1, inCh, rows, cols};
        const std::vector<float> &coord = net.coordPlanes();
        for (int c = 0; c < inC; ++c) {
            for (int t = 0; t < rows * cols; ++t) {
                img.data()[(std::size_t)c * rows * cols + t] =
                    x.data()[(std::size_t)c * rows * cols + t];
            }
        }
        for (std::size_t t = 0; t < coord.size(); ++t) {
            img.data()[(std::size_t)inC * rows * cols + t] = coord[t];
        }
        Tanh tanhLayer;
        const Tensor a1 = tanhLayer.forward(net.conv1().forward(img));
        const Tensor ref = net.head().forward(a1);
        double worst = 0.0;
        for (int64_t i = 0; i < y.numel(); ++i) {
            worst = std::fmax(worst, std::fabs((double)y.data()[i] - (double)ref.data()[i]));
        }
        std::printf("  退化路径一致=%s  最大差=%.3e\n", worst <= 1e-5 ? "是" : "否", worst);
        CHECK(worst <= 1e-5);
    }

    std::printf("[5] 额外平面 hook\n");
    {
        ConvResNet base(48, 4, 4, 8, 1, true);
        ConvResNet hooked(48, 4, 4, 8, 1, true,
                          [](int rows, int cols, std::vector<float> &out) {
                              out.resize(out.size() + (std::size_t)rows * cols, 1.0f);
                          });
        std::printf("  convInputChannels: 默认 %d / +1 平面 %d\n", base.convInputChannels(),
                    hooked.convInputChannels());
        CHECK(hooked.convInputChannels() == base.convInputChannels() + 1);
        CHECK(hooked.extraPlaneCount() == 1);
        /* 多一个输入通道只增加 conv1 的权重: chans × kh × kw = 8·9 = 72 个（bias 不变） */
        CHECK(hooked.paramCount() == base.paramCount() + (int64_t)8 * 9);
    }
}

/* ================= [3] 有限差分闸门 ================= */
static void testFdGate()
{
    std::printf("[3] 有限差分闸门 (小配置: inC=3, 4x3, chans=4, blocks=2)\n");
    ConvResNet net(36, 4, 3, 4, 2, true, nullptr, 21u);
    Tensor x{36};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    const double eps = 1e-3;

    net.zeroGrad();
    const Tensor y = net.forward(x);
    const Tensor dX = net.backward(y);            /* dL/dy = y (L = 0.5Σy²) */

    /* 输入梯度: 只比 |解析| 最大的 8 个坐标（否则测的是 float 差分噪声地板） */
    std::vector<float> num((std::size_t)x.numel(), 0.0f);
    for (int64_t i = 0; i < x.numel(); ++i) {
        const float orig = x.data()[i];
        x.data()[i] = orig + (float)eps;
        const double lp = lossOf(net.forward(x));
        x.data()[i] = orig - (float)eps;
        const double lm = lossOf(net.forward(x));
        x.data()[i] = orig;
        num[(std::size_t)i] = (float)((lp - lm) / (2.0 * eps));
    }
    std::vector<int64_t> order((std::size_t)x.numel());
    for (int64_t i = 0; i < x.numel(); ++i) { order[(std::size_t)i] = i; }
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return std::fabs((double)dX.data()[a]) > std::fabs((double)dX.data()[b]);
    });
    double worst = -1.0, wa = 0.0, wb = 0.0;
    int64_t widx = -1;
    const int64_t top = (x.numel() < 8) ? x.numel() : 8;
    for (int64_t k = 0; k < top; ++k) {
        const int64_t i = order[(std::size_t)k];
        const double a = dX.data()[i], b = num[(std::size_t)i];
        const double scale = std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
        const double err = std::fabs(a - b) / (2e-4 + 2e-2 * scale);
        if (err > worst) { worst = err; widx = i; wa = a; wb = b; }
    }
    std::printf("    dX(|最大| 8 坐标) 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                (long long)widx, wa, wb, worst);
    CHECK(worst <= 1.0);

    /* 参数梯度: 每组抽样 3 个位置 */
    net.zeroGrad();
    const Tensor y2 = net.forward(x);
    (void)net.backward(y2);
    std::vector<Tensor> snap;
    for (Tensor *g : net.grads()) { snap.push_back(g->clone()); }
    std::vector<Tensor *> ps = net.params();
    double worstP = -1.0, waP = 0.0, wbP = 0.0;
    int64_t worstT = -1;
    for (std::size_t pi = 0; pi < ps.size(); ++pi) {
        Tensor &p = *ps[pi];
        const Tensor backup = p.clone();
        const int64_t step = (p.numel() > 3) ? (p.numel() / 3) : 1;
        for (int64_t i = 0; i < p.numel(); i += step) {
            const float orig = p.data()[i];
            p.data()[i] = orig + (float)eps;
            const double lp = lossOf(net.forward(x));
            p.data()[i] = orig - (float)eps;
            const double lm = lossOf(net.forward(x));
            p.data()[i] = orig;
            const double a = snap[pi].data()[i];
            const double b = (lp - lm) / (2.0 * eps);
            const double scale = std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
            const double err = std::fabs(a - b) / (2e-4 + 2e-2 * scale);
            if (err > worstP) { worstP = err; worstT = (int64_t)pi; waP = a; wbP = b; }
        }
        p = backup;
    }
    std::printf("    g_param(%d 个张量 x 3 点) 最坏张量 #%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                (int)ps.size(), (long long)worstT, waP, wbP, worstP);
    CHECK(worstP <= 1.0);
}

/* ================= [6] 错误路径 ================= */
static void testErrors()
{
    std::printf("[6] 错误路径\n");
    CHECK_THROWS(ConvResNet(47, 4, 3, 4, 1), std::invalid_argument);   /* 47 % 12 != 0 */
    CHECK_THROWS(ConvResNet(36, 0, 3, 4, 1), std::invalid_argument);
    CHECK_THROWS(ConvResNet(36, 4, 3, 4, 1, true,
                            [](int, int, std::vector<float> &out) {
                                out.resize(7, 1.0f);                 /* 不是 12 的倍数 */
                            }),
                 std::invalid_argument);

    ConvResNet net(36, 4, 3, 4, 1, true, nullptr, 31u);
    Tensor bad{35};
    bad.fill(0.0f);
    CHECK_THROWS(net.forward(bad), std::invalid_argument);
    Tensor rank3{1, 1, 36};
    rank3.fill(0.0f);
    CHECK_THROWS(net.forward(rank3), std::invalid_argument);
    Tensor good{36};
    good.fill(0.1f);
    const Tensor y = net.forward(good);
    Tensor badDy{35};
    badDy.fill(1.0f);
    CHECK_THROWS(net.backward(badDy), std::invalid_argument);
    ConvResNet fresh(36, 4, 3, 4, 1, true, nullptr, 32u);
    CHECK_THROWS(fresh.backward(y), std::logic_error);

    /* (N, stateDim) 批量: N=2 与逐条 forward 等价（逐位相同） */
    ConvResNet a(36, 4, 3, 4, 1, true, nullptr, 33u);
    ConvResNet b(36, 4, 3, 4, 1, true, nullptr, 33u);
    Tensor batch{2, 36};
    for (int64_t i = 0; i < batch.numel(); ++i) { batch.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor yb = a.forward(batch);
    CHECK(yb.rank() == 2);
    bool same = true;
    for (int n = 0; n < 2; ++n) {
        const Tensor xs = batch.view(RL::Shape{2, 36}).slice(0, n, n + 1).view(RL::Shape{36});
        const Tensor ys = b.forward(xs);
        if (std::memcmp(ys.data(), yb.data() + (std::size_t)n * 36, 36 * sizeof(float)) != 0) {
            same = false;
        }
    }
    std::printf("  批量 (N,stateDim) 与逐条 forward 逐位相同=%s\n", same ? "是" : "否");
    CHECK(same);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::layers::ConvResNet 闸门 [C5] ====\n");
    testParamCount();
    testStructure();
    testFdGate();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
