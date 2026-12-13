/*
 * ============================================================================
 *  test_rlcore_seqtransformer.cpp - 完整序列 Transformer (M7)
 * ============================================================================
 *
 *  闸门（对应 rlcore/docs/seq_transformer_design.md §8 的那几条）:
 *    [1] **参数量与设计文档逐位对齐**: 生产口径 (stateDim=1710, seqLen=90, tokDim=64,
 *        heads=4, blocks=2, dff=192) 必须正好 91,731 个参数 —— 这个数在设计文档
 *        §4.1 的表里逐项列过, 对不上就说明某一层的形状错了。
 *    [2] 有限差分闸门: 输入梯度 + **全部 31 个参数张量各抽 3 个位置**
 *        (规则 4: 打印最坏点; 输入梯度只取 |dX| 最大的 8 个坐标, 理由见设计文档 §8
 *        粗取坐标会测到 float 差分的噪声地板)。
 *    [3] 不变量 A: 关位置嵌入 ⇒ 对 token **置换等变** (设计文档 §8 [2a])。
 *    [4] 不变量 B: 常量 token ⇒ 各 token 输出**逐位相同** (设计文档 §8 [2b])。
 *        这一条能区分"按行 softmax"与"全局 softmax" —— 后者会把它破坏掉。
 *    [5] 正对照: 开位置嵌入 ⇒ 置换**不**等变 (否则说明位置嵌入根本没生效)。
 *    [6] 错误路径: stateDim 不能被 seqLen 整除 / tokDim 不能被 heads 整除 /
 *        元素数不符 / 先 forward 才能 backward / 秩 > 2。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/seq_transformer.h"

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

static unsigned g_lcg = 20261210u;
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


/*
 *  C5-A5 之后 SeqTransformer 按激活标签模板化，运行期入口是装配层
 *  makeSeqTransformer(ActKind, …) -> unique_ptr<iLayer>。本套测试只要 iLayer 接口
 *  （paramCount/params/grads/forward/backward），所以这里统一走装配层再转成 iLayer&。
 */
static std::unique_ptr<iLayer> makeSeq(int stateDim, int seqLen, int tokDim, int heads, int blocks,
                                       int dff, bool usePos, ActKind kind, float eps, unsigned seed)
{
    return makeSeqTransformer(kind, stateDim, seqLen, tokDim, heads, blocks, dff, usePos, eps, seed);
}

/* ================= [1] 参数量与设计文档对齐 ================= */
static void testParamCount()
{
    std::printf("[1] 参数量与设计文档 §4.1 对齐\n");
    std::unique_ptr<iLayer> stOwn = makeSeq(1710, 90, 64, 4, 2, 192, true, ActKind::Gelu, 1e-5f, 1u);
    iLayer &st = *stOwn;
    const int64_t pc = st.paramCount();
    const int64_t expect = 91731;
    std::printf("  stateDim=1710 seqLen=90 tokDim=64 heads=4 blocks=2 dff=192 -> 参数 %lld"
                " (设计文档 %lld)\n", (long long)pc, (long long)expect);
    CHECK(pc == expect);
    CHECK(dynamic_cast<SeqTransformer<RL::policies::Gelu> &>(st).featDim() == 19);
    CHECK(st.params().size() == st.grads().size());
    /* 参数张量个数: embed(W,b) 2 + pos 1 + 2 块 × 16 + outProj(W,b) 2 = 37。
       每块 16 个 = ln1(γ,β) 2 + 注意力 8 (q/k/v/o 各 W+b, 设计文档 §4.1 的口径
       是 q/k/v **带 bias**) + FFN 4 (up W,b / down W,b) + ln2(γ,β) 2。 */
    std::printf("  参数张量个数=%d (期望 37)\n", (int)st.params().size());
    CHECK(st.params().size() == 37);
}

/* ================= [2] 有限差分闸门 ================= */
static void testFdGates()
{
    std::printf("[2] 有限差分闸门 (小配置: stateDim=12, seqLen=4, tokDim=8, heads=2,"
                " blocks=2, dff=6)\n");
    std::unique_ptr<iLayer> stOwn = makeSeq(12, 4, 8, 2, 2, 6, true, ActKind::Gelu, 1e-5f, 7u);
    iLayer &st = *stOwn;
    Tensor x{12};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

    st.zeroGrad();
    const Tensor y = st.forward(x);
    const Tensor dX = st.backward(y);              /* dL/dy = y (L = 0.5Σy²) */
    const double eps = 1e-3;
    const double atol = 2e-4, rel = 2e-2;

    /* --- 输入梯度: 只比 |解析| 最大的 8 个坐标 (设计文档 §8 的教训) --- */
    std::vector<float> num((std::size_t)x.numel(), 0.0f);
    for (int64_t i = 0; i < x.numel(); ++i) {
        const float orig = x.data()[i];
        x.data()[i] = orig + (float)eps;
        const double lp = lossOf(st.forward(x));
        x.data()[i] = orig - (float)eps;
        const double lm = lossOf(st.forward(x));
        x.data()[i] = orig;
        num[(std::size_t)i] = (float)((lp - lm) / (2.0 * eps));
    }
    std::vector<int64_t> order((std::size_t)x.numel());
    for (int64_t i = 0; i < x.numel(); ++i) { order[(std::size_t)i] = i; }
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return std::fabs((double)dX.data()[a]) > std::fabs((double)dX.data()[b]);
    });
    const int64_t kTop = (x.numel() < 8) ? x.numel() : 8;
    double worstIn = -1.0, waIn = 0.0, wbIn = 0.0;
    int64_t worstIdx = -1;
    for (int64_t k = 0; k < kTop; ++k) {
        const int64_t i = order[(std::size_t)k];
        const double av = dX.data()[i], bv = num[(std::size_t)i];
        const double scale = std::fabs(av) > std::fabs(bv) ? std::fabs(av) : std::fabs(bv);
        const double err = std::fabs(av - bv) / (atol + rel * scale);
        if (err > worstIn) { worstIn = err; worstIdx = i; waIn = av; wbIn = bv; }
    }
    std::printf("    dX(|最大| 8 个坐标) 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                (long long)worstIdx, waIn, wbIn, worstIn);
    CHECK(worstIn <= 1.0);

    /* --- 参数梯度: 每个张量抽 3 个位置 ---
     *
     *  ⚠ 判据里必须带**噪声地板**: 张量里多数坐标的解析梯度本来就接近 0, 那里的
     *  中心差分量的是 float32 的舍入噪声 (≈ |L|·4e-7/eps), 不是实现误差。设计文档
     *  §8 记的正是这个教训 (第一版把"随机坐标的相对误差"当成了实现误差, 长期悬在
     *  6.3e-3, 同一批解析梯度只有末位在变)。所以这里用
     *      err = |解析 − 差分| / (atol + rel·max|·| + noise)
     *  并把 noise 与最坏点一起打出来。 */
    st.zeroGrad();
    const Tensor y2 = st.forward(x);
    (void)st.backward(y2);
    const double Lbase = lossOf(y2);
    const double noise = std::fabs(Lbase) * 4e-7 / eps;
    std::vector<Tensor> snap;
    for (Tensor *g : st.grads()) { snap.push_back(g->clone()); }

    std::vector<Tensor *> ps = st.params();
    double worstParam = -1.0;
    int64_t worstTensor = -1;
    double waP = 0.0, wbP = 0.0;
    for (std::size_t pi = 0; pi < ps.size(); ++pi) {
        Tensor &p = *ps[pi];
        const Tensor backup = p.clone();
        const int64_t step = (p.numel() > 3) ? (p.numel() / 3) : 1;
        for (int64_t i = 0; i < p.numel(); i += step) {
            const float orig = p.data()[i];
            p.data()[i] = orig + (float)eps;
            const double lp = lossOf(st.forward(x));
            p.data()[i] = orig - (float)eps;
            const double lm = lossOf(st.forward(x));
            p.data()[i] = orig;
            const double ana = snap[pi].data()[i];
            const double nv = (lp - lm) / (2.0 * eps);
            const double scale = std::fabs(ana) > std::fabs(nv) ? std::fabs(ana) : std::fabs(nv);
            const double err = std::fabs(ana - nv) / (atol + rel * scale + noise);
            if (err > worstParam) {
                worstParam = err; worstTensor = (int64_t)pi; waP = ana; wbP = nv;
            }
        }
        p = backup;
    }
    std::printf("    g_param(%d 个张量 × 3 点, L=%.6g, 噪声地板=%.2e) 最坏张量 #%lld "
                "解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                (int)ps.size(), Lbase, noise, (long long)worstTensor, waP, wbP, worstParam);
    CHECK(worstParam <= 1.0);
}

/* ================= [3][4][5] 不变量 ================= */
static void testInvariants()
{
    const int T = 4, F = 3;          /* stateDim = 12 */
    const int stateDim = T * F;

    /* ---- [3] 关位置嵌入 ⇒ 置换等变 ---- */
    std::printf("[3] 关位置嵌入 ⇒ 对 token 置换等变\n");
    {
        std::unique_ptr<iLayer> stOwn = makeSeq(stateDim, T, 8, 2, 2, 6, /*usePos=*/false, ActKind::Gelu, 1e-5f, 11u);
        iLayer &st = *stOwn;
        Tensor x{stateDim};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        /* 置换 perm: 把 token t 搬到槽 perm[t]; t=4 时 (3t+1)%4 是双射 */
        int perm[8];
        for (int t = 0; t < T; ++t) { perm[t] = (3 * t + 1) % T; }
        Tensor x2{stateDim};
        for (int f = 0; f < F; ++f) {
            for (int t = 0; t < T; ++t) {
                x2.data()[(std::size_t)f * T + perm[t]] = x.data()[(std::size_t)f * T + t];
            }
        }
        const Tensor y1 = st.forward(x);
        const Tensor y2 = st.forward(x2);
        double maxDiff = 0.0, maxAbs = 0.0;
        for (int f = 0; f < F; ++f) {
            for (int t = 0; t < T; ++t) {
                const double a = y1.data()[(std::size_t)f * T + t];
                const double b = y2.data()[(std::size_t)f * T + perm[t]];
                maxDiff = std::fmax(maxDiff, std::fabs(a - b));
                maxAbs = std::fmax(maxAbs, std::fabs(a));
            }
        }
        const double relDiff = (maxAbs > 0.0) ? (maxDiff / maxAbs) : maxDiff;
        std::printf("  |Δ|=%.3e  相对=%.3e  (阈值 1e-4)\n", maxDiff, relDiff);
        CHECK(relDiff <= 1e-4);
    }

    /* ---- [4] 常量 token ⇒ 各 token 输出逐位相同 ---- */
    std::printf("[4] 常量 token ⇒ 输出逐位相同 (按行 softmax 的判别式)\n");
    {
        std::unique_ptr<iLayer> stOwn = makeSeq(stateDim, T, 8, 2, 2, 6, /*usePos=*/false, ActKind::Gelu, 1e-5f, 12u);
        iLayer &st = *stOwn;
        Tensor x{stateDim};
        for (int f = 0; f < F; ++f) {
            const float v = nextRand(-1.0f, 1.0f);
            for (int t = 0; t < T; ++t) { x.data()[(std::size_t)f * T + t] = v; }
        }
        const Tensor y = st.forward(x);
        bool allSame = true;
        double maxDiff = 0.0;
        for (int f = 0; f < F; ++f) {
            const float ref = y.data()[(std::size_t)f * T + 0];
            for (int t = 1; t < T; ++t) {
                const float v = y.data()[(std::size_t)f * T + t];
                if (std::memcmp(&v, &ref, 4) != 0) {
                    allSame = false;
                    maxDiff = std::fmax(maxDiff, std::fabs((double)v - (double)ref));
                }
            }
        }
        std::printf("  逐位相同=%s  最大差=%.3e\n", allSame ? "是" : "否", maxDiff);
        CHECK(allSame);
    }

    /* ---- [5] 正对照: 开位置嵌入 ⇒ 置换不等变 ---- */
    std::printf("[5] 正对照: 开位置嵌入 ⇒ 置换不等变\n");
    {
        std::unique_ptr<iLayer> stOwn = makeSeq(stateDim, T, 8, 2, 2, 6, /*usePos=*/true, ActKind::Gelu, 1e-5f, 13u);
        iLayer &st = *stOwn;
        Tensor x{stateDim};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        int perm[8];
        for (int t = 0; t < T; ++t) { perm[t] = (3 * t + 1) % T; }
        Tensor x2{stateDim};
        for (int f = 0; f < F; ++f) {
            for (int t = 0; t < T; ++t) {
                x2.data()[(std::size_t)f * T + perm[t]] = x.data()[(std::size_t)f * T + t];
            }
        }
        const Tensor y1 = st.forward(x);
        const Tensor y2 = st.forward(x2);
        double maxDiff = 0.0;
        for (int f = 0; f < F; ++f) {
            for (int t = 0; t < T; ++t) {
                const double a = y1.data()[(std::size_t)f * T + t];
                const double b = y2.data()[(std::size_t)f * T + perm[t]];
                maxDiff = std::fmax(maxDiff, std::fabs(a - b));
            }
        }
        std::printf("  置换后最大差=%.3e (必须 > 0)\n", maxDiff);
        CHECK(maxDiff > 1e-6);
    }
}

/* ================= [6] 错误路径 ================= */
static void testErrors()
{
    std::printf("[6] 错误路径\n");
    CHECK_THROWS((makeSeqTransformer(ActKind::Gelu, 13, 4, 8, 2, 1)), std::invalid_argument);   /* 13 % 4 != 0 */
    CHECK_THROWS((makeSeqTransformer(ActKind::Gelu, 12, 4, 8, 3, 1)), std::invalid_argument);   /* 8 % 3 != 0 */
    CHECK_THROWS((makeSeqTransformer(ActKind::Gelu, 0, 4, 8, 2, 1)), std::invalid_argument);
    CHECK_THROWS((makeSeqTransformer(ActKind::Gelu, 12, 0, 8, 2, 1)), std::invalid_argument);
    CHECK_THROWS((makeSeqTransformer(ActKind::Gelu, 12, 4, 8, 2, 0)), std::invalid_argument);

    std::unique_ptr<iLayer> stOwn = makeSeq(12, 4, 8, 2, 1, 6, true, ActKind::Gelu, 1e-5f, 21u);
    iLayer &st = *stOwn;
    Tensor wrong{11};
    wrong.fill(0.0f);
    CHECK_THROWS(st.forward(wrong), std::invalid_argument);
    Tensor rank3{1, 1, 12};
    rank3.fill(0.0f);
    CHECK_THROWS(st.forward(rank3), std::invalid_argument);
    Tensor good{12};
    good.fill(0.1f);
    const Tensor y = st.forward(good);
    Tensor badDy{11};
    badDy.fill(1.0f);
    CHECK_THROWS(st.backward(badDy), std::invalid_argument);
    CHECK(y.numel() == 12);

    std::unique_ptr<iLayer> freshOwn = makeSeq(12, 4, 8, 2, 1, 6, true, ActKind::Gelu, 1e-5f, 22u);
    iLayer &fresh = *freshOwn;
    CHECK_THROWS(fresh.backward(y), std::logic_error);

    /* (1,stateDim) 与 (stateDim,) 等价 */
    std::unique_ptr<iLayer> aOwn = makeSeq(12, 4, 8, 2, 1, 6, true, ActKind::Gelu, 1e-5f, 23u);
    iLayer &a = *aOwn;
    std::unique_ptr<iLayer> bOwn = makeSeq(12, 4, 8, 2, 1, 6, true, ActKind::Gelu, 1e-5f, 23u);
    iLayer &b = *bOwn;
    Tensor x2d{1, 12};
    for (int i = 0; i < 12; ++i) { x2d.data()[i] = 0.1f * (float)(i + 1); }
    Tensor x1d = x2d.view(RL::Shape{12});
    const Tensor y1 = a.forward(x1d);
    const Tensor y2 = b.forward(x2d);
    CHECK(y1.rank() == 1);
    CHECK(y2.rank() == 2);
    CHECK(std::memcmp(y1.data(), y2.data(), 12 * sizeof(float)) == 0);
}

int main()
{
    std::printf("==== RL::layers::SeqTransformer 闸门 (M7) ====\n");
    testParamCount();
    testFdGates();
    testInvariants();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
