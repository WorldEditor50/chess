/*
 * ============================================================================
 *  test_rlcore_tokenmoe.cpp - Token 级 MoE FFN [C7]
 * ============================================================================
 *
 *  闸门:
 *    [1] 参数量公式: 门控 E·D + E；每专家 (D·dff + dff + dff·D + D)
 *    [2] 路由不变量: topK=1 时**每个 token 只用一个专家**（本批 token 用量之和 = T·k）；
 *        topK>=E 时退化成"全算"（每个 token 都用全部专家）。
 *    [3] 有限差分闸门: 输入梯度 + 门控 (Wg/bg) + 一个专家参数抽样。
 *    [4] 负载均衡: loss-free 偏置只改 top-k 选择、不改输出；aux 梯度只进门控参数
 *        （专家参数梯度必须保持 0）。
 *    [5] 接入 TransformerEncoder: tokenMoEExperts>0 时每层 FFN 换成 TokenMoEFFN，
 *        整编码器过 FD 闸门（这是"换 FFN 是唯一变量"的端到端证据）。
 *    [6] 错误路径: dim/experts 非法、末维不符、先 forward 才能 backward。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/token_moe.h"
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

static unsigned g_lcg = 20261214u;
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

/* ================= [1][2] 参数量与路由不变量 ================= */
static void testParamsAndRouting()
{
    std::printf("[1] 参数量公式\n");
    const int D = 8, dff = 6, E = 4;
    TokenMoEFFN<RL::policies::Gelu> moe(D, dff, E, 1, 5u);
    const int64_t gate = (int64_t)E * D + E;
    const int64_t perExp = (int64_t)D * dff + dff + (int64_t)dff * D + D;
    std::printf("  D=%d dff=%d E=%d: 参数 %lld (期望 %lld)\n", D, dff, E,
                (long long)moe.paramCount(), (long long)(gate + E * perExp));
    CHECK(moe.paramCount() == gate + E * perExp);

    std::printf("[2] 路由不变量\n");
    {
        const int T = 16;
        TokenMoEFFN<RL::policies::Gelu> m(D, dff, E, 1, 6u);
        Tensor x{T, D};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        (void)m.forward(x);
        std::vector<long long> usage;
        m.usageSnapshot(usage);
        long long sum = 0;
        for (long long u : usage) { sum += u; }
        std::printf("  topK=1: 用量之和 %lld (期望 %d), 直方图 [%lld %lld %lld %lld]\n", sum, T,
                    usage[0], usage[1], usage[2], usage[3]);
        CHECK(sum == T);
        CHECK(m.batchTokenCount() == T);
    }
    {
        const int T = 16;
        TokenMoEFFN<RL::policies::Gelu> m(D, dff, E, E, 7u);   /* topK >= E ⇒ 全算 */
        Tensor x{T, D};
        for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
        (void)m.forward(x);
        std::vector<long long> usage;
        m.usageSnapshot(usage);
        long long sum = 0;
        for (long long u : usage) { sum += u; }
        std::printf("  topK=E: 用量之和 %lld (期望 %d)\n", sum, T * E);
        CHECK(sum == (long long)T * E);
        CHECK(m.topK() == E);
    }
}

/* ================= [3] 有限差分闸门 ================= */
static void fdGate(const char *label, iLayer &layer, Tensor x, double eps)
{
    std::printf("  [gate] %-28s paramCount=%lld\n", label, (long long)layer.paramCount());
    layer.zeroGrad();
    const Tensor y = layer.forward(x);
    const Tensor dX = layer.backward(y);
    const double L0 = lossOf(y);
    const double noise = std::fabs(L0) * 4e-7 / eps;   /* float32 差分噪声地板 */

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
    double worst = -1.0, wa = 0.0, wb = 0.0;
    int64_t widx = -1;
    for (int64_t i = 0; i < x.numel(); ++i) {
        const double a = dX.data()[i], b = num[(std::size_t)i];
        const double scale = std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
        const double err = std::fabs(a - b) / (2e-4 + 2e-2 * scale + noise);
        if (err > worst) { worst = err; widx = i; wa = a; wb = b; }
    }
    std::printf("    dX 最坏点 idx=%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n", (long long)widx, wa,
                wb, worst);
    CHECK(worst <= 1.0);

    /* 参数梯度抽样（含门控两个张量与至少一个专家张量） */
    layer.zeroGrad();
    const Tensor y2 = layer.forward(x);
    (void)layer.backward(y2);
    std::vector<Tensor> snap;
    for (Tensor *g : layer.grads()) { snap.push_back(g->clone()); }
    std::vector<Tensor *> ps = layer.params();
    double worstP = -1.0, waP = 0.0, wbP = 0.0;
    int64_t worstT = -1;
    for (std::size_t pi = 0; pi < ps.size(); ++pi) {
        Tensor &p = *ps[pi];
        const Tensor backup = p.clone();
        const int64_t step = (p.numel() > 3) ? (p.numel() / 3) : 1;
        for (int64_t i = 0; i < p.numel(); i += step) {
            const float orig = p.data()[i];
            p.data()[i] = orig + (float)eps;
            const double lp = lossOf(layer.forward(x));
            p.data()[i] = orig - (float)eps;
            const double lm = lossOf(layer.forward(x));
            p.data()[i] = orig;
            const double a = snap[pi].data()[i];
            const double b = (lp - lm) / (2.0 * eps);
            const double scale = std::fabs(a) > std::fabs(b) ? std::fabs(a) : std::fabs(b);
            const double err = std::fabs(a - b) / (2e-4 + 2e-2 * scale + noise);
            if (err > worstP) { worstP = err; worstT = (int64_t)pi; waP = a; wbP = b; }
        }
        p = backup;
    }
    std::printf("    g_param(%d 张量 x 3 点) 最坏张量 #%lld 解析=%.9g 差分=%.9g (err=%.2e tol)\n",
                (int)ps.size(), (long long)worstT, waP, wbP, worstP);
    CHECK(worstP <= 1.0);
}

static void testFdGate()
{
    std::printf("[3] 有限差分闸门 (D=6, dff=5, E=3, topK=1, T=4)\n");
    TokenMoEFFN<RL::policies::Gelu> moe(6, 5, 3, 1, 11u);
    Tensor x{4, 6};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    fdGate("TokenMoEFFN topK=1", moe, x, 1e-3);

    std::printf("  -- topK=2 也验一遍（表达式路径不同: 每个 token 两个专家）--\n");
    TokenMoEFFN<RL::policies::Gelu> moe2(6, 5, 3, 2, 12u);
    fdGate("TokenMoEFFN topK=2", moe2, x, 1e-3);
}

/* ================= [4] 负载均衡 ================= */
static void testBalancing()
{
    std::printf("[4] 负载均衡: loss-free 偏置不改输出；aux 梯度只进门控\n");
    const int D = 6, dff = 5, E = 3, T = 8;
    TokenMoEFFN<RL::policies::Gelu> moe(D, dff, E, 1, 13u);
    Tensor x{T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

    /* 偏置 = 0 时的输出 */
    moe.setLossFreeBias(false, 0.0f);
    moe.resetBatchStats();
    const Tensor y0 = moe.forward(x);
    moe.updateLossFreeBias();                 /* 关着 ⇒ 空操作 */
    std::vector<long long> u0;
    moe.usageSnapshot(u0);

    /* 打开偏置并人为把某个专家抬高 ⇒ top-k 选择变化，但"输出加权仍用 g"，
       所以只要选中集合不变，输出必须逐位相同。这里只验"偏置不进输出"这一半:
       把 rate 设为 0 (偏置保持 0) 后输出必须与 baseline 逐位相同。 */
    moe.setLossFreeBias(true, 0.0f);
    moe.resetBatchStats();
    const Tensor y1 = moe.forward(x);
    const bool same = std::memcmp(y0.data(), y1.data(), (std::size_t)y0.numel() * sizeof(float)) == 0;
    std::printf("  rate=0 时输出逐位相同=%s\n", same ? "是" : "否");
    CHECK(same);

    /* aux 梯度: 专家参数梯度必须保持 0（只进门控） */
    moe.zeroGrad();
    (void)moe.forward(x);
    std::vector<Tensor> before;
    for (Tensor *g : moe.grads()) { before.push_back(g->clone()); }
    moe.addAuxGradient(0.1f);
    /* grads[0]=Wg, grads[1]=bg 应有变化；其后的专家张量必须没变 */
    double gateDelta = 0.0, expDelta = 0.0;
    for (int64_t i = 0; i < moe.grads()[0]->numel(); ++i) {
        gateDelta += std::fabs((double)moe.grads()[0]->data()[i] - (double)before[0].data()[i]);
    }
    for (std::size_t gi = 2; gi < moe.grads().size(); ++gi) {
        for (int64_t i = 0; i < moe.grads()[gi]->numel(); ++i) {
            expDelta += std::fabs((double)moe.grads()[gi]->data()[i] - (double)before[gi].data()[i]);
        }
    }
    std::printf("  aux 后门控梯度变化量=%.3e, 专家梯度变化量=%.3e (必须为 0)\n", gateDelta, expDelta);
    CHECK(gateDelta > 0.0);
    CHECK(expDelta == 0.0);
    CHECK(moe.batchTokenCount() == 0);        /* addAuxGradient 之后批统计清零 */
}

/* ================= [4b] aux 梯度的独立参考 + 未初始化缓冲回归闸门 =================
 *
 *  为什么单列一组: `test_rlcore_gpu_token_moe` 的 aux 闸门拿**另一个实现**
 *  （CPU TokenMoEFFN ↔ 设备 DeviceTokenMoe）当参考，两个实现一起错时会一起"通过"。
 *  2026-12 的 T3 正是这样: 该测试约 1/6 概率失败（3/20），失败点固定在
 *  "aux 后 grad Wg"，而**错的是 CPU 参考侧**（读数 参考=8.89e+30 / 2.22e+05）。
 *  根因: `forward()` 里首次分配 `m_xSum` 时没有清零，直接 `+=` 累加进**未初始化**
 *  的堆内存；`addAuxGradient` 再用它算 xBar = xSum/T，于是 gWg += dz·xBarᵀ 带垃圾。
 *  本组闸门做两件事:
 *    1. 用**独立 double 标量路径**重算 aux 梯度（softmax/top-k/xBar 全部独立写一遍，
 *       不读任何缓存缓冲）——规则 4 要求参考实现是独立路径；
 *    2. **确定性地复现**未初始化读: 先造一个同配置实例并 forward（把它的 m_xSum
 *       写成非 0）, 销毁后立刻造新实例 —— 下一次同尺寸分配极可能拿到这块脏内存。
 *       (修复前该闸门读数: 实现=1.98e+15 vs 参考=-3.76e-04。)
 */
static void testAuxGradIndependentRef()
{
    std::printf("[4b] aux 梯度 ↔ 独立 double 参考（含未初始化缓冲回归闸门）\n");
    const int D = 8, dff = 12, E = 4, K = 2, T = 6;
    const float coef = 0.01f;

    /* --- 复现装置: 让同尺寸的堆块"脏"起来 --- */
    for (int i = 0; i < 8; ++i) {
        Tensor poison{RL::Shape{D}};
        poison.fill(1e30f);
    }
    {
        TokenMoEFFN<RL::policies::Gelu> scratch(D, dff, E, K, 7u);
        Tensor xp{T, D};
        for (int64_t i = 0; i < xp.numel(); ++i) { xp.data()[i] = 3.5f; }
        (void)scratch.forward(xp);     /* 它的 m_xSum 现在是 6·3.5 = 21.0 (非 0) */
    }

    TokenMoEFFN<RL::policies::Gelu> moe(D, dff, E, K, 7u);
    Tensor x{T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    moe.zeroGrad();
    (void)moe.forward(x);
    moe.addAuxGradient(coef);

    /* --- 独立参考 (double 标量路径; 不读 m_gate / m_xSum / m_usage) --- */
    const float *Wg = moe.params()[0]->data();   /* (E,D) */
    const float *bg = moe.params()[1]->data();   /* (E) */
    std::vector<double> xBar((std::size_t)D, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            xBar[(std::size_t)d] += (double)x.data()[(std::size_t)t * D + d];
        }
    }
    for (int d = 0; d < D; ++d) { xBar[(std::size_t)d] /= (double)T; }

    std::vector<double> pBar((std::size_t)E, 0.0);
    std::vector<long long> usage((std::size_t)E, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> g((std::size_t)E, 0.0);
        double mx = -1e300;
        for (int i = 0; i < E; ++i) {
            double z = (double)bg[i];
            for (int d = 0; d < D; ++d) {
                z += (double)x.data()[(std::size_t)t * D + d] * (double)Wg[(std::size_t)i * D + d];
            }
            g[(std::size_t)i] = z;
            if (z > mx) { mx = z; }
        }
        double sum = 0.0;
        for (int i = 0; i < E; ++i) {
            g[(std::size_t)i] = std::exp(g[(std::size_t)i] - mx);
            sum += g[(std::size_t)i];
        }
        for (int i = 0; i < E; ++i) {
            g[(std::size_t)i] /= sum;
            pBar[(std::size_t)i] += g[(std::size_t)i] / (double)T;
        }
        std::vector<char> taken((std::size_t)E, 0);   /* top-k: 严格 > ⇒ 并列取小下标 */
        for (int k = 0; k < K; ++k) {
            int best = -1;
            double bv = 0.0;
            for (int i = 0; i < E; ++i) {
                if (taken[(std::size_t)i]) { continue; }
                if (best < 0 || g[(std::size_t)i] > bv) { bv = g[(std::size_t)i]; best = i; }
            }
            taken[(std::size_t)best] = 1;
            usage[(std::size_t)best]++;
        }
    }
    const double total = (double)T * (double)K;
    std::vector<double> dz((std::size_t)E, 0.0);
    double dot = 0.0;
    for (int i = 0; i < E; ++i) {
        const double dP = (double)coef * (double)E * ((double)usage[(std::size_t)i] / total);
        dz[(std::size_t)i] = dP;
        dot += dP * pBar[(std::size_t)i];
    }
    for (int i = 0; i < E; ++i) {
        dz[(std::size_t)i] = pBar[(std::size_t)i] * (dz[(std::size_t)i] - dot);
    }

    /* --- 对拍 (打印最坏点的下标 + 两侧的值 + 判据 + 比值) --- */
    const Tensor &gWg = *moe.grads()[0];
    const Tensor &gbg = *moe.grads()[1];
    const double atol = 1e-6, rtol = 1e-4;
    double worst = -1.0;
    int wr = 0, wc = 0;
    float wg = 0.0f, wref = 0.0f;
    double wcrit = 0.0;
    for (int i = 0; i < E; ++i) {
        for (int d = 0; d < D; ++d) {
            const double ref = dz[(std::size_t)i] * xBar[(std::size_t)d];
            const double got = (double)gWg.data()[(std::size_t)i * D + d];
            const double diff = std::fabs(got - ref);
            const double crit = atol + rtol * std::max(std::fabs(got), std::fabs(ref));
            const double ratio = crit > 0.0 ? diff / crit : diff;
            if (ratio > worst) {
                worst = ratio;
                wr = i;
                wc = d;
                wg = (float)got;
                wref = (float)ref;
                wcrit = crit;
            }
        }
    }
    const bool wgOk = worst <= 1.0;
    std::printf("  [%s] aux grad Wg（独立参考） worst@(%d,%d): 实现=%.9g 参考=%.9g |D|=%.3g "
                "判据=%.3g 比值=%.2f\n",
                wgOk ? " OK " : "FAIL", wr, wc, (double)wg, (double)wref,
                std::fabs((double)wg - (double)wref), wcrit, worst);
    if (wgOk) { ++g_pass; } else { ++g_fail; }

    double worstB = -1.0;
    int wbi = 0;
    float wbg = 0.0f, wbref = 0.0f;
    double wbcrit = 0.0;
    for (int i = 0; i < E; ++i) {
        const double got = (double)gbg.data()[i];
        const double ref = dz[(std::size_t)i];
        const double diff = std::fabs(got - ref);
        const double crit = atol + rtol * std::max(std::fabs(got), std::fabs(ref));
        const double ratio = crit > 0.0 ? diff / crit : diff;
        if (ratio > worstB) {
            worstB = ratio;
            wbi = i;
            wbg = (float)got;
            wbref = (float)ref;
            wbcrit = crit;
        }
    }
    const bool bgOk = worstB <= 1.0;
    std::printf("  [%s] aux grad bg（独立参考） worst@%d: 实现=%.9g 参考=%.9g |D|=%.3g "
                "判据=%.3g 比值=%.2f\n",
                bgOk ? " OK " : "FAIL", wbi, (double)wbg, (double)wbref,
                std::fabs((double)wbg - (double)wbref), wbcrit, worstB);
    if (bgOk) { ++g_pass; } else { ++g_fail; }

    std::printf("  读数: xBar(参考) = [");
    for (int d = 0; d < D; ++d) {
        std::printf("%.6g%s", xBar[(std::size_t)d], (d + 1 == D) ? "]\n" : " ");
    }
    std::printf("  读数: dz(参考)   = [");
    for (int i = 0; i < E; ++i) { std::printf("%.6g%s", dz[(std::size_t)i], (i + 1 == E) ? "]\n" : " "); }
    CHECK(wgOk);
    CHECK(bgOk);
}

/* ================= [4c] D2''③: aux 损失值 + 逐 token 精确梯度 =================
 *
 *  `layers::Moe` 与 `TokenMoEFFN` 现在都有:
 *    * `auxLossValue()`  —— 回报 L_aux（原来只往梯度里注入、不回报数值）;
 *    * `addAuxGradient(c)` 返回 c·L_aux;
 *    * `setAuxGradientMode(ExactTokens)` —— 逐 token 精确梯度（默认 MeanField 不变）。
 *  这一节用**独立 double 标量路径**（自己算 logits/softmax/top-k）对拍两件事:
 *    值: L_aux = E·Σ f_i·P̄_i；梯度: dz_o = coef·(E/T)·p_o·(f_o − Σ_i f_i·p_i)。
 */
static void testAuxExactTokens()
{
    std::printf("[4c] D2''③: aux 损失值 + 逐 token 精确梯度（独立 double 参考）\n");
    const int D = 8, dff = 12, E = 4, K = 2, T = 6;
    const float coef = 0.05f;

    TokenMoEFFN<RL::policies::Gelu> moe(D, dff, E, K, 21u);
    CHECK(moe.auxExactMode() == TokenMoEFFN<RL::policies::Gelu>::AuxExactMode::MeanField);   /* 默认不变 */

    Tensor x{T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }

    /* ---- 独立参考: 逐 token logits/softmax/top-k ---- */
    const float *Wg = moe.params()[0]->data();
    const float *bg = moe.params()[1]->data();
    std::vector<std::vector<double>> P((std::size_t)T, std::vector<double>((std::size_t)E, 0.0));
    std::vector<long long> usage((std::size_t)E, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> g((std::size_t)E, 0.0);
        double mx = -1e300;
        for (int i = 0; i < E; ++i) {
            double z = (double)bg[i];
            for (int d = 0; d < D; ++d) {
                z += (double)x.data()[(std::size_t)t * D + d] * (double)Wg[(std::size_t)i * D + d];
            }
            g[(std::size_t)i] = z;
            if (z > mx) { mx = z; }
        }
        double sum = 0.0;
        for (int i = 0; i < E; ++i) { g[(std::size_t)i] = std::exp(g[(std::size_t)i] - mx); sum += g[(std::size_t)i]; }
        for (int i = 0; i < E; ++i) { P[(std::size_t)t][(std::size_t)i] = g[(std::size_t)i] / sum; }
        std::vector<char> taken((std::size_t)E, 0);
        for (int k = 0; k < K; ++k) {
            int best = -1;
            double bv = 0.0;
            for (int i = 0; i < E; ++i) {
                if (taken[(std::size_t)i]) { continue; }
                if (best < 0 || P[(std::size_t)t][(std::size_t)i] > bv) {
                    bv = P[(std::size_t)t][(std::size_t)i];
                    best = i;
                }
            }
            taken[(std::size_t)best] = 1;
            usage[(std::size_t)best]++;
        }
    }
    const double total = (double)T * (double)K;
    std::vector<double> f((std::size_t)E, 0.0), pBar((std::size_t)E, 0.0);
    for (int i = 0; i < E; ++i) { f[(std::size_t)i] = (double)usage[(std::size_t)i] / total; }
    for (int i = 0; i < E; ++i) {
        double s = 0.0;
        for (int t = 0; t < T; ++t) { s += P[(std::size_t)t][(std::size_t)i]; }
        pBar[(std::size_t)i] = s / (double)T;
    }
    double refLoss = 0.0;
    for (int i = 0; i < E; ++i) { refLoss += f[(std::size_t)i] * pBar[(std::size_t)i]; }
    refLoss *= (double)E;

    /* ---- 值 + 返回值 ---- */
    moe.zeroGrad();
    moe.resetBatchStats();
    (void)moe.forward(x);
    const float gotLoss = moe.auxLossValue();
    const float ret = moe.addAuxGradient(coef);
    std::printf("  L_aux: 实现=%.9g 参考=%.9g |Δ|=%.3e | 返回=%.9g (期望 %.9g) 选择计数",
                (double)gotLoss, refLoss, std::fabs((double)gotLoss - refLoss), (double)ret,
                (double)(coef * refLoss));
    for (int i = 0; i < E; ++i) { std::printf(" %lld", usage[(std::size_t)i]); }
    std::printf("\n");
    CHECK(std::fabs((double)gotLoss - refLoss) <= 1e-6 + 1e-5 * std::fabs(refLoss));
    CHECK(std::fabs((double)ret - (double)(coef * refLoss)) <=
          1e-6 + 1e-5 * std::fabs((double)ret));
    CHECK(refLoss > 1e-3);   /* 非退化 */

    /* ---- 逐 token 精确梯度 vs 独立手算 ---- */
    moe.zeroGrad();
    moe.setAuxGradientMode(TokenMoEFFN<RL::policies::Gelu>::AuxExactMode::ExactTokens);
    moe.resetBatchStats();
    (void)moe.forward(x);
    (void)moe.addAuxGradient(coef);
    std::vector<double> rW((std::size_t)E * (std::size_t)D, 0.0), rb((std::size_t)E, 0.0);
    const double scale = (double)coef * (double)E / (double)T;
    for (int t = 0; t < T; ++t) {
        double dot = 0.0;
        for (int i = 0; i < E; ++i) { dot += P[(std::size_t)t][(std::size_t)i] * f[(std::size_t)i]; }
        for (int o = 0; o < E; ++o) {
            const double dz =
                scale * P[(std::size_t)t][(std::size_t)o] * (f[(std::size_t)o] - dot);
            rb[(std::size_t)o] += dz;
            for (int d = 0; d < D; ++d) {
                rW[(std::size_t)o * D + d] += dz * (double)x.data()[(std::size_t)t * D + d];
            }
        }
    }
    const Tensor &gWg = *moe.grads()[0];
    const Tensor &gbg = *moe.grads()[1];
    double worstW = 0.0, worstB = 0.0;
    int wr = 0, wd = 0;
    float wa = 0.0f, wb2 = 0.0f;
    for (int i = 0; i < E; ++i) {
        for (int d = 0; d < D; ++d) {
            const double got = (double)gWg.data()[(std::size_t)i * D + d];
            const double want = rW[(std::size_t)i * D + d];
            const double crit = 1e-7 + 1e-5 * std::max(std::fabs(got), std::fabs(want));
            const double ratio = std::fabs(got - want) / crit;
            if (ratio > worstW) { worstW = ratio; wr = i; wd = d; wa = (float)got; wb2 = (float)want; }
        }
        {
            const double got = (double)gbg.data()[i];
            const double want = rb[(std::size_t)i];
            const double crit = 1e-7 + 1e-5 * std::max(std::fabs(got), std::fabs(want));
            worstB = std::max(worstB, std::fabs(got - want) / crit);
        }
    }
    std::printf("  逐token gWg 最坏点 (%d,%d): 实现=%.9g 参考=%.9g (判据比 %.2f) | gbg 最坏判据比 %.2f\n",
                wr, wd, (double)wa, (double)wb2, worstW, worstB);
    CHECK(worstW <= 1.0);
    CHECK(worstB <= 1.0);

    /* ---- 正对照: 平均场口径必须与逐 token 不同（否则两口径是同一份代码） ---- */
    moe.zeroGrad();
    moe.setAuxGradientMode(TokenMoEFFN<RL::policies::Gelu>::AuxExactMode::MeanField);
    moe.resetBatchStats();
    (void)moe.forward(x);
    (void)moe.addAuxGradient(coef);
    double maxDiff = 0.0;
    for (int i = 0; i < E; ++i) {
        for (int d = 0; d < D; ++d) {
            maxDiff = std::max(maxDiff, std::fabs((double)gWg.data()[(std::size_t)i * D + d] -
                                                  rW[(std::size_t)i * D + d]));
        }
    }
    std::printf("  口径差 max|g_meanfield − g_exact| = %.4g\n", maxDiff);
    CHECK(maxDiff > 1e-8);
}

/* ================= [5] 接入完整编码器 ================= */
static void testEncoderIntegration()
{
    std::printf("[5] TransformerEncoder + token MoE (每层 FFN 换成 TokenMoEFFN)\n");
    const int D = 8, H = 2, L = 2, F = 6, T = 4, E = 3;
    std::unique_ptr<iLayer> encBase = makeTransformerEncoder(
        ActKind::Gelu, D, H, L, F, /*causal=*/false, /*usePos=*/true, /*finalNorm=*/true, 1e-5f, 61u,
        /*attnBias=*/false, /*tokenMoEExperts=*/E, /*tokenMoETopK=*/1);
    auto &enc = dynamic_cast<TransformerEncoder<RL::policies::Gelu> &>(*encBase);
    CHECK(enc.tokenMoECount() == L);
    CHECK(enc.tokenMoEExperts() == E);
    std::printf("  tokenMoE 层数=%d, 每层专家=%d, topK=%d, 参数量=%lld\n", enc.tokenMoECount(),
                enc.tokenMoEExperts(), enc.tokenMoETopK(), (long long)enc.paramCount());

    Tensor x{T, D};
    for (int64_t i = 0; i < x.numel(); ++i) { x.data()[i] = nextRand(-1.0f, 1.0f); }
    fdGate("TransformerEncoder+TokenMoE", enc, x, 1e-3);

    /* 用量直方图: 每层、每 token 恰好 1 个专家 ⇒ 每层之和 = T
       （先 resetUsage: 上面的 FD 闸门跑了上百次 forward, 否则数的是那些累积） */
    enc.tokenMoEResetUsage();
    (void)enc.forward(x);
    std::vector<std::vector<long long>> usage;
    enc.tokenMoEUsage(usage);
    bool ok = usage.size() == (std::size_t)L;
    for (const auto &u : usage) {
        long long s = 0;
        for (long long v : u) { s += v; }
        if (s != T) { ok = false; }
    }
    std::printf("  每层用量之和都等于 T=%d: %s\n", T, ok ? "是" : "否");
    CHECK(ok);

    /* loss-free 偏置转发与 aux 转发不应崩，并且 aux 之后批统计归零 */
    enc.tokenMoESetLossFreeBias(true, 0.001f);
    enc.tokenMoEUpdateBias();
    enc.tokenMoEAddAux(0.0f);                 /* coef=0 ⇒ 梯度全 0，但仍会清零批统计 */
    std::vector<std::vector<long long>> usage2;
    enc.tokenMoEUsage(usage2);
    CHECK(usage2.size() == (std::size_t)L);
}

/* ================= [6] 错误路径 ================= */
static void testErrors()
{
    std::printf("[6] 错误路径\n");
    CHECK_THROWS(TokenMoEFFN<RL::policies::Gelu> (0, 6, 3, 1), std::invalid_argument);
    CHECK_THROWS(TokenMoEFFN<RL::policies::Gelu> (8, 6, 0, 1), std::invalid_argument);
    TokenMoEFFN<RL::policies::Gelu> moe(8, 6, 3, 1, 21u);
    Tensor bad{4, 7};
    bad.fill(0.0f);
    CHECK_THROWS(moe.forward(bad), std::invalid_argument);
    Tensor rank1{8};
    rank1.fill(0.0f);
    CHECK_THROWS(moe.forward(rank1), std::invalid_argument);
    Tensor good{4, 8};
    good.fill(0.5f);
    const Tensor y = moe.forward(good);
    Tensor badDy{4, 7};
    badDy.fill(1.0f);
    CHECK_THROWS(moe.backward(badDy), std::invalid_argument);
    TokenMoEFFN<RL::policies::Gelu> fresh(8, 6, 3, 1, 22u);
    CHECK_THROWS(fresh.backward(y), std::logic_error);

    /* (T,D) 与 (1,T,D) 等价 */
    TokenMoEFFN<RL::policies::Gelu> a(8, 6, 3, 2, 23u);
    TokenMoEFFN<RL::policies::Gelu> b(8, 6, 3, 2, 23u);
    Tensor x3{1, 4, 8};
    for (int64_t i = 0; i < x3.numel(); ++i) { x3.data()[i] = nextRand(-1.0f, 1.0f); }
    const Tensor y2 = a.forward(x3.view(RL::Shape{4, 8}));
    const Tensor y3 = b.forward(x3);
    const bool same = (y3.rank() == 3) &&
                      std::memcmp(y2.data(), y3.data(),
                                  (std::size_t)y2.numel() * sizeof(float)) == 0;
    std::printf("  (T,D) 与 (1,T,D) 逐位相同=%s\n", same ? "是" : "否");
    CHECK(same);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::layers::TokenMoEFFN 闸门 [C7] ====\n");
    testParamsAndRouting();
    testFdGate();
    testBalancing();
    testAuxGradIndependentRef();
    testAuxExactTokens();
    testEncoderIntegration();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
