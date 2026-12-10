/*
 * ============================================================================
 *  test_rlcore_gamegrad.cpp - 把 rlcore 的梯度校验推广到 chinesechess 的算子/算法
 * ============================================================================
 *
 *  背景：`chinesechess` 整体编不过（台账 D1 剩余 13 文件），所以它的 `test_grad_main.cpp`
 *  今天跑不起来。但**大部分 rl/ 代码与棋盘、Qt、net.hpp 无关**，可以单独取来跑：
 *
 *    rl/activate.h   —— 11 个激活的 f / df        （实测 0 编译错误）
 *    rl/loss.h       —— MSE / CrossEntropy / BCE 的 f / df（实测 0 编译错误）
 *    rl/bc.h + bc.cpp —— 掩码交叉熵对 logits 的解析梯度（实测 0 编译错误）
 *    rl/layer.h      —— 层（也需要单独驱动，本轮未纳入）
 *
 *  本闸门就用这些文件，用 `facilities/grad_check.h` 的对拍口径（double 域损失 + 真实步长
 *  + 最坏点两侧值）量它们的梯度。**不需要 Qt、不需要 RL_CORE、不受 D1 阻塞**：
 *  CMake 用 `EXISTS` 探 `../chinesechess/src/rl/activate.h`，缺了就打印 SKIP。
 *
 *  四段：
 *    [A] 激活 f/df（含 Softmax 的 jacobian_transpose_mul —— 策略反向的生产路径）
 *    [B] 损失 df（double 参考值函数；参考实现是探针自己写的标量式，不调被测函数）
 *    [C] `maskedCeLogitGrad`：Σt=1 与 Σt<1 两种情形分别对拍
 *    [D] 汇总：通过 / 不通过，并打印每条的最坏点
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "facilities/grad_check.h"

#ifdef RLCORE_HAS_GAME_RL
#include "activate.h"   /* chinesechess/src/rl/activate.h */
#include "bc.h"         /* chinesechess/src/rl/bc.h */
#include "loss.h"       /* chinesechess/src/rl/loss.h */
#endif

namespace gc = RL::facilities::grad;

static int g_pass = 0;
static int g_fail = 0;
static int g_skipped = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

#ifdef RLCORE_HAS_GAME_RL

/* ---------------------------------------------------------------------------
 *  [A] 激活 f/df
 * ------------------------------------------------------------------------- */

/* 每个激活都留一个"从 x 到 df"的包装：rl/activate.h 里 df 的自变量有两种 ——
   Tanh/Sigmoid/Softplus/Relu/LeakyRelu/Selu 收 **y=f(x)**，Mish/Swish/Gelu 收 **x**，
   XTanh 收 **(x,y)**。包错了就是"拿错的自变量去差分"，闸门会立刻报出来，
   所以这里逐个显式写，不用宏糊过去。 */
static float sigDfAtX(float x) { return RL::Sigmoid::df(RL::Sigmoid::f(x)); }
static float tanhDfAtX(float x) { return RL::Tanh::df(RL::Tanh::f(x)); }
static float softplusDfAtX(float x) { return RL::Softplus::df(RL::Softplus::f(x)); }
static float reluDfAtX(float x) { return RL::Relu::df(RL::Relu::f(x)); }
static float leakyDfAtX(float x) { return RL::LeakyRelu::df(RL::LeakyRelu::f(x)); }
static float seluDfAtX(float x) { return RL::Selu::df(RL::Selu::f(x)); }
static float linearDfAtX(float x) { return RL::Linear::df(x); }
static float mishDfAtX(float x) { return RL::Mish::df(x); }
static float xtanhDfAtX(float x) { return RL::XTanh::df(x, RL::XTanh::f(x)); }
static float swishDfAtX(float x) { return RL::Swish::df(x); }
static float geluDfAtX(float x) { return RL::Gelu::df(x); }

struct ActCase
{
    const char *name;
    float (*f)(float);
    float (*dfAtX)(float);
    bool smoothAtZero;   /* Relu/LeakyRelu 在 0 不可导，网格必须避开 0 */
};

/* 网格限制在 |x| ≤ 2.5。**但饱和段必须能识别出来**：像 XTanh 在 x=2.5 时
   y=tanh(x·log(1+e^x))≈0.99998，1−y²≈4e-5 —— 差分分子里 f 的 float 舍入
   （~1.2e-7）除以步长 2e-3 就有 1e-4 的噪声，与被测的导数同量级，**这一点根本测不了**。
   与其把判据放宽（那样真错也放过），不如按"噪声地板"判定每一点是否可测：
       floor ≈ 4·ulp(f) / step ，  ulp(f) ≈ |f|·1.19e-7
   可测 ⇒ 设闸门；不可测 ⇒ 只打印读数并说明原因。这条与 `test_rlcore_seqtransformer`
   的 "噪声地板" 是同一套做法。 */
static void checkActivation(const ActCase &c, const double *grid, int n)
{
    double worstRel = -1.0;
    double worstX = 0.0;
    double worstAnalytic = 0.0;
    double worstNumeric = 0.0;
    int checked = 0;
    int gated = 0;
    int readings = 0;
    double worstReadingRel = 0.0;
    double worstReadingX = 0.0;
    bool allGatedOk = true;
    for (int k = 0; k < n; ++k) {
        const double x = grid[k];
        if (!c.smoothAtZero && std::fabs(x) < 1e-3) { continue; }
        const gc::Report r = gc::checkScalar((float)x, c.f, c.dfAtX, /*eps=*/1e-3, /*tol=*/1e-2);
        ++checked;
        const double fabs_ = std::fabs((double)c.f((float)x));
        const double step = (r.stepAtWorst > 0.0) ? r.stepAtWorst : 1.0;
        const double floor_ = 4.0 * fabs_ * 1.19e-7 / step;
        const bool exactZero = (r.analyticAtWorst == 0.0 && r.numericAtWorst == 0.0);
        const bool measurable =
            exactZero || floor_ <= 0.5 * std::fabs(r.analyticAtWorst);
        if (measurable) {
            ++gated;
            if (r.worstRel > worstRel) {
                worstRel = r.worstRel;
                worstX = x;
                worstAnalytic = r.analyticAtWorst;
                worstNumeric = r.numericAtWorst;
            }
            if (!r.ok()) { allGatedOk = false; }
            CHECK(r.ok());
        } else {
            ++readings;
            if (r.worstRel > worstReadingRel) { worstReadingRel = r.worstRel; worstReadingX = x; }
        }
    }
    std::printf("  %s %-11s 可测 %2d 点：最坏点 x=%+.3f：解析=%.9g 差分=%.9g "
                "(相对误差 %.3e, 判据 1.0e-02)\n",
                (allGatedOk ? "[ok]  " : "[FAIL]"), c.name, gated, worstX, worstAnalytic,
                worstNumeric, (worstRel < 0.0 ? 0.0 : worstRel));
    if (readings > 0) {
        std::printf("         饱和段 %d 点不设闸门（噪声地板 4·ulp(f)/step 与导数同量级）"
                    "：最坏读数 x=%+.3f 相对误差 %.3e\n",
                    readings, worstReadingX, worstReadingRel);
    }
    (void)checked;
}

/* Softmax 的反向生产路径：J^T·v 的 O(N) 实现（rl/activate.h 的 jacobian_transpose_mul）。
   损失取 L(z) = Σ_k w_k·y_k，于是 ∂L/∂z = J^T w —— 正好是被测函数。
   ⚠ 参考侧的 y 必须**用 double 现算**（不是再调一次游戏的 float softmax）：
   y 的 float 分辨率 ~1e-7，∂L/∂z ~0.015，δz=1e-6 时 ΔL ~1.5e-8 —— 低于 y 的量化步长，
   差分整段是噪声（实测会给出 -0.0122 vs 解析 -0.0154 这种"假差"）。
   这正是规则 4 要的"参考实现必须是标量/独立路径"。 */
static void checkSoftmaxJtv()
{
    const int n = 5;
    std::vector<float> z = {0.4f, -1.1f, 0.0f, 2.2f, -0.3f};
    std::vector<float> w = {0.7f, -0.5f, 1.3f, -0.2f, 0.9f};
    const std::vector<float> original = z;

    auto softmaxF = [&]() {
        RL::Tensor t = RL::Tensor::zeros(RL::Shape({n, 1}));
        for (int i = 0; i < n; ++i) { t[(std::size_t)i] = z[(std::size_t)i]; }
        return RL::Softmax::f(t);
    };
    RL::Tensor y = softmaxF();
    RL::Tensor v = RL::Tensor::zeros(RL::Shape({n, 1}));
    RL::Tensor out = RL::Tensor::zeros(RL::Shape({n, 1}));
    for (int i = 0; i < n; ++i) { v[(std::size_t)i] = w[(std::size_t)i]; }
    RL::Softmax::jacobian_transpose_mul(y, v, out);

    std::vector<float> analytic(n);
    for (int i = 0; i < n; ++i) { analytic[(std::size_t)i] = out[(std::size_t)i]; }

    /* 独立 double 参考：softmax 与 L 都用 double 重算 */
    auto loss = [&]() -> double {
        double mx = -1e300;
        for (int i = 0; i < n; ++i) { if ((double)z[(std::size_t)i] > mx) { mx = (double)z[(std::size_t)i]; } }
        double sum = 0.0;
        std::vector<double> p(n, 0.0);
        for (int i = 0; i < n; ++i) { p[(std::size_t)i] = std::exp((double)z[(std::size_t)i] - mx); sum += p[(std::size_t)i]; }
        double s = 0.0;
        for (int i = 0; i < n; ++i) { s += (double)w[(std::size_t)i] * (p[(std::size_t)i] / sum); }
        return s;
    };
    const gc::Report r = gc::checkVector(z.data(), analytic.data(), n, loss, 1e-6, 1e-5);
    gc::printReport("Softmax::jacobian_transpose_mul", r);
    for (int i = 0; i < n; ++i) { CHECK(z[(std::size_t)i] == original[(std::size_t)i]); }
    CHECK(r.ok());
}

/* ---------------------------------------------------------------------------
 *  [B] 损失 df：参考实现是探针自己写的 double 标量式（规则 4：独立路径）
 * ------------------------------------------------------------------------- */
static void checkLosses()
{
    const int n = 6;
    /* yo 落在 (0,1) 内：CE/BCE 需要 log(yo) 有限 */
    std::vector<float> yo = {0.12f, 0.31f, 0.55f, 0.70f, 0.88f, 0.42f};
    std::vector<float> yt = {0.0f, 1.0f, 0.25f, 0.75f, 1.0f, 0.5f};
    const std::vector<float> original = yo;

    {   /* MSE: L = Σ (y−t)², dL/dy = 2(y−t) */
        RL::Tensor a = RL::Tensor::zeros(RL::Shape({n, 1}));
        RL::Tensor b = RL::Tensor::zeros(RL::Shape({n, 1}));
        for (int i = 0; i < n; ++i) {
            a[(std::size_t)i] = yo[(std::size_t)i];
            b[(std::size_t)i] = yt[(std::size_t)i];
        }
        const RL::Tensor d = RL::Loss::MSE::df(a, b);
        std::vector<float> analytic(n);
        for (int i = 0; i < n; ++i) { analytic[(std::size_t)i] = d[(std::size_t)i]; }
        auto loss = [&]() -> double {
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                const double dd = (double)yo[(std::size_t)i] - (double)yt[(std::size_t)i];
                s += dd * dd;
            }
            return s;
        };
        const gc::Report r = gc::checkVector(yo.data(), analytic.data(), n, loss, 1e-6, 1e-5);
        gc::printReport("Loss::MSE::df", r);
        CHECK(r.ok());
    }
    {   /* CE: L = −Σ t·log(y), dL/dy = −t/y */
        RL::Tensor a = RL::Tensor::zeros(RL::Shape({n, 1}));
        RL::Tensor b = RL::Tensor::zeros(RL::Shape({n, 1}));
        for (int i = 0; i < n; ++i) {
            a[(std::size_t)i] = yo[(std::size_t)i];
            b[(std::size_t)i] = yt[(std::size_t)i];
        }
        const RL::Tensor d = RL::Loss::CrossEntropy::df(a, b);
        std::vector<float> analytic(n);
        for (int i = 0; i < n; ++i) { analytic[(std::size_t)i] = d[(std::size_t)i]; }
        auto loss = [&]() -> double {
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                s -= (double)yt[(std::size_t)i] * std::log((double)yo[(std::size_t)i]);
            }
            return s;
        };
        const gc::Report r = gc::checkVector(yo.data(), analytic.data(), n, loss, 1e-6, 1e-5);
        gc::printReport("Loss::CrossEntropy::df", r);
        CHECK(r.ok());
    }
    {   /* BCE: L = −Σ[t·log y + (1−t)·log(1−y)] */
        RL::Tensor a = RL::Tensor::zeros(RL::Shape({n, 1}));
        RL::Tensor b = RL::Tensor::zeros(RL::Shape({n, 1}));
        for (int i = 0; i < n; ++i) {
            a[(std::size_t)i] = yo[(std::size_t)i];
            b[(std::size_t)i] = yt[(std::size_t)i];
        }
        const RL::Tensor d = RL::Loss::BCE::df(a, b);
        std::vector<float> analytic(n);
        for (int i = 0; i < n; ++i) { analytic[(std::size_t)i] = d[(std::size_t)i]; }
        auto loss = [&]() -> double {
            double s = 0.0;
            for (int i = 0; i < n; ++i) {
                const double y = (double)yo[(std::size_t)i];
                const double t = (double)yt[(std::size_t)i];
                s -= t * std::log(y) + (1.0 - t) * std::log(1.0 - y);
            }
            return s;
        };
        const gc::Report r = gc::checkVector(yo.data(), analytic.data(), n, loss, 1e-6, 1e-5);
        gc::printReport("Loss::BCE::df", r);
        CHECK(r.ok());
    }
    for (int i = 0; i < n; ++i) { CHECK(yo[(std::size_t)i] == original[(std::size_t)i]); }
}

/* ---------------------------------------------------------------------------
 *  [C] 掩码交叉熵对 logits 的解析梯度（rl/bc.cpp 的 maskedCeLogitGrad）
 *
 *  生产口径（bcagent.hpp: update()）：π = ag.policy(state, mask, pi) —— 即**只在合法列上**
 *  做 softmax；然后 dz = maskedCeLogitGrad(π, mask, t)。
 *
 *  L(z) = −Σ_{t_a>0} t_a·log(π_a) 的精确梯度是  ∂L/∂z_b = π_b·(Σt) − t_b。
 *  `dz = π − t` 只在 **Σt = 1** 时与它相等。本段把两件事都量出来：
 *    Σt=1  → dz 应与差分一致；
 *    Σt<1  → 量 |dz − 差分|，并核对一般式 π·Σt − t 是否与差分一致。
 * ------------------------------------------------------------------------- */

/* 只在合法列上归一化的 softmax（与生产的 masked 策略同口径）。 */
static std::vector<double> maskedSoftmax(const std::vector<double> &z,
                                         const std::vector<char> &legal)
{
    std::vector<double> p(z.size(), 0.0);
    double mx = -1e300;
    for (std::size_t a = 0; a < z.size(); ++a) {
        if (legal[a] && z[a] > mx) { mx = z[a]; }
    }
    double sum = 0.0;
    for (std::size_t a = 0; a < z.size(); ++a) {
        if (!legal[a]) { continue; }
        p[a] = std::exp(z[a] - mx);
        sum += p[a];
    }
    for (std::size_t a = 0; a < z.size(); ++a) {
        if (legal[a]) { p[a] /= sum; }
    }
    return p;
}

/* 跑一组：返回 (dz 与差分的最大相对差, 最坏坐标, dz 值, 差分值) */
struct BcProbe
{
    double worstRel = 0.0;
    int worstIndex = -1;
    double dzAtWorst = 0.0;
    double fdAtWorst = 0.0;
    double generalAtWorst = 0.0;   /* π·Σt − t 在同一坐标上的值 */
    bool allPassed = true;
};

static BcProbe runBcCase(const char *label, const std::vector<double> &logits,
                         const std::vector<char> &legal, const std::vector<double> &target,
                         bool expectMatch)
{
    const int n = (int)logits.size();
    std::vector<double> z = logits;
    std::vector<float> zf(z.begin(), z.end());

    RL::Tensor mask = RL::Tensor::zeros(RL::Shape({n, 1}));
    RL::Tensor tt = RL::Tensor::zeros(RL::Shape({n, 1}));
    for (int a = 0; a < n; ++a) {
        mask[(std::size_t)a] = legal[(std::size_t)a] ? 1.0f : 0.0f;
        tt[(std::size_t)a] = (float)target[(std::size_t)a];
    }

    double tSum = 0.0;
    for (int a = 0; a < n; ++a) { tSum += target[(std::size_t)a]; }

    /* 生产的两步：π = masked softmax(z)，dz = maskedCeLogitGrad(π, mask, t) */
    std::vector<double> pi = maskedSoftmax(z, legal);
    RL::Tensor pit = RL::Tensor::zeros(RL::Shape({n, 1}));
    for (int a = 0; a < n; ++a) { pit[(std::size_t)a] = (float)pi[(std::size_t)a]; }
    RL::Tensor dz = RL::Tensor::zeros(RL::Shape({n, 1}));
    RL::maskedCeLogitGrad(pit, mask, tt, dz);

    std::vector<float> analytic(n);
    for (int a = 0; a < n; ++a) { analytic[(std::size_t)a] = dz[(std::size_t)a]; }

    /* 损失：游戏的 maskedCrossEntropy（与生产同一个函数），π 由当前的 z 现算 */
    auto loss = [&]() -> double {
        std::vector<double> zz(zf.begin(), zf.end());
        const std::vector<double> p = maskedSoftmax(zz, legal);
        double s = 0.0;
        for (int a = 0; a < n; ++a) {
            if (target[(std::size_t)a] > 0.0) {
                s -= target[(std::size_t)a] * std::log(p[(std::size_t)a] + 1e-8);
            }
        }
        return s;
    };

    BcProbe out;
    for (int a = 0; a < n; ++a) {
        if (!legal[(std::size_t)a]) { continue; }   /* 非法列恒 0，两点都对 |
                                                        差分也是 0 */
        double step = 0.0;
        const double fd = gc::numericAt(zf.data(), a, loss, 1e-6, &step);
        const double general = pi[(std::size_t)a] * tSum - target[(std::size_t)a];
        const double denom = std::fmax(std::fabs(fd), 1e-6);
        const double rel = std::fabs((double)analytic[(std::size_t)a] - fd) / denom;
        if (rel > out.worstRel) {
            out.worstRel = rel;
            out.worstIndex = a;
            out.dzAtWorst = (double)analytic[(std::size_t)a];
            out.fdAtWorst = fd;
            out.generalAtWorst = general;
        }
    }
    out.allPassed = out.worstRel <= 1e-3;
    /* 标签要能区分"期望一致但没一致"(真问题) 与"期望不一致且确实不一致"(口径边界) */
    const char *tag = out.allPassed ? "[ok]  " : (expectMatch ? "[FAIL]" : "[预期]");
    std::printf("  %s %s (Σt=%.3f) 最坏点 a=%d：dz(π−t)=%.9g 差分=%.9g 一般式(π·Σt−t)=%.9g "
                "(相对差 %.3e)\n",
                tag, label, tSum, out.worstIndex,
                out.dzAtWorst, out.fdAtWorst, out.generalAtWorst, out.worstRel);
    /* 一般式必须始终与差分一致 —— 这是"差分本身可信"的旁证 */
    const double generalRel = std::fabs(out.generalAtWorst - out.fdAtWorst) /
                              std::fmax(std::fabs(out.fdAtWorst), 1e-6);
    std::printf("         一般式与差分的相对差 %.3e（应 ≈ 0；若不为 0 说明差分口径本身有问题）\n",
                generalRel);
    CHECK(generalRel <= 1e-3);
    return out;
}

#endif  /* RLCORE_HAS_GAME_RL */

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== chinesechess 算子/算法梯度闸门（在 rlcore 里跑）====\n");

#ifndef RLCORE_HAS_GAME_RL
    std::printf("  [SKIP] 找不到 ../chinesechess/src/rl/activate.h（本树里没有棋侧代码）\n");
    ++g_skipped;
    std::printf("\n==== 结果: %d 通过 / %d 失败 / %d 跳过 ====\n", g_pass, g_fail, g_skipped);
    return 0;
#else
    /* ---------------- [A] 激活 ---------------- */
    std::printf("\n[A] 激活 f/df（网格 |x|≤2.5，eps=1e-3，判据 1e-2 —— float 域步长下的合理量级）\n");
    const double grid[] = {-2.5, -2.0, -1.4, -0.9, -0.45, 0.2, 0.55, 1.0, 1.6, 2.5};
    const int nGrid = (int)(sizeof(grid) / sizeof(grid[0]));
    const ActCase cases[] = {
        {"Sigmoid",   RL::Sigmoid::f,   sigDfAtX,      true},
        {"Tanh",      RL::Tanh::f,      tanhDfAtX,     true},
        {"Softplus",  RL::Softplus::f,  softplusDfAtX, true},
        {"Relu",      RL::Relu::f,      reluDfAtX,     false},
        {"LeakyRelu", RL::LeakyRelu::f, leakyDfAtX,    false},
        {"Selu",      RL::Selu::f,      seluDfAtX,     true},
        {"Linear",    RL::Linear::f,    linearDfAtX,   true},
        {"Mish",      RL::Mish::f,      mishDfAtX,     true},
        {"XTanh",     RL::XTanh::f,     xtanhDfAtX,    true},
        {"Swish",     RL::Swish::f,     swishDfAtX,    true},
        {"Gelu",      RL::Gelu::f,      geluDfAtX,     true},
    };
    for (const ActCase &c : cases) { checkActivation(c, grid, nGrid); }
    checkSoftmaxJtv();

    /* [A2] 极端点只作读数：float 域里 |x|≥3 时 f 饱和，差分分母太小，读数没有判别力 */
    std::printf("\n[A2] 极端点读数（|x|≥3，float 饱和 —— 只报读数，不设闸门）\n");
    const double farX[3] = {-4.0, 4.0, 6.0};
    for (double x : farX) {
        const gc::Report r = gc::checkScalar((float)x, RL::Tanh::f, tanhDfAtX, 1e-3, 1e-2);
        std::printf("     Tanh x=%+.1f：解析=%.6g 差分=%.6g 相对误差=%.2e\n", x,
                    r.analyticAtWorst, r.numericAtWorst, r.worstRel);
    }

    /* ---------------- [B] 损失 ---------------- */
    std::printf("\n[B] 损失 df（参考 = 探针自写的 double 标量式，eps=1e-6，判据 1e-5）\n");
    checkLosses();

    /* ---------------- [C] 掩码交叉熵的 logits 梯度 ---------------- */
    std::printf("\n[C] maskedCeLogitGrad：π 只在合法列上归一化（生产口径 bcagent.hpp:update）\n");
    const std::vector<double> logits = {0.35, -0.20, 0.90, 0.10, -0.60, 0.05, 0.44};
    const std::vector<char> legal = {1, 1, 1, 1, 0, 1, 0};

    const std::vector<double> tOneHot = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> tHalf = {0.0, 0.10, 0.25, 0.0, 0.0, 0.15, 0.0};   /* Σ=0.50 */
    const std::vector<double> tSoft = {0.0, 0.30, 0.20, 0.0, 0.0, 0.50, 0.0};    /* Σ=1.00 软目标 */

    const BcProbe pOne = runBcCase("one-hot  Σt=1", logits, legal, tOneHot, /*expectMatch=*/true);
    const BcProbe pSoft = runBcCase("软目标   Σt=1", logits, legal, tSoft, /*expectMatch=*/true);
    const BcProbe pHalf = runBcCase("稀疏     Σt<1", logits, legal, tHalf, /*expectMatch=*/false);

    /* Σt=1 的两种情形必须通过（这就是 dz=π−t 的适用范围） */
    CHECK(pOne.allPassed);
    CHECK(pSoft.allPassed);

    /* Σt<1：dz=π−t 与差分**不**一致，而一般式 π·Σt−t 一致 —— 把这件事固定成读数 */
    std::printf("  Σt<1 的判据：dz(π−t) 相对差 %.3e（>1e-3 ⇒ 只在 Σt=1 时成立）\n",
                pHalf.worstRel);
    CHECK(pHalf.worstRel > 1e-3);

    /* ---------------- [D] 汇总 ---------------- */
    std::printf("\n[D] 汇总：激活 %d 个 + Softmax J^T v + 损失 3 个 + 掩码 CE 3 组\n",
                (int)(sizeof(cases) / sizeof(cases[0])));
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
}
