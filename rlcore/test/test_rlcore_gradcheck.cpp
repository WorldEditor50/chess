/*
 * ============================================================================
 *  test_rlcore_gradcheck.cpp - facilities/grad_check.h 自己的闸门
 * ============================================================================
 *
 *  一个"用来验别人梯度"的工具，自己必须先被验过，否则它报的"全绿"没有含义。
 *  五段（每段都打印最坏点与两侧的值，规则 4）：
 *
 *    [A] 已知解析解：f(p)=Σ(0.3p²+sin(3p))，g=0.6p+3cos(3p)。
 *        double 损失下相对误差应在 1e-9 量级 ⇒ 证明差分本身没写错。
 *    [B] **独立参考实现**：探针里另写一段 long double 的中心差分，逐坐标比对
 *        ⇒ 证明 harness 的 numeric 与"另一段代码"一致（不是自己跟自己比）。
 *    [C] 植入错误必须被抓住：把某一个坐标的解析梯度乘 1.02，
 *        闸门必须判失败，且 worstIndex **正好**是植入的那个坐标。
 *    [D] eps 敏感性：1e-9 / 1e-7 / 1e-6 / 1e-3 各跑一遍。
 *        ⚠ 关键读数：eps 小于 float 间距（参数 ~0.37 时间距 ~3e-8）的第 1 组，
 *        两端点舍入到同一个 float ⇒ 真差分 0/0=NaN。**不设防的实现会把它报成通过**，
 *        本 harness 显式判死（kPathologicalRel）。
 *    [E] 真实步长 ≠ 名义步长：证明为什么分母要用量化后的 step。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <vector>

#include "facilities/grad_check.h"

namespace gc = RL::facilities::grad;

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

/* 被测函数与其解析梯度：f(p)=Σ(0.3p²+sin(3p))；g_j=0.6p_j+3cos(3p_j)。
   loss 用 double 算 ⇒ 差分那一侧只剩 double 舍入，读数才干净。 */
static double smoothLoss(const std::vector<float> &p)
{
    double s = 0.0;
    for (std::size_t j = 0; j < p.size(); ++j) {
        const double x = (double)p[j];
        s += 0.3 * x * x + std::sin(3.0 * x);
    }
    return s;
}

static double smoothGrad(std::size_t j, float pj)
{
    const double x = (double)pj;
    return 0.6 * x + 3.0 * std::cos(3.0 * x);
}

/* 独立参考：long double 手写中心差分（与 harness 不共用任何代码路径）。
   注意分母也用**量化后**的真实步长 —— 两边要量的是同一件事（差分值本身），
   不是"谁的分母更漂亮"。 */
static long double bruteForceDiff(const std::vector<float> &p, std::size_t j, double eps)
{
    const float fhi = (float)((double)p[j] + eps);
    const float flo = (float)((double)p[j] - eps);
    std::vector<float> q = p;
    q[j] = fhi;
    const long double lPlus = (long double)smoothLoss(q);
    q[j] = flo;
    const long double lMinus = (long double)smoothLoss(q);
    return (lPlus - lMinus) / ((long double)fhi - (long double)flo);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore grad_check 自检闸门 ====\n");

    const int n = 9;
    std::vector<float> params(n);
    for (int j = 0; j < n; ++j) {
        params[j] = 0.37f - 0.11f * (float)j;   /* 跨越正负，含接近 0 的点 */
    }

    /* ---------------- [A] 已知解析解 ---------------- */
    {
        const std::vector<float> original = params;
        std::vector<float> analytic(n);
        for (int j = 0; j < n; ++j) { analytic[j] = (float)smoothGrad((std::size_t)j, params[j]); }
        auto loss = [&]() -> double { return smoothLoss(params); };
        const gc::Report r = gc::checkVector(params.data(), analytic.data(), n, loss,
                                            /*eps=*/1e-6, /*tol=*/1e-5);
        gc::printReport("[A] 已知解析函数", r);
        CHECK(r.checked == n);
        CHECK(r.ok());
        CHECK(r.worstRel < 1e-7);          /* double 损失 + 真实步长 ⇒ 远好于判据 */
        CHECK(r.stepAtWorst > 0.0);
        for (int j = 0; j < n; ++j) { CHECK(params[j] == original[j]); }   /* 必须恢复 */
        std::printf("  [ok]   差分算得对，且参数已恢复原值\n");
    }

    /* ---------------- [B] 独立参考实现逐坐标比对 ---------------- */
    {
        const std::vector<float> original = params;
        auto loss = [&]() -> double { return smoothLoss(params); };
        double worstRel = -1.0;   /* 初值必须 < 0：否则"完全一致(0)"时最坏点留在 -1，规则 4 就打不出坐标 */
        int worstJ = -1;
        for (int j = 0; j < n; ++j) {
            double step = 0.0;
            const double mine = gc::numericAt(params.data(), j, loss, 1e-6, &step);
            const long double ref = bruteForceDiff(original, (std::size_t)j, 1e-6);
            const double rel = std::fabs((double)ref - mine) /
                               std::fmax(std::fabs((double)ref), 1e-12);
            if (rel > worstRel) { worstRel = rel; worstJ = j; }
            CHECK(step > 0.0);
        }
        CHECK(worstJ >= 0);
        std::printf("  [ok]   [B] 与独立 long double 参考逐坐标比对：最坏 j=%d 相对差 %.3e\n",
                    worstJ, worstRel);
        CHECK(worstRel < 1e-12);
        for (int j = 0; j < n; ++j) { CHECK(params[j] == original[j]); }
    }

    /* ---------------- [C] 植入错误必须被抓到 ---------------- */
    {
        std::vector<float> analytic(n);
        for (int j = 0; j < n; ++j) { analytic[j] = (float)smoothGrad((std::size_t)j, params[j]); }
        const int planted = 4;
        analytic[planted] *= 1.02f;                      /* 2% 的错 */
        auto loss = [&]() -> double { return smoothLoss(params); };
        const gc::Report r = gc::checkVector(params.data(), analytic.data(), n, loss,
                                            1e-6, /*tol=*/1e-3);
        /* 这一段**期望**失败，所以不用 printReport 的 [FAIL] 标签，避免和真失败混淆。 */
        std::printf("  (预期失败) [C] 植入 2%% 错误 最坏点 i=%lld：解析=%.9g 差分=%.9g "
                    "(相对误差 %.3e, 判据 %.1e)\n",
                    (long long)r.worstIndex, r.analyticAtWorst, r.numericAtWorst,
                    r.worstRel, r.tol);
        CHECK(!r.ok());
        CHECK(r.worstIndex == planted);
        std::printf("  [ok]   [C] worstIndex=%lld 正是植入处（判据 %.1e，读数 %.3e）\n",
                    (long long)r.worstIndex, r.tol, r.worstRel);
    }

    /* ---------------- [D] eps 敏感性 ---------------- */
    {
        std::vector<float> analytic(n);
        for (int j = 0; j < n; ++j) { analytic[j] = (float)smoothGrad((std::size_t)j, params[j]); }
        auto loss = [&]() -> double { return smoothLoss(params); };
        const double epss[4] = {1e-9, 1e-7, 1e-6, 1e-3};
        double rels[4] = {0, 0, 0, 0};
        double steps[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            const gc::Report r = gc::checkVector(params.data(), analytic.data(), n, loss, epss[k], 1e-5);
            rels[k] = r.worstRel;
            steps[k] = r.stepAtWorst;
            std::printf("  [D] eps=%.0e → 实际步长=%.6g 最坏相对误差=%.3e %s\n",
                        epss[k], steps[k], rels[k],
                        (steps[k] > 0.0 ? "" : "  ← 病理：两端点舍入到同一个 float"));
        }
        /* 关键：eps 太小必须被判死，而不是"完美一致" */
        CHECK(steps[0] <= 0.0);
        CHECK(rels[0] >= gc::kPathologicalRel);
        /* 合适步长必须通过且干净 */
        CHECK(steps[2] > 0.0 && rels[2] < 1e-5);
        CHECK(steps[3] > 0.0);
        std::printf("  [ok]   [D] 太小步长被显式判死（NaN 不会伪装成通过）\n");
    }

    /* ---------------- [E] 真实步长 ≠ 名义步长 ---------------- */
    {
        std::vector<float> analytic(n);
        for (int j = 0; j < n; ++j) { analytic[j] = (float)smoothGrad((std::size_t)j, params[j]); }
        auto loss = [&]() -> double { return smoothLoss(params); };
        const double eps = 1e-6;
        const gc::Report r = gc::checkVector(params.data(), analytic.data(), n, loss, eps, 1e-5);
        const double nominal = 2.0 * eps;
        std::printf("  [E] 名义步长=%.9g 实际步长=%.9g 比例=%.9f\n",
                    nominal, r.stepAtWorst, r.stepAtWorst / nominal);
        CHECK(std::fabs(r.stepAtWorst - nominal) > 1e-12);   /* 确实被量化过 */
        CHECK(r.ok());
        std::printf("  [ok]   [E] 分母用真实步长，量化误差不再进读数\n");
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
