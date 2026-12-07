/*
 * test_rlcommon_alg.cpp - 训练算法里两个"最容易写反符号却照样能跑"的纯函数
 *
 *   ppoPolicyGrad()        PPO 裁剪目标的损失梯度 (对 logits)
 *   computeAdvantagesGae() 广义优势估计
 *
 * 两个都用**独立路径**验:
 *   * ppoPolicyGrad: 对 logits 做中心差分, 与解析梯度逐点比 (规则 4: 打印最坏点的
 *     自变量与两侧的值, 参考实现是"目标函数本身", 不是另一个梯度实现);
 *   * computeAdvantagesGae: 与手算的三步/五步级数比对 (含终局与截断两种 bootstrap)。
 *
 * 为什么值得单测: 旧栈里 PPO 存在"稠密 CE"与"稀疏 clip"两套目标 (B 系列评审),
 * 迁移时只留一套语义 —— 这一套必须是**对的**, 否则"训练效果变了"永远查不清。
 */
#include <cmath>
#include <cstdio>
#include <vector>

#include "alg/selfplay.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                            \
    do {                                                                     \
        if (cond) {                                                          \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  " fmt "\n", __FILE__, __LINE__,      \
                        ##__VA_ARGS__);                                      \
        }                                                                    \
    } while (0)

namespace {

/* 合法位上的 softmax (与训练器里的口径一致, 但这里是**独立实现**: log-sum-exp) */
std::vector<float> maskedSoftmax(const std::vector<float> &logits, const std::vector<float> &mask)
{
    std::vector<float> p(logits.size(), 0.0f);
    double m = -1e30;
    for (size_t i = 0; i < logits.size(); i++) {
        if (mask[i] > 0.0f) {
            m = std::max(m, (double)logits[i]);
        }
    }
    double s = 0.0;
    for (size_t i = 0; i < logits.size(); i++) {
        if (mask[i] > 0.0f) {
            p[i] = (float)std::exp((double)logits[i] - m);
            s += p[i];
        }
    }
    for (size_t i = 0; i < logits.size(); i++) {
        p[i] = (mask[i] > 0.0f) ? (float)((double)p[i] / s) : 0.0f;
    }
    return p;
}

/* PPO 的单样本代理目标 (要被差分的目标函数本体):
 *   J = min(rho*A, clip(rho,1-eps,1+eps)*A)   —— 取的正是样本走过的动作 */
double ppoSurrogate(const std::vector<float> &logits, const std::vector<float> &mask,
                    const std::vector<float> &oldProbs, int action, double adv, double eps)
{
    const std::vector<float> p = maskedSoftmax(logits, mask);
    const double pOld = std::max(1e-8, (double)oldProbs[(size_t)action]);
    const double rho = (double)p[(size_t)action] / pOld;
    const double rhoC = std::min(std::max(rho, 1.0 - eps), 1.0 + eps);
    return std::min(rho * adv, rhoC * adv);
}

} // namespace

/* =========================================================================
 *  1) ppoPolicyGrad 的数值差分 (裁剪未生效区)
 * ========================================================================= */
static void testPpoGradNumeric()
{
    std::printf("[alg] ppoPolicyGrad: 中心差分 vs 解析 (未裁剪区)\n");
    const size_t A = 5;
    std::vector<float> mask(A, 1.0f);
    mask[4] = 0.0f;   /* 一位非法, 它的梯度必须恒为 0 */
    std::vector<float> logits = { 0.3f, -0.2f, 0.8f, 0.1f, 2.0f };
    /* oldProbs 必须让 rho 落在信任域内 (这里 rho ≈ 0.99): 差得远会被裁剪成 0 梯度,
     * 那样"数值差分全过"是假的 —— 下面专门断言至少有一位非零。 */
    const std::vector<float> oldProbs = { 0.25f, 0.15f, 0.41f, 0.19f, 0.0f };
    const int action = 2;
    const double adv = 0.7;
    const double clipEps = 0.2;
    const float scale = 1.0f;

    const std::vector<float> probs = maskedSoftmax(logits, mask);
    std::vector<float> analytic;
    rlcommon::ppoPolicyGrad(probs, oldProbs, mask, action, (float)adv, (float)clipEps, scale,
                            analytic);

    /* 解析梯度 = -dJ/dlogit */
    const double h = 1e-4;
    double worst = 0.0;
    size_t worstI = 0;
    double worstNumeric = 0.0, worstAnalytic = 0.0;
    for (size_t i = 0; i < A; i++) {
        std::vector<float> lp = logits, lm = logits;
        lp[i] += (float)h;
        lm[i] -= (float)h;
        const double jp = ppoSurrogate(lp, mask, oldProbs, action, adv, clipEps);
        const double jm = ppoSurrogate(lm, mask, oldProbs, action, adv, clipEps);
        const double numeric = -(jp - jm) / (2.0 * h);   /* 损失梯度 */
        const double err = std::fabs(numeric - analytic[i]);
        if (err > worst) {
            worst = err;
            worstI = i;
            worstNumeric = numeric;
            worstAnalytic = analytic[i];
        }
    }
    std::printf("    max|Δ| = %.3e  (最坏点 logit[%zu]: 差分 %.6f vs 解析 %.6f)\n", worst,
                worstI, worstNumeric, worstAnalytic);
    CHECK(worst < 1e-3);
    CHECK(analytic[4] == 0.0f);   /* 非法位 */
    /* 这一条是"测试自己有没有失效"的哨兵: 全 0 梯度会让上面的差分断言变成空转 */
    bool anyNonZero = false;
    for (float g : analytic) {
        if (g != 0.0f) {
            anyNonZero = true;
        }
    }
    CHECK(anyNonZero);
    /* 走过的那一位: 合法位上 Σ dlogit = 0 (softmax 的性质) */
    double sum = 0.0;
    for (float g : analytic) {
        sum += g;
    }
    CHECK(std::fabs(sum) < 1e-5);
}

/* =========================================================================
 *  2) 裁剪生效时梯度必须为 0
 * ========================================================================= */
static void testPpoGradClipped()
{
    std::printf("[alg] ppoPolicyGrad: 裁剪生效 => 该步不再产生策略梯度\n");
    const size_t A = 3;
    std::vector<float> mask(A, 1.0f);
    /* probs 与 oldProbs 差得远: rho = 0.9/0.1 = 9 >> 1+eps */
    const std::vector<float> probs = { 0.05f, 0.05f, 0.90f };
    const std::vector<float> oldProbs = { 0.45f, 0.45f, 0.10f };
    std::vector<float> g;
    rlcommon::ppoPolicyGrad(probs, oldProbs, mask, 2, 1.0f, 0.2f, 1.0f, g);
    bool allZero = true;
    for (float v : g) {
        if (v != 0.0f) {
            allZero = false;
        }
    }
    CHECK(allZero);

    /* 反方向 (A<0 且 rho<1-eps) 同样被裁掉 */
    const std::vector<float> probs2 = { 0.45f, 0.45f, 0.10f };
    const std::vector<float> oldProbs2 = { 0.05f, 0.05f, 0.90f };
    rlcommon::ppoPolicyGrad(probs2, oldProbs2, mask, 2, -1.0f, 0.2f, 1.0f, g);
    allZero = true;
    for (float v : g) {
        if (v != 0.0f) {
            allZero = false;
        }
    }
    CHECK(allZero);

    /* 但 A>0 而 rho<1 (变差) 时**不**裁剪: 该步仍然要产生梯度 */
    rlcommon::ppoPolicyGrad(probs2, oldProbs2, mask, 2, 1.0f, 0.2f, 1.0f, g);
    bool anyNonZero = false;
    for (float v : g) {
        if (v != 0.0f) {
            anyNonZero = true;
        }
    }
    CHECK(anyNonZero);
}

/* =========================================================================
 *  3) GAE: 与手算级数比对
 * ========================================================================= */
static void testGae()
{
    std::printf("[alg] computeAdvantagesGae: 与手算级数比对\n");
    const float gamma = 0.9f, lambda = 0.8f;
    /* 三步, 奖励都在终局: r = [0,0,0], V = [0.5,0.2,0.1], bootstrap = -1 (输棋)
     *   delta2 = 0 + g*(-1) - 0.1 = -1.0
     *   delta1 = 0 + g*0.1 - 0.2 = -0.11
     *   delta0 = 0 + g*0.2 - 0.5 = -0.32
     *   A2 = delta2 = -1.0
     *   A1 = delta1 + g*l*A2 = -0.11 + 0.72*(-1.0) = -0.83
     *   A0 = delta0 + g*l*A1 = -0.32 + 0.72*(-0.83) = -0.9176 */
    const std::vector<float> rewards = { 0.0f, 0.0f, 0.0f };
    const std::vector<float> values = { 0.5f, 0.2f, 0.1f };
    const std::vector<float> a =
        rlcommon::computeAdvantagesGae(rewards, values, -1.0f, gamma, lambda);
    std::printf("    A = [%.4f, %.4f, %.4f] (手算 [%.4f, %.4f, %.4f])\n", a[0], a[1], a[2],
                -0.9176, -0.83, -1.0);
    CHECK(a.size() == 3);
    CHECK(std::fabs(a[2] - (-1.0f)) < 1e-5f);
    CHECK(std::fabs(a[1] - (-0.83f)) < 1e-5f);
    CHECK(std::fabs(a[0] - (-0.9176f)) < 1e-4f);

    /* lambda = 1 且 gamma = 1 时: A_t = (Σ_{k>=t} r_k) + bootstrap - V_t
     * (纯蒙特卡洛的"回报 - 基线") —— 这是最容易核对的一致性 */
    const std::vector<float> r2 = { 0.0f, 1.0f, 0.0f, 0.0f };
    const std::vector<float> v2 = { 0.2f, 0.2f, 0.2f, 0.2f };
    const std::vector<float> a2 = rlcommon::computeAdvantagesGae(r2, v2, 0.0f, 1.0f, 1.0f);
    /* A0 = (0+1+0+0) + 0 - 0.2 = 0.8; A1 = 1.0 - 0.2 = 0.8; A2 = 0 - 0.2 = -0.2;
     * A3 = 0 - 0.2 = -0.2 */
    CHECK(std::fabs(a2[0] - 0.8f) < 1e-5f);
    CHECK(std::fabs(a2[1] - 0.8f) < 1e-5f);
    CHECK(std::fabs(a2[2] - (-0.2f)) < 1e-5f);
    CHECK(std::fabs(a2[3] - (-0.2f)) < 1e-5f);

    /* 空输入 / 长度不一致: 返回同长度全 0, 不崩 */
    const std::vector<float> empty = rlcommon::computeAdvantagesGae({}, {}, 0.0f, gamma, lambda);
    CHECK(empty.empty());
    const std::vector<float> bad = rlcommon::computeAdvantagesGae(r2, { 0.0f }, 0.0f, gamma,
                                                                 lambda);
    CHECK(bad.size() == r2.size());
}

int main()
{
    testPpoGradNumeric();
    testPpoGradClipped();
    testGae();
    std::printf("==== test_rlcommon_alg: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
