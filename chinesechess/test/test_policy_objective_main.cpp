/*
 * test_policy_objective_main.cpp — **策略目标分家**的数值闸门 (2026-12)
 * ============================================================================
 *
 * 盯的是两件不能出错的东西:
 *
 *   1. **真 PPO 的梯度算对了没有** —— 用**中心差分**核对 `RL::ppoPolicyGradSparse`
 *      的解析 dlogit 与 `J = min(rho·A, clip(rho)·A)` 的数值梯度 (按 AGENTS.md 规则 4:
 *      必须打印**最坏点的自变量与两侧的值**, 且参考必须是独立路径 —— 这里参考就是
 *      有限差分, 不是"另一个待比较的实现")。
 *   2. **两种布局同一语义** —— 把稀疏输出展开成稠密, 与 rlcore 的
 *      `RL::ppoPolicyGrad` (稠密, 已被 `test_rlcore_alg` 的差分钉住) **逐位比**。
 *      这防的是"两份实现迟早漂移" (本仓库已经吃过一次: 稠密 CE 与稀疏 CE 两套口径)。
 *
 * 另外四条:
 *   * 裁剪生效时**梯度恰为 0** (且返回 false);
 *   * 优势取反 ⇒ 梯度整体取反 (线性);
 *   * `gaeAdvantages` 的两条极限: λ=0 ⇒ 一步 TD 误差; V≡0 且 λ=1 ⇒ discountedReturns;
 *   * **默认口径必须是监督蒸馏** (改这个默认 = 历史读数全废)。
 *
 * 退出码 0 = 全过; 非 0 = 有断言失败。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "alg/selfplay.h"          /* RL::ppoPolicyGrad (稠密, rlcore 的参考实现) */
#include "loss/policy_objective.h" /* RL::ppoPolicyGradSparse (稀疏, 本轮新增) */
#include "rl/ppo.h"                /* RL::PPO::gaeAdvantages / policyObjective */

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char *what)
{
    if (ok) { g_pass++; }
    else { g_fail++; std::printf("  [FAIL] %s\n", what); }
}

/* 合法列上的 softmax (与 accumulateGradSparse 的 probs 同一口径: Z ≡ 1) */
std::vector<float> softmaxOf(const std::vector<float> &logits)
{
    std::vector<float> p(logits.size(), 0.0f);
    float m = logits[0];
    for (std::size_t i = 1; i < logits.size(); i++) { if (logits[i] > m) { m = logits[i]; } }
    double s = 0.0;
    for (std::size_t i = 0; i < logits.size(); i++) { p[i] = std::exp(logits[i] - m); s += p[i]; }
    for (std::size_t i = 0; i < logits.size(); i++) { p[i] = (float)(p[i] / s); }
    return p;
}

/*
 * 裁剪代理的**目标值** J (有限差分用的独立参考路径):
 *   J = min( rho·A , clip(rho,1−eps,1+eps)·A ),  rho = p(a)/p_old(a)
 * PPO 最大化 J, 损失 L = −J ⇒ dL/dz = −dJ/dz。本测试对 dL/dz 做差分。
 */
double surrogateJ(const std::vector<float> &logits, const std::vector<float> &oldProbs,
                  std::size_t k, float advantage, float clipEps)
{
    const std::vector<float> p = softmaxOf(logits);
    const double pOld = std::max(1e-8, (double)oldProbs[k]);
    const double rho = (double)p[k] / pOld;
    const double unclipped = rho * (double)advantage;
    const double rc = std::min(std::max(rho, 1.0 - (double)clipEps), 1.0 + (double)clipEps);
    const double clipped = rc * (double)advantage;
    return std::min(unclipped, clipped);
}

/* ---------- [1] 稀疏版 vs 稠密版: 同一语义、两种布局 ---------- */
void testSparseMatchesDense()
{
    std::printf("[1] 稀疏(合法列)与稠密(全动作空间)的裁剪代理梯度逐位相同\n");
    const int actionDim = 40;
    const std::vector<int> cols = {3, 7, 11, 12, 20, 33, 39};
    const float clipEps = 0.2f;
    const float advantage = 0.7f;

    std::vector<float> logits(cols.size(), 0.0f);
    for (std::size_t i = 0; i < cols.size(); i++) { logits[i] = 0.15f * (float)i - 0.4f; }
    const std::vector<float> probs = softmaxOf(logits);
    /* p_old: 与 probs 差一点点 (rho 略偏离 1, 但没出裁剪区间) */
    std::vector<float> oldProbs(cols.size(), 0.0f);
    for (std::size_t i = 0; i < cols.size(); i++) { oldProbs[i] = probs[i] * 1.05f; }
    {
        double s = 0.0;
        for (std::size_t i = 0; i < oldProbs.size(); i++) { s += oldProbs[i]; }
        for (std::size_t i = 0; i < oldProbs.size(); i++) { oldProbs[i] = (float)(oldProbs[i] / s); }
    }

    for (std::size_t k = 0; k < cols.size(); k++) {
        const int action = cols[k];
        std::vector<float> sparseOut;
        const bool ok = RL::ppoPolicyGradSparse(probs, oldProbs, cols, action, advantage,
                                                clipEps, 1.0f, sparseOut);
        /* 稠密版: 把 (probs, oldProbs) 摊到 actionDim 上, mask = 合法列 */
        std::vector<float> dProbs((std::size_t)actionDim, 0.0f);
        std::vector<float> dOld((std::size_t)actionDim, 0.0f);
        std::vector<float> mask((std::size_t)actionDim, 0.0f);
        for (std::size_t i = 0; i < cols.size(); i++) {
            dProbs[(std::size_t)cols[i]] = probs[i];
            dOld[(std::size_t)cols[i]] = oldProbs[i];
            mask[(std::size_t)cols[i]] = 1.0f;
        }
        std::vector<float> denseOut;
        RL::ppoPolicyGrad(dProbs, dOld, mask, action, advantage, clipEps, 1.0f, denseOut);

        check(ok == true, "action 在合法列里 ⇒ 应当产生梯度");
        bool same = true;
        for (std::size_t i = 0; i < cols.size(); i++) {
            if (std::fabs(sparseOut[i] - denseOut[(std::size_t)cols[i]]) > 1e-7f) { same = false; }
        }
        bool denseIllegalZero = true;
        for (int a = 0; a < actionDim; a++) {
            bool legal = false;
            for (std::size_t i = 0; i < cols.size(); i++) { if (cols[i] == a) { legal = true; } }
            if (!legal && denseOut[(std::size_t)a] != 0.0f) { denseIllegalZero = false; }
        }
        check(same, "稀疏列上的梯度 == 稠密对应列 (逐位, 容差 1e-7)");
        check(denseIllegalZero, "稠密版在非法列上必须为 0 (mask 挡住)");
    }
}

/* ---------- [2] 有限差分核对解析梯度 (规则 4: 打印最坏点) ---------- */
void testFiniteDifference()
{
    std::printf("[2] 有限差分核对: 解析 dL/dlogit vs 数值差分 (打印最坏点)\n");
    const std::vector<int> cols = {3, 7, 11, 12, 20, 33, 39};
    const float clipEps = 0.2f;
    const float h = 1e-3f;

    const float advantages[3] = { +0.8f, -0.8f, +0.35f };
    double worstRel = 0.0, worstAna = 0.0, worstNum = 0.0, worstX = 0.0;
    for (int ai = 0; ai < 3; ai++) {
        const float advantage = advantages[ai];
        std::vector<float> logits(cols.size(), 0.0f);
        for (std::size_t i = 0; i < cols.size(); i++) { logits[i] = 0.12f * (float)i - 0.35f; }
        const std::vector<float> probs = softmaxOf(logits);
        /* p_old 造一个 rho 在 1 附近但不等于 1 (避免差分落在裁剪边界上) */
        std::vector<float> oldProbs(cols.size(), 0.0f);
        for (std::size_t i = 0; i < cols.size(); i++) { oldProbs[i] = probs[i] * 0.97f; }
        {
            double s = 0.0;
            for (std::size_t i = 0; i < oldProbs.size(); i++) { s += oldProbs[i]; }
            for (std::size_t i = 0; i < oldProbs.size(); i++) { oldProbs[i] = (float)(oldProbs[i] / s); }
        }

        for (std::size_t k = 0; k < cols.size(); k++) {
            std::vector<float> ana;
            const bool ok = RL::ppoPolicyGradSparse(probs, oldProbs, cols, cols[k], advantage,
                                                    clipEps, 1.0f, ana);
            check(ok, "该样本应当产生梯度 (rho 未越界)");
            for (std::size_t i = 0; i < cols.size(); i++) {
                std::vector<float> lp = logits, lm = logits;
                lp[i] += h;
                lm[i] -= h;
                const double jp = surrogateJ(lp, oldProbs, k, advantage, clipEps);
                const double jm = surrogateJ(lm, oldProbs, k, advantage, clipEps);
                const double num = -(jp - jm) / (2.0 * (double)h);
                const double an = (double)ana[i];
                const double den = std::max(1e-6, std::max(std::fabs(num), std::fabs(an)));
                const double rel = std::fabs(num - an) / den;
                if (rel > worstRel) {
                    worstRel = rel; worstAna = an; worstNum = num;
                    worstX = 0.12 * (double)i - 0.35;
                }
            }
        }
    }
    std::printf("    最坏点: logit_i = %+.4f | 解析 %+.7f | 差分 %+.7f | 相对误差 %.2e\n",
                worstX, worstAna, worstNum, worstRel);
    check(worstRel < 2e-2, "解析与差分一致 (相对误差 < 2e-2; float softmax + h=1e-3 的量级)");
}

/* ---------- [3] 裁剪生效: 该样本梯度恰为 0 ---------- */
void testClipping()
{
    std::printf("[3] 裁剪生效: 该样本梯度恰为 0 且返回 false\n");
    const std::vector<int> cols = {5, 6, 7};
    const float clipEps = 0.2f;
    const std::vector<float> probs = {0.6f, 0.3f, 0.1f};
    /* p_old 让 rho = 0.6/0.1 = 6 (≫ 1+eps) ⇒ A>0 时被裁 */
    const std::vector<float> oldProbs = {0.1f, 0.3f, 0.6f};
    std::vector<float> out;
    const bool ok = RL::ppoPolicyGradSparse(probs, oldProbs, cols, 5, +1.0f, clipEps, 1.0f, out);
    check(ok == false, "rho 超出 1+eps 且 A>0 ⇒ 裁剪生效 (返回 false)");
    bool allZero = true;
    for (std::size_t i = 0; i < out.size(); i++) { if (out[i] != 0.0f) { allZero = false; } }
    check(allZero, "裁剪生效时 dlogit 全 0");
    /* 同一份数据但 A<0: rho > 1 不算"往有利方向走" ⇒ 不被裁 */
    std::vector<float> out2;
    const bool ok2 = RL::ppoPolicyGradSparse(probs, oldProbs, cols, 5, -1.0f, clipEps, 1.0f, out2);
    check(ok2 == true, "A<0 且 rho>1 ⇒ 不裁 (只有往有利方向走才卡)");
    std::vector<float> out3, out4;
    check(!RL::ppoPolicyGradSparse(probs, std::vector<float>(), cols, 5, 1.0f, clipEps, 1.0f, out3),
          "没有 p_old ⇒ false (不算梯度)");
    check(!RL::ppoPolicyGradSparse(probs, oldProbs, cols, 99, 1.0f, clipEps, 1.0f, out4),
          "走过的动作不在合法列里 ⇒ false");
    std::vector<float> out5;
    check(RL::ppoPolicyGradSparse(probs, oldProbs, cols, 5, +1.0f, 0.0f, 1.0f, out5),
          "clipEps=0 ⇒ 不裁剪 (退化成重要性加权的梯度)");
}

/* ---------- [4] 优势取反 ⇒ 梯度取反 ---------- */
void testAdvantageSign()
{
    std::printf("[4] 优势取反 ⇒ 梯度整体取反 (线性)\n");
    const std::vector<int> cols = {1, 2, 3, 4};
    const std::vector<float> probs = {0.4f, 0.3f, 0.2f, 0.1f};
    const std::vector<float> oldProbs = probs;         /* rho ≡ 1 ⇒ 不裁 */
    std::vector<float> a, b;
    RL::ppoPolicyGradSparse(probs, oldProbs, cols, 2, +0.5f, 0.2f, 1.0f, a);
    RL::ppoPolicyGradSparse(probs, oldProbs, cols, 2, -0.5f, 0.2f, 1.0f, b);
    bool anti = true;
    for (std::size_t i = 0; i < a.size(); i++) {
        if (std::fabs(a[i] + b[i]) > 1e-7f) { anti = false; }
    }
    check(anti, "A 与 −A 的梯度互为相反数");
    std::vector<float> z;
    check(!RL::ppoPolicyGradSparse(probs, oldProbs, cols, 2, 0.0f, 0.2f, 1.0f, z),
          "A ≡ 0 ⇒ 不算作「走了梯度」");
}

/* ---------- [5] gaeAdvantages: 手算 + 两条极限 ---------- */
void testGae()
{
    std::printf("[5] gaeAdvantages: 手算例子 + λ=0 / V≡0&λ=1 两条极限\n");
    RL::PPO p;                       /* 只为调用纯函数 (不建网) */
    const float gamma = 0.9f;
    const std::vector<float> rewards = {1.0f, 0.0f, -1.0f};
    const std::vector<float> values  = {0.2f, -0.3f, 0.5f};
    const float finalOutcome = 0.4f;

    /* 手算 (与 ppo.cpp 里 gaeAdvantages 的注释同一套公式):
         delta_2 = r2 + γ·final − V2 = −1 + 0.9·0.4 − 0.5 = −1.14
         delta_1 = r1 − γ·V2 − V1    = 0 − 0.9·0.5 − (−0.3) = −0.15
         delta_0 = r0 − γ·V1 − V0    = 1 − 0.9·(−0.3) − 0.2 = 1.07
       λ=0 ⇒ A = delta
       λ=1 ⇒ A2 = −1.14; A1 = −0.15 − 0.9·(−1.14) = 0.876; A0 = 1.07 − 0.9·0.876 = 0.2816
    */
    const std::vector<float> a0 = p.gaeAdvantages(rewards, values, finalOutcome, gamma, 0.0f, false);
    const double exp0[3] = {1.07, -0.15, -1.14};
    bool ok0 = (a0.size() == 3);
    for (int i = 0; i < 3 && ok0; i++) {
        if (std::fabs((double)a0[(std::size_t)i] - exp0[i]) > 1e-5) { ok0 = false; }
    }
    check(ok0, "λ=0 ⇒ A_t 就是一步 TD 误差 delta_t (手算逐项对上)");
    std::printf("    λ=0: A = [%.5f, %.5f, %.5f]  (期望 [1.07, -0.15, -1.14])\n",
                (double)a0[0], (double)a0[1], (double)a0[2]);

    const std::vector<float> a1 = p.gaeAdvantages(rewards, values, finalOutcome, gamma, 1.0f, false);
    const double exp1[3] = {0.2816, 0.876, -1.14};
    bool ok1 = (a1.size() == 3);
    for (int i = 0; i < 3 && ok1; i++) {
        if (std::fabs((double)a1[(std::size_t)i] - exp1[i]) > 1e-4) { ok1 = false; }
    }
    check(ok1, "λ=1 ⇒ A_t = delta_t − γ·A_{t+1} (手算逐项对上)");
    std::printf("    λ=1: A = [%.5f, %.5f, %.5f]  (期望 [0.2816, 0.876, -1.14])\n",
                (double)a1[0], (double)a1[1], (double)a1[2]);

    /*
       极限 2: V≡0 且 λ=1 ⇒ A 必须等于折现回报 (MC)。
       ⚠ 参考值**手算**, 不去比 discountedReturnsFromRewards —— 那一个用的是
         `this->gamma`, 而默认构造的 RL::PPO 的 gamma 是 0 (不是 0.99): 拿它当参考
         会得到未折现的 (1, 0, −1), 那是"两套参数", 不是两套实现。
       手算 (γ=0.9, final=0.4, r=(1,0,−1)):
         G2 = −1 − 0.9·(−0.4) = −0.64
         G1 =  0 − 0.9·(−0.64) =  0.576
         G0 =  1 − 0.9·(0.576) =  0.4816
    */
    const std::vector<float> zeros(3, 0.0f);
    const std::vector<float> aMc = p.gaeAdvantages(rewards, zeros, finalOutcome, gamma, 1.0f, false);
    const double expMc[3] = {0.4816, 0.576, -0.64};
    bool okMc = (aMc.size() == 3);
    for (int i = 0; i < 3 && okMc; i++) {
        if (std::fabs((double)aMc[(std::size_t)i] - expMc[i]) > 1e-5) { okMc = false; }
    }
    check(okMc, "V≡0 且 λ=1 ⇒ 退化成折现回报 (手算逐项对上)");
    std::printf("    V≡0,λ=1: A = [%.5f, %.5f, %.5f]  (期望 [0.4816, 0.576, -0.64])\n",
                (double)aMc[0], (double)aMc[1], (double)aMc[2]);

    const std::vector<float> norm = p.gaeAdvantages(rewards, values, finalOutcome, gamma, 0.95f, true);
    double mu = 0.0;
    for (std::size_t i = 0; i < norm.size(); i++) { mu += (double)norm[i]; }
    mu /= (double)norm.size();
    double var = 0.0;
    for (std::size_t i = 0; i < norm.size(); i++) { var += ((double)norm[i] - mu) * ((double)norm[i] - mu); }
    var /= (double)norm.size();
    check(std::fabs(mu) < 1e-5, "normalize=true ⇒ 均值 0");
    check(std::fabs(std::sqrt(var) - 1.0) < 1e-4, "normalize=true ⇒ 标准差 1");

    const std::vector<float> bad = p.gaeAdvantages(rewards, std::vector<float>(), finalOutcome,
                                                   gamma, 0.95f, false);
    bool allZero = (bad.size() == rewards.size());
    for (std::size_t i = 0; i < bad.size(); i++) { if (bad[i] != 0.0f) { allZero = false; } }
    check(allZero, "valuesAtStep 长度不符 ⇒ 全 0 (不猜)");
}

/* ---------- [6] 默认口径必须是监督蒸馏 ---------- */
void testDefaultIsDistill()
{
    std::printf("[6] 默认口径必须是监督蒸馏 (改这个默认 = 历史读数全废)\n");
    RL::PPO p;
    check(p.policyObjective == RL::PPO::PolicyObjective::Distill,
          "RL::PPO 默认 policyObjective == Distill");
    const std::string name = p.policyObjectiveName();
    check(name.find("distill") != std::string::npos, "policyObjectiveName() 含 distill");
    check(p.ppoGaeLambda > 0.0f, "ppoGaeLambda 有默认值 (新口径才会读它)");
    check(p.ppoObjectiveSteps() == 0 && p.ppoClippedActions() == 0,
          "新口径的读数在默认口径下恒为 0");
}

} // namespace

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    std::printf("=== 策略目标分家 (监督蒸馏 vs 真 PPO) 数值闸门 ===\n");
    testSparseMatchesDense();
    testFiniteDifference();
    testClipping();
    testAdvantageSign();
    testGae();
    testDefaultIsDistill();
    std::printf("\n=== 断言 %d 项, 失败 %d 项 ===\n", g_pass, g_fail);
    if (g_fail == 0) { std::printf("全部通过\n"); }
    return (g_fail == 0) ? 0 : 1;
}
