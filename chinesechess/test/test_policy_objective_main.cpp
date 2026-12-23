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

/* ---------- [5b] VECT 截断 (ppoGaeHorizon): 两条极限 + 单调收敛 ---------- */
/*
   [2026-12-24 P9] `ppoGaeHorizon = L` 把 GAE 的求和截断到 L 步:
       A_t = Σ_{l=0}^{L−1} (−1)^l (γλ)^l · delta_{t+l}
   三条可查的断言:
     * L = 0 (默认) 与 L ≥ n 必须**逐位**等于改动前的整条求和;
     * L = 1 ⇒ A_t = delta_t, 与 λ = 0 那一支逐位相同 (两个不同开关的同一极限);
     * L 增大时 max|A(L) − A(整条)| 必须**单调下降** 且 L = n−1 时 ≤ 1e-4 (规则 4: 打印最坏点).
*/
void testGaeHorizon()
{
    std::printf("[5b] VECT 截断 (ppoGaeHorizon): L=0 逐位不变 / L=1 = delta / L↑ 单调收敛\n");
    RL::PPO p;
    const float gamma = 0.9f;
    const float lam = 0.95f;
    /* 用一条够长的轨迹 (n=12) —— n=3 时"截断到 L"几乎不截任何东西, 量不出收敛 */
    const std::vector<float> rewards = {1.0f, 0.0f, -1.0f, 0.5f, 0.0f, 0.0f,
                                        -0.5f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f};
    const std::vector<float> values  = {0.2f, -0.3f, 0.5f, 0.1f, -0.2f, 0.3f,
                                       0.4f, -0.1f, 0.25f, -0.35f, 0.15f, 0.05f};
    const float finalOutcome = 0.4f;
    const std::size_t n = rewards.size();

    const std::vector<float> full = p.gaeAdvantages(rewards, values, finalOutcome, gamma, lam, false);

    p.ppoGaeHorizon = (int)n;                       /* L = n ⇒ 整条 (与 L=0 同一分支) */
    const std::vector<float> atN = p.gaeAdvantages(rewards, values, finalOutcome, gamma, lam, false);
    bool sameN = (atN.size() == full.size());
    for (std::size_t i = 0; i < full.size() && sameN; i++) {
        if (atN[i] != full[i]) { sameN = false; }
    }
    check(sameN, "L = n ⇒ 与 L = 0 (默认, 改动前) 逐位相同");

    p.ppoGaeHorizon = 1;                            /* L = 1 ⇒ A_t = delta_t */
    const std::vector<float> at1 = p.gaeAdvantages(rewards, values, finalOutcome, gamma, lam, false);
    const std::vector<float> atLam0 = p.gaeAdvantages(rewards, values, finalOutcome, gamma, 0.0f, false);
    bool sameL1 = (at1.size() == atLam0.size());
    for (std::size_t i = 0; i < at1.size() && sameL1; i++) {
        if (at1[i] != atLam0[i]) { sameL1 = false; }
    }
    check(sameL1, "L = 1 ⇒ A_t = delta_t, 与 λ=0 那一支逐位相同 (两个开关的同一极限)");

    /* 单调收敛: L = 2, 3, 5, 8, n−1 与"整条"的最大差必须严格递减 */
    const int ladder[5] = {2, 3, 5, 8, (int)n - 1};
    double prevDiff = 1e30;
    bool mono = true;
    double lastDiff = 0.0;
    int lastL = 0;
    int worstIdx = 0;
    double worstTrunc = 0.0;
    double worstFull = 0.0;
    for (int k = 0; k < 5; k++) {
        p.ppoGaeHorizon = ladder[k];
        const std::vector<float> h = p.gaeAdvantages(rewards, values, finalOutcome, gamma, lam, false);
        double diff = 0.0;
        int idx = 0;
        for (std::size_t i = 0; i < n; i++) {
            const double d = std::fabs((double)h[i] - (double)full[i]);
            if (d > diff) { diff = d; idx = (int)i; }
        }
        std::printf("    L=%2d: max|A(L) − A(整条)| = %.3e  (最坏点 t=%d: 截断 %.6f vs 整条 %.6f)\n",
                    ladder[k], diff, idx, (double)h[(std::size_t)idx],
                    (double)full[(std::size_t)idx]);
        if (!(diff < prevDiff)) { mono = false; }
        prevDiff = diff;
        lastDiff = diff;
        lastL = ladder[k];
        worstIdx = idx;
        worstTrunc = (double)h[(std::size_t)idx];
        worstFull = (double)full[(std::size_t)idx];
    }
    check(mono, "L↑ ⇒ max|A(L) − A(整条)| 严格单调下降");
    /*
       L = n−1 时唯一被丢掉的是 l = n−1 那一项 (只在 t=0 上), 所以误差**应当**
       等于 (γλ)^{n−1}·|delta_{n−1}| —— 它不是 0 (γλ=0.855, n=12 ⇒ 0.855^11 = 0.18),
       拿 1e-4 当门槛是**错的**门槛 (第一版就是这么写的, 被自己抓到)。
       这里按"理论上界"卡: 误差 ≤ (γλ)^{n−1} · max_t|delta_t|。
       delta 由标量路径独立算一遍 (规则 4: 参考实现不能是待测实现)。
    */
    double maxAbsDelta = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const double vCur = (double)values[i];
        const double vNext = (i + 1 < n) ? -(double)values[i + 1] : (double)finalOutcome;
        const double d = (double)rewards[i] + (double)gamma * vNext - vCur;
        if (std::fabs(d) > maxAbsDelta) { maxAbsDelta = std::fabs(d); }
    }
    const double bound = std::pow((double)(gamma * lam), (double)(n - 1)) * maxAbsDelta;
    check(lastDiff <= bound + 1e-6,
          "L = n−1 ⇒ 截断误差 ≤ (γλ)^{n−1}·max|delta| (只丢掉最后一项的上界)");
    std::printf("    最坏点(L=%d, t=%d): 截断 %.6f vs 整条 %.6f, max|Δ| = %.3e (上界 %.3e)\n",
                lastL, worstIdx, worstTrunc, worstFull, lastDiff, bound);
    p.ppoGaeHorizon = 0;                            /* 恢复默认, 免得影响后面的断言 */
}

/* ---------- [5c] β 退火 (P12): 默认不动 / 端点 / 夹紧 ---------- */
/*
   [2026-12-24 P12] `annealAdvBeta(ep)` 把 AWR 权重里的 β 按局号线性降下来:
       β(ep) = start + (target − start)·min(1, ep/退火局数)
   三条断言:
     * 没配退火 (start = 0 或局数 ≤ 0) ⇒ ppoAdvBeta **一个字节都不变** (老臂可复现);
     * 端点: ep=0 ⇒ start, ep=退火局数 ⇒ target;
     * 越过退火局数 ⇒ 夹在 target (不许继续往下走出 [target, start] 区间)。
*/
void testAdvBetaAnneal()
{
    std::printf("[5c] β 退火 (annealAdvBeta): 没配不动 / 端点精确 / 越界夹住\n");
    {
        RL::PPO p;
        p.ppoAdvBeta = 1.0f;                     /* = 老臂的 β */
        p.annealAdvBeta(0);                      /* start=0, episodes=0 ⇒ 不该动 */
        p.annealAdvBeta(37);
        check(p.ppoAdvBeta == 1.0f, "没配退火 (start=0/episodes=0) ⇒ ppoAdvBeta 逐位不变");
        check(p.ppoAdvBetaEpisode() == 0, "没配退火 ⇒ 局号计数也不被写");
    }
    {
        RL::PPO p;
        p.ppoAdvBetaStart = 4.0f;
        p.ppoAdvBetaTarget = 1.0f;
        p.ppoAdvBetaAnnealEpisodes = 100;
        p.ppoAdvBeta = 0.0f;
        p.annealAdvBeta(0);
        const float b0 = p.ppoAdvBeta;
        p.annealAdvBeta(50);
        const float b50 = p.ppoAdvBeta;
        p.annealAdvBeta(100);
        const float b100 = p.ppoAdvBeta;
        p.annealAdvBeta(500);
        const float b500 = p.ppoAdvBeta;
        std::printf("    β(0)=%.4f β(50)=%.4f β(100)=%.4f β(500)=%.4f  (4 -> 1 over 100 局)\n",
                    (double)b0, (double)b50, (double)b100, (double)b500);
        check(std::fabs((double)b0 - 4.0) < 1e-6, "β(0) == 起点");
        check(std::fabs((double)b50 - 2.5) < 1e-6, "β(一半局数) == 起点与终点的中点");
        check(std::fabs((double)b100 - 1.0) < 1e-6, "β(退火局数) == 终点");
        check(std::fabs((double)b500 - 1.0) < 1e-6, "越过退火局数 ⇒ 夹在终点");
        check(p.ppoAdvBetaEpisode() == 500, "局号被记下来 (读数用)");
    }
    {
        /*
           [2026-12-24 P12-fix] `advanceAdvBeta()` 是"一局一调 trainSelfPlay"那条路
           (train_ppo 的实际调用方式) 的入口: 第 1 局 β = 起点, 三局之后走到第 3 格。
           第一版把 `ep` 传进 annealAdvBeta, 而 train_ppo 每局调用时 ep 恒为 0
           ⇒ 整臂 β 停在起点 (读数: 权重均值 1.168、末行 β=4.000)。
        */
        RL::PPO p;
        p.ppoAdvBetaStart = 4.0f;
        p.ppoAdvBetaTarget = 1.0f;
        p.ppoAdvBetaAnnealEpisodes = 100;
        p.advanceAdvBeta();
        const float c1 = p.ppoAdvBeta;          /* 第 1 局 = β(1) */
        p.advanceAdvBeta();
        p.advanceAdvBeta();
        const float c3 = p.ppoAdvBeta;          /* 第 3 局 = β(3) */
        std::printf("    advanceAdvBeta: 第1局 β=%.4f, 第3局 β=%.4f (局号 %d)\n",
                    (double)c1, (double)c3, p.ppoAdvBetaEpisode());
        check(p.ppoAdvBetaEpisode() == 3, "advanceAdvBeta: 3 次调用 ⇒ 局号 3");
        check(std::fabs((double)c1 - (4.0 - 3.0 * 1.0 / 100.0)) < 1e-6,
              "advanceAdvBeta: 第 1 局 β = 起点 + (终点−起点)·1/100 (先 +1 再定 β)");
        check(std::fabs((double)c3 - (4.0 - 3.0 * 3.0 / 100.0)) < 1e-6,
              "advanceAdvBeta: 第 3 局 β = 起点 + (终点−起点)·3/100");
        /* 退火局数 = 总局数 ⇒ 最后一局正好落在终点 (这条是加分项, 直接查值) */
        for (int g = 0; g < 100; g++) { p.advanceAdvBeta(); }
        check(std::fabs((double)p.ppoAdvBeta - 1.0) < 1e-6,
              "advanceAdvBeta: 第 100 局 (退火走完) β 正好 == 终点");
    }
    {
        /* 没配退火时 advanceAdvBeta 也必须什么都不改 */
        RL::PPO p;
        p.ppoAdvBeta = 1.0f;
        p.advanceAdvBeta();
        check(p.ppoAdvBeta == 1.0f && p.ppoAdvBetaEpisode() == 0,
              "没配退火 ⇒ advanceAdvBeta 一个字节都不改");
    }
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
    check(p.ppoGaeHorizon == 0, "ppoGaeHorizon 默认 0 (= 整条轨迹求和, 改动前口径)");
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
    testGaeHorizon();
    testAdvBetaAnneal();
    testDefaultIsDistill();
    std::printf("\n=== 断言 %d 项, 失败 %d 项 ===\n", g_pass, g_fail);
    if (g_fail == 0) { std::printf("全部通过\n"); }
    return (g_fail == 0) ? 0 : 1;
}
