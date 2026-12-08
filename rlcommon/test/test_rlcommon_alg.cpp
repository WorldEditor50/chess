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
#include <memory>
#include <vector>

#include "alg/selfplay.h"
#include "nn/nn_net.h"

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

/* =========================================================================
 *  4) MoE 负载均衡辅助损失 (Switch Transformer)
 * =========================================================================
 *  三条判据:
 *   a) 非 MoE 骨干: moeAuxLoss()==0 且 backwardMoeAux() 不动梯度 (空操作);
 *   b) MoE 骨干: moeAuxLoss() 必须等于"用独立路径从路由直方图 + 门概率均值重算"的值
 *      (L = E·Σ f_i·P_i), 且 1 <= L <= E;
 *   c) 行为: 只用这一项做几十步 SGD, 路由必须**更平** (最大专家占比下降) ——
 *      这条才是"梯度方向对不对"的真正证据, 光看损失值不够。
 */
static void testMoeAuxLoss()
{
    std::printf("[alg] MoE 负载均衡损失 (L = E·Σf·P)\n");
    /* --- a) 非 MoE: 空操作 --- */
    {
        rlcommon::nn::NetConfig cfg;
        cfg.backbone = rlcommon::nn::Backbone::MLP;
        cfg.actionDim = 32;
        cfg.hidden = 16;
        rlcommon::nn::Rng rng(11);
        std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
        std::vector<float> feat((size_t)(cfg.stateDim + cfg.auxDim), 0.01f);
        (void)net->forward(feat.data(), nullptr);
        CHECK(net->moeAuxLoss() == 0.0f);
        CHECK(net->lastGateMeanProbs().empty() || net->lastGateMeanProbs().size() == 0);
        net->zeroGrad();
        net->backwardMoeAux(0.5f);
        double sum = 0.0;
        for (size_t i = 0; i < net->paramCount(); i++) {
            sum += std::fabs((double)net->grad()[i]);
        }
        CHECK_MSG(sum == 0.0, "非 MoE 骨干的 backwardMoeAux 改了梯度 (|g|=%.3e)", sum);
    }

    /* --- b) MoE: 与独立路径重算一致 --- */
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MoE;
    cfg.actionDim = 32;
    cfg.dim = 16;
    cfg.layers = 1;
    cfg.heads = 4;
    cfg.ffnHidden = 16;
    cfg.experts = 4;
    cfg.topK = 2;
    rlcommon::nn::Rng rng(4242);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    std::vector<float> feat((size_t)(cfg.stateDim + cfg.auxDim), 0.0f);
    for (size_t i = 0; i < feat.size(); i++) {
        feat[i] = 0.013f * (float)((i * 7) % 11) - 0.06f;
    }
    (void)net->forward(feat.data(), nullptr);

    const std::vector<int> hist = net->lastRoutingHistogram();
    const std::vector<float> pMean = net->lastGateMeanProbs();
    CHECK((int)hist.size() == cfg.experts);
    CHECK((int)pMean.size() == cfg.experts);
    /* 独立重算: f_i = hist_i / (T*topK), T = token 数 = 棋盘格数 + 1 个 CLS token
     * (CLS 也过 MoE FFN, 所以也占路由槽位; 用 64 会差 65/64 —— 第一版就是这么错的) */
    const double T = (double)cfg.boardSquares + 1.0;
    const double slots = T * (double)cfg.topK;
    double ref = 0.0;
    for (int e = 0; e < cfg.experts; e++) {
        ref += ((double)hist[(size_t)e] / slots) * (double)pMean[(size_t)e];
    }
    ref *= (double)cfg.experts;
    const double got = (double)net->moeAuxLoss();
    std::printf("    L(实现)=%.6f  L(独立重算)=%.6f  历史=[%d,%d,%d,%d]\n", got, ref,
                hist[0], hist[1], hist[2], hist[3]);
    CHECK_MSG(std::fabs(got - ref) < 1e-5, "L 与独立重算不一致: %.6f vs %.6f", got, ref);
    CHECK(got >= 1.0 - 1e-3 && got <= (double)cfg.experts + 1e-3);

    /* --- 写路径自检: 把全部扁平参数放大 5%, L 必须变化 (否则是 sync/forward 缓存问题) */
    {
        (void)net->forward(feat.data(), nullptr);
        const double l0 = (double)net->moeAuxLoss();
        float *p = net->parameters();
        for (size_t i = 0; i < net->paramCount(); i++) {
            p[i] *= 1.05f;
        }
        net->syncLayersFromFlat();
        (void)net->forward(feat.data(), nullptr);
        const double l1 = (double)net->moeAuxLoss();
        std::printf("    [写路径自检] 全部参数 x1.05: L %.6f -> %.6f\n", l0, l1);
        CHECK_MSG(std::fabs(l1 - l0) > 1e-6, "改了全部参数 L 却没变: sync/forward 缓存有问题");
        /* 还原 */
        for (size_t i = 0; i < net->paramCount(); i++) {
            p[i] /= 1.05f;
        }
        net->syncLayersFromFlat();
        (void)net->forward(feat.data(), nullptr);
    }

    /* --- 写路径自检 2: 只扰动"梯度非零的那 68 个位置", L 必须变化
     * (不变化就说明 backwardMoeAux 写的位置不是 gate 的参数 —— 第一版就是 offset 错) */
    {
        (void)net->forward(feat.data(), nullptr);
        net->zeroGrad();
        net->backwardMoeAux(1.0f);
        std::vector<size_t> nz;
        for (size_t i = 0; i < net->paramCount(); i++) {
            if (net->grad()[i] != 0.0f) {
                nz.push_back(i);
            }
        }
        const double l0 = (double)net->moeAuxLoss();
        float *p = net->parameters();
        /* 扰动必须**破坏对称性**: 给所有 gate 行加同一个常数只等价于给所有 logit
         * 加同一个常数 (softmax 不变), L 当然不变 —— 第一版就是这么"通过"不了的。
         * 这里按奇偶加 ±1.0。 */
        for (size_t k = 0; k < nz.size(); k++) {
            p[nz[k]] += (k % 2 == 0) ? 1.0f : -1.0f;
        }
        net->syncLayersFromFlat();
        (void)net->forward(feat.data(), nullptr);
        const double l1 = (double)net->moeAuxLoss();
        std::printf("    [写路径自检 2] 只扰动梯度非零的 %zu 个位置 [%zu..%zu] ±1.0: "
                    "L %.6f -> %.6f (paramCount=%zu)\n",
                    nz.size(), nz.empty() ? 0 : nz.front(), nz.empty() ? 0 : nz.back(), l0, l1,
                    net->paramCount());
        CHECK_MSG(std::fabs(l1 - l0) > 1e-6,
                  "扰动梯度非零位置 L 没变 => backwardMoeAux 写的不是 gate 参数");
        for (size_t k = 0; k < nz.size(); k++) {
            p[nz[k]] -= (k % 2 == 0) ? 1.0f : -1.0f;
        }
        net->syncLayersFromFlat();
        (void)net->forward(feat.data(), nullptr);
    }

    /* --- c) 行为: 只用 aux 损失做 SGD, 路由必须更平 --- */
    {
        auto maxShare = [](const std::vector<int> &h, int experts, int topK, int tokens) {
            int mx = 0;
            for (int v : h) {
                mx = std::max(mx, v);
            }
            return (double)mx / ((double)tokens * (double)topK / (double)experts);
        };
        const double before = maxShare(net->lastRoutingHistogram(), cfg.experts, cfg.topK,
                                       cfg.boardSquares + 1);
        const double lossBefore = (double)net->moeAuxLoss();
        /* 梯度量级很小 (E/T 的因子), 所以步长给大一点、步数给够; 这里量的是
         * "方向对不对", 不是"这份配方能不能直接用于训练"。 */
        const float lr = 3.0f;
        double gradSum0 = -1.0;
        size_t nz0 = 0;
        for (int step = 0; step < 200; step++) {
            (void)net->forward(feat.data(), nullptr);
            net->zeroGrad();
            net->backwardMoeAux(1.0f);
            float *p = net->parameters();
            const float *g = net->grad();
            if (step == 0) {
                double s = 0.0;
                for (size_t i = 0; i < net->paramCount(); i++) {
                    s += std::fabs((double)g[i]);
                    if (g[i] != 0.0f) {
                        nz0++;
                    }
                }
                gradSum0 = s;
            }
            for (size_t i = 0; i < net->paramCount(); i++) {
                p[i] -= lr * g[i];
            }
            net->syncLayersFromFlat();
            if (step == 0 || step == 4 || step == 199) {
                (void)net->forward(feat.data(), nullptr);
                std::printf("      step %3d: L=%.6f hist=[%d,%d,%d,%d]\n", step,
                            (double)net->moeAuxLoss(), net->lastRoutingHistogram()[0],
                            net->lastRoutingHistogram()[1], net->lastRoutingHistogram()[2],
                            net->lastRoutingHistogram()[3]);
            }
        }
        (void)net->forward(feat.data(), nullptr);
        const double after = maxShare(net->lastRoutingHistogram(), cfg.experts, cfg.topK,
                                      cfg.boardSquares + 1);
        const double lossAfter = (double)net->moeAuxLoss();
        std::printf("    |grad|_1(首步)=%.4e, 非零分量 %zu 个 (gate 参数应有 %d 个); "
                    "最大专家占比 %.3f -> %.3f (1.0 = 完全均匀); L %.4f -> %.4f\n",
                    gradSum0, nz0, cfg.experts * cfg.dim + cfg.experts, before, after,
                    lossBefore, lossAfter);
        CHECK(gradSum0 > 0.0);
        /* 只有 gate 的权重+偏置该有非零梯度 (E*dim + E 个); 大于这个数说明
         * 我们把梯度写到了别的参数上 (第一版就是 offset 错, 训了半天路由不变)。 */
        CHECK_MSG((int)nz0 == cfg.experts * cfg.dim + cfg.experts,
                  "梯度非零分量 %zu 个, 期望 %d 个 (只有 gate)", nz0,
                  cfg.experts * cfg.dim + cfg.experts);
        CHECK_MSG(lossAfter < lossBefore, "只训 aux 损失, L 没下降: %.4f -> %.4f", lossBefore,
                  lossAfter);
        CHECK_MSG(after <= before + 1e-6, "只训 aux 损失, 路由没变平: %.3f -> %.3f", before,
                  after);
    }
}

/* =========================================================================
 *  极小环境 (只为了让 TrainerBase / Evaluator 有一个真环境可用)
 * =========================================================================
 *  状态 4 维 (步数的 one-hot), 3 个动作, 走满 6 手判和。它不区分棋种 —— 这两条
 *  断言要钉的是**共用层的契约**, 不是某个游戏的规则。
 * ========================================================================= */
class MiniEnv : public rlcommon::IGameEnv
{
public:
    void reset() override { m_ply = 0; }
    int encodeState(float *out) const override
    {
        for (int i = 0; i < 4; i++) {
            out[i] = (i == (m_ply % 4)) ? 1.0f : 0.0f;
        }
        return 4;
    }
    int stateDim() const override { return 4; }
    int actionDim() const override { return 3; }
    const std::vector<int> &legalActions() const override
    {
        m_legal.clear();
        for (int a = 0; a < 3; a++) {
            m_legal.push_back(a);
        }
        return m_legal;
    }
    rlcommon::StepResult step(int action) override
    {
        rlcommon::StepResult r;
        r.reward = 0.0f;
        r.done = (++m_ply >= 6);
        (void)action;
        return r;
    }
    rlcommon::EnvResult result() const override
    {
        return m_ply >= 6 ? rlcommon::EnvResult::DRAW : rlcommon::EnvResult::ONGOING;
    }
    int sideToMove() const override { return m_ply % 2; }
    uint64_t hash() const override { return 0xC0FFEEull + (uint64_t)m_ply; }
    int moveToAction(int moveIndex) const override { return moveIndex; }
    int actionToMove(int action) const override { return action; }
    void undo() override
    {
        if (m_ply > 0) {
            m_ply--;
        }
    }
    rlcommon::IGameEnv *clone() const override { return new MiniEnv(*this); }

private:
    int m_ply = 0;
    mutable std::vector<int> m_legal;
};

/* =========================================================================
 *  A) NetEvaluator 必须先做 softmax: prior 是**概率**, 不是 logits
 * =========================================================================
 *  精确判据 (不是"看起来像分布"): 对合法动作 a,
 *      logits[a] - ln(prior[a])  必须是同一个常数  (softmax 的定义式本身)
 *  另外: 非法位 == 0; 合法位之和 == 1; 每个合法位 > 0。
 *
 *  历史: 这一格曾经是反的 (直接返回 logits), 后果不是"先验略差" ——
 *  PPO 的 p_old 用 normalizeMasked 处理它 (负值截 0 再归一), 于是 rho 在
 *  **第一次参数更新之前**就不是 1, 实测 clipFrac=0.975。B 段断言就是那个症状。
 */
static void testNetEvaluatorEmitsProbabilities()
{
    std::printf("[alg] NetEvaluator: prior 必须是合法位上的 softmax 概率\n");
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rlcommon::nn::Backbone::MLP;
    cfg.stateDim = 4;
    cfg.auxDim = 0;
    cfg.actionDim = 3;
    cfg.hidden = 8;
    rlcommon::nn::Rng rng(2026);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }

    MiniEnv env;
    env.reset();
    for (int ply = 0; ply < 3; ply++) {
        rlcommon::NetEvaluator ev(*net);
        rlcommon::Evaluation out;
        CHECK(ev.evaluate(env, out));
        CHECK_MSG((int)out.prior.size() == env.actionDim(), "prior 长度 %zu != actionDim %d",
                  out.prior.size(), env.actionDim());
        CHECK(out.fromNetwork);

        /* 原始 logits (直接从网络取, 不走 Evaluator) */
        std::vector<float> feat((size_t)env.stateDim());
        env.encodeState(feat.data());
        const rlcommon::nn::NetOut o = net->forward(feat.data(), nullptr);

        double sum = 0.0;
        double minP = 1e9;
        for (int a : env.legalActions()) {
            sum += (double)out.prior[(size_t)a];
            minP = std::min(minP, (double)out.prior[(size_t)a]);
        }
        CHECK_MSG(std::fabs(sum - 1.0) < 1e-5, "合法位之和 = %.6f (应为 1)", sum);
        CHECK_MSG(minP > 0.0, "合法位上有概率 0 (先验被饿死): min=%.3e", minP);

        /* softmax 定义式: logits - ln(p) 在合法位上恒等 */
        double c0 = 1e30, spread = 0.0;
        for (int a : env.legalActions()) {
            const double c = (double)o.policy[(size_t)a] - std::log((double)out.prior[(size_t)a]);
            if (c0 > 1e29) {
                c0 = c;
            }
            spread = std::max(spread, std::fabs(c - c0));
        }
        if (spread > 1e-4) {
            std::printf("    logits=[%.4f %.4f %.4f] prior=[%.4f %.4f %.4f] "
                        "logits-ln(p)=[%.4f ...] 偏差 %.3e\n",
                        (double)o.policy[0], (double)o.policy[1], (double)o.policy[2],
                        (double)out.prior[0], (double)out.prior[1], (double)out.prior[2], c0,
                        spread);
        }
        CHECK_MSG(spread < 1e-4,
                  "prior 不是 logits 的 softmax (logits-ln(p) 的跨度 %.3e) —— 说明还在直接"
                  "返回 logits",
                  spread);
        env.step(0);
    }
}

/* =========================================================================
 *  B) PPO 的第一次更新之前, ratio 必须恒为 1 (clipFrac == 0)
 * =========================================================================
 *  这是"p_old 与采样时的策略是否同一分布"的端到端判据, 也是 2026-12 那个
 *  logits/p_old 混用 bug 的**唯一**能自动发现的信号:
 *    epochs=1 + batch 覆盖全部样本 => 这一次更新之前网络一个参数都没动
 *    =>  rho = p(a)/p_old(a) ≡ 1  =>  |rho-1| > eps 的样本数必须是 0。
 *  1 epoch 内 clipFrac 非 0 只可能是"p_old 不是采样时的分布", 不可能是"更新幅度大"。
 */
static void testPpoRatioFreshSamples()
{
    std::printf("[alg] PPO: 首次更新前 clipFrac 必须为 0 (rho≡1)\n");
    rlcommon::TrainConfig cfg;
    cfg.trainer = rlcommon::Trainer::PPO;
    cfg.net.backbone = rlcommon::nn::Backbone::MLP;
    cfg.net.stateDim = 4;
    cfg.net.auxDim = 0;
    cfg.net.actionDim = 3;
    cfg.net.hidden = 8;
    cfg.games = 1;
    cfg.sims = 8;
    cfg.maxPlies = 6;
    cfg.epochs = 1;
    cfg.batchSize = 100000;    /* 1 个 batch = 更新前只前向一次 */
    cfg.lr = 3e-4f;
    cfg.verbose = false;
    rlcommon::nn::Rng rng(777);
    std::unique_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg.net, rng);
    CHECK(net != nullptr);
    if (!net) {
        return;
    }
    std::unique_ptr<rlcommon::TrainerBase> tr = rlcommon::makeTrainer(
        cfg, *net, [] { return std::unique_ptr<rlcommon::IGameEnv>(new MiniEnv()); });
    CHECK(tr != nullptr);
    if (!tr) {
        return;
    }
    std::vector<rlcommon::Sample> samples;
    const rlcommon::GameStats gs = tr->playGame(samples);
    std::printf("    自对弈: plies=%d samples=%d result=%d\n", gs.plies, gs.samples,
                (int)gs.result);
    CHECK(gs.samples > 0);
    CHECK((int)samples.size() == gs.samples);
    if (samples.empty()) {
        return;
    }

    /* p_old 必须是"采样时那一手的概率", 至少得是个正的合法概率 */
    double worstP = 1e9;
    for (const rlcommon::Sample &s : samples) {
        CHECK(s.oldPolicy.size() == s.mask.size());
        if (s.action < 0) {
            continue;
        }
        worstP = std::min(worstP, (double)s.oldPolicy[(size_t)s.action]);
    }
    CHECK_MSG(worstP > 1e-4, "样本动作上的 p_old 最小只有 %.3e (说明 p_old 不是概率分布)",
              worstP);

    const rlcommon::TrainStats st = tr->trainBatch(samples);
    std::printf("    policyLoss=%.4f valueLoss=%.4f entropy=%.3f clipFrac=%.3f\n",
                st.policyLoss, st.valueLoss, st.entropy, st.clipFraction);
    CHECK_MSG(st.clipFraction == 0.0, "首次更新前 clipFrac=%.3f (必须为 0; 非 0 表示 p_old "
                                      "不是采样时的分布)",
              st.clipFraction);
}

int main()
{
    testPpoGradNumeric();
    testPpoGradClipped();
    testGae();
    testMoeAuxLoss();
    testNetEvaluatorEmitsProbabilities();
    testPpoRatioFreshSamples();
    std::printf("==== test_rlcommon_alg: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
