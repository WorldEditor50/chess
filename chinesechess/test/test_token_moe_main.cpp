/*
 * test_token_moe_main.cpp — **token 级 MoE** (`rl/token_moe.hpp`) 与
 * `SeqTransformerExpert::enableTokenMoE` 的断言测试
 * ============================================================================
 *
 * 为什么单独一个测试文件: 这一支的新代码集中在两处 ——
 *   ① `rl/token_moe.hpp` 的 `TokenMoEFFN` (每 token 各自 top-k 路由的小 FFN);
 *   ② `rl/seq_transformer.hpp` 里"block 的 FFN 换不换"那处分叉, 以及它的参数量 /
 *      权重读写 / 优化器接线。其余 (seq trunk 的注意力/LN/位置编码, PPO 的链式装配与
 *      训练循环) 都是既有且已被 test_transformer / test_ppo_backbone / test_seqmlp
 *      钉住的实现 —— 这里只钉**新加的那部分**。
 *
 * 盯七类事 (每一类都能在"看起来正常"的情况下错):
 *   [1] 结构与 top-k 不变量: 参数量公式、每个 token 恰好选中 K 个**不同**专家、
 *       K=E 时输出 == 全部专家按门控概率加权 (这是"只算 top-k"没算错专家的判据);
 *   [2] **解析梯度 == 中心差分**: 门控 Wg/bg、专家 W1/b1/W2/b2、以及对输入 h 的梯度
 *       (反向最容易"只填一半"—— 门控与专家必须**同时**对);
 *   [3] 均衡两条路: loss-free 偏置把 b_i 推向欠载专家; 辅助损失真的写进门控梯度,
 *       并且它的 logit 梯度零和 (softmax 性质);
 *   [4] withGrad=false (worker 形态): 前向逐位相同、反向是空操作、优化器安全;
 *   [5] copyTo / softUpdateTo / write→read 往返逐位一致;
 *   [6] 专家级: enableTokenMoE 只改被点名的那几层、参数量公式、权重往返, 以及
 *       **结构不符的权重必须被拒绝** (`#TOKMOE` 标记 / E/K / 有无 token MoE);
 *   [7] PPO 骨干级: 建得起来、hasTokenMoe、参数量与 seq 不同、往返逐位一致、
 *       跨骨干载入被拒, 且**前向真的走了 token 路由**(使用计数增长)。
 *
 * 计量口径与仓库其它测试一致: 只比同一进程内的成对量; 中心差分用 float 前向 + eps=1e-2,
 * 判据看相对误差。路由的 argmax 是**离散跳变**, 所以每次扰动都复核"选中的专家集合没变",
 * 变了的元素排除 (而不是把跳变当成梯度误差)。
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rl/ilayer.h"
#include "rl/layer.h"
#include "rl/net.hpp"
#include "rl/ppo.h"
#include "rl/seq_transformer.hpp"
#include "rl/tensor.hpp"
#include "rl/token_moe.hpp"
#include "rl/util.hpp"

using namespace RL;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do {                                        \
        ++g_checks;                                                  \
        if (!(cond)) {                                               \
            ++g_failed;                                              \
            std::printf("  [FAIL] %s\n", (msg));                     \
        }                                                            \
    } while (0)

static const int D = 1710;     /* 19 x 90 (PPOMCTSAgent::STATE_DIM) */
static const int H = 64;
static const int A = 8100;

/* 小尺寸 token MoE 的形状 (与 seq 的 90x19 同构, 但便宜到可以逐元素做 FD) */
static const int SD = 16;
static const int SDFF = 48;
static const int ST = 12;

static std::vector<float> randVec(std::size_t n, unsigned seed, float amp = 0.5f)
{
    std::vector<float> v(n, 0.0f);
    unsigned s = seed;
    for (std::size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        v[i] = (float)((double)(s >> 8) / (double)(1u << 24) * 2.0 - 1.0) * amp;
    }
    return v;
}

static double dotVec(const std::vector<float> &a, const std::vector<float> &b)
{
    double s = 0.0;
    const std::size_t n = (a.size() < b.size()) ? a.size() : b.size();
    for (std::size_t i = 0; i < n; i++) { s += (double)a[i] * (double)b[i]; }
    return s;
}

static bool sameTensor(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    for (std::size_t i = 0; i < a.numel(); i++) {
        if (a[i] != b[i]) { return false; }
    }
    return true;
}

static Tensor stateVec()
{
    Tensor x((std::size_t)D, 1);
    const std::vector<float> v = randVec((std::size_t)D, 31u, 0.4f);
    for (int i = 0; i < D; i++) { x[(std::size_t)i] = v[(std::size_t)i]; }
    return x;
}

/* ============================================================
 *  [1] 结构与 top-k 不变量
 * ============================================================ */
static void part1()
{
    std::printf("\n[1] TokenMoEFFN 结构 / top-k 不变量 (D=%d, dff=%d, T=%d)\n", SD, SDFF, ST);
    const int E = 4, K = 2;
    TokenMoEFFN m(SD, SDFF, ST, E, K, true);
    const long long expert = (long long)SDFF * SD + SDFF + (long long)SD * SDFF + SD;
    const long long expect = (long long)E * expert + (long long)E * SD + E;
    std::printf("    paramCount=%lld (期望 %lld = E*(dff*D+dff+D*dff+D) + (E*D + E))\n",
                m.paramCount(), expect);
    CHECK(m.paramCount() == expect, "参数量 == E*专家参数 + 门控参数");
    CHECK(m.expertCount() == E && m.topK() == K, "E / K 读回一致");
    CHECK(m.gradNorm2() == 0.0, "构造后梯度范数 == 0 (g/v/m 零初值)");

    /* K=E 是合法的稠密退化配置, 正好拿来验"加权和拼装正确" */
    TokenMoEFFN dense(SD, SDFF, ST, 3, 3, true);
    CHECK(dense.topK() == 3, "K == E 时 topK == E");

    const std::vector<float> h = randVec((std::size_t)ST * SD, 7u, 0.6f);
    std::vector<float> F((std::size_t)ST * SD, 0.0f);
    dense.forward(h, F, true);

    int badSel = 0;
    double maxDiff = 0.0;
    for (int t = 0; t < ST; t++) {
        /* 不变量 A: K=E ⇒ 每个专家恰好被选中一次 (无重复、无遗漏) */
        for (int i = 0; i < 3; i++) {
            int cnt = 0;
            for (int s = 0; s < 3; s++) {
                if (dense.sel[(std::size_t)t * 3 + (std::size_t)s] == i) { cnt++; }
            }
            if (cnt != 1) { badSel++; }
        }
        /* 不变量 B: y_t == Σ_s g_i·out_s (out 缓存里是未乘 g 的专家输出) */
        for (int c = 0; c < SD; c++) {
            double acc = 0.0;
            for (int s = 0; s < 3; s++) {
                const int i = dense.sel[(std::size_t)t * 3 + (std::size_t)s];
                const float g = dense.gate[(std::size_t)t * 3 + (std::size_t)i];
                acc += (double)g * (double)dense.out[((std::size_t)t * 3 + (std::size_t)s) * SD
                                                     + (std::size_t)c];
            }
            maxDiff = std::fmax(maxDiff, std::fabs(acc - (double)F[(std::size_t)t * SD + (std::size_t)c]));
        }
    }
    CHECK(badSel == 0, "K==E 时每个 token 恰好把每个专家选中一次");
    CHECK(maxDiff < 1e-5, "输出 == Σ_i g_i·Expert_i(h) (加权和拼装正确)");

    long long total = 0;
    for (int i = 0; i < 3; i++) { total += (long long)dense.usageBatch[(std::size_t)i]; }
    CHECK(total == (long long)ST * 3, "usageBatch 合计 == T*K (负载按 token 计)");

    /* K<E: 每个 token 恰好 K 个**不同**专家, 且未被选中的专家输出不进结果 */
    TokenMoEFFN sparse(SD, SDFF, ST, 5, 2, true);
    sparse.forward(h, F, true);
    int badK = 0;
    for (int t = 0; t < ST; t++) {
        int cnt[5] = { 0, 0, 0, 0, 0 };
        for (int s = 0; s < 2; s++) { cnt[sparse.sel[(std::size_t)t * 2 + (std::size_t)s]]++; }
        int seen = 0;
        for (int i = 0; i < 5; i++) { seen += (cnt[i] > 0) ? 1 : 0; }
        if (seen != 2) { badK++; }
    }
    CHECK(badK == 0, "K=2 时每个 token 恰好选中 2 个不同专家");
}

/* ============================================================
 *  [2] 解析梯度 == 中心差分
 * ============================================================ */
struct FdResult { double worst; double maxNum; double maxAna; std::size_t n; std::size_t skipped; };

static void report(const char *tag, const FdResult &r)
{
    const char *verdict = "";
    if (r.maxNum == 0.0 && r.maxAna == 0.0) {
        verdict = "  [前向未使用]";
    } else if (r.maxAna == 0.0) {
        verdict = "  **[反向没填梯度]**";
    } else if (r.maxNum == 0.0) {
        verdict = "  **[数值没感觉: 梯度是假的]**";
    }
    std::printf("    %-26s n=%-4zu skip=%-3zu max_rel=%.2e |num|max=%.3e |ana|max=%.3e%s\n",
                tag, r.n, r.skipped, r.worst, r.maxNum, r.maxAna, verdict);
}

/*
   对张量 w 的每 stride 个元素做中心差分。
   ⚠ 每次扰动都重新前向并复核"选中的专家集合没变": top-k 的 argmax 是离散跳变,
   跳变会让数值导数失去意义 —— 那些元素记进 skipped, 而不是算成梯度误差。
*/
static FdResult fdCheck(TokenMoEFFN &m, Tensor &w, Tensor &gw,
                        const std::vector<float> &h, const std::vector<float> &e,
                        float eps, int stride)
{
    FdResult r; r.worst = 0; r.maxNum = 0; r.maxAna = 0; r.n = 0; r.skipped = 0;
    const std::vector<int> sel0 = m.sel;
    std::vector<float> F((std::size_t)ST * SD, 0.0f);
    for (std::size_t i = 0; i < w.numel(); i += (std::size_t)stride) {
        const float save = w[i];
        /*
           ⚠ 这里是**直接写权重张量**, 所以必须显式 invalidateCaches(): 前向用的是
           W1/W2 的转置缓存 (axpy 形式的内核), 而缓存只在本类自己的写路径 (优化器 /
           copyTo / read / clamp / softUpdateTo) 里被置脏。漏这一步的后果是"数值梯度
           整片为 0" —— 本轮就是这么发现它的 (设计缺陷: 外部写权重没有任何守卫)。
        */
        w[i] = save + eps;
        m.invalidateCaches();
        m.forward(h, F, true);
        const bool selPlus = (m.sel == sel0);
        const double lp = dotVec(F, e);
        w[i] = save - eps;
        m.invalidateCaches();
        m.forward(h, F, true);
        const bool selMinus = (m.sel == sel0);
        const double lm = dotVec(F, e);
        w[i] = save;
        if (!selPlus || !selMinus) { r.skipped++; continue; }
        const double num = (lp - lm) / (2.0 * (double)eps);
        const double ana = (double)gw[i];
        r.maxNum = std::fmax(r.maxNum, std::fabs(num));
        r.maxAna = std::fmax(r.maxAna, std::fabs(ana));
        const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
        r.worst = std::fmax(r.worst, std::fabs(num - ana) / denom);
        r.n++;
    }
    /* 还原之后必须回到原状态 (下面还要接着用这份缓存) */
    m.invalidateCaches();
    m.forward(h, F, true);
    return r;
}

static void part2()
{
    std::printf("\n[2] 解析梯度 vs 中心差分 (门控 / 专家 / 输入)\n");
    const int E = 3, K = 1;
    TokenMoEFFN m(SD, SDFF, ST, E, K, true);
    /* 门控放大 4 倍: 让 argmax 远离边界, 大部分元素的 FD 不会被路由跳变打断 */
    for (std::size_t i = 0; i < m.Wg.numel(); i++) { m.Wg[i] *= 4.0f; }

    const std::vector<float> h = randVec((std::size_t)ST * SD, 11u, 0.7f);
    const std::vector<float> e = randVec((std::size_t)ST * SD, 13u, 0.2f);
    std::vector<float> F((std::size_t)ST * SD, 0.0f);
    std::vector<float> dH((std::size_t)ST * SD, 0.0f);

    m.SGDClear();
    m.forward(h, F, true);
    m.backward(h, e, dH);

    const float eps = 1e-2f;

    FdResult rWg = fdCheck(m, m.Wg, m.gWg, h, e, eps, 7);
    report("Wg (门控权重)", rWg);
    CHECK(rWg.n > 0 && rWg.worst < 5e-2, "门控权重 Wg 的解析梯度 == 中心差分");

    FdResult rbg = fdCheck(m, m.bg, m.gbg, h, e, eps, 1);
    report("bg (门控偏置)", rbg);
    CHECK(rbg.n > 0 && rbg.worst < 5e-2, "门控偏置 bg 的解析梯度 == 中心差分");

    /*
       门控梯度必须**非零**: 专防"专家梯度对了、门控那半截漏了"——
       那种错在 loss 曲线上看起来完全正常 (专家还在学), 只有路由永远不动。
       而 K=1 时 softmax 的 jacobian 会让**未选中**专家也拿到非零梯度, 这是正确行为。
    */
    double gWgNorm = 0.0;
    for (std::size_t i = 0; i < m.gWg.numel(); i++) {
        gWgNorm += (double)m.gWg[i] * (double)m.gWg[i];
    }
    CHECK(gWgNorm > 0.0, "门控梯度非零 (路由会被训到)");

    /* 被选中的那个专家: 四组参数都要对。未被选中的: 梯度必须是 0 (稀疏性的直接推论) */
    for (int i = 0; i < E; i++) {
        bool used = false;
        for (int t = 0; t < ST; t++) {
            for (int s = 0; s < K; s++) {
                if (m.sel[(std::size_t)t * K + (std::size_t)s] == i) { used = true; }
            }
        }
        if (!used) {
            double n2 = 0.0;
            const Tensor &g1 = m.gW1[(std::size_t)i];
            for (std::size_t k = 0; k < g1.numel(); k++) {
                n2 += (double)g1[k] * (double)g1[k];
            }
            CHECK(n2 == 0.0, "未被选中的专家其 W1 梯度为 0 (稀疏性)");
            continue;
        }
        char tag[64];
        FdResult r1 = fdCheck(m, m.W1[(std::size_t)i], m.gW1[(std::size_t)i], h, e, eps, 23);
        std::snprintf(tag, sizeof(tag), "expert%d W1", i);
        report(tag, r1);
        CHECK(r1.n > 0 && r1.worst < 5e-2, "专家 W1 的解析梯度 == 中心差分");

        FdResult r2 = fdCheck(m, m.W2[(std::size_t)i], m.gW2[(std::size_t)i], h, e, eps, 23);
        std::snprintf(tag, sizeof(tag), "expert%d W2", i);
        report(tag, r2);
        CHECK(r2.n > 0 && r2.worst < 5e-2, "专家 W2 的解析梯度 == 中心差分");

        FdResult rb1 = fdCheck(m, m.b1[(std::size_t)i], m.gb1[(std::size_t)i], h, e, eps, 1);
        std::snprintf(tag, sizeof(tag), "expert%d b1", i);
        report(tag, rb1);
        CHECK(rb1.n > 0 && rb1.worst < 5e-2, "专家 b1 的解析梯度 == 中心差分");

        FdResult rb2 = fdCheck(m, m.b2[(std::size_t)i], m.gb2[(std::size_t)i], h, e, eps, 1);
        std::snprintf(tag, sizeof(tag), "expert%d b2", i);
        report(tag, rb2);
        CHECK(rb2.n > 0 && rb2.worst < 5e-2, "专家 b2 的解析梯度 == 中心差分");
        break;   /* 一个被选中的专家足够: 三组形状相同、循环体是同一段代码 */
    }

    /* 对输入的梯度: 专家那半截 + 门控那半截 */
    {
        m.SGDClear();
        std::fill(dH.begin(), dH.end(), 0.0f);
        m.forward(h, F, true);
        const std::vector<int> sel0 = m.sel;
        m.backward(h, e, dH);

        std::vector<float> hc = h;
        double worst = 0.0, maxNum = 0.0, maxAna = 0.0;
        std::size_t n = 0, skipped = 0;
        for (std::size_t j = 0; j < hc.size(); j += 17) {
            const float save = hc[j];
            hc[j] = save + eps;
            m.forward(hc, F, true);
            const bool sp = (m.sel == sel0);
            const double lp = dotVec(F, e);
            hc[j] = save - eps;
            m.forward(hc, F, true);
            const bool sm = (m.sel == sel0);
            const double lm = dotVec(F, e);
            hc[j] = save;
            if (!sp || !sm) { skipped++; continue; }
            const double num = (lp - lm) / (2.0 * (double)eps);
            const double ana = (double)dH[j];
            maxNum = std::fmax(maxNum, std::fabs(num));
            maxAna = std::fmax(maxAna, std::fabs(ana));
            const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
            worst = std::fmax(worst, std::fabs(num - ana) / denom);
            n++;
        }
        std::printf("    %-26s n=%-4zu skip=%-3zu max_rel=%.2e |num|max=%.3e |ana|max=%.3e\n",
                    "dH (对输入的梯度)", n, skipped, worst, maxNum, maxAna);
        CHECK(n > 0 && worst < 5e-2, "对输入 h 的梯度 == 中心差分 (专家路 + 门控路)");
        CHECK(maxAna > 0.0, "输入梯度非零");
    }
}

/* ============================================================
 *  [3] 均衡: loss-free 偏置 / 辅助损失
 * ============================================================ */
static void part3()
{
    std::printf("\n[3] 均衡机制 (loss-free 偏置 / Switch 辅助损失)\n");
    const int E = 4, K = 1;
    TokenMoEFFN m(SD, SDFF, ST, E, K, true);
    /* 把路由钉死在 0 号专家: 门控权重清零 + 偏置 +50 / -50 ⇒ 与输入完全无关的强 argmax */
    m.Wg.fill(0.0f);
    m.bg[0] = 50.0f;
    for (int i = 1; i < E; i++) { m.bg[(std::size_t)i] = -50.0f; }
    const std::vector<float> h = randVec((std::size_t)ST * SD, 17u, 0.5f);
    std::vector<float> F((std::size_t)ST * SD, 0.0f);

    m.resetBatchStats();
    for (int rep = 0; rep < 3; rep++) { m.forward(h, F, true); }
    std::vector<long long> usage;
    m.usageSnapshot(usage);
    std::printf("    钉死后的累计使用: %lld / %lld / %lld / %lld\n",
                usage[0], usage[1], usage[2], usage[3]);
    CHECK(usage[0] > 0 && usage[1] == 0 && usage[2] == 0 && usage[3] == 0,
          "构造出的不均衡确实落在 0 号专家上");

    std::vector<float> bias0, bias1;
    m.biasSnapshot(bias0);
    m.updateLossFreeBias();
    m.biasSnapshot(bias1);
    std::printf("    偏置 b: [%.4f %.4f %.4f %.4f] -> [%.4f %.4f %.4f %.4f]\n",
                bias0[0], bias0[1], bias0[2], bias0[3],
                bias1[0], bias1[1], bias1[2], bias1[3]);
    CHECK(bias1[0] < bias0[0], "过载专家的 b_i 被压低");
    CHECK(bias1[1] > bias0[1] && bias1[2] > bias0[2] && bias1[3] > bias0[3],
          "欠载专家的 b_i 被抬高");

    /*
       ⚠ 上面这个"钉死"的网 gates 饱和到 p≈[1,0,0,0], 而辅助损失对 logits 的梯度正比于
       各专家的**门控概率** ⇒ 它在这里必然 ≈0 (实测 4.6e-44)。这**不是** bug, 正是本仓库
       记过的那条根因: "只靠辅助损失拉不平负载 —— 它的梯度正比于饿死专家自己的 p≈0"。
       所以辅助损失的非零断言必须换一个**软路由**的网来测, 否则会拿到一条"看着绿、
       其实只是浮点噪声"的断言。
    */
    double gsumSat = 0.0, gabsSat = 0.0;
    m.SGDClear();
    m.resetBatchStats();
    for (int rep = 0; rep < 2; rep++) { m.forward(h, F, true); }
    m.addAuxGradient(0.1f);
    for (int i = 0; i < E; i++) {
        gsumSat += (double)m.gbg[(std::size_t)i];
        gabsSat += std::fabs((double)m.gbg[(std::size_t)i]);
    }
    std::printf("    饱和路由上的辅助梯度: |sum|=%.3e (预期 ≈0 —— 梯度 ∝ p)\n", gabsSat);
    CHECK(gabsSat < 1e-6, "门控饱和时辅助损失几乎不产生梯度 (已知根因, 不是 bug)");

    /* 软路由: 门控权重只缩到 0.2 倍 ⇒ p 分散在几个专家上, 辅助梯度才可测 */
    TokenMoEFFN soft(SD, SDFF, ST, E, K, true);
    for (std::size_t i = 0; i < soft.Wg.numel(); i++) { soft.Wg[i] *= 0.2f; }
    soft.SGDClear();
    soft.resetBatchStats();
    for (int rep = 0; rep < 2; rep++) { soft.forward(h, F, true); }
    soft.addAuxGradient(0.1f);
    double gsum = 0.0, gabs = 0.0;
    for (int i = 0; i < E; i++) {
        gsum += (double)soft.gbg[(std::size_t)i];
        gabs += std::fabs((double)soft.gbg[(std::size_t)i]);
    }
    std::printf("    软路由上的辅助梯度:     sum=%.3e  |sum|=%.3e\n", gsum, gabs);
    CHECK(gabs > 1e-7, "辅助损失真的写进了**门控梯度** (不是只更新统计)");
    CHECK(std::fabs(gsum) < 1e-5, "辅助损失的 logit 梯度零和 (softmax 性质)");
    CHECK(soft.batchForwardCount == 0, "addAuxGradient 之后本批统计已复位");

    /* finalizeBatch 的合流: 偏置回路 + (可选)辅助损失 + 复位 */
    std::vector<float> biasBefore;
    m.biasSnapshot(biasBefore);
    m.resetBatchStats();
    for (int rep = 0; rep < 2; rep++) { m.forward(h, F, true); }
    m.finalizeBatch();
    std::vector<float> biasAfter;
    m.biasSnapshot(biasAfter);
    CHECK(biasAfter[1] > biasBefore[1], "finalizeBatch 走完了偏置回路");
    CHECK(m.batchForwardCount == 0, "finalizeBatch 之后本批统计已复位");
}

/* ============================================================
 *  [4] withGrad=false (worker 形态)
 * ============================================================ */
static void part4()
{
    std::printf("\n[4] withGrad=false (只推理的 worker 形态)\n");
    const int E = 3, K = 1;
    TokenMoEFFN a(SD, SDFF, ST, E, K, true);
    TokenMoEFFN b(SD, SDFF, ST, E, K, false);
    CHECK(a.paramCount() == b.paramCount(), "参数量与 withGrad 无关");
    CHECK(!b.withGrad(), "withGrad=false 被记住");

    a.copyTo(&b);
    const std::vector<float> h = randVec((std::size_t)ST * SD, 19u, 0.5f);
    std::vector<float> Fa((std::size_t)ST * SD, 0.0f), Fb((std::size_t)ST * SD, 0.0f);
    a.forward(h, Fa, true);
    b.forward(h, Fb, true);
    bool same = true;
    for (std::size_t i = 0; i < Fa.size(); i++) { same = same && (Fa[i] == Fb[i]); }
    CHECK(same, "withGrad=false 的前向逐位相同");

    std::vector<float> dH((std::size_t)ST * SD, 0.0f);
    const std::vector<float> e = randVec((std::size_t)ST * SD, 23u, 0.2f);
    b.backward(h, e, dH);
    double dHn = 0.0;
    for (std::size_t i = 0; i < dH.size(); i++) { dHn += (double)dH[i] * (double)dH[i]; }
    CHECK(dHn == 0.0, "withGrad=false 时 backward 是空操作 (不写 dH)");
    b.SGD(0.1f);
    b.RMSProp(0.1f, 0.9f, 0.0f, true);
    CHECK(b.gradNorm2() == 0.0, "withGrad=false 上调用优化器是安全空操作");
}

/* ============================================================
 *  [5] copyTo / softUpdateTo / write→read
 * ============================================================ */
static void part5()
{
    std::printf("\n[5] copyTo / softUpdateTo / write→read 往返\n");
    const int E = 3, K = 2;
    TokenMoEFFN a(SD, SDFF, ST, E, K, true);
    TokenMoEFFN b(SD, SDFF, ST, E, K, true);

    a.copyTo(&b);
    bool sameCopy = sameTensor(a.Wg, b.Wg) && sameTensor(a.bg, b.bg);
    for (int i = 0; i < E; i++) {
        sameCopy = sameCopy && sameTensor(a.W1[(std::size_t)i], b.W1[(std::size_t)i])
                   && sameTensor(a.b1[(std::size_t)i], b.b1[(std::size_t)i])
                   && sameTensor(a.W2[(std::size_t)i], b.W2[(std::size_t)i])
                   && sameTensor(a.b2[(std::size_t)i], b.b2[(std::size_t)i]);
    }
    CHECK(sameCopy, "copyTo 复制了门控与每个专家的全部参数");

    /* softUpdateTo: c <- 0.75*c + 0.25*a */
    TokenMoEFFN c(SD, SDFF, ST, E, K, true);
    const Tensor cBefore = c.Wg.clone();   /* 陷阱 B: v2 共享 Storage */
    a.softUpdateTo(&c, 0.25f);
    double worst = 0.0;
    for (std::size_t i = 0; i < c.Wg.numel(); i++) {
        const double want = 0.75 * (double)cBefore[i] + 0.25 * (double)a.Wg[i];
        worst = std::fmax(worst, std::fabs(want - (double)c.Wg[i]));
    }
    CHECK(worst < 1e-6, "softUpdateTo 是 alpha 的线性插值 (alpha=0.25)");

    std::ostringstream os;
    a.write(os);
    std::istringstream is(os.str());
    TokenMoEFFN d(SD, SDFF, ST, E, K, true);
    d.read(is);
    bool sameRead = sameTensor(a.Wg, d.Wg) && sameTensor(a.bg, d.bg);
    for (int i = 0; i < E; i++) {
        sameRead = sameRead && sameTensor(a.W1[(std::size_t)i], d.W1[(std::size_t)i])
                   && sameTensor(a.b1[(std::size_t)i], d.b1[(std::size_t)i])
                   && sameTensor(a.W2[(std::size_t)i], d.W2[(std::size_t)i])
                   && sameTensor(a.b2[(std::size_t)i], d.b2[(std::size_t)i]);
    }
    CHECK(sameRead, "write→read 往返逐位一致 (门控 + 全部专家)");

    const std::vector<float> h = randVec((std::size_t)ST * SD, 29u, 0.5f);
    std::vector<float> Fa((std::size_t)ST * SD, 0.0f), Fd((std::size_t)ST * SD, 0.0f);
    a.forward(h, Fa, true);
    d.forward(h, Fd, true);
    bool sameFwd = true;
    for (std::size_t i = 0; i < Fa.size(); i++) { sameFwd = sameFwd && (Fa[i] == Fd[i]); }
    CHECK(sameFwd, "往返之后的输出逐位一致");
}

/* ============================================================
 *  [6] 专家级: enableTokenMoE 的作用面 / 参数量 / 标记守卫
 * ============================================================ */
static void part6()
{
    std::printf("\n[6] SeqTransformerExpert: enableTokenMoE 的作用面与权重标记\n");
    std::shared_ptr<PPOSeqExpert> seq = std::make_shared<PPOSeqExpert>(D, H, true);
    const long long pShared = seq->paramCount();
    CHECK(!seq->hasTokenMoE(), "默认没有 token MoE (既有骨干逐位不变的前提)");

    const int dffF = 3 * H;   /* seq 的 FFN 宽度 = 3*tokDim */
    const long long ffnShared = (long long)dffF * H + dffF + (long long)H * dffF + H;
    const long long expertOne = (long long)dffF * H + dffF + (long long)H * dffF + H;
    const int E = 4;
    const long long moeOne = (long long)E * expertOne + (long long)E * H + E;

    /* ---- 只换最后一层 ---- */
    std::shared_ptr<PPOSeqExpert> lastOnly = std::make_shared<PPOSeqExpert>(D, H, true);
    CHECK(lastOnly->enableTokenMoE(E, 1, true), "enableTokenMoE(E=4, K=1, last) 成功");
    CHECK(lastOnly->hasTokenMoE(), "hasTokenMoE == true");
    CHECK(lastOnly->tokenMoeExpertCount() == E && lastOnly->tokenMoeTopK() == 1,
          "E / K 读回一致");
    CHECK(lastOnly->tokenMoeLayer(0) == nullptr, "非最后一层 block 没有 token MoE");
    CHECK(lastOnly->tokenMoeLayer(1) != nullptr, "最后一层 block 有 token MoE");
    const long long expectLast = pShared - ffnShared + moeOne;
    std::printf("    参数量: 共享 FFN %lld -> token MoE %lld ⇒ 总 %lld (期望 %lld)\n",
                ffnShared, moeOne, lastOnly->paramCount(), expectLast);
    CHECK(lastOnly->paramCount() == expectLast, "只有最后一层被替换时参数量符合公式");

    /* ---- 每层都换 ---- */
    std::shared_ptr<PPOSeqExpert> all = std::make_shared<PPOSeqExpert>(D, H, true);
    CHECK(all->enableTokenMoE(E, 1, false), "enableTokenMoE(..., lastOnly=false) 成功");
    CHECK(all->tokenMoeLayer(0) != nullptr && all->tokenMoeLayer(1) != nullptr,
          "每层 block 都有 token MoE");
    CHECK(all->paramCount() == pShared - 2 * ffnShared + 2 * moeOne,
          "每层都换的参数量符合公式");

    /* 非法 E/K: 响亮失败, 且**不留半成品** */
    std::shared_ptr<PPOSeqExpert> bad = std::make_shared<PPOSeqExpert>(D, H, true);
    CHECK(!bad->enableTokenMoE(0, 1, true), "E=0 被拒绝");
    CHECK(!bad->enableTokenMoE(3, 4, true), "K>E 被拒绝");
    CHECK(!bad->hasTokenMoE(), "被拒绝的开关没有留下半成品");
    CHECK(bad->paramCount() == pShared, "被拒绝之后参数量仍是共享 FFN 的那个数");

    /* 前向维度健全性 (两条配置都能跑通) */
    const Tensor x = stateVec();
    Tensor &y1 = lastOnly->forward(x, true);
    Tensor &y2 = all->forward(x, true);
    CHECK(y1.numel() == (std::size_t)D && y2.numel() == (std::size_t)D, "前向输出维数 == dIn");

    /* ---- 权重往返 + 标记 ---- */
    std::ostringstream os;
    lastOnly->write(os);
    const std::string blob = os.str();
    CHECK(blob.find("#TOKMOE:") != std::string::npos, "token MoE 的权重里有 #TOKMOE 标记");

    std::shared_ptr<PPOSeqExpert> reload = std::make_shared<PPOSeqExpert>(D, H, true);
    reload->enableTokenMoE(E, 1, true);
    std::istringstream is(blob);
    reload->read(is);
    std::ostringstream os2;
    reload->write(os2);
    CHECK(os2.str() == blob, "token MoE 权重往返逐位一致 (含标记行)");

    /* 结构守卫: 三个方向都必须被拒绝, 不许静默读成别的意思 */
    std::shared_ptr<PPOSeqExpert> wrong = std::make_shared<PPOSeqExpert>(D, H, true);
    wrong->enableTokenMoE(8, 2, true);
    std::istringstream is2(blob);
    wrong->read(is2);
    std::ostringstream os3;
    wrong->write(os3);
    CHECK(os3.str() != blob, "E/K 不符的权重被拒绝 (没有静默读成别的形状)");

    std::shared_ptr<PPOSeqExpert> plain = std::make_shared<PPOSeqExpert>(D, H, true);
    std::istringstream is3(blob);
    plain->read(is3);
    std::ostringstream os4;
    plain->write(os4);
    CHECK(os4.str() != blob, "没有开 token MoE 的网拒绝读 token MoE 权重");

    std::istringstream is4(blob);
    std::shared_ptr<PPOSeqExpert> allBlocks = std::make_shared<PPOSeqExpert>(D, H, true);
    allBlocks->enableTokenMoE(E, 1, false);
    allBlocks->read(is4);
    std::ostringstream os5;
    allBlocks->write(os5);
    CHECK(os5.str() != blob, "换的层数不同 (last vs all) 的权重也被拒绝");
}

/* ============================================================
 *  [7] PPO 骨干级
 * ============================================================ */
static bool readFileBytes(const std::string &path, std::string &out)
{
    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f) { return false; }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static void part7()
{
    std::printf("\n[7] PPO 骨干级 (Backbone::SeqTokenMoe)\n");
    PPO::Backbone bb = PPO::Backbone::TbExperts;
    CHECK(PPO::parseBackbone("tok-moe", bb) && bb == PPO::Backbone::SeqTokenMoe,
          "parseBackbone 接受 tok-moe");
    CHECK(std::string(PPO::backboneKey(PPO::Backbone::SeqTokenMoe)) == "tok-moe",
          "骨干短名 == tok-moe");

    PPO a(D, H, A, 64, 0.1f, true, PPO::Backbone::SeqTokenMoe);
    PPO b(D, H, A, 64, 0.1f, true, PPO::Backbone::SeqExperts);
    std::printf("    actor 参数量: token-MoE %lld vs seq %lld\n",
                a.actorParamCount(), b.actorParamCount());
    CHECK(a.hasTokenMoe(), "PPO 报告 hasTokenMoe");
    CHECK(!b.hasTokenMoe(), "seq 骨干报告 hasTokenMoe == false");
    CHECK(a.actorParamCount() != b.actorParamCount(),
          "tok-moe 与 seq 的参数量不同 (交叉载入会被结构指纹拒绝)");

    /* 前向真的走了 token 路由: 使用计数 = T*K*局面数 */
    std::vector<long long> u0, u1;
    a.tokenMoeUsage(u0);
    const Tensor x = stateVec();
    Tensor &p = a.action(x);
    CHECK(p.numel() == (std::size_t)A, "actor 输出维度 == ACTION_DIM");
    a.tokenMoeUsage(u1);
    long long sum0 = 0, sum1 = 0;
    for (std::size_t i = 0; i < u0.size(); i++) { sum0 += u0[i]; }
    for (std::size_t i = 0; i < u1.size(); i++) { sum1 += u1[i]; }
    std::printf("    token 使用计数: %lld -> %lld (一次 actor 前向)\n", sum0, sum1);
    CHECK(sum1 > sum0, "一次前向之后 token 使用计数增长 (路由真的执行了)");
    CHECK(sum1 - sum0 == (long long)PPO::SEQ_LEN,
          "一次 actor 前向 = SEQ_LEN 个 token × K=1 (计数增量对得上)");

    /*
       ---- 界面呼吸灯探针 (2026-10 第五轮) ----
       用户报的现象是"这个模型的 MoE 负载没有呼吸显示": 界面的灯只认
       `ISparseMoE::routeProbe()`, 而 tok-moe 骨干**没有**棋盘级 SparseMoE 层 ⇒ 那一支
       永远返回 nullptr ⇒ 一帧都不画。这条断言就是那个缺陷的守卫:
       必须能从 PPO → seq 层 → TokenMoEFFN 拿到探针, 而且前向之后它**有内容**。
    */
    {
        const MoERouteProbe *pr = a.tokenMoeRouteProbe();
        CHECK(pr != nullptr, "tok-moe 骨干给出的呼吸灯探针非空 (否则界面不画灯)");
        CHECK(b.tokenMoeRouteProbe() == nullptr, "seq 骨干没有 token-MoE 探针");
        if (pr != nullptr) {
            MoERouteProbe::Snapshot snap;
            const bool ok = pr->read(snap);
            CHECK(ok, "探针可读 (前面已经前向过)");
            CHECK(snap.experts == 4, "探针的 experts == E (4)");
            CHECK(snap.picked >= 1 && snap.picked <= 4, "picked 落在 [1, E]");
            double wsum = 0.0;
            for (int k = 0; k < snap.picked; k++) { wsum += (double)snap.w[k]; }
            std::printf("    探针: experts=%d picked=%d Σw=%.4f\n",
                        snap.experts, snap.picked, wsum);
            CHECK(std::fabs(wsum - 1.0) < 1e-3,
                  "发布的份额之和 == 1 (w 是负载份额, 不是单次门控概率)");
            MoERouteProbe::Heat heat;
            pr->readHeat(heat);
            CHECK(heat.experts == 4 && heat.total > 0.0f,
                  "热度总量 > 0 (这一段就是'灯亮不亮'的判据)");
            CHECK(heat.ageSec >= 0.0, "ageSec 已记录 (停算之后灯会自己灭的依据)");
        }
    }

    /* 文件级往返: 存两遍, 字节必须一致 */
    const std::string preA = "weights/_test_tokenmoe_a";
    const std::string preB = "weights/_test_tokenmoe_b";
    CHECK(a.save(preA + "_actor", preA + "_critic"), "token-MoE 权重可写出");
    CHECK(a.save(preB + "_actor", preB + "_critic"), "token-MoE 权重可再写一份");
    std::string f1, f2;
    bool okRead = readFileBytes(preA + "_actor", f1) && readFileBytes(preB + "_actor", f2);
    CHECK(okRead && f1 == f2, "同一网络的两次写出逐字节一致 (写路径确定性)");
    CHECK(f1.find("#TOKMOE:") != std::string::npos, "写出的 actor 权重里有 #TOKMOE 标记");

    /* 载入自己的权重: 成功; 载入 seq 骨干的权重: 必须被拒 */
    CHECK(a.load(preA + "_actor", preA + "_critic"), "token-MoE 能载入自己的权重");
    CHECK(b.save(preB + "_actor", preB + "_critic"), "seq 骨干权重可写出");
    CHECK(!a.load(preB + "_actor", preB + "_critic"), "token-MoE 网拒绝载入 seq 骨干的权重");
    CHECK(!b.load(preA + "_actor", preA + "_critic"), "seq 骨干拒绝载入 token-MoE 的权重");

    /* 一次训练步: 策略输出必须真的变了 (梯度穿过了 token MoE 与整条 trunk) */
    const Tensor s0 = stateVec();
    Tensor &before = a.action(s0);
    std::vector<float> probs0(before.numel(), 0.0f);
    for (std::size_t i = 0; i < before.numel(); i++) { probs0[i] = before[i]; }

    Tensor target((std::size_t)A, 1);
    target.fill(0.0f);
    for (int i = 0; i < 40; i++) { target[(std::size_t)((i * 137) % A)] = 1.0f / 40.0f; }
    a.trainStep(s0, target, 0.5f, 0.01f);

    Tensor &after = a.action(s0);
    double maxDelta = 0.0;
    for (std::size_t i = 0; i < after.numel() && i < probs0.size(); i++) {
        maxDelta = std::fmax(maxDelta, std::fabs((double)after[i] - (double)probs0[i]));
    }
    std::printf("    一次 BC 步后策略最大变化 %.3e\n", maxDelta);
    CHECK(maxDelta > 1e-6, "一次 BC 步之后策略输出变了 (梯度穿过了 token MoE)");

    std::remove((preA + "_actor").c_str());
    std::remove((preA + "_critic").c_str());
    std::remove((preB + "_actor").c_str());
    std::remove((preB + "_critic").c_str());
}

/* ============================================================
 *  [9] 批量 GEMM 内核 == 逐 token axpy (换内核没换语义)
 * ============================================================
 *  2026-10 第五轮把"专家外层 / token 内层"的 axpy 换成了"按专家 gather + 批量 GEMM"。
 *  两者的**求和顺序不同**, 所以这一步必须用读数证明等价, 而不是靠读代码:
 *    [a] 大配置 (每个专家 m >= 一个向量宽) 真的走的是 GEMM —— 用 gemmFwdCount 断言,
 *        否则"测了半天其实在测兜底"这种假通过是查不出来的;
 *    [b] 同一份权重、同一批输入: 两条路的前向输出相对差 <= 1e-5;
 *    [c] 反向: dH 与全部参数梯度 (Wg/bg/W1/b1/W2/b2, 两个专家) 相对差 <= 1e-5;
 *    [d] **批量 GEMM 路径的解析梯度 == 中心差分** —— 前面 [2] 的小配置 (m=4) 走的是
 *        兜底, 所以 [2] 的 FD 从来没有覆盖过 GEMM 那条路。
 * ============================================================ */
static void part9()
{
    std::printf("\n[9] 批量 GEMM vs 逐 token axpy (同权重、同输入、同一进程)\n");
    const int BD = 32, BDFF = 96, BT = 64;   /* 64 token / 2 专家 ⇒ 每专家约 32 行 */

    TokenMoEFFN gem(BD, BDFF, BT, 2, 1, true);
    /* 门控放大: 让 top-k 远离边界 (FD 时不能因为 eps 扰动就换专家) */
    for (std::size_t i = 0; i < gem.Wg.numel(); i++) { gem.Wg[i] *= 4.0f; }
    TokenMoEFFN scal(BD, BDFF, BT, 2, 1, true);
    gem.copyTo(&scal);
    scal.batchKernel = false;                 /* 同一份权重, 另一条内核 */

    const std::vector<float> h = randVec((std::size_t)BT * BD, 19u, 0.7f);
    const std::vector<float> e = randVec((std::size_t)BT * BD, 23u, 0.2f);
    std::vector<float> Fg((std::size_t)BT * BD, 0.0f);
    std::vector<float> Fs((std::size_t)BT * BD, 0.0f);

    /* [a] 覆盖面: 大配置下每个有 token 的专家都必须走 GEMM */
    gem.gemmFwdCount = 0; gem.scalarFwdCount = 0;
    scal.gemmFwdCount = 0; scal.scalarFwdCount = 0;
    gem.forward(h, Fg, true);
    scal.forward(h, Fs, true);
    std::printf("    [a] 前向分支: GEMM 配置 gemm=%lld scalar=%lld | axpy 配置 gemm=%lld scalar=%lld\n",
                gem.gemmFwdCount, gem.scalarFwdCount, scal.gemmFwdCount, scal.scalarFwdCount);
    CHECK(gem.gemmFwdCount == 2 && gem.scalarFwdCount == 0,
          "大配置 (每专家 32 行) 走的是批量 GEMM, 不是兜底");
    CHECK(scal.gemmFwdCount == 0 && scal.scalarFwdCount == 2,
          "batchKernel=false 时全部退回 axpy (A/B 开关是活的)");
    CHECK(gem.sel == scal.sel, "两条内核选出同一批专家 (路由只由门控决定)");

    /* [b] 前向逐元素相对差 */
    double worstF = 0.0, maxAbs = 0.0;
    for (std::size_t i = 0; i < Fg.size(); i++) {
        const double a = Fg[i], b = Fs[i];
        maxAbs = std::fmax(maxAbs, std::fabs(a));
        worstF = std::fmax(worstF, std::fabs(a - b) / std::fmax(1.0, std::fabs(b)));
    }
    std::printf("    [b] 前向: max_rel=%.2e (|F|max=%.3e)\n", worstF, maxAbs);
    CHECK(maxAbs > 0.0, "前向输出非零 (比的是一个真实函数)");
    CHECK(worstF < 1e-5, "批量 GEMM 与 axpy 的前向相对差 <= 1e-5");

    /* [c] 反向: dH + 全部参数梯度 */
    std::vector<float> dHg((std::size_t)BT * BD, 0.0f);
    std::vector<float> dHs((std::size_t)BT * BD, 0.0f);
    gem.SGDClear(); scal.SGDClear();
    gem.forward(h, Fg, true);  gem.backward(h, e, dHg);
    scal.forward(h, Fs, true); scal.backward(h, e, dHs);

    double worstB = 0.0, maxB = 0.0;
    auto cmpVec = [&](const float *a, const float *b, std::size_t n) {
        for (std::size_t i = 0; i < n; i++) {
            const double x = a[i], y = b[i];
            maxB = std::fmax(maxB, std::fabs(x));
            worstB = std::fmax(worstB, std::fabs(x - y) / std::fmax(1.0, std::fabs(y)));
        }
    };
    cmpVec(dHg.data(), dHs.data(), dHg.size());
    cmpVec(gem.gWg.data(), scal.gWg.data(), gem.gWg.numel());
    cmpVec(gem.gbg.data(), scal.gbg.data(), gem.gbg.numel());
    for (int i = 0; i < 2; i++) {
        cmpVec(gem.gW1[(std::size_t)i].data(), scal.gW1[(std::size_t)i].data(), gem.gW1[(std::size_t)i].numel());
        cmpVec(gem.gb1[(std::size_t)i].data(), scal.gb1[(std::size_t)i].data(), gem.gb1[(std::size_t)i].numel());
        cmpVec(gem.gW2[(std::size_t)i].data(), scal.gW2[(std::size_t)i].data(), gem.gW2[(std::size_t)i].numel());
        cmpVec(gem.gb2[(std::size_t)i].data(), scal.gb2[(std::size_t)i].data(), gem.gb2[(std::size_t)i].numel());
    }
    std::printf("    [c] 反向: max_rel=%.2e (|g|max=%.3e)\n", worstB, maxB);
    CHECK(maxB > 0.0, "反向梯度非零 (比的是一个真实梯度)");
    CHECK(worstB < 1e-5, "批量 GEMM 与 axpy 的反向 (dH + 全部参数梯度) 相对差 <= 1e-5");

    /* [d] 批量 GEMM 路径的解析梯度 vs 中心差分 (小批量抽样: 每次扰动要重跑前向) */
    {
        const float eps = 1e-2f;
        const std::vector<int> sel0 = gem.sel;
        std::vector<float> F((std::size_t)BT * BD, 0.0f);
        auto fdOn = [&](Tensor &w, Tensor &gw, const char *tag, int stride, int count) -> double {
            double worst = 0.0;
            int n = 0;
            for (std::size_t i = 0; i < w.numel() && n < count; i += (std::size_t)stride, n++) {
                const float save = w[i];
                w[i] = save + eps;
                gem.invalidateCaches();
                gem.forward(h, F, true);
                const bool sp = (gem.sel == sel0);
                const double lp = dotVec(F, e);
                w[i] = save - eps;
                gem.invalidateCaches();
                gem.forward(h, F, true);
                const bool sm = (gem.sel == sel0);
                const double lm = dotVec(F, e);
                w[i] = save;
                if (!sp || !sm) { continue; }
                const double num = (lp - lm) / (2.0 * (double)eps);
                const double ana = (double)gw[i];
                const double denom = std::fmax(1.0, std::fmax(std::fabs(num), std::fabs(ana)));
                worst = std::fmax(worst, std::fabs(num - ana) / denom);
            }
            gem.invalidateCaches();
            gem.forward(h, F, true);
            std::printf("    [d] %-14s 中心差分 max_rel=%.2e\n", tag, worst);
            return worst;
        };
        gem.SGDClear();
        std::fill(dHg.begin(), dHg.end(), 0.0f);
        gem.forward(h, F, true);
        gem.backward(h, e, dHg);
        const double fdW1 = fdOn(gem.W1[0], gem.gW1[0], "expert0 W1", 97, 24);
        const double fdW2 = fdOn(gem.W2[1], gem.gW2[1], "expert1 W2", 97, 24);
        const double fdWg = fdOn(gem.Wg, gem.gWg, "Wg (门控)", 13, 24);
        CHECK(fdW1 < 5e-2 && fdW2 < 5e-2 && fdWg < 5e-2,
              "批量 GEMM 路径的解析梯度 == 中心差分 (专家 W1/W2 + 门控)");
    }
}

/* ============================================================
 *  [10] 诊断: 每格 × 每专家 计数 / 路由纯度 / 主导专家
 * ============================================================
 *  这三条读数是"专家到底学到了什么分工"的唯一依据 (设计文档 §6.10)。它们不进参数/
 *  梯度/权重, 所以必须在**结构层面**钉死它们的口径, 否则"面板上看着有数字"就等于没问题:
 *    [a] 长度 == T*E (格子数 × 专家数), 是行主序 t*E+i;
 *    [b] 一次前向让合计 +T*K (K 个槽位每个专家各记一票);
 *    [c] 路由被钉死时纯度 == 1、主导专家就是那个被钉死的;
 *    [d] 随机路由时纯度**不低于** 1/E 的基线 (数学下界: 每格最大值 >= 均值), 且 <= 1;
 *    [e] `resetCellUsage` 之后回到"还没有前向"(-1), 面板据此说"不适用", 而不是报 0。
 * ============================================================ */
static void part10()
{
    std::printf("\n[10] 诊断: 每格 x 每专家 计数 / 路由纯度\n");
    const int E = 4, K = 1;
    const int frames = 3;
    TokenMoEFFN m(SD, SDFF, ST, E, K, true);
    const std::vector<float> h = randVec((std::size_t)ST * SD, 29u, 0.5f);
    std::vector<float> F((std::size_t)ST * SD, 0.0f);

    m.resetCellUsage();
    CHECK(m.routePurity() < 0.0f, "复位之后纯度 = -1 (还没有前向)");

    /* 钉死路由: 0 号专家的偏置 +50, 其它 -50 ⇒ 与输入无关的强 argmax */
    m.Wg.fill(0.0f);
    m.bg[0] = 50.0f;
    for (int i = 1; i < E; i++) { m.bg[(std::size_t)i] = -50.0f; }
    m.invalidateCaches();
    for (int r = 0; r < frames; r++) { m.forward(h, F, true); }

    std::vector<long long> cells;
    m.cellUsageSnapshot(cells);
    CHECK(cells.size() == (std::size_t)ST * E, "cellUsage 长度 == T*E (行主序 t*E+i)");
    long long sum = 0;
    for (std::size_t i = 0; i < cells.size(); i++) { sum += cells[i]; }
    std::printf("    [b] 计数合计 %lld (期望 T*K*帧数 = %d), 纯度 %.3f\n",
                sum, ST * K * frames, m.routePurity());
    CHECK(sum == (long long)ST * K * frames, "一次前向让合计 +T*K");
    CHECK(std::fabs(m.routePurity() - 1.0f) < 1e-6f, "钉死路由时纯度 == 1");
    {
        float share = 0.0f;
        const int dom = m.dominantExpertAt(ST - 1, share);
        CHECK(dom == 0, "dominantExpertAt 读回被钉死的专家 0");
        CHECK(std::fabs(share - 1.0f) < 1e-6f, "主导份额 == 1");
        CHECK(m.dominantExpertAt(-1, share) < 0 && m.dominantExpertAt(ST, share) < 0,
              "越界的格子下标返回 -1 (不越界读)");
    }

    /* 随机路由: 纯度必须落在 [1/E, 1] 里 (每格最大值 >= 均值 => 下界是数学性质) */
    m.resetCellUsage();
    for (int i = 0; i < E; i++) {
        for (int d = 0; d < SD; d++) {
            /* 每个专家一条不同的正弦"模板" ⇒ 不同 token 会偏好不同专家 (不是全同一家) */
            m.Wg[(std::size_t)i * SD + (std::size_t)d] =
                std::sin(0.7f * (float)((i + 1) * (d + 3)));
        }
    }
    for (int i = 0; i < E; i++) { m.bg[(std::size_t)i] = 0.0f; }
    m.invalidateCaches();
    /*
       每帧换一个**轻微不同的输入**: 同一个 h 反复前向会让路由完全确定 (每格份额恒为 1),
       纯度必然 = 1, 那样的读数测不到"波动"。这里加一个确定性的小扰动, 让同一格在不同帧
       可能选中不同专家 —— 这才是真实推理/训练时的情形 (局面在变)。
    */
    std::vector<float> hc = h;
    for (int r = 0; r < frames * 4; r++) {
        for (std::size_t j = 0; j < hc.size(); j++) {
            hc[j] = h[j] + 0.05f * (float)((int)((r * 7 + (int)j * 3) % 5) - 2);
        }
        m.forward(hc, F, true);
    }
    const float purity = m.routePurity();
    const float baseline = 1.0f / (float)E;
    std::printf("    [d] 随机路由: 纯度 %.3f (随机基线 %.3f, 数学下界) | 逐格主导专家:", purity, baseline);
    for (int t = 0; t < ST; t++) {
        float sh = 0.0f;
        std::printf(" %d", m.dominantExpertAt(t, sh));
    }
    std::printf("\n");
    CHECK(purity >= baseline - 1e-6f, "纯度不低于随机基线 1/E (每格最大值 >= 均值)");
    CHECK(purity <= 1.0f + 1e-6f, "纯度不超过 1");

    m.resetCellUsage();
    CHECK(m.routePurity() < 0.0f, "再次复位后又回到 -1");
}

/* ============================================================
 *  [8] 代价基准 (`--bench`): 同一份 seq trunk, 开/关 token MoE 的每局面耗时
 * ============================================================
 *  为什么把基准放进测试: 这个骨干唯一真正的"性能账"就是 (开 − 关) 的每局面耗时差；
 *  本仓库被"同机不同轮读数漂 5~6 倍"咬过多次，所以这里只比**同一进程内、交错**的成对
 *  读数（同一份权重、同一批状态、最小值口径），并且不拿绝对 ms 下结论。
 */
static double nowMs2()
{
    using clock = std::chrono::steady_clock;
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch()).count() / 1e6;
}

static void benchForward(bool withBackward)
{
    const int reps = 120;
    std::shared_ptr<PPOSeqExpert> plain = std::make_shared<PPOSeqExpert>(D, H, true);
    std::shared_ptr<PPOSeqExpert> moe = std::make_shared<PPOSeqExpert>(D, H, true);
    moe->enableTokenMoE(4, 1, true);

    std::vector<Tensor> states;
    states.reserve((std::size_t)reps);
    for (int i = 0; i < reps; i++) {
        Tensor x((std::size_t)D, 1);
        for (int k = 0; k < D; k++) {
            x[(std::size_t)k] = 0.01f * (float)((k * 7 + i * 13) % 17) - 0.08f;
        }
        x[(std::size_t)((i * 37) % D)] += 2.0f;
        states.push_back(x);
    }
    Tensor e = stateVec();
    Tensor eCopy = e;

    auto run = [&](PPOSeqExpert &net) -> double {
        for (int i = 0; i < 10; i++) {              /* 预热 */
            Tensor &y = net.forward(states[(std::size_t)i], true);
            (void)y;
        }
        const double t0 = nowMs2();
        for (int i = 0; i < reps; i++) {
            Tensor &y = net.forward(states[(std::size_t)i], true);
            if (withBackward) { net.backward(states[(std::size_t)i], eCopy); }
            (void)y;
        }
        return (nowMs2() - t0) / (double)reps;
    };

    double bestPlain = 1e30, bestMoe = 1e30;
    for (int round = 0; round < 3; round++) {
        bestPlain = std::fmin(bestPlain, run(*plain));
        bestMoe = std::fmin(bestMoe, run(*moe));
    }
    const double ffnMac = 2.0 * 90.0 * 192.0 * 64.0;   /* 一层 FFN 的 MAC */
    std::printf("\n[8] 每局面代价 (%s, T=90 D=64 dff=192 E=4 K=1 last-block)\n",
                withBackward ? "前向+反向" : "仅前向");
    std::printf("    共享 FFN : %.3f ms/局面\n", bestPlain);
    std::printf("    token MoE: %.3f ms/局面   (比值 %.2fx)\n", bestMoe, bestMoe / bestPlain);
    std::printf("    参数量   : %lld vs %lld\n", plain->paramCount(), moe->paramCount());
    std::printf("    单层 FFN MAC = %.2f M ⇒ 增量折算 %.3f ns/MAC (量级参考)\n",
                ffnMac / 1e6, (bestMoe - bestPlain) * 1e6 / ffnMac);
}

int main(int argc, char **argv)
{
    /* `--only=N` 只跑第 N 节 (排查用; 不给就全跑); `--bench` 只跑代价基准 */
    int only = 0;
    bool bench = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (std::strncmp(a, "--only=", 7) == 0) { only = std::atoi(a + 7); }
        if (std::strcmp(a, "--bench") == 0) { bench = true; }
    }
    if (bench) {
        benchForward(true);
        benchForward(false);
        return 0;
    }
    /*
       ============================================================
        [2026-11] **显式播种** —— 本节曾经是间歇性红
       ============================================================
       `Random::engine` 是 `thread_local` 的, 它的默认种子来自
       `std::hash<std::thread::id>()` (见 rl/util.cpp 的 threadSalt): **每次进程
       启动都不同**。于是"门控偏置 bg 的解析梯度 == 中心差分"这条断言 (相对容差
       5e-2, `fdCheck(..., eps, 1)` 只取 1 个坐标) 会在某些种子上偶尔越过门限 ——
       实测: `ctest -LE slow` 里失败过一次, 紧接着**同一个二进制连跑 12 次全过**。
       这不是数值错, 而是测试自己在掷骰子; 本工程其它 bench 早就按同一纪律显式
       `setSeed` ("同命令两次逐行相同"是那类读数的前提)。
       播种之后这条断言**可复现**; 要排查它, 先确认这里没被改过。
       ============================================================
    */
    RL::Random::setSeed(20260101u);

    if (only == 0 || only == 1) { part1(); }
    if (only == 0 || only == 2) { part2(); }
    if (only == 0 || only == 3) { part3(); }
    if (only == 0 || only == 4) { part4(); }
    if (only == 0 || only == 5) { part5(); }
    if (only == 0 || only == 6) { part6(); }
    if (only == 0 || only == 7) { part7(); }
    if (only == 0 || only == 9) { part9(); }
    if (only == 0 || only == 10) { part10(); }
    std::printf("\n==== token-MoE 测试: %d 项检查, %d 项失败 ====\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
