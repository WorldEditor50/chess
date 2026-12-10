/*
 * ============================================================================
 *  test_rlcore_composite.cpp - 骨干组装类 vs `nn/legacy` 的逐项对拍（D2' 第一步）
 * ============================================================================
 *
 *  背景：国际象棋保留的 8 个 agent 里，MLP / Transformer / MoE / SeqTransformer 都走
 *  `nn/legacy` 的 `rlcore::nn::INet`（deprecated）。要把 legacy 删掉（台账 C8），
 *  必须先在 `layers/composite/` 里重建同样的网络并**对拍通过**。
 *
 *  本文件第一步只做 **MLP 骨干**（结构最简单、参数顺序最容易核）：
 *
 *      legacy : nn::makeNet({Backbone::MLP, ...})  → MLPNet
 *      rlcore : layers::MlpPolicyValue
 *
 *  对拍口径（为什么不能要求逐位，见 `docs/composite_backbones_spec_2026_12.md` §5.2）:
 *    * legacy 的 `dotF` 是 **double 累加**（AVX2 4 路），rlcore 全 float ⇒ 末位必然不同；
 *    * 三个头都是"1 行输入"，rlcore 侧会命中 `gemv_ikkj` 快路径（`gemm.h:156`）；
 *    * 于是对拍用**相对容差**并打印最坏点（规则 4），而不是 memcmp。
 *  可以逐位比的东西照旧逐位比：**参数字节**（拷过去之后 memcmp）+ `paramCount()` + 每个
 *  参数张量的形状（顺序错会立刻露馅）。
 *
 *  闸门清单：
 *    1. 参数表：数量、顺序（逐张量形状）、按序拷贝后**逐字节相同**
 *    2. 前向：policy / value / promo 三个头各自的 max|Δ| 与相对误差（打印最坏点）
 *    3. 前向：`aux=nullptr`（生产路径恒传 nullptr）与"aux 非空"两种都要对
 *    4. 反向：整张扁平梯度向量逐元素对拍（同样打印最坏点）
 *    5. 反例：把某个权重搅一下，前向必须**明显**不再相等（证明闸门不是恒真）
 * ============================================================================
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "data/tensor.h"
#include "layers/composite/policy_value.h"
#include "nn/legacy/nn_net.h"   /* 对拍对象（deprecated；C8 完成即删） */
#include "nn/nn_tensor.h"

using RL::Tensor;
using RL::layers::MlpPolicyValue;
using RL::layers::PolicyValueOut;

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

static void fillSmall(Tensor &t, unsigned seed, float amp = 0.5f)
{
    float *p = t.flat();
    unsigned s = seed;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f) * amp;
    }
}

/* 比两组 float：打印最坏点（规则 4），返回归一化误差（>1 即超差） */
struct DiffReport
{
    double worstAbs = 0.0;
    double worstRel = 0.0;
    int64_t idx = -1;
    double a = 0.0, b = 0.0;
};

static DiffReport diffOf(const float *a, const float *b, int64_t n)
{
    DiffReport r;
    for (int64_t i = 0; i < n; ++i) {
        const double av = (double)a[i], bv = (double)b[i];
        const double absd = std::fabs(av - bv);
        const double denom = std::fabs(bv) > 1.0 ? std::fabs(bv) : 1.0;
        const double rel = absd / denom;
        if (absd > r.worstAbs) {
            r.worstAbs = absd;
            r.worstRel = rel;
            r.idx = i;
            r.a = av;
            r.b = bv;
        }
    }
    return r;
}

static bool reportCompare(const char *what, const float *a, const float *b, int64_t n,
                          double relTol)
{
    const DiffReport r = diffOf(a, b, n);
    const bool ok = (r.worstRel <= relTol);
    std::printf("  [%s] %-34s 最坏点 idx=%lld 新=%.9g 旧=%.9g (abs=%.3e rel=%.3e tol=%.1e)\n",
                ok ? "ok" : "FAIL", what, (long long)r.idx, r.a, r.b, r.worstAbs, r.worstRel,
                relTol);
    return ok;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== layers::composite vs nn::legacy（MLP 骨干）对拍 ====\n");

    /* ---------------- 1. 造两张同构的网 ---------------- */
    RL::nn::NetConfig cfg;
    cfg.backbone = RL::nn::Backbone::MLP;
    cfg.stateDim = 64;
    cfg.auxDim = 4;
    cfg.actionDim = 100;
    cfg.hidden = 32;
    cfg.usePromoHead = true;

    RL::nn::Rng rng(0x1234u);
    std::unique_ptr<RL::nn::INet> oldNet = RL::nn::makeNet(cfg, rng);
    CHECK(oldNet != nullptr);
    if (oldNet == nullptr) { return 1; }

    const int inDim = cfg.stateDim + cfg.auxDim;
    MlpPolicyValue newNet(inDim, cfg.hidden, cfg.actionDim, cfg.usePromoHead ? 4 : 0, 7u);

    std::printf("  legacy: %s\n", oldNet->describe().c_str());
    std::printf("  rlcore: MlpPolicyValue(in=%d, hidden=%d, act=%d, promo=%d) params=%lld\n",
                inDim, cfg.hidden, cfg.actionDim, newNet.promoDim(),
                (long long)newNet.paramCount());

    /* ---------------- 2. 参数表：数量 / 顺序(形状) / 逐字节 ---------------- */
    CHECK((int64_t)oldNet->paramCount() == newNet.paramCount());
    std::vector<Tensor *> nps = newNet.params();
    const int64_t expect =
        (int64_t)cfg.hidden * inDim + cfg.hidden +                              /* l1 */
        (int64_t)cfg.hidden * cfg.hidden + cfg.hidden +                          /* l2 */
        (int64_t)cfg.actionDim * cfg.hidden + cfg.actionDim +                    /* policy */
        1LL * cfg.hidden + 1 +                                                   /* value */
        (cfg.usePromoHead ? (int64_t)4 * cfg.hidden + 4 : 0);                    /* promo */
    CHECK(newNet.paramCount() == expect);
    CHECK(nps.size() == (cfg.usePromoHead ? 10u : 8u));

    /* 按 legacy 扁平顺序把权重搬进来（顺序 = l1(w,b), l2(w,b), policy(w,b), value(w,b), promo(w,b)） */
    const float *oldFlat = oldNet->parameters();
    const int64_t total = (int64_t)oldNet->paramCount();
    RL::layers::loadParamsFromFlat(nps, oldFlat);

    /* 再摊平回来：必须逐字节相同（顺序错/长度错都会在这里暴露） */
    std::vector<float> roundTrip((std::size_t)total, 0.0f);
    RL::layers::flattenParamsInto(nps, roundTrip.data());
    CHECK(std::memcmp(roundTrip.data(), oldFlat, (std::size_t)total * sizeof(float)) == 0);
    std::printf("  [ok]   参数表：%lld 个 float 按序搬入后逐字节相同（10 个张量）\n",
                (long long)total);

    /* ---------------- 3. 前向对拍：aux 非空 + aux=nullptr（生产路径） ---------------- */
    std::vector<float> feat((std::size_t)cfg.stateDim);
    std::vector<float> aux((std::size_t)cfg.auxDim, 0.0f);
    {
        unsigned s = 0xC0FFEEu;
        for (std::size_t i = 0; i < feat.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            feat[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f);
        }
    }
    const float kRelTol = 2e-5;   /* float 域、double 累加 vs float 累加 → 见文件头 */

    /* 先把输入拼成 (1,in) 给新实现用 */
    Tensor x{1, inDim};
    {
        float *xp = x.flat();
        for (int i = 0; i < cfg.stateDim; ++i) { xp[i] = feat[(std::size_t)i]; }
        for (int i = 0; i < cfg.auxDim; ++i) { xp[cfg.stateDim + i] = aux[(std::size_t)i]; }
    }

    const RL::nn::NetOut oldOut = oldNet->forward(feat.data(), aux.data());
    const PolicyValueOut newOut = newNet.forward(x);

    CHECK((int)oldOut.policy.count() == cfg.actionDim);
    CHECK(reportCompare("前向 policy（aux=0）", newOut.policy.flat(), oldOut.policy.data(),
                        cfg.actionDim, kRelTol));
    {
        const float ov = oldOut.value;
        const float nv = newOut.value.flat()[0];
        const double rel = std::fabs((double)ov - (double)nv) /
                           (std::fabs((double)ov) > 1.0 ? std::fabs((double)ov) : 1.0);
        CHECK(rel <= kRelTol);
        std::printf("  [%s] 前向 value                       新=%.9g 旧=%.9g (rel=%.3e)\n",
                    rel <= kRelTol ? "ok" : "FAIL", (double)nv, (double)ov, rel);
    }
    CHECK(reportCompare("前向 promo", newOut.promo.flat(), oldOut.promo.data(), 4, kRelTol));

    /* aux = nullptr：生产路径（selfplay/mcts 恒传 nullptr）→ legacy 只填 feat 部分，
       剩下 auxDim 个位置保持 Tensor 默认（0）；新实现显式补 0，必须一致 */
    {
        const RL::nn::NetOut o2 = oldNet->forward(feat.data(), nullptr);
        Tensor x2{1, inDim};
        float *xp = x2.flat();
        for (int i = 0; i < cfg.stateDim; ++i) { xp[i] = feat[(std::size_t)i]; }
        for (int i = 0; i < cfg.auxDim; ++i) { xp[cfg.stateDim + i] = 0.0f; }
        const PolicyValueOut n2 = newNet.forward(x2);
        CHECK(reportCompare("前向 policy（aux=nullptr）", n2.policy.flat(), o2.policy.data(),
                            cfg.actionDim, kRelTol));
    }

    /* ---------------- 4. 反向对拍（整张扁平梯度） ---------------- */
    {
        std::vector<float> dlogits((std::size_t)cfg.actionDim);
        unsigned s = 0xBADF00Du;
        for (std::size_t i = 0; i < dlogits.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            dlogits[i] = ((float)((s >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f);
        }
        const float dvalue = 0.37f;
        std::vector<float> dpromo{0.11f, -0.23f, 0.31f, 0.07f};

        /* legacy：forward 之后 backward（其梯度是累加，先清零） */
        oldNet->zeroGrad();
        oldNet->forward(feat.data(), aux.data());
        oldNet->backward(dlogits.data(), dvalue, dpromo.data());

        /* 新实现：同样的输入与前向，再 backward */
        newNet.zeroGrad();
        const PolicyValueOut o = newNet.forward(x);
        (void)o;
        Tensor dP{1, cfg.actionDim};
        std::memcpy(dP.flat(), dlogits.data(), dlogits.size() * sizeof(float));
        Tensor dV{1, 1};
        dV.flat()[0] = dvalue;
        Tensor dPr{1, 4};
        std::memcpy(dPr.flat(), dpromo.data(), 4 * sizeof(float));
        const Tensor dX = newNet.backward(dP, dV, dPr);
        CHECK(dX.numel() == (int64_t)inDim);

        /* 新实现的梯度按 params() 顺序摊平，应与 legacy 的 grad() 对齐 */
        std::vector<float> newGrad((std::size_t)total, 0.0f);
        RL::layers::flattenParamsInto(newNet.grads(), newGrad.data());
        /* 注意：flattenParamsInto 只读张量内容，梯度张量与参数张量同序 */
        CHECK(reportCompare("反向梯度（整张扁平向量）", newGrad.data(), oldNet->grad(), total,
                            kRelTol * 8.0));
    }

    /* ---------------- 5. 反例：搅动一个权重，前向必须明显不等 ---------------- */
    {
        /* 搅 policy 头自己的权重（直接命中 logits）。**不要**用 l1.W[0]：它经 gelu 与
           32 维求和后只剩 ~1e-4 的位移，反而会被"闸门是不是恒真"这条判据误伤
           （第一版就是这么写的，实测 rel=9.4e-5）。 */
        Tensor *wp = nps[4];
        CHECK(wp->rank() == 2 && wp->shape()[0] == cfg.actionDim && wp->shape()[1] == cfg.hidden);
        const float saved = wp->flat()[0];
        wp->flat()[0] = saved + 0.5f;
        wp->markMutated();
        const PolicyValueOut moved = newNet.forward(x);
        const DiffReport r = diffOf(moved.policy.flat(), oldOut.policy.data(), cfg.actionDim);
        CHECK(r.worstRel > 1e-2);        /* 必须**明显**不等 */
        std::printf("  [ok]   反例：policy.W[0] += 0.5 后 policy 最坏 rel=%.3e（闸门不是恒真）\n",
                    r.worstRel);
        wp->flat()[0] = saved;
        wp->markMutated();
        const PolicyValueOut back = newNet.forward(x);
        CHECK(reportCompare("还原后仍然一致", back.policy.flat(), oldOut.policy.data(),
                            cfg.actionDim, kRelTol));
    }

    /* ---------------- 6. 无升变头配置（promoDim=0） ---------------- */
    {
        RL::nn::NetConfig cfg2 = cfg;
        cfg2.usePromoHead = false;
        RL::nn::Rng rng2(0x99u);
        std::unique_ptr<RL::nn::INet> old2 = RL::nn::makeNet(cfg2, rng2);
        CHECK(old2 != nullptr);
        MlpPolicyValue new2(inDim, cfg2.hidden, cfg2.actionDim, 0, 3u);
        CHECK((int64_t)old2->paramCount() == new2.paramCount());
        CHECK(new2.params().size() == 8u);
        RL::layers::loadParamsFromFlat(new2.params(), old2->parameters());
        const RL::nn::NetOut o = old2->forward(feat.data(), aux.data());
        const PolicyValueOut n = new2.forward(x);
        CHECK(reportCompare("无升变头：policy", n.policy.flat(), o.policy.data(), cfg2.actionDim,
                            kRelTol));
        CHECK(!n.promo.valid());
        CHECK(o.promo.count() == 0);
    }

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
