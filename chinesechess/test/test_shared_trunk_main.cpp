/*
 * test_shared_trunk_main.cpp — `RL::SharedTrunkNet` (PPO actor/critic **共享 trunk**) 的断言测试
 * ============================================================================
 *  [2026-11 O17 用户口径] 用户: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk,
 *  然后接入完整的思维链"。
 *
 * 为什么单独一个目标 (与 test_ppo_backbone 同一理由):
 *   它**不建棋盘 agent、不跑 MCTS**, 只建 `RL::PPO` 与 `RL::SharedTrunkNet`, 秒级,
 *   只依赖 rl 层。而 `test_ppomcts` 要二十多分钟 —— "共享口径的梯度到底对不对"
 *   这种事必须能在两秒内回答。
 *
 * 盯的是五件**会静默错**的事 (每一条都能在"看起来能跑"的代码里通过):
 *
 *  [1] 结构口径: `headsOf()` 只有 token-MoE-共享那一支是 Shared, 其余全部 Separate
 *      (默认 Separate = 既有骨干的权重/读数/bench 一个字不动);
 *
 *  [2] **一次骨干前向**: `evalLeaf` 同时给出"合法集上的策略概率"与"价值", 而
 *      `SharedTrunkNet::trunkForwards` 只 +1。判据是计数器, 不是"感觉快了"。
 *      同时断言它与"分离口径下 actionMasked + value"的数值**逐元素相等** (同一批权重,
 *      同一局面, 同一条稀疏 softmax 口径)。
 *
 *  [3] **双损失梯度 == 两次独立反向上游梯度之和** —— 这是本项唯一真正可能算错的
 *      地方。做法: 把共享网的权重**拷进**一个分离网的两条链 (actor/critic 各一份骨干),
 *      喂同一个样本, 然后比
 *          sep.actorP[0].g.w + sep.critic[0].g.w   ==?   shared.trunk[0].g.w
 *      (逐元素, 相对容差 2e-3)。若把"相加"写成"两次反向"或"只反向一次而漏掉价值头",
 *      这条当场红 —— 而两种错法都不会报异常, 只会让训练悄悄走偏。
 *
 *  [4] 参数量: 共享口径 = 1 份骨干 + 2 个头, 分离口径 = 2 份骨干 + 2 个头
 *      ⇒ 比值应 ≈ 1/2 (计划 §5 O17 判据 ②)。
 *
 *  [5] 权重往返 + **跨口径拒绝**: 共享口径存下来的 `_actor`/`_critic` 能原样载回,
 *      而**分离口径**的文件载进共享网必须被拒 (两边元素总数不同, `Net::load` 的
 *      参数量守卫就是干这个的)。反过来也一样 —— 静默串权重是最坏的结果。
 *
 * 用法: test_shared_trunk  (无参数; 失败以非 0 退出码报告, 与其它 test_* 同口径)
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rl/layer.h"
#include "rl/attention.hpp"   /* [P8] RL::deferDWGrad() */
#include "rl/ppo.h"
#include "rl/shared_trunk.hpp"
#include "rl/tensor.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void CHECK(bool ok, const char *what)
{
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 与 PPOMCTSAgent::STATE_DIM 同一口径 (19 平面 x 90 格)。本测试故意不 include
   agent 头 —— 1800 是 90 x 20 的整数倍关系之外的自由量, 这里取 1710 是为了与
   agent 完全一致; 若哪天真改了 STATE_DIM, 这里会当场失配 (那正是要的响亮失败)。 */
const int D = 1710;
const int H = 32;       /* 小隐层: 只验机制, 不追求棋力 (测试要秒级) */
const int A = 8100;
const int TOK = 32;     /* token 宽度 (SEQ_HEADS=4 ⇒ dk=8) */

RL::iFcLayer *fc(RL::iLayer *p) { return dynamic_cast<RL::iFcLayer *>(p); }

/* 把 src 的权重拷进 dst (方向与 Net::copyTo 一致: src -> dst) */
void copyLayer(RL::iLayer *src, RL::iLayer *dst)
{
    if (src != nullptr && dst != nullptr) {
        src->copyTo(dst);
    }
}

/* 逐元素相对误差 (用两边的最大绝对值做分母, 与小量的绝对误差取大者) */
bool closeVec(const RL::Tensor &a, const RL::Tensor &b, double relTol)
{
    if (a.numel() != b.numel()) {
        return false;
    }
    double scale = 1e-12;
    for (std::size_t i = 0; i < a.numel(); i++) {
        scale = std::max(scale, std::fabs((double)a[i]));
        scale = std::max(scale, std::fabs((double)b[i]));
    }
    for (std::size_t i = 0; i < a.numel(); i++) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > relTol * scale) {
            return false;
        }
    }
    return true;
}

double maxAbsDiff(const RL::Tensor &a, const RL::Tensor &b)
{
    if (a.numel() != b.numel()) {
        return 1e30;
    }
    double m = 0.0;
    for (std::size_t i = 0; i < a.numel(); i++) {
        m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    }
    return m;
}

/* 把一整张网的参数逐层拷进另一个同形网 (按层下标) */
void copyNetLayers(RL::Net &src, RL::Net &dst)
{
    const std::size_t n = std::min(src.size(), dst.size());
    for (std::size_t i = 0; i < n; i++) {
        copyLayer(src[i], dst[i]);
    }
}

} // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf(" test_shared_trunk — PPO actor/critic 共享 trunk (新类 SharedTrunkNet)\n");

    /* ================================================================
     *  [1] 结构口径: 只有 token-MoE-共享那一支是 Shared
     * ================================================================ */
    std::printf("\n[1] headsOf(): 默认 Separate, 只有 SeqTokenMoeShared 是 Shared\n");
    {
        CHECK(RL::PPO::headsOf(RL::PPO::Backbone::SeqTokenMoeShared) ==
                  RL::PPO::Heads::Shared, "SeqTokenMoeShared => Shared");
        const RL::PPO::Backbone others[] = {
            RL::PPO::Backbone::TbExperts,
            RL::PPO::Backbone::MlpExperts,
            RL::PPO::Backbone::LayerExperts,
            RL::PPO::Backbone::SeqExperts,
            RL::PPO::Backbone::ConvExperts,
            RL::PPO::Backbone::ConvDense,
            RL::PPO::Backbone::ConvThenSeq,
            RL::PPO::Backbone::SeqThenMlpExperts,
            RL::PPO::Backbone::SeqTokenMoe,
            RL::PPO::Backbone::SeqPlain,
        };
        int separateCount = 0;
        for (const RL::PPO::Backbone b : others) {
            if (RL::PPO::headsOf(b) == RL::PPO::Heads::Separate) {
                separateCount++;
            }
        }
        CHECK(separateCount == (int)(sizeof(others) / sizeof(others[0])),
              "其余 10 支骨干**全部** Separate (既有权重/读数/bench 不动的前提)");
        RL::PPO::Backbone parsed = RL::PPO::Backbone::TbExperts;
        CHECK(RL::PPO::parseBackbone("tok-moe-shared", parsed) &&
                  parsed == RL::PPO::Backbone::SeqTokenMoeShared,
              "解析 tok-moe-shared");
        CHECK(RL::PPO::parseBackbone("shared", parsed) &&
                  parsed == RL::PPO::Backbone::SeqTokenMoeShared, "解析 shared (别名)");
        CHECK(std::strcmp(RL::PPO::backboneKey(RL::PPO::Backbone::SeqTokenMoeShared),
                          "tok-moe-shared") == 0, "backboneKey tok-moe-shared");
        std::printf("    骨干名: %s\n   头口径: %s\n",
                    RL::PPO::backboneName(RL::PPO::Backbone::SeqTokenMoeShared),
                    RL::PPO::headsName(RL::PPO::Heads::Shared));
    }

    /* ================================================================
     *  [2] 参数量: 共享 ≈ 分离的 1/2 (判据 ②)
     * ================================================================ */
    std::printf("\n[2] 参数量 (同一骨干: token-MoE, token 宽 %d, 隐层 %d)\n", TOK, H);
    {
        RL::PPO shared(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                       RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO separate(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                         RL::PPO::Backbone::SeqTokenMoe);
        CHECK(shared.hasSharedTrunk(), "SeqTokenMoeShared 真的建出了 SharedTrunkNet");
        CHECK(!separate.hasSharedTrunk(), "SeqTokenMoe **没有**共享 trunk (对照臂)");
        const long long ps = shared.paramCount();
        const long long pd = separate.paramCount();
        const long long trunk = shared.sharedTrunk()->trunk.paramCount();
        const long long sepTrunk = separate.actorP.paramCount() -
                                   separate.actorP[separate.actorP.size() - 1]->paramCount() -
                                   separate.actorP[separate.actorP.size() - 2]->paramCount();
        std::printf("    共享: %lld (骨干 %lld + 两头) | 分离: %lld (两份骨干 %lld + 两头)\n",
                    ps, trunk, pd, sepTrunk);
        std::printf("    比值 分离/共享 = %.3f  (骨架论证: 1 + 头/(骨干+头) 的倒数)\n",
                    (double)pd / (double)ps);
        CHECK(ps > 0 && pd > ps, "共享口径的参数量严格小于分离口径");
        CHECK(shared.sharedTrunk()->separateParamCount() > ps,
              "separateParamCount() (对照数字) 也确实大于共享参数量");
        /*
           判据不是"恰好 1/2": 两个头 (64x8100 的 softmax 头是最大的一块) 在两种口径下
           都要付。正确的判据是"省掉的那一半正好是一份骨干":
               分离 - 共享 == 一份骨干 + 一份 Tanh
           而这一点可以精确对账 (不是估计):
        */
        const long long trunkPlusTanh = shared.sharedTrunk()->trunk.paramCount();
        CHECK((pd - ps) == trunkPlusTanh,
              "分离 - 共享 == 恰好一份骨干(+共享 Tanh) —— 省下来的就是这个");
        /*
           为什么这里不断言"≈1/2": 参数量里**最大的一块是策略头** (H x 8100), 而它在
           两种口径下都要付。H=32 / A=8100 时头占 71%, 所以比值只能到 0.79。
           判据 "约 1/2" 说的是**骨干那一半** —— 要把它量出来就把动作空间调小:
           下面用 A=64 再算一次 (头小到可忽略), 那时比值应当真的 ≈ 1/2。
        */
        RL::PPO shSmall(D, H, 64, TOK, 0.1f, false, RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO seSmall(D, H, 64, TOK, 0.1f, false, RL::PPO::Backbone::SeqTokenMoe);
        const double smallRatio = (double)shSmall.paramCount() / (double)seSmall.paramCount();
        std::printf("    对照 (A=64, 头小到可忽略): 共享/分离 = %.4f (理论 ≈ 0.5+头/2骨)\n",
                    smallRatio);
        CHECK(smallRatio > 0.45 && smallRatio < 0.60,
              "头不占主导时, 共享口径的参数量 ≈ 分离口径的 **1/2** (计划判据 ②)");
    }

    /* ================================================================
     *  [3] 一次骨干前向: evalLeaf 同时给策略与价值 (判据 ②)
     * ================================================================ */
    std::printf("\n[3] ★Z2: evalLeaf 只跑**一次**骨干, 且与两条分离调用的数值一致\n");
    {
        RL::PPO shared(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                       RL::PPO::Backbone::SeqTokenMoeShared);
        RL::SharedTrunkNet *tn = shared.sharedTrunk();
        RL::Tensor st(D, 1);
        for (int i = 0; i < D; i++) {
            st[(std::size_t)i] = (float)((i * 37 % 101) - 50) * 0.01f;
        }
        /* 合法集:  arbitrrary 的 24 个动作下标 (只需在 [0, A) 内且不重复) */
        std::vector<int> legal;
        for (int k = 0; k < 24; k++) {
            legal.push_back(k * 91 + 7);
        }

        tn->resetCounters();
        std::vector<float> pBoth;
        float vBoth = 0.0f;
        const bool okBoth = tn->evalLeaf(st, legal, pBoth, vBoth);
        const long long fwd1 = tn->trunkForwards;
        /* 再跑一次 (同一个局面): 计数必须**线性** +1, 不是 +2 */
        std::vector<float> pBoth2;
        float vBoth2 = 0.0f;
        tn->evalLeaf(st, legal, pBoth2, vBoth2);
        const long long fwd2 = tn->trunkForwards;
        std::printf("    融合路径: ok=%d, 骨干前向 %lld -> %lld (两次调用)\n",
                    (int)okBoth, fwd1, fwd2);
        CHECK(okBoth, "evalLeaf 走通了稀疏策略 + 价值");
        CHECK(fwd1 == 1, "**一次** evalLeaf == **一次**骨干前向 (不是 2 次)");
        CHECK(fwd2 == 2, "两次 evalLeaf == 两次骨干前向 (线性, 没有隐藏的第二次)");
        CHECK(pBoth.size() == legal.size(), "合法集上的概率个数与合法集一致");
        /* 价值必须有限, 且两次一致 (同权重同输入) */
        CHECK(std::isfinite((double)vBoth) && vBoth == vBoth2, "价值有限且可复现");

        /* 对照: 分离口径的两条调用 (actionMasked + value) */
        std::vector<float> pSep;
        const bool okSep = shared.actionMasked(st, legal, pSep);
        const float vSep = shared.value(st);
        double maxP = 0.0;
        for (std::size_t i = 0; i < std::min(pSep.size(), pBoth.size()); i++) {
            maxP = std::max(maxP, std::fabs((double)pSep[i] - (double)pBoth[i]));
        }
        std::printf("    对照: 分离口径 actionMasked+value |p 差|max = %.3e, |V 差| = %.3e\n",
                    maxP, std::fabs((double)vSep - (double)vBoth));
        CHECK(okSep && pSep.size() == pBoth.size(), "分离口径也能算同一批合法列");
        CHECK(maxP < 1e-6, "融合路径的策略概率 == 分离口径 (同一稀疏 softmax 口径)");
        CHECK(std::fabs((double)vSep - (double)vBoth) < 1e-6, "融合路径的价值 == 分离口径");

        /* 概率和 ≈ 1 (合法集上归一) */
        double s = 0.0;
        for (float p : pBoth) { s += (double)p; }
        CHECK(std::fabs(s - 1.0) < 1e-5, "合法集上的概率和为 1 (Z ≡ 1 口径)");
        std::printf("    Σp = %.9f\n", s);
    }

    /* ================================================================
     *  [4] 双损失梯度 == 两次独立反向的梯度之和
     * ================================================================ */
    std::printf("\n[4] 双损失反向: shared.trunk.g == sep.actorP.g + sep.critic.g\n");
    {
        RL::PPO shared(D, H, A, TOK, 0.1f, /*withGrad=*/true,
                       RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO separate(D, H, A, TOK, 0.1f, /*withGrad=*/true,
                         RL::PPO::Backbone::SeqTokenMoe);
        RL::SharedTrunkNet *tn = shared.sharedTrunk();

        /*
           把共享网的权重拷进分离网的两条链 —— 于是两个对象**从同一组权重出发**,
           唯一的差别只剩"梯度往哪里走" (相加后一次 vs 两条链各一次)。
           层序契约 (两条链与共享口径逐层相同):
             actorP  = [骨干, Tanh, Softmax]   critic = [骨干, Tanh, Linear]
             共享    = trunk[骨干, Tanh] + policyHead + valueHead
        */
        copyNetLayers(tn->trunk, separate.actorP);      /* 只覆盖前两层 */
        copyNetLayers(tn->trunk, separate.critic);
        copyLayer(tn->policyHead[0], separate.actorP[separate.actorP.size() - 1]);
        copyLayer(tn->valueHead[0], separate.critic[separate.critic.size() - 1]);

        /* 同一批"样本": 3 条, 同一个价值目标口径 */
        RL::Tensor st(D, 1);
        for (int i = 0; i < D; i++) {
            st[(std::size_t)i] = (float)(((i * 29) % 97) - 48) * 0.013f;
        }
        std::vector<int> legal;
        for (int k = 0; k < 18; k++) {
            legal.push_back(k * 113 + 11);
        }
        std::vector<int> tgtIdx;
        std::vector<float> tgtProb;
        for (int k = 0; k < 6; k++) {
            tgtIdx.push_back(legal[(std::size_t)(k * 3)]);
            tgtProb.push_back(0.4f / (float)(k + 1));
        }
        const float vTarget = 0.62f;

        /* 两边都从"零梯度"出发 (withGrad=true 的新建网 g/v/m 全零) */
        shared.accumulateGradSparse(st, legal, tgtIdx, tgtProb, vTarget,
                                    std::vector<float>());
        separate.accumulateGradSparse(st, legal, tgtIdx, tgtProb, vTarget,
                                      std::vector<float>());

        /*
           比哪一层: **共享 Tanh 那一层** (trunk[1])。它是"两个头共同吃到的那份 h"的
           产生者, 所以"两份梯度在骨干上相加"这件事在这里体现得最直接。
           (trunk[0] 是 `SeqTransformerExpert`, 它不是 iFcLayer —— 它的梯度读不到
            单个张量, 所以不对它做逐元素断言; 链式法则保证它跟着同一份 dL/dh 走。)
        */
        RL::iFcLayer *sh1 = fc(tn->trunk[1]);
        RL::iFcLayer *sa1 = fc(separate.actorP[1]);
        RL::iFcLayer *sc1 = fc(separate.critic[1]);

        /* 头: 策略头 (稀疏路径自己算的) 与价值头 (通用 backward) 各自比一遍 */
        RL::iFcLayer *shP = fc(tn->policyHead[0]);
        RL::iFcLayer *shV = fc(tn->valueHead[0]);
        RL::iFcLayer *saP = fc(separate.actorP[separate.actorP.size() - 1]);
        RL::iFcLayer *scV = fc(separate.critic[separate.critic.size() - 1]);

        const bool layersOk = (sh1 && sa1 && sc1 && shP && shV && saP && scV);
        CHECK(layersOk, "共享 Tanh 层 / 两个头 / 分离口径对应层都是 iFcLayer");
        if (!layersOk) {
            std::printf("  (层型不符: 无法做梯度逐元素比较, 后续断言跳过)\n");
        } else {
            const double dTrunk1 = maxAbsDiff(sh1->g.w, [&] {
                RL::Tensor t = sa1->g.w;
                for (std::size_t i = 0; i < (std::size_t)t.numel(); i++) { t[i] += sc1->g.w[i]; }
                return t;
            }());
            const double dPolicy = maxAbsDiff(shP->g.w, saP->g.w);
            const double dValue = maxAbsDiff(shV->g.w, scV->g.w);
            std::printf("    |共享Tanh.g - (actor+critic)|max = %.3e\n", dTrunk1);
            std::printf("    |policyHead.g - sep.actorHead.g|max = %.3e\n", dPolicy);
            std::printf("    |valueHead.g  - sep.criticHead.g|max = %.3e\n", dValue);
            CHECK(dTrunk1 < 1e-3,
                  "共享 Tanh 层: 共享口径的梯度 == 两条链各自反向的梯度**相加**");
            CHECK(closeVec(shP->g.w, saP->g.w, 2e-3), "策略头的权重梯度与分离口径逐元素一致");
            CHECK(closeVec(shV->g.w, scV->g.w, 2e-3), "价值头的权重梯度与分离口径逐元素一致");
            CHECK(closeVec(shP->g.b, saP->g.b, 2e-3), "策略头的偏置梯度一致");
            CHECK(closeVec(shV->g.b, scV->g.b, 2e-3), "价值头的偏置梯度一致");
        }

        /* 计数器: 一次双损失 == 一次骨干反向 (不是两次) */
        std::printf("    计数器: 骨干前向 %lld / 反向 %lld / 策略头反向 %lld / 价值头反向 %lld\n",
                    tn->trunkForwards, tn->trunkBackwards, tn->policyBackwards,
                    tn->valueBackwards);
        CHECK(tn->trunkBackwards == 1, "一次双损失反向 == **一次**骨干反向 (不是两次)");
        CHECK(tn->policyBackwards == 1 && tn->valueBackwards == 1,
              "两个头各反向一次");
    }

    /* ================================================================
     *  [5] 优化器: 骨干只被更新一次
     * ================================================================ */
    std::printf("\n[5] applyGradients: 共享口径下骨干只更新一次 (不是两次)\n");
    {
        RL::PPO shared(D, H, A, TOK, 0.1f, /*withGrad=*/true,
                       RL::PPO::Backbone::SeqTokenMoeShared);
        RL::SharedTrunkNet *tn = shared.sharedTrunk();
        RL::Tensor st(D, 1);
        for (int i = 0; i < D; i++) {
            st[(std::size_t)i] = (float)((i % 17) - 8) * 0.02f;
        }
        std::vector<int> legal;
        for (int k = 0; k < 12; k++) { legal.push_back(k * 211 + 3); }
        std::vector<int> tgtIdx{ legal[0], legal[5] };
        std::vector<float> tgtProb{ 0.7f, 0.3f };

        /* 共享 Tanh 那一层 (trunk[1]) 是 iFcLayer, 所以拿它看"权重是否移动 + 梯度是否清零" */
        RL::iFcLayer *t0 = fc(tn->trunk[1]);
        CHECK(t0 != nullptr, "共享 Tanh 层是 iFcLayer");
        if (t0 == nullptr) {
            std::printf("  (拿不到 iFcLayer, 本节跳过)\n");
        } else {
            RL::Tensor before = t0->w.clone();   /* 陷阱 B: v2 共享 Storage, 不 clone 的话 before 会跟着 applyGradients 一起变 => moved 恒 0 */
            shared.accumulateGradSparse(st, legal, tgtIdx, tgtProb, 0.5f, std::vector<float>());
            shared.applyGradients(0.01f);
            double moved = 0.0;
            for (std::size_t i = 0; i < before.numel(); i++) {
                moved = std::max(moved, std::fabs((double)t0->w[i] - (double)before[i]));
            }
            double gsum = 0.0;
            for (std::size_t i = 0; i < t0->g.w.numel(); i++) { gsum += std::fabs((double)t0->g.w[i]); }
            std::printf("    |Δw|max = %.3e, 优化器后 |g|sum = %.3e\n", moved, gsum);
            CHECK(moved > 0.0, "骨干权重确实被更新了 (不是空转)");
            CHECK(gsum == 0.0, "优化器之后骨干的梯度已被清零 (不会留到下一批)");
        }
    }

    /* ================================================================
     *  [5b] [2026-12 遗留表 P8] 延迟权重梯度在共享口径下**本来就没有对象**
     * ================================================================
     *  P8 原来写的是"`SharedTrunkNet` 没有 `flushDeferredGrad()` ⇒ 共享口径下只能
     *  把延迟关掉"。补上转发之后实测发现**更根本的事实**：
     *
     *    共享 trunk 只有 `SeqTokenMoeShared` 一支, 它的骨干是 `PPOSeqExpert`
     *    (序列 Transformer 专家) —— 它**自己**持有 `wq/wk/wv/wo` 张量,
     *    **不用 `RL::MultiHeadAttention`**。而延迟权重梯度是 `MultiHeadAttention`
     *    内部的机制 ⇒ 这一支上 defer 根本没有可延迟的对象。
     *    （真正吃延迟的是 TB 骨干: `TransformerBlock` 里的 `attn` 是
     *      `MultiHeadAttention<NumHeads>`。）
     *
     *  所以本节的判据是"**逐位相同**"：延迟开 + flush 与逐样本写两条路必须给出
     *  **一模一样**的梯度范数（相对差 0）。这条闸门有两个用处:
     *    ① 挡住"共享口径被延迟搞出静默漏梯度";
     *    ② 哪天共享口径换成 TB 骨干, 这里会立刻变成"刷后 > 刷前"而**不再**逐位相同
     *       —— 那时就要改成 1e-3 容差的口径, 今天这个断言会提醒你去改。
     * ================================================================ */
    std::printf("\n[5b] P8 延迟权重梯度: 共享口径(序列专家)里没有 MultiHeadAttention ⇒ 逐位相同\n");
    {
        auto trunkGrad = [](RL::SharedTrunkNet *tn) {
            double s = 0.0;
            for (std::size_t i = 0; i < tn->trunk.size(); i++) {
                RL::iLayer *l = tn->trunk[i];
                if (l != nullptr) { s += l->gradNorm2(); }
            }
            return s;
        };
        const int S = 8;
        std::vector<RL::Tensor> states;
        std::vector<std::vector<int>> legals, tgtIdx;
        std::vector<std::vector<float>> tgtProb;
        std::vector<float> vTgt;
        for (int k = 0; k < S; k++) {
            RL::Tensor st(D, 1);
            for (int i = 0; i < D; i++) {
                st[(std::size_t)i] = (float)(((i * 7 + k * 13) % 23) - 11) * 0.02f;
            }
            states.push_back(st);
            std::vector<int> lg, ti;
            std::vector<float> tp;
            for (int j = 0; j < 12; j++) { lg.push_back((j * 211 + 3 + k * 17) % A); }
            ti.push_back(lg[1]);
            ti.push_back(lg[6]);
            tp.push_back(0.7f);
            tp.push_back(0.3f);
            legals.push_back(lg);
            tgtIdx.push_back(ti);
            tgtProb.push_back(tp);
            vTgt.push_back(0.25f * (float)(k - 3));
        }

        RL::PPO a(D, H, A, TOK, 0.1f, /*withGrad=*/true, RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO b(D, H, A, TOK, 0.1f, /*withGrad=*/true, RL::PPO::Backbone::SeqTokenMoeShared);
        const std::string dpa = "shared_trunk_defer_a.wgt";
        const std::string dpc = "shared_trunk_defer_c.wgt";
        CHECK(a.save(dpa, dpc), "保存 A 的权重（用来把 B 掰成同一份权重）");
        CHECK(b.load(dpa, dpc), "B 载入 A 的权重（两支必须同权重）");

        RL::deferDWGrad() = true;
        for (int k = 0; k < S; k++) {
            a.accumulateGradSparse(states[(std::size_t)k], legals[(std::size_t)k],
                                   tgtIdx[(std::size_t)k], tgtProb[(std::size_t)k],
                                   vTgt[(std::size_t)k], std::vector<float>());
        }
        const double preA = trunkGrad(a.sharedTrunk());
        a.flushDeferredGradAll();
        const double postA = trunkGrad(a.sharedTrunk());
        RL::deferDWGrad() = false;

        for (int k = 0; k < S; k++) {
            b.accumulateGradSparse(states[(std::size_t)k], legals[(std::size_t)k],
                                   tgtIdx[(std::size_t)k], tgtProb[(std::size_t)k],
                                   vTgt[(std::size_t)k], std::vector<float>());
        }
        const double refB = trunkGrad(b.sharedTrunk());

        const double denom = std::max(postA, refB);
        const double rel = (denom > 0.0) ? std::fabs(postA - refB) / denom : 1e30;
        std::printf("    A(延迟+flush): 刷前 %.6f → 刷后 %.6f | B(逐样本) %.6f "
                    "| 相对差 %.3e\n", preA, postA, refB, rel);
        CHECK(postA > 0.0, "梯度确实存在（不是 0 —— 否则这条闸门什么都没验到）");
        CHECK(preA == postA, "这一支没有 MHA ⇒ defer + flush 不改变任何东西（逐位相同）");
        CHECK(rel == 0.0, "与逐样本口径**逐位相同**（延迟在序列专家上是空操作）");

        RL::deferDWGrad() = false;   /* 无论断言结果如何都把标志恢复 */
        std::remove(dpa.c_str());
        std::remove(dpc.c_str());
    }

    /* ================================================================
     *  [6] 权重往返 + 跨口径拒绝
     * ================================================================ */
    std::printf("\n[6] 权重往返: 共享口径的 _actor/_critic 能原样载回, 且拒绝跨口径\n");
    {
        const std::string ap = "shared_trunk_a.wgt";
        const std::string cp = "shared_trunk_c.wgt";
        RL::PPO a(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                  RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO b(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                  RL::PPO::Backbone::SeqTokenMoeShared);
        CHECK(a.save(ap, cp), "共享口径 save 成功 (两个文件)");

        /* 先改一下 b 的权重, 再载回 —— 必须逐位回到 a。
           改的是 trunk[1] (共享 Tanh 那一层, iFcLayer); trunk[0] 是序列专家, 不是 iFcLayer。 */
        RL::iFcLayer *bt = fc(b.sharedTrunk()->trunk[1]);
        CHECK(bt != nullptr, "共享 Tanh 层是 iFcLayer (能直接读/写权重)");
        if (bt != nullptr) {
            for (std::size_t i = 0; i < bt->w.numel(); i++) { bt->w[i] = 0.0f; }
        }
        CHECK(b.load(ap, cp), "共享口径 load 成功");
        RL::iFcLayer *at = fc(a.sharedTrunk()->trunk[1]);
        bt = fc(b.sharedTrunk()->trunk[1]);
        CHECK(at && bt && maxAbsDiff(at->w, bt->w) == 0.0, "骨干权重往返**逐位相同**");
        RL::iFcLayer *av = fc(a.sharedTrunk()->valueHead[0]);
        RL::iFcLayer *bv = fc(b.sharedTrunk()->valueHead[0]);
        CHECK(av && bv && maxAbsDiff(av->w, bv->w) == 0.0, "价值头权重往返**逐位相同**");
        RL::iFcLayer *ap2 = fc(a.sharedTrunk()->policyHead[0]);
        RL::iFcLayer *bp2 = fc(b.sharedTrunk()->policyHead[0]);
        CHECK(ap2 && bp2 && maxAbsDiff(ap2->w, bp2->w) == 0.0, "策略头权重往返**逐位相同**");

        /* 跨口径: 分离口径的 tok-moe 存下来的文件载进共享网, 必须被拒 */
        const std::string sap = "shared_trunk_sep_a.wgt";
        const std::string scp = "shared_trunk_sep_c.wgt";
        RL::PPO sep(D, H, A, TOK, 0.1f, /*withGrad=*/false,
                    RL::PPO::Backbone::SeqTokenMoe);
        CHECK(sep.save(sap, scp), "分离口径 save 成功");
        CHECK(a.load(sap, scp) == false,
              "分离口径的权重载进**共享**网必须被拒 (参数量守卫) —— 不许静默串权重");
        /* 反方向也要拒 */
        CHECK(sep.load(ap, cp) == false,
              "共享口径的权重载进**分离**网必须被拒");
        std::printf("    两个方向的跨口径载入都被 Net::load 的参数量守卫挡住\n");

        std::remove(ap.c_str());
        std::remove(cp.c_str());
        std::remove(sap.c_str());
        std::remove(scp.c_str());
    }

    /* ================================================================
     *  [7] C4: 分层动作分解 π(from)·π(to|from)
     * ================================================================ */
    std::printf("\n[7] C4 分层动作分解: 两级归一 + 两项 CE 的梯度都真的走了\n");
    {
        /* 动作空间必须能被 A=64 拆成 8x8 —— 这里用小 A 只是为了快, 口径与 90x90 相同 */
        const int Ah = 64;
        const int cellsH = 8;
        RL::PPO flat(D, H, Ah, TOK, 0.1f, /*withGrad=*/true,
                     RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO hier(D, H, Ah, TOK, 0.1f, /*withGrad=*/true,
                     RL::PPO::Backbone::SeqTokenMoeShared,
                     0, true, 0, true, 4, 1, true, 0.0f,
                     /*hierPolicy=*/true, /*thinkingHead=*/false);
        CHECK(!flat.hierPolicyEnabled(), "默认 hierPolicy=false (不建 from 头)");
        CHECK(hier.hierPolicyEnabled(), "hierPolicy=true 真的建出了 from 头");
        CHECK(!hier.sharedTrunk()->hierEnabled() ? false : true, "SharedTrunkNet 认到了 from 头");

        /* 合法集: 覆盖 3 个 from、每个 from 2~3 个 to (a = f*cells + t) */
        std::vector<int> legal;
        const int froms[3] = { 1, 3, 6 };
        for (int q = 0; q < 3; q++) {
            for (int t = 0; t < 2 + q; t++) {
                legal.push_back(froms[q] * cellsH + t + 1);
            }
        }
        RL::Tensor st(D, 1);
        for (int i = 0; i < D; i++) { st[(std::size_t)i] = (float)((i * 41 % 89) - 44) * 0.01f; }

        /* ---- 前向: 两级归一必须是一个分布, 且 from 边缘 == Σ_t π(a) ---- */
        hier.sharedTrunk()->forwardTrunk(st);
        std::vector<float> pH;
        const bool okH = hier.sharedTrunk()->policyProbs(legal, pH);
        double sumH = 0.0;
        for (float x : pH) { sumH += (double)x; }
        std::printf("     分层: ok=%d, Σπ=%.9f, from 头反向了 %lld 次\n",
                    (int)okH, sumH, hier.sharedTrunk()->fromBackwards);
        CHECK(okH && pH.size() == legal.size(), "分层口径算出了合法集上的概率");
        CHECK(std::fabs(sumH - 1.0) < 1e-5, "分层概率在合法集上归一 (Σπ = 1)");

        /* from 边缘守恒: 每个 from 块的概率和 == 该 from 的边缘 */
        bool blocksOk = true;
        double blocksum = 0.0;
        for (int q = 0; q < 3; q++) {
            double s = 0.0;
            for (std::size_t i = 0; i < legal.size(); i++) {
                if (legal[i] / cellsH == froms[q]) { s += (double)pH[i]; }
            }
            blocksum += s;
            if (s <= 0.0) { blocksOk = false; }
        }
        std::printf("     三个 from 块的边缘: 合计 %.9f (必须 == 1)\n", blocksum);
        CHECK(blocksOk && std::fabs(blocksum - 1.0) < 1e-5,
              "各 from 块的边缘非零且合计为 1 (两级归一的守恒)");

        /* ---- 反向: 两个头都拿到梯度, 骨干仍然只反向一次 ---- */
        std::vector<int> tgtIdx{ legal[0], legal[legal.size() - 1] };
        std::vector<float> tgtProb{ 0.6f, 0.4f };
        hier.sharedTrunk()->resetCounters();
        hier.accumulateGradSparse(st, legal, tgtIdx, tgtProb, 0.3f, std::vector<float>());
        RL::iFcLayer *fh = fc(hier.sharedTrunk()->fromHead[0]);
        RL::iFcLayer *ph = fc(hier.sharedTrunk()->policyHead[0]);
        double fromG = 0.0, polG = 0.0;
        if (fh != nullptr) { for (std::size_t i = 0; i < fh->g.w.numel(); i++) { fromG += std::fabs((double)fh->g.w[i]); } }
        if (ph != nullptr) { for (std::size_t i = 0; i < ph->g.w.numel(); i++) { polG += std::fabs((double)ph->g.w[i]); } }
        std::printf("     from 头 |g|sum=%.3e, 策略头 |g|sum=%.3e, 骨干反向 %lld 次\n",
                    fromG, polG, hier.sharedTrunk()->trunkBackwards);
        CHECK(fh != nullptr && fromG > 0.0, "from 头拿到了梯度 (dL/du = π_from − t_f 不是空转)");
        CHECK(ph != nullptr && polG > 0.0, "策略头拿到了梯度 (dL/dz = π_to − t_ft/t_f)");
        CHECK(hier.sharedTrunk()->trunkBackwards == 1,
              "两个头 + 价值头 + 骨干: **一共只反向一次骨干** (O17 的基础设施复用)");

        /* ----------------------------------------------------------------
            [C4+clip] 分层口径的 ρ 是"两级乘开"的动作似然比。
            最硬的判据是**退化一致性**: 当合法集只落在**一个 from** 上时,
              π_f ≡ 1 (单块) ⇒ ρ ≡ ρt, 且 K_block ≡ K
            ⇒ 分层公式 `π_to(i|f)·K − k_i` 必须**逐位等于**扁平公式 `p_i·Σk − k_i`,
               同时 dL/du 必须恰为 0 (单块下 ∂/∂u 恒等 0)。
            这一条同时钉住两件事: 两套公式没有各写各的, 以及 from 头的梯度不是乱给的。
           ---------------------------------------------------------------- */
        {
            /* 单 from: 全部落在一个块里 (a = f*8 + t, 只取 f = 2) */
            std::vector<int> one;
            for (int t = 0; t < 5; t++) { one.push_back(2 * cellsH + t + 1); }
            /* 一份"旧策略" (合法集上的 π_old) + 目标 */
            std::vector<float> oldP(one.size(), 0.0f);
            double os = 0.0;
            for (std::size_t i = 0; i < one.size(); i++) {
                oldP[i] = 0.1f + 0.05f * (float)i;
                os += (double)oldP[i];
            }
            for (std::size_t i = 0; i < one.size(); i++) { oldP[i] = (float)((double)oldP[i] / os); }
            std::vector<float> tgtOne(one.size(), 0.0f);
            tgtOne[0] = 0.5f;
            tgtOne[3] = 0.5f;
            /* 用当前网算"新策略" */
            hier.sharedTrunk()->forwardTrunk(st);
            std::vector<float> pOne;
            const bool okOne = hier.sharedTrunk()->policyProbs(one, pOne);
            std::vector<float> dlogitH, dFromH;
            std::vector<int> fromIdxH;
            const float eps = 0.2f;
            hier.sharedTrunk()->hierGradients(one, pOne, tgtOne, oldP, eps,
                                             dlogitH, fromIdxH, dFromH);
            /* 扁平口径的同一份 dlogit (关掉熵项, 否则两者不可比) */
            const float savedEntropy = flat.entropyCoef;
            flat.entropyCoef = 0.0f;
            std::vector<float> dlogitFlat;
            flat.policyDlogit(pOne, tgtOne, oldP, false, dlogitFlat);
            flat.entropyCoef = savedEntropy;

            bool sameAll = (okOne && dlogitH.size() == dlogitFlat.size());
            double maxDiff = 0.0;
            for (std::size_t i = 0; i < dlogitH.size() && sameAll; i++) {
                maxDiff = std::max(maxDiff, std::fabs((double)dlogitH[i] - (double)dlogitFlat[i]));
            }
            double fromAbs = 0.0;
            for (float v : dFromH) { fromAbs += std::fabs((double)v); }
            std::printf("     单块退化: |分层 − 扁平|max = %.3e, |dL/du|sum = %.3e\n",
                        maxDiff, fromAbs);
            CHECK(sameAll, "单 from 块时两个口径的 dlogit 长度一致");
            CHECK(maxDiff < 1e-6,
                  "单块时分层裁剪梯度 == 扁平裁剪梯度 (两套公式在退化处重合)");
            CHECK(fromAbs < 1e-6, "单块时 dL/du 恰为 0 (from 头不该被推)");
            /* 反向也要真的把它用上: 有 oldProb 时走的是裁剪分支 (k 可能被裁成 0) */
            CHECK(!dlogitH.empty(), "裁剪分支产出了梯度 (非空)");
        }
    }

    /* ================================================================
     *  [8] C5: 思考头 (自监督) 与它的控制信号
     * ================================================================ */
    std::printf("\n[8] C5 思考头: 两个 (0,1) 控制信号 + 自监督辅助梯度\n");
    {
        RL::PPO noThink(D, H, 64, TOK, 0.1f, true, RL::PPO::Backbone::SeqTokenMoeShared);
        RL::PPO think(D, H, 64, TOK, 0.1f, true, RL::PPO::Backbone::SeqTokenMoeShared,
                      0, true, 0, true, 4, 1, true, 0.0f,
                      /*hierPolicy=*/false, /*thinkingHead=*/true);
        CHECK(!noThink.thinkingHeadEnabled(), "默认 thinkingHead=false (不建思考头)");
        CHECK(think.thinkingHeadEnabled(), "thinkingHead=true 真的建出了思考头");

        RL::Tensor st(D, 1);
        for (int i = 0; i < D; i++) { st[(std::size_t)i] = (float)((i * 13 % 71) - 35) * 0.02f; }
        std::vector<int> legal;
        for (int k = 0; k < 12; k++) { legal.push_back(k * 5 + 2); }

        std::vector<float> sig;
        think.sharedTrunk()->forwardTrunk(st);
        const bool okS = think.thinkSignals(sig);
        bool inRange = (!sig.empty());
        for (float v : sig) {
            if (!(v > 0.0f && v < 1.0f) || !std::isfinite((double)v)) { inRange = false; }
        }
        std::printf("     信号: ok=%d, size=%d, sharpness=%.4f, decisive=%.4f\n",
                    (int)okS, (int)sig.size(),
                    sig.empty() ? -1.0 : (double)sig[0], sig.size() < 2 ? -1.0 : (double)sig[1]);
        CHECK(okS && sig.size() == 2, "思考头给出两个控制信号");
        CHECK(inRange, "两个信号都严格落在 (0,1) 内 (logistic 夹住, 单调可作控制量)");

        /* 自监督辅助反向: 只动思考头自己, 并且它把 dL/dh 交给骨干 (同一次反向) */
        think.sharedTrunk()->resetCounters();
        std::vector<int> tgtIdx{ legal[0], legal[3] };
        std::vector<float> tgtProb{ 0.5f, 0.5f };
        think.accumulateGradSparse(st, legal, tgtIdx, tgtProb, 0.8f, std::vector<float>());
        RL::iFcLayer *th = fc(think.sharedTrunk()->thinkHead[0]);
        double thG = 0.0;
        if (th != nullptr) { for (std::size_t i = 0; i < th->g.w.numel(); i++) { thG += std::fabs((double)th->g.w[i]); } }
        std::printf("     思考头 |g|sum=%.3e, 思考头反向 %lld 次, 骨干反向 %lld 次\n",
                    thG, think.sharedTrunk()->thinkBackwards, think.sharedTrunk()->trunkBackwards);
        CHECK(th != nullptr && thG > 0.0, "思考头拿到了自监督梯度 (不是随机头)");
        CHECK(think.sharedTrunk()->thinkBackwards == 1, "思考头反向了一次");
        CHECK(think.sharedTrunk()->trunkBackwards == 1,
              "思考头与另外两头共享**同一次**骨干反向 (没有多跑一次骨干)");
    }

    std::printf("\n=== test_shared_trunk: %d 项断言, %d 失败 ===\n", g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
