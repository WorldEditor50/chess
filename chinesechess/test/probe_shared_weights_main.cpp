/*
 * probe_shared_weights_main.cpp — 把 tok-moe 的训练权重"翻译"成共享 trunk 口径 (2026-11)
 * ============================================================================
 * 为什么需要它 (这是做"共享 vs 分离"单变量对照的**前提**):
 *   `bench_agent_arena --a=ppo --b=ppo --backbone-ppo-a=tok-moe --backbone-ppo-b=tok-moe-shared`
 *   两侧各自从权重文件起跑。而共享口径的权重**布局不同**:
 *       分离 (tok-moe):  _actor  = [seq, tanh, softmax]      _critic = [seq, tanh, linear]
 *       共享 (tok-moe-shared, C4/C5 关闭时):  _actor = [seq, tanh, softmax]   _critic = [linear]
 *   于是 `_actor` **逐层相同** (可以直接照抄), 而 `_critic` 只能取最后一个头。
 *   不搬运的话两侧一侧是训练过的、一侧是随机初始化的, 比出来的东西没有意义。
 *
 * 做法:
 *   1. 用**与界面同一套**构造参数建一个 `RL::PPO` (Backbone::SeqTokenMoe);
 *   2. `load()` 生产权重 (结构指纹会把"参数对不上"挡在门外);
 *   3. 把 actorP 原样存成共享口径的 `_actor` (层序就是 [seq, tanh, softmax]);
 *   4. 把 critic 的**最后一层** (Linear(1)) 拷进一个单层网, 存成共享口径的 `_critic`;
 *   5. 用共享口径再 `load()` 一遍两个文件 —— **自检**: 落盘的东西必须能被共享口径读回。
 * 第 5 步是关键: 没有它, "文件写出来了"不等于"共享口径读得进去"。
 *
 * 用法: probe_shared_weights [--src=weights/ppomcts_tokmoe_agent.dat]
 *                             [--dst=weights/ppomcts_tokmoe_shared_agent.dat]
 *       无参数时用上面那对默认路径; 失败以非 0 退出码报告。
 */
#include <cstdio>
#include <cstring>
#include <string>

#include "rl/layer.h"
#include "rl/ppo.h"
#include "rl/util.hpp"

namespace {

int g_fail = 0;

void CHECK(bool ok, const char *what)
{
    if (ok) {
        std::printf("  [ok]   %s\n", what);
    } else {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

} // namespace

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    std::printf("probe_shared_weights — tok-moe 权重 -> 共享 trunk 权重\n");

    std::string src = "weights/ppomcts_tokmoe_agent.dat";
    std::string dst = "weights/ppomcts_tokmoe_shared_agent.dat";
    for (int i = 1; i < argc; i++) {
        if (std::strncmp(argv[i], "--src=", 6) == 0) { src = argv[i] + 6; }
        else if (std::strncmp(argv[i], "--dst=", 6) == 0) { dst = argv[i] + 6; }
    }

    /* 与界面 makePpomctsTokMoeAgent 同一套参数 (hidden 64 / gamma .99 / lr 0.001 /
       c_puct 1.414 / expertHidden 64 / aux 0.1 / token 宽 64 / E=4 K=1 只换最后一层) */
    const int D = 1710;      /* STATE_DIM = 19 平面 x 90 格 */
    const int H = 64;
    const int Ah = 8100;
    int TOK = 64;
    int cfgE = 4, cfgK = 1;
    bool cfgLastOnly = true;

    /*
       ================================================================
        [2026-11] `--scan=<目标参数量>`: 反查"磁盘上这份权重是哪一套常量训出来的"
       ================================================================
        起因: 生产 tok-moe 权重载入被拒 —— 文件 797,947 个元素, 当前网络 802,491 个。
        层类型一样但维度不同, 说明那份权重是用**与现在不同的宽度/E/K** 训出来的。
        与其猜, 不如把候选配置枚举一遍, 直接找出参数量等于文件的那一套 ——
        找到了就能把权重搬出来, 找不到就说明它还差别的结构改动 (那样就该重训)。
        枚举范围 = 三个真正会改参数量而且历史上被调过的旋钮:
            seqTokDim (token 宽) x tokenMoeE x tokenMoeK x tokenMoeLastOnly
       ================================================================
    */
    {
        long long want = -1;
        for (int i = 1; i < argc; i++) {
            if (std::strncmp(argv[i], "--scan=", 7) == 0) { want = std::atoll(argv[i] + 7); }
        }
        if (want > 0) {
            std::printf("\n[scan] 反查参数量 == %lld 的那套常量\n", want);
            const int tokCand[] = { 16, 24, 32, 40, 48, 56, 64, 80, 96, 128 };
            int found = 0;
            for (int ti = 0; ti < (int)(sizeof(tokCand) / sizeof(tokCand[0])); ti++) {
                for (int e = 1; e <= 8; e++) {
                    for (int k = 1; k <= e && k <= 4; k++) {
                        for (int lo = 0; lo < 2; lo++) {
                            RL::PPO p(D, H, Ah, 64, 0.1f, false,
                                      RL::PPO::Backbone::SeqTokenMoe,
                                      0, true, tokCand[ti], true, e, k, (lo == 0),
                                      0.0f);
                            const long long pc = p.actorP.paramCount();
                            if (pc == want) {
                                std::printf("     命中: seqTokDim=%d E=%d K=%d lastOnly=%d "
                                            "=> actor %lld\n",
                                            tokCand[ti], e, k, (lo == 0), pc);
                                TOK = tokCand[ti];
                                cfgE = e;
                                cfgK = k;
                                cfgLastOnly = (lo == 0);
                                found++;
                            }
                        }
                    }
                }
            }
            if (found == 0) {
                std::printf("     没有命中 —— 说明那份权重还差**别的**结构改动 "
                            "(不只是这三个旋钮), 应当重训而不是硬搬\n");
                return 2;
            }
            std::printf("     共 %d 个配置命中; 采用最后一个 (上面已打印)\n", found);
        }
    }

    RL::PPO sep(D, H, Ah, TOK, 0.1f, /*withGrad=*/false,
                RL::PPO::Backbone::SeqTokenMoe,
                /*convBlocks=*/0, /*convCoordPlanes=*/true,
                /*seqTokDim=*/TOK, /*seqAdaptive=*/true,
                /*tokenMoeE=*/cfgE, /*tokenMoeK=*/cfgK,
                /*tokenMoeLastOnly=*/cfgLastOnly, /*tokenMoeAuxCoef=*/0.0f);

    const std::string srcA = src + "_actor";
    const std::string srcC = src + "_critic";
    std::printf("\n[1] 读生产权重: %s\n", src.c_str());
    const bool loaded = sep.load(srcA, srcC);
    CHECK(loaded, "生产权重能被分离口径读入 (结构指纹通过)");
    if (!loaded) {
        std::printf("  (读不进来就没法搬运; 检查路径与骨干参数是否与生产一致)\n");
        return 1;
    }
    std::printf("     参数: actorP=%lld, critic=%lld\n",
                (long long)sep.actorP.paramCount(), (long long)sep.critic.paramCount());

    std::printf("\n[2] 写共享口径的 _actor (= 分离口径的 actor 原样, 层序相同)\n");
    const std::string dstA = dst + "_actor";
    const std::string dstC = dst + "_critic";
    const bool wroteA = (sep.actorP.save(dstA) == 0);
    CHECK(wroteA, "共享口径 _actor 写出成功");

    std::printf("\n[3] 写共享口径的 _critic (= 分离 critic 的最后一层 Linear(1))\n");
    const std::size_t nC = sep.critic.size();
    RL::iLayer *last = (nC > 0) ? sep.critic[nC - 1] : nullptr;
    CHECK(last != nullptr, "分离口径的 critic 非空");
    bool wroteC = false;
    if (last != nullptr) {
        /* 单层网: 形状必须与共享口径的 valueHead 一致 (hidden -> 1, 有偏置) */
        auto valHead = RL::Layer<RL::Linear>::_(H, 1, true, /*withGrad=*/false);
        last->copyTo(valHead.get());
        RL::Net v(RL::Net::Layers{ valHead });
        wroteC = (v.save(dstC) == 0);
        std::printf("     value 头参数 = %lld (期望 %d)\n",
                    (long long)valHead->paramCount(), H + 1);
        CHECK(valHead->paramCount() == (long long)(H + 1), "value 头参数 == hidden+1");
    }
    CHECK(wroteC, "共享口径 _critic 写出成功");

    std::printf("\n[4] 自检: 用**共享口径**把刚写出的两个文件读回来\n");
    {
        RL::PPO sh(D, H, Ah, TOK, 0.1f, /*withGrad=*/false,
                   RL::PPO::Backbone::SeqTokenMoeShared,
                   0, true, TOK, true, cfgE, cfgK, cfgLastOnly, 0.0f,
                   /*hierPolicy=*/false, /*thinkingHead=*/false);
        CHECK(sh.hasSharedTrunk(), "共享口径建出了 SharedTrunkNet");
        const bool ok = sh.load(dstA, dstC);
        CHECK(ok, "**共享口径能读回搬运出来的两个文件** (这才说明搬运是有效的)");
        if (ok) {
            std::printf("     共享口径参数 = %lld (分离口径 %lld, 省掉一份骨干)\n",
                        (long long)sh.paramCount(), (long long)sep.paramCount());
            /*
               关键一致性: 同一份权重下两侧对同一局面的策略/价值必须相同。
               这里只比一个随机局面, 但它是最便宜、最直接的"搬运没搬歪"判据。
            */
            RL::Tensor st(D, 1);
            for (int i = 0; i < D; i++) { st[(std::size_t)i] = (float)((i * 37 % 101) - 50) * 0.01f; }
            const float vSep = sep.value(st);
            const float vSh = sh.value(st);
            std::vector<int> legal;
            for (int k = 0; k < 12; k++) { legal.push_back(k * 61 + 5); }
            std::vector<float> pSep, pSh;
            const bool okSep = sep.actionMasked(st, legal, pSep);
            const bool okSh2 = sh.actionMasked(st, legal, pSh);
            double maxDp = 0.0;
            for (std::size_t i = 0; i < std::min(pSep.size(), pSh.size()); i++) {
                maxDp = std::max(maxDp, std::fabs((double)pSep[i] - (double)pSh[i]));
            }
            std::printf("     同一局面: |V差| = %.3e, |p差|max = %.3e\n",
                        std::fabs((double)vSep - (double)vSh), maxDp);
            CHECK(okSep && okSh2, "两侧都能算同一批合法列");
            CHECK(std::fabs((double)vSep - (double)vSh) < 1e-4, "两侧的 V(s) 一致");
            CHECK(maxDp < 1e-4, "两侧的合法集策略一致");
        }
    }

    std::printf("\n【结论】%s\n",
                (g_fail == 0)
                    ? "搬运完成: 两侧现在从**同一份权重**出发, 可以做单变量对照了"
                    : "搬运有问题, 先修它再谈对局");
    return (g_fail == 0) ? 0 : 1;
}

