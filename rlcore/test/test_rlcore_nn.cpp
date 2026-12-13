/*
 * test_rlcore_nn.cpp - 公共神经内核的冒烟测试
 *
 * 这里只做"搬家之后仍然能用"的冒烟 (张量基础 + 三种骨干的前向有限性 +
 * 同种子确定性 + 保存/载入往返)。逐参数的数值梯度对照留在国际象棋模块的
 * test_intl_nn 里(它需要棋盘编码, 属于游戏侧)。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>
#include <memory>

#include "nn/nn_net.h"   /* D2': INet 已是 layers/composite 的适配层 */
#include "nn/nn_simd.h"
#include "nn/nn_tensor.h"

using namespace RL::nn;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        const double va = (a), vb = (b);                                     \
        if (std::fabs(va - vb) <= (eps)) {                                   \
            g_pass++;                                                        \
        } else {                                                             \
            g_fail++;                                                        \
            std::printf("  [FAIL] %s:%d  %g vs %g\n", __FILE__, __LINE__, va, vb); \
        }                                                                    \
    } while (0)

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

int main()
{
    std::printf("==== rlcore 神经内核冒烟测试 ====\n");

    /* 张量: 矩阵乘 / softmax */
    Tensor a(2, 3);
    for (size_t i = 0; i < a.count(); i++) {
        a[i] = (float)i;
    }
    const Tensor t = transpose(a);
    CHECK(t.rows() == 3 && t.cols() == 2);
    CHECK_NEAR(t.at(0, 1), 3.0f, 1e-6f);

    Tensor v(3);
    v[0] = 1;
    v[1] = 2;
    v[2] = 3;
    softmaxInPlace(v);
    CHECK(std::fabs(sum(v) - 1.0f) < 1e-5f);

    /* 三种骨干: 前向有限、策略长度正确、同种子逐位一致 */
    const int actionDim = 64;
    /* 特征长度 = NetConfig.stateDim + auxDim (默认 1280 + 4); 给足缓冲, 不越界读 */
    float feat[1284] = { 0 };
    for (int i = 0; i < 1284; i++) {
        feat[i] = 0.01f * (float)(i % 5);
    }
    const float aux[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    for (Backbone bb : { Backbone::MLP, Backbone::Transformer, Backbone::MoE }) {
        NetConfig cfg;
        cfg.backbone = bb;
        cfg.actionDim = actionDim;
        cfg.hidden = 32;
        cfg.dim = 16;
        cfg.layers = 1;
        cfg.heads = 4;
        cfg.ffnHidden = 24;
        cfg.experts = 4;
        cfg.topK = 2;
        Rng rng(7);
        auto n1 = makeNet(cfg, rng);
        auto n2 = makeNet(cfg, Rng(7));
        CHECK(n1 != nullptr && n2 != nullptr);
        const NetOut o1 = n1->forward(feat, aux);
        const NetOut o2 = n2->forward(feat, aux);
        CHECK((int)o1.policy.count() == actionDim);
        CHECK(std::isfinite(o1.policy[0]) && std::isfinite(o1.policy[actionDim - 1]));
        CHECK(std::isfinite(o1.value));
        bool identical = true;
        for (int i = 0; i < actionDim; i++) {
            if (o1.policy[(size_t)i] != o2.policy[(size_t)i]) {
                identical = false;
            }
        }
        CHECK(identical);

        /* 契约: aux == nullptr 等价于"辅助特征全 0" —— 三种骨干都必须在 nullptr
         * 上安全 (通用的 NetEvaluator 就是传 nullptr 的)。这条以前只测了 aux 非空,
         * 于是 Transformer/MoE 分支里 `std::copy(aux, aux+n, ...)` 的越界访问
         * 一路活到"transformer 训练一跑就 0xC0000005"才被发现。 */
        const float zeroAux[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const NetOut oNull = n1->forward(feat, nullptr);
        const NetOut oZero = n1->forward(feat, zeroAux);
        CHECK(std::isfinite(oNull.value) && std::isfinite(oNull.policy[0]));
        double auxDiff = 0.0;
        for (int i = 0; i < actionDim; i++) {
            auxDiff = std::max(auxDiff, (double)std::fabs(oNull.policy[(size_t)i] -
                                                          oZero.policy[(size_t)i]));
        }
        CHECK_MSG(auxDiff < 1e-6, "forward(feat,nullptr) != forward(feat,zeros): %.3e",
                  auxDiff);
        CHECK(std::fabs(oNull.value - oZero.value) < 1e-6f);

        /*
         *  C5 形态 A 的**权重兼容性闸门**（第 6 步补）：
         *  形态 A 把 `FeedForward`/`Transformer`/`TokenMoEFFN`/`TransformerEncoder`/
         *  `SeqTransformer` 全部按激活标签模板化，结构指纹里的 `backbone` 名字、
         *  10 个维度、`paramCount` 都**必须逐项不变** —— 否则旧 checkpoint 会被拒载。
         *  这里在三种骨干上各做一次"存 → 新网（不同种子）载 → 前向逐位相同"，
         *  并把元数据里的 paramCount 与载入后的 paramCount 对拍（判据只写一个数）。
         */
        {
            const std::string rtPath = "rlcore_roundtrip_bb.dat";
            CHECK(n1->save(rtPath));
            auto n3 = makeNet(cfg, Rng(99));   /* 不同种子: 不载入的话前向必然不同 */
            CHECK(n3->load(rtPath));
            const NetOut o3 = n3->forward(feat, aux);
            bool samePolicy = true;
            for (int i = 0; i < actionDim; i++) {
                if (o1.policy[(size_t)i] != o3.policy[(size_t)i]) { samePolicy = false; }
            }
            const long long pcBefore = (long long)n1->paramCount();
            const long long pcAfter = (long long)n3->paramCount();
            std::printf("  [roundtrip %s] paramCount %lld / 载入后 %lld，前向逐位相同=%d\n",
                        backboneName(bb).c_str(), pcBefore, pcAfter, (int)samePolicy);
            CHECK(samePolicy);
            CHECK(pcBefore == pcAfter);
            std::remove(rtPath.c_str());
        }
    }

    /* 保存/载入往返 */
    {
        NetConfig cfg;
        cfg.backbone = Backbone::MLP;
        cfg.actionDim = 16;
        cfg.hidden = 16;
        Rng rng(3);
        auto a1 = makeNet(cfg, rng);
        CHECK(a1->save("rlcore_roundtrip.dat"));
        auto a2 = makeNet(cfg, Rng(9));
        CHECK(a2->load("rlcore_roundtrip.dat"));
        float f2[1284] = { 0 };
        const float aux2[4] = { 0 };
        const NetOut x1 = a1->forward(f2, aux2);
        const NetOut x2 = a2->forward(f2, aux2);
        double diff = 0.0;
        for (size_t i = 0; i < x1.policy.count(); i++) {
            diff = std::max(diff, (double)std::fabs(x1.policy[i] - x2.policy[i]));
        }
        CHECK(diff < 1e-6);
        std::remove("rlcore_roundtrip.dat");
    }

    /* ---- SIMD 通道基准: **同一进程内** scalar vs avx2 (规则 3: 只报同轮比值) ----
     * 长度取自生产调用点 (规则 5b):
     *   4096x128 策略头 (MLP, 每次前向) / 128x1284 第一层 (MLP)
     *   64 与 16 = Transformer 的 per-token 投影 (dim) —— 短向量, AVX2 帮不上多少,
     *   一起测出来, 免得把"长点积的加速"当成普适结论。 */
    {
        std::printf("  [simd] 实现: %s (编译期 AVX2=%d)\n", simdName(),
                    simdCompiled() ? 1 : 0);
        const size_t lens[5] = { 16, 64, 128, 1284, 4096 };
        std::vector<float> a(4096), b(4096);
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = 0.01f * (float)(i % 17) - 0.08f;
            b[i] = 0.02f * (float)(i % 13) - 0.12f;
        }
        for (size_t li = 0; li < 5; li++) {
            const size_t n = lens[li];
            const int reps = (int)(4000000 / (n + 8));
            volatile float sink = 0.0f;
            const std::clock_t t0 = std::clock();
            for (int r = 0; r < reps; r++) {
                sink += dotF_scalar(a.data(), b.data(), n);
            }
            const double tScalar = (double)(std::clock() - t0) / (double)CLOCKS_PER_SEC;
            const std::clock_t t1 = std::clock();
            for (int r = 0; r < reps; r++) {
                sink += dotF_avx2(a.data(), b.data(), n);
            }
            const double tAvx = (double)(std::clock() - t1) / (double)CLOCKS_PER_SEC;
            const double perScalar = tScalar * 1e9 / (double)reps;
            const double perAvx = tAvx * 1e9 / (double)reps;
            if (perAvx < 0.5 || perScalar < 0.5) {
                /* std::clock() 的粒度是毫秒级: reps 太少时会读到 0.0 ns, 比值就变成
                 * 0.00x 或 +inf —— 这种读数不能进文档 (规则 3/4)。 */
                std::printf("    n=%-5zu 读数粒度过粗 (scalar %.1f ns / avx2 %.1f ns), 跳过比值\n",
                            n, perScalar, perAvx);
            } else {
                std::printf("    n=%-5zu scalar %7.1f ns / avx2 %7.1f ns  => %.2fx\n", n,
                            perScalar, perAvx, perScalar / perAvx);
            }
            /* 两条通道的数值必须几乎一致 (点积顺序变, 只允许最后几位差) */
            const float ds = dotF_scalar(a.data(), b.data(), n);
            const float da = dotF_avx2(a.data(), b.data(), n);
            CHECK_MSG(std::fabs(ds - da) <= 1e-4f * std::max(1.0f, std::fabs(ds)),
                      "n=%zu 两通道差 %.3e (scalar %.6f, avx2 %.6f)", n,
                      (double)std::fabs(ds - da), (double)ds, (double)da);
        }
        /* 逐元素通道: 与标量必须**逐位相同** */
        std::vector<float> dst0(1000, 0.0f), dst1(1000, 0.0f);
        for (size_t i = 0; i < 1000; i++) {
            dst0[i] = 0.001f * (float)i;
            dst1[i] = 0.001f * (float)i;
        }
        scaleF(dst0.data(), a.data(), 1.7f, 1000);
        for (size_t i = 0; i < 1000; i++) {
            dst1[i] = 1.7f * a[i];
        }
        bool bitSame = true;
        for (size_t i = 0; i < 1000; i++) {
            if (dst0[i] != dst1[i]) {
                bitSame = false;
            }
        }
        CHECK_MSG(bitSame, "scaleF 与标量逐元素结果不是逐位相同");
        for (size_t i = 0; i < 1000; i++) {
            dst0[i] = 0.5f;
            dst1[i] = 0.5f;
        }
        axpyF(dst0.data(), a.data(), -2.5f, 1000);
        for (size_t i = 0; i < 1000; i++) {
            dst1[i] += -2.5f * a[i];
        }
        bitSame = true;
        for (size_t i = 0; i < 1000; i++) {
            if (dst0[i] != dst1[i]) {
                bitSame = false;
            }
        }
        CHECK_MSG(bitSame, "axpyF 与标量逐元素结果不是逐位相同");
    }

    std::printf("==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
