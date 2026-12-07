/*
 * test_rlcommon_nn.cpp - 公共神经内核的冒烟测试
 *
 * 这里只做"搬家之后仍然能用"的冒烟 (张量基础 + 三种骨干的前向有限性 +
 * 同种子确定性 + 保存/载入往返)。逐参数的数值梯度对照留在国际象棋模块的
 * test_intl_nn 里(它需要棋盘编码, 属于游戏侧)。
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

#include "nn/nn_net.h"
#include "nn/nn_tensor.h"

using namespace rlcommon::nn;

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
    std::printf("==== rlcommon 神经内核冒烟测试 ====\n");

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
    }

    /* 保存/载入往返 */
    {
        NetConfig cfg;
        cfg.backbone = Backbone::MLP;
        cfg.actionDim = 16;
        cfg.hidden = 16;
        Rng rng(3);
        auto a1 = makeNet(cfg, rng);
        CHECK(a1->save("rlcommon_roundtrip.dat"));
        auto a2 = makeNet(cfg, Rng(9));
        CHECK(a2->load("rlcommon_roundtrip.dat"));
        float f2[1284] = { 0 };
        const float aux2[4] = { 0 };
        const NetOut x1 = a1->forward(f2, aux2);
        const NetOut x2 = a2->forward(f2, aux2);
        double diff = 0.0;
        for (size_t i = 0; i < x1.policy.count(); i++) {
            diff = std::max(diff, (double)std::fabs(x1.policy[i] - x2.policy[i]));
        }
        CHECK(diff < 1e-6);
        std::remove("rlcommon_roundtrip.dat");
    }

    std::printf("==== 结果: 通过 %d, 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
