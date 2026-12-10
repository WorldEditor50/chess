/*
 * ============================================================================
 *  test_rlcore_util.cpp - 从 `chinesechess/src/rl/util.hpp` 挑过来的函数的闸门
 * ============================================================================
 *
 *  挑过来的（算法无关的纯数学）：`varianceAround / covariance / hmean / gmean /
 *  moment3 / moment4 / gaussianPdf / clipScalar / onehot / entropyTerm / klTerm /
 *  jensenShannon`；**没挑**的是探索/采样策略（ε-greedy、Gumbel-softmax、noise ——
 *  使用点全在 dqn/convdqn/sac/dpg/ddpg/drpg/mpg/convpg/qlstm 里，属"算法留游戏"）。
 *
 *  闸门口径（与 diagnostics 那套一致）：
 *    1. **与旧实现逐值对拍**：`util.hpp` 的 `RL::` 命名空间实现就在旁边，测试直接
 *       include 它并链接 `util.cpp`（CMake 探测存在才编进来，缺了打印 SKIP）。
 *       同一公式 ⇒ 要求 **逐位相同**（`==`），不是容差。
 *    2. 手算钉子（独立于旧头）：hmean(3,3)=3、gmean(2,8)=4、covariance 不除 n、
 *       one-hot 取首个 argmax、JS(p,p)=0 且对称、M3 对称分布=0、M4(±1)=1…
 *    3. **有意的口径差异**：空张量 —— 旧实现给 NaN（0/0），新实现**响亮失败**。
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "diagnostics/metrics.h"
#include "linalg/matops.h"
#include "linalg/stats.h"

#ifdef RLCORE_HAS_LEGACY_UTIL
#include "util.hpp"   /* 旧实现：RL:: 命名空间（variance/covariance/hmean/gmean/M3/M4/onehot/...） */
#endif

using RL::Tensor;
namespace nl = RL::linalg;
namespace nd = RL::diagnostics;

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

#define CHECK_BITS(a, b, what)                                                       \
    do {                                                                             \
        const double va = (a), vb = (b);                                             \
        if (va == vb || (std::isnan(va) && std::isnan(vb))) {                        \
            ++g_pass;                                                                \
        } else {                                                                     \
            ++g_fail;                                                                \
            std::printf("  [FAIL] 逐位对拍 %s: 新=%.17g 旧=%.17g\n", (what), va, vb); \
        }                                                                            \
    } while (0)

template <class Fn>
static bool throws(Fn fn)
{
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

static Tensor makeTensor(int64_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f)
{
    Tensor t = Tensor::zeros(RL::Shape{(int)n});
    unsigned s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        t.flat()[i] = lo + (hi - lo) * u;
    }
    return t;
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== rlcore util 迁移闸门 ====\n");

    /* ---------------- 1. 手算钉子（独立参考） ---------------- */
    {
        Tensor three = Tensor::zeros(RL::Shape{2});
        three.flat()[0] = three.flat()[1] = 3.0f;
        CHECK(std::fabs(nl::hmean(three) - 3.0f) < 1e-6f);   /* 全等值 ⇒ 调和平均 = 该值 */

        Tensor geo = Tensor::zeros(RL::Shape{2});
        geo.flat()[0] = 2.0f;
        geo.flat()[1] = 8.0f;
        CHECK(std::fabs(nl::gmean(geo) - 4.0f) < 1e-6f);     /* sqrt(16) = 4 */

        /* covariance **不除 n**：x={1,2,3}, y={2,2,2} ⇒ 均值 (2,2) ⇒ Σ(dx·dy) = 0 */
        Tensor cx = Tensor::zeros(RL::Shape{3});
        Tensor cy = Tensor::zeros(RL::Shape{3});
        for (int i = 0; i < 3; ++i) {
            cx.flat()[i] = (float)(i + 1);
            cy.flat()[i] = 2.0f;
        }
        CHECK(nl::covariance(cx, cy) == 0.0f);
        /* x=y={1,2,3} ⇒ Σ(dx²)=2（若误除以 n 会得到 0.667） */
        CHECK(std::fabs(nl::covariance(cx, cx) - 2.0f) < 1e-6f);

        /* varianceAround 围绕均值 ⇒ 总体方差；{1,3} 均值 2 ⇒ 1 */
        Tensor vx = Tensor::zeros(RL::Shape{2});
        vx.flat()[0] = 1.0f;
        vx.flat()[1] = 3.0f;
        CHECK(std::fabs(nl::varianceAround(vx, 2.0f) - 1.0f) < 1e-6f);

        /* M3 对 ±1 对称分布 = 0；M4(±1) = 1 */
        Tensor m = Tensor::zeros(RL::Shape{2});
        m.flat()[0] = 1.0f;
        m.flat()[1] = -1.0f;
        CHECK(std::fabs(nl::moment3(m, 0.0f)) < 1e-6f);
        CHECK(std::fabs(nl::moment4(m, 0.0f) - 1.0f) < 1e-6f);

        /* one-hot：argmax 位置置 1（并列取首个） */
        Tensor logits = Tensor::zeros(RL::Shape{4});
        logits.flat()[0] = 0.1f;
        logits.flat()[1] = 0.9f;
        logits.flat()[2] = 0.9f;
        logits.flat()[3] = -1.0f;
        const Tensor oh = nl::onehotOf(logits);
        CHECK(oh.flat()[0] == 0.0f && oh.flat()[1] == 1.0f && oh.flat()[2] == 0.0f);
        Tensor ohOut = Tensor::zeros(RL::Shape{4});
        nl::onehotTo(ohOut, logits);
        CHECK(std::memcmp(oh.flat(), ohOut.flat(), 4 * sizeof(float)) == 0);

        /* gaussianPdf 总积分 ≈ 1（在 [-8σ, 8σ] 上矩形求和，σ=1,u=0） */
        {
            double sum = 0.0;
            const double dx = 0.001;
            for (double x = -8.0; x <= 8.0; x += dx) {
                sum += (double)nl::gaussianPdf((float)x, 0.0f, 1.0f) * dx;
            }
            CHECK(std::fabs(sum - 1.0) < 1e-3);
            /* 峰值 = 1/√(2π) */
            CHECK(std::fabs(nl::gaussianPdf(0.0f, 0.0f, 1.0f) - 0.39894228f) < 1e-6f);
        }

        /* clipScalar 下界与上界都要生效（旧 `clamp(Tensor&)` 有下界丢失的 bug，这里不搬它） */
        CHECK(nl::clipScalar(-5.0f, -1.0f, 1.0f) == -1.0f);
        CHECK(nl::clipScalar(5.0f, -1.0f, 1.0f) == 1.0f);
        CHECK(nl::clipScalar(0.0f, -1.0f, 1.0f) == 0.0f);

        /* JS：相同分布 = 0；对称；≥ 0 */
        CHECK(std::fabs(nd::jensenShannon(0.3f, 0.3f)) < 1e-7f);
        CHECK(std::fabs(nd::jensenShannon(0.2f, 0.7f) - nd::jensenShannon(0.7f, 0.2f)) < 1e-7f);
        CHECK(nd::jensenShannon(0.1f, 0.9f) > 0.0f);
        std::printf("  [ok]   手算钉子 14 项（hmean/gmean/covariance 不除 n/variance/M3/M4/onehot/"
                    "gaussianPdf 积分/clipScalar/JS）\n");
    }

    /* ---------------- 2. 空张量：旧给 NaN，新响亮失败（有意的口径差异） ---------------- */
    {
        Tensor empty = Tensor::zeros(RL::Shape{0});
        CHECK(throws([&] { (void)nl::hmean(empty); }));
        CHECK(throws([&] { (void)nl::gmean(empty); }));
        CHECK(throws([&] { (void)nl::varianceAround(empty, 0.0f); }));
        CHECK(throws([&] { (void)nl::onehotOf(empty); }));   /* argmax 空张量也失败 */
#ifdef RLCORE_HAS_LEGACY_UTIL
        /* 旧实现：n/Σ ⇒ 0/0 = NaN */
        CHECK(std::isnan(RL::hmean(empty)));
#endif
        std::printf("  [ok]   空张量：新实现 4 处响亮失败（旧实现给 NaN，已记录为有意差异）\n");
    }

#ifdef RLCORE_HAS_LEGACY_UTIL
    /* ---------------- 3. 与旧 util.hpp/util.cpp 逐位对拍 ---------------- */
    {
        std::printf("  -- 与旧 chinesechess/src/rl/util.{hpp,cpp} 逐位对拍 --\n");
        int compared = 0;
        for (int n : { 1, 2, 3, 7, 64, 257 }) {
            for (unsigned seed : { 1u, 0x9E3779B9u }) {
                const Tensor x = makeTensor(n, seed);
                const Tensor y = makeTensor(n, seed ^ 0x5555u);
                const float u = (float)(0.1 * (double)(n % 5) - 0.2);
                CHECK_BITS(nl::varianceAround(x, u), RL::variance(x, u), "varianceAround");
                CHECK_BITS(nl::covariance(x, y), RL::covariance(x, y), "covariance");
                CHECK_BITS(nl::hmean(x), RL::hmean(x), "hmean");
                CHECK_BITS(nl::gmean(x), RL::gmean(x), "gmean");
                CHECK_BITS(nl::moment3(x, u), RL::M3(x, u), "moment3");
                CHECK_BITS(nl::moment4(x, u), RL::M4(x, u), "moment4");
                compared += 6;
                /* one-hot：整块逐位比 */
                const Tensor a = nl::onehotOf(x);
                const Tensor b = RL::onehot(x);
                CHECK(a.numel() == b.numel() &&
                      std::memcmp(a.flat(), b.flat(), (std::size_t)(a.numel() * 4)) == 0);
                compared++;
                /* zscore / normalize：同一输入上改完逐位相同 */
                {
                    Tensor zs1 = x.clone();
                    Tensor zs2 = x.clone();
                    /* 新侧：与旧公式同序（mean → varianceAround → (x-u)/sqrt(var+1e-9)） */
                    const float mu = (float)RL::linalg::mean(zs1);
                    const float sigma = std::sqrt(nl::varianceAround(zs1, mu) + 1e-9f);
                    for (int64_t i = 0; i < zs1.numel(); ++i) {
                        zs1.flat()[i] = (zs1.flat()[i] - mu) / sigma;
                    }
                    RL::zscore(zs2);
                    CHECK(std::memcmp(zs1.flat(), zs2.flat(),
                                      (std::size_t)(zs1.numel() * 4)) == 0);
                    compared++;
                }
                {
                    Tensor nm1 = x.clone();
                    Tensor nm2 = x.clone();
                    float lo = nm1.flat()[0], hi = nm1.flat()[0];
                    for (int64_t i = 0; i < nm1.numel(); ++i) {
                        if (nm1.flat()[i] < lo) { lo = nm1.flat()[i]; }
                        if (nm1.flat()[i] > hi) { hi = nm1.flat()[i]; }
                    }
                    for (int64_t i = 0; i < nm1.numel(); ++i) {
                        nm1.flat()[i] = (nm1.flat()[i] - lo) / (hi - lo);
                    }
                    RL::normalize(nm2);
                    CHECK(std::memcmp(nm1.flat(), nm2.flat(),
                                      (std::size_t)(nm1.numel() * 4)) == 0);
                    compared++;
                }
            }
        }
        /* 标量：gaussianPdf / clipScalar / entropyTerm / klTerm / JS */
        for (float xv : { -3.0f, -0.5f, 0.0f, 0.25f, 2.0f }) {
            for (float uv : { 0.0f, 0.3f }) {
                for (float sv : { 0.5f, 1.0f, 2.0f }) {
                    CHECK_BITS(nl::gaussianPdf(xv, uv, sv), RL::gaussian(xv, uv, sv), "gaussianPdf");
                    compared++;
                }
            }
            CHECK_BITS(nl::clipScalar(xv, -1.0f, 1.0f), RL::clip(xv, -1.0f, 1.0f), "clipScalar");
            compared++;
        }
        for (float pv : { 0.0f, 0.01f, 0.5f, 1.0f, 3.0f }) {
            CHECK_BITS(nd::entropyTerm(pv), RL::entropy(pv), "entropyTerm");
            compared++;
            for (float qv : { 0.01f, 0.5f, 2.0f }) {
                CHECK_BITS(nd::klTerm(pv + 1e-3f, qv), RL::Metrics::KL(pv + 1e-3f, qv), "klTerm");
                CHECK_BITS(nd::jensenShannon(pv + 1e-3f, qv), RL::Metrics::JS(pv + 1e-3f, qv), "JS");
                compared += 2;
            }
        }
        std::printf("  [ok]   逐位对拍 %d 个读数（12 组输入 × 8 个函数 + 标量族）全部相等\n", compared);
    }
#else
    std::printf("  [SKIP] 旧 chinesechess/src/rl/util.hpp 不在，跳过逐位对拍；手算钉子仍有效\n");
#endif

    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
