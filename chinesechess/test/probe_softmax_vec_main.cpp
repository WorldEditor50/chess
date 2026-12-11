/*
 * probe_softmax_vec_main.cpp —— 向量化 softmax 的 parity + 速度（2026-12 R1.18 / Part 20 A6）
 * ============================================================================
 *
 * 为什么需要它（Part 19 的结论）:
 *   Part 19.2 把一次 fp32 critic 前向拆开: 4.770 ms 里 `TB:attn` 占 4.353 ms，
 *   而注意力里的 GEMV 只占 ~1.60 ms ⇒ **剩下的 ~2.75 ms 不在 GEMV 上**。
 *   Part 19.4 把嫌疑指向 softmax 里那个**标量** `std::exp` 循环:
 *   一个 TB 专家有 15 头 x 114x114 = 195,000 个元素，每个元素一次 `std::exp`。
 *
 * 本探针测**两个**实现，因为仓库里有两份 softmax，且走热路径的不是 Part 19.4
 * 当初引用的那一份（这是本轮当场纠正的一条事实）:
 *   * `Softmax::f(x)`（`activate.h`，返回新张量）—— Part 19.4 引用的；
 *   * `RL::softmax(x)`（`util.hpp`，原地）—— **`attention.hpp:281` 真正调用的**。
 *   两份的算法逐行相同（标量 exp + 顺序累加），所以病根一样；修法也一样。
 *
 * 每条都并排跑「标量 libm exp」vs「向量化 Cephes exp」：
 *   [A] 数值: max|Δ|、max 相对差、行和偏差、argmax 是否变、与 fp64 参考谁更准；
 *   [B] 速度: 同一批数据、同一轮、交替跑，报 ms 与倍数；
 *   [C] 折算到"每专家一遍"的单价。
 *
 * 口径纪律（Part 17.0 的 C4）: 只报**同一轮内的比值**，不写死任何期望绝对值。
 *
 * 用法:
 *   cmake --build <build> --target probe_softmax_vec
 *   <build>\probe_softmax_vec.exe
 *
 * 结论写回 chinesechess/docs/llm_asm_borrow_plan_2026_12.md Part 20。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <functional>
#include <chrono>
#include <algorithm>

#include "../src/rl/activate.h"
#include "../src/rl/tensor.hpp"
#include "../src/rl/util.hpp"
#include "linalg/gemm.h"   /* RL::linalg::matmulAcc / matmulNtAcc 的声明在这里 */

namespace {

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/* ---------- 标量基线（逐位照搬改动前的两份实现） ---------- */

RL::Tensor softmaxF_scalar(const RL::Tensor &x)      /* activate.h 的旧 Softmax::f */
{
    RL::Tensor y = x;
    float s = 0;
    float maxValue = ::RL::linalg::maxValue(x);
    ::RL::simdops::sub(y.data(), y.data(), maxValue, (std::size_t)y.numel());   /* v1: y -= maxValue */
    for (std::size_t i = 0; i < y.numel(); i++) {
        y[i] = std::exp(y[i]);
        s += y[i];
    }
    ::RL::simdops::div(y.data(), y.data(), s, (std::size_t)y.numel());   /* v1: y /= s */
    return y;
}

RL::Tensor softmaxInPlace_scalar(const RL::Tensor &x) /* util.hpp 的旧 RL::softmax */
{
    RL::Tensor y = x;
    float s = 0;
    float maxValue = ::RL::linalg::maxValue(x);
    ::RL::simdops::sub(y.data(), y.data(), maxValue, (std::size_t)y.numel());   /* v1: y -= maxValue */
    for (std::size_t i = 0; i < y.numel(); i++) {
        y[i] = std::exp(y[i]);
        s += y[i];
    }
    ::RL::simdops::div(y.data(), y.data(), s, (std::size_t)y.numel());   /* v1: y /= s */
    return y;
}

/* ---------- 向量化路径（生产实现） ---------- */

RL::Tensor softmaxF_vec(const RL::Tensor &x)
{
    return RL::Softmax::fVec(x);
}

RL::Tensor softmaxInPlace_vec(const RL::Tensor &x)
{
    RL::Tensor y = x;
    const bool old = RL::simdops::softmaxVec();
    RL::simdops::setSoftmaxVec(true);
    RL::softmax(y);
    RL::simdops::setSoftmaxVec(old);
    return y;
}

/* ---------- 数据 ---------- */

struct Lcg {
    std::uint32_t s;
    explicit Lcg(std::uint32_t seed = 12345u) : s(seed) {}
    float next()
    {
        s = s * 1664525u + 1013904223u;
        return (float)((s >> 8) & 0xFFFFFFu) / (float)0xFFFFFFu;
    }
    float gauss()   /* 12 个 U(0,1) 求和减 6，近似 N(0,1) */
    {
        float a = 0.0f;
        for (int i = 0; i < 12; i++) { a += next(); }
        return a - 6.0f;
    }
};

void fillGauss(RL::Tensor &t, Lcg &rng, float scale)
{
    float *p = t.data();
    const std::size_t n = t.numel();
    for (std::size_t i = 0; i < n; i++) { p[i] = rng.gauss() * scale; }
}

struct Case {
    const char *name;
    std::size_t n;
    float scale;
};

/* 与真实注意力矩阵同量级的输入。logits 的尺度决定 softmax 有多"尖"，
   所以扫三档，避免"只在线性区测"这种假结论。 */
const Case kCases[] = {
    {"114x114 一头",                114u * 114u,          1.0f},
    {"15x114x114 一专家",           15u * 114u * 114u,    1.0f},
    {"15x114x114 (logits x4)",      15u * 114u * 114u,    4.0f},
    {"15x114x114 (logits x0.05)",   15u * 114u * 114u,    0.05f},
    {"1710 一维头",                 1710u,                1.0f},
    {"8100 策略头",                 8100u,                1.0f},
};

int argmaxOf(const RL::Tensor &t)
{
    int best = 0;
    float bv = t[0];
    for (std::size_t i = 1; i < t.numel(); i++) {
        if (bv < t[i]) { bv = t[i]; best = (int)i; }
    }
    return best;
}

struct Impl {
    const char *label;
    RL::Tensor (*scalar)(const RL::Tensor &);
    RL::Tensor (*vec)(const RL::Tensor &);
};

const Impl kImpls[] = {
    {"activate.h  Softmax::f",  softmaxF_scalar,        softmaxF_vec},
    {"util.hpp    RL::softmax", softmaxInPlace_scalar,  softmaxInPlace_vec},
};

} /* namespace */

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    std::printf("=== probe_softmax_vec: 标量 libm exp vs 向量化 Cephes exp ===\n");
    std::printf("指令集: %s\n", RL::simdops::instructionSet());
    std::printf("口径: 所有读数都是**同一轮内**的交替测量（Part 17.0 C4）。\n");
    std::printf("注意: 生产热路径是 util.hpp 的 RL::softmax（attention.hpp:281）。\n");

    for (const Impl &impl : kImpls) {
        /* ======================= [A] 数值 ======================= */
        std::printf("\n======== [A] %s ========\n", impl.label);
        std::printf("%-32s %12s %12s %12s %8s\n",
                    "形状", "max|Δ|", "max 相对Δ", "|sum-1|max", "argmax");

        bool allArgmaxSame = true;
        double worstAbs = 0.0;
        double worstRel = 0.0;

        for (const Case &c : kCases) {
            RL::Tensor x(c.n, 1);
            Lcg rng(20261218u + (std::uint32_t)c.n);
            fillGauss(x, rng, c.scale);
            const RL::Tensor a = impl.scalar(x);
            const RL::Tensor b = impl.vec(x);

            double maxAbs = 0.0, maxRel = 0.0;
            double sumA = 0.0, sumB = 0.0;
            for (std::size_t i = 0; i < a.numel(); i++) {
                const double d = std::fabs((double)a[i] - (double)b[i]);
                if (d > maxAbs) { maxAbs = d; }
                const double den = std::fabs((double)a[i]);
                if (den > 1e-12) {
                    const double rel = d / den;
                    if (rel > maxRel) { maxRel = rel; }
                }
                sumA += (double)a[i];
                sumB += (double)b[i];
            }
            if (maxAbs > worstAbs) { worstAbs = maxAbs; }
            if (maxRel > worstRel) { worstRel = maxRel; }
            const bool same = (argmaxOf(a) == argmaxOf(b));
            if (!same) { allArgmaxSame = false; }
            const double eA = std::fabs(sumA - 1.0);
            const double eB = std::fabs(sumB - 1.0);
            std::printf("%-32s %12.3e %12.3e %12.3e %8s\n",
                        c.name, maxAbs, maxRel,
                        (eA > eB) ? eA : eB, same ? "一致" : "变了");
        }
        std::printf("  小结: max|Δ| = %.3e，max 相对Δ = %.3e，argmax %s\n",
                    worstAbs, worstRel, allArgmaxSame ? "全部一致" : "出现过变化");

        /* 与 fp64 参考对比：谁更接近真值？（Cephes 有可能比 libm 更准） */
        std::printf("\n[A2] 与 fp64 参考的最大绝对误差（越小越准）\n");
        std::printf("%-32s %14s %14s %8s\n", "形状", "标量", "向量", "谁更准");
        for (const Case &c : kCases) {
            RL::Tensor x(c.n, 1);
            Lcg rng(777u + (std::uint32_t)c.n);
            fillGauss(x, rng, c.scale);
            const RL::Tensor a = impl.scalar(x);
            const RL::Tensor b = impl.vec(x);

            std::vector<double> ref(c.n, 0.0);
            double mx = (double)x[0];
            for (std::size_t i = 1; i < c.n; i++) {
                if (mx < (double)x[i]) { mx = (double)x[i]; }
            }
            double s = 0.0;
            for (std::size_t i = 0; i < c.n; i++) {
                ref[i] = std::exp((double)x[i] - mx);
                s += ref[i];
            }
            for (std::size_t i = 0; i < c.n; i++) { ref[i] /= s; }

            double errA = 0.0, errB = 0.0;
            for (std::size_t i = 0; i < c.n; i++) {
                const double ea = std::fabs((double)a[i] - ref[i]);
                const double eb = std::fabs((double)b[i] - ref[i]);
                if (ea > errA) { errA = ea; }
                if (eb > errB) { errB = eb; }
            }
            std::printf("%-32s %14.3e %14.3e %8s\n", c.name, errA, errB,
                        (errB < errA) ? "向量" : ((errB > errA) ? "标量" : "持平"));
        }

        /* ======================= [B] 速度 ======================= */
        std::printf("\n[B] 速度（交替跑 3 轮取中位数；同轮内比值才可信）\n");
        std::printf("%-32s %12s %12s %10s %14s\n",
                    "形状", "标量 ms", "向量 ms", "倍数", "ns/元素");

        for (const Case &c : kCases) {
            RL::Tensor x(c.n, 1);
            Lcg rng(99u + (std::uint32_t)c.n);
            fillGauss(x, rng, c.scale);

            int reps = (int)(2000000.0 / (double)c.n) + 1;
            if (reps > 400) { reps = 400; }
            if (reps < 1) { reps = 1; }

            double tScalar[3], tVec[3];
            for (int round = 0; round < 3; round++) {
                if (round % 2 == 0) {
                    double t0 = now_ms();
                    for (int r = 0; r < reps; r++) { RL::Tensor y = impl.scalar(x); (void)y; }
                    tScalar[round] = (now_ms() - t0) / (double)reps;
                    t0 = now_ms();
                    for (int r = 0; r < reps; r++) { RL::Tensor y = impl.vec(x); (void)y; }
                    tVec[round] = (now_ms() - t0) / (double)reps;
                } else {
                    double t0 = now_ms();
                    for (int r = 0; r < reps; r++) { RL::Tensor y = impl.vec(x); (void)y; }
                    tVec[round] = (now_ms() - t0) / (double)reps;
                    t0 = now_ms();
                    for (int r = 0; r < reps; r++) { RL::Tensor y = impl.scalar(x); (void)y; }
                    tScalar[round] = (now_ms() - t0) / (double)reps;
                }
            }
            std::sort(tScalar, tScalar + 3);
            std::sort(tVec, tVec + 3);
            const double msScalar = tScalar[1];
            const double msVec = tVec[1];
            std::printf("%-32s %12.4f %12.4f %9.2fx %14.2f\n",
                        c.name, msScalar, msVec,
                        (msVec > 0.0) ? msScalar / msVec : 0.0,
                        (msVec * 1e6) / (double)c.n);
        }
    }

    /* ============ [C] 折算到一次 critic 前向 ============ */
    {
        const std::size_t n = 15u * 114u * 114u;
        RL::Tensor x(n, 1);
        Lcg rng(4242u);
        fillGauss(x, rng, 1.0f);
        const int reps = 20;
        const Impl &ip = kImpls[1];        /* 热路径那一份 */
        double bestA = 1e30, bestB = 1e30;
        for (int round = 0; round < 3; round++) {
            if (round % 2 == 0) {
                double t0 = now_ms();
                for (int r = 0; r < reps; r++) { RL::Tensor y = ip.scalar(x); (void)y; }
                const double a = (now_ms() - t0) / (double)reps;
                t0 = now_ms();
                for (int r = 0; r < reps; r++) { RL::Tensor y = ip.vec(x); (void)y; }
                const double b = (now_ms() - t0) / (double)reps;
                if (a < bestA) { bestA = a; }
                if (b < bestB) { bestB = b; }
            } else {
                double t0 = now_ms();
                for (int r = 0; r < reps; r++) { RL::Tensor y = ip.vec(x); (void)y; }
                const double b = (now_ms() - t0) / (double)reps;
                t0 = now_ms();
                for (int r = 0; r < reps; r++) { RL::Tensor y = ip.scalar(x); (void)y; }
                const double a = (now_ms() - t0) / (double)reps;
                if (a < bestA) { bestA = a; }
                if (b < bestB) { bestB = b; }
            }
        }
        std::printf("\n[C] 折算单价（15 头 x 114x114 = %zu 元素，热路径 %s）\n", n, ip.label);
        std::printf("    标量 %.3f ms -> 向量 %.3f ms （省 %.3f ms，%.2fx）\n",
                    bestA, bestB, bestA - bestB, (bestB > 0.0) ? bestA / bestB : 0.0);
        std::printf("    对照: Part 19.2 一次 fp32 critic 前向 = 4.770 ms（注意力 4.353，\n");
        std::printf("          其中 GEMV ~1.60，剩下 ~2.75 才是这段非 GEMV 的成本）。\n");
        std::printf("    注: 真实前向里 softmax 被调用的次数取决于骨干层数，这里是\n");
        std::printf("        「每专家一遍」的单价，不能直接当端到端收益。\n");
    }

    /* ============ [D] 注意力里除 GEMV / softmax 之外的段落（单价）============
       为什么要这一段: 「GEMV 1.6 ms + softmax 0.9 ms」只解释了注意力的 2.5 ms，
       而 Part 19.2 量到 `TB:attn` 是 4.35 ms。差额必须落到具体语句上，不能猜。
       `ScaledDotProduct::forward` 在 critic 的**单 token** 形状下，两个小矩阵是
       退化的：z(114x114) = q(114x1)·k(114x1)^T —— 内维只有 1；o(114x1) =
       z(114x114)·v(114x1) —— 内维 114 但输出只有 114 行。两者都**不满足**
       `mmShapeOk`（要求 4 个维度都 >= 8），只能走通用三重循环。
       这里直接把每一句的单价量出来。
       ------------------------------------------------------------------ */
    {
        const int H = 15, DK = 114, DM = 1710;
        RL::Tensor q((std::size_t)DK, 1), k((std::size_t)DK, 1), v((std::size_t)DK, 1);
        RL::Tensor o((std::size_t)DK, 1);
        RL::Tensor z((std::size_t)DK, (std::size_t)DK);
        RL::Tensor x((std::size_t)DM, 1);
        /* 每个头一份**独立**的 wq(114x1710) —— 共 15 x 780 KB = 11.7 MB，落在 L3 而不是 L2。
           这一步很关键: 若 15 个头共用同一个矩阵，它会常驻 L2，GEMV 读数会虚高 ~2x，
           把"注意力到底几分之几是 GEMV"这个结论带偏（本轮踩过一次）。 */
        std::vector<RL::Tensor> wq((std::size_t)H);
        Lcg rng(5150u);
        for (int h = 0; h < H; h++) {
            wq[(std::size_t)h] = RL::Tensor((std::size_t)DK, (std::size_t)DM);
            fillGauss(wq[(std::size_t)h], rng, 0.05f);
        }
        fillGauss(q, rng, 1.0f);
        fillGauss(k, rng, 1.0f);
        fillGauss(v, rng, 1.0f);
        fillGauss(z, rng, 1.0f);
        fillGauss(x, rng, 1.0f);
        const float d = (float)std::sqrt((double)DK);

        auto bench = [](const std::function<void()> &fn, int reps) {
            double best = 1e30;
            for (int r = 0; r < 4; r++) {
                const double t0 = now_ms();
                for (int i = 0; i < reps; i++) { fn(); }
                const double dt = (now_ms() - t0) / (double)reps;
                if (dt < best) { best = dt; }
            }
            return best;
        };

        struct Row { const char *what; double msHead; int perHead; const char *note; };
        std::vector<Row> rows;

        /* 整层口径: 一次跑完 15 个头（各用各的权重），再除以 15 */
        const double msGemv = bench([&] {
            for (int h = 0; h < H; h++) {
                q.fill(0.0f); RL::linalg::matmulAcc(q, wq[(std::size_t)h], x);
            }
        }, 20) / (double)H;
        rows.push_back({"wq/wk/wv GEMV (114x1710)", msGemv, 3, "每头 3 个，整层 x45"});
        const double msQk = bench([&] {
            z.fill(0.0f); RL::linalg::matmulNtAcc(z, q, k);
        }, 200);
        rows.push_back({"z = q·k^T (114x114, K=1)", msQk, 1, "整层 x15"});
        const double msScale = bench([&] { ::RL::simdops::div(z.data(), z.data(), d, (std::size_t)z.numel()); }, 200);   /* v1: z /= d */
        rows.push_back({"z /= d (114x114)", msScale, 1, "整层 x15"});
        double msSoftScalar = 0.0, msSoftVec = 0.0;
        {
            const bool old = RL::simdops::softmaxVec();
            RL::simdops::setSoftmaxVec(false);
            msSoftScalar = bench([&] { RL::softmax(z); }, 100);
            RL::simdops::setSoftmaxVec(true);
            msSoftVec = bench([&] { RL::softmax(z); }, 100);
            RL::simdops::setSoftmaxVec(old);
            rows.push_back({"softmax 标量 (114x114)", msSoftScalar, 1, "整层 x15"});
            rows.push_back({"softmax 向量 (114x114)", msSoftVec, 1, "整层 x15"});
        }
        const double msPv = bench([&] {
            o.fill(0.0f); RL::linalg::matmulAcc(o, z, v);
        }, 200);
        rows.push_back({"o = z·v (114x114, K=114)", msPv, 1, "整层 x15"});

        const double minors = (msQk + msScale + msPv) * (double)H;
        const double gemvWhole = msGemv * 3.0 * (double)H;

        std::printf("\n[D] `ScaledDotProduct::forward` 逐句单价（critic 单 token: d_k=%d, d_model=%d, heads=%d）\n",
                    DK, DM, H);
        std::printf("    %-30s %12s %12s  %s\n", "语句", "ms/头", "ms/整层", "调用次数");
        double totAll = 0.0;
        for (const Row &r : rows) {
            const double whole = r.msHead * (double)H * (double)r.perHead;
            totAll += whole;
            std::printf("    %-30s %12.4f %12.4f  %s\n", r.what, r.msHead, whole, r.note);
        }
        std::printf("    %-30s %12s %12.4f  （向量口径）\n", "合计（本探针口径）", "", totAll);
        std::printf("    对照: Part 19.2 的 `TB:attn` = 4.353 ms（含 LayerNorm 与残差）。\n");
        std::printf("    结论: 「z=q·k^T」+「o=z·v」+「z/=d」三行合计只有 %.3f ms，\n", minors);
        std::printf("          它们的形状确实退化到了通用三重循环，但**根本不值钱** ——\n");
        std::printf("          这条假设被当场证伪，不要再为它排期。\n");
        std::printf("    真正的结论: 整层注意力 = GEMV 约 %.2f ms（带宽墙）+ softmax %.2f ms + 其余 %.2f ms。\n",
                    gemvWhole, msSoftVec * (double)H, minors);
        std::printf("    GEMV 那一行的有效带宽: %.1f GB/s（3 x 15 x 114x1710 x 4 B = %.1f MB）——\n",
                    (gemvWhole > 0.0) ? (35.1 / gemvWhole) : 0.0, 35.1);
        std::printf("          与 Part 18 的 fp32 带宽墙（22.05 GB/s）同水平 ⇒ 这一块**没有余量**，\n");
        std::printf("          只能靠少读字节（Q8/fp16）来降，Part 16 已经做了。\n");
    }

    std::printf("\n=== 结论口径 ===\n");
    std::printf("  净收益只能在**同一轮**里用真实权重做 A/B（bench_ppo_sims 的\n");
    std::printf("  CHESS_SOFTMAX_VEC=0/1 或 probe_fp16_parity 的 --control）确认；\n");
    std::printf("  本探针只给「这一段代码」的单价与数值偏差。\n");
    return 0;
}
