/*
 * ============================================================================
 *  test_rlcore_loss.cpp - 损失类 (S3: 值 + 梯度分离)
 * ============================================================================
 *
 *  闸门 (见 rlcore/docs/c1_c2_evaluate_loss_policies_plan_2026_12.md §3 S3):
 *    [A] value 与**独立 double 标量参考**逐项比 (1e-6 相对):
 *        参考实现是从 chinesechess/src/rl/diag.h:81/103/119 的 `entropy` /
 *        `crossEntropy` / `klDivergence` **原样抄进本文件**的 (规则 5: 这是测试自带的
 *        独立参考路径, 不是"另一个待测实现"); MSE/Huber 的参考是这里手写的 double 公式。
 *    [B] grad 与**中心差分**逐项比 (规则 4: 打印最坏点的下标 + 解析值 + 差分值);
 *        并与 bc.h/bc.cpp 的 `maskedCeLogitGrad` 解析口径 (π − t, 掩码外严格 0) 对拍。
 *    [C] **稀疏目标闸门**: Σt < 1 时必须 p·Σt − t (不是 p − t) —— 同时打印"错口径"
 *        的偏差, 证明这条闸门真的能区分两者。
 *    [D] Mask 语义: mask=0 的位置梯度**逐位是 0**, 值不含这些位置; 全掩码时全 0。
 *
 *  精度设置: FD 用中心差分 + eps=1e-4, 相对判据 1e-3 (log 类损失在 p 小处 1/p 放大).
 *  阈值按 |解析值| 缩放).
 * ============================================================================
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/softmax.h"
#include "loss/cross_entropy.h"
#include "loss/entropy.h"
#include "loss/huber.h"
#include "loss/kl.h"
#include "loss/mse.h"
#include "loss/softmax_cross_entropy.h"

using RL::Shape;
using RL::Tensor;
using namespace RL::loss;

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

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  未抛 %s\n", __FILE__, __LINE__, #ExT);  \
        }                                                                       \
    } while (0)

/* ============================================================================
 *  参考通道 (double 标量, 独立路径) —— 抄自 chinesechess/src/rl/diag.h
 * ============================================================================ */
static double safeOf(double v) { return std::isfinite(v) ? v : 0.0; }

static double refEntropy(const std::vector<double> &p)   /* diag.h:81 */
{
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); i++) {
        if (p[i] > 0.0) { sum += p[i]; }
    }
    if (sum <= 0.0) { return 0.0; }
    double h = 0.0;
    for (std::size_t i = 0; i < p.size(); i++) {
        if (p[i] > 0.0) {
            const double q = p[i] / sum;
            h -= q * std::log(q);
        }
    }
    return safeOf(h);
}

static double refCrossEntropy(const std::vector<double> &t, const std::vector<double> &p)  /* diag.h:103 */
{
    const std::size_t n = (t.size() < p.size()) ? t.size() : p.size();
    const double kFloor = 1e-12;
    double ce = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        if (t[i] <= 0.0) { continue; }
        const double pi = (p[i] > kFloor) ? p[i] : kFloor;
        ce -= t[i] * std::log(pi);
    }
    return safeOf(ce);
}

static double refKl(const std::vector<double> &t, const std::vector<double> &p)  /* diag.h:119 */
{
    const std::size_t n = (t.size() < p.size()) ? t.size() : p.size();
    const double kFloor = 1e-12;
    double kl = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        if (t[i] <= 0.0) { continue; }
        const double pi = (p[i] > kFloor) ? p[i] : kFloor;
        kl += t[i] * std::log(t[i] / pi);
    }
    if (kl < 0.0) { kl = 0.0; }
    return safeOf(kl);
}

/* 参考 softmax: double 标量实现 (独立路径; 内部 float 版见 SoftmaxCrossEntropy) */
static std::vector<double> refSoftmax(const std::vector<double> &z)
{
    double mx = z[0];
    for (std::size_t i = 1; i < z.size(); i++) {
        if (z[i] > mx) { mx = z[i]; }
    }
    std::vector<double> e(z.size());
    double s = 0.0;
    for (std::size_t i = 0; i < z.size(); i++) {
        e[i] = std::exp(z[i] - mx);
        s += e[i];
    }
    for (std::size_t i = 0; i < z.size(); i++) { e[i] /= s; }
    return e;
}

/* ============================================================================
 *  工具
 * ============================================================================ */
static void fillDeterministic(Tensor &t, unsigned seed, float lo, float hi)
{
    float *p = t.flat();
    unsigned s = seed ? seed : 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        p[i] = lo + u * (hi - lo);
    }
}

static void fillZero(Tensor &t) { t.fill(0.0f); }

static std::vector<double> toVec(const Tensor &t)
{
    const Tensor c = t.isContiguous() ? t : t.contiguous();
    std::vector<double> v((std::size_t)c.numel());
    for (int64_t i = 0; i < c.numel(); ++i) { v[(std::size_t)i] = (double)c.data()[i]; }
    return v;
}

static Tensor fromVec(const std::vector<double> &v)
{
    Tensor t(Shape{(int)v.size()});
    for (std::size_t i = 0; i < v.size(); ++i) { t.data()[(int64_t)i] = (float)v[i]; }
    return t;
}

/* 归一化到和为 1 的正概率张量 */
static Tensor makeProb(int64_t n, unsigned seed)
{
    Tensor t(Shape{(int)n});
    fillDeterministic(t, seed, 0.05f, 1.0f);
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) { s += (double)t.data()[i]; }
    for (int64_t i = 0; i < n; ++i) { t.data()[i] = (float)((double)t.data()[i] / s); }
    return t;
}

/* 逐行归一化的正概率张量 (每行和为 1, 每个元素 > 0)。
   KlDiv 必须用这种输入: 如果只是"每行元素都落在 (0,1)"而**行和不为 1**,
   t_i < p_i 的项会让 Σ t·ln(t/p) 为负, 被 kl.h 的"负值截 0"吃掉 ——
   实测这正是 [E] 段第一次跑出来的样子 (value mean=sum=0, grad=0),
   两个标签都是 0, 检查退化成 "0 == 0" 的假通过。 */
static Tensor makeRowProb(int64_t rows, int64_t width, unsigned seed)
{
    Tensor t(Shape{(int)rows, (int)width});
    fillDeterministic(t, seed, 0.05f, 1.0f);
    for (int64_t r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int64_t c = 0; c < width; ++c) { s += (double)t.at(r, c); }
        for (int64_t c = 0; c < width; ++c) { t.at(r, c) = (float)((double)t.at(r, c) / s); }
    }
    return t;
}

/* 中心差分: 对 base 的每个元素扰动, 得到 dL/dbase (逐元素) */
/* 中心差分 (double 域): 对 base 的每个元素扰动, 用**参考值函数** valueFn 求导。
   ⚠ 为什么在 double 域做: 在 float 张量上扰动时, `p ± eps` 的 float 舍入误差会被
   1/(2·eps) 放大, eps=1e-3 时 MSE 会给出 2e-4 的**假差** (实测), eps=1e-4 时
   softmax 的 float 噪声又让 SoftmaxCE 给出 1.3e-3 的假差。参考值函数用 double
   (规则 4: 参考必须是独立路径), 于是差分只受截断误差支配, 1e-6 的 eps 就够。 */
template <typename Fn>
static std::vector<double> centralDiffRef(Fn valueFn, std::vector<double> &base, double eps)
{
    std::vector<double> out(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
        const double v = base[i];
        base[i] = v + eps;
        const double lp = valueFn(base);
        base[i] = v - eps;
        const double lm = valueFn(base);
        base[i] = v;
        out[i] = (lp - lm) / (2.0 * eps);
    }
    return out;
}

/* 解析 vs 差分: 打印最坏点 (下标 + 解析值 + 差分值), 返回相对误差 */
static double compareGrad(const char *tag, const Tensor &analytic,
                          const std::vector<double> &fd, double relTol)
{
    if (analytic.numel() != (int64_t)fd.size()) {
        std::printf("    [%s] 元素数不同 (%lld vs %zu)\n", tag, (long long)analytic.numel(),
                    fd.size());
        return 1e30;
    }
    const float *ap = analytic.data();
    double worst = 0.0;
    int64_t worstIdx = -1;
    double worstA = 0.0, worstF = 0.0;
    for (std::size_t i = 0; i < fd.size(); ++i) {
        const double denom = std::fabs((double)ap[i]) > 1.0 ? std::fabs((double)ap[i]) : 1.0;
        const double rel = std::fabs((double)ap[i] - fd[i]) / denom;
        if (worstIdx < 0 || rel > worst) {
            worst = rel;
            worstIdx = (int64_t)i;
            worstA = (double)ap[i];
            worstF = fd[i];
        }
    }
    std::printf("    [%s] 相对误差 %.3e, 最坏点 i=%lld: 解析 %.9g vs 差分 %.9g (判据 %.1e)\n", tag,
                worst, (long long)worstIdx, worstA, worstF, relTol);
    CHECK(worst <= relTol);
    return worst;
}

/* value 与 double 参考的**相对**比较; 打印最坏一对 */
static void compareValue(const char *tag, double got, double ref, double relTol)
{
    const double denom = (std::fabs(ref) > 1e-3) ? std::fabs(ref) : 1e-3;
    const double rel = std::fabs(got - ref) / denom;
    std::printf("    [%s] 实现 %.9g vs 参考 %.9g, 相对误差 %.3e (判据 %.1e)\n", tag, got, ref, rel,
                relTol);
    CHECK(rel <= relTol);
}

/* ============================================================================
 *  [A] value 与 double 标量参考
 * ============================================================================ */
static void testValues()
{
    std::printf("\n[A] value 与独立 double 标量参考 (1e-6 相对)\n");
    const int64_t n = 10;

    /* ---- 稠密目标 CE (Σt = 1) ---- */
    const Tensor p1 = makeProb(n, 0x11u);
    Tensor t1(Shape{(int)n});
    fillDeterministic(t1, 0x22u, 0.0f, 1.0f);
    {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) { s += (double)t1.data()[i]; }
        for (int64_t i = 0; i < n; ++i) {
            t1.data()[i] = (float)((double)t1.data()[i] / s);
            if (i % 3 == 1) { t1.data()[i] = 0.0f; }   /* 有 0 目标项: 口径必须跳过 */
        }
    }
    {
        const CrossEntropy ce;
        const double ref = refCrossEntropy(toVec(t1), toVec(p1));
        compareValue("CE 稠密(p=10 项, 部分 t=0)", (double)ce.value(p1, t1), ref, 1e-6);
        /* 稀疏目标: Σt < 1 */
        Tensor t2 = t1.clone();
        t2.data()[0] *= 0.5f;
        const double ref2 = refCrossEntropy(toVec(t2), toVec(p1));
        double sumT = 0.0;
        for (int64_t i = 0; i < n; ++i) { sumT += (double)t2.data()[i]; }
        std::printf("    (稀疏目标 Σt = %.6f)\n", sumT);
        compareValue("CE 稀疏(Σt<1)", (double)ce.value(p1, t2), ref2, 1e-6);

        /* p 接近下限的情形: 参考也按 1e-12 兜底 */
        Tensor p3 = p1.clone();
        p3.data()[2] = 0.0f;
        compareValue("CE p=0 处按 1e-12 兜底", (double)ce.value(p3, t1),
                     refCrossEntropy(toVec(t1), toVec(p3)), 1e-6);
    }

    /* ---- KL ---- */
    {
        const KlDiv kl;
        compareValue("KL 稠密", (double)kl.value(p1, t1), refKl(toVec(t1), toVec(p1)), 1e-6);
        /* t 是"参考策略"时也可能不归一 */
        Tensor t4(Shape{(int)n});
        fillDeterministic(t4, 0x33u, 0.2f, 1.0f);
        compareValue("KL 未归一 t", (double)kl.value(p1, t4), refKl(toVec(t4), toVec(p1)), 1e-6);
    }

    /* ---- 熵 ---- */
    {
        const EntropyBonus ent(1.0f);
        compareValue("EntropyBonus(-βH, β=1)", (double)ent.value(p1, Tensor()),
                     -refEntropy(toVec(p1)), 1e-6);
        /* 未归一化的打分: diag.h 的 entropy 会自己归一 */
        Tensor raw(Shape{(int)n});
        fillDeterministic(raw, 0x44u, 0.1f, 3.0f);
        compareValue("熵(未归一输入)", (double)ent.value(raw, Tensor()), -refEntropy(toVec(raw)),
                     1e-6);
        const EntropyBonus ent2(0.5f);
        compareValue("EntropyBonus β=0.5", (double)ent2.value(p1, Tensor()),
                     -0.5 * refEntropy(toVec(p1)), 1e-6);
    }

    /* ---- SoftmaxCrossEntropy: 拿 double softmax 当参考 ---- */
    {
        Tensor z(Shape{(int)n});
        fillDeterministic(z, 0x55u, -1.5f, 1.5f);
        const std::vector<double> pd = refSoftmax(toVec(z));
        const SoftmaxCrossEntropy sce;
        compareValue("SoftmaxCE(logits)", (double)sce.value(z, t1),
                     refCrossEntropy(toVec(t1), pd), 1e-6);
        /* 内部 π 也必须与 linalg::softmaxTo **逐位**相同 (无 mask 时整块 = 逐行) */
        const Tensor pi = sce.probabilities(z);
        Tensor piL = z.clone();
        RL::linalg::softmaxTo(piL);
        bool bitwise = (pi.numel() == piL.numel());
        for (int64_t i = 0; i < n && bitwise; ++i) {
            std::uint32_t a = 0, b = 0;
            const float va = pi.data()[i], vb = piL.data()[i];
            std::memcpy(&a, &va, sizeof(a));
            std::memcpy(&b, &vb, sizeof(b));
            if (a != b) { bitwise = false; }
        }
        std::printf("    [SoftmaxCE π vs linalg::softmaxTo] 逐位相同 = %d\n", (int)bitwise);
        CHECK(bitwise);
    }

    /* ---- MSE / Huber: 手写 double 公式当参考 ---- */
    {
        Tensor a(Shape{(int)n}), b(Shape{(int)n});
        fillDeterministic(a, 0x66u, -2.0f, 2.0f);
        fillDeterministic(b, 0x77u, -2.0f, 2.0f);
        const Mse mse;
        double ref = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double r = (double)a.data()[i] - (double)b.data()[i];
            ref += r * r;
        }
        ref /= (double)n;
        compareValue("MSE", (double)mse.value(a, b), ref, 1e-6);

        const Huber huber(0.75f);
        double refh = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double r = (double)a.data()[i] - (double)b.data()[i];
            const double ar = std::fabs(r);
            refh += (ar <= 0.75) ? 0.5 * r * r : 0.75 * (ar - 0.5 * 0.75);
        }
        refh /= (double)n;
        compareValue("Huber(δ=0.75)", (double)huber.value(a, b), refh, 1e-6);
    }

    /* ---- 名字稳定 (日志/存盘要认它) ---- */
    std::printf("    name(): %s / %s / %s / %s / %s / %s\n", CrossEntropy().name(),
                SoftmaxCrossEntropy().name(), Mse().name(), Huber().name(),
                EntropyBonus().name(), KlDiv().name());
    CHECK(std::strcmp(CrossEntropy().name(), "CrossEntropy") == 0);
    CHECK(std::strcmp(SoftmaxCrossEntropy().name(), "SoftmaxCrossEntropy") == 0);
    CHECK(std::strcmp(EntropyBonus().name(), "EntropyBonus") == 0);
}

/* ============================================================================
 *  [B] grad vs 中心差分 (+ maskedCrossEntropy 的解析口径)
 * ============================================================================ */
static void testGradients()
{
    std::printf("\n[B] grad 与中心差分逐项比 (double 参考值函数, eps=1e-6) \n");
    const int64_t n = 10;
    const double eps = 1e-6;      /* p 域 */
    const double epsZ = 1e-5;     /* logits 域 (softmax 的尺度 ~1) */

    const Tensor p = makeProb(n, 0x11u);
    Tensor t(Shape{(int)n});
    fillDeterministic(t, 0x22u, 0.0f, 1.0f);
    {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) { s += (double)t.data()[i]; }
        for (int64_t i = 0; i < n; ++i) { t.data()[i] = (float)((double)t.data()[i] / s); }
    }
    const std::vector<double> pd = toVec(p);
    const std::vector<double> td = toVec(t);

    /* CE: dL/dp = -t/p */
    {
        const CrossEntropy ce;
        std::vector<double> base = pd;
        const std::vector<double> fd =
            centralDiffRef([&](const std::vector<double> &b) { return refCrossEntropy(td, b); }, base, eps);
        compareGrad("CE dL/dp", ce.grad(p, t), fd, 1e-4);
    }
    /* KL: dL/dp = -t/p (t 是参考策略) */
    {
        const KlDiv kl;
        std::vector<double> base = pd;
        const std::vector<double> fd =
            centralDiffRef([&](const std::vector<double> &b) { return refKl(td, b); }, base, eps);
        compareGrad("KL dL/dp", kl.grad(p, t), fd, 1e-4);
    }
    /* 熵: dL/dp = -β/rows · (T - S·ln p)/S² */
    {
        const EntropyBonus ent(1.0f);
        std::vector<double> base = pd;
        const std::vector<double> fd = centralDiffRef(
            [&](const std::vector<double> &b) { return -1.0 * refEntropy(b); }, base, eps);
        compareGrad("熵 dL/dp", ent.grad(p, Tensor()), fd, 1e-4);
        const EntropyBonus ent2(0.25f);
        std::vector<double> base2 = pd;
        const std::vector<double> fd2 = centralDiffRef(
            [&](const std::vector<double> &b) { return -0.25 * refEntropy(b); }, base2, eps);
        compareGrad("熵(β=0.25) dL/dp", ent2.grad(p, Tensor()), fd2, 1e-3);
    }
    /* MSE / Huber: 参考 = 手写 double 公式 */
    {
        Tensor a(Shape{(int)n}), b(Shape{(int)n});
        fillDeterministic(a, 0x66u, -2.0f, 2.0f);
        fillDeterministic(b, 0x77u, -2.0f, 2.0f);
        const std::vector<double> ad = toVec(a);
        const std::vector<double> bd = toVec(b);
        const Mse mse;
        std::vector<double> base = ad;
        const std::vector<double> fd = centralDiffRef(
            [&](const std::vector<double> &x) {
                double acc = 0.0;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    const double r = x[i] - bd[i];
                    acc += r * r;
                }
                return acc / (double)x.size();
            },
            base, eps);
        compareGrad("MSE dL/dp", mse.grad(a, b), fd, 1e-4);

        const Huber huber(0.75f);
        std::vector<double> base2 = ad;
        const std::vector<double> fd2 = centralDiffRef(
            [&](const std::vector<double> &x) {
                double acc = 0.0;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    const double r = x[i] - bd[i];
                    const double ar = std::fabs(r);
                    acc += (ar <= 0.75) ? 0.5 * r * r : 0.75 * (ar - 0.5 * 0.75);
                }
                return acc / (double)x.size();
            },
            base2, eps);
        compareGrad("Huber dL/dp", huber.grad(a, b), fd2, 1e-4);
    }
    /* SoftmaxCE: dL/dlogits = p·Σt − t (参考值函数 = double softmax + diag.h 的 CE) */
    {
        Tensor z(Shape{(int)n});
        fillDeterministic(z, 0x55u, -1.5f, 1.5f);
        const SoftmaxCrossEntropy sce;
        std::vector<double> base = toVec(z);
        const std::vector<double> fd = centralDiffRef(
            [&](const std::vector<double> &b) { return refCrossEntropy(td, refSoftmax(b)); }, base,
            epsZ);
        compareGrad("SoftmaxCE dL/dlogits", sce.grad(z, t), fd, 1e-4);
    }

    /* 与 bc.h / bc.cpp 的 maskedCeLogitGrad 解析口径对拍:
       参考通道 = "合法列 π−t, 掩码外严格 0" (bc.cpp:82-97 逐字口径, 这里用
       linalg::maskedSoftmax 造的 π; 目标 Σt = 1 时才等于 p·Σt − t)。 */
    {
        const int64_t na = 12;
        Tensor z(Shape{(int)na});
        fillDeterministic(z, 0x99u, -1.0f, 1.0f);
        Tensor mk(Shape{(int)na});
        for (int64_t i = 0; i < na; ++i) { mk.data()[i] = (i % 4 == 3) ? 0.0f : 1.0f; }
        Tensor tgt(Shape{(int)na});
        fillZero(tgt);
        tgt.data()[1] = 1.0f;   /* 单点标签, Σt = 1 */

        const SoftmaxCrossEntropy sce;
        const Tensor got = sce.grad(z, tgt, &mk);

        /* 参考: π = maskedSoftmax(z) (用实现自己的 probabilities() 造 π, 但公式独立写) */
        const Tensor pi = sce.probabilities(z, &mk);
        double worst = 0.0;
        int64_t worstIdx = -1;
        float worstRef = 0.0f;
        for (int64_t i = 0; i < na; ++i) {
            const float ref = (mk.data()[i] > 0.5f) ? (pi.data()[i] - tgt.data()[i]) : 0.0f;
            const double d = std::fabs((double)got.data()[i] - (double)ref);
            if (worstIdx < 0 || d > worst) {
                worst = d;
                worstIdx = i;
                worstRef = ref;
            }
        }
        std::printf("    [maskedCeLogitGrad 口径] max|Δ| = %.3e, 最坏点 i=%lld: 实现 %.9g vs 参考 %.9g\n",
                    worst, (long long)worstIdx, (double)got.data()[worstIdx], (double)worstRef);
        CHECK(worst <= 1e-6);
        /* 掩码外必须**逐位**是 0 */
        bool exactZero = true;
        for (int64_t i = 0; i < na; ++i) {
            if (mk.data()[i] <= 0.5f) {
                std::uint32_t bits = 0;
                const float v = got.data()[i];
                std::memcpy(&bits, &v, sizeof(bits));
                if (bits != 0u) { exactZero = false; }
            }
        }
        CHECK(exactZero);
    }
}

/* ============================================================================
 *  [C] 稀疏目标闸门: p·Σt − t, 不是 p − t
 * ============================================================================ */
static void testSparseTargetSemantics()
{
    std::printf("\n[C] 稀疏目标 (Σt<1) 的语义闸门: p·Σt − t (不是 p − t)\n");
    const int64_t n = 8;
    Tensor z(Shape{(int)n});
    fillDeterministic(z, 0xB1u, -1.0f, 1.0f);
    /* 两个目标项, 和 = 0.6 */
    Tensor t(Shape{(int)n});
    fillZero(t);
    t.data()[0] = 0.4f;
    t.data()[3] = 0.2f;
    const double sumT = 0.6;

    const SoftmaxCrossEntropy sce;
    const Tensor pi = sce.probabilities(z);
    const Tensor got = sce.grad(z, t);

    double worstRight = 0.0, worstWrong = 0.0;
    int64_t idxRight = -1;
    float refRight = 0.0f, refWrong = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float right = pi.data()[i] * (float)sumT - t.data()[i];
        const float wrong = pi.data()[i] - t.data()[i];
        const double dRight = std::fabs((double)got.data()[i] - (double)right);
        const double dWrong = std::fabs((double)got.data()[i] - (double)wrong);
        if (idxRight < 0 || dRight > worstRight) {
            worstRight = dRight;
            idxRight = i;
            refRight = right;
            refWrong = wrong;
        }
        if (dWrong > worstWrong) { worstWrong = dWrong; }
    }
    std::printf("    对 p·Σt − t: max|Δ| = %.3e (最坏点 i=%lld: 实现 %.9g vs 参考 %.9g)\n", worstRight,
                (long long)idxRight, (double)got.data()[idxRight], (double)refRight);
    std::printf("    对 p − t   : max|Δ| = %.3e (错口径在该点应为 %.9g)\n", worstWrong,
                (double)refWrong);
    CHECK(worstRight <= 1e-6);
    CHECK(worstWrong > 1e-2);   /* 两种口径确实不同 => 闸门有区分力 */

    /* 同时用差分独立确认一次 (不依赖上面那条公式; 参考值函数走 double 路径) */
    std::vector<double> zbase = toVec(z);
    const std::vector<double> td = toVec(t);
    const std::vector<double> fd = centralDiffRef(
        [&](const std::vector<double> &b) { return refCrossEntropy(td, refSoftmax(b)); }, zbase,
        1e-5);
    compareGrad("SoftmaxCE(稀疏) dL/dlogits", got, fd, 1e-4);

    /* CE 本身的稀疏语义: 只累加 Σt 的那两项, 不做归一化 */
    const Tensor p = makeProb(n, 0xC3u);
    const CrossEntropy ce;
    const double ref = -(double)t.data()[0] * std::log((double)p.data()[0]) -
                       (double)t.data()[3] * std::log((double)p.data()[3]);
    compareValue("CE 稀疏 = 只算 Σt 的项", (double)ce.value(p, t), ref, 1e-6);
}

/* ============================================================================
 *  [D] Mask / ignore 语义
 * ============================================================================ */
static bool gradIsExactlyZeroAt(const Tensor &g, const Tensor &mask)
{
    for (int64_t i = 0; i < g.numel(); ++i) {
        if (mask.data()[i] > 0.5f) { continue; }
        std::uint32_t bits = 0;
        const float v = g.data()[i];
        std::memcpy(&bits, &v, sizeof(bits));
        if (bits != 0u) { return false; }
    }
    return true;
}

static void testMaskSemantics()
{
    std::printf("\n[D] Mask / ignore 语义 (mask=0 处梯度逐位为 0)\n");
    const int64_t n = 9;
    Tensor mask(Shape{(int)n});
    for (int64_t i = 0; i < n; ++i) { mask.data()[i] = (i % 3 == 0) ? 0.0f : 1.0f; }
    const Tensor p = makeProb(n, 0x11u);
    Tensor t(Shape{(int)n});
    fillDeterministic(t, 0x22u, 0.0f, 1.0f);
    {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) { s += (double)t.data()[i]; }
        for (int64_t i = 0; i < n; ++i) { t.data()[i] = (float)((double)t.data()[i] / s); }
    }

    {
        const CrossEntropy ce;
        CHECK(gradIsExactlyZeroAt(ce.grad(p, t, &mask), mask));
        const KlDiv kl;
        CHECK(gradIsExactlyZeroAt(kl.grad(p, t, &mask), mask));
        const EntropyBonus ent;
        CHECK(gradIsExactlyZeroAt(ent.grad(p, Tensor(), &mask), mask));
        Tensor a(Shape{(int)n}), b(Shape{(int)n});
        fillDeterministic(a, 0x66u, -2.0f, 2.0f);
        fillDeterministic(b, 0x77u, -2.0f, 2.0f);
        const Mse mse;
        CHECK(gradIsExactlyZeroAt(mse.grad(a, b, &mask), mask));
        const Huber huber;
        CHECK(gradIsExactlyZeroAt(huber.grad(a, b, &mask), mask));
        Tensor z(Shape{(int)n});
        fillDeterministic(z, 0x55u, -1.0f, 1.0f);
        const SoftmaxCrossEntropy sce;
        CHECK(gradIsExactlyZeroAt(sce.grad(z, t, &mask), mask));
    }

    /* 值: 掩掉的位置不贡献 —— 把被掩位置的 t 改成任意值, 值完全不变 */
    {
        const CrossEntropy ce;
        Tensor t2 = t.clone();
        for (int64_t i = 0; i < n; ++i) {
            if (mask.data()[i] <= 0.5f) { t2.data()[i] = 0.77f; }
        }
        const double v1 = (double)ce.value(p, t, &mask);
        const double v2 = (double)ce.value(p, t2, &mask);
        std::printf("    掩掉位置的 t 改写成 0.77: 值 %.9g -> %.9g (必须相同)\n", v1, v2);
        CHECK(v1 == v2);
    }

    /* 全掩码: 值 0、梯度全 0 (不是 NaN) */
    {
        Tensor zeroMask(Shape{(int)n});
        fillZero(zeroMask);
        const CrossEntropy ce;
        CHECK(ce.value(p, t, &zeroMask) == 0.0f);
        bool allZero = true;
        const Tensor g = ce.grad(p, t, &zeroMask);
        for (int64_t i = 0; i < n; ++i) {
            if (g.data()[i] != 0.0f) { allZero = false; }
        }
        CHECK(allZero);
        const Mse mse;
        CHECK(mse.value(p, t, &zeroMask) == 0.0f);
        CHECK(mse.grad(p, t, &zeroMask).data()[0] == 0.0f);
        const Huber huber;
        CHECK(huber.value(p, t, &zeroMask) == 0.0f);
        const KlDiv kl;
        CHECK(kl.value(p, t, &zeroMask) == 0.0f);
        const EntropyBonus ent;
        CHECK(ent.value(p, Tensor(), &zeroMask) == 0.0f);
    }

    /* 掩码/MSE 的均值分母是"合法元素个数": 与去掉被掩元素的子集计算一致 */
    {
        std::vector<double> keep;
        for (int64_t i = 0; i < n; ++i) {
            if (mask.data()[i] > 0.5f) { keep.push_back((double)p.data()[i] - (double)t.data()[i]); }
        }
        double ref = 0.0;
        for (std::size_t i = 0; i < keep.size(); ++i) { ref += keep[i] * keep[i]; }
        ref /= (double)keep.size();
        const Mse mse;
        compareValue("MSE(mask) = 合法子集均值", (double)mse.value(p, t, &mask), ref, 1e-6);
    }

    /* 错误路径: 掩码短了/目标数不对 必须响亮失败 */
    Tensor shortMask(Shape{(int)(n - 1)});
    shortMask.fill(1.0f);
    const CrossEntropy ce;
    CHECK_THROWS(ce.value(p, t, &shortMask), std::invalid_argument);
    CHECK_THROWS(ce.grad(p, t, &shortMask), std::invalid_argument);
    Tensor badTarget(Shape{(int)(n + 1)});
    badTarget.fill(1.0f);
    CHECK_THROWS(ce.value(p, badTarget), std::invalid_argument);
    const SoftmaxCrossEntropy sce;
    CHECK_THROWS(sce.grad(p, t, &shortMask), std::invalid_argument);
}

/* ============================================================================
 *  [E] 批语义: 逐行 (最后一维是分布轴)
 * ============================================================================ */
static void testBatchRows()
{
    std::printf("\n[E] 批语义: 每行独立 softmax/熵\n");
    const int rows = 3, width = 6;
    Tensor z(Shape{rows, width});
    fillDeterministic(z, 0x7Au, -1.0f, 1.0f);
    const SoftmaxCrossEntropy sce;
    const Tensor pi = sce.probabilities(z);
    bool eachRowSumsOne = true;
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int c = 0; c < width; ++c) { s += (double)pi.at(r, c); }
        std::printf("    行 %d: Σπ = %.9f\n", r, s);
        if (std::fabs(s - 1.0) > 1e-6) { eachRowSumsOne = false; }
    }
    CHECK(eachRowSumsOne);

    /* 逐行的值 = 各行 CE 之和 */
    Tensor t(Shape{rows, width});
    fillZero(t);
    t.at(0, 1) = 1.0f;
    t.at(1, 4) = 1.0f;
    double ref = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < width; ++c) {
            const double tt = (double)t.at(r, c);
            if (tt > 0.0) { ref -= tt * std::log((double)pi.at(r, c)); }
        }
    }
    compareValue("SoftmaxCE 批(逐行求和)", (double)sce.value(z, t), ref, 1e-6);

    /* 熵: 逐行熵的平均 */
    const EntropyBonus ent(1.0f);
    double hsum = 0.0;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> row;
        for (int c = 0; c < width; ++c) { row.push_back((double)pi.at(r, c)); }
        hsum += refEntropy(row);
    }
    compareValue("熵(批) = 逐行平均", (double)ent.value(pi, Tensor()), -hsum / rows, 1e-6);
}

/* ============================================================================
 *  [E] 归约标签 (C6): Mean 与 Sum 必须只差一个自然计数
 * ============================================================================
 *  每个 loss 都有一个 `Reduction` 成员，默认值 = **改动前的口径**（见 reduction.h
 *  的表）。这一节钉住标签的**语义**：同一个损失、同一组输入，
 *     value(Sum) == value(Mean) × 自然计数，  grad(Sum) == grad(Mean) × 自然计数
 *  自然计数：逐元素损失 (Mse/Huber) = 合法元素数；分布型 (CE/SoftmaxCE/KlDiv/Entropy)
 *  = 行数。这条成立，"换归约"就只是换一个已知因子，不会把 A/B 读数悄悄变成 "n 倍"
 *  （这正是 C6 / D2'' 的动机）。
 */
static void testReductionLabels()
{
    std::printf("\n[E] 归约标签 (C6): Sum / Mean 只差自然计数\n");
    const int rows = 4, width = 6;
    const int64_t n = (int64_t)rows * width;

    /* 逐元素损失用 (pred, target) 同形；概率型用概率张量 */
    Tensor pred(Shape{rows, width});
    fillDeterministic(pred, 0xD1u, 0.05f, 0.95f);
    Tensor target(Shape{rows, width});
    fillZero(target);
    for (int r = 0; r < rows; ++r) { target.at(r, r % width) = 1.0f; }

    double worstValueRel = 0.0;
    auto checkPair = [&](const char *tag, const iLoss &mean, const iLoss &sum, double count,
                         const Tensor &p, const Tensor &t) {
        const double vm = (double)mean.value(p, t);
        const double vs = (double)sum.value(p, t);
        const Tensor gm = mean.grad(p, t);
        const Tensor gs = sum.grad(p, t);
        double worstG = 0.0, worstCrit = 0.0;
        int64_t wi = 0;
        for (int64_t i = 0; i < (int64_t)gs.numel(); ++i) {
            const double want = (double)gm.data()[i] * count;
            const double d = std::fabs((double)gs.data()[i] - want);
            const double crit = 2e-7 + 2e-5 * std::fabs(want);
            if (d / crit > worstCrit) {
                worstCrit = d / crit;
                worstG = d;
                wi = i;
            }
        }
        const double vRel = std::fabs(vs - vm * count) / (1.0 + std::fabs(vs));
        worstValueRel = std::max(worstValueRel, vRel);
        std::printf("    %-20s value mean=%.9g sum=%.9g (sum/(mean*%g)=%.9f rel=%.2e) | "
                    "grad max|Δ|=%.3e @%lld (判据比 %.2f)\n",
                    tag, vm, vs, count, vm != 0.0 ? vs / (vm * count) : 0.0, vRel, worstG,
                    (long long)wi, worstCrit);
        CHECK(vRel <= 1e-5);
        CHECK(worstCrit <= 1.0);
    };

    checkPair("Mse(逐元素)", Mse(Reduction::Mean), Mse(Reduction::Sum), (double)n, pred, target);
    checkPair("Huber(逐元素)", Huber(1.0f, Reduction::Mean), Huber(1.0f, Reduction::Sum),
              (double)n, pred, target);

    /* 分布型: 自然计数 = 行数 */
    Tensor prob(Shape{rows, width});
    fillDeterministic(prob, 0xD2u, 0.05f, 0.95f);
    Tensor ptarget(Shape{rows, width});
    fillDeterministic(ptarget, 0xD3u, 0.0f, 0.3f);

    checkPair("CrossEntropy(按行)", CrossEntropy(detail::kCeFloor, Reduction::Mean),
              CrossEntropy(detail::kCeFloor, Reduction::Sum), (double)rows, prob, ptarget);
    checkPair("SoftmaxCE(按行)", SoftmaxCrossEntropy(detail::kCeFloor, Reduction::Mean),
              SoftmaxCrossEntropy(detail::kCeFloor, Reduction::Sum), (double)rows, prob,
              ptarget);
    checkPair("EntropyBonus(按行)", EntropyBonus(1.0f, Reduction::Mean),
              EntropyBonus(1.0f, Reduction::Sum), (double)rows, prob, ptarget);
    /* KlDiv 用**逐行归一化**的分布: 上面的 prob/ptarget 行和不为 1, Σ t·ln(t/p) 会为负、
       被 kl.h 截到 0, 于是两个标签都是 0 —— 那样这一节的 KlDiv 一行就是假通过。 */
    Tensor kprob = makeRowProb(rows, width, 0xE1u);
    Tensor ktarget = makeRowProb(rows, width, 0xE2u);
    const iLoss &klMean = KlDiv(detail::kCeFloor, Reduction::Mean);
    const iLoss &klSum = KlDiv(detail::kCeFloor, Reduction::Sum);
    checkPair("KlDiv(按行)", klMean, klSum, (double)rows, kprob, ktarget);
    const double klSumValue = (double)klSum.value(kprob, ktarget);
    CHECK(klSumValue > 1e-3);   /* 非退化闸门: KL 必须真的是正数, 否则上面只剩 "0==0" */

    /* 默认值必须是**改动前的口径**（标签不是"新行为"，而是"把已有口径写出来"） */
    CHECK(Mse().reduction == Reduction::Mean);
    CHECK(Huber().reduction == Reduction::Mean);
    CHECK(EntropyBonus().reduction == Reduction::Mean);
    CHECK(CrossEntropy().reduction == Reduction::Sum);
    CHECK(SoftmaxCrossEntropy().reduction == Reduction::Sum);
    CHECK(KlDiv().reduction == Reduction::Sum);
    std::printf("    默认标签: Mse/Huber/Entropy=Mean, CE/SoftmaxCE/KlDiv=Sum (=改动前口径)\n");
    std::printf("    值口径最坏相对误差 = %.2e (判据 1e-5)\n", worstValueRel);
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::loss 损失类 [S3] ====\n");
    testValues();
    testGradients();
    testSparseTargetSemantics();
    testMaskSemantics();
    testBatchRows();
    testReductionLabels();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
