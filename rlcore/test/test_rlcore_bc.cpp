/*
 * ============================================================================
 *  test_rlcore_bc.cpp - A1: iAlgorithm / Sample / Batch / Bc 的闸门
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §3 的 A1 验收四条 + 两条补充:
 *    [A] BC 损失与梯度的**中心差分闸门**（差分在 **double 域**做，对**double 参考值
 *        函数**求差分 —— float 域扰动会给出 2e-3 级假差，见 test_rlcore_loss.cpp 的
 *        实测记录）；最坏点打印下标 + 两侧的值 + 判据 + 比值（规则 4）；
 *    [B] 固定 seed 的 `act()` golden 序列: 同 seed 两次调用**逐位**相同（同一个对象
 *        两次、以及两个同种子的对象各一次）；
 *    [C] `paramCount()` 与**手工装配**逐项相等（逐张量 + 元素数 + 权重逐位相同）；
 *    [D] `update()` 返回的 `UpdateStats` 五个字段与**独立参考**一致；
 *    [E] **样本深拷贝闸门**: 存进 batch 之后再改原张量/改样本，batch 里的值不变
 *        （`docs/tensor_v1_to_v2_semantic_breaks_2026_12.md` 第 1/3 条）；
 *    [F] **反例闸门**: 直接读 `src/alg/*.h` 的源码串，断言不含游戏维度常量
 *        （规则 9: 维度由调用方注入）；
 *    [G] 响亮失败: 空批 / 维度不符 / 掩码宽不符 / 目标落空的样本被拒收。
 *
 *  ----------------------------------------------------------------------------
 *  参考通道（规则 5: 必须写清"是谁的实现"）
 *  ----------------------------------------------------------------------------
 *  `RefNet` 是**本文件自带的 double 标量 MLP**（前向、解析反向、损失、熵都独立写），
 *  它不是"另一个待比较的实现": 待测实现是 `alg::Bc`（float + layers::/loss::/optim::）。
 *  两层之间的对拍因此能定位到"算法编排"这一层:
 *    * `RefNet` 的权重由 `Bc::params()` **读出来**（逐位相同的初值）；
 *    * `RefNet` 自己的解析梯度先与**中心差分**对拍（确认参考没错），再与 `Bc` 的
 *      梯度对拍（确认编排没错）。
 *  损失口径的独立来源: chinesechess/src/rl/bc.cpp 的 `denseMaskAndTarget`（掩码/目标
 *  摊开）与 `maskedCeLogitGrad`（合法列 π−t、掩码外严格 0）；本文件的 double 参考按
 *  **链式法则的一般式** π·Σt − t 写（Σt = 1 时退化成旧口径，稀疏目标时是唯一正确的
 *  形式，见 alg/bc.h 文件头差异 1）。
 * ============================================================================
 */
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "fixtures/alg/batch.h"
#include "fixtures/alg/bc.h"
#include "fixtures/alg/i_algorithm.h"
#include "fixtures/alg/sample.h"
#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/sequential.h"
#include "loss/softmax_cross_entropy.h"
#include "optim/adam.h"
#include "optim/optimizer.h"

using RL::Shape;
using RL::Tensor;
using RL::alg::Batch;
using RL::alg::Bc;
using RL::alg::Sample;
using RL::alg::UpdateStats;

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
 *  测试规模 (全部是**测试自己的**维度, 与任何游戏无关)
 * ============================================================================ */
static const int kIn = 5;        /* inDim   */
static const int kHidden = 4;    /* hidden  */
static const int kAct = 6;       /* actionDim */
static const unsigned kSeed = 0x51u;
static const double kCeFloor = 1e-12;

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

static std::vector<double> toVec(const Tensor &t)
{
    const Tensor c = t.isContiguous() ? t : t.contiguous();
    std::vector<double> v((std::size_t)c.numel());
    for (int64_t i = 0; i < c.numel(); ++i) { v[(std::size_t)i] = (double)c.data()[i]; }
    return v;
}

/* 把一组参数张量摊成一个 double 向量 (顺序 = params() 的顺序) */
static std::vector<double> paramFlat(const std::vector<Tensor *> &ps)
{
    std::vector<double> out;
    for (const Tensor *p : ps) {
        const std::vector<double> v = toVec(*p);
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

/* 梯度快照 (深拷贝) 摊成一维, 顺序与 params() 相同 */
static std::vector<double> snapshotFlat(const Bc &bc)
{
    std::vector<double> out;
    for (const Tensor &t : bc.gradSnapshot()) {
        const std::vector<double> v = toVec(t);
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

static bool bitwiseSame(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) { return false; }
    const Tensor ca = a.isContiguous() ? a : a.contiguous();
    const Tensor cb = b.isContiguous() ? b : b.contiguous();
    return std::memcmp(ca.data(), cb.data(), (std::size_t)ca.numel() * sizeof(float)) == 0;
}

/* 规则 4: 最坏点的下标 + 两侧的值 + 判据 + 比值 */
static void reportWorst(const char *tag, int64_t idx, double impl, double ref, double rel,
                        double tol)
{
    const double ratio = (std::fabs(ref) > 1e-30) ? (impl / ref) : 0.0;
    std::printf("    [%s] 最坏点 i=%lld: 实现 %.9g vs 参考 %.9g (比值 %.9f), "
                "相对误差 %.3e, 判据 %.1e\n",
                tag, (long long)idx, impl, ref, ratio, rel, tol);
}

/* 逐项相对误差比较 (分母 = max(|实现|,1)); 打印最坏点并计闸门 */
static double compareGradVec(const char *tag, const std::vector<double> &impl,
                             const std::vector<double> &ref, double tol)
{
    if (impl.size() != ref.size()) {
        std::printf("    [%s] 长度不同 (%zu vs %zu)\n", tag, impl.size(), ref.size());
        ++g_fail;
        return 1e30;
    }
    double worst = 0.0;
    int64_t worstIdx = -1;
    for (std::size_t i = 0; i < impl.size(); ++i) {
        const double denom = std::fabs(impl[i]) > 1.0 ? std::fabs(impl[i]) : 1.0;
        const double rel = std::fabs(impl[i] - ref[i]) / denom;
        if (worstIdx < 0 || rel > worst) {
            worst = rel;
            worstIdx = (int64_t)i;
        }
    }
    reportWorst(tag, worstIdx, impl[(std::size_t)worstIdx], ref[(std::size_t)worstIdx], worst, tol);
    CHECK(worst <= tol);
    return worst;
}

/* 标量比较 (值/范数/熵): 相对误差 + 最坏点 (这里"下标"就是字段本身) */
static void compareValue(const char *tag, double got, double ref, double tol)
{
    const double denom = (std::fabs(ref) > 1e-3) ? std::fabs(ref) : 1e-3;
    const double rel = std::fabs(got - ref) / denom;
    const double ratio = (std::fabs(ref) > 1e-30) ? (got / ref) : 0.0;
    std::printf("    [%s] 实现 %.9g vs 参考 %.9g (比值 %.9f), 相对误差 %.3e, 判据 %.1e\n", tag, got,
                ref, ratio, rel, tol);
    CHECK(rel <= tol);
}

/* 中心差分 (double 域): 对 base 的每个元素扰动, 用参考值函数求导 (eps=1e-6 足够) */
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

/* ============================================================================
 *  [参考通道] double 标量 MLP: 前向 / 解析反向 / 损失 / 熵 (本文件自带, 独立路径)
 * ============================================================================
 *  布局: 参数摊平顺序 = W1(kHidden×kIn), b1(kHidden), W2(kAct×kHidden), b2(kAct)
 *  —— 与 alg::Bc 的 Sequential(Linear, Tanh, Linear) 的 params() 顺序**相同**。
 *  激活固定 Tanh (参考实现里就是 std::tanh; 换 Gelu 只是把 df 换掉, 与本闸门
 *  要验的东西——掩码/稀疏目标/批平均——无关)。
 */
struct RefNet
{
    std::vector<double> W1, b1, W2, b2;

    RefNet() : W1((std::size_t)(kHidden * kIn), 0.0), b1((std::size_t)kHidden, 0.0),
               W2((std::size_t)(kAct * kHidden), 0.0), b2((std::size_t)kAct, 0.0)
    {
    }

    std::size_t flatSize() const { return W1.size() + b1.size() + W2.size() + b2.size(); }

    std::vector<double> flat() const
    {
        std::vector<double> v;
        v.reserve(flatSize());
        v.insert(v.end(), W1.begin(), W1.end());
        v.insert(v.end(), b1.begin(), b1.end());
        v.insert(v.end(), W2.begin(), W2.end());
        v.insert(v.end(), b2.begin(), b2.end());
        return v;
    }

    void setFlat(const std::vector<double> &v)
    {
        std::size_t o = 0;
        for (std::size_t i = 0; i < W1.size(); ++i) { W1[i] = v[o++]; }
        for (std::size_t i = 0; i < b1.size(); ++i) { b1[i] = v[o++]; }
        for (std::size_t i = 0; i < W2.size(); ++i) { W2[i] = v[o++]; }
        for (std::size_t i = 0; i < b2.size(); ++i) { b2[i] = v[o++]; }
    }

    /* 单行前向: h = tanh(W1·x + b1), z = W2·h + b2 */
    void forwardRow(const std::vector<double> &x, std::vector<double> &h,
                    std::vector<double> &z) const
    {
        h.assign((std::size_t)kHidden, 0.0);
        for (int i = 0; i < kHidden; ++i) {
            double acc = b1[(std::size_t)i];
            for (int k = 0; k < kIn; ++k) {
                acc += W1[(std::size_t)(i * kIn + k)] * x[(std::size_t)k];
            }
            h[(std::size_t)i] = std::tanh(acc);
        }
        z.assign((std::size_t)kAct, 0.0);
        for (int j = 0; j < kAct; ++j) {
            double acc = b2[(std::size_t)j];
            for (int i = 0; i < kHidden; ++i) {
                acc += W2[(std::size_t)(j * kHidden + i)] * h[(std::size_t)i];
            }
            z[(std::size_t)j] = acc;
        }
    }
};

/* 一个批的输入 (double 拷贝; 参考通道自己的数据) */
struct RefBatch
{
    std::vector<std::vector<double>> x;     /* B × kIn */
    std::vector<std::vector<double>> mask;  /* B × kAct (0/1) */
    std::vector<std::vector<double>> tgt;   /* B × kAct */

    int rows() const { return (int)x.size(); }
};

/* masked softmax (double): 只在 mask > 0.5 的列上归一, 其余严格 0 */
static void maskedSoftmaxRef(const std::vector<double> &z, const std::vector<double> &m,
                             std::vector<double> &pi)
{
    pi.assign(z.size(), 0.0);
    double mx = 0.0;
    bool first = true;
    for (std::size_t k = 0; k < z.size(); ++k) {
        if (m[k] <= 0.5) { continue; }
        if (first || z[k] > mx) { mx = z[k]; first = false; }
    }
    if (first) { return; }   /* 没有合法列 */
    double s = 0.0;
    for (std::size_t k = 0; k < z.size(); ++k) {
        if (m[k] <= 0.5) { continue; }
        pi[k] = std::exp(z[k] - mx);
        s += pi[k];
    }
    if (s <= 0.0) {
        pi.assign(z.size(), 0.0);
        return;
    }
    for (std::size_t k = 0; k < z.size(); ++k) { pi[k] /= s; }
}

/* 批损失 (double): 逐行 CE (只算 t>0), 再按批平均 —— 与 policies::ReductionMean 同口径 */
static double refLoss(const RefNet &net, const RefBatch &b)
{
    double total = 0.0;
    for (int r = 0; r < b.rows(); ++r) {
        std::vector<double> h, z;
        net.forwardRow(b.x[(std::size_t)r], h, z);
        std::vector<double> pi;
        maskedSoftmaxRef(z, b.mask[(std::size_t)r], pi);
        double row = 0.0;
        for (int k = 0; k < kAct; ++k) {
            const double t = b.tgt[(std::size_t)r][(std::size_t)k];
            if (!(t > 0.0)) { continue; }
            const double p = pi[(std::size_t)k] > kCeFloor ? pi[(std::size_t)k] : kCeFloor;
            row -= t * std::log(p);
        }
        total += row;
    }
    return total / (double)b.rows();
}

/* 批的平均掩码熵 (double; 与 loss::EntropyBonus::meanEntropy 同口径) */
static double refMeanEntropy(const RefNet &net, const RefBatch &b)
{
    double total = 0.0;
    for (int r = 0; r < b.rows(); ++r) {
        std::vector<double> h, z;
        net.forwardRow(b.x[(std::size_t)r], h, z);
        std::vector<double> pi;
        maskedSoftmaxRef(z, b.mask[(std::size_t)r], pi);
        double s = 0.0;
        for (int k = 0; k < kAct; ++k) {
            if (pi[(std::size_t)k] > 0.0) { s += pi[(std::size_t)k]; }
        }
        if (s <= 0.0) { continue; }
        double ent = 0.0;
        for (int k = 0; k < kAct; ++k) {
            if (!(pi[(std::size_t)k] > 0.0)) { continue; }
            const double q = pi[(std::size_t)k] / s;
            ent -= q * std::log(q);
        }
        total += ent;
    }
    return total / (double)b.rows();
}

/*
 *  批的解析梯度 (double):
 *      dL/dz_bk = (1/B)·(π_bk·Σt_b − t_bk)   合法列
 *               = 0                          非法列 (掩码外, 精确 0)
 *  然后按 tanh 复合反传到 W1/b1/W2/b2 (累加到出参, 与 layers::Linear 同口径)。
 *  Σt 按**整行**累加 (与 loss::SoftmaxCrossEntropy::grad 的口径一致)。
 *
 *  `unitMass = true` 时把 Σt 强行当 1（即 dz = π − t）—— 那是 chinesechess/src/rl/bc.cpp
 *  的旧口径，只在 Σt = 1 时正确。它在这里只用来做**区分力自检**：闸门必须能把它否决。
 */
static std::vector<double> refGrad(const RefNet &net, const RefBatch &b, bool unitMass = false)
{
    RefNet g;
    const double invB = 1.0 / (double)b.rows();
    for (int r = 0; r < b.rows(); ++r) {
        const std::vector<double> &x = b.x[(std::size_t)r];
        const std::vector<double> &m = b.mask[(std::size_t)r];
        const std::vector<double> &t = b.tgt[(std::size_t)r];
        std::vector<double> h, z;
        net.forwardRow(x, h, z);
        std::vector<double> pi;
        maskedSoftmaxRef(z, m, pi);
        double sumT = 0.0;
        for (int k = 0; k < kAct; ++k) { sumT += t[(std::size_t)k]; }
        if (unitMass) { sumT = 1.0; }   /* 旧口径: dz = π − t */
        /* dz */
        std::vector<double> dz((std::size_t)kAct, 0.0);
        for (int k = 0; k < kAct; ++k) {
            if (m[(std::size_t)k] <= 0.5) { continue; }
            dz[(std::size_t)k] = invB * (pi[(std::size_t)k] * sumT - t[(std::size_t)k]);
        }
        /* dW2 / db2 */
        std::vector<double> dh((std::size_t)kHidden, 0.0);
        for (int j = 0; j < kAct; ++j) {
            const double dj = dz[(std::size_t)j];
            g.b2[(std::size_t)j] += dj;
            for (int i = 0; i < kHidden; ++i) {
                g.W2[(std::size_t)(j * kHidden + i)] += dj * h[(std::size_t)i];
                dh[(std::size_t)i] += dj * net.W2[(std::size_t)(j * kHidden + i)];
            }
        }
        /* tanh' = 1 − h²; dW1 / db1 */
        for (int i = 0; i < kHidden; ++i) {
            const double dpre = dh[(std::size_t)i] * (1.0 - h[(std::size_t)i] * h[(std::size_t)i]);
            g.b1[(std::size_t)i] += dpre;
            for (int k = 0; k < kIn; ++k) {
                g.W1[(std::size_t)(i * kIn + k)] += dpre * x[(std::size_t)k];
            }
        }
    }
    return g.flat();
}

/* ============================================================================
 *  BC 的构造函数 (所有闸门共用一个配置)
 * ============================================================================ */
static Bc::Config makeConfig()
{
    Bc::Config cfg;
    cfg.inDim = kIn;
    cfg.actionDim = kAct;
    cfg.hidden = kHidden;
    cfg.act = RL::layers::ActKind::Tanh;
    cfg.bias = true;
    cfg.seed = kSeed;
    return cfg;
}

static std::unique_ptr<RL::optim::iOptimizer> makeAdam(float lr)
{
    std::unique_ptr<RL::optim::iOptimizer> o(new RL::optim::Adam(lr));
    o->setGradClipMode(RL::optim::GradClipMode::None);   /* 闸门要的是**裁剪前**的梯度 */
    return o;
}

/*
 *  造一个批: 3 行, 覆盖三种目标形态
 *    row 0: 软目标 Σt = 1 (两项)
 *    row 1: 单点目标 (action), Σt = 1
 *    row 2: 稀疏目标 Σt < 1 (两项, 和 0.8) —— 旧实现 π−t 在这里会错, 见 alg/bc.h 差异 1
 *  掩码: row0 有非法列, row1 有非法列, row2 全合法
 */
struct BatchSpec
{
    std::vector<std::vector<int>> legal;
    std::vector<std::vector<int>> tgtIdx;
    std::vector<std::vector<float>> tgtProb;
    std::vector<int> action;
};

static BatchSpec makeSpec()
{
    BatchSpec s;
    s.legal = {{0, 1, 2, 4}, {1, 3, 5}, {0, 1, 2, 3, 4, 5}};
    s.tgtIdx = {{1, 2}, {}, {0, 4}};
    s.tgtProb = {{0.6f, 0.4f}, {}, {0.25f, 0.55f}};
    s.action = {1, 3, 0};
    return s;
}

static void fillBatch(Batch &batch, const BatchSpec &spec, unsigned seed)
{
    for (std::size_t r = 0; r < spec.legal.size(); ++r) {
        Tensor x(Shape{kIn});
        fillDeterministic(x, seed + (unsigned)r * 0x9E37u, -1.0f, 1.0f);
        Sample s;
        s.setState(x);
        s.setLegalIndices(spec.legal[r], kAct);
        s.setTargetAction(spec.action[r]);
        if (!spec.tgtIdx[r].empty()) { s.setTargetSparse(spec.tgtIdx[r], spec.tgtProb[r]); }
        s.logp = -0.5f - (float)r;
        s.value = 0.1f * (float)r;
        s.reward = 0.25f;
        s.nextValue = 0.5f;
        s.done = (r + 1 == spec.legal.size());
        if (batch.add(s) < 0) { std::printf("    [警告] 第 %zu 条样本被拒收\n", r); }
    }
}

/* 从 Batch 读出 double 参考通道的数据 (掩码/目标都按摊开后的稠密值) */
static RefBatch readRefBatch(const Batch &batch)
{
    RefBatch rb;
    const Tensor st = batch.states();
    const Tensor mk = batch.masks();
    const Tensor tg = batch.targets();
    const int rows = (int)batch.size();
    for (int r = 0; r < rows; ++r) {
        std::vector<double> x((std::size_t)kIn), m((std::size_t)kAct), t((std::size_t)kAct);
        for (int k = 0; k < kIn; ++k) { x[(std::size_t)k] = (double)st.at(r, k); }
        for (int a = 0; a < kAct; ++a) {
            m[(std::size_t)a] = (double)mk.at(r, a);
            t[(std::size_t)a] = (double)tg.at(r, a);
        }
        rb.x.push_back(x);
        rb.mask.push_back(m);
        rb.tgt.push_back(t);
    }
    return rb;
}

/* ============================================================================
 *  [A] 损失/梯度的中心差分闸门 (double 域)
 * ============================================================================ */
static void testLossAndGradByFD()
{
    std::printf("\n[A] 损失/梯度的中心差分闸门 (double 参考值函数, eps=1e-6)\n");
    Bc bc(makeConfig(), makeAdam(1e-2f));
    const BatchSpec spec = makeSpec();
    fillBatch(bc.batch(), spec, 0x100u);

    std::printf("    批: size=%lld (targets 摊开 Σt 逐行: ", (long long)bc.batch().size());
    {
        const Tensor tg = bc.batch().targets();
        for (int64_t r = 0; r < bc.batch().size(); ++r) {
            double s = 0.0;
            for (int a = 0; a < kAct; ++a) { s += (double)tg.at((int)r, a); }
            std::printf("%.2f%s", s, (r + 1 == bc.batch().size()) ? ")\n" : " ");
        }
    }
    CHECK(bc.batch().size() == (int64_t)spec.legal.size());

    /* 参考通道的初值 = 待测实现的初值 (逐位相同) */
    const std::vector<double> flat0 = paramFlat(bc.params());
    RefNet net;
    CHECK((int64_t)flat0.size() == (int64_t)net.flatSize());
    net.setFlat(flat0);
    const RefBatch rb = readRefBatch(bc.batch());

    /* 参考损失 (在 update **之前**算: update 会走一步优化器改权重) */
    const double refL = refLoss(net, rb);
    const UpdateStats st = bc.update();

    /* 1. 损失的独立参考 */
    compareValue("[A1] 批平均 CE (Bc 读数 vs double 参考)", (double)st.loss, refL, 1e-5);

    /* 2. 中心差分: 参考值函数 = refLoss(权重), 差分在 **double 域** 做 */
    std::vector<double> base = flat0;
    const std::vector<double> fd =
        centralDiffRef([&](const std::vector<double> &w) {
                           RefNet n2;
                           n2.setFlat(w);
                           return refLoss(n2, rb);
                       },
                       base, 1e-6);

    /* 3. 参考解析梯度 vs 差分 (确认参考通道自己没错; 规则 4 的"参考必须是独立路径") */
    const std::vector<double> refG = refGrad(net, rb);
    compareGradVec("[A2] double 参考的解析梯度 vs 中心差分", refG, fd, 1e-5);

    /* 4. 待测实现的梯度 (update 前快照, 裁剪前) vs 差分 */
    const std::vector<double> implG = snapshotFlat(bc);
    std::printf("    参数布局: W1(%d×%d) | b1(%d) | W2(%d×%d) | b2(%d), 共 %zu 个元素\n", kHidden,
                kIn, kHidden, kAct, kHidden, kAct, implG.size());
    compareGradVec("[A3] Bc 的解析梯度 vs 中心差分", implG, fd, 1e-3);
    compareGradVec("[A4] Bc 的解析梯度 vs double 参考梯度", implG, refG, 1e-4);

    /* 4b. 区分力自检: 旧口径 dz = π − t（强行 Σt = 1）在这条闸门下必须**被否决**。
           批里第 2 行的稀疏目标 Σt = 0.8 ⇒ 两种口径的差 = 0.2·π/B, 不可能是噪声。 */
    {
        const std::vector<double> legacyG = refGrad(net, rb, true);
        double worst = 0.0;
        int64_t worstIdx = -1;
        for (std::size_t i = 0; i < implG.size(); ++i) {
            const double d = std::fabs(implG[i] - legacyG[i]);
            if (worstIdx < 0 || d > worst) {
                worst = d;
                worstIdx = (int64_t)i;
            }
        }
        std::printf("    [A5] 区分力: 旧口径(π−t)与实现的 max|Δ| = %.3e (最坏点 i=%lld: "
                    "实现 %.9g vs 旧口径 %.9g), 判据 > 1e-02\n",
                    worst, (long long)worstIdx, implG[(std::size_t)worstIdx],
                    legacyG[(std::size_t)worstIdx]);
        CHECK(worst > 1e-2);   /* 闸门必须能区分两种口径, 否则它是假绿 */
    }

    /* 5. 掩码语义: 非法列的梯度必须**逐位**为 0 (不是"很小")。
          走"镜像"检查: 把非法列的目标权重写得很大, 梯度不应变化。 */
    {
        Batch b2(kIn, kAct);
        BatchSpec spec2 = spec;
        /* 目标里塞两个非法下标 (row0 的 3/5 都不在 {0,1,2,4} 里) —— 它们必须被丢掉 */
        spec2.tgtIdx[0] = {1, 3, 5};
        spec2.tgtProb[0] = {0.6f, 0.2f, 0.2f};
        fillBatch(b2, spec2, 0x100u);
        const Tensor tg = b2.targets();
        const Tensor mk = b2.masks();
        /* 目标概率表是 {1:0.6, 3:0.2, 5:0.2}; row0 的合法集是 {0,1,2,4}
           ⇒ 只剩列 1 的 0.6 落进掩码, 列 2 没有目标 (它不是目标项) */
        CHECK(std::fabs((double)tg.at(0, 3)) == 0.0);   /* 掩码外: 目标被丢掉 */
        CHECK(std::fabs((double)tg.at(0, 5)) == 0.0);
        CHECK(std::fabs((double)tg.at(0, 1) - 0.6) < 1e-6);
        CHECK(std::fabs((double)tg.at(0, 2)) == 0.0);
        CHECK((double)mk.at(0, 3) == 0.0 && (double)mk.at(0, 1) == 1.0);
        std::printf("    掩码外目标被丢弃: row0 目标列 3/5 -> %.1f/%.1f (期望 0/0), 合法列 1/2 -> "
                    "%.2f/%.2f (期望 0.60/0.00)\n",
                    (double)tg.at(0, 3), (double)tg.at(0, 5), (double)tg.at(0, 1),
                    (double)tg.at(0, 2));
    }

    /* 6. 梯度在掩码外的列上严格 0: 用 dlogits 的口径直接验 (π·Σt − t, 掩码外精确 0) */
    {
        const RL::loss::SoftmaxCrossEntropy sce;
        Tensor z(Shape{1, kAct});
        fillDeterministic(z, 0x77u, -1.0f, 1.0f);
        Tensor mask(Shape{1, kAct});
        mask.fill(0.0f);
        mask.at(0, 0) = 1.0f;
        mask.at(0, 2) = 1.0f;
        Tensor t(Shape{1, kAct});
        t.fill(0.0f);
        t.at(0, 2) = 1.0f;
        const Tensor dz = sce.grad(z, t, &mask);
        bool exactZero = true;
        for (int a = 0; a < kAct; ++a) {
            if (mask.at(0, a) > 0.5f) { continue; }
            std::uint32_t bits = 0;
            const float v = dz.at(0, a);
            std::memcpy(&bits, &v, sizeof(bits));
            if (bits != 0u) { exactZero = false; }
        }
        std::printf("    掩码外 logit 梯度逐位为 0: %d\n", (int)exactZero);
        CHECK(exactZero);
    }
}

/* ============================================================================
 *  [B] act() 的 golden 序列 (同 seed ⇒ 逐位相同)
 * ============================================================================ */
struct ActRec
{
    std::vector<int> action;
    std::vector<float> logp;
};

static ActRec runAct(Bc &bc, unsigned rngSeed, int steps)
{
    ActRec rec;
    RL::alg::Rng rng(rngSeed);
    for (int i = 0; i < steps; ++i) {
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x200u + (unsigned)i * 7u, -1.0f, 1.0f);
        RL::facilities::MaskBits legal(kAct);
        for (int a = 0; a < kAct; ++a) {
            if (((i * 3 + a * 5) % 4) != 0) { legal.set(a, true); }   /* 每步留 3~5 个合法 */
        }
        const RL::alg::ActOut out = bc.act(x, &legal, rng);
        rec.action.push_back(out.action);
        rec.logp.push_back(out.logp);
    }
    return rec;
}

static bool sameRec(const ActRec &a, const ActRec &b)
{
    if (a.action.size() != b.action.size()) { return false; }
    for (std::size_t i = 0; i < a.action.size(); ++i) {
        if (a.action[i] != b.action[i]) { return false; }
        std::uint32_t x = 0, y = 0;
        std::memcpy(&x, &a.logp[i], sizeof(x));
        std::memcpy(&y, &b.logp[i], sizeof(y));
        if (x != y) { return false; }
    }
    return true;
}

static void testActGolden()
{
    std::printf("\n[B] act() 的固定 seed golden 序列 (同 seed 两次逐位相同)\n");
    const int steps = 24;

    Bc a(makeConfig(), makeAdam(1e-2f));
    Bc b(makeConfig(), makeAdam(1e-2f));   /* 同种子的另一个对象: 权重逐位相同 */
    const ActRec r1 = runAct(a, 0xABCDEFu, steps);
    const ActRec r2 = runAct(a, 0xABCDEFu, steps);   /* 同一个对象第二次 */
    const ActRec r3 = runAct(b, 0xABCDEFu, steps);   /* 另一个对象 */
    const ActRec r4 = runAct(a, 0x123456u, steps);   /* 不同 seed: 应当不同 */

    bool allLegal = true;
    for (int i = 0; i < steps; ++i) {
        const int act = r1.action[(std::size_t)i];
        if (act < 0 || act >= kAct) { allLegal = false; continue; }
        if (((i * 3 + act * 5) % 4) == 0) { allLegal = false; }
    }
    std::printf("    golden (前 12 步动作): ");
    for (int i = 0; i < steps && i < 12; ++i) { std::printf("%d ", r1.action[(std::size_t)i]); }
    std::printf("\n    golden (前 12 步 logp): ");
    for (int i = 0; i < steps && i < 12; ++i) { std::printf("%.6f ", (double)r1.logp[(std::size_t)i]); }
    std::printf("\n");
    std::printf("    同对象两次逐位相同=%d, 同种子另一对象逐位相同=%d, 换 seed 后序列不同=%d, "
                "动作全在合法集内=%d\n",
                (int)sameRec(r1, r2), (int)sameRec(r1, r3), (int)!sameRec(r1, r4), (int)allLegal);
    CHECK(sameRec(r1, r2));
    CHECK(sameRec(r1, r3));
    CHECK(!sameRec(r1, r4));
    CHECK(allLegal);

    /* 无掩码路径 (legal = nullptr): 也必须在固定 seed 下逐位可复现 */
    {
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x321u, -1.0f, 1.0f);
        RL::alg::Rng g1(0x99u), g2(0x99u);
        const RL::alg::ActOut o1 = a.act(x, nullptr, g1);
        const RL::alg::ActOut o2 = a.act(x, nullptr, g2);
        bool same = (o1.action == o2.action);
        std::uint32_t p = 0, q = 0;
        std::memcpy(&p, &o1.logp, sizeof(p));
        std::memcpy(&q, &o2.logp, sizeof(q));
        same = same && (p == q);
        std::printf("    无掩码路径: action=%d, logp=%.6f, 同 seed 两次逐位相同=%d\n", o1.action,
                    (double)o1.logp, (int)same);
        CHECK(same);
        CHECK(o1.action >= 0 && o1.action < kAct);
        CHECK(o1.value == 0.0f);   /* 没有价值头 */
    }

    /* 非法列永远选不到: 只开一列时, 动作必须恒等于它 */
    {
        RL::facilities::MaskBits only(kAct);
        only.set(4, true);
        RL::alg::Rng rng(0x5u);
        bool always4 = true;
        for (int i = 0; i < 8; ++i) {
            Tensor x(Shape{kIn});
            fillDeterministic(x, 0x400u + (unsigned)i, -2.0f, 2.0f);
            const RL::alg::ActOut o = a.act(x, &only, rng);
            if (o.action != 4) { always4 = false; }
        }
        std::printf("    掩码只开第 4 列: 8 次决策全部选中它 = %d\n", (int)always4);
        CHECK(always4);
    }
}

/* ============================================================================
 *  [C] paramCount 与手工装配逐项相等
 * ============================================================================ */
static void testParamCount()
{
    std::printf("\n[C] paramCount 与手工装配逐项相等 (逐张量 + 元素数 + 权重逐位)\n");
    Bc bc(makeConfig(), makeAdam(1e-2f));

    /* 手工装配: 同一个种子方案 (第 0 层 seed, 第 2 层 seed+1) —— 与 bc.h 的 buildNet 同契约 */
    RL::layers::Sequential manual;
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        new RL::layers::Linear(kIn, kHidden, true, kSeed)));
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        RL::layers::makeActivation(RL::layers::ActKind::Tanh)));
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        new RL::layers::Linear(kHidden, kAct, true, kSeed + 1u)));

    const int64_t manualCount = (int64_t)(kHidden * kIn + kHidden) + (int64_t)(kAct * kHidden + kAct);
    std::printf("    Bc.paramCount=%lld, 手工装配=%lld, 手写公式=%lld\n",
                (long long)bc.paramCount(), (long long)manual.paramCount(),
                (long long)manualCount);
    CHECK(bc.paramCount() == manual.paramCount());
    CHECK(bc.paramCount() == manualCount);

    std::vector<Tensor *> bp = bc.params();
    std::vector<Tensor *> mp = manual.params();
    std::printf("    参数张量个数: Bc=%zu, 手工=%zu (期望 4: W1,b1,W2,b2)\n", bp.size(), mp.size());
    CHECK(bp.size() == 4);
    CHECK(bp.size() == mp.size());

    const char *names[4] = {"W1", "b1", "W2", "b2"};
    const int expect[4] = {kHidden * kIn, kHidden, kAct * kHidden, kAct};
    bool sameShape = true, sameValues = true;
    int64_t sum = 0;
    for (std::size_t i = 0; i < bp.size() && i < mp.size(); ++i) {
        std::printf("      [%zu] %s: Bc=%lld 元素, 手工=%lld 元素, 期望=%d\n", i,
                    i < 4 ? names[i] : "?", (long long)bp[i]->numel(),
                    (long long)mp[i]->numel(), i < 4 ? expect[i] : -1);
        if (bp[i]->numel() != mp[i]->numel()) { sameShape = false; }
        if (i < 4 && bp[i]->numel() != (int64_t)expect[i]) { sameShape = false; }
        if (!bitwiseSame(*bp[i], *mp[i])) { sameValues = false; }
        sum += bp[i]->numel();
    }
    std::printf("    元素数之和=%lld (手写公式 %lld), 形状逐项相同=%d, 权重逐位相同=%d\n",
                (long long)sum, (long long)manualCount, (int)sameShape, (int)sameValues);
    CHECK(sameShape);
    CHECK(sameValues);
    CHECK(sum == manualCount);

    /* grads() 与 params() 同序同长 (优化器按参数下标存状态) */
    CHECK(bc.grads().size() == bp.size());
    bool gradAligned = true;
    for (std::size_t i = 0; i < bp.size(); ++i) {
        if (bc.grads()[i]->numel() != bp[i]->numel()) { gradAligned = false; }
    }
    CHECK(gradAligned);

    /* hidden = 0 的退化配置: 单个 Linear */
    Bc::Config flat = makeConfig();
    flat.hidden = 0;
    Bc bcFlat(flat, makeAdam(1e-2f));
    std::printf("    hidden=0: paramCount=%lld (期望 %d), 张量数=%zu\n",
                (long long)bcFlat.paramCount(), kIn * kAct + kAct, bcFlat.params().size());
    CHECK(bcFlat.paramCount() == (int64_t)(kIn * kAct + kAct));
    CHECK(bcFlat.params().size() == 2);
}

/* ============================================================================
 *  [D] update() 返回的 UpdateStats 五字段与独立参考一致
 * ============================================================================ */
static void testUpdateStats()
{
    std::printf("\n[D] update() 的 UpdateStats 各字段 vs 独立参考\n");
    Bc bc(makeConfig(), makeAdam(1e-2f));
    fillBatch(bc.batch(), makeSpec(), 0x100u);

    const std::vector<double> flat0 = paramFlat(bc.params());
    RefNet net;
    net.setFlat(flat0);
    const RefBatch rb = readRefBatch(bc.batch());
    const double refL = refLoss(net, rb);
    const double refH = refMeanEntropy(net, rb);
    const std::vector<double> refG = refGrad(net, rb);
    double acc = 0.0;
    for (std::size_t i = 0; i < refG.size(); ++i) { acc += refG[i] * refG[i]; }
    const double refNorm = std::sqrt(acc);

    const UpdateStats st = bc.update();
    std::printf("    loss=%.9g policyLoss=%.9g valueLoss=%.9g entropy=%.9g gradNorm=%.9g\n",
                (double)st.loss, (double)st.policyLoss, (double)st.valueLoss, (double)st.entropy,
                (double)st.gradNorm);
    compareValue("[D1] loss", (double)st.loss, refL, 1e-5);
    compareValue("[D2] policyLoss (= loss: BC 只有策略项)", (double)st.policyLoss, (double)st.loss,
                 1e-6);
    std::printf("    [D3] valueLoss = %.9g (期望精确 0: 没有价值目标)\n", (double)st.valueLoss);
    CHECK(st.valueLoss == 0.0f);
    compareValue("[D4] entropy (批平均, nats)", (double)st.entropy, refH, 1e-5);
    compareValue("[D5] gradNorm (裁剪前全局 L2)", (double)st.gradNorm, refNorm, 1e-4);

    /* 与返回值同源: lastStats() 必须逐位相同 */
    const UpdateStats back = bc.lastStats();
    bool sameStats = std::memcmp(&back, &st, sizeof(st)) == 0;
    std::printf("    lastStats() 与返回值逐位相同=%d\n", (int)sameStats);
    CHECK(sameStats);

    /* update 之后: 参数真的被改了, 梯度按 optim 的默认口径被清零 */
    const std::vector<double> flat1 = paramFlat(bc.params());
    int moved = 0;
    for (std::size_t i = 0; i < flat0.size(); ++i) {
        if (flat0[i] != flat1[i]) { ++moved; }
    }
    bool gradsZero = true;
    for (const Tensor *g : bc.grads()) {
        for (int64_t i = 0; i < g->numel(); ++i) {
            if (g->data()[i] != 0.0f) { gradsZero = false; }
        }
    }
    std::printf("    优化器步进: %d/%zu 个参数元素改变; 梯度已清零=%d\n", moved, flat0.size(),
                (int)gradsZero);
    CHECK(moved > 0);
    CHECK(gradsZero);

    /* 一个批多轮: 损失应当单调下降 (端到端 sanity, 不是精度闸门) */
    double prev = (double)st.loss;
    bool monotone = true;
    for (int e = 0; e < 20; ++e) {
        const double cur = (double)bc.update().loss;
        if (!(cur <= prev)) { monotone = false; }
        prev = cur;
    }
    std::printf("    同一批 20 轮: 损失 %.6f -> %.6f (单调不增=%d)\n", (double)st.loss, prev,
                (int)monotone);
    CHECK(prev < (double)st.loss);
}

/* ============================================================================
 *  [E] 样本深拷贝闸门
 * ============================================================================ */
static void testDeepCopy()
{
    std::printf("\n[E] 样本深拷贝闸门 (存进批之后再改原张量, 批里的值必须不变)\n");
    Batch batch(kIn, kAct);

    Tensor x(Shape{kIn});
    fillDeterministic(x, 0xE1u, -1.0f, 1.0f);
    const std::vector<double> x0 = toVec(x);

    Sample s;
    s.setState(x);
    s.setLegalIndices(std::vector<int>{0, 2, 5}, kAct);
    s.setTargetSparse(std::vector<int>{2}, std::vector<float>{1.0f});
    s.action = 2;
    CHECK(batch.add(s) == 0);
    CHECK(batch.size() == 1);

    /* ① 改**原张量**: 样本与批都不受影响 */
    x.fill(999.0f);
    bool sampleKept = true;
    for (int i = 0; i < kIn; ++i) {
        if ((double)s.state.data()[i] != x0[(std::size_t)i]) { sampleKept = false; }
    }
    bool batchKept = true;
    const Tensor st0 = batch.states();
    for (int i = 0; i < kIn; ++i) {
        if ((double)st0.at(0, i) != x0[(std::size_t)i]) { batchKept = false; }
    }
    std::printf("    ① 改原张量(x.fill 999): 样本不变=%d, 批不变=%d\n", (int)sampleKept,
                (int)batchKept);
    CHECK(sampleKept);
    CHECK(batchKept);

    /* ② 改**样本自己的张量** (批里已有它的拷贝): 批不受影响 */
    s.state.data()[0] = -777.0f;
    s.legal.reset(kAct);                 /* 掩码也清空 */
    s.targetProb[0] = 0.125f;
    bool batchKept2 = true;
    for (int i = 0; i < kIn; ++i) {
        if ((double)batch.states().at(0, i) != x0[(std::size_t)i]) { batchKept2 = false; }
    }
    bool maskKept = ((double)batch.masks().at(0, 0) == 1.0) && ((double)batch.masks().at(0, 2) == 1.0) &&
                    ((double)batch.masks().at(0, 1) == 0.0);
    bool tgtKept = ((double)batch.targets().at(0, 2) == 1.0);
    std::printf("    ② 改样本自身(状态/掩码/目标): 批的状态不变=%d, 掩码不变=%d, 目标不变=%d\n",
                (int)batchKept2, (int)maskKept, (int)tgtKept);
    CHECK(batchKept2);
    CHECK(maskKept);
    CHECK(tgtKept);

    /* ③ 样本的**拷贝构造/拷贝赋值**也必须深拷贝 (否则两个样本共用一块缓冲) */
    Tensor y(Shape{kIn});
    fillDeterministic(y, 0xE2u, -1.0f, 1.0f);
    const std::vector<double> y0 = toVec(y);
    Sample a;
    a.setState(y);
    a.setTargetSparse(std::vector<int>{0, 1}, std::vector<float>{0.3f, 0.7f});
    a.action = 1;
    Sample b(a);                    /* 拷贝构造 */
    Sample c;
    c = a;                          /* 拷贝赋值 */
    b.state.data()[0] = 1234.0f;
    b.targetProb[0] = 0.875f;
    c.state.data()[1] = -4321.0f;
    bool aKept = ((double)a.state.data()[0] == y0[0]) && ((double)a.state.data()[1] == y0[1]);
    bool probKept = (a.targetProb[0] == 0.3f);
    bool noShare = !a.state.sharesStorageWith(b.state) && !a.state.sharesStorageWith(c.state);
    std::printf("    ③ 拷贝构造/赋值: 原样本不变=%d, 目标不变=%d, 不共享 storage=%d\n", (int)aKept,
                (int)probKept, (int)noShare);
    CHECK(aKept);
    CHECK(probKept);
    CHECK(noShare);

    /* ④ 改 Batch 内部缓冲不能反过来影响样本 (方向无关, 两边都得是拷贝) */
    Tensor w(Shape{kIn});
    fillDeterministic(w, 0xE3u, -1.0f, 1.0f);
    const std::vector<double> w0 = toVec(w);
    Sample d;
    d.setState(w);
    d.setTargetAction(3);
    Batch b2(kIn, kAct);
    CHECK(b2.add(d) == 0);
    CHECK(!b2.states().sharesStorageWith(d.state));
    b2.states().data()[0] = 4242.0f;   /* 直接写批的视图 */
    bool dKept = ((double)d.state.data()[0] == w0[0]);
    std::printf("    ④ 改批的视图: 样本不变=%d\n", (int)dKept);
    CHECK(dKept);

    /* ⑤ 轨迹级: 同一条缓冲喂 4 条样本, 批里必须是 4 份不同的快照 (v1 的静默错) */
    Batch b3(kIn, kAct);
    Tensor shared(Shape{kIn});
    for (int r = 0; r < 4; ++r) {
        fillDeterministic(shared, 0x900u + (unsigned)r, -1.0f, 1.0f);
        Sample t;
        t.setState(shared);
        t.setTargetAction(r % kAct);
        CHECK(b3.add(t) >= 0);
    }
    bool rowsDiffer = true;
    for (int r = 0; r < 4; ++r) {
        if (std::fabs((double)b3.states().at(r, 0) - (double)b3.states().at(0, 0)) < 1e-6 &&
            r > 0) {
            rowsDiffer = false;
        }
    }
    std::printf("    ⑤ 同一条缓冲喂 4 条样本: 4 行互不相同=%d (第 0 列:", (int)rowsDiffer);
    for (int r = 0; r < 4; ++r) { std::printf(" %.4f", (double)b3.states().at(r, 0)); }
    std::printf(")\n");
    CHECK(rowsDiffer);
}

/* ============================================================================
 *  [F] 反例闸门: src/alg/*.h 里不许出现游戏维度常量
 * ============================================================================ */
static std::string sourcePath(const char *relative)
{
    std::string f(__FILE__);
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (f[i] == '\\') { f[i] = '/'; }
    }
    const std::string needle = "/test/";
    const std::size_t pos = f.rfind(needle);
    if (pos == std::string::npos) { return std::string(relative); }
    return f.substr(0, pos + 1) + relative;
}

static bool isIdentChar(char c)
{
    return std::isalnum((unsigned char)c) != 0 || c == '_';
}

/* 扫一个文件里的"独立十进制整数", 命中禁用清单就打印行号与原文 (quiet=true 只计数) */
static int scanForBanned(const std::string &path, const std::vector<std::string> &banned,
                         bool quiet = false)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if (!in) {
        std::printf("    [反例闸门] 打不开源文件: %s\n", path.c_str());
        ++g_fail;
        return -1;
    }
    std::string line;
    int lineNo = 0;
    int hits = 0;
    while (std::getline(in, line)) {
        ++lineNo;
        for (std::size_t b = 0; b < banned.size(); ++b) {
            const std::string &tok = banned[b];
            std::size_t pos = line.find(tok);
            while (pos != std::string::npos) {
                const bool before = (pos == 0) || (!isIdentChar(line[pos - 1]) && line[pos - 1] != '.');
                const std::size_t end = pos + tok.size();
                const bool after = (end >= line.size()) || (!isIdentChar(line[end]) && line[end] != '.');
                if (before && after) {
                    ++hits;
                    if (!quiet) {
                        std::printf("    [反例闸门] %s:%d 出现禁用常量 %s: %s\n", path.c_str(),
                                    lineNo, tok.c_str(), line.c_str());
                    }
                }
                pos = line.find(tok, end);
            }
        }
    }
    return hits;
}

static void testNoGameConstants()
{
    std::printf("\n[F] 反例闸门: 算法层（src/alg + test/fixtures/alg）里不含游戏维度常量\n");
    const std::vector<std::string> banned{"4096", "1280", "64", "8100"};
    /*
     *  [C12 执行后] 零生产消费者的算法类（i_algorithm / sample / batch / bc / dqn /
     *  double_dqn / td）已从 `src/alg` 搬到 `test/fixtures/alg` —— 它们现在是"契约样本"
     *  而不是框架能力（用户口径"RL 算法留在游戏"）。闸门因此要**同时扫两个目录**：
     *    * `src/alg`        —— 只剩 selfplay（例外清单，命中打出来但不判死）；
     *    * `test/fixtures/alg` —— 七个样本，命中必须为 0。
     *  "扫了个空目录也算绿"的假绿风险仍在，所以 fixtures 的文件数下限照旧断言 ≥4。
     */
    const std::vector<std::string> dirs{sourcePath("src/alg"), sourcePath("test/fixtures/alg")};
    std::printf("    待扫目录: %s | %s\n", dirs[0].c_str(), dirs[1].c_str());
    std::printf("    禁用清单: 4096 / 1280 / 64 / 8100 (独立十进制整数)\n");

    /*
     *  例外清单: `selfplay.h` 是 **A1 之前**就在 alg/ 里的文件（自对弈训练循环），
     *  它的 `64` 是"模拟次数/批大小的默认配置"，4096/8100 只出现在注释里的游戏侧
     *  说明 —— 都不是"算法层硬编码动作维度"。本轮不动它（不删不改既有文件），
     *  但**必须把命中打出来**：读数里看得见，才不会变成"闸门悄悄放行"。
     *  fixtures 里的七个样本 **命中必须为 0**。
     */
    const std::vector<std::string> preA1{"selfplay.h"};

    std::vector<std::string> files;
    try {
        for (const std::string &dir : dirs) {
            for (const auto &entry : std::filesystem::directory_iterator(dir)) {
                if (!entry.is_regular_file()) { continue; }
                const std::string ext = entry.path().extension().string();
                if (ext == ".h") { files.push_back(entry.path().string()); }
            }
        }
    } catch (const std::exception &e) {
        std::printf("    [反例闸门] 列目录失败: %s\n", e.what());
        ++g_fail;
        return;
    }

    int a1Hits = 0;
    int preA1Hits = 0;
    std::size_t a1Files = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const std::string base = std::filesystem::path(files[i]).filename().string();
        bool isPreA1 = false;
        for (std::size_t k = 0; k < preA1.size(); ++k) {
            if (base == preA1[k]) { isPreA1 = true; }
        }
        std::printf("      - %s%s\n", files[i].c_str(), isPreA1 ? "  [A1 之前的既有文件]" : "");
        const int hits = scanForBanned(files[i], banned);
        if (isPreA1) {
            preA1Hits += hits;
        } else {
            ++a1Files;
            a1Hits += hits;
        }
    }

    /* 七个样本必须在扫描范围内（否则"扫了个空目录"也算绿） */
    std::printf("    样本文件数=%zu (期望 >=4), 样本命中数=%d (必须 0); 既有文件命中数=%d (已登记, 见上文)\n",
                a1Files, a1Hits, preA1Hits);
    CHECK(a1Files >= 4);
    CHECK(a1Hits == 0);

    /* 反例闸门自身要能抓到东西 (否则"扫了但永远 0"就是假绿) */
    if (!files.empty()) {
        const int selfHits = scanForBanned(files[0],
                                           std::vector<std::string>{"include", "namespace"}, true);
        std::printf("    自检(应 >0): 用必然出现的词扫 %s -> 命中 %d\n", files[0].c_str(), selfHits);
        CHECK(selfHits > 0);
    }
    /* 自检 2: 用禁用清单扫一个**已知含有**该常量的文件, 必须命中 (证明清单真的会命中) */
    {
        const std::string self = sourcePath("test/test_rlcore_bc.cpp");
        const int probe = scanForBanned(self, std::vector<std::string>{"8100"}, true);
        std::printf("    自检 2(应 >0): 用 8100 扫本文件(禁用清单里就有它) -> 命中 %d\n", probe);
        CHECK(probe > 0);
    }
}

/* ============================================================================
 *  [G] 响亮失败
 * ============================================================================ */
static void testErrors()
{
    std::printf("\n[G] 响亮失败 (空批 / 维度不符 / 掩码宽不符 / 目标落空)\n");
    Bc::Config bad = makeConfig();
    bad.inDim = 0;
    CHECK_THROWS(Bc(bad, makeAdam(1e-2f)), std::invalid_argument);

    Bc::Config bad2 = makeConfig();
    bad2.hidden = -1;
    CHECK_THROWS(Bc(bad2, makeAdam(1e-2f)), std::invalid_argument);

    Bc bc(makeConfig(), makeAdam(1e-2f));
    CHECK_THROWS(Bc(makeConfig(), nullptr), std::invalid_argument);
    CHECK_THROWS(bc.update(), std::logic_error);        /* 空批 */

    /* 状态维度不符: 抛 */
    {
        Tensor x(Shape{kIn + 1});
        fillDeterministic(x, 0x1u, 0.0f, 1.0f);
        RL::alg::Rng rng(1u);
        CHECK_THROWS(bc.act(x, nullptr, rng), std::invalid_argument);
        Sample s;
        s.setState(x);
        s.setTargetAction(0);
        CHECK_THROWS(bc.batch().add(s), std::invalid_argument);
    }

    /* 掩码宽度不符: 抛 */
    {
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x2u, 0.0f, 1.0f);
        RL::facilities::MaskBits wrong(kAct + 2);
        wrong.set(0, true);
        RL::alg::Rng rng(1u);
        CHECK_THROWS(bc.act(x, &wrong, rng), std::invalid_argument);
        Sample s;
        s.setState(x);
        s.setLegalIndices(std::vector<int>{0}, kAct + 2);
        s.setTargetAction(0);
        CHECK_THROWS(bc.batch().add(s), std::invalid_argument);
    }

    /* 目标落空: 拒收 (返回 -1 并计数), 不静默推权重 */
    {
        Batch b(kIn, kAct);
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x3u, 0.0f, 1.0f);
        Sample s;
        s.setState(x);
        s.setLegalIndices(std::vector<int>{0, 1}, kAct);
        s.setTargetAction(5);           /* 第 5 个动作不合法 */
        const int64_t row = b.add(s);
        std::printf("    目标落空的样本: add() 返回 %lld (期望 -1), 批 size=%lld, rejected=%lld, "
                    "targetMiss=%lld, legalTotal=%lld\n",
                    (long long)row, (long long)b.size(), (long long)b.stats().rejected,
                    (long long)b.stats().targetMiss, (long long)b.stats().legalTotal);
        CHECK(row == -1);
        CHECK(b.size() == 0);
        CHECK(b.stats().rejected == 1);
        CHECK(b.stats().targetMiss == 1);
        CHECK(b.stats().legalTotal == 0);   /* 拒收的行不累计覆盖率 */

        /* 无状态 / 无目标 的样本同样拒收 */
        Sample empty;
        CHECK(b.add(empty) == -1);
        CHECK(b.stats().noState == 1);
        Sample noTgt;
        noTgt.setState(x);
        CHECK(b.add(noTgt) == -1);
        CHECK(b.stats().noTarget == 1);

        /* 没有掩码的样本按"全合法"进批 (并在 stats 里可见) */
        Batch b2(kIn, kAct);
        Sample maskless;
        maskless.setState(x);
        maskless.setTargetAction(3);
        CHECK(b2.add(maskless) == 0);
        std::printf("    无掩码样本: maskless=%lld, legalTotal=%lld (全合法)\n",
                    (long long)b2.stats().maskless, (long long)b2.stats().legalTotal);
        CHECK(b2.stats().maskless == 1);
        CHECK(b2.stats().legalTotal == kAct);
    }

    /* Batch 的维度自检 */
    CHECK_THROWS(Batch(0, kAct), std::invalid_argument);
    CHECK_THROWS(Batch(kIn, 0), std::invalid_argument);
    {
        Batch b(kIn, kAct);
        Sample s;
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x4u, 0.0f, 1.0f);
        s.setState(x);
        s.setTargetAction(0);
        CHECK(b.add(s) == 0);
        b.clear();
        CHECK(b.size() == 0);
        CHECK(b.stats().samples == 0);      /* 规则 6: 计数不跨批累计 */
        CHECK(b.states().numel() == 0);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::alg 算法契约 + 样本/批 + 行为克隆 [A1] ====\n");
    testLossAndGradByFD();
    testActGolden();
    testParamCount();
    testUpdateStats();
    testDeepCopy();
    testNoGameConstants();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
