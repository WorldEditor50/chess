/*
 * ============================================================================
 *  test_rlcore_dqn.cpp - A2: Dqn / DoubleDqn 的闸门
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §3 的 A2（四条验收）+
 *  `docs/tensor_v1_to_v2_semantic_breaks_2026_12.md` 第 1 条（TD 目标不许写进前向输出）
 *  + 反例闸门（规则 9: alg/ 里不许有游戏常量）。闸门编号与用户口径一一对应:
 *
 *    [A] **TD 目标**: 与"抄进测试的独立标量参考"逐项比（含 terminal / truncated /
 *        缺 s' 三种行），打印最坏点两侧值；另有逐位硬断言（终局严格 = r 等）。
 *    [B] **Polyak 语义**: τ=1 ⇒ 目标网络与在线网络逐位相同；τ=0 ⇒ 逐位不变；
 *        τ=0.5 ⇒ 与 0.5·(t+o) 逐位一致。
 *    [C] **Double DQN 差异**: 同一个批、同一组权重下 DQN 与 DoubleDqn 的 TD 目标
 *        **必须不同**（打印一条具体行），且 a* = **在线网络**的掩码 argmax
 *        （用 `linalg::maskedArgmaxTo` + 本文件的 double 标量参考各算一遍核对）。
 *    [D] **ε-greedy golden**: 固定 seed 的动作序列逐位相同；ε=0 恒为掩码 argmax；
 *        ε=1 的分布只覆盖合法列（几百步统计）；`logp` 口径的两个极端。
 *    [E] **FD 闸门**: 价值网络的参数梯度与中心差分（**double 域**）比，打印最坏点。
 *    [F] **深拷贝闸门**: 目标张量与网络前向输出互不串（并把 v1 那种写法当场复现，
 *        断言它的梯度**逐位为 0** —— 证明闸门有牙）。
 *    [G] **paramCount**: 在线网络 vs 手工装配逐项相等；`targetParams()` 同形同数。
 *    [H] **响亮失败**: 空批 / 维度不符 / 非法 γ / 非法 ε / 非法 τ / 非法 δ。
 *    [I] **反例闸门**: 只扫本轮新增的两个文件（`src/alg/dqn.h`、`src/alg/double_dqn.h`）
 *        不含游戏维度常量；既有 `selfplay.h` 的命中数**不新增**。
 *
 *  ----------------------------------------------------------------------------
 *  参考通道（规则 5: 必须写清"是谁的实现"）
 *  ----------------------------------------------------------------------------
 *  `RefNet` 是**本文件自带的 double 标量 MLP**（前向独立写一遍），它的权重由
 *  `params()` / `targetParams()` **读出来**（与待测实现逐位相同的初值）。待测实现是
 *  `alg::Dqn` / `alg::DoubleDqn`（float + layers::/loss::/optim::）。
 *  于是对拍能定位到"算法编排"这一层:
 *    * 权重、掩码、终止标志都是逐位同一份；
 *    * 差别只可能来自"编排写错了"（例如拿错掩码、拿 s 的掩码去限 s'、把 V(s')
 *      算成了在线网络的输出、把 TD 目标写进前向输出）。
 *
 *  激活固定 Tanh（参考实现里就是 std::tanh；本闸门要验的是编排，不是激活的精度）。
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
#include "fixtures/alg/double_dqn.h"
#include "fixtures/alg/dqn.h"
#include "fixtures/alg/i_algorithm.h"
#include "fixtures/alg/sample.h"
#include "data/tensor.h"
#include "linalg/select.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/sequential.h"
#include "loss/mse.h"
#include "optim/adam.h"
#include "optim/optimizer.h"

using RL::Shape;
using RL::Tensor;
using RL::alg::ActOut;
using RL::alg::Batch;
using RL::alg::Dqn;
using RL::alg::DoubleDqn;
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
static const int kIn = 4;        /* inDim   */
static const int kHidden = 3;    /* hidden  */
static const int kAct = 5;       /* actionDim */
static const unsigned kSeed = 0x37u;
static const float kGamma = 0.9f;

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

static std::vector<double> paramFlat(const std::vector<Tensor *> &ps)
{
    std::vector<double> out;
    for (const Tensor *p : ps) {
        const std::vector<double> v = toVec(*p);
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

static std::vector<double> snapshotFlat(const std::vector<Tensor> &snap)
{
    std::vector<double> out;
    for (const Tensor &t : snap) {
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

static bool bitwiseSameVec(const std::vector<double> &a, const std::vector<double> &b)
{
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) { return false; }
    }
    return true;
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
static double compareVec(const char *tag, const std::vector<double> &impl,
                         const std::vector<double> &ref, double tol)
{
    if (impl.size() != ref.size()) {
        std::printf("    [%s] 长度不同 (%zu vs %zu)\n", tag, impl.size(), ref.size());
        ++g_fail;
        return 1e30;
    }
    if (impl.empty()) {
        std::printf("    [%s] 空向量 (没东西可比 —— 不算通过)\n", tag);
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
    reportWorst(tag, worstIdx, impl[(std::size_t)worstIdx], ref[(std::size_t)worstIdx], worst,
                tol);
    CHECK(worst <= tol);
    return worst;
}

static void compareValue(const char *tag, double got, double ref, double tol)
{
    const double denom = (std::fabs(ref) > 1e-3) ? std::fabs(ref) : 1e-3;
    const double rel = std::fabs(got - ref) / denom;
    const double ratio = (std::fabs(ref) > 1e-30) ? (got / ref) : 0.0;
    std::printf("    [%s] 实现 %.9g vs 参考 %.9g (比值 %.9f), 相对误差 %.3e, 判据 %.1e\n", tag,
                got, ref, ratio, rel, tol);
    CHECK(rel <= tol);
}

/* 中心差分 (double 域): 对 base 的每个元素扰动, 用参考值函数求导 */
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
 *  [参考通道] double 标量 Q 网络: 前向独立写一遍 (本文件自带, 不是"另一个待比较的实现")
 * ============================================================================
 *  布局: 参数摊平顺序 = W1(kHidden×kIn), b1(kHidden), W2(kAct×kHidden), b2(kAct)
 *  —— 与 `Dqn` 的 Sequential(Linear, Tanh, Linear) 的 params() 顺序**相同**
 *  （Linear 的 params() 是 {W(out,in), b(out)}，行主序）。
 */
struct RefNet
{
    std::vector<double> W1, b1, W2, b2;

    RefNet()
        : W1((std::size_t)(kHidden * kIn), 0.0), b1((std::size_t)kHidden, 0.0),
          W2((std::size_t)(kAct * kHidden), 0.0), b2((std::size_t)kAct, 0.0)
    {
    }

    std::size_t flatSize() const { return W1.size() + b1.size() + W2.size() + b2.size(); }

    void setFlat(const std::vector<double> &v)
    {
        if (v.size() != flatSize()) {
            std::printf("    [参考通道] 参数个数不符: %zu vs %zu\n", v.size(), flatSize());
            ++g_fail;
            return;
        }
        std::size_t o = 0;
        for (std::size_t i = 0; i < W1.size(); ++i) { W1[i] = v[o++]; }
        for (std::size_t i = 0; i < b1.size(); ++i) { b1[i] = v[o++]; }
        for (std::size_t i = 0; i < W2.size(); ++i) { W2[i] = v[o++]; }
        for (std::size_t i = 0; i < b2.size(); ++i) { b2[i] = v[o++]; }
    }

    /* z = W2·tanh(W1·x + b1) + b2  (单行) */
    void forwardRow(const std::vector<double> &x, std::vector<double> &z) const
    {
        std::vector<double> h((std::size_t)kHidden, 0.0);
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

/* 一个批的 double 拷贝 (参考通道自己的数据; 从 Batch 的视图读出来) */
struct RefBatch
{
    std::vector<std::vector<double>> s;      /* B × kIn */
    std::vector<std::vector<double>> ns;     /* B × kIn */
    std::vector<std::vector<int>> legal;     /* s  的合法集 (升序) */
    std::vector<std::vector<int>> nextLegal; /* s' 的合法集 (升序) */
    std::vector<int> action;
    std::vector<float> reward;
    std::vector<char> done, truncated, hasNext;
    int rows() const { return (int)s.size(); }
};

static std::vector<int> legalIndicesOfRow(const Tensor &mask, int r)
{
    std::vector<int> v;
    for (int a = 0; a < kAct; ++a) {
        if (mask.at(r, a) > 0.5f) { v.push_back(a); }
    }
    return v;
}

static RefBatch readRefBatch(const Batch &batch)
{
    RefBatch rb;
    const Tensor st = batch.states();
    const Tensor ns = batch.nextStates();
    const Tensor mk = batch.masks();
    const Tensor nm = batch.nextMasks();
    const int rows = (int)batch.size();
    for (int r = 0; r < rows; ++r) {
        std::vector<double> x((std::size_t)kIn, 0.0), y((std::size_t)kIn, 0.0);
        for (int k = 0; k < kIn; ++k) {
            x[(std::size_t)k] = (double)st.at(r, k);
            y[(std::size_t)k] = (double)ns.at(r, k);
        }
        rb.s.push_back(x);
        rb.ns.push_back(y);
        rb.legal.push_back(legalIndicesOfRow(mk, r));
        rb.nextLegal.push_back(legalIndicesOfRow(nm, r));
        rb.action.push_back(batch.actions()[(std::size_t)r]);
        rb.reward.push_back(batch.rewards()[(std::size_t)r]);
        rb.done.push_back(batch.dones()[(std::size_t)r] ? 1 : 0);
        rb.truncated.push_back(batch.truncateds()[(std::size_t)r] ? 1 : 0);
        rb.hasNext.push_back(batch.hasNextStates()[(std::size_t)r] ? 1 : 0);
    }
    return rb;
}

/* 掩码 argmax (double; 严格 `>` ⇒ 并列取最小下标 —— 与 linalg::maskedArgmaxTo 同口径) */
static int refMaskedArgmax(const std::vector<double> &q, const std::vector<int> &legal)
{
    int best = -1;
    double bestV = 0.0;
    for (std::size_t k = 0; k < legal.size(); ++k) {
        const int a = legal[k];
        if (best < 0 || q[(std::size_t)a] > bestV) {
            bestV = q[(std::size_t)a];
            best = a;
        }
    }
    return best;
}

/*
 *  独立的一步目标参考实现（**每一行**都是本文件自己写的标量表达式,
 *  不调 alg/td.h、不读 Batch 的判定标志）:
 *      hasNext == 0                        ⇒ y = r            (缺 s' ⇒ 只能当终局)
 *      done && !truncated                  ⇒ y = r            (真终局)
 *  否则                                  ⇒ y = r + γ·V(s')
 */
static float refTdTarget(float r, float vNext, float gamma, bool done, bool truncated, bool hasNext)
{
    if (!hasNext) { return r; }
    if (done && !truncated) { return r; }
    return (float)((double)r + (double)gamma * (double)vNext);
}

/* ============================================================================
 *  构造与批
 * ============================================================================ */
static Dqn::Config makeConfig()
{
    Dqn::Config cfg;
    cfg.inDim = kIn;
    cfg.actionDim = kAct;
    cfg.hidden = kHidden;
    cfg.act = RL::layers::ActKind::Tanh;
    cfg.bias = true;
    cfg.seed = kSeed;
    cfg.gamma = kGamma;
    cfg.targetSyncEvery = 1;
    cfg.tau = 0.01f;
    cfg.loss = Dqn::LossKind::Mse;
    return cfg;
}

static std::unique_ptr<RL::optim::iOptimizer> makeAdam(float lr)
{
    std::unique_ptr<RL::optim::iOptimizer> o(new RL::optim::Adam(lr));
    o->setGradClipMode(RL::optim::GradClipMode::None);   /* 闸门要的是**裁剪前**的梯度 */
    return o;
}

/*
 *  批的规格: 覆盖 terminal / truncated / 续行 / 缺 s' 四种行。
 *  ⚠ 每一行的 `nextLegal` 都**故意与 legal 不同** —— 于是"TD 目标的 max 取在 s' 的
 *  合法集上"这件事是有牙的: 拿错掩码（用 legal 去限 s'，或干脆不掩码）当场上红。
 */
struct RowSpec
{
    float reward;
    bool done;
    bool truncated;
    bool withNext;
    std::vector<int> legal;
    std::vector<int> nextLegal;
    int action;
    const char *kind;
};

static std::vector<RowSpec> makeRows()
{
    std::vector<RowSpec> v;
    v.push_back(RowSpec{1.0f, false, false, true, {0, 1, 2}, {2, 3, 4}, 1, "续行(有 s')"});
    v.push_back(RowSpec{-1.0f, true, false, false, {0, 3}, {}, 0, "真终局(无 s')"});
    v.push_back(RowSpec{0.5f, true, true, true, {1, 2, 3}, {0, 4}, 2, "截断+done(有 s')"});
    v.push_back(RowSpec{2.0f, false, false, false, {0, 1, 2, 3, 4}, {}, 4, "续行(无 s') ⇒ 强制终局"});
    v.push_back(RowSpec{-0.25f, false, true, true, {0, 4}, {1, 2}, 4, "截断(有 s')"});
    return v;
}

static void fillBatch(Dqn &dqn, const std::vector<RowSpec> &spec, unsigned seed,
                      float sampleNextValue)
{
    for (std::size_t r = 0; r < spec.size(); ++r) {
        const RowSpec &sp = spec[r];
        Tensor x(Shape{kIn});
        fillDeterministic(x, seed + (unsigned)r * 0x9E37u, -1.0f, 1.0f);
        Sample s;
        s.setState(x);
        if (sp.withNext) {
            Tensor nx(Shape{kIn});
            fillDeterministic(nx, seed ^ (0x51u + (unsigned)r * 0x2Bu), -1.0f, 1.0f);
            s.setNextState(nx);
            if (!sp.nextLegal.empty()) { s.setNextLegalIndices(sp.nextLegal, kAct); }
        }
        s.setLegalIndices(sp.legal, kAct);
        s.setTargetAction(sp.action);
        s.reward = sp.reward;
        /* 采样时的 nextValue 故意给一个**荒谬值**: 算法必须用目标网络重算，
           不许把采样时记下的这个数当 bootstrap（见 alg/dqn.h 差异 1）。 */
        s.nextValue = sampleNextValue;
        s.done = sp.done;
        s.truncated = sp.truncated;
        if (dqn.batch().add(s) < 0) {
            std::printf("    [警告] 第 %zu 条样本被拒收\n", r);
        }
    }
}

/*
 *  造一个"与在线网络**不同**"的目标网络: 把它的**输出偏置 b2 的第 j 列**抬高 amount。
 *
 *  ⚠ 为什么不用"把全部参数取反": `layers::Linear` 的 bias 是**零初始化**的（ctor 里
 *  `m_b.fill(0.0f)` 之后只随机化 W），而 tanh 是奇函数 —— 于是
 *      allParams × (−1)  ⇒  Q' = W2·tanh(W1x) − b2 = Q (b2 = 0)  ⇒  **输出完全不变**。
 *  这是实测踩到的坑（第一版闸门因此"两份目标恒等"，红了一次）。抬高输出偏置的一列
 *  则是**可证伪**的: 那一列在所有后继局面上的 Q 都整体 +amount。
 */
static void boostTargetColumn(Dqn &dqn, int j, float amount)
{
    std::vector<Tensor *> tp = dqn.targetParams();
    if (tp.empty()) {
        std::printf("    [警告] 目标网络没有参数张量\n");
        ++g_fail;
        return;
    }
    Tensor *b2 = tp.back();   /* 最后一层的偏置 (kAct,) */
    if (j < 0 || j >= (int)b2->numel()) {
        std::printf("    [警告] boostTargetColumn: 列 %d 越界 (宽度 %lld)\n", j,
                    (long long)b2->numel());
        ++g_fail;
        return;
    }
    b2->data()[j] += amount;
    b2->markMutated();
}

/* 目标网络逐张量与给定的 double 值表比 (检查 τ 的三档语义) */
static bool targetsEqualVec(Dqn &dqn, const std::vector<double> &v)
{
    const std::vector<double> t = paramFlat(dqn.targetParams());
    return bitwiseSameVec(t, v);
}

/* ============================================================================
 *  [A] TD 目标: 与"抄进测试的独立标量参考"逐项比
 * ============================================================================ */
static void testTdTarget()
{
    std::printf("\n[A] TD 目标 vs 独立标量参考 (含 terminal / truncated / 缺 s' 三种行)\n");
    Dqn dqn(makeConfig(), makeAdam(1e-2f));
    /*
     *  目标 ≠ 在线, 且差异**可证伪**: 只把目标网络输出偏置的第 4 列抬高 +10。
     *  于是行 0/2 的 V(s') 会跳到 ≈ Q_online(4)+10 —— 若实现拿**在线网络**算 bootstrap,
     *  读数会差一个量级（下面 [A0] 专门钉这一条）。
     */
    boostTargetColumn(dqn, 4, 10.0f);
    const std::vector<RowSpec> rows = makeRows();
    fillBatch(dqn, rows, 0x100u, 777.0f);
    CHECK(dqn.batch().size() == (int64_t)rows.size());

    const std::vector<double> onlineFlat = paramFlat(dqn.params());
    const std::vector<double> targetFlat = paramFlat(dqn.targetParams());
    RefNet refOnline, refTarget;
    refOnline.setFlat(onlineFlat);
    refTarget.setFlat(targetFlat);

    const RL::alg::BatchStats &bs = dqn.batch().stats();
    std::printf("    批: size=%lld terminal=%lld truncated=%lld continuing=%lld "
                "truncatedNoNext=%lld nextMaskless=%lld\n",
                (long long)bs.samples, (long long)bs.terminal, (long long)bs.truncated,
                (long long)bs.continuing, (long long)bs.truncatedNoNext,
                (long long)bs.nextMaskless);
    CHECK(bs.samples == (int64_t)rows.size());
    CHECK(bs.nextMaskless == 2);   /* 两行没有 s'（也就没给 nextLegal） */

    const UpdateStats st = dqn.update();
    const std::vector<float> &got = dqn.lastTdTargets();
    const std::vector<float> &vImpl = dqn.lastBootstrapValues();
    const std::vector<int> &idxImpl = dqn.lastBootstrapActions();
    const RL::alg::BootstrapStats &bst = dqn.lastBootstrapStats();
    CHECK((int64_t)got.size() == (int64_t)rows.size());

    /* ---- A1: V(s') 的实现值 vs double 参考 (目标网络的掩码 max) ---- */
    std::vector<double> vRef, vGot;
    for (int r = 0; r < (int)rows.size(); ++r) {
        std::vector<double> nsRow((std::size_t)kIn, 0.0), z;
        for (int k = 0; k < kIn; ++k) {
            nsRow[(std::size_t)k] = (double)dqn.batch().nextStates().at(r, k);
        }
        refTarget.forwardRow(nsRow, z);
        const int aStar = refMaskedArgmax(z, rows[(std::size_t)r].nextLegal);
        vRef.push_back(aStar < 0 ? 0.0 : z[(std::size_t)aStar]);
        vGot.push_back((double)vImpl[(std::size_t)r]);
    }
    compareVec("[A1] V(s') 实现(=目标网络的掩码 max) vs double 参考", vGot, vRef, 1e-5);

    /* ---- A0: V 必须来自**目标网络** —— 拿在线网络算会差一个量级 ---- */
    {
        std::vector<double> nsRow0((std::size_t)kIn, 0.0), zOn;
        for (int k = 0; k < kIn; ++k) {
            nsRow0[(std::size_t)k] = (double)dqn.batch().nextStates().at(0, k);
        }
        refOnline.forwardRow(nsRow0, zOn);
        const int aOn = refMaskedArgmax(zOn, rows[0].nextLegal);
        const double vOn = aOn < 0 ? 0.0 : zOn[(std::size_t)aOn];
        std::printf("    [A0] 行 0 的 V: 实现 %.6g (目标网络) vs 若误用在线网络 %.6g "
                    "(差 %.6g; 目标网络第 4 列抬高了 +10)\n",
                    (double)vImpl[0], vOn, (double)vImpl[0] - vOn);
        CHECK(std::fabs((double)vImpl[0] - vOn) > 5.0);
    }

    /* ---- A2: 逐行读数 + 硬断言 ---- */
    for (int r = 0; r < (int)rows.size(); ++r) {
        std::vector<double> nsRow((std::size_t)kIn, 0.0), z;
        for (int k = 0; k < kIn; ++k) {
            nsRow[(std::size_t)k] = (double)dqn.batch().nextStates().at(r, k);
        }
        refTarget.forwardRow(nsRow, z);
        const int aStar = refMaskedArgmax(z, rows[(std::size_t)r].nextLegal);
        const double v = aStar < 0 ? 0.0 : z[(std::size_t)aStar];
        const float expect =
            refTdTarget(rows[(std::size_t)r].reward, (float)v, kGamma, rows[(std::size_t)r].done,
                      rows[(std::size_t)r].truncated, rows[(std::size_t)r].withNext);
        std::printf("       行 %d %-26s r=%-7.4g done=%d trunc=%d s'=%d ⇒ y=%.6g "
                    "(参考 %.6g, a*=%d, V=%.6g)\n",
                    r, rows[(std::size_t)r].kind, (double)rows[(std::size_t)r].reward,
                    (int)rows[(std::size_t)r].done, (int)rows[(std::size_t)r].truncated,
                    (int)rows[(std::size_t)r].withNext, (double)got[(std::size_t)r], (double)expect,
                    aStar, v);
        CHECK(std::fabs((double)got[(std::size_t)r] - (double)expect) <=
              1e-5 * (std::fabs((double)expect) > 1.0 ? std::fabs((double)expect) : 1.0));
    }

    /*
     *  ---- A3: 公式的**逐位**核对 (用实现自己的 V(s') 代入标量表达式) ----
     *  这一条把"编排"钉死: 目标必须**严格**等于
     *      terminal? r : (float)((double)r + (double)γ·(double)V)
     *  逐位比 ⇒ 谁把 V(s') 换成在线网络的、换成采样时的 777.0、或者忘了乘 γ,
     *  都会当场红。
     */
    int64_t bitwiseChecked = 0;
    bool allBitwise = true;
    for (int r = 0; r < (int)rows.size(); ++r) {
        const RowSpec &sp = rows[(std::size_t)r];
        const bool terminal = !sp.withNext || (sp.done && !sp.truncated);
        const float expect =
            terminal ? sp.reward
                     : (float)((double)sp.reward + (double)kGamma * (double)vImpl[(std::size_t)r]);
        if (got[(std::size_t)r] != expect) {
            allBitwise = false;
            std::printf("       行 %d 逐位不符: 实现 %.9g vs %.9g\n", r, (double)got[(std::size_t)r],
                        (double)expect);
        }
        ++bitwiseChecked;
    }
    std::printf("    [A3] 逐位核对 %lld 行 (terminal 严格 = r; 其余 = (float)(r + γ·V)): "
                "全部逐位相同=%d\n",
                (long long)bitwiseChecked, (int)allBitwise);
    CHECK(allBitwise);

    /* 终局行必须**严格等于** reward（V 一个字都不许掺进来） */
    CHECK(got[1] == -1.0f);   /* 真终局 */
    CHECK(got[3] == 2.0f);    /* 缺 s' ⇒ 强制终局 */

    /* ---- A4: 掩码口径 —— a* 必须取自 **nextLegal**（不是 legal） ---- */
    std::vector<double> qTns;
    std::vector<double> nsRow0((std::size_t)kIn, 0.0);
    for (int k = 0; k < kIn; ++k) {
        nsRow0[(std::size_t)k] = (double)dqn.batch().nextStates().at(0, k);
    }
    refTarget.forwardRow(nsRow0, qTns);
    const int aNext = refMaskedArgmax(qTns, rows[0].nextLegal);   /* {2,3,4} */
    const int aCur = refMaskedArgmax(qTns, rows[0].legal);        /* {0,1,2} */
    std::printf("    [A4] 行 0: a*(nextLegal {2,3,4}) = %d, a*(legal {0,1,2}) = %d, "
                "实现的 a* = %d\n",
                aNext, aCur, idxImpl[0]);
    CHECK(idxImpl[0] == aNext);
    CHECK(aNext != aCur);   /* 两种掩码确实给出不同下标 ⇒ 这条闸门有牙 */

    /* ---- A5: BootstrapStats 自洽 ---- */
    std::printf("    [A5] BootstrapStats rows=%lld bootstrapped=%lld noNextState=%lld "
                "noNextLegal=%lld\n",
                (long long)bst.rows, (long long)bst.bootstrapped, (long long)bst.noNextState,
                (long long)bst.noNextLegal);
    CHECK(bst.rows == (int64_t)rows.size());
    CHECK(bst.noNextState == 2);                       /* 行 1,3 */
    CHECK(bst.bootstrapped == (int64_t)rows.size() - 2);

    /* ---- A6: TD 目标**没有**用采样时记下的 nextValue(777) ---- */
    bool noStaleValue = true;
    for (int r = 0; r < (int)rows.size(); ++r) {
        if (!rows[(std::size_t)r].withNext) { continue; }
        if (vImpl[(std::size_t)r] == 777.0f) { noStaleValue = false; }
        if (dqn.batch().nextValues()[(std::size_t)r] == 777.0f) { noStaleValue = false; }
    }
    std::printf("    [A6] 批里的 nextValue 被算法重算过 (不含采样时的 777.0) = %d; "
                "V(s')=[", (int)noStaleValue);
    for (int r = 0; r < (int)rows.size(); ++r) {
        std::printf("%.4g%s", (double)vImpl[(std::size_t)r],
                    (r + 1 == (int)rows.size()) ? "]\n" : " ");
    }
    CHECK(noStaleValue);

    /* ---- A7: UpdateStats 五字段 (policyLoss / entropy 恒 0; valueLoss = loss) ---- */
    std::printf("    [A7] loss=%.9g policyLoss=%.9g valueLoss=%.9g entropy=%.9g gradNorm=%.9g\n",
                (double)st.loss, (double)st.policyLoss, (double)st.valueLoss, (double)st.entropy,
                (double)st.gradNorm);
    CHECK(st.policyLoss == 0.0f);
    CHECK(st.entropy == 0.0f);
    CHECK(st.valueLoss == st.loss);
    CHECK(st.gradNorm > 0.0f);
    const UpdateStats back = dqn.lastStats();
    CHECK(std::memcmp(&back, &st, sizeof(st)) == 0);
}

/* ============================================================================
 *  [B] Polyak 语义: τ=1 逐位相同 / τ=0 逐位不变 / τ=0.5 与 0.5·(t+o) 逐位一致
 * ============================================================================ */
static void testPolyak()
{
    std::printf("\n[B] Polyak 语义: τ=1 / τ=0 / τ=0.5 三档\n");
    Dqn dqn(makeConfig(), makeAdam(1e-2f));

    /* 把目标网络扰动成与在线网络不同的值（否则"τ=1 相同"是自证） */
    std::vector<Tensor *> tp = dqn.targetParams();
    for (std::size_t i = 0; i < tp.size(); ++i) {
        fillDeterministic(*tp[i], 0x500u + (unsigned)i * 7u, -2.0f, 2.0f);
    }
    const std::vector<double> online0 = paramFlat(dqn.params());
    const std::vector<double> target0 = paramFlat(dqn.targetParams());
    CHECK(!bitwiseSameVec(online0, target0));   /* 前提: 两份权重确实不同 */

    /* ---- τ = 0: 目标网络逐位不变 ---- */
    dqn.syncTarget(0.0f);
    const bool tau0Same = targetsEqualVec(dqn, target0);
    std::printf("    τ=0:  目标网络逐位不变=%d (与在线网络逐位相同=%d)\n", (int)tau0Same,
                (int)targetsEqualVec(dqn, online0));
    CHECK(tau0Same);
    CHECK(!targetsEqualVec(dqn, online0));

    /* ---- τ = 1: 目标网络 = 在线网络（逐位） ---- */
    dqn.syncTarget(1.0f);
    const std::vector<double> targetAfter1 = paramFlat(dqn.targetParams());
    bool tau1Same = bitwiseSameVec(targetAfter1, online0);
    std::printf("    τ=1:  目标网络与在线网络逐位相同=%d (参数个数 %zu)\n", (int)tau1Same,
                targetAfter1.size());
    CHECK(tau1Same);
    /* 逐张量也比一遍（不只是摊平后相等） */
    {
        std::vector<Tensor *> a = dqn.params();
        std::vector<Tensor *> b = dqn.targetParams();
        bool allSame = (a.size() == b.size());
        for (std::size_t i = 0; i < a.size() && allSame; ++i) {
            if (!bitwiseSame(*a[i], *b[i])) { allSame = false; }
        }
        std::printf("    τ=1:  逐张量逐位相同=%d (张量数 %zu vs %zu)\n", (int)allSame, a.size(),
                    b.size());
        CHECK(allSame);
    }

    /* ---- τ = 0.5: 与 0.5·(target0 + online0) 逐位一致 ---- */
    for (std::size_t i = 0; i < tp.size(); ++i) {
        fillDeterministic(*tp[i], 0x500u + (unsigned)i * 7u, -2.0f, 2.0f);
    }
    const std::vector<double> t0 = paramFlat(dqn.targetParams());
    dqn.syncTarget(0.5f);
    const std::vector<double> tHalf = paramFlat(dqn.targetParams());
    std::vector<double> expect(t0.size(), 0.0);
    for (std::size_t i = 0; i < expect.size(); ++i) {
        expect[i] = (double)(0.5f * (float)t0[i] + 0.5f * (float)online0[i]);
    }
    bool halfSame = bitwiseSameVec(tHalf, expect);
    double worst = 0.0;
    int64_t worstIdx = -1;
    for (std::size_t i = 0; i < tHalf.size(); ++i) {
        const double d = std::fabs(tHalf[i] - expect[i]);
        if (worstIdx < 0 || d > worst) {
            worst = d;
            worstIdx = (int64_t)i;
        }
    }
    reportWorst("B3 τ=0.5 = 0.5·(t+o)", worstIdx, tHalf[(std::size_t)worstIdx],
                expect[(std::size_t)worstIdx], worst, 0.0);
    std::printf("    τ=0.5: 逐位相同=%d\n", (int)halfSame);
    CHECK(halfSame);

    /* ---- 非法 τ 响亮失败, 且**一个字节都不改** ---- */
    const std::vector<double> before = paramFlat(dqn.targetParams());
    CHECK_THROWS(dqn.syncTarget(1.5f), std::invalid_argument);
    CHECK_THROWS(dqn.syncTarget(-0.1f), std::invalid_argument);
    CHECK_THROWS(dqn.syncTarget(std::nanf("")), std::invalid_argument);
    const std::vector<double> after = paramFlat(dqn.targetParams());
    std::printf("    非法 τ (1.5/-0.1/NaN) 均抛异常且目标网络未变=%d\n",
                (int)bitwiseSameVec(before, after));
    CHECK(bitwiseSameVec(before, after));

    /* ---- update() 里"每 targetSyncEvery 步一次"的计数 ---- */
    {
        Dqn::Config cfg = makeConfig();
        cfg.targetSyncEvery = 3;
        cfg.tau = 0.0f;   /* τ=0 ⇒ 同步是空操作, 只有计数会变 */
        Dqn d(cfg, makeAdam(1e-2f));
        fillBatch(d, makeRows(), 0x300u, 0.0f);
        std::vector<double> tBefore = paramFlat(d.targetParams());
        for (int i = 0; i < 7; ++i) { d.update(); }
        std::printf("    targetSyncEvery=3, τ=0, 跑 7 步: syncCount=%lld (期望 2: 第 3/6 步), "
                    "目标网络逐位未变=%d\n",
                    (long long)d.syncCount(), (int)targetsEqualVec(d, tBefore));
        CHECK(d.syncCount() == 2);
        CHECK(targetsEqualVec(d, tBefore));
        CHECK(d.stepCount() == 7);
    }
}

/* ============================================================================
 *  [C] Double DQN 差异: 同一批 / 同一组权重下目标必须不同
 * ============================================================================ */
static void testDoubleDqnDifference()
{
    std::printf("\n[C] Double DQN 与 DQN 的差异 (同一批、同一组权重)\n");
    Dqn dqn(makeConfig(), makeAdam(1e-2f));
    DoubleDqn ddqn(makeConfig(), makeAdam(1e-2f));

    /* 两份网络逐位相同（同种子） */
    CHECK(bitwiseSameVec(paramFlat(dqn.params()), paramFlat(ddqn.params())));
    CHECK(std::string(dqn.name()) == "Dqn");
    CHECK(std::string(ddqn.name()) == "DoubleDqn");

    const std::vector<RowSpec> rows = makeRows();
    fillBatch(dqn, rows, 0x100u, 0.0f);
    fillBatch(ddqn, rows, 0x100u, 0.0f);
    CHECK(bitwiseSame(dqn.batch().states(), ddqn.batch().states()));
    CHECK(bitwiseSame(dqn.batch().nextMasks(), ddqn.batch().nextMasks()));

    /*
     *  造"目标 ≠ 在线"且**必然分叉**的局面:
     *    1. 用在线网络的 double 参考算出某一行的 a_online = argmax(nextLegal);
     *    2. 挑该行 nextLegal 里**不是** a_online 的一列 j, 把目标网络的输出偏置第 j 列 +10;
     *    3. 于是 argmax_a' Q_target 必然 = j（+10 压过任何 Q 的量级),
     *       而 DoubleDqn 的 a* = a_online ≠ j      ⇒ 两份目标**必然不同** (不靠运气)。
     */
    const std::vector<double> onlineFlat = paramFlat(dqn.params());
    RefNet refOnline;
    refOnline.setFlat(onlineFlat);
    int probeRow = -1, boostCol = -1;
    double maxAbsQ = 0.0;
    for (int r = 0; r < (int)rows.size() && probeRow < 0; ++r) {
        if (!rows[(std::size_t)r].withNext || rows[(std::size_t)r].nextLegal.size() < 2) { continue; }
        std::vector<double> nsRow((std::size_t)kIn, 0.0), z;
        for (int k = 0; k < kIn; ++k) {
            nsRow[(std::size_t)k] = (double)dqn.batch().nextStates().at(r, k);
        }
        refOnline.forwardRow(nsRow, z);
        const int aOnline = refMaskedArgmax(z, rows[(std::size_t)r].nextLegal);
        for (int a = 0; a < kAct; ++a) {
            if (std::fabs(z[(std::size_t)a]) > maxAbsQ) { maxAbsQ = std::fabs(z[(std::size_t)a]); }
        }
        for (std::size_t k = 0; k < rows[(std::size_t)r].nextLegal.size(); ++k) {
            const int cand = rows[(std::size_t)r].nextLegal[k];
            if (cand != aOnline) {
                probeRow = r;
                boostCol = cand;
                break;
            }
        }
    }
    CHECK(probeRow >= 0);
    CHECK(boostCol >= 0);
    CHECK(maxAbsQ < 10.0);   /* +10 必须真的压过 Q 的量级, 否则"必然"不成立 */
    if (probeRow < 0) { probeRow = 0; }
    if (boostCol < 0) { boostCol = 0; }
    boostTargetColumn(dqn, boostCol, 10.0f);
    boostTargetColumn(ddqn, boostCol, 10.0f);
    std::printf("    造局: 探针行=%d, 抬高目标网络第 %d 列 (+10), 该行的在线 Q 量级 max|Q|=%.4g\n",
                probeRow, boostCol, maxAbsQ);

    /* 两个对象的目标网络仍然逐位相同 */
    CHECK(bitwiseSameVec(paramFlat(dqn.targetParams()), paramFlat(ddqn.targetParams())));
    CHECK(!bitwiseSameVec(paramFlat(dqn.params()), paramFlat(dqn.targetParams())));
    const std::vector<double> targetFlat = paramFlat(dqn.targetParams());
    RefNet refTarget;
    refTarget.setFlat(targetFlat);

    dqn.update();
    ddqn.update();
    const std::vector<float> &yDqn = dqn.lastTdTargets();
    const std::vector<float> &yDouble = ddqn.lastTdTargets();
    const std::vector<int> &aStar = ddqn.lastBootstrapActions();
    CHECK(yDqn.size() == yDouble.size());

    /* ---- C0: 两份 bootstrap 的原始读数（差异就是从这一层来的） ---- */
    std::printf("    [C0] 两份 bootstrap 的原始读数 (a' / V; 没有 s' 的行两者都无意义, V 已清 0)\n");
    std::printf("    [C0] dqn   : a*=[");
    for (std::size_t k = 0; k < dqn.lastBootstrapActions().size(); ++k) {
        std::printf("%d%s", dqn.lastBootstrapActions()[k],
                    (k + 1 == dqn.lastBootstrapActions().size()) ? "]" : " ");
    }
    std::printf(" V=[");
    for (std::size_t k = 0; k < dqn.lastBootstrapValues().size(); ++k) {
        std::printf("%.6g%s", (double)dqn.lastBootstrapValues()[k],
                    (k + 1 == dqn.lastBootstrapValues().size()) ? "]\n" : " ");
    }
    std::printf("    [C0] ddqn  : a*=[");
    for (std::size_t k = 0; k < ddqn.lastBootstrapActions().size(); ++k) {
        std::printf("%d%s", ddqn.lastBootstrapActions()[k],
                    (k + 1 == ddqn.lastBootstrapActions().size()) ? "]" : " ");
    }
    std::printf(" V=[");
    for (std::size_t k = 0; k < ddqn.lastBootstrapValues().size(); ++k) {
        std::printf("%.6g%s", (double)ddqn.lastBootstrapValues()[k],
                    (k + 1 == ddqn.lastBootstrapValues().size()) ? "]\n" : " ");
    }
    std::printf("    [C0] yDqn=[");
    for (std::size_t k = 0; k < yDqn.size(); ++k) {
        std::printf("%.6g%s", (double)yDqn[k], (k + 1 == yDqn.size()) ? "]\n" : " ");
    }
    std::printf("    [C0] yDouble=[");
    for (std::size_t k = 0; k < yDouble.size(); ++k) {
        std::printf("%.6g%s", (double)yDouble[k], (k + 1 == yDouble.size()) ? "]\n" : " ");
    }

    /* ---- C1: 两份目标必须**不同**, 并打印一条具体行 ---- */
    int diffRows = 0;
    int firstDiff = -1;
    for (int r = 0; r < (int)rows.size(); ++r) {
        if (yDqn[(std::size_t)r] != yDouble[(std::size_t)r]) {
            ++diffRows;
            if (firstDiff < 0) { firstDiff = r; }
        }
    }
    std::printf("    [C1] 目标不同的行: %d / %zu\n", diffRows, rows.size());
    CHECK(diffRows > 0);
    CHECK(firstDiff >= 0);
    if (firstDiff < 0) { firstDiff = 0; }   /* 后续读数仍要打印 (闸门已红, 不要崩) */

    /* ---- C1b: 构造保证的那一行 —— DQN 选被抬高的列, DoubleDqn 选在线 argmax ---- */
    {
        const int r = probeRow;
        std::printf("    [C1b] 探针行 %d: DQN 的 a'=%d (期望被抬高的列 %d), DoubleDqn 的 a*=%d "
                    "(期望 ≠ %d); yDqn=%.9g, yDouble=%.9g\n",
                    r, dqn.lastBootstrapActions()[(std::size_t)r], boostCol,
                    aStar[(std::size_t)r], boostCol, (double)yDqn[(std::size_t)r],
                    (double)yDouble[(std::size_t)r]);
        CHECK(dqn.lastBootstrapActions()[(std::size_t)r] == boostCol);
        CHECK(aStar[(std::size_t)r] != boostCol);
        CHECK(yDqn[(std::size_t)r] != yDouble[(std::size_t)r]);
        CHECK(dqn.lastBootstrapValues()[(std::size_t)r] != ddqn.lastBootstrapValues()[(std::size_t)r]);
    }

    {
        const int r = firstDiff;
        std::vector<double> nsRow((std::size_t)kIn, 0.0);
        for (int k = 0; k < kIn; ++k) {
            nsRow[(std::size_t)k] = (double)dqn.batch().nextStates().at(r, k);
        }
        std::vector<double> qOn, qTg;
        refOnline.forwardRow(nsRow, qOn);
        refTarget.forwardRow(nsRow, qTg);
        const int aOnline = refMaskedArgmax(qOn, rows[(std::size_t)r].nextLegal);
        const int aTarget = refMaskedArgmax(qTg, rows[(std::size_t)r].nextLegal);
        std::printf("    [C2] 行 %d (%s, r=%.4g, γ=%.4g, nextLegal={", r,
                    rows[(std::size_t)r].kind, (double)rows[(std::size_t)r].reward,
                    (double)kGamma);
        for (std::size_t k = 0; k < rows[(std::size_t)r].nextLegal.size(); ++k) {
            std::printf("%d%s", rows[(std::size_t)r].nextLegal[k],
                        (k + 1 == rows[(std::size_t)r].nextLegal.size()) ? "" : ",");
        }
        std::printf("}):\n");
        std::printf("         DQN        y = %.9g  (= r + γ·max_a' Q_target, a'=%d, "
                    "Q_target=%.9g)\n",
                    (double)yDqn[(std::size_t)r], aTarget, qTg[(std::size_t)aTarget]);
        std::printf("         DoubleDqn  y = %.9g  (= r + γ·Q_target(a*), a*=%d, "
                    "Q_target(a*)=%.9g)\n",
                    (double)yDouble[(std::size_t)r], aStar[(std::size_t)r],
                    qTg[(std::size_t)aStar[(std::size_t)r]]);
        std::printf("         |Δy| = %.6g ; a*(在线) = %d vs a(argmax Q_target) = %d ; "
                    "Q_online(a*) = %.9g vs Q_online(argmax Q_target) = %.9g\n",
                    std::fabs((double)yDqn[(std::size_t)r] - (double)yDouble[(std::size_t)r]),
                    aStar[(std::size_t)r], aTarget, qOn[(std::size_t)aStar[(std::size_t)r]],
                    qOn[(std::size_t)aTarget]);

        /* ---- C3: a* 必须是**在线网络**的掩码 argmax（double 参考 + maskedArgmaxTo 各算一遍） */
        CHECK(aStar[(std::size_t)r] == aOnline);
        /* 用 linalg::maskedArgmaxTo 独立核对（张量由 double 参考值灌进去） */
        {
            Tensor qOnRow(Shape{1, kAct});
            Tensor maskRow(Shape{1, kAct});
            maskRow.fill(0.0f);
            for (int a = 0; a < kAct; ++a) { qOnRow.at(0, a) = (float)qOn[(std::size_t)a]; }
            for (std::size_t k = 0; k < rows[(std::size_t)r].nextLegal.size(); ++k) {
                maskRow.at(0, rows[(std::size_t)r].nextLegal[k]) = 1.0f;
            }
            int pick = -1;
            const bool every = RL::linalg::maskedArgmaxTo(&pick, qOnRow, maskRow);
            std::printf("         maskedArgmaxTo(Q_online, nextMasks) = %d (每行都选出=%d)\n",
                        pick, (int)every);
            CHECK(pick == aStar[(std::size_t)r]);
            CHECK(every);
        }

        /* ---- C4: 两份目标都严格等于各自的标量公式 ---- */
        const float expectDqn =
            (float)((double)rows[(std::size_t)r].reward + (double)kGamma * qTg[(std::size_t)aTarget]);
        const float expectDouble = (float)((double)rows[(std::size_t)r].reward +
                                           (double)kGamma * qTg[(std::size_t)aStar[(std::size_t)r]]);
        std::printf("         公式核对: DQN 参考 %.9g (实现 %.9g), DoubleDqn 参考 %.9g "
                    "(实现 %.9g)\n",
                    (double)expectDqn, (double)yDqn[(std::size_t)r], (double)expectDouble,
                    (double)yDouble[(std::size_t)r]);
        CHECK(yDqn[(std::size_t)r] == expectDqn);
        CHECK(yDouble[(std::size_t)r] == expectDouble);
    }

    /* ---- C5: 逐行把 DQN / DoubleDqn 的目标都与 double 参考比一遍 ---- */
    std::vector<double> refDqn, refDouble, gotDqn, gotDouble;
    for (int r = 0; r < (int)rows.size(); ++r) {
        std::vector<double> nsRow((std::size_t)kIn, 0.0);
        for (int k = 0; k < kIn; ++k) {
            nsRow[(std::size_t)k] = (double)dqn.batch().nextStates().at(r, k);
        }
        std::vector<double> qOn, qTg;
        refOnline.forwardRow(nsRow, qOn);
        refTarget.forwardRow(nsRow, qTg);
        const int aOnline = refMaskedArgmax(qOn, rows[(std::size_t)r].nextLegal);
        const int aTarget = refMaskedArgmax(qTg, rows[(std::size_t)r].nextLegal);
        const double vDqn = aTarget < 0 ? 0.0 : qTg[(std::size_t)aTarget];
        const double vDouble = aOnline < 0 ? 0.0 : qTg[(std::size_t)aOnline];
        refDqn.push_back((double)refTdTarget(rows[(std::size_t)r].reward, (float)vDqn, kGamma,
                                          rows[(std::size_t)r].done,
                                          rows[(std::size_t)r].truncated,
                                          rows[(std::size_t)r].withNext));
        refDouble.push_back((double)refTdTarget(rows[(std::size_t)r].reward, (float)vDouble, kGamma,
                                             rows[(std::size_t)r].done,
                                             rows[(std::size_t)r].truncated,
                                             rows[(std::size_t)r].withNext));
        gotDqn.push_back((double)yDqn[(std::size_t)r]);
        gotDouble.push_back((double)yDouble[(std::size_t)r]);
    }
    compareVec("[C5a] DQN 逐行目标 vs double 参考", gotDqn, refDqn, 1e-5);
    compareVec("[C5b] DoubleDqn 逐行目标 vs double 参考", gotDouble, refDouble, 1e-5);

    /* ---- C6: 差异**传播到了梯度**（不是只体现在读数里） ---- */
    {
        int moved = 0;
        const std::vector<double> pd = paramFlat(dqn.params());
        const std::vector<double> pdd = paramFlat(ddqn.params());
        for (std::size_t i = 0; i < pd.size(); ++i) {
            if (pd[i] != pdd[i]) { ++moved; }
        }
        std::printf("    [C6] 一步更新后两份在线网络不同的参数元素: %d / %zu (期望 > 0: "
                    "TD 目标的差异必须传到梯度)\n",
                    moved, pd.size());
        std::printf("         paramCount: Dqn=%lld, DoubleDqn=%lld; 目标网络参数数 %lld / %lld\n",
                    (long long)dqn.paramCount(), (long long)ddqn.paramCount(),
                    (long long)dqn.targetParamCount(), (long long)ddqn.targetParamCount());
        CHECK(moved > 0);
        CHECK(dqn.paramCount() == ddqn.paramCount());
        CHECK(dqn.targetParamCount() == dqn.paramCount());
        CHECK(ddqn.targetParamCount() == ddqn.paramCount());
    }
}

/* ============================================================================
 *  [D] ε-greedy golden + ε 的两个极端
 * ============================================================================ */
struct ActRec
{
    std::vector<int> action;
    std::vector<float> logp;
};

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

/* 第 i 步的局面与合法集 (确定性; 三步一轮, 合法集互不相同) */
static void stepState(int i, Tensor &x, RL::facilities::MaskBits &legal)
{
    x = Tensor(Shape{kIn});
    fillDeterministic(x, 0x700u + (unsigned)i * 13u, -1.0f, 1.0f);
    legal.reset(kAct);
    for (int a = 0; a < kAct; ++a) {
        if (((i * 3 + a * 5) % 4) != 0) { legal.set(a, true); }   /* 每步留 3~4 个合法 */
    }
}

static ActRec runAct(Dqn &dqn, unsigned rngSeed, int steps)
{
    ActRec rec;
    RL::alg::Rng rng(rngSeed);
    for (int i = 0; i < steps; ++i) {
        Tensor x;
        RL::facilities::MaskBits legal(kAct);
        stepState(i, x, legal);
        const ActOut out = dqn.act(x, &legal, rng);
        rec.action.push_back(out.action);
        rec.logp.push_back(out.logp);
    }
    return rec;
}

static void testEpsilonGreedy()
{
    std::printf("\n[D] ε-greedy: golden 序列 / ε=0 恒贪心 / ε=1 只覆盖合法列 / logp 口径\n");
    const int steps = 24;

    Dqn a(makeConfig(), makeAdam(1e-2f));
    Dqn b(makeConfig(), makeAdam(1e-2f));   /* 同种子的另一个对象: 权重逐位相同 */
    a.setEpsilon(0.35f);
    b.setEpsilon(0.35f);

    const ActRec r1 = runAct(a, 0xABCDEFu, steps);
    const ActRec r2 = runAct(a, 0xABCDEFu, steps);   /* 同一个对象第二次 */
    const ActRec r3 = runAct(b, 0xABCDEFu, steps);   /* 另一个对象 */
    const ActRec r4 = runAct(a, 0x123456u, steps);   /* 换 seed: 应当不同 */

    std::printf("    golden (前 12 步动作): ");
    for (int i = 0; i < steps && i < 12; ++i) { std::printf("%d ", r1.action[(std::size_t)i]); }
    std::printf("\n    golden (前 12 步 logp): ");
    for (int i = 0; i < steps && i < 12; ++i) {
        std::printf("%.6f ", (double)r1.logp[(std::size_t)i]);
    }
    std::printf("\n");

    bool allLegal = true;
    for (int i = 0; i < steps; ++i) {
        const int act = r1.action[(std::size_t)i];
        if (act < 0 || act >= kAct) { allLegal = false; continue; }
        if (((i * 3 + act * 5) % 4) == 0) { allLegal = false; }   /* 落到了非法列 */
    }
    std::printf("    同对象两次逐位相同=%d, 同种子另一对象逐位相同=%d, 换 seed 后不同=%d, "
                "动作全在合法集内=%d\n",
                (int)sameRec(r1, r2), (int)sameRec(r1, r3), (int)!sameRec(r1, r4), (int)allLegal);
    CHECK(sameRec(r1, r2));
    CHECK(sameRec(r1, r3));
    CHECK(!sameRec(r1, r4));
    CHECK(allLegal);

    /* ---- D2: ε=0 ⇒ 恒为掩码 argmax（与 double 参考比） ---- */
    {
        RefNet ref;
        ref.setFlat(paramFlat(a.params()));
        a.setEpsilon(0.0f);
        RL::alg::Rng rng(0x2222u);
        int agree = 0;
        bool logpZero = true;
        for (int i = 0; i < steps; ++i) {
            Tensor x;
            RL::facilities::MaskBits legal(kAct);
            stepState(i, x, legal);
            std::vector<int> idx;
            legal.indices(idx);
            std::vector<double> xd((std::size_t)kIn, 0.0), z;
            for (int k = 0; k < kIn; ++k) { xd[(std::size_t)k] = (double)x.data()[k]; }
            ref.forwardRow(xd, z);
            const int expect = refMaskedArgmax(z, idx);
            const ActOut out = a.act(x, &legal, rng);
            if (out.action == expect) { ++agree; }
            if (out.logp != 0.0f) { logpZero = false; }   /* ε=0 ⇒ 贪心概率 1 ⇒ logp = 0 */
        }
        std::printf("    ε=0: %d/%d 步等于掩码 argmax (double 参考), logp 恒 0=%d\n", agree, steps,
                    (int)logpZero);
        CHECK(agree == steps);
        CHECK(logpZero);
        CHECK(a.getEpsilon() == 0.0f);
    }

    /* ---- D3: ε=1 ⇒ 分布只覆盖合法列（几百步统计） ---- */
    {
        Dqn c(makeConfig(), makeAdam(1e-2f));
        c.setEpsilon(1.0f);
        RL::alg::Rng rng(0x3333u);
        const int N = 500;
        std::vector<int> count((std::size_t)kAct, 0);
        std::vector<int> illegalHits((std::size_t)kAct, 0);
        bool logpOk = true;
        for (int i = 0; i < N; ++i) {
            Tensor x;
            RL::facilities::MaskBits legal(kAct);
            stepState(i, x, legal);
            const ActOut out = c.act(x, &legal, rng);
            if (out.action < 0 || out.action >= kAct) {
                ++g_fail;
                std::printf("    [FAIL] ε=1 时动作越界: %d\n", out.action);
                continue;
            }
            ++count[(std::size_t)out.action];
            if (!legal.test(out.action)) { ++illegalHits[(std::size_t)out.action]; }
            /* logp 必须是 −log(nLegal)（合法集上的均匀分布） */
            const double expect = -std::log((double)legal.count());
            if (std::fabs((double)out.logp - expect) > 1e-5) { logpOk = false; }
        }
        int covered = 0, illegal = 0;
        std::printf("    ε=1 的 %d 步: 每列计数=[", N);
        for (int a = 0; a < kAct; ++a) {
            std::printf("%d%s", count[(std::size_t)a], (a + 1 == kAct) ? "]\n" : " ");
            if (count[(std::size_t)a] > 0) { ++covered; }
            illegal += illegalHits[(std::size_t)a];
        }
        std::printf("    覆盖到的列数=%d / %d, 落在非法列的步数=%d, logp = −log(nLegal) 恒成立=%d\n",
                    covered, kAct, illegal, (int)logpOk);
        CHECK(illegal == 0);
        CHECK(covered == kAct);
        CHECK(logpOk);
    }

    /* ---- D4: 没有合法动作 ⇒ action = -1 ---- */
    {
        Dqn c(makeConfig(), makeAdam(1e-2f));
        RL::facilities::MaskBits none(kAct);   /* 一个都不合法 */
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x4444u, -1.0f, 1.0f);
        RL::alg::Rng rng(1u);
        const ActOut out = c.act(x, &none, rng);
        std::printf("    无合法动作: action=%d (期望 -1), logp=%.3g, value=%.3g\n", out.action,
                    (double)out.logp, (double)out.value);
        CHECK(out.action == -1);
        CHECK(out.logp == 0.0f);
        CHECK(out.value == 0.0f);
    }

    /* ---- D5: legal = nullptr 时按"全合法"处理（也能逐位可复现） ---- */
    {
        Dqn c(makeConfig(), makeAdam(1e-2f));
        c.setEpsilon(0.5f);
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x5555u, -1.0f, 1.0f);
        RL::alg::Rng g1(0x99u), g2(0x99u);
        const ActOut o1 = c.act(x, nullptr, g1);
        const ActOut o2 = c.act(x, nullptr, g2);
        std::uint32_t p = 0, q = 0;
        std::memcpy(&p, &o1.logp, sizeof(p));
        std::memcpy(&q, &o2.logp, sizeof(q));
        std::printf("    无掩码路径: action=%d, logp=%.6f, 同 seed 两次逐位相同=%d, value=%.6f\n",
                    o1.action, (double)o1.logp, (int)(o1.action == o2.action && p == q),
                    (double)o1.value);
        CHECK(o1.action >= 0 && o1.action < kAct);
        CHECK(o1.action == o2.action);
        CHECK(p == q);
        /* value = Q(s, 实际动作) */
        const Tensor qv = c.qValues(x.view(Shape{1, kIn}));
        CHECK(o1.value == qv.data()[o1.action]);
    }

    /* ---- D6: act() 不改 ε（决策无副作用） ---- */
    {
        Dqn c(makeConfig(), makeAdam(1e-2f));
        c.setEpsilon(0.25f);
        RL::alg::Rng rng(7u);
        for (int i = 0; i < 10; ++i) {
            Tensor x(Shape{kIn});
            fillDeterministic(x, 0x600u + (unsigned)i, -1.0f, 1.0f);
            (void)c.act(x, nullptr, rng);
        }
        std::printf("    10 次 act() 之后 ε 仍是 %.6g (期望 0.25)\n", (double)c.getEpsilon());
        CHECK(c.getEpsilon() == 0.25f);
    }

    /* ---- D7: ε 的步进（update() 每次一步；乘性 0.9995 到下限 0.05）---- */
    {
        Dqn::Config cfg = makeConfig();
        Dqn c(cfg, makeAdam(1e-2f));
        fillBatch(c, makeRows(), 0x300u, 0.0f);
        const float e0 = c.getEpsilon();
        c.update();
        const float e1 = c.getEpsilon();
        std::printf("    ε 步进: %.9g -> %.9g (乘性 %.6g)\n", (double)e0, (double)e1,
                    (double)cfg.epsilonDecay);
        CHECK(e1 == e0 * cfg.epsilonDecay);
        /* 一路衰减到下限 */
        for (int i = 0; i < 30000; ++i) { c.decayEpsilon(); }
        std::printf("    衰减到底: ε = %.9g (下限 %.6g)\n", (double)c.getEpsilon(),
                    (double)cfg.epsilonEnd);
        CHECK(c.getEpsilon() == cfg.epsilonEnd);
    }
}

/* ============================================================================
 *  [E] FD 闸门: 价值网络的参数梯度 vs 中心差分 (double 域)
 * ============================================================================ */
static void testFdGrad()
{
    std::printf("\n[E] FD 闸门: Q 网络参数梯度 vs 中心差分 (double 域, eps=1e-6)\n");
    Dqn::Config cfg = makeConfig();
    cfg.targetSyncEvery = 1000;   /* 本次只走一步, 不让 Polyak 掺进来 */
    Dqn dqn(cfg, makeAdam(1e-2f));
    boostTargetColumn(dqn, 4, 10.0f);   /* 目标 ≠ 在线 (见 boostTargetColumn 的口径说明) */
    const std::vector<RowSpec> rows = makeRows();
    fillBatch(dqn, rows, 0x100u, 0.0f);

    const std::vector<double> flat0 = paramFlat(dqn.params());
    RefNet net;
    net.setFlat(flat0);
    const RefBatch rb = readRefBatch(dqn.batch());
    CHECK(rb.rows() == (int)rows.size());

    const UpdateStats st = dqn.update();
    /* 目标 y 是常数（不含在线权重）: 直接取实现算出来的那份，FD 只对 Q(s,a) 求导 */
    const std::vector<float> y = dqn.lastTdTargets();
    const std::vector<double> implG = snapshotFlat(dqn.gradSnapshot());

    /*
     *  参考值函数 (double): L(w) = (1/B)·Σ_r (Q_w(s_r, a_r) − y_r)²
     *  —— 与 `loss::Mse` + "(r, action_r) 为 1 的掩码" **同口径**（归约分母 = B）。
     */
    const int B = rb.rows();
    auto refLoss = [&](const std::vector<double> &w) {
        RefNet n2;
        n2.setFlat(w);
        double acc = 0.0;
        for (int r = 0; r < B; ++r) {
            std::vector<double> z;
            n2.forwardRow(rb.s[(std::size_t)r], z);
            const double q = z[(std::size_t)rb.action[(std::size_t)r]];
            const double resid = q - (double)y[(std::size_t)r];
            acc += resid * resid;
        }
        return acc / (double)B;
    };

    compareValue("[E1] loss 实现 vs double 参考值函数", (double)st.loss, refLoss(flat0), 1e-5);

    std::vector<double> base = flat0;
    const std::vector<double> fd = centralDiffRef(refLoss, base, 1e-6);
    std::printf("    参数布局: W1(%d×%d) | b1(%d) | W2(%d×%d) | b2(%d), 共 %zu 个元素\n", kHidden,
                kIn, kHidden, kAct, kHidden, kAct, implG.size());
    compareVec("[E2] Dqn 的解析梯度 vs 中心差分", implG, fd, 1e-3);

    /* 梯度的全局范数与读数同源 */
    double acc = 0.0;
    for (std::size_t i = 0; i < fd.size(); ++i) { acc += fd[i] * fd[i]; }
    const double fdNorm = std::sqrt(acc);
    double accImpl = 0.0;
    for (std::size_t i = 0; i < implG.size(); ++i) { accImpl += implG[i] * implG[i]; }
    std::printf("    [E3] gradNorm 读数 %.9g vs 快照 L2 %.9g vs 差分 L2 %.9g\n",
                (double)st.gradNorm, std::sqrt(accImpl), fdNorm);
    compareValue("[E3] gradNorm vs 快照 L2", (double)st.gradNorm, std::sqrt(accImpl), 1e-6);
    compareValue("[E4] 梯度 L2 vs 差分 L2", std::sqrt(accImpl), fdNorm, 1e-3);

    /* 优化器真的走了一步 */
    const std::vector<double> flat1 = paramFlat(dqn.params());
    int moved = 0;
    for (std::size_t i = 0; i < flat0.size(); ++i) {
        if (flat0[i] != flat1[i]) { ++moved; }
    }
    bool gradsZero = true;
    for (const Tensor *g : dqn.grads()) {
        for (int64_t i = 0; i < g->numel(); ++i) {
            if (g->data()[i] != 0.0f) { gradsZero = false; }
        }
    }
    std::printf("    优化器步进: %d/%zu 个参数元素改变; 梯度已清零=%d\n", moved, flat0.size(),
                (int)gradsZero);
    CHECK(moved > 0);
    CHECK(gradsZero);

    /* 端到端 sanity: 目标固定（τ=0 且不触发同步）时, 同一批连训损失必须下降 */
    {
        Dqn::Config c2 = makeConfig();
        c2.targetSyncEvery = 1000000;
        Dqn d2(c2, makeAdam(1e-2f));
        boostTargetColumn(d2, 4, 10.0f);
        fillBatch(d2, makeRows(), 0x100u, 0.0f);
        const double first = (double)d2.update().loss;
        double cur = first;
        for (int e = 0; e < 40; ++e) { cur = (double)d2.update().loss; }
        std::printf("    同一批 41 轮 (目标网络不动): 损失 %.6f -> %.6f\n", first, cur);
        CHECK(cur < first);
    }

    /* Huber 口径: δ 由构造参数注入（不是硬编码）—— 与 double 标量 Huber 参考比 */
    {
        Dqn::Config c3 = makeConfig();
        c3.loss = Dqn::LossKind::Huber;
        c3.huberDelta = 0.25f;
        Dqn d3(c3, makeAdam(1e-2f));
        boostTargetColumn(d3, 4, 10.0f);
        fillBatch(d3, makeRows(), 0x100u, 0.0f);
        const std::vector<double> f3 = paramFlat(d3.params());
        RefNet n3, t3;
        n3.setFlat(f3);
        t3.setFlat(paramFlat(d3.targetParams()));
        const RefBatch rb3 = readRefBatch(d3.batch());

        const UpdateStats s3 = d3.update();
        CHECK(std::string(d3.loss().name()) == "Huber");
        CHECK(s3.valueLoss == s3.loss);

        /* double 参考: Huber 值 + 各自的 y (用与 [A] 同一条标量参考) */
        double huberSum = 0.0, mseSum = 0.0;
        const double delta = (double)c3.huberDelta;
        for (int r = 0; r < rb3.rows(); ++r) {
            std::vector<double> z, zt;
            n3.forwardRow(rb3.s[(std::size_t)r], z);
            t3.forwardRow(rb3.ns[(std::size_t)r], zt);
            const int aStar = refMaskedArgmax(zt, rb3.nextLegal[(std::size_t)r]);
            const double v = aStar < 0 ? 0.0 : zt[(std::size_t)aStar];
            const double y = (double)refTdTarget(rb3.reward[(std::size_t)r], (float)v, kGamma,
                                               rb3.done[(std::size_t)r] != 0,
                                               rb3.truncated[(std::size_t)r] != 0,
                                               rb3.hasNext[(std::size_t)r] != 0);
            const double resid = z[(std::size_t)rb3.action[(std::size_t)r]] - y;
            const double a = std::fabs(resid);
            huberSum += (a <= delta) ? 0.5 * resid * resid : delta * (a - 0.5 * delta);
            mseSum += resid * resid;
        }
        const double huberRef = huberSum / (double)rb3.rows();
        const double mseRef = mseSum / (double)rb3.rows();
        compareValue("[E5] Huber(δ=0.25) loss 实现 vs double 参考", (double)s3.loss, huberRef, 1e-5);
        std::printf("    [E6] 区分力: 同一条批用 MSE 口径会是 %.9g (Huber %.9g, δ=%.3g) ⇒ "
                    "δ 确实进了损失\n",
                    mseRef, huberRef, delta);
        CHECK(std::fabs(mseRef - huberRef) > 1e-6);   /* δ 若被硬编码成 1.0, 这两个数会不同 */
    }
}

/* ============================================================================
 *  [F] 深拷贝闸门: 目标张量与网络前向输出互不串
 * ============================================================================ */
static void testDeepCopy()
{
    std::printf("\n[F] 深拷贝闸门 (TD 目标不许写进前向输出 —— v1 陷阱第 1 条)\n");
    Dqn dqn(makeConfig(), makeAdam(1e-2f));
    boostTargetColumn(dqn, 4, 10.0f);
    fillBatch(dqn, makeRows(), 0x100u, 0.0f);
    const UpdateStats st = dqn.update();

    const Tensor &q = dqn.lastQ();
    const Tensor &tgt = dqn.lastLossTarget();
    std::printf("    前向输出 shape=(%d,%d) numel=%lld; 目标矩阵 numel=%lld\n", q.shape()[0],
                q.shape()[1], (long long)q.numel(), (long long)tgt.numel());
    CHECK(q.numel() == tgt.numel());
    const bool shared = tgt.sharesStorageWith(q);
    std::printf("    [F1] 目标矩阵与前向输出**共用 storage**=%d (必须 0)\n", (int)shared);
    CHECK(!shared);

    /* F2: 梯度确实非零（若目标写进了前向输出, 残差恒 0 ⇒ 梯度恒 0） */
    double gmax = 0.0;
    for (const Tensor &g : dqn.gradSnapshot()) {
        for (int64_t i = 0; i < g.numel(); ++i) {
            const double v = std::fabs((double)g.data()[i]);
            if (v > gmax) { gmax = v; }
        }
    }
    std::printf("    [F2] 梯度快照里 max|g| = %.9g, loss = %.9g\n", gmax, (double)st.loss);
    CHECK(gmax > 0.0);
    CHECK(st.loss > 0.0f);

    /* F3: 目标矩阵里只有"实际动作"那一格被改过 —— 其余格子必须与前向输出逐位相同 */
    {
        const std::vector<int> &acts = dqn.batch().actions();
        bool untouched = true;
        for (int64_t r = 0; r < dqn.batch().size(); ++r) {
            for (int a = 0; a < kAct; ++a) {
                const bool isCell = (a == acts[(std::size_t)r]);
                if (isCell) {
                    if (tgt.at((int)r, a) != dqn.lastTdTargets()[(std::size_t)r]) {
                        untouched = false;
                    }
                } else if (tgt.at((int)r, a) != q.at((int)r, a)) {
                    untouched = false;
                }
            }
        }
        std::printf("    [F3] 目标矩阵只在 (r, action_r) 处不同于前向输出=%d\n", (int)untouched);
        CHECK(untouched);
    }

    /* F4: 反例自检 —— 把 v1 的写法当场复现一遍, 它的梯度必须**逐位为 0** */
    {
        const Tensor states = dqn.batch().states();
        const Tensor qFresh = dqn.net().forward(states);   /* 一次干净的前向 */
        const float *qd = qFresh.data();
        Tensor bad = qFresh;                              /* ❌ v1 的写法: 浅拷贝 */
        const bool badShared = bad.sharesStorageWith(qFresh);
        Tensor cell = Tensor::zeros(qFresh.shape());
        const std::vector<int> &acts = dqn.batch().actions();
        for (int64_t r = 0; r < dqn.batch().size(); ++r) {
            const int a = acts[(std::size_t)r];
            bad.at((int)r, a) = (float)((double)qd[r * kAct + a] + 0.5);   /* 写"TD 目标" */
            cell.at((int)r, a) = 1.0f;
        }
        const RL::loss::Mse mse;
        const Tensor dBad = mse.grad(qFresh, bad, &cell);
        bool allZero = true;
        for (int64_t i = 0; i < dBad.numel(); ++i) {
            if (dBad.data()[i] != 0.0f) { allZero = false; }
        }
        /* 对照: clone() 之后同一操作给出非零梯度 */
        Tensor good = qFresh.clone();
        for (int64_t r = 0; r < dqn.batch().size(); ++r) {
            const int a = acts[(std::size_t)r];
            good.at((int)r, a) = (float)((double)qd[r * kAct + a] + 0.5);
        }
        const Tensor dGood = mse.grad(qFresh, good, &cell);
        bool goodNonZero = false;
        for (int64_t i = 0; i < dGood.numel(); ++i) {
            if (dGood.data()[i] != 0.0f) { goodNonZero = true; }
        }
        std::printf("    [F4] 反例自检: `Tensor bad = q; bad[i]=目标` 共用 storage=%d, "
                    "梯度逐位为 0=%d; 换成 clone() 后梯度非零=%d\n",
                    (int)badShared, (int)allZero, (int)goodNonZero);
        CHECK(badShared);
        CHECK(allZero);       /* 这就是"学习完全失效且不报错"的现场 */
        CHECK(goodNonZero);   /* 闸门确实能区分两种写法 */
    }

    /* F5: 批里的 nextValue 与 V(s') 是同一份（update 会把重算值写回批） */
    {
        const std::vector<float> &nv = dqn.batch().nextValues();
        const std::vector<float> &vb = dqn.lastBootstrapValues();
        int differs = 0;
        for (std::size_t r = 0; r < nv.size(); ++r) {
            if (nv[r] != vb[r]) { ++differs; }
        }
        std::printf("    [F5] 批里 nextValue 与 bootstrapValues 不同的行数=%d (期望 0)\n", differs);
        CHECK(differs == 0);
    }
}

/* ============================================================================
 *  [G] paramCount: 在线网络 vs 手工装配逐项相等; targetParams 同形同数
 * ============================================================================ */
static void testParamCount()
{
    std::printf("\n[G] paramCount vs 手工装配 (逐张量 + 元素数 + 权重逐位)\n");
    Dqn dqn(makeConfig(), makeAdam(1e-2f));

    /* 手工装配: 同一个种子方案 (第 0 层 seed, 第 2 层 seed + 1) —— 与 dqn.h 的 buildNet 同契约 */
    RL::layers::Sequential manual;
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        new RL::layers::Linear(kIn, kHidden, true, kSeed)));
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        RL::layers::makeActivation(RL::layers::ActKind::Tanh)));
    manual.add(std::unique_ptr<RL::layers::iLayer>(
        new RL::layers::Linear(kHidden, kAct, true, kSeed + 1u)));

    const int64_t manualCount =
        (int64_t)(kHidden * kIn + kHidden) + (int64_t)(kAct * kHidden + kAct);
    std::printf("    paramCount: Dqn=%lld, 手工装配=%lld, 手写公式=%lld; 目标网络=%lld\n",
                (long long)dqn.paramCount(), (long long)manual.paramCount(),
                (long long)manualCount, (long long)dqn.targetParamCount());
    CHECK(dqn.paramCount() == manual.paramCount());
    CHECK(dqn.paramCount() == manualCount);
    CHECK(dqn.targetParamCount() == dqn.paramCount());

    std::vector<Tensor *> bp = dqn.params();
    std::vector<Tensor *> mp = manual.params();
    std::vector<Tensor *> tp = dqn.targetParams();
    std::printf("    参数张量个数: Dqn=%zu, 手工=%zu, 目标=%zu (期望 4: W1,b1,W2,b2)\n", bp.size(),
                mp.size(), tp.size());
    CHECK(bp.size() == 4);
    CHECK(bp.size() == mp.size());
    CHECK(tp.size() == bp.size());

    const char *names[4] = {"W1", "b1", "W2", "b2"};
    const int expect[4] = {kHidden * kIn, kHidden, kAct * kHidden, kAct};
    bool sameShape = true, sameValues = true, targetSameShape = true, gradAligned = true;
    int64_t sum = 0;
    for (std::size_t i = 0; i < bp.size() && i < mp.size(); ++i) {
        std::printf("      [%zu] %s: Dqn=%lld 元素, 手工=%lld, 目标=%lld, 期望=%d\n", i,
                    i < 4 ? names[i] : "?", (long long)bp[i]->numel(),
                    (long long)mp[i]->numel(), (long long)tp[i]->numel(), i < 4 ? expect[i] : -1);
        if (bp[i]->numel() != mp[i]->numel()) { sameShape = false; }
        if (i < 4 && bp[i]->numel() != (int64_t)expect[i]) { sameShape = false; }
        if (tp[i]->numel() != bp[i]->numel()) { targetSameShape = false; }
        if (!bitwiseSame(*bp[i], *mp[i])) { sameValues = false; }
        if (dqn.grads()[i]->numel() != bp[i]->numel()) { gradAligned = false; }
        sum += bp[i]->numel();
    }
    std::printf("    元素数之和=%lld (手写公式 %lld), 形状逐项相同=%d, 权重逐位相同=%d, "
                "目标网络同形=%d, grads 同序同长=%d\n",
                (long long)sum, (long long)manualCount, (int)sameShape, (int)sameValues,
                (int)targetSameShape, (int)gradAligned);
    CHECK(sameShape);
    CHECK(sameValues);
    CHECK(targetSameShape);
    CHECK(gradAligned);
    CHECK(sum == manualCount);

    /* hidden = 0 的退化配置: 单个 Linear */
    Dqn::Config flat = makeConfig();
    flat.hidden = 0;
    Dqn df(flat, makeAdam(1e-2f));
    std::printf("    hidden=0: paramCount=%lld (期望 %d), 张量数=%zu\n",
                (long long)df.paramCount(), kIn * kAct + kAct, df.params().size());
    CHECK(df.paramCount() == (int64_t)(kIn * kAct + kAct));
    CHECK(df.params().size() == 2);
    CHECK(df.targetParamCount() == df.paramCount());
}

/* ============================================================================
 *  [H] 响亮失败
 * ============================================================================ */
static void testErrors()
{
    std::printf("\n[H] 响亮失败 (空批 / 维度不符 / 非法 γ / 非法 ε / 非法 τ / 非法 δ)\n");
    {
        Dqn::Config bad = makeConfig();
        bad.inDim = 0;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.actionDim = 0;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.hidden = -1;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.gamma = 2.0f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.gamma = -0.5f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.tau = 1.5f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.targetSyncEvery = 0;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.epsilonStart = std::nanf("");
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.epsilonEnd = 1.5f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.epsilonDecay = 0.0f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.epsilonSchedule = Dqn::EpsilonSchedule::Linear;   /* 没给 steps */
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        bad = makeConfig();
        bad.loss = Dqn::LossKind::Huber;
        bad.huberDelta = 0.0f;
        CHECK_THROWS(Dqn(bad, makeAdam(1e-2f)), std::invalid_argument);
        CHECK_THROWS(Dqn(makeConfig(), nullptr), std::invalid_argument);
        CHECK_THROWS(DoubleDqn(makeConfig(), nullptr), std::invalid_argument);
    }

    Dqn dqn(makeConfig(), makeAdam(1e-2f));
    CHECK_THROWS(dqn.update(), std::logic_error);   /* 空批 */

    /* 状态维度不符 */
    {
        Tensor x(Shape{kIn + 1});
        fillDeterministic(x, 0x1u, 0.0f, 1.0f);
        RL::alg::Rng rng(1u);
        CHECK_THROWS(dqn.act(x, nullptr, rng), std::invalid_argument);
        Sample s;
        s.setState(x);
        s.setTargetAction(0);
        CHECK_THROWS(dqn.batch().add(s), std::invalid_argument);
    }

    /* 掩码宽度不符 (act 与 batch 两处都要抛) */
    {
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x2u, 0.0f, 1.0f);
        RL::facilities::MaskBits wrong(kAct + 2);
        wrong.set(0, true);
        RL::alg::Rng rng(1u);
        CHECK_THROWS(dqn.act(x, &wrong, rng), std::invalid_argument);
        Sample s;
        s.setState(x);
        s.setTargetAction(0);
        s.setLegalIndices(std::vector<int>{0}, kAct + 2);
        CHECK_THROWS(dqn.batch().add(s), std::invalid_argument);
        /* nextLegal 的宽度也要查 (拿错位置的合法性会算错 TD 目标) */
        Sample s2;
        s2.setState(x);
        s2.setTargetAction(0);
        Tensor nx(Shape{kIn});
        fillDeterministic(nx, 0x3u, 0.0f, 1.0f);
        s2.setNextState(nx);
        s2.setNextLegalIndices(std::vector<int>{0}, kAct + 1);
        CHECK_THROWS(dqn.batch().add(s2), std::invalid_argument);
    }

    /* 非法 ε */
    CHECK_THROWS(dqn.setEpsilon(1.5f), std::invalid_argument);
    CHECK_THROWS(dqn.setEpsilon(-0.1f), std::invalid_argument);
    CHECK_THROWS(dqn.setEpsilon(std::nanf("")), std::invalid_argument);
    std::printf("    非法 ε 被拒后 ε 仍是 %.6g\n", (double)dqn.getEpsilon());
    CHECK(dqn.getEpsilon() == 1.0f);

    /* 样本没带 action ⇒ update 响亮失败（不能静默拿 0 当动作） */
    {
        Dqn d2(makeConfig(), makeAdam(1e-2f));
        Sample s;
        Tensor x(Shape{kIn});
        fillDeterministic(x, 0x4u, 0.0f, 1.0f);
        s.setState(x);
        s.action = -1;
        s.setTargetSparse(std::vector<int>{0}, std::vector<float>{1.0f});
        CHECK(d2.batch().add(s) == 0);   /* 稀疏目标让它进批 */
        CHECK_THROWS(d2.update(), std::logic_error);
    }

    /* Batch 的 setNextValues 长度自检 */
    {
        Dqn d3(makeConfig(), makeAdam(1e-2f));
        fillBatch(d3, makeRows(), 0x100u, 0.0f);
        CHECK_THROWS(d3.batch().setNextValues(std::vector<float>(2, 0.0f)), std::invalid_argument);
        d3.batch().setNextValue(0, 1.5f);
        CHECK(d3.batch().nextValues()[0] == 1.5f);
        CHECK_THROWS(d3.batch().setNextValue(99, 0.0f), std::out_of_range);
    }
}

/* ============================================================================
 *  [I] 反例闸门: alg/ 里不许出现游戏维度常量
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

static bool isIdentChar(char c) { return std::isalnum((unsigned char)c) != 0 || c == '_'; }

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
    std::printf("\n[I] 反例闸门: 本轮新增的两个文件里不含游戏维度常量\n");
    const std::vector<std::string> banned{"4096", "1280", "64", "8100"};
    std::printf("    禁用清单: 4096 / 1280 / 64 / 8100 (独立十进制整数)\n");
    const char *mine[2] = {"test/fixtures/alg/dqn.h", "test/fixtures/alg/double_dqn.h"};
    int total = 0;
    for (int i = 0; i < 2; ++i) {
        const std::string p = sourcePath(mine[i]);
        const int hits = scanForBanned(p, banned);
        std::printf("    %s -> 命中 %d (必须 0)\n", p.c_str(), hits);
        total += hits;
    }
    CHECK(total == 0);

    /*
     *  既有 `selfplay.h`（A1 之前就在 alg/ 里）的命中数**不新增**。
     *  基线是 4（2026-12 实测: 注释里的 4096/8100 + 两个配置默认值 64）。
     *  它不属于本轮改动范围 —— 但读数必须打出来，否则"闸门悄悄放行"。
     */
    const std::string sp = sourcePath("src/alg/selfplay.h");
    const int spHits = scanForBanned(sp, banned, true);
    std::printf("    既有 selfplay.h -> 命中 %d (基线 4, 只许不新增)\n", spHits);
    CHECK(spHits == 4);

    /* 扫描器自检: 用必然出现的词扫自己的两个文件, 必须 > 0 */
    {
        const int selfHits = scanForBanned(sourcePath(mine[0]),
                                          std::vector<std::string>{"namespace", "include"}, true);
        std::printf("    自检(应 >0): 用 namespace/include 扫 dqn.h -> 命中 %d\n", selfHits);
        CHECK(selfHits > 0);
    }
    /* 自检 2: 用禁用清单扫**本测试文件**（里面就写着这些常量）必须命中 */
    {
        const int probe = scanForBanned(sourcePath("test/test_rlcore_dqn.cpp"),
                                        std::vector<std::string>{"8100"}, true);
        std::printf("    自检 2(应 >0): 用 8100 扫本文件 -> 命中 %d\n", probe);
        CHECK(probe > 0);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::alg 1-step DQN + Double DQN (目标网络 / Polyak / ε-greedy) [A2] ====\n");
    testTdTarget();
    testPolyak();
    testDoubleDqnDifference();
    testEpsilonGreedy();
    testFdGrad();
    testDeepCopy();
    testParamCount();
    testErrors();
    testNoGameConstants();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
