/*
 * ============================================================================
 *  rlcore/layers/composite/policy_value.h - "骨干 + 策略/价值/升变头" 的组装类
 * ============================================================================
 *
 *  为什么需要这一层（D2'）：国际象棋的 8 个保留 agent 里，**MLP / Transformer /
 *  MoE / SeqTransformer** 四种都走 `nn/legacy` 的 `rlcore::nn::INet`（老棋 Net，
 *  已标 deprecated）。要把 legacy 删掉（台账 C8），就得先把"骨干 + 三头"这套组装
 *  在 rlcore 的框架类上**重做一遍并逐位对拍**。本文件是这件事的第一块：
 *
 *      `iPolicyValueNet`  —— 多输出的网络契约（不是 `iLayer`：iLayer 的 forward 是
 *                            单输入单输出，装不下 policy+value+promo 三头）
 *      `MlpPolicyValue`   —— 与 legacy `MLPNet` 同构（Linear+Gelu ×2 → 三头）
 *
 *  形状约定（行主序批）：x (B,in) → policy (B,actionDim) / value (B,1) / promo (B,promoDim)。
 *  legacy 是"一次一个样本"（`forward(const float* feat, ...)`）；这里一次支持整批，
 *  B=1 时与 legacy 逐元素可比（对拍测试 `test_rlcore_composite.cpp` 就是这么做的）。
 *
 *  **与 legacy 的权重顺序一致**：`params()` 的顺序 = l1(w,b), l2(w,b), policy(w,b),
 *  value(w,b), promo(w,b)。`flattenParamsInto` / `loadParamsFromFlat` 两个自由函数
 *  正是为"把旧检查点原样搬进来"准备的 —— 顺序错了会静默算出另一张网，所以
 *  对拍测试里除了比数值，还比 `paramCount()` 与每个张量的形状。
 *
 *  ⚠ 本类**不含任何游戏常量**（规则 9）：inDim / hiddenDim / actionDim / promoDim
 *  全部由构造参数注入；promoDim = 0 表示没有升变头（与 legacy 的 `usePromoHead` 等价）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_COMPOSITE_POLICY_VALUE_H
#define RLCORE_LAYERS_COMPOSITE_POLICY_VALUE_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "linalg/unary.h"

namespace RL {
namespace layers {

/* 一次前向的三个输出（promo 为空张量 = 无升变头） */
struct PolicyValueOut
{
    Tensor policy;   /* (B, actionDim) —— **未过 softmax** 的 logits */
    Tensor value;    /* (B, 1) —— 已过 tanh，落在 (-1,1) */
    Tensor promo;    /* (B, promoDim) 或空 */
};

/* 多输出网络契约（算法 / 搜索 / 自对弈只认这一层） */
class iPolicyValueNet
{
public:
    virtual ~iPolicyValueNet() = default;

    virtual const char *name() const = 0;
    virtual int64_t paramCount() const = 0;

    /* x (B, in) → 三头输出；内部缓存中间量供 backward 用 */
    virtual PolicyValueOut forward(const Tensor &x) = 0;
    /*
     *  梯度：dPolicy (B,actionDim)、dValue (B,1)（**未过 tanh** 的 dL/d(valueRaw)）、
     *  dPromo（可为空张量 = 该头不参与损失）。返回 dX (B,in)。
     *  参数梯度**累加**（一次训练步内先 zeroGrad），与 `iLayer` 同口径。
     */
    virtual Tensor backward(const Tensor &dPolicy, const Tensor &dValue,
                            const Tensor &dPromo) = 0;

    virtual std::vector<Tensor *> params() = 0;
    virtual const std::vector<Tensor *> &grads() const = 0;
    virtual void zeroGrad() = 0;
};

/* ---------------- 扁平参数的桥（老检查点 / INet 兼容用） ---------------- */

/* 按给定顺序把每个张量的元素拷进 out（调用方负责 out 足够长） */
inline void flattenParamsInto(const std::vector<Tensor *> &ps, float *out)
{
    std::size_t off = 0;
    for (const Tensor *p : ps) {
        if (!p->valid() || !p->isContiguous()) {
            throw std::logic_error("RL::layers::flattenParamsInto: 参数张量必须是连续的");
        }
        const float *src = p->data();
        const int64_t n = p->numel();
        for (int64_t i = 0; i < n; ++i) { out[off + (std::size_t)i] = src[i]; }
        off += (std::size_t)n;
    }
}

/* 从扁平缓冲按同一顺序写回各参数张量 */
inline void loadParamsFromFlat(const std::vector<Tensor *> &ps, const float *src)
{
    std::size_t off = 0;
    for (Tensor *p : ps) {
        if (!p->valid() || !p->isContiguous()) {
            throw std::logic_error("RL::layers::loadParamsFromFlat: 参数张量必须是连续的");
        }
        float *dst = p->data();
        const int64_t n = p->numel();
        for (int64_t i = 0; i < n; ++i) { dst[i] = src[off + (std::size_t)i]; }
        p->markMutated();
        off += (std::size_t)n;
    }
}

inline int64_t flatParamCount(const std::vector<Tensor *> &ps)
{
    int64_t n = 0;
    for (const Tensor *p : ps) { n += p->numel(); }
    return n;
}

/* ==========================================================================
 *  MlpPolicyValue - 与 legacy `MLPNet` 同构：
 *
 *      h1     = gelu(x·W1ᵀ + b1)
 *      h2     = gelu(h1·W2ᵀ + b2)
 *      policy = h2·Wpᵀ + bp          （未过 softmax）
 *      value  = tanh(h2·Wvᵀ + bv)
 *      promo  = h2·Wrᵀ + br          （promoDim = 0 时无此项）
 * ========================================================================== */
class MlpPolicyValue : public iPolicyValueNet
{
public:
    MlpPolicyValue(int inDim, int hiddenDim, int actionDim, int promoDim = 0,
                   unsigned seed = 0u)
        : m_in(inDim), m_hidden(hiddenDim), m_act(actionDim), m_promo(promoDim),
          m_l1(inDim, hiddenDim, true, seed ? seed : 1u),
          m_l2(hiddenDim, hiddenDim, true, seed ? seed + 7919u : 7919u),
          m_policy(hiddenDim, actionDim, true, seed ? seed + 104729u : 104729u),
          m_value(hiddenDim, 1, true, seed ? seed + 1299709u : 1299709u),
          m_promoLayer(promoDim > 0 ? hiddenDim : 1, promoDim > 0 ? promoDim : 1, true,
                       seed ? seed + 15485863u : 15485863u)
    {
        if (inDim <= 0 || hiddenDim <= 0 || actionDim <= 0) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue: 维度必须为正");
        }
        if (promoDim < 0) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue: promoDim 不能为负");
        }
        rebuildParamLists();
    }

    const char *name() const override { return "MlpPolicyValue"; }

    int inDim() const { return m_in; }
    int hiddenDim() const { return m_hidden; }
    int actionDim() const { return m_act; }
    int promoDim() const { return m_promo; }

    int64_t paramCount() const override
    {
        int64_t n = m_l1.paramCount() + m_l2.paramCount() + m_policy.paramCount() +
                    m_value.paramCount();
        if (m_promo > 0) { n += m_promoLayer.paramCount(); }
        return n;
    }

    PolicyValueOut forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "MlpPolicyValue::forward");
        if ((int)x.shape()[1] != m_in) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue::forward: 输入列数 " +
                                        std::to_string((long long)x.shape()[1]) + " != inDim " +
                                        std::to_string(m_in));
        }
        m_x = x.isContiguous() ? x : x.contiguous();
        m_h1 = m_gelu1.forward(m_l1.forward(m_x));
        m_h2 = m_gelu2.forward(m_l2.forward(m_h1));

        PolicyValueOut out;
        out.policy = m_policy.forward(m_h2);
        out.value = m_value.forward(m_h2);
        linalg::tanhTo(out.value);
        m_valueOut = out.value;                    /* 反向要 tanh 的输出 */
        if (m_promo > 0) { out.promo = m_promoLayer.forward(m_h2); }
        return out;
    }

    Tensor backward(const Tensor &dPolicy, const Tensor &dValue, const Tensor &dPromo) override
    {
        if (!m_x.valid()) {
            throw std::logic_error("RL::layers::MlpPolicyValue::backward: 先 forward");
        }
        const int B = (int)m_x.shape()[0];
        detail::requireInput(dPolicy, 2, "MlpPolicyValue::backward(dPolicy)");
        detail::requireInput(dValue, 2, "MlpPolicyValue::backward(dValue)");
        if ((int)dPolicy.shape()[0] != B || (int)dPolicy.shape()[1] != m_act) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue::backward: dPolicy 形状不符");
        }
        if ((int)dValue.shape()[0] != B || (int)dValue.shape()[1] != 1) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue::backward: dValue 必须是 (B,1)");
        }
        const Tensor dPc = dPolicy.isContiguous() ? dPolicy : dPolicy.contiguous();
        const Tensor dVc = dValue.isContiguous() ? dValue : dValue.contiguous();

        /* 值头：先过 tanh'（用 tanh 的**输出**），再穿 Linear */
        Tensor dVraw = Tensor::zeros(Shape{B, 1});
        linalg::tanhBackwardTo(dVraw, m_valueOut, dVc);

        Tensor dH2 = m_policy.backward(dPc);
        accumulateInto(dH2, m_value.backward(dVraw));
        if (m_promo > 0) {
            if (dPromo.valid()) {
                detail::requireInput(dPromo, 2, "MlpPolicyValue::backward(dPromo)");
                if ((int)dPromo.shape()[0] != B || (int)dPromo.shape()[1] != m_promo) {
                    throw std::invalid_argument(
                        "RL::layers::MlpPolicyValue::backward: dPromo 形状不符");
                }
                const Tensor dPr = dPromo.isContiguous() ? dPromo : dPromo.contiguous();
                accumulateInto(dH2, m_promoLayer.backward(dPr));
            } else {
                /* 该头不参与本步损失：仍需把它的参数梯度写 0 贡献（不是漏项），
                   否则"这一批里恰好没升变"会让升变头梯度残留上一批的值。 */
                const Tensor zero = Tensor::zeros(Shape{B, m_promo});
                accumulateInto(dH2, m_promoLayer.backward(zero));
            }
        }

        const Tensor dH1 = m_l2.backward(m_gelu2.backward(dH2));
        return m_l1.backward(m_gelu1.backward(dH1));
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        m_l1.zeroGrad();
        m_l2.zeroGrad();
        m_policy.zeroGrad();
        m_value.zeroGrad();
        if (m_promo > 0) { m_promoLayer.zeroGrad(); }
    }

    /* 分层访问（日志 / 对拍定位用） */
    Linear &l1() { return m_l1; }
    Linear &l2() { return m_l2; }
    Linear &policyHead() { return m_policy; }
    Linear &valueHead() { return m_value; }
    Linear &promoHead() { return m_promoLayer; }

private:
    static void accumulateInto(Tensor &dst, const Tensor &src)
    {
        if (dst.numel() != src.numel()) {
            throw std::invalid_argument("RL::layers::MlpPolicyValue: 梯度形状不符");
        }
        float *dp = dst.data();
        const float *sp = src.data();
        for (int64_t i = 0; i < dst.numel(); ++i) { dp[i] += sp[i]; }
    }

    /* 参数/梯度表：顺序 = l1(w,b), l2(w,b), policy(w,b), value(w,b), [promo(w,b)]，
       与 legacy `MLPNet` 的 appendTo 顺序逐项一致（旧检查点可直接搬）。 */
    void rebuildParamLists()
    {
        m_params.clear();
        m_grads.clear();
        const std::vector<Tensor *> l1p = m_l1.params();
        const std::vector<Tensor *> l2p = m_l2.params();
        const std::vector<Tensor *> pp = m_policy.params();
        const std::vector<Tensor *> vp = m_value.params();
        for (Tensor *t : l1p) { m_params.push_back(t); }
        for (Tensor *t : l2p) { m_params.push_back(t); }
        for (Tensor *t : pp) { m_params.push_back(t); }
        for (Tensor *t : vp) { m_params.push_back(t); }
        if (m_promo > 0) {
            const std::vector<Tensor *> rp = m_promoLayer.params();
            for (Tensor *t : rp) { m_params.push_back(t); }
        }
        for (Tensor *t : m_l1.grads()) { m_grads.push_back(t); }
        for (Tensor *t : m_l2.grads()) { m_grads.push_back(t); }
        for (Tensor *t : m_policy.grads()) { m_grads.push_back(t); }
        for (Tensor *t : m_value.grads()) { m_grads.push_back(t); }
        if (m_promo > 0) {
            for (Tensor *t : m_promoLayer.grads()) { m_grads.push_back(t); }
        }
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::MlpPolicyValue: 参数/梯度表长度不一致");
        }
    }

    int m_in = 0, m_hidden = 0, m_act = 0, m_promo = 0;
    Linear m_l1, m_l2, m_policy, m_value, m_promoLayer;
    /* ⚠ 这里必须是 **GeluErf**：legacy `MLPNet` 用的是精确 erf
       （`nn_tensor.cpp:190`），而 `layers::Gelu` 是 tanh 近似（差 4.73e-4 @x=2.7）。
       用错那个会让对拍容差被迫放宽到 1e-3，闸门就失去意义了。 */
    GeluErf m_gelu1, m_gelu2;

    Tensor m_x, m_h1, m_h2, m_valueOut;
    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_COMPOSITE_POLICY_VALUE_H
