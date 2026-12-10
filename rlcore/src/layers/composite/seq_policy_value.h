/*
 * ============================================================================
 *  rlcore/layers/composite/seq_policy_value.h - 序列骨干（Transformer / MoE）+ 三头
 * ============================================================================
 *
 *  D2' 第 2–3 步：与 `nn/legacy` 的 `TransformerNet<kMoE>` 同构的组装类，kMoE=false
 *  是国际象棋的 `--backbone transformer`、true 是 `--backbone moe`。规格与风险清单见
 *  `docs/composite_backbones_spec_2026_12.md`。
 *
 *  共用骨架（`SeqPolicyValueBase`，只是块类型不同 —— 规则 9 的"变体靠类/模板参数，
 *  而不是在同一段代码里堆分支"）:
 *      tok   : feat 的前 tokFeat 个平面（plane-major）→ (squares, tokFeat)
 *      t     = tok·embTokᵀ + posEmb               (squares, dim)
 *      cls   = aux·embClsᵀ                         (1, dim)
 *      x     = [t ; cls]                           (squares+1, dim)
 *      每层  : x = x + attn(LN1(x)) ;  x = x + ffn(LN2(x))
 *      收尾  : LN_final → 池化 **CLS 行** → policy / value=tanh / promo
 *
 *  两块 FFN 的区别（也就是"为什么分两个类"）:
 *    * `FfnGeluErf`      : 稠密 FFN（Linear→GeluErf→Linear），参数 w1,b1,w2,b2
 *    * `MoeFfnGeluErf`   : top-k 路由的多专家 FFN，**门控权重按 legacy 重归一化**
 *                          `w = g_i / Σ_{k∈topK} g_k`（框架的 `layers::Moe` 与
 *                          `TokenMoEFFN` 都不归一 —— 直接复用会差 20–40% 且不报错）；
 *                          另带 Switch-Transformer 的负载均衡损失 `L = E·Σ f_i·P_i`
 *                          与其**逐 token 精确**梯度
 *
 *  三条必须照抄、否则与旧权重/旧曲线不可比的细节：
 *    1. **只吃前 tokFeat 个平面**（legacy `kTokFeat = 13`，`nn_net.cpp:1100`）；
 *    2. **GELU 是精确 erf 版**（`layers::GeluErf`，不是 `layers::Gelu` 的 tanh 近似，
 *       两者差 4.73e-4 @x=2.7）；
 *    3. **注意力是双向的**（`setCausal(false)`）：编码器，不是解码器。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_COMPOSITE_SEQ_POLICY_VALUE_H
#define RLCORE_LAYERS_COMPOSITE_SEQ_POLICY_VALUE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/composite/policy_value.h"
#include "layers/layer.h"
#include "layers/layernorm.h"
#include "layers/linear.h"
#include "layers/mha.h"
#include "linalg/elementwise.h"
#include "linalg/gemm.h"
#include "linalg/unary.h"

namespace RL {
namespace layers {

namespace composite_detail {

/* out = a + b（同形；linalg::addTo 是**累加**语义，所以先清零） */
inline Tensor addSame(const Tensor &a, const Tensor &b)
{
    if (a.numel() != b.numel()) {
        throw std::invalid_argument("RL::layers::composite_detail::addSame: 元素数不符");
    }
    Tensor out = Tensor::zeros(a.shape());
    linalg::addTo(out, a, b);
    return out;
}

inline void appendInto(std::vector<Tensor *> &dst, const std::vector<Tensor *> &src)
{
    dst.insert(dst.end(), src.begin(), src.end());
}

/* (B,T,D) ↔ (B*T,D) 的连续视图 */
inline Tensor asRows(const Tensor &x)
{
    const Tensor xc = x.isContiguous() ? x : x.contiguous();
    return xc.view(Shape{xc.shape()[0] * xc.shape()[1], xc.shape()[2]});
}
inline Tensor asCube(const Tensor &rows, const Tensor &like)
{
    return rows.view(Shape{like.shape()[0], like.shape()[1], like.shape()[2]});
}

}  // namespace composite_detail

/* ==========================================================================
 *  FfnGeluErf（Linear → GeluErf → Linear）：legacy `FeedForward` 的同构物
 * ========================================================================== */
class FfnGeluErf
{
public:
    FfnGeluErf(int dim, int hidden, unsigned seed = 0u)
        : m_fc1(dim, hidden, true, seed ? seed : 11u),
          m_fc2(hidden, dim, true, seed ? seed + 7919u : 7919u)
    {
        if (dim <= 0 || hidden <= 0) {
            throw std::invalid_argument("RL::layers::FfnGeluErf: 维度必须为正");
        }
    }

    int64_t paramCount() const { return m_fc1.paramCount() + m_fc2.paramCount(); }
    std::vector<Tensor *> params()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_fc1.params());
        composite_detail::appendInto(out, m_fc2.params());
        return out;
    }
    std::vector<Tensor *> grads()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_fc1.grads());
        composite_detail::appendInto(out, m_fc2.grads());
        return out;
    }
    void zeroGrad()
    {
        m_fc1.zeroGrad();
        m_fc2.zeroGrad();
    }

    Tensor forward(const Tensor &x)
    {
        m_h = m_act.forward(m_fc1.forward(x));
        return m_fc2.forward(m_h);
    }
    Tensor backward(const Tensor &dy) { return m_fc1.backward(m_act.backward(m_fc2.backward(dy))); }

private:
    Linear m_fc1, m_fc2;
    GeluErf m_act;
    Tensor m_h;
};

/* ==========================================================================
 *  MoeFfnGeluErf —— top-k 路由 FFN（**门控权重按 legacy 重归一化**）
 *
 *      gate  = softmax(x·Wgᵀ + bg)                     (每 token 一行)
 *      topK  = 按 gate 降序取 k 个（并列取小下标，与 legacy 的 stable_sort 一致）
 *      w_k   = gate[k] / Σ_{j∈topK} gate[j]            ← legacy 的重归一化
 *      out   = Σ_k w_k · expert_k(x)
 *
 *  负载均衡（Switch Transformer）:  L = E·Σ_i f_i·P_i
 *      f_i = 该专家被选中的槽位占比（离散量，反向当常数）
 *      P_i = 门概率的 token 平均
 *  完全均匀时 L = 1；全塌到一个专家时 L → E。既是损失也是**读数**。
 *  梯度口径照 legacy `MoEFFN::loadBalanceGrad`（逐 token 精确，不是批均值近似）。
 * ========================================================================== */
class MoeFfnGeluErf
{
public:
    MoeFfnGeluErf(int dim, int hidden, int experts, int topK, unsigned seed = 0u)
        : m_dim(dim), m_experts(std::max(1, experts)),
          m_topK(std::max(1, std::min(topK, std::max(1, experts)))),
          m_gate(dim, std::max(1, experts), true, seed ? seed + 65537u : 65537u)
    {
        if (dim <= 0 || hidden <= 0) {
            throw std::invalid_argument("RL::layers::MoeFfnGeluErf: 维度必须为正");
        }
        m_expertLayers.reserve((std::size_t)m_experts);
        for (int e = 0; e < m_experts; ++e) {
            m_expertLayers.emplace_back(std::unique_ptr<FfnGeluErf>(
                new FfnGeluErf(dim, hidden, seed ? seed + (unsigned)e * 7919u + 31u : 0u)));
        }
        m_hist.assign((std::size_t)m_experts, 0);
    }

    int64_t paramCount() const
    {
        int64_t n = m_gate.paramCount();
        for (const auto &e : m_expertLayers) { n += e->paramCount(); }
        return n;
    }
    /* 顺序 = legacy `MoEFFN::appendTo`：**各专家在前，gate 在后** */
    std::vector<Tensor *> params()
    {
        std::vector<Tensor *> out;
        for (auto &e : m_expertLayers) { composite_detail::appendInto(out, e->params()); }
        composite_detail::appendInto(out, m_gate.params());
        return out;
    }
    std::vector<Tensor *> grads()
    {
        std::vector<Tensor *> out;
        for (auto &e : m_expertLayers) { composite_detail::appendInto(out, e->grads()); }
        composite_detail::appendInto(out, m_gate.grads());
        return out;
    }
    void zeroGrad()
    {
        for (auto &e : m_expertLayers) { e->zeroGrad(); }
        m_gate.zeroGrad();
    }

    /* x (rows, dim) → (rows, dim) */
    Tensor forward(const Tensor &x)
    {
        detail::requireInput(x, 2, "MoeFfnGeluErf::forward");
        const int rows = (int)x.shape()[0];
        if ((int)x.shape()[1] != m_dim) {
            throw std::invalid_argument("RL::layers::MoeFfnGeluErf::forward: 列数与 dim 不符");
        }
        m_in = x.isContiguous() ? x : x.contiguous();
        Tensor out = Tensor::zeros(Shape{rows, m_dim});
        m_selRow.assign((std::size_t)rows, {});
        m_wRow.assign((std::size_t)rows, {});
        m_gateProb = Tensor::zeros(Shape{rows, m_experts});
        std::fill(m_hist.begin(), m_hist.end(), 0);

        for (int r = 0; r < rows; ++r) {
            /* 该行的 gate logits → softmax（与 legacy 同口径：减 max、double 求和、除） */
            const float *xr = m_in.data() + (int64_t)r * m_dim;
            std::vector<double> logits((std::size_t)m_experts, 0.0);
            double mx = -1e30;
            for (int e = 0; e < m_experts; ++e) {
                const float *wrow = m_gate.weight().data() + (int64_t)e * m_dim;
                double acc = 0.0;
                for (int c = 0; c < m_dim; ++c) { acc += (double)wrow[c] * (double)xr[c]; }
                acc += (double)m_gate.bias().data()[e];
                logits[(std::size_t)e] = acc;
                if (acc > mx) { mx = acc; }
            }
            double sum = 0.0;
            for (int e = 0; e < m_experts; ++e) {
                logits[(std::size_t)e] = std::exp(logits[(std::size_t)e] - mx);
                sum += logits[(std::size_t)e];
            }
            for (int e = 0; e < m_experts; ++e) {
                m_gateProb.data()[(int64_t)r * m_experts + e] =
                    (float)(logits[(std::size_t)e] / sum);
            }
            /* top-k（稳定排序：并列取小下标，与 legacy 的 stable_sort 一致） */
            std::vector<int> idx((std::size_t)m_experts);
            for (int e = 0; e < m_experts; ++e) { idx[(std::size_t)e] = e; }
            std::stable_sort(idx.begin(), idx.end(), [this, r](int a, int b) {
                return m_gateProb.data()[(int64_t)r * m_experts + a] >
                       m_gateProb.data()[(int64_t)r * m_experts + b];
            });
            float wsum = 0.0f;
            for (int k = 0; k < m_topK; ++k) {
                wsum += m_gateProb.data()[(int64_t)r * m_experts + idx[(std::size_t)k]];
            }
            std::vector<int> sel;
            std::vector<float> wts;
            for (int k = 0; k < m_topK; ++k) {
                const int e = idx[(std::size_t)k];
                const float g = m_gateProb.data()[(int64_t)r * m_experts + e];
                const float w = (wsum > 0.0f) ? (g / wsum) : (1.0f / (float)m_topK);
                sel.push_back(e);
                wts.push_back(w);
                m_hist[(std::size_t)e]++;
            }
            m_selRow[(std::size_t)r] = sel;
            m_wRow[(std::size_t)r] = wts;
            /* 选中的专家逐个前向（1 行的真拷贝，避免 fromHost 别名出来的生命周期问题），
               按重归一化权重加权求和 */
            float *orow = out.data() + (int64_t)r * m_dim;
            for (std::size_t k = 0; k < sel.size(); ++k) {
                const int e = sel[k];
                Tensor rowT = Tensor::zeros(Shape{1, m_dim});
                std::memcpy(rowT.data(), xr, (std::size_t)m_dim * sizeof(float));
                const Tensor y = m_expertLayers[(std::size_t)e]->forward(rowT);
                const float *yp = y.data();
                for (int c = 0; c < m_dim; ++c) { orow[c] += wts[k] * yp[c]; }
            }
        }
        return out;
    }

    /* dy (rows, dim) → dx (rows, dim)；专家参数梯度**累加**（gate 只从 aux 损失拿梯度） */
    Tensor backward(const Tensor &dy)
    {
        detail::requireInput(dy, 2, "MoeFfnGeluErf::backward");
        if (!m_in.valid()) {
            throw std::logic_error("RL::layers::MoeFfnGeluErf::backward: 先 forward");
        }
        const int rows = (int)m_in.shape()[0];
        const Tensor dyc = dy.isContiguous() ? dy : dy.contiguous();
        Tensor dx = Tensor::zeros(Shape{rows, m_dim});
        for (int r = 0; r < rows; ++r) {
            /* 该行被选中的专家**重新前向一次**以恢复其内部缓存（权重在两步之间没变，
               所以与原始前向严格一致；legacy 也是这个思路：它按全量 (token,expert) 缓存，
               这里按 (token, topK) 缓存，省内存且不依赖路由顺序） */
            const float *drow = dyc.data() + (int64_t)r * m_dim;
            const float *xr = m_in.data() + (int64_t)r * m_dim;
            const std::vector<int> &sel = m_selRow[(std::size_t)r];
            const std::vector<float> &wts = m_wRow[(std::size_t)r];
            float *dxrow = dx.data() + (int64_t)r * m_dim;
            for (std::size_t k = 0; k < sel.size(); ++k) {
                const int e = sel[k];
                Tensor rowT = Tensor::zeros(Shape{1, m_dim});
                std::memcpy(rowT.data(), xr, (std::size_t)m_dim * sizeof(float));
                Tensor scaled = Tensor::zeros(Shape{1, m_dim});
                for (int c = 0; c < m_dim; ++c) { scaled.data()[c] = wts[k] * drow[c]; }
                (void)m_expertLayers[(std::size_t)e]->forward(rowT);
                const Tensor g = m_expertLayers[(std::size_t)e]->backward(scaled);
                for (int c = 0; c < m_dim; ++c) { dxrow[c] += g.data()[c]; }
            }
        }
        return dx;
    }

    /* ---- 负载均衡：损失值与它的梯度（逐 token 精确，照 legacy） ---- */
    float loadBalanceLoss() const
    {
        const int rows = m_gateProb.valid() ? (int)m_gateProb.shape()[0] : 0;
        if (rows <= 0) { return 0.0f; }
        const double slots = (double)(rows * m_topK);
        double total = 0.0;
        for (int e = 0; e < m_experts; ++e) {
            const double f = (double)m_hist[(std::size_t)e] / slots;
            double p = 0.0;
            for (int r = 0; r < rows; ++r) {
                p += (double)m_gateProb.data()[(int64_t)r * m_experts + e];
            }
            p /= (double)rows;
            total += f * p;
        }
        return (float)((double)m_experts * total);
    }

    /* 把 weight·dL_aux/d(gate 参数) **累加**进 gate 的梯度缓冲（先 forward 再调） */
    void addLoadBalanceGrad(float weight = 1.0f)
    {
        const int rows = m_gateProb.valid() ? (int)m_gateProb.shape()[0] : 0;
        if (rows <= 0 || weight == 0.0f) { return; }
        const double slots = (double)(rows * m_topK);
        const double E = (double)m_experts;
        const double T = (double)rows;
        std::vector<double> f((std::size_t)m_experts, 0.0);
        for (int e = 0; e < m_experts; ++e) {
            f[(std::size_t)e] = (double)m_hist[(std::size_t)e] / slots;
        }
        /* Linear 的梯度缓冲顺序 = params() 顺序 = [W, b] */
        std::vector<Tensor *> gs = m_gate.grads();
        if (gs.size() < 2) {
            throw std::logic_error("RL::layers::MoeFfnGeluErf: gate 梯度表不完整");
        }
        Tensor *gw = gs[0];
        Tensor *gb = gs[1];
        for (int r = 0; r < rows; ++r) {
            double dot = 0.0;
            for (int e = 0; e < m_experts; ++e) {
                dot += (double)m_gateProb.data()[(int64_t)r * m_experts + e] * f[(std::size_t)e];
            }
            const double scale = E / T;
            const float *xr = m_in.data() + (int64_t)r * m_dim;
            for (int o = 0; o < m_experts; ++o) {
                const double p = (double)m_gateProb.data()[(int64_t)r * m_experts + o];
                const double dz = weight * scale * p * (f[(std::size_t)o] - dot);
                gb->data()[o] += (float)dz;
                float *row = gw->data() + (int64_t)o * m_dim;
                for (int c = 0; c < m_dim; ++c) { row[c] += (float)dz * xr[c]; }
            }
        }
    }

    std::vector<int> routingHistogram() const { return m_hist; }
    std::vector<float> meanGateProbs() const
    {
        std::vector<float> out((std::size_t)m_experts, 0.0f);
        const int rows = m_gateProb.valid() ? (int)m_gateProb.shape()[0] : 0;
        if (rows <= 0) { return out; }
        for (int e = 0; e < m_experts; ++e) {
            double acc = 0.0;
            for (int r = 0; r < rows; ++r) {
                acc += (double)m_gateProb.data()[(int64_t)r * m_experts + e];
            }
            out[(std::size_t)e] = (float)(acc / (double)rows);
        }
        return out;
    }
    const Tensor &gateProbs() const { return m_gateProb; }
    int experts() const { return m_experts; }
    int topK() const { return m_topK; }
    /* gate 的参数/梯度（对拍与 FD 闸门用；梯度顺序 = [W, b]） */
    Tensor &gateWeight() { return m_gate.weight(); }
    Tensor &gateBias() { return m_gate.bias(); }
    std::vector<Tensor *> gateGrads() { return m_gate.grads(); }

private:
    int m_dim = 0, m_experts = 1, m_topK = 1;
    Linear m_gate;
    std::vector<std::unique_ptr<FfnGeluErf>> m_expertLayers;
    Tensor m_in, m_gateProb;
    std::vector<std::vector<int>> m_selRow;
    std::vector<std::vector<float>> m_wRow;
    std::vector<int> m_hist;
};

/* ==========================================================================
 *  两个 block：pre-LN（LN1→attn→残差；LN2→FFN→残差）
 * ========================================================================== */
class TransformerBlockGeluErf
{
public:
    TransformerBlockGeluErf(int dim, int heads, int ffnHidden, bool attnBias, unsigned seed = 0u)
        : m_dim(dim), m_norm1(dim), m_attn(dim, heads, attnBias), m_norm2(dim),
          m_ffn(dim, ffnHidden, seed ? seed + 104729u : 104729u)
    {
        m_attn.setCausal(false);
    }

    int64_t paramCount() const
    {
        return m_norm1.paramCount() + m_attn.paramCount() + m_norm2.paramCount() + m_ffn.paramCount();
    }
    /* 顺序 = legacy `TransformerBlock::appendTo`：norm1, attn, norm2, ffn */
    std::vector<Tensor *> params()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_norm1.params());
        composite_detail::appendInto(out, m_attn.params());
        composite_detail::appendInto(out, m_norm2.params());
        composite_detail::appendInto(out, m_ffn.params());
        return out;
    }
    std::vector<Tensor *> grads()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_norm1.grads());
        composite_detail::appendInto(out, m_attn.grads());
        composite_detail::appendInto(out, m_norm2.grads());
        composite_detail::appendInto(out, m_ffn.grads());
        return out;
    }
    void zeroGrad()
    {
        m_norm1.zeroGrad();
        m_attn.zeroGrad();
        m_norm2.zeroGrad();
        m_ffn.zeroGrad();
    }

    Tensor forward(const Tensor &x)
    {
        m_xIn = x.isContiguous() ? x : x.contiguous();
        m_ln1 = m_norm1.forward(m_xIn);
        m_attnOut = m_attn.forward(m_ln1);
        m_xMid = composite_detail::addSame(m_xIn, m_attnOut);
        m_ln2 = m_norm2.forward(m_xMid);
        m_ffnOut = m_ffn.forward(composite_detail::asRows(m_ln2));
        return composite_detail::addSame(m_xMid, composite_detail::asCube(m_ffnOut, m_xIn));
    }

    Tensor backward(const Tensor &dY)
    {
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        const Tensor dLn2 = m_ffn.backward(composite_detail::asRows(dyc));
        const Tensor dFromNorm2 = m_norm2.backward(composite_detail::asCube(dLn2, m_xMid));
        const Tensor dMid = composite_detail::addSame(dyc, dFromNorm2);
        const Tensor dLn1 = m_attn.backward(dMid);
        const Tensor dFromNorm1 = m_norm1.backward(dLn1);
        return composite_detail::addSame(dMid, dFromNorm1);
    }

private:
    int m_dim = 0;
    LayerNorm m_norm1, m_norm2;
    MultiHeadAttention m_attn;
    FfnGeluErf m_ffn;
    Tensor m_xIn, m_ln1, m_attnOut, m_xMid, m_ln2, m_ffnOut;
};

class MoeBlockGeluErf
{
public:
    MoeBlockGeluErf(int dim, int heads, int ffnHidden, int experts, int topK, bool attnBias,
                    unsigned seed = 0u)
        : m_dim(dim), m_norm1(dim), m_attn(dim, heads, attnBias), m_norm2(dim),
          m_ffn(dim, ffnHidden, experts, topK, seed ? seed + 31337u : 31337u)
    {
        m_attn.setCausal(false);
    }

    int64_t paramCount() const
    {
        return m_norm1.paramCount() + m_attn.paramCount() + m_norm2.paramCount() + m_ffn.paramCount();
    }
    /* 顺序 = legacy `MoEBlock::appendTo`：norm1, attn, norm2, {专家…}, gate */
    std::vector<Tensor *> params()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_norm1.params());
        composite_detail::appendInto(out, m_attn.params());
        composite_detail::appendInto(out, m_norm2.params());
        composite_detail::appendInto(out, m_ffn.params());
        return out;
    }
    std::vector<Tensor *> grads()
    {
        std::vector<Tensor *> out;
        composite_detail::appendInto(out, m_norm1.grads());
        composite_detail::appendInto(out, m_attn.grads());
        composite_detail::appendInto(out, m_norm2.grads());
        composite_detail::appendInto(out, m_ffn.grads());
        return out;
    }
    void zeroGrad()
    {
        m_norm1.zeroGrad();
        m_attn.zeroGrad();
        m_norm2.zeroGrad();
        m_ffn.zeroGrad();
    }

    Tensor forward(const Tensor &x)
    {
        m_xIn = x.isContiguous() ? x : x.contiguous();
        m_ln1 = m_norm1.forward(m_xIn);
        m_attnOut = m_attn.forward(m_ln1);
        m_xMid = composite_detail::addSame(m_xIn, m_attnOut);
        m_ln2 = m_norm2.forward(m_xMid);
        m_ffnOut = m_ffn.forward(composite_detail::asRows(m_ln2));
        return composite_detail::addSame(m_xMid, composite_detail::asCube(m_ffnOut, m_xIn));
    }

    Tensor backward(const Tensor &dY)
    {
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        const Tensor dLn2 = m_ffn.backward(composite_detail::asRows(dyc));
        const Tensor dFromNorm2 = m_norm2.backward(composite_detail::asCube(dLn2, m_xMid));
        const Tensor dMid = composite_detail::addSame(dyc, dFromNorm2);
        const Tensor dLn1 = m_attn.backward(dMid);
        const Tensor dFromNorm1 = m_norm1.backward(dLn1);
        return composite_detail::addSame(dMid, dFromNorm1);
    }

    MoeFfnGeluErf &ffn() { return m_ffn; }
    const MoeFfnGeluErf &ffn() const { return m_ffn; }

private:
    int m_dim = 0;
    LayerNorm m_norm1, m_norm2;
    MultiHeadAttention m_attn;
    MoeFfnGeluErf m_ffn;
    Tensor m_xIn, m_ln1, m_attnOut, m_xMid, m_ln2, m_ffnOut;
};

/* ==========================================================================
 *  SeqPolicyValueBase<Block> —— 序列骨干公共骨架（嵌入 / block 链 / 池化 / 三头）
 * ========================================================================== */
template <class Block>
class SeqPolicyValueBase : public iPolicyValueNet
{
public:
    SeqPolicyValueBase(int stateDim, int auxDim, int squares, int tokFeat, int dim, int actionDim,
                       int promoDim, unsigned seed, std::vector<std::unique_ptr<Block>> blocks)
        : m_stateDim(stateDim), m_auxDim(auxDim), m_squares(squares), m_tokFeat(tokFeat),
          m_dim(dim), m_act(actionDim), m_promo(promoDim), m_blocks(std::move(blocks)),
          m_finalNorm(dim),
          m_policy(dim, actionDim, true, seed ? seed + 15485863u : 15485863u),
          m_value(dim, 1, true, seed ? seed + 32452843u : 32452843u),
          m_promoLayer(promoDim > 0 ? dim : 1, promoDim > 0 ? promoDim : 1, true,
                       seed ? seed + 49979687u : 49979687u)
    {
        /* ⚠ 校验必须看 `m_blocks`，不能看参数 `blocks`：初始化列表里的
           `m_blocks(std::move(blocks))` 已经把参数搬空，构造函数体里 `blocks.empty()`
           恒为真（本轮就这么把"维度正确"的合法构造判成了非法）。 */
        if (stateDim <= 0 || squares <= 0 || tokFeat <= 0 || dim <= 0 || m_blocks.empty() ||
            actionDim <= 0) {
            throw std::invalid_argument(
                std::string("RL::layers::SeqPolicyValueBase: 维度必须为正 (stateDim=") +
                std::to_string(stateDim) + " squares=" + std::to_string(squares) +
                " tokFeat=" + std::to_string(tokFeat) + " dim=" + std::to_string(dim) +
                " blocks=" + std::to_string(m_blocks.size()) +
                " actionDim=" + std::to_string(actionDim) + ")");
        }
        if (squares * tokFeat > stateDim) {
            throw std::invalid_argument("RL::layers::SeqPolicyValueBase: squares*tokFeat > stateDim");
        }
        if (auxDim < 0 || promoDim < 0) {
            throw std::invalid_argument("RL::layers::SeqPolicyValueBase: auxDim/promoDim 不能为负");
        }
        m_embTok = Tensor::zeros(Shape{dim, tokFeat});
        m_posEmb = Tensor::zeros(Shape{squares, dim});
        m_embCls = Tensor::zeros(Shape{dim, auxDim});
        {
            unsigned s = seed ? seed : 0x51ED270Bu;
            auto next = [&s]() {
                s = s * 1664525u + 1013904223u;
                return (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
            };
            auto xavier = [&next](Tensor &t, int fanIn) {
                const float scale = std::sqrt(6.0f / (float)(fanIn > 0 ? fanIn : 1));
                float *p = t.data();
                for (int64_t i = 0; i < t.numel(); ++i) { p[i] = (next() * 2.0f - 1.0f) * scale * 0.5f; }
            };
            xavier(m_embTok, tokFeat);
            xavier(m_embCls, auxDim > 0 ? auxDim : 1);
            float *pp = m_posEmb.data();
            for (int64_t i = 0; i < m_posEmb.numel(); ++i) { pp[i] = (next() * 2.0f - 1.0f) * 0.02f; }
        }
        rebuildParamLists();
    }

    const char *name() const override { return "SeqPolicyValue"; }
    int stateDim() const { return m_stateDim; }
    int auxDim() const { return m_auxDim; }
    int squares() const { return m_squares; }
    int tokFeat() const { return m_tokFeat; }
    int dim() const { return m_dim; }
    int actionDim() const { return m_act; }
    int promoDim() const { return m_promo; }
    int blockCount() const { return (int)m_blocks.size(); }

    int64_t paramCount() const override
    {
        int64_t n = m_embTok.numel() + m_posEmb.numel() + m_embCls.numel();
        for (const auto &b : m_blocks) { n += b->paramCount(); }
        n += m_finalNorm.paramCount() + m_policy.paramCount() + m_value.paramCount();
        if (m_promo > 0) { n += m_promoLayer.paramCount(); }
        return n;
    }

    PolicyValueOut forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "SeqPolicyValue::forward");
        if ((int)x.shape()[1] != m_stateDim + m_auxDim) {
            throw std::invalid_argument("RL::layers::SeqPolicyValue::forward: 输入列数应为 stateDim+auxDim");
        }
        const int B = (int)x.shape()[0];
        m_x = x.isContiguous() ? x : x.contiguous();

        /* token 嵌入 */
        m_tok = Tensor::zeros(Shape{B * m_squares, m_tokFeat});
        {
            const float *xp = m_x.data();
            float *tp = m_tok.data();
            for (int b = 0; b < B; ++b) {
                const float *row = xp + (int64_t)b * (m_stateDim + m_auxDim);
                for (int cell = 0; cell < m_squares; ++cell) {
                    for (int p = 0; p < m_tokFeat; ++p) {
                        tp[((int64_t)b * m_squares + cell) * m_tokFeat + p] =
                            row[(int64_t)p * m_squares + cell];
                    }
                }
            }
        }
        Tensor t = Tensor::zeros(Shape{B * m_squares, m_dim});
        linalg::matmulNtAcc(t, m_tok, m_embTok);
        for (int b = 0; b < B; ++b) {
            float *trow = t.data() + (int64_t)b * m_squares * m_dim;
            for (int cell = 0; cell < m_squares; ++cell) {
                const float *pr = m_posEmb.data() + (int64_t)cell * m_dim;
                float *dst = trow + (int64_t)cell * m_dim;
                for (int d = 0; d < m_dim; ++d) { dst[d] += pr[d]; }
            }
        }
        /* CLS */
        Tensor auxRow = Tensor::zeros(Shape{B, m_auxDim});
        if (m_auxDim > 0) {
            const float *xp = m_x.data();
            float *ap = auxRow.data();
            for (int b = 0; b < B; ++b) {
                const float *row = xp + (int64_t)b * (m_stateDim + m_auxDim) + m_stateDim;
                for (int a = 0; a < m_auxDim; ++a) { ap[(int64_t)b * m_auxDim + a] = row[a]; }
            }
        }
        Tensor cls = Tensor::zeros(Shape{B, m_dim});
        if (m_auxDim > 0) { linalg::matmulNtAcc(cls, auxRow, m_embCls); }

        const int seq = m_squares + 1;
        Tensor xseq = Tensor::zeros(Shape{B, seq, m_dim});
        for (int b = 0; b < B; ++b) {
            float *dstSeq = xseq.data() + (int64_t)b * seq * m_dim;
            const float *srcT = t.data() + (int64_t)b * m_squares * m_dim;
            std::memcpy(dstSeq, srcT, (std::size_t)(m_squares * m_dim) * sizeof(float));
            const float *srcC = cls.data() + (int64_t)b * m_dim;
            std::memcpy(dstSeq + (int64_t)m_squares * m_dim, srcC,
                        (std::size_t)m_dim * sizeof(float));
        }
        Tensor h = xseq;
        for (auto &b : m_blocks) { h = b->forward(h); }
        m_preFinal = h;
        const Tensor xf = m_finalNorm.forward(h);
        Tensor pooled = Tensor::zeros(Shape{B, m_dim});
        {
            const float *fp = xf.data();
            float *pp = pooled.data();
            for (int b = 0; b < B; ++b) {
                std::memcpy(pp + (int64_t)b * m_dim, fp + ((int64_t)b * seq + m_squares) * m_dim,
                            (std::size_t)m_dim * sizeof(float));
            }
        }
        m_pooled = pooled;

        PolicyValueOut out;
        out.policy = m_policy.forward(pooled);
        out.value = m_value.forward(pooled);
        linalg::tanhTo(out.value);
        m_valueOut = out.value;
        if (m_promo > 0) { out.promo = m_promoLayer.forward(pooled); }
        return out;
    }

    Tensor backward(const Tensor &dPolicy, const Tensor &dValue, const Tensor &dPromo) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::SeqPolicyValue::backward: 先 forward"); }
        const int B = (int)m_x.shape()[0];
        detail::requireInput(dPolicy, 2, "SeqPolicyValue::backward(dPolicy)");
        detail::requireInput(dValue, 2, "SeqPolicyValue::backward(dValue)");
        if ((int)dPolicy.shape()[0] != B || (int)dPolicy.shape()[1] != m_act) {
            throw std::invalid_argument("RL::layers::SeqPolicyValue::backward: dPolicy 形状不符");
        }
        if ((int)dValue.shape()[0] != B || (int)dValue.shape()[1] != 1) {
            throw std::invalid_argument("RL::layers::SeqPolicyValue::backward: dValue 必须是 (B,1)");
        }
        Tensor dVraw = Tensor::zeros(Shape{B, 1});
        linalg::tanhBackwardTo(dVraw, m_valueOut, dValue);

        Tensor dPooled = m_policy.backward(dPolicy);
        return backwardRest(dPooled, dVraw, dPromo);
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        m_gEmbTok->fill(0.0f);
        m_gPosEmb->fill(0.0f);
        m_gEmbCls->fill(0.0f);
        for (auto &b : m_blocks) { b->zeroGrad(); }
        m_finalNorm.zeroGrad();
        m_policy.zeroGrad();
        m_value.zeroGrad();
        if (m_promo > 0) { m_promoLayer.zeroGrad(); }
    }

    LayerNorm &finalNorm() { return m_finalNorm; }
    Block &block(int i) { return *m_blocks[(std::size_t)i]; }
    const Block &blockConst(int i) const { return *m_blocks[(std::size_t)i]; }
    Linear &policyHead() { return m_policy; }
    Linear &valueHead() { return m_value; }
    Tensor &embTok() { return m_embTok; }
    Tensor &posEmb() { return m_posEmb; }
    Tensor &embCls() { return m_embCls; }

protected:
    Tensor backwardRest(Tensor &dPooled, const Tensor &dVraw, const Tensor &dPromo)
    {
        const int B = (int)m_x.shape()[0];
        {
            const Tensor v = m_value.backward(dVraw);
            float *dp = dPooled.data();
            const float *vp = v.data();
            for (int64_t i = 0; i < dPooled.numel(); ++i) { dp[i] += vp[i]; }
        }
        if (m_promo > 0) {
            Tensor dPr;
            if (dPromo.valid()) {
                detail::requireInput(dPromo, 2, "SeqPolicyValue::backward(dPromo)");
                dPr = dPromo.isContiguous() ? dPromo : dPromo.contiguous();
            } else {
                dPr = Tensor::zeros(Shape{B, m_promo});
            }
            const Tensor v = m_promoLayer.backward(dPr);
            float *dp = dPooled.data();
            const float *vp = v.data();
            for (int64_t i = 0; i < dPooled.numel(); ++i) { dp[i] += vp[i]; }
        }

        const int seq = m_squares + 1;
        Tensor dXf = Tensor::zeros(Shape{B, seq, m_dim});
        for (int b = 0; b < B; ++b) {
            std::memcpy(dXf.data() + ((int64_t)b * seq + m_squares) * m_dim,
                        dPooled.data() + (int64_t)b * m_dim, (std::size_t)m_dim * sizeof(float));
        }
        Tensor dX = m_finalNorm.backward(dXf);
        for (int i = (int)m_blocks.size() - 1; i >= 0; --i) { dX = m_blocks[(std::size_t)i]->backward(dX); }

        Tensor dT = Tensor::zeros(Shape{B * m_squares, m_dim});
        Tensor dCls = Tensor::zeros(Shape{B, m_dim});
        for (int b = 0; b < B; ++b) {
            std::memcpy(dT.data() + (int64_t)b * m_squares * m_dim,
                        dX.data() + (int64_t)b * seq * m_dim,
                        (std::size_t)(m_squares * m_dim) * sizeof(float));
            std::memcpy(dCls.data() + (int64_t)b * m_dim,
                        dX.data() + ((int64_t)b * seq + m_squares) * m_dim,
                        (std::size_t)m_dim * sizeof(float));
        }
        linalg::matmulTnAcc(*m_gEmbTok, dT, m_tok);
        for (int b = 0; b < B; ++b) {
            const float *dtr = dT.data() + (int64_t)b * m_squares * m_dim;
            for (int cell = 0; cell < m_squares; ++cell) {
                const float *drow = dtr + (int64_t)cell * m_dim;
                float *grow = m_gPosEmb->data() + (int64_t)cell * m_dim;
                for (int d = 0; d < m_dim; ++d) { grow[d] += drow[d]; }
            }
        }
        if (m_auxDim > 0) {
            Tensor auxRow = Tensor::zeros(Shape{B, m_auxDim});
            const float *xp = m_x.data();
            for (int b = 0; b < B; ++b) {
                const float *row = xp + (int64_t)b * (m_stateDim + m_auxDim) + m_stateDim;
                for (int a = 0; a < m_auxDim; ++a) {
                    auxRow.data()[(int64_t)b * m_auxDim + a] = row[a];
                }
            }
            linalg::matmulTnAcc(*m_gEmbCls, dCls, auxRow);
        }
        /* 输入是按平面 token 化的：与 legacy 一致，dX 不回到 feat（拓扑上也不需要） */
        return Tensor::zeros(Shape{B, m_stateDim + m_auxDim});
    }

    void rebuildParamLists()
    {
        m_params.clear();
        m_grads.clear();
        m_params.push_back(&m_embTok);
        m_params.push_back(&m_posEmb);
        m_params.push_back(&m_embCls);
        for (auto &b : m_blocks) { composite_detail::appendInto(m_params, b->params()); }
        composite_detail::appendInto(m_params, m_finalNorm.params());
        composite_detail::appendInto(m_params, m_policy.params());
        composite_detail::appendInto(m_params, m_value.params());
        if (m_promo > 0) { composite_detail::appendInto(m_params, m_promoLayer.params()); }

        m_gradStore.clear();
        m_gradStore.emplace_back(m_embTok.shape());
        m_gradStore.back().fill(0.0f);
        m_gradStore.emplace_back(m_posEmb.shape());
        m_gradStore.back().fill(0.0f);
        m_gradStore.emplace_back(m_embCls.shape());
        m_gradStore.back().fill(0.0f);
        m_gEmbTok = &m_gradStore[0];
        m_gPosEmb = &m_gradStore[1];
        m_gEmbCls = &m_gradStore[2];
        m_grads.push_back(m_gEmbTok);
        m_grads.push_back(m_gPosEmb);
        m_grads.push_back(m_gEmbCls);
        for (auto &b : m_blocks) {
            std::vector<Tensor *> g = b->grads();
            composite_detail::appendInto(m_grads, g);
        }
        for (Tensor *t : m_finalNorm.grads()) { m_grads.push_back(t); }
        for (Tensor *t : m_policy.grads()) { m_grads.push_back(t); }
        for (Tensor *t : m_value.grads()) { m_grads.push_back(t); }
        if (m_promo > 0) {
            for (Tensor *t : m_promoLayer.grads()) { m_grads.push_back(t); }
        }
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::SeqPolicyValue: 参数/梯度表长度不一致");
        }
    }

    int m_stateDim = 0, m_auxDim = 0, m_squares = 0, m_tokFeat = 0, m_dim = 0;
    int m_act = 0, m_promo = 0;

    Tensor m_embTok, m_posEmb, m_embCls;
    std::vector<std::unique_ptr<Block>> m_blocks;
    LayerNorm m_finalNorm;
    Linear m_policy, m_value, m_promoLayer;

    Tensor m_x, m_tok, m_preFinal, m_pooled, m_valueOut;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
    Tensor *m_gEmbTok = nullptr;
    Tensor *m_gPosEmb = nullptr;
    Tensor *m_gEmbCls = nullptr;
};

/* ==========================================================================
 *  TransformerPolicyValue / MoePolicyValue —— 两个具体骨干
 * ========================================================================== */
class TransformerPolicyValue : public SeqPolicyValueBase<TransformerBlockGeluErf>
{
public:
    TransformerPolicyValue(int stateDim, int auxDim, int squares, int tokFeat, int dim, int layers,
                           int heads, int ffnHidden, int actionDim, int promoDim = 0,
                           bool attnBias = true, unsigned seed = 0u)
        : SeqPolicyValueBase(stateDim, auxDim, squares, tokFeat, dim, actionDim, promoDim, seed,
                             makeBlocks(dim, layers, heads, ffnHidden, attnBias, seed))
    {
    }
    const char *name() const override { return "TransformerPolicyValue"; }

private:
    static std::vector<std::unique_ptr<TransformerBlockGeluErf>> makeBlocks(
        int dim, int layers, int heads, int ffnHidden, bool attnBias, unsigned seed)
    {
        std::vector<std::unique_ptr<TransformerBlockGeluErf>> v;
        for (int i = 0; i < layers; ++i) {
            v.emplace_back(std::unique_ptr<TransformerBlockGeluErf>(new TransformerBlockGeluErf(
                dim, heads, ffnHidden, attnBias, seed ? seed + (unsigned)i * 1013u + 7u : 0u)));
        }
        return v;
    }
};

class MoePolicyValue : public SeqPolicyValueBase<MoeBlockGeluErf>
{
public:
    MoePolicyValue(int stateDim, int auxDim, int squares, int tokFeat, int dim, int layers,
                   int heads, int ffnHidden, int experts, int topK, int actionDim,
                   int promoDim = 0, bool attnBias = true, unsigned seed = 0u)
        : SeqPolicyValueBase(stateDim, auxDim, squares, tokFeat, dim, actionDim, promoDim, seed,
                             makeBlocks(dim, layers, heads, ffnHidden, experts, topK, attnBias,
                                        seed))
    {
    }
    const char *name() const override { return "MoePolicyValue"; }

    /* ---- legacy `INet` 的 MoE 附加面 ---- */
    float moeAuxLoss() const
    {
        float total = 0.0f;
        for (int i = 0; i < blockCount(); ++i) {
            const MoeBlockGeluErf &b = const_cast<MoePolicyValue *>(this)->block(i);
            total += b.ffn().loadBalanceLoss();
        }
        return total;
    }
    /* 把 weight·dL_aux/dθ 累加进梯度（必须在一次 forward 之后调用） */
    void backwardMoeAux(float weight)
    {
        for (int i = 0; i < blockCount(); ++i) { block(i).ffn().addLoadBalanceGrad(weight); }
    }
    /* ⚠ 与 legacy 对齐：legacy 的 `lastRoutingHistogram()` / `lastGateMeanProbs()`
       只返回**第 0 块**（`nn_net.cpp:1023` / `:1044`），不是所有块拼接。这里照抄这个
       语义，免得调用方按老口径读到的向量长度变了。要看全部块请用 `block(i).ffn()`。 */
    std::vector<int> lastRoutingHistogram() const { return blockConst(0).ffn().routingHistogram(); }
    std::vector<float> lastGateMeanProbs() const { return blockConst(0).ffn().meanGateProbs(); }

private:
    static std::vector<std::unique_ptr<MoeBlockGeluErf>> makeBlocks(
        int dim, int layers, int heads, int ffnHidden, int experts, int topK, bool attnBias,
        unsigned seed)
    {
        std::vector<std::unique_ptr<MoeBlockGeluErf>> v;
        for (int i = 0; i < layers; ++i) {
            v.emplace_back(std::unique_ptr<MoeBlockGeluErf>(new MoeBlockGeluErf(
                dim, heads, ffnHidden, experts, topK, attnBias,
                seed ? seed + (unsigned)i * 1013u + 7u : 0u)));
        }
        return v;
    }
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_COMPOSITE_SEQ_POLICY_VALUE_H
