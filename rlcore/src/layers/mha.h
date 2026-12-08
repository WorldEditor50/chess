/*
 * ============================================================================
 *  rlcore/layers/mha.h - 多头自注意力 (MultiHeadAttention)
 * ============================================================================
 *
 *  形状约定:  x (B, T, D) -> y (B, T, D);  D 必须能被 heads 整除 (dk = D/heads)。
 *  结构:  q/k/v 三个 Linear(D,D,bias 可选) -> 逐头缩放点积注意力 -> 拼接 ->
 *         输出投影 Linear(D,D,bias=true)。**不含** 因果掩码与 RoPE —— 它们是
 *         独立组件 (RoPE 见 rope.h), 这样"掩码/位置"的变体就不会长在注意力类里
 *         (rule 9: 变体靠新类/组合, 不靠分支)。
 *
 *  前向:  scores = (q·kᵀ)/√dk ;  p = rowwise_softmax(scores) ;  out = p·v
 *  反向:  dP = dOut·vᵀ ;  dV = pᵀ·dOut ;  dS = p·(dP − Σ_c p·dP) ;
 *         dQ = dS·k/√dk ;  dK = dSᵀ·q/√dk ; 再穿过四个 Linear。
 *  闸门: 全参数有限差分 (见 test_rlcore_layers)。
 */
#ifndef RLCORE_LAYERS_MHA_H
#define RLCORE_LAYERS_MHA_H

#include <cmath>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "linalg/gemm.h"

namespace RL {
namespace layers {

using RL::linalg::matmulAcc;
using RL::linalg::matmulNtAcc;
using RL::linalg::matmulTnAcc;

class MultiHeadAttention : public iLayer
{
public:
    MultiHeadAttention(int dim, int heads, bool bias = false)
        : m_dim(dim), m_heads(heads), m_dk(dim / heads),
          m_q(dim, dim, bias), m_k(dim, dim, bias), m_v(dim, dim, bias), m_o(dim, dim, true)
    {
        if (dim <= 0 || heads <= 0 || (dim % heads) != 0) {
            throw std::invalid_argument("RL::layers::MultiHeadAttention: dim 必须能被 heads 整除");
        }
        for (Linear *l : linears()) {
            const std::vector<Tensor *> pp = l->params();
            m_params.insert(m_params.end(), pp.begin(), pp.end());
            const std::vector<Tensor *> &gs = l->grads();
            m_grads.insert(m_grads.end(), gs.begin(), gs.end());
        }
    }

    const char *name() const override { return "MultiHeadAttention"; }
    int64_t paramCount() const override
    {
        /* 注意不能在这里调非 const 的 linears(): const 成员里 &m_q 是 const Linear* */
        return m_q.paramCount() + m_k.paramCount() + m_v.paramCount() + m_o.paramCount();
    }

    /*
     *  因果掩码 (decoder / 自回归用): 打开后 scores[r][c] 在 c > r 处置 −1e30,
     *  于是 softmax 在那些位置给出**严格 0** (浮点下 exp(−1e30 − max) = 0)。
     *
     *  反向不需要任何额外代码: dS = p⊙(dP − Σp·dP) 在 p = 0 处恒为 0, 掩码区天然
     *  不回传梯度。这也是"掩码作用于 logits 而不是输出"的好处 —— 写成"输出后置零"
     *  就得到处补一条反向。(按 rule 9, 变体靠参数/新类而不是复制一份 MHA。)
     */
    void setCausal(bool on) { m_causal = on; }
    bool causal() const { return m_causal; }

    /* 最近一次前向里逐 (b,h) 的注意力概率 (诊断/断言用; 因果掩码应当在这些矩阵的
       上三角里给出**严格 0**) */
    const std::vector<Tensor> &probs() const { return m_p; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "MultiHeadAttention::forward");
        const int B = x.shape()[0], T = x.shape()[1], D = x.shape()[2];
        if (D != m_dim) { throw std::invalid_argument("RL::layers::MHA: 末维与 dim 不符"); }
        m_xc = x.isContiguous() ? x : x.contiguous();
        m_B = B;
        m_T = T;
        m_D = D;
        const int BT = B * T;
        const Tensor xf = m_xc.view(Shape{BT, D});
        m_qf = m_q.forward(xf);
        m_kf = m_k.forward(xf);
        m_vf = m_v.forward(xf);
        m_of = Tensor{BT, D};
        m_of.fill(0.0f);

        m_qbh.clear(); m_kbh.clear(); m_vbh.clear(); m_p.clear();
        m_qbh.reserve((std::size_t)B * (std::size_t)m_heads);
        m_kbh.reserve((std::size_t)B * (std::size_t)m_heads);
        m_vbh.reserve((std::size_t)B * (std::size_t)m_heads);
        m_p.reserve((std::size_t)B * (std::size_t)m_heads);
        const float scale = 1.0f / std::sqrt((float)m_dk);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < m_heads; ++h) {
                const Tensor qb = sliceHead(m_qf, b, h);
                const Tensor kb = sliceHead(m_kf, b, h);
                const Tensor vb = sliceHead(m_vf, b, h);
                Tensor scores{T, T};
                scores.fill(0.0f);
                matmulNtAcc(scores, qb, kb);                 /* scores = q·kᵀ */
                float *sp = scores.data();
                for (int64_t i = 0; i < scores.numel(); ++i) { sp[i] *= scale; }
                if (m_causal) {
                    /* 上三角 (c > r) 置 −1e30 ⇒ softmax 后严格 0; 反向无需额外处理 */
                    for (int r = 0; r < T; ++r) {
                        float *row = sp + (std::size_t)r * (std::size_t)T;
                        for (int c = r + 1; c < T; ++c) { row[c] = -1e30f; }
                    }
                }
                Tensor p{T, T};
                softmaxRows(p, scores);
                Tensor ob{T, m_dk};
                ob.fill(0.0f);
                matmulAcc(ob, p, vb);                        /* out = p·v */
                writeHead(m_of, ob, b, h);
                m_qbh.push_back(qb);
                m_kbh.push_back(kb);
                m_vbh.push_back(vb);
                m_p.push_back(p);
            }
        }
        Tensor yf = m_o.forward(m_of);
        return yf.view(Shape{B, T, D});
    }

    Tensor backward(const Tensor &dY) override
    {
        detail::requireInput(dY, 3, "MultiHeadAttention::backward");
        if (!m_xc.valid()) { throw std::logic_error("RL::layers::MHA::backward: 先 forward"); }
        const int B = m_B, T = m_T, D = m_D;
        const int BT = B * T;
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        const Tensor dyf = dyc.view(Shape{BT, D});
        const Tensor dOf = m_o.backward(dyf);                /* (BT, D) */
        Tensor dqf{BT, D}, dkf{BT, D}, dvf{BT, D};
        dqf.fill(0.0f);
        dkf.fill(0.0f);
        dvf.fill(0.0f);
        const float scale = 1.0f / std::sqrt((float)m_dk);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < m_heads; ++h) {
                const std::size_t idx = (std::size_t)b * (std::size_t)m_heads + (std::size_t)h;
                const Tensor &p = m_p[idx];
                const Tensor &qb = m_qbh[idx];
                const Tensor &kb = m_kbh[idx];
                const Tensor &vb = m_vbh[idx];
                const Tensor dOut = sliceHead(dOf, b, h);
                Tensor dP{T, T};
                dP.fill(0.0f);
                matmulNtAcc(dP, dOut, vb);                   /* dP = dOut·vᵀ */
                Tensor dV{T, m_dk};
                dV.fill(0.0f);
                matmulTnAcc(dV, p, dOut);                    /* dV = pᵀ·dOut */
                /* softmax 反向: dS = p·(dP − Σ_c p·dP) */
                Tensor dS{T, T};
                const float *pp = p.data();
                const float *dpp = dP.data();
                float *dsp = dS.data();
                for (int r = 0; r < T; ++r) {
                    const float *prow = pp + (std::size_t)r * (std::size_t)T;
                    const float *dprow = dpp + (std::size_t)r * (std::size_t)T;
                    float *dsrow = dsp + (std::size_t)r * (std::size_t)T;
                    float dot = 0.0f;
                    for (int c = 0; c < T; ++c) { dot += prow[c] * dprow[c]; }
                    for (int c = 0; c < T; ++c) { dsrow[c] = prow[c] * (dprow[c] - dot); }
                }
                Tensor dQ{T, m_dk};
                dQ.fill(0.0f);
                matmulAcc(dQ, dS, kb);                       /* dQ = dS·k */
                Tensor dK{T, m_dk};
                dK.fill(0.0f);
                matmulTnAcc(dK, dS, qb);                     /* dK = dSᵀ·q */
                float *qdp = dQ.data();
                for (int64_t i = 0; i < dQ.numel(); ++i) { qdp[i] *= scale; }
                float *kdp = dK.data();
                for (int64_t i = 0; i < dK.numel(); ++i) { kdp[i] *= scale; }
                writeHead(dqf, dQ, b, h);
                writeHead(dkf, dK, b, h);
                writeHead(dvf, dV, b, h);
            }
        }
        const Tensor dXq = m_q.backward(dqf);
        const Tensor dXk = m_k.backward(dkf);
        const Tensor dXv = m_v.backward(dvf);
        Tensor dXf{BT, D};
        const float *a = dXq.data();
        const float *b2 = dXk.data();
        const float *c2 = dXv.data();
        float *o = dXf.data();
        for (int64_t i = 0; i < dXf.numel(); ++i) { o[i] = a[i] + b2[i] + c2[i]; }
        return dXf.view(Shape{B, T, D});
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Linear *l : linears()) { l->zeroGrad(); }
    }

    Linear &qProj() { return m_q; }
    Linear &kProj() { return m_k; }
    Linear &vProj() { return m_v; }
    Linear &oProj() { return m_o; }

private:
    std::vector<Linear *> linears() { return {&m_q, &m_k, &m_v, &m_o}; }

    /* 从 (BT, D) 里取第 b 个样本、第 h 个头的 (T, dk) 子矩阵 (拷贝一份连续缓冲) */
    Tensor sliceHead(const Tensor &flat, int b, int h) const
    {
        Tensor out{m_T, m_dk};
        const float *p = flat.data();
        const int D = m_D;
        float *o = out.data();
        for (int t = 0; t < m_T; ++t) {
            const std::size_t src = ((std::size_t)b * (std::size_t)m_T + (std::size_t)t) *
                                        (std::size_t)D +
                                    (std::size_t)h * (std::size_t)m_dk;
            for (int j = 0; j < m_dk; ++j) {
                o[(std::size_t)t * (std::size_t)m_dk + (std::size_t)j] = p[src + (std::size_t)j];
            }
        }
        return out;
    }

    void writeHead(Tensor &flat, const Tensor &head, int b, int h) const
    {
        const int D = m_D;
        float *o = flat.data();
        const float *p = head.data();
        for (int t = 0; t < m_T; ++t) {
            const std::size_t dst = ((std::size_t)b * (std::size_t)m_T + (std::size_t)t) *
                                        (std::size_t)D +
                                    (std::size_t)h * (std::size_t)m_dk;
            for (int j = 0; j < m_dk; ++j) {
                o[dst + (std::size_t)j] = p[(std::size_t)t * (std::size_t)m_dk + (std::size_t)j];
            }
        }
    }

    static void softmaxRows(Tensor &out, const Tensor &scores)
    {
        const int T = scores.shape()[0];
        const float *sp = scores.data();
        float *op = out.data();
        for (int r = 0; r < T; ++r) {
            const float *srow = sp + (std::size_t)r * (std::size_t)T;
            float *orow = op + (std::size_t)r * (std::size_t)T;
            float mx = srow[0];
            for (int c = 1; c < T; ++c) { if (srow[c] > mx) { mx = srow[c]; } }
            double sum = 0.0;
            for (int c = 0; c < T; ++c) {
                const float e = std::exp(srow[c] - mx);
                orow[c] = e;
                sum += (double)e;
            }
            const float inv = (float)(1.0 / sum);
            for (int c = 0; c < T; ++c) { orow[c] *= inv; }
        }
    }

    int m_dim, m_heads, m_dk;
    int m_B = 0, m_T = 0, m_D = 0;
    bool m_causal = false;
    Linear m_q, m_k, m_v, m_o;
    Tensor m_xc, m_qf, m_kf, m_vf, m_of;
    std::vector<Tensor> m_qbh, m_kbh, m_vbh, m_p;
    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_MHA_H
