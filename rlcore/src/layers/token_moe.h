/*
 * ============================================================================
 *  rlcore/layers/token_moe.h - Token 级 MoE FFN（每个 token 各自路由）[C7]
 * ============================================================================
 *
 *  设计依据: rlcore/docs/token_moe_design.md（已随实现迁入 docs/）。
 *  一句话: 把 Transformer block 里**共享的** FFN `D->dff->D` 换成"按 token 路由的 E 个小 FFN"：
 *
 *      g_t   = softmax(Wg·h_t + bg)                 (E)
 *      S_t   = top-k(g_t)                           (k=1 时就是 argmax)
 *      y_t   = Σ_{i∈S_t} g_{t,i} · Expert_i(h_t)    (Expert_i = D->dff->D + 激活)
 *      x'_t  = x_{t} + y_t                          (残差在调用方, 本层只做 FFN 段)
 *
 *  与 `layers::Moe` 的区别（两者不是替代关系，是**路由粒度**不同）:
 *    * `Moe`        —— **每个样本**一次门控，输入是整块状态向量；
 *    * `TokenMoEFFN` —— **每个 token**一次门控，输入是 (T,D) 的 token 矩阵，嵌在 block 的 FFN 位置。
 *
 *  实现要点（三条都来自设计文档 §3 的账）:
 *   1. **按专家分组做批量 GEMM**，不是逐 token 调 `FeedForward`：分组后每个专家只被调用一次，
 *      forward/backward 的缓存天然成对（逐 token 复用同一对象会让反向重跑前向，吃掉稀疏的收益）。
 *   2. **top-k 选择用 `g_i + bias_i`（loss-free 均衡），输出加权用 `g_i`** —— 与 `Moe` 同口径。
 *   3. 门控反向是**按行 softmax 的雅可比**：`dlogits_i = g_i·(dG_i − Σ_j dG_j·g_j)`。
 *
 *  负载均衡（缺了它路由几轮内就会塌，设计文档 §3.3）:
 *    * `addAuxGradient(coef)`   —— Switch 形式的辅助损失（有梯度，只进门控）；
 *    * `updateLossFreeBias()`   —— 无辅助损失偏置（纯控制回路，只进 top-k 选择）。
 *
 *  形状: 输入 (T,D) 或 (B,T,D)（内部按 rows = B*T 逐 token 路由）；输出同形。
 *  不含 dropout / 残差 / LN —— 它们由 block 负责（"换 FFN"是唯一的变量）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_TOKEN_MOE_H
#define RLCORE_LAYERS_TOKEN_MOE_H

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/transformer.h"   /* 复用 FeedForward 作为单专家 */
#include "linalg/gemm.h"
#include "linalg/softmax.h"

namespace RL {
namespace layers {

class TokenMoEFFN : public iLayer
{
public:
    /*
     *  dim   = D（token 特征维）
     *  hidden= dff（每个专家内部的隐层，设计文档默认 3·D）
     *  experts / topK: topK >= experts 时退化成"全算"（等算力对照用）
     */
    TokenMoEFFN(int dim, int hidden, int experts, int topK,
                ActKind act = ActKind::Gelu, unsigned seed = 0u)
        : m_dim(dim), m_hidden(hidden > 0 ? hidden : 3 * dim),
          m_experts(experts), m_topK(topK > 0 ? (topK > experts ? experts : topK) : 1)
    {
        if (dim <= 0) { throw std::invalid_argument("RL::layers::TokenMoEFFN: dim 必须为正"); }
        if (experts <= 0) { throw std::invalid_argument("RL::layers::TokenMoEFFN: experts 必须为正"); }
        const unsigned s0 = seed ? seed : 0x70C4E5u;
        m_Wg = Tensor{m_experts, m_dim};
        m_bg = Tensor{m_experts};
        initUniform(m_Wg, -0.1f, 0.1f, s0);
        initUniform(m_bg, -0.1f, 0.1f, s0 ^ 0x9E3779B9u);
        m_bias = Tensor{m_experts};
        m_bias.fill(0.0f);

        m_exp.reserve((std::size_t)m_experts);
        for (int i = 0; i < m_experts; ++i) {
            m_exp.emplace_back(new FeedForward(m_dim, m_hidden, act,
                                               s0 + 7919u * (unsigned)(i + 1)));
        }
        m_usageTotal.assign((std::size_t)m_experts, 0);
        m_usageBatch.assign((std::size_t)m_experts, 0);
        m_probSumBatch.assign((std::size_t)m_experts, 0.0);
        rebuildParamLists();
    }

    const char *name() const override { return "TokenMoEFFN"; }

    int dim() const { return m_dim; }
    int hidden() const { return m_hidden; }
    int expertCount() const { return m_experts; }
    int topK() const { return m_topK; }

    int64_t paramCount() const override
    {
        int64_t t = (int64_t)m_Wg.numel() + (int64_t)m_bg.numel();
        for (const auto &e : m_exp) { t += e->paramCount(); }
        return t;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
        for (auto &e : m_exp) { e->zeroGrad(); }
    }

    /* ---------------- 均衡 ----------------
     *  addAuxGradient: L_aux = coef·E·Σ_i f_i·P_i（f_i = token 份额, P_i = 门控概率均值）
     *  梯度只进 Wg/bg；调用后本批统计清零（与 Moe 同口径）。 */
    void addAuxGradient(float coef)
    {
        if (m_batchTokens <= 0) { return; }
        const double total = (double)m_batchTokens * (double)m_topK;
        if (total <= 0.0) { return; }
        const float inv = 1.0f / (float)m_batchTokens;
        Tensor pBar{m_experts}, xBar{m_dim};
        for (int i = 0; i < m_experts; ++i) {
            pBar.data()[i] = (float)(m_probSumBatch[(std::size_t)i] * (double)inv);
        }
        const float *xs = m_xSum.data();
        for (int d = 0; d < m_dim; ++d) { xBar.data()[d] = xs[d] * inv; }
        Tensor dP{m_experts}, dz{m_experts};
        for (int i = 0; i < m_experts; ++i) {
            const double f = (double)m_usageBatch[(std::size_t)i] / total;
            dP.data()[i] = coef * (float)m_experts * (float)f;
        }
        linalg::softmaxJacobianTmulTo(dz, pBar, dP);
        /* 门控参数梯度: gWg += dz·x̄ᵀ ; gbg += dz
           NT 口径: C(E,D) = A(E,1)·B(D,1)ᵀ ⇒ B 必须是 (D,1) 而不是 (1,D) */
        linalg::matmulNtAcc(m_grads[0]->view(Shape{m_experts, m_dim}), dz.view(Shape{m_experts, 1}),
                            xBar.view(Shape{m_dim, 1}));
        float *gb = m_grads[1]->data();
        const float *dzp = dz.data();
        for (int i = 0; i < m_experts; ++i) { gb[i] += dzp[i]; }
        resetBatchStats();
    }
    void setLossFreeBias(bool on, float rate)
    {
        m_biasOn = on;
        m_biasRate = (rate > 0.0f) ? rate : 0.0f;
    }
    bool lossFreeBiasEnabled() const { return m_biasOn; }
    void resetLossFreeBias() { m_bias.fill(0.0f); }
    void updateLossFreeBias()
    {
        if (!m_biasOn || m_biasRate <= 0.0f || m_batchTokens <= 0) { return; }
        const double total = (double)m_batchTokens * (double)m_topK;
        const double meanLoad = total / (double)m_experts;
        float *bp = m_bias.data();
        for (int i = 0; i < m_experts; ++i) {
            const double e = meanLoad - (double)m_usageBatch[(std::size_t)i];
            const float sgn = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
            bp[i] += m_biasRate * sgn;
        }
    }
    void resetBatchStats()
    {
        std::fill(m_usageBatch.begin(), m_usageBatch.end(), 0);
        std::fill(m_probSumBatch.begin(), m_probSumBatch.end(), 0.0);
        m_batchTokens = 0;
        if (m_xSum.valid()) { m_xSum.fill(0.0f); }
    }
    void resetUsage()
    {
        std::fill(m_usageTotal.begin(), m_usageTotal.end(), 0);
        resetBatchStats();
    }
    void usageSnapshot(std::vector<long long> &out) const { out = m_usageTotal; }
    long long batchTokenCount() const { return m_batchTokens; }
    Tensor gateCache() const { return m_gate; }

    /* ---------------- 前向 ---------------- */
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "TokenMoEFFN::forward");
        if (x.rank() != 2 && x.rank() != 3) {
            throw std::invalid_argument("RL::layers::TokenMoEFFN::forward: 输入必须是 (T,D)"
                                        " 或 (B,T,D)");
        }
        if ((int)x.shape()[x.rank() - 1] != m_dim) {
            throw std::invalid_argument("RL::layers::TokenMoEFFN::forward: 末维与 dim 不符");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const int rows = (int)(xc.numel() / (int64_t)m_dim);
        m_rows = rows;
        m_in = xc.view(Shape{rows, m_dim});
        m_was2d = (x.rank() == 2);

        /* 门控: logits(T,E) = x(T,D)·Wgᵀ + bg */
        m_gate = Tensor{rows, m_experts};
        m_gate.fill(0.0f);
        linalg::matmulNtAcc(m_gate, m_in, m_Wg);
        {
            const float *bp = m_bg.data();
            float *gp = m_gate.data();
            for (int t = 0; t < rows; ++t) {
                float *row = gp + (std::size_t)t * m_experts;
                for (int i = 0; i < m_experts; ++i) { row[i] += bp[i]; }
            }
        }
        /* 按行 softmax (逐 token 独立) */
        softmaxRowsInPlace(m_gate, rows, m_experts);
        /* top-k 选择（用 g + bias 比较, 输出加权仍用 g） */
        selectTopK(rows);

        /* 按专家分组: 收集每个专家负责的 token 下标 */
        m_groupTok.assign((std::size_t)m_experts, {});
        for (int t = 0; t < rows; ++t) {
            for (int k = 0; k < m_topK; ++k) {
                m_groupTok[(std::size_t)m_sel[(std::size_t)t * m_topK + k]].push_back(t);
            }
        }
        /* 每个专家一次批量 forward */
        const float *xp = m_in.data();
        const float *gp = m_gate.data();
        Tensor out{rows, m_dim};
        out.fill(0.0f);
        float *op = out.data();
        m_expOut.clear();
        m_expIn.clear();
        m_expDY.clear();
        m_expOut.resize((std::size_t)m_experts);
        m_expIn.resize((std::size_t)m_experts);
        for (int e = 0; e < m_experts; ++e) {
            const std::vector<int> &g = m_groupTok[(std::size_t)e];
            if (g.empty()) { continue; }
            Tensor xg{(int)g.size(), m_dim};
            float *xg_p = xg.data();
            for (std::size_t r = 0; r < g.size(); ++r) {
                const float *src = xp + (std::size_t)g[r] * m_dim;
                for (int d = 0; d < m_dim; ++d) { xg_p[r * m_dim + d] = src[d]; }
            }
            m_expIn[(std::size_t)e] = xg;
            const Tensor yg = m_exp[(std::size_t)e]->forward(xg);
            m_expOut[(std::size_t)e] = yg;
            const float *ygp = yg.data();
            /* 散回: 每个 token 的门控权重在 (t,e) 查一次 */
            for (std::size_t r = 0; r < g.size(); ++r) {
                const int t = g[r];
                const float wt = gp[(std::size_t)t * m_experts + e];
                float *dst = op + (std::size_t)t * m_dim;
                for (int d = 0; d < m_dim; ++d) { dst[d] += wt * ygp[r * m_dim + d]; }
            }
        }
        /* 批统计 */
        for (int t = 0; t < rows; ++t) {
            for (int i = 0; i < m_experts; ++i) {
                m_probSumBatch[(std::size_t)i] += (double)gp[(std::size_t)t * m_experts + i];
            }
        }
        for (int k = 0; k < m_topK; ++k) {
            for (int t = 0; t < rows; ++t) {
                m_usageBatch[(std::size_t)m_sel[(std::size_t)t * m_topK + k]]++;
                m_usageTotal[(std::size_t)m_sel[(std::size_t)t * m_topK + k]]++;
            }
        }
        m_batchTokens += rows;
        /* ⚠ `Tensor{...}` **不**初始化填充（Storage 只分配，不置 0）。xSum 是**累加**
         * 语义，所以首次分配必须清零 —— 否则第一次 forward 就把本批输入加到一块
         * 未初始化的堆内存上，addAuxGradient 的 xBar = xSum/T 带着垃圾进 gWg。
         * 实测（2026-12 T3）: 该路径的 aux grad Wg 会随机变成 1e+15 量级，
         * test_rlcore_gpu_token_moe 因此约 1/6 概率失败（3/20），失败点固定是
         * "aux 后 grad Wg"（错在 CPU 参考侧）。回归闸门:
         * test_rlcore_tokenmoe.cpp 的 [4b]（先造一个实例污染同尺寸堆块再比独立参考）。
         * 兄弟类 layers::Moe 从一开始就是 `m_xSum = Tensor{dim}; m_xSum.fill(0.0f);`。 */
        if (!m_xSum.valid()) {
            m_xSum = Tensor{m_dim};
            m_xSum.fill(0.0f);
        }
        {
            float *xs = m_xSum.data();
            for (int t = 0; t < rows; ++t) {
                const float *row = xp + (std::size_t)t * m_dim;
                for (int d = 0; d < m_dim; ++d) { xs[d] += row[d]; }
            }
        }
        m_lastOut = out;
        return m_was2d ? out : out.view(x.shape());
    }

    /* ---------------- 反向 ---------------- */
    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "TokenMoEFFN::backward");
        if (!m_in.valid()) { throw std::logic_error("RL::layers::TokenMoEFFN::backward: 先 forward"); }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        const int rows = m_rows;
        if ((int)dyc.numel() != rows * m_dim) {
            throw std::invalid_argument("RL::layers::TokenMoEFFN::backward: dY 元素数不符");
        }

        /* 1) 专家路: 每个专家一次批量 backward（与 forward 的分组/顺序一致） */
        Tensor dX{rows, m_dim};
        dX.fill(0.0f);
        float *dxp = dX.data();
        const float *gp = m_gate.data();
        for (int e = 0; e < m_experts; ++e) {
            const std::vector<int> &g = m_groupTok[(std::size_t)e];
            if (g.empty()) { continue; }
            Tensor dyg{(int)g.size(), m_dim};
            float *dyp = dyg.data();
            const float *dp = dyc.data();
            for (std::size_t r = 0; r < g.size(); ++r) {
                const int t = g[r];
                const float wt = gp[(std::size_t)t * m_experts + e];
                const float *src = dp + (std::size_t)t * m_dim;
                for (int d = 0; d < m_dim; ++d) { dyp[r * m_dim + d] = wt * src[d]; }
            }
            const Tensor dxg = m_exp[(std::size_t)e]->backward(dyg);
            const float *dxg_p = dxg.data();
            for (std::size_t r = 0; r < g.size(); ++r) {
                const int t = g[r];
                float *dst = dxp + (std::size_t)t * m_dim;
                for (int d = 0; d < m_dim; ++d) { dst[d] += dxg_p[r * m_dim + d]; }
            }
        }

        /* 2) 门控路: dG_t,i = <dY_t, E_i(h_t)>（只对选中项），再按行 softmax 雅可比 */
        Tensor dGate{rows, m_experts};
        dGate.fill(0.0f);
        for (int t = 0; t < rows; ++t) {
            const float *dp = dyc.data() + (std::size_t)t * m_dim;
            for (int k = 0; k < m_topK; ++k) {
                const int e = m_sel[(std::size_t)t * m_topK + k];
                /* 该 token 在专家 e 的分组里的行号 */
                std::size_t pos = 0;
                const std::vector<int> &g = m_groupTok[(std::size_t)e];
                for (; pos < g.size(); ++pos) { if (g[pos] == t) { break; } }
                const float *yp = m_expOut[(std::size_t)e].data() + pos * m_dim;
                float acc = 0.0f;
                for (int d = 0; d < m_dim; ++d) { acc += dp[d] * yp[d]; }
                dGate.data()[(std::size_t)t * m_experts + e] = acc;
            }
        }
        /* 逐行 softmax 雅可比 */
        {
            float *dg = dGate.data();
            const float *gp2 = m_gate.data();
            for (int t = 0; t < rows; ++t) {
                const float *prow = gp2 + (std::size_t)t * m_experts;
                float *drow = dg + (std::size_t)t * m_experts;
                float dot = 0.0f;
                for (int i = 0; i < m_experts; ++i) { dot += prow[i] * drow[i]; }
                for (int i = 0; i < m_experts; ++i) { drow[i] = prow[i] * (drow[i] - dot); }
            }
        }
        /* 门控参数梯度: gWg += dLogitsᵀ·x ; gbg += Σ_t dLogits_t */
        linalg::matmulTnAcc(m_grads[0]->view(Shape{m_experts, m_dim}),
                            dGate.view(Shape{rows, m_experts}), m_in);
        {
            float *gb = m_grads[1]->data();
            const float *dp = dGate.data();
            for (int t = 0; t < rows; ++t) {
                for (int i = 0; i < m_experts; ++i) { gb[i] += dp[(std::size_t)t * m_experts + i]; }
            }
        }
        /* 门控路对输入的贡献: dX += dLogits(T,E)·Wg(E,D) */
        linalg::matmulAcc(dX, dGate, m_Wg);

        return m_was2d ? dX : dX.view(dY.shape());
    }

private:
    static void softmaxRowsInPlace(Tensor &gate, int rows, int cols)
    {
        float *g = gate.data();
        for (int t = 0; t < rows; ++t) {
            float *row = g + (std::size_t)t * cols;
            float mx = row[0];
            for (int i = 1; i < cols; ++i) { if (row[i] > mx) { mx = row[i]; } }
            float s = 0.0f;
            for (int i = 0; i < cols; ++i) {
                row[i] = std::exp(row[i] - mx);
                s += row[i];
            }
            const float inv = 1.0f / s;
            for (int i = 0; i < cols; ++i) { row[i] *= inv; }
        }
    }

    void selectTopK(int rows)
    {
        m_sel.assign((std::size_t)rows * m_topK, 0);
        const float *gp = m_gate.data();
        const float *bp = m_biasOn ? m_bias.data() : nullptr;
        std::vector<char> taken((std::size_t)m_experts, 0);
        for (int t = 0; t < rows; ++t) {
            std::fill(taken.begin(), taken.end(), 0);
            const float *row = gp + (std::size_t)t * m_experts;
            for (int k = 0; k < m_topK; ++k) {
                int best = -1;
                float bestV = bp ? -1e30f : -1.0f;
                for (int i = 0; i < m_experts; ++i) {
                    if (taken[(std::size_t)i]) { continue; }
                    const float v = bp ? (row[i] + bp[i]) : row[i];
                    if (v > bestV) { bestV = v; best = i; }
                }
                if (best < 0) { best = 0; }
                taken[(std::size_t)best] = 1;
                m_sel[(std::size_t)t * m_topK + k] = best;
            }
        }
    }

    void rebuildParamLists()
    {
        m_params.clear();
        m_grads.clear();
        m_gradStore.clear();
        m_params.push_back(&m_Wg);
        m_params.push_back(&m_bg);
        detail::bindGrads(m_params, m_gradStore, m_grads);
        auto take = [this](iLayer &l) {
            for (Tensor *p : l.params()) { m_params.push_back(p); }
            for (Tensor *g : l.grads()) { m_grads.push_back(g); }
        };
        for (auto &e : m_exp) { take(*e); }
    }

    static void initUniform(Tensor &t, float lo, float hi, unsigned seed)
    {
        unsigned state = seed ? seed : 0x1234567u;
        float *p = t.data();
        for (int64_t i = 0; i < t.numel(); ++i) {
            state = state * 1664525u + 1013904223u;
            const float u = (float)((state >> 8) & 0xFFFFFF) / 16777216.0f;
            p[i] = lo + (hi - lo) * u;
        }
    }

    int m_dim = 0, m_hidden = 0, m_experts = 0, m_topK = 1;
    int m_rows = 0;
    bool m_was2d = true;
    Tensor m_Wg, m_bg, m_bias;      /* 门控 / 门控 bias / loss-free 偏置（非参数） */
    std::vector<std::unique_ptr<FeedForward>> m_exp;
    std::vector<std::vector<int>> m_groupTok;
    std::vector<int> m_sel;          /* (rows, topK) */
    std::vector<Tensor> m_expIn, m_expOut, m_expDY;
    Tensor m_in, m_gate, m_lastOut, m_xSum;
    std::vector<long long> m_usageTotal, m_usageBatch;
    std::vector<double> m_probSumBatch;
    long long m_batchTokens = 0;
    bool m_biasOn = false;
    float m_biasRate = 0.001f;
    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_gradStore;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_TOKEN_MOE_H
