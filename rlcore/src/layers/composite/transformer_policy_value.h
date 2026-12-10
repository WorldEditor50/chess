/*
 * ============================================================================
 *  rlcore/layers/composite/transformer_policy_value.h - Transformer 骨干 + 三头
 * ============================================================================
 *
 *  D2' 第 2 步：与 `nn/legacy` 的 `TransformerNet<false>`（国际象棋的
 *  `--backbone transformer` agent）同构的组装类。规格与风险清单见
 *  `docs/composite_backbones_spec_2026_12.md`（§1 层表、§2 前向口径、§3 参数顺序）。
 *
 *  结构（与 legacy 逐项一致，**pre-LN**）:
 *      tok   : feat 的前 tokFeat 个平面按 "plane-major" 拆成 (squares, tokFeat)
 *      t     = tok·embTokᵀ + posEmb                 (squares, dim)
 *      cls   = aux·embClsᵀ                           (1, dim)
 *      x     = [t ; cls]                             (squares+1, dim)
 *      每层  : x = x + attn(LN1(x)) ;  x = x + ffn(LN2(x))
 *              ffn = Linear(dim→ffnHidden) + **Gelu(erf)** + Linear(ffnHidden→dim)
 *      收尾  : LN_final → 取 **CLS 行**（下标 = squares）→ policy / value=tanh / promo
 *
 *  三条必须照抄、否则与旧权重/旧曲线不可比的细节：
 *    1. **只吃前 tokFeat 个平面**（legacy `kTokFeat = 13`，`nn_net.cpp:1100`）；编码器给
 *       的平面更多（国际象棋 20），其余平面被**静默丢弃**。这里由构造参数 `tokFeat`
 *       决定（不写死 13，但语义必须一样；测试里有"只取前 13 平面"的脉冲断言）。
 *    2. **GELU 是精确 erf 版**（`layers::GeluErf`）；框架的 `layers::Gelu` 是 tanh 近似，
 *       两者差 4.73e-4 @x=2.7。
 *    3. **注意力是双向的**（`setCausal(false)`）：这是编码器，不是解码器。
 *
 *  形状约定：x (B, stateDim + auxDim)；三头输出 (B,actionDim)/(B,1)/(B,promoDim)。
 *  legacy 一次一个样本（B=1），这里支持整批（每行独立走同一条序列，注意力**不跨样本**）。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H
#define RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H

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

/* out = a + b（同形、逐元素；linalg::addTo 是**累加**语义 `out += a + b`，
   所以必须先给 out 清零 —— 这条坑在 recurrent 那次已经付过代价） */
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

    /* 顺序 = legacy `FeedForward::appendTo`：w1,b1,w2,b2 */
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

    /* x (rows, dim) → (rows, dim) */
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
 *  TransformerBlockGeluErf（pre-LN：LN1→attn→残差；LN2→FFN→残差）
 * ========================================================================== */
class TransformerBlockGeluErf
{
public:
    TransformerBlockGeluErf(int dim, int heads, int ffnHidden, bool attnBias, unsigned seed = 0u)
        : m_dim(dim), m_norm1(dim), m_attn(dim, heads, attnBias), m_norm2(dim),
          m_ffn(dim, ffnHidden, seed ? seed + 104729u : 104729u)
    {
        m_attn.setCausal(false);      /* 编码器：双向注意力 */
    }

    int64_t paramCount() const
    {
        return m_norm1.paramCount() + m_attn.paramCount() + m_norm2.paramCount() +
               m_ffn.paramCount();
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

    /* x (B,T,D) → (B,T,D) */
    Tensor forward(const Tensor &x)
    {
        m_xIn = x.isContiguous() ? x : x.contiguous();
        m_ln1 = m_norm1.forward(m_xIn);
        m_attnOut = m_attn.forward(m_ln1);
        m_xMid = composite_detail::addSame(m_xIn, m_attnOut);
        m_ln2 = m_norm2.forward(m_xMid);
        m_ffnOut = m_ffn.forward(asRows(m_ln2));
        return composite_detail::addSame(m_xMid, asCube(m_ffnOut, m_xIn));
    }

    Tensor backward(const Tensor &dY)
    {
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        /* 第二条残差：x = xMid + ffnOut（LayerNorm 的 backward 用它自己缓存的输入） */
        const Tensor dLn2 = m_ffn.backward(asRows(dyc));
        const Tensor dFromNorm2 = m_norm2.backward(asCube(dLn2, m_xMid));
        const Tensor dMid = composite_detail::addSame(dyc, dFromNorm2);
        /* 第一条残差：xMid = x + attnOut */
        const Tensor dLn1 = m_attn.backward(dMid);
        const Tensor dFromNorm1 = m_norm1.backward(dLn1);
        return composite_detail::addSame(dMid, dFromNorm1);
    }

private:
    /* (B,T,D) ↔ (B*T,D)：连续时是零拷贝视图 */
    static Tensor asRows(const Tensor &x);
    static Tensor asCube(const Tensor &rows, const Tensor &like);

    int m_dim = 0;
    LayerNorm m_norm1, m_norm2;
    MultiHeadAttention m_attn;
    FfnGeluErf m_ffn;
    Tensor m_xIn, m_ln1, m_attnOut, m_xMid, m_ln2, m_ffnOut;
};

inline Tensor TransformerBlockGeluErf::asRows(const Tensor &x)
{
    const Tensor xc = x.isContiguous() ? x : x.contiguous();
    return xc.view(Shape{xc.shape()[0] * xc.shape()[1], xc.shape()[2]});
}

inline Tensor TransformerBlockGeluErf::asCube(const Tensor &rows, const Tensor &like)
{
    return rows.view(Shape{like.shape()[0], like.shape()[1], like.shape()[2]});
}

/* ==========================================================================
 *  TransformerPolicyValue —— 序列骨干 + 三头（D2' 第 2 步）
 * ========================================================================== */
class TransformerPolicyValue : public iPolicyValueNet
{
public:
    /*
     *  stateDim = 平面数 × 格数（= feat 长度）；tokFeat = 每个 token 用到的**前**几个平面；
     *  squares = token 数（= 棋盘格数）；auxDim = 辅助标量个数（CLS token 的投影输入）。
     */
    TransformerPolicyValue(int stateDim, int auxDim, int squares, int tokFeat, int dim, int layers,
                           int heads, int ffnHidden, int actionDim, int promoDim = 0,
                           bool attnBias = true, unsigned seed = 0u)
        : m_stateDim(stateDim), m_auxDim(auxDim), m_squares(squares), m_tokFeat(tokFeat),
          m_dim(dim), m_act(actionDim), m_promo(promoDim),
          m_finalNorm(dim),
          m_policy(dim, actionDim, true, seed ? seed + 15485863u : 15485863u),
          m_value(dim, 1, true, seed ? seed + 32452843u : 32452843u),
          m_promoLayer(promoDim > 0 ? dim : 1, promoDim > 0 ? promoDim : 1, true,
                       seed ? seed + 49979687u : 49979687u)
    {
        if (stateDim <= 0 || squares <= 0 || tokFeat <= 0 || dim <= 0 || layers <= 0 ||
            heads <= 0 || ffnHidden <= 0 || actionDim <= 0) {
            throw std::invalid_argument("RL::layers::TransformerPolicyValue: 维度必须为正");
        }
        if (squares * tokFeat > stateDim) {
            throw std::invalid_argument(
                "RL::layers::TransformerPolicyValue: squares*tokFeat 超过了 stateDim");
        }
        if (auxDim < 0 || promoDim < 0) {
            throw std::invalid_argument("RL::layers::TransformerPolicyValue: auxDim/promoDim 不能为负");
        }
        /* embTok (dim, tokFeat) / posEmb (squares, dim) / embCls (dim, auxDim) —— 与 legacy 同形 */
        m_embTok = Tensor::zeros(Shape{dim, tokFeat});
        m_posEmb = Tensor::zeros(Shape{squares, dim});
        m_embCls = Tensor::zeros(Shape{dim, auxDim});
        /* 初始化口径对齐 legacy：embTok/embCls 用 Xavier-uniform，posEmb 用 N(0,0.02)；
           这里用确定性 LCG（legacy 用它的 Rng），分布一致即可 —— 对拍时权重是从旧网拷过来的。 */
        {
            unsigned s = seed ? seed : 0x51ED270Bu;
            auto next = [&s]() {
                s = s * 1664525u + 1013904223u;
                return (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
            };
            auto xavier = [&next](Tensor &t, int fanIn) {
                const float scale = std::sqrt(6.0f / (float)(fanIn > 0 ? fanIn : 1));
                float *p = t.data();
                for (int64_t i = 0; i < t.numel(); ++i) {
                    p[i] = (next() * 2.0f - 1.0f) * scale * 0.5f;
                }
            };
            xavier(m_embTok, tokFeat);
            xavier(m_embCls, auxDim > 0 ? auxDim : 1);
            float *pp = m_posEmb.data();
            for (int64_t i = 0; i < m_posEmb.numel(); ++i) { pp[i] = (next() * 2.0f - 1.0f) * 0.02f; }
        }
        for (int i = 0; i < layers; ++i) {
            m_blocks.emplace_back(std::unique_ptr<TransformerBlockGeluErf>(
                new TransformerBlockGeluErf(dim, heads, ffnHidden, attnBias,
                                            seed ? seed + (unsigned)i * 1013u + 7u : 0u)));
        }
        rebuildParamLists();
    }

    const char *name() const override { return "TransformerPolicyValue"; }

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
        detail::requireInput(x, 2, "TransformerPolicyValue::forward");
        if ((int)x.shape()[1] != m_stateDim + m_auxDim) {
            throw std::invalid_argument("RL::layers::TransformerPolicyValue::forward: 输入列数应为 "
                                        "stateDim+auxDim");
        }
        const int B = (int)x.shape()[0];
        m_x = x.isContiguous() ? x : x.contiguous();

        /* ---- token 嵌入：tok (B*squares, tokFeat) · embTokᵀ + posEmb ---- */
        m_tok = Tensor::zeros(Shape{B * m_squares, m_tokFeat});
        {
            const float *xp = m_x.data();
            float *tp = m_tok.data();
            const int planes = m_stateDim / m_squares;      /* feat 里实际有多少平面 */
            for (int b = 0; b < B; ++b) {
                const float *row = xp + (int64_t)b * (m_stateDim + m_auxDim);
                for (int cell = 0; cell < m_squares; ++cell) {
                    for (int p = 0; p < m_tokFeat; ++p) {
                        tp[((int64_t)b * m_squares + cell) * m_tokFeat + p] =
                            (p < planes) ? row[(int64_t)p * m_squares + cell] : 0.0f;
                    }
                }
            }
        }
        Tensor t = Tensor::zeros(Shape{B * m_squares, m_dim});
        linalg::matmulNtAcc(t, m_tok, m_embTok);            /* tok·embTokᵀ */
        for (int b = 0; b < B; ++b) {
            float *trow = t.data() + (int64_t)b * m_squares * m_dim;
            for (int cell = 0; cell < m_squares; ++cell) {
                const float *pr = m_posEmb.data() + (int64_t)cell * m_dim;
                float *dst = trow + (int64_t)cell * m_dim;
                for (int d = 0; d < m_dim; ++d) { dst[d] += pr[d]; }
            }
        }

        /* ---- CLS：aux·embClsᵀ ---- */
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

        /* ---- 拼成 (B, squares+1, dim) ---- */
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

        /* ---- N 层 block ---- */
        Tensor h = xseq;
        for (auto &b : m_blocks) { h = b->forward(h); }
        m_preFinal = h;
        const Tensor xf = m_finalNorm.forward(h);

        /* ---- 池化 CLS 行 ---- */
        Tensor pooled = Tensor::zeros(Shape{B, m_dim});
        {
            const float *fp = xf.data();
            float *pp = pooled.data();
            for (int b = 0; b < B; ++b) {
                std::memcpy(pp + (int64_t)b * m_dim,
                            fp + ((int64_t)b * seq + m_squares) * m_dim,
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
        if (!m_x.valid()) {
            throw std::logic_error("RL::layers::TransformerPolicyValue::backward: 先 forward");
        }
        const int B = (int)m_x.shape()[0];
        detail::requireInput(dPolicy, 2, "TransformerPolicyValue::backward(dPolicy)");
        detail::requireInput(dValue, 2, "TransformerPolicyValue::backward(dValue)");
        if ((int)dPolicy.shape()[0] != B || (int)dPolicy.shape()[1] != m_act) {
            throw std::invalid_argument("RL::layers::TransformerPolicyValue::backward: dPolicy 形状不符");
        }
        if ((int)dValue.shape()[0] != B || (int)dValue.shape()[1] != 1) {
            throw std::invalid_argument(
                "RL::layers::TransformerPolicyValue::backward: dValue 必须是 (B,1)");
        }
        Tensor dVraw = Tensor::zeros(Shape{B, 1});
        linalg::tanhBackwardTo(dVraw, m_valueOut, dValue);

        Tensor dPooled = m_policy.backward(dPolicy);
        {
            const Tensor v = m_value.backward(dVraw);
            float *dp = dPooled.data();
            const float *vp = v.data();
            for (int64_t i = 0; i < dPooled.numel(); ++i) { dp[i] += vp[i]; }
        }
        if (m_promo > 0) {
            Tensor dPr;
            if (dPromo.valid()) {
                detail::requireInput(dPromo, 2, "TransformerPolicyValue::backward(dPromo)");
                dPr = dPromo.isContiguous() ? dPromo : dPromo.contiguous();
            } else {
                dPr = Tensor::zeros(Shape{B, m_promo});
            }
            const Tensor v = m_promoLayer.backward(dPr);
            float *dp = dPooled.data();
            const float *vp = v.data();
            for (int64_t i = 0; i < dPooled.numel(); ++i) { dp[i] += vp[i]; }
        }

        /* 放回 (B, seq, dim) 的 CLS 行，其余行梯度为 0 */
        const int seq = m_squares + 1;
        Tensor dXf = Tensor::zeros(Shape{B, seq, m_dim});
        for (int b = 0; b < B; ++b) {
            std::memcpy(dXf.data() + ((int64_t)b * seq + m_squares) * m_dim,
                        dPooled.data() + (int64_t)b * m_dim, (std::size_t)m_dim * sizeof(float));
        }
        Tensor dX = m_finalNorm.backward(dXf);
        for (int i = (int)m_blocks.size() - 1; i >= 0; --i) { dX = m_blocks[(std::size_t)i]->backward(dX); }

        /* 拆回：前 squares 行 → dT；最后一行 → dCls */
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
        /* embTok / posEmb / embCls 的梯度（累加进各自的**梯度缓冲**，不是参数本身 ——
           本轮第一版把 posEmb 的梯度直接写进了参数张量，表现为"posEmb 梯度恒 0 且参数被搞坏"） */
        linalg::matmulTnAcc(*m_gEmbTok, dT, m_tok);          /* (dim, tokFeat) */
        for (int b = 0; b < B; ++b) {
            const float *dtr = dT.data() + (int64_t)b * m_squares * m_dim;
            for (int cell = 0; cell < m_squares; ++cell) {
                const float *drow = dtr + (int64_t)cell * m_dim;
                float *grow = m_gPosEmb->data() + (int64_t)cell * m_dim;
                for (int d = 0; d < m_dim; ++d) { grow[d] += drow[d]; }
            }
        }
        if (m_auxDim > 0) {
            /* dEmbCls = Σ_b dCls_b ⊗ aux_b → (dim, auxDim) */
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
        /* 对外返回 dX 的"特征部分"（B, stateDim+auxDim）：本类的兄弟 MlpPolicyValue
           也返回 dX，但这里输入是 token 化的平面，梯度**不再回传到输入**（与 legacy
           一致：legacy 也只算到 embTok/posEmb/embCls，没有 d(feat)）。 */
        return Tensor::zeros(Shape{B, m_stateDim + m_auxDim});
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

    /* 分层访问（对拍定位用） */
    LayerNorm &finalNorm() { return m_finalNorm; }
    TransformerBlockGeluErf &block(int i) { return *m_blocks[(std::size_t)i]; }
    Linear &policyHead() { return m_policy; }
    Linear &valueHead() { return m_value; }
    Tensor &embTok() { return m_embTok; }
    Tensor &posEmb() { return m_posEmb; }
    Tensor &embCls() { return m_embCls; }

private:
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

        /* 三个嵌入的梯度缓冲（与 legacy 的 dEmbTok/dPos/dEmbCls 对应） */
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
            throw std::logic_error("RL::layers::TransformerPolicyValue: 参数/梯度表长度不一致");
        }
    }

    int m_stateDim = 0, m_auxDim = 0, m_squares = 0, m_tokFeat = 0, m_dim = 0;
    int m_act = 0, m_promo = 0;

    Tensor m_embTok, m_posEmb, m_embCls;
    std::vector<std::unique_ptr<TransformerBlockGeluErf>> m_blocks;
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

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_COMPOSITE_TRANSFORMER_POLICY_VALUE_H
