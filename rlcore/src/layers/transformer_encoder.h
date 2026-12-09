/*
 * ============================================================================
 *  rlcore/layers/transformer_encoder.h - 完整的 Transformer 编码器 (C6)
 * ============================================================================
 *
 *  组成（标准 Pre-LN 编码器，自上而下就是一次 forward）:
 *
 *      x (T,D) 或 (B,T,D)                      ← 已经是 token 特征（嵌入由调用方做）
 *        │  + pos (T,D, 可学, 可关)            位置嵌入 = 加法路由
 *        ▼
 *      × layers 个 `layers::Transformer`      (pre-LN + 双向/因果注意力 + FFN + 两条残差)
 *        │  （可选）final LayerNorm             pre-LN 架构的标准收尾
 *        ▼
 *      y 形状与输入相同
 *
 *  与 `layers::Transformer`(单层) 和 `SeqTransformer`(扁平状态 I/O) 的分工:
 *    * `Transformer`      —— **一层**：x = x + attn(ln1(x)); x = x + ffn(ln2(x))
 *    * `TransformerEncoder` —— **整栈**：位置嵌入 + N 层 + 可选最终 LN（本文件）
 *    * `SeqTransformer`   —— 扁平状态向量的适配层：gather → embed → 本编码器 → outProj → scatter
 *      （它自带位置嵌入以保持与设计文档的参数量口径 91,731 一致，所以对本文件传 usePos=false）
 *
 *  为什么把"完整模型"做成 token 接口而不是又一个扁平状态类:
 *    扁平的 (stateDim,) ↔ (T,D) 映射是**游戏/编码约定**（象棋是"平面优先、cell = x*cols+y"），
 *    按 AGENTS 规则 9 它不该进 rlcore 的通用组件；token 接口 (T,D)/(B,T,D) 是模型语言本身。
 *    需要扁平接口的调用方用 `SeqTransformer`（或自己写 gather/scatter，10 行）。
 *
 *  位置嵌入: 可学 (T×D)，初始化 U(-0.02,0.02)/√D（与 seq_transformer_design.md §4.2 同口径）。
 *  长度 T 在**首次 forward 时**确定并分配；之后 T 变化会抛异常（位置嵌入长度固定，
 *  静默截断/补零会把"位置错位"藏起来）。
 *
 *  因果掩码: causal=true 时把注意力设为因果（打分上三角置 −1e30 ⇒ softmax 严格 0），
 *  反向无需额外代码（p=0 处 dS 恒 0）。
 *
 *  形状/数值约定: 只做 CPU/F32；输入非连续会先 contiguous()。反向一次 forward 之后才能调。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_TRANSFORMER_ENCODER_H
#define RLCORE_LAYERS_TRANSFORMER_ENCODER_H

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layernorm.h"
#include "layers/layer.h"
#include "layers/token_moe.h"
#include "layers/transformer.h"

namespace RL {
namespace layers {

class TransformerEncoder : public iLayer
{
public:
    /*
     *  ffnHidden = 0 ⇒ 4·dim（标准 Transformer）。
     *  finalNorm: pre-LN 编码器的标准收尾层（默认开；关掉可与"无最终 LN"的旧口径对齐）。
     *  usePos: 关掉用于不变量测试（关掉后整栈对 token 置换等变）。
     */
    TransformerEncoder(int dim, int heads, int layers, int ffnHidden = 0,
                       ActKind act = ActKind::Gelu, bool causal = false, bool usePos = true,
                       bool finalNorm = true, float eps = 1e-5f, unsigned seed = 0u,
                       bool attnBias = false, int tokenMoEExperts = 0, int tokenMoETopK = 0)
        : m_dim(dim), m_heads(heads), m_layers(layers),
          m_ffn(ffnHidden > 0 ? ffnHidden : 4 * dim),
          m_causal(causal), m_usePos(usePos), m_finalNorm(finalNorm),
          m_moeExperts(tokenMoEExperts), m_moeTopK(tokenMoETopK > 0 ? tokenMoETopK : 1)
    {
        if (dim <= 0 || heads <= 0 || (dim % heads) != 0) {
            throw std::invalid_argument("RL::layers::TransformerEncoder: dim 必须能被 heads 整除");
        }
        if (layers <= 0) { throw std::invalid_argument("RL::layers::TransformerEncoder: layers 必须为正"); }
        if (m_moeExperts < 0) {
            throw std::invalid_argument("RL::layers::TransformerEncoder: tokenMoEExperts 不能为负");
        }
        const unsigned s0 = seed ? seed : 0x7A5F3C21u;
        /*
         *  token 级 MoE: 每层的 FFN 段换成 `TokenMoEFFN`（top-k 稀疏路由）。
         *  这是"换 FFN"的唯一变量（token_moe_design.md §2），注意力/残差/LN 全不动。
         */
        FFNFactory factory = nullptr;
        if (m_moeExperts > 0) {
            factory = [this, act](int d, int hidden) -> std::unique_ptr<iLayer> {
                return std::unique_ptr<iLayer>(new TokenMoEFFN(d, hidden, m_moeExperts,
                                                               m_moeTopK, act,
                                                               m_moeSeed));
            };
        }
        m_stack.reserve((std::size_t)layers);
        for (int i = 0; i < layers; ++i) {
            m_stack.emplace_back(new Transformer(
                dim, heads, m_ffn, act, causal, eps, s0 + 1009u * (unsigned)(i + 1), attnBias,
                factory));
            if (m_moeExperts > 0) {
                TokenMoEFFN *moe = dynamic_cast<TokenMoEFFN *>(&m_stack.back()->ffn());
                if (moe == nullptr) {
                    throw std::logic_error("RL::layers::TransformerEncoder: tokenMoE 工厂没有产出 TokenMoEFFN");
                }
                m_tokenMoes.push_back(moe);
            }
        }
        if (m_finalNorm) { m_lnFinal.reset(new LayerNorm(dim, eps)); }
        buildParamLists();
    }

    const char *name() const override { return "TransformerEncoder"; }

    /* ---------------- 形状 / 读数 ---------------- */
    int dim() const { return m_dim; }
    int heads() const { return m_heads; }
    int layerCount() const { return m_layers; }
    int ffnHidden() const { return m_ffn; }
    bool causal() const { return m_causal; }
    bool usePos() const { return m_usePos; }
    bool finalNormEnabled() const { return m_finalNorm; }
    int posLength() const { return m_posLen; }

    void setCausal(bool on)
    {
        m_causal = on;
        for (auto &l : m_stack) { l->setCausal(on); }
    }
    /* 位置嵌入与其梯度（诊断/不变量测试用；usePos=false 时为空张量） */
    Tensor &positional() { return m_pos; }
    Tensor *positionalGrad() { return m_posGrad; }

    int64_t paramCount() const override
    {
        int64_t t = (m_usePos ? (int64_t)m_posLen * m_dim : 0);
        for (const auto &l : m_stack) { t += l->paramCount(); }
        if (m_finalNorm) { t += m_lnFinal->paramCount(); }
        return t;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
        for (auto &l : m_stack) { l->zeroGrad(); }
        if (m_finalNorm) { m_lnFinal->zeroGrad(); }
    }

    Transformer &layer(int i) { return *m_stack[(std::size_t)i]; }

    /* ---------------- token 级 MoE 的转发（未启用时全部空操作） ---------------- */
    int tokenMoECount() const { return (int)m_tokenMoes.size(); }
    int tokenMoEExperts() const { return m_moeExperts; }
    int tokenMoETopK() const { return m_moeTopK; }
    TokenMoEFFN *tokenMoE(int i) { return m_tokenMoes[(std::size_t)i]; }
    /* 每个 token 级 MoE 层的专家使用直方图（坍缩诊断，规则 7: 计数而不是读代码推断） */
    void tokenMoEUsage(std::vector<std::vector<long long>> &out) const
    {
        out.clear();
        out.reserve(m_tokenMoes.size());
        for (TokenMoEFFN *m : m_tokenMoes) {
            std::vector<long long> u;
            m->usageSnapshot(u);
            out.push_back(u);
        }
    }
    void tokenMoESetLossFreeBias(bool on, float rate)
    {
        for (TokenMoEFFN *m : m_tokenMoes) { m->setLossFreeBias(on, rate); }
    }
    void tokenMoEUpdateBias()
    {
        for (TokenMoEFFN *m : m_tokenMoes) { m->updateLossFreeBias(); }
    }
    void tokenMoEAddAux(float coef)
    {
        for (TokenMoEFFN *m : m_tokenMoes) { m->addAuxGradient(coef); }
    }
    void tokenMoEResetBatchStats()
    {
        for (TokenMoEFFN *m : m_tokenMoes) { m->resetBatchStats(); }
    }
    void tokenMoEResetUsage()
    {
        for (TokenMoEFFN *m : m_tokenMoes) { m->resetUsage(); }
    }

    /* ---------------- 前向 ---------------- */
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "TransformerEncoder::forward");
        if (x.rank() != 2 && x.rank() != 3) {
            throw std::invalid_argument("RL::layers::TransformerEncoder::forward: 输入必须是 (T,D)"
                                        " 或 (B,T,D)");
        }
        const int last = x.rank() - 1;
        if ((int)x.shape()[last] != m_dim) {
            throw std::invalid_argument("RL::layers::TransformerEncoder::forward: 末维 " +
                                        std::to_string((long long)x.shape()[last]) +
                                        " 与 dim " + std::to_string(m_dim) + " 不符");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        const int T = (int)xc.shape()[x.rank() - 2];
        const int B = (xc.rank() == 3) ? (int)xc.shape()[0] : 1;
        m_x = xc;
        m_T = T;
        m_B = B;
        m_was2d = (x.rank() == 2);

        /* 位置嵌入: 首次前向确定长度并分配 */
        if (m_usePos) {
            if (m_posLen == 0) {
                m_posLen = T;
                m_pos = Tensor{T, m_dim};
                initUniform(m_pos, -0.02f, 0.02f, 0x9E3779B9u);
                const float s = 1.0f / std::sqrt((float)m_dim);
                float *p = m_pos.data();
                for (int64_t i = 0; i < m_pos.numel(); ++i) { p[i] *= s; }
                m_posGradStore = Tensor{T, m_dim};
                m_posGradStore.fill(0.0f);
                buildParamLists();
            } else if (m_posLen != T) {
                throw std::invalid_argument("RL::layers::TransformerEncoder: 序列长度从 " +
                                            std::to_string(m_posLen) + " 变成 " +
                                            std::to_string(T) + "（位置嵌入长度固定，不静默适配）");
            }
        }

        const Shape btd{B, T, m_dim};
        Tensor cur = (xc.rank() == 2) ? xc.view(btd) : xc;
        if (m_usePos) {
            cur = cur.clone();
            const float *pp = m_pos.data();
            float *cp = cur.data();
            const int64_t per = (int64_t)T * m_dim;
            for (int b = 0; b < B; ++b) {
                float *cb = cp + b * per;
                for (int64_t i = 0; i < per; ++i) { cb[i] += pp[i]; }
            }
        }
        m_afterPos = cur;
        for (auto &l : m_stack) { cur = l->forward(cur); }
        if (m_finalNorm) { cur = m_lnFinal->forward(cur); }
        m_out3 = cur;
        return m_was2d ? cur.view(Shape{T, m_dim}) : cur;
    }

    /* ---------------- 反向 ---------------- */
    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "TransformerEncoder::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::TransformerEncoder::backward: 先 forward"); }
        if (dY.numel() != m_x.numel()) {
            throw std::invalid_argument("RL::layers::TransformerEncoder::backward: dY 元素数不符");
        }
        const Tensor dyc = dY.isContiguous() ? dY : dY.contiguous();
        Tensor dCur = (dyc.rank() == 2) ? dyc.view(Shape{m_B, m_T, m_dim}) : dyc;
        if (m_finalNorm) { dCur = m_lnFinal->backward(dCur); }
        for (int i = m_layers - 1; i >= 0; --i) {
            dCur = m_stack[(std::size_t)i]->backward(dCur);
        }
        /* 位置嵌入是加法路由: 同一份梯度累加进 pos */
        if (m_usePos) {
            const float *dp = dCur.data();
            float *gp = m_posGrad->data();
            const int64_t per = (int64_t)m_T * m_dim;
            for (int b = 0; b < m_B; ++b) {
                const float *db = dp + b * per;
                for (int64_t i = 0; i < per; ++i) { gp[i] += db[i]; }
            }
        }
        return m_was2d ? dCur.view(Shape{m_T, m_dim}) : dCur;
    }

private:
    void buildParamLists()
    {
        m_params.clear();
        m_grads.clear();
        if (m_usePos && m_pos.valid() && m_posGradStore.valid()) {
            m_params.push_back(&m_pos);
            m_grads.push_back(&m_posGradStore);
            m_posGrad = &m_posGradStore;
        } else {
            m_posGrad = nullptr;
        }
        auto take = [this](iLayer &l) {
            for (Tensor *p : l.params()) { m_params.push_back(p); }
            for (Tensor *g : l.grads()) { m_grads.push_back(g); }
        };
        for (auto &l : m_stack) { take(*l); }
        if (m_finalNorm) { take(*m_lnFinal); }
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::TransformerEncoder: 参数表与梯度表长度不一致");
        }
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

    int m_dim = 0, m_heads = 0, m_layers = 0, m_ffn = 0;
    bool m_causal = false, m_usePos = true, m_finalNorm = true;
    int m_moeExperts = 0, m_moeTopK = 1;
    unsigned m_moeSeed = 0x70C4E5u;
    int m_T = 0, m_B = 0, m_posLen = 0;
    bool m_was2d = true;

    std::vector<std::unique_ptr<Transformer>> m_stack;
    std::vector<TokenMoEFFN *> m_tokenMoes;   /* 非拥有: 指向某层的 FFN 段 */
    std::unique_ptr<LayerNorm> m_lnFinal;
    Tensor m_pos;              /* (T,D) 可学位置嵌入 */
    Tensor m_posGradStore;
    Tensor *m_posGrad = nullptr;

    Tensor m_x, m_afterPos, m_out3;
    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_TRANSFORMER_ENCODER_H
