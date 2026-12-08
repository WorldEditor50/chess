/*
 * ============================================================================
 *  rlcore/layers/seq_transformer.h - 完整的序列 Transformer 编码器 (M7)
 * ============================================================================
 *
 *  迁移自 chinesechess/src/rl/seq_transformer.hpp 的 `SeqTransformerExpert`
 *  （设计文档已迁入 rlcore/docs/seq_transformer_design.md，本节的口径全部以它为准）。
 *
 *  数据流 (T = seqLen 个 token, 特征维 featDim = stateDim / T):
 *
 *      状态 (stateDim,)  按"平面优先"布局:  state[f * T + t]
 *        │  gather:  X[t][f] = state[f*T + t]      —— 按 token 切成 (T, featDim)
 *        ▼
 *      X  (T, featDim)
 *        │  embed = Linear(featDim -> tokDim)       (T, tokDim)
 *        │  + pos (T, tokDim, 可学, 可关)            位置嵌入是**加法路由**
 *        ▼
 *      X0 (T, tokDim)
 *        │  Blocks × TransformerBlock(pre-LN, 双向注意力, FFN dff=3·tokDim)
 *        ▼
 *      XN (T, tokDim)
 *        │  outProj = Linear(tokDim -> featDim)      (T, featDim)
 *        ▼  scatter:  out[f*T + t] = Y[t][f]          —— 与 gather 互逆
 *      输出 (stateDim,)
 *
 *  为什么"每格一个 token" 而不是"每平面一个 token"（设计文档 D2）: 平面只有十几个、
 *  token 太少; 而 T 个格子有棋盘语义, 注意力能自己学"谁该看谁"; 输出侧还能**逐格**
 *  投影回 featDim（参数是 tokDim·featDim, 而不是 flatten 后的 tokDim·stateDim）。
 *
 *  这**不是** chess 里那个旧的 `MultiHeadAttention` 形态（那是单向量 (d×1)、
 *  q·kᵀ 外积、全局 softmax ⇒ 输出被 dk 倍压掉）: 这里走 rlcore 的
 *  layers::MultiHeadAttention, 打分是 (T,T)、softmax **按 key 轴逐行**归一,
 *  输出量级与 T、dk 都无关。设计文档 §7 有逐项对照。
 *
 *  形状约定: 输入输出都是 (stateDim,) 或 (1,stateDim); 内部全部按 (T, featDim) /
 *  (T, tokDim) 的行主序缓冲走。
 *
 *  初始化口径 (对照设计文档 §4.2):
 *    * chess 的 `scaleFcInit` 是 U(-1,1)·(1/√fan_in); rlcore 的 layers::Linear 用的是
 *      **Xavier-uniform ±√(6/(in+out))** —— 两者量级同档 (都是 fan_in 归一), 但不是
 *      逐位同一口径。想与 chess 的权重文件逐位对拍时必须显式复制权重, 不能靠"同种子";
 *    * 位置嵌入 U(-0.02, 0.02) 再乘 1/√tokDim (与设计文档一致);
 *    * LayerNorm 的 γ=1, β=0 (layers::LayerNorm 的默认初值)。
 *
 *  尺寸校验（设计文档 D11: 必须**响亮失败**, 不许静默取整）:
 *    * stateDim % seqLen != 0 ⇒ throw;
 *    * tokDim % heads != 0 ⇒ throw。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_SEQ_TRANSFORMER_H
#define RLCORE_LAYERS_SEQ_TRANSFORMER_H

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/transformer.h"

namespace RL {
namespace layers {

class SeqTransformer : public iLayer
{
public:
    /*
     *  dff = 0 ⇒ 3·tokDim（设计文档 D7 的默认口径; 标准 4× 也可以显式传）。
     *  blocks 层 TransformerBlock 串联; usePos=false 用于不变量测试（关掉位置嵌入后
     *  整层对 token 置换应当等变）。
     */
    SeqTransformer(int stateDim, int seqLen, int tokDim, int heads, int blocks,
                   int dff = 0, bool usePos = true, ActKind act = ActKind::Gelu,
                   float eps = 1e-5f, unsigned seed = 0u)
        : m_stateDim(stateDim), m_seqLen(seqLen),
          m_featDim((seqLen > 0) ? (stateDim / seqLen) : 0),
          m_tokDim(tokDim), m_heads(heads), m_blocksN(blocks),
          m_dff(dff > 0 ? dff : 3 * tokDim),
          m_usePos(usePos),
          m_embed(m_featDim, tokDim, true, seed ? seed : 0xA11CEu),
          m_outProj(tokDim, m_featDim, true, seed ? seed + 99991u : 99991u),
          m_pos(seqLen, tokDim)
    {
        if (stateDim <= 0) { throw std::invalid_argument("RL::layers::SeqTransformer: stateDim 必须为正"); }
        if (seqLen <= 0) { throw std::invalid_argument("RL::layers::SeqTransformer: seqLen 必须为正"); }
        if (stateDim % seqLen != 0) {
            throw std::invalid_argument("RL::layers::SeqTransformer: stateDim(" +
                                        std::to_string(stateDim) + ") 不能被 seqLen(" +
                                        std::to_string(seqLen) + ") 整除");
        }
        if (tokDim <= 0) { throw std::invalid_argument("RL::layers::SeqTransformer: tokDim 必须为正"); }
        if (heads <= 0 || tokDim % heads != 0) {
            throw std::invalid_argument("RL::layers::SeqTransformer: tokDim(" +
                                        std::to_string(tokDim) + ") 不能被 heads(" +
                                        std::to_string(heads) + ") 整除");
        }
        if (blocks <= 0) { throw std::invalid_argument("RL::layers::SeqTransformer: blocks 必须为正"); }

        /* 位置嵌入初始化: U(-0.02, 0.02) × 1/√tokDim (设计文档 §4.2) */
        initUniform(m_pos, -0.02f, 0.02f, (seed ? seed : 0xA11CEu) ^ 0x5F356495u);
        const float ps = 1.0f / std::sqrt((float)tokDim);
        float *pp = m_pos.data();
        for (int64_t i = 0; i < m_pos.numel(); ++i) { pp[i] *= ps; }
        m_gPosStore = Tensor{seqLen, tokDim};
        m_gPosStore.fill(0.0f);

        m_blocks.reserve((std::size_t)blocks);
        for (int b = 0; b < blocks; ++b) {
            /*
             *  每个 block: dim=tokDim, heads=heads, ffn=dff, 激活 act,
             *  **causal=false** —— 棋盘 token 之间没有时间顺序, 注意力必须双向
             *  (设计文档 §2 的 (T,T) 打分就是双向的)。
             */
            m_blocks.emplace_back(new TransformerBlock(
                tokDim, heads, m_dff, act, /*causal=*/false, eps,
                seed ? (seed + 1000u * (unsigned)(b + 1)) : (1000u * (unsigned)(b + 1)),
                /*attnBias=*/true));
        }

        rebuildParamLists();
    }

    const char *name() const override { return "SeqTransformer"; }

    /* ---------------- 形状 / 参数 ---------------- */
    int stateDim() const { return m_stateDim; }
    int seqLen() const { return m_seqLen; }
    int featDim() const { return m_featDim; }
    int tokDim() const { return m_tokDim; }
    int heads() const { return m_heads; }
    int blockCount() const { return m_blocksN; }
    int ffnHidden() const { return m_dff; }
    bool usePos() const { return m_usePos; }
    void setUsePos(bool on) { m_usePos = on; }

    int64_t paramCount() const override
    {
        int64_t total = m_embed.paramCount() + m_pos.numel() + m_outProj.paramCount();
        for (const auto &b : m_blocks) { total += b->paramCount(); }
        return total;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
        m_embed.zeroGrad();
        for (auto &b : m_blocks) { b->zeroGrad(); }
        m_outProj.zeroGrad();
    }

    /* 位置嵌入 (诊断/不变量测试用) */
    Tensor &positional() { return m_pos; }
    Tensor &positionalGrad() { return *m_gPos; }

    /* ---------------- 前向 ---------------- */
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "SeqTransformer::forward");
        if (x.rank() > 2) {
            throw std::invalid_argument("RL::seq_transformer::forward: 输入必须是 (stateDim,) 或 (1,stateDim)");
        }
        const bool was1d = (x.rank() == 1);
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        if ((int)xc.numel() != m_stateDim) {
            throw std::invalid_argument("RL::layers::SeqTransformer::forward: 元素数 " +
                                        std::to_string((long long)xc.numel()) + " != stateDim " +
                                        std::to_string(m_stateDim));
        }
        if (!was1d && xc.shape()[0] != 1) {
            throw std::invalid_argument("RL::layers::SeqTransformer::forward: v1 只支持单样本");
        }
        m_x = xc;
        m_was1d = was1d;

        /* 1) gather: (stateDim,) -> (T, featDim),  X[t][f] = state[f*T + t] */
        Tensor xs{m_seqLen, m_featDim};
        {
            const float *sp = xc.data();
            float *xp = xs.data();
            for (int t = 0; t < m_seqLen; ++t) {
                for (int f = 0; f < m_featDim; ++f) {
                    xp[(std::size_t)t * m_featDim + f] =
                        sp[(std::size_t)f * m_seqLen + t];
                }
            }
        }
        m_xs = xs;

        /* 2) embed + 位置嵌入 */
        m_x0 = m_embed.forward(xs);                     /* (T, tokDim) */
        if (m_usePos) {
            const float *pp = m_pos.data();
            float *y = m_x0.data();
            for (int64_t i = 0; i < m_x0.numel(); ++i) { y[i] += pp[i]; }
        }

        /* 3) Blocks (内部按 (1,T,D) 走, 因为 TransformerBlock 是 (B,T,D) 接口) */
        Tensor cur = m_x0;
        const Shape btd{1, m_seqLen, m_tokDim};
        for (auto &b : m_blocks) {
            const Tensor y = b->forward(cur.view(btd));
            cur = y.view(Shape{m_seqLen, m_tokDim});
        }
        m_cur = cur;

        /* 4) 逐 token 输出投影 + scatter: (T, tokDim) -> (stateDim,) */
        const Tensor y = m_outProj.forward(cur);        /* (T, featDim) */
        Tensor out{m_stateDim};
        {
            const float *yp = y.data();
            float *op = out.data();
            for (int t = 0; t < m_seqLen; ++t) {
                for (int f = 0; f < m_featDim; ++f) {
                    op[(std::size_t)f * m_seqLen + t] =
                        yp[(std::size_t)t * m_featDim + f];
                }
            }
        }
        return was1d ? out : out.view(Shape{1, m_stateDim});
    }

    /* ---------------- 反向 ---------------- */
    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "SeqTransformer::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::SeqTransformer::backward: 先 forward"); }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        if ((int)dYc.numel() != m_stateDim) {
            throw std::invalid_argument("RL::layers::SeqTransformer::backward: dY 元素数与 stateDim 不符");
        }

        /* 1) scatter 的逆: dL/dY[t][f] = dY[f*T + t] */
        Tensor dYs{m_seqLen, m_featDim};
        {
            const float *dp = dYc.data();
            float *yp = dYs.data();
            for (int t = 0; t < m_seqLen; ++t) {
                for (int f = 0; f < m_featDim; ++f) {
                    yp[(std::size_t)t * m_featDim + f] = dp[(std::size_t)f * m_seqLen + t];
                }
            }
        }

        /* 2) outProj -> blocks (逆序) */
        Tensor dCur = m_outProj.backward(dYs);          /* (T, tokDim) */
        const Shape btd{1, m_seqLen, m_tokDim};
        for (int b = m_blocksN - 1; b >= 0; --b) {
            const Tensor d = m_blocks[(std::size_t)b]->backward(dCur.view(btd));
            dCur = d.view(Shape{m_seqLen, m_tokDim});
        }

        /* 3) 位置嵌入是加法路由: 两条支路拿同一个梯度 (累加) */
        if (m_usePos) {
            const float *dp = dCur.data();
            float *gp = m_gPos->data();
            for (int64_t i = 0; i < m_gPos->numel(); ++i) { gp[i] += dp[i]; }
        }

        /* 4) embed 反向 + gather 的逆: (T, featDim) -> (stateDim,) */
        const Tensor dXs = m_embed.backward(dCur);      /* (T, featDim) */
        Tensor dState{m_stateDim};
        {
            const float *dp = dXs.data();
            float *op = dState.data();
            for (int t = 0; t < m_seqLen; ++t) {
                for (int f = 0; f < m_featDim; ++f) {
                    op[(std::size_t)f * m_seqLen + t] =
                        dp[(std::size_t)t * m_featDim + f];
                }
            }
        }
        return m_was1d ? dState : dState.view(Shape{1, m_stateDim});
    }

private:
    void rebuildParamLists()
    {
        /*
         *  ⚠ 这里**必须**收集各子层自己已经存在的梯度张量 (l.grads())，而不是用
         *  `detail::bindGrads` 另造一套 —— 子层的 backward 只往**它自己的**梯度表里
         *  累加；另造一套的话参数表与梯度表"形状对得上、值永远是 0"，有限差分闸门会
         *  直接红 (这一版就是这么被抓住的: embed.b 解析 0 vs 差分 -8.10)。
         */
        m_params.clear();
        m_grads.clear();
        auto take = [this](iLayer &l) {
            for (Tensor *p : l.params()) { m_params.push_back(p); }
            for (Tensor *g : l.grads()) { m_grads.push_back(g); }
        };
        take(m_embed);
        m_params.push_back(&m_pos);
        m_grads.push_back(&m_gPosStore);      /* 位置嵌入的梯度自己管 */
        for (auto &b : m_blocks) { take(*b); }
        take(m_outProj);
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::SeqTransformer: 参数表与梯度表长度不一致");
        }
        m_gPos = &m_gPosStore;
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

    int m_stateDim = 0;
    int m_seqLen = 0;
    int m_featDim = 0;
    int m_tokDim = 0;
    int m_heads = 0;
    int m_blocksN = 0;
    int m_dff = 0;
    bool m_usePos = true;
    bool m_was1d = true;

    Linear m_embed;
    Tensor m_pos;
    std::vector<std::unique_ptr<TransformerBlock>> m_blocks;
    Linear m_outProj;

    Tensor m_x;      /* forward 的输入 (stateDim,) */
    Tensor m_xs;     /* gather 结果 (T, featDim) */
    Tensor m_x0;     /* + 位置嵌入之后 (T, tokDim) */
    Tensor m_cur;    /* 最后一个 block 的输出 (T, tokDim) */

    std::vector<Tensor *> m_params;
    std::vector<Tensor *> m_grads;
    Tensor m_gPosStore;      /* 位置嵌入的梯度 (非子层, 自己管) */
    Tensor *m_gPos = nullptr;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_SEQ_TRANSFORMER_H
