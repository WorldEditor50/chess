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
 *        │  Blocks × Transformer(pre-LN, 双向注意力, FFN dff=3·tokDim)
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
#include "model/param_initializer.h"
#include "layers/linear.h"
#include "layers/transformer.h"
#include "layers/transformer_encoder.h"

namespace RL {
namespace layers {

template <class ActTag = policies::Gelu>
class SeqTransformer : public iLayer
{
public:
    /*
     *  dff = 0 ⇒ 3·tokDim（设计文档 D7 的默认口径; 标准 4× 也可以显式传）。
     *  blocks 层 Transformer 串联; usePos=false 用于不变量测试（关掉位置嵌入后
     *  整层对 token 置换应当等变）。
     */
    SeqTransformer(int stateDim, int seqLen, int tokDim, int heads, int blocks,
                   int dff = 0, bool usePos = true, float eps = 1e-5f, unsigned seed = 0u)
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

        /*
         *  层栈交给 `TransformerEncoder`（usePos=false / finalNorm=false / attnBias=true）:
         *  位置嵌入与 embed/outProj 仍归本类管，这样参数量与设计文档 §4.1 的
         *  91,731 保持逐项一致（编码器那边若加了 pos/finalLN 就会变 91,731+）。
         */
        /* C5-A5: 激活就是本模板参数 ActTag（不再有运行期枚举分派） */
        m_enc.reset(new TransformerEncoder<ActTag>(tokDim, heads, blocks, m_dff,
                                                   /*causal=*/false, /*usePos=*/false,
                                                   /*finalNorm=*/false, eps,
                                                   seed ? seed : 0u, /*attnBias=*/true));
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
        return m_embed.paramCount() + (int64_t)m_pos.numel() + m_enc->paramCount() +
               m_outProj.paramCount();
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
        m_embed.zeroGrad();
        m_enc->zeroGrad();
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

        /* 3) 层栈交给 TransformerEncoder（内部按 (1,T,D) 走） */
        const Shape btd{1, m_seqLen, m_tokDim};
        const Tensor encOut = m_enc->forward(m_x0.view(btd));
        Tensor cur = encOut.view(Shape{m_seqLen, m_tokDim});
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

        /* 2) outProj -> 层栈 (TransformerEncoder 内部逆序) */
        Tensor dCur = m_outProj.backward(dYs);          /* (T, tokDim) */
        const Shape btd{1, m_seqLen, m_tokDim};
        const Tensor dEnc = m_enc->backward(dCur.view(btd));
        dCur = dEnc.view(Shape{m_seqLen, m_tokDim});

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
        take(*m_enc);                          /* 层栈的参数/梯度由编码器持有 */
        take(m_outProj);
        if (m_params.size() != m_grads.size()) {
            throw std::logic_error("RL::layers::SeqTransformer: 参数表与梯度表长度不一致");
        }
        m_gPos = &m_gPosStore;
    }

    static void initUniform(Tensor &t, float lo, float hi, unsigned seed)
    {
        init::Lcg state = seed ? seed : 0x1234567u;
        init::uniformRange(t, lo, hi, state);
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
    std::unique_ptr<TransformerEncoder<ActTag>> m_enc;   /* 层栈 (位置嵌入/embed/outProj 仍归本类) */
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

/* ---------------------------------------------------------------------------
 *  装配层: `ActKind` -> 标签。`SeqTransformer` 的调用方大多把"激活"从配置里读出来
 *  （运行期枚举），所以这里保留一个按枚举分派的入口 —— 与 `makeFeedForward` /
 *  `makeTransformer` / `makeTransformerEncoder` 同一个收口点，**类里**不再出现 ActKind。
 * ------------------------------------------------------------------------- */
inline std::unique_ptr<iLayer> makeSeqTransformer(ActKind kind, int stateDim, int seqLen, int tokDim,
                                                  int heads, int blocks, int dff = 0,
                                                  bool usePos = true, float eps = 1e-5f,
                                                  unsigned seed = 0u)
{
    switch (kind) {
    case ActKind::Tanh:
        return std::unique_ptr<iLayer>(new SeqTransformer<policies::Tanh>(
            stateDim, seqLen, tokDim, heads, blocks, dff, usePos, eps, seed));
    case ActKind::Relu:
        return std::unique_ptr<iLayer>(new SeqTransformer<policies::Relu>(
            stateDim, seqLen, tokDim, heads, blocks, dff, usePos, eps, seed));
    case ActKind::Gelu:
        return std::unique_ptr<iLayer>(new SeqTransformer<policies::Gelu>(
            stateDim, seqLen, tokDim, heads, blocks, dff, usePos, eps, seed));
    case ActKind::GeluErf:
        return std::unique_ptr<iLayer>(new SeqTransformer<policies::GeluErf>(
            stateDim, seqLen, tokDim, heads, blocks, dff, usePos, eps, seed));
    }
    throw std::invalid_argument("RL::layers::makeSeqTransformer: 未知激活种类（序号 " +
                                std::to_string((int)kind) + "）");
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_SEQ_TRANSFORMER_H
