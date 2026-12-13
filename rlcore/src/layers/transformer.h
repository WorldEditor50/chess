/*
 * ============================================================================
 *  rlcore/layers/transformer.h - FFN 与 Transformer (pre-LN, 残差)
 * ============================================================================
 *
 *  结构照搬 chinesechess/src/rl/transformer.hpp（transformer.hpp 头注的公式逐项一致）:
 *
 *      x_norm1 = LayerNorm1(x)
 *      attn    = MultiHeadAttention(x_norm1)        # 可选因果掩码
 *      x_res1  = x + attn                           # 残差 1
 *      x_norm2 = LayerNorm2(x_res1)
 *      ffn     = Linear_down(act(Linear_up(x_norm2)))   # Up -> 激活 -> Down
 *      o       = x_res1 + ffn                       # 残差 2
 *
 *  用 **Pre-LN**（归一化放在子层之前）: 残差主路不经过归一化, 深层梯度更稳。
 *  反向（三路相加，注意每一步都穿自己的 LN）:
 *      dX1 = dY + LN2.backward(FFN.backward(dY))
 *      dX  = dX1 + LN1.backward(ATTN.backward(dX1))
 *
 *  形状:  x (B,T,D) -> y (B,T,D)。D 必须能被 heads 整除。
 *  专家/骨干复用: 这两个类只管"装配 + 反向编排", 每层的数值都在
 *  layers::{Linear,LayerNorm,MultiHeadAttention,激活} 和 linalg::* 里，
 *  本文件不出现任何矩阵循环（架构文档 §3.6 的成员边界）。
 *
 *  [C5 形态 A 第 1 步] `FeedForward` 已搬到 `layers/ffn.h` 并**模板化**
 *  （激活在编译期由 policies 标签定死）；本文件只 include 它，装配层用的
 *  `makeFeedForward(ActKind, …)` 是全工程唯一按激活枚举分派的地方。
 *
 *  因果掩码: `Transformer(dim, heads, ..., causal=true)` 时把注意力设为因果
 *  （scores 上三角置 −1e30 ⇒ softmax 严格 0）。掩码作用于 logits, 反向无需补代码。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_TRANSFORMER_H
#define RLCORE_LAYERS_TRANSFORMER_H

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/ffn.h"
#include "layers/layer.h"
#include "layers/layernorm.h"
#include "layers/linear.h"
#include "layers/mha.h"

namespace RL {
namespace layers {

/* ============================ Transformer ============================ */
/*
 *  C5 形态 A 第 2 步：`Transformer` 按**激活标签**模板化。
 *
 *      Transformer<policies::Gelu>          —— 生产默认（GELU tanh 近似）
 *      Transformer<policies::GeluErf>       —— legacy/棋侧口径（精确 erf）
 *      Transformer<policies::Relu/Tanh>     —— 其余变体
 *
 *  唯一的运行期入口是 `makeTransformer(ActKind, …)`（装配层，全工程唯一按激活枚举
 *  分派的地方）；`ActKind` 从此不进这个类。
 *
 *  FFN 仍可插拔（`ffnFactory`）: 为 nullptr 时用 `FeedForward<ActTag>`（默认）；
 *  传工厂就把 FFN 段换成别的东西（`TokenMoEFFN`，见 layers/token_moe.h）。
 *  两种形态的**构造点不同**（工厂是运行期多态、默认是编译期类型），但对外都是
 *  `iLayer*`，所以 `Transformer` 的实现里看不到任何"是哪种 FFN"的分支
 *  —— "换 FFN"仍是唯一变量（token_moe_design.md §2 的纪律）。
 */
using FFNFactory = std::function<std::unique_ptr<iLayer>(int dim, int hidden)>;

template <class ActTag = policies::Gelu>
class Transformer : public iLayer
{
public:
    /*
     *  ffnHidden = 0 时取 4·dim (chess 的 Transformer 默认 d_ff = 4·d_model)。
     *  causal 默认 **true**: block 最常见的用法是自回归/序列骨干; 要双向注意力显式传 false。
     *  attnBias: q/k/v 投影是否带 bias。默认 false (与 layers::MultiHeadAttention 一致,
     *  也让既有闸门读数不变); 序列 Transformer (`SeqTransformer`) 按设计文档 §4.1 的口径
     *  传 true —— 那 3×tokDim 个参数正是 91,731 与 91,347 的差。
     */
    Transformer(int dim, int heads, int ffnHidden = 0, bool causal = true, float eps = 1e-5f,
                unsigned seed = 0u, bool attnBias = false, FFNFactory ffnFactory = nullptr)
        : m_dim(dim), m_heads(heads),
          m_ln1(dim, eps),
          m_attn(dim, heads, attnBias),
          m_ln2(dim, eps)
    {
        if (dim <= 0 || heads <= 0 || (dim % heads) != 0) {
            throw std::invalid_argument("RL::layers::Transformer: dim 必须能被 heads 整除");
        }
        const int ffnHiddenEff = ffnHidden > 0 ? ffnHidden : 4 * dim;
        if (ffnFactory) {
            m_ffn = ffnFactory(dim, ffnHiddenEff);
            if (!m_ffn) { throw std::invalid_argument("RL::layers::Transformer: ffnFactory 返回空指针"); }
        } else {
            /* 默认 FFN: 激活在**编译期**由 ActTag 定死（无枚举、无 switch） */
            m_ffn.reset(new FeedForward<ActTag>(dim, ffnHiddenEff, seed ? seed + 1u : 1u));
        }
        m_attn.setCausal(causal);
        m_modules = { &m_ln1, &m_attn, m_ffn.get(), &m_ln2 };
        for (iLayer *m : m_modules) {
            const std::vector<Tensor *> ps = m->params();
            for (Tensor *p : ps) { m_paramFlat.push_back(p); }
            const std::vector<Tensor *> &gs = m->grads();
            for (Tensor *g : gs) { m_gradFlat.push_back(g); }
        }
    }

    const char *name() const override { return "Transformer"; }
    int64_t paramCount() const override
    {
        return m_ln1.paramCount() + m_attn.paramCount() + m_ffn->paramCount() + m_ln2.paramCount();
    }

    void setCausal(bool on) { m_attn.setCausal(on); m_causal = on; }
    bool causal() const { return m_causal; }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 3, "Transformer::forward");
        if ((int)x.shape()[2] != m_dim) {
            throw std::invalid_argument("RL::layers::Transformer: 末维与 dim 不符");
        }
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        m_x = xc;
        m_h1 = m_ln1.forward(xc);                    /* (B,T,D) */
        const Tensor a = m_attn.forward(m_h1);       /* (B,T,D) */
        m_x1 = addTensors(xc, a);                    /* 残差 1 */
        m_h2 = m_ln2.forward(m_x1);
        /* FFN 在 (B*T, D) 上做 (Linear 是 2 维的) */
        const int rows = (int)(m_x1.numel() / (int64_t)m_dim);
        const Tensor f = m_ffn->forward(m_h2.view(Shape{rows, m_dim}));
        return addTensors(m_x1, f.view(m_x1.shape()));
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Transformer::backward: 先 forward"); }
        detail::requireInput(dY, 3, "Transformer::backward");
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        const int rows = (int)(m_x.numel() / (int64_t)m_dim);

        /* FFN 路径: dY -> ffn -> ln2 ; 结果与 dY 相加得到 dL/dx1 */
        const Tensor dF = m_ffn->backward(dYc.view(Shape{rows, m_dim}));
        const Tensor dX1FromFfn = m_ln2.backward(dF.view(m_x1.shape()));
        const Tensor dX1 = addTensors(dYc, dX1FromFfn);

        /* 注意力路径: dX1 -> attn -> ln1 */
        const Tensor dH1 = m_attn.backward(dX1);
        const Tensor dXFromAttn = m_ln1.backward(dH1);
        return addTensors(dX1, dXFromAttn);
    }

    std::vector<Tensor *> params() override { return m_paramFlat; }
    const std::vector<Tensor *> &grads() const override { return m_gradFlat; }
    void zeroGrad() override
    {
        for (iLayer *m : m_modules) { m->zeroGrad(); }
    }

    LayerNorm &ln1() { return m_ln1; }
    MultiHeadAttention &attention() { return m_attn; }
    iLayer &ffn() { return *m_ffn; }
    LayerNorm &ln2() { return m_ln2; }
    int dim() const { return m_dim; }
    int heads() const { return m_heads; }

private:
    static Tensor addTensors(const Tensor &a, const Tensor &b)
    {
        if (a.numel() != b.numel()) {
            throw std::invalid_argument("RL::layers::Transformer: 残差两侧元素数不同");
        }
        Tensor out = a.clone();
        const float *bp = b.data();
        float *op = out.data();
        for (int64_t i = 0; i < out.numel(); ++i) { op[i] += bp[i]; }
        return out;
    }

    int m_dim, m_heads;
    LayerNorm m_ln1;
    MultiHeadAttention m_attn;
    std::unique_ptr<iLayer> m_ffn;
    LayerNorm m_ln2;
    bool m_causal = true;

    Tensor m_x, m_h1, m_x1, m_h2;      /* 反向需要的中间量 */
    std::vector<iLayer *> m_modules;
    std::vector<Tensor *> m_paramFlat;
    std::vector<Tensor *> m_gradFlat;
};

/* ---------------------------------------------------------------------------
 *  装配层: 按标签直接造（编译期已知激活的调用方用这个，不经过任何枚举）
 * ------------------------------------------------------------------------- */
template <class ActTag>
inline std::unique_ptr<iLayer> makeTransformerOf(int dim, int heads, int ffnHidden = 0,
                                                 bool causal = true, float eps = 1e-5f,
                                                 unsigned seed = 0u, bool attnBias = false)
{
    return std::unique_ptr<iLayer>(
        new Transformer<ActTag>(dim, heads, ffnHidden, causal, eps, seed, attnBias));
}

/* ---------------------------------------------------------------------------
 *  装配层: 运行期枚举 -> 标签。**全工程唯一**按激活枚举分派 Transformer 的地方
 *  （与 `makeFeedForward` 一起构成"枚举只在这里出现一次"的收口点；C5-A6 会把它
 *  写进架构文档的 §「装配」小节）。未知枚举值响亮抛异常。
 * ------------------------------------------------------------------------- */
inline std::unique_ptr<iLayer> makeTransformer(ActKind kind, int dim, int heads, int ffnHidden = 0,
                                               bool causal = true, float eps = 1e-5f,
                                               unsigned seed = 0u, bool attnBias = false,
                                               FFNFactory ffnFactory = nullptr)
{
    switch (kind) {
    case ActKind::Tanh:
        return std::unique_ptr<iLayer>(new Transformer<policies::Tanh>(
            dim, heads, ffnHidden, causal, eps, seed, attnBias, ffnFactory));
    case ActKind::Relu:
        return std::unique_ptr<iLayer>(new Transformer<policies::Relu>(
            dim, heads, ffnHidden, causal, eps, seed, attnBias, ffnFactory));
    case ActKind::Gelu:
        return std::unique_ptr<iLayer>(new Transformer<policies::Gelu>(
            dim, heads, ffnHidden, causal, eps, seed, attnBias, ffnFactory));
    case ActKind::GeluErf:
        return std::unique_ptr<iLayer>(new Transformer<policies::GeluErf>(
            dim, heads, ffnHidden, causal, eps, seed, attnBias, ffnFactory));
    }
    throw std::invalid_argument("RL::layers::makeTransformer: 未知激活种类（序号 " +
                                std::to_string((int)kind) + "）");
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_TRANSFORMER_H
