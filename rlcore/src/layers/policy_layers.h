/*
 * ============================================================================
 *  rlcore/layers/policy_layers.h - 用 policies 标签实例化的层
 * ============================================================================
 *
 *  `layers::FeedForward` / `layers::Transformer` 的激活原本是运行期枚举 `ActKind`
 *  (一个 `switch` 造激活对象)。这里给出**编译期**版本:
 *
 *      TaggedActivation<policy::Gelu>       ~ layers::Gelu
 *      TaggedFeedForward<policy::Gelu>      ~ layers::FeedForward(dim, hidden, ActKind::Gelu)
 *      makeTaggedTransformer<policy::Gelu>()~ layers::Transformer(..., ActKind::Gelu)
 *
 *  两条路**都保留** (文档 §2.4 / §4 R4):
 *    * `ActKind` 枚举路径不动 (向后兼容, 现有调用点与读数不变);
 *    * 新代码用标签: `FeedForward` 的激活在编译期就定死, 热路径里没有 `switch`,
 *      也没有"哪个枚举值对应哪个算子"的隐式约定。
 *
 *  ⚠ 种子方案与 `layers::FeedForward` **逐字一致** (`seed?seed:0xC0FFEE`,
 *    `seed?seed+65537:65537`), 所以同一个 seed 造出来的两种 FeedForward 权重逐位相同 ——
 *    测试就是靠这一点做 1e-6 对拍的 (权重不同的话比出来的是"另一张网")。
 *
 *  `makeTaggedTransformer` 走 `layers::Transformer` 已有的 `FFNFactory` 钩子:
 *  只换 FFN 段 (唯一变量), 注意力/LayerNorm/残差一律复用同一份实现。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_POLICY_LAYERS_H
#define RLCORE_LAYERS_POLICY_LAYERS_H

#include <memory>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/transformer.h"
#include "policies/policies.h"

namespace RL {
namespace layers {

/* 把激活标签包成 iActivation (名字 = 标签的 name(), 日志里能一眼看出走的是哪条路) */
template <class ActTag>
class TaggedActivation : public iActivation
{
public:
    const char *name() const override { return ActTag::name(); }

protected:
    void apply(Tensor &y) override { ActTag::applyTo(y); }
    void applyBackward(Tensor &out, const Tensor &dY) override
    {
        ActTag::backwardTo(out, m_x, m_y, dY);
    }
};

template <class ActTag>
inline std::unique_ptr<iActivation> makeTaggedActivation()
{
    return std::unique_ptr<iActivation>(new TaggedActivation<ActTag>());
}

/* 与 layers::FeedForward 同结构, 激活在编译期定死 */
template <class ActTag>
class TaggedFeedForward : public iLayer
{
public:
    TaggedFeedForward(int dim, int hidden, unsigned seed = 0u)
        : m_dim(dim), m_hidden(hidden),
          m_up(dim, hidden, true, seed ? seed : 0xC0FFEEu),
          m_down(hidden, dim, true, seed ? seed + 65537u : 65537u)
    {
        if (dim <= 0 || hidden <= 0) {
            throw std::invalid_argument("RL::layers::TaggedFeedForward: 维度必须为正");
        }
        m_modules = {&m_up, &m_act, &m_down};
        for (iLayer *m : m_modules) {
            const std::vector<Tensor *> ps = m->params();
            for (Tensor *p : ps) { m_paramFlat.push_back(p); }
            const std::vector<Tensor *> &gs = m->grads();
            for (Tensor *g : gs) { m_gradFlat.push_back(g); }
        }
    }

    const char *name() const override { return "TaggedFeedForward"; }
    int64_t paramCount() const override { return m_up.paramCount() + m_down.paramCount(); }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "TaggedFeedForward::forward");
        const Tensor h = m_up.forward(x);
        const Tensor a = m_act.forward(h);
        return m_down.forward(a);
    }

    Tensor backward(const Tensor &dY) override
    {
        const Tensor da = m_down.backward(dY);
        const Tensor dh = m_act.backward(da);
        return m_up.backward(dh);
    }

    std::vector<Tensor *> params() override { return m_paramFlat; }
    const std::vector<Tensor *> &grads() const override { return m_gradFlat; }
    void zeroGrad() override
    {
        for (iLayer *m : m_modules) { m->zeroGrad(); }
    }

    int dim() const { return m_dim; }
    int hidden() const { return m_hidden; }
    const char *activationName() const { return ActTag::name(); }
    Linear &up() { return m_up; }
    Linear &down() { return m_down; }

private:
    int m_dim, m_hidden;
    Linear m_up, m_down;
    TaggedActivation<ActTag> m_act;
    std::vector<iLayer *> m_modules;
    std::vector<Tensor *> m_paramFlat;
    std::vector<Tensor *> m_gradFlat;
};

/*
 *  一个 pre-LN Transformer block, 但 FFN 段的激活走标签。
 *  注意力/LayerNorm/残差/因果掩码全部复用 `layers::Transformer` (走它的 FFNFactory 钩子),
 *  FFN 的种子与 ActKind 路径一致 (`seed ? seed+1 : 1`), 所以同一个 seed 两边权重相同。
 */
template <class ActTag>
inline std::unique_ptr<iLayer> makeTaggedTransformer(int dim, int heads, int ffnHidden = 0,
                                                     bool causal = true, float eps = 1e-5f,
                                                     unsigned seed = 0u, bool attnBias = false)
{
    const unsigned ffnSeed = seed ? seed + 1u : 1u;   /* 与 Transformer 内部 ActKind 版一致 */
    FFNFactory factory = [ffnSeed](int d, int h) {
        return std::unique_ptr<iLayer>(new TaggedFeedForward<ActTag>(d, h, ffnSeed));
    };
    return std::unique_ptr<iLayer>(new Transformer(dim, heads, ffnHidden, ActKind::Gelu, causal, eps,
                                                   seed, attnBias, factory));
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_POLICY_LAYERS_H
