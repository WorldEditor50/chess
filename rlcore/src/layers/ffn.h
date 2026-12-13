/*
 * ============================================================================
 *  rlcore/layers/ffn.h - FFN（喂给 pre-LN Transformer 的 D->hidden->D 两层）
 * ============================================================================
 *
 *  C5 形态 A 的第 1 步：把 FFN 从 `transformer.h` 里搬出来并**模板化**。
 *
 *      FeedForward<Act>  —— 激活在**编译期**由标签类型 `Act`（policies/）定死
 *
 *  为什么必须模板化（而不是继续用运行期 `ActKind`）:
 *    * 形态 A 的目标是"变体靠换类型、热路径零分支"（规则 9）。`FeedForward` 是每个
 *      block 都要建的对象，激活是它唯一的变体维度 —— 用标签把它定死之后，FFN 内部
 *      没有任何"按 kind 选实现"的分支，也不再有 `unique_ptr<iActivation>` 那次间接调用。
 *    * `ActKind` **不消失**：它留在**装配层**（`makeFeedForward(ActKind, …)`），
 *      只出现一次、且只在"从配置/权重里读出来的那个枚举值"上分派一次。
 *
 *  向后兼容（这一轮的硬约束）:
 *    * 旧的 `layers::FeedForward(dim, hidden, ActKind::Gelu, seed)` 仍然能编、数值
 *      **逐位相同**：它现在走 `makeFeedForward(kind, …)`，返回 `unique_ptr<iLayer>`
 *      指向 `FeedForward<Gelu>`。`test_rlcore_policies` 的 [E] 节就是拿它跟标签版
 *      `memcmp` 对拍的（93 项），本步不许动那个读数。
 *    * `TaggedFeedForward<Act>`（`policy_layers.h` 里的旧标签版）改成**派生类**，
 *      继承同一份实现 ⇒ 两条路永远是同一个数值，不会再各自漂。
 *
 *  形状/语义不变：x (rows, dim) -> (rows, dim)；up: dim->hidden，down: hidden->dim，
 *  都是带 bias 的 Linear；激活夹在中间。种子与迁移前**逐字一致**
 *  （`seed?seed:0xC0FFEE`、`seed?seed+65537:65537`）—— 同一个 seed 造出的权重逐位相同，
 *  这是"旧权重可加载"的基础。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_FFN_H
#define RLCORE_LAYERS_FFN_H

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "policies/policies.h"

namespace RL {
namespace layers {

/* ---------------------------------------------------------------------------
 *  编译期激活: 把政策标签包成 iActivation（只为实现 iActivation 的契约；
 *  `FeedForward<Act>` 用它时是**具体类型成员**，不走指针、不做虚分派）。
 *  名字用标签的 `name()`（"gelu" / "relu" / "tanh" / "gelu-erf"）——
 *  日志里能一眼看出走的是标签路，与枚举路的 "Gelu"/"Relu" 刻意不同名。
 * ------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------
 *  FeedForward<Act> —— 激活在编译期定死
 * ------------------------------------------------------------------------- */
template <class ActTag = policies::Gelu>
class FeedForward : public iLayer
{
public:
    FeedForward(int dim, int hidden, unsigned seed = 0u)
        : m_dim(dim), m_hidden(hidden),
          m_up(dim, hidden, true, seed ? seed : 0xC0FFEEu),
          m_down(hidden, dim, true, seed ? seed + 65537u : 65537u)
    {
        if (dim <= 0 || hidden <= 0) {
            throw std::invalid_argument("RL::layers::FeedForward: 维度必须为正");
        }
        m_modules = { &m_up, &m_act, &m_down };
        for (iLayer *m : m_modules) {
            const std::vector<Tensor *> ps = m->params();
            for (Tensor *p : ps) { m_paramFlat.push_back(p); }
            const std::vector<Tensor *> &gs = m->grads();
            for (Tensor *g : gs) { m_gradFlat.push_back(g); }
        }
    }

    const char *name() const override { return "FeedForward"; }
    int64_t paramCount() const override { return m_up.paramCount() + m_down.paramCount(); }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "FeedForward::forward");     /* (rows, dim) */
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
    /* 与迁移前同一语义：枚举路给 "Gelu"，标签路给 "gelu"（名字不同是有意的） */
    const char *activationName() const { return ActTag::name(); }
    Linear &up() { return m_up; }
    Linear &down() { return m_down; }

private:
    int m_dim, m_hidden;
    Linear m_up, m_down;
    TaggedActivation<ActTag> m_act;   /* 具体类型成员: 无指针、无虚分派 */
    std::vector<iLayer *> m_modules;
    std::vector<Tensor *> m_paramFlat;
    std::vector<Tensor *> m_gradFlat;
};

/* ---------------------------------------------------------------------------
 *  装配层：`ActKind` -> 标签 -> 具体类型。**全工程唯一**按激活枚举分派的地方。
 *  返回 `unique_ptr<iLayer>`（调用方本来就拿 iLayer，见 Transformer 的 FFNFactory）。
 * ------------------------------------------------------------------------- */
inline std::unique_ptr<iLayer> makeFeedForward(ActKind kind, int dim, int hidden, unsigned seed)
{
    switch (kind) {
    case ActKind::Tanh:    return std::unique_ptr<iLayer>(new FeedForward<policies::Tanh>(dim, hidden, seed));
    case ActKind::Relu:    return std::unique_ptr<iLayer>(new FeedForward<policies::Relu>(dim, hidden, seed));
    case ActKind::Gelu:    return std::unique_ptr<iLayer>(new FeedForward<policies::Gelu>(dim, hidden, seed));
    case ActKind::GeluErf: return std::unique_ptr<iLayer>(new FeedForward<policies::GeluErf>(dim, hidden, seed));
    }
    /* 未知枚举值: 响亮失败（与 `actSpec` 同一纪律；name 查询那条路才给 "?"） */
    throw std::invalid_argument("RL::layers::makeFeedForward: 未知激活种类（序号 " +
                                std::to_string((int)kind) + "）");
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_FFN_H
