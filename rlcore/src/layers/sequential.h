/*
 * ============================================================================
 *  rlcore/layers/sequential.h - 顺序复合层 (把一串 iLayer 当一个层用)
 * ============================================================================
 *
 *  规则 9 的"一个实现 = 一个类"里, **复合**也是类: 骨干 = 一串组件的顺序串接,
 *  于是"骨干"这个词就不需要另写一份前向/反向编排。前向按登记顺序、反向按逆序
 *  (每层自己缓存中间量, 与 `Transformer`/`FeedForward` 的口径一致)。
 *
 *  契约:
 *    * 只做编排, 不碰数值 —— 所有数值在各 stage 里;
 *    * `params()/grads()` 是各 stage 的**顺序摊平** (优化器/存盘/有限差分都按这个顺序);
 *    * 输入输出形状任意 (逐 stage 传递)。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_SEQUENTIAL_H
#define RLCORE_LAYERS_SEQUENTIAL_H

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "data/tensor.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

class Sequential : public iLayer
{
public:
    Sequential() = default;
    explicit Sequential(std::vector<std::unique_ptr<iLayer>> stages)
    {
        for (auto &s : stages) { add(std::move(s)); }
    }

    /* 追加一级 (nullptr 响亮失败: 静默跳过会得到一条少了半层的链) */
    void add(std::unique_ptr<iLayer> stage)
    {
        if (!stage) {
            throw std::invalid_argument("RL::layers::Sequential: 追加了空 stage");
        }
        m_own.push_back(std::move(stage));
        m_stages.push_back(m_own.back().get());
        for (Tensor *p : m_own.back()->params()) { m_paramFlat.push_back(p); }
        for (Tensor *g : m_own.back()->grads()) { m_gradFlat.push_back(g); }
    }

    const char *name() const override { return "Sequential"; }
    std::size_t size() const { return m_stages.size(); }
    iLayer &at(std::size_t i) { return *m_stages.at(i); }
    const iLayer &at(std::size_t i) const { return *m_stages.at(i); }

    int64_t paramCount() const override
    {
        int64_t n = 0;
        for (const iLayer *s : m_stages) { n += s->paramCount(); }
        return n;
    }

    Tensor forward(const Tensor &x) override
    {
        if (m_stages.empty()) { return x.clone(); }
        Tensor y = m_stages[0]->forward(x);
        for (std::size_t i = 1; i < m_stages.size(); ++i) { y = m_stages[i]->forward(y); }
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        if (m_stages.empty()) { return dY.clone(); }
        Tensor d = m_stages.back()->backward(dY);
        for (std::size_t i = m_stages.size() - 1; i > 0; --i) {
            d = m_stages[i - 1]->backward(d);
        }
        return d;
    }

    std::vector<Tensor *> params() override { return m_paramFlat; }
    const std::vector<Tensor *> &grads() const override { return m_gradFlat; }
    void zeroGrad() override
    {
        for (iLayer *s : m_stages) { s->zeroGrad(); }
    }

private:
    std::vector<std::unique_ptr<iLayer>> m_own;
    std::vector<iLayer *> m_stages;
    std::vector<Tensor *> m_paramFlat;
    std::vector<Tensor *> m_gradFlat;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_SEQUENTIAL_H
