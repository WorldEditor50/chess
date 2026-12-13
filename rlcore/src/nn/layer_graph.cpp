/*
 * ============================================================================
 *  rlcore/nn/layer_graph.cpp - 装配与形状推导 (见 layer_graph.h 的契约)
 * ============================================================================
 *
 *  本文件刻意**不含任何游戏维度常量** (动作维度/状态维度/棋盘尺寸一律由构造参数
 *  注入)。`test_rlcore_layer_graph.cpp` 的 [反例闸门] 直接读本文件与 .h 的源码串,
 *  断言这些数字一个都不出现 —— 这条闸门就是为了防"迁移时顺手把动作维度写回来"。
 * ============================================================================
 */
#include "nn/layer_graph.h"

#include <stdexcept>
#include <utility>

#include "layers/linear.h"
#include "layers/sequential.h"
#include "layers/transformer.h"

namespace RL {
namespace nn {

namespace {

/* 只给元素数时: 按 (1, elems) 的二维形状推导 (逐行层: Linear / FFN / 激活) */
Shape defaultShapeFor(std::int64_t inputElems)
{
    if (inputElems <= 0) {
        throw std::invalid_argument("RL::nn::LayerGraph: inputElems 必须为正");
    }
    return Shape{1, (int)inputElems};
}

}  // namespace

LayerGraph::LayerGraph(std::int64_t inputElems) : m_inputShape(defaultShapeFor(inputElems)) {}

LayerGraph::LayerGraph(const Shape &inputShape) : m_inputShape(inputShape)
{
    if (m_inputShape.numel() <= 0) {
        throw std::invalid_argument("RL::nn::LayerGraph: 输入形状的元素数必须为正");
    }
}

int LayerGraph::add(std::unique_ptr<layers::iLayer> layer, bool keepOutput)
{
    if (!layer) { throw std::invalid_argument("RL::nn::LayerGraph::add: 空层"); }
    const int idx = (int)m_layers.size();
    m_own.push_back(std::move(layer));
    m_layers.push_back(m_own.back().get());
    /* 默认串行: 第 0 层吃图输入, 其余吃上一层的输出 */
    m_inputs.push_back(idx == 0 ? std::vector<int>{-1} : std::vector<int>{idx - 1});
    m_explicit.push_back(false);
    m_keep.push_back(keepOutput);
    m_outElems.push_back(0);
    return idx;
}

void LayerGraph::connect(int from, int to)
{
    if (to < 0 || (std::size_t)to >= m_layers.size()) {
        throw std::invalid_argument("RL::nn::LayerGraph::connect: 目标层下标越界");
    }
    if (from < -1 || from >= to) {
        throw std::invalid_argument("RL::nn::LayerGraph::connect: from 必须是图输入(-1)或更早的层");
    }
    if (!m_explicit[(std::size_t)to]) {
        m_inputs[(std::size_t)to].clear();
        m_explicit[(std::size_t)to] = true;
    }
    m_inputs[(std::size_t)to].push_back(from);
}

int LayerGraph::layerIndex(const layers::iLayer *layer) const
{
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        if (m_layers[i] == layer) { return (int)i; }
    }
    return -1;
}

std::vector<Tensor *> LayerGraph::params()
{
    std::vector<Tensor *> out;
    for (layers::iLayer *l : m_layers) {
        const std::vector<Tensor *> ps = l->params();
        out.insert(out.end(), ps.begin(), ps.end());
    }
    return out;
}

int64_t LayerGraph::paramCount() const
{
    int64_t n = 0;
    for (const layers::iLayer *l : m_layers) { n += l->paramCount(); }
    return n;
}

int64_t LayerGraph::layerOutElems(int layer) const
{
    if (layer < 0 || (std::size_t)layer >= m_outElems.size()) { return 0; }
    return m_outElems[(std::size_t)layer];
}

bool LayerGraph::isTopological() const
{
    for (std::size_t i = 0; i < m_inputs.size(); ++i) {
        if (m_inputs[i].empty()) { return false; }
        for (int f : m_inputs[i]) {
            if (f < -1 || f >= (int)i) { return false; }
        }
    }
    return true;
}

bool LayerGraph::build(evaluate::EvalPlan &plan) const
{
    m_error.clear();
    if (m_layers.empty()) {
        m_error = "空图";
        return false;
    }
    if (!isTopological()) {
        m_error = "连边不是拓扑序 (某层吃了同序或更晚的层)";
        return false;
    }

    /* ---------- 1) 形状推导: 每层真的跑一次零填充 forward ---------- */
    std::vector<Shape> shapes(m_layers.size());
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        const int f0 = m_inputs[i].front();
        const Shape inShape = (f0 == -1) ? m_inputShape : shapes[(std::size_t)f0];
        try {
            const Tensor probe = Tensor::zeros(inShape);
            const Tensor out = m_layers[i]->forward(probe);
            shapes[i] = out.shape();
        } catch (const std::exception &e) {
            m_error = std::string("层 ") + std::to_string(i) + " (" + m_layers[i]->name() +
                      ") 形状推导失败: " + e.what();
            return false;
        }
        if (shapes[i].numel() <= 0) {
            m_error = std::string("层 ") + std::to_string(i) + " 输出元素数为 0";
            return false;
        }
    }

    /* ---------- 2) 拓扑序 -> 执行计划 ---------- */
    plan.reset();
    const int inHandle = plan.addInput(m_inputShape.numel());
    std::vector<int> handleOf(m_layers.size(), -1);
    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        std::vector<int> ins;
        ins.reserve(m_inputs[i].size());
        for (int f : m_inputs[i]) {
            ins.push_back(f == -1 ? inHandle : handleOf[(std::size_t)f]);
        }
        handleOf[i] = plan.addLayer((int)i, ins, (std::size_t)shapes[i].numel(), m_keep[i]);
    }
    if (!plan.finalize()) {
        m_error = "执行计划非法: " + plan.error();
        return false;
    }

    for (std::size_t i = 0; i < m_layers.size(); ++i) {
        m_outElems[i] = shapes[i].numel();
    }
    m_outputShape = shapes.back();
    return true;
}

/* ============================ 骨干工厂 ============================ */

std::unique_ptr<layers::iLayer> makeMlp(int inDim, int hidden, int outDim, layers::ActKind act,
                                        unsigned seed)
{
    std::vector<std::unique_ptr<layers::iLayer>> stages;
    if (hidden <= 0) {
        stages.push_back(std::unique_ptr<layers::iLayer>(new layers::Linear(inDim, outDim, true, seed)));
        return std::unique_ptr<layers::iLayer>(new layers::Sequential(std::move(stages)));
    }
    stages.push_back(std::unique_ptr<layers::iLayer>(new layers::Linear(inDim, hidden, true, seed)));
    stages.push_back(std::unique_ptr<layers::iLayer>(layers::makeActivation(act)));
    stages.push_back(std::unique_ptr<layers::iLayer>(
        new layers::Linear(hidden, outDim, true, seed ? seed + 0x9E37u : 0x9E37u)));
    return std::unique_ptr<layers::iLayer>(new layers::Sequential(std::move(stages)));
}

std::unique_ptr<layers::iLayer> makeTransformerStack(int dim, int heads, int layers,
                                                    layers::ActKind act, int ffnHidden,
                                                    bool causal, float eps, unsigned seed)
{
    if (layers <= 0) {
        throw std::invalid_argument("RL::nn::makeTransformerStack: layers 必须为正");
    }
    std::vector<std::unique_ptr<layers::iLayer>> stages;
    for (int i = 0; i < layers; ++i) {
        /* C5-A2: `Transformer` 已模板化 ⇒ 走装配层按 ActKind 分派一次 */
        stages.push_back(layers::makeTransformer(act, dim, heads, ffnHidden, causal, eps,
                                                 seed + (unsigned)i));
    }
    return std::unique_ptr<layers::iLayer>(new layers::Sequential(std::move(stages)));
}

}  // namespace nn
}  // namespace RL
