/*
 * ============================================================================
 *  rlcore/nn/layer_graph.h - 装配: 挂层 + 连边 + 参数登记 + 形状推导
 * ============================================================================
 *
 *  规则 9 的"装配与执行分离":
 *    * `LayerGraph` 只回答"有哪些层、谁喂谁、参数摊平后是什么顺序";
 *    * 执行 (每层跑在哪块缓冲上、哪些缓冲能复用) 归 `evaluate::EvalPlan`;
 *    * 数值口径一行都不在这里 —— 全在 `layers::*` 与 `linalg::*`。
 *
 *  **禁止游戏常量** (规则 9 / 文档 §2.2): 本文件与 .cpp 里不得出现动作维度、状态维度
 *  这类硬编码数字 —— 维度一律由构造参数注入, 由调用方 (游戏侧 `ActionSpace`) 决定。
 *  反例闸门在 `test_rlcore_layer_graph.cpp` 里**直接读源码串**守着这条。
 *
 *  形状推导 (build 的那一步):
 *    * 按拓扑序把每一层的输入形状喂进去, 真的跑一次 forward 拿输出形状 (零填充探针);
 *    * 这样做的好处是"不需要为每种层另写一套形状公式", 也不会与真实前向漂移;
 *    * 代价: 探针 forward 会覆盖各层缓存的输入 —— **无害** (真实前向会重跑一遍),
 *      但它确实按真实形状分配了一次输出, 所以大型图上不要在热路径反复 build。
 *    * 多输入层: 形状只用**第一个**输入推导, 其余输入只登记成计划的句柄 (布局正确,
 *      形状一致性由调用方保证)。
 * ============================================================================
 */
#ifndef RLCORE_NN_LAYER_GRAPH_H
#define RLCORE_NN_LAYER_GRAPH_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "data/shape.h"
#include "data/tensor.h"
#include "evaluate/eval_plan.h"
#include "layers/activation.h"
#include "layers/layer.h"

namespace RL {
namespace nn {

/*
 *  一个层图的装配体。
 *  连边规则: 默认**串行** (第 i 层吃第 i-1 层的输出, 第 0 层吃图输入);
 *  `connect(from, to)` 显式改边 (from = -1 表示图输入); 一个 to 连多次 = 多输入。
 */
class LayerGraph
{
public:
    /* 输入按 (1, inputElems) 的二维形状推导 (Linear / FFN / 激活这类逐行层) */
    explicit LayerGraph(std::int64_t inputElems);
    /* 显式给输入形状 (序列骨干要 (B,T,D) 这种秩 3 的形状时用它) */
    explicit LayerGraph(const Shape &inputShape);

    /* 挂一层, 返回层下标; keepOutput=true 表示该层输出要留到计划结束 (网络输出) */
    int add(std::unique_ptr<layers::iLayer> layer, bool keepOutput = false);
    /* 显式连边: from(-1=图输入) -> to 的输入 */
    void connect(int from, int to);

    const std::vector<layers::iLayer *> &layers() const { return m_layers; }
    std::size_t layerCount() const { return m_layers.size(); }
    int layerIndex(const layers::iLayer *layer) const;

    /* 按"层登记顺序 × 层内 params 顺序"摊平 (优化器/存盘/有限差分都用这个顺序) */
    std::vector<Tensor *> params();
    int64_t paramCount() const;

    const Shape &inputShape() const { return m_inputShape; }
    std::int64_t inputElems() const { return m_inputShape.numel(); }
    /* 最近一次 build() 推导出的输出形状 (没 build 过则 rank 0) */
    const Shape &outputShape() const { return m_outputShape; }
    /* 第 i 次 build 时推出的第 layer 层输出元素数; 没推导过返回 0 */
    std::int64_t layerOutElems(int layer) const;

    /*
     * 拓扑排序 + 形状推导 + 生成执行计划 (写进 plan 里, 会先 plan.reset())。
     * 返回 false = 连边不合法 / 形状推不出来, 原因见 error()。
     */
    bool build(evaluate::EvalPlan &plan) const;
    const std::string &error() const { return m_error; }

private:
    bool isTopological() const;

    Shape m_inputShape;
    std::vector<std::unique_ptr<layers::iLayer>> m_own;
    std::vector<layers::iLayer *> m_layers;
    std::vector<std::vector<int>> m_inputs;   /* 每层输入: 层下标, -1 = 图输入 */
    std::vector<bool> m_explicit;             /* true = 该层的输入由 connect() 显式给过 */
    std::vector<bool> m_keep;
    mutable std::vector<int64_t> m_outElems;   /* build() 回填 */
    mutable Shape m_outputShape;
    mutable std::string m_error;
};

/*
 *  骨干工厂: 只做"组装的语法糖", 不硬编码任何维度 (维度由调用方注入)。
 *  `hidden <= 0` 的 makeMlp 退化为单个 Linear (便于做"无边骨干"的对照)。
 */
std::unique_ptr<layers::iLayer> makeMlp(int inDim, int hidden, int outDim,
                                        layers::ActKind act = layers::ActKind::Gelu,
                                        unsigned seed = 0u);
/*
 *  N 个 pre-LN Transformer block 串起来。
 *  ffnHidden = 0 时由 `layers::Transformer` 自己取 4·dim; 第 i 个 block 的种子 = seed + i。
 */
std::unique_ptr<layers::iLayer> makeTransformerStack(int dim, int heads, int layers,
                                                     layers::ActKind act = layers::ActKind::Gelu,
                                                     int ffnHidden = 0, bool causal = true,
                                                     float eps = 1e-5f, unsigned seed = 0u);

}  // namespace nn
}  // namespace RL

#endif  // RLCORE_NN_LAYER_GRAPH_H
