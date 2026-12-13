/*
 * ============================================================================
 *  rlcore/layers/policy_layers.h - 用 policies 标签实例化的层
 * ============================================================================
 *
 *  [C5 形态 A 第 1 步] 本文件原来自己复制了一份标签版 FFN（`TaggedFeedForward`），
 *  与 `layers::FeedForward` 各写一遍前向/反向 —— 两份实现意味着**两条数值路径**，
 *  一旦有人只改一边就会静默漂（这正是 D2'' 清单里"口径差异静默"的那类坑）。
 *  现在标签版是 `layers/ffn.h` 里 `FeedForward<Act>` 的**派生薄类**（只改名字），
 *  实现只有一份 ⇒ `test_rlcore_policies` 的 [E] 节从"1e-6 容差对拍"变成
 *  "同一份实现的两条入口"，容差对拍的门槛因此只会更容易过、不会更松。
 *
 *      TaggedActivation<Act>        —— 已搬到 `layers/ffn.h`（与 FeedForward 同处）
 *      TaggedFeedForward<Act>       = FeedForward<Act> 的派生类（name() 不同）
 *      makeTaggedTransformer<Act>() —— 走 Transformer 的 FFNFactory 钩子
 *
 *  两条路都保留（文档 §2.4 / §4 R4）:
 *    * `ActKind` 枚举路径仍能编、读数不变（装配层 `makeFeedForward` 负责分派一次）;
 *    * 标签路径的激活在编译期定死，热路径没有 `switch`。
 *
 *  ⚠ 种子方案与 `FeedForward<Act>` **逐字一致**（`seed?seed:0xC0FFEE`、
 *    `seed?seed+65537:65537`），所以同一个 seed 造出来的两条路权重逐位相同 ——
 *    测试就是靠这一点做逐位对拍的。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_POLICY_LAYERS_H
#define RLCORE_LAYERS_POLICY_LAYERS_H

#include <memory>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/ffn.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/transformer.h"
#include "policies/policies.h"

namespace RL {
namespace layers {

/*
 *  与 `FeedForward<Act>` 同一份实现, 只把 `name()` 换成 "TaggedFeedForward"
 *  （日志/闸门靠名字区分走的是标签路还是枚举路 —— 但数值是同一条路径）。
 *  ⚠ 不重复实现 forward/backward: 派生 + 复用是这里唯一可接受的写法。
 */
template <class ActTag>
class TaggedFeedForward : public FeedForward<ActTag>
{
public:
    TaggedFeedForward(int dim, int hidden, unsigned seed = 0u)
        : FeedForward<ActTag>(dim, hidden, seed)
    {
    }

    const char *name() const override { return "TaggedFeedForward"; }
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
    /*
     *  这里的 `ActKind::Gelu` 只是**占位**：factory 非空时 Transformer 不会用它
     *  （见 Transformer 构造里的 `if (ffnFactory) … else makeFeedForward(...)`）。
     *  形态 A 第 2 步会把 Transformer 模板化，这个占位参数随之消失。
     */
    return std::unique_ptr<iLayer>(new Transformer(dim, heads, ffnHidden, ActKind::Gelu, causal, eps,
                                                   seed, attnBias, factory));
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_POLICY_LAYERS_H
