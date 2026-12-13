/*
 * ============================================================================
 *  rlcore/layers/activation.h - 激活层 (Tanh / Relu / Gelu)
 * ============================================================================
 *
 *  规则 9: **激活类必须同时给 f(x) 与 df(x)**, 生产路径禁止数值差分。算子本身在
 *  `linalg/unary.h` (逐元素自由函数), 这里只做"缓存输入/输出 + iLayer 契约"。
 *
 *  为什么激活要缓存输入: `gelu'` 需要**输入** x (不是输出), `relu'`/`tanh'` 只需要输出。
 *  统一都缓存输入 (几十字节的 Tensor 元数据 + 共享缓冲), 换实现时不会踩到"以为有 x"。
 *
 *  形状: 任意 (逐元素), 但要求连续 —— 非连续的输入会被 `contiguous()` 拷一份。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_ACTIVATION_H
#define RLCORE_LAYERS_ACTIVATION_H

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/unary.h"
#include "layers/layer.h"

namespace RL {
namespace layers {

/* 激活的种类标签 (组装用; 变体靠"换标签/换类", 不在热路径里堆分支) */
enum class ActKind { Tanh = 0, Relu = 1, Gelu = 2, GeluErf = 3 };

/* 三个激活共用的骨架: 前向 = 拷贝输入 -> 就地变换; 反向 = 逐元素乘导数 */
class iActivation : public iLayer
{
public:
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, name());   /* 逐元素: 不限秩 */
        m_x = x.isContiguous() ? x : x.contiguous();
        Tensor y = m_x.clone();
        apply(y);
        m_y = y;
        return y;
    }

    Tensor backward(const Tensor &dY) override
    {
        if (!m_x.valid()) { throw std::logic_error(std::string(name()) + "::backward: 先 forward"); }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        if (dYc.numel() != m_x.numel()) {
            throw std::invalid_argument(std::string(name()) + "::backward: dY 元素数不符");
        }
        Tensor dX = m_x.clone();          /* 复用尺寸, 内容随后被覆盖 */
        applyBackward(dX, dYc);
        return dX;
    }

    int64_t paramCount() const override { return 0; }
    std::vector<Tensor *> params() override { return {}; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override {}

protected:
    virtual void apply(Tensor &y) = 0;
    virtual void applyBackward(Tensor &out, const Tensor &dY) = 0;

    Tensor m_x;                          /* forward 的输入 (缓存) */
    Tensor m_y;                          /* forward 的输出 */
    std::vector<Tensor *> m_grads;       /* 空: 无参数 */
};

class Tanh : public iActivation
{
public:
    const char *name() const override { return "Tanh"; }

protected:
    void apply(Tensor &y) override { RL::linalg::tanhTo(y); }
    void applyBackward(Tensor &out, const Tensor &dY) override
    {
        RL::linalg::tanhBackwardTo(out, m_y, dY);
    }
};

class Relu : public iActivation
{
public:
    const char *name() const override { return "Relu"; }

protected:
    void apply(Tensor &y) override { RL::linalg::reluTo(y); }
    void applyBackward(Tensor &out, const Tensor &dY) override
    {
        RL::linalg::reluBackwardTo(out, m_y, dY);
    }
};

class Gelu : public iActivation
{
public:
    const char *name() const override { return "Gelu"; }

protected:
    void apply(Tensor &y) override { RL::linalg::geluTo(y); }
    void applyBackward(Tensor &out, const Tensor &dY) override
    {
        RL::linalg::geluBackwardTo(out, m_x, dY);   /* gelu' 要输入, 不是输出 */
    }
};

/*
 *  GeluErf —— **精确 erf 口径**（与上面 tanh 近似版并存，不要混用）。
 *
 *  存在的唯一理由：`chinesechess` 与 `nn/legacy` 用的都是精确 erf 版
 *  （`nn_tensor.cpp:190`、`nn_layers.cpp:505`）。D2' 要把国际象棋的 MLP/Transformer
 *  agent 迁到 `layers/composite` 并逐项对拍，直接复用 tanh 近似版会引入
 *  **4.73e-4 @ x=2.7** 的差（见 `docs/composite_backbones_spec_2026_12.md` §1），
 *  对拍容差被迫放到 1e-3、闸门失效。按规则 9 的"变体靠新增类"，这里新增一个类，
 *  而不是给 `Gelu` 加模式开关。
 */
class GeluErf : public iActivation
{
public:
    const char *name() const override { return "GeluErf"; }

protected:
    void apply(Tensor &y) override { RL::linalg::geluErfTo(y); }
    void applyBackward(Tensor &out, const Tensor &dY) override
    {
        RL::linalg::geluErfBackwardTo(out, m_x, dY);   /* erf 版 gelu' 也要输入 */
    }
};

/*
 *  按标签造激活 = **一张表**（台账 C5 形态 B：把 `switch` 收成数据）。
 *
 *  为什么是表而不是模板：`iActivation` 是虚接口、调用点拿的是 `unique_ptr<iActivation>`，
 *  模板化会把类型挤进 FFN/Transformer 的成员与所有调用点（C5 评估 §二 的形态 A），
 *  而这里真正的需求只是"标签 → 实现"的**唯一出处**。表还能被测试直接逐项对拍：
 *  `actSpec(k).label` / `actSpec(k).policyName` / `actSpec(k).make()` 三列都可断言。
 *
 *  ⚠ 两列名字是**故意不同**的：
 *    * `label`      —— 大写驼峰（"Gelu"），`actKindName()` 返回它，是**枚举路径**的名字；
 *    * `policyName` —— 小写（"gelu"），`policies::Gelu::name()` 返回它，是**标签路径**的
 *      名字。`test_rlcore_policies` 就是在钉这两条路"名字不同、数值相同"，所以两列都要留。
 *
 *  `GeluErf` 是 2026-12 补的第 4 项（枚举值追加在末尾 ⇒ 0/1/2 序号不变，
 *  `backends/gpu/token_moe` 那份"int = ActKind 序号"的映射照旧成立）。
 */
struct ActSpec
{
    const char *label;                        /* 枚举路径的名字（大写驼峰） */
    const char *policyName;                   /* policies 标签的名字（小写） */
    std::unique_ptr<iActivation> (*make)();
};

inline const ActSpec &actSpec(ActKind kind)
{
    static const ActSpec kTable[] = {
        { "Tanh", "tanh",
          []() -> std::unique_ptr<iActivation> { return std::unique_ptr<iActivation>(new Tanh()); } },
        { "Relu", "relu",
          []() -> std::unique_ptr<iActivation> { return std::unique_ptr<iActivation>(new Relu()); } },
        { "Gelu", "gelu",
          []() -> std::unique_ptr<iActivation> { return std::unique_ptr<iActivation>(new Gelu()); } },
        { "GeluErf", "gelu-erf",
          []() -> std::unique_ptr<iActivation> { return std::unique_ptr<iActivation>(new GeluErf()); } },
    };
    const int idx = (int)kind;
    if (idx < 0 || idx >= (int)(sizeof(kTable) / sizeof(kTable[0]))) {
        throw std::invalid_argument("RL::layers::actSpec: 未知激活种类（序号 " +
                                    std::to_string(idx) + "）");
    }
    return kTable[idx];
}

/* 按标签造激活 (组装层用: FFN / Transformer 的隐层激活可配) */
inline std::unique_ptr<iActivation> makeActivation(ActKind kind) { return actSpec(kind).make(); }

/* 名字查询**不抛异常**（保持改动前的行为：越界给 "?"）—— 它是被打进日志/名字串里的
   只读访问器，不该因为一个坏枚举值把训练打断。造对象那条路（makeActivation）才响亮失败。 */
inline const char *actKindName(ActKind kind)
{
    const int idx = (int)kind;
    return (idx >= 0 && idx < (int)ActKind::GeluErf + 1) ? actSpec(kind).label : "?";
}

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_ACTIVATION_H
