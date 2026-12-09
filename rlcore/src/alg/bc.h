/*
 * ============================================================================
 *  rlcore/alg/bc.h - 行为克隆 (Behavior Cloning): 最小但完整的算法类 (C3 / A1)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §3 的 A1 —— "先做最小的 BC
 *  打通算法类 + loss/ + optim/ + LayerGraph 整条管线"。
 *
 *  ----------------------------------------------------------------------------
 *  口径来源（只读、不编译）: chinesechess/src/rl/bc.h + bc.cpp
 *  ----------------------------------------------------------------------------
 *  旧实现把 BC 拆成"口径层（denseMaskAndTarget / maskedCeLogitGrad /
 *  maskedCrossEntropy / argmaxOnLegal 四个自由函数）+ agent 里的编排"。这里把它
 *  收成一个类，并**逐条**保留它的口径:
 *    * 掩码 = 该局面的完整合法集（softmax 的分母），不是"搜索访问到的那几个"；
 *    * 目标只收"既是目标、又在掩码里"的下标；越界/掩码外的项丢掉；
 *    * 一项都没落进掩码 ⇒ 这条样本**不能用**（见 sample.h 文件头第 2 条: t ≡ 0 时
 *      dL/dz = π ≠ 0）。旧实现在 `denseMaskAndTarget` 里返回 covered 让调用方丢弃，
 *      这里在 `alg/batch.h::add()` 里**当场拒收并计数**，算法侧只看已经干净的批；
 *    * 掩码之外的动作梯度**严格 0**（不是"很小"）。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 与旧实现的三处**有意的口径差异**（都记在这里，也写在提交信息里）
 *  ----------------------------------------------------------------------------
 *  1. **损失用 `loss::SoftmaxCrossEntropy`（logits 口径），不是 `loss::CrossEntropy`。**
 *     旧实现先自己算 masked softmax 的 π，再在 π 上算 CE、并直接给 logits 梯度
 *     `π − t`。那是"Σt = 1 时"的等价形式；**稀疏目标（Σt < 1）时它是错的** ——
 *     正确的 logit 梯度是 `π·Σt − t`（链式法则: dL/dπ = −t/π 复合 softmax 的雅可比
 *     转置）。`SoftmaxCrossEntropy::grad()` 给的就是后者，且非法列严格 0、
 *     掩码内做归一（`linalg::maskedSoftmaxTo`）。选它 ⇒ 稀疏目标也是对的，
 *     单点目标（Σt = 1）时与旧口径**逐项相同**。
 *  2. **归约是"批平均"，且走 `policies::ReductionMean` 标签**（旧实现只返回批内
 *     求和，除不除以批大小散在各 agent 里）。损失的 shape 是 (B,), 平均后进梯度。
 *  3. **没有价值目标**（与旧实现一致: 只克隆策略头）。`UpdateStats::valueLoss`
 *     恒 0、`ActOut::value` 恒 0 —— 价值头蒸馏在历史上被量过"成功了但选点几乎没动"。
 *
 *  ----------------------------------------------------------------------------
 *  数值纪律（规则 9 / 规格书 §2.2）
 *  ----------------------------------------------------------------------------
 *    * 前向/反向全走 `layers::*`；损失/熵全走 `loss::*`；采样走 `nn::Rng::sampleFrom`
 *      + `linalg::maskedSoftmaxTo`；更新走 `optim::iOptimizer::step`；
 *    * 算法类里**没有**裸三重循环、**没有**自写 softmax、**没有**任何游戏常量
 *      （inDim / actionDim / hidden 全由 `Config` 注入）；
 *    * `params()` / `grads()` 是 `layers::Sequential` 的**层登记顺序 × 层内顺序**
 *      （两层 Linear ⇒ W1, b1, W2, b2），与手工装配逐项同序 —— 这是闸门 [C] 的内容。
 *
 *  ----------------------------------------------------------------------------
 *  用法
 *  ----------------------------------------------------------------------------
 *      alg::Bc::Config cfg;  cfg.inDim = 32; cfg.actionDim = 12; cfg.hidden = 16;
 *      alg::Bc bc(cfg, std::unique_ptr<optim::iOptimizer>(new optim::Adam(1e-3f)));
 *      for (样本们) { bc.batch().add(s); }        // 目标落空的样本会被拒收并计数
 *      const alg::UpdateStats st = bc.update();   // 一步: 前向 → 损失 → 反向 → 优化器
 *      bc.batch().clear();                        // 批由调用方管理（一个批多轮训是合法的）
 * ============================================================================
 */
#ifndef RLCORE_ALG_BC_H
#define RLCORE_ALG_BC_H

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "alg/batch.h"
#include "alg/i_algorithm.h"
#include "alg/sample.h"
#include "data/tensor.h"
#include "linalg/reduce.h"       /* norm2 (梯度范数读数) */
#include "linalg/softmax.h"      /* softmaxTo (无掩码的决策路径) */
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/sequential.h"
#include "loss/entropy.h"
#include "loss/softmax_cross_entropy.h"
#include "optim/optimizer.h"
#include "policies/policies.h"

namespace RL {
namespace alg {

class Bc : public iAlgorithm
{
public:
    /* 全部维度由调用方注入 —— 本文件不知道任何游戏的动作/状态维度 (规则 9) */
    struct Config
    {
        int64_t inDim = 0;                    /* 状态维 */
        int64_t actionDim = 0;                /* 动作维 */
        int64_t hidden = 0;                   /* 隐层宽; 0 = 单层 Linear (无边骨干) */
        layers::ActKind act = layers::ActKind::Gelu;
        bool bias = true;
        unsigned seed = 0u;                   /* 确定性初始化 (同种子 ⇒ 逐位相同的权重) */
        int64_t capacity = 0;                 /* 内部批的初始行数 (0 = 按需增长) */
    };

    /*
     *  优化器由调用方注入并**由本对象持有**（规则 9: "算法类只持有接口引用"，
     *  状态放对象里）—— 换优化器 = 换一个对象，不在算法里堆分支。
     */
    Bc(const Config &cfg, std::unique_ptr<optim::iOptimizer> opt)
        : m_cfg(cfg), m_batch(cfg.inDim, cfg.actionDim, cfg.capacity), m_opt(std::move(opt))
    {
        if (m_cfg.inDim <= 0 || m_cfg.actionDim <= 0) {
            throw std::invalid_argument("RL::alg::Bc: inDim / actionDim 必须为正 (由调用方注入)");
        }
        if (m_cfg.hidden < 0) {
            throw std::invalid_argument("RL::alg::Bc: hidden 不能为负 (0 表示单层 Linear)");
        }
        if (!m_opt) { throw std::invalid_argument("RL::alg::Bc: 优化器为空"); }
        m_net = buildNet(m_cfg);
    }

    const char *name() const override { return "Bc"; }

    /* ---------------- 决策 ---------------- */
    /*
     *  `legal == nullptr` ⇒ 全合法（整块 softmax）；给了掩码 ⇒ masked softmax
     *  （非法列概率严格 0，于是采样永远选不到非法动作）。
     *  没有合法动作时返回 `action = -1`（响亮失败留给调用方: 用 -1 当动作下标会当场炸）。
     */
    ActOut act(const Tensor &state, const facilities::MaskBits *legal, Rng &rng) override
    {
        if (!state.valid()) { throw std::logic_error("RL::alg::Bc::act: 空状态"); }
        if (state.numel() != m_cfg.inDim) {
            throw std::invalid_argument("RL::alg::Bc::act: 状态元素数 " +
                                        std::to_string((long long)state.numel()) + " != inDim " +
                                        std::to_string(m_cfg.inDim));
        }
        const Tensor cpu = state.isContiguous() ? state : state.contiguous();
        const Tensor x = cpu.view(Shape{1, (int)m_cfg.inDim});   /* (1, inDim) */

        const Tensor logits = m_net->forward(x);                 /* (1, actionDim) */
        Tensor pi = logits.clone();
        if (legal == nullptr) {
            RL::linalg::softmaxTo(pi);
        } else {
            if ((int64_t)legal->bits() != m_cfg.actionDim) {
                throw std::invalid_argument(
                    "RL::alg::Bc::act: 合法掩码宽 " + std::to_string(legal->bits()) +
                    " != actionDim " + std::to_string(m_cfg.actionDim));
            }
            Tensor mask = Tensor::zeros(Shape{(int)m_cfg.actionDim});
            legal->toMask(mask);
            const int nLegal = RL::linalg::maskedSoftmaxTo(pi, logits, mask);
            if (nLegal <= 0) { return ActOut(); }   /* action = -1: 无合法动作 */
        }

        ActOut out;
        out.action = rng.sampleFrom(pi.data(), (int)m_cfg.actionDim);
        const double p = (double)pi.data()[out.action];
        out.logp = (float)std::log(p > (double)m_loss.floor() ? p : (double)m_loss.floor());
        out.value = 0.0f;   /* 没有价值头 (见文件头差异 3) */
        return out;
    }

    /* ---------------- 训练一步 ---------------- */
    /*
     *  前向 → 掩码交叉熵（批平均）→ 反传 → 优化器。
     *  批**不会被清空**（一个批跑多轮是合法的 BC 训练方式）；空批响亮失败。
     */
    UpdateStats update() override
    {
        if (m_batch.empty()) {
            throw std::logic_error("RL::alg::Bc::update: 批是空的 (先 batch().add(样本))");
        }
        const int64_t B = m_batch.size();
        const Tensor states = m_batch.states();   /* (B, inDim) */
        const Tensor masks = m_batch.masks();     /* (B, actionDim) 0/1 */
        const Tensor target = m_batch.targets();  /* (B, actionDim) 稀疏目标摊开 */

        zeroGrad();
        const Tensor logits = m_net->forward(states);

        /* π 只算一次: 损失值 (CrossEntropy::sumValue 接受概率) 与熵读数共用它 */
        const Tensor pi = m_loss.probabilities(logits, &masks);
        const double ceSum = m_loss.sumValue(pi, target, &masks);

        UpdateStats st;
        st.policyLoss = policies::ReductionMean::reduce(ceSum, B);
        st.loss = st.policyLoss;          /* BC 只有策略项 */
        st.valueLoss = 0.0f;              /* 没有价值目标 */
        st.entropy = (float)m_ent.meanEntropy(pi, &masks);

        /* 梯度: dL/dlogits (掩码内 π·Σt − t, 掩码外严格 0) → 按批平均缩放 → 反传 */
        const Tensor dlogits = m_loss.grad(logits, target, &masks);
        Tensor scaled = Tensor::zeros(dlogits.shape());
        RL::linalg::scaleTo(scaled, dlogits, 1.0f / (float)B);
        m_net->backward(scaled);

        const std::vector<Tensor *> g = m_net->grads();
        st.gradNorm = (float)globalNorm(g);   /* 裁剪前的全局 L2 范数 */
        snapshotGrads(g);                     /* 给诊断/有限差分闸门 (optimizer 会清零) */
        m_opt->step(m_net->params(), g);
        m_last = st;
        return st;
    }

    /* ---------------- 参数登记 (顺序固定: 层登记顺序 × 层内顺序) ---------------- */
    std::vector<Tensor *> params() override { return m_net->params(); }
    std::vector<Tensor *> grads() override { return m_net->grads(); }
    void zeroGrad() override { m_net->zeroGrad(); }
    int64_t paramCount() const override { return m_net->paramCount(); }

    /* ---------------- 诊断 / 接线 ---------------- */
    Batch &batch() noexcept { return m_batch; }
    const Batch &batch() const noexcept { return m_batch; }
    const Config &config() const noexcept { return m_cfg; }
    /* 底层网络 (装配与形状自查用; 训练不要绕过 update) */
    layers::iLayer &net() { return *m_net; }
    /* 损失口径 (日志/对拍要认它) */
    const loss::iLoss &loss() const noexcept { return m_loss; }
    /* 上一次 update 的读数 (与返回值相同; 便于日志侧不接返回值也能读) */
    const UpdateStats &lastStats() const noexcept { return m_last; }
    /*
     *  上一次 update **传给优化器之前**的梯度快照 (深拷贝)。
     *  为什么要有它: `optim::iOptimizer::step` 默认在更新后 zeroGrad，于是"刚算出的
     *  梯度"在 update() 返回后就没了；而有限差分闸门要拿它逐项比。
     */
    const std::vector<Tensor> &gradSnapshot() const noexcept { return m_snap; }

private:
    /*
     *  策略网络: [Linear(in,hidden), 激活, Linear(hidden,actionDim)]，hidden = 0 时
     *  退化成单个 Linear。种子方案: 第 0 层用 `seed`，第 2 层用 `seed + 1`
     *  （确定性; 测试里的"手工装配"复制这个方案 ⇒ 权重逐位相同）。
     */
    static std::unique_ptr<layers::iLayer> buildNet(const Config &cfg)
    {
        std::unique_ptr<layers::Sequential> seq(new layers::Sequential());
        if (cfg.hidden <= 0) {
            seq->add(std::unique_ptr<layers::iLayer>(
                new layers::Linear((int)cfg.inDim, (int)cfg.actionDim, cfg.bias, cfg.seed)));
        } else {
            seq->add(std::unique_ptr<layers::iLayer>(
                new layers::Linear((int)cfg.inDim, (int)cfg.hidden, cfg.bias, cfg.seed)));
            seq->add(std::unique_ptr<layers::iLayer>(layers::makeActivation(cfg.act)));
            seq->add(std::unique_ptr<layers::iLayer>(
                new layers::Linear((int)cfg.hidden, (int)cfg.actionDim, cfg.bias, cfg.seed + 1u)));
        }
        return std::unique_ptr<layers::iLayer>(seq.release());
    }

    /*
     *  全局 L2 范数 = sqrt(Σ_张量 ‖g‖₂²)。逐张量范数走 `linalg::norm2`（double 累加 +
     *  double 开方），再把平方和按 double 累加 —— 不自写循环，也不引入 float 平方和。
     */
    static double globalNorm(const std::vector<Tensor *> &g)
    {
        double acc = 0.0;
        for (const Tensor *t : g) {
            const double n = (double)RL::linalg::norm2(*t);
            acc += n * n;
        }
        return std::sqrt(acc);
    }

    void snapshotGrads(const std::vector<Tensor *> &g)
    {
        m_snap.clear();
        m_snap.reserve(g.size());
        for (const Tensor *t : g) { m_snap.push_back(t->clone()); }
    }

    Config m_cfg;
    Batch m_batch;
    std::unique_ptr<layers::iLayer> m_net;
    std::unique_ptr<optim::iOptimizer> m_opt;
    loss::SoftmaxCrossEntropy m_loss;
    loss::EntropyBonus m_ent{1.0f};   /* 只用它的 meanEntropy() 读数, 不进梯度 */
    std::vector<Tensor> m_snap;
    UpdateStats m_last;
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_BC_H
