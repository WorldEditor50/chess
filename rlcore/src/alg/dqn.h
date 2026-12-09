/*
 * ============================================================================
 *  rlcore/alg/dqn.h - 1-step DQN: 在线网络 + 目标网络 + Polyak + ε-greedy (C3 / A2)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §3 的 A2 ——
 *    "①1-step TD 目标与'抄进测试的标量参考'逐项比；②目标网络参数 τ=1 时与源网络
 *     逐位相同、τ=0 不变（Polyak 语义闸门）；③ε-greedy 在固定 seed 下的动作序列
 *     golden；④FD 闸门（价值梯度）"。闸门在 `test/test_rlcore_dqn.cpp`。
 *
 *  ----------------------------------------------------------------------------
 *  口径来源（只读、不编译）: chinesechess/src/rl/dqn.cpp + convdqn.cpp
 *  ----------------------------------------------------------------------------
 *  旧实现把"网络 + 回放 + 训练循环"都塞在 `RL::DQN` 一个类里（321 + 155 行），
 *  且目标网络是 `Net` 的**另一个实例**（靠 `copyTo` / `softUpdateTo` 同步）。
 *  这里保留它的**数值口径**（Polyak 软更新、ε 衰减、逐行只改实际动作那一格），
 *  但把网络装配、损失、优化器、采样全部换成 rlcore 的积木:
 *    * 目标网络是**本类自己的第二份 net** —— 不进 `iAlgorithm` 契约（契约只有
 *      四个动词 + 参数登记，见 `alg/i_algorithm.h`）；`targetParams()` 暴露它的
 *      参数，`syncTarget(tau)` 做 Polyak；
 *    * 1-step 目标的**终止/截断判定只在 `alg/td.h`** —— 本文件一次都不判
 *      (不读 `done` / `truncated` / `hasNextStates`)，只调 `makeTdTarget`；
 *    * 数值全走 `linalg` / `layers` / `loss` / `optim`（规则 9 成员边界）。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 六处与旧实现的**有意的口径差异**（都记在这里，也写在提交信息里）
 *  ----------------------------------------------------------------------------
 *  1. **V(s') 由 update() 用目标网络重算，并覆盖批里采样时记下的 `nextValue`。**
 *     采样时的 `nextValue` 是**行为策略在旧权重下**的估计；1-step 目标的 bootstrap
 *     项必须是**目标网络在当前权重下**的 max_a' Q(s',a')。旧实现把这一步写在
 *     `experienceReplay` 里（目标网络前向），本类写在 `update()` 里 —— 同一个量，
 *     但从"调用方填"变成"算法算"，于是 DQN 与 Double DQN 的差别才是**算法内**的
 *     差别（闸门 [C] 用同一个批、同一组权重把两者分别钉死）。
 *  2. **bootstrap 的 max 只在"下一个局面"的合法集上取**（`Batch::nextMasks()`）。
 *     旧 `dqn.cpp` 原来在**全部 actionDim 槽位**上 `argmax`，128 槽位哈希在标准
 *     开局只覆盖 38 个 ⇒ TD 目标取自一个走不出去的着法（2026-12 P0-2 修复）。
 *     这里把"下一个局面的合法集"做成样本的显式字段（`Sample::nextLegal`），
 *     缺省时 `Batch` 按该行的 `legal` 填并计入 `BatchStats::nextMaskless`。
 *  3. **目标网络同步在优化器步**之后**，且按 `targetSyncEvery` 计次**。
 *     旧 `dqn.cpp` 在批训练**之前**同步，而且 `learningSteps` 同步后被重置成 0
 *     （于是"每 N 步一次"实际由重置时机决定）；`convdqn.cpp` 干脆每次都软更新。
 *     这里统一成"步进后计次 + 每 N 步 Polyak 一次"，默认 N=1、τ=0.01（convdqn 口径）。
 *  4. **ε 从 `update()` 里衰减**（每次训练一步衰减一次，乘性 0.9995、下限 0.05 ——
 *     convdqn 的口径；旧 `dqn.cpp` 是 0.9999/0.1）。`act()` **不**改 ε
 *     （决策不应该有副作用：同一个 ε 下同种子必须逐位可复现）。
 *  5. **损失只覆盖"实际执行的动作"那一格，且是批平均。**
 *     用 `loss::Mse` / `loss::Huber` + 一个 (B, actionDim) 的 0/1 掩码，只在
 *     `(r, action_r)` 为 1 ⇒ 归约的分母 = B（`loss/*.h` 的"合法元素个数"口径），
 *     与旧实现"逐条 backward 再除 batchSize"数学等价，但走同一个损失类。
 *     默认 `Mse`（旧 dqn.cpp / convdqn.cpp 都是 MSE），Huber 的 **δ 由构造参数注入**。
 *  6. **`logp` 的口径**（旧实现根本没有 logp）: 返回 ε-greedy **行为策略**的真实
 *     对数概率
 *          π_ε(a|s) = ε/nLegal + (1−ε)·[a == argmax]
 *     于是 ε=0 时 `logp = 0`（确定性贪心），ε=1 时 `logp = −log(nLegal)`
 *     （合法集上的均匀分布）。两种极端都与"0 或 −log(N_legal)"的约定一致。
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ docs/tensor_v1_to_v2_semantic_breaks_2026_12.md 第 1 条的落点（本文件最容易犯的错）
 *  ----------------------------------------------------------------------------
 *  TD 目标**绝不能**写进前向输出本身:
 *      Tensor qTarget = out;  qTarget[i] = tdTarget;      // v1 是深拷贝 ⇒ 侥幸成立
 *      Loss::MSE::df(out, qTarget)                        // v2 下 tgt 与 out 共用 storage
 *  v2 的 `Tensor` 拷贝只共享引用计数的 `Storage`，于是上式让"自己减自己" ⇒
 *  **TD 梯度恒 0、学习完全失效且不报错**。本文件的写法是
 *      Tensor tgt = q.clone();   // 深拷贝 (convdqn.cpp:97 也是这么修的)
 *  闸门 [F] 直接从外部查这件事: `lastLossTarget()` 与 `lastQ()` **不得共用 storage**，
 *  并把 v1 那种写法当场复现一遍，断言它的梯度**逐位为 0**（证明闸门有牙）。
 *
 *  ----------------------------------------------------------------------------
 *  用法
 *  ----------------------------------------------------------------------------
 *      alg::Dqn::Config cfg;
 *      cfg.inDim = 96; cfg.actionDim = 40; cfg.hidden = 32;   // 维度一律注入
 *      cfg.gamma = 0.99f; cfg.tau = 0.01f; cfg.targetSyncEvery = 1;
 *      alg::Dqn dqn(cfg, std::unique_ptr<optim::iOptimizer>(new optim::Adam(1e-3f)));
 *
 *      // 决策 (ε-greedy; 非法列永不选中)
 *      nn::Rng rng(20261201u);
 *      const alg::ActOut a = dqn.act(state, &legal, rng);
 *
 *      // 攒批 (nextLegal 给"下一个局面"的合法集 —— 只影响 TD 目标的 max_a')
 *      alg::Sample s;  s.setState(state);  s.setNextState(next);
 *      s.setLegalIndices(legalIdx, cfg.actionDim);
 *      s.setNextLegalIndices(nextLegalIdx, cfg.actionDim);
 *      s.setTargetAction(a.action);  s.reward = r;  s.done = ...;  s.truncated = ...;
 *      dqn.addSample(s);
 *
 *      const alg::UpdateStats st = dqn.update();   // 前向→目标→损失→反传→优化器→Polyak
 *
 *  ⚠ 顺序纪律（旧 `dqn.cpp` 的注释踩过这条）: `bootstrapValuesTo()` 会做一次前向，
 *  它会覆盖**在线网络**缓存的输入。所以 `update()` 里严格是"先 bootstrap、再
 *  states 前向、再 backward" —— 中间不许再插任何前向，否则反传用错中间量。
 * ============================================================================
 */
#ifndef RLCORE_ALG_DQN_H
#define RLCORE_ALG_DQN_H

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "alg/batch.h"
#include "alg/i_algorithm.h"
#include "alg/sample.h"
#include "alg/td.h"
#include "data/tensor.h"
#include "linalg/elementwise.h"
#include "linalg/reduce.h"
#include "linalg/select.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/sequential.h"
#include "loss/huber.h"
#include "loss/loss.h"
#include "loss/mse.h"
#include "optim/optimizer.h"

namespace RL {
namespace alg {

/*
 *  一次 `update()` 里 bootstrap 的读数（规则 9: 诊断走独立小结构，不进 UpdateStats）。
 *  ⚠ 这些计数**不**替代 `alg/td.h` 的判定: 它们只说"V(s') 是怎么来的"，目标怎么算
 *  仍然只由 `makeTdTarget` 决定。
 */
struct BootstrapStats
{
    int64_t rows = 0;
    int64_t bootstrapped = 0;  /* 有 s' 且 s' 有合法动作: 目标里真的加了 γ·V(s') */
    int64_t noNextState = 0;   /* 没有 s'（td.h 会按终局处理, V 不参与） */
    int64_t noNextLegal = 0;   /* 有 s' 但 nextMasks 全 0（V 只能取 0, 目标退化成 r） */
};

class Dqn : public iAlgorithm
{
public:
    /* 损失口径（旧实现是 MSE; Huber 只是换一个 `loss::` 类 + 注入 δ） */
    enum class LossKind { Mse = 0, Huber = 1 };
    /* ε 的衰减方式（都在 `update()` 里步进, 见文件头差异 4） */
    enum class EpsilonSchedule { Exponential = 0, Linear = 1, Constant = 2 };

    /*
     *  全部维度与超参由调用方注入 —— 本文件不知道任何游戏的动作/状态维度 (规则 9)。
     *  默认值取 **convdqn.cpp 的口径**（用户口径: 超参以它为准）。
     */
    struct Config
    {
        int64_t inDim = 0;      /* 状态维 */
        int64_t actionDim = 0;  /* 动作维 (= Q 头的宽度) */
        int64_t hidden = 0;     /* 隐层宽; 0 = 单层 Linear (无边骨干) */
        layers::ActKind act = layers::ActKind::Gelu;
        bool bias = true;
        unsigned seed = 0u;         /* 确定性初始化 (同种子 ⇒ 逐位相同的权重) */
        int64_t capacity = 0;       /* 内部批的初始行数 (0 = 按需增长) */

        /* ---- 一步目标 ---- */
        float gamma = 0.99f;        /* 折扣 (注入 Batch; alg/td.h 没有默认值) */
        float tau = 0.01f;          /* Polyak 系数: target ← (1−τ)·target + τ·online */
        int64_t targetSyncEvery = 1;/* 每 N 次 update() 做一次 Polyak (convdqn: 每次) */

        /* ---- 探索 ---- */
        float epsilonStart = 1.0f;  /* 初始 ε (旧实现 exploringRate = 1) */
        float epsilonEnd = 0.05f;   /* 下限 (convdqn: 0.05; dqn.cpp: 0.1 —— 取 convdqn) */
        float epsilonDecay = 0.9995f;/* 乘性衰减系数/步 (convdqn: 0.9995) */
        EpsilonSchedule epsilonSchedule = EpsilonSchedule::Exponential;
        int64_t epsilonDecaySteps = 0;/* 仅 Linear 用: 从 ε_start 线性降到 ε_end 的步数 */

        /* ---- 损失 ---- */
        LossKind loss = LossKind::Mse;  /* 旧实现口径: MSE */
        float huberDelta = 1.0f;        /* Huber 的 δ (**注入**, 不硬编码) */
    };

    /*
     *  优化器由调用方注入并**由本对象持有**（规则 9: 算法类只持有接口，状态放对象里）。
     */
    Dqn(const Config &cfg, std::unique_ptr<optim::iOptimizer> opt)
        : m_cfg(cfg),
          m_batch(cfg.inDim, cfg.actionDim, cfg.capacity, cfg.gamma),
          m_opt(std::move(opt)),
          m_epsilon(cfg.epsilonStart)
    {
        validateConfig(cfg);
        if (!m_opt) { throw std::invalid_argument("RL::alg::Dqn: 优化器为空"); }
        m_loss = makeLoss(cfg);
        m_net = buildNet(cfg, cfg.seed);
        /*
         *  目标网络: 用**不同的种子**建（这样"τ=1 ⇒ 与在线网络逐位相同"这条闸门
         *  不是自证——它必须真的靠 syncTarget 把两份权重对齐），建完立刻
         *  `syncTarget(1.0f)`，于是**初值与旧实现一样**（target == online）。
         */
        m_targetNet = buildNet(cfg, cfg.seed ^ 0x9E3779B9u);
        syncTarget(1.0f);
    }

    const char *name() const override { return "Dqn"; }

    /* ======================= 决策 (ε-greedy) ======================= */
    /*
     *  `legal == nullptr` ⇒ 全合法。非法列**永不**被选中（贪心走掩码 argmax，
     *  探索走"合法集上的均匀分布"）。没有合法动作 ⇒ `action = -1`。
     *  `logp` 见文件头差异 6；`value` = Q_online(s, 实际执行的动作)。
     *  **不改 ε**（决策无副作用；同 seed ⇒ 逐位可复现）。
     */
    ActOut act(const Tensor &state, const facilities::MaskBits *legal, Rng &rng) override
    {
        const Tensor q = qValues(singleRow(state, "act"));
        const int dim = (int)m_cfg.actionDim;
        const Tensor mask = maskRowOf(legal, "act");

        int best = -1;
        RL::linalg::maskedArgmaxTo(&best, q, mask);
        if (best < 0) { return ActOut(); }   /* 没有合法动作 ⇒ action = -1 */

        int nLegal = dim;
        if (legal != nullptr) { nLegal = legal->count(); }

        const float eps = m_epsilon;
        /* 探索: 合法集上的均匀分布 (非法列的 probs 严格 0 ⇒ sampleFrom 取不到) */
        int action = best;
        const float u = rng.uniform01();
        if (u < eps) {
            Tensor probs = Tensor::zeros(mask.shape());
            RL::linalg::scaleTo(probs, mask, 1.0f / (float)nLegal);
            action = rng.sampleFrom(probs.data(), dim);
        }

        /* ε-greedy 的行为概率 (见文件头差异 6) */
        float p = eps / (float)nLegal;
        if (action == best) { p += 1.0f - eps; }
        const float floorP = loss::detail::kCeFloor;
        ActOut out;
        out.action = action;
        out.logp = (float)std::log((double)(p > floorP ? p : floorP));
        out.value = q.data()[action];
        return out;
    }

    /* ======================= 训练一步 ======================= */
    /*
     *  bootstrap → TD 目标 (唯一判定点 td.h) → 前向 → 逐行损失 → 反传 → 优化器
     *  → (每 targetSyncEvery 步) Polyak → ε 步进。
     *  批**不会被清空**（一个批跑多轮是合法的 DQN 训练方式）；空批响亮失败。
     */
    UpdateStats update() override
    {
        if (m_batch.empty()) {
            throw std::logic_error("RL::alg::Dqn::update: 批是空的 (先 addSample(样本))");
        }
        const int64_t B = m_batch.size();
        const int dim = (int)m_cfg.actionDim;

        /*
         *  1. bootstrap 值: 由**本算法自己的网络**算 (见文件头差异 1), 覆盖批里
         *     采样时记下的 nextValue。⚠ 这一步内部有前向, 必须在主前向**之前**做完。
         */
        bootstrapValuesTo(m_vNext);
        m_batch.setNextValues(m_vNext);

        /* 2. 一步目标: terminal / truncated 的**唯一**判定点在 alg/td.h */
        m_tdStats = makeTdTarget(m_tdTargets, m_batch);

        /* 3. 前向 → 逐行损失 */
        zeroGrad();
        const Tensor states = m_batch.states();     /* (B, inDim) */
        const int64_t rows = m_batch.size();
        if (rows != B) { throw std::logic_error("RL::alg::Dqn::update: 批在训练中被改了"); }
        const Tensor q = m_net->forward(states);    /* (B, actionDim) */
        m_lastQ = q;                                /* 诊断: 只读视图 (闸门 [F] 要比 storage) */

        /*
         *  目标矩阵 = Q 的**深拷贝**, 每行只把"实际执行的动作"那一格写成 TD 目标。
         *  ⚠ 这里绝不能写成 `Tensor tgt = q;` —— 那会把 TD 目标写进前向输出本身
         *  （docs/tensor_v1_to_v2_semantic_breaks_2026_12.md 第 1 条: 梯度恒 0）。
         */
        Tensor tgt = q.clone();
        m_lastTgt = tgt;
        /* 掩码只在 (r, action_r) 处为 1 ⇒ 损失的分母 = B (批平均), 其余格子梯度严格 0 */
        Tensor cell = Tensor::zeros(q.shape());

        const std::vector<int> &actions = m_batch.actions();
        for (int64_t r = 0; r < B; ++r) {
            const int a = actions[(std::size_t)r];
            if (a < 0 || a >= dim) {
                throw std::logic_error(
                    "RL::alg::Dqn::update: 第 " + std::to_string(r) + " 行的 action 是 " +
                    std::to_string(a) +
                    " (DQN 的损失只在实际执行的动作那一格, 样本必须带合法 action)");
            }
            tgt.at((int)r, a) = m_tdTargets[(std::size_t)r];
            cell.at((int)r, a) = 1.0f;
        }

        UpdateStats st;
        st.valueLoss = m_loss->value(q, tgt, &cell);
        st.loss = st.valueLoss;      /* DQN 只有价值项 */
        st.policyLoss = 0.0f;        /* 没有策略头 */
        st.entropy = 0.0f;           /* Q 头的 softmax 不是策略, 不给熵读数 (见文件头) */

        const Tensor dq = m_loss->grad(q, tgt, &cell);
        m_net->backward(dq);         /* 出参是 dX (输入不是参数), 丢弃 */

        const std::vector<Tensor *> g = m_net->grads();
        st.gradNorm = (float)globalNorm(g);
        snapshotGrads(g);            /* 优化器会清零梯度 ⇒ 先深拷贝给闸门/诊断 */

        m_opt->step(m_net->params(), g);

        /* 4. 每 targetSyncEvery 步做一次 Polyak (在优化器步**之后**, 见差异 3) */
        ++m_steps;
        if (m_cfg.targetSyncEvery > 0 && (m_steps % m_cfg.targetSyncEvery) == 0) {
            syncTarget(m_cfg.tau);
            ++m_syncs;
        }

        /* 5. ε 步进 (每次训练一步一次, 见差异 4) */
        decayEpsilon();

        m_last = st;
        return st;
    }

    /* ======================= 参数登记 (顺序固定) ======================= */
    /* 只登记**在线网络**: 目标网络不进优化器 (它由 syncTarget 维护) */
    std::vector<Tensor *> params() override { return m_net->params(); }
    std::vector<Tensor *> grads() override { return m_net->grads(); }
    void zeroGrad() override { m_net->zeroGrad(); }
    int64_t paramCount() const override { return m_net->paramCount(); }

    /* ======================= 目标网络 ======================= */
    /* 目标网络的可训练张量 (与 `params()` **同序同形同数** —— 闸门 [G]) */
    std::vector<Tensor *> targetParams() { return m_targetNet->params(); }

    /*
     *  Polyak 软更新: `target ← (1−tau)·target + tau·online`（逐元素, 走 linalg::lerpTo）。
     *  * `tau = 1` ⇒ 目标网络与在线网络**逐位相同**（硬拷贝的语义）;
     *  * `tau = 0` ⇒ 目标网络**逐位不变**;
     *  * 中间值 ⇒ 与 `(1−tau)·t + tau·o` 逐位一致。
     *  tau ∉ [0,1]（含 NaN）响亮抛 `invalid_argument`，且**一个字节都不改**。
     */
    void syncTarget(float tau)
    {
        if (!(tau >= 0.0f && tau <= 1.0f)) {
            throw std::invalid_argument("RL::alg::Dqn::syncTarget: tau 必须在 [0,1], 传进来的是 " +
                                        std::to_string(tau));
        }
        std::vector<Tensor *> tp = m_targetNet->params();
        const std::vector<Tensor *> op = m_net->params();
        if (tp.size() != op.size()) {
            throw std::logic_error("RL::alg::Dqn::syncTarget: 目标网络与在线网络的参数个数不同 (" +
                                   std::to_string(tp.size()) + " vs " + std::to_string(op.size()) +
                                   ")");
        }
        for (std::size_t i = 0; i < tp.size(); ++i) {
            if (tp[i]->numel() != op[i]->numel()) {
                throw std::logic_error("RL::alg::Dqn::syncTarget: 第 " + std::to_string(i) +
                                       " 个参数的形状不同");
            }
            RL::linalg::lerpTo(*tp[i], *tp[i], *op[i], tau);   /* out = (1−τ)·out + τ·online */
        }
    }

    /* 目标网络的参数数 (与 paramCount() 相同; 存盘/诊断要认它) */
    int64_t targetParamCount() const { return m_targetNet->paramCount(); }

    /* ======================= ε ======================= */
    float getEpsilon() const noexcept { return m_epsilon; }
    void setEpsilon(float e)
    {
        if (!(e >= 0.0f && e <= 1.0f)) {
            throw std::invalid_argument("RL::alg::Dqn::setEpsilon: epsilon 必须在 [0,1], 传进来的是 " +
                                        std::to_string(e));
        }
        m_epsilon = e;
    }
    /* ε 步进一次 (update() 末尾会调; 也允许调用方自己控制节奏) */
    void decayEpsilon()
    {
        switch (m_cfg.epsilonSchedule) {
        case EpsilonSchedule::Constant:
            return;
        case EpsilonSchedule::Exponential:
            m_epsilon = m_epsilon * m_cfg.epsilonDecay;
            break;
        case EpsilonSchedule::Linear: {
            const float span = m_cfg.epsilonStart - m_cfg.epsilonEnd;
            const float stepDown = span / (float)m_cfg.epsilonDecaySteps;
            m_epsilon = m_epsilon - stepDown;
            break;
        }
        }
        if (m_epsilon < m_cfg.epsilonEnd) { m_epsilon = m_cfg.epsilonEnd; }
    }

    /* ======================= 批 / 接线 / 诊断 ======================= */
    Batch &batch() noexcept { return m_batch; }
    const Batch &batch() const noexcept { return m_batch; }
    const Config &config() const noexcept { return m_cfg; }
    float gamma() const noexcept { return m_batch.gamma(); }

    /* 追加一条样本 (转发到批; 维度错误仍然响亮抛) */
    int64_t addSample(const Sample &s) { return m_batch.add(s); }

    /*
     *  在线 / 目标网络的价值表 (B, actionDim)。
     *  ⚠ 两个都是**一次真实前向**（会覆盖对应网络缓存的输入）—— 不要在 `update()`
     *  的"前向 → 反传"之间调用它们（旧 `dqn.cpp` 的注释踩过这条: 先
     *  `forward(nextState)` 再 `backward(state)` 会用错中间量）。
     *  单行输入 (inDim,) 会自动当成 (1, inDim)。
     */
    Tensor qValues(const Tensor &states)
    {
        return m_net->forward(normalizedStates(states, "qValues"));
    }
    Tensor targetQValues(const Tensor &states)
    {
        return m_targetNet->forward(normalizedStates(states, "targetQValues"));
    }

    layers::iLayer &net() { return *m_net; }
    layers::iLayer &targetNet() { return *m_targetNet; }
    const loss::iLoss &loss() const noexcept { return *m_loss; }

    const UpdateStats &lastStats() const noexcept { return m_last; }
    /* 上一次 update 的 TD 目标 (逐行; 覆盖写, 规则 6) */
    const std::vector<float> &lastTdTargets() const noexcept { return m_tdTargets; }
    /* 上一次 update 里 bootstrap 用的 V(s') (= 批里此刻的 nextValue) */
    const std::vector<float> &lastBootstrapValues() const noexcept { return m_vNext; }
    /* 上一次 update 里 bootstrap 选中的后继动作下标 (-1 = 该行没有合法后继) */
    const std::vector<int> &lastBootstrapActions() const noexcept { return m_bootIdx; }
    const BootstrapStats &lastBootstrapStats() const noexcept { return m_boot; }
    const TdTargetStats &lastTdStats() const noexcept { return m_tdStats; }
    /* 更新前传给优化器的梯度快照 (深拷贝; update 返回后梯度已被清零) */
    const std::vector<Tensor> &gradSnapshot() const noexcept { return m_snap; }
    /* 上一次 update 的前向输出 (只读视图) 与损失用的目标矩阵 (深拷贝) —— 闸门 [F] 用 */
    const Tensor &lastQ() const noexcept { return m_lastQ; }
    const Tensor &lastLossTarget() const noexcept { return m_lastTgt; }
    int64_t stepCount() const noexcept { return m_steps; }
    int64_t syncCount() const noexcept { return m_syncs; }

protected:
    /*
     *  bootstrap 值: 逐行 `V(s')`（= 目标网络的口径, 见文件头差异 1/2）。
     *  **DQN 与 Double DQN 的唯一点** —— `DoubleDqn` 只覆盖这一个函数。
     *  出参是**覆盖写**（`assign`, 不是 append; 规则 6）。
     */
    virtual void bootstrapValuesTo(std::vector<float> &out)
    {
        const int64_t B = m_batch.size();
        if (B <= 0) {
            out.clear();
            return;
        }
        /* 一次前向拿整批 (缺 s' 的行在批里是全 0 —— 结果会被 td.h 忽略, 不参与目标) */
        const Tensor ns = m_batch.nextStates();       /* (B, inDim) */
        const Tensor qT = m_targetNet->forward(ns);   /* (B, actionDim) */
        /* DQN: 在目标网络上选、在目标网络上评 ⇒ 两个实参是同一个张量 (不是笔误) */
        fillBootstrap(qT, qT, out);
    }

    /*
     *  "选 + 取 + 计数"的公共部分（DQN 与 Double DQN 共用, 两者只差传进来的两个 Q）:
     *  * `qSelect` —— 决定**选哪个后继动作**的网络 (DQN: 目标网络; Double: 在线网络);
     *  * `qEval`   —— 决定**这个动作值多少**的网络 (两者都是目标网络)。
     *  出参 `out` 是**覆盖写**（assign, 不是 append —— 规则 6）。
     */
    void fillBootstrap(const Tensor &qSelect, const Tensor &qEval, std::vector<float> &out)
    {
        const int64_t B = m_batch.size();
        out.assign((std::size_t)B, 0.0f);
        m_bootIdx.assign((std::size_t)B, -1);
        m_boot = BootstrapStats();
        m_boot.rows = B;
        if (B <= 0) { return; }

        /* 选择: 只在**下一个局面**的合法集上取 (掩码来自 Sample::nextLegal) */
        RL::linalg::maskedArgmaxTo(m_bootIdx.data(), qSelect, m_batch.nextMasks());
        /* 评估: 把选中那一格的值 gather 出来 (1 维 out ⇒ 逐行取一个标量) */
        Tensor picked = Tensor::zeros(Shape{(int)B});
        RL::linalg::gatherRowsTo(picked, qEval, m_bootIdx.data(), nullptr);
        for (int64_t r = 0; r < B; ++r) { out[(std::size_t)r] = picked.data()[r]; }

        const std::vector<unsigned char> &hasNext = m_batch.hasNextStates();
        for (int64_t r = 0; r < B; ++r) {
            const std::size_t i = (std::size_t)r;
            if (hasNext[i] == 0) {
                ++m_boot.noNextState;
                out[i] = 0.0f;   /* 没有 s': V 没有意义, 清零 (td.h 不会用它) */
            } else if (m_bootIdx[i] < 0) {
                ++m_boot.noNextLegal;
                out[i] = 0.0f;   /* 后继没有合法动作: V 只能取 0 (gather 已置 0, 这里写明口径) */
            } else {
                ++m_boot.bootstrapped;
            }
        }
    }

    Config m_cfg;
    Batch m_batch;
    std::unique_ptr<layers::iLayer> m_net;
    std::unique_ptr<layers::iLayer> m_targetNet;
    std::unique_ptr<optim::iOptimizer> m_opt;
    std::unique_ptr<loss::iLoss> m_loss;
    float m_epsilon = 0.0f;

    std::vector<Tensor> m_snap;      /* 梯度快照 (深拷贝) */
    std::vector<float> m_vNext;      /* bootstrap 值 (V(s')) */
    std::vector<float> m_tdTargets;  /* 一步目标 y */
    std::vector<int> m_bootIdx;      /* bootstrap 选中的后继动作 */
    BootstrapStats m_boot;
    TdTargetStats m_tdStats;
    Tensor m_lastQ;
    Tensor m_lastTgt;
    UpdateStats m_last;
    int64_t m_steps = 0;
    int64_t m_syncs = 0;

private:
    /* ---------------- 构造期自检 (全部响亮失败) ---------------- */
    static void validateConfig(const Config &cfg)
    {
        if (cfg.inDim <= 0 || cfg.actionDim <= 0) {
            throw std::invalid_argument(
                "RL::alg::Dqn: inDim / actionDim 必须为正 (由调用方注入)");
        }
        if (cfg.hidden < 0) {
            throw std::invalid_argument("RL::alg::Dqn: hidden 不能为负 (0 表示单层 Linear)");
        }
        if (cfg.targetSyncEvery < 1) {
            throw std::invalid_argument("RL::alg::Dqn: targetSyncEvery 必须 >= 1");
        }
        requireUnitInterval(cfg.tau, "tau");
        requireUnitInterval(cfg.epsilonStart, "epsilonStart");
        requireUnitInterval(cfg.epsilonEnd, "epsilonEnd");
        if (!(cfg.epsilonDecay > 0.0f && cfg.epsilonDecay <= 1.0f)) {
            throw std::invalid_argument("RL::alg::Dqn: epsilonDecay 必须在 (0,1]");
        }
        if (cfg.epsilonSchedule == EpsilonSchedule::Linear &&
            (cfg.epsilonDecaySteps <= 0 || cfg.epsilonEnd > cfg.epsilonStart)) {
            throw std::invalid_argument(
                "RL::alg::Dqn: 线性衰减要 epsilonDecaySteps > 0 且 epsilonEnd <= epsilonStart");
        }
        if (cfg.loss == LossKind::Huber && !(cfg.huberDelta > 0.0f)) {
            throw std::invalid_argument("RL::alg::Dqn: Huber 的 delta 必须为正 (注入值不合法)");
        }
    }

    /* `!(x >= 0 && x <= 1)` 对 NaN 也为真 ⇒ NaN 挡得住 */
    static void requireUnitInterval(float v, const char *what)
    {
        if (!(v >= 0.0f && v <= 1.0f)) {
            throw std::invalid_argument(std::string("RL::alg::Dqn: ") + what +
                                        " 必须在 [0,1], 传进来的是 " + std::to_string(v));
        }
    }

    static std::unique_ptr<loss::iLoss> makeLoss(const Config &cfg)
    {
        if (cfg.loss == LossKind::Huber) {
            return std::unique_ptr<loss::iLoss>(new loss::Huber(cfg.huberDelta));
        }
        return std::unique_ptr<loss::iLoss>(new loss::Mse());
    }

    /*
     *  Q 网络: [Linear(in,hidden), 激活, Linear(hidden,actionDim)]，hidden = 0 时
     *  退化成单个 Linear。种子方案与 `alg/bc.h` 同契约 (`seed` / `seed + 1`),
     *  于是测试里的"手工装配"能逐位复现（闸门 [G]）。
     *  ⚠ Q 头必须是**线性**的: 旧 `dqn.cpp` / `convdqn.cpp` 的注释记着 Sigmoid 头
     *  把负的 TD 目标推进饱和区、导数 ≈ 0、梯度死掉的实测（"Q 全部卡在 0.000"）。
     */
    static std::unique_ptr<layers::iLayer> buildNet(const Config &cfg, unsigned seed)
    {
        std::unique_ptr<layers::Sequential> seq(new layers::Sequential());
        if (cfg.hidden <= 0) {
            seq->add(std::unique_ptr<layers::iLayer>(
                new layers::Linear((int)cfg.inDim, (int)cfg.actionDim, cfg.bias, seed)));
        } else {
            seq->add(std::unique_ptr<layers::iLayer>(
                new layers::Linear((int)cfg.inDim, (int)cfg.hidden, cfg.bias, seed)));
            seq->add(std::unique_ptr<layers::iLayer>(layers::makeActivation(cfg.act)));
            seq->add(std::unique_ptr<layers::iLayer>(new layers::Linear(
                (int)cfg.hidden, (int)cfg.actionDim, cfg.bias, seed + 1u)));
        }
        return std::unique_ptr<layers::iLayer>(seq.release());
    }

    /* `(1, inDim)` 的单行视图 (元素数必须等于 inDim) */
    Tensor singleRow(const Tensor &state, const char *what) const
    {
        if (!state.valid()) {
            throw std::logic_error(std::string("RL::alg::Dqn::") + what + ": 空状态");
        }
        if (state.numel() != m_cfg.inDim) {
            throw std::invalid_argument(std::string("RL::alg::Dqn::") + what + ": 状态元素数 " +
                                        std::to_string((long long)state.numel()) + " != inDim " +
                                        std::to_string(m_cfg.inDim));
        }
        const Tensor cpu = state.isContiguous() ? state : state.contiguous();
        return cpu.view(Shape{1, (int)m_cfg.inDim});
    }

    /* 单行或整批的形状归一 (不做前向): (inDim,) ⇒ (1,inDim); (B,inDim) ⇒ 连续化 */
    Tensor normalizedStates(const Tensor &states, const char *what) const
    {
        if (!states.valid()) {
            throw std::logic_error(std::string("RL::alg::Dqn::") + what + ": 空张量");
        }
        if (states.numel() == m_cfg.inDim) { return singleRow(states, what); }
        if (states.rank() != 2 || (int64_t)states.shape()[1] != m_cfg.inDim) {
            throw std::invalid_argument(std::string("RL::alg::Dqn::") + what +
                                        ": 形状必须是 (B, " + std::to_string(m_cfg.inDim) +
                                        "), 实得 " + shapeText(states));
        }
        return states.isContiguous() ? states : states.contiguous();
    }

    /* `legal` ⇒ (1, actionDim) 的 0/1 掩码; nullptr ⇒ 全 1 (全合法) */
    Tensor maskRowOf(const facilities::MaskBits *legal, const char *what) const
    {
        Tensor mask = Tensor::zeros(Shape{1, (int)m_cfg.actionDim});
        mask.fill(1.0f);
        if (legal == nullptr) { return mask; }
        if ((int64_t)legal->bits() != m_cfg.actionDim) {
            throw std::invalid_argument(std::string("RL::alg::Dqn::") + what + ": 合法掩码宽 " +
                                        std::to_string(legal->bits()) + " != actionDim " +
                                        std::to_string(m_cfg.actionDim));
        }
        legal->toMask(mask);
        return mask;
    }

    static std::string shapeText(const Tensor &t)
    {
        std::string s = "(";
        for (int d = 0; d < t.rank(); ++d) {
            if (d > 0) { s += ", "; }
            s += std::to_string((long long)t.shape()[d]);
        }
        return s + ")";
    }

    /* 全局 L2 范数 = sqrt(Σ_张量 ‖g‖₂²)（逐张量走 linalg::norm2, double 累加） */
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
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_DQN_H
