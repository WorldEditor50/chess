/*
 * ============================================================================
 *  rlcore/alg/double_dqn.h - Double DQN: 只差"选动作的网络" (C3 / A2)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §3 的 A2。
 *
 *  ----------------------------------------------------------------------------
 *  与 DQN 的**唯一**差别（一行公式，两个网络）
 *  ----------------------------------------------------------------------------
 *      DQN        : y = r + γ·max_a' Q_target(s', a')          ← 选与评都用目标网络
 *      Double DQN : a* = argmax_{a' ∈ legal(s')} Q_online(s', a')
 *                   y  = r + γ·Q_target(s', a*)                ← 在线选、目标评
 *
 *  为什么要这样: DQN 的 `max` 会把**目标网络自身的估计噪声**当成"这条转移很好"，
 *  于是 Q 系统性高估（overestimation bias）。Double DQN 用在线网络解耦"选哪个动作"
 *  与"这个动作值多少"，高估随之消失（van Hasselt 2016）。
 *
 *  ⚠ 差异必须**真的算得出来** —— 闸门 `test/test_rlcore_dqn.cpp` 的 [C] 用**同一个批、
 *  同一组权重**把 DQN 与 DoubleDqn 的 TD 目标分别钉死:
 *    * 两者的在线网络逐位相同（同种子）；
 *    * 两者的目标网络逐位相同（同种子 + 同一次扰动）；
 *    * 于是两份目标只在"选中的后继动作不同"的行上分叉，差异 = γ·(Q_t(a*) − max_a Q_t)。
 *  闸门里还独立用 `linalg::maskedArgmaxTo` 与一条 double 标量参考各算一遍 a*，核对
 *  DoubleDqn 选出的动作确实是**在线网络**的掩码 argmax。
 *
 *  ----------------------------------------------------------------------------
 *  实现形态（规则 9: 变体靠新增类/派生类，不用 `#ifdef` 或模式字符串）
 *  ----------------------------------------------------------------------------
 *  `DoubleDqn : Dqn`，**只覆盖 `bootstrapValuesTo()`** —— 同一套 Polyak、ε-greedy、
 *  损失、优化器、目标同步时机、诊断读数，一行都不重写。这也是"两者只差一件事"的
 *  最强保证: 想改 DQN 的训练循环就不可能忘了改 Double DQN。
 *
 *  ⚠ 旧的 `convdqn.cpp` 其实**已经是** Double DQN 的形态（用 `QMainNet` 选、
 *  `QTargetNet` 评），旧 `dqn.cpp` 才是标准 DQN（两个都用 `QTargetNet`）—— 两个文件
 *  的口径一直是分叉的。这里的 `Dqn` = 旧 `dqn.cpp` 的口径，`DoubleDqn` = 旧
 *  `convdqn.cpp` 的口径；哪一个更强取决于环境，**不要**把两者混成"一个开关"。
 * ============================================================================
 */
#ifndef RLCORE_ALG_DOUBLE_DQN_H
#define RLCORE_ALG_DOUBLE_DQN_H

#include <memory>
#include <utility>
#include <vector>

#include "alg/dqn.h"
#include "data/tensor.h"
#include "linalg/select.h"
#include "optim/optimizer.h"

namespace RL {
namespace alg {

class DoubleDqn : public Dqn
{
public:
    /* 配置与优化器口径与 `Dqn` 完全一致（见 `Dqn::Config`） */
    DoubleDqn(const Config &cfg, std::unique_ptr<optim::iOptimizer> opt)
        : Dqn(cfg, std::move(opt))
    {
    }

    const char *name() const override { return "DoubleDqn"; }

protected:
    /*
     *  Doubly-robust 的 bootstrap:
     *      a* = argmax_{a' ∈ nextMasks(s')} Q_online(s', a')
     *      V  = Q_target(s', a*)
     *
     *  ⚠ 这里有一次**在线网络**的前向（选择用）。它会把在线网络的输入缓存改写成
     *  s' —— 而 `update()` 的编排是"bootstrap → states 前向 → backward"，所以主前向
     *  会把缓存重新写对。**不要**在别处插前向（旧 `dqn.cpp` 的注释专门警告过:
     *  先 `forward(nextState)` 再 `backward(state)` 会用错中间量）。`act()` 也是安全的:
     *  它不做 backward。
     */
    void bootstrapValuesTo(std::vector<float> &out) override
    {
        const int64_t B = batch().size();
        if (B <= 0) {
            out.clear();
            return;
        }
        const Tensor ns = batch().nextStates();         /* (B, inDim) */
        const Tensor qOnline = net().forward(ns);       /* 选择: 在线网络 */
        const Tensor qTarget = targetNet().forward(ns); /* 评估: 目标网络 */
        fillBootstrap(qOnline, qTarget, out);           /* 共用父类的 gather + 计数 */
    }
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_DOUBLE_DQN_H
