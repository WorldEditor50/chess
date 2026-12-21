#ifndef RLCORE_LOSS_POLICY_OBJECTIVE_H
#define RLCORE_LOSS_POLICY_OBJECTIVE_H

/*
 * ============================================================================
 *  policy_objective.h —— **策略目标**的两个实现（2026-12）
 * ============================================================================
 *
 *  为什么单独一个文件: 本仓库长期把"监督蒸馏"和"PPO"混着叫 —— 自对弈那条路径上
 *  策略项其实是**对搜索访问分布的监督交叉熵**（`dL/dz = p − t`，无 GAE、无优势，
 *  回报从不进 actor 梯度）。审计见 `chinesechess/docs/selfplay_stall_2026_12.md` §1，
 *  拆分的评估见 `chinesechess/docs/ppo_vs_distill_split_2026_12.md`。
 *
 *  两个实现，一个语义一份代码（AGENTS.md 规则 9）:
 *
 *    1. **监督蒸馏 (Distill)**: `dL/dz_i = p_i − t_i`  —— 目标就是搜索给的分布。
 *       实现在 `chinesechess/src/rl/ppo.cpp` 的 `RL::PPO::policyDlogit` (现役默认)。
 *
 *    2. **裁剪代理 (PPO)**: 只对**实际走过的那一手 a** 定义比率
 *           rho = p(a) / p_old(a)
 *           J   = min( rho·A , clip(rho, 1−ε, 1+ε)·A )
 *           dL/dz_i = −rho·A·( [i==a] − p_i )        (裁剪生效时该样本梯度为 0)
 *       **稠密**口径 = `alg/selfplay.h` 的 `ppoPolicyGrad`（被 `test_rlcore_alg` 的
 *       数值差分钉住）；**稀疏(合法列)**口径 = 本文件的 `ppoPolicyGradSparse`。
 *
 *  ⚠ 两种布局、一份语义: 稀疏版把"全部动作空间"换成"该局面的合法列"（中国象棋
 *    8100 维里只有 ~40 个合法位），所以**不能**与稠密版共用同一个循环；防漂移的办法
 *    是测试 —— `chinesechess/test/test_policy_objective_main.cpp` 把稀疏版的输出展开
 *    成稠密，与 `ppoPolicyGrad` **逐位比**。
 * ============================================================================
 */

#include <algorithm>
#include <vector>

namespace RL {

/*
 * 稀疏(合法列)口径的 PPO 裁剪代理梯度。
 *
 *   probs     : 合法列上的**新**策略概率 (Z ≡ 1，长度 = actionIdx.size())
 *   oldProbs  : 采样时的概率（同一归一化口径；长度不足 ⇒ 该样本不产生梯度）
 *   actionIdx : 合法列的动作下标（用来把 `action` 定位到列号）
 *   action    : **实际走过的那一手**的动作下标（绝对下标，不是列号）
 *   advantage : 该步的优势 A_t（GAE / MC−V / 搜索 Q − V 都可以，语义由调用方定）
 *   clipEps   : 裁剪 ε（<= 0 ⇒ 不裁剪 = 退化成"只对 a 做重要性加权的梯度"）
 *   scale     : 乘子（批平均时取 1/N；本仓库是逐样本累加梯度 ⇒ 传 1）
 *   out       : 输出 dL/dlogit，长度 = probs.size()；**先清空再写**
 *
 * 返回 false = 该样本不产生梯度（action 不在合法列里 / oldProb 缺失 / 被裁剪），
 * 这时 `out` 全 0。调用方应当把 false 的次数记下来（"白花的复用"的唯一度量）。
 */
inline bool ppoPolicyGradSparse(const std::vector<float> &probs,
                                const std::vector<float> &oldProbs,
                                const std::vector<int> &actionIdx,
                                int action, float advantage,
                                float clipEps, float scale,
                                std::vector<float> &out)
{
    const std::size_t n = probs.size();
    out.assign(n, 0.0f);
    if (n == 0 || actionIdx.size() != n || oldProbs.size() != n) {
        return false;
    }
    /* 定位"实际走过那一手"的列号 (线性查找: n ~ 40, 可忽略) */
    std::size_t k = n;
    for (std::size_t i = 0; i < n; i++) {
        if (actionIdx[i] == action) { k = i; break; }
    }
    if (k >= n) {
        return false;          /* 走过的动作不在合法列里 —— 数据错了, 宁可不算 */
    }
    const float pOld = std::max(1e-8f, oldProbs[k]);
    const float rho = probs[k] / pOld;
    /*
       裁剪: 只有"往有利方向继续走"的那些步才被卡住
       (A>0 时上界, A<0 时下界) —— 与 PPO 原论文的 min() 等价,
       与稠密版 `ppoPolicyGrad` 同一判据。
    */
    if (clipEps > 0.0f) {
        const bool clipped = (advantage > 0.0f && rho > 1.0f + clipEps) ||
                             (advantage < 0.0f && rho < 1.0f - clipEps);
        if (clipped) {
            return false;
        }
    }
    const float g = rho * advantage * scale;
    if (g == 0.0f) {
        return false;          /* A ≡ 0: 这一步没有信号 (别把它算成"走了梯度") */
    }
    for (std::size_t i = 0; i < n; i++) {
        const float ind = (i == k) ? 1.0f : 0.0f;
        /* dJ/dlogit_i = rho·A·(1[a] − p_i); 损失梯度取负号 */
        out[i] = -g * (ind - probs[i]);
    }
    return true;
}

} // namespace RL

#endif // RLCORE_LOSS_POLICY_OBJECTIVE_H
