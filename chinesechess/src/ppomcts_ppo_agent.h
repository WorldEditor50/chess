#ifndef PPOMCTS_PPO_AGENT_H
#define PPOMCTS_PPO_AGENT_H

/*
 * ============================================================================
 *  ppomcts_ppo_agent.h —— **真 PPO agent**（2026-12）
 * ============================================================================
 *
 *  背景（一句话）：这个仓库里的 14 支 `监督蒸馏+MCTS` 界面 agent 一直被叫作 "PPO"，
 *  但它们在自对弈路径上的策略项其实是**对搜索访问分布的监督交叉熵**
 *  （`dL/dz = p − t`，无 GAE / 无优势，回报从不进 actor 的梯度）。
 *  审计见 `chinesechess/docs/selfplay_stall_2026_12.md` §1，
 *  分家方案见 `chinesechess/docs/ppo_vs_distill_split_2026_12.md`。
 *
 *  本文件把"真 PPO"做成一个**可以指名的 agent**（AGENTS.md 规则 9：一个实现 = 一个类，
 *  变体靠新增类/派生类，不用模式字符串在一条路径里堆分支）：
 *
 *      `PPOMCTSPPOAgent : public PPOMCTSAgent`
 *          构造时把策略目标切成 `PolicyObjective::ClippedPpo`，其余（搜索 / 骨干 /
 *          训练节拍 / 权重格式）与父类**完全相同** —— 于是两个 agent 可以用同一份
 *          权重、同一批开局、同一预算直接对弈或各自训练，差别只有**策略梯度那一项**。
 *
 *  真 PPO 的策略梯度（只对**实际走过的那一手** a 定义比率）：
 *      rho = p(a) / p_old(a)
 *      J   = min( rho·A , clip(rho, 1−ε, 1+ε)·A )        A = A_t (GAE)
 *      dL/dz_i = −rho·A·( [i==a] − p_i )                 裁剪生效时该样本梯度为 0
 *  实现在 `rlcore/src/loss/policy_objective.h` 的 `RL::ppoPolicyGradSparse`
 *  （与 `rlcore/src/alg/selfplay.cpp` 的稠密版 `RL::ppoPolicyGrad` 同语义；
 *   `test_policy_objective` 把两者逐位比）。
 *
 *  ⚠ 三条边界（都是"拒绝 > 静默退化"，实现在 `RL::PPO::accumulateGradSparse`）：
 *      1. 样本没有 `sampledAction` ⇒ 不产生策略梯度并计数；
 *      2. 分层口径（`hierEnabled`）⇒ 拒绝（ρ 定义在哪一级未定义）；
 *      3. 稀疏头不可用 ⇒ 拒绝。
 *  ⚠ **不宣称棋力**：critic 与搜索 Q 的秩相关只有 0.18~0.22（本仓库既有读数），
 *    所以"优势里的 V 很可能是噪声"这件事必须在读数（`ppoAdvAbsMean` / 裁剪份额）
 *    之后才谈对局。
 * ============================================================================
 */

#include "ppomcts_agent.h"

class PPOMCTSPPOAgent : public PPOMCTSAgent
{
public:
    /*
      构造函数只暴露"会影响策略目标/训练"的那几个参数：骨干、模拟/隐藏维度、
        gamma、lr、c_puct、moeAuxCoef、withGrad、gaeLambda。
       其余（hier/think/fuse/位置编码/循环深度/空间注意力）保持父类默认 ——
       因为真 PPO 在**分层口径**上是明确拒绝的（见文件头第 2 条边界），
       把它们开出来只会得到一个"拒绝并计数"的 agent，没有意义。
    */
    PPOMCTSPPOAgent(Chess &chess_,
                    int hiddenDim = 64,
                    float gamma_ = 0.99f,
                    float lr = 0.001f,
                    float cpuct = 0.7f,
                    int expertHidden_ = 64,
                    float moeAuxCoef_ = 0.1f,
                    bool withGrad_ = true,
                    RL::PPO::Backbone backbone_ = RL::PPO::Backbone::TbExperts,
                    float gaeLambda_ = 0.95f,
                    bool advNormalize_ = true)
        : PPOMCTSAgent(chess_, hiddenDim, gamma_, lr, cpuct, expertHidden_, moeAuxCoef_,
                       withGrad_, backbone_)
    {
        ppo.policyObjective = RL::PPO::PolicyObjective::ClippedPpo;
        ppo.ppoGaeLambda = gaeLambda_;
        ppo.ppoAdvNormalize = advNormalize_;
    }

    /*
       [2026-12-25] 模型名统一成"组件清单"格式 (规范见 chessboard_agentmeta.cpp 的
       agentDisplayName)。这一支是**基准/探针专用**的"真 PPO 目标"配置
       (`policyObjective = ClippedPpo`, 裁剪代理 + GAE) —— 名字里用 `clipped-gae` 标明它与
       "监督蒸馏目标的同骨干 agent" 不是同一支 (同名 = 读数没法归因, 本仓库栽过)。
       ⚠ 界面那条路不再靠这个名字区分口径: 界面由**行为克隆开关**切 SFT/RL
         (见 docs/opt_ledger_2026_12.md §10)。
    */
    std::string getName() const override
    {
        return "ppo + mcts + alphazero + clipped-gae";
    }
};

#endif // PPOMCTS_PPO_AGENT_H
