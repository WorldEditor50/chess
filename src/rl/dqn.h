#ifndef DQNN_H
#define DQNN_H
#include <iostream>
#include <string>
#include <fstream>
#include <vector>
#include <deque>
#include <cmath>
#include <limits>
#include "net.hpp"
#include "rl_basic.h"

namespace RL {

/*
 *  ============================================================================
 *  bestActionInFrame —— "走子方视角"的最优动作 (2026-12 P0-2)
 *  ============================================================================
 *  本 agent 的 Q 与状态编码是**黑方为正的绝对口径** (dqnagent.cpp 的 encodeState
 *  把红子写成负值; 训练时用 moverRewardToBlackFrame 把走子方奖励换算到黑方口径)。
 *  于是"红方该走哪一手"不是 argmax 而是 **argmin**(红方要压低黑方的价值)。
 *
 *  原代码在 5 处直接 `qValues.argmax()`, 红方执子时等于专门挑对自己最差的着法,
 *  而且表面上照样能下完一局 (只是棋力被吃掉, 不会报任何错)。
 *  这里抽成可单测的纯函数 (test_dqn 里有对拍), 调用点统一用它。
 *
 *  参数: q = 黑为正的绝对 Q; mask = 合法位 (1 = 合法); moverColor = 走子方。
 *  返回: 合法位里"走子方视角"最大的下标; 没有合法位返回 -1。
 *  视角变换用 `-q` 而不是重排, 所以**黑方路径与原来的 argmax 逐位相同**。
 *  ============================================================================
 */
int bestActionInFrame(const Tensor &q, const Tensor &mask, int moverColor);

/*
 *  ============================================================================
 *  argmaxMasked —— TD 目标里的 bootstrap 掩码 (2026-12 P0-2 后半)
 *  ============================================================================
 *  `perceive` 的非终局分支要算 max_a' Q(s',a'), 原实现直接
 *  `QTargetNet.forward(x.nextState).argmax()` —— **在全部 128 个槽位上取 max**,
 *  于是 TD 目标可能取自一个根本走不出去的着法 (128 槽位哈希在标准开局只覆盖 38 个,
 *  见 DQN+MCTS 自检报告: "44 个合法着法 -> 38 个 Q 槽位")。
 *  这类错误不会崩, 只会让 Q 朝"走不出的着法的估值"收敛。
 *
 *  mask 为 nullptr 或尺寸不符时退化为"全合法"(= 旧行为, 保证调用点逐个迁移时
 *  不改变未迁移处的语义)。返回 -1 表示没有任何可选位 (调用方按旧行为处理)。
 *  ============================================================================
 */
int argmaxMasked(const Tensor &q, const Tensor *mask);

class DQN
{
public:
    DQN(){}
    explicit DQN(std::size_t stateDim, std::size_t hiddenDim, std::size_t actionDim);
    /* nextMask: 下一个局面的**合法动作掩码** (nullptr = 不掩码, 与旧行为相同)。
     * 给了它, TD 目标的 max 只在合法后继上取。 */
    void perceive(const Tensor& state,
                  const Tensor& action,
                  const Tensor& nextState,
                  float reward,
                  bool done,
                  const Tensor* nextMask = nullptr);
    Tensor& eGreedyAction(const Tensor& state);
    Tensor& noiseAction(const Tensor& state);
    Tensor& action(const Tensor &state);
    void experienceReplay(const Transition& x);
    void learn(std::size_t maxMemorySize = 4096,
               std::size_t replaceTargetIter = 256,
               std::size_t batchSize = 32,
               float learningRate = 0.001);
    void save(const std::string& fileName);
    /* 返回真实结果 (见 rl/ppo.h 里同一处的说明: 原来是 void, 把内核的失败吞掉了) */
    bool load(const std::string& fileName);
    /*
       chess-side divergence from snakeAI/rl/dqn.h:
       upstream made these members `protected`, but the chess agents
       (src/dqnagent.cpp, src/dqnmcts_agent.cpp, src/dqnagent.h:getExploreRate,
       src/dqnmcts_agent.h:getExploreRate) read/write `gamma` and `exploringRate`
       directly. They are kept public here so the chess agent code keeps compiling;
       tighten them to `protected` only together with adding accessors.
    */
public:
    std::size_t stateDim;
    std::size_t actionDim;
    float gamma;
    float exploringRate;
    int learningSteps = 0;
    /*
     * 最近一次 learn() 的平均平方 TD 误差 ("训练损失", 只给界面画曲线用)。
     * NaN = 还没学过。**不参与任何训练计算** —— 加它是因为象棋 RL 的训练在 GUI 里
     * 是后台不可见的, 没有一条损失曲线就完全看不出"到底有没有在学"。
     */
    double lastLoss = std::numeric_limits<double>::quiet_NaN();
    /* learn() 内部用: 本次批量的 TD 误差累加 */
    double lossSum = 0.0;
    int lossCount = 0;
    Net QMainNet;
    Net QTargetNet;
    std::deque<Transition> memories;
};
}
#endif // DQNN_H
