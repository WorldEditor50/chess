#include "dqn.h"
#include "layer.h"
#include "loss.h"
#include "concat.hpp"
#include "attention.hpp"
#include "transformer.hpp"
#include "moe.hpp"

RL::DQN::DQN(std::size_t stateDim_, std::size_t hiddenDim, std::size_t actionDim_)
    :stateDim(stateDim_), actionDim(actionDim_), gamma(0.99), exploringRate(1), learningSteps(0)
{
    /*
       Q 头必须是**线性**(无界)的, 不能是 Sigmoid  (2026-09 补修, 与 convdqn.cpp 对齐)。

       原来的 QMainNet/QTargetNet 最后一层是 `Layer<Sigmoid>`, 值域被压到 (0,1)。而象棋
       这边的奖励里有**负值**: 终局输棋是 -1、被吃红子按 `R_STEP_*` 一类的负项进账,
       TD 目标因此经常为负 —— 网络在结构上根本表示不出来。convdqn.cpp 早就因为同一个
       理由 (snake 的奖励以负为主) 改成了 Linear 并在那边留了实测: 旧的 Sigmoid 配置下
       Q 全部卡在 0.000、四选一的贪心正确率等于瞎猜, 因为负目标把 sigmoid 推进饱和区、
       导数 ≈ 0, 梯度直接死掉。dqn.cpp 当时漏改了, 这里补齐 (四个候选骨干分支一起改,
       避免换分支时又把 bug 换回来)。
    */
#if 1
    /*
       chess-side divergence from snakeAI/rl/dqn.cpp.
       The chess DQN used an MOE<16,16> + TransformerBlock<16> backbone (the
       comment that used to sit here still described the 3-layer MOE<8,4>
       network, which is why it looked like a mismatch). That architecture is
       kept ACTIVE so no chess-side work is lost; the three snakeAI variants
       follow below as #if 0 branches. They are mutually exclusive — move the
       `1` to the branch you want.

       NOTE: TransformerBlock<16> / MOE<16,16> over the 90-wide chess state only
       works with the CURRENT rl/attention.hpp, which clamps the head count to
       the largest divisor of d_model (15 heads, d_k = 6) instead of rounding
       d_model UP to d_k*NumHeads. With the previous attention.hpp, d_model was
       silently bumped from 90 to 96 while TransformerBlock kept 90-wide cached
       buffers, so this branch wrote and read out of bounds.
    */
    QMainNet = Net(MOE<16, 16>::_(stateDim, true),
                   TransformerBlock<16>::_(stateDim, true),
                   TanhNorm<Sigmoid>::_(stateDim, hiddenDim, true, true),
                   Layer<Linear>::_(hiddenDim, actionDim, true, true));

    QTargetNet = Net(MOE<16, 16>::_(stateDim, false),
                     TransformerBlock<16>::_(stateDim, false),
                     TanhNorm<Sigmoid>::_(stateDim, hiddenDim, true, false),
                     Layer<Linear>::_(hiddenDim, actionDim, true, false));
#elif 0
    /* snakeAI variant A: 4 trainable layers, no MOE */
    QMainNet = Net(Layer<Tanh>::_(stateDim, hiddenDim, true, true),
                   TanhNorm<Sigmoid>::_(hiddenDim, hiddenDim, true, true),
                   Layer<Tanh>::_(hiddenDim, hiddenDim, true, true),
                   TanhNorm<Sigmoid>::_(hiddenDim, hiddenDim, true, true),
                   Layer<Linear>::_(hiddenDim, actionDim, true, true));

    QTargetNet = Net(Layer<Tanh>::_(stateDim, hiddenDim, true, false),
                     TanhNorm<Sigmoid>::_(hiddenDim, hiddenDim, true, false),
                     Layer<Tanh>::_(hiddenDim, hiddenDim, true, false),
                     TanhNorm<Sigmoid>::_(hiddenDim, hiddenDim, true, false),
                     Layer<Linear>::_(hiddenDim, actionDim, true, false));
#elif 0
    /* snakeAI variant B: 16-way ScaledConcat feature extractor

       2026-09: `ScaledConcat` 重写过 (门控与特征解耦 / 门控 logits 无界 / 初始化按
       fan-in 缩放 / 专家类型是模板参数), 所以这一分支跟着换成新 API:
       `ScaledConcat<专家类型, 专家数, 每路单元数>`, 输出宽度仍是 16*4 = 64, 与下面
       那层 TanhNorm(16*4, hiddenDim) 对得上。
       专家取 MlpExpert (隐层 16): 一个才 ~1.6K 参数, 而 d->d 的 Layer<Gelu> 专家是
       90x90 = 8.2K/个。 */
    QMainNet = Net(ScaledConcat<MlpExpert, 16, 4>::_(stateDim, true, 16),
                   TanhNorm<Sigmoid>::_(16*4, hiddenDim, true, true),
                   Layer<Linear>::_(hiddenDim, actionDim, true, true));

    QTargetNet = Net(ScaledConcat<MlpExpert, 16, 4>::_(stateDim, false, 16),
                     TanhNorm<Sigmoid>::_(16*4, hiddenDim, true, false),
                     Layer<Linear>::_(hiddenDim, actionDim, true, false));
#else
    /* snakeAI audited default: MOE<8,4> + TanhNorm */
    QMainNet = Net(MOE<8, 4>::_(stateDim, true),
                   TanhNorm<Sigmoid>::_(stateDim, hiddenDim, true, true),
                   Layer<Linear>::_(hiddenDim, actionDim, true, true));

    QTargetNet = Net(MOE<8, 4>::_(stateDim, false),
                     TanhNorm<Sigmoid>::_(stateDim, hiddenDim, true, false),
                     Layer<Linear>::_(hiddenDim, actionDim, true, false));
#endif
    QMainNet.copyTo(QTargetNet);
}

void RL::DQN::perceive(const Tensor& state,
                       const Tensor& action,
                       const Tensor& nextState,
                       float reward,
                       bool done,
                       const Tensor* nextMask)
{
    memories.push_back(Transition(state, action, nextState, reward, done));
    /* [2026-12 P0-2 后半] 把"下一个局面的合法掩码"随样本带走: TD 目标的 max 只在
     * 合法后继上取 (Transition 里本来就有 nextLegalMask 这个字段, SAC 在用)。 */
    if (nextMask != nullptr && nextMask->numel() == actionDim) {
        memories.back().nextLegalMask = *nextMask;
    }
    return;
}

int RL::argmaxMasked(const Tensor &q, const Tensor *mask)
{    const std::size_t n = q.numel();
    if (n == 0) {
        return -1;
    }
    if (mask == nullptr || mask->numel() != n) {
        return (int)linalg::argmax(q);   /* 没给掩码 = 旧行为 (全量口径) */
    }
    int best = -1;
    float bestV = 0.0f;
    for (std::size_t i = 0; i < n; i++) {
        if ((*mask)[i] < 0.5f) {
            continue;
        }
        if (best < 0 || q[i] > bestV) {
            bestV = q[i];
            best = (int)i;
        }
    }
    return best;   /* -1 = 没有任何合法位, 调用方自己决定 */
}

double RL::leafValueInMoverFrame(const Tensor &q, const Tensor &mask, int moverColor)
{
    const std::size_t n = q.numel();
    if (n == 0 || mask.numel() != n) {
        return 0.0;
    }
    /* 黑方视角 = max_a Q; 红方视角 = max_a(-Q) = **-min_a Q**。
     * (注意不是 -max: 红方会挑让黑方最差的那一手, 也就是 Q 最小的那一手。) */
    const bool redMoves = (moverColor == 0 /* Stone::COLOR_RED */);
    double best = 0.0;
    bool any = false;
    for (std::size_t i = 0; i < n; i++) {
        if (mask[i] < 0.5f) {
            continue;
        }
        const double v = redMoves ? -(double)q[i] : (double)q[i];
        if (!any || v > best) {
            best = v;
            any = true;
        }
    }
    if (!any) {
        return -1.0;   /* 没有合法位: 该方输 (与 evaluateLeaf 原约定一致) */
    }
    if (best > 1.0) {
        best = 1.0;
    }
    if (best < -1.0) {
        best = -1.0;
    }
    return best;
}

RL::Tensor& RL::DQN::eGreedyAction(const Tensor &state)
{
    Tensor& out = QMainNet.forward(state);
    return eGreedy(out, exploringRate, false);
}

RL::Tensor& RL::DQN::noiseAction(const Tensor &state)
{
    Tensor& out = QMainNet.forward(state);
    return noise(out, exploringRate);
}

RL::Tensor &RL::DQN::action(const Tensor &state)
{
    return QMainNet.forward(state);
}

/* ---------------------------------------------------------------------------
 *  bestActionInFrame (2026-12 P0-2): 走子方视角的最优动作
 * ---------------------------------------------------------------------------
 *  Q 是"黑方为正"的绝对口径, 所以:
 *    黑方走 -> argmax(Q)           (与改动前的写法逐位相同)
 *    红方走 -> argmin(Q) = argmax(-Q)
 *  只比较 mask 为 1 的位; 没有合法位返回 -1 (调用方必须处理, 不能退化成"选 0 号")。
 * ------------------------------------------------------------------------- */
int RL::bestActionInFrame(const Tensor &q, const Tensor &mask, int moverColor)
{
    const std::size_t n = q.numel();
    if (n == 0 || mask.numel() != n) {
        return -1;
    }
    const bool redMoves = (moverColor == 0 /* Stone::COLOR_RED */);
    int best = -1;
    float bestV = 0.0f;
    for (std::size_t i = 0; i < n; i++) {
        if (mask[i] < 0.5f) {
            continue;   /* 非法位不参与 */
        }
        const float v = redMoves ? -q[i] : q[i];
        if (best < 0 || v > bestV) {
            bestV = v;
            best = (int)i;
        }
    }
    return best;
}

void RL::DQN::experienceReplay(const Transition& x)
{
    /*
     * IMPORTANT: Compute Q-target BEFORE the QMainNet.backward() call.
     *
     * CRITICAL BUG FIX: We must save QMainNet.forward(x.state) results
     * BEFORE calling QMainNet.forward(x.nextState), because forward()
     * overwrites the network's internal cached o-values. If we call
     * forward(x.nextState) first, then backward(x.state, ...) uses the
     * wrong cached intermediate values, corrupting all gradients.
     *
     * The safe ordering is:
     *   1. Forward x.state → out (deep copy)
     *   2. Compute qTarget from out (already have action index i)
     *   3. Call forward(x.nextState) only on QTargetNet (separate network)
     *   4. Backward on QMainNet with x.state → uses correctly cached state
     */
    int i = (int)linalg::argmax(x.action);

    if (x.done) {
        /* Terminal state: Q-target = reward directly */
        Tensor out = QMainNet.forward(x.state);
        Tensor qTarget = out.clone();   /* ⚠ v1 是深拷贝；不 clone 就会把 TD 目标写进前向输出本身（迁移陷阱 #1） */
        qTarget[i] = x.reward;
        /*
           顺便把这次 TD 误差记下来 (只给界面画"训练损失曲线"用, 不参与任何计算)。
           批量里逐样本累加, learn() 结束时除以 batchSize 得到平均 TD 误差。
        */
        const double td = (double)out[i] - (double)qTarget[i];
        lossSum += td * td;
        lossCount++;
        QMainNet.backward(x.state, Loss::MSE::df(out, qTarget));
    } else {
        /*
         * Non-terminal: need max_a' Q(s',a')
         * Use QTargetNet to evaluate, QMainNet to select action.
         * QMainNet.forward(x.state) saves the cached forward for backward.
         * CRITICAL: Don't call QMainNet.forward(x.nextState) BEFORE backward!
         */
        /* Forward on x.state first (caches values for backward) */
        Tensor out = QMainNet.forward(x.state);
        Tensor qTarget = out.clone();   /* ⚠ v1 是深拷贝；不 clone 就会把 TD 目标写进前向输出本身（迁移陷阱 #1） */

        /* Select best next action using QMainNet on SEPARATE network copy
           to avoid overwriting the cached x.state forward in QMainNet */
        /*
           [2026-12 P0-2 后半] 原来的写法是在**全部 actionDim 个槽位**上取 max:
              int k = (int)linalg::argmax(QTargetNet.forward(x.nextState));
           128 槽位哈希在标准开局只覆盖 38 个 (DQN+MCTS 的自检报告), 于是 TD 目标
           可能取自一个**走不出去的着法**的估值 —— 不崩不报错, 只是 Q 朝空气收敛。
           现在按样本带来的 nextLegalMask 只在合法后继上取; 没有掩码(旧样本)时
           退化为 argmax, 与改动前逐位相同。
        */
        const Tensor &vq = QTargetNet.forward(x.nextState);
        const int k = argmaxMasked(vq, &x.nextLegalMask);

        /* Evaluate next-state value using QTargetNet */
        if (k >= 0) {
            qTarget[i] = x.reward + gamma * vq[k];
        } else {
            /* 后继没有任何合法动作 (棋局本应已终局): 只留即时奖励 */
            qTarget[i] = x.reward;
        }

        const double td = (double)out[i] - (double)qTarget[i];
        lossSum += td * td;
        lossCount++;

        /* Backward on QMainNet with x.state (cached values intact) */
        QMainNet.backward(x.state, Loss::MSE::df(out, qTarget));
    }
    return;
}

void RL::DQN::learn(std::size_t maxMemorySize,
                    std::size_t replaceTargetIter,
                    std::size_t batchSize,
                    float learningRate)
{
    if (memories.size() < batchSize) {
        return;
    }

    lossSum = 0.0;
    lossCount = 0;

    /* update target network periodically (Polyak soft update) */
    if (learningSteps % replaceTargetIter == 0) {
        QMainNet.softUpdateTo(QTargetNet, 0.01);
        learningSteps = 0;
    }

    /* experience replay */
    std::uniform_int_distribution<int> uniform(0, memories.size() - 1);
    for (std::size_t i = 0; i < batchSize; i++) {
        int k = uniform(Random::engine);
        experienceReplay(memories[k]);
    }

    /* apply optimizer */
    QMainNet.RMSProp(learningRate, 0.9, 0);

    /* 本批的平均 TD 误差 (界面曲线用, 见 dqn.h 的 lastLoss) */
    if (lossCount > 0) {
        lastLoss = lossSum / (double)lossCount;
    }

    /* manage replay buffer: drop oldest entries when full */
    if (memories.size() > maxMemorySize + batchSize) {
        std::size_t k = std::min(batchSize, memories.size() - maxMemorySize);
        for (std::size_t i = 0; i < k; i++) {
            memories.pop_front();
        }
    }

    /* decay exploring rate: 0.9999^n: 1→0.5 at ~6931 steps, 1→0.1 at ~23026 steps */
    exploringRate *= 0.9999;
    exploringRate = exploringRate < 0.1 ? 0.1 : exploringRate;
    learningSteps++;
    return;
}

void RL::DQN::save(const std::string &fileName)
{
    QMainNet.save(fileName);
    return;
}

bool RL::DQN::load(const std::string &fileName)
{
    const int r = QMainNet.load(fileName);
    if (r != 0) {
        /*
           载入被拒 (结构指纹 / CRC 不匹配等) ⇒ 网络**没有被改动**。此时**不能**把它
           拷到目标网: 那会把"上次成功载入的权重"覆盖成"当前主网", 而两者此刻未必
           一致。直接返回失败, 让调用方(各 agent 的 loadModel)把失败传到上层。
        */
        std::cerr << "[weights] DQN::load 失败, 网络保持不变 (文件: "
                  << fileName << ")" << std::endl;
        return false;
    }
    QMainNet.copyTo(QTargetNet);
    return true;
}
