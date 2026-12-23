#ifndef RL_SHARED_TRUNK_HPP
#define RL_SHARED_TRUNK_HPP

/*
 * ==================================================================
 *  [2026-11 O17] **PPO actor/critic 共享 trunk** —— 新类 `SharedTrunkNet`
 * ==================================================================
 *
 * 用户口径: "使用新的 c++ 类实现 PPO actor/critic 共享 trunk, 然后接入完整的思维链"。
 *
 * ------------------------------------------------------------------
 *  1. 为什么需要一个新类 (而不是给 `PPO` 加一个开关)
 * ------------------------------------------------------------------
 *  分离口径 (现状) 是**两张完整的网**:
 *      actor  = [骨干] -> Tanh(64) -> Softmax(8100)
 *      critic = [骨干] -> Tanh(64) -> Linear(1)
 *  于是每一次"既要策略又要价值"的地方都要跑**两遍骨干**。搜索里这件事每模拟发生
 *  一次 (展开要父节点的先验, 叶子估值要 critic), 训练里每条样本也发生一次。
 *
 *  `chinesechess/docs/agent_optimization_plan_2026_11.md` §5 的 O17 早就把它写成"未做, 且它不是
 *  ppo.h 的一个开关, 而是需要一次 API 改造"。那一轮给的判据是:
 *    ① 默认 Separate ⇒ 现有权重/读数/bench 一个字不动;
 *    ② `Shared` 参数量 ≈ Separate 的 1/2、**每模拟前向次数 2 → 1**(用计数器读);
 *    ③ `Separate` 路径与改动前**逐位相同**;
 *    ④ 棋力必须单独测 (共享网与分离网不是同一个模型, 不能用"逐位相同"当判据)。
 *
 *  本轮把"需要改 net.hpp 的反向 API"这条判断**修正**了: 不需要。SAC+AZ 那一支
 *  (`src/sacazagent.cpp` 的 TrunkMode::Shared) 已经在用现成的两个入口做到同一件事,
 *  它靠的是
 *    * `Net::backward()` 结束时把 dL/dx 留在 `Net::inputGrad` 里;
 *    * `iLayer::backward` 对**权重梯度是累加** (`linalg::matmulNtAcc` 累加进 `g.w`,
 *      `g.b += e`), 对 `o`/`e` 是清零。
 *  所以"两份损失在骨干上相加"可以这样写 (**顺序是硬约束**):
 *      ① 骨干前向**一次** -> h;
 *      ② 两个头各自算前向 (都读 h) 与反向 -> 各自得到 dL/dh;
 *      ③ dL/dh 相加;
 *      ④ 骨干按"相加后的 dL/dh"反向**一次**。
 *  为什么不能"两个头各反向一次骨干": 那等于把骨干的权重更新两次 (等价于把学习率
 *  乘 2), 而且 `Layer<Tanh>::backward` 会把 `o` 清掉 ⇒ 第二次反向读到的是空缓存。
 *  这正是 SACAZ 注释里写的那两条, 本类只是把它落成一份**可复用的类**。
 *
 * ------------------------------------------------------------------
 *  2. 三张网为什么都在这个类里, 而不是散在 PPO 里
 * ------------------------------------------------------------------
 *  共享 trunk 的**不变量**是"三个头看到的是同一个 h"。把它写成类成员之后:
 *      * `trunk` 只有一份, 没有第二个地方能建出"另一个骨干";
 *      * 三个部件的参数形状在建构造期就固定 (trunk: stateDim -> hiddenDim;
 *        policyHead: hiddenDim -> actionDim; valueHead: hiddenDim -> 1);
 *      * 存盘/指纹/参数量都有唯一口径 (见下面 saveActor/saveValue 的说明)。
 *
 * ------------------------------------------------------------------
 *  3. 权重文件口径 (刻意保持"每支 agent 2 个文件")
 * ------------------------------------------------------------------
 *  `PPO::save(actorPara, criticPara)` 的两文件约定被界面的元数据表
 *  (`ChessBoard::agentWeightFilesOf`) 与 `test_gui_seq_wiring` [8] 钉住, 所以这里
 *  **不新增文件数**:
 *      `_actor`  = [trunk 的所有层] + [policyHead 的那一层]   (与分离口径同形, 只是
 *                  共享口径下少了一份"critic 的骨干")
 *      `_critic` = [valueHead 的那一层]                       (只有 64x1 + 1 个标量)
 *  两个文件都走 `RL::Net::save/load` 的既有格式 (魔法字 + 可选形状指纹 v2), 所以
 *  损坏/截断/跨骨干载入的拒绝逻辑**一行都不用重写**。
 *  ⚠ 共享口径的 `_critic` 文件比分离口径小得多 (它不含骨干), 两者**互不通用** ——
 *    参数量不同 ⇒ `Net::load` 会明确拒绝, 这正是要的 (静默串权重是最坏的结果)。
 *
 * ------------------------------------------------------------------
 *  4. 与"完整思维链"的接口 (C7 那一套落在这个类上)
 * ------------------------------------------------------------------
 *  `evalLeaf()` 是搜索叶子估值的**唯一入口**: 一次骨干前向同时给出"合法集上的
 *  策略概率"与"价值"。C1 的 PV / C3 的候选带宽 / C2 的复核都建立在"先验与 Q 是
 *  同一个 h 算出来的"之上, 于是"档位"与"单次前向"不冲突 (见 ppomcts_agent 的
 *  `fuseLeafEval` 一节)。
 * ==================================================================
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#include "ilayer.h"
#include "layer.h"
#include "loss.h"
#include "net.hpp"
#include "tensor.hpp"
#include "linalg/gemm.h"   /* matmulAcc/matmulNtAcc/matmulTnAcc (v1 的 Tensor::MM::*) */

namespace RL
{

class SharedTrunkNet
{
public:
    /* 三段层的容器。**必须由调用方按顺序给出**, 见构造函数的说明。 */
    Net::Layers trunkLayers;
    Net::Layers policyHeadLayers;
    Net::Layers valueHeadLayers;

    /* 三张网: 骨干 (含共享 Tanh) / 策略头 / 价值头 */
    Net trunk;
    Net policyHead;
    Net valueHead;

    /*
       只读计数器 —— 判据 ② 的唯一依据 ("每模拟前向次数 2 -> 1" 必须能被读出来,
       而不是靠"感觉快了")。`resetCounters()` 在每次决策/每批学习前调。
    */
    long long trunkForwards = 0;      /* 骨干前向次数 */
    long long trunkBackwards = 0;     /* 骨干反向次数 (应与"前向次数"同量级) */
    long long headForwards = 0;       /* 两个头的前向次数之和 (含稀疏头) */
    long long policyBackwards = 0;
    long long valueBackwards = 0;
    void resetCounters()
    {
        trunkForwards = trunkBackwards = 0;
        headForwards = policyBackwards = valueBackwards = 0;
        fromBackwards = 0;
        thinkForwards = thinkBackwards = 0;
    }

    SharedTrunkNet() {}

    /*
       ============================================================
        构造: 三段层各就各位
       ============================================================
        * `trunkLayers_`      : 骨干 + **共享的那一层 Tanh(hidden)**。把 Tanh 放在
                                trunk 里面是刻意的: 分离口径里 Tanh 也是**两张网各
                                一份**, 但它的输入 (骨干输出) 在共享口径下只有一份,
                                而"共享 Tanh" 与"两个各 64 维的 Tanh 副本"对策略/价值
                                两条路径是**同一个函数** —— 放进 trunk 才能让下游的
                                两个头都吃到同一个 h (也是"参数量约 1/2"里省下来的
                                那一小部分之一)。
        * `policyHeadLayers_`: 一层 `Layer<Softmax>(hidden -> actionDim)`。
                                单层是必须的: 稀疏策略路径要 `sparseLogits` 作用在
                                **最后一层**上 (见 Net::sparseLogits)。
        * `valueHeadLayers_` : 一层 `Layer<Linear>(hidden -> 1)`。
        任何一段为空 ⇒ 本对象 `valid() == false`, 调用方必须当场响亮失败 (构造不出
        "没有价值的共享网"这种半成品)。
       ============================================================
    */
    SharedTrunkNet(const Net::Layers &trunkLayers_,
                   const Net::Layers &policyHeadLayers_,
                   const Net::Layers &valueHeadLayers_,
                   /* [C4] from 头 (h -> nCells); 空 = 不分层 */
                   const Net::Layers &fromHeadLayers_ = Net::Layers(),
                   /* [C5] 思考头 (h -> thinkDim); 空 = 没有控制信号 */
                   const Net::Layers &thinkHeadLayers_ = Net::Layers())
        : trunkLayers(trunkLayers_),
          policyHeadLayers(policyHeadLayers_),
          valueHeadLayers(valueHeadLayers_),
          trunk(trunkLayers_),
          policyHead(policyHeadLayers_),
          valueHead(valueHeadLayers_),
          fromHead(fromHeadLayers_),
          fromHeadLayers(fromHeadLayers_),
          thinkHead(thinkHeadLayers_),
          thinkHeadLayers(thinkHeadLayers_)
    {
        /* nCells / thinkDim 在**函数体**里取 (它们在类里声明得比这两个 Net 晚,
           放进初始化列表会触发 -Wreorder 告警 —— 而且这里读的是"层形状", 不是状态) */
        if (!fromHeadLayers.empty()) {
            int rows = 0, cols = 0;
            if (fromHeadLayers.back()->paramShape(rows, cols)) {
                nCells = rows;
            }
        }
        if (!thinkHeadLayers.empty()) {
            int rows = 0, cols = 0;
            if (thinkHeadLayers.back()->paramShape(rows, cols)) {
                thinkDim = rows;
            }
        }
    }

    bool valid() const
    {
        return !trunkLayers.empty() && !policyHeadLayers.empty() &&
               !valueHeadLayers.empty();
    }

    /*
       ================================================================
         [2026-12 遗留表 P8] 延迟权重梯度的刷写
       ================================================================
        本类**不继承 `iLayer`**（它是"三张 Net 的包装"），所以
        `PPO::flushDeferredGradAll()` 遍历 `actorP`/`critic` 时刷不到共享口径的
        MHA 层 —— 于是 `learnFromReplay` 里只能写
        `deferDWGrad() = (sharedTrunk_ == nullptr) && …`，共享 trunk 的训练
        **拿不到延迟累积的加速**。
        这里补一个同语义的转发：把五段 Net（骨干 / 策略头 / 价值头 / from 头 /
        思考头）里每一层的 `flushDeferredGrad()` 都调一遍。语义与
        `PPO::flushDeferredGradAll()` 完全一致 ⇒ 调用点仍必须"先清标志、再刷、
        再 applyGradients"。
       ================================================================
    */
    void flushDeferredGrad()
    {
        Net *nets[5] = {&trunk, &policyHead, &valueHead, &fromHead, &thinkHead};
        for (int k = 0; k < 5; ++k) {
            for (std::size_t i = 0; i < nets[k]->size(); ++i) {
                iLayer *l = (*nets[k])[i];
                if (l != nullptr) { l->flushDeferredGrad(); }
            }
        }
    }

    /* 参数量: 三段之和 (**骨干只算一次** —— 这正是"约 1/2"的来源) */
    long long paramCount() const
    {
        return trunk.paramCount() + policyHead.paramCount() + valueHead.paramCount() +
               fromHead.paramCount() + thinkHead.paramCount();
    }

    /* 与分离口径对照用的读数: 分离口径 = 2 x trunk + 2 个头 (C4/C5 的头两边都付) */
    long long separateParamCount() const
    {
        return 2 * trunk.paramCount() + policyHead.paramCount() + valueHead.paramCount() +
               fromHead.paramCount() + thinkHead.paramCount();
    }

    /* ----------------------------------------------------------------
     *  前向
     * ---------------------------------------------------------------- */

    /*
       骨干前向一次, 返回 h (= trunk 最后一层 Tanh 的输出)。
       ⚠ 返回的是**引用**, 而 `Layer<Tanh>::backward` 结束时会清 `o` —— 所以这个
         引用只在"本次前向之后、任何反向之前"有效 (与 SACAZ 的写法同一纪律)。
    */
    Tensor &forwardTrunk(const Tensor &state)
    {
        trunkForwards++;
        return trunk.forward(state);
    }

    /* 价值: 用**当前 h** 跑一次价值头 (不重跑骨干) */
    float valueFromTrunk()
    {
        headForwards++;
        Tensor &h = trunk.output();
        valueHead.forward(h);
        return (float)valueHead.output()[0];
    }

    /* 全量策略: 用**当前 h** 跑一次策略头 (8100 列; 搜索热路径不用它) */
    Tensor &policyFromTrunk()
    {
        headForwards++;
        Tensor &h = trunk.output();
        return policyHead.forward(h);
    }

    /* 稀疏策略: 只算 idx 那几行的 logit (R1 口径; 不写头的 o) */
    bool policySparseLogits(const std::vector<int> &idx, std::vector<float> &logits) const
    {
        if (policyHeadLayers.empty()) {
            return false;
        }
        return policyHeadLayers.back()->sparseLogits(trunkProbeOutput(), idx, logits);
    }

    bool policySparseSupported() const
    {
        if (policyHeadLayers.empty()) {
            return false;
        }
        return policyHeadLayers.back()->supportsSparseLogits() &&
               policyHeadLayers.back()->subsetSoftmax();
    }

    /*
       ============================================================
        **搜索叶子估值的唯一入口**: 一次骨干前向 -> 策略 (合法集上) + 价值
       ============================================================
        语义与"分离口径下先 actionMasked(state, idx) 再 value(state)"逐元素相等:
          * 策略: 骨干 -> 合法集 logits -> **在合法集上** softmax (Z ≡ 1);
          * 价值: 同一个 h -> 价值头 -> 标量。
        返回值 false 只表示"走不了稀疏策略路径" (头不支持 / 下标越界), 调用方必须
        回退到分离口径的两条调用 —— **不能**把 probs 当 0 用。
       ============================================================
    */
    bool evalLeaf(const Tensor &state,
                  const std::vector<int> &legalIdx,
                  std::vector<float> &probs,
                  float &valueOut)
    {
        probs.clear();
        valueOut = 0.0f;
        forwardTrunk(state);
        if (!policySparseSupported()) {
            return false;
        }
        std::vector<float> logits;
        if (!policySparseLogits(legalIdx, logits) || logits.size() != legalIdx.size()) {
            return false;
        }
        subsetSoftmaxProbs(logits, probs);
        valueOut = valueFromTrunk();
        return true;
    }

    /* 合法集上的数值稳定 softmax (与 PPO::sparsePolicyForward 同一口径) */
    static void subsetSoftmaxProbs(const std::vector<float> &logits, std::vector<float> &probs)
    {
        const std::size_t n = logits.size();
        probs.assign(n, 0.0f);
        if (n == 0) {
            return;
        }
        float m = logits[0];
        for (std::size_t i = 1; i < n; i++) {
            if (logits[i] > m) { m = logits[i]; }
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < n; i++) {
            const float e = std::exp(logits[i] - m);
            probs[i] = e;
            sum += (double)e;
        }
        if (!(sum > 1e-12) || !std::isfinite(sum)) {
            return;         /* 退化: 保持未归一化原值, 调用方按 dlogit = 0 处理 */
        }
        const float inv = (float)(1.0 / sum);
        for (std::size_t i = 0; i < n; i++) {
            probs[i] *= inv;
        }
    }

    /* ----------------------------------------------------------------
     *  反向: 两份损失在骨干上**相加**, 骨干只反向一次
     * ---------------------------------------------------------------- */

    /*
       稀疏策略头的解析梯度 (头的权重/偏置只落合法行) + dL/dh。

       这段是 `PPO::sparsePolicyBackward` 的**同一套算术**, 差别只有一处: 那里把
       dL/dh 写进 `actorP[headIndex-1]->e` 然后 `backwardFrom`, 这里把它交回调用方
       —— 因为共享口径下它还要与价值头的 dL/dh **相加**之后再进骨干。
       `h` 是本次前向的骨干输出 (即 `trunk.output()`); `dlogit` 与 `legalIdx` 对应。
    */
    void backwardPolicySparse(const std::vector<int> &legalIdx,
                              const std::vector<float> &dlogit,
                              std::vector<float> &dhOut)
    {
        dhOut.clear();
        if (policyHeadLayers.empty()) {
            return;
        }
        iFcLayer *head = dynamic_cast<iFcLayer *>(policyHeadLayers.back().get());
        if (head == nullptr) {
            return;
        }
        const std::size_t in = head->inputDim;
        const std::size_t wRow = (std::size_t)head->w.stride()[0];     /* == in (行主序) */
        const float *hd = trunkProbeOutput().data();
        const float *wd = head->w.data();
        float *gwd = head->g.w.data();
        float *gbd = head->g.b.data();
        dhOut.assign(in, 0.0f);
        const std::size_t n = dlogit.size();
        for (std::size_t i = 0; i < n; i++) {
            const float d = dlogit[i];
            if (d == 0.0f) {
                continue;
            }
            const std::size_t a = (std::size_t)legalIdx[i];
            if (a >= head->outputDim) {
                continue;       /* 越界下标: 与 sparseLogits 同一条契约 (交给全量路径) */
            }
            const float *wrow = wd + a * wRow;
            float *grow = gwd + a * wRow;
            for (std::size_t k = 0; k < in; k++) {
                grow[k] += d * hd[k];
                dhOut[k] += wrow[k] * d;
            }
            if (head->bias && a < head->g.b.numel()) {
                gbd[a] += d;
            }
        }
        policyBackwards++;
    }

    /*
       价值头的 MSE 反向。数值口径与 `PPO::accumulateGrad` 的 critic 段逐字相同:
       目标由调用方**夹好** (clampValue) 再进来, 这里只做 `MSE::df` + `backward`。
       `dhOut` = 价值头对 h 的梯度 (= `valueHead.inputGrad`, 拷出来是为了避免被
       后续的反向覆盖)。
    */
    void backwardValue(float valueTargetClamped, std::vector<float> &dhOut)
    {
        dhOut.clear();
        if (valueHeadLayers.empty()) {
            return;
        }
        Tensor target(1, 1);
        target[0] = valueTargetClamped;
        Tensor &v = valueHead.output();
        Tensor mseLoss = Loss::MSE::df(v, target);
        valueHead.backward(trunkProbeOutput(), mseLoss);
        const Tensor &gh = valueHead.inputGrad;
        dhOut.assign(gh.numel(), 0.0f);
        for (std::size_t i = 0; i < dhOut.size(); i++) {
            dhOut[i] = gh[i];
        }
        valueBackwards++;
    }

    /*
       骨干按"相加后的 dL/dh"反向**一次**。
       ⚠ 必须在两个头都算完之后调用 (头读的是骨干的 o, 而这里会把它清掉)。
    */
    void backwardTrunk(const Tensor &state, const std::vector<float> &dh)
    {
        if (trunkLayers.empty()) {
            return;
        }
        Tensor gh(dh.size(), 1);
        for (std::size_t i = 0; i < dh.size(); i++) {
            gh[i] = dh[i];
        }
        trunk.backward(state, gh);
        trunkBackwards++;
    }

    /* 双损失一步到位: 稀疏策略 (dlogit) + 价值 (已夹好的目标)
       [C5] 可选地再并进思考头的自监督梯度 (`thinkTgt` 非空时) —— 与上面两份**共享
       同一次骨干反向**, 所以"多加一个头"不会多跑一次骨干。 */
    void backwardDual(const Tensor &state,
                      const std::vector<int> &legalIdx,
                      const std::vector<float> &dlogit,
                      float valueTargetClamped,
                      const std::vector<float> *thinkTgt = nullptr)
    {
        std::vector<float> dhP, dhV, dhT;
        backwardPolicySparse(legalIdx, dlogit, dhP);
        backwardValue(valueTargetClamped, dhV);
        if (thinkTgt != nullptr) {
            backwardThink(*thinkTgt, dhT);
        }
        const std::size_t n = std::max(std::max(dhP.size(), dhV.size()), dhT.size());
        dhP.resize(n, 0.0f);
        for (std::size_t i = 0; i < n; i++) {
            if (i < dhV.size()) { dhP[i] += dhV[i]; }
            if (i < dhT.size()) { dhP[i] += dhT[i]; }
        }
        backwardTrunk(state, dhP);
    }

    /*
       全量策略头的反向 (8100 列那一条路: `trainStep` / 非稀疏回退)。
       与 `backwardPolicySparse` 的差别只有"梯度从哪来": 这里直接吃
       `Loss::CrossEntropy::df` 给的整向量 dL/dπ, 由 softmax 的雅可比往回传。
       `dhOut` = 策略头对 h 的梯度。
    */
    void backwardPolicyDense(const Tensor &policyLoss, std::vector<float> &dhOut)
    {
        dhOut.clear();
        if (policyHeadLayers.empty()) {
            return;
        }
        policyHead.backward(trunkProbeOutput(), policyLoss);
        const Tensor &gh = policyHead.inputGrad;
        dhOut.assign(gh.numel(), 0.0f);
        for (std::size_t i = 0; i < dhOut.size(); i++) {
            dhOut[i] = gh[i];
        }
        policyBackwards++;
    }

    /* 双损失 (全量策略 + 价值) —— 与 backwardDual 同一条纪律 */
    void backwardDualDense(const Tensor &state,
                           const Tensor &policyLoss,
                           float valueTargetClamped)
    {
        std::vector<float> dhP, dhV;
        backwardPolicyDense(policyLoss, dhP);
        backwardValue(valueTargetClamped, dhV);
        const std::size_t n = std::max(dhP.size(), dhV.size());
        dhP.resize(n, 0.0f);
        for (std::size_t i = 0; i < n; i++) {
            dhP[i] += dhV[i];
        }
        backwardTrunk(state, dhP);
    }

    /* ----------------------------------------------------------------
     *  优化器 / 范数
     * ----------------------------------------------------------------
     * 三段各自调一次 —— 骨干**只更新一次** (分离口径下它会被更新两次, 那是两张
     * 独立的网各学各的; 共享口径下它是一条链, 更新两次等于学习率乘 2)。
     */
    void RMSPropMode(float lr, float rho, float decay, int mode, float norm)
    {
        trunk.RMSPropMode(lr, rho, decay, mode, norm);
        policyHead.RMSPropMode(lr, rho, decay, mode, norm);
        /* [C4/C5] 两个小头也是 actor 侧的参数, 跟着同一个 lr 走 */
        if (hierEnabled()) {
            fromHead.RMSPropMode(lr, rho, decay, mode, norm);
        }
        if (thinkEnabled()) {
            thinkHead.RMSPropMode(lr, rho, decay, mode, norm);
        }
    }

    /* 价值头单独一个入口: `freezeCritic` 只能冻它 (背干仍然要学) */
    void valueRMSPropMode(float lr, float rho, float decay, int mode, float norm)
    {
        valueHead.RMSPropMode(lr, rho, decay, mode, norm);
    }

    /* 梯度范数: 骨干 + 策略头 (actor 侧); 价值头单列 */
    double actorGradNorm() const { return trunk.gradNorm() + policyHead.gradNorm(); }
    double valueGradNorm() const { return valueHead.gradNorm(); }

    /* ----------------------------------------------------------------
     *  存盘 / 载入 (见文件头 §3)
     * ---------------------------------------------------------------- */

    /* 造一个"共享口径的 actor 视图": [trunk | policyHead | fromHead | thinkHead]
       —— 只用于存盘/校验 (C4/C5 的头也是**参数**, 漏存会让"载入后读数变了") */
    Net actorView() const
    {
        Net::Layers all = trunkLayers;
        all.insert(all.end(), policyHeadLayers.begin(), policyHeadLayers.end());
        all.insert(all.end(), fromHeadLayers.begin(), fromHeadLayers.end());
        all.insert(all.end(), thinkHeadLayers.begin(), thinkHeadLayers.end());
        return Net(all);
    }

    int saveActor(const std::string &file, const std::string &tag = std::string())
    {
        Net v = actorView();
        v.semanticTag = tag;              /* [2026-12-24 M8] 语义标签随文件走 */
        return v.save(file);
    }

    int loadActor(const std::string &file, const std::string &tag = std::string())
    {
        Net v = actorView();
        v.semanticTag = tag;
        return v.load(file);
    }

    int saveValue(const std::string &file, const std::string &tag = std::string())
    {
        valueHead.semanticTag = tag;
        return valueHead.save(file);
    }
    int loadValue(const std::string &file, const std::string &tag = std::string())
    {
        valueHead.semanticTag = tag;
        return valueHead.load(file);
    }

    /* 权重往返/对局闸门用的"深拷贝" (逐层 copyTo, 不共用层对象) */
    void copyParamsFrom(const SharedTrunkNet &src)
    {
        const Net::Layers *pairs[5][2] = {
            { &trunkLayers, &src.trunkLayers },
            { &policyHeadLayers, &src.policyHeadLayers },
            { &valueHeadLayers, &src.valueHeadLayers },
            { &fromHeadLayers, &src.fromHeadLayers },
            { &thinkHeadLayers, &src.thinkHeadLayers },
        };
        for (int q = 0; q < 5; q++) {
            const Net::Layers &dst = *pairs[q][0];
            const Net::Layers &sv  = *pairs[q][1];
            for (std::size_t i = 0; i < dst.size() && i < sv.size(); i++) {
                sv[i]->copyTo(dst[i].get());
            }
        }
    }

    /* 权重指纹: 三段合并的一条 (用于"换成共享骨干后权重不再通用"的自检) */
    std::uint64_t structureFingerprint() const
    {
        Net v = actorView();
        std::uint64_t fp = v.structureFingerprint();
        /* 混进价值头的形状 (它不在 actor 视图里) */
        fp ^= (std::uint64_t)(valueHeadLayers.back()->paramCount() * 0x9E3779B97F4A7C15ull);
        int rows = 0, cols = 0;
        if (valueHeadLayers.back()->paramShape(rows, cols)) {
            fp ^= ((std::uint64_t)(std::uint32_t)rows << 32) | (std::uint64_t)(std::uint32_t)cols;
        }
        return fp;
    }

    int nCells = 0;              /* from 方的动作空间大小 (这个工程是 90) */
    bool hierEnabled() const { return nCells > 0 && !fromHeadLayers.empty(); }
    bool thinkEnabled() const { return thinkDim > 0 && !thinkHeadLayers.empty(); }

    /* ================================================================
     *  [2026-11 C4] **分层动作分解** π(a) = π_from(f) · π_to(t | f)
     * ================================================================
     *  动作下标口径 (与 PPOMCTSAgent::stepToActionIdx 一致): a = f * nCells + t。
     *
     *  为什么这一项必须等 O17 之后才做: 它需要**两个头吃同一个 h** —— 分离口径下
     *  "再建一张 from 网"意味着每次前向又多一份骨干, 而共享口径下 from 头只是
     *  第三个头, 边际成本是 90 x hiddenDim 的一次矩阵乘。
     *
     *  ⚠ 一个必须先说清的数学事实 (否则这一项会被做成**空操作**):
     *      若 π(a) = softmax_all(z)_a (一层 8100 维 softmax),
     *      那么"先把 z 按 from 分组归一、再乘 from 的边缘"**恰好还原**同一个分布
     *      (因为 p_f(f)·p_t(t|f) = s_f/S · e^{z_ft}/s_f = e^{z_ft}/S)。
     *    也就是说: **只改归一化方式 = 什么都没改**。真正让分解有意义的是
     *    from 的边缘来自**一个独立的头** u (参数与 z 无关):
     *          π(a) = softmax_f∈legal(u)_f  ·  softmax_{t∈legal(f)}(z_ft)
     *    于是"走哪个子"与"走到哪"是两套参数、两条监督信号, 损失也精确地分成两项:
     *          L = −Σ_f t_f·log π_from(f)  −  Σ_f Σ_t t_ft·log π_to(t|f)
     *        ⇒ dL/du_f   = π_from(f) − t_f            (t_f = 目标在 f 上的边缘)
     *        ⇒ dL/dz_ft  = π_to(t|f) − t_ft / t_f     (块内 softmax; t_f = 0 的块无梯度)
     *    这两条就是下面 `hierProbs` / `backwardFromHead` 的全部依据, 并在
     *    `test_shared_trunk` 里与"有限差分 + 手算的两项 CE"对照。
     * ================================================================ */
    Net fromHead;                              /* h -> nCells (from 方格的 softmax) */
    Net::Layers fromHeadLayers;

    /*
       分层归一化: 输入合法集与它们的两份 logit (扁平头 / from 头), 输出 π(a)。
       两级都**只在合法集上**归一 (与 R1 的 Z ≡ 1 口径一致):
         * π_from 只在"合法集里出现过的 from"上归一;
         * π_to   只在"该 from 的合法 to"上归一。
       于是 Σ_legal π(a) = 1 (可由调用方断言)。
       退化 (指数和不是有限正数) 时返回 false, 调用方必须回退 (不能当 0 概率用)。
    */
    static bool hierProbs(const std::vector<int> &legalIdx,
                          const std::vector<float> &flatLogits,
                          const std::vector<int> &fromIdx,
                          const std::vector<float> &fromLogits,
                          int cells,
                          std::vector<float> &probs)
    {
        probs.clear();
        const std::size_t n = legalIdx.size();
        if (n == 0 || flatLogits.size() != n || fromIdx.size() != fromLogits.size() ||
            cells <= 0) {
            return false;
        }
        probs.assign(n, 0.0f);
        /* ---- ① π_to(t|f): 块内 (同一个 from 的合法 to) 的数值稳定 softmax ---- */
        double total = 0.0;
        std::size_t i = 0;
        while (i < n) {
            const int f = legalIdx[i] / cells;
            std::size_t j = i;
            float m = flatLogits[i];
            while (j < n && legalIdx[j] / cells == f) {
                if (flatLogits[j] > m) { m = flatLogits[j]; }
                j++;
            }
            double s = 0.0;
            for (std::size_t k = i; k < j; k++) {
                const float e = std::exp(flatLogits[k] - m);
                probs[k] = e;
                s += (double)e;
            }
            if (!(s > 1e-12) || !std::isfinite(s)) {
                return false;
            }
            const float inv = (float)(1.0 / s);
            for (std::size_t k = i; k < j; k++) { probs[k] *= inv; }
            i = j;
        }
        /* ---- ② π_from(f): 在"合法集里出现过的 from"上做 softmax ---- */
        std::vector<float> pf(fromLogits.size(), 0.0f);
        if (!fromLogits.empty()) {
            float m = fromLogits[0];
            for (std::size_t k = 1; k < fromLogits.size(); k++) {
                if (fromLogits[k] > m) { m = fromLogits[k]; }
            }
            double s = 0.0;
            for (std::size_t k = 0; k < fromLogits.size(); k++) {
                const float e = std::exp(fromLogits[k] - m);
                pf[k] = e;
                s += (double)e;
            }
            if (!(s > 1e-12) || !std::isfinite(s)) {
                return false;
            }
            const float inv = (float)(1.0 / s);
            for (std::size_t k = 0; k < pf.size(); k++) { pf[k] *= inv; }
        }
        /* ---- ③ 乘起来: π(a) = π_from(f) · π_to(t|f) ---- */
        for (std::size_t k = 0; k < n; k++) {
            const int f = legalIdx[k] / cells;
            float p = 0.0f;
            for (std::size_t q = 0; q < fromIdx.size(); q++) {
                if (fromIdx[q] == f) { p = pf[q]; break; }
            }
            probs[k] *= p;
            total += (double)probs[k];
        }
        return total > 1e-12;
    }

    /* 用**当前 h** 跑一次 from 头, 只算 idx 那几行 (稀疏, 90 维代价可忽略) */
    bool fromSparseLogits(const std::vector<int> &idx, std::vector<float> &logits) const
    {
        if (!hierEnabled()) {
            return false;
        }
        return fromHeadLayers.back()->sparseLogits(trunkProbeOutput(), idx, logits);
    }

    /*
       ============================================================
        **策略概率的唯一出口** (扁平 / 分层两条口径)
       ============================================================
        搜索 (evalLeaf / actionMasked) 与训练 (accumulateGradSparse) **必须**用同一个
        函数算概率 —— 否则"搜索用扁平 softmax、训练用分层归一"会让两边对同一局面给出
        不同的 π, 而这种不一致不会报任何错, 只会让训练目标与搜索行为慢慢错开。
        `legalIdx` 是合法动作下标 (a = f*cells + t), 返回与之等长的概率。
        返回 false = 走不了这条口径 (调用方回退)。
       ============================================================
    */
    bool policyProbs(const std::vector<int> &legalIdx, std::vector<float> &probs)
    {
        probs.clear();
        if (legalIdx.empty()) {
            return false;
        }
        std::vector<float> logits;
        if (!policySparseLogits(legalIdx, logits) || logits.size() != legalIdx.size()) {
            return false;
        }
        if (!hierEnabled()) {
            subsetSoftmaxProbs(logits, probs);
            return !probs.empty();
        }
        /* ---- 分层: from 头给出 π(from), 扁平头给出 π(to|from) ---- */
        std::vector<int> fromIdx;
        fromIdx.reserve(legalIdx.size());
        for (std::size_t i = 0; i < legalIdx.size(); i++) {
            const int f = legalIdx[i] / nCells;
            bool seen = false;
            for (std::size_t q = 0; q < fromIdx.size(); q++) {
                if (fromIdx[q] == f) { seen = true; break; }
            }
            if (!seen) { fromIdx.push_back(f); }
        }
        std::vector<float> fromLogits;
        if (!fromSparseLogits(fromIdx, fromLogits) || fromLogits.size() != fromIdx.size()) {
            return false;
        }
        if (!hierProbs(legalIdx, logits, fromIdx, fromLogits, nCells, probs)) {
            return false;
        }
        hierForwards++;
        return true;
    }
    long long hierForwards = 0;

    /*
       [C4] 分层口径下的梯度 (纯 CE / PPO 裁剪代理目标 两种口径)

       损失精确地分成两项 (推导见类顶部) —— **前提是没有信任域** (oldProb 为空):
            L = −Σ_f t_f·log π_from(f) − Σ_f Σ_t t_ft·log π_to(t|f)
       于是
            dL/du_f  = π_from(f) − t_f              (逐 from 一个数)
            dL/dz_ft = π_to(t|f) − t_ft / t_f       (逐合法动作一个数; t_f = 0 的块全部 0)

       ================================================================
        [2026-11 C4+clip] **裁剪代理目标在分层口径下 ρ 是哪一级?**
       ================================================================
        答案: ρ 仍然是**动作概率**的比值, 只是它按层乘开:
              ρ_a = π_new(a)/π_old(a) = [π_f_new(f)/π_f_old(f)] · [π_t_new(t|f)/π_t_old(t|f)]
        这**不是**一个可以随便选的口径 —— PPO 的代理目标理论要求 ρ 是"行为策略对
        目标策略的似然比", 而"行为策略"在这里就是 π_new(a) 本身。把 ρ 定义成
        "某一级的比值"会让裁剪的语义变成"只裁那一级", 而 action 的似然比没被约束。
        ⚠ π_old **不需要新存**: agent 入库时存的 `oldProb` 就是合法集上的 π_old(a),
          它的按 from 分块求和**就是** π_f_old。所以没有新的样本字段、也没有新格式。

        设 k_a = [未裁剪]·ρ_a·A_a (A_a = t_a − π_old,a, 与扁平口径同一个优势定义),
        则 (推导: 对两级 softmax 各用 ∂ρ/∂z = ρ(δ−p)、∂ρf/∂u = ρf(δ−pf)):
              dL/dz_i = π_to(i|f)·K_block(i) − k_i        K_block = Σ_{a∈同一块} k_a
              dL/du_g = π_from(g)·K − K_g                K = Σ_a k_a, K_g = Σ_{a∈g} k_a
        **退化校验**: 若把 ρf ≡ 1 (即 from 头不存在) 且只有一块, 这两式分别变成
        `p_i·Σk − k_i` 与 `pf·K − K`(= 0) —— 与扁平口径的公式**逐字相同**,
        所以这不是另一套算法, 而是同一套在两级上的形式。

        ⚠ **熵奖励在分层口径下不参与** (诚实记录): H(π) = H(π_from) + Σ_f π_f·H(π_to|f),
          它对 u 与 z 的梯度是另一套推导 (含 E_pf[H] 那一项), 本轮不做 ——
          `entropyCoef` 在这一支里被**忽略**, 并由 `test_shared_trunk` 断言"改它
          不改变梯度", 免得后人以为它生效了。
       ================================================================
    */
    void hierGradients(const std::vector<int> &legalIdx,
                       const std::vector<float> &probs,
                       const std::vector<float> &tgt,
                       const std::vector<float> &oldProb,
                       float clipEps,
                       std::vector<float> &dlogit,
                       std::vector<int> &fromIdxOut,
                       std::vector<float> &dFrom)
    {
        const std::size_t n = legalIdx.size();
        dlogit.assign(n, 0.0f);
        fromIdxOut.clear();
        dFrom.clear();
        if (n == 0 || probs.size() != n || tgt.size() != n) {
            return;
        }
        /* ---- ① from 的下标集合 + 目标在 from 上的边缘 t_f + π_f(new)/π_f(old) ---- */
        std::vector<float> tFrom, pFrom, pFromOld;
        for (std::size_t i = 0; i < n; i++) {
            const int f = legalIdx[i] / nCells;
            bool seen = false;
            for (std::size_t q = 0; q < fromIdxOut.size(); q++) {
                if (fromIdxOut[q] == f) { seen = true; break; }
            }
            if (!seen) {
                fromIdxOut.push_back(f);
                tFrom.push_back(0.0f);
                pFrom.push_back(0.0f);
                pFromOld.push_back(0.0f);
            }
        }
        for (std::size_t i = 0; i < n; i++) {
            const int f = legalIdx[i] / nCells;
            for (std::size_t q = 0; q < fromIdxOut.size(); q++) {
                if (fromIdxOut[q] != f) { continue; }
                tFrom[q] += tgt[i];
                pFrom[q] += probs[i];
                if (i < oldProb.size()) { pFromOld[q] += oldProb[i]; }
                break;
            }
        }
        const bool useRatio = (clipEps > 0.0f) && (oldProb.size() == n);
        if (!useRatio) {
            /* ---- 纯交叉熵 (没有信任域): 与类顶部那两条公式一致 ---- */
            dFrom.resize(fromIdxOut.size(), 0.0f);
            for (std::size_t q = 0; q < fromIdxOut.size(); q++) {
                dFrom[q] = pFrom[q] - tFrom[q];
            }
            for (std::size_t i = 0; i < n; i++) {
                const int f = legalIdx[i] / nCells;
                std::size_t q = 0;
                for (; q < fromIdxOut.size(); q++) { if (fromIdxOut[q] == f) { break; } }
                const float tf = (q < tFrom.size()) ? tFrom[q] : 0.0f;
                const float pf = (q < pFrom.size()) ? pFrom[q] : 0.0f;
                if (pf > 1e-12f) {
                    dlogit[i] = probs[i] / pf - ((tf > 1e-12f) ? (tgt[i] / tf) : 0.0f);
                }
            }
            return;
        }
        /* ---- 裁剪代理目标: k_a = [未裁剪]·ρ_a·A_a, 然后两级各回传一次 ---- */
        std::vector<float> k(n, 0.0f);
        for (std::size_t i = 0; i < n; i++) {
            const float po = (oldProb[i] > 1e-8f) ? oldProb[i] : 1e-8f;
            const float rho = probs[i] / po;                 /* = ρf·ρt (乘开的同一件事) */
            const float adv = tgt[i] - oldProb[i];
            const float rhoClipped = std::min(std::max(rho, 1.0f - clipEps), 1.0f + clipEps);
            const bool clipped = (rhoClipped * adv) < (rho * adv);
            k[i] = clipped ? 0.0f : (rho * adv);
        }
        std::vector<float> kBlock(fromIdxOut.size(), 0.0f);
        double kAll = 0.0;
        for (std::size_t i = 0; i < n; i++) {
            for (std::size_t q = 0; q < fromIdxOut.size(); q++) {
                if (fromIdxOut[q] == legalIdx[i] / nCells) { kBlock[q] += k[i]; break; }
            }
            kAll += (double)k[i];
        }
        /* dL/dz_i = π_to(i|f)·K_block(i) − k_i */
        for (std::size_t i = 0; i < n; i++) {
            const int f = legalIdx[i] / nCells;
            std::size_t q = 0;
            for (; q < fromIdxOut.size(); q++) { if (fromIdxOut[q] == f) { break; } }
            const float pf = (q < pFrom.size()) ? pFrom[q] : 0.0f;
            if (pf > 1e-12f) {
                dlogit[i] = (probs[i] / pf) * kBlock[q] - k[i];
            }
        }
        /* dL/du_g = π_from(g)·K − K_g */
        dFrom.resize(fromIdxOut.size(), 0.0f);
        for (std::size_t q = 0; q < fromIdxOut.size(); q++) {
            dFrom[q] = (float)((double)pFrom[q] * kAll) - kBlock[q];
        }
    }

    /*
       from 头的反向: 吃 dL/du (与 fromIdx 等长, 稀疏), 产出 dL/dh 加到 dhOut。
       与 `backwardPolicySparse` 同一套算术 (头只落合法行)。
    */
    void backwardFromHead(const std::vector<int> &fromIdx,
                          const std::vector<float> &dlogit,
                          std::vector<float> &dhOut)
    {
        dhOut.clear();
        if (!hierEnabled()) {
            return;
        }
        iFcLayer *head = dynamic_cast<iFcLayer *>(fromHeadLayers.back().get());
        if (head == nullptr) {
            return;
        }
        const std::size_t in = head->inputDim;
        const std::size_t wRow = (std::size_t)head->w.stride()[0];
        const float *hd = trunkProbeOutput().data();
        const float *wd = head->w.data();
        float *gwd = head->g.w.data();
        float *gbd = head->g.b.data();
        dhOut.assign(in, 0.0f);
        for (std::size_t i = 0; i < dlogit.size() && i < fromIdx.size(); i++) {
            const float d = dlogit[i];
            if (d == 0.0f) { continue; }
            const std::size_t a = (std::size_t)fromIdx[i];
            if (a >= head->outputDim) { continue; }
            const float *wrow = wd + a * wRow;
            float *grow = gwd + a * wRow;
            for (std::size_t k = 0; k < in; k++) {
                grow[k] += d * hd[k];
                dhOut[k] += wrow[k] * d;
            }
            if (head->bias && a < head->g.b.numel()) {
                gbd[a] += d;
            }
        }
        fromBackwards++;
    }

    long long fromBackwards = 0;

    /* ================================================================
     *  [2026-11 C5] **思考头** (中间"思考"信号驱动搜索控制)
     * ================================================================
     *  用户口径 (计划 §4 C5): 在同一次前向里加一个小头, 输出用于 (a) 将军延伸的
     *  触发、(b) 搜索的豁免/收紧、(c) 候选带过滤; **不作为主损失的目标**, 只作
     *  控制信号。
     *
     *  ⚠ 一条必须写下来的判断: **完全不训练的随机头 = 纯噪声**, 拿它去改搜索等于
     *    让搜索随机地变好/变坏, 而且"看起来在工作"。所以这里的做法是**自监督**:
     *    两个输出各自对齐一个**已经存在**的、从搜索本身就能算出来的量 ——
     *       think[0] ↔ 本轮训练目标的**归一化熵** (搜索有多"尖": 0 = 一手独大, 1 = 摊平)
     *       think[1] ↔ |价值目标| (这一局有多"决胜")
     *    两者都随 `ReplaySample` 一起来 (actionProb / valueTarget), **不需要任何新标签**,
     *    也不改主损失的一条梯度走向 —— 它们只驱动**搜索参数**, 不进策略/价值目标。
     *    这与"只作控制信号"的意图一致, 同时避免"用噪声指挥搜索"。
     * ================================================================ */
    Net thinkHead;                             /* h -> thinkDim (线性, 取值再夹到 (0,1)) */
    Net::Layers thinkHeadLayers;
    int thinkDim = 0;

    /* 用当前 h 跑一次思考头, 输出夹到 (0,1) —— 只作控制信号 */
    bool thinkSignals(std::vector<float> &out)
    {
        out.clear();
        if (!thinkEnabled()) {
            return false;
        }
        headForwards++;
        Tensor &h = trunk.output();
        Tensor &o = thinkHead.forward(h);
        out.assign((std::size_t)thinkDim, 0.0f);
        for (int k = 0; k < thinkDim && (std::size_t)k < o.numel(); k++) {
            const double v = (double)o[(std::size_t)k];
            /* 逻辑/线性都夹到 (0,1): 控制信号只需要单调, 不需要概率语义 */
            const double c = 1.0 / (1.0 + std::exp(-v));      /* logistic */
            out[(std::size_t)k] = (float)c;
        }
        return true;
    }

    /*
       思考头的自监督辅助反向: 目标在 (0,1) 内, 用 MSE 的梯度 (out − target)。
       它只走**思考头自己**, 并把它对 h 的梯度交给调用方累加 —— 所以它与主损失
       共享同一次骨干反向 (不额外多一次)。
    */
    void backwardThink(const std::vector<float> &targets, std::vector<float> &dhOut)
    {
        dhOut.clear();
        if (!thinkEnabled() || targets.size() != (std::size_t)thinkDim) {
            return;
        }
        Tensor &o = thinkHead.output();
        Tensor d((std::size_t)thinkDim, 1);
        bool any = false;
        for (int k = 0; k < thinkDim; k++) {
            /* 前向夹过 logistic ⇒ 这里也按 logistic 的导数链式一次 (∂c/∂v = c(1−c)) */
            const double v = (double)o[(std::size_t)k];
            const double c = 1.0 / (1.0 + std::exp(-v));
            const double dcdv = c * (1.0 - c);
            d[(std::size_t)k] = (float)((c - (double)targets[(std::size_t)k]) * dcdv);
            if (d[(std::size_t)k] != 0.0f) { any = true; }
        }
        if (!any) {
            return;
        }
        thinkHead.backward(trunkProbeOutput(), d);
        const Tensor &gh = thinkHead.inputGrad;
        dhOut.assign(gh.numel(), 0.0f);
        for (std::size_t i = 0; i < dhOut.size(); i++) { dhOut[i] = gh[i]; }
        thinkBackwards++;
    }
    long long thinkBackwards = 0;
    long long thinkForwards = 0;

private:
    /* 返回骨干当前输出 (只读)。`Net::output()` 是非 const 的, 这里只是为了让
       const 成员函数也能读它 —— 语义完全一致 ("读最后一次前向的 o")。 */
    const Tensor &trunkProbeOutput() const
    {
        return const_cast<Net &>(trunk).output();
    }
};

} // namespace RL

#endif // RL_SHARED_TRUNK_HPP
