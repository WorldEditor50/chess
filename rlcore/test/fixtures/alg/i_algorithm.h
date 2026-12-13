/*
 * ============================================================================
 *  rlcore/alg/i_algorithm.h - RL 算法的统一契约 (C3 / A1)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md §2.2。本文件是那份骨架的
 *  逐字落点，只多两处**必要**的接线（都写在这里，不藏在别处）:
 *    * `Rng` 是 `RL::nn::Rng` 的别名 —— 骨架里写的是 `Rng &rng`，而 rlcore 的随机源
 *      只有 `nn_tensor.h` 里那一个（`sampleFrom` / `uniform01` 已被 optim/`采样闸门`
 *      用过）。给别名而不是改签名，是为了让签名与规格书**逐字相同**；
 *    * `UpdateStats` 的五个字段与骨架一致，**不加**诊断字段 —— 规则 9 要求
 *      "诊断读数走独立的小结构，不进算法类的热路径"，于是 batch 的覆盖率/拒收计数
 *      在 `alg/batch.h` 的 `BatchStats`，本结构只放"每次 update 都会算的那五个数"。
 *
 *  为什么需要这一层: `chinesechess/src/rl` 里 PPO / SAC / DQN / BC 各自长在
 *  `*Agent` 类里，每个都自己写"前向 → 损失 → 反向 → 优化器 → 读数"，于是
 *  "换一个算法就要改一圈调用点"。这里把**算法**收敛成四个动词:
 *    * `act`     — 给一个局面，产出 (动作, logp, 价值)；随机性由调用方传 rng（同种子可复现）；
 *    * `update`  — 训练一步，批已在算法对象内部的缓冲里（样本怎么进来见 `alg/sample.h`
 *                  与 `alg/batch.h`），返回读数；
 *    * `params` / `grads` / `zeroGrad` / `paramCount` — 参数登记（优化器、存盘、
 *                  诊断与**有限差分闸门**共用同一个顺序）。
 *
 *  三条硬约束（规格书 §2.2，全部由测试闸门守着）:
 *    1. **不含任何游戏常量**: 输入维 / 动作维 / 隐藏宽全部由构造参数注入；
 *       `test_rlcore_bc.cpp` 的 [F] 直接读 `src/alg/*.h` 的源码串，断言不含
 *       任何"游戏维度"十进制整数（禁用清单在测试文件里，这里不重复写那些数）；
 *    2. **数值全走** `RL::linalg` / `layers::iLayer` / `loss::iLoss` /
 *       `optim::iOptimizer` / `policies::` —— 算法类里不许出现裸三重循环，也不许
 *       自己写 softmax；
 *    3. **样本与缓冲一律深拷贝**（`docs/tensor_v1_to_v2_semantic_breaks_2026_12.md`
 *       第 1/3 条）: 否则"TD 目标写进前向输出""整条轨迹共用一块内存"这两类静默错误
 *       会重现 —— 语义落点在 `alg/sample.h` 的 `setState()` 与 `alg/batch.h` 的
 *       `add()`，闸门在 `test_rlcore_bc.cpp` 的 [E]。
 *
 *  ⚠ 顺序纪律: `params()` 与 `grads()` 必须**同序同长**（优化器按参数下标存状态），
 *  且在一次训练里**不得重排** —— 与 `optim/optimizer.h` 的说明同一条纪律。
 * ============================================================================
 */
#ifndef RLCORE_ALG_I_ALGORITHM_H
#define RLCORE_ALG_I_ALGORITHM_H

#include <cstdint>
#include <vector>

#include "data/tensor.h"
#include "facilities/mask_bits.h"
#include "nn/nn_tensor.h"   /* RL::nn::Rng —— 决策的随机源 (同种子可复现) */

namespace RL {
namespace alg {

/* 决策出参: 动作为 -1 表示"没有产出动作"(调用方必须当场处理, 不要静默用它) */
struct ActOut
{
    int action = -1;
    float logp = 0.0f;    /* 采样时该动作的 log 概率 (PPO 的 ratio 要用) */
    float value = 0.0f;   /* 该局面的价值估计 (无价值头的算法恒 0) */
};

/* 一次 update 的读数 (只有五个字段: 诊断读数走 BatchStats, 见文件头) */
struct UpdateStats
{
    float loss = 0.0f;        /* 总损失 (批平均) */
    float policyLoss = 0.0f;  /* 策略项 */
    float valueLoss = 0.0f;   /* 价值项 (BC 没有价值目标 ⇒ 恒 0) */
    float entropy = 0.0f;     /* 策略熵 (nats; 批平均) —— 读数, 不进梯度 */
    float gradNorm = 0.0f;    /* 更新前梯度的全局 L2 范数 (裁剪前) */
};

/* 随机源别名: 契约里写 `Rng &rng`, 实参是 RL::nn::Rng (rlcore 里唯一的随机源) */
using Rng = nn::Rng;

class iAlgorithm
{
public:
    virtual ~iAlgorithm() = default;

    /* 算法名 (日志/存盘/诊断要认它; 测试钉住字符串) */
    virtual const char *name() const = 0;

    /*
     * 决策: `state` 的元素数 = 构造时注入的 inDim (形状 (1,inDim) 或一维皆可);
     * `legal` 为 nullptr 表示"全合法"(不掩码), 否则必须是 actionDim 宽的合法集。
     * 返回 action = -1 表示没有可执行的动作 (例如合法集为空) —— 响亮失败留给调用方。
     */
    virtual ActOut act(const Tensor &state, const facilities::MaskBits *legal, Rng &rng) = 0;

    /* 训练一步: 批已在算法对象内部的缓冲里; 返回读数 (空批必须响亮失败) */
    virtual UpdateStats update() = 0;

    /* 参数登记 (优化器、存盘、诊断共用; 顺序固定, 见文件头的顺序纪律) */
    virtual std::vector<Tensor *> params() = 0;
    virtual std::vector<Tensor *> grads() = 0;
    virtual void zeroGrad() = 0;
    virtual int64_t paramCount() const = 0;
};

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_I_ALGORITHM_H
