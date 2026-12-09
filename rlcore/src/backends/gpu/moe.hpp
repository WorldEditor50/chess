#ifndef RL_GPU_MOE_HPP
#define RL_GPU_MOE_HPP
/*
   ============================================================
    [2026-12] 设备侧稀疏 MoE：与 `layers::Moe` 对齐的直通实现（B1）
   ============================================================
    几何/语义与 `rlcore/src/layers/moe.h` 逐项对齐（**每样本**一次门控，v1 只支持 B=1，
    因为门控/专家缓存都是单样本的 —— CPU 那边 B>1 直接抛异常，这里 build 时就要求
    dim 与单样本）：

      z    = Wg·x + bg                      (线性门控, 与 CPU 默认 GateStructure::Linear 同)
      gate = softmax(z)                     (softmax; logistic 门控**未实现**，见下)
      S    = top-k(gate + lossFreeBias)     (严格 `>` ⇒ 并列取小下标)
      o    = Σ_{i∈S} gate_i·expert_i(x)     (加权用 gate，**不含** loss-free 偏置)
      dG_i = <dY, expert_i(x)>              (只对 i∈S)
      dz   = gate ⊙ (dG − <gate,dG>)        (softmax 的雅可比转置)
      dX   = Wgᵀ·dz + Σ_{i∈S} g_i·(expert_i 的反向)
      gWg += dz⊗x ;  gbg += dz

    专家 = `layers::MlpExpert` 同构：Linear(dim→hidden)+Tanh → Linear(hidden→hidden)+Tanh
    → Linear(hidden→dim)，每个 Linear 带偏置。

    设备分工（哪些留在主机，写清楚免得误判）:
      * 权重/梯度：常驻设备（GpuMatrix，含设备侧梯度缓冲）；
      * 偏置（每个 Linear 的 b、门控 bg、loss-free 偏置）：**极小向量留在主机**，
        每次调用 host→device 上传（add_bias 的既有口径）；
      * 路由：`gpu::moe_topk_device`（**现有内核的组合**：route+掩码+one-hot 点积，
        没有新增内核），top-k 的**下标与门控概率**回读主机 topK 个数（下面要按专家
        逐个跑设备侧专家链，必须知道选择，这是本层唯一的强制同步）；
      * aux 负载损失的统计量（probSum/xSum）在设备上**累加**，`addAuxGradient` 时
        回读 E+D 个数，再复用 `moe_aux_grad` 的设备内核算 dz 与 dz⊗xBar。

    ⚠ 三条口径差异（都是「与 CPU 数值等价、累加顺序不同」或「未实现」，不是 bug）:
      1. 梯度是**覆盖**语义（`gemm_batch_t_acc` 的默认），CPU 是跨调用累加 ——
         多次 backward 要累加时显式传 `accumulate=true`；
      2. topK ≥ E 时 CPU 按**下标升序**遍历全部专家，这里是按门控降序（集合相同，
         Σ gate_i·expert_i 的浮点累加顺序不同，差值在 1e-7 量级）；
      3. `GateActivation::Logistic` / `GateStructure::Mlp` 门控**没有**设备实现
         （build 会返回 false 并给出原因）：aux 损失的设备内核只支持 softmax 线性门控。

    ⚠ 性能预期：CPU 这一层本来就是**单样本**（一次 forward 一个样本），设备侧每个
    选中专家要 3 次 GEMM + 2 次 tanh + 3 次 add_bias + 若干次搬运，而单次内核启动在
    本机就是 ~10–19 µs ⇒ 这个形状下设备**注定比 CPU 慢**（读数见
    test_rlcore_gpu_moe 的计时段，如实报出）。它的价值是「与 CPU 逐项对拍的设备侧
    参照实现」，供将来批量化（B>1 路由 + 分组 GEMM，同 token_moe）时复用。
   ============================================================
*/
#include <cstddef>
#include <memory>
#include <vector>

#include "backend.hpp"   /* GpuAct / GpuMatrix / moe_topk_device */

namespace RL {
namespace gpu {

class DeviceMoe
{
public:
    struct Spec
    {
        std::size_t dim = 0;            /* 输入/输出维（= CPU 的 dim） */
        std::size_t experts = 0;        /* E */
        std::size_t topK = 1;           /* k，> E 时按 E（与 CPU 的 clamp 一致） */
        std::size_t expertHidden = 0;   /* MlpExpert 的 hidden */
    };

    /* 参数/梯度的**扁平指针表**，顺序 = [0] Wg(E,dim) [1] bg(E)
       然后每个专家 6 项：L1.W(hidden,dim) L1.b(hidden) L2.W(hidden,hidden) L2.b(hidden)
       L3.W(dim,hidden) L3.b(dim)。
       即 `layers::Moe::params()[0..1]` + 逐专家 `expert(e)->params()[0..5]`。
       count 必须等于 2 + 6*E。 */
    struct HostParams
    {
        const float *const *tensors = nullptr;
        std::size_t count = 0;
    };
    struct HostGrads
    {
        float *const *tensors = nullptr;
        std::size_t count = 0;
    };

    DeviceMoe();
    ~DeviceMoe();
    DeviceMoe(DeviceMoe &&other) noexcept;
    DeviceMoe &operator=(DeviceMoe &&other) noexcept;
    DeviceMoe(const DeviceMoe &) = delete;
    DeviceMoe &operator=(const DeviceMoe &) = delete;

    bool available() const;
    bool build(const Spec &spec);
    bool built() const;
    bool setParams(const HostParams &p);
    bool downloadWeights(const HostParams &p);   /* 回读设备侧的权重（训练步后核算） */
    bool downloadGrads(const HostGrads &g);

    /* x (dim)；out (dim)。门控与选中专家 **覆盖** 上一次的前向缓存。 */
    bool forward(const float *x, float *out);
    /* dY (dim) → dX (dim)。dX **覆盖**；权重梯度默认**覆盖**（accumulate=true 时 +=）。 */
    bool backward(const float *dY, float *dX, bool accumulate = false);
    /* 设备常驻入口：x/out/dY/dX 都是调用方的 (1,dim) GpuAct，无主机往返。 */
    bool forwardTo(const GpuAct &x, GpuAct &out);
    bool backwardTo(const GpuAct &dY, GpuAct &dX, bool accumulate = false);

    /* ---- 负载均衡（与 CPU 同口径）----
       `updateLossFreeBias`：b_i += rate·sign(meanLoad − load_i)，**纯控制回路、无梯度**，
       而且 b_i 只进 top-k 的**选择**比较、不进输出加权。
       `addAuxGradient`：L_aux = coef·E·Σ f_i·P_i 的梯度只进门控（Wg/bg）。
       ⚠ 顺序：必须先 `backward()`（Wg 梯度是覆盖语义）再 `addAuxGradient()`。 */
    bool setLossFreeBias(bool on, float rate);
    bool lossFreeBiasEnabled() const;
    bool resetLossFreeBias();
    bool updateLossFreeBias();
    bool addAuxGradient(float coef);
    bool resetBatchStats();
    long long batchForwardCount() const;

    /* ---- 诊断读数（规则 4 的闸门要用最坏点两侧的值，这些是"设备侧算到了什么"）---- */
    bool downloadGate(float *out) const;                    /* 最近一次的门控概率 (E,) */
    bool downloadSelected(float *idxOut, float *valOut) const;   /* (topK) 下标 / 门控值 */
    bool downloadExpertOut(std::size_t e, float *out) const;      /* 专家 e 的输出 (dim,) */
    const std::vector<float> &lossFreeBias() const;
    /* 参数个数（= layers::Moe 同配置的 paramCount 分项和，用来自检） */
    std::size_t paramCount() const;
    std::size_t dim() const;
    std::size_t experts() const;
    std::size_t topK() const;
    const char *last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_MOE_HPP
