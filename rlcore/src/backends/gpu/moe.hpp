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
           或 z = Wg2·tanh(Wg1·x + bg1) + bg2 (MLP 门控, GateStructure::Mlp)
      gate = softmax(z) 或 logistic(z)       (GateActivation::Softmax / Logistic)
      S    = top-k(gate + lossFreeBias)     (严格 `>` ⇒ 并列取小下标)
      o    = Σ_{i∈S} gate_i·expert_i(x)     (加权用 gate，**不含** loss-free 偏置)
      dG_i = <dY, expert_i(x)>              (只对 i∈S)
      dz   = Jᵀ_act(gate)·dG                (softmax: gate⊙(dG−<gate,dG>);
                                              logistic: dG⊙σ(1−σ))
      dX   = (门控路径 Wgᵀ·dz / Wg1ᵀ·dHPre) + Σ_{i∈S} g_i·(expert_i 的反向)
      gWg += dz⊗x ;  gbg += dz              (MLP: gWg2 += dz⊗h_act, gWg1 += dHPre⊗x)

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

    ⚠ 三条口径差异（都是「与 CPU 数值等价、累加顺序不同」或「已知边界」，不是 bug）:
      1. 梯度是**覆盖**语义（`gemm_batch_t_acc` 的默认），CPU 是跨调用累加 ——
         多次 backward 要累加时显式传 `accumulate=true`；
      2. topK ≥ E 时 CPU 按**下标升序**遍历全部专家，这里是按门控降序（集合相同，
         Σ gate_i·expert_i 的浮点累加顺序不同，差值在 1e-7 量级）；
      3. 门控的 logistic 激活与 MLP 结构的**元素级部分在主机上算**（E 或 gateHidden 个
         数，极小）：logistic 的 σ(z) 与雅可比 dG⊙σ(1−σ) 在主机按 `linalg::logisticF`
         的同一分段公式求值，再上传/回读 E 个数；软门控的 softmax 仍在设备核内。
         这一层本来就是"设备侧参照实现 + 小形状必然更慢"（见下面性能说明），
         为了 E≤16 个元素的往返去新增内核不划算，且主机侧公式与 CPU 逐位同源。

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
        /* 门控变体（B5）。取值为 `layers::GateActivation` / `layers::GateStructure`
           的**同一序号**（0=Softmax/Linear, 1=Logistic/Mlp）—— backends 不依赖 layers
           头文件，所以这里用 int 而不是那两个枚举，序号契约写在测试里。 */
        int gateActivation = 0;         /* 0=Softmax 1=Logistic */
        int gateStructure = 0;          /* 0=Linear  1=Mlp     */
        std::size_t gateHidden = 0;     /* MLP 门控的隐层宽（gateStructure=1 时必须 >0） */
    };

    /* 参数/梯度的**扁平指针表**，顺序 = [0] Wg(E,dim) [1] bg(E)
       （MLP 门控时紧跟 [2] Wg1(H,dim) [3] bg1(H) [4] Wg2(E,H) [5] bg2(E) —— 与
        `layers::Moe::params()` 在 enableMlpGate 之后的顺序**完全一致**；
        线性门控时这两组权重在 CPU 侧同样存在但**不被使用**，梯度恒 0，这里也一样）
       然后每个专家 6 项：L1.W(hidden,dim) L1.b(hidden) L2.W(hidden,hidden) L2.b(hidden)
       L3.W(dim,hidden) L3.b(dim)。
       count 必须等于 (gateStructure==Mlp ? 6 : 2) + 6*E。 */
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
    /* MLP 门控的隐层激活 tanh(Wg1·x+bg1)（gateHidden 个；线性门控时返回 false） */
    bool downloadGateHidden(float *out) const;
    const std::vector<float> &lossFreeBias() const;
    /* 参数个数（= layers::Moe 同配置的 paramCount 分项和，用来自检） */
    std::size_t paramCount() const;
    std::size_t dim() const;
    std::size_t experts() const;
    std::size_t topK() const;
    int gateActivation() const;   /* 0=Softmax 1=Logistic */
    int gateStructure() const;    /* 0=Linear  1=Mlp      */
    std::size_t gateHidden() const;
    const char *last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_MOE_HPP
