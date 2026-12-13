#ifndef RL_GPU_BLOCK_HPP
#define RL_GPU_BLOCK_HPP
/*
   ============================================================
    [2026-11] 设备侧的"复合层"：TransformerBlock 专家 + 稀疏 MoE
   ============================================================
   这一层把已经逐块验证过的东西**封装成对象**（而不是 probe 里的一段 inline 代码），
   于是 MoE / actor 头可以像搭积木一样去调用它们：

     DeviceTB   ← 一个 TB 专家：LN1 → MHA(多头) → 残差 → LN2 → FFN(GeLU) → 残差
                  （与生产 `TransformerBlock<H,DFF,true>` 逐项同口径，见 V20）
     DeviceMoE  ← E 个 DeviceTB + 门控（softmax 或 logistic）+ top-1 路由
                  （按专家 gather 成子批，与生产 `SparseMoE` 同口径，见 V19）

   权重/梯度/优化器都在设备上；只有"LN 的 γ/β 与 FFN 的 bias"这类**极小向量**的主人
   仍在主机（每个 d_model / d_ff 个标量），代码里逐处标注。
   ============================================================
*/
#include <cstddef>
#include <memory>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

/* ---- 一个 TB 专家 ---- */
enum class TbTensor
{
    Wq = 0,      /* 每头 (d_k × d_model) */
    Wk = 1,
    Wv = 2,
    Wo = 3,      /* (d_model × d_model) */
    FfnUp = 4,   /* (d_ff × d_model) */
    FfnDown = 5  /* (d_model × d_ff) */
};

enum class TbVector
{
    Gamma1 = 0, Beta1 = 1, Gamma2 = 2, Beta2 = 3,
    FfnUpBias = 4, FfnDownBias = 5
};

class DeviceTB
{
public:
    struct Spec
    {
        std::size_t d_model = 0;
        std::size_t d_ff = 0;
        std::size_t heads = 0;   /* d_model % heads == 0 */
    };

    DeviceTB();
    ~DeviceTB();
    DeviceTB(DeviceTB&& other) noexcept;
    DeviceTB& operator=(DeviceTB&& other) noexcept;
    DeviceTB(const DeviceTB&) = delete;
    DeviceTB& operator=(const DeviceTB&) = delete;

    bool build(const Spec& spec, std::size_t batch);
    bool setTensor(TbTensor t, std::size_t head, const float* w);
    bool setVector(TbVector v, const float* x);
    bool readTensor(TbTensor t, std::size_t head, float* w) const;
    bool readVector(TbVector v, float* x) const;
    bool readGradTensor(TbTensor t, std::size_t head, float* g) const;
    bool readGradVector(TbVector v, float* g) const;

    bool forward(const GpuAct& x, GpuAct& out);
    /* dX 累加；调用方先清零。 */
    /* 反向：dX **累加**；权重梯度默认**覆盖**，`accumulate=true` 时改成 `+=`（多 epoch）。 */
    bool backward(const GpuAct& dOut, GpuAct& dX, bool accumulate = false);
    /* 把本层所有专家的**权重**梯度缓冲清零（配合 accumulate=true；一步开头调一次）。 */
    bool zeroTensorGrads();
    bool update(float lr, float rho, float eps, float v0 = 0.0f, float decay = 0.0f,
                bool clip = false);
    /* 清掉本批累积的（主机侧）向量梯度 —— 与生产层 `g.zero()` 同义。 */
    bool zeroVectorGrads();

    std::size_t dModel() const;
    std::size_t dFf() const;
    std::size_t heads() const;
    std::size_t batch() const;
    const char* last_error() const;
    /* [A1] γ/β 与 FFN bias 的"设备副本上传次数"（规则 7：数计数器）。
       纪律：`update()` 之后下一次 forward 上传 6 次（每个向量一次），此后同一批
       前向/反向**不再上传** —— 闸门据此断言"没有每步重传"。 */
    long long vectorSyncCount() const;

private:
    struct State;
    std::unique_ptr<State> m_state;
};

/* ---- 稀疏 MoE（top-1，E 个 TB 专家） ---- */
class DeviceMoE
{
public:
    DeviceMoE();
    ~DeviceMoE();
    DeviceMoE(DeviceMoE&& other) noexcept;
    DeviceMoE& operator=(DeviceMoE&& other) noexcept;
    DeviceMoE(const DeviceMoE&) = delete;
    DeviceMoE& operator=(const DeviceMoE&) = delete;

    bool build(std::size_t experts, const DeviceTB::Spec& spec, std::size_t batch);
    /* 门控：wg 是 (E × d_model) 行主序，bg 是 E 个。 */
    bool setGate(const float* wg, const float* bg);
    bool readGate(float* wg, float* bg) const;
    bool readGateGrad(float* wg, float* bg) const;
    DeviceTB& expert(std::size_t i);
    const DeviceTB& expert(std::size_t i) const;

    /* 前向：out = gate[S]·expert_S(x)；把路由与门控概率缓存下来。 */
    bool forward(const GpuAct& x, GpuAct& out);
    /* 反向：dX **累加**；门控梯度与各专家梯度留在设备（专家）／主机（小向量）。
       `accumulate=true` 时权重梯度改用 `+=`（多 epoch 逐批累加；否则是覆盖语义）。 */
    bool backward(const GpuAct& dOut, GpuAct& dX, bool accumulate = false);
    /* 把本层的**权重**梯度缓冲清零（配合 accumulate=true；一步开头调一次）。 */
    bool zeroTensorGrads();
    bool update(float lr, float rho, float eps, float v0 = 0.0f, float decay = 0.0f,
                bool clip = false);
    bool zeroVectorGrads();
    /* **MoE 辅助负载损失**的梯度（Switch Transformer 的 L_aux），与生产
       `SparseMoE::addAuxGradient` 同一口径（线性门控 + Softmax）：
         pBar_i = probSum_i/S、f_i = cnt_i/S、dP_i = coef·E·f_i、
         dz_i = pBar_i·(dP_i − ⟨pBar,dP⟩)、g_wg += dz ⊗ xBar、g_bg += dz。
       用最近一次前向缓存的 gate/idx/counts/xin；必须在 `backward()`（梯度是**覆盖**语义）
       **之后**、`update()` 之前调用。`coef <= 0` 直接返回 true（生产里 coef=0 即"不注入"）。 */
    bool addAuxGradient(float coef);

    std::size_t experts() const;
    std::size_t batch() const;
    /* 最近一次前向的负载统计（每路样本数）与门控概率（[batch][E]）。 */
    const std::vector<float>& loadCounts() const;
    bool downloadGate(float* gateOut) const;   /* [batch][E] 行主序 */
    bool downloadIdx(float* idxOut) const;     /* 每样本被选中的专家下标（float） */
    bool downloadRaw(float* rawOut) const;     /* 诊断：未加权的专家输出（[batch][D]） */
    bool downloadXin(float* out) const;        /* 诊断：MoE 的输入副本（[batch][D]） */
    bool downloadLogitGrad(float* out) const;  /* 诊断：门控 logit 的梯度（[batch][E]） */
    const char* last_error() const;

private:
    struct State;
    std::unique_ptr<State> m_state;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_BLOCK_HPP
