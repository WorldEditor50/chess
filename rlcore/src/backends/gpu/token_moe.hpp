#ifndef RL_GPU_TOKEN_MOE_HPP
#define RL_GPU_TOKEN_MOE_HPP
/*
   ============================================================
    [2026-12] 设备侧 Token 级 MoE FFN：与 `layers::TokenMoEFFN` 对齐（B2）
   ============================================================
    CPU 语义（`rlcore/src/layers/token_moe.h`，**每个 token 各自路由**）:

      g_t   = softmax(Wg·h_t + bg)                 (E)
      S_t   = top-k(g_t + lossFreeBias)            (k=1 时就是 argmax)
      y_t   = Σ_{i∈S_t} g_{t,i}·Expert_i(h_t)      (加权用 g，**不含**偏置)
      dG_{t,i} = <dY_t, Expert_i(h_t)>             (只对 i∈S_t)
      dlogits_t = g_t ⊙ (dG_t − <g_t,dG_t>)        (按行 softmax 的雅可比)
      gWg += dlogitsᵀ·x ;  gbg += Σ_t dlogits_t ;  dX = Σ_i g_i·J_iᵀ dY + dlogits·Wg

    专家 = `layers::FeedForward`（up: D→dff + GeLU + down: dff→D，都带偏置）。写序与
    `TokenMoEFFN::params()` 完全一致：[0] Wg(E,D) [1] bg(E)，然后每专家 4 项
    （up.W(dff,D) up.b(dff) down.W(D,dff) down.b(D)）。

    设备分工:
      * **按专家分组做批量 GEMM**（与 CPU 同策略）：路由在设备上（`moe_topk_device` +
        `moe_order` / `moe_slot` / `moe_gather` / `moe_scatter`），每个 (槽, 专家) 只在
        设备上跑一次前向/反向；
      * 只有**每槽 E 个专家样本数**回读主机（用来给子批分配形状），激活不回主机；
      * 偏置/`bg`/loss-free 偏置这类极小向量留在主机（`add_bias` / `col_sum` 的既有口径）；
      * aux 负载损失的统计量（Σ gate、Σ x）用 `col_sum` 在主机累加（E+D 个数），
        `addAuxGradient` 时复用设备侧的 `moe_aux_grad`。

    top-k > 1 的处理：**按槽拆分**。第 k 槽有自己的 idx/order/count/slot 与"未加权的
    专家输出"缓冲，前向 `y = Σ_k val_k ⊙ raw_k`，反向各槽分别 gather(带 val_k 缩放) →
    专家反向 → scatter 累加。于是"一个 token 被 k 个专家各算一次"和"每个专家只被调用
    一次"同时成立，不需要逐 token 调专家。

    ⚠ 三条口径差异（数值等价、顺序不同 / 已知边界）:
      1. 梯度是**覆盖**语义（`gemm_batch_t_acc` 默认），CPU 是跨调用累加 ——
         要累加时显式传 `accumulate=true`；
      2. topK ≥ E 时 CPU 按**下标升序**遍历全部专家，这里仍按门控降序（集合相同）；
      3. 专家内部的激活由 `Spec.activation` 指定（B6）：**Gelu**（默认，融合内核）、
         **Tanh**（设备核）、**Relu**（设备核）三条都实现了，序号与 `layers::ActKind`
         一致；越界序号在 build 时响亮失败。GeLU 反向对**输入**求导、Tanh/Relu 反向对
         **输出**求导 —— 这个差别与 CPU 的 `Layer<Gelu>` 特化一致。
   ============================================================
*/
#include <cstddef>
#include <memory>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

class DeviceTokenMoe
{
public:
    struct Spec
    {
        std::size_t dim = 0;      /* D（token 特征维） */
        std::size_t hidden = 0;   /* dff（每个专家内部隐层） */
        std::size_t experts = 0;  /* E */
        std::size_t topK = 1;     /* k，> E 时按 E */
        std::size_t tokens = 0;   /* 固定的 token 行数 S（= CPU 的 rows） */
        /* B6：专家内部的激活。取值为 `layers::ActKind` 的**同一序号**
           （0=Tanh 1=Relu 2=Gelu，默认 2 与 CPU 的 `TokenMoEFFN` 默认值一致）。
           backends 不依赖 layers 头，所以这里用 int；序号契约写在测试里。 */
        int activation = 2;
    };
    /* 扁平指针表：长度必须为 2 + 4·E（顺序见文件头）。 */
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

    DeviceTokenMoe();
    ~DeviceTokenMoe();
    DeviceTokenMoe(DeviceTokenMoe &&other) noexcept;
    DeviceTokenMoe &operator=(DeviceTokenMoe &&other) noexcept;
    DeviceTokenMoe(const DeviceTokenMoe &) = delete;
    DeviceTokenMoe &operator=(const DeviceTokenMoe &) = delete;

    bool available() const;
    bool build(const Spec &spec);
    bool built() const;
    bool setParams(const HostParams &p);
    bool downloadWeights(const HostParams &p);
    bool downloadGrads(const HostGrads &g);

    /* x/out 都是 (S,D) 行主序；backward 的 dX **覆盖**，权重梯度默认覆盖。 */
    bool forward(const float *x, float *out);
    bool backward(const float *dY, float *dX, bool accumulate = false);
    bool forwardTo(const GpuAct &x, GpuAct &out);
    bool backwardTo(const GpuAct &dY, GpuAct &dX, bool accumulate = false);

    /* 负载均衡（与 CPU 同口径；顺序：先 backward 再 addAuxGradient） */
    bool setLossFreeBias(bool on, float rate);
    bool lossFreeBiasEnabled() const;
    bool resetLossFreeBias();
    bool updateLossFreeBias();
    bool addAuxGradient(float coef);
    bool resetBatchStats();
    long long batchTokenCount() const;

    /* 诊断读数 */
    bool downloadGate(float *out) const;                          /* (S,E) */
    bool downloadSelected(float *idxOut, float *valOut) const;     /* (S,K) */
    bool downloadRaw(std::size_t slot, float *out) const;          /* (S,D) 未加权专家输出 */
    const std::vector<float> &lossFreeBias() const;
    std::size_t paramCount() const;
    std::size_t dim() const;
    std::size_t hidden() const;
    std::size_t experts() const;
    std::size_t topK() const;
    std::size_t tokens() const;
    int activation() const;   /* 0=Tanh 1=Relu 2=Gelu（= layers::ActKind 的序号） */
    const char *last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_TOKEN_MOE_HPP
