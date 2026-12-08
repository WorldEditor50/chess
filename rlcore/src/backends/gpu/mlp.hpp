#ifndef RL_GPU_MLP_HPP
#define RL_GPU_MLP_HPP
/*
   ============================================================
    [2026-11] 设备侧的"层链调度器"：FC 层链（PPO 的 actor/critic 头就是它）
   ============================================================
   定位：前面每一块（FC/MHA/TanhNorm/MoE/LN/GeLU/softmax）都单独验证过了，
   这一层把它们**串起来**：给一张形状表，就地分配设备缓冲、按前向/反向遍历。
   它只覆盖"FC + 逐元素激活"这一类（PPO 的 `Tanh Linear → Softmax Linear` 头正好是它），
   注意力/MoE/TB 那些层由已验证的块自己拼（见 probe_gpu_tb / probe_gpu_moe）。

   与生产层 `Layer<Fn>` 的口径**逐项对齐**（这是全部等价性的依据）：
     forward : pre = W·x + b;  y = f(pre)
     backward: dPre = f'(·) ⊙ dOut;  dX = Wᵀ·dPre;  gW = dPre·xᵀ;  gB = Σ_s dPre
   其中 f 的导数口径按**生产层的实际实现**取：
     * `Layer<Tanh>` / `Layer<Sigmoid>` —— 通用模板，`Fn::df(o)`（对**输出**）；
     * `Layer<Softmax>` —— 特化类，`Softmax::jacobian_transpose_mul(o, e)`；
     * `Layer<Gelu>` —— **特化类**，缓存 pre-activation，用 `Gelu::df(op)`（对**输入**）。
   ⚠ Sigmoid 也走通用模板（df 对输出），但这里的激活枚举先只支持 Linear/Tanh/Gelu/Softmax——
     Sigmoid 需要再加一个 `rl_sigmoid` 核，等真用到时再加（不用的核不进编译期负担）。
   ============================================================
*/
#include <cstddef>
#include <memory>
#include <vector>

#include "backend.hpp"

namespace rlcore {
namespace gpu {

enum class Act
{
    Linear = 0,
    Tanh = 1,
    Gelu = 2,
    Softmax = 3
};

struct LayerSpec
{
    std::size_t in = 0;
    std::size_t out = 0;
    Act act = Act::Linear;
    bool bias = true;
};

/* 一条设备驻留的 FC 层链：权重/梯度/优化器都在设备上；激活缓冲按批分配一次、反复复用。 */
class DeviceMLP
{
public:
    DeviceMLP();
    ~DeviceMLP();
    DeviceMLP(DeviceMLP&& other) noexcept;
    DeviceMLP& operator=(DeviceMLP&& other) noexcept;
    DeviceMLP(const DeviceMLP&) = delete;
    DeviceMLP& operator=(const DeviceMLP&) = delete;

    /* 建链：层数/形状/激活 + 一批的样本数（激活缓冲按它分配）。权重先置 0。 */
    bool build(const std::vector<LayerSpec>& layers, std::size_t batch);
    /* 上传第 i 层的 W（行主序 out×in）与 b（out 个；bias=false 时传 nullptr）。 */
    bool setWeights(std::size_t i, const float* w, const float* b);

    /* 前向：x 的形状必须是 [batch][inDim()]，y 自动分配成 [batch][outDim()]。 */
    bool forward(const GpuAct& x, GpuAct& y);
    /* 反向：dOut 形状 [batch][outDim()]；dX 形状 [batch][inDim()]（**累加**，调用方先清零）。
       权重梯度留在设备（gW/gB），供 update() 用。 */
    bool backward(const GpuAct& dOut, GpuAct& dX, bool accumulate = false);
    /* 把各层**权重**梯度缓冲清零（配合 accumulate=true） */
    bool zeroTensorGrads();
    /* 设备侧 RMSProp（权重）+ 主机侧 RMSProp（偏置，量很小 —— 如实标注这一点）。 */
    bool update(float lr, float rho, float eps, float v0 = 0.0f, float decay = 0.0f,
                bool clip = false);

    /* 回读（验证/存档用） */
    bool readWeights(std::size_t i, float* w, float* b) const;
    bool readGrads(std::size_t i, float* gw, float* gb) const;
    /* 清掉主机侧的**偏置**梯度累加器（权重梯度在设备缓冲里，`gemm_batch_t_acc` 是覆盖语义）。
       语义对齐生产层的 `g.zero()`：一次 backward 批 = 一条独立梯度。 */
    bool zeroGrads();

    std::size_t size() const;
    std::size_t inDim() const;
    std::size_t outDim() const;
    std::size_t batch() const;
    /** 第 i 层的输出（前向缓存；[batch][spec.out]），backward 之后仍然有效。 */
    const GpuAct& activation(std::size_t i) const;
    /** 第 i 层的 pre-activation（W·x + b；Gelu 反向与诊断都要它）。 */
    const GpuAct& preActivation(std::size_t i) const;
    const char* last_error() const;

private:
    struct State;
    std::unique_ptr<State> m_state;
};

}  // namespace gpu
}  // namespace rlcore

#endif  // RL_GPU_MLP_HPP
