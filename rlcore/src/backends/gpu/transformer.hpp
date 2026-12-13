#ifndef RL_GPU_TRANSFORMER_HPP
#define RL_GPU_TRANSFORMER_HPP
/*
   ============================================================
    [2026-12] 设备侧 Transformer：与 `layers::Transformer` 对齐的直通实现
   ============================================================
   和 `backends/gpu/block.hpp` 里的 `DeviceTB` 不同，这里对齐的是**新栈**的
   `layers::Transformer`（token 级注意力），而不是老棋工程的
   "每个样本一条 d_model 向量、按 d_k 做伪注意力" 的几何：

     x (T,D) → LN1 → MHA(q·kᵀ/√d_k → 行 softmax → ·v → 拼接 → ·Wo) → 残差
             → LN2 → FFN(up: D→F, GeLU, down: F→D)              → 残差 → out

   形状口径：一条序列 T 个 token、每个 token D 维（batch 用多实例或自己拼 T）。
   权重顺序与 `layers::Transformer::params()` **完全一致**（attnBias=false 的形态，
   q/k/v 无偏置，o 与 FFN 有偏置）：

     [0] ln1.γ(D)  [1] ln1.β(D)  [2] Wq(D,D)  [3] Wk(D,D)  [4] Wv(D,D)
     [5] Wo(D,D)   [6] o.b(D)    [7] up.W(F,D) [8] up.b(F)
     [9] down.W(D,F) [10] down.b(D) [11] ln2.γ(D) [12] ln2.β(D)

   全部算子都是 `backends/gpu/backend.hpp` 里已经逐块验证过的设备侧内核
   （GEMM 用新增的 `mm_nt/mm_nn/mm_tn`，形状随 T 变、不能走 `GpuMatrix`）。
   权重/梯度常驻设备；LN 的 γ/β 与各 bias 这些**极小向量**仍在主机。
   ============================================================
*/
#include <cstddef>
#include <memory>

#include "backend.hpp"   /* GpuAct / GpuMatrix（设备常驻入口要用） */

namespace RL {
namespace gpu {

class DeviceTransformer
{
public:
    struct Spec
    {
        std::size_t dim = 0;        /* d_model */
        std::size_t heads = 0;      /* 需要 dim % heads == 0 */
        std::size_t ffnHidden = 0;  /* d_ff */
        std::size_t seqLen = 0;     /* T */
        float eps = 1e-5f;          /* LayerNorm 的 eps（rlcore=`1e-5`） */
        bool causal = true;         /* 与 `layers::Transformer` 默认一致 */
    };

    /* 主机侧的参数指针（19 个指针可以留空，留空表示"这一项全是 0"） */
    struct HostParams
    {
        const float *ln1Gamma = nullptr, *ln1Beta = nullptr;
        const float *wq = nullptr, *wk = nullptr, *wv = nullptr;
        const float *wo = nullptr, *bo = nullptr;
        const float *wUp = nullptr, *bUp = nullptr;
        const float *wDown = nullptr, *bDown = nullptr;
        const float *ln2Gamma = nullptr, *ln2Beta = nullptr;
    };

    /* 主机侧的梯度接收缓冲（与 HostParams 一一对应；留空表示"不回读这一项"） */
    struct HostGrads
    {
        float *ln1Gamma = nullptr, *ln1Beta = nullptr;
        float *wq = nullptr, *wk = nullptr, *wv = nullptr;
        float *wo = nullptr, *bo = nullptr;
        float *wUp = nullptr, *bUp = nullptr;
        float *wDown = nullptr, *bDown = nullptr;
        float *ln2Gamma = nullptr, *ln2Beta = nullptr;
    };

    DeviceTransformer();
    ~DeviceTransformer();
    DeviceTransformer(DeviceTransformer &&other) noexcept;
    DeviceTransformer &operator=(DeviceTransformer &&other) noexcept;
    DeviceTransformer(const DeviceTransformer &) = delete;
    DeviceTransformer &operator=(const DeviceTransformer &) = delete;

    bool available() const;
    bool build(const Spec &spec);
    bool built() const;
    bool setParams(const HostParams &p);

    /* x 主机行主序 (T,D)；out 同形状。返回 false 时用 last_error() 看是哪一步。 */
    bool forward(const float *x, float *out);
    /* dOut (T,D) → dX (T,D)（**覆盖**语义，与 `layers::Transformer::backward`
       的累加语义不同，这里显式写出以免误用）；权重梯度**覆盖**写入设备梯度缓冲。 */
    bool backward(const float *dOut, float *dX);
    bool downloadGrads(const HostGrads &g);

    /* ---- 设备常驻入口（P1 训练形态：激活全程留在显存，**没有主机往返**）----
       x / dOut / out / dX 都是调用方的 GpuAct（形状 (T,D)，cols/cols_pad 与本层一致）。
       ⚠ 与 `forward`/`backward` 的差别只有"不 download/upload"，数值路径完全相同。 */
    bool forwardTo(const GpuAct &x, GpuAct &out);
    bool backwardTo(const GpuAct &dOut, GpuAct &dX);

    /* 把设备上的**权重**读回主机（训练步之后核算用；dW 用 downloadGrads）。 */
    bool downloadWeights(HostParams &p);

    /* 一步训练：设备常驻 fwd + bwd → 六个权重在**设备侧**做 RMSProp 更新，全程不碰主机。
       公式与 `rl/optimize.h` 的 RMSProp 同口径（见 backend.hpp::GpuMatrix::rmsprop_update）：
         v = rho·v + (1−rho)·g²;  w −= lr·g/(sqrt(v)+eps)    （decay≠0 时 w 先 ×(1−decay)）
       `clip=true` 时按**逐张量单位范数**先裁剪 g（与 `optim::RmsProp` 的 clipGrad 同口径）。
       v 缓冲常驻设备，冷启动 v0=0。 */
    bool trainStepDevice(const GpuAct &x, const GpuAct &dOut, float lr, float rho, float eps,
                         float decay = 0.0f, bool clip = false);

    /* 参数/梯度个数的自检读数（= layers::Transformer 同配置的 paramCount 分项） */
    std::size_t paramCount() const;
    /* [B4] 只做"六个权重按现有梯度在设备侧更新"，**不**自己跑前向/反向。
       给 `DeviceEncoder` 用：层的输入/输出梯度已由编码器按栈顺序算好，这里只负责更新。 */
    bool updateWeightsDevice(float lr, float rho, float eps, float decay = 0.0f, bool clip = false);
    const char *last_error() const;
    /* [A1] γ/β 与三个 bias 的设备副本上传次数（规则 7：数计数器）。
       纪律：`setParams` 之后的下一次前向各上传一次（7 个向量），同一批里不再上传。 */
    long long vectorSyncCount() const;

private:
    bool forwardCore();    /* 纯设备链（x/dOut 已就位，不 upload/download） */
    bool backwardCore();
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_TRANSFORMER_HPP
