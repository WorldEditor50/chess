/*
 * ============================================================================
 *  rlcore/backends/gpu/encoder.hpp - 设备侧完整 Transformer 编码器（台账 B4）
 * ============================================================================
 *
 *  组装关系（与 CPU 侧 `layers::TransformerEncoder` 逐项对齐，自上而下就是一次 forward）:
 *
 *      x (T,D) ──+ pos (T,D, 可关) ──> [ layers × DeviceTransformer ] ──> (收尾 LayerNorm)
 *
 *  * **没有新内核**：位置嵌入是 `vec_add`，收尾 LN 用 A1 的
 *    `layernorm_forward_dev` / `layernorm_backward_dev`（γ/β 常驻设备），
 *    每一层就是既有的 `gpu::DeviceTransformer`（已与 CPU 侧 45 项对拍通过）。
 *  * 单个 `DeviceTransformer` 是**一块**（LN1→MHA→残差→LN2→FFN→残差）；
 *    本类只负责"位置嵌入 + N 层堆叠 + 收尾 LN"，因此参数编排是它唯一的职责。
 *
 *  参数顺序（与 CPU `TransformerEncoder::params()` 完全一致）:
 *      [pos (T,D)] + 每层 13 个（ln1γ、ln1β、Wq、Wk、Wv、Wo、bo、W↑、b↑、W↓、b↓、ln2γ、ln2β）
 *      + [收尾 γ、收尾 β]
 *    对拍时**必须**用同一份扁平表喂两边，否则会拿错张量（D2''④ 就是这一类）。
 *
 *  纪律（A1 同款）：所有小向量（位置嵌入、收尾 γ/β）只在 `setParams` 之后上传一次；
 *  `vectorSyncCount()` 给出上传次数，闸门用它断言"训练步不重传"。
 *
 *  限量（评估文档 §4 已写明）:
 *    * 只覆盖**稠密同构**编码器；"每层 FFN 换成 TokenMoE"的变体未接（积木已有）；
 *    * `trainStepDevice` 只更新每层的 6 个权重矩阵 + 收尾向量，位置嵌入不参与优化
 *      （只暴露 `downloadPosGrad`）；这与 `DeviceTransformer` 现有边界一致。
 * ============================================================================
 */
#ifndef RLCORE_BACKENDS_GPU_ENCODER_HPP
#define RLCORE_BACKENDS_GPU_ENCODER_HPP

#include <cstddef>
#include <memory>

#include "backends/gpu/backend.hpp"
#include "backends/gpu/transformer.hpp"

namespace RL {
namespace gpu {

class DeviceEncoder
{
public:
    struct Spec
    {
        std::size_t dim = 0;
        std::size_t heads = 0;
        std::size_t ffnHidden = 0;
        std::size_t seqLen = 0;
        std::size_t layers = 0;
        float eps = 1e-5f;
        bool causal = false;
        bool usePos = true;
        bool finalNorm = true;
    };

    DeviceEncoder();
    ~DeviceEncoder();
    DeviceEncoder(DeviceEncoder&& other) noexcept;
    DeviceEncoder& operator=(DeviceEncoder&& other) noexcept;

    bool available() const;
    bool build(const Spec& spec);
    bool built() const;
    const char* last_error() const;

    /* 每层 13 个主机指针按 `layers::Transformer::params()` 的顺序给（可为 nullptr = 保持当前值） */
    struct HostParams
    {
        const float* pos = nullptr;            /* (T,D)；usePos 时必给 */
        const float* finalGamma = nullptr;     /* finalNorm 时必给 */
        const float* finalBeta = nullptr;
        std::vector<DeviceTransformer::HostParams> layers;
    };
    bool setParams(const HostParams& hp);

    /* x/out、dOut/dX 都是 (T,D) 的设备缓冲；dX **覆盖**写入 */
    bool forwardTo(const GpuAct& x, GpuAct& out);
    bool backwardTo(const GpuAct& dOut, GpuAct& dX);

    /* 每层 6 个矩阵的 RMSProp 在设备侧更新 + 收尾 γ/β 在主机侧更新（mlp） */
    bool trainStepDevice(const GpuAct& x, const GpuAct& dOut, float lr, float rho, float eps,
                         float decay, bool clip);

    /* 位置嵌入的梯度（残差直通 ⇒ 等于栈出口的 dX），形状 (T,D) */
    bool downloadPosGrad(float* dst) const;
    /* 抽查用：把第 i 层的权重 / 梯度读回主机 */
    bool downloadLayerWeights(std::size_t i, DeviceTransformer::HostParams& hp) const;
    bool downloadLayerGrads(std::size_t i, DeviceTransformer::HostGrads& hg) const;
    /* 收尾 LN 的 γ/β 梯度（各 dim 个 float） */
    bool downloadFinalGrads(float* gg, float* gb) const;

    /* 规则 7：位置嵌入与收尾向量的上传次数 */
    long long vectorSyncCount() const;
    std::size_t layerCount() const;
    std::size_t paramCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RLCORE_BACKENDS_GPU_ENCODER_HPP
