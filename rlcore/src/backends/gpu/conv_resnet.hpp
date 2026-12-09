#ifndef RL_GPU_CONV_RESNET_HPP
#define RL_GPU_CONV_RESNET_HPP
/*
   ============================================================
    [2026-12] 设备侧卷积残差骨干：与 `layers::ConvResNet` 对齐（B3）
   ============================================================
    CPU 结构（`rlcore/src/layers/conv_resnet.h`，C5）:
        状态 (N, stateDim) → 图像 (N, inCh, H, W)（inC 个输入平面 + 2 个坐标平面
        [+ 游戏侧注入的额外平面]）
      → conv1: Conv2d(inCh→chans, 3×3, pad=1) + Tanh
      → × blocks: out = in + Tanh(Conv2d(chans→chans, 3×3, pad=1))
      → head : Conv2d(chans→inC, 1×1)  线性 → 展平 (N, stateDim)

    写序与 `ConvResNet::params()` 一致：
        [0] conv1.W(chans·inCh·9) [1] conv1.b(chans)
        [2b] 块 b 的 W(chans·chans·9) [2b+1] 块 b 的 b(chans)
        末尾 head.W(inC·chans) head.b(inC)          ⇒ 共 2 + 2·blocks + 2 项

    ⚠ **这条路径不要求性能，实测比 CPU 慢**（这是拿到读数之后的结论，不是设计目标）：
       `backends/gpu/conv.h` 的 G1 轮已经把"im2col 留在主机 + 设备 GEMM"这条路量过了
       —— 单样本 conv1 23→32 3×3 @10×9 的往返就 ~0.028 ms，而 CPU 的 im2col+GEMM 前向
       只要 0.045–0.059 ms；同一批读数见 `docs/conv_simd_gpu_plan_2026_12.md` §3.6 与
       `test_rlcore_conv [F]`（CPU 比 GPU 快 4.5×/1.9×）。所以本类**默认不开**，
       它的价值是"把设备侧 GEMM/Tanh 接在同一套几何上"并与 CPU 逐项对拍：
         * 每个卷积的**矩阵乘**与 **tanh** 走设备内核
           （`GpuMatrix::gemm_batch / gemm_batch_t / gemm_batch_x`、`tanh_forward/backward`）；
         * **im2col / col2im 与布局重排留在主机** —— 后端没有设备版 im2col 内核，
           新增它超出本轮范围（而且按上面的读数也补不回往返损失）；
         * 偏置与其梯度、坐标/额外平面都在主机（极小或静态数据）。
       于是"设备直通 API"的含义是：调用方仍然只给/收 `float*`（或 `GpuAct`），
       层内部的卷积算术在设备上算，主机只做布局搬运。
   ============================================================
*/
#include <cstddef>
#include <memory>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

class DeviceConvResNet
{
public:
    struct Spec
    {
        std::size_t stateDim = 0;   /* = inC · rows · cols */
        std::size_t rows = 0;       /* H */
        std::size_t cols = 0;       /* W */
        std::size_t chans = 32;     /* 卷积通道数 */
        std::size_t blocks = 4;     /* 残差块个数 */
        std::size_t batch = 1;      /* N（固定） */
        bool coordPlanes = true;    /* 追加 2 个坐标平面（行/列 ramp） */
        /* 游戏侧注入的额外平面（长度必须是 rows*cols 的整数倍；空 = 不注入） */
        std::vector<float> extraPlanes;
    };
    /* 扁平指针表：长度必须为 2 + 2·blocks + 2（顺序见文件头）。 */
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

    DeviceConvResNet();
    ~DeviceConvResNet();
    DeviceConvResNet(DeviceConvResNet &&other) noexcept;
    DeviceConvResNet &operator=(DeviceConvResNet &&other) noexcept;
    DeviceConvResNet(const DeviceConvResNet &) = delete;
    DeviceConvResNet &operator=(const DeviceConvResNet &) = delete;

    bool available() const;
    bool build(const Spec &spec);
    bool built() const;
    bool setParams(const HostParams &p);
    bool downloadWeights(const HostParams &p);
    bool downloadGrads(const HostGrads &g);

    /* x (N, stateDim) → out (N, stateDim) */
    bool forward(const float *x, float *out);
    /* dY (N, stateDim) → dX (N, stateDim)；dX **覆盖**，权重梯度**覆盖**写入。 */
    bool backward(const float *dY, float *dX);

    /* 设备侧出入口（调用方只认识 GpuAct 时用）：内部会回读一次做 im2col。 */
    bool forwardTo(const GpuAct &x, GpuAct &out);
    bool backwardTo(const GpuAct &dY, GpuAct &dX);

    std::size_t paramCount() const;
    /* 一次前向的 MAC（与 CPU `ConvResNet::forwardMac` 同口径，用来自检几何） */
    std::size_t forwardMac() const;
    std::size_t stateDim() const;
    std::size_t inputChannels() const;      /* inC */
    std::size_t convInputChannels() const;  /* inCh = inC + 坐标平面 + 额外平面 */
    std::size_t chans() const;
    std::size_t blocks() const;
    std::size_t batch() const;
    /* 诊断：坐标平面 / 额外平面（与 CPU 的 coordPlanes()/extraPlanes() 同语义） */
    const std::vector<float> &coordPlanes() const;
    const std::vector<float> &extraPlanes() const;
    const char *last_error() const;

private:
    /* 状态 → 图像（输入平面 + 坐标平面 + 额外平面） */
    bool fillImage(const float *xHost);
    bool forwardCore();
    bool backwardCore();
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace gpu
}  // namespace RL

#endif  // RL_GPU_CONV_RESNET_HPP
