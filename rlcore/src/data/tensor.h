/*
 * ============================================================================
 *  rlcore/data/tensor.h - 带零拷贝视图的多维张量 (T1: CPU / F32)
 * ============================================================================
 *
 *  设计 (见 rlcore/docs/tensor_design_2026_12.md):
 *    * (Storage, offset, Shape, Stride, DType, Device) 六件套, 参考 simple-tensor 的
 *      `TensorImpl`; 视图 = 只改 offset/shape/stride, 物理缓冲靠引用计数共享;
 *    * `stride[d] == 0` 表示该维广播 (由 `broadcastTo` 显式构造);
 *    * **立即求值**: 不采用惰性表达式模板 (默认路径必须逐位不变), 算子在本类之外
 *      (`rlcore/operation/*`), 本类只提供数据与布局;
 *    * `contiguous()` 是**唯一允许拷贝**的路径; 内核入口先判定, 不连续再拷;
 *    * T1 只支持 CPU/F32; GPU 维度在 T3 接入 (`to(GPU)` 现在会响亮失败)。
 *
 *  索引: 32 位 (与 chinesechess 的实测结论一致 —— 提到 64 位会让 operator()
 *  密集的二维循环慢 34%); 元素总数用 int64。
 */
#ifndef RLCORE_DATA_TENSOR_H
#define RLCORE_DATA_TENSOR_H

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <stdexcept>
#include <string>

#include "data/shape.h"
#include "data/storage.h"

namespace RL {

class Tensor
{
public:
    Tensor() noexcept = default;   /* 空张量 (valid()==false) */

    explicit Tensor(const Shape &shape, DType dt = DType::F32, Device dev = Device::CPU)
    {
        init(shape, dt, dev);
    }
    Tensor(std::initializer_list<int> dims, DType dt = DType::F32, Device dev = Device::CPU)
    {
        init(Shape(dims), dt, dev);
    }
    /* 变参整型构造: Tensor(a, b, c) —— 与 initializer_list 版本互补
       (花括号 `Tensor{a,b}` 走上面那个; 圆括号走这里; 只接受整型, 不与 Shape/拷贝冲突) */
    template <typename... Dims,
              typename = std::enable_if_t<
                  (sizeof...(Dims) >= 1) &&
                  (std::is_integral<std::decay_t<Dims>>::value && ...)>>
    explicit Tensor(Dims... dims)
    {
        init(Shape({static_cast<int>(dims)...}), DType::F32, Device::CPU);
    }

    /* 全 0 */
    static Tensor zeros(const Shape &shape, DType dt = DType::F32, Device dev = Device::CPU);
    /* 零拷贝别名外部缓冲 (不接管所有权; 要求行主序连续; 只支持 CPU/F32) */
    static Tensor fromHost(float *base, const Shape &shape);

    /* ---------------- 元信息 ---------------- */
    bool valid() const noexcept { return m_storage.valid(); }
    int rank() const noexcept { return m_shape.rank(); }
    int64_t numel() const noexcept { return valid() ? m_shape.numel() : 0; }
    const Shape &shape() const noexcept { return m_shape; }
    const Stride &stride() const noexcept { return m_stride; }
    DType dtype() const noexcept { return m_dtype; }
    Device device() const noexcept { return m_device; }
    bool isContiguous() const noexcept { return m_stride.isContiguousFor(m_shape); }

    /* ---------------- 视图 (O(1), 共享 Storage) ---------------- */
    Tensor view(const Shape &shape) const;                        /* 要求连续 */
    Tensor reshape(const Shape &shape) const { return view(shape); }
    Tensor transpose(int d0, int d1) const;
    Tensor permute(std::initializer_list<int> dims) const;
    Tensor slice(int dim, int begin, int end) const;
    Tensor squeeze() const;                                       /* 去掉所有尺寸为 1 的维 */
    Tensor unsqueeze(int dim) const;
    Tensor broadcastTo(const Shape &shape) const;                 /* 尺寸 1 的维 -> stride 0 */

    /* ---------------- 拷贝 ---------------- */
    Tensor contiguous() const;    /* 已连续则返回共享视图; 否则按行主序拷一份 */
    Tensor clone() const;         /* 总是拷一份 */

    /* ---------------- 数据访问 ---------------- */
    float *data();                /* 视图起点; 调用方按 stride 走 */
    const float *data() const;
    float *flat();                /* 仅连续; 否则抛 std::logic_error */
    const float *flat() const;

    template <typename... Ids>
    float &at(Ids... ids)
    {
        const int idx[sizeof...(Ids)] = {static_cast<int>(ids)...};
        return data()[offsetOf(idx, (int)sizeof...(Ids))];
    }
    template <typename... Ids>
    float at(Ids... ids) const
    {
        const int idx[sizeof...(Ids)] = {static_cast<int>(ids)...};
        return data()[offsetOf(idx, (int)sizeof...(Ids))];
    }

    float &operator[](int64_t i) { return flat()[i]; }             /* 仅连续 */
    float operator[](int64_t i) const { return flat()[i]; }

    /* ---------------- 写 / 别名保护 ---------------- */
    void fill(float v);            /* 原地填; 自增 Block::version */
    void markMutated();            /* 外部原地写后调用, 自增 version (别名检测用) */
    std::uint32_t version() const noexcept { return m_storage.version(); }
    bool sharesStorageWith(const Tensor &o) const noexcept
    {
        return m_storage.sharesWith(o.m_storage);
    }

    /* ---------------- 设备 (T3 落地) ---------------- */
    Tensor to(Device dev) const;
    /* 设备缓冲句柄 (仅 device()==GPU 时有意义; 类型是 void*, 不暴露 OpenCL 类型) */
    void *deviceHandle() const;

private:
    void init(const Shape &shape, DType dt, Device dev);
    std::int64_t offsetOf(const int *ids, int n) const;

    Storage m_storage;
    std::int64_t m_offset = 0;
    Shape m_shape;
    Stride m_stride;
    DType m_dtype = DType::F32;
    Device m_device = Device::CPU;
};

} // namespace RL

#endif /* RLCORE_DATA_TENSOR_H */
