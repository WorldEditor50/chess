/*
 * ============================================================================
 *  rlcore/data/tensor.cpp - Tensor 实现 (T1: CPU / F32, 视图 + 拷贝语义)
 * ============================================================================
 *
 *  约定:
 *    * 所有"取子张量"的视图操作 O(rank) 完成, 只改 (offset, shape, stride);
 *    * 唯一的拷贝点是 `contiguous()` / `clone()` / `to(CPU)`;
 *    * 索引越界与形状不配一律**抛异常**(响亮失败), 不做静默截断;
 *    * 内部遍历统一用"行主序 odometer"(最后一维最快), 与 chinesechess 的
 *      `posOf` 公式(sizes 后缀积)逐位等价 —— 这是 T1 的验收口径。
 */
#include "data/tensor.h"

#include <cstring>
#include <string>
#include <vector>

namespace rlcore {

void Tensor::init(const Shape &shape, DType dt, Device dev)
{
    if (dt == DType::Q8_0) {
        throw std::invalid_argument("rlcore::Tensor: Q8_0 是打包权重格式, 不作为 Tensor 的元素类型");
    }
    m_shape = shape;
    m_stride = Stride::contiguous(shape);
    m_dtype = dt;
    m_device = dev;
    m_offset = 0;
    /* 即使 numel==0 也分配(至少 1 字节) —— 保证 data() 非空且对齐 */
    m_storage = Storage::allocate(shape.numel(), dt, dev);
}

Tensor Tensor::zeros(const Shape &shape, DType dt, Device dev)
{
    if (dev == Device::GPU) {
        /* 设备上没有"填零"的原语 (T3 只做拷贝); 先在主机填零再上传 */
        return zeros(shape, dt, Device::CPU).to(Device::GPU);
    }
    Tensor t(shape, dt, dev);
    t.fill(0.0f);
    return t;
}

Tensor Tensor::fromHost(float *base, const Shape &shape)
{
    if (base == nullptr) {
        throw std::invalid_argument("rlcore::Tensor::fromHost: base 为空");
    }
    Tensor t;
    auto b = std::make_shared<Block>();
    b->data = base;
    b->bytes = shape.numel() * 4;
    b->dtype = DType::F32;
    b->device = Device::CPU;
    b->owns = false;                     /* 不接管所有权 */
    t.m_storage = Storage(b, 0);
    t.m_offset = 0;
    t.m_shape = shape;
    t.m_stride = Stride::contiguous(shape);
    t.m_dtype = DType::F32;
    t.m_device = Device::CPU;
    return t;
}

/* 内部: 不做边界检查的偏移累加 (调用方已保证 ids 合法) */
static inline std::int64_t uncheckedOffset(const int *ids, const Stride &st, int rank) noexcept
{
    std::int64_t off = 0;
    for (int d = 0; d < rank; ++d) { off += (std::int64_t)ids[d] * st[d]; }
    return off;
}

std::int64_t Tensor::offsetOf(const int *ids, int n) const
{
    if (!valid()) {
        throw std::logic_error("rlcore::Tensor: 空张量不可访问");
    }
    if (n != rank()) {
        throw std::invalid_argument("rlcore::Tensor: 下标个数 " + std::to_string(n) +
                                    " 与秩 " + std::to_string(rank()) + " 不符");
    }
    for (int d = 0; d < n; ++d) {
        if (ids[d] < 0 || ids[d] >= m_shape[d]) {
            throw std::out_of_range("rlcore::Tensor: 下标 " + std::to_string(ids[d]) +
                                    " 越界 (第 " + std::to_string(d) + " 维, 尺寸 " +
                                    std::to_string(m_shape[d]) + ")");
        }
    }
    return uncheckedOffset(ids, m_stride, n);
}

float *Tensor::data()
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor: 空张量没有数据"); }
    if (m_device != Device::CPU) {
        throw std::runtime_error("rlcore::Tensor: GPU 缓冲不可在主机侧直接访问 (T3 才支持)");
    }
    return m_storage.f32() + m_offset;
}

const float *Tensor::data() const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor: 空张量没有数据"); }
    if (m_device != Device::CPU) {
        throw std::runtime_error("rlcore::Tensor: GPU 缓冲不可在主机侧直接访问 (T3 才支持)");
    }
    return m_storage.f32() + m_offset;
}

float *Tensor::flat()
{
    if (!isContiguous()) {
        throw std::logic_error("rlcore::Tensor: flat() 要求连续张量, 先调用 contiguous()");
    }
    return data();
}

const float *Tensor::flat() const
{
    if (!isContiguous()) {
        throw std::logic_error("rlcore::Tensor: flat() 要求连续张量, 先调用 contiguous()");
    }
    return data();
}

Tensor Tensor::view(const Shape &shape) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::view: 空张量"); }
    if (!isContiguous()) {
        throw std::logic_error("rlcore::Tensor::view: 源张量不连续, 先调用 contiguous()");
    }
    if (shape.numel() != numel()) {
        throw std::invalid_argument("rlcore::Tensor::view: 元素数不匹配, 源 " +
                                    std::to_string(numel()) + " 目标 " +
                                    std::to_string(shape.numel()));
    }
    Tensor t;
    t.m_storage = m_storage;
    t.m_offset = m_offset;
    t.m_shape = shape;
    t.m_stride = Stride::contiguous(shape);
    t.m_dtype = m_dtype;
    t.m_device = m_device;
    return t;
}

Tensor Tensor::transpose(int d0, int d1) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::transpose: 空张量"); }
    if (d0 < 0 || d0 >= rank() || d1 < 0 || d1 >= rank()) {
        throw std::out_of_range("rlcore::Tensor::transpose: 维下标越界 (" + std::to_string(d0) +
                                "," + std::to_string(d1) + "), 秩 " + std::to_string(rank()));
    }
    Tensor t = *this;
    std::swap(t.m_shape[d0], t.m_shape[d1]);
    std::swap(t.m_stride[d0], t.m_stride[d1]);
    return t;
}

Tensor Tensor::permute(std::initializer_list<int> dims) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::permute: 空张量"); }
    if ((int)dims.size() != rank()) {
        throw std::invalid_argument("rlcore::Tensor::permute: 维数个数与秩不符");
    }
    bool seen[kMaxRank] = {false};
    int idx[kMaxRank] = {0};
    int i = 0;
    for (int d : dims) {
        if (d < 0 || d >= rank() || seen[d]) {
            throw std::invalid_argument("rlcore::Tensor::permute: " + std::to_string(d) +
                                        " 不是合法排列");
        }
        seen[d] = true;
        idx[i++] = d;
    }
    int shapeBuf[kMaxRank] = {0};
    int stepBuf[kMaxRank] = {0};
    for (int d = 0; d < rank(); ++d) {
        shapeBuf[d] = m_shape[idx[d]];
        stepBuf[d] = m_stride[idx[d]];
    }
    Tensor t;
    t.m_storage = m_storage;
    t.m_offset = m_offset;
    t.m_shape = Shape(std::vector<int>(shapeBuf, shapeBuf + rank()));
    t.m_stride = Stride::manual(stepBuf, rank());
    t.m_dtype = m_dtype;
    t.m_device = m_device;
    return t;
}

Tensor Tensor::slice(int dim, int begin, int end) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::slice: 空张量"); }
    if (dim < 0 || dim >= rank()) {
        throw std::out_of_range("rlcore::Tensor::slice: 维下标越界");
    }
    if (begin < 0 || end > m_shape[dim] || begin > end) {
        throw std::out_of_range("rlcore::Tensor::slice: 区间 [" + std::to_string(begin) + "," +
                                std::to_string(end) + ") 越界 (该维尺寸 " +
                                std::to_string(m_shape[dim]) + ")");
    }
    std::vector<int> v;
    v.reserve((std::size_t)rank());
    for (int d = 0; d < rank(); ++d) {
        v.push_back(d == dim ? (end - begin) : m_shape[d]);
    }
    Tensor t = *this;
    t.m_shape = Shape(v);
    t.m_offset = m_offset + (std::int64_t)begin * m_stride[dim];
    return t;
}

Tensor Tensor::squeeze() const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::squeeze: 空张量"); }
    std::vector<int> v;
    int steps[kMaxRank] = {0};
    int keep = 0;
    for (int d = 0; d < rank(); ++d) {
        if (m_shape[d] != 1) {
            v.push_back(m_shape[d]);
            steps[keep++] = m_stride[d];    /* 保留原步长: 视图语义, 不重算 */
        }
    }
    Tensor t = *this;
    t.m_shape = Shape(v);
    t.m_stride = Stride::manual(steps, keep);
    return t;
}

Tensor Tensor::unsqueeze(int dim) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::unsqueeze: 空张量"); }
    if (dim < 0 || dim > rank()) {
        throw std::out_of_range("rlcore::Tensor::unsqueeze: 维下标越界 " + std::to_string(dim));
    }
    std::vector<int> v;
    int steps[kMaxRank] = {0};
    int si = 0;
    for (int d = 0; d <= rank(); ++d) {
        if (d == dim) {
            v.push_back(1);
            /* 行主序插入: 新维步长 = 该位置后一维的尺寸*步长 (PyTorch 口径); 末位为 1 */
            steps[si++] = (d < rank()) ? (m_stride[d] * m_shape[d]) : 1;
        }
        if (d == rank()) { break; }
        v.push_back(m_shape[d]);
        steps[si++] = m_stride[d];
    }
    Tensor t = *this;
    t.m_shape = Shape(v);
    t.m_stride = Stride::manual(steps, si);
    return t;
}

Tensor Tensor::broadcastTo(const Shape &shape) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::broadcastTo: 空张量"); }
    if (shape.rank() != rank()) {
        throw std::invalid_argument("rlcore::Tensor::broadcastTo: T1 只支持同秩广播");
    }
    int steps[kMaxRank] = {0};
    for (int d = 0; d < rank(); ++d) {
        if (m_shape[d] == shape[d]) {
            steps[d] = m_stride[d];
        } else if (m_shape[d] == 1) {
            steps[d] = 0;                       /* 广播维: stride 0 */
        } else {
            throw std::invalid_argument("rlcore::Tensor::broadcastTo: 第 " + std::to_string(d) +
                                        " 维 " + std::to_string(m_shape[d]) + " -> " +
                                        std::to_string(shape[d]) + " 不可广播");
        }
    }
    Tensor t = *this;
    t.m_shape = shape;
    t.m_stride = Stride::manual(steps, rank());
    return t;
}

Tensor Tensor::contiguous() const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::contiguous: 空张量"); }
    if (m_device != Device::CPU) {
        if (!isContiguous()) {
            throw std::runtime_error(
                "rlcore::Tensor::contiguous: T3 不做设备侧连续化, 先 to(Device::CPU) 再拷回");
        }
        return *this;
    }
    if (isContiguous()) { return *this; }        /* 共享, 零拷贝 */
    Tensor out(m_shape, m_dtype, m_device);
    const int64_t n = numel();
    if (n == 0) { return out; }
    const float *src = data();
    float *dst = out.data();
    int ids[kMaxRank] = {0};
    const int r = rank();
    for (;;) {
        *dst++ = src[uncheckedOffset(ids, m_stride, r)];
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < m_shape[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
    return out;
}

Tensor Tensor::clone() const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::clone: 空张量"); }
    if (m_device != Device::CPU) {
        throw std::runtime_error(
            "rlcore::Tensor::clone: T3 不支持设备侧克隆; 先 to(Device::CPU), clone 之后再 to(GPU)");
    }
    Tensor out(m_shape, m_dtype, m_device);
    const int64_t n = numel();
    if (n == 0) { return out; }
    if (isContiguous()) {
        std::memcpy(out.data(), data(), (std::size_t)(n * (int64_t)4));
        return out;
    }
    const float *src = data();
    float *dst = out.data();
    int ids[kMaxRank] = {0};
    const int r = rank();
    for (;;) {
        *dst++ = src[uncheckedOffset(ids, m_stride, r)];
        int d = r - 1;
        for (; d >= 0; --d) {
            if (++ids[d] < m_shape[d]) { break; }
            ids[d] = 0;
        }
        if (d < 0) { break; }
    }
    return out;
}

void Tensor::fill(float v)
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::fill: 空张量"); }
    if (m_device != Device::CPU) {
        throw std::runtime_error("rlcore::Tensor::fill: T3 不支持设备侧填充 (先 to(CPU) 填好再上传)");
    }
    float *base = data();
    const int64_t n = numel();
    if (isContiguous()) {
        for (int64_t i = 0; i < n; ++i) { base[i] = v; }
    } else {
        int ids[kMaxRank] = {0};
        const int r = rank();
        for (;;) {
            base[uncheckedOffset(ids, m_stride, r)] = v;
            int d = r - 1;
            for (; d >= 0; --d) {
                if (++ids[d] < m_shape[d]) { break; }
                ids[d] = 0;
            }
            if (d < 0) { break; }
        }
    }
    m_storage.bumpVersion();
}

void Tensor::markMutated() { m_storage.bumpVersion(); }

void *Tensor::deviceHandle() const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::deviceHandle: 空张量"); }
    if (m_device != Device::GPU) {
        throw std::logic_error("rlcore::Tensor::deviceHandle: 该张量在主机侧 (device()==CPU)");
    }
    return m_storage.block()->handle;
}

Tensor Tensor::to(Device dev) const
{
    if (!valid()) { throw std::logic_error("rlcore::Tensor::to: 空张量"); }

    if (dev == m_device) {
        /* 同设备: GPU 侧直接共享 (设备张量必须是连续的); CPU 侧保持"拷贝"语义
           —— `to(CPU)` 一直是 clone(): 既有调用点把它当独立副本用 */
        if (dev == Device::GPU) {
            if (!isContiguous()) {
                throw std::runtime_error("rlcore::Tensor::to: 设备张量必须是连续的 (T3)");
            }
            return *this;
        }
        return clone();
    }

    /* ---- 主机 -> 设备: 先保证连续, 再按字节上传 ---- */
    if (dev == Device::GPU) {
        if (!data_copy::available()) {
            throw std::runtime_error(std::string("rlcore::Tensor::to(GPU): 无可用设备 — ") +
                                     (data_copy::lastError() != nullptr ? data_copy::lastError()
                                                                       : "unknown"));
        }
        Tensor src = isContiguous() ? *this : contiguous();
        const std::size_t bytes = (std::size_t)src.numel() * dtypeBytes(src.m_dtype);
        void *handle = data_copy::allocDevice(bytes);
        if (handle == nullptr) {
            throw std::runtime_error(std::string("rlcore::Tensor::to(GPU): 设备缓冲分配失败 — ") +
                                     (data_copy::lastError() != nullptr ? data_copy::lastError()
                                                                       : "unknown"));
        }
        if (!data_copy::uploadDevice(handle, src.data(), bytes)) {
            data_copy::releaseDevice(handle);
            throw std::runtime_error(std::string("rlcore::Tensor::to(GPU): 上传失败 — ") +
                                     (data_copy::lastError() != nullptr ? data_copy::lastError()
                                                                       : "unknown"));
        }
        Tensor t;
        auto b = std::make_shared<Block>();
        b->data = nullptr;
        b->handle = handle;
        b->bytes = (std::int64_t)bytes;
        b->dtype = src.m_dtype;
        b->device = Device::GPU;
        b->owns = true;
        t.m_storage = Storage(b, 0);
        t.m_offset = 0;
        t.m_shape = src.m_shape;
        t.m_stride = src.m_stride;
        t.m_dtype = src.m_dtype;
        t.m_device = Device::GPU;
        return t;
    }

    /* ---- 设备 -> 主机 ---- */
    if (!data_copy::available()) {
        throw std::runtime_error(std::string("rlcore::Tensor::to(CPU): 无可用设备 — ") +
                                 (data_copy::lastError() != nullptr ? data_copy::lastError()
                                                                   : "unknown"));
    }
    if (!isContiguous()) {
        throw std::runtime_error(
            "rlcore::Tensor::to(CPU): T3 只回读连续的设备张量 (先别取不连续视图)");
    }
    Tensor out(m_shape, m_dtype, Device::CPU);
    const std::size_t bytes = (std::size_t)numel() * dtypeBytes(m_dtype);
    if (!data_copy::downloadDevice(m_storage.block()->handle, out.data(), bytes)) {
        throw std::runtime_error(std::string("rlcore::Tensor::to(CPU): 回读失败 — ") +
                                 (data_copy::lastError() != nullptr ? data_copy::lastError()
                                                                   : "unknown"));
    }
    return out;
}

} // namespace rlcore
