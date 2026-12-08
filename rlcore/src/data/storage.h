/*
 * ============================================================================
 *  rlcore/data/storage.h - 物理缓冲 + 引用计数 + 版本号
 * ============================================================================
 *
 *  设计 (见 rlcore/docs/tensor_design_2026_12.md §4.1, 参考 simple-tensor 的
 *  `tensor/storage.h`):
 *    * `Block` = 一次对齐分配 + 元信息 (设备/元素格式/字节数) + `version`;
 *    * `Storage` = `shared_ptr<Block>` + **元素偏移** —— 视图只改 shape/stride/offset,
 *      物理缓冲靠引用计数活着 (simple-tensor 的 `Storage::dptr_` 思路);
 *    * `version` 每次原地改写自增: 用来发现"视图还活着时基址被改写"这类别名 bug
 *      (simple-tensor 在 autograd 里正是靠它做写后校验)。
 *
 *  对齐: 32 字节 (与 chinesechess 的 AlignAllocator32 一致, AVX2 一次 256-bit 载入
 *  要求 32B 对齐)。GPU 缓冲在 T3 落地; 这里先把 `Device` 记在 Block 上。
 */
#ifndef RLCORE_DATA_STORAGE_H
#define RLCORE_DATA_STORAGE_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _MSC_VER
#include <malloc.h>   /* _aligned_malloc / _aligned_free */
#endif

#include "data/shape.h"
#include "data_copy/device_buffer.h"

namespace rlcore {

enum class Device : std::uint8_t { CPU = 0, GPU = 1 };

/* F32 是唯一的"真类型"; F16 / Q8_0 只是**存储/内核格式** (packed 权重),
   不做成模板维度 (见设计文档 D1) */
enum class DType : std::uint8_t { F32 = 0, F16 = 1, Q8_0 = 2 };

constexpr std::size_t kAlignBytes = 32;

inline std::size_t dtypeBytes(DType dt) noexcept
{
    switch (dt) {
    case DType::F32:  return 4;
    case DType::F16:  return 2;
    case DType::Q8_0: return 1;   /* 打包格式, 按"每元素 1 字节"粗算, 精确布局由内核负责 */
    }
    return 4;
}

inline void *alignedAlloc(std::size_t bytes)
{
    const std::size_t n = (bytes != 0) ? bytes : 1;
#ifdef _MSC_VER
    void *p = _aligned_malloc(n, kAlignBytes);
#else
    /* C++17: aligned_alloc 要求 size 是 alignment 的整数倍 */
    const std::size_t rounded = ((n + kAlignBytes - 1) / kAlignBytes) * kAlignBytes;
    void *p = std::aligned_alloc(kAlignBytes, rounded);
#endif
    if (p == nullptr) {
        std::fprintf(stderr, "[rlcore] alignedAlloc 失败: %zu 字节 (对齐 %zu)\n", n, kAlignBytes);
        std::abort();
    }
    return p;
}

inline void alignedFree(void *p) noexcept
{
    if (p == nullptr) { return; }
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

/* 物理缓冲: 一次对齐分配 + 元信息。引用计数由 Storage 的 shared_ptr 持有。
   CPU 时 data 指向主机缓冲; GPU 时 data==nullptr, handle 是设备缓冲句柄 (T3)。 */
struct Block {
    void *data = nullptr;
    void *handle = nullptr;      /* GPU 设备缓冲句柄 (data_copy::allocDevice 的返回值) */
    std::int64_t bytes = 0;
    Device device = Device::CPU;
    DType dtype = DType::F32;
    std::uint32_t version = 0;
    bool owns = true;   /* false = 别名外部缓冲 (Tensor::fromHost), 析构时不释放 */

    Block() noexcept = default;
    Block(const Block &) = delete;
    Block &operator=(const Block &) = delete;

    ~Block()
    {
        if (handle != nullptr) {
            data_copy::releaseDevice(handle);      /* GPU 缓冲 */
        } else if (owns) {
            alignedFree(data);
        }
    }

    static std::shared_ptr<Block> allocate(std::int64_t elements, DType dt, Device dev)
    {
        if (elements < 0) {
            throw std::invalid_argument("rlcore::Block::allocate: 元素数为负");
        }
        auto b = std::make_shared<Block>();
        b->bytes = elements * (std::int64_t)dtypeBytes(dt);
        b->device = dev;
        b->dtype = dt;
        b->data = alignedAlloc((std::size_t)b->bytes);
        return b;
    }
};

/* 逻辑缓冲: 共享 Block + 元素偏移 (视图的起点) */
class Storage
{
public:
    Storage() noexcept = default;

    static Storage allocate(std::int64_t elements, DType dt = DType::F32, Device dev = Device::CPU)
    {
        Storage s;
        if (dev == Device::GPU) {
            auto b = std::make_shared<Block>();
            b->bytes = elements * (std::int64_t)dtypeBytes(dt);
            b->device = Device::GPU;
            b->dtype = dt;
            b->handle = data_copy::allocDevice((std::size_t)(b->bytes > 0 ? b->bytes : 1));
            if (b->handle == nullptr) {
                throw std::runtime_error(std::string("rlcore::Storage: 设备缓冲分配失败 — ") +
                                         (data_copy::lastError() != nullptr
                                              ? data_copy::lastError()
                                              : "unknown"));
            }
            s.m_block = std::move(b);
            return s;
        }
        s.m_block = Block::allocate(elements, dt, dev);
        return s;
    }

    Storage(std::shared_ptr<Block> block, std::int64_t offset) noexcept
        : m_block(std::move(block)), m_offset(offset)
    {
    }

    bool valid() const noexcept { return m_block != nullptr; }
    const Block *block() const noexcept { return m_block.get(); }
    Block *block() noexcept { return m_block.get(); }
    std::int64_t offset() const noexcept { return m_offset; }
    std::int64_t bytes() const noexcept { return m_block ? m_block->bytes : 0; }

    /* 视图起点 (按元素类型寻址; T1/T3 只有 F32 与 CPU 可寻址) */
    float *f32()
    {
        if (!m_block || m_block->device != Device::CPU) {
            throw std::runtime_error("rlcore::Storage: 设备缓冲不可在主机侧寻址 (T3)");
        }
        return reinterpret_cast<float *>(static_cast<char *>(m_block->data)) + m_offset;
    }
    const float *f32() const
    {
        if (!m_block || m_block->device != Device::CPU) {
            throw std::runtime_error("rlcore::Storage: 设备缓冲不可在主机侧寻址 (T3)");
        }
        return reinterpret_cast<const float *>(static_cast<const char *>(m_block->data)) + m_offset;
    }

    /* 别名判定: 同一个 Block 就是共享物理缓冲 */
    bool sharesWith(const Storage &o) const noexcept { return m_block == o.m_block; }

    /* 原地改写: 版本号自增 (别名保护) */
    void bumpVersion() noexcept
    {
        if (m_block) { ++m_block->version; }
    }
    std::uint32_t version() const noexcept { return m_block ? m_block->version : 0u; }

private:
    std::shared_ptr<Block> m_block;
    std::int64_t m_offset = 0;
};

} // namespace rlcore

#endif /* RLCORE_DATA_STORAGE_H */
