/*
 * ============================================================================
 *  rlcore/data/shape.h - 形状与步长 (POD 值类型)
 * ============================================================================
 *
 *  设计 (见 rlcore/docs/tensor_design_2026_12.md §4.1 / D10):
 *    * 秩在构造后**不再变化** -> 定长 std::array + rank 即可, 不用小向量:
 *      实测 chinesechess 侧没有任何调用点对形状做增量构造
 *      (`shape.push_back` 唯一一处作用于临时 std::vector<int>),
 *      而现行 SmallShapeVec 内联容量只有 4, 秩 5..8 会退化成堆分配。
 *    * kMaxRank 与移植源的 `RL_SHAPE_MAX` 取同一个值 (8): 超秩**响亮失败**
 *      (`std::invalid_argument`), 与现行 stridesInto() 的策略一致。
 *    * 元素个数用 int64; 下标仍用 32 位 (chinesechess 实测: 提到 64 位会让
 *      operator() 密集的二维循环慢 34%, 见 tensor.hpp 的 2026-10 记录)。
 */
#ifndef RLCORE_DATA_SHAPE_H
#define RLCORE_DATA_SHAPE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rlcore {

/* 秩上限: 与 chinesechess/src/rl/tensor.hpp 的 RL_SHAPE_MAX 一致 */
constexpr int kMaxRank = 8;

class Shape
{
public:
    Shape() noexcept = default;
    Shape(std::initializer_list<int> il) { assign(il.begin(), (int)il.size()); }
    explicit Shape(const std::vector<int> &v) { assign(v.data(), (int)v.size()); }

    int rank() const noexcept { return m_rank; }
    int ndim() const noexcept { return m_rank; }
    bool empty() const noexcept { return m_rank == 0; }

    int operator[](int i) const noexcept { return m_dims[(std::size_t)i]; }
    int &operator[](int i) noexcept { return m_dims[(std::size_t)i]; }
    const int *data() const noexcept { return m_dims.data(); }
    int *data() noexcept { return m_dims.data(); }

    /* 元素总数 (rank 0 = 标量 = 1; 任一维为 0 则为 0) */
    int64_t numel() const noexcept
    {
        int64_t n = 1;
        for (int i = 0; i < m_rank; ++i) { n *= (int64_t)m_dims[(std::size_t)i]; }
        return n;
    }

    /* 行主序 (row-major) 连续步长: 最后一维 1, 其余为后续各维之积 */
    void contiguousStrides(int *out) const noexcept
    {
        int acc = 1;
        for (int i = m_rank - 1; i >= 0; --i) {
            out[i] = acc;
            acc *= m_dims[(std::size_t)i];
        }
    }

    bool operator==(const Shape &o) const noexcept
    {
        if (m_rank != o.m_rank) { return false; }
        for (int i = 0; i < m_rank; ++i) {
            if (m_dims[(std::size_t)i] != o.m_dims[(std::size_t)i]) { return false; }
        }
        return true;
    }
    bool operator!=(const Shape &o) const noexcept { return !(*this == o); }

private:
    void assign(const int *src, int n)
    {
        if (n < 0 || n > kMaxRank) {
            throw std::invalid_argument(
                "rlcore::Shape: 秩 " + std::to_string(n) + " 超过 kMaxRank=" +
                std::to_string(kMaxRank) + " (与 RL_SHAPE_MAX 保持一致; 需要更大的秩请调大它)");
        }
        for (int i = 0; i < n; ++i) { m_dims[(std::size_t)i] = src[i]; }
        m_rank = n;
    }

    std::array<int, (std::size_t)kMaxRank> m_dims{};    /* 只读前 m_rank 个 */
    int m_rank = 0;
};

class Stride
{
public:
    Stride() noexcept = default;
    explicit Stride(const Shape &s) noexcept { *this = contiguous(s); }

    /* 行主序连续步长; 尺寸为 1 的维**不**置 0 —— 广播由 Tensor::broadcastTo 显式构造 */
    static Stride contiguous(const Shape &s) noexcept
    {
        Stride st;
        st.m_rank = s.rank();
        s.contiguousStrides(st.m_steps.data());
        return st;
    }

    /* 直接从数组构造 (视图操作: squeeze/unsqueeze/permute 需要保留"非连续"步长) */
    static Stride manual(const int *steps, int rank) noexcept
    {
        Stride st;
        st.m_rank = rank;
        for (int i = 0; i < rank; ++i) { st.m_steps[(std::size_t)i] = steps[i]; }
        return st;
    }

    int rank() const noexcept { return m_rank; }
    int operator[](int i) const noexcept { return m_steps[(std::size_t)i]; }
    int &operator[](int i) noexcept { return m_steps[(std::size_t)i]; }
    const int *data() const noexcept { return m_steps.data(); }
    bool hasZero() const noexcept
    {
        for (int i = 0; i < m_rank; ++i) {
            if (m_steps[(std::size_t)i] == 0) { return true; }
        }
        return false;
    }

    /* 是否与该形状的行主序连续步长逐项相同。
       ⚠ 秩 1 也**必须**比较步长: 例如 (M,1) 上取列视图得到形状 (M,) 但步长 = K,
       它不是连续张量 (PyTorch 同样返回 False)。只有元素数为 0 时视为连续。 */
    bool isContiguousFor(const Shape &s) const noexcept
    {
        if (m_rank != s.rank()) { return false; }
        if (s.numel() == 0) { return true; }
        int expect[kMaxRank] = {0};
        s.contiguousStrides(expect);
        for (int i = 0; i < m_rank; ++i) {
            if (m_steps[(std::size_t)i] != expect[i]) { return false; }
        }
        return true;
    }

private:
    std::array<int, (std::size_t)kMaxRank> m_steps{};
    int m_rank = 0;
};

inline std::ostream &operator<<(std::ostream &out, const Shape &s)
{
    out << "(";
    for (int i = 0; i < s.rank(); ++i) {
        if (i) { out << ","; }
        out << s[i];
    }
    return out << ")";
}

inline std::ostream &operator<<(std::ostream &out, const Stride &st)
{
    out << "[";
    for (int i = 0; i < st.rank(); ++i) {
        if (i) { out << ","; }
        out << st[i];
    }
    return out << "]";
}

} // namespace rlcore

#endif /* RLCORE_DATA_SHAPE_H */
