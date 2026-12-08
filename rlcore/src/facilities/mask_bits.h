/*
 * ============================================================================
 *  rlcore/facilities/mask_bits.h - 动作合法掩码的位图 (P-A2)
 * ============================================================================
 *
 *  为什么要有它: 合法掩码在 chinesechess 里被存成 `float[ACTION_DIM]` (128 或 8100),
 *  一个回放条目就多占 32 KB; 4 个 agent 各自实现了一遍 `maskToBits` / `bitsToMask`
 *  (只有 128 位版本, 2 个 uint64 硬编码), 而 `legalIdx` 的抽取循环散在 27 个文件里。
 *  见 rlcore/docs/agent_component_extraction_2026_12.md 的 C2。
 *
 *  口径 (与 chess 现实现一致, 可逐位对拍):
 *    * `mask[i] > 0.5f` 记 1, 其余记 0 (`fromMask`) —— 与 chess 的 `mask[i] > 0.5f` 一致;
 *    * `toMask` 输出严格 0.0f / 1.0f;
 *    * 位序: 动作索引 i 落在第 `i >> 6` 个 uint64 的第 `i & 63` 位 (小端位序,
 *      与 chess 的 `bits[(i<64)?0:1] |= 1 << (i&63)` 相同);
 *    * 字数是 `(bits + 63) / 64`, **不写死 2** —— 8100 需要 127 个字;
 *    * 未被 `bits` 覆盖的高位恒为 0 (`count` / `indices` 不会越界报出来)。
 *
 *  不含游戏知识: 动作维度由调用方在构造时注入 (规则 9)。
 * ============================================================================
 */
#ifndef RLCORE_FACILITIES_MASK_BITS_H
#define RLCORE_FACILITIES_MASK_BITS_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"

namespace RL {
namespace facilities {

class MaskBits
{
public:
    explicit MaskBits(int bits = 0) { reset(bits); }

    /* 动作维度; 0 表示未初始化 */
    int bits() const noexcept { return m_bits; }
    /* 字 (uint64) 个数 = ceil(bits / 64) */
    int wordCount() const noexcept { return (int)m_words.size(); }

    void reset(int bits)
    {
        if (bits < 0) { throw std::invalid_argument("RL::facilities::MaskBits: bits 不能为负"); }
        m_bits = bits;
        m_words.assign((std::size_t)((bits + 63) / 64), 0ULL);
    }

    void clear() noexcept
    {
        for (std::size_t i = 0; i < m_words.size(); ++i) { m_words[i] = 0ULL; }
    }

    bool test(int a) const
    {
        checkIndex(a, "test");
        return ((m_words[(std::size_t)(a >> 6)] >> (a & 63)) & 1ULL) != 0ULL;
    }

    void set(int a, bool v = true)
    {
        checkIndex(a, "set");
        std::uint64_t &w = m_words[(std::size_t)(a >> 6)];
        const std::uint64_t bit = std::uint64_t(1) << (a & 63);
        if (v) { w |= bit; } else { w &= ~bit; }
    }

    /* 从 float 掩码 (mask[i] > 0.5f 记 1) 填位图; 长度必须等于 bits */
    void fromMask(const float *mask, int n)
    {
        if (mask == nullptr) { throw std::invalid_argument("RL::facilities::MaskBits: mask 为空指针"); }
        if (n != m_bits) {
            throw std::invalid_argument("RL::facilities::MaskBits::fromMask: 掩码长度 " +
                                        std::to_string(n) + " != bits " + std::to_string(m_bits));
        }
        clear();
        for (int i = 0; i < n; ++i) {
            if (mask[i] > 0.5f) {
                m_words[(std::size_t)(i >> 6)] |= (std::uint64_t(1) << (i & 63));
            }
        }
    }

    /* 写回 float 掩码 (严格 0/1); 长度必须等于 bits */
    void toMask(float *mask, int n) const
    {
        if (mask == nullptr) { throw std::invalid_argument("RL::facilities::MaskBits: mask 为空指针"); }
        if (n != m_bits) {
            throw std::invalid_argument("RL::facilities::MaskBits::toMask: 掩码长度 " +
                                        std::to_string(n) + " != bits " + std::to_string(m_bits));
        }
        for (int i = 0; i < n; ++i) {
            mask[i] = test(i) ? 1.0f : 0.0f;
        }
    }

    /* Tensor 重载 (连续、元素数 == bits) */
    void fromMask(const Tensor &mask)
    {
        if (!mask.isContiguous()) {
            throw std::invalid_argument("RL::facilities::MaskBits::fromMask: 掩码张量必须连续");
        }
        fromMask(mask.data(), (int)mask.numel());
    }
    void toMask(Tensor &mask) const
    {
        if (!mask.isContiguous()) {
            throw std::invalid_argument("RL::facilities::MaskBits::toMask: 掩码张量必须连续");
        }
        toMask(mask.data(), (int)mask.numel());
    }

    /* 置位数 (合法动作个数) */
    int count() const noexcept
    {
        int c = 0;
        for (std::size_t i = 0; i < m_words.size(); ++i) {
            std::uint64_t w = m_words[i];
            while (w != 0ULL) { w &= (w - 1ULL); ++c; }
        }
        return c;
    }

    /* 合法动作索引, **升序**追加到 out (先 clear, 免得踩规则 6 的"出参复用放大读数") */
    void indices(std::vector<int> &out) const
    {
        out.clear();
        for (int a = 0; a < m_bits; ++a) {
            if (test(a)) { out.push_back(a); }
        }
    }

    const std::uint64_t *words() const noexcept { return m_words.empty() ? nullptr : m_words.data(); }
    std::uint64_t *words() noexcept { return m_words.empty() ? nullptr : m_words.data(); }

    bool operator==(const MaskBits &o) const noexcept
    {
        return m_bits == o.m_bits && m_words == o.m_words;
    }
    bool operator!=(const MaskBits &o) const noexcept { return !(*this == o); }

private:
    void checkIndex(int a, const char *what) const
    {
        if (a < 0 || a >= m_bits) {
            throw std::out_of_range(std::string("RL::facilities::MaskBits::") + what +
                                    ": 索引 " + std::to_string(a) + " 越界 (bits " +
                                    std::to_string(m_bits) + ")");
        }
    }

    int m_bits = 0;
    std::vector<std::uint64_t> m_words;
};

}  // namespace facilities
}  // namespace RL

#endif  // RLCORE_FACILITIES_MASK_BITS_H
