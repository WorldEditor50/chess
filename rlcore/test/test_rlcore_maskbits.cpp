/*
 * ============================================================================
 *  test_rlcore_maskbits.cpp - P-A2: 动作合法掩码位图
 * ============================================================================
 *
 *  闸门:
 *    1. **与 chess 现实现逐位相同**: 128 位下把 `SACAZAgent::maskToBits` /
 *       `bitsToMask` 的循环原样抄进参考实现, 比较 words（memcmp）与还原出的掩码;
 *    2. 8100 位 (对齐动作空间): 127 个字, count / indices 与"直接扫描 float 掩码"
 *       的结果一致, 往返 (fromMask -> toMask) 逐位还原;
 *    3. 跨字边界: bit 63 / bit 64 各测一次;
 *    4. 非 64 倍数的位数 (100 / 130): 覆盖位之外的字位必须恒 0 (否则 count 与
 *       indices 会报出越界动作 —— 这是位图最典型的静默错);
 *    5. bits = 0 的空掩码: count = 0, indices 空;
 *    6. 错误路径: 长度不符 / 越界索引 / 非连续张量, 都要响亮失败。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "data/tensor.h"
#include "facilities/mask_bits.h"

using RL::Tensor;
using RL::facilities::MaskBits;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                       \
    } while (0)

#define CHECK_THROWS(expr, ExT)                                                 \
    do {                                                                        \
        bool thrown = false;                                                    \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const ExT &) {                                                 \
            thrown = true;                                                      \
        } catch (...) {                                                         \
        }                                                                       \
        if (thrown) {                                                           \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            std::printf("  [FAIL] %s:%d  expect throw %s\n", __FILE__, __LINE__, #ExT); \
        }                                                                       \
    } while (0)

/* ---------------------------------------------------------------- 参考实现
 * 逐字抄自 chinesechess/src/sacazagent.cpp :: maskToBits / bitsToMask
 * (原实现只有 128 位、2 个 uint64; 这里保持同样的位序与小端约定) */
namespace ref {

void maskToBits(const float *mask, int n, std::uint64_t bits[2])
{
    bits[0] = 0;
    bits[1] = 0;
    for (int i = 0; i < n; i++) {
        if (mask[i] > 0.5f) {
            bits[(i < 64) ? 0 : 1] |= (std::uint64_t(1) << (i & 63));
        }
    }
}

void bitsToMask(const std::uint64_t bits[2], float *mask, int n)
{
    for (int i = 0; i < n; i++) { mask[i] = 0.0f; }
    for (int i = 0; i < n; i++) {
        const std::uint64_t bit = (bits[(i < 64) ? 0 : 1] >> (i & 63)) & 1ULL;
        mask[i] = bit ? 1.0f : 0.0f;
    }
}

}  // namespace ref

static unsigned g_lcg = 20261206u;
static float nextRand(float lo, float hi)
{
    g_lcg = g_lcg * 1664525u + 1013904223u;
    const float u = (float)((g_lcg >> 8) & 0xFFFFFF) / 16777216.0f;
    return lo + (hi - lo) * u;
}

/* ------------------------------------------- 1) 128 位: 与 chess 逐位相同 */
static void testChess128()
{
    std::printf("[1] 128 位: 与 chess maskToBits/bitsToMask 逐位相同\n");
    const int n = 128;
    std::vector<float> mask((std::size_t)n);
    std::uint64_t refBits[2] = {0, 0};
    for (int i = 0; i < n; ++i) { mask[(std::size_t)i] = (nextRand(0.0f, 1.0f) > 0.45f) ? 1.0f : 0.0f; }
    ref::maskToBits(mask.data(), n, refBits);

    MaskBits mb(n);
    mb.fromMask(mask.data(), n);
    const bool wordsSame = mb.wordCount() == 2 &&
                           std::memcmp(mb.words(), refBits, 2 * sizeof(std::uint64_t)) == 0;

    std::vector<float> back((std::size_t)n, -1.0f), refBack((std::size_t)n, -1.0f);
    mb.toMask(back.data(), n);
    ref::bitsToMask(refBits, refBack.data(), n);
    const bool maskSame = std::memcmp(back.data(), refBack.data(), n * sizeof(float)) == 0;
    /* 往返: 原掩码 -> 位图 -> 掩码 必须与 chess 的往返一致 */
    const bool roundTrip = std::memcmp(back.data(), mask.data(), n * sizeof(float)) == 0;

    int directCount = 0;
    for (int i = 0; i < n; ++i) { if (mask[(std::size_t)i] > 0.5f) { ++directCount; } }
    std::printf("  字数=%d words 逐位相同=%s 掩码相同=%s 往返相同=%s count=%d(直接扫描 %d)\n",
                mb.wordCount(), wordsSame ? "是" : "否", maskSame ? "是" : "否",
                roundTrip ? "是" : "否", mb.count(), directCount);
    CHECK(wordsSame);
    CHECK(maskSame);
    CHECK(roundTrip);
    CHECK(mb.count() == directCount);
}

/* ------------------------------------------------- 2) 8100 位: 127 个字 */
static void testAligned8100()
{
    std::printf("[2] 8100 位 (对齐动作空间): count / indices / 往返\n");
    const int n = 8100;
    std::vector<float> mask((std::size_t)n);
    for (int i = 0; i < n; ++i) { mask[(std::size_t)i] = (nextRand(0.0f, 1.0f) > 0.86f) ? 1.0f : 0.0f; }

    MaskBits mb(n);
    mb.fromMask(mask.data(), n);
    std::vector<int> idx;
    mb.indices(idx);
    std::vector<int> direct;
    for (int i = 0; i < n; ++i) { if (mask[(std::size_t)i] > 0.5f) { direct.push_back(i); } }

    std::vector<float> back((std::size_t)n, -1.0f);
    mb.toMask(back.data(), n);
    const bool roundTrip = std::memcmp(back.data(), mask.data(), n * sizeof(float)) == 0;
    const bool idxSame = (idx == direct);

    /* 覆盖位之外的字位必须恒 0: 8100 的最后字里有 8100-8064=36 位有效, 其余必须 0 */
    const std::uint64_t lastWord = mb.words()[mb.wordCount() - 1];
    const int usedInLast = n - 64 * (mb.wordCount() - 1);
    const std::uint64_t expectedTop = (usedInLast == 64) ? ~0ULL : ((std::uint64_t(1) << usedInLast) - 1ULL);

    std::printf("  字数=%d count=%d(直接 %d) indices 相同=%s 往返相同=%s 末字有效位=%d 高位清零=%s\n",
                mb.wordCount(), mb.count(), (int)direct.size(), idxSame ? "是" : "否",
                roundTrip ? "是" : "否", usedInLast,
                ((lastWord & ~expectedTop) == 0ULL) ? "是" : "否");
    CHECK(mb.wordCount() == 127);
    CHECK(mb.count() == (int)direct.size());
    CHECK(idxSame);
    CHECK(roundTrip);
    CHECK((lastWord & ~expectedTop) == 0ULL);
}

/* ------------------------------------------- 3) 跨字边界与单比特语义 */
static void testBoundaries()
{
    std::printf("[3] 跨字边界 (bit 63 / bit 64) 与 set/test\n");
    MaskBits mb(130);
    mb.clear();
    mb.set(63, true);
    mb.set(64, true);
    mb.set(129, true);
    std::vector<int> idx;
    mb.indices(idx);
    const bool ok = idx.size() == 3 && idx[0] == 63 && idx[1] == 64 && idx[2] == 129;
    mb.set(64, false);
    const bool cleared = !mb.test(64) && mb.test(63) && mb.count() == 2;
    std::printf("  bit63/64/129 置位 -> count=%d indices 顺序=%s; 清 bit64 后 count=%d\n",
                mb.count(), ok ? "正确" : "错误", mb.count());
    CHECK(ok);
    CHECK(cleared);
    CHECK(mb.wordCount() == 3);      /* ceil(130/64) = 3 */

    /* 非 64 倍数 (100 位): 第 1 个字的高 36 位必须始终为 0 */
    MaskBits mb100(100);
    std::vector<float> ones((std::size_t)100, 1.0f);
    mb100.fromMask(ones.data(), 100);
    const std::uint64_t w1 = mb100.words()[1];
    const std::uint64_t expectW1 = (std::uint64_t(1) << 36) - 1ULL;
    std::printf("  100 位全置: count=%d 第 1 字=%016llx (期望低 36 位全 1)\n", mb100.count(),
                (unsigned long long)w1);
    CHECK(mb100.count() == 100);
    CHECK(w1 == expectW1);
}

/* ------------------------------------------------------------- 4) 空掩码 */
static void testEmpty()
{
    std::printf("[4] bits=0 的空掩码\n");
    MaskBits mb(0);
    std::vector<int> idx;
    mb.indices(idx);
    std::printf("  字数=%d count=%d indices=%d\n", mb.wordCount(), mb.count(), (int)idx.size());
    CHECK(mb.wordCount() == 0);
    CHECK(mb.count() == 0);
    CHECK(idx.empty());
    CHECK(mb.words() == nullptr);
}

/* ------------------------------------------------------------- 5) 错误路径 */
static void testErrors()
{
    std::printf("[5] 错误路径\n");
    MaskBits mb(64);
    std::vector<float> tooShort((std::size_t)32, 1.0f);
    CHECK_THROWS(mb.fromMask(tooShort.data(), 32), std::invalid_argument);
    CHECK_THROWS(mb.toMask(tooShort.data(), 32), std::invalid_argument);
    CHECK_THROWS(mb.fromMask((const float *)nullptr, 64), std::invalid_argument);
    CHECK_THROWS(mb.test(64), std::out_of_range);
    CHECK_THROWS(mb.set(-1, true), std::out_of_range);
    CHECK_THROWS(MaskBits(-5), std::invalid_argument);

    Tensor t{8, 8};                      /* 64 个元素, 但转置视图不连续 */
    Tensor tv = t.transpose(0, 1);
    CHECK_THROWS(mb.fromMask(tv), std::invalid_argument);
}

int main()
{
    std::printf("==== RL::facilities::MaskBits (P-A2) ====\n");
    testChess128();
    testAligned8100();
    testBoundaries();
    testEmpty();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
