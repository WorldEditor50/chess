/*
 * ============================================================================
 *  test_rlcore_select.cpp - T1: `linalg::maskedArgmaxTo` / `linalg::gatherRowsTo`
 * ============================================================================
 *
 *  这两个算子是 A2（DQN 家族）的最前置依赖: 目标网络求 argmax 动作、掩码受限的
 *  动作选择、以及"按选择结果把值搬出来"。闸门按规则 4 打印**最坏点下标 + 两侧的
 *  值 + 判据 + 比值**；参考实现是**本文件自带的手写标量三循环**（直接吃
 *  `std::vector<float>` + 显式形状/步长，完全不碰 Tensor API、也不碰被测量的算子），
 *  不是"另一个待比较的实现"（规则 5）。
 *
 *    [A] `maskedArgmaxTo` ↔ 手写标量三循环 **逐项相同**（含: 全掩码行 / 只有一列
 *        合法 / 并列最大值 / 整批共用掩码 / 非连续视图）
 *    [B] 并列与 NaN 口径: 严格 `>` ⇒ **并列取最小下标**；NaN 只在成为"首个合法列"
 *        时才胜出（与 `reduce.h::argmax`、`layers::Moe::selectTopK` 同口径）
 *    [C] `gatherRowsTo` 两种读法 ↔ 手写 gather **逐位相同**:
 *        读法 1 = `out` 1 维（每行取一个标量 / torch.gather(dim=1)）；
 *        读法 2 = `out` 与 `src` 同形（取到的元素铺满整行）。连续 / 转置视图都测。
 *    [D] 负下标行口径: **置 0 并继续**、计入 `invalidRows`、返回 false
 *        （与 `maskedArgmaxTo` 的 -1 哨兵直接对接 —— 全掩行走完不炸）
 *    [E] 响亮失败: 空张量 / 维度不符 / 形状不符 / 出参空指针 / 越界读 / 别名
 * ============================================================================
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "linalg/select.h"

using RL::Shape;
using RL::Tensor;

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
            std::printf("  [FAIL] %s:%d  未抛 %s\n", __FILE__, __LINE__, #ExT);  \
        }                                                                       \
    } while (0)

/* ============================================================================
 *  工具
 * ============================================================================ */
static void fillDeterministic(Tensor &t, unsigned seed, float lo, float hi)
{
    float *p = t.flat();
    unsigned s = seed ? seed : 1u;
    for (int64_t i = 0; i < t.numel(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        p[i] = lo + u * (hi - lo);
    }
}

/* 读元素（1 维张量按 c 忽略、用 r 当线性下标） */
static float getAt(const Tensor &t, int r, int c) { return (t.rank() == 1) ? t.at(r) : t.at(r, c); }

/*
 *  整数结果的对拍: 逐行比, 打印**首个不一致的行** + 两侧下标 + 不一致行数。
 *  规则 4: 只报"有多少行不同"不算闸门。
 */
static bool cmpIdx(const char *what, const std::vector<int> &got, const std::vector<int> &ref)
{
    if (got.size() != ref.size()) {
        std::printf("  [FAIL] %s: 长度 %zu vs %zu\n", what, got.size(), ref.size());
        ++g_fail;
        return false;
    }
    int badRows = 0;
    std::size_t firstBad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            if (badRows == 0) { firstBad = i; }
            ++badRows;
        }
    }
    const bool ok = badRows == 0;
    if (ok) {
        std::printf("  [ OK ] %-28s n=%-3zu 全行一致 (最坏点不存在) 判据=0 不一致行=0\n", what,
                    got.size());
    } else {
        std::printf("  [FAIL] %-28s n=%-3zu 首个不一致@行 %zu: 实现=%d 参考=%d 不一致行=%d 判据=0\n",
                    what, got.size(), firstBad, got[firstBad], ref[firstBad], badRows);
    }
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
    return ok;
}

/*
 *  float 结果的逐位对拍: 打印最坏点的 (行,列) + 两侧的值 + |D| + 判据 + 比值。
 *  `cols == 1` 时按 1 维张量读（读法 1 的出参）。
 */
static bool cmpBits(const char *what, const Tensor &got, const std::vector<float> &ref, int rows,
                    int cols)
{
    if (got.numel() != (int64_t)ref.size()) {
        std::printf("  [FAIL] %s: 元素数 %lld vs %zu\n", what, (long long)got.numel(), ref.size());
        ++g_fail;
        return false;
    }
    double worst = -1.0;
    int wr = 0, wc = 0;
    float wg = 0.0f, wref = 0.0f;
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float g = getAt(got, r, c);
            const float e = ref[(std::size_t)r * (std::size_t)cols + (std::size_t)c];
            const double d = std::fabs((double)g - (double)e);
            if (d > 0.0) { ++bad; }
            if (d > worst) {
                worst = d;
                wr = r;
                wc = c;
                wg = g;
                wref = e;
            }
        }
    }
    const bool ok = (bad == 0);
    std::printf("  [%s] %-28s n=%-3lld worst@(%d,%d): 实现=%.9g 参考=%.9g |D|=%.3g 判据=0 比值=%s\n",
                ok ? " OK " : "FAIL", what, (long long)got.numel(), wr, wc, (double)wg, (double)wref,
                ok ? 0.0 : worst, ok ? "0.00" : "inf");
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
    return ok;
}

/*
 *  手写标量参考 #1: 掩码受限的 argmax。
 *  输入是**扁平 std::vector + 显式步长**（不碰 Tensor），严格 `>` 取首个最大。
 */
static std::vector<int> refMaskedArgmax(const std::vector<float> &scores,
                                        const std::vector<float> &mask, int rows, int cols,
                                        int scoreRowStride, int maskRows, int maskRowStride)
{
    std::vector<int> out((std::size_t)rows, -1);
    for (int r = 0; r < rows; ++r) {
        const int mr = (maskRows == 1) ? 0 : r;
        int best = -1;
        float bestV = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float m = mask[(std::size_t)mr * (std::size_t)maskRowStride + (std::size_t)c];
            if (!(m > 0.5f)) { continue; }
            const float v = scores[(std::size_t)r * (std::size_t)scoreRowStride + (std::size_t)c];
            if (best < 0 || v > bestV) {
                bestV = v;
                best = c;
            }
        }
        out[(std::size_t)r] = best;
    }
    return out;
}

/* 张开 (R,C) 张量成 std::vector（供参考通道吃） */
static std::vector<float> flatten(const Tensor &t, int rows, int cols)
{
    std::vector<float> v((std::size_t)rows * (std::size_t)cols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            v[(std::size_t)r * (std::size_t)cols + (std::size_t)c] =
                (t.rank() == 1) ? t.at(c) : t.at(r, c);
        }
    }
    return v;
}

/*
 *  手写标量参考 #2: 逐行 gather（两种读法用同一个参考函数，`outCols` 决定读法 1/2）。
 *  纯双循环 + 显式步长，不碰 Tensor、不碰被测量的算子。
 */
static std::vector<float> refGather(const std::vector<float> &src, const int *idx, int rows,
                                    int cols, int srcRowStride, int srcColStride, int outCols)
{
    std::vector<float> out((std::size_t)rows * (std::size_t)outCols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int k = idx[r];
        for (int j = 0; j < outCols; ++j) {
            if (k < 0) {
                out[(std::size_t)r * (std::size_t)outCols + (std::size_t)j] = 0.0f;
            } else {
                out[(std::size_t)r * (std::size_t)outCols + (std::size_t)j] =
                    src[(std::size_t)r * (std::size_t)srcRowStride +
                        (std::size_t)k * (std::size_t)srcColStride];
            }
        }
    }
    return out;
}

/* ============================================================================
 *  [A] maskedArgmaxTo ↔ 手写标量三循环参考
 * ============================================================================ */
static void testMaskedArgmax(void)
{
    std::printf("\n==== [A] maskedArgmaxTo ↔ 手写标量三循环参考 ====\n");
    const int R = 6, C = 7;
    Tensor scores{Shape{R, C}};
    fillDeterministic(scores, 0x31u, -2.0f, 2.0f);

    Tensor mask{Shape{R, C}};
    mask.fill(1.0f);
    /* 行 0: 全掩 */
    for (int c = 0; c < C; ++c) { mask.at(0, c) = 0.0f; }
    /* 行 1: 只有第 5 列合法 ⇒ 无论分数都必须选 5 */
    for (int c = 0; c < C; ++c) { mask.at(1, c) = 0.0f; }
    mask.at(1, 5) = 1.0f;
    /* 行 2: 并列最大值（第 2 与第 6 列都是 1.5）⇒ 必须取 2 */
    for (int c = 0; c < C; ++c) { scores.at(2, c) = (float)c * 0.1f; }
    scores.at(2, 2) = 1.5f;
    scores.at(2, 6) = 1.5f;
    /* 行 3: 全 0 且全合法 ⇒ 并列最大值里下标最小的是 0（"下标 0" ≠ "全掩 -1"） */
    for (int c = 0; c < C; ++c) { scores.at(3, c) = 0.0f; }
    /* 行 4: 合法列全是 -inf ⇒ 取**首个**合法列（不是 -1） */
    for (int c = 0; c < C; ++c) { mask.at(4, c) = 0.0f; }
    mask.at(4, 3) = 1.0f;
    mask.at(4, 4) = 1.0f;
    scores.at(4, 3) = -std::numeric_limits<float>::infinity();
    scores.at(4, 4) = -std::numeric_limits<float>::infinity();
    /* 行 5: 掩码值边界 —— 判据是 > 0.5f, 所以 0.5 也**不**合法 */
    for (int c = 0; c < C; ++c) { mask.at(5, c) = 0.0f; }
    mask.at(5, 0) = 0.5f;
    mask.at(5, 6) = 0.51f;

    std::vector<int> got((std::size_t)R, -2);
    const bool allRows = RL::linalg::maskedArgmaxTo(got.data(), scores, mask);

    const std::vector<int> ref = refMaskedArgmax(flatten(scores, R, C), flatten(mask, R, C), R, C, C,
                                                 R, C);
    cmpIdx("maskedArgmax 逐行", got, ref);

    std::printf("  读数: 逐行结果=[");
    for (int r = 0; r < R; ++r) { std::printf("%d%s", got[(std::size_t)r], (r + 1 == R) ? "" : " "); }
    std::printf("]  返回 allRows=%d\n", allRows ? 1 : 0);

    CHECK(got[0] == -1);   /* 全掩 */
    CHECK(got[1] == 5);    /* 单列 */
    CHECK(got[2] == 2);    /* 并列取小 */
    CHECK(got[3] == 0);    /* 并列取小, 且与全掩可区分 */
    CHECK(got[4] == 3);    /* 全 -inf ⇒ 首个合法列 */
    CHECK(got[5] == 6);    /* 0.5 不算合法 */
    CHECK(allRows == false);

    /* 返回值: 去掉全掩行后必须变 true */
    {
        Tensor mask2 = mask.clone();
        mask2.at(0, 1) = 1.0f;
        std::vector<int> g2((std::size_t)R, -2);
        CHECK(RL::linalg::maskedArgmaxTo(g2.data(), scores, mask2) == true);
        CHECK(g2[0] == 1);
    }

    /* 整批共用一套掩码: (C,) 与 (1,C) 必须与"逐行复制"逐项相同 */
    {
        Tensor m1{Shape{1, C}};
        m1.fill(0.0f);
        m1.at(0, 4) = 1.0f;
        m1.at(0, 2) = 1.0f;
        Tensor mVec{Shape{C}};
        for (int c = 0; c < C; ++c) { mVec.at(c) = m1.at(0, c); }
        Tensor mRows{Shape{R, C}};
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) { mRows.at(r, c) = m1.at(0, c); }
        }
        std::vector<int> a((std::size_t)R, -2), b((std::size_t)R, -2), c2((std::size_t)R, -2);
        CHECK(RL::linalg::maskedArgmaxTo(a.data(), scores, m1));
        CHECK(RL::linalg::maskedArgmaxTo(b.data(), scores, mVec));
        CHECK(RL::linalg::maskedArgmaxTo(c2.data(), scores, mRows));
        cmpIdx("(1,C) 掩码 == (R,C)", a, c2);
        cmpIdx("(C,) 掩码 == (R,C)", b, c2);
        cmpIdx("(1,C) 掩码 ↔ 手写参考", a,
               refMaskedArgmax(flatten(scores, R, C), flatten(m1, 1, C), R, C, C, 1, C));
    }

    /* 非连续视图当操作数: (R, 2C) 的前 C 列 ⇒ stride = (2C, 1) */
    {
        Tensor wide{Shape{R, 2 * C}};
        fillDeterministic(wide, 0x71u, -3.0f, 3.0f);
        const Tensor sView = wide.slice(1, 0, C);
        CHECK(!sView.isContiguous());
        CHECK(sView.shape()[0] == R && sView.shape()[1] == C);
        std::vector<int> gv((std::size_t)R, -2), gc((std::size_t)R, -2);
        Tensor mAll{Shape{R, C}};
        mAll.fill(1.0f);
        CHECK(RL::linalg::maskedArgmaxTo(gv.data(), sView, mAll));
        CHECK(RL::linalg::maskedArgmaxTo(gc.data(), sView.contiguous(), mAll));
        cmpIdx("非连续 scores ↔ contiguous", gv, gc);
        cmpIdx("非连续 scores ↔ 手写参考", gv,
               refMaskedArgmax(flatten(sView, R, C), flatten(mAll, R, C), R, C, C, R, C));
    }
}

/* ============================================================================
 *  [B] 并列与 NaN 口径
 * ============================================================================ */
static void testTieAndNaN(void)
{
    std::printf("\n==== [B] 并列取最小下标 / NaN 的口径 ====\n");
    const int R = 1, C = 5;
    Tensor scores{Shape{R, C}};
    Tensor mask{Shape{R, C}};
    mask.fill(1.0f);
    std::vector<int> g((std::size_t)R, -2);

    /* 并列: 第 0 与第 3 列同为 7 ⇒ 取 0 */
    for (int c = 0; c < C; ++c) { scores.at(0, c) = -100.0f; }
    scores.at(0, 0) = 7.0f;
    scores.at(0, 3) = 7.0f;
    CHECK(RL::linalg::maskedArgmaxTo(g.data(), scores, mask));
    std::printf("  读数: 并列 7@[0,3] ⇒ 实现选 %d（口径: 取最小下标 = 0）\n", g[0]);
    CHECK(g[0] == 0);

    /* 并列: 第 1 与第 4 列同为 -0.25 ⇒ 取 1（不是"取最后一个"） */
    for (int c = 0; c < C; ++c) { scores.at(0, c) = -100.0f; }
    scores.at(0, 4) = -0.25f;
    scores.at(0, 1) = -0.25f;
    CHECK(RL::linalg::maskedArgmaxTo(g.data(), scores, mask));
    CHECK(g[0] == 1);

    /* NaN 当首个合法列: `>` 对它恒假 ⇒ 它留在选中位上（口径钉死，不假装能修） */
    for (int c = 0; c < C; ++c) { scores.at(0, c) = -100.0f; }
    scores.at(0, 0) = std::numeric_limits<float>::quiet_NaN();
    scores.at(0, 2) = 0.5f;
    CHECK(RL::linalg::maskedArgmaxTo(g.data(), scores, mask));
    std::printf("  读数: NaN@0(首个合法列) vs 0.5@2 ⇒ 实现选 %d（口径: NaN 只在首个合法列胜出）\n",
                g[0]);
    CHECK(g[0] == 0);

    /* NaN 不在首位: 正常列赢它 */
    for (int c = 0; c < C; ++c) { scores.at(0, c) = -100.0f; }
    scores.at(0, 0) = -50.0f;
    scores.at(0, 1) = std::numeric_limits<float>::quiet_NaN();
    scores.at(0, 3) = -20.0f;
    CHECK(RL::linalg::maskedArgmaxTo(g.data(), scores, mask));
    std::printf("  读数: -50@0, NaN@1, -20@3 ⇒ 实现选 %d（口径: NaN 不让位）\n", g[0]);
    CHECK(g[0] == 3);

    /* 随机 + 随机掩码 + 一行 NaN: 与手写参考逐项比 */
    {
        const int RR = 4, CC = 6;
        Tensor s2{Shape{RR, CC}}, m2{Shape{RR, CC}};
        fillDeterministic(s2, 0x99u, -1.0f, 1.0f);
        fillDeterministic(m2, 0xA1u, -1.0f, 1.0f);
        for (int r = 0; r < RR; ++r) {
            for (int c = 0; c < CC; ++c) { m2.at(r, c) = (m2.at(r, c) > 0.0f) ? 1.0f : 0.0f; }
        }
        s2.at(1, 0) = std::numeric_limits<float>::quiet_NaN();   /* 行 1 的首列是 NaN */
        std::vector<int> gg((std::size_t)RR, -2);
        RL::linalg::maskedArgmaxTo(gg.data(), s2, m2);
        cmpIdx("含 NaN 行 ↔ 手写参考", gg,
               refMaskedArgmax(flatten(s2, RR, CC), flatten(m2, RR, CC), RR, CC, CC, RR, CC));
    }
}

/* ============================================================================
 *  [C] gatherRowsTo 两种读法 ↔ 手写 gather（逐位）
 * ============================================================================ */
static void testGather(void)
{
    std::printf("\n==== [C] gatherRowsTo（读法1: out 1 维 / 读法2: out 同形） ====\n");
    const int R = 5, C = 6;
    Tensor src{Shape{R, C}};
    fillDeterministic(src, 0xC3u, -5.0f, 5.0f);
    const int idx[R] = {0, C - 1, 3, 1, 4};
    const std::vector<float> sv = flatten(src, R, C);

    /* --- 读法 1: out[r] = src[r][idx[r]]（每行一个标量） --- */
    {
        Tensor out{Shape{R}};
        out.fill(-999.0f);
        int invalid = -1;
        const bool allOk = RL::linalg::gatherRowsTo(out, src, idx, &invalid);
        cmpBits("gather 读法1 逐行", out, refGather(sv, idx, R, C, C, 1, 1), R, 1);
        CHECK(allOk == true);
        CHECK(invalid == 0);
        /* 再手算一遍钉住具体值（不用参考通道） */
        for (int r = 0; r < R; ++r) { CHECK(out.at(r) == src.at(r, idx[r])); }
    }
    /* --- 读法 2: out[r][j] = src[r][idx[r]]（取到的元素铺满整行） --- */
    {
        Tensor out{Shape{R, C}};
        out.fill(-999.0f);
        int invalid = -1;
        const bool allOk = RL::linalg::gatherRowsTo(out, src, idx, &invalid);
        cmpBits("gather 读法2 逐行", out, refGather(sv, idx, R, C, C, 1, C), R, C);
        CHECK(allOk == true);
        CHECK(invalid == 0);
        for (int r = 0; r < R; ++r) {
            for (int j = 0; j < C; ++j) { CHECK(out.at(r, j) == src.at(r, idx[r])); }
        }
    }

    /* --- 重复下标（同一列被多行选） --- */
    {
        const int dup[R] = {2, 2, 2, 2, 2};
        Tensor o1{Shape{R}};
        Tensor o2{Shape{R, C}};
        RL::linalg::gatherRowsTo(o1, src, dup);
        RL::linalg::gatherRowsTo(o2, src, dup);
        cmpBits("gather 重复下标(读法1)", o1, refGather(sv, dup, R, C, C, 1, 1), R, 1);
        cmpBits("gather 重复下标(读法2)", o2, refGather(sv, dup, R, C, C, 1, C), R, C);
    }

    /* --- 非连续 src: 转置视图, shape=(R,C) stride=(1,R)（列步长 ≠ 1 的路径） --- */
    {
        Tensor back{Shape{C, R}};
        fillDeterministic(back, 0xD7u, -1.0f, 1.0f);
        const Tensor tv = back.transpose(0, 1);
        CHECK(!tv.isContiguous());
        CHECK(tv.shape()[0] == R && tv.shape()[1] == C);
        const std::vector<float> tvv = flatten(tv, R, C);
        Tensor o1{Shape{R}};
        Tensor o2{Shape{R, C}};
        CHECK(RL::linalg::gatherRowsTo(o1, tv, idx));
        CHECK(RL::linalg::gatherRowsTo(o2, tv, idx));
        cmpBits("非连续 src(读法1)", o1, refGather(tvv, idx, R, C, C, 1, 1), R, 1);
        cmpBits("非连续 src(读法2)", o2, refGather(tvv, idx, R, C, C, 1, C), R, C);
    }

    /* --- 非连续 src: (R,2C) 的后 C 列 ⇒ stride=(2C,1) --- */
    {
        Tensor wide{Shape{R, 2 * C}};
        fillDeterministic(wide, 0xE7u, -1.0f, 1.0f);
        const Tensor wv = wide.slice(1, C, 2 * C);
        CHECK(!wv.isContiguous());
        const std::vector<float> wvv = flatten(wv, R, C);
        Tensor o2{Shape{R, C}};
        CHECK(RL::linalg::gatherRowsTo(o2, wv, idx));
        cmpBits("非连续 src 右半(读法2)", o2, refGather(wvv, idx, R, C, C, 1, C), R, C);
    }

    /* --- out 是行切片视图（连续）时可用 --- */
    {
        Tensor big{Shape{2 * R, C}};
        fillDeterministic(big, 0xE1u, -1.0f, 1.0f);
        Tensor head = big.slice(0, 0, R);
        CHECK(head.isContiguous());
        CHECK(RL::linalg::gatherRowsTo(head, src, idx));
        cmpBits("out = 行切片视图(读法2)", head, refGather(sv, idx, R, C, C, 1, C), R, C);
    }
}

/* ============================================================================
 *  [D] 负下标行: 置 0、继续、计数、返回 false（与 maskedArgmaxTo 的 -1 对接）
 * ============================================================================ */
static void testNegativeIdx(void)
{
    std::printf("\n==== [D] idx<0: 置 0 并继续 + 出参计数（-1 是合法哨兵） ====\n");
    const int R = 4, C = 3;
    Tensor src{Shape{R, C}};
    fillDeterministic(src, 0x5Bu, 1.0f, 2.0f);   /* 全正 ⇒ "置 0" 一眼可见 */
    const int idx[R] = {-1, 2, -1, 0};
    const std::vector<float> sv = flatten(src, R, C);

    /* 读法 1 */
    {
        Tensor out{Shape{R}};
        out.fill(7.0f);
        int invalid = -1;
        const bool ok = RL::linalg::gatherRowsTo(out, src, idx, &invalid);
        cmpBits("含负下标(读法1)", out, refGather(sv, idx, R, C, C, 1, 1), R, 1);
        std::printf("  读数: 读法1 返回 ok=%d, invalidRows=%d (期望 0 / 2)\n", ok ? 1 : 0, invalid);
        CHECK(ok == false);
        CHECK(invalid == 2);
        CHECK(out.at(0) == 0.0f);
        CHECK(out.at(2) == 0.0f);
        CHECK(out.at(1) == src.at(1, 2));
        CHECK(out.at(3) == src.at(3, 0));
    }
    /* 读法 2（整行置 0；先填脏值验证真的被写） */
    {
        Tensor out{Shape{R, C}};
        out.fill(7.0f);
        int invalid = -1;
        const bool ok = RL::linalg::gatherRowsTo(out, src, idx, &invalid);
        cmpBits("含负下标(读法2)", out, refGather(sv, idx, R, C, C, 1, C), R, C);
        CHECK(ok == false);
        CHECK(invalid == 2);
        for (int j = 0; j < C; ++j) {
            CHECK(out.at(0, j) == 0.0f);
            CHECK(out.at(2, j) == 0.0f);
        }
    }

    /* invalidRows 传 nullptr 时不崩（不需要计数的调用方） */
    {
        Tensor o2{Shape{R, C}};
        CHECK(RL::linalg::gatherRowsTo(o2, src, idx) == false);
    }

    /* 全 -1（整批全掩）⇒ 全 0、invalid = R、返回 false，不抛异常 */
    {
        const int none[R] = {-1, -1, -1, -1};
        Tensor o1{Shape{R}};
        Tensor o3{Shape{R, C}};
        o1.fill(9.0f);
        o3.fill(9.0f);
        int inv = -1;
        CHECK(RL::linalg::gatherRowsTo(o1, src, none, &inv) == false);
        CHECK(inv == R);
        for (int r = 0; r < R; ++r) { CHECK(o1.at(r) == 0.0f); }
        int inv2 = -1;
        CHECK(RL::linalg::gatherRowsTo(o3, src, none, &inv2) == false);
        CHECK(inv2 == R);
        for (int r = 0; r < R; ++r) {
            for (int j = 0; j < C; ++j) { CHECK(o3.at(r, j) == 0.0f); }
        }
    }

    /* 与 maskedArgmaxTo 串联: 全掩行 → -1 → gather 得 0 行, 整条链不炸 */
    {
        const int RR = 3, CC = 4;
        Tensor scores{Shape{RR, CC}};
        fillDeterministic(scores, 0x77u, -1.0f, 1.0f);
        Tensor mask{Shape{RR, CC}};
        mask.fill(1.0f);
        for (int c = 0; c < CC; ++c) { mask.at(1, c) = 0.0f; }   /* 行 1 全掩 */
        std::vector<int> pick((std::size_t)RR, -2);
        std::printf("  读数: 掩码后 argmax→gather 串联\n");
        CHECK(RL::linalg::maskedArgmaxTo(pick.data(), scores, mask) == false);
        CHECK(pick[1] == -1);
        Tensor picked{Shape{RR}};
        int inv = -1;
        CHECK(RL::linalg::gatherRowsTo(picked, scores, pick.data(), &inv) == false);
        CHECK(inv == 1);
        std::printf("        pick=[%d %d %d], invalidRows=%d, Q 值=[%.6g %.6g %.6g]\n", pick[0],
                    pick[1], pick[2], inv, (double)picked.at(0), (double)picked.at(1),
                    (double)picked.at(2));
        CHECK(picked.at(0) == scores.at(0, pick[0]));   /* 选中项原样取出 */
        CHECK(picked.at(1) == 0.0f);                    /* 全掩行被写 0 */
        CHECK(picked.at(2) == scores.at(2, pick[2]));
    }
}

/* ============================================================================
 *  [E] 响亮失败
 * ============================================================================ */
static void testErrors(void)
{
    std::printf("\n==== [E] 响亮失败（空 / 形状不符 / 越界 / 别名） ====\n");
    const int R = 3, C = 4;
    Tensor scores{Shape{R, C}};
    fillDeterministic(scores, 0x13u, -1.0f, 1.0f);
    Tensor mask{Shape{R, C}};
    mask.fill(1.0f);
    std::vector<int> out((std::size_t)R, -2);

    /* ---- maskedArgmaxTo ---- */
    CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), Tensor(), mask), std::logic_error);
    CHECK_THROWS(RL::linalg::maskedArgmaxTo(nullptr, scores, mask), std::invalid_argument);
    {
        Tensor flat{Shape{R * C}};
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), flat, mask), std::invalid_argument);
        Tensor cube{Shape{R, 1, C}};
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), cube, mask), std::invalid_argument);
    }
    {
        Tensor mCols{Shape{R, C + 1}};
        mCols.fill(1.0f);
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), scores, mCols), std::invalid_argument);
    }
    {
        Tensor mRows{Shape{R - 1, C}};
        mRows.fill(1.0f);
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), scores, mRows), std::invalid_argument);
    }
    {
        Tensor mRank3{Shape{1, R, C}};
        mRank3.fill(1.0f);
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), scores, mRank3), std::invalid_argument);
    }
    {
        Tensor empty{Shape{0, C}};
        Tensor mEmpty{Shape{0, C}};
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), empty, mEmpty), std::invalid_argument);
        CHECK_THROWS(RL::linalg::maskedArgmaxTo(out.data(), scores, Tensor()), std::logic_error);
    }

    /* ---- gatherRowsTo ---- */
    const int goodIdx[R] = {0, 1, 2};
    Tensor gOut{Shape{R, C}};
    Tensor gScalar{Shape{R}};
    CHECK_THROWS(RL::linalg::gatherRowsTo(gOut, scores, nullptr), std::invalid_argument);
    CHECK_THROWS(RL::linalg::gatherRowsTo(gOut, Tensor(), goodIdx), std::logic_error);
    CHECK_THROWS(RL::linalg::gatherRowsTo(Tensor(), scores, goodIdx), std::logic_error);
    {
        Tensor wrong{Shape{R, C + 2}};   /* 读法 2 形状不符 */
        CHECK_THROWS(RL::linalg::gatherRowsTo(wrong, scores, goodIdx), std::invalid_argument);
    }
    {
        Tensor wrongN{Shape{R + 1}};     /* 读法 1 元素数不符 */
        CHECK_THROWS(RL::linalg::gatherRowsTo(wrongN, scores, goodIdx), std::invalid_argument);
    }
    {
        Tensor rank3{Shape{R, C, 1}};    /* 秩不符 */
        CHECK_THROWS(RL::linalg::gatherRowsTo(rank3, scores, goodIdx), std::invalid_argument);
    }
    {
        Tensor wide{Shape{R, 2 * C}};    /* 非连续 out */
        Tensor sv = wide.slice(1, 0, C);
        CHECK_THROWS(RL::linalg::gatherRowsTo(sv, scores, goodIdx), std::invalid_argument);
    }
    {
        Tensor big{Shape{2 * R, C}};     /* 别名: out 与 src 共用 storage */
        Tensor head = big.slice(0, 0, R);
        Tensor tail = big.slice(0, R, 2 * R);
        CHECK_THROWS(RL::linalg::gatherRowsTo(tail, head, goodIdx), std::invalid_argument);
        CHECK_THROWS(RL::linalg::gatherRowsTo(head, head, goodIdx), std::invalid_argument);
    }
    {
        const int tooBig[R] = {0, C, 1};        /* 上越界: 编程错误, 必须抛 */
        CHECK_THROWS(RL::linalg::gatherRowsTo(gOut, scores, tooBig), std::out_of_range);
        CHECK_THROWS(RL::linalg::gatherRowsTo(gScalar, scores, tooBig), std::out_of_range);
        const int mixed[R] = {5, -3, 0};        /* 上越界 + 负下标混在一起也照样抛 */
        CHECK_THROWS(RL::linalg::gatherRowsTo(gOut, scores, mixed), std::out_of_range);
    }
    {
        Tensor empty{Shape{0, C}};
        CHECK_THROWS(RL::linalg::gatherRowsTo(empty, empty, goodIdx), std::invalid_argument);
    }
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("==== RL::linalg 选择算子 (maskedArgmaxTo / gatherRowsTo) [T1] ====\n");
    testMaskedArgmax();
    testTieAndNaN();
    testGather();
    testNegativeIdx();
    testErrors();
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
