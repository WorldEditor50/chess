/*
 * ============================================================================
 *  rlcore/backends/simd/winograd3x3.h - Winograd F(2x2, 3x3) 卷积 (C4)
 * ============================================================================
 *
 *  为什么值得试: F(2x2,3x3) 把"2x2 输出块 × 3x3 核"的乘法从 4·9 = 36 次降到
 *  4x4 = **16 次**（理论乘数 −2.25×），代价是几组加减法（输入/权重/输出变换）。
 *  对 10x9 这种小图，变换开销占比高 —— 这一条**必须实测**才知道划不划算
 *  （C3 的 direct kernel 就是这样被判死的，见 conv3x3.h 头注）。
 *
 *  数学（标准 F(2,3)，与 Lavin & Gray 2016 一致）:
 *      V = Bᵀ · d · B              输入块 d 是 4x4（带零填充的窗口）
 *      U = G  · g · Gᵀ             核 g 是 3x3  -> 4x4
 *      M = U ⊙ V                   （逐元素；批/通道维度上退化成矩阵乘）
 *      Y = Aᵀ · M · A              输出块 2x2
 *  其中
 *      Bᵀ = [[1, 0,-1, 0],        G  = [[1,   0,  0],
 *            [0, 1, 1, 0],               [1/2, 1/2,1/2],
 *            [0,-1, 1, 0],               [1/2,-1/2,1/2],
 *            [0, 1, 0,-1]]               [0,   0,  1]]
 *      Aᵀ = [[1, 1, 1, 0], [0, 1,-1,-1]]
 *
 *  反向（全部是前向变换的转置）:
 *      dM = A · dY · Aᵀ             Y 的梯度 -> M 的梯度 (2x2 -> 4x4)
 *      dV = B · dM · Bᵀ             M 的梯度 -> 输入块的梯度 (4x4)
 *      dU = Gᵀ · dM · G ... 等等: 对权重的梯度是
 *      dU[o][c][p] += Σ_tiles dM[o][p][tile] · V[c][p][tile]      (逐变换位置的点积)
 *      再 dg = Gᵀ · dU · G          (4x4 -> 3x3)
 *
 *  与其它路径的关系: 只在 3x3 / stride=1 / pad=1 且 `setWinograd(true)` 时启用；
 *  默认关（先量后决）。数值上它与朴素/direct/im2col 都**不逐位相同**（变换引入
 *  额外的加减与 1/2 因子 ⇒ 末位差异），所以闸门是容差 + 有限差分（口径 C3）。
 *
 *  布局（全部行主序，调用方给 scratch）:
 *      V  : [p][c][tile]        p = 0..15, tile = 0..tilesH*tilesW-1
 *      U  : [p][o][c]
 *      M  : [p][o][tile]
 *      dM : [p][o][tile]        dU : [p][o][c]
 *  这样"每个变换位置"都是一次 (O,C)·(C,T) 的连续矩阵乘，直接复用 linalg::matmul*。
 * ============================================================================
 */
#ifndef RLCORE_BACKENDS_SIMD_WINOGRAD3X3_H
#define RLCORE_BACKENDS_SIMD_WINOGRAD3X3_H

#include <cstddef>
#include <cstring>

namespace RL {
namespace simdops {

/* ---------------- 4x4 变换（显式展开；输入输出都是 16 个 float 的行主序块） ---------------- */

/* V = Bᵀ d B */
inline void winoInputTransform(const float d[16], float v[16])
{
    float t[16];
    /* 第一段必须**跨行**组合 (Bᵀ 作用在左边): t[i][j] = Σ_k Bᵀ[i][k]·d[k][j]。
       ⚠ 只按行内组合 (r[0]-r[2]) 是错的 —— 那等于右乘 B，而 B ≠ Bᵀ；实测这一处让
       单 tile 的恒等式差 2.67 (v 全错)，但 U/Y 两段都是对的，很容易只看 Y 以为写对了。 */
    for (int j = 0; j < 4; ++j) {
        const float d0 = d[0 * 4 + j], d1 = d[1 * 4 + j], d2 = d[2 * 4 + j], d3 = d[3 * 4 + j];
        t[0 * 4 + j] = d0 - d2;
        t[1 * 4 + j] = d1 + d2;
        t[2 * 4 + j] = -d1 + d2;
        t[3 * 4 + j] = d1 - d3;
    }
    /* 第二段是右乘 B: 行内组合 (B 的列 = Bᵀ 的行, 所以系数与上面一样) */
    for (int i = 0; i < 4; ++i) {
        const float *r = t + i * 4;
        v[i * 4 + 0] = r[0] - r[2];
        v[i * 4 + 1] = r[1] + r[2];
        v[i * 4 + 2] = -r[1] + r[2];
        v[i * 4 + 3] = r[1] - r[3];
    }
}

/* d = B V Bᵀ  (输入梯度的反变换; 与 winoInputTransform 互为转置) */
inline void winoInputTransformT(const float v[16], float d[16])
{
    float t[16];
    /* 第一段: 左乘 B —— 结果第 i 行 = Σ_k B[i][k]·V 的第 k 行 */
    const float *v0 = v + 0 * 4, *v1 = v + 1 * 4, *v2 = v + 2 * 4, *v3 = v + 3 * 4;
    for (int j = 0; j < 4; ++j) {
        t[0 * 4 + j] = v0[j];
        t[1 * 4 + j] = v1[j] - v2[j] + v3[j];
        t[2 * 4 + j] = -v0[j] + v1[j] + v2[j];
        t[3 * 4 + j] = -v3[j];
    }
    /* 第二段: 右乘 Bᵀ —— 输出第 j 列的系数 = Bᵀ 的第 j 列 = **B 的第 j 行**
       ⚠ 这里不能复用前向第二段的系数 (那是 B 的列)。第一版抄错了, 表现是 dX 整体
       符号翻转 (0.862 vs -0.846), 而 y/dW/db 全对 —— 这种"只有输入梯度错"的形态,
       正是因为它只在反向的最后一个反变换里出现。 */
    for (int i = 0; i < 4; ++i) {
        const float *r = t + i * 4;
        d[i * 4 + 0] = r[0];
        d[i * 4 + 1] = r[1] - r[2] + r[3];
        d[i * 4 + 2] = -r[0] + r[1] + r[2];
        d[i * 4 + 3] = -r[3];
    }
}

/* U = G g Gᵀ  (3x3 -> 4x4) */
inline void winoFilterTransform(const float g[9], float u[16])
{
    float t[12];   /* G·g : 4x3 */
    const float half = 0.5f;
    for (int j = 0; j < 3; ++j) {
        const float g0 = g[0 * 3 + j], g1 = g[1 * 3 + j], g2 = g[2 * 3 + j];
        t[0 * 3 + j] = g0;
        t[1 * 3 + j] = half * (g0 + g1 + g2);
        t[2 * 3 + j] = half * (g0 - g1 + g2);
        t[3 * 3 + j] = g2;
    }
    for (int i = 0; i < 4; ++i) {
        const float r0 = t[i * 3 + 0], r1 = t[i * 3 + 1], r2 = t[i * 3 + 2];
        u[i * 4 + 0] = r0;
        u[i * 4 + 1] = half * (r0 + r1 + r2);
        u[i * 4 + 2] = half * (r0 - r1 + r2);
        u[i * 4 + 3] = r2;
    }
}

/* g = Gᵀ U G  (4x4 -> 3x3; 权重梯度的反变换) */
inline void winoFilterTransformT(const float u[16], float g[9])
{
    const float half = 0.5f;
    float t[12];   /* Gᵀ·U : 3x4 */
    for (int j = 0; j < 4; ++j) {
        const float u0 = u[0 * 4 + j], u1 = u[1 * 4 + j], u2 = u[2 * 4 + j], u3 = u[3 * 4 + j];
        t[0 * 4 + j] = u0 + half * (u1 + u2);
        t[1 * 4 + j] = half * (u1 - u2);
        t[2 * 4 + j] = half * (u1 + u2) + u3;
    }
    for (int i = 0; i < 3; ++i) {
        const float r0 = t[i * 4 + 0], r1 = t[i * 4 + 1], r2 = t[i * 4 + 2], r3 = t[i * 4 + 3];
        g[i * 3 + 0] = r0 + half * (r1 + r2);
        g[i * 3 + 1] = half * (r1 - r2);
        g[i * 3 + 2] = half * (r1 + r2) + r3;
    }
}

/*
 *  Y = Aᵀ M A ; yBlock 是 2x2 的 [y00,y01,y10,y11]
 */
inline void winoOutputTransform(const float m[16], float y[4])
{
    float t[8];    /* Aᵀ·M : 2x4 */
    for (int j = 0; j < 4; ++j) {
        const float m0 = m[0 * 4 + j], m1 = m[1 * 4 + j], m2 = m[2 * 4 + j], m3 = m[3 * 4 + j];
        t[0 * 4 + j] = m0 + m1 + m2;
        t[1 * 4 + j] = m1 - m2 - m3;
    }
    for (int i = 0; i < 2; ++i) {
        const float r0 = t[i * 4 + 0], r1 = t[i * 4 + 1], r2 = t[i * 4 + 2], r3 = t[i * 4 + 3];
        y[i * 2 + 0] = r0 + r1 + r2;
        y[i * 2 + 1] = r1 - r2 - r3;
    }
}

/* dM = A dY Aᵀ  (2x2 -> 4x4) */
inline void winoOutputTransformT(const float y[4], float m[16])
{
    float t[8];    /* A·dY : 4x2 */
    const float y00 = y[0], y01 = y[1], y10 = y[2], y11 = y[3];
    t[0 * 2 + 0] = y00; t[0 * 2 + 1] = y01;
    t[1 * 2 + 0] = y00 + y10; t[1 * 2 + 1] = y01 + y11;
    t[2 * 2 + 0] = y00 - y10; t[2 * 2 + 1] = y01 - y11;
    t[3 * 2 + 0] = -y10; t[3 * 2 + 1] = -y11;
    for (int i = 0; i < 4; ++i) {
        const float a = t[i * 2 + 0], b = t[i * 2 + 1];
        m[i * 4 + 0] = a;
        m[i * 4 + 1] = a + b;
        m[i * 4 + 2] = a - b;
        m[i * 4 + 3] = -b;
    }
}

}  // namespace simdops
}  // namespace RL

#endif  // RLCORE_BACKENDS_SIMD_WINOGRAD3X3_H
