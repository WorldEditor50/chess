/*
 * ============================================================================
 *  rlcore/backends/simd/conv3x3.h - 3x3 / stride=1 / pad=1 的**直接卷积**内核 (C3)
 * ============================================================================
 *
 *  为什么还要一条 direct 路径（im2col 已经有了）:
 *    `probe_conv_cost` 量到 im2col 的搬运占端到端的 20–30%，而 ConvResNet 的形状都很小
 *    （10x9、通道 32），搬运的相对代价更高。direct kernel 把"搬进 col 矩阵再读回来"
 *    换成"输入加一圈零填充后就地算"，于是数据只走一趟。
 *
 *  算法（每次算 8 个输出像素，累加器全在寄存器里，只写一次内存）:
 *
 *      for o: for h: for wblk(8 宽):
 *          acc = 0
 *          for c(每 4 个通道一批, 每个通道一条静态累加器链): for kh: for kw:  # 9·C 次 FMA
 *              acc_t = fma(W[o][c][kh][kw], xpad[c][h+kh][wblk+kw .. +7], acc_t)
 *          y[o][h][wblk..] = Σ_t acc_t + b[o]
 *
 *  关键点: 先用 `pad3x3` 把 (C,H,W) 拷成零填充的 (C,H+2,W+2)，于是**内层循环完全
 *  不需要边界判断**。
 *
 *  ⚠ 三条性能教训（都是这一轮实测撞出来的，别再踩）:
 *   1) **单累加器**顺序做 9·C 次 fma ⇒ 依赖链长 9·C（C=23 时 207 次 × 4~5 拍 ≈ 1000
 *      拍才出 8 个输出）。实测 0.52 ms，**比 im2col+GEMM（0.116 ms）还慢**。
 *   2) 用 `switch (slot)` 动态轮转累加器 ⇒ 每拍一次间接跳转、分支预测崩掉，实测仍然
 *      0.52 ms（改了等于没改）。累加器的选择必须是**静态**的 ⇒ 每个通道固定一条链。
 *   3) 宽度尾巴**逐像素标量**跑 9·C 次 ⇒ W=9 时那 1 个像素的开销与整个 8 宽向量相当。
 *      改成"右对齐再算一遍 8 宽向量"（重算重叠像素；每个输出独立计算 ⇒ 结果不变）。
 *
 *  反向（同样一轮扫描 + 寄存器累加）:
 *      dW[o][c][kh][kw] += Σ_{h,w} dY[o][h][w]·xpad[c][h+kh][w+kw]   (8 宽向量点积 → 归约)
 *      dXpad[c][h+kh][w+kw] += W[o][c][kh][kw]·dY[o][h][w]            (8 宽 FMA, 累加到填充图)
 *      db[o] += Σ dY[o]
 *  最后 `unpad3x3` 把填充图的内部拷回 (C,H,W)。
 *
 *  数值口径: 与标量/朴素路径**不逐位相同**（AVX2 多累加器），按口径 C3 用容差闸门
 *  （`test_rlcore_conv [B]/[C]` 覆盖），并打印最坏点（规则 4）。
 *
 *  只处理 stride=1 / pad=1 / 3x3 —— 其它形状走 im2col 或朴素路径（`layers::Conv2d`
 *  负责分派）。本条路径**不依赖 Tensor**（规则 9: 内核只认 float* + 显式形状）。
 * ============================================================================
 */
#ifndef RLCORE_BACKENDS_SIMD_CONV3X3_H
#define RLCORE_BACKENDS_SIMD_CONV3X3_H

#include <cstddef>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace RL {
namespace simdops {

/* (C,H,W) -> 零填充 (C,H+2,W+2)。xp 会先被整块清零。 */
inline void pad3x3(const float *x, int C, int H, int W, float *xp)
{
    const int Hp = H + 2, Wp = W + 2;
    std::memset(xp, 0, (std::size_t)C * Hp * Wp * sizeof(float));
    for (int c = 0; c < C; ++c) {
        const float *src = x + (std::size_t)c * H * W;
        float *dst = xp + (std::size_t)c * Hp * Wp + Wp + 1;   /* 跳过第 0 行与第 0 列 */
        for (int h = 0; h < H; ++h) {
            std::memcpy(dst + (std::size_t)h * Wp, src + (std::size_t)h * W,
                        (std::size_t)W * sizeof(float));
        }
    }
}

/* 填充图 (C,H+2,W+2) 的内部 -> (C,H,W) */
inline void unpad3x3(const float *xp, int C, int H, int W, float *x)
{
    const int Hp = H + 2, Wp = W + 2;
    for (int c = 0; c < C; ++c) {
        const float *src = xp + (std::size_t)c * Hp * Wp + Wp + 1;
        float *dst = x + (std::size_t)c * H * W;
        for (int h = 0; h < H; ++h) {
            std::memcpy(dst + (std::size_t)h * W, src + (std::size_t)h * Wp,
                        (std::size_t)W * sizeof(float));
        }
    }
}

/*
 *  前向: xp 是**已零填充**的 (C, H+2, W+2)，输出 y (O, H, W)（s1p1 时 Ho=H, Wo=W）。
 *  w 是 (O, C, 3, 3) 行主序，b 可为 nullptr。
 */
inline void conv3x3s1p1FwdPad(const float *xp, int C, int H, int W,
                              const float *w, int O, const float *b, float *y)
{
    const int Hp = H + 2, Wp = W + 2;
#if defined(__AVX2__)
    /* 一个 8 宽输出块: 4 条静态累加器链 (每批 4 个通道各一条) + 9 抽头展开 */
    const auto computeBlock = [&](int o, int h, int wb, float bo, float *yrow) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 4 <= C; c += 4) {
            const float *w0 = w + (((std::size_t)o * C + c + 0) * 3) * 3;
            const float *w1 = w + (((std::size_t)o * C + c + 1) * 3) * 3;
            const float *w2 = w + (((std::size_t)o * C + c + 2) * 3) * 3;
            const float *w3 = w + (((std::size_t)o * C + c + 3) * 3) * 3;
            const float *p0 = xp + (std::size_t)(c + 0) * Hp * Wp + (std::size_t)h * Wp + wb;
            const float *p1 = xp + (std::size_t)(c + 1) * Hp * Wp + (std::size_t)h * Wp + wb;
            const float *p2 = xp + (std::size_t)(c + 2) * Hp * Wp + (std::size_t)h * Wp + wb;
            const float *p3 = xp + (std::size_t)(c + 3) * Hp * Wp + (std::size_t)h * Wp + wb;
            for (int kh = 0; kh < 3; ++kh) {
                const std::size_t off = (std::size_t)kh * Wp;
                for (int kw = 0; kw < 3; ++kw) {
                    a0 = _mm256_fmadd_ps(_mm256_set1_ps(w0[kh * 3 + kw]),
                                         _mm256_loadu_ps(p0 + off + kw), a0);
                    a1 = _mm256_fmadd_ps(_mm256_set1_ps(w1[kh * 3 + kw]),
                                         _mm256_loadu_ps(p1 + off + kw), a1);
                    a2 = _mm256_fmadd_ps(_mm256_set1_ps(w2[kh * 3 + kw]),
                                         _mm256_loadu_ps(p2 + off + kw), a2);
                    a3 = _mm256_fmadd_ps(_mm256_set1_ps(w3[kh * 3 + kw]),
                                         _mm256_loadu_ps(p3 + off + kw), a3);
                }
            }
        }
        /* 余数通道 (C%4): 复用 a0 链 (最多 3 个通道, 链短, 不影响主循环) */
        for (; c < C; ++c) {
            const float *wc = w + (((std::size_t)o * C + c) * 3) * 3;
            const float *p = xp + (std::size_t)c * Hp * Wp + (std::size_t)h * Wp + wb;
            for (int kh = 0; kh < 3; ++kh) {
                const std::size_t off = (std::size_t)kh * Wp;
                for (int kw = 0; kw < 3; ++kw) {
                    a0 = _mm256_fmadd_ps(_mm256_set1_ps(wc[kh * 3 + kw]),
                                         _mm256_loadu_ps(p + off + kw), a0);
                }
            }
        }
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        _mm256_storeu_ps(yrow + wb, _mm256_add_ps(sum, _mm256_set1_ps(bo)));
    };

    for (int o = 0; o < O; ++o) {
        const float bo = (b != nullptr) ? b[o] : 0.0f;
        float *yo = y + (std::size_t)o * H * W;
        for (int h = 0; h < H; ++h) {
            float *yrow = yo + (std::size_t)h * W;
            int wb = 0;
            for (; wb + 8 <= W; wb += 8) { computeBlock(o, h, wb, bo, yrow); }
            if (wb < W) {
                if (W >= 8) {
                    computeBlock(o, h, W - 8, bo, yrow);   /* 右对齐, 重算重叠像素 */
                } else {
                    for (; wb < W; ++wb) {                 /* 太窄: 标量 */
                        float acc = bo;
                        for (int c = 0; c < C; ++c) {
                            const float *wc = w + (((std::size_t)o * C + c) * 3) * 3;
                            const float *p = xp + (std::size_t)c * Hp * Wp + (std::size_t)h * Wp;
                            for (int kh = 0; kh < 3; ++kh) {
                                for (int kw = 0; kw < 3; ++kw) {
                                    acc += wc[kh * 3 + kw] * p[(std::size_t)kh * Wp + wb + kw];
                                }
                            }
                        }
                        yrow[wb] = acc;
                    }
                }
            }
        }
    }
#else
    for (int o = 0; o < O; ++o) {
        const float bo = (b != nullptr) ? b[o] : 0.0f;
        float *yo = y + (std::size_t)o * H * W;
        for (int h = 0; h < H; ++h) {
            float *yrow = yo + (std::size_t)h * W;
            for (int wx = 0; wx < W; ++wx) {
                float acc = bo;
                for (int c = 0; c < C; ++c) {
                    const float *wc = w + (((std::size_t)o * C + c) * 3) * 3;
                    const float *p = xp + (std::size_t)c * Hp * Wp + (std::size_t)h * Wp;
                    for (int kh = 0; kh < 3; ++kh) {
                        for (int kw = 0; kw < 3; ++kw) {
                            acc += wc[kh * 3 + kw] * p[(std::size_t)kh * Wp + wx + kw];
                        }
                    }
                }
                yrow[wx] = acc;
            }
        }
    }
#endif
}

/*
 *  反向: 输入 xp（前向用的零填充图）、dY (O,H,W)、w (O,C,3,3)。
 *  输出: dxPad 是**已清零**的 (C,H+2,W+2) 累加缓冲（调用方随后 unpad3x3），
 *        dW (O,C,3,3) 与 db (O) 都是 `+=` 语义。
 */
inline void conv3x3s1p1BwdPad(const float *xp, int C, int H, int W,
                              const float *w, int O, const float *dy,
                              float *dxPad, float *dW, float *db)
{
    const int Hp = H + 2, Wp = W + 2;
#if defined(__AVX2__)
    const int vecEnd = (W / 8) * 8;

    /* ---- db + dW ---- */
    for (int o = 0; o < O; ++o) {
        const float *dyo = dy + (std::size_t)o * H * W;
        float dbAcc = 0.0f;
        for (int h = 0; h < H; ++h) {
            const float *dyrow = dyo + (std::size_t)h * W;
            for (int wx = 0; wx < W; ++wx) { dbAcc += dyrow[wx]; }
        }
        if (db != nullptr) { db[o] += dbAcc; }

        for (int c = 0; c < C; ++c) {
            const float *prow0 = xp + (std::size_t)c * Hp * Wp;
            float *dwc = dW + (((std::size_t)o * C + c) * 3) * 3;
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    float s = 0.0f;
                    for (int h = 0; h < H; ++h) {
                        const float *dyrow = dyo + (std::size_t)h * W;
                        const float *ph = prow0 + (std::size_t)(h + kh) * Wp + kw;
                        __m256 acc = _mm256_setzero_ps();
                        int wx = 0;
                        for (; wx < vecEnd; wx += 8) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(dyrow + wx),
                                                  _mm256_loadu_ps(ph + wx), acc);
                        }
                        float tmp[8];
                        _mm256_storeu_ps(tmp, acc);
                        s += tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
                        for (; wx < W; ++wx) { s += dyrow[wx] * ph[wx]; }
                    }
                    dwc[kh * 3 + kw] += s;
                }
            }
        }
    }

    /* ---- dX: dXpad[c][h+kh][w+kw] += W[o][c][kh][kw]·dY[o][h][w] ---- */
    for (int o = 0; o < O; ++o) {
        const float *dyo = dy + (std::size_t)o * H * W;
        for (int c = 0; c < C; ++c) {
            const float *wc = w + (((std::size_t)o * C + c) * 3) * 3;
            float *pc = dxPad + (std::size_t)c * Hp * Wp;
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    const __m256 vw = _mm256_set1_ps(wc[kh * 3 + kw]);
                    for (int h = 0; h < H; ++h) {
                        const float *dyrow = dyo + (std::size_t)h * W;
                        float *ph = pc + (std::size_t)(h + kh) * Wp + kw;
                        int wx = 0;
                        for (; wx < vecEnd; wx += 8) {
                            _mm256_storeu_ps(ph + wx,
                                             _mm256_fmadd_ps(vw, _mm256_loadu_ps(dyrow + wx),
                                                             _mm256_loadu_ps(ph + wx)));
                        }
                        for (; wx < W; ++wx) { ph[wx] += wc[kh * 3 + kw] * dyrow[wx]; }
                    }
                }
            }
        }
    }
#else
    for (int o = 0; o < O; ++o) {
        const float *dyo = dy + (std::size_t)o * H * W;
        float dbAcc = 0.0f;
        for (int h = 0; h < H; ++h) {
            for (int wx = 0; wx < W; ++wx) { dbAcc += dyo[(std::size_t)h * W + wx]; }
        }
        if (db != nullptr) { db[o] += dbAcc; }
        for (int c = 0; c < C; ++c) {
            const float *wc = w + (((std::size_t)o * C + c) * 3) * 3;
            float *dwc = dW + (((std::size_t)o * C + c) * 3) * 3;
            const float *prow0 = xp + (std::size_t)c * Hp * Wp;
            float *pc = dxPad + (std::size_t)c * Hp * Wp;
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    float s = 0.0f;
                    const float vw = wc[kh * 3 + kw];
                    for (int h = 0; h < H; ++h) {
                        const float *dyrow = dyo + (std::size_t)h * W;
                        const float *ph = prow0 + (std::size_t)(h + kh) * Wp + kw;
                        float *dh = pc + (std::size_t)(h + kh) * Wp + kw;
                        for (int wx = 0; wx < W; ++wx) {
                            s += dyrow[wx] * ph[wx];
                            dh[wx] += vw * dyrow[wx];
                        }
                    }
                    dwc[kh * 3 + kw] += s;
                }
            }
        }
    }
#endif
}

}  // namespace simdops
}  // namespace RL

#endif  // RLCORE_BACKENDS_SIMD_CONV3X3_H
