#ifndef RLCOMMON_NN_SIMD_H
#define RLCOMMON_NN_SIMD_H

/*
 * ============================================================================
 *  nn_simd.h - 点积/逐元素的 SIMD (AVX2) 通道 + 标量对照通道
 * ============================================================================
 *
 *  为什么要保留**标量对照**: 规则 3 规定"只报同一轮内的比值"。跨二进制比
 *  "AVX2 版 vs 标量版"会被本机负载漂移污染 (±25%), 所以这里把两条实现编进
 *  **同一个二进制**, 用环境变量 `RLCOMMON_NO_SIMD=1` 在运行时切回标量,
 *  一次运行就能量出干净的比值。
 *
 *  数值口径 (写清楚, 因为"同种子逐位一致"是仓库的硬要求):
 *   * 逐元素运算 (dW 行 = g·x, dx += g·w) 用 float 向量乘加 —— **与标量逐位相同**
 *     (没有求和顺序的变化), 所以这些路径开不开 SIMD 结果完全一样;
 *   * 点积 `dotF` 的顺序变了 (4 路 double 部分和代替单路 double 累加),
 *     于是"有 SIMD / 无 SIMD"的浮点结果可能差最后几位。同一个二进制 + 同一个
 *     环境变量设置下仍然逐位可复现。
 *
 *  编译期: 只有在 `_M_AVX2` / `__AVX2__` 下才有 AVX2 通道; 否则 dotF 恒走标量
 *  (`simdName()` 返回 "scalar"), 测试据此跳过对照组。
 */

#include <cstddef>

namespace rlcommon {
namespace nn {

/* 当前进程实际使用的实现名: "avx2" / "scalar" */
const char *simdName();
/* 编译期是否带 AVX2 通道 (与运行时是否被 RLCOMMON_NO_SIMD 关掉无关) */
bool simdCompiled();

/* 点积: 长度 n 的两段连续 float */
float dotF(const float *a, const float *b, size_t n);
/* 对照通道 (永远是标量; 供基准测试与"关掉 SIMD"时使用) */
float dotF_scalar(const float *a, const float *b, size_t n);
/* AVX2 通道 (未编译时返回标量结果) */
float dotF_avx2(const float *a, const float *b, size_t n);

/* float 累加版点积 (注意: 与 dotF 的 double 累加**不同口径**)。
 * 给注意力的 scores 用: 那里原本就是 float 累加, 换成 double 会改变训练读数,
 * 所以单独给一条 float 累加的 8 路通道 (单路 float 累加 → 8 路部分和, 顺序变、
 * 精度略升), 与标量版差约 1e-6 量级, 测试里有对照断言。 */
float dotFf(const float *a, const float *b, size_t n);

/* 逐元素: dst[i] = s * src[i] */
void scaleF(float *dst, const float *src, float s, size_t n);
/* 逐元素: acc[i] += s * src[i] */
void axpyF(float *acc, const float *src, float s, size_t n);

} // namespace nn
} // namespace rlcommon

#endif // RLCOMMON_NN_SIMD_H
