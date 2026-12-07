#ifndef INTL_STATS_H
#define INTL_STATS_H

/*
 * ============================================================================
 *  intl_stats.h - 棋力锚定用的小统计 (头文件实现, 无依赖)
 * ============================================================================
 *
 *  "谁更强"在只有几十局时是统计问题, 不是感觉问题。仓库主工程的 bench_anchor
 *  用同一套口径 (配对 + Wilson 区间 + Elo 差 + LOS), 这里把公式抽出来单测,
 *  免得 CLI 里那份 copy 悄悄跑偏。
 *
 *  三个量:
 *    Wilson CI   小样本下比正态近似稳 (rate=0 或 1 时不会给出 [0,0] 这种退化区间)
 *    Elo 差      Δ = -400·log10(1/score - 1); score 是"含半分的得分率"
 *    LOS         likelihood of superiority = Φ((s-0.5)/σ_s), σ_s = sqrt(s(1-s)/n)
 *                (等价于"如果真五五开, 观测到这么高的得分率有多难")
 */

#include <cmath>

namespace intl {
namespace stats {

/* Wilson 95% 区间 (z = 1.96) */
inline void wilson(double p, int n, double *lo, double *hi)
{
    if (n <= 0 || lo == nullptr || hi == nullptr) {
        if (lo) {
            *lo = 0.0;
        }
        if (hi) {
            *hi = 0.0;
        }
        return;
    }
    const double z = 1.96;
    const double denom = 1.0 + z * z / (double)n;
    const double center = (p + z * z / (2.0 * (double)n)) / denom;
    const double half =
        z * std::sqrt(p * (1.0 - p) / (double)n + z * z / (4.0 * (double)n * (double)n)) / denom;
    *lo = std::max(0.0, center - half);
    *hi = std::min(1.0, center + half);
}

/* 得分率 -> Elo 差。0 与 1 在数学上是无穷, 这里按"半局"钳一下
 * (n 局里最极端只能到 1/(2n) 与 1-1/(2n)), 并返回钳过的位置。 */
inline double clampRate(double rate, int n)
{
    if (n <= 0) {
        return 0.5;
    }
    const double eps = 0.5 / ((double)n + 1.0);
    if (rate <= 0.0) {
        return eps;
    }
    if (rate >= 1.0) {
        return 1.0 - eps;
    }
    return rate;
}

inline double eloFromRate(double rate, int n)
{
    const double s = clampRate(rate, n);
    return -400.0 * std::log10(1.0 / s - 1.0);
}

/* LOS = P(真实得分率 > 0.5) 的正态近似 */
inline double losOfSuperiority(double rate, int n)
{
    if (n <= 0) {
        return 0.5;
    }
    const double s = clampRate(rate, n);
    const double sigma = std::sqrt(s * (1.0 - s) / (double)n);
    if (sigma <= 1e-12) {
        return s > 0.5 ? 1.0 : (s < 0.5 ? 0.0 : 0.5);
    }
    const double z = (s - 0.5) / sigma;
    return 0.5 * (1.0 + std::erf(z * 0.7071067811865476));
}

} // namespace stats
} // namespace intl

#endif // INTL_STATS_H
