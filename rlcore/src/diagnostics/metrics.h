/*
 * ============================================================================
 *  rlcore/diagnostics/metrics.h - 只读标量指标（与算法、与游戏都无关）
 * ============================================================================
 *
 *  从 `chinesechess/src/rl/diag.h`（941 行）里把**纯数学部分**剥出来独立成模块
 *  （评估见 `docs/diagnostics_actions_model_plan_2026_12.md`）：
 *
 *    entropy / crossEntropy / klDivergence / variance / explainedVariance /
 *    coefficientOfVariation / calibration / calibrationError / pearson /
 *    appendWindow / zFromGameResult / zFromGameReturns / zFromDiscountedReturnToGo /
 *    qForParent
 *
 *  设计约束（沿用旧头，它是被实战逼出来的三条）:
 *    1. **不依赖 Qt、不依赖 Tensor** —— 只用 std 容器。这样 RL 内核、bench、单测、
 *       GUI 四条路都能用同一份口径，不会各自漂移。
 *    2. **每个量都能单测** —— 都是可解析验证的标量公式；本模块的测试用手算值 +
 *       与旧 `diag.h` **逐值对拍**双重钉住。
 *    3. **数值安全**：任何分母为 0 / 全零分布 / 非有限值都退化成 0 或显式标记
 *       （`finite/safe`），绝不把 NaN 混进曲线。
 *
 *  口径约定（与搜索/训练的一致）:
 *    * **视角**：所有价值量都是"走子方视角"（+1 赢 / 0 和 / −1 输），
 *      子节点换成父视角必须取负号 —— 见 `qForParent` 的注释。
 *    * **无定义 ≠ 0**：`explainedVariance` 在 Var(z)=0 时返回 0，调用方必须自己判
 *      `zHasVariance`（`ValueDiag` 就是这么做的）；"无定义"不许伪装成"完美"。
 * ============================================================================
 */
#ifndef RLCORE_DIAGNOSTICS_METRICS_H
#define RLCORE_DIAGNOSTICS_METRICS_H

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace RL {
namespace diagnostics {

/* ---------------------------------------------------------------------------
 *  小工具
 * ------------------------------------------------------------------------- */

inline bool finite(double v)
{
    return v == v && v != std::numeric_limits<double>::infinity() &&
           v != -std::numeric_limits<double>::infinity();
}

inline double safe(double v) { return finite(v) ? v : 0.0; }

/*
   ---- 根孩子的 Q, 换算到**根走棋方**视角 ----
   子节点存的是它自己走棋方视角的价值, 而子节点的走棋方就是根的对手 ⇒ 取负号。
   （漏掉负号会让"吃子"这类着法的 Q 整体反号；诊断层如果再犯一次，就会指着一个
   不存在的病去修。）
*/
inline double qForParent(double childTotalValue, int childVisits)
{
    if (childVisits <= 0) {
        return 0.0;
    }
    return safe(-childTotalValue / (double)childVisits);
}

/* ---------------------------------------------------------------------------
 *  1. 纯数学指标（全部可手算验证）
 * ------------------------------------------------------------------------- */

/* 归一化分布的香农熵（nats）。全 0 分布 -> 0（不是 NaN）："没访问" ≠ "均匀访问" */
inline double entropy(const std::vector<double> &p)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); i++) {
        if (p[i] > 0.0) { sum += p[i]; }
    }
    if (sum <= 0.0) {
        return 0.0;
    }
    double h = 0.0;
    for (std::size_t i = 0; i < p.size(); i++) {
        if (p[i] > 0.0) {
            const double q = p[i] / sum;
            h -= q * std::log(q);
        }
    }
    return safe(h);
}

/* CE(t, p) = -Σ t_i·ln p_i（只累加 t_i > 0）。p_i 用 1e-12 兜底，避免 inf 拉爆纵轴 */
inline double crossEntropy(const std::vector<double> &t, const std::vector<double> &p)
{
    const std::size_t n = (t.size() < p.size()) ? t.size() : p.size();
    const double kFloor = 1e-12;
    double ce = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        if (t[i] <= 0.0) { continue; }
        const double pi = (p[i] > kFloor) ? p[i] : kFloor;
        ce -= t[i] * std::log(pi);
    }
    return safe(ce);
}

/* KL(t || p) = Σ t_i·ln(t_i / p_i) */
inline double klDivergence(const std::vector<double> &t, const std::vector<double> &p)
{
    const std::size_t n = (t.size() < p.size()) ? t.size() : p.size();
    const double kFloor = 1e-12;
    double kl = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        if (t[i] <= 0.0) { continue; }
        const double pi = (p[i] > kFloor) ? p[i] : kFloor;
        kl += t[i] * std::log(t[i] / pi);
    }
    if (kl < 0.0) {
        kl = 0.0;   /* 浮点误差可能给 -1e-17；KL 不会为负 */
    }
    return safe(kl);
}

/* 总体方差（除以 n） */
inline double variance(const std::vector<double> &x)
{
    const std::size_t n = x.size();
    if (n == 0) {
        return 0.0;
    }
    double m = 0.0;
    for (std::size_t i = 0; i < n; i++) { m += x[i]; }
    m /= (double)n;
    double s = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const double d = x[i] - m;
        s += d * d;
    }
    return safe(s / (double)n);
}

/*
   Explained Variance = 1 - Var(z - v) / Var(z)

   value 头最重要的单一指标：MSE 会随目标尺度变化，而 EV 是无量纲的 ——
   "比'永远预测均值'好多少"。EV < 0 表示还不如常数预测（典型根因是符号翻错）。
   Var(z) == 0 时返回 0（无定义，**不能**报成 1）。
*/
inline double explainedVariance(const std::vector<double> &z, const std::vector<double> &v)
{
    const std::size_t n = (z.size() < v.size()) ? z.size() : v.size();
    if (n == 0) {
        return 0.0;
    }
    std::vector<double> zz(z.begin(), z.begin() + (std::ptrdiff_t)n);
    std::vector<double> vv(v.begin(), v.begin() + (std::ptrdiff_t)n);
    const double vz = variance(zz);
    if (vz <= 1e-12) {
        return 0.0;
    }
    std::vector<double> r(n, 0.0);
    for (std::size_t i = 0; i < n; i++) { r[i] = zz[i] - vv[i]; }
    return safe(1.0 - variance(r) / vz);
}

/*
   变异系数 CV = std / mean。用途：MoE 专家负载均衡。
   CV ≈ 0 = 专家被均匀使用；CV 很大 = 路由塌到少数专家（实测过 `[0,0,542,98]`，有专家
   从不被选中）。mean == 0 时返回 0。
*/
inline double coefficientOfVariation(const std::vector<double> &x)
{
    const std::size_t n = x.size();
    if (n == 0) {
        return 0.0;
    }
    double m = 0.0;
    for (std::size_t i = 0; i < n; i++) { m += x[i]; }
    m /= (double)n;
    if (std::fabs(m) <= 1e-12) {
        return 0.0;
    }
    return safe(std::sqrt(variance(x)) / std::fabs(m));
}

/*
   ---- 价值校准 ----
   把预测值 v 分桶，看每个桶里**实际结果 z 的均值**。完美校准时两者相等。
   比 MSE 有用之处：MSE 只说"平均差多少"，校准说"**往哪个方向偏**"。
*/
struct CalibBucket
{
    double vLo = 0.0;
    double vHi = 0.0;
    double predMean = 0.0;
    double actualMean = 0.0;
    int n = 0;
};

/* 按 v ∈ [-1,1] 等宽分桶；nBuckets <= 0 时用 10 */
inline std::vector<CalibBucket> calibration(const std::vector<double> &v,
                                            const std::vector<double> &z, int nBuckets = 10)
{
    if (nBuckets <= 0) {
        nBuckets = 10;
    }
    std::vector<CalibBucket> out((std::size_t)nBuckets);
    const double width = 2.0 / (double)nBuckets;
    for (int b = 0; b < nBuckets; b++) {
        out[(std::size_t)b].vLo = -1.0 + width * (double)b;
        out[(std::size_t)b].vHi = out[(std::size_t)b].vLo + width;
    }
    const std::size_t n = (v.size() < z.size()) ? v.size() : z.size();
    for (std::size_t i = 0; i < n; i++) {
        double x = v[i];
        if (!finite(x)) {
            continue;
        }
        if (x < -1.0) { x = -1.0; }
        if (x > 1.0) { x = 1.0; }
        int b = (int)((x + 1.0) / width);
        if (b < 0) { b = 0; }
        if (b >= nBuckets) { b = nBuckets - 1; }
        CalibBucket &bk = out[(std::size_t)b];
        bk.n++;
        bk.predMean += x;
        bk.actualMean += z[i];
    }
    for (int b = 0; b < nBuckets; b++) {
        CalibBucket &bk = out[(std::size_t)b];
        if (bk.n > 0) {
            bk.predMean /= (double)bk.n;
            bk.actualMean /= (double)bk.n;
        }
    }
    return out;
}

/* 校准误差 = 各桶 |预测均值 − 实际均值| 按样本数加权平均（0 = 完美） */
inline double calibrationError(const std::vector<CalibBucket> &buckets)
{
    double num = 0.0;
    int tot = 0;
    for (std::size_t i = 0; i < buckets.size(); i++) {
        if (buckets[i].n <= 0) {
            continue;
        }
        num += std::fabs(buckets[i].predMean - buckets[i].actualMean) * (double)buckets[i].n;
        tot += buckets[i].n;
    }
    if (tot <= 0) {
        return 0.0;
    }
    return safe(num / (double)tot);
}

/* ---------------------------------------------------------------------------
 *  1b. "价值评估曲线"的 z 口径（三种，各有其存在理由）
 * ---------------------------------------------------------------------------
 *
 *  共同前提：V 是**走子方视角**的估值；z 也必须是同一视角。
 *  `mover[i]` = 第 i 手是谁走的（0 = 先手方，1 = 后手方；具体哪一方由调用方定义）。
 */

/* 口径 1：终局胜负（±1 / 0）。三家口径里最"无偏"，但只有三个取值 */
inline void zFromGameResult(const std::vector<double> &v, const std::vector<int> &mover,
                            int winner, std::vector<double> &zOut)
{
    zOut.clear();
    const std::size_t n = (v.size() < mover.size()) ? v.size() : mover.size();
    zOut.reserve(n);
    for (std::size_t i = 0; i < n; i++) {
        if (winner < 0) {
            zOut.push_back(0.0);   /* 和棋：双方都是 0 */
        } else {
            zOut.push_back((mover[i] == winner) ? 1.0 : -1.0);
        }
    }
}

/*
 *  口径 2：**本局累计的学习口径回报**（未打折）。
 *
 *  为什么需要它：胜负口径的 z 只有三个取值，当被采样的那些手"结果符号全一样"时
 *  Var(z) = 0 ⇒ EV 无定义 ⇒ 曲线刻意不出点（那是对的）。但实测里这种情形很常见
 *  （只采到一边的手，而它一路输 ⇒ 全 −1 ⇒ 曲线永远空）。回报口径的 z 是连续量，
 *  几乎总有方差；而且它更贴近 critic 的训练目标（critic 学的就是这个回报）。
 *
 *  代价（实测过）：它与 V 不同源时**量级**可能差 10 倍 ⇒ EV 会被尺度差吃满
 *  （读到过 −24.3）。所以"跨口径"要看 `pearson`，不要只看 EV。
 */
inline void zFromGameReturns(const std::vector<double> &v, const std::vector<int> &mover,
                             double retFirst, double retSecond, std::vector<double> &zOut)
{
    zOut.clear();
    const std::size_t n = (v.size() < mover.size()) ? v.size() : mover.size();
    zOut.reserve(n);
    for (std::size_t i = 0; i < n; i++) {
        zOut.push_back((mover[i] == 0) ? retFirst : retSecond);
    }
}

/*
 *  口径 3（正牌标签）：**该手之后的折扣回报**（return-to-go），与 critic 训练用的 γ
 *  同口径 —— 它就是 critic 的目标本身。
 *
 *  参数：`stepRew[k]` = 第 k 手的即时奖励（**走子方视角**）；`mover[k]` = 红/黑；
 *        `sampleIdx` = 要算 z 的那些手的下标（只算了 V 的那些手）。
 *  输出：zOut 与 sampleIdx 一一对应，z = Σ_{k≥i} γ^(k−i)·stepRew[k]。
 */
inline void zFromDiscountedReturnToGo(const std::vector<double> &stepRew,
                                      const std::vector<int> &mover,
                                      const std::vector<int> &sampleIdx, double gamma,
                                      std::vector<double> &zOut)
{
    zOut.clear();
    const std::size_t n = (stepRew.size() < mover.size()) ? stepRew.size() : mover.size();
    zOut.reserve(sampleIdx.size());
    for (std::size_t s = 0; s < sampleIdx.size(); s++) {
        const int i0 = sampleIdx[s];
        if (i0 < 0 || (std::size_t)i0 >= n) {
            zOut.push_back(0.0);
            continue;
        }
        double g = 0.0;
        double disc = 1.0;
        for (std::size_t k = (std::size_t)i0; k < n; k++) {
            g += disc * stepRew[k];
            disc *= gamma;
        }
        zOut.push_back(g);
    }
}

/*
 *  皮尔逊相关系数 ρ(x, y) —— **尺度无关**的"同向性"读数。
 *
 *  为什么价值评估需要它：`explainedVariance` 是尺度敏感的（EV = 1 − Var(z−V)/Var(z)）。
 *  当 V 与 z 不同源（量级差 10 倍）时 EV 会被尺度差吃满（读到过 −24.3），看起来像
 *  "critic 烂到极点"，其实只是两个数不在同一尺度上。ρ 只看同向性：ρ>0 同向、
 *  ≈0 无区分度、<0 反了。
 *
 *  口径：任一序列方差为 0（或长度不足 2）时返回 0 —— 调用方必须**自己判方差**
 *  （与 `ValueDiag::zHasVariance` 同一纪律："无定义"不许伪装成 0）。
 */
inline double pearson(const std::vector<double> &x, const std::vector<double> &y)
{
    const std::size_t n = (x.size() < y.size()) ? x.size() : y.size();
    if (n < 2) {
        return 0.0;
    }
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        mx += x[i];
        my += y[i];
    }
    mx /= (double)n;
    my /= (double)n;
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if (sxx <= 1e-18 || syy <= 1e-18) {
        return 0.0;   /* 有常数序列 -> 相关系数无定义 */
    }
    const double r = sxy / std::sqrt(sxx * syy);
    if (r > 1.0) { return 1.0; }
    if (r < -1.0) { return -1.0; }
    return safe(r);
}

/* 追加进滚动窗口并把总量裁到 cap（FIFO）。窗口语义 = "最近这些手/这些局" */
inline void appendWindow(std::vector<double> &vWin, std::vector<double> &zWin,
                         const std::vector<double> &v, const std::vector<double> &z,
                         std::size_t cap)
{
    const std::size_t n = (v.size() < z.size()) ? v.size() : z.size();
    for (std::size_t i = 0; i < n; i++) {
        vWin.push_back(v[i]);
        zWin.push_back(z[i]);
    }
    if (cap > 0 && vWin.size() > cap) {
        const std::size_t drop = vWin.size() - cap;
        vWin.erase(vWin.begin(), vWin.begin() + (std::ptrdiff_t)drop);
        zWin.erase(zWin.begin(), zWin.begin() + (std::ptrdiff_t)drop);
    }
}

/* ============================================================================
 *  逐"点"的熵/KL 项（2026-12，搬自 `chinesechess/src/rl/util.hpp` 的
 *  `RL::entropy` / `Metrics::KL` / `Metrics::JS`）
 * ============================================================================
 *  与上面的**向量版**（`entropy(p)` / `crossEntropy` / `klDivergence`）区别：
 *    * 向量版：把整个分布一次算完（内部先归一）；
 *    * 下面这三个是**单点项**，调用方自己求和/平均 —— PPO 的熵奖励、逐动作 KL 都是这么用的。
 *  口径逐位照抄旧实现（`1e-7` 兜底、`log` 是 `std::log`），测试里逐位对拍。
 * ============================================================================ */

/* 单点的熵项：−p·ln(p + 1e-7)。
   ⚠ 旧实现里的 `1e-7` 是 **double** 字面量 ⇒ `p + 1e-7` 走 double、`std::log` 也是
   double 重载，最后才收回 float。这里是**逐位对拍**要求，不是笔误（用 `1e-7f` 会差 1 ulp）。 */
inline float entropyTerm(float p) { return (float)(-(double)p * std::log((double)p + 1e-7)); }

/* 单点的 KL 项：p·ln(p/q)（旧 `Metrics::KL`） */
inline float klTerm(float p, float q) { return p * std::log(p / q); }

/* Jensen-Shannon 散度（旧 `Metrics::JS`）：(KL(p‖r) + KL(q‖r))/2, r = (p+q)/2 */
inline float jensenShannon(float p, float q)
{
    const float r = (p + q) / 2.0f;
    return (klTerm(p, r) + klTerm(q, r)) / 2.0f;
}

}  // namespace diagnostics
}  // namespace RL

#endif  // RLCORE_DIAGNOSTICS_METRICS_H
