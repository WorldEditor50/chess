/*
 * ============================================================================
 *  rlcore/facilities/grad_check.h - 中心差分核对梯度的公共工具（闸门基础设施）
 * ============================================================================
 *
 *  为什么要有这个头文件
 *  -------------------
 *  本仓库的梯度闸门散在十几个测试里，每个都自己写一遍
 *  "(L(+eps) − L(−eps)) / (2eps)"，于是踩过两类反复出现的坑：
 *
 *   1. **扰动放在 float 域**：`p[i] = p0 + (float)eps` 之后真实步长是**量化过的**，
 *      除以 `2*eps`（名义步长）会凭空引入 ~1e-3 的假误差。本实现改成
 *      `step = (float)(p0+eps) − (float)(p0−eps)`，**用真实步长做分母**，
 *      量化误差被精确消掉（见 Report::stepAtWorst）。
 *   2. **只报一个 max|Δ|**：看不出"哪一点错、错成什么样"。规则 4 要求打印
 *      **最坏点的自变量 + 两侧的值**，所以 Report 里存了 worstIndex / 两侧值 / 实际步长，
 *      `printReport()` 一次把它们打出来。
 *
 *  口径约定
 *  --------
 *  * 判据用**相对误差**：`|解析 − 差分| / max(|解析|, |差分|, denomFloor)`。
 *    分母有下限，所以"真值接近 0"的坐标不会把读数放大成噪声（这类假警报在本仓库
 *    真实发生过：掩码外恒为 0 的梯度）。
 *  * 参照实现必须是**独立路径**（规则 4）：本头文件只负责"差分这一侧"，
 *    调用方给解析梯度，差分由这里算 —— 两边不共用同一段数学代码。
 *  * `eps` 要**远大于** float 的间距（参数 ~1 时间距 ~6e-8）：常用 1e-6（双域损失）
 *    或 1e-3（float 域激活）。太小会撞舍入，太大撞截断 ——
 *    `test_rlcore_gradcheck.cpp` 把这条量出来（闸门 [D]）。
 */
#ifndef RLCORE_FACILITIES_GRAD_CHECK_H
#define RLCORE_FACILITIES_GRAD_CHECK_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace RL {
namespace facilities {
namespace grad {

/* 一次核对的结果。`ok()` 只看 relative 判据，绝对误差/实际步长供打印。 */
struct Report
{
    int64_t checked = 0;          /* 实际扰动的坐标数 */
    double eps = 0.0;             /* 名义步长（调用方给的） */
    double tol = 1.0e-3;          /* 相对误差判据 */
    double denomFloor = 1.0e-8;   /* 相对误差分母的下限 */
    /* ⚠ 初值必须是 **< 0**：若取 0，则"解析与差分完全相等(rel=0)"时
       `rel > worstRel` 恒不成立 ⇒ worstIndex 停在 −1，规则 4 要求的"最坏点坐标"
       就打印不出来（本仓库的闸门真实踩过这一条）。 */
    double worstRel = -1.0;       /* 最坏相对误差 */
    double worstAbs = 0.0;        /* 最坏绝对误差（信息用，不参与判据） */
    int64_t worstIndex = -1;      /* 最坏点坐标（标量核对时是 0） */
    double analyticAtWorst = 0.0; /* 最坏点的解析值 */
    double numericAtWorst = 0.0;  /* 最坏点的差分值 */
    double stepAtWorst = 0.0;     /* 最坏点的**实际**步长（float 量化之后） */

    bool ok() const { return worstRel <= tol; }
};

namespace detail {

inline double relError(double analytic, double numeric, double denomFloor)
{
    double denom = std::fabs(analytic);
    if (std::fabs(numeric) > denom) { denom = std::fabs(numeric); }
    if (denom < denomFloor) { denom = denomFloor; }
    return std::fabs(analytic - numeric) / denom;
}

/* 把单个坐标按 ±eps 扰动后测中心差分；返回差分值，*stepOut 是**实际**步长。
   ⚠ 退化情形必须显式判死：eps 小于 float 间距时两端点会舍入到**同一个 float**，
   此时 L(+eps) == L(−eps) ⇒ 差分 0/0 = NaN，而 `NaN > worstRel` 恒为 false ——
   不设防的闸门会把这种情况报成"完美一致"。这里返回 NaN 并让调用方按病理情形处理。 */
template <class LossFn>
inline double centralDiffAt(float *params, int64_t i, LossFn &loss, double eps,
                            double *stepOut)
{
    const float original = params[i];
    const float hi = (float)((double)original + eps);
    const float lo = (float)((double)original - eps);
    const double step = (double)hi - (double)lo;   /* 真实步长（去 float 量化） */
    *stepOut = step;
    if (!(step > 0.0)) {
        return std::nan("");
    }
    params[i] = hi;
    const double lPlus = loss();
    params[i] = lo;
    const double lMinus = loss();
    params[i] = original;
    return (lPlus - lMinus) / step;
}

/* 病理步长（0 或负）记为"确定不通过"，而不是留给 NaN 去比大小。 */
constexpr double kPathologicalRel = 1.0e9;

inline void recordWorst(Report &r, int64_t i, double analytic, double numeric, double step)
{
    if (!(step > 0.0)) {
        r.worstRel = kPathologicalRel;
        r.worstIndex = i;
        r.analyticAtWorst = analytic;
        r.numericAtWorst = numeric;
        r.stepAtWorst = step;
        return;
    }
    const double rel = relError(analytic, numeric, r.denomFloor);
    if (rel > r.worstRel) {
        r.worstRel = rel;
        r.worstIndex = i;
        r.analyticAtWorst = analytic;
        r.numericAtWorst = numeric;
        r.stepAtWorst = step;
    }
    const double absErr = std::fabs(analytic - numeric);
    if (absErr > r.worstAbs) { r.worstAbs = absErr; }
}

}  // namespace detail

/* 病理步长（≈ 0）时填进 worstRel 的值。调用方看到它就该知道"这条闸门根本没测出东西"，
   而不是"读数很大但可能只是判据太紧"。 */
constexpr double kPathologicalRel = detail::kPathologicalRel;

/*
 * 核对一个**float 参数向量**上的梯度：解析梯度由调用方给，差分在这里算。
 *
 *   params    : 参数（float，函数内临时改动并**恢复**原值）
 *   analytic  : 解析梯度，长度 n
 *   n         : 坐标数
 *   loss      : 返回 double 的标量损失（从 params 的当前内容重算）
 *   eps       : 名义步长（实际步长取量化后的值，见文件头第 1 条）
 *   tol       : 相对误差判据
 *   stride    : >1 时等距抽样（长向量省时间）；1 = 逐坐标全查
 *   denomFloor: 相对误差分母下限
 */
template <class LossFn>
inline Report checkVector(float *params, const float *analytic, int64_t n, LossFn loss,
                          double eps = 1.0e-6, double tol = 1.0e-3, int64_t stride = 1,
                          double denomFloor = 1.0e-8)
{
    Report r;
    r.eps = eps;
    r.tol = tol;
    r.denomFloor = denomFloor;
    if (n <= 0 || stride < 1) { return r; }
    for (int64_t i = 0; i < n; i += stride) {
        double step = 0.0;
        const double numeric = detail::centralDiffAt(params, i, loss, eps, &step);
        ++r.checked;
        detail::recordWorst(r, i, (double)analytic[i], numeric, step);
    }
    return r;
}

/*
 * 核对**标量函数**的导数：activations 全是 `float f(float)` + `float df(...)` 的形态。
 * `dfAtX` 由调用方包一层（df(y) 与 df(x) 两种签名在 rl/activate.h 里都存在，
 * 见该文件：Tanh/Sigmoid 收 y，Mish/XTanh 收 x —— 包错就是"拿错的自变量做差分"，
 * 闸门会立刻报出来，所以这两类必须分别核对）。
 */
inline Report checkScalar(float x0, float (*f)(float), float (*dfAtX)(float),
                          double eps = 1.0e-3, double tol = 1.0e-2)
{
    Report r;
    r.eps = eps;
    r.tol = tol;
    /* 位置见文件名: 这里只有一个坐标，把"最坏点"记成 x0 本身，打印时用得到。 */
    float params[1] = {x0};
    auto loss = [&]() -> double { return (double)f(params[0]); };
    double step = 0.0;
    const double numeric = detail::centralDiffAt(params, 0, loss, eps, &step);
    r.checked = 1;
    detail::recordWorst(r, 0, (double)dfAtX(x0), numeric, step);
    return r;
}

/* 单个坐标的中心差分（公开版本）：需要自己聚合时用（例如"逐坐标与另一段实现比对"）。
   `stepOut` 返回**实际**步长；步长退化时返回 NaN，调用方必须自己判（见
   `detail::kPathologicalRel` 的说明：不判的话 NaN 会伪装成"一致"）。 */
template <class LossFn>
inline double numericAt(float *params, int64_t i, LossFn &loss, double eps, double *stepOut)
{
    return detail::centralDiffAt(params, i, loss, eps, stepOut);
}

/* 规则 4 的打印形态：一行跑完"哪一点 / 解析值 / 差分值 / 判据"。
   `worstRel < 0` 只可能出现在"结论恰好为 0 差"被初值挡住的情况下（正常已由
   Report 的初值处理），这里做一次兜底显示。 */
inline void printReport(const char *name, const Report &r, double x = 0.0, bool hasX = false)
{
    if (r.checked == 0) {
        std::printf("  [SKIP] %s：没有坐标被核对\n", name);
        return;
    }
    const double rel = (r.worstRel < 0.0) ? 0.0 : r.worstRel;
    if (hasX) {
        std::printf("  %s %s 最坏点 x=%.6f：解析=%.9g 差分=%.9g (相对误差 %.3e, 判据 %.1e)\n",
                    r.ok() ? "[ok]  " : "[FAIL]", name, x, r.analyticAtWorst,
                    r.numericAtWorst, rel, r.tol);
    } else {
        std::printf("  %s %s 最坏点 i=%lld：解析=%.9g 差分=%.9g (相对误差 %.3e, 判据 %.1e)\n",
                    r.ok() ? "[ok]  " : "[FAIL]", name, (long long)r.worstIndex,
                    r.analyticAtWorst, r.numericAtWorst, rel, r.tol);
    }
}

}  // namespace grad
}  // namespace facilities
}  // namespace RL

#endif  // RLCORE_FACILITIES_GRAD_CHECK_H
