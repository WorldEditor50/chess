/*
 * ============================================================================
 *  rlcore/linalg/matops.h - 矩阵小工具与行/列操作 (L3, 迁移自 N-spirits LinAlg)
 * ============================================================================
 *
 *  与 N-spirits 的对应 (见 rlcore/docs/linalg_migration_from_nspirits_2026_12.md):
 *    * `eye / upTriangle / lowTriangle / trace / diag`: 语义照抄, 但**明确写死**:
 *      `upTriangle` 是**严格**上三角 (j > i, 不含对角线, 值 1.0), `lowTriangle` 是 j < i。
 *      做因果掩码时需要含对角线 → 用 `eye | upTriangle` (见测试用例);
 *    * 行/列操作: `exchangeRow/Col` (交换), `selectRow` (取一整行到出参),
 *      `copyRowInto` (把一行写进目标, 对应它的 embeddingRow)。
 *      都用 stride/视图实现, 不做 2-D 连续假设之外的额外拷贝 (目标是连续时零拷贝)。
 */
#ifndef RLCORE_LINALG_MATOPS_H
#define RLCORE_LINALG_MATOPS_H

#include <cstddef>
#include <stdexcept>
#include <string>

#include "data/tensor.h"
#include "linalg/reduce.h"   /* argmax()：one-hot 的位置来源，语义 = 首个最大值 */

namespace RL {
namespace linalg {

namespace detail {

inline void requireMat2D(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧");
    }
    if (t.rank() != 2) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 必须是 2 维");
    }
}

}  // namespace detail

/* n×n 单位阵 */
inline Tensor eye(int n)
{
    if (n <= 0) { throw std::invalid_argument("RL::linalg::eye: n 必须为正"); }
    Tensor I{n, n};
    I.fill(0.0f);
    for (int i = 0; i < n; ++i) { I.at(i, i) = 1.0f; }
    return I;
}

/* 严格上三角 (j > i 为 1, 其余 0) —— 因果掩码请用 eye | upTriangle */
inline Tensor upTriangle(int rows, int cols)
{
    if (rows <= 0 || cols <= 0) { throw std::invalid_argument("RL::linalg::upTriangle: 尺寸必须为正"); }
    Tensor x{rows, cols};
    x.fill(0.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = i + 1; j < cols; ++j) { x.at(i, j) = 1.0f; }
    }
    return x;
}

/* 严格下三角 (j < i 为 1) */
inline Tensor lowTriangle(int rows, int cols)
{
    if (rows <= 0 || cols <= 0) { throw std::invalid_argument("RL::linalg::lowTriangle: 尺寸必须为正"); }
    Tensor x{rows, cols};
    x.fill(0.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < i && j < cols; ++j) { x.at(i, j) = 1.0f; }
    }
    return x;
}

/* tr(x) —— 非方阵抛 invalid_argument (N-spirits 返回 -1, 我们选响亮失败) */
inline float trace(const Tensor &x)
{
    detail::requireMat2D(x, "trace 的 x");
    const int rows = x.shape()[0], cols = x.shape()[1];
    if (rows != cols) { throw std::invalid_argument("RL::linalg::trace: 必须是方阵"); }
    double acc = 0.0;
    for (int i = 0; i < rows; ++i) { acc += (double)x.at(i, i); }
    return (float)acc;
}

/* diag(v): (n,) 或 (n,1) -> (n,n) 对角阵 */
inline Tensor diag(const Tensor &v)
{
    if (!v.valid()) { throw std::logic_error("RL::linalg::diag: 空张量"); }
    if (v.device() != Device::CPU) { throw std::runtime_error("RL::linalg::diag: v 在设备侧"); }
    const int64_t n = v.numel();
    if (n <= 0) { throw std::invalid_argument("RL::linalg::diag: 空向量"); }
    Tensor d{static_cast<int>(n), static_cast<int>(n)};
    d.fill(0.0f);
    const float *p = v.data();
    for (int64_t i = 0; i < n; ++i) { d.at((int)i, (int)i) = p[i]; }
    return d;
}

/* 交换两行 / 两列 (原地) */
inline void exchangeRow(Tensor &x, int i1, int i2)
{
    detail::requireMat2D(x, "exchangeRow 的 x");
    if (!x.isContiguous()) { throw std::logic_error("RL::linalg::exchangeRow: x 必须连续"); }
    if (i1 == i2) { return; }
    const int cols = x.shape()[1];
    if (i1 < 0 || i1 >= x.shape()[0] || i2 < 0 || i2 >= x.shape()[0]) {
        throw std::out_of_range("RL::linalg::exchangeRow: 行下标越界");
    }
    float *p = x.data();
    float *r1 = p + (std::size_t)i1 * (std::size_t)cols;
    float *r2 = p + (std::size_t)i2 * (std::size_t)cols;
    for (int j = 0; j < cols; ++j) {
        const float t = r1[j];
        r1[j] = r2[j];
        r2[j] = t;
    }
}

inline void exchangeCol(Tensor &x, int j1, int j2)
{
    detail::requireMat2D(x, "exchangeCol 的 x");
    if (!x.isContiguous()) { throw std::logic_error("RL::linalg::exchangeCol: x 必须连续"); }
    if (j1 == j2) { return; }
    const int rows = x.shape()[0], cols = x.shape()[1];
    if (j1 < 0 || j1 >= cols || j2 < 0 || j2 >= cols) {
        throw std::out_of_range("RL::linalg::exchangeCol: 列下标越界");
    }
    float *p = x.data();
    for (int i = 0; i < rows; ++i) {
        float *row = p + (std::size_t)i * (std::size_t)cols;
        const float t = row[j1];
        row[j1] = row[j2];
        row[j2] = t;
    }
}

/* out = x 的第 i 行 (out 元素数 == cols; 覆盖写) */
inline void selectRow(Tensor &out, const Tensor &x, int i)
{
    detail::requireMat2D(x, "selectRow 的 x");
    const int cols = x.shape()[1];
    if (i < 0 || i >= x.shape()[0]) { throw std::out_of_range("RL::linalg::selectRow: 行下标越界"); }
    if (out.numel() != (int64_t)cols) {
        throw std::invalid_argument("RL::linalg::selectRow: out 的元素数应等于列数");
    }
    if (!out.isContiguous() || out.device() != Device::CPU) {
        throw std::logic_error("RL::linalg::selectRow: out 必须是连续的 CPU 张量");
    }
    const int r = x.rank();
    if (r != 2) { throw std::invalid_argument("RL::linalg::selectRow: x 必须是 2 维"); }
    float *o = out.data();
    for (int j = 0; j < cols; ++j) { o[j] = x.at(i, j); }
}

/* x 的第 i 行 = row 的值 (对应 N-spirits 的 embeddingRow; row 元素数 == cols) */
inline void copyRowInto(Tensor &x, int i, const Tensor &row)
{
    detail::requireMat2D(x, "copyRowInto 的 x");
    const int cols = x.shape()[1];
    if (i < 0 || i >= x.shape()[0]) { throw std::out_of_range("RL::linalg::copyRowInto: 行下标越界"); }
    if (row.numel() != (int64_t)cols) {
        throw std::invalid_argument("RL::linalg::copyRowInto: row 的元素数应等于列数");
    }
    if (!x.isContiguous() || x.device() != Device::CPU) {
        throw std::logic_error("RL::linalg::copyRowInto: x 必须是连续的 CPU 张量");
    }
    for (int j = 0; j < cols; ++j) { x.at(i, j) = row.flat()[j]; }
}

/* ============================================================================
 *  2026-12：one-hot（搬自 `chinesechess/src/rl/util.hpp` 的 `RL::onehot`）
 * ============================================================================
 *  旧口径：`Tensor xo = zeros(xi.shape()); int k = argmax(xi); xo[k] = 1;`
 *  —— "**argmax 位置置 1**"，不是"把 xi 当概率再采样"。并列时 `argmax` 取**首个**
 *  最大值（见 `reduce.h`），所以 one-hot 位也取首个。
 * ============================================================================ */

/* 返回与 xi 同形状的 one-hot 张量（argmax 位置为 1） */
inline Tensor onehotOf(const Tensor &xi)
{
    if (!xi.valid()) { throw std::logic_error("RL::linalg::onehotOf: 空张量"); }
    if (!xi.isContiguous()) { throw std::logic_error("RL::linalg::onehotOf: xi 必须连续"); }
    Tensor xo = Tensor::zeros(xi.shape());
    xo.flat()[argmax(xi)] = 1.0f;
    return xo;
}

/* 出参版：把 one-hot 写进 out（形状必须与 xi 相同；覆盖写） */
inline void onehotTo(Tensor &out, const Tensor &xi)
{
    if (!xi.valid()) { throw std::logic_error("RL::linalg::onehotTo: 空张量"); }
    if (!xi.isContiguous()) { throw std::logic_error("RL::linalg::onehotTo: xi 必须连续"); }
    if (!out.valid() || !out.isContiguous()) {
        throw std::logic_error("RL::linalg::onehotTo: out 必须连续");
    }
    if (out.numel() != xi.numel()) {
        throw std::invalid_argument("RL::linalg::onehotTo: out 与 xi 元素数不符");
    }
    out.fill(0.0f);
    out.flat()[argmax(xi)] = 1.0f;
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_MATOPS_H
