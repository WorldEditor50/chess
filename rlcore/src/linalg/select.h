/*
 * ============================================================================
 *  rlcore/linalg/select.h - 两个"选择类"算子: 掩码受限的 argmax + 逐行 gather
 * ============================================================================
 *
 *  为什么单独一个头: DQN 家族的 argmax 动作、MoE 的 top-k、以及"按选择结果把值/
 *  行搬出来"的展平路径，都需要**同一套**并列与越界口径。散在各处就会出现"这里
 *  并列取小、那里并列取大"的静默分歧（`layers::Moe::selectTopK` 用的是严格 `>`
 *  ⇒ 并列取小下标，见 layers/moe.h 的注释）。本头把它们钉死在一处:
 *  数值算子一律是 `RL::linalg` 的自由函数，**不往 `Tensor` 加成员**（规则 9）。
 *
 *  ----------------------------------------------------------------------------
 *  `maskedArgmaxTo(out, scores, mask)` —— 每行"掩码内最大者"的下标
 *  ----------------------------------------------------------------------------
 *  语义（全部是可对拍的口径，不是实现细节）:
 *    * `scores` 必须 2 维 `(R, C)`；`out` 由调用方给，长度 **R**（本函数不分配）；
 *    * 掩码判据是 **`mask > 0.5f`**（与 `linalg::maskedSoftmaxTo` 和
 *      `facilities::MaskBits::fromMask` 的"合法"判据一致；0/1 掩码下它就等价于
 *      "非零"—— 0.5 这个门槛是为了让"伪 1"（0.4999）不被当成合法动作）;
 *    * `mask` 的形状可以是 `(R, C)`（逐行掩码）、`(1, C)` 或 `(C,)`（整批共用一套
 *      掩码 —— 同一局面反复选动作的常态）；其它形状**响亮抛** `invalid_argument`
 *      （形状不同就是编程错误，静默按 0 补会把"忘了填掩码"变成"全非法"）；
 *    * **并列取最小下标**: 严格 `>` 才更新（与 `reduce.h::argmax` 及
 *      `layers::Moe::selectTopK` 同口径）；
 *    * NaN 的口径由 `>` 唯一决定: 它只有在成为该行**首个合法列**时才会胜出
 *      （`v > NaN` 恒假 ⇒ 之后任何合法列都赢不了它）。这与 `reduce.h::argmax`
 *      逐位同口径 —— NaN 本来就不该出现在 scores 里，这里只保证"行为被钉死"，
 *      不假装能修它；
 *    * 一行里一个合法列都没有（"全掩"）⇒ `out[r] = -1`，于是调用方**区分得出**
 *      "全掩"与"最大者恰好在下标 0"；
 *    * 返回 `true` = **每一行**都选出了下标；`false` = 至少有一行是全掩
 *      （那些行的 `out` 是 -1）。返回值不是错误码: 全掩是合法输入（无可走着的
 *      局面真实存在），调用方自己决定是跳过、还是当 terminal 处理。
 *
 *  ----------------------------------------------------------------------------
 *  `gatherRowsTo(out, src, idx, invalidRows)` —— 逐行"取第 idx[r] 个元素"
 *  ----------------------------------------------------------------------------
 *  ⚠ **口径（二选一里我选了"逐行取标量"，并额外支持"整行复制"，都写在下面）**:
 *  记号 `out[r] = src[r][idx[r]]` 有歧义（`out[r]` 是行还是元素），所以这里按
 *  **`out` 的秩**把两种读法都定义清楚，且**没有第三种**:
 *
 *    1. **`out` 是 1 维、元素数 = R（默认口径，torch.gather(dim=1, idx) 同义）**
 *           `out[r] = src[r][idx[r]]`            —— 每行取**一个标量**
 *       这是 DQN 目标里"从 (B, A) 的 Q 值里取出所选动作的值"那种用法。
 *    2. **`out` 是 2 维、形状与 `src` 相同**
 *           `out[r][j] = src[r][idx[r]]  (对所有 j)` —— 每行取**一个元素铺满整行**
 *       这是"把选中项摊成一行"的用法（例如把某个动作的嵌入铺开）。
 *
 *  负下标 / 越界的口径（两种读法完全一致）:
 *    * `idx[r] < 0` —— 视为**合法哨兵**（正是 `maskedArgmaxTo` 的 -1）。该行
 *      **置 0**（读法 1 是那一个元素，读法 2 是整行）并**继续处理后面的行**，
 *      这种行的个数写进出参 `invalidRows`（可为 nullptr），且函数返回 `false`。
 *      理由: 负下标是"这一行没有选择"的正常结果，不是错误 —— 抛异常会让"全掩行"
 *      这条正常路径没法用；而静默置 0 不告诉调用方又变成"读到了假数据"。所以是
 *      "置 0 + 计数 + 返回值"三件套: 不中断，但看得见。
 *    * `idx[r] >= C` —— 这是**编程错误**（`maskedArgmaxTo` 永远不会产出这种值），
 *      直接抛 `std::out_of_range`；不为越界读提供任何静默兜底。
 *
 *  布局: `src` 必须 2 维、CPU（可以是任意 stride 的视图，逐个按 stride 取）；
 *  `out` 必须连续、CPU，且**不能与 `src` 共用 storage**（否则会边写边读）。
 *  元素搬运是纯 memcpy/标量读，不做任何数值运算。
 * ============================================================================
 */
#ifndef RLCORE_LINALG_SELECT_H
#define RLCORE_LINALG_SELECT_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "data/tensor.h"

namespace RL {
namespace linalg {

namespace detail {

inline void requireSelectable2D(const Tensor &t, const char *what)
{
    if (!t.valid()) { throw std::logic_error(std::string("RL::linalg: ") + what + " 是空张量"); }
    if (t.device() != Device::CPU) {
        throw std::runtime_error(std::string("RL::linalg: ") + what + " 在设备侧; 先 to(Device::CPU)");
    }
    if (t.rank() != 2) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 必须是 2 维 (rank=" +
                                   std::to_string(t.rank()) + ")");
    }
}

inline void requireNonEmpty(const Tensor &t, const char *what)
{
    if (t.numel() <= 0) {
        throw std::invalid_argument(std::string("RL::linalg: ") + what + " 元素数为 0");
    }
}

}  // namespace detail

/*
 *  逐行"掩码内最大者"的下标。见文件头的完整口径。
 *  返回 true = 每行都选出了下标; false = 至少有一行全掩（`out[r] == -1`）。
 */
inline bool maskedArgmaxTo(int *out, const Tensor &scores, const Tensor &mask)
{
    if (out == nullptr) { throw std::invalid_argument("RL::linalg::maskedArgmaxTo: out 为空指针"); }
    detail::requireSelectable2D(scores, "maskedArgmaxTo 的 scores");
    detail::requireNonEmpty(scores, "maskedArgmaxTo 的 scores");
    if (!mask.valid()) { throw std::logic_error("RL::linalg::maskedArgmaxTo: mask 是空张量"); }
    if (mask.device() != Device::CPU) {
        throw std::runtime_error("RL::linalg::maskedArgmaxTo: mask 在设备侧; 先 to(Device::CPU)");
    }

    const int rows = scores.shape()[0];
    const int cols = scores.shape()[1];

    /* 掩码形状: (R,C) 逐行 / (1,C) 或 (C,) 整批共用 */
    bool rowBroadcast = false;
    if (mask.rank() == 1) {
        rowBroadcast = true;
    } else if (mask.rank() == 2) {
        rowBroadcast = (mask.shape()[0] == 1);
    } else {
        throw std::invalid_argument("RL::linalg::maskedArgmaxTo: mask 必须是 1 维或 2 维 (rank=" +
                                    std::to_string(mask.rank()) + ")");
    }
    const int maskCols = (mask.rank() == 1) ? mask.shape()[0] : mask.shape()[1];
    if (maskCols != cols) {
        throw std::invalid_argument("RL::linalg::maskedArgmaxTo: mask 的列数 " +
                                    std::to_string(maskCols) + " != scores 的列数 " +
                                    std::to_string(cols));
    }
    if (!rowBroadcast && mask.shape()[0] != rows) {
        throw std::invalid_argument("RL::linalg::maskedArgmaxTo: 逐行 mask 的行数 " +
                                    std::to_string(mask.shape()[0]) + " != scores 的行数 " +
                                    std::to_string(rows) + "（整批共用一套掩码请传 (1,C) 或 (C,)）");
    }

    const bool maskIsVec = (mask.rank() == 1);
    bool everyRow = true;
    for (int r = 0; r < rows; ++r) {
        const int mr = rowBroadcast ? 0 : r;
        int best = -1;
        float bestV = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float mk = maskIsVec ? mask.at(c) : mask.at(mr, c);
            if (!(mk > 0.5f)) { continue; }
            const float v = scores.at(r, c);
            if (best < 0 || v > bestV) {   /* 严格 `>` ⇒ 并列取最小下标 */
                bestV = v;
                best = c;
            }
        }
        out[r] = best;                     /* -1 = 该行全掩 */
        if (best < 0) { everyRow = false; }
    }
    return everyRow;
}

/*
 *  逐行 gather。两种读法由 `out` 的秩决定（见文件头）:
 *    * `out` 1 维、元素数 = R  ⇒ `out[r] = src[r][idx[r]]`（每行取一个标量）；
 *    * `out` 2 维、形状同 src ⇒ `out[r][j] = src[r][idx[r]]`（每行取的元素铺满整行）。
 *  `idx[r] < 0` ⇒ 该行置 0、计入 `invalidRows`、返回 false；
 *  `idx[r] >= C` ⇒ 抛 `std::out_of_range`（编程错误，不做静默兜底）。
 */
inline bool gatherRowsTo(Tensor &out, const Tensor &src, const int *idx, int *invalidRows = nullptr)
{
    if (idx == nullptr) { throw std::invalid_argument("RL::linalg::gatherRowsTo: idx 为空指针"); }
    detail::requireSelectable2D(src, "gatherRowsTo 的 src");
    detail::requireNonEmpty(src, "gatherRowsTo 的 src");
    if (!out.valid()) { throw std::logic_error("RL::linalg::gatherRowsTo: out 是空张量"); }
    if (out.device() != Device::CPU) {
        throw std::runtime_error("RL::linalg::gatherRowsTo: out 在设备侧");
    }

    const int rows = src.shape()[0];
    const int cols = src.shape()[1];

    const bool scalarMode = (out.rank() == 1);   /* 读法 1 */
    if (scalarMode) {
        if (out.numel() != (int64_t)rows) {
            throw std::invalid_argument(
                "RL::linalg::gatherRowsTo: 1 维 out 的元素数 " +
                std::to_string((long long)out.numel()) + " 必须等于 src 的行数 " +
                std::to_string(rows));
        }
    } else {
        if (out.rank() != 2) {
            throw std::invalid_argument("RL::linalg::gatherRowsTo: out 必须是 1 维或 2 维 (rank=" +
                                        std::to_string(out.rank()) + ")");
        }
        if (out.shape()[0] != rows || out.shape()[1] != cols) {
            throw std::invalid_argument(
                "RL::linalg::gatherRowsTo: 2 维 out 的形状必须与 src 相同 (out=[" +
                std::to_string(out.shape()[0]) + "," + std::to_string(out.shape()[1]) + "] src=[" +
                std::to_string(rows) + "," + std::to_string(cols) + "])");
        }
    }
    if (!out.isContiguous()) {
        throw std::invalid_argument("RL::linalg::gatherRowsTo: out 必须连续; 先 contiguous()");
    }
    if (out.sharesStorageWith(src)) {
        throw std::invalid_argument("RL::linalg::gatherRowsTo: out 与 src 共用同一块 buffer "
                                    "(边写边读 ⇒ 结果依赖行序)");
    }

    float *o = out.data();
    const float *s = src.data();
    const std::ptrdiff_t srcRowStride = src.stride()[0];   /* src 可以是任意 stride 的视图 */
    const std::ptrdiff_t srcColStride = src.stride()[1];
    const std::ptrdiff_t outRowStride = scalarMode ? 1 : (std::ptrdiff_t)cols;

    int invalid = 0;
    for (int r = 0; r < rows; ++r) {
        const int k = idx[r];
        float *dst = o + (std::ptrdiff_t)r * outRowStride;
        if (k < 0) {   /* 合法哨兵: 置 0 并继续 */
            if (scalarMode) {
                *dst = 0.0f;
            } else {
                std::memset(dst, 0, (std::size_t)cols * sizeof(float));
            }
            ++invalid;
            continue;
        }
        if (k >= cols) {
            throw std::out_of_range("RL::linalg::gatherRowsTo: 第 " + std::to_string(r) +
                                    " 行的 idx " + std::to_string(k) + " >= 列数 " +
                                    std::to_string(cols) + "（-1 是唯一的合法负哨兵）");
        }
        const float *pick = s + (std::ptrdiff_t)r * srcRowStride + (std::ptrdiff_t)k * srcColStride;
        if (scalarMode) {
            *dst = *pick;
        } else {
            /* 读法 2: 一个元素铺满整行（**不是**把一行连续搬过来 —— 那是另一种算子） */
            const float v = *pick;
            for (int j = 0; j < cols; ++j) { dst[j] = v; }
        }
    }
    if (invalidRows != nullptr) { *invalidRows = invalid; }
    return invalid == 0;
}

}  // namespace linalg
}  // namespace RL

#endif  // RLCORE_LINALG_SELECT_H
