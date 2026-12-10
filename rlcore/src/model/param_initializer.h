/*
 * ============================================================================
 *  rlcore/model/param_initializer.h - 参数初始化器（唯一一份 LCG）
 * ============================================================================
 *
 *  为什么需要这个模块：同一个 `state = state*1664525 + 1013904223` 的 LCG 循环被
 *  抄在 **11 处**（linear / moe / token_moe / conv ×2 / seq_transformer /
 *  transformer_encoder / gru / lstm / mamba / ssm），Xavier 的 `sqrt(6/(fanIn+fanOut))`
 *  也各写一遍。新增一层就要再抄一次 —— 这是"实现细节糅在一起"的典型。
 *
 *  本模块只做一件事：把**同一个序列**做成一组小函数，调用点把 `scale`（或 lo/hi）
 *  和**已解析的种子**传进来。注意两点，都是为了"默认路径逐位不变"：
 *
 *    1. **状态由调用方持有并按引用推进**（`Lcg&`），因为有些层要在同一条序列里交错取数
 *       （例如 SSM 的 A 对角用 `0.95+0.04·u`、非对角用 `0.02·(2u−1)`），一次性函数
 *       会改变抽取顺序 ⇒ 数值全变。
 *    2. **种子的解析（`seed ? seed : 默认值`）留在调用点**：各层的默认种子不同
 *       （`0x1234567` / `0x51ED270B` / `0x6D2B79F5` …），收进这里反而会掩盖差异。
 *
 *  验收：`test_rlcore_model.cpp` 读 `test/data/init_pins.txt`（**重构之前**由旧代码
 *  生成的夹具）逐字节比对 —— 这就是"逐位不变"的证据。
 * ============================================================================
 */
#ifndef RLCORE_MODEL_PARAM_INITIALIZER_H
#define RLCORE_MODEL_PARAM_INITIALIZER_H

#include <cmath>
#include <cstdint>

#include "data/tensor.h"

namespace RL {
namespace init {

/* LCG 状态（就是那个 unsigned，取个名字让调用点自解释） */
using Lcg = unsigned;

/* 推进一步并返回 [0,1) 的均匀数。整个仓库只有这一处实现这个常数。 */
inline float nextUnit(Lcg &s)
{
    s = s * 1664525u + 1013904223u;
    return (float)((s >> 8) & 0xFFFFFF) / 16777216.0f;
}

/* t 的每个元素 = (2u−1)·scale（对称均匀；Xavier 与各层的小尺度初始化都用它） */
inline void uniformSymmetric(Tensor &t, float scale, Lcg &s)
{
    float *p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) {
        const float u = nextUnit(s);
        p[i] = (u * 2.0f - 1.0f) * scale;
    }
}

/* t 的每个元素 = lo + (hi−lo)·u（区间均匀；门控/偏置的常用形式） */
inline void uniformRange(Tensor &t, float lo, float hi, Lcg &s)
{
    float *p = t.data();
    for (int64_t i = 0; i < t.numel(); ++i) {
        const float u = nextUnit(s);
        p[i] = lo + (hi - lo) * u;
    }
}

/* Xavier-uniform：scale = sqrt(6/(fanIn+fanOut))，其余同 uniformSymmetric */
inline void xavierUniform(Tensor &t, int fanIn, int fanOut, Lcg &s)
{
    const int denom = (fanIn > 0 ? fanIn : 1) + (fanOut > 0 ? fanOut : 1);
    const float scale = std::sqrt(6.0f / (float)denom);
    uniformSymmetric(t, scale, s);
}

/* 常量填充（不自增状态；放在这里是为了让"初始化"只有一处入口） */
inline void fill(Tensor &t, float v) { t.fill(v); }

}  // namespace init
}  // namespace RL

#endif  // RLCORE_MODEL_PARAM_INITIALIZER_H
