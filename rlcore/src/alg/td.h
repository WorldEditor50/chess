/*
 * ============================================================================
 *  rlcore/alg/td.h - 一步 TD 目标 (terminal / truncated 的唯一判定点)
 * ============================================================================
 *
 *  规格: rlcore/docs/c3_alg_replication_plan_2026_12.md 的 A2 前置项 T2。
 *
 *  为什么需要这个头: DQN / DDPG / SAC 的 1-step 目标都是
 *        y = r + γ·(1 − terminal)·V(s')
 *  但"terminal"在实现里有三种写法（`done`、`done & !truncated`、`!truncated`），
 *  口径一分散，就会出现"同一个 batch 在两个算法里算出两套 y"这种静默分歧。
 *  所以**判定只写在这里**（`classifyRowEnd`），算法只调 `makeTdTarget`。
 *
 *  ----------------------------------------------------------------------------
 *  三种行（互斥且穷尽 —— `BatchStats` 的三项计数就是按这三类数的）
 *  ----------------------------------------------------------------------------
 *    1. **真终局** (terminal)   `done && !truncated`
 *           y = r                      —— 没有下一步, bootstrap 是错的
 *    2. **截断** (truncated)     `truncated`（即便 `done` 也为真 —— truncated 优先）
 *           y = r + γ·V(s')            —— 到步数上限/外部中断, 局面没输没赢
 *    3. **续行** (continuing)    `!done && !truncated`
 *           y = r + γ·V(s')            —— 与截断同式, 区别在语义与诊断
 *
 *  ----------------------------------------------------------------------------
 *  ⚠ 缺 `nextState` 的行 **一律按 terminal**（这条是硬口径，不是"容错"）
 *  ----------------------------------------------------------------------------
 *  `Batch::hasNextStates()[r] == 0` 时 `nextValues()[r]` 没有意义（`Batch::add`
 *  会把 nextStates 那一行写成 0，于是 v_next 读出来就是 0）。若照公式算，
 *  目标会变成 `r + γ·0 = r`——**数值上看着完全正常**，于是一个数据缺陷
 *  （"忘了填 s'"）会伪装成"这一行按终局处理"，永远查不出来。所以:
 *    * 这类行**确定性**地按 terminal 处理（目标严格 = r），不看 v_next 一眼；
 *    * 条数写进 `TdTargetStats::forcedTerminal` 与
 *      `BatchStats::truncatedNoNext`，**看得见**。
 *  闸门: `test_rlcore_td.cpp` 的 [B]（专门构造 v_next = 12345 且 hasNext=0 的行，
 *  断言目标严格等于 r —— 若哪天有人"顺手"把 v_next 加进去，这一条立刻红）。
 *
 *  ----------------------------------------------------------------------------
 *  数值口径
 *  ----------------------------------------------------------------------------
 *  目标在 **double 域**算完再转 float:
 *      y = (float)((double)r + (double)gamma * (double)v_next)
 *  理由与 `reduce.h` 的归约一致（累加/相乘在 double 做完再落回 float）。这样
 *  "逐位对拍"这个验收手段才成立: 闸门里的参考通道用同一条 double 表达式独立算，
 *  逐位比较 max|Δ| = 0（见 `test_rlcore_td.cpp` 的 [A]）。
 *
 *  `gamma` **必须由调用方注入**: 本头里没有任何折扣默认值（默认值只在
 *  `Batch` 的构造参数上，见 batch.h）。`makeTdTarget(out, batch)` 用 `batch.gamma()`；
 *  显式传 gamma 的重载给"一个批按不同折扣试两套目标"的用法。
 *  gamma ∉ [0,1]（含 NaN）**响亮抛** `std::invalid_argument`。
 *
 *  `out` 是**覆盖写**（`assign` 到 `size()` 个元素，不是 append）—— 规则 6:
 *  复用出参不得让读数跨批累计。
 * ============================================================================
 */
#ifndef RLCORE_ALG_TD_H
#define RLCORE_ALG_TD_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "alg/batch.h"

namespace RL {
namespace alg {

/* 一行的终止分类（判定结果 + 两条"数据有问题"的旁证） */
struct RowEndInfo
{
    bool terminal = true;        /* 不 bootstrap: 目标 = r */
    bool truncated = false;      /* 名义上被标了 truncated */
    bool forcedTerminal = false; /* 想 bootstrap 却没有 nextState ⇒ 只能按 terminal */
    bool conflictingFlags = false; /* done 与 truncated 同时为真 (按 truncated 处理) */
};

/*
 *  **唯一判定点**: 一行到底 bootstrap 不 bootstrap。
 *  `hasNextStates()[r] == 0` ⇒ terminal（见文件头的硬口径）。
 */
inline RowEndInfo classifyRowEnd(const Batch &batch, int64_t r)
{
    if (r < 0 || r >= batch.size()) {
        throw std::out_of_range("RL::alg::classifyRowEnd: 行下标 " + std::to_string(r) +
                                " 越界 (批大小 " + std::to_string(batch.size()) + ")");
    }
    const std::size_t i = (std::size_t)r;
    const bool done = batch.dones()[i] != 0;
    const bool trunc = batch.truncateds()[i] != 0;
    const bool hasNext = batch.hasNextStates()[i] != 0;

    RowEndInfo info;
    info.truncated = trunc;
    info.conflictingFlags = done && trunc;
    /* 名义终局 = done 且非截断; 但缺 s' 时一律按终局 */
    const bool nominalTerminal = done && !trunc;
    const bool wantsBootstrap = !nominalTerminal;
    info.forcedTerminal = wantsBootstrap && !hasNext;
    info.terminal = nominalTerminal || !hasNext;
    return info;
}

/* `makeTdTarget` 的读数（规则 9: 诊断走独立小结构，不进算法的 UpdateStats） */
struct TdTargetStats
{
    int64_t rows = 0;
    int64_t terminal = 0;      /* 目标严格 = r 的行数 */
    int64_t bootstrapped = 0;  /* 目标 = r + γ·V(s') 的行数 */
    int64_t truncated = 0;     /* 名义上被标了 truncated 的行数（含被强制当 terminal 的） */
    int64_t forcedTerminal = 0;/* 因为缺 nextState 被强制当 terminal 的行数 */
    int64_t conflictingFlags = 0;/* done 与 truncated 同时为真的行数 */
};

namespace detail {

inline void requireGamma(float g, const char *what)
{
    /* `!(...)` 写法对 NaN 也为真 ⇒ NaN 也挡得住 */
    if (!(g >= 0.0f && g <= 1.0f)) {
        throw std::invalid_argument(std::string("RL::alg::") + what +
                                    ": gamma 必须在 [0,1], 传进来的是 " + std::to_string(g));
    }
}

}  // namespace detail

/* 把 `out` **覆盖**成 size() 个 1-step 目标（double 域算, 转 float 落盘） */
inline TdTargetStats makeTdTarget(std::vector<float> &out, const Batch &batch, float gamma)
{
    detail::requireGamma(gamma, "makeTdTarget");
    const int64_t n = batch.size();
    out.assign((std::size_t)n, 0.0f);   /* 规则 6: 覆盖写, 不 append */

    const std::vector<float> &reward = batch.rewards();
    const std::vector<float> &nextValue = batch.nextValues();

    TdTargetStats st;
    st.rows = n;
    for (int64_t r = 0; r < n; ++r) {
        const RowEndInfo info = classifyRowEnd(batch, r);
        if (info.truncated) { ++st.truncated; }
        if (info.forcedTerminal) { ++st.forcedTerminal; }
        if (info.conflictingFlags) { ++st.conflictingFlags; }

        const std::size_t i = (std::size_t)r;
        if (info.terminal) {
            /* 真终局（或缺 s'）: **不看** nextValue, 目标严格 = r */
            out[i] = reward[i];
            ++st.terminal;
        } else {
            out[i] = (float)((double)reward[i] + (double)gamma * (double)nextValue[i]);
            ++st.bootstrapped;
        }
    }
    return st;
}

/* 折扣取批自己的 `gamma()`（由 Batch 的构造参数/`setGamma` 注入） */
inline TdTargetStats makeTdTarget(std::vector<float> &out, const Batch &batch)
{
    return makeTdTarget(out, batch, batch.gamma());
}

}  // namespace alg
}  // namespace RL

#endif  // RLCORE_ALG_TD_H
