#ifndef RL_CONTEXT_ENCODE_H
#define RL_CONTEXT_ENCODE_H

/*
 * ============================================================================
 *  context_encode.h - 三个"规则上下文"通道 (P1-2 迁移的公共落点)
 * ============================================================================
 *
 *  旧编码 (dqnagent.cpp 的 90 维) 只写"每格子上是什么子", 于是**同一个棋盘**
 *  在"轮到红走"和"轮到黑走"两种状态下编出**同一条向量** (test_xiangqi_env 里量过:
 *  逐位差 0)。值函数因此看不出轮到谁, 只能靠算法层在别处偷偷翻号 —— 而翻号一共
 *  出现过三处错误 (getUCB1 符号 / evaluateLeaf frame / PPO 帧翻转)。
 *
 *  这里把"轮谁走 / 半回合计数 / 三次重复"三个标量按同一口径写出来, 迁移时任何
 *  agent 只要把 STATE_DIM 从 90 改成 93 并调用本函数:
 *      out[90] = 走子方是红 ? 1 : 0
 *      out[91] = min(1, halfMoveClock / 120)     (60 回合自然限着的进度)
 *      out[92] = 三次重复 ? 1 : 0
 *
 *  adapter (`src/xiangqi_env.h`) 已经是 183 维 (= 90x2 平面 + 这 3 个) 的版本,
 *  所以两个游戏的新路径口径一致; 本文件是"老 agent 迁移时"的那一半。
 *
 *  ⚠ 迁移成本 (清单见 chinesechess/docs/rlcommon_shared_layer_plan_2026_12.md §6):
 *    改 STATE_DIM 会同时废掉已存权重 (load 会因形状不符而拒绝) 与多处断言,
 *    所以必须与 P1-1 (动作空间 128 -> 8100) 一起做一次"表示层升级", 不能零敲碎打。
 * ============================================================================
 */

#include "chess.h"

namespace xqctx {   /* 不进 namespace RL: 那里有 RL::Step 会遮蔽象棋的 ::Step */

constexpr int kContextChannels = 3;

/* 90 -> 93: 在 out[base .. base+2] 写三个上下文标量。
 * base 默认 90 (旧的每格一维编码); 对 90x2 平面编码则传 180。
 * repetition 由调用方给 (Chess::isRepetition() 需要非 const, 而且它在搜索里通常被
 * 关掉 —— 由调用方决定口径, 这里不替它猜)。 */
inline void writeContextChannels(float *out, int base, const Chess &chess, bool repetition)
{
    out[base + 0] = (chess.sideToMove == Stone::COLOR_RED) ? 1.0f : 0.0f;
    const float hm = (float)chess.halfMoveClock / 120.0f;
    out[base + 1] = hm > 1.0f ? 1.0f : (hm < 0.0f ? 0.0f : hm);
    out[base + 2] = repetition ? 1.0f : 0.0f;
}

} // namespace xqctx

#endif // RL_CONTEXT_ENCODE_H
