#ifndef RL_ACTION_SPACE_H
#define RL_ACTION_SPACE_H

/*
 * ============================================================================
 *  action_space.h - 8100 from-to 双射动作空间 (P1-1 迁移的公共落点)
 * ============================================================================
 *
 *  为什么要有这个文件: 仓库里同时存在两种动作空间 ——
 *    * 128 槽位哈希 (DQN / DQN+MCTS / PG 那一族): idx = f(id, 起点, 终点) % 128
 *    * 无 (PPO/SAC 用 8100 的 from-to 双射)
 *  128 槽位**有别名**: 标准开局 44 个合法着法只落在 38 个槽里, 最挤的槽 3 手
 *  (ranhou 实测见 chinesechess/docs/rl_eval_2026_12_C_representation.md C1 与
 *   `test/test_xiangqi_env_main.cpp` 的别名率断言)。别名意味着"网络学到的某个
 *  Q 值/先验"同时属于几手不同的棋 —— 这是表示层的确定性缺陷, 不是调参问题。
 *
 *  本文件只提供**公式与互转**, 不强迫任何 agent 迁移:
 *    index = (pos.x*9 + pos.y) * 90 + (nextPos.x*9 + nextPos.y)
 *  它是 90x90 的**双射** (两端都在 [0,90) 时), 所以:
 *    * 索引与着法一一对应 (无别名);
 *    * 反解 (idx -> 着法) 只需要棋盘来补棋子 id。
 *
 *  迁移一个 agent 需要动的东西 (清单见 chinesechess/docs/rlcommon_shared_layer_plan_2026_12.md §6):
 *    1) ACTION_DIM 128 -> 8100 (网络输出维、回放池、自检面板、测试断言);
 *    2) stepToActionIdx -> indexOf;
 *    3) 所有按 idx 反查着法的地方 -> stepOf(棋盘, idx);
 *    4) 已存权重不再兼容 (ACTION_DIM 变了 => load 会拒), 需要重新训练或换算。
 * ============================================================================
 */

#include "chess.h"
#include "stone.h"

  /* 注意: 不能放进 
amespace RL —— 那里有 RL::Step (rl_basic.h), 会遮蔽
     象棋的 ::Step (stone.h)。用独立命名空间避免这场名字冲突。 */
namespace xqact {

constexpr int kCells = 90;                       /* 10 行 x 9 列 */
constexpr int kActionDim = kCells * kCells;      /* 8100 */

inline int cellOf(const Pos &p) { return p.x * 9 + p.y; }

/* 着法 -> 8100 空间索引 (双射; 两端都在盘内时不会碰撞) */
inline int indexOf(const Step &s)
{
    return cellOf(s.pos) * kCells + cellOf(s.nextPos);
}

/* 索引 -> 着法。棋子 id 必须从棋盘上补 (索引本身只编码起点/终点):
 *   id     = 起点上的棋子 id (没有则 -1 表示非法)
 *   nextId = 终点上的棋子 id (没有则 Stone::ID_NONE) —— 吃子时用 */
inline Step stepOf(Chess &chess, int idx)   /* StoneMap 只提供非 const operator[] */
{
    Step s;
    if (idx < 0 || idx >= kActionDim) {
        return s;   /* valid = false */
    }
    const int from = idx / kCells;
    const int to = idx % kCells;
    const Pos fromPos(from / 9, from % 9);
    const Pos toPos(to / 9, to % 9);
    Stone *mover = chess.m_map[fromPos];
    if (mover == nullptr || !mover->alive) {
        return s;   /* 起点没有己方棋子: 不是这一步的合法来源 */
    }
    Stone *victim = chess.m_map[toPos];
    const int nextId = (victim != nullptr && victim->alive) ? victim->id : Stone::ID_NONE;
    return Step(mover->id, fromPos, nextId, toPos, 0.0);
}

/* 128 槽位哈希 (旧口径, 只用于**量化别名率**与对拍; 新代码不要再用它) */
inline int legacyHashIndexOf(const Step &s)
{
    const unsigned long long h = (unsigned long long)s.id * 37ULL +
                                 (unsigned long long)s.nextPos.x * 13ULL +
                                 (unsigned long long)s.nextPos.y * 7ULL;
    return (int)(h % 128ULL);
}

} // namespace xqact

#endif // RL_ACTION_SPACE_H
