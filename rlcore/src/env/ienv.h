#ifndef RLCORE_ENV_IENV_H
#define RLCORE_ENV_IENV_H

/*
 * ============================================================================
 *  ienv.h - 游戏无关的"一步交互"接口 (共用层的定义性文件)
 * ============================================================================
 *
 *  两个游戏 (中国象棋 / 国际象棋) 的 RL 算法共用本层。规矩只有一条:
 *  **本文件与 alg/ 下的任何代码都不允许 include 游戏头文件**
 *  (Chess / Step / Board / Move 出现在 rlcore/ 里都算回归)。
 *
 *  契约 (按踩坑频率排序, 每条都对应仓库里真实发生过的问题):
 *
 *  1. `encodeState` 只读, 不修改局面; 缓冲由调用方提供, 环境不得保存指针
 *     (否则 MCTS 的叶子展开会与树的遍历抢同一个缓冲)。
 *  2. `legalActions` 返回的是**环境自己的动作索引空间** —— 4096 双射或 128 槽
 *     哈希都可能, 算法层不得假设大小 (评审 C1: 动作空间不同构)。
 *  3. `result` 必须把"和棋"与"进行中"分开, 且**不要**用"王是否还在"当终局
 *     (评审 B17: isGameOver 看不见将杀/判和)。
 *  4. `sideToMove` 是**值函数的视角**。帧翻转只能在这里定义一次, 算法层不得再翻
 *     (评审 B16: 叶子 frame 混用)。
 *  5. `step` 之后 `sideToMove` 必须已经翻到对方 —— "一步 = 一个 ply", 不是两个。
 */

#include <cstdint>
#include <vector>

#include "actions/action_space.h"   /* iActionSpace（环境可选地声明自己的动作空间对象） */

namespace RL {

/* 终局结果 (与具体棋种无关的粗分类; 细原因由游戏侧自己给) */
enum class EnvResult : int {
    ONGOING = 0,
    FIRST_WINS = 1,      /* 先手方 (sideToMove 定义里的 0 方) 赢 */
    SECOND_WINS = 2,
    DRAW = 3
};

struct StepResult
{
    float reward = 0.0f;      /* 走子方视角的即时奖励 */
    bool done = false;
    EnvResult result = EnvResult::ONGOING;
};

class IEnv
{
public:
    virtual ~IEnv() = default;

    /* 回到初始局面 */
    virtual void reset() = 0;

    /* 状态编码: 写进调用方给的缓冲; 返回实际写入的元素数 (<= stateDim) */
    virtual int encodeState(float *out) const = 0;
    virtual int stateDim() const = 0;

    /* 动作空间大小 (环境自己的索引空间; 算法层不得假设 128/4096/8100) */
    virtual int actionDim() const = 0;

    /*
       [2026-12 三层判据の L2] 环境的动作空间**对象**（可选）。
       默认 nullptr = "没声明"（环境只报 actionDim 这个数，行为与改动前一致）。
       声明了的话，算法/网络侧可以直接拿它做校验或当索引语义的唯一来源
       —— 这样"8100 到底是 from*90+to 还是槽位哈希"就只有一个地方说了算。

       契约（由实现方保证，测试按它断言）：
         * 返回的指针**不由调用方释放**，生命周期 >= 环境对象（通常是函数内 static）；
         * 非空时 `actionSpace()->actionDim() == actionDim()` 必须成立。
    */
    virtual const actions::iActionSpace *actionSpace() const { return nullptr; }

    /* 当前合法动作索引 (环境自己的索引空间) */
    virtual const std::vector<int> &legalActions() const = 0;

    /* 落子 (必须已通过 legalActions 校验) */
    virtual StepResult step(int action) = 0;

    /* 终局判定 (ONGOING = 继续) */
    virtual EnvResult result() const = 0;

    /* 值函数视角: 0 = 先手, 1 = 后手 */
    virtual int sideToMove() const = 0;

    /* 规则历史哈希 (重复局面 / 置换表) */
    virtual uint64_t hash() const = 0;

    int plyCount() const { return m_ply; }

protected:
    int m_ply = 0;
};

/* ---------------------------------------------------------------------------
 *  IGameEnv: 在 IEnv 之上加"搜索与训练"需要的东西
 * ---------------------------------------------------------------------------
 *  搜索要用 make/unmake 回退 (不要在热路径上拷贝整盘), 训练要把着法映射到
 *  动作索引 (π 目标), 所以这两件事必须是一等公民, 而不是外部约定。
 */
class IGameEnv : public IEnv
{
public:
    /* 着法 -> 动作索引 (环境自己的空间) */
    virtual int moveToAction(int moveIndex) const = 0;
    /* 动作索引 -> 着法 (环境内部表示; 由游戏侧定义, 这里只给索引) */
    virtual int actionToMove(int action) const = 0;

    /* 撤销最近一手 (搜索用) */
    virtual void undo() = 0;
    /* 深拷贝 (搜索/训练各持一份时用; 允许实现为整盘拷贝) */
    virtual IGameEnv *clone() const = 0;
};

} // namespace RL


/* 兼容别名 (2026-12): 本库统一用 RL 命名空间; 老调用点 `rlcore::X` 继续可用 */
namespace rlcore = RL;

#endif // RLCORE_ENV_IENV_H
