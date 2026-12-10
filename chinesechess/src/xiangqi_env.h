#ifndef XIANGQI_ENV_H
#define XIANGQI_ENV_H

/*
 * ============================================================================
 *  xiangqi_env.h - 中国象棋的 IGameEnv 适配器 (S7: 主工程接入共用层 rlcore)
 * ============================================================================
 *
 *  这一层只做"规则 <-> 算法接口"的翻译, 没有一行学习算法:
 *    1. 编码: 90 格 x 2 平面 (己方/对方子力) + 3 个上下文标量
 *       (轮谁走 / 半回合计数 / 三次重复标记) —— 按评审 P1-2 的口径,
 *       把"走子方/重复/自然限着"这些**规则状态**显式编进状态;
 *       于是同一个局面对红方与黑方**不同编码**, 值函数也不再需要算法层翻号。
 *    2. 动作: 90x90 = 8100 的 **from-to 双射** (P1-1 的目标口径),
 *       而不是 DQN/MCTS 那三支的 128 槽位哈希 (有别名, 标准开局 44 手挤进 38 槽)。
 *    3. 一步交互: 落子 / 撤销 / 终局 / 哈希 —— 全部委托给 Chess。
 *
 *  与 intlchess 的 ChessEnv 是同构的两份 adapter, 这正是共用层存在的理由:
 *  算法层 (rlcore/src/search, rlcore/src/alg) 一行都不用改就能驱动中国象棋。
 *
 *  ⚠ 本轮只做"环境接线 + 联立测试"。把主工程 PPO 的内部算法换成本层是下一步
 *    (那要动 ppomcts_agent.cpp 的搜索/训练内核, 且要用 41 个 ctest 基线兜底)。
 */

#include <cstdint>
#include <vector>

#include "chess.h"
#include "env/ienv.h"

namespace xiq {

class XiangqiEnv : public rlcore::IGameEnv
{
public:
    XiangqiEnv();

    /* --- IEnv --- */
    void reset() override;
    int encodeState(float *out) const override;
    int stateDim() const override;
    int actionDim() const override;
    const std::vector<int> &legalActions() const override;
    /*
       [2026-12 三层判据の L2] 把"8100 是 from*90+to 双射"这件事交给 rlcore 的
       `iActionSpace` 表达（不再由本类自己解释一遍）。返回的是**进程内唯一**的
       static 实例，调用方不释放。
    */
    const rlcore::actions::iActionSpace *actionSpace() const override;
    rlcore::StepResult step(int action) override;
    rlcore::EnvResult result() const override;
    int sideToMove() const override;
    uint64_t hash() const override;

    /* --- IGameEnv --- */
    int moveToAction(int moveIndex) const override;
    int actionToMove(int action) const override;
    void undo() override;
    rlcore::IGameEnv *clone() const override;

    /* --- 给前端用的具体接口 (不属于共用层) --- */
    Chess &chess() { return m_chess; }
    const Chess &chess() const { return m_chess; }
    /* 用具体着法落子 (界面/命令行用); 返回是否成功 */
    bool applyStep(const Step &s);
    /* 与 legalActions() 对齐的 Step 列表 (调试/探针: 量动作空间别名率要用它) */
    const std::vector<Step> &legalSteps() const { return m_legalSteps; }
    /* 棋盘状态签名 (调试/对拍: 撤销之后必须与走之前逐位相同) */
    uint64_t boardSignature() const;

    /* 编码口径 (写进常量, 测试按它断言) */
    static constexpr int kCells = 90;
    static constexpr int kPlanes = 2;
    static constexpr int kAux = 3;
    static constexpr int kStateDim = kCells * kPlanes + kAux;   /* 183 */
    static constexpr int kActionDim = kCells * kCells;          /* 8100 */

private:
    static int cellOf(const Pos &p) { return p.x * 9 + p.y; }
    void refreshLegal();
    void refreshHash();

    Chess m_chess;
    std::vector<int> m_legal;      /* 8100 空间的动作索引 (升序) */
    std::vector<Step> m_legalSteps;/* 与 m_legal 对齐 */
    std::vector<Step> m_stack;     /* 撤销栈 (moveBack 需要原始 Step) */
    int m_ply = 0;
    uint64_t m_hash = 0;
};

} // namespace xiq

#endif // XIANGQI_ENV_H
