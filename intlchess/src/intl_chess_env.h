#ifndef INTL_CHESS_ENV_H
#define INTL_CHESS_ENV_H

/*
 * ============================================================================
 *  intl_chess_env.h - 国际象棋的 IGameEnv 适配器 (共用层的第一个真实环境)
 * ============================================================================
 *
 *  它只做三件事 (全部是"规则", 没有一行算法):
 *    1. 把 `intl::Board` 的完整状态编成网络输入向量 (64x20 平面 + 4 aux,
 *       按 NN 的 "stateDim + auxDim" 拼成一条连续向量 —— 共用层约定
 *       "环境把所有信息编进 feat", 所以 aux 也塞进同一条向量);
 *    2. 把合法走法映射成 4096 动作空间 (from*64+to) 的索引;
 *    3. 一步交互 (落子/撤销/终局/重复) —— 算法层拿到的只有索引。
 *
 *  与旧实现 (`nn_mcts.cpp` + `nn_train.cpp`) 的关系: 那两个文件把搜索/训练
 *  直接写在 Board 上; 本适配器把这些"游戏知识"收拢到一处, 于是 rlcommon 的
 *  搜索/训练可以完全不认识国际象棋。
 */

#include <cstdint>
#include <vector>

#include "env/ienv.h"
#include "intl_board.h"
#include "nn_board.h"
#include "nn_encode.h"

namespace intl {

class ChessEnv : public rlcommon::IGameEnv
{
public:
    ChessEnv();

    /* --- IEnv --- */
    void reset() override;
    int  encodeState(float *out) const override;
    int  stateDim() const override;
    int  actionDim() const override;
    const std::vector<int> &legalActions() const override;
    rlcommon::StepResult step(int action) override;
    rlcommon::EnvResult result() const override;
    int  sideToMove() const override;
    uint64_t hash() const override;

    /* --- IGameEnv --- */
    int  moveToAction(int moveIndex) const override;
    int  actionToMove(int action) const override;
    void undo() override;
    rlcommon::IGameEnv *clone() const override;

    /* --- 给"训练/对弈"前端用的具体接口 (不属于共用层) --- */
    const Board &board() const { return m_board; }
    Board &board() { return m_board; }
    /* 用具体走法落子 (界面/命令行用); 返回是否成功 */
    bool applyMove(const Move &m);
    /* 直接摆一个局面 (测试 / 载入 FEN 用): history 的末尾必须是当前局面,
     * 若为空或末尾不匹配则自动补上当前 hash。绝不改共用层接口。 */
    void setPosition(const Board &b, const std::vector<uint64_t> &history);
    /* 当前局面的规矩历史哈希 (含当前) */
    const std::vector<uint64_t> &history() const { return m_history; }
    /* 三次重复 (规则层补充; IEnv::result 只管终局) */
    bool repetitionDraw() const;

private:
    void refreshLegal();

    Board m_board;
    std::vector<uint64_t> m_history;      /* 含当前局面的哈希历史 */
    std::vector<int> m_legal;             /* 合法动作索引 (升变共用同一索引) */
    std::vector<Move> m_legalMoves;       /* 与 m_legal 对齐的"默认走法" */
    std::vector<Move> m_moveStack;        /* 撤销栈 (Board 的 unmake 需要 Move) */
    int m_ply = 0;
};

} // namespace intl

#endif // INTL_CHESS_ENV_H
