/*
 * intl_chess_env.cpp - 国际象棋 IGameEnv 适配器
 */
#include "intl_chess_env.h"

#include <algorithm>
#include <cstring>

namespace intl {

ChessEnv::ChessEnv()
{
    reset();
}

void ChessEnv::reset()
{
    m_board.reset();
    m_history.clear();
    m_history.push_back(m_board.hash());
    m_moveStack.clear();
    m_ply = 0;
    refreshLegal();
}

void ChessEnv::refreshLegal()
{
    const nn::LegalSet ls = nn::LegalSet::fromBoard(m_board);
    m_legal.clear();
    m_legalMoves.clear();
    m_legal.reserve(ls.indices().size());
    m_legalMoves.reserve(ls.indices().size());
    for (int idx : ls.indices()) {
        m_legal.push_back(idx);
        m_legalMoves.push_back(ls.moveFor(idx));
    }
}

int ChessEnv::encodeState(float *out) const
{
    /* 与模型输入同一条连续向量: [64x20 平面][4 aux] */
    static thread_local std::vector<float> feat;
    static thread_local std::vector<float> aux;
    feat.resize((size_t)nn::kStateDim);
    aux.resize((size_t)nn::kAuxDim);
    nn::encodePosition(m_board, m_history, feat.data(), aux.data());
    std::memcpy(out, feat.data(), sizeof(float) * feat.size());
    std::memcpy(out + nn::kStateDim, aux.data(), sizeof(float) * aux.size());
    return nn::kInputDim;
}

int ChessEnv::stateDim() const { return nn::kInputDim; }
int ChessEnv::actionDim() const { return nn::kActionDim; }

const std::vector<int> &ChessEnv::legalActions() const { return m_legal; }

rlcommon::EnvResult ChessEnv::result() const
{
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = m_board.result(&why);
    if (r == Board::ONGOING) {
        /* 三次重复必须算终局: 共用层的契约是"result() 区分和棋与进行中",
         * 搜索/训练只看 result()。漏了这一条, 长将/重复局会被当成还没结束,
         * 自对弈就一直下到 maxPlies 截断 (旧 nn_mcts 是靠外部传 history 补的)。 */
        return repetitionDraw() ? rlcommon::EnvResult::DRAW : rlcommon::EnvResult::ONGOING;
    }
    if (r == Board::DRAW) {
        return rlcommon::EnvResult::DRAW;
    }
    return (r == Board::WHITE_WIN) ? rlcommon::EnvResult::FIRST_WINS
                                   : rlcommon::EnvResult::SECOND_WINS;
}

bool ChessEnv::repetitionDraw() const
{
    return m_board.repetitionCount(m_history) >= 3;
}

int ChessEnv::sideToMove() const
{
    return m_board.sideToMove() == WHITE ? 0 : 1;
}

uint64_t ChessEnv::hash() const { return m_board.hash(); }

rlcommon::StepResult ChessEnv::step(int action)
{
    rlcommon::StepResult r;
    /* 找 action 对应的默认走法 (升变共用索引, 默认升后) */
    Move m;
    bool found = false;
    for (size_t i = 0; i < m_legal.size(); i++) {
        if (m_legal[i] == action) {
            m = m_legalMoves[i];
            found = true;
            break;
        }
    }
    if (!found) {
        r.result = result();
        return r;
    }
    m_moveStack.push_back(m);
    m_board.makeMove(m);
    m_history.push_back(m_board.hash());
    m_ply++;
    refreshLegal();
    r.done = (result() != rlcommon::EnvResult::ONGOING) || repetitionDraw();
    r.result = result();
    r.reward = 0.0f;   /* 即时奖励交给训练器 (终局值在样本里) */
    return r;
}

int ChessEnv::moveToAction(int moveIndex) const
{
    if (moveIndex < 0 || moveIndex >= (int)m_legal.size()) {
        return -1;
    }
    return m_legal[(size_t)moveIndex];
}

int ChessEnv::actionToMove(int action) const
{
    for (size_t i = 0; i < m_legal.size(); i++) {
        if (m_legal[i] == action) {
            return (int)i;
        }
    }
    return -1;
}

void ChessEnv::undo()
{
    if (m_moveStack.empty()) {
        return;
    }
    Move m = m_moveStack.back();
    m_moveStack.pop_back();
    m_board.unmakeMove(m);
    if (m_history.size() > 1) {
        m_history.pop_back();
    }
    m_ply = std::max(0, m_ply - 1);
    refreshLegal();
}

rlcommon::IGameEnv *ChessEnv::clone() const
{
    /* 用隐式拷贝构造: 合法动作集/索引/走法栈也一起复制, 不需要再生成一次。
     * 第一版写成 `new ChessEnv()` (reset 会跑一次完整合法走法生成) 再赋成员、
     * 再 refreshLegal() —— 等于**每次模拟 2 次 generateLegal**, 搜索实测慢 90x
     * (test_intl_search_common 的"搜索开销对照"就是量这个的)。 */
    return new ChessEnv(*this);
}

bool ChessEnv::applyMove(const Move &mIn)
{
    Move m = mIn;
    if (!m_board.isLegal(m)) {
        return false;
    }
    m_moveStack.push_back(m);
    m_board.makeMove(m);
    m_history.push_back(m_board.hash());
    m_ply++;
    refreshLegal();
    return true;
}

void ChessEnv::setPosition(const Board &b, const std::vector<uint64_t> &history)
{
    m_board = b;
    m_moveStack.clear();
    m_history = history;
    /* history 的最后一个元素必须就是当前局面 (重复判定与编码都靠它) */
    if (m_history.empty() || m_history.back() != m_board.hash()) {
        m_history.push_back(m_board.hash());
    }
    m_ply = 0;
    refreshLegal();
}

} // namespace intl
