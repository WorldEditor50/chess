/*
 * xiangqi_env.cpp - 中国象棋 IGameEnv 适配器 (S7)
 *
 * 设计要点见头文件。这里只强调两条"只有一个正确答案"的口径:
 *   * 编码是**走子方视角**的 (己方子力为正、对方为负), 且把轮谁走/半回合/重复
 *     三个上下文量显式编进状态 —— 于是算法层永远不需要再翻号或猜"轮到谁";
 *   * 动作是 8100 的 from-to 双射 (idx = from*90 + to), 与 128 槽位哈希无关。
 */
#include "xiangqi_env.h"

#include <algorithm>
#include <cstring>

namespace xiq {

XiangqiEnv::XiangqiEnv()
{
    reset();
}

void XiangqiEnv::reset()
{
    m_chess = Chess();
    m_legal.clear();
    m_legalSteps.clear();
    m_stack.clear();
    m_ply = 0;
    refreshHash();
    refreshLegal();
}

void XiangqiEnv::refreshLegal()
{
    m_legal.clear();
    m_legalSteps.clear();
    if (result() != rlcore::EnvResult::ONGOING) {
        return;
    }
    std::vector<Step *> steps;
    m_chess.sample(m_chess.sideToMove, steps);
    m_legal.reserve(steps.size());
    m_legalSteps.reserve(steps.size());
    for (Step *s : steps) {
        const int idx = cellOf(s->pos) * kCells + cellOf(s->nextPos);
        m_legal.push_back(idx);
        m_legalSteps.push_back(*s);   /* 深拷贝: Steps 池的对象随时会被回收 */
    }
    Steps::instance().put(steps);
    /* 双射不会重样, 但仍排一次序, 保证同局面的动作序列逐位可复现 */
    std::vector<std::pair<int, Step>> pairs;
    pairs.reserve(m_legal.size());
    for (size_t i = 0; i < m_legal.size(); i++) {
        pairs.emplace_back(m_legal[i], m_legalSteps[i]);
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const std::pair<int, Step> &a, const std::pair<int, Step> &b) {
                         return a.first < b.first;
                     });
    for (size_t i = 0; i < pairs.size(); i++) {
        m_legal[i] = pairs[i].first;
        m_legalSteps[i] = pairs[i].second;
    }
}

void XiangqiEnv::refreshHash()
{
    m_hash = m_chess.computeHash();
}

int XiangqiEnv::encodeState(float *out) const
{
    /* 90 格 x 2 平面: 走子方视角 (己方为正) —— 与 90 维绝对值编码不同,
     * 这里"同一个局面对红黑两边"编出来是不一样的, 值函数不需要再翻号。 */
    const int me = m_chess.sideToMove;
    for (int i = 0; i < kCells; i++) {
        out[i] = 0.0f;                 /* 己方子力 */
        out[kCells + i] = 0.0f;        /* 对方子力 */
    }
    for (int i = 0; i < 32; i++) {
        Stone *s = m_chess.stones[i];
        if (s == nullptr || !s->alive) {
            continue;
        }
        const int cell = cellOf(s->pos);
        if (cell < 0 || cell >= kCells) {
            continue;
        }
        const float v = (s->type >= 0 && s->type < 7) ? ((float)s->value / 7.0f) : 0.0f;
        const bool mine = (s->color == me);
        out[mine ? cell : (kCells + cell)] += v;
    }
    /* 3 个上下文标量: 轮谁走 / 半回合计数(0..1) / 三次重复 */
    out[kCells * kPlanes + 0] = (me == Stone::COLOR_RED) ? 1.0f : 0.0f;
    out[kCells * kPlanes + 1] =
        std::min(1.0f, (float)m_chess.halfMoveClock / 120.0f);
    out[kCells * kPlanes + 2] =
        const_cast<Chess &>(m_chess).isRepetition() ? 1.0f : 0.0f;
    return kStateDim;
}

int XiangqiEnv::stateDim() const { return kStateDim; }
int XiangqiEnv::actionDim() const { return kActionDim; }
/*
   [2026-12 三层判据の L2] 动作空间对象：8100 = 90×90 的 from→to 双射，
   交给 rlcore 的 `iActionSpace` 表达（名字进日志/自检面板）。进程内唯一实例。
*/
const rlcore::actions::iActionSpace *XiangqiEnv::actionSpace() const
{
    static const rlcore::actions::FromToSpace kSpace(kCells, "xiangqi-fromto");
    return &kSpace;
}
const std::vector<int> &XiangqiEnv::legalActions() const { return m_legal; }

int XiangqiEnv::sideToMove() const
{
    return (m_chess.sideToMove == Stone::COLOR_RED) ? 0 : 1;   /* 0 = 先手 = 红 */
}

rlcore::EnvResult XiangqiEnv::result() const
{
    const int r = const_cast<Chess &>(m_chess).getResult(m_chess.sideToMove);
    switch (r) {
    case Chess::RESULT_RED_WIN: return rlcore::EnvResult::FIRST_WINS;
    case Chess::RESULT_BLACK_WIN: return rlcore::EnvResult::SECOND_WINS;
    case Chess::RESULT_DRAW: return rlcore::EnvResult::DRAW;
    default: return rlcore::EnvResult::ONGOING;
    }
}

uint64_t XiangqiEnv::hash() const { return m_hash; }

rlcore::StepResult XiangqiEnv::step(int action)
{
    rlcore::StepResult r;
    r.result = result();
    if (r.result != rlcore::EnvResult::ONGOING) {
        return r;   /* 终局之后不再接受落子 */
    }
    const auto it = std::lower_bound(m_legal.begin(), m_legal.end(), action);
    if (it == m_legal.end() || *it != action) {
        return r;   /* 非法动作: 不推进局面 (契约: 调用方 bug 要可观测) */
    }
    const size_t at = (size_t)(it - m_legal.begin());
    Step s = m_legalSteps[at];
    double dummy = 0.0;
    m_chess.moveForward(&s, dummy);
    m_stack.push_back(s);
    m_ply++;
    refreshHash();
    refreshLegal();
    r.done = (result() != rlcore::EnvResult::ONGOING);
    r.result = result();
    r.reward = 0.0f;   /* 即时奖励交给训练器; 终局值在样本里 */
    return r;
}

int XiangqiEnv::moveToAction(int moveIndex) const
{
    if (moveIndex < 0 || moveIndex >= (int)m_legal.size()) {
        return -1;
    }
    return m_legal[(size_t)moveIndex];
}

int XiangqiEnv::actionToMove(int action) const
{
    const auto it = std::lower_bound(m_legal.begin(), m_legal.end(), action);
    if (it == m_legal.end() || *it != action) {
        return -1;
    }
    return (int)(it - m_legal.begin());
}

void XiangqiEnv::undo()
{
    if (m_stack.empty()) {
        return;
    }
    Step s = m_stack.back();
    m_stack.pop_back();
    double dummy = 0.0;
    m_chess.moveBack(&s, dummy);
    m_ply = std::max(0, m_ply - 1);
    refreshHash();
    refreshLegal();
}

rlcore::IGameEnv *XiangqiEnv::clone() const
{
    /* Chess 自带深拷贝构造 (棋子对象也在里面重建), 所以直接拷贝即可 */
    return new XiangqiEnv(*this);
}

bool XiangqiEnv::applyStep(const Step &s)
{
    if (result() != rlcore::EnvResult::ONGOING) {
        return false;
    }
    const int idx = cellOf(s.pos) * kCells + cellOf(s.nextPos);
    const auto it = std::lower_bound(m_legal.begin(), m_legal.end(), idx);
    if (it == m_legal.end() || *it != idx) {
        return false;   /* 非法着法: 拒绝, 局面不变 */
    }
    const size_t at = (size_t)(it - m_legal.begin());
    Step copy = m_legalSteps[at];
    double dummy = 0.0;
    m_chess.moveForward(&copy, dummy);
    m_stack.push_back(copy);
    m_ply++;
    refreshHash();
    refreshLegal();
    return true;
}

uint64_t XiangqiEnv::boardSignature() const
{
    /* 哈希 + 走子方 + 计数 + 合法集, 用来钉"撤销之后逐位还原" */
    const uint64_t h = m_hash;
    return h ^ ((uint64_t)(m_chess.sideToMove & 0xFF) << 56) ^
           ((uint64_t)(m_chess.halfMoveClock & 0xFFFF) << 32) ^
           (uint64_t)m_legal.size();
}

} // namespace xiq
