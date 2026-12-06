/*
 * nn_mcts.cpp - PUCT 搜索的实现
 *
 * 结构 (与头文件口径对应):
 *   * 树节点**不存棋盘**; 当前局面靠"沿路径 make/unmake"维护 (m_path)。
 *   * 一个节点被访问到 (作为叶子) 时**一次性展开**: 建出全部合法子节点, 先验来自
 *     叶子评估。于是"选未访问子节点"就是"在 visits==0 的孩子里按 PUCT 取最大",
 *     不需要单独维护 untried 列表。
 *   * 值一律"该节点走子方视角"计; 回传时按"与叶子的距离"翻号 (距离为奇数翻)。
 *     **只有 backup 那里翻号一处。**
 *   * 终局/和棋一律走 Board::result() + 三次重复 (不走"王还在不在")。
 *   * 叶子回调拿到的是棋盘**副本**: rollout 会自己 makeMove, 不能碰树的状态。
 */
#include "nn_mcts.h"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "nn/nn_net.h"
#include "nn/nn_tensor.h"

namespace intl {
namespace mcts {

void maskedPrior(const std::vector<float> &prior, const nn::LegalSet &legal,
                 std::vector<float> &out, float eps)
{
    out.assign((size_t)nn::kActionDim, 0.0f);
    double total = 0.0;
    for (int idx : legal.indices()) {
        const float p = (idx >= 0 && idx < (int)prior.size()) ? prior[(size_t)idx] : 0.0f;
        out[(size_t)idx] = std::max(p, eps);
        total += out[(size_t)idx];
    }
    if (total > 0.0) {
        const float inv = (float)(1.0 / total);
        for (int idx : legal.indices()) {
            out[(size_t)idx] *= inv;
        }
    }
}

Searcher::~Searcher() = default;

void Searcher::pushMove(Move m)
{
    m_path.push_back(m);
    m_board.makeMove(m);
    m_lineHashes.push_back(m_board.hash());
}

void Searcher::popMove()
{
    if (m_path.empty()) {
        return;
    }
    Move m = m_path.back();
    m_path.pop_back();
    m_lineHashes.pop_back();
    m_board.unmakeMove(m);
}

float Searcher::terminalValue(const Board &b) const
{
    Board::DrawReason why = Board::NOT_DRAW;
    const Board::Result r = b.result(&why);
    if (r == Board::ONGOING || r == Board::DRAW) {
        return 0.0f;
    }
    const bool whiteWon = (r == Board::WHITE_WIN);
    const bool moverIsWhite = (b.sideToMove() == WHITE);
    return (whiteWon == moverIsWhite) ? 1.0f : -1.0f;
}

MctsResult Searcher::search(const Board &board, const std::vector<uint64_t> &history,
                            const LeafFn &leaf)
{
    MctsResult result;
    m_root.clear();
    m_rootDist.clear();
    m_root.emplace_back();
    m_board = board;
    m_rng = rlcommon::nn::Rng(m_opt.seed ? m_opt.seed : 1);

    std::vector<uint64_t> rootHistory = history;
    if (rootHistory.empty() || rootHistory.back() != board.hash()) {
        rootHistory.push_back(board.hash());
    }
    m_path.clear();
    m_lineHashes = rootHistory;
    int leafEvals = 0;

    auto pickChild = [this](Node &parent) -> int {
        /* 父节点视角的 Q: 同一个术语在不同层的"视角"不同, 这里 Q 一律是
         * "走到该子节点后, 父方能得到多少" = 子节点值的相反数 (子节点值是从
         * 子节点走子方视角记的)。最后展开/回传时我们统一用"父方视角"累加,
         * 所以这里直接用子节点的 valueSum (它在回传时已经按父方视角记过)。 */
        /* 将杀坍缩: 任何一手走完就是父方获胜 (子节点终局且父方视角 +1), 直接选它。
         * 没有这一条时, 均匀先验下 PUCT 会把访问摊到所有兄弟上, 一步杀要几千次
         * 才被选中 (实测 c_puct=1.5、fpu=0 时 3000 次仍选不中) —— 而终局值是**确定**的,
         * 不需要靠探索去发现。 */
        for (size_t i = 0; i < parent.children.size(); i++) {
            const Node &ch = parent.children[i];
            if (ch.terminal && ch.value >= 0.999f) {
                return (int)i;
            }
        }
        const float parentQ = parent.visits > 0 ? parent.valueSum / (float)parent.visits : 0.0f;
        const float sqrtPat = std::sqrt((float)parent.visits + 1.0f);
        int best = -1;
        float bestScore = -1e30f;
        for (size_t i = 0; i < parent.children.size(); i++) {
            Node &ch = parent.children[i];
            /* 终局子节点: 它的值是"父方视角"直接可用的 (父方在子节点里赢 = +1) */
            float q;
            if (ch.visits > 0) {
                q = ch.valueSum / (float)ch.visits;
            } else if (ch.terminal) {
                /* 走到这里就终局: 值是确定的, 直接当 Q 用, 不要用探索项把它压掉 */
                q = ch.value;
            } else {
                q = parentQ - m_opt.fpuReduction;
            }
            const float u = m_opt.c_puct * ch.prior * sqrtPat / (1.0f + (float)ch.visits);
            const float score = q + u;
            if (score > bestScore) {
                bestScore = score;
                best = (int)i;
            }
        }
        return best;
    };

    auto expandLeaf = [this, &leaf, &leafEvals](Node &node) -> void {
        Board::DrawReason why = Board::NOT_DRAW;
        const Board::Result r = m_board.result(&why);
        if (r != Board::ONGOING) {
            node.terminal = true;
            node.terminalValue = terminalValue(m_board);
            /* 节点值统一成'父方视角'(= 走到这里这一手的得分): 子节点走子方赢 = 父方输。 */
            node.value = -node.terminalValue;
            node.expanded = true;
            return;
        }
        if (m_board.repetitionCount(m_lineHashes) >= 3) {
            node.terminal = true;
            node.terminalValue = 0.0f;
            node.value = 0.0f;
            node.expanded = true;
            return;
        }

        LeafEval le;
        if (!leaf || !leaf(m_board, m_lineHashes, le)) {
            le.prior.assign((size_t)nn::kActionDim, 0.0f);
            le.value = 0.0f;
        }
        leafEvals++;
        node.value = std::max(-1.0f, std::min(1.0f, le.value));

        const nn::LegalSet legal = nn::LegalSet::fromBoard(m_board);
        if (legal.empty()) {
            node.terminal = true;
            node.terminalValue = 0.0f;
            node.value = 0.0f;
            node.expanded = true;
            return;
        }
        std::vector<float> prior;
        maskedPrior(le.prior, legal, prior);
        if (m_opt.addDirichlet) {
            const float n = (float)legal.indices().size();
            for (int idx : legal.indices()) {
                prior[(size_t)idx] = prior[(size_t)idx] * (1.0f - m_opt.dirichletEps) +
                                     m_opt.dirichletEps / n;
            }
        }
        std::vector<int> order = legal.indices();
        std::stable_sort(order.begin(), order.end(),
                         [&prior](int a, int c) { return prior[(size_t)a] > prior[(size_t)c]; });
        node.children.clear();
        node.children.reserve(order.size());
        for (int idx : order) {
            Node ch;
            ch.actionIdx = idx;
            ch.move = legal.moveFor(idx);
            ch.prior = std::max(prior[(size_t)idx], 1e-6f);
            node.children.push_back(std::move(ch));
        }
        node.expanded = true;
    };

    for (int it = 0; it < m_opt.iterations; it++) {
        std::vector<Node *> chain;
        chain.push_back(&m_root[0]);
        m_board = board;
        m_path.clear();
        m_lineHashes = rootHistory;

        Node *cur = &m_root[0];
        while (!cur->terminal && cur->expanded && !cur->children.empty()) {
            const int best = pickChild(*cur);
            if (best < 0) {
                break;
            }
            Node &ch = cur->children[(size_t)best];
            pushMove(ch.move);
            chain.push_back(&ch);
            cur = &ch;
        }

        if (!cur->expanded) {
            expandLeaf(*cur);
        }

        const int last = (int)chain.size() - 1;
        const float leafVal = cur->value;
        for (int i = last; i >= 0; i--) {
            Node *n = chain[(size_t)i];
            const int dist = last - i;
            const float v = ((dist % 2) == 0) ? leafVal : -leafVal;
            n->visits++;
            n->valueSum += v;
        }

        while (!m_path.empty()) {
            popMove();
        }
    }

    Node &root = m_root[0];
    result.expandedNodes = (int)m_root.size();
    result.leafEvals = leafEvals;
    result.rootValue = root.visits > 0 ? root.valueSum / (float)root.visits : 0.0f;

    double totalVisits = 0.0;
    for (const Node &ch : root.children) {
        result.visits.push_back(ch.visits);
        result.rootActionIdx.push_back(ch.actionIdx);
        totalVisits += ch.visits;
    }
    if (root.children.empty()) {
        result.note = "根节点没有合法走法";
        return result;
    }
    m_rootDist.assign(root.children.size(), 0.0f);
    for (size_t i = 0; i < root.children.size(); i++) {
        m_rootDist[i] = (totalVisits > 0.0)
                            ? (float)((double)root.children[i].visits / totalVisits)
                            : 0.0f;
    }

    int chosen = 0;
    if (m_opt.temperature <= 1e-6f) {
        int best = 0;
        for (size_t i = 1; i < result.visits.size(); i++) {
            if (result.visits[i] > result.visits[(size_t)best]) {
                best = (int)i;
            }
        }
        chosen = best;
    } else {
        const float invT = 1.0f / m_opt.temperature;
        std::vector<float> probs(result.visits.size(), 0.0f);
        double sum = 0.0;
        for (size_t i = 0; i < result.visits.size(); i++) {
            probs[i] = std::pow((float)result.visits[i], invT);
            sum += probs[i];
        }
        if (sum <= 0.0) {
            chosen = 0;
        } else {
            const double u = (double)m_rng.uniform01() * sum;
            double acc = 0.0;
            chosen = (int)probs.size() - 1;
            for (size_t i = 0; i < probs.size(); i++) {
                acc += probs[i];
                if (u < acc) {
                    chosen = (int)i;
                    break;
                }
            }
        }
    }
    result.bestIndex = root.children[(size_t)chosen].actionIdx;
    result.move = root.children[(size_t)chosen].move;
    {
        const Node &bc = root.children[(size_t)chosen];
        result.bestValue = bc.terminal ? bc.value
                                       : (bc.visits > 0 ? bc.valueSum / (float)bc.visits : 0.0f);
    }
    result.note = "iters=" + std::to_string(m_opt.iterations) +
                  ", nodes=" + std::to_string(m_root.size()) +
                  ", leafEvals=" + std::to_string(leafEvals);
    return result;
}

MctsResult searchOnce(const Board &board, const std::vector<uint64_t> &history,
                      const LeafFn &leaf, const MctsOptions &opt)
{
    Searcher s(opt);
    return s.search(board, history, leaf);
}

LeafFn makeNetLeaf(rlcommon::nn::INet &net)
{
    return [&net](const Board &board, const std::vector<uint64_t> &history,
                  LeafEval &out) {
        static thread_local std::vector<float> feat;
        static thread_local std::vector<float> aux;
        feat.resize((size_t)nn::kInputDim);
        aux.resize((size_t)nn::kAuxDim);
        nn::encodePosition(board, history, feat.data(), aux.data());
        const rlcommon::nn::NetOut o = net.forward(feat.data(), aux.data());
        out.prior.assign((size_t)nn::kActionDim, 0.0f);
        std::copy(o.policy.data(), o.policy.data() + nn::kActionDim, out.prior.data());
        out.value = o.value;
        out.fromNet = true;
        return true;
    };
}

LeafFn makeRolloutLeaf(int maxPly, uint64_t seed)
{
    static std::atomic<uint64_t> counter{ 0 };
    const uint64_t base = seed ? seed : 0x9E3779B9ull;
    return [maxPly, base](const Board &board, const std::vector<uint64_t> &history,
                          LeafEval &out) {
        (void)history;
        const uint64_t k = ++counter;
        rlcommon::nn::Rng rng(base ^ (k * 0x9E3779B97F4A7C15ull));
        Board b = board;
        std::vector<Move> legal;
        float value = 0.0f;
        for (int ply = 0; ply < maxPly; ply++) {
            Board::DrawReason why = Board::NOT_DRAW;
            const Board::Result r = b.result(&why);
            if (r != Board::ONGOING) {
                if (r != Board::DRAW) {
                    const bool whiteWon = (r == Board::WHITE_WIN);
                    const bool moverIsWhite = (b.sideToMove() == WHITE);
                    value = (whiteWon == moverIsWhite) ? 1.0f : -1.0f;
                }
                break;
            }
            legal.clear();
            b.generateLegal(legal);
            if (legal.empty()) {
                break;
            }
            const int pick = rng.randInt((int)legal.size());
            Move m = legal[(size_t)pick];
            b.makeMove(m);
        }
        out.prior.assign((size_t)nn::kActionDim, 0.0f);
        out.value = value;
        out.fromNet = false;
        return true;
    };
}

} // namespace mcts
} // namespace intl
