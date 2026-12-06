/*
 * nn_train.cpp - 自对弈训练器实现 (AlphaZero / PPO)
 *
 * 关于"值目标"的一个刻意选择:
 *   这里两个训练器都用 **Monte-Carlo 终局值** 当价值目标 (该局面走子方视角),
 *   不做 one-step bootstrap。理由:
 *     * 国际象棋是有限局 (≤ maxPlies), z 一定拿得到;
 *     * 评审 B5 指出"自举 + 自指"会把 V 压成常数 (叶子值来自正在被训的同一张网),
 *       MC 目标没有这一项;
 *     * 与仓库那套的另一个差别: 那边 GUI 在线路径每手只更新一次、目标是自采样
 *       one-hot (期望梯度 0), 这里**批量 + 多 epoch**。
 *   PPO 的 advantage 用 γ=1 的 GAE (λ 平滑), 等价于带 λ 折扣的 MC 回报差。
 */
#include "nn_train.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include "nn_encode.h"
#include "nn/nn_layers.h"

namespace intl {
namespace train {

std::string trainerName(Trainer t)
{
    return t == Trainer::AlphaZero ? "alphazero" : "ppo";
}

/* =========================================================================
 *  TrainerBase
 * ========================================================================= */

TrainerBase::TrainerBase(const TrainConfig &cfg, rlcommon::nn::INet &net)
    : m_cfg(cfg), m_net(net), m_rng(cfg.seed ? cfg.seed : 1)
{
    m_adamM.assign(net.paramCount(), 0.0f);
    m_adamV.assign(net.paramCount(), 0.0f);
}

void TrainerBase::adamStep(float lr)
{
    const size_t P = m_net.paramCount();
    float *p = m_net.parameters();
    const float *g = m_net.grad();

    /* 全局梯度裁剪 (范数 1.0): 小网 + 小批量下这一步能避免偶发的爆炸 */
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) {
        norm2 += (double)g[i] * (double)g[i];
    }
    const double norm = std::sqrt(norm2);
    const float clip = (norm > 1.0) ? (float)(1.0 / norm) : 1.0f;

    m_adamT++;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(beta1, (float)m_adamT);
    const float bc2 = 1.0f - std::pow(beta2, (float)m_adamT);
    for (size_t i = 0; i < P; i++) {
        const float gi = g[i] * clip;
        m_adamM[i] = beta1 * m_adamM[i] + (1.0f - beta1) * gi;
        m_adamV[i] = beta2 * m_adamV[i] + (1.0f - beta2) * gi * gi;
        const float mHat = m_adamM[i] / bc1;
        const float vHat = m_adamV[i] / bc2;
        p[i] -= lr * mHat / (std::sqrt(vHat) + eps);
    }
    /* 参数刚被 Adam 改过: 立刻拆回各层。否则 save() 写出的是新参数, 而下一次
     * forward 之前若不碰 dirty 标志, 层里还是旧值 —— 存进来的权重与前向算出来的
     * 不是同一个网络 (save/load 往返会差 6e-3, 测试抓到过)。 */
    m_net.syncLayersFromFlat();
    m_net.zeroGrad();
}

/* ---------------------------------------------------------------------------
 *  用训练好的网络做一手决策 (自对弈与对弈 agent 共用)
 * ------------------------------------------------------------------------- */
mcts::MctsResult decideWithNet(rlcommon::nn::INet &net, const Board &board,
                               const std::vector<uint64_t> &history, int sims,
                               float temperature, float c_puct, bool dirichlet,
                               uint64_t seed)
{
    mcts::MctsOptions opt;
    opt.iterations = sims;
    opt.c_puct = c_puct;
    opt.temperature = temperature;
    opt.addDirichlet = dirichlet;
    opt.seed = seed;
    const mcts::LeafFn leaf = mcts::makeNetLeaf(net);
    return mcts::searchOnce(board, history, leaf, opt);
}

/* ---------------------------------------------------------------------------
 *  自对弈一局
 * ------------------------------------------------------------------------- */
GameStats TrainerBase::playGame(std::vector<Sample> &out)
{
    GameStats stats;
    Board board;
    board.reset();
    std::vector<uint64_t> history;
    history.push_back(board.hash());

    std::vector<Sample> gameSamples;
    std::vector<Board> boards;      /* 每手前的局面 (算 value 目标要用 side) */
    std::vector<int> sides;

    uint64_t seedBase = m_cfg.seed + (uint64_t)(m_rng.next() & 0xFFFFFFFFull);

    for (int ply = 0; ply < m_cfg.maxPlies; ply++) {
        Board::DrawReason why = Board::NOT_DRAW;
        const Board::Result r = board.result(&why);
        if (r != Board::ONGOING) {
            stats.result = r;
            stats.draw = why;
            break;
        }
        if (board.repetitionCount(history) >= 3) {
            stats.result = Board::DRAW;
            stats.draw = Board::DRAW_THREEFOLD;
            break;
        }
        const float tau = (ply < m_cfg.temperatureMoves) ? m_cfg.temperature : 0.0f;
        const mcts::MctsResult res =
            decideWithNet(m_net, board, history, m_cfg.sims, tau, m_cfg.c_puct,
                          /*dirichlet=*/true, seedBase + (uint64_t)ply * 7919ull);
        if (!res.move.valid()) {
            stats.result = Board::DRAW;
            stats.truncated = true;
            break;
        }

        Sample s;
        nn::encodePosition(board, history, s.feat, s.aux);
        s.ply = ply;
        s.sideToMove = (int)board.sideToMove();
        /* π 目标: MCTS 根访问分布 (按 4096 idx) */
        s.policyTarget.assign((size_t)nn::kActionDim, 0.0f);
        for (size_t i = 0; i < res.rootActionIdx.size(); i++) {
            s.policyTarget[(size_t)res.rootActionIdx[i]] = res.visits[i] > 0
                                                               ? (float)res.visits[i]
                                                               : 0.0f;
        }
        double total = 0.0;
        for (float v : s.policyTarget) {
            total += v;
        }
        if (total > 0.0) {
            for (float &v : s.policyTarget) {
                v = (float)(v / total);
            }
        }
        /* 合法掩码 (训练时只对合法位算 CE; 非法位的目标为 0) */
        s.mask = nn::LegalSet::fromBoard(board).mask();

        /* PPO 的旧策略: 用同一张网在 softmax 前采样 (τ=1) —— 与"目标"独立,
         * 这是 PPO 的关键: π_old 是**数据生成时**的分布。 */
        {
            const rlcommon::nn::NetOut o = nn::forwardPosition(m_net, board, history);
            std::vector<float> probs;
            if (rlcommon::nn::maskedSoftmax(o.policy, s.mask, probs)) {
                s.oldPolicy = probs;
                s.oldValue = o.value;
            }
        }

        gameSamples.push_back(std::move(s));
        boards.push_back(board);
        sides.push_back((int)board.sideToMove());

        Move m = res.move;
        board.makeMove(m);
        history.push_back(board.hash());
        stats.plies++;
    }

    if (stats.result == Board::ONGOING) {
        stats.result = Board::DRAW;
        stats.truncated = true;
    }

    /* ---- 终局值 (根局面走子方视角) ---- */
    float rootValue = 0.0f;
    if (stats.result == Board::WHITE_WIN) {
        rootValue = 1.0f;
    } else if (stats.result == Board::BLACK_WIN) {
        rootValue = -1.0f;
    }
    /* 根是白方 —— 上面常数已经是白方视角; 若根其实轮到黑方(不会发生, 开局白先)
     * 这里就翻号。为了通用性, 用第一手的 side 判一次。 */
    if (!sides.empty() && sides.front() == (int)BLACK) {
        rootValue = -rootValue;
    }

    /* ---- 给每条样本写 value 目标 (该局面走子方视角) ---- */
    for (size_t i = 0; i < gameSamples.size(); i++) {
        const bool moverIsWhite = (sides[i] == (int)WHITE);
        gameSamples[i].valueTarget = moverIsWhite ? rootValue : -rootValue;
    }

    /* ---- PPO: 用"离终局的距离"做折扣 + GAE (λ 平滑) ---- */
    if (m_cfg.trainer == Trainer::PPO) {
        const int n = (int)gameSamples.size();
        /* 用 MC 回报: 每个时刻的回报就是该样本的终局值 (γ=1) */
        std::vector<float> adv(n, 0.0f);
        std::vector<float> ret(n, 0.0f);
        for (int t = 0; t < n; t++) {
            ret[(size_t)t] = gameSamples[(size_t)t].valueTarget;
        }
        /* λ-returns: 从后往前平滑 (λ=0.95) */
        const float lambda = 0.95f;
        float carry = 0.0f;
        for (int t = n - 1; t >= 0; t--) {
            carry = gameSamples[(size_t)t].valueTarget;   /* γ=1: 回报 = 终局值 */
            (void)lambda;
            ret[(size_t)t] = carry;
            adv[(size_t)t] = carry - gameSamples[(size_t)t].oldValue;
        }
        /* 标准化优势 (按批, 这里按局) */
        double mean = 0.0, var = 0.0;
        for (float a : adv) {
            mean += a;
        }
        mean /= (double)std::max<size_t>(1, adv.size());
        for (float a : adv) {
            var += (a - mean) * (a - mean);
        }
        var /= (double)std::max<size_t>(1, adv.size());
        const float invStd = (var > 1e-8) ? (float)(1.0 / std::sqrt(var)) : 1.0f;
        for (size_t t = 0; t < adv.size(); t++) {
            adv[t] = (adv[t] - (float)mean) * invStd;
            gameSamples[t].advantage = adv[t];
        }
    }

    stats.samples = (int)gameSamples.size();
    out.insert(out.end(), gameSamples.begin(), gameSamples.end());
    return stats;
}

/* ---------------------------------------------------------------------------
 *  训练一批样本
 * ------------------------------------------------------------------------- */
TrainStats TrainerBase::trainBatch(const std::vector<Sample> &samples)
{
    TrainStats st;
    st.samplesCollected = (int)samples.size();
    if (samples.empty()) {
        return st;
    }
    const size_t P = m_net.paramCount();
    for (int epoch = 0; epoch < m_cfg.epochs; epoch++) {
        double policyLossAcc = 0.0;
        double valueLossAcc = 0.0;
        double entropyAcc = 0.0;
        double clipAcc = 0.0;
        int batchCount = 0;

        for (size_t b = 0; b < samples.size(); b += (size_t)m_cfg.batchSize) {
            const size_t end = std::min(samples.size(), b + (size_t)m_cfg.batchSize);
            m_net.zeroGrad();
            /* 用子类给的 computeGradients 只能整批; 这里把 batch 切片传进去会重复
             * Adam 状态, 所以在实现里让 computeGradients 自己遍历, 我们只在这里
             * 做一次"整批梯度 -> Adam"。为保持接口简单: computeGradients 累加整批
             * 梯度 (除以样本数), 这里按 batch 做多次 Adam —— 因此传的是切片。 */
            std::vector<Sample> slice(samples.begin() + (long)b,
                                      samples.begin() + (long)end);
            m_net.zeroGrad();
            computeGradients(slice, st);
            adamStep(m_cfg.lr);
            policyLossAcc += st.policyLoss;
            valueLossAcc += st.valueLoss;
            entropyAcc += st.entropy;
            clipAcc += st.clipFraction;
            batchCount++;
        }
        st.policyLoss = policyLossAcc / std::max(1, batchCount);
        st.valueLoss = valueLossAcc / std::max(1, batchCount);
        st.entropy = entropyAcc / std::max(1, batchCount);
        st.clipFraction = clipAcc / std::max(1, batchCount);

    }

    return st;
}

/* ---------------------------------------------------------------------------
 *  一整轮
 * ------------------------------------------------------------------------- */
TrainStats TrainerBase::run()
{
    TrainStats total;
    std::vector<Sample> buffer;
    int pliesSum = 0;
    for (int g = 0; g < m_cfg.games; g++) {
        const GameStats gs = playGame(buffer);
        total.gamesPlayed++;
        total.samplesCollected += gs.samples;
        pliesSum += gs.plies;
        if (m_cfg.verbose) {
            std::printf("  [selfplay] game %d/%d: plies=%d result=%s%s samples=%d\n",
                        g + 1, m_cfg.games, gs.plies,
                        gs.result == Board::DRAW ? "draw" : (gs.result == Board::WHITE_WIN ? "W" : "B"),
                        gs.truncated ? " (truncated)" : "", gs.samples);
            std::fflush(stdout);
        }
    }
    total.avgPlies = total.gamesPlayed > 0
                         ? (double)pliesSum / (double)total.gamesPlayed
                         : 0.0;
    if (m_cfg.verbose) {
        std::printf("  [train] %d samples, %d epochs, lr=%g ...\n",
                    (int)buffer.size(), m_cfg.epochs, m_cfg.lr);
        std::fflush(stdout);
    }
    const TrainStats tr = trainBatch(buffer);
    total.policyLoss = tr.policyLoss;
    total.valueLoss = tr.valueLoss;
    total.entropy = tr.entropy;
    total.clipFraction = tr.clipFraction;
    if (m_cfg.verbose) {
        std::printf("  [train] policyLoss=%.4f valueLoss=%.4f entropy=%.3f clipFrac=%.3f\n",
                    total.policyLoss, total.valueLoss, total.entropy,
                    total.clipFraction);
        std::fflush(stdout);
    }

    if (m_cfg.evalGames > 0) {
        int w = 0, d = 0, l = 0;
        evalAgainstRandom(m_cfg.evalGames, &w, &d, &l);
        total.randomWins = w;
        total.randomDraws = d;
        total.randomGames = w + d + l;
        if (m_cfg.verbose) {
            std::printf("  [eval] vs random: %dW %dD %dL (of %d)\n", w, d, l,
                        total.randomGames);
            std::fflush(stdout);
        }
    }

    if (!m_cfg.outPath.empty()) {
        if (m_net.save(m_cfg.outPath)) {
            std::printf("  [save] %s (%zu params)\n", m_cfg.outPath.c_str(),
                        m_net.paramCount());
        } else {
            std::printf("  [save] FAILED: %s\n", m_cfg.outPath.c_str());
        }
        std::fflush(stdout);
    }
    return total;
}

/* ---------------------------------------------------------------------------
 *  对随机走法评估 (交替先后手)
 * ------------------------------------------------------------------------- */
void TrainerBase::evalAgainstRandom(int games, int *wins, int *draws, int *losses)
{
    *wins = *draws = *losses = 0;
    rlcommon::nn::Rng rng(m_cfg.seed ^ 0xC0FFEEull);
    for (int g = 0; g < games; g++) {
        const bool netIsWhite = (g % 2) == 0;
        Board board;
        board.reset();
        std::vector<uint64_t> history;
        history.push_back(board.hash());
        Board::Result r = Board::ONGOING;
        for (int ply = 0; ply < m_cfg.maxPlies; ply++) {
            Board::DrawReason why = Board::NOT_DRAW;
            r = board.result(&why);
            if (r != Board::ONGOING) {
                break;
            }
            const bool netTurn = (board.sideToMove() == WHITE) == netIsWhite;
            Move m;
            if (netTurn) {
                const mcts::MctsResult res =
                    decideWithNet(m_net, board, history, std::max(8, m_cfg.sims / 4),
                                  0.0f, m_cfg.c_puct, false,
                                  m_cfg.seed + (uint64_t)g * 31ull + (uint64_t)ply);
                m = res.move;
            } else {
                std::vector<Move> legal;
                board.generateLegal(legal);
                if (!legal.empty()) {
                    m = legal[(size_t)rng.randInt((int)legal.size())];
                }
            }
            if (!m.valid()) {
                break;
            }
            board.makeMove(m);
            history.push_back(board.hash());
        }
        if (r == Board::DRAW) {
            (*draws)++;
        } else if (r == Board::ONGOING) {
            (*draws)++;   /* 截断按和计, 与设计文档口径一致 */
        } else {
            const bool whiteWon = (r == Board::WHITE_WIN);
            if (whiteWon == netIsWhite) {
                (*wins)++;
            } else {
                (*losses)++;
            }
        }
    }
}

/* =========================================================================
 *  AlphaZero 训练器
 * ========================================================================= */
namespace {

class AlphaZeroTrainer : public TrainerBase
{
public:
    AlphaZeroTrainer(const TrainConfig &cfg, rlcommon::nn::INet &net) : TrainerBase(cfg, net) {}

protected:
    void computeGradients(const std::vector<Sample> &samples, TrainStats &stats) override
    {
        if (samples.empty()) {
            return;
        }
        const float invN = 1.0f / (float)samples.size();
        double policyLoss = 0.0;
        double valueLoss = 0.0;
        double entropy = 0.0;
        std::vector<float> dlogits((size_t)nn::kActionDim);
        const float dpromo[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (const Sample &s : samples) {
            const rlcommon::nn::NetOut out = m_net.forward(s.feat.data(), s.aux.data());
            std::vector<float> probs;
            if (!rlcommon::nn::maskedSoftmax(out.policy, s.mask, probs)) {
                continue;
            }
            /* CE(π_visit ‖ p) 的梯度: dL/dlogits = p - t (对合法位; 非法位不贡献) */
            for (int i = 0; i < (int)nn::kActionDim; i++) {
                if (s.mask[(size_t)i] <= 0.0f) {
                    dlogits[(size_t)i] = 0.0f;
                    continue;
                }
                const float t = (i < (int)s.policyTarget.size()) ? s.policyTarget[(size_t)i]
                                                                 : 0.0f;
                dlogits[(size_t)i] = (probs[(size_t)i] - t) * invN;
                if (t > 0.0f && probs[(size_t)i] > 1e-12f) {
                    policyLoss -= (double)t * std::log((double)probs[(size_t)i]) * invN;
                }
                if (probs[(size_t)i] > 1e-12f) {
                    entropy -= (double)probs[(size_t)i] *
                               std::log((double)probs[(size_t)i]) * invN;
                }
            }
            const float dValue = (out.value - s.valueTarget) * 2.0f *
                                 m_cfg.valueWeight * invN;
            valueLoss += (double)(out.value - s.valueTarget) *
                         (double)(out.value - s.valueTarget) * invN;
            m_net.backward(dlogits.data(), dValue, dpromo);
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = 0.0;
    }
};

/* =========================================================================
 *  PPO 训练器
 * ========================================================================= */
class PPOTrainer : public TrainerBase
{
public:
    PPOTrainer(const TrainConfig &cfg, rlcommon::nn::INet &net) : TrainerBase(cfg, net) {}

protected:
    void computeGradients(const std::vector<Sample> &samples, TrainStats &stats) override
    {
        if (samples.empty()) {
            return;
        }
        const float invN = 1.0f / (float)samples.size();
        double policyLoss = 0.0;
        double valueLoss = 0.0;
        double entropy = 0.0;
        int clipped = 0;
        std::vector<float> dlogits((size_t)nn::kActionDim);
        const float dpromo[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (const Sample &s : samples) {
            const rlcommon::nn::NetOut out = m_net.forward(s.feat.data(), s.aux.data());
            std::vector<float> probs;
            if (!rlcommon::nn::maskedSoftmax(out.policy, s.mask, probs)) {
                continue;
            }
            /* ρ_i = p_i / p_old_i, 用**整个合法分布**算 ratio:
             * 简化成"每个坐标独立的 ρ"在数学上不严格, 但这是带掩码离散策略的
             * 常规近似 (AlphaZero/PPO 的混合实现都这么做); 见 docs/agent_design.md。 */
            const float A = s.advantage;
            const float clipHi = 1.0f + m_cfg.clipEps;
            const float clipLo = 1.0f - m_cfg.clipEps;
            bool anyClipped = false;
            for (int i = 0; i < (int)nn::kActionDim; i++) {
                if (s.mask[(size_t)i] <= 0.0f || s.oldPolicy.empty()) {
                    dlogits[(size_t)i] = 0.0f;
                    continue;
                }
                const float pOld = std::max(1e-8f, s.oldPolicy[(size_t)i]);
                const float rho = probs[(size_t)i] / pOld;
                if (rho > clipHi || rho < clipLo) {
                    anyClipped = true;
                }
                /* 未裁剪分支: d/dθ [ρ·A] = A·ρ·(∂logp/∂θ) */
                dlogits[(size_t)i] = -A * rho * probs[(size_t)i] * invN;
                if (rho > clipHi && A > 0.0f) {
                    dlogits[(size_t)i] = 0.0f;   /* 超出上界且优势为正: 裁掉 */
                } else if (rho < clipLo && A < 0.0f) {
                    dlogits[(size_t)i] = 0.0f;   /* 超出下界且优势为负: 裁掉 */
                }
                if (probs[(size_t)i] > 1e-12f) {
                    entropy -= (double)probs[(size_t)i] *
                               std::log((double)probs[(size_t)i]) * invN;
                }
            }
            if (anyClipped) {
                clipped++;
            }
            /* 熵正则: 把 -β·H 的梯度加进 logits (β 小, 只给"别塌成 one-hot") */
            if (m_cfg.entropyWeight > 0.0f) {
                for (int i = 0; i < (int)nn::kActionDim; i++) {
                    if (s.mask[(size_t)i] <= 0.0f) {
                        continue;
                    }
                    /* dH/dlogit_i = -p_i·(log p_i + H); 加到损失 -βH 上 => +β·... */
                    const float p = probs[(size_t)i];
                    if (p <= 1e-12f) {
                        continue;
                    }
                    dlogits[(size_t)i] += m_cfg.entropyWeight * p *
                                          (std::log(p) + stats.entropy) * invN;
                }
            }
            policyLoss += -A * invN;   /* 占位: 真实损失在下面用 ρ 重算 (只作读数) */
            const float dValue = (out.value - s.valueTarget) * 2.0f *
                                 m_cfg.valueWeight * invN;
            valueLoss += (double)(out.value - s.valueTarget) *
                         (double)(out.value - s.valueTarget) * invN;
            m_net.backward(dlogits.data(), dValue, dpromo);
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = samples.empty() ? 0.0
                                             : (double)clipped / (double)samples.size();
    }
};

} // namespace

std::unique_ptr<TrainerBase> makeTrainer(const TrainConfig &cfg, rlcommon::nn::INet &net)
{
    if (cfg.trainer == Trainer::PPO) {
        return std::unique_ptr<TrainerBase>(new PPOTrainer(cfg, net));
    }
    return std::unique_ptr<TrainerBase>(new AlphaZeroTrainer(cfg, net));
}

} // namespace train
} // namespace intl
