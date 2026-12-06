/*
 * selfplay.cpp - 游戏无关的 PUCT 搜索与训练循环
 *
 * 结构 (与自对弈的物理过程一一对应):
 *   searchPuct():  一棵树; 每个节点只存"从父节点过来的动作索引"; 沿路径
 *                  make / undo 维护当前局面 (用 IGameEnv 的 clone + step + undo)。
 *   playGame():    从空局开始, 每 ply 一次 searchPuct, 把 (编码, π/oldPolicy, z) 收进样本。
 *   trainBatch():  批量 + 多 epoch 的 Adam; 梯度由子类按训练目标给。
 *
 * 所有"游戏相关"的东西都从 IGameEnv 来:
 *   encodeState / legalActions / step / undo / result / sideToMove / hash
 */
#include "alg/selfplay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rlcommon {

namespace {

/* 把动作索引映射成"1..N"的局部分布 (只对合法动作), 供 π 目标用 */
void normalizeMasked(std::vector<float> &p, const std::vector<int> &legal)
{
    double total = 0.0;
    for (int a : legal) {
        if (a >= 0 && a < (int)p.size()) {
            total += p[(size_t)a] > 0.0f ? p[(size_t)a] : 0.0f;
        }
    }
    if (total <= 0.0) {
        const float uni = legal.empty() ? 0.0f : 1.0f / (float)legal.size();
        std::fill(p.begin(), p.end(), 0.0f);
        for (int a : legal) {
            if (a >= 0 && a < (int)p.size()) {
                p[(size_t)a] = uni;
            }
        }
        return;
    }
    const float inv = (float)(1.0 / total);
    std::vector<float> tmp(p.size(), 0.0f);
    for (int a : legal) {
        if (a >= 0 && a < (int)p.size()) {
            tmp[(size_t)a] = (p[(size_t)a] > 0.0f ? p[(size_t)a] : 0.0f) * inv;
        }
    }
    p.swap(tmp);
}

/* 采样: 按权重 (访问数^1/T) 抽一个 */
int sampleByWeights(const std::vector<float> &w, nn::Rng &rng)
{
    double total = 0.0;
    for (float x : w) {
        total += x > 0.0f ? x : 0.0f;
    }
    if (total <= 0.0) {
        return w.empty() ? -1 : 0;
    }
    const double u = (double)rng.uniform01() * total;
    double acc = 0.0;
    for (size_t i = 0; i < w.size(); i++) {
        acc += w[i] > 0.0f ? w[i] : 0.0f;
        if (u < acc) {
            return (int)i;
        }
    }
    return (int)w.size() - 1;
}

} // namespace

/* =========================================================================
 *  Evaluator 实现
 * ========================================================================= */

bool NetEvaluator::evaluate(IGameEnv &current, Evaluation &out)
{
    m_feat.resize((size_t)current.stateDim());
    current.encodeState(m_feat.data());
    const nn::NetOut o = m_net.forward(m_feat.data(), nullptr);
    out.prior = o.policy.vec();
    out.value = o.value;
    out.fromNetwork = true;
    if (!o.promo.empty()) {
        out.promo = o.promo.vec();
    }
    return true;
}

int NetEvaluator::actionDim() const
{
    return (int)m_net.config().actionDim;
}

RolloutEvaluator::RolloutEvaluator(int maxPly, uint64_t seed)
    : m_maxPly(maxPly > 0 ? maxPly : 200), m_seed(seed ? seed : 0x9E3779B9ull)
{
}

bool RolloutEvaluator::evaluate(IGameEnv &current, Evaluation &out)
{
    /* 用 clone 滚随机对局: 不碰调用方的环境 */
    std::unique_ptr<IGameEnv> sim(current.clone());
    const int maxPly = m_maxPly;
    const uint64_t call = ++m_calls;
    nn::Rng rng(m_seed ^ (call * 0x9E3779B97F4A7C15ull));
    std::vector<int> legal;
    for (int ply = 0; ply < maxPly; ply++) {
        if (sim->result() != EnvResult::ONGOING) {
            break;
        }
        legal.clear();
        for (int a : sim->legalActions()) {
            legal.push_back(a);
        }
        if (legal.empty()) {
            break;
        }
        const int pick = legal[(size_t)rng.randInt((int)legal.size())];
        sim->step(pick);
    }
    /* 把终局值换算成"叶子局面走子方"视角 */
    out.value = 0.0f;
    if (sim->result() != EnvResult::ONGOING) {
        out.value = terminalValueFor(sim->result(), sim->sideToMove());
    }
    out.prior.assign((size_t)actionDim(), 0.0f);
    out.fromNetwork = false;
    return true;
}

int RolloutEvaluator::actionDim() const
{
    return -1;   /* 未知: 由调用方从环境取 */
}

/* =========================================================================
 *  PUCT 搜索
 * ========================================================================= */

int searchPuct(IGameEnv &game, Evaluator &eval, const SearchOptions &opt,
               SearchResult &out)
{
    struct Node
    {
        int visits = 0;
        float valueSum = 0.0f;    /* 本节点走子方视角累积 */
        float value = 0.0f;       /* 展开时叶子给的值 (本节点走子方视角) */
        float prior = 0.0f;
        bool expanded = false;
        bool terminal = false;
        float terminalValue = 0.0f;
        std::vector<std::unique_ptr<Node>> children;
        std::vector<int> actions;   /* 与 children 对齐 */
    };

    out = SearchResult();
    nn::Rng rng(opt.seed ? opt.seed : 1);
    Node root;

    int leafEvals = 0;
    auto terminalOf = [](const IGameEnv &env) {
        return env.result();
    };

    auto expand = [&](Node &node) {
        if (node.expanded) {
            return;
        }
        const EnvResult r = terminalOf(game);
        if (r != EnvResult::ONGOING) {
            node.terminal = true;
            node.terminalValue = terminalValueFor(r, game.sideToMove());
            node.value = node.terminalValue;
            node.expanded = true;
            return;
        }
        Evaluation ev;
        if (!eval.evaluate(game, ev)) {
            ev.prior.assign((size_t)game.actionDim(), 0.0f);
            ev.value = 0.0f;
        }
        leafEvals++;
        node.value = std::max(-1.0f, std::min(1.0f, ev.value));
        const std::vector<int> &legal = game.legalActions();
        if (legal.empty()) {
            node.terminal = true;
            node.terminalValue = 0.0f;
            node.value = 0.0f;
            node.expanded = true;
            return;
        }
        std::vector<float> prior = ev.prior;
        if ((int)prior.size() < game.stateDim()) {
            prior.resize((size_t)game.stateDim(), 0.0f);
        }
        if (opt.addDirichlet) {
            const float n = (float)legal.size();
            for (int a : legal) {
                if (a >= 0 && a < (int)prior.size()) {
                    prior[(size_t)a] = prior[(size_t)a] * (1.0f - opt.dirichletEps) +
                                       opt.dirichletEps / n;
                }
            }
        }
        /* 只保留合法动作 */
        std::vector<std::pair<int, float>> items;
        for (int a : legal) {
            const float p = (a >= 0 && a < (int)prior.size()) ? prior[(size_t)a] : 0.0f;
            items.emplace_back(a, std::max(p, 1e-6f));
        }
        std::stable_sort(items.begin(), items.end(),
                         [](const std::pair<int, float> &x, const std::pair<int, float> &y) {
                             return x.second > y.second;
                         });
        node.children.clear();
        node.actions.clear();
        for (auto &it : items) {
            auto ch = std::make_unique<Node>();
            ch->prior = it.second;
            node.children.push_back(std::move(ch));
            node.actions.push_back(it.first);
        }
        node.expanded = true;
    };

    for (int it = 0; it < opt.iterations; it++) {
        /* 从根下降 (根的局面当前就是 game 的局面) */
        std::vector<IGameEnv *> pathGame;   /* 每层一个克隆, pathGame[0] 是根局面的克隆 */
        std::vector<Node *> path;

        static thread_local std::unique_ptr<IGameEnv> rootCopy;
        rootCopy.reset(game.clone());
        auto *curGame = rootCopy.get();
        auto *cur = &root;
        path.push_back(cur);
        for (;;) {
            if (!cur->expanded || cur->terminal || cur->children.empty()) {
                break;
            }
            /* PUCT (父方视角) */
            const float parentQ = cur->visits > 0 ? cur->valueSum / (float)cur->visits : 0.0f;
            const float sqrtPat = std::sqrt((float)cur->visits + 1.0f);
            int best = 0;
            float bestScore = -1e30f;
            for (size_t i = 0; i < cur->children.size(); i++) {
                const Node &ch = *cur->children[i];
                float q;
                if (ch.visits > 0) {
                    q = ch.valueSum / (float)ch.visits;
                } else if (ch.terminal) {
                    q = ch.value;
                } else {
                    q = parentQ - opt.fpuReduction;
                }
                const float u = opt.c_puct * ch.prior * sqrtPat / (1.0f + (float)ch.visits);
                if (q + u > bestScore) {
                    bestScore = q + u;
                    best = (int)i;
                }
            }
            curGame->step(cur->actions[(size_t)best]);
            cur = cur->children[(size_t)best].get();
            path.push_back(cur);
        }

        expand(*cur);

        /* 回传: 叶值按"与叶子的距离"翻号; 节点值一律存"本节点走子方视角" */
        const int last = (int)path.size() - 1;
        const float leafVal = cur->value;
        for (int i = last; i >= 0; i--) {
            const int dist = last - i;
            const float v = ((dist % 2) == 0) ? leafVal : -leafVal;
            path[(size_t)i]->visits++;
            path[(size_t)i]->valueSum += v;
        }
        /* 恢复 (rootCopy 是克隆, 下一次迭代重建) */
        (void)pathGame;
    }

    out.leafEvals = leafEvals;
    double totalVisits = 0.0;
    for (auto &ch : root.children) {
        totalVisits += ch->visits;
    }
    out.expandedNodes = 1 + (int)root.children.size();
    out.rootValue = root.visits > 0 ? root.valueSum / (float)root.visits : 0.0f;
    if (root.children.empty()) {
        out.note = "no legal action";
        return -1;
    }
    out.rootPolicy.assign((size_t)game.actionDim(), 0.0f);
    for (size_t i = 0; i < root.children.size(); i++) {
        out.actions.push_back(root.actions[i]);
        out.visits.push_back(root.children[i]->visits);
        out.rootPolicy[(size_t)root.actions[i]] =
            totalVisits > 0.0 ? (float)(root.children[i]->visits / totalVisits) : 0.0f;
    }

    int chosen = 0;
    if (opt.temperature <= 1e-6f) {
        for (size_t i = 1; i < out.visits.size(); i++) {
            if (out.visits[i] > out.visits[(size_t)chosen]) {
                chosen = (int)i;
            }
        }
    } else {
        const float invT = 1.0f / opt.temperature;
        std::vector<float> w(out.visits.size(), 0.0f);
        for (size_t i = 0; i < out.visits.size(); i++) {
            w[i] = std::pow((float)out.visits[i], invT);
        }
        chosen = sampleByWeights(w, rng);
        if (chosen < 0) {
            chosen = 0;
        }
    }
    out.action = out.actions[(size_t)chosen];
    out.bestValue = root.children[(size_t)chosen]->terminal
                        ? root.children[(size_t)chosen]->value
                        : (root.children[(size_t)chosen]->visits > 0
                               ? root.children[(size_t)chosen]->valueSum /
                                     (float)root.children[(size_t)chosen]->visits
                               : 0.0f);
    out.note = "iters=" + std::to_string(opt.iterations) +
               ", nodes=" + std::to_string(out.expandedNodes) +
               ", leafEvals=" + std::to_string(leafEvals);
    return out.action;
}


/* =========================================================================
 *  TrainerBase: 自对弈 + 训练循环
 * ========================================================================= */

std::string trainerName(Trainer t)
{
    return t == Trainer::AlphaZero ? "alphazero" : "ppo";
}

TrainerBase::TrainerBase(const TrainConfig &cfg, nn::INet &net, EnvFactory envFactory)
    : m_cfg(cfg), m_net(net), m_envFactory(std::move(envFactory)), m_rng(cfg.seed ? cfg.seed : 1)
{
    m_adamM.assign(net.paramCount(), 0.0f);
    m_adamV.assign(net.paramCount(), 0.0f);
}

float terminalValueFor(EnvResult r, int side)
{
    if (r == EnvResult::DRAW) {
        return 0.0f;
    }
    if (r == EnvResult::FIRST_WINS) {
        return side == 0 ? 1.0f : -1.0f;
    }
    if (r == EnvResult::SECOND_WINS) {
        return side == 0 ? -1.0f : 1.0f;
    }
    return 0.0f;
}

std::vector<int> TrainerBase::legalOf(IGameEnv &env)
{
    std::vector<int> out;
    out.reserve(env.legalActions().size());
    for (int a : env.legalActions()) {
        out.push_back(a);
    }
    return out;
}

void TrainerBase::adamStep(float lr)
{
    const size_t P = m_net.paramCount();
    float *p = m_net.parameters();
    const float *g = m_net.grad();
    double norm2 = 0.0;
    for (size_t i = 0; i < P; i++) {
        norm2 += (double)g[i] * (double)g[i];
    }
    const float clip = norm2 > 1.0 ? (float)(1.0 / std::sqrt(norm2)) : 1.0f;
    m_adamT++;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, (float)m_adamT);
    const float bc2 = 1.0f - std::pow(b2, (float)m_adamT);
    for (size_t i = 0; i < P; i++) {
        const float gi = g[i] * clip;
        m_adamM[i] = b1 * m_adamM[i] + (1.0f - b1) * gi;
        m_adamV[i] = b2 * m_adamV[i] + (1.0f - b2) * gi * gi;
        p[i] -= lr * (m_adamM[i] / bc1) / (std::sqrt(m_adamV[i] / bc2) + eps);
    }
    m_net.syncLayersFromFlat();
    m_net.zeroGrad();
}

GameStats TrainerBase::playGame(std::vector<Sample> &out)
{
    GameStats stats;
    std::unique_ptr<IGameEnv> env = m_envFactory();
    if (!env) {
        return stats;
    }
    env->reset();
    std::vector<Sample> gameSamples;
    std::vector<float> buf;
    std::vector<int> sides;
    uint64_t seedBase = m_cfg.seed + (m_rng.next() & 0xFFFFFFFFull);

    for (int ply = 0; ply < m_cfg.maxPlies; ply++) {
        if (env->result() != EnvResult::ONGOING) {
            break;
        }
        /* 和棋 (重复/自然限着) 由环境自己的 result() 负责 */
        SearchOptions so;
        so.iterations = m_cfg.sims;
        so.c_puct = m_cfg.c_puct;
        so.temperature = (ply < m_cfg.temperatureMoves) ? m_cfg.temperature : 0.0f;
        so.addDirichlet = true;
        so.seed = seedBase + (uint64_t)ply * 7919ull;

        NetEvaluator eval(m_net);
        SearchResult sr;
        const int action = searchPuct(*env, eval, so, sr);
        if (action < 0) {
            stats.truncated = true;
            break;
        }

        Sample s;
        buf.resize((size_t)env->stateDim());
        env->encodeState(buf.data());
        s.state = buf;
        s.mask.assign((size_t)env->actionDim(), 0.0f);
        for (int a : env->legalActions()) {
            s.mask[(size_t)a] = 1.0f;
        }
        s.policyTarget = sr.rootPolicy;
        {
            NetEvaluator e2(m_net);
            Evaluation ev;
            if (e2.evaluate(*env, ev) && (int)ev.prior.size() == env->actionDim()) {
                normalizeMasked(ev.prior, legalOf(*env));
                s.oldPolicy = ev.prior;
                s.oldValue = ev.value;
            } else {
                s.oldPolicy.assign((size_t)env->actionDim(), 0.0f);
                s.oldValue = sr.bestValue;
            }
        }
        sides.push_back(env->sideToMove());
        gameSamples.push_back(std::move(s));
        stats.plies++;
        env->step(action);
    }

    if (env->result() == EnvResult::ONGOING) {
        stats.truncated = true;
    }
    stats.result = env->result();

    /* 终局值: 根局面走子方视角 */
    float rootValue = 0.0f;
    if (!sides.empty()) {
        rootValue = terminalValueFor(stats.result, sides.front());
    }
    for (size_t i = 0; i < gameSamples.size(); i++) {
        gameSamples[i].valueTarget =
            (sides[i] == sides.front()) ? rootValue : -rootValue;
    }

    /* PPO: 优势 = MC 回报 - oldValue, 按局标准化 */
    if (m_cfg.trainer == Trainer::PPO && !gameSamples.empty()) {
        std::vector<float> adv(gameSamples.size());
        double mean = 0.0;
        for (size_t i = 0; i < gameSamples.size(); i++) {
            adv[i] = gameSamples[i].valueTarget - gameSamples[i].oldValue;
            mean += adv[i];
        }
        mean /= (double)gameSamples.size();
        double var = 0.0;
        for (float a : adv) {
            var += (a - mean) * (a - mean);
        }
        var /= (double)gameSamples.size();
        const float invStd = var > 1e-8 ? (float)(1.0 / std::sqrt(var)) : 1.0f;
        for (size_t i = 0; i < adv.size(); i++) {
            gameSamples[i].advantage = (adv[i] - (float)mean) * invStd;
        }
    }

    stats.samples = (int)gameSamples.size();
    out.insert(out.end(), gameSamples.begin(), gameSamples.end());
    return stats;
}

TrainStats TrainerBase::trainBatch(const std::vector<Sample> &samples)
{
    TrainStats st;
    st.samplesCollected = (int)samples.size();
    if (samples.empty()) {
        return st;
    }
    for (int epoch = 0; epoch < m_cfg.epochs; epoch++) {
        double pAcc = 0.0, vAcc = 0.0, eAcc = 0.0, cAcc = 0.0;
        int batches = 0;
        for (size_t b = 0; b < samples.size(); b += (size_t)m_cfg.batchSize) {
            const size_t end = std::min(samples.size(), b + (size_t)m_cfg.batchSize);
            std::vector<Sample> slice(samples.begin() + (long)b, samples.begin() + (long)end);
            m_net.zeroGrad();
            computeGradients(slice, st);
            adamStep(m_cfg.lr);
            pAcc += st.policyLoss;
            vAcc += st.valueLoss;
            eAcc += st.entropy;
            cAcc += st.clipFraction;
            batches++;
        }
        st.policyLoss = pAcc / std::max(1, batches);
        st.valueLoss = vAcc / std::max(1, batches);
        st.entropy = eAcc / std::max(1, batches);
        st.clipFraction = cAcc / std::max(1, batches);
    }
    return st;
}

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
            std::printf("  [selfplay] game %d/%d: plies=%d result=%d%s samples=%d\n", g + 1,
                        m_cfg.games, gs.plies, (int)gs.result,
                        gs.truncated ? " (truncated)" : "", gs.samples);
            std::fflush(stdout);
        }
    }
    total.avgPlies = total.gamesPlayed > 0 ? (double)pliesSum / (double)total.gamesPlayed : 0.0;
    if (m_cfg.verbose) {
        std::printf("  [train] %d samples, %d epochs, lr=%g ...\n", (int)buffer.size(),
                    m_cfg.epochs, m_cfg.lr);
        std::fflush(stdout);
    }
    const TrainStats tr = trainBatch(buffer);
    total.policyLoss = tr.policyLoss;
    total.valueLoss = tr.valueLoss;
    total.entropy = tr.entropy;
    total.clipFraction = tr.clipFraction;
    if (m_cfg.verbose) {
        std::printf("  [train] policyLoss=%.4f valueLoss=%.4f entropy=%.3f clipFrac=%.3f\n",
                    total.policyLoss, total.valueLoss, total.entropy, total.clipFraction);
        std::fflush(stdout);
    }
    if (m_cfg.evalGames > 0) {
        int w = 0, d = 0, l = 0;
        evalAgainstRandom(m_cfg.evalGames, &w, &d, &l);
        total.randomWins = w;
        total.randomDraws = d;
        total.randomGames = w + d + l;
        if (m_cfg.verbose) {
            std::printf("  [eval] vs random: %dW %dD %dL (of %d)\n", w, d, l, total.randomGames);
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

void TrainerBase::evalAgainstRandom(int games, int *wins, int *draws, int *losses)
{
    *wins = *draws = *losses = 0;
    nn::Rng rng(m_cfg.seed ^ 0xC0FFEEull);
    for (int g = 0; g < games; g++) {
        std::unique_ptr<IGameEnv> env = m_envFactory();
        if (!env) {
            break;
        }
        env->reset();
        const int netSide = g % 2;   /* 交替先手 */
        for (int ply = 0; ply < m_cfg.maxPlies; ply++) {
            if (env->result() != EnvResult::ONGOING) {
                break;
            }
            std::vector<int> legal = legalOf(*env);
            if (legal.empty()) {
                break;
            }
            int action;
            if (env->sideToMove() == netSide) {
                SearchOptions so;
                so.iterations = std::max(8, m_cfg.sims / 4);
                so.c_puct = m_cfg.c_puct;
                so.temperature = 0.0f;
                so.seed = m_cfg.seed + (uint64_t)g * 31ull + (uint64_t)ply;
                NetEvaluator eval(m_net);
                SearchResult sr;
                action = searchPuct(*env, eval, so, sr);
                if (action < 0) {
                    action = legal[(size_t)rng.randInt((int)legal.size())];
                }
            } else {
                action = legal[(size_t)rng.randInt((int)legal.size())];
            }
            env->step(action);
        }
        if (env->result() == EnvResult::DRAW || env->result() == EnvResult::ONGOING) {
            (*draws)++;
        } else if (env->result() == EnvResult::FIRST_WINS) {
            if (netSide == 0) {
                (*wins)++;
            } else {
                (*losses)++;
            }
        } else {
            if (netSide == 1) {
                (*wins)++;
            } else {
                (*losses)++;
            }
        }
    }
}


/* =========================================================================
 *  AlphaZero / PPO 两个训练目标
 * ========================================================================= */
namespace {

class AlphaZeroTrainer : public TrainerBase
{
public:
    AlphaZeroTrainer(const TrainConfig &cfg, nn::INet &net, EnvFactory f)
        : TrainerBase(cfg, net, std::move(f)) {}

protected:
    void computeGradients(const std::vector<Sample> &samples, TrainStats &stats) override
    {
        if (samples.empty()) {
            return;
        }
        const float invN = 1.0f / (float)samples.size();
        double policyLoss = 0.0, valueLoss = 0.0, entropy = 0.0;
        const int A = (int)samples.front().mask.size();
        std::vector<float> dlogits((size_t)A);
        std::vector<float> probs;
        for (const Sample &s : samples) {
            const nn::NetOut o = m_net.forward(s.state.data(), nullptr);
            probs.assign((size_t)A, 0.0f);
            float best = -1e30f;
            bool any = false;
            for (int i = 0; i < A; i++) {
                if (s.mask[(size_t)i] > 0.0f) {
                    any = true;
                    best = std::max(best, o.policy[(size_t)i]);
                }
            }
            if (!any) {
                continue;
            }
            double denom = 0.0;
            for (int i = 0; i < A; i++) {
                if (s.mask[(size_t)i] > 0.0f) {
                    probs[(size_t)i] = std::exp(o.policy[(size_t)i] - best);
                    denom += probs[(size_t)i];
                }
            }
            const float invD = (float)(1.0 / denom);
            for (int i = 0; i < A; i++) {
                probs[(size_t)i] *= invD;
                const float t = s.policyTarget[(size_t)i];
                dlogits[(size_t)i] = s.mask[(size_t)i] > 0.0f
                                         ? (probs[(size_t)i] - t) * invN
                                         : 0.0f;
                if (s.mask[(size_t)i] > 0.0f) {
                    if (t > 0.0f && probs[(size_t)i] > 1e-12f) {
                        policyLoss -= (double)t * std::log((double)probs[(size_t)i]) * invN;
                    }
                    if (probs[(size_t)i] > 1e-12f) {
                        entropy -= (double)probs[(size_t)i] *
                                   std::log((double)probs[(size_t)i]) * invN;
                    }
                }
            }
            const float dValue =
                (o.value - s.valueTarget) * 2.0f * m_cfg.valueWeight * invN;
            valueLoss += (double)(o.value - s.valueTarget) *
                         (double)(o.value - s.valueTarget) * invN;
            m_net.backward(dlogits.data(), dValue, nullptr);
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = 0.0;
    }
};

class PPOTrainer : public TrainerBase
{
public:
    PPOTrainer(const TrainConfig &cfg, nn::INet &net, EnvFactory f)
        : TrainerBase(cfg, net, std::move(f)) {}

protected:
    void computeGradients(const std::vector<Sample> &samples, TrainStats &stats) override
    {
        if (samples.empty()) {
            return;
        }
        const float invN = 1.0f / (float)samples.size();
        double policyLoss = 0.0, valueLoss = 0.0, entropy = 0.0;
        int clipped = 0;
        const int A = (int)samples.front().mask.size();
        std::vector<float> probs, dlogits((size_t)A);
        for (const Sample &s : samples) {
            const nn::NetOut o = m_net.forward(s.state.data(), nullptr);
            probs.assign((size_t)A, 0.0f);
            float best = -1e30f;
            bool any = false;
            for (int i = 0; i < A; i++) {
                if (s.mask[(size_t)i] > 0.0f) {
                    any = true;
                    best = std::max(best, o.policy[(size_t)i]);
                }
            }
            if (!any) {
                continue;
            }
            double denom = 0.0;
            for (int i = 0; i < A; i++) {
                if (s.mask[(size_t)i] > 0.0f) {
                    probs[(size_t)i] = std::exp(o.policy[(size_t)i] - best);
                    denom += probs[(size_t)i];
                }
            }
            const float invD = (float)(1.0 / denom);
            double H = 0.0;
            for (int i = 0; i < A; i++) {
                probs[(size_t)i] *= invD;
                if (s.mask[(size_t)i] <= 0.0f || s.oldPolicy.empty()) {
                    dlogits[(size_t)i] = 0.0f;
                    continue;
                }
                const float pOld = std::max(1e-8f, s.oldPolicy[(size_t)i]);
                const float rho = probs[(size_t)i] / pOld;
                const float Aadv = s.advantage;
                dlogits[(size_t)i] = -Aadv * rho * probs[(size_t)i] * invN;
                if ((rho > 1.0f + m_cfg.clipEps && Aadv > 0.0f) ||
                    (rho < 1.0f - m_cfg.clipEps && Aadv < 0.0f)) {
                    dlogits[(size_t)i] = 0.0f;
                    if (i == 0) { /* placeholder, clipped 在下面按样本统计 */ }
                }
                if (probs[(size_t)i] > 1e-12f) {
                    H -= (double)probs[(size_t)i] * std::log((double)probs[(size_t)i]);
                }
            }
            entropy += H * invN;
            bool anyClipped = false;
            for (int i = 0; i < A; i++) {
                if (s.mask[(size_t)i] <= 0.0f || s.oldPolicy.empty()) {
                    continue;
                }
                const float pOld = std::max(1e-8f, s.oldPolicy[(size_t)i]);
                const float rho = probs[(size_t)i] / pOld;
                if (rho > 1.0f + m_cfg.clipEps || rho < 1.0f - m_cfg.clipEps) {
                    anyClipped = true;
                }
            }
            if (anyClipped) {
                clipped++;
            }
            if (m_cfg.entropyWeight > 0.0f) {
                for (int i = 0; i < A; i++) {
                    if (s.mask[(size_t)i] <= 0.0f) {
                        continue;
                    }
                    const float p = probs[(size_t)i];
                    if (p <= 1e-12f) {
                        continue;
                    }
                    dlogits[(size_t)i] += m_cfg.entropyWeight * p *
                                          (std::log(p) + (float)H) * invN;
                }
            }
            const float dValue =
                (o.value - s.valueTarget) * 2.0f * m_cfg.valueWeight * invN;
            valueLoss += (double)(o.value - s.valueTarget) *
                         (double)(o.value - s.valueTarget) * invN;
            m_net.backward(dlogits.data(), dValue, nullptr);
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = samples.empty() ? 0.0 : (double)clipped / (double)samples.size();
    }
};

} // namespace

std::unique_ptr<TrainerBase> makeTrainer(const TrainConfig &cfg, nn::INet &net,
                                         EnvFactory envFactory)
{
    if (cfg.trainer == Trainer::PPO) {
        return std::unique_ptr<TrainerBase>(
            new PPOTrainer(cfg, net, std::move(envFactory)));
    }
    return std::unique_ptr<TrainerBase>(
        new AlphaZeroTrainer(cfg, net, std::move(envFactory)));
}
} // namespace rlcommon
