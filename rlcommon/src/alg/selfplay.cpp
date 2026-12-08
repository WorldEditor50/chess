/*
 * selfplay.cpp - 游戏无关的自对弈 / 训练循环
 *
 * 结构 (与自对弈的物理过程一一对应):
 *   playGame():    从空局开始, 每 ply 一次 searchPuct (在 search/mcts.cpp 里),
 *                  把 (编码, π/oldPolicy, z) 收进样本。
 *   trainBatch():  批量 + 多 epoch 的 Adam; 梯度由子类按训练目标给。
 *   run():         自对弈 -> 训练 -> 对 random 评估 -> 落盘。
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

/* 把动作索引映射成"1..N"的局部分布 (只对合法动作), 供 π 目标与 p_old 用。
 * ⚠ 输入必须是**非负的、已经是概率**的向量 (网络策略头要先过 maskedSoftmax)。
 * 这个函数只会"截负值 + 归一", 不会做 softmax —— 把 logits 直接喂进来会得到
 * 一个与真实分布无关的东西 (2026-12 的 PPO ratio bug 就是这么来的)。 */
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

} // namespace

/* =========================================================================
 *  Evaluator / PUCT 搜索 / terminalValueFor 已迁到 search/mcts.{h,cpp} (S6)
 *  本文件只留"自对弈 + 训练循环"; 搜索作为独立单元由
 *  rlcommon/test/test_rlcommon_search.cpp 用游戏无关的玩具环境测过。
 * ========================================================================= */

/* =========================================================================
 *  TrainerBase: 自对弈 + 训练循环
 * ========================================================================= */

std::string trainerName(Trainer t)
{
    return t == Trainer::AlphaZero ? "alphazero" : "ppo";
}

/* ---------------------------------------------------------------------------
 *  PPO 单样本目标梯度 (纯函数; 语义写在这里, 别处不许再写第二份)
 * ------------------------------------------------------------------------- */
void ppoPolicyGrad(const std::vector<float> &probs, const std::vector<float> &oldProbs,
                   const std::vector<float> &mask, int action, float advantage,
                   float clipEps, float scale, std::vector<float> &out)
{
    const size_t A = probs.size();
    out.assign(A, 0.0f);
    if (action < 0 || (size_t)action >= A || oldProbs.size() < A || mask.size() < A) {
        return;
    }
    const float pOld = std::max(1e-8f, oldProbs[(size_t)action]);
    const float rho = probs[(size_t)action] / pOld;
    /* 裁剪: 只有"往有利方向继续走"的那些步才被卡住
     * (A>0 时上界, A<0 时下界) —— 与 PPO 原论文的 min() 等价。 */
    const bool clipped = (advantage > 0.0f && rho > 1.0f + clipEps) ||
                         (advantage < 0.0f && rho < 1.0f - clipEps);
    if (clipped) {
        return;   /* 裁剪生效: 这一步不再产生策略梯度 */
    }
    const float g = rho * advantage * scale;
    for (size_t i = 0; i < A; i++) {
        if (mask[i] <= 0.0f) {
            continue;
        }
        const float ind = (i == (size_t)action) ? 1.0f : 0.0f;
        /* dJ/dlogit_i = rho*A*(1[a] - p_i); 损失梯度取负号 */
        out[i] = -g * (ind - probs[i]);
    }
}

/* ---------------------------------------------------------------------------
 *  GAE (单局; 视角必须统一)
 * ------------------------------------------------------------------------- */
std::vector<float> computeAdvantagesGae(const std::vector<float> &rewards,
                                        const std::vector<float> &values, float bootstrap,
                                        float gamma, float lambda)
{
    const size_t n = rewards.size();
    std::vector<float> adv(n, 0.0f);
    if (n == 0 || values.size() != n) {
        return adv;
    }
    float nextAdv = 0.0f;
    for (size_t i = n; i-- > 0;) {
        const float vNext = (i + 1 < n) ? values[i + 1] : bootstrap;
        const float delta = rewards[i] + gamma * vNext - values[i];
        nextAdv = delta + gamma * lambda * nextAdv;
        adv[i] = nextAdv;
    }
    return adv;
}

TrainerBase::TrainerBase(const TrainConfig &cfg, nn::INet &net, EnvFactory envFactory)
    : m_cfg(cfg), m_net(net), m_envFactory(std::move(envFactory)), m_rng(cfg.seed ? cfg.seed : 1)
{
    m_adamM.assign(net.paramCount(), 0.0f);
    m_adamV.assign(net.paramCount(), 0.0f);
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
        so.priorTemperature = m_cfg.priorTemperature;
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
        s.action = action;
        {
            NetEvaluator e2(m_net);
            Evaluation ev;
            if (e2.evaluate(*env, ev) && (int)ev.prior.size() == env->actionDim()) {
                /* NetEvaluator 现在给的就是"合法位上的 softmax 概率"(见 mcts.cpp),
                 * 这里的归一是一次防御性重算 (和 = 1 时是恒等操作), 保留是因为
                 * PPO 的 rho 完全依赖 p_old 的正确性: 若哪天换了 Evaluator 实现而
                 * 忘了这个契约, 归一至少能让它仍是合法概率, 而不是负值/原始 logits。 */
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

    /* PPO: 优势用 GAE(γ,λ), 而不是"MC 回报 - V"再按局标准化。
     * 两步都是必须的:
     *   a) GAE 需要**同一个视角**的价值序列, 而 oldValue 是"该局面走子方视角"
     *      (每 ply 翻号), 所以先换算到根局面走子方视角再算, 最后翻回每个样本自己的
     *      视角 —— PPO 的策略梯度是逐样本(逐走子方)定义的。
     *   b) 时域差分比"只看终局"的通气更小: 一步棋的好坏不该由 40 手之后的
     *      终局结果单独决定 (旧实现就是这么做的)。 */
    if (m_cfg.trainer == Trainer::PPO && !gameSamples.empty()) {
        const size_t n = gameSamples.size();
        std::vector<float> rewards(n, 0.0f);
        std::vector<float> valuesRoot(n, 0.0f);
        for (size_t i = 0; i < n; i++) {
            valuesRoot[i] = (sides[i] == sides.front()) ? gameSamples[i].oldValue
                                                        : -gameSamples[i].oldValue;
        }
        /* bootstrap: 终局用终局值(root 视角, 即 rootValue); 截断时 rootValue=0,
         * 表示"没有可信的后续估值", 与旧实现的处理一致 */
        const float bootstrap = rootValue;
        const std::vector<float> advRoot =
            computeAdvantagesGae(rewards, valuesRoot, bootstrap, m_cfg.gamma, m_cfg.gaeLambda);
        for (size_t i = 0; i < n; i++) {
            gameSamples[i].advantage = (sides[i] == sides.front()) ? advRoot[i] : -advRoot[i];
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
        double pAcc = 0.0, vAcc = 0.0, eAcc = 0.0, cAcc = 0.0, mAcc = 0.0;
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
            mAcc += st.moeAuxLoss;
            batches++;
        }
        st.policyLoss = pAcc / std::max(1, batches);
        st.valueLoss = vAcc / std::max(1, batches);
        st.entropy = eAcc / std::max(1, batches);
        st.clipFraction = cAcc / std::max(1, batches);
        st.moeAuxLoss = mAcc / std::max(1, batches);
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
    total.moeAuxLoss = tr.moeAuxLoss;
    if (m_cfg.verbose) {
        if (m_cfg.moeAuxWeight > 0.0f) {
            /* MoE 负载均衡读数: 1 = 完全均匀, → E = 全塌到一个专家 */
            std::printf("  [train] policyLoss=%.4f valueLoss=%.4f entropy=%.3f "
                        "clipFrac=%.3f moeAux=%.4f (w=%g)\n",
                        total.policyLoss, total.valueLoss, total.entropy, total.clipFraction,
                        total.moeAuxLoss, m_cfg.moeAuxWeight);
        } else {
            std::printf("  [train] policyLoss=%.4f valueLoss=%.4f entropy=%.3f clipFrac=%.3f\n",
                        total.policyLoss, total.valueLoss, total.entropy, total.clipFraction);
        }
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
    /* MoE 的路由直方图 (最后一手样本留下的): 负载是否塌到少数专家, 一眼可见 */
    {
        const std::vector<int> hist = m_net.lastRoutingHistogram();
        if (!hist.empty() && m_cfg.verbose) {
            int mx = 0, sum = 0;
            for (int v : hist) {
                mx = std::max(mx, v);
                sum += v;
            }
            const double uniform = (double)sum / (double)hist.size();
            std::printf("  [moe] 路由直方图 = [");
            for (size_t i = 0; i < hist.size(); i++) {
                std::printf("%s%d", i ? "," : "", hist[i]);
            }
            std::printf("]  最大/均匀 = %.2f (1.0 = 完全均匀)\n",
                        uniform > 0.0 ? (double)mx / uniform : 0.0);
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
                so.priorTemperature = m_cfg.priorTemperature;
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
        double moeAux = 0.0;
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
            if (m_cfg.moeAuxWeight > 0.0f) {
                /* MoE 负载均衡: 只对 MoE 骨干有效 (net 侧非 MoE 是空操作)。
                 * 用与主损失相同的 1/N 缩放, 免得批大小改变有效权重。 */
                m_net.backwardMoeAux(m_cfg.moeAuxWeight * invN);
                moeAux += (double)m_net.moeAuxLoss() * invN;
            }
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = 0.0;
        stats.moeAuxLoss = moeAux;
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
        double moeAux = 0.0;
        int clipped = 0;
        const int A = (int)samples.front().mask.size();
        std::vector<float> probs, dlogits((size_t)A);
        for (const Sample &s : samples) {
            const nn::NetOut o = m_net.forward(s.state.data(), nullptr);
            /* 合法位上的 softmax */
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
                if (s.mask[(size_t)i] > 0.0f && probs[(size_t)i] > 1e-12f) {
                    H -= (double)probs[(size_t)i] * std::log((double)probs[(size_t)i]);
                }
            }
            entropy += H * invN;

            /* 策略梯度: 只算"样本实际走过的动作"上的比率 (ppoPolicyGrad 已被
             * test_rlcommon_alg 用数值差分钉住; 别处不许再写第二份公式) */
            ppoPolicyGrad(probs, s.oldPolicy, s.mask, s.action, s.advantage, m_cfg.clipEps,
                          invN, dlogits);

            /* 读数: 裁剪比例与裁剪后的代理目标 (J = min(rho*A, clip(rho)*A)) */
            if (s.action >= 0 && (size_t)s.action < probs.size() &&
                s.oldPolicy.size() >= (size_t)A) {
                const float pOld = std::max(1e-8f, s.oldPolicy[(size_t)s.action]);
                const float rho = probs[(size_t)s.action] / pOld;
                const float rhoC =
                    std::min(std::max(rho, 1.0f - m_cfg.clipEps), 1.0f + m_cfg.clipEps);
                policyLoss -= (double)std::min(rho * s.advantage, rhoC * s.advantage) * invN;
                if (std::fabs(rho - 1.0f) > m_cfg.clipEps) {
                    clipped++;
                }
            }

            /* 熵正则 (与上面统计的 H 是同一次前向的值) */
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
            if (m_cfg.moeAuxWeight > 0.0f) {
                /* MoE 负载均衡: 只对 MoE 骨干有效 (net 侧非 MoE 是空操作)。
                 * 用与主损失相同的 1/N 缩放, 免得批大小改变有效权重。 */
                m_net.backwardMoeAux(m_cfg.moeAuxWeight * invN);
                moeAux += (double)m_net.moeAuxLoss() * invN;
            }
        }
        stats.policyLoss = policyLoss;
        stats.valueLoss = valueLoss;
        stats.entropy = entropy;
        stats.clipFraction = samples.empty() ? 0.0 : (double)clipped / (double)samples.size();
        stats.moeAuxLoss = moeAux;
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