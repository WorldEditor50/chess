/*
 * intl_player_agents.cpp - spec 工厂 + alpha-beta / random / 无网络 MCTS 三个 PlayerBase
 */
#include "intl_player_agents.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cstring>

#include "intl_chess_env.h"
#include "intl_rl_player.h"
#include "nn_board.h"
#include "intl_search.h"
#include "search/mcts.h"

namespace intl {

/* =========================================================================
 *  AlphaBetaPlayer
 * ========================================================================= */

AlphaBetaPlayer::AlphaBetaPlayer(int depth, int maxTimeMs)
    : m_depth(depth > 0 ? depth : 4), m_maxTimeMs(maxTimeMs)
{
    m_engine = std::make_shared<Engine>();
}

Move AlphaBetaPlayer::chooseMove(const Board &board, const std::vector<Move> &legal,
                                 const std::vector<uint64_t> &history)
{
    if (legal.empty()) {
        return Move();
    }
    SearchOptions opt;
    opt.depth = m_depth;
    opt.maxTimeMs = m_maxTimeMs;
    const SearchResult r = m_engine->search(board, history, opt);
    if (!r.move.valid()) {
        return legal[0];
    }
    return r.move;
}

std::string AlphaBetaPlayer::name() const
{
    return "AB(depth=" + std::to_string(m_depth) + ")";
}

/* =========================================================================
 *  RandomPlayer
 * ========================================================================= */

RandomPlayer::RandomPlayer(uint64_t seed) : m_state(seed ? seed : 1) {}

Move RandomPlayer::chooseMove(const Board &board, const std::vector<Move> &legal,
                              const std::vector<uint64_t> &history)
{
    (void)board;
    (void)history;
    if (legal.empty()) {
        return Move();
    }
    /* splitmix64 */
    m_state += 0x9E3779B97F4A7C15ull;
    uint64_t z = m_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return legal[(size_t)(z % (uint64_t)legal.size())];
}

/* =========================================================================
 *  MctsPlayer —— 无网络 MCTS (随机 rollout 叶子)
 * =========================================================================
 *  实现只有三步: 摆局面(ChessEnv::setPosition) -> 共用层 PUCT -> 动作索引换走法。
 *  刻意**不**自己写搜索: 仓库里已经有"两套 PUCT"的教训 (2026-12 删掉 nn_mcts),
 *  所以这里复用 rlcore::searchPuct, 与 RlPlayer 的 MctsAZ 用同一棵树。
 * ========================================================================= */

MctsPlayer::MctsPlayer(int sims, float c_puct, int rolloutPlies, float temperature,
                       uint64_t seed, std::ostream &out)
    : m_sims(sims > 0 ? sims : 64),
      m_cPuct(c_puct > 0.0f ? c_puct : 1.5f),
      m_rolloutPlies(rolloutPlies > 0 ? rolloutPlies : 60),
      m_temperature(temperature >= 0.0f ? temperature : 0.0f),
      m_state(seed ? seed : 0x9E3779B97F4A7C15ull),
      m_out(out)
{
}

std::string MctsPlayer::name() const
{
    std::string s = "MCTS(sims=" + std::to_string(m_sims) + ",rollout=" +
                    std::to_string(m_rolloutPlies);
    if (m_temperature > 0.0f) {
        /* 选点温度写进名字: 评估表里两臂(temp=0 与 temp=1)必须能分开 */
        char buf[24];
        std::snprintf(buf, sizeof(buf), ",t=%.2f", (double)m_temperature);
        s += buf;
    }
    s += ")";
    return s;
}

Move MctsPlayer::chooseMove(const Board &board, const std::vector<Move> &legal,
                            const std::vector<uint64_t> &history)
{
    if (legal.empty()) {
        return Move();
    }
    /* 种子流: 每手前进一次 => 同一进程内两手不会用同一串随机数 (温度采样需要) */
    m_state += 0x9E3779B97F4A7C15ull;
    uint64_t z = m_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= (z >> 31);

    ChessEnv env;
    env.setPosition(board, history);
    rlcore::RolloutEvaluator eval(m_rolloutPlies, z);
    rlcore::SearchOptions so;
    so.iterations = m_sims;
    so.c_puct = m_cPuct;
    so.temperature = m_temperature;
    so.seed = z;
    rlcore::SearchResult sr;
    const int action = rlcore::searchPuct(env, eval, so, sr);
    m_lastLeafEvals = sr.leafEvals;
    if (action < 0) {
        return legal[0];
    }
    const nn::LegalSet ls = nn::LegalSet::fromBoard(board);
    const Move chosen = ls.moveFor(action);
    /* 防御: 索引必须落在调用方给的合法集里 (映射错会静默下错棋) */
    if (!chosen.valid() || std::find(legal.begin(), legal.end(), chosen) == legal.end()) {
        m_out << "[MCTS] 警告: 搜索返回不在合法集里, 退回第一手\n";
        return legal[0];
    }
    return chosen;
}

/* =========================================================================
 *  spec 工厂
 * ========================================================================= */

namespace {

/* 按 ':' 切 spec 的 start 之后的部分 (不切 start 之前的协议前缀) */
void splitSpecTail(const std::string &spec, size_t start, std::vector<std::string> &out)
{
    std::string cur;
    for (size_t i = start; i < spec.size(); i++) {
        if (spec[i] == ':') {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += spec[i];
        }
    }
    out.push_back(cur);
}

/* mcts:<sims>[:c_puct=V][:rollout=N][:temp=T] —— 无网络 MCTS。
 * 种子用进程内递增计数器: 同一命令的调用顺序固定 => 可复现; 同时两个 MctsPlayer
 * 不会共用同一条随机流 (温度采样时那会让两个 agent 变成同一个)。 */
std::unique_ptr<PlayerBase> makeRolloutMctsFromSpec(const std::string &spec,
                                                    std::string *error)
{
    std::vector<std::string> parts;
    splitSpecTail(spec, 5, parts);   /* 跳过 "mcts:" */
    int sims = 64;
    int rollout = 60;
    float c_puct = 1.5f;
    float temp = 0.0f;
    static std::atomic<uint64_t> g_seedCounter{1};
    for (size_t i = 0; i < parts.size(); i++) {
        const std::string &p = parts[i];
        if (p.empty()) {
            if (error) {
                *error = "mcts spec 里有多余的冒号: " + spec;
            }
            return nullptr;
        }
        if (p.rfind("c_puct=", 0) == 0) {
            c_puct = (float)std::atof(p.c_str() + 7);
        } else if (p.rfind("rollout=", 0) == 0) {
            rollout = std::atoi(p.c_str() + 8);
        } else if (p.rfind("temp=", 0) == 0) {
            temp = (float)std::atof(p.c_str() + 5);
        } else if (p[0] >= '0' && p[0] <= '9') {
            sims = std::atoi(p.c_str());
        } else {
            if (error) {
                *error = "不认识的 mcts spec 选项: " + p +
                         " (支持 mcts:<sims>[:c_puct=V][:rollout=N][:temp=T])";
            }
            return nullptr;
        }
    }
    const uint64_t seed = 0x5EED000000000000ull ^ (uint64_t)g_seedCounter.fetch_add(1);
    return std::unique_ptr<PlayerBase>(
        new MctsPlayer(sims, c_puct, rollout, temp, seed, std::cout));
}

std::unique_ptr<PlayerBase> makeRlPlayerFromSpec(const std::string &spec,
                                                 std::string *error)
{
    RlSpec rs;
    if (!parseRlSpec(spec, rs, error)) {
        return nullptr;
    }
    /* 骨干的尺寸必须与训练时一致; 这里用与训练 CLI 相同的默认尺寸.
     * ⚠ 如果训练时改过 --hidden/--dim/--layers, 这里也要跟着给 (见 README). */
    rlcore::nn::NetConfig cfg;
    cfg.backbone = rs.backbone;
    cfg.actionDim = nn::kActionDim;
    if (rs.backbone == rlcore::nn::Backbone::MLP) {
        cfg.hidden = 128;
    } else if (rs.backbone == rlcore::nn::Backbone::Transformer) {
        cfg.dim = 32;
        cfg.layers = 2;
        cfg.heads = 4;
        cfg.ffnHidden = 48;
    } else {
        cfg.dim = 32;
        cfg.layers = 2;
        cfg.heads = 4;
        cfg.ffnHidden = 48;
        cfg.experts = 4;
        cfg.topK = 2;
    }
    std::shared_ptr<rlcore::nn::INet> net = RlPlayer::loadModel(rs.path, cfg, error);
    if (!net) {
        return nullptr;
    }
    std::string label = "RL" + rs.path;
    if (rs.mode == RlInferMode::PurePolicy) {
        label += "(pure)";
    } else if (rs.mode == RlInferMode::Random) {
        label += "(random)";
    } else {
        label += "(mcts)";
    }
    if (rs.mode == RlInferMode::MctsAZ && rs.priorTemperature != 1.0f) {
        /* 把温度写进 label: 评估表里两臂必须一眼能分开 (否则 A/B 会读串) */
        char buf[32];
        std::snprintf(buf, sizeof(buf), "@T%.2f", (double)rs.priorTemperature);
        label += buf;
    }
    if (rs.mode == RlInferMode::MctsAZ && rs.actionTemperature > 0.0f) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "@t%.2f", (double)rs.actionTemperature);
        label += buf;
    }
    return std::unique_ptr<PlayerBase>(new RlPlayer(
        net, rs.mode, rs.sims, rs.c_puct, label, std::cout, rs.priorTemperature,
        rs.actionTemperature));
}

} // namespace

/* =========================================================================
 *  EvabPlayer —— 学出来的 Alpha-Beta（保留集成员）
 * ========================================================================= */

EvabPlayer::EvabPlayer(std::shared_ptr<rlcore::nn::INet> net, float blend, int depth,
                       int maxTimeMs, std::string label, std::ostream &out)
    : m_net(std::move(net)),
      m_blend(std::min(1.0f, std::max(0.0f, blend))),
      m_depth(depth > 0 ? depth : 4),
      m_maxTimeMs(maxTimeMs > 0 ? maxTimeMs : 0),
      m_label(std::move(label)),
      m_out(out)
{
    if (!m_net) {
        throw std::invalid_argument("EvabPlayer: 网络不能为空");
    }
    m_engine = std::make_shared<Engine>();
}

int EvabPlayer::evalLeaf(const Board &board, void *ctx)
{
    EvabPlayer *self = static_cast<EvabPlayer *>(ctx);
    const int hand = board.evaluateForSideToMove();
    if (self->m_blend <= 0.0f) {
        /* blend = 0：完全不碰网络 ⇒ 与纯 Alpha-Beta **逐位相同**（测试里有这条闸门） */
        return hand;
    }
    static const std::vector<uint64_t> kEmpty;
    const std::vector<uint64_t> &hist = self->m_hist ? *self->m_hist : kEmpty;
    const rlcore::nn::NetOut o = nn::forwardPosition(*self->m_net, board, hist);
    self->m_leafEvals++;
    const float netCp = o.value * kEvabValueToCp;
    const float blended = self->m_blend * netCp + (1.0f - self->m_blend) * (float)hand;
    return (int)std::lround(blended);
}

Move EvabPlayer::chooseMove(const Board &board, const std::vector<Move> &legal,
                            const std::vector<uint64_t> &history)
{
    if (legal.empty()) {
        return Move();
    }
    m_hist = &history;
    m_leafEvals = 0;
    SearchOptions opt;
    opt.depth = m_depth;
    opt.maxTimeMs = m_maxTimeMs;
    opt.leafEval = &EvabPlayer::evalLeaf;
    opt.leafEvalCtx = this;
    const SearchResult r = m_engine->search(board, history, opt);
    m_lastScore = r.score;
    m_lastDepth = r.depth;
    m_lastNodes = r.nodes;
    m_hist = nullptr;
    if (r.move.from == 0 && r.move.to == 0) {
        return legal.front();   /* 搜索没给走法（极端情况）: 退回第一个合法着 */
    }
    return r.move;
}

namespace {

/* `evab:<path>:<骨干>[:blend=B][:depth=D][:time=MS]`
 * 骨干名称与 rl: 一致（mlp / transformer / moe），尺寸默认值也与训练 CLI 一致。 */
std::unique_ptr<PlayerBase> makeEvabPlayerFromSpec(const std::string &spec, std::string *error)
{
    std::vector<std::string> parts;
    size_t start = 0;
    for (;;) {
        const size_t pos = spec.find(':', start);
        if (pos == std::string::npos) {
            parts.push_back(spec.substr(start));
            break;
        }
        parts.push_back(spec.substr(start, pos - start));
        start = pos + 1;
    }
    if (parts.size() < 3) {
        if (error) {
            *error = "evab spec 至少要有 evab:<path>:<骨干> —— 实得: " + spec;
        }
        return nullptr;
    }
    rlcore::nn::NetConfig cfg;
    cfg.actionDim = nn::kActionDim;
    const std::string &backbone = parts[2];
    if (backbone == "mlp") {
        cfg.backbone = rlcore::nn::Backbone::MLP;
        cfg.hidden = 128;
    } else if (backbone == "transformer") {
        cfg.backbone = rlcore::nn::Backbone::Transformer;
        cfg.dim = 32;
        cfg.layers = 2;
        cfg.heads = 4;
        cfg.ffnHidden = 48;
    } else if (backbone == "moe") {
        cfg.backbone = rlcore::nn::Backbone::MoE;
        cfg.dim = 32;
        cfg.layers = 2;
        cfg.heads = 4;
        cfg.ffnHidden = 48;
        cfg.experts = 4;
        cfg.topK = 2;
    } else {
        if (error) {
            *error = "evab spec 的骨干不认识: " + backbone + "（支持 mlp / transformer / moe）";
        }
        return nullptr;
    }
    float blend = 0.5f;
    int depth = 6;
    int timeMs = 2000;
    for (size_t i = 3; i < parts.size(); i++) {
        const std::string &p = parts[i];
        if (p.rfind("blend=", 0) == 0) {
            blend = (float)std::atof(p.c_str() + 6);
        } else if (p.rfind("depth=", 0) == 0) {
            depth = std::atoi(p.c_str() + 6);
        } else if (p.rfind("time=", 0) == 0) {
            timeMs = std::atoi(p.c_str() + 5);
        } else if (!p.empty()) {
            if (error) {
                *error = "evab spec 里不认识的选项: " + p +
                         "（支持 blend=B / depth=D / time=MS）";
            }
            return nullptr;
        }
    }
    std::shared_ptr<rlcore::nn::INet> net = RlPlayer::loadModel(parts[1], cfg, error);
    if (!net) {
        return nullptr;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "@blend%.2f@d%d", (double)blend, depth);
    const std::string label = "EVAB:" + parts[1] + buf;
    return std::unique_ptr<PlayerBase>(new EvabPlayer(net, blend, depth, timeMs, label,
                                                      std::cout));
}

}  // namespace

std::unique_ptr<PlayerBase> makeAgentFromSpec(const std::string &spec,
                                              std::string *error)
{
    if (spec.rfind("ab:", 0) == 0) {
        const int depth = std::atoi(spec.c_str() + 3);
        return std::unique_ptr<PlayerBase>(
            new AlphaBetaPlayer(depth > 0 ? depth : 4, 3000));
    }
    if (spec == "random") {
        return std::unique_ptr<PlayerBase>(new RandomPlayer(0xABCDEFull));
    }
    if (spec.rfind("mcts:", 0) == 0) {
        return makeRolloutMctsFromSpec(spec, error);
    }
    if (spec.rfind("rl:", 0) == 0) {
        return makeRlPlayerFromSpec(spec, error);
    }
    if (spec.rfind("evab:", 0) == 0) {
        return makeEvabPlayerFromSpec(spec, error);
    }
    if (error) {
        *error = "无法识别的 spec: " + spec +
                 " (支持 ab:N / random / mcts:<sims> / rl:<path>:<骨干>:sims=N / "
                 "evab:<path>:<骨干>[:blend=B][:depth=D][:time=MS])";
    }
    return nullptr;
}

MatchResult playMatch(PlayerBase &a, PlayerBase &b, int games, int maxPlies, bool verbose)
{
    MatchResult res;
    if (games < 1) {
        return res;
    }
    for (int g = 0; g < games; g++) {
        /* 配对: 偶数局 A 执白, 奇数局 B 执白 —— 这是 bench_anchor 的口径,
         * 先手优势在同一对里被抵消掉。 */
        const bool aIsWhite = (g % 2) == 0;
        PlayerBase *white = aIsWhite ? &a : &b;
        PlayerBase *black = aIsWhite ? &b : &a;

        Board board;
        board.reset();
        std::vector<uint64_t> history;
        history.push_back(board.hash());
        Board::Result r = Board::ONGOING;
        /* [2026-12 P1-4] 和棋原因要记下来 (分桶在函数末尾) */
        Board::DrawReason finalWhy = Board::NOT_DRAW;
        bool byRepetition = false;
        for (int ply = 0; ply < maxPlies; ply++) {
            Board::DrawReason why = Board::NOT_DRAW;
            r = board.result(&why);
            if (r != Board::ONGOING) {
                finalWhy = why;
                break;
            }
            if (board.repetitionCount(history) >= 3) {
                r = Board::DRAW;
                byRepetition = true;
                break;
            }
            std::vector<Move> legal;
            board.generateLegal(legal);
            if (legal.empty()) {
                break;
            }
            PlayerBase *p = (board.sideToMove() == WHITE) ? white : black;
            const Move m = p->chooseMove(board, legal, history);
            Move c = m;
            if (!m.valid() || !board.isLegal(m)) {
                if (verbose) {
                    std::printf("  [game %d] 非法走法, 判该方负\n", g + 1);
                }
                res.illegal++;
                r = (board.sideToMove() == WHITE) ? Board::BLACK_WIN : Board::WHITE_WIN;
                break;
            }
            board.makeMove(c);
            history.push_back(board.hash());
        }
        if (r == Board::ONGOING) {
            res.truncated++;   /* 截断按和棋记 (与 bench_anchor 一致) */
        }
        if (r == Board::DRAW || r == Board::ONGOING) {
            res.draws++;
            /* [2026-12 P1-4] 和棋分桶: 截断 / 三次重复 / 困毙 / 50 回合 / 子力不足 /
             * 其他终局和棋。截断不重复计入规则桶 —— 它根本不是规则判和。 */
            if (r == Board::ONGOING) {
                /* 已在上面记到 truncated */
            } else if (byRepetition || finalWhy == Board::DRAW_THREEFOLD) {
                res.drawsThreefold++;
            } else if (finalWhy == Board::DRAW_STALEMATE) {
                res.drawsStalemate++;
            } else if (finalWhy == Board::DRAW_FIFTY_MOVE) {
                res.drawsFiftyMove++;
            } else if (finalWhy == Board::DRAW_INSUFFICIENT) {
                res.drawsInsufficient++;
            } else {
                res.drawsTerminalOther++;
            }
        } else if ((r == Board::WHITE_WIN) == aIsWhite) {
            res.aWins++;
        } else {
            res.bWins++;
        }
        res.games++;
        if (verbose) {
            std::printf("  [game %2d] A%s: %s\n", g + 1, aIsWhite ? "白" : "黑",
                        (r == Board::DRAW || r == Board::ONGOING)
                            ? "和"
                            : (((r == Board::WHITE_WIN) == aIsWhite) ? "A 胜" : "B 胜"));
            std::fflush(stdout);
        }
    }
    return res;
}

} // namespace intl
