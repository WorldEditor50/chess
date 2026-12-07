/*
 * intl_player_agents.cpp - spec 工厂 + alpha-beta / random 两个 PlayerBase
 */
#include "intl_player_agents.h"

#include <cstdio>
#include <iostream>
#include <cstring>

#include "intl_rl_player.h"
#include "nn_board.h"
#include "intl_search.h"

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
 *  spec 工厂
 * ========================================================================= */

namespace {

std::unique_ptr<PlayerBase> makeRlPlayerFromSpec(const std::string &spec,
                                                 std::string *error)
{
    RlSpec rs;
    if (!parseRlSpec(spec, rs, error)) {
        return nullptr;
    }
    /* 骨干的尺寸必须与训练时一致; 这里用与训练 CLI 相同的默认尺寸.
     * ⚠ 如果训练时改过 --hidden/--dim/--layers, 这里也要跟着给 (见 README). */
    rlcommon::nn::NetConfig cfg;
    cfg.backbone = rs.backbone;
    cfg.actionDim = nn::kActionDim;
    if (rs.backbone == rlcommon::nn::Backbone::MLP) {
        cfg.hidden = 128;
    } else if (rs.backbone == rlcommon::nn::Backbone::Transformer) {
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
    std::shared_ptr<rlcommon::nn::INet> net = RlPlayer::loadModel(rs.path, cfg, error);
    if (!net) {
        return nullptr;
    }
    return std::unique_ptr<PlayerBase>(new RlPlayer(
        net, rs.mode, rs.sims, rs.c_puct,
        "RL" + rs.path + (rs.mode == RlInferMode::PurePolicy ? "(pure)" : "(mcts)"),
        std::cout));
}

} // namespace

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
    if (spec.rfind("rl:", 0) == 0) {
        return makeRlPlayerFromSpec(spec, error);
    }
    if (error) {
        *error = "无法识别的 spec: " + spec + " (支持 ab:N / random / rl:...)";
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
        for (int ply = 0; ply < maxPlies; ply++) {
            Board::DrawReason why = Board::NOT_DRAW;
            r = board.result(&why);
            if (r != Board::ONGOING) {
                break;
            }
            if (board.repetitionCount(history) >= 3) {
                r = Board::DRAW;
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
