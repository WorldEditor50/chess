/*
 * intl_rl_player.cpp - 训练好的网络接成 PlayerBase
 */
#include "intl_rl_player.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>

#include "nn_encode.h"
#include "nn_mcts.h"

namespace intl {

RlPlayer::RlPlayer(std::shared_ptr<rlcommon::nn::INet> net, RlInferMode mode, int sims,
                   float c_puct, std::string label, std::ostream &out)
    : m_net(std::move(net)), m_mode(mode), m_sims(sims), m_c_puct(c_puct),
      m_label(std::move(label)), m_out(out)
{
}

Move RlPlayer::chooseMove(const Board &board, const std::vector<Move> &legal,
                          const std::vector<uint64_t> &history)
{
    if (!m_net || legal.empty()) {
        return legal.empty() ? Move() : legal[0];
    }
    if (m_mode == RlInferMode::Random) {
        return legal[(size_t)m_rng.randInt((int)legal.size())];
    }
    if (m_mode == RlInferMode::PurePolicy) {
        const rlcommon::nn::NetOut o = nn::forwardPosition(*m_net, board, history);
        const nn::LegalSet ls = nn::LegalSet::fromBoard(board);
        const int idx = rlcommon::nn::maskedArgmax(o.policy, ls.mask());
        m_lastValue = o.value;
        m_lastNodes = 0;
        if (idx >= 0) {
            return ls.moveFor(idx);
        }
        return legal[0];
    }
    /* MctsAZ */
    mcts::MctsOptions opt;
    opt.iterations = m_sims;
    opt.c_puct = m_c_puct;
    opt.temperature = 0.0f;
    opt.seed = m_rng.next();
    const mcts::LeafFn leaf = mcts::makeNetLeaf(*m_net);
    const mcts::MctsResult r = mcts::searchOnce(board, history, leaf, opt);
    m_lastValue = r.bestValue;
    m_lastNodes = r.expandedNodes;
    if (!r.move.valid()) {
        return legal[0];
    }
    m_out << "[RL " << m_label << "] " << r.move.toUci() << " 值 " << r.bestValue
          << " 节点 " << r.expandedNodes << " (" << r.note << ")\n";
    return r.move;
}

std::shared_ptr<rlcommon::nn::INet> RlPlayer::loadModel(const std::string &path,
                                              const rlcommon::nn::NetConfig &cfg,
                                              std::string *error)
{
    rlcommon::nn::Rng rng(1);
    std::shared_ptr<rlcommon::nn::INet> net = rlcommon::nn::makeNet(cfg, rng);
    if (!net) {
        if (error) {
            *error = "无法创建网络";
        }
        return nullptr;
    }
    if (!net->load(path)) {
        if (error) {
            *error = "权重载入失败 (文件不存在/格式不匹配): " + path;
        }
        return nullptr;
    }
    return net;
}

bool parseRlSpec(const std::string &spec, RlSpec &out, std::string *error)
{
    /* 形如 rl:model.dat:sims=64:c_puct=1.5:moe:pure */
    if (spec.rfind("rl:", 0) != 0) {
        if (error) {
            *error = "spec 必须以 rl: 开头";
        }
        return false;
    }
    std::vector<std::string> parts;
    {
        std::string cur;
        for (size_t i = 3; i < spec.size(); i++) {
            if (spec[i] == ':') {
                parts.push_back(cur);
                cur.clear();
            } else {
                cur += spec[i];
            }
        }
        parts.push_back(cur);
    }
    if (parts.empty() || parts[0].empty()) {
        if (error) {
            *error = "缺少权重路径";
        }
        return false;
    }
    out.path = parts[0];
    for (size_t i = 1; i < parts.size(); i++) {
        const std::string &p = parts[i];
        if (p == "moe") {
            out.backbone = rlcommon::nn::Backbone::MoE;
        } else if (p == "transformer") {
            out.backbone = rlcommon::nn::Backbone::Transformer;
        } else if (p == "mlp") {
            out.backbone = rlcommon::nn::Backbone::MLP;
        } else if (p == "pure") {
            out.mode = RlInferMode::PurePolicy;
        } else if (p == "mcts") {
            out.mode = RlInferMode::MctsAZ;
        } else if (p == "random") {
            out.mode = RlInferMode::Random;
        } else if (p.rfind("sims=", 0) == 0) {
            out.sims = std::atoi(p.c_str() + 5);
        } else if (p.rfind("c_puct=", 0) == 0) {
            out.c_puct = (float)std::atof(p.c_str() + 7);
        } else {
            if (error) {
                *error = "不认识的 rl spec 选项: " + p;
            }
            return false;
        }
    }
    return true;
}

} // namespace intl
