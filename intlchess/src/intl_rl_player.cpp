/*
 * intl_rl_player.cpp - 训练好的网络接成 PlayerBase
 *
 * MctsAZ 模式走**共用层**的 `rlcommon::searchPuct` (rlcommon/src/search/mcts.cpp),
 * 而不是本模块曾经的 `nn_mcts::searchOnce`。这一处切换是 S8 的关键:
 * 搜索的语义 (值视角 / 先验归一 / 叶子在哪展开 / 终局只认 result()) 只有一份实现,
 * 于是 CLI、GUI、评估、训练四条入口用的是同一棵树。
 */
#include "intl_rl_player.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>

#include "intl_chess_env.h"
#include "nn_encode.h"
#include "search/mcts.h"

namespace intl {

RlPlayer::RlPlayer(std::shared_ptr<rlcommon::nn::INet> net, RlInferMode mode, int sims,
                   float c_puct, std::string label, std::ostream &out, float priorTemperature,
                   float actionTemperature)
    : m_net(std::move(net)), m_mode(mode), m_sims(sims), m_c_puct(c_puct),
      m_label(std::move(label)), m_out(out),
      m_priorTemperature(priorTemperature > 0.0f ? priorTemperature : 1.0f),
      m_actionTemperature(actionTemperature > 0.0f ? actionTemperature : 0.0f)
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
    /* MctsAZ: 共用层的 PUCT。
     * 三处口径由共用层负责 (以前这里靠 nn_mcts 各自实现):
     *   * 值一律是"该节点走子方视角", 选择时换成父方视角;
     *   * 先验在合法动作上归一 (没先验时退化为均匀);
     *   * 终局只认 IGameEnv::result() —— ChessEnv 里三次重复也算和棋。
     * 树的走子靠 env->clone() 的副本, 所以调用方的 board 不会被改动。 */
    ChessEnv env;
    env.setPosition(board, history);
    rlcommon::NetEvaluator eval(*m_net);
    rlcommon::SearchOptions so;
    so.iterations = m_sims;
    so.c_puct = m_c_puct;
    /* 选点温度: 0 = 访问数 argmax; >0 = 按 visits^(1/T) 采样 (打破对局重复) */
    so.temperature = m_actionTemperature;
    so.priorTemperature = m_priorTemperature;
    so.seed = m_rng.next();
    rlcommon::SearchResult sr;
    const int action = rlcommon::searchPuct(env, eval, so, sr);
    m_lastValue = sr.bestValue;
    m_lastNodes = sr.expandedNodes;
    if (action < 0) {
        return legal[0];
    }
    const nn::LegalSet ls = nn::LegalSet::fromBoard(board);
    const Move chosen = ls.moveFor(action);
    if (!chosen.valid()) {
        return legal[0];
    }
    /* 防御: 共用层的动作索引必须落在调用方给的合法走法里 (映射错会静默下错棋) */
    if (std::find(legal.begin(), legal.end(), chosen) == legal.end()) {
        m_out << "[RL " << m_label << "] 警告: 搜索返回的走法不在合法集里, 退回第一手\n";
        return legal[0];
    }
    m_out << "[RL " << m_label << "] " << chosen.toUci() << " 值 " << sr.bestValue
          << " 节点 " << sr.expandedNodes << " (" << sr.note << ")\n";
    return chosen;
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
        } else if (p.rfind("priortemp=", 0) == 0) {
            out.priorTemperature = (float)std::atof(p.c_str() + 10);
            if (out.priorTemperature <= 0.0f) {
                if (error) {
                    *error = "priortemp 必须 > 0 (1 = 不锐化): " + p;
                }
                return false;
            }
        } else if (p.rfind("temp=", 0) == 0) {
            /* 选点温度 (与先验温度是两件事): 0 = argmax, >0 = 按访问数采样 */
            out.actionTemperature = (float)std::atof(p.c_str() + 5);
            if (out.actionTemperature < 0.0f) {
                if (error) {
                    *error = "temp 必须 >= 0 (0 = argmax): " + p;
                }
                return false;
            }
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
