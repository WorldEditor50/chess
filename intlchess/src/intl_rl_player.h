#ifndef INTL_RL_PLAYER_H
#define INTL_RL_PLAYER_H

/*
 * intl_rl_player.h - 把一个训练好的网络接成 PlayerBase (给对弈入口用)
 *
 * 三个可选的推理模式 (设计文档 §3.2 / §5):
 *   * PurePolicy : 直接 argmax/sample 策略头 (最快, 棋力最弱)
 *   * MctsAZ     : PUCT 搜索 + 网络 (主力)
 *   * Random     : 对照
 *
 * 这一层刻意薄: 它不做训练、不持有网络所有权(可共享), 只回答"这一手走什么"。
 * 这样命令行 (`--black rl:model.dat:sims=64`) 与 GUI 都能复用同一条路径,
 * 不用各自维护"怎么加载权重/怎么搜"。
 */

#include <memory>
#include <string>
#include <vector>

#include "intl_board.h"
#include "intl_players.h"
#include "nn/nn_net.h"

namespace intl {

enum class RlInferMode { PurePolicy, MctsAZ, Random };

class RlPlayer : public PlayerBase
{
public:
    /* 共享网络 (不拥有); label 只影响日志 */
    RlPlayer(std::shared_ptr<rlcommon::nn::INet> net, RlInferMode mode, int sims,
             float c_puct, std::string label, std::ostream &out,
             float priorTemperature = 1.0f, float actionTemperature = 0.0f);

    Move chooseMove(const Board &board, const std::vector<Move> &legal,
                    const std::vector<uint64_t> &history) override;

    std::string name() const override { return m_label; }
    bool isHuman() const override { return false; }

    /* 最近一次决策的信息 (搜了多少节点 / 选中的值) */
    float lastValue() const { return m_lastValue; }
    int lastNodes() const { return m_lastNodes; }

    /* 从文件载入网络 (返回空 = 失败); 需要给出骨干的 NetConfig */
    static std::shared_ptr<rlcommon::nn::INet> loadModel(const std::string &path,
                                               const rlcommon::nn::NetConfig &cfg,
                                               std::string *error);

private:
    std::shared_ptr<rlcommon::nn::INet> m_net;
    RlInferMode m_mode;
    int m_sims;
    float m_c_puct;
    std::string m_label;
    std::ostream &m_out;
    float m_priorTemperature = 1.0f;
    float m_actionTemperature = 0.0f;
    rlcommon::nn::Rng m_rng;
    float m_lastValue = 0.0f;
    int m_lastNodes = 0;
};

/* 解析 "rl:<path>:sims=N:moe|transformer|mlp:pure|mcts" 这类 spec。
 * 成功返回 true 并填 out; 失败时 error 里给出原因。 */
struct RlSpec
{
    std::string path;
    rlcommon::nn::Backbone backbone = rlcommon::nn::Backbone::MLP;
    RlInferMode mode = RlInferMode::MctsAZ;
    int sims = 64;
    float c_puct = 1.5f;
    /* 推理时的先验温度 (MCTS 模式生效): p <- p^(1/T)。1 = 不锐化。
     * 训练时可以用 `--prior-temp` 单独设, 两者独立 (推理端的旋钮只影响这一手怎么选)。 */
    float priorTemperature = 1.0f;
    /* 推理时的**选点**温度 (MCTS 模式生效): 0 = 访问数 argmax; >0 = 按 visits^(1/T) 采样。
     * 为什么评估要它: 两个弱模型互下时 temperature=0 会让每局几乎同一盘棋, 结果大量
     * 落在"三重重复判和", A/B 的分辨率被和棋吃掉 (实测 120 局里 105 局截断/和棋)。
     * 采样温度是打破这种重复最便宜的办法 (不改网络、不改规则)。 */
    float actionTemperature = 0.0f;
};
bool parseRlSpec(const std::string &spec, RlSpec &out, std::string *error);

} // namespace intl

#endif // INTL_RL_PLAYER_H
