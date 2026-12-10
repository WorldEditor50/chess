/*
 * ============================================================================
 *  rlcore/actions/action_space.h - 动作空间契约（规则 9：动作维度由游戏注入）
 * ============================================================================
 *
 *  为什么需要这个模块：`architecture.md` §2.1/§3.4 写的是"**动作维度由 `ActionSpace`
 *  注入**"，但此前目录不存在 —— 实际约定是 `nn::NetConfig.actionDim` 这个**隐式整数**：
 *  网络、搜索、自对弈三处各自传一个 int，值对不上时没人拦（错配只会在训练曲线里
 *  表现为"策略学到别的桶"）。本模块把这件事**显式化**：
 *
 *      iActionSpace        —— 游戏实现：动作总数 + 名称（+ 可选：合法性/编解码）
 *      FromToSpace         —— 通用实现：N×N 的 from→to 双射（8×8 与 9×10 棋盘都能用）
 *      contract(space, dim)—— 校验"网络的动作维度"与"动作空间"一致，不一致**抛异常**
 *
 *  三条边界：
 *    1. **只提供接口与通用实现**：`LegalSet`/掩码仍然是游戏侧的东西（两个游戏各自的
 *       合法走法数由各自棋盘决定）。rlcore 这里**不得**出现任何具体维度。
 *    2. **与 `facilities::MaskBits` 并存而不是重复**：位图掩码是 `MaskBits` 的职责
 *       （`fromMask/toMask/indices`）；本模块只说"动作空间有多少个动作、怎么编解码"。
 *    3. **不做运行期多态的热路径**：`iActionSpace` 只在装配与校验时被调用（每步决策
 *       走的是 `mask_indices`/策略张量本身），所以虚函数开销无所谓。
 * ============================================================================
 */
#ifndef RLCORE_ACTIONS_ACTION_SPACE_H
#define RLCORE_ACTIONS_ACTION_SPACE_H

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace RL {
namespace actions {

/* 游戏侧实现：一个动作空间至少要知道"有多少个动作"与"叫什么"（日志/存盘用） */
class iActionSpace
{
public:
    virtual ~iActionSpace() = default;

    /* 动作总数（网络的策略头宽度必须等于它） */
    virtual int actionDim() const = 0;

    /* 名字（进入核对日志 / 检查点元数据 / 反例闸门） */
    virtual const char *name() const = 0;

    /* 可选：动作下标是否可解码（默认认为全部可解码）。
       象棋这类"动作空间里允许出现不存在的走法"的空间可以覆盖它。 */
    virtual bool isEncodable(int action) const
    {
        return action >= 0 && action < actionDim();
    }
};

/*
 *  N×N 的 from→to 双射：action = from * n + to。
 *  n 由调用方注入（8×8 棋盘给 64、9×10 棋盘给 90）—— 本头里不出现具体数字，
 *  反例闸门会扫源码守着这条。
 */
class FromToSpace final : public iActionSpace
{
public:
    explicit FromToSpace(int coordinates, const char *label = "fromto")
        : m_n(coordinates), m_label(label)
    {
        if (coordinates <= 0) {
            throw std::invalid_argument("RL::actions::FromToSpace: 坐标数必须为正");
        }
    }

    int actionDim() const override { return m_n * m_n; }
    const char *name() const override { return m_label.c_str(); }
    bool isEncodable(int action) const override
    {
        return action >= 0 && action < actionDim();
    }

    int coordinates() const { return m_n; }

    /* (from, to) → 动作下标；越界抛 std::out_of_range */
    int encode(int from, int to) const
    {
        if (from < 0 || from >= m_n || to < 0 || to >= m_n) {
            throw std::out_of_range(std::string("RL::actions::FromToSpace::encode 越界: from=") +
                                    std::to_string(from) + " to=" + std::to_string(to) +
                                    " (n=" + std::to_string(m_n) + ")");
        }
        return from * m_n + to;
    }
    /* 动作下标 → (from, to)；越界抛 std::out_of_range */
    void decode(int action, int &from, int &to) const
    {
        if (!isEncodable(action)) {
            throw std::out_of_range(std::string("RL::actions::FromToSpace::decode 越界: ") +
                                    std::to_string(action));
        }
        from = action / m_n;
        to = action % m_n;
    }

private:
    int m_n = 0;
    std::string m_label;
};

/*
 *  校验：网络动作维度与动作空间是否一致。不一致**抛异常**（而不是返回 false ——
 *  这类错配迟早会变成"训练了三天发现策略头宽度不对"，必须立刻炸）。
 */
inline void contract(const iActionSpace &space, int netActionDim, const char *what = "net")
{
    if (netActionDim != space.actionDim()) {
        throw std::invalid_argument(std::string("RL::actions::contract: ") + what +
                                    " 的动作维度 " + std::to_string(netActionDim) +
                                    " != 动作空间 '" + space.name() + "' 的 " +
                                    std::to_string(space.actionDim()));
    }
}

}  // namespace actions
}  // namespace RL

#endif  // RLCORE_ACTIONS_ACTION_SPACE_H
