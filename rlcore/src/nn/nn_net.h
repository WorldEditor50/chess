#ifndef RLCORE_NN_NET_H
#define RLCORE_NN_NET_H

/*
 * ============================================================================
 *  nn_net.h - 策略/价值网络（三种骨干: MLP / Transformer / MoE）
 * ============================================================================
 *
 *  接口保持与旧 `nn/legacy/nn_net.h` **逐项兼容**（intlchess / mcts / selfplay 一行不用改）：
 *
 *      forward(feat, aux) -> { policy[actionDim] logits, value, promo[4], moeAuxLoss }
 *      backward(dlogits, dvalue, dpromo)
 *      parameters() / grad()  —— 扁平 float 向量
 *      save/load                —— 二进制（magic 'ICNN' + 版本 + 配置 + 形状校验）
 *
 *  实现已换成 `layers/composite/` 的组装类（D2' 迁移，2026-12）：
 *      Backbone::MLP         -> layers::MlpPolicyValue
 *      Backbone::Transformer -> layers::TransformerPolicyValue
 *      Backbone::MoE         -> layers::MoePolicyValue
 *  于是这一层只剩"配置 -> 组装 + 扁平参数桥 + 序列化"，**不再自带一份 Linear/MHA/FFN**。
 *  与旧实现的对拍读数见 `docs/backlog_2026_12.md` D2'（前向 rel ≤1e-9、参数逐字节相同）。
 *
 *  ⚠ 三条**必须保留**的历史口径（改了就会与旧权重/旧曲线不可比）：
 *    1. Transformer/MoE 只吃 `feat` 的**前 13 个平面**（旧 `kTokFeat = 13`）；
 *       编码器给更多平面（国际象棋 20）时其余平面被静默丢弃。
 *    2. 序列骨干的激活是**精确 erf GELU**（`layers::GeluErf`）。
 *    3. 注意力**双向**（编码器）；MoE 的 top-k 权重**重归一化** `g/Σg`。
 * ============================================================================
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "actions/action_space.h"
#include "nn/nn_tensor.h"

namespace RL { namespace nn {

/* 默认动作空间大小 (4096 = 64x64 from-to 双射)。具体游戏/族由 NetConfig.actionDim 指定。 */
constexpr int kDefaultActionDim = 4096;

/* 序列骨干每个 token 用到的**平面数**：旧实现写死 13，这里同样是 13（见文件头第 1 条）。
   要改必须同时改权重口径与训练历史，否则旧 checkpoint 的 embTok 形状对不上。 */
constexpr int kSeqTokenPlanes = 13;

struct NetOut
{
    Tensor policy;      /* (actionDim) logits (未过 softmax; 调用方加 mask 再 softmax) */
    float value = 0.0f; /* (-1,1) 当前走子方视角 */
    Tensor promo;       /* (4) 升变头 — 无升变头的骨干返回空 */
    float moeAuxLoss = 0.0f;   /* MoE 负载均衡项 (非 MoE = 0) */
};

enum class Backbone { MLP, Transformer, MoE };

struct NetConfig
{
    Backbone backbone = Backbone::MLP;
    int stateDim = 1280;
    int auxDim = 4;
    /* 序列骨干的 token 数 = 棋盘格数 (国际象棋 64; 中国象棋若走序列骨干也是 90) */
    int boardSquares = 64;
    int actionDim = 4096;

    /* MLP */
    int hidden = 256;

    /* Transformer / MoE */
    int dim = 64;
    int layers = 4;
    int heads = 8;
    int ffnHidden = 128;

    /* MoE */
    int experts = 8;
    int topK = 2;

    /* 头 */
    bool usePromoHead = true;

    /*
     *  动作空间（2026-12，规则 9 的"动作维度由 ActionSpace 注入"）:
     *  非空时 `makeNet` 会校验 `actionDim == space->actionDim()`，不一致**抛异常**
     *  —— 把此前"三处各传一个 int、值对不上没人拦"的隐式约定变成显式契约。
     *  留空（默认）表示调用方自己负责，行为与之前完全一致。
     *  ⚠ 不参与序列化：检查点里存的仍是 actionDim 这个数（旧文件因此可读）。
     */
    const actions::iActionSpace *actionSpace = nullptr;
};

std::string backboneName(Backbone b);

class INet
{
public:
    virtual ~INet() = default;

    /* aux 可为 nullptr: 环境把所有信息都编进 feat 时 */
    virtual NetOut forward(const float *feat, const float *aux) = 0;
    /* 反向: 把"损失对网络输出"的梯度累加进 grad()。调用方负责 zeroGrad()/更新。 */
    virtual void backward(const float *dlogits, float dvalue,
                          const float *dpromo) = 0;

    virtual float *parameters() = 0;
    virtual float *parametersMutable() const = 0;
    virtual const float *parameters() const = 0;
    /* load() 之后必须调它: 把扁平参数拆回各层。漏了这一步 load() 会"返回 true 但前向
       还是旧权重"，而且没有任何报错。 */
    virtual void syncLayersFromFlat() = 0;
    virtual float *grad() = 0;
    virtual size_t paramCount() const = 0;
    virtual void zeroGrad() = 0;

    virtual Backbone backbone() const = 0;
    virtual const NetConfig &config() const = 0;
    virtual std::string describe() const = 0;

    /* 权重持久化 (二进制; 带 magic + 配置, 载入时逐字段对) */
    bool save(const std::string &path) const;
    bool load(const std::string &path);

    /* 调试: MoE 的路由直方图 (非 MoE 返回空; 与旧实现一致, **只给第 0 块**) */
    virtual std::vector<int> lastRoutingHistogram() const { return {}; }

    /* ---- MoE 负载均衡辅助损失 (Switch Transformer 口径) ----
     *   L = E · Σ_i f_i · P_i ,  f_i = 路由槽位占比(反向当常数), P_i = 门概率的 token 平均
     * 非 MoE 骨干: moeAuxLoss() 返回 0, backwardMoeAux() 是空操作。 */
    virtual float moeAuxLoss() const { return 0.0f; }
    virtual void backwardMoeAux(float weight) { (void)weight; }
    virtual std::vector<float> lastGateMeanProbs() const { return {}; }
};

std::unique_ptr<INet> makeNet(const NetConfig &cfg, Rng &rng);

/* --- 策略层工具: 掩码 + softmax / 采样 / argmax --- */
/* mask 为 1 的 idx 保留; 全 0 时返回 false (无合法走法) */
bool maskedSoftmax(const Tensor &logits, const std::vector<float> &mask,
                   std::vector<float> &out);
int maskedSample(const Tensor &logits, const std::vector<float> &mask, Rng &rng);
int maskedArgmax(const Tensor &logits, const std::vector<float> &mask);

} } // namespace RL


/* 兼容别名 (2026-12): 本库统一用 RL 命名空间; 老调用点 `rlcore::X` 继续可用 */
namespace rlcore = RL;

#endif // RLCORE_NN_NET_H
