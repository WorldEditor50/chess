#ifndef RLCORE_NN_NET_H
#define RLCORE_NN_NET_H

/*
 * ============================================================================
 *  nn_net.h - 策略/价值网络 (三种骨干: MLP / SeqTransformer / MoE)
 * ============================================================================
 *
 *  接口只有一个:
 *      forward(stateOrFeature) -> { policy[4096] logits, value, promo[4], moeAuxLoss }
 *      backward(dlogits[4096], dvalue, dpromo[4])   // 解析式, 手写
 *      parameters() / grad()  —— 扁平 float 向量, 形状由各层自己记
 *
 *  为什么手写反向传播而不是 autograd: 本模块只有"Linear / LayerNorm / 注意力 /
 *  FFN"这几类层, 每层的反向是十来行解析式; 一个 autograd 框架(图/算子/vjp)的
 *  代码量会比网络本身大一个数量级, 而且会把"形状错"藏到运行时。手写版本的错误
 *  会立刻表现成"数值梯度检验不过"(test_intl_nn 里有逐参数对照), 而不是训练不收敛。
 *
 *  三个骨干共享同一套层, 差别只在怎么把 64 个方格拼成表示:
 *    MLP          : 1284 -> 256 -> 256 -> 头 (最快, 基线)
 *    Transformer  : 64 个方格当 token, 4 层自注意力 (d=64, 8 头)
 *    MoE          : 同 Transformer, 但 FFN 换成 8 专家 top-2 路由
 *
 *  ============================================================================
 *  ⚠ [2026-12] 本文件已移入 `nn/legacy/` 并**标记 deprecated**（规则 9 的清理）：
 *     它把"建网 + 前向编排 + promo 头 + 采样 + MoE aux + 存盘"混在一个类里，且
 *     `NetConfig` 里带着中国象棋的常量（stateDim=1280 / actionDim=4096 /
 *     boardSquares=64），这违反规则 9 的两条（装配与执行分离、rlcore 不许硬编码
 *     动作/棋盘维度）。新代码请用 `nn::LayerGraph` + `evaluate::EvalPlan` + `layers/`。
 *     保留原因：`search/mcts.h`、`alg/selfplay.h` 与两个测试仍在用，等 C3（PPO 迁入
 *     `alg/`）完成后即可删除。见 `docs/c1_c2_evaluate_loss_policies_plan_2026_12.md` §4 R1。
 *  ============================================================================
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/* 动作空间大小由调用方通过 NetConfig.actionDim 指定 —— 公共层不假设 4096 或 8100。 */
#include "../nn_tensor.h"

/* 弃用标记：两个 legacy 头各自都能拿到它（nn_net.h 不一定 include nn_layers.h）。
   ⚠ MSVC 下本头同时关掉 C4996：老棋 Net 的已知使用者（search/mcts.h、alg/selfplay.h、
   两个测试）会在整个 TU 里大量触发它，把真正的新告警淹掉。新代码不要 include 本头。 */
#ifndef RL_NN_LEGACY_DEPRECATED
#define RL_NN_LEGACY_DEPRECATED(msg) [[deprecated(msg)]]
#endif
#if defined(_MSC_VER)
#pragma warning(disable : 4996)
#endif

#define RL_NN_LEGACY_DEPRECATED_MSG \
    "nn/legacy: 用 nn::LayerGraph + evaluate::EvalPlan + layers/ 取代"

namespace RL { namespace nn {

/* 默认动作空间大小 (4096 = 64x64 from-to 双射)。具体游戏/族由 NetConfig.actionDim 指定,`n * 这里只是"训练 CLI 没给配置时"的缺省值。 */
constexpr int kDefaultActionDim = 4096;

/* 输入: 由 nn_encode.h 的 encodePosition() 产出 */
struct RL_NN_LEGACY_DEPRECATED(RL_NN_LEGACY_DEPRECATED_MSG) NetOut
{
    Tensor policy;      /* (4096) logits (未过 softmax; 调用方加 mask 再 softmax) */
    float value = 0.0f; /* (-1,1) 当前走子方视角 */
    Tensor promo;       /* (4) 升变头 — 无升变头的骨干返回空 */
    float moeAuxLoss = 0.0f;   /* MoE 负载均衡项 (非 MoE = 0) */
};

enum class Backbone { MLP, Transformer, MoE };

struct RL_NN_LEGACY_DEPRECATED(RL_NN_LEGACY_DEPRECATED_MSG) NetConfig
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
};

std::string backboneName(Backbone b);

class RL_NN_LEGACY_DEPRECATED(RL_NN_LEGACY_DEPRECATED_MSG) INet
{
public:
    virtual ~INet() = default;

    /* aux 可为 nullptr: 环境把所有信息都编进 feat 时 (共用层的默认约定) */
    virtual NetOut forward(const float *feat, const float *aux) = 0;
    /* 反向: 把"损失对网络输出"的梯度累加进 grad()。
     * 调用方负责 zeroGrad()/更新。 */
    virtual void backward(const float *dlogits, float dvalue,
                          const float *dpromo) = 0;

    virtual float *parameters() = 0;
    /* 注意: load() 是 const 的(它只改权重, 不改结构), 所以载入时要用这个可变版本 */
    virtual float *parametersMutable() const = 0;
    virtual const float *parameters() const = 0;
    /* load() 之后必须调它: 把扁平参数拆回各层。forward() 读的是层里的张量,
     * 不是这块扁平缓冲区 —— 漏了这一步, load() 会"返回 true 但前向还是旧权重",
     * 而且没有任何报错。 */
    virtual void syncLayersFromFlat() = 0;
    virtual float *grad() = 0;
    virtual size_t paramCount() const = 0;
    virtual void zeroGrad() = 0;

    virtual Backbone backbone() const = 0;
    virtual const NetConfig &config() const = 0;
    virtual std::string describe() const = 0;

    /* 权重持久化 (二进制; 带 magic + 配置 + 逐层形状, 载入时逐层对形状) */
    bool save(const std::string &path) const;
    bool load(const std::string &path);

    /* 调试: MoE 的路由直方图 (非 MoE 返回空) */
    virtual std::vector<int> lastRoutingHistogram() const { return {}; }

    /* ---- MoE 负载均衡辅助损失 (Switch Transformer 口径, 2026-12 接入) ----
     *   L = E · Σ_i f_i · P_i
     *     f_i = 最近一次前向里"路由到专家 i 的槽位占比" (离散量, 反向时当常数)
     *     P_i = 最近一次前向里"门概率的 token 平均"
     * 只靠主损失训练时门控会塌到少数专家上 (实测路由直方图 90% 落在一个专家),
     * 等于把 MoE 退化成"一个更大的 FFN", 白花参数; 这一项把负载推平。
     * 非 MoE 骨干: moeAuxLoss() 返回 0, backwardMoeAux() 是空操作。 */
    virtual float moeAuxLoss() const { return 0.0f; }
    /* 把 weight·dL/dθ 累加进 grad() (与 backward 共用同一块累加缓冲区)。
     * 必须在一次 forward() 之后调用 —— 它用的是前向缓存的 token 门概率。 */
    virtual void backwardMoeAux(float weight) { (void)weight; }
    /* 每个专家的门概率均值 P_i (调试/测试用; 非 MoE 返回空) */
    virtual std::vector<float> lastGateMeanProbs() const { return {}; }
};

RL_NN_LEGACY_DEPRECATED(RL_NN_LEGACY_DEPRECATED_MSG)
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
