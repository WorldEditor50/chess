/*
 * ============================================================================
 *  rlcore/layers/moe.h - 稀疏路由 Mixture-of-Experts (M2/M3/M4)
 * ============================================================================
 *
 *  语义照搬 chinesechess/src/rl/sparse_moe.hpp（迁移评估见
 *  rlcore/docs/moe_migration_2026_12.md），但去掉三样东西:
 *    1. **模板参数** —— 专家改成运行时注入 (`ExpertFactory`)，rlcore 的 iLayer 本来
 *       就是运行时多态; 专家类型变体不再膨胀成编译期矩阵。
 *    2. **内嵌优化器** —— SGD/Adam 归 optim/ (规则 9); 本类只给 params()/grads()。
 *    3. **Qt / 游戏常量** —— 维度全部构造参数注入。
 *
 *  数学 (与 chess 逐项一致):
 *      z        = Wg·x + bg                       (线性门控; 或 dim->hidden(Tanh)->E 的 MLP)
 *      gate     = act(z)                          (act = softmax | 标准 logistic)
 *      S        = top-k(gate)                     (严格 `>` ⇒ 并列取小下标; 按选中顺序)
 *      o        = Σ_{i∈S} gate[i]·expert_i(x)
 *      d_gate[i]= <dL/do, expert_out_i>           (仅 i∈S, 其余 0)
 *      dz       = Jᵀ_act(gate)·d_gate             (softmax: gate⊙(d−<gate,d>); logistic: d·σ(1−σ))
 *      dL/dx    = Wgᵀ·dz + Σ_{i∈S} expert_i.backward(gate[i]·dL/do)
 *
 *  为什么"只算 top-k"是 MoE 唯一的卖点: 稠密版把 E 乘进计算量（实测
 *  `MOE<16,16>`+TB 专家 @d=1260 = 152.5 ms/前向、305M 参数 ≈ 1.2 GB，
 *  见 chess docs/agents_design.md §12），稀疏版计算量 ~ k·专家、与 E 无关。
 *
 *  稀疏路由的经典失败模式是**专家坍缩**: softmax 的反向会把没被选中的专家的概率
 *  继续压低（dz_c = g_c(d_c − Σ d_i g_i) 而 Σ d_i g_i > 0），于是少数专家越来越强、
 *  其余永远不训练。所以本类提供两条对策（chess 实测 coef=0 时 4 个专家饿死 3 个）:
 *    * `addAuxGradient(coef)`    Switch-Transformer 负载均衡项（**有梯度**）;
 *    * `updateLossFreeBias(...)` Loss-Free Balancing（**纯控制回路，无梯度**）。
 *
 *  批语义 (v1): 一次 forward **一个样本** —— 输入可以是 (dim,) 或 (1,dim)。
 *  B>1 会**响亮地抛异常**而不是悄悄只算第一行: 专家层的 forward 缓存是单样本的
 *  (与 chess 一致), 静默按批处理会在反向时用错缓存。批统计 (aux 损失要用) 靠
 *  "连续多次 forward + 批边界函数"实现, 这正是 chess 的口径。
 *
 *  与 chess 的两处**有意偏差**（都写在这里，免得对拍时误判）:
 *    1. `forward` 返回**新张量**（内部累加缓冲的 clone），不是成员引用。chess 返回
 *       `o` 的引用并在 backward 末尾 `o.zero()`，调用方必须先拷贝；rlcore 的值语义
 *       下如果也返回内部缓冲视图，"backward 清 o" 会把调用方手里的 y 一起清掉
 *       （有限差分闸门会直接算错）。
 *    2. 门控的 `Wg·x` 走 `linalg::gemvAcc`（SIMD dot），chess 走标量 ikkj ⇒
 *       这部分**非逐位**相同（口径 C3）；其余纯逐元素部分（加权和 / d_gate /
 *       雅可比 / 专家回传 / 门控参数梯度）逐位相同。
 * ============================================================================
 */
#ifndef RLCORE_LAYERS_MOE_H
#define RLCORE_LAYERS_MOE_H

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "layers/activation.h"
#include "layers/layer.h"
#include "layers/linear.h"
#include "layers/moe_probe.h"   /* D3-a: 实时路由探针 (纯增量, 默认不分配) */
#include "linalg/gemm.h"
#include "linalg/softmax.h"
#include "linalg/unary.h"

namespace RL {
namespace layers {

/* 门控激活 / 结构 (与 chess 的枚举同名同序) */
enum class GateActivation { Softmax = 0, Logistic = 1 };
enum class GateStructure { Linear = 0, Mlp = 1 };

/*
 *  默认专家: 与 chess 的 `MlpExpert` 同构 —— FC→Tanh→FC→Tanh→FC，
 *  输入输出同维 (dim → hidden → hidden → dim)，否则无法做门控加权和。
 */
class MlpExpert : public iLayer
{
public:
    MlpExpert(int dim, int hidden, unsigned seed = 0u)
        : m_dim(dim), m_hidden(hidden),
          m_l1(dim, hidden, true, seed ? seed : 1u),
          m_l2(hidden, hidden, true, seed ? seed + 7919u : 7919u),
          m_l3(hidden, dim, true, seed ? seed + 104729u : 104729u)
    {
        if (dim <= 0 || hidden <= 0) {
            throw std::invalid_argument("RL::layers::MlpExpert: 维度必须为正");
        }
        m_layers = { &m_l1, &m_l2, &m_l3 };
        for (iLayer *l : m_layers) {
            const std::vector<Tensor *> ps = l->params();
            for (Tensor *p : ps) { m_paramFlat.push_back(p); }
            const std::vector<Tensor *> &gs = l->grads();
            for (Tensor *g : gs) { m_gradFlat.push_back(g); }
        }
    }

    const char *name() const override { return "MlpExpert"; }
    int64_t paramCount() const override
    {
        return m_l1.paramCount() + m_l2.paramCount() + m_l3.paramCount();
    }

    Tensor forward(const Tensor &x) override
    {
        detail::requireInput(x, 2, "MlpExpert::forward");
        const Tensor h1 = m_a1.forward(m_l1.forward(x));
        const Tensor h2 = m_a2.forward(m_l2.forward(h1));
        return m_l3.forward(h2);
    }

    Tensor backward(const Tensor &dY) override
    {
        /* 反向必须与前向相反: l3 -> a2 -> l2 -> a1 -> l1
           (每个 Linear 的 backward 用自己 forward 时缓存的输入) */
        Tensor g = m_l3.backward(dY);
        g = m_a2.backward(g);
        g = m_l2.backward(g);
        g = m_a1.backward(g);
        g = m_l1.backward(g);
        return g;
    }

    std::vector<Tensor *> params() override { return m_paramFlat; }
    const std::vector<Tensor *> &grads() const override { return m_gradFlat; }
    void zeroGrad() override
    {
        m_l1.zeroGrad();
        m_l2.zeroGrad();
        m_l3.zeroGrad();
    }

    int dim() const { return m_dim; }
    int hidden() const { return m_hidden; }

private:
    int m_dim, m_hidden;
    Linear m_l1, m_l2, m_l3;
    Tanh m_a1, m_a2;
    std::vector<iLayer *> m_layers;
    std::vector<Tensor *> m_paramFlat;
    std::vector<Tensor *> m_gradFlat;
};

class Moe : public iLayer
{
public:
    using ExpertFactory = std::function<std::unique_ptr<iLayer>(int dim)>;

    Moe(int dim, int expertCount, int topK, ExpertFactory factory, unsigned seed = 0u)
        : m_dim(dim), m_experts(expertCount),
          m_topK((topK > expertCount) ? expertCount : topK)
    {
        if (dim <= 0) { throw std::invalid_argument("RL::layers::Moe: dim 必须为正"); }
        if (expertCount <= 0) { throw std::invalid_argument("RL::layers::Moe: expertCount 必须为正"); }
        if (topK <= 0) { throw std::invalid_argument("RL::layers::Moe: topK 必须为正"); }
        if (!factory) { throw std::invalid_argument("RL::layers::Moe: 专家工厂不能为空"); }

        const unsigned s = seed ? seed : 0x51ED270Bu;
        m_Wg = Tensor{m_experts, dim};
        m_bg = Tensor{m_experts};
        initUniform(m_Wg, -0.1f, 0.1f, s);
        initUniform(m_bg, -0.1f, 0.1f, s ^ 0x9E3779B9u);

        m_gate = Tensor{m_experts};
        m_gate.fill(0.0f);
        m_biasGate = Tensor{m_experts};
        m_biasGate.fill(0.0f);

        m_expertsOwned.reserve((std::size_t)expertCount);
        for (int i = 0; i < expertCount; ++i) {
            std::unique_ptr<iLayer> e = factory(dim);
            if (!e) { throw std::runtime_error("RL::layers::Moe: 专家工厂返回空指针"); }
            m_expertsOwned.push_back(std::move(e));
        }
        m_expertOut.resize((std::size_t)expertCount);
        m_selected.assign((std::size_t)expertCount, -1);

        m_usageTotal.assign((std::size_t)expertCount, 0);
        m_usageBatch.assign((std::size_t)expertCount, 0);
        m_usageTrain.assign((std::size_t)expertCount, 0);
        m_probSumBatch.assign((std::size_t)expertCount, 0.0);

        m_xSum = Tensor{dim};
        m_xSum.fill(0.0f);

        rebuildParamLists();
    }

    const char *name() const override { return "Moe"; }

    /* ---------------- 参数 / 形状 ---------------- */
    int dim() const { return m_dim; }
    int expertCount() const { return m_experts; }
    int topK() const { return m_topK; }

    int64_t paramCount() const override
    {
        int64_t total = (int64_t)m_Wg.numel() + (int64_t)m_bg.numel();
        if (m_gateStruct == GateStructure::Mlp) {
            total += (int64_t)m_Wg1.numel() + (int64_t)m_bg1.numel();
            total += (int64_t)m_Wg2.numel() + (int64_t)m_bg2.numel();
        }
        for (const auto &e : m_expertsOwned) { total += e->paramCount(); }
        return total;
    }

    std::vector<Tensor *> params() override { return m_params; }
    const std::vector<Tensor *> &grads() const override { return m_grads; }
    void zeroGrad() override
    {
        for (Tensor *g : m_grads) { g->fill(0.0f); }
        for (const auto &e : m_expertsOwned) { e->zeroGrad(); }
    }

    /* 门控参数的梯度张量 (测试与优化器可直接看) */
    Tensor &gateWeightGrad() { return *m_gWg; }
    Tensor &gateBiasGrad() { return *m_gbg; }

    /*
        ---------------- top-k 权重是否重归一化 (D2'' ②) ----------------
        `legacy` 侧（`nn_net.cpp` 那条老路径）做的是 `g/Σ_{i∈S} g_i`，而框架里
        `Moe` / `TokenMoEFFN` 直接用 g 本身 ⇒ 同一组权重、同一个局面，输出差
        20~40%，而且**不报任何错**（这正是 D2'' 清单里"口径差异静默"的那一条）。
        这里把两种口径都做成**显式开关**（默认关 = 与改动前逐位相同）：
          * `off`（默认）:  y = Σ_{i∈S} g_i·e_i            （现有训练路径）
          * `on`          :  y = Σ_{i∈S} (g_i/Sg)·e_i      （legacy 口径）
        反向也要跟着改（不是"前向换了、反向没换"）：设 y = Σ (g_k/Sg)e_k、Sg = Σ g，
        则 ∂y/∂g_k = (e_k − y)/Sg ⇒
            d_gate_k = (⟨dY, e_k⟩ − ⟨dY, y⟩)/Sg
        （`⟨dY,y⟩` 每个 k 都要减，正是"归一化的分母也在变"那一项），
        再照常过激活的雅可比。专家路径按同样的 (g_i/Sg) 缩放。
        ⚠ 必须在任何 forward 之前设置（与 `enableMlpGate` 同一条纪律）。
    */
    void setGateRenormalize(bool on) { m_renormGate = on; }
    bool gateRenormalize() const { return m_renormGate; }

    /*
        ---------------- 实时路由探针 (D3-a) ----------------
        棋侧 `SparseMoE` 一直有这盏灯（`MoERouteProbe`：界面"哪个专家在工作"的呼吸灯），
        框架的 `Moe` 没有 —— 这正是 D3 评估里"棋侧能力面严格大于框架"的头一条。
        这里把它搬进 `layers/` 并按**可选**方式接上:
          * 默认**不分配**（`m_routeProbe == nullptr`）⇒ 语义记数与数值行为逐位不变，
            连那 n+E 次原子写都不发生（默认路径零成本）；
          * `enableRouteProbe()` 之后，每次 forward 末尾把"本样本选中的下标 + 原始门控
            概率 g_i"发布一次（**不是**重归一化后的 g_i/Sg —— 与棋侧同一口径:
            呼吸灯显示的是模型给的概率，不是训练时的缩放系数）。
        `routeProbe()` 在没开时返回 nullptr（与棋侧 `ISparseMoE::routeProbe()` 的
        "安全默认"一致: 调用方拿到空指针就这一帧不画）。
    */
    MoeRouteProbe *enableRouteProbe()
    {
        if (!m_routeProbeOwned) {
            m_routeProbeOwned.reset(new MoeRouteProbe());
            m_routeProbeOwned->setExperts(m_experts);
        }
        m_routeProbe = m_routeProbeOwned.get();
        return m_routeProbe;
    }
    void disableRouteProbe() { m_routeProbe = nullptr; }
    const MoeRouteProbe *routeProbe() const { return m_routeProbe; }
    MoeRouteProbe *routeProbe() { return m_routeProbe; }

    /* ---------------- 门控变体 ---------------- */
    void setGateActivation(GateActivation a) { m_gateAct = a; }
    GateActivation gateActivation() const { return m_gateAct; }
    GateStructure gateStructure() const { return m_gateStruct; }
    Tensor gateCache() const { return m_gate; }        /* 最近一次的门控概率 (诊断) */

    /*
     *  开 MLP 门控: dim -> hidden (Tanh) -> expertCount。
     *  初始化按 1/sqrt(fan_in) 缩（与 chess 一致）—— 否则 d=1710 上隐层 pre-activation
     *  直接饱和。**必须在任何 forward 之前调用**（它会重建门控权重）。
     */
    void enableMlpGate(int hidden, unsigned seed = 0u)
    {
        if (hidden < 1) { hidden = 1; }
        m_gateStruct = GateStructure::Mlp;
        m_gateHidden = hidden;
        const unsigned s0 = seed ? seed : 0x6D2B79F5u;
        m_Wg1 = Tensor{hidden, m_dim};
        m_bg1 = Tensor{hidden};
        m_Wg2 = Tensor{m_experts, hidden};
        m_bg2 = Tensor{m_experts};
        initUniform(m_Wg1, -1.0f, 1.0f, s0);
        initUniform(m_bg1, -1.0f, 1.0f, s0 ^ 0x85EBCA6Bu);
        initUniform(m_Wg2, -1.0f, 1.0f, s0 ^ 0xC2B2AE35u);
        initUniform(m_bg2, -1.0f, 1.0f, s0 ^ 0x27D4EB2Fu);
        const float s1 = 1.0f / std::sqrt((float)(m_dim > 0 ? m_dim : 1));
        scaleInPlace(m_Wg1, s1);
        const float s2 = 1.0f / std::sqrt((float)hidden);
        scaleInPlace(m_Wg2, s2);
        scaleInPlace(m_bg2, s2);
        m_hPre = Tensor{hidden};
        m_hAct = Tensor{hidden};
        m_hPre.fill(0.0f);
        m_hAct.fill(0.0f);
        rebuildParamLists();
    }

    /* ---------------- 负载均衡 ---------------- */
    void setLossFreeBias(bool on, float rate)
    {
        m_biasEnabled = on;
        m_biasRate = (rate > 0.0f) ? rate : 0.0f;
    }
    bool lossFreeBiasEnabled() const { return m_biasEnabled; }
    void resetLossFreeBias() { m_biasGate.fill(0.0f); }
    void lossFreeBiasSnapshot(std::vector<float> &out) const
    {
        out.resize((std::size_t)m_experts);
        const float *bp = m_biasGate.data();
        for (int i = 0; i < m_experts; ++i) { out[(std::size_t)i] = bp[i]; }
    }

    /*
     *  Loss-Free Balancing (arXiv:2408.15664 Algorithm 1):
     *      e_i = meanLoad − load_i ;  b_i += u·sign(e_i)
     *  **纯控制回路，不产生任何梯度**; b_i 只进 top-k 的选择比较，不进输出加权。
     *  必须在批统计被清零之前调用。
     */
    void updateLossFreeBias()
    {
        if (!m_biasEnabled || m_biasRate <= 0.0f || m_batchForwardCount <= 0) { return; }
        const double total = (double)(m_batchForwardCount * (long long)topK());
        const double meanLoad = total / (double)m_experts;
        float *bp = m_biasGate.data();
        for (int i = 0; i < m_experts; ++i) {
            const double e = meanLoad - (double)m_usageBatch[(std::size_t)i];
            const float sgn = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
            bp[i] += m_biasRate * sgn;
        }
    }

    /*
     *  负载均衡辅助损失 (Switch Transformer 形式) —— **值** (D2''③):
     *      L_aux = E·Σ_i f_i·P_i ,  f_i = 该专家被选中的比例 (视为常数),
     *                                P_i = 本批门控概率的算术平均 Σ_b p_i(x_b)/n
     *  这个**值本身是精确的**（P_i 就是定义里的批平均），只有梯度用的是平均场近似
     *  （见 addAuxGradient）。批统计为空时返回 0。
     *  为什么要有它: legacy 侧能把 L_aux 读出来做 A/B 与调参，框架侧原来只往梯度里
     *  注入、不回报数值 —— 于是"aux 到底起多大作用"只能靠间接读数。
     *  ⚠ 只读: 不清批统计（要清就调 addAuxGradient / resetBatchStats）。
     */
    float auxLossValue() const
    {
        if (m_batchForwardCount <= 0) { return 0.0f; }
        const double total = (double)(m_batchForwardCount * (long long)m_topK);
        if (total <= 0.0) { return 0.0f; }
        const double inv = 1.0 / (double)m_batchForwardCount;
        double s = 0.0;
        for (int i = 0; i < m_experts; ++i) {
            const double f = (double)m_usageBatch[(std::size_t)i] / total;
            s += f * (m_probSumBatch[(std::size_t)i] * inv);
        }
        return (float)((double)m_experts * s);
    }

    /*
     *  ---------------- 辅助损失的梯度 (D2''③) ----------------
     *  两种**显式口径**，默认是 `MeanField`（= 改动前逐位相同的平均场近似）:
     *
     *  `MeanField`（默认）: P_i 与 x 都取本批算术平均（P̄, x̄）
     *      严格的批梯度是  ∂L/∂Wg = coef·E·Σ_i f_i·(1/n)Σ_b p_i(x_b)(e_i − p(x_b))·x_bᵀ，
     *      在"批内门控分布大致相同"下就等于用 P̄/x̄ 算出的那一项。这是标准估计，
     *      不是精确批梯度 —— 这句话留在代码里免得后人误以为它是精确的。
     *
     *  `ExactTokens`: 逐 token 精确（与 legacy `MoEFFN::loadBalanceGrad`、
     *      `composite::MoeFfnGeluErf::addLoadBalanceGrad` 同一口径）
     *          ∂L/∂z_b,o = coef·(E/n)·p_b,o·(f_o − Σ_i f_i·p_b,i)   (softmax)
     *          ∂L/∂z_b,o = coef·(E/n)·f_o·p_b,o·(1−p_b,o)           (logistic)
     *      ⇒ (f_o − dot) 与 x_b 都是**逐 token** 的。代价：forward 里要把每次的
     *      门控概率与输入抄进 `m_auxExactP/X`（只有打开开关才占这份内存）。
     *      ⚠ 要求线性门控：MLP 门的反向需要**逐 token** 的 h_act，本类只保留最近
     *      一份 ⇒ 打开时明确抛错，而不是静默退回近似。
     */
    enum class AuxExactMode { MeanField = 0, ExactTokens = 1 };

    void setAuxGradientMode(AuxExactMode m)
    {
        if (m == AuxExactMode::ExactTokens && m_gateStruct != GateStructure::Linear) {
            throw std::logic_error("RL::layers::Moe: 逐 token 精确的 aux 梯度只支持线性门控"
                                   "（MLP 门需要逐 token 的 h_act 缓存）");
        }
        m_auxMode = m;
        if (m != AuxExactMode::ExactTokens) {
            m_auxExactP.clear();
            m_auxExactX.clear();
        }
    }
    AuxExactMode auxGradientMode() const { return m_auxMode; }

    /*
     *  把 coef·L_aux 的梯度累加进门控参数，**并返回值** coef·L_aux（D2''③：
     *  框架侧原来不给损失值）。调用后批统计清零（与改动前一致）。
     *  没有批统计时什么也不做、返回 0。
     */
    float addAuxGradient(float coef)
    {
        if (m_batchForwardCount <= 0) { return 0.0f; }
        const double total = (double)(m_batchForwardCount * (long long)topK());
        if (total <= 0.0) { return 0.0f; }
        const float lossValue = auxLossValue();
        if (m_auxMode == AuxExactMode::ExactTokens) {
            addAuxGradientExact(coef);
        } else {
            addAuxGradientMeanField(coef);
        }
        resetBatchStats();
        return coef * lossValue;
    }

private:
    /* 平均场估计（默认口径；与改动前逐位相同） */
    void addAuxGradientMeanField(float coef)
    {
        const double total = (double)(m_batchForwardCount * (long long)m_topK);
        const float inv = 1.0f / (float)m_batchForwardCount;

        Tensor pBar{m_experts};
        Tensor xBar{m_dim};
        float *pb = pBar.data();
        float *xb = xBar.data();
        for (int i = 0; i < m_experts; ++i) {
            pb[i] = (float)(m_probSumBatch[(std::size_t)i] * (double)inv);
        }
        const float *xs = m_xSum.data();
        for (int j = 0; j < m_dim; ++j) { xb[j] = xs[j] * inv; }

        Tensor dP{m_experts};
        Tensor dz{m_experts};
        float *dp = dP.data();
        for (int i = 0; i < m_experts; ++i) {
            const double f = (double)m_usageBatch[(std::size_t)i] / total;
            dp[i] = coef * (float)m_experts * (float)f;
        }
        if (m_gateAct == GateActivation::Softmax) {
            linalg::softmaxJacobianTmulTo(dz, pBar, dP);
        } else {
            linalg::logisticBackwardTo(dz, pBar, dP);
        }
        accumulateGateGradFromDz(dz, xBar, nullptr);
    }

    /* 逐 token 精确（softmax / logistic 各一支；缓存由 forward 填） */
    void addAuxGradientExact(float coef)
    {
        const int n = (int)m_batchForwardCount;
        if (n <= 0) { return; }
        const double total = (double)n * (double)m_topK;
        const double scale = (double)coef * (double)m_experts / (double)n;
        std::vector<double> f((std::size_t)m_experts, 0.0);
        for (int i = 0; i < m_experts; ++i) {
            f[(std::size_t)i] = (double)m_usageBatch[(std::size_t)i] / total;
        }
        const std::size_t needP = (std::size_t)n * (std::size_t)m_experts;
        const std::size_t needX = (std::size_t)n * (std::size_t)m_dim;
        if (m_auxExactP.size() < needP || m_auxExactX.size() < needX) {
            throw std::logic_error("RL::layers::Moe: 逐 token 精确 aux 梯度缺少缓存"
                                   "（forward 时没有按 ExactTokens 口径记录）");
        }
        Tensor dzT{m_experts};
        Tensor xT{m_dim};
        for (int b = 0; b < n; ++b) {
            const float *p = m_auxExactP.data() + (std::size_t)b * (std::size_t)m_experts;
            const float *x = m_auxExactX.data() + (std::size_t)b * (std::size_t)m_dim;
            float *dz = dzT.data();
            if (m_gateAct == GateActivation::Softmax) {
                double dot = 0.0;
                for (int i = 0; i < m_experts; ++i) { dot += (double)p[i] * f[(std::size_t)i]; }
                for (int o = 0; o < m_experts; ++o) {
                    dz[o] = (float)(scale * (double)p[o] * (f[(std::size_t)o] - dot));
                }
            } else {
                for (int o = 0; o < m_experts; ++o) {
                    const double po = (double)p[o];
                    dz[o] = (float)(scale * f[(std::size_t)o] * po * (1.0 - po));
                }
            }
            std::memcpy(xT.data(), x, (std::size_t)m_dim * sizeof(float));
            accumulateGateGradFromDz(dzT, xT, nullptr);
        }
    }

public:

    /* ---------------- 统计 (规则 7: 计数, 不靠读代码推断) ---------------- */
    void usageSnapshot(std::vector<long long> &out) const { out = m_usageTotal; }
    void usageSnapshotSplit(std::vector<long long> &trainOut, std::vector<long long> &inferOut) const
    {
        trainOut = m_usageTrain;
        inferOut.resize((std::size_t)m_experts);
        for (int i = 0; i < m_experts; ++i) {
            inferOut[(std::size_t)i] = m_usageTotal[(std::size_t)i] - m_usageTrain[(std::size_t)i];
        }
    }
    void resetUsage()
    {
        std::fill(m_usageTotal.begin(), m_usageTotal.end(), 0);
        std::fill(m_usageTrain.begin(), m_usageTrain.end(), 0);
        resetBatchStats();
    }
    void resetBatchStats()
    {
        std::fill(m_usageBatch.begin(), m_usageBatch.end(), 0);
        std::fill(m_probSumBatch.begin(), m_probSumBatch.end(), 0.0);
        m_xSum.fill(0.0f);
        m_batchForwardCount = 0;
        /* [D2''③] 逐 token 缓存与本批统计同生命周期 */
        m_auxExactP.clear();
        m_auxExactX.clear();
    }
    void accumulateTrainBatch()
    {
        for (int i = 0; i < m_experts; ++i) {
            m_usageTrain[(std::size_t)i] += m_usageBatch[(std::size_t)i];
        }
    }
    long long batchForwardCount() const { return m_batchForwardCount; }
    int selectedCount() const { return m_nSelected; }
    const std::vector<int> &selected() const { return m_selected; }

    std::vector<std::unique_ptr<iLayer>> &experts() { return m_expertsOwned; }
    iLayer *expert(int i) { return m_expertsOwned[(std::size_t)i].get(); }

    /* ---------------- 前向 ---------------- */
    Tensor forward(const Tensor &x) override
    {
        detail::requireAnyRank(x, "Moe::forward");
        if (x.rank() < 1 || x.rank() > 2) {
            throw std::invalid_argument("RL::layers::Moe::forward: 输入必须是 (dim,) 或 (1,dim)");
        }
        const bool was1d = (x.rank() == 1);
        const Tensor xc = x.isContiguous() ? x : x.contiguous();
        if ((int)xc.numel() != m_dim) {
            throw std::invalid_argument("RL::layers::Moe::forward: 元素数 " +
                                        std::to_string((long long)xc.numel()) +
                                        " != dim " + std::to_string(m_dim));
        }
        if (!was1d && xc.shape()[0] != 1) {
            throw std::invalid_argument("RL::layers::Moe::forward: v1 只支持单样本 "
                                        "(专家缓存是单样本的); B>1 请分批调用");
        }
        m_x = was1d ? xc.view(Shape{m_dim}) : xc;              /* (dim,) 视图 */
        m_xRow = m_x.view(Shape{1, m_dim});                    /* (1,dim) 给专家 */

        /* ---- 门控 ---- */
        computeGateLogits();
        m_gate = m_z.clone();
        if (m_gateAct == GateActivation::Softmax) {
            linalg::softmaxTo(m_gate);
        } else {
            linalg::logisticTo(m_gate);
        }

        /* ---- top-k 选择 ---- */
        selectTopK();

        /* ---- 只算被选中的专家 ---- */
        const float *gp = m_gate.data();
        m_out = Tensor{1, m_dim};
        m_out.fill(0.0f);
        float *op = m_out.data();
        /* [D2''] 重归一化口径: 先把选中专家的门控概率求和 (Sg)，权重用 g_i/Sg */
        float gScale = 1.0f;
        if (m_renormGate) {
            double sg = 0.0;
            for (int s = 0; s < m_nSelected; ++s) { sg += (double)gp[m_selected[(std::size_t)s]]; }
            gScale = (sg > 0.0) ? (float)(1.0 / sg) : 0.0f;
        }
        m_gateScale = gScale;
        for (int s = 0; s < m_nSelected; ++s) {
            const int i = m_selected[(std::size_t)s];
            m_expertOut[(std::size_t)i] = m_expertsOwned[(std::size_t)i]->forward(m_xRow);
            const float gi = gp[i] * gScale;
            const float *eo = m_expertOut[(std::size_t)i].data();
            for (int j = 0; j < m_dim; ++j) { op[j] += gi * eo[j]; }
            m_usageTotal[(std::size_t)i]++;
            m_usageBatch[(std::size_t)i]++;
        }

        /* ---- 批统计 (aux 损失用) ---- */
        const float *xp = m_x.data();
        float *xsum = m_xSum.data();
        for (int j = 0; j < m_dim; ++j) { xsum[j] += xp[j]; }
        m_batchForwardCount++;
        for (int i = 0; i < m_experts; ++i) {
            m_probSumBatch[(std::size_t)i] += (double)gp[i];
        }
        /* [D2''③] 逐 token 精确口径: 只有打开时才抄这份缓存（默认不占内存） */
        if (m_auxMode == AuxExactMode::ExactTokens) {
            const std::size_t base = m_auxExactP.size();
            m_auxExactP.resize(base + (std::size_t)m_experts);
            std::memcpy(m_auxExactP.data() + base, gp, (std::size_t)m_experts * sizeof(float));
            const std::size_t xbase = m_auxExactX.size();
            m_auxExactX.resize(xbase + (std::size_t)m_dim);
            std::memcpy(m_auxExactX.data() + xbase, xp, (std::size_t)m_dim * sizeof(float));
        }

        /* [D3-a] 实时路由探针: 只在开启了之后发布（默认一个原子写都不做） */
        if (m_routeProbe != nullptr) {
            int idxBuf[MoeRouteProbe::kMaxPicked];
            float wBuf[MoeRouteProbe::kMaxPicked];
            const int np = (m_nSelected < MoeRouteProbe::kMaxPicked) ? m_nSelected
                                                                     : MoeRouteProbe::kMaxPicked;
            for (int s = 0; s < np; ++s) {
                idxBuf[s] = m_selected[(std::size_t)s];
                wBuf[s] = gp[idxBuf[s]];   /* 原始门控概率, 不乘 gScale */
            }
            m_routeProbe->publish(idxBuf, wBuf, np, m_topK >= m_experts);
        }

        const Tensor y = m_out.clone();     /* 值语义: 后续 backward 不会改坏调用方手里的 y */
        return was1d ? y.view(Shape{m_dim}) : y;
    }

    /* ---------------- 反向 ---------------- */
    Tensor backward(const Tensor &dY) override
    {
        detail::requireAnyRank(dY, "Moe::backward");
        if (!m_x.valid()) { throw std::logic_error("RL::layers::Moe::backward: 先 forward"); }
        const Tensor dYc = dY.isContiguous() ? dY : dY.contiguous();
        if ((int)dYc.numel() != m_dim) {
            throw std::invalid_argument("RL::layers::Moe::backward: dY 元素数与 dim 不符");
        }
        const Tensor dyRow = (dYc.rank() == 1) ? dYc.view(Shape{1, m_dim}) : dYc;
        const float *dy = dyRow.data();
        const float *gp = m_gate.data();

        /* ---- d_gate[i] = <dY, expert_out_i>  (只对选中专家) ---- */
        Tensor dGate{m_experts};
        dGate.fill(0.0f);
        float *dg = dGate.data();
        for (int s = 0; s < m_nSelected; ++s) {
            const int i = m_selected[(std::size_t)s];
            const float *eo = m_expertOut[(std::size_t)i].data();
            float acc = 0.0f;
            for (int j = 0; j < m_dim; ++j) { acc += dy[j] * eo[j]; }
            dg[i] = acc;
        }
        /*
           [D2''] 重归一化口径的反向: y = Σ (g_k/Sg)·e_k ⇒ ∂y/∂g_k = (e_k − y)/Sg
           ⇒ d_gate_k = (⟨dY,e_k⟩ − ⟨dY,y⟩)/Sg。**漏掉 ⟨dY,y⟩ 这一项**是这条口径
           最容易写错的地方（前向改了、反向只除以 Sg，看起来"也能学"）。
        */
        if (m_renormGate) {
            float dotY = 0.0f;
            const float *yo = m_out.data();
            for (int j = 0; j < m_dim; ++j) { dotY += dy[j] * yo[j]; }
            const float sc = m_gateScale;
            for (int s = 0; s < m_nSelected; ++s) {
                const int i = m_selected[(std::size_t)s];
                dg[i] = (dg[i] - dotY) * sc;
            }
        }

        /* ---- 经激活的雅可比 ---- */
        Tensor dz{m_experts};
        if (m_gateAct == GateActivation::Softmax) {
            linalg::softmaxJacobianTmulTo(dz, m_gate, dGate);
        } else {
            linalg::logisticBackwardTo(dz, m_gate, dGate);
        }

        /* ---- 门控路径: dL/dx 与门控参数梯度 (顺序与 chess 一致) ---- */
        Tensor dX = Tensor{1, m_dim};
        dX.fill(0.0f);
        accumulateGateGradFromDz(dz, m_xRow, &dX);

        /* ---- 专家路径 (只回传被选中的) ---- */
        float *dx = dX.data();
        for (int s = 0; s < m_nSelected; ++s) {
            const int i = m_selected[(std::size_t)s];
            const float gi = gp[i] * m_gateScale;   /* [D2''] 重归一化时用 g_i/Sg */
            Tensor scaled = dyRow.clone();
            float *sp = scaled.data();
            for (int j = 0; j < m_dim; ++j) { sp[j] = gi * dy[j]; }
            const Tensor e = m_expertsOwned[(std::size_t)i]->backward(scaled);
            const float *ep = e.data();
            for (int j = 0; j < m_dim; ++j) { dx[j] += ep[j]; }
        }

        return (dYc.rank() == 1) ? dX.view(Shape{m_dim}) : dX;
    }

private:
    /* ---------------- 门控 logits (线性 or MLP) ---------------- */
    void computeGateLogits()
    {
        m_z = Tensor{m_experts};
        m_z.fill(0.0f);
        if (m_gateStruct == GateStructure::Linear) {
            linalg::gemvAcc(m_z, m_Wg, m_x);          /* z += Wg·x */
            const float *bp = m_bg.data();
            float *zp = m_z.data();
            for (int i = 0; i < m_experts; ++i) { zp[i] += bp[i]; }
            return;
        }
        m_hPre.fill(0.0f);
        linalg::gemvAcc(m_hPre, m_Wg1, m_x);          /* h_pre = Wg1·x */
        const float *b1 = m_bg1.data();
        float *hp = m_hPre.data();
        for (int j = 0; j < m_gateHidden; ++j) { hp[j] += b1[j]; }
        m_hAct = m_hPre.clone();
        linalg::tanhTo(m_hAct);                       /* h = tanh(h_pre) */
        linalg::gemvAcc(m_z, m_Wg2, m_hAct);          /* z = Wg2·h */
        const float *b2 = m_bg2.data();
        float *zp = m_z.data();
        for (int i = 0; i < m_experts; ++i) { zp[i] += b2[i]; }
    }

    /*
     *  dz 已经算好 → 累加门控参数梯度 + 可选地把 Wgᵀ·dz 累加进 dX。
     *  dX 为 nullptr 时只做参数梯度 (aux 损失路径只需参数梯度)。
     *  累加顺序刻意与 chess 的 kikj/ikjk 内核一致 (k = 专家下标升序)。
     */
    void accumulateGateGradFromDz(const Tensor &dz, const Tensor &xForGrad, Tensor *dX)
    {
        const float *dzp = dz.data();
        if (m_gateStruct == GateStructure::Linear) {
            if (dX != nullptr) {
                float *dx = dX->data();
                const float *wp = m_Wg.data();
                for (int k = 0; k < m_experts; ++k) {
                    const float dk = dzp[k];
                    if (dk == 0.0f) { continue; }
                    const float *row = wp + (std::size_t)k * (std::size_t)m_dim;
                    for (int j = 0; j < m_dim; ++j) { dx[j] += dk * row[j]; }
                }
            }
            /* g_Wg += dz·xᵀ */
            float *gw = m_gWg->data();
            const float *xp = xForGrad.data();
            for (int i = 0; i < m_experts; ++i) {
                const float di = dzp[i];
                float *row = gw + (std::size_t)i * (std::size_t)m_dim;
                for (int j = 0; j < m_dim; ++j) { row[j] += di * xp[j]; }
            }
            float *gb = m_gbg->data();
            for (int i = 0; i < m_experts; ++i) { gb[i] += dzp[i]; }
            return;
        }

        /* MLP 门控: dL/dh_act = Wg2ᵀ·dz ; dL/dh_pre = ·(1−tanh²) */
        Tensor dHAct{m_gateHidden};
        dHAct.fill(0.0f);
        const float *w2 = m_Wg2.data();
        float *dh = dHAct.data();
        for (int k = 0; k < m_experts; ++k) {
            const float dk = dzp[k];
            if (dk == 0.0f) { continue; }
            const float *row = w2 + (std::size_t)k * (std::size_t)m_gateHidden;
            for (int j = 0; j < m_gateHidden; ++j) { dh[j] += dk * row[j]; }
        }
        Tensor dHPre{m_gateHidden};
        const float *ha = m_hAct.data();
        float *dhp = dHPre.data();
        for (int j = 0; j < m_gateHidden; ++j) {
            dhp[j] = dh[j] * (1.0f - ha[j] * ha[j]);
        }
        if (dX != nullptr) {
            float *dx = dX->data();
            const float *w1 = m_Wg1.data();
            for (int k = 0; k < m_gateHidden; ++k) {
                const float dk = dhp[k];
                if (dk == 0.0f) { continue; }
                const float *row = w1 + (std::size_t)k * (std::size_t)m_dim;
                for (int j = 0; j < m_dim; ++j) { dx[j] += dk * row[j]; }
            }
        }
        const float *xp = xForGrad.data();
        float *gw1 = m_gWg1->data();
        for (int i = 0; i < m_gateHidden; ++i) {
            const float di = dhp[i];
            float *row = gw1 + (std::size_t)i * (std::size_t)m_dim;
            for (int j = 0; j < m_dim; ++j) { row[j] += di * xp[j]; }
        }
        float *gb1 = m_gbg1->data();
        for (int j = 0; j < m_gateHidden; ++j) { gb1[j] += dhp[j]; }
        float *gw2 = m_gWg2->data();
        for (int i = 0; i < m_experts; ++i) {
            const float di = dzp[i];
            float *row = gw2 + (std::size_t)i * (std::size_t)m_gateHidden;
            for (int j = 0; j < m_gateHidden; ++j) { row[j] += di * ha[j]; }
        }
        float *gb2 = m_gbg2->data();
        for (int i = 0; i < m_experts; ++i) { gb2[i] += dzp[i]; }
    }

    /* top-k 选择: 严格 `>` ⇒ 并列取小下标; TopK >= E ⇒ 稠密 (按索引顺序) */
    void selectTopK()
    {
        m_nSelected = 0;
        if (m_topK >= m_experts) {
            for (int i = 0; i < m_experts; ++i) { m_selected[(std::size_t)m_nSelected++] = i; }
            return;
        }
        std::vector<char> taken((std::size_t)m_experts, 0);
        const float *gp = m_gate.data();
        const float *bias = m_biasEnabled ? m_biasGate.data() : nullptr;
        for (int k = 0; k < m_topK; ++k) {
            int best = -1;
            float bestV = bias ? -1e30f : -1.0f;
            for (int i = 0; i < m_experts; ++i) {
                if (taken[(std::size_t)i]) { continue; }
                const float v = bias ? (gp[i] + bias[i]) : gp[i];
                if (v > bestV) { bestV = v; best = i; }
            }
            if (best < 0) { break; }
            taken[(std::size_t)best] = 1;
            m_selected[(std::size_t)m_nSelected++] = best;
        }
    }

    /* 参数/梯度表重建 (ctor 与 enableMlpGate 之后调用) */
    void rebuildParamLists()
    {
        m_params.clear();
        m_paramStore.clear();
        m_grads.clear();
        m_gradStore.clear();
        m_params.push_back(&m_Wg);
        m_params.push_back(&m_bg);
        if (m_gateStruct == GateStructure::Mlp) {
            m_params.push_back(&m_Wg1);
            m_params.push_back(&m_bg1);
            m_params.push_back(&m_Wg2);
            m_params.push_back(&m_bg2);
        }
        detail::bindGrads(m_params, m_gradStore, m_grads);
        m_gWg = m_grads[0];
        m_gbg = m_grads[1];
        if (m_gateStruct == GateStructure::Mlp) {
            m_gWg1 = m_grads[2];
            m_gbg1 = m_grads[3];
            m_gWg2 = m_grads[4];
            m_gbg2 = m_grads[5];
        } else {
            m_gWg1 = m_gbg1 = m_gWg2 = m_gbg2 = nullptr;
        }
    }

    static void initUniform(Tensor &t, float lo, float hi, unsigned seed)
    {
        /* LCG 与区间公式在 `model/param_initializer.h`（仓库里唯一一份） */
        init::Lcg state = seed ? seed : 0x1234567u;
        init::uniformRange(t, lo, hi, state);
    }
    static void scaleInPlace(Tensor &t, float s)
    {
        float *p = t.data();
        for (int64_t i = 0; i < t.numel(); ++i) { p[i] *= s; }
    }

    int m_dim = 0;
    int m_experts = 0;
    int m_topK = 0;
    GateActivation m_gateAct = GateActivation::Softmax;
    GateStructure m_gateStruct = GateStructure::Linear;
    bool m_renormGate = false;   /* [D2''] top-k 权重是否按 Σg 重归一化 (默认关) */
    float m_gateScale = 1.0f;    /* 最近一次 forward 的 1/Σg (反向往用) */
    int m_gateHidden = 0;

    /* 门控参数 (线性) */
    Tensor m_Wg, m_bg;
    /* 门控参数 (MLP) */
    Tensor m_Wg1, m_bg1, m_Wg2, m_bg2;
    Tensor m_hPre, m_hAct;

    std::vector<std::unique_ptr<iLayer>> m_expertsOwned;
    std::vector<Tensor> m_expertOut;      /* 每个专家最近一次前向输出 (只对选中的有效) */

    Tensor m_x;                           /* forward 的输入 (dim,) 视图 */
    Tensor m_xRow;                        /* 同一缓冲的 (1,dim) 视图, 给专家层 */
    Tensor m_z;                           /* 门控 logits */
    Tensor m_gate;                        /* 门控概率 */
    Tensor m_out;                         /* 输出累加缓冲 (1,dim) */
    Tensor m_xSum;                        /* 本批输入的累加 (aux 损失用) */
    Tensor m_biasGate;                    /* loss-free 偏置 (非参数缓冲) */

    std::vector<int> m_selected;
    int m_nSelected = 0;

    /* D3-a: 实时路由探针。两个成员都在，但默认都不占内存/不做原子写:
       `m_routeProbeOwned` 只在 enableRouteProbe() 时分配（atomic 数组不适合放进
       每个 MoE 实例的常驻足迹），`m_routeProbe` 是"这盏灯开没开"的唯一判据。 */
    std::unique_ptr<MoeRouteProbe> m_routeProbeOwned;
    MoeRouteProbe *m_routeProbe = nullptr;

    std::vector<long long> m_usageTotal, m_usageBatch, m_usageTrain;
    std::vector<double> m_probSumBatch;
    long long m_batchForwardCount = 0;
    /* [D2''③] 逐 token 精确 aux 梯度用的缓存（只有 ExactTokens 口径才填） */
    AuxExactMode m_auxMode = AuxExactMode::MeanField;
    std::vector<float> m_auxExactP;   /* n×experts: 每次 forward 的门控概率 */
    std::vector<float> m_auxExactX;   /* n×dim    : 每次 forward 的输入 */
    bool m_biasEnabled = false;
    float m_biasRate = 0.001f;

    std::vector<Tensor *> m_params;
    std::vector<Tensor> m_paramStore;
    std::vector<Tensor *> m_grads;
    std::vector<Tensor> m_gradStore;
    Tensor *m_gWg = nullptr;
    Tensor *m_gbg = nullptr;
    Tensor *m_gWg1 = nullptr;
    Tensor *m_gbg1 = nullptr;
    Tensor *m_gWg2 = nullptr;
    Tensor *m_gbg2 = nullptr;
};

}  // namespace layers
}  // namespace RL

#endif  // RLCORE_LAYERS_MOE_H
