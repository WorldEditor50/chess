/*
 * ============================================================================
 *  rlcore/nn/nn_net.cpp - INet：配置 -> `layers/composite` 组装 + 扁平参数桥
 * ============================================================================
 *
 *  D2'（2026-12）把旧 `nn/legacy/nn_net.cpp`（1294 行：自带 MLPNet / TransformerNet /
 *  MoEFFN / TransformerBlock / MoEBlock / 手写反向）换成本文件（只做适配）。数值全部
 *  来自 `layers/composite/` 的类 —— 它们与旧实现逐项对拍过：
 *    * 前向：policy rel ≤ 1.4e-9、value/promo ≤ 1.2e-7（三骨干）
 *    * 参数：按序搬入后**逐字节相同**（旧 checkpoint 可直接 load）
 *    * 反向：新实现 vs 中心差分 ≤ 1.0e-4（旧实现的序列骨干反向本身有偏差，见台账 E9）
 *
 *  扁平参数顺序 = `params()` 顺序（与旧 checkpoint 一致）：
 *      MLP         : l1(w,b), l2(w,b), policy(w,b), value(w,b), [promo(w,b)]
 *      Transformer : embTok, posEmb, embCls, 每层(LN1, attn, LN2, FFN), finalNorm, P, V, [Pr]
 *      MoE         : 同上，但每层是 (LN1, attn, LN2, {专家…}, gate)
 * ============================================================================
 */
#include "nn/nn_net.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "layers/composite/seq_policy_value.h"

namespace RL {
namespace nn {

std::string backboneName(Backbone b)
{
    switch (b) {
    case Backbone::MLP: return "mlp";
    case Backbone::Transformer: return "transformer";
    case Backbone::MoE: return "moe";
    }
    return "?";
}

namespace {

/* ⚠ 本文件在 `RL::nn` 里，裸写 `Tensor` 解析成 **legacy 的 `RL::nn::Tensor`**（1-D/2-D 小张量，
   仍是 `NetOut` 与 `masked*` 的公开类型）。rlcore 的张量叫 `RL::Tensor` —— 适配层内部统一用
   下面的别名 `Tens`，两种张量别混（本轮编译错误就是混用引起的）。 */
using Tens = RL::Tensor;

/* =========================================================================
 *  公共适配基类：把 `iPolicyValueNet` 包成 `INet`（扁平参数 + 序列化）
 * ========================================================================= */
class CompositeNet : public INet
{
public:
    explicit CompositeNet(const NetConfig &cfg) : m_cfg(cfg) {}

    /* 子类在构造末尾调用一次：建扁平缓冲 */
    void bindFlat()
    {
        const std::vector<Tens *> ps = m_net->params();
        m_params.assign((std::size_t)layers::flatParamCount(ps), 0.0f);
        m_grad.assign(m_params.size(), 0.0f);
        syncFlatFromLayers();
    }

    NetOut forward(const float *feat, const float *aux) override
    {
        if (m_dirty) { syncLayersFromFlat(); }
        const int in = m_cfg.stateDim + m_cfg.auxDim;
        m_in = Tens::zeros(Shape{1, in});
        float *xp = m_in.data();
        std::memcpy(xp, feat, (std::size_t)m_cfg.stateDim * sizeof(float));
        if (m_cfg.auxDim > 0 && aux != nullptr) {
            std::memcpy(xp + m_cfg.stateDim, aux, (std::size_t)m_cfg.auxDim * sizeof(float));
        }
        const layers::PolicyValueOut o = m_net->forward(m_in);

        NetOut out;
        out.policy = Tensor((std::size_t)m_cfg.actionDim);
        std::memcpy(out.policy.data(), o.policy.data(),
                    (std::size_t)m_cfg.actionDim * sizeof(float));
        out.value = o.value.data()[0];
        if (o.promo.valid()) {
            out.promo = Tensor((std::size_t)o.promo.numel());
            std::memcpy(out.promo.data(), o.promo.data(),
                        (std::size_t)o.promo.numel() * sizeof(float));
        }
        out.moeAuxLoss = moeAuxLoss();
        return out;
    }

    void backward(const float *dlogits, float dvalue, const float *dpromo) override
    {
        Tens dP = Tens::zeros(Shape{1, m_cfg.actionDim});
        std::memcpy(dP.data(), dlogits, (std::size_t)m_cfg.actionDim * sizeof(float));
        Tens dV = Tens::zeros(Shape{1, 1});
        dV.data()[0] = dvalue;
        Tens dPr;
        if (m_cfg.usePromoHead && dpromo != nullptr) {
            dPr = Tens::zeros(Shape{1, 4});
            std::memcpy(dPr.data(), dpromo, 4 * sizeof(float));
        }
        (void)m_net->backward(dP, dV, dPr);
        /* 摊平并**累加**（一次训练步内每个样本各调一次 backward，优化器整批走一步） */
        const std::vector<Tens *> gs = m_net->grads();
        std::size_t off = 0;
        for (const Tens *g : gs) {
            const float *gp = g->data();
            for (int64_t i = 0; i < g->numel(); ++i) { m_grad[off + (std::size_t)i] += gp[i]; }
            off += (std::size_t)g->numel();
        }
        m_dirty = true;
    }

    float *parameters() override { return m_params.data(); }
    float *parametersMutable() const override { return const_cast<float *>(m_params.data()); }
    const float *parameters() const override { return m_params.data(); }

    void syncLayersFromFlat() override
    {
        const std::vector<Tens *> ps = m_net->params();
        layers::loadParamsFromFlat(ps, m_params.data());
        m_dirty = false;
        /* 不清梯度: forward() 在 dirty 时会调本函数，而批内多样本的梯度是累加的 ——
           顺手清零等于每个样本 forward 一次就把前面样本的梯度抹掉。清零只由 zeroGrad() 负责。 */
    }

    float *grad() override { return m_grad.data(); }
    size_t paramCount() const override { return m_params.size(); }
    void zeroGrad() override
    {
        std::fill(m_grad.begin(), m_grad.end(), 0.0f);
        m_net->zeroGrad();
    }

    const NetConfig &config() const override { return m_cfg; }

protected:
    void syncFlatFromLayers()
    {
        const std::vector<Tens *> ps = m_net->params();
        layers::flattenParamsInto(ps, m_params.data());
    }

    NetConfig m_cfg;
    Tens m_in;
    std::vector<float> m_params, m_grad;
    bool m_dirty = false;
    std::unique_ptr<layers::iPolicyValueNet> m_net;
};

/* ---------------- MLP ---------------- */
class MlpNetAdapter : public CompositeNet
{
public:
    MlpNetAdapter(const NetConfig &cfg, Rng &rng)
        : CompositeNet(cfg)
    {
        (void)rng;   /* 旧实现用 rng 初始化；复合类自带确定性初始化（对拍时权重由 load 覆盖） */
        m_net.reset(new layers::MlpPolicyValue(cfg.stateDim + cfg.auxDim, cfg.hidden,
                                               cfg.actionDim, cfg.usePromoHead ? 4 : 0,
                                               0x51ED270Bu));
        bindFlat();
    }
    Backbone backbone() const override { return Backbone::MLP; }
    std::string describe() const override
    {
        std::ostringstream oss;
        oss << "MLP(" << m_cfg.stateDim + m_cfg.auxDim << "-" << m_cfg.hidden << "-"
            << m_cfg.hidden << " | P" << m_cfg.actionDim << " V1"
            << (m_cfg.usePromoHead ? " Pr4" : "") << ") params=" << paramCount();
        return oss.str();
    }
};

/* ---------------- 序列骨干（Transformer / MoE） ---------------- */
class SeqNetAdapter : public CompositeNet
{
public:
    SeqNetAdapter(const NetConfig &cfg, bool moe, Rng &rng)
        : CompositeNet(cfg), m_moe(moe)
    {
        (void)rng;
        /* 只吃前 kSeqTokenPlanes 个平面（旧实现写死 13）。若 stateDim 不足以装下
           squares*13 个值就响亮失败，而不是越界读。 */
        if (cfg.boardSquares <= 0 || cfg.stateDim < cfg.boardSquares * kSeqTokenPlanes) {
            throw std::invalid_argument(
                "RL::nn::makeNet: 序列骨干要求 stateDim >= boardSquares*13 (= " +
                std::to_string(cfg.boardSquares * kSeqTokenPlanes) + ")，实得 " +
                std::to_string(cfg.stateDim));
        }
        if (moe) {
            m_net.reset(new layers::MoePolicyValue(
                cfg.stateDim, cfg.auxDim, cfg.boardSquares, kSeqTokenPlanes, cfg.dim, cfg.layers,
                cfg.heads, cfg.ffnHidden, cfg.experts, cfg.topK, cfg.actionDim,
                cfg.usePromoHead ? 4 : 0, true, 0x5EEDC0DEu));
        } else {
            m_net.reset(new layers::TransformerPolicyValue(
                cfg.stateDim, cfg.auxDim, cfg.boardSquares, kSeqTokenPlanes, cfg.dim, cfg.layers,
                cfg.heads, cfg.ffnHidden, cfg.actionDim, cfg.usePromoHead ? 4 : 0, true,
                0x5EEDC0DEu));
        }
        bindFlat();
    }

    Backbone backbone() const override { return m_moe ? Backbone::MoE : Backbone::Transformer; }
    std::string describe() const override
    {
        std::ostringstream oss;
        oss << (m_moe ? "MoE" : "Transformer") << "(d=" << m_cfg.dim << ", L=" << m_cfg.layers
            << ", h=" << m_cfg.heads;
        if (m_moe) { oss << ", experts=" << m_cfg.experts << "/top" << m_cfg.topK; }
        oss << " | P" << m_cfg.actionDim << " V1" << (m_cfg.usePromoHead ? " Pr4" : "")
            << ") params=" << paramCount();
        return oss.str();
    }

    float moeAuxLoss() const override
    {
        if (!m_moe) { return 0.0f; }
        return static_cast<const layers::MoePolicyValue *>(m_net.get())->moeAuxLoss();
    }
    void backwardMoeAux(float weight) override
    {
        if (!m_moe) { return; }
        /* aux 的梯度只进 gate：先让复合类累加进它自己的梯度缓冲，再摊平累加到 m_grad */
        layers::MoePolicyValue *mp = const_cast<layers::MoePolicyValue *>(
            static_cast<const layers::MoePolicyValue *>(m_net.get()));
        const std::vector<Tens *> gs = m_net->grads();
        std::vector<std::vector<float>> before;
        before.reserve(gs.size());
        for (const Tens *g : gs) {
            std::vector<float> v((std::size_t)g->numel());
            std::memcpy(v.data(), g->data(), v.size() * sizeof(float));
            before.push_back(std::move(v));
        }
        mp->backwardMoeAux(weight);
        std::size_t off = 0;
        for (std::size_t k = 0; k < gs.size(); ++k) {
            const float *gp = gs[k]->data();
            for (int64_t i = 0; i < gs[k]->numel(); ++i) {
                m_grad[off + (std::size_t)i] += gp[i] - before[k][(std::size_t)i];
            }
            off += (std::size_t)gs[k]->numel();
        }
        m_dirty = true;
    }
    std::vector<int> lastRoutingHistogram() const override
    {
        if (!m_moe) { return {}; }
        return static_cast<const layers::MoePolicyValue *>(m_net.get())->lastRoutingHistogram();
    }
    std::vector<float> lastGateMeanProbs() const override
    {
        if (!m_moe) { return {}; }
        return static_cast<const layers::MoePolicyValue *>(m_net.get())->lastGateMeanProbs();
    }

private:
    bool m_moe = false;
};

}  // namespace

std::unique_ptr<INet> makeNet(const NetConfig &cfg, Rng &rng)
{
    switch (cfg.backbone) {
    case Backbone::MLP:
        return std::unique_ptr<INet>(new MlpNetAdapter(cfg, rng));
    case Backbone::Transformer:
        return std::unique_ptr<INet>(new SeqNetAdapter(cfg, false, rng));
    case Backbone::MoE:
        return std::unique_ptr<INet>(new SeqNetAdapter(cfg, true, rng));
    }
    return nullptr;
}

bool maskedSoftmax(const Tensor &logits, const std::vector<float> &mask,
                   std::vector<float> &out)
{
    const size_t n = std::min((size_t)logits.count(), mask.size());
    out.assign(n, 0.0f);
    float best = -1e30f;
    bool any = false;
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f) {
            any = true;
            best = std::max(best, logits[i]);
        }
    }
    if (!any) {
        return false;
    }
    double denom = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f) {
            out[i] = std::exp(logits[i] - best);
            denom += out[i];
        }
    }
    const float inv = (float)(1.0 / denom);
    for (size_t i = 0; i < n; i++) {
        out[i] *= inv;
    }
    return true;
}

int maskedSample(const Tensor &logits, const std::vector<float> &mask, Rng &rng)
{
    std::vector<float> probs;
    if (!maskedSoftmax(logits, mask, probs)) {
        return -1;
    }
    return rng.sampleFrom(probs.data(), (int)probs.size());
}

int maskedArgmax(const Tensor &logits, const std::vector<float> &mask)
{
    int best = -1;
    float bestV = -1e30f;
    const size_t n = std::min((size_t)logits.count(), mask.size());
    for (size_t i = 0; i < n; i++) {
        if (mask[i] > 0.0f && logits[i] > bestV) {
            bestV = logits[i];
            best = (int)i;
        }
    }
    return best;
}

/* =========================================================================
 *  持久化（与旧实现的二进制格式**逐字节兼容**：旧的 .dat 可以直接 load）
 * ========================================================================= */
static const char kMagic[4] = { 'I', 'C', 'N', 'N' };
static const uint32_t kVersion = 1;

bool INet::save(const std::string &path) const
{
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    const NetConfig &c = config();
    f.write(kMagic, 4);
    uint32_t ver = kVersion;
    f.write((const char *)&ver, 4);
    int32_t backboneId = (int32_t)backbone();
    f.write((const char *)&backboneId, 4);
    int32_t fields[10] = { c.stateDim, c.auxDim, c.actionDim, c.hidden, c.dim,
                           c.layers, c.heads, c.ffnHidden, c.experts, c.topK };
    f.write((const char *)fields, sizeof(fields));
    uint8_t usePromo = c.usePromoHead ? 1 : 0;
    f.write((const char *)&usePromo, 1);
    uint64_t n = (uint64_t)paramCount();
    f.write((const char *)&n, 8);
    f.write((const char *)parameters(), (std::streamsize)(sizeof(float) * n));
    return f.good();
}

bool INet::load(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, kMagic, 4) != 0) {
        return false;
    }
    uint32_t ver = 0;
    f.read((char *)&ver, 4);
    if (ver != kVersion) {
        return false;
    }
    int32_t backboneId = -1;
    f.read((char *)&backboneId, 4);
    if (backboneId != (int32_t)backbone()) {
        return false;
    }
    int32_t fields[10] = { 0 };
    f.read((char *)fields, sizeof(fields));
    const NetConfig &c = config();
    const int32_t expect[10] = { c.stateDim, c.auxDim, c.actionDim, c.hidden, c.dim,
                                 c.layers, c.heads, c.ffnHidden, c.experts, c.topK };
    for (int i = 0; i < 10; i++) {
        if (fields[i] != expect[i]) {
            return false;
        }
    }
    uint8_t usePromo = 0;
    f.read((char *)&usePromo, 1);
    if ((usePromo != 0) != c.usePromoHead) {
        return false;
    }
    uint64_t n = 0;
    f.read((char *)&n, 8);
    if (n != (uint64_t)paramCount()) {
        return false;
    }
    f.read((char *)const_cast<INet *>(this)->parametersMutable(),
           (std::streamsize)(sizeof(float) * n));
    /* 关键: 把扁平参数拆回各层。forward() 读的是层里的张量，不是这块扁平缓冲区 ——
       漏了这一步 load() 会"返回 true 但前向还是旧权重"，而且没有任何报错。 */
    const_cast<INet *>(this)->syncLayersFromFlat();
    /* load() 不碰梯度缓冲，但换过权重后旧梯度没有意义，显式清零 */
    const_cast<INet *>(this)->zeroGrad();
    return f.good();
}

}  // namespace nn
}  // namespace RL
