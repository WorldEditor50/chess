#include "moe.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

/* 一个 MlpExpert 的设备副本（Linear+Tanh → Linear+Tanh → Linear）。
   ⚠ 前向缓存 **每专家独立**：反向要读**自己那次**前向的 pre/act。共用一个缓冲会让
   反向只看到最后一个被选中专家的缓存（backend.hpp 的坑①，静默算错）。
   偏置与偏置梯度是极小向量，留在主机（add_bias / col_sum 的既有口径）。 */
struct ExpertDev
{
    GpuMatrix l1, l2, l3;   /* l1 (hidden × dim)、l2 (hidden × hidden)、l3 (dim × hidden) */
    std::vector<float> b1, b2, b3;
    std::vector<float> gb1, gb2, gb3;
    GpuAct pre1, act1, pre2, act2, out;   /* (1,hidden) (1,hidden) (1,hidden) (1,hidden) (1,dim) */
};

struct DeviceMoe::Impl
{
    Spec spec;
    std::size_t dim = 0, E = 0, K = 0, hid = 0;
    int gateAct = 0;        /* 0=Softmax 1=Logistic */
    int gateStruct = 0;     /* 0=Linear  1=Mlp     */
    std::size_t gateHid = 0;
    bool built = false;
    std::string err;

    /* 门控 */
    GpuMatrix wg;                  /* (E × dim) 线性门控权重（MLP 时不使用，与 CPU 同） */
    std::vector<float> bg, gbg;    /* 主机侧极小向量 */
    /* 门控（MLP 结构, B5）：z = Wg2·tanh(Wg1·x + bg1) + bg2 */
    GpuMatrix wg1, wg2;            /* (gateHidden × dim) / (E × gateHidden) */
    std::vector<float> bg1, bg2, gbg1, gbg2;
    std::vector<ExpertDev> exps;

    /* 设备缓冲（单样本） */
    GpuAct xDev;      /* (1,dim) 前向输入（反向还要用：专家的 gW += dPreᵀ·x） */
    GpuAct gl;        /* (1,E)   门控 logits */
    GpuAct gate;      /* (1,E)   门控概率 */
    GpuAct hPre;      /* (1,gateHidden) MLP 门控的 hidden pre-activation */
    GpuAct hAct;      /* (1,gateHidden) MLP 门控的 tanh 激活（aux 的反向要用） */
    GpuAct idx, val;  /* (1,K)   选中下标 / 门控概率（top-k 的输出，会回读主机） */
    GpuAct outDev;    /* (1,dim) */
    GpuAct scaled;    /* (1,dim) 一个专家的加权输出（vec_add 进 outDev） */
    MoETopKScratch tk;

    /* 反向缓冲（专家之间顺序复用；每次消费后立即并入 dX） */
    GpuAct dYDev, dGate, dLogit, dXDev;
    GpuAct dHAct, dHPre;                          /* (1,gateHidden) MLP 门控反向 */
    GpuAct dYs;                                   /* (1,dim)  g_i·dY */
    GpuAct dAct2, dPre2, dAct1, dPre1;            /* (1,hid) */
    GpuAct dXi;                                   /* (1,dim) 某个专家的 dX 贡献 */
    GpuAct dot1, idxK;                            /* (1,1) 行点积 / 单槽下标 */

    /* 负载均衡统计（设备上累加；addAuxGradient 时才回读） */
    GpuAct probSumAcc, xSumAcc, pBarDev, countsDev, xBarDev;
    GpuAct dzRow;    /* (1,E) dz（给 GEMM 的形态） */
    GpuAct dzCol;    /* (E,1) dz（给 aux_outer_add 的形态；形状契约见 backend.hpp） */
    GpuAct xBarRow;  /* (1,dim) 批均值 xBar */
    std::vector<long long> usageBatch;
    long long batchCnt = 0;
    std::vector<float> biasGate;   /* loss-free 偏置（只进选择，不进加权） */
    bool biasOn = false;
    float biasRate = 0.001f;

    /* 主机侧选中项缓存（每样本只回读 K 个下标 + K 个门控值） */
    std::vector<float> selIdx, selVal;

    /* 回读用的临时区 */
    std::vector<float> wbuf, gbuf, cntBuf, dzBuf;
    std::vector<float> zHost, gateHost, dGateHost;   /* logistic 的 E 个元素往返 */

    bool isMlp() const { return gateStruct == 1; }
    bool isLogistic() const { return gateAct == 1; }
    std::size_t gateParamCount() const { return isMlp() ? 6u : 2u; }

    bool fail(const char *what)
    {
        if (err.empty()) { err = what; }
        return false;
    }
};

namespace
{
#define REQ(expr)                     \
    do {                              \
        if (!(expr)) {                \
            return s.fail(#expr);     \
        }                             \
    } while (0)

/* 标准 logistic 与其导数（**分段公式与 `rlcore/src/linalg/softmax.h` 的
   `logisticF` / `logisticDeriv` 逐字相同**，所以设备侧与 CPU 侧的 σ 逐位同源）。
   backends 不 include data/linalg 头（规则 9），这里自己写一份；两者的等价性由
   test_rlcore_gpu_moe 的 [G] 节钉住。⚠ 不要换成 `RL::Sigmoid`（那是 1.702 斜率的
   "硬 sigmoid"，拿来做门控与 CPU/文献都不可比）。 */
inline float logisticFromZ(float z)
{
    if (z >= 0.0f) {
        const float e = std::exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(z);
    return e / (1.0f + e);
}
inline float logisticDerivFromY(float y) { return y * (1.0f - y); }
}  // namespace

DeviceMoe::DeviceMoe() : m_impl(new Impl()) {}
DeviceMoe::~DeviceMoe() = default;
DeviceMoe::DeviceMoe(DeviceMoe &&other) noexcept = default;
DeviceMoe &DeviceMoe::operator=(DeviceMoe &&other) noexcept = default;

bool DeviceMoe::available() const { return probe().available; }
bool DeviceMoe::built() const { return m_impl && m_impl->built; }
std::size_t DeviceMoe::dim() const { return m_impl ? m_impl->dim : 0; }
std::size_t DeviceMoe::experts() const { return m_impl ? m_impl->E : 0; }
std::size_t DeviceMoe::topK() const { return m_impl ? m_impl->K : 0; }
int DeviceMoe::gateActivation() const { return m_impl ? m_impl->gateAct : 0; }
int DeviceMoe::gateStructure() const { return m_impl ? m_impl->gateStruct : 0; }
std::size_t DeviceMoe::gateHidden() const { return m_impl ? m_impl->gateHid : 0; }
const char *DeviceMoe::last_error() const
{
    return (m_impl && !m_impl->err.empty()) ? m_impl->err.c_str() : "";
}

std::size_t DeviceMoe::paramCount() const
{
    Impl &s = *m_impl;
    if (!s.built) { return 0; }
    std::size_t t = s.E * s.dim + s.E;                     /* Wg + bg */
    if (s.isMlp()) {
        t += s.gateHid * s.dim + s.gateHid;                /* Wg1 + bg1 */
        t += s.E * s.gateHid + s.E;                        /* Wg2 + bg2 */
    }
    for (std::size_t e = 0; e < s.E; ++e) {
        t += s.hid * s.dim + s.hid;                        /* L1.W + L1.b */
        t += s.hid * s.hid + s.hid;                        /* L2.W + L2.b */
        t += s.dim * s.hid + s.dim;                        /* L3.W + L3.b */
    }
    return t;
}

bool DeviceMoe::build(const Spec &spec)
{
    Impl &s = *m_impl;
    s.spec = spec;
    s.err.clear();
    s.built = false;
    if (!probe().available) { return s.fail("GPU 不可用（probe().available == false）"); }
    if (spec.dim == 0 || spec.experts == 0 || spec.topK == 0 || spec.expertHidden == 0) {
        return s.fail("Spec 的 dim/experts/topK/expertHidden 都必须 > 0");
    }
    if (spec.gateActivation != 0 && spec.gateActivation != 1) {
        return s.fail("Spec.gateActivation 只能是 0(Softmax) 或 1(Logistic)");
    }
    if (spec.gateStructure != 0 && spec.gateStructure != 1) {
        return s.fail("Spec.gateStructure 只能是 0(Linear) 或 1(Mlp)");
    }
    if (spec.gateStructure == 1 && spec.gateHidden == 0) {
        return s.fail("Spec.gateStructure = Mlp 时 gateHidden 必须 > 0");
    }
    const std::size_t D = spec.dim, E = spec.experts, H = spec.expertHidden;
    const std::size_t K = (spec.topK > E) ? E : spec.topK;   /* 与 CPU 的 clamp 同口径 */
    s.dim = D;
    s.E = E;
    s.K = K;
    s.hid = H;
    s.gateAct = spec.gateActivation;
    s.gateStruct = spec.gateStructure;
    s.gateHid = (spec.gateStructure == 1) ? spec.gateHidden : 0;
    const std::size_t G = s.gateHid;

    s.exps.clear();
    s.exps.resize(E);
    bool okA = s.xDev.resize(1, D) && s.gl.resize(1, E) && s.gate.resize(1, E) &&
               s.idx.resize(1, K) && s.val.resize(1, K) && s.outDev.resize(1, D) &&
               s.scaled.resize(1, D) && s.dYDev.resize(1, D) && s.dGate.resize(1, E) &&
               s.dLogit.resize(1, E) && s.dXDev.resize(1, D) && s.dYs.resize(1, D) &&
               s.dAct2.resize(1, H) && s.dPre2.resize(1, H) && s.dAct1.resize(1, H) &&
               s.dPre1.resize(1, H) && s.dXi.resize(1, D) && s.dot1.resize(1, 1) &&
               s.idxK.resize(1, 1) && s.probSumAcc.resize(1, E) && s.xSumAcc.resize(1, D) &&
               s.pBarDev.resize(1, E) && s.countsDev.resize(E, 1) && s.xBarDev.resize(1, D) &&
               s.dzRow.resize(1, E) && s.dzCol.resize(E, 1) && s.xBarRow.resize(1, D) &&
               s.tk.resize(1, E);
    if (!okA) { return s.fail("设备缓冲分配失败"); }
    if (G > 0) {
        okA = s.hPre.resize(1, G) && s.hAct.resize(1, G) && s.dHAct.resize(1, G) &&
              s.dHPre.resize(1, G);
        if (!okA) { return s.fail("MLP 门控的设备缓冲分配失败"); }
    }
    for (std::size_t e = 0; e < E && okA; ++e) {
        ExpertDev &x = s.exps[e];
        okA = x.pre1.resize(1, H) && x.act1.resize(1, H) && x.pre2.resize(1, H) &&
              x.act2.resize(1, H) && x.out.resize(1, D);
    }
    if (!okA) { return s.fail("专家设备缓冲分配失败"); }

    /* resize 命中"同形状复用"时不会清零，这里显式全清一次（累加语义的缓冲尤其要清） */
    const bool okZ = s.xDev.zero() && s.gl.zero() && s.gate.zero() && s.idx.zero() &&
                     s.val.zero() && s.outDev.zero() && s.scaled.zero() && s.dYDev.zero() &&
                     s.dGate.zero() && s.dLogit.zero() && s.dXDev.zero() && s.dYs.zero() &&
                     s.dAct2.zero() && s.dPre2.zero() && s.dAct1.zero() && s.dPre1.zero() &&
                     s.dXi.zero() && s.probSumAcc.zero() && s.xSumAcc.zero() &&
                     s.pBarDev.zero() && s.countsDev.zero() && s.xBarDev.zero() &&
                     s.dzRow.zero() && s.dzCol.zero() && s.xBarRow.zero();
    if (!okZ) { return s.fail("设备缓冲清零失败"); }
    if (G > 0) {
        if (!(s.hPre.zero() && s.hAct.zero() && s.dHAct.zero() && s.dHPre.zero())) {
            return s.fail("MLP 门控的设备缓冲清零失败");
        }
    }

    s.bg.assign(E, 0.0f);
    s.gbg.assign(E, 0.0f);
    s.biasGate.assign(E, 0.0f);
    s.usageBatch.assign(E, 0);
    s.batchCnt = 0;
    s.selIdx.assign(K, -1.0f);
    s.selVal.assign(K, 0.0f);
    s.cntBuf.assign(E, 0.0f);
    s.dzBuf.assign(E, 0.0f);
    s.zHost.assign(E, 0.0f);
    s.gateHost.assign(E, 0.0f);
    s.dGateHost.assign(E, 0.0f);
    if (G > 0) {
        s.bg1.assign(G, 0.0f);
        s.bg2.assign(E, 0.0f);
        s.gbg1.assign(G, 0.0f);
        s.gbg2.assign(E, 0.0f);
    } else {
        s.bg1.clear();
        s.bg2.clear();
        s.gbg1.clear();
        s.gbg2.clear();
    }
    for (std::size_t e = 0; e < E; ++e) {
        ExpertDev &x = s.exps[e];
        x.b1.assign(H, 0.0f);
        x.b2.assign(H, 0.0f);
        x.b3.assign(D, 0.0f);
        x.gb1.assign(H, 0.0f);
        x.gb2.assign(H, 0.0f);
        x.gb3.assign(D, 0.0f);
    }
    s.built = true;
    return true;
}

/* 扁平指针表 → 设备权重 / 主机偏置。
   顺序: [0] Wg [1] bg (MLP 时再加 [2] Wg1 [3] bg1 [4] Wg2 [5] bg2)，
   然后每专家 6 项（L1.W L1.b L2.W L2.b L3.W L3.b）。 */
bool DeviceMoe::setParams(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("setParams 之前要先 build"); }
    if (p.tensors == nullptr) { return s.fail("setParams：tensors 为空"); }
    const std::size_t ng = s.gateParamCount();
    const std::size_t need = ng + 6 * s.E;
    if (p.count != need) {
        s.err = "setParams：指针表长度 " + std::to_string(p.count) + " != " +
                std::to_string(ng) + "+6·E = " + std::to_string(need);
        return false;
    }
    const float *wg = p.tensors[0], *bg = p.tensors[1];
    if (wg == nullptr || bg == nullptr) { return s.fail("setParams：门控指针为空"); }
    if (!s.wg.set(wg, s.E, s.dim)) { return s.fail("Wg set 失败"); }
    s.bg.assign(bg, bg + s.E);
    if (s.isMlp()) {
        const float *w1 = p.tensors[2], *b1 = p.tensors[3];
        const float *w2 = p.tensors[4], *b2 = p.tensors[5];
        if (w1 == nullptr || b1 == nullptr || w2 == nullptr || b2 == nullptr) {
            return s.fail("setParams：MLP 门控指针为空");
        }
        if (!s.wg1.set(w1, s.gateHid, s.dim)) { return s.fail("Wg1 set 失败"); }
        if (!s.wg2.set(w2, s.E, s.gateHid)) { return s.fail("Wg2 set 失败"); }
        s.bg1.assign(b1, b1 + s.gateHid);
        s.bg2.assign(b2, b2 + s.E);
    }
    for (std::size_t e = 0; e < s.E; ++e) {
        const float *const *q = p.tensors + ng + 6 * e;
        for (int i = 0; i < 6; ++i) {
            if (q[i] == nullptr) { return s.fail("setParams：专家参数指针为空"); }
        }
        ExpertDev &x = s.exps[e];
        if (!x.l1.set(q[0], s.hid, s.dim)) { return s.fail("专家 L1.W set 失败"); }
        x.b1.assign(q[1], q[1] + s.hid);
        if (!x.l2.set(q[2], s.hid, s.hid)) { return s.fail("专家 L2.W set 失败"); }
        x.b2.assign(q[3], q[3] + s.hid);
        if (!x.l3.set(q[4], s.dim, s.hid)) { return s.fail("专家 L3.W set 失败"); }
        x.b3.assign(q[5], q[5] + s.dim);
    }
    return true;
}

bool DeviceMoe::downloadWeights(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadWeights 之前要先 build"); }
    const std::size_t ng = s.gateParamCount();
    if (p.tensors == nullptr || p.count != ng + 6 * s.E) {
        return s.fail("downloadWeights：指针表长度不对");
    }
    auto matOut = [&s](GpuMatrix &m, const float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.wbuf.assign(rows * cols, 0.0f);
        if (!m.read_weights(s.wbuf.data())) { return false; }
        std::copy(s.wbuf.begin(), s.wbuf.begin() + (long)(rows * cols), const_cast<float *>(dst));
        return true;
    };
    if (!matOut(s.wg, p.tensors[0], s.E, s.dim)) { return s.fail("读 Wg 失败"); }
    if (p.tensors[1] != nullptr) {
        std::copy(s.bg.begin(), s.bg.end(), const_cast<float *>(p.tensors[1]));
    }
    if (s.isMlp()) {
        if (!matOut(s.wg1, p.tensors[2], s.gateHid, s.dim)) { return s.fail("读 Wg1 失败"); }
        if (p.tensors[3] != nullptr) {
            std::copy(s.bg1.begin(), s.bg1.end(), const_cast<float *>(p.tensors[3]));
        }
        if (!matOut(s.wg2, p.tensors[4], s.E, s.gateHid)) { return s.fail("读 Wg2 失败"); }
        if (p.tensors[5] != nullptr) {
            std::copy(s.bg2.begin(), s.bg2.end(), const_cast<float *>(p.tensors[5]));
        }
    }
    for (std::size_t e = 0; e < s.E; ++e) {
        const float *const *q = p.tensors + ng + 6 * e;
        ExpertDev &x = s.exps[e];
        if (!matOut(x.l1, q[0], s.hid, s.dim)) { return s.fail("读专家 L1.W 失败"); }
        if (q[1] != nullptr) { std::copy(x.b1.begin(), x.b1.end(), const_cast<float *>(q[1])); }
        if (!matOut(x.l2, q[2], s.hid, s.hid)) { return s.fail("读专家 L2.W 失败"); }
        if (q[3] != nullptr) { std::copy(x.b2.begin(), x.b2.end(), const_cast<float *>(q[3])); }
        if (!matOut(x.l3, q[4], s.dim, s.hid)) { return s.fail("读专家 L3.W 失败"); }
        if (q[5] != nullptr) { std::copy(x.b3.begin(), x.b3.end(), const_cast<float *>(q[5])); }
    }
    return true;
}

bool DeviceMoe::forward(const float *xHost, float *outHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forward 之前要先 build"); }
    if (xHost == nullptr || outHost == nullptr) { return s.fail("forward 的空指针参数"); }
    REQ(s.xDev.upload(xHost));
    REQ(forwardTo(s.xDev, s.outDev));
    REQ(s.outDev.download(outHost));
    return true;
}

bool DeviceMoe::forwardTo(const GpuAct &x, GpuAct &out)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forwardTo 之前要先 build"); }
    if (!x.valid() || x.rows() != 1 || x.cols() != s.dim) {
        return s.fail("forwardTo：x 必须是 (1,dim) 的 GpuAct");
    }
    if (!out.valid() || out.rows() != 1 || out.cols() != s.dim) {
        return s.fail("forwardTo：out 必须是 (1,dim) 的 GpuAct");
    }
    if (&x != &s.xDev) { REQ(copy_cols_device(x, s.xDev, 0, 0, s.dim)); }

    /* --- 门控 logits：线性 z = Wg·x + bg，或 MLP z = Wg2·tanh(Wg1·x + bg1) + bg2 --- */
    REQ(s.gl.zero());
    if (!s.isMlp()) {
        REQ(s.wg.gemm_batch_acc(s.xDev, s.gl));
        if (!s.bg.empty()) { REQ(add_bias(s.gl, s.bg.data())); }
    } else {
        REQ(s.hPre.zero());
        REQ(s.wg1.gemm_batch_acc(s.xDev, s.hPre));
        REQ(add_bias(s.hPre, s.bg1.data()));
        REQ(s.hAct.zero());
        REQ(tanh_device(s.hPre, s.hAct));
        REQ(s.wg2.gemm_batch_acc(s.hAct, s.gl));
        REQ(add_bias(s.gl, s.bg2.data()));
    }
    /* --- 门控激活：softmax 走设备核；logistic 在主机上按 logisticF 的分段公式求值
       （E ≤ 16 个数，往返可忽略；公式与 CPU 的 `linalg::logisticF` 逐字相同）--- */
    if (!s.isLogistic()) {
        REQ(softmax_rows_act(s.gl, s.gate));
    } else {
        REQ(s.gl.download(s.zHost.data()));
        for (std::size_t i = 0; i < s.E; ++i) { s.gateHost[i] = logisticFromZ(s.zHost[i]); }
        REQ(s.gate.upload(s.gateHost.data()));
    }

    /* --- top-k（设备侧组合实现；只回读 K 个下标与 K 个门控值）--- */
    REQ(moe_topk_device(s.gate, s.biasOn ? s.biasGate.data() : nullptr, s.K, s.idx, s.val, s.tk));
    REQ(s.idx.download(s.selIdx.data()));
    REQ(s.val.download(s.selVal.data()));

    /* --- 本批统计（aux 损失用；与 CPU 的 accumulate 位置一致：每次 forward 都累加）--- */
    REQ(vec_add(s.gate, s.probSumAcc));
    REQ(vec_add(s.xDev, s.xSumAcc));
    s.batchCnt++;
    for (std::size_t k = 0; k < s.K; ++k) {
        const int e = (int)s.selIdx[k];
        if (e >= 0 && (std::size_t)e < s.E) { s.usageBatch[(std::size_t)e]++; }
    }

    /* --- 只跑被选中的专家，按门控概率加权求和 --- */
    REQ(s.outDev.zero());
    for (std::size_t k = 0; k < s.K; ++k) {
        const int e = (int)s.selIdx[k];
        if (e < 0 || (std::size_t)e >= s.E) { continue; }
        ExpertDev &ex = s.exps[(std::size_t)e];
        REQ(ex.pre1.zero());
        REQ(ex.l1.gemm_batch_acc(s.xDev, ex.pre1));
        REQ(add_bias(ex.pre1, ex.b1.data()));
        REQ(tanh_device(ex.pre1, ex.act1));
        REQ(ex.pre2.zero());
        REQ(ex.l2.gemm_batch_acc(ex.act1, ex.pre2));
        REQ(add_bias(ex.pre2, ex.b2.data()));
        REQ(tanh_device(ex.pre2, ex.act2));
        REQ(ex.out.zero());
        REQ(ex.l3.gemm_batch_acc(ex.act2, ex.out));
        REQ(add_bias(ex.out, ex.b3.data()));
        /* 加权：scaled 的第 0..dim-1 列 = g_k·expert_out（补齐列一直是 0，见 build 的 zero） */
        REQ(copy_cols_device(ex.out, s.scaled, 0, 0, s.dim, s.selVal[k]));
        REQ(vec_add(s.scaled, s.outDev));
    }
    if (&out != &s.outDev) { REQ(copy_cols_device(s.outDev, out, 0, 0, s.dim)); }
    return true;
}

bool DeviceMoe::backward(const float *dYHost, float *dXHost, bool accumulate)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backward 之前要先 build"); }
    if (dYHost == nullptr) { return s.fail("backward 的空指针参数"); }
    REQ(s.dYDev.upload(dYHost));
    if (!backwardTo(s.dYDev, s.dXDev, accumulate)) { return false; }
    if (dXHost != nullptr) { REQ(s.dXDev.download(dXHost)); }
    return true;
}

bool DeviceMoe::backwardTo(const GpuAct &dY, GpuAct &dX, bool accumulate)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backwardTo 之前要先 build"); }
    if (!dY.valid() || dY.rows() != 1 || dY.cols() != s.dim) {
        return s.fail("backwardTo：dY 必须是 (1,dim) 的 GpuAct");
    }
    if (&dY != &s.dYDev) { REQ(copy_cols_device(dY, s.dYDev, 0, 0, s.dim)); }

    /* --- dGate_i = <dY, expert_out_i>，只填被选中的列（put_indexed 覆盖写，先清零）--- */
    REQ(s.dGate.zero());
    for (std::size_t k = 0; k < s.K; ++k) {
        const int e = (int)s.selIdx[k];
        if (e < 0 || (std::size_t)e >= s.E) { continue; }
        REQ(row_dot(s.dYDev, s.exps[(std::size_t)e].out, s.dot1));
        REQ(copy_cols_device(s.idx, s.idxK, k, 0, 1));
        REQ(put_indexed(s.dGate, s.idxK, s.dot1, s.E));
    }
    /* --- 激活的雅可比转置 dz：softmax 走设备核；logistic 在主机按 dG⊙σ(1−σ)
       （与 CPU 的 `linalg::logisticBackwardTo` 同一公式）--- */
    if (!s.isLogistic()) {
        REQ(softmax_rows_bwd_act(s.gate, s.dGate, s.dLogit));
    } else {
        REQ(s.gate.download(s.gateHost.data()));
        REQ(s.dGate.download(s.dGateHost.data()));
        for (std::size_t i = 0; i < s.E; ++i) {
            s.gateHost[i] = s.dGateHost[i] * logisticDerivFromY(s.gateHost[i]);
        }
        REQ(s.dLogit.upload(s.gateHost.data()));
    }

    /* --- 门控路径：dX 的**第一项** + 门控参数梯度（覆盖/累加由 accumulate 决定）--- */
    REQ(s.dXDev.zero());
    if (!s.isMlp()) {
        /* dX = Wgᵀ·dz；gWg = dz⊗x；gbg = Σ dz */
        REQ(s.wg.gemm_batch_x_acc(s.dLogit, s.dXDev));
        REQ(s.wg.gemm_batch_t_acc(s.dLogit, s.xDev, accumulate));
        if (!accumulate) { std::fill(s.gbg.begin(), s.gbg.end(), 0.0f); }
        REQ(s.wg.col_sum(s.dLogit, s.gbg.data()));
    } else {
        /* dH_act = Wg2ᵀ·dz ; dH_pre = dH_act⊙(1−h_act²) */
        REQ(s.dHAct.zero());
        REQ(s.wg2.gemm_batch_x_acc(s.dLogit, s.dHAct));
        REQ(s.dHPre.zero());
        REQ(tanh_grad_device(s.hAct, s.dHAct, s.dHPre));
        /* dX += Wg1ᵀ·dH_pre */
        REQ(s.wg1.gemm_batch_x_acc(s.dHPre, s.dXDev));
        /* gWg2 = dz⊗h_act ; gbg2 = Σ dz ; gWg1 = dH_pre⊗x ; gbg1 = Σ dH_pre */
        REQ(s.wg2.gemm_batch_t_acc(s.dLogit, s.hAct, accumulate));
        REQ(s.wg1.gemm_batch_t_acc(s.dHPre, s.xDev, accumulate));
        if (!accumulate) {
            std::fill(s.gbg1.begin(), s.gbg1.end(), 0.0f);
            std::fill(s.gbg2.begin(), s.gbg2.end(), 0.0f);
        }
        REQ(s.wg1.col_sum(s.dHPre, s.gbg1.data()));
        REQ(s.wg2.col_sum(s.dLogit, s.gbg2.data()));
        /* 线性门控的那两组权重在 MLP 结构下**不使用**（与 CPU 一致）：梯度保持 0，
           gbg 也一样 —— 不能让它带上 "MLP 时的 dz 之和" 这种假读数。 */
        if (!accumulate) { std::fill(s.gbg.begin(), s.gbg.end(), 0.0f); }
    }

    /* --- 专家路径：dYs = g_k·dY，再走该专家的反向；随后并入 dX --- */
    for (std::size_t k = 0; k < s.K; ++k) {
        const int e = (int)s.selIdx[k];
        if (e < 0 || (std::size_t)e >= s.E) { continue; }
        ExpertDev &ex = s.exps[(std::size_t)e];
        REQ(copy_cols_device(s.dYDev, s.dYs, 0, 0, s.dim, s.selVal[k]));
        /* l3 (dim × hidden)：dW3 = dYsᵀ·act2 */
        REQ(ex.l3.gemm_batch_t_acc(s.dYs, ex.act2, accumulate));
        if (!accumulate) { std::fill(ex.gb3.begin(), ex.gb3.end(), 0.0f); }
        REQ(ex.l3.col_sum(s.dYs, ex.gb3.data()));
        REQ(s.dAct2.zero());
        REQ(ex.l3.gemm_batch_x_acc(s.dYs, s.dAct2));
        REQ(s.dPre2.zero());
        REQ(tanh_grad_device(ex.act2, s.dAct2, s.dPre2));
        /* l2 (hidden × hidden)：dW2 = dPre2ᵀ·act1 */
        REQ(ex.l2.gemm_batch_t_acc(s.dPre2, ex.act1, accumulate));
        if (!accumulate) { std::fill(ex.gb2.begin(), ex.gb2.end(), 0.0f); }
        REQ(ex.l2.col_sum(s.dPre2, ex.gb2.data()));
        REQ(s.dAct1.zero());
        REQ(ex.l2.gemm_batch_x_acc(s.dPre2, s.dAct1));
        REQ(s.dPre1.zero());
        REQ(tanh_grad_device(ex.act1, s.dAct1, s.dPre1));
        /* l1 (hidden × dim)：dW1 = dPre1ᵀ·x */
        REQ(ex.l1.gemm_batch_t_acc(s.dPre1, s.xDev, accumulate));
        if (!accumulate) { std::fill(ex.gb1.begin(), ex.gb1.end(), 0.0f); }
        REQ(ex.l1.col_sum(s.dPre1, ex.gb1.data()));
        REQ(s.dXi.zero());
        REQ(ex.l1.gemm_batch_x_acc(s.dPre1, s.dXi));
        REQ(vec_add(s.dXi, s.dXDev));
    }
    if (&dX != &s.dXDev) { REQ(copy_cols_device(s.dXDev, dX, 0, 0, s.dim)); }
    return true;
}

bool DeviceMoe::downloadGrads(const HostGrads &g)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadGrads 之前要先 build"); }
    const std::size_t ng = s.gateParamCount();
    if (g.tensors == nullptr || g.count != ng + 6 * s.E) {
        return s.fail("downloadGrads：指针表长度不对");
    }
    auto mat = [&s](GpuMatrix &m, float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.gbuf.assign(rows * cols, 0.0f);
        /* 没被选中过的专家从来没有过梯度缓冲（gemm_batch_t_acc 只在选中时调）——
           与 CPU 的 zeroGrad + 从未累加一致，读回 0 而不是报错。 */
        if (m.read_grad(s.gbuf.data())) {
            std::copy(s.gbuf.begin(), s.gbuf.begin() + (long)(rows * cols), dst);
        } else {
            std::fill(dst, dst + rows * cols, 0.0f);
        }
        return true;
    };
    if (!mat(s.wg, g.tensors[0], s.E, s.dim)) { return s.fail("读 Wg 梯度失败"); }
    if (g.tensors[1] != nullptr) { std::copy(s.gbg.begin(), s.gbg.end(), g.tensors[1]); }
    if (s.isMlp()) {
        if (!mat(s.wg1, g.tensors[2], s.gateHid, s.dim)) { return s.fail("读 Wg1 梯度失败"); }
        if (g.tensors[3] != nullptr) { std::copy(s.gbg1.begin(), s.gbg1.end(), g.tensors[3]); }
        if (!mat(s.wg2, g.tensors[4], s.E, s.gateHid)) { return s.fail("读 Wg2 梯度失败"); }
        if (g.tensors[5] != nullptr) { std::copy(s.gbg2.begin(), s.gbg2.end(), g.tensors[5]); }
    }
    for (std::size_t e = 0; e < s.E; ++e) {
        float *const *q = g.tensors + ng + 6 * e;
        ExpertDev &x = s.exps[e];
        if (!mat(x.l1, q[0], s.hid, s.dim)) { return s.fail("读专家 L1.W 梯度失败"); }
        if (q[1] != nullptr) { std::copy(x.gb1.begin(), x.gb1.end(), q[1]); }
        if (!mat(x.l2, q[2], s.hid, s.hid)) { return s.fail("读专家 L2.W 梯度失败"); }
        if (q[3] != nullptr) { std::copy(x.gb2.begin(), x.gb2.end(), q[3]); }
        if (!mat(x.l3, q[4], s.dim, s.hid)) { return s.fail("读专家 L3.W 梯度失败"); }
        if (q[5] != nullptr) { std::copy(x.gb3.begin(), x.gb3.end(), q[5]); }
    }
    return true;
}

/* ---------------- 负载均衡 ---------------- */

bool DeviceMoe::setLossFreeBias(bool on, float rate)
{
    Impl &s = *m_impl;
    s.biasOn = on;
    s.biasRate = (rate > 0.0f) ? rate : 0.0f;
    return true;
}
bool DeviceMoe::lossFreeBiasEnabled() const { return m_impl->biasOn; }
bool DeviceMoe::resetLossFreeBias()
{
    Impl &s = *m_impl;
    std::fill(s.biasGate.begin(), s.biasGate.end(), 0.0f);
    return true;
}
const std::vector<float> &DeviceMoe::lossFreeBias() const { return m_impl->biasGate; }
long long DeviceMoe::batchForwardCount() const { return m_impl->batchCnt; }

/* Loss-Free Balancing（arXiv:2408.15664）：b_i += rate·sign(meanLoad − load_i)。
   纯控制回路，不产生任何梯度；b_i 只进 top-k 的选择比较。 */
bool DeviceMoe::updateLossFreeBias()
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("updateLossFreeBias 之前要 build"); }
    if (!s.biasOn || s.biasRate <= 0.0f || s.batchCnt <= 0) { return true; }
    const double total = (double)(s.batchCnt * (long long)s.K);
    const double meanLoad = total / (double)s.E;
    for (std::size_t i = 0; i < s.E; ++i) {
        const double e = meanLoad - (double)s.usageBatch[i];
        const float sgn = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
        s.biasGate[i] += s.biasRate * sgn;
    }
    return true;
}

/* Switch 形式的辅助负载损失梯度（L_aux = coef·E·Σ f_i·P_i）：
   * **softmax + 线性门控**（已对拍的那条）：复用设备侧的 `moe_aux_grad`（它在设备上算
     dz 与 dz⊗xBar），pBar/xBar/counts 由本层在主机上先算好（E+D 个数，极小）再作为
     **单行 (S=1)** 的输入喂进去，于是核内的 "S=1 平均" 正好等于本层的 "批均值"。
   * **logistic 激活 / MLP 结构**（B5）：dz 只有 E 个数，在主机上按与 CPU 完全相同的
     公式算（softmax 雅可比 / logistic 的 σ(1−σ)），再上传成 (1,E) 的单行，用
     `gemm_batch_t_acc(..., accumulate=true)` 累加 dz⊗xBar —— 这条路径的 MLP 版本还要
     多走一层 tanh：dH_pre = (Wg2ᵀ·dz)⊙(1−h_act²)，与 CPU 的 `accumulateGateGradFromDz`
     逐项同序。MLP 的 aux 用**最近一次前向**的 h_act（CPU 也是这么做的 —— 这是那条
     "平均场近似"的一部分，不是新偏差）。

   ⚠ 缓冲形状必须对上核的口径（踩过的坑）：`gate` 是 (1,E)（核里按
     `GATE[s*GSTRIDE+e]` 读，一行 E 个），而 **`counts` 是 (E,1) 列向量**
     （核里按 `CNT[e*CNTSTR]` 读，E 行）；把 counts 也写成 (1,E) 时 e≥1 会读到行尾
     之外（驱动返回 0），表现为"aux 梯度只有第 0 个专家对"。 */
bool DeviceMoe::addAuxGradient(float coef)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("addAuxGradient 之前要 build"); }
    if (!(coef > 0.0f)) { return true; }          /* coef=0 ⇒ 不注入（与 CPU 一致） */
    if (s.batchCnt <= 0) { return true; }
    const double total = (double)(s.batchCnt * (long long)s.K);
    if (total <= 0.0) { return true; }
    const float invCnt = (float)(1.0 / (double)s.batchCnt);
    /* pBar = probSum/cnt, xBar = xSum/cnt（设备上做缩放拷贝），f_i = usage/total */
    REQ(copy_cols_device(s.probSumAcc, s.pBarDev, 0, 0, s.E, invCnt));
    REQ(copy_cols_device(s.xSumAcc, s.xBarDev, 0, 0, s.dim, invCnt));
    for (std::size_t i = 0; i < s.E; ++i) {
        s.cntBuf[i] = (float)((double)s.usageBatch[i] / total);
    }

    if (!s.isLogistic() && !s.isMlp()) {
        /* ---- 已对拍的那条：设备内核（softmax + 线性门控）---- */
        REQ(s.countsDev.upload(s.cntBuf.data()));
        REQ(moe_aux_grad(s.wg, s.pBarDev, s.idxK, s.countsDev, s.xBarDev, s.E, coef,
                         s.dzBuf.data()));
        for (std::size_t i = 0; i < s.E; ++i) { s.gbg[i] += s.dzBuf[i]; }
        REQ(resetBatchStats());
        return true;
    }

    /* ---- B5：logistic / MLP。dz 在主机上算（E 个数），再上设备做外积累加 ---- */
    std::vector<float> pBar(s.E, 0.0f), dP(s.E, 0.0f), dz(s.E, 0.0f);
    REQ(s.pBarDev.download(pBar.data()));
    for (std::size_t i = 0; i < s.E; ++i) { dP[i] = coef * (float)s.E * s.cntBuf[i]; }
    if (!s.isLogistic()) {
        float dot = 0.0f;   /* softmax 的雅可比转置：dz = p∘(dP − <p,dP>) */
        for (std::size_t i = 0; i < s.E; ++i) { dot += pBar[i] * dP[i]; }
        for (std::size_t i = 0; i < s.E; ++i) { dz[i] = pBar[i] * (dP[i] - dot); }
    } else {
        /* logistic 的雅可比转置：dz = dP∘σ(1−σ) */
        for (std::size_t i = 0; i < s.E; ++i) { dz[i] = dP[i] * logisticDerivFromY(pBar[i]); }
    }
    std::vector<float> xBar((std::size_t)s.dim, 0.0f);
    REQ(s.xBarDev.download(xBar.data()));
    REQ(s.dzRow.zero());
    REQ(s.dzRow.upload(dz.data()));
    REQ(s.xBarRow.zero());
    REQ(s.xBarRow.upload(xBar.data()));

    if (!s.isMlp()) {
        REQ(s.wg.gemm_batch_t_acc(s.dzRow, s.xBarRow, true));
        for (std::size_t i = 0; i < s.E; ++i) { s.gbg[i] += dz[i]; }
        REQ(resetBatchStats());
        return true;
    }

    /* MLP：dH_act = Wg2ᵀ·dz ; dH_pre = dH_act⊙(1−h_act²) */
    REQ(s.dHAct.zero());
    REQ(s.wg2.gemm_batch_x_acc(s.dzRow, s.dHAct));
    REQ(s.dHPre.zero());
    REQ(tanh_grad_device(s.hAct, s.dHAct, s.dHPre));
    REQ(s.wg2.gemm_batch_t_acc(s.dzRow, s.hAct, true));
    REQ(s.wg1.gemm_batch_t_acc(s.dHPre, s.xBarRow, true));
    {
        std::vector<float> dH((std::size_t)s.gateHid, 0.0f);
        REQ(s.dHPre.download(dH.data()));
        for (std::size_t j = 0; j < s.gateHid; ++j) { s.gbg1[j] += dH[j]; }
    }
    for (std::size_t i = 0; i < s.E; ++i) { s.gbg2[i] += dz[i]; }
    REQ(resetBatchStats());
    return true;
}

bool DeviceMoe::resetBatchStats()
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("resetBatchStats 之前要 build"); }
    std::fill(s.usageBatch.begin(), s.usageBatch.end(), 0);
    s.batchCnt = 0;
    REQ(s.probSumAcc.zero());
    REQ(s.xSumAcc.zero());
    return true;
}

/* ---------------- 诊断读数 ---------------- */

bool DeviceMoe::downloadGate(float *out) const { return m_impl->gate.download(out); }

bool DeviceMoe::downloadSelected(float *idxOut, float *valOut) const
{
    Impl &s = *m_impl;
    if (idxOut != nullptr) { std::copy(s.selIdx.begin(), s.selIdx.end(), idxOut); }
    if (valOut != nullptr) { std::copy(s.selVal.begin(), s.selVal.end(), valOut); }
    return true;
}

bool DeviceMoe::downloadExpertOut(std::size_t e, float *out) const
{
    Impl &s = *m_impl;
    if (e >= s.E || out == nullptr) { return false; }
    return s.exps[e].out.download(out);
}

bool DeviceMoe::downloadGateHidden(float *out) const
{
    const Impl &s = *m_impl;
    if (!s.built || !s.isMlp() || out == nullptr) { return false; }
    return s.hAct.download(out);
}

#undef REQ

}  // namespace gpu
}  // namespace RL
