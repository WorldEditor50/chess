#include "token_moe.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "backend.hpp"

namespace RL {
namespace gpu {

/* 一个 FeedForward 专家（up: D→dff + GeLU + down: dff→D，都带偏置）。
   偏置与偏置梯度留在主机（极小向量），权重/权重梯度常驻设备。 */
struct ExpertDev
{
    GpuMatrix up;    /* (dff × D) */
    GpuMatrix down;  /* (D × dff) */
    std::vector<float> bUp, bDown;
    std::vector<float> gbUp, gbDown;
};

/* 一个 (槽, 专家) 的子批缓存。⚠ 前向缓存**不能**跨 (槽,专家) 复用：反向要读**自己那次**
   前向的 pre-up 激活（GeLU 反向要它）与 up 的输入；共用一个缓冲会让反向只看到最后一组
   （backend.hpp 的坑①）。 */
struct Grp
{
    std::size_t cnt = 0;
    bool ready = false;
    GpuAct subX, preUp, act, outg;   /* 前向: (cnt,D) (cnt,dff) (cnt,dff) (cnt,D) */
    GpuAct subDY, dAct, dPre, dXg;   /* 反向 scratch（同形状） */
};

struct DeviceTokenMoe::Impl
{
    Spec spec;
    std::size_t D = 0, dff = 0, E = 0, K = 0, S = 0;
    int act = 2;   /* 0=Tanh 1=Relu 2=Gelu（= layers::ActKind 的序号） */
    bool built = false;
    std::string err;

    GpuMatrix wg;                  /* (E × D) */
    std::vector<float> bg, gbg;
    std::vector<ExpertDev> exps;

    GpuAct xDev, gl, gate, idx, val;
    GpuAct dYDev, dGate, dLogit, dXDev;
    GpuAct dotS, tmpOut, scaledSlot;   /* (S,1) 行点积 / (S,D) 输出累加 / (S,D) 单槽加权 */
    MoETopKScratch tk;

    /* 每槽一套（k 个）：idx/val 的第 k 列、组表、映射、未加权专家输出 */
    std::vector<GpuAct> idxS, valS, slotS, orderS, countS, rawS;
    std::vector<Grp> grp;          /* k*E 组 */

    /* 负载均衡统计（主机累加：E + D 个数） */
    std::vector<float> probSum, xSum;
    std::vector<long long> usageBatch;
    long long batchTokens = 0;
    std::vector<float> biasGate;
    bool biasOn = false;
    float biasRate = 0.001f;

    /* aux 的设备输入 */
    GpuAct pBarDev, xBarDev, countsDev;
    std::vector<float> cntBuf, dzBuf;

    /* 主机侧选中项缓存（每 token 回读 K 个下标 + K 个门控值） */
    std::vector<float> selIdx, selVal;
    /* 每槽 E 个样本数：**每槽一份**（共用一个数组时第二槽会覆盖第一槽 —— 曾在 topK>1 上
       整层全错：用的都是最后一槽的分组大小） */
    std::vector<std::vector<float>> cntHost;

    std::vector<float> wbuf, gbuf;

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
}  // namespace

DeviceTokenMoe::DeviceTokenMoe() : m_impl(new Impl()) {}
DeviceTokenMoe::~DeviceTokenMoe() = default;
DeviceTokenMoe::DeviceTokenMoe(DeviceTokenMoe &&other) noexcept = default;
DeviceTokenMoe &DeviceTokenMoe::operator=(DeviceTokenMoe &&other) noexcept = default;

bool DeviceTokenMoe::available() const { return probe().available; }
bool DeviceTokenMoe::built() const { return m_impl && m_impl->built; }
std::size_t DeviceTokenMoe::dim() const { return m_impl ? m_impl->D : 0; }
std::size_t DeviceTokenMoe::hidden() const { return m_impl ? m_impl->dff : 0; }
std::size_t DeviceTokenMoe::experts() const { return m_impl ? m_impl->E : 0; }
std::size_t DeviceTokenMoe::topK() const { return m_impl ? m_impl->K : 0; }
std::size_t DeviceTokenMoe::tokens() const { return m_impl ? m_impl->S : 0; }
int DeviceTokenMoe::activation() const { return m_impl ? m_impl->act : 2; }
const char *DeviceTokenMoe::last_error() const
{
    return (m_impl && !m_impl->err.empty()) ? m_impl->err.c_str() : "";
}

std::size_t DeviceTokenMoe::paramCount() const
{
    Impl &s = *m_impl;
    if (!s.built) { return 0; }
    std::size_t t = s.E * s.D + s.E;                 /* Wg + bg */
    for (std::size_t e = 0; e < s.E; ++e) {
        t += s.dff * s.D + s.dff;                    /* up.W + up.b */
        t += s.D * s.dff + s.D;                      /* down.W + down.b */
    }
    return t;
}

bool DeviceTokenMoe::build(const Spec &spec)
{
    Impl &s = *m_impl;
    s.spec = spec;
    s.err.clear();
    s.built = false;
    if (!probe().available) { return s.fail("GPU 不可用（probe().available == false）"); }
    if (spec.dim == 0 || spec.hidden == 0 || spec.experts == 0 || spec.topK == 0 ||
        spec.tokens == 0) {
        return s.fail("Spec 的 dim/hidden/experts/topK/tokens 都必须 > 0");
    }
    const std::size_t D = spec.dim, H = spec.hidden, E = spec.experts, R = spec.tokens;
    const std::size_t K = (spec.topK > E) ? E : spec.topK;
    if (spec.activation < 0 || spec.activation > 2) {
        return s.fail("Spec.activation 只能是 0(Tanh) / 1(Relu) / 2(Gelu)");
    }
    s.D = D;
    s.dff = H;
    s.E = E;
    s.K = K;
    s.S = R;
    s.act = spec.activation;

    s.exps.clear();
    s.exps.resize(E);
    /* ⚠ 用 resize 而不是 assign(vector 初值)：GpuAct/GpuMatrix 是 move-only，
       vector::assign 需要拷贝构造。 */
    s.idxS.resize(K);
    s.valS.resize(K);
    s.slotS.resize(K);
    s.orderS.resize(K);
    s.countS.resize(K);
    s.rawS.resize(K);
    s.grp.resize(K * E);

    bool ok = s.xDev.resize(R, D) && s.gl.resize(R, E) && s.gate.resize(R, E) &&
              s.idx.resize(R, K) && s.val.resize(R, K) && s.dYDev.resize(R, D) &&
              s.dGate.resize(R, E) && s.dLogit.resize(R, E) && s.dXDev.resize(R, D) &&
              s.dotS.resize(R, 1) && s.tmpOut.resize(R, D) && s.scaledSlot.resize(R, D) &&
              s.tk.resize(R, E) &&
              s.pBarDev.resize(1, E) && s.xBarDev.resize(1, D) && s.countsDev.resize(E, 1);
    for (std::size_t k = 0; k < K && ok; ++k) {
        ok = s.idxS[k].resize(R, 1) && s.valS[k].resize(R, 1) && s.slotS[k].resize(R, 1) &&
             s.orderS[k].resize(E, R) && s.countS[k].resize(E, 1) && s.rawS[k].resize(R, D);
    }
    for (std::size_t k = 0; k < K * E && ok; ++k) {
        Grp &g = s.grp[k];
        /* 子批形状随前向变；这里先按 (1, ·) 占位，forward 里按实际样本数 resize */
        ok = g.subX.resize(1, D) && g.preUp.resize(1, H) && g.act.resize(1, H) &&
             g.outg.resize(1, D) && g.subDY.resize(1, D) && g.dAct.resize(1, H) &&
             g.dPre.resize(1, H) && g.dXg.resize(1, D);
    }
    if (!ok) { return s.fail("设备缓冲分配失败"); }

    const bool okZ = s.xDev.zero() && s.gl.zero() && s.gate.zero() && s.idx.zero() &&
                     s.val.zero() && s.dYDev.zero() && s.dGate.zero() && s.dLogit.zero() &&
                     s.dXDev.zero() && s.dotS.zero() && s.tmpOut.zero() && s.scaledSlot.zero();
    if (!okZ) { return s.fail("设备缓冲清零失败"); }
    for (std::size_t k = 0; k < K; ++k) {
        if (!s.idxS[k].zero() || !s.valS[k].zero() || !s.slotS[k].zero() ||
            !s.orderS[k].zero() || !s.countS[k].zero() || !s.rawS[k].zero()) {
            return s.fail("每槽缓冲清零失败");
        }
    }

    s.bg.assign(E, 0.0f);
    s.gbg.assign(E, 0.0f);
    s.biasGate.assign(E, 0.0f);
    s.usageBatch.assign(E, 0);
    s.batchTokens = 0;
    s.probSum.assign(E, 0.0f);
    s.xSum.assign(D, 0.0f);
    s.selIdx.assign(R * K, -1.0f);
    s.selVal.assign(R * K, 0.0f);
    s.cntHost.assign(K, std::vector<float>((std::size_t)E, 0.0f));
    s.cntBuf.assign(E, 0.0f);
    s.dzBuf.assign(E, 0.0f);
    for (std::size_t e = 0; e < E; ++e) {
        ExpertDev &x = s.exps[e];
        x.bUp.assign(H, 0.0f);
        x.bDown.assign(D, 0.0f);
        x.gbUp.assign(H, 0.0f);
        x.gbDown.assign(D, 0.0f);
    }
    s.built = true;
    return true;
}

bool DeviceTokenMoe::setParams(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("setParams 之前要先 build"); }
    if (p.tensors == nullptr) { return s.fail("setParams：tensors 为空"); }
    const std::size_t need = 2 + 4 * s.E;
    if (p.count != need) {
        s.err = "setParams：指针表长度 " + std::to_string(p.count) + " != 2+4·E = " +
                std::to_string(need);
        return false;
    }
    if (p.tensors[0] == nullptr || p.tensors[1] == nullptr) {
        return s.fail("setParams：门控指针为空");
    }
    if (!s.wg.set(p.tensors[0], s.E, s.D)) { return s.fail("Wg set 失败"); }
    s.bg.assign(p.tensors[1], p.tensors[1] + s.E);
    for (std::size_t e = 0; e < s.E; ++e) {
        const float *const *q = p.tensors + 2 + 4 * e;
        for (int i = 0; i < 4; ++i) {
            if (q[i] == nullptr) { return s.fail("setParams：专家参数指针为空"); }
        }
        ExpertDev &x = s.exps[e];
        if (!x.up.set(q[0], s.dff, s.D)) { return s.fail("专家 up.W set 失败"); }
        x.bUp.assign(q[1], q[1] + s.dff);
        if (!x.down.set(q[2], s.D, s.dff)) { return s.fail("专家 down.W set 失败"); }
        x.bDown.assign(q[3], q[3] + s.D);
    }
    return true;
}

bool DeviceTokenMoe::downloadWeights(const HostParams &p)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadWeights 之前要先 build"); }
    if (p.tensors == nullptr || p.count != 2 + 4 * s.E) {
        return s.fail("downloadWeights：指针表长度不对");
    }
    auto matOut = [&s](GpuMatrix &m, const float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.wbuf.assign(rows * cols, 0.0f);
        if (!m.read_weights(s.wbuf.data())) { return false; }
        std::copy(s.wbuf.begin(), s.wbuf.begin() + (long)(rows * cols), const_cast<float *>(dst));
        return true;
    };
    if (!matOut(s.wg, p.tensors[0], s.E, s.D)) { return s.fail("读 Wg 失败"); }
    if (p.tensors[1] != nullptr) {
        std::copy(s.bg.begin(), s.bg.end(), const_cast<float *>(p.tensors[1]));
    }
    for (std::size_t e = 0; e < s.E; ++e) {
        const float *const *q = p.tensors + 2 + 4 * e;
        ExpertDev &x = s.exps[e];
        if (!matOut(x.up, q[0], s.dff, s.D)) { return s.fail("读专家 up.W 失败"); }
        if (q[1] != nullptr) { std::copy(x.bUp.begin(), x.bUp.end(), const_cast<float *>(q[1])); }
        if (!matOut(x.down, q[2], s.D, s.dff)) { return s.fail("读专家 down.W 失败"); }
        if (q[3] != nullptr) { std::copy(x.bDown.begin(), x.bDown.end(), const_cast<float *>(q[3])); }
    }
    return true;
}

bool DeviceTokenMoe::downloadGrads(const HostGrads &g)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("downloadGrads 之前要先 build"); }
    if (g.tensors == nullptr || g.count != 2 + 4 * s.E) {
        return s.fail("downloadGrads：指针表长度不对");
    }
    auto mat = [&s](GpuMatrix &m, float *dst, std::size_t rows, std::size_t cols) {
        if (dst == nullptr) { return true; }
        s.gbuf.assign(rows * cols, 0.0f);
        /* 没被选中过的专家从没有过梯度缓冲 ⇒ 读回 0（与 CPU 的 zeroGrad + 未累加一致） */
        if (m.read_grad(s.gbuf.data())) {
            std::copy(s.gbuf.begin(), s.gbuf.begin() + (long)(rows * cols), dst);
        } else {
            std::fill(dst, dst + rows * cols, 0.0f);
        }
        return true;
    };
    if (!mat(s.wg, g.tensors[0], s.E, s.D)) { return s.fail("读 Wg 梯度失败"); }
    if (g.tensors[1] != nullptr) { std::copy(s.gbg.begin(), s.gbg.end(), g.tensors[1]); }
    for (std::size_t e = 0; e < s.E; ++e) {
        float *const *q = g.tensors + 2 + 4 * e;
        ExpertDev &x = s.exps[e];
        if (!mat(x.up, q[0], s.dff, s.D)) { return s.fail("读专家 up.W 梯度失败"); }
        if (q[1] != nullptr) { std::copy(x.gbUp.begin(), x.gbUp.end(), q[1]); }
        if (!mat(x.down, q[2], s.D, s.dff)) { return s.fail("读专家 down.W 梯度失败"); }
        if (q[3] != nullptr) { std::copy(x.gbDown.begin(), x.gbDown.end(), q[3]); }
    }
    return true;
}

bool DeviceTokenMoe::forward(const float *xHost, float *outHost)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forward 之前要先 build"); }
    if (xHost == nullptr || outHost == nullptr) { return s.fail("forward 的空指针参数"); }
    REQ(s.xDev.upload(xHost));
    if (!forwardTo(s.xDev, s.tmpOut)) { return false; }
    REQ(s.tmpOut.download(outHost));
    return true;
}

bool DeviceTokenMoe::forwardTo(const GpuAct &x, GpuAct &out)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("forwardTo 之前要先 build"); }
    if (!x.valid() || x.rows() != s.S || x.cols() != s.D) {
        return s.fail("forwardTo：x 必须是 (S,D) 的 GpuAct");
    }
    if (!out.valid() || out.rows() != s.S || out.cols() != s.D) {
        return s.fail("forwardTo：out 必须是 (S,D) 的 GpuAct");
    }
    if (&x != &s.xDev) { REQ(copy_cols_device(x, s.xDev, 0, 0, s.D)); }

    /* --- 门控：logits = x·Wgᵀ + bg，逐 token softmax --- */
    REQ(s.gl.zero());
    REQ(s.wg.gemm_batch_acc(s.xDev, s.gl));
    if (!s.bg.empty()) { REQ(add_bias(s.gl, s.bg.data())); }
    REQ(softmax_rows_act(s.gl, s.gate));

    /* --- 每 token top-k（设备侧组合实现）--- */
    REQ(moe_topk_device(s.gate, s.biasOn ? s.biasGate.data() : nullptr, s.K, s.idx, s.val, s.tk));
    REQ(s.idx.download(s.selIdx.data()));
    REQ(s.val.download(s.selVal.data()));

    /* --- 批统计（aux 损失用）：Σ gate 与 Σ x 在主机累加（E+D 个数）--- */
    REQ(s.wg.col_sum(s.gate, s.probSum.data()));
    REQ(s.wg.col_sum(s.xDev, s.xSum.data()));
    for (std::size_t r = 0; r < s.S; ++r) {
        for (std::size_t k = 0; k < s.K; ++k) {
            const int e = (int)s.selIdx[r * s.K + k];
            if (e >= 0 && (std::size_t)e < s.E) { s.usageBatch[(std::size_t)e]++; }
        }
    }
    s.batchTokens += (long long)s.S;

    /* --- 按槽拆：第 k 槽自己的 idx/val/映射/组表 --- */
    for (std::size_t k = 0; k < s.K; ++k) {
        REQ(copy_cols_device(s.idx, s.idxS[k], k, 0, 1));
        REQ(copy_cols_device(s.val, s.valS[k], k, 0, 1));
        REQ(moe_slot(s.idxS[k], s.slotS[k]));
        REQ(moe_order(s.idxS[k], s.orderS[k], s.countS[k]));
        REQ(s.countS[k].download(s.cntHost[k].data()));
        REQ(s.rawS[k].zero());
    }

    /* --- 每个 (槽, 专家) 一次批量前向 + 散回（带该 token 的门控概率做行缩放）--- */
    for (std::size_t k = 0; k < s.K; ++k) {
        for (std::size_t e = 0; e < s.E; ++e) {
            Grp &g = s.grp[k * s.E + e];
            const std::size_t cnt = (std::size_t)s.cntHost[k][e];
            g.ready = false;
            g.cnt = cnt;
            if (cnt == 0) { continue; }
            if (!g.subX.resize(cnt, s.D) || !g.preUp.resize(cnt, s.dff) ||
                !g.act.resize(cnt, s.dff) || !g.outg.resize(cnt, s.D)) {
                return s.fail("子批缓冲分配失败");
            }
            REQ(moe_gather(s.xDev, g.subX, s.orderS[k], cnt, e));
            REQ(g.preUp.zero());
            REQ(s.exps[e].up.gemm_batch_acc(g.subX, g.preUp));
            REQ(add_bias(g.preUp, s.exps[e].bUp.data()));
            REQ(g.act.zero());
            /* 激活分派（B6）：Gelu 走融合核（对**输入**求导），Tanh/Relu 走设备核
               （对**输出**求导）—— 与 CPU 的 `Layer<Gelu>` 特化同口径。 */
            if (s.act == 2) {
                REQ(gelu_forward(g.preUp, g.act));
            } else if (s.act == 1) {
                REQ(relu_forward(g.preUp, g.act));
            } else {
                REQ(tanh_device(g.preUp, g.act));
            }
            REQ(g.outg.zero());
            REQ(s.exps[e].down.gemm_batch_acc(g.act, g.outg));
            REQ(add_bias(g.outg, s.exps[e].bDown.data()));
            /* ⚠ 散回的是**未加权**的专家输出：门控梯度 dG_t,e = <dY_t, Expert_e(h_t)>
               用的是未加权值（CPU 的 m_expOut 也是未加权的），加权只在合成输出时做。 */
            REQ(moe_scatter(g.outg, s.rawS[k], s.slotS[k], s.idxS[k], e));
            g.ready = true;
        }
    }

    /* --- out = Σ_k val_k ⊙ raw_k（加权在合成这一步做，见上面的注释）--- */
    for (std::size_t k = 0; k < s.K; ++k) {
        REQ(scale_rows(s.rawS[k], s.valS[k], s.scaledSlot));
        if (k == 0) {
            REQ(copy_cols_device(s.scaledSlot, s.tmpOut, 0, 0, s.D));
        } else {
            REQ(vec_add(s.scaledSlot, s.tmpOut));
        }
    }
    if (&out != &s.tmpOut) { REQ(copy_cols_device(s.tmpOut, out, 0, 0, s.D)); }
    return true;
}

bool DeviceTokenMoe::backward(const float *dYHost, float *dXHost, bool accumulate)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backward 之前要先 build"); }
    if (dYHost == nullptr) { return s.fail("backward 的空指针参数"); }
    REQ(s.dYDev.upload(dYHost));
    if (!backwardTo(s.dYDev, s.dXDev, accumulate)) { return false; }
    if (dXHost != nullptr) { REQ(s.dXDev.download(dXHost)); }
    return true;
}

bool DeviceTokenMoe::backwardTo(const GpuAct &dY, GpuAct &dX, bool accumulate)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("backwardTo 之前要先 build"); }
    if (!dY.valid() || dY.rows() != s.S || dY.cols() != s.D) {
        return s.fail("backwardTo：dY 必须是 (S,D) 的 GpuAct");
    }
    if (&dY != &s.dYDev) { REQ(copy_cols_device(dY, s.dYDev, 0, 0, s.D)); }

    /* 覆盖语义由"先全清再累加"实现：同一个专家可能出现在**多个槽**里，
       组内必须累加，所以下面所有 gemmt 都用 accumulate=true。 */
    if (!accumulate) {
        REQ(s.wg.zero_grad());
        for (std::size_t e = 0; e < s.E; ++e) {
            REQ(s.exps[e].up.zero_grad());
            REQ(s.exps[e].down.zero_grad());
            std::fill(s.exps[e].gbUp.begin(), s.exps[e].gbUp.end(), 0.0f);
            std::fill(s.exps[e].gbDown.begin(), s.exps[e].gbDown.end(), 0.0f);
        }
        std::fill(s.gbg.begin(), s.gbg.end(), 0.0f);
    }

    /* --- dG_t,e = <dY_t, raw_k[t]>（只对选中项；各槽写不同列，互不覆盖）--- */
    REQ(s.dGate.zero());
    for (std::size_t k = 0; k < s.K; ++k) {
        REQ(row_dot(s.dYDev, s.rawS[k], s.dotS));
        REQ(put_indexed(s.dGate, s.idxS[k], s.dotS, s.E));
    }
    /* --- 逐 token softmax 的雅可比转置 --- */
    REQ(softmax_rows_bwd_act(s.gate, s.dGate, s.dLogit));

    /* --- 门控梯度 + 门控路对输入的贡献 --- */
    REQ(s.dXDev.zero());                                    /* 两条路都在同一缓冲上求和 */
    REQ(s.wg.gemm_batch_x_acc(s.dLogit, s.dXDev));
    REQ(s.wg.gemm_batch_t_acc(s.dLogit, s.xDev, true));
    REQ(s.wg.col_sum(s.dLogit, s.gbg.data()));

    /* --- 专家路：每个 (槽, 专家) 一次批量反向；dY 先按 val_k 缩放再进专家 --- */
    for (std::size_t k = 0; k < s.K; ++k) {
        for (std::size_t e = 0; e < s.E; ++e) {
            Grp &g = s.grp[k * s.E + e];
            if (!g.ready || g.cnt == 0) { continue; }
            const std::size_t cnt = g.cnt;
            if (!g.subDY.resize(cnt, s.D) || !g.dAct.resize(cnt, s.dff) ||
                !g.dPre.resize(cnt, s.dff) || !g.dXg.resize(cnt, s.D)) {
                return s.fail("子批反向缓冲分配失败");
            }
            ExpertDev &x = s.exps[e];
            REQ(moe_gather(s.dYDev, g.subDY, s.orderS[k], cnt, e, &s.valS[k]));
            REQ(x.down.gemm_batch_t_acc(g.subDY, g.act, true));
            REQ(x.down.col_sum(g.subDY, x.gbDown.data()));
            REQ(g.dAct.zero());
            REQ(x.down.gemm_batch_x_acc(g.subDY, g.dAct));
            REQ(g.dPre.zero());
            /* 激活反向分派（B6）：Gelu 对**输入** preUp 求导；Tanh/Relu 对**输出** act 求导。 */
            if (s.act == 2) {
                REQ(gelu_backward(g.preUp, g.dAct, g.dPre));
            } else if (s.act == 1) {
                REQ(relu_backward(g.act, g.dAct, g.dPre));
            } else {
                REQ(tanh_grad_device(g.act, g.dAct, g.dPre));
            }
            REQ(x.up.gemm_batch_t_acc(g.dPre, g.subX, true));
            REQ(x.up.col_sum(g.dPre, x.gbUp.data()));
            REQ(g.dXg.zero());
            REQ(x.up.gemm_batch_x_acc(g.dPre, g.dXg));
            REQ(moe_scatter(g.dXg, s.dXDev, s.slotS[k], s.idxS[k], e));
        }
    }
    /* dX = dlogits·Wg（门控路）+ Σ_{k,e} scatter(专家反向) —— 两条路在同一缓冲上相加 */
    if (&dX != &s.dXDev) { REQ(copy_cols_device(s.dXDev, dX, 0, 0, s.D)); }
    return true;
}

/* ---------------- 负载均衡 ---------------- */

bool DeviceTokenMoe::setLossFreeBias(bool on, float rate)
{
    Impl &s = *m_impl;
    s.biasOn = on;
    s.biasRate = (rate > 0.0f) ? rate : 0.0f;
    return true;
}
bool DeviceTokenMoe::lossFreeBiasEnabled() const { return m_impl->biasOn; }
bool DeviceTokenMoe::resetLossFreeBias()
{
    Impl &s = *m_impl;
    std::fill(s.biasGate.begin(), s.biasGate.end(), 0.0f);
    return true;
}
const std::vector<float> &DeviceTokenMoe::lossFreeBias() const { return m_impl->biasGate; }
long long DeviceTokenMoe::batchTokenCount() const { return m_impl->batchTokens; }

bool DeviceTokenMoe::updateLossFreeBias()
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("updateLossFreeBias 之前要 build"); }
    if (!s.biasOn || s.biasRate <= 0.0f || s.batchTokens <= 0) { return true; }
    const double total = (double)s.batchTokens * (double)s.K;
    const double meanLoad = total / (double)s.E;
    for (std::size_t i = 0; i < s.E; ++i) {
        const double e = meanLoad - (double)s.usageBatch[i];
        const float sgn = (e > 0.0) ? 1.0f : ((e < 0.0) ? -1.0f : 0.0f);
        s.biasGate[i] += s.biasRate * sgn;
    }
    return true;
}

/* aux：pBar/xBar/counts 在主机算好（E+D 个数）后作为**单行 (S=1)** 喂给
   `moe_aux_grad`（核内除以 S=1 正好等于本层的批均值）。
   ⚠ counts 必须是 **(E,1) 列向量**（核里按 CNT[e*CNTSTR] 读），传 (1,E) 会让 e≥1
     读到行尾之外（驱动返回 0）——B1 轮踩过，这里同样钉住。 */
bool DeviceTokenMoe::addAuxGradient(float coef)
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("addAuxGradient 之前要 build"); }
    if (!(coef > 0.0f)) { return true; }
    if (s.batchTokens <= 0) { return true; }
    const double total = (double)s.batchTokens * (double)s.K;
    if (total <= 0.0) { return true; }
    const float inv = (float)(1.0 / (double)s.batchTokens);
    std::vector<float> pBar(s.E, 0.0f), xBar(s.D, 0.0f);
    for (std::size_t i = 0; i < s.E; ++i) { pBar[i] = s.probSum[i] * inv; }
    for (std::size_t d = 0; d < s.D; ++d) { xBar[d] = s.xSum[d] * inv; }
    for (std::size_t i = 0; i < s.E; ++i) {
        s.cntBuf[i] = (float)((double)s.usageBatch[i] / total);
    }
    REQ(s.pBarDev.upload(pBar.data()));
    REQ(s.xBarDev.upload(xBar.data()));
    REQ(s.countsDev.upload(s.cntBuf.data()));
    REQ(moe_aux_grad(s.wg, s.pBarDev, s.idxS[0], s.countsDev, s.xBarDev, s.E, coef,
                     s.dzBuf.data()));
    for (std::size_t i = 0; i < s.E; ++i) { s.gbg[i] += s.dzBuf[i]; }
    REQ(resetBatchStats());
    return true;
}

bool DeviceTokenMoe::resetBatchStats()
{
    Impl &s = *m_impl;
    if (!s.built) { return s.fail("resetBatchStats 之前要 build"); }
    std::fill(s.usageBatch.begin(), s.usageBatch.end(), 0);
    std::fill(s.probSum.begin(), s.probSum.end(), 0.0f);
    std::fill(s.xSum.begin(), s.xSum.end(), 0.0f);
    s.batchTokens = 0;
    return true;
}

/* ---------------- 诊断读数 ---------------- */

bool DeviceTokenMoe::downloadGate(float *out) const { return m_impl->gate.download(out); }

bool DeviceTokenMoe::downloadSelected(float *idxOut, float *valOut) const
{
    Impl &s = *m_impl;
    if (idxOut != nullptr) { std::copy(s.selIdx.begin(), s.selIdx.end(), idxOut); }
    if (valOut != nullptr) { std::copy(s.selVal.begin(), s.selVal.end(), valOut); }
    return true;
}

bool DeviceTokenMoe::downloadRaw(std::size_t slot, float *out) const
{
    Impl &s = *m_impl;
    if (slot >= s.K || out == nullptr) { return false; }
    return s.rawS[slot].download(out);
}

#undef REQ

}  // namespace gpu
}  // namespace RL
