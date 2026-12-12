/*
   ============================================================
    test_rlcore_gpu_moe — 设备侧 MoE（B1）与 `layers::Moe` 的逐项对拍
   ============================================================
    对拍对象：`layers::Moe`（CPU，per-sample 门控 + top-k + aux + loss-free bias）
            ↔ `gpu::DeviceMoe`

    闸门（规则 4：每条都打印**最坏点下标 + 设备值 + 参考值 + 判据 + 比值**）:
      [M] 微内核：moe_topk_device（含掩码路径）、gemm_batch_acc(单行)、softmax_rows_act、
          row_dot / put_indexed、MlpExpert 三段链路
      [P] 整层：前向 out / 反向 dX / gWg / gbg / 每个专家的 6 项参数梯度
          （topK=1、topK=2、topK=E 三种）
      [D] 独立仲裁：设备 dX 与**中心差分**（沿 x 逐元素）对拍
      [B] loss-free 偏置：只改 top-k 选择、不改输出（选择与 CPU 逐一相同）
      [A] aux 负载损失：只进门控梯度（专家梯度必须保持 0 变化）
      [T] 同一轮计时（CPU fwd+bwd vs 设备 fwd+bwd，设备含 upload/download）

    精度口径：设备 GEMM 的 fp32 累加可能被 FMA 融合 ⇒ 不要求逐位相等。
    前向/反向 1e-5 绝对 + 1e-4 相对；梯度 1e-6 绝对 + 2e-4 相对
    （与 test_rlcore_gpu_transformer 同一口径）。GPU 不可用时整测试跳过（返回 0）。
   ============================================================
*/
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/gpu/backend.hpp"
#include "backends/gpu/moe.hpp"
#include "data/tensor.h"
#include "layers/moe.h"

using RL::Shape;
using RL::Tensor;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char *what)
{
    if (ok) {
        ++g_pass;
        std::printf("  [ OK ] %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 规则 4：打印最坏点下标 + 两侧的值 + 判据 */
static bool cmpVec(const char *what, const std::vector<float> &dev, const std::vector<float> &ref,
                   float atol, float rtol)
{
    if (dev.size() != ref.size()) {
        std::printf("  [FAIL] %s: 长度 %zu vs %zu\n", what, dev.size(), ref.size());
        ++g_fail;
        return false;
    }
    double worst = 0.0;
    std::size_t wi = 0;
    float wd = 0.0f, wr = 0.0f, wcrit = 0.0f;
    for (std::size_t i = 0; i < dev.size(); ++i) {
        const double d = std::fabs((double)dev[i] - (double)ref[i]);
        const double crit =
            (double)atol + (double)rtol * std::max(std::fabs(dev[i]), std::fabs(ref[i]));
        const double r = crit > 0.0 ? d / crit : d;
        if (r > worst) {
            worst = r;
            wi = i;
            wd = dev[i];
            wr = ref[i];
            wcrit = (float)crit;
        }
    }
    const bool ok = worst <= 1.0;
    std::printf("  [%s] %-20s n=%-5zu worst@%zu: 设备=%.9g 参考=%.9g |D|=%.3g 判据=%.3g 比值=%.2f\n",
                ok ? " OK " : "FAIL", what, dev.size(), wi, (double)wd, (double)wr,
                std::fabs((double)wd - (double)wr), (double)wcrit, worst);
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
    return ok;
}

static void fillRandom(std::vector<float> &v, unsigned seed, float lo, float hi)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (float &x : v) {
        x = d(rng);
    }
}

static void copyTensor(const Tensor &t, std::vector<float> &dst)
{
    const int64_t n = t.numel();
    const float *p = t.data();
    dst.assign((std::size_t)n, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        dst[(std::size_t)i] = p[i];
    }
}

/* ============================================================
    [M] 微内核闸门：把用到的每个设备算子单独验一遍
   ============================================================ */

/* 主机标量参考：top-k（严格 > ⇒ 并列取小下标；有偏置时初值 −1e30，与 CPU 同口径） */
static void refTopK(const std::vector<float> &gate, int rows, int E, int K, const float *bias,
                    std::vector<int> &idx, std::vector<float> &val)
{
    idx.assign((std::size_t)rows * K, -1);
    val.assign((std::size_t)rows * K, 0.0f);
    for (int s = 0; s < rows; ++s) {
        std::vector<char> taken((std::size_t)E, 0);
        for (int k = 0; k < K; ++k) {
            int best = -1;
            float bestV = (bias != nullptr) ? -1e30f : -1.0f;
            for (int i = 0; i < E; ++i) {
                if (taken[(std::size_t)i]) { continue; }
                const float g = gate[(std::size_t)s * E + i];
                const float v = (bias != nullptr) ? (g + bias[i]) : g;
                if (v > bestV) {
                    bestV = v;
                    best = i;
                }
            }
            if (best < 0) { break; }
            taken[(std::size_t)best] = 1;
            idx[(std::size_t)s * K + k] = best;
            val[(std::size_t)s * K + k] = gate[(std::size_t)s * E + best];
        }
    }
}

static void runMicroGates()
{
    using RL::gpu::GpuAct;
    std::printf("\n==== 微内核闸门 ====\n");

    /* --- [M1] 单行 gemm_batch_acc：y = W·x（W 是 (M,K)，x 是 (1,K)） --- */
    {
        const int M = 5, K = 6;
        std::vector<float> wh((std::size_t)M * K), xh((std::size_t)K), yh((std::size_t)M, 0.0f);
        fillRandom(wh, 101u, -1.0f, 1.0f);
        fillRandom(xh, 102u, -1.0f, 1.0f);
        RL::gpu::GpuMatrix W;
        GpuAct X, Y;
        check(W.set(wh.data(), (std::size_t)M, (std::size_t)K), "gemm_batch_acc(1 行) 上传 W");
        X.resize(1, (std::size_t)K);
        Y.resize(1, (std::size_t)M);
        X.upload(xh.data());
        Y.zero();
        check(W.gemm_batch_acc(X, Y), "gemm_batch_acc(1 行) 调用");
        Y.download(yh.data());
        std::vector<float> ref((std::size_t)M, 0.0f);
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) { s += (double)wh[(std::size_t)m * K + k] * (double)xh[(std::size_t)k]; }
            ref[(std::size_t)m] = (float)s;
        }
        cmpVec("gemm_batch_acc(单行)", yh, ref, 1e-6f, 1e-6f);
    }

    /* --- [M2] softmax_rows_act（1 行 E 列）与行式 softmax 反向 --- */
    {
        const int E = 7;
        std::vector<float> xh((std::size_t)E);
        fillRandom(xh, 201u, -2.0f, 2.0f);
        GpuAct X, Y, V, D;
        X.resize(1, (std::size_t)E);
        Y.resize(1, (std::size_t)E);
        V.resize(1, (std::size_t)E);
        D.resize(1, (std::size_t)E);
        X.upload(xh.data());
        check(RL::gpu::softmax_rows_act(X, Y), "softmax_rows_act 调用");
        std::vector<float> yh((std::size_t)E), yref((std::size_t)E);
        Y.download(yh.data());
        double mx = xh[0];
        for (int i = 1; i < E; ++i) { mx = std::max(mx, (double)xh[(std::size_t)i]); }
        double sum = 0.0;
        for (int i = 0; i < E; ++i) { yref[(std::size_t)i] = (float)std::exp((double)xh[(std::size_t)i] - mx); sum += yref[(std::size_t)i]; }
        for (int i = 0; i < E; ++i) { yref[(std::size_t)i] = (float)(yref[(std::size_t)i] / sum); }
        cmpVec("softmax_rows_act(1×E)", yh, yref, 1e-6f, 1e-6f);
        /* 反向：out = y∘(v − <y,v>) */
        std::vector<float> vh((std::size_t)E), dh((std::size_t)E), dref((std::size_t)E);
        fillRandom(vh, 202u, -1.0f, 1.0f);
        V.upload(vh.data());
        check(RL::gpu::softmax_rows_bwd_act(Y, V, D), "softmax_rows_bwd_act 调用");
        D.download(dh.data());
        double dot = 0.0;
        for (int i = 0; i < E; ++i) { dot += (double)yref[(std::size_t)i] * (double)vh[(std::size_t)i]; }
        for (int i = 0; i < E; ++i) {
            dref[(std::size_t)i] = (float)((double)yref[(std::size_t)i] * ((double)vh[(std::size_t)i] - dot));
        }
        cmpVec("softmax_rows_bwd(1×E)", dh, dref, 1e-6f, 1e-6f);
    }

    /* --- [M3] top-k（route + 掩码 + one-hot 点积的组合实现） --- */
    {
        const int rows = 3, E = 6;
        std::vector<float> gh((std::size_t)rows * E);
        fillRandom(gh, 301u, 0.0f, 1.0f);   /* 门控概率 ∈ [0,1] */
        GpuAct G, idx, val;
        G.resize((std::size_t)rows, (std::size_t)E);
        G.upload(gh.data());
        RL::gpu::MoETopKScratch tk;
        check(tk.resize((std::size_t)rows, (std::size_t)E), "MoETopKScratch::resize");
        for (int K : {1, 2, 3, E}) {
            idx.resize((std::size_t)rows, (std::size_t)K);
            val.resize((std::size_t)rows, (std::size_t)K);
            idx.zero();
            val.zero();
            const bool callOk = RL::gpu::moe_topk_device(G, nullptr, (std::size_t)K, idx, val, tk);
            check(callOk, "moe_topk_device 调用");
            if (!callOk) { continue; }
            std::vector<float> ih((std::size_t)rows * K), vh((std::size_t)rows * K);
            idx.download(ih.data());
            val.download(vh.data());
            std::vector<int> ri;
            std::vector<float> rv;
            refTopK(gh, rows, E, K, nullptr, ri, rv);
            std::vector<float> rif((std::size_t)rows * K, 0.0f);
            for (std::size_t i = 0; i < rif.size(); ++i) { rif[i] = (float)ri[i]; }
            const std::string tag = "top-k 下标 k=" + std::to_string(K);
            cmpVec(tag.c_str(), ih, rif, 0.0f, 0.0f);
            const std::string tag2 = "top-k 门控值 k=" + std::to_string(K);
            cmpVec(tag2.c_str(), vh, rv, 1e-6f, 1e-6f);
        }
        /* 带 loss-free 偏置：选择用 g+b，但 val 仍是 g */
        std::vector<float> bias{0.0f, 0.5f, -0.2f, 0.0f, 0.1f, -0.5f};
        idx.resize((std::size_t)rows, 2);
        val.resize((std::size_t)rows, 2);
        idx.zero();
        val.zero();
        check(RL::gpu::moe_topk_device(G, bias.data(), 2, idx, val, tk), "moe_topk_device(带偏置) 调用");
        std::vector<float> ih((std::size_t)rows * 2), vh((std::size_t)rows * 2);
        idx.download(ih.data());
        val.download(vh.data());
        std::vector<int> ri;
        std::vector<float> rv;
        refTopK(gh, rows, E, 2, bias.data(), ri, rv);
        std::vector<float> rif((std::size_t)rows * 2, 0.0f);
        for (std::size_t i = 0; i < rif.size(); ++i) { rif[i] = (float)ri[i]; }
        cmpVec("top-k 下标(带偏置)", ih, rif, 0.0f, 0.0f);
        cmpVec("top-k 门控值(带偏置)", vh, rv, 1e-6f, 1e-6f);
    }

    /* --- [M4] row_dot / put_indexed（反向的 dGate 拼装要用） --- */
    {
        const int rows = 2, D = 5, E = 4;
        std::vector<float> ah((std::size_t)rows * D), bh((std::size_t)rows * D);
        fillRandom(ah, 401u, -1.0f, 1.0f);
        fillRandom(bh, 402u, -1.0f, 1.0f);
        GpuAct A, B, dot, dg, idxv, vals;
        A.resize((std::size_t)rows, (std::size_t)D);
        B.resize((std::size_t)rows, (std::size_t)D);
        dot.resize((std::size_t)rows, 1);
        dg.resize((std::size_t)rows, (std::size_t)E);
        idxv.resize((std::size_t)rows, 1);
        vals.resize((std::size_t)rows, 1);
        A.upload(ah.data());
        B.upload(bh.data());
        check(RL::gpu::row_dot(A, B, dot), "row_dot 调用");
        std::vector<float> dh((std::size_t)rows, 0.0f), dref((std::size_t)rows, 0.0f);
        dot.download(dh.data());
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) {
                s += (double)ah[(std::size_t)r * D + j] * (double)bh[(std::size_t)r * D + j];
            }
            dref[(std::size_t)r] = (float)s;
        }
        cmpVec("row_dot", dh, dref, 1e-6f, 1e-6f);
        /* put_indexed: OUT[r][idx[r]] = vals[r] */
        std::vector<float> iv{1.0f, 3.0f}, vv{7.0f, -2.0f};
        idxv.upload(iv.data());
        vals.upload(vv.data());
        dg.zero();
        check(RL::gpu::put_indexed(dg, idxv, vals, (std::size_t)E), "put_indexed 调用");
        std::vector<float> gh((std::size_t)rows * E, 0.0f), gref((std::size_t)rows * E, 0.0f);
        dg.download(gh.data());
        gref[(std::size_t)0 * E + 1] = 7.0f;
        gref[(std::size_t)1 * E + 3] = -2.0f;
        cmpVec("put_indexed", gh, gref, 0.0f, 0.0f);
    }

    /* --- [M5] 辅助负载损失的设备内核（moe_aux_grad，S=1 单行的口径） ---
       本层是把"批均值 pBar"和"f_i = 用量/总量"当成**一行**喂进去的（核内再除以 S=1），
       所以这一格必须单独验：dz_i = p_i·(dP_i − ⟨p,dP⟩)，dP_i = coef·E·f_i。 */
    {
        const int E = 4, D = 5;
        const float coef = 0.01f;
        std::vector<float> pv{0.2475f, 0.2365f, 0.2503f, 0.2657f};
        std::vector<float> fv{0.375f, 0.125f, 0.125f, 0.375f};
        std::vector<float> xb(D);
        fillRandom(xb, 501u, -1.0f, 1.0f);
        GpuAct P, CNT, X, IDX;
        P.resize(1, (std::size_t)E);
        /* ⚠ counts 必须是 **(E,1) 列向量**（核里按 CNT[e*CNTSTR] 读）；写成 (1,E) 时
           e≥1 读到行尾之外（驱动返回 0），结果退化成"只算第 0 个专家"。 */
        CNT.resize((std::size_t)E, 1);
        X.resize(1, (std::size_t)D);
        IDX.resize(1, 1);
        P.upload(pv.data());
        CNT.upload(fv.data());
        X.upload(xb.data());
        IDX.zero();
        RL::gpu::GpuMatrix WG;
        std::vector<float> wg((std::size_t)E * D, 0.0f);
        check(WG.set(wg.data(), (std::size_t)E, (std::size_t)D), "aux: 门控权重上传");
        WG.zero_grad();
        std::vector<float> dz((std::size_t)E, 0.0f);
        const bool callOk = RL::gpu::moe_aux_grad(WG, P, IDX, CNT, X, (std::size_t)E, coef,
                                                  dz.data());
        check(callOk, "moe_aux_grad 调用");
        std::vector<float> dref((std::size_t)E, 0.0f);
        double dot = 0.0;
        for (int i = 0; i < E; ++i) {
            dref[(std::size_t)i] = coef * (float)E * fv[(std::size_t)i];
            dot += (double)pv[(std::size_t)i] * (double)dref[(std::size_t)i];
        }
        for (int i = 0; i < E; ++i) {
            dref[(std::size_t)i] =
                (float)((double)pv[(std::size_t)i] * ((double)dref[(std::size_t)i] - dot));
        }
        cmpVec("moe_aux_grad dz(S=1)", dz, dref, 1e-7f, 1e-5f);
        /* 顺带验 dz⊗xBar 的累加（aux_outer_add） */
        std::vector<float> gw((std::size_t)E * D, 0.0f);
        check(WG.read_grad(gw.data()), "aux: 读回门控梯度");
        std::vector<float> gref((std::size_t)E * D, 0.0f);
        for (int i = 0; i < E; ++i) {
            for (int k = 0; k < D; ++k) {
                gref[(std::size_t)i * D + k] = dref[(std::size_t)i] * xb[(std::size_t)k];
            }
        }
        cmpVec("moe_aux_grad gWg=dz⊗xBar", gw, gref, 1e-7f, 1e-5f);
        /* 再验一组"可手算"的输入：p=[0.4,0.3,0.2,0.1]、f=[0.1,0.2,0.3,0.4]、coef=1
           ⇒ dP = 4f = [0.4,0.8,1.2,1.6]、⟨p,dP⟩ = 0.8、dz = [-0.16, 0, 0.08, 0.08]。
           ⚠ 这一格是"counts 必须传 (E,1) 列向量"的定位手段：传成 (1,E) 时 e≥1 会读到
           行尾之外（驱动返回 0），表现为"只算第 0 个专家"，本格会直接红。 */
        {
            std::vector<float> p2{0.4f, 0.3f, 0.2f, 0.1f};
            std::vector<float> f2{0.1f, 0.2f, 0.3f, 0.4f};
            P.upload(p2.data());
            CNT.upload(f2.data());
            std::vector<float> dz2((std::size_t)E, 0.0f);
            WG.zero_grad();
            check(RL::gpu::moe_aux_grad(WG, P, IDX, CNT, X, (std::size_t)E, 1.0f, dz2.data()),
                  "moe_aux_grad 调用(手算用例)");
            const std::vector<float> want{-0.16f, 0.0f, 0.08f, 0.08f};
            cmpVec("moe_aux_grad dz(手算)", dz2, want, 1e-7f, 1e-5f);
        }
    }
}

/* ============================================================
    整层对拍
   ============================================================ */

struct Cfg
{
    int D = 8;
    int E = 4;
    int K = 1;
    int hid = 6;
    /* B5：门控变体（序号与 layers::GateActivation / GateStructure 一致） */
    int gateAct = 0;      /* 0=Softmax 1=Logistic */
    int gateStruct = 0;   /* 0=Linear  1=Mlp     */
    int gateHid = 5;      /* MLP 门控的隐层宽 */
};

/* 按 cfg 建 CPU 参考层（门控变体在**任何 forward 之前**设好 —— 与 CPU 的契约一致） */
static std::unique_ptr<RL::layers::Moe> makeCpu(const Cfg &cfg, unsigned seed)
{
    std::unique_ptr<RL::layers::Moe> m(new RL::layers::Moe(
        cfg.D, cfg.E, cfg.K,
        [&cfg](int d) {
            return std::unique_ptr<RL::layers::iLayer>(
                new RL::layers::MlpExpert(d, cfg.hid, 31u));
        },
        seed));
    if (cfg.gateStruct == 1) { m->enableMlpGate(cfg.gateHid, 0x6D2u); }
    m->setGateActivation(cfg.gateAct == 1 ? RL::layers::GateActivation::Logistic
                                          : RL::layers::GateActivation::Softmax);
    return m;
}

/* 把 CPU 的参数按 DeviceMoe 的扁平顺序摊成指针表：
   [门控的 2 或 6 项]（= `layers::Moe::params()` 的**全部**内容 —— 它只登记门控参数，
   专家参数要经 `expert(e)->params()` 取），然后每个专家 6 项（= MlpExpert::params()）。 */
static void bindParams(const RL::layers::Moe &moe, std::vector<const float *> &tp)
{
    tp.clear();
    RL::layers::Moe &m = const_cast<RL::layers::Moe &>(moe);
    const std::vector<Tensor *> ps = m.params();
    for (Tensor *p : ps) { tp.push_back(p->data()); }
    for (int e = 0; e < moe.expertCount(); ++e) {
        const std::vector<Tensor *> ep = m.expert(e)->params();
        for (Tensor *p : ep) { tp.push_back(p->data()); }
    }
}

/* 门控参数项数（2=线性；6=MLP） */
static std::size_t gateItems(const Cfg &cfg) { return (cfg.gateStruct == 1) ? 6u : 2u; }

/* 扁平顺序里第 i 项的元素个数（门控 ng 项，之后每专家 6 项） */
static std::vector<std::size_t> flatGradSizes(const Cfg &cfg)
{
    const std::size_t D = (std::size_t)cfg.D, H = (std::size_t)cfg.hid, E = (std::size_t)cfg.E;
    const std::size_t G = (std::size_t)cfg.gateHid;
    std::vector<std::size_t> n;
    n.push_back(E * D);
    n.push_back(E);
    if (cfg.gateStruct == 1) {
        n.push_back(G * D);
        n.push_back(G);
        n.push_back(E * G);
        n.push_back(E);
    }
    for (int e = 0; e < cfg.E; ++e) {
        n.push_back(H * D);
        n.push_back(H);
        n.push_back(H * H);
        n.push_back(H);
        n.push_back(D * H);
        n.push_back(D);
    }
    return n;
}

/* 设备梯度的接收缓冲。⚠ **不能**直接指向 CPU 的梯度张量：downloadGrads 会写它，
   那样"参考值"就被覆盖了 —— 第一版就是这么把闸门写成自证的（两侧都是同一块内存）。 */
static void makeGradBuffers(const Cfg &cfg, std::vector<std::vector<float>> &buf,
                            std::vector<float *> &ptrs)
{
    const std::vector<std::size_t> n = flatGradSizes(cfg);
    buf.assign(n.size(), std::vector<float>());
    ptrs.assign(n.size(), nullptr);
    for (std::size_t i = 0; i < n.size(); ++i) {
        buf[i].assign(n[i], 0.0f);
        ptrs[i] = buf[i].data();
    }
}

static void runParity(const Cfg &cfg)
{
    std::printf("\n==== 整层对拍 D=%d E=%d topK=%d hidden=%d 门控=%s/%s%s ====\n", cfg.D, cfg.E,
                cfg.K, cfg.hid, cfg.gateAct == 1 ? "Logistic" : "Softmax",
                cfg.gateStruct == 1 ? "Mlp" : "Linear",
                cfg.gateStruct == 1 ? ("(" + std::to_string(cfg.gateHid) + ")").c_str() : "");
    std::unique_ptr<RL::layers::Moe> cpuOwn = makeCpu(cfg, 777u);
    RL::layers::Moe &cpu = *cpuOwn;
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    std::printf("  参数项 %zu（期望 %zu）paramCount=%lld\n", tp.size(),
                gateItems(cfg) + (std::size_t)(6 * cfg.E), (long long)cpu.paramCount());
    check((int)tp.size() == (int)(gateItems(cfg) + 6 * (std::size_t)cfg.E),
          "扁平指针表长度 = 门控项 + 6·E");

    std::vector<float> xh((std::size_t)cfg.D), dyh((std::size_t)cfg.D);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);

    Tensor x(Shape{cfg.D});
    Tensor dy(Shape{cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * xh.size());
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * dyh.size());

    cpu.zeroGrad();
    Tensor yCpu = cpu.forward(x);
    std::vector<float> yRef;
    copyTensor(yCpu, yRef);
    Tensor dxCpu = cpu.backward(dy);
    std::vector<float> dxRef;
    copyTensor(dxCpu, dxRef);

    RL::gpu::DeviceMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceMoe::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.experts = (std::size_t)cfg.E;
    spec.topK = (std::size_t)cfg.K;
    spec.expertHidden = (std::size_t)cfg.hid;
    spec.gateActivation = cfg.gateAct;
    spec.gateStructure = cfg.gateStruct;
    spec.gateHidden = (std::size_t)cfg.gateHid;
    check(dev.build(spec), "DeviceMoe::build");
    if (!dev.built()) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return;
    }
    check(dev.gateActivation() == cfg.gateAct && dev.gateStructure() == cfg.gateStruct,
          "设备侧门控变体与 Spec 一致");
    RL::gpu::DeviceMoe::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    check(dev.setParams(hp), "DeviceMoe::setParams");
    check(dev.paramCount() == (std::size_t)cpu.paramCount(),
          "paramCount 与 CPU 一致（分项自检）");

    std::vector<float> yDev((std::size_t)cfg.D, 0.0f);
    if (!dev.forward(xh.data(), yDev.data())) {
        std::printf("  forward 失败: %s\n", dev.last_error());
        check(false, "DeviceMoe::forward");
        return;
    }
    check(true, "DeviceMoe::forward");
    cmpVec("forward out", yDev, yRef, 1e-5f, 1e-4f);

    /* 路由自检：设备的 top-k **集合**必须与 CPU 完全一致（否则后面全都无从比）。
       ⚠ topK < E 时两边连**顺序**也一致（都按门控降序）；topK >= E 时 CPU 按下标升序
       遍历全部专家、设备仍按门控降序 —— 集合相同、累加顺序不同（Σ gate_i·expert_i
       的浮点顺序差异在 1e-7 量级），所以那一档只比集合。 */
    {
        std::vector<float> di((std::size_t)cfg.K, -1.0f), dv((std::size_t)cfg.K, 0.0f);
        dev.downloadSelected(di.data(), dv.data());
        const std::vector<int> &cs = cpu.selected();
        std::vector<int> dv2((std::size_t)cfg.K, -1);
        for (int k = 0; k < cfg.K; ++k) { dv2[(std::size_t)k] = (int)di[(std::size_t)k]; }
        std::vector<int> a = dv2, b(cs.begin(), cs.begin() + cfg.K);
        const bool ordered = (cfg.K < cfg.E);
        if (!ordered) {
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
        }
        std::printf("  选择: 设备=[");
        for (int k = 0; k < cfg.K; ++k) { std::printf("%d ", dv2[(std::size_t)k]); }
        std::printf("] CPU=[");
        for (int k = 0; k < cfg.K; ++k) { std::printf("%d ", cs[(std::size_t)k]); }
        std::printf("] %s\n", ordered ? "(逐一相同)" : "(按集合比：topK>=E 时顺序不同)");
        check(a == b, ordered ? "top-k 选择与 CPU 逐一相同" : "top-k 集合与 CPU 相同");
        std::vector<float> gateDev((std::size_t)cfg.E, 0.0f);
        dev.downloadGate(gateDev.data());
        std::vector<float> gateRef;
        copyTensor(cpu.gateCache(), gateRef);
        cmpVec("gate 概率", gateDev, gateRef, 1e-6f, 1e-5f);
    }

    std::vector<float> dxDev((std::size_t)cfg.D, 0.0f);
    if (!dev.backward(dyh.data(), dxDev.data())) {
        std::printf("  backward 失败: %s\n", dev.last_error());
        check(false, "DeviceMoe::backward");
        return;
    }
    check(true, "DeviceMoe::backward");
    cmpVec("backward dX", dxDev, dxRef, 1e-5f, 1e-4f);

    /* 梯度：设备覆盖写 ↔ CPU 的 grads()（CPU 在 backward 前已 zeroGrad）。
       ⚠ 接收缓冲必须是**独立**的主机数组（见 makeGradBuffers 的注释）。 */
    std::vector<std::vector<float>> dgBuf;
    std::vector<float *> dgPtr;
    makeGradBuffers(cfg, dgBuf, dgPtr);
    RL::gpu::DeviceMoe::HostGrads hg;
    hg.tensors = dgPtr.data();
    hg.count = dgPtr.size();
    check(dev.downloadGrads(hg), "DeviceMoe::downloadGrads");

    const float ga = 1e-6f, gr = 2e-4f;
    {
        const char *gnm6[6] = {"Wg", "bg", "Wg1", "bg1", "Wg2", "bg2"};
        const std::size_t ng = gateItems(cfg);
        for (std::size_t i = 0; i < ng; ++i) {
            std::vector<float> gRef;
            copyTensor(*cpu.grads()[i], gRef);
            const std::string tag = std::string("grad ") + gnm6[i];
            cmpVec(tag.c_str(), dgBuf[i], gRef, ga, gr);
        }
        for (int e = 0; e < cfg.E; ++e) {
            const std::vector<Tensor *> &eg = cpu.expert(e)->grads();
            const std::size_t base = ng + 6 * (std::size_t)e;
            const char *nm[6] = {"L1.W", "L1.b", "L2.W", "L2.b", "L3.W", "L3.b"};
            for (int t = 0; t < 6; ++t) {
                std::vector<float> r;
                copyTensor(*eg[(std::size_t)t], r);
                const std::string tag = "grad E" + std::to_string(e) + "." + nm[t];
                cmpVec(tag.c_str(), dgBuf[base + (std::size_t)t], r, ga, gr);
            }
        }
    }

    /* [D] 独立仲裁：中心差分（沿 x）对拍设备 dX。L = Σ out·dY。 */
    {
        auto lossAt = [&](const std::vector<float> &xi, std::vector<float> &outBuf) {
            dev.forward(xi.data(), outBuf.data());
            double acc = 0.0;
            for (std::size_t i = 0; i < outBuf.size(); ++i) { acc += (double)outBuf[i] * (double)dyh[i]; }
            return acc;
        };
        std::vector<float> outBuf((std::size_t)cfg.D, 0.0f);
        const float hstep = 1e-3f;
        double worst = 0.0;
        std::size_t wi = 0;
        float wdev = 0.0f, wfd = 0.0f;
        for (int j = 0; j < cfg.D; ++j) {
            std::vector<float> xi = xh;
            xi[(std::size_t)j] = xh[(std::size_t)j] + hstep;
            const double lp = lossAt(xi, outBuf);
            xi[(std::size_t)j] = xh[(std::size_t)j] - hstep;
            const double lm = lossAt(xi, outBuf);
            const double fd = (lp - lm) / (2.0 * (double)hstep);
            const double crit = 2e-4 + 2e-2 * std::fabs((double)dxDev[(std::size_t)j]);
            const double r = std::fabs(fd - (double)dxDev[(std::size_t)j]) / crit;
            if (r > worst) {
                worst = r;
                wi = (std::size_t)j;
                wdev = dxDev[(std::size_t)j];
                wfd = (float)fd;
            }
        }
        const bool ok = worst <= 1.0;
        std::printf("  [%s] %-20s worst@%zu: 设备=%.9g 中心差分=%.9g 比值=%.2f\n",
                    ok ? " OK " : "FAIL", "dX vs 中心差分", wi, (double)wdev, (double)wfd, worst);
        if (ok) { ++g_pass; } else { ++g_fail; }
        /* 把输入恢复原样，后续闸门仍用同一个 x */
        dev.forward(xh.data(), yDev.data());
        dev.backward(dyh.data(), dxDev.data());
    }
}

/* ============================================================
    [B] loss-free 偏置：只改选择、不改输出（与 CPU 逐一比对）
   ============================================================ */
static void runLossFreeBias(const Cfg &cfg)
{
    std::printf("\n==== loss-free 偏置 D=%d E=%d topK=%d 门控=%s/%s ====\n", cfg.D, cfg.E, cfg.K,
                cfg.gateAct == 1 ? "Logistic" : "Softmax",
                cfg.gateStruct == 1 ? "Mlp" : "Linear");
    std::unique_ptr<RL::layers::Moe> cpuOwn = makeCpu(cfg, 4242u);
    RL::layers::Moe &cpu = *cpuOwn;
    cpu.setLossFreeBias(true, 0.5f);
    std::vector<const float *> tp;
    bindParams(cpu, tp);

    RL::gpu::DeviceMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceMoe::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.experts = (std::size_t)cfg.E;
    spec.topK = (std::size_t)cfg.K;
    spec.expertHidden = (std::size_t)cfg.hid;
    spec.gateActivation = cfg.gateAct;
    spec.gateStructure = cfg.gateStruct;
    spec.gateHidden = (std::size_t)cfg.gateHid;
    if (!dev.build(spec)) {
        std::printf("  build 失败: %s\n", dev.last_error());
        check(false, "DeviceMoe::build");
        return;
    }
    RL::gpu::DeviceMoe::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    check(dev.setParams(hp), "setParams");
    check(dev.setLossFreeBias(true, 0.5f), "setLossFreeBias");

    /* 造一个明显偏斜的批：让同一批样本反复选中同一个专家 */
    std::vector<std::vector<float>> batch;
    for (int b = 0; b < 5; ++b) {
        std::vector<float> xb((std::size_t)cfg.D);
        fillRandom(xb, 5000u + (unsigned)b, -1.0f, 1.0f);
        batch.push_back(xb);
    }
    for (int b = 0; b < 5; ++b) {
        Tensor xb(Shape{cfg.D});
        std::memcpy(xb.flat(), batch[(std::size_t)b].data(), sizeof(float) * (std::size_t)cfg.D);
        (void)cpu.forward(xb);
        std::vector<float> dummy((std::size_t)cfg.D, 0.0f);
        (void)dev.forward(batch[(std::size_t)b].data(), dummy.data());
    }
    cpu.updateLossFreeBias();
    dev.updateLossFreeBias();
    std::vector<float> biasRef;
    cpu.lossFreeBiasSnapshot(biasRef);
    cmpVec("loss-free 偏置", dev.lossFreeBias(), biasRef, 1e-7f, 1e-6f);

    /* 偏置更新后：选择必须与 CPU 相同（b 只进比较），输出也必须相同（b 不进加权） */
    for (int b = 0; b < 5; ++b) {
        Tensor xb(Shape{cfg.D});
        std::memcpy(xb.flat(), batch[(std::size_t)b].data(), sizeof(float) * (std::size_t)cfg.D);
        std::vector<float> yRef;
        copyTensor(cpu.forward(xb), yRef);
        const std::vector<int> &cs = cpu.selected();
        std::vector<float> yDev((std::size_t)cfg.D, 0.0f);
        if (!dev.forward(batch[(std::size_t)b].data(), yDev.data())) {
            check(false, "带偏置的 forward");
            return;
        }
        std::vector<float> di((std::size_t)cfg.K, -1.0f), dv((std::size_t)cfg.K, 0.0f);
        dev.downloadSelected(di.data(), dv.data());
        bool same = true;
        for (int k = 0; k < cfg.K; ++k) {
            if ((int)di[(std::size_t)k] != cs[(std::size_t)k]) { same = false; }
        }
        const std::string tag = "偏置后选择 b=" + std::to_string(b);
        check(same, tag.c_str());
        const std::string tag2 = "偏置后 forward b=" + std::to_string(b);
        cmpVec(tag2.c_str(), yDev, yRef, 1e-5f, 1e-4f);
    }
}

/* ============================================================
    [A] aux 负载损失：只进门控梯度
   ============================================================ */
static void runAuxGrad(const Cfg &cfg, float coef)
{
    std::printf("\n==== aux 负载损失 D=%d E=%d topK=%d coef=%.3g 门控=%s/%s ====\n", cfg.D, cfg.E,
                cfg.K, (double)coef, cfg.gateAct == 1 ? "Logistic" : "Softmax",
                cfg.gateStruct == 1 ? "Mlp" : "Linear");
    std::unique_ptr<RL::layers::Moe> cpuOwn = makeCpu(cfg, 909u);
    RL::layers::Moe &cpu = *cpuOwn;
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceMoe::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.experts = (std::size_t)cfg.E;
    spec.topK = (std::size_t)cfg.K;
    spec.expertHidden = (std::size_t)cfg.hid;
    spec.gateActivation = cfg.gateAct;
    spec.gateStructure = cfg.gateStruct;
    spec.gateHidden = (std::size_t)cfg.gateHid;
    if (!dev.build(spec)) {
        check(false, "DeviceMoe::build");
        return;
    }
    RL::gpu::DeviceMoe::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    check(dev.setParams(hp), "setParams");

    /* 一批 4 个样本：双方都只 forward（统计量按 CPU 口径累加） */
    std::vector<std::vector<float>> batch;
    for (int b = 0; b < 4; ++b) {
        std::vector<float> xb((std::size_t)cfg.D);
        fillRandom(xb, 7000u + (unsigned)b, -1.0f, 1.0f);
        batch.push_back(xb);
    }
    for (int b = 0; b < 4; ++b) {
        Tensor xb(Shape{cfg.D});
        std::memcpy(xb.flat(), batch[(std::size_t)b].data(), sizeof(float) * (std::size_t)cfg.D);
        (void)cpu.forward(xb);
        std::vector<float> dummy((std::size_t)cfg.D, 0.0f);
        (void)dev.forward(batch[(std::size_t)b].data(), dummy.data());
    }

    /* 先各做一次 backward（覆盖语义）→ 再注入 aux（累加语义） */
    std::vector<float> dyb((std::size_t)cfg.D);
    fillRandom(dyb, 4321u, -0.5f, 0.5f);
    cpu.zeroGrad();
    Tensor dy(Shape{cfg.D});
    std::memcpy(dy.flat(), dyb.data(), sizeof(float) * dyb.size());
    (void)cpu.backward(dy);
    std::vector<float> dxDev((std::size_t)cfg.D, 0.0f);
    if (!dev.backward(dyb.data(), dxDev.data())) {
        check(false, "DeviceMoe::backward");
        return;
    }
    /* aux 之前的梯度快照（aux 之后专家梯度必须**逐位**不变） */
    std::vector<std::vector<float>> dgBuf;
    std::vector<float *> dgPtr;
    makeGradBuffers(cfg, dgBuf, dgPtr);
    auto snapG = [&](std::vector<std::vector<float>> &out) {
        RL::gpu::DeviceMoe::HostGrads hg;
        hg.tensors = dgPtr.data();
        hg.count = dgPtr.size();
        dev.downloadGrads(hg);
        out = dgBuf;
    };
    std::vector<std::vector<float>> before, after;
    snapG(before);
    /* aux 之前的一格：把"backward 部分"与"aux 部分"分开的两个独立结论 */
    const std::size_t ng = gateItems(cfg);
    std::vector<std::vector<float>> gGateBefore(ng);
    {
        for (std::size_t i = 0; i < ng; ++i) {
            copyTensor(*cpu.grads()[i], gGateBefore[i]);
            const char *gnm6[6] = {"Wg", "bg", "Wg1", "bg1", "Wg2", "bg2"};
            const std::string tag = std::string("[aux 前] grad ") + gnm6[i];
            cmpVec(tag.c_str(), before[i], gGateBefore[i], 1e-6f, 2e-4f);
        }
    }

    cpu.addAuxGradient(coef);
    if (!dev.addAuxGradient(coef)) {
        std::printf("  addAuxGradient 失败: %s\n", dev.last_error());
        check(false, "DeviceMoe::addAuxGradient");
        return;
    }
    check(true, "DeviceMoe::addAuxGradient");
    snapG(after);

    const float ga = 1e-6f, gr = 2e-4f;
    {
        const char *gnm6[6] = {"Wg", "bg", "Wg1", "bg1", "Wg2", "bg2"};
        for (std::size_t i = 0; i < ng; ++i) {
            std::vector<float> gRef;
            copyTensor(*cpu.grads()[i], gRef);
            const std::string tag = std::string("aux 后 grad ") + gnm6[i];
            cmpVec(tag.c_str(), after[i], gRef, ga, gr);
            /* [调试] 把"aux 带来的增量"单独打出来（设备 vs CPU） */
            std::printf("  [读数] aux 增量 %s: 设备=[", gnm6[i]);
            for (std::size_t k = 0; k < after[i].size(); ++k) {
                std::printf("%.6g ", (double)(after[i][k] - before[i][k]));
            }
            std::printf("] CPU=[");
            for (std::size_t k = 0; k < gRef.size(); ++k) {
                std::printf("%.6g ", (double)(gRef[k] - gGateBefore[i][k]));
            }
            std::printf("]\n");
        }
        /* aux 只动门控：专家梯度必须与注入前**逐位**相同 */
        cmpVec("aux 不改专家梯度(E0.L1.W)", after[ng], before[ng], 0.0f, 0.0f);
    }
}

/* ============================================================
    [T] 同一轮计时（规则 3：只报同轮比值，绝对读数一起给出）
   ============================================================ */
static void runTiming(const Cfg &cfg, int iters)
{
    std::printf("\n==== 计时 D=%d E=%d topK=%d hidden=%d 门控=%s/%s (iters=%d) ====\n", cfg.D, cfg.E,
                cfg.K, cfg.hid, cfg.gateAct == 1 ? "Logistic" : "Softmax",
                cfg.gateStruct == 1 ? "Mlp" : "Linear", iters);
    std::unique_ptr<RL::layers::Moe> cpuOwn = makeCpu(cfg, 777u);
    RL::layers::Moe &cpu = *cpuOwn;
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceMoe::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.experts = (std::size_t)cfg.E;
    spec.topK = (std::size_t)cfg.K;
    spec.expertHidden = (std::size_t)cfg.hid;
    spec.gateActivation = cfg.gateAct;
    spec.gateStructure = cfg.gateStruct;
    spec.gateHidden = (std::size_t)cfg.gateHid;
    if (!dev.build(spec)) {
        check(false, "DeviceMoe::build");
        return;
    }
    RL::gpu::DeviceMoe::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    if (!dev.setParams(hp)) {
        check(false, "setParams");
        return;
    }
    std::vector<float> xh((std::size_t)cfg.D), dyh((std::size_t)cfg.D);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.D});
    Tensor dy(Shape{cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * xh.size());
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * dyh.size());
    std::vector<float> yDev((std::size_t)cfg.D), dxDev((std::size_t)cfg.D);
    for (int i = 0; i < 3; ++i) {
        (void)cpu.forward(x);
        (void)cpu.backward(dy);
        (void)dev.forward(xh.data(), yDev.data());
        (void)dev.backward(dyh.data(), dxDev.data());
    }
    using Clock = std::chrono::steady_clock;
    double tCpuF = 1e9, tCpuB = 1e9, tDevF = 1e9, tDevB = 1e9;
    for (int it = 0; it < iters; ++it) {
        const auto t0 = Clock::now();
        Tensor y = cpu.forward(x);
        const auto t1 = Clock::now();
        Tensor dx = cpu.backward(dy);
        const auto t2 = Clock::now();
        (void)dev.forward(xh.data(), yDev.data());
        const auto t3 = Clock::now();
        (void)dev.backward(dyh.data(), dxDev.data());
        const auto t4 = Clock::now();
        tCpuF = std::min(tCpuF, std::chrono::duration<double, std::micro>(t1 - t0).count());
        tCpuB = std::min(tCpuB, std::chrono::duration<double, std::micro>(t2 - t1).count());
        tDevF = std::min(tDevF, std::chrono::duration<double, std::micro>(t3 - t2).count());
        tDevB = std::min(tDevB, std::chrono::duration<double, std::micro>(t4 - t3).count());
        (void)y;
        (void)dx;
    }
    std::printf("  前向: CPU %8.1f us | 设备 %8.1f us | 设备/CPU = %.2fx\n", tCpuF, tDevF,
                tDevF / tCpuF);
    std::printf("  反向: CPU %8.1f us | 设备 %8.1f us | 设备/CPU = %.2fx\n", tCpuB, tDevB,
                tDevB / tCpuB);
    std::printf("  （设备读数**含** upload/download；层本身是单样本，单次内核启动 ~10–19 us，"
                "所以小形状下设备必然更慢 —— 这是如实读数，不是闸门）\n");
}

/* ============================================================
    [E] 响亮失败：非法门控配置必须在 build 时就拒绝（不能静默退化成 softmax）
   ============================================================ */
static void runBadSpec()
{
    std::printf("\n==== 非法门控配置（必须响亮失败） ====\n");
    RL::gpu::DeviceMoe dev;
    RL::gpu::DeviceMoe::Spec s;
    s.dim = 8;
    s.experts = 4;
    s.topK = 1;
    s.expertHidden = 6;
    s.gateStructure = 1;   /* Mlp 但 gateHidden = 0 */
    check(!dev.build(s), "Mlp 门控缺 gateHidden ⇒ build 返回 false");
    std::printf("  读数: last_error() = \"%s\"\n", dev.last_error());
    s.gateHidden = 5;
    s.gateActivation = 2;  /* 未定义序号 */
    check(!dev.build(s), "gateActivation=2 ⇒ build 返回 false");
    std::printf("  读数: last_error() = \"%s\"\n", dev.last_error());
    s.gateActivation = 1;
    s.gateStructure = 3;
    check(!dev.build(s), "gateStructure=3 ⇒ build 返回 false");
    std::printf("  读数: last_error() = \"%s\"\n", dev.last_error());
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== rlcore GPU MoE 直通闸门（B1 + B5 门控变体） ==\n");
    if (!RL::gpu::probe().available) {
        std::printf("[SKIP] 设备不可用: %s\n",
                    RL::gpu::probe().error ? RL::gpu::probe().error : "?");
        return 0;
    }
    try {
        runMicroGates();
        runBadSpec();
        Cfg c1;
        c1.K = 1;
        runParity(c1);
        Cfg c2;
        c2.K = 2;
        runParity(c2);
        Cfg c3;
        c3.K = c3.E;   /* topK = E ⇒ 稠密（与 CPU 的 clamp/全算口径对拍） */
        runParity(c3);
        Cfg c4;
        c4.K = 2;
        runLossFreeBias(c4);
        runAuxGrad(c4, 0.01f);
        runTiming(c1, 30);
        Cfg big;
        big.D = 32;
        big.E = 8;
        big.K = 2;
        big.hid = 48;
        runParity(big);
        runTiming(big, 10);
        /* ---- B5：门控变体的四格（logistic 线性 / softmax MLP / logistic MLP + aux）---- */
        Cfg g1;
        g1.K = 2;
        g1.gateAct = 1;                 /* Logistic + Linear */
        runParity(g1);
        runAuxGrad(g1, 0.01f);
        Cfg g2;
        g2.K = 2;
        g2.gateStruct = 1;              /* Softmax + Mlp */
        runParity(g2);
        Cfg g3;
        g3.K = 2;
        g3.gateAct = 1;
        g3.gateStruct = 1;              /* Logistic + Mlp */
        runParity(g3);
        runAuxGrad(g3, 0.01f);
        runTiming(g2, 20);
    } catch (const std::exception &e) {
        std::printf("[异常] %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n==== 汇总: 通过 %d / 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
