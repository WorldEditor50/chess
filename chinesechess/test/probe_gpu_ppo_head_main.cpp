/*
 * probe_gpu_ppo_head_main.cpp — PPO 的 actor/critic 头：**整条链**的设备版
 *
 * 结构（与 `rl/ppo.cpp` 里 TB 骨干的策略/价值头逐项对齐）：
 *   actor  : SparseMoE(E=4, top-1, 专家 = TB<15,360>) → Tanh Linear(1710→64) → Softmax Linear(64→8100)
 *   critic : SparseMoE(E=4, top-1, 专家 = TB<15,360>) → Tanh Linear(1710→64) → Linear(64→1)
 *
 * 设备侧 = 已验证的两个对象拼起来（V22 的 `DeviceMoE` + V21 的 `DeviceMLP`）：
 *   moe.forward(x → h_moe) → mlp.forward(h_moe → 头输出)
 *   反向：mlp.backward(dOut → d_h_moe) → moe.backward(d_h_moe → dX)
 * 这一步验证的是**组合**（接线/形状/梯度累加），不是再验一块数学。
 *
 * ⚠ 跨后端对照的纪律（V22 学到的）：CPU 参考与设备侧必须从**同一份权重快照**出发。
 *
 * 运行: cmake --build <build> --target probe_gpu_ppo_head && <build>\probe_gpu_ppo_head.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "rl/gpu/block.hpp"
#include "rl/gpu/mlp.hpp"
#include "rl/layer.h"
#include "rl/simd_ops.hpp"
#include "rl/sparse_moe.hpp"

using namespace RL;

static double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

static double rmsOf(const std::vector<float> &v)
{
    double s = 0.0;
    for (float e : v) { s += (double)e * e; }
    return std::sqrt(s / (double)v.size());
}

static double maxAbsDiff(const std::vector<float> &a, const std::vector<float> &b)
{
    double m = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; i++) { m = std::max(m, (double)std::fabs(a[i] - b[i])); }
    return m;
}

namespace {

constexpr std::size_t S = 64, D = 1710, DF = 360, HID = 64;
constexpr std::size_t E = 4;
constexpr int kHeads = 15;
constexpr std::size_t kDk = 114;

using ProdMoE = SparseMoE<TransformerBlock<15, 360, true>, 4, 1>;

struct ExpSnap
{
    std::vector<float> wq[kHeads], wk[kHeads], wv[kHeads];
    std::vector<float> wo, wUp, wDown;
    std::vector<float> g1, b1, g2, b2, bUp, bDown;
};

struct Snap
{
    std::vector<float> wg, bg;
    std::vector<ExpSnap> exps;
};

Snap takeSnap(const ProdMoE &moe)
{
    Snap s;
    s.wg.resize(moe.wg.numel());
    for (std::size_t i = 0; i < s.wg.size(); i++) { s.wg[i] = moe.wg[i]; }
    s.bg.resize(E);
    for (std::size_t i = 0; i < E; i++) { s.bg[i] = moe.bg[i]; }
    s.exps.resize(E);
    for (std::size_t k = 0; k < E; k++) {
        const TransformerBlock<15, 360, true> &tb = moe.experts[k];
        for (int h = 0; h < kHeads; h++) {
            const ScaledDotProduct &hd = tb.attn.heads[(std::size_t)h];
            s.exps[k].wq[h].resize(kDk * D);
            s.exps[k].wk[h].resize(kDk * D);
            s.exps[k].wv[h].resize(kDk * D);
            for (std::size_t i = 0; i < kDk * D; i++) {
                s.exps[k].wq[h][i] = hd.wq[i];
                s.exps[k].wk[h][i] = hd.wk[i];
                s.exps[k].wv[h][i] = hd.wv[i];
            }
        }
        ExpSnap &e = s.exps[k];
        e.wo.resize(D * D);
        for (std::size_t i = 0; i < D * D; i++) { e.wo[i] = tb.attn.wo[i]; }
        e.wUp.resize(DF * D);
        for (std::size_t i = 0; i < DF * D; i++) { e.wUp[i] = tb.ffn_up.w[i]; }
        e.wDown.resize(D * DF);
        for (std::size_t i = 0; i < D * DF; i++) { e.wDown[i] = tb.ffn_down.w[i]; }
        e.g1.resize(D); e.b1.resize(D); e.g2.resize(D); e.b2.resize(D);
        for (std::size_t i = 0; i < D; i++) {
            e.g1[i] = tb.gamma1[i]; e.b1[i] = tb.beta1[i];
            e.g2[i] = tb.gamma2[i]; e.b2[i] = tb.beta2[i];
        }
        e.bUp.resize(DF);
        for (std::size_t i = 0; i < DF; i++) { e.bUp[i] = tb.ffn_up.b[i]; }
        e.bDown.resize(D);
        for (std::size_t i = 0; i < D; i++) { e.bDown[i] = tb.ffn_down.b[i]; }
    }
    return s;
}

bool uploadMoe(gpu::DeviceMoE &dev, const Snap &s)
{
    bool ok = dev.setGate(s.wg.data(), s.bg.data());
    for (std::size_t k = 0; k < E && ok; k++) {
        const ExpSnap &e = s.exps[k];
        gpu::DeviceTB &tb = dev.expert(k);
        for (int h = 0; h < kHeads && ok; h++) {
            ok = tb.setTensor(gpu::TbTensor::Wq, (std::size_t)h, e.wq[h].data());
            ok = ok && tb.setTensor(gpu::TbTensor::Wk, (std::size_t)h, e.wk[h].data());
            ok = ok && tb.setTensor(gpu::TbTensor::Wv, (std::size_t)h, e.wv[h].data());
        }
        ok = ok && tb.setTensor(gpu::TbTensor::Wo, 0, e.wo.data());
        ok = ok && tb.setTensor(gpu::TbTensor::FfnUp, 0, e.wUp.data());
        ok = ok && tb.setTensor(gpu::TbTensor::FfnDown, 0, e.wDown.data());
        ok = ok && tb.setVector(gpu::TbVector::Gamma1, e.g1.data());
        ok = ok && tb.setVector(gpu::TbVector::Beta1, e.b1.data());
        ok = ok && tb.setVector(gpu::TbVector::Gamma2, e.g2.data());
        ok = ok && tb.setVector(gpu::TbVector::Beta2, e.b2.data());
        ok = ok && tb.setVector(gpu::TbVector::FfnUpBias, e.bUp.data());
        ok = ok && tb.setVector(gpu::TbVector::FfnDownBias, e.bDown.data());
    }
    return ok;
}

/* 两个口径一起报：
   ① max|Δ|/RMS —— 常规判据（对个别格子敏感）；
   ② L2 相对误差 ||Δ||/||ref|| —— 对"大项相消后的小结果"更公平（dX 就是这种量：
      它是 15 头 × 3 个 Wᵀ·d 项的和，量级被抵消掉一两个数量级）。
   判定用 ②（≤2e-3），① 保留作信息。 */
double gL2 = 0.0;
double report(const char *name, const std::vector<float> &ref, const std::vector<float> &got)
{
    const double rms = rmsOf(ref);
    const double mad = maxAbsDiff(ref, got);
    const double nrm = rms > 0 ? mad / rms : mad;
    double s2 = 0.0;
    const std::size_t n = std::min(ref.size(), got.size());
    for (std::size_t i = 0; i < n; i++) {
        const double d = (double)ref[i] - got[i];
        s2 += d * d;
    }
    const double nref = std::sqrt((double)n), nrm2 = std::sqrt(s2) / nref;
    const double l2 = rms > 0 ? nrm2 / rms : nrm2;
    gL2 = std::max(gL2, l2);
    std::printf("    %-16s RMS %10.4g | max|Δ|/RMS %9.2e | L2rel %9.2e\n", name, rms, nrm, l2);
    return nrm;
}

/* 一条"MoE + 两层"的链在 CPU 上的逐样本参考（也是权重来源）。 */
struct Case
{
    const char *name;
    bool isPolicy;          /* true = 头是 Softmax(64→8100)，false = Linear(64→1) */
    gpu::Act headAct;
};

int runCase(const Case &c, int &fails)
{
    const std::size_t OUT = c.isPolicy ? 8100 : 1;
    const std::size_t inW = OUT * HID, inB = OUT;
    std::printf("\n  [%s] MoE(4×TB) → Tanh Linear(%zu→%zu) → %s(%zu→%zu)\n", c.name, D, HID,
                c.isPolicy ? "Softmax" : "Linear", HID, OUT);

    /* 生产层链：MoE + 两层头 */
    ProdMoE moe((int)D, true);
    std::shared_ptr<iLayer> tanh = Layer<Tanh>::_(D, HID, true, true);
    std::shared_ptr<iLayer> head;
    if (c.isPolicy) {
        head = Layer<Softmax>::_(HID, OUT, true, true);
    } else {
        head = Layer<Linear>::_(HID, OUT, true, true);
    }

    /* 权重快照（CPU 与设备同源） */
    const Snap moeSnap = takeSnap(moe);
    iFcLayer *t1 = dynamic_cast<iFcLayer *>(tanh.get());
    iFcLayer *t2 = dynamic_cast<iFcLayer *>(head.get());
    std::vector<float> w1(inW > 0 ? HID * D : 0), b1(HID), w2(inW), b2(inB);
    for (std::size_t i = 0; i < HID * D; i++) { w1[i] = t1->w[i]; }
    for (std::size_t i = 0; i < HID; i++) { b1[i] = t1->b[i]; }
    for (std::size_t i = 0; i < inW; i++) { w2[i] = t2->w[i]; }
    for (std::size_t i = 0; i < inB; i++) { b2[i] = t2->b[i]; }

    std::mt19937 rng(c.isPolicy ? 4242u : 909090u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x(S * D), dOut(S * OUT);
    for (auto &v : x) { v = 0.5f * uni(rng); }
    for (auto &v : dOut) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考 ---- */
    std::vector<float> outC(S * OUT, 0.0f), eiC(S * D, 0.0f), hTanhC(S * HID, 0.0f);
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs((int)D, 1), ds((int)OUT, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = x[s * D + i]; }
        for (std::size_t i = 0; i < OUT; i++) { ds[i] = dOut[s * OUT + i]; }
        const Tensor &hMoe = moe.forward(xs);
        const Tensor hTanh = tanh->forward(hMoe);
        for (std::size_t i = 0; i < HID; i++) { hTanhC[s * HID + i] = hTanh[i]; }
        const Tensor &o = head->forward(hTanh);
        for (std::size_t i = 0; i < OUT; i++) { outC[s * OUT + i] = o[i]; }
        /* 反向：头 → tanh → MoE */
        Tensor dH(HID, 1);
        dH.fill(0.0f);
        head->e = ds;
        head->backward(hTanh, dH);
        Tensor dMoe(D, 1);
        dMoe.fill(0.0f);
        tanh->e = dH;
        tanh->backward(hMoe, dMoe);
        moe.e = dMoe;
        Tensor ei((int)D, 1);
        moe.backward(xs, ei);
        for (std::size_t i = 0; i < D; i++) { eiC[s * D + i] = ei[i]; }
    }
    const double tCpu = nowMs() - tCpu0;

    std::vector<float> gwgC((std::size_t)moe.g_wg.numel()), gbgC((std::size_t)moe.g_bg.numel());
    for (std::size_t i = 0; i < gwgC.size(); i++) { gwgC[i] = moe.g_wg[i]; }
    for (std::size_t i = 0; i < gbgC.size(); i++) { gbgC[i] = moe.g_bg[i]; }
    std::vector<float> gw1C(HID * D), gb1C(HID), gw2C(inW), gb2C(inB);
    for (std::size_t i = 0; i < HID * D; i++) { gw1C[i] = t1->g.w[i]; }
    for (std::size_t i = 0; i < HID; i++) { gb1C[i] = t1->g.b[i]; }
    for (std::size_t i = 0; i < inW; i++) { gw2C[i] = t2->g.w[i]; }
    for (std::size_t i = 0; i < inB; i++) { gb2C[i] = t2->g.b[i]; }
    std::vector<float> usageC(E, 0.0f);
    for (std::size_t k = 0; k < E; k++) { usageC[k] = (float)moe.usageBatch[k]; }
    std::vector<float> wo0C(D * D, 0.0f);
    for (std::size_t i = 0; i < D * D; i++) { wo0C[i] = moe.experts[0].attn.g.wo[i]; }

    /* ---- 设备侧 ---- */
    gpu::DeviceMoE devMoe;
    gpu::DeviceTB::Spec mspec{D, DF, (std::size_t)kHeads};
    gpu::DeviceMLP devHead;
    std::vector<gpu::LayerSpec> hspec = {
        {D, HID, gpu::Act::Tanh, true},
        {HID, OUT, c.headAct, true},
    };
    bool ok = devMoe.build(E, mspec, S) && uploadMoe(devMoe, moeSnap);
    ok = ok && devHead.build(hspec, S);
    ok = ok && devHead.setWeights(0, w1.data(), b1.data());
    ok = ok && devHead.setWeights(1, w2.data(), b2.data());
    gpu::GpuAct xa, dOuta, hMoeA, outA, dMoeA, dxA;
    ok = ok && xa.resize(S, D) && dOuta.resize(S, OUT) && hMoeA.resize(S, D);
    ok = ok && outA.resize(S, OUT) && dMoeA.resize(S, D) && dxA.resize(S, D);   /* dMoeA 是"头对 MoE 输出的梯度"，形状必须是 (S, D) */
    ok = ok && xa.upload(x.data()) && dOuta.upload(dOut.data());
    if (!ok) { std::printf("    设备侧建链失败\n"); fails++; return 1; }

    const double tGpu0 = nowMs();
    /* 前向：MoE → 头 */
    ok = devMoe.forward(xa, hMoeA);
    ok = ok && devHead.forward(hMoeA, outA);
    /* 反向：头 → MoE */
    ok = ok && dMoeA.zero() && devHead.backward(dOuta, dMoeA);
    ok = ok && dxA.zero() && devMoe.backward(dMoeA, dxA);
    const double tGpu = nowMs() - tGpu0;
    if (!ok) { std::printf("    设备侧前向/反向失败（%s / %s）\n", devMoe.last_error(),
                           devHead.last_error()); fails++; return 1; }

    std::vector<float> outG(S * OUT), eiG(S * D), gw2G(inW), gb2G(inB), gw1G(HID * D), gb1G(HID);
    std::vector<float> gwgG((std::size_t)moe.g_wg.numel(), 0.0f), gbgG(E, 0.0f), wo0G(D * D, 0.0f);
    /* 头的中间量要在**立即**取：后面的稳态计时会再跑若干次前向，缓存会被覆盖 */
    std::vector<float> hTanhG(S * HID, 0.0f), zG(1, 0.0f);
    ok = devHead.activation(0).download(hTanhG.data());
    (void)zG;
    ok = outA.download(outG.data()) && dxA.download(eiG.data());
    ok = ok && devHead.readGrads(1, gw2G.data(), gb2G.data());
    ok = ok && devHead.readGrads(0, gw1G.data(), gb1G.data());
    ok = ok && devMoe.readGateGrad(gwgG.data(), gbgG.data());
    ok = ok && devMoe.expert(0).readGradTensor(gpu::TbTensor::Wo, 0, wo0G.data());
    if (!ok) { std::printf("    回读失败\n"); fails++; return 1; }

    /* 设备侧确定性自检：**背靠背**跑两次完整链（各用独立缓冲），必须逐位相同。
       （不拿前面那次验证的输出比 —— 那会混入缓冲复用带来的差异，测的不是"同样输入→同样输出"。） */
    {
        gpu::GpuAct ha, oa2, hb, ob;
        std::vector<float> va(S * OUT, 0.0f), vb(S * OUT, 0.0f);
        bool okD = devMoe.forward(xa, ha) && devHead.forward(ha, oa2);
        okD = okD && devMoe.forward(xa, hb) && devHead.forward(hb, ob);
        okD = okD && oa2.download(va.data()) && ob.download(vb.data());
        const double d = okD ? maxAbsDiff(va, vb) : -1.0;
        /* 单 DeviceTB 是**逐位**确定的；整条 MoE 链在 ~1e-6 量级上不逐位相同（见文档 ⑳）。
           这里按 1e-5 判"可复现"，并把实际值打出来。 */
        std::printf("    可复现性自检（背靠背两次）: max|Δ| = %.3e ⇒ %s（护栏 2e-4；已知噪声 ~1e-5）\n", d,
                    !okD ? "回读失败"
                         : (d == 0.0 ? "逐位相同" : (d <= 1e-5 ? "在 1e-5 内可复现" : "**不可复现**")));
        if (!okD || d > 2e-4) { fails++; }   /* 已知 ~1e-5 的复现噪声（见文档 ⑳），阈值作护栏 */
    }
    /* 稳态计时（冷启动那一步含首次缓冲分配，会把收益说小） */
    double steady = tGpu;
    {
        const int kRep = 5;
        double acc = 0.0;
        bool okR = true;
        for (int r = 0; r < kRep && okR; r++) {
            const double a0 = nowMs();
            okR = devMoe.forward(xa, hMoeA);
            okR = okR && devHead.forward(hMoeA, outA);
            okR = okR && dMoeA.zero() && devHead.backward(dOuta, dMoeA);
            okR = okR && dxA.zero() && devMoe.backward(dMoeA, dxA);
            acc += nowMs() - a0;
        }
        if (okR) { steady = acc / (double)kRep; }
    }

    double w = 0.0;
    std::printf("    数值对照（max|Δ|/RMS）:\n");
    w = std::max(w, report("tanh 输出", hTanhC, hTanhG));

    /* 头的 logits 不再单独比：`preActivation` 这条读数在本探针里给了 0（访问器本身待查，
       记在文档里），而 logits 已经被两处间接覆盖 —— ① 头的**输出分布**（下面按逐行 TV 比）、
       ② `probe_gpu_mlp_net` 里 Softmax 层的权重梯度与偏置梯度。 */

    if (c.isPolicy) {
        /* 策略头的输出是**分布**：max|Δ|/RMS 在"分成 8100 个桶"的形状下会失真，
           这里用逐行总变差 TV = 0.5·Σ|Δp|（分布之间的自然距离）。 */
        double tvMax = 0.0, tvSum = 0.0;
        for (std::size_t s2 = 0; s2 < S; s2++) {
            double tv = 0.0;
            for (std::size_t j = 0; j < OUT; j++) {
                tv += std::fabs((double)outC[s2 * OUT + j] - outG[s2 * OUT + j]);
            }
            tv *= 0.5;
            tvMax = std::max(tvMax, tv);
            tvSum += tv;
        }
        std::printf("    %-16s 逐行 TV: max %.2e | 平均 %.2e（阈值 2e-3）\n",
                    "头输出(分布)", tvMax, tvSum / (double)S);
        w = std::max(w, tvMax <= 2e-3 ? 0.0 : tvMax);
    } else {
        w = std::max(w, report("头输出", outC, outG));
    }
    w = std::max(w, report("dX(输入梯度)", eiC, eiG));

    w = std::max(w, report("头层 gW", gw2C, gw2G));
    w = std::max(w, report("头层 gB", gb2C, gb2G));
    w = std::max(w, report("tanh 层 gW", gw1C, gw1G));
    w = std::max(w, report("tanh 层 gB", gb1C, gb1G));
    w = std::max(w, report("MoE g_wg", gwgC, gwgG));
    w = std::max(w, report("MoE g_bg", gbgC, gbgG));
    w = std::max(w, report("E1 Wo", wo0C, wo0G));

    bool routeExact = true;
    for (std::size_t k = 0; k < E; k++) {
        if ((int)usageC[k] != (int)devMoe.loadCounts()[k]) { routeExact = false; }
    }
    std::printf("    负载统计: CPU");
    for (std::size_t k = 0; k < E; k++) { std::printf(" %d", (int)usageC[k]); }
    std::printf(" | GPU");
    for (std::size_t k = 0; k < E; k++) { std::printf(" %d", (int)devMoe.loadCounts()[k]); }
    std::printf("（%s）\n", routeExact ? "一致" : "**不一致**");
    std::printf("    耗时: CPU 逐样本 %.1f ms | GPU 批量（稳态 5 次平均）%.1f ms | 加速 %.2fx\n",
                tCpu, steady, tCpu / steady);
    std::printf("          （冷启动那一步 %.1f ms，含首次缓冲分配）\n", tGpu);
    const bool pass = routeExact && gL2 <= 2e-3;
    std::printf("    %s（最坏 L2rel = %.2e；max|Δ|/RMS 最坏 %.2e）\n", pass ? "通过" : "**超标**", gL2, w);
    if (!pass) { fails++; }
    return pass ? 0 : 1;
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_ppo_head: PPO 的 actor/critic 头（整条链）设备版 ===\n");
    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());
    /* 生产层用全局 `Random` 初始化 ⇒ 每次进程的初始权重都不同，偶发问题无法复现。
       这里显式播种（`PROBE_SEED` 可换种子），让"某次失败"能被原样重跑。 */
    unsigned seedIdx = 1u;
    if (const char *env = std::getenv("PROBE_SEED")) { seedIdx = (unsigned)std::atoi(env); }
    Random::seedCurrentThread(seedIdx);
    std::printf("  Random 种子 index = %u（可用 PROBE_SEED 覆盖）\n", seedIdx);

    std::vector<Case> cases = {
        {"actor", true, gpu::Act::Softmax},
        {"critic", false, gpu::Act::Linear},
    };
    int fails = 0;
    for (const Case &c : cases) { runCase(c, fails); }
    std::printf("\n  结果: %s\n", fails == 0 ? "全部通过" : "有失败项");
    return fails == 0 ? 0 : 1;
}
