/*
 * probe_gpu_tb_main.cpp — 设备侧完整 TransformerBlock（TB<15,360> 专家）
 *
 * 参考实现是生产层 `RL::TransformerBlock<15, 360, true>`（d_model = 1710 = 15 头 × d_k = 114，
 * d_ff = 360），不是重写一遍公式。前向/反向各 6 步，设备侧全程零主机往返：
 *
 *   forward : xn1 = LN(x, γ1, β1) → a/o = MHA(xn1) → res1 = x + o
 *             xn2 = LN(res1, γ2, β2) → hidden = GeLU(W_up·xn2 + b_up)
 *             ffn = W_down·hidden + b_down → o = res1 + ffn
 *   backward: dRes = e；dHidden = W_downᵀ·e（+g.w/g.b）；dPre = GeLU'(hidden)⊙dHidden
 *             dXn2 = W_upᵀ·dPre（+g.w/g.b）；LN2 反向累加进 dRes（+gγ2/gβ2）
 *             MHA 反向（da = Woᵀ·dRes、每头 q/k/v 梯度、g.wo）→ dXn1
 *             LN1 反向：ei = dRes + LN1(dXn1)（+gγ1/gβ1）
 *
 * 组件对应：LN=`layernorm_forward/backward`、GeLU=`gelu_forward/backward`、
 * 线性层=`gemm_batch_acc/_x_acc/_t_acc`+`add_bias`+`col_sum`、
 * MHA=`outer_device`/`softmax_rows_act`/`matvec_*`/`copy_cols_device`、残差=`vec_add`。
 *
 * 运行: cmake --build <build> --target probe_gpu_tb && <build>\probe_gpu_tb.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"
#include "rl/expert.hpp"
#include "rl/simd_ops.hpp"
#include "rl/transformer.hpp"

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

constexpr int kHeads = 15;
constexpr std::size_t S = 64, D = 1710, DF = 360, DK = 114;

struct Dev
{
    std::vector<std::unique_ptr<gpu::GpuMatrix>> Wq, Wk, Wv;
    gpu::GpuMatrix Wo, Wup, Wdown;
    std::vector<float> bUp, bDown, g1, b1, g2, b2;
};

bool uploadMha(Dev &dev, const MultiHeadAttention<15, true> &attn)
{
    std::vector<float> tmp(DK * D), wo(D * D);
    for (int h = 0; h < kHeads; h++) {
        const ScaledDotProduct &hd = attn.heads[(std::size_t)h];
        dev.Wq.push_back(std::make_unique<gpu::GpuMatrix>());
        dev.Wk.push_back(std::make_unique<gpu::GpuMatrix>());
        dev.Wv.push_back(std::make_unique<gpu::GpuMatrix>());
        for (std::size_t i = 0; i < DK * D; i++) { tmp[i] = hd.wq[i]; }
        if (!dev.Wq[(std::size_t)h]->set(tmp.data(), DK, D)) { return false; }
        for (std::size_t i = 0; i < DK * D; i++) { tmp[i] = hd.wk[i]; }
        if (!dev.Wk[(std::size_t)h]->set(tmp.data(), DK, D)) { return false; }
        for (std::size_t i = 0; i < DK * D; i++) { tmp[i] = hd.wv[i]; }
        if (!dev.Wv[(std::size_t)h]->set(tmp.data(), DK, D)) { return false; }
    }
    for (std::size_t i = 0; i < D * D; i++) { wo[i] = attn.wo[i]; }
    return dev.Wo.set(wo.data(), D, D);
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_tb: 设备侧完整 TransformerBlock<15,360>（对照生产层） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    /* 初始化量级：生产专家走的是 `ExpertFactory` + `scaleExpertInit`（注意力按 1/√d_model、
       FFN 按 fan-in 缩放）。默认按生产口径跑；`PROBE_TB_SCALE=0` 可跑"原值 uniform(-1,1)"
       的压力量级（与 probe_gpu_attention 的 [B] 同性质）。 */
    bool scaled = true;
    if (const char *env = std::getenv("PROBE_TB_SCALE")) { scaled = (env[0] != '0'); }
    TransformerBlock<15, 360, true> tb((int)D, true);
    if (scaled) { scaleExpertInit(tb); }
    std::printf("  初始化: %s\n", scaled ? "生产量级（scaleExpertInit）" : "原值 uniform(-1,1)（压力量级）");
    std::printf("  d_model=%zu, d_ff=%zu, 头 %d × d_k=%zu, batch=%zu\n", D, DF, kHeads, DK, S);
    long long a3 = 0, f3 = 0, l3 = 0;
    tb.paramBreakdown(a3, f3, l3);
    std::printf("  参数量: 注意力 %lld（%.1f%%）| FFN %lld（%.1f%%）| LN %lld（%.1f%%）| 合计 %lld\n",
                a3, 100.0 * (double)a3 / (double)tb.paramCount(),
                f3, 100.0 * (double)f3 / (double)tb.paramCount(),
                l3, 100.0 * (double)l3 / (double)tb.paramCount(), tb.paramCount());

    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> xh(S * D), eh(S * D);
    for (auto &v : xh) { v = 0.5f * uni(rng); }
    for (auto &v : eh) { v = 0.1f * uni(rng); }

    /* ---- CPU 参考 ---- */
    const float invScale = 1.0f / std::sqrt((float)DK);
    std::vector<float> oC(S * D, 0.0f), eiC(S * D, 0.0f);
    std::vector<float> mu1C(S, 0.0f), sig1C(S, 0.0f), mu2C(S, 0.0f), sig2C(S, 0.0f);
    /* 中间量（用于定位"哪一段开始偏"）：xn1 / res1 / xn2 / hidden */
    std::vector<float> xn1C(S * D, 0.0f), res1C(S * D, 0.0f), xn2C(S * D, 0.0f), hidC(S * DF, 0.0f);
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs((int)D, 1), es((int)D, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = xh[s * D + i]; es[i] = eh[s * D + i]; }
        const Tensor &o = tb.forward(xs);
        for (std::size_t i = 0; i < D; i++) {
            oC[s * D + i] = o[i];
            xn1C[s * D + i] = tb.x_norm1[i];
            res1C[s * D + i] = tb.x_res1[i];
            xn2C[s * D + i] = tb.x_norm2[i];
        }
        for (std::size_t i = 0; i < DF; i++) { hidC[s * DF + i] = tb.ffn_hidden[i]; }
        mu1C[s] = tb.mu1; sig1C[s] = tb.sig1;
        mu2C[s] = tb.mu2; sig2C[s] = tb.sig2;
        tb.e = es;
        Tensor ei((int)D, 1);
        tb.backward(xs, ei);
        for (std::size_t i = 0; i < D; i++) { eiC[s * D + i] = ei[i]; }
    }
    std::vector<float> gg1C(D), gb1C(D), gg2C(D), gb2C(D), gwoC(D * D);
    std::vector<float> gamma2C(D), gamma1C(D);
    for (std::size_t i = 0; i < D; i++) { gamma2C[i] = tb.gamma2[i]; gamma1C[i] = tb.gamma1[i]; }
    std::vector<float> gwUpC(DF * D), gbUpC(DF), gwDownC(D * DF), gbDownC(D);
    std::vector<std::vector<float>> gwqC(kHeads, std::vector<float>(DK * D, 0.0f));
    for (std::size_t i = 0; i < D; i++) {
        gg1C[i] = tb.g1.gamma[i]; gb1C[i] = tb.g1.beta[i];
        gg2C[i] = tb.g2.gamma[i]; gb2C[i] = tb.g2.beta[i];
        gbDownC[i] = tb.ffn_down.g.b[i];
    }
    for (std::size_t i = 0; i < D * D; i++) { gwoC[i] = tb.attn.g.wo[i]; }
    for (std::size_t i = 0; i < DF * D; i++) { gwUpC[i] = tb.ffn_up.g.w[i]; }
    for (std::size_t i = 0; i < D * DF; i++) { gwDownC[i] = tb.ffn_down.g.w[i]; }
    for (std::size_t i = 0; i < DF; i++) { gbUpC[i] = tb.ffn_up.g.b[i]; }
    for (int h = 0; h < kHeads; h++) {
        for (std::size_t i = 0; i < DK * D; i++) {
            gwqC[(std::size_t)h][i] = tb.attn.heads[(std::size_t)h].g.wq[i];
        }
    }
    const double tCpu = nowMs() - tCpu0;

    /* ---- 口径自检：生产 `Layer<Gelu>::backward` 的 df 到底作用在"激活前"还是"激活后" ----
       用一个独立的单层做实验：它的 g.w 一定等于 Σ dPre·xᵀ，只要判定 dPre 用的是哪个口径。 */
    {
        Layer<Gelu> L(D, DF, true, true);
        Tensor xs((int)D, 1);
        for (std::size_t i = 0; i < D; i++) { xs[i] = xh[i]; }
        Tensor outGelu = L.forward(xs);            /* o = gelu(W·x + b) */
        Tensor gOut((int)DF, 1);
        for (std::size_t i = 0; i < DF; i++) { gOut[i] = eh[i]; }
        L.e = gOut;
        Tensor ei((int)D, 1);
        ei.fill(0.0f);
        L.backward(xs, ei);
        Tensor pre((int)DF, 1);
        pre.fill(0.0f);
        RL::linalg::matmulAcc(pre, L.w, xs);
        simdops::add(pre.data(), pre.data(), L.b.data(), (std::size_t)pre.numel());   /* v1: pre += L.b */
        double dA = 0.0, dB = 0.0;
        const double rms = rmsOf(std::vector<float>(L.g.w.data(), L.g.w.data() + (std::size_t)L.g.w.numel()));
        for (std::size_t m = 0; m < DF; m++) {
            const double dpreOut = (double)Gelu::df(outGelu[m]) * gOut[m];
            const double dprePre = (double)Gelu::df(pre[m]) * gOut[m];
            for (std::size_t k = 0; k < D; k++) {
                const double ref = L.g.w[m * D + k];
                dA = std::max(dA, std::fabs(ref - dpreOut * xs[k]));
                dB = std::max(dB, std::fabs(ref - dprePre * xs[k]));
            }
        }
        std::printf("  [Gelu 口径自检] 生产 g.w 与 df(激活后) 差 %.2e，与 df(激活前) 差 %.2e（RMS %.3g）\n",
                    dA / rms, dB / rms, rms);
        /* dPre 本身：看 L.e 被改成什么（backward 里会把 e 改写成 dPre，最后才 zero） */
        Tensor probe_e((int)DF, 1);
        L.e = gOut;
        Tensor ei2((int)D, 1);
        ei2.fill(0.0f);
        /* 重新跑一次，但这次在 backward 之后立刻读 L.e 已经来不及（末尾 zero），
           所以用 ei2 = Wᵀ·dPre 反推：与两种候选的 Wᵀ·dPre 比。 */
        L.g.zero();
        L.backward(xs, ei2);
        double eA = 0.0, eB = 0.0;
        const double rmsEi = rmsOf(std::vector<float>(ei2.data(), ei2.data() + (std::size_t)ei2.numel()));
        for (std::size_t k = 0; k < D; k++) {
            double a = 0.0, b = 0.0;
            for (std::size_t m = 0; m < DF; m++) {
                a += (double)L.w[m * D + k] * ((double)Gelu::df(outGelu[m]) * gOut[m]);
                b += (double)L.w[m * D + k] * ((double)Gelu::df(pre[m]) * gOut[m]);
            }
            eA = std::max(eA, std::fabs((double)ei2[k] - a));
            eB = std::max(eB, std::fabs((double)ei2[k] - b));
        }
        std::printf("  [Gelu 口径自检] 生产 ei 与 df(激活后) 差 %.2e，与 df(激活前) 差 %.2e（RMS %.3g）\n",
                    eA / rmsEi, eB / rmsEi, rmsEi);
    }

    /* ---- GPU 权重 ---- */
    Dev dev;
    dev.g1.resize(D); dev.b1.resize(D); dev.g2.resize(D); dev.b2.resize(D);
    dev.bUp.resize(DF); dev.bDown.resize(D);
    for (std::size_t i = 0; i < D; i++) {
        dev.g1[i] = tb.gamma1[i]; dev.b1[i] = tb.beta1[i];
        dev.g2[i] = tb.gamma2[i]; dev.b2[i] = tb.beta2[i];
        dev.bDown[i] = tb.ffn_down.b[i];
    }
    for (std::size_t i = 0; i < DF; i++) { dev.bUp[i] = tb.ffn_up.b[i]; }
    bool ok = uploadMha(dev, tb.attn);
    std::vector<float> wup(DF * D), wdown(D * DF);
    for (std::size_t i = 0; i < DF * D; i++) { wup[i] = tb.ffn_up.w[i]; }
    for (std::size_t i = 0; i < D * DF; i++) { wdown[i] = tb.ffn_down.w[i]; }
    ok = ok && dev.Wup.set(wup.data(), DF, D) && dev.Wdown.set(wdown.data(), D, DF);

    /* ---- GPU 激活 ---- */
    gpu::GpuAct xa, ea, xn1, xn2, mu1, sig1, mu2, sig2, aact, attnOut, res1, preH, hidden, ffnOut, oa;
    gpu::GpuAct dRes, dHidden, dPre, dXn2, dXn1, eia, gg1, gb1, gg2, gb2;
    ok = ok && xa.resize(S, D) && ea.resize(S, D) && xn1.resize(S, D) && xn2.resize(S, D);
    ok = ok && mu1.resize(S, 1) && sig1.resize(S, 1) && mu2.resize(S, 1) && sig2.resize(S, 1);
    ok = ok && aact.resize(S, D) && attnOut.resize(S, D) && res1.resize(S, D);
    ok = ok && preH.resize(S, DF) && hidden.resize(S, DF) && ffnOut.resize(S, D) && oa.resize(S, D);
    ok = ok && dRes.resize(S, D) && dHidden.resize(S, DF) && dPre.resize(S, DF);
    ok = ok && dXn2.resize(S, D) && dXn1.resize(S, D) && eia.resize(S, D);
    ok = ok && gg1.resize(1, D) && gb1.resize(1, D) && gg2.resize(1, D) && gb2.resize(1, D);
    ok = ok && xa.upload(xh.data()) && ea.upload(eh.data());
    std::vector<gpu::GpuAct> qa(kHeads), ka(kHeads), va(kHeads), za(kHeads);
    for (int h = 0; h < kHeads; h++) {
        ok = ok && qa[(std::size_t)h].resize(S, DK) && ka[(std::size_t)h].resize(S, DK) &&
             va[(std::size_t)h].resize(S, DK) && za[(std::size_t)h].resize(S, DK * DK);
    }
    gpu::GpuAct zh, hh, ehHead, dvh, dzhat, dzh, dqh, dkh;
    ok = ok && zh.resize(S, DK * DK) && dzhat.resize(S, DK * DK) && dzh.resize(S, DK * DK);
    ok = ok && hh.resize(S, DK) && ehHead.resize(S, DK) && dvh.resize(S, DK) &&
         dqh.resize(S, DK) && dkh.resize(S, DK);
    ok = ok && gg1.zero() && gb1.zero() && gg2.zero() && gb2.zero();
    if (!ok) {
        std::printf("  初始化失败（%s）\n", dev.Wo.last_error() ? dev.Wo.last_error() : "?");
        return 1;
    }

    /* ================= forward ================= */
    const double tF0 = nowMs();
    ok = gpu::layernorm_forward(xa, dev.g1.data(), dev.b1.data(), xn1, mu1, sig1);
    ok = ok && aact.zero();
    for (int h = 0; h < kHeads && ok; h++) {
        const std::size_t hi = (std::size_t)h;
        ok = qa[hi].zero() && dev.Wq[hi]->gemm_batch_acc(xn1, qa[hi]);
        ok = ok && ka[hi].zero() && dev.Wk[hi]->gemm_batch_acc(xn1, ka[hi]);
        ok = ok && va[hi].zero() && dev.Wv[hi]->gemm_batch_acc(xn1, va[hi]);
        ok = ok && gpu::outer_device(qa[hi], ka[hi], zh, invScale);
        ok = ok && gpu::softmax_rows_act(zh, za[hi]);
        ok = ok && gpu::matvec_device(za[hi], va[hi], hh, 1.0f);
        ok = ok && gpu::copy_cols_device(hh, aact, 0, (std::size_t)h * DK, DK);
    }
    ok = ok && attnOut.zero() && dev.Wo.gemm_batch_acc(aact, attnOut);
    ok = ok && res1.zero() && gpu::vec_add(xa, res1) && gpu::vec_add(attnOut, res1);
    ok = ok && gpu::layernorm_forward(res1, dev.g2.data(), dev.b2.data(), xn2, mu2, sig2);
    ok = ok && preH.zero() && dev.Wup.gemm_batch_acc(xn2, preH);
    ok = ok && gpu::add_bias(preH, dev.bUp.data());
    ok = ok && gpu::gelu_forward(preH, hidden);

    ok = ok && ffnOut.zero() && dev.Wdown.gemm_batch_acc(hidden, ffnOut);
    ok = ok && gpu::add_bias(ffnOut, dev.bDown.data());
    ok = ok && oa.zero() && gpu::vec_add(res1, oa) && gpu::vec_add(ffnOut, oa);
    const double tF = nowMs() - tF0;
    if (!ok) { std::printf("  前向链失败\n"); return 1; }

    /* ================= backward ================= */
    const double tB0 = nowMs();
    ok = dRes.zero() && gpu::vec_add(ea, dRes);
    ok = ok && dHidden.zero() && dev.Wdown.gemm_batch_x_acc(ea, dHidden);
    ok = ok && dev.Wdown.gemm_batch_t_acc(ea, hidden);
    std::vector<float> gbDownH(D, 0.0f);
    ok = ok && dev.Wdown.col_sum(ea, gbDownH.data());
    ok = ok && gpu::gelu_backward(preH, dHidden, dPre);   /* ⚠ 传 gelu 的**输入**（pre-activation） */
    ok = ok && dXn2.zero() && dev.Wup.gemm_batch_x_acc(dPre, dXn2);
    ok = ok && dev.Wup.gemm_batch_t_acc(dPre, xn2);
    std::vector<float> gbUpH(DF, 0.0f);
    ok = ok && dev.Wup.col_sum(dPre, gbUpH.data());
    ok = ok && gpu::layernorm_backward(dXn2, res1, dev.g2.data(), mu2, sig2, dRes, gg2, gb2);
    /* MHA 反向（x = xn1） */
    ok = ok && dXn1.zero();
    gpu::GpuAct da;
    ok = ok && da.resize(S, D) && da.zero() && dev.Wo.gemm_batch_x_acc(dRes, da);
    ok = ok && dev.Wo.gemm_batch_t_acc(dRes, aact);
    for (int h = 0; h < kHeads && ok; h++) {
        const std::size_t hi = (std::size_t)h;
        ok = gpu::copy_cols_device(da, ehHead, (std::size_t)h * DK, 0, DK);
        ok = ok && gpu::matvec_t_device(za[hi], ehHead, dvh, 1.0f);
        ok = ok && gpu::outer_device(ehHead, va[hi], dzhat, 1.0f);
        ok = ok && gpu::softmax_rows_bwd_act(za[hi], dzhat, dzh);
        ok = ok && gpu::matvec_device(dzh, ka[hi], dqh, invScale);
        ok = ok && gpu::matvec_t_device(dzh, qa[hi], dkh, invScale);
        ok = ok && dev.Wq[hi]->gemm_batch_x_acc(dqh, dXn1);
        ok = ok && dev.Wk[hi]->gemm_batch_x_acc(dkh, dXn1);
        ok = ok && dev.Wv[hi]->gemm_batch_x_acc(dvh, dXn1);
        ok = ok && dev.Wq[hi]->gemm_batch_t_acc(dqh, xn1);
        ok = ok && dev.Wk[hi]->gemm_batch_t_acc(dkh, xn1);
        ok = ok && dev.Wv[hi]->gemm_batch_t_acc(dvh, xn1);
    }
    /* LN1 反向：ei = dRes（残差）+ LN1(dXn1) */
    ok = ok && eia.zero() && gpu::vec_add(dRes, eia);
    ok = ok && gpu::layernorm_backward(dXn1, xa, dev.g1.data(), mu1, sig1, eia, gg1, gb1);
    const double tB = nowMs() - tB0;
    if (!ok) { std::printf("  反向链失败\n"); return 1; }

    /* ================= 回读与对照 ================= */
    std::vector<float> oG(S * D), eiG(S * D), mu1G(S), sig1G(S), mu2G(S), sig2G(S);
    std::vector<float> gg1G(D), gb1G(D), gg2G(D), gb2G(D), gwoG(D * D);
    std::vector<float> gwUpG(DF * D), gwDownG(D * DF);
    std::vector<std::vector<float>> gwqG(kHeads, std::vector<float>(DK * D, 0.0f));
    ok = oa.download(oG.data()) && eia.download(eiG.data());
    ok = ok && mu1.download(mu1G.data()) && sig1.download(sig1G.data());
    ok = ok && mu2.download(mu2G.data()) && sig2.download(sig2G.data());
    ok = ok && gg1.download(gg1G.data()) && gb1.download(gb1G.data());
    ok = ok && gg2.download(gg2G.data()) && gb2.download(gb2G.data());
    ok = ok && dev.Wo.read_grad(gwoG.data());
    ok = ok && dev.Wup.read_grad(gwUpG.data()) && dev.Wdown.read_grad(gwDownG.data());
    for (int h = 0; h < kHeads && ok; h++) {
        ok = dev.Wq[(std::size_t)h]->read_grad(gwqG[(std::size_t)h].data());
    }
    if (!ok) { std::printf("  回读失败\n"); return 1; }

    auto report = [](const char *name, const std::vector<float> &ref, const std::vector<float> &got) {
        const double rms = rmsOf(ref);
        const double mad = maxAbsDiff(ref, got);
        const double nrm = rms > 0 ? mad / rms : mad;
        std::printf("    %-14s RMS %10.4g | max|Δ| %10.3e | max|Δ|/RMS %9.2e\n", name, rms, mad, nrm);
        return nrm;
    };

    std::printf("\n  前向: %.1f ms | 反向: %.1f ms\n", tF, tB);
    std::printf("  数值对照（max|Δ|/RMS）:\n");
    double w = 0.0;
    w = std::max(w, report("o", oC, oG));
    w = std::max(w, report("ei", eiC, eiG));
    {
        /* ei 的偏差分布：是"少数格子被写坏"还是"整片偏移"？ */
        std::size_t big = 0, worstIdx = 0; double worst = 0.0;
        std::vector<std::size_t> rows(1, 0);
        for (std::size_t i = 0; i < S * D; i++) {
            const double d = std::fabs((double)eiC[i] - eiG[i]);
            if (d > 1e-2) { big++; }
            if (d > worst) { worst = d; worstIdx = i; }
        }
        std::printf("    [ei 偏差分布] |Δ|>1e-2 的格子 %zu / %zu；最大 r=%zu c=%zu：CPU %.5f GPU %.5f\n",
                    big, S * D, worstIdx / D, worstIdx % D, eiC[worstIdx], eiG[worstIdx]);
    }
    w = std::max(w, report("mu1", mu1C, mu1G));
    w = std::max(w, report("sig1", sig1C, sig1G));
    w = std::max(w, report("mu2", mu2C, mu2G));
    w = std::max(w, report("sig2", sig2C, sig2G));
    w = std::max(w, report("g.gamma1", gg1C, gg1G));
    w = std::max(w, report("g.beta1", gb1C, gb1G));
    w = std::max(w, report("g.gamma2", gg2C, gg2G));
    w = std::max(w, report("g.beta2", gb2C, gb2G));
    w = std::max(w, report("ffn_up.g.w", gwUpC, gwUpG));
    w = std::max(w, report("ffn_down.g.w", gwDownC, gwDownG));
    w = std::max(w, report("ffn_up.g.b", gbUpC, gbUpH));
    w = std::max(w, report("ffn_down.g.b", gbDownC, gbDownH));
    w = std::max(w, report("attn.g.wo", gwoC, gwoG));
    std::vector<float> gwqCAll, gwqGAll;
    for (int h = 0; h < kHeads; h++) {
        gwqCAll.insert(gwqCAll.end(), gwqC[(std::size_t)h].begin(), gwqC[(std::size_t)h].end());
        gwqGAll.insert(gwqGAll.end(), gwqG[(std::size_t)h].begin(), gwqG[(std::size_t)h].end());
    }
    w = std::max(w, report("head g.wq", gwqCAll, gwqGAll));

    /* 中间量对照（定位"从哪一段开始偏"）：xn1 → res1 → xn2 → hidden → dHidden → dPre → dXn2 → dRes */
    {
        std::vector<float> xn1G(S * D), res1G(S * D), xn2G(S * D), hidG(S * DF);
        std::vector<float> dHidG(S * DF), dPreG(S * DF), dXn2G(S * D), dResG(S * D);
        const bool okD = xn1.download(xn1G.data()) && res1.download(res1G.data()) &&
                         xn2.download(xn2G.data()) && hidden.download(hidG.data()) &&
                         dHidden.download(dHidG.data()) && dPre.download(dPreG.data()) &&
                         dXn2.download(dXn2G.data()) && dRes.download(dResG.data());
        if (!okD) { std::printf("  中间量回读失败\n"); return 1; }
        /* CPU 侧同样量：dHidden = W_downᵀ·e、dPre = df_gelu(**pre-activation**)⊙dHidden、
           dXn2 = W_upᵀ·dPre */
        std::vector<float> dHidC(S * DF, 0.0f), dPreC(S * DF, 0.0f), dXn2C(S * D, 0.0f);
        std::vector<float> preC(S * DF, 0.0f);
        std::vector<float> wd(D * DF), wu(DF * D);
        for (std::size_t i = 0; i < D * DF; i++) { wd[i] = tb.ffn_down.w[i]; }
        for (std::size_t i = 0; i < DF * D; i++) { wu[i] = tb.ffn_up.w[i]; }
        simdops::mm_ikjk<float>(preC.data(), S, DF, xn2C.data(), S, D, wu.data(), DF, D);   /* preC = xn2·W_upᵀ */
        for (std::size_t s2 = 0; s2 < S; s2++) {
            for (std::size_t i = 0; i < DF; i++) { preC[s2 * DF + i] += tb.ffn_up.b[i]; }
        }
        simdops::mm_ikkj<float>(dHidC.data(), S, DF, eh.data(), S, D, wd.data(), D, DF);
        for (std::size_t i = 0; i < S * DF; i++) { dPreC[i] = Gelu::df(preC[i]) * dHidC[i]; }
        simdops::mm_ikkj<float>(dXn2C.data(), S, D, dPreC.data(), S, DF, wu.data(), DF, D);
        std::printf("  中间量:\n");
        w = std::max(w, report("xn1", xn1C, xn1G));
        w = std::max(w, report("res1", res1C, res1G));
        w = std::max(w, report("xn2", xn2C, xn2G));
        w = std::max(w, report("hidden", hidC, hidG));
        w = std::max(w, report("dHidden", dHidC, dHidG));
        w = std::max(w, report("dPre", dPreC, dPreG));
        w = std::max(w, report("dXn2", dXn2C, dXn2G));
        /* dRes 的 CPU 参考：dRes = e + LN2 反向（用同一组 dXn2C/res1/mu2/sig2 算） */
        std::vector<float> dResC(eh);
        for (std::size_t s2 = 0; s2 < S; s2++) {
            const float inv_sig = 1.0f / sig2C[s2];
            const float mu = mu2C[s2];
            double sum_dy = 0.0, sum_dy_xh = 0.0;
            for (std::size_t i = 0; i < D; i++) {
                const double xh = (double)(res1C[s2 * D + i] - mu) * inv_sig;
                sum_dy += dXn2C[s2 * D + i];
                sum_dy_xh += (double)dXn2C[s2 * D + i] * xh;
            }
            const double mean_dy = sum_dy / (double)D;
            const double mean_dy_xh = sum_dy_xh / (double)D;
            for (std::size_t i = 0; i < D; i++) {
                const double xh = (double)(res1C[s2 * D + i] - mu) * inv_sig;
                dResC[s2 * D + i] += (float)(gamma2C[i] * inv_sig *
                                    ((double)dXn2C[s2 * D + i] - mean_dy - xh * mean_dy_xh));
            }
        }
        w = std::max(w, report("dRes", dResC, dResG));
        /* 口径自检：Gelu 的 df 到底用"激活前"还是"激活后"？
           用两种候选的 dPre 分别算 ffn_up.g.w = Σ_s dPre·xn2ᵀ，看哪一种对得上生产层的梯度。 */
        {
            std::vector<float> preC(S * DF, 0.0f), dPrePre(S * DF, 0.0f);
            std::vector<float> bup(DF);
            for (std::size_t i = 0; i < DF; i++) { bup[i] = tb.ffn_up.b[i]; }
            std::vector<float> wu2(DF * D);
            for (std::size_t i = 0; i < DF * D; i++) { wu2[i] = tb.ffn_up.w[i]; }
            simdops::mm_ikjk<float>(preC.data(), S, DF, xn2C.data(), S, D, wu2.data(), DF, D);
            for (std::size_t s2 = 0; s2 < S; s2++) {
                for (std::size_t i = 0; i < DF; i++) {
                    preC[s2 * DF + i] += bup[i];
                    dPrePre[s2 * DF + i] = Gelu::df(preC[s2 * DF + i]) * dHidC[s2 * DF + i];
                }
            }
            auto gradOf = [&](const std::vector<float> &dpre) {
                std::vector<float> g(DF * D, 0.0f);
                simdops::mm_kikj<float>(g.data(), DF, D, dpre.data(), S, DF, xn2C.data(), S, D);
                return g;
            };
            const std::vector<float> gA = gradOf(dPreC);      /* df(激活后) */
            const std::vector<float> gB = gradOf(dPrePre);    /* df(激活前) */
            std::printf("    [口径自检] ffn_up.g.w：CPU参考 vs df(out) %.2e | CPU参考 vs df(pre) %.2e | GPU vs df(out) %.2e\n",
                        maxAbsDiff(gwUpC, gA) / rmsOf(gwUpC),
                        maxAbsDiff(gwUpC, gB) / rmsOf(gwUpC),
                        maxAbsDiff(gwUpG, gA) / rmsOf(gwUpC));
        }
    }

    const double tGpu = tF + tB;
    std::printf("  耗时: CPU 逐样本 %.1f ms | GPU 批量 %.1f ms（前向 %.1f + 反向 %.1f）| 加速 %.2fx\n",
                tCpu, tGpu, tF, tB, tCpu / tGpu);
    /* 判定：生产初始化（scaleExpertInit）这一档是硬判据；原值 uniform(-1,1) 那一档只作参考 ——
       它的 q·kᵀ 被放大到 ~50、softmax 近似 one-hot、LN1 反向的求和出现上万量级的抵消，
       max|Δ|/RMS 是"被抵消噪声放大后的读数"，与 probe_gpu_attention 的 [B] 完全同性质。 */
    if (scaled) {
        const bool pass = w <= 2e-3;
        std::printf("  判定（生产量级，阈值 2e-3）：最坏 max|Δ|/RMS = %.2e ⇒ %s\n", w,
                    pass ? "通过" : "**超标**");
        std::printf("  %s\n", pass ? "…等价性通过" : "…**等价性超标**");
        return pass ? 0 : 1;
    }
    std::printf("  参考（原值压力量级，不判定）：最坏 max|Δ|/RMS = %.2e\n", w);
    std::printf("  %s\n", "…压力量级跑完（数值见上表；判定要看生产量级那一档）");
    return 0;
}
