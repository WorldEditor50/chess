/*
 * ============================================================================
 *  test_rlcore_gpu_encoder.cpp - 设备侧完整编码器 vs CPU (台账 B4)
 * ============================================================================
 *
 *  对照关系:
 *      CPU : `layers::TransformerEncoder`（位置嵌入 + N×`layers::Transformer` + 收尾 LN）
 *      设备: `gpu::DeviceEncoder`（位置嵌入 vec_add + N×`gpu::DeviceTransformer` + 收尾 LN）
 *
 *  闸门（规则 4：打印最坏点两侧的值 + 判据）:
 *    [1] 参数表顺序/个数 —— 位置嵌入 + 每层 13 个 + 收尾 2 个；喂错顺序会被这条挡住
 *    [2] 前向 —— usePos=true / finalNorm=true，逐元素相对误差 ≤ 1e-5
 *    [3] 前向（关掉 usePos）—— 证明位置那一路真的接上了，不是自证
 *    [4] 反向 dX —— 相对误差 ≤ 1e-4
 *    [5] 抽查第 0 层与最后层的 gWq、收尾 LN 的 gγ/gβ
 *    [6] 位置梯度 dL/dpos —— 残差直通 ⇒ 必须等于 dX
 *    [7] A1 纪律 —— 连跑 2 步训练，`gpu::host_vector_upload_count()` 增量 0
 * ============================================================================
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "backends/gpu/backend.hpp"
#include "backends/gpu/encoder.hpp"
#include "backends/gpu/transformer.hpp"
#include "data/tensor.h"
#include "layers/transformer_encoder.h"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char *what)
{
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 逐元素比较（规则 4：打最坏点的下标 + 两侧的值 + 判据） */
void cmpVec(const char *what, const std::vector<float> &got, const std::vector<float> &ref,
            double atol, double rtol)
{
    if (got.size() != ref.size()) {
        ++g_fail;
        std::printf("  [FAIL] %s：长度 %zu vs %zu\n", what, got.size(), ref.size());
        return;
    }
    double worst = -1.0, wa = 0.0, wb = 0.0;
    std::size_t wi = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = (double)got[i], b = (double)ref[i];
        const double scale = std::max(std::fabs(a), std::fabs(b));
        const double crit = atol + rtol * scale;
        const double ratio = (crit > 0.0) ? std::fabs(a - b) / crit : 0.0;
        if (ratio > worst) {
            worst = ratio;
            wi = i;
            wa = a;
            wb = b;
        }
    }
    const bool ok = worst <= 1.0;
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
    }
    std::printf("  [%s] %-22s 最坏点 i=%zu 设备=%.9g 参考=%.9g (判据比 %.2f)\n",
                ok ? " OK " : "FAIL", what, wi, wa, wb, worst);
}

void copyTensor(const RL::Tensor &t, std::vector<float> &out)
{
    const RL::Tensor c = t.isContiguous() ? t : t.contiguous();
    out.resize((std::size_t)c.numel());
    std::memcpy(out.data(), c.data(), out.size() * sizeof(float));
}

void fillRandom(std::vector<float> &v, unsigned seed, float lo, float hi)
{
    unsigned s = seed ? seed : 1u;
    for (float &x : v) {
        s = s * 1664525u + 1013904223u;
        const float u = (float)((s >> 8) & 0xFFFF) / 65536.0f;
        x = lo + u * (hi - lo);
    }
}

struct Cfg
{
    int D = 16, H = 4, F = 32, T = 6, L = 3;
};

/* 一次完整的对拍；usePos/finalNorm 可关（用来做"关掉某一路"的对照） */
void runParity(const Cfg &cfg, bool usePos, bool finalNorm, bool causal)
{
    std::printf("\n---- 对拍: D=%d H=%d F=%d T=%d L=%d usePos=%d finalNorm=%d causal=%d ----\n",
                cfg.D, cfg.H, cfg.F, cfg.T, cfg.L, (int)usePos, (int)finalNorm, (int)causal);
    /* C5-A4: 编码器已按标签模板化；本套测试要 positional()/layer 等具体访问器，
       所以装配层建完就地转回 <Gelu> 那支（转换失败响亮抛）。 */
    std::unique_ptr<RL::layers::iLayer> encBase =
        RL::layers::makeTransformerEncoder(RL::layers::ActKind::Gelu, cfg.D, cfg.H, cfg.L, cfg.F,
                                          causal, usePos, finalNorm, 1e-5f, 12345u);
    auto &enc = dynamic_cast<RL::layers::TransformerEncoder<RL::policies::Gelu> &>(*encBase);

    const std::size_t n = (std::size_t)cfg.T * (std::size_t)cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 4242u, -1.0f, 1.0f);
    fillRandom(dyh, 777u, -0.5f, 0.5f);
    RL::Tensor x(RL::Shape{(int)cfg.T, (int)cfg.D});
    RL::Tensor dy(RL::Shape{(int)cfg.T, (int)cfg.D});
    std::memcpy(x.flat(), xh.data(), n * sizeof(float));
    std::memcpy(dy.flat(), dyh.data(), n * sizeof(float));

    /* 首次前向确定位置嵌入长度并分配；然后把它写成确定值 */
    (void)enc.forward(x);
    if (usePos) {
        std::vector<float> pv(n);
        fillRandom(pv, 909u, -0.05f, 0.05f);
        std::memcpy(enc.positional().flat(), pv.data(), n * sizeof(float));
    }
    const std::vector<RL::Tensor *> ps = enc.params();
    /* 张量个数：位置嵌入 1 个（T×D 元素）+ 每层 13 个 + 收尾 LN 的 γ/β 2 个 */
    const std::size_t expectParams =
        (usePos ? 1u : 0u) + (std::size_t)cfg.L * 13 + (finalNorm ? 2u : 0u);
    std::printf("  参数表: %zu 个 (期望 %zu)\n", ps.size(), expectParams);
    check(ps.size() == expectParams, "[1] 参数表个数/顺序");

    std::vector<std::vector<float>> pv2(ps.size());
    for (std::size_t i = 0; i < ps.size(); ++i) { copyTensor(*ps[i], pv2[i]); }

    RL::gpu::DeviceEncoder dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceEncoder::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.heads = (std::size_t)cfg.H;
    spec.ffnHidden = (std::size_t)cfg.F;
    spec.seqLen = (std::size_t)cfg.T;
    spec.layers = (std::size_t)cfg.L;
    spec.eps = 1e-5f;
    spec.causal = causal;
    spec.usePos = usePos;
    spec.finalNorm = finalNorm;
    if (!dev.build(spec)) {
        std::printf("  build 失败: %s\n", dev.last_error());
        check(false, "DeviceEncoder::build");
        return;
    }
    check(true, "DeviceEncoder::build");

    /* 把扁平参数表按 位置嵌入 + 每层 13 + 收尾 2 的次序绑给设备侧 */
    std::size_t k = 0;
    RL::gpu::DeviceEncoder::HostParams hp;
    hp.layers.resize((std::size_t)cfg.L);
    if (usePos) { hp.pos = pv2[k].data(); ++k; }
    for (int l = 0; l < cfg.L; ++l) {
        RL::gpu::DeviceTransformer::HostParams &lp = hp.layers[(std::size_t)l];
        lp.ln1Gamma = pv2[k + 0].data(); lp.ln1Beta = pv2[k + 1].data();
        lp.wq = pv2[k + 2].data(); lp.wk = pv2[k + 3].data(); lp.wv = pv2[k + 4].data();
        lp.wo = pv2[k + 5].data(); lp.bo = pv2[k + 6].data();
        lp.wUp = pv2[k + 7].data(); lp.bUp = pv2[k + 8].data();
        lp.wDown = pv2[k + 9].data(); lp.bDown = pv2[k + 10].data();
        lp.ln2Gamma = pv2[k + 11].data(); lp.ln2Beta = pv2[k + 12].data();
        k += 13;
    }
    if (finalNorm) {
        hp.finalGamma = pv2[k].data();
        hp.finalBeta = pv2[k + 1].data();
    }
    if (!dev.setParams(hp)) {
        std::printf("  setParams 失败: %s\n", dev.last_error());
        check(false, "DeviceEncoder::setParams");
        return;
    }
    check(true, "DeviceEncoder::setParams");

    /* ---- 前向 ---- */
    const RL::Tensor y = enc.forward(x);
    std::vector<float> yh;
    copyTensor(y, yh);
    RL::gpu::GpuAct xd, yd;
    xd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    yd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    xd.upload(xh.data());
    if (!dev.forwardTo(xd, yd)) {
        std::printf("  forwardTo 失败: %s\n", dev.last_error());
        check(false, "DeviceEncoder::forwardTo");
        return;
    }
    std::vector<float> ydev(n);
    yd.download(ydev.data());
    cmpVec(usePos ? "[2] 前向(out)" : "[3] 前向(out, 无位置)", ydev, yh, 1e-5, 1e-4);

    /* ---- 反向 ---- */
    RL::Tensor dxCpu = enc.backward(dy);
    std::vector<float> dxh;
    copyTensor(dxCpu, dxh);
    RL::gpu::GpuAct dyd, dxd;
    dyd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    dxd.resize((std::size_t)cfg.T, (std::size_t)cfg.D);
    dyd.upload(dyh.data());
    if (!dev.backwardTo(dyd, dxd)) {
        std::printf("  backwardTo 失败: %s\n", dev.last_error());
        check(false, "DeviceEncoder::backwardTo");
        return;
    }
    std::vector<float> dxdev(n);
    dxd.download(dxdev.data());
    cmpVec("[4] 反向 dX", dxdev, dxh, 1e-5, 1e-4);

    /* ---- 抽查两层 + 收尾 LN 的梯度 ---- */
    {
        const std::vector<RL::Tensor *> gs = enc.grads();
        std::size_t base = usePos ? 1 : 0;   /* 跳过位置嵌入的梯度 */
        for (int pick = 0; pick < 2; ++pick) {
            const int l = (pick == 0) ? 0 : cfg.L - 1;
            const std::size_t off = base + (std::size_t)l * 13;
            std::vector<float> gWqRef;
            copyTensor(*gs[off + 2], gWqRef);   /* 每层的 gWq */
            RL::gpu::DeviceTransformer::HostGrads hg;
            std::vector<float> gWq((std::size_t)cfg.D * (std::size_t)cfg.D, 0.0f);
            hg.wq = gWq.data();
            if (!dev.downloadLayerGrads((std::size_t)l, hg)) {
                check(false, "downloadLayerGrads");
                continue;
            }
            char tag[64];
            std::snprintf(tag, sizeof(tag), "[5] 第 %d 层 gWq", l);
            cmpVec(tag, gWq, gWqRef, 1e-5, 1e-4);
        }
        if (finalNorm) {
            const std::size_t off = base + (std::size_t)cfg.L * 13;
            std::vector<float> gGRef, gBRef, gG((std::size_t)cfg.D, 0.0f),
                gB((std::size_t)cfg.D, 0.0f);
            copyTensor(*gs[off], gGRef);
            copyTensor(*gs[off + 1], gBRef);
            if (!dev.downloadFinalGrads(gG.data(), gB.data())) {
                check(false, "downloadFinalGrads");
            } else {
                cmpVec("[5] 收尾 LN gγ", gG, gGRef, 1e-5, 1e-4);
                cmpVec("[5] 收尾 LN gβ", gB, gBRef, 1e-5, 1e-4);
            }
        }
    }

    /* ---- 位置梯度 = dX（残差直通） ---- */
    if (usePos) {
        std::vector<float> dpos(n, 0.0f);
        if (!dev.downloadPosGrad(dpos.data())) {
            check(false, "downloadPosGrad");
        } else {
            cmpVec("[6] dL/dpos == dX", dpos, dxdev, 1e-9, 1e-9);
        }
    }

    /* ---- A1 纪律：训练步不重传小向量 ---- */
    {
        RL::gpu::reset_host_vector_upload_count();
        const long long s0 = dev.vectorSyncCount();
        bool ok = true;
        for (int it = 0; it < 2 && ok; ++it) {
            ok = dev.trainStepDevice(xd, dyd, 1e-3f, 0.9f, 1e-8f, 0.0f, false);
        }
        const std::size_t up = RL::gpu::host_vector_upload_count();
        const long long s1 = dev.vectorSyncCount();
        std::printf("  [7] 连跑 2 步：主机指针上传=%zu（期望 0）向量同步 %lld -> %lld\n", up, s0, s1);
        check(ok, "[7] 两步 trainStepDevice");
        check(up == 0, "[7] 训练步不重传小向量（A1 纪律）");
        check(s1 == s0, "[7] 小向量一次都不再上传");
    }
}

}  // namespace

int main()
{
    std::printf("==== 设备侧完整编码器 vs CPU (B4) ====\n");
    if (!RL::gpu::probe().available) {
        std::printf("[SKIP] 没有可用的 OpenCL 设备\n");
        return 0;
    }
    Cfg cfg;
    runParity(cfg, /*usePos=*/true, /*finalNorm=*/true, /*causal=*/false);
    runParity(cfg, /*usePos=*/false, /*finalNorm=*/true, /*causal=*/false);
    runParity(cfg, /*usePos=*/true, /*finalNorm=*/false, /*causal=*/true);
    std::printf("\n==== 结果: %d 通过 / %d 失败 ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
