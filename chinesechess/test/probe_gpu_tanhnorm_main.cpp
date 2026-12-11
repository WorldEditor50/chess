/*
 * probe_gpu_tanhnorm_main.cpp — 设备侧 TanhNorm<Sigmoid>（TB expert 的高频小层）
 *
 * 参考实现就是生产层 `RL::TanhNorm<RL::Sigmoid>`（rl/layer.h:911），不是重写一遍公式：
 *   forward : o1 = W·x;  o1 *= r;  o2 = tanh(o1);  o = sigmoid(o2 + b)
 *   backward: d1 = sigmoid'(o)·e;  dL = r·tanh'(o2)·d1;
 *             ei = Wᵀ·dL;  g.w += dL·xᵀ;  g.b += d1
 *
 * GPU 侧把 W·x 复用 `gemm_batch_acc`，逐元素两段用 `tanhnorm_act` / `tanhnorm_grad`，
 * bias 梯度用 `col_sum`，权重梯度用 `gemm_batch_t_acc`，输入梯度用 `gemm_batch_x_acc`
 * ⇒ 一个 360 维的小层在设备上只多 **2 次内核启动**，没有逐维往返。
 *
 * 形状：batch = 64 个样本，inputDim = 1710（TB 的 dk²=360? 见 ppo.h 的 TB<15,360>：h=360），
 * outputDim = 360 —— 与 `TanhNorm<Sigmoid>::_(hiddenDim, hiddenDim)` 同量级。
 *
 * 运行: cmake --build <build> --target probe_gpu_tanhnorm && <build>\probe_gpu_tanhnorm.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/gpu/backend.hpp"
#include "rl/layer.h"

using namespace RL;

static double nowMs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::milli>(steady_clock::now() - t0).count();
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_tanhnorm: 设备侧 TanhNorm<Sigmoid>（对照生产层实现） ===\n");

    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    const std::size_t S = 64, IN = 1710, OUTN = 360;
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);

    /* 生产层作为参考实现 */
    TanhNorm<Sigmoid> layer(IN, OUTN, true, true);
    const float r = layer.r;
    std::vector<float> wc(OUTN * IN), bc(OUTN), xh(S * IN), eh(S * OUTN);
    for (std::size_t i = 0; i < wc.size(); i++) { wc[i] = uni(rng); }
    for (auto &v : bc) { v = uni(rng); }
    for (auto &v : xh) { v = uni(rng); }
    for (auto &v : eh) { v = 0.1f * uni(rng); }
    std::copy(wc.begin(), wc.end(), layer.w.data());   /* v1: layer.w.begin() 是裸指针 */
    std::copy(bc.begin(), bc.end(), layer.b.data());

    /* ---- CPU 参考：逐样本走生产层的 forward/backward ---- */
    std::vector<float> oc(S * OUTN, 0.0f), eic(S * IN, 0.0f);
    std::vector<float> gwc(OUTN * IN, 0.0f), gbc(OUTN, 0.0f);
    const double tCpu0 = nowMs();
    for (std::size_t s = 0; s < S; s++) {
        Tensor xs(IN, 1);
        Tensor es(OUTN, 1);
        for (std::size_t i = 0; i < IN; i++) { xs[i] = xh[s * IN + i]; }
        for (std::size_t i = 0; i < OUTN; i++) { es[i] = eh[s * OUTN + i]; }
        const Tensor &o = layer.forward(xs);
        for (std::size_t i = 0; i < OUTN; i++) { oc[s * OUTN + i] = o[i]; }
        layer.e = es;
        Tensor ei(IN, 1);
        layer.backward(xs, ei);
        for (std::size_t i = 0; i < IN; i++) { eic[s * IN + i] = ei[i]; }
    }
    for (std::size_t i = 0; i < gwc.size(); i++) { gwc[i] = layer.g.w[i]; }
    for (std::size_t i = 0; i < gbc.size(); i++) { gbc[i] = layer.g.b[i]; }
    const double tCpu = nowMs() - tCpu0;

    /* ---- GPU：同一组权重/输入/上游梯度 ---- */
    gpu::GpuMatrix W;
    if (!W.set(wc.data(), OUTN, IN)) {
        std::printf("  权重上传失败\n");
        return 1;
    }
    gpu::GpuAct xa, o1a, o2a, oa, ea, dLa, d1a, dxa;
    bool ok = xa.resize(S, IN) && o1a.resize(S, OUTN) && o2a.resize(S, OUTN) && oa.resize(S, OUTN) &&
              ea.resize(S, OUTN) && dLa.resize(S, OUTN) && d1a.resize(S, OUTN) && dxa.resize(S, IN);
    ok = ok && xa.upload(xh.data()) && ea.upload(eh.data());
    if (!ok) {
        std::printf("  GpuAct 分配/上传失败\n");
        return 1;
    }

    std::vector<float> og(S * OUTN, 0.0f), eig(S * IN, 0.0f), gwg(OUTN * IN, 0.0f), gbg(OUTN, 0.0f);
    const double tGpu0 = nowMs();
    ok = o1a.zero() && W.gemm_batch_acc(xa, o1a);
    ok = ok && W.tanhnorm_act(o1a, bc.data(), o2a, oa, r);
    ok = ok && W.tanhnorm_grad(o2a, oa, ea, dLa, d1a, r);
    ok = ok && dxa.zero() && W.gemm_batch_x_acc(dLa, dxa);
    ok = ok && W.gemm_batch_t_acc(dLa, xa);
    ok = ok && W.col_sum(d1a, gbg.data());
    ok = ok && oa.download(og.data()) && dxa.download(eig.data()) && W.read_grad(gwg.data());
    const double tGpu = nowMs() - tGpu0;
    if (!ok) {
        std::printf("  GPU 链失败（%s）\n", W.last_error() ? W.last_error() : "?");
        return 1;
    }

    auto rel = [](double ref, double got) { return std::fabs(ref - got) / (1.0 + std::fabs(ref)); };
    double wO = 0.0, wEi = 0.0, wW = 0.0, wB = 0.0;
    for (std::size_t i = 0; i < oc.size(); i++) { wO = std::max(wO, rel(oc[i], og[i])); }
    for (std::size_t i = 0; i < eic.size(); i++) { wEi = std::max(wEi, rel(eic[i], eig[i])); }
    for (std::size_t i = 0; i < gwc.size(); i++) { wW = std::max(wW, rel(gwc[i], gwg[i])); }
    for (std::size_t i = 0; i < gbc.size(); i++) { wB = std::max(wB, rel(gbc[i], gbg[i])); }

    std::printf("\n  TanhNorm<Sigmoid> %zu -> %zu，batch=%zu（r=%.6f）\n", IN, OUTN, S, (double)r);
    std::printf("  数值对照: o %.2e | ei %.2e | g.w %.2e | g.b %.2e\n", wO, wEi, wW, wB);
    const bool pass = wO <= 2e-3 && wEi <= 2e-3 && wW <= 2e-3 && wB <= 2e-3;
    std::printf("  %s\n", pass ? "…等价性通过（容差 2e-3）" : "…**等价性超标**");
    std::printf("  耗时: CPU 逐样本 %.2f ms | GPU 批量 %.2f ms | 加速 %.2fx\n",
                tCpu, tGpu, tCpu / tGpu);
    std::printf("  注: GPU 侧只多 2 次元素级内核启动（act/grad）+ 1 次 col_sum，没有逐维往返。\n");
    return pass ? 0 : 1;
}
