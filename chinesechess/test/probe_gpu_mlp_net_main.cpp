/*
 * probe_gpu_mlp_net_main.cpp — 设备侧"层链调度器"（DeviceMLP）对照生产层链
 *
 * 目的：前面每一块（FC/MHA/TanhNorm/MoE/LN/GeLU/softmax）都单独验证过了，这一步验证
 * **把它们串起来的调度器**：给一张形状表（in → out + 激活），设备侧自动分配缓冲、
 * 前向/反向遍历、权重梯度留设备、优化器在设备侧跑。
 *
 * 覆盖的链（都是 PPO 里真实存在的东西）：
 *   [A] actor 策略头  : 1710 → 64 (Tanh) → 8100 (Softmax)
 *   [B] 混合激活链    : 1710 → 360 (GeLU) → 360 (Tanh) → 64 (Linear)
 * 参考实现 = 生产层 `Layer<Tanh>` / `Layer<Softmax>` / `Layer<Gelu>` / `Layer<Linear>`
 * 逐样本 forward/backward + 同参数 RMSProp；比较 o / dX / 各层 gW·gB / 2 步后的权重。
 *
 * 运行: cmake --build <build> --target probe_gpu_mlp_net && <build>\probe_gpu_mlp_net.exe
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "rl/gpu/mlp.hpp"
#include "rl/layer.h"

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

constexpr std::size_t S = 64;
constexpr float kLr = 1e-3f, kRho = 0.99f, kEps = 1e-8f;
constexpr int kSteps = 2;

struct Case
{
    const char *name;
    std::vector<std::size_t> dims;      /* 1710, 64, 8100 … */
    std::vector<gpu::Act> acts;         /* 每层的激活（长度 = dims.size()-1） */
};

std::shared_ptr<iLayer> makeLayer(const Case &c, std::size_t i)
{
    const std::size_t in = c.dims[i], out = c.dims[i + 1];
    switch (c.acts[i]) {
    case gpu::Act::Linear:  return Layer<Linear>::_(in, out, true, true);
    case gpu::Act::Tanh:    return Layer<Tanh>::_(in, out, true, true);
    case gpu::Act::Gelu:    return Layer<Gelu>::_(in, out, true, true);
    case gpu::Act::Softmax: return Layer<Softmax>::_(in, out, true, true);
    default:                return nullptr;
    }
}

struct LayerVals
{
    std::vector<float> w, b, gw, gb;
};

struct CaseResult
{
    std::vector<float> out, dX;
    std::vector<LayerVals> vals;   /* 每层的 w/b（更新后）与 gW/gB（最后一步） */
    std::vector<std::vector<float>> acts;   /* 每层的输出（最后一步，[S][out]） */
    double ms = 0.0;
};

/* CPU：按生产层的语义逐样本 forward/backward，累积 gW/gB，跑 kSteps 步 RMSProp。
   初始权重由调用方给（保证与设备侧同一份）。 */
CaseResult runCpu(const Case &c, const std::vector<float> &x, const std::vector<float> &e,
                  const std::vector<LayerVals> &init)
{
    const std::size_t L = c.dims.size() - 1;
    std::vector<std::shared_ptr<iLayer>> layers;
    for (std::size_t i = 0; i < L; i++) {
        layers.push_back(makeLayer(c, i));
        iFcLayer *fc = dynamic_cast<iFcLayer *>(layers[i].get());
        for (std::size_t k = 0; k < init[i].w.size(); k++) { fc->w[k] = init[i].w[k]; }
        for (std::size_t k = 0; k < init[i].b.size(); k++) { fc->b[k] = init[i].b[k]; }
        /* 播种二阶矩：RMSProp 冷启动(v=0)时更新量是 lr·sign(g)，g≈0 的格子会因末位差异
           翻转符号（V13 记过）。两边都播 v0=1e4 ⇒ 权重更新变成可比的确定量。 */
        for (std::size_t k = 0; k < fc->v.w.numel(); k++) { fc->v.w[k] = 1e4f; }
        for (std::size_t k = 0; k < fc->v.b.numel(); k++) { fc->v.b[k] = 1e4f; }
    }
    CaseResult r;
    r.out.assign(S * c.dims.back(), 0.0f);
    r.dX.assign(S * c.dims.front(), 0.0f);

    const double t0 = nowMs();
    for (int step = 0; step < kSteps; step++) {
        for (std::size_t s = 0; s < S; s++) {

            std::vector<Tensor> inputs;
            Tensor cur((int)c.dims.front(), 1);
            for (std::size_t i = 0; i < c.dims.front(); i++) { cur[i] = x[s * c.dims.front() + i]; }
            inputs.push_back(cur);
            for (std::size_t i = 0; i < L; i++) { inputs.push_back(layers[i]->forward(inputs.back())); }
            if (step == kSteps - 1) {
                for (std::size_t i = 0; i < c.dims.back(); i++) {
                    r.out[s * c.dims.back() + i] = inputs[L][i];
                }
                if (r.acts.empty()) { r.acts.assign(L, std::vector<float>(S * c.dims.back(), 0.0f)); }
                for (std::size_t i = 0; i < L; i++) { r.acts[i].resize(S * c.dims[i + 1]); }
                for (std::size_t i = 0; i < L; i++) {
                    for (std::size_t k = 0; k < c.dims[i + 1]; k++) {
                        r.acts[i][s * c.dims[i + 1] + k] = inputs[i + 1][k];
                    }
                }
            }
            Tensor d((int)c.dims.back(), 1);
            for (std::size_t i = 0; i < c.dims.back(); i++) { d[i] = e[s * c.dims.back() + i]; }
            /* ⚠ ei 的形状必须是"这一层的输入维"，不能拿上一层的输出缓冲复用：
               第一版把一个 8100 长的缓冲当 64 维的 ei 传进去，`MM::kikj` 按 ei 的长度
               去索引 w 的行 ⇒ 越界（当场 fail-fast 0xC0000409）。 */
            for (std::size_t i = L; i-- > 0;) {
                layers[i]->e = d;
                Tensor dIn((int)c.dims[i], 1);
                dIn.fill(0.0f);
                layers[i]->backward(inputs[i], dIn);
                d = std::move(dIn);
            }
            if (step == kSteps - 1) {
                for (std::size_t i = 0; i < c.dims.front(); i++) {
                    r.dX[s * c.dims.front() + i] = d[i];
                }
            }
        }
        if (step == kSteps - 1) {
            r.vals.resize(L);
            for (std::size_t i = 0; i < L; i++) {
                iFcLayer *fc = dynamic_cast<iFcLayer *>(layers[i].get());
                r.vals[i].gw.assign(c.dims[i] * c.dims[i + 1], 0.0f);
                r.vals[i].gb.assign(c.dims[i + 1], 0.0f);
                for (std::size_t k = 0; k < r.vals[i].gw.size(); k++) { r.vals[i].gw[k] = fc->g.w[k]; }
                for (std::size_t k = 0; k < r.vals[i].gb.size(); k++) { r.vals[i].gb[k] = fc->g.b[k]; }
            }
        }
        for (std::size_t i = 0; i < L; i++) { layers[i]->RMSProp(kLr, kRho, 0.0f, false); }
    }
    for (std::size_t i = 0; i < L; i++) {
        iFcLayer *fc = dynamic_cast<iFcLayer *>(layers[i].get());
        std::vector<float> w(c.dims[i] * c.dims[i + 1]), b(c.dims[i + 1]);
        for (std::size_t k = 0; k < w.size(); k++) { w[k] = fc->w[k]; }
        for (std::size_t k = 0; k < b.size(); k++) { b[k] = fc->b[k]; }
        r.vals[i].w = w;
        r.vals[i].b = b;
    }
    r.ms = nowMs() - t0;
    return r;
}

bool runCase(const Case &c, int &fails)
{
    const std::size_t L = c.dims.size() - 1;
    std::printf("\n  [%s] ", c.name);
    for (std::size_t i = 0; i < c.dims.size(); i++) {
        std::printf("%zu %s", c.dims[i], i + 1 < c.dims.size() ? "→" : "");
    }
    std::printf("（batch %zu，%d 步 RMSProp）\n", S, kSteps);

    /* 初始权重：由模板形状生成，CPU 与 GPU 用同一份 */
    std::mt19937 rng(90210u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<LayerVals> init(L);
    for (std::size_t i = 0; i < L; i++) {
        init[i].w.resize(c.dims[i] * c.dims[i + 1]);
        init[i].b.resize(c.dims[i + 1]);
        /* 按 fan-in 缩放：与生产层 `scaleFcInit` 同量级，避免 softmax 一开局就 one-hot */
        const float sc = 1.0f / std::sqrt((float)c.dims[i]);
        for (auto &v : init[i].w) { v = sc * uni(rng); }
        for (auto &v : init[i].b) { v = 0.1f * sc * uni(rng); }
    }
    std::vector<float> x(S * c.dims.front()), e(S * c.dims.back());
    for (auto &v : x) { v = 0.5f * uni(rng); }
    for (auto &v : e) { v = 0.1f * uni(rng); }

    const CaseResult cpu = runCpu(c, x, e, init);

    /* ---- 设备侧 ---- */
    gpu::DeviceMLP mlp;
    std::vector<gpu::LayerSpec> spec;
    for (std::size_t i = 0; i < L; i++) {
        spec.push_back({c.dims[i], c.dims[i + 1], c.acts[i], true});
    }
    bool ok = mlp.build(spec, S);
    for (std::size_t i = 0; i < L && ok; i++) {
        ok = mlp.setWeights(i, init[i].w.data(), init[i].b.data());
    }
    gpu::GpuAct xa, ea, outa, dxa;
    ok = ok && xa.resize(S, c.dims.front()) && ea.resize(S, c.dims.back());
    ok = ok && outa.resize(S, c.dims.back()) && dxa.resize(S, c.dims.front());
    ok = ok && xa.upload(x.data()) && ea.upload(e.data());
    if (!ok) { std::printf("    建链/上传失败（%s）\n", mlp.last_error()); fails++; return false; }


    std::vector<LayerVals> devG(L);
    const double t0 = nowMs();
    for (int step = 0; step < kSteps && ok; step++) {
        ok = mlp.forward(xa, outa);
        ok = ok && dxa.zero() && mlp.backward(ea, dxa);
        if (step == kSteps - 1 && ok) {
            /* ⚠ 必须在 update() **之前**取梯度：update() 会把偏置梯度清零（与生产层的
               `RMSProp` 里 `g.zero()` 同义），晚一步读到的就是 0。 */
            for (std::size_t i = 0; i < L; i++) {
                devG[i].w.resize(c.dims[i] * c.dims[i + 1]);
                devG[i].b.resize(c.dims[i + 1]);
                devG[i].gw.resize(c.dims[i] * c.dims[i + 1]);
                devG[i].gb.resize(c.dims[i + 1]);
                ok = ok && mlp.readGrads(i, devG[i].gw.data(), devG[i].gb.data());
            }
        }
        ok = ok && mlp.update(kLr, kRho, kEps, 1e4f);
        if (!ok) { std::printf("    设备链第 %d 步失败（%s）\n", step, mlp.last_error()); fails++; return false; }
    }
    const double tGpu = nowMs() - t0;

    std::vector<float> outG(S * c.dims.back()), dxG(S * c.dims.front());
    ok = outa.download(outG.data()) && dxa.download(dxG.data());
    std::vector<LayerVals> dev = devG;
    for (std::size_t i = 0; i < L && ok; i++) {
        ok = mlp.readWeights(i, dev[i].w.data(), dev[i].b.data());
    }
    if (!ok) { std::printf("    回读失败\n"); fails++; return false; }

    /* 验证 preActivation 访问器：Linear 层的 pre 与 act 必须**逐位相同** */
    {
        const std::size_t last = L - 1;
        if (c.acts[last] == gpu::Act::Linear) {
            std::vector<float> preV(S * c.dims.back(), 0.0f), actV(S * c.dims.back(), 0.0f);
            const bool okP = mlp.preActivation(last).download(preV.data()) &&
                             mlp.activation(last).download(actV.data());
            std::printf("    preActivation 自检（Linear 末层）: 回读=%d | max|pre−act| = %.3e\n",
                        (int)okP, maxAbsDiff(preV, actV));
            if (!okP || maxAbsDiff(preV, actV) > 1e-6) { fails++; }
        }
    }
    auto report = [](const char *name, const std::vector<float> &ref, const std::vector<float> &got) {
        const double rms = rmsOf(ref);
        const double mad = maxAbsDiff(ref, got);
        const double nrm = rms > 0 ? mad / rms : mad;
        std::printf("    %-10s RMS %10.4g | max|Δ| %10.3e | max|Δ|/RMS %9.2e\n", name, rms, mad, nrm);
        return nrm;
    };

    double w = 0.0;
    w = std::max(w, report("o", cpu.out, outG));
    w = std::max(w, report("dX", cpu.dX, dxG));
    for (std::size_t i = 0; i < L; i++) {
        char nm[32];
        std::snprintf(nm, sizeof(nm), "L%zu act", i + 1);
        std::vector<float> actG(S * c.dims[i + 1]);
        if (!mlp.activation(i).download(actG.data())) { std::printf("    激活回读失败\n"); fails++; return false; }
        w = std::max(w, report(nm, cpu.acts[i], actG));
    }
    for (std::size_t i = 0; i < L; i++) {
        char nm[32];
        std::snprintf(nm, sizeof(nm), "L%zu gW", i + 1);
        w = std::max(w, report(nm, cpu.vals[i].gw, devG[i].gw));
        std::snprintf(nm, sizeof(nm), "L%zu gB", i + 1);
        w = std::max(w, report(nm, cpu.vals[i].gb, devG[i].gb));
        std::snprintf(nm, sizeof(nm), "L%zu W(2步)", i + 1);
        w = std::max(w, report(nm, cpu.vals[i].w, dev[i].w));
        std::snprintf(nm, sizeof(nm), "L%zu b(2步)", i + 1);
        w = std::max(w, report(nm, cpu.vals[i].b, dev[i].b));
    }
    std::printf("    耗时: CPU 逐样本 %.1f ms | GPU 批量 %.1f ms | 加速 %.2fx\n",
                cpu.ms, tGpu, cpu.ms / tGpu);
    const bool pass = w <= 2e-3;
    std::printf("    %s（最坏 max|Δ|/RMS = %.2e）\n", pass ? "通过" : "**超标**", w);
    if (!pass) { fails++; }
    return true;
}

}  // namespace

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== probe_gpu_mlp_net: 设备侧层链调度器（DeviceMLP）对照生产层链 ===\n");
    const gpu::DeviceInfo &di = gpu::probe();
    if (!di.available) {
        std::printf("  没有可用的 GPU 型 OpenCL 设备: %s\n", di.error ? di.error : "?");
        return 0;
    }
    std::printf("  设备: %s\n", di.name.c_str());

    std::vector<Case> cases = {
        {"A actor 头", {1710, 64, 8100}, {gpu::Act::Tanh, gpu::Act::Softmax}},
        {"B 混合激活", {1710, 360, 360, 64}, {gpu::Act::Gelu, gpu::Act::Tanh, gpu::Act::Linear}},
    };
    int fails = 0;
    for (const Case &c : cases) { runCase(c, fails); }
    std::printf("\n  结果: %s\n", fails == 0 ? "全部通过" : "有失败项");
    return fails == 0 ? 0 : 1;
}
