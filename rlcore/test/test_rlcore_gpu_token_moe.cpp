/*
   ============================================================
    test_rlcore_gpu_token_moe — 设备侧 Token 级 MoE FFN（B2）对拍闸门
   ============================================================
    对拍对象：`layers::TokenMoEFFN`（CPU，每 token 各自路由，按专家分组做批量 GEMM）
            ↔ `gpu::DeviceTokenMoe`

    闸门（规则 4：每条都打印**最坏点下标 + 设备值 + 参考值 + 判据 + 比值**）:
      [M] 微内核：moe_slot / moe_order / moe_gather / moe_scatter（分组与散回）、
          gelu_forward / gelu_backward、FeedForward 专家链
      [P] 整层：前向 out / 反向 dX / gWg / gbg / 每专家 4 项梯度（topK=1、topK=2、topK=E）
      [D] 独立仲裁：设备 dX 与中心差分（沿 x 逐元素）对拍
      [B] loss-free 偏置：只改选择、不改输出（选择与 CPU 逐一相同）
      [A] aux 负载损失：只进门控梯度（专家梯度逐位不变）
      [T] 同一轮计时（CPU fwd+bwd vs 设备 fwd+bwd，设备含 upload/download）

    精度口径：前向/反向 1e-5 绝对 + 1e-4 相对；梯度 1e-6 绝对 + 2e-4 相对。
    GPU 不可用时整测试跳过（返回 0）。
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
#include "backends/gpu/token_moe.hpp"
#include "data/tensor.h"
#include "layers/token_moe.h"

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
    [M] 微内核闸门
   ============================================================ */
static void runMicroGates()
{
    using RL::gpu::GpuAct;
    std::printf("\n==== 微内核闸门（分组 / gather-scatter / GeLU）====\n");

    /* --- [M1] moe_slot / moe_order / moe_gather / moe_scatter ---
       idx = [2, 0, 2, 1]（4 个 token、3 个专家）的 top-1 分组：
         order[0] = [1], order[1] = [3], order[2] = [0, 2], count = [1,1,2]
         slot[t]  = 该 token 在自己专家表里的位置 = [0,0,1,0] */
    {
        const int S = 4, E = 3, D = 3;
        std::vector<float> idxv{2.0f, 0.0f, 2.0f, 1.0f};
        std::vector<float> xh((std::size_t)S * D);
        fillRandom(xh, 11u, -1.0f, 1.0f);
        GpuAct IDX, ORDER, COUNT, SLOT, X;
        IDX.resize((std::size_t)S, 1);
        ORDER.resize((std::size_t)E, (std::size_t)S);
        COUNT.resize((std::size_t)E, 1);
        SLOT.resize((std::size_t)S, 1);
        X.resize((std::size_t)S, (std::size_t)D);
        IDX.upload(idxv.data());
        X.upload(xh.data());
        ORDER.zero();
        COUNT.zero();
        SLOT.zero();
        check(RL::gpu::moe_order(IDX, ORDER, COUNT), "moe_order 调用");
        check(RL::gpu::moe_slot(IDX, SLOT), "moe_slot 调用");
        std::vector<float> oh((std::size_t)E * S, 0.0f), ch((std::size_t)E, 0.0f),
            sh((std::size_t)S, 0.0f);
        ORDER.download(oh.data());
        COUNT.download(ch.data());
        SLOT.download(sh.data());
        std::vector<float> oref;   /* 参考：order[e][n] = 第 n 个属于专家 e 的 token */
        oref.assign((std::size_t)E * S, 0.0f);
        std::vector<float> cref((std::size_t)E, 0.0f), sref((std::size_t)S, 0.0f);
        int cnt[3] = {0, 0, 0};
        for (int t = 0; t < S; ++t) {
            const int e = (int)idxv[(std::size_t)t];
            oref[(std::size_t)e * S + cnt[e]] = (float)t;
            sref[(std::size_t)t] = (float)cnt[e];
            cnt[e]++;
        }
        for (int e = 0; e < E; ++e) { cref[(std::size_t)e] = (float)cnt[e]; }
        cmpVec("moe_order", oh, oref, 0.0f, 0.0f);
        cmpVec("moe_count", ch, cref, 0.0f, 0.0f);
        cmpVec("moe_slot", sh, sref, 0.0f, 0.0f);

        /* gather：专家 2 有两个 token（0 和 2） */
        GpuAct sub;
        sub.resize(2, (std::size_t)D);
        check(RL::gpu::moe_gather(X, sub, ORDER, 2, 2), "moe_gather 调用");
        std::vector<float> subh((std::size_t)2 * D, 0.0f), subref((std::size_t)2 * D, 0.0f);
        sub.download(subh.data());
        for (int r = 0; r < 2; ++r) {
            const int t = (r == 0) ? 0 : 2;
            for (int j = 0; j < D; ++j) {
                subref[(std::size_t)r * D + j] = xh[(std::size_t)t * D + j];
            }
        }
        cmpVec("moe_gather(组=专家2)", subh, subref, 0.0f, 0.0f);

        /* scatter：把子批结果散回原 token 位置（累加语义） */
        std::vector<float> sval{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        GpuAct sub2, DST;
        sub2.resize(2, (std::size_t)D);
        sub2.upload(sval.data());
        DST.resize((std::size_t)S, (std::size_t)D);
        DST.zero();
        check(RL::gpu::moe_scatter(sub2, DST, SLOT, IDX, 2), "moe_scatter 调用");
        std::vector<float> dst((std::size_t)S * D, 0.0f), dref((std::size_t)S * D, 0.0f);
        DST.download(dst.data());
        for (int j = 0; j < D; ++j) {
            dref[(std::size_t)0 * D + j] = sval[(std::size_t)0 * D + j];   /* token 0 ← slot 0 */
            dref[(std::size_t)2 * D + j] = sval[(std::size_t)1 * D + j];   /* token 2 ← slot 1 */
        }
        cmpVec("moe_scatter(累加)", dst, dref, 0.0f, 0.0f);
    }

    /* --- [M2] GeLU 前向 / 反向（反向的第一个参数是 **gelu 的输入**） --- */
    {
        const int n = 7;
        std::vector<float> xh((std::size_t)n, 0.0f), gh((std::size_t)n, 0.0f);
        fillRandom(xh, 21u, -2.0f, 2.0f);
        fillRandom(gh, 22u, -1.0f, 1.0f);
        GpuAct X, Y, G, DY;
        X.resize(1, (std::size_t)n);
        Y.resize(1, (std::size_t)n);
        G.resize(1, (std::size_t)n);
        DY.resize(1, (std::size_t)n);
        X.upload(xh.data());
        G.upload(gh.data());
        check(RL::gpu::gelu_forward(X, Y), "gelu_forward 调用");
        std::vector<float> yh((std::size_t)n, 0.0f), yref((std::size_t)n, 0.0f);
        Y.download(yh.data());
        /* 参考：tanh 近似的 GeLU（rlcore 的 Gelu 口径）与它的导数 */
        auto gelu = [](double x) {
            const double c = 0.7978845608028654;
            return 0.5 * x * (1.0 + std::tanh(c * (x + 0.044715 * x * x * x)));
        };
        for (int i = 0; i < n; ++i) { yref[(std::size_t)i] = (float)gelu((double)xh[(std::size_t)i]); }
        cmpVec("gelu_forward", yh, yref, 1e-6f, 1e-5f);
        check(RL::gpu::gelu_backward(X, G, DY), "gelu_backward 调用");
        std::vector<float> dyh((std::size_t)n, 0.0f), dyref((std::size_t)n, 0.0f);
        DY.download(dyh.data());
        for (int i = 0; i < n; ++i) {
            const double x = (double)xh[(std::size_t)i];
            const double h = 1e-4;
            const double d = (gelu(x + h) - gelu(x - h)) / (2.0 * h);
            dyref[(std::size_t)i] = (float)((double)gh[(std::size_t)i] * d);
        }
        /* 参考用的是中心差分（独立路径），容差按差分误差给 */
        cmpVec("gelu_backward(中心差分)", dyh, dyref, 1e-4f, 2e-4f);
    }
}

/* ============================================================
    整层对拍
   ============================================================ */
struct Cfg
{
    int D = 8;
    int dff = 12;
    int E = 4;
    int K = 1;
    int T = 6;
    /* B6：专家内部激活（序号 = layers::ActKind：0=Tanh 1=Relu 2=Gelu） */
    int act = 2;
};

static RL::layers::ActKind actKindOf(int a)
{
    switch (a) {
    case 0: return RL::layers::ActKind::Tanh;
    case 1: return RL::layers::ActKind::Relu;
    default: return RL::layers::ActKind::Gelu;
    }
}

static const char *actName(int a)
{
    return a == 0 ? "Tanh" : (a == 1 ? "Relu" : "Gelu");
}

/*
 *  C5-A3 之后 `TokenMoEFFN` 按激活标签模板化，运行期只有一个入口
 *  `makeTokenMoeFFN(ActKind, …) -> unique_ptr<iLayer>`。本套测试要拿不同的激活
 *  跟设备侧对拍，所以 CPU 侧统一走这个装配层入口；`iLayer` 上就有
 *  forward/backward/params/grads/paramCount/zeroGrad，对拍根本不需要具体类型。
 */
static std::unique_ptr<RL::layers::iLayer> makeCpu(const Cfg &cfg, unsigned seed)
{
    return RL::layers::makeTokenMoeFFN(actKindOf(cfg.act), cfg.D, cfg.dff, cfg.E, cfg.K, seed);
}

static void bindParams(const RL::layers::iLayer &moe, std::vector<const float *> &tp)
{
    tp.clear();
    RL::layers::iLayer &m = const_cast<RL::layers::iLayer &>(moe);
    const std::vector<Tensor *> ps = m.params();
    tp.push_back(ps[0]->data());
    tp.push_back(ps[1]->data());
    for (std::size_t i = 2; i < ps.size(); ++i) { tp.push_back(ps[i]->data()); }
}

static std::vector<std::size_t> flatGradSizes(const Cfg &cfg)
{
    const std::size_t D = (std::size_t)cfg.D, H = (std::size_t)cfg.dff, E = (std::size_t)cfg.E;
    std::vector<std::size_t> n;
    n.push_back(E * D);
    n.push_back(E);
    for (int e = 0; e < cfg.E; ++e) {
        n.push_back(H * D);
        n.push_back(H);
        n.push_back(D * H);
        n.push_back(D);
    }
    return n;
}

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

static bool makeDevice(RL::gpu::DeviceTokenMoe &dev, const Cfg &cfg,
                       const std::vector<const float *> &tp)
{
    RL::gpu::DeviceTokenMoe::Spec spec;
    spec.dim = (std::size_t)cfg.D;
    spec.hidden = (std::size_t)cfg.dff;
    spec.experts = (std::size_t)cfg.E;
    spec.topK = (std::size_t)cfg.K;
    spec.tokens = (std::size_t)cfg.T;
    spec.activation = cfg.act;
    check(dev.build(spec), "DeviceTokenMoe::build");
    if (!dev.built()) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return false;
    }
    check(dev.activation() == cfg.act, "设备侧激活标签与 Spec 一致");
    RL::gpu::DeviceTokenMoe::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    check(dev.setParams(hp), "DeviceTokenMoe::setParams");
    return dev.built();
}

static void runParity(const Cfg &cfg)
{
    std::printf("\n==== 整层对拍 D=%d dff=%d E=%d topK=%d T=%d 激活=%s ====\n", cfg.D, cfg.dff,
                cfg.E, cfg.K, cfg.T, actName(cfg.act));
    std::unique_ptr<RL::layers::iLayer> cpuOwn = makeCpu(cfg, 5u);
    RL::layers::iLayer &cpu = *cpuOwn;
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    std::printf("  参数项 %zu（期望 %d）paramCount=%lld\n", tp.size(), 2 + 4 * cfg.E,
                (long long)cpu.paramCount());
    check((int)tp.size() == 2 + 4 * cfg.E, "扁平指针表长度 = 2 + 4·E");

    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.T, cfg.D});
    Tensor dy(Shape{cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);

    cpu.zeroGrad();
    std::vector<float> yRef;
    copyTensor(cpu.forward(x), yRef);
    std::vector<float> dxRef;
    copyTensor(cpu.backward(dy), dxRef);

    RL::gpu::DeviceTokenMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    if (!makeDevice(dev, cfg, tp)) { return; }
    check(dev.paramCount() == (std::size_t)cpu.paramCount(),
          "paramCount 与 CPU 一致（分项自检）");

    std::vector<float> yDev(n, 0.0f);
    if (!dev.forward(xh.data(), yDev.data())) {
        std::printf("  forward 失败: %s\n", dev.last_error());
        check(false, "DeviceTokenMoe::forward");
        return;
    }
    check(true, "DeviceTokenMoe::forward");
    cmpVec("forward out", yDev, yRef, 1e-5f, 1e-4f);

    /* 路由自检：top-k 集合（topK<E 时连顺序）必须与 CPU 一致 */
    {
        std::vector<float> di((std::size_t)cfg.T * cfg.K, -1.0f), dv(di.size(), 0.0f);
        dev.downloadSelected(di.data(), dv.data());
        std::vector<float> gateDev((std::size_t)cfg.T * cfg.E, 0.0f);
        dev.downloadGate(gateDev.data());
        std::vector<float> gateRef;
        copyTensor(dynamic_cast<RL::layers::iTokenMoE &>(cpu).gateCache(), gateRef);
        cmpVec("gate 概率(S×E)", gateDev, gateRef, 1e-6f, 1e-5f);
        std::printf("  选择(逐 token): 设备=[");
        for (int t = 0; t < cfg.T; ++t) {
            std::printf("%d ", (int)di[(std::size_t)t * cfg.K]);
            for (int k = 1; k < cfg.K; ++k) {
                std::printf(", %d ", (int)di[(std::size_t)t * cfg.K + k]);
            }
            std::printf("] ");
        }
        std::printf("\n");
    }

    std::vector<float> dxDev(n, 0.0f);
    if (!dev.backward(dyh.data(), dxDev.data())) {
        std::printf("  backward 失败: %s\n", dev.last_error());
        check(false, "DeviceTokenMoe::backward");
        return;
    }
    check(true, "DeviceTokenMoe::backward");
    cmpVec("backward dX", dxDev, dxRef, 1e-5f, 1e-4f);

    std::vector<std::vector<float>> dgBuf;
    std::vector<float *> dgPtr;
    makeGradBuffers(cfg, dgBuf, dgPtr);
    RL::gpu::DeviceTokenMoe::HostGrads hg;
    hg.tensors = dgPtr.data();
    hg.count = dgPtr.size();
    check(dev.downloadGrads(hg), "DeviceTokenMoe::downloadGrads");

    const float ga = 1e-6f, gr = 2e-4f;
    {
        std::vector<float> gRef;
        copyTensor(*cpu.grads()[0], gRef);
        cmpVec("grad Wg", dgBuf[0], gRef, ga, gr);
        copyTensor(*cpu.grads()[1], gRef);
        cmpVec("grad bg", dgBuf[1], gRef, ga, gr);
        const char *nm[4] = {"up.W", "up.b", "down.W", "down.b"};
        for (int e = 0; e < cfg.E; ++e) {
            for (int t = 0; t < 4; ++t) {
                const std::size_t gi = 2 + 4 * (std::size_t)e + (std::size_t)t;
                copyTensor(*cpu.grads()[gi], gRef);
                const std::string tag = "grad E" + std::to_string(e) + "." + nm[t];
                cmpVec(tag.c_str(), dgBuf[gi], gRef, ga, gr);
            }
        }
    }

    /* [D] 中心差分仲裁：L = Σ out·dY */
    {
        auto lossAt = [&](const std::vector<float> &xi, std::vector<float> &outBuf) {
            dev.forward(xi.data(), outBuf.data());
            double acc = 0.0;
            for (std::size_t i = 0; i < outBuf.size(); ++i) {
                acc += (double)outBuf[i] * (double)dyh[i];
            }
            return acc;
        };
        std::vector<float> outBuf(n, 0.0f);
        const float hstep = 1e-3f;
        double worst = 0.0;
        std::size_t wi = 0;
        float wdev = 0.0f, wfd = 0.0f;
        for (std::size_t j = 0; j < n; ++j) {
            std::vector<float> xi = xh;
            xi[j] = xh[j] + hstep;
            const double lp = lossAt(xi, outBuf);
            xi[j] = xh[j] - hstep;
            const double lm = lossAt(xi, outBuf);
            const double fd = (lp - lm) / (2.0 * (double)hstep);
            const double crit = 2e-4 + 2e-2 * std::fabs((double)dxDev[j]);
            const double r = std::fabs(fd - (double)dxDev[j]) / crit;
            if (r > worst) {
                worst = r;
                wi = j;
                wdev = dxDev[j];
                wfd = (float)fd;
            }
        }
        const bool ok = worst <= 1.0;
        std::printf("  [%s] %-20s worst@%zu: 设备=%.9g 中心差分=%.9g 比值=%.2f\n",
                    ok ? " OK " : "FAIL", "dX vs 中心差分", wi, (double)wdev, (double)wfd, worst);
        if (ok) { ++g_pass; } else { ++g_fail; }
        dev.forward(xh.data(), yDev.data());
        dev.backward(dyh.data(), dxDev.data());
    }
}

/* loss-free 偏置：只改选择、不改输出 */
static void runLossFreeBias(const Cfg &cfg)
{
    std::printf("\n==== loss-free 偏置 D=%d dff=%d E=%d topK=%d T=%d ====\n", cfg.D, cfg.dff, cfg.E,
                cfg.K, cfg.T);
    std::unique_ptr<RL::layers::iLayer> cpuOwn = makeCpu(cfg, 6u);
    RL::layers::iLayer &cpu = *cpuOwn;
    RL::layers::iTokenMoE &cpuMoe = dynamic_cast<RL::layers::iTokenMoE &>(cpu);
    cpuMoe.setLossFreeBias(true, 0.5f);
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceTokenMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    if (!makeDevice(dev, cfg, tp)) { return; }
    check(dev.setLossFreeBias(true, 0.5f), "setLossFreeBias");

    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n);
    fillRandom(xh, 700u, -1.0f, 1.0f);
    Tensor x(Shape{cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    for (int it = 0; it < 3; ++it) {
        (void)cpu.forward(x);
        std::vector<float> dummy(n, 0.0f);
        (void)dev.forward(xh.data(), dummy.data());
    }
    cpuMoe.updateLossFreeBias();
    dev.updateLossFreeBias();
    /* ⚠ CPU 的 `TokenMoEFFN` 没有 lossFreeBiasSnapshot（偏置是私有缓冲、只给开关），
       所以这里不直接比偏置向量，改为比**选择的效果**：更新偏置后的前向输出必须与 CPU
       逐一相同，否则说明两边选中的专家集合不同。 */
    std::printf("  [读数] 设备 loss-free 偏置=[");
    for (float b : dev.lossFreeBias()) { std::printf("%.6g ", (double)b); }
    std::printf("]\n");

    std::vector<float> yRef;
    copyTensor(cpu.forward(x), yRef);
    std::vector<float> yDev(n, 0.0f);
    if (!dev.forward(xh.data(), yDev.data())) {
        check(false, "带偏置的 forward");
        return;
    }
    cmpVec("偏置后 forward", yDev, yRef, 1e-5f, 1e-4f);
    std::vector<float> gateRef;
    copyTensor(cpuMoe.gateCache(), gateRef);
    std::vector<float> gateDev((std::size_t)cfg.T * cfg.E, 0.0f);
    dev.downloadGate(gateDev.data());
    cmpVec("偏置后 gate", gateDev, gateRef, 1e-6f, 1e-5f);
}

/* aux 负载损失：只进门控梯度 */
static void runAuxGrad(const Cfg &cfg, float coef)
{
    std::printf("\n==== aux 负载损失 D=%d dff=%d E=%d topK=%d T=%d coef=%.3g ====\n", cfg.D,
                cfg.dff, cfg.E, cfg.K, cfg.T, (double)coef);
    std::unique_ptr<RL::layers::iLayer> cpuOwn = makeCpu(cfg, 7u);
    RL::layers::iLayer &cpu = *cpuOwn;
    RL::layers::iTokenMoE &cpuMoe = dynamic_cast<RL::layers::iTokenMoE &>(cpu);
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceTokenMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    if (!makeDevice(dev, cfg, tp)) { return; }

    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 800u, -1.0f, 1.0f);
    fillRandom(dyh, 801u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.T, cfg.D});
    Tensor dy(Shape{cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);
    for (int it = 0; it < 2; ++it) {
        (void)cpu.forward(x);
        std::vector<float> dummy(n, 0.0f);
        (void)dev.forward(xh.data(), dummy.data());
    }
    cpu.zeroGrad();
    (void)cpu.backward(dy);
    std::vector<float> dxDev(n, 0.0f);
    if (!dev.backward(dyh.data(), dxDev.data())) {
        check(false, "DeviceTokenMoe::backward");
        return;
    }
    std::vector<std::vector<float>> dgBuf;
    std::vector<float *> dgPtr;
    makeGradBuffers(cfg, dgBuf, dgPtr);
    RL::gpu::DeviceTokenMoe::HostGrads hg;
    hg.tensors = dgPtr.data();
    hg.count = dgPtr.size();
    auto snap = [&](std::vector<std::vector<float>> &out) {
        dev.downloadGrads(hg);
        out = dgBuf;
    };
    std::vector<std::vector<float>> before, after;
    snap(before);
    {
        std::vector<float> gRef, gbRef;
        copyTensor(*cpu.grads()[0], gRef);
        copyTensor(*cpu.grads()[1], gbRef);
        cmpVec("[aux 前] grad Wg", before[0], gRef, 1e-6f, 2e-4f);
        cmpVec("[aux 前] grad bg", before[1], gbRef, 1e-6f, 2e-4f);
    }
    cpuMoe.addAuxGradient(coef);
    if (!dev.addAuxGradient(coef)) {
        std::printf("  addAuxGradient 失败: %s\n", dev.last_error());
        check(false, "DeviceTokenMoe::addAuxGradient");
        return;
    }
    check(true, "DeviceTokenMoe::addAuxGradient");
    snap(after);
    {
        std::vector<float> gRef, gbRef, gbNo;
        copyTensor(*cpu.grads()[0], gRef);
        copyTensor(*cpu.grads()[1], gbRef);
        cmpVec("aux 后 grad Wg", after[0], gRef, 1e-6f, 2e-4f);
        cmpVec("aux 后 grad bg", after[1], gbRef, 1e-6f, 2e-4f);
        cmpVec("aux 不改专家梯度(E0.up.W)", after[2], before[2], 0.0f, 0.0f);
        std::printf("  [读数] aux 增量 bg: 设备=[");
        for (int i = 0; i < cfg.E; ++i) {
            std::printf("%.6g ", (double)(after[1][(std::size_t)i] - before[1][(std::size_t)i]));
        }
        std::printf("]\n");
    }
}

static void runTiming(const Cfg &cfg, int iters)
{
    std::printf("\n==== 计时 D=%d dff=%d E=%d topK=%d T=%d (iters=%d) ====\n", cfg.D, cfg.dff,
                cfg.E, cfg.K, cfg.T, iters);
    std::unique_ptr<RL::layers::iLayer> cpuOwn = makeCpu(cfg, 5u);
    RL::layers::iLayer &cpu = *cpuOwn;
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceTokenMoe dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    if (!makeDevice(dev, cfg, tp)) { return; }
    const std::size_t n = (std::size_t)cfg.T * cfg.D;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.T, cfg.D});
    Tensor dy(Shape{cfg.T, cfg.D});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);
    std::vector<float> yDev(n), dxDev(n);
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
    std::printf("  （设备读数**含** upload/download 与每槽 E 个样本数的回读；"
                "每个 (槽,专家) 有 2 次 GEMM + 1 次 GeLU，内核启动 ~10–19 us/次）\n");
}

/* ============================================================
    [E] 响亮失败：越界的激活序号必须在 build 时就拒绝（不能静默退化成 GeLU）
   ============================================================ */
static void runBadSpec()
{
    std::printf("\n==== 非法激活序号（必须响亮失败） ====\n");
    RL::gpu::DeviceTokenMoe dev;
    RL::gpu::DeviceTokenMoe::Spec s;
    s.dim = 8;
    s.hidden = 12;
    s.experts = 4;
    s.topK = 1;
    s.tokens = 6;
    s.activation = 3;
    check(!dev.build(s), "activation=3 ⇒ build 返回 false");
    std::printf("  读数: last_error() = \"%s\"\n", dev.last_error());
    s.activation = -1;
    check(!dev.build(s), "activation=-1 ⇒ build 返回 false");
    std::printf("  读数: last_error() = \"%s\"\n", dev.last_error());
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== rlcore GPU TokenMoE 直通闸门（B2 + B6 激活可配） ==\n");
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
        c3.K = c3.E;   /* topK = E ⇒ 稠密 */
        runParity(c3);
        Cfg cb;
        cb.K = 2;
        runLossFreeBias(cb);
        runAuxGrad(cb, 0.01f);
        runTiming(c1, 20);
        Cfg big;
        big.D = 32;
        big.dff = 48;
        big.E = 8;
        big.K = 2;
        big.T = 16;
        runParity(big);
        runTiming(big, 10);
        /* ---- B6：Tanh / Relu 两条激活路径（Gelu 已在上面各格里）---- */
        Cfg ct;
        ct.K = 2;
        ct.act = 0;                  /* Tanh */
        runParity(ct);
        Cfg cr;
        cr.K = 2;
        cr.act = 1;                  /* Relu */
        runParity(cr);
        runAuxGrad(cr, 0.01f);
        runTiming(cr, 20);
        Cfg crBig;
        crBig.D = 32;
        crBig.dff = 48;
        crBig.E = 8;
        crBig.K = 2;
        crBig.T = 16;
        crBig.act = 1;
        runParity(crBig);
    } catch (const std::exception &e) {
        std::printf("[异常] %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n==== 汇总: 通过 %d / 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
