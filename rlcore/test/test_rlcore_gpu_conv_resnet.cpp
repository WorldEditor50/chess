/*
   ============================================================
    test_rlcore_gpu_conv_resnet — 设备侧卷积残差骨干（B3）对拍闸门
   ============================================================
    对拍对象：`layers::ConvResNet`（CPU，默认 im2col + GEMM 快路径）
            ↔ `gpu::DeviceConvResNet`

    ⚠ 这条**不要求性能**：`backends/gpu/conv.h` 的 G1 轮已经量过"im2col 留在主机 +
      设备 GEMM"比 CPU 慢（4.5×/1.9×），本测试的计时段只是把这个结论再报一次。
    要求的是「数值正确 + 有设备直通 API」：每个卷积的矩阵乘与 tanh 走设备内核。

    闸门（规则 4：每条都打印**最坏点下标 + 设备值 + 参考值 + 判据 + 比值**）:
      [M] 微内核：`gemm_batch`/`gemm_batch_t`/`gemm_batch_x`（主机指针版）与
          `tanh_forward`/`tanh_backward` 对主机标量参考
      [P] 整层：前向 out / 反向 dX / conv1.W,b / 每个块 W,b / head.W,b
          （coordPlanes 开/关、额外平面注入、blocks=0、N=2 五种几何）
      [D] 独立仲裁：设备 dX 与中心差分（沿 x 逐元素）对拍
      [T] 同一轮计时（CPU fwd+bwd vs 设备 fwd+bwd）

    精度口径：设备 GEMM 的 fp32 累加可能被 FMA 融合 ⇒ 用 1e-5 绝对 + 1e-4 相对；
    梯度 1e-6 绝对 + 2e-4 相对。GPU 不可用时整测试跳过（返回 0）。
   ============================================================
*/
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "backends/gpu/backend.hpp"
#include "backends/gpu/conv_resnet.hpp"
#include "data/tensor.h"
#include "layers/conv_resnet.h"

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
    [M] 微内核闸门：卷积用到的三个主机指针版 GEMM + tanh
   ============================================================ */
static void runMicroGates()
{
    std::printf("\n==== 微内核闸门（gemm_batch / gemm_batch_t / gemm_batch_x / tanh）====\n");

    /* --- [M1] gemm_batch: Y(S,O) += X(S,K)·W(O,K)ᵀ --- */
    const int S = 5, K = 7, O = 4;
    std::vector<float> wh((std::size_t)O * K), xh((std::size_t)S * K);
    fillRandom(wh, 101u, -1.0f, 1.0f);
    fillRandom(xh, 102u, -1.0f, 1.0f);
    RL::gpu::GpuMatrix W;
    check(W.set(wh.data(), (std::size_t)O, (std::size_t)K), "gemm_batch 上传 W");
    std::vector<float> yh((std::size_t)S * O, 0.0f);
    check(W.gemm_batch(xh.data(), (std::size_t)S, yh.data()), "gemm_batch 调用");
    std::vector<float> yref((std::size_t)S * O, 0.0f);
    for (int s = 0; s < S; ++s) {
        for (int o = 0; o < O; ++o) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double)xh[(std::size_t)s * K + k] * (double)wh[(std::size_t)o * K + k];
            }
            yref[(std::size_t)s * O + o] = (float)acc;
        }
    }
    cmpVec("gemm_batch(5x7,4x7)", yh, yref, 1e-6f, 1e-6f);

    /* --- [M2] gemm_batch_t: dW(O,K) += dY(S,O)ᵀ·X(S,K) --- */
    std::vector<float> dyh((std::size_t)S * O);
    fillRandom(dyh, 103u, -1.0f, 1.0f);
    std::vector<float> dw((std::size_t)O * K, 0.0f);
    check(W.gemm_batch_t(dyh.data(), (std::size_t)S, xh.data(), dw.data()), "gemm_batch_t 调用");
    std::vector<float> dwref((std::size_t)O * K, 0.0f);
    for (int o = 0; o < O; ++o) {
        for (int k = 0; k < K; ++k) {
            double acc = 0.0;
            for (int s = 0; s < S; ++s) {
                acc += (double)dyh[(std::size_t)s * O + o] * (double)xh[(std::size_t)s * K + k];
            }
            dwref[(std::size_t)o * K + k] = (float)acc;
        }
    }
    cmpVec("gemm_batch_t(dW)", dw, dwref, 1e-6f, 1e-6f);

    /* --- [M3] gemm_batch_x: dX(S,K) += dY(S,O)·W(O,K) --- */
    std::vector<float> dx((std::size_t)S * K, 0.0f);
    check(W.gemm_batch_x(dyh.data(), (std::size_t)S, dx.data()), "gemm_batch_x 调用");
    std::vector<float> dxref((std::size_t)S * K, 0.0f);
    for (int s = 0; s < S; ++s) {
        for (int k = 0; k < K; ++k) {
            double acc = 0.0;
            for (int o = 0; o < O; ++o) {
                acc += (double)dyh[(std::size_t)s * O + o] * (double)wh[(std::size_t)o * K + k];
            }
            dxref[(std::size_t)s * K + k] = (float)acc;
        }
    }
    cmpVec("gemm_batch_x(dX)", dx, dxref, 1e-6f, 1e-6f);

    /* --- [M4] tanh 前向/反向（反向的第一个参数是 tanh 之后的 y） --- */
    {
        const int n = 9;
        std::vector<float> xv((std::size_t)n), gv((std::size_t)n);
        fillRandom(xv, 104u, -3.0f, 3.0f);
        fillRandom(gv, 105u, -1.0f, 1.0f);
        std::vector<float> yv((std::size_t)n, 0.0f), dyv((std::size_t)n, 0.0f);
        check(W.tanh_forward(xv.data(), yv.data(), (std::size_t)n), "tanh_forward 调用");
        std::vector<float> yref2((std::size_t)n, 0.0f);
        for (int i = 0; i < n; ++i) {
            yref2[(std::size_t)i] = (float)std::tanh((double)xv[(std::size_t)i]);
        }
        cmpVec("tanh_forward", yv, yref2, 1e-6f, 1e-6f);
        check(W.tanh_backward(yv.data(), gv.data(), dyv.data(), (std::size_t)n),
              "tanh_backward 调用");
        std::vector<float> dyref((std::size_t)n, 0.0f);
        for (int i = 0; i < n; ++i) {
            const double y0 = std::tanh((double)xv[(std::size_t)i]);
            dyref[(std::size_t)i] = (float)((double)gv[(std::size_t)i] * (1.0 - y0 * y0));
        }
        cmpVec("tanh_backward", dyv, dyref, 1e-6f, 1e-6f);
    }
}

/* ============================================================
    整层对拍
   ============================================================ */
struct Cfg
{
    int inC = 3;
    int H = 5;
    int Wd = 4;
    int chans = 8;
    int blocks = 2;
    int N = 1;
    bool coord = true;
    int extraPlanes = 0;
};

static std::vector<float> makeExtra(int rows, int cols)
{
    std::vector<float> v((std::size_t)rows * cols, 0.0f);
    fillRandom(v, 4321u, -1.0f, 1.0f);
    return v;
}

static void bindParams(const RL::layers::ConvResNet &net, std::vector<const float *> &tp)
{
    tp.clear();
    RL::layers::ConvResNet &n = const_cast<RL::layers::ConvResNet &>(net);
    for (Tensor *p : n.params()) { tp.push_back(p->data()); }
}

/* 设备梯度的接收缓冲（不能指向 CPU 的梯度张量：downloadGrads 会覆盖它） */
static void makeGradBuffers(const RL::layers::ConvResNet &cpu, std::vector<std::vector<float>> &buf,
                            std::vector<float *> &ptrs)
{
    RL::layers::ConvResNet &n = const_cast<RL::layers::ConvResNet &>(cpu);
    const std::vector<Tensor *> &gs = n.grads();
    buf.assign(gs.size(), std::vector<float>());
    ptrs.assign(gs.size(), nullptr);
    for (std::size_t i = 0; i < gs.size(); ++i) {
        buf[i].assign((std::size_t)gs[i]->numel(), 0.0f);
        ptrs[i] = buf[i].data();
    }
}

static void runParity(const Cfg &cfg)
{
    std::printf("\n==== 整层对拍 inC=%d %dx%d chans=%d blocks=%d N=%d coord=%d extra=%d ====\n",
                cfg.inC, cfg.H, cfg.Wd, cfg.chans, cfg.blocks, cfg.N, (int)cfg.coord,
                cfg.extraPlanes);
    const int stateDim = cfg.inC * cfg.H * cfg.Wd;
    std::vector<float> extra;
    RL::layers::ExtraPlaneFn extraFn = nullptr;
    if (cfg.extraPlanes > 0) {
        extra = makeExtra(cfg.H, cfg.Wd * cfg.extraPlanes);
        /* 回调收到的 out 是**追加**的平面；这里按 rows × (cols·n) 的一维布局给 */
        extraFn = [extra](int, int, std::vector<float> &out) { out = extra; };
    }
    RL::layers::ConvResNet cpu(stateDim, cfg.H, cfg.Wd, cfg.chans, cfg.blocks, cfg.coord, extraFn,
                               0x5EED1234u);
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    std::printf("  参数项 %zu（期望 %d）paramCount=%lld forwardMac=%lld\n", tp.size(),
                2 + 2 * cfg.blocks + 2, (long long)cpu.paramCount(),
                (long long)cpu.forwardMac());
    check((int)tp.size() == 2 + 2 * cfg.blocks + 2, "扁平指针表长度 = 2+2·blocks+2");

    const std::size_t n = (std::size_t)cfg.N * (std::size_t)stateDim;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.N, stateDim});
    Tensor dy(Shape{cfg.N, stateDim});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);

    cpu.zeroGrad();
    std::vector<float> yRef;
    copyTensor(cpu.forward(x), yRef);
    std::vector<float> dxRef;
    copyTensor(cpu.backward(dy), dxRef);

    RL::gpu::DeviceConvResNet dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceConvResNet::Spec spec;
    spec.stateDim = (std::size_t)stateDim;
    spec.rows = (std::size_t)cfg.H;
    spec.cols = (std::size_t)cfg.Wd;
    spec.chans = (std::size_t)cfg.chans;
    spec.blocks = (std::size_t)cfg.blocks;
    spec.batch = (std::size_t)cfg.N;
    spec.coordPlanes = cfg.coord;
    spec.extraPlanes = extra;
    check(dev.build(spec), "DeviceConvResNet::build");
    if (!dev.built()) {
        std::printf("  build 失败: %s\n", dev.last_error());
        return;
    }
    RL::gpu::DeviceConvResNet::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    check(dev.setParams(hp), "DeviceConvResNet::setParams");
    check(dev.paramCount() == (std::size_t)cpu.paramCount(), "paramCount 与 CPU 一致");
    check(dev.forwardMac() == (std::size_t)cpu.forwardMac(), "forwardMac 与 CPU 一致（几何自检）");
    check(dev.convInputChannels() == (std::size_t)cpu.convInputChannels(),
          "conv 输入通道数一致（坐标/额外平面）");
    cmpVec("坐标平面", dev.coordPlanes(), cpu.coordPlanes(), 0.0f, 0.0f);

    std::vector<float> yDev(n, 0.0f);
    if (!dev.forward(xh.data(), yDev.data())) {
        std::printf("  forward 失败: %s\n", dev.last_error());
        check(false, "DeviceConvResNet::forward");
        return;
    }
    check(true, "DeviceConvResNet::forward");
    cmpVec("forward out", yDev, yRef, 1e-5f, 1e-4f);

    std::vector<float> dxDev(n, 0.0f);
    if (!dev.backward(dyh.data(), dxDev.data())) {
        std::printf("  backward 失败: %s\n", dev.last_error());
        check(false, "DeviceConvResNet::backward");
        return;
    }
    check(true, "DeviceConvResNet::backward");
    cmpVec("backward dX", dxDev, dxRef, 1e-5f, 1e-4f);

    std::vector<std::vector<float>> dgBuf;
    std::vector<float *> dgPtr;
    makeGradBuffers(cpu, dgBuf, dgPtr);
    RL::gpu::DeviceConvResNet::HostGrads hg;
    hg.tensors = dgPtr.data();
    hg.count = dgPtr.size();
    check(dev.downloadGrads(hg), "DeviceConvResNet::downloadGrads");

    const float ga = 1e-6f, gr = 2e-4f;
    {
        std::vector<float> gRef;
        copyTensor(*cpu.grads()[0], gRef);
        cmpVec("grad conv1.W", dgBuf[0], gRef, ga, gr);
        copyTensor(*cpu.grads()[1], gRef);
        cmpVec("grad conv1.b", dgBuf[1], gRef, ga, gr);
        for (int b = 0; b < cfg.blocks; ++b) {
            copyTensor(*cpu.grads()[2 + 2 * (std::size_t)b], gRef);
            const std::string t1 = "grad block" + std::to_string(b) + ".W";
            cmpVec(t1.c_str(), dgBuf[2 + 2 * (std::size_t)b], gRef, ga, gr);
            copyTensor(*cpu.grads()[2 + 2 * (std::size_t)b + 1], gRef);
            const std::string t2 = "grad block" + std::to_string(b) + ".b";
            cmpVec(t2.c_str(), dgBuf[2 + 2 * (std::size_t)b + 1], gRef, ga, gr);
        }
        const std::size_t hi = 2 + 2 * (std::size_t)cfg.blocks;
        copyTensor(*cpu.grads()[hi], gRef);
        cmpVec("grad head.W", dgBuf[hi], gRef, ga, gr);
        copyTensor(*cpu.grads()[hi + 1], gRef);
        cmpVec("grad head.b", dgBuf[hi + 1], gRef, ga, gr);
        /* 独立一格：head.b 的梯度 = **逐平面 ΣdY**（与位置顺序无关，所以它能单独判定
           "喂进 head 反向的 dY 布局对不对" —— B3 的一个真 bug（dY 被多转置一次：
           总和不变、通道被打乱）就是靠这一格抓出来的）。 */
        {
            const std::size_t hw = (std::size_t)cfg.H * cfg.Wd;
            std::vector<float> want((std::size_t)cfg.inC, 0.0f);
            for (int c = 0; c < cfg.inC; ++c) {
                double acc = 0.0;
                for (int nn = 0; nn < cfg.N; ++nn) {
                    for (std::size_t pos = 0; pos < hw; ++pos) {
                        acc += (double)dyh[((std::size_t)nn * cfg.inC + (std::size_t)c) * hw + pos];
                    }
                }
                want[(std::size_t)c] = (float)acc;
            }
            cmpVec("head.b = 逐平面 ΣdY", dgBuf[hi + 1], want, ga, gr);
        }
    }

    /* [D] 中心差分仲裁：L = Σ out·dY
       ⚠ 这条通道的激活量级大（chans=32、4 个残差块时 Σ|out·dY| 可达 ~10），中心差分的
       噪声来自两次前向的 fp32 量化误差，按 transformer 测试的同一办法给出噪声底：
           noise = L1·4e-7 / hstep,   L1 = Σ|out_i·dY_i|
       判据取 max(2e-4 + 2e-2·|dX|, noise)，并把 |L|/L1/noise 一起打印出来。
       （|L| 会因求和相消而远小于 L1，所以噪声底必须用 L1，不能用 |L|。） */
    {
        std::vector<float> outBuf(n, 0.0f);
        const float hstep = 1e-3f;
        auto lossAt = [&](const std::vector<float> &xi, double *l1Out) {
            dev.forward(xi.data(), outBuf.data());
            double acc = 0.0, l1 = 0.0;
            for (std::size_t i = 0; i < outBuf.size(); ++i) {
                acc += (double)outBuf[i] * (double)dyh[i];
                l1 += std::fabs((double)outBuf[i] * (double)dyh[i]);
            }
            if (l1Out != nullptr) { *l1Out = l1; }
            return acc;
        };
        double l1 = 0.0;
        const double lval = lossAt(xh, &l1);
        const double noise = l1 * 4e-7 / (double)hstep;
        std::printf("  [读数] |L|=%.6g L1=%.6g ⇒ 中心差分噪声底 noise=%.3g\n", lval, l1, noise);
        double worst = 0.0;
        std::size_t wi = 0;
        float wdev = 0.0f, wfd = 0.0f, wcrit = 0.0f;
        for (std::size_t j = 0; j < n; ++j) {
            std::vector<float> xi = xh;
            xi[j] = xh[j] + hstep;
            const double lp = lossAt(xi, nullptr);
            xi[j] = xh[j] - hstep;
            const double lm = lossAt(xi, nullptr);
            const double fd = (lp - lm) / (2.0 * (double)hstep);
            const double crit =
                std::max(2e-4 + 2e-2 * std::fabs((double)dxDev[j]), noise);
            const double r = std::fabs(fd - (double)dxDev[j]) / crit;
            if (r > worst) {
                worst = r;
                wi = j;
                wdev = dxDev[j];
                wfd = (float)fd;
                wcrit = (float)crit;
            }
        }
        const bool ok = worst <= 1.0;
        std::printf("  [%s] %-20s worst@%zu: 设备=%.9g 中心差分=%.9g |D|=%.3g 判据=%.3g 比值=%.2f\n",
                    ok ? " OK " : "FAIL", "dX vs 中心差分", wi, (double)wdev, (double)wfd,
                    std::fabs((double)wdev - (double)wfd), (double)wcrit, worst);
        if (ok) { ++g_pass; } else { ++g_fail; }
    }
}

static void runTiming(const Cfg &cfg, int iters)
{
    std::printf("\n==== 计时 inC=%d %dx%d chans=%d blocks=%d N=%d (iters=%d) ====\n", cfg.inC,
                cfg.H, cfg.Wd, cfg.chans, cfg.blocks, cfg.N, iters);
    const int stateDim = cfg.inC * cfg.H * cfg.Wd;
    RL::layers::ConvResNet cpu(stateDim, cfg.H, cfg.Wd, cfg.chans, cfg.blocks, cfg.coord, nullptr,
                               0x5EED1234u);
    std::vector<const float *> tp;
    bindParams(cpu, tp);
    RL::gpu::DeviceConvResNet dev;
    if (!dev.available()) {
        std::printf("  [SKIP] 设备不可用\n");
        return;
    }
    RL::gpu::DeviceConvResNet::Spec spec;
    spec.stateDim = (std::size_t)stateDim;
    spec.rows = (std::size_t)cfg.H;
    spec.cols = (std::size_t)cfg.Wd;
    spec.chans = (std::size_t)cfg.chans;
    spec.blocks = (std::size_t)cfg.blocks;
    spec.batch = (std::size_t)cfg.N;
    spec.coordPlanes = cfg.coord;
    if (!dev.build(spec)) {
        check(false, "DeviceConvResNet::build");
        return;
    }
    RL::gpu::DeviceConvResNet::HostParams hp;
    hp.tensors = tp.data();
    hp.count = tp.size();
    if (!dev.setParams(hp)) {
        check(false, "setParams");
        return;
    }
    const std::size_t n = (std::size_t)cfg.N * (std::size_t)stateDim;
    std::vector<float> xh(n), dyh(n);
    fillRandom(xh, 1234u, -1.0f, 1.0f);
    fillRandom(dyh, 999u, -0.5f, 0.5f);
    Tensor x(Shape{cfg.N, stateDim});
    Tensor dy(Shape{cfg.N, stateDim});
    std::memcpy(x.flat(), xh.data(), sizeof(float) * n);
    std::memcpy(dy.flat(), dyh.data(), sizeof(float) * n);
    std::vector<float> yDev(n), dxDev(n);
    for (int i = 0; i < 2; ++i) {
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
    std::printf("  ⚠ 这条**不要求性能**：im2col/col2im 与布局重排留在主机，只有 GEMM 与 tanh\n"
                "     走设备 —— 与 backends/gpu/conv.h 的 G1 读数一致（设备比 CPU 慢）。\n");
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("== rlcore GPU ConvResNet 直通闸门（B3） ==\n");
    if (!RL::gpu::probe().available) {
        std::printf("[SKIP] 设备不可用: %s\n",
                    RL::gpu::probe().error ? RL::gpu::probe().error : "?");
        return 0;
    }
    try {
        runMicroGates();
        Cfg c1;                 /* 基本几何 */
        c1.inC = 3;
        c1.H = 5;
        c1.Wd = 4;
        c1.chans = 8;
        c1.blocks = 2;
        runParity(c1);
        runTiming(c1, 20);

        Cfg c2 = c1;            /* 不要坐标平面（inCh 变少） */
        c2.coord = false;
        runParity(c2);

        Cfg c3 = c1;            /* 注入 1 个额外平面（游戏侧 hook 的等价物） */
        c3.extraPlanes = 1;
        runParity(c3);

        Cfg c4 = c1;            /* 没有残差块（深度的退化情形） */
        c4.blocks = 0;
        runParity(c4);

        Cfg c5 = c1;            /* 批 2（N>1，CPU 的批量路径） */
        c5.N = 2;
        runParity(c5);

        Cfg c6;                 /* 生产形状量级：10×9 平面、32 通道、4 块 */
        c6.inC = 3;
        c6.H = 10;
        c6.Wd = 9;
        c6.chans = 32;
        c6.blocks = 4;
        c6.N = 1;
        runParity(c6);
        runTiming(c6, 10);
    } catch (const std::exception &e) {
        std::printf("[异常] %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n==== 汇总: 通过 %d / 失败 %d ====\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
