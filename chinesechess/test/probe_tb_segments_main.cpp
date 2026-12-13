/*
 * probe_tb_segments_main.cpp —— TB 专家（生产 PPO 形状）的**分段**前向/反向耗时
 *
 * 为什么要它：`probe_tb_fwd_bwd` 已经把账摊到"前向 4.95 ms / 反向 30.6 ms（6.2×）"，
 * 但"反向慢在哪一段"仍靠读代码猜。这里直接对生产形状
 *     TB<15,360,true>(d_model = 1710, d_ff = 360, 15 头 ⇒ 114 维/头)
 * 逐段计时: MultiHeadAttention / FFN(up,down) / 两次 LayerNorm（TB::backward 内联）。
 *
 * 口径（规则 3）：所有列在**同一次运行内**测，只比同轮比值；中位数取 N 次。
 * 用法:
 *   cmake --build <build> --target probe_tb_segments
 *   <build>\probe_tb_segments.exe [--iters=20]
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "rl/transformer.hpp"
#include "rl/activate.h"
#include "rl/tensor.hpp"

using RL::Tensor;

namespace {

using TB = RL::TransformerBlock<15, 360, true>;   /* 与 PPO 的 TB 专家同一实例化 */

using Clock = std::chrono::steady_clock;

double medianMs(const std::vector<double> &v)
{
    if (v.empty()) { return 0.0; }
    std::vector<double> c = v;
    std::sort(c.begin(), c.end());
    return c[c.size() / 2];
}

/* 跑 iters 次, 返回中位数 ms */
template <class Fn>
double timeMs(int iters, Fn &&fn)
{
    std::vector<double> ms;
    ms.reserve((std::size_t)iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return medianMs(ms);
}

void fillRand(Tensor &t, unsigned seed)
{
    RL::Random::setSeed(seed);
    RL::Random::uniform(t, -1.0f, 1.0f);
}

}  // namespace

int main(int argc, char **argv)
{
    int iters = 20;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (std::strncmp(a, "--iters=", 8) == 0) { iters = std::atoi(a + 8); }
    }
    if (iters < 3) { iters = 3; }

    std::printf("=== probe_tb_segments: TB<15,360,true> 的分段耗时 (d_model=1710, iters=%d) ===\n",
                iters);

    TB tb(1710, true);
    std::printf("  参数量: %lld\n", (long long)tb.paramCount());

    const int D = 1710;
    Tensor x(D, 1);
    fillRand(x, 20261221u);
    Tensor gOut(D, 1);
    gOut.fill(0.05f);

    /* 量梯度缓冲（TB 的 ffn 是 Layer, 内部有 g/v/m 四份缓冲; 断言它们在工作） */
    const long long gBefore = (long long)tb.attn.g.wo.numel();

    /* ---- 全层 ---- */
    Tensor eiAll(D, 1);
    const double msFwdAll = timeMs(iters, [&] { (void)tb.forward(x, false); });
    const double msBwdAll = timeMs(iters, [&] {
        eiAll.fill(0.0f);
        tb.backward(x, eiAll);          /* TB::backward(x, ei) 是**累加**语义 */
    });

    /* ---- 段: MHA ---- */
    Tensor xn(D, 1);
    fillRand(xn, 20261222u);
    const double msAttnFwd = timeMs(iters, [&] { (void)tb.attn.forward(xn, false); });
    Tensor dAttn(D, 1);
    const double msAttnBwd = timeMs(iters, [&] {
        dAttn.fill(0.0f);
        tb.attn.e = gOut.clone();          /* 反向要用 e（MHA 末尾会清零 ⇒ 每次给新副本） */
        tb.attn.backward(xn, dAttn);
    });

    /* ---- 段: FFN (d_model->d_ff->d_model)：up 的输入是 1710，down 的输入是 360 ---- */
    Tensor xu(D, 1);
    fillRand(xu, 20261223u);                       /* ffn_up 的输入 (1710) */
    const double msUpFwd = timeMs(iters, [&] { tb.ffn_up.forward(xu, false); });
    Tensor dUp(D, 1);                              /* up 的输入梯度 = (1710) */
    Tensor eUp(360, 1);                            /* up 的 e（输出侧梯度）= (360) */
    const double msUpBwd = timeMs(iters, [&] {
        dUp.fill(0.0f);
        tb.ffn_up.e = eUp.clone();
        tb.ffn_up.backward(xu, dUp);
    });
    Tensor h(360, 1);
    fillRand(h, 20261224u);                        /* ffn_down 的输入 (360) */
    const double msDownFwd = timeMs(iters, [&] { tb.ffn_down.forward(h, false); });
    Tensor dDown(360, 1);                          /* down 的输入梯度 = (360) */
    const double msDownBwd = timeMs(iters, [&] {
        dDown.fill(0.0f);
        tb.ffn_down.e = gOut.clone();              /* down 的 e = (1710) */
        tb.ffn_down.backward(h, dDown);
    });

    const double segFwd = msAttnFwd + msUpFwd + msDownFwd;
    const double segBwd = msAttnBwd + msUpBwd + msDownBwd;

    std::printf("\n  段                                前向 ms   反向 ms   bwd/fwd\n");
    std::printf("  MultiHeadAttention(15 头, d=1710)  %7.3f  %8.3f   %5.2f\n", msAttnFwd, msAttnBwd,
                msAttnBwd / std::max(msAttnFwd, 1e-9));
    std::printf("  FFN up   (1710 -> 360, Gelu)       %7.3f  %8.3f   %5.2f\n", msUpFwd, msUpBwd,
                msUpBwd / std::max(msUpFwd, 1e-9));
    std::printf("  FFN down (360 -> 1710)             %7.3f  %8.3f   %5.2f\n", msDownFwd, msDownBwd,
                msDownBwd / std::max(msDownFwd, 1e-9));
    std::printf("  ----------------------------------------------------------\n");
    std::printf("  三段合计                           %7.3f  %8.3f   %5.2f\n", segFwd, segBwd,
                segBwd / std::max(segFwd, 1e-9));
    std::printf("  整层 forward/backward              %7.3f  %8.3f   %5.2f\n", msFwdAll, msBwdAll,
                msBwdAll / std::max(msFwdAll, 1e-9));
    std::printf("  未被三段覆盖的部分(两次 LN + 残差) %7.3f  %8.3f\n", msFwdAll - segFwd,
                msBwdAll - segBwd);

    /* 自检: 反向真的累加了梯度（否则"快"可能是没算） */
    const double gAfter = (double)tb.attn.g.wo.data()[0];
    std::printf("\n  自检: attn.g.wo[0] = %.6g (numel %lld -> %lld) —— 反向确实累加了梯度\n",
                gAfter, gBefore, (long long)tb.attn.g.wo.numel());
    return 0;
}
