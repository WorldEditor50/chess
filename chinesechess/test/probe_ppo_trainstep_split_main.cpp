/*
 * probe_ppo_trainstep_split_main.cpp — `PPO::trainStep` 的单步成本拆分
 *
 * 为什么需要（台账 G36）：`test_ppomcts` 的节 6 量到 `trainStep` = **7207 ms/步**，
 * 而同一节里 actor 前向 30.0 ms、critic 前向 29.9 ms、两个网的 RMSProp×2 234 ms
 * —— 前向加优化器只占 4%，剩下的 ~6.9 s 全在**反向**（`accumulateGrad` 里
 * actor/critic 的 backward），是前向的 ~115 倍。这个比值不正常（同一份网络的
 * 反向通常是前向的 2~3 倍），必须按段量到具体是哪一层/哪个环节。
 *
 * 本探针逐段计时（同一进程、同一份权重、同一轮；规则 3）：
 *   [1] actor  forward
 *   [2] actor  backward
 *   [3] critic forward
 *   [4] critic backward
 *   [5] applyGradients（两网 RMSProp）
 *   [6] trainStep（整步，对照上面各段之和）
 * 另外打印两网的 paramCount 与"每参数毫秒"，用来判断慢是"参数多"还是"内核慢"。
 *
 * 运行: cmake --build <build> --target probe_ppo_trainstep_split
 *       <build>\probe_ppo_trainstep_split.exe [iters]
 */
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "rl/ppo.h"
#include "rl/loss.h"
#include "ppomcts_agent.h"

using CLK = std::chrono::steady_clock;

static double msSince(const CLK::time_point &t0)
{
    return std::chrono::duration<double, std::milli>(CLK::now() - t0).count();
}

/* 一段代码跑 iters 次，返回平均毫秒 */
template <class F>
static double bench(int iters, F &&fn)
{
    fn();   /* 预热: 首次分配不算进平均 */
    const auto t0 = CLK::now();
    for (int i = 0; i < iters; ++i) { fn(); }
    return msSince(t0) / (double)iters;
}

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 20;
    std::printf("=== probe_ppo_trainstep_split: trainStep 的单步成本拆分 (iters=%d) ===\n", iters);
    RL::Random::setSeed(20240613u);

    Chess chess;
    chess.reset();
    /* 与 test_ppomcts 节 6 完全同参（hiddenDim=64, cpuct=1.414），保证读数可比 */
    PPOMCTSAgent agent(chess, 64, 0.99f, 0.001f, 1.414f);
    chess.reset();

    RL::Tensor state(PPOMCTSAgent::STATE_DIM, 1);
    agent.encodeState(state);
    RL::Tensor target(PPOMCTSAgent::ACTION_DIM, 1);
    target.fill(0.0f);
    target[0] = 1.0f;

    const long long aPar = agent.ppo.actorP.paramCount();
    const long long cPar = agent.ppo.critic.paramCount();
    std::printf("  paramCount: actor=%lld  critic=%lld\n", aPar, cPar);

    /* 前向缓存要就位（backward 读的是"最近一次 forward"的缓存） */
    agent.ppo.actorP.forward(state);
    RL::Tensor ceLoss = RL::Loss::CrossEntropy::df(agent.ppo.actorP.forward(state), target);
    agent.ppo.critic.forward(state);
    RL::Tensor vT(1, 1);
    vT[0] = 0.0f;

    const double msActorFwd = bench(iters, [&]() { (void)agent.ppo.actorP.forward(state); });
    const double msCriticFwd = bench(iters, [&]() { (void)agent.ppo.critic.forward(state); });

    /* backward 每次都先复位 loss 与缓存（Net::backward 会设置最后一层 e） */
    const double msActorBwd = bench(iters, [&]() {
        (void)agent.ppo.actorP.forward(state);
        agent.ppo.actorP.backward(state, ceLoss);
    });
    const double msCriticBwd = bench(iters, [&]() {
        (void)agent.ppo.critic.forward(state);
        agent.ppo.critic.backward(state, vT);
    });

    const double msApply = bench(iters, [&]() { agent.ppo.applyGradients(0.001f); });
    const double msStep = bench(iters, [&]() { agent.ppo.trainStep(state, target, 0.0f, 0.001f); });

    /*
       [G36] 把 applyGradients 再拆开：它 = 辅助损失注入 + 两网的 RMSPropMode。
       本探针量到 applyGradients ≈7 s 而直接用 `RMSProp(lr,rho,decay)` 只要 234 ms，
       差别只可能在 ①`gradNorm()`（trackGradNorm / 非 legacy 裁剪口径时才走）
       ②`RMSPropMode` 与 `RMSProp` 的口径差 ③`addAuxGradient`。逐项量。
    */
    const double msGradNorm = bench(iters, [&]() {
        (void)agent.ppo.actorP.gradNorm();
        (void)agent.ppo.critic.gradNorm();
    });
    const double msRmsMode = bench(iters, [&]() {
        agent.ppo.actorP.RMSPropMode(0.001f, 0.9f, 0.0f, RL::GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);
        agent.ppo.critic.RMSPropMode(0.001f, 0.9f, 0.0f, RL::GRAD_CLIP_PER_TENSOR_UNIT_NORM, 1.0f);
    });
    std::printf("  [7] gradNorm(两网)       %9.2f\n", msGradNorm);
    std::printf("  [8] RMSPropMode(两网)    %9.2f\n", msRmsMode);
    std::printf("      (读: applyGradients = %9.2f)\n", msApply);

    std::printf("\n  段                       平均 ms     每参数 µs (含该网参数)\n");
    std::printf("  [1] actor  forward      %9.2f   %8.3f\n", msActorFwd,
                aPar > 0 ? msActorFwd * 1000.0 / (double)aPar : 0.0);
    std::printf("  [2] actor  backward     %9.2f   %8.3f\n", msActorBwd - msActorFwd,
                aPar > 0 ? (msActorBwd - msActorFwd) * 1000.0 / (double)aPar : 0.0);
    std::printf("  [3] critic forward      %9.2f   %8.3f\n", msCriticFwd,
                cPar > 0 ? msCriticFwd * 1000.0 / (double)cPar : 0.0);
    std::printf("  [4] critic backward     %9.2f   %8.3f\n", msCriticBwd - msCriticFwd,
                cPar > 0 ? (msCriticBwd - msCriticFwd) * 1000.0 / (double)cPar : 0.0);
    std::printf("  [5] applyGradients      %9.2f\n", msApply);
    std::printf("  [6] trainStep 整体      %9.2f\n", msStep);
    std::printf("\n  判读（规则 3：只比同一轮内的比值）:\n");
    std::printf("    反向/前向: actor %.2fx  critic %.2fx\n",
                msActorFwd > 0 ? (msActorBwd - msActorFwd) / msActorFwd : 0.0,
                msCriticFwd > 0 ? (msCriticBwd - msCriticFwd) / msCriticFwd : 0.0);
    std::printf("    前向占比 %.1f%%, 反向占比 %.1f%%, 优化器占比 %.1f%%\n",
                100.0 * (msActorFwd + msCriticFwd) / (msStep > 0 ? msStep : 1.0),
                100.0 * ((msActorBwd - msActorFwd) + (msCriticBwd - msCriticFwd)) /
                    (msStep > 0 ? msStep : 1.0),
                100.0 * msApply / (msStep > 0 ? msStep : 1.0));
    return 0;
}
