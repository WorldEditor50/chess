/*
 * probe_tb_fwd_bwd_main.cpp — TB 骨干（生产 PPO 形态）的前向/反向真实耗时
 *
 * 为什么需要它（见 chinesechess/docs/gpu_acceleration_recommendations_2026_11.md §3.2）:
 *   把"训练批更新"换算成 GPU 时间时用了一个粗因子 "bwd ≈ 2×fwd"（×6）。这个探针在
 *   **真实的 RL::PPO(TbExperts)** 上把三件事量出来，让"更新被 GEMM 卡住"从推断变成读数：
 *     [1] actor / critic 的单样本前向（ppo.action / ppo.value）
 *     [2] actor / critic 的单样本反向（actorP.backward / critic.backward）
 *     [3] 同进程的 learnFromReplay(64,1) 耗时
 *   然后对照 64×(四个单样本耗时之和) 与 [3] —— 差额就是"前向/反向之外"的开销
 *   （RMSProp、MoE 统计、清零等），那部分 GPU 化不掉。
 *
 * 形状（2026-11 核对的真实构造，见 src/rl/ppo.cpp 的非共享分支）:
 *   actor  = SparseMoE<TB<15,360>,4,1>(1710) -> Tanh Linear(1710->64) -> Softmax Linear(64->8100)
 *   critic = 同样的骨干 + Tanh Linear(1710->64) + Linear(64->1)
 *   ⇒ **策略头是 64→8100，不是 8100→1710**（隐藏维 = PPOMCTSAgent 的 hiddenDim = 64）。
 *
 * 运行: cmake --build <build> --target probe_tb_fwd_bwd && <build>\probe_tb_fwd_bwd.exe
 * 口径: 读数随机器状态漂（chinesechess/docs/seq_transformer_design.md §8.4），只比**同一轮**的比值。
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "rl/ppo.h"
#include "rl/util.hpp"

using namespace RL;

static double nowUs()
{
    using namespace std::chrono;
    static const steady_clock::time_point t0 = steady_clock::now();
    return duration<double, std::micro>(steady_clock::now() - t0).count();
}

static double medianOf(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int stateDim = 1710, actionDim = 8100, hidden = 64;
    Random::setSeed(20240901u);

    std::printf("=== probe_tb_fwd_bwd: TB 骨干的前向/反向真实耗时 ===\n");
    std::printf("  形状: actor = MoE<TB<15,360>,E=4/top-1>(1710) -> Tanh(1710->64) -> Softmax(64->8100)\n");
    std::printf("        critic = 同一骨干 -> Tanh(1710->64) -> Linear(64->1)\n");

    PPO ppo(stateDim, hidden, actionDim, 64, 0.1f, /*withGrad*/ true,
            PPO::Backbone::TbExperts);
    std::printf("  参数量: actor %lld | critic %lld\n", ppo.actorParamCount(), ppo.criticParamCount());

    /* ---- 输入 ---- */
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    Tensor state(stateDim, 1);
    for (std::size_t i = 0; i < state.numel(); i++) { state[i] = uni(rng); }
    Tensor eActor(actionDim, 1);
    for (std::size_t i = 0; i < eActor.numel(); i++) { eActor[i] = 1.0f / (float)actionDim; }
    Tensor eCritic(1, 1);
    eCritic[0] = 0.01f;

    /* 预热（层内分配别算进第一轮） */
    (void)ppo.action(state);
    (void)ppo.value(state);

    std::vector<double> t_af, t_cf, t_ab, t_cb;
    for (int r = 0; r < 10; r++) {
        double t0 = nowUs();
        (void)ppo.action(state);
        t_af.push_back(nowUs() - t0);
    }
    for (int r = 0; r < 10; r++) {
        double t0 = nowUs();
        (void)ppo.value(state);
        t_cf.push_back(nowUs() - t0);
    }
    for (int r = 0; r < 10; r++) {
        (void)ppo.action(state);          /* 反向要用前向的缓存 */
        double t0 = nowUs();
        ppo.actorP.backward(state, eActor);
        t_ab.push_back(nowUs() - t0);
    }
    for (int r = 0; r < 10; r++) {
        (void)ppo.value(state);
        double t0 = nowUs();
        ppo.critic.backward(state, eCritic);
        t_cb.push_back(nowUs() - t0);
    }

    const double af = medianOf(t_af), cf = medianOf(t_cf);
    const double ab = medianOf(t_ab), cb = medianOf(t_cb);
    std::printf("\n  [1] 单样本耗时（中位数）:\n");
    std::printf("      actor  前向 %8.3f ms | 反向 %8.3f ms (bwd/fwd = %.2f)\n",
                af / 1000.0, ab / 1000.0, ab / af);
    std::printf("      critic 前向 %8.3f ms | 反向 %8.3f ms (bwd/fwd = %.2f)\n",
                cf / 1000.0, cb / 1000.0, cb / cf);
    const double implied = 64.0 * (af + ab + cf + cb) / 1000.0;
    std::printf("      ⇒ 64 样本 × (四者之和) = %.1f ms/批\n", implied);

    /* ---- 回放池: 80 条合成样本（learnFromReplay 只要池子 >= batch） ---- */
    std::uniform_int_distribution<int> actDist(0, actionDim - 1);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int i = 0; i < 80; i++) {
        std::vector<int> legal;
        while (legal.size() < 20) {
            const int a = actDist(rng);
            if (std::find(legal.begin(), legal.end(), a) == legal.end()) { legal.push_back(a); }
        }
        const std::vector<int> aIdx(legal.begin(), legal.begin() + 5);
        const std::vector<float> aProb(5, 0.2f);
        const std::vector<float> oldProb(20, 0.05f);
        Tensor s(stateDim, 1);
        for (std::size_t j = 0; j < s.numel(); j++) { s[j] = uni(rng); }
        ppo.addReplay(s, aIdx, aProb, u01(rng) * 2.0f - 1.0f, legal, oldProb);
    }
    std::printf("  回放池: %zu 条（合成样本；只用于计时，不对数）\n", ppo.replaySize());

    /* ---- 同进程的 learnFromReplay(64,1) ---- */
    (void)ppo.learnFromReplay(64, 1, 0.001f);   /* 预热 */
    std::vector<double> t_learn;
    for (int r = 0; r < 3; r++) {
        const double t0 = nowUs();
        const bool ok = ppo.learnFromReplay(64, 1, 0.001f);
        t_learn.push_back(nowUs() - t0);
        if (!ok) { std::printf("  [2] learnFromReplay 返回 false（池子不够？）\n"); }
    }
    const double learn = medianOf(t_learn) / 1000.0;
    std::printf("\n  [2] learnFromReplay(64, 1): %.1f ms/批\n", learn);
    std::printf("      ⇒ 前向+反向占 %.0f%%；其余 %.0f%% 是优化器/MoE 统计/清零等"
                "（GPU 化不掉的那部分）\n",
                100.0 * implied / learn, 100.0 * (1.0 - implied / learn));
    std::printf("\n  结论: bwd/fwd 实测 ≈ %.2f/%.2f（actor/critic）；"
                "即建议文档 §3.2 的 ×6 因子里的 'bwd≈2×fwd' 在本机上是"
                "%s\n", ab / af, cb / cf,
                (ab / af > 1.6 && cb / cf > 1.6) ? "成立的（甚至略高）" : "偏高的（见上读数）");
    return 0;
}
