#include <cmath>
#include <cstdio>
#include <string>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/samplebank.hpp"

/*
   ================================================================
   [2026-11 Q2] 决策样本通道: recordDecisionSamples / learnFromSearchStep(learn)
   ================================================================
   这一条钉的是"人机对弈的输赢能不能进学习回路"这条**唯一**的通道:

     selectMove ──(recordDecisionSamples)──> 池里一条 isDecision 样本
                                                     │
                        notifyGameResult ────────────┘  只认 isDecision 样本

   改动前: `learnFromSearchStep` 只在 `learnFromSearch` 为真时被调用, 而界面在
   "走子前先探索+预训练"勾着时把 `learnFromSearch` 关掉 ⇒ 池里**一条 decision 样本
   都没有** ⇒ `notifyGameResult` 找不到可挂的样本 ⇒ 人赢了那局的输赢被整局丢掉
   (SACAZ 那一支 2026-10 修过同一条事故, 见 chessboard_agentfactory.cpp:209-218)。

   三段断言:
     [1] record=开 / learn=关  ⇒ 入池 1 条且 isDecision, 局末能挂上 (notify 返回 true)
     [2] record=关 / learn=关  ⇒ **不入池**, notify 返回 false (证明闸门真的有效,
                                 也是"改动前行为"的对照臂)
     [3] record=开 / learn=开  ⇒ 真发生优化器更新 (learn 标志没有把学习一起关掉)
   ================================================================ */

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char *what)
{
    g_checks++;
    if (!cond) {
        g_fail++;
        std::printf("  [FAIL] %s\n", what);
    }
}

/* 构造一个"只记录、不设备学习"的 agent (设备路径不读 legalIdx/oldProb, 会污染本测试) */
void makeAgent(Chess &env, PPOMCTSAgent &ag, bool record, bool learn, int batch)
{
    ag.rootNoise = false;              /* 关根噪声: 让选点在同一 seed 下确定 */
    ag.recordDecisionSamples = record;
    ag.learnFromSearch = learn;
    ag.replayBatchSize = batch;
    ag.ppo.enableGpuLearning(false);   /* 强制 CPU 口径: 本测试只关心样本通道 */
}

} // namespace

int main()
{
    std::printf("=== Q2 决策样本通道 ===\n");

    /* ---------- [1] 记录但不在线学 ---------- */
    {
        Chess env;
        PPOMCTSAgent ag(env);
        makeAgent(env, ag, /*record=*/true, /*learn=*/false, /*batch=*/0);
        const long long addsBefore = ag.ppo.replayAdds();

        const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
        check(s.valid, "[1] 选点有效");
        const long long added = ag.ppo.replayAdds() - addsBefore;
        std::printf("  [1] 入池 %lld 条\n", added);
        check(added == 1, "[1] record=开 ⇒ 恰好入池 1 条决策样本");
        check(ag.ppo.replaySize() >= 1, "[1] 池非空");
        bool isDecision = false;
        if (!ag.ppo.replay.empty()) {
            const RL::PPO::ReplaySample &sm = ag.ppo.replay.back();
            isDecision = sm.isDecision;
            check(!sm.oldProb.empty(), "[1] 样本带 oldProb (信任域分母)");
            check(!sm.legalIdx.empty(), "[1] 样本带完整合法集 (R2 口径)");
        }
        check(isDecision, "[1] 样本的 isDecision 被置位");

        /* 局末: 能不能挂上 (这条就是"输赢会不会被丢掉") */
        const bool fed = ag.notifyGameResult(Chess::RESULT_DRAW, Stone::COLOR_RED);
        std::printf("  [1] notifyGameResult ⇒ %s\n", fed ? "挂上了" : "**没挂上**");
        check(fed, "[1] 局末能挂到这条决策样本上");
        check(!ag.ppo.replay.empty() && ag.ppo.replay.back().done,
              "[1] 挂上之后 done=true (幂等标记)");
    }

    /* ---------- [2] 对照臂: 什么都不开 ---------- */
    {
        Chess env;
        PPOMCTSAgent ag(env);
        makeAgent(env, ag, /*record=*/false, /*learn=*/false, /*batch=*/0);
        const long long addsBefore = ag.ppo.replayAdds();
        const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
        check(s.valid, "[2] 选点有效");
        const long long added = ag.ppo.replayAdds() - addsBefore;
        std::printf("  [2] 入池 %lld 条 (期望 0)\n", added);
        check(added == 0, "[2] record=关 ⇒ 不入池 (闸门有效)");
        const bool fed = ag.notifyGameResult(Chess::RESULT_DRAW, Stone::COLOR_RED);
        std::printf("  [2] notifyGameResult ⇒ %s (期望 false)\n", fed ? "true" : "false");
        check(!fed, "[2] 没有决策样本时 notifyGameResult 返回 false (改动前行为)");
    }

    /* ---------- [3] 记录 + 在线学: 学习没有被 learn 标志带偏 ---------- */
    {
        Chess env;
        PPOMCTSAgent ag(env);
        makeAgent(env, ag, /*record=*/true, /*learn=*/true, /*batch=*/8);
        const int stepsBefore = ag.getLearnSteps();
        for (int i = 0; i < 10; i++) {
            const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
            if (!s.valid) { break; }
        }
        const int steps = ag.getLearnSteps() - stepsBefore;
        std::printf("  [3] 10 手决策后: 优化器步数 %d, 池 %zu 条\n", steps, ag.ppo.replaySize());
        check(steps > 0, "[3] learn=开 ⇒ 确实发生了优化器更新");
        check(ag.ppo.replaySize() >= 8, "[3] 样本入池 (>= 一个批)");
    }

    /* ---------- [4] D1: adoptReplay 的交接语义 ---------- */
    {
        /* 造一个"上一轮"的池: 两条带 legalIdx+oldProb 的样本, 再把池交出去 */
        Chess env;
        PPOMCTSAgent ag(env);
        makeAgent(env, ag, /*record=*/true, /*learn=*/false, /*batch=*/0);
        for (int i = 0; i < 2; i++) {
            const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
            if (!s.valid) { break; }
        }
        std::deque<RL::PPO::ReplaySample> carried = ag.ppo.takeReplay();
        std::printf("  [4] 上一轮带出 %zu 条, 交接后旧 agent 的池 = %zu 条\n",
                    carried.size(), ag.ppo.replaySize());
        check(carried.size() >= 2, "[4] takeReplay 把样本搬出来");
        check(ag.ppo.replaySize() == 0, "[4] takeReplay 之后旧池为空");
        check(ag.ppo.replayMasked() == 0 && ag.ppo.replayWithRatio() == 0,
              "[4] takeReplay 把口径画像计数归零");

        /* 换一个"新克隆"接管 —— 这一步就是后台训练每轮做的事 */
        Chess env2;
        PPOMCTSAgent next(env2);
        makeAgent(env2, next, /*record=*/false, /*learn=*/false, /*batch=*/0);
        const std::size_t n = carried.size();
        next.ppo.adoptReplay(carried);
        std::printf("  [4] 接管后: 池 %zu 条 | masked %lld | ratio %lld | 外部剩 %zu\n",
                    next.ppo.replaySize(), next.ppo.replayMasked(),
                    next.ppo.replayWithRatio(), carried.size());
        check(next.ppo.replaySize() == n, "[4] 样本条数完整带过来");
        check(carried.empty(), "[4] adoptReplay 之后外部容器为空 (swap 语义)");
        check(next.ppo.replayMasked() == (long long)n, "[4] 口径画像: masked 计数按内容重算");
        check(next.ppo.replayWithRatio() == (long long)n, "[4] 口径画像: ratio 计数按内容重算");
        /* 年龄不能是负的: 发号器必须推到 >= 池内最大 addSerial */
        const RL::PPO::ReplaySample &last = next.ppo.replay.back();
        check(next.ppo.replayAdds() >= last.addSerial,
              "[4] 发号器 >= 池内最大 addSerial (否则年龄会算成负数)");
        /* 年龄分位数必须可用且非负 (发号器与 addSerial 在同一坐标系里) */
        check(next.ppo.ageQuantile(0.5) >= 0.0, "[4] 年龄分位数可用");
    }

    /* ---------- [5] D8: 样本库往返 ---------- */
    {
        Chess env;
        PPOMCTSAgent ag(env);
        makeAgent(env, ag, /*record=*/true, /*learn=*/false, /*batch=*/0);
        for (int i = 0; i < 3; i++) {
            const Step s = ag.selectMove(Stone::COLOR_RED, 8, 0.0f);
            if (!s.valid) { break; }
        }
        RL::SampleBank::Meta meta;
        meta.stateDim = PPOMCTSAgent::STATE_DIM;
        meta.actionDim = PPOMCTSAgent::ACTION_DIM;
        meta.sims = 8;
        meta.shapingAlpha = 0.5f;
        meta.tempRoot = 1.0f;
        meta.tempFinal = 0.1f;
        meta.maskedTrainHead = 1;
        meta.mirrorAugment = 1;
        meta.opponentKind = 0;
        const std::size_t n = ag.ppo.replaySize();
        std::string err;
        const char *path = "samplebank_selftest.bin";
        const bool okSave = RL::SampleBank::save(path, ag.ppo.replay, meta, &err);
        std::printf("  [5] 存 %zu 条 -> %s%s\n", n, okSave ? "成功" : "失败",
                    err.empty() ? "" : (" (" + err + ")").c_str());
        check(okSave, "[5] 保存成功");

        /* 往返: 逐字段比 */
        std::deque<RL::PPO::ReplaySample> back;
        err.clear();
        const bool okLoad = RL::SampleBank::load(path, back, meta, &err);
        check(okLoad, "[5] 加载成功 (指纹与当前口径一致)");
        check(back.size() == n, "[5] 条数完整");
        if (okLoad && back.size() == n) {
            double maxStateDiff = 0.0, maxTargetDiff = 0.0;
            bool idxSame = true, legalSame = true, oldSame = true;
            for (std::size_t k = 0; k < n; k++) {
                const RL::PPO::ReplaySample &a = ag.ppo.replay[k];
                const RL::PPO::ReplaySample &b = back[k];
                for (std::size_t i = 0; i < a.state.numel(); i++) {
                    maxStateDiff = std::max(maxStateDiff,
                                            (double)std::fabs(a.state[i] - b.state[i]));
                }
                for (std::size_t i = 0; i < a.actionProb.size() && i < b.actionProb.size(); i++) {
                    maxTargetDiff = std::max(maxTargetDiff,
                                             (double)std::fabs(a.actionProb[i] - b.actionProb[i]));
                }
                idxSame   = idxSame   && (a.actionIdx == b.actionIdx);
                legalSame = legalSame && (a.legalIdx == b.legalIdx);
                oldSame   = oldSame   && (a.oldProb == b.oldProb);
            }
            std::printf("  [5] 往返: |dstate|max=%.1e |dtarget|max=%.1e 动作同=%d 合法集同=%d oldProb同=%d\n",
                        maxStateDiff, maxTargetDiff, (int)idxSame, (int)legalSame, (int)oldSame);
            check(maxStateDiff == 0.0, "[5] state 往返逐位相同");
            check(maxTargetDiff == 0.0, "[5] π 目标往返逐位相同");
            check(idxSame, "[5] actionIdx 往返相同");
            check(legalSame, "[5] legalIdx 往返相同");
            check(oldSame, "[5] oldProb 往返相同");
        }

        /* 口径不符 ⇒ 必须拒绝 (不是"差不多就用") */
        RL::SampleBank::Meta wrong = meta;
        wrong.shapingAlpha = 0.51f;      /* 塑形 alpha 变一点就该拒 */
        std::deque<RL::PPO::ReplaySample> bad;
        err.clear();
        const bool okWrong = RL::SampleBank::load(path, bad, wrong, &err);
        std::printf("  [5] 改 alpha 0.50->0.51 后加载: %s\n",
                    okWrong ? "**居然通过了 (缺陷)**" : "正确拒绝");
        check(!okWrong, "[5] 口径指纹不符时拒绝加载");
        check(!err.empty(), "[5] 拒绝时给出原因");
        std::remove(path);
    }

    std::printf("%s: %d 项断言 / %d 失败\n", (g_fail == 0) ? "PASS" : "FAIL", g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
