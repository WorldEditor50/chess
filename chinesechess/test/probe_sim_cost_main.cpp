/*
 * probe_sim_cost_main.cpp —— 一次 PPO+MCTS 模拟的钱花在哪（2026-12 R1.8 / Part 9 第 0 项）
 * ============================================================================
 *
 * 为什么需要它: `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 7 记了一个**对不上**的读数 ——
 *   本机 `bench_ppo_sims` ≈ **35 ms/模拟**，而 `chinesechess/docs/mcts_sims_scaling.md:36-38`
 *   记的是 6–9 ms（另一台机器 / 另一骨干），按带宽模型（3.75 MB/模拟 ÷ 8 GB/s）又只要
 *   **0.5 ms/模拟**。差 1–2 个数量级，所以在继续动内核之前必须先把 35 ms 的去向钉死。
 *
 * 做法: **不改生产代码**。PPOMCTSAgent 的相关入口都在 public 段
 *   （`src/ppomcts_agent.h:110` 之后全是 public），直接进来点名量：
 *     [A] `encodeStateFor`    —— 每模拟一次的策略侧特征构建（90 格 isAttacked + 1710 浮点零 + ~35 次散写）
 *     [B] `getLegalActionsBare` —— 每模拟一次的走法生成（= `chess.sample` + 动作索引映射）
 *     [C] `evaluateLeaf`      —— 搜索里每叶子一次（**含** encodeState + critic 前向）
 *     [D] `ppo.value`         —— 只走 critic 前向（与 [C] 的差就是 encodeState 那一段）
 *     [E] `selectMove` 在 sims = 1/4/16/64/256 上的线性拟合 ⇒ 每模拟斜率 + 固定开销
 *
 *   于是 `[E] 斜率 − ([A] + [B] + [C])` 就是**剩下的树操作**（PUCT 下降、备份、节点分配）。
 *
 * 口径: 每项 best-of-5 轮、每轮 repeats 次、取最优轮（与 probe_seq_cost 的"配对测法"一致）。
 *   [E] 的斜率由最小二乘拟合给出；**这是"大头在哪一段"的分解器，不是绝对性能基准**。
 *
 * 运行:
 *   cmake --build <build> --target probe_sim_cost
 *   <build>/probe_sim_cost.exe
 *
 * 结论写回 `chinesechess/docs/llm_asm_borrow_plan_2026_12.md` Part 7 / Part 13。
 */
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <chrono>
#include <vector>
#include <algorithm>
#include <memory>

#include "chess.h"
#include "ppomcts_agent.h"
#include "rl/tensor.hpp"
#include "rl/util.hpp"

namespace {

/* 与 PPOMCTSAgent::STATE_DIM / ACTION_DIM 同值（那两个常量在 private 段 */
const int kStateDim  = 19 * 90;    /* 1710 */
const int kActionDim = 90 * 90;    /* 8100 */

double now_ms()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

template <class F>
double bench_ms(F fn, int reps, int rounds = 5)
{
    double best = 1e30;
    for (int r = 0; r < rounds; r++) {
        const double t0 = now_ms();
        for (int i = 0; i < reps; i++) fn();
        const double dt = now_ms() - t0;
        if (dt < best) best = dt;
    }
    return best / (double)reps;
}

void fitLinear(const std::vector<double> &xs, const std::vector<double> &ys,
               double &slope, double &intercept)
{
    const double n = (double)xs.size();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < xs.size(); i++) {
        sx += xs[i]; sy += ys[i];
        sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const double den = n * sxx - sx * sx;
    slope = (den > 0.0) ? (n * sxy - sx * sy) / den : 0.0;
    intercept = (sy - slope * sx) / n;
}

/* 走 plies 步固定的随机前缀（用独立引擎抽，不动 agent 的随机流；与 bench_ppo_sims 同法）*/
void openingFor(Chess &c, int plies, unsigned seed)
{
    c.reset();
    std::mt19937 rng(seed);
    int turn = Stone::COLOR_RED;
    for (int i = 0; i < plies; i++) {
        std::vector<Step *> legal;
        c.sample(turn, legal);
        if (legal.empty()) { Steps::instance().put(legal); return; }
        std::uniform_int_distribution<std::size_t> pick(0, legal.size() - 1);
        const Step chosen(*legal[pick(rng)]);
        Steps::instance().put(legal);
        double dummy = 0.0;
        c.moveForward(&chosen, dummy);
        turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
    }
}

}  // namespace

int main()
{
    setvbuf(stdout, NULL, _IONBF, 0);
    RL::Random::setSeed(20241201u);

    std::printf("=== probe_sim_cost — 一次 PPO+MCTS 模拟的成本分解 ===\n");
#if defined(__AVX2__)
    std::printf("[ISA] AVX2    ");
#else
    std::printf("[ISA] SSE2 基线    ");
#endif
    std::printf("状态维=%d 动作维=%d\n\n", kStateDim, kActionDim);

    Chess c;
    const int kSettle = 4;
    openingFor(c, kSettle, 20241201u);
    const int turn = c.sideToMove;
    std::printf("局面: %d 步随机前缀之后, 轮到 %s\n\n", kSettle,
                (turn == Stone::COLOR_RED ? "红" : "黑"));

    PPOMCTSAgent ag(c, 64, 0.99f, 0.001f, 1.414f);

    /* ============================ [A] encodeStateFor ============================ */
    RL::Tensor state((std::size_t)kStateDim, 1);
    state.fill(0.0f);
    ag.encodeStateFor(turn, state);
    const double tEnc = bench_ms([&] { ag.encodeStateFor(turn, state); }, 200);
    std::printf("[A] encodeStateFor            %9.1f us/次\n", tEnc * 1000.0);

    /* ============================ [B] 走法生成 ============================ */
    std::vector<Step *> legal;
    std::vector<int> legalIdx;
    ag.getLegalActionsBare(turn, legal, legalIdx);
    const std::size_t branch = legalIdx.size();
    Steps::instance().put(legal);
    /*
       [2026-12 R1.21 / Part 23 B1] **仪器修正**: `getLegalActionsBare` 是**追加**
       语义 (不清空出参), 所以标定时必须每次先 clear —— 否则 legalIdx 会随轮数线性
       增长 (本探针原来就是: 1 + 200x5 轮之后变成 42x1001 = 42042 个元素),
       量出来的 47.2 us 是**虚高的**。台账里"走法生成 44 us/sim"就来自这个读数。
    */
    std::vector<int> legalIdxFirst = legalIdx;   /* 真实的完整合法集快照 (b=42) */
    const double tGen = bench_ms([&] {
        legal.clear();
        legalIdx.clear();
        ag.getLegalActionsBare(turn, legal, legalIdx);
        Steps::instance().put(legal);
    }, 200);
    std::printf("[B] getLegalActionsBare       %9.1f us/次   (分支数 b=%zu, 每次先 clear)\n",
                tGen * 1000.0, branch);

    /* ============================ [C] evaluateLeaf（encodeState + critic）======== */
    RL::Tensor leafScratch((std::size_t)kStateDim, 1);
    leafScratch.fill(0.0f);
    const double vLeaf = ag.evaluateLeaf(leafScratch);
    const double tLeaf = bench_ms([&] { (void)ag.evaluateLeaf(leafScratch); }, 50);
    std::printf("[C] evaluateLeaf (=enc+critic) %8.1f us/次   (v=%+.4f)\n", tLeaf * 1000.0, vLeaf);

    /* ============================ [D] critic 前向（无 encode）================== */
    ag.encodeStateFor(turn, state);
    const double v2 = ag.ppo.value(state);
    const double tVal = bench_ms([&] { (void)ag.ppo.value(state); }, 100);
    std::printf("[D] ppo.value (critic 前向)    %9.1f us/次   (v=%+.4f)\n", tVal * 1000.0, v2);
    double tMaskedUs = 0.0, tValUs = 0.0;   /* [K]/[L] 之间的桥: 同轮的前向单价 */
    std::printf("    => 其中 encode 段 ≈ %6.1f us, 网络段 ≈ %6.1f us\n",
                (tLeaf - tVal) * 1000.0, tVal * 1000.0);

    /* ======================= [K] 一次模拟里"除 A/B/C 之外"的部件 =======================
       [2026-12 R1.21 / Part 23 B1] 台账 B1 要的是"`selectMove` 里树操作各占多少"。
       读 `runOneSimulation` 可知一次模拟有 6 件事，其中只有 A/B/C 被量过：
         Phase 1 选择: PUCT 下降 (逐孩子 getPUCT) + 逐层 moveForward
         Phase 2 展开: encodeState + **策略前向**(ppo.actionMasked, 按节点缓存) +
                        computeHash + AZNode 构造(push_back) + 走法生成[B]
         Phase 3 估值: [C]
         Phase 4 备份: 逐层 visitCount++/totalValue +=
         收尾: 逐层 moveBack
       这里把"策略前向 / computeHash / moveForward+moveBack 一对"的单价量出来，
       剩下的 = PUCT + 备份 + 节点分配 + vector 搬移，由 [E] 的残差倒推。
       ------------------------------------------------------------------ */
    std::printf("\n[K] 树操作的部件单价（B1 的落点判定）\n");
    {
        ag.encodeStateFor(turn, state);
        std::vector<float> probs;
        const bool okMasked = ag.ppo.actionMasked(state, legalIdxFirst, probs);
        const double tMasked = bench_ms([&] {
            (void)ag.ppo.actionMasked(state, legalIdxFirst, probs);
        }, 20);
        std::printf("    ppo.actionMasked (策略前向)   %9.1f us/次   返回=%d, 合法列=%zu\n",
                    tMasked * 1000.0, (int)okMasked, probs.size());

        const double tFull = bench_ms([&] { (void)ag.ppo.action(state); }, 20);
        std::printf("    ppo.action (全量策略, 对照)   %9.1f us/次\n", tFull * 1000.0);

        /* computeHash: 26 ns 级，但每个新节点一次 */
        unsigned long long hAcc = 0;
        const double tHash = bench_ms([&] { hAcc ^= c.computeHash(); }, 2000);
        std::printf("    computeHash                   %9.3f us/次\n", tHash * 1000.0);

        /* [L] 段要用的两个前向单价（同轮，避免跨段漂移） */
        tMaskedUs = tMasked * 1000.0;
        tValUs = tVal * 1000.0;

        /* moveForward + moveBack 一对（选择阶段每层一次，收尾再回滚一次） */
        Step mv;                                   /* 默认构造 = valid=false 的占位 */
        if (!legal.empty()) { mv = *legal[0]; }
        double dummyReward = 0.0;
        const double tMove = bench_ms([&] {
            c.moveForward(&mv, dummyReward);
            c.moveBack(&mv, dummyReward);
        }, 500);
        std::printf("    moveForward+moveBack 一对      %9.3f us/次\n", tMove * 1000.0);
        if (hAcc == 0x0ULL) { std::printf(""); }   /* 防优化掉 */
    }

    /* ============================ [E] 整次搜索的斜率 ============================ */
    std::printf("\n[E] selectMove 随模拟次数的标度（每档 3 次取最优）\n");
    std::printf("    %8s %12s %12s\n", "sims", "ms/次", "us/模拟");
    const int simsList[] = { 1, 4, 16, 64, 256 };
    std::vector<double> xs, ys;
    for (int sims : simsList) {
        double best = 1e30;
        for (int r = 0; r < 3; r++) {
            Chess cc;
            openingFor(cc, kSettle, 20241201u);
            PPOMCTSAgent a(cc, 64, 0.99f, 0.001f, 1.414f);
            const double t0 = now_ms();
            a.selectMove(cc.sideToMove, sims, 0.0f);
            const double dt = now_ms() - t0;
            if (dt < best) best = dt;
        }
        xs.push_back((double)sims);
        ys.push_back(best);
        std::printf("    %8d %12.3f %12.1f\n", sims, best, best * 1000.0 / sims);
    }
    double slope = 0.0, intercept = 0.0;
    fitLinear(xs, ys, slope, intercept);
    std::printf("    线性拟合: %.4f ms/模拟 + %.3f ms 固定开销\n", slope, intercept);

    /*
       [2026-12 R1.21 / Part 23 B1] **关键读数**: 一次模拟到底做几次策略前向?
       `pickUntriedByPrior` 按节点缓存先验 (`azPriorCache`), 所以"展开一次 ≠ 一次前向"。
       斜率只有 ~4.86 ms/模拟, 而 critic 前向本身就是 4.46 ms ⇒ 若每个模拟还各做一次
       策略前向 (另 4.55 ms), 斜率必须 ≥ 9 ms。**数出 cache miss 即可定案。**
    */
    {
        Chess cc;
        openingFor(cc, kSettle, 20241201u);
        PPOMCTSAgent a(cc, 64, 0.99f, 0.001f, 1.414f);
        a.resetAzPriorCacheStats();
        const int sims = 80;
        const double t0 = now_ms();
        a.selectMove(cc.sideToMove, sims, 0.0f);
        const double ms = now_ms() - t0;
        const long long hit = a.azPriorCacheHits();
        const long long mis = a.azPriorCacheMisses();
        std::printf("\n[L] 一次模拟里有几次前向?（sims=%d, 实耗 %.1f ms = %.0f us/模拟）\n",
                    sims, ms, ms * 1000.0 / (double)sims);
        std::printf("    先验缓存命中 %lld 次, 未命中 %lld 次\n", hit, mis);
        std::printf("    => 每模拟: 策略前向 %.2f 次, critic 前向 1.00 次\n",
                    (double)mis / (double)sims);
        std::printf("    推算每模拟前向成本 = (%.2f x %.0f + 1.00 x %.0f) us = %.0f us\n",
                    (double)mis / (double)sims, tMaskedUs, tValUs,
                    ((double)mis / (double)sims) * tMaskedUs + tValUs);
        std::printf("    与实测 %.0f us/模拟的差额 = %.0f us  ← 这部分才是**树操作**\n",
                    ms * 1000.0 / (double)sims,
                    ms * 1000.0 / (double)sims - (((double)mis / (double)sims) * tMaskedUs + tValUs));
    }

    /* ============ [F] 游戏式循环: 同一 agent 连续多手，看每模拟成本是否漂 ============ */
    std::printf("\n[F] 游戏式循环（同一个 agent 连续 6 手, sims=80）—— 复现 bench_ppo_sims 的用法\n");
    {
        Chess cc;
        openingFor(cc, kSettle, 20241201u);
        PPOMCTSAgent a(cc, 64, 0.99f, 0.001f, 1.414f);
        double sum = 0.0;
        for (int m = 0; m < 6; m++) {
            const double t0 = now_ms();
            const Step mv = a.selectMove(cc.sideToMove, 80, 0.0f);
            const double dt = now_ms() - t0;
            sum += dt;
            std::printf("    move %d: %8.1f ms  (%6.1f us/模拟, 树节点=%zu)",
                        m + 1, dt, dt * 1000.0 / 80.0, a.nodes.size());
            if (mv.valid) {
                double dummy = 0.0;
                cc.moveForward(&mv, dummy);
                std::printf("  -> 走了\n");
            } else {
                std::printf("  -> 无合法着法（终局）\n");
                break;
            }
        }
        std::printf("    合计 %.1f ms / 6 手\n", sum);
    }

    /* ============ [G] 复现 bench_ppo_sims 的配置，逐项排除 ============ */
    std::printf("\n[G] 与 bench_ppo_sims 的差异逐项排除（每项 2 手 sims=80）\n");
    {
        auto runCase = [&](const char *tag, int plies, bool twoAgents, int replayBatch) {
            Chess cc;
            if (plies >= 0) { openingFor(cc, plies, 20241201u); }
            else { cc.reset(); }
            RL::Random::setSeed(20250101u);
            PPOMCTSAgent a(cc, 64, 0.99f, 0.001f, 1.414f);
            a.replayBatchSize = replayBatch;
            std::unique_ptr<PPOMCTSAgent> b;
            if (twoAgents) {
                RL::Random::setSeed(20250101u);
                b.reset(new PPOMCTSAgent(cc, 64, 0.99f, 0.001f, 1.414f));
                b->replayBatchSize = replayBatch;
            }
            double sum = 0.0;
            int n = 0;
            for (int m = 0; m < 2; m++) {
                const double t0 = now_ms();
                const Step mv = a.selectMove(cc.sideToMove, 80, 0.0f);
                sum += now_ms() - t0; n++;
                if (!mv.valid) break;
                double dummy = 0.0;
                cc.moveForward(&mv, dummy);
            }
            std::printf("    %-46s %8.1f ms/手  (%6.1f ms/模拟)\n", tag,
                        sum / n, sum / n / 80.0);
        };
        runCase("单 agent / 4 plies / replay=0     (本探针口径)", 4, false, 0);
        runCase("单 agent / 4 plies / replay=64    (默认值)", 4, false, 64);
        runCase("单 agent / reset+2 plies / replay=0", 2, false, 0);
        runCase("双 agent / 4 plies / replay=0     (bench 的形态)", 4, true, 0);
        runCase("双 agent / reset+2 plies / replay=64", 2, true, 64);
    }

    /* ============ [I] 逐字复现 bench_ppo_sims 的 playGame（两个 agent 交替出手）============ */
    std::printf("\n[I] 逐字复现 bench 的 playGame（双 agent 交替, 6 plies, sims=80）\n");
    {
        Chess c2;
        c2.reset();
        RL::Random::setSeed(20250101u);
        PPOMCTSAgent a(c2, 64, 0.99f, 0.001f, 1.414f);
        a.replayBatchSize = 0;
        RL::Random::setSeed(20250101u);
        PPOMCTSAgent b(c2, 64, 0.99f, 0.001f, 1.414f);
        b.replayBatchSize = 0;

        const bool aWasRed = true;
        int turn = Stone::COLOR_RED;
        int plies = 0;
        while (plies < 6) {
            if (c2.getResult(turn) != Chess::RESULT_ONGOING) { std::printf("    (终局)\n"); break; }
            const bool aTurn = (turn == Stone::COLOR_RED) == aWasRed;
            const double t0 = now_ms();
            const Step s = (aTurn ? a : b).selectMove(turn, 80, 0.0f);
            const double ms = now_ms() - t0;
            std::printf("    ply %d %-4s %s  %8.1f ms  (%6.2f ms/模拟)  树: A=%zu B=%zu\n",
                        plies + 1, (turn == Stone::COLOR_RED) ? "RED" : "BLACK",
                        aTurn ? "A" : "B", ms, ms / 80.0, a.nodes.size(), b.nodes.size());
            if (!s.valid) { std::printf("    (无效着法)\n"); break; }
            double dummy = 0.0;
            c2.moveForward(&s, dummy);
            turn = (turn == Stone::COLOR_RED) ? Stone::COLOR_BLACK : Stone::COLOR_RED;
            plies++;
        }
    }

    /* 注: [J] 前向按段拆解曾在此处（依赖 RL::FwdProf 探针），
       Part 19 测完后已撤掉探针，按段数据见文档 Part 19.2。 */

    /* ============================ 汇总 ============================ */
    const double perSim = slope * 1000.0;
    const double known = (tEnc + tGen + tLeaf) * 1000.0;
    const double pct = (perSim > 0.0) ? 100.0 / perSim : 0.0;
    std::printf("\n=== 汇总（每模拟, 单位 us）===\n");
    std::printf("  拟合斜率（每模拟全成本）      %9.1f\n", perSim);
    std::printf("  [A] encodeStateFor           %9.1f  (%5.1f%%)\n", tEnc * 1000.0, tEnc * 1000.0 * pct);
    std::printf("  [B] 走法生成                 %9.1f  (%5.1f%%)\n", tGen * 1000.0, tGen * 1000.0 * pct);
    std::printf("  [C] 每叶子一次(enc+critic)   %9.1f  (%5.1f%%)\n", tLeaf * 1000.0, tLeaf * 1000.0 * pct);
    std::printf("      其中 网络(critic)        %9.1f  (%5.1f%%)\n", tVal * 1000.0, tVal * 1000.0 * pct);
    std::printf("  A+B+C 合计                   %9.1f  (%5.1f%%)\n", known, known * pct);
    std::printf("  => 剩余 = 树操作              %9.1f  (%5.1f%%)\n", perSim - known, (perSim - known) * pct);
    std::printf("\n注: 一次模拟里 [C] 只算一次（叶子），但策略前向（actor）没单独量进来 ——\n");
    std::printf("    它在 selectMove 里对**展开的子节点**做，规模与 critic 同量级。\n");
    return 0;
}
